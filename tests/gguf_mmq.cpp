#include <cuda_runtime.h>
#include "devices/cuda/fastllm-cuda.cuh"
#include "gguf.h"
#include "ggufdirectmerge.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <vector>
#include <thread>

// Hold the producer behind a gate so the test does not depend on GPU speed.
// The timeout also breaks the gate if a future allocation synchronizes CUDA.
struct Gate {
    std::atomic<bool> open{false};
    bool expired = false;
    static void CUDART_CB wait(void *arg) {
        auto &gate = *static_cast<Gate *>(arg);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!gate.open.load()) {
            if (std::chrono::steady_clock::now() > deadline) {
                gate.expired = true;
                return;
            }
            std::this_thread::yield();
        }
    }
};

// Exercise the same IQ3_S matrix as both gate/up and down. Unit scales
// keep the dot products exact until the final BF16 rounding.
static void checkIq3S(int rows, bool mixed = false) {
    constexpr int cols = 256, experts = 3, topk = 1;
    constexpr auto type = GGML_TYPE_IQ3_S;
    const auto downType = mixed ? GGML_TYPE_MXFP4 : type;
    auto bytes = FastllmCudaV41GGUFGroupedWorkspaceBytes(type, downType, rows, cols, cols, experts, topk);
    assert(bytes > 0);
    std::mt19937 rng(37);
    std::vector<block_iq3_s> w(3 * cols * experts);
    std::vector<block_q8_1> x(rows * cols / 32);
    std::vector<int32_t> ids(rows);
    for (auto &b : w) {
        auto *bytes = reinterpret_cast<unsigned char *>(&b);
        for (size_t i = 0; i < sizeof(b); ++i) bytes[i] = rng();
        b.d = 0x3c00;
    }
    for (auto &b : x) {
        const uint16_t one = 0x3c00;
        std::memcpy(&b, &one, sizeof(one));
        for (auto &q : b.qs) q = int(rng() % 9) - 4;
    }
    for (auto &id : ids) id = rng() % experts;
    auto upload = [](const void *data, size_t size) {
        void *ptr = nullptr;
        assert(cudaMalloc(&ptr, size) == cudaSuccess);
        if (data) assert(cudaMemcpy(ptr, data, size, cudaMemcpyHostToDevice) == cudaSuccess);
        return ptr;
    };
    auto *weights = static_cast<block_iq3_s *>(upload(w.data(), w.size()*sizeof(w[0])));
    // Each raw MXFP4 block stores its exponent, then pairs columns 16 apart.
    std::vector<uint8_t> mx(experts * cols * cols / 32 * 17);
    for (size_t i = 0; i < mx.size(); ++i) mx[i] = i % 17 ? rng() : 125 + rng() % 5;
    auto *down = mixed ? static_cast<uint8_t *>(upload(mx.data(), mx.size())) : nullptr;
    std::vector<void *> table;
    for (int e = 0; e < experts; ++e) {
        table.push_back(weights + 3*e*cols);
        if (mixed) table.push_back(down + e * cols * cols / 32 * 17);
        else table.push_back(weights + (3*e+2)*cols);
    }
    void *ptrs = upload(table.data(), table.size()*sizeof(table[0]));
    void *input = upload(x.data(), x.size()*sizeof(x[0]));
    void *indices = upload(ids.data(), ids.size()*sizeof(ids[0]));
    void *scratch = upload(nullptr, bytes);
    std::vector<uint16_t> result(rows*2*cols);
    void *out = upload(nullptr, result.size()*sizeof(result[0]));
    for (bool gate : {true, false}) {
        const int width = gate ? 2*cols : cols;
        assert(FastllmCudaV41GGUFGroupedProjection(gate, gate ? type : downType, input, out, ptrs,
                static_cast<int32_t *>(indices), scratch, rows, cols, cols, experts, topk));
        assert(cudaMemcpy(result.data(), out, rows*width*sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int r = 0; r < rows; ++r) for (int c = 0; c < width; ++c) {
            float values[cols], sum = 0;
            if (mixed && !gate) {
                constexpr int levels[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
                for (int k = 0; k < cols; ++k) {
                    const auto *block = mx.data() + ((ids[r]*cols+c)*cols+k)/32*17;
                    const int code = (block[1+k%16] >> (k%32 < 16 ? 0 : 4)) & 15;
                    values[k] = std::ldexp(float(levels[code]), int(block[0])-128);
                }
            } else dequantize_row_iq3_s(&w[(3*ids[r]+(gate?0:2))*cols+c], values, cols);
            for (int k = 0; k < cols; ++k) sum += values[k] * x[(r*cols+k)/32].qs[k%32];
            uint32_t bits;
            std::memcpy(&bits, &sum, sizeof(bits));
            assert(result[r*width+c] == ((bits+0x7fff+((bits>>16)&1))>>16));
        }
    }
    if (down) assert(cudaFree(down) == cudaSuccess);
    for (void *p : {static_cast<void *>(weights), ptrs, input, indices, scratch, out})
        assert(cudaFree(p) == cudaSuccess);
}

static void checkMxPacking() {
    uint8_t input[34], codes[32], scales[2];
    for (int i = 0; i < 34; ++i) input[i] = uint8_t(i * 73 + 9);
    fastllm::PackGGUFMXFP4(input, codes, scales, 2);
    for (int b = 0; b < 2; ++b) {
        assert(scales[b] == input[17*b]);
        for (int i = 0; i < 32; ++i)
            assert(((codes[16*b+i/2] >> (4*(i%2))) & 15) ==
                   ((input[17*b+1+i%16] >> (4*(i/16))) & 15));
    }
}

int main() {
    checkMxPacking();
    // The Q and Wo projections must share the same output-group boundaries.
    std::vector<int> devices{0,1,2};
    std::map<int,int> ratios{{0,1},{1,1},{2,1}};
    for (int unit : {8 * 512, 1024}) {
        const auto split = FastllmMultiCudaGetSplitPoints(devices, ratios, 8 * unit, unit);
        assert((split == std::vector<int>{0, 3*unit, 6*unit, 8*unit}));
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count || FastllmCudaRuntimeArch() < 75)
        return 77;
    // Q3_K uses a separate FP32 output panel, even on SM120. Its Q8
    // activation is below 1 MiB and cannot take either large pool block.
    constexpr int rows = 512, cols = 512, width = 1024;
    constexpr size_t panel = rows * width * sizeof(float);
    auto zeros = [](size_t bytes) {
        void *ptr = nullptr;
        assert(cudaMalloc(&ptr, bytes) == cudaSuccess);
        assert(cudaMemset(ptr, 0, bytes) == cudaSuccess);
        return ptr;
    };
    auto *x = zeros(rows * cols * sizeof(uint16_t));
    auto *w = zeros(width * ggml_row_size(GGML_TYPE_Q3_K, cols));
    auto *y = zeros(rows * width * sizeof(uint16_t));
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    auto project = [&] {
        assert(FastllmCudaBFloat16MatMulGGUFMMQ(x, w, y, GGML_TYPE_Q3_K, rows, cols, width, stream));
    };
    // Prewarm kernels, events and a second block: there must be no driver
    // allocation (which could implicitly drain the blocked stream).
    void *first = FastllmCudaMalloc(panel);
    void *spare = FastllmCudaMalloc(2 * panel);
    FastllmCudaFree(first);
    FastllmCudaFree(spare);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    project();
    assert(cudaStreamSynchronize(stream) == cudaSuccess);

    Gate gate;
    assert(cudaLaunchHostFunc(stream, Gate::wait, &gate) == cudaSuccess);
    project();
    void *staging = FastllmCudaMalloc(panel);
    gate.open = true;
    assert(cudaStreamSynchronize(stream) == cudaSuccess);
    assert(!gate.expired && staging == spare);
    void *retired = FastllmCudaMalloc(panel);
    assert(retired == first);
    FastllmCudaFree(retired);
    FastllmCudaFree(staging);
    assert(cudaStreamDestroy(stream) == cudaSuccess);
    for (auto *p : {x, w, y}) assert(cudaFree(p) == cudaSuccess);
    checkIq3S(37);
    checkIq3S(1025);
    checkIq3S(37, true);
    checkIq3S(1025, true);
}
