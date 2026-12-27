#include <cuda_runtime.h>
#include "devices/cuda/fastllm-cuda.cuh"
#include "gguf.h"
#include <atomic>
#include <cassert>
#include <chrono>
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

int main() {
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
}
