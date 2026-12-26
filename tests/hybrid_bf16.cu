#define FASTLLM_CUDA_NO_MALLOC_CHECK_MACRO
#include "../engine/src/devices/cuda/fastllm-hybrid-prefill.cuh"
#include "../engine/include/devices/cuda/fastllm-cuda-hybrid-prefill.h"
#include <cassert>
#include <vector>

// Exercise Volta and Turing dispatch even on a newer GPU. Never rely on the
// installed cuBLAS accepting native BF16 on that GPU.
static bool denyScratch;
static int attempts;
static int arch;
int FastllmCudaGetDeviceCount() { return 1; }
int FastllmCudaRuntimeArch() { return arch; }
FastllmCudaTryMallocResult FastllmCudaTryMalloc(void **p, size_t n) {
    ++attempts;
    assert(n <= (128ull << 20));
    if (denyScratch) return FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    FastllmCudaHybridCheck(cudaMalloc(p, n));
    return FASTLLM_CUDA_TRY_MALLOC_SUCCESS;
}
bool FastllmCudaFreeAfterStream(void *, cudaStream_t) { return false; }
void FastllmCudaFree(void *p) { FastllmCudaHybridCheck(cudaFree(p)); }

using B = __nv_bfloat16;
static void run(cublasHandle_t handle, int rows, int cols, int width, bool wide, bool capture, bool reused = false) {
    const int in = cols + 8, out = width + 7;
    std::vector<B> a(rows * in), b(width * cols), c(rows * out, B(-123.f));
    for (int i = 0; i < a.size(); ++i) a[i] = float(i % 5 - 2);
    for (int i = 0; i < b.size(); ++i) b[i] = float(i % 7 - 3);
    if (wide) {
        b[b.size() - 2] = 0x1p40f;
        b.back() = 0x1p-46f;
    }
    auto upload = [](const std::vector<B> &v) {
        B *p;
        FastllmCudaHybridCheck(cudaMalloc(&p, v.size() * sizeof(B)));
        FastllmCudaHybridCheck(cudaMemcpy(p, v.data(), v.size() * sizeof(B), cudaMemcpyHostToDevice));
        return p;
    };
    B *x = upload(a), *w = upload(b), *y = upload(c);
    attempts = 0;
    cudaStream_t stream = cudaStreamPerThread;
    if (capture) FastllmCudaHybridCheck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    assert(FastllmCudaHybridBf16Gemm(x, w, y, rows, cols, width, out, handle, in));
    if (capture) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        FastllmCudaHybridCheck(cudaStreamEndCapture(stream, &graph));
        FastllmCudaHybridCheck(cudaGraphInstantiate(&exec, graph, 0));
        FastllmCudaHybridCheck(cudaGraphLaunch(exec, stream));
        FastllmCudaHybridCheck(cudaGraphExecDestroy(exec));
        FastllmCudaHybridCheck(cudaGraphDestroy(graph));
    }
    const bool packed = rows >= (arch == 70 ? 16 : 128) && cols >= 128 && width >= 128;
    assert(attempts == (!capture && packed && !reused ? 1 : 0));
    FastllmCudaHybridCheck(cudaMemcpy(c.data(), y, c.size() * sizeof(B), cudaMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < out; ++j) {
            float expected = -123.f;
            if (j < width) {
                expected = 0;
                for (int k = 0; k < cols; ++k)
                    expected = fmaf(float(a[i * in + k]), float(b[j * cols + k]), expected);
            }
            assert(float(c[i * out + j]) == float(B(expected)));
        }
    }
    for (auto p : {x, w, y}) FastllmCudaFree(p);
}

// The input alone exceeds the packed arena. Check the last partial row
// tile as well as the full tiles, and force rejection only in that tail.
static void longPrompt(cublasHandle_t handle) {
    constexpr int rows = 16385, cols = 4096, width = 128, in = cols + 8, out = width + 7;
    B *x, *w, *y;
    FastllmCudaHybridCheck(cudaMalloc(&x, size_t(rows) * in * sizeof(B)));
    FastllmCudaHybridCheck(cudaMalloc(&w, width * cols * sizeof(B)));
    FastllmCudaHybridCheck(cudaMalloc(&y, rows * out * sizeof(B)));
    FastllmCudaHybridCheck(cudaMemset(x, 0, size_t(rows) * in * sizeof(B)));
    std::vector<B> v(rows), weights(width * cols, B(0.f)), result(rows * out);
    for (int i = 0; i < rows; ++i) v[i] = float(i % 31 + 1);
    for (int j = 0; j < width; ++j) weights[j * cols] = float(j + 1);
    FastllmCudaHybridCheck(cudaMemcpy2D(x, in * sizeof(B), v.data(), sizeof(B), sizeof(B), rows, cudaMemcpyHostToDevice));
    FastllmCudaHybridCheck(cudaMemcpy(w, weights.data(), weights.size() * sizeof(B), cudaMemcpyHostToDevice));
    for (bool unsafe : {false, true}) {
        if (unsafe) {
            B tail[] = {B(0x1p-46f), B(0x1p40f)};
            FastllmCudaHybridCheck(cudaMemcpy(x + (rows - 1) * in, tail, sizeof(tail), cudaMemcpyHostToDevice));
            v.back() = tail[0];
        }
        FastllmCudaHybridCheck(cudaMemset(y, 0, result.size() * sizeof(B)));
        attempts = 0;
        assert(FastllmCudaHybridBf16Gemm(x, w, y, rows, cols, width, out, handle, in));
        assert(attempts == 1);
        FastllmCudaHybridCheck(cudaMemcpy(result.data(), y, result.size() * sizeof(B), cudaMemcpyDeviceToHost));
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < out; ++j)
                assert(float(result[i * out + j]) == float(B(j < width ? float(v[i]) * (j + 1) : 0.f)));
    }
    for (auto p : {x, w, y}) FastllmCudaFree(p);
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(cublasSetStream(handle, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    for (int target : {70, 75}) {
        arch = target;
        denyScratch = false;
        run(handle, 67, 17, 69, false, false);      // strided tails
        run(handle, 128, 128, 128, false, false);   // lossless packing
        run(handle, 128, 128, 128, true, false);    // unsafe exponent range
        run(handle, 128, 128, 128, false, true);    // capture and replay
        run(handle, 15, 128, 128, false, false);
        run(handle, 17, 128, 128, true, false);
        run(handle, 65, 128, 128, false, false);   // short expert panel
        run(handle, 65, 128, 128, true, false);
        longPrompt(handle);
        if (arch == 70) {
            {
                FastllmCudaHybridPrefillScope prefill(true);
                run(handle, 17, 128, 128, false, false);
                run(handle, 125, 256, 384, true, false, true);
                run(handle, 128, 128, 128, false, true);
            }
            // The outer scope owns the panel, not the thread or the graph.
            run(handle, 128, 128, 128, false, false);
        }
        denyScratch = true;
        run(handle, 128, 128, 128, false, false);
    }
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
}
