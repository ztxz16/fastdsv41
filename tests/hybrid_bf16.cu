#define FASTLLM_CUDA_NO_MALLOC_CHECK_MACRO
#include "../engine/src/devices/cuda/fastllm-hybrid-prefill.cuh"
#include <cassert>
#include <vector>

// Exercise the Turing dispatch even on a newer GPU. Never rely on the
// installed cuBLAS accepting native BF16 on that GPU.
static bool denyScratch;
static int attempts;
int FastllmCudaRuntimeArch() { return 75; }
FastllmCudaTryMallocResult FastllmCudaTryMalloc(void **p, size_t n) {
    ++attempts;
    if (denyScratch) return FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    FastllmCudaHybridCheck(cudaMalloc(p, n));
    return FASTLLM_CUDA_TRY_MALLOC_SUCCESS;
}
bool FastllmCudaFreeAfterStream(void *, cudaStream_t) { return false; }
void FastllmCudaFree(void *p) { FastllmCudaHybridCheck(cudaFree(p)); }

using B = __nv_bfloat16;
static void run(cublasHandle_t handle, int rows, int cols, int width, bool wide, bool capture) {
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
    assert(attempts == (capture || rows < 128 ? 0 : 1));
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

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    cublasHandle_t handle;
    assert(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS);
    assert(cublasSetStream(handle, cudaStreamPerThread) == CUBLAS_STATUS_SUCCESS);
    run(handle, 67, 17, 69, false, false);      // strided tails
    run(handle, 128, 128, 128, false, false);   // lossless packing
    run(handle, 128, 128, 128, true, false);    // unsafe exponent range
    run(handle, 128, 128, 128, false, true);    // capture and replay
    denyScratch = true;
    run(handle, 128, 128, 128, false, false);
    assert(cublasDestroy(handle) == CUBLAS_STATUS_SUCCESS);
}
