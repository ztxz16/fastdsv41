#include <cuda_runtime.h>
#include "devices/cuda/fastllm-cuda.cuh"
#include "dsv41_memory.h"
#include "strata/kernels/exl3.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace ex = strata::kernels::exl3;

template<class T>
static T *upload(const std::vector<T> &v) {
    T *p = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    assert(cudaMalloc(&p, bytes) == cudaSuccess);
    assert(cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    return p;
}

// Two independent projections can share stream-local split-K partials and
// counters. Replay must preserve their order even with graph forks enabled.
int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    constexpr int k = 5120, n = 512, k2 = 10, maxRows = 6;
    const auto stream = cudaStreamPerThread;
    std::vector<uint32_t> trellis(k * n * k2 / 64);
    uint32_t seed = 123;
    for (auto &v : trellis) v = seed = 1664525u * seed + 1013904223u;
    std::vector<float> x(2 * maxRows * k);
    for (int i = 0; i < int(x.size()); ++i) x[i] = float((i * 19 + i / 27) % 197 - 98) / 128;
    auto *scale = upload(std::vector<uint16_t>(k + n, 0x3c00));
    auto *weights = upload(trellis);
    ex::Mat mat{weights, scale, scale + k, k, n, k2};
    auto *in = upload(x);
    float *out = nullptr;
    assert(cudaMalloc(&out, 2 * maxRows * n * sizeof(float)) == cudaSuccess);
    assert(ex::mv_splits(mat) > 1);
    assert(ex::prepare(stream));

    // Warmup and serving can use different per-thread default streams.
    dsv41::reserveHost(64ull << 20);
    dsv41::reserveDevice(0, 64ull << 20);
    DisableCudaMalloc();
    dsv41::seal();
    std::thread worker([&] {
        assert(cudaSetDevice(0) == cudaSuccess);
        assert(ex::prepare(stream));
        assert(FastllmCudaGraphPrepareCaptureDevice());
        FastllmCudaGraphSetParallelMarkersEnabled(true);
        for (int rows = 1; rows <= maxRows; ++rows) {
            std::vector<float> ref(2 * rows * n), got(ref.size());
            const size_t bytes = ref.size() * sizeof(float);
            auto project = [&](int branch) {
                ex::MvJob job;
                job.m = &mat;
                job.ncol = rows;
                job.xf_cs = k;
                job.y_cs = n;
                job.xf = in + branch * rows * k;
                job.y = out + branch * rows * n;
                assert(ex::mv(&job, 1, stream));
            };
            project(0);
            project(1);
            assert(cudaMemcpy(ref.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (float v : ref) assert(std::isfinite(v));
            assert(std::memcmp(ref.data(), ref.data() + rows * n, bytes / 2) != 0);

            std::vector<void *> pinned;
            void *graph = nullptr, *exec = nullptr;
            assert(FastllmCudaGraphMemoryPoolBegin());
            assert(FastllmCudaGraphBeginCapture());
            const int region = FastllmCudaGraphBeginIndependentRegion();
            assert(region);
            project(0);
            FastllmCudaGraphMarkParallelFirstDone(region);
            FastllmCudaGraphMarkParallelSecondBegin(region);
            project(1);
            FastllmCudaGraphMarkParallelJoin(region);
            assert(FastllmCudaGraphEndCapture(&graph));
            assert(FastllmCudaGraphMemoryPoolEnd(pinned));
            assert(FastllmCudaGraphOptimizeParallelRegions(graph) == 0);
            assert(FastllmCudaGraphInstantiate(graph, &exec));
            for (int i = 0; i < 64; ++i) {
                assert(cudaMemsetAsync(out, 0xff, bytes, stream) == cudaSuccess);
                assert(FastllmCudaGraphLaunch(exec));
                assert(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                assert(std::memcmp(got.data(), ref.data(), bytes) == 0);
            }
            FastllmCudaGraphExecDestroy(exec);
            FastllmCudaGraphDestroy(graph);
            FastllmCudaGraphMemoryPoolRelease(pinned);
        }
    });
    worker.join();
    assert(cudaFree(out) == cudaSuccess);
    assert(cudaFree(in) == cudaSuccess);
    assert(cudaFree(weights) == cudaSuccess);
    assert(cudaFree(scale) == cudaSuccess);
}
