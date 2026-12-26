// Shared by the two Maya EXL3 decode backends. See ../NOTICE.txt.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#if !defined(STRATA_USE_HIP)
// Use checked allocations, including the sealed CUDA reservation.
#include "devices/cuda/fastllm-cuda.cuh"
#endif

namespace strata::kernels::exl3 {
constexpr size_t kPartFloats = size_t(2) << 20;
constexpr size_t kCounters = 16384;
constexpr size_t kHFloats = 8 * 8192;
constexpr size_t kUFloats = 128 * 4096;
#if defined(STRATA_USE_HIP)
constexpr size_t kXPFloats = size_t(6) << 20;
constexpr int xsplit_want() { return 1; }
#endif

struct Scratch {
    float *part = nullptr, *h = nullptr, *u = nullptr;
    unsigned *cnt = nullptr;
#if defined(STRATA_USE_HIP)
    float *xp = nullptr;
#endif
};

// Keep distinct arenas: a pre-Ampere device can use legacy projections
// and modern, wide experts in the same graph. Legacy never needs u.
template<bool Legacy>
inline Scratch *streamScratch(cudaStream_t stream, int lane = 0) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    // Default stream handles compare equal across host threads. Cache the
    // last lookup per thread, but track graph dependencies even on a hit.
    using Key = std::tuple<int, cudaStream_t, std::thread::id, int>;
    const Key key{dev, stream, (stream == cudaStreamPerThread || !stream)
        ? std::this_thread::get_id() : std::thread::id{}, lane};
    static thread_local Key last;
    static thread_local Scratch *current = nullptr;
    if (!current || key != last) {
        static std::mutex mutex;
        static std::map<Key, Scratch> pool;
        std::lock_guard<std::mutex> guard(mutex);
        auto it = pool.find(key);
        if (it == pool.end()) {
            cudaStreamCaptureStatus status;
            if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
                status != cudaStreamCaptureStatusNone) {
                std::fprintf(stderr, "exl3: prepare stream scratch before graph capture\n");
                return nullptr;
            }
            Scratch sc;
            if (cudaMalloc(&sc.part, kPartFloats * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&sc.cnt, kCounters * sizeof(unsigned)) != cudaSuccess ||
                cudaMalloc(&sc.h, kHFloats * sizeof(float)) != cudaSuccess ||
                (!Legacy && cudaMalloc(&sc.u, kUFloats * sizeof(float)) != cudaSuccess) ||
#if defined(STRATA_USE_HIP)
                (xsplit_want() > 1 && cudaMalloc(&sc.xp, kXPFloats * sizeof(float)) != cudaSuccess) ||
#endif
                cudaMemsetAsync(sc.cnt, 0, kCounters * sizeof(unsigned), stream) != cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess) {
#if defined(STRATA_USE_HIP)
                if (sc.xp) cudaFree(sc.xp);
#endif
                if (sc.u) cudaFree(sc.u);
                if (sc.h) cudaFree(sc.h);
                if (sc.cnt) cudaFree(sc.cnt);
                if (sc.part) cudaFree(sc.part);
                std::fprintf(stderr, "exl3: scratch initialization failed\n");
                return nullptr;
            }
            it = pool.emplace(key, sc).first;
        }
        last = key;
        current = &it->second;
    }
#if !defined(STRATA_USE_HIP)
    // Serial capture can fork on replay. One identity protects both the
    // split-K partials and completion counters for this lane.
    FastllmCudaGraphRecordSharedResource(current->part);
#endif
    return current;
}
} // namespace strata::kernels::exl3
