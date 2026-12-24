#pragma once
#include "dsv41_memory.h"
#include "devices/cuda/fastllm-cuda-tiered.h"
#include <fastllm_runtime/memory/mapping.cuh>

namespace fastllm::cuda {
struct MappingGuard {
    static void check(const char *name, size_t bytes) {
        if (::dsv41::sealed()) ::dsv41::deny(name, bytes, __builtin_return_address(0));
    }
};
using MoeCacheStorage = flrt::memory::MoeCacheStorage<MappingGuard>;

std::shared_ptr<void> TieredBuffer(int device, size_t hot, size_t bytes,
                                   size_t &gpuBytes, size_t &hostBytes, TieredMapping *loan) {
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 12080
    int node = 0;
    if (cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId, device) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    auto range = std::make_shared<MoeCacheStorage>();
    auto ptr = range->InitTiered(device, std::max(node, 0), hot, bytes, gpuBytes, hostBytes,
                                 loan ? MoeCacheStorage::kvBlockBytes : 0);
    if (ptr && loan && gpuBytes / range->BlockBytes() >= 2) {
        loan->owner = range;
        loan->device = device;
        loan->blocks = gpuBytes / range->BlockBytes();
    }
    if (ptr) return {range, ptr};
#endif
    return {};
}
} // namespace fastllm::cuda
