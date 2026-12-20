#pragma once

#include "devices/cuda/fastllm-cuda-tiered.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace fastllm::cuda {

// One initial mapping and one optional extension. Reserving virtual address
// space does not allocate expert payload. An unsuccessful extension leaves
// the original cache intact, including all warmed slot addresses.
class MoeCacheStorage {
public:
    MoeCacheStorage() = default;
    MoeCacheStorage(const MoeCacheStorage &) = delete;
    MoeCacheStorage &operator=(const MoeCacheStorage &) = delete;

private:
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
    struct Driver {
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#define FASTLLM_MOE_DRIVER(fn) decltype(&fn) fn##Fn = lib ? reinterpret_cast<decltype(&fn)>(dlsym(lib, #fn)) : nullptr
        FASTLLM_MOE_DRIVER(cuMemGetAllocationGranularity);
        FASTLLM_MOE_DRIVER(cuMemAddressReserve);
        FASTLLM_MOE_DRIVER(cuMemAddressFree);
        FASTLLM_MOE_DRIVER(cuMemCreate);
        FASTLLM_MOE_DRIVER(cuMemRelease);
        FASTLLM_MOE_DRIVER(cuMemMap);
        FASTLLM_MOE_DRIVER(cuMemSetAccess);
        FASTLLM_MOE_DRIVER(cuMemUnmap);
#undef FASTLLM_MOE_DRIVER
        bool Available() const {
            return cuMemGetAllocationGranularityFn && cuMemAddressReserveFn && cuMemAddressFreeFn &&
                    cuMemCreateFn && cuMemReleaseFn && cuMemMapFn && cuMemSetAccessFn && cuMemUnmapFn;
        }
    };
    static const Driver &Api() { static Driver driver; return driver; }
    CUmemAllocationProp prop{};
    CUdeviceptr base = 0;
    size_t granule = 0, reserved = 0, initial = 0, extension = 0;

    bool Map(size_t offset, size_t bytes, const CUmemAllocationProp &location) {
        CUmemGenericAllocationHandle handle;
        const auto &api = Api();
        if (!bytes || api.cuMemCreateFn(&handle, bytes, &location, 0) != CUDA_SUCCESS) return false;
        auto rc = api.cuMemMapFn(base + offset, bytes, 0, handle, 0);
        api.cuMemReleaseFn(handle);
        if (rc != CUDA_SUCCESS) return false;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.cuMemSetAccessFn(base + offset, bytes, &access, 1) == CUDA_SUCCESS) return true;
        api.cuMemUnmapFn(base + offset, bytes);
        return false;
    }
    size_t Round(size_t bytes) const { return ((bytes - 1) / granule + 1) * granule; }
public:
    ~MoeCacheStorage() {
        if (!base) return;
        if (extension) Api().cuMemUnmapFn(base + initial, extension);
        if (initial) Api().cuMemUnmapFn(base, initial);
        Api().cuMemAddressFreeFn(base, reserved);
    }
    uint8_t *Init(int device, size_t bytes, size_t maximum) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        const auto &api = Api();
        if (!bytes || bytes >= maximum || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || maximum > SIZE_MAX - granule) return nullptr;
        reserved = Round(maximum);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
        if (!Map(0, Round(bytes), prop)) return nullptr;
        initial = Round(bytes);
        return reinterpret_cast<uint8_t *>(base);
    }
#if CUDART_VERSION >= 12080
    // HOST_NUMA mappings still need DEVICE access, not host access.
    uint8_t *InitTiered(int device, int node, size_t hot, size_t bytes,
                        size_t &gpuBytes, size_t &hostBytes) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        auto host = prop;
        host.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        host.location.id = node;
        const auto &api = Api();
        size_t other = 0;
        if (!hot || hot > bytes || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            api.cuMemGetAllocationGranularityFn(&other, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || !other) return nullptr;
        granule = std::max(granule, other);
        if (bytes > SIZE_MAX - granule) return nullptr;
        reserved = Round(bytes);
        const size_t split = Round(hot);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS ||
            !Map(0, split, prop)) return nullptr;
        initial = split;
        if (split < reserved && !Map(split, reserved - split, host)) return nullptr;
        extension = reserved - split;
        gpuBytes = initial;
        hostBytes = extension;
        return reinterpret_cast<uint8_t *>(base);
    }
#endif
    size_t Limit(size_t extra) const {
        return initial + (std::min(extra, reserved - initial) / granule) * granule;
    }
    bool Grow(size_t bytes) {
        if (extension || bytes > reserved) return false;
        if (bytes <= initial) return true;
        if (!Map(initial, Round(bytes) - initial, prop)) return false;
        extension = Round(bytes) - initial;
        return true;
    }
#else
public:
    uint8_t *Init(int, size_t, size_t) { return nullptr; }
    size_t Limit(size_t) const { return 0; }
    bool Grow(size_t) { return false; }
#endif
};

std::shared_ptr<void> TieredBuffer(int device, size_t hot, size_t bytes,
                                   size_t &gpuBytes, size_t &hostBytes) {
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 12080
    int node = 0;
    if (cudaDeviceGetAttribute(&node, cudaDevAttrHostNumaId, device) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    auto range = std::make_shared<MoeCacheStorage>();
    auto ptr = range->InitTiered(device, std::max(node, 0), hot, bytes, gpuBytes, hostBytes);
    if (ptr) return {range, ptr};
#endif
    return {};
}
} // namespace fastllm::cuda
