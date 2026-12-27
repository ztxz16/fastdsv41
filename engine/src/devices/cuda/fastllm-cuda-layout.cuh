#pragma once

#include "fastllm-cuda.cuh"

inline size_t FastllmCudaAlignBytes(size_t size, size_t align) {
    return ((size + align - 1) / align) * align;
}

inline bool FastllmCudaDataHasDenseStrides(const fastllm::Data &data) {
    if (data.dims.empty() || data.strides.size() != data.dims.size()) {
        return false;
    }
    uint64_t expected = 1;
    for (int i = (int)data.dims.size() - 1; i >= 0; i--) {
        if (data.dims[i] < 0 || data.strides[i] != expected) {
            return false;
        }
        if (data.dims[i] > 0 && expected > ~(uint64_t)0 / (uint64_t)data.dims[i]) {
            return false;
        }
        expected *= (uint64_t)data.dims[i];
    }
    return true;
}

inline bool FastllmCudaResolveDataDeviceId(const fastllm::Data &data,
                                            int &deviceId, bool capturing) {
    if (data.dataDevice != fastllm::DataDevice::CUDA ||
        data.dataDeviceIds.size() > 1) {
        return false;
    }
    if (data.cudaData == nullptr) {
        return false;
    }
    // cudaPointerGetAttributes is a synchronous pointer query and invalidates
    // an active stream capture. Whole-step graph paths run the identical
    // topology eagerly first, where the pointer/metadata agreement below is
    // checked. During capture allocations and device placement are frozen, so
    // the single-device metadata is the graph-safe source of truth. Ambiguous
    // views (no device id) still fail closed and use the eager fallback.
    if (capturing) {
        if (data.dataDeviceIds.size() != 1 || data.dataDeviceIds[0] < 0) {
            return false;
        }
        deviceId = data.dataDeviceIds[0];
        return true;
    }
    // Fake/view tensors may omit dataDeviceIds, and a reused view may retain a
    // stale id from its previous owner.  Resolve the allocation itself and,
    // when metadata is present, require both sources to agree.
    int pointerDevice = GetPointerDeviceId(data.cudaData);
    if (pointerDevice < 0 ||
        (!data.dataDeviceIds.empty() && data.dataDeviceIds[0] != pointerDevice)) {
        return false;
    }
    deviceId = pointerDevice;
    return true;
}

inline bool FastllmCudaResolveDataDeviceId(const fastllm::Data &data, int &deviceId) {
    return FastllmCudaResolveDataDeviceId(data, deviceId, FastllmCudaGraphIsCapturingFast());
}

inline bool FastllmCudaDataCanShareDevice(const fastllm::Data &reference,
                                          const fastllm::Data &other) {
    if (reference.multiDeviceData || other.multiDeviceData ||
        reference.dataDevice != fastllm::DataDevice::CUDA ||
        other.dataDevice != fastllm::DataDevice::CUDA ||
        reference.dataDeviceIds.size() > 1 || other.dataDeviceIds.size() > 1) {
        return false;
    }
    int referenceDevice = -1;
    int otherDevice = -1;
    return FastllmCudaResolveDataDeviceId(reference, referenceDevice) &&
           FastllmCudaResolveDataDeviceId(other, otherDevice) &&
           referenceDevice == otherDevice;
}
