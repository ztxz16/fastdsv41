#pragma once

#include <cstddef>
#include <memory>

namespace fastllm::cuda {
// A single device-visible range. The split is rounded up to the physical
// mapping granule. The returned pointer owns both mappings and the VA.
std::shared_ptr<void> TieredBuffer(int device, size_t hot, size_t bytes,
                                   size_t &gpuBytes, size_t &hostBytes);
}
