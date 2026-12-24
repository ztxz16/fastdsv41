#pragma once

#include <cstddef>
#include <memory>

#include <vector>

namespace fastllm { class Data; }
namespace fastllm::cuda {
struct TieredMapping {
    std::shared_ptr<void> owner;
    int device = -1;
    size_t blocks = 0, stride = 0, ratio = 0;
};
struct ExpertLoan {
    virtual void reserve(size_t lane, size_t tokens) = 0;
    virtual ~ExpertLoan() = default;
};
std::weak_ptr<ExpertLoan> BindExpertLoan(const std::vector<std::vector<fastllm::Data *>> &weights,
    int device, const std::vector<TieredMapping> &mappings, size_t lanes);

// A single device-visible range. The split is rounded up to the physical
// mapping granule. The returned pointer owns both mappings and the VA.
std::shared_ptr<void> TieredBuffer(int device, size_t hot, size_t bytes,
                                   size_t &gpuBytes, size_t &hostBytes, TieredMapping *loan = nullptr);
}
