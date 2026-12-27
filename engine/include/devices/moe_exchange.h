#pragma once
#include <fastllm_runtime/moe/exchange.h>
#include <cstdint>

namespace fastllm {
using flrt::moe::MoeExchangePlan;

// 1214 MXFP4: the three 128-expert draft layers occupy one target layer.
// Use the same record size and reservation for Hub, CLI and GPU import.
struct Block32Layout {
    static constexpr int layers = 40, experts = 384, hidden = 5120, inter = 2304;
    static constexpr uint64_t values = uint64_t(hidden) * inter / 2;
    static constexpr uint64_t stride = 3 * (values + values / 16);
    static constexpr int64_t layerMiB = stride * experts >> 20;
    static constexpr int64_t targetSlots(uint64_t bytes) {
        return int64_t(bytes / stride) - experts - 1; // Full draft plus rounding.
    }
    static constexpr bool fits(int64_t count, int64_t slots) {
        // Leave an unowned tail for the 4096-token prefill workspace.
        return count >= experts && count <= slots - 64 && slots < layers * experts;
    }
};
}
