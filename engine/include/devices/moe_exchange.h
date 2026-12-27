#pragma once
#include <fastllm_runtime/moe/exchange.h>
#include <algorithm>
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

// Single-reader duplex cache. One timing sample covers the entire admission
// batch, including writeback and the mirror tail. Costs are in microseconds.
struct MoeExchangeBudget {
    static constexpr int maximum = 32;
    double recordUs = 0, draftUs = 0, reuse = 0;
    uint64_t steps = 0, draftNs = 0, routes = 0, hits = 0;
    int previous = 0;
    double heat = 0;

    int Limit(double transferUs, double proposalUs, double extraHits,
              uint64_t lookups, uint64_t resident) {
        if (previous && transferUs > 0) {
            const double cost = transferUs / previous;
            recordUs = recordUs > 0 ? (3 * recordUs + cost) / 4 : cost;
        }
        // No consecutive proposal: do not count prefill, warmup or idle time.
        if (proposalUs <= 0 || !lookups || resident > lookups) {
            draftUs = reuse = 0;
            return maximum;
        }
        // A proposal can itself stall behind DMA. Do not expand the next
        // transfer in proportion to a single such stall.
        draftUs = draftUs > 0 ? (3 * draftUs + std::min(proposalUs, 2 * draftUs)) / 4 : proposalUs;
        if (previous) reuse = (2 * reuse + std::clamp(extraHits / previous, 0., 2.)) / 3;
        if (recordUs <= 0) return maximum;
        // Spend only the draft window at >=75% hits. Scale extra work
        // with miss pressure and observed reuse, never above the old cap.
        const double pressure = std::clamp(3. - 4. * resident / lookups, 0., 1.);
        const double windows = 1 + 6 * pressure * std::min(1., reuse);
        return int(std::clamp(draftUs * windows / recordUs + .5, 1., double(maximum)));
    }
};
}
