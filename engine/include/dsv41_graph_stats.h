#pragma once
#include <atomic>
#include <cstdint>
namespace dsv41 {
    inline std::atomic<uint64_t> graphCpuHits{0}, graphGpuHits{0}, graphMisses{0}, graphPromotions{0};
    inline std::atomic<uint64_t> decodeGraphs{0}, verifyGraphs{0}, draftGraphs{0};
}
