#pragma once

#include "devices/cuda/deepseekv41-fusion.h"

namespace fastllm {
    struct V41DraftAttentionWeights {
        Data wq, woA, woB;
        const Data *sourceQ = nullptr, *sourceA = nullptr, *sourceB = nullptr;
        std::vector<int> devices;
    };

    struct V41DraftAttentionWorkspace {
        struct Rank {
            Data packet, query, table, attention, woA, partial, floatSum, sink;
            const uint8_t *queryScales = nullptr, *outputScales = nullptr;
        };
        std::shared_ptr<V41DraftAttentionWeights> weights;
        std::vector<std::unique_ptr<Rank>> ranks;
        std::vector<std::vector<int>> inputShapes;
        std::vector<int> devices;
        std::vector<size_t> offsets;
        Data windowShadow, windowValid;
        bool residentWindow = false;
        int bytes = 0;
        bool native = false;
        int heads = 0, groups = 0, rank = 0;
    };

}
