#pragma once
#include <fastllm_runtime/adaptive_draft.h>

namespace fastllm {
class AdaptiveDraftWindow : public flrt::draft::AdaptiveDraftWindow<> {
public:
    void Reset(int limit, bool hybridTP = false) {
        // DSpark uses one lane. Extra verification rows can fetch host experts.
        flrt::draft::WindowPolicy policy;
        policy.capColdStep = false;
        if (hybridTP) {
            policy.initialSlope = 0.10;
            policy.residualLimit = 0.05;
        }
        flrt::draft::AdaptiveDraftWindow<>::Reset(limit, 1, policy);
    }
};
} // namespace fastllm
