#pragma once
#include "verify_queue.h"
#include "devices/numas/numas.h"

namespace fastllm {
// All buffers belong to the caller's regular packed verifier workspace.
bool TryExl3Verify(AliveThreadPool &pool, const NumaConfig &config,
    Data **weights, const std::vector<NumasMoeGroupedGemmExpert> &groups,
    const std::vector<int> &routes, const float *scores, int topk, float limit,
    const float *input, float *rotated, float *gateUp, float *activation,
    float *downInput, float *output);
}
