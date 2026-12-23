#pragma once
#include "devices/moe_decode_scheduler.h"

namespace fastllm {
// The caller owns the route arrays and maxExperts staging slots. Only publish
// this plan after the CPU worker has validated every ID and filled all slots.
struct VerifyPlan {
    int *staged, *gpu, *experts, *slots;
    int hits = 0, active = 0, misses = 0, count = 0, stagedRoutes = 0;
    // A batch uploads unique weights; the projection may still run per route.
    enum class Upload { Pipelined, BatchExperts, BatchRoutes };
    Upload upload = Upload::Pipelined;
};
struct VerifyScratch {
    std::vector<int> missed, reuse, position;
};
bool PlanWithScratch(const MoeDecodeOverlapScheduler &cost, bool grouped, bool probe,
                     int experts, int routes, const int *ids, const int *resident,
                     VerifyPlan &out, VerifyScratch &scratch);
bool PlanVerification(const MoeDecodeOverlapScheduler &cost, bool grouped, bool probe,
                      int experts, int routes, const int *ids, const int *resident, VerifyPlan &out);
}
