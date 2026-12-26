#include "devices/moe_prefill_policy.h"
#include "devices/verify_plan.h"
#include "devices/numas/verify_pipeline.h"

#include <cassert>
#include <thread>
#include <vector>

using fastllm::VerifyPipeline;

static void exercise(VerifyPipeline &queue, int shards, int groups, int gate, int down, int workers) {
    assert(VerifyPipeline::Fits(shards, groups));
    queue.Reset(shards, groups, gate);
    std::vector<int> inputs(groups * shards * gate, -1);
    std::vector<std::atomic<int>> seen(groups * shards * down);
    for (auto &v : seen) v.store(0);
    std::vector<std::thread> threads;
    for (int node = 0; node < shards; ++node) {
        for (int lane = 0; lane < workers; ++lane) {
            threads.emplace_back([&, node, lane] {
                for (int id = lane; id < groups * gate; id += workers) {
                    const int group = id / gate;
                    const int pos = (group * shards + node) * gate + id % gate;
                    if (lane == 0 && node == 0) std::this_thread::yield();
                    inputs[pos] = pos;
                    queue.Publish(group);
                }
                queue.Consume(node, groups * down, down, [&](int id) {
                    assert(id >= 0 && id < groups * down);
                    const int start = (id / down) * shards * gate;
                    for (int i = start; i < start + shards * gate; ++i) assert(inputs[i] == i);
                    ++seen[node * groups * down + id];
                });
            });
        }
    }
    for (auto &thread : threads) thread.join();
    for (auto &v : seen) assert(v.load() == 1);
}

static void scheduling() {
    fastllm::MoeDecodeOverlapScheduler s;
    assert(!s.SelectGroupedMisses(0, 5, 16, true));
    assert(!s.SelectGroupedMisses(1, 0, 16, false));
    assert(s.SelectGroupedMisses(12, 0, 16, false) == 1);
    s.cpuExpert.Observe(50);
    assert(s.SelectGroupedMisses(1, 0, 16, false) == 1);
    // 8 CPU experts take 400 us; even one complete upload plus
    // compute needs 410 us. Two uploads must finish before either runs.
    s.copiedExpert.Observe(380);
    s.stagedExpert.Observe(30);
    s.residentExpert.Observe(15);
    assert(!s.SelectGroupedMisses(8, 10, 16, false));
    assert(s.SelectGroupedMisses(8, 10, 16, true) == 1);
    assert(s.SelectGroupedMisses(14, 13, 16, false) == 1);
    assert(s.SelectGroupedMisses(20, 14, 16, false) == 2);
    assert(s.SelectGroupedMisses(20, 14, 1, false) == 1);
    assert(s.SelectGroupedMisses(20, 14, 0, true) == 0);
    assert(s.SelectGroupedMisses(11, 40, 16, false) == 0);
}

static void routes() {
    using namespace fastllm;
    MoeDecodeOverlapScheduler cost;
    int ids[] = {2, 0, 3, -1, 3, 1, 3, 1};
    int hit[] = {5, -1, -1, -1, -1, -1, -1, -1};
    int staged[8], gpu[8], experts[16], slots[16];
    VerifyPlan p{staged, gpu, experts, slots};
    for (bool grouped : {true, false}) {
        assert(PlanVerification(cost, grouped, false, 4, 8, ids, hit, p));
        assert(p.count == 1 && p.misses == 3 && p.stagedRoutes == 3);
        assert(p.active == 7 && p.hits == 1 && experts[0] == 3 && slots[0] == 0);
        for (int i=0; i<8; ++i) {
            assert(gpu[i] == (hit[i]>=0 || ids[i]==3 ? ids[i] : -1));
            assert(staged[i] == (ids[i]==3 ? 0 : -1));
        }
        assert(PlanVerification(cost, grouped, true, 4, 1, ids, hit, p));
        assert(p.count == 0 && p.misses == 0 && p.stagedRoutes == 0 && p.hits == 1);
        assert(!PlanVerification(cost, grouped, false, 3, 8, ids, hit, p));
    }
    // Lab workers retain scratch across module changes and rejected plans.
    VerifyScratch scratch;
    assert(!PlanWithScratch(cost, false, false, 3, 8, ids, hit, p, scratch));
    assert(PlanWithScratch(cost, false, false, 4, 8, ids, hit, p, scratch));
    assert(p.count == 1 && p.misses == 3 && p.stagedRoutes == 3 && experts[0] == 3);
    assert(PlanWithScratch(cost, true, false, 4, 1, ids, hit, p, scratch));
    assert(!p.count && !p.misses && !p.stagedRoutes && p.hits == 1);
    // Batch uploads use measured dispatch cost and count each distinct
    // transfer once. With a slow link, all nonresident work stays on CPU.
    p.upload = VerifyPlan::Upload::BatchExperts;
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p) && !p.count);
    cost.ObserveDecodeCpu(6, 360);
    cost.ObserveDecodeCpu(3, 215);
    cost.ObserveDecodeCpu(1, 145);
    cost.residentExpert.Observe(60);
    cost.copiedExpert.Observe(450);
    cost.stagedExpert.Observe(30);
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p));
    assert(!p.count && !p.stagedRoutes && gpu[2] == -1 && gpu[0] == 2);
    assert(PlanVerification(cost, false, true, 4, 8, ids, hit, p) && p.count == 1);
    cost.copiedExpert.Observe(115);
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p));
    assert(p.count == 1 && p.stagedRoutes == 3 && experts[0] == 3);
    assert(staged[2] == 0 && staged[4] == 0 && staged[6] == 0 && staged[3] == -1);
    assert(PlanVerification(cost, false, true, 4, 1, ids, hit, p) && !p.count);

    // Three routes can share a DMA, not necessarily the projection.
    cost.stagedExpert = {80, true};
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p) && p.count == 1);
    p.upload = VerifyPlan::Upload::BatchRoutes;
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p) && !p.count);
    cost.stagedExpert = {30, true};
    assert(PlanVerification(cost, false, false, 4, 8, ids, hit, p));
    assert(p.count == 1 && p.stagedRoutes == 3 && experts[0] == 3);

    // Three CPU groups, six routes. An upload saves only one CPU group
    // and requires three GPU projections, even when the weights are shared.
    cost.cpuExpert = {75, true};
    cost.copiedExpert = {160, true};
    assert(PlanVerification(cost, true, false, 4, 8, ids, hit, p) && !p.count);
    cost.copiedExpert = {100, true};
    assert(PlanVerification(cost, true, false, 4, 8, ids, hit, p));
    assert(p.count == 1 && p.stagedRoutes == 3 && experts[0] == 3);
}

static void prefillBudget() {
    using namespace fastllm;
    // A threshold cannot split a tie; maxCpuRoutes must reject the
    // whole group without changing the cost of pinned GPU work.
    const std::vector<MoePrefillExpertCost> routes{{4,false},{1,true},{4,false},{2,false}};
    const auto whole = PredictSingleGpuPrefillSplit(routes, 0.1, 2.);
    const auto limited = PredictSingleGpuPrefillSplit(routes, 0.1, 2., 9);
    const auto exact = PredictSingleGpuPrefillSplit(routes, 0.1, 2., 10);
    const auto none = PredictSingleGpuPrefillSplit(routes, 0.1, 2., 0);
    assert(whole.limit == 5 && whole.gpuMs == 2. && exact.limit == whole.limit);
    assert(limited.limit == 3 && limited.gpuMs == 6. && limited.cpuMs == 0.2);
    assert(none.limit == 1 && none.cpuMs == 0. && none.gpuMs == 8.);
}

int main() {
    prefillBudget();
    routes();
    scheduling();
    assert(VerifyPipeline::Fits(16, 64));
    assert(!VerifyPipeline::Fits(17, 64) && !VerifyPipeline::Fits(2, 65));
    assert(!VerifyPipeline::Fits(0, 1) && !VerifyPipeline::Fits(2, 0));
    VerifyPipeline queue;
    for (int i = 0; i < 20; ++i) {
        exercise(queue, 2, 64, 6, 14, 5);
        exercise(queue, 4, 3, 1, 2, 3);
        exercise(queue, 1, 1, 1, 1, 1);
        exercise(queue, 2, 7, 11, 3, 4);
    }
}
