#include "devices/verify_plan.h"

namespace fastllm {
    // In a grouped verifier both branches reuse an expert's weights across
    // rows. The staged branch waits for the complete upload, not one record
    // at a time. It runs in parallel with CPU and resident work.
    int MoeDecodeOverlapScheduler::SelectGroupedMisses(int misses, int hits, int capacity, bool probe) const {
        const int limit = std::min(capacity, misses);
        if (limit <= 0) return 0;
        if (!cpuExpert.initialized) return misses > 1 ? 1 : 0;
        if (!copiedExpert.initialized || !stagedExpert.initialized) return 1;
        const double resident = hits * residentExpert.us;
        const double staged = copiedExpert.us + stagedExpert.us;
        double best = std::max(resident, misses * cpuExpert.us);
        int selected = 0;
        for (int n = 1; n <= limit; ++n) {
            const double cost = std::max({resident, (misses - n) * cpuExpert.us, n * staged});
            if (cost < best * .97) { best = cost; selected = n; }
        }
        if (probe) {
            if (!selected) return 1;
            if (selected == misses) return selected - 1;
        }
        return selected;
    }

    // In a compressed window, the CPU pays once for worker dispatch and
    // the GPU cannot process staged groups until the entire copy is done.
    // Repeated routes pay for one upload. Only shift work to PCIe if the
    // observed CPU completion time would drop enough to cover the transfer.
    static int BatchMisses(const MoeDecodeOverlapScheduler &cost, int hits,
                           int routes, const std::vector<int> &reuse, bool probe, bool perRoute, bool groupedCpu) {
        if (reuse.empty()) return 0;
        if (!cost.cpuExpert.initialized) return 0;
        if (!cost.copiedExpert.initialized || !cost.stagedExpert.initialized)
            return 1;
        const int initialRoutes = routes;
        const double resident = cost.residentExpert.us * hits;
        // A grouped CPU verifier streams one weight record per distinct
        // expert. Account separately for per-route GPU projections.
        const auto cpuUs = [&](int moved) {
            return groupedCpu ? (int(reuse.size()) - moved) * cost.cpuExpert.us : cost.DecodeCpuUs(routes);
        };
        double best = std::max(resident, cpuUs(0));
        int selected = 0;
        const int limit = std::min(int(reuse.size()), MoeDecodeScheduler::maxExperts);
        for (int i = 0; i < limit; ++i) {
            routes -= reuse[i];
            const double upload = (i + 1) * cost.copiedExpert.us;
            const double process = (perRoute ? initialRoutes - routes : i + 1) * cost.stagedExpert.us;
            const double finish = std::max(cpuUs(i + 1), std::max(upload, resident) + process);
            if (finish < (groupedCpu ? .97 : .90) * best) {
                selected = i + 1;
                best = finish;
            }
        }
        if (probe && !selected) return 1;
        if (probe && selected == int(reuse.size())) return selected - 1;
        return selected;
    }

    bool PlanVerification(const MoeDecodeOverlapScheduler &cost, bool grouped, bool probe,
                          int experts, int routes, const int *ids, const int *resident, VerifyPlan &out) {
        static thread_local VerifyScratch scratch;
        return PlanWithScratch(cost, grouped, probe, experts, routes, ids, resident, out, scratch);
    }

    bool PlanWithScratch(const MoeDecodeOverlapScheduler &cost, bool grouped, bool probe,
                         int experts, int routes, const int *ids, const int *resident,
                         VerifyPlan &out, VerifyScratch &scratch) {
        auto &[missed, reuse, position] = scratch;
        missed.clear();
        reuse.clear();
        position.assign(experts, -1);
        out.hits = 0;
        int activeRoutes = 0;
        for (int r = 0; r < routes; ++r) {
            const int e = ids[r];
            if (e < -1 || e >= experts)
                return false;
            out.staged[r] = -1;
            if (e < 0) { out.gpu[r] = -1; continue; }
            ++activeRoutes;
            out.gpu[r] = resident[r] >= 0 ? e : -1;
            if (resident[r] >= 0) { ++out.hits; continue; }
            if (position[e] < 0) {
                position[e] = int(missed.size());
                missed.push_back(e);
                reuse.push_back(1);
            } else ++reuse[position[e]];
        }
        for (size_t i = 0; i < missed.size(); ++i) for (size_t j = i + 1; j < missed.size(); ++j)
            if (reuse[j] > reuse[i]) { std::swap(reuse[i], reuse[j]); std::swap(missed[i], missed[j]); }
        if (out.upload != VerifyPlan::Upload::Pipelined)
            out.count = BatchMisses(cost, out.hits, activeRoutes - out.hits, reuse, probe,
                                    out.upload == VerifyPlan::Upload::BatchRoutes, grouped);
        else out.count = grouped ? cost.SelectGroupedMisses(missed.size(), out.hits, MoeDecodeScheduler::maxExperts, probe)
                           : std::min(MoeDecodeScheduler::maxExperts, cost.SelectMisses(missed.size(), out.hits, reuse.data(), probe));
        out.stagedRoutes = 0;
        for (int i = 0; i < out.count; ++i) {
            out.experts[i] = missed[i]; out.slots[i] = i;
            for (int r = 0; r < routes; ++r) if (ids[r] == missed[i]) {
                out.staged[r] = i; out.gpu[r] = ids[r]; ++out.stagedRoutes;
            }
        }
        out.active = activeRoutes;
        out.misses = int(missed.size());
        return true;
    }
}
