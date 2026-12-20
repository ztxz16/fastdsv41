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

    bool PlanVerification(const MoeDecodeOverlapScheduler &cost, bool grouped, bool probe,
                          int experts, int routes, const int *ids, const int *resident, VerifyPlan &out) {
        static thread_local std::vector<int> missed, reuse, position;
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
        out.count = grouped ? cost.SelectGroupedMisses(missed.size(), out.hits, MoeDecodeScheduler::maxExperts, probe)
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
