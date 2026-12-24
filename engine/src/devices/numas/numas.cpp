#include "numas.h"
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace fastllm {
    int GetNumasPhysicalNode(int logicalNode) {
        return host::topology().nodes.at(logicalNode);
    }

    bool HostMoeIsUnbound();
    struct PageAlignedAllocations {
        std::mutex mutex;
        std::unordered_map<void *, size_t> mappings;
    };
    static PageAlignedAllocations &GetPageAlignedAllocations() {
        static auto *allocations = new PageAlignedAllocations;
        return *allocations;
    }

    // Keep ownership by base, not by current placement. A caller may free a
    // buffer from another thread and some legacy callers include alignment slop.
    void* allocate_aligned_numa(size_t size, int node) {
        const int physical = !HostMoeIsUnbound() && host::topology().shards(GetThreads()) > 1
                             ? GetNumasPhysicalNode(node) : -1;
        auto &allocations = GetPageAlignedAllocations();
        void *base = host::allocate(size, physical);
        if (!base) return nullptr;
        try {
            std::lock_guard<std::mutex> lock(allocations.mutex);
            allocations.mappings.emplace(base, size);
        } catch (...) {
            host::release(base, size);
            throw;
        }
        return base;
    }

    void free_aligned_numa(void *ptr, size_t) {
        if (!ptr) return;
        auto &allocations = GetPageAlignedAllocations();
        size_t bytes;
        {
            std::lock_guard<std::mutex> lock(allocations.mutex);
            auto it = allocations.mappings.find(ptr);
            if (it == allocations.mappings.end()) {
                std::fprintf(stderr, "Unrecognized host MoE allocation\n");
                return;
            }
            bytes = it->second;
            allocations.mappings.erase(it);
        }
        host::release(ptr, bytes);
    }

    struct BindCPUOp : MultiThreadBaseOp {
        int cpuId, numaId;
        BindCPUOp(int cpu, int node) : cpuId(cpu), numaId(node) {}
        void Run() override {
            if (!host::pinWorker(cpuId, numaId))
                std::fprintf(stderr, "Host worker: cannot bind CPU %d to node %d\n", cpuId, numaId);
        }
    };

    NumaConfig::NumaConfig(int workers, AliveThreadPool &pool, bool unbound) {
        const auto &topology = host::topology();
        numaCnt = unbound ? 1 : topology.shards(workers);
        const int per = workers / numaCnt;
        threads = per * numaCnt;
        if (!unbound)
            std::fprintf(stderr, "HOST workers=%d shards=%d placement=%s\n",
                         threads, numaCnt, numaCnt > 1 ? "numa" : "local");

        numaToCpuDict.resize(numaCnt);
        threadIdToNumaDict.reserve(threads);
        std::vector<BindCPUOp> bindings;
        if (numaCnt > 1) bindings.reserve(threads);
        for (int node = 0; node < numaCnt; ++node) {
            auto &team = numaToCpuDict[node];
            team.reserve(per);
            std::vector<int> cpus;
            if (numaCnt > 1)
                cpus = topology.cpus[node];
            for (int i = 0; i < per; ++i) {
                const int cpu = cpus.empty() ? -1 : cpus[i % cpus.size()];
                team.emplace_back(node * per + i, cpu);
                threadIdToNumaDict.push_back(node);
                if (numaCnt > 1) bindings.emplace_back(cpu, topology.nodes[node]);
            }
        }

        // Submit only after storage is stable. Local workers keep their inherited mask.
        for (int i = 0; i < int(bindings.size()); ++i) pool.PushOp(i, &bindings[i]);
        for (int i = 0; i < int(bindings.size()); ++i) pool.Wait(i);
    }
}
