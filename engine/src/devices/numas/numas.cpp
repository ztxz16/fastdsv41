#include "numas.h"
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>

namespace fastllm {
    static bool ReadSysfsInt(const std::string &path, int &value) {
        std::ifstream input(path);
        input >> value;
        return !input.fail();
    }

    static std::vector<int> SpreadCpusAcrossLastLevelCaches(
            const std::vector<int> &cpuIds) {
        struct CoreGroup {
            std::vector<int> cpuIds;
        };
        struct CacheGroup {
            std::vector<CoreGroup> cores;
            std::map<int, int> coreToIndex;
        };

        std::vector<CacheGroup> caches;
        std::map<int, int> cacheToIndex;
        for (int cpuId : cpuIds) {
            const std::string cpuPath =
                "/sys/devices/system/cpu/cpu" + std::to_string(cpuId);
            int cacheId = -1;
            int coreId = -1;
            if (!ReadSysfsInt(cpuPath + "/cache/index3/id", cacheId) ||
                !ReadSysfsInt(cpuPath + "/topology/core_id", coreId)) {
                return cpuIds;
            }

            auto cacheIt = cacheToIndex.find(cacheId);
            if (cacheIt == cacheToIndex.end()) {
                int cacheIndex = (int)caches.size();
                cacheToIndex[cacheId] = cacheIndex;
                caches.emplace_back();
                cacheIt = cacheToIndex.find(cacheId);
            }
            CacheGroup &cache = caches[cacheIt->second];
            auto coreIt = cache.coreToIndex.find(coreId);
            if (coreIt == cache.coreToIndex.end()) {
                int coreIndex = (int)cache.cores.size();
                cache.coreToIndex[coreId] = coreIndex;
                cache.cores.emplace_back();
                coreIt = cache.coreToIndex.find(coreId);
            }
            cache.cores[coreIt->second].cpuIds.push_back(cpuId);
        }

        if (caches.size() <= 1) {
            return cpuIds;
        }

        size_t maxCores = 0;
        size_t maxThreadsPerCore = 0;
        for (const CacheGroup &cache : caches) {
            maxCores = std::max(maxCores, cache.cores.size());
            for (const CoreGroup &core : cache.cores) {
                maxThreadsPerCore =
                    std::max(maxThreadsPerCore, core.cpuIds.size());
            }
        }

        std::vector<int> spreadCpuIds;
        spreadCpuIds.reserve(cpuIds.size());
        // Select one physical core from every LLC before taking the next core
        // from an already-used LLC.  SMT siblings are considered only after
        // every physical core has been selected.
        for (size_t sibling = 0; sibling < maxThreadsPerCore; sibling++) {
            for (size_t core = 0; core < maxCores; core++) {
                for (const CacheGroup &cache : caches) {
                    if (core < cache.cores.size() &&
                        sibling < cache.cores[core].cpuIds.size()) {
                        spreadCpuIds.push_back(
                            cache.cores[core].cpuIds[sibling]);
                    }
                }
            }
        }
        return spreadCpuIds.size() == cpuIds.size() ? spreadCpuIds : cpuIds;
    }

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

        const bool spread = numaCnt > 1 && !std::getenv("FASTLLM_NUMAS_DISABLE_LLC_SPREAD");
        numaToCpuDict.resize(numaCnt);
        threadIdToNumaDict.reserve(threads);
        std::vector<BindCPUOp> bindings;
        if (numaCnt > 1) bindings.reserve(threads);
        for (int node = 0; node < numaCnt; ++node) {
            auto &team = numaToCpuDict[node];
            team.reserve(per);
            std::vector<int> cpus;
            if (numaCnt > 1)
                cpus = spread ? SpreadCpusAcrossLastLevelCaches(topology.cpus[node]) : topology.cpus[node];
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
