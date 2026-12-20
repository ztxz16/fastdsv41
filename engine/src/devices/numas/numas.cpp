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

    MachineNumaInfo::MachineNumaInfo() {
        const auto &topology = host::topology();
        nodeIds = topology.nodes;
        cpuIds = topology.cpus;
        numaCnt = (int)nodeIds.size();
        int defaultThreads = 0;
        for (const auto &cpus : cpuIds)
            defaultThreads += std::max(1, (int)cpus.size() / 2 - 2);
        const char *ftThreads = std::getenv("FT_THREADS");
        const int requested = ftThreads ? std::atoi(ftThreads) : 0;
        threads = requested > 0 ? requested :
            GetFastllmEnv().numaThreads > 0 ? numaCnt * GetFastllmEnv().numaThreads : defaultThreads;
        SetThreads(threads);
    }

    NumaConfig::NumaConfig (int threads, AliveThreadPool *pool, MachineNumaInfo *machineNumaInfo) {
        this->numaCnt = host::topology().shards(threads);
        const int per = threads / this->numaCnt;
        this->threads = per * this->numaCnt;
        std::fprintf(stderr, "HOST workers=%d shards=%d placement=%s\n", this->threads, this->numaCnt,
                     this->numaCnt > 1 ? "numa" : "local");
        if (this->numaCnt == 1) {
            this->threadIdToNumaDict.assign(threads, 0);
            this->numaToCpuDict.resize(1);
            for (int i=0; i<threads; ++i) this->numaToCpuDict[0].emplace_back(i,-1);
            return;
        }

        this->numaToCpuDict.resize(this->numaCnt);
        this->threadIdToNumaDict.resize(this->threads);
        int threadIdx = 0;

        for (int i = 0; i < this->numaCnt; i++) {
            std::vector<int> workerCpuIds = machineNumaInfo->cpuIds[i];
            if (std::getenv("FASTLLM_NUMAS_DISABLE_LLC_SPREAD") == nullptr) {
                workerCpuIds = SpreadCpusAcrossLastLevelCaches(workerCpuIds);
            }
            for (int j = 0; j < per; j++) {
                this->threadIdToNumaDict[threadIdx] = i;
                this->numaToCpuDict[i].push_back(
                    std::make_pair(threadIdx++, workerCpuIds[j % workerCpuIds.size()]));
            }
        }

        std::vector<fastllm::BindCPUOp*> ops;
        ops.resize(this->threads);
        for (int i = 0; i < this->numaCnt; i++) {
            for (int j = 0; j < this->numaToCpuDict[i].size(); j++) {
                ops[this->numaToCpuDict[i][j].first] = new BindCPUOp(this->numaToCpuDict[i][j].second, machineNumaInfo->nodeIds[i]);
            }
        }
        
        for (int i = 0; i < ops.size(); i++) {
            pool->PushOp(i, ops[i]);
        }

        for (int i = 0; i < ops.size(); i++) {
            pool->Wait(i);
            delete ops[i];
        }
    }
}
