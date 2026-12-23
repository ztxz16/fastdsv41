#pragma once
#include "host_placement.h"
#include "fastllm.h"

namespace fastllm {
    // One worker layout for host experts. A single shard has no CPU binding.
    struct NumaConfig {
        int numaCnt = 1;
        int threads = -1;
        std::vector<std::vector<std::pair<int, int>>> numaToCpuDict; // shard -> (worker, CPU)
        std::vector<int> threadIdToNumaDict;

        NumaConfig() = default;
        NumaConfig(int workers, AliveThreadPool &pool, bool unbound);
    };

    AliveThreadPool *GetHostMoePool();
    NumaConfig *GetNumaConfig();
    int GetNumasPhysicalNode(int logicalNode);

    void* allocate_aligned_numa(size_t size, int node);
    void free_aligned_numa(void* aligned_ptr, size_t size);
}
