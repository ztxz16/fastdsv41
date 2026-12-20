#pragma once
#include "host_placement.h"
#include "fastllm.h"

namespace fastllm {
    struct MachineNumaInfo {
        int numaCnt = 1;
        int threads = -1;
        std::vector<int> nodeIds; // logical expert shard -> physical NUMA node
        std::vector <std::vector <int> > cpuIds; // { numaId -> {cpuId} }

        MachineNumaInfo ();
    };

    struct NumaConfig {
        int numaCnt = 1;
        int threads = -1;
        std::vector <std::vector <std::pair <int, int> > > numaToCpuDict; // { numaId -> {(threadId, cpuId)} }
        std::vector <int> threadIdToNumaDict; // {threadId -> numaId}

        NumaConfig () {}
        
        NumaConfig (int threads, AliveThreadPool *pool, MachineNumaInfo *machineNumaInfo);
    };

    int GetNumasPhysicalNode(int logicalNode);

    void* allocate_aligned_numa(size_t size, int node);
    void free_aligned_numa(void* aligned_ptr, size_t size);
}
