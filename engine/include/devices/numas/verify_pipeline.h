#pragma once

#include <atomic>
#include <cstddef>

namespace fastllm {

// One producer group spans all NUMA shards of an expert. The submitting
// thread resets these counters only after joining all workers of the last call.
class VerifyPipeline {
    struct alignas(64) Counter { std::atomic<int> value{0}; };
    static constexpr int nodes = 16, groups = 64;
    Counter ready[groups], next[nodes];
    int required = 0;

public:
    static bool Fits(int shards, std::size_t experts) {
        return shards > 0 && shards <= nodes && experts > 0 && experts <= groups;
    }

    void Reset(int shards, std::size_t experts, int gateChunks) {
        required = shards * gateChunks;
        for (int i = 0; i < shards; ++i) next[i].value.store(0, std::memory_order_relaxed);
        for (std::size_t i = 0; i < experts; ++i) ready[i].value.store(0, std::memory_order_relaxed);
    }

    void Publish(int expert) {
        ready[expert].value.fetch_add(1, std::memory_order_release);
    }

    template<class Work>
    void Consume(int shard, int tasks, int chunks, Work work) {
        int previous = -1;
        for (;;) {
            const int id = next[shard].value.fetch_add(1, std::memory_order_relaxed);
            if (id >= tasks) return;
            const int expert = id / chunks;
            if (expert != previous) {
                // All updates are RMWs, so acquiring the last value observes
                // the release sequence from every producer of this expert.
                while (ready[expert].value.load(std::memory_order_acquire) != required) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                previous = expert;
            }
            work(id);
        }
    }
};
} // namespace fastllm
