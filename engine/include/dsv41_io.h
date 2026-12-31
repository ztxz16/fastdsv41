#pragma once
#include <cstdint>
#include <string>
#include <optional>
#include <climits>
namespace dsv41 {
// One model per process. Publish the validated settings before starting
// any load or inference workers; CLI parsing itself has no side effects.
struct LoadOptions {
    int loadThreads = 0, ep = 1, dspark = 5;
    uint64_t exchangeBudget = 0; // Bytes of resident Engram to defer until explicit TP placement.
    int exchangeLimit = INT_MAX; // auto; 0 disables exchange
    std::optional<float> confidence; // auto unless explicitly set (including zero)
    bool gpu = false, fast = true, mapEngram = false, cacheWeights = false, directExchange = false;
};
void configureLoad(const LoadOptions &options);
const LoadOptions &loadOptions();
void readTensor(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size);
void readRange(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size);
struct Stats {
    uint64_t rounds, draft, accepted; // nonempty verifier windows
    uint64_t steps, targetNs, draftNs; // all decode forwards, including anchor-only steps
};
Stats snapshot();
void record(int drafts, int accepted);
// Serial CLI diagnostics. Read after joining the request, before launching the next one.
struct StepTime { uint64_t targetNs, draftNs; };
constexpr uint64_t stepCapacity = 4096;
StepTime stepTime(uint64_t index);
void recordStep(uint64_t targetNs, uint64_t draftNs);
}
