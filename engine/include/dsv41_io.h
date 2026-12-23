#pragma once
#include <cstdint>
#include <string>
namespace dsv41 {
extern int loadThreads;
extern bool mapEngram;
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
