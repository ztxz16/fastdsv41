#include "dsv41_io.h"
#include <fastllm_runtime/file.h>
#include <fastllm_runtime/range.h>
#include <algorithm>
#include <atomic>
#include <system_error>

namespace dsv41 {
static LoadOptions settings;
void configureLoad(const LoadOptions &options) { settings = options; }
const LoadOptions &loadOptions() { return settings; }
namespace {
std::atomic<uint64_t> rounds{0}, draft{0}, hits{0};
std::atomic<uint64_t> steps{0}, targetNs{0}, draftNs{0};
struct StepSlot { std::atomic<uint64_t> target{0}, proposal{0}; };
StepSlot samples[stepCapacity];
}
Stats snapshot() {
    // record() publishes draft before hits. Read in reverse order so a
    // concurrent verifier cannot report more accepted than proposed.
    const auto accepted = hits.load();
    return {rounds.load(), draft.load(), accepted, steps.load(), targetNs.load(), draftNs.load()};
}
void recordStep(uint64_t target, uint64_t proposal) {
    targetNs += target;
    draftNs += proposal;
    auto &slot = samples[steps.fetch_add(1) % stepCapacity];
    slot.target.store(target, std::memory_order_relaxed);
    slot.proposal.store(proposal, std::memory_order_relaxed);
}
StepTime stepTime(uint64_t index) {
    const auto &slot = samples[index % stepCapacity];
    return {slot.target.load(std::memory_order_relaxed), slot.proposal.load(std::memory_order_relaxed)};
}
void record(int d, int h) {
    ++rounds;
    draft += d;
    hits += h;
}

void readTensor(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size) {
    // Repeated local builds can reuse reclaimable file pages. Keep the
    // cold direct-I/O path by default and never preload Engram this way.
    if (!settings.cacheWeights || !size) {
        flrt::io::readWeightRange(path, offset, dest, size, 1);
        return;
    }
    const int fd = flrt::io::openRead(path);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    const bool ok = flrt::io::readExact(fd, dest, size, offset);
    const int error = errno;
    flrt::io::closeRead(fd);
    if (!ok) throw std::system_error(error, std::generic_category(), path);
}
void readRange(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size) {
    flrt::io::readWeightRange(path, offset, dest, size, std::clamp(settings.loadThreads/2, 1, 24));
}
}
