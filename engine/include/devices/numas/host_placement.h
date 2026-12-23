#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace fastllm::host {
// One host backend. A single logical shard never applies a memory policy.
struct Topology {
    std::vector<int> nodes;
    std::vector<std::vector<int>> cpus;
    int shards(int workers) const;
    int nodeForCpu(int cpu) const;
};
const Topology &topology();
int defaultWorkers(int perNode);
// Only for MoE device maps: plain CPU tensors must not change device.
std::map<std::string, int> moeDeviceMap(const std::map<std::string, int> &devices);
std::size_t pageSize();
void *allocate(std::size_t bytes, int physicalNode = -1);
void release(void *base, std::size_t bytes);
bool pinWorker(int cpu, int physicalNode);

struct NodeSet {
    static constexpr unsigned bits = 8 * sizeof(unsigned long);
    std::array<unsigned long, 1024 / bits> words{};
    bool add(int node);
    bool has(int node) const;
    bool bind(void *data, std::size_t bytes, bool migrate = false, bool interleave = false) const;
};

// Only loader threads change their temporary first-touch policy. A failed
// bind can fall back to per-range placement without changing other workers.
class ScopedPolicy {
    NodeSet saved;
    int mode = -1;
    bool changed = false;
public:
    ScopedPolicy();
    ScopedPolicy(const ScopedPolicy &) = delete;
    ScopedPolicy &operator=(const ScopedPolicy &) = delete;
    bool bind(const NodeSet &nodes);
    bool restore();
    ~ScopedPolicy();
};

inline bool matrixSpan(std::size_t shard, int count, std::size_t &stride, std::size_t &bytes) {
    const auto page = pageSize();
    if (count <= 0 || !shard || !page || shard > SIZE_MAX - page) return false;
    stride = (shard + page - 1) / page * page;
    if (std::size_t(count-1) > (SIZE_MAX-shard)/stride) return false;
    bytes = std::size_t(count-1)*stride + shard;
    return true;
}

// Each complete 32-element block stores 16 weight bytes followed by its scale.
inline uint8_t PackHostBlock32Row(int columns, const uint8_t *src,
                                  const uint8_t *scales, uint8_t *dst) {
    const int blocks = columns / 32;
    uint8_t maxScale = 0;
    for (int block = 0; block < blocks; ++block) {
        memcpy(dst, src + size_t(block) * 16, 16);
        dst[16] = scales[block];
        maxScale = std::max(maxScale, scales[block]);
        dst += 17;
    }
    if (columns % 32) {
        memset(dst, 0, 16);
        memcpy(dst, src + size_t(blocks) * 16, (columns % 32 + 1) / 2);
        dst[16] = scales[blocks];
        maxScale = std::max(maxScale, scales[blocks]);
    }
    return maxScale;
}

} // namespace fastllm::host
