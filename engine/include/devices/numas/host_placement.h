#pragma once
#include <algorithm>
#include <fastllm_runtime/host.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace fastllm::host {
using flrt::host::Topology;
using flrt::host::topology;
int defaultWorkers();
// Only for MoE device maps: plain CPU tensors must not change device.
std::map<std::string, int> moeDeviceMap(const std::map<std::string, int> &devices);
using flrt::host::pageSize;
using flrt::host::allocate;
using flrt::host::release;
using flrt::host::pinWorker;
using flrt::host::NodeSet;
using flrt::host::ScopedPolicy;
using flrt::host::matrixSpan;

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
