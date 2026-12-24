#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fastllm {
inline constexpr int kDiskLayerGroupRows = 6144;
bool DiskLayerPrefillSupported(int minRows);
// One streamed layer, valid only while its consecutive chunks are running.
// Each projection is read at most once; the disk reader joins its futures
// before returning to the scheduler. No persistent cache entries alias it.
struct DiskLayerWindow {
    inline static thread_local DiskLayerWindow *current = nullptr;
    uint8_t *base;
    size_t capacity, used = 0;
    std::vector<uint8_t *> parts;
    DiskLayerWindow(uint8_t *buffer, size_t size, size_t count)
        : base(buffer), capacity(size), parts(count) { current = this; }
    void finish() { current = nullptr; }
    ~DiskLayerWindow() { finish(); }
    DiskLayerWindow(const DiskLayerWindow &) = delete;
    DiskLayerWindow &operator=(const DiskLayerWindow &) = delete;
    uint8_t *reserve(size_t i, size_t bytes) {
        if (i >= parts.size() || bytes > capacity - used) return nullptr;
        parts[i] = base + used;
        used += bytes;
        return parts[i];
    }
};
}
