#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <sys/resource.h>

namespace fastllm {
// Sealed inference must never obtain fresh mappings on a cache miss.
// Carve aligned records from one lifetime arena; best-fit preserves the
// larger contiguous blocks for mixed-quantization gate/up pairs.
class DiskPageArena {
    struct Span { size_t size; Span *next; };
    Span *head;
    // Gate/up and down alternate between a few different sizes. Reusing
    // whole records keeps a smaller projection from repeatedly splitting
    // the only span big enough for a larger projection.
    struct Bin { size_t bytes = 0; Span *free = nullptr; size_t count = 0; };
    std::array<Bin, 16> bins{};

    Bin *binFor(size_t bytes) {
        for (auto &b : bins) {
            if (b.bytes == bytes) return &b;
            if (!b.bytes) { b.bytes = bytes; return &b; }
        }
        return nullptr;
    }
    void coalesce(uint8_t *p, size_t bytes) {
        Span *left = nullptr;
        auto **pos = &head;
        while (*pos && uintptr_t(*pos) < uintptr_t(p)) {
            left = *pos;
            pos = &left->next;
        }
        auto *right = *pos;
        if (right && p + bytes == reinterpret_cast<uint8_t *>(right)) {
            bytes += right->size;
            right = right->next;
        }
        if (left && reinterpret_cast<uint8_t *>(left) + left->size == p) {
            left->size += bytes;
            left->next = right;
        } else *pos = new(p) Span{bytes, right};
    }
    std::mutex mutex;
public:
    DiskPageArena() {
        // Extra virtual space absorbs mixed-size fragmentation and in-flight
        // reads. Only touched pages are charged; resident admission is separate.
        size_t spare = 6ull << 30;
#ifdef RLIMIT_DATA
        // Leave room for the host slab and driver when a finite data
        // segment limit also covers anonymous mmaps. Do not change the
        // resident cache budget, or reduce slack on uncapped hosts.
        rlimit limit{};
        if (getrlimit(RLIMIT_DATA, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY &&
            GetMoeCpuCacheBytes() > limit.rlim_cur / 2)
            spare = 4ull << 30;
#endif
        const size_t bytes = GetMoeCpuCacheBytes() + spare;
        void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
#ifdef MADV_NOHUGEPAGE
        madvise(p, bytes, MADV_NOHUGEPAGE);
#endif
        head = new(p) Span{bytes, nullptr};
    }
    void *acquire(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto *b = binFor(bytes); b && b->free) {
            auto *p = b->free;
            b->free = p->next;
            --b->count;
            return p;
        }
        if (auto *p = take(bytes)) return p;
        // A different quantization mix may need this space. Only under
        // pressure merge all idle records back into the address-ordered list.
        for (auto &b : bins) {
            while (b.free) {
                auto *p = b.free;
                b.free = p->next;
                coalesce(reinterpret_cast<uint8_t *>(p), b.bytes);
            }
            b.bytes = b.count = 0;
        }
        auto *p = take(bytes);
        return p ? p : MAP_FAILED;
    }
private:
    void *take(size_t bytes) {
        Span **best = nullptr;
        for (auto **it = &head; *it; it = &(*it)->next) {
            const size_t n = (*it)->size;
            if (n >= bytes && (!best || n < (*best)->size)) best = it;
            if (n == bytes) break;
        }
        if (!best) return nullptr;
        auto *span = *best;
        if (span->size == bytes) {
            *best = span->next;
            return span;
        }
        span->size -= bytes;
        return reinterpret_cast<uint8_t *>(span) + span->size;
    }
public:
    void release(uint8_t *p, size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        if (auto *b = binFor(bytes); b && b->count < 128) {
            ++b->count;
            b->free = new(p) Span{bytes, b->free};
        } else coalesce(p, bytes);
    }
};
inline DiskPageArena &diskPageArena() {
    static auto *arena = new DiskPageArena;
    return *arena;
}

struct DiskWeightMappingCounters {
    inline static std::atomic<uint64_t> maps{0}, unmaps{0};
};

struct DiskWeightDeleter {
    size_t mappedBytes = 0;
    void operator()(uint8_t *p) const {
        if (mappedBytes) {
            diskPageArena().release(p, mappedBytes);
            DiskWeightMappingCounters::unmaps.fetch_add(1, std::memory_order_relaxed);
        } else delete[] p;
    }
};
using DiskWeightAllocation = std::unique_ptr<uint8_t[], DiskWeightDeleter>;

// Ordinary heap weights use this small exact-fit pool. Mapped GGUF
// projections go directly to DiskPageArena, which owns their full lifetime.
class DiskWeightBufferPool {
    struct Buffer { DiskWeightAllocation data; size_t bytes = 0; uint64_t age = 0; };
    std::array<Buffer, 64> buffers;
    std::mutex mutex;
    uint64_t (*budget)();
    size_t bytes = 0;
    uint64_t retiredHeapBytes = 0, reuses = 0, allocations = 0, clock = 0;
    void Drop(Buffer &b) {
        bytes -= b.bytes;
        retiredHeapBytes += b.bytes;
        b.data.reset(); b.bytes = 0; b.age = 0;
    }
    void TrimTo(uint64_t limit) {
        while (bytes > limit) {
            Buffer *oldest = nullptr;
            for (auto &b : buffers)
                if (b.data && (!oldest || b.age < oldest->age)) oldest = &b;
            Drop(*oldest);
        }
    }
public:
    explicit DiskWeightBufferPool(uint64_t (*budget)()) : budget(budget) {}
    DiskWeightAllocation Acquire(size_t required) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto &b : buffers) {
            if (!b.data || b.bytes != required) continue;
            ++reuses;
            bytes -= required;
            b.bytes = 0;
            b.age = 0;
            return std::move(b.data);
        }
        ++allocations;
        return nullptr;
    }
    bool Retain(DiskWeightAllocation &data, size_t allocated) {
        const uint64_t limit = budget();
        if (!data || data.get_deleter().mappedBytes || !allocated ||
            allocated > (16ULL << 20) || allocated > limit) return false;
        std::lock_guard<std::mutex> lock(mutex);
        TrimTo(limit - allocated);
        auto &slot = *std::min_element(buffers.begin(), buffers.end(),
            [](const Buffer &a, const Buffer &b) { return a.age < b.age; });
        if (slot.data) Drop(slot);
        slot.data = std::move(data); slot.bytes = allocated; slot.age = ++clock;
        bytes += allocated;
        return true;
    }
    uint64_t Clear() {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto &b : buffers) Drop(b);
        const uint64_t retired = retiredHeapBytes;
        retiredHeapBytes = 0;
        return retired;
    }
    uint64_t Trim() {
        std::lock_guard<std::mutex> lock(mutex);
        TrimTo(budget());
        const uint64_t retired = retiredHeapBytes;
        retiredHeapBytes = 0;
        return retired;
    }
    template<class T> void Stats(T &s) {
        std::lock_guard<std::mutex> lock(mutex);
        s.cpuWorkspaceBytes = bytes; s.cpuBufferReuses = reuses;
        s.cpuBufferAllocations = allocations;
        s.cpuBufferSplits = s.cpuBufferCoalesces = 0;
        s.cpuBufferMmaps = DiskWeightMappingCounters::maps.load(std::memory_order_relaxed);
        s.cpuBufferMunmaps = DiskWeightMappingCounters::unmaps.load(std::memory_order_relaxed);
    }
};
} // namespace fastllm
