#include "dsv41_io.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <sys/mman.h>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace dsv41 {
static LoadOptions settings;
void configureLoad(const LoadOptions &options) { settings = options; }
const LoadOptions &loadOptions() { return settings; }
namespace {
std::atomic<uint64_t> rounds{0}, draft{0}, hits{0};
std::atomic<uint64_t> steps{0}, targetNs{0}, draftNs{0};
struct StepSlot { std::atomic<uint64_t> target{0}, proposal{0}; };
StepSlot samples[stepCapacity];
struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};

#if defined(__linux__) && defined(O_DIRECT)
// Avoid a second, file-backed copy of a cold checkpoint. Probe the table
// itself for Engram, or the shard once per worker for smaller tensor reads.
// Sampling every projection creates thousands of short-lived VMAs while
// the other workers are registering packed matrices with CUDA.
bool cold(int fd, uint64_t offset, uint64_t size) {
    for (int i : {1, 4, 7}) {
        const auto pos = (offset + size / 8 * i) & ~uint64_t(4095);
        constexpr size_t span = 64 << 10;
        void *view = mmap(nullptr, span, PROT_NONE, MAP_PRIVATE, fd, off_t(pos));
        if (view == MAP_FAILED) return false;
        unsigned char pages[span / 4096];
        int rc = mincore(view, span, pages);
        munmap(view, span);
        if (rc || std::any_of(std::begin(pages), std::end(pages),
                              [](unsigned char p) { return (p & 1) != 0; })) return false;
    }
    return true;
}
int openCold(const std::string &path, int fd, const struct stat &st,
             uint64_t offset, uint64_t size, bool table) {
    constexpr uint64_t minimum = 64u << 20;
    if (!S_ISREG(st.st_mode) || st.st_size < off_t(minimum) || sysconf(_SC_PAGESIZE) != 4096) return -1;
    if (table) {
        if (size < minimum || !cold(fd, offset, size)) return -1;
    } else {
        if (size < (256u << 10)) return -1;
        struct Sample { dev_t dev; ino_t ino; off_t bytes; bool bypass; };
        static thread_local Sample last{};
        if (last.dev != st.st_dev || last.ino != st.st_ino || last.bytes != st.st_size)
            last = {st.st_dev, st.st_ino, st.st_size, cold(fd, 0, st.st_size)};
        if (!last.bypass) return -1;
    }
    int direct = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct < 0) return -1;
    struct stat other{};
    if (!fstat(direct, &other) && other.st_dev == st.st_dev && other.st_ino == st.st_ino &&
        other.st_size == st.st_size) return direct;
    close(direct);
    return -1;
}
#endif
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

// The caller owns an unpublished, writable final table. Each page has exactly
// one writer. No serial zero-fill or change in final table alignment.
static void readFile(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size, int concurrency) {
    if (!size) return;
    if (!dest) throw std::invalid_argument("null destination");
    File file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    struct stat st{};
    if (file.fd < 0 || fstat(file.fd, &st))
        throw std::system_error(errno, std::generic_category(), path);
    if (st.st_size < 0 || offset > uint64_t(st.st_size) || size > uint64_t(st.st_size) - offset)
        throw std::runtime_error("truncated weight range: " + path);
    constexpr uint64_t tile = 8 << 20;
    File direct{-1};
#if defined(__linux__) && defined(O_DIRECT)
    direct.fd = openCold(path, file.fd, st, offset, size, concurrency > 1);
#endif
    const unsigned n = std::min<uint64_t>(concurrency, 1+(size-1)/tile);
    std::atomic<uint64_t> cursor{0};
    std::atomic<int> error{0};
    auto work = [&] {
        // Safetensors payloads usually start a few hundred bytes into a page.
        // Keep only one aligned tile per loader, never a whole table.
        constexpr uint64_t align = 4096;
        // Reuse the aligned tile across all tensors assigned to this reader.
        static thread_local std::unique_ptr<void, decltype(&std::free)> scratch(nullptr, std::free);
        if (direct.fd >= 0 && !scratch) scratch.reset(std::aligned_alloc(align, tile + align));
        while (!error.load(std::memory_order_relaxed)) {
            uint64_t pos = cursor.fetch_add(tile, std::memory_order_relaxed);
            if (pos >= size) break;
            uint64_t end = std::min(pos+tile, size);
            if (direct.fd >= 0 && scratch) {
                const uint64_t skip = (offset + pos) % align, needed = end - pos + skip;
                const uint64_t request = (needed + align - 1) & ~(align - 1);
                const ssize_t got = pread(direct.fd, scratch.get(), request, off_t(offset+pos-skip));
                if (got >= ssize_t(needed)) {
                    std::memcpy(dest + pos, static_cast<uint8_t *>(scratch.get()) + skip, end - pos);
                    continue;
                }
                // Unsupported alignment, short read or interruption: retry
                // the entire tile from the original checked descriptor.
                scratch.reset();
            }
            while (pos < end) {
                ssize_t got = pread(file.fd, dest+pos, end-pos, off_t(offset+pos));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) { error.store(got ? errno : EIO); return; }
                pos += got;
            }
        }
    };
    std::vector<std::thread> threads;
    threads.reserve(n-1);
    try { for (unsigned i = 1; i < n; ++i) threads.emplace_back(work); }
    catch (const std::system_error&) { /* caller also drains any remaining tiles */ }
    work();
    for (auto& t : threads) t.join();
    if (int e = error.load()) throw std::system_error(e, std::generic_category(), path);
}
void readTensor(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size) {
    readFile(path, offset, dest, size, 1);
}
void readRange(const std::string& path, uint64_t offset, uint8_t* dest, uint64_t size) {
    readFile(path, offset, dest, size, std::clamp(settings.loadThreads/2, 1, 24));
}
}
