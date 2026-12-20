#include "dsv41_io.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace dsv41 {
int loadThreads = 24;
namespace {
std::atomic<uint64_t> rounds{0}, draft{0}, hits{0};
struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};
}
Stats snapshot() { return {rounds.load(), draft.load(), hits.load()}; }
void record(int d, int h) {
    ++rounds;
    draft += d;
    hits += h;
}

// The caller owns an unpublished, writable final table. Each page has exactly
// one writer. No per-worker bounce buffer or serial zero-fill.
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
    const unsigned n = std::min<uint64_t>(concurrency, 1+(size-1)/tile);
    std::atomic<uint64_t> cursor{0};
    std::atomic<int> error{0};
    auto work = [&] {
        while (!error.load(std::memory_order_relaxed)) {
            uint64_t pos = cursor.fetch_add(tile, std::memory_order_relaxed);
            if (pos >= size) break;
            uint64_t end = std::min(pos+tile, size);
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
    readFile(path, offset, dest, size, std::clamp(loadThreads/2, 1, 24));
}
}
