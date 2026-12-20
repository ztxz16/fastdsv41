#include "dsv41_capture.h"
#include "dsv41_memory.h"
#include "../../bench/moe_fixture.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>
#include <vector>

namespace dsv41 {
namespace {
std::atomic<bool> armed{false};
std::string destination;
}
void beginCapture(const std::string &path) {
    if (sealed() || armed || path.empty()) throw std::logic_error("invalid capture state");
    destination = path;
    armed = true;
}
void endCapture() {
    if (armed.exchange(false)) throw std::runtime_error("no grouped verifier in --warm");
}
bool capturing() { return armed.load(std::memory_order_relaxed); }

void captureGrouped(int rows, int hidden, int inter, int topk, size_t stride, size_t down,
                    float limit, const void *input, const int *ids, const float *scores,
                    const int *resident, const int *staged, const uint8_t *records,
                    const uint8_t *uploads, const float *partial) {
    if (sealed() || rows > 64 || !armed) return;
    const int n = rows * topk;
    std::vector<const uint8_t *> unique;
    std::vector<int> slots(n, -1);
    for (int i=0; i<n; ++i) {
        if (resident[i]<0 && staged[i]<0) continue;
        const auto *p = resident[i]>=0 ? records + stride*resident[i] : uploads + stride*staged[i];
        auto it = std::find(unique.begin(), unique.end(), p);
        slots[i] = int(it-unique.begin());
        if (it == unique.end()) unique.push_back(p);
    }
    if (unique.empty() || !armed.exchange(false)) return;
    Fixture header{0x314f454d, rows, hidden, inter, topk, int(unique.size()), stride, down, limit};
    if (!header.valid()) throw std::runtime_error("unsupported grouped fixture shape");
    // Do not overwrite another capture, follow a symlink, or expose weight data.
    int fd = open(destination.c_str(), O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC, 0600);
    if (fd < 0) throw std::runtime_error("cannot create new private MoE fixture");
    try {
        auto writeAll = [fd](const void *p, size_t bytes) {
            auto *b = static_cast<const uint8_t *>(p);
            while (bytes) {
                ssize_t r = write(fd, b, bytes);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) throw std::runtime_error("fixture write failed");
                bytes -= r; b += r;
            }
        };
        auto download = [](void *dst, const void *src, size_t size) {
            if (cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("fixture download failed");
        };
        writeAll(&header, sizeof(header));
        writeAll(input, size_t(rows)*hidden*2);
        writeAll(ids, n*sizeof(int));
        writeAll(scores, n*sizeof(float));
        writeAll(slots.data(), n*sizeof(int));
        writeAll(resident, n*sizeof(int));
        writeAll(staged, n*sizeof(int));
        std::vector<float> out(size_t(n)*hidden);
        download(out.data(), partial, out.size()*sizeof(float));
        for (int i=0; i<n; ++i) if (slots[i]<0)
            std::fill_n(out.data()+i*hidden, hidden, 0.f);
        writeAll(out.data(), out.size()*sizeof(float));
        std::vector<uint8_t> buffer(stride);
        const size_t matrix = size_t(hidden)*inter/32*17;
        for (const auto *p : unique) {
            // Avoid persisting uninitialized alignment padding.
            download(buffer.data(), p, 2*matrix);
            download(buffer.data()+down, p+down, matrix);
            writeAll(buffer.data(), stride);
        }
        if (close(fd)) { fd=-1; throw std::runtime_error("fixture close failed"); }
    } catch (...) {
        if (fd >= 0) close(fd);
        unlink(destination.c_str());
        throw;
    }
    fprintf(stderr, "CAPTURED grouped rows=%d routes=%d experts=%d\n", rows, n, header.count);
}
}
