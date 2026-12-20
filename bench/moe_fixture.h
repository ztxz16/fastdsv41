#pragma once
#include <cstdint>
#include <cmath>
namespace dsv41 {
// Private, local replay files. All lengths are checked before using a file
// to size an allocation or address a device record. No runtime pointer on disk.
struct Fixture {
    uint32_t tag = 0x314f454d; // MEO1
    int32_t rows, hidden, inter, topk, count;
    uint64_t stride, down;
    float limit;
    uint32_t reserved = 0;
    int routes() const { return rows * topk; }
    bool valid() const {
        if (tag != 0x314f454d || reserved || rows < 2 || rows > 64 || hidden <= 0 ||
            hidden > 16384 || hidden % 64 || inter <= 0 || inter > 16384 || inter % 32 ||
            topk < 1 || topk > 16 || count < 1 || count > routes() || !std::isfinite(limit)) return false;
        const uint64_t bytes = uint64_t(hidden) * inter / 32 * 17;
        return down >= 2 * bytes && !(down % 16) && stride >= down && stride - down >= bytes &&
               !(stride % 16) && stride <= (uint64_t(2) << 30) / count;
    }
};
static_assert(sizeof(Fixture) == 48);
}
