#pragma once
#include <cmath>
#include <cstdint>

namespace dsv41 {
// Local test data: canonical EXL3 records, no pointers, no uninitialized padding.
// Followed by input (BF16), record indices, owners, scores, scored FP32 rows,
// then gate / up / down trellis and scales for each unique expert.
struct Exl3Fixture {
    uint32_t tag = 0x314c5845; // EXL1
    int32_t rows, hidden, mid, topk, count, gate, down;
    float limit;
    enum : int { cpu, resident, staged };
    int routes() const { return rows*topk; }
    uint64_t part(int b) const { return uint64_t(hidden)*mid*b/16 + 2*(hidden+mid); }
    uint64_t record() const { return 2*part(gate)+part(down); }
    uint64_t size() const {
        return sizeof(*this)+2*rows*hidden+uint64_t(routes())*(12+4*hidden)+count*record();
    }
    bool valid() const {
        auto bits=[](int b) { return b==4 || b==6 || b==8; };
        return tag==0x314c5845 && rows>=2 && rows<=8 && topk>=1 && topk<=8 &&
               hidden>0 && hidden<=8192 && !(hidden%128) && mid>0 && mid<=8192 && !(mid%128) &&
               count>=1 && count<=routes() && bits(gate) && bits(down) &&
               std::isfinite(limit) && size()<=(2ull<<30);
    }
};
static_assert(sizeof(Exl3Fixture)==36);
}
