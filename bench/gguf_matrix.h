#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gguf_lab {
// Local little-endian fixture. Payload: counts, offsets, tile experts,
// Q8_1 blocks (column-major), active weights, valid FP32 product rows.
struct Shape {
    static constexpr uint32_t kMagic = 0x314d4746;
    uint32_t magic;
    int32_t type, part, rows, capacity, active, experts, columns, width, stride, block;
    void check() const {
        if (magic!=kMagic || type<0 || (part!=0 && part!=1) || rows<1 || rows>1048576 ||
            capacity<16 || capacity>4096 || capacity%16 || active<16 || active>capacity || active%16 ||
            experts<1 || experts>16 || columns<256 || columns>8192 || columns%256 ||
            width<256 || width>8192 || width%256 || stride<1 || stride>columns || block!=144)
            throw std::runtime_error("invalid GGUF matrix shape");
    }
    size_t inputs() const { return size_t(capacity)*(columns/128)*block; }
    size_t weight() const { return size_t(width)*stride; }
    int validate(const int *counts,const int *offsets,const int *tiles) const {
        if (offsets[0]!=0 || offsets[experts]!=active) throw std::runtime_error("bad routing span");
        int valid=0;
        for (int e=0;e<experts;++e) {
            if (counts[e]<0 || counts[e]>active || offsets[e+1]>active ||
                offsets[e+1]!=offsets[e]+(counts[e]+15)/16*16)
                throw std::runtime_error("bad expert offsets");
            for (int i=offsets[e]/16;i<offsets[e+1]/16;++i)
                if (tiles[i]!=e) throw std::runtime_error("bad tile indices");
            valid+=counts[e];
        }
        return valid;
    }
};
static_assert(sizeof(Shape)==44 && sizeof(int)==4);
}
