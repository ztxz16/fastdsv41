#pragma once
#include <cstddef>
#include <cstdint>
namespace dsv41 {
// MXFP8 rows and the original planar E2M1/UE8M0 expert records.
bool packInput(const void *input, void *out, int rows, int cols);
bool launchGrouped(const void *input, void *activation, const uint8_t *records,
        const int32_t *slots, const int32_t *routes, const float *scores, float *out,
        int count, int hidden, int inter, int topk, size_t stride, size_t down,
        float limit, const float *silu);
}
