#pragma once
#include <type_traits>
#include "devices/cuda/fastllm-mxfp8-activation.cuh"
namespace v41_mxfp8 {
using BF = __nv_bfloat16;
// Store one 16-output by 32-input tile in the BF16 MMA operand order.
// One power-of-two scale covers the tile; reject weights that do not round-trip.
static __global__ void PackWoA(const BF *weight, uint2 *packed, uint8_t *scales, int columns, int *inexact) {
    const int lane = threadIdx.x % 32, half = threadIdx.x / 32;
    const int row = blockIdx.y * 16 + lane / 4, k = blockIdx.x * 32 + half * 16 + (lane % 4) * 2;
    float values[8], maximum = 0.f;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const size_t index = size_t(row + (pair % 2) * 8) * columns + k + (pair / 2) * 8;
        const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(weight + index));
        values[pair * 2] = v.x; values[pair * 2 + 1] = v.y;
        maximum = fmaxf(maximum, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    for (int delta = 16; delta; delta >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    __shared__ float peaks[2];
    if (!lane) peaks[half] = maximum;
    __syncthreads();
    const float peak = fmaxf(peaks[0], peaks[1]);
    const unsigned bits = __float_as_uint(peak / 448.f);
    const unsigned biased = max(1u, min(254u, (bits >> 23) + unsigned((bits & 0x7fffffu) != 0)));
    const float scale = __uint_as_float(unsigned(biased) << 23);
    uint2 words{};
    auto *codes = reinterpret_cast<uint8_t *>(&words);
    bool exact = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_fp8_e4m3 code(values[i] / scale);
        codes[i] = code.__x;
        exact &= isfinite(values[i]) && __float_as_uint(float(code) * scale) == __float_as_uint(values[i]);
    }
    const size_t tile = size_t(blockIdx.y) * (columns / 32) + blockIdx.x;
    packed[tile * 64 + threadIdx.x] = words;
    if (!threadIdx.x) scales[tile] = biased;
    if (__any_sync(0xffffffff, !exact) && !lane) atomicExch(inexact, 1);
}
// Each warp covers 16 output channels and eight rows of one K partition.
template <int Warps, int Unroll, typename Output>
__device__ __forceinline__ void ProjectTile(const BF *input, const unsigned char *weight, const unsigned char *ws, Output *out,
                                int rows, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 &&                                                            \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, q = lane % 4, col = blockIdx.x * 16 + g;
    const int firstRow = blockIdx.y * 8;
    input += size_t(firstRow) * k;
    out += size_t(firstRow) * n;
    rows = min(8, rows - firstRow);
    float d[4] = {};
#pragma unroll Unroll
    for (int kg = warp; kg < k / 32; kg += Warps) {
        uint4 v = {};
        if (g < rows)
            v = *reinterpret_cast<const uint4 *>(input + g * k + kg * 32 + q * 8);
        unsigned sx;
        uint2 packed =
            fastllm_mxfp8::PackActivation(reinterpret_cast<const __nv_bfloat162 *>(&v), sx, 0xffffffff, true);
        // Convert the contiguous eight-byte lane layout to the two four-byte MMA operands.
        auto low = __shfl_sync(0xffffffff, packed.x, g * 4 + q / 2);
        auto high = __shfl_sync(0xffffffff, packed.y, g * 4 + q / 2);
        unsigned b0 = (q & 1) ? high : low;
        low = __shfl_sync(0xffffffff, packed.x, g * 4 + 2 + q / 2);
        high = __shfl_sync(0xffffffff, packed.y, g * 4 + 2 + q / 2);
        unsigned b1 = (q & 1) ? high : low;
        const auto *a = reinterpret_cast<const unsigned *>(weight + size_t(col) * k + kg * 32 + q * 4);
        const auto *h = a + 8 * k / 4;
        // The validated weight-scale table uses the cuBLASLt 128x4 swizzle.
        // All sixteen channels in this output tile share the same 32x32 scale.
        const int row = blockIdx.x * 16;
        unsigned sw = ws[(size_t(row / 128) * (k / 128) + kg / 4) * 512 + (row % 128) / 32 * 4 + kg % 4];
        unsigned short z = 0;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3."
                     "f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%12},{%11,%11};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(h[0]), "r"(a[4]), "r"(h[4]), "r"(b0), "r"(b1), "r"(sw), "h"(z), "r"(sx));
    }
    __shared__ float partial[Warps][128];
#pragma unroll
    for (int i = 0; i < 4; i++)
        partial[warp][(q * 2 + i % 2) * 16 + g + i / 2 * 8] = d[i];
    __syncthreads();
    for (int i = threadIdx.x; i < rows * 16; i += blockDim.x) {
        float sum = 0;
#pragma unroll
        for (int j = 0; j < Warps; j++)
            sum += partial[j][i];
        auto &value = out[(i / 16) * n + blockIdx.x * 16 + i % 16];
        if constexpr (std::is_same_v<Output, float>) value = sum;
        else value = __float2bfloat16_rn(sum);
    }
#endif
}

template <int Warps, typename Output>
__global__ void FusedProjection(const BF *input, const unsigned char *weight, const unsigned char *ws, Output *out,
                                int rows, int n, int k) {
    ProjectTile<Warps, 1>(input, weight, ws, out, rows, n, k);
}
} // namespace v41_mxfp8
