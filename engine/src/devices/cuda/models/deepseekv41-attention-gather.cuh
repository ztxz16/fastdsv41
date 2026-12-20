#pragma once
#include "devices/cuda/fastllm-v41-full-decode.h"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace fastllm_v41_gather {
using bf16 = __nv_bfloat16;

// Keep the half conversion and the BF16 multiply separate, as in packed MLA.
// Use the CUDA intrinsics here so the full-plan TU needs no FlashInfer headers.
__device__ inline __nv_bfloat162 DecodePair(uint32_t bits, bool fp4) {
    __half2 h = fp4 ? __nv_cvt_fp4x2_to_halfraw2(uint8_t(bits), __NV_E2M1) :
                      __nv_cvt_fp8x2_to_halfraw2(uint16_t(bits), __NV_E4M3);
    return __float22bfloat162_rn(__half22float2(h));
}

__device__ inline void DecodeAttentionKVVector(const uint8_t *src, int d,
        bool compressed, bf16 *output) {
    uint64_t raw = 0;
    __nv_bfloat162 scale = __floats2bfloat162_rn(0.f, 0.f);
    if (src) {
        raw = compressed ? uint64_t(*reinterpret_cast<const uint32_t *>(src + d / 2))
                         : *reinterpret_cast<const uint64_t *>(src + d);
        const uint16_t pair = src[(compressed ? 256 : 512) + d / (compressed ? 16 : 32)] * 0x101u;
        scale = compressed ? DecodePair(pair, false) : __nv_bfloat162(__nv_cvt_e8m0x2_to_bf162raw(pair));
    }
    __nv_bfloat162 values[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        values[j] = __hmul2(
            DecodePair(uint32_t(raw >> (j * (compressed ? 8 : 16))), compressed), scale);
    *reinterpret_cast<uint4 *>(output) = *reinterpret_cast<uint4 *>(values);
}

// Decode each selected packed row once, then reuse it across query-head groups.
// This performs the same BF16 multiply as the packed attention gather.
template <bool Verify>
__device__ __forceinline__ void GatherAttentionKVTask(int task,
        const FastllmV41FullDecodeRequest *requests,
        const int32_t *selected, bf16 *decoded, int32_t *indices,
        int width, int rows, int ratio, int32_t *extraLengths) {
    const int count = 128 + width;
    const int row = task / 64, vector = task % 64;
    if (row >= rows * count) return;
    const int token = row / count, logical = row % count, d = vector * 8;
    const auto request = requests[token];
    if constexpr (Verify) {
        if (extraLengths && !logical && !vector) {
            const int end = requests[request.chunkBegin].position +
                (request.chunkLength > 0 ? request.chunkLength : rows);
            extraLengths[token] = request.compressedKV && ratio > 0 ? min(end / ratio, width) : 0;
        }
    }
    const bool compressed = logical >= 128;
    int id = -1;
    if (compressed && request.compressedKV) {
        const int k = logical - 128;
        const int visible = ratio ? (request.position + 1) / ratio : 0;
        const int length = request.chunkLength > 0 ? request.chunkLength : rows;
        const int end = Verify ? requests[request.chunkBegin].position + length : request.position + 1;
        if (k < (ratio ? min(end / ratio, width) : 0)) {
            id = selected[size_t(token) * width + k];
            if (id < 0 || id >= visible) id = -1;
        }
    } else if (!compressed) {
        const int p = request.position - 127 + logical;
        const int end = Verify ? requests[request.chunkBegin].position : request.position;
        if (p >= 0 && p < end) id = p % 128;
    }
    if (!vector) indices[row] = id < 0 ? -1 : row;
    // The attention consumer replaces a negative index with zero in registers.
    if constexpr (Verify) if (extraLengths && id < 0) return;
    const auto *src = id < 0 ? nullptr :
        static_cast<const uint8_t *>(compressed ? request.compressedKV : request.windowKV)
            + size_t(id) * (compressed ? 288 : 528);
    DecodeAttentionKVVector(src, d, compressed, decoded + size_t(row) * 512 + d);
}
} // namespace fastllm_v41_gather
