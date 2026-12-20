#pragma once

#include <cuda_fp8.h>

namespace fastllm_prefill {

// Recreate the existing NUMA input bytes using only GPU-resident records.
// Cache storage may use [gate, up] rows while the host operator consumes
// interleaved pairs. No dequantization or projection arithmetic is changed.
// Pack eight aligned block-32 payloads and their scales into 136 bytes.
// The eight lanes flush a compact record instead of 17 strided byte stores.
static __global__ void RestorePlanarBlock32(const uint4 *values, uint8_t *output,
                                     int rows, int groups, bool cross) {
    constexpr int lanes = 8, bytes = lanes * 17;
    __shared__ __align__(8) uint8_t packed[256 / lanes][bytes];
    const int lane = threadIdx.x % lanes, team = threadIdx.x / lanes;
    const auto *scales = reinterpret_cast<const uint8_t *>(values + size_t(rows) * groups);
    const unsigned mask = 0xffu << (threadIdx.x % 32 / lanes * lanes);
    for (size_t base = size_t(blockIdx.x) * blockDim.x + threadIdx.x - lane;
         base < size_t(rows) * groups; base += size_t(gridDim.x) * blockDim.x) {
        const int row = base / groups;
        const int original = cross ? row / 2 + (row & 1) * (rows / 2) : row;
        const size_t index = size_t(original) * groups + base % groups + lane;
        const uint4 payload = values[index];
        const uint8_t scale = scales[index];
        uint8_t *dst = packed[team] + lane * 17;
        #pragma unroll
        for (int b = 0; b < 16; ++b)
            dst[b] = reinterpret_cast<const uint8_t *>(&payload)[b];
        dst[16] = scale;
        __syncwarp(mask);
        auto *out = reinterpret_cast<uint2 *>(output + base * 17);
        const auto *src = reinterpret_cast<const uint2 *>(packed[team]);
        out[lane] = src[lane];
        out[lanes + lane] = src[lanes + lane];
        if (!lane) out[2 * lanes] = src[2 * lanes];
        __syncwarp(mask);
    }
}

static __global__ void RestorePackedRows(const uint8_t *source, uint8_t *output,
                                 int rows, size_t pitch, bool cross, bool block32Planar = false) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(rows) * pitch; i += size_t(gridDim.x) * blockDim.x) {
        const int row = i / pitch;
        const int original = cross ? row / 2 + (row % 2) * (rows / 2) : row;
        const size_t canonical = size_t(original) * pitch + i % pitch;
        const size_t block = canonical / 17, byte = canonical % 17;
        const size_t address = block32Planar ?
            (byte < 16 ? block * 16 + byte : size_t(rows) * (pitch / 17) * 16 + block) : canonical;
        output[i] = source[address];
    }
}

static __global__ void RestoreFp8(const uint8_t *source, const float *scales, uint8_t *output,
                          int rows, int columns, int blockK, int blockM,
                          size_t pitch, bool cross) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(rows) * pitch; i += size_t(gridDim.x) * blockDim.x) {
        const int row = i / pitch;
        const int original = cross ? row / 2 + (row % 2) * (rows / 2) : row;
        const int col = i % pitch, block = col / (blockM + 4), within = col % (blockM + 4);
        const int count = min(blockM, columns - block * blockM);
        if (within < count) output[i] = source[size_t(original) * columns + block * blockM + within];
        else {
            const float scale = scales[size_t(original / blockK) * ((columns + blockM - 1) / blockM) + block];
            output[i] = reinterpret_cast<const uint8_t *>(&scale)[within - count];
        }
    }
}

static __global__ void RestoreNvfp4(const uint8_t *source, const uint8_t *scales,
                            const float *globalScales, uint8_t *output,
                            int rows, int columns, size_t pitch, bool cross,
                            bool compact, bool planar) {
    const int blocks = (columns + 15) / 16;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(rows) * blocks; i += size_t(gridDim.x) * blockDim.x) {
        const int row = i / blocks, block = i % blocks;
        const int original = cross ? row / 2 + (row % 2) * (rows / 2) : row;
        const float global = globalScales[cross ? original / (rows / 2) : 0];
        const uint8_t scaleByte = scales[size_t(original) * blocks + block];
        constexpr int tile = fastllm::NVFP4_PLANAR_TILE_ROWS;
        const size_t tileBase = size_t(row / tile) * tile * blocks * 12;
        uint8_t *dest = output + (planar ? tileBase + size_t(row % tile) * blocks * 8 + block * 8 :
            size_t(row) * pitch + (compact ? 4 + block * 9 : block * 12));
        const int count = min(8, (columns - block * 16 + 1) / 2);
        for (int byte = 0; byte < 8; ++byte)
            dest[byte] = byte < count ? source[size_t(original) * ((columns + 1) / 2) + block * 8 + byte] : 0;
        if (compact) {
            dest[8] = scaleByte;
            if (block == 0) {
                const auto *value = reinterpret_cast<const uint8_t *>(&global);
                for (int byte = 0; byte < 4; ++byte) output[size_t(row) * pitch + byte] = value[byte];
            }
            if (block == blocks - 1)
                for (size_t byte = 4 + size_t(blocks) * 9; byte < pitch; ++byte)
                    output[size_t(row) * pitch + byte] = 0;
        } else {
            __nv_fp8_e4m3 value; value.__x = scaleByte;
            const float scale = __fmul_rn(float(value), global);
            uint8_t *scaleDest = planar ? output + tileBase + size_t(tile) * blocks * 8 +
                (size_t(row % tile) * blocks + block) * 4 : dest + 8;
            const auto *bytes = reinterpret_cast<const uint8_t *>(&scale);
            for (int byte = 0; byte < 4; ++byte) scaleDest[byte] = bytes[byte];
        }
    }
}

} // namespace fastllm_prefill
