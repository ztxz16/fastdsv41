#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

// Small row-major MXFP8 projection operands. Each warp owns one 32-value
// group; retain the producer's BF16 store as well as the exact scale swizzle.
struct V41Mxfp8Pack {
    uint8_t *codes, *scales;

    __device__ static int ScaleIndex(int row, int block) {
        return (block / 4) * 512 + (row % 32) * 16 + (row / 32) * 4 + block % 4;
    }
    __device__ void Store(__nv_bfloat16 rounded, int row, int block, int cols) const {
        const float value = __bfloat162float(rounded);
        float maximum = fabsf(value);
#pragma unroll
        for (int d = 16; d; d /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        int biased = int(ceilf(log2f(fmaxf(maximum, 1e-4f) / 448.f))) + 127;
        biased = max(0, min(254, biased));
        const int lane = threadIdx.x % 32;
        const float scale = ldexpf(1.f, biased - 127);
        codes[row * cols + block * 32 + lane] = __nv_fp8_e4m3(value / scale).__x;
        if (!lane) scales[ScaleIndex(row, block)] = uint8_t(biased);
    }
    // Same zero padding as the separate memset. The consumer checks cols % 128.
    __device__ void Pad(int row, int block, int rows) const {
        if (row >= rows && row < 128) scales[ScaleIndex(row, block)] = 0;
    }
};

bool V41PackWoATail(cudaGraphNode_t node, cudaKernelNodeParams params, const void *input,
                    int rows, int cols, V41Mxfp8Pack pack);
bool V41PackSwigluTail(cudaGraphNode_t node, cudaKernelNodeParams params, const void *input,
                       int rows, int cols, V41Mxfp8Pack pack);
