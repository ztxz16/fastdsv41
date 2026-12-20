#pragma once
#include "devices/cuda/fastllm-cuda-pdl.cuh"
#ifndef USE_ROCM
#include <cuda_bf16.h>
#include "devices/cuda/fastllm-cuda-launch.cuh"
#endif

typedef union __align__(16) _union_bf16_8 {
    uint4 in;
    __nv_bfloat16 out[8];
    __nv_bfloat162 out2[4];
} union_bf16_8;

template <int THREAD_PER_BLOCK, int PART, bool GRID_BATCH, bool Pdl, bool RoundAndScale, class Output>
__device__ __forceinline__ void GemvBf16MultiRow(__nv_bfloat16 *A, __nv_bfloat16 *B, Output *C,
        __nv_bfloat16 *bias, int m, int k, float scale, int column = blockIdx.x) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    // Large exact batches use grid.y for independent rows. Small batches
    // share each weight load across PART rows with the same per-row sums
    // and reduction tree as one-row decode.
    if constexpr (PART == 1 || GRID_BATCH) {
        const size_t gridRow = (size_t)blockIdx.y * PART;
        A += gridRow * m;
        C += gridRow * k;
    }
    union_bf16_8 regA;
    union_bf16_8 regB;

    const int p = column;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    const __nv_bfloat16 *baseB = B + p * m;
    uint4 weights[2];
    if constexpr (Pdl && PART == 7) {
        static_assert(!GRID_BATCH);
#pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int col = (tile * THREAD_PER_BLOCK + tid) * 8;
            if (m % 8 == 0 && col < m) weights[tile] = fastllm::cuda_pdl::ReadWeight(baseB + col);
        }
        fastllm::cuda_pdl::Wait();
    }
#ifndef USE_ROCM
    if constexpr (Pdl && PART == 1) fastllm::cuda_launch::DependencyStart();
#endif
    if (m % 8 == 0) {
#pragma unroll
        for (int i = tid * 8; i < m; i += THREAD_PER_BLOCK * 8) {
            if constexpr (Pdl && PART == 7) {
                const int tile = i / (THREAD_PER_BLOCK * 8);
                regB.in = tile < 2 ? weights[tile] : *reinterpret_cast<const uint4 *>(baseB + i);
            } else regB.in = *reinterpret_cast<const uint4 *>(baseB + i);
#pragma unroll
            for (int x = 0; x < PART; x++) {
                regA.in = *reinterpret_cast<const uint4 *>(A + x * m + i);
                float sum = 0.0f;
                if (i < m)
                    sum += __bfloat162float(regA.out2[0].x) * __bfloat162float(regB.out2[0].x);
                if (i + 1 < m)
                    sum += __bfloat162float(regA.out2[0].y) * __bfloat162float(regB.out2[0].y);
                if (i + 2 < m)
                    sum += __bfloat162float(regA.out2[1].x) * __bfloat162float(regB.out2[1].x);
                if (i + 3 < m)
                    sum += __bfloat162float(regA.out2[1].y) * __bfloat162float(regB.out2[1].y);
                if (i + 4 < m)
                    sum += __bfloat162float(regA.out2[2].x) * __bfloat162float(regB.out2[2].x);
                if (i + 5 < m)
                    sum += __bfloat162float(regA.out2[2].y) * __bfloat162float(regB.out2[2].y);
                if (i + 6 < m)
                    sum += __bfloat162float(regA.out2[3].x) * __bfloat162float(regB.out2[3].x);
                if (i + 7 < m)
                    sum += __bfloat162float(regA.out2[3].y) * __bfloat162float(regB.out2[3].y);
                sdata[x][tid] += sum;
            }
        }
    } else {
        for (int i = tid; i < m; i += THREAD_PER_BLOCK) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                sdata[x][tid] += __bfloat162float(A[i + x * m]) * __bfloat162float(baseB[i]);
            }
        }
    }
    __syncthreads();
    float diff[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) diff[x] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Hopper/Blackwell single-row decode uses the warp tree reduction.
    constexpr bool warpReduce = true;
#else
    constexpr bool warpReduce = PART > 1;
#endif
    for (unsigned int s = THREAD_PER_BLOCK / 2; s >= (warpReduce ? 32 : 1); s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int x = 0; x < PART; x++) {
                float other = sdata[x][tid + s] - diff[x];
                float sumTmp = sdata[x][tid] + other;
                diff[x] = (sumTmp - sdata[x][tid]) - other;
                sdata[x][tid] = sumTmp;
            }
        }
        __syncthreads();
    }

    if constexpr (warpReduce) {
        // Complete the same compensated binary tree within warp zero. The
        // 128/64/32 stages above preserve both each lane's sum and correction;
        // shuffles replace only the remaining shared-memory exchanges.
        if (tid < 32) {
            #pragma unroll
            for (int x = 0; x < PART; ++x) {
                float value = sdata[x][tid], correction = diff[x];
                #pragma unroll
                for (int step = 16; step; step >>= 1) {
                    float peer = __shfl_down_sync(0xffffffffu, value, step);
                    if (tid < step) {
                        float other = peer - correction;
                        float sum = value + other;
                        correction = (sum - value) - other;
                        value = sum;
                    }
                }
                if (tid == 0) sdata[x][0] = value;
            }
        }
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++)
                C[p + k * x] = Output(sdata[x][0] + __bfloat162float(bias[p]));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++)
                if constexpr (RoundAndScale)
                    C[p + k * x] = __bfloat162float(__float2bfloat16_rn(sdata[x][0])) * scale;
                else
                    C[p + k * x] = Output(sdata[x][0]);
        }
    }
    __syncthreads();
}

#if defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) && !defined(USE_ROCM)
bool V41FuseIndexProjection(void *x, void *weight, void *out, int rows, int hidden, int heads, float scale);
#endif
