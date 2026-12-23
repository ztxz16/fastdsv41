#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include <cuda/atomic>
#include "devices/cuda/fastllm-v41-route-order.cuh"
#include "../models/deepseekv41-router-tc.cuh"
#include <deep_gemm/mma/sm120.cuh>
#include "../fastllm-bfloat16-silu.cuh"

namespace ds_local_moe {
using BF = __nv_bfloat16;

// Pack, fused routing, and the consuming projections must agree on
// the grouped layout. Each top-k entry needs one descriptor CTA.
__host__ __device__ constexpr bool groupRoutes(int rows, int topk) {
    return rows * topk >= 32 && topk <= 5120 / 256;
}

__host__ __device__ constexpr int downColumns(bool laneMajor, int group) {
    return laneMajor && group == 8 ? 16 : 8;
}

// One 32-value block shares an E8M0 scale. Codes and scales occupy the
// same row-local scratch allocation as the resident BF16 implementation.
__device__ inline void storeMX(uint8_t *out, int width, int col, float value, bool pairWords = false) {
    float mx = fmaxf(1e-4f, fabsf(value));
    for (int d = 16; d; d >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, d));
    unsigned bits = __float_as_uint(mx / 448.f);
    int e = (bits >> 23) + ((bits & 0x7fffffu) != 0);
    if (!(col % 32)) out[width + col / 32] = e;
    const float scaled =
        e < 254 ? value * __uint_as_float((254u - e) << 23) : value / __uint_as_float(unsigned(e) << 23);
    // Grouped decode: map words 0..7 to 0,2,4,6,1,3,5,7. Each MMA lane
    // then gets both of its four-byte inputs with one aligned uint2 load.
    // Leave the scale address and the token/route descriptors unchanged.
    if (pairWords) col = (col & ~31) | ((col & 12) << 1) | ((col & 16) >> 2) | (col & 3);
    out[col] = __nv_fp8_e4m3(scaled).__x;
}

// Descriptors use the space after the MX data and scales in each BF16-sized row.
template <int Group>
__device__ inline int groupOffset(int width, int rankInToken) {
    return (width + width / 32) / sizeof(int) + rankInToken * Group;
}

template<int Hidden, int Group>
__device__ inline const int *routeMembers(const uint8_t *packed, int route, int topk) {
    const auto *row = packed + size_t(route / topk) * 2 * Hidden;
    return reinterpret_cast<const int *>(row) + groupOffset<Group>(Hidden, route % topk);
}

template <int Group>
__device__ __forceinline__ void storeMembers(const int *ids, int routes, int route, int lane, int *group) {
    const int expert = ids[route];
    int prior = 0;
    for (int i = 0; i < route; i += 32)
        prior += __popc(__ballot_sync(~0u, i + lane < route && ids[i + lane] == expert));
    if (prior % Group) {
        if (!lane) group[0] = -1;
        return;
    }
    int member = -1, count = 0;
    for (int i = route; i < routes && count < Group; i += 32) {
        unsigned peers = __ballot_sync(~0u, i + lane < routes && ids[i + lane] == expert);
        const int next = count + __popc(peers);
        if (lane >= count && lane < next && lane < Group) {
            for (int j = count; j < lane; ++j) peers &= peers - 1;
            member = i + __ffs(peers) - 1;
        }
        count = next;
    }
    if (lane < Group) group[lane] = member;
}

template <int Group = 1>
__global__ void Pack(const BF *input, uint8_t *output, int width, int pitch, const int *ids = nullptr, int topk = 0) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    uint8_t *row = output + size_t(blockIdx.y) * pitch;
    if (col < width)
        storeMX(row, width, col, __bfloat162float(input[blockIdx.y * width + col]), Group > 1);
    if constexpr (Group == 1) return;
    if (blockIdx.x >= topk || threadIdx.x >= 32) return;
    const int route = blockIdx.y * topk + blockIdx.x, routes = gridDim.y * topk, lane = threadIdx.x;
    auto *group = reinterpret_cast<int *>(row) + groupOffset<Group>(width, blockIdx.x);
    storeMembers<Group>(ids, routes, route, lane, group);
}

// The split-K finish and packing read independent data. Only the route
// descriptors depend on all Top-K rows. The final arriving CTA publishes
// them in the original, deterministic token order, without a grid wait.
__global__ void FinishAndPack(const float *partial, float *logits, const float *bias,
        int *ids, float *weights, int rows, float invTemp, float scale,
        const BF *input, uint8_t *packed) {
    constexpr int width = 5120, pitch = 2 * width, topk = 6, group = 8;
    const int thread = threadIdx.x;
    if (blockIdx.x >= rows) {
        const int i = (blockIdx.x - rows) * blockDim.x + thread;
        cudaGridDependencySynchronize();
        if (i < rows * width)
            storeMX(packed + size_t(i / width) * pitch, width, i % width, __bfloat162float(input[i]),
                    groupRoutes(rows, topk));
        return;
    }
    V41VerifyRouterFinishRow<384, topk, false>(partial, logits, bias, ids, weights, rows,
                                              invTemp, scale, nullptr, nullptr, nullptr);
    const int routes = rows * topk;
    if (!groupRoutes(rows, topk)) return;
    __syncthreads();
    __shared__ bool last;
    if (thread == 0) {
        // Native BF16-sized workspace, after all codes, scales and descriptors.
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(
            *reinterpret_cast<unsigned *>(packed + pitch - sizeof(unsigned)));
        last = count.fetch_add(1, cuda::memory_order_acq_rel) == rows - 1;
        if (last) count.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (!last) return;
    __shared__ int ordered[8 * topk];
    if (thread < routes) ordered[thread] = ids[thread];
    __syncthreads();
    for (int r = thread / 32; r < routes; r += blockDim.x / 32) {
        auto *row = reinterpret_cast<int *>(packed + size_t(r / topk) * pitch);
        storeMembers<group>(ordered, routes, r, thread % 32, row + groupOffset<group>(width, r % topk));
    }
}

__device__ inline uint32_t unpack(uint16_t q) {
    // Interleave the low and high nibbles of both bytes in MMA order.
    return (__byte_perm(q, q >> 4, 0x5140) & 0x0f0f0f0fu) << 2;
}
// A CTA owns all K groups of eight rows, including the eight scale rows.
// Both intervals are unchanged by the permutation. Stage them completely
// before overwriting the shard, with no second device allocation.
template<int Width>
__global__ void PackLaneMajor(uint8_t *data, int rows) {
    constexpr int groups = Width / 32;
    __shared__ unsigned words[groups * 32];
    __shared__ uint8_t scale[groups * 8];
    auto *codes = reinterpret_cast<unsigned *>(data) + blockIdx.x * groups * 32;
    auto *sf = data + size_t(rows) * (Width / 2) + blockIdx.x * groups * 8;
    for (int i = threadIdx.x; i < groups * 32; i += blockDim.x) {
        const int lane = i % 32, k = i / 32;
        const int src = (lane / 4) * groups + k;
        auto *p = reinterpret_cast<const uint16_t *>(codes) + src * 8 + lane % 4;
        words[i] = p[0] | (unsigned(p[4]) << 16);
        if (lane % 4 == 0) scale[i / 4] = sf[src];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < groups * 32; i += blockDim.x) codes[i] = words[i];
    for (int i = threadIdx.x; i < groups * 8; i += blockDim.x) sf[i] = scale[i];
}

__device__ inline void laneFragment(const uint8_t *matrix, int slot, int lane, unsigned (&pair)[2]) {
    const unsigned *ptr = reinterpret_cast<const unsigned *>(matrix) + slot * 32 + lane;
    // Each warp streams a full cache line of one-use weights. Keep L1 for
    // the activation, scale and route data reused across output channels.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    unsigned word;
    asm("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(word) : "l"(ptr));
#else
    const unsigned word = *ptr;
#endif
    pair[0] = unpack(word);
    pair[1] = unpack(word >> 16);
}

// One warp computes eight expert output channels. The activation is broadcast
// across unused MMA rows when fewer than eight tokens select this expert.
template <int K, bool LaneMajor>
__device__ inline void project(float (&acc)[4], const uint8_t *matrix, const uint8_t *scale, const uint8_t *x,
                               int column, int group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    int lane = threadIdx.x % 32, quarter = lane % 4;
    unsigned b[2];
    uint8_t sf;
    if constexpr (LaneMajor) {
        const int slot = (column / 8) * (K / 32) + group;
        laneFragment(matrix, slot, lane, b);
        sf = scale[slot * 8 + lane / 4];
    } else {
        auto row = reinterpret_cast<const uint16_t *>(matrix + size_t(column + lane / 4) * (K / 2) + group * 16);
        b[0] = unpack(row[quarter]);
        b[1] = unpack(row[4 + quarter]);
        sf = scale[size_t(column + lane / 4) * (K / 32) + group];
    }
    auto a = reinterpret_cast<const uint32_t *>(x + group * 32) + quarter;
    const uint32_t v[] = {a[0], a[0], a[4], a[4]};
    deep_gemm::mma::sm120::fp8_fp4_mixed_mma_block_scaled(acc, v, b, x[K + group], sf);
#endif
}

// Four lanes fetch one contiguous 16-byte MXFP4 block and exchange the two
// halves required by the MMA instruction. Each lane issues one weight load.
__device__ inline void gateWeightFragment(const uint8_t *ptr, int lane, unsigned (&fragment)[2]) {
    const int q = lane % 4;
    const unsigned word = reinterpret_cast<const unsigned *>(ptr)[q];
    const int source = (lane & ~3) + q / 2;
    unsigned lo = __shfl_sync(0xffffffff, word, source) >> ((q % 2) * 16);
    unsigned hi = __shfl_sync(0xffffffff, word, source + 2) >> ((q % 2) * 16);
    fragment[0] = (__byte_perm(lo, lo >> 4, 0x5140) & 0x0f0f0f0fu) << 2;
    fragment[1] = (__byte_perm(hi, hi >> 4, 0x5140) & 0x0f0f0f0fu) << 2;
}

template <int Hidden, int Inter, int Splits, int Group, bool Small, bool LaneMajor = false>
__device__ __forceinline__ void gateBody(const uint8_t *x, const int *ids, const float *scores, const uint8_t *const *table,
                     uint8_t *act, int topk, int experts, float limit, const float *silu) {
    const int route = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // On short grids, put all K splits of an output tile in adjacent
    // warps. Each split still visits the same K blocks in the same order.
    const int sub = Small ? warp / Splits : warp % 4;
    const int split = Small ? warp % Splits : warp / 4;
    const int col = blockIdx.x * 32 + sub * 8;
    const int *group = nullptr;
    int member = route;
    if constexpr (Group > 1) {
        group = routeMembers<Hidden, Group>(x, route, topk);
        if (group[0] < 0) return;
        member = group[(lane / 4) % Group];
    }
    const int e = ids[route];
    if (unsigned(e) >= unsigned(experts) || !table[2 * e]) return;
    auto gate = table[2 * e];
    auto sf = gate + size_t(2 * Inter) * (Hidden / 2);
    const uint8_t *xr = x + size_t((member >= 0 ? member : route) / topk) * 2 * Hidden;
    // A holds eight Gate and eight Up rows, B holds up to eight tokens.
    // The previous orientation duplicated the tokens in both halves of A.
    // One m16n8k32 now produces both projections for the same K partition.
    static_assert(Group == 1 || Group == 8);
    float pair[4] = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int column = col + lane / 4;
    const uint8_t *gateRow = gate + size_t(column) * (Hidden / 2);
    const uint8_t *upRow = gateRow + size_t(Inter) * (Hidden / 2);
    // scale_vec::1X takes the two A scales from lanes 0 and 1 of each quad.
    const auto *scales = sf + size_t(column + (lane & 1) * Inter) * (Hidden / 32);
    constexpr int steps = Group == 1 ? 8 : LaneMajor ? 2 : Small ? 10 : 4;
#pragma unroll steps
    for (int k = split; k < Hidden / 32; k += Splits) {
        unsigned v[2];
        if constexpr (Group > 1) {
            const uint2 words = reinterpret_cast<const uint2 *>(xr + k * 32)[lane % 4];
            v[0] = words.x;
            v[1] = words.y;
        } else {
            const auto *a = reinterpret_cast<const unsigned *>(xr + k * 32) + lane % 4;
            v[0] = a[0];
            v[1] = a[4];
        }
        unsigned bg[2], bu[2];
        uint8_t weightScale;
        if constexpr (LaneMajor) {
            const int slot = (col / 8) * (Hidden / 32) + k;
            laneFragment(gate, slot, lane, bg);
            laneFragment(gate + size_t(Inter) * (Hidden / 2), slot, lane, bu);
            weightScale = sf[slot * 8 + lane / 4 + (lane & 1) * Inter * (Hidden / 32)];
        } else {
            gateWeightFragment(gateRow + k * 16, lane, bg);
            gateWeightFragment(upRow + k * 16, lane, bu);
            weightScale = scales[k];
        }
        const unsigned w[] = {bg[0], bu[0], bg[1], bu[1]};
        deep_gemm::mma::sm120::fp4_fp8_mixed_mma_block_scaled(pair, w, v, weightScale, xr[Hidden + k]);
    }
#endif
    // Transpose the accumulator into the original split/token/channel order.
    // Pad the token stride so four lanes of a quad write distinct banks.
    constexpr int pitch = Group == 1 ? 32 : 36;
    __shared__ float gateParts[Splits][Group][pitch], upParts[Splits][Group][pitch];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int slot = 2 * (lane % 4) + i;
        if (slot < Group) {
            gateParts[split][slot][8 * sub + lane / 4] = pair[i];
            upParts[split][slot][8 * sub + lane / 4] = pair[2 + i];
        }
    }
    __syncthreads();
    if (warp < Group) {
        const int result = Group == 1 ? route : group[warp];
        if (result < 0) return;
        float gateSum = 0, upSum = 0;
#pragma unroll
        for (int k = 0; k < Splits; ++k) {
            gateSum += gateParts[k][warp][lane];
            upSum += upParts[k][warp][lane];
        }
        float g0 = __bfloat162float(__float2bfloat16(gateSum)), u0 = __bfloat162float(__float2bfloat16(upSum));
        if (limit > 0) {
            g0 = fminf(g0, limit);
            u0 = fminf(limit, fmaxf(-limit, u0));
        }
        float z = __bfloat162float(
            __float2bfloat16(__fmul_rn(__fmul_rn(FastllmCudaBFloat16Silu(g0, silu), u0), scores[result])));
        storeMX(act + size_t(result) * 2 * Inter, Inter, blockIdx.x * 32 + lane, z);
    }
}

template <int Hidden, int Inter, int Splits, int Group>
__global__ void Gate(const uint8_t *x, const int *ids, const float *scores, const uint8_t *const *table,
                     uint8_t *act, int topk, int experts, float limit, const float *silu) {
    gateBody<Hidden, Inter, Splits, Group, false>(x, ids, scores, table, act, topk, experts, limit, silu);
}

// The canonical small-grid variant unrolls further while leaving
// register headroom for two 512-thread CTAs per SM.
template <int Hidden, int Inter, int Splits, int Group>
__global__ void __launch_bounds__(512, 2)
SmallGate(const uint8_t *x, const int *ids, const float *scores, const uint8_t *const *table,
          uint8_t *act, int topk, int experts, float limit, const float *silu) {
    gateBody<Hidden, Inter, Splits, Group, true>(x, ids, scores, table, act, topk, experts, limit, silu);
}

template <int Hidden, int Inter, int Splits, int Group>
__global__ void LaneGate(const uint8_t *x, const int *ids, const float *scores, const uint8_t *const *table,
                         uint8_t *act, int topk, int experts, float limit, const float *silu) {
    gateBody<Hidden, Inter, Splits, Group, true, true>(x, ids, scores, table, act, topk, experts, limit, silu);
}

template <int Hidden, int Inter, int Group, bool LaneMajor = false>
__global__ void Down(const uint8_t *act, const uint8_t *packed, const int *ids,
                     const uint8_t *const *table, float *partial, int topk, int experts) {
    const int route = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int columns = downColumns(LaneMajor, Group);
    const int col = (blockIdx.x * (blockDim.x / 32) + warp) * columns;
    int member = route;
    const int *group = nullptr;
    if constexpr (Group > 1) {
        group = routeMembers<Hidden, Group>(packed, route, topk);
        if (group[0] < 0) return;
        member = group[lane / 4];
    }
    const int e = ids[route];
    if (unsigned(e) >= unsigned(experts) || !table[2 * e + 1]) return;
    const uint8_t *w = table[2 * e + 1], *sf = w + size_t(Hidden) * (Inter / 2),
                  *x = act + size_t(member < 0 ? route : member) * 2 * Inter;
    float d[4] = {};
    if constexpr (columns == 16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        // Put 16 Down rows in A and the eight token slots in B. This uses
        // both halves of m16n8k32 instead of duplicating the activations.
        // Preserve K order, per-row scales and the BF16 rounding point.
        constexpr int groups = Inter / 32;
#pragma unroll
        for (int k = 0; k < groups; ++k) {
            const int slot = (col / 8) * groups + k;
            const auto *a = reinterpret_cast<const unsigned *>(x + k * 32) + lane % 4;
            const unsigned v[] = {a[0], a[4]};
            unsigned lo[2], hi[2];
            laneFragment(w, slot, lane, lo);
            laneFragment(w, slot + groups, lane, hi);
            const unsigned b[] = {lo[0], hi[0], lo[1], hi[1]};
            const uint8_t scale = sf[(slot + (lane & 1) * groups) * 8 + lane / 4];
            deep_gemm::mma::sm120::fp4_fp8_mixed_mma_block_scaled(d, b, v, scale, x[Inter + k]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int result = group[2 * (lane % 4) + j];
            if (result < 0) continue;
            auto *out = partial + size_t(result) * Hidden + col + lane / 4;
            out[0] = __bfloat162float(__float2bfloat16(d[j]));
            out[8] = __bfloat162float(__float2bfloat16(d[2 + j]));
        }
#endif
    } else {
#pragma unroll
        for (int k = 0; k < Inter / 32; ++k)
            project<Inter, LaneMajor>(d, w, sf, x, col, k);
        // Each group of four lanes owns one MMA result row. Keep incomplete
        // groups active through the warp MMA, and scatter only their real rows.
        if ((Group > 1 || lane < 4) && member >= 0) {
            auto *out = partial + size_t(member) * Hidden + col + (lane % 4) * 2;
            out[0] = __bfloat162float(__float2bfloat16(d[0]));
            out[1] = __bfloat162float(__float2bfloat16(d[1]));
        }
    }
}
} // namespace ds_local_moe

bool FastllmCudaV41PackTpShard(void *data, bool gate) {
    using namespace ds_local_moe;
    if (gate) PackLaneMajor<5120><<<576 / 8, 256, 0, cudaStreamPerThread>>>(static_cast<uint8_t *>(data), 576);
    else PackLaneMajor<288><<<5120 / 8, 256, 0, cudaStreamPerThread>>>(static_cast<uint8_t *>(data), 5120);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
}

void *FastllmCudaV41TpPackNodes(int rows, void **finish) {
    *finish = (void *)ds_local_moe::FinishAndPack;
    return ds_local_moe::groupRoutes(rows, 6) ? (void *)ds_local_moe::Pack<8> : (void *)ds_local_moe::Pack<1>;
}

void FastllmCudaV41TpMxfp4Sm120(const void *input, const int32_t *ids, const float *scores,
                                const uint8_t *const *weights, void *quantized, void *activation, float *partial,
                                int rows, int topk, int experts, float limit, const float *silu, bool laneMajor) {
    using namespace ds_local_moe;
    constexpr int hidden = 5120, width = 288, splits = 4;
    const int routes = rows * topk;
    auto *q = static_cast<uint8_t *>(quantized), *act = static_cast<uint8_t *>(activation);
    auto launch = [&](auto groupSize) {
        constexpr int group = decltype(groupSize)::value;
        // The canonical layout still needs the small-grid split. Lane-major
        // Gate uses consecutive K warps and the shorter unroll at all sizes.
        const bool small = routes <= 48;
        const int downWarps = laneMajor || small || group == 1 ? 4 : 8;
        Pack<group><<<dim3(hidden / 256, rows), 256, 0, cudaStreamPerThread>>>(
            static_cast<const BF *>(input), q, hidden, 2 * hidden, ids, topk);
        auto gate = laneMajor ? LaneGate<hidden, width, splits, group> :
                    small ? SmallGate<hidden, width, splits, group> : Gate<hidden, width, splits, group>;
        gate<<<dim3(width / 32, routes), 128 * splits, 0, cudaStreamPerThread>>>(
            q, ids, scores, weights, act, topk, experts, limit, silu);
        auto down = laneMajor ? Down<hidden, width, group, true> : Down<hidden, width, group>;
        const int downCols = downColumns(laneMajor, group);
        down<<<dim3(hidden / (downWarps * downCols), routes), downWarps * 32, 0, cudaStreamPerThread>>>(
            act, q, ids, weights, partial, topk, experts);
    };
    if (groupRoutes(rows, topk)) launch(std::integral_constant<int, 8>{});
    else launch(std::integral_constant<int, 1>{});
}

#include "fastllm-dsv41-tp-prefill.cuh"
