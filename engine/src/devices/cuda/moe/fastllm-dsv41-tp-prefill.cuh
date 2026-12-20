// Each tile contains up to 16 routes to the same expert. The MMA operands
// preserve MXFP4 values and the decode path's MXFP8 rounding.
namespace ds_local_moe {
constexpr int kExpertTile = 16;

__global__ void CountExpertRoutes(const int *ids, int *counts, int routes, int experts) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route < routes && unsigned(ids[route]) < unsigned(experts)) atomicAdd(counts + ids[route], 1);
}

template<int Slices>
__global__ void LayoutExpertTiles(const int *counts, int *next, int *tileExperts, int experts) {
    // One block per expert; the small count table remains in L1.
    const int expert = blockIdx.x;
    __shared__ int prefix[128];
    int tiles = 0;
    for (int i = threadIdx.x; i < expert; i += blockDim.x)
        tiles += Slices * ((counts[i] + Slices * kExpertTile - 1) / (Slices * kExpertTile));
    prefix[threadIdx.x] = tiles;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step) prefix[threadIdx.x] += prefix[threadIdx.x + step];
        __syncthreads();
    }
    const int first = prefix[0];
    if (!threadIdx.x) next[expert] = first * kExpertTile;
    for (int i = threadIdx.x; i < (counts[expert] + kExpertTile - 1) / kExpertTile; i += blockDim.x)
        tileExperts[first + i] = expert;
}

__global__ void ScatterExpertRoutes(const int *ids, int *next, int *map, int routes, int experts) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    if (route < routes && unsigned(ids[route]) < unsigned(experts))
        map[atomicAdd(next + ids[route], 1)] = route;
}

// All threads issue aligned 16-byte copies before the CTA consumes the tile.
__device__ inline void stageMoeVector(uint8_t *dst, const uint8_t *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
#endif
}

template<bool Packed>
__device__ inline unsigned loadGateScales(const uint8_t *p) {
    if constexpr (Packed) return *reinterpret_cast<const uint32_t *>(p);
    return *p;
}

constexpr int kDownTileK = 288;

// Stage one K tile of each routed input and its expert weights together. Adjacent
// 16-row tiles of the same expert share the weights when the route layout permits.
template<int Slices, bool SingleTile, bool LaneMajor = false>
__global__ void TiledDown(const uint8_t *activation, BF *partial, const uint8_t *const *weights,
        const int *tileExperts, const int *map, int hidden, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int rows = 16 * Slices, cols = Slices == 2 ? 64 : 128, tileK = kDownTileK;
    const int first = int(blockIdx.y) * Slices, expert = tileExperts[first];
    if (expert < 0 || !weights[2 * expert + 1]) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, part = lane % 4;
    const int col0 = int(blockIdx.x) * cols, width = SingleTile ? tileK : inter;
    const int *tile = map + size_t(first) * 16;
    const uint8_t *w = weights[2 * expert + 1], *scale = w + size_t(hidden) * (width / 2);
    __shared__ __align__(16) uint8_t inputs[rows][tileK + 16], matrix[cols][tileK / 2 + 16];
    float sum[Slices][cols / 32][4]{};
    for (int k0 = 0; k0 < width; k0 += tileK) {
        const int count = SingleTile ? tileK : min(tileK, width - k0);
        for (int v = threadIdx.x; v < rows * (tileK / 16); v += 128) {
            const int r = v / (tileK / 16), off = (v % (tileK / 16)) * 16;
            if (SingleTile || off < count)
                stageMoeVector(inputs[r] + off, activation + size_t(max(tile[r], 0)) * (2 * width) + k0 + off);
        }
        // Lane-major weights already give the consuming warp one contiguous
        // load per fragment. Only inputs are shared across output tiles.
        if constexpr (!LaneMajor) {
            for (int v = threadIdx.x; v < cols * (tileK / 32); v += 128) {
                const int c = v / (tileK / 32), off = (v % (tileK / 32)) * 16;
                if (SingleTile || off < count / 2)
                    stageMoeVector(matrix[c] + off, w + size_t(col0 + c) * (width / 2) + k0 / 2 + off);
            }
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
#pragma unroll 3
        for (int k = 0; k < count / 32; ++k) {
            uint32_t a[Slices][4];
            uint8_t as[Slices];
#pragma unroll
            for (int m = 0; m < Slices; ++m) {
                const int r = m * 16 + group;
                const auto *a0 = reinterpret_cast<const uint32_t *>(inputs[r] + k * 32) + part;
                const auto *a1 = reinterpret_cast<const uint32_t *>(inputs[r + 8] + k * 32) + part;
                a[m][0] = a0[0]; a[m][1] = a1[0]; a[m][2] = a0[4]; a[m][3] = a1[4];
                const int route = max(tile[r + (part % 2) * 8], 0);
                as[m] = activation[size_t(route) * (2 * width) + width + k0 / 32 + k];
            }
#pragma unroll
            for (int f = 0; f < cols / 32; ++f) {
                const int c = f * 32 + warp * 8 + group;
                unsigned b[2];
                uint8_t bs;
                if constexpr (LaneMajor) {
                    const int slot = ((col0 + c) / 8) * (tileK / 32) + k;
                    laneFragment(w, slot, lane, b);
                    bs = scale[slot * 8 + group];
                } else {
                    const auto *p = reinterpret_cast<const uint16_t *>(matrix[c] + k * 16) + part;
                    b[0] = unpack(p[0]); b[1] = unpack(p[4]);
                    bs = scale[size_t(col0 + c) * (width / 32) + k0 / 32 + k];
                }
#pragma unroll
                for (int m = 0; m < Slices; ++m)
                    deep_gemm::mma::sm120::fp8_fp4_mixed_mma_block_scaled(sum[m][f], a[m], b, as[m], bs);
            }
        }
        if (!SingleTile && k0 + tileK < width) __syncthreads();
    }
    __shared__ __align__(16) BF result[rows][cols + 8];
#pragma unroll
    for (int m = 0; m < Slices; ++m) {
#pragma unroll
        for (int f = 0; f < cols / 32; ++f) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m * 16 + group + h * 8, c = f * 32 + warp * 8 + part * 2;
                *reinterpret_cast<__nv_bfloat162 *>(&result[r][c]) =
                    __floats2bfloat162_rn(sum[m][f][2 * h], sum[m][f][2 * h + 1]);
            }
        }
    }
    __syncthreads();
    for (int v = threadIdx.x; v < rows * (cols / 8); v += 128) {
        const int r = v / (cols / 8), c = v % (cols / 8) * 8, route = tile[r];
        if (route >= 0)
            *reinterpret_cast<uint4 *>(partial + size_t(route) * hidden + col0 + c) =
                *reinterpret_cast<const uint4 *>(&result[r][c]);
    }
#endif
}

template<int Slices>
void LaunchTiledDown(const uint8_t *activation, BF *partial, const uint8_t *const *weights,
        const int *tileExperts, const int *map, int hidden, int inter, int tiles, cudaStream_t stream, bool laneMajor) {
    const dim3 grid(hidden / (Slices == 2 ? 64 : 128), tiles / Slices);
    if (laneMajor)
        TiledDown<Slices, true, true><<<grid, 128, 0, stream>>>(activation, partial, weights, tileExperts, map, hidden, inter);
    else if (inter == kDownTileK)
        TiledDown<Slices, true><<<grid, 128, 0, stream>>>(activation, partial, weights, tileExperts, map, hidden, inter);
    else
        TiledDown<Slices, false><<<grid, 128, 0, stream>>>(activation, partial, weights, tileExperts, map, hidden, inter);
}

__global__ void MergeDown(const BF *partial, const int *ids, const uint8_t *const *weights,
        float *output, int hidden, int experts, int topk) {
    const int row = blockIdx.y;
    __shared__ int routes[16];
    if (threadIdx.x < topk) {
        const int i = threadIdx.x, expert = ids[row * topk + i];
        int rank = 0;
        for (int j = 0; j < topk; ++j) {
            const int other = ids[row * topk + j];
            rank += other < expert || (other == expert && j < i);
        }
        routes[rank] = unsigned(expert) < unsigned(experts) && weights[2 * expert] ? row * topk + i : -1;
    }
    __syncthreads();
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= hidden) return;
    float sum[8]{};
    for (int j = 0; j < topk; ++j) {
        const int r = routes[j];
        if (r < 0) continue;
        const uint4 packed = *reinterpret_cast<const uint4 *>(partial + size_t(r) * hidden + col);
        const auto *values = reinterpret_cast<const BF *>(&packed);
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] = __fadd_rn(sum[i], __bfloat162float(values[i]));
    }
    auto *dst = reinterpret_cast<float4 *>(output + size_t(row) * hidden + col);
    dst[0] = make_float4(sum[0], sum[1], sum[2], sum[3]);
    dst[1] = make_float4(sum[4], sum[5], sum[6], sum[7]);
}

// Reuse one weight fragment across one or two 16-row route tiles.
template<int Slices, bool LaneMajor = false>
__global__ void WideGate(const uint8_t *input, uint8_t *activation, const uint8_t *const *weights,
        const float *scores, const int *tileExperts, const int *map, int hidden, int inter,
        int topk, float limit, const float *silu) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int firstTile = blockIdx.y * Slices;
    const int expert = tileExperts[firstTile];
    if (expert < 0 || !weights[2 * expert]) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, part = lane % 4;
    const int col = blockIdx.x * 32 + warp * 8, kDim = LaneMajor ? 5120 : hidden;
    const int *tile = map + size_t(firstTile) * kExpertTile;
    const uint8_t *w = weights[2 * expert];
    const uint8_t *scales = w + size_t(2 * inter) * (kDim / 2);
    const size_t weightRow = size_t(col + group);
    const uint8_t *x0[Slices], *x1[Slices];
    float gate[Slices][4]{}, up[Slices][4]{};
#pragma unroll
    for (int m = 0; m < Slices; ++m) {
        x0[m] = input + size_t(max(tile[kExpertTile * m + group], 0) / topk) * (2 * kDim);
        x1[m] = input + size_t(max(tile[kExpertTile * m + group + 8], 0) / topk) * (2 * kDim);
    }
    // Four adjacent scale bytes and 128 input columns form one cooperative load.
    // The grouped caller guarantees a hidden width divisible by 256.
    constexpr bool staged = Slices == 2;
    constexpr int groups = staged ? 4 : 1;
    constexpr int tileK = groups * 32;
    __shared__ __align__(16) uint8_t inputs[staged ? Slices * 16 : 1][staged ? tileK + 16 : 1];
    __shared__ __align__(16) uint8_t weightsTile[staged ? 64 : 1][staged ? tileK / 2 + 16 : 1];
    const uint8_t *inputSrc[2], *weightSrc[2];
    uint8_t *inputDst[2], *weightDst[2];
    if constexpr (staged) {
        // The routed rows stay fixed across K. Each of the 128 threads moves two
        // vectors from each operand; padded shared strides distribute the MMA reads.
        static_assert(Slices * 16 * tileK / 16 == 2 * 128 && 64 * tileK / 32 == 2 * 128);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = threadIdx.x + i * 128;
            const int r = v / (tileK / 16), byte = v % (tileK / 16) * 16;
            inputSrc[i] = input + size_t(max(tile[r], 0) / topk) * 2 * kDim + byte;
            inputDst[i] = inputs[r] + byte;
            if constexpr (!LaneMajor) {
                const int wr = v / (tileK / 32), wb = v % (tileK / 32) * 16;
                const int weightCol = blockIdx.x * 32 + wr % 32 + wr / 32 * inter;
                weightSrc[i] = w + size_t(weightCol) * (kDim / 2) + wb;
                weightDst[i] = weightsTile[wr] + wb;
            }
        }
    }
    constexpr int unrollK = staged ? 1 : 4;
#pragma unroll unrollK
    for (int k0 = 0; k0 < kDim; k0 += tileK) {
        if constexpr (staged) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                stageMoeVector(inputDst[i], inputSrc[i] + k0);
                if constexpr (!LaneMajor) stageMoeVector(weightDst[i], weightSrc[i] + k0 / 2);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        unsigned sg, su;
        if constexpr (LaneMajor && staged) {
            // Four K groups of eight scales fill one warp. Broadcast the
            // right scale to the four lanes that consume each weight row.
            const int base = (col / 8) * (kDim / 32) * 8 + k0 / 4 + lane;
            sg = scales[base];
            su = scales[base + inter * (kDim / 32)];
        } else if constexpr (!LaneMajor) {
            const auto *gateScale = scales + weightRow * (kDim / 32) + k0 / 32;
            sg = loadGateScales<staged>(gateScale);
            su = loadGateScales<staged>(gateScale + size_t(inter) * (kDim / 32));
        }
        unsigned sa[Slices];
#pragma unroll
        for (int m = 0; m < Slices; ++m)
            sa[m] = loadGateScales<staged>(((part & 1) ? x1[m] : x0[m]) + kDim + k0 / 32);
#pragma unroll
        for (int k = 0; k < groups; ++k) {
            unsigned bg[2], bu[2];
            uint8_t gs, us;
            if constexpr (LaneMajor) {
                const int slot = (col / 8) * (kDim / 32) + k0 / 32 + k;
                laneFragment(w, slot, lane, bg);
                laneFragment(w + size_t(inter) * (kDim / 2), slot, lane, bu);
                if constexpr (staged) {
                    gs = __shfl_sync(~0u, sg, k * 8 + group);
                    us = __shfl_sync(~0u, su, k * 8 + group);
                } else {
                    gs = scales[slot * 8 + group];
                    us = scales[slot * 8 + group + inter * (kDim / 32)];
                }
            } else {
                const auto *wg = staged ? weightsTile[warp * 8 + group] : w + weightRow * (kDim / 2) + k0 / 2;
                const auto *wu = staged ? weightsTile[32 + warp * 8 + group] : wg + size_t(inter) * (kDim / 2);
                const auto *g = reinterpret_cast<const uint16_t *>(wg + k * 16) + part;
                const auto *u = reinterpret_cast<const uint16_t *>(wu + k * 16) + part;
                bg[0] = unpack(g[0]); bg[1] = unpack(g[4]);
                bu[0] = unpack(u[0]); bu[1] = unpack(u[4]);
                gs = sg >> (8 * k); us = su >> (8 * k);
            }
#pragma unroll
            for (int m = 0; m < Slices; ++m) {
                const auto *p0 = staged ? inputs[16 * m + group] : x0[m] + k0;
                const auto *p1 = staged ? inputs[16 * m + group + 8] : x1[m] + k0;
                const auto *a0 = reinterpret_cast<const uint32_t *>(p0 + 32 * k) + part;
                const auto *a1 = reinterpret_cast<const uint32_t *>(p1 + 32 * k) + part;
                const uint32_t a[] = {a0[0], a1[0], a0[4], a1[4]};
                const uint8_t as = sa[m] >> (8 * k);
                deep_gemm::mma::sm120::fp8_fp4_mixed_mma_block_scaled(gate[m], a, bg, as, gs);
                deep_gemm::mma::sm120::fp8_fp4_mixed_mma_block_scaled(up[m], a, bu, as, us);
            }
        }
        if constexpr (staged) __syncthreads();
    }
    __shared__ float values[Slices][16][32];
#pragma unroll
    for (int m = 0; m < Slices; ++m) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = group + 8 * (i / 2), route = tile[kExpertTile * m + r];
            if (route < 0) continue;
            float g = __bfloat162float(__float2bfloat16_rn(gate[m][i]));
            float u = __bfloat162float(__float2bfloat16_rn(up[m][i]));
            if (limit > 0) {
                g = fminf(g, limit);
                u = fmaxf(-limit, fminf(limit, u));
            }
            values[m][r][warp * 8 + 2 * part + i % 2] = __bfloat162float(__float2bfloat16_rn(
                __fmul_rn(__fmul_rn(FastllmCudaBFloat16Silu(g, silu), u), scores[route])));
        }
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < Slices; ++m) {
        for (int row = warp; row < kExpertTile; row += 4) {
            const int route = tile[kExpertTile * m + row];
            if (route >= 0)
                storeMX(activation + size_t(route) * 2 * inter, inter, blockIdx.x * 32 + lane, values[m][row][lane]);
        }
    }
#endif
}
} // namespace ds_local_moe

void FastllmCudaV41GroupedTpMxfp4(const void *input, const int *ids, const float *scores,
        const uint8_t *const *weights, void *quantized, void *activation, void *partial, int *scratch,
        int rows, int hidden, int inter, int topk, int experts, float limit, const float *silu, float *output, bool laneMajor) {
    using namespace ds_local_moe;
    const int routes = rows * topk;
    const bool wide = FastllmCudaV41GateSlices(routes, experts) == 2;
    const int tiles = FastllmCudaV41ExpertTileCapacity(routes, experts);
    int *counts = scratch, *next = counts + experts, *tileExperts = next + experts, *map = tileExperts + tiles;
    auto stream = cudaStreamPerThread;
    cudaMemsetAsync(counts, 0, experts * sizeof(int), stream);
    cudaMemsetAsync(tileExperts, 0xff, size_t(tiles) * 17 * sizeof(int), stream);
    CountExpertRoutes<<<(routes + 255) / 256, 256, 0, stream>>>(ids, counts, routes, experts);
    if (wide)
        LayoutExpertTiles<2><<<experts, 128, 0, stream>>>(counts, next, tileExperts, experts);
    else
        LayoutExpertTiles<1><<<experts, 128, 0, stream>>>(counts, next, tileExperts, experts);
    ScatterExpertRoutes<<<(routes + 255) / 256, 256, 0, stream>>>(ids, next, map, routes, experts);
    auto *q = static_cast<uint8_t *>(quantized), *act = static_cast<uint8_t *>(activation);
    Pack<<<dim3((hidden + 255) / 256, rows), 256, 0, stream>>>(static_cast<const BF *>(input), q, hidden, 2 * hidden);
    auto gate = wide ? (laneMajor ? WideGate<2, true> : WideGate<2>) :
                       (laneMajor ? WideGate<1, true> : WideGate<1>);
    gate<<<dim3(inter / 32, wide ? tiles / 2 : tiles), 128, 0, stream>>>(
        q, act, weights, scores, tileExperts, map, hidden, inter, topk, limit, silu);
    if (wide)
        LaunchTiledDown<2>(act, static_cast<BF *>(partial), weights, tileExperts, map, hidden, inter, tiles, stream, laneMajor);
    else
        LaunchTiledDown<1>(act, static_cast<BF *>(partial), weights, tileExperts, map, hidden, inter, tiles, stream, laneMajor);
    MergeDown<<<dim3((hidden + 1023) / 1024, rows), 128, 0, stream>>>(
        static_cast<const BF *>(partial), ids, weights, output, hidden, experts, topk);
}
