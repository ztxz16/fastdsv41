// SM120 graph-only EP8 for replicated V4.1 routes. Like VerifyMegaMoE,
// each rank runs one cooperative grid. The full graph already distributes
// the input, so this grid never touches peer memory or waits for another GPU.
// Reuse the existing Marlin weights and the exact same capture-owned scratch.
#include "devices/cuda/fastllm-cuda-graph-api.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda_fp8.h>
#include <vector>

#include "devices/cuda/fastllm-v41-route-order.cuh"
#include "../models/deepseekv41-router-tc.cuh"
#include <deep_gemm/mma/sm120.cuh>
namespace {
struct Arg {
    const unsigned char *gate, *gateScale, *down, *downScale;
    void *inter;
    __nv_bfloat16 *partial;
    void *packed;
    int *order, *tiles, *padded;
    const __nv_bfloat16 *x;
    int *ids;
    float *scores;
    float *out;
    int rows, rank;
    float limit;
};

using BF = __nv_bfloat16;
constexpr int H = 5120, D = 2304, T = 6, E = 48;
constexpr unsigned full = ~0u;
constexpr int threads = 256;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Each warp packs one block of 32 after BF16 rounding. Regroup the 2x2 words
// to match the N64/K16 Marlin nibbles rather than transposing the layer twice.
template <int Width>
__device__ __forceinline__ void pack(unsigned char *base, int row, int group, float x) {
    const int lane = threadIdx.x % 32;
    float mx = fmaxf(1.e-4f, fabsf(x));
#pragma unroll
    for (int j = 16; j; j >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(full, mx, j));
    const unsigned bits = __float_as_uint(mx * (1.f / 448.f));
    const int e = (bits >> 23) + ((bits & 0x7fffffu) != 0);
    auto p = base + row * (Width + Width / 32);
    if (lane == 0) p[Width + group] = e;
    const int dst = (lane & 6) * 4 + ((lane & 16) >> 2) + ((lane & 1) << 1) + ((lane & 8) >> 3);
    const float scaled = e < 254 ? x * __uint_as_float((254 - e) << 23) : x / __uint_as_float(unsigned(e) << 23);
    p[group * 32 + dst] = __nv_fp8_e4m3(scaled).__x;
}
__device__ __forceinline__ void plan(const Arg &a) {
    int w = threadIdx.x / 32, lane = threadIdx.x % 32, n = a.rows * T;
    __shared__ int total;
    __shared__ int owners[512];
    for (int i = threadIdx.x; i < n; i += threads)
        owners[i] = a.ids[i];
    if (!threadIdx.x) total = 0;
    __syncthreads();
    // One warp per local expert. Tile order is immaterial: the output
    // remains addressed by global slot, even for duplicates and overflow tiles.
    for (int e = w; e < E; e += 8) {
        int num = 0;
        for (int j = 0; j < (n + 31) / 32; j++) {
            const int i = lane + 32 * j;
            unsigned bits = __ballot_sync(full, i < n && owners[i] == 8 * e + a.rank);
            num += __popc(bits);
        }
        if (!num) continue;
        int at = lane == 0 ? atomicAdd(&total, (num + 7) / 8) : 0;
        at = __shfl_sync(full, at, 0);
        for (int j = lane; j < (num + 7) / 8; j += 32)
            a.tiles[at + j] = e;
        int pos = at * 8;
        if (num % 8 && lane < 8 - num % 8) a.order[pos + num + lane] = -1;
        for (int j = 0; j < (n + 31) / 32; j++) {
            const int i = lane + 32 * j;
            const unsigned m = __ballot_sync(full, i < n && owners[i] == 8 * e + a.rank);
            if (m >> lane & 1) a.order[pos + __popc(m & ((1u << lane) - 1))] = 32 * j + lane;
            pos += __popc(m);
        }
    }
    __syncthreads();
    if (!threadIdx.x) *a.padded = total;
}
__device__ __forceinline__ uint32_t word(uint4 v, int idx) {
    return idx == 0 ? v.x : idx == 1 ? v.y : idx == 2 ? v.z : v.w;
}
// At most eight top-k rows: an expert occurs at most once per row, so
// each active local expert needs just one MMA tile. Two warp ballots cover
// both the 48 local experts and all 8*6 route slots, in ascending order.
struct Mask {
    unsigned lo, hi;
    __device__ int count() const { return __popc(lo) + __popc(hi); }
    __device__ int nth(int i) const {
        int split = __popc(lo);
        if (i < split) return __fns(lo, 0, i + 1);
        return i < split + __popc(hi) ? 32 + int(__fns(hi, 0, i - split + 1)) : -1;
    }
};
struct DirectPlan {
    static_assert(E <= 64 && 8 * T <= 64);
    int first, second;
    Mask experts;
    __device__ void load(const Arg &a) {
        const int lane = threadIdx.x % 32;
        auto owner = [&](int slot) {
            int id = slot < a.rows * T ? a.ids[slot] : -1;
            return id >= 0 && (id & 7) == a.rank ? id / 8 : -1;
        };
        first = owner(lane);
        second = owner(lane + 32);
        auto bit = [](int i) { return unsigned(i) < 32 ? 1u << i : 0u; };
        experts.lo = __reduce_or_sync(full, bit(first) | bit(second));
        experts.hi = __reduce_or_sync(full, bit(first - 32) | bit(second - 32));
    }
    __device__ Mask routes(int e) const {
        return {__ballot_sync(full, first == e), __ballot_sync(full, second == e)};
    }
};
// Each warp loads one contiguous 16 x 64 Marlin tile per half K step.
// Four splits per group of 64 outputs, paired with Up (or the next 64
// Down outputs). Map the permuted nibble order and the UE8M0 scale pairs
// to m16n8k32 register fragments without materializing dequantized weights.
template <bool gate, bool Direct = false>
__device__ __forceinline__ void project(const Arg &a, float (*sm)[8][72]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int N = gate ? 2 * D : H, K = gate ? H : D, blocks = N / 128;
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32, q = lane / 4, quad = lane % 4;
    DirectPlan plan;
    if constexpr (Direct) plan.load(a);
    int n = Direct ? plan.experts.count() : *a.padded;
    for (int task = blockIdx.x; task < blocks * n; task += gridDim.x) {
        const int tile = task / blocks, start = task % blocks * (gate ? 64 : 128);
        const int col = start + (w / 4) * (gate ? D : 64);
        const int e = Direct ? plan.experts.nth(tile) : a.tiles[tile];
        Mask slots;
        if constexpr (Direct) slots = plan.routes(e);
        auto id = [&](int i) { return Direct ? slots.nth(i) : a.order[tile * 8 + i]; };
        const int slot = id(q);
        const int row = slot < 0 ? id(0) : slot;
        const unsigned char *x =
                (const unsigned char *)(gate ? a.packed : a.inter) + (gate ? row / T : row) * (K + K / 32);
        const auto wp =
                reinterpret_cast<const uint4 *>((gate ? a.gate : a.down) + e * (N * K / 2) + col * 8) + lane;
        const auto sp = (gate ? a.gateScale : a.downScale) + e * (N * K / 32) + col + q * 8;
        float acc[4][4] = {};
#pragma unroll 4
        for (int k = w % 4; k < K / 32; k += 4) {
            uint4 lo = wp[k * N];
            uint4 hi = wp[k * N + N / 2];
            uint2 bs = reinterpret_cast<const uint2 *>(sp + k * N)[0];
            uint2 v = reinterpret_cast<const uint2 *>(x + k * 32)[quad];
            const unsigned xregs[2] = {v.x, v.y};
            const uint8_t scale = x[K + k];
            const int shift = 16 * (lane & 1);
            unsigned sa = (bs.x >> shift) & 65535u, sb = bs.y >> shift;
            const unsigned s = sa | (sb << 16);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned l = word(lo, j), h = word(hi, j);
                unsigned ar[4] = {__byte_perm(l << 2, l >> 2, 0x6240) & 0x3c3c3c3cu,
                                  __byte_perm(l << 2, l >> 2, 0x7351) & 0x3c3c3c3cu,
                                  __byte_perm(h << 2, h >> 2, 0x6240) & 0x3c3c3c3cu,
                                  __byte_perm(h << 2, h >> 2, 0x7351) & 0x3c3c3c3cu};
                deep_gemm::mma::sm120::fp4_fp8_mixed_mma_block_scaled(acc[j], ar, xregs, (s >> (8 * j)) & 255,
                                                                      scale);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int t = 0; t < 4; t++)
                sm[w][2 * quad + (t & 1)][16 * j + 8 * (t / 2) + q] = acc[j][t];
        __syncthreads();
#pragma unroll
        for (int h = 0; h < (gate ? 2 : 4); h++) {
            const int member = (tid / 64) + 4 * (h % 2), route = id(member);
            if (route >= 0) {
                float g = 0, u = 0;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    g += sm[k + 4 * (h / 2)][member][tid % 64];
                    if constexpr (gate) u += sm[k + 4][member][tid % 64];
                }
                if constexpr (gate) {
                    g = fminf(bf(g), a.limit);
                    u = fminf(a.limit, fmaxf(-a.limit, bf(u)));
                    const float z = bf((g / (1.f + expf(-g))) * u * a.scores[route]);
                    pack<D>((unsigned char *)a.inter, route, (start + tid % 64) / 32, z);
                } else
                    a.partial[route * H + start + (h / 2) * 64 + tid % 64] = __float2bfloat16_rn(g);
            }
        }
        __syncthreads();
    }
#endif
}
struct Router {
    const float *partial;
    float *logits;
    const float *bias;
    float invTemp, scale;
};

// Row CTAs finish routing while the rest pack the input. Both projections
// read the same published ids. No global tile allocator or extra grid barrier.
__global__ __launch_bounds__(threads, 3) void V41VerifyRoutedMegaMoE(Arg a, Router router) {
    auto grid = cooperative_groups::this_grid();
    __shared__ float sm[8][8][72];
    if (blockIdx.x < a.rows) {
        V41VerifyRouterFinishRow<384, T, false, threads>(router.partial, router.logits, router.bias, a.ids,
                                                         a.scores, a.rows, router.invTemp, router.scale, nullptr,
                                                         nullptr, nullptr);
    } else {
        for (int i = (blockIdx.x - a.rows) * threads + threadIdx.x; i < a.rows * H;
             i += (gridDim.x - a.rows) * threads)
            pack<H>((unsigned char *)a.packed, i / H, (i % H) / 32, __bfloat162float(a.x[i]));
    }
    grid.sync();
    project<true, true>(a, sm);
    grid.sync();
    project<false, true>(a, sm);
}
template <bool Reduce>
__global__ __launch_bounds__(threads, 3) void V41VerifyMegaMoE(Arg a) {
    auto grid = cooperative_groups::this_grid();
    __shared__ float sm[8][8][72];
    if (blockIdx.x == 0)
        plan(a);
    else
        for (int i = (blockIdx.x - 1) * threads + threadIdx.x; i < a.rows * H; i += (gridDim.x - 1) * threads)
            pack<H>((unsigned char *)a.packed, i / H, (i % H) / 32, __bfloat162float(a.x[i]));
    grid.sync();
    project<true>(a, sm);
    grid.sync();
    project<false>(a, sm);
    if constexpr (!Reduce) return;
    grid.sync();
    for (int i = blockIdx.x * threads + threadIdx.x; i < a.rows * H; i += gridDim.x * threads) {
        float sum = 0;
        const int row = i / H;
#pragma unroll
        for (int j = 0; j < T; j++) {
            int route = row * T + j;
            int id = a.ids[route];
            if (unsigned(id) < E * 8 && (id & 7) == a.rank) sum += __bfloat162float(a.partial[route * H + i % H]);
        }
        a.out[i] = sum;
    }
}
} // namespace

void *FastllmCudaV41EpMegaKernel() { return (void *)V41VerifyMegaMoE<false>; }

// Both nodes belong to unpublished clones. The independent shared branch
// never reads the routing outputs; the owner reduction depends on this grid.
bool FastllmCudaV41AttachEpRouter(cudaGraphNode_t node, cudaKernelNodeParams launch, void **route, int rows) {
    Arg a = *static_cast<const Arg *>(launch.kernelParams[0]);
    Router router{*static_cast<const float **>(route[0]), *static_cast<float **>(route[1]),
                  *static_cast<const float **>(route[2]), *static_cast<float *>(route[6]),
                  *static_cast<float *>(route[7])};
    cudaKernelNodeAttrValue attr{};
    int device, sms, resident;
    if (a.rows != rows || rows < 2 || rows > 8 || a.ids != *static_cast<int **>(route[3]) ||
        a.scores != *static_cast<float **>(route[4]) || !router.partial || !router.logits || !router.bias ||
        launch.blockDim.x != threads || launch.gridDim.x <= rows ||
        cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &attr) != cudaSuccess ||
        !attr.cooperative || cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, V41VerifyRoutedMegaMoE, threads, 0) !=
                cudaSuccess ||
        launch.gridDim.x > sms * resident)
        return false;
    void *args[] = {&a, &router};
    // Fit whole Gate/Up tiles, leaving at least one Down tile's worth of
    // residency for the parallel shared branch. Never shrink the original grid.
    constexpr int gateBlocks = D / 64, downBlocks = H / 128;
    const int capacity = (sms * resident - downBlocks) / gateBlocks * gateBlocks;
    if (capacity > int(launch.gridDim.x)) launch.gridDim.x = capacity;
    launch.func = (void *)V41VerifyRoutedMegaMoE;
    launch.kernelParams = args;
    return cudaGraphKernelNodeSetParams(node, &launch) == cudaSuccess &&
           cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeCooperative, &attr) == cudaSuccess;
}

void *FastllmCudaV41LocalEpActivationKernel();
void *FastllmCudaV41MarlinReduceKernel();
void *FastllmCudaV41MarlinJoinKernel();
void *FastllmCudaV41MarlinDownKernel();
bool FastllmCudaV41MarlinSequence(void *group, void *gate, void *down, bool compact);

// Mutate an unpublished clone only. With a joined return, the rank collective
// reads the BF16 route slots directly; otherwise leave the original FP32 ABI.
bool FastllmCudaV41FoldMarlin(cudaGraph_t graph, cudaGraphNode_t reduce, int rank, bool joined, int *rowCount) {
    if (!graph || !reduce || !rowCount || unsigned(rank) >= 8) return false;
    int device, sms, coop, resident;
    const auto kernel = joined ? V41VerifyMegaMoE<false> : V41VerifyMegaMoE<true>;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess || sms < 2 ||
        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device) != cudaSuccess || !coop ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, threads, 0) != cudaSuccess || resident < 1)
        return false;
    // The shared branch must not have a dependency into the middle of this chain.
    cudaGraphNode_t nodes[5] = {nullptr, nullptr, nullptr, nullptr, reduce};
    cudaKernelNodeParams params[5]{};
    for (int i = 4; i >= 0; --i) {
        cudaGraphNodeType type;
        size_t n = 0;
        if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess || type != cudaGraphNodeTypeKernel ||
            !FastllmCudaGraphInspectKernel(nodes[i], params[i]) || !params[i].kernelParams || params[i].extra)
            return false;
        // Wide graphs join the shared result at the local reduction.
        // Find the routed producer by its actual kernel, not by edge order.
        if (i == 4 && joined && params[i].func == FastllmCudaV41MarlinJoinKernel()) {
            cudaGraphNode_t parents[2];
            if (FastllmCudaGraphNodeGetDependencies(nodes[i], nullptr, &n) != cudaSuccess || n == 0 || n > 2 ||
                FastllmCudaGraphNodeGetDependencies(nodes[i], parents, &n) != cudaSuccess)
                return false;
            for (size_t j = 0; j < n; ++j) {
                cudaKernelNodeParams candidate{};
                if (cudaGraphNodeGetType(parents[j], &type) != cudaSuccess) return false;
                if (type != cudaGraphNodeTypeKernel) continue;
                if (!FastllmCudaGraphInspectKernel(parents[j], candidate)) return false;
                if (candidate.func != FastllmCudaV41MarlinDownKernel()) continue;
                if (nodes[3]) return false;
                nodes[3] = parents[j];
            }
            if (!nodes[3] || FastllmCudaGraphNodeGetDependentNodes(nodes[3], nullptr, &n) != cudaSuccess || n != 1)
                return false;
            continue;
        }
        if (i && (FastllmCudaGraphNodeGetDependencies(nodes[i], nullptr, &n) != cudaSuccess || n != 1 ||
                  FastllmCudaGraphNodeGetDependencies(nodes[i], &nodes[i - 1], &n) != cudaSuccess ||
                  FastllmCudaGraphNodeGetDependentNodes(nodes[i - 1], nullptr, &n) != cudaSuccess || n != 1))
            return false;
    }
    const bool shared = joined && params[4].func == FastllmCudaV41MarlinJoinKernel();
    if ((!shared && params[4].func != FastllmCudaV41MarlinReduceKernel()) ||
        params[2].func != FastllmCudaV41LocalEpActivationKernel())
        return false;
    auto data = [](void **p, int j) { return *static_cast<void **>(p[j]); };
    auto val = [](void **p, int j) { return *static_cast<int *>(p[j]); };
    auto r = params[4].kernelParams;
    const int rows = val(r, 3);
    if (rows < 2 || rows > 512 / T) return false;
    const int routes = rows * T;
    const bool compact = rows <= 8;
    if (val(r, 4) != T || val(r, 5) != rank || val(r, 6) != 8 || val(r, 7) != H ||
        (data(r, 8) != nullptr) != shared || (*rowCount && *rowCount != rows) ||
        !FastllmCudaV41MarlinSequence(params[0].func, params[1].func, params[3].func, compact))
        return false;
    auto m = params[0].kernelParams, g = params[1].kernelParams;
    auto act = params[2].kernelParams, d = params[3].kernelParams;
    int pos = compact ? 4 : 3;
    if (val(m, pos + 1) != routes || val(m, pos + 2) != E || val(m, pos + 3) != rank || val(m, pos + 4) != 8 ||
        data(m, 0) != data(r, 1) || (compact && data(m, 3)) || data(m, 1) != data(g, 10) ||
        data(m, 2) != data(g, 11) || data(m, pos) != data(g, 12) || data(d, 10) != data(g, 10) ||
        data(d, 11) != data(g, 11) || data(d, 12) != data(g, 12) || val(g, 14) != T || val(g, 17) != rows ||
        val(g, 18) != D * 2 || val(g, 19) != H || val(d, 14) != 1 || val(d, 17) != routes || val(d, 18) != H ||
        val(d, 19) != D || *static_cast<bool *>(g[15]) || *static_cast<bool *>(d[15]) ||
        data(act, 0) != data(g, 2) || data(act, 1) != data(d, 0) || val(act, 2) != routes * D / 2 ||
        val(act, 3) != D / 2 || *static_cast<float *>(act[4]) != 10.f || data(act, 5) != data(g, 13) ||
        data(act, 6) != data(r, 1) || val(act, 7) != rank || data(d, 2) != data(r, 0))
        return false;
    Arg a{static_cast<const unsigned char *>(data(g, 1)),
          static_cast<const unsigned char *>(data(g, 6)),
          static_cast<const unsigned char *>(data(d, 1)),
          static_cast<const unsigned char *>(data(d, 6)),
          data(g, 2),
          static_cast<BF *>(data(d, 2)),
          data(g, 3),
          static_cast<int *>(data(m, 1)),
          static_cast<int *>(data(m, 2)),
          static_cast<int *>(data(m, pos)),
          static_cast<const BF *>(data(g, 0)),
          static_cast<int *>(data(m, 0)),
          static_cast<float *>(data(act, 5)),
          static_cast<float *>(data(r, 2)),
          rows,
          rank,
          10.f};
    // Gate/Up has four bytes per intermediate value per route; the K32
    // activation needs 33/32. Marlin split-K scratch holds packed input.
    if (!a.packed || !a.inter || !a.partial || !a.gate || !a.down || !a.gateScale || !a.downScale || !a.order ||
        !a.tiles || !a.padded || !a.x || !a.scores || !a.ids || !a.out ||
        size_t(rows) * (H + H / 32) > size_t(sms) * 4 * 8 * 256 * 2 * sizeof(float))
        return false;
    void *args[] = {&a};
    cudaKernelNodeParams launch{};
    launch.func = reinterpret_cast<void *>(kernel);
    launch.kernelParams = args;
    // A fully occupied cooperative grid can serialize the shared expert
    // (including its peer rendezvous) behind the slowest routed projection.
    launch.gridDim = dim3(sms * (resident > 2 ? 2 : resident));
    launch.blockDim = dim3(threads);
    cudaKernelNodeAttrValue attr{};
    attr.cooperative = 1;
    const int last = joined ? 3 : 4;
    if (cudaGraphKernelNodeSetParams(nodes[0], &launch) != cudaSuccess ||
        cudaGraphKernelNodeSetAttribute(nodes[0], cudaKernelNodeAttributeCooperative, &attr) != cudaSuccess)
        return false;
    // Retain the original join edge(s), even if the local reduction is a leaf.
    size_t n = 0;
    if (FastllmCudaGraphNodeGetDependentNodes(nodes[last], nullptr, &n) != cudaSuccess) return false;
    std::vector<cudaGraphNode_t> next(n);
    if (n && FastllmCudaGraphNodeGetDependentNodes(nodes[last], next.data(), &n) != cudaSuccess) return false;
    for (int i = 1; i <= last; ++i)
        if (cudaGraphDestroyNode(nodes[i]) != cudaSuccess) return false;
    for (auto child : next)
        if (FastllmCudaGraphAddDependencies(graph, nodes, &child, 1) != cudaSuccess) return false;
    *rowCount = rows;
    return true;
}
