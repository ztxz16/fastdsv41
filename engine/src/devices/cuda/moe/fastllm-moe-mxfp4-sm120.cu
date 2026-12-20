// V4.1 host-expert prefill: block-32 FP8 activations x MXFP4 weights.
// Keep the compact host/cache records intact; scratch belongs to the existing
// per-device MoE worker, so packing and GEMM need no new host synchronization.
#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include "../fastllm-bfloat16-silu.cuh"
#include "devices/cuda/fastllm-cuda-hybrid-output.h"
#include "utils.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstdlib>
// Define the tensor transform overload before SM120's FP4 shift traits.
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"

namespace fastllm_v41_mxfp4 {
using namespace cute;
__device__ size_t ScaleOffset(int row, int block, int kTiles) {
    return (size_t(row / 128) * kTiles + block / 4) * 512 +
        (row % 32) * 16 + (row % 128) / 32 * 4 + block % 4;
}

// The indexed path loads the original BF16 rows; the down path observes
// the same clipped gate, route multiplication order and BF16 boundary as
// DeepSeekV4PrepareMoeDownInputKernel. Neither materializes fake-quant BF16.
template<bool Down>
__device__ __forceinline__ void PackActivation(const __nv_bfloat16 *input, uint8_t *quant,
                               uint8_t *scales, int rows, int cols, const int *index,
                               const float *scores, float limit, const float *silu) {
    const int lane = threadIdx.x & 3, task = blockIdx.x * 64 + threadIdx.x / 4;
    const int blocks = cols / 32;
    const int row = task / blocks, block = task % blocks;
    // CUTLASS reads a whole scale atom for a partial M tile. Clear only
    // the padded scales here, without touching the input or padding A.
    if (row >= rows) {
        if (!lane) scales[ScaleOffset(row, block, cols / 128)] = 0;
        return;
    }
    const int col = block * 32 + lane * 8;
    const size_t offset = size_t(row) * cols + col;
    const size_t from = Down ? 2 * offset : size_t(index ? index[row] : row) * cols + col;
    uint4 packed[Down ? 2 : 1];
#pragma unroll
    for (int j = 0; j < (Down ? 2 : 1); ++j)
        packed[j] = reinterpret_cast<const uint4 *>(input + from)[j];
    const auto *bf = reinterpret_cast<const __nv_bfloat16 *>(packed);
    float v[8], maximum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if constexpr (Down) {
            float gate = __bfloat162float(bf[2*i]), up = __bfloat162float(bf[2*i+1]);
            if (limit > 0.f) {
                gate = fminf(gate, limit);
                up = fminf(limit, fmaxf(-limit, up));
            }
            const float h = __fmul_rn(FastllmCudaBFloat16Silu(gate, silu), up);
            v[i] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(scores[row], h)));
        } else {
            v[i] = __bfloat162float(bf[i]);
        }
        maximum = fmaxf(maximum, fabsf(v[i]));
    }
    const unsigned active = __activemask();
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, 2, 4));
    maximum = fmaxf(maximum, __shfl_xor_sync(active, maximum, 1, 4));
    const float clamped = fmaxf(maximum, 1e-4f);
    const unsigned bits = __float_as_uint(Down ? clamped / 448.f : clamped * (1.f / 448.f));
    const int exponent = min(254, int(bits >> 23) + int((bits & 0x7fffff) != 0));
    // The dequantization scale is an exact power of two.
    const float invScale = __frcp_rn(__uint_as_float(unsigned(exponent) << 23));
    __nv_fp8x4_e4m3 lo(make_float4(v[0] * invScale, v[1] * invScale, v[2] * invScale, v[3] * invScale));
    __nv_fp8x4_e4m3 hi(make_float4(v[4] * invScale, v[5] * invScale, v[6] * invScale, v[7] * invScale));
    *reinterpret_cast<uint2 *>(quant + offset) = make_uint2(lo.__x, hi.__x);
    if (!lane) scales[ScaleOffset(row, block, cols / 128)] = exponent;
}

// Each NUMA record is 16 packed E2M1 bytes followed by one UE8M0 byte.
// Split these into CUTLASS operands without materializing BF16 weights.
__device__ __forceinline__ void PackWeight(const uint8_t *input, uint8_t *quant, uint8_t *scales,
                           int rows, int cols, int start) {
    const int task = (blockIdx.x - start) * blockDim.x + threadIdx.x;
    const int blocks = cols / 32;
    if (task >= rows * blocks) return;
    const uint8_t *source = input + size_t(task) * 17;
    uint4 value;
    auto *bytes = reinterpret_cast<uint8_t *>(&value);
#pragma unroll
    for (int i = 0; i < 16; ++i) bytes[i] = source[i];
    reinterpret_cast<uint4 *>(quant)[task] = value;
    scales[ScaleOffset(task / blocks, task % blocks, cols / 128)] = source[16];
}

// One grid for both operands. Every CTA works on just one operand;
// the following GEMM remains the only cross-block dependency.
template<bool Down>
__global__ void PackOperands(const __nv_bfloat16 *input, uint8_t *a, uint8_t *sa, int m, int k,
                             const int *index, const float *scores, float limit, const float *silu,
                             const uint8_t *weight, uint8_t *b, uint8_t *sb, int n, int start) {
    if (blockIdx.x >= start) PackWeight(weight, b, sb, n, k, start);
    else PackActivation<Down>(input, a, sa, m, k, index, scores, limit, silu);
}

template<int TileN>
struct Projection {
    using Shape = cute::Shape<_128, Int<TileN>, _128>;
    using Cluster = cute::Shape<_1, _1, _1>;
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Shape, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto, float, float,
        void, cutlass::layout::RowMajor, 8, cutlass::bfloat16_t, cutlass::layout::RowMajor, 8,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
        cutlass::mx_float8_t<cutlass::float_e4m3_t>, cutlass::layout::RowMajor, 16,
        cutlass::mx_float4_t<cutlass::float_e2m1_t>, cutlass::layout::ColumnMajor, 32,
        float, Shape, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>,
        Mainloop, Epilogue, cutlass::gemm::PersistentScheduler>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static typename Gemm::Arguments Arguments(void *out, void *a, void *b, void *sa, void *sb, int m, int n, int k) {
        typename Gemm::Arguments args{};
        args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
        args.problem_shape = make_shape(m, n, k, 1);
        args.mainloop.ptr_A = static_cast<typename Gemm::ElementA *>(a);
        args.mainloop.ptr_B = static_cast<typename Gemm::ElementB *>(b);
        args.mainloop.ptr_SFA = static_cast<cutlass::float_ue8m0_t *>(sa);
        args.mainloop.ptr_SFB = static_cast<cutlass::float_ue8m0_t *>(sb);
        args.mainloop.dA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, k, 1});
        args.mainloop.dB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1});
        args.mainloop.layout_SFA = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(args.problem_shape);
        args.mainloop.layout_SFB = Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(args.problem_shape);
        args.epilogue.ptr_D = static_cast<cutlass::bfloat16_t *>(out);
        args.epilogue.dD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1});
        args.epilogue.dC = args.epilogue.dD;
        args.epilogue.thread.alpha = 1.f;
        args.epilogue.thread.beta = 0.f;
        args.hw_info.cluster_shape = dim3(1, 1, 1);
        return args;
    }
};

// Each CTA consumes one SM. Halve N only when the resulting increase in
// full waves is small enough to offset a mostly empty last wave. Both
// shapes traverse the same K tiles and use the same scale layout.
bool PreferNarrowTile(int m, int n) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, FastllmCudaGetDevice()) != cudaSuccess ||
        sms <= 0) return false;
    const int64_t tiles = ((m + 127) / 128) * int64_t(n / 128);
    const int64_t wide = (tiles + sms - 1) / sms;
    const int64_t narrow = (2 * tiles + sms - 1) / sms;
    return 3 * narrow <= 5 * wide;
}

template<int TileN>
bool RunProjection(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output,
                   fastllm::Data &scratch, int m, int n, int k, const int *index,
                   const float *scores, float limit, const float *silu) {
    using namespace fastllm;
    using Op = Projection<TileN>;
    using Gemm = typename Op::Gemm;
    const auto align = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
    const size_t ab = align(size_t(m) * k), bb = align(size_t(n) * k / 2);
    const size_t as = align(size_t((m + 127) / 128) * 128 * (k / 32));
    const size_t bs = align(size_t(n) * (k / 32));
    const size_t workspaceBytes = Gemm::get_workspace_size(Op::Arguments(nullptr,nullptr,nullptr,nullptr,nullptr,m,n,k));
    const size_t total = ab + bb + as + bs + workspaceBytes;
    if (total > INT_MAX) return false;
    scratch.dataType = INT8;
    scratch.UpdateUnitSize();
    scratch.Resize({int(total)});
    scratch.ToDevice(CUDA, {FastllmCudaGetDevice()}, false);
    scratch.Allocate(false);
    output.dataType = BFLOAT16;
    output.UpdateUnitSize();
    output.Resize({m, n});
    output.ToDevice(CUDA, {FastllmCudaGetDevice()}, false);
    output.Allocate(false);
    auto *a = static_cast<uint8_t *>(scratch.cudaData), *b = a + ab, *sa = b + bb, *sb = sa + as;
    auto args = Op::Arguments(output.cudaData, a, b, sa, sb, m, n, k);
    if (Gemm::can_implement(args) != cutlass::Status::kSuccess) return false;
    const auto stream = cudaStreamPerThread;
    const auto *x = static_cast<const __nv_bfloat16 *>(input.cudaData);
    const auto *w = static_cast<const uint8_t *>(weight.cudaData);
    // Each activation CTA covers 64 blocks of 32 channels. A 128-row
    // scale atom therefore uses exactly k/16 CTAs (k is a multiple of 128).
    const int aBlocks = ((m + 127) / 128) * (k / 16);
    const int blocks = aBlocks + (n * (k / 32) + 255) / 256;
    if (scores) PackOperands<true><<<blocks, 256, 0, stream>>>(
        x, a, sa, m, k, nullptr, scores, limit, silu, w, b, sb, n, aBlocks);
    else PackOperands<false><<<blocks, 256, 0, stream>>>(
        x, a, sa, m, k, index, nullptr, 0.f, nullptr, w, b, sb, n, aBlocks);
    Gemm gemm;
    AssertInFastLLM(gemm.initialize(args, sb + bs, stream) == cutlass::Status::kSuccess &&
                   gemm.run(stream) == cutlass::Status::kSuccess,
                   "V4.1 SM120 W4A8 GEMM failed.");
    return true;
}
}

bool FastllmCudaHybridMxfp4Projection(const fastllm::Data &input, const fastllm::Data &weight,
        fastllm::Data &output, fastllm::Data &scratch, int m, const int *index,
        const float *scores, float limit) {
    using namespace fastllm;
    using namespace fastllm_v41_mxfp4;
    const char *enabled = std::getenv("FASTLLM_CUTLASS_MXFP4");
    if ((enabled && enabled[0] == '0') || FastllmCudaGraphIsCapturingFast() ||
        FastllmCudaRuntimeArch() < 120 || FastllmCudaRuntimeArch() > 121 ||
        input.dataType != BFLOAT16 || input.dims.size() != 2 || !input.cudaData ||
        weight.dataType != NVFP4_BLOCK_32_E8M0 || weight.IsRepacked || !weight.cudaData ||
        weight.dims.size() != 2 || (index && scores) ||
        input.dims[1] != (scores ? 2LL : 1LL) * weight.dims[1] ||
        (!index && input.dims[0] != m) || (uintptr_t(input.cudaData) & 15) ||
        input.multiDeviceData || weight.multiDeviceData || output.multiDeviceData ||
        &input == &output || &weight == &output) return false;
    const int n = weight.dims[0], k = weight.dims[1];
    // Large routed projections amortize a partial M tile much sooner
    // than small dense matrices, even when the token count is modest.
    const bool wideRouted = (index || scores) && int64_t(n) * k >= (1 << 23);
    if (m < (wideRouted ? 16 : 128) || n <= 0 || k <= 0 || n % 128 || k % 128 ||
        int64_t(n) * k > INT_MAX || int64_t(m) * k > INT_MAX || int64_t(m) * n > INT_MAX) return false;
    const float *silu = scores ? FastllmCudaBFloat16SiluTable() : nullptr;
    if (scores && !silu) return false;
    if (wideRouted && PreferNarrowTile(m, n) &&
        RunProjection<64>(input, weight, output, scratch, m, n, k, index, scores, limit, silu)) return true;
    return RunProjection<128>(input, weight, output, scratch, m, n, k, index, scores, limit, silu);
}

bool FastllmCudaV41Mxfp4Linear(const fastllm::Data &input, const fastllm::Data &weight,
                             fastllm::Data &output, fastllm::Data &scratch) {
    return input.dims.size() == 2 && FastllmCudaHybridMxfp4Projection(
        input, weight, output, scratch, input.dims[0], nullptr, nullptr, 0.f);
}
