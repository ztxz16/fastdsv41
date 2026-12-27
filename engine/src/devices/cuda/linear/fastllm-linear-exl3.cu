#include "exl3.h"
#include "utils.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <map>
#include <memory>
#include <tuple>
#include <type_traits>
#include <mutex>
#include <set>
#include <thread>
#include <climits>
#include "devices/cuda/fastllm-kernel-benchmark.cuh"

#ifdef FASTLLM_USE_MAYA_EXL3
bool FastllmCudaExl3MayaGrouped(const fastllm::Data &, const fastllm::Data &, fastllm::Data &);
bool FastllmCudaExl3MayaLinearShared(const fastllm::Data &, fastllm::Data *const *, fastllm::Data *const *, int);
bool FastllmCudaExl3MayaLinear(const fastllm::Data &, fastllm::Data &, const fastllm::Data &, fastllm::Data &);
bool FastllmCudaExl3MayaMoe(const fastllm::Data &, fastllm::Data &, const fastllm::Data &, const fastllm::Data &, fastllm::Data **, int, float);
bool FastllmCudaExl3MayaCache(const fastllm::Data &, const uint8_t *, const int32_t *, const uint64_t *, size_t, size_t, int, int, int, const float *, int, float, float *, int, const int32_t *, int, bool);
void FastllmCudaReleaseExl3Maya(const fastllm::Data *);
bool FastllmCudaExl3MayaMoeGraphReady(const fastllm::Data *, int, int);
#endif

#include "fastllm-exl3-shards.cuh"
namespace {
constexpr float kNormalization = 0.08838834764831845f;
__device__ float ReadActivation(const void *data, int type, size_t at) {
    if (type == fastllm::FLOAT32) return static_cast<const float *>(data)[at];
    const unsigned short bits = static_cast<const unsigned short *>(data)[at];
    return type == fastllm::FLOAT16 ? __half2float(__ushort_as_half(bits)) : __uint_as_float(unsigned(bits) << 16);
}
__device__ void WriteActivation(void *data, int type, size_t at, float value) {
    if (type == fastllm::FLOAT32) { static_cast<float *>(data)[at] = value; return; }
    unsigned short bits;
    if (type == fastllm::FLOAT16) bits = __half_as_ushort(__float2half_rn(value));
    else {
        unsigned word = __float_as_uint(value);
        word += 0x7fff + ((word >> 16) & 1);
        bits = word >> 16;
    }
    static_cast<unsigned short *>(data)[at] = bits;
}
__device__ float Rotate(float value, float *shared) {
    const int lane = threadIdx.x;
    // Five butterfly stages stay within a warp on every supported SM.
    for (int bit = 1; bit < 32; bit <<= 1) {
        float peer = __shfl_xor_sync(0xffffffffu, value, bit);
        value = (lane & bit) ? peer - value : value + peer;
    }
    for (int bit = 32; bit < 128; bit <<= 1) {
        shared[lane] = value;
        __syncthreads();
        float peer = shared[lane ^ bit];
        __syncthreads();
        value = (lane & bit) ? peer - value : value + peer;
    }
    return value * kNormalization;
}
__device__ __forceinline__ float TrellisCode(unsigned state) {
    const unsigned mixed = state * 0x83dcd12du;
    const unsigned bytes = __dp4a(mixed, 0x01010101u, 0u);
    const float code = fmaf(1024.0f + bytes, __half2float(__ushort_as_half(0x1eee)),
                           __half2float(__ushort_as_half(0xc931)));
    return __half2float(__float2half_rn(code));
}
template<int twiceBits>
__device__ float DecodeWeight(const unsigned *trellis, int inputs, int outputs, int r, int c) {
    const int lr = r & 15, lc = c & 15;
    const int step = (lr & 1) | ((lr >> 3) << 1) | ((lc >> 3) << 2) |
                     (((lr >> 1) & 3) << 3) | ((lc & 7) << 5);
    const int ring = 128 * twiceBits;
    const int begin = (((step + 1) * twiceBits / 2) + ring - 16) % ring;
    const unsigned *tile = trellis + (size_t(r / 16) * (outputs / 16) + c / 16) * (4 * twiceBits);
    const int index = begin / 32;
    const unsigned long long pair = (static_cast<unsigned long long>(tile[index]) << 32) |
                                     tile[(index + 1) % (4 * twiceBits)];
    const unsigned state = (pair >> (48 - (begin & 31))) & 65535;
    return TrellisCode(state);
}
// One warp per contiguous 128-channel block. The last two butterfly
// stages stay in registers; keep the original FP32 reduction order.
__device__ __forceinline__ void RotateWarp(float (&x)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = __shfl_xor_sync(0xffffffffu, x[j], bit);
            x[j] = (lane & bit) ? peer - x[j] : x[j] + peer;
        }
    }
    const float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
    x[0] = (a + c) * kNormalization; x[1] = (b + d) * kNormalization;
    x[2] = (a - c) * kNormalization; x[3] = (b - d) * kNormalization;
}
template<class T>
__global__ void PrepareInput(const void *input, int type, const unsigned short *scale, T *rotated, int inputs, int rowStride) {
    const int col = (blockIdx.x % (inputs / 128)) * 128 + (threadIdx.x & 31);
    const size_t row = blockIdx.x / (inputs / 128);
    float x[4];
#pragma unroll
    for (int j=0; j<4; ++j) {
        const int c = col + j * 32;
        x[j] = ReadActivation(input, type, row * rowStride + c) * __half2float(__ushort_as_half(scale[c]));
    }
    RotateWarp(x);
#pragma unroll
    for (int j=0; j<4; ++j) {
        const half rounded = __float2half_rn(x[j]);
        const size_t at = row * inputs + col + j * 32;
        if constexpr (std::is_same<T, half>::value) rotated[at] = rounded;
        else rotated[at] = __half2float(rounded);
    }
}
// The small-batch path never expands weights. Splitting the input supplies
// enough independent blocks even for narrow expert projections. Each output
// reduces its pieces in a fixed order; no floating-point atomics are required.
template<int twiceBits>
__global__ void DirectProduct(const unsigned *trellis, const float *input, float *partial,
                              int inputs, int outputs, int splits) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int split = blockIdx.y, row = blockIdx.z;
    const int first = split * 256, end = min(first + 256, inputs);
    float sum = 0;
    for (int r = first; r < end; ++r)
        sum = fmaf(input[size_t(row) * inputs + r], DecodeWeight<twiceBits>(trellis, inputs, outputs, r, c), sum);
    partial[(size_t(row) * splits + split) * outputs + c] = sum;
}
// Up through four bits the entire 16x16 ring fits in one register per
// lane. Load each packed word once and extract the same wrapping states
// as DecodeWeight. Half-warps write contiguous rows of the GEMM operand.
template<int twiceBits>
__global__ void ExpandTile(const unsigned *trellis, unsigned short *matrix, int k, int n) {
    constexpr int words = 4 * twiceBits, ring = words * 32;
    const int lane = threadIdx.x & 31, r = lane & 15;
    const size_t tile = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const int tileCol = tile % (n / 16), tileRow = tile / (n / 16);
    const unsigned word = lane < words ? trellis[tile * words + lane] : 0;
    const int step = (r & 1) | ((r >> 3) << 1) | (((r >> 1) & 3) << 3) | ((lane >> 4) << 5);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int pos = step + (j & 3) * 64 + (j >> 2) * 4;
        const int begin = ((pos + 1) * twiceBits / 2 + ring - 16) % ring;
        const int i = begin >> 5;
        const unsigned hi = __shfl_sync(0xffffffffu, word, i);
        const unsigned lo = __shfl_sync(0xffffffffu, word, i + 1 == words ? 0 : i + 1);
        const unsigned state = __funnelshift_l(lo, hi, begin & 31) >> 16;
        const int c = tileCol * 16 + (lane >> 4) + 2 * j;
        matrix[size_t(c)*k + tileRow*16 + r] = __half_as_ushort(__float2half_rn(TrellisCode(state)));
    }
}
template<int twiceBits>
__global__ void ExpandInner(const unsigned *trellis, unsigned short *matrix,
                            int inputs, int outputs) {
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= size_t(inputs) * outputs) return;
    const int c = at / inputs, r = at % inputs;
    matrix[at] = __half_as_ushort(__float2half_rn(DecodeWeight<twiceBits>(trellis, inputs, outputs, r, c)));
}
__global__ void FinishOutput(const float *partial, const unsigned short *scale, const float *bias,
                             void *output, int type, int outputs, int totalOutputs, int offset, int splits) {
    const int col = (blockIdx.x % (outputs / 128)) * 128 + (threadIdx.x & 31), row = blockIdx.x / (outputs / 128);
    float x[4] = {};
    for (int split = 0; split < splits; ++split) {
        const auto *src = partial + (size_t(row) * splits + split) * outputs + col;
#pragma unroll
        for (int j=0; j<4; ++j) x[j] += src[j*32];
    }
    RotateWarp(x);
#pragma unroll
    for (int j=0; j<4; ++j) {
        const int c = col + j * 32;
        float value = x[j] * __half2float(__ushort_as_half(scale[c]));
        if (bias) value += bias[offset + c];
        WriteActivation(output, type, size_t(row) * totalOutputs + offset + c, value);
    }
}
template<int twiceBits>
void Product(const unsigned *trellis, const float *input, float *partial, unsigned short *decoded,
             int k, int n, int rows, int splits, cudaStream_t stream) {
    // Dispatch on the destination, not the last row tile: even a one-row
    // tail in the batched prefill path requires a complete matrix.
    if (!decoded) DirectProduct<twiceBits><<<dim3(n / 128, splits, rows), 128, 0, stream>>>(
        trellis, input, partial, k, n, splits);
    else if constexpr (twiceBits <= 8) ExpandTile<twiceBits><<<uint64_t(k) * n / 2048, 256, 0, stream>>>(trellis, decoded, k, n);
    else ExpandInner<twiceBits><<<(uint64_t(k) * n + 255) / 256, 256, 0, stream>>>(trellis, decoded, k, n);
}
void LaunchProduct(int bits, const unsigned *trellis, const float *input, float *partial,
                   unsigned short *decoded, int k, int n, int rows, int splits, cudaStream_t stream) {
#define EXL3_CASE(B) case B: Product<B>(trellis, input, partial, decoded, k, n, rows, splits, stream); break
    switch (bits) {
        EXL3_CASE(2); EXL3_CASE(3); EXL3_CASE(4); EXL3_CASE(5); EXL3_CASE(6); EXL3_CASE(7);
        EXL3_CASE(8); EXL3_CASE(10); EXL3_CASE(12); EXL3_CASE(14); EXL3_CASE(16);
    }
#undef EXL3_CASE
}
struct Workspace {
    fastllm::Data input{fastllm::FLOAT32}, partial{fastllm::FLOAT32}, decoded{fastllm::FLOAT16}, halfInput{fastllm::FLOAT16};
    explicit Workspace(int device) {
        for (auto *value : {&input, &partial, &decoded, &halfInput}) {
            value->dataDevice = fastllm::DataDevice::CUDA;
            value->dataDeviceIds = {device};
        }
    }
};
}

static bool Exl3LinearStrided(const fastllm::Data &input, const fastllm::Data &weight,
                              const fastllm::Data &bias, fastllm::Data &output,
                              int inputStride, int outputStride) {
    using namespace fastllm;
    if (weight.dataType != EXL3) return false;
    AssertInFastLLM(weight.cudaData && input.cudaData && output.cudaData &&
                    (input.dataType == FLOAT32 || input.dataType == FLOAT16 || input.dataType == BFLOAT16),
                    "EXL3: invalid CUDA linear inputs.");
    Exl3StorageBytes(weight);
    const int k = weight.dims[1], total = weight.dims[0], n = total / weight.blockM;
    const int rows = input.Count(0) / k;
    AssertInFastLLM(input.dims.back() == k && output.dims.back() == total,
                    "EXL3: CUDA linear dimension mismatch.");
    const int device = FastllmCudaGetDevice();
    // Small batches can be captured: keep scratch addresses stable per shape.
    // Eager prefill reuses one bounded workspace per device.
    static thread_local std::map<std::tuple<int, int, int, int>, std::unique_ptr<Workspace>> workspaces;
    const auto key = rows <= 8 ? std::make_tuple(device, k, n, rows) : std::make_tuple(device, 0, 0, 0);
    auto &owned = workspaces[key];
    if (!owned) owned.reset(new Workspace(device));
    Workspace &work = *owned;
    FastllmCudaGraphRecordSharedResource(&work);
    if (rows <= 8) { work.input.Resize({rows, k}); work.input.Allocate(false); }
    else { work.halfInput.Resize({rows, k}); work.halfInput.Allocate(false); }
    const int splits = rows <= 8 ? (k + 255) / 256 : 1;
    // Keep the FP32 intermediate bounded: a single 64K x 32K projection
    // otherwise holds 8 GiB. Reuse the expanded matrix across all row tiles.
    constexpr int tileElements = (128 << 20) / sizeof(float);
    const int tileRows = rows <= 8 ? rows : std::min(rows, std::max(1, tileElements / n));
    work.partial.Resize({tileRows * splits, n}); work.partial.Allocate(false);
    const size_t trellisBytes = uint64_t(n) * k * weight.blockK / 16;
    const size_t partBytes = Exl3PartBytes(n, k, weight.blockK);
    const float *biasData = bias.dims.empty() ? nullptr : static_cast<const float *>(bias.cudaData);
    cudaStream_t stream = cudaStreamPerThread;
    for (int part = 0; part < weight.blockM; ++part) {
        const uint8_t *base = static_cast<const uint8_t *>(weight.cudaData) + part * partBytes;
        const auto *trellis = reinterpret_cast<const unsigned *>(base);
        const auto *inScale = reinterpret_cast<const unsigned short *>(base + trellisBytes);
        const auto *outScale = inScale + k;
        // GEMM consumes FP16 directly. Writing its rounded rotation here
        // avoids a temporary FP32 activation and a second conversion pass.
        // A prefill can exceed the 65535-block grid.y limit. Put rows on grid.x.
        if (rows <= 8) PrepareInput<float><<<rows * (k / 128), 32, 0, stream>>>(input.cudaData, input.dataType, inScale,
            static_cast<float *>(work.input.cudaData), k, inputStride);
        else PrepareInput<half><<<rows * (k / 128), 32, 0, stream>>>(input.cudaData, input.dataType, inScale,
            static_cast<half *>(work.halfInput.cudaData), k, inputStride);
        if (rows > 8) { work.decoded.Resize({n, k}); work.decoded.Allocate(false); }
        LaunchProduct(weight.blockK, trellis, static_cast<const float *>(work.input.cudaData),
            static_cast<float *>(work.partial.cudaData), rows <= 8 ? nullptr : static_cast<unsigned short *>(work.decoded.cudaData),
            k, n, rows, splits, stream);
        for (int first = 0; first < rows; first += tileRows) {
            const int count = std::min(tileRows, rows - first);
            auto *dst = static_cast<uint8_t *>(output.cudaData) + size_t(first) * outputStride * output.unitSize;
            if (rows > 8) {
                const float alpha = 1.0f, beta = 0.0f;
                // Keep FP32 accumulation through the output rotation. A FP16
                // intermediate here would add rounding not present in the format.
                auto handle = getFastllmCublasHandle();
                auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, count, k,
                    &alpha, work.decoded.cudaData, CUDA_R_16F, k,
                    static_cast<const half *>(work.halfInput.cudaData) + size_t(first) * k, CUDA_R_16F, k, &beta,
                    work.partial.cudaData, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                AssertInFastLLM(status == CUBLAS_STATUS_SUCCESS, "EXL3: half GEMM failed.");
            }
            FinishOutput<<<count * (n / 128), 32, 0, stream>>>(static_cast<const float *>(work.partial.cudaData),
                outScale, biasData, dst, output.dataType, n, outputStride, part * n, splits);
        }
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "EXL3: CUDA kernel launch failed.");
    return true;
}

// This remains the portable implementation and the benchmark alternative for
// prefill. Both candidates consume the same format, strides and rounding rules.
bool FastllmCudaExl3ProjectionFallback(const fastllm::Data &input, const fastllm::Data &weight,
                                     const fastllm::Data &bias, fastllm::Data &output, bool grouped) {
    using namespace fastllm;
    if (!grouped) return Exl3LinearStrided(input,weight,bias,output,weight.dims[1],weight.dims[0]);
    const int groups=weight.dims[0], n=weight.dims[1], k=weight.dims[2];
    const int rows=input.Count(0)/(groups*k);
    Data empty;
    // The row stride is known from the grouped layout. Read and write each
    // slice in place, avoiding a gather/scatter pair for every prefill group.
    for (int g = 0; g < groups; ++g) {
        Data w, x, y;
        w.FakeFrom(weight, size_t(g) * Exl3PartBytes(n,k,weight.blockK));
        w.blockK = weight.blockK; w.blockM = 1; w.Resize({n,k});
        x.FakeFrom(input, size_t(g) * k * input.unitSize); x.Resize({rows,k});
        y.FakeFrom(output, size_t(g) * n * output.unitSize); y.Resize({rows,n});
        if (!Exl3LinearStrided(x,w,empty,y,groups*k,groups*n)) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

#ifdef FASTLLM_USE_MAYA_EXL3
namespace {
const fastllm::kernels::Family exl3ProjectionFamily{4,"linear.exl3",__DATE__ " " __TIME__,{
    {"cuda.exl3.tiles",json11::Json::object{{"backend","cuda"},{"description","Compressed EXL3 projections tiled over arbitrary logical rows; shared-input jobs may fuse"},{"format","EXL3 -> FP32/FP16/BF16"},{"graph",true},{"sm","existing Maya/ExLlama and legacy dispatch"}}},
    {"cuda.exl3.expand_gemm",json11::Json::object{{"backend","cuda"},{"description","Bounded weight expansion plus cuBLAS; portable prefill alternative"},{"format","EXL3 -> FP32/FP16/BF16"},{"graph",true}}}
}};
const bool exl3ProjectionRegistered=[] {fastllm::kernels::Register(&exl3ProjectionFamily);return true;}();
struct ProjectionCase {
    const fastllm::Data &input, &weight, &bias;
    fastllm::Data &output;
    bool grouped;
    static bool Run(void *opaque,int impl) {
        auto &c=*static_cast<ProjectionCase *>(opaque);
        if (impl==1) return FastllmCudaExl3ProjectionFallback(c.input,c.weight,c.bias,c.output,c.grouped);
        if (c.grouped) return FastllmCudaExl3MayaGrouped(c.input,c.weight,c.output);
        // The existing ordinary interface does not modify the weight.
        return FastllmCudaExl3MayaLinear(c.input,const_cast<fastllm::Data &>(c.weight),c.bias,c.output);
    }
    static std::string Unsupported(void *,int) {return "";}
    static bool Validate(void *opaque,int impl,double &l2,std::string &reason) {
        auto &c=*static_cast<ProjectionCase *>(opaque);
        using namespace fastllm;
        using fastllm::kernels::CudaCheck;
        const size_t bytes=c.output.GetBytes(), elements=c.output.Count(0);
        std::vector<unsigned char> saved(bytes),reference(bytes),actual(bytes);
        auto copy=[&](std::vector<unsigned char> &v,cudaMemcpyKind kind) {
            void *dst=kind==cudaMemcpyDeviceToHost?static_cast<void *>(v.data()):c.output.cudaData;
            const void *src=kind==cudaMemcpyDeviceToHost?c.output.cudaData:static_cast<const void *>(v.data());
            CudaCheck(cudaMemcpyAsync(dst,src,bytes,kind,cudaStreamPerThread));
            CudaCheck(cudaStreamSynchronize(cudaStreamPerThread));
        };
        copy(saved,cudaMemcpyDeviceToHost);
        bool ok=false;
        try {
            ok=Run(opaque,0); if(ok)copy(reference,cudaMemcpyDeviceToHost);
            if(ok)ok=Run(opaque,impl); if(ok)copy(actual,cudaMemcpyDeviceToHost);
        } catch(...) {copy(saved,cudaMemcpyHostToDevice);throw;}
        copy(saved,cudaMemcpyHostToDevice);
        if(!ok){reason="projection execution rejected";return false;}
        auto value=[&](const std::vector<unsigned char> &v,size_t i) {
            float x;
            if(c.output.dataType==FLOAT32)std::memcpy(&x,v.data()+4*i,4);
            else {uint16_t h;std::memcpy(&h,v.data()+2*i,2);
                if(c.output.dataType==FLOAT16)x=__half2float(__ushort_as_half(h));
                else {uint32_t u=uint32_t(h)<<16;std::memcpy(&x,&u,4);}}
            return double(x);
        };
        double sum=0,error=0;
        for(size_t i=0;i<elements;++i){double x=value(reference,i),y=value(actual,i);
            if(!std::isfinite(x)||!std::isfinite(y)){reason="non-finite output";return false;}
            sum+=x*x;error+=(x-y)*(x-y);
        }
        l2=sum>0?std::sqrt(error/sum):std::sqrt(error);return true;
    }
};
}

int FastllmCudaExl3SelectProjection(const fastllm::Data &input,const fastllm::Data &weight,
                                  const fastllm::Data &bias,fastllm::Data &output,bool grouped,bool preferExpansion) {
    using namespace fastllm::kernels;
    // Reference trials always run the compressed candidate. Normal untuned
    // calls use the same deterministic default as budget/freeze/capture misses.
    if(bypassDepth)return 0;
    if(!Enabled())return preferExpansion?1:0;
    const int k=weight.dims.back(), groups=grouped?weight.dims[0]:1;
    const int rows=input.Count(0)/(groups*k);
    ProjectionCase context{input,weight,bias,output,grouped};
    Signature signature{{4,FastllmCudaGetDevice(),FastllmCudaRuntimeArch(),rows,k,
        grouped?weight.dims[1]:weight.dims[0],weight.blockM,weight.blockK,
        input.dataType,output.dataType,!bias.dims.empty(),grouped?groups:0}};
    CudaCase timing{&context,ProjectionCase::Run,ProjectionCase::Unsupported,nullptr,0,false};
    // FP16 and BF16 are distinct output formats. Keep validation in this adapter
    // rather than interpreting both as BF16 in the common timing helper.
    Call call{&exl3ProjectionFamily,signature,&timing,FastllmCudaGraphIsCapturingFast(),
        CudaUnsupported,CudaMeasure,
        [](void *p,int impl,double &l2,std::string &reason) {
            return ProjectionCase::Validate(static_cast<CudaCase *>(p)->context,impl,l2,reason);
        },CudaHardware,preferExpansion?1:0};
    const int selected=Select(call);
    return selected<0?(preferExpansion?1:0):selected;
}
#endif

bool FastllmCudaExl3LinearShared(const fastllm::Data &input, fastllm::Data *const *weights,
                               fastllm::Data *const *outputs, int count) {
#ifdef FASTLLM_USE_MAYA_EXL3
    return FastllmCudaExl3MayaLinearShared(input, weights, outputs, count);
#else
    return false;
#endif
}

bool FastllmCudaExl3Linear(const fastllm::Data &input, fastllm::Data &weight,
                          const fastllm::Data &bias, fastllm::Data &output) {
#ifdef FASTLLM_USE_MAYA_EXL3
    if (FastllmCudaExl3MayaLinear(input, weight, bias, output)) return true;
#endif
    if (weight.dataType != fastllm::EXL3 || weight.dims.size() != 2) return false;
    return Exl3LinearStrided(input, weight, bias, output, weight.dims[1], weight.dims[0]);
}

namespace {
struct Exl3Projection {
    const unsigned *trellis;
    const unsigned short *inputScale, *outputScale;
    int bits;
};
struct ExpertDirectory {
    std::vector<Exl3Projection> host;
    std::vector<const fastllm::Data *> sources;
    std::set<std::tuple<std::thread::id, int, int>> warmedShapes;
    fastllm::Data device{fastllm::INT8};
};
using DirectoryKey = std::pair<const fastllm::Data *, int>;
std::mutex &DirectoryMutex() { static auto *mutex = new std::mutex; return *mutex; }
std::map<DirectoryKey, std::shared_ptr<ExpertDirectory>> &Directories() {
    static auto *map = new std::map<DirectoryKey, std::shared_ptr<ExpertDirectory>>;
    return *map;
}
__device__ float RoundBfloat(float value) {
    unsigned word = __float_as_uint(value);
    word += 0x7fff + ((word >> 16) & 1);
    return __uint_as_float(word & 0xffff0000u);
}
__global__ void MoePrepare(const void *input, int type, const int *routes, const Exl3Projection *weights,
                            float *rotated, int k, int topk) {
    __shared__ float shared[128];
    const int c = blockIdx.x * 128 + threadIdx.x, task = blockIdx.y, row = blockIdx.z;
    const int part = task & 1, route = task / 2;
    if (routes[row*topk+route] < 0) return;
    const Exl3Projection projection = weights[routes[row * topk + route] * 3 + part];
    float value = ReadActivation(input, type, size_t(row) * k + c) *
                  __half2float(__ushort_as_half(projection.inputScale[c]));
    rotated[((size_t(row) * topk + route) * 2 + part) * k + c] =
        __half2float(__float2half_rn(Rotate(value, shared)));
}
template<int bits>
__device__ float Segment(const Exl3Projection &weight, const float *input, int k, int n, int c, int split) {
    float sum = 0;
    for (int r = split * 256; r < min(k, split * 256 + 256); ++r)
        sum = fmaf(input[r], DecodeWeight<bits>(weight.trellis, k, n, r, c), sum);
    return sum;
}
__global__ void MoeProduct(const float *input, const int *routes, const Exl3Projection *weights,
                            float *partial, int k, int n, int topk, int splits, bool down) {
    const int c = blockIdx.x * 128 + threadIdx.x, split = blockIdx.y;
    const int projections = down ? 1 : 2, task = blockIdx.z, routeRow = task / projections;
    const int part = down ? 2 : task % 2;
    if (routes[routeRow] < 0) return;
    const Exl3Projection weight = weights[routes[routeRow] * 3 + part];
    const float *x = input + size_t(task) * k;
    float sum = 0;
#define EXL3_SEGMENT(B) case B: sum = Segment<B>(weight, x, k, n, c, split); break
    switch (weight.bits) {
        EXL3_SEGMENT(2); EXL3_SEGMENT(3); EXL3_SEGMENT(4); EXL3_SEGMENT(5); EXL3_SEGMENT(6); EXL3_SEGMENT(7);
        EXL3_SEGMENT(8); EXL3_SEGMENT(10); EXL3_SEGMENT(12); EXL3_SEGMENT(14); EXL3_SEGMENT(16);
    }
#undef EXL3_SEGMENT
    partial[(size_t(task) * splits + split) * n + c] = sum;
}
__global__ void MoeGateAndPrepareDown(const float *partial, const int *routes, const Exl3Projection *weights,
                                      float *downInput, int mid, int splits, float limit) {
    __shared__ float shared[128];
    const int c = blockIdx.x * 128 + threadIdx.x, task = blockIdx.y;
    if (routes[task] < 0) return;
    const Exl3Projection *expert = weights + routes[task] * 3;
    float gate = 0, up = 0;
    for (int split = 0; split < splits; ++split) {
        gate += partial[((size_t(task) * 2) * splits + split) * mid + c];
        up += partial[((size_t(task) * 2 + 1) * splits + split) * mid + c];
    }
    gate = RoundBfloat(Rotate(gate, shared) * __half2float(__ushort_as_half(expert[0].outputScale[c])));
    up = RoundBfloat(Rotate(up, shared) * __half2float(__ushort_as_half(expert[1].outputScale[c])));
    if (limit > 0) { gate = fminf(gate, limit); up = fmaxf(-limit, fminf(up, limit)); }
    float activated = RoundBfloat((gate / (1.0f + expf(-gate))) * up);
    activated *= __half2float(__ushort_as_half(expert[2].inputScale[c]));
    downInput[size_t(task) * mid + c] = __half2float(__float2half_rn(Rotate(activated, shared)));
}
__global__ void MoeFinish(const float *partial, const int *routes, const float *scores,
                          const Exl3Projection *weights, float *output, int k, int topk, int splits, float *perExpert = nullptr, bool preserveMissing = false) {
    __shared__ float shared[128];
    const int c = blockIdx.x * 128 + threadIdx.x, row = blockIdx.y;
    float total = 0;
    for (int route = 0; route < topk; ++route) {
        const int task = row * topk + route;
        if (routes[task] < 0) { if (perExpert && !preserveMissing) perExpert[size_t(task)*k+c]=0; continue; }
        float value = 0;
        for (int split = 0; split < splits; ++split)
            value += partial[(size_t(task) * splits + split) * k + c];
        value = Rotate(value, shared) * __half2float(__ushort_as_half(weights[routes[task] * 3 + 2].outputScale[c]));
        // Match the existing BF16 expert boundary and FP32 routed reduction.
        value = RoundBfloat(value) * scores[task];
        if (perExpert) perExpert[size_t(task)*k+c] = value;
        total += value;
    }
    if (output) output[size_t(row) * k + c] = total;
}
struct MoeWorkspace {
    fastllm::Data input{fastllm::FLOAT32}, gate{fastllm::FLOAT32}, down{fastllm::FLOAT32}, result{fastllm::FLOAT32};
    explicit MoeWorkspace(int device) {
        for (auto *value : {&input, &gate, &down, &result}) {
            value->dataDevice = fastllm::DataDevice::CUDA; value->dataDeviceIds = {device};
        }
    }
};
}
void FastllmCudaReleaseExl3(const fastllm::Data *owner) {
#ifdef FASTLLM_USE_MAYA_EXL3
    FastllmCudaReleaseExl3Maya(owner);
#endif
    std::lock_guard<std::mutex> lock(DirectoryMutex());
    auto &directories = Directories();
    for (auto it = directories.begin(); it != directories.end(); ) {
        const auto &sources = it->second->sources;
        if (std::find(sources.begin(), sources.end(), owner) != sources.end()) it = directories.erase(it);
        else ++it;
    }
}
bool FastllmCudaExl3MoeGraphReady(const fastllm::Data *owner, int rows, int topk) {
#ifdef FASTLLM_USE_MAYA_EXL3
    if (FastllmCudaExl3MayaMoeGraphReady(owner, rows, topk)) return true;
#endif
    std::lock_guard<std::mutex> lock(DirectoryMutex());
    auto it = Directories().find({owner, FastllmCudaGetDevice()});
    return it != Directories().end() &&
        it->second->warmedShapes.count({std::this_thread::get_id(), rows, topk}) != 0;
}
bool FastllmCudaExl3Moe(const fastllm::Data &input, fastllm::Data &output,
                        const fastllm::Data &index, const fastllm::Data &score,
                        fastllm::Data **weights, int count, float limit) {
#ifdef FASTLLM_USE_MAYA_EXL3
    if (FastllmCudaExl3MayaMoe(input, output, index, score, weights, count, limit)) return true;
#endif
    using namespace fastllm;
    if (input.dataType != BFLOAT16 || input.dims.size() != 2 || input.dims[0] < 1 || count < 4 || count%2 ||
        weights[0] || !weights[2] || weights[2]->dataType != EXL3 || weights[2]->dims.size()!=2 ||
        input.dataDevice != DataDevice::CUDA || !input.cudaData ||
        index.dataDevice != DataDevice::CUDA || score.dataDevice != DataDevice::CUDA ||
        index.dataType != INT32 || score.dataType != FLOAT32 ||
        index.dims.size()!=2 || index.dims[0]!=input.dims[0] || score.dims!=index.dims ||
        !index.cudaData || !score.cudaData ||
        index.dataDeviceIds!=input.dataDeviceIds || score.dataDeviceIds!=input.dataDeviceIds) return false;
    const int k = input.dims[1], mid = weights[2]->dims[0] / 2, rows = input.dims[0], topk = index.dims.back();
    const int experts = count / 2 - 1, device = FastllmCudaGetDevice();
    // CUDA grid.y/grid.z capacity, and signed tensor-dimension arithmetic.
    if (k<128 || mid<128 || k%128 || mid%128 || topk<1 ||
        int64_t(topk)*2>65535 || (int64_t(k)+255)/256>65535 ||
        (int64_t(mid)+255)/256>65535) return false;
    // Preserve the original scratch bound per compute tile, independently of
    // logical verification/prefill size. All batches enter this tiled path.
    const int tileCapacity=std::min(8,65535/(topk*2));
    const int maxTasks=std::min(rows,tileCapacity)*topk;
    const int gateSplits=(k+255)/256, downSplits=(mid+255)/256;
    if (int64_t(maxTasks)*2*gateSplits>INT_MAX || int64_t(maxTasks)*downSplits>INT_MAX) return false;
    std::vector<Exl3Projection> descriptors(experts * 3);
    for (int expert = 0; expert < experts; ++expert) {
        Data *gate = weights[2 + expert * 2], *down = weights[3 + expert * 2];
        if (!gate || !down || gate->dataType != EXL3 || down->dataType != EXL3 ||
            !gate->cudaData || !down->cudaData || gate->dims.size() != 2 || down->dims.size() != 2 ||
            !Exl3BitRateSupported(gate->blockK) || !Exl3BitRateSupported(down->blockK) ||
            gate->dims[0] != 2 * mid || gate->dims[1] != k || down->dims[0] != k || down->dims[1] != mid || gate->blockM != 2 || down->blockM != 1) return false;
        for (int part = 0; part < 3; ++part) {
            Data &weight = part == 2 ? *down : *gate;
            const int inputs = part == 2 ? mid : k, outputs = part == 2 ? k : mid;
            const auto *base = static_cast<const uint8_t *>(weight.cudaData) +
                (part == 1 ? uint64_t(mid) * k * weight.blockK / 16 + 2 * uint64_t(mid + k) : 0);
            auto &desc = descriptors[expert * 3 + part];
            desc.trellis = reinterpret_cast<const unsigned *>(base);
            desc.inputScale = reinterpret_cast<const unsigned short *>(base + uint64_t(inputs) * outputs * weight.blockK / 16);
            desc.outputScale = desc.inputScale + inputs; desc.bits = weight.blockK;
        }
    }
    std::shared_ptr<ExpertDirectory> directory;
    {
        std::lock_guard<std::mutex> lock(DirectoryMutex());
        auto &entry = Directories()[{weights[2], device}];
        if (!entry) entry.reset(new ExpertDirectory);
        directory = entry;
        bool changed = entry->host.size() != descriptors.size();
        for (size_t i = 0; !changed && i < descriptors.size(); ++i) {
            const auto &a = entry->host[i], &b = descriptors[i];
            changed = a.trellis != b.trellis || a.inputScale != b.inputScale || a.outputScale != b.outputScale || a.bits != b.bits;
        }
        if (changed) {
            if (FastllmCudaGraphIsCapturing()) return false;
            entry->warmedShapes.clear();
            entry->sources.assign(weights+2, weights+count);
            entry->host = std::move(descriptors);
            entry->device.dataDevice = DataDevice::CUDA; entry->device.dataDeviceIds = {device};
            entry->device.Resize({int(entry->host.size() * sizeof(Exl3Projection))}); entry->device.Allocate(false);
            FastllmCudaCopyFromHostToDevice(entry->device.cudaData, entry->host.data(), entry->device.GetBytes());
        }
        if (FastllmCudaGraphIsCapturing() &&
            !entry->warmedShapes.count({std::this_thread::get_id(), rows, topk})) return false;
    }
    using Key = std::tuple<int,int,int,int,int>;
    static thread_local std::map<Key, std::unique_ptr<MoeWorkspace>> workspaces;
    if (output.dataType != FLOAT32) { output.FreeSpace(); output.dataType = FLOAT32; }
    output.Resize({rows,k}); output.ToDevice(DataDevice::CUDA, {device}, false); output.Allocate(false);
    const auto *table = static_cast<const Exl3Projection *>(directory->device.cudaData);
    const auto stream = cudaStreamPerThread;
    for (int first=0; first<rows; first+=tileCapacity) {
        const int tileRows=std::min(tileCapacity,rows-first), tasks=tileRows*topk;
        auto &owned = workspaces[{device,k,mid,tileRows,topk}];
        if (!owned) owned.reset(new MoeWorkspace(device));
        auto &work = *owned;
        work.input.Resize({tasks * 2, k}); work.input.Allocate(false);
        work.gate.Resize({tasks * 2 * gateSplits, mid}); work.gate.Allocate(false);
        work.down.Resize({tasks, mid}); work.down.Allocate(false);
        work.result.Resize({tasks * downSplits, k}); work.result.Allocate(false);
        const auto *routes = static_cast<const int *>(index.cudaData)+size_t(first)*topk;
        const auto *x = static_cast<const uint16_t *>(input.cudaData)+size_t(first)*k;
        MoePrepare<<<dim3(k / 128, topk * 2, tileRows),128,0,stream>>>(x, input.dataType, routes, table,
            static_cast<float *>(work.input.cudaData),k,topk);
        MoeProduct<<<dim3(mid / 128, gateSplits, tasks * 2),128,0,stream>>>(static_cast<float *>(work.input.cudaData),
            routes,table,static_cast<float *>(work.gate.cudaData),k,mid,topk,gateSplits,false);
        MoeGateAndPrepareDown<<<dim3(mid / 128,tasks),128,0,stream>>>(static_cast<float *>(work.gate.cudaData),routes,table,
            static_cast<float *>(work.down.cudaData),mid,gateSplits,limit);
        MoeProduct<<<dim3(k / 128,downSplits,tasks),128,0,stream>>>(static_cast<float *>(work.down.cudaData),routes,table,
            static_cast<float *>(work.result.cudaData),mid,k,topk,downSplits,true);
        MoeFinish<<<dim3(k / 128,tileRows),128,0,stream>>>(static_cast<float *>(work.result.cudaData),routes,
            static_cast<const float *>(score.cudaData)+size_t(first)*topk,table,
            static_cast<float *>(output.cudaData)+size_t(first)*k,k,topk,downSplits);
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "EXL3: indexed MoE launch failed.");
    if (!FastllmCudaGraphIsCapturing()) {
        std::lock_guard<std::mutex> lock(DirectoryMutex());
        directory->warmedShapes.emplace(std::this_thread::get_id(), rows, topk);
    }
    return true;
}

namespace {
__global__ void CacheDescriptors(const uint8_t *records, const int32_t *slots,
    const uint64_t *offsets, size_t stride, size_t downOffset, int k, int mid,
    int gateBits, int downBits, int count, Exl3Projection *table, int *routes, const int *routeMap, int routeCount) {
    const int selected = blockIdx.x * blockDim.x + threadIdx.x;
    if (selected >= (routeMap ? routeCount : count)) return;
    const int at = routeMap ? routeMap[selected] : selected;
    if (at < 0 || at >= count) return;
    const int slot = slots[selected]; routes[at] = slot < 0 ? -1 : at;
    if (slot<0) return;
    const auto *record=records+(offsets?offsets[slot]:size_t(slot)*stride);
    for(int part=0;part<3;++part) {
        const int inputs=part==2?mid:k, outputs=part==2?k:mid, bits=part==2?downBits:gateBits;
        const size_t partBytes=size_t(mid)*k*gateBits/16+2*size_t(mid+k);
        const auto *base=record+(part==2?downOffset:part*partBytes);
        table[at*3+part]={reinterpret_cast<const unsigned *>(base),
            reinterpret_cast<const unsigned short *>(base+size_t(inputs)*outputs*bits/16),
            reinterpret_cast<const unsigned short *>(base+size_t(inputs)*outputs*bits/16)+inputs,bits};
    }
}
struct CacheWorkspace: MoeWorkspace {
    fastllm::Data table{fastllm::INT8}, routes{fastllm::INT32};
    explicit CacheWorkspace(int device):MoeWorkspace(device) {
        for (auto *d:{&table,&routes}) {d->dataDevice=fastllm::CUDA;d->dataDeviceIds={device};}
    }
};
}
bool FastllmCudaExl3Cache(const fastllm::Data &input, const uint8_t *records,
    const int32_t *slots, const uint64_t *offsets, size_t stride, size_t downOffset,
    int mid, int gateBits, int downBits, const float *scores, int topk,
    float limit, float *perExpert, int workspace, const int32_t *routeMap, int routeCount, bool preserveMissing) {
    if (input.dims.size()!=2 || input.dims[1]<128 || input.dims[1]%128 || mid<128 || mid%128 ||
        input.dataDevice!=fastllm::CUDA || !input.cudaData || !records || !slots || !scores || !perExpert || workspace<0 || workspace>1) return false;
#ifdef FASTLLM_USE_MAYA_EXL3
    if(FastllmCudaExl3MayaCache(input,records,slots,offsets,stride,downOffset,mid,
        gateBits,downBits,scores,topk,limit,perExpert,workspace,routeMap,routeCount,preserveMissing)) return true;
#endif
    using namespace fastllm;
    if(input.dataType!=BFLOAT16 || input.dims.size()!=2 || input.dims[0]<1 ||
        topk<1 || topk>8 || !Exl3BitRateSupported(gateBits) || !Exl3BitRateSupported(downBits)) return false;
    const int k=input.dims[1],rows=input.dims[0],tasks=rows*topk,device=FastllmCudaGetDevice();
    using Key=std::tuple<int,int,int,int,int,int>;
    static thread_local std::map<Key,std::unique_ptr<CacheWorkspace>> workspaces;
    auto &owned=workspaces[{device,k,mid,rows,topk,workspace}];if(!owned)owned.reset(new CacheWorkspace(device));auto &work=*owned;
    const int gateSplits=(k+255)/256,downSplits=(mid+255)/256;
    work.input.Resize({tasks*2,k});work.gate.Resize({tasks*2*gateSplits,mid});
    work.down.Resize({tasks,mid});work.result.Resize({tasks*downSplits,k});
    work.table.Resize({int(tasks*3*sizeof(Exl3Projection))});work.routes.Resize({tasks});
    for(auto *d:{&work.input,&work.gate,&work.down,&work.result,&work.table,&work.routes})d->Allocate(false);
    auto *table=static_cast<Exl3Projection *>(work.table.cudaData);auto *routes=static_cast<int *>(work.routes.cudaData);
    const auto stream=cudaStreamPerThread;
    const int selected = routeMap ? routeCount : tasks;
    if (selected < 1 || selected > tasks) return false;
    cudaMemsetAsync(routes, 0xff, size_t(tasks) * sizeof(int), stream);
    CacheDescriptors<<<(selected+255)/256,256,0,stream>>>(records,slots,offsets,stride,downOffset,k,mid,
        gateBits,downBits,tasks,table,routes,routeMap,routeCount);
    // Only the physical grid.z dimension is bounded. Routing and storage cover
    // the complete logical batch, including sparse and reordered route maps.
    const int gridRows = 65535 / (2 * topk);
    for (int first = 0; first < rows; first += gridRows) {
        const int batch = std::min(gridRows, rows - first), route = first * topk, count = batch * topk;
        const int *batchRoutes = routes + route;
        float *x = static_cast<float *>(work.input.cudaData) + size_t(route) * 2 * k;
        float *g = static_cast<float *>(work.gate.cudaData) + size_t(route) * 2 * gateSplits * mid;
        float *d = static_cast<float *>(work.down.cudaData) + size_t(route) * mid;
        float *y = static_cast<float *>(work.result.cudaData) + size_t(route) * downSplits * k;
        MoePrepare<<<dim3(k/128,topk*2,batch),128,0,stream>>>(
            static_cast<const uint16_t *>(input.cudaData) + size_t(first) * k,
            input.dataType,batchRoutes,table,x,k,topk);
        MoeProduct<<<dim3(mid/128,gateSplits,count*2),128,0,stream>>>(x,batchRoutes,table,g,k,mid,topk,gateSplits,false);
        MoeGateAndPrepareDown<<<dim3(mid/128,count),128,0,stream>>>(g,batchRoutes,table,d,mid,gateSplits,limit);
        MoeProduct<<<dim3(k/128,downSplits,count),128,0,stream>>>(d,batchRoutes,table,y,mid,k,topk,downSplits,true);
        MoeFinish<<<dim3(k/128,batch),128,0,stream>>>(y,batchRoutes,scores+route,table,
            nullptr,k,topk,downSplits,perExpert+size_t(route)*k,preserveMissing);
    }
    return cudaGetLastError()==cudaSuccess;
}

bool FastllmCudaExl3Grouped(const fastllm::Data &input, const fastllm::Data &weight, fastllm::Data &output) {
    using namespace fastllm;
    if (weight.dataType != EXL3 || weight.dims.size() != 3) return false;
    Exl3StorageBytes(weight);
    const int groups = weight.dims[0], n = weight.dims[1], k = weight.dims[2];
    const int rows = input.Count(0) / (groups * k);
    AssertInFastLLM(rows > 0 && input.Count(0) == uint64_t(rows) * groups * k &&
        output.Count(0) == uint64_t(rows) * groups * n &&
        (input.dataType == FLOAT32 || input.dataType == FLOAT16 || input.dataType == BFLOAT16) &&
        (output.dataType == FLOAT32 || output.dataType == FLOAT16 || output.dataType == BFLOAT16),
        "EXL3: invalid grouped CUDA projection");
#ifdef FASTLLM_USE_MAYA_EXL3
    if (FastllmCudaExl3MayaGrouped(input, weight, output)) return true;
#endif
    return FastllmCudaExl3ProjectionFallback(input,weight,Data(),output,true);
}

void FastllmCudaRestoreExl3Weight(const fastllm::Data &weight, void *destination, void *stream) {
    const int nodes = weight.numasData.size();
    bool mapped = weight.isPinned && nodes > 0 && nodes <= 32;
    fastllm_exl3_shards::Matrix view{};
    view.rows = weight.dims[0]; view.columns = weight.dims[1];
    view.bits = weight.blockK; view.parts = weight.blockM; view.shards = nodes;
    if (mapped) for (int node = 0; node < nodes; ++node) {
        if (cudaHostGetDevicePointer(&view.pointers[node], weight.numasData[node], 0) != cudaSuccess) {
            cudaGetLastError(); mapped = false; break;
        }
    }
    if (mapped) {
        fastllm_exl3_shards::MatrixRestore<<<64, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            view, static_cast<uint8_t *>(destination));
        fastllm::AssertInFastLLM(cudaGetLastError() == cudaSuccess, "EXL3 row-shard GPU restore failed");
    } else {
        // Rare unpinned fallback owns only this matrix until its copy completes.
        std::vector<uint8_t> canonical(weight.GetBytes());
        fastllm::Exl3CopyCanonical(weight, canonical.data());
        FastllmCudaCopyFromHostToDeviceAsync(destination, canonical.data(), canonical.size(), stream);
        FastllmCudaStreamSynchronize(stream);
    }
}

namespace {
// A warp owns a complete 128-value Hadamard group. Keep all the original
// rounding boundaries, including BF16 on both sides of SwiGLU.
__global__ void PrefillGateInputs(const uint16_t *input, const int *rows,
        const half *gate, const half *up, half *rotated, int count, int k) {
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = group / (k / 128), start = group % (k / 128) * 128 + threadIdx.x % 32;
    if (row >= count) return;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = start + 32 * j;
        const float x = __uint_as_float(unsigned(input[size_t(rows[row]) * k + c]) << 16);
        g[j] = x * __half2float(gate[c]);
        u[j] = x * __half2float(up[c]);
    }
    RotateWarp(g); RotateWarp(u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = start + 32 * j;
        rotated[size_t(row) * k + c] = __float2half_rn(g[j]);
        rotated[size_t(row + count) * k + c] = __float2half_rn(u[j]);
    }
}
__global__ void PrefillSwiglu(const float *partial, const half *gate, const half *up,
        const half *down, half *rotated, int count, int mid, float limit) {
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = group / (mid / 128), start = group % (mid / 128) * 128 + threadIdx.x % 32;
    if (row >= count) return;
    float g[4], u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = start + 32 * j;
        g[j] = partial[size_t(row) * mid + c];
        u[j] = partial[size_t(row + count) * mid + c];
    }
    RotateWarp(g); RotateWarp(u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = start + 32 * j;
        float a = RoundBfloat(g[j] * __half2float(gate[c]));
        float b = RoundBfloat(u[j] * __half2float(up[c]));
        if (limit > 0) { a = fminf(a, limit); b = fmaxf(-limit, fminf(b, limit)); }
        g[j] = RoundBfloat(a / (1.0f + expf(-a)) * b) * __half2float(down[c]);
    }
    RotateWarp(g);
#pragma unroll
    for (int j = 0; j < 4; ++j) rotated[size_t(row) * mid + start + 32 * j] = __float2half_rn(g[j]);
}
__global__ void PrefillScatter(const float *partial, const half *down, const int *rows,
        const float *scores, float *output, int count, int k) {
    const int group = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = group / (k / 128), start = group % (k / 128) * 128 + threadIdx.x % 32;
    if (row >= count) return;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = partial[size_t(row) * k + start + 32 * j];
    RotateWarp(x);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = start + 32 * j;
        output[size_t(rows[row]) * k + c] += scores[row] * RoundBfloat(x[j] * __half2float(down[c]));
    }
}
}

// Two projections share the gathers and intermediate storage, but not
// their input scales. A single scratch slab is reused across all experts.
bool FastllmCudaExl3PrefillExpert(const fastllm::Data &input, const fastllm::Data &gu,
        const fastllm::Data &down, const int *rows, const float *scores, int count, int maxRows, float limit,
        fastllm::Data &scratch, fastllm::Data &output) {
    using namespace fastllm;
    const int k = input.dims[1], mid = gu.dims[0] / 2;
    if (count <= 64 || gu.blockM != 2 || down.blockM != 1 ||
        gu.dims[1] != k || down.dims[0] != k || down.dims[1] != mid ||
        k % 128 || mid % 128 || !gu.cudaData || !down.cudaData) return false;
    const size_t elements = size_t(k) * mid;
    const size_t width = std::max(2 * k, mid);
    // Bound the reusable activation slab even for a single extremely hot
    // expert. The same two weight buffers are reused for the down pass.
    constexpr size_t maxBytes = 256u << 20;
    const size_t workPerRow = width * 2 + std::max(k, 2 * mid) * 4;
    if (elements >= maxBytes / 4) return false;
    const int capacity = int((maxBytes - 4 * elements) / workPerRow) / 128 * 128;
    if (!capacity) return false;
    // Allocate once for the whole layer. Repeated growth for successively
    // hotter experts fragments a sealed pool. Bound the activation tile so
    // skewed prompts cannot require a second, much larger serving allocation.
    const int tile = std::min({maxRows, capacity, 2048});
    const size_t bytes = 4 * elements + tile * workPerRow;
    scratch.Resize({int(bytes)}); scratch.Allocate(false);
    auto *matrix = static_cast<half *>(scratch.cudaData);
    auto *x = matrix + 2 * elements;
    auto *y = reinterpret_cast<float *>(x + tile * width);
    const auto *gate = static_cast<const uint8_t *>(gu.cudaData);
    const auto *up = gate + Exl3PartBytes(mid, k, gu.blockK);
    const auto *gs = reinterpret_cast<const half *>(gate + elements * gu.blockK / 16);
    const auto *us = reinterpret_cast<const half *>(up + elements * gu.blockK / 16);
    const auto *ds = reinterpret_cast<const half *>(static_cast<const uint8_t *>(down.cudaData) + elements * down.blockK / 16);
    auto stream = cudaStreamPerThread;
    auto handle = getFastllmCublasHandle();
    auto expand = [&](const void *src, int bits, int columns, int n, half *dst) {
        LaunchProduct(bits, static_cast<const unsigned *>(src), nullptr, nullptr,
                      reinterpret_cast<unsigned short *>(dst), columns, n, count, 1, stream);
    };
    const float alpha = 1, beta = 0;
    const int total = count;
    for (int first = 0; first < total; first += tile) {
        count = std::min(tile, total - first);
        PrefillGateInputs<<<(count * (k / 128) + 3) / 4, 128, 0, stream>>>(
            static_cast<const uint16_t *>(input.cudaData), rows + first, gs, us, x, count, k);
        expand(gate, gu.blockK, k, mid, matrix);
        expand(up, gu.blockK, k, mid, matrix + elements);
        for (int part = 0; part < 2; ++part) {
            AssertInFastLLM(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, mid, count, k,
                &alpha, matrix + part * elements, CUDA_R_16F, k, x + part * count * k, CUDA_R_16F, k,
                &beta, y + part * count * mid, CUDA_R_32F, mid, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                == CUBLAS_STATUS_SUCCESS, "EXL3: gate/up GEMM failed");
        }
        PrefillSwiglu<<<(count * (mid / 128) + 3) / 4, 128, 0, stream>>>(
            y, gs + k, us + k, ds, x, count, mid, limit);
        expand(down.cudaData, down.blockK, mid, k, matrix);
        AssertInFastLLM(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, count, mid,
            &alpha, matrix, CUDA_R_16F, mid, x, CUDA_R_16F, mid,
            &beta, y, CUDA_R_32F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
            == CUBLAS_STATUS_SUCCESS, "EXL3: down GEMM failed");
        PrefillScatter<<<(count * (k / 128) + 3) / 4, 128, 0, stream>>>(
            y, ds + mid, rows + first, scores + first, static_cast<float *>(output.cudaData), count, k);
    }
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "EXL3: fused prefill kernel failed");
    return true;
}
