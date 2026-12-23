#include "fastllm-exl3-direct.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// Keep the trellis in its original layout. Rotate once per route (rather
// than once per output block); each warp then streams 16 output columns
// directly into tensor-core fragments. No expanded weight buffer.
namespace {
using strata::kernels::exl3::WinArgs;
struct Window {
    const unsigned long long *record, *plan;
    const int *starts, *entries, *count;
    const unsigned short *input;
    const float *scores;
    float *gate, *up, *output;
    half *scratch;
    int hidden, mid, topk;
    float limit;
    strata::kernels::exl3::ExpertLayout layout;
};

__device__ __forceinline__ void Transform(float (&x)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int stride = 1; stride < 4; stride *= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) if (!(i & stride)) {
            const float a = x[i], b = x[i + stride];
            x[i] = a + b;
            x[i + stride] = a - b;
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = __shfl_xor_sync(0xffffffffu, x[i], step);
            x[i] = lane & step ? y - x[i] : y + x[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= 0.08838834764831845f;
}
__device__ __forceinline__ float Round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void RotateInput(float (&x)[4], const half *scale, half *out) {
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= __half2float(scale[i]);
    Transform(x);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __float2half_rn(x[i]);
}
template<bool Down>
__global__ void Prepare(Window w) {
    const int role = Down ? 2 : blockIdx.z;
    const int width = Down ? w.mid : w.hidden;
    const int idx = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (!w.plan[idx]) return;
    const auto *base = reinterpret_cast<const unsigned char *>(w.plan[idx]);
    const int first = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    const int loc = idx * width + first;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (Down) {
            float g = Round(w.gate[loc + i]), u = Round(w.up[loc + i]);
            if (w.limit > 0) {
                g = fminf(g, w.limit);
                u = fminf(fmaxf(u, -w.limit), w.limit);
            }
            x[i] = Round(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u));
        } else {
            x[i] = __uint_as_float(unsigned(w.input[blockIdx.y * width + first + i]) << 16);
        }
    }
    RotateInput(x, reinterpret_cast<const half *>(base + w.layout.suh[role]) + first,
                w.scratch + (Down ? loc : (2 * idx + role) * width + first));
}

// Two adjacent codebook states share a 16-bit window, shifted by Bits.
// Keep both the byte sum and the FP16 affine rounding in registers.
template<int Bits>
__device__ __forceinline__ unsigned DecodePair(unsigned pair) {
    const unsigned u = __dp4a(((pair >> Bits) & 65535u) * 0x83dcd12du, 0x01010101u, 0x6400u);
    const unsigned v = __dp4a((pair & 65535u) * 0x83dcd12du, 0x01010101u, 0x6400u);
    const half2 h = __halves2half2(__ushort_as_half(u), __ushort_as_half(v));
    const half2 y = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    return __half_as_ushort(y.x) | unsigned(__half_as_ushort(y.y)) << 16;
}

// EXL3 mul1: adjacent 16-bit states share a rotating window over 16x16
// tiles. A complete warp covers all ring positions, including wraparound.
template<int Bits>
__device__ __forceinline__ void Fragment(unsigned word, unsigned (&a)[4]) {
    constexpr int words = Bits * 8;
    // The last state ends at a byte boundary. At most two adjacent
    // words contain the entire run (including the previous state).
    const int end = ((threadIdx.x & 31) + 1) * (Bits * 8);
    const int i = (end - 1) >> 5, shift = (-end) & 31;
    const unsigned p = __shfl_sync(0xffffffffu, word, i ? i - 1 : words - 1);
    const unsigned q = Bits == 4 ? word : __shfl_sync(0xffffffffu, word, i);
    const unsigned low = __funnelshift_r(q, p, shift);
    const unsigned high = p >> shift;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        constexpr int needed = 16 + Bits;
        const int offset = (3 - j) * Bits * 2;
        const unsigned pair = offset + needed > 32 ? __funnelshift_r(low, high, offset) : low >> offset;
        a[j] = DecodePair<Bits>(pair);
    }
}

// SM75 has the same FP16 fragments as the newer K16 operation,
// but consumes eight K elements at a time. Keep the accumulator in FP32.
__device__ __forceinline__ void Project16(float (&c)[4], const unsigned (&a)[4],
                                          unsigned x, unsigned y) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(x), "r"(y));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%7,%8},{%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[2]), "r"(x), "r"(a[1]), "r"(a[3]), "r"(y));
#endif
}

template<int Bits, bool Down>
__global__ void __launch_bounds__(256, 2) Product(Window w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    if (blockIdx.y >= *w.count) return;
    __shared__ float sums[8][128];
    const int end = w.starts[blockIdx.y + 1];
    // A duplicate route can make a single group larger than the token batch.
    for (int begin = w.starts[blockIdx.y]; begin < end; begin += 8) {
        const int rows = min(8, end - begin);
        const int role = Down ? 2 : blockIdx.z;
        const int k = Down ? w.mid : w.hidden, n = Down ? w.hidden : w.mid;
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, row = lane / 4;
        const int idx = w.entries[begin + (row < rows ? row : 0)];
        const half *src = w.scratch + (Down ? idx : (2 * idx + role)) * k + 2 * (lane % 4);
        const auto *base = reinterpret_cast<const unsigned char *>(w.record[blockIdx.y]);
        const auto *tr = reinterpret_cast<const unsigned *>(base + w.layout.trellis[role]);
        const int col = blockIdx.x * 8 + warp;
        constexpr int words = Bits * 8;
        float c[4] = {};
        for (int b = 0; b < k / 16; b += 8) {
            unsigned pack[8], x[8], y[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                pack[j] = tr[((b + j) * (n / 16) + col) * words + lane % words];
                x[j] = *reinterpret_cast<const unsigned *>(src + (b + j) * 16);
                y[j] = *reinterpret_cast<const unsigned *>(src + (b + j) * 16 + 8);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned a[4];
                Fragment<Bits>(pack[j], a);
                Project16(c, a, x[j], y[j]);
            }
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int target = 2 * (lane & 3) + t;
            sums[target][16 * warp + row] = c[t];
            sums[target][16 * warp + row + 8] = c[t + 2];
        }
        __syncthreads();
        if (warp < rows) {
            float out[4];
            const int dest = w.entries[begin + warp];
            const int first = blockIdx.x * 128 + lane * 4;
            const half *svh = reinterpret_cast<const half *>(base + w.layout.svh[role]);
#pragma unroll
            for (int i = 0; i < 4; ++i) out[i] = sums[warp][lane * 4 + i];
            Transform(out);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float val = __fmul_rn(out[i], __half2float(svh[first + i]));
                if constexpr (Down) {
                    const int route = (dest / 8) * w.topk + dest % 8;
                    w.output[route * n + first + i] = w.scores[dest] * Round(val);
                } else (role ? w.up : w.gate)[dest * n + first + i] = val;
            }
        }
        if (begin + 8 < end) __syncthreads();
    }
#endif
}
template<bool Down>
void Run(Window w, int rows, int routes) {
    const auto s = cudaStreamPerThread;
    constexpr int parts = Down ? 1 : 2;
    Prepare<Down><<<dim3((Down ? w.mid : w.hidden) / 128, rows, parts), 256, 0, s>>>(w);
    dim3 grid((Down ? w.hidden : w.mid) / 128, routes, parts);
    switch (w.layout.k2[Down ? 2 : 0]) {
        case 4: Product<2, Down><<<grid, 256, 0, s>>>(w); break;
        case 6: Product<3, Down><<<grid, 256, 0, s>>>(w); break;
        case 8: Product<4, Down><<<grid, 256, 0, s>>>(w); break;
    }
}
}
bool FastllmExl3DirectWindow(const WinArgs &a, int routes, void *scratch) {
    Window w{a.grp_ptr, a.plan_ptr, a.grp_start, a.grp_ent, a.n_groups, a.x16, a.plan_w,
             a.h, a.up, a.out, static_cast<half *>(scratch),
             a.n_embd, a.n_ff, a.k, a.limit, a.lay};
    // A mailbox reads only the selected producer. Other callers expect
    // explicit zeros where a route has no device record.
    if (!a.preserve_missing && cudaMemsetAsync(a.out, 0, size_t(a.T) * w.topk * w.hidden * sizeof(float),
                                                cudaStreamPerThread) != cudaSuccess) return false;
    Run<false>(w, a.T, routes);
    Run<true>(w, a.T, routes);
    return cudaGetLastError() == cudaSuccess;
}

namespace {
namespace ex = strata::kernels::exl3;
struct Linear {
    const unsigned *tr;
    const half *suh, *svh;
    const unsigned short *x;
    const float *xf;
    unsigned short *y;
    float *yf;
    int xs, ys;
    bool xb, yb;
};
struct Stack {
    Linear jobs[ex::kMaxMvJobs];
    int rows, k, n, splits, width;
    half *rotated;
    float *partial;
};

__global__ void RotateLinear(Stack s) {
    int row = threadIdx.x / 32;
    if (row >= s.rows) return;
    const auto &job = s.jobs[blockIdx.y];
    const int c = blockIdx.x * 128 + threadIdx.x % 32 * 4;
    const int off = row * job.xs + c;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (job.xf) v[i] = job.xf[off + i];
        else {
            const unsigned short b = job.x[off + i];
            v[i] = job.xb ? __uint_as_float(unsigned(b) << 16) : __half2float(__ushort_as_half(b));
        }
    }
    RotateInput(v, job.suh + c, s.rotated + (blockIdx.y * s.rows + row) * s.k + c);
}

template<int Bits>
__device__ __forceinline__ void DecodeWide(unsigned prev, unsigned cur, unsigned next, unsigned (&a)[4]) {
    const int offset = (threadIdx.x * Bits * 8) & 31;
    const unsigned hi = __funnelshift_l(cur, prev, offset);
    const unsigned lo = __funnelshift_l(next, cur, offset);
    const unsigned tail = next << offset;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int end = (j + 1) * 2 * Bits;
        const unsigned pair = end < 32 ? __funnelshift_l(lo, hi, end) : __funnelshift_l(tail, lo, end - 32);
        a[j] = DecodePair<Bits>(pair);
    }
}

template<int Bits>
__global__ void __launch_bounds__(256, 3) DenseProduct(Stack s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int job = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int r = lane / 4;
    const int split = blockIdx.x % s.splits, group = blockIdx.x / s.splits;
    const int col = group * 8 + warp, words = 8 * Bits;
    const half *src = s.rotated + (job * s.rows + (r < s.rows ? r : 0)) * s.k + (lane % 4) * 2;
    const int first = s.width * split, end = min(first + s.width, s.k);
    const int at = lane * words / 32;
    float c[4] = {};
    for (int b = first; b < end; b += 128) {
        unsigned p[8], q[8], h[8], x[8], y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto *t = s.jobs[job].tr + ((b / 16 + j) * (s.n / 16) + col) * words;
            p[j] = t[at ? at - 1 : words - 1];
            q[j] = t[at];
            h[j] = t[at + 1];
            x[j] = *reinterpret_cast<const unsigned *>(src + b + j * 16);
            y[j] = *reinterpret_cast<const unsigned *>(src + b + j * 16 + 8);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned a[4];
            DecodeWide<Bits>(p[j], q[j], h[j], a);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                         : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(x[j]), "r"(y[j]));
        }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int target = 2 * (lane & 3) + t;
        if (target >= s.rows) continue;
        float *out = s.partial + ((job * s.rows + target) * s.splits + split) * s.n;
        out[col * 16 + r] = c[t];
        out[col * 16 + r + 8] = c[t + 2];
    }
#endif
}

__global__ void FinishLinear(Stack s) {
    const int row = threadIdx.x / 32, first = blockIdx.x * 128 + (threadIdx.x % 32) * 4;
    if (row >= s.rows) return;
    const auto &j = s.jobs[blockIdx.y];
    const float *src = s.partial + (blockIdx.y * s.rows + row) * s.splits * s.n + first;
    float out[4] = {};
    for (int sp = 0; sp < s.splits; ++sp) {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[i] += src[sp * s.n + i];
    }
    Transform(out);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float value = __fmul_rn(out[i], __half2float(j.svh[first + i]));
        int idx = row * j.ys + first + i;
        if (j.yf) j.yf[idx] = value;
        else j.y[idx] = j.yb ? __float_as_uint(Round(value)) >> 16 : __half_as_ushort(__float2half_rn(value));
    }
}
} // namespace

bool FastllmExl3DirectLinear(const ex::MvJob *jobs, int count, int splits, int splitWidth, void *scratch) {
    Stack s{};
    s.rows = jobs->ncol; s.k = jobs->m->k; s.n = jobs->m->n;
    s.splits = splits; s.width = splitWidth;
    s.rotated = static_cast<half *>(scratch);
    s.partial = reinterpret_cast<float *>(s.rotated + count * s.rows * s.k);
    for (int i = 0; i < count; ++i) {
        const auto &j = jobs[i];
        s.jobs[i] = {j.m->trellis, reinterpret_cast<const half *>(j.m->suh),
            reinterpret_cast<const half *>(j.m->svh), j.x16, j.xf, j.y16, j.y,
            int(j.xf_cs), int(j.y_cs), j.x_bf16, j.y_bf16};
    }
    auto stream = cudaStreamPerThread;
    RotateLinear<<<dim3(s.k / 128, count), 256, 0, stream>>>(s);
    const dim3 grid(s.n / 128 * splits, count);
    if (jobs->m->k2 == 10) DenseProduct<5><<<grid, 256, 0, stream>>>(s);
    else DenseProduct<6><<<grid, 256, 0, stream>>>(s);
    FinishLinear<<<dim3(s.n / 128, count), 256, 0, stream>>>(s);
    return cudaGetLastError() == cudaSuccess;
}
