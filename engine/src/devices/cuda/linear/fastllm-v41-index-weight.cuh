#pragma once
// Included by the BF16 Linear backend to reuse its cuBLASLt plan and graph-owned workspace.
namespace {
// Keep one FP32 accumulator through the entire BF16 contraction. The other
// warps stage the next K tile while warp zero consumes the current one.
template<int Chunk, int Threads>
__global__ void V41IndexWeightChain(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                                    float *out, int rows, int hidden, int heads, float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int pitch = Chunk + 16;
    __shared__ __align__(16) __nv_bfloat16 tile[2][24][pitch];
    const int t = threadIdx.x, row0 = blockIdx.y * 16, col0 = blockIdx.x * 8;
    auto stage = [&](int k, int side) {
        for (int i = t; i < 24 * (Chunk / 8); i += Threads) {
            const int r = i / (Chunk / 8), off = (i % (Chunk / 8)) * 8;
            bool valid = (r < 8 ? col0 + r < heads : row0 + r - 8 < rows) && k + off < hidden;
            const auto *src = r < 8 ? w + size_t(valid ? col0 + r : 0) * hidden :
                                      x + size_t(valid ? row0 + r - 8 : 0) * hidden;
            const unsigned dst = __cvta_generic_to_shared(&tile[side][r][off]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                "r"(dst), "l"(src + (valid ? k + off : 0)), "r"(valid ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    const int g = (t & 31) / 4, part = t % 4;
    float c[4]{};
    for (int k = 0, side = 0; k < hidden; k += Chunk, side ^= 1) {
        if (k + Chunk < hidden) {
            stage(k + Chunk, side ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t < 32) {
            uint2 a[Chunk/16], hi[Chunk/16], b[Chunk/16];
#pragma unroll
            for (int j=0;j<Chunk/16;j++) {
                const int col=j*16+part*2;
                a[j]=make_uint2(*reinterpret_cast<const unsigned*>(&tile[side][8+g][col]), *reinterpret_cast<const unsigned*>(&tile[side][8+g][col+8]));
                hi[j]=make_uint2(*reinterpret_cast<const unsigned*>(&tile[side][16+g][col]), *reinterpret_cast<const unsigned*>(&tile[side][16+g][col+8]));
                b[j]=make_uint2(*reinterpret_cast<const unsigned*>(&tile[side][g][col]), *reinterpret_cast<const unsigned*>(&tile[side][g][col+8]));
            }
#pragma unroll
            for (int j=0;j<Chunk/16;j++) {
                if(k+j*16<hidden) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    :"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                    :"r"(a[j].x),"r"(hi[j].x),"r"(a[j].y),"r"(hi[j].y),"r"(b[j].x),"r"(b[j].y));
            }
        }
        __syncthreads();
    }
    if(t<32) {
#pragma unroll
        for(int i=0;i<4;i++){
            const int r=row0+g+8*(i/2), col=col0+part*2+(i%2);
            if(r<rows && col<heads) out[size_t(r)*heads+col]=__bfloat162float(__float2bfloat16_rn(c[i]))*scale;
        }
    }
#endif
}

__global__ void V41ScaleIndexWeights(const __nv_bfloat16 *input, float *out, int count, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __bfloat162float(input[i]) * scale;
}

#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
struct V41IndexInput {
    unsigned long long captureId = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t ready = nullptr;
    void *input = nullptr;
};
static thread_local V41IndexInput lastIndexInput;
#endif
}
extern "C" void FastllmCudaV41RecordIndexInput(void *input) {
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
    V41IndexInput region;
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t *nodes = nullptr;
    size_t count = 0;
    const auto rc = cudaStreamGetCaptureInfo(cudaStreamPerThread, &status, &region.captureId, &region.graph,
#if CUDART_VERSION >= 13000
        &nodes, nullptr, &count);
#else
        &nodes, &count);
#endif
    if (rc == cudaSuccess && status == cudaStreamCaptureStatusActive && count == 1) {
        region.ready = nodes[0];
        region.input = input;
    } else if (rc != cudaSuccess) cudaGetLastError();
    lastIndexInput = region;
#endif
}
extern "C" bool FastllmCudaV41BatchIndexWeights(void *x, void *w, void *scratch, void *out,
        int rows, int hidden, int heads, float scale) {
#if !defined(USE_ROCM) && CUBLAS_VERSION >= 11000
    // Retain the original split-K tree on captures that obtained a Linear lease.
    if (fastllm_bf16_lt::Matmul(x, w, scratch, rows, hidden, heads)) {
        V41ScaleIndexWeights<<<(rows * heads + 127) / 128, 128, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(scratch), static_cast<float *>(out), rows * heads, scale);
        return cudaPeekAtLastError() == cudaSuccess;
    }
    const dim3 grid((heads + 7) / 8, (rows + 15) / 16);
#if CUDART_VERSION >= 12000
    const auto &region = lastIndexInput;
    if (region.ready && region.input == x && FastllmCudaGraphIsCapturingFast()) {
        cudaStreamCaptureStatus status;
        unsigned long long id = 0;
        cudaGraph_t graph = nullptr;
        auto rc = cudaStreamGetCaptureInfo(cudaStreamPerThread, &status, &id, &graph);
        if (rc == cudaSuccess && status == cudaStreamCaptureStatusActive && id == region.captureId && graph == region.graph) {
            // All Q and compressor outputs have distinct graph-owned storage. The
            // head consumes only the normalized input; its output is first read by scoring.
            void *args[] = {&x, &w, &out, &rows, &hidden, &heads, &scale};
            cudaKernelNodeParams params{};
            params.func = (void *)V41IndexWeightChain<256,256>;
            params.gridDim = grid; params.blockDim = dim3(256); params.kernelParams = args;
            cudaGraphNode_t node = nullptr;
            rc = cudaGraphAddKernelNode(&node, graph, &region.ready, 1, &params);
            if (rc == cudaSuccess) {
#if CUDART_VERSION >= 13000
                rc = cudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &node, nullptr, 1, cudaStreamAddCaptureDependencies);
#else
                rc = cudaStreamUpdateCaptureDependencies(cudaStreamPerThread, &node, 1, cudaStreamAddCaptureDependencies);
#endif
                if (rc == cudaSuccess) return true;
                if (cudaGraphDestroyNode(node) != cudaSuccess) return false;
            }
        }
        if (rc != cudaSuccess) cudaGetLastError();
    }
#endif
    V41IndexWeightChain<256,256><<<grid,256,0,cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
        static_cast<float *>(out), rows, hidden, heads, scale);
    return cudaPeekAtLastError() == cudaSuccess;
#else
    return false;
#endif
}
