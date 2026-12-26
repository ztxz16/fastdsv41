// Compile a single native GGUF matrix specialization; no engine/model dependency.
#include "gguf_matrix.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <vector>
#define FASTLLM_CUDA_NO_MALLOC_CHECK_MACRO
#include "devices/cuda/fastllm-moe.h"
#include "devices/cuda/fastllm-cuda-activation.cuh"
#include "fastllm-cuda-gguf-projections.h"
#include "fastllm-gguf-mmq-common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace fastllm_gguf_mmq {
#include "mmq.cuh"
#include "fastllm-gguf-mmq-iq1.cuh"
#include "../moe/fastllm-moe-gguf-q8.cuh"
#include "fastllm-gguf-mmq-io.cuh"
#include "fastllm-gguf-moe-matrix.cuh"
}

// Only the selected block layout is linked. Check against the row size
// recorded by production GGUF before allocating or launching anything.
size_t ggml_row_size(ggml_type type,int64_t columns) {
    if (type!=LAB_TYPE) throw std::runtime_error("wrong replay target");
    return size_t(columns)/ggml_cuda_type_traits<LAB_TYPE>::qk*sizeof(LAB_BLOCK);
}

namespace {
template<class T> auto upload(const std::vector<T> &host) {
    T *p=nullptr;
    CUDA_CHECK(cudaMalloc(&p,host.size()*sizeof(T)));
    CUDA_CHECK(cudaMemcpy(p,host.data(),host.size()*sizeof(T),cudaMemcpyHostToDevice));
    return std::unique_ptr<T,decltype(&cudaFree)>(p,cudaFree);
}

void replay(const char *path) {
    using namespace fastllm_gguf_mmq;
    using namespace grouped_moe;
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto size=in.tellg();
    in.exceptions(std::ios::badbit|std::ios::failbit);
    in.seekg(0);
    gguf_lab::Shape s{};
    in.read(reinterpret_cast<char *>(&s),sizeof(s));
    s.check();
    static_assert(kTile==16 && sizeof(block_q8_1_mmq)==144);
    if (ggml_row_size(ggml_type(s.type),s.columns)!=s.stride)
        throw std::runtime_error("incompatible block layout");
    auto read=[&](auto &v) { in.read(reinterpret_cast<char *>(v.data()),v.size()*sizeof(v[0])); };
    std::vector<int> c(s.experts),o(s.experts+1),t(s.active/16);
    read(c); read(o); read(t);
    int valid=s.validate(c.data(),o.data(),t.data());
    size_t weightBytes=std::count_if(c.begin(),c.end(),[](int n){return n>0;})*s.weight();
    if (size-in.tellg()!=std::streamoff(s.inputs()+weightBytes+size_t(valid)*s.width*sizeof(float)))
        throw std::runtime_error("wrong fixture length");
    std::vector<block_q8_1_mmq> q(s.inputs()/sizeof(block_q8_1_mmq));
    std::vector<uint8_t> data(weightBytes);
    std::vector<float> ref(size_t(valid)*s.width),out(size_t(s.active)*s.width,NAN);
    read(q); read(data); read(ref);
    auto dc=upload(c),dof=upload(o),dt=upload(t);
    auto dq=upload(q);
    auto dw=upload(data);
    auto dy=upload(out);
    std::vector<const uint8_t *> ptrs(2*s.experts);
    size_t off=0;
    for (int e=0;e<s.experts;++e) if (c[e]) {
        ptrs[2*e+s.part]=dw.get()+off;
        off+=s.weight();
    }
    auto weights=upload(ptrs);
    Workspace w(nullptr,s.rows,s.columns,s.width,s.experts,1);
    w.capacity=s.capacity; w.activeRows=s.active;
    w.counts=dc.get(); w.offsets=dof.get(); w.tileExperts=dt.get();
    w.quantized=dq.get(); w.products=dy.get();
    auto stream=cudaStreamPerThread;
    if constexpr (LAB_TYPE==GGML_TYPE_IQ1_S) ensure_iq1s_grid(stream);
    auto run=[&]() {
        LaunchNativeMatrix<LAB_TYPE>(weights.get(),s.part,w,s.experts,s.columns,s.width,stream);
    };
    auto compare=[&]() {
        CUDA_CHECK(cudaMemcpyAsync(out.data(),dy.get(),out.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        size_t j=0,bad=0;
        double maxAbs=0;
        for (int e=0;e<s.experts;++e) for (int i=0;i<c[e]*s.width;++i,++j) {
            const auto y=out[size_t(o[e])*s.width+i];
            if (!std::isfinite(y) || !std::isfinite(ref[j]) || std::memcmp(&y,&ref[j],sizeof(float))) {
                if (!bad++) fprintf(stderr,"first difference expert=%d row=%d col=%d ref=%g got=%g\n",
                                   e,i/s.width,i%s.width,ref[j],y);
                maxAbs=std::max(maxAbs,std::abs(double(y)-ref[j]));
            }
        }
        if (bad) {
            fprintf(stderr,"mismatches=%zu/%zu max_abs=%g\n",bad,j,maxAbs);
            throw std::runtime_error("FP32 check failed");
        }
    };
    run();
    CUDA_CHECK(cudaGetLastError());
    compare();
    for (int i=0;i<8;++i) run();
    cudaEvent_t a,b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    CUDA_CHECK(cudaEventRecord(a,stream));
    constexpr int repeats=100;
    for (int i=0;i<repeats;++i) run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(b,stream));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    compare();
    printf("PASS %s %s %s rows=%d active=%d valid=%d k=%d n=%d exact=%zu avg_us=%.3f\n",
           path,STRINGIZE(LAB_TYPE),s.part ? "down" : "gate_up",s.rows,s.active,valid,
           s.columns,s.width,ref.size(),ms*1000/repeats);
}
}

int main(int argc,char **argv) try {
    if (argc<2) throw std::runtime_error("usage: gguf_TYPE FILE.gmm ...");
    for (int i=1;i<argc;++i) replay(argv[i]);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"REPLAY ERROR %s\n",e.what());
    return 1;
}
