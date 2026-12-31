#include <fastllm_runtime/memory/arena.h>
#include "dsv41_memory.h"
#include "fastllm.h"
#include "dsv41_io.h"
#include "moe_cache_config.h"
#include "cudaworkspace.h"
#include "devices/cuda/fastllm-bfloat16-silu.cuh"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cstdio>
#include <stdexcept>

#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <mutex>
extern "C" size_t FastllmCudaReleaseIdleCachedBuffers(int device);
extern "C" int FastllmCudaRuntimeArch();
namespace {
struct Pinned : flrt::memory::PinnedArena {
    void start(size_t budget) {
        void *p = nullptr;
        if (bound() || cudaHostAlloc(&p, budget, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
            throw std::runtime_error("cannot reserve pinned arena");
        if (!bind(p, budget)) {
            cudaFreeHost(p);
            throw std::runtime_error("invalid pinned arena alignment");
        }
    }
};
constexpr size_t regular=256ull<<20;
constexpr size_t tile=16ull<<20;
Pinned pinned[8];
int pools=1;
// Fragmented Linux hosts can fail a single 320 MiB pin even with hundreds
// of GiB free. Register small tiles of contiguous CPU address space. Only
// the MoE staging path can acquire these slots: it also splits every DMA at
// registration boundaries. Other consumers require single-region pointers.
struct Transfers {
    std::mutex lock;
    uint8_t *base=nullptr;
    size_t capacity=0, count=0;
    size_t compactSlack=0;
    bool repackWarmup=false;
    std::array<bool,11> busy{};
    void start(size_t bytes,size_t slots) {
        if (!slots || slots>busy.size()) throw std::invalid_argument("invalid transfer slots");
        size_t total=bytes*slots;
        auto *ptr=static_cast<uint8_t*>(mmap(nullptr,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (ptr==MAP_FAILED) throw std::bad_alloc();
        for(size_t i=0;i<total;i+=tile) {
            auto err=cudaHostRegister(ptr+i,tile,cudaHostRegisterPortable);
            if(err!=cudaSuccess) {
                fprintf(stderr,"pin transfer offset %zu: %s\n",i,cudaGetErrorString(err));
                while(i) {i-=tile;cudaHostUnregister(ptr+i);}
                munmap(ptr,total);
                throw std::runtime_error("cannot register MoE staging buffers");
            }
        }
        base=ptr;
        capacity=bytes;
        count=slots;
    }
    void *acquire(size_t n) {
        if (!capacity || n>capacity) return nullptr;
        std::lock_guard<std::mutex> g(lock);
        for (size_t i=0;i<count;++i)
            if (!busy[i]) { busy[i]=true; return base+i*capacity; }
        return nullptr;
    }
    bool release(void *p) {
        size_t off=uintptr_t(p)-uintptr_t(base);
        if (off>=count*capacity) return false;
        std::lock_guard<std::mutex> g(lock);
        if (off%capacity || !busy[off/capacity]) std::terminate();
        busy[off/capacity]=false;
        return true;
    }
} transfers;
bool recycle(void *p) {
    if (transfers.release(p)) return true;
    if (dsv41::sealed())
        for(int i=0;i<pools;++i) if(pinned[i].release(p))return true;
    return false;
}
}
extern "C" {
void *FastllmCudaTryHostMalloc(size_t n) {
    if(dsv41::sealed()) {
        for(int i=0;i<pools;++i) if(auto *p=pinned[i].acquire(n))return p;
        return nullptr;
    }
    void *p=nullptr;
    if(auto err=cudaHostAlloc(&p,n,cudaHostAllocDefault);err!=cudaSuccess){
        fprintf(stderr,"Host pin failed %zu: %s\n",n,cudaGetErrorString(err));
        cudaGetLastError();return nullptr;
    }
    return p;
}
void *FastllmCudaHostMalloc(size_t n) {
    void *p=FastllmCudaTryHostMalloc(n);
    if(!p && dsv41::sealed()) dsv41::deny("pinned arena exhausted",n,__builtin_return_address(0));
    if(!p)throw std::runtime_error("pinned host allocation failed");
    return p;
}
void FastllmCudaHostFree(void *p) {
    if(p && !recycle(p) && cudaFreeHost(p)!=cudaSuccess) std::terminate();
}
void FastllmCudaHostFreeSafe(void *p) {
    if(p && !recycle(p)) {
        auto err=cudaFreeHost(p);
        if(err!=cudaSuccess && err!=cudaErrorCudartUnloading) std::terminate();
    }
}
}
namespace dsv41 {
// Alternate-layer NUMA workspaces each keep one input (including
// routes) and one FP32 partial. Peer fallback needs one slot per
// additional rank. Never depend on a separate multi-GiB host pin.
void reserveTransfers(size_t outputBytes,int ranks,bool repackWarmup) {
    // Variable-length attention and EXL3 workspaces compete for the same
    // free spans. Fold idle warmup blocks into the splittable arena without
    // reducing the additional workspace requested by the caller.
    transfers.repackWarmup = repackWarmup;
    // Repack idle warmup buffers on Volta and in explicit exchange mode.
    // Bounded TP2 also reuses larger panels. A ragged tail may need two
    // BF16 HC states (4x the FP32 output) and two projections concurrently.
    const auto &options = loadOptions();
    const bool compactTp = ranks == 2 && options.exchangeBudget && options.fast;
    const size_t limit = compactTp ? 2 * regular : regular / 2;
    if (outputBytes <= limit &&
        (options.exchangeBudget || (ranks == 1 && FastllmCudaRuntimeArch() == 70))) {
        const size_t slack = outputBytes > regular / 8 ? 2 * regular : regular;
        transfers.compactSlack = compactTp ? std::max(slack, 6 * outputBytes) : slack;
    }
    if(outputBytes<regular)return;
    if(outputBytes>(1ull<<31))throw std::invalid_argument("reduce --chunk: pinned transfer too large");
    size_t block=(outputBytes+2*tile-1)&~(tile-1);
    transfers.start(block,size_t(ranks+3));
    fprintf(stderr,"TRANSFERS %zu MiB reserved before MoE warmup\n",(block*(ranks+3))>>20);
}
void *moeStaging(size_t n) {
    if(n>=tile && transfers.capacity)
        if(void *p=transfers.acquire(n))return p;
    return FastllmCudaHostMalloc(n);
}
bool isMoeStaging(const void *p) {
    return uintptr_t(p)-uintptr_t(transfers.base)<transfers.count*transfers.capacity;
}
// Preserve stream ordering: enqueue every piece before the caller records
// its ready event, including misaligned route ranges within a larger slot.
bool moeCopy(void *dst,const void *src,size_t bytes,void *stream,bool upload) {
    auto *d=static_cast<uint8_t*>(dst);
    auto *s=static_cast<const uint8_t*>(src);
    size_t off=(upload?uintptr_t(src):uintptr_t(dst))-uintptr_t(transfers.base);
    bool split=off<transfers.count*transfers.capacity;
    if(split && bytes>transfers.capacity-off%transfers.capacity)return false;
    auto kind=upload?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost;
    auto st=stream?static_cast<cudaStream_t>(stream):cudaStreamPerThread;
    while(bytes) {
        size_t take=split?std::min(bytes,tile-off%tile):bytes;
        if(cudaMemcpyAsync(d,s,take,kind,st)!=cudaSuccess)return false;
        bytes-=take;
        off+=take;
        d+=take;
        s+=take;
    }
    return true;
}
void *mappedHost(size_t bytes) {
    if (sealed()) return FastllmCudaTryHostMalloc(bytes);
    void *p=nullptr;
    return cudaHostAlloc(&p,bytes,cudaHostAllocMapped|cudaHostAllocPortable)==cudaSuccess ? p : nullptr;
}
size_t deviceHeadroom() {
    size_t available=0, total=0;
    if (cudaMemGetInfo(&available,&total)!=cudaSuccess)
        throw std::runtime_error("cannot query CUDA workspace");
    return available;
}
void reserveDevice(int rank,size_t bytes,bool ggufPp) {
    if (!rank) {
        pools=transfers.capacity?8:1;
        for(int i=0;i<pools;++i) pinned[i].start(regular/pools);
    }
    if (fastllm::HasCudaReservation(rank)) return;
    int old;
    if(cudaGetDevice(&old)!=cudaSuccess || cudaSetDevice(rank)!=cudaSuccess || cudaDeviceSynchronize()!=cudaSuccess)
        throw std::runtime_error("invalid CUDA rank or warmup failure");
    // Before sealing a large hybrid prefill, fold transient warmup buffers
    // into the splittable serving arena. A later shape must be able to reuse
    // their bytes, not merely the exact allocation sizes seen during warmup.
    // The pool retains live data and graph-pinned/protected addresses.
    const bool disk = fastllm::GetMoeCpuCacheBytes() != 0;
    // Disk cache misses can first select the native MXFP4 decoder after
    // warmup. Its immutable lookup table must exist before CUDA is sealed.
    if (disk && !FastllmCudaBFloat16SiluTable()) throw std::runtime_error("cannot initialize disk MoE SiLU table");
    if (disk || transfers.compactSlack || transfers.capacity || transfers.repackWarmup || ggufPp) {
        size_t recovered = FastllmCudaReleaseIdleCachedBuffers(rank);
        if (disk) {
            // Disk MoE uses variable-size streamed groups and long-prefix
            // index buffers. Recycle warmup scratch into one splittable arena.
            bytes = std::max(bytes, recovered);
        } else if (transfers.compactSlack) {
            // Repack idle allocations into the serving arena instead of
            // carrying both a fragmented cache and a second full reserve.
            // A ragged prompt can span two additional activation buffers
            // when the preceding request has left a fragmented free list.
            bytes = std::max(bytes, recovered + transfers.compactSlack);
        } else {
            bytes += recovered;
        }
    }
    const auto available=deviceHeadroom();
    if ((disk || ggufPp) && available > (96ull<<20)) {
        // Short warmup prompts miss the grouped GGUF scratch used at PP
        // boundaries. Leave space for ragged rows and overlapping lifetimes
        // in the sealed pool, without raising the required device budget.
        size_t target = size_t(ggufPp ? 4 : 3) << 30;
        if (disk && loadOptions().ep == 3) {
            // After seal, disk expert promotions and grouped prefill share
            // this arena. A cold rank can still fill its entire cache before
            // the next large prompt. Keep 2 GiB for transient work alongside it.
            const size_t cache = fastllm::GetMoeCudaCacheDeviceBytes(rank);
            target = std::max(target, cache + (size_t(2) << 30));
        }
        bytes = std::max(bytes, std::min(available - size_t(96ull<<20), target));
    }
    if(available<bytes)
        throw std::runtime_error("insufficient workspace; reduce --cache or --device-mb");
    // Process lifetime, like the global CUDA allocator and persistent graphs.
    static std::unique_ptr<fastllm::CudaMemoryReservation> pools[8];
    pools[rank]=std::make_unique<fastllm::CudaMemoryReservation>(rank,bytes);
    fprintf(stderr,"DEVICE %d free_before=%zu MiB reserve=%zu MiB\n",rank,available>>20,bytes>>20);
    if (cudaSetDevice(old)!=cudaSuccess) throw std::runtime_error("cudaSetDevice");
}
}
#define WRAP(T,name,decl,args,n) \
    extern "C" T __real_##name decl; \
    extern "C" T __wrap_##name decl { \
        if(dsv41::sealed()) dsv41::deny(#name,n,__builtin_return_address(0)); \
        return __real_##name args; \
    }
WRAP(cudaError_t,cudaMalloc,(void**p,size_t n),(p,n),n)
WRAP(cudaError_t,cudaMallocHost,(void**p,size_t n),(p,n),n)
WRAP(cudaError_t,cudaHostAlloc,(void**p,size_t n,unsigned f),(p,n,f),n)
WRAP(cudaError_t,cudaHostRegister,(void*p,size_t n,unsigned f),(p,n,f),n)
WRAP(cudaError_t,cudaMallocManaged,(void**p,size_t n,unsigned f),(p,n,f),n)
WRAP(cudaError_t,cudaMallocPitch,(void**p,size_t*t,size_t w,size_t h),(p,t,w,h),w*h)
WRAP(cudaError_t,cudaMallocAsync,(void**p,size_t n,cudaStream_t s),(p,n,s),n)
WRAP(cudaError_t,cudaMallocAsync_ptsz,(void**p,size_t n,cudaStream_t s),(p,n,s),n)
WRAP(cudaError_t,cudaMallocFromPoolAsync,(void**p,size_t n,cudaMemPool_t a,cudaStream_t s),(p,n,a,s),n)
WRAP(cudaError_t,cudaMallocFromPoolAsync_ptsz,(void**p,size_t n,cudaMemPool_t a,cudaStream_t s),(p,n,a,s),n)
WRAP(CUresult,cuMemCreate,(CUmemGenericAllocationHandle* p,size_t n,const CUmemAllocationProp* a,unsigned long long flags),(p,n,a,flags),n)
WRAP(CUresult,cuMemAlloc_v2,(CUdeviceptr *p,size_t n),(p,n),n)

// Device capabilities are immutable. A fixed per-thread array keeps the
// architecture checks allocation-free on newly activated worker threads.
extern "C" int FastllmCudaRuntimeArch() {
    static thread_local int cache[8]{};
    int id;
    if (cudaGetDevice(&id)!=cudaSuccess || id<0) return 0;
    if (id<8 && cache[id]) return cache[id];
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop,id)!=cudaSuccess) return 0;
    int arch=prop.major*10+prop.minor;
    if (id<8) cache[id]=arch;
    return arch;
}
