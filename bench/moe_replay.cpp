#include "moe_module.h"
#include "utils/bfloat16_silu.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace dsv41;
using Clock = std::chrono::steady_clock;
void check(cudaError_t r) {
    if (r != cudaSuccess) throw std::runtime_error(cudaGetErrorString(r));
}
void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class T>
void read(std::ifstream &file, T *p, size_t count) {
    require(bool(file.read(reinterpret_cast<char *>(p), sizeof(T)*count)), "short fixture");
}
struct Buffers {
    std::vector<void *> owned;
    template<class T> T *device(size_t count, const T *src=nullptr) {
        T *p = nullptr;
        check(cudaMalloc(reinterpret_cast<void **>(&p), sizeof(T)*count));
        owned.push_back(p);
        if (src) check(cudaMemcpy(p, src, count*sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Buffers() { for (auto *p : owned) cudaFree(p); }
};
struct Run {
    Buffers memory;
    GroupedArgs args{};
    std::vector<float> reference, result;
    cudaEvent_t start{}, finish{};
    explicit Run(const char *name) {
        std::ifstream f(name, std::ios::binary|std::ios::ate);
        const auto size = f.tellg();
        f.seekg(0);
        auto &h = args.shape;
        read(f, &h, 1);
        require(h.valid(), "bad fixture header");
        int n=h.routes();
        size_t inputs=size_t(h.rows)*h.hidden, outputs=size_t(n)*h.hidden, bytes=h.count*h.stride;
        require(size == std::streamoff(sizeof(h)+2*inputs+20*n+4*outputs+bytes), "wrong fixture size");
        std::vector<uint16_t> input(inputs);
        std::vector<int> ids(n), slots(n), resident(n), staged(n), order(n), hot(n,-1), cold(n,-1);
        std::vector<float> scores(n);
        reference.resize(outputs);
        result.resize(outputs);
        read(f,input.data(),inputs);
        read(f,ids.data(),n);
        read(f,scores.data(),n);
        read(f,slots.data(),n);
        read(f,resident.data(),n);
        read(f,staged.data(),n);
        read(f,reference.data(),outputs);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(), order.end(), [&](int i,int j){return ids[i]<ids[j];});
        std::vector<bool> seen(h.count);
        int active=0;
        for (int i=0; i<n; ++i) {
            int r=order[i], slot=slots[r];
            bool a=resident[r]>=0, b=staged[r]>=0;
            require(slot>=-1 && slot<h.count && !(a && b) && (slot>=0)==(a || b) &&
                    std::isfinite(scores[r]) && ids[r]>=-1, "bad route");
            if (slot<0) continue;
            (a ? hot : cold)[i]=slot;
            seen[slot]=true;
            ++active;
        }
        require(std::count(seen.begin(),seen.end(),true)==h.count, "missing record");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,0));
        require(prop.major==12 && prop.minor==0, "requires SM120");
        args.input=memory.device(inputs,input.data());
        args.packed=memory.device<uint16_t>(inputs);
        args.activation=memory.device<uint16_t>(size_t(n)*h.inter);
        args.order=memory.device(n,order.data());
        args.resident=memory.device(n,hot.data());
        args.staged=memory.device(n,cold.data());
        args.scores=memory.device(n,scores.data());
        const auto &lut=fastllm::GetBFloat16SiluLookup();
        args.silu=memory.device(lut.size(),lut.data());
        args.out=memory.device<float>(outputs);
        auto *records=memory.device<uint8_t>(bytes);
        args.weights=records;
        std::vector<uint8_t> record(h.stride);
        for (int i=0;i<h.count;++i) {
            read(f,record.data(),record.size());
            check(cudaMemcpy(records+i*h.stride,record.data(),record.size(),cudaMemcpyHostToDevice));
        }
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&finish));
        printf("rows=%d active=%d/%d unique=%d bytes=%zu\n",h.rows,active,n,h.count,bytes);
    }
    ~Run() { cudaEventDestroy(start); cudaEventDestroy(finish); }
    void compare() {
        check(cudaMemcpy(result.data(),args.out,result.size()*4,cudaMemcpyDeviceToHost));
        for (size_t i=0;i<result.size();++i) {
            if (!std::isfinite(result[i]) || std::memcmp(&result[i],&reference[i],4)) {
                fprintf(stderr,"mismatch at %zu: %.9g != %.9g\n",i,result[i],reference[i]);
                throw std::runtime_error("output differs from graph fixture");
            }
        }
    }
    void replay(const char *path) {
        const auto t=Clock::now();
        // Development process only. No CUDA graph ever retains a module's function.
        // A checked unload before accepting another command avoids stale dlopen handles.
        void *lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
        if (!lib) throw std::runtime_error(dlerror());
        auto load=reinterpret_cast<decltype(&dsv41_grouped_v1)>(dlsym(lib,"dsv41_grouped_v1"));
        const auto *module=load ? load() : nullptr;
        require(module && module->abi==replayAbi && module->bytes==sizeof(args) && module->run,
                "wrong replay module ABI");
        auto launch=[&]{ require(module->run(&args),"launch rejected"); };
        check(cudaMemset(args.out,0,result.size()*4));
        launch();
        check(cudaDeviceSynchronize());
        compare();
        for (int i=0;i<5;++i) launch();
        constexpr int reps=30;
        check(cudaEventRecord(start,cudaStreamPerThread));
        for (int i=0;i<reps;++i) launch();
        check(cudaEventRecord(finish,cudaStreamPerThread));
        check(cudaDeviceSynchronize());
        float ms;
        check(cudaEventElapsedTime(&ms,start,finish));
        compare();
        require(dlclose(lib)==0 && !dlopen(path,RTLD_NOW|RTLD_NOLOAD), "module retained; restart required");
        printf("MATCH elements=%zu pack+serial_branches_us=%.2f reload_and_check_ms=%.2f\n",
               result.size(),ms*1000/reps,std::chrono::duration<double,std::milli>(Clock::now()-t).count());
        fflush(stdout);
    }
};
}
int main(int argc,char **argv) try {
    require((argc==3 || (argc==4 && !std::strcmp(argv[3],"--watch"))) && argv[2][0]=='/',
            "usage: moe_replay FILE /absolute/path/to/trusted/moe_module.so [--watch]");
    Run r(argv[1]);
    r.replay(argv[2]);
    if (argc==4) {
        std::string cmd;
        while (std::getline(std::cin,cmd) && cmd!="quit") {
            require(cmd=="run","expected run or quit");
            r.replay(argv[2]);
        }
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"replay: %s\n",e.what());
    return 1;
}
