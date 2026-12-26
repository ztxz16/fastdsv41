// Single-client lab. No plugin entry point in the service, no CUDA code
// in the policy DSO, and no capture after the allocator is sealed.
#include "runtime.h"
#include "gguf_matrix.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <vector>
#include <sys/stat.h>

namespace {
using ds::Clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
void require(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
void check(cudaError_t e) { require(e==cudaSuccess,cudaGetErrorString(e)); }

using Policy = int (*)(const float *, int);
std::mutex policyLock;
Policy policy=nullptr;
unsigned calls=0, shortened=0, generation=0;
// Reserve before startup. The worker records only the first stock suite,
// without allocating or retaining pointers to a live request.
struct Window { float confidence[7]; int width; };
Window trace[4096]{};
unsigned recorded=0;
bool recording=false;

void replayPolicy() {
    std::lock_guard lock(policyLock);
    int changed=0, removed=0;
    for (unsigned i=0;i<recorded;++i) {
        const auto &w=trace[i];
        int width=policy(w.confidence,w.width);
        require(width>=0 && width<=w.width,"policy returned an unavailable prefix");
        changed+=width!=w.width;
        removed+=w.width-width;
    }
    printf("TRACE generation=%u windows=%u changed=%d removed=%d\n",generation,recorded,changed,removed);
}

void reload() {
    static void *handle=nullptr;
    auto path=std::filesystem::read_symlink("/proc/self/exe").parent_path()/"gguf_policy.so";
    std::lock_guard lock(policyLock);
    policy=nullptr;
    if (handle) require(!dlclose(handle) && !dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD),
                        "old policy is still mapped; restart lab");
    handle=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if (!handle) throw std::runtime_error(dlerror());
    policy=reinterpret_cast<Policy>(dlsym(handle,"gguf_prefix_v1"));
    require(policy,"invalid policy ABI");
    ++generation;
}
}

namespace fastllm {
int LabPrefix(const float *confidence, int available) {
    std::lock_guard lock(policyLock);
    if (recording && recorded<std::size(trace) && available<=int(std::size(trace[0].confidence))) {
        auto &w=trace[recorded++];
        w.width=available;
        std::copy_n(confidence,available,w.confidence);
    }
    if (!policy) return available;
    const int count=policy(confidence,available);
    calls++;
    shortened+=count<available;
    return count;
}
}

namespace gguf_lab {
namespace {
std::atomic<bool> armed=false;
std::mutex captureLock;
std::string directory;
bool saved[2]{};
std::string failure;
}

void prepare(const char *dir) {
    if (std::string(dir)=="-") return;
    require(!mkdir(dir,0700),"capture requires a new private directory");
    directory=dir;
}
void arm() { armed=!directory.empty(); }
int disarm() {
    armed=false;
    std::lock_guard lock(captureLock);
    require(failure.empty(),failure.c_str());
    return saved[0]+saved[1];
}

void save(const Shape &s, const uint8_t *const *weights, const int *counts, const int *offsets,
          const int *tiles, const void *input, const float *products, cudaStream_t stream) {
    if (!armed || (s.part!=0 && s.part!=1)) return;
    std::lock_guard lock(captureLock);
    if (!armed || saved[s.part]) return;
    try {
        s.check();
        cudaStreamCaptureStatus status;
        check(cudaStreamIsCapturing(stream,&status));
        require(status==cudaStreamCaptureStatusNone,"cannot record during graph capture");
        auto copy=[&](void *out,const void *in,size_t n) {
            check(cudaMemcpyAsync(out,in,n,cudaMemcpyDeviceToHost,stream));
        };
        std::vector<int> c(s.experts), o(s.experts+1), t(s.active/16);
        std::vector<const uint8_t *> ptrs(2*s.experts);
        copy(c.data(),counts,c.size()*sizeof(int));
        copy(o.data(),offsets,o.size()*sizeof(int));
        copy(t.data(),tiles,t.size()*sizeof(int));
        copy(ptrs.data(),weights,ptrs.size()*sizeof(void *));
        check(cudaStreamSynchronize(stream));
        const int valid=s.validate(c.data(),o.data(),t.data());
        std::vector<uint8_t> q(s.inputs()), matrix(s.weight());
        std::vector<float> ref(size_t(valid)*s.width);
        // Copy only populated rows. Column slabs have capacity stride,
        // including padding which may contain an unrelated request.
        int row=0;
        for (int e=0;e<s.experts;++e) if (c[e]) {
            size_t at=size_t(o[e])*s.block, pitch=size_t(s.capacity)*s.block;
            check(cudaMemcpy2DAsync(q.data()+at,pitch,static_cast<const uint8_t *>(input)+at,
                  pitch,size_t(c[e])*s.block,s.columns/128,cudaMemcpyDeviceToHost,stream));
            copy(ref.data()+size_t(row)*s.width,products+size_t(o[e])*s.width,size_t(c[e])*s.width*sizeof(float));
            row+=c[e];
        }
        check(cudaStreamSynchronize(stream));
        const auto path=directory+(s.part ? "/down.gmm" : "/gate.gmm");
        std::ofstream f;
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.open(path+".part",std::ios::binary);
        auto write=[&](const auto &v) { f.write(reinterpret_cast<const char *>(v.data()),v.size()*sizeof(v[0])); };
        f.write(reinterpret_cast<const char *>(&s),sizeof(s));
        write(c); write(o); write(t); write(q);
        for (int e=0;e<s.experts;++e) if (c[e]) {
            copy(matrix.data(),ptrs[2*e+s.part],matrix.size());
            check(cudaStreamSynchronize(stream));
            write(matrix);
        }
        write(ref);
        f.close();
        std::filesystem::rename(path+".part",path);
        printf("CAPTURE file=%s type=%d part=%d rows=%d valid=%d/%d experts=%d k=%d n=%d\n",
               path.c_str(),s.type,s.part,s.rows,valid,s.active,s.experts,s.columns,s.width);
        saved[s.part]=true;
        if (saved[0] && saved[1]) armed=false;
    } catch (const std::exception &e) {
        armed=false;
        failure=e.what();
    }
}
}

int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    require(argc>=3,"gguf_lab NEW_DIRECTORY|- MODEL [options]");
    auto o=ds::parse(argc-1,argv+1);
    require(std::filesystem::path(o.path).extension()==".gguf" &&
            std::filesystem::path(o.draft).extension()==".gguf" &&
            !o.gpu && o.tp==1 && o.pp==1 && o.dp==1 && o.batch==1 && o.graph &&
            o.dspark>=2 && !o.confidence && o.capture.empty() &&
            !o.port && !o.history && o.prompt.empty() && !o.warm.empty() && !o.suite.empty() &&
            o.resident && o.repeat==1,"requires single GPU hybrid GGUF, --draft, --kvmem, adaptive DSpark, --warm and --suite");
    gguf_lab::prepare(argv[1]);
    auto startup=Clock::now();
    ds::Runtime rt(o);
    double init=seconds(startup);
    auto warm=ds::suite(rt,o.warm), suite=ds::suite(rt,o.suite);
    require(!warm.empty() && !suite.empty(),"empty warm or suite");
    gguf_lab::arm();
    for (auto &q:warm) rt.generate(q);
    auto n=gguf_lab::disarm();
    if (n!=2 && std::string(argv[1])!="-")
        fprintf(stderr,"CAPTURE MISS %d/2 streamed matrices; policy lab only\n",n);
    ds::freeze(rt);
    ds::memoryReport();
    const double ready=seconds(startup);
    printf("LAB READY init_s=%.3f warm_s=%.3f total_s=%.3f\n",init,ready-init,ready);
    std::vector<ds::Ids> baseline;
    std::string line;
    while (std::getline(std::cin,line) && line!="quit") {
        auto start=Clock::now();
        if (line=="reload" || line=="check") {
            require(!baseline.empty(),"run the stock policy first");
            reload();
            replayPolicy();
            if (line=="check") {
                printf("CHECK generation=%u total_ms=%.3f\n",generation,seconds(start)*1e3);
                continue;
            }
        } else require(line=="run","use run, check, reload or quit");
        double load=seconds(start);
        {
            std::lock_guard lock(policyLock);
            calls=shortened=0;
            recording=baseline.empty();
        }
        int changed=0,tokens=0;
        uint64_t draft=0,accepted=0;
        double dec=0, rounds=0, stepNs=0;
        for (size_t i=0;i<suite.size();++i) {
            auto &q=suite[i];
            auto r=rt.generate(q);
            require(!r.ids.empty() && !r.cached,"empty or cached response");
            printf("RESULT %s\n",r.report(q).dump().c_str());
            if (i==baseline.size()) baseline.push_back(r.ids);
            else if (baseline[i]!=r.ids) {
                auto pos=std::mismatch(baseline[i].begin(),baseline[i].end(),r.ids.begin(),r.ids.end());
                printf("DIFF sample=%zu first_token=%zu\n",i,size_t(pos.first-baseline[i].begin()));
                ++changed;
            }
            if (r.ids.size()>1) {
                tokens+=r.ids.size()-1;
                dec+=r.elapsed-r.first;
                rounds+=r.stats.steps;
                draft+=r.stats.draft;
                accepted+=r.stats.accepted;
                stepNs+=r.stats.targetNs+r.stats.draftNs;
            }
        }
        check(cudaDeviceSynchronize());
        ds::memoryReport();
        std::lock_guard lock(policyLock);
        recording=false;
        require(recorded && (!generation || calls),"suite did not exercise GGUF policy");
        printf("DONE generation=%u changed=%d/%zu calls=%u shortened=%u reload_ms=%.3f total_s=%.3f "
               "tokens=%d steps=%.0f accepted=%llu/%llu round_ms=%.3f tps=%.2f\n",
               generation,changed,suite.size(),calls,shortened,load*1e3,seconds(start),tokens,rounds,
               (unsigned long long)accepted,(unsigned long long)draft,
               rounds>0 ? stepNs*1e-6/rounds : 0,dec>0 ? tokens/dec : 0);
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"LAB ERROR %s\n",e.what());
    return 1;
} catch (...) {
    fprintf(stderr,"LAB ERROR engine failure\n");
    return 1;
}
