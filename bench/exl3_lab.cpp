// A single synchronous local client. No reload entry point in fastdsv41.
#include "runtime.h"
#include "deepseekv41.h"
#include "exl3_step.h"
#include <sys/stat.h>
#include <atomic>
#include <cstdio>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using namespace lab;
using namespace fastllm;
using ds::Clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
void require(bool ok,const char *why) { if (!ok) throw std::runtime_error(why); }
void drainDevice() {
    auto e=cudaDeviceSynchronize();
    require(e==cudaSuccess,cudaGetErrorString(e));
}
std::atomic<const Step*> current{nullptr};
std::atomic<unsigned> windows{0}, linears{0}, cpuCalls{0}, plans{0};
unsigned version=0;
void load() {
    static void *handle=nullptr;
    const auto path=std::filesystem::read_symlink("/proc/self/exe").parent_path()/"exl3_step.so";
    struct stat file{};
    require(!stat(path.c_str(),&file) && S_ISREG(file.st_mode),"missing lab module");
    if (handle) {
        current.store(nullptr);
        require(!dlclose(handle) && !dlopen(path.c_str(),RTLD_NOW|RTLD_NOLOAD),
                "previous module retained; restart");
    }
    handle=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
    if (!handle) throw std::runtime_error(dlerror());
    auto entry=reinterpret_cast<decltype(&exl3_step_v1)>(dlsym(handle,"exl3_step_v1"));
    auto *p=entry ? entry() : nullptr;
    require(p && p->version==abi.version && p->bytes==abi.bytes && p->dataBytes==abi.dataBytes &&
            p->jobBytes==abi.jobBytes && p->schedulerBytes==abi.schedulerBytes &&
            p->windowBytes==abi.windowBytes && p->window && p->linear && p->cpu && p->plan,
            "wrong module ABI; rebuild lab and restart");
    windows=0; linears=0; cpuCalls=0; plans=0;
    current.store(p);
    ++version;
    printf("MODULE generation=%u inode=%llu bytes=%llu\n",version,
           (unsigned long long)file.st_ino,(unsigned long long)file.st_size);
}
}

// These four definitions replace the normal entry points only in this executable.
// Keep thread-local scratch here, not in a DSO with destructors on live workers.
bool FastllmExl3DirectWindow(const strata::kernels::exl3::WinArgs &a,int n,void *s) {
    ++windows;
    return current.load()->window(a,n,s);
}
bool FastllmExl3DirectLinear(const strata::kernels::exl3::MvJob *j,int n,int splits,int width,void *s) {
    ++linears;
    return current.load()->linear(j,n,splits,width,s);
}
namespace fastllm {
bool TryExl3Verify(AliveThreadPool &pool,const NumaConfig &config,Data **w,
        const std::vector<NumasMoeGroupedGemmExpert> &g,const std::vector<int> &r,
        const float *sc,int k,float limit,const float *x,float *rot,float *gate,
        float *a,float *down,float *y) {
    ++cpuCalls;
    return current.load()->cpu(pool,config,w,g,r,sc,k,limit,x,rot,gate,a,down,y);
}
bool PlanVerification(const MoeDecodeOverlapScheduler &cost,bool grouped,bool probe,
                      int experts,int routes,const int *ids,const int *resident,VerifyPlan &out) {
    static thread_local VerifyScratch scratch;
    ++plans;
    return current.load()->plan(cost,grouped,probe,experts,routes,ids,resident,out,scratch);
}

struct Exl3Lab {
    static int checkGraphs(DeepSeekV41Model &m) {
        int count=m.FullGraphCount();
        require(windows && linears && count==m.v41DsparkTokens+2,"incomplete EXL3 graph set");
        return count;
    }
    static void reload(DeepSeekV41Model &m) {
        const auto start=Clock::now();
        // Acquire both scheduler locks at an empty request boundary. Graph
        // destructors also drain the native MoE dispatchers and upload streams.
        std::scoped_lock lock(m.dictLocker,m.forwardLocker);
        {
            std::lock_guard<std::mutex> guard(m.responseContextDict.locker);
            require(m.responseContextDict.dicts.empty(),"reload requires an idle scheduler");
        }
        drainDevice();
        m.ReleaseRetiredStates();
        require(m.v41States.empty() && m.v41StatesByFirstKey.empty() &&
                !m.v41PendingRestoredState,"live model state");
        m.v41DsparkVerifier.reset();
        m.v41DsparkContextReady.reset();
        m.v41DsparkBatches.clear();
        m.v41DsparkFreeStates.clear();
        m.v41CudaGraphSlots.clear();
        drainDevice();
        auto release=seconds(start);
        load();
        auto loaded=seconds(start);
        m.WarmUpGraphs();
        drainDevice();
        printf("RELOAD generation=%u retire=%.3f module=%.3f capture=%.3f full_graphs=%d windows=%u linear=%u\n",
               version,release,loaded-release,seconds(start)-loaded,checkGraphs(m),windows.load(),linears.load());
    }
};
}

int main(int argc,char **argv) try {
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto o=ds::parse(argc,argv);
    require(!o.gpu && o.tp==1 && o.pp==1 && o.batch==1 && o.graph && o.dspark>=2 && o.policy=="auto" &&
            o.capture.empty() && !o.port && !o.history && o.prompt.empty() && !o.warm.empty() &&
            !o.suite.empty() && o.resident && o.repeat==1,
            "lab requires single-card hybrid KVMem, --dspark 2..7 --confidence auto --warm FILE --suite FILE, no history or server");
    require(!std::getenv("FASTLLM_DSV41_DUMP_DIR"),"cannot reload in dump mode");
    load();
    ds::Runtime rt(o);
    auto &model=dynamic_cast<DeepSeekV41Model &>(*rt.model);
    auto &weights=model.weight.weight;
    const auto it=weights.find("mtp.0.ffn.experts.0.w2.weight");
    require(it!=weights.end() && it->second.dataType==EXL3 && windows,"EXL3 only");
    Exl3Lab::checkGraphs(model);
    auto warm=ds::suite(rt,o.warm);
    auto suite=ds::suite(rt,o.suite);
    for (auto &q:warm) rt.generate(q);
    ds::freeze(rt);
    printf("LAB READY generation=%u windows=%u linear=%u\n",version,windows.load(),linears.load());
    std::vector<ds::Ids> baseline;
    std::string line;
    while (std::getline(std::cin,line) && line!="quit") {
        auto start=Clock::now();
        if (line=="reload") {
            require(!baseline.empty(),"run once before reloading");
            Exl3Lab::reload(model);
        }
        else require(line=="run","use run, reload or quit");
        auto cpu=cpuCalls.load(), plan=plans.load();
        int changed=0, tokens=0;
        double dec=0, rounds=0, stepNs=0;
        auto begin=Clock::now();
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
                stepNs+=r.stats.targetNs+r.stats.draftNs;
            }
        }
        drainDevice();
        ds::memoryReport();
        require(plans.load()>plan,"suite did not exercise EXL3 verification");
        printf("DONE generation=%u changed=%d/%zu cpu_calls=%u plans=%u test_s=%.3f total_s=%.3f round_ms=%.3f tps=%.2f\n",
                version,changed,suite.size(),cpuCalls.load()-cpu,plans.load()-plan,seconds(begin),seconds(start),
                rounds>0 ? stepNs*1e-6/rounds : 0,dec>0 ? tokens/dec : 0);
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"LAB ERROR %s\n",e.what());
    return 1;
} catch (...) {
    fprintf(stderr,"LAB ERROR engine failure; restart required\n");
    return 1;
}
