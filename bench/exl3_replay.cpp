// Run one captured EXL3 MoE verifier layer against the production implementations.
// The fixture, not a second pass through the candidate, is the oracle.
#include "exl3_fixture.h"
#include "devices/numas/numasdevice.h"
#include "devices/numas/numas.h"
#include "exl3.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace fastllm { NumaConfig *GetNumaConfig(); }

namespace {
using namespace fastllm;
using Clock = std::chrono::steady_clock;
using dsv41::Exl3Fixture;
void require(bool ok,const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
void check(cudaError_t err) { require(err==cudaSuccess,cudaGetErrorString(err)); }
template<class T> void read(std::ifstream &f, T *p, size_t count) {
    require(bool(f.read(reinterpret_cast<char *>(p),count*sizeof(T))),"short fixture");
}
struct Device {
    std::vector<void*> owned;
    ~Device() { for (auto *p:owned) cudaFree(p); }
    template<class T> T *make(size_t count,const T *data=nullptr) {
        T *p=nullptr;
        check(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)));
        owned.push_back(p);
        if (data) check(cudaMemcpy(p,data,count*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
};
struct Layer {
    Exl3Fixture h{};
    std::vector<uint16_t> input;
    std::vector<int> ids, owners;
    std::vector<float> scores, reference;
    std::vector<uint8_t> records;
    explicit Layer(const char *path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto bytes=f.tellg();
        f.seekg(0);
        read(f,&h,1);
        require(h.valid() && std::streamoff(h.size())==bytes,"wrong fixture header or size");
        int n=h.routes();
        input.resize(h.rows*h.hidden);
        ids.resize(n); owners.resize(n); scores.resize(n);
        reference.resize(n*h.hidden);
        read(f,input.data(),input.size());
        read(f,ids.data(),n);
        read(f,owners.data(),n);
        read(f,scores.data(),n);
        read(f,reference.data(),reference.size());
        int counts[3]={};
        for (int i=0;i<n;++i) {
            require(ids[i]>=0 && ids[i]<h.count && owners[i]>=0 && owners[i]<=2 &&
                    std::isfinite(scores[i]),"bad route");
            ++counts[owners[i]];
        }
        for (float x:reference) require(std::isfinite(x),"bad reference");
        records.resize(h.count*h.record());
        read(f,records.data(),records.size());
        printf("rows=%d topk=%d unique=%d bits=%.1f/%.1f cpu=%d resident=%d staged=%d\n",
               h.rows,h.topk,h.count,h.gate*.5,h.down*.5,counts[0],counts[1],counts[2]);
    }
    void compare(const std::vector<float> &out,bool cpu) const {
        int matches=0;
        for (size_t i=0;i<out.size();++i) {
            if ((owners[i/h.hidden]==h.cpu)!=cpu) continue;
            if (std::memcmp(&reference[i],&out[i],4)) {
                fprintf(stderr,"mismatch route=%zu col=%zu: %.9g != %.9g\n",i/h.hidden,i%h.hidden,out[i],reference[i]);
                throw std::runtime_error("candidate differs from recorded output");
            }
            ++matches;
        }
        printf("%s MATCH elements=%d ",cpu?"CPU":"GPU",matches);
    }
    void gpu(int reps) const {
        Device d;
        const int n=h.routes();
        auto *x=d.make(input.size(),input.data());
        Data a(BFLOAT16,{h.rows,h.hidden},CUDA,x);
        auto *raw=d.make(records.size(),records.data());
        auto *s=d.make(n,scores.data());
        auto *out=d.make<float>(reference.size());
        int *slots[2]={}, *map[2]={};
        for (int j=0;j<2;++j) {
            std::vector<int> chosen, routes;
            for (int i=0;i<n;++i) if (owners[i]==j+1) {
                chosen.push_back(ids[i]);
                routes.push_back(i);
            }
            if (routes.empty()) continue;
            chosen.resize(n,-1);
            routes.resize(n,-1);
            slots[j]=d.make(n,chosen.data());
            map[j]=d.make(n,routes.data());
        }
        auto run=[&]{
            for (int j=0;j<2;++j) if (slots[j])
                require(FastllmCudaExl3Cache(a,raw,slots[j],nullptr,h.record(),2*h.part(h.gate),
                    h.mid,h.gate,h.down,s,h.topk,h.limit,out,j,map[j],n,true),"GPU launch rejected");
        };
        std::vector<float> result(reference.size());
        check(cudaMemset(out,0xff,result.size()*4));
        run();
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
        compare(result,false);
        cudaEvent_t start,end;
        check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
        for (int i=0;i<5;++i) run();
        check(cudaEventRecord(start,cudaStreamPerThread));
        for (int i=0;i<reps;++i) run();
        check(cudaEventRecord(end,cudaStreamPerThread));
        check(cudaEventSynchronize(end));
        float ms=0;
        check(cudaEventElapsedTime(&ms,start,end));
        check(cudaEventDestroy(start)); check(cudaEventDestroy(end));
        printf("serial_mean_us=%.2f\n",1000*ms/reps);
        check(cudaMemcpy(result.data(),out,result.size()*4,cudaMemcpyDeviceToHost));
        compare(result,false); puts("after timing");
    }
    void cpu(int threads,int reps) {
        SetThreads(threads);
        const int nodes=GetNumaConfig()->numaCnt;
        require(nodes>0 && !(h.hidden%(128*nodes)) && !(h.mid%(128*nodes)),"unsupported NUMA shape");
        std::vector<Data*> weights(2+2*h.count);
        auto release=[](uint8_t *p) { free_aligned_numa(p,0); };
        std::vector<std::unique_ptr<uint8_t,decltype(release)>> buffers;
        buffers.reserve(weights.size()*nodes);
        std::vector<uint8_t> restored(h.record());
        std::vector<std::unique_ptr<Data>> ownersOfWeights;
        for (int i=2;i<int(weights.size());++i) {
            bool down=i&1;
            auto &p=ownersOfWeights.emplace_back(std::make_unique<Data>());
            weights[i]=p.get();
            p->dataType=EXL3;
            p->blockM=down?1:2;
            p->blockK=down?h.down:h.gate;
            p->Resize({down?h.hidden:2*h.mid,down?h.mid:h.hidden});
            p->isFake=true;
            p->cpuData=records.data()+size_t(i/2-1)*h.record()+(down?2*h.part(h.gate):0);
            for (int node=0;node<nodes;++node) {
                auto *buf=static_cast<uint8_t*>(allocate_aligned_numa(Exl3StorageBytes(*p)/nodes,node));
                require(buf,"NUMA allocation failed");
                buffers.emplace_back(buf,release);
                Exl3CopyRowShard(*p,buf,node,nodes);
                p->numasData.push_back(buf);
            }
            const auto *original=p->cpuData;
            p->cpuData=nullptr;
            Exl3CopyCanonical(*p,restored.data());
            require(!std::memcmp(original,restored.data(),Exl3StorageBytes(*p)),
                    "EXL3 shard round trip changed the packed weight");
        }
        auto gpu=ids;
        for (int i=0;i<h.routes();++i) if (owners[i]==h.cpu) gpu[i]=-1;
        std::vector<float> result(reference.size(),NAN);
        auto run=[&]{
            NumasMoeVerifyExpertsWithOverlap(input.data(),result.data(),h.rows,weights.data(),weights.size(),
                ids.data(),gpu.data(),scores.data(),h.topk,0,h.limit,true,32,{},nullptr,true);
        };
        run();
        compare(result,true);
        std::vector<double> samples(reps);
        for (auto &us:samples) {
            auto start=Clock::now();
            run();
            us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        }
        std::sort(samples.begin(),samples.end());
        printf("nodes=%d median_us=%.2f p90_us=%.2f\n",nodes,samples[reps/2],samples[reps*9/10]);
        compare(result,true); puts("after timing");
        for (auto &p:ownersOfWeights) p->numasData.clear();
    }
};
}
int main(int argc,char **argv) try {
    require(argc>=2 && argc<=5,"usage: exl3_replay FILE [both|gpu|cpu] [threads] [iterations]");
    std::string mode=argc>2?argv[2]:"both";
    int threads=argc>3?std::stoi(argv[3]):96, reps=argc>4?std::stoi(argv[4]):100;
    require(threads>0 && threads<=256 && reps>0 && reps<=100000 &&
            (mode=="both" || mode=="cpu" || mode=="gpu"),"invalid arguments");
    auto start=Clock::now();
    Layer layer(argv[1]);
    auto &o=layer.owners;
    int cpu=std::count(o.begin(),o.end(),Exl3Fixture::cpu);
    if (mode=="cpu" && !cpu) throw std::runtime_error("no CPU routes");
    if (mode=="gpu" && cpu==int(o.size())) throw std::runtime_error("no GPU routes");
    if (mode!="cpu" && cpu<int(o.size())) layer.gpu(reps);
    if (mode!="gpu" && cpu) layer.cpu(threads,reps);
    printf("replay_ms=%.2f\n",std::chrono::duration<double,std::milli>(Clock::now()-start).count());
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"replay: %s\n",e.what());
    return 1;
}
