#include "devices/numas/host_placement.h"
#include "devices/verify_plan.h"
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

using namespace fastllm;
int main() {
    const auto &t=host::topology();
    const int n=t.shards(96);
    assert(n>0 && t.nodes.size()==t.cpus.size() && n<=int(t.nodes.size()));
    assert(t.shards(1)==1);
#if defined(FLRT_PORTABLE_HOST)
    assert(n==1 && t.nodes.front()==-1);
#endif
    const auto aliases = host::moeDeviceMap({{"host",2},{"numa",1},{"cpu",3},{"cuda:1",4},{"disk",1}});
    assert(aliases.size()==3 && aliases.at("numa")==6 && aliases.at("cuda:1")==4 && aliases.at("disk")==1);
    assert(host::moeDeviceMap(aliases)==aliases);
    const host::Topology local{{-1},{{}}};
    assert(local.shards(80)==1 && local.nodeForCpu(0)==-1);
    host::Topology mock{{3,6,8,9},{{2,6},{3},{8},{9}}};
    assert(mock.shards(3)==2 && mock.shards(6)==4 && mock.shards(8)==4);
    assert(mock.nodeForCpu(2)==3 && mock.nodeForCpu(3)==6 && mock.nodeForCpu(0)==-1);
    host::NodeSet mask;
    assert(!mask.add(-1) && !mask.add(1024) && mask.add(65) && mask.has(65) && !mask.has(1));
    const auto page=host::pageSize();
    assert(page && !host::allocate(0));
    size_t stride=0,bytes=0;
    assert(!host::matrixSpan(SIZE_MAX,2,stride,bytes) && !host::matrixSpan(0,1,stride,bytes));
    assert(host::matrixSpan(page+37,n,stride,bytes) && stride==2*page);
    auto *base=static_cast<uint8_t*>(host::allocate(bytes));
    assert(base && uintptr_t(base)%page==0);
    std::vector<std::thread> threads;
    for (int i=0;i<n;++i) {
        auto *dst=base+stride*i;
        if (n>1) {
            host::NodeSet one;
            assert(one.add(t.nodes[i]));
#if defined(__linux__)
            assert(one.bind(dst,page+37));
#endif
        }
        threads.emplace_back([=] {
            uint8_t data[33],scales[]={114,128,135};
            for (int j=0;j<33;++j) data[j]=uint8_t(i+j);
            assert(host::PackHostBlock32Row(65,data,scales,dst)==135);
            assert(!std::memcmp(dst,data,16) && !std::memcmp(dst+17,data+16,16));
            assert(dst[16]==114 && dst[33]==128 && dst[34]==data[32] && dst[50]==135);
            for(int j=35;j<50;++j) assert(!dst[j]);
            dst[page+36]=uint8_t(20+i);
        });
    }
    for(auto &w:threads) w.join();
    for(int i=0;i<n;++i) assert(base[stride*i]==i && base[stride*i+page+36]==20+i);
    host::release(base,bytes);
    int ids[]={1,2,3,3},resident[]={2,-1,-1,-1},staged[4],gpu[4],experts[16],slots[16];
    VerifyPlan plan{staged,gpu,experts,slots};
    MoeDecodeOverlapScheduler cost;
    assert(PlanVerification(cost,true,false,4,4,ids,resident,plan));
    assert(plan.count==1 && plan.hits==1 && plan.misses==2 && plan.stagedRoutes==2 && experts[0]==3);
    std::printf("PASS host shards=%d page=%zu block32+routes\n",n,page);
}
