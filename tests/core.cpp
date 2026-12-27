#include "dsv41_memory.h"
#include "dsv41_io.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <thread>
#include <vector>
#include <array>
#include <algorithm>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

static void reject(void (*fn)()) {
    auto pid=fork();
    assert(pid>=0);
    if(!pid) { dsv41::seal(); fn(); _exit(1); }
    int s=0;
    assert(waitpid(pid,&s,0)==pid && WIFEXITED(s) && WEXITSTATUS(s)==86);
}
int main() {
    char path[]="/tmp/fastdsv41-io.XXXXXX";
    int fd=mkstemp(path);
    assert(fd>=0);
    const size_t len=65*1024*1024+321;
    std::vector<uint8_t> input(len), copy(len+1,77);
    for(size_t j=0;j<len;++j) input[j]=uint8_t(j*251+j/511);
    assert(write(fd,input.data(),len)==ssize_t(len));
    // The reader may bypass the page cache for cold tables. Eviction
    // is advisory; a filesystem without direct I/O tests the fallback.
    assert(!fdatasync(fd));
    (void)posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
    close(fd);
    dsv41::readRange(path,93,copy.data()+1,len-93);
    assert(copy.front()==77 && copy[len-92]==77 && !memcmp(input.data()+93,copy.data()+1,len-93));
    std::fill(copy.begin(),copy.end(),77);
    dsv41::readTensor(path,93,copy.data()+1,len-93);
    assert(copy.front()==77 && copy[len-92]==77 && !memcmp(input.data()+93,copy.data()+1,len-93));
    // Reuse a reader across a misaligned scale plane, a large tiled
    // projection and a buffered tail. No neighbouring bytes may be copied.
    for (size_t count : {size_t(368640), size_t((9u<<20)+17), size_t(23)}) {
        const size_t pos = len - count;
        std::fill_n(copy.data(),count+2,77);
        dsv41::readTensor(path,pos,copy.data()+1,count);
        assert(copy[0]==77 && copy[count+1]==77 && !memcmp(input.data()+pos,copy.data()+1,count));
    }
    bool error=false;
    try { dsv41::readTensor(path,UINT64_MAX,copy.data(),1); } catch(...) { error=true; }
    assert(error);
    error=false;
    try { dsv41::readRange(path,2,copy.data(),len); } catch(...) { error=true; }
    assert(error);
    dsv41::LoadOptions cached;
    cached.cacheWeights=true;
    dsv41::configureLoad(cached);
    std::fill(copy.begin(),copy.end(),77);
    dsv41::readTensor(path,93,copy.data()+1,len-93);
    assert(copy.front()==77 && copy[len-92]==77 && !memcmp(input.data()+93,copy.data()+1,len-93));
    error=false;
    try { dsv41::readTensor(path,2,copy.data(),len); } catch(...) { error=true; }
    assert(error);
    unlink(path);
    dsv41::configureLoad({});
    dsv41::reserveHost(64u<<20);
    reject([] { void *(*volatile f)(size_t)=malloc; (void)f(1); });
    reject([] { void *volatile p=::operator new(128u<<20); (void)p; });
    dsv41::seal();
    // CLI and API use the same counters; no diagnostics or heap required.
    const auto before=dsv41::snapshot();
    dsv41::recordStep(9,2); // anchor-only
    dsv41::recordStep(8,3); dsv41::recordStep(7,1); dsv41::recordStep(6,0);
    dsv41::record(5,0);
    dsv41::record(3,2);
    dsv41::record(5,5);
    const auto after=dsv41::snapshot();
    assert(after.steps-before.steps==4 && after.targetNs-before.targetNs==30 &&
           after.draftNs-before.draftNs==6);
    assert(after.rounds-before.rounds==3 && after.draft-before.draft==13 &&
           after.accepted-before.accepted==7);

    for (uint64_t i=0; i<dsv41::stepCapacity+2; ++i) dsv41::recordStep(i,3*i);
    for (uint64_t i=2; i<dsv41::stepCapacity+2; ++i) {
        auto t=dsv41::stepTime(after.steps+i);
        assert(t.targetNs==i && t.draftNs==3*i);
    }

    auto *a=::operator new((2u<<20)-16);
    auto *b=::operator new((3u<<20)-16);
    auto *c=::operator new((1u<<20)-16);
    ::operator delete(b);
    ::operator delete(c);
    ::operator delete(a);
    auto water=dsv41::committed();
    void *volatile merged=::operator new((6u<<20)-16);
    assert(merged==a && dsv41::committed()==water);
    ::operator delete(merged);
    void *volatile large=::operator new(200001,std::align_val_t{8192});
    assert(!(uintptr_t(large)&8191));
    ::operator delete(large,std::align_val_t{8192});
    alignas(64) std::array<std::thread,8> workers;
    std::vector<std::vector<int>> out(8);
    for (size_t i=0;i<8;++i) workers[i]=std::thread([&,i] {
        for (int j=1;j<5000;++j) {
            std::vector<int> v(j,1234);
            assert(v.back()==1234);
            if (j==4999) out[i]=std::move(v);
        }
    });
    for(auto& t:workers)t.join();
    for(auto& v:out)assert(v.size()==4999 && v.back()==1234);
    void *p=::operator new(127,std::align_val_t{4096});
    assert(!(reinterpret_cast<uintptr_t>(p)&4095));
    ::operator delete(p,std::align_val_t{4096});
    auto used=dsv41::committed();
    for(int i=0;i<1000;i++) {
        void *volatile q=::operator new(127,std::align_val_t{4096});
        ::operator delete(q,std::align_val_t{4096});
    }
    assert(dsv41::committed()==used);
    puts("OK range, truncation, explicit malloc rejection, capacity, concurrency, alignment, reuse");
}
