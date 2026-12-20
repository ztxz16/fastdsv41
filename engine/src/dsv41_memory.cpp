#include "dsv41_memory.h"
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <dlfcn.h>

namespace dsv41 {
namespace {
// Small objects are sharded by thread; return cross-thread frees to the
// issuing bucket. Large requests reuse coalesced ranges of the same arena.
struct alignas(64) Bin {
    std::atomic_flag lock=ATOMIC_FLAG_INIT;
    void *free=nullptr;
    uint8_t *next=nullptr;
    size_t remaining=0;
    size_t extent=0;
    void acquire() noexcept {
        while (lock.test_and_set(std::memory_order_acquire)) __builtin_ia32_pause();
    }
    void release() noexcept { lock.clear(std::memory_order_release); }
};
struct Header { uintptr_t tag; void *block; };
constexpr size_t shards=128, slab=64*1024;
std::atomic<unsigned> nextShard{0};
std::atomic<bool> frozen{false};
std::atomic<size_t> used{0};
size_t limit=0;
uint8_t *base=nullptr;
Bin bins[17][shards];
// Fixed metadata at the start of a FREE span. Allocated large blocks put
// their extent and base address in the normal header instead.
struct Span { size_t bytes; Span* next; };
Bin spanLock;
Span* available=nullptr;
void* takeSpan(size_t size) {
    spanLock.acquire();
    auto **prev=&available;
    while (*prev && (*prev)->bytes<size) prev=&(*prev)->next;
    void *p;
    if(*prev) {
        auto *s=*prev;
        if(s->bytes==size) { *prev=s->next; p=s; }
        else { s->bytes-=size; p=reinterpret_cast<uint8_t*>(s)+s->bytes; }
    } else {
        size_t pos=used.fetch_add(size,std::memory_order_relaxed);
        if(pos>limit || size>limit-pos) {
            spanLock.release();
            deny("host arena exhausted",size,__builtin_return_address(0));
        }
        p=base+pos;
    }
    spanLock.release();
    return p;
}
void dropSpan(void *p,size_t n) {
    spanLock.acquire();
    auto **prev=&available;
    Span *left=nullptr;
    while(*prev && uintptr_t(*prev)<uintptr_t(p)){left=*prev;prev=&left->next;}
    auto *right=*prev;
    if(right && static_cast<uint8_t*>(p)+n==reinterpret_cast<uint8_t*>(right)) {
        n+=right->bytes;
        right=right->next;
    }
    if(left && reinterpret_cast<uint8_t*>(left)+left->bytes==p) {
        left->bytes+=n;left->next=right;
    } else *prev=new(p)Span{n,right};
    spanLock.release();
}
void *take(size_t n,size_t alignment) {
    if (!n) n=1;
    if (!frozen.load(std::memory_order_acquire)) {
        void *p=nullptr;
        if (alignment<=alignof(std::max_align_t)) p=std::malloc(n);
        else if (posix_memalign(&p,alignment,n)) p=nullptr;
        if (!p) throw std::bad_alloc();
        return p;
    }
    if (n>limit || !alignment || (alignment&(alignment-1)) || alignment>limit)
        deny("invalid size",n,__builtin_return_address(0));
    const size_t bytes=n+sizeof(Header)+(alignment>alignof(std::max_align_t)?alignment-1:0);
    unsigned shift=64-__builtin_clzll(bytes-1);
    if (shift>16) {
        const size_t extent=(bytes+slab-1)&~(slab-1);
        void *p=takeSpan(extent);
        auto address=(uintptr_t(p)+sizeof(Header)+alignment-1)&~(alignment-1);
        new(reinterpret_cast<void*>(address-sizeof(Header))) Header{extent|1,p};
        return reinterpret_cast<void*>(address);
    }
    size_t size=size_t(1)<<shift;
    static thread_local const unsigned lane=nextShard.fetch_add(1,std::memory_order_relaxed)%shards;
    Bin& b=bins[shift][size<=4096?lane:0];
    b.acquire();
    void *p=b.free;
    if(p) b.free=*static_cast<void**>(p);
    else {
        if (b.remaining<size) {
            b.extent=size;
            b.remaining=slab;
            b.next=static_cast<uint8_t*>(takeSpan(slab));
        }
        p=b.next;
        b.next+=size;
        b.remaining-=size;
    }
    b.release();
    auto address=(reinterpret_cast<uintptr_t>(p)+sizeof(Header)+alignment-1)&~(alignment-1);
    new (reinterpret_cast<void*>(address-sizeof(Header))) Header{uintptr_t(&b),p};
    return reinterpret_cast<void*>(address);
}
void drop(void *p) noexcept {
    if (!p) return;
    if (!frozen.load(std::memory_order_acquire) ||
        reinterpret_cast<uintptr_t>(p)-reinterpret_cast<uintptr_t>(base)>=limit) {
        std::free(p); return;
    }
    auto *h=reinterpret_cast<Header*>(static_cast<uint8_t*>(p)-sizeof(Header));
    if(h->tag&1) { dropSpan(h->block,h->tag-1);return; }
    auto *b=reinterpret_cast<Bin*>(h->tag);
    auto *block=static_cast<void**>(h->block);
    b->acquire();
    *block=b->free;
    b->free=block;
    b->release();
}
}
// Internal bridge for the executable's ELF allocator adapters. Never exposed
// as a fallback from wrapped project calls.
void *pooled(size_t bytes, size_t alignment) noexcept { return take(bytes,alignment); }
void returnPooled(void *p) noexcept { drop(p); }
bool owns(const void *p) noexcept { return uintptr_t(p)-uintptr_t(base)<limit; }
size_t poolBytes(void *p) noexcept {
    const Header& h=*(reinterpret_cast<const Header*>(p)-1);
    size_t extent=h.tag&1?h.tag-1:reinterpret_cast<Bin*>(h.tag)->extent;
    return extent-(uintptr_t(p)-uintptr_t(h.block));
}
void reserveHost(size_t bytes) {
    if (base || bytes<slab || bytes>(1ull<<41)) throw std::invalid_argument("host reserve size");
    auto *p=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    if (p==MAP_FAILED) throw std::bad_alloc();
    madvise(p,bytes,MADV_HUGEPAGE);
    memset(p,0,bytes);
    base=static_cast<uint8_t*>(p);
    limit=bytes;
}
void seal() {
    if (!base) throw std::logic_error("host memory not reserved");
    frozen.store(true,std::memory_order_release);
}
bool sealed() noexcept { return frozen.load(std::memory_order_acquire); }
size_t committed() noexcept { return used.load(std::memory_order_relaxed); }
size_t capacity() noexcept { return limit; }
[[noreturn]] void deny(const char *which,size_t n,void *caller) noexcept {
    // No exceptions, stack unwinding or stream allocations on a rejected request.
    auto put=[](const char *s){ (void)!write(STDERR_FILENO,s,strlen(s)); };
    auto hex=[&](uintptr_t v){
        char x[]="0x0000000000000000";
        for(int i=17;i>=2;--i){x[i]="0123456789abcdef"[v&15];v>>=4;}
        put(x);
    };
    put("FROZEN: "); put(which); put(" bytes="); hex(n); put(" pc="); hex(uintptr_t(caller));
    Dl_info info{};
    if(dladdr(caller,&info)) {
        put(" ");put(info.dli_fname);put("+");
        hex(uintptr_t(caller)-uintptr_t(info.dli_fbase));
    }
    put("\n");
    _exit(86);
}
}
void* operator new(size_t n){return dsv41::take(n,alignof(std::max_align_t));}
void* operator new[](size_t n){return ::operator new(n);}
void* operator new(size_t n,std::align_val_t a){return dsv41::take(n,size_t(a));}
void* operator new[](size_t n,std::align_val_t a){return ::operator new(n,a);}
void operator delete(void *p) noexcept { dsv41::drop(p); }
void operator delete[](void *p) noexcept { dsv41::drop(p); }
void operator delete(void *p,size_t) noexcept { dsv41::drop(p); }
void operator delete[](void *p,size_t) noexcept { dsv41::drop(p); }
void operator delete(void *p,std::align_val_t) noexcept { dsv41::drop(p); }
void operator delete[](void *p,std::align_val_t) noexcept { dsv41::drop(p); }
void operator delete(void *p,size_t,std::align_val_t) noexcept { dsv41::drop(p); }
void operator delete[](void *p,size_t,std::align_val_t) noexcept { dsv41::drop(p); }

// --wrap affects direct references from our objects only; CUDA runtime and
// driver internals are external DSOs. Permit release of pre-warmup memory.
#define GUARD(name,n) if(dsv41::sealed()) dsv41::deny(#name,n,__builtin_return_address(0))
extern "C" {
void *__real_malloc(size_t);
void *__real_calloc(size_t,size_t);
void *__real_realloc(void*,size_t);
void *__real_aligned_alloc(size_t,size_t);
int __real_posix_memalign(void**,size_t,size_t);
void *__real_mmap(void*,size_t,int,int,int,off_t);
char *__real_strdup(const char*);
void *__wrap_malloc(size_t n){GUARD(malloc,n); return __real_malloc(n);}
void *__wrap_calloc(size_t m,size_t n){GUARD(calloc,m*n); return __real_calloc(m,n);}
void *__wrap_realloc(void *p,size_t n){GUARD(realloc,n);return __real_realloc(p,n);}
void *__wrap_aligned_alloc(size_t a,size_t n){GUARD(aligned_alloc,n);return __real_aligned_alloc(a,n);}
int __wrap_posix_memalign(void **p,size_t a,size_t n){GUARD(posix_memalign,n);return __real_posix_memalign(p,a,n);}
void *__wrap_mmap(void*p,size_t n,int a,int b,int fd,off_t o){GUARD(mmap,n);return __real_mmap(p,n,a,b,fd,o);}
char *__wrap_strdup(const char *s){GUARD(strdup,0);return __real_strdup(s);}
}
