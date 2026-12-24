#include <fastllm_runtime/memory/arena.h>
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
flrt::memory::HostArena<flrt::memory::Sizing::Slabs> arena;
std::atomic<bool> frozen{false};

void *take(size_t n, size_t alignment) {
    if (!n) n = 1;
    if (!sealed()) {
        void *p = nullptr;
        if (alignment <= alignof(std::max_align_t)) p = std::malloc(n);
        else if (posix_memalign(&p, alignment, n)) p = nullptr;
        if (!p) throw std::bad_alloc();
        return p;
    }
    if (void *p = arena.acquire(n, alignment)) return p;
    deny("host arena exhausted", n, __builtin_return_address(0));
}
void drop(void *p) noexcept {
    if (!p) return;
    if (sealed() && arena.owns(p)) arena.release(p);
    else std::free(p);
}
}
void *pooled(size_t bytes, size_t alignment) noexcept { return take(bytes, alignment); }
void returnPooled(void *p) noexcept { drop(p); }
bool owns(const void *p) noexcept { return arena.owns(p); }
size_t poolBytes(void *p) noexcept { return arena.usable(p); }
void reserveHost(size_t bytes) {
    if (arena.size() || bytes < 65536 || bytes > (1ull << 41)) throw std::invalid_argument("host reserve size");
    auto *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    madvise(p, bytes, MADV_HUGEPAGE);
    memset(p, 0, bytes);
    if (!arena.bind(p, bytes)) { munmap(p, bytes); throw std::bad_alloc(); }
}
void seal() {
    if (!arena.size()) throw std::logic_error("host memory not reserved");
    frozen.store(true, std::memory_order_release);
}
bool sealed() noexcept { return frozen.load(std::memory_order_acquire); }
size_t committed() noexcept { return arena.committed(); }
size_t capacity() noexcept { return arena.size(); }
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
