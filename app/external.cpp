// GNU/Linux executable only: serve public heap requests from dynamically
// linked libraries out of the same sealed host reservation. Project object
// files still use --wrap and must not call malloc even with free space.
#include "dsv41_memory.h"
#include <atomic>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <cstdint>
#include <dlfcn.h>
#include <malloc.h>

#ifndef __GLIBC__
#error fastdsv41 currently requires glibc
#endif

extern "C" {
void *__libc_malloc(size_t);
void *__libc_calloc(size_t,size_t);
void *__libc_realloc(void*,size_t);
void *__libc_memalign(size_t,size_t);
void __libc_free(void*);
}

namespace {
using Usable=size_t(*)(void*);
std::atomic<Usable> usable{nullptr};
std::atomic<bool> active{false};
std::atomic<size_t> count{0};
Usable resolve() noexcept {
    Usable fn=usable.load(std::memory_order_acquire);
    if(!fn) {
        fn=reinterpret_cast<Usable>(dlsym(RTLD_NEXT,"malloc_usable_size"));
        if(!fn)_Exit(86);
        usable.store(fn,std::memory_order_release);
    }
    return fn;
}
void *alloc(size_t n,size_t alignment=alignof(std::max_align_t)) noexcept {
    count.fetch_add(1,std::memory_order_relaxed);
    return dsv41::pooled(n,alignment);
}
bool live() noexcept { return active.load(std::memory_order_acquire); }
}

namespace ds {
void sealExternal() {
    resolve();
    dsv41::seal();
    active.store(true,std::memory_order_release);
}
size_t externalRequests(){return count.load(std::memory_order_relaxed);}
}
extern "C" {
void *malloc(size_t n) noexcept {
    return live()?alloc(n):__libc_malloc(n);
}
void *calloc(size_t n,size_t size) noexcept {
    if(!live())return __libc_calloc(n,size);
    size_t bytes;
    if(__builtin_mul_overflow(n,size,&bytes)){errno=ENOMEM;return nullptr;}
    return std::memset(alloc(bytes),0,bytes);
}
void free(void *p) noexcept {
    if(!p)return;
    if(live() && dsv41::owns(p))dsv41::returnPooled(p);
    else __libc_free(p);
}
size_t malloc_usable_size(void *p) noexcept {
    if(!p)return 0;
    return live() && dsv41::owns(p)?dsv41::poolBytes(p):resolve()(p);
}
void *realloc(void *p,size_t n) noexcept {
    if(!live())return __libc_realloc(p,n);
    if(!p)return alloc(n);
    if(!n){free(p);return nullptr;}
    size_t bytes=malloc_usable_size(p);
    if(n<=bytes)return p;
    void *q=alloc(n);
    std::memcpy(q,p,bytes);
    free(p);
    return q;
}
void *memalign(size_t a,size_t n) noexcept {
    if(!live())return __libc_memalign(a,n);
    if(!a || (a&(a-1))){errno=EINVAL;return nullptr;}
    return alloc(n,a);
}
void *aligned_alloc(size_t a,size_t n) noexcept { return memalign(a,n); }
int posix_memalign(void **p,size_t a,size_t n) noexcept {
    if(a<sizeof(void*) || (a&(a-1)))return EINVAL;
    auto q=memalign(a,n);
    if(!q)return ENOMEM;
    *p=q;
    return 0;
}
}
