#include "dsv41_memory.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <malloc.h>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
namespace ds { void sealExternal(); size_t externalRequests(); }

int main(){
    // Simulate calls from an external shared library via public symbols.
    auto request=reinterpret_cast<decltype(&malloc)>(dlsym(RTLD_DEFAULT,"malloc"));
    auto grow=reinterpret_cast<decltype(&realloc)>(dlsym(RTLD_DEFAULT,"realloc"));
    auto zero=reinterpret_cast<decltype(&calloc)>(dlsym(RTLD_DEFAULT,"calloc"));
    auto align=reinterpret_cast<decltype(&posix_memalign)>(dlsym(RTLD_DEFAULT,"posix_memalign"));
    assert(request && grow && zero && align);
    void *p=request(32);
    memset(p,25,32);
    dsv41::reserveHost(64u<<20);
    ds::sealExternal();
    p=grow(p,4096);
    assert(dsv41::owns(p) && malloc_usable_size(p)>=4096 && static_cast<char*>(p)[31]==25);
    p=grow(p,200000);
    assert(malloc_usable_size(p)>=200000 && static_cast<char*>(p)[31]==25);
    free(p);
    auto q=static_cast<unsigned char*>(zero(45,16));
    for(size_t i=0;i<720;i++)assert(q[i]==0);
    free(q);
    assert(align(&p,8192,123)==0);
    assert(dsv41::owns(p) && !(size_t(p)&8191) && malloc_usable_size(p)>=123);
    std::thread t([=]{free(p);});
    t.join();
    assert(ds::externalRequests()>=4);
    // Embedded adapters must NOT bypass --wrap in project objects.
    pid_t child=fork();
    assert(child!=-1);
    if(child==0){void *volatile x=malloc(4);(void)x;_exit(1);}
    int status=0;
    assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==86);
}
