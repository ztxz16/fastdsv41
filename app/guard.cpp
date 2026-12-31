#include "runtime.h"
#include "dsv41_memory.h"
#include <sys/resource.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
extern "C" void DisableCudaMalloc();
namespace ds {
void freeze(Runtime& rt) {
#ifdef __GLIBC__
    // Loader and warmup arenas will not serve a sealed request.
    if (rt.o.exchangeBudget) malloc_trim(0);
#endif
    dsv41::reserveHost(size_t(rt.o.hostMB)<<20);
    const bool ggufPp = !rt.o.gpu && rt.o.isGguf() && rt.o.pp>1 && !rt.o.graph;
    for(int gpu=0;gpu<std::max(rt.o.tp,rt.o.pp);++gpu)
        dsv41::reserveDevice(gpu,size_t(rt.o.deviceMB)<<20,ggufPp);
    DisableCudaMalloc();
    extern void sealExternal();
    sealExternal();
    fprintf(stderr,"SEALED\n");
}
void memoryReport() {
    extern size_t externalRequests();
    rusage r{};
    getrusage(RUSAGE_SELF,&r);
    fprintf(stderr,"MEMORY host_slab_mib=%.2f/%zu external_pool_requests=%zu max_rss_mib=%.2f\n",dsv41::committed()/1048576.,
            dsv41::capacity()>>20,externalRequests(),r.ru_maxrss/1024.);
}
}
