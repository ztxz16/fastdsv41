#pragma once
#include <cstddef>
namespace dsv41 {
void reserveHost(size_t bytes);
void seal();
void *pooled(size_t bytes,size_t alignment) noexcept;
void returnPooled(void *) noexcept;
bool owns(const void *) noexcept;
size_t poolBytes(void *) noexcept;
bool sealed() noexcept;
size_t capacity() noexcept;
size_t committed() noexcept;
[[noreturn]] void deny(const char *which, size_t bytes, void *caller) noexcept;
void *moeStaging(size_t n);
bool isMoeStaging(const void *p);
bool moeCopy(void *dst,const void *src,size_t bytes,void *stream,bool upload);
void reserveTransfers(size_t outputBytes,int ranks,bool repackWarmup = false);
// Mapped mailboxes for graph construction. Uses the pre-reserved mapped
// host arena on graph rebuild after seal. Release via FastllmCudaHostFree.
void *mappedHost(size_t bytes);
size_t deviceHeadroom();
void reserveDevice(int rank, size_t bytes, bool ggufPp = false);
}
