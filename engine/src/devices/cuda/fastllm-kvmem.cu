#include "kvmem.h"
#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"

#include <fastllm_runtime/kv/tiered.cuh>

namespace fastllm {
namespace {
struct KvDevice {
    static constexpr auto current = FastllmCudaGetDevice;
    static constexpr auto select = FastllmCudaSetDevice;
};
}
#include <fastllm_runtime/kv/tiered_cache.inc>
}
