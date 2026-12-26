#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-prefill-workspace.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace fastllm {
namespace {
struct WorkspaceBackend {
    static constexpr const char *name = "Fastllm";
    static constexpr auto capacityFailure = FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE;
    static constexpr auto GetDevice = FastllmCudaGetDevice;
    static constexpr auto SetDevice = FastllmCudaSetDevice;
    static constexpr auto TryDirectMalloc = FastllmCudaTryDirectMalloc;
    static constexpr auto DirectMalloc = FastllmCudaDirectMalloc;
    static constexpr auto EventSynchronize = FastllmCudaEventSynchronize;
    static constexpr auto EventDestroy = FastllmCudaEventDestroy;
    static constexpr auto DirectFree = FastllmCudaDirectFree;
    static constexpr auto EventComplete = FastllmCudaEventComplete;
    static constexpr auto CurrentThreadStreamWaitEvent = FastllmCudaCurrentThreadStreamWaitEvent;
    static constexpr auto EventCreate = FastllmCudaEventCreate;
    static constexpr auto EventRecordCurrentThread = FastllmCudaEventRecordCurrentThread;
    static constexpr auto EventRecord = FastllmCudaEventRecord;
    static constexpr auto StreamSynchronize = FastllmCudaStreamSynchronize;
    static constexpr auto synchronize = ForceDeviceSync;
    static bool profile() { return GetFastllmEnv().printProfile; }
    // DSV41 permits recycling the already charged reservation after seal.
    static void check(size_t) {}
};
}
#include <fastllm_runtime/memory/workspace.inc>

size_t CudaReservationCapacity(int device) {
    const auto owner = FindCudaReservation(device);
    return owner ? owner->Capacity() : 0;
}

} // namespace fastllm
