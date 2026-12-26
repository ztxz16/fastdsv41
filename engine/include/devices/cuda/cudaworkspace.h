#pragma once

#include <cstddef>
#include <functional>
#include <vector>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace fastllm {
#include <fastllm_runtime/memory/workspace_api.inc>

size_t CudaReservationCapacity(int device);
}
