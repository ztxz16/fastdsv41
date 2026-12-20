// Shared tensor storage helpers; execution policies live in their own files.
#include "deepseekv41_execution.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <set>
#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#endif

namespace fastllm {
    // indexer 分数矩阵 [token, m] 在长上下文下会非常大（1M 上下文的 ratio-1 层每个 token
    // 有 1M 个候选，4096 token 的分块就是 16 GB）。按固定字节预算切 token 维，
    // 让峰值显存与上下文长度解耦。FASTLLM_DSV41_INDEX_SCORE_MB 可调（默认 128 MB）。
    int V41IndexScoreChunk(int segLen, int m) {
        if (segLen <= 1 || m <= 0) {
            return segLen;
        }
        static const int forced = [] {
            const char *value = std::getenv("FASTLLM_DSV41_INDEX_CHUNK");
            return value ? atoi(value) : 0;
        }();
        if (forced > 0) return std::min(segLen, forced);
        static const size_t budget = [] {
            const char *value = std::getenv("FASTLLM_DSV41_INDEX_SCORE_MB");
            const long mb = value ? atol(value) : 0;
            return size_t(mb > 0 ? mb : 128) * 1024 * 1024;
        }();
        // 分数矩阵之外，候选块打分与掩码另外约占 m / blockSize 的量级，留 1.5 倍余量
        const size_t perToken = (size_t)m * sizeof(float) * 3 / 2;
        const size_t chunk = budget / std::max<size_t>(perToken, 1);
        if (chunk >= (size_t)segLen) {
            return segLen;
        }
        int c = (int)std::max<size_t>(chunk, 1);
        if (c > 64) {
            c = (c / 64) * 64;
        }
        return c;
    }

    // 分配一个（可能是复制布局的）空张量
    void V41AllocLike(Data &dst, DataType type, const std::vector<int> &dims,
                      const Data &reference, const std::vector<int> &tpDevices) {
#ifdef USE_CUDA
        if (!tpDevices.empty() && reference.multiDeviceData &&
            reference.IsTensorParallelReplicated()) {
            // These outputs are fully overwritten on ordered TP streams.
            // Reuse capacity when the logical Top-K/candidate width changes.
            uint64_t required = 1;
            for (int dim : dims) required *= dim;
            // Generic TP operators may publish only the root device ID.
            // The replica map/local placements remain authoritative; rebuilding
            // valid replicas here would invalidate captured router operands.
            bool reuse = dst.multiDeviceData && dst.IsTensorParallelReplicated() &&
                !dst.isFake && dst.dataType == type &&
                dst.multiDeviceDatas.size() == tpDevices.size();
            if (reuse) {
                for (int device : tpDevices) {
                    auto it = dst.multiDeviceDatas.find(device);
                    if (it == dst.multiDeviceDatas.end() || !it->second ||
                        !it->second->cudaData || it->second->isFake ||
                        it->second->dataDevice != DataDevice::CUDA ||
                        it->second->dataDeviceIds.size() != 1 || it->second->dataDeviceIds[0] != device ||
                        it->second->dataType != type || it->second->expansionSize < required) {
                        reuse = false;
                        break;
                    }
                }
            }
            if (reuse) {
                for (int device : tpDevices) {
                    Data &local = *dst.multiDeviceDatas.at(device);
                    if (local.dims != dims) local.Resize(dims);
                }
                if (dst.dims != dims) V41SyncRootFromReplica(dst, tpDevices);
                return;
            }
            V41ResetMultiDevice(dst);
            dst.FreeSpace();
            dst.dataType = type;
            dst.UpdateUnitSize();
            dst.Resize(dims);
            dst.dataDevice = DataDevice::CUDA;
            dst.dataDeviceIds = tpDevices;
            PrepareMultiCudaReplicatedData(dst, tpDevices, false);
            const int oriDevice = FastllmCudaGetDevice();
            std::vector<int> capacityDims = dims;
            if (dims.size() == 3 && dims[0] == 1 && dims[1] == 1 && dims[2] > 0 &&
                (type == DataType::INT32 || type == DataType::INT8)) {
                int capacity = 64;
                while (capacity < dims[2] && capacity <= (1 << 29)) capacity *= 2;
                capacityDims[2] = std::max(capacity, dims[2]);
            }
            for (int device : tpDevices) {
                FastllmCudaSetDevice(device);
                Data &local = *dst.multiDeviceDatas.at(device);
                local.Resize(capacityDims);
                local.Allocate(false);
                if (capacityDims != dims) local.Resize(dims);
            }
            FastllmCudaSetDevice(oriDevice);
            V41SyncRootFromReplica(dst, tpDevices);
            return;
        }
#endif
        dst.dataType = type;
        dst.Resize(dims);
        dst.ToDevice(reference.dataDevice);
        dst.Allocate();
    }

    bool V41DraftEnvFlag(const char *name) {
        const char *value = std::getenv(name);
        if (value == nullptr || value[0] == '\0') {
            return false;
        }
        std::string v(value);
        std::transform(v.begin(), v.end(), v.begin(), ::tolower);
        return v == "1" || v == "on" || v == "true" || v == "yes";
    }

    int V41EnvInt(const char *name, int fallback) {
        const char *value = std::getenv(name);
        return value && *value ? std::atoi(value) : fallback;
    }

    bool V41EnvFlag(const char *name, bool defaultValue) {
        const char *v = std::getenv(name);
        return (v && *v) ? strcmp(v, "0") != 0 : defaultValue;
    }

    bool V41DeviceSpecUsesType(const std::string &spec, const std::string &type) {
        std::string normalized = spec;
        std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        return normalized == type || normalized.rfind(type + ":", 0) == 0;
    }

    bool V41DeviceMapUsesCuda(const std::map<std::string, int> &deviceMap) {
        for (const auto &it : deviceMap) {
            if (V41DeviceSpecUsesType(it.first, "cuda") ||
                V41DeviceSpecUsesType(it.first, "multicuda")) {
                return true;
            }
        }
        return false;
    }

    int V41DeviceMapCudaDeviceCount(const std::map<std::string, int> &deviceMap) {
        std::set<int> devices;
        for (const auto &it : deviceMap) {
            const std::string &spec = it.first;
            if (!V41DeviceSpecUsesType(spec, "cuda")) {
                continue;
            }
            size_t pos = spec.find(':');
            if (pos == std::string::npos) {
                devices.insert(0);
            } else {
                devices.insert(atoi(spec.c_str() + pos + 1));
            }
        }
        return (int)devices.size();
    }

#ifdef USE_CUDA
    void V41ResetMultiDevice(Data &data) {
        if (!data.multiDeviceData) {
            return;
        }
        for (auto &it : data.multiDeviceDatas) {
            delete it.second;
        }
        data.multiDeviceDatas.clear();
        data.multiDeviceData = false;
        data.ClearTensorParallelLayout();
    }

    void V41SyncRootFromReplica(Data &data, const std::vector<int> &devices) {
        if (!data.multiDeviceData || devices.empty()) {
            return;
        }
        auto it = data.multiDeviceDatas.find(devices[0]);
        if (it == data.multiDeviceDatas.end() || it->second == nullptr) {
            return;
        }
        Data *first = it->second;
        data.dataType = first->dataType;
        data.UpdateUnitSize();
        if (data.dims != first->dims) {
            data.Resize(first->dims);
        }
        data.expansionDims = first->expansionDims;
        data.strides = first->strides;
        data.expansionSize = first->expansionSize;
        data.expansionBytes = first->expansionBytes;
        data.dataDevice = DataDevice::CUDA;
        data.dataDeviceIds = devices;
        data.tpLayout = TP_LAYOUT_REPLICATED;
        data.tpAxis = -1;
        data.tpGlobalDims = data.dims;
    }

    static void V41CopyTensor(Data &dst, const Data &src, const std::vector<int> &devices) {
        if (devices.empty() || !src.multiDeviceData || !src.IsTensorParallelReplicated()) {
            dst.CopyFrom(src);
            return;
        }
        V41ResetMultiDevice(dst);
        dst.FreeSpace();
        dst.dataType = src.dataType;
        dst.UpdateUnitSize();
        dst.Resize(src.dims);
        dst.dataDevice = DataDevice::CUDA;
        dst.dataDeviceIds = devices;
        dst.multiDeviceData = true;
        const int oriDevice = FastllmCudaGetDevice();
        for (int device : devices) {
            auto it = src.multiDeviceDatas.find(device);
            AssertInFastLLM(it != src.multiDeviceDatas.end() && it->second != nullptr,
                            "DeepSeekV41: missing TP replica while copying a tensor.");
            FastllmCudaSetDevice(device);
            Data *local = new Data();
            local->CopyFrom(*it->second);
            local->dataDeviceIds = {device};
            dst.multiDeviceDatas[device] = local;
        }
        FastllmCudaSetDevice(oriDevice);
        dst.tpLayout = TP_LAYOUT_REPLICATED;
        dst.tpAxis = -1;
        dst.tpGlobalDims = dst.dims;
        V41SyncRootFromReplica(dst, devices);
    }

#endif
            void V41Assign(Data &dst, const Data &src, const std::vector<int> &tpDevices) {
                if (&dst == &src) return;
    #ifdef USE_CUDA
                if (dst.isFake && dst.isKVCache && dst.dataDevice == DataDevice::CUDA &&
                    !dst.multiDeviceData && !src.multiDeviceData) {
                    AssertInFastLLM(dst.dataType == src.dataType && src.GetBytes() <= dst.expansionBytes,
                        "DeepSeekV41 reserved tensor capacity/type mismatch");
                    dst.Resize(src.dims);
                    if (src.GetBytes()) {
                        if (src.dataDevice == DataDevice::CPU)
                            FastllmCudaCopyFromHostToDevice(dst.cudaData, src.cpuData, src.GetBytes());
                        else FastllmCudaCopyFromDeviceToDevice(dst.cudaData, src.cudaData, src.GetBytes());
                    }
                    return;
                }
                if (!tpDevices.empty() && src.multiDeviceData && src.IsTensorParallelReplicated()) {
                    V41CopyTensor(dst, src, tpDevices);
                    return;
                }
                // Prefix continuation can produce an ordinary tensor after a
                // replicated tail. CopyFrom does not own/reset TP replicas;
                // discard them before publishing the new single-owner value.
                if (dst.multiDeviceData) {
                    V41ResetMultiDevice(dst);
                    // A TP root can have shape metadata without a payload.
                    // Switching memory kinds must not copy that old root.
                    dst.ToDevice(src.dataDevice, src.dataDeviceIds, false);
                }
    #endif
                dst.CopyFrom(src);
            }

            void V41ReplicaToCpu(Data &dst, const Data &src, const std::vector<int> &tpDevices) {
    #ifdef USE_CUDA
                // A mixed placement can reuse GPU route staging as a host
                // destination. Drop its stale replicas before copying the
                // current producer into the CPU tensor.
                if (&dst != &src && dst.multiDeviceData) V41ResetMultiDevice(dst);
                // Preserve prefill's allocation / staging behavior. In particular,
                // retaining its large CPU buffers changes dynamic expert staging.
                // The optimization targets one activation vector during decode.
                if (!src.dims.empty() && src.Count(0) == (uint64_t)src.dims.back() &&
                    MultiCudaCopyReplicaToCpu(dst, src, tpDevices)) return;
                if (!tpDevices.empty() && src.multiDeviceData && src.IsTensorParallelReplicated()) {
                    for (int device : tpDevices) {
                        auto it = src.multiDeviceDatas.find(device);
                        if (it == src.multiDeviceDatas.end() || it->second == nullptr ||
                            it->second->cudaData == nullptr) {
                            continue;
                        }
                        const int oriDevice = FastllmCudaGetDevice();
                        FastllmCudaSetDevice(device);
                        dst.CopyFrom(*it->second);
                        dst.ToDevice(DataDevice::CPU);
                        FastllmCudaSetDevice(oriDevice);
                        return;
                    }
                }
    #endif
                dst.CopyFrom(src);
                dst.ToDevice(DataDevice::CPU);
            }

} // namespace fastllm
