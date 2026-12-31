#include <fastllm_runtime/paths.h>
#include "dsv41_graph_stats.h"
#include "dsv41_io.h"
//
// DeepSeek-V4.1 系列模型实现。架构说明见 include/models/deepseekv41.h。
//
// 本文件保留共享模型数学、注意力、KV 与 Graph 状态；MoE 执行策略独立于此：
//   * deepseekv41_gpu.cpp：GPU 专家执行；deepseekv41_hybrid.cpp：CPU/NUMA 混合执行。
//   * 注意力、Hyper-Connections、indexer 等在执行器选择的设备上运行（通常是 GPU）；
//   * 路由专家通过 MergeMOEBlock 交给 MoE 设备（cpu / numa / cuda）；
//   * Engram 哈希表以 FP8 + UE8M0 scale 常驻 CPU 内存或通过磁盘 Embedding 按行读取，
//     查表在 CPU 完成，后续 wkv 投影与门控在 GPU 完成。
//

#include "deepseekv41.h"
#include "devices/numas/host_placement.h"
#include "devices/cuda/deepseekv41-fusion.h"
#include "pd.h"
#include "deepseekv41_execution.h"
#ifdef USE_CUDA
#include "devices/cuda/fastllm-v41-full-decode.h"
#include "devices/cuda/fastllm-cuda-tiered.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "utils/cuda_chunked_prefill.h"
#include "devices/cuda/fastllm-moe-exchange.h"
#include "devices/cuda/fastllm-cuda-hybrid-output.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-mxfp4-marlin-tp.h"
#include "utils/hybrid_moe_routes.h"
#include "devices/cuda/deepseekv41-graph-backend.h"
#include "devices/cuda/cudaworkspace.h"
#include "devices/cuda/fastllm-cuda-v41-gguf.h"
#include "devices/cuda/fastllm-cuda-moe-prefill.h"
#include "moe_cache_config.h"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"
#include "devices/cuda/fastllm-cuda-dspark.h"
#endif
#include "utils/hybrid_moe.h"
#include "utils/hybrid_parallel.h"
#if defined(USE_NUMAS) && defined(__linux__)
#include "devices/numas/numasdevice.h"
#include <sched.h>
#endif
#include <optional>

#include "baseblock.h"
#include "executor.h"
#include "devices/cpu/deepseekv41-reference-math.h"
#include "devices/disk/diskdevice.h"
#include "devices/disk/disk-layer-window.h"
#include "deepseekv41-engram-prefetch.h"
#include "utils.h"
#include "json11.hpp"
#include "gguf.h"

#ifdef USE_CUDA
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-hybrid-prefill.h"
#include "dsv41_memory.h"
#include "devices/cuda/cudadevice.h"
#include "fastllm-v41-decode.cuh"
#include "devices/cuda/naive-n05-cuda.cuh"
#include "devices/cuda/fastllm-cuda-gguf-projections.h"
#include "devices/cuda/fastllm-cuda-linear-shared.h"
#include "devices/cuda/fastllm-append-only-cuda-rows.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "devices/cuda/fastllm-cuda-linear-output.h"
#include "devices/cuda/fastllm-v41-engram.h"
#include "deepseekv41-reference.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "parallel/cuda_runtime.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <system_error>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

#if !defined(_WIN32) && !defined(_WIN64)
#include <fcntl.h>
#include <pwd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fastllm {
    namespace {
        bool V41VerifyOwnerFfnEnabled() {
#ifdef USE_CUDA
            return CudaV41OwnerVerifyEnabled();
#else
            return false;
#endif
        }

        void V41ResizeScratchRows(std::vector<Data> &rows, size_t size) {
            // Data's copy constructor copies the root allocation, not the TP
            // replicas. Scratch contents are overwritten in this forward, so
            // discard them before vector growth can copy distributed roots.
            if (size > rows.capacity()) rows.clear();
            rows.resize(size);
        }
#ifdef USE_CUDA
        // A token slice of a dense [1, tokens, ...] activation is contiguous
        // on every TP rank. Borrow it for this forward instead of copying it.
        // The forward scope drains all ranks before releasing the parent.
        bool V41DecodeSliceView(Data &dst, const Data &src, int offset,
                                const std::vector<int> &devices, int rows = 1) {
            if (devices.empty() || !src.multiDeviceData || src.dims.size() < 3 || src.dims[0] != 1 ||
                offset < 0 || rows < 1 || rows > src.dims[1] - offset || src.tpAxis == 1 ||
                (!src.IsTensorParallelReplicated() && !src.IsTensorParallelSharded())) return false;
            auto sameSliceShape = [rows](const std::vector<int> &view, const std::vector<int> &full) {
                if (view.size() != full.size() || view.size() < 3 || view[1] != rows) return false;
                for (size_t axis = 0; axis < view.size(); ++axis)
                    if (axis != 1 && view[axis] != full[axis]) return false;
                return true;
            };
            bool cachedView = dst.multiDeviceData && dst.multiDeviceDatas.size() == devices.size() &&
                dst.dataDevice == DataDevice::CUDA && dst.dataType == src.dataType &&
                dst.dataDeviceIds == devices && dst.tpLayout == src.tpLayout && dst.tpAxis == src.tpAxis &&
                dst.tpRanges == src.tpRanges && sameSliceShape(dst.dims, src.dims) &&
                dst.tpGlobalDims == dst.dims;
            for (int device : devices) {
                auto found = src.multiDeviceDatas.find(device);
                if (found == src.multiDeviceDatas.end() || !found->second) return false;
                const Data &local = *found->second;
                if (!local.cudaData || local.dataDevice != DataDevice::CUDA || local.isKVCache ||
                    local.isGGUFData || local.dims.size() != src.dims.size() || local.dims[0] != 1 ||
                    local.dims[1] != src.dims[1] || local.strides.size() != local.dims.size() ||
                    (local.dataType != DataType::BFLOAT16 && local.dataType != DataType::FLOAT16 &&
                     local.dataType != DataType::FLOAT32 && local.dataType != DataType::INT32)) return false;
                uint64_t stride = 1;
                for (int axis = (int)local.dims.size() - 1; axis >= 0; --axis) {
                    if (local.strides[axis] != stride) return false;
                    stride *= local.dims[axis];
                }
                if (cachedView) {
                    auto previous = dst.multiDeviceDatas.find(device);
                    const Data *view = previous == dst.multiDeviceDatas.end() ? nullptr : previous->second;
                    cachedView = view && view->isFake && view->dataType == local.dataType &&
                        view->dataDevice == local.dataDevice && view->dataDeviceIds == local.dataDeviceIds &&
                        view->cudaData == (uint8_t*)local.cudaData + (size_t)offset * local.strides[1] * local.unitSize &&
                        sameSliceShape(view->dims, local.dims) && view->expansionSize == rows * local.strides[1];
                }
            }
            // Graph boundaries retain their allocations between layers and
            // tokens. A matching borrowed row needs no metadata reconstruction.
            if (cachedView) return true;
            bool reusable = dst.multiDeviceData && dst.multiDeviceDatas.size() == devices.size();
            for (int device : devices) {
                auto found = dst.multiDeviceDatas.find(device);
                reusable &= found != dst.multiDeviceDatas.end() && found->second && found->second->isFake;
            }
            if (!reusable) {
                V41ResetMultiDevice(dst);
                dst.FreeSpace();
            }
            dst.dataType = src.dataType;
            dst.UpdateUnitSize();
            auto dims = src.dims; dims[1] = rows;
            dst.Resize(dims);
            dst.dataDevice = DataDevice::CUDA;
            dst.dataDeviceIds = devices;
            dst.multiDeviceData = true;
            dst.tpLayout = src.tpLayout; dst.tpAxis = src.tpAxis;
            dst.tpGlobalDims = dims; dst.tpRanges = src.tpRanges;
            for (int device : devices) {
                const Data &source = *src.multiDeviceDatas.at(device);
                Data *&view = dst.multiDeviceDatas[device];
                if (!view) view = new Data();
                view->FakeFrom(source, (size_t)offset * source.strides[1] * source.unitSize);
                auto localDims = source.dims; localDims[1] = rows;
                view->expansionDims.clear();
                view->Resize(localDims);
                // TP validation checks the accessible capacity even for a
                // borrowed view. Publish only this slice, never the parent's
                // remaining capacity (which would permit overwriting siblings).
                view->expansionDims = localDims;
                view->expansionSize = view->Count(0);
                view->expansionBytes = view->GetBytes();
            }
            return true;
        }
#endif

        // ---------------- 配置读取 ----------------

        bool V41HasKey(const WeightMap &weight, const std::string &key) {
            return weight.dicts.find(key) != weight.dicts.end();
        }

        int V41DictInt(const WeightMap &weight, const std::string &key, int fallback) {
            auto it = weight.dicts.find(key);
            return it == weight.dicts.end() ? fallback : atoi(it->second.c_str());
        }

        float V41DictFloat(const WeightMap &weight, const std::string &key, float fallback) {
            auto it = weight.dicts.find(key);
            return it == weight.dicts.end() ? fallback : (float)atof(it->second.c_str());
        }

        std::vector<int64_t> V41DictInt64Array(const WeightMap &weight, const std::string &key) {
            std::vector<int64_t> ret;
            auto it = weight.dicts.find(key);
            if (it == weight.dicts.end()) {
                return ret;
            }
            std::string err;
            auto json = json11::Json::parse(it->second, err);
            if (!err.empty() || !json.is_array()) {
                return ret;
            }
            for (auto &item : json.array_items()) {
                ret.push_back((int64_t)item.number_value());
            }
            return ret;
        }

        std::vector<int> V41DictIntArray(const WeightMap &weight, const std::string &key) {
            std::vector<int> ret;
            for (int64_t v : V41DictInt64Array(weight, key)) {
                ret.push_back((int)v);
            }
            return ret;
        }

        bool V41Contains(const std::vector<int> &values, int v) {
            return std::find(values.begin(), values.end(), v) != values.end();
        }

        bool V41StartsWith(const std::string &s, const std::string &prefix) {
            return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
        }

        bool V41EndsWith(const std::string &s, const std::string &suffix) {
            return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        // ---------------- Engram 表的内存访问提示 ----------------
        // FASTLLM_DSV41_ENGRAM_MADVISE=random / hugepage / both（默认 off，行为不变）。
        //   random   ：对常驻表设置 MADV_RANDOM 提示。
        //   hugepage ：常驻模式下改用匿名 mmap + MADV_HUGEPAGE 分配 100 GB 的表，
        //              4 KB 页要 2500 万个 PTE，随机查表几乎每次都 TLB miss；
        //              顺带省掉 std::vector 的 100 GB 清零，加载也更快。

        struct V41EngramMadviseCfg {
            bool random = false;
            bool hugePage = false;
        };

        V41EngramMadviseCfg V41EngramMadvise() {
            V41EngramMadviseCfg cfg;
            const char *v = std::getenv("FASTLLM_DSV41_ENGRAM_MADVISE");
            if (v == nullptr || v[0] == '\0') {
                return cfg;
            }
            std::string s = v;
            cfg.random = s.find("random") != std::string::npos || s.find("both") != std::string::npos ||
                         s == "1" || s.find("all") != std::string::npos;
            cfg.hugePage = s.find("huge") != std::string::npos || s.find("both") != std::string::npos ||
                           s.find("all") != std::string::npos;
            return cfg;
        }

        void V41MadviseRandom(const void *ptr, uint64_t bytes) {
#if !defined(_WIN32) && !defined(_WIN64) && defined(MADV_RANDOM)
            if (ptr == nullptr || bytes == 0) {
                return;
            }
            long pageSize = sysconf(_SC_PAGESIZE);
            uintptr_t start = (uintptr_t)ptr / pageSize * pageSize;
            size_t len = (size_t)(bytes + ((uintptr_t)ptr - start));
            madvise((void*)start, len, MADV_RANDOM);
#endif
        }

        // 匿名大页分配：常驻表用它替代 std::vector，可以在填充之前打上 MADV_HUGEPAGE。
        bool V41AllocAnon(uint64_t bytes, bool hugePage, void *&mapping, size_t &mapLen, uint8_t *&ptr) {
#if defined(_WIN32) || defined(_WIN64)
            return false;
#else
            void *p = mmap(nullptr, (size_t)bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                return false;
            }
#ifdef MADV_HUGEPAGE
            if (hugePage) {
                madvise(p, (size_t)bytes, MADV_HUGEPAGE);
            }
#endif
            mapping = p;
            mapLen = (size_t)bytes;
            ptr = (uint8_t*)p;
            return true;
#endif
        }

        // ---------------- 算子封装 ----------------

        Executor &V41Executor() {
            return *((Executor*)GetExecutor());
        }

        bool V41DeviceMapUsesMultiCuda(const std::map<std::string, int> &deviceMap) {
            for (const auto &it : deviceMap) {
                if (V41DeviceSpecUsesType(it.first, "multicuda")) {
                    return true;
                }
            }
            return false;
        }

        // TP3 splits complete output groups in the generic multi-CUDA splitter.
        // Other rank counts keep their original equal-head requirement.
        bool V41CanShardAttention(int heads, int groups, int ranks) {
            if (ranks == 3) return heads == 64 && groups == 8;
            return ranks > 1 && heads > 0 && groups >= ranks &&
                   heads % groups == 0 && groups % ranks == 0;
        }

        // 从 deviceMap 的 key（如 "multicuda:0,1"）直接数出 TP rank 数。
        // InitParams 阶段执行器还没设置过 multicuda 设备表，只能这样拿。
        int V41MultiCudaRankCount(const std::map<std::string, int> &deviceMap) {
            for (const auto &it : deviceMap) {
                if (!V41DeviceSpecUsesType(it.first, "multicuda")) {
                    continue;
                }
                size_t pos = it.first.find(':');
                if (pos == std::string::npos) {
#ifdef USE_CUDA
                    return std::max(1, FastllmCudaGetDeviceCount());
#else
                    return 1;
#endif
                }
                int count = 0;
                std::string spec = it.first.substr(pos + 1);
                size_t start = 0;
                while (start <= spec.size()) {
                    size_t end = spec.find(',', start);
                    std::string item = spec.substr(start, end == std::string::npos ? std::string::npos : end - start);
                    if (!item.empty()) {
                        count++;
                    }
                    if (end == std::string::npos) {
                        break;
                    }
                    start = end + 1;
                }
                return std::max(1, count);
            }
            return 1;
        }

        // 返回当前生效的多卡设备列表；不是多卡张量并行时返回空
        std::vector<int> V41TpDevices(const std::map<std::string, int> &deviceMap) {
            std::vector<int> devices;
#ifdef USE_CUDA
            if (!V41DeviceMapUsesMultiCuda(deviceMap)) {
                return devices;
            }
            // FastllmGetMulticudaDeviceAndRatio 读的是"上一个跑过的 multicuda 算子"
            // 发布的全局设备表，前向开始时可能还没被写过；先按执行器里解析好的
            // deviceIds 取，取不到再退回全局表。
            devices = V41Executor().GetDeviceIds("multicuda");
            if (devices.size() <= 1) {
                std::map<int, int> ratios;
                devices.clear();
                FastllmGetMulticudaDeviceAndRatio(devices, ratios, true);
            }
            if (devices.size() <= 1) {
                devices.clear();
            }
#endif
            return devices;
        }

#ifdef USE_CUDA

        // Copy each host embedding just once, then gather all HC lanes on
        // device. Invalid IDs still go through the standard checked lookup.
        bool V41GatherHostEmbeddings(const Data &ids, Data &table, int rows, int hc, int width, Data &out,
                                     const std::vector<int> &devices) {
            const bool tp = !devices.empty();
            if (tp && (devices.size() != 2 || rows < 4096 ||
                       (out.multiDeviceData && (!out.IsTensorParallelReplicated() ||
                           out.dims != std::vector<int>{1, rows, hc, width} || out.dataDeviceIds != devices)))) return false;
            if (rows < 128 || hc <= 0 || width <= 0 || width > INT_MAX / 2 || rows > INT_MAX / hc ||
                ids.dataDevice != CPU || ids.dataType != FLOAT32 || !ids.cpuData || ids.Count(0) != rows ||
                table.dataDevice != CPU || !table.cpuData || table.isDiskWeight || table.multiDeviceData ||
                table.dataType != BFLOAT16 || table.dims.size() != 2 || table.isGGUFData ||
                table.dims[1] != width || table.dims[0] <= 0 || table.dims[0] > (1 << 24) ||
                table.strides.size() != 2 || table.strides[0] != width || table.strides[1] != 1 ||
                ids.strides.empty() || ids.strides.back() != 1 || (!tp && out.multiDeviceData) || out.isFake ||
                GetLowMemMode() || GetCudaEmbedding() || (!tp && V41Executor().GetFirstDeviceType() != "cuda") ||
                FastllmCudaGraphIsCapturingFast()) return false;

            const float *tokens = (const float *)ids.cpuData;
            std::vector<int> slot(table.dims[0], -1);
            std::vector<float> unique;
            Data index(INT32, {rows * hc});
            index.Allocate(false);
            for (int i = 0; i < rows; ++i) {
                const float id = tokens[i];
                if (!(id >= 0 && id < table.dims[0] && id == std::floor(id))) return false;
                int &pos = slot[int(id)];
                if (pos < 0) {
                    pos = int(unique.size());
                    unique.push_back(id);
                }
                std::fill_n((int *)index.cpuData + i * hc, hc, pos);
            }

            // Large dictionaries can need more scratch than the normal
            // embedding broadcast. Keep that path available for dense IDs.
            if (tp && unique.size() * 2 > size_t(rows)) return false;
            Data compact(FLOAT32, {1, int(unique.size())}, unique), values;
            EmbeddingDirect(compact, table, values);
            auto gather = [&](Data &dst, Data &src, Data &map) {
                dst.Allocate(false);
                // PickInput maps rows to grid.y, whose limit is 65535.
                for (int i = 0, n; i < rows * hc; i += n) {
                    n = std::min(65535, rows * hc - i);
                    FastllmCudaPickInput((uint8_t *)src.cudaData, (uint8_t *)dst.cudaData + size_t(i) * width * 2,
                                         n, width * 2, (int *)map.cudaData + i);
                }
            };
            out.dataType = BFLOAT16;
            out.UpdateUnitSize();
            out.Resize({1, rows, hc, width});
            if (tp) {
                // Never broadcast the expanded prompt. Copy the compact
                // BF16 dictionary and map, then gather into each HC lease.
                out.dataDevice = CUDA;
                out.dataDeviceIds = devices;
                PrepareMultiCudaReplicatedData(values, devices, true);
                PrepareMultiCudaReplicatedData(index, devices, true);
                PrepareMultiCudaReplicatedData(out, devices, false);
                AssertInFastLLM(MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
                    gather(*out.multiDeviceDatas.at(device), *values.multiDeviceDatas.at(device),
                           *index.multiDeviceDatas.at(device));
                }), "TP embedding dispatch failed");
                V41SyncRootFromReplica(out, devices);
            } else {
                const int device = FastllmCudaGetDevice();
                values.ToDevice(CUDA, {device}, true);
                index.ToDevice(CUDA, {device}, true);
                out.ToDevice(CUDA, {device}, false);
                gather(out, values, index);
            }
            return true;
        }

        // Some checkpoint BF16 weights are loaded as FP32 to protect router
        // and compressor precision. Use tensor cores only after an exact
        // round trip check. Accumulation, logits and scores stay in FP32.
        bool V41PrefillProjection(const Data &input, Data &weight, Data &output) {
#ifndef USE_ROCM
            if (input.dataType != BFLOAT16 || input.dataDevice != CUDA || !input.cudaData ||
                input.multiDeviceData || input.dims.empty() || input.dims.back() <= 0 ||
                input.Count(0) / input.dims.back() < 128 || output.multiDeviceData ||
                weight.dataType != FLOAT32 || weight.isFake || weight.multiDeviceData ||
                weight.dataDevice != CUDA || weight.dataDeviceIds != input.dataDeviceIds ||
                FastllmCudaRuntimeArch() < 80 || FastllmCudaGraphIsCapturingFast()) return false;
            auto *exact = FastllmCudaExactRouterBFloat16Weight(weight);
            return exact && FastllmCudaBFloat16LinearFloat32(input, *exact, output);
#else
            return false;
#endif
        }

        // 路由分数变换与专家选择在每张卡上各算一份：路由结果必须逐位一致，
        // 否则两张卡的共享专家 / all-reduce 会对不上。
        bool V41RouteScoreTransformTp(Data &logits, int mode, const std::vector<int> &devices) {
            if (devices.empty() || !logits.multiDeviceData ||
                !logits.IsTensorParallelReplicated()) {
                return FastllmCudaDeepSeekV4RouteScoreTransform(logits, mode);
            }
            std::vector<char> ok(devices.size(), 0);
            if (!MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                    auto it = logits.multiDeviceDatas.find(device);
                    if (it != logits.multiDeviceDatas.end() && it->second != nullptr) {
                        ok[rank] = FastllmCudaDeepSeekV4RouteScoreTransform(*it->second, mode);
                    }
                })) {
                return false;
            }
            return std::all_of(ok.begin(), ok.end(), [](char v) { return v != 0; });
        }
#endif

        std::vector<int> V41ReadTokenIds(const Data &inputIds) {
            Data cpuIds;
            const Data *src = &inputIds;
            if (inputIds.dataDevice != DataDevice::CPU) {
                cpuIds.CopyFrom(inputIds);
                cpuIds.ToDevice(DataDevice::CPU);
                src = &cpuIds;
            }
            std::vector<int> ret;
            uint64_t n = src->Count(0);
            for (uint64_t i = 0; i < n; i++) {
                if (src->dataType == DataType::FLOAT32) {
                    ret.push_back((int)(((const float*)src->cpuData)[i] + 1e-6));
                } else if (src->dataType == DataType::INT32) {
                    ret.push_back(((const int32_t*)src->cpuData)[i]);
                } else {
                    ErrorInFastLLM("DeepSeekV41: unsupported inputIds dtype.");
                }
            }
            return ret;
        }

        void V41RMSNormBF16(const Data &input, Data &weight, float eps, Data &output) {
#ifdef USE_CUDA
            if (V41ReferenceMathEnabled() && FastllmCudaV41ReferenceNorm(input,weight,eps,output)) return;
#endif
            RMSNorm(input, weight, eps, output);
            ToDataType(output, DataType::BFLOAT16);
        }

        void V41HcMix(const Data &input, Data &hcFn, Data &hcScale, Data &hcBase,
                      int hcMult, int sinkhornIters, float eps, float normEps,
                      Data &pre, Data &post, Data &comb) {
#ifdef USE_CUDA
            if (TryCudaV41PrefillHcMixTp(input, hcFn, hcScale, hcBase, hcMult,
                                 sinkhornIters, eps, normEps, pre, post, comb)) return;
#endif
            V41Executor().Run("DeepSeekV41HcMix", {
                {"input", (Data*)&input}, {"hcFn", &hcFn}, {"hcScale", &hcScale}, {"hcBase", &hcBase},
                {"pre", &pre}, {"post", &post}, {"comb", &comb}
            }, {{"eps", eps}, {"normEps", normEps}}, {{"hcMult", hcMult}, {"sinkhornIters", sinkhornIters}});
        }

        void V41HcPost(Data &input, Data &residual, Data &post, Data &comb, Data &output) {
            V41Executor().Run("DeepSeekV41HcPost", {{"input", &input}, {"residual", &residual},
                {"post", &post}, {"comb", &comb}, {"output", &output}}, {}, {});
        }

        void V41HcApplyPre(const Data &input, const Data &pre, Data &output) {
            V41Executor().Run("DeepSeekV41HcApplyPre", {
                {"input", (Data*)&input}, {"pre", (Data*)&pre}, {"output", &output}
            }, {}, {});
        }

        // 子层入口的「HcApplyPre -> RMSNorm」：中间张量只被紧接着的 RMSNorm 读一次，
        // 单卡 CUDA 上用融合 kernel 一次算完（结果逐 bit 相同）；其余情况退回两步。
        void V41HcApplyPreNorm(const Data &input, const Data &pre, Data &normWeight, float eps,
                               Data &tmp, Data &output) {
#ifdef USE_CUDA
            if (TryCudaV41HcApplyPreNorm(input, pre, normWeight, eps, output)) return;
#endif
            V41HcApplyPre(input, pre, tmp);
            V41RMSNormBF16(tmp, normWeight, eps, output);
        }

        bool V41HcMixPreNorm(const Data &input, const Data &previousPre, Data &fn, Data &scale,
                             Data &base, Data &normWeight, int hcMult, int iters, float mixEps,
                             float normEps, Data &pre, Data &post, Data &comb, Data &tmp, Data &output,
                             Data *quantizedOutput, bool decodeGraph) {
#ifdef USE_CUDA
            if (TryCudaV41HcMixPreNorm(input, previousPre, fn, scale, base, normWeight, hcMult, iters,
                    mixEps, normEps, pre, post, comb, output, quantizedOutput, decodeGraph))
                return quantizedOutput != nullptr;
#endif
            V41HcMix(input, fn, scale, base, hcMult, iters, mixEps, normEps, pre, post, comb);
            V41HcApplyPreNorm(input, previousPre, normWeight, normEps, tmp, output);
            return false;
        }

        void V41EngramApply(Data &hidden, const Data &kv, Data &qWeight, Data &kWeight,
                            const Data *mask, float eps) {
            DataDict datas = {
                {"hidden", &hidden}, {"kv", (Data*)&kv}, {"qWeight", &qWeight}, {"kWeight", &kWeight}
            };
            if (mask != nullptr) {
                datas["mask"] = (Data*)mask;
            }
            V41Executor().Run("DeepSeekV41EngramApply", datas, {{"eps", eps}}, {});
        }

        void V41RotaryQuant(Data &x, const V41RopeParams &rope, int startPos, int posStep,
                            bool inverse, int quantMode, int quantBlock, int quantDim = -1) {
            static const bool disableFakeQuant = V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
            if (disableFakeQuant) {
                quantMode = 0;
            }
            IntDict ints = {
                {"ropeDim", rope.ropeDim}, {"startPos", startPos}, {"posStep", posStep},
                {"inverse", inverse ? 1 : 0}, {"originalSeqLen", rope.originalSeqLen},
                {"betaFast", rope.betaFast}, {"betaSlow", rope.betaSlow},
                {"quantMode", quantMode}, {"quantBlock", quantBlock}
            };
            if (quantDim > 0) {
                ints["quantDim"] = quantDim;
            }
            V41Executor().Run("DeepSeekV41RotaryQuant", {{"input", &x}},
                              {{"ropeBase", rope.base}, {"ropeFactor", rope.factor}}, ints);
        }

        void V41Compress(const Data &kv, const Data *score, Data &normWeight, int ratio, float normEps, Data &output) {
            DataDict datas = {{"kv", (Data*)&kv}, {"normWeight", &normWeight}, {"output", &output}};
            if (score != nullptr) {
                datas["score"] = (Data*)score;
            }
            V41Executor().Run("DeepSeekV41Compress", datas, {{"normEps", normEps}}, {{"compressRatio", ratio}});
        }

        void V41IndexerScore(const Data &q, const Data &weights, const Data &k, int ratio, int startPos,
                             Data &output, bool nativeFp4) {
            static const bool disableFakeQuant = V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
            V41Executor().Run("DeepSeekV41IndexerScore", {
                {"q", (Data*)&q}, {"weights", (Data*)&weights}, {"k", (Data*)&k}, {"output", &output}
            }, {}, {{"compressRatio", ratio}, {"startPos", startPos}, {"fp4Query", nativeFp4 && !disableFakeQuant}});
        }

        void V41CandidateBlocks(const Data &score, int blockSize, int topkBlocks, int ratio, int startPos, Data &output) {
            V41Executor().Run("DeepSeekV41CandidateBlocks", {
                {"score", (Data*)&score}, {"output", &output}
            }, {}, {{"blockSize", blockSize}, {"topkBlocks", topkBlocks},
                    {"compressRatio", ratio}, {"startPos", startPos}});
        }

        void V41IndexerTopK(const Data &score, const Data *candidates, int topK, int ratio, int startPos,
                            int blockSize, Data &output) {
            DataDict datas = {{"score", (Data*)&score}, {"output", &output}};
            if (candidates != nullptr) {
                datas["candidates"] = (Data*)candidates;
            }
            V41Executor().Run("DeepSeekV41IndexerTopK", datas, {},
                              {{"topK", topK}, {"compressRatio", ratio}, {"startPos", startPos},
                               {"blockSize", blockSize}});
        }

        void V41SparseAttention(const Data &q, const Data &chunkKV, const Data *ringKV,
                                const Data *compressedKV, const Data *cmpIdx, Data &attnSink,
                                int windowSize, int startPos, float softmaxScale, Data &output, bool hybrid) {
            DataDict datas = {
                {"q", (Data*)&q}, {"chunkKV", (Data*)&chunkKV}, {"attnSink", &attnSink}, {"output", &output}
            };
            if (ringKV != nullptr && ringKV->dims.size() == 3) {
                datas["ringKV"] = (Data*)ringKV;
            }
            if (compressedKV != nullptr && cmpIdx != nullptr && compressedKV->dims.size() == 3 &&
                compressedKV->dims[1] > 0 && cmpIdx->dims.size() == 3) {
                datas["compressedKV"] = (Data*)compressedKV;
                datas["cmpIdx"] = (Data*)cmpIdx;
            }
            V41Executor().Run("DeepSeekV41SparseAttention", datas, {{"softmaxScale", softmaxScale}},
                              {{"windowSize", windowSize}, {"startPos", startPos}, {"hybrid", hybrid}});
        }

        // float KV 行 -> 量化缓存行（INT8 Data）。(quantMode, quantBlock) 与写入前的伪量化一致：
        //   1 / 32：FP8 E4M3 + UE8M0      （滑窗 KV）
        //   3 / 16：FP4 E2M1 + E4M3 scale （压缩 KV）
        //   2 / 32：FP4 E2M1 + UE8M0      （indexer key）
        void V41QuantizeKV(const Data &input, Data &output, int quantMode = 1, int quantBlock = 32) {
            V41Executor().Run("DeepSeekV41QuantizeKV", {{"input", (Data*)&input}, {"output", &output}}, {},
                              {{"quantMode", quantMode}, {"quantBlock", quantBlock}});
        }

        void V41WindowStore(const Data &chunkKV, Data &ring, int startPos, int windowSize) {
            V41Executor().Run("DeepSeekV41WindowStore", {
                {"chunk", (Data*)&chunkKV}, {"ring", &ring}
            }, {}, {{"startPos", startPos}, {"windowSize", windowSize}});
        }

        // 缓存在 axis=1 上的行容量。expansionDims 为空表示"没有富余容量"，
        // 此时容量就等于逻辑行数（而不是一个越界读到的垃圾值）。
        int V41CacheRowCapacity(const Data &cache) {
            if (cache.expansionDims.size() >= 2) {
                return cache.expansionDims[1];
            }
            if (cache.dims.size() >= 2) {
                return cache.dims[1];
            }
            return 0;
        }

        // 在 axis=1 上追加行（预扩容 + CatDirect），cache 需为 [b, cap, d]
        // 张量并行时缓存是每卡一份：扩容必须逐卡执行，root 只保留形状信息。
        void V41AppendRows(Data &cache, const Data &rows,
                           const std::vector<int> &tpDevices = std::vector<int>(), int reserveRows = 0, bool reservePrompt = false) {
            const int unitLen = 256;
            if (cache.dims.size() == 0 && cache.expansionDims.size() == 0) {
                cache.dataType = rows.dataType;
                cache.UpdateUnitSize();
            }
            bool tp = false;
#ifdef USE_CUDA
            tp = !tpDevices.empty() && rows.multiDeviceData && rows.IsTensorParallelReplicated();
            if (tp && !cache.multiDeviceData) {
                if (cache.Count(0) == 0) {
                    // 空缓存：直接在每张卡上建副本（前缀缓存恢复出来的缓存在 CPU 上，
                    // 由 CopyToMultiDevices 从 CPU 广播，不能把 dataDevice 强改成 CUDA）
                    cache.dataDevice = DataDevice::CUDA;
                    cache.dataDeviceIds = tpDevices;
                }
                PrepareMultiCudaReplicatedData(cache, tpDevices, cache.Count(0) > 0);
                V41SyncRootFromReplica(cache, tpDevices);
            }
            tp = tp && cache.multiDeviceData && cache.IsTensorParallelReplicated();
#endif
            // 已有行数与需要的总容量。注意 expansionDims 可能是空的：Data::CopyFrom 在
            // 源张量没有富余容量时会 clear() 掉它（前缀缓存恢复、以及 CopyToMultiDevices
            // 的 CPU 分支建出来的副本都是这种），原来的写法直接读 expansionDims[1] 属于
            // 越界读——读到的垃圾值偏大时就不扩容，CatDirect 直接写出界。
            const int haveRows = cache.dims.size() >= 2 ? cache.dims[1] : 0;
            const int needRows = haveRows + rows.dims[1];
            AssertInFastLLM(!cache.isFake || V41CacheRowCapacity(cache) >= needRows,
                "DeepSeekV41 fixed KV context capacity exceeded");
#ifdef USE_CUDA
            // A live verifier gets at most one extra slab. Scheduled DP
            // prefill can reserve known prompt rows on the owner up front,
            // avoiding repeated reallocations and copies between chunks.
            const int64_t rounded = (int64_t(needRows) + unitLen - 1) / unitLen * unitLen;
            const int64_t wanted = reservePrompt ? (int64_t(reserveRows) + unitLen - 1) / unitLen * unitLen
                                                 : rounded + unitLen;
            if ((reservePrompt ? reserveRows >= needRows : reserveRows > rounded) &&
                wanted <= INT_MAX && !tp && !cache.isFake &&
                cache.dims.empty() && cache.expansionDims.empty() && !cache.cudaData && !cache.cpuData &&
                !cache.multiDeviceData && !rows.multiDeviceData && rows.dataDevice == CUDA && rows.dims[0] == 1 &&
                (rows.dataType == INT8 || rows.dataType == BFLOAT16) &&
                (rows.dataDeviceIds.empty() || rows.dataDeviceIds == std::vector<int>{FastllmCudaGetDevice()})) {
                const int capacity = int(wanted);
                const uint64_t elements = uint64_t(capacity) * rows.dims[2];
                void *buffer = nullptr;
                const auto status = FastllmCudaTryMalloc(&buffer, elements * rows.unitSize);
                AssertInFastLLM(status != FASTLLM_CUDA_TRY_MALLOC_ERROR, "DeepSeekV41 initial verifier KV reserve failed");
                if (status == FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
                    cache.cudaData = buffer;
                    cache.directMemory = false;
                    cache.dataDevice = CUDA;
                    cache.dataDeviceIds = {FastllmCudaGetDevice()};
                    cache.Resize({1, capacity, rows.dims[2]});
                    cache.expansionDims = cache.dims;
                    cache.expansionSize = elements;
                    cache.expansionBytes = elements * rows.unitSize;
                    cache.Resize({1, 0, rows.dims[2]});
                }
                // On a capacity miss, the ordinary append below requests only
                // the rows needed by this forward.
            }
#endif
            while (V41CacheRowCapacity(cache) < needRows) {
                std::vector<int> newDims;
                if (cache.Count(0) == 0 || cache.dims.size() == 0) {
                    newDims = {rows.dims[0], ((rows.dims[1] - 1) / unitLen + 1) * unitLen, rows.dims[2]};
                } else {
                    newDims = cache.dims;
                    newDims[1] += std::max(((rows.dims[1] - 1) / unitLen + 1) * unitLen, cache.dims[1] / 2);
                }
#ifdef USE_CUDA
                if (tp) {
                    const int oriDevice = FastllmCudaGetDevice();
                    for (int device : tpDevices) {
                        Data *local = cache.multiDeviceDatas.at(device);
                        FastllmCudaSetDevice(device);
                        local->Expansion(newDims);
                    }
                    FastllmCudaSetDevice(oriDevice);
                    V41SyncRootFromReplica(cache, tpDevices);
                    continue;
                }
#endif
                cache.Expansion(newDims);
            }
#ifdef USE_CUDA
            // 追加前把容量 / 行宽 / 类型核一遍。越界写在 CUDA 上只会在之后某个
            // 不相关的地方报 illegal address，这里提前拦住并说清是哪一项不对。
            if (tp) {
                for (int device : tpDevices) {
                    Data *local = cache.multiDeviceDatas.at(device);
                    AssertInFastLLM(
                        local != nullptr && local->dataType == rows.dataType &&
                        (local->dims.size() == 0 || local->dims[2] == rows.dims[2]) &&
                        V41CacheRowCapacity(*local) >= needRows,
                        "DeepSeekV41: TP cache replica on device " + std::to_string(device) +
                        " can't take " + std::to_string(rows.dims[1]) + " more rows of width " +
                        std::to_string(rows.dims[2]) + " (capacity " +
                        std::to_string(V41CacheRowCapacity(*local)) + " rows, need " +
                        std::to_string(needRows) + ").");
                }
            }
#endif
            CatDirect(cache, rows, 1);
        }

        bool V41UseFp4Index(const Data &cache, bool preferPacked) {
            return cache.dims.empty() ? preferPacked : cache.dataType == INT8 && cache.dims.back() == 68;
        }

#ifdef USE_CUDA
        // Reserve without appending: copies are submitted together on the
        // persistent rank streams after all request metadata has been checked.
        void V41ReserveDecodeRows(Data &data, DataType type, int width, int required,
                                  const std::vector<int> &devices) {
            if (data.dims.empty()) {
                data.dataType = type;
                data.UpdateUnitSize();
                data.Resize({1, 0, width});
            }
            // Split/CopyFrom may leave retired replica objects beside a newer
            // root payload. Only a replicated layout makes those replicas live.
            if (!data.multiDeviceData || !data.IsTensorParallelReplicated()) {
                if (data.multiDeviceData) V41ResetMultiDevice(data);
                if (data.Count(0) == 0) {
                    data.dataDevice = DataDevice::CUDA;
                    data.dataDeviceIds = devices;
                }
                PrepareMultiCudaReplicatedData(data, devices, data.Count(0) > 0);
            }
            int original = -1;
            for (int device : devices) {
                Data &local = *data.multiDeviceDatas.at(device);
                if (V41CacheRowCapacity(local) < required) {
                    if (original < 0) original = FastllmCudaGetDevice();
                    FastllmCudaSetDevice(device);
                    int capacity = std::max(required, V41CacheRowCapacity(local) * 3 / 2);
                    if (required > 2) capacity = (capacity + 255) / 256 * 256;
                    local.Expansion({1, capacity, width});
                }
            }
            if (original >= 0) FastllmCudaSetDevice(original);
            V41SyncRootFromReplica(data, devices);
        }

        bool V41CompressDecodeBatch(const std::vector<DeepSeekV41Segment> &segments,
                int layer, int ratio, Data &rawKV, Data &rawScore, Data &norm,
                float eps, const V41RopeParams &rope, bool indexSource, DataType kvType, bool preferPackedIndex,
                const std::function<void(Data &, Data &)> &projectIndex,
                const std::vector<int> &devices, DeepSeekV41DecodeWorkspace &scratch) {
            auto replicated = [&](const Data &data) {
                if (!data.multiDeviceData || !data.IsTensorParallelReplicated()) return false;
                for (int d : devices) {
                    auto it = data.multiDeviceDatas.find(d);
                    if (it == data.multiDeviceDatas.end() || !it->second ||
                        (data.Count(0) && !it->second->cudaData)) return false;
                }
                return true;
            };
            if (devices.empty() || ratio < 1 || ratio > 2 ||
                rawKV.dataType != DataType::FLOAT32 || rawKV.dims.size() != 3 ||
                rawKV.dims[2] != 512 || !replicated(rawKV) ||
                (ratio > 1 && (rawScore.dataType != DataType::FLOAT32 ||
                              rawScore.dims != rawKV.dims || !replicated(rawScore)))) return false;
            const bool packed = kvType == DataType::FP4_E2M1 || kvType == DataType::FP8_E4M3;
            const bool fp4 = kvType == DataType::FP4_E2M1;
            const auto cacheType = packed ? DataType::INT8 : DataType::BFLOAT16;
            const int cmpWidth = packed ? (fp4 ? 288 : 528) : 512;
            const bool packIndex = packed || (indexSource && !segments.empty() &&
                V41UseFp4Index(segments.front().state->layers[layer].indexK, preferPackedIndex));
            const auto indexType = packIndex ? DataType::INT8 : DataType::BFLOAT16;
            const int keyWidth = packIndex ? (packed && !fp4 ? 132 : 68) : 128;
            std::vector<int> ready, rowOf(segments.size(), -1);
            for (int i = 0; i < (int)segments.size(); ++i) {
                const auto &seg = segments[i];
                auto &cache = seg.state->layers[layer];
                if (seg.seqlen != 1 || seg.startPos <= 0 || seg.spec ||
                    cache.rawTail != seg.startPos % ratio ||
                    cache.compressedBlocks != seg.startPos / ratio) return false;
                auto validCache = [&](const Data &data, DataType type, int width) {
                    return data.dims.empty() || (data.dataType == type && data.dims.size() == 3 &&
                        data.dims[0] == 1 && data.dims[2] == width);
                };
                if (!validCache(cache.compressedKV, cacheType, cmpWidth) ||
                    (indexSource && !validCache(cache.indexK, indexType, keyWidth))) return false;
                for (Data *data : {&cache.compressedKV, &cache.indexK,
                                   &cache.rawTailKV, &cache.rawTailScore}) {
                    // Count(0) is 1 for an unshaped Data. Prefill Split also
                    // legitimately returns a root-only tail. Neither means
                    // that the request cannot use the batched decode path.
                    if (data->dims.empty()) continue;
                    if (data->dims.size() != 3) return false;
                    if (data->dims[1] == 0 || replicated(*data)) continue;
                    const bool payload = data->dataDevice == DataDevice::CUDA ?
                        data->cudaData != nullptr : data->cpuData != nullptr;
                    if (data->IsTensorParallelSharded() || !payload) return false;
                    PrepareMultiCudaReplicatedData(*data, devices, true);
                    if (!replicated(*data)) return false;
                }
                if (cache.rawTail + 1 == ratio) {
                    rowOf[i] = (int)ready.size();
                    ready.push_back(i);
                }
            }
            const int rows = (int)ready.size();
            for (int i = 0; i < (int)segments.size(); ++i) {
                auto &c = segments[i].state->layers[layer];
                if (rowOf[i] < 0) {
                    V41ReserveDecodeRows(c.rawTailKV, DataType::FLOAT32, 512, ratio, devices);
                    V41ReserveDecodeRows(c.rawTailScore, DataType::FLOAT32, 512, ratio, devices);
                } else {
                    V41ReserveDecodeRows(c.compressedKV, cacheType, cmpWidth, c.compressedBlocks + 1, devices);
                    if (indexSource) V41ReserveDecodeRows(c.indexK, indexType, keyWidth, c.compressedBlocks + 1, devices);
                }
            }
            // Scratch remains alive until this forward's TP streams drain;
            // graph workspaces retain it across tokens. Every rank reuses it
            // only after its preceding cache append on the same worker stream.
            auto &joined = scratch.compressJoined;
            auto &scores = scratch.compressScores;
            auto &latents = scratch.compressLatents;
            auto &keys = scratch.compressKeys;
            if (rows) {
                V41AllocLike(joined, DataType::FLOAT32, {rows, ratio, 512}, rawKV, devices);
                if (ratio > 1) V41AllocLike(scores, DataType::FLOAT32, {rows, ratio, 512}, rawKV, devices);
                V41AllocLike(latents, DataType::BFLOAT16, {rows, 1, 512}, rawKV, devices);
                PrepareMultiCudaReplicatedData(norm, devices, true);
            }
            MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
                std::vector<void *> destinations;
                std::vector<const void *> sources;
                std::vector<size_t> sizes;
                auto copy = [&](void *dst, const void *src, size_t bytes) {
                    destinations.push_back(dst); sources.push_back(src); sizes.push_back(bytes);
                };
                for (int i = 0; i < (int)segments.size(); ++i) {
                    auto &c = segments[i].state->layers[layer];
                    const size_t offset = (size_t)segments[i].offset * 512 * sizeof(float);
                    for (int part = 0; part < (ratio > 1 ? 2 : 1); ++part) {
                        Data &source = part ? rawScore : rawKV;
                        Data &tail = part ? c.rawTailScore : c.rawTailKV;
                        const void *token = (const uint8_t *)source.multiDeviceDatas.at(device)->cudaData + offset;
                        if (rowOf[i] < 0) {
                            copy((uint8_t *)tail.multiDeviceDatas.at(device)->cudaData +
                                 (size_t)c.rawTail * 512 * sizeof(float), token, 512 * sizeof(float));
                        } else {
                            Data &target = part ? scores : joined;
                            auto *dst = (uint8_t *)target.multiDeviceDatas.at(device)->cudaData +
                                (size_t)rowOf[i] * ratio * 512 * sizeof(float);
                            if (c.rawTail) copy(dst, tail.multiDeviceDatas.at(device)->cudaData,
                                                (size_t)c.rawTail * 512 * sizeof(float));
                            copy(dst + (size_t)c.rawTail * 512 * sizeof(float), token, 512 * sizeof(float));
                        }
                    }
                }
                AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                    destinations.data(), sources.data(), sizes.data(), sizes.size()),
                    "DeepSeekV41 decode compressor gather failed.");
                if (rows) {
                    AssertInFastLLM(FastllmCudaDeepSeekV41Compress(*joined.multiDeviceDatas.at(device),
                        ratio > 1 ? scores.multiDeviceDatas.at(device) : nullptr,
                        *norm.multiDeviceDatas.at(device), ratio, eps, *latents.multiDeviceDatas.at(device)),
                        "DeepSeekV41 batched compressor failed.");
                }
            });
            if (rows) {
                latents.Reshape({1, rows, 512});
                if (indexSource) projectIndex(latents, keys);
                if (packed)
                    V41AllocLike(scratch.compressPackedLatents, DataType::INT8, {1, rows, cmpWidth}, latents, devices);
                if (indexSource && packIndex)
                    V41AllocLike(scratch.compressPackedKeys, DataType::INT8, {1, rows, keyWidth}, keys, devices);
                auto &latentViews = scratch.compressLatentViews;
                auto &keyViews = scratch.compressKeyViews;
                V41ResizeScratchRows(latentViews, rows);
                V41ResizeScratchRows(keyViews, rows);
                for (int row = 0; row < rows; ++row) {
                    AssertInFastLLM(V41DecodeSliceView(latentViews[row], latents, row, devices), "compressor latent view failed");
                    if (indexSource) AssertInFastLLM(V41DecodeSliceView(keyViews[row], keys, row, devices), "compressor key view failed");
                }
                const bool disableQuant = V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
                MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
                    std::vector<FastllmCudaV41DecodeTransform> transforms;
                    std::vector<void *> destinations;
                    std::vector<const void *> sources;
                    std::vector<size_t> sizes;
                    for (int row = 0; row < rows; ++row) {
                        auto &c = segments[ready[row]].state->layers[layer];
                        auto store = [&](Data &view, Data &cache, Data &encoded, int mode, int block, int width, bool encode) {
                            Data &local = *view.multiDeviceDatas.at(device);
                            transforms.push_back({&local, nullptr, c.compressedBlocks * ratio,
                                disableQuant ? 0 : mode, false, block});
                            const size_t bytes = encode ? width : (size_t)local.dims.back() * 2;
                            destinations.push_back((uint8_t *)cache.multiDeviceDatas.at(device)->cudaData +
                                                   (size_t)c.compressedBlocks * bytes);
                            sources.push_back(encode ? (uint8_t *)encoded.multiDeviceDatas.at(device)->cudaData +
                                (size_t)row * bytes : local.cudaData);
                            sizes.push_back(bytes);
                        };
                        if (indexSource) store(keyViews[row], c.indexK, scratch.compressPackedKeys, 2, 32, keyWidth, packIndex);
                        store(latentViews[row], c.compressedKV, scratch.compressPackedLatents, 3, 16, cmpWidth, packed);
                    }
                    if (!FastllmCudaV41DecodeTransformsBatch(transforms, rope.ropeDim, rope.base,
                            rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow, 1)) {
                        for (const auto &t : transforms)
                            AssertInFastLLM(FastllmCudaDeepSeekV41RotaryQuant(*t.input, rope.ropeDim, rope.base,
                                t.startPos, 1, false, rope.originalSeqLen, rope.factor, rope.betaFast, rope.betaSlow,
                                t.quantMode, t.input->dims.back(), t.quantBlock), "DeepSeekV41 compressor RoPE failed.");
                    }
                    if (packed)
                        AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeKV(*latents.multiDeviceDatas.at(device),
                            *scratch.compressPackedLatents.multiDeviceDatas.at(device), fp4 ? 3 : 1, fp4 ? 16 : 32),
                            "DeepSeekV41 batched compressed KV packing failed.");
                    if (indexSource && packIndex)
                        AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeKV(*keys.multiDeviceDatas.at(device),
                            *scratch.compressPackedKeys.multiDeviceDatas.at(device), keyWidth == 68 ? 2 : 1, 32),
                            "DeepSeekV41 batched index KV packing failed.");
                    AssertInFastLLM(FastllmCudaBatchCopyFromDeviceToDeviceAsyncCurrentThread(
                        destinations.data(), sources.data(), sizes.data(), sizes.size()),
                        "DeepSeekV41 batched compressed cache append failed.");
                });
            }
            auto setRows = [&](Data &data, int n) {
                if (data.dims.empty()) return;
                auto dims = data.dims; dims[1] = n;
                for (int d : devices) data.multiDeviceDatas.at(d)->Resize(dims);
                V41SyncRootFromReplica(data, devices);
            };
            for (int i = 0; i < (int)segments.size(); ++i) {
                auto &c = segments[i].state->layers[layer];
                c.rawTail = (c.rawTail + 1) % ratio;
                if (rowOf[i] >= 0) {
                    ++c.compressedBlocks;
                    setRows(c.compressedKV, c.compressedBlocks);
                    if (indexSource) setRows(c.indexK, c.compressedBlocks);
                }
                setRows(c.rawTailKV, c.rawTail);
                setRows(c.rawTailScore, c.rawTail);
            }
            return true;
        }
#endif

        // 把 [1, n, w] 的分块结果写进 [1, N, w] 的整段缓冲的第 offset 行
        void V41WriteRows(Data &dst, const Data &src, int offset,
                          const std::vector<int> &tpDevices = std::vector<int>()) {
            const uint64_t rowBytes = (uint64_t)src.dims[2] * src.unitSize / src.unitSizeDiv;
            const uint64_t bytes = (uint64_t)src.dims[1] * rowBytes;
            if (bytes == 0) {
                return;
            }
#ifdef USE_CUDA
            if (!tpDevices.empty() && dst.multiDeviceData && dst.IsTensorParallelReplicated() &&
                src.multiDeviceData && src.IsTensorParallelReplicated()) {
                const int oriDevice = FastllmCudaGetDevice();
                for (int device : tpDevices) {
                    Data *dstLocal = dst.multiDeviceDatas.at(device);
                    Data *srcLocal = src.multiDeviceDatas.at(device);
                    FastllmCudaSetDevice(device);
                    FastllmCudaCopyFromDeviceToDevice(
                        (uint8_t*)dstLocal->cudaData + (uint64_t)offset * rowBytes,
                        (uint8_t*)srcLocal->cudaData, bytes);
                }
                FastllmCudaSetDevice(oriDevice);
                return;
            }
#endif
            if (dst.dataDevice == DataDevice::CUDA) {
#ifdef USE_CUDA
                FastllmCudaCopyFromDeviceToDevice((uint8_t*)dst.cudaData + (uint64_t)offset * rowBytes,
                                                  (uint8_t*)src.cudaData, bytes);
#endif
            } else {
                memcpy(dst.cpuData + (uint64_t)offset * rowBytes, src.cpuData, bytes);
            }
        }

        // 调试：把张量以 float32 原始字节写到文件（FASTLLM_DSV41_DUMP_DIR）
        void V41DumpTensor(const Data &data, const std::string &name) {
            const char *dir = std::getenv("FASTLLM_DSV41_DUMP_DIR");
            if (dir == nullptr || dir[0] == '\0') {
                return;
            }
            Data cpu;
#ifdef USE_CUDA
            if (data.multiDeviceData && !data.IsTensorParallelReplicated()) {
                // Sharded roots have no payload. Record each owned shard
                // instead of issuing an invalid copy from the empty root.
                for (const auto &part : data.multiDeviceDatas) {
                    if (part.second != nullptr) {
                        V41DumpTensor(*part.second, name + "_rank" + std::to_string(part.first));
                    }
                }
                return;
            }
            // 复制布局下 root 只有形状信息，CopyFrom 会导出一份垃圾——多卡排查时
            // 浮点张量会假发散（相关系数接近 0），非常容易误导。从副本取数。
            if (data.multiDeviceData && data.IsTensorParallelReplicated()) {
                std::vector<int> replicaDevices;
                for (const auto &it : data.multiDeviceDatas) {
                    if (it.second != nullptr) {
                        replicaDevices.push_back(it.first);
                    }
                }
                V41ReplicaToCpu(cpu, data, replicaDevices);
            } else {
                cpu.CopyFrom(data);
            }
#else
            cpu.CopyFrom(data);
#endif
            cpu.ToDevice(DataDevice::CPU);
            Data f32;
            if (cpu.dataType == DataType::FLOAT32) {
                f32.CopyFrom(cpu);
            } else if (cpu.dataType == DataType::INT32 || cpu.dataType == DataType::INT8) {
                f32 = Data(DataType::FLOAT32, cpu.dims);
                f32.Allocate();
                for (uint64_t i = 0; i < cpu.Count(0); i++) {
                    ((float*)f32.cpuData)[i] = cpu.dataType == DataType::INT32 ?
                        (float)((int32_t*)cpu.cpuData)[i] : (float)((uint8_t*)cpu.cpuData)[i];
                }
            } else {
                ToDataType(cpu, f32, DataType::FLOAT32);
            }
            f32.ToDevice(DataDevice::CPU);
            if (f32.cpuData == nullptr) {
                return;
            }
            std::string path = std::string(dir) + "/" + name + ".bin";
            FILE *fo = fopen(path.c_str(), "wb");
            if (fo != nullptr) {
                fwrite(f32.cpuData, 1, f32.GetBytes(), fo);
                fclose(fo);
            }
        }

        inline float V41Softplus(float x) {
            if (x > 20.0f) {
                return x;
            }
            if (x < -20.0f) {
                return std::exp(x);
            }
            return std::log1p(std::exp(x));
        }

        // ---------------- Engram 表 ----------------

        struct V41EngramTable {
            int64_t rows = 0;
            int dim = 0;
            int scaleBlock = 32;
            Data *diskWeight = nullptr;
            Data *ggufWeight = nullptr;
            Data diskScale;
            std::unique_ptr<DiskEmbeddingRowReader> diskValueReader;
            std::unique_ptr<DiskEmbeddingRowReader> diskScaleReader;
            const uint8_t *data = nullptr;      // FP8 E4M3, [rows, dim]
            const uint8_t *scale = nullptr;     // UE8M0, [rows, dim / scaleBlock]
            std::vector<uint8_t> dataStorage;
            std::vector<uint8_t> scaleStorage;
            void *mmapData = nullptr;
            size_t mmapDataLen = 0;
            void *mmapScale = nullptr;
            size_t mmapScaleLen = 0;

#ifdef USE_CUDA
            void *gpuTable = nullptr;
            std::vector<int> gpuDevices;
#endif

            ~V41EngramTable() {
#ifdef USE_CUDA
                FastllmCudaV41FreeEngram(gpuTable);
#endif
#if !defined(_WIN32) && !defined(_WIN64)
                if (mmapData != nullptr) {
                    munmap(mmapData, mmapDataLen);
                }
                if (mmapScale != nullptr) {
                    munmap(mmapScale, mmapScaleLen);
                }
#endif
            }
        };

        struct V41SafeTensorInfo {
            std::string fileName;
            std::string dtype;
            std::vector<int64_t> shape;
            uint64_t offset = 0;   // 绝对文件偏移
            uint64_t bytes = 0;
        };

        // Weights remain immutable for the lifetime of the model. A cold
        // mapping can cost more at first lookup; this is explicitly opt-in.
        bool V41MapTable(const V41SafeTensorInfo &info, void *&mapping, size_t &length, const uint8_t *&data) {
#if defined(_WIN32) || defined(_WIN64)
            return false;
#else
            const long page = sysconf(_SC_PAGESIZE);
            if (page <= 0 || !info.bytes) return false;
            const uint64_t skip = info.offset % page;
            if (info.bytes > SIZE_MAX - skip) return false;
            const int fd = open(info.fileName.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) return false;
            struct stat st{};
            const bool valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
                info.offset <= uint64_t(st.st_size) && info.bytes <= uint64_t(st.st_size) - info.offset;
            void *base = valid ? mmap(nullptr, skip + info.bytes, PROT_READ, MAP_PRIVATE,
                                      fd, off_t(info.offset - skip)) : MAP_FAILED;
            close(fd);
            if (base == MAP_FAILED) return false;
            mapping = base;
            length = skip + info.bytes;
            data = static_cast<const uint8_t *>(base) + skip;
            return true;
#endif
        }

        bool V41FindSafeTensor(const std::string &dir, const std::string &tensorName, V41SafeTensorInfo &info) {
            // 1. 通过 index 定位文件；没有 index 时尝试 model.safetensors
            std::vector<std::string> candidates;
            {
                std::ifstream fin(dir + "model.safetensors.index.json");
                if (fin.good()) {
                    std::stringstream ss;
                    ss << fin.rdbuf();
                    std::string err;
                    auto json = json11::Json::parse(ss.str(), err);
                    if (err.empty()) {
                        auto file = json["weight_map"][tensorName];
                        if (file.is_string()) {
                            candidates.push_back(dir + file.string_value());
                        }
                    }
                }
            }
            if (candidates.empty()) {
                candidates.push_back(dir + "model.safetensors");
            }
            for (auto &fileName : candidates) {
                std::ifstream fin(fileName, std::ios::binary);
                if (!fin.good()) {
                    continue;
                }
                uint64_t headerLen = 0;
                fin.read((char*)&headerLen, sizeof(headerLen));
                if (!fin.good() || headerLen == 0 || headerLen > (1ULL << 31)) {
                    continue;
                }
                std::string header(headerLen, '\0');
                fin.read(&header[0], headerLen);
                std::string err;
                auto json = json11::Json::parse(header, err);
                if (!err.empty()) {
                    continue;
                }
                auto item = json[tensorName];
                if (!item.is_object()) {
                    continue;
                }
                info.fileName = fileName;
                info.dtype = item["dtype"].string_value();
                info.shape.clear();
                for (auto &d : item["shape"].array_items()) {
                    info.shape.push_back((int64_t)d.number_value());
                }
                uint64_t st = (uint64_t)item["data_offsets"][0].number_value();
                uint64_t end = (uint64_t)item["data_offsets"][1].number_value();
                info.offset = 8 + headerLen + st;
                info.bytes = end - st;
                return true;
            }
            return false;
        }

        bool V41IsPrime(int64_t x) {
            if (x < 2) {
                return false;
            }
            if (x % 2 == 0) {
                return x == 2;
            }
            for (int64_t d = 3; d * d <= x; d += 2) {
                if (x % d == 0) {
                    return false;
                }
            }
            return true;
        }
    }

    // ==================== 构造 / 参数 ====================

    DeepSeekV41Model::DeepSeekV41Model() {
        this->model_type = "deepseek_v41";
        this->model_struct = "deepseek_v41";
        this->canDoBatchForward = true;      // 多请求 decode 共享一次前向（见 ForwardSegments）
        this->canDoConcurrentForward = true;
        this->defaultChunkedPrefillSize = 4096;

        weight.embeddingNames.clear();
        weight.embeddingNames.insert("embed.weight");
        weight.linearNames = {
            "head.weight",
            "layers.*.attn.wq_a.weight", "layers.*.attn.wq_b.weight",
            "layers.*.attn.wkv.weight",
            "layers.*.attn.wo_a.weight", "layers.*.attn.wo_b.weight",
            "layers.*.attn.indexer.wq_b.weight",
            "layers.*.attn.indexer.weights_proj.weight",
            "layers.*.attn.indexer.wk.weight",
            "layers.*.attn.compressor.wkv.weight",
            "layers.*.attn.compressor.wgate.weight",
            "layers.*.engram.wkv.weight",
            "layers.*.ffn.gate.weight",
            "layers.*.ffn.experts.*.w1.weight",
            "layers.*.ffn.experts.*.w2.weight",
            "layers.*.ffn.experts.*.w3.weight",
            "layers.*.ffn.shared_experts.w1.weight",
            "layers.*.ffn.shared_experts.w2.weight",
            "layers.*.ffn.shared_experts.w3.weight",
            // DSpark 草稿层（mtp.*，见 src/models/deepseekv41_dspark.cpp）
            "mtp.*.attn.wq_a.weight", "mtp.*.attn.wq_b.weight",
            "mtp.*.attn.wkv.weight",
            "mtp.*.attn.wo_a.weight", "mtp.*.attn.wo_b.weight",
            "mtp.*.ffn.gate.weight",
            "mtp.*.ffn.experts.*.w1.weight",
            "mtp.*.ffn.experts.*.w2.weight",
            "mtp.*.ffn.experts.*.w3.weight",
            "mtp.*.ffn.shared_experts.w1.weight",
            "mtp.*.ffn.shared_experts.w2.weight",
            "mtp.*.ffn.shared_experts.w3.weight",
            "mtp.*.main_proj.weight",
            "mtp.*.markov_head.head.weight",
            "mtp.*.confidence_head.proj.weight",
            "vision.patch_embed.proj.weight",
            "vision.blocks.*.attn.wqkv.weight", "vision.blocks.*.attn.wo.weight",
            "vision.blocks.*.mlp.w1.weight", "vision.blocks.*.mlp.w2.weight",
            "aligner.w1.weight", "aligner.w2.weight",
        };
    }

    DeepSeekV41Model::~DeepSeekV41Model() {
        ShutdownRuntime();
        ReleaseRetiredStates();
        // Request-owned draft children borrow their MoE cache owner. Retire
        // those graphs before releasing the caches, including both state keys.
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            v41States.clear();
            v41StatesByFirstKey.clear();
            v41PendingRestoredState.reset();
        }
        v41DsparkVerifier.reset();
        v41DsparkContextReady.reset();
        v41DsparkBatches.clear();
        v41DsparkFreeStates.clear();
        v41CudaGraphSlots.clear();
        v41AttentionParallel.reset();
        v41ServingReservations.clear();
#ifdef USE_CUDA
        if (v41SmallEmbedUploadDone) {
            const int prevDev = FastllmCudaGetDevice();
            if (v41SmallEmbedDevice >= 0) FastllmCudaSetDevice(v41SmallEmbedDevice);
            FastllmCudaEventSynchronize(v41SmallEmbedUploadDone);
            FastllmCudaEventDestroy(v41SmallEmbedUploadDone);
            v41SmallEmbedUploadDone = nullptr;
            if (prevDev >= 0) FastllmCudaSetDevice(prevDev);
        }
        v41SmallEmbedDevice = -1;
        if (v41SmallEmbedPinned) {
            FastllmCudaHostFreeSafe(v41SmallEmbedPinned);
            v41SmallEmbedPinned = nullptr;
            v41SmallEmbedPinnedCap = 0;
        }
        v41SmallEmbedStaging.FreeSpace();
        if (v41VerifyTop1Done) {
            const int prevDev = FastllmCudaGetDevice();
            if (v41VerifyTop1Device >= 0) FastllmCudaSetDevice(v41VerifyTop1Device);
            FastllmCudaEventSynchronize(v41VerifyTop1Done);
            FastllmCudaEventDestroy(v41VerifyTop1Done);
            v41VerifyTop1Done = nullptr;
            if (prevDev >= 0) FastllmCudaSetDevice(prevDev);
        }
        v41VerifyTop1Device = -1;
        if (v41VerifyTop1Pinned) {
            FastllmCudaHostFreeSafe(v41VerifyTop1Pinned);
            v41VerifyTop1Pinned = nullptr;
        }
#endif
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        DiscardMoeExchange(weights);
        DiscardMoeExchange(v41DsparkMoeWeights);
#endif
        ReleaseMoeCudaCache(weights);
        ReleaseMoeCudaCache(v41DsparkMoeWeights);
        engramTables.clear();
    }

    extern void Float32ToBFloat16(float *float32, uint16_t *bfloat16, int len);
    extern void Float16ToBFloat16(uint16_t *float16, uint16_t *bfloat16, int len);

    bool DeepSeekV41Model::CanGatherCpuEmbeddingRowBf16() const {
        auto it = weight.weight.find("embed.weight");
        if (it == weight.weight.end()) return false;
        const Data &table = it->second;
        if (table.dataDevice != DataDevice::CPU || !table.cpuData ||
            table.isDiskWeight || table.multiDeviceData || GetLowMemMode() ||
            table.dims.size() != 2 || table.dims[0] <= 0 || table.dims[1] != embed_dim)
            return false;
        if (table.dataType == DataType::DATA_GGUF_FORMAT) {
            if (table.IsRepacked || table.ggmlType < 0 || table.ggmlType >= GGML_TYPE_COUNT)
                return false;
            const auto type = (ggml_type)table.ggmlType;
            const int blk = ggml_blck_size(type);
            return blk > 0 && embed_dim % blk == 0 && ggml_type_to_float(type) != nullptr;
        }
        return !table.isGGUFData && table.strides.size() == 2 &&
            table.strides[0] == embed_dim && table.strides[1] == 1 &&
            (table.dataType == DataType::BFLOAT16 || table.dataType == DataType::FLOAT32 ||
             table.dataType == DataType::FLOAT16);
    }

    bool DeepSeekV41Model::GatherCpuEmbeddingRowBf16(int tokenId, uint16_t *dstBf16) const {
        if (!dstBf16 || tokenId < 0) return false;
        auto it = weight.weight.find("embed.weight");
        if (it == weight.weight.end()) return false;
        const Data &table = it->second;
        const int dim = embed_dim;
        if (table.dataDevice != DataDevice::CPU || !table.cpuData ||
            table.isDiskWeight || table.multiDeviceData || GetLowMemMode() ||
            table.dims.size() != 2 || tokenId >= table.dims[0] || table.dims[1] != dim)
            return false;
        if (table.dataType == DataType::DATA_GGUF_FORMAT) {
            if (table.IsRepacked || table.ggmlType < 0 || table.ggmlType >= GGML_TYPE_COUNT)
                return false;
            const auto type = (ggml_type)table.ggmlType;
            const int blk = ggml_blck_size(type);
            const auto toFloat = ggml_type_to_float(type);
            if (blk <= 0 || dim % blk != 0 || !toFloat) return false;
            const size_t rowBytes = ggml_row_size(type, dim);
            thread_local std::vector<float> scratch;
            if (int(scratch.size()) < dim) scratch.resize(dim);
            toFloat(table.cpuData + size_t(tokenId) * rowBytes, scratch.data(), dim);
            Float32ToBFloat16(scratch.data(), dstBf16, dim);
            return true;
        }
        if (table.isGGUFData || table.strides.size() != 2 ||
            table.strides[0] != dim || table.strides[1] != 1) return false;
        if (table.dataType == DataType::BFLOAT16) {
            std::memcpy(dstBf16, reinterpret_cast<const uint16_t *>(table.cpuData) + size_t(tokenId) * dim,
                        size_t(dim) * sizeof(uint16_t));
            return true;
        }
        if (table.dataType == DataType::FLOAT32) {
            Float32ToBFloat16(reinterpret_cast<float *>(table.cpuData) + size_t(tokenId) * dim, dstBf16, dim);
            return true;
        }
        if (table.dataType == DataType::FLOAT16) {
            Float16ToBFloat16(reinterpret_cast<uint16_t *>(table.cpuData) + size_t(tokenId) * dim, dstBf16, dim);
            return true;
        }
        return false;
    }

    void DeepSeekV41Model::InitParams() {
        // 1. 把 text_config.* 展平到顶层（HF config 为嵌套结构）
        {
            std::vector<std::pair<std::string, std::string> > flattened;
            for (auto &it : this->weight.dicts) {
                if (V41StartsWith(it.first, "text_config.")) {
                    flattened.push_back({it.first.substr(strlen("text_config.")), it.second});
                }
            }
            for (auto &kv : flattened) {
                if (!V41HasKey(this->weight, kv.first)) {
                    this->weight.AddDict(kv.first, kv.second);
                }
            }
            if (!V41HasKey(this->weight, "rope_scaling.type") && V41HasKey(this->weight, "rope_scaling.rope_type")) {
                this->weight.AddDict("rope_scaling.type", this->weight.dicts["rope_scaling.rope_type"]);
            }
            // V4.1 没有 hash 路由层
            if (!V41HasKey(this->weight, "num_hash_layers")) {
                this->weight.AddDict("num_hash_layers", "0");
            }
        }

        // 2. 复用 V4 的基础解析（尺寸、RoPE、MoE 合并规则、特殊权重注册等）
        DeepSeekV4Model::InitParams();
        this->rms_norm_eps = V41DictFloat(this->weight, "rms_norm_eps", this->rms_norm_eps);

        // 3. V4.1 专有参数
        kv_source_layer_ids = V41DictIntArray(this->weight, "kv_source_layer_ids");
        index_source_layer_ids = V41DictIntArray(this->weight, "index_source_layer_ids");
        candidate_source_layer_id = V41DictInt(this->weight, "candidate_source_layer_id", -1);
        candidate_topk_blocks = V41DictInt(this->weight, "candidate_topk_blocks", 0);
        candidate_block_size = V41DictInt(this->weight, "candidate_block_size", 0);
        gate_temp = V41DictFloat(this->weight, "gate_temp", 1.0f);
        image_token_id = V41DictInt(this->weight, "image_token_id", -1);

        engram_layer_ids = V41DictIntArray(this->weight, "engram_layer_ids");
        engram_num_embeddings = V41DictInt64Array(this->weight, "engram_num_embeddings");
        engram_max_ngram_size = V41DictInt(this->weight, "engram_max_ngram_size", 4);
        engram_vocab_size = V41DictInt(this->weight, "engram_vocab_size", 0);
        engram_n_heads = V41DictInt(this->weight, "engram_n_heads", 0);
        engram_head_dim = V41DictInt(this->weight, "engram_head_dim", 0);
        engram_pad_token_id = V41DictInt(this->weight, "engram_pad_token_id", 2);
        engram_compressed_vocab_size = V41DictInt(this->weight, "engram_compressed_vocab_size", 0);

        // Resolve cross-layer ownership from the checkpoint, independently of execution mode.
        attentionLayout.assign(block_cnt, AttentionLayer{});
        int curKv = -1, curIndex = -1;
        for (int layer = 0; layer < block_cnt; layer++) {
            auto &layout = attentionLayout[layer];
            layout.ratio = (size_t)layer < compress_ratios.size() ? compress_ratios[layer] : 0;
            const int ratio = layout.ratio;
            if (V41Contains(kv_source_layer_ids, layer)) {
                curKv = layer;
                layout.writesKV = true;
            }
            if (V41Contains(index_source_layer_ids, layer)) {
                curIndex = layer;
                layout.computesIndex = true;
            }
            if (ratio > 0) {
                AssertInFastLLM(curKv >= 0 && curIndex >= 0 &&
                                attentionLayout[curKv].ratio == ratio,
                                "DeepSeekV41: layer " + std::to_string(layer) +
                                " uses compressed attention but has no matching kv/index source layer.");
                layout.kvSource = curKv;
                layout.indexSource = curIndex;
            }
            AssertInFastLLM(ratio == 0 || ratio == 1 || ratio == 2,
                            "DeepSeekV41: unsupported compress ratio " + std::to_string(ratio));
        }
        for (int layer : kv_source_layer_ids) {
            AssertInFastLLM(layer >= 0 && layer < block_cnt && V41Contains(index_source_layer_ids, layer),
                            "DeepSeekV41: every kv source layer must also be an index source layer.");
        }

        decoderSwaTailLayer = -1;
        if (dsv41::loadOptions().fast) {
            AssertInFastLLM(!kv_source_layer_ids.empty() && window_size > 0,
                            "DeepSeekV41: decoder SWA bounded replay needs KV sources and a sliding window.");
            decoderSwaTailLayer = *std::max_element(kv_source_layer_ids.begin(), kv_source_layer_ids.end()) + 1;
            for (int layer = decoderSwaTailLayer; layer < block_cnt; layer++) {
                AssertInFastLLM(attentionLayout[layer].ratio <= 1,
                                "DeepSeekV41: decoder SWA bounded replay requires late layers with ratio 0 or 1.");
            }
            printf("[Fastllm] DeepSeek-V4.1 approximate decoder SWA bounded replay: layer %d onward, window %d\n",
                   decoderSwaTailLayer, window_size);
        }

        // 5. 这些小权重保持源精度
        for (int i = 0; i < block_cnt; i++) {
            std::string pre = "layers." + std::to_string(i);
            this->cantQuantLinears.insert(pre + ".attn.compressor.wkv.weight");
            this->cantQuantLinears.insert(pre + ".attn.compressor.wgate.weight");
            this->cantQuantLinears.insert(pre + ".attn.indexer.wk.weight");
            this->cantQuantLinears.insert(pre + ".attn.indexer.weights_proj.weight");
            this->cantQuantLinears.insert(pre + ".ffn.gate.weight");
        }

        // 稀疏注意力支持不足一个 tile 的 head 分片；wo_a 仍要求区间对齐到 o_group。
        // 不满足时撤销 DeepSeekV4Model::InitParams
        // 注册的注意力 TP 权重，让它们整块加载，前向里注意力也退回复制布局。
        if (V41DeviceMapUsesMultiCuda(this->deviceMap)) {
            const int ranks = V41MultiCudaRankCount(this->deviceMap);
            const bool aligned = V41CanShardAttention(num_attention_heads, o_groups, ranks);
            if (ranks == 3) {
                AssertInFastLLM(aligned, "TP3 requires 64 attention heads and 8 output groups.");
            }
            if (!aligned) {
                // 注意力切不开时整体退回单卡：只切 FFN / head 的"半 TP"没有可验证的
                // 收益（注意力仍要在每张卡上各算一份），而视觉编码器也还不是 TP 感知的。
                for (int i = 0; i < block_cnt; i++) {
                    for (const char *suffix : {".attn.wq_b.weight", ".attn.wo_a.weight",
                                               ".attn.wo_b.weight"}) {
                        std::string name = "layers." + std::to_string(i) + suffix;
                        this->specialWeights.erase(name);
                        this->specialWeightLayerIds.erase(name);
                    }
                }
                this->specialWeights.erase("head.weight");
                this->specialWeightLayerIds.erase("head.weight");
                std::string fallbackDevice = "cuda";
                for (const auto &it : this->deviceMap) {
                    if (!V41DeviceSpecUsesType(it.first, "multicuda")) {
                        continue;
                    }
                    size_t pos = it.first.find(':');
                    if (pos != std::string::npos) {
                        std::string spec = it.first.substr(pos + 1);
                        size_t comma = spec.find(',');
                        std::string first = comma == std::string::npos ? spec : spec.substr(0, comma);
                        size_t slash = first.find('/');
                        if (slash != std::string::npos) {
                            first = first.substr(0, slash);
                        }
                        if (!first.empty()) {
                            fallbackDevice = "cuda:" + first;
                        }
                    }
                    break;
                }
                printf("[Fastllm] DeepSeek-V4.1 tensor parallel needs equal head shards "
                       "aligned to o_groups (got %d heads, %d ranks, o_groups=%d); "
                       "falling back to %s.\n",
                       num_attention_heads, ranks, o_groups, fallbackDevice.c_str());
                fflush(stdout);
                this->deviceMap = std::map<std::string, int>{{fallbackDevice, 1}};
                if (V41DeviceMapUsesMultiCuda(this->moeDeviceMap)) {
                    this->moeDeviceMap = this->deviceMap;
                }
                if (V41DeviceMapUsesMultiCuda(this->layeredMoeDeviceMap)) {
                    this->layeredMoeDeviceMap = this->deviceMap;
                }
            }
        }

        InitExecutionMode();
        LoadEngramMeta();
        InitVisionParams();
        InitDsparkParams();

        printf("[Fastllm] DeepSeek-V4.1: %d layers, %d experts (top-%d), kv sources = %d, index sources = %d, "
               "engram layers = %d%s, vision layers = %d\n",
               block_cnt, num_experts, num_experts_per_tok, (int)kv_source_layer_ids.size(),
               (int)index_source_layer_ids.size(), (int)engram_layer_ids.size(),
               engramMeta.loaded ? "" : " (engram meta NOT loaded)", vision_n_layers);
        fflush(stdout);
    }

    void DeepSeekV41Model::InitExecutionMode() {
        std::vector<std::string> placements;
        v41MoeCudaGraphCompatible = true;
        const std::string defaultDevice = V41Executor().GetFirstDeviceType();
        for (int layer = 0; layer < block_cnt; ++layer) {
            auto main = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
            if (main.empty()) main = defaultDevice;
            auto moe = SelectMoeDeviceForLayer(layer);
            if (moe.empty()) moe = main;
            placements.push_back(main);
            placements.push_back(moe);
            v41MoeCudaGraphCompatible &= !V41DeviceSpecUsesType(moe, "disk");
        }
        executionMode = ResolveExecutionMode(dsv41::loadOptions().gpu ? "gpu" : "hybrid", placements);
        printf("[Fastllm] DeepSeek-V4.1 execution mode: %s.\n", ExecutionModeName(executionMode));
        fflush(stdout);
    }

    // ==================== Engram 元数据 ====================

    void DeepSeekV41Model::BuildEngramPrimes() {
        // 与 engram.py::EngramLayout.from_args 一致：所有层共享一个 seen 集合，
        // 逐层、逐 n-gram 大小、逐 head 取"下一个未使用的素数"。
        engramMeta.primes.clear();
        engramMeta.offsets.clear();
        std::set<int64_t> seen;
        for (size_t l = 0; l < engram_layer_ids.size(); l++) {
            std::vector<int64_t> flat;
            for (int n = 0; n < engram_max_ngram_size - 1; n++) {
                int64_t current = (int64_t)engram_vocab_size - 1;
                for (int h = 0; h < engram_n_heads; h++) {
                    int64_t candidate = current + 1;
                    while (!V41IsPrime(candidate) || seen.count(candidate)) {
                        candidate++;
                    }
                    seen.insert(candidate);
                    current = candidate;
                    flat.push_back(candidate);
                }
            }
            std::vector<int64_t> offsets(flat.size(), 0);
            int64_t total = 0;
            for (size_t i = 0; i < flat.size(); i++) {
                offsets[i] = total;
                total += flat[i];
            }
            if (l < engram_num_embeddings.size()) {
                AssertInFastLLM(total == engram_num_embeddings[l],
                                "DeepSeekV41: engram prime layout mismatch (layer " + std::to_string(l) +
                                ": " + std::to_string(total) + " vs " + std::to_string(engram_num_embeddings[l]) + ").");
            }
            engramMeta.primes.push_back(flat);
            engramMeta.offsets.push_back(offsets);
        }
    }

    void DeepSeekV41Model::LoadEngramMeta() {
        engramMeta.loaded = false;
        if (engram_layer_ids.empty()) {
            return;
        }
        if (V41HasKey(this->weight, "gguf_architecture")) {
            // InitParams precedes weight loading. The integer hash tensors are
            // read verbatim after loading, never through JSON/double or FP32.
            auto found = this->weight.weight.find("engram_token_map.weight");
            if (found == this->weight.weight.end() || !found->second.cpuData) return;
            auto readIntegers = [&](const char *name, int type, size_t count, void *out) {
                Data &data = this->weight[name];
                AssertInFastLLM(data.dataType == DATA_GGUF_FORMAT && data.ggmlType == type &&
                    data.cpuData && data.Count(0) == count * (type == GGML_TYPE_I32 ? 4 : 8), std::string("Invalid GGUF Engram metadata: ") + name);
                memcpy(out, data.cpuData, count * (type == GGML_TYPE_I32 ? 4 : 8));
            };
            engramMeta.tokenMap.resize(found->second.Count(0) / sizeof(int32_t));
            readIntegers("engram_token_map.weight", GGML_TYPE_I32, engramMeta.tokenMap.size(), engramMeta.tokenMap.data());
            const size_t layers = engram_layer_ids.size(), cols = (engram_max_ngram_size - 1) * engram_n_heads;
            std::vector<int64_t> primes(layers * cols), offsets(layers * cols), multipliers(layers * engram_max_ngram_size);
            readIntegers("engram_primes.weight", GGML_TYPE_I64, primes.size(), primes.data());
            readIntegers("engram_offsets.weight", GGML_TYPE_I64, offsets.size(), offsets.data());
            readIntegers("engram_multipliers.weight", GGML_TYPE_I64, multipliers.size(), multipliers.data());
            engramMeta.primes.clear(); engramMeta.offsets.clear(); engramMeta.multipliers.clear();
            for (size_t i = 0; i < layers; ++i) {
                engramMeta.primes.emplace_back(primes.begin() + i * cols, primes.begin() + (i + 1) * cols);
                engramMeta.offsets.emplace_back(offsets.begin() + i * cols, offsets.begin() + (i + 1) * cols);
                engramMeta.multipliers.emplace_back(multipliers.begin() + i * engram_max_ngram_size,
                                                    multipliers.begin() + (i + 1) * engram_max_ngram_size);
                for (size_t j = 0; j < cols; ++j)
                    AssertInFastLLM(primes[i * cols + j] > 0 && offsets[i * cols + j] >= 0 &&
                        offsets[i * cols + j] <= engram_num_embeddings.at(i) - primes[i * cols + j],
                        "GGUF Engram hash range exceeds its lookup table.");
            }
            engramMeta.compressedVocabSize = engram_compressed_vocab_size;
            AssertInFastLLM(engram_pad_token_id >= 0 && engram_pad_token_id < engramMeta.tokenMap.size(),
                            "GGUF Engram pad token is out of range.");
            for (int token : engramMeta.tokenMap)
                AssertInFastLLM(token >= 0 && token < engram_compressed_vocab_size, "Invalid GGUF Engram token map.");
            engramMeta.padCompressedId = engramMeta.tokenMap[engram_pad_token_id];
            engramMeta.loaded = true;
            return;
        }
        std::string metaPath;
        if (V41HasKey(this->weight, "engram_meta_path")) {
            metaPath = this->weight.dicts["engram_meta_path"];
        } else if (V41HasKey(this->weight, "model_directory")) {
            metaPath = this->weight.dicts["model_directory"] + "engram_meta.json";
            if (!FileExists(metaPath)) {
                // 与 Python ensure_engram_meta 的只读模型目录回退路径一致。
#if defined(_WIN32) || defined(_WIN64)
                const char *homeDir = std::getenv("USERPROFILE");
#else
                const char *homeDir = std::getenv("HOME");
                if (homeDir == nullptr) {
                    const auto *user = getpwuid(getuid());
                    homeDir = user != nullptr ? user->pw_dir : nullptr;
                }
#endif
                if (homeDir != nullptr) {
                    const auto modelName = fs::absolute(metaPath)
                        .lexically_normal().parent_path().filename();
                    const auto cachedPath = fs::path(homeDir) / ".cache" / "fastllm" /
                        "engram" / (modelName.string() + "_engram_meta.json");
                    if (FileExists(cachedPath.string())) {
                        metaPath = cachedPath.string();
                    }
                }
            }
        }
        if (metaPath.empty()) {
            return;
        }
        std::ifstream fin(metaPath);
        if (!fin.good()) {
            printf("[Fastllm] DeepSeek-V4.1: engram meta file not found: %s\n", metaPath.c_str());
            return;
        }
        std::stringstream ss;
        ss << fin.rdbuf();
        std::string err;
        auto json = json11::Json::parse(ss.str(), err);
        AssertInFastLLM(err.empty() && json.is_object(), "DeepSeekV41: failed to parse engram meta " + metaPath);
        engramMeta.tokenMap.clear();
        for (auto &v : json["token_map"].array_items()) {
            engramMeta.tokenMap.push_back(v.int_value());
        }
        engramMeta.compressedVocabSize = json["compressed_vocab_size"].int_value();
        AssertInFastLLM(engram_compressed_vocab_size == 0 ||
                        engramMeta.compressedVocabSize == engram_compressed_vocab_size,
                        "DeepSeekV41: engram compressed vocab size mismatch (" +
                        std::to_string(engramMeta.compressedVocabSize) + " vs " +
                        std::to_string(engram_compressed_vocab_size) + ").");
        engramMeta.multipliers.clear();
        for (auto &row : json["multipliers"].array_items()) {
            std::vector<int64_t> values;
            for (auto &v : row.array_items()) {
                // JSON 数字用 double 存放，multiplier 上界约 2^63 / vocab / 2，精度不够；
                // 因此 Python 侧以字符串写出，这里兼容两种写法
                if (v.is_string()) {
                    values.push_back(std::strtoll(v.string_value().c_str(), nullptr, 10));
                } else {
                    values.push_back((int64_t)v.number_value());
                }
            }
            engramMeta.multipliers.push_back(values);
        }
        AssertInFastLLM(engramMeta.multipliers.size() == engram_layer_ids.size() &&
                        (int)engramMeta.tokenMap.size() > engram_pad_token_id,
                        "DeepSeekV41: engram meta is incomplete.");
        engramMeta.padCompressedId = engramMeta.tokenMap[engram_pad_token_id];
        BuildEngramPrimes();
        engramMeta.loaded = true;
    }

    // ==================== 权重映射 ====================

    std::map<std::string, std::vector<std::pair<std::string, DataType> > >
    DeepSeekV41Model::GetTensorMap(const std::vector<std::string> &tensorNames) {
        std::map<std::string, std::vector<std::pair<std::string, DataType> > > result;
        std::vector<std::string> ordinary;
        // engram.wkv 在真实权重里本来就是 F8_E4M3 + UE8M0 块 scale（block 32x32），
        // 默认会被解量化成启动 dtype（float16），权重体积翻倍。
        // FASTLLM_DSV41_ENGRAM_WKV_FP8=1 时按原样保留 FP8，不做任何重量化，
        // 数值上就是 checkpoint 里的那份权重（比解成 float16 少一次舍入）。
        // 只有伴随 .scale 张量存在时才生效，BF16 权重的迷你模型不受影响。
        // 默认开启：保留 checkpoint 里的 FP8 比解量化成 float16 少一次舍入，且省约 300 MB 显存。
        // FASTLLM_DSV41_ENGRAM_WKV_FP8=0 可退回解量化。
        static const bool wkvFp8 = V41EnvFlag("FASTLLM_DSV41_ENGRAM_WKV_FP8", true) && !V41ReferenceMathEnabled();
        std::set<std::string> tensorNameSet(tensorNames.begin(), tensorNames.end());
        // Hybrid single-GPU and serial PP keep complete projections on their
        // layer owner. TP/full-GPU and reference math retain their current layouts.
        bool compactMatrix = false, compactHead = false;
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (executionMode == ExecutionMode::Hybrid &&
            V41DeviceMapUsesCuda(deviceMap) && !V41DeviceMapUsesMultiCuda(deviceMap) &&
            !V41ReferenceMathEnabled() && std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr)
            CudaV41CompactCheckpointSupport(compactMatrix, compactHead);
        // Shard the original BF16 vocabulary once. Target and draft use the
        // same device pointers, not separate compressed copies of an FP32 head.
        if (executionMode == ExecutionMode::Hybrid && deviceMap.size() == 1 &&
            V41DeviceMapUsesMultiCuda(deviceMap) && !V41ReferenceMathEnabled() &&
            !std::getenv("FASTLLM_DSV41_DUMP_DIR")) {
            std::map<int, int> ratios;
            auto devices = ParseDeviceIds(deviceMap.begin()->first, "multicuda", ratios);
            if (devices.size() == 2 && std::is_sorted(devices.begin(), devices.end())) {
                CudaDeviceScope restore;
                compactHead = true;
                for (int device : devices) {
                    FastllmCudaSetDevice(device);
                    compactHead &= FastllmCudaRuntimeArch() >= 80;
                }
                compactMatrix = compactHead;
            }
        }
#endif
        auto compactCheckpoint = [&](const std::string &name, bool head) {
            auto dir = weight.dicts.find("model_directory");
            if (!(head ? compactHead : compactMatrix) || dir == weight.dicts.end()) return false;
            V41SafeTensorInfo source, scale;
            if (!V41FindSafeTensor(dir->second, name, source) || source.shape.size() != 2) return false;
            if (head) return source.dtype == "BF16";
            // The TP draft may use the separate fused BF16 attention path.
            if (V41DeviceMapUsesMultiCuda(deviceMap) && !V41StartsWith(name, "layers.")) return false;
            const std::string scaleName = name.substr(0, name.size() - strlen("weight")) + "scale";
            return source.dtype == "F8_E4M3" && V41FindSafeTensor(dir->second, scaleName, scale) &&
                (scale.dtype == "F8_E8M0" || scale.dtype == "U8") && scale.shape.size() == 2 &&
                source.shape[0] == scale.shape[0] * 32 && source.shape[1] == scale.shape[1] * 32;
        };
        auto markQuantizedLinear = [&](const std::string &name) {
            quantizedLinearNames.insert(name);
            if (V41EndsWith(name, ".w1.weight")) {
                quantizedLinearNames.insert(name.substr(0, name.size() - strlen("w1.weight")) + "gateup.weight");
            }
        };
        // FastLLM exports keep scales inside each quantized weight. Preserve
        // the source activation boundaries even when the separate .scale
        // tensors are absent, or weights were requantized to Q2/Q4.
        auto activationNames = this->weight.dicts.find("fastllm_activation_quantized_linears");
        if (activationNames != this->weight.dicts.end()) {
            std::string error;
            auto names = json11::Json::parse(activationNames->second, error);
            AssertInFastLLM(error.empty() && names.is_array(),
                            "DeepSeekV41: invalid exported activation quantization metadata.");
            for (const auto &name : names.array_items()) {
                AssertInFastLLM(name.is_string(),
                                "DeepSeekV41: exported activation quantization names must be strings.");
                if (tensorNameSet.count(name.string_value())) {
                    markQuantizedLinear(name.string_value());
                }
            }
        }
        if (V41HasKey(this->weight, "gguf_architecture")) {
            // GSQ/RCO requantizes checkpoint weights, but the original model's
            // block-32 activation quantization remains part of its arithmetic.
            for (const auto &name : tensorNames) {
                if (V41EndsWith(name, ".attn.wq_a.weight") || V41EndsWith(name, ".attn.wq_b.weight") ||
                    V41EndsWith(name, ".attn.wkv.weight") || V41EndsWith(name, ".attn.wo_a.weight") ||
                    V41EndsWith(name, ".attn.wo_b.weight") || V41EndsWith(name, ".attn.indexer.wq_b.weight") ||
                    V41EndsWith(name, ".engram.wkv.weight") ||
                    ((name.find(".ffn.experts.") != std::string::npos || name.find(".ffn.shared_experts.") != std::string::npos) &&
                     (V41EndsWith(name, ".w1.weight") || V41EndsWith(name, ".w2.weight") || V41EndsWith(name, ".w3.weight"))))
                    markQuantizedLinear(name);
            }
        }
        for (const std::string &name : tensorNames) {
            if (V41EndsWith(name, ".weight") &&
                tensorNameSet.count(name.substr(0, name.size() - strlen("weight")) + "scale")) {
                markQuantizedLinear(name);
            }
        }
        for (const std::string &name : tensorNames) {
            // DSpark 草稿层：只有开启投机解码时才加载（默认跳过，省下约 30 GB 权重）
            if (V41StartsWith(name, "mtp.")) {
                if (!DsparkTensorNeeded(name)) {
                    continue;
                }
                if (V41EndsWith(name, ".confidence_head.proj.weight")) {
                    // 置信度是调度用的概率而不是激活，参考实现用 fp32 计算
                    result[name].push_back({name, DataType::FLOAT32});
                    continue;
                }
                // markov head 的两张表都保持 checkpoint 的 BF16：一来不做多余的重量化，
                // 二来融合的 markov kernel 要求 embed 与 head 的 dtype 一致（各 66 MB）
                if (V41EndsWith(name, ".markov_head.embed.weight") ||
                    V41EndsWith(name, ".markov_head.head.weight")) {
                    result[name].push_back({name, DataType::BFLOAT16});
                    continue;
                }
                // 其余（attn_sink / gate.bias / gate.weight / 线性层）走下面的通用规则
            }
            // 视觉编码器：线性层权重走通用映射（float16），其余（norm / bias / 分隔符嵌入）保持 float32
            if (IsVisionTensor(name)) {
                if (!VisionEnabled()) {
                    continue;
                }
                if (V41EndsWith(name, ".weight") && this->weight.GetWeightType(name) == WeightType::LINEAR) {
                    ordinary.push_back(name);
                } else {
                    result[name].push_back({name, DataType::FLOAT32});
                }
                continue;
            }
            if (name == "head.weight" && !quantizedLinearNames.count(name)) {
                // The original ParallelHead promotes the BF16 checkpoint
                // weight to FP32 and returns FP32 logits without BF16 rounding.
                // BF16 checkpoint values are retained exactly; only storage
                // shrinks. The head still accumulates and emits FP32 logits.
                result[name].push_back({name, compactCheckpoint(name, true) ? DataType::BFLOAT16 : DataType::FLOAT32});
                continue;
            }
            if (V41EndsWith(name, ".attn.wkv.weight") && quantizedLinearNames.count(name)) {
                // V4's unquantized-KV exception must not dequantize the V4.1
                // checkpoint to FP16: small weights lose exponent range.
                result[name].push_back({name, DataType::FP8_E4M3});
                continue;
            }
            if (V41EndsWith(name, ".attn.wo_a.weight")) {
                // The original converter dequantizes this grouped projection
                // to BF16, while retaining its explicit activation quantizer.
                result[name].push_back({name, compactCheckpoint(name, false) ? DataType::FP8_E4M3 : DataType::BFLOAT16});
                continue;
            }
            // 磁盘表复用通用惰性加载；常驻表保留紧凑 UE8M0 scale，避免展开整张 scale 表。
            if (name.find(".engram.embed.") != std::string::npos) {
                if (this->ngramDevice == "disk" && V41EndsWith(name, ".weight")) {
                    result[name].push_back({name, DataType::FP8_E4M3});
                    this->ngramWeights.insert(name);
                }
                continue;
            }
            if (wkvFp8 && V41EndsWith(name, ".engram.wkv.weight") &&
                tensorNameSet.count(name.substr(0, name.size() - strlen("weight")) + "scale") > 0) {
                result[name].push_back({name, DataType::FP8_E4M3});
                continue;
            }
            if (name.find(".engram.q_weight") != std::string::npos ||
                name.find(".engram.k_weight") != std::string::npos ||
                V41EndsWith(name, ".attn_sink") ||
                name.find(".ffn.gate.bias") != std::string::npos) {
                result[name].push_back({name, DataType::FLOAT32});
                continue;
            }
            if (V41EndsWith(name, ".ffn.gate.weight") ||
                name.find(".attn.compressor.wkv.weight") != std::string::npos ||
                name.find(".attn.compressor.wgate.weight") != std::string::npos) {
                result[name].push_back({name, DataType::FLOAT32});
                continue;
            }
            if (name.find(".attn.indexer.wk.weight") != std::string::npos ||
                name.find(".attn.indexer.weights_proj.weight") != std::string::npos) {
                result[name].push_back({name, DataType::BFLOAT16});
                continue;
            }
            ordinary.push_back(name);
        }
        auto mapped = basellm::GetTensorMap(ordinary);
        for (auto &it : mapped) {
            if (V41ReferenceMathEnabled() &&
                it.first.find(".ffn.shared_experts.") != std::string::npos &&
                quantizedLinearNames.count(it.first)) {
                // Preserve checkpoint block scales and block-32 accumulation.
                for (auto &target : it.second) target.second = DataType::FP8_E4M3;
            }
            result[it.first] = it.second;
        }
        if (V41DeviceMapUsesCuda(this->deviceMap) &&
            !V41DeviceMapUsesMultiCuda(this->deviceMap) &&
            !V41ReferenceMathEnabled() &&
            std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr) {
            // Place PP projections as they finish loading. Keeping every
            // attention/head source on the host until the first forward makes
            // them coexist with NUMA expert registration, despite their final
            // placement being CUDA. Shared gate/up inputs must remain on CPU
            // until the existing merge rule has consumed both halves.
            for (const auto &entry : result) {
                for (const auto &target : entry.second) {
                    const std::string &name = target.first;
                    if (name.find(".experts.") != std::string::npos ||
                        name.find(".shared_experts.") != std::string::npos ||
                        IsVisionTensor(name) || weight.GetWeightType(name) != WeightType::LINEAR)
                        continue;
                    int layer = -1;
                    if (name == "head.weight" || V41StartsWith(name, "mtp.")) layer = block_cnt - 1;
                    else if (V41StartsWith(name, "layers.")) sscanf(name.c_str(), "layers.%d.", &layer);
                    if (layer >= 0 && layer < block_cnt) AddSpecialWeight(name, "linear", layer);
                }
            }
        }
        return result;
    }

    void DeepSeekV41Model::LinearWithActivationQuant(Data &input, const std::string &weightName,
                                                    Data &output, bool replicated, Data *scratch,
                                                    bool inputQuantized, Data *reductionScratch,
                                                    bool preserveQuantizedInput, bool decodeProjection) {
        Data local;
        Data *source = &input;
        bool weightOnlyInput = false;
#ifdef USE_CUDA
        if (!inputQuantized && weightName.find(".attn.") != std::string::npos)
            weightOnlyInput = CudaV41UsesWeightOnlyInput(input, weight[weightName], v41AttentionLogicalRows);
#endif
        if (quantizedLinearNames.count(weightName)) {
#ifdef USE_CUDA
            // Materialize a quantized operand shared by sibling projections before trying fusion.
            auto tryProjection = [&] {
                return !weightOnlyInput && !replicated && !V41ReferenceMathEnabled() &&
                    !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
                    TryCudaV41QuantizedProjection(*source, weight[weightName], output, reductionScratch,
                        v41AttentionLogicalRows, decodeProjection && (V41EndsWith(weightName, ".attn.wq_b.weight") ||
                                                                      V41EndsWith(weightName, ".attn.wo_b.weight")));
            };
            if ((!preserveQuantizedInput || inputQuantized) && tryProjection()) return;
#endif
            if (!inputQuantized && (!weightOnlyInput || scratch != nullptr)) {
                // A caller may reuse the quantized scratch in a different
                // projection even when this W8A16 GEMM consumes BF16 directly.
                Data *quantized = scratch != nullptr ? scratch : &local;
                V41Executor().Run("DeepSeekV41QuantizeActivation", {{"input", &input}, {"output", quantized}}, {}, {});
                if (!weightOnlyInput) source = quantized;
            }
#ifdef USE_CUDA
            if (preserveQuantizedInput && !inputQuantized && tryProjection()) return;
#endif
#ifdef USE_CUDA
            // Keep checkpoint block boundaries when checking numerical alignment.
            // A full-K GEMM can cross a BF16 rounding boundary even though both
            // its operands are exactly representable after dequantization.
            static const bool block32 = V41ReferenceMathEnabled();
            if (block32 && !replicated && !source->multiDeviceData &&
                !weight[weightName].multiDeviceData &&
                FastllmCudaDeepSeekV41LinearBlock32(*source, weight[weightName], output)) {
                return;
            }
#endif
        }
#ifdef USE_CUDA
        if (V41ReferenceMathEnabled() && !replicated &&
            FastllmCudaV41ReferenceLinear(*source,weight[weightName],output,1,source->dataType==DataType::BFLOAT16)) return;
        if (replicated &&
            (V41EndsWith(weightName, ".engram.wkv.weight") ||
             (V41EndsWith(weightName, ".ffn.shared_experts.gateup.weight") &&
              // During hybrid verification only the MoE owner waits for
              // CPU routes. Keep the shared gate local so its peer can
              // finish independently of the resident expert CTA waves.
              !(executionMode == ExecutionMode::Hybrid && decodeProjection &&
                source->multiDeviceDatas.size() == 2 && source->IsTensorParallelReplicated() &&
                !source->dims.empty() && source->dims.back() > 0 &&
                source->Count(0) / source->dims.back() <= 8 && FastllmCudaRuntimeArch() == 120))) &&
            !V41ReferenceMathEnabled() &&
            TryCudaV41ReplicatedRowLinear(*source, weight[weightName], output, true, reductionScratch)) return;
#endif
        // Match RowParallelLinear: each local GEMM rounds to the activation
        // dtype, the collective sums in FP32, and only its result rounds back.
#ifdef USE_CUDA
        if (source->IsTensorParallelSharded() &&
            weight[weightName].tpLinearType == TP_LINEAR_COLUMN &&
            (source->dataType == DataType::BFLOAT16 || source->dataType == DataType::FLOAT16)) {
            Data localReduction;
            Data &sum = reductionScratch != nullptr ? *reductionScratch : localReduction;
            if (MultiCudaLinearColumnLocal(*source, weight[weightName], *GetEmptyData(), output)) {
                // The custom collective accumulates half/BF16 operands in
                // FP32 and rounds only once. Avoid the two staging casts and
                // halve communication bytes when that exact path is available.
                if (MultiCudaTryReduceReplicatedFp32Accumulated(output)) return;
                ToDataType(output, sum, DataType::FLOAT32);
                AssertInFastLLM(MultiCudaReduceReplicated(sum), "V4.1 FP32 TP reduction failed.\n");
                ToDataType(sum, output, source->dataType);
                return;
            }
        }
#endif
        Linear(*source, weight[weightName], Data(), output, replicated);
    }

    bool DeepSeekV41Model::DsparkPrepareQkv(int stage, const Data &input, Data &inputQuant,
                                           Data &raw, Data &qNorm, Data &qQuant, Data &kv, bool inputQuantized,
                                           Data *joinedWeight) {
#ifdef USE_CUDA
        const std::string pre = "mtp." + std::to_string(stage) + ".attn.";
        if (!V41QuantizedMathEnabled() ||
            !quantizedLinearNames.count(pre + "wq_a.weight") ||
            !quantizedLinearNames.count(pre + "wkv.weight") ||
            !quantizedLinearNames.count(pre + "wq_b.weight")) return false;
        // A request-owned graph cache allows Q/KV to share one projection.
        // Eager execution retains the separate GEMM shapes when no cache is supplied.
        // Activation quantization and normalization retain their original boundaries.
        return TryCudaV41QkvPrepare(input, weight[pre + "wq_a.weight"], weight[pre + "wkv.weight"],
            weight[pre + "q_norm.weight"], weight[pre + "kv_norm.weight"], rms_norm_eps,
            inputQuant, raw, qNorm, qQuant, kv, inputQuantized, joinedWeight, true);
#else
        return false;
#endif
    }

    bool DeepSeekV41Model::MoveSpecialWeightToCudaIfNeeded(
            const std::string &weightName, Data &data) const {
        if (basellm::MoveSpecialWeightToCudaIfNeeded(weightName, data)) {
            return true;
        }
#ifdef USE_CUDA
        // The loader calls this after conversion and after a merge has finished.
        // Release dense weights' host copies now instead of retaining them next
        // to all NUMA experts until warmup. Only handle known single-GPU/PP
        // consumers; TP, embeddings and auxiliary branches keep their existing
        // preparation paths. In particular, never move w1/w3 merge inputs.
        if (deviceMap.empty() || block_cnt <= 0 ||
            V41ReferenceMathEnabled() || data.isDiskWeight || data.isFake ||
            !data.isModelWeight || data.dataDevice != DataDevice::CPU ||
            data.cpuData == nullptr || data.multiDeviceData || !data.numasData.empty()) {
            return false;
        }
        int layer = block_cnt - 1;
        if (weightName != "head.weight" && weightName != "norm.weight") {
            if (!V41StartsWith(weightName, "layers.")) return false;
            const size_t end = weightName.find('.', 7);
            if (end == std::string::npos || end == 7) return false;
            layer = 0;
            for (size_t i = 7; i < end; ++i) {
                const char c = weightName[i];
                if (c < '0' || c > '9' || layer > (INT_MAX - (c - '0')) / 10) return false;
                layer = layer * 10 + c - '0';
            }
            if (layer >= block_cnt) return false;
            const std::string suffix = weightName.substr(end + 1);
            static const std::set<std::string> denseWeights = {
                "attn.attn_sink", "attn.compressor.norm.weight",
                "attn.compressor.wgate.weight", "attn.compressor.wkv.weight",
                "attn.indexer.k_norm.weight", "attn.indexer.weights_proj.weight",
                "attn.indexer.wk.weight", "attn.indexer.wq_b.weight",
                "attn.kv_norm.weight", "attn.q_norm.weight", "attn.wkv.weight",
                "attn.wo_a.weight", "attn.wo_b.weight", "attn.wq_a.weight", "attn.wq_b.weight",
                "attn_norm.weight", "engram.k_weight", "engram.q_weight", "engram.wkv.weight",
                "ffn.gate.bias", "ffn.gate.weight", "ffn.shared_experts.gateup.weight",
                "ffn.shared_experts.w2.weight", "ffn_norm.weight",
                "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
                "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"
            };
            if (!denseWeights.count(suffix) ||
                (V41StartsWith(suffix, "ffn.shared_experts.") && !GetCudaSharedExpert())) {
                return false;
            }
        }
        const std::string device = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
        if (!V41StartsWith(device, "cuda:")) return false;
        std::map<int, int> ratios;
        const std::vector<int> devices = ParseDeviceIds(device, "cuda", ratios);
        if (devices.size() != 1) return false;
        data.ToDevice(DataDevice::CUDA, devices);
        return true;
#else
        return false;
#endif
    }

    void DeepSeekV41Model::OnModelWeightsLoaded() {
        if (V41HasKey(this->weight, "gguf_architecture")) LoadEngramMeta();
        if (V41HasKey(this->weight, "gguf_architecture") && V41HasKey(this->weight, "ple.layers")) {
            // Upstream GGUF exports the exact FP32 product of the old BF16
            // q/k parameters. Keep the existing kernels' q*k expression by
            // using the imported product as q and a neutral k.
            for (int layer : engram_layer_ids) {
                const std::string prefix = "layers." + std::to_string(layer) + ".engram.";
                auto q = weight.weight.find(prefix + "q_weight");
                AssertInFastLLM(q != weight.weight.end() && q->second.dataType == FLOAT32 &&
                    q->second.Count(0) == (uint64_t)hc_mult * embed_dim,
                    "DeepSeekV41: invalid upstream Engram gate.");
                if (!weight.weight.count(prefix + "k_weight"))
                    weight[prefix + "k_weight"].CopyFrom(Data(FLOAT32, q->second.dims,
                        std::vector<float>(q->second.Count(0), 1.0f)));
            }
        }
        v41TargetHeadWeights.reset();
        v41DsparkAttentionWeights.clear();
        if (engram_layer_ids.empty()) {
            return;
        }
        AssertInFastLLM(V41HasKey(this->weight, "model_directory"),
                        "DeepSeekV41: model directory is unknown, can't load engram tables.");
        std::string dir = this->weight.dicts["model_directory"];
        auto external = this->weight.dicts.find("engram_table_dir");
        if (external != this->weight.dicts.end() && !external->second.empty()) dir = external->second;
        if (const char *env = std::getenv("FASTLLM_DSV41_ENGRAM_PATH"))
            if (*env) dir = env;
        if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
        LoadTables(dir, V41HasKey(this->weight, "gguf_architecture"));
    }

    void DeepSeekV41Model::LoadTables(const std::string &dir, bool fromGGUF) {
        if (engram_layer_ids.empty()) return;
        V41EngramMadviseCfg madviseCfg = V41EngramMadvise();
        deferredEngram.clear();
        engramTables.clear();
        for (size_t l = 0; l < engram_layer_ids.size(); l++) {
            int layer = engram_layer_ids[l];
            std::string base = "layers." + std::to_string(layer) + ".engram.embed.";
            auto table = std::make_shared<V41EngramTable>();
            if (fromGGUF) {
            auto gguf = this->weight.weight.find(base + "weight");
            if (gguf != this->weight.weight.end() && gguf->second.dataType == DATA_GGUF_FORMAT) {
                Data &embedding = gguf->second;
                AssertInFastLLM(embedding.dims.size() == 2 &&
                    embedding.dims[0] == engram_num_embeddings.at(l) && embedding.dims[1] == engram_head_dim &&
                    !embedding.IsRepacked && GGUFSupportsHostEmbedding(ggml_type(embedding.ggmlType), embedding.dims[1]),
                    "DeepSeekV41: invalid GGUF Engram lookup table shape or unsupported row type " +
                    std::to_string(embedding.ggmlType) + ".");
                table->rows = embedding.dims[0]; table->dim = embedding.dims[1];
                table->ggufWeight = &embedding;
                if (embedding.isDiskWeight) {
                    table->diskWeight = &embedding;
                    // Prompt chunks can submit tens of thousands of random rows.
                    // Leave threads for the expert reader when it shares the SSD.
                    const int readers = std::clamp(GetThreads() / (GetMoeCpuCacheBytes() ? 2 : 1), 4, 32);
                    table->diskValueReader = std::make_unique<DiskEmbeddingRowReader>(embedding, 0, readers);
                } else AssertInFastLLM(embedding.cpuData != nullptr, "GGUF Engram requires host lookup storage.");
                engramTables.push_back(std::static_pointer_cast<void>(table));
                printf("[Fastllm] DeepSeek-V4.1: engram table for layer %d ready (%s, %s).\n",
                       layer, ggml_type_name(ggml_type(embedding.ggmlType)), embedding.isDiskWeight ? "disk" : "CPU");
                continue;
            }
            }
            if (this->ngramDevice == "disk") {
                Data &embedding = this->weight[base + "weight"];
                AssertInFastLLM(embedding.isDiskWeight && embedding.cpuData == nullptr &&
                                embedding.dataType == DataType::FP8_E4M3 && embedding.dims.size() == 2 &&
                                embedding.dims[1] == engram_head_dim && embedding.blockK == 1 &&
                                embedding.blockM > 0 && embedding.dims[1] % embedding.blockM == 0 &&
                                embedding.diskWeightParts.size() == 2,
                                "DeepSeekV41: invalid disk engram table " + base + "weight");
                table->rows = embedding.dims[0];
                table->dim = embedding.dims[1];
                table->scaleBlock = embedding.blockM;
                table->diskWeight = &embedding;
                auto scalePart = embedding.diskWeightParts[1];
                AssertInFastLLM(scalePart.isScalePart && scalePart.sourceDataType == DataType::INT8 &&
                                scalePart.bytes == (uint64_t)table->rows * (table->dim / table->scaleBlock),
                                "DeepSeekV41: invalid disk engram scale " + base + "scale");
                scalePart.isScalePart = false;
                table->diskScale = Data(DataType::INT8, scalePart.dims);
                table->diskScale.isDiskWeight = true;
                table->diskScale.weightType = WeightType::EMBEDDING;
                table->diskScale.diskWeightParts.push_back(std::move(scalePart));
                if (executionMode == ExecutionMode::Hybrid) {
                    // Read values and scales concurrently without a resident row cache.
                    table->diskValueReader = std::make_unique<DiskEmbeddingRowReader>(embedding, 0);
                    table->diskScaleReader = std::make_unique<DiskEmbeddingRowReader>(table->diskScale, 0);
                }
                printf("[Fastllm] DeepSeek-V4.1: engram table for layer %d ready (disk).\n", layer);
                engramTables.push_back(std::static_pointer_cast<void>(table));
                continue;
            }
            V41SafeTensorInfo weightInfo, scaleInfo;
            AssertInFastLLM(V41FindSafeTensor(dir, base + "weight", weightInfo) &&
                            V41FindSafeTensor(dir, base + "scale", scaleInfo),
                            "DeepSeekV41: can't locate engram table " + base + "weight in " + dir);
            AssertInFastLLM(weightInfo.dtype == "F8_E4M3" && weightInfo.shape.size() == 2 &&
                            (scaleInfo.dtype == "F8_E8M0" || scaleInfo.dtype == "U8") &&
                            scaleInfo.shape.size() == 2 && scaleInfo.shape[0] == weightInfo.shape[0] &&
                            weightInfo.shape[1] % scaleInfo.shape[1] == 0,
                            "DeepSeekV41: unsupported engram table format for " + base + "weight");
            table->rows = weightInfo.shape[0];
            table->dim = (int)weightInfo.shape[1];
            table->scaleBlock = (int)(weightInfo.shape[1] / scaleInfo.shape[1]);
            AssertInFastLLM(table->dim == engram_head_dim && weightInfo.bytes == (uint64_t)table->rows * table->dim &&
                            scaleInfo.bytes == (uint64_t)table->rows * (table->dim / table->scaleBlock),
                            "DeepSeekV41: engram table byte count mismatch for " + base + "weight");
            if (dsv41::loadOptions().mapEngram && ngramDevice == "cpu") {
                if (V41MapTable(weightInfo, table->mmapData, table->mmapDataLen, table->data) &&
                    V41MapTable(scaleInfo, table->mmapScale, table->mmapScaleLen, table->scale)) {
                    V41MadviseRandom(table->data, weightInfo.bytes);
                    V41MadviseRandom(table->scale, scaleInfo.bytes);
                    printf("[Fastllm] DeepSeek-V4.1: mapped read-only Engram for layer %d.\n", layer);
                    engramTables.push_back(table);
                    continue;
                }
                // Release partial mappings before falling back to the resident reader.
                const int64_t rows = table->rows;
                const int dim = table->dim, block = table->scaleBlock;
                table = std::make_shared<V41EngramTable>();
                table->rows = rows; table->dim = dim; table->scaleBlock = block;
            }
            printf("[Fastllm] DeepSeek-V4.1: loading engram table for layer %d (%.1f GB, resident%s%s)...\n",
                   layer, (weightInfo.bytes + scaleInfo.bytes) / 1e9,
                   madviseCfg.random ? " +random" : "", madviseCfg.hugePage ? " +hugepage" : "");
            fflush(stdout);
            {
                uint8_t *dataPtr = nullptr, *scalePtr = nullptr;
                bool anon = V41AllocAnon(weightInfo.bytes, madviseCfg.hugePage, table->mmapData, table->mmapDataLen, dataPtr) &&
                            V41AllocAnon(scaleInfo.bytes, madviseCfg.hugePage, table->mmapScale, table->mmapScaleLen, scalePtr);
                if (!anon) {
                    table->dataStorage.resize(weightInfo.bytes);
                    table->scaleStorage.resize(scaleInfo.bytes);
                    dataPtr = table->dataStorage.data();
                    scalePtr = table->scaleStorage.data();
                }
                // Engram lookups are shared by all workers. Avoid concentrating
                // the two large tables on the socket of the first reader.
                if (anon && ngramDevice == "cpu") {
                    const auto &topology = host::topology();
                    const int shards = topology.shards(GetThreads());
                    if (shards > 1) {
                        host::NodeSet set;
                        for (int i = 0; i < shards; ++i) set.add(topology.nodes[i]);
                        set.bind(dataPtr, weightInfo.bytes, false, true);
                        set.bind(scalePtr, scaleInfo.bytes, false, true);
                    }
                }
                // Anonymous mappings commit on first touch. Read directly into
                // the final NUMA layout, but leave enough pages untouched to
                // accommodate the host homes that Exchange will retire.
                uint64_t tail = 0;
                if (anon && !fromGGUF && ngramDevice == "cpu")
                    tail = std::min(weightInfo.bytes, dsv41::loadOptions().exchangeBudget / engram_layer_ids.size());
                const uint64_t head = weightInfo.bytes - tail;
                dsv41::readRange(weightInfo.fileName, weightInfo.offset, dataPtr, head);
                if (tail) deferredEngram.emplace_back([weightInfo, dataPtr, head, tail] {
                    dsv41::readRange(weightInfo.fileName, weightInfo.offset + head, dataPtr + head, tail);
                });
                dsv41::readRange(scaleInfo.fileName, scaleInfo.offset, scalePtr, scaleInfo.bytes);
                table->data = dataPtr;
                table->scale = scalePtr;
            }
            if (madviseCfg.random) {
                // 表是按哈希随机访问的，顺序预读只会白白占用内存带宽 / 页缓存
                V41MadviseRandom(table->data, weightInfo.bytes);
                V41MadviseRandom(table->scale, scaleInfo.bytes);
            }
#ifdef USE_CUDA
            if (this->ngramDevice == "cuda") {
                // Weight loading precedes the first forward, so the executor's
                // TP device list may not have been initialized yet.
                ApplyDeviceMap(this->deviceMap, 1, block_cnt);
                table->gpuDevices = V41TpDevices(this->deviceMap);
                if (!table->gpuDevices.empty()) {
                    table->gpuTable = FastllmCudaV41CreateEngram(table->gpuDevices,
                        table->data, table->scale, table->rows, table->dim, table->scaleBlock);
                }
                printf("[Fastllm] DeepSeek-V4.1: layer %d Engram %s.\n", layer,
                    table->gpuTable ? "sharded GPU table ready" :
                    "using CPU fallback (GPU topology or capacity unavailable)");
                fflush(stdout);
            }
#endif
            engramTables.push_back(std::static_pointer_cast<void>(table));
        }
        if (deferredEngram.empty()) printf("[Fastllm] DeepSeek-V4.1: engram tables ready.\n");
        fflush(stdout);
    }

    // ==================== Engram 前向 ====================

    bool DeepSeekV41EngramMeta::AppendVerifyHashParameters(int layer, int ngram, int heads, int64_t tableRows,
                                                           std::vector<int64_t> &parameters) const {
        if (layer < 0 || size_t(layer) >= multipliers.size() || size_t(layer) >= primes.size() ||
            size_t(layer) >= offsets.size() || ngram < 2 || ngram > 9 || heads <= 0) return false;
        const size_t cols = size_t(ngram - 1) * heads;
        const auto &m = multipliers[layer], &p = primes[layer], &o = offsets[layer];
        if (m.size() != size_t(ngram) || p.size() != cols || o.size() != cols) return false;
        for (size_t i = 0; i < cols; ++i)
            if (p[i] <= 0 || o[i] < 0 || o[i] > tableRows - p[i]) return false;
        parameters.insert(parameters.end(), m.begin(), m.end());
        parameters.insert(parameters.end(), p.begin(), p.end());
        parameters.insert(parameters.end(), o.begin(), o.end());
        return true;
    }

    namespace {
        // 预取线程不持有 model，只需要元数据与两个尺寸。
        void V41ComputeEngramHashes(const DeepSeekV41EngramMeta &engramMeta, int engramLayerIndex,
                                    int maxNgram, int heads,
                                    const std::vector<int> &history, int startPos, int seqlen,
                                    std::vector<int64_t> &rows) {
        const int cols = (maxNgram - 1) * heads;
        const auto &multipliers = engramMeta.multipliers[engramLayerIndex];
        const auto &primes = engramMeta.primes[engramLayerIndex];
        const auto &offsets = engramMeta.offsets[engramLayerIndex];
        rows.assign((size_t)seqlen * cols, 0);
        std::vector<int64_t> tokens(maxNgram);
        for (int i = 0; i < seqlen; i++) {
            int pos = startPos + i;
            bool blocked = false;
            for (int shift = 0; shift < maxNgram; shift++) {
                int p = pos - shift;
                int source = p >= 0 ? history[p] : -1;
                blocked = blocked || p < 0 || source < 0;
                tokens[shift] = blocked ? engramMeta.padCompressedId : source;
            }
            // rolling XOR：第 i 步之后的值是 (i+1)-gram 的哈希
            uint64_t rolling = (uint64_t)tokens[0] * (uint64_t)multipliers[0];
            for (int n = 1; n < maxNgram; n++) {
                rolling ^= (uint64_t)tokens[n] * (uint64_t)multipliers[n];
                int64_t signedRolling = (int64_t)rolling;
                for (int h = 0; h < heads; h++) {
                    int col = (n - 1) * heads + h;
                    int64_t prime = primes[col];
                    int64_t bucket = signedRolling % prime;
                    if (bucket < 0) {
                        bucket += prime;   // Python 取模语义
                    }
                    rows[(size_t)i * cols + col] = offsets[col] + bucket;
                }
            }
        }
        }

        // 片段的历史窗口快照：预取线程不引用请求状态，只看这份副本，
        // 这样即使前向提前退出、请求被回收，后台线程也不会读到失效内存。
        struct V41EngramSegSnapshot {
            std::vector<int> history;   // [startPos - maxNgram + 1, startPos + seqlen) 的副本，索引已平移
            int startPos = 0;           // 平移后的起点
            int seqlen = 0;
            int offset = 0;             // 在整批里的 token 偏移

            V41EngramSegSnapshot(const std::vector<int> &source, int start, int tokens,
                                 int maxNgram, int tokenOffset = 0)
                : seqlen(tokens), offset(tokenOffset) {
                const int lo = std::max(0, start - maxNgram + 1);
                const int hi = std::min(int(source.size()), start + tokens);
                history.assign(source.begin() + lo, source.begin() + std::max(lo, hi));
                startPos = start - lo;
            }
        };

        std::vector<V41EngramSegSnapshot> V41SnapshotSegments(const std::vector<DeepSeekV41Segment> &segments,
                                                              int maxNgram) {
            std::vector<V41EngramSegSnapshot> ret;
            ret.reserve(segments.size());
            for (const auto &seg : segments) {
                ret.emplace_back(seg.state->engramHistory, seg.startPos, seg.seqlen, maxNgram, seg.offset);
            }
            return ret;
        }

        // 由快照算出整批的行号与 mask（dead token）。lo > 0 时窗口内不会出现 p < 0，
        // lo == 0 时窗口就是原始历史，两种情况下平移都不改变语义。
        void V41BuildEngramInputs(const DeepSeekV41EngramMeta &meta, int engramLayerIndex,
                                  int maxNgram, int heads,
                                  const std::vector<V41EngramSegSnapshot> &snapshots, int total,
                                  std::vector<int64_t> &rows, std::vector<float> &maskValues, bool &hasDead) {
            const int cols = (maxNgram - 1) * heads;
            rows.clear();
            rows.reserve((size_t)total * cols);
            maskValues.assign(total, 1.0f);
            hasDead = false;
            std::vector<int64_t> segRows;
            for (const V41EngramSegSnapshot &seg : snapshots) {
                V41ComputeEngramHashes(meta, engramLayerIndex, maxNgram, heads,
                                       seg.history, seg.startPos, seg.seqlen, segRows);
                rows.insert(rows.end(), segRows.begin(), segRows.end());
                for (int i = 0; i < seg.seqlen; i++) {
                    if (seg.history[seg.startPos + i] < 0) {
                        maskValues[seg.offset + i] = 0.0f;
                        hasDead = true;
                    }
                }
            }
        }

        // 常驻线程池上的一段 token 区间
        struct V41EngramGatherOp : MultiThreadBaseOp {
            const std::function<void(int, int)> *worker;
            int st, end;
            V41EngramGatherOp(const std::function<void(int, int)> *worker, int st, int end)
                : worker(worker), st(st), end(end) {}
            void Run() override {
                (*worker)(st, end);
            }
        };

        // CPU-only: safe on the prefetch worker without touching CUDA streams or
        // the global AliveThreadPool used concurrently by NUMA MoE.
        void V41GatherGgufEngramRows(const V41EngramTable &table,
                const std::vector<int64_t> &rows, uint16_t *dst,
                const DiskEmbeddingRowReader::Ticket *pending = nullptr) {
            const int dim = table.dim;
            const size_t rowBytes = ggml_row_size(ggml_type(table.ggufWeight->ggmlType), dim);
            const auto decode = ggml_type_to_float(ggml_type(table.ggufWeight->ggmlType));
            AssertInFastLLM(decode != nullptr, "DeepSeekV41: unsupported GGUF Engram row type.");
            for (int64_t row : rows) {
                AssertInFastLLM(row >= 0 && row < table.rows && row <= INT32_MAX,
                                "DeepSeekV41: GGUF Engram hash out of range.");
            }
            DiskEmbeddingRowReader::Ticket read;
            const uint8_t *source = table.ggufWeight->cpuData;
            if (table.diskValueReader) {
                if (!pending) {
                    read = table.diskValueReader->ReadAsync(std::vector<int32_t>(rows.begin(), rows.end()));
                    pending = &read;
                }
                const auto &values = pending->values.get();
                AssertInFastLLM(values.size() == rows.size() * rowBytes,
                                "DeepSeekV41: GGUF Engram row size mismatch.");
                source = values.data();
            }
            // Expand only selected rows; the full lookup table stays packed.
            std::vector<float> decoded(dim);
            for (size_t i = 0; i < rows.size(); ++i) {
                decode(source + (table.diskValueReader ? i : size_t(rows[i])) * rowBytes, decoded.data(), dim);
                for (int j = 0; j < dim; ++j) dst[i * dim + j] = Float32ToBFloat16RNEBits(decoded[j]);
            }
        }

        constexpr int V41EngramPrefetchMinTokens = 128;

        bool V41CanPrefetchEngramRows(const V41EngramTable &table) {
#ifdef USE_CUDA
            if (table.gpuTable) return false;
#endif
            const bool nativeRows = (table.data != nullptr && table.scale != nullptr) ||
                                    (table.diskValueReader && table.diskScaleReader);
            return table.ggufWeight != nullptr || nativeRows;
        }
    }

    // Forward/request-owned: join before snapshots or model metadata expire.
    // At most one future chunk is retained per request.
    // One gather may be uploading while the worker fills the next.
    // Keep at most two host buffers per model, never table contents or keys.
    struct DeepSeekV41EngramPool {
        std::mutex mutex;
        std::unique_ptr<Data> idle[2];
        static constexpr size_t maxBytes = 64u << 20;

        std::unique_ptr<Data> Take() {
            std::lock_guard<std::mutex> guard(mutex);
            for (auto &buf : idle) if (buf) return std::move(buf);
            return nullptr;
        }

        void Put(std::unique_ptr<Data> data) {
            if (!data || data->expansionBytes > maxBytes) return;
            std::lock_guard<std::mutex> guard(mutex);
            for (auto &buf : idle) if (!buf) {
                buf = std::move(data);
                break;
            }
        }
    };

    struct DeepSeekV41EngramPrefetch {
        std::shared_ptr<DeepSeekV41EngramPool> pool;
        std::thread worker;
        const int endLayer;
        const std::vector<V41EngramSegSnapshot> snapshots;
        int engramLayerIndex = -1;
        int total = 0;
        std::vector<int64_t> rows;
        std::vector<float> maskValues;
        bool hasDead = false;
        std::unique_ptr<Data> gathered;
        std::vector<int> rowMap;
        bool compact = false;
        std::exception_ptr error;

        // Within one forward, identical complete Engram lookup tuples
        // have identical WKV inputs. Keep the gate and hidden per token.
        // Hashes only select a probe sequence; compare every row ID.
        int CompactRows(int tokens, int cols) {
            size_t capacity = 1;
            while (capacity < size_t(tokens) * 2) capacity *= 2;
            std::vector<int> slots(capacity, -1);
            rowMap.resize(tokens);
            int count = 0;
            for (int i = 0; i < tokens; ++i) {
                auto *tuple = rows.data() + size_t(i) * cols;
                uint64_t hash = 0;
                for (int j = 0; j < cols; ++j) hash = hash * 1000003 + tuple[j];
                size_t pos = (hash ^ (hash >> 32)) & (capacity - 1);
                while (slots[pos] >= 0 &&
                       !std::equal(tuple, tuple + cols, rows.data() + size_t(slots[pos]) * cols))
                    pos = (pos + 1) & (capacity - 1);
                if (slots[pos] < 0) {
                    slots[pos] = i;
                    rowMap[i] = count++;
                } else {
                    rowMap[i] = rowMap[slots[pos]];
                }
            }
            if (count < 256 || count > tokens * 7 / 8) {
                rowMap.clear();
                return tokens;
            }
            int dst = 0;
            for (int i = 0; i < tokens; ++i) if (rowMap[i] == dst) {
                if (dst != i) std::copy_n(rows.data() + size_t(i) * cols, cols, rows.data() + size_t(dst) * cols);
                ++dst;
            }
            rows.resize(size_t(count) * cols);
            return count;
        }

        // Absolute position identifies a future chunk; snapshots also verify its tokens.
        int startPos = -1;
        bool lookahead = false;

        DeepSeekV41EngramPrefetch(int endLayer, std::vector<V41EngramSegSnapshot> snapshots)
            : endLayer(endLayer), snapshots(std::move(snapshots)) {}

        void Join() {
            if (worker.joinable()) worker.join();
        }

        void Reset() {
            Join();
            engramLayerIndex = -1;
            total = 0;
            hasDead = false;
            rows.clear();
            maskValues.clear();
            gathered.reset();
            rowMap.clear();
            error = nullptr;
        }

        void Start(int index, int tokens, const DeepSeekV41EngramMeta &meta,
                   int maxNgram, int heads, std::shared_ptr<V41EngramTable> table) {
            Reset();
            engramLayerIndex = index;
            total = tokens;
            worker = std::thread([this, index, tokens, &meta, maxNgram, heads, table]() {
                try {
                    V41BuildEngramInputs(meta, index, maxNgram, heads, snapshots, tokens,
                                         rows, maskValues, hasDead);
                    const int cols = int(rows.size() / tokens);
                    const int width = cols * table->dim;
                    const int unique = compact && tokens >= 4096 && !hasDead && !table->ggufWeight ?
                        CompactRows(tokens, cols) : tokens;
                    if (pool && size_t(tokens) * width * sizeof(uint16_t) <= pool->maxBytes)
                        gathered = pool->Take();
                    if (gathered) gathered->Resize({1, unique, width});
                    else gathered.reset(new Data(DataType::BFLOAT16, {1, unique, width}));
                    gathered->Allocate(false);
                    if (table->ggufWeight) {
                        V41GatherGgufEngramRows(*table, rows, (uint16_t*)gathered->cpuData);
                    } else {
                        v41_engram_detail::GatherNativeRows(table->data, table->scale,
                            table->diskValueReader.get(), table->diskScaleReader.get(),
                            table->rows, table->dim, table->scaleBlock,
                            rows, (uint16_t*)gathered->cpuData);
                    }
                } catch (...) {
                    error = std::current_exception();
                }
            });
        }

        ~DeepSeekV41EngramPrefetch() { Join(); }
    };

    void DeepSeekV41Model::GatherEngramRows(int layer, const std::vector<int64_t> &rows, int tokens,
                                           Data &output) {
        int engramLayerIndex = -1;
        for (size_t l = 0; l < engram_layer_ids.size(); l++) {
            if (engram_layer_ids[l] == layer) {
                engramLayerIndex = (int)l;
            }
        }
        AssertInFastLLM(engramLayerIndex >= 0 && engramLayerIndex < (int)engramTables.size(),
                        "DeepSeekV41: engram table for layer " + std::to_string(layer) + " is not loaded.");
        V41EngramTable &table = *std::static_pointer_cast<V41EngramTable>(engramTables[engramLayerIndex]);
        const int cols = (int)(rows.size() / std::max(1, tokens));
        const int dim = table.dim;
        const int scaleCols = dim / table.scaleBlock;
#ifdef USE_CUDA
        if (table.gpuTable && rows.size() <= 1024 * 1024) {
            V41ResetMultiDevice(output);
            output = Data(DataType::BFLOAT16, {1, tokens, cols * dim});
            output.dataDevice = DataDevice::CUDA;
            output.dataDeviceIds = table.gpuDevices;
            PrepareMultiCudaReplicatedData(output, table.gpuDevices, false);
            const bool dispatched = MultiCudaRunDeviceCallbacks(table.gpuDevices, [&](int, int device) {
                Data &local = *output.multiDeviceDatas.at(device);
                local.Allocate(false);
                AssertInFastLLM(FastllmCudaV41GatherEngram(table.gpuTable, rows, local),
                    "DeepSeekV41: GPU Engram gather failed.");
            });
            AssertInFastLLM(dispatched, "DeepSeekV41: GPU Engram dispatch failed.");
            V41SyncRootFromReplica(output, table.gpuDevices);
            return;
        }
#endif
        output.ToDevice(DataDevice::CPU);
        output = Data(DataType::BFLOAT16, {1, tokens, cols * dim});
        output.Allocate(false);
        uint16_t *dst = (uint16_t*)output.cpuData;
        if (table.ggufWeight) {
            V41GatherGgufEngramRows(table, rows, dst);
            return;
        }
        Data diskValues, diskScales;
        DiskEmbeddingRowReader::Ticket valueRead, scaleRead;
        const uint8_t *values = table.data, *scales = table.scale;
        // One token still hashes to many independent rows. Submit values and
        // scales together so decode also uses the bounded I/O worker pools.
        if (table.diskValueReader && table.diskScaleReader) {
            std::vector<int32_t> lookupRows;
            lookupRows.reserve(rows.size());
            for (int64_t row : rows) {
                AssertInFastLLM(row >= 0 && row < table.rows, "DeepSeekV41: engram hash out of range.");
                lookupRows.push_back((int32_t)row);
            }
            valueRead = table.diskValueReader->ReadAsync(lookupRows);
            scaleRead = table.diskScaleReader->ReadAsync(lookupRows);
            const auto &rawValues = valueRead.values.get();
            const auto &rawScales = scaleRead.values.get();
            AssertInFastLLM(rawValues.size() == rows.size() * dim &&
                            rawScales.size() == rows.size() * scaleCols,
                            "DeepSeekV41: disk engram row size mismatch.");
            // Tickets keep both buffers alive until the conversion workers join.
            values = rawValues.data();
            scales = rawScales.data();
        } else if (table.diskWeight != nullptr) {
            Data lookupRows(DataType::INT32, {tokens, cols});
            lookupRows.Allocate(false);
            for (size_t i = 0; i < rows.size(); i++) {
                AssertInFastLLM(rows[i] >= 0 && rows[i] < table.rows, "DeepSeekV41: engram hash out of range.");
                ((int32_t*)lookupRows.cpuData)[i] = (int32_t)rows[i];
            }
            V41Executor().RunOnDevice("disk", "EmbeddingDirect",
                {{"input", &lookupRows}, {"weight", table.diskWeight}, {"output", &diskValues}}, {}, {});
            V41Executor().RunOnDevice("disk", "EmbeddingDirect",
                {{"input", &lookupRows}, {"weight", &table.diskScale}, {"output", &diskScales}}, {}, {});
            values = diskValues.cpuData;
            scales = diskScales.cpuData;
        }

        const std::function<void(int, int)> worker = [&](int st, int end) {
            for (int t = st; t < end; t++) {
                for (int c = 0; c < cols; c++) {
                    int64_t row = rows[(size_t)t * cols + c];
                    AssertInFastLLM(row >= 0 && row < table.rows, "DeepSeekV41: engram hash out of range.");
                    const uint64_t sourceRow = table.diskWeight != nullptr ? (uint64_t)t * cols + c : row;
                    const uint8_t *src = values + sourceRow * dim;
                    const uint8_t *sc = scales + sourceRow * scaleCols;
                    uint16_t *out = dst + ((uint64_t)t * cols + c) * dim;
                    v41_engram_detail::DecodeNativeRow(src, sc, scaleCols, table.scaleBlock, out);
                }
            }
        };
        // Reuse the persistent pool for prefill conversion; short decode rows
        // stay on the caller. Build all tasks before publishing their pointers.
        AliveThreadPool *pool = GetAlivePool();
        const int threadSt = pool->curActivateThreadInterval.first;
        const int threadLen = pool->curActivateThreadInterval.second - threadSt;
        const int threads = std::min(tokens, std::max(1, threadLen));
        if (threads <= 1 || tokens < 8) {
            worker(0, tokens);
        } else {
            std::vector<V41EngramGatherOp> ops;
            ops.reserve(threads);
            const int per = (tokens + threads - 1) / threads;
            for (int i = 0; i < threads; i++) {
                const int st = i * per, end = std::min(tokens, st + per);
                if (st < end) {
                    ops.emplace_back(&worker, st, end);
                }
            }
            for (size_t i = 0; i < ops.size(); i++) pool->PushOp(threadSt + (int)i, &ops[i]);
            for (size_t i = 0; i < ops.size(); i++) pool->Wait(threadSt + (int)i);
        }
    }

    bool DeepSeekV41Model::TryBFloat16HeadLinear(Data &input, Data &output, bool hybridGraph) {
        Data &headWeight = weight["head.weight"];
        if (!quantizedLinearNames.count("head.weight") && !input.multiDeviceData &&
            !headWeight.multiDeviceData && !output.multiDeviceData &&
            (input.dataType == DataType::BFLOAT16 || input.dataType == DataType::FLOAT32) &&
            headWeight.dataType == DataType::BFLOAT16 && headWeight.dims.size() == 2 &&
            !input.dims.empty() && input.dims.back() == headWeight.dims[1] &&
            &input != &output && &headWeight != &output) {
#ifdef USE_CUDA
            if (!V41ReferenceMathEnabled() && input.dataType == DataType::BFLOAT16 &&
                FastllmCudaBFloat16LinearFloat32(input, headWeight, output)) return true;
#endif
            // Keep FP32 accumulation and logits on every compact-head fallback,
            // including CPU execution and draft projections. Do not retain the
            // expanded weight in the model or reduce FP32 inputs to BF16.
            Data floatInput, floatWeight;
            ToDataType(input, floatInput, DataType::FLOAT32);
            ToDataType(headWeight, floatWeight, DataType::FLOAT32);
            Linear(floatInput, floatWeight, *GetEmptyData(), output);
            return true;
        }
#ifdef USE_CUDA
        const bool direct = headWeight.dataType == BFLOAT16 && !quantizedLinearNames.count("head.weight") &&
            executionMode == ExecutionMode::Hybrid;
        if ((executionMode != ExecutionMode::Gpu && !hybridGraph && !direct) || V41ReferenceMathEnabled() ||
            input.dataType != DataType::BFLOAT16 || !input.multiDeviceData ||
            !input.IsTensorParallelReplicated() || input.dims.empty() || &input == &output ||
            (!direct && (headWeight.dataType != DataType::FLOAT32 || !headWeight.multiDeviceData)) ||
            headWeight.tpLinearType != TP_LINEAR_ROW || headWeight.dims.size() != 2 ||
            input.dims.back() != headWeight.dims[1]) return false;
        // Only keep an extra BF16 copy if both shards fit in the replicated
        // FP32 head budget. Never form this cache on the eager prefill path.
        if (hybridGraph && !direct && (quantizedLinearNames.count("head.weight") || FastllmCudaRuntimeArch() != 120 ||
            input.multiDeviceDatas.size() < 2)) return false;
        struct HeadWeights {
            std::vector<int> devices, dims;
            DivisionScheme ranges;
            std::map<int, void *> sourcePointers;
            std::map<int, std::unique_ptr<Data>> compact;
            bool exact = false;
        };
        std::vector<int> devices;
        for (const auto &entry : input.multiDeviceDatas) {
            if (!entry.second || !entry.second->cudaData) return false;
            if (headWeight.multiDeviceData && !headWeight.multiDeviceDatas.count(entry.first)) return false;
            devices.push_back(entry.first);
        }
        if (devices.size() < 2 || (headWeight.multiDeviceData && devices.size() != headWeight.multiDeviceDatas.size())) return false;
        std::vector<int> configured;
        std::map<int, int> ratios;
        FastllmGetMulticudaDeviceAndRatio(configured, ratios, true);
        if (configured != devices) return false;
        auto ranges = BuildMultiCudaRowSplitScheme(headWeight, devices, ratios);
        Data emptyBias;
        // Weight shards do not carry activation TP metadata. Reuse exactly the
        // ordinary row-linear split, including its layer-balanced ranges.
        if (!SplitMultiCudaWeight(headWeight, emptyBias, devices, ranges, 0)) return false;
        for (int device : devices) {
            int width = 0;
            for (const auto &range : ranges.at(device)) width += range.second - range.first;
            auto shard = headWeight.multiDeviceDatas.find(device);
            if (shard == headWeight.multiDeviceDatas.end() || !shard->second || !shard->second->cudaData)
                return false;
            if (!direct && hybridGraph && 3LL * width > 2LL * headWeight.dims[0]) return false;
            if (shard->second->dims != std::vector<int>{width, headWeight.dims[1]})
                return false;
        }
        auto cache = std::static_pointer_cast<HeadWeights>(v41TargetHeadWeights);
        if (!direct) {
            bool matching = cache && cache->devices == devices && cache->dims == headWeight.dims &&
                cache->ranges == ranges;
            if (matching) for (int device : devices)
                matching &= cache->sourcePointers.at(device) == headWeight.multiDeviceDatas.at(device)->cudaData;
            if (!matching) {
                if (FastllmCudaGraphIsCapturingFast()) return false;
                cache = std::make_shared<HeadWeights>();
                cache->devices = devices;
                cache->dims = headWeight.dims;
                cache->ranges = ranges;
                for (int device : devices) {
                    cache->sourcePointers[device] = headWeight.multiDeviceDatas.at(device)->cudaData;
                    cache->compact[device] = std::make_unique<Data>();
                }
                std::vector<int> exact(devices.size());
                if (!MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                    exact[rank] = FastllmCudaTryCompactBFloat16Weight(
                        *headWeight.multiDeviceDatas.at(device), *cache->compact.at(device));
                })) return false;
                cache->exact = std::all_of(exact.begin(), exact.end(), [](int value) { return value != 0; });
                if (!cache->exact) cache->compact.clear();
                v41TargetHeadWeights = cache;
            }
            if (!cache->exact) return false;
        }
        auto dims = input.dims;
        dims.back() = headWeight.dims[0];
        const int axis = dims.size() - 1;
        if (!output.IsTensorParallelSharded() || output.dataType != DataType::FLOAT32 ||
            output.tpAxis != axis || output.tpRanges != ranges || output.dataDeviceIds != devices) {
            output.dataType = DataType::FLOAT32;
            output.UpdateUnitSize();
            PrepareMultiCudaShardedData(output, devices, dims, axis, ranges);
        } else {
            output.Resize(dims);
            output.tpGlobalDims = dims;
        }
        AssertInFastLLM(MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
            AssertInFastLLM(FastllmCudaBFloat16LinearFloat32(*input.multiDeviceDatas.at(device),
                direct ? *headWeight.multiDeviceDatas.at(device) : *cache->compact.at(device),
                *output.multiDeviceDatas.at(device)),
                "DeepSeekV41 BF16 head with FP32 logits failed");
        }), "DeepSeekV41 BF16 head dispatch failed");
        return true;
#else
        return false;
#endif
    }

    void DeepSeekV41Model::RunEngram(int layer, int engramLayerIndex, const std::vector<DeepSeekV41Segment> &segments,
                                     Data &hiddenStates, EngramPrefetch *job, ForwardWorkspace &frame) {
        AssertInFastLLM(engramMeta.loaded,
                        "DeepSeekV41: engram meta is not loaded. Generate engram_meta.json with "
                        "`python -m ftllm.deepseek_v41_engram <model_dir>`.");
        std::string pre = "layers." + std::to_string(layer) + ".engram";
        int total = 0;
        for (auto &seg : segments) {
            total += seg.seqlen;
        }

        std::unique_ptr<Data> prefetchedGather;
        std::vector<float> maskValues;
        bool hasDead = false;
        std::vector<int> rowMap;

        if (job != nullptr && job->engramLayerIndex == engramLayerIndex) {
            job->Join();
            if (job->error) std::rethrow_exception(job->error);
            if (job->gathered && job->total == total && (int)job->maskValues.size() == total) {
                prefetchedGather = std::move(job->gathered);
                rowMap.swap(job->rowMap);
                maskValues.swap(job->maskValues);
                hasDead = job->hasDead;
            }
            job->Reset();
        }

        // Reuse the forward's snapshots, skipping GPU tables and layers outside
        // this pipeline stage. Never replace a pending result for a later layer.
        if (prefetchedGather) {
            for (size_t next = engramLayerIndex + 1;
                 next < engram_layer_ids.size() && next < engramTables.size(); ++next) {
                if (engram_layer_ids[next] >= job->endLayer) break;
                auto table = std::static_pointer_cast<V41EngramTable>(engramTables[next]);
                if (!V41CanPrefetchEngramRows(*table)) continue;
                job->Start(int(next), total, engramMeta, engram_max_ngram_size, engram_n_heads, table);
                break;
            }
        }

        // Once the first CPU Engram is consumed, prefetch the next chunk's
        // first lookup alongside this chunk's later lookup. Starting only after
        // the last Engram leaves too little lead time for cold disk rows.
        // One immutable future window per request bounds memory and workers;
        // live history and verification/rollback semantics remain unchanged.
        if (prefetchedGather && job->lookahead && segments.size() == 1 && !segments[0].state->engramPrefetch) {
            auto &state = *segments[0].state;
            const int nextStart = segments[0].startPos + segments[0].seqlen;
            const int nextTokens = std::min(std::max(1, GetChunkedPrefillSize()),
                                           int(state.engramPrompt.size()) - nextStart);
            if (nextTokens >= V41EngramPrefetchMinTokens) {
                for (size_t next = 0; next < engram_layer_ids.size() && next < engramTables.size(); ++next) {
                    if (engram_layer_ids[next] >= job->endLayer) break;
                    auto table = std::static_pointer_cast<V41EngramTable>(engramTables[next]);
                    if (!V41CanPrefetchEngramRows(*table)) continue;
                    std::vector<V41EngramSegSnapshot> snapshots;
                    snapshots.emplace_back(state.engramPrompt, nextStart, nextTokens, engram_max_ngram_size);
                    state.engramPrefetch = std::make_shared<EngramPrefetch>(job->endLayer, std::move(snapshots));
                    state.engramPrefetch->startPos = nextStart;
                    state.engramPrefetch->Start(int(next), nextTokens, engramMeta,
                        engram_max_ngram_size, engram_n_heads, table);
                    break;
                }
            }
        }

        // A miss and a fallback from compact rows need the same full lookup.
        Data localGather;
        std::vector<int64_t> rows;
        auto gatherFull = [&] {
            V41BuildEngramInputs(engramMeta, engramLayerIndex, engram_max_ngram_size, engram_n_heads,
                                 V41SnapshotSegments(segments, engram_max_ngram_size),
                                 total, rows, maskValues, hasDead);
            GatherEngramRows(layer, rows, total, localGather);
        };
        if (!prefetchedGather) gatherFull();

        // WKV 投影与门控写回（GPU，异步）。
        // 张量并行：gathered / mask 是 CPU 查表产物，而 hiddenStates 是每卡一份的复制布局。
        // 必须先把它们广播成复制布局，wkv 投影才会逐卡各算一份、kv 也才是复制的；
        // 否则第二张卡上的 EngramApply 拿不到有效的 kv（读到未初始化显存 -> NaN，
        // 从 engram 层开始一路传播）。这与 CPU/NUMA MoE 输入、图像 token CPU 路由
        // 是同一类问题（CPU 产出的数据要喂给复制布局张量）。
        const std::vector<int> tpDevices = V41TpDevices(this->deviceMap);
        const bool tp = !tpDevices.empty();
        Data kv;
#ifdef USE_CUDA
        if (!rowMap.empty() && prefetchedGather && hiddenStates.dataDevice == CUDA && !hiddenStates.multiDeviceData &&
            hiddenStates.dataDeviceIds == std::vector<int>{FastllmCudaGetDevice()} &&
            prefetchedGather->dataDevice == CPU && !prefetchedGather->lockInCPU &&
            weight[pre + ".wkv.weight"].dataType == FP8_E4M3 && quantizedLinearNames.count(pre + ".wkv.weight")) {
            Data &gathered = *prefetchedGather;
            gathered.ToDevice(CUDA, hiddenStates.dataDeviceIds, true);
            LinearWithActivationQuant(gathered, pre + ".wkv.weight", kv, false);
            Data ids(DataType::INT32, {total});
            ids.Allocate(false);
            std::memcpy(ids.cpuData, rowMap.data(), size_t(total) * sizeof(int));
            ids.ToDevice(CUDA, hiddenStates.dataDeviceIds, true);
            if (FastllmCudaDeepSeekV41IndexedEngram(hiddenStates, kv, weight[pre + ".q_weight"],
                    weight[pre + ".k_weight"], ids, rms_norm_eps)) return;
        }
        auto tryPair = [&](Data &gathered) -> bool {
            const bool indexed = !rowMap.empty();
            if (indexed && rowMap.size() != size_t(total)) return false;
            // WKV is replicated. Project and apply tiles locally instead of
            // all-gathering two full [tokens, (hc+1)*hidden] tensors per rank.
            // Only the gathered CPU rows cross PCIe; the gate stays token-local.
            if (tpDevices.size() == 2 && !hasDead && total >= 4096 &&
                executionMode == ExecutionMode::Hybrid && !std::getenv("FASTLLM_DSV41_DUMP_DIR") &&
                !V41ReferenceMathEnabled() && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
                !FastllmCudaGraphIsCapturingFast() && gathered.dataDevice == CPU &&
                gathered.cpuData && !gathered.multiDeviceData && gathered.dataType == BFLOAT16 &&
                gathered.dims.size() == 3 && gathered.dims[0] == 1 && gathered.dims[1] > 0 &&
                (indexed ? gathered.dims[1] < total : gathered.dims[1] == total) &&
                gathered.dims[2] > 0 && gathered.dims[2] % 32 == 0 &&
                hiddenStates.IsTensorParallelReplicated() && hiddenStates.dataType == BFLOAT16 &&
                hiddenStates.dims == std::vector<int>{1, total, hc_mult, embed_dim} &&
                quantizedLinearNames.count(pre + ".wkv.weight")) {
                auto &w = weight[pre + ".wkv.weight"];
                auto &q = weight[pre + ".q_weight"], &k = weight[pre + ".k_weight"];
                const int input = gathered.dims[2], width = (hc_mult + 1) * embed_dim;
                auto replicated = [&](Data &d) {
                    if (!d.multiDeviceData) PrepareMultiCudaReplicatedData(d, tpDevices, true);
                    if (!d.IsTensorParallelReplicated()) return false;
                    for (int device : tpDevices) {
                        auto it = d.multiDeviceDatas.find(device);
                        if (it == d.multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                            it->second->dims != d.dims || it->second->dataType != d.dataType) return false;
                    }
                    return true;
                };
                if (w.dataType == FP8_E4M3 && w.dims == std::vector<int>{width, input} &&
                    q.dataType == FLOAT32 && k.dataType == FLOAT32 &&
                    replicated(hiddenStates) && replicated(w) && replicated(q) && replicated(k)) {
                    const bool ok = MultiCudaRunDeviceCallbacks(tpDevices, [&](int, int device) {
                        auto local = [&](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
                        Data x, y;
                        x.dataType = y.dataType = BFLOAT16;
                        x.UpdateUnitSize(); y.UpdateUnitSize();
                        x.ToDevice(CUDA, {device}, false);
                        y.ToDevice(CUDA, {device}, false);
                        const int rows = gathered.dims[1];
                        Data ids(INT32, {total});
                        std::vector<int> map;
                        if (indexed) {
                            ids.ToDevice(CUDA, {device}, false);
                            ids.Allocate(false);
                            map.resize(total);
                        }
                        for (int first = 0; first < rows; first += 4096) {
                            const int n = std::min(4096, rows - first);
                            x.Resize({1, n, input});
                            x.Allocate(false);
                            FastllmCudaCopyFromHostToDevice(x.cudaData,
                                gathered.cpuData + size_t(first) * input * 2, x.GetBytes());
                            y.Resize({1, n, width});
    #ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
                            if (!FastllmCudaTryMxfp8QuantizedLinear(x, local(w), y))
    #endif
                            {
                                AssertInFastLLM(FastllmCudaDeepSeekV41QuantizeActivation(x, x),
                                    "TP Engram activation quantization failed");
                                DoCudaLinear(x, local(w), *GetEmptyData(), y);
                            }
                            if (indexed) {
                                // Project each identical tuple once. Gates still see the
                                // original hidden state of each individual token.
                                for (int i = 0; i < total; ++i) {
                                    const int id = rowMap[i] - first;
                                    map[i] = id >= 0 && id < n ? id : -1;
                                }
                                FastllmCudaCopyFromHostToDevice(ids.cudaData, map.data(), ids.GetBytes());
                                AssertInFastLLM(FastllmCudaDeepSeekV41IndexedEngram(
                                    local(hiddenStates), y, local(q), local(k), ids, rms_norm_eps),
                                    "TP indexed Engram gate failed");
                                continue;
                            }
                            Data h;
                            h.FakeFrom(local(hiddenStates), size_t(first) * hc_mult * embed_dim * 2);
                            h.Resize({1, n, hc_mult, embed_dim});
                            AssertInFastLLM(FastllmCudaDeepSeekV41EngramApply(
                                h, y, local(q), local(k), nullptr, rms_norm_eps, 1e-6f),
                                "TP Engram gate failed");
                        }
                        FastllmCudaSyncCurrentThreadStream();
                    });
                    AssertInFastLLM(ok, "TP Engram dispatch failed");
                    return true;
                }
            }
            return false;
        };
        if (tp && tryPair(prefetchedGather ? *prefetchedGather : localGather)) return;
        if (!rowMap.empty()) {
            gatherFull();
            prefetchedGather.reset();
        }
#endif
        Data &gathered = prefetchedGather ? *prefetchedGather : localGather;
#ifdef USE_CUDA
        if (TryOwnerEngram(frame, layer, gathered, hasDead ? &maskValues : nullptr)) {
            // TryOwnerEngram has completed all host-to-device reads.
            if (prefetchedGather && job->pool) job->pool->Put(std::move(prefetchedGather));
            return;
        }
        // The fused projection is probed before the executor moves operands.
        // Stage the lookup on the same GPU as hiddenStates to avoid falling
        // back to a separate fake quantization and W8A16 linear.
        if (!tp && executionMode == ExecutionMode::Hybrid && total >= 128 &&
            !V41ReferenceMathEnabled() && gathered.dataDevice == CPU && !gathered.lockInCPU &&
            hiddenStates.dataDevice == CUDA && !hiddenStates.multiDeviceData &&
            hiddenStates.dataDeviceIds == std::vector<int>{FastllmCudaGetDevice()} &&
            quantizedLinearNames.count(pre + ".wkv.weight")) {
            gathered.ToDevice(CUDA, hiddenStates.dataDeviceIds, true);
        }
        if (tp && !gathered.multiDeviceData) {
            // Large CPU Engram rows need one PCIe upload, not one complete
            // host copy/upload per rank. NCCL preserves the original BF16 bits.
            if (gathered.GetBytes() < 1024 * 1024 ||
                !MultiCudaBroadcastCpuActivation(gathered, tpDevices)) {
                PrepareMultiCudaReplicatedData(gathered, tpDevices, true);
            }
        }
#endif
        LinearWithActivationQuant(gathered, pre + ".wkv.weight", kv, tp);
        Data mask;
        if (hasDead) {
            mask.CopyFrom(Data(DataType::FLOAT32, {1, total}, maskValues));
#ifdef USE_CUDA
            if (tp) {
                PrepareMultiCudaReplicatedData(mask, tpDevices, true);
            }
#endif
        }
        V41EngramApply(hiddenStates, kv, weight[pre + ".q_weight"], weight[pre + ".k_weight"],
                       hasDead ? &mask : nullptr, rms_norm_eps);
    }

    // ==================== 请求状态 ====================

    namespace {
        bool V41PrefixCacheDisabled() {
            static const bool disabled = V41EnvFlag("FASTLLM_DSV41_DISABLE_PREFIX_CACHE");
            return disabled;
        }

        int V41PrefixCacheMinTokens() {
            return std::max(1, V41EnvInt("FASTLLM_DSV41_PREFIX_CACHE_MIN_TOKENS", 16));
        }

        bool V41HasImageToken(const std::vector<int> &tokens, int imageTokenId) {
            if (imageTokenId < 0) {
                return false;
            }
            for (int tok : tokens) {
                if (tok == imageTokenId) {
                    return true;
                }
            }
            return false;
        }

        // 原地清空请求状态（layers 里的 Data 没有深拷贝赋值，只能重建）
        void V41ResetState(DeepSeekV41RequestState &state, int blockCnt) {
            // A fresh prompt may already own an admission reservation. It has
            // no materialized rank KV yet; keep its chosen owner and slot.
            if (!state.storageLease) {
                state.attentionRanks.clear();
                state.attentionGroup = -1;
            }
            ++state.storageRevision;
            state.layers.clear();
            state.tpCacheStorage.reset();
            state.layers.resize(blockCnt);
            state.engramPrefetch.reset();
            state.engramHistory.clear();
            state.totalLen = 0;
            state.restoredLen = 0;
            state.restoredDraft.reset();
            // pendingMultimodal 由 ResponseContext 持有，重建时保留；图像嵌入需要重新编码
            state.imagesEncoded = false;
            state.imageSpans.clear();
            // DSpark：滑窗与待发队列都是相对旧缓存的，一并丢弃
            state.dspark.reset();
        }
    }

    void DeepSeekV41Model::RegisterState(const void *vectorKey, const void *firstKey,
                                         const std::shared_ptr<DeepSeekV41RequestState> &state) {
        if (vectorKey != nullptr) {
            v41States[vectorKey] = state;
        }
        if (firstKey != nullptr) {
            v41StatesByFirstKey[firstKey] = state;
        }
    }

    std::shared_ptr<DeepSeekV41RequestState> DeepSeekV41Model::GetOrCreateState(
            std::vector<std::pair<Data, Data> > &pastKeyValues, bool reset) {
        const void *key = (const void*)&pastKeyValues;
        const void *firstKey = pastKeyValues.empty() ? nullptr : (const void*)&pastKeyValues[0].first;
        std::lock_guard<std::mutex> guard(v41StateMutex);
        auto it = v41States.find(key);
        if (it != v41States.end()) {
            if (reset) {
                V41ResetState(*it->second, block_cnt);
            }
            if (firstKey != nullptr) {
                v41StatesByFirstKey[firstKey] = it->second;
            }
            return it->second;
        }
        auto state = std::make_shared<DeepSeekV41RequestState>();
        state->layers.resize(block_cnt);
        RegisterState(key, firstKey, state);
        return state;
    }

    std::shared_ptr<DeepSeekV41RequestState> DeepSeekV41Model::GetStateByFirstKey(const Data *firstKey) {
        std::lock_guard<std::mutex> guard(v41StateMutex);
        auto it = v41StatesByFirstKey.find((const void*)firstKey);
        return it == v41StatesByFirstKey.end() ? nullptr : it->second;
    }

    void DeepSeekV41Model::OnResponseContextCreated(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        const void *key = (const void*)&context->pastKeyValues;
        const void *firstKey = context->pastKeyValues.empty() ? nullptr : (const void*)&context->pastKeyValues[0].first;
        std::lock_guard<std::mutex> guard(v41StateMutex);
        std::shared_ptr<DeepSeekV41RequestState> state;
        if (v41PendingRestoredState) {
            state = v41PendingRestoredState;
            v41PendingRestoredState.reset();
        } else {
            auto existing = v41States.find(key);
            if (existing != v41States.end()) {
                state = existing->second;
            } else {
                state = std::make_shared<DeepSeekV41RequestState>();
                state->layers.resize(block_cnt);
            }
        }
        RegisterState(key, firstKey, state);
        const auto &prompt = context->allTokens;
        if (saveHistoryChat && !V41PrefixCacheDisabled() && !IsPDDecode() &&
            context->multimodalInput.empty() && (int)prompt.size() > V41PrefixCacheMinTokens() &&
            state->restoredLen < (int)prompt.size() - 1 && !V41HasImageToken(prompt, image_token_id)) {
            state->retryPrefix.assign(prompt.begin(), prompt.end() - 1);
        }
        state->engramPrefetch.reset();
        state->engramPrompt.clear();
        if (context->multimodalInput.empty() && engramMeta.loaded &&
            V41EnvFlag("FASTLLM_DSV41_ENGRAM_PREFETCH", true)) {
            state->engramPrompt.reserve(context->allTokens.size());
            for (int token : context->allTokens) {
                state->engramPrompt.push_back(token >= 0 && token < int(engramMeta.tokenMap.size()) &&
                    token != image_token_id ? engramMeta.tokenMap[token] : -1);
            }
        }
        // 图文请求：调度器可能只用普通 Forward 逐块 prefill，因此在这里就把多模态输入记到请求状态里，
        // 由第一个 prefill 块编码图像（见 ForwardSegments 的调用方）
        if (!context->multimodalInput.empty()) {
            state->pendingMultimodal = &context->multimodalInput;
        }
    }

    void DeepSeekV41Model::OnResponseContextRemoved(ResponseContext *context) {
        if (context == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> guard(v41StateMutex);
        auto state = v41States.find((const void*)&context->pastKeyValues);
        if (state != v41States.end()) {
            v41RetiredStates.push_back(std::move(state->second));
            v41States.erase(state);
        }
        if (!context->pastKeyValues.empty()) {
            auto first = v41StatesByFirstKey.find((const void*)&context->pastKeyValues[0].first);
            if (first != v41StatesByFirstKey.end()) {
                // Also cover states registered through the pointer-only API.
                v41RetiredStates.push_back(std::move(first->second));
                v41StatesByFirstKey.erase(first);
            }
        }
    }

    void DeepSeekV41Model::ReleaseRetiredStates() {
        std::vector<std::shared_ptr<DeepSeekV41RequestState>> retired;
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            retired.swap(v41RetiredStates);
        }
        // CUDA synchronization and native MoE graph destruction can block.
        // Release outside the state mutex, on the forward/scheduler thread.
        for (auto &state : retired) if (state) RetireDsparkState(std::move(state->dspark));
        retired.clear();
    }

    void DeepSeekV41Model::OnResponseContextFinished(ResponseContext *context) {
        // History and outputs are already saved. A client may keep its
        // finished response queued across many more batches. Retire the KV
        // before placing new DP requests, otherwise Place counts the old
        // context as live and can pack several new prompts on one owner.
        // API removal can repeat this cleanup; neither queue nor stats live
        // in the model's request maps.
        if (kvMemConfig.enabled || !v41ServingReservations.empty() ||
            (v41AttentionDP == 8 && executionMode == ExecutionMode::Gpu && v41DsparkEnabled &&
             !IsPDDecode() && context && !context->IsPDTransferPending())) {
            OnResponseContextRemoved(context);
            ReleaseRetiredStates();
            return;
        }
        ReleaseRetiredStates();
        std::shared_ptr<DeepSeekV41DsparkState> draft;
        if (context) {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            auto state = v41States.find((const void*)&context->pastKeyValues);
            if (state != v41States.end()) draft = std::move(state->second->dspark);
        }
        // Outputs are queued and no further forward reads this draft. Preserve
        // its graph-owned addresses in the bounded scheduler slot pool.
        RetireDsparkState(std::move(draft));
    }

    // ==================== 前缀缓存 ====================

    namespace {
        // 快照：深拷贝到 CPU。连续的单卡缓存只保存有效行，其余保留原有布局。
        void V41SnapshotTensor(Data &dst, const Data &src, bool owner) {
            if (src.dims.size() == 0 || src.Count(0) == 0) {
                return;
            }
#ifdef USE_CUDA
            // DP owner caches have a single writer and no TP payload.
            // The leading singleton can have a larger capacity stride. Copy
            // the live rows directly instead of cloning GPU capacity and then
            // migrating that temporary allocation to the host.
            if (owner && !src.isFake && !src.isPagedKVCache && !src.kvMemConfig && !src.kvStorageOwner &&
                src.dataDevice == CUDA && !src.multiDeviceData &&
                src.cudaData && src.dataDeviceIds.size() == 1 && src.dims.size() == 3 &&
                src.dims[0] == 1 && src.dims[1] > 0 && src.dims[2] > 0 &&
                src.strides.size() == 3 && src.strides[1] == src.dims[2] && src.strides[2] == 1 &&
                (src.dataType == BFLOAT16 || src.dataType == INT8 || src.dataType == FLOAT32) &&
                src.unitSizeDiv == 1 && !src.kvCacheFp8Indexer &&
                src.expansionBytes >= size_t(src.dims[1]) * src.dims[2] * src.unitSize) {
                dst.dataType = src.dataType;
                dst.UpdateUnitSize();
                dst.Resize(src.dims);
                dst.Allocate(false);
                dst.isKVCache = src.isKVCache;
                dst.cacheUid = src.cacheUid;
                const int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(src.dataDeviceIds.front());
                FastllmCudaCopyFromDeviceToHost(dst.cpuData, src.cudaData, dst.GetBytes());
                FastllmCudaSetDevice(previous);
                return;
            }
            if (src.isFake && src.isKVCache && src.dataDevice == DataDevice::CUDA &&
                !src.multiDeviceData) {
                // A fixed slot can be much larger than the live prefix. Copy
                // only live rows directly to CPU, without a second GPU slot.
                const int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(src.dataDeviceIds.at(0));
                dst.ToDevice(DataDevice::CPU, false);
                dst.dataType = src.dataType; dst.UpdateUnitSize();
                dst.Resize(src.dims); dst.Allocate(false);
                size_t liveElements = 1;
                for (int dim : src.dims) liveElements *= dim;
                if (liveElements) FastllmCudaCopyFromDeviceToHost(dst.cpuData, src.cudaData,
                    liveElements * src.unitSize / src.unitSizeDiv);
                FastllmCudaSetDevice(previous);
                return;
            }
            // 张量并行下缓存是每卡一份，root 只保留形状；快照必须从某张卡的副本上取。
            if (src.multiDeviceData && src.IsTensorParallelReplicated()) {
                for (const auto &it : src.multiDeviceDatas) {
                    if (it.second == nullptr || it.second->cudaData == nullptr) {
                        continue;
                    }
                    // Borrowed TP slices can span host memory and have far
                    // more capacity than live rows. Snapshot one local copy
                    // directly instead of cloning the entire GPU allocation.
                    if (it.second->cudaDataBorrowed && !it.second->multiDeviceData) {
                        V41SnapshotTensor(dst, *it.second, true);
                        return;
                    }
                    const int oriDevice = FastllmCudaGetDevice();
                    FastllmCudaSetDevice(it.first);
                    Data local;
                    local.CopyFrom(*it.second);
                    local.ToDevice(DataDevice::CPU);
                    FastllmCudaSetDevice(oriDevice);
                    dst.CopyFrom(local);
                    return;
                }
            }
#endif
            dst.CopyFrom(src);
            dst.ToDevice(DataDevice::CPU);
        }

        // 恢复：CPU -> CPU 深拷贝，随后由执行器在首次使用时搬到计算设备
        void V41RestoreTensor(Data &dst, const Data &src) {
            if (src.dims.size() == 0 || src.Count(0) == 0) {
                return;
            }
            dst.CopyFrom(src);
            dst.SetKVCache();
        }
    }

    void DeepSeekV41HistoryCacheManager::Record(const std::shared_ptr<DeepSeekV41HistoryMemory> &memory) {
        if (!memory || memory->totalLen <= 0 || (int)memory->tokens.size() != memory->totalLen) {
            return;
        }
        std::lock_guard<std::mutex> guard(this->locker);
        int commonMax = V41EnvInt("FASTLLM_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", this->maxRecordNum);
        this->maxRecordNum = std::max(1, V41EnvInt("FASTLLM_DSV41_PREFIX_CACHE_MAX_RECORDS", commonMax));
        auto key = std::make_pair(memory->tokens, memory->imageKeys);
        auto old = this->memorys.find(key);
        if (old != this->memorys.end()) {
            memory->recordTimes = old->second->recordTimes + 1;
            memory->flushTime = ++this->flushTime;
            old->second = memory;
            return;
        }
        while ((int)this->memorys.size() >= this->maxRecordNum) {
            // Evict the oldest unpinned checkpoint first. If all are pinned, use age alone.
            auto priority = [](const auto &entry) {
                return std::make_pair(entry.second.use_count() > 1, entry.second->flushTime);
            };
            auto eraseIt = std::min_element(memorys.begin(), memorys.end(), [&](const auto &a, const auto &b) {
                return priority(a) < priority(b);
            });
            this->memorys.erase(eraseIt);
        }
        memory->recordTimes = 1;
        memory->flushTime = ++this->flushTime;
        this->memorys[std::move(key)] = memory;
    }

    std::vector<std::pair<std::shared_ptr<DeepSeekV41HistoryMemory>, int> >
    DeepSeekV41HistoryCacheManager::GetCandidates(const std::vector<int> &inputTokens,
                                                 const DeepSeekV41ImageCacheKeys &imageKeys) {
        std::vector<std::pair<std::shared_ptr<DeepSeekV41HistoryMemory>, int> > candidates;
        std::lock_guard<std::mutex> guard(this->locker);
        // 至少留一个 token 给本次前向
        const int maxLen = (int)inputTokens.size() - 1;
        for (auto &it : this->memorys) {
            const std::vector<int> &tokens = it.second->tokens;
            int limit = std::min(maxLen, (int)tokens.size());
            int len = 0;
            while (len < limit && tokens[len] == inputTokens[len]) {
                len++;
            }
            // Token equality alone cannot distinguish images. Stop before the
            // first changed/added/removed image, including a partially matched span.
            const auto &storedImages = it.second->imageKeys;
            for (size_t i = 0; i < std::max(storedImages.size(), imageKeys.size()); ++i) {
                if (i < storedImages.size() && i < imageKeys.size() && storedImages[i] == imageKeys[i]) continue;
                if (i < storedImages.size()) len = std::min(len, storedImages[i][0]);
                if (i < imageKeys.size()) len = std::min(len, imageKeys[i][0]);
                break;
            }
            if (len > 0) {
                candidates.push_back({it.second, len});
            }
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const std::pair<std::shared_ptr<DeepSeekV41HistoryMemory>, int> &a,
                            const std::pair<std::shared_ptr<DeepSeekV41HistoryMemory>, int> &b) {
                             if (a.second != b.second) {
                                 return a.second > b.second;
                             }
                             return a.first->totalLen < b.first->totalLen;
                         });
        return candidates;
    }

    bool DeepSeekV41Model::CanTruncateHistory(const DeepSeekV41HistoryMemory &memory, int len) const {
        const int total = memory.totalLen;
        if (len <= 0 || len > total) {
            return false;
        }
        // 滑窗环形缓存只保留最后 window_size 个位置；截断到 len 后需要 [len - W + 1, len) 仍然完整
        if (std::max(0, len - window_size + 1) < std::max(0, total - window_size)) {
            return false;
        }
        // 压缩 KV：凑不满一组的原始尾块只在 len == total 时可用
        for (int layer : kv_source_layer_ids) {
            int ratio = attentionLayout[layer].ratio;
            if (ratio > 1 && len % ratio != 0 && len != total) {
                return false;
            }
        }
        return true;
    }

    std::shared_ptr<DeepSeekV41HistoryMemory> DeepSeekV41Model::SnapshotState(
            const DeepSeekV41RequestState &state, const std::vector<int> &allTokens) {
        if (!state.attentionRanks.empty() && !state.attentionRanks.front()) return nullptr;
        const int totalLen = state.totalLen;
        if (totalLen <= 0 || (int)allTokens.size() < totalLen || (int)state.layers.size() != block_cnt) {
            return nullptr;
        }
        if (!engram_layer_ids.empty() && (int)state.engramHistory.size() < totalLen) {
            return nullptr;
        }
        auto memory = std::make_shared<DeepSeekV41HistoryMemory>();
        memory->totalLen = totalLen;
        memory->tokens.assign(allTokens.begin(), allTokens.begin() + totalLen);
        memory->engramHistory.assign(state.engramHistory.begin(),
                                     state.engramHistory.begin() + std::min((int)state.engramHistory.size(), totalLen));
        memory->layers.resize(block_cnt);
        const bool owner = v41AttentionDP == 8 && state.attentionRanks.size() == 1 &&
                           executionMode == ExecutionMode::Gpu;
        for (int layer = 0; layer < block_cnt; layer++) {
            const DeepSeekV41LayerCache &src = state.attentionRanks.empty() ? state.layers[layer] :
                state.attentionRanks.front()->layers[layer];
            DeepSeekV41LayerCache &dst = memory->layers[layer];
            if (src.totalLen != totalLen) {
                return nullptr;
            }
            dst.totalLen = src.totalLen;
            dst.compressedBlocks = src.compressedBlocks;
            dst.rawTail = src.rawTail;
            V41SnapshotTensor(dst.windowKV, src.windowKV, owner);
            if (attentionLayout[layer].writesKV) {
                V41SnapshotTensor(dst.compressedKV, src.compressedKV, owner);
                V41SnapshotTensor(dst.indexK, src.indexK, owner);
                if (src.rawTail > 0) {
                    V41SnapshotTensor(dst.rawTailKV, src.rawTailKV, owner);
                    V41SnapshotTensor(dst.rawTailScore, src.rawTailScore, owner);
                }
            }
        }
#ifdef USE_CUDA
        const auto &ds = state.dspark;
        if (ds && !ds->disabled && ds->committed == totalLen && ds->filled > 0 &&
            ds->filled <= std::min(totalLen, window_size) && !v41DsparkTpDevices.empty() &&
            v41DsparkLayers > 0 && int(ds->layers.size()) == v41DsparkLayers) {
            const int device = v41DsparkTpDevices.front();
            const std::vector<int> shape{1, window_size, head_dim_full};
            if (std::all_of(ds->layers.begin(), ds->layers.end(), [&](const auto &layer) {
                const Data &w = layer.windowKV;
                return w.dims == shape && w.dataType == BFLOAT16 && w.dataDevice == CUDA &&
                    !w.multiDeviceData && w.cudaData && w.dataDeviceIds == std::vector<int>{device} &&
                    w.strides.size() == 3 && w.strides[1] == head_dim_full && w.strides[2] == 1;
            })) {
                auto saved = std::make_shared<DeepSeekV41DraftHistory>();
                const int count = ds->filled;
                saved->begin = totalLen - count; saved->end = totalLen;
                saved->rows.resize(size_t(v41DsparkLayers) * count * head_dim_full);
                const int previous = FastllmCudaGetDevice();
                FastllmCudaSetDevice(device);
                FastllmCudaSyncDevice(device); // Join any asynchronous context projection before publishing.
                const int slot = saved->begin % window_size, first = std::min(count, window_size - slot);
                for (int k = 0; k < v41DsparkLayers; ++k) {
                    auto *dst = saved->rows.data() + size_t(k) * count * head_dim_full;
                    auto *src = static_cast<uint16_t *>(ds->layers[k].windowKV.cudaData);
                    FastllmCudaCopyFromDeviceToHost(dst, src + size_t(slot) * head_dim_full,
                                                    size_t(first) * head_dim_full * sizeof(*dst));
                    if (first < count) FastllmCudaCopyFromDeviceToHost(dst + size_t(first) * head_dim_full, src,
                                                    size_t(count - first) * head_dim_full * sizeof(*dst));
                }
                FastllmCudaSetDevice(previous);
                memory->draft = std::move(saved);
            }
        }
#endif
        return memory;
    }

    std::shared_ptr<DeepSeekV41RequestState> DeepSeekV41Model::RestoreState(
            const DeepSeekV41HistoryMemory &memory, int len) {
        auto state = std::make_shared<DeepSeekV41RequestState>();
        state->layers.resize(block_cnt);
        state->totalLen = len;
        state->restoredLen = len;
        if (memory.draft && memory.draft->end == memory.totalLen &&
            memory.draft->begin < len && len <= memory.totalLen) state->restoredDraft = memory.draft;
        if (!engram_layer_ids.empty()) {
            state->engramHistory.assign(memory.engramHistory.begin(), memory.engramHistory.begin() + len);
        }
        const bool exact = len == memory.totalLen;
        for (int layer = 0; layer < block_cnt; layer++) {
            const DeepSeekV41LayerCache &src = memory.layers[layer];
            DeepSeekV41LayerCache &dst = state->layers[layer];
            dst.totalLen = len;
            // 环形缓存整体恢复；位置 >= len 的行不会被读取，之后会被新 token 覆盖
            V41RestoreTensor(dst.windowKV, src.windowKV);
            if (!attentionLayout[layer].writesKV) {
                continue;
            }
            const int ratio = attentionLayout[layer].ratio;
            const int blocks = len / ratio;
            dst.compressedBlocks = blocks;
            if (blocks > 0) {
                V41RestoreTensor(dst.compressedKV, src.compressedKV);
                if (dst.compressedKV.dims.size() == 3 && dst.compressedKV.dims[1] > blocks) {
                    dst.compressedKV.Resize({dst.compressedKV.dims[0], blocks, dst.compressedKV.dims[2]});
                }
                if (attentionLayout[layer].computesIndex) {
                    V41RestoreTensor(dst.indexK, src.indexK);
                    if (dst.indexK.dims.size() == 3 && dst.indexK.dims[1] > blocks) {
                        dst.indexK.Resize({dst.indexK.dims[0], blocks, dst.indexK.dims[2]});
                    }
                }
            }
            if (exact && src.rawTail > 0) {
                dst.rawTail = src.rawTail;
                V41RestoreTensor(dst.rawTailKV, src.rawTailKV);
                V41RestoreTensor(dst.rawTailScore, src.rawTailScore);
            } else {
                dst.rawTail = 0;
            }
        }
        return state;
    }

    void DeepSeekV41Model::TryRecordResponseContext(ResponseContext *context) {
        if (context == nullptr || !this->saveHistoryChat || V41PrefixCacheDisabled()) {
            return;
        }
        std::shared_ptr<DeepSeekV41RequestState> state;
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            auto it = v41States.find((const void*)&context->pastKeyValues);
            if (it != v41States.end()) {
                state = it->second;
            }
        }
        if (!state || state->totalLen <= 0 || context->allTokens.empty()) {
            return;
        }
        DeepSeekV41ImageCacheKeys imageKeys;
        if (!context->multimodalInput.empty()) {
            if (!ReadImageCacheKeys(context->multimodalInput, imageKeys)) return;
        } else if (V41HasImageToken(context->allTokens, image_token_id)) {
            return; // Missing media identity: never publish a token-only snapshot.
        }
        // A one-token completion has only consumed the prompt. Its N-token
        // snapshot may not roll back to N-1 (compression tail), so do not
        // evict a usable retry checkpoint for it when the cache is full.
        // This also covers a retry that restored N-1 instead of creating it.
        if (imageKeys.empty() && state->totalLen == context->inputTokens &&
            (state->retryCheckpoint || state->restoredLen == state->totalLen - 1) &&
            state->totalLen > 1 && int(context->allTokens.size()) >= state->totalLen) {
            std::lock_guard<std::mutex> guard(v41HistoryCache.locker);
            if (v41HistoryCache.memorys.size() >= size_t(v41HistoryCache.maxRecordNum)) {
                const auto &tokens = context->allTokens;
                std::vector<int> prefix(tokens.begin(), tokens.begin() + state->totalLen - 1);
                if (v41HistoryCache.memorys.count(std::make_pair(std::move(prefix), DeepSeekV41ImageCacheKeys{}))) return;
            }
        }
        auto memory = SnapshotState(*state, context->allTokens);
        if (!memory) return;
        for (const auto &key : imageKeys) {
            if (key[0] < memory->totalLen) memory->imageKeys.push_back(key);
        }
        v41HistoryCache.Record(memory);
    }

    bool DeepSeekV41Model::TryRestoreHistoryCache(std::vector<int> &inputTokens, int &cacheLen) {
        if (V41HasImageToken(inputTokens, image_token_id)) {
            cacheLen = 0;
            return false;
        }
        return TryRestoreHistoryCacheImpl(inputTokens, cacheLen, {});
    }

    bool DeepSeekV41Model::TryRestoreMultimodalHistoryCache(ResponseContext *context) {
        if (context == nullptr) return false;
        DeepSeekV41ImageCacheKeys imageKeys;
        if (!ReadImageCacheKeys(context->multimodalInput, imageKeys)) return false;
        return TryRestoreHistoryCacheImpl(context->currentTokens, context->cacheLen, imageKeys);
    }

    bool DeepSeekV41Model::TryRestoreHistoryCacheImpl(std::vector<int> &inputTokens, int &cacheLen,
                                                    const DeepSeekV41ImageCacheKeys &imageKeys) {
        cacheLen = 0;
        if (!this->saveHistoryChat || V41PrefixCacheDisabled()) {
            return false;
        }
        const int minTokens = V41PrefixCacheMinTokens();
        if ((int)inputTokens.size() <= minTokens) {
            return false;
        }
        auto candidates = v41HistoryCache.GetCandidates(inputTokens, imageKeys);
        std::shared_ptr<DeepSeekV41HistoryMemory> memory;
        int len = 0;
        for (auto &candidate : candidates) {
            if (candidate.second < minTokens) {
                break;
            }
            // 截断约束（滑窗 / 压缩尾块）最多需要回退几个 token
            int cur = candidate.second;
            for (int step = 0; step < 4 && cur >= minTokens && !CanTruncateHistory(*candidate.first, cur); step++) {
                cur--;
            }
            if (cur >= minTokens && CanTruncateHistory(*candidate.first, cur)) {
                memory = candidate.first;
                len = cur;
                break;
            }
        }
        if (!memory) return false;
        {
            std::lock_guard<std::mutex> guard(v41HistoryCache.locker);
            memory->flushTime = ++v41HistoryCache.flushTime;
        }
        auto state = RestoreState(*memory, len);
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            v41PendingRestoredState = state;
        }
        inputTokens.erase(inputTokens.begin(), inputTokens.begin() + len);
        cacheLen = len;
        return true;
    }

    void DeepSeekV41Model::TryRecordHistoryCache(const std::vector<int> &allTokens) {
        // 状态与 ResponseContext 绑定，记录在 TryRecordResponseContext 中完成
        (void)allTokens;
    }

    // ==================== 前向 ====================

    namespace {
        #include "deepseekv41-stub-kv.inc"

        int V41FirstPosition(const Data *positionIds) {
            if (positionIds == nullptr || positionIds->dims.size() == 0 || positionIds->Count(0) == 0) {
                return 0;
            }
            if (positionIds->dataDevice == DataDevice::CPU) {
                if (positionIds->dataType == DataType::FLOAT32)
                    return int(reinterpret_cast<const float *>(positionIds->cpuData)[0] + 1e-6);
                if (positionIds->dataType == DataType::INT32)
                    return reinterpret_cast<const int32_t *>(positionIds->cpuData)[0];
            }
            return V41ReadTokenIds(*positionIds).front();
        }
    }

    bool DeepSeekV41Model::TryForwardChunkedPrefill(
            const Data &inputIds, const Data &attentionMask, const Data &positionIds,
            std::vector<std::pair<Data, Data>> &pastKeyValues,
            const GenerationConfig &generationConfig, const LastTokensManager &lastTokens,
            std::vector<float> *logits, int &outputToken) {
        auto request = pastKeyValues.empty() ? nullptr : GetStateByFirstKey(&pastKeyValues[0].first);
        const bool checkpoint = request && !request->retryPrefix.empty();
        if (executionMode == ExecutionMode::Hybrid && !checkpoint &&
            TryForwardHybridChunkedPrefill(inputIds, attentionMask, positionIds,
                pastKeyValues, generationConfig, lastTokens, logits, outputToken)) {
            auto state = GetStateByFirstKey(&pastKeyValues[0].first);
            V41UpdateStubKV(pastKeyValues[0].first, pastKeyValues[0].second, state->totalLen);
            return true;
        }
        const int chunk = GetChunkedPrefillSize();
        if (decoderSwaTailLayer <= 0 || decoderSwaTailLayer >= block_cnt ||
            chunk <= window_size || inputIds.dims.size() != 2 || inputIds.dims[0] != 1 ||
            inputIds.dims[1] <= chunk || positionIds.dims.size() != 2 || positionIds.dims != inputIds.dims ||
            V41FirstPosition(&positionIds) != 0)
            return false;

        const bool hybrid = executionMode == ExecutionMode::Hybrid && !checkpoint && deviceMap.size() == 1;
        const auto ranks = hybrid ? V41TpDevices(deviceMap).size() : 0;
        const bool localHybrid = hybrid && ranks == 0 && !V41ReferenceMathEnabled() &&
            !std::getenv("FASTLLM_DSV41_DUMP_DIR");
        if (v41DsparkEnabled) {
            // The last full SWA window must reconstruct every draft tap.
            if (v41AttentionDP != 1 || v41DsparkTargetLayerIds.empty() ||
                *std::min_element(v41DsparkTargetLayerIds.begin(), v41DsparkTargetLayerIds.end()) < decoderSwaTailLayer)
                return false;
            // TP2 uses the same minimum stripe as the cache-only KV boundary.
            const bool exchangePrefix = ranks == 2 && dsv41::loadOptions().exchangeBudget &&
                chunk >= 4 * window_size && (!request || !request->pendingMultimodal) &&
                !weights.empty() && weights[0].size() > 2 && weights[0][2] &&
                weights[0][2]->dataType == NVFP4_BLOCK_32_E8M0 && CanMountHybridExchange();
            if (executionMode != ExecutionMode::Gpu && !localHybrid && !exchangePrefix) return false;
        }
        const int length = inputIds.dims[1];
        const int lastChunk = (length - 1) % chunk + 1;
        // Each cache-only chunk skips the decoder tail. Its successor must
        // rebuild a complete SWA window (plus the retry checkpoint, if any).
        // Borrow aligned rows from the penultimate chunk rather than replaying
        // every chunk when the last one would be a tiny decode-sized suffix.
        int borrow = 0;
        const int reserve = window_size + int(checkpoint);
        // When only a few rows remain, finish the penultimate SWA tail
        // (including draft taps) and append those rows via the small-batch
        // path. Borrowing a window would stream the early experts twice.
        bool appendTail = false;
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        appendTail = localHybrid && v41AttentionDP == 1 && window_size > 0 && chunk % window_size == 0 &&
            lastChunk <= window_size && lastChunk <= FASTLLM_CUDA_MOE_CACHE_MAX_BATCH &&
            generationConfig.IsSimpleGreedy() && !generationConfig.output_logits &&
            V41DeviceSpecUsesType(SelectMoeDeviceForLayer(0), "numa") && FastllmCudaMoeCacheRequested();
#endif
        if (lastChunk <= reserve && !appendTail) {
            if ((executionMode != ExecutionMode::Gpu && !localHybrid) || v41AttentionDP != 1 ||
                window_size <= 0 || chunk % window_size != 0) return false;
            // Hybrid prefill streams cold experts for each chunk. Keep
            // the large GEMMs together and lend just one aligned window:
            // lastChunk >= 1, and localHybrid excludes retry checkpoints.
            borrow = localHybrid ? window_size : (chunk / 2 / window_size) * window_size;
            if (chunk - borrow <= reserve || lastChunk + borrow <= reserve) return false;
        }
        if (V41HasImageToken(V41ReadTokenIds(inputIds), image_token_id)) return false;
        for (int layer : engram_layer_ids) if (layer >= decoderSwaTailLayer) return false;
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        if (localHybrid && !appendTail && GetMoeCpuCacheBytes() && (!request || !request->pendingMultimodal) &&
            TryDiskLayerPrefill(inputIds, chunk, borrow, pastKeyValues, generationConfig, lastTokens, logits, outputToken))
            return true;
#endif
        std::vector<std::vector<float>*> finalLogits{logits};
        for (int start = 0; start < length; ) {
            const auto begin = std::chrono::steady_clock::now();
            const int remaining = length - start;
            const int count = remaining - chunk == lastChunk ? chunk - borrow : std::min(chunk, remaining);
            const int left = remaining - count;
            const bool cacheOnly = left > 0 && !(appendTail && left == lastChunk);
            Data ids, positions;
            Split(inputIds, 1, start, start + count, ids);
            Split(positionIds, 1, start, start + count, positions);
            // Both calls are prompt chunks, even for one final row. Advance
            // draft state but never verify or propose on prompt tokens.
            auto config = generationConfig;
            if (appendTail) config.prefill_chunk_remaining = left;
            auto result = ForwardSingle(ids, positions, pastKeyValues, config,
                lastTokens, left ? nullptr : &finalLogits, nullptr, nullptr, cacheOnly);
            if (!left) outputToken = result[0];
            if (verbose) {
                const double seconds = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - begin).count();
                printf("[Prompt] Long Prefill ... (%d/%d, %d%%). Speed: %.2f tokens / s.\n",
                    start + count, length, (start + count) * 100 / length,
                    seconds > 0 ? count / seconds : 0);
                fflush(stdout);
            }
            start += count;
        }
        return true;
    }

    #include "deepseekv41_pd.inc"

    int DeepSeekV41Model::Forward(const Data &inputIds, const Data &attentionMask, const Data &positionIds,
                                  std::vector<std::pair<Data, Data> > &pastKeyValues,
                                  const GenerationConfig &generationConfig,
                                  const LastTokensManager &lastTokens,
                                  std::vector<float> *retLogits) {
        std::vector<std::vector<float>*> batchLogits;
        batchLogits.push_back(retLogits);
        return ForwardBatch(1, inputIds, attentionMask, positionIds, pastKeyValues,
                            generationConfig, lastTokens, &batchLogits)[0];
    }

    std::vector<int> DeepSeekV41Model::ForwardBatch(int batch, const Data &inputIds, const Data &attentionMask,
                                                    const Data &positionIds,
                                                    std::vector<std::pair<Data, Data> > &pastKeyValues,
                                                    const GenerationConfig &generationConfig,
                                                    const LastTokensManager &lastTokens,
                                                    std::vector<std::vector<float>*> *retLogits) {
        (void)attentionMask;
        AssertInFastLLM(batch == 1 && inputIds.dims.size() == 2 && inputIds.dims[0] == 1,
                        "DeepSeekV41Model::ForwardBatch only supports one sequence per call.");
        return ForwardSingle(inputIds, positionIds, pastKeyValues, generationConfig, lastTokens, retLogits,
                             nullptr, nullptr);
    }

    std::vector<int> DeepSeekV41Model::ForwardSingle(const Data &inputIds, const Data &positionIds,
                                                     std::vector<std::pair<Data, Data> > &pastKeyValues,
                                                     const GenerationConfig &generationConfig,
                                                     const LastTokensManager &lastTokens,
                                                     std::vector<std::vector<float>*> *retLogits,
                                                     const Data *inputEmbeds,
                                                     const std::vector<int> *imageMask, bool prefillCacheOnly) {
        ReleaseRetiredStates();
        const int seqlen = inputIds.dims[1];
        const int startPos = V41FirstPosition(&positionIds);
        AssertInFastLLM(inputEmbeds == nullptr ||
                        (inputEmbeds->dims.size() == 3 && inputEmbeds->dims[1] == seqlen &&
                         inputEmbeds->dims[2] == embed_dim),
                        "DeepSeekV41Model: inputEmbeds must be [1, seqlen, dim].");
        AssertInFastLLM(imageMask == nullptr || (int)imageMask->size() == seqlen,
                        "DeepSeekV41Model: imageMask length mismatch.");
        // 重建缓存时 V41ResetState 保留 pendingMultimodal（图像会重新编码）
        auto state = GetOrCreateState(pastKeyValues, startPos == 0);
        if (kvMemConfig.enabled) PrepareRequestStorage(state);

        // ---- DSpark：已经校验通过的 token 直接出队，不需要前向 ----
        if (v41DsparkEnabled && state->dspark && !state->dspark->pending.empty()) {
            int queued = DsparkTakePending(*state, inputIds, seqlen);
            if (queued >= 0) {
                if (!pastKeyValues.empty()) {
                    V41UpdateStubKV(pastKeyValues[0].first, pastKeyValues[0].second, state->totalLen);
                }
                return std::vector<int>{queued};
            }
        }
        AssertInFastLLM(state->totalLen == startPos,
                        "DeepSeekV41Model: position mismatch (cache has " + std::to_string(state->totalLen) +
                        " tokens, request starts at " + std::to_string(startPos) + ").");

        // 图文请求：第一个块编码全部图像，之后每个块把与图像 span 重叠的位置换成图像嵌入
        Data imageEmbeds;
        std::vector<int> imageMaskStorage;
        if (inputEmbeds == nullptr && state->pendingMultimodal != nullptr) {
            if (!state->imagesEncoded) {
                EncodeImageSpans(*state->pendingMultimodal, *state);
            }
            if (PrepareImageEmbeds(inputIds, startPos, *state, imageEmbeds, imageMaskStorage)) {
                inputEmbeds = &imageEmbeds;
                imageMask = &imageMaskStorage;
            }
        }

        std::vector<DeepSeekV41Segment> segments(1);
        segments[0].state = state;
        segments[0].startPos = startPos;
        segments[0].seqlen = seqlen;
        segments[0].offset = 0;
        segments[0].prefillCacheOnly = prefillCacheOnly;
        std::vector<GenerationConfig> generationConfigs(1, generationConfig);
        std::vector<std::pair<Data*, Data*> > samplingPastKeyValues;
        for (auto &kvPair : pastKeyValues) {
            samplingPastKeyValues.push_back(std::make_pair(&kvPair.first, &kvPair.second));
        }
        std::vector<int> ret =
            prefillCacheOnly ? ForwardSegments(segments, inputIds, inputEmbeds, imageMask, generationConfigs,
                                               lastTokens, retLogits, samplingPastKeyValues)
                             : ForwardSegmentsWithDspark(segments, inputIds, inputEmbeds, imageMask,
                                                         generationConfigs, lastTokens, retLogits,
                                                         samplingPastKeyValues, !isIntermediateChunkedPrefill &&
                                                         generationConfig.prefill_chunk_remaining < 0);
        if (!pastKeyValues.empty()) {
            V41UpdateStubKV(pastKeyValues[0].first, pastKeyValues[0].second, state->totalLen);
        }
        return ret;
    }

    std::vector<int> DeepSeekV41Model::ForwardBatch(int batch, const Data &inputIds,
                                                    const std::vector<Data*> &attentionMask,
                                                    const std::vector<Data*> &positionIds,
                                                    const std::vector<int> &seqLens,
                                                    std::vector<std::pair<Data*, Data*> > &pastKeyValues,
                                                    const std::vector<GenerationConfig> &generationConfigs,
                                                    const LastTokensManager &lastTokens,
                                                    std::vector<std::vector<float>*> *retLogits) {
        ReleaseRetiredStates();
        (void)attentionMask;
        AssertInFastLLM(batch >= 1 && (int)seqLens.size() == batch && (int)positionIds.size() == batch &&
                        (int)pastKeyValues.size() == batch * block_cnt &&
                        (int)generationConfigs.size() == batch,
                        "DeepSeekV41Model::ForwardBatch: inconsistent batch arguments.");
        int total = 0;
        for (int len : seqLens) {
            total += len;
        }
        AssertInFastLLM(inputIds.Count(0) == (uint64_t)total,
                        "DeepSeekV41Model::ForwardBatch: inputIds length does not match seqLens.");

        // Accepted tokens belong to each request's queue. Drain them before
        // scheduling any target/draft work for the remaining requests.
        std::vector<int> pendingRet(batch, -1);
        std::vector<char> isPending(batch, 0);
        int pendingCount = 0;
        Data cpuIds;
        if (v41DsparkEnabled) {
            cpuIds.CopyFrom(inputIds);
            cpuIds.ToDevice(DataDevice::CPU);
            int scan = 0;
            for (int i = 0; i < batch; i++) {
                auto state = GetStateByFirstKey(pastKeyValues[(size_t)i * block_cnt].first);
                if (state && state->dspark && !state->dspark->pending.empty()) {
                    Data one;
                    Split(cpuIds, cpuIds.dims.size() - 1, scan, scan + seqLens[i], one);
                    int queued = DsparkTakePending(*state, one, seqLens[i]);
                    if (queued >= 0) {
                        pendingRet[i] = queued;
                        isPending[i] = 1;
                        pendingCount++;
                    }
                }
                scan += seqLens[i];
            }
        }
        if (pendingCount == batch) {
            for (int i = 0; i < batch; i++) {
                auto state = GetStateByFirstKey(pastKeyValues[(size_t)i * block_cnt].first);
                if (state) {
                    V41UpdateStubKV(*pastKeyValues[(size_t)i * block_cnt].first,
                                    *pastKeyValues[(size_t)i * block_cnt].second, state->totalLen);
                }
            }
            return pendingRet;
        }
        // 有请求出队时，把剩下的请求重新拼成一次前向
        if (pendingCount > 0) {
            Data cpuIds;
            cpuIds.CopyFrom(inputIds);
            cpuIds.ToDevice(DataDevice::CPU);
            std::vector<Data*> activeMask, activePosition;
            std::vector<int> activeSeqLens, activeIndex;
            std::vector<std::pair<Data*, Data*> > activePast;
            std::vector<GenerationConfig> activeConfigs;
            std::vector<std::vector<float>*> activeLogits;
            LastTokensManager activeTokens;
            Data activeIds, part, catTmp;
            int scan = 0;
            bool first = true;
            for (int i = 0; i < batch; i++) {
                if (!isPending[i]) {
                    Split(cpuIds, cpuIds.dims.size() - 1, scan, scan + seqLens[i], part);
                    if (first) {
                        activeIds.CopyFrom(part);
                        first = false;
                    } else {
                        Cat(activeIds, part, activeIds.dims.size() - 1, catTmp);
                        activeIds.CopyFrom(catTmp);
                    }
                    activePosition.push_back(positionIds[i]);
                    activeSeqLens.push_back(seqLens[i]);
                    activeConfigs.push_back(generationConfigs[i]);
                    activeIndex.push_back(i);
                    for (int l = 0; l < block_cnt; l++) {
                        activePast.push_back(pastKeyValues[(size_t)i * block_cnt + l]);
                    }
                    if ((int)lastTokens.units.size() > i) {
                        activeTokens.units.push_back(lastTokens.units[i]);
                    }
                    if (retLogits != nullptr && (int)retLogits->size() > i) {
                        activeLogits.push_back((*retLogits)[i]);
                    }
                }
                scan += seqLens[i];
            }
            std::vector<Data*> emptyMask;
            auto sub = ForwardBatch((int)activeSeqLens.size(), activeIds, emptyMask, activePosition,
                                    activeSeqLens, activePast, activeConfigs, activeTokens,
                                    retLogits != nullptr ? &activeLogits : nullptr);
            for (size_t k = 0; k < activeIndex.size(); k++) {
                pendingRet[activeIndex[k]] = sub[k];
            }
            for (int i = 0; i < batch; i++) {
                if (isPending[i]) {
                    auto state = GetStateByFirstKey(pastKeyValues[(size_t)i * block_cnt].first);
                    if (state) {
                        V41UpdateStubKV(*pastKeyValues[(size_t)i * block_cnt].first,
                                        *pastKeyValues[(size_t)i * block_cnt].second, state->totalLen);
                    }
                }
            }
            return pendingRet;
        }

        std::vector<DeepSeekV41Segment> segments(batch);
        int offset = 0;
        for (int i = 0; i < batch; i++) {
            const int startPos = V41FirstPosition(positionIds[i]);
            auto state = GetStateByFirstKey(pastKeyValues[(size_t)i * block_cnt].first);
            if (!state) {
                AssertInFastLLM(startPos == 0,
                                "DeepSeekV41Model::ForwardBatch: request state is missing for a continuing request.");
                state = std::make_shared<DeepSeekV41RequestState>();
                state->layers.resize(block_cnt);
                std::lock_guard<std::mutex> guard(v41StateMutex);
                RegisterState(nullptr, (const void*)pastKeyValues[(size_t)i * block_cnt].first, state);
            } else if (startPos == 0 && state->totalLen != 0) {
                V41ResetState(*state, block_cnt);
            }
            AssertInFastLLM(state->totalLen == startPos,
                            "DeepSeekV41Model: position mismatch in batch (cache has " +
                            std::to_string(state->totalLen) + " tokens, request starts at " +
                            std::to_string(startPos) + ").");
            if (kvMemConfig.enabled) PrepareRequestStorage(state);
            segments[i].state = state;
            segments[i].startPos = startPos;
            segments[i].seqlen = seqLens[i];
            segments[i].offset = offset;
            offset += seqLens[i];
        }

        std::vector<int> ret;
        if (batch > 1) {
            static bool announced = false;
            if (!announced) {
                announced = true;
                printf("[Fastllm] DeepSeek-V4.1: batched forward active (batch = %d).\n", batch);
                fflush(stdout);
            }
        }
        // Compatible decode requests share one layerwise verification batch.
        // Other phases/configurations retain the bounded per-request fallback.
#ifdef USE_CUDA
        const bool distributedVerify = executionMode == ExecutionMode::Gpu &&
            CudaV41DistributedVerify(v41DsparkTpDevices, v41AttentionDP);
        const bool verifyAcrossOwners = distributedVerify ||
            (executionMode == ExecutionMode::Gpu && v41AttentionDP == 8 && V41VerifyOwnerFfnEnabled());
#else
        const bool verifyAcrossOwners = false;
#endif
        // Only scheduled text chunks have a non-negative remaining count.
        // They have no proposals to verify, even when a final chunk has one row.
        const bool dpPrefill = v41AttentionDP == 8 && executionMode == ExecutionMode::Gpu &&
            std::all_of(generationConfigs.begin(), generationConfigs.end(),
                        [](const GenerationConfig &c) { return c.prefill_chunk_remaining >= 0; });
        const bool batchedVerify = !dpPrefill && v41DsparkEnabled && (v41AttentionDP == 1 || verifyAcrossOwners) &&
            std::all_of(segments.begin(), segments.end(), [&](const DeepSeekV41Segment &seg) {
                const size_t i = &seg - segments.data();
                return seg.seqlen == 1 && seg.startPos > 0 && seg.state->dspark &&
                    !seg.state->dspark->disabled && DsparkSupportsRequest(generationConfigs[i], *seg.state);
            });
        // A live regroup can create a transient packed verifier shape. Keep
        // each request's provisional KV on a qualified verifier: cover the
        // active batch with the largest retained widths, preserving row order.
        bool partitionVerify = false;
#ifdef USE_CUDA
        std::vector<char> fullProposal;
        if (batch > 1 && batchedVerify && (v41AttentionDP == 1 || distributedVerify) &&
            v41DsparkTpDevices.size() > 1 && GetFastllmEnv().cudaGraph) {
            // A full request count is not a full verification shape: a fresh
            // or restored request can have only its anchor while its neighbors
            // already own drafts. Keep those rows out of the steady verifier.
            fullProposal.reserve(batch);
            for (const auto &s : segments) {
                const int id = cpuIds.dataType == FLOAT32 ? int(reinterpret_cast<const float*>(cpuIds.cpuData)[s.offset])
                    : reinterpret_cast<const int32_t*>(cpuIds.cpuData)[s.offset];
                fullProposal.push_back(DsparkHasFullVerifyInput(s, id));
            }
            // A restored or collocated request can have a different owner
            // layout. Never admit an unwarmed target width on that basis.
            if (distributedVerify && batch <= v41DpVerifyCapacity) {
                std::vector<bool> used(v41AttentionDP, false);
                for (int i = 0; i < batch; ++i) {
                    if (!fullProposal[i]) continue;
                    PrepareAttentionState(segments[i].state);
                    const int owner = segments[i].state->attentionGroup;
                    if (owner < 0 || owner >= v41AttentionDP || used[owner]) {
                        fullProposal[i] = false;
                    } else {
                        used[owner] = true;
                    }
                }
            }
            partitionVerify = !CanBatchDspark(batch) ||
                std::find(fullProposal.begin(), fullProposal.end(), false) != fullProposal.end();
        }
#endif
        bool splitBatch = partitionVerify;
        if (batch > 1) {
            const int chunkLimit = std::max(1, GetChunkedPrefillSize());
            for (int i = 0; i < batch; ++i) {
                const auto &seg = segments[i];
                const bool speculate = DsparkSupportsRequest(generationConfigs[i], *seg.state) &&
                    (!seg.state->dspark || !seg.state->dspark->disabled);
                if (seg.seqlen > chunkLimit || (speculate && !batchedVerify && !dpPrefill)) splitBatch = true;
            }
        }
        if (splitBatch) {
            Data cpuIds;
            cpuIds.CopyFrom(inputIds);
            cpuIds.ToDevice(DataDevice::CPU);
            for (int i = 0; i < batch; ) {
                int count = 1;
#ifdef USE_CUDA
                if (partitionVerify) {
                    if (fullProposal[i]) {
                        while (i + count < batch && fullProposal[i + count]) ++count;
                        while (count > 1 && !CanBatchDspark(count)) --count;
                    }
                }
#endif
                const int end = i + count, offset = segments[i].offset;
                std::vector<DeepSeekV41Segment> group(segments.begin() + i, segments.begin() + end);
                for (auto &seg : group) seg.offset -= offset;
                Data curIds;
                Split(cpuIds, 1, offset, segments[end - 1].offset + segments[end - 1].seqlen, curIds);
                std::vector<GenerationConfig> curConfigs(generationConfigs.begin() + i, generationConfigs.begin() + end);
                LastTokensManager curTokens;
                std::vector<std::vector<float>*> curLogits;
                for (int j = i; j < end; ++j) {
                    if (int(lastTokens.units.size()) > j) curTokens.units.push_back(lastTokens.units[j]);
                    if (retLogits && int(retLogits->size()) > j) curLogits.push_back((*retLogits)[j]);
                }
                std::vector<std::pair<Data*, Data*>> curPastKeyValues(
                    pastKeyValues.begin() + size_t(i) * block_cnt, pastKeyValues.begin() + size_t(end) * block_cnt);
                auto cur = ForwardSegmentsWithDspark(group, curIds, nullptr, nullptr, curConfigs, curTokens,
                    retLogits ? &curLogits : nullptr, curPastKeyValues, true);
                ret.insert(ret.end(), cur.begin(), cur.end());
                i = end;
            }
        } else {
            ret = ForwardSegmentsWithDspark(segments, inputIds, nullptr, nullptr, generationConfigs, lastTokens,
                                            retLogits, pastKeyValues, !dpPrefill && (batch == 1 || batchedVerify));
        }
        for (int i = 0; i < batch; i++) {
            V41UpdateStubKV(*pastKeyValues[(size_t)i * block_cnt].first, *pastKeyValues[(size_t)i * block_cnt].second,
                            segments[i].state->totalLen);
        }
        return ret;
    }

    // ==================== decode / DSpark 校验的 CUDA Graph ====================
    //
    // 整段前向没办法一次捕获：Engram 查表在 CPU 上做、压缩 KV 与 indexer key 用
    // Expansion + CatDirect 追加（写偏移是 host 状态、容量按 1.5 倍增长会重新分配）、
    // 滑窗 KV 是环形缓冲（写位置随 token 变）、两级 indexer 的候选数随上下文增长、
    // 路由专家还可能落在 cpu / numa 上。这些"随 token 变化"的部分全部集中在每层的
    // 注意力核心与 MoE 两处。
    //
    // 因此这里按层做分段捕获，每层只捕获两段与位置无关的纯 GPU 计算：
    //   pre  : hc_attn 混合 -> attn_norm -> wq_a / q_norm / wq_b、wkv / kv_norm
    //          -> compressor 的 wkv / wgate 投影、indexer 的 wq_b / weights_proj 投影
    //   post : wo_a -> wo_b -> hc 残差 -> hc_ffn 混合 -> ffn_norm
    //          -> 路由 gate + SelectExpert -> 共享专家
    // 两段之间（RoPE、压缩追加、indexer 打分与 top-k、稀疏注意力、滑窗写入）以及
    // post 之后（MergeMOEBlock、共享专家相加、hc 残差）保持逐算子执行。
    //
    // 这样图里不含任何 startPos、缓存长度或缓存指针：图一旦捕获，在权重与设备布局
    // 不变的前提下一直有效，上下文增长不会让它失效，也不需要为 KV 预分配上下文上限。
    // 代价是每步仍有约 9 个逐算子调用/层（注意力核心 + MoE 前后），捕获掉的是
    // 每层约 20 个算子里的全部稠密计算。
    //
    // 图只读写权重和下面这个常驻工作区，不碰任何请求私有的状态，所以整个模型共用
    // 每种 token 数一份图。并发前向用 try_lock 抢工作区，抢不到就走逐算子。

    // 每层的分段数：pre / post / route / sharedExpert
    static constexpr int kV41GraphSegmentsPerLayer = 4;

    // 回放时被跳过的 host 侧形状变更。捕获时记下，回放时原样补上。
    struct DeepSeekV41GraphSegmentMeta {
        int sharedSource = -1;
        bool containsGpuMoe = false;
        void *compressorInput = nullptr, *beforeCompressor = nullptr;
        void *beforeIndexProjection = nullptr;
        std::vector<void *> indexProjectionNodes;
        int composedLast = -1;
        std::vector<int> qDims, kvDims, qIdxDims;
        std::vector<int> ffnDims, ffnInputDims, expertIndexDims, expertScoreDims;
        std::vector<void *> kvOutputs, rawKVOutputs, rawScoreOutputs;
        bool swapHidden = false;
        bool ffnInputQuantizedReady = false;
        V41SharedExpertPartition sharedExpertPartition = V41SharedExpertPartition::Replicated;
    };

#ifdef USE_CUDA
    DeepSeekV41Model::ScopedTpDispatch::ScopedTpDispatch(
            bool enabled, const std::vector<int> &devices) : enabled(enabled), devices(devices) {
        if (enabled) previous = MultiCudaSetPersistentAsyncDispatch(true);
    }

    DeepSeekV41Model::ScopedTpDispatch::~ScopedTpDispatch() {
        if (enabled) {
            const int originalDevice = FastllmCudaGetDevice();
            // Drain each worker unless Finish already waited for all rank
            // completion events through the blocking result readback.
            if (!deviceWorkComplete && !MultiCudaRunDeviceCallbacksEnqueueOnly(devices,
                    [](int, int device) { FastllmCudaSyncDevice(device); })) {
                for (int device : devices) FastllmCudaSyncDevice(device);
            }
            FastllmCudaSetDevice(originalDevice);
            MultiCudaSetPersistentAsyncDispatch(previous);
        }
    }

    namespace {
        // Capture needs two eager passes. Keep the capture threshold and
        // synthetic warmup schedule in sync (including the final replay).
        constexpr int kV41GraphWarmups = 2;
        constexpr int kV41SmallGraphRows = 8;

        bool V41DecodeCudaGraphVerbose() {
            static const bool v = V41EnvFlag("FASTLLM_DSV41_CUDA_GRAPH_DEBUG");
            return v;
        }

        struct DeepSeekV41GraphDeviceState {
            int device = -1;
            void *workerStartEvent = nullptr;
            void *workerEndEvent = nullptr;
        };

        // 一段 = 每个 TP rank 一张图，外加回放时要补上的 host 侧形状变更。
        struct DeepSeekV41GraphSegment : DeepSeekV41GraphSegmentMeta {
            std::vector<void*> graphs;
            std::vector<void*> execs;
            std::vector<void*> composedGraphs, composedExecs;
            // 这一段本来就进不了图（例如专家数超过 CUDA 路由 kernel 的上限、
            // 只能走 CPU 参考路由），占位保持段号对齐，捕获与回放时都逐算子执行。
            bool passthrough = false;
        };

        struct V41SharedGraphPins {
            std::vector<void*> pointers;
            ~V41SharedGraphPins() { FastllmCudaGraphMemoryPoolRelease(pointers); }
        };

        struct DeepSeekV41CudaGraphState {
            bool disabled = false;             // 捕获或回放失败后永久退回逐算子
            bool captured = false;
            bool capturing = false;
            bool replaying = false;
            bool captureFailed = false;
            int warmupRounds = 0;
            bool verification = false;
            bool retainedVerification = false;
            int pipelineFirstLayer = -1;
            int blockCnt = 0;
            std::string signature;             // 设备布局 / dtype 等，变化时重新捕获
            std::vector<int> devices;          // 参与的 CUDA 设备（单卡时只有一个）
            bool tensorParallel = false;
            std::vector<DeepSeekV41GraphDeviceState> deviceStates;
            std::vector<DeepSeekV41GraphSegment> segments;
            std::vector<void*> reservedPointers;
            // DP rank pieces and their parent share one capture transaction.
            // Each graph retains the pins even when another slot is invalidated.
            std::shared_ptr<V41SharedGraphPins> parallelPins;
            std::vector<size_t> captureAllocations;
            std::vector<std::vector<size_t>> segmentAllocations;
            std::string captureError;
            // 捕获时工作区里各边界张量的设备地址。回放前逐一核对，任何一个搬了家
            // 都说明图里烤死的地址已经失效，销毁重捕获；反复失效就彻底关掉。
            std::vector<const void*> boundaryPointers;
            int recaptureCount = 0;
            long long replayCount = 0;
            int composedThrough = -1;
            std::unique_ptr<DeepSeekV41DecodeWorkspace> workspace;
            // Shared across batch-size slots with the same device layout. Keep
            // derived weights out of the model weight map used by eager readers.
            std::shared_ptr<std::map<int, Data>> packedQkvWeights;
            std::shared_ptr<std::map<int, V41CompressorWeights>> compressorWeights;

            DeepSeekV41CudaGraphState() : workspace(new DeepSeekV41DecodeWorkspace()) {}

            std::shared_ptr<void> fullDecode;
            bool fullVerifyAttempted = false;
            void *sharedStream = nullptr, *sharedReady = nullptr, *sharedDone = nullptr;
            void *stageReady = nullptr;
            bool sharedPending = false;

            void JoinShared() {
                if (!sharedPending) return;
                FastllmCudaCurrentThreadStreamWaitEvent(sharedDone);
                sharedPending = false;
            }

            void DestroyCapturedGraph() {
                const int oriDevice = FastllmCudaGetDevice();
                if (sharedStream) {
                    FastllmCudaSetDevice(devices[0]);
                    FastllmCudaStreamSynchronize(sharedStream);
                    FastllmCudaStreamDestroy(sharedStream);
                    FastllmCudaEventDestroy(sharedReady);
                    FastllmCudaEventDestroy(sharedDone);
                    sharedStream = sharedReady = sharedDone = nullptr;
                    sharedPending = false;
                    FastllmCudaSetDevice(oriDevice);
                }
                if (stageReady) {
                    FastllmCudaSetDevice(devices.front());
                    FastllmCudaSyncDevice(devices.front());
                    FastllmCudaEventDestroy(stageReady); stageReady = nullptr;
                    FastllmCudaSetDevice(oriDevice);
                }
                fullDecode.reset();
                fullVerifyAttempted = false;
                for (auto &segment : segments) {
                    for (size_t i = 0; i < segment.composedExecs.size(); ++i) {
                        FastllmCudaSetDevice(deviceStates[i].device);
                        if (segment.composedExecs[i]) FastllmCudaGraphExecDestroy(segment.composedExecs[i]);
                        if (segment.composedGraphs[i]) FastllmCudaGraphDestroy(segment.composedGraphs[i]);
                    }
                    for (size_t i = 0; i < segment.execs.size() && i < deviceStates.size(); i++) {
                        if (segment.execs[i] != nullptr) {
                            FastllmCudaSetDevice(deviceStates[i].device);
                            FastllmCudaGraphExecDestroy(segment.execs[i]);
                        }
                    }
                    for (size_t i = 0; i < segment.graphs.size() && i < deviceStates.size(); i++) {
                        if (segment.graphs[i] != nullptr) {
                            FastllmCudaSetDevice(deviceStates[i].device);
                            FastllmCudaGraphDestroy(segment.graphs[i]);
                        }
                    }
                }
                segments.clear();
                boundaryPointers.clear();
                FastllmCudaSetDevice(oriDevice);
                if (!reservedPointers.empty()) {
                    FastllmCudaGraphMemoryPoolRelease(reservedPointers);
                    reservedPointers.clear();
                }
                parallelPins.reset();
                captured = false;
                capturing = false;
                replaying = false;
                captureFailed = false;
                warmupRounds = 0;
                captureAllocations.clear();
                segmentAllocations.clear();
            }

            void ResetWorkspace() {
                workspace.reset(new DeepSeekV41DecodeWorkspace());
            }

            ~DeepSeekV41CudaGraphState() {
                DestroyCapturedGraph();
                workspace.reset();
                const int oriDevice = FastllmCudaGetDevice();
                for (auto &deviceState : deviceStates) {
                    FastllmCudaSetDevice(deviceState.device);
                    if (deviceState.workerStartEvent != nullptr) {
                        FastllmCudaEventDestroy(deviceState.workerStartEvent);
                    }
                    if (deviceState.workerEndEvent != nullptr) {
                        FastllmCudaEventDestroy(deviceState.workerEndEvent);
                    }
                }
                FastllmCudaSetDevice(oriDevice);
            }

            void PrepareDevices(const std::vector<int> &nextDevices, bool tp) {
                if (!deviceStates.empty()) {
                    return;
                }
                tensorParallel = tp;
                devices = nextDevices;
                const int oriDevice = FastllmCudaGetDevice();
                for (int device : nextDevices) {
                    DeepSeekV41GraphDeviceState deviceState;
                    deviceState.device = device;
                    if (tp) {
                        FastllmCudaSetDevice(device);
                        deviceState.workerStartEvent = FastllmCudaEventCreate();
                        deviceState.workerEndEvent = FastllmCudaEventCreate();
                    }
                    deviceStates.push_back(deviceState);
                }
                FastllmCudaSetDevice(oriDevice);
            }
        };

        std::shared_ptr<DeepSeekV41CudaGraphState> V41GetCudaGraphState(std::shared_ptr<void> &slot) {
            if (slot == nullptr) {
                slot = std::shared_ptr<void>(new DeepSeekV41CudaGraphState(), [](void *ptr) {
                    delete (DeepSeekV41CudaGraphState*)ptr;
                });
            }
            return std::shared_ptr<DeepSeekV41CudaGraphState>(
                slot, (DeepSeekV41CudaGraphState*)slot.get());
        }

        void V41ComposeGraphSegments(DeepSeekV41CudaGraphState &state,
                                     bool crossLayer, const std::vector<int> &engramLayers) {
            if (!state.tensorParallel) return;
            const int original = FastllmCudaGetDevice();
            for (int first = 1; first + 2 < (int)state.segments.size(); first += 4) {
                if (!state.segments[first + 2].containsGpuMoe) continue;
                bool eligible = true;
                for (int i = first; i <= first + 2; ++i)
                    eligible &= !state.segments[i].passthrough &&
                        state.segments[i].graphs.size() == state.deviceStates.size();
                if (!eligible) continue;
                int last = first + 2;
                const int nextLayer = (first + 3) / kV41GraphSegmentsPerLayer;
                if (crossLayer &&
                    first + 3 < (int)state.segments.size() &&
                    std::find(engramLayers.begin(), engramLayers.end(), nextLayer) == engramLayers.end() &&
                    !state.segments[first + 3].passthrough &&
                    state.segments[first + 3].graphs.size() == state.deviceStates.size()) last = first + 3;
                auto &target = state.segments[first];
                target.composedLast = last;
                const int ranks = (int)state.deviceStates.size();
                target.composedGraphs.assign(ranks, nullptr);
                target.composedExecs.assign(ranks, nullptr);
                for (int rank = 0; rank < ranks && eligible; ++rank) {
                    FastllmCudaSetDevice(state.deviceStates[rank].device);
                    std::vector<const void *> children;
                    for (int child = first; child <= last; ++child)
                        children.push_back(state.segments[child].graphs[rank]);
                    eligible = FastllmCudaGraphCompose(children.data(), (int)children.size(),
                        &target.composedGraphs[rank], &target.composedExecs[rank]);
                }
                if (!eligible) {
                    for (int rank = 0; rank < ranks; ++rank) {
                        FastllmCudaSetDevice(state.deviceStates[rank].device);
                        if (target.composedExecs[rank]) FastllmCudaGraphExecDestroy(target.composedExecs[rank]);
                        if (target.composedGraphs[rank]) FastllmCudaGraphDestroy(target.composedGraphs[rank]);
                    }
                    target.composedExecs.clear();
                    target.composedGraphs.clear();
                }
            }
            FastllmCudaSetDevice(original);
        }

        // 回放一段：单卡直接 Launch；TP 下每个 rank 一张图，必须由各自的常驻 worker
        // 线程同时发射（图里含 rank 间的集合通信，只发射 root 会把其它 rank 挂死）。
        bool V41LaunchGraphSegment(DeepSeekV41CudaGraphState &state, int index,
                                   bool workerOrderedReplay = false) {
            if (index < 0 || index >= (int)state.segments.size() || state.deviceStates.empty()) {
                return false;
            }
            if (index == 0) state.composedThrough = -1;
            if (state.captured && index <= state.composedThrough) return true;
            DeepSeekV41GraphSegment &segment = state.segments[index];
            const bool composed = state.captured && !segment.composedExecs.empty();
            const auto &execs = composed ? segment.composedExecs : segment.execs;
            if (execs.size() != state.deviceStates.size()) {
                return false;
            }
            if (!state.tensorParallel) {
                FastllmCudaSetDevice(state.deviceStates[0].device);
                return execs[0] != nullptr && FastllmCudaGraphLaunch(execs[0]);
            }
            std::vector<int> devices;
            devices.reserve(state.deviceStates.size());
            for (auto &deviceState : state.deviceStates) {
                devices.push_back(deviceState.device);
            }
            const int launchCount = (int)devices.size();
            std::vector<int> launchOk(devices.size(), 0);
            std::atomic<int> launchReady{0};
            std::function<void(int, int)> launchOne = [&](int rank, int device) {
                bool ready = rank >= 0 && rank < launchCount &&
                             state.deviceStates[rank].device == device &&
                             execs[rank] != nullptr;
                launchReady.fetch_add(1, std::memory_order_release);
                while (launchReady.load(std::memory_order_acquire) < launchCount) {
                    std::this_thread::yield();
                }
                if (ready) {
                    FastllmCudaSetDevice(device);
                    launchOk[rank] = FastllmCudaGraphLaunch(execs[rank]) ? 1 : 0;
                }
            };
            bool previousAsync = MultiCudaSetPersistentAsyncDispatch(true);
            // Ordinary GPU decode produces and consumes graph boundaries on
            // the same persistent rank streams. The host only updates metadata
            // between them, so no round trip through the caller streams is
            // needed. Capture validation and paths with host consumers retain
            // the normal bidirectional handoff.
            bool launched = workerOrderedReplay && state.captured &&
                MultiCudaRunDeviceCallbacksEnqueueOnly(devices, launchOne);
            if (!launched) launched = MultiCudaRunDeviceCallbacks(devices, launchOne);
            MultiCudaSetPersistentAsyncDispatch(previousAsync);
            const bool ok = launched && std::all_of(launchOk.begin(), launchOk.end(),
                                                    [](int v) { return v != 0; });
            if (ok && composed) state.composedThrough = segment.composedLast;
            return ok;
        }

        // 捕获一段。TP 下用 workerStart / workerEnd 事件把常驻 worker 的 stream 接进
        // 调用线程正在捕获的图（V4 的做法），捕获结束后立刻回放一次校验。
        bool V41CaptureGraphSegment(DeepSeekV41CudaGraphState &state,
                                    const std::function<void()> &body, bool containsExperts = false) {
            if (state.deviceStates.empty() || state.captureFailed) {
                return false;
            }
            const int originalDevice = FastllmCudaGetDevice();
            const int deviceCount = (int)state.deviceStates.size();
            DeepSeekV41GraphSegment segment;
            segment.graphs.assign(deviceCount, nullptr);
            segment.execs.assign(deviceCount, nullptr);

            int begunCaptures = 0;
            bool captureOk = true;
            for (auto &deviceState : state.deviceStates) {
                FastllmCudaSetDevice(deviceState.device);
                if (!FastllmCudaGraphBeginCapture()) {
                    captureOk = false;
                    break;
                }
                begunCaptures++;
            }

            std::vector<int> devices;
            std::vector<void*> workerStartEvents, workerEndEvents;
            for (auto &deviceState : state.deviceStates) {
                devices.push_back(deviceState.device);
                workerStartEvents.push_back(deviceState.workerStartEvent);
                workerEndEvents.push_back(deviceState.workerEndEvent);
            }

            bool workersJoined = false;
            if (captureOk && state.tensorParallel) {
                for (auto &deviceState : state.deviceStates) {
                    FastllmCudaSetDevice(deviceState.device);
                    FastllmCudaEventRecordCurrentThread(deviceState.workerStartEvent);
                }
                workersJoined = MultiCudaGraphWorkersWaitEvents(devices, workerStartEvents);
                captureOk = workersJoined;
            }

            if (captureOk) {
                state.capturing = true;
                body();
                state.capturing = false;
                captureOk = !FastllmCudaGetThreadError() && !FastllmCudaGetGraphError();
                if (!captureOk) state.captureError = FastllmCudaGraphLastError();
            }

            if (workersJoined) {
                if (!MultiCudaGraphWorkersRecordEvents(devices, workerEndEvents)) {
                    captureOk = false;
                }
                for (auto &deviceState : state.deviceStates) {
                    FastllmCudaSetDevice(deviceState.device);
                    FastllmCudaCurrentThreadStreamWaitEvent(deviceState.workerEndEvent);
                }
            }

            if (begunCaptures == deviceCount) {
                for (auto &deviceState : state.deviceStates) {
                    FastllmCudaSetDevice(deviceState.device);
                    if (FastllmCudaGraphCaptureInvalidated()) {
                        captureOk = false;
                    }
                }
            } else {
                captureOk = false;
            }

            bool endOk = begunCaptures == deviceCount;
            for (int index = 0; index < begunCaptures; index++) {
                FastllmCudaSetDevice(state.deviceStates[index].device);
                void *graph = nullptr;
                bool oneEndOk = FastllmCudaGraphEndCapture(&graph) && graph != nullptr;
                if (oneEndOk) {
                    segment.graphs[index] = graph;
                } else if (graph != nullptr) {
                    FastllmCudaGraphDestroy(graph);
                }
                endOk &= oneEndOk;
            }
            captureOk &= endOk;

            if (captureOk) {
                for (int index = 0; index < deviceCount; index++) {
                    FastllmCudaSetDevice(state.deviceStates[index].device);
                    const int regions = FastllmCudaGraphOptimizeParallelRegions(segment.graphs[index]);
                    // Allocation nodes forbid marker removal. The optimizer
                    // returns before mutation, so keep the captured serial
                    // topology instead of discarding an otherwise valid graph.
                    if (regions < 0 && regions != FASTLLM_CUDA_GRAPH_RECAPTURE_WITHOUT_PARALLEL_MARKERS) {
                        captureOk = false;
                        break;
                    }
                }
            }
            if (captureOk && !(containsExperts &&
                    FastllmCudaTryV41JoinedExpertGraphs(devices, segment.graphs, segment.execs))) {
                for (int index = 0; index < deviceCount; index++) {
                    FastllmCudaSetDevice(state.deviceStates[index].device);
                    void *fused = nullptr;
                    if (containsExperts && FastllmCudaTryV41ExpertSendGraph(segment.graphs[index],
                            &fused, &segment.execs[index])) {
                        FastllmCudaGraphDestroy(segment.graphs[index]);
                        segment.graphs[index] = fused;
                        continue;
                    }
                    if (!FastllmCudaGraphInstantiate(segment.graphs[index], &segment.execs[index]) ||
                        segment.execs[index] == nullptr) {
                        captureOk = false;
                        break;
                    }
                }
            }

            if (captureOk) {
                state.segments.push_back(segment);
                captureOk = V41LaunchGraphSegment(state, (int)state.segments.size() - 1);
                if (!captureOk) {
                    segment = state.segments.back();
                    state.segments.pop_back();
                }
            }

            if (!captureOk) {
                if (state.captureError.empty()) state.captureError = FastllmCudaGraphLastError();
                for (int index = 0; index < deviceCount; index++) {
                    FastllmCudaSetDevice(state.deviceStates[index].device);
                    if (segment.execs[index] != nullptr) {
                        FastllmCudaGraphExecDestroy(segment.execs[index]);
                    }
                    if (segment.graphs[index] != nullptr) {
                        FastllmCudaGraphDestroy(segment.graphs[index]);
                    }
                }
                state.captureFailed = true;
            }
            state.capturing = false;
            FastllmCudaSetDevice(originalDevice);
            return captureOk;
        }
    }
#endif

    struct DeepSeekV41Model::ForwardWorkspace {
        std::shared_ptr<AttentionParallelFrame> attentionParallel;
        DeepSeekV41Model &model;
        HybridPrefillStage *prefill = nullptr;
        HybridDecodeStage *pipeline = nullptr;
        const std::vector<DeepSeekV41Segment> &inputSegments;
        const Data &inputIds;
        const Data *inputEmbeds;
        const std::vector<int> *imageMask;
        const std::vector<GenerationConfig> &generationConfigsIn;
        const LastTokensManager &lastTokens;
        std::vector<std::vector<float>*> *retLogits;
        std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues;
        std::shared_ptr<EngramPrefetch> engramPrefetch;
        std::vector<int> tokenIds;
        int numSegments = 0;
        bool boundedPrefill = false, boundedTailPrepared = false;
        bool diskLayerMajor = false;
        std::unique_ptr<Data> kvStage;
        const Data *stagedSource = nullptr;
        int total = 0;
        std::vector<DeepSeekV41Segment> tailSegments;
        bool single = false;
        bool dsparkVerify = false;
    bool pathCapture = false;
        int seqlen = 0;
        bool hasImageTokens = false;
        bool fp8KV = false;
        bool fp4KV = false;
        bool quantKV = false, preferPackedIndex = false;
        int cmpQuantMode = 1;
        int cmpQuantBlock = 32;
        int idxQuantMode = 1;
        int idxQuantBlock = 32;
        std::vector<int> tpDevices;
        bool tp = false;
        bool tpAttention = false;
        // The TP workers may still read this staging buffer after PrepareInputs
        // returns. Keep it until the dispatch scope has drained at frame teardown.
        Data inputEmbedding;
        // Hold the replaceable cache tails for one serialized prompt.
        // Destroy the tensors and drain the MoE readers before returning them.
        std::vector<std::shared_ptr<CudaWorkspace>> uploadLeases;
        DeepSeekV41DecodeWorkspace localWorkspace;
        DeepSeekV41DecodeWorkspace *ws = &localWorkspace;
        bool graphActive = false;
        int dim = 0;
        int headDim = 0;
        float softmaxScale = 0;
        int indexTopK = 0;
        V41RopeParams windowRope{};
        V41RopeParams compressRope{};
        std::optional<HybridMoeDecodeStep> moeStep;
        Data *curHidden = nullptr;
        Data *nextHidden = nullptr;
        bool dumpDebug = false;
        int startPos0 = 0;
        std::string dumpSuffix;
        std::vector<char> segHasCandidates;
        std::vector<int> segHasTopK;
        Data *preMixPtr = nullptr;
        Data catTmp[2];
        bool cudaRouteCapturable = false;
        std::vector<Data*> moeWeights;
        bool hasSharedExpertOut = false;
        std::vector<int> ffnDims;
        bool combineFfnPostDispatch = false;
        bool captureGpuMoeTogether = false;
        // True only while the current layer is using the validated resident
        // MoE graph; ordinary hybrid layers retain their shared-expert path.
        bool residentMoeGraph = false;
        int finishedLayer = -1;
        int readyPrefillInputLayer = -1;
        int earlyExpertRows = 0;
        int readyQkvLayer = -1;
        int projectedPrefixLayer = -1;
        Data projectedPrefix;
#ifdef USE_CUDA
        bool GatherUniformSuffix(int take, Data *headInput = nullptr);
        std::shared_ptr<DeepSeekV41CudaGraphState> graphState, attentionGraphParent;
        bool attentionParentCapturing = false;
        V41AttentionGraphSchedule attentionCapture{};
        std::unique_lock<std::mutex> graphLock;
        bool graphReplay = false;
        bool graphCapture = false;
        Data *fullGraphHead = nullptr, *fullGraphLogits = nullptr;
        Data *fullGraphGreedyIds = nullptr, *fullGraphGreedyScores = nullptr;
        const std::map<int, void *> *fullGraphGreedyEvents = nullptr, *fullGraphGreedyHost = nullptr;
        bool graphPoolOpen = false;
        std::unique_ptr<FastllmCudaAllocationRecorder> allocationRecorder;
        bool workerOrderedGraphReplay = false;
        bool decodeQkvViewsPrepared = false;
        bool decodeOutputViewsPrepared = false;
        std::unique_ptr<ScopedTpDispatch> tpDecodeDispatch;
#endif
        ForwardWorkspace(DeepSeekV41Model &model, const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues)
          : model(model), inputSegments(inputSegments), inputIds(inputIds), inputEmbeds(inputEmbeds), imageMask(imageMask), generationConfigsIn(generationConfigsIn), lastTokens(lastTokens), retLogits(retLogits), samplingPastKeyValues(samplingPastKeyValues) {}
    };
#include "deepseekv41_parallel.inc"
#include "deepseekv41_memory.inc"

    DeepSeekV41Model::ForwardState::ForwardState(DeepSeekV41Model &model, const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues, HybridPrefillStage *prefill, HybridDecodeStage *pipeline)
        : work(new ForwardWorkspace(model, inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn, lastTokens, retLogits, samplingPastKeyValues)) {
        work->prefill = prefill;
        work->pipeline = pipeline;
        model.PrepareForward(*work);
    }
    DeepSeekV41Model::ForwardState::~ForwardState() = default;
    void DeepSeekV41Model::ForwardState::PrepareInputs() { work->model.PrepareForwardInputs(*work); }
    bool DeepSeekV41Model::ForwardState::FullGraph(bool inputsPrepared) {
#ifdef USE_CUDA
        const bool replayed = work->model.TryFullDecodeGraph(*work, inputsPrepared);
    // A tentative launch before input preparation may decline. Count the final decision only.
    if (work->dsparkVerify && (inputsPrepared || replayed))
        flrt::paths::verification(work->seqlen, replayed, work->pathCapture);
        bool resolved = false;
        for (const auto &segment : work->inputSegments) {
            if (!segment.spec || !segment.spec->resolveDraftIds) continue;
            auto resolve = std::move(segment.spec->resolveDraftIds);
            resolve();
            resolved = true;
        }
        if (resolved) work->model.PrepareTokenHistory(*work);
        return replayed;
#else
        return false;
#endif
    }
    int DeepSeekV41Model::ForwardState::Layers() const {
        const int end = work->inputSegments[0].prefillCacheOnly ?
            work->model.decoderSwaTailLayer : work->model.block_cnt;
        return work->pipeline ? work->pipeline->endLayer :
            work->prefill ? std::min(end, work->prefill->endLayer) : end;
    }
    void DeepSeekV41Model::ForwardState::BeginLayer(int layer) { work->model.BeginForwardLayer(*work, layer); }
    void DeepSeekV41Model::ForwardState::EndLayer(int layer) {
        if (work->finishedLayer != layer)
            work->model.EndForwardLayer(*work, layer);
    }
    void DeepSeekV41Model::ForwardState::BeginHybridStep() {
        if (work->model.executionMode == ExecutionMode::Hybrid) {
            work->moeStep.emplace();
            work->model.BeginHybridMoeStep(*work->moeStep, work->tp, work->single, work->seqlen, work->dsparkVerify,
                work->pipeline ? work->pipeline->firstLayer : -1,
                work->pipeline ? work->pipeline->endLayer : -1);
        }
    }
    void DeepSeekV41Model::ForwardState::GpuExperts(int layer) {
        if (work->finishedLayer == layer) return;
        auto ctx=work->model.MakeForwardMoeContext(*work, layer);
#ifdef USE_CUDA
        auto &f = *work;
        auto &model = f.model;
        const int next = layer + 1;
        // The next input can be consumed early only while its row layout and
        // residual stay intact across the layer boundary.
        const bool lastStripe = f.boundedPrefill && next == model.decoderSwaTailLayer &&
            !f.boundedTailPrepared && !f.inputSegments[0].prefillCacheOnly &&
            (!f.inputSegments[0].spec || !f.inputSegments[0].spec->deferWindow) && model.window_size > 0 && f.seqlen / 2 >= model.window_size;
        const bool handoff = f.tp && f.single && f.hasSharedExpertOut && !f.graphActive && !f.dsparkVerify &&
                             !f.pipeline && !f.prefill && !f.dumpDebug && !f.hasImageTokens && f.seqlen > 1 &&
                             model.v41AttentionDP == 1 && next < Layers() &&
                             (!f.boundedPrefill || next != model.decoderSwaTailLayer || lastStripe) &&
                             std::find(model.engram_layer_ids.begin(), model.engram_layer_ids.end(), next) ==
                                 model.engram_layer_ids.end() &&
                             V41DeviceSpecUsesType(model.SelectMoeDeviceForLayer(layer), "multicuda") &&
                             model.SelectMoeDeviceForLayer(layer) ==
                                 SelectDeviceFromMap(model.deviceMap, layer + 1, model.block_cnt);
        std::optional<V41PrefillQkvConsumer> projections;
        if (handoff && !lastStripe && CudaV41CanHandoffPrefill(f.seqlen)) {
            const auto nextPrefix = "layers." + std::to_string(next) + ".attn.";
            const bool projectNext = model.quantizedLinearNames.count(nextPrefix + "wq_a.weight") &&
                                     model.quantizedLinearNames.count(nextPrefix + "wkv.weight") &&
                                     !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
            if (projectNext)
                projections.emplace(V41PrefillQkvConsumer{model.weight[nextPrefix + "wq_a.weight"],
                                                          model.weight[nextPrefix + "wkv.weight"]});
        }
        std::optional<V41PrefillAttentionPrefix> prefix;
        if (projections && f.boundedPrefill && !f.boundedTailPrepared && f.tpAttention &&
            next < model.decoderSwaTailLayer && !model.attentionLayout[next].writesKV && !model.attentionLayout[next].computesIndex &&
            !V41ReferenceMathEnabled()) {
            auto &seg = f.inputSegments.front();
            const int ratio = model.attentionLayout[next].ratio;
            const std::string p = "layers." + std::to_string(next) + ".attn.";
            auto &cache = seg.state->layers[next];
            if (ratio > 0 && model.attentionLayout[next].kvSource >= 0 && f.segHasTopK[0] && model.window_size > 0 &&
                f.seqlen % 2 == 0 && (int64_t(seg.startPos) + f.seqlen / 2) % model.window_size == 0) {
                auto &compressed = seg.state->layers[model.attentionLayout[next].kvSource].compressedKV;
                prefix.emplace(V41PrefillAttentionPrefix{
                    model.weight[p + "wq_b.weight"], model.weight[p + "q_norm.weight"],
                    model.weight[p + "kv_norm.weight"], model.weight[p + "attn_sink"], model.weight[p + "wo_a.weight"],
                    model.weight[p + "wo_b.weight"], f.projectedPrefix, seg.startPos ? &cache.windowKV : nullptr,
                    &compressed, &f.ws->segTopK[0], f.compressRope, model.window_size, seg.startPos,
                    model.num_attention_heads / model.o_groups, model.o_lora_rank, f.softmaxScale,
                    bool(model.quantizedLinearNames.count(p + "wq_b.weight")),
                    bool(model.quantizedLinearNames.count(p + "wo_b.weight"))});
                projections->prefix = &*prefix;
            }
        }
        if (handoff &&
            TryCudaV41PrefillExpertHandoff(*f.ws, f.moeWeights, f.tpDevices, *f.curHidden, *f.nextHidden,
                                           model.weight["layers." + std::to_string(next) + ".attn_norm.weight"],
                                           model.rms_norm_eps, model.swiglu_limit, f.earlyExpertRows,
                                           projections ? &*projections : nullptr, [&] {
                                               ctx.runSharedSegment();
                                               // A backend rejection after shared output preparation may reuse it.
                                               ctx.runSharedSegment = [] {};
                                           }, lastStripe ? model.window_size : 0)) {
            f.readyPrefillInputLayer = lastStripe ? -1 : next;
            if (projections && projections->ready) f.readyQkvLayer = next;
            if (prefix && prefix->ready) f.projectedPrefixLayer = next;
            std::swap(f.curHidden, f.nextHidden);
            f.preMixPtr = &f.ws->ffnPre;
            f.finishedLayer = layer;
            return;
        }
        bool ready = work->graphActive && work->tp && work->cudaRouteCapturable &&
            work->ws->ffnInput.dataType == DataType::BFLOAT16 &&
            work->model.quantizedLinearNames.count("layers." + std::to_string(layer) + ".ffn.experts.0.w1.weight");
        if (ready) {
            for (int device : work->tpDevices) {
                const Data *key = nullptr;
                for (size_t slot = 2; slot < ctx.moeWeights.size(); slot += 2) {
                    if (!ctx.moeWeights[slot]) continue;
                    auto it = ctx.moeWeights[slot]->multiDeviceDatas.find(device);
                    if (it != ctx.moeWeights[slot]->multiDeviceDatas.end() && it->second) {
                        key = it->second;
                        break;
                    }
                }
                const auto quantized = work->ws->ffnInputQuantized.multiDeviceDatas.find(device);
                const Data *input = work->ws->ffnInputQuantizedReady &&
                    quantized != work->ws->ffnInputQuantized.multiDeviceDatas.end() ? quantized->second : nullptr;
                ready &= FastllmCudaV41MoeGraphReady(
                    key, work->seqlen, work->model.num_experts_per_tok, input);
            }
        }
        if (work->graphReplay) {
            const int index = kV41GraphSegmentsPerLayer * layer + 3;
            const bool captured = index < (int)work->graphState->segments.size() &&
                                  work->graphState->segments[index].containsGpuMoe;
            if (captured && !ready) work->model.GiveUpForwardGraph(*work, "MoE buffers");
            if (!captured) ready = false;
        }
        if (ready) {
            std::string mainDevice = SelectDeviceFromMap(work->model.deviceMap, layer + 1,
                                                       work->model.block_cnt);
            if (mainDevice.empty()) mainDevice = V41Executor().GetFirstDeviceType();
            // Resident backends share the same persistent branch workspace.
            // The graph pass preserves serial edges for temporary/collective
            // resource conflicts instead of excluding checkpoint formats.
            ctx.parallelShared = CudaV41GraphBackend(work->tpDevices).ParallelSharedExperts(
                work->single, work->dsparkVerify, work->seqlen, work->model.v41AttentionDP) &&
                ctx.hasSharedExpertOut && !work->dumpDebug &&
                !V41ReferenceMathEnabled() &&
                V41DeviceSpecUsesType(mainDevice, "multicuda") &&
                mainDevice == work->model.SelectMoeDeviceForLayer(layer);
            work->captureGpuMoeTogether = true;
            ctx.capturesWholeGpuMoe = true;
            work->combineFfnPostDispatch = false;
            work->model.RunForwardGraphSegment(*work, [&] {
                    struct RestoreWorkerCapture {
                        bool previous;
                        ~RestoreWorkerCapture() { MultiCudaSetWorkerOrderedCapture(previous); }
                    } restore{MultiCudaSetWorkerOrderedCapture(work->graphCapture && ctx.parallelShared)};
                    work->combineFfnPostDispatch = work->model.RunGpuMoe(ctx);
                    work->model.EndForwardLayer(*work, layer);
                }, kV41GraphSegmentsPerLayer * layer + 3, true,
                [](DeepSeekV41GraphSegmentMeta &meta) { meta.containsGpuMoe = true; },
                [&](const DeepSeekV41GraphSegmentMeta &) {
                    work->ws->ffnOut.Reshape(work->ffnDims);
                    std::swap(work->curHidden, work->nextHidden);
                    work->preMixPtr = &work->ws->ffnPre;
                });
            work->finishedLayer = layer;
            work->captureGpuMoeTogether = false;
            return;
        }
#endif
        work->combineFfnPostDispatch=work->model.RunGpuMoe(ctx);
    }
    void DeepSeekV41Model::ForwardState::HybridExperts(int layer) {
        if (work->finishedLayer == layer) return;
        auto ctx=work->model.MakeForwardMoeContext(*work, layer);
        work->residentMoeGraph = false;
#ifdef USE_CUDA
        // Keep the hybrid backend's FP32 sum/shared rounding unchanged. Only
        // remove host route staging once the resident CUDA backend is ready.
        const auto moeDevice = work->model.SelectMoeDeviceForLayer(layer);
        const auto mainDevice = SelectDeviceFromMap(work->model.deviceMap, layer + 1,
                                                   work->model.block_cnt);
        const bool residentPlacement = work->tp
            ? V41DeviceSpecUsesType(moeDevice, "multicuda") && moeDevice == mainDevice
            : V41DeviceSpecUsesType(moeDevice, "cuda") && V41DeviceSpecUsesType(mainDevice, "cuda");
        // Backend readiness includes the actual format, shape and warmup state.
        ctx.residentGraph = work->graphActive && work->cudaRouteCapturable && residentPlacement &&
            work->ws->ffnInput.dataType == DataType::BFLOAT16 && ctx.moeWeights.size() > 2;
        if (ctx.residentGraph && work->tp) {
            // Expert-parallel ranks own disjoint expert tables. Validate each
            // rank's persistent backend before capturing the shared/routed sum.
            for (int device : work->tpDevices) {
                const Data *key = nullptr;
                for (size_t slot = 2; slot < ctx.moeWeights.size(); slot += 2) {
                    if (!ctx.moeWeights[slot]) continue;
                    auto it = ctx.moeWeights[slot]->multiDeviceDatas.find(device);
                    if (it != ctx.moeWeights[slot]->multiDeviceDatas.end() && it->second) {
                        key = it->second;
                        break;
                    }
                }
                ctx.residentGraph &= FastllmCudaV41MoeGraphReady(
                    key, work->seqlen, work->model.num_experts_per_tok);
            }
        } else if (ctx.residentGraph) {
            ctx.residentGraph = FastllmCudaV41MoeGraphReady(
                ctx.moeWeights[2], work->seqlen, work->model.num_experts_per_tok);
        }
        const int residentIndex = kV41GraphSegmentsPerLayer * layer + 3;
        if (work->graphReplay) {
            const bool captured = work->graphState->segments[residentIndex].containsGpuMoe;
            if (captured && !ctx.residentGraph) work->model.GiveUpForwardGraph(*work, "resident MoE buffers");
            if (!captured) ctx.residentGraph = false;
        }
        if (ctx.residentGraph) {
            work->residentMoeGraph = true;
            work->captureGpuMoeTogether = true;
            work->model.RunForwardGraphSegment(*work, [&] {
                work->combineFfnPostDispatch = work->model.RunHybridMoe(ctx, nullptr);
                work->model.EndForwardLayer(*work, layer);
            }, residentIndex, true,
            [](DeepSeekV41GraphSegmentMeta &meta) { meta.containsGpuMoe = true; },
            [&](const DeepSeekV41GraphSegmentMeta &) {
                (work->tp ? work->ws->residentFfnOut : work->ws->ffnOut).Reshape(work->ffnDims);
                std::swap(work->curHidden, work->nextHidden);
                work->preMixPtr = &work->ws->ffnPre;
            });
            work->finishedLayer = layer;
            work->captureGpuMoeTogether = false;
            return;
        }
        // Only replay an established, independent shared-expert graph. Eager,
        // capture, TP and diagnostic paths retain their existing ordering.
        const int sharedIndex = kV41GraphSegmentsPerLayer * layer + 3;
        if (work->graphReplay && !work->tp && work->single &&
            work->seqlen == 1 && !work->dsparkVerify && !work->dumpDebug &&
            ctx.hasSharedExpertOut && work->moeStep && *work->moeStep &&
            ctx.moeWeights.size() > 2 && ctx.moeWeights[2] &&
            ctx.moeWeights[2]->dataType == NVFP4_BLOCK_32_E8M0 &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_SHARED_OVERLAP") &&
            !V41ReferenceMathEnabled() &&
            sharedIndex < (int)work->graphState->segments.size()) {
            const auto &segment = work->graphState->segments[sharedIndex];
            if (!segment.passthrough && segment.execs.size() == 1 && segment.execs[0]) {
                ctx.runSharedSegment = [&, sharedIndex] {
                    auto &state = *work->graphState;
                    if (!state.sharedStream) {
                        state.sharedStream = FastllmCudaStreamCreate();
                        state.sharedReady = FastllmCudaEventCreate();
                        state.sharedDone = FastllmCudaEventCreate();
                    }
                    // The input producer precedes ready. Routed experts use
                    // separate scratch; join sharedDone before either output
                    // is consumed or the shared scratch can be reused.
                    FastllmCudaEventRecordCurrentThread(state.sharedReady);
                    FastllmCudaStreamWaitEvent(state.sharedStream, state.sharedReady);
                    if (FastllmCudaGraphLaunchOnStream(state.segments[sharedIndex].execs[0], state.sharedStream)) {
                        FastllmCudaEventRecord(state.sharedDone, state.sharedStream);
                        state.sharedPending = true;
                        return;
                    }
                    work->model.GiveUpForwardGraph(*work, "shared expert stream");
                    work->model.RunForwardSharedExpert(*work, layer);
                };
                ctx.joinSharedSegment = [&] { work->graphState->JoinShared(); };
            }
        }
#endif
        work->combineFfnPostDispatch=work->model.RunHybridMoe(ctx, work->moeStep ? &*work->moeStep : nullptr);
    }
    std::vector<int> DeepSeekV41Model::ForwardState::Finish() { return work->model.FinishForward(*work); }
#include "deepseekv41-disk-prefill.inc"

    void DeepSeekV41Model::PrepareForward(ForwardWorkspace &f) {
        PrepareAttentionParallel();
        auto &inputSegments = f.inputSegments;
        auto &inputIds = f.inputIds;
        auto &inputEmbeds = f.inputEmbeds;
        auto &imageMask = f.imageMask;
        auto &generationConfigsIn = f.generationConfigsIn;
        auto &numSegments = f.numSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &total = f.total;
        auto &tailSegments = f.tailSegments;
        auto &single = f.single;
        auto &dsparkVerify = f.dsparkVerify;
        auto &seqlen = f.seqlen;
        auto &hasImageTokens = f.hasImageTokens;
        auto &fp8KV = f.fp8KV;
        auto &fp4KV = f.fp4KV;
        auto &quantKV = f.quantKV;
        auto &cmpQuantMode = f.cmpQuantMode;
        auto &cmpQuantBlock = f.cmpQuantBlock;
        auto &idxQuantMode = f.idxQuantMode;
        auto &idxQuantBlock = f.idxQuantBlock;
        auto &tpDevices = f.tpDevices;
        auto &tp = f.tp;
        auto &tpAttention = f.tpAttention;
        auto &ws = f.ws;
        auto &graphActive = f.graphActive;
        auto &dim = f.dim;
        auto &headDim = f.headDim;
        auto &softmaxScale = f.softmaxScale;
        auto &indexTopK = f.indexTopK;
        auto &windowRope = f.windowRope;
        auto &compressRope = f.compressRope;
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphLock = f.graphLock;
        auto &graphReplay = f.graphReplay;
        auto &graphCapture = f.graphCapture;
        auto &graphPoolOpen = f.graphPoolOpen;
        auto &tpDecodeDispatch = f.tpDecodeDispatch;
#endif
        numSegments = (int)inputSegments.size();
        AssertInFastLLM(numSegments >= 1 && (int)generationConfigsIn.size() == numSegments,
                        "DeepSeekV41Model::ForwardSegments: bad segments.");
        boundedPrefill = decoderSwaTailLayer >= 0 && decoderSwaTailLayer < block_cnt &&
                              (inputEmbeds == nullptr || (v41AttentionRankRuntime && boundedPrefill)) &&
                              imageMask == nullptr;
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // Resize only at a serialized request boundary, before KV growth.
        // Large, batched, multimodal or staged prefills get the whole arena.
        if (executionMode == ExecutionMode::Hybrid && moeExpertCacheAttempted &&
            !weights.empty() && weights[0].size() > 2 && weights[0][2] &&
            weights[0][2]->dataType == DATA_GGUF_FORMAT &&
            (numSegments != 1 || inputSegments[0].startPos == 0 || (inputSegments[0].seqlen > 1 &&
             !(inputSegments[0].spec && inputSegments[0].spec->wantAllTokens)))) {
            const int rows = inputSegments[0].seqlen;
            // The eager LRU only sees fixed slots. Retire elastic owners before it can refill.
            const bool small = numSegments == 1 && maxBatch == 1 && v41AttentionDP == 1 &&
                !inputEmbeds && !imageMask && !f.pipeline && !f.prefill &&
                rows >= kNumasMoeGpuPrefillMinRows && rows <= 4096 && NumasMoeGpuPrefillEnabled() &&
                !GetMoeCpuCacheBytes() && hybridMoeDevices.size() <= 1 && deviceMap.size() <= 1;
            const size_t bytes = small ? PrefillLoanBytes(rows) * 3 + (1536ull << 20) : SIZE_MAX;
            FastllmCudaPrepareMoeReservation(weights, bytes);
        }
#endif
        bool hasLongSegment = false;
        total = 0;
        for (const auto &seg : inputSegments) {
            AssertInFastLLM(seg.state && seg.seqlen > 0 && seg.offset == total && seg.state->totalLen == seg.startPos,
                            "DeepSeekV41Model::ForwardSegments: inconsistent segment.");
            total += seg.seqlen;
#ifdef USE_CUDA
            if (kvMemConfig.enabled && v41RequestStorage && seg.state->storageLease)
                std::static_pointer_cast<V41RequestStorage>(v41RequestStorage)->ReserveTokens(
                    seg.state->storageLease, size_t(seg.startPos) + seg.seqlen);
#endif
            hasLongSegment |= seg.seqlen > window_size;
            if (seg.spec != nullptr && (seg.spec->wantAllTokens || seg.spec->deferWindow)) {
                boundedPrefill = false; // verify 必须计算每个候选位置
            }
        }
        // A DP rank can own only short requests within a bounded mixed batch.
        // Preserve the parent's decision even when this rank needs no trimming.
        boundedPrefill &= hasLongSegment || v41AttentionRankRuntime != nullptr;
        for (const auto &seg : inputSegments) {
            AssertInFastLLM(seg.prefillCacheOnly == inputSegments[0].prefillCacheOnly &&
                            (!seg.prefillCacheOnly || (boundedPrefill && !seg.spec)),
                            "DeepSeekV41: cache-only chunks require uniform bounded prefill.");
        }
        // 只裁剪本次前向的视图，调用方仍按完整片段提交请求 / DSpark 的逻辑位置。

        if (boundedPrefill) {
            tailSegments = inputSegments;
        }

        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
        single = numSegments == 1;
        dsparkVerify = std::all_of(segments.begin(), segments.end(),
            [](const DeepSeekV41Segment &s) { return s.spec && s.spec->wantAllTokens; });
        seqlen = total;   // 当前层实际计算的 token 数；请求长度仍由 inputSegments 保留
        // 图像 token（掩码按拼接后的全局下标）：Engram 置 -1，专家选择改用 gate.bias_vl
        AssertInFastLLM(imageMask == nullptr || (int)imageMask->size() == seqlen,
                        "DeepSeekV41Model::ForwardSegments: imageMask length mismatch.");
        hasImageTokens = false;
        if (imageMask != nullptr) {
            for (int v : *imageMask) {
                if (v != 0) {
                    hasImageTokens = true;
                    break;
                }
            }
        }
        // --kv_cache_dtype 控制长期 KV 的存储精度（默认 BF16）：
        //   fp8_e4m3：滑窗 / 压缩 KV 为 FP8 + UE8M0，indexer key 为 FP8 + UE8M0
        //   fp4_e2m1：滑窗 KV 仍为 FP8（它本来就在 FP8 网格上），压缩 KV 为 FP4 + E4M3（每 16 个一组），
        //             indexer key 为 FP4 + UE8M0（每 32 个一组），与伪量化的网格 / 分组完全一致
        fp8KV = this->kvCacheDataType == DataType::FP8_E4M3;
        fp4KV = this->kvCacheDataType == DataType::FP4_E2M1;
        quantKV = fp8KV || fp4KV;
        // (quantMode, quantBlock)：压缩 KV 与 indexer key
        cmpQuantMode = fp4KV ? 3 : 1; cmpQuantBlock = fp4KV ? 16 : 32;
        idxQuantMode = fp4KV ? 2 : 1; idxQuantBlock = 32;

        // ---- 张量并行 ----
        // deviceMap 为 multicuda 且不止一张卡时启用：q / attn_sink / 注意力输出 / wo_a
        // 按 query head 切分，wo_b 按列切并 all-reduce，共享专家保持复制。
        // FastllmGetMulticudaDeviceAndRatio 读的是 ApplyDeviceMap 设置的全局设备表，
        // 首次前向前必须先应用一次主 device map，否则拿到的是空列表。
        ApplyDeviceMap(this->deviceMap, f.pipeline ? f.pipeline->firstLayer + 1 : f.prefill ? f.prefill->firstLayer + 1 : 1, block_cnt);
#ifdef USE_CUDA
        if (f.pipeline) FastllmCudaSetDevice(f.pipeline->device);
#endif
        tpDevices = V41TpDevices(this->deviceMap);
        tp = !tpDevices.empty();
#ifdef USE_CUDA
        f.preferPackedIndex = !quantKV && tp && v41DsparkEnabled && index_head_dim == 128 && index_n_heads == 32 &&
            executionMode == ExecutionMode::Gpu &&
            !f.pipeline && !v41AttentionParallel && !GetKVCacheInCPU() &&
            V41QuantizedMathEnabled() &&
            CudaV41GraphBackend(tpDevices).packRoundedIndexKeys;
        if (tp && !f.prefill && !f.pipeline && !v41AttentionParallel && !v41AttentionRankRuntime &&
            executionMode == ExecutionMode::Gpu && !GetKVCacheInCPU() && !v41CudaGraphWarmingUp &&
            !dsparkVerify && seqlen > 1)
            ReserveTpPrefillCache(f);
#endif
        // 与 InitParams 使用相同的 head/o_group 对齐条件；kernel 内部处理尾部 head。
        const int tpRanks = (int)tpDevices.size();
#ifdef USE_CUDA
        // A restored CPU ring must reach the same TP decode kernels as a live
        // ring. Do this only after admission, using this forward's actual ranks.
        if (tp && tpRanks > 1 && executionMode == ExecutionMode::Gpu && v41AttentionDP == 1 &&
            !f.prefill && !f.pipeline && !v41AttentionRankRuntime) {
            for (const auto &seg : segments) {
                auto &st = *seg.state;
                if (seg.startPos <= 0 || seg.startPos != st.restoredLen) continue;
                for (auto &layer : st.layers) {
                    for (Data *t : {&layer.windowKV, &layer.compressedKV, &layer.indexK,
                                    &layer.rawTailKV, &layer.rawTailScore}) {
                        if (t->dataDevice != CPU || t->multiDeviceData || t->dims.empty() || !t->Count(0)) continue;
                        PrepareMultiCudaReplicatedData(*t, tpDevices, true);
                        V41SyncRootFromReplica(*t, tpDevices);
                    }
                }
            }
        }
#endif
        const bool tpHeadsAligned = V41CanShardAttention(num_attention_heads, o_groups, tpRanks);
        // InitParams 已经在 head 数切不开时把 device map 改回单卡（那时 tp 为假），
        // 这里的 tpHeadsAligned 只是同一条约束的兜底。
        // 排查时可关闭注意力 head 切分，改为每卡复制计算。
        tpAttention = tp && tpHeadsAligned &&
                                 !V41EnvFlag("FASTLLM_DSV41_DISABLE_TP_ATTENTION");
        if (std::getenv("FASTLLM_TRACE_OPS") != nullptr) {
            static bool printed = false;
            if (!printed) {
                printed = true;
                fprintf(stderr, "[v41tp] tp=%d devices=%d deviceMap:", (int)tp, (int)tpDevices.size());
                for (auto &it : this->deviceMap) {
                    fprintf(stderr, " '%s'=%d", it.first.c_str(), it.second);
                }
                fprintf(stderr, "\n");
                fflush(stderr);
            }
        }

        // ---- Decode batch / DSpark verification CUDA graphs ----
        // 按本次 token 数缓存图，不按上下文长度捕获；特征采集与 KV 回滚留在图外。

        graphActive = false;      // 本次前向使用常驻工作区（预热 / 捕获 / 回放）
#ifdef USE_CUDA

        graphReplay = false;      // 本次前向回放已捕获的图
        graphCapture = false;     // 本次前向做捕获
        // 张量 dump 与逐算子同步都会在捕获中插入 host 侧拷贝 / 同步，直接关掉图。
        const bool decodeBatch = std::all_of(segments.begin(), segments.end(),
            [](const DeepSeekV41Segment &seg) { return seg.seqlen == 1 && seg.startPos > 0; });
        const bool verifyGraph = dsparkVerify && std::all_of(segments.begin(), segments.end(),
            [](const DeepSeekV41Segment &s) { return s.spec->deferWindow && s.startPos > 0; });
        if (v41MoeCudaGraphCompatible && (decodeBatch || verifyGraph) &&
            (inputEmbeds == nullptr || (v41AttentionRankRuntime && f.attentionGraphParent)) && !hasImageTokens &&
            std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr &&
            !GetFastllmEnv().cudaSync && !GetFastllmEnv().printProfile &&
            (this->deviceMap.empty() || V41DeviceMapUsesCuda(this->deviceMap)) &&
            // PP enters only with a validated, device-local stage workspace.
            (f.pipeline || V41DeviceMapUsesMultiCuda(this->deviceMap) ||
             V41DeviceMapCudaDeviceCount(this->deviceMap) <= 1) &&
            !V41ReferenceMathEnabled() && GetFastllmEnv().cudaGraph) {
            graphLock = f.pipeline ? std::unique_lock<std::mutex>(v41CudaGraphMutex) :
                std::unique_lock<std::mutex>(v41CudaGraphMutex, std::try_to_lock);
            if (graphLock.owns_lock()) {
                // Verification and independent requests have different host metadata.
                const int64_t graphKey = f.pipeline ? FastllmV41PipelineGraphKey(
                    f.pipeline->firstLayer, seqlen, verifyGraph, segments.size() > 1) :
                    verifyGraph ? FastllmV41VerificationGraphKey(seqlen, segments.size() > 1,
                        v41AttentionRankRuntime ? v41AttentionLogicalRows : 0) : v41AttentionRankRuntime ?
                    seqlen * 3 + (v41AttentionLogicalRows == 1 ? 0 : v41AttentionLogicalRows <= 8 ? 1 : 2) : seqlen;
                auto found = v41CudaGraphSlots.find(graphKey);
                const int pipelineFirstLayer = f.pipeline ? f.pipeline->firstLayer : -1;
                if (verifyGraph && found == v41CudaGraphSlots.end()) {
                    // Keep the geometric warm shapes and at most one transient
                    // layout. Tail/drain work must not evict the hot verifier.
                    // The matching auto budget accounts for both sets.
                    const int originalDevice = FastllmCudaGetDevice();
                    for (auto it = v41CudaGraphSlots.begin(); it != v41CudaGraphSlots.end();) {
                        auto state = it->second ? V41GetCudaGraphState(it->second) : nullptr;
                        if (!state || !state->verification || state->retainedVerification ||
                            state->pipelineFirstLayer != pipelineFirstLayer) { ++it; continue; }
                        for (int device : state->devices) FastllmCudaSyncDevice(device);
                        it = v41CudaGraphSlots.erase(it);
                    }
                    FastllmCudaSetDevice(originalDevice);
                }
                if (v41CudaGraphWarmingUp || verifyGraph || found != v41CudaGraphSlots.end()) {
                    graphState = V41GetCudaGraphState(v41CudaGraphSlots[graphKey]);
                    graphState->verification = verifyGraph;
                    graphState->pipelineFirstLayer = pipelineFirstLayer;
                    graphState->retainedVerification |= verifyGraph && RetainDsparkBatch(segments.size()) &&
                        std::all_of(segments.begin(), segments.end(), [&](const DeepSeekV41Segment &s) {
                            return s.seqlen == v41DsparkTokens + 1 || UseAdaptiveDspark();
                        });
                }
            }
            if (!graphState || (graphState->disabled && !f.pipeline)) {
                graphState.reset();
            } else {
                // 设备布局 / dtype 变化时丢弃旧图（图里烤死了每张卡上的权重地址）
                std::string signature = std::to_string(block_cnt) + "|" + std::to_string((int)tp) +
                                        "|" + std::to_string((int)tpAttention) +
                                        "|" + std::to_string((int)this->kvCacheDataType) +
                                        "|" + std::to_string(num_experts) +
                                        "|" + std::to_string((int)GetCudaSharedExpert()) + "|";
                for (int device : tpDevices) {
                    signature += std::to_string(device) + ",";
                }
                if (f.pipeline) signature += "pp:" + std::to_string(f.pipeline->firstLayer) + ":" +
                    std::to_string(f.pipeline->endLayer) + ":" + std::to_string(f.pipeline->device);
                if (graphState->signature != signature) {
                    graphState->DestroyCapturedGraph();
                    graphState->ResetWorkspace();
                    graphState->signature = signature;
                    graphState->blockCnt = block_cnt;
                    graphState->packedQkvWeights.reset();
                    graphState->compressorWeights.reset();
                    for (auto &slot : v41CudaGraphSlots) {
                        if (!slot.second || slot.second.get() == graphState.get()) continue;
                        auto other = V41GetCudaGraphState(slot.second);
                        if (other->signature == signature && other->packedQkvWeights) {
                            graphState->packedQkvWeights = other->packedQkvWeights;
                            graphState->compressorWeights = other->compressorWeights;
                            break;
                        }
                    }
                    if (!graphState->packedQkvWeights)
                        graphState->packedQkvWeights = std::make_shared<std::map<int, Data>>();
                    if (!graphState->compressorWeights)
                        graphState->compressorWeights = std::make_shared<std::map<int, V41CompressorWeights>>();
                }
                std::vector<int> graphDevices = tpDevices;
                if (graphDevices.empty()) {
                    int device = FastllmCudaGetDevice();
                    if (device >= 0) {
                        graphDevices.push_back(device);
                    }
                }
                if (graphDevices.empty()) {
                    graphState.reset();
                } else {
                    graphState->PrepareDevices(graphDevices, tp);
                    ws = graphState->workspace.get();
                    graphActive = true;
                    if (!graphState->disabled && graphState->captured &&
                        (int)graphState->segments.size() == kV41GraphSegmentsPerLayer * block_cnt) {
                        graphReplay = true;
                    } else if (!graphState->disabled && (v41CudaGraphWarmingUp || verifyGraph) &&
                               graphState->warmupRounds >= kV41GraphWarmups) {
                        graphCapture = true;
                    }
                    if (v41AttentionRankRuntime) {
                        graphCapture &= f.attentionParentCapturing;
                        if (graphCapture && graphDevices.size() == 1)
                            f.attentionCapture = CudaV41GraphBackend(graphDevices).PlanAttention(
                                dsparkVerify, seqlen, index_n_heads, tp, false, true, true);
                    }
                }
            }
        }
        bool tpVerifyWorkspaceActive = false;
        if (!graphActive && tp && dsparkVerify && seqlen > 1 && seqlen <= 8 &&
            segments[0].spec->deferWindow && segments[0].startPos > 0 &&
            inputEmbeds == nullptr && !hasImageTokens &&
            std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr &&
            !GetFastllmEnv().cudaSync && !GetFastllmEnv().printProfile &&
            !V41ReferenceMathEnabled() &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_TP_VERIFY_ASYNC")) {
            if (!graphLock.owns_lock()) {
                graphLock = std::unique_lock<std::mutex>(v41CudaGraphMutex, std::try_to_lock);
            }
            if (graphLock.owns_lock()) {
                if (!v41TpVerifyWorkspace || v41TpVerifyDevices != tpDevices) {
                    v41TpVerifyWorkspace = std::make_shared<DeepSeekV41DecodeWorkspace>();
                    v41TpVerifyDevices = tpDevices;
                }
                ws = v41TpVerifyWorkspace.get();
                tpVerifyWorkspaceActive = true;
            }
        }
        // The GPU execution path keeps producer/consumer ordering through
        // bidirectional stream events, including eager prefill. Every dispatch
        // publishes its completion event to the caller before temporary tensors
        // can be reused; the scope drains all ranks before workspace destruction.
        // Hybrid prefill can opt into a narrower, layer-local scope below.
        tpDecodeDispatch.reset(new ScopedTpDispatch(
            tp && (executionMode == ExecutionMode::Gpu || (single && seqlen == 1) ||
                   graphActive || tpVerifyWorkspaceActive), tpDevices));
        graphPoolOpen = false;
        if (graphActive && !graphCapture && !graphReplay && graphState->devices.size() == 1 &&
            graphState->warmupRounds > 0) {
            // Persistent weights are ready after the first warmup. Reserve the
            // complete transient allocation sequence before graph capture.
            graphState->captureAllocations.clear();
            f.allocationRecorder.reset(new FastllmCudaAllocationRecorder(&graphState->captureAllocations));
        }
        if (graphCapture) {
            const int oriDevice = FastllmCudaGetDevice();
            for (int device : graphState->devices) {
                FastllmCudaSyncDevice(device);
            }
            bool prepared = graphState->devices.size() != 1 ||
                FastllmCudaReserveGraphWorkspace(graphState->captureAllocations);
            for (int device : graphState->devices) {
                FastllmCudaSetDevice(device);
                if (!FastllmCudaGraphPrepareCaptureDevice()) {
                    prepared = false;
                    break;
                }
            }
            FastllmCudaSetDevice(oriDevice);
            if (prepared) {
                FastllmCudaClearThreadError();
                if (v41AttentionRankRuntime) {
                    prepared = f.attentionGraphParent && FastllmCudaGraphMemoryPoolActive();
                    if (prepared) graphState->parallelPins = f.attentionGraphParent->parallelPins;
                } else {
                    FastllmCudaClearGraphError();
                    prepared = FastllmCudaGraphMemoryPoolBegin();
                    if (prepared && v41AttentionDP > 1)
                        graphState->parallelPins = std::make_shared<V41SharedGraphPins>();
                }
            }
            if (!prepared) {
                GiveUpForwardGraph(f, "prepare capture");
            } else {
                graphPoolOpen = !v41AttentionRankRuntime;
                graphState->segments.clear();
                if (f.pipeline) graphState->segments.resize(f.pipeline->firstLayer * kV41GraphSegmentsPerLayer);
                graphState->captureFailed = false;
            }
        }
#endif

        if (std::none_of(f.inputSegments.begin(), f.inputSegments.end(), [](const auto &s) {
                return s.spec && s.spec->resolveDraftIds;
            })) PrepareTokenHistory(f);

        dim = embed_dim;
        headDim = head_dim_full;
        softmaxScale = 1.0f / std::sqrt((float)headDim);
        indexTopK = index_topk;
        windowRope = {qk_rope_head_dim, rope_base, 0, rope_factor,
                                    rope_scaling_beta_fast, rope_scaling_beta_slow};
        compressRope = {qk_rope_head_dim, compress_rope_theta,
                                      (int)rope_scaling_original_max_position_embeddings, rope_factor,
                                      rope_scaling_beta_fast, rope_scaling_beta_slow};

        PrepareForwardWeights();
    }
    void DeepSeekV41Model::PrepareTokenHistory(ForwardWorkspace &f) {
        // ---- Engram 历史 ----
        f.tokenIds = V41ReadTokenIds(f.inputIds);
        const auto &tokenIds = f.tokenIds;
        AssertInFastLLM((int)tokenIds.size() == f.total, "DeepSeekV41Model::ForwardSegments: inputIds length mismatch.");
        if (!engram_layer_ids.empty() && (!f.pipeline || f.pipeline->firstLayer == 0)) {
            for (auto &seg : f.inputSegments) {
                AssertInFastLLM((int)seg.state->engramHistory.size() == seg.startPos,
                                "DeepSeekV41: engram history is out of sync with the cache.");
                for (int i = 0; i < seg.seqlen; i++) {
                    int tok = tokenIds[seg.offset + i];
                    int compressed = -1;
                    bool isImage = tok == image_token_id ||
                                   (f.imageMask != nullptr && (int)f.imageMask->size() > seg.offset + i &&
                                    (*f.imageMask)[seg.offset + i] != 0);
                    if (!isImage && engramMeta.loaded && tok >= 0 && tok < (int)engramMeta.tokenMap.size()) {
                        compressed = engramMeta.tokenMap[tok];
                    }
                    seg.state->engramHistory.push_back(compressed);
                }
            }
        }

    }

    void DeepSeekV41Model::PrepareForwardWeights() {
        // MoE 权重表（首次构建）
        if (weights.empty()) {
            // GGUF may first split projections lazily instead of at load time.
            const bool tp3 = V41MultiCudaRankCount(deviceMap) == 3;
            int residentLayers = 0;
            weights.resize(block_cnt);
            biass.resize(block_cnt);
            auto getWeightPtr = [&](const std::string &name) -> Data* {
                auto it = weight.weight.find(name);
                return it == weight.weight.end() ? nullptr : &it->second;
            };
            for (int layer = 0; layer < block_cnt; layer++) {
                std::string pre = "layers." + std::to_string(layer) + ".ffn";
                if (tp3) {
                    const auto attn = "layers." + std::to_string(layer) + ".attn.";
                    weight[attn + "wq_b.weight"].tpSplitUnit = GetTensorParallelAttentionSplitUnit();
                    weight[attn + "wo_a.weight"].tpSplitUnit = GetTensorParallelOutputGroupSplitUnit();
                    weight[attn + "wo_b.weight"].tpSplitUnit = GetTensorParallelOutputGroupSplitUnit();
                }
                weights[layer].push_back(getWeightPtr(pre + ".shared_experts.gateup.weight"));
                weights[layer].push_back(getWeightPtr(pre + ".shared_experts.w2.weight"));
                biass[layer].push_back(nullptr);
                biass[layer].push_back(nullptr);
                for (int expert = 0; expert < num_experts; expert++) {
                    weights[layer].push_back(getWeightPtr(pre + ".experts." + std::to_string(expert) + ".gateup.weight"));
                    weights[layer].push_back(getWeightPtr(pre + ".experts." + std::to_string(expert) + ".w2.weight"));
                    biass[layer].push_back(nullptr);
                    biass[layer].push_back(nullptr);
                }
                if (tp3 && V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "multicuda")) {
                    // EP assigns both matrices of an expert to the same owner.
                    // Check pre-placed weights before Marlin transfers ownership.
                    for (int slot = 2; slot < (int)weights[layer].size(); ++slot) {
                        auto *matrix = weights[layer][slot];
                        const int owner = (slot / 2 - 1) % 3;
                        AssertInFastLLM(matrix && matrix->multiDeviceDatas.size() == 1 &&
                            matrix->multiDeviceDatas.count(owner) && matrix->multiDeviceDatas.at(owner),
                            "V4.1 TP3: incorrect routed expert placement");
                    }
                    ++residentLayers;
                }
            }
            if (tp3)
                fprintf(stderr, "TP3 heads=24,24,16 groups=3,3,2 EP layers=%d experts/rank=%d host layers=%d\n",
                        residentLayers, num_experts / 3, block_cnt - residentLayers);
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
            if (!v41MoeCudaGraphCompatible && executionMode == ExecutionMode::Hybrid) {
                // Disk I/O stays outside capture. Supported canonical GGUF and
                // native FP4 layers use fixed-address mailboxes in the graph.
                v41MoeCudaGraphCompatible = true;
                for (int layer = 0; layer < block_cnt; ++layer)
                    if (V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "disk"))
                        v41MoeCudaGraphCompatible &= DiskMoeV41Graph::Supports(weights[layer]);
            }
#endif
        }

    }
    void DeepSeekV41Model::PrepareForwardInputs(ForwardWorkspace &f) {
        const auto &segments = f.boundedPrefill ? f.tailSegments : f.inputSegments;
        auto &inputIds = f.inputIds;
        auto &inputEmbeds = f.inputEmbeds;
        auto &numSegments = f.numSegments;
        auto &single = f.single;
        auto &seqlen = f.seqlen;
        auto &hasImageTokens = f.hasImageTokens;
        auto &tp = f.tp;
        auto &ws = f.ws;
        auto &graphActive = f.graphActive;
        auto &dim = f.dim;
        auto &curHidden = f.curHidden;
        auto &nextHidden = f.nextHidden;
        auto &dumpDebug = f.dumpDebug;
        auto &startPos0 = f.startPos0;
        auto &dumpSuffix = f.dumpSuffix;
        auto &segTopK = f.ws->segTopK;
        auto &segCandidate = f.ws->segCandidate;
        auto &segHasCandidates = f.segHasCandidates;
        auto &segHasTopK = f.segHasTopK;
        auto &preMixPtr = f.preMixPtr;
        auto &segQ = f.ws->segQ;
        auto &segKV = f.ws->segKV;
        auto &segAttnOut = f.ws->segAttnOut;
        auto &cudaRouteCapturable = f.cudaRouteCapturable;
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphReplay = f.graphReplay;
        auto &graphCapture = f.graphCapture;
        auto &graphPoolOpen = f.graphPoolOpen;
#endif
        // Tokens/history are final here. Start the first actual CPU lookup
        // before embedding/layer 0, rather than waiting until Engram layer 1.
        // A pipeline stage only prefetches layers that it will consume.
        if (!f.diskLayerMajor && seqlen >= V41EngramPrefetchMinTokens && V41EnvFlag("FASTLLM_DSV41_ENGRAM_PREFETCH", true)) {
            const int first = f.pipeline ? f.pipeline->firstLayer : f.prefill ? f.prefill->firstLayer : 0;
            const int end = f.pipeline ? f.pipeline->endLayer : f.prefill ? f.prefill->endLayer : block_cnt;
            for (size_t i = 0; i < engram_layer_ids.size() && i < engramTables.size(); ++i) {
                if (engram_layer_ids[i] < first || engram_layer_ids[i] >= end) continue;
                auto table = std::static_pointer_cast<V41EngramTable>(engramTables[i]);
                if (!V41CanPrefetchEngramRows(*table)) continue;
                auto snapshots = V41SnapshotSegments(segments, engram_max_ngram_size);
                // Only scheduled, single-request text prefill knows the next input.
                // Direct Forward, verification, multimodal and pipeline calls retain
                // the per-forward fallback and do not predict future token IDs.
                bool lookahead = segments.size() == 1 && !f.dsparkVerify &&
                    (!segments[0].spec || (!segments[0].spec->deferWindow && !segments[0].spec->wantAllTokens)) &&
                    !f.pipeline && !f.prefill && !f.hasImageTokens && !f.inputEmbeds && !f.imageMask;
                if (lookahead) {
                    auto &state = *segments[0].state;
                    auto pending = std::move(state.engramPrefetch);
                    const int start = segments[0].startPos;
                    const int lo = start - snapshots[0].startPos;
                    const int hi = start + seqlen;
                    lookahead = lo >= 0 && hi <= int(state.engramPrompt.size()) &&
                        std::equal(snapshots[0].history.begin(), snapshots[0].history.end(),
                                   state.engramPrompt.begin() + lo);
                    if (!lookahead) state.engramPrompt.clear();
                    if (lookahead && pending && pending->startPos == start && pending->total == seqlen &&
                        pending->engramLayerIndex == int(i) && pending->endLayer == end &&
                        pending->snapshots.size() == 1 &&
                        pending->snapshots[0].startPos == snapshots[0].startPos &&
                        pending->snapshots[0].history == snapshots[0].history) {
                        f.engramPrefetch = std::move(pending);
                    }
                }
                if (!f.engramPrefetch) {
                    f.engramPrefetch = std::make_shared<EngramPrefetch>(end, std::move(snapshots));
#ifdef USE_CUDA
                    if (!lookahead && !f.pipeline && !f.prefill && v41AttentionParallel && v41AttentionDP == 8)
                        f.engramPrefetch->pool = v41AttentionParallel->engramPool;
                    f.engramPrefetch->compact = executionMode == ExecutionMode::Hybrid &&
                        (!tp || (f.tpDevices.size() == 2 && !std::getenv("FASTLLM_DSV41_DUMP_DIR"))) && single && !f.pipeline && !f.prefill && !f.hasImageTokens &&
                        !f.graphActive && !f.dumpDebug && !V41ReferenceMathEnabled() &&
                        deviceMap.size() == 1 && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
                        FastllmCudaRuntimeArch() >= 120 &&
                        FastllmCudaRuntimeArch() <= 121 &&
                        quantizedLinearNames.count("layers." + std::to_string(engram_layer_ids[i]) + ".engram.wkv.weight");
#endif
                    f.engramPrefetch->Start(int(i), seqlen, engramMeta, engram_max_ngram_size,
                                           engram_n_heads, table);
                }
                f.engramPrefetch->lookahead = lookahead;
                break;
            }
        }

#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // Only serialized eager prefill may lend its host
        // expert slots. The lease is held by this frame's scratch tensors;
        // weights, KV, DSpark state and graph pointers stay outside it.
        if (executionMode == ExecutionMode::Hybrid && single && maxBatch == 1 && (!tp || f.tpDevices.size() == 2) &&
            !graphActive && !f.pipeline && !f.prefill && !f.dsparkVerify && !hasImageTokens &&
            f.boundedPrefill && ws == &f.localWorkspace && deviceMap.size() == 1 &&
            !v41AttentionParallel && !v41AttentionRankRuntime && !V41ReferenceMathEnabled() &&
            !std::getenv("FASTLLM_DSV41_DUMP_DIR") && !weights.empty() && weights[0].size() >= 4 &&
            weights[0][2] && weights[0][2]->dataType == NVFP4_BLOCK_32_E8M0 &&
            V41DeviceSpecUsesType(SelectMoeDeviceForLayer(0), "numa") &&
            GetCudaSharedExpert() && FastllmCudaMoeCacheRequested() && NumasMoeGpuPrefillEnabled()) {
            if (tp) {
                // Reserve the two HC buffers and the Q/attention shards on
                // their own rank only. Do not redirect the allocator: model
                // weights, KV, graph workspaces and other requests must not
                // retain an address from the temporary lease.
                std::vector<int> devices;
                std::map<int, int> ratios;
                FastllmGetMulticudaDeviceAndRatio(devices, ratios, true);
                auto &wq = weight["layers.0.attn.wq_b.weight"];
                const int width = num_attention_heads * f.headDim;
                const bool large = V41TpPrefillNeedsLoan(seqlen, dim * hc_mult);
                if (devices == f.tpDevices && dsv41::loadOptions().exchangeBudget && !large &&
                    seqlen >= 2048 && weights[0][3] && weights[0][3]->dataType == NVFP4_BLOCK_32_E8M0) {
                    // One upload queue per device. Never take an exclusive
                    // slot: the loan helper also removes host-backed entries
                    // from the policy and both residency maps before use.
                    CudaDeviceScope restore;
                    const size_t stride = weights[0][2]->GetBytes() + weights[0][3]->GetBytes();
                    for (int device : devices) {
                        FastllmCudaSetDevice(device);
                        auto lease = FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(),
                            (FastllmCudaMoePrefillCache::maxUploadDepth + 1) * stride, devices.size());
                        if (lease) f.uploadLeases.push_back(std::move(lease));
                    }
                }
                if (devices == f.tpDevices && wq.dims.size() == 2 && wq.dims[0] == width && large) {
                    auto channels = BuildMultiCudaRowSplitScheme(wq, devices, ratios);
                    auto heads = channels;
                    std::map<int, std::shared_ptr<CudaWorkspace>> leases;
                    CudaDeviceScope restore;
                    for (int device : devices) {
                        const size_t need = V41TpPrefillLoanBytes(
                            seqlen, dim * hc_mult, f.headDim, channels[device]);
                        if (!need || GetMoeCudaCacheDeviceBytes(device) <= need) break;
                        for (auto &range : heads[device]) {
                            range.first /= f.headDim;
                            range.second /= f.headDim;
                        }
                        FastllmCudaSetDevice(device);
                        auto arena = FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), need, devices.size());
                        if (!arena) break;
                        leases.emplace(device, std::move(arena));
                    }
                    if (leases.size() == devices.size()) {
                        auto bind = [&](Data &dst, const std::vector<int> &dims, const DivisionScheme *split) {
                            dst.dataType = BFLOAT16;
                            dst.UpdateUnitSize();
                            dst.dataDevice = CUDA;
                            dst.dataDeviceIds = devices;
                            dst.Resize(dims);
                            if (split) PrepareMultiCudaShardedData(dst, devices, dims, 2, *split);
                            else PrepareMultiCudaReplicatedData(dst, devices, false);
                            for (int device : devices) {
                                FastllmCudaSetDevice(device);
                                auto &t = *dst.multiDeviceDatas.at(device);
                                t.cudaWorkspace = leases.at(device);
                                t.Allocate(false);
                            }
                        };
                        bind(ws->hiddenStates, {1, seqlen, hc_mult, dim}, nullptr);
                        bind(ws->hiddenTemp, {1, seqlen, hc_mult, dim}, nullptr);
                        bind(ws->q, {1, seqlen, width}, &channels);
                        bind(ws->attnOut, {1, seqlen, num_attention_heads, f.headDim}, &heads);
                    }
                }
            } else {
                // Q and attention output can both be live with both HC states.
                // Reserve additional space for inputs, projections and reuse
                // across the attention and FFN phases, not per layer.
                const size_t bytes = PrefillLoanBytes(seqlen);
                // Avoid evicting hot experts for small prompts when the same
                // scratch fits comfortably alongside the cache.
                if (bytes >= (2ull << 30) && bytes < GetMoeCudaCacheDeviceBytes(FastllmCudaGetDevice()) &&
                    FastllmCudaGetFreeSize() < int64_t(2 * bytes)) {
                    auto scratch = FastllmCudaBorrowMoeWorkspace(weights[0].data(), weights[0].size(), bytes);
                    if (scratch) {
                        for (Data *t : {&ws->hiddenStates, &ws->hiddenTemp, &ws->q, &ws->attnOut,
                                       &ws->attnInput, &ws->attnProj, &ws->woAOut, &ws->ffnInput,
                                       &ws->ffnOut, &ws->sharedExpertOut})
                            t->cudaWorkspace = scratch;
                    }
                }
            }
        }
#endif

        // ---- embedding -> hc 份 ----
        // 图模式下这些张量来自常驻工作区，地址必须在两次 decode 之间保持不变。
        Data &hiddenStates = ws->hiddenStates;
        Data &hiddenTemp = ws->hiddenTemp;
        if (f.pipeline && f.pipeline->previous) {
#ifdef USE_CUDA
            auto &source = *f.pipeline->previous;
            FastllmCudaSetDevice(f.pipeline->device);
            FastllmCudaCurrentThreadStreamWaitEvent(source.ready);
            auto receive = [&](Data &dst, const Data &src) {
                dst.dataType = src.dataType; dst.UpdateUnitSize(); dst.Resize(src.dims);
                dst.ToDevice(CUDA, {f.pipeline->device}, false); dst.Allocate();
                AssertInFastLLM(FastllmCudaMemcpyPeerAsyncCurrentThread(f.pipeline->device,
                    dst.cudaData, source.device, src.cudaData, src.GetBytes()), "PP decode handoff failed");
            };
            receive(hiddenStates, source.hidden);
            receive(ws->preMix, source.pre);
#endif
        } else if (f.prefill && f.prefill->firstLayer > 0) {
            Data view;
            view.FakeFrom(*f.prefill->payload, 0);
            view.Resize({1, seqlen, hc_mult, dim});
            hiddenStates.CopyFrom(view);
#ifdef USE_CUDA
        } else if (!inputEmbeds && executionMode == ExecutionMode::Hybrid && !f.graphActive &&
                   !V41ReferenceMathEnabled() && (!tp || (single && !f.pipeline && !f.prefill && !f.hasImageTokens)) &&
                   V41GatherHostEmbeddings(inputIds, weight["embed.weight"], seqlen, hc_mult, dim, hiddenStates, f.tpDevices)) {
            // Includes the repeat across HC lanes.
        } else if (!inputEmbeds && executionMode == ExecutionMode::Hybrid && !tp && !f.pipeline &&
                   !f.prefill && !f.hasImageTokens && !V41ReferenceMathEnabled() &&
                   single && maxBatch == 1 && f.graphLock.owns_lock() &&
                   seqlen >= 1 && seqlen <= 32 && inputIds.dataDevice == DataDevice::CPU &&
                   inputIds.dataType == DataType::FLOAT32 && inputIds.cpuData != nullptr &&
                   inputIds.Count(0) == (uint64_t)seqlen && !hiddenStates.isFake &&
                   !hiddenStates.multiDeviceData && V41Executor().GetFirstDeviceType() == "cuda" &&
                   CanGatherCpuEmbeddingRowBf16() && [&]() -> bool {
            constexpr int kMaxSmallRows = 32;
            const int curDev = FastllmCudaGetDevice();
            if (curDev < 0 || FastllmCudaGraphIsCapturingFast()) return false;
            if (v41SmallEmbedDevice >= 0 && v41SmallEmbedDevice != curDev) return false;
            const int needElems = kMaxSmallRows * dim;
            if (!v41SmallEmbedPinned || v41SmallEmbedPinnedCap < needElems) {
                void *p = FastllmCudaTryHostMalloc(size_t(needElems) * sizeof(uint16_t));
                if (!p) return false;
                if (v41SmallEmbedUploadDone) FastllmCudaEventSynchronize(v41SmallEmbedUploadDone);
                if (v41SmallEmbedPinned) FastllmCudaHostFreeSafe(v41SmallEmbedPinned);
                v41SmallEmbedPinned = static_cast<uint16_t *>(p);
                v41SmallEmbedPinnedCap = needElems;
            }
            if (!v41SmallEmbedUploadDone) {
                v41SmallEmbedUploadDone = FastllmCudaEventCreate();
                if (!v41SmallEmbedUploadDone) return false;
                v41SmallEmbedDevice = curDev;
            } else {
                FastllmCudaEventSynchronize(v41SmallEmbedUploadDone);
            }
            const float *ids = reinterpret_cast<const float *>(inputIds.cpuData);
            const int vocab = weight["embed.weight"].dims[0];
            for (int r = 0; r < seqlen; ++r) {
                const float v = ids[r];
                if (!std::isfinite(v)) return false;
                const int tokenId = int(v + 1e-9);
                if (tokenId < 0 || tokenId >= vocab || float(tokenId) != v) return false;
                if (!GatherCpuEmbeddingRowBf16(tokenId, v41SmallEmbedPinned + size_t(r) * dim))
                    return false;
            }
            if (!v41SmallEmbedStaging.cudaData || v41SmallEmbedStaging.dataDevice != DataDevice::CUDA ||
                v41SmallEmbedStaging.dataType != DataType::BFLOAT16 ||
                v41SmallEmbedStaging.dims != std::vector<int>({kMaxSmallRows, dim}) ||
                v41SmallEmbedStaging.dataDeviceIds != std::vector<int>{curDev}) {
                if (FastllmCudaGraphMemoryPoolActive()) return false;
                v41SmallEmbedStaging.dataType = DataType::BFLOAT16;
                v41SmallEmbedStaging.UpdateUnitSize();
                v41SmallEmbedStaging.Resize({kMaxSmallRows, dim});
                v41SmallEmbedStaging.ToDevice(DataDevice::CUDA, {curDev}, false);
                v41SmallEmbedStaging.Allocate(false);
                if (!v41SmallEmbedStaging.cudaData) return false;
            }
            const std::vector<int> targetDims{1, seqlen, hc_mult, dim};
            if (!hiddenStates.cudaData || hiddenStates.dataDevice != DataDevice::CUDA ||
                hiddenStates.dataType != DataType::BFLOAT16 || hiddenStates.dims != targetDims ||
                hiddenStates.dataDeviceIds != std::vector<int>{curDev}) {
                if (FastllmCudaGraphMemoryPoolActive()) return false;
                hiddenStates.dataType = DataType::BFLOAT16;
                hiddenStates.UpdateUnitSize();
                hiddenStates.Resize(targetDims);
                hiddenStates.ToDevice(DataDevice::CUDA, {curDev}, false);
                hiddenStates.Allocate(false);
                if (!hiddenStates.cudaData) return false;
            }
            const size_t copyBytes = size_t(seqlen) * dim * sizeof(uint16_t);
            if (!FastllmCudaCopyFromPinnedHostToDeviceAsyncCurrentThread(
                    v41SmallEmbedStaging.cudaData, v41SmallEmbedPinned, copyBytes))
                return false;
            const bool expanded = FastllmCudaV41ExpandRowsToHc(
                v41SmallEmbedStaging.cudaData, hiddenStates.cudaData, seqlen, hc_mult, dim);
            // A subsequent step can run on another PTDS. Protect both the
            // pinned source and the staging tensor until its last reader.
            FastllmCudaEventRecordCurrentThread(v41SmallEmbedUploadDone);
            return expanded;
        }()) {
            // Includes async pinned upload and repeat across HC lanes.
#endif
        } else {
            // Per-forward storage preserves async broadcast source lifetime.
            // It is not reused next step: the FP32-to-BF16 conversion changes
            // capacity and must not feed a later FP32 embedding allocation.
            Data &embedOut = f.inputEmbedding;
            if (inputEmbeds != nullptr) {
                AssertInFastLLM(inputEmbeds->Count(0) == (uint64_t)seqlen * dim,
                                "DeepSeekV41Model::ForwardSegments: inputEmbeds shape mismatch.");
                embedOut.CopyFrom(*inputEmbeds);
                ToDataType(embedOut, DataType::BFLOAT16);
            } else {
                Embedding(inputIds, weight["embed.weight"], embedOut);
                ToDataType(embedOut, DataType::BFLOAT16);
            }
            embedOut.Reshape({1, seqlen, 1, dim});
            bool repeated = false;
#ifdef USE_CUDA
            if (tp) {
                // Repeat 没有 multicuda 实现，直接走"广播到每卡副本后逐卡 Repeat"，
                // 否则只有 root 被写入、两张卡的副本会失配。
                repeated = MultiCudaRepeatToReplicated(embedOut, 2, hc_mult, hiddenStates);
            }
#endif
            if (!repeated) {
                Repeat(embedOut, 2, hc_mult, hiddenStates);
            }
        }
        curHidden = &hiddenStates;
        nextHidden = &hiddenTemp;
        dumpDebug = single && std::getenv("FASTLLM_DSV41_DUMP_DIR") != nullptr;
        startPos0 = segments[0].startPos;
        dumpSuffix = startPos0 == 0 ? std::string("") : "_p" + std::to_string(startPos0);
        if (dumpDebug) {
            V41DumpTensor(hiddenStates, "fl_embed" + dumpSuffix);
        }

        Data &preMix = ws->preMix;
        // 内容是常量 one-hot，长度没变就不重建：CopyFrom 会先把它搬回 CPU 再搬上卡，
        // 每次换一个设备地址，图就废了。
        if (f.pipeline && f.pipeline->previous) {
            // Received with hiddenStates; preserve the preceding stage's HC pre.
        } else if (f.prefill && f.prefill->firstLayer > 0) {
            Data view;
            view.FakeFrom(*f.prefill->payload, uint64_t(seqlen) * hc_mult * dim * 2);
            view.dataType = FLOAT32;
            view.UpdateUnitSize();
            view.Resize({1, seqlen, hc_mult});
            preMix.CopyFrom(view);
        } else if (ws->preMixSeqlen != seqlen) {
            std::vector<float> values((uint64_t)seqlen * hc_mult, 0.0f);
            for (int i = 0; i < seqlen; i++) {
                values[(uint64_t)i * hc_mult] = 1.0f;
            }
            preMix.CopyFrom(Data(DataType::FLOAT32, {1, seqlen, hc_mult}, values));
            ws->preMixSeqlen = seqlen;
        }

        // 片段切片：单片段时直接使用整批张量，多片段时按 offset 拷贝出来
        // 按 axis=1 拼接多个片段（两块临时缓冲交替使用，避免输出与输入别名）

        // 本次前向内跨层共享的 indexer 结果（按片段）
        V41ResizeScratchRows(segTopK, numSegments); V41ResizeScratchRows(segCandidate, numSegments);
        segHasCandidates.assign(numSegments, 0);
        segHasTopK.assign(numSegments, 0);

        // 上一子层产出的 pre 系数。原来用 preMix.CopyFrom(ffnPre) 传递，
        // 但复制布局下 CopyFrom 只会拷贝可能已失效的 root，这里改成指针传递
        // （ffnPre 在被下一层 attention 消费之后才会被覆盖）。
        preMixPtr = &preMix;
        // pre 段产出、注意力核心逐算子消费的张量：也必须常驻（各层形状相同可以共用，
        // 只有写它的那一层会读它）
        // TP + cpu/numa MoE 时，从卡上副本拷出来的路由专家输入（复用同一组缓冲，
        // 避免每层重新分配、也避免栈上 Data 的地址被下游缓存复用）
        V41ResizeScratchRows(segQ, numSegments); V41ResizeScratchRows(segKV, numSegments);
        V41ResizeScratchRows(segAttnOut, numSegments);
        V41ResizeScratchRows(f.ws->segIndexQ, numSegments);
        V41ResizeScratchRows(f.ws->segIndexWeight, numSegments);

#ifdef USE_CUDA
        // 工作区里所有跨段传递的张量：图里烤死的就是它们的设备地址。
        if (graphActive && hiddenStates.dataDevice != DataDevice::CUDA) {
            // 残差流没在卡上：deviceMap 为空但执行器选了 CPU，捕获只会得到空图
            if (graphPoolOpen) {
                FastllmCudaGraphMemoryPoolAbort();
                graphPoolOpen = false;
            }
            graphState->DestroyCapturedGraph();
            graphState->disabled = true;
            graphCapture = false;
            graphReplay = false;
        }
        if (graphReplay) {
            std::vector<const void*> current;
            CollectForwardGraphPointers(f, current);
            ++graphState->replayCount;
            if (current != graphState->boundaryPointers) {
                graphState->DestroyCapturedGraph();
                graphState->recaptureCount++;
                graphReplay = false;
                if ((!v41CudaGraphWarmingUp && !f.dsparkVerify) ||
                    graphState->recaptureCount > 3) {
                    graphState->disabled = true;
                }
                if (V41DecodeCudaGraphVerbose()) {
                    fprintf(stderr, "[Fastllm] DeepSeek-V4.1 decode CUDA graph invalidated "
                                    "(workspace addresses moved, recapture #%d%s)\n",
                            graphState->recaptureCount,
                            graphState->disabled ? ", giving up" : "");
                    fflush(stderr);
                }
            }
            if (graphReplay && graphState->replayCount == 1 && V41DecodeCudaGraphVerbose()) {
                fprintf(stderr, "[Fastllm] DeepSeek-V4.1 decode CUDA graph replay: tokens=%d\n", seqlen);
            }
        }
#endif

        // Both native CUDA score transformation and TopK iterate over the
        // expert dimension; 384 experts do not require a host round-trip.
        cudaRouteCapturable = !hasImageTokens && num_experts > 0 && num_experts_per_tok <= 50 &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_CUDA_ROUTE");

#ifdef USE_CUDA
        // Only the fully GPU, ordinary decode path has worker-only graph
        // boundaries. CPU experts, speculative feature copies, packed KV and
        // partially captured graphs keep the conservative caller-stream order.
        f.workerOrderedGraphReplay = graphReplay && tp && f.tpAttention &&
            executionMode == ExecutionMode::Gpu &&
            !f.quantKV && cudaRouteCapturable &&
            std::all_of(f.inputSegments.begin(), f.inputSegments.end(),
                [](const DeepSeekV41Segment &seg) {
                    return seg.seqlen == 1 && seg.startPos > 0 && !seg.spec;
                }) &&
            std::none_of(graphState->segments.begin(), graphState->segments.end(),
                [](const DeepSeekV41GraphSegment &seg) { return seg.passthrough; });
        // A captured shared expert does not imply a captured routed MoE. The
        // generic routed path may use other streams or host staging and needs
        // the caller/worker handoff. Skip it only when every complete MoE is
        // captured on the persistent rank streams.
        if (f.workerOrderedGraphReplay) {
            for (int index = kV41GraphSegmentsPerLayer - 1;
                 index < (int)graphState->segments.size(); index += kV41GraphSegmentsPerLayer) {
                if (!graphState->segments[index].containsGpuMoe) {
                    f.workerOrderedGraphReplay = false;
                    break;
                }
            }
        }
#endif

        // 分段调度：捕获 / 回放 / 逐算子。record 保存回放时被跳过的 host 侧形状变更，
        // restore 在回放时把它们补回来。任何一步失败都就地退回逐算子并永久关掉图。

    }
#ifdef USE_CUDA
    // On DP prefill both HC tensors are already replicated. Gather each
    // segment's suffix directly instead of dispatching Split and growing Cat
    // chains on the root. The two destinations live until the forward ends.
    bool DeepSeekV41Model::ForwardWorkspace::GatherUniformSuffix(int take, Data *headInput) {
        if (!attentionParallel || model.v41AttentionDP != 8 || !boundedPrefill || graphActive ||
            dsparkVerify || dumpDebug || tpDevices.size() != 8 || tailSegments.size() < 2 || take <= 0) return false;
        const auto &segments = tailSegments;
        const Data &hidden = *curHidden, &pre = *preMixPtr;
        if (FastllmCudaRuntimeArch() != 120 ||
            hidden.dims.size() != 4 || pre.dims.size() != 3 || hidden.dims[0] != 1 || pre.dims[0] != 1 ||
            hidden.dims[1] != pre.dims[1] || hidden.dims[2] != pre.dims[2] ||
            hidden.dataType != BFLOAT16 || pre.dataType != FLOAT32 ||
            !hidden.IsTensorParallelReplicated() || !pre.IsTensorParallelReplicated()) return false;
        const int length = segments.front().seqlen;
        if (length < take || size_t(length) * segments.size() != hidden.dims[1]) return false;
        for (int i = 0; i < int(segments.size()); ++i)
            if (segments[i].seqlen != length || segments[i].offset != length * i) return false;
        for (const Data *src : {&hidden, &pre}) {
            if (!src->multiDeviceData) return false;
            for (int device : tpDevices) {
                auto it = src->multiDeviceDatas.find(device);
                if (it == src->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                    it->second->dims != src->dims || it->second->dataType != src->dataType ||
                    it->second->GetBytes() != src->GetBytes() || it->second->strides.size() != src->dims.size()) return false;
                size_t stride = 1;
                for (int i = int(src->dims.size()) - 1; i >= 1; --i) {
                    if (it->second->strides[i] != stride) return false;
                    stride *= src->dims[i];
                }
            }
        }
        auto shape = [&](const Data &src, Data &dst) {
            auto dims = src.dims;
            dims[1] = segments.size() * take;
            V41AllocLike(dst, src.dataType, dims, src, tpDevices);
        };
        auto &x = ws->reductionBuffers[headInput ? "last_hidden" : "suffix_hidden"];
        auto &mix = ws->reductionBuffers[headInput ? "last_pre" : "suffix_pre"];
        shape(hidden, x);
        shape(pre, mix);
        if (!MultiCudaRunDeviceCallbacks(tpDevices, [&](int, int device) {
            auto gather = [&](const Data &src, Data &dst) {
                const size_t bytes = src.GetBytes() / src.dims[1];
                const auto *in = static_cast<const uint8_t *>(src.multiDeviceDatas.at(device)->cudaData);
                auto *out = dst.multiDeviceDatas.at(device)->cudaData;
                return FastllmCudaMemcpy2DDeviceToDeviceAsyncCurrentThread(out, bytes * take,
                    in + bytes * (length - take), bytes * length, bytes * take, segments.size());
            };
            AssertInFastLLM(gather(hidden, x) && gather(pre, mix), "DP suffix row gather failed.");
        })) return false;
        if (headInput) {
            V41HcApplyPre(x, mix, *headInput);
        } else {
            curHidden = &x;
            preMixPtr = &mix;
        }
        return true;
    }
#endif
    // Parent and rank adapters share the same tail/query-index transition.
    // A rank may receive already trimmed hidden rows from its DP parent.
    void DeepSeekV41Model::TrimForwardPrefill(ForwardWorkspace &f, int layer, bool inputsTrimmed) {
        if (!f.boundedPrefill || f.boundedTailPrepared || layer != decoderSwaTailLayer) return;
        auto &ws = f.ws;
        // 跨层共享 KV 已完整生成；hidden / HC pre 与逐 query 的索引同步取尾部。
        auto trimBatch = [&](Data &data) {
            std::vector<Data> parts(f.numSegments);
            for (int s = 0; s < f.numSegments; s++) {
                const auto &seg = f.tailSegments[s];
                const int end = seg.offset + seg.seqlen;
                Split(data, 1, end - std::min(seg.seqlen, window_size), end, parts[s]);
            }
            Data tmp[2];
            Data *acc = &parts[0];
            int t = 0;
            for (size_t i = 1; i < parts.size(); i++) {
                Cat(*acc, parts[i], 1, tmp[t]);
                acc = &tmp[t]; t ^= 1;
            }
            V41Assign(data, *acc, f.tpDevices);
        };
        if (!inputsTrimmed) {
#ifdef USE_CUDA
            if (!f.GatherUniformSuffix(window_size))
#endif
            {
                trimBatch(*f.curHidden);
                trimBatch(*f.preMixPtr);
            }
        }
        // Other intermediates were released after their last use. Drop
        // the remaining full-chunk scratch before switching to tail rows.
        ReleaseForwardPrefill(f, {&ws->preMix, &ws->attnPre, &ws->expertIndex, &ws->expertScore,
                        &ws->w1, &ws->w2, &ws->w3, &ws->tempInput, &ws->tempOutput,
                        &ws->moeInputTemp, &ws->moeOutputTemp,
                        &ws->cpuMoeInput, &ws->cpuMoeIndex, &ws->cpuMoeScore});
        f.seqlen = 0;
        for (int s = 0; s < f.numSegments; s++) {
            auto &seg = f.tailSegments[s];
            const int skip = std::max(0, seg.seqlen - window_size);
            if (skip > 0) {
                auto trimRows = [&](Data &data) {
                    if (data.dims.size() >= 3 && data.dims[1] == seg.seqlen) {
                        Data tmp;
                        Split(data, 1, skip, seg.seqlen, tmp);
                        V41Assign(data, tmp, f.tpDevices);
                    }
                };
                trimRows(ws->segTopK[s]);
                trimRows(ws->segCandidate[s]);
                if (seg.spec != nullptr && seg.spec->captureMain) {
                    for (Data &hidden : seg.spec->mainHidden)
                        trimRows(hidden); // 目标层也可能位于裁剪边界之前
                    seg.spec->mainHiddenStartPos = seg.startPos + skip;
                }
                seg.startPos += skip;
                seg.seqlen -= skip;
            }
            seg.offset = f.seqlen;
            f.seqlen += seg.seqlen;
        }
        f.boundedTailPrepared = true;
    }
    void DeepSeekV41Model::PreparePrefillSuffixGraph(ForwardWorkspace &f) {
#ifdef USE_CUDA
        // Only the fixed replay window shares this workspace. Request-owned KV,
        // the per-query candidate list and absolute positions stay outside captured segments.
        if (!f.tp || !f.single || f.seqlen != window_size || f.tpDevices.size() < 2 ||
            f.pipeline || f.prefill || f.dsparkVerify || f.graphActive || f.dumpDebug || f.hasImageTokens ||
            f.inputSegments[0].prefillCacheOnly || executionMode != ExecutionMode::Gpu || v41AttentionDP != 1 ||
            !v41MoeCudaGraphCompatible || !GetFastllmEnv().cudaGraph || GetFastllmEnv().cudaSync ||
            GetFastllmEnv().printProfile || V41ReferenceMathEnabled()) return;
        f.graphLock = std::unique_lock<std::mutex>(v41CudaGraphMutex, std::try_to_lock);
        if (!f.graphLock.owns_lock()) return;
        constexpr int64_t suffixSlot = int64_t(1) << 60;
        auto &slot = v41CudaGraphSlots[suffixSlot];
        auto state = V41GetCudaGraphState(slot);
        const std::string signature = std::to_string(window_size) + "|" + std::to_string(block_cnt) +
            "|" + std::to_string(int(kvCacheDataType)) + "|" + std::to_string(int(GetCudaSharedExpert()));
        if (state->signature != signature || state->devices != f.tpDevices) {
            slot.reset();
            state = V41GetCudaGraphState(slot);
            state->signature = signature;
            state->blockCnt = block_cnt;
            state->PrepareDevices(f.tpDevices, true);
        }
        if (state->disabled) return;
        auto &tail = *state->workspace;
        for (auto *rows : {&tail.segTopK, &tail.segCandidate, &tail.segQ, &tail.segKV,
                           &tail.segAttnOut, &tail.segIndexQ, &tail.segIndexWeight})
            V41ResizeScratchRows(*rows, 1);
        auto bind = [&](Data &dst, Data &src) {
            if (!src.IsTensorParallelReplicated() || !src.multiDeviceData)
                PrepareMultiCudaReplicatedData(src, f.tpDevices, true);
            V41AllocLike(dst, src.dataType, src.dims, src, f.tpDevices);
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(f.tpDevices, [&](int, int device) {
                auto &from = *src.multiDeviceDatas.at(device);
                auto &to = *dst.multiDeviceDatas.at(device);
                AssertInFastLLM(from.dims == to.dims && from.dataType == to.dataType &&
                    FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(to.cudaData, from.cudaData,
                        size_t(from.Count(0)) * from.unitSize), "Failed to stage prefill suffix input.");
            }), "Failed to dispatch prefill suffix input.");
        };
        bind(tail.hiddenStates, *f.curHidden);
        bind(tail.preMix, *f.preMixPtr);
        if (f.segHasTopK[0]) bind(tail.segTopK[0], f.ws->segTopK[0]);
        if (f.segHasCandidates[0]) bind(tail.segCandidate[0], f.ws->segCandidate[0]);
        f.ws = &tail;
        f.curHidden = &tail.hiddenStates;
        f.nextHidden = &tail.hiddenTemp;
        f.preMixPtr = &tail.preMix;
        f.graphState = state;
        // Keep prefill arithmetic identical in warmup, capture and eager fallback.
        // graphState owns the segment executables; graphActive selects decode kernels.
        if (state->captured) {
            std::vector<const void *> pointers;
            CollectForwardGraphPointers(f, pointers);
            if (pointers == state->boundaryPointers) {
                state->composedThrough = -1;
                f.graphReplay = true;
                return;
            }
            state->DestroyCapturedGraph();
            if (++state->recaptureCount > 2) {
                state->disabled = true;
                return;
            }
        }
        if (state->disabled || state->warmupRounds < kV41GraphWarmups) return;
        const int original = FastllmCudaGetDevice();
        bool prepared = true;
        for (int device : f.tpDevices) {
            FastllmCudaSyncDevice(device);
            FastllmCudaSetDevice(device);
            if (!FastllmCudaGraphPrepareCaptureDevice()) prepared = false;
        }
        for (int device : f.tpDevices)
            if (prepared && device != f.tpDevices.front())
                prepared = FastllmInitNcclGraphPeer(f.tpDevices.front(), device);
        FastllmCudaSetDevice(original);
        FastllmCudaClearThreadError();
        FastllmCudaClearGraphError();
        if (!prepared || !FastllmCudaGraphMemoryPoolBegin()) {
            GiveUpForwardGraph(f, "prefill suffix preparation");
            return;
        }
        f.graphPoolOpen = f.graphCapture = true;
        state->segments.clear();
        state->segments.resize(kV41GraphSegmentsPerLayer * decoderSwaTailLayer);
        for (auto &seg : state->segments) seg.passthrough = true;
        state->captureFailed = false;
#endif
    }

#ifdef USE_CUDA
    // Compression still needs the full prefix. Compact only tensors
    // whose remaining consumers read the local window, on each rank.
    static bool TryTpPrefillSuffix(const std::vector<int> &devices, int tokens, int retained,
                                   std::initializer_list<Data *> live) {
        if (devices.size() != 2 || retained <= 0 || tokens - retained < retained) return false;
        std::vector<Data> views(live.size());
        size_t i = 0;
        for (Data *d : live) {
            if (d->dims.size() < 3 || d->dims[1] != tokens ||
                !V41DecodeSliceView(views[i++], *d, tokens - retained, devices, retained)) return false;
        }
        if (!MultiCudaRunDeviceCallbacks(devices, [&](int, int device) {
            size_t j = 0;
            for (Data *d : live) {
                auto &src = *views[j++].multiDeviceDatas.at(device);
                auto &dst = *d->multiDeviceDatas.at(device);
                AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                    dst.cudaData, src.cudaData, src.GetBytes()), "TP prefill suffix copy failed");
            }
        })) return false;
        i = 0;
        for (Data *d : live) {
            auto &view = views[i++];
            for (int device : devices)
                d->multiDeviceDatas.at(device)->Resize(view.multiDeviceDatas.at(device)->dims);
            d->Resize(view.dims);
            d->tpGlobalDims = d->dims;
        }
        return true;
    }
#endif
#if defined(USE_CUDA) && defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) && !defined(USE_ROCM)
    static bool TryTpPrefillWoA(Data &input, Data &weight, int groups, int rank, Data &output,
            const V41RopeParams &rope, int startPos, std::vector<int> devices) {
        if (devices.size() != 2 || !input.IsTensorParallelSharded() || input.tpAxis != 2 || input.dims.size() != 4 ||
            input.dims[0] != 1 || groups <= 0 || input.dims[2] % groups || rank <= 0 ||
            weight.dims.size() != 2 || (weight.dataType != FP8_E4M3 && weight.dataType != BFLOAT16) ||
            FastllmCudaRuntimeArch() != 120)
            return false;
        const int grain = input.dims[2] / groups;
        if (!grain || weight.dims[0] != groups * rank || weight.dims[1] != grain * input.dims[3]) return false;
        auto split = input.tpRanges;
        for (int device : devices) {
            if (split[device].empty()) return false;
            for (auto &r : split[device]) {
                if (r.first % grain || r.second % grain) return false;
                r.first = r.first / grain * rank;
                r.second = r.second / grain * rank;
            }
        }
        Data bias;
        if (!SplitMultiCudaWeight(weight, bias, devices, split, 0)) return false;
        const std::vector<int> dims = {1, input.dims[1], groups * rank};
        output.dataType = BFLOAT16; output.UpdateUnitSize();
        if (!output.IsTensorParallelSharded() || output.tpGlobalDims != dims || output.tpRanges != split)
            PrepareMultiCudaShardedData(output, devices, dims, 2, split);
        std::vector<int> ok(devices.size());
        return MultiCudaRunDeviceCallbacks(devices, [&](int i, int device) {
            auto &w = *weight.multiDeviceDatas.at(device);
            ok[i] = FastllmCudaHybridRotaryWoA(*input.multiDeviceDatas.at(device), w,
                w.dims[0] / rank, rank, *output.multiDeviceDatas.at(device), rope, startPos);
        }) && std::all_of(ok.begin(), ok.end(), [](int x) { return x != 0; });
    }
#endif

#ifdef USE_CUDA
    static bool HybridPrefillPostNorm(const std::vector<int> &devices, Data &x, Data *shared,
            Data &residual, Data &pre, Data &post, Data &comb, Data &weight, float eps,
            Data &hidden, Data &normalized) {
        if (devices.empty()) return FastllmCudaDeepSeekV41PrefillPostNorm(x, shared, residual,
            pre, post, comb, weight, eps, hidden, normalized);
        if (devices.size() != 2 || residual.dims.size() != 4 || weight.dataType != FLOAT32) return false;
        for (auto *d : {&x, shared, &residual, &pre, &post, &comb}) {
            if (!d) continue;
            if (!d->IsTensorParallelReplicated() || !d->multiDeviceData) return false;
            for (int device : devices)
                if (!d->multiDeviceDatas.count(device) || !d->multiDeviceDatas.at(device)->cudaData) return false;
        }
        if (!weight.multiDeviceData) PrepareMultiCudaReplicatedData(weight, devices, true);
        if (!weight.IsTensorParallelReplicated()) return false;
        V41AllocLike(hidden, BFLOAT16, residual.dims, residual, devices);
        V41AllocLike(normalized, BFLOAT16, {residual.dims[0], residual.dims[1], residual.dims[3]}, residual, devices);
        std::vector<int> ok(devices.size());
        return MultiCudaRunDeviceCallbacks(devices, [&](int i, int device) {
            auto local = [&](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
            ok[i] = FastllmCudaDeepSeekV41PrefillPostNorm(local(x), shared ? &local(*shared) : nullptr,
                local(residual), local(pre), local(post), local(comb), local(weight), eps,
                local(hidden), local(normalized));
        }) && std::all_of(ok.begin(), ok.end(), [](int x) { return x != 0; });
    }
#endif

    void DeepSeekV41Model::ForwardLayerLinear(ForwardWorkspace &f, Data &input, const std::string &name,
            Data &output, bool replicated, Data *scratch, bool inputQuantized) {
#ifdef USE_CUDA
        // Private graph scratch has no other consumer. W8A16 inputs are
        // already prepared; only explicitly shared scratch must be filled.
        if (!scratch && !inputQuantized && name.find(".attn.") != std::string::npos &&
            CudaV41UsesWeightOnlyInput(input, weight[name], v41AttentionLogicalRows)) inputQuantized = true;
#endif
#if defined(USE_CUDA) && defined(FASTLLM_ENABLE_CUTLASS_MXFP8_SM120)
        // Hybrid TP prefill has the same block32 input grid as a single
        // device. Pack directly from each rank's input. In particular a
        // replicated shared gate need not gather a full prompt across PCIe.
        if (f.tp && f.tpDevices.size() == 2 && executionMode == ExecutionMode::Hybrid && !f.graphActive && !f.dumpDebug &&
            !f.dsparkVerify && !scratch && f.seqlen >= 1024 && input.multiDeviceData &&
            !V41ReferenceMathEnabled() && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
            quantizedLinearNames.count(name) && weight[name].dataType == FP8_E4M3 &&
            input.dataType == BFLOAT16 && FastllmCudaRuntimeArch() == 120) {
            auto &w = weight[name];
            if (!replicated) {
                if (MultiCudaTryV41QuantizedProjection(input, w, output)) return;
            } else if (input.IsTensorParallelReplicated() && w.dims.size() == 2 &&
                       input.dims.back() == w.dims[1]) {
                if (!w.multiDeviceData) PrepareMultiCudaReplicatedData(w, f.tpDevices, true);
                if (w.IsTensorParallelReplicated()) {
                    auto shape = input.dims;
                    shape.back() = w.dims[0];
                    V41AllocLike(output, BFLOAT16, shape, input, f.tpDevices);
                    std::vector<int> done(f.tpDevices.size());
                    if (MultiCudaRunDeviceCallbacks(f.tpDevices, [&](int rank, int device) {
                            done[rank] = FastllmCudaTryMxfp8QuantizedLinear(*input.multiDeviceDatas.at(device),
                                *w.multiDeviceDatas.at(device), *output.multiDeviceDatas.at(device));
                        }) && std::all_of(done.begin(), done.end(), [](int v) { return v != 0; })) return;
                }
            }
        }
#endif
        // Graphs and asynchronous TP decode need stable per-weight buffers.
        // Synchronous TP prefill can release each full-chunk temporary as
        // soon as its linear completes, instead of retaining all layers.
        LinearWithActivationQuant(input, name, output, replicated,
            scratch != nullptr ? scratch : ((f.ws == &f.localWorkspace || f.diskLayerMajor) && (!f.tp || f.seqlen > 1) ?
                (f.tp ? nullptr : &f.ws->quantizedActivation) : &f.ws->quantizedActivations[name]), inputQuantized,
            (f.ws == &f.localWorkspace || f.diskLayerMajor) && f.seqlen > 1 ? nullptr : &f.ws->reductionBuffers[name], scratch != nullptr, f.graphActive);
    }

    void DeepSeekV41Model::BeginForwardLayer(ForwardWorkspace &f, int layer) {
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        // Keep TP attention and routing ordered by stream events, but drain
        // both ranks before the NUMA operator can read rank-local buffers.
        const bool asyncPrefill = f.tp && f.single && f.tpDevices.size() > 1 &&
            f.seqlen >= kNumasMoeGpuPrefillMinRows && executionMode == ExecutionMode::Hybrid &&
            !f.graphActive && !f.dsparkVerify && !f.dumpDebug && !f.hasImageTokens &&
            !f.pipeline && !f.prefill && !v41AttentionRankRuntime && GetCudaSharedExpert() &&
            layer < int(weights.size()) && weights[layer].size() >= 4 && weights[layer][2] &&
            weights[layer][2]->dataType == NVFP4_BLOCK_32_E8M0 &&
            !GetFastllmEnv().cudaSync && !GetFastllmEnv().printProfile &&
            !V41ReferenceMathEnabled() && NumasMoeGpuPrefillEnabled() &&
            V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "numa");
        ScopedTpDispatch prefillDispatch(asyncPrefill, f.tpDevices);
#endif
        const bool ffnPrepared = ForwardLayerAttention(f, layer);
        if (f.finishedLayer == layer) return;
        if (v41AttentionRankRuntime) {
            // Attention TP reduction stays outside compute graphs: every
            // member participates even when its local capture falls back.
            for (int part : {2, 3}) RunForwardGraphSegment(f, [] {},
                kV41GraphSegmentsPerLayer * layer + part, false,
                [](DeepSeekV41GraphSegmentMeta &) {}, [](const DeepSeekV41GraphSegmentMeta &) {});
            return;
        }
        RouteForwardLayer(f, layer, ffnPrepared);
    }

    bool DeepSeekV41Model::ForwardLayerAttention(ForwardWorkspace &f, int layer) {
        TrimForwardPrefill(f, layer);
        if (layer == decoderSwaTailLayer && f.boundedTailPrepared) PreparePrefillSuffixGraph(f);

        auto &inputSegments = f.inputSegments;
        auto &numSegments = f.numSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
        auto &single = f.single;
        auto &seqlen = f.seqlen;
        auto &hasImageTokens = f.hasImageTokens;
        auto &quantKV = f.quantKV;
        auto &cmpQuantMode = f.cmpQuantMode;
        auto &cmpQuantBlock = f.cmpQuantBlock;
        auto &idxQuantMode = f.idxQuantMode;
        auto &idxQuantBlock = f.idxQuantBlock;
        auto &tpDevices = f.tpDevices;
        auto &tp = f.tp;
        auto &tpAttention = f.tpAttention;
        auto &ws = f.ws;
        auto &dim = f.dim;
        auto &headDim = f.headDim;
        auto &softmaxScale = f.softmaxScale;
        auto &indexTopK = f.indexTopK;
        auto &windowRope = f.windowRope;
        auto &compressRope = f.compressRope;
        auto &curHidden = f.curHidden;
        auto &nextHidden = f.nextHidden;
        auto &dumpDebug = f.dumpDebug;
        auto &dumpSuffix = f.dumpSuffix;
        auto &segTopK = f.ws->segTopK;
        auto &segCandidate = f.ws->segCandidate;
        auto &segHasCandidates = f.segHasCandidates;
        auto &segHasTopK = f.segHasTopK;
        auto &preMixPtr = f.preMixPtr;
        auto &segQ = f.ws->segQ;
        auto &segKV = f.ws->segKV;
        auto &segAttnOut = f.ws->segAttnOut;
        auto &catTmp = f.catTmp;
        auto &moeWeights = f.moeWeights;
        auto &hasSharedExpertOut = f.hasSharedExpertOut;
        auto &ffnDims = f.ffnDims;
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
        auto &attnPre = ws->attnPre;
        auto &attnPost = ws->attnPost;
        auto &attnComb = ws->attnComb;
        auto &ffnPre = ws->ffnPre;
        auto &ffnPost = ws->ffnPost;
        auto &ffnComb = ws->ffnComb;
        auto &x = ws->x;
        auto &attnInput = ws->attnInput;
        auto &qr = ws->qr;
        auto &qNorm = ws->qNorm;
        auto &q = ws->q;
        auto &kv = ws->kv;
        auto &attnOut = ws->attnOut;
        auto &woAOut = ws->woAOut;
        auto &attnProj = ws->attnProj;
        auto &ffnInput = ws->ffnInput;
        auto &rawKVAll = ws->rawKVAll;
        auto &rawScoreAll = ws->rawScoreAll;
        auto &qIdxAll = ws->qIdxAll;
        auto &idxWeightsAll = ws->idxWeightsAll;
        auto sliceOf = [&](Data &full, int i, Data &tmp) -> Data* {
            if (single) {
                return &full;
            }
#ifdef USE_CUDA
            if (segments[i].seqlen == 1 && segments[i].startPos > 0 &&
                V41DecodeSliceView(tmp, full, segments[i].offset, tpDevices)) return &tmp;
#endif
            Split(full, 1, segments[i].offset, segments[i].offset + segments[i].seqlen, tmp);
            return &tmp;
        };
        auto catSegments = [&](std::vector<Data> &parts, Data *tmp) -> Data* {
            Data *acc = &parts[0];
            int t = 0;
            for (size_t i = 1; i < parts.size(); i++) {
                Cat(*acc, parts[i], 1, tmp[t]);
                acc = &tmp[t];
                t ^= 1;
            }
            return acc;
        };
            ApplyDeviceMap(this->deviceMap, layer + 1, block_cnt);
            std::string pre = "layers." + std::to_string(layer);
            const auto &attention = attentionLayout[layer];
            const int ratio = attention.ratio;
            const V41RopeParams &rope = ratio > 0 ? compressRope : windowRope;

            if (layer == 0 && !f.diskLayerMajor && !tp && !f.prefill && this->deviceMap.size() == 1)
                PrefetchDiskMoeV41(weights[layer], seqlen);

            // ---- Engram ----
            for (size_t l = 0; l < engram_layer_ids.size(); l++) {
                if (engram_layer_ids[l] == layer) {
                    // Engram gather and NUMA MoE share the global CPU worker pool.
                    if (f.moeStep) f.moeStep->WaitCpu();
                    std::unique_lock<std::mutex> hostLock;
                    if (f.prefill) hostLock = std::unique_lock<std::mutex>(*f.prefill->hostExperts);
                    RunEngram(layer, (int)l, segments, *curHidden, f.engramPrefetch.get(), f);
                }
            }

            // ---- DSpark：目标层的 main hidden（attention 的输入，对 hc 份取均值）----
            if (v41DsparkEnabled && (int)v41IsDsparkTarget.size() == block_cnt && v41IsDsparkTarget[layer]) {
                int slot = 0;
                for (size_t k = 0; k < v41DsparkTargetLayerIds.size(); k++) {
                    if (v41DsparkTargetLayerIds[k] == layer) {
                        slot = (int)k;
                        break;
                    }
                }
#ifdef USE_CUDA
                // The prompt's final token can replay the segmented graph.
                // Draft taps run outside those segments on the first GPU;
                // capture itself still uses the original path.
                bool localTaps = !single && v41AttentionDP == 8 && !f.graphCapture && !f.dumpDebug &&
                    !v41DsparkTpDevices.empty() && tpDevices == v41DsparkTpDevices &&
                    curHidden->IsTensorParallelReplicated() &&
                    curHidden->dims == std::vector<int>({1, seqlen, hc_mult, dim}) &&
                    curHidden->dataType == BFLOAT16 &&
                    std::all_of(f.generationConfigsIn.begin(), f.generationConfigsIn.end(),
                        [](const GenerationConfig &c) { return c.prefill_chunk_remaining >= 0; }) &&
                    std::all_of(segments.begin(), segments.end(), [](const DeepSeekV41Segment &seg) {
                        return seg.spec && seg.spec->captureMain && !seg.spec->deferWindow;
                    });
                if (localTaps) {
                    const int device = tpDevices.front();
                    Data &hidden = *curHidden->multiDeviceDatas.at(device);
                    // Do not alias coefficients owned by a persistent decode graph.
                    auto &uniform = f.localWorkspace.dsparkPreMix;
                    const bool ok = MultiCudaRunDeviceCallbacks(tpDevices, [&](int, int worker) {
                        if (worker != device) return;
                        if (uniform.dims.empty()) {
                            uniform.dataType = FLOAT32;
                            uniform.UpdateUnitSize();
                            uniform.Resize({1, seqlen, hc_mult});
                            uniform.ToDevice(CUDA, {device}, false);
                            uniform.Allocate(1.f / hc_mult);
                        }
                        for (const auto &seg : segments) {
                            auto &taps = seg.spec->mainHidden;
                            taps.resize(v41DsparkTargetLayerIds.size());
                            Data view;
                            view.FakeFrom(hidden, size_t(seg.offset) * hc_mult * dim * sizeof(uint16_t));
                            view.Resize({1, seg.seqlen, hc_mult, dim});
                            AssertInFastLLM(FastllmCudaDeepSeekV41HcApplyPre(view, uniform, taps[slot]),
                                            "DP prefill draft tap failed.");
                        }
                    });
                    AssertInFastLLM(ok && !FastllmCudaGetThreadError(), "DP prefill draft tap dispatch failed.");
                } else
#endif
                for (int s = 0; s < numSegments; s++) {
                    DeepSeekV41SpecScratch *spec = segments[s].spec;
                    if (spec == nullptr || !spec->captureMain) {
                        continue;
                    }
                    if (spec->mainHidden.size() != v41DsparkTargetLayerIds.size()) {
                        spec->mainHidden.resize(v41DsparkTargetLayerIds.size());
                    }
                    Data segHidden;
                    Data *src = sliceOf(*curHidden, s, segHidden);
                    // TP decode can leave the kernel queued on a worker stream.
                    // Retain its constant coefficients until the forward drains.
                    Data localUniform;
                    Data &uniform = single ? ws->dsparkPreMix : localUniform;
                    const std::vector<int> uniformDims = {1, segments[s].seqlen, hc_mult};
                    if (uniform.dims != uniformDims) {
                        std::vector<float> uniformValues((uint64_t)segments[s].seqlen * hc_mult,
                                                         1.0f / (float)hc_mult);
                        uniform.CopyFrom(Data(DataType::FLOAT32, uniformDims, uniformValues));
                    }
                    V41HcApplyPre(*src, uniform, spec->mainHidden[slot]);
                }
            }

            const bool distributedAttention = v41AttentionDP > 1;
            bool prefillAttentionProjected = false, packedWoA = false;
            bool ffnPrepared = false;
            f.earlyExpertRows = 0;
            Data *attnOutAll = nullptr;
            if (distributedAttention) {
                RunForwardGraphSegment(f, [&] { RunAttentionParallel(f, layer); },
                    kV41GraphSegmentsPerLayer * layer, false,
                    [](DeepSeekV41GraphSegmentMeta &) {}, [](const DeepSeekV41GraphSegmentMeta &) {});
                if (f.finishedLayer == layer) return false;
            } else {
            // ---- attention（整批部分）----
            // 【CUDA Graph 的 pre 段】这里到 RoPE 之前全部与 token 位置无关，整段可捕获。
            // At the last KV writer the compressor still consumes every row.
            // Only the suffix needs attention/FFN output. Keep an extra window
            // of local KV so even the first retained query sees its full past.
            const bool hybridBoundary = executionMode == ExecutionMode::Hybrid && single &&
                (!tp || (tpDevices.size() == 2 && tpAttention && seqlen >= 4 * window_size)) &&
                boundedPrefill && !f.boundedTailPrepared && layer + 1 == decoderSwaTailLayer &&
                decoderSwaTailLayer < block_cnt && ratio > 0 && attention.writesKV && attention.computesIndex &&
                !f.pipeline && !f.prefill && !f.graphActive && !f.dsparkVerify && !dumpDebug &&
                !f.hasImageTokens && !V41ReferenceMathEnabled() && deviceMap.size() == 1 &&
                v41AttentionDP == 1 && window_size > 0 && seqlen / 2 > window_size &&
                !segHasCandidates[0] && (!segments[0].spec || (!segments[0].spec->deferWindow &&
                    (!segments[0].spec->captureMain || std::all_of(v41DsparkTargetLayerIds.begin(),
                        v41DsparkTargetLayerIds.end(), [&](int id) { return id > layer; }))));
            const bool cacheOnlyBoundary = hybridBoundary && inputSegments[0].prefillCacheOnly;
            bool needIndexer = ratio > 0 && attention.computesIndex && !cacheOnlyBoundary;
            void *beforeIndexProjection = nullptr, *compressorInput = nullptr, *beforeCompressor = nullptr;
            std::vector<void *> indexProjectionNodes;
            auto runAttentionPre = [&]() {
            // The workspace owns shared activation buffers across asynchronous
            // TP dispatch and graph replay; W8A16 paths consume BF16 directly.
            const bool reuseQuantized = !V41ReferenceMathEnabled();
            bool weightOnlyQkv = false, weightOnlyQuery = false;
#ifdef USE_CUDA
            // DP partitions work, not the activation precision contract. Keep
            // the same quantization boundaries as the unsplit logical batch.
            const int precisionRows = v41AttentionLogicalRows > 0 ? v41AttentionLogicalRows : seqlen;
            if (!dumpDebug &&
                curHidden->dataType == DataType::BFLOAT16 && curHidden->dataDevice == DataDevice::CUDA) {
                weightOnlyQkv = CudaV41UsesWeightOnlyInput(weight[pre + ".attn.wq_a.weight"], precisionRows) &&
                    CudaV41UsesWeightOnlyInput(weight[pre + ".attn.wkv.weight"], precisionRows);
                weightOnlyQuery = CudaV41UsesWeightOnlyInput(weight[pre + ".attn.wq_b.weight"], precisionRows) &&
                    (!needIndexer || !quantizedLinearNames.count(pre + ".attn.indexer.wq_b.weight") ||
                     CudaV41UsesWeightOnlyInput(weight[pre + ".attn.indexer.wq_b.weight"], precisionRows));
            }
#endif
            // The prefill backend packs directly into the GEMM
            // operand. Avoid a redundant BF16 fake-quant intermediate shared
            // by the two projections when both support their own packer.
            bool directPack = false;
#if defined(USE_CUDA) && defined(FASTLLM_ENABLE_CUTLASS_MXFP8_SM120)
            if (executionMode == ExecutionMode::Hybrid && (!tp || (f.tpDevices.size() == 2 && seqlen >= 1024)) && !f.graphActive && !dumpDebug &&
                !V41ReferenceMathEnabled() && seqlen >= 128 && curHidden->dataDevice == CUDA &&
                FastllmCudaRuntimeArch() >= 120 && FastllmCudaRuntimeArch() <= 121 &&
                weight[pre + ".attn.wq_a.weight"].dataType == FP8_E4M3 &&
                weight[pre + ".attn.wkv.weight"].dataType == FP8_E4M3) directPack = true;
#endif
            Data *attnQuant = reuseQuantized && !directPack && !weightOnlyQkv &&
                quantizedLinearNames.count(pre + ".attn.wq_a.weight") &&
                quantizedLinearNames.count(pre + ".attn.wkv.weight") ? &ws->attnInputQuantized : nullptr;
            Data *qQuant = reuseQuantized && !weightOnlyQuery && needIndexer &&
                quantizedLinearNames.count(pre + ".attn.wq_b.weight") &&
                quantizedLinearNames.count(pre + ".attn.indexer.wq_b.weight") ? &ws->qNormQuantized : nullptr;
            bool attentionInputQuantized = false;
            if (f.readyPrefillInputLayer == layer) {
                V41HcMix(*curHidden, weight[pre + ".hc_attn_fn"], weight[pre + ".hc_attn_scale"],
                         weight[pre + ".hc_attn_base"], hc_mult, hc_sinkhorn_iters, hc_eps, rms_norm_eps, attnPre,
                         attnPost, attnComb);
            } else {
                attentionInputQuantized = V41HcMixPreNorm(
                    *curHidden, *preMixPtr, weight[pre + ".hc_attn_fn"], weight[pre + ".hc_attn_scale"],
                    weight[pre + ".hc_attn_base"], weight[pre + ".attn_norm.weight"], hc_mult, hc_sinkhorn_iters,
                    hc_eps, rms_norm_eps, attnPre, attnPost, attnComb, x, attnInput, attnQuant, f.graphActive);
            }

            // wq_a / wkv 是复制的（KV 是 MLA 式的单份 latent，与 head 无关）；
            // wq_b 按行切 -> q 的 head 维分片，Reshape 会把 tpAxis 从最后一维换算到 head 维。
            bool qkvPrepared = false, sharedProjections = f.readyQkvLayer == layer, sharedCompressor = false;
#ifdef USE_CUDA
            if (f.graphCapture && f.attentionCapture.forkCompressor && attention.writesKV && needIndexer)
                compressorInput = FastllmCudaV41CaptureFrontier();
            // Group only projections with the same activation boundary. Native
            // FP8/GGUF activation-quantized QKV retains its existing fused path.
            if (reuseQuantized && !dumpDebug &&
                !quantizedLinearNames.count(pre + ".attn.wq_a.weight") &&
                !quantizedLinearNames.count(pre + ".attn.wkv.weight")) {
                std::vector<Data *> projections{&weight[pre + ".attn.wq_a.weight"], &weight[pre + ".attn.wkv.weight"]};
                std::vector<Data *> outputs{&qr, &kv};
                std::vector<DataType> types{attnInput.dataType, attnInput.dataType};
                const std::string cpre = pre + ".attn.compressor";
                const bool includeCompressor = ratio > 0 && attention.writesKV &&
                    !quantizedLinearNames.count(cpre + ".wkv.weight") &&
                    (ratio <= 1 || !quantizedLinearNames.count(cpre + ".wgate.weight"));
                if (includeCompressor) {
                    projections.push_back(&weight[cpre + ".wkv.weight"]);
                    outputs.push_back(&rawKVAll); types.push_back(DataType::FLOAT32);
                    if (ratio > 1) {
                        projections.push_back(&weight[cpre + ".wgate.weight"]);
                        outputs.push_back(&rawScoreAll); types.push_back(DataType::FLOAT32);
                    }
                }
                sharedProjections = TryCudaV41SharedInputProjections(attnInput, projections, outputs, types);
                sharedCompressor = sharedProjections && includeCompressor;
                if (!sharedProjections && projections.size() > 2) {
                    projections.resize(2); outputs.resize(2); types.resize(2);
                    sharedProjections = TryCudaV41SharedInputProjections(attnInput, projections, outputs, types);
                }
            }
            if (!sharedProjections && (attnQuant || weightOnlyQkv) &&
                quantizedLinearNames.count(pre + ".attn.wq_b.weight") && !dumpDebug &&
                !(v41AttentionRankRuntime && seqlen == 1 && (weightOnlyQkv || weightOnlyQuery))) {
                Data *mxWorkspace = nullptr;
                if (f.graphActive && v41AttentionRankRuntime && !weightOnlyQkv &&
                    CudaV41PackedQkvNeedsWorkspace(precisionRows))
                    mxWorkspace = &ws->mxQkvWorkspace;
                qkvPrepared = TryCudaV41QkvPrepare(attnInput, weight[pre + ".attn.wq_a.weight"],
                    weight[pre + ".attn.wkv.weight"], weight[pre + ".attn.q_norm.weight"],
                    weight[pre + ".attn.kv_norm.weight"], rms_norm_eps, ws->attnInputQuantized,
                    qr, qNorm, ws->qNormQuantized, kv, attentionInputQuantized,
                    f.graphActive && (seqlen > 1 || mxWorkspace) ?
                        &(*f.graphState->packedQkvWeights)[layer] : nullptr,
                    f.graphActive && f.dsparkVerify && v41AttentionRankRuntime && seqlen > 1,
                    weightOnlyQkv, weightOnlyQuery, mxWorkspace);
            }
#endif
            if (!qkvPrepared) {
                // Reuse the fused quantizer even when the combined QKV path is unavailable.
                if (!sharedProjections) ForwardLayerLinear(f, attentionInputQuantized ? *attnQuant : attnInput,
                                pre + ".attn.wq_a.weight", qr, tp,
                                attentionInputQuantized ? nullptr : attnQuant, attentionInputQuantized);
                V41RMSNormBF16(qr, weight[pre + ".attn.q_norm.weight"], rms_norm_eps, qNorm);
            }
            if (tpAttention) {
                weight[pre + ".attn.wq_b.weight"].tpLinearType = TP_LINEAR_ROW;
            }
            // 不切分注意力时 wq_b 也必须显式走复制布局：否则 MultiCudaLinearOp 会按
            // "大权重通用切分 + gather"处理，而那条路径读的是复制张量已失效的 root。
            // Keep qQuant's original eligibility for the Indexer: an unquantized
            // Indexer projection must still consume the unquantized qNorm.
            ForwardLayerLinear(f, qkvPrepared && !weightOnlyQuery ? ws->qNormQuantized : qNorm, pre + ".attn.wq_b.weight", q,
                            tp && !tpAttention, qkvPrepared ? nullptr : qQuant, qkvPrepared);
            if (dumpDebug) {
                const std::string tag = "fl_layer" + std::to_string(layer);
                V41DumpTensor(qr, tag + "_qr" + dumpSuffix);
                V41DumpTensor(qNorm, tag + "_qnorm" + dumpSuffix);
                V41DumpTensor(q, tag + "_qproj" + dumpSuffix);
                V41DumpTensor(attnPre, tag + "_attn_pre" + dumpSuffix);
                V41DumpTensor(attnPost, tag + "_attn_post" + dumpSuffix);
                V41DumpTensor(attnComb, tag + "_attn_comb" + dumpSuffix);
            }
            q.Reshape({1, seqlen, num_attention_heads, headDim});
            if (tpAttention && tpDevices.size() == 3) {
                for (int rank = 0; rank < 3; ++rank) {
                    const auto local = q.multiDeviceDatas.find(tpDevices[rank]);
                    AssertInFastLLM(local != q.multiDeviceDatas.end() && local->second &&
                        local->second->dims.size() == 4 && local->second->dims[2] == (rank < 2 ? 24 : 16),
                        "V4.1 TP3: invalid local attention head layout");
                }
            }

            if (!qkvPrepared) {
                if (!sharedProjections) ForwardLayerLinear(f, attnQuant ? *attnQuant : attnInput, pre + ".attn.wkv.weight", kv,
                                tp, nullptr, attnQuant != nullptr);
                if (dumpDebug) V41DumpTensor(kv, "fl_layer" + std::to_string(layer) + "_kv_proj" + dumpSuffix);
                V41RMSNormBF16(kv, weight[pre + ".attn.kv_norm.weight"], rms_norm_eps, kv);
            }
            if (dumpDebug) V41DumpTensor(kv, "fl_layer" + std::to_string(layer) + "_kv_norm" + dumpSuffix);
            kv.Reshape({1, seqlen, headDim});

            // kv source 层：compressor 的投影按整批算，分组 / 追加按片段做
            // （rawKVAll / rawScoreAll / qIdxAll / idxWeightsAll 见上面的工作区绑定）
            if (ratio > 0 && attention.writesKV && !sharedCompressor) {
                std::string cpre = pre + ".attn.compressor";
                bool projected = false;
#ifdef USE_CUDA
                // The packed Q projections have graph-owned storage. The FP32 compressor
                // and its BF16 input remain live until their captured consumers finish.
                if (compressorInput && qkvPrepared) beforeCompressor = FastllmCudaV41CaptureFrontier();
                // Multi-row verification benefits from GEMM. Keep one-row
                // decode on GEMV, especially the compressor without a gate.
                if (executionMode == ExecutionMode::Hybrid && !tp && !f.graphActive &&
                    !dumpDebug && !V41ReferenceMathEnabled()) {
                    projected = V41PrefillProjection(attnInput, weight[cpre + ".wkv.weight"], rawKVAll) &&
                        (ratio <= 1 || V41PrefillProjection(attnInput, weight[cpre + ".wgate.weight"], rawScoreAll));
                }
                if (f.graphActive && seqlen > 1) {
                    projected = TryCudaV41CompressorProjection(attnInput, weight[cpre + ".wkv.weight"],
                        ratio > 1 ? &weight[cpre + ".wgate.weight"] : nullptr,
                        (*f.graphState->compressorWeights)[layer], rawKVAll, rawScoreAll,
                        ws->reductionBuffers[cpre + ".projection"]);
                }
#endif
                if (!projected) {
                    Data &xFloat = ws->attnInputFloat;
                    ToDataType(attnInput, xFloat, DataType::FLOAT32);
                    ForwardLayerLinear(f, xFloat, cpre + ".wkv.weight", rawKVAll, tp);
                    ToDataType(rawKVAll, DataType::FLOAT32);
                    if (ratio > 1) {
                        ForwardLayerLinear(f, xFloat, cpre + ".wgate.weight", rawScoreAll, tp);
                        ToDataType(rawScoreAll, DataType::FLOAT32);
                    }
                }
            }
            if (needIndexer) {
#ifdef USE_CUDA
                std::vector<void *> preceding;
                if (f.graphCapture && f.attentionCapture.overlapHc && f.attentionCapture.shortIndex) {
                    beforeIndexProjection = FastllmCudaV41CaptureFrontier();
                    if (f.attentionCapture.recordIndexNodes)
                        preceding = FastllmCudaV41CaptureNodes();
                }
#endif
                std::string ipre = pre + ".attn.indexer";
                // indexer 在每张卡上各算一份：它选出的候选块要供后续所有层复用，
                // 切 index head 就得对 [token, m] 的分数矩阵做 all-reduce，
                // 通信量远大于重复计算，而且两卡 top-k 必须逐位一致。
                ForwardLayerLinear(f, qQuant ? *qQuant : qNorm, ipre + ".wq_b.weight", qIdxAll,
                                tp, nullptr, qQuant != nullptr);
                qIdxAll.Reshape({1, seqlen, index_n_heads, index_head_dim});
                const auto indexWeight = ipre + ".weights_proj.weight";
                const float indexScale = (1.0f / std::sqrt((float)index_head_dim)) *
                                         (1.0f / std::sqrt((float)index_n_heads));
#ifdef USE_CUDA
                if (V41ReferenceMathEnabled() || quantizedLinearNames.count(indexWeight) ||
                    !TryCudaV41IndexWeights(attnInput, weight[indexWeight], indexScale, idxWeightsAll, ws->idxWeights))
#endif
                {
                    Data &idxWeights = ws->idxWeights;
                    ForwardLayerLinear(f, attnInput, indexWeight, idxWeights, tp);
                    ToDataType(idxWeights, DataType::FLOAT32);
                    Mul(idxWeights, indexScale, idxWeightsAll);
                }
#ifdef USE_CUDA
                if (!preceding.empty()) {
                    for (auto node : FastllmCudaV41CaptureNodes())
                        if (std::find(preceding.begin(), preceding.end(), node) == preceding.end())
                            indexProjectionNodes.push_back(node);
                }
#endif
            }
            };   // runAttentionPre
            RunForwardGraphSegment(f, runAttentionPre, kV41GraphSegmentsPerLayer * layer, true,
                [&](DeepSeekV41GraphSegmentMeta &meta) {
                    meta.qDims = q.dims;
                    meta.kvDims = kv.dims;
#ifdef USE_CUDA
                    // Later layers may replace this workspace allocation.
                    // Graph kernels retain the output address captured here.
                    auto remember = [&](Data &data, std::vector<void *> &pointers) {
                        pointers.clear();
                        if (tp) for (int device : tpDevices)
                            pointers.push_back(data.multiDeviceDatas.at(device)->cudaData);
                        else pointers.push_back(data.cudaData);
                    };
                    remember(kv, meta.kvOutputs);
                    if (ratio > 0 && attention.writesKV) {
                        remember(rawKVAll, meta.rawKVOutputs);
                        if (ratio > 1) remember(rawScoreAll, meta.rawScoreOutputs);
                    }
#endif
                    meta.qIdxDims = qIdxAll.dims;
                    meta.beforeIndexProjection = beforeIndexProjection;
                    meta.indexProjectionNodes = std::move(indexProjectionNodes);
                    meta.compressorInput = compressorInput;
                    meta.beforeCompressor = beforeCompressor;
                },
                [&](const DeepSeekV41GraphSegmentMeta &meta) {
                    if (q.dims != meta.qDims) {
                        q.Reshape(meta.qDims);
                    }
                    if (kv.dims != meta.kvDims) {
                        kv.Reshape(meta.kvDims);
                    }
#ifdef USE_CUDA
                    auto restoreOutput = [&](Data &data, const std::vector<void *> &pointers) {
                        if (pointers.empty()) return;
                        if (tp) {
                            bool moved = false;
                            for (size_t rank = 0; rank < tpDevices.size(); ++rank)
                                moved |= data.multiDeviceDatas.at(tpDevices[rank])->cudaData != pointers.at(rank);
                            if (moved) MultiCudaRunDeviceCallbacks(tpDevices, [&](int rank, int device) {
                                Data &local = *data.multiDeviceDatas.at(device);
                                if (local.cudaData != pointers[rank])
                                    FastllmCudaCopyFromDeviceToDevice(local.cudaData, pointers[rank], local.GetBytes());
                            });
                        } else if (data.cudaData != pointers[0]) {
                            FastllmCudaCopyFromDeviceToDevice(data.cudaData, pointers[0], data.GetBytes());
                        }
                    };
                    restoreOutput(kv, meta.kvOutputs);
                    restoreOutput(rawKVAll, meta.rawKVOutputs);
                    restoreOutput(rawScoreAll, meta.rawScoreOutputs);
#endif
                    if (!meta.qIdxDims.empty() && qIdxAll.dims != meta.qIdxDims) {
                        qIdxAll.Reshape(meta.qIdxDims);
                    }
                });

            ReleaseForwardPrefill(f, {&x, &qr, &qNorm, &ws->attnInputFloat, &ws->idxWeights});
            if (hybridBoundary && !cacheOnlyBoundary) {
                const int retained = 2 * window_size;
                const int skip = seqlen - retained;
                bool trimmed = false;
#ifdef USE_CUDA
                if (tp) {
                    trimmed = TryTpPrefillSuffix(tpDevices, seqlen, retained, {
                        &q, &kv, &qIdxAll, &idxWeightsAll, curHidden, &attnPre, &attnPost, &attnComb});
                } else
#endif
                {
                    auto suffix = [&](Data &d) {
                        Data tmp;
                        Split(d, 1, skip, seqlen, tmp);
                        V41Assign(d, tmp, tpDevices);
                    };
                    suffix(q); suffix(kv); suffix(qIdxAll); suffix(idxWeightsAll);
                    suffix(*curHidden); suffix(attnPre); suffix(attnPost); suffix(attnComb);
                    trimmed = true;
                }
                if (trimmed) {
                    tailSegments[0].startPos += skip;
                    tailSegments[0].seqlen = seqlen = retained;
                }
            }
            // Batch independent decode requests without changing their QK /
            // softmax / BF16-probability arithmetic or per-request KV positions.
            bool batchAttention = false;
            bool batchTransforms = false, mergedAttention = false;
#ifdef USE_CUDA
            batchAttention = !dumpDebug && (tp || (numSegments > 1 && !f.graphActive)) &&
                std::all_of(segments.begin(), segments.end(), [layer, tp](const DeepSeekV41Segment &seg) {
                    // Restored snapshots start on CPU. The ordinary attention
                    // path materializes the ring on every rank; the batched
                    // decode path assumes those replicas already exist on TP.
                    // Non-TP hybrid requests use the same descriptor kernel on
                    // their ordinary CUDA tensors and do not need replicas.
                    if (seg.seqlen != 1 || seg.startPos <= 0) return false;
                    const Data &window = seg.state->layers[layer].windowKV;
                    return !tp || window.multiDeviceData;
                });
            std::vector<FastllmCudaV41AttentionRequest> attentionRequests;
            std::vector<V41DecodeIndexTask> indexTasks;
            auto &segIndexQ = f.ws->segIndexQ;
            auto &segIndexWeight = f.ws->segIndexWeight;
            if (batchAttention) {
                std::vector<V41DecodeTransform> transforms;
                transforms.reserve(2 * numSegments);
                // A fully captured ordinary decode has fixed boundary pointers
                // and uniform Q/KV shapes across layers. Validate/build its row
                // views once per forward; only their contents change per layer.
                // Eager, capture, invalidated and speculative paths still check
                // every row. These flags never survive a forward/request batch.
                const bool reuseRows = tp && f.graphReplay && f.workerOrderedGraphReplay &&
                    f.decodeQkvViewsPrepared;
                for (int s = 0; s < numSegments; ++s) {
                    if (reuseRows) {
                        // The same borrowed rows were checked in an earlier layer.
                    } else if (single && tp) {
                        AssertInFastLLM(V41DecodeSliceView(segQ[s], q, segments[s].offset, tpDevices) &&
                                        V41DecodeSliceView(segKV[s], kv, segments[s].offset, tpDevices),
                                        "DeepSeekV41 decode row view failed.");
                    } else {
                        sliceOf(q, s, segQ[s]);
                        sliceOf(kv, s, segKV[s]);
                    }
                    if (tp) {
                        transforms.push_back({&segQ[s], nullptr, segments[s].startPos, 0, false});
                        transforms.push_back({&segKV[s], nullptr, segments[s].startPos, 1, false});
                    }
                }
                if (tp) {
                    f.decodeQkvViewsPrepared = true;
                    // These producers and consumers all use the dedicated rank
                    // stream during ordinary replay. Preserve the general handoff
                    // on source layers, where cache growth may use the caller stream.
                    batchTransforms = TryCudaV41DecodeTransforms(transforms, rope, window_size, tpDevices,
                        f.workerOrderedGraphReplay && !attention.writesKV);
                    // Independent rows can be written directly into the persistent
                    // graph boundary, avoiding an O(batch^2) chain of concatenations.
                    mergedAttention = MultiCudaCopyShardedActivation(attnOut, q, tpDevices, false);
                    if (mergedAttention && !(f.graphReplay && f.workerOrderedGraphReplay &&
                                             f.decodeOutputViewsPrepared)) {
                        for (int s = 0; s < numSegments; ++s) {
                            AssertInFastLLM(V41DecodeSliceView(segAttnOut[s], attnOut, segments[s].offset, tpDevices),
                                            "DeepSeekV41 attention output view failed.");
                        }
                        f.decodeOutputViewsPrepared = true;
                    }
                }
            }
#endif
            bool batchedCompression = false;
#ifdef USE_CUDA
            if (batchAttention && tp && ratio > 0 && attention.writesKV) {
                batchedCompression = V41CompressDecodeBatch(segments, layer, ratio, rawKVAll, rawScoreAll,
                    weight[pre + ".attn.compressor.norm.weight"], rms_norm_eps, rope, attention.computesIndex,
                    kvCacheDataType, f.preferPackedIndex,
                    [&](Data &latent, Data &keys) {
                        const std::string ipre = pre + ".attn.indexer";
                        ForwardLayerLinear(f, latent, ipre + ".wk.weight", keys, tp);
                        V41RMSNormBF16(keys, weight[ipre + ".k_norm.weight"], rms_norm_eps, keys);
                    }, tpDevices, *ws);
            }
#endif
            const bool cacheBoundary = cacheOnlyBoundary || ((v41DsparkEnabled || v41AttentionRankRuntime) &&
                                       single && f.inputSegments[0].prefillCacheOnly &&
                                       layer + 1 == decoderSwaTailLayer && !f.pipeline && !f.prefill &&
                                       !f.graphActive && !dumpDebug && executionMode == ExecutionMode::Gpu &&
                                       v41AttentionDP == 1);
            auto finishAttention = [&](int s, Data &kvRows, Data &attentionOutput) {
                const auto &seg = segments[s];
                auto &cache = (f.prefill ? f.prefill->request->layers : seg.state->layers)[layer];
                const int startPos = seg.startPos, segLen = seg.seqlen;
                Data *kvSeg = &kvRows, *attnOutSeg = &attentionOutput;
                Data kvSeg8;
                const Data *windowRows = kvSeg;
                if (quantKV) {
                    // 滑窗 KV 在两档下都用 FP8：它本来就在 FP8 网格上，改 FP4 会真的损失精度
                    V41QuantizeKV(*kvSeg, kvSeg8, 1, 32);
                    windowRows = &kvSeg8;
                }
                if (seg.spec != nullptr && seg.spec->deferWindow) {
                    // DSpark 校验：环形缓冲的写入推迟到接受长度确定之后。片段内的位置
                    // 一律从 chunkKV 读取，因此推迟写入不改变本次前向的任何结果，
                    // 也就不需要为回滚保存被覆盖的旧行。
                    if (seg.spec->windowKV.empty()) seg.spec->windowKV.resize(block_cnt);
                    V41Assign(seg.spec->windowKV[layer], *windowRows, tpDevices);
                } else {
                    V41WindowStore(*windowRows, cache.windowKV, startPos, window_size);
                }
                // V4.1 quantizes the inverse-RoPE attention output in blocks
                // of 32 before the grouped wo_a projection on every SM.
#if defined(USE_CUDA) && defined(FASTLLM_ENABLE_CUTLASS_FP8) && defined(FASTLLM_CUTLASS_FP8_ENABLE_SM120) && !defined(USE_ROCM)
                if (!prefillAttentionProjected && !cacheBoundary && (!tp || (tpAttention && segLen >= 1024)) && single && segLen >= 128 &&
                    executionMode == ExecutionMode::Hybrid && !f.graphActive && !dumpDebug && !f.pipeline &&
                    !f.prefill && !V41ReferenceMathEnabled() && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
                    quantizedLinearNames.count(pre + ".attn.wo_a.weight"))
                    packedWoA = tp ? TryTpPrefillWoA(*attnOutSeg, weight[pre + ".attn.wo_a.weight"],
                        o_groups, o_lora_rank, woAOut, rope, startPos, tpDevices) :
                        FastllmCudaHybridRotaryWoA(*attnOutSeg, weight[pre + ".attn.wo_a.weight"],
                        o_groups, o_lora_rank, woAOut, rope, startPos);
#endif
                if (!prefillAttentionProjected && !cacheBoundary && !packedWoA)
                    V41RotaryQuant(*attnOutSeg, rope, startPos, 1, true, 1, 32);
                cache.totalLen = startPos + segLen;
            };
            // ---- attention（按片段准备，decode 合并提交）----
            for (int s = 0; s < numSegments; s++) {
                const DeepSeekV41Segment &seg = segments[s];
                DeepSeekV41LayerCache &cache = (f.prefill ? f.prefill->request->layers : seg.state->layers)[layer];
                const int startPos = seg.startPos;
                const int segLen = seg.seqlen;
                const bool reservePrompt = v41AttentionRankRuntime && f.generationConfigsIn[s].prefill_chunk_remaining >= 0;
#ifdef USE_CUDA
                if (startPos == 0 || startPos < cache.totalLen) {
                    if (cache.compressedReaders) cache.compressedReaders->Invalidate();
                    if (cache.indexReaders) cache.indexReaders->Invalidate();
                }
#endif

                Data *qSeg = batchAttention ? &segQ[s] : sliceOf(q, s, segQ[s]);
                if (!batchTransforms) V41RotaryQuant(*qSeg, rope, startPos, 1, false, 0, 32);
                Data *kvSeg = batchAttention ? &segKV[s] : sliceOf(kv, s, segKV[s]);
                if (!batchTransforms) V41RotaryQuant(*kvSeg, rope, startPos, 1, false, 1, 32);

                Data prefixKV, prefixIndex;
                Data *compressedKV = nullptr;
                Data *cmpIdx = nullptr;
                if (ratio > 0) {
                    const int src = attention.kvSource;
                    DeepSeekV41LayerCache &srcCache = (f.prefill ? f.prefill->request->layers : seg.state->layers)[src];
                    if (attention.writesKV && !batchedCompression) {
                        std::string cpre = pre + ".attn.compressor";
                        Data rawKVSeg, rawScoreSeg, allKV, allScore;
                        Data *rawKV = sliceOf(rawKVAll, s, rawKVSeg);
                        Data *rawScore = ratio > 1 ? sliceOf(rawScoreAll, s, rawScoreSeg) : nullptr;
                        Data *kvAll = rawKV, *scoreAll = rawScore;
                        const int specPrevTail = cache.rawTail;
                        const int specPrevBlocks = cache.compressedBlocks;
                        if (cache.rawTail > 0) {
                            Cat(cache.rawTailKV, *rawKV, 1, allKV);
                            kvAll = &allKV;
                            if (ratio > 1) {
                                Cat(cache.rawTailScore, *rawScore, 1, allScore);
                                scoreAll = &allScore;
                            }
                        }
                        // DSpark 校验：保存压缩器的原始输入流与回滚点，接受长度确定后重建
                        if (seg.spec != nullptr && seg.spec->deferWindow) {
                            seg.spec->prevRawTail[layer] = specPrevTail;
                            seg.spec->prevBlocks[layer] = specPrevBlocks;
                            if (seg.spec->rawKV.empty()) {
                                seg.spec->rawKV.resize(block_cnt);
                                seg.spec->rawScore.resize(block_cnt);
                            }
                            V41Assign(seg.spec->rawKV[layer], *kvAll, tpDevices);
                            if (ratio > 1) {
                                V41Assign(seg.spec->rawScore[layer], *scoreAll, tpDevices);
                            }
                        }
                        const int n = kvAll->dims[1];
                        const int full = n - n % ratio;
                        const int blocks = full / ratio;
                        if (blocks > 0) {
                            Data kvPart, scorePart, latent;
                            Data *kvPartPtr = kvAll, *scorePartPtr = ratio > 1 ? scoreAll : nullptr;
                            if (full != n) {
                                Split(*kvAll, 1, 0, full, kvPart);
                                kvPartPtr = &kvPart;
                                if (ratio > 1) {
                                    Split(*scoreAll, 1, 0, full, scorePart);
                                    scorePartPtr = &scorePart;
                                }
                            }
                            V41Compress(*kvPartPtr, scorePartPtr, weight[cpre + ".norm.weight"], ratio, rms_norm_eps, latent);
                            const int blockStart = cache.compressedBlocks;
                            // indexer key 由 pre-RoPE latent 派生
                            if (attention.computesIndex) {
                                std::string ipre = pre + ".attn.indexer";
                                Data kIdx;
                                ForwardLayerLinear(f, latent, ipre + ".wk.weight", kIdx, tp);
                                V41RMSNormBF16(kIdx, weight[ipre + ".k_norm.weight"], rms_norm_eps, kIdx);
                                kIdx.Reshape({1, blocks, index_head_dim});
                                V41RotaryQuant(kIdx, rope, blockStart * ratio, ratio, false, 2, 32);
                                if (quantKV || V41UseFp4Index(cache.indexK, f.preferPackedIndex)) {
                                    Data kIdxQ;
                                    V41QuantizeKV(kIdx, kIdxQ, quantKV ? idxQuantMode : 2, idxQuantBlock);
                                    V41AppendRows(cache.indexK, kIdxQ, tpDevices, seg.verifyReserveTokens / ratio, reservePrompt);
                                } else {
                                    V41AppendRows(cache.indexK, kIdx, tpDevices, seg.verifyReserveTokens / ratio, reservePrompt);
                                }
                            }
                            V41RotaryQuant(latent, rope, blockStart * ratio, ratio, false, 3, 16);
                            if (quantKV) {
                                Data latentQ;
                                V41QuantizeKV(latent, latentQ, cmpQuantMode, cmpQuantBlock);
                                V41AppendRows(cache.compressedKV, latentQ, tpDevices, seg.verifyReserveTokens / ratio, reservePrompt);
                            } else {
                                V41AppendRows(cache.compressedKV, latent, tpDevices, seg.verifyReserveTokens / ratio, reservePrompt);
                            }
                            cache.compressedBlocks += blocks;
                        }
                        const int rem = n - full;
                        if (rem > 0) {
                            Data tailKV, tailScore;
                            Split(*kvAll, 1, full, n, tailKV);
                            V41Assign(cache.rawTailKV, tailKV, tpDevices);
                            if (ratio > 1) {
                                Split(*scoreAll, 1, full, n, tailScore);
                                V41Assign(cache.rawTailScore, tailScore, tpDevices);
                            }
                        }
                        cache.rawTail = rem;
                    }
                    const int visible = (startPos + segLen) / ratio;
                    const bool prefixOnly = f.diskLayerMajor && !attention.writesKV &&
                        srcCache.compressedBlocks > visible;
                    AssertInFastLLM(prefixOnly || srcCache.compressedBlocks == visible,
                                    "DeepSeekV41: compressed cache is out of sync at layer " + std::to_string(layer));
                    if (visible > 0) {
                        compressedKV = &srcCache.compressedKV;
                        Data *indexKeys = &srcCache.indexK;
                        if (prefixOnly) {
                            // A layer-major writer has already appended future chunks.
                            // Reader views must expose only the ordinary causal prefix.
                            auto prefix = [visible](Data &view, Data *&source) {
                                auto dims = source->dims;
                                AssertInFastLLM(dims.size() == 3 && dims[1] >= visible, "Bad disk prefill KV prefix");
                                dims[1] = visible;
                                view.FakeFrom(*source, 0);
                                view.expansionDims.clear();
                                view.Resize(dims);
                                source = &view;
                            };
                            prefix(prefixKV, compressedKV);
                            if (needIndexer) prefix(prefixIndex, indexKeys);
                        }
#ifdef USE_CUDA
                        // PP readers must not migrate a shared source cache away
                        // from its writer. Reuse device-local prefixes, appending
                        // only new rows. TP, graphs and speculation retain their
                        // own cache/rollback protocols.
                        const bool cacheReaders = tpDevices.empty() && !v41DsparkEnabled &&
                            !f.graphActive && !f.dsparkVerify && !seg.spec && segLen == 1 &&
                            qSeg->dataDevice == DataDevice::CUDA && qSeg->dataDeviceIds.size() == 1;
                        if (cacheReaders) {
                            const int device = qSeg->dataDeviceIds[0];
                            if (!srcCache.compressedReaders)
                                srcCache.compressedReaders = std::make_shared<CudaAppendOnlyRows>();
                            if (Data *local = srcCache.compressedReaders->Get(srcCache.compressedKV, device))
                                compressedKV = local;
                            if (needIndexer) {
                                if (!srcCache.indexReaders)
                                    srcCache.indexReaders = std::make_shared<CudaAppendOnlyRows>();
                                if (Data *local = srcCache.indexReaders->Get(srcCache.indexK, device))
                                    indexKeys = local;
                            }
                        } else {
                            // Includes prefill/replay and any fallback mode: an
                            // existing prefix may be rewritten before next decode.
                            if (srcCache.compressedReaders) srcCache.compressedReaders->Invalidate();
                            if (srcCache.indexReaders) srcCache.indexReaders->Invalidate();
                        }
                        // Many queries read the same compressed rows in a prompt.
                        // Stage a single writer at a time, not a whole model.
                        // Sparse decode/verification address the original mapping.
                        if (kvMemConfig.enabled && !f.graphActive && !f.dsparkVerify && !batchAttention && segLen > 32 &&
                            startPos + segLen > kvMemConfig.residentTokens) {
                            auto &rows = prefixOnly ? prefixKV : srcCache.compressedKV;
                            if (f.stagedSource != &rows || !f.kvStage || f.kvStage->dims != rows.dims) {
                                if (!f.kvStage) f.kvStage = std::make_unique<Data>();
                                V41AllocLike(*f.kvStage, rows.dataType, rows.dims, rows, tpDevices);
                                const size_t bytes = size_t(rows.dims[1]) * rows.dims[2] * rows.unitSize;
                                auto stage = [&](Data &dst, const Data &src) {
                                    AssertInFastLLM(FastllmCudaCopyFromDeviceToDeviceAsyncCurrentThread(
                                        dst.cudaData, src.cudaData, bytes), "DeepSeekV41 KVMem staging failed");
                                };
                                if (rows.multiDeviceData) {
                                    AssertInFastLLM(!tpDevices.empty() && MultiCudaRunDeviceCallbacks(tpDevices,
                                        [&](int, int d) {
                                            stage(*f.kvStage->multiDeviceDatas.at(d), *rows.multiDeviceDatas.at(d));
                                        }), "DeepSeekV41 KVMem staging requires active TP ranks");
                                } else {
                                    stage(*f.kvStage, rows);
                                }
                                f.stagedSource = prefixOnly ? nullptr : &rows;
                            }
                            compressedKV = f.kvStage.get();
                        }
#endif
                        if (needIndexer) {
                            const bool writeCandidates = layer == candidate_source_layer_id &&
                                candidate_block_size > 0 && candidate_topk_blocks > 0;
                            const bool useCandidates = segHasCandidates[s] && candidate_source_layer_id >= 0 &&
                                candidate_source_layer_id < layer;
#ifdef USE_CUDA
                            if (batchAttention) {
                                indexTasks.push_back({sliceOf(qIdxAll, s, segIndexQ[s]),
                                    sliceOf(idxWeightsAll, s, segIndexWeight[s]), indexKeys,
                                    &segCandidate[s], &segTopK[s], startPos, writeCandidates, useCandidates});
                                if (writeCandidates) segHasCandidates[s] = 1;
                                cmpIdx = &segTopK[s];
                            } else
#endif
                            {
                            Data qIdxSeg, idxWeightsSeg;
                            Data *qIdx = sliceOf(qIdxAll, s, qIdxSeg);
                            V41RotaryQuant(*qIdx, rope, startPos, 1, false, 2, 32);
                            Data *idxWeightsScaled = sliceOf(idxWeightsAll, s, idxWeightsSeg);
                            // 分数矩阵是 [token, m]，长上下文下会非常大（1M 上下文时每个 token 512 K 个候选）。
                            // 按 token 维分块调用打分 / 候选块 / top-k，把峰值显存钉在一个固定预算内。
                            const int scoreM = indexKeys->dims.size() == 3 ? indexKeys->dims[1] : 0;
                            int chunkTokens = V41IndexScoreChunk(segLen, scoreM);
                            bool partitionedIndexer = false;
#ifdef USE_CUDA
                            partitionedIndexer = !dumpDebug && TryCudaV41PrefillIndexerTp(
                                *qIdx, *idxWeightsScaled, *indexKeys, segCandidate[s], segTopK[s],
                                writeCandidates, useCandidates, ratio, startPos, indexTopK,
                                candidate_block_size, candidate_topk_blocks, tpDevices, !quantKV);
#endif
                            if (partitionedIndexer) {
                                if (writeCandidates) segHasCandidates[s] = 1;
                            } else if (chunkTokens >= segLen) {
                                Data score;
                                V41IndexerScore(*qIdx, *idxWeightsScaled, *indexKeys, ratio, startPos, score, quantKV);
                                if (dumpDebug) {
                                    V41DumpTensor(*qIdx, "fl_layer" + std::to_string(layer) + "_idxq" + dumpSuffix);
                                    V41DumpTensor(*idxWeightsScaled, "fl_layer" + std::to_string(layer) + "_idxw" + dumpSuffix);
                                    V41DumpTensor(score, "fl_layer" + std::to_string(layer) + "_score" + dumpSuffix);
                                }
                                if (writeCandidates) {
                                    V41CandidateBlocks(score, candidate_block_size, candidate_topk_blocks, ratio,
                                                       startPos, segCandidate[s]);
                                    segHasCandidates[s] = 1;
                                    if (dumpDebug) {
                                        V41DumpTensor(segCandidate[s], "fl_layer" + std::to_string(layer) + "_cand" + dumpSuffix);
                                    }
                                }
                                V41IndexerTopK(score, useCandidates ? &segCandidate[s] : nullptr, indexTopK, ratio,
                                               startPos, std::max(1, candidate_block_size), segTopK[s]);
                            } else {
                                const int numChunks = (segLen + chunkTokens - 1) / chunkTokens;
                                // 整段输出先按第一块的宽度分配好，各块直接写进对应行区间（避免逐块 Cat）
                                Data candAll, topkAll;
                                Data prevCandidate;
                                if (useCandidates) {
                                    V41Assign(prevCandidate, segCandidate[s], tpDevices);
                                }
                                for (int c = 0; c < numChunks; c++) {
                                    const int c0 = c * chunkTokens;
                                    const int c1 = std::min(segLen, c0 + chunkTokens);
                                    Data qChunk, wChunk, score, candChunk, topkChunk;
                                    Split(*qIdx, 1, c0, c1, qChunk);
                                    Split(*idxWeightsScaled, 1, c0, c1, wChunk);
                                    V41IndexerScore(qChunk, wChunk, *indexKeys, ratio, startPos + c0, score, quantKV);
                                    Data *candPtr = nullptr;
                                    if (writeCandidates) {
                                        V41CandidateBlocks(score, candidate_block_size, candidate_topk_blocks, ratio,
                                                           startPos + c0, candChunk);
                                        candPtr = &candChunk;
                                    } else if (useCandidates) {
                                        Split(prevCandidate, 1, c0, c1, candChunk);
                                        candPtr = &candChunk;
                                    }
                                    V41IndexerTopK(score, candPtr, indexTopK, ratio, startPos + c0,
                                                   std::max(1, candidate_block_size), topkChunk);
                                    if (c == 0) {
                                        if (writeCandidates) {
                                            V41AllocLike(candAll, candChunk.dataType,
                                                         {candChunk.dims[0], segLen, candChunk.dims[2]},
                                                         candChunk, tpDevices);
                                        }
                                        V41AllocLike(topkAll, topkChunk.dataType,
                                                     {topkChunk.dims[0], segLen, topkChunk.dims[2]},
                                                     topkChunk, tpDevices);
                                    }
                                    if (writeCandidates) {
                                        V41WriteRows(candAll, candChunk, c0, tpDevices);
                                    }
                                    V41WriteRows(topkAll, topkChunk, c0, tpDevices);
                                }
                                if (writeCandidates) {
                                    V41Assign(segCandidate[s], candAll, tpDevices);
                                    segHasCandidates[s] = 1;
                                }
                                V41Assign(segTopK[s], topkAll, tpDevices);
                            }
                            }
                        }
                        if (needIndexer) segHasTopK[s] = 1;
                        if (segHasTopK[s] && segTopK[s].dims.size() == 3) {
                            cmpIdx = &segTopK[s];
                        }
                    }
                }

                Data *attnOutSeg = single ? &attnOut : &segAttnOut[s];
                // 裁剪后边界之前的局部 KV 未计算，不能读取上一 chunk 的旧环形槽。
                // attention 的 startPos 只用于局部窗口寻址；RoPE、indexer 和压缩 KV
                // 的因果筛选已经按绝对位置完成。以新窗口起点 0 执行局部 attention。
                const int windowStart = seg.seqlen < inputSegments[s].seqlen ? 0 : startPos;
                if (cacheBoundary) {
                    // The next chunk needs this layer's KV, but no later layer reads its output.
                    finishAttention(s, *kvSeg, *attnOutSeg);
                    f.finishedLayer = layer;
                    return false;
                }
#ifdef USE_CUDA
                if (f.boundedPrefill && single && tpAttention && !f.graphActive && !dumpDebug && !f.dsparkVerify &&
                    (tpDevices.size() != 2 || (executionMode == ExecutionMode::Hybrid &&
                     !f.pipeline && !f.prefill && quantizedLinearNames.count(pre + ".attn.wo_a.weight")))) {
                    V41PrefillFfnConsumer early{*ws,
                                                *curHidden,
                                                *nextHidden,
                                                weight[pre + ".ffn_norm.weight"],
                                                weight[pre + ".ffn.gate.weight"],
                                                weight[pre + ".ffn.gate.bias"],
                                                weights[layer],
                                                rms_norm_eps,
                                                routed_scaling_factor,
                                                num_experts_per_tok,
                                                swiglu_limit};
                    if (layer + 1 == decoderSwaTailLayer && !inputSegments[0].prefillCacheOnly &&
                        !f.hasImageTokens && !f.pipeline && !f.prefill && (!seg.spec || !seg.spec->deferWindow))
                        early.retainedRows = window_size;
                    if (f.projectedPrefixLayer == layer) early.firstProjection = &f.projectedPrefix;
                    const bool earlyFfn = executionMode == ExecutionMode::Gpu && !f.hasImageTokens &&
                                          !f.pipeline && !f.prefill && hc_mult == 4 && gate_temp == 1.0f &&
                                          norm_topk_prob && !V41EnvFlag("FASTLLM_DSV41_DISABLE_HCPRENORM") &&
                                          !V41EnvFlag("FASTLLM_DSV41_DISABLE_CUDA_ROUTE");
                    prefillAttentionProjected = TryCudaV41PrefillAttentionStripes(
                        *qSeg, *kvSeg, windowStart ? &cache.windowKV : nullptr, compressedKV, cmpIdx,
                        weight[pre + ".attn.attn_sink"], weight[pre + ".attn.wo_a.weight"],
                        weight[pre + ".attn.wo_b.weight"], rope, window_size, windowStart, startPos,
                        softmaxScale, o_groups, o_lora_rank,
                        quantizedLinearNames.count(pre + ".attn.wo_b.weight"), tpDevices, attnProj,
                        earlyFfn ? &early : nullptr, &attnOut);
                    ffnPrepared = early.ready;
                    f.earlyExpertRows = early.producedRows;
                }
                if (batchAttention) {
                    attentionRequests.push_back({qSeg, kvSeg, windowStart > 0 ? &cache.windowKV : nullptr,
                        compressedKV, cmpIdx, attnOutSeg, windowStart});
                } else
#endif
                if (!prefillAttentionProjected) {
                V41SparseAttention(*qSeg, *kvSeg, windowStart > 0 ? &cache.windowKV : nullptr, compressedKV, cmpIdx,
                                   weight[pre + ".attn.attn_sink"], window_size, windowStart, softmaxScale, *attnOutSeg, executionMode == ExecutionMode::Hybrid);
                }
                if (dumpDebug) {
                    std::string tag = "fl_layer" + std::to_string(layer);
                    V41DumpTensor(*qSeg, tag + "_q" + dumpSuffix);
                    V41DumpTensor(*kvSeg, tag + "_kv" + dumpSuffix);
                    V41DumpTensor(*attnOutSeg, tag + "_attn_o_raw" + dumpSuffix);
                    if (compressedKV != nullptr) {
                        V41DumpTensor(*compressedKV, tag + "_ckv" + dumpSuffix);
                    }
                    if (ratio > 0 && attention.writesKV) {
                        V41DumpTensor(cache.indexK, tag + "_idxk" + dumpSuffix);
                    }
                    if (startPos > 0) {
                        V41DumpTensor(cache.windowKV, tag + "_ring" + dumpSuffix);
                    }
                }
                if (!batchAttention) finishAttention(s, *kvSeg, *attnOutSeg);
            }

#ifdef USE_CUDA
            if (batchAttention) {
                // Index selection, attention, and ring update have device-local
                // dependencies. Submit them together instead of handing the
                // same stream back to the caller between all three stages.
                bool completedTogether = false;
                std::vector<V41DecodeTransform> finishTransforms;
                std::function<void(int, int)> beforeAttention, afterAttention;
                if (tp && std::all_of(segments.begin(), segments.end(), [](const DeepSeekV41Segment &seg) {
                        return !seg.spec || !seg.spec->deferWindow;
                    })) {
                    for (int s = 0; s < numSegments; ++s) {
                        finishTransforms.push_back({&segKV[s], &(f.prefill ? f.prefill->request->layers : segments[s].state->layers)[layer].windowKV,
                                                    segments[s].startPos, 0, false});
                        finishTransforms.push_back({&segAttnOut[s], nullptr, segments[s].startPos, 1, true});
                    }
                    if (V41PrepareDecodeTransforms(finishTransforms, rope, window_size, tpDevices, afterAttention) &&
                        (indexTasks.empty() || V41PrepareDecodeIndexer(indexTasks, rope, ratio, indexTopK,
                            std::max(1, candidate_block_size), candidate_topk_blocks, tpDevices, beforeAttention))) {
                        completedTogether = MultiCudaDeepSeekV41SparseAttentionBatch(attentionRequests,
                            weight[pre + ".attn.attn_sink"], window_size, softmaxScale, tpDevices,
                            beforeAttention, afterAttention,
                            f.workerOrderedGraphReplay && !attention.writesKV);
                    }
                }
                if (!completedTogether) {
                    if (!indexTasks.empty() && !TryCudaV41DecodeIndexerBatch(indexTasks, rope, ratio, indexTopK,
                        std::max(1, candidate_block_size), candidate_topk_blocks, tpDevices)) {
                        for (const auto &r : indexTasks) {
                            V41RotaryQuant(*r.query, rope, r.startPos, 1, false, 2, 32);
                            Data score;
                            V41IndexerScore(*r.query, *r.weights, *r.keys, ratio, r.startPos, score, quantKV);
                            if (r.writeCandidates)
                                V41CandidateBlocks(score, candidate_block_size, candidate_topk_blocks,
                                                   ratio, r.startPos, *r.candidates);
                            V41IndexerTopK(score, r.useCandidates ? r.candidates : nullptr, indexTopK,
                                ratio, r.startPos, std::max(1, candidate_block_size), *r.topk);
                        }
                    }
                    // Each descriptor keeps its request's Q/KV pointers and
                    // position. Dispatch only after all candidate lists exist.
                    const bool batchedAttention = tp ?
                        MultiCudaDeepSeekV41SparseAttentionBatch(attentionRequests,
                            weight[pre + ".attn.attn_sink"], window_size, softmaxScale, tpDevices) :
                        FastllmCudaDeepSeekV41SparseAttentionBatch(attentionRequests,
                            weight[pre + ".attn.attn_sink"], window_size, softmaxScale);
                    if (!batchedAttention) {
                        for (const auto &r : attentionRequests) {
                            V41SparseAttention(*r.q, *r.chunkKV, r.ringKV, r.compressedKV, r.indices,
                                weight[pre + ".attn.attn_sink"], window_size, r.startPos, softmaxScale, *r.output, executionMode == ExecutionMode::Hybrid);
                        }
                    }
                    // Do not overwrite a ring row until attention has read it.
                    bool finished = false;
                    if (tp && std::all_of(segments.begin(), segments.end(), [](const DeepSeekV41Segment &seg) {
                            return !seg.spec || !seg.spec->deferWindow;
                        })) {
                        std::vector<V41DecodeTransform> transforms;
                        for (int s = 0; s < numSegments; ++s) {
                            transforms.push_back({&segKV[s], &(f.prefill ? f.prefill->request->layers : segments[s].state->layers)[layer].windowKV,
                                                  segments[s].startPos, 0, false});
                            transforms.push_back({&segAttnOut[s], nullptr, segments[s].startPos, 1, true});
                        }
                        finished = TryCudaV41DecodeTransforms(transforms, rope, window_size, tpDevices);
                    }
                    if (!finished) for (int s = 0; s < numSegments; ++s)
                        finishAttention(s, segKV[s], segAttnOut[s]);
                }
                for (int s = 0; s < numSegments; ++s) {
                    (f.prefill ? f.prefill->request->layers : segments[s].state->layers)[layer].totalLen = segments[s].startPos + 1;
                }
            }
#endif
            ReleaseForwardPrefill(f, {&q, &kv, &attnInput, &rawKVAll, &rawScoreAll, &qIdxAll, &idxWeightsAll});
            for (int s = 0; s < numSegments; s++) ReleaseForwardPrefill(f, {&segQ[s], &segKV[s]});
            attnOutAll = (single || mergedAttention) ? &attnOut : catSegments(segAttnOut, catTmp);
            if (f.graphActive && !single && !mergedAttention) {
                // The concatenation temporaries belong to this forward only.
                // A graph must read the persistent boundary buffer instead.
#ifdef USE_CUDA
                if (tp && attnOutAll->IsTensorParallelSharded()) {
                    AssertInFastLLM(MultiCudaCopyShardedActivation(attnOut, *attnOutAll, tpDevices),
                                    "V4.1 graph attention boundary copy failed.");
                } else
#endif
                {
                    V41Assign(attnOut, *attnOutAll, tpDevices);
                }
                attnOutAll = &attnOut;
            }
            } // local/world attention computation
            // 【CUDA Graph 的 post 段】wo_a 到共享专家之间同样与 token 位置无关。
            // MergeMOEBlock（可能在 CPU / NUMA 上）与其后的 hc 残差留在段外。
            moeWeights = weights[layer];
            hasSharedExpertOut = false;
            auto sharedGateupIt = weight.weight.find(pre + ".ffn.shared_experts.gateup.weight");
            auto sharedDownIt = weight.weight.find(pre + ".ffn.shared_experts.w2.weight");
            // Keep the shared expert on CUDA in TP as well. Mixing its FP16
            // weights with the routed NVFP4 experts disables the NUMA fast path.
            if (GetCudaSharedExpert() && !V41ReferenceMathEnabled() &&
                sharedGateupIt != weight.weight.end() &&
                sharedDownIt != weight.weight.end() && !sharedGateupIt->second.isDiskWeight &&
                !sharedDownIt->second.isDiskWeight) {
                moeWeights[0] = moeWeights[1] = nullptr;
                hasSharedExpertOut = true;
            }
            ffnDims.clear();
            auto runAttentionPost = [&]() {
            if (!distributedAttention && !prefillAttentionProjected) {
            if (tpAttention) {
                // wo_a 按 head 组切（与 q 的分片一致），wo_b 按列切；
                // wo_b 的输入是分片的，MultiCudaLinearOp 会自动走 column + all-reduce。
                weight[pre + ".attn.wo_a.weight"].tpLinearType = TP_LINEAR_ROW;
                weight[pre + ".attn.wo_b.weight"].tpLinearType = TP_LINEAR_COLUMN;
            }
            bool referenceWoA = packedWoA;
#ifdef USE_CUDA
            if (V41ReferenceMathEnabled() && !attnOutAll->multiDeviceData) {
                ToDataType(weight[pre+".attn.wo_a.weight"], DataType::BFLOAT16);
                auto originalDims = attnOutAll->dims;
                attnOutAll->Reshape({1,seqlen,num_attention_heads*headDim});
                referenceWoA = FastllmCudaV41ReferenceLinear(*attnOutAll,weight[pre+".attn.wo_a.weight"],woAOut,o_groups,true);
                attnOutAll->Reshape(originalDims);
            }
#endif
#ifdef USE_CUDA
            if (!referenceWoA && !tp && !V41ReferenceMathEnabled())
                referenceWoA = TryCudaV41AttentionOutputA(*attnOutAll, weight[pre + ".attn.wo_a.weight"],
                    o_groups, o_lora_rank, quantizedLinearNames.count(pre + ".attn.wo_a.weight") &&
                    !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT"), woAOut);
#endif
            if (!referenceWoA) DeepSeekV4WoA(*attnOutAll, weight[pre + ".attn.wo_a.weight"], o_groups, o_lora_rank, woAOut);
            ReleaseForwardPrefill(f, {&attnOut, &catTmp[0], &catTmp[1]});
            for (Data &part : segAttnOut) ReleaseForwardPrefill(f, {&part});
            // 切分时 woAOut 是分片的，MultiCudaLinearOp 自动走 column + all-reduce；
            // 不切分时 woAOut 是复制的，必须显式要求复制布局，否则会退回单卡 CUDA
            // 读到已经失效的 root。
            ForwardLayerLinear(f, woAOut, pre + ".attn.wo_b.weight", attnProj, tp && !tpAttention);

            if (dumpDebug) {
                V41DumpTensor(woAOut, "fl_layer" + std::to_string(layer) + "_woa" + dumpSuffix);
                V41DumpTensor(attnInput, "fl_layer" + std::to_string(layer) + "_attn_in" + dumpSuffix);
                V41DumpTensor(*attnOutAll, "fl_layer" + std::to_string(layer) + "_attn_o" + dumpSuffix);
                V41DumpTensor(attnProj, "fl_layer" + std::to_string(layer) + "_attn" + dumpSuffix);
                if (segTopK[0].dims.size() == 3) {
                    V41DumpTensor(segTopK[0], "fl_layer" + std::to_string(layer) + "_topk" + dumpSuffix);
                }
            }
            } // output projection (or collected complete DP output)
            if (v41AttentionRankRuntime) return;
#ifdef USE_CUDA
            if (ws->ownerPrefill) {
                if (ws->ownerFfnLocal && !hasSharedExpertOut) f.attentionParallel->GatherFfn(f);
                ffnDims = {1, seqlen, dim};
                ws->ffnInputQuantizedReady = false;
                return; // Owner workers already produced the normalized FFN rows.
            }
#endif
            // Keep upstream single-token hybrid quantization as well as the
            // GPU verification fusion. The router/host experts retain BF16 input.
            const bool quantizeGpuFfn = executionMode == ExecutionMode::Gpu && tp &&
                seqlen >= 1 && seqlen <= 8;
            const bool quantizeSharedFfn = (tp || (executionMode == ExecutionMode::Hybrid && GetCudaSharedExpert())) &&
                seqlen == 1 && !f.dsparkVerify;
            bool wideDpVerify = false;
#ifdef USE_CUDA
            wideDpVerify = f.graphActive && f.dsparkVerify &&
                executionMode == ExecutionMode::Gpu && tp && dim == 5120 && seqlen > 8 &&
                seqlen <= kV41Sm120SharedExpertRows && CudaV41DistributedVerify(tpDevices, v41AttentionDP) &&
                !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT");
#endif
            const bool quantizeFfn = ((single && (quantizeGpuFfn || quantizeSharedFfn)) || wideDpVerify) &&
                quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") &&
                quantizedLinearNames.count(pre + ".ffn.shared_experts.w1.weight");
            ws->ffnInputQuantizedReady = false;
            bool fusedPost = false, normReady = false;
#ifdef USE_CUDA
            if (executionMode == ExecutionMode::Hybrid && single && seqlen >= 4096 &&
                !ffnPrepared && !quantizeFfn && !f.graphActive && !dumpDebug && !V41ReferenceMathEnabled()) {
                normReady = HybridPrefillPostNorm(f.tpDevices, attnProj, nullptr, *curHidden,
                    attnPre, attnPost, attnComb, weight[pre + ".ffn_norm.weight"], rms_norm_eps,
                    *nextHidden, ffnInput);
            }
            if (f.graphActive && seqlen > 0 && (seqlen <= 8 || wideDpVerify) && !dumpDebug) {
                fusedPost = TryCudaV41HcPostMixPreNorm(attnProj, *curHidden, attnPre, attnPost, attnComb,
                    weight[pre + ".hc_ffn_fn"], weight[pre + ".hc_ffn_scale"],
                    weight[pre + ".hc_ffn_base"], weight[pre + ".ffn_norm.weight"],
                    hc_mult, hc_sinkhorn_iters, hc_eps, rms_norm_eps,
                    *nextHidden, ffnPre, ffnPost, ffnComb, ffnInput,
                    quantizeFfn ? &ws->ffnInputQuantized : nullptr, seqlen);
                ws->ffnInputQuantizedReady = fusedPost && quantizeFfn;
            }
#endif
            if (!fusedPost && !ffnPrepared && !normReady) V41HcPost(attnProj, *curHidden, attnPost, attnComb, *nextHidden);
            std::swap(curHidden, nextHidden);
            ReleaseForwardPrefill(f, {&woAOut, &attnProj, &attnPost, &attnComb});
            if (dumpDebug) {
                V41DumpTensor(*curHidden, "fl_layer" + std::to_string(layer) + "_hidden_attn" + dumpSuffix);
            }

            // ---- FFN (MoE)：整批 ----
            if (ffnPrepared || normReady)
                V41HcMix(*curHidden, weight[pre + ".hc_ffn_fn"], weight[pre + ".hc_ffn_scale"],
                         weight[pre + ".hc_ffn_base"], hc_mult, hc_sinkhorn_iters, hc_eps, rms_norm_eps, ffnPre,
                         ffnPost, ffnComb);
            else if (!fusedPost)
                ws->ffnInputQuantizedReady = V41HcMixPreNorm(
                    *curHidden, attnPre, weight[pre + ".hc_ffn_fn"], weight[pre + ".hc_ffn_scale"],
                    weight[pre + ".hc_ffn_base"], weight[pre + ".ffn_norm.weight"], hc_mult, hc_sinkhorn_iters,
                    hc_eps, rms_norm_eps, ffnPre, ffnPost, ffnComb, x, ffnInput,
                    quantizeFfn ? &ws->ffnInputQuantized : nullptr, f.graphActive);
            if (ws->ffnInputQuantizedReady) ws->ffnInputQuantized.Reshape({seqlen, dim});
            ffnDims = ffnInput.dims;
            ffnInput.Reshape({seqlen, dim});
            };   // runAttentionPost
            RunForwardGraphSegment(f, runAttentionPost, kV41GraphSegmentsPerLayer * layer + 1, true,
                [&](DeepSeekV41GraphSegmentMeta &meta) {
                    meta.ffnDims = ffnDims;
                    meta.ffnInputDims = ffnInput.dims;
                    meta.ffnInputQuantizedReady = ws->ffnInputQuantizedReady;
                    meta.swapHidden = !v41AttentionRankRuntime;
                },
                [&](const DeepSeekV41GraphSegmentMeta &meta) {
                    if (v41AttentionRankRuntime) return;
                    ffnDims = meta.ffnDims;
                    ws->ffnInputQuantizedReady = meta.ffnInputQuantizedReady;
                    if (ws->ffnInputQuantizedReady)
                        ws->ffnInputQuantized.Reshape(meta.ffnInputDims);
                    if (ffnInput.dims != meta.ffnInputDims) {
                        ffnInput.Reshape(meta.ffnInputDims);
                    }
                    if (meta.swapHidden) {
                        std::swap(curHidden, nextHidden);
                    }
                });

#ifdef USE_CUDA
            if (v41AttentionRankRuntime) {
                const auto &layout = v41AttentionRankRuntime->Layout();
                if (layout.attentionTP > 1) {
                    Data &sum = ws->reductionBuffers["attention_tp"];
                    const DataType type = attnProj.dataType;
                    ToDataType(attnProj, sum, FLOAT32);
                    v41AttentionRankRuntime->AllReduce(layout.attention[layout.AttentionOwner(v41AttentionRank)],
                        v41AttentionRank, sum.cudaData, sum.Count(0), parallel::ScalarType::Float32);
                    ToDataType(sum, attnProj, type);
                }
            }
#endif
        return ffnPrepared;
    }

    void DeepSeekV41Model::RouteForwardLayer(ForwardWorkspace &f, int layer, bool ffnPrepared) {
        auto &ffnInput = f.ws->ffnInput;
        auto &expertIndex = f.ws->expertIndex;
        auto &expertScore = f.ws->expertScore;
        auto runRoute = [&]() {
            if (ffnPrepared) return;
            // 路由：sqrt(softplus(logits / gate_temp))，bias 只参与选择
            const std::string gpre = "layers." + std::to_string(layer) + ".ffn.gate";
            Data &xFloat = f.ws->gateInput;
            Data &logits = f.ws->gateLogits;
#ifdef USE_CUDA
            const bool cudaRoute = !f.hasImageTokens && !V41ReferenceMathEnabled() &&
                !V41EnvFlag("FASTLLM_DSV41_DISABLE_CUDA_ROUTE");
            auto select = [&] {
                return cudaRoute && TryCudaV41RouterSelect(ffnInput, weight[gpre + ".weight"], weight[gpre + ".bias"],
                    gate_temp, routed_scaling_factor, num_experts_per_tok, norm_topk_prob, logits, expertIndex, expertScore,
                    (v41AttentionDP == 8 || (executionMode == ExecutionMode::Hybrid && f.tp && f.tpDevices.size() == 2)) &&
                    !f.graphActive && !f.dumpDebug ? &xFloat : nullptr,
                    f.ws->ownerFfnLocal ? &f.tpDevices : nullptr);
            };
            if (select()) return;
            if (f.ws->ownerFfnLocal) {
                f.attentionParallel->GatherFfn(f);
                if (select()) return;
            }
#endif
            bool scoresReady = false;
#ifdef USE_CUDA
            if (cudaRoute)
                scoresReady = TryCudaV41RouterScores(ffnInput, weight[gpre + ".weight"], gate_temp, logits);
#endif
            if (!scoresReady) {
#ifdef USE_CUDA
                if (!(cudaRoute && executionMode == ExecutionMode::Hybrid && !f.graphActive && !f.dumpDebug &&
                      !f.tp && V41PrefillProjection(ffnInput, weight[gpre + ".weight"], logits)))
#endif
                {
                    ToDataType(ffnInput, xFloat, DataType::FLOAT32);
                    ForwardLayerLinear(f, xFloat, gpre + ".weight", logits, f.tp);
                    ToDataType(logits, DataType::FLOAT32);
                }
                if (std::fabs(gate_temp - 1.0f) > 1e-6f) {
                    Mul(logits, 1.0f / gate_temp, logits);
                }
            }
            Data &gateBias = weight[gpre + ".bias"];
            // 图像 token 使用 bias_vl 做专家选择（只影响 prefill，走 CPU 参考路径）
            Data *gateBiasVl = nullptr;
            if (f.hasImageTokens) {
                auto vlIt = weight.weight.find(gpre + ".bias_vl");
                AssertInFastLLM(vlIt != weight.weight.end(),
                                "DeepSeekV41: " + gpre + ".bias_vl is required for image tokens.");
                gateBiasVl = &vlIt->second;
                gateBiasVl->ToDevice(DataDevice::CPU);
            }
            bool routed = false;
#ifdef USE_CUDA
            if (cudaRoute &&
                (logits.dataDevice == DataDevice::CUDA || (f.tp && logits.multiDeviceData)) &&
                (scoresReady || V41RouteScoreTransformTp(logits, 2, f.tpDevices))) {
                gateBias.ToDevice(DataDevice::CUDA);
                SelectExpert(logits, expertIndex, expertScore, num_experts_per_tok, true,
                             routed_scaling_factor, &gateBias);
                routed = true;
            }
#endif
            if (!routed) {
                // 图像 token 走 CPU 参考路由。复制布局下 logits 的 root 只有形状信息，
                // 直接 ToDevice(CPU) 会读到失效指针，必须从卡上副本拷出来。
                Data cpuLogits;
                const Data *logitsCpu = &logits;
                if (f.tp && logits.multiDeviceData && logits.IsTensorParallelReplicated()) {
                    V41ReplicaToCpu(cpuLogits, logits, f.tpDevices);
                    logitsCpu = &cpuLogits;
                } else {
                    logits.ToDevice(DataDevice::CPU);
                }
                // Text graphs capture the gate bias by address. Image routing
                // must read a copy, not move the weight out of those graphs.
                Data cpuBias;
                V41ReplicaToCpu(cpuBias, gateBias, f.tpDevices);
                const float *raw = (const float*)logitsCpu->cpuData;
                const float *bias = (const float*)cpuBias.cpuData;
                std::vector<int> indices((uint64_t)f.seqlen * num_experts_per_tok);
                std::vector<float> scores((uint64_t)f.seqlen * num_experts_per_tok);
                std::vector<float> original(num_experts), select(num_experts);
                for (int t = 0; t < f.seqlen; t++) {
                    const float *tokenBias = (gateBiasVl != nullptr && (*f.imageMask)[t] != 0) ?
                                             (const float*)gateBiasVl->cpuData : bias;
                    for (int e = 0; e < num_experts; e++) {
                        const float value = raw[(uint64_t)t * num_experts + e];
                        original[e] = V41ReferenceMathEnabled()
                            ? V41CPUMath().Sqrt(value > 20.0f ? value : V41CPUMath().Log1p(V41CPUMath().Exp(value)))
                            : std::sqrt(V41Softplus(value));
                        select[e] = original[e] + tokenBias[e];
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < num_experts_per_tok; k++) {
                        int best = 0;
                        for (int e = 1; e < num_experts; e++) {
                            if (select[e] > select[best]) {
                                best = e;
                            }
                        }
                        indices[(uint64_t)t * num_experts_per_tok + k] = best;
                        scores[(uint64_t)t * num_experts_per_tok + k] = original[best];
                        sum += original[best];
                        select[best] = -std::numeric_limits<float>::infinity();
                    }
                    if (V41ReferenceMathEnabled()) {
                        sum = V41ReferenceSum(num_experts_per_tok, [&](size_t k) {
                            return scores[(uint64_t)t * num_experts_per_tok + k];
                        });
                    }
                    for (int k = 0; k < num_experts_per_tok; k++) {
                        float &v = scores[(uint64_t)t * num_experts_per_tok + k];
                        if (norm_topk_prob && num_experts_per_tok > 1) {
                            v /= (sum + 1e-20f);
                        }
                        v *= routed_scaling_factor;
                    }
                }
                Data idxData(DataType::INT32, {f.seqlen, num_experts_per_tok});
                idxData.Allocate();
                memcpy(idxData.cpuData, indices.data(), indices.size() * sizeof(int));
#ifdef USE_CUDA
                // 之前几层可能把它们做成了复制布局，CopyFrom 只会写 root，
                // 留下的旧副本会被后面的 multicuda 算子当成有效数据。
                V41ResetMultiDevice(expertIndex);
                V41ResetMultiDevice(expertScore);
#endif
                expertIndex.CopyFrom(idxData);
                expertScore.CopyFrom(Data(DataType::FLOAT32, {f.seqlen, num_experts_per_tok}, scores));
            }
        };
        // Image-dependent routing keeps its existing eager fallback.
        RunForwardGraphSegment(f, runRoute, kV41GraphSegmentsPerLayer * layer + 2, f.cudaRouteCapturable,
            [&](DeepSeekV41GraphSegmentMeta &meta) {
                meta.expertIndexDims = expertIndex.dims;
                meta.expertScoreDims = expertScore.dims;
            },
            [&](const DeepSeekV41GraphSegmentMeta &meta) {
                if (expertIndex.dims != meta.expertIndexDims) {
                    expertIndex.Reshape(meta.expertIndexDims);
                }
                if (expertScore.dims != meta.expertScoreDims) {
                    expertScore.Reshape(meta.expertScoreDims);
                }
            });
    }

    void DeepSeekV41Model::EndForwardLayer(ForwardWorkspace &f, int layer) {
#ifdef USE_CUDA
        if (f.ws->ownerPrefill) {
            f.attentionParallel->FinishOwnerLayer(f, layer);
            f.ws->ownerPrefill = false;
            f.ws->ownerFfnLocal = false;
            return;
        }
#endif
        auto &inputSegments = f.inputSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
        auto &tpDevices = f.tpDevices;
        auto &ws = f.ws;
        auto &curHidden = f.curHidden;
        auto &nextHidden = f.nextHidden;
        auto &dumpDebug = f.dumpDebug;
        auto &dumpSuffix = f.dumpSuffix;
        auto &preMixPtr = f.preMixPtr;
        auto &ffnDims = f.ffnDims;
        auto &combineFfnPostDispatch = f.combineFfnPostDispatch;
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
        auto &ffnPre = ws->ffnPre;
        auto &ffnPost = ws->ffnPost;
        auto &ffnComb = ws->ffnComb;
        auto &ffnInput = ws->ffnInput;
        auto &ffnOut = executionMode == ExecutionMode::Hybrid && f.tp &&
            V41DeviceSpecUsesType(SelectMoeDeviceForLayer(layer), "multicuda")
            ? ws->residentFfnOut : ws->ffnOut;
        auto &expertIndex = ws->expertIndex;
        auto &expertScore = ws->expertScore;
        auto &sharedExpertOut = ws->sharedExpertOut;

            // Start the next layer's bounded reads before HcPost/attention.
            // Pipelined PP owns concurrent workspaces; retain its own ordering.
            if (layer + 1 < block_cnt && !f.diskLayerMajor && !f.tp && !f.prefill && this->deviceMap.size() == 1)
                PrefetchDiskMoeV41(weights[layer + 1], f.boundedPrefill && layer + 1 >= decoderSwaTailLayer
                    ? std::min(f.seqlen, window_size) : f.seqlen);

            // HcPost uses residual's shape and input's element count. Keep the
            // CPU MoE output flat so next layer's MergeMOEBlock does not discard
            // its replicas solely because [tokens, dim] became [1, tokens, dim].
            // The joint callback refreshes these buffers before every AddTo.
            const bool retainCpuMoeReplicas = combineFfnPostDispatch &&
                ffnOut.dataDevice == DataDevice::CPU && ffnOut.cpuData != nullptr;
            if (!retainCpuMoeReplicas) ffnOut.Reshape(ffnDims);
            if (dumpDebug) {
                V41DumpTensor(ffnInput, "fl_layer" + std::to_string(layer) + "_ffn_in" + dumpSuffix);
                V41DumpTensor(ffnOut, "fl_layer" + std::to_string(layer) + "_ffn" + dumpSuffix);
                V41DumpTensor(expertIndex, "fl_layer" + std::to_string(layer) + "_expert_idx" + dumpSuffix);
                V41DumpTensor(expertScore, "fl_layer" + std::to_string(layer) + "_expert_score" + dumpSuffix);
                V41DumpTensor(ffnPre, "fl_layer" + std::to_string(layer) + "_ffn_pre" + dumpSuffix);
                V41DumpTensor(ffnPost, "fl_layer" + std::to_string(layer) + "_ffn_post" + dumpSuffix);
                V41DumpTensor(ffnComb, "fl_layer" + std::to_string(layer) + "_ffn_comb" + dumpSuffix);
            }
            bool ffnPostDone = false;
#ifdef USE_CUDA
            if (combineFfnPostDispatch) {
                const int next = layer + 1;
                if (executionMode == ExecutionMode::Hybrid && f.single && f.boundedPrefill &&
                    !f.diskLayerMajor && !f.boundedTailPrepared && f.seqlen >= 4096 && next < decoderSwaTailLayer &&
                    !f.pipeline && !f.graphActive && !dumpDebug && !f.hasImageTokens &&
                    deviceMap.size() == 1 && !V41ReferenceMathEnabled() &&
                    std::find(engram_layer_ids.begin(), engram_layer_ids.end(), next) == engram_layer_ids.end()) {
                    ffnPostDone = HybridPrefillPostNorm(f.tpDevices, ffnOut, &sharedExpertOut,
                        *curHidden, ffnPre, ffnPost, ffnComb,
                        weight["layers." + std::to_string(next) + ".attn_norm.weight"],
                        rms_norm_eps, *nextHidden, ws->attnInput);
                    if (ffnPostDone) f.readyPrefillInputLayer = next;
                }
                if (!ffnPostDone) ffnPostDone = f.tp ? MultiCudaDeepSeekV41AddHcPost(
                    ffnOut, sharedExpertOut, *curHidden, ffnPost, ffnComb, *nextHidden) :
                    FastllmCudaDeepSeekV41MoeHcPost(
                        ffnOut, sharedExpertOut, *curHidden, ffnPost, ffnComb, *nextHidden);
                if (!ffnPostDone) {
                    if (ffnOut.dataDevice == DataDevice::CPU && ffnOut.cpuData != nullptr) {
                        // Rejection occurs before AddTo. Rebuild the old view
                        // and upload fresh data before using the separate operators.
                        V41ResetMultiDevice(ffnOut);
                        ffnOut.Reshape(ffnDims);
                        PrepareMultiCudaReplicatedData(ffnOut, tpDevices, true);
                    }
                    if (ffnOut.dataType == DataType::FLOAT32 &&
                        sharedExpertOut.dataType != DataType::FLOAT32) {
                        Data &sharedFloat = ws->reductionBuffers["moe_shared_sum"];
                        Data &rounded = ws->reductionBuffers["moe_rounded_sum"];
                        ToDataType(sharedExpertOut, sharedFloat, DataType::FLOAT32);
                        AddTo(ffnOut, sharedFloat);
                        ToDataType(ffnOut, rounded, ffnInput.dataType);
                        rounded.Reshape(ffnDims);
                        V41HcPost(rounded, *curHidden, ffnPost, ffnComb, *nextHidden);
                        ffnPostDone = true;
                    } else {
                        AddTo(ffnOut, sharedExpertOut);
                    }
                }
            }
#endif
            if (!ffnPostDone) V41HcPost(ffnOut, *curHidden, ffnPost, ffnComb, *nextHidden);
            std::swap(curHidden, nextHidden);
            preMixPtr = &ffnPre;
            ReleaseForwardPrefill(f, {&ffnInput, &ffnOut, &ffnPost, &ffnComb, &ws->sharedExpertOut, nextHidden});
            if (dumpDebug) {
                V41DumpTensor(*curHidden, "fl_layer" + std::to_string(layer) + dumpSuffix);
            }
    }
    std::vector<int> DeepSeekV41Model::FinishForward(ForwardWorkspace &f) {
        auto &inputSegments = f.inputSegments;
        auto &generationConfigsIn = f.generationConfigsIn;
        auto &lastTokens = f.lastTokens;
        auto &retLogits = f.retLogits;
        auto &samplingPastKeyValues = f.samplingPastKeyValues;
        auto &numSegments = f.numSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
        auto &single = f.single;
        auto &dsparkVerify = f.dsparkVerify;
        auto &seqlen = f.seqlen;
        auto &tp = f.tp;
        auto &moeStep = f.moeStep;
        auto &curHidden = f.curHidden;
        auto &preMixPtr = f.preMixPtr;
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphReplay = f.graphReplay;
        auto &graphCapture = f.graphCapture;
        auto &graphPoolOpen = f.graphPoolOpen;
#endif
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
        auto catSegments = [&](std::vector<Data> &parts, Data *tmp) -> Data* {
            Data *acc = &parts[0];
            int t = 0;
            for (size_t i = 1; i < parts.size(); i++) {
                Cat(*acc, parts[i], 1, tmp[t]);
                acc = &tmp[t];
                t ^= 1;
            }
            return acc;
        };
#if defined(USE_CUDA) && defined(USE_NUMAS) && !defined(USE_ROCM)
        auto isPlainGreedyOverlappable = [&]() {
            if (dsparkVerify || f.pipeline || !f.fullGraphLogits || !single || tp ||
                executionMode != ExecutionMode::Hybrid || numSegments != 1 || retLogits != nullptr ||
                generationConfigsIn.size() != 1 || ShouldPrintLogits()) {
                return false;
            }
            const GenerationConfig cfg = DsparkSamplingConfig(generationConfigsIn[0]);
            return cfg.IsSimpleGreedy() && cfg.output_token_least <= 0 && !cfg.output_logits &&
                !cfg.tool_call_name_constraint_enabled && !cfg.tool_call_parameter_name_constraint_enabled &&
                f.fullGraphLogits->dataDevice == DataDevice::CUDA &&
                f.fullGraphLogits->dataType == DataType::FLOAT32 &&
                !f.fullGraphLogits->multiDeviceData &&
                !f.fullGraphLogits->dims.empty() &&
                f.fullGraphLogits->Count(0) == (uint64_t)f.fullGraphLogits->dims.back();
        };
        const bool deferPlainTop1Moe = moeStep && isPlainGreedyOverlappable();
        const bool deferTop1Moe = (moeStep && dsparkVerify && !f.pipeline &&
            f.fullGraphLogits && single && !tp && executionMode == ExecutionMode::Hybrid) ||
            deferPlainTop1Moe;
#else
        const bool deferPlainTop1Moe = false;
        const bool deferTop1Moe = false;
#endif
        auto finishMoe = [&] {
            if (moeStep) {
                moeStep->Finish();
                moeStep.reset();
            }
        };
#ifdef USE_CUDA
        // Both greedy paths share one model-owned readback protected by the
        // graph lock. Unlocked, multi-device and oversized results use the
        // ordinary blocking sampler.
        auto readTop1 = [&](Data &topk, int rows, int *ids) {
            constexpr size_t capacity = 64 * 2 * sizeof(float);
            if (!f.graphLock.owns_lock() || tp || !single || f.pipeline || !ids ||
                topk.dataDevice != CUDA || !topk.cudaData || topk.dataType != FLOAT32 ||
                topk.dims.empty() || topk.dims.back() <= 0 || rows < 1 ||
                topk.Count(0) != uint64_t(rows) * topk.dims.back() || topk.GetBytes() > capacity)
                return false;
            const int device = FastllmCudaGetDevice();
            if (device < 0 || (v41VerifyTop1Done && v41VerifyTop1Device != device)) return false;
            if (!v41VerifyTop1Pinned)
                v41VerifyTop1Pinned = static_cast<float *>(FastllmCudaTryHostMalloc(capacity));
            if (!v41VerifyTop1Pinned) return false;
            if (!v41VerifyTop1Done) {
                v41VerifyTop1Done = FastllmCudaEventCreate();
                if (!v41VerifyTop1Done) return false;
                v41VerifyTop1Device = device;
            }
            if (!FastllmCudaCopyFromDeviceToHostAsyncCurrentThread(
                    v41VerifyTop1Pinned, topk.cudaData, topk.GetBytes())) return false;
            FastllmCudaEventRecordCurrentThread(v41VerifyTop1Done);
            // Submit admissions while the device is finishing the target head.
            try {
                finishMoe();
            } catch (...) {
                FastllmCudaEventSynchronize(v41VerifyTop1Done);
                throw;
            }
            FastllmCudaEventSynchronize(v41VerifyTop1Done);
            for (int row = 0; row < rows; ++row)
                ids[row] = int(v41VerifyTop1Pinned[size_t(row) * topk.dims.back()] + 1e-3f);
            return true;
        };
#endif
        if (moeStep && f.pipeline) {
            f.pipeline->step = std::make_unique<HybridMoeDecodeStep>(std::move(*moeStep));
            moeStep.reset();
        } else if (!deferTop1Moe) {
            finishMoe();
        }
#ifdef USE_CUDA
        if (f.prefill && !f.prefill->sampleOutput) {
            auto &payload = *f.prefill->payload;
            AssertInFastLLM(curHidden->dataType == BFLOAT16 && preMixPtr->dataType == FLOAT32,
                "DeepSeek hybrid PP payload dtype mismatch.");
            curHidden->ToDevice(CUDA);
            preMixPtr->ToDevice(CUDA);
            payload.Resize({1, seqlen, hc_mult * (embed_dim + 2)});
            FastllmCudaCopyFromDeviceToDevice(payload.cudaData, curHidden->cudaData, curHidden->GetBytes());
            FastllmCudaCopyFromDeviceToDevice((uint8_t*)payload.cudaData + curHidden->GetBytes(),
                preMixPtr->cudaData, preMixPtr->GetBytes());
            for (const auto &seg : inputSegments) {
                seg.state->totalLen += seg.seqlen;
                for (auto &rank : seg.state->attentionRanks) if (rank) rank->totalLen = seg.state->totalLen;
            }
            return std::vector<int>{-1};
        }
#endif
        if (inputSegments[0].prefillCacheOnly) {
            // The last chunk rebuilds all late SWA windows in bounded replay.
            // No intermediate logits are consumed by the scheduler.
            for (const auto &seg : inputSegments) {
                seg.state->totalLen += seg.seqlen;
                for (auto &rank : seg.state->attentionRanks) if (rank) rank->totalLen = seg.state->totalLen;
            }
            return std::vector<int>(numSegments, -1);
        }
#ifdef USE_CUDA
        FinishForwardGraphs(f);
        if (f.attentionParallel) f.attentionParallel->FinishGraphs(f);
        if (f.pipeline && f.pipeline->endLayer < block_cnt) {
            // Graph-owned operands remain valid after this ForwardWorkspace.
            // A disabled graph retains its workspace for the same ownership rule.
            AssertInFastLLM(f.ws != &f.localWorkspace && f.graphState,
                            "PP decode requires persistent stage workspace");
            f.pipeline->hidden.FakeFrom(*curHidden, 0);
            f.pipeline->hidden.Resize(curHidden->dims);
            f.pipeline->pre.FakeFrom(*preMixPtr, 0);
            f.pipeline->pre.Resize(preMixPtr->dims);
            if (!graphState->stageReady) graphState->stageReady = FastllmCudaEventCreate();
            f.pipeline->ready = graphState->stageReady;
            FastllmCudaEventRecordCurrentThread(f.pipeline->ready);
            return {-1};
        }
#endif

        // ---- DSpark 校验片段：计算每个位置的目标 logits ----
        // Greedy uses argmax; sampling uses the same target filtering as
        // LLMSamplingBlock and the shared Qwen chain-rejection implementation.
        if (dsparkVerify) {
            Data allHidden, normed, allLogits, topk;
            Data *verifyLogits = &allLogits;
#ifdef USE_CUDA
            if (f.fullGraphLogits) {
                verifyLogits = f.fullGraphLogits;
            } else
#endif
            {
                V41HcApplyPre(*curHidden, *preMixPtr, allHidden);
                RMSNorm(allHidden, weight["norm.weight"], rms_norm_eps, normed);
                DsparkProjectHead(normed, allLogits);
                ToDataType(allLogits, DataType::FLOAT32);
            }
            // Padding is a suffix of independent graph-only requests. Do not
            // draw random numbers, select drafts or publish decisions for it.
            int live = numSegments;
            while (live && segments[live - 1].spec->verifyPadding) --live;
            Data liveLogits;
            if (live < numSegments) {
                const int rows = segments[live].offset, vocab = verifyLogits->dims.back();
                liveLogits.FakeFrom(*verifyLogits, 0);
                liveLogits.Resize({1, rows, vocab});
                verifyLogits = &liveLogits;
            }
            std::vector<int> verified(live);
            const bool batchSampled = live == numSegments
                ? DsparkSampleVerifyBatch(*verifyLogits, segments, generationConfigsIn)
                : DsparkSampleVerifyBatch(*verifyLogits, {segments.begin(), segments.begin() + live},
                    {generationConfigsIn.begin(), generationConfigsIn.begin() + live});
            for (int i = 0; i < live; ++i) {
                const auto &seg = segments[i];
                auto &scratch = *seg.spec;
                if (batchSampled) {
                    verified[i] = scratch.tokens[scratch.acceptedDrafts];
                    continue;
                }
                Data localLogits;
                Data *logits = verifyLogits;
                if (numSegments > 1) {
                    const int vocab = verifyLogits->dims.back();
                    localLogits.FakeFrom(*verifyLogits, (size_t)seg.offset * vocab * verifyLogits->unitSize);
                    localLogits.Resize({1, seg.seqlen, vocab});
                    logits = &localLogits;
                }
                scratch.tokens.resize(seg.seqlen);
                const GenerationConfig sampling = DsparkSamplingConfig(generationConfigsIn[i]);
                if (sampling.top_k > 1) {
                    DsparkSampleVerify(*logits, *seg.state->dspark, scratch, sampling);
                } else {
                    DsparkMaskToolLogits(*logits, sampling, scratch.draftTokens);
#ifdef USE_CUDA
                    if (!FastllmCudaFullLogitsTop1(*logits, topk))
#endif
                        TopK(*logits, topk, 1);
#ifdef USE_CUDA
                    if (numSegments == 1 && f.fullGraphLogits && f.graphLock.owns_lock())
                        PublishDsparkDecision(seg, generationConfigsIn[i], topk);
#endif
                    if (!ReadPublishedDsparkIds(seg)) {
                        const int stride = topk.dims.back();
                        bool readPinned = false;
#ifdef USE_CUDA
                        readPinned = readTop1(topk, seg.seqlen, scratch.tokens.data());
#endif
                        if (!readPinned) {
                            topk.ToDevice(DataDevice::CPU);
                            const float *topkData = (const float*)topk.cpuData;
                            for (int row = 0; row < seg.seqlen; ++row)
                                scratch.tokens[row] = (int)(topkData[(uint64_t)row * stride] + 1e-3);
                        }
                    }
                }
                const int last = scratch.acceptedDrafts >= 0 ? scratch.acceptedDrafts : seg.seqlen - 1;
                verified[i] = scratch.tokens[last];
            }
#ifdef USE_CUDA
            // Both samplers finish with a blocking result readback. Full
            // verification joins every rank onto that stream before sampling,
            // so teardown needs no second device-wide barrier.
            if (f.fullGraphLogits && !FastllmCudaGetThreadError()) {
                if (f.tpDecodeDispatch) f.tpDecodeDispatch->MarkDeviceWorkComplete();
                for (auto &segment : segments) segment.spec->targetRowsReady = true;
            }
#endif
            for (auto &seg : segments) {
                seg.state->totalLen += seg.seqlen;
            }
            finishMoe();
            return verified;
        }

        // ---- head（每个片段只取最后一个 token）----
        Data headInput;
        Data *samplingInput = &headInput;
#ifdef USE_CUDA
        if (f.fullGraphHead && f.fullGraphLogits) {
            // Precomputed logits make sampling read-only with respect to the
            // hidden state. Borrow the graph-owned tensor instead of allocating
            // and copying a temporary replica on every device and decode step.
            samplingInput = f.fullGraphHead;
        } else
#endif
        if (std::all_of(segments.begin(), segments.end(),
                       [](const DeepSeekV41Segment &seg) { return seg.seqlen == 1; })) {
            V41HcApplyPre(*curHidden, *preMixPtr, headInput);
        } else
#ifdef USE_CUDA
        if (!f.GatherUniformSuffix(1, &headInput))
#endif
        {
            std::vector<Data> lastHidden(numSegments), lastPre(numSegments);
            for (int s = 0; s < numSegments; s++) {
                int end = segments[s].offset + segments[s].seqlen;
                Split(*curHidden, 1, end - 1, end, lastHidden[s]);
                Split(*preMixPtr, 1, end - 1, end, lastPre[s]);
            }
            Data hiddenTmp[2], preTmp[2];
            Data *hiddenAll = catSegments(lastHidden, hiddenTmp);
            Data *preAll = catSegments(lastPre, preTmp);
            V41HcApplyPre(*hiddenAll, *preAll, headInput);
        }

        std::vector<int> ret;
        std::vector<int> samplingSeqLens(numSegments, 1);
        std::vector<GenerationConfig> generationConfigs = generationConfigsIn;
        for (auto &config : generationConfigs) {
            config = DsparkSamplingConfig(config);
        }
        // head 按行切分：两张卡各算一半词表，LLMSamplingBlock 的
        // SampleTensorParallelGreedyLogits / GatherTensorParallelLogitsToRoot 负责合并。
        // 不切分时 head 的 Linear 会走 multicuda 的"通用切分 + gather"路径，
        // 那条路径读的是复制张量已经失效的 root，结果是错的。
        if (tp) {
            weight["head.weight"].tpLinearType = TP_LINEAR_ROW;
        }
        Data referenceHeadNorm, referenceHeadLogits;
        Data *precomputedHeadLogits = nullptr;
        bool preserveHeadLogits = false;
        Data *greedyIds = nullptr, *greedyScores = nullptr;
        const std::map<int, void *> *greedyEvents = nullptr;
#ifdef USE_CUDA
        if (f.fullGraphLogits) {
            precomputedHeadLogits = f.fullGraphLogits;
            preserveHeadLogits = true;
            greedyIds = f.fullGraphGreedyIds;
            greedyScores = f.fullGraphGreedyScores;
            greedyEvents = f.fullGraphGreedyEvents;
        }
#endif
        if (!precomputedHeadLogits && (weight["head.weight"].dataType == DataType::FLOAT32 ||
            (weight["head.weight"].dataType == DataType::BFLOAT16 && !quantizedLinearNames.count("head.weight")))) {
            V41RMSNormBF16(headInput, weight["norm.weight"], rms_norm_eps, referenceHeadNorm);
            if (!TryBFloat16HeadLinear(referenceHeadNorm, referenceHeadLogits)) {
                ToDataType(referenceHeadNorm, DataType::FLOAT32);
                Linear(referenceHeadNorm, weight["head.weight"], *GetEmptyData(), referenceHeadLogits);
            }
            precomputedHeadLogits = &referenceHeadLogits;
        }
#ifdef USE_CUDA
        if (precomputedHeadLogits == nullptr && !tp && V41ReferenceMathEnabled()) {
            headInput.ToDevice(DataDevice::CUDA);
            V41RMSNormBF16(headInput, weight["norm.weight"], rms_norm_eps, referenceHeadNorm);
            if (FastllmCudaV41ReferenceLinear(referenceHeadNorm, weight["head.weight"],
                                             referenceHeadLogits, 1, false)) {
                precomputedHeadLogits = &referenceHeadLogits;
            }
        }
#endif
#ifdef USE_CUDA
        bool sampled = false;
        if (deferPlainTop1Moe && precomputedHeadLogits && !f.fullGraphGreedyHost) {
            Data topk;
            int id;
            if (FastllmCudaFullLogitsTop1(*precomputedHeadLogits, topk) && readTop1(topk, 1, &id)) {
                ret.assign(1, id);
                sampled = true;
            }
        }
        finishMoe();
        if (!sampled && f.fullGraphGreedyHost && TrySamplePublishedGreedy(*precomputedHeadLogits,
                numSegments, generationConfigs, *f.fullGraphGreedyHost, *greedyEvents, ret)) {
            if (f.tpDecodeDispatch && !FastllmCudaGetThreadError()) f.tpDecodeDispatch->MarkDeviceWorkComplete();
            sampled = true;
        }
        if (!sampled)
#endif
        LLMSamplingBlock(this, samplingInput, &weight["norm.weight"], &weight["head.weight"],
                         rms_norm_eps, numSegments, true, samplingSeqLens, samplingPastKeyValues,
                         generationConfigs, lastTokens, retLogits, ret, precomputedHeadLogits,
                         greedyIds, greedyScores, greedyEvents, preserveHeadLogits);

        for (const auto &seg : inputSegments) {
            seg.state->totalLen += seg.seqlen;
            for (auto &rank : seg.state->attentionRanks) if (rank) rank->totalLen = seg.state->totalLen;
        }
        // FASTLLM_DSV41_KV_STATS=1：打印实际占用的长期 KV 字节数（用于核对每 token 的缓存开销）
        static const bool kvStats = V41EnvFlag("FASTLLM_DSV41_KV_STATS");
        if (kvStats && !segments.empty() && segments[0].state != nullptr) {
            const DeepSeekV41RequestState *st = segments[0].state.get();
            if (!st->attentionRanks.empty() && st->attentionRanks.front()) st = st->attentionRanks.front().get();
            long long cmpBytes = 0, idxBytes = 0, winBytes = 0;
            auto usedBytes = [](const Data &d, int rows) -> long long {
                if (d.dims.size() != 3 || rows <= 0) {
                    return 0;
                }
                return (long long)rows * d.dims[2] * d.unitSize / d.unitSizeDiv;
            };
            for (const auto &layer : st->layers) {
                cmpBytes += usedBytes(layer.compressedKV, layer.compressedBlocks);
                idxBytes += usedBytes(layer.indexK, layer.compressedBlocks);
                winBytes += usedBytes(layer.windowKV, layer.windowKV.dims.size() == 3 ? layer.windowKV.dims[1] : 0);
            }
            printf("[V41 KV] tokens=%d compressedKV=%lld B indexK=%lld B (long-term %lld B, %.1f B/token) window=%lld B model-estimate=%lld B/token\n",
                   st->totalLen, cmpBytes, idxBytes, cmpBytes + idxBytes,
                   st->totalLen > 0 ? (double)(cmpBytes + idxBytes) / st->totalLen : 0.0,
                   winBytes, KVCacheBytesPerToken());
        }
        return ret;
    }
    void DeepSeekV41Model::RunForwardSharedExpert(ForwardWorkspace &f, int layer) {
        auto &tp = f.tp;
        auto &ws = f.ws;
        auto &hasSharedExpertOut = f.hasSharedExpertOut;
        auto &ffnInput = ws->ffnInput;
        auto &sharedExpertOut = ws->sharedExpertOut;
        ws->sharedExpertPartition = V41SharedExpertPartition::Replicated;
        int standaloneOwner = -1;
        const std::string pre = "layers." + std::to_string(layer);
        auto body = [&] {
            if (hasSharedExpertOut) {
#ifdef USE_CUDA
#ifndef USE_ROCM
                // Each routed layer has a fixed cache owner. Keep exactly one
                // shared expert on the opposite rank, including during prefill.
                // Replicate its BF16 result, not its FP8 weights.
                if (tp && executionMode == ExecutionMode::Hybrid && hybridMoeTpSplit > 0 &&
                    f.tpDevices.size() == 2 && !f.captureGpuMoeTogether && !f.dumpDebug && !V41ReferenceMathEnabled() &&
                    !V41EnvFlag("FASTLLM_DISABLE_NCCL") && !V41EnvFlag("FASTLLM_DSV41_DISABLE_FAKE_QUANT") &&
                    ffnInput.IsTensorParallelReplicated() && ffnInput.dataType == BFLOAT16 &&
                    ffnInput.dims.size() == 2 && quantizedLinearNames.count(pre + ".ffn.shared_experts.gateup.weight") &&
                    quantizedLinearNames.count(pre + ".ffn.shared_experts.w2.weight")) {
                    auto &gate = weight[pre + ".ffn.shared_experts.gateup.weight"];
                    auto &down = weight[pre + ".ffn.shared_experts.w2.weight"];
                    const int rows = ffnInput.dims[0], width = ffnInput.dims[1];
                    if (!gate.multiDeviceData && !down.multiDeviceData &&
                        gate.dataType == FP8_E4M3 && down.dataType == FP8_E4M3 &&
                        down.dims.size() == 2 && down.dims[0] == width && down.dims[1] % 64 == 0 &&
                        gate.dims == std::vector<int>{2 * down.dims[1], width} && FastllmInitNccl(f.tpDevices)) {
                        const int owner = f.tpDevices[1 - HybridMoeOwner(layer, 2)], mid = down.dims[1];
                        CudaDeviceScope restore;
                        FastllmCudaSetDevice(owner);
                        for (Data *w : {&gate, &down})
                            if (w->dataDevice != CUDA || !w->cudaData || w->dataDeviceIds != std::vector<int>{owner})
                                w->ToDevice(CUDA, {owner}, true);
                        auto &q = ws->ffnInputQuantizedReady ? ws->ffnInputQuantized : ws->quantizedActivation;
                        if (!ws->ffnInputQuantizedReady)
                            V41AllocLike(q, BFLOAT16, ffnInput.dims, ffnInput, f.tpDevices);
                        V41AllocLike(ws->sharedGateup, BFLOAT16, {rows, 2 * mid}, ffnInput, f.tpDevices);
                        V41AllocLike(ws->sharedSwiglu, BFLOAT16, {rows, mid}, ffnInput, f.tpDevices);
                        V41AllocLike(sharedExpertOut, BFLOAT16, ffnInput.dims, ffnInput, f.tpDevices);
                        const bool defer = ws->deferSharedCopy && FastllmCudaPeerAccessInit(f.tpDevices);
                        if (defer) ws->sharedSource = owner;
                        else standaloneOwner = owner;
                        AssertInFastLLM(MultiCudaRunDeviceCallbacks(f.tpDevices, [&](int, int device) {
                            auto local = [device](Data &d) -> Data & { return *d.multiDeviceDatas.at(device); };
                            auto &out = local(sharedExpertOut);
                            if (device == owner) {
                                auto &g = local(ws->sharedGateup), &act = local(ws->sharedSwiglu);
                                Data bias;
                                auto linear = [&](Data &x, Data &w, Data &y, bool quantize) {
#ifdef FASTLLM_ENABLE_CUTLASS_MXFP8_SM120
                                    if (rows >= 1024 && FastllmCudaTryMxfp8QuantizedLinear(x, w, y)) return true;
#endif
                                    if (quantize && !FastllmCudaDeepSeekV41QuantizeActivation(x, local(q))) return false;
                                    return FastllmCudaBFloat16MatMulFP8E4M3(quantize ? local(q) : x,
                                        w, bias, y, rows, w.dims[1], w.dims[0]);
                                };
                                const bool ready = ws->ffnInputQuantizedReady;
                                AssertInFastLLM(linear(local(ready ? q : ffnInput), gate, g, !ready) &&
                                    FastllmCudaDeepSeekV41SharedSwigluQuantized(g, swiglu_limit, act) &&
                                    linear(act, down, out, false), "TP shared expert projection failed.");
                            }
                        }), "TP shared expert dispatch failed.");
                        return;
                    }
                }
#endif
                auto placement = [&] {
                    std::string main = SelectDeviceFromMap(deviceMap, layer + 1, block_cnt);
                    if (main.empty()) main = V41Executor().GetFirstDeviceType();
                    const std::string moe = SelectMoeDeviceForLayer(layer);
                    return V41SharedExpertLayout{f.tpDevices, v41AttentionDP, f.single, f.dsparkVerify, f.graphActive,
                        quantizedLinearNames.count(pre + ".ffn.experts.0.w1.weight") != 0,
                        V41DeviceSpecUsesType(moe, "multicuda"), main == moe};
                };
                auto shared = [&] {
                    return f.tp && executionMode == ExecutionMode::Gpu && !f.dumpDebug &&
                        quantizedLinearNames.count(pre + ".ffn.shared_experts.gateup.weight") &&
                        quantizedLinearNames.count(pre + ".ffn.shared_experts.w2.weight") &&
                        TryCudaV41SharedExpert(placement(), weight[pre + ".ffn.shared_experts.gateup.weight"],
                            weight[pre + ".ffn.shared_experts.w2.weight"], swiglu_limit, *ws);
                };
                if (shared()) return;
                if (ws->ownerFfnLocal) {
                    f.attentionParallel->GatherFfn(f);
                    if (shared()) return;
                }
#endif
                // Decode and unsupported verification layouts retain the
                // full-K output partition and its original BF16 boundary.
                Data &ww1 = ws->sharedSwiglu, &ww3 = ws->sharedGateup;
                bool sharedQuantized = false;
                ForwardLayerLinear(f, ws->ffnInputQuantizedReady ? ws->ffnInputQuantized : ffnInput,
                                pre + ".ffn.shared_experts.gateup.weight", ww3,
                                tp, nullptr, ws->ffnInputQuantizedReady);
#ifdef USE_CUDA
                if (!V41ReferenceMathEnabled() &&
                    quantizedLinearNames.count(pre + ".ffn.shared_experts.w2.weight") &&
                    !ww3.dims.empty() && ww3.dims.back() % 64 == 0) {
                    sharedQuantized = tp ?
                        MultiCudaDeepSeekV41SharedSwigluQuantized(ww3, swiglu_limit, ww1) :
                        FastllmCudaDeepSeekV41SharedSwigluQuantized(ww3, swiglu_limit, ww1);
                }
                if (!sharedQuantized) {
                    AssertInFastLLM(tp ? MultiCudaDeepSeekV41SharedSwiglu(ww3, swiglu_limit, ww1) :
                        FastllmCudaDeepSeekV41SharedSwiglu(ww3, swiglu_limit, ww1),
                        "DeepSeekV41: CUDA shared expert activation rejected input.");
                }
#else
                Swiglu(ww3, ww1);
#endif
#ifdef USE_CUDA
                if (!f.residentMoeGraph && sharedQuantized && f.captureGpuMoeTogether && f.tp && !f.dumpDebug)
                    TryCudaV41SharedExpertDown(placement(), ww1, weight[pre + ".ffn.shared_experts.w2.weight"], *ws);
#endif
                if (ws->sharedExpertPartition == V41SharedExpertPartition::Replicated)
                    ForwardLayerLinear(f, ww1, pre + ".ffn.shared_experts.w2.weight", sharedExpertOut,
                                    tp, nullptr, sharedQuantized);
                ToDataType(sharedExpertOut, DataType::BFLOAT16);
            }
        };
        if (f.captureGpuMoeTogether) {
            body();
            return;
        }
        RunForwardGraphSegment(f, body, kV41GraphSegmentsPerLayer * layer + 3, hasSharedExpertOut,
            [&](DeepSeekV41GraphSegmentMeta &meta) {
                meta.sharedSource = standaloneOwner;
                meta.sharedExpertPartition = ws->sharedExpertPartition;
            }, [&](const DeepSeekV41GraphSegmentMeta &meta) {
                // A standalone shared graph can feed an eager routed backend.
                // Its partial output must retain the matching joint reduction.
                standaloneOwner = meta.sharedSource;
                ws->sharedExpertPartition = meta.sharedExpertPartition;
                if (ws->sharedExpertPartition == V41SharedExpertPartition::Intermediate)
                    ws->ffnOut.Reshape(ffnInput.dims);
            });
#if defined(USE_CUDA) && !defined(USE_ROCM)
        // Outside the segment: full graphs consume the two producers at
        // the existing peer barrier and need no second collective.
        if (standaloneOwner >= 0) {
            AssertInFastLLM(MultiCudaRunDeviceCallbacks(f.tpDevices, [&](int, int device) {
                auto &out = *sharedExpertOut.multiDeviceDatas.at(device);
                FastllmNcclBroadcastFrom(out.cudaData, out.cudaData, out.Count(0), BFLOAT16, standaloneOwner, device);
            }), "TP shared result broadcast failed.");
        }
#endif
    }
    DeepSeekV41MoeContext DeepSeekV41Model::MakeForwardMoeContext(ForwardWorkspace &f, int layer) {
        auto &inputSegments = f.inputSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
        auto &single = f.single;
        auto &dsparkVerify = f.dsparkVerify;
        auto &seqlen = f.seqlen;
        auto &tpDevices = f.tpDevices;
        auto &tp = f.tp;
        auto &ws = f.ws;
        auto &graphActive = f.graphActive;
        auto &dumpDebug = f.dumpDebug;
        auto &moeWeights = f.moeWeights;
        auto &hasSharedExpertOut = f.hasSharedExpertOut;
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;

        return DeepSeekV41MoeContext {
            *ws, moeWeights, tpDevices, layer, seqlen,
            tp, single, dsparkVerify, graphActive, dumpDebug, hasSharedExpertOut,
            dsparkVerify,
            [this, &f, layer] { RunForwardSharedExpert(f, layer); },
            [this, &f] { auto *ws=f.ws;
                ReleaseForwardPrefill(f, {&ws->x, &ws->gateInput, &ws->gateLogits,
                    &ws->sharedGateup, &ws->sharedSwiglu, &ws->quantizedActivation}); },
            f.prefill ? f.prefill->hostExperts : nullptr,
            f.prefill ? f.prefill->firstLayer : -1
        };
    }
    void DeepSeekV41Model::FinishForwardGraphs(ForwardWorkspace &f) {
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphCapture = f.graphCapture;
        auto &graphReplay = f.graphReplay;
        auto &graphPoolOpen = f.graphPoolOpen;
        const bool dsparkVerify = f.dsparkVerify;
        const int seqlen = f.seqlen;
        // ---- 收尾：结束捕获 / 累计预热轮次 ----
        if (graphState) {
            if (graphCapture) {
                if (f.pipeline && graphState->segments.size() == size_t(f.pipeline->endLayer * 4))
                    graphState->segments.resize(block_cnt * 4);
                bool ok = !graphState->captureFailed &&
                          (int)graphState->segments.size() == kV41GraphSegmentsPerLayer * block_cnt &&
                          !FastllmCudaGetThreadError() && !FastllmCudaGetGraphError();
                if (ok && graphPoolOpen) {
                    ok = FastllmCudaGraphMemoryPoolEnd(graphState->parallelPins ?
                        graphState->parallelPins->pointers : graphState->reservedPointers);
                    graphPoolOpen = false;
                }
                if (ok) {
                    // The batch-one slot is also used by DSpark's first plain
                    // step, which captures features between layers. Keep those
                    // boundaries even when warmup itself has no scratch.
                    const bool crossLayer = !dsparkVerify && (!v41DsparkEnabled || f.numSegments > 1) &&
                        std::none_of(f.inputSegments.begin(), f.inputSegments.end(),
                            [](const DeepSeekV41Segment &seg) { return seg.spec != nullptr; });
                    V41ComposeGraphSegments(*graphState, crossLayer, engram_layer_ids);
                    graphState->captured = true;
                    CollectForwardGraphPointers(f, graphState->boundaryPointers);
                    if (V41DecodeCudaGraphVerbose()) {
                        fprintf(stderr, "[Fastllm] DeepSeek-V4.1 decode CUDA graph captured: "
                                        "%d segments on %d device(s), tp=%d, tokens=%d\n",
                                (int)graphState->segments.size(),
                                (int)graphState->devices.size(), (int)graphState->tensorParallel, seqlen);
                        fflush(stderr);
                    }
                } else {
                    if (graphPoolOpen) {
                        FastllmCudaGraphMemoryPoolAbort();
                        graphPoolOpen = false;
                    }
                    GiveUpForwardGraph(f, "finalize capture");
                }
            } else if (!graphReplay && !graphState->disabled) {
                graphState->warmupRounds++;
            }
        }
#endif
    }
    void DeepSeekV41Model::GiveUpForwardGraph(ForwardWorkspace &f, const char *stage) {
        auto &inputSegments = f.inputSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphReplay = f.graphReplay;
        auto &graphCapture = f.graphCapture;
#endif
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
#ifdef USE_CUDA
            if (!graphState) {
                return;
            }
            const int oriDevice = FastllmCudaGetDevice();
            for (int device : graphState->devices) {
                FastllmCudaSetDevice(device);
                // 捕获被判废后运行时的 last-error 会一直粘着，回退到逐算子之前必须清掉，
                // 否则第一个算子的 cudaGetLastError 会误判为 kernel 失败。
                FastllmCudaClearLastError();
                FastllmCudaSyncDevice(device);
                FastllmCudaClearLastError();
            }
            FastllmCudaSetDevice(oriDevice);
            if (graphState->tensorParallel && graphState->devices.size() > 1) {
                // 常驻 worker 线程有各自的 last-error，也要在它们自己的线程上清
                MultiCudaRunDeviceCallbacks(graphState->devices, [](int rank, int device) {
                    (void)rank;
                    FastllmCudaSetDevice(device);
                    FastllmCudaClearLastError();
                });
            }
            const std::string error = graphState->captureError.empty() ?
                FastllmCudaGraphLastError() : graphState->captureError;
            graphState->DestroyCapturedGraph();
            graphState->disabled = true;
            fprintf(stderr, "[Fastllm] DeepSeek-V4.1 decode CUDA graph disabled at %s: %s\n",
                    stage, error.c_str());
            fflush(stderr);
            FastllmCudaClearThreadError();
            FastllmCudaClearGraphError();
            graphReplay = false;
            graphCapture = false;
#endif
    }
    void DeepSeekV41Model::CollectForwardGraphPointers(ForwardWorkspace &f, std::vector<const void*> &out) {
        auto &inputSegments = f.inputSegments;
        auto &boundedPrefill = f.boundedPrefill;
        auto &tailSegments = f.tailSegments;
        auto &tpDevices = f.tpDevices;
        auto &ws = f.ws;
        const auto &segments = boundedPrefill ? tailSegments : inputSegments;
        auto &hiddenStates = ws->hiddenStates;
        auto &hiddenTemp = ws->hiddenTemp;
        auto &preMix = ws->preMix;
        auto &attnPre = ws->attnPre;
        auto &attnPost = ws->attnPost;
        auto &attnComb = ws->attnComb;
        auto &ffnPre = ws->ffnPre;
        auto &ffnPost = ws->ffnPost;
        auto &ffnComb = ws->ffnComb;
        auto &x = ws->x;
        auto &attnInput = ws->attnInput;
        auto &qr = ws->qr;
        auto &qNorm = ws->qNorm;
        auto &q = ws->q;
        auto &kv = ws->kv;
        auto &attnOut = ws->attnOut;
        auto &woAOut = ws->woAOut;
        auto &attnProj = ws->attnProj;
        auto &ffnInput = ws->ffnInput;
        auto &expertIndex = ws->expertIndex;
        auto &expertScore = ws->expertScore;
        auto &rawKVAll = ws->rawKVAll;
        auto &rawScoreAll = ws->rawScoreAll;
        auto &qIdxAll = ws->qIdxAll;
        auto &idxWeightsAll = ws->idxWeightsAll;
        auto &sharedExpertOut = ws->sharedExpertOut;
#ifdef USE_CUDA
            out.clear();
            std::vector<const Data *> tensors = {
                &hiddenStates, &hiddenTemp, &preMix,
                &attnPre, &attnPost, &attnComb, &ffnPre, &ffnPost, &ffnComb,
                &x, &attnInput, &qr, &qNorm, &q, &kv, &attnOut, &woAOut, &attnProj,
                &rawKVAll, &rawScoreAll, &qIdxAll, &idxWeightsAll,
                &ffnInput, &ws->ffnInputQuantized, &expertIndex, &expertScore, &ws->sharedExpertOut,
                &ws->ffnOut, &ws->residentFfnOut, &ws->w1, &ws->w2, &ws->w3};
            for (const auto &entry : ws->reductionBuffers) tensors.push_back(&entry.second);
            for (const Data *data : tensors) {
                out.push_back(data->cudaData);
                // 非空却不在卡上，说明它被某个 host 侧算子搬走过，显存已经还给内存池，
                // 图里烤死的地址已经指向别人。用一个哨兵值让核对必然失败。
                if (data->Count(0) > 0 && data->dataDevice != DataDevice::CUDA) {
                    out.push_back((const void*)(intptr_t)-1);
                }
                for (int device : tpDevices) {
                    auto it = data->multiDeviceDatas.find(device);
                    out.push_back(it == data->multiDeviceDatas.end() || it->second == nullptr ?
                                  nullptr : it->second->cudaData);
                }
            }
#endif
    }
    void DeepSeekV41Model::ReleaseForwardPrefill(ForwardWorkspace &f, std::initializer_list<Data *> tensors) {
        auto &boundedPrefill = f.boundedPrefill;
        auto &seqlen = f.seqlen;
        auto &tp = f.tp;
        auto &localWorkspace = f.localWorkspace;
        auto &ws = f.ws;
        auto &dumpDebug = f.dumpDebug;
        auto &preMixPtr = f.preMixPtr;
            if ((ws != &localWorkspace && !f.diskLayerMajor) || dumpDebug || seqlen <= window_size) return;
            if (tp) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
                // A ragged exchange chunk must obey the same lifetime bounds as
                // the full warmup chunk. The per-tensor size check below keeps
                // small buffers out of the early-release path.
                if (executionMode != ExecutionMode::Hybrid || f.tpDevices.size() != 2 ||
                    !f.single || maxBatch != 1 || !boundedPrefill || f.graphActive ||
                    f.dsparkVerify || f.pipeline || f.prefill || v41AttentionParallel ||
                    v41AttentionRankRuntime ||
                    (!dsv41::loadOptions().exchangeBudget && seqlen < 24576)) return;
                // Each ordered TP dispatch joins its consumers back to the
                // corresponding caller stream. Release only owned per-rank
                // intermediates, never borrowed slots or root aliases.
                CudaDeviceScope restore;
                for (auto *data : tensors) {
                    if (data == preMixPtr || data->isFake || data->cudaData || data->cpuData ||
                        !data->multiDeviceData || data->multiDeviceDatas.size() != 2) continue;
                    bool owned = true;
                    for (auto &[device, t] : data->multiDeviceDatas)
                        if (!t || !t->cudaData || t->isFake || t->cudaWorkspace ||
                            t->directMemory || t->cudaDataBorrowed || t->GetBytes() < (32ull << 20))
                            owned = false;
                    if (!owned) continue;
                    for (auto &[device, t] : data->multiDeviceDatas) {
                        FastllmCudaSetDevice(device);
                        if (FastllmCudaFreeAfterCurrentThreadStream(t->cudaData)) t->cudaData = nullptr;
                        else FastllmCudaSyncDevice(device);
                    }
                    V41ResetMultiDevice(*data);
                    data->FreeSpace();
                    data->expansionDims.clear();
                    data->dims.clear();
                    data->strides.clear();
                }
#endif
                return;
            }
            for (Data *data : tensors) {
                if (data->isFake || data == preMixPtr) continue;
#ifdef USE_CUDA
                // MoE workers may allocate on other streams. Wait for this
                // tensor's consumers via a pool event before allowing reuse.
                if (data->cudaData != nullptr && !data->cudaDataBorrowed) {
                    const int original = FastllmCudaGetDevice();
                    const int device = data->dataDeviceIds.empty() ? original : data->dataDeviceIds[0];
                    FastllmCudaSetDevice(device);
                    if (!data->directMemory && FastllmCudaFreeAfterCurrentThreadStream(data->cudaData)) {
                        data->cudaData = nullptr;
                    } else {
                        FastllmCudaSyncDevice(device);
                    }
                    FastllmCudaSetDevice(original);
                }
#endif
                data->FreeSpace();
                data->expansionDims.clear();
                data->dims.clear();
                data->strides.clear();
            }
    }
    void DeepSeekV41Model::RunForwardGraphSegment(
            ForwardWorkspace &f, const std::function<void()> &body, int index, bool capturable,
            const std::function<void(DeepSeekV41GraphSegmentMeta&)> &record,
            const std::function<void(const DeepSeekV41GraphSegmentMeta&)> &restore) {
#ifdef USE_CUDA
        auto &graphState = f.graphState;
        auto &graphReplay = f.graphReplay;
        auto &graphCapture = f.graphCapture;
        auto &graphPoolOpen = f.graphPoolOpen;
        FastllmCudaGraphPreparation preparation(f.graphActive && capturable);
        if (graphReplay) {
            // The first segment may be an eager DP bridge; it must also reset composition.
            if (index == 0) graphState->composedThrough = -1;
            if (index < (int)graphState->segments.size() &&
                graphState->segments[index].passthrough) {
                body();
                return;
            }
            if (index < (int)graphState->segments.size() &&
                V41LaunchGraphSegment(*graphState, index, f.workerOrderedGraphReplay)) {
                restore(graphState->segments[index]);
                return;
            }
            GiveUpForwardGraph(f, "replay");
            body();
            return;
        }
        if (graphCapture) {
            if (!capturable) {
                // 占位段：逐算子跑，但要占住段号，回放时也走同一条路
                body();
                DeepSeekV41GraphSegment placeholder;
                placeholder.passthrough = true;
                graphState->segments.push_back(placeholder);
                record(graphState->segments.back());
                return;
            }
            const bool prepared = graphState->devices.size() != 1 ||
                (index < (int)graphState->segmentAllocations.size() &&
                 FastllmCudaReserveGraphWorkspace(graphState->segmentAllocations[index]));
            if (!prepared) graphState->captureError = "segment workspace reservation failed";
            // A failed capture executes no device work but its host body may
            // already have advanced the hidden-state ping-pong pointers.
            Data *savedHidden = f.curHidden, *savedNext = f.nextHidden, *savedPre = f.preMixPtr;
            if (prepared && V41CaptureGraphSegment(*graphState, body, f.captureGpuMoeTogether)) {
                record(graphState->segments.back());
                return;
            }
            if (graphPoolOpen) {
                FastllmCudaGraphMemoryPoolAbort();
                graphPoolOpen = false;
            }
            GiveUpForwardGraph(f, "capture");
            f.curHidden = savedHidden; f.nextHidden = savedNext; f.preMixPtr = savedPre;
            // Device inputs are unchanged; rerun with the original host boundaries.
            body();
            return;
        }
        if (f.allocationRecorder && capturable) {
            if ((int)graphState->segmentAllocations.size() <= index)
                graphState->segmentAllocations.resize(index + 1);
            auto &requests = graphState->segmentAllocations[index];
            requests.clear();
            FastllmCudaAllocationRecorder recorder(&requests);
            body();
            return;
        }
#else
        (void)index;
        (void)capturable;
        (void)record;
        (void)restore;
#endif
        body();
    }
    std::vector<int> DeepSeekV41Model::ForwardSegments(const std::vector<DeepSeekV41Segment> &inputSegments,
                                                       const Data &inputIds,
                                                       const Data *inputEmbeds,
                                                       const std::vector<int> *imageMask,
                                                       const std::vector<GenerationConfig> &generationConfigsIn,
                                                       const LastTokensManager &lastTokens,
                                                       std::vector<std::vector<float>*> *retLogits,
                                                       std::vector<std::pair<Data*, Data*> > &samplingPastKeyValues) {
#ifdef USE_CUDA
        // Prefix restoration shares PD admission's owner-local materialization.
        // Do this before padding/graph lookup, without advancing any request.
        if (v41AttentionDP > 1)
            for (const auto &segment : inputSegments)
                if (segment.state && segment.startPos > 0)
                    PrepareAttentionState(segment.state);
        std::vector<int> paddedResult;
        if (!inputEmbeds && !imageMask && TryPaddedDecode(inputSegments, inputIds,
                generationConfigsIn, lastTokens, retLogits, samplingPastKeyValues, paddedResult))
            return paddedResult;
#endif
        if (executionMode == ExecutionMode::Gpu) return ForwardGpu(inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn, lastTokens, retLogits, samplingPastKeyValues);
        return ForwardHybrid(inputSegments, inputIds, inputEmbeds, imageMask, generationConfigsIn, lastTokens, retLogits, samplingPastKeyValues);
    }

#ifdef USE_CUDA
#include "deepseekv41-full-graph.inc"
#endif

    void DeepSeekV41Model::WarmUp() {
        kvMemLocked = true;
        PrepareAttentionParallel();
        printf("Warmup...\n");
        Data inputIds = Data(DataType::FLOAT32, {1, 1}, {1});
        Data attentionMask = Data(DataType::FLOAT32, {1, 1}, {0});
        Data positionIds = Data(DataType::FLOAT32, {1, 1}, {0});
        std::vector<std::pair<Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->dataType), Data(this->dataType)));
        }
        Forward(inputIds, attentionMask, positionIds, pastKeyValues);
        {
            std::lock_guard<std::mutex> guard(v41StateMutex);
            v41States.erase((const void*)&pastKeyValues);
            v41StatesByFirstKey.erase((const void*)&pastKeyValues[0].first);
        }
#ifdef USE_CUDA
        const bool cudaWarmup = V41DeviceMapUsesCuda(this->deviceMap) &&
            std::getenv("FASTLLM_DSV41_DUMP_DIR") == nullptr;
        if (cudaWarmup) {
            // A single token does not exercise GGUF prefill kernels or the
            // CPU/GPU expert cost curves. Pay their first-use cost before ready,
            // with the same chunk/context bounds as ordinary requests.
            // Never cap below the actual chunk: once sealed, the pool cannot grow.
            int prefillTokens = GetChunkedPrefillSize();
            if (max_positions > 0) prefillTokens = std::min(prefillTokens, max_positions);
            if (tokensLimit > 0) prefillTokens = std::min(prefillTokens, tokensLimit);
            std::vector<int> sizes;
            if (prefillTokens > 1) sizes.push_back(prefillTokens);
            // Small matrix kernels can differ from the large prefill path.
            if (prefillTokens > 32) sizes.push_back(32);
            // Exercise both verifier-sized batches and a non-multiple-of-eight
            // tail before accepting requests. Their cost curves are separate
            // from the large grouped prefill backend.
            if (executionMode == ExecutionMode::Hybrid) {
                for (int count = 2; count <= std::min(8, v41DsparkTokens + 1); ++count)
                    if (prefillTokens > count) sizes.push_back(count);
                if (!v41DsparkEnabled && prefillTokens > 5) sizes.push_back(5);
                if (prefillTokens > 25) sizes.push_back(25);
            }
            const int vocabSize = this->weight["embed.weight"].dims[0];
            for (int count : sizes) {
                const auto begin = std::chrono::steady_clock::now();
                printf("[Warmup] DeepSeek-V4.1 prefill: %d tokens (kernels and MoE calibration).\n", count);
                fflush(stdout);
                std::vector<float> tokens(count);
                uint32_t seed = 1;
                for (float &token : tokens) {
                    seed = seed * 1664525u + 1013904223u;
                    token = seed % vocabSize;
                }
                Data ids(DataType::FLOAT32, {1, count}, tokens);
                std::vector<DeepSeekV41Segment> segments(1);
                segments[0].state = std::make_shared<DeepSeekV41RequestState>();
                segments[0].state->layers.resize(block_cnt);
                segments[0].seqlen = count;
                std::vector<Data> dummy(2 * block_cnt);
                std::vector<std::pair<Data*, Data*>> past;
                for (size_t i = 0; i < dummy.size(); i += 2) past.emplace_back(&dummy[i], &dummy[i + 1]);
                std::vector<GenerationConfig> configs(1);
                configs[0].do_sample = false;
                configs[0].top_k = 1;
                LastTokensManager last(1, 64);
                // Private request state: never register synthetic tokens in the
                // session/prefix cache, and release KV before graph warmup.
                if (executionMode == ExecutionMode::Hybrid && count == 25 && v41DsparkEnabled) {
                    ForwardSegmentsWithDspark(segments, ids, nullptr, nullptr, configs, last, nullptr, past, false);
                    auto draft = segments[0].state->dspark;
                    if (draft && !draft->disabled) {
                        std::vector<int> proposed;
                        std::vector<float> confidence;
                        const int valid = std::min({draft->filled, window_size, draft->committed});
                        for (int round = 0; round < 3; ++round)
                            DsparkRunDraft(*draft, {draft->committed}, {1}, {valid},
                                           proposed, confidence, configs[0]);
                    }
                } else ForwardSegments(segments, ids, nullptr, nullptr, configs, last, nullptr, past);
                printf("[Warmup] DeepSeek-V4.1 prefill: %d tokens finished in %.3f s.\n", count,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
                fflush(stdout);
            }
        }
        if (cudaWarmup) WarmUpGraphs();
#endif
        this->kvCacheId = 0;
        // 占位 KV 不反映真实占用；按模型几何估算每个 token 的长期缓存字节数
        // （压缩 KV + indexer key；滑窗缓存长度固定，不计入），
        // 折算成 kvCacheDataType 的元素数供调度器估算上下文预算。
        const long long bytesPerToken = std::max(1LL, KVCacheBytesPerToken());
        // 调度器算的是 GetDataBytes(kvCacheDataType, 1, elementsInKVCachePerToken)，这里反解元素数
        if (this->kvCacheDataType == DataType::FP4_E2M1) {
            elementsInKVCachePerToken = ((bytesPerToken + 8) / 9) * 16;      // 每 16 个元素 9 字节
        } else if (this->kvCacheDataType == DataType::FP8_E4M3) {
            elementsInKVCachePerToken = bytesPerToken;
        } else {
            long long unitBytes = std::max(1LL, (long long)GetDataBytes(this->kvCacheDataType, 1, 1));
            elementsInKVCachePerToken = (bytesPerToken + unitBytes - 1) / unitBytes;
        }
        elementsInKVCachePerToken = std::max(1LL, elementsInKVCachePerToken);
        printf("finish.\n");
    }

    int DeepSeekV41Model::FullGraphCount() {
        int count = 0;
        for (auto &slot : v41CudaGraphSlots) if (slot.second) {
            auto state = V41GetCudaGraphState(slot.second);
            if (state->captured && !state->disabled && state->fullDecode) ++count;
        }
        return count;
    }

    void DeepSeekV41Model::WarmUpGraphs() {
#ifdef USE_CUDA
        if (GetFastllmEnv().cudaGraph && v41MoeCudaGraphCompatible) {
            // Capture common decode sizes before accepting requests. TryPaddedDecode
            // covers intervening sizes when a compatible full graph exists.
            std::vector<int> batches;
            int limit = std::max(1, this->maxBatch);
            // DP ownership follows KV load, so a real batch can have more
            // than its average number of rows on one attention group.
            if (v41AttentionDP > 1 && limit > 1)
                limit = limit <= INT_MAX / 2 ? limit * 2 : limit;
            for (int batch = 1; batch <= limit; batch *= 2) {
                batches.push_back(batch);
                if (batch > limit / 2) break;
            }
            if (batches.back() != limit) batches.push_back(limit);
            constexpr int rounds = kV41GraphWarmups + 3;
            v41CudaGraphWarmingUp = true;
            try {
                for (int batch : batches) {
                    std::vector<std::shared_ptr<DeepSeekV41RequestState>> states;
                    for (int i = 0; i < batch; ++i) {
                        states.emplace_back(std::make_shared<DeepSeekV41RequestState>());
                        states.back()->layers.resize(block_cnt);
                    }
                    std::vector<Data> dummy(2 * block_cnt * batch);
                    std::vector<std::pair<Data*, Data*>> past;
                    for (size_t i = 0; i < dummy.size(); i += 2) past.emplace_back(&dummy[i], &dummy[i + 1]);
                    std::vector<GenerationConfig> configs(batch);
                    for (auto &config : configs) { config.do_sample = false; config.top_k = 1; }
                    LastTokensManager last(batch, 64);
                    Data ids(DataType::FLOAT32, {1, batch}, std::vector<float>(batch, 1));
                    // Initial token, eager warmups, capture, and a replay.
                    std::vector<DeepSeekV41Segment> segments(batch);
                    for (int step = 0; step < rounds; ++step) {
                        for (int i = 0; i < batch; ++i) {
                            segments[i].state = states[i];
                            segments[i].startPos = states[i]->totalLen;
                            segments[i].offset = i;
                            segments[i].seqlen = 1;
                        }
                        ForwardSegments(segments, ids, nullptr, nullptr, configs, last, nullptr, past);
                    }
                    BuildFullDecodeGraph(batch, segments);
                }
                if (v41DsparkEnabled) {
                    const bool localHybrid = executionMode == ExecutionMode::Hybrid && v41AttentionDP == 1 &&
                        v41DsparkTpDevices.empty() && deviceMap.size() == 1 && FastllmCudaMoeCacheRequested();
                    const bool adaptive = UseAdaptiveDspark();
                    const int width = v41DsparkTokens + 1;
                    printf("[Warmup] DeepSeek-V4.1 verification graph cache: %s, peak %lld rows.\n",
                           adaptive ? "adaptive widths" : localHybrid && maxBatch > 1 ?
                           "padded warm shapes" : "geometric warm shapes + one transient",
                           (long long)maxBatch * width);
                    std::vector<std::pair<int, int>> verifyShapes;
                    bool smallCovered = false;
                    for (int batch : batches) if (batch <= maxBatch) {
                        verifyShapes.emplace_back(batch, width);
                        if (batch > 1 && int64_t(batch) * width == kV41SmallGraphRows) smallCovered = true;
                    }
                    // A shortened multi-request verifier may need the small-row
                    // math path even when every full-width batch uses >8 rows.
                    // This graph is keyed by total rows, not by proposal width.
                    if (localHybrid && maxBatch > 1 && int64_t(maxBatch) * width > kV41SmallGraphRows && !smallCovered)
                        verifyShapes.emplace_back(2, kV41SmallGraphRows / 2);
                    // Single-request graphs have a distinct ABI. Cover truncated
                    // proposals as the last request drains, without fake tokens.
                    const bool variable = adaptive ||
                        (localHybrid && (maxBatch > 1 || v41DsparkConfidenceThreshold > 0));
                    // Always warm the anchor-only graph last (including PP).
                    int tail = variable ? v41DsparkTokens : 1;
                    if (adaptive && GetMoeCpuCacheBytes()) tail = std::min(tail, 3);
                    for (int rows = tail; rows >= 1; --rows) verifyShapes.emplace_back(1, rows);
                    for (const auto &shape : verifyShapes) {
                        const int batch = shape.first, count = shape.second;
                        AssertInFastLLM(batch <= INT_MAX / count, "verification warmup rows overflow");
                        const int rows = batch * count;
                        const auto begin = std::chrono::steady_clock::now();
                        std::vector<DeepSeekV41Segment> segments(batch);
                        for (int i = 0; i < batch; ++i) {
                            auto &seg = segments[i];
                            seg.state = std::make_shared<DeepSeekV41RequestState>();
                            seg.state->layers.resize(block_cnt);
                            seg.seqlen = 1; seg.offset = i;
                        }
                        std::vector<Data> dummy(size_t(2) * block_cnt * batch);
                        std::vector<std::pair<Data*, Data*>> past;
                        for (size_t i = 0; i < dummy.size(); i += 2)
                            past.emplace_back(&dummy[i], &dummy[i + 1]);
                        std::vector<GenerationConfig> configs(batch);
                        for (auto &config : configs) { config.do_sample = false; config.top_k = 1; }
                        LastTokensManager last(batch, 64);
                        Data first(DataType::FLOAT32, {1, batch}, std::vector<float>(batch, 1));
                        ForwardSegments(segments, first, nullptr, nullptr, configs, last, nullptr, past);
                        Data ids(DataType::FLOAT32, {1, rows}, std::vector<float>(rows, 1));
                        // Eager warmups, segmented capture, full composition and
                        // one further replay. Commit between forwards just as a
                        // real verifier does; both full and partial prefixes are
                        // exercised without running a draft or counting accepts.
                        for (int step = 0; step < rounds; ++step) {
                            std::vector<DeepSeekV41SpecScratch> scratch(batch);
                            for (int i = 0; i < batch; ++i) {
                                auto &s = scratch[i]; auto &seg = segments[i];
                                s.captureMain = s.deferWindow = s.wantAllTokens = true;
                                s.windowKV.resize(block_cnt); s.rawKV.resize(block_cnt); s.rawScore.resize(block_cnt);
                                s.prevRawTail.assign(block_cnt, 0); s.prevBlocks.assign(block_cnt, 0);
                                seg.startPos = seg.state->totalLen;
                                seg.offset = i * count; seg.seqlen = count; seg.spec = &s;
                            }
                            ForwardSegments(segments, ids, nullptr, nullptr, configs, last, nullptr, past);
                            for (int i = 0; i < batch; ++i) {
                                auto &seg = segments[i];
                                DsparkCommitPrefix(*seg.state, scratch[i], seg.startPos, step % 2 ? 1 : count, count);
                                // Each accepted length has a distinct projection shape. Capture
                                // those contexts on the final synthetic TP verifier, not mid-decode.
                                // No draft head runs, so neither proposals nor RNG counters advance.
                                if (step == rounds - 1 && batch == 1 && count == width && count > 1 && v41AttentionDP == 1 &&
                                    executionMode == ExecutionMode::Gpu && v41DsparkTpDevices.size() > 1 &&
                                    scratch[i].commitKV && v41DsparkFreeStates.empty() &&
                                    FastllmCudaRuntimeArch() == 120) {
                                    // The first update allocates the rings. The recycled request
                                    // keeps their addresses but resets history before real input.
                                    DsparkAdvance(*seg.state, scratch[i], seg.startPos, seg.startPos + 1);
                                    for (int n = 1; n <= count && !seg.state->dspark->disabled; ++n)
                                        DsparkAdvance(*seg.state, scratch[i], seg.startPos, seg.startPos + n);
                                    FastllmCudaSyncCurrentThreadStream();
                                    RetireDsparkState(std::move(seg.state->dspark));
                                    ApplyDeviceMap(this->deviceMap, block_cnt, block_cnt);
                                }
                                seg.spec = nullptr;
                            }
                        }
                        printf("[Warmup] DeepSeek-V4.1 verify: %d requests, %d rows finished in %.3f s.\n", batch, rows,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
                        fflush(stdout);
                    }
                }
            } catch (...) {
                v41CudaGraphWarmingUp = false;
                throw;
            }
            v41CudaGraphWarmingUp = false;
        }
#endif
    }

    // 每个 token 的长期 KV 缓存字节数（压缩 KV + indexer key，按 kv_source 层与 compress_ratio 累加）
    long long DeepSeekV41Model::KVCacheBytesPerToken() const {
        const bool fp8KV = this->kvCacheDataType == DataType::FP8_E4M3;
        const bool fp4KV = this->kvCacheDataType == DataType::FP4_E2M1;
        auto rowBytes = [](int dim, int quantMode, int blockSize) -> long long {
            if (quantMode <= 0) {
                return (long long)dim * 2;                                  // BF16
            }
            return (quantMode == 1 ? dim : dim / 2) + dim / blockSize;
        };
        const long long cmpRow = rowBytes(head_dim_full, fp4KV ? 3 : (fp8KV ? 1 : 0), fp4KV ? 16 : 32);
        const long long idxRow = rowBytes(index_head_dim, fp4KV ? 2 : (fp8KV ? 1 : 0), 32);
        long long bytesPerToken = 0;
        for (int layer = 0; layer < block_cnt; layer++) {
            if (!attentionLayout[layer].writesKV) {
                continue;
            }
            int ratio = std::max(1, attentionLayout[layer].ratio);
            bytesPerToken += cmpRow / ratio;
            if (attentionLayout[layer].computesIndex) {
                bytesPerToken += idxRow / ratio;
            }
        }
        return bytesPerToken;
    }
}
