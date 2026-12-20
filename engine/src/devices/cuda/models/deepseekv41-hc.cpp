#include "devices/cuda/deepseekv41-fusion.h"
#include "devices/cuda/fastllm-fp8-auxiliary.h"
#include "../../../models/deepseekv41_execution.h"
#include "utils.h"
#include "fastllm-cuda.cuh"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>

namespace fastllm {
    bool TryCudaV41PrefillHcMixTp(const Data &input, Data &hcFn, Data &hcScale, Data &hcBase,
                          int hcMult, int sinkhornIters, float eps, float normEps,
                          Data &pre, Data &post, Data &comb) {
        // A metadata-only replicated root often names just its first GPU.
        // The replica map, not root.dataDeviceIds, defines the participating ranks.
        std::vector<int> devices;
        if (input.multiDeviceData && input.IsTensorParallelReplicated()) {
            for (const auto &entry : input.multiDeviceDatas) devices.push_back(entry.first);
        }
        if (devices.size() < 2 || !input.multiDeviceData || !input.IsTensorParallelReplicated() ||
            input.dims.size() != 4 || input.dims[0] != 1 || hcMult != 4 ||
            input.dims[2] != hcMult || input.dims[1] < (int)devices.size() * 256 ||
            (input.dataType != DataType::BFLOAT16 && input.dataType != DataType::FLOAT16 &&
             input.dataType != DataType::FLOAT32) || FastllmCudaGraphIsCapturingFast() ||
            V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH")) return false;
        for (const Data *data : {&input, (const Data *)&hcFn, (const Data *)&hcScale, (const Data *)&hcBase}) {
            if (!data->multiDeviceData || !data->IsTensorParallelReplicated()) return false;
            for (int device : devices) {
                auto it = data->multiDeviceDatas.find(device);
                if (it == data->multiDeviceDatas.end() || !it->second || !it->second->cudaData ||
                    it->second->dims != data->dims) return false;
            }
        }
        // Collective counts are signed ints; use wide arithmetic before
        // selecting the optional partitioned path.
        const int tokens = input.dims[1];
        const int64_t rows = ((int64_t)tokens + devices.size() - 1) / devices.size();
        if (rows * devices.size() > INT_MAX || rows * hcMult * hcMult > INT_MAX) return false;
        if (!FastllmInitNccl(devices)) return false;
        const int perRank = (int)rows, padded = perRank * devices.size();
        V41AllocLike(pre, DataType::FLOAT32, {1, padded, hcMult}, input, devices);
        V41AllocLike(post, DataType::FLOAT32, {1, padded, hcMult}, input, devices);
        V41AllocLike(comb, DataType::FLOAT32, {1, padded, hcMult, hcMult}, input, devices);
        auto viewRows = [](Data &view, const Data &parent, int first, int count) {
            view.FakeFrom(parent, (size_t)first * parent.strides[1] * parent.unitSize);
            auto dims = parent.dims; dims[1] = count;
            view.expansionDims.clear(); view.Resize(dims);
            view.expansionDims = dims; view.expansionSize = view.Count(0);
            view.expansionBytes = view.GetBytes();
        };
        bool dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            const int begin = rank * perRank, count = std::min(perRank, tokens - begin);
            Data x, p, s, c;
            viewRows(x, *input.multiDeviceDatas.at(device), begin, count);
            viewRows(p, *pre.multiDeviceDatas.at(device), begin, count);
            viewRows(s, *post.multiDeviceDatas.at(device), begin, count);
            viewRows(c, *comb.multiDeviceDatas.at(device), begin, count);
            if (count < perRank) {
                for (Data *output : {&pre, &post, &comb}) {
                    Data &local = *output->multiDeviceDatas.at(device);
                    FastllmCudaMemset0((float *)local.cudaData + (size_t)(begin + count) * local.strides[1],
                        (size_t)(perRank - count) * local.strides[1] * sizeof(float));
                }
            }
            bool ok = FastllmCudaDeepSeekV41HcMix(x, *hcFn.multiDeviceDatas.at(device),
                *hcScale.multiDeviceDatas.at(device), *hcBase.multiDeviceDatas.at(device),
                hcMult, sinkhornIters, eps, normEps, p, s, c);
            AssertInFastLLM(ok, "DeepSeekV41 prefill HC query partition failed.");
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 prefill HC dispatch failed.");
        dispatched = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
            bool ok = true;
            for (Data *output : {&pre, &post, &comb}) {
                Data &local = *output->multiDeviceDatas.at(device);
                const int count = perRank * local.strides[1];
                const bool gathered = FastllmNcclAllGather((float *)local.cudaData + (size_t)rank * count,
                    local.cudaData, count, (int)DataType::FLOAT32, device);
                ok = gathered && ok;
            }
            AssertInFastLLM(ok, "DeepSeekV41 prefill HC all-gather failed.");
        });
        AssertInFastLLM(dispatched, "DeepSeekV41 prefill HC gather dispatch failed.");
        for (Data *output : {&pre, &post, &comb}) {
            for (int device : devices) {
                auto dims = output->multiDeviceDatas.at(device)->dims; dims[1] = tokens;
                output->multiDeviceDatas.at(device)->Resize(dims);
            }
            V41SyncRootFromReplica(*output, devices);
        }
        return true;
    }

    // 融合 kernel 是**直接调用**的，不经过执行器，所以不会像普通算子那样自动把
    // 输入搬到本层所属的卡上。按层切分时，stage 边界那一层的 hidden / pre 还在
    // 上一张卡，而本层的 norm 权重已经加载到下一张卡，混着用直接触发
    // Warp MMU Fault（现场会以 "moving bias to device" 之类的无关报错浮现）。
    // 因此只有当所有张量都和当前 CUDA 设备一致时才走融合路径。
    // 用 dataDeviceIds 判断而不是 cudaPointerGetAttributes：后者每次都是一次
    // runtime 调用，这个函数每层要走两次。
    static bool V41FusedPreNormSameDevice(const Data &input, const Data &pre, const Data &normWeight) {
        const int current = FastllmCudaGetDevice();
        if (current < 0) {
            return false;
        }
        auto deviceOf = [](const Data &data) -> int {
            if (data.dataDevice != DataDevice::CUDA || data.dataDeviceIds.empty()) {
                return -1;
            }
            return data.dataDeviceIds[0];
        };
        if (deviceOf(input) != current || deviceOf(pre) != current) {
            return false;
        }
        // 还在 CPU 上的 norm 权重会被 kernel 内部搬到当前卡，是安全的
        const int weightDevice = deviceOf(normWeight);
        return weightDevice < 0 || weightDevice == current;
    }

    static bool V41FusedHcPreNormEnabled() {
        return !V41EnvFlag("FASTLLM_DSV41_REFERENCE_MATH") &&
            !V41EnvFlag("FASTLLM_DSV41_LEGACY_HCMIX") &&
            !V41EnvFlag("FASTLLM_DSV41_LEGACY_HCMIX_DECODE") &&
            !V41EnvFlag("FASTLLM_DSV41_DISABLE_HCPRENORM");
    }

    bool TryCudaV41HcApplyPreNorm(const Data &input, const Data &pre, Data &normWeight, float eps,
                               Data &output) {
        static const bool disableFused = V41EnvFlag("FASTLLM_DSV41_DISABLE_HCPRENORM");
        if (!disableFused && input.multiDeviceData && input.IsTensorParallelReplicated() &&
            pre.multiDeviceData && pre.IsTensorParallelReplicated() &&
            input.dataType == DataType::BFLOAT16 && input.dims.size() == 4 &&
            pre.dataType == DataType::FLOAT32 && normWeight.dataType == DataType::FLOAT32) {
            // A replicated root may advertise only its primary device;
            // the replica map is the complete TP group.
            std::vector<int> devices;
            for (const auto &replica : input.multiDeviceDatas) devices.push_back(replica.first);
            bool compatible = !devices.empty();
            for (int device : devices) {
                const auto xi = input.multiDeviceDatas.find(device), pi = pre.multiDeviceDatas.find(device);
                compatible &= xi != input.multiDeviceDatas.end() && xi->second && xi->second->cudaData &&
                              pi != pre.multiDeviceDatas.end() && pi->second && pi->second->cudaData;
            }
            if (compatible) {
                if (!normWeight.multiDeviceData)
                    PrepareMultiCudaReplicatedData(normWeight, devices, true);
                compatible = normWeight.IsTensorParallelReplicated();
                for (int device : devices) {
                    const auto wi = normWeight.multiDeviceDatas.find(device);
                    compatible &= wi != normWeight.multiDeviceDatas.end() && wi->second && wi->second->cudaData;
                }
            }
            if (compatible) {
                V41AllocLike(output, DataType::BFLOAT16,
                    {input.dims[0], input.dims[1], input.dims[3]}, input, devices);
                std::vector<int> ok(devices.size(), 0);
                const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                    ok[rank] = FastllmCudaDeepSeekV41HcPreNorm(*input.multiDeviceDatas.at(device),
                        *pre.multiDeviceDatas.at(device), *normWeight.multiDeviceDatas.at(device),
                        eps, *output.multiDeviceDatas.at(device));
                });
                if (submitted && std::all_of(ok.begin(), ok.end(), [](int v) { return v != 0; })) return true;
            }
        }
        if (!disableFused && input.dataDevice == DataDevice::CUDA && !input.multiDeviceData &&
            V41FusedPreNormSameDevice(input, pre, normWeight) &&
            FastllmCudaDeepSeekV41HcPreNorm(input, pre, normWeight, eps, output)) {
            return true;
        }
        return false;
    }

    bool TryCudaV41HcMixPreNorm(const Data &input, const Data &previousPre, Data &fn, Data &scale,
                             Data &base, Data &normWeight, int hcMult, int iters, float mixEps,
                             float normEps, Data &pre, Data &post, Data &comb, Data &output,
                             Data *quantizedOutput, bool decodeGraph) {
        const bool eligible = V41FusedHcPreNormEnabled() && hcMult == 4 &&
            input.dataType == DataType::BFLOAT16 && input.dims.size() == 4 &&
            input.dims[0] * input.dims[1] > 0 && input.dims[0] * input.dims[1] <= (decodeGraph ? 192 : 15) &&
            input.dims[3] >= 4096 && input.dims[3] <= 8192 && !(input.dims[3] & 1);
        if (eligible && input.multiDeviceData && input.IsTensorParallelReplicated() &&
            previousPre.multiDeviceData && previousPre.IsTensorParallelReplicated()) {
            std::vector<int> devices;
            for (const auto &replica : input.multiDeviceDatas) devices.push_back(replica.first);
            bool compatible = !devices.empty();
            for (Data *w : {&fn, &scale, &base, &normWeight}) {
                if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
                compatible &= w->IsTensorParallelReplicated() && w->dataType == DataType::FLOAT32;
            }
            const Data *inputs[] = {&input, &previousPre, &fn, &scale, &base, &normWeight};
            for (int device : devices) {
                for (const Data *v : inputs) {
                    auto it = v->multiDeviceDatas.find(device);
                    compatible &= it != v->multiDeviceDatas.end() && it->second && it->second->cudaData;
                }
            }
            if (compatible) {
                const int b = input.dims[0], n = input.dims[1];
                V41AllocLike(pre, DataType::FLOAT32, {b, n, 4}, input, devices);
                V41AllocLike(post, DataType::FLOAT32, {b, n, 4}, input, devices);
                V41AllocLike(comb, DataType::FLOAT32, {b, n, 4, 4}, input, devices);
                V41AllocLike(output, DataType::BFLOAT16, {b, n, input.dims[3]}, input, devices);
                if (quantizedOutput != nullptr)
                    V41AllocLike(*quantizedOutput, DataType::BFLOAT16, {b, n, input.dims[3]}, input, devices);
                std::vector<int> ok(devices.size(), 0);
                const bool submitted = MultiCudaRunDeviceCallbacks(devices, [&](int rank, int device) {
                    ok[rank] = FastllmCudaDeepSeekV41HcMixPreNorm(*input.multiDeviceDatas.at(device),
                        *previousPre.multiDeviceDatas.at(device), *fn.multiDeviceDatas.at(device),
                        *scale.multiDeviceDatas.at(device), *base.multiDeviceDatas.at(device),
                        *normWeight.multiDeviceDatas.at(device), iters, mixEps, normEps,
                        *pre.multiDeviceDatas.at(device), *post.multiDeviceDatas.at(device),
                        *comb.multiDeviceDatas.at(device), *output.multiDeviceDatas.at(device),
                        quantizedOutput != nullptr ? quantizedOutput->multiDeviceDatas.at(device) : nullptr);
                });
                if (submitted && std::all_of(ok.begin(), ok.end(), [](int v) { return v != 0; }))
                    return true;
            }
        }
        if (eligible && !input.multiDeviceData &&
            V41FusedPreNormSameDevice(input, previousPre, normWeight) &&
            FastllmCudaDeepSeekV41HcMixPreNorm(input, previousPre, fn, scale, base, normWeight,
                iters, mixEps, normEps, pre, post, comb, output, quantizedOutput))
            return true;
        return false;
    }

    bool TryCudaV41HcPostMixPreNorm(Data &input, Data &residual, Data &previousPre,
            Data &previousPost, Data &previousComb, Data &fn, Data &scale, Data &base,
            Data &normWeight, int hcMult, int iters, float mixEps, float normEps,
            Data &hidden, Data &pre, Data &post, Data &comb, Data &output,
            Data *quantizedOutput, int sequenceLength) {
        if (sequenceLength == 1 && FastllmCudaRuntimeArch() != 103) return false;
        if (!V41FusedHcPreNormEnabled() || hcMult != 4 ||
            residual.dataType != DataType::BFLOAT16 || residual.dims.size() != 4 ||
            residual.dims[2] != 4 || residual.dims[0] <= 0 || residual.dims[1] <= 0)
            return false;
        const int64_t tokens = (int64_t)residual.dims[0] * residual.dims[1];
        const int d = residual.dims[3];
        if (tokens < 1 || tokens > kV41Sm120SharedExpertRows || d < 4096 || d > 8192 || d % 1024) return false;
        if (tokens > 8 && (d != 5120 || FastllmCudaRuntimeArch() != 120)) return false;
        // Larger rows need enough tokens to amortize fused-post register use.
        if (d > 6144 && tokens <= 6) return false;
        std::vector<int> devices;
        if (residual.multiDeviceData) {
            if (!residual.IsTensorParallelReplicated()) return false;
            for (const auto &entry : residual.multiDeviceDatas) devices.push_back(entry.first);
            if (devices.empty()) return false;
            for (Data *w : {&fn, &scale, &base, &normWeight})
                if (!w->multiDeviceData) PrepareMultiCudaReplicatedData(*w, devices, true);
        } else {
            if (residual.dataDevice != DataDevice::CUDA ||
                residual.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()}) return false;
            for (Data *w : {&fn, &scale, &base, &normWeight}) {
                if (w->multiDeviceData) return false;
                w->ToDevice(DataDevice::CUDA, residual.dataDeviceIds, true);
            }
        }
        for (Data *v : {&input, &residual, &previousPre, &previousPost, &previousComb,
                        &fn, &scale, &base, &normWeight}) {
            if (v->dataType != (v == &input || v == &residual ? DataType::BFLOAT16 : DataType::FLOAT32))
                return false;
            if (devices.empty()) {
                if (v->multiDeviceData || !v->cudaData || v->dataDeviceIds != residual.dataDeviceIds)
                    return false;
            } else {
                if (!v->multiDeviceData || !v->IsTensorParallelReplicated()) return false;
                for (int device : devices) {
                    auto it = v->multiDeviceDatas.find(device);
                    if (it == v->multiDeviceDatas.end() || !it->second || !it->second->cudaData)
                        return false;
                }
            }
        }
        const int b = residual.dims[0], n = residual.dims[1];
        V41AllocLike(hidden, DataType::BFLOAT16, residual.dims, residual, devices);
        V41AllocLike(pre, DataType::FLOAT32, {b, n, 4}, residual, devices);
        V41AllocLike(post, DataType::FLOAT32, {b, n, 4}, residual, devices);
        V41AllocLike(comb, DataType::FLOAT32, {b, n, 4, 4}, residual, devices);
        V41AllocLike(output, DataType::BFLOAT16, {b, n, d}, residual, devices);
        if (quantizedOutput)
            V41AllocLike(*quantizedOutput, DataType::BFLOAT16, {b, n, d}, residual, devices);
        auto local = [&](Data &v, int device) -> Data & {
            return devices.empty() ? v : *v.multiDeviceDatas.at(device);
        };
        const auto ranks = devices.empty() ? residual.dataDeviceIds : devices;
        std::vector<int> ok(ranks.size());
        auto run = [&](int rank, int device) {
            if (quantizedOutput) {
                ok[rank] = FastllmCudaDeepSeekV41HcPostMixPreNormQuantized(local(input, device), local(residual, device),
                    local(previousPre, device), local(previousPost, device), local(previousComb, device),
                    local(fn, device), local(scale, device), local(base, device), local(normWeight, device),
                    iters, mixEps, normEps, local(hidden, device), local(pre, device), local(post, device),
                    local(comb, device), local(output, device), local(*quantizedOutput, device));
            } else {
                ok[rank] = FastllmCudaDeepSeekV41HcPostMixPreNorm(local(input, device), local(residual, device),
                    local(previousPre, device), local(previousPost, device), local(previousComb, device),
                    local(fn, device), local(scale, device), local(base, device), local(normWeight, device),
                    iters, mixEps, normEps, local(hidden, device), local(pre, device), local(post, device),
                    local(comb, device), local(output, device));
            }
        };
        if (devices.empty()) run(0, ranks[0]);
        else if (!MultiCudaRunDeviceCallbacks(devices, run)) return false;
        return std::all_of(ok.begin(), ok.end(), [](int value) { return value != 0; });
    }
}
