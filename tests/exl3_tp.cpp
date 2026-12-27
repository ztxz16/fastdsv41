#include <cuda_runtime.h>
#include "devices/multicuda/fastllm-multicuda.cuh"
#include "exl3.h"
#include <cassert>
#include <random>

using namespace fastllm;

static constexpr int replicated = -1;

// Compare the effective dense matrices, including both rotations and both
// scales. Reconstructing a shard must not change a single logical weight.
static std::vector<float> dense(const Data &w, const uint8_t *packed) {
    const int n = w.dims.size() == 3 ? w.dims[1] : w.dims[0] / w.blockM;
    const int k = w.dims.back();
    std::vector<float> out(w.blockM * n * k);
    for (int i = 0; i < w.blockM; ++i)
        Exl3Reconstruct(packed + i * Exl3PartBytes(n, k, w.blockK), n, k, w.blockK,
                        out.data() + i * n * k);
    return out;
}

static void check(int bits, int parts, int axis, bool grouped, bool onDevice, DivisionScheme ranges) {
    constexpr int n = 384, k = 512;
    std::vector<int> devices{0, 1};
    Data weight(EXL3), bias;
    weight.blockK = bits;
    weight.blockM = parts;
    weight.Resize(grouped ? std::vector<int>{parts, n, k} : std::vector<int>{parts * n, k});
    weight.Allocate(false);
    std::mt19937 rng(42);
    const size_t stride = Exl3PartBytes(n, k, bits);
    for (int p = 0; p < parts; ++p) {
        auto *data = weight.cpuData + p * stride;
        auto *scale = reinterpret_cast<uint16_t *>(data + stride) - n - k;
        for (auto *q = data; q != reinterpret_cast<uint8_t *>(scale); ++q) *q = rng();
        for (int i = 0; i < n + k; ++i) scale[i] = 0x3400 + rng() % 2048;
    }
    const auto reference = dense(weight, weight.cpuData);
    if (onDevice) {
        weight.isModelWeight = true;
        weight.ToDevice(DataDevice::CUDA, {0}, true);
        assert(weight.cudaData && !weight.cpuData);
    }
    if (axis == replicated) {
        // Replicated immutable projections transfer their physical allocation
        // to the root shard rather than retaining a third copy.
        auto *original = weight.cudaData;
        PrepareMultiCudaReplicatedData(weight, devices, true);
        assert(original && !weight.cudaData && weight.multiDeviceDatas.at(0)->cudaData == original);
    } else {
        if (!grouped) {
            bias.Resize({parts * n});
            bias.Allocate(false);
            for (int i = 0; i < parts * n; ++i) reinterpret_cast<float *>(bias.cpuData)[i] = i + 1;
        }
        assert(SplitMultiCudaWeight(weight, bias, devices, ranges, axis, true, true));
    }
    for (int device : devices) {
        assert(cudaSetDevice(device) == cudaSuccess);
        const Data &shard = *weight.multiDeviceDatas.at(device);
        std::vector<uint8_t> packed(Exl3StorageBytes(shard));
        assert(cudaMemcpy(packed.data(), shard.cudaData, packed.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
        const auto actual = dense(shard, packed.data());
        if (axis == replicated) {
            assert(actual == reference);
            continue;
        }
        std::vector<float> expected;
        const int step = axis ? 1 : k;
        for (int row = 0; row < (axis ? parts * n : 1); ++row) {
            auto start = reference.begin() + row * k;
            for (auto [lo, hi] : ranges.at(device)) {
                expected.insert(expected.end(), start + lo * step, start + hi * step);
            }
        }
        assert(expected == actual);
        if (!grouped) {
            // Row shards take matching bias slices. Column reductions add the bias once.
            std::vector<float> values(shard.dims[0]), wanted;
            const auto &local = *bias.multiDeviceDatas.at(device);
            assert(local.GetBytes() == values.size() * sizeof(float));
            assert(cudaMemcpy(values.data(), local.cudaData, local.GetBytes(), cudaMemcpyDeviceToHost) == cudaSuccess);
            if (axis == 0) {
                for (auto [lo, hi] : ranges.at(device))
                    for (int i = lo; i < hi; ++i) wanted.push_back(i + 1);
            } else {
                for (int i = 0; i < parts * n; ++i) wanted.push_back(device == 0 ? i + 1 : 0);
            }
            assert(values == wanted);
        }
    }
    assert(cudaSetDevice(0) == cudaSuccess);
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) return 77;
    check(5, 2, 0, false, false, {{0, {{0, 128}, {384, 512}}}, {1, {{128, 384}, {512, 768}}}});
    check(6, 1, 1, false, true, {{0, {{0, 128}, {256, 384}}}, {1, {{128, 256}, {384, 512}}}});
    check(8, 3, 0, true, false, {{0, {{0, 384}}}, {1, {{384, 1152}}}});
    // Odd layers rotate the first groups onto the peer. Their scales must
    // survive the handoff even when the GPU source is released at split.
    check(10, 8, 0, true, true, {{0, {{1536, 3072}}}, {1, {{0, 1536}}}});
    check(6, 2, replicated, false, true, {});
    return 0;
}
