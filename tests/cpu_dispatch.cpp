#include "computeutils.h"
#include "mxfp4gemv.h"
#include "utils.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fastllm {
extern CPUInstructInfo cpuInstructInfo;
}

using namespace fastllm;

static void checkExperts() {
    // BF16 ones and packed E2M1 ones, unit E8M0 scale. Exercise both
    // the short-row path and the dequantize + BF16 fallback, with offsets.
    constexpr int m = 4096, k = 32, stride = m / 32 * 17;
    std::vector<uint8_t> weights(k * stride, 0x22);
    for (size_t i = 16; i < weights.size(); i += 17) weights[i] = 127;
    for (int n : {1, 2, 5, 8, 32, 33}) {
        std::vector<uint16_t> input(n * m, 0x3f80);
        std::vector<float> result(n * k, -1);
        for (int j : {0, k / 2}) {
            FastllmGemm(n, m, k, input.data(), 2 * m, weights.data(), stride,
                        result.data(), 4 * k, j, j + k / 2, BFLOAT16, NVFP4_BLOCK_32_E8M0, FLOAT32);
        }
        for (float v : result) assert(v == m);
        if (n == 1 && cpuInstructInfo.hasAVX2) {
            assert(Mxfp4Avx2GemvAvailable());
            Mxfp4GemvInput expanded;
            PrepareMxfp4GemvInput(input.data(), m, expanded);
            std::fill(result.begin(), result.end(), -1);
            RunMxfp4Avx2Gemv(input.data(), expanded, weights.data(), result.data(), m, k);
            for (float v : result) assert(v == m);
        }
    }
}

static void checkScaleTable() {
    // A single nonzero activation selects exactly one packed value.
    constexpr float values[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    constexpr int k = 16 * 251;
    std::vector<uint8_t> weights(k * 17);
    for (int j = 0; j < k; ++j) {
        weights[17 * j] = j % 16;
        weights[17 * j + 16] = 2 + j / 16;
    }
    uint16_t input[32] = {0x3f80};
    std::vector<float> result(k, -1);
    assert(FastllmGemmBFloat16NVFP4Block32E8M0_AVX2(
        input, 64, weights.data(), 17, result.data(), k * 4, 1, 32, k, 0, k));
    for (int j = 0; j < k; ++j) {
        const float value = (j & 8) ? -values[j & 7] : values[j & 7];
        assert(result[j] == std::ldexp(value, 2 + j / 16 - 127));
    }
}

int main(int argc, char **argv) {
    if (argc > 1) {
        assert(!cpuInstructInfo.hasAVX512F);
        assert(std::strcmp(argv[1], cpuInstructInfo.hasAVX2 ? "avx2" : "generic") == 0);
    }
    checkExperts();
    if (cpuInstructInfo.hasAVX2) checkScaleTable();
    constexpr int m = 64, n = 2, k = 7;
    std::vector<float> a(n * m, 1), result(n * k, -1);
    std::vector<uint16_t> b(k * m, 0x3c00);
    MultiThreadLinearFloat32Float16Op(a.data(), b.data(), nullptr, result.data(), n, m, k, 0, k).Run();
    for (float v : result) assert(v == m);
}
