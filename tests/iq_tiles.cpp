#include "ggml-iq-batch.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <cstring>
#include <random>
#include <vector>

// Use the original one-row GGML dot as the oracle. Exercise column
// tails, nonzero starts, discontiguous activations and signed -128.
template<class Weight, class Dot>
static int check(ggml_type type, Dot dot) {
    std::mt19937 rng(1214);
    int checked = 0;
    for (int blocks : {1, 7, 16}) {
        constexpr int cols = 13;
        std::vector<Weight> weights(cols * blocks);
        for (auto &w : weights) {
            auto *p = reinterpret_cast<uint8_t *>(&w);
            for (size_t i = 0; i < sizeof(w); ++i) p[i] = rng();
            const uint16_t scale = 0x2400 + rng() % 0x1800;
            if constexpr (std::is_same_v<Weight, block_iq1_m>) {
                for (int i = 0; i < 4; ++i) {
                    auto &m = w.scales[2 * i + 1];
                    m = (m & 15) | (((scale >> (4 * i)) & 15) << 4);
                }
            } else {
                w.d = scale;
            }
        }
        std::vector<block_q8_K> x(8 * (blocks + 1));
        for (auto &b : x) {
            b.d = float(int(rng() % 2047) - 1023) / 16417.f;
            for (int j = 0; j < QK_K; ++j) {
                b.qs[j] = j % 19 == 0 ? -128 : int(rng() % 256) - 128;
                b.bsums[j / 16] += b.qs[j];
            }
        }
        const void *in[8];
        float values[8][cols], *out[8];
        for (int i = 0; i < 8; ++i) {
            in[i] = x.data() + (7 - i) * (blocks + 1);
            out[i] = values[i];
        }
        const int n = blocks * QK_K;
        assert(!ggml_iq_q8_K_tiles(type, n, weights.data(), in, out, 9, 0, cols));
        for (int rows = 1; rows <= 8; ++rows) {
            for (auto &row : values) for (auto &v : row) v = 42;
            if (!ggml_iq_q8_K_tiles(type, n, weights.data(), in, out, rows, 1, cols - 1)) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__F16C__) && defined(__FMA__)
                assert(false);
#endif
                return 0;
            }
            for (int r = 0; r < 8; ++r) for (int c = 0; c < cols; ++c) {
                float ref = 42;
                if (r < rows && c && c < cols - 1) {
                    dot(n, &ref, 0, weights.data() + c * blocks, 0, in[r], 0, 1);
                    ref += 0.0f;
                    ++checked;
                }
                if (memcmp(&values[r][c], &ref, sizeof(float))) {
                    fprintf(stderr, "type=%d n=%d rows=%d row=%d col=%d: %a != %a\n",
                            int(type), n, rows, r, c, values[r][c], ref);
                    std::abort();
                }
            }
        }
    }
    return checked;
}

int main() {
    int checked = check<block_iq1_s>(GGML_TYPE_IQ1_S, ggml_vec_dot_iq1_s_q8_K);
    checked += check<block_iq1_m>(GGML_TYPE_IQ1_M, ggml_vec_dot_iq1_m_q8_K);
    checked += check<block_iq2_xxs>(GGML_TYPE_IQ2_XXS, ggml_vec_dot_iq2_xxs_q8_K);
    printf("IQ tiles: %d exact comparisons\n", checked);
    return checked ? 0 : 77;
}
