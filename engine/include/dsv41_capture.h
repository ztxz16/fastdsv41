#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace dsv41 {
// Developer-only, single-device warmup. Never armed for serving or after seal.
void beginCapture(const std::string &path);
void endCapture();
bool capturing();
void captureGrouped(int rows, int hidden, int inter, int topk, size_t stride, size_t down,
                    float limit, const void *input, const int *ids, const float *scores,
                    const int *resident, const int *staged, const uint8_t *records,
                    const uint8_t *uploads, const float *partial);
}
