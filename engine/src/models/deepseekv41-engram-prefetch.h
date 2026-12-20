#pragma once

#include "devices/disk/diskdevice.h"
#include "utils.h"
#include <array>
#include <future>
#include <thread>
#include <cmath>
#include <limits>

namespace fastllm {
namespace v41_engram_detail {

// Synchronous decode and background prefetch must round native rows identically.
// Index by (E8M0 scale, E4M3 value) instead of evaluating ldexp per element.
inline void DecodeNativeRow(const uint8_t *src, const uint8_t *scales, int scaleCols,
                            int scaleBlock, uint16_t *out) {
    static const auto decode = [] {
        std::array<std::array<uint16_t, 256>, 256> table;
        FP8E4M3ToFP32Manager fp8;
        for (int s = 0; s < 256; ++s) {
            const float scale = s == 255 ? std::numeric_limits<float>::quiet_NaN() : std::ldexp(1.0f, s - 127);
            for (int v = 0; v < 256; ++v)
                table[s][v] = Float32ToBFloat16RNEBits(s == 255 ? scale : fp8.dict[v] * scale);
        }
        return table;
    }();
    for (int block = 0; block < scaleCols; ++block) {
        const auto &lut = decode[scales[block]];
        for (int j = block * scaleBlock; j < (block + 1) * scaleBlock; ++j)
            out[j] = lut[src[j]];
    }
}

// CPU-only gather for a request-owned prefetch worker. It never enters the
// executor or the shared NUMA MoE conversion pool. Tickets own both I/O buffers.
inline void GatherNativeRows(const uint8_t *values, const uint8_t *scales,
        DiskEmbeddingRowReader *valueReader, DiskEmbeddingRowReader *scaleReader,
        int64_t tableRows, int dim, int scaleBlock,
        const std::vector<int64_t> &rows, uint16_t *dst) {
    AssertInFastLLM(dim > 0 && scaleBlock > 0 && dim % scaleBlock == 0,
                    "DeepSeekV41: invalid native Engram row shape.");
    const bool disk = valueReader != nullptr && scaleReader != nullptr;
    AssertInFastLLM(disk || (values != nullptr && scales != nullptr),
                    "DeepSeekV41: native Engram prefetch storage unavailable.");
    const int scaleCols = dim / scaleBlock;
    std::vector<int32_t> indices;
    indices.reserve(rows.size());
    for (int64_t row : rows) {
        AssertInFastLLM(row >= 0 && row < tableRows && row <= INT32_MAX,
                        "DeepSeekV41: native Engram hash out of range.");
        indices.push_back(int32_t(row));
    }
    DiskEmbeddingRowReader::Ticket valueRead, scaleRead;
    if (disk) {
        // Submit both reads before waiting; they have separate bounded pools.
        valueRead = valueReader->ReadAsync(indices);
        scaleRead = scaleReader->ReadAsync(indices);
        const auto &rawValues = valueRead.values.get();
        const auto &rawScales = scaleRead.values.get();
        AssertInFastLLM(rawValues.size() == rows.size() * dim &&
                        rawScales.size() == rows.size() * scaleCols,
                        "DeepSeekV41: native Engram prefetch row size mismatch.");
        values = rawValues.data();
        scales = rawScales.data();
    }
    auto gather = [&](size_t first, size_t end) {
        for (size_t i = first; i < end; ++i) {
            const size_t source = disk ? i : size_t(rows[i]);
            const uint8_t *src = values + source * dim;
            const uint8_t *sc = scales + source * scaleCols;
            uint16_t *out = dst + i * dim;
            DecodeNativeRow(src, sc, scaleCols, scaleBlock, out);
        }
    };
    // Use private workers so asynchronous prefetch never waits on the model's NUMA pool.
    const size_t bytes = rows.size() * dim * sizeof(uint16_t);
    const unsigned workers = std::max(
        1u, std::min<unsigned>({8u, std::thread::hardware_concurrency(), unsigned(bytes / (8u << 20))}));
    std::vector<std::future<void>> pending;
    for (unsigned i = 1; i < workers; ++i)
        pending.emplace_back(
            std::async(std::launch::async, gather, rows.size() * i / workers, rows.size() * (i + 1) / workers));
    gather(0, rows.size() / workers);
    for (auto &job : pending)
        job.get();
}

} // namespace v41_engram_detail
} // namespace fastllm
