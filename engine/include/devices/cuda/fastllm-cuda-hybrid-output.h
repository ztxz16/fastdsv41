#pragma once
#include "fastllm.h"

// Hybrid output helpers. Unsupported descriptors leave output intact.
bool FastllmCudaHybridHcMeanNorm(const fastllm::Data &input,
    const fastllm::Data &weight, float eps, fastllm::Data &output);
bool FastllmCudaHybridTop1(const fastllm::Data &input, fastllm::Data &output);
// Preserve the BF16 expert sum and the original FP64 mHC residual update.
bool FastllmCudaHybridMoeHcPost(const fastllm::Data &shared, const fastllm::Data &routed,
    const fastllm::Data &residual, const fastllm::Data &post,
    const fastllm::Data &comb, fastllm::Data &output);

// Add one expert's already-weighted BF16 rows to the FP32 accumulator.
// Each row index occurs at most once within an expert.
void FastllmCudaHybridAccumulate(const void *part, float *sum, const int *index,
                                int rows, int cols);

// Reduce the packed BF16 contributions for each token in expert order.
void FastllmCudaHybridReduceExperts(const void *parts, float *sum,
                                    const int *routes, int rows, int cols, int topk);

// Dense rows of FP32 followed by one destination index per row.
void FastllmCudaHybridAddRows(const float *part, float *sum, int rows, int cols);

// SM120/121 only. Pack routed activations directly into the existing MXFP4 GEMM scratch.
bool FastllmCudaHybridMxfp4Projection(const fastllm::Data &input, const fastllm::Data &weight,
    fastllm::Data &output, fastllm::Data &scratch, int rows, const int *index,
    const float *scores, float limit);

namespace fastllm { struct V41RopeParams; }

// Fused eager WoA preparation. A rejected projection leaves the original
// BF16 attention result untouched for the ordinary rotary/linear path.
bool FastllmCudaHybridRotaryWoA(const fastllm::Data &input, const fastllm::Data &weight,
    int groups, int rank, fastllm::Data &output, const fastllm::V41RopeParams &rope, int startPos);
bool FastllmCudaPackRotaryWoA(const fastllm::Data &input, uint8_t *quant, uint8_t *scales,
    int groups, int cols, size_t scaleStride, const fastllm::V41RopeParams &rope, int startPos);

// TP2 native prefill: reduce FP32 partials and replicate one BF16 result.
// On success both partials are consumed; on rejection both remain intact.
bool FastllmCudaHybridReducePair(float *partial, uint16_t *output, int count, int device);
