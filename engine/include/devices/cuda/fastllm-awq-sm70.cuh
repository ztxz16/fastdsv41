#pragma once
// Shared low-bit dispatch must decline Volta before any layout change.
// Only the SM120 backend is built here.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace fastllm {
namespace awq_sm70 {
inline bool Supported() { return false; }
inline void *Prepare(const uint16_t *d_qvals_u16, const half *d_scales, const half *d_zeros,
              int K, int N, int num_groups, int group_size, cudaStream_t stream) { return nullptr; }
inline bool Gemm(void *handle, const half *in, half *out, int tokens, cudaStream_t stream) { return false; }
inline void Free(void *handle) {  }
inline bool Fp8Supported() { return false; }
inline bool PrepareFp8InPlace(uint8_t *weight, const float *blockScales,
                       half **packedScales, int K, int N,
                       int inputBlockSize, int outputBlockSize,
                       cudaStream_t stream) { return false; }
inline bool GemmFp8(const uint8_t *packedWeight, const half *packedScales,
             const half *in, half *out, int tokens, int K, int N,
             int groupSize, cudaStream_t stream) { return false; }
inline bool Nvfp4Supported() { return false; }
inline bool PrepareNvfp4InPlace(uint8_t *storage, size_t storageBytes,
                         int K, int N, cudaStream_t stream) { return false; }
inline bool GemmNvfp4(const uint8_t *storage, const half *in, half *out,
               int tokens, int K, int N, cudaStream_t stream) { return false; }
inline size_t GroupedNvfp4WorkspaceBytes(int K, int N, int experts) { return 0; }
inline size_t ResidentNvfp4WorkspaceBytes(int experts) { return 0; }
inline bool PrepareResidentNvfp4Operands(uint8_t *const *weights, int experts, int K, int N,
                                  void *operands, cudaStream_t stream) { return false; }
inline bool GroupedResidentNvfp4Prepared(void *operands, int experts, int *offsets, int rows,
                                  int K, int N, const half *input, half *output, cudaStream_t stream,
                                  int *inputIdxs = nullptr) { return false; }
inline bool GroupedResidentNvfp4(uint8_t *const *weights, int experts, int *offsets, int rows,
                          int K, int N, const half *input, half *output, void *workspace, cudaStream_t stream,
                          int *inputIdxs = nullptr) { return false; }
inline bool GroupedNvfp4(const uint8_t *const *weights, int experts, const int *offsets,
                  int firstRow, int rows, int K, int N, const half *input,
                  half *output, void *workspace, cudaStream_t stream, bool measureTiles = false) { return false; }
}  
}  
