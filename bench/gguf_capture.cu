// Replace just this translation unit in the lab executable. Record after
// launch, before the stream can reuse either the upload ring or scratch.
#include "fastllm-gguf-moe-grouped.cu"
#include "gguf_matrix.h"

namespace gguf_lab {
void save(const Shape &, const uint8_t *const *, const int *, const int *, const int *,
          const void *, const float *, cudaStream_t);
}

namespace fastllm_gguf_mmq::grouped_moe {
void CaptureMatrix(int type, const uint8_t *const *weights, int part, const Workspace &w,
        int experts, int columns, int width, cudaStream_t stream) {
    gguf_lab::save({gguf_lab::Shape::kMagic, type, part, w.inputRows, w.capacity, w.activeRows, experts, columns,
                    width, int(ggml_row_size(ggml_type(type),columns)), sizeof(block_q8_1_mmq)},
                   weights, w.counts, w.offsets, w.tileExperts, w.quantized, w.products, stream);
}
}
