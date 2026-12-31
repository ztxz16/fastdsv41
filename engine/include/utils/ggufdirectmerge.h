#ifndef FASTLLM_GGUF_DIRECT_MERGE_H
#define FASTLLM_GGUF_DIRECT_MERGE_H

#include "gguf.h"

namespace fastllm {
    // Concatenation uses the source storage layout, independent of quantization
    // type. Conversion, padding/strides and incompatible shapes use the loader's
    // existing per-tensor import/merge path instead.
    bool GetGGUFDirectMergeLayout(const std::vector<const ReadGGUFTask*> &inputs,
                                  std::vector<int> &dims, uint64_t &bytes);
    void ImportCanonicalGGUF(Data &weight, const ggml_tensor &tensor, const std::string &fileName,
                             uint64_t offset);
    // Decode the GGUF storage layout into the compact native MXFP4 layout.
    void PackGGUFMXFP4(const uint8_t *source, uint8_t *codes, uint8_t *scales, size_t blocks);
    void ReadGGUFTensorBytes(const std::string &fileName, uint64_t offset,
                             uint8_t *destination, uint64_t bytes);

}

#endif
