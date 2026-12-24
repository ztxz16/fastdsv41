#pragma once
#include "gguf.h"

// Canonical IQ2 rows with independently addressed Q8_K activations. Reuse the
// decoded weight fragment while retaining each single-row accumulation order.
void ggml_vec_dot_iq2_q8_K_batch(ggml_type type, int n, const void *weight,
    const void *const *inputs, float *outputs, int rows);

// Canonical IQ1_S/M and IQ2_XXS x Q8_K. Each input/output points to one
// full row. False means unsupported; no output has been modified.
bool ggml_iq_q8_K_tiles(ggml_type type, int n, const void *weight, const void *const *inputs,
                        float *const *dst, int rows, int start, int end);
