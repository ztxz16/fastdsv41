#pragma once

// Included inside the V4.1 kernel namespace. Decode/verify keep their existing
// dispatch; long SM75 prefill reuses unpacked keys and parallelizes the heads.
template<class T>
__global__ void V41IndexerUnpackKeys(const T *keys, const uint8_t *packed,
                                    float *output, int mode, int rowBytes) {
    const int row = blockIdx.x, d = threadIdx.x;
    output[size_t(row) * 128 + d] = packed
        ? V41LoadKvRow(packed + size_t(row) * rowBytes, 128, d, mode)
        : V41Load<T>(keys, size_t(row) * 128 + d);
}

// One warp per 4-head slice, four independent dot products per lane.
// Reuse the key tile across all heads and preserve both FMA orders.
__global__ void V41IndexerPrefillScores(const __nv_bfloat16 *query, const float *keys,
                                       const float *weights, float *output, int candidates,
                                       int ratio, int startPos) {
    const int token = blockIdx.x, first = blockIdx.y * 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int visible = min(candidates, (startPos + token + 1) / ratio);
    if (first >= visible) {
        if (!warp && first + lane < candidates)
            output[size_t(token) * candidates + first + lane] = -INFINITY;
        return;
    }
    __shared__ float keyTile[128][33], q[32][128], dots[32][32];
    for (int i = threadIdx.x; i < 32 * 128; i += 256) {
        const int row = i / 128, d = i % 128;
        keyTile[d][row] = first + row < visible ? keys[size_t(first + row) * 128 + d] : 0.f;
        q[row][d] = __bfloat162float(query[size_t(token) * 32 * 128 + i]);
    }
    __syncthreads();
    float sum[4] = {};
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        const float key = keyTile[d][lane];
#pragma unroll
        for (int h = 0; h < 4; ++h)
            sum[h] += q[warp * 4 + h][d] * key;
    }
#pragma unroll
    for (int h = 0; h < 4; ++h)
        dots[warp * 4 + h][lane] = fmaxf(sum[h], 0.f);
    __syncthreads();
    if (!warp && first + lane < candidates) {
        float score = 0.f;
#pragma unroll
        for (int h = 0; h < 32; ++h)
            score += dots[h][lane] * weights[size_t(token) * 32 + h];
        output[size_t(token) * candidates + first + lane] = first + lane < visible ? score : -INFINITY;
    }
}

static bool V41TryIndexerPrefill(const Data &query, const Data &weights,
                                 const Data &keys, int mode, int ratio, int startPos,
                                 Data &output) {
    if (query.dataType != DataType::BFLOAT16 || query.dims[0] != 1 ||
        query.dims[1] < 128 || query.dims[2] != 32 || keys.dims[0] != 1 ||
        weights.Count(0) != size_t(query.dims[1]) * 32 || ratio <= 0 || startPos < 0 ||
        int64_t(startPos) + query.dims[1] > std::numeric_limits<int>::max() ||
        FastllmCudaRuntimeArch() != 75 || FastllmCudaGraphIsCapturing()) return false;
    const int rows = query.dims[1], candidates = keys.dims[1];
    constexpr size_t budget = 32ull * 1024 * 1024;
    const size_t keyBytes = size_t(candidates) * 128 * sizeof(float);
    if (!keyBytes || keyBytes > budget) return false;
    void *allocation = nullptr;
    if (FastllmCudaTryMalloc(&allocation, keyBytes) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    struct Scratch {
        void *ptr;
        ~Scratch() { if (!FastllmCudaFreeAfterCurrentThreadStream(ptr)) FastllmCudaFree(ptr); }
    } scratch{allocation};
    auto *decoded = static_cast<float *>(allocation);
    const bool packed = keys.dataType == DataType::INT8;
    if (packed || keys.dataType == DataType::BFLOAT16)
        V41IndexerUnpackKeys<<<candidates, 128, 0, cudaStreamPerThread>>>(
            packed ? nullptr : static_cast<const __nv_bfloat16 *>(keys.cudaData),
            packed ? static_cast<const uint8_t *>(keys.cudaData) : nullptr,
            decoded, mode, keys.dims[2]);
    else
        V41IndexerUnpackKeys<<<candidates, 128, 0, cudaStreamPerThread>>>(
            static_cast<const float *>(keys.cudaData), nullptr, decoded, mode, 0);
    FastllmCudaHybridCheck(cudaGetLastError());
    V41IndexerPrefillScores<<<dim3(rows, (candidates + 31) / 32), 256, 0, cudaStreamPerThread>>>(
        static_cast<const __nv_bfloat16 *>(query.cudaData), decoded, static_cast<const float *>(weights.cudaData),
        static_cast<float *>(output.cudaData), candidates, ratio, startPos);
    FastllmCudaHybridCheck(cudaGetLastError());
    return true;
}
