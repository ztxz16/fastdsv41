// BF16 TP-local verification on SM120. One CTA consumes a 64-position
// window/compressed-KV tile for eight heads, using the same latent for K and V.
namespace v41_split_attention {
constexpr int Heads = 8;
constexpr int Slots = kMmaNC;
constexpr int Dim = kMmaDim;
struct Tile {
    __nv_bfloat16 keys[Slots][kMmaKvStride], query[kMmaHeads][kMmaKvStride];
    __nv_bfloat16 probability[kMmaHeads][kMmaPStride];
    float score[kMmaHeads][Slots];
    int valid[Slots];
};

__global__ void V41SplitAttentionPartial(const V41AttentionDescriptor *rows, int window,
                                          float scale, float *partials, float2 *stats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    V41DependencyWait();
    V41DependencyLaunch();
    extern __shared__ char splitAttentionShared[];
    auto &tile = *reinterpret_cast<Tile *>(splitAttentionShared);
    const auto &row = rows[blockIdx.x];
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    for (int i = thread; i < Slots * (Dim / 8); i += blockDim.x) {
        const int slot = i / (Dim / 8), column = i % (Dim / 8) * 8;
        const int candidate = blockIdx.z * Slots + slot;
        const __nv_bfloat16 *key = nullptr;
        if (candidate < window) {
            const int position = row.startPos - window + 1 + candidate;
            const int begin = row.startPos - row.chunkOffset;
            if (position >= 0)
                key = position >= begin ? row.chunkKV + size_t(position - begin) * Dim :
                                          row.ringKV + size_t(position % window) * Dim;
        } else if (candidate - window < row.topWidth && row.indices) {
            const int id = row.indices[candidate - window];
            if (id >= 0 && id < row.cap) key = row.compressedKV + size_t(id) * Dim;
        }
        if (column == 0) tile.valid[slot] = key != nullptr;
        V41CopyAsync16(&tile.keys[slot][column], key ? key + column : row.q, key != nullptr);
    }
    for (int i = thread; i < kMmaHeads * (Dim / 8); i += blockDim.x) {
        const int head = i / (Dim / 8), column = i % (Dim / 8) * 8;
        V41CopyAsync16(&tile.query[head][column], head < Heads ? row.q + head * Dim + column : row.q,
                       head < Heads);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    // Alternate accumulators exactly as in the materialized QK kernel.
    float even[4]{}, odd[4]{};
    const int queryRow = lane % 16, queryCol = lane / 16 * 8;
    const int keyRow = warp * 8 + lane % 8, keyCol = lane / 8 % 2 * 8;
#pragma unroll 2
    for (int k = 0; k < Dim; k += 32) {
        uint32_t a[4], b[2];
        V41LdmX4(a, &tile.query[queryRow][k + queryCol]);
        V41LdmX2(b, &tile.keys[keyRow][k + keyCol]);
        V41MmaBf16(even, a, b);
        V41LdmX4(a, &tile.query[queryRow][k + 16 + queryCol]);
        V41LdmX2(b, &tile.keys[keyRow][k + 16 + keyCol]);
        V41MmaBf16(odd, a, b);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        tile.score[lane / 4 + i / 2 * 8][warp * 8 + lane % 4 * 2 + i % 2] = even[i] + odd[i];
    __syncthreads();

    const int head = thread / 16, sub = thread % 16;
    const size_t tileBase = (size_t(blockIdx.x) * gridDim.z + blockIdx.z) * Heads;
    float logits[Slots / 16], peak = -INFINITY, denominator = 0.f;
#pragma unroll
    for (int i = 0; i < Slots / 16; ++i) {
        const int slot = sub + i * 16;
        logits[i] = tile.valid[slot] ? tile.score[head][slot] * scale : -INFINITY;
        peak = fmaxf(peak, logits[i]);
    }
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
#pragma unroll
    for (int i = 0; i < Slots / 16; ++i) {
        const int slot = sub + i * 16;
        const float p = tile.valid[slot] ? __expf(logits[i] - peak) : 0.f;
        denominator += p;
        tile.probability[head][slot] = __float2bfloat16_rn(p);
    }
#pragma unroll
    for (int offset = 8; offset; offset /= 2)
        denominator += __shfl_xor_sync(0xffffffff, denominator, offset);
    if (sub == 0 && head < Heads) stats[tileBase + head] = make_float2(peak, denominator);
    __syncthreads();

    float acc[8][4]{};
#pragma unroll
    for (int k = 0; k < Slots; k += 16) {
        uint32_t a[4];
        V41LdmX4(a, &tile.probability[queryRow][k + queryCol]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            uint32_t b[2];
            V41LdmX2T(b, &tile.keys[k + lane % 16][warp * 64 + n * 8]);
            V41MmaBf16(acc[n], a, b);
        }
    }
    float *out = partials + (tileBase + lane / 4) * Dim + warp * 64 + lane % 4 * 2;
#pragma unroll
    for (int n = 0; n < 8; ++n)
        *reinterpret_cast<float2 *>(out + n * 8) = make_float2(acc[n][0], acc[n][1]);
#endif
}

__global__ void V41SplitAttentionMerge(const V41AttentionDescriptor *rows, int tiles,
                                        const float *sink, const float *partials, const float2 *stats) {
    V41DependencyWait();
    V41DependencyLaunch();
    const int head = blockIdx.y, column = blockIdx.z * blockDim.x + threadIdx.x;
    const size_t base = size_t(blockIdx.x) * tiles * Heads + head;
    float peak = sink[head];
    for (int k = 0; k < tiles; ++k) peak = fmaxf(peak, stats[base + k * Heads].x);
    float denominator = __expf(sink[head] - peak), sum = 0.f;
    for (int k = 0; k < tiles; ++k) {
        const size_t index = base + k * Heads;
        const float2 local = stats[index];
        const float weight = __expf(local.x - peak);
        denominator += local.y * weight;
        sum = fmaf(weight, partials[index * Dim + column], sum);
    }
    rows[blockIdx.x].output[head * Dim + column] = __float2bfloat16_rn(sum / denominator);
}
} // namespace v41_split_attention
