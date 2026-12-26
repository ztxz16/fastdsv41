#pragma once
// Packed MoE prefill on the existing MMQ tile machinery. Included inside
// fastllm_gguf_mmq after mmq_io, the Q8 helpers and imported MMQ definitions.

#include "fastllm-gguf-moe-v41-mmq.cuh"
#include "fastllm-gguf-moe-hybrid-q4.cuh"
#include "fastllm-gguf-moe-hybrid-q2.cuh"

#include "fastllm-gguf-mmq-q2.cuh"
#include "devices/cuda/fastllm-cuda.cuh"

namespace grouped_moe {
constexpr int kTile = FastllmCudaGGUFExpertGroups::tileRows;

// MTP and TP shards can have a Q8_0 K dimension that ends inside a 256-value
// MMA tile. The ordinary loader assumes complete tiles; zero the tail here.
template<int Y, int Warps, bool Check>
__device__ void LoadQ8(const char *x, int *tile, const int &kb0,
                       const int &imax, const int &stride) {
#ifdef INT8_MMA_AVAILABLE
    constexpr int Pitch = MMQ_MMA_TILE_X_K_Q8_0;
    auto *scales = reinterpret_cast<float *>(tile+2*WARP_SIZE);
    const int lane = threadIdx.x, blocks = stride/int(sizeof(block_q8_0));
    for (int row0 = 0; row0 < Y; row0 += Warps) {
        const int row = row0+threadIdx.y;
        const int srcRow = Check ? min(row, imax) : row;
        const auto *weight = reinterpret_cast<const block_q8_0 *>(x+srcRow*stride);
        for (int half = 0; half < 2; ++half) {
            const int block = kb0+lane/8+half*4;
            tile[row*Pitch+lane+half*32] = block < blocks
                ? get_int_b2(weight[block].qs, lane%8) : 0;
        }
        if (lane < 8) scales[row*Pitch+lane] = kb0+lane < blocks
            ? __half2float(weight[kb0+lane].d) : 0.0f;
    }
#else
    NO_DEVICE_CODE;
#endif
}
template<int X, int Y, int Warps, bool Check, ggml_type Type>
struct StreamTraits : mmq_type_traits<X, Y, Warps, Check, Type> {};
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_Q8_0>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q8_0> {
    static constexpr load_tiles_mmq_t load_tiles = LoadQ8<Y, Warps, Check>;
};

// Resident rows can end inside the last 256-column MMA tile.
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_Q5_0>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_Q5_0> {
    static constexpr load_tiles_mmq_t load_tiles = load_tiles_q5_0<Y, Warps, Check, true>;
};
template<int X, int Y, int Warps, bool Check>
struct StreamTraits<X, Y, Warps, Check, GGML_TYPE_MXFP4>
        : mmq_type_traits<X, Y, Warps, Check, GGML_TYPE_MXFP4> {
    static constexpr load_tiles_mmq_t load_tiles = load_tiles_mxfp4<Y, Warps, Check, true>;
};

static size_t Align(size_t x) { return (x+255)&~size_t(255); }
struct Workspace {
    int capacity, inputRows, activeRows;
    int *counts, *offsets, *cursors, *tileExperts, *groupRoutes, *routeGroups, *tileMeta;
    block_q8_1_mmq *quantized;
    float *products;
    size_t bytes;
    Workspace(void *base, int rows, int hidden, int inter, int experts, int topk) : inputRows(rows) {
        const int routes = rows*topk;
        capacity = ((routes+experts*(kTile-1)+kTile-1)/kTile)*kTile;
        activeRows = capacity;
        size_t used = 0;
        auto take = [&](size_t n) -> void * {
            void *p = base ? static_cast<char *>(base)+used : nullptr;
            used += Align(n);
            return p;
        };
        counts = static_cast<int *>(take(experts*sizeof(int)));
        offsets = static_cast<int *>(take((experts+1)*sizeof(int)));
        cursors = static_cast<int *>(take(experts*sizeof(int)));
        tileExperts = static_cast<int *>(take((capacity/kTile)*sizeof(int)));
        groupRoutes = static_cast<int *>(take(capacity*sizeof(int)));
        routeGroups = static_cast<int *>(take(routes*sizeof(int)));
        tileMeta = static_cast<int *>(take(4*sizeof(int)));
        const int padded = ((std::max(hidden, inter)+255)/256)*256;
        quantized = static_cast<block_q8_1_mmq *>(take(
            size_t(capacity)*(padded/128)*sizeof(block_q8_1_mmq)));
        // Gate/up and down are sequential: reuse one product buffer.
        products = static_cast<float *>(take(
            size_t(capacity)*std::max(2*inter, hidden)*sizeof(float)));
        bytes = used;
    }
};

template<ggml_type Type, int Tile = kTile, bool SelectRows = false, bool NativeV41 = false, bool StandardMmq = false>
__global__ void Matmul(const uint8_t *const *weights, int part,
                       const block_q8_1_mmq *input, float *output,
                       const int *counts, const int *offsets, const int *tileExperts,
                       int experts, int columns, int width, int capacity, int stride) {
    if (blockIdx.y*kTile >= offsets[experts]) return;
    const int e = tileExperts[blockIdx.y], begin = offsets[e];
    // Hybrid streaming can contain tiny and busy experts in the same upload.
    // Each expert is handled by exactly one tile width; routing stays padded
    // to 16 rows; Q2_K uses its separate integer-scaled accumulation.
    if constexpr (SelectRows) {
        const int rows = counts[e];
        if constexpr (Tile == 16) { if (rows > 16) return; }
        if constexpr (Tile == 32) { if (rows <= 16 || rows > 32) return; }
        if constexpr (Tile == 64) { if (rows <= 32) return; }
    }
    const int packedTile = blockIdx.y-begin/kTile;
    // Keep the 16-row routing/workspace layout. Only the first CTA of each
    // wider tile computes; this avoids padding every expert to 64 rows.
    if (packedTile%(Tile/kTile)) return;
    const int localTile = packedTile/(Tile/kTile);
    const int padded = ((columns+255)/256)*256;
    if constexpr (StandardMmq) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, StreamTraits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, (Type == GGML_TYPE_Q2_0 ? columns : padded)/ggml_cuda_type_traits<Type>::qk);
    } else if constexpr (SelectRows && !NativeV41 && Type == GGML_TYPE_Q2_K) {
        hybrid_q2_mmq::Compute<Tile>(weights[2*e+part], input+begin,
            output+size_t(begin)*width, padded, width, stride, counts[e], capacity, localTile);
    } else if constexpr (SelectRows && !NativeV41 && Type == GGML_TYPE_Q4_K) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, hybrid_q4_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else if constexpr (NativeV41 && (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q4_K || Type == GGML_TYPE_IQ1_S)) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, native_v41_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else if constexpr (Type == GGML_TYPE_Q2_K || Type == GGML_TYPE_Q4_K) {
        mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, v41_mmq_type_traits, (Tile > kTile)>(
            reinterpret_cast<const char *>(weights[2*e+part]),
            reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
            nullptr, padded, width, stride, padded, counts[e], capacity, width,
            blockIdx.x, localTile, 0, padded/256);
    } else mul_mat_q_process_tile<Type, Tile, MMQ_NWARPS, true, false, StreamTraits, (Tile > kTile)>(
        reinterpret_cast<const char *>(weights[2*e+part]),
        reinterpret_cast<const char *>(input+begin), output+size_t(begin)*width,
        nullptr, padded, width, stride, padded, counts[e], capacity, width,
        blockIdx.x, localTile, 0, (Type == GGML_TYPE_Q2_0 ? columns : padded)/ggml_cuda_type_traits<Type>::qk);
}

template<ggml_type Type, int Tile = kTile, bool SelectRows = false, bool NativeV41 = false, bool StandardMmq = false>
static void LaunchMatrix(const uint8_t *const *weights, int part, Workspace &w,
                          int experts, int columns, int width, cudaStream_t stream) {
    const int device = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    constexpr ggml_type SharedType = Type == GGML_TYPE_Q2_0 ? GGML_TYPE_Q8_0 :
        (!StandardMmq && (Type == GGML_TYPE_Q4_K || (NativeV41 && Type == GGML_TYPE_IQ1_S))) ? GGML_TYPE_Q2_K : Type;
    constexpr bool packedQ2 = !StandardMmq && SelectRows && !NativeV41 && Type == GGML_TYPE_Q2_K;
    const int shared = packedQ2 ? (Tile*MMQ_TILE_Y_K + hybrid_q2_mmq::kOutputTile*MMQ_MMA_TILE_X_K_Q2_K)*sizeof(int)
        : mmq_get_shmem<SharedType>(Tile, get_mmq_y_host(cc), cc);
    static std::once_flag initialized[GGML_CUDA_MAX_DEVICES];
    std::call_once(initialized[device], [shared]() {
        CUDA_CHECK(cudaFuncSetAttribute(Matmul<Type, Tile, SelectRows, NativeV41, StandardMmq>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
    const int outputTile = packedQ2 ? hybrid_q2_mmq::kOutputTile : get_mmq_y_host(cc);
    Matmul<Type, Tile, SelectRows, NativeV41, StandardMmq><<<dim3((width+outputTile-1)/outputTile, w.activeRows/kTile),
        dim3(32, packedQ2 ? hybrid_q2_mmq::kWarps : MMQ_NWARPS), shared, stream>>>(weights, part, w.quantized, w.products,
            w.counts, w.offsets, w.tileExperts, experts, columns, width, w.capacity,
            int(ggml_row_size(Type, columns)));
}

template<ggml_type Type>
static void LaunchNativeMatrix(const uint8_t *const *weights, int part, Workspace &w,
        int experts, int columns, int width, cudaStream_t stream) {
    if (w.inputRows >= FastllmCudaGGUFExpertGroups::wideBatchRows)
        LaunchMatrix<Type, 64, false, true>(weights, part, w, experts, columns, width, stream);
    else LaunchMatrix<Type, 16, false, true>(weights, part, w, experts, columns, width, stream);
}
} // namespace grouped_moe
