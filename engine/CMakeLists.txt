# Extracted from the optimized 1214 CUDA build. All paths are source-relative.
add_library(dsv41_engine SHARED
    # Submit the longest nvcc compilations first on small Ninja pools.
    src/devices/cuda/moe/fastllm-moe-gguf-cache.cu
    src/devices/cuda/models/naive-n05-kernels.cu
    src/dsv41_io.cpp
    src/devices/verify_plan.cpp
    src/dsv41_capture.cpp
    src/models/yarn.cpp
    fastkv/src/buffer_pool.cpp
    fastkv/src/core.cpp
    fastkv/src/host_cache.cpp
    fastkv/src/network.cpp
    fastkv/src/prefix_cache.cpp
    fastkv/src/rdma.cpp
    fastkv/src/routing.cpp
    src/blocks/attentionpagedblock.cpp
    src/blocks/cudanvfp4block.cpp
    src/blocks/cudarmsnormsmalllinearblock.cpp
    src/blocks/embeddingblock.cpp
    src/blocks/linearaddblock.cpp
    src/blocks/linearswiglublock.cpp
    src/blocks/llmsamplingblock.cpp
    src/blocks/mergemoeblock.cpp
    src/blocks/mlpblock.cpp
    src/contextconfig.cpp
    src/device.cpp
    src/devices/cpu/amx.cpp
    src/devices/cpu/avx2.cpp
    src/devices/cpu/avx512bf16.cpp
    src/devices/cpu/avx512f.cpp
    src/devices/cpu/avx512vnni.cpp
    src/devices/cpu/cpudevice.cpp
    src/devices/cpu/cpudevicebatch.cpp
    src/devices/cpu/deepseekv41ops.cpp
    src/devices/cpu/deepseekv4ops.cpp
    src/devices/cpu/kimi_k3_ops.cpp
    src/devices/cpu/linear.cpp
    src/devices/cpu/qwen4ops.cpp
    src/devices/cuda/attention/fastllm-attention-output.cu
    src/devices/cuda/attention/fastllm-attention-workspace.cu
    src/devices/cuda/attention/fastllm-attention.cu
    src/devices/cuda/attention/fastllm-hybrid-dsa.cu
    src/devices/cuda/attention/fastllm-mla-paged.cu
    src/devices/cuda/attention/fastllm-paged-attention-fp16-bf16.cu
    src/devices/cuda/attention/fastllm-paged-attention-fp4-bf16.cu
    src/devices/cuda/attention/fastllm-paged-attention-fp4-fp16.cu
    src/devices/cuda/attention/fastllm-paged-attention-fp8.cu
    src/devices/cuda/attention/fastllm-paged-attention.cu
    src/devices/cuda/attention/fastllm-paged-cache.cu
    src/devices/cuda/attention/paged/fastllm-paged-attention-native.cu
    src/devices/cuda/cudadevice.cpp
    src/devices/cuda/cudadevicebatch.cpp
    src/devices/cuda/cudaworkspace.cpp
    src/devices/cuda/fastllm-cuda-mtp.cu
    src/devices/cuda/fastllm-cuda-sampling.cu
    src/devices/cuda/fastllm-cuda-speculative-sampling.cu
    src/devices/cuda/fastllm-cuda-vision.cu
    src/devices/cuda/fastllm-cuda.cu
    src/devices/cuda/fastllm-ggml-cuda.cu
    src/devices/cuda/fastllm-gguf-dequant.cu
    src/devices/cuda/fastllm-gguf-mmvq-iq.cu
    src/devices/cuda/fastllm-gguf-mmvq-k.cu
    src/devices/cuda/fastllm-gguf-mmvq-q.cu
    src/devices/cuda/fastllm-gguf-planar-mixed.cu
    src/devices/cuda/fastllm-gguf-planar.cu
    src/devices/cuda/fastllm-gguf-t8-extended-iq2.cu
    src/devices/cuda/fastllm-gguf-t8-extended-iq3.cu
    src/devices/cuda/fastllm-gguf-t8-extended-q2_k.cu
    src/devices/cuda/fastllm-gguf-t8-extended.cu
    src/devices/cuda/fastllm-gguf-t8-tiled.cu
    src/devices/cuda/fastllm-hybrid-output.cu
    src/devices/cuda/fastllm-kvmem.cu
    src/devices/cuda/fastllm-norm.cu
    src/devices/cuda/fastllm-router.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-linear-w8a8-sm120.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq1.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq2.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-iq3_iq4.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-k.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-output.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq-q.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-iq1.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-iq2.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmvq-q.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-moe-grouped.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-moe-stream.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-moe-w8a8-sm120.cu
    src/devices/cuda/linear/fastllm-basalt-i8-sm120.cu
    src/devices/cuda/linear/fastllm-bf16-attention-sm120.cu
    src/devices/cuda/linear/fastllm-compact-nvfp4-marlin.cu
    src/devices/cuda/linear/fastllm-decode-dense.cu
    src/devices/cuda/linear/fastllm-decode-linear.cu
    src/devices/cuda/linear/fastllm-disk-mxfp4-marlin.cu
    src/devices/cuda/linear/fastllm-fp8-general-fusions.cu
    src/devices/cuda/linear/fastllm-fp8-hc-shared.cu
    src/devices/cuda/linear/fastllm-fp8-linear-add.cu
    src/devices/cuda/linear/fastllm-fp8-multi-gdn.cu
    src/devices/cuda/linear/fastllm-fp8-scaled-half-sm120.cu
    src/devices/cuda/linear/fastllm-fp8-small-sm120.cu
    src/devices/cuda/linear/fastllm-hybrid-bf16.cu
    src/devices/cuda/linear/fastllm-linear-bf16.cu
    src/devices/cuda/linear/fastllm-linear-exl3-maya.cu
    src/devices/cuda/linear/fastllm-exl3-direct.cu
    src/devices/cuda/linear/fastllm-linear-exl3.cu
    src/devices/cuda/linear/fastllm-linear-fp16.cu
    src/devices/cuda/linear/fastllm-linear-fp32.cu
    src/devices/cuda/linear/fastllm-linear-fp8-cutlass.cu
    src/devices/cuda/linear/fastllm-linear-fp8-marlin.cu
    src/devices/cuda/linear/fastllm-linear-fp8-mxfp8.cu
    src/devices/cuda/linear/fastllm-linear-fp8.cu
    src/devices/cuda/linear/fastllm-linear-int4.cu
    src/devices/cuda/linear/fastllm-linear-int4group.cu
    src/devices/cuda/linear/fastllm-linear-int4nozero.cu
    src/devices/cuda/linear/fastllm-linear-int8.cu
    src/devices/cuda/linear/fastllm-linear-nvfp4-marlin.cu
    src/devices/cuda/linear/fastllm-marlin-fp8-dense.cu
    src/devices/cuda/linear/fastllm-marlin.cu
    src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
    src/devices/cuda/linear/fastllm-native-nvfp4-layout.cu
    src/devices/cuda/linear/fastllm-native-nvfp4-tma-sm120.cu
    src/devices/cuda/linear/fastllm-norm-linear.cu
    src/devices/cuda/linear/fastllm-nvfp4-fused.cu
    src/devices/cuda/linear/fastllm-rmsnorm-small-linear.cu
    src/devices/cuda/low_latency/dense.cu
    src/devices/cuda/low_latency/norm_linear.cu
    src/devices/cuda/models/deepseekv4-kernels.cu
    src/devices/cuda/models/deepseekv41-attention.cpp
    src/devices/cuda/models/deepseekv41-commit.cu
    src/devices/cuda/models/deepseekv41-draft-fusion.cpp
    src/devices/cuda/models/deepseekv41-dspark-kernels.cu
    src/devices/cuda/models/deepseekv41-engram.cu
    src/devices/cuda/models/deepseekv41-flashinfer-sm120.cu
    src/devices/cuda/models/deepseekv41-graph-backend.cpp
    src/devices/cuda/models/deepseekv41-hc.cpp
    src/devices/cuda/models/deepseekv41-indexer-sm120.cu
    src/devices/cuda/models/deepseekv41-kernels.cu
    src/devices/cuda/models/deepseekv41-moe.cpp
    src/devices/cuda/models/deepseekv41-prefill.cpp
    src/devices/cuda/models/deepseekv41-reference.cu
    src/devices/cuda/models/fastllm-deepseekv4-sparse-mla-sm120.cu
    src/devices/cuda/models/fastllm-deepseekv4-woa-deepgemm-sm120.cu
    src/devices/cuda/models/glm5-hybrid-prefill.cu
    src/devices/cuda/models/naive-n05-experts.cu
    src/devices/cuda/models/qwen4-fusion-backend.cpp
    src/devices/cuda/models/qwen4-fusion-kernels.cu
    src/devices/cuda/models/qwen4-hc-prefill-sm120.cu
    src/devices/cuda/models/qwen4-hc-q8.cu
    src/devices/cuda/moe/fastllm-block16-experts.cu
    src/devices/cuda/moe/fastllm-disk-moe-async.cu
    src/devices/cuda/moe/fastllm-dsv41-ep-mxfp4-sm120.cu
    src/devices/cuda/moe/fastllm-dsv41-tp-mxfp4-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-block-fp8-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-mxfp8-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-nvfp4-sm120.cu
    src/devices/cuda/moe/fastllm-moe-bf16.cu
    src/devices/cuda/moe/fastllm-moe-cache.cu
    src/devices/cuda/moe/dsv41_grouped.cu
    src/devices/cuda/moe/fastllm-moe-deepgemm-sm120.cu
    src/devices/cuda/moe/fastllm-moe-fp8.cu
    src/devices/cuda/moe/fastllm-moe-mxfp4-sm120.cu
    src/devices/cuda/moe/fastllm-moe-v41-gguf.cu
    src/devices/cuda/moe/fastllm-moe-vllm-marlin.cu
    src/devices/cuda/moe/fastllm-moe16.cu
    src/devices/cuda/moe/fastllm-mxfp4-ep-generic.cu
    src/devices/cuda/moe/fastllm-mxfp4-ep-graph.cu
    src/devices/cuda/moe/fastllm-nvfp4-tma-moe-sm120.cu
    src/devices/disk/diskdevice.cpp
    src/devices/multicuda/fastllm-custom-allreduce.cu
    src/devices/multicuda/fastllm-draft-verify.cpp
    src/devices/multicuda/fastllm-multicuda.cu
    src/devices/multicuda/multicudadevice.cpp
    src/devices/multicuda/parallel_runtime.cu
    src/devices/numas/host_placement.cpp
    src/devices/numas/numas.cpp
    src/devices/numas/numasdevice.cpp
    src/devices/numas/verify_queue.cpp
    src/devices/numas/exl3_verify.cpp
    src/executor.cpp
    src/exl3.cpp
    src/fastllm.cpp
    src/graph.cpp
    src/model.cpp
    src/models/basellm.cpp
    src/models/basellmkvmem.cpp
    src/models/deepseekv4.cpp
    src/models/deepseekv41.cpp
    src/models/deepseekv41_dspark.cpp
    src/models/deepseekv41_execution.cpp
    src/models/deepseekv41_gpu.cpp
    src/models/deepseekv41_hybrid.cpp
    src/models/deepseekv41_vision.cpp
    src/pd.cpp
    src/template.cpp
    src/tokenizer.cpp
    src/utils/autotune.cpp
    src/utils/host_nvfp4.cpp
    src/utils/hybrid_moe.cpp
    src/utils/hybrid_parallel.cpp
    src/utils/kernel_registry.cpp
    third_party/gguf/basalt.cpp
    third_party/gguf/ggml-dequantize.cpp
    third_party/gguf/ggml-iqk.cpp
    third_party/gguf/ggml-quant.cpp
    third_party/gguf/gguf-adapter.cpp
    third_party/gguf/gguf.cpp
    third_party/json11/json11.cpp
    third_party/maya_exl3/src/exl3.cu
    third_party/maya_exl3/src/exl3_legacy.cu
)
target_include_directories(dsv41_engine PUBLIC
    include
    include/utils
    include/models
    include/blocks
    include/devices/cpu
    include/devices/disk
    third_party/json11
    third_party/gguf
    third_party/flashinfer
    include/devices/cuda
    src/devices/cuda/linear/marlin_dense_fp8
    third_party/cutlass/include
    third_party/cutlass/tools/util/include
    third_party/maya_exl3/include
    third_party/deep_gemm/include
    include/devices/multicuda
    include/devices/numas
    fastkv/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_compile_definitions(dsv41_engine PUBLIC USE_CUDA USE_NUMAS PRIVATE
    FASTLLM_CUTLASS_FP8_ENABLE_SM120
    FASTLLM_ENABLE_CUTLASS_FP8
    FASTLLM_ENABLE_DSV4_MOE_DEEPGEMM_SM120
    FASTLLM_ENABLE_DSV4_SPARSE_MLA_SM120
    FASTLLM_ENABLE_DSV4_WOA_DEEPGEMM_SM120
    FASTLLM_USE_MAYA_EXL3)
# Keep startup and dispatch usable on a different x86-64 CPU. Only the
# individual kernels below may opt into wider instructions.
target_compile_options(dsv41_engine PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-march=x86-64;$<$<NOT:$<BOOL:${FASTLLM_PORTABLE}>>:-mtune=native>;-pthread;-ffunction-sections;-fdata-sections>"
    "$<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread;--expt-relaxed-constexpr;--expt-extended-lambda;-Xfatbin=-compress-all>")
target_link_libraries(dsv41_engine PUBLIC fastllm::host PRIVATE CUDA::cublasLt CUDA::cublas CUDA::cuda_driver CUDA::cudart nccl dl pthread)
target_link_options(dsv41_engine PRIVATE -Wl,--gc-sections -Wl,--no-undefined)
set_target_properties(dsv41_engine PROPERTIES CUDA_ARCHITECTURES OFF CUDA_RUNTIME_LIBRARY Shared LINKER_LANGUAGE CXX)
set(blackwell "--generate-code=arch=compute_120f,code=[compute_120f,sm_120f]")
set(ARCH "${blackwell}")
# Keep the tuned Blackwell images. Optional SASS for older cards is built
# from their own virtual architecture, not from the SM120 PTX.
set(DSV41_EXTRA_CUDA_ARCHITECTURES "" CACHE STRING "Additional CUDA targets for hybrid inference (70;75;80;86;89)")
set(hybrid_archs ${DSV41_EXTRA_CUDA_ARCHITECTURES})
list(REMOVE_DUPLICATES hybrid_archs)
foreach(sm IN LISTS hybrid_archs)
    if(NOT sm MATCHES "^(70|75|80|86|89)$")
        message(FATAL_ERROR "Unsupported DSV41_EXTRA_CUDA_ARCHITECTURES entry: ${sm}")
    endif()
    list(APPEND ARCH "--generate-code=arch=compute_${sm},code=sm_${sm}")
endforeach()
# nvcc 12.9 + GCC 13 ICEs in std::optional<ProjectionArena> in C++20 mode.
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
    set_property(SOURCE src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
                 APPEND PROPERTY COMPILE_OPTIONS "--std=c++17")
endif()
# Opt in only on high-core-count builders. Do not reduce optimization
# levels or drop CUDA backends to meet the incremental-build budget.
option(DSV41_PARALLEL_NVCC "Split heavy SM120 compiles across additional CPU threads" OFF)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3 AND NOT DSV41_PARALLEL_NVCC)
    # Split the two large units used in EXL3 adapter development, even
    # when global parallel NVCC (much higher build memory usage) is off.
    set_property(SOURCE third_party/maya_exl3/src/exl3.cu
                 src/devices/cuda/moe/fastllm-moe-cache.cu APPEND PROPERTY COMPILE_OPTIONS "--split-compile=8")
endif()
fastllm_runtime_kernels(dsv41_engine block16 kv_sparse topk)
get_target_property(all dsv41_engine SOURCES)
foreach(src IN LISTS all)
    if(src MATCHES "[.]cu$")
        if(DSV41_PARALLEL_NVCC AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
            if(src MATCHES "/(fastllm-moe-gguf-cache|naive-n05-kernels|fastllm-gguf-t8-extended-iq2|fastllm-gguf-mmvq-k|fastllm-cuda|fastllm-cuda-speculative-sampling)[.]cu$")
                set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS "--split-compile=16")
            elseif(src MATCHES "/(fastllm-(gguf-|linear-fp8|moe-|ggml-cuda)|exl3[.]cu|deepseekv41-kernels)")
                set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS "--split-compile=4")
            endif()
        endif()
        if(src MATCHES "deepseekv41-(indexer|flashinfer)-sm120")
            set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS "--generate-code=arch=compute_120a,code=sm_120a")
        elseif(src MATCHES "(-sm120|fastllm-linear-fp8-mxfp8|fastllm-mxfp4-ep-generic)[.]cu$")
            set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS "${blackwell}")
        else()
            set_property(SOURCE ${src} APPEND PROPERTY COMPILE_OPTIONS "${ARCH}")
        endif()
    endif()
endforeach()
set_property(SOURCE
    src/devices/cuda/cudadevice.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_DSV41_MXFP4_SM120;-DFASTLLM_ENABLE_FP8_SMALL_SM120;-DFASTLLM_HAS_GROUPED_BLOCK_FP8_SM120")
set_property(SOURCE
    src/devices/cuda/fastllm-ggml-cuda.cu
    src/model.cpp
    third_party/gguf/basalt.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_BASALT_I8_SM120")
set_property(SOURCE
    src/devices/cuda/gguf_mmq/fastllm-gguf-mmq.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-moe-grouped.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_HAS_GGUF_W8A8_SM120")
set_property(SOURCE
    src/devices/cuda/linear/fastllm-linear-fp16.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_BASALT_I8_SM120;-DFASTLLM_ENABLE_QWEN4_W8A16_SM120")
set_property(SOURCE
    src/devices/cuda/linear/fastllm-linear-bf16.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_HAS_BF16_MMA_SM120")
set_property(SOURCE
    src/devices/cuda/linear/fastllm-native-lowbit-prefill.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_HAS_FP8_SCALED_HALF_SM120;-DFASTLLM_NATIVE_PREFILL_SM120")
set_property(SOURCE
    src/devices/cuda/linear/fastllm-linear-fp8.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_FP8_SMALL_SM120")
set_property(SOURCE
    src/devices/cuda/moe/fastllm-moe-fp8.cu
    src/devices/cuda/moe/fastllm-moe-vllm-marlin.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_NVFP4_TMA_MOE_SM120")
set_property(SOURCE
    src/devices/cuda/models/deepseekv41-kernels.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_DSV41_FLASHINFER_DECODE;-DFASTLLM_ENABLE_DSV41_FLASHINFER_SM120")
set_property(SOURCE
    src/devices/cuda/models/deepseekv41-reference.cu
    APPEND PROPERTY COMPILE_OPTIONS "--fmad=false")
set_property(SOURCE
    src/devices/cuda/models/qwen4-hc-q8.cu
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_QWEN4_HC_SM120")
set_property(SOURCE
    src/devices/multicuda/multicudadevice.cpp
    src/devices/cuda/models/deepseekv41-draft-fusion.cpp
    src/devices/cuda/models/deepseekv41-prefill.cpp
    src/devices/cuda/models/deepseekv41-hc.cpp
    src/devices/cuda/models/deepseekv41-attention.cpp
    src/devices/cuda/models/deepseekv41-moe.cpp
    src/devices/cuda/models/deepseekv41-graph-backend.cpp
    src/models/deepseekv41.cpp
    src/models/deepseekv41_dspark.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_CUTLASS_MXFP8_SM120")
set_property(SOURCE
    src/devices/cuda/models/qwen4-fusion-backend.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_BASALT_I8_SM120;-DFASTLLM_ENABLE_FP8_SMALL_SM120;-DFASTLLM_ENABLE_NVFP4_TMA_MOE_SM120;-DFASTLLM_ENABLE_QWEN4_GDN_SM120;-DFASTLLM_ENABLE_QWEN4_HC_SM120;-DFASTLLM_ENABLE_QWEN4_W8A16_SM120")
set_property(SOURCE
    src/fastllm.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTLLM_ENABLE_BASALT_I8_SM120;-DFASTLLM_ENABLE_CUTLASS_MXFP8_SM120")
set_property(SOURCE
    src/devices/cpu/avx2.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_property(SOURCE
    src/devices/cpu/amx.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl;-mamx-tile;-mamx-bf16")
set_property(SOURCE
    src/devices/cpu/avx512bf16.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-mavx512bf16;-mavx512f;-mavx512bw;-mavx512vl;-mf16c")
set_property(SOURCE
    src/devices/cpu/avx512f.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl")
set_property(SOURCE
    src/devices/cpu/avx512vnni.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-mavx512vnni;-mavx512f")
set_property(SOURCE
    src/devices/cuda/models/fastllm-deepseekv4-sparse-mla-sm120.cu
    src/devices/cuda/moe/fastllm-moe-deepgemm-sm120.cu
    src/devices/cuda/moe/fastllm-mxfp4-ep-generic.cu
    src/devices/cuda/moe/fastllm-dsv41-tp-mxfp4-sm120.cu
    src/devices/cuda/moe/fastllm-dsv41-ep-mxfp4-sm120.cu
    src/devices/cuda/models/fastllm-deepseekv4-woa-deepgemm-sm120.cu
    src/devices/cuda/linear/fastllm-linear-fp8-mxfp8.cu
    src/devices/cuda/moe/fastllm-moe-mxfp4-sm120.cu
    src/devices/cuda/linear/fastllm-native-nvfp4-tma-sm120.cu
    src/devices/cuda/linear/fastllm-bf16-attention-sm120.cu
    src/devices/cuda/linear/fastllm-fp8-scaled-half-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-nvfp4-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-mxfp8-sm120.cu
    src/devices/cuda/moe/fastllm-grouped-block-fp8-sm120.cu
    src/devices/cuda/linear/fastllm-basalt-i8-sm120.cu
    src/devices/cuda/models/qwen4-hc-prefill-sm120.cu
    src/devices/cuda/linear/fastllm-fp8-small-sm120.cu
    src/devices/cuda/moe/fastllm-nvfp4-tma-moe-sm120.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-moe-w8a8-sm120.cu
    src/devices/cuda/gguf_mmq/fastllm-gguf-linear-w8a8-sm120.cu
    APPEND PROPERTY COMPILE_OPTIONS "-I${CMAKE_CURRENT_SOURCE_DIR}/third_party")
set_property(SOURCE
    src/devices/cuda/models/deepseekv41-indexer-sm120.cu
    src/devices/cuda/models/deepseekv41-flashinfer-sm120.cu
    APPEND PROPERTY COMPILE_OPTIONS "-I${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer_dsv41/include;--use_fast_math")
set_property(SOURCE
    fastkv/src/core.cpp
    fastkv/src/buffer_pool.cpp
    fastkv/src/prefix_cache.cpp
    fastkv/src/host_cache.cpp
    fastkv/src/routing.cpp
    fastkv/src/network.cpp
    fastkv/src/rdma.cpp
    APPEND PROPERTY COMPILE_OPTIONS "-DFASTKV_CUDA=1")

target_sources(dsv41_engine PRIVATE src/dsv41_memory.cpp src/dsv41_cuda_guard.cpp)
foreach(name IN LISTS HOST_FENCE CUDA_FENCE)
  target_link_options(dsv41_engine PRIVATE "-Wl,--wrap=${name}")
endforeach()

target_link_options(dsv41_engine PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_property(TARGET dsv41_engine APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

set_property(SOURCE src/devices/cuda/linear/fastllm-linear-fp16.cu
    APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=-ffunction-sections,-fdata-sections")
set_property(SOURCE src/devices/cuda/models/qwen4-hc-q8.cu src/devices/cuda/models/qwen4-fusion-kernels.cu
    APPEND PROPERTY COMPILE_OPTIONS "-Xcompiler=-ffunction-sections,-fdata-sections")
