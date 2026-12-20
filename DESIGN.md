# 迭代地图

本项目把模型选择和执行后端分开。`app` 是 C++ 入口，`engine` 编成一个动态库。`engine/src/model.cpp::CreateModelWithType` 仅构造 DeepSeekV41Model。其基类和底层张量、算子注册、GGUF、KV、NUMA、NCCL 等仍沿用 FastLLM 代码。编译清单不是 glob，不编译通用模型集合；部分共享算子带有其他模型名字，仍由后端引用。这是**裁剪派生版本**，不能把 43 MiB 源码都算作新代码，也不是小型重写。

## 优先改哪些文件

|工作|入口|
|---|---|
|参数和调度|`app/main.cpp`、`app/runtime.cpp`、`app/guard.cpp`|
|对话、思考、工具、停止串|`app/chat.cpp` 和 `tests/chat.cpp`，不依赖模型|
|本地流式服务、视觉预处理|`app/server.cpp`、`app/vision.cpp`|
|HF 加载和表读取|`engine/src/model.cpp`、`engine/src/dsv41_io.cpp`、`engine/src/models/deepseekv41.cpp`|
|CPU/锁页/CUDA 内存|`engine/src/dsv41_memory.cpp`、`engine/src/dsv41_cuda_guard.cpp`、`engine/src/devices/cuda/cudaworkspace.cpp`|
|验算和减少编译依赖的 SM120 热核|`engine/src/devices/cuda/moe/dsv41_grouped.cu`、`tests/grouped.cu`|
|专家交换和分派|`engine/src/devices/cuda/moe/fastllm-moe-cache.cu`、`fastllm-moe-block32-exchange.cuh`、`engine/src/devices/numas/numasdevice.cpp`|
|TP/PP、推测、固定图和 KVMem|`engine/src/models/deepseekv41_{hybrid,dspark}.cpp`、`deepseekv41-full-graph.inc`、`deepseekv41_memory.inc`|

## 加载

1. 混推专家统一使用 host；保留 cpu / numa 旧名称，普通 CPU 张量不改。`host_placement.cpp` 在初始化时探测允许的 CPU 和内存节点，检查内存策略权限。Linux 多节点在工作线程数内选择不超过 16 的最大可用 2 的幂分片，每组相同线程数；分不尽的余数不进专家组。单节点、受限容器及 Windows 主机模块用单分片，不下发 NUMA 策略。Gate+Up / Down 仅在唯一写入、合并关系和布局相容时直接导入到各分片；保留逐矩阵所有权供 exchange 使用。
2. CPU 常驻 Engram 在模型参数就绪后开始读取，与 HF 导入计划和加载重叠，多节点对匿名表尝试交错放置。默认混推 12 个张量线程，全 GPU 24；表内线程数取一半，最少 1、最多 24。Linux 对冷表及冷分片上的大张量尝试直接 I/O，每个读取线程复用一块对齐的 8 MiB 临时空间（另加一页）。每线程按最近的文件缓存冷热判断；不缓存数据或跳过边界检查。打开失败、未对齐的短读等回到原文件描述符的常规 pread。磁盘、GPU 和 GGUF 不一定经过相同路径。
3. 进入模型预热。完整草稿单独计入所在卡预算，Block32 的 exchange 交换压缩 payload 和 scale，不在交换时反量化再量化。GPU 已独占的记录不再保证有 CPU 副本。前缀只剩一 token 时即使没触发频率更新也必须按实际槽位判定归属。此处曾出现空指针，现有 GPU 优先分派和 NUMA 侧检查。
4. 用本次配置的完整 chunk 预热，而不是一律截到 8192。固定 DSpark 除验证主宽度外还预热单 token 尾部，否则短尾请求可能编图、锁页或扩池。可额外使用 `--warm` 覆盖图片、采样及具体批形；服务在启动工作线程后才封池并 listen。

## 分配契约

`SEALED` 是边界；从该点到退出不解封。

- 主机预先 mmap 并触页。封池后 C++ new/new[] 用 64 KiB slab、分片小对象箱和可合并大块，跨线程释放到原箱；旧的预热前对象允许释放。`host_slab_mib` 是已从 arena 划走的高水位而非 RSS 或实时存活字节。小锁页池另预留 256 MiB。混推单块 FP32 输出达到 256 MiB 时，主机分片不足会导致一次性锁页失败；此时小锁页池拆成 8 × 32 MiB，并在预热前按实际 chunk、hidden 和卡数增加 MoE 输入、CPU 部分和与中转槽（双卡 16K 时 4 × 336 MiB）。槽位在 CPU 地址空间连续，按 16 MiB 分段 cudaHostRegister。异步传输按注册边界在同一 stream 拆分，之后才记录事件。串行切层路径还会同步补副本，分段传输之后同步当前线程流。不可将跨段指针直接传入一次 cudaMemcpy；可运行 staging_test 检查双向非对齐传输和可见的前两张 GPU。CUDA 已有图/缓存/工作区可复用，另有按设备预留和池缺失拒绝逻辑。
- CLI 和共享库链接时均使用 GNU ld `--wrap`。覆盖的主机和 CUDA 函数以根 CMake 的 HOST_FENCE / CUDA_FENCE 为准，包括 malloc/calloc/realloc、posix_memalign、mmap、cudaMalloc、cudaHostAlloc、异步分配、部分驱动 API 等。触发显式禁令或主机池耗尽时输出 `FROZEN: …` 和调用点，退出 86。底层 CUDA 池未命中也可能由既有后端直接报错退出，而不是 86。已封池服务上不要投递未经试跑的超大形状。
- 仅包裹本地符号时，裁剪模型 6 个请求（已做同形预热）的额外探针仍看到 NCCL 2,432 次、cuBLASLt 608 次及 glibc 线程析构登记 24 次外部申请，另有驱动内部行为。因此最终程序还在 **可执行文件** 中提供 glibc 动态符号适配器（`app/external.cpp`）。经公开符号进入的 malloc/calloc/realloc、对齐分配和 free 统一使用预留区。旧堆块扩容只迁入池；malloc_usable_size 对预留块返回可用容量。程序内部对上述受限入口的直接调用仍会被链接器包裹并拒绝；不需要 LD_PRELOAD。不要与 jemalloc、tcmalloc 等其他拦截器混用。
- `external_pool_requests` 是封池后按公开符号路由到预留区的申请数，**不是系统堆分配次数**。第三方库与 STL 仍在池内申请和释放。未覆盖 glibc 隐藏别名、库内部私有分配器、直接系统调用和所有驱动内部行为；不能据此证明除驱动外的进程零 malloc。依赖 GNU libc 的 __libc_* ABI，只验证了 Ubuntu 24.04 / glibc 2.39。
- `pool_test` 通过公共动态符号验证第三方样式申请、从旧堆扩容迁入、跨线程回收和直接 malloc 仍被阻止。
- `core_test` 用子进程验证禁令、超容量失败、对齐、跨线程和空间合并。新增分配 API 时必须扩充链接清单、实现 wrap、增加失败测试；禁止引入封池后的隐式系统回退。

## 热核和增量构建

1214 BF16 输入按组转 FP8，MXFP4 E2M1/UE8M0 块用 SM120 block-scaled MMA。相邻 warp 读取相邻 K 块；Gate 和 Up 合并、做 SwiGLU、再量化写回；Down 使用路由顺序。驻留和换入两阶段复用。只对支持的类型、尺寸和调度布局启用，其他走既有 CUDA/NUMA 路径。`grouped_test` 用独立 CPU 解包和量化实现对照三组非模型固定形状；它不验证所有模型输出。

A 机一次干净构建配置约 7.4 s，Ninja -j27 约 244 s（开发期间的完整构建，之后增量更新）。应用/协议多文件修改含链接 3.7 s；内存实现及测试约 1.5 s；独立 grouped CUDA 编译单元约 1.55 s，不含链接。继承的大编译单元并不快：改 `deepseekv41.cpp` 曾花 36.7 s（含链接），MoE cache 的单元编译曾用 55 s。未来小核尽量继续分离到独立 .cu，只在头文件暴露窄接口。

```bash
# 只迭代热核和小型测试
ninja -C build grouped_test && build/grouped_test
# 应用协议、CPU 内存
ninja -C build chat_test core_test pool_test && ctest --test-dir build -R 'chat|core|pool'
# 构建可运行程序
ninja -C build fastdsv41
```
