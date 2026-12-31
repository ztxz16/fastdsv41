# fastdsv41

DeepSeek-V4.1 Flash 1214 专用推理引擎，面向 Linux x86-64、glibc 和 NVIDIA GPU。编译和部署均不依赖 FastLLM 安装、Python、Triton 或模型仓库中的 Python 文件。

- [算子与内存设计](DESIGN.md) · [代码来源与变更说明](engine-changes.txt)
- 主程序 `fastdsv41` 和同目录下的 `engine/libdsv41_engine.so` 一起使用。指定一个 HF 模型目录，不需要配置模型名。模型工厂只认 `deepseek_v41` / `deepseek_v41_text`。
- 原始权重约 510 GB。混推时主存可能驻留数百 GiB 权重，请为工作区、KV 缓存和其他进程预留空间。

## 公共运行时

构建使用 [cmake/Runtime.cmake](cmake/Runtime.cmake) 指定的 FastLLM Runtime 版本。单独克隆本仓库即可。首次配置时，若未找到本地源码或已安装的 SDK，CMake 会通过 Git 下载 [Runtime](https://github.com/ztxz16/fastllm-runtime) 的锁定提交。后续构建复用同一构建目录的缓存。Hub 的 C++ 接口随 Runtime 提供，无需克隆平台仓库。

本地开发可传入 `-DFASTLLM_RUNTIME_DIR=/path/to/fastllm-runtime`，也可将源码放在 `third_party/fastllm-runtime` 或与引擎并列的 `fastllm-runtime` 目录。使用已安装的 SDK 时通过 `CMAKE_PREFIX_PATH` 指定安装前缀。离线构建可加 `-DFASTLLM_RUNTIME_FETCH=OFF` 禁止自动下载。

用 `--threads` 限制 CPU 线程数。引擎只按系统许可的 CPU 和内存节点自动选取布局。`--engram cpu` 选择存储介质，和主机专家的绑定策略相互独立。

支持的模型、架构和功能范围见 [acceptance.json](acceptance.json)。

## 1. 编译

需要 CMake 3.25 或更高版本、Ninja、GCC、CUDA 13（含 nvcc、cuBLAS 和驱动开发库）及 NCCL 开发包。完整推理服务依赖 glibc，不能与第三方堆替换器混用。Windows 仅支持主机模块。

Linux 推理引擎的通用代码以 x86-64 为基线。CPU 专家算子根据处理器和操作系统支持自动选择 AVX2（需 FMA 和 F16C）、AVX-512 或通用实现。构建分发包时加 `-DFASTLLM_PORTABLE=ON` 可关闭针对编译机的调度调优。请勿在全局编译参数中强制开启高阶指令集。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
ninja -C build -j 27
build/fastdsv41 --help
```

用 `ctest --test-dir build -R '^cpu_dispatch' --output-on-failure` 检查 CPU 计算和回退路径。若配置时检测到 QEMU 用户态模拟器，还会测试缺少 AVX、AVX-512、FMA 或 F16C 的处理器。

默认只构建 SM120。要额外编译旧卡单卡 GGUF 混推路径，可在上面的 CMake 命令中加 `'-DDSV41_EXTRA_CUDA_ARCHITECTURES=75;80;86;89'`，也可只选一项（如 `-DDSV41_EXTRA_CUDA_ARCHITECTURES=86`）。通用 CUDA 单元为所选架构生成原生机器码，Blackwell 专用算子仍只为 SM120 编译。旧卡的 GGUF 路径尚未完成对应硬件验收。

V100（SM70）单卡混推为实验路径，需要 **CUDA 12.9** 和匹配的 NCCL。CUDA 13 不再生成 SM70 机器码；请使用独立构建目录。Volta 的长提示词稀疏注意力使用 WMMA，BF16 操作数经缩放后检查能否无损表示为 FP16，不能时回退。原版单卡混推开启单请求推测图时，若草稿专家超过一半专家缓存预算，只缓存草稿热点，给主模型验证留出空间。尚未完成 V100 实卡验收。

```bash
CUDA12=/usr/local/cuda-12.9
cmake -S . -B build-v100 -G Ninja -DCMAKE_CUDA_COMPILER="$CUDA12/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA12" -DDSV41_EXTRA_CUDA_ARCHITECTURES=70
ninja -C build-v100 fastdsv41 hybrid_bf16_test
ctest --test-dir build-v100 -R '^hybrid_bf16$' --output-on-failure
```

只构建主机模块可传入 `-DDSV41_CUDA=OFF`，此选项不提供纯 CPU 推理服务。

在 Windows 的 C++17 开发环境下，以下命令只构建分配、专家打包、路由与多线程调度测试，不依赖 CUDA、NCCL 或 NUMA 库：

~~~powershell
cmake -S . -B build-host
cmake --build build-host --config Release
~~~

## 2. 快速推理

混推不需要选择 CPU 或 NUMA。启动日志中 `HOST workers=96 shards=2 placement=numa` 表示跨节点分片；`shards=1 placement=local` 表示普通主机内存，不强制绑核。

```bash
M=/data/models/DeepSeek-V4.1-Flash-1214
BIN=build/fastdsv41
export OMP_NUM_THREADS=1
# TP2：默认每卡 36 GiB 专家预算，DSpark5，4K 分块，FP4 KV，Engram 在 CPU
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --kvmem 4096 \
  --prompt '只输出算式 17 × 19 的结果，不要解释。' --max-tokens 32

# TP2 解码优先配置，显存预留较少
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 41,47 --kvmem 4096 --chunk 4096 --suite bench/chat.jsonl

# TP2：大上下文优先。分块增大时要同步增加 KVMem 驻留，并为工作区让出显存
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --chunk 16384 --kvmem 16384 \
  --cache 32 --context 98304 --suite bench/chat.jsonl

# PP2：长文预填充优先。双卡切层混推，额外预留 1344 MiB 分段锁页内存
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --pp 2 --cache 36 --chunk 16384 --kvmem 16384 --suite bench/chat.jsonl

# TP8 EP1 单并发：8K 分块，136K 上限，固定 DSpark5，关闭历史。
CUDA_VISIBLE_DEVICES=1,0,2,3,4,5,6,7 NCCL_MIN_NCHANNELS=8 "$BIN" "$M" --gpu --tp 8 --ep 1 \
  --chunk 8192 --context 139264 --dspark 5 --confidence 0 --suite bench/chat.jsonl

# 单卡混推、双卡切层混推、8 卡全 GPU 专家（Engram 仍放 CPU），任选一条
CUDA_VISIBLE_DEVICES=0 "$BIN" "$M" --cache 46 --kvmem 4096 --context 24576 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --pp 2 --kvmem 8192 --chunk 8192 --suite bench/chat.jsonl
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$BIN" "$M" --gpu --tp 8 --dp 8 --ep 8 \
  --context 24576 --prompt '你好' --max-tokens 64
```

不要从模型仓库引用 Python 脚本。默认采用普通对话；`--think` 开启思考；`--raw` 只影响 `--prompt`，不会套模板。无任务参数时持续从 stdin 读 JSONL。多次推理优先在同一进程内通过 `--suite`、stdin 或 HTTP 复用权重与图。

```json
{"name":"math","prompt":"只回答 17×19 的结果","max_tokens":16}
{"name":"think","messages":[{"role":"user","content":"比较 9.11 和 9.8"}],"reasoning_effort":"low","max_tokens":256}
{"name":"continue","raw":"Once upon a time","temperature":0.6,"top_p":0.95,"top_k":20}
{"name":"tokens","ids":[0,128803,9001,128804,128822],"max_tokens":8}
```

每次生成输出一行 `RESULT {…}`，包含文本和 token ID；勿把原始日志公开。`--repeat N` 重复整组。`--warm FILE` 在内置预热后、封池前逐条预跑并记录 `WARM`；开 `--history` 时此步骤也可以填充前缀缓存。`READY` 不包括额外热身与内存预留，真正可用的标记是 `SEALED`，HTTP 等待 `API`。

推测解码统计直接取每次请求的计数差：`verify` 是有候选的校验轮数，`draft` 是送入校验的候选数，`accepted` 是接受数。汇总接受率用 Σaccepted / Σdraft；没有候选时不计算。运行不再需要额外的统计环境变量。

串行 CLI 解码以真实目标前向次数计 `rounds`，包含无候选轮和结束符轮，不含预填充和已接受 token 出队。`round_ms` 为逐轮主机计时均值，`target_ms` 含组装候选到目标前向返回，`draft_ms` 含接受处理、KV 提交、推进及下轮草稿准备；不额外同步 CUDA，不能理解成纯 GPU 时间。`wall_round_ms` 为首末可见 token 间隔除以轮数，短请求遇到 EOS 时可能显著偏低。JSONL 请求可加 `"timings":true` 返回最后 4096 轮的 `steps_ms`（每项为 [目标 ms, 草稿侧 ms]）及首项从零开始的轮号 `steps_offset`。不用于 HTTP 并发归因。

## 3. 本地 API

```bash
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 32 --kvmem 4096 \
  --context 24576 --batch 2 --warm bench/chat.jsonl --port 8080
# 在另一终端执行
curl -sS http://127.0.0.1:8080/health
curl -N -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
  -d '{"model":"fastdsv41","messages":[{"role":"user","content":"你好"}],"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
```

- FastLLM Hub Engine API v1 提供 `GET /v1/capabilities` 查询当前实例、协议、上下文与并发上限。`GET /metrics` 返回 Metrics v1 JSON，包括活跃请求、累计用量、逻辑 KV、推测解码与最近一次耗时。按 `instance` 区分重启，未采集字段为 `null`。DSpark 计数扣除热身。逻辑 KV 读取已提交的调度进度，调度锁忙时为空。
- 在 FastLLM Hub 节点设置可执行文件路径 `FASTLLM_HUB_FASTDSV41` 和本地权重目录 `FASTLLM_HUB_FASTDSV41_DIR`，均使用绝对路径。用 `fastllm-hub run deepseek-v41 --dry-run` 预览启动方案。独立运行可用 `fastdsv41 --hub-help` 查看统一参数。
- 单卡原版 1214 MXFP4 的 Hub 方案在主存预算不足时可从专家缓存预算中划出显存独占的专家。适用于 mmap Engram、上下文不超过 32K、并发不超过 8、chunk 不超过 4096 且未指定 KV 换出。预算是估计值，不是进程硬限制，需另留系统和文件缓存空间。
- SM120 单请求、FP4 KV、DSpark 下，显存够用时按主存缺口选择 `--exchange load:N`。N 至少为 384，扣除草稿后还须留出 64 个主专家槽供 Prefill 复用。加载时将 N 个主专家直接写入缓存，草稿在预热前全驻留。日志中 `direct` 表示从未分配主存副本，`released` 表示释放已有副本。仅直传主模型在布局允许时按交换耗时、草稿窗口与复用情况调整替换数，每轮最多 32 个；普通 `--exchange N` 和双卡路径不使用此策略。直传后若无法安全挂载，启动会报错，不会读取缺失的主存权重。
- 不满足直传条件时，规划器仍可按整层放入显存，`expert_cache` 包含整层权重和剩余缓存；多并发不交换主模型的动态槽。自动模式可能回退到无推测；要强制保留草稿可指定 `--speculative dspark`。
- 只监听回环地址，不带认证与 TLS。HTTP/1.1，单次连接一个请求，POST 用 Content-Length，正文不超过 8 MiB。不支持 chunked 请求体。另有 `GET /v1/models`、`POST /tokenize` 和 `POST /v1/completions`（prompt 为原文或 token 数组）。一个进程只加载一个模型。
- 常用参数包括 `max_tokens` / `max_completion_tokens`、`min_tokens`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`last_n`、`stop_token_ids`、`stop`。默认贪心。字符串停止按解码字节跨批匹配。用量和 ids 计最后一次已取出的整批（可包含停止串及其后本批 token），返回文本不含停止串。
- HTTP、标准输入、`--suite` 和 `--warm` 均拒绝非零 `frequency_penalty`、`presence_penalty`，HTTP 返回 400。旧 JSONL 中表示乘性系数的字段请改用 `repetition_penalty`，范围为 `[0.000001, 10]`。省略或传 `null` 沿用 `--penalty`，传 `1` 关闭缩放。
- 消息支持 system / user / assistant / tool、文本块、`thinking`、`enable_thinking`、`reasoning_effort`（none/low/high/max 或 1–100）、`chat_template_kwargs.enable_thinking`。思考内容在聊天 API 单列为 `reasoning_content`；CLI 保留完整解码文本。
- 支持基础函数 schema、历史工具调用和工具结果、解析完整的 DSML calls，`tool_choice` 支持 auto/none。带工具的 SSE 会等整段完成再发，避免把不完整的调用当文本；不执行工具。不是完整的 ftllm server：无强制语法、指定函数、严格结构化生成、Anthropic 接口或完整媒体适配。多工具顺序、复杂模板、特殊标记字面量等未验证等价。需要精确模板时直接提供 ids。
- 图像：1214 HF 视觉塔、DP=1、关闭 KVMem，见 `bench/image.jsonl`。顶层 `images` 是 1–8 张 RGB8 图，行优先十六进制；`{"type":"image"}` 可指定占位，否则放在第一个 user 标记后。使用 `--warm bench/image.jsonl --suite bench/image.jsonl` 先覆盖视觉路径。不下载 URL，不解码 PNG/JPEG；双线性预处理不保证与 PIL 像素一致。媒体请求不按纯文本键复用。

图文混跑回归（需 `BUILD_TESTING=ON` 和 CUDA）：在专用的 1214 HF 实例上开启 CUDA Graph，使用 `--port 18741 --batch 8 --dspark 5 --kvmem 0 --warm bench/image.jsonl`。等出现 `API` 后，在另一终端运行：

```bash
cmake --build build --target api_mixed_test
build/api_mixed_test 18741 4
```

每轮依次发起 3 路文本、4 路图文混合、8 路文本请求，检查请求标记、颜色和各批次的整图重放计数，并在批次间验证流式工具名、参数和思考回答。该测试需要真实权重，不随常规 CTest 自动运行。

单卡混推下，普通 Decode 和 DSpark 多请求验证优先重放行数匹配的整图，否则用最小的同精度预热图补齐。例如 DSpark5 的 8 路满草稿直接重放 48 行，3 路的 18 行用 24 行图。补齐行有独立 KV，会增加计算量，不计入请求输出。若没有兼容图则保留回退。服务启动后可查看 `/metrics` 的 `graph.batch_replays`，它只累计目标模型整图重放，不计预热、分段图和草稿图。

## 4. 布局和资源参数

|参数|用途|
|---|---|
|`--tp N` / `--pp N`|张量并行 / 按层顺序切卡，互斥。GPU 号按 CUDA_VISIBLE_DEVICES 重排|
|`--tp 3 --ep 3 --layers N`|实验性三卡混推，N 为 1 到 39，要求 `--dp 1`。64 个注意力头固定按 24、24、16 分配，8 个输出组按 3、3、2 分配。前 40−N 层的路由专家每卡 128 个，末尾 N 层卸载到主机或磁盘。GGUF 主机或磁盘混推在 `--batch 1 --dspark 0` 时默认尝试完整解码图，其他 TP3 配置关闭图。|
|`--pp-split 12,11,17`|可选，配合 `--pp 3` 指定各卡的连续层数，每项为正且合计 40。混推只将末尾 `--layers` 指定层的路由专家放在主机，其他专家跟随所属层。示例中若混推 7 层，三卡分别常驻 12、11、10 层路由专家。|
|`--gpu --tp N --ep N --dp N`|GPU 专家，DP 需要全组 EP 且不与 KVMem 组合。DP 不是请求并发数|
|`--threads 96 --load-threads 12`|主机推理线程数、HF 权重加载并发（默认混推 12，全 GPU 24）。主机分片自动选择|
|`--cache-weights`|仅限 safetensors，默认关闭。内存充足、频繁重启时可搭配 `--engram mmap`，让非 Engram 权重复用系统文件页缓存，不创建额外文件。首次加载可能更慢，内存紧张时缓存会被回收；不改变 Engram 策略|
|`--cache 36 --layers 40`|混推每卡专家 GiB 预算和混推层数；可按设备传 `--cache 36,36`。完整草稿在其所在卡预算内扣除|
|`--ssd-cache N`|为磁盘专家预留 N GiB 主存缓存。支持 batch 1 的单卡 GGUF 混推（40 层）和三卡 TP3 EP3 GGUF 混推（1 到 39 层，`--dspark 0`）。进程还需要工作区及其他主机内存。默认 `--engram disk --host-mb 8704 --device-mb 640`。未指定 `--cache` 时 GPU 专家缓存为 384 MiB，启动可用显存 ≤12 GiB 时降至 192 MiB 并限制注意力分块至多 1024 行。|
|`--exchange auto`|Block32 混推单请求：off 保留主存副本；auto 为主模型保留动态替换空间；正整数限制每卡每组独占槽数。以日志中的 released 为准，非启动峰值|
|`--exchange load:N`|显式加载直装。单卡原版 MXFP4 的条件见上文。1214 GGUF 三卡混推中 N 是每卡可直装的 MXFP4 专家上限，实际数量还受所在卡的缓存、量化格式和工作区限制。需开启锁页内存，不能与 `--ssd-cache` 同用。|
|`--engram cpu`|默认 CPU 常驻；Linux 可用 mmap 加速迭代，另有 disk / cuda 接口|
|`--kv fp4 --kvmem 4096`|KV 精度另有 fp8/bf16；驻留 token 数为 0 时关闭 KVMem，非零时分层存储|
|`--chunk 4096 --context 98304 --batch 1`|预填充分块、单请求输入与输出总上限、最大并发。调大前重新核算显存|
|`--dspark 5 --confidence auto`|0 关闭、1–7 指定草稿上限，阈值可给 0–1；实际采用的宽度取决于布局和图支持，并非所有组合都动态|
|`--no-fast-prefill --no-graph`|分别关闭近似的有界 SWA 回放和 CUDA Graph；不是禁用所有量化|
|`--history`|启用文本前缀缓存，默认关闭。已观察到冷热路径续写不完全一致|
|`--host-mb 4096 --device-mb 3072`|指定 CPU 内存池和每卡补充工作区的 MiB 数。关闭 CUDA Graph 的 GGUF 多卡 PP 混推会回收预热时的空闲块，显存允许时将每卡工作区补足到 4 GiB。实际预留量见各卡的 `DEVICE` 日志，封池后不自动扩容。|
|`--base DIR --draft GGUF --projector GGUF`|主模型传第一片 GGUF，外接草稿用 --draft；下例不含视觉塔|

#### 1214 版 UD-Q3_K_XL 的三卡混推

该 GGUF 的路由专家权重约 253 GiB，三张 80 GB 卡仍需卸载部分专家。以下配置用三张 RTX PRO 5000 72 GB 测过，`$M` 指向第一片 GGUF。运行前用 `CUDA_VISIBLE_DEVICES` 选择三张空闲卡。

```bash
common=(--tp 3 --ep 3 --engram disk --dspark 0 --kv fp4 --context 16384
        --chunk 2048 --batch 1 --host-mb 4096 --cache 1)

# 主机内存充足，实测峰值 RSS 约 111 GiB
FT_PINNED_WEIGHT=1 "$BIN" "$M" "${common[@]}" --layers 15 --threads 96 \
  --load-threads 12 --device-mb 1728 --port 5200

# 主机内存有限，优先使用本地高速 SSD。两条命令选一条运行
FT_PINNED_WEIGHT=0 "$BIN" "$M" "${common[@]}" --layers 14 --threads 40 \
  --load-threads 6 --ssd-cache 38 --device-mb 768 --port 5200
```

磁盘混推会持续读取未命中的专家。可把公共参数里的 `--cache 1` 换成 `--cache 0,0,2`，仅在第三张卡保留 2 GiB 专家缓存。即使专家缓存为零，前两张卡仍需容纳常驻层、KV 和工作区。上述磁盘配置通过了 Linux 进程数据段 64 GiB 限额测试，整机仍需为系统、文件缓存和其他进程留空间。三卡磁盘模式会回收预热空闲显存。显存充足时，每卡预留池至少为 3 GiB，专家缓存超过 1 GiB 的卡按该卡缓存预算加 2 GiB 预留。请查看启动日志的 `DEVICE` 和 `MEMORY`，增大上下文或分块后重新核算。

**仅让 Engram 按需读盘**

三卡 GGUF 可以显式指定 `--exchange load:N`。加载器按 TP 的注意力头和输出组切分投影，将选中的完整 MXFP4 专家直接写入各卡最终缓存。其余卸载专家留在主存。启动仍须读入 GGUF，服务期间不从文件换入专家。权重保持原始量化精度。

使用 `--tp 3 --ep 3 --batch 1 --dspark 0 --engram disk`，开启 `FT_PINNED_WEIGHT=1`，省略 `--ssd-cache`。缓存按卡内各类专家的字节比例划分，直装部分还会预留换入和预填充工作区。某张卡可以没有直装槽，但三张卡合计至少要有一个。加载时查看 `Block32 exchange target cuda:... direct` 确认实际独占数量。若某一类专家的缓存为零，完整解码图可能回退。

下面的配置用于三卡约 80 GiB 的容量验证。用实际部署的预热 JSONL 替换 `$WARM`。日志中每卡的 `free_before` 还未扣除 `--device-mb` 预留。

```bash
export OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=4 FT_PINNED_WEIGHT=1
export FASTLLM_DSV41_PREFIX_CACHE_MAX_RECORDS=2 FASTLLM_DSV41_PREFIX_CACHE_MIN_TOKENS=32
"$BIN" "$M" --tp 3 --ep 3 --layers 9 --cache 2,2,3 --exchange load:384 \
  --threads 40 --load-threads 3 --engram disk --dspark 0 --kv fp4 \
  --context 16384 --chunk 512 --batch 1 --history --host-mb 256 --device-mb 256 \
  --warm "$WARM" --port 5200
```

这组在 RTX PRO 5000 上用额外显存模拟三卡容量，限制 Linux 进程数据段为 64 GiB，实际直装 98、98、50 个专家。用 `--suite` 测试了最长 16,320 token 输入，峰值 RSS 约 60.46 GiB，最紧的一张卡预留工作区后剩约 584 MiB。若显存不足，可改为 `--cache 1,2,2`，该配置峰值 RSS 约 61.86 GiB，显存最少剩约 1,084 MiB。真实 64 GiB 主机还要给操作系统、驱动和文件缓存留空间。不同显卡、驱动和 NUMA 拓扑下先验证加载峰值和预热后的显存余量。

混推日志出现 `full decode graph ready` 表示完整解码图建立成功。三卡均能直接互访且通信自检通过时，可使用 P2P 归约，否则保留 NCCL。使用 `--no-graph` 可比较逐算子执行，预填充占比高的任务也值得对照测试。图重放、不同专家计算路径及跨卡归约顺序可能导致输出逐 token 不同。

GGUF 混推默认尝试锁定主机专家权重以加快上传。主存紧张时可用 `FT_PINNED_WEIGHT=0` 关闭。测试 `--engram disk` 时建议记录磁盘读延迟、进程峰值内存和系统可用内存，分别统计首次输入与重复输入的速度。磁盘上查表用的文件页仍可能被系统缓存。

### GGUF 单卡混推

下例使用 1214 UD-Q3_K_XL 主干、同版 MXFP8 Engram（已重排成 GGUF 分片）和 Q8_0 DSpark。下例传第一片路径，不是裸 HF Engram 目录。示例配置适用于单张 72 GB SM120 和两个 NUMA 节点。

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 "$BIN" "$FIRST_GGUF" --draft "$DRAFT_GGUF" \
  --load-threads 48 --threads 120 --cache 26 --layers 40 --exchange auto --engram cpu \
  --kv fp4 --kvmem 4096 --context 98304 --chunk 32768 --batch 1 --dspark 5 --confidence auto \
  --host-mb 16384 --device-mb 4096 --warm "$WARM" --suite "$SUITE"
```

长上下文调优：单卡单请求时，若显存有余量，先让 `--kvmem` 覆盖输入和生成长度，减少解码时从主存读取压缩 KV。例如 64K 输入可试 `--kvmem 69632`；上述 72 GB 配置还可尝试 `--cache 30`。检查预热后的显存余量，空间不足时先减小 `--cache`。混合格式主干的首个 GGUF 缓存组可在解码时借用空闲的预填充工作区，下次预填充前归还；这部分不是额外的常驻显存预算。

外接草稿的专家为原生 Block32 时，单卡单请求会尝试在专家预算内全驻留；超过预算的三分之一则保留按比例分配。混合主干按已注册的分组做交换，只有可恢复的原生 Block32 记录能释放独占的 NUMA 副本。其他格式仍保留主机副本。检查日志中的 `Block32 exchange target` / `draft`，不要把 GPU 槽数当作释放量。交换在预热后生效，不能按节省量压缩启动内存。用 `--exchange off` 保留主机副本（不关闭草稿驻留）。长上下文回放为近似路径，部署前请验证实际任务输出。

### GGUF 快速迭代（开发工具，Linux / SM120）

用私有 Ninja 构建目录（`BUILD_TESTING=ON`，推荐 `DSV41_PARALLEL_NVCC=ON`）。从源码根目录运行。将上例的 `"$BIN"` 换成 `bash bench/gguf.sh lab local-bench/sample`，其余参数不变。父目录须已存在，样本目录必须是新目录；换成 `-` 可只测策略。建议 `--warm` 用真实长提示，`--suite` 用固定的短贪心请求。首次编译、载入和预热后会自动跑原策略作为基线。

- **算子**：在显式 warm 阶段保存第一组流式 GGUF 专家的 Gate/Up、Down 输入、权重和 FP32 参考结果。样本含模型和请求数据，仅限本机私用。若出现 `CAPTURE MISS`，该输入没有走完整的流式投影路径。退出 lab 后修改共享的 `fastllm-gguf-moe-matrix.cuh` 或其依赖，执行：
  ```bash
  bash bench/gguf.sh replay local-bench/sample/{gate,down}.gmm
  ```
  按样本实际类型单独编译，逐位比对有效行并输出 100 次 CUDA Event 均值，不加载模型。只测矩阵，不包括路由、传输、激活和归约。样本是局部切片，尤其开启 Fast Prefill 后，后层可能仅剩 128 行。不要从单个切片推算全模型吞吐。
- **DSpark**：保持 lab 常驻，另一终端只改 `bench/gguf_policy.cpp`。输入 `check` 编译并重载策略，重放基线前 4096 个非空候选窗口（不跑模型）；`step` 还会跑完整短套件，`run` 复用当前策略，`quit` 退出。策略必须是无状态 CPU 函数，只能截短已有候选，不改草稿生成、验收或 CUDA Graph。看 `TRACE` 判断相同输入下的决策差异，`DIFF` 仅报告相对基线的首个 token 分叉，混推本身也可能分叉。
- 一个构建目录只允许一个写入者。改动非策略代码须重启 lab，最终以正常构建的 `fastdsv41` 端到端复测为准。开发工具不随默认目标构建。

### EXL3 单卡混推

1214 EXL3 2.9 bpw 仅含主模型和草稿时，启动前将 `FASTLLM_DSV41_ENGRAM_PATH` 指向同一版 1214 的完整原模型目录。不要混用旧版 Engram。双 NUMA、单张 72 GB SM120 的起点：

```bash
build/fastdsv41 "$EXL3" --threads 120 --load-threads 48 --layers 40 --engram cpu \
  --kv fp4 --kvmem 4096 --context 98304 --batch 1 --dspark 5 --confidence auto \
  --chunk 65536 --cache 36 --device-mb 7700 --host-mb 16384 --warm "$WARM" --suite "$SUITE"
```

- 优先解码可换成 `--chunk 16384 --cache 49 --device-mb 3200`，上下文上限不变，长提示 TTFT 增加。线程、显存预留须按机器实测，不是通用默认值。
- 快速迭代可用 `--engram mmap`。表只读映射，按需缺页，文件必须保留且不得改写或截断。冷盘或内存紧张时可能拖慢首轮；映射失败退回常驻读取。正式部署优先使用 `cpu`。
- 短窗口对支持的 mul1 格式直接读压缩权重，按 128 元素旋转，保持原有精度边界。其他位宽、非标准布局或受限线程池仍走原实现。

### EXL3 双卡混推

1214 EXL3 2.9 bpw 复用同上版本的 Engram。下例按每卡可用 24 GiB、单请求、固定 DSpark 5 配置。先用约 4K 输入、32 个输出 token 的一条代表性请求预热，再跑实际请求；不要把整个测试集放到 `--warm`。

```bash
CUDA_VISIBLE_DEVICES=0,1 build/fastdsv41 "$EXL3" --tp 2 --cache 11,13 --chunk 4096 \
  --threads 96 --load-threads 48 --layers 40 --engram cpu --exchange off \
  --kv fp4 --context 73728 --batch 1 --dspark 5 --confidence 0 \
  --device-mb 1280 --host-mb 16384 --warm "$WARM" --suite "$SUITE"
```

- 优先长提示可将第一行的并行和缓存参数替换为 `--pp 2 --cache 13,14 --chunk 8192`。若仍需 TP2，可用 `--tp 2 --cache 10,11 --chunk 8192`。不要只放大分块而保留原缓存预算。
- `--cache` 按可见设备顺序指定每卡专家预算（GiB），**包含**草稿。兼容的等长 EXL3 草稿记录在预算允许时自动驻留，TP2 使用首卡，PP2 使用末卡。本例 384 个草稿专家共约 6.34 GiB。预算不足或布局不兼容时保留按需缓存和主机计算。
- 上述预算在 SM120 上按 SM86 算子路径、每卡限制 24 GiB 验证，并非实卡通用默认值。若有桌面占用或增加上下文、并发或工作区，请先调低对应卡的 `--cache`。

### 已知边界

引擎面向单机部署。参数能否组合使用取决于模型、精度、设备和可用内存。封池可阻止项目对象的直接分配和池外回退。第三方共享库内部仍可能分配内存。
