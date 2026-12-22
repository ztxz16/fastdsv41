# fastdsv41

DeepSeek-V4.1 Flash 1214 专用推理项目，Linux x86-64 + glibc + SM120。**这是可运行的首版，不是完整的 FastLLM 替代品。** 部署和编译不需要 FastLLM、Python、Triton 服务或模型仓库的 Python 文件。代码基于已调优的 FastLLM 后端，保留原算子和归属声明，不是全新重写。

- 主程序 `fastdsv41` 和同目录下的 `engine/libdsv41_engine.so` 一起使用。指定一个 HF 模型目录，不需要配置模型名。模型工厂只认 `deepseek_v41` / `deepseek_v41_text`。
- 示例中的显存和线程数需要按设备资源调整。

## 1. 编译与测试

需要 CMake ≥3.25、Ninja、GCC、CUDA 13（实测 13.5，包括 nvcc、cuBLAS、CUDA 驱动开发库）和 NCCL 开发包。不再依赖 libnuma。完整推理服务仅支持 glibc，实测 Ubuntu 24.04 / glibc 2.39；不要与第三方堆替换器混用。使用本机 CPU 指令集，实测 AMD EPYC，含 AVX512 BF16。当前构建指定 SM120f/120a，不能把二进制直接用于 SM90、SM100 或 SM103。Windows 可编译和运行主机模块测试，不能构建完整服务。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
ninja -C build -j 27
ctest --test-dir build --output-on-failure
ninja -C build panel_report
build/fastdsv41 --help
```

只改应用层时用 `ninja -C build fastdsv41`，无需重新配置。主机逻辑可在 Linux CPU 环境单测：`cmake -S . -B build-host -G Ninja -DDSV41_CUDA=OFF && ninja -C build-host && ctest --test-dir build-host --output-on-failure`。该开关不构建 CPU 推理服务。

在 Windows 的 C++17 开发环境下，以下命令只构建分配、专家打包、路由与多线程调度测试，不依赖 CUDA、NCCL 或 NUMA 库：

~~~powershell
cmake -S . -B build-host
cmake --build build-host --config Release
ctest --test-dir build-host -C Release --output-on-failure
~~~

## 2. 快速推理

混推不需要选择 CPU 或 NUMA。启动日志中 `HOST workers=96 shards=2 placement=numa` 表示跨节点分片；`shards=1 placement=local` 表示普通主机内存，不强制绑核。可选的 `FT_NUMAS` 仅限制可用节点数，`FT_NUMAS=1` 可用于对照。

```bash
M=/data/models/DeepSeek-V4.1-Flash-1214
BIN=build/fastdsv41
export OMP_NUM_THREADS=1
# TP2：默认每卡 36 GiB 专家预算，DSpark5，4K 分块，FP4 KV，Engram 在 CPU
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --kvmem 4096 \
  --prompt '只输出算式 17 × 19 的结果，不要解释。' --max-tokens 32

# TP2：解码优先（请预留足够的显存）
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --cache 41,47 --kvmem 4096 --chunk 4096 --suite bench/chat.jsonl

# TP2：大上下文优先。分块增大时要同步增加 KVMem 驻留，并为工作区让出显存
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --tp 2 --chunk 16384 --kvmem 16384 \
  --cache 32 --context 98304 --suite bench/chat.jsonl

# PP2：长文预填充优先。双卡切层混推，额外预留 1344 MiB 分段锁页内存
CUDA_VISIBLE_DEVICES=0,1 "$BIN" "$M" --pp 2 --cache 36 --chunk 16384 --kvmem 16384 --suite bench/chat.jsonl

# TP8 EP1 单并发：8K 分块，136K 上限，固定 DSpark5，关闭历史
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

- 只监听回环地址，不带认证与 TLS。HTTP/1.1，单次连接一个请求，POST 用 Content-Length，正文不超过 8 MiB。不支持 chunked 请求体。另有 `GET /v1/models`、`POST /tokenize` 和 `POST /v1/completions`（prompt 为原文或 token 数组）。一个进程只加载一个模型。
- 常用参数：`max_tokens` / `max_completion_tokens`、`min_tokens`、`temperature`、`top_p`、`top_k`、`repetition_penalty`、`last_n`、`stop_token_ids`、`stop`。默认贪心。正的 `frequency_penalty` 按原 V4.1 适配器作为乘法重复惩罚的别名，零不启用，并非 OpenAI 的加法惩罚。不支持非零 presence_penalty。字符串停止按解码字节跨批匹配；用量和 ids 计最后一次已取出的整批（可包含停止串及其后本批 token），返回文本不含停止串。
- 消息支持 system / user / assistant / tool、文本块、`thinking`、`enable_thinking`、`reasoning_effort`（none/low/high/max 或 1–100）、`chat_template_kwargs.enable_thinking`。思考内容在聊天 API 单列为 `reasoning_content`；CLI 保留完整解码文本。
- 支持基础函数 schema、历史工具调用和工具结果、解析完整的 DSML calls，`tool_choice` 支持 auto/none。带工具的 SSE 会等整段完成再发，避免把不完整的调用当文本；不执行工具。不是完整的 ftllm server：无强制语法、指定函数、严格结构化生成、Anthropic 接口或完整媒体适配。多工具顺序、复杂模板、特殊标记字面量等未验证等价。需要精确模板时直接提供 ids。
- 图像：1214 HF 视觉塔、DP=1、关闭 KVMem，见 `bench/image.jsonl`。顶层 `images` 是 1–8 张 RGB8 图，行优先十六进制；`{"type":"image"}` 可指定占位，否则放在第一个 user 标记后。使用 `--warm bench/image.jsonl --suite bench/image.jsonl` 先覆盖视觉路径。不下载 URL，不解码 PNG/JPEG；双线性预处理不保证与 PIL 像素一致。媒体请求不按纯文本键复用。

## 4. 布局和资源参数

|参数|用途|
|---|---|
|`--tp N` / `--pp N`|张量并行 / 按层顺序切卡，互斥。GPU 号按 CUDA_VISIBLE_DEVICES 重排|
|`--gpu --tp N --ep N --dp N`|GPU 专家，DP 需要全组 EP 且不与 KVMem 组合。DP 不是请求并发数|
|`--threads 96 --load-threads 12`|主机推理线程数、HF 权重加载并发（默认混推 12，全 GPU 24）。主机分片自动选择|
|`--cache 36 --layers 40`|混推每卡专家 GiB 预算和混推层数；可按设备传 `--cache 36,36`。完整草稿在其所在卡预算内扣除|
|`--exchange auto`|交换模式；另有 off 和数值策略。以日志中 Block32 exchange 及 replacements 为准|
|`--engram cpu`|也有 disk / cuda 接口；完整 1214 的表很大，默认 CPU|
|`--kv fp4 --kvmem 4096`|KV 精度另有 fp8/bf16；驻留 token 数为 0 时关闭 KVMem，非零时分层存储|
|`--chunk 4096 --context 98304 --batch 1`|预填充分块、单请求输入与输出总上限、最大并发。调大前重新核算显存|
|`--dspark 5 --confidence auto`|0 关闭、1–7 指定草稿上限，阈值可给 0–1；实际采用的宽度取决于布局和图支持，并非所有组合都动态|
|`--no-fast-prefill --no-graph`|分别关闭近似的有界 SWA 回放和 CUDA Graph；不是禁用所有量化|
|`--history`|启用文本前缀缓存，默认关闭。已观察到冷热路径续写不完全一致|
|`--host-mb 4096 --device-mb 3072`|预留 CPU arena 和每卡补充工作区的 MiB；封池后不自动扩容|
|`--base DIR --draft GGUF --projector GGUF`|保留 GGUF 路径参数，未实测 GGUF；本轮验收权重为 HF 1214|

### 已知边界

这是为当前主机和检查点做的专用构建，不含自动选机、其他模型、跨机调度或全套 Python 服务。**完整性以实测表为准，参数存在不代表任意组合都能运行。** 封池能阻止项目对象的直接分配和池外回退，不保证所有第三方共享库内部都零 malloc。首次跑新的输入形状时请离线试跑，再部署。分段锁页及同步上传修复后，PP2 16K 已复测通过。
