<p align="center">
  <img src="assets/logo.png" width="180" alt="Fugue">
</p>

<h1 align="center">Fugue</h1>

<p align="center">
  <i>Every voice in time. Every thought in flow.</i><br>
  让每一次对话及时得到回应，让每一段思考从容接续。
</p>

面向 Agent 负载的端侧 LLM 推理调度服务。C++17，基于 llama.cpp 的 C API，对外提供 OpenAI 兼容的流式接口。

核心问题：**一台资源受限的设备上，多个 Agent 任务抢同一份算力时，怎么调度**。比如用户正在等的交互回复，不应该被后台的批量摘要任务卡住；几十个共享同一段 system prompt 的请求，不应该每次都把它重新算一遍。

<p align="center">
  <a href="assets/architecture.svg"><img src="assets/architecture.svg" width="100%" alt="Fugue 系统架构图：HTTP 线程池、线程间共享结构、引擎线程和 KV 池"></a>
</p>

## 当前状态：第 3 周（前缀复用、抢占、乐观分配、可观测性）

第 1–2 周：
- [x] llama.cpp 以 submodule 形式引入，锁定在 `b13414`（`ce8635e`）
- [x] RAII 封装；HTTP 线程负责解析和分词，单个引擎线程独占 `llama_context`
- [x] 连续批处理、按 KV 预留的准入控制、两级优先级 + 虚拟时间老化、预留 slot、分块 prefill、取消、优雅退出

第 3 周：
- [x] **slot 与序列解耦**：slot 是计算通道，`seq_id` 是 KV 句柄。没有 slot 持有的序列就是一条缓存的前缀
- [x] **前缀 KV 复用**：新请求取与它前缀最长的序列。在统一 KV 池里用 `llama_memory_seq_cp` 共享（只改 cell 元数据，零拷贝），只 prefill 剩下的部分；LRU 淘汰
- [x] **抢占**：交互请求等不到 slot 或 KV 时，踢掉排在它之后的后台请求，放回队列，保留生成进度。被抢请求的 KV 留作缓存前缀，没被淘汰的话恢复只需 1 个 decode step
- [x] **乐观 KV 分配**（`--kv-alloc optimistic`）：只预留 prompt + 一小段，按需增长；KV 用完时先淘汰缓存，再抢占虚拟时间最晚的请求
- [x] **JSON 模式**：`response_format: json_object` 映射成 llama.cpp 的语法约束采样（先采样再校验，不合法才对全词表做约束）
- [x] **`/metrics`**（Prometheus 文本格式）：队列、slot、KV、前缀命中、抢占、step 耗时、TTFT、ITL 直方图
- [x] **实验加固**：每组 3 轮报告中位数和范围；固定时间窗口测后台吞吐；测 ITL；采样 `/metrics` 算 KV 利用率
- [x] **Orbit 接入**：读了 Orbit 的 LLM 层，给出补丁和配置（`examples/orbit/`），并用按 Orbit 结构构造的 Agent 负载测前缀复用（指标 ③）
- [x] 引擎测试（真模型）：前缀复用与冷启动逐 token 一致、抢占恢复与不抢占逐 token 一致、乐观分配在 KV 紧张时全部完成、JSON 合法、排队中取消立即返回；ASan/UBSan、TSan 下全部通过，另有 TSan 下的 HTTP 并发压测

## 目录

```
src/
  main.cpp            参数解析与校验、组装、信号处理与优雅退出
  engine.h/.cpp       调度器：admit（plan -> start_slot / 抢占）-> step（grow_kv -> 组 batch -> llama_process -> 采样）
  request_queue.h     两级优先级 + 老化的有界队列：pop_next、peek_next、requeue
  request.h           Request（含跨抢占保留的 GenState）、Event、TokenChannel
  metrics.h/.cpp      Prometheus 直方图与文本格式
  engine_state.h      看板用的状态快照和调度事件日志（只含编号、token 数和时间）
  web/dashboard.html  看板页面，构建时编进二进制
  tokenizer.h/.cpp    chat template + 分词，只读，可多线程调用
  http_server.h/.cpp  /v1/chat/completions、/v1/models、/healthz、/metrics、/dashboard
  llama_handles.h     unique_ptr + 自定义 deleter 的 RAII 封装
  utf8.h              按完整 UTF-8 字符切分 token 片段
tests/test_basics.cpp 队列调度规则、通道、UTF-8、直方图格式（不需要模型）
tests/test_engine.cpp 真模型上的前缀复用、抢占、乐观分配、JSON、取消（FUGUE_TEST_MODEL）
bench/bench.py        压测：closed / mixed（固定窗口）两种模式，多轮，ITL，采样 /metrics
bench/agent_workload.py  按 Orbit 结构构造的 Agent 负载：多轮对话 + 四类后台 JSON 任务
bench/run_experiments.sh 指标 ①–⑤ 的完整实验，结果写到 results/
examples/orbit/       Orbit 接入说明和补丁
examples/monitoring/  Prometheus + Grafana 配置
scripts/download_model.sh
third_party/llama.cpp submodule（同时提供 cpp-httplib 和 nlohmann/json）
```

## 构建（WSL2 Ubuntu）

源码放在 Windows 盘上，构建目录放在 WSL 自己的文件系统（`~/build/fugue/<preset>`），避免 `/mnt/c` 拖慢编译。

```bash
cd fugue
git submodule update --init --depth 1   # 新 clone 时需要
cmake --preset dev && cmake --build --preset dev -j
ctest --preset dev                      # models/ 里有模型时会跑 test_engine，否则跳过
```

| preset | 用途 |
|---|---|
| `dev` | RelWithDebInfo，日常开发 |
| `release` | 压测出数字时用 |
| `asan` | ASan/UBSan，查内存错误和 batch 下标越界 |
| `tsan` | TSan，查数据竞争（会关掉 ggml 的 OpenMP，避免误报） |

当前是纯 CPU 构建。WSL 能看到 RTX 5070 Ti，但没装 CUDA toolkit。

## 运行

```bash
bash scripts/download_model.sh       # 默认 Qwen2.5-0.5B-Instruct Q4_K_M，约 491 MB
~/build/fugue/release/fugue -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -t 8 --slots 4 --reserved 1
```

| 参数 | 默认 | 含义 |
|---|---|---|
| `--slots` | 4 | 同时 decode 的序列数 |
| `--reserved` | 1（单 slot 时为 0） | 后台请求不能占用的 slot 数 |
| `--prefill-chunk` | 256 | 每个 step 最多处理多少 prompt token |
| `--aging-ms` | 5000 | background 的虚拟到达时间加上这个值；0 等于跨类别的纯 FIFO |
| `-c` | 4096 | KV 总容量（token） |
| `--kv-split` | 关 | 每个序列独占 `n_ctx / n_seq` 个 cell，而不是共享一个池 |
| `--no-prefix-cache` | 关 | 请求结束就释放 KV，不做前缀复用 |
| `--cache-seqs` | = slots | 只用来存缓存前缀的额外序列数（`--kv-split` 下为 0） |
| `--preempt` | 关 | 交互请求可以抢占排在它之后的后台请求 |
| `--kv-alloc` | conservative | `optimistic`：只预留 prompt + `--kv-chunk`，按需增长 |
| `--kv-chunk` | 64 | 乐观分配每次增长的 cell 数 |
| `--queue` | 64 | 排队上限，超过返回 429 |

```bash
# 流式
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"用一句话介绍 KV cache"}],"stream":true,"max_tokens":64}'

# 后台优先级 + JSON 模式（X-Priority 头给不能加 body 字段的客户端用）
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -H 'X-Priority: background' \
  -d '{"messages":[{"role":"user","content":"Give a JSON object with keys city and country for Paris."}],"response_format":{"type":"json_object"}}'

curl http://127.0.0.1:8080/healthz    # 简要状态
curl http://127.0.0.1:8080/metrics    # Prometheus 指标
```

### 看板

服务起来后，用浏览器打开 `http://127.0.0.1:8080/dashboard`。页面显示每个 slot 最近 30 秒跑了哪些请求、KV 池由谁占用、等待队列和调度事件（准入、抢占、恢复、淘汰）。想看到抢占，可以这样演示：

```bash
~/build/fugue/release/fugue -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -t 8 --slots 4 --reserved 0 --prefill-chunk 64 --preempt
python3 bench/bench.py --mode mixed --bg-concurrency 6 --bg-max-tokens 128 --fg-requests 60 --fg-interval 2.5 --max-tokens 32 --unique
```

- 数据来自 `/dashboard/state`（JSON）。它只返回请求编号、token 数和时间，**不返回 prompt 或回答的内容**。
- 引擎线程在每个 step 前后各发布一次快照，HTTP 线程只读快照。事件存在 1024 条的环形日志里，页面用 `?since=<事件编号>` 增量读取，所以两次刷新之间的抢占不会漏掉。
- 接口没有鉴权。默认只监听 127.0.0.1；用 `--host` 对外监听时要自己加访问控制。
- 想看一段时间内的趋势，用 `examples/monitoring/` 里的 Grafana 配置。

响应的 `usage.prompt_tokens_details.cached_tokens` 是这次命中前缀缓存的 prompt token 数（和 OpenAI 的字段一致）；`timings` 里另有 `preemptions`、`recomputed_tokens`。

请求里带非空的 `tools` 会返回 400：不支持 tool calling，与其静默忽略、让 agent 循环拿到解析不了的回答，不如明确拒绝。

## 压测与实验

```bash
cmake --preset release && cmake --build --preset release -j
bash bench/run_experiments.sh                 # 指标 ①–⑤，约 30 分钟；ONLY="m3" 只跑一组，ROUNDS=5 改轮数
python3 bench/bench.py --mode mixed --bg-concurrency 6 --fg-requests 20 --rounds 3   # 手动跑
python3 bench/agent_workload.py --stamp last --rounds 3
```

### 实测结果（2026-12-17，release 构建，每组 3 轮）

AMD Ryzen 7 9700X（WSL2），纯 CPU，`-t 8`，Qwen2.5-0.5B-Instruct Q4_K_M，greedy。每个配置单独起一个服务，跑 3 轮；表中是 3 轮的中位数，需要时在方括号里给出 3 轮的范围。原始数据（每轮一行 JSON）和完整输出在 `results/`。

**指标 ①：吞吐与 TTFT 随并发的变化**（每个请求 64 个输出 token，`--no-prefix-cache`，prompt 加了随机编号以免互相命中）

| 并发 | 串行（`--slots 1`）吞吐 / TTFT p50 | 连续批处理（`--slots 8`）吞吐 / TTFT p50 | 批处理 ITL p95 | 单请求 decode 速度 |
|---|---|---|---|---|
| 1 | 112 tok/s / 52 ms | 112 tok/s / 52 ms | 8.8 ms | 121 tok/s |
| 2 | 112 tok/s / 622 ms | 157 tok/s / 93 ms | 12.0 ms | 87 tok/s |
| 4 | 112 tok/s / 1760 ms | 238 tok/s / 185 ms | 14.7 ms | 69 tok/s |
| 8 | 112 tok/s / 4052 ms | 314 tok/s / 325 ms | 21.3 ms | 48 tok/s |

3 轮之间的差别都在 ±1.5% 以内。和第 2 周比，TTFT 变高是因为随机编号让每个 prompt 长了约 12 个 token，8 路时 prompt 总量超过了 256 的 prefill 预算，要分两步做完。用第 2 周完全相同的设置复测（同一个 prompt）：并发 1 时 TTFT 37.1 ms、114.9 tok/s，并发 8 时 247 ms、342.5 tok/s（第 2 周为 37 ms、113 tok/s 和 250 ms、336 tok/s），新代码没有性能回退。

**指标 ②：后台满载时的交互延迟与后台吞吐**（固定窗口：6 路后台 worker 持续发请求，每个约 350 token prompt、128 token 输出；窗口内前台每秒到达 1 个交互请求，共 20 个，每个 32 token。后台吞吐只统计窗口内流出的 token）

| 配置 | 交互 TTFT p50 | p95 | p99 | 交互 ITL p95 | ITL p99 | 后台吞吐 | 每轮抢占 / 重算 token |
|---|---|---|---|---|---|---|---|
| 串行 FIFO（`--slots 1 --aging-ms 0`） | 10629 ms | 11532 | 12187 | 8.6 ms | 8.9 | 75.7 tok/s | – |
| 批处理，FIFO（`--slots 4 --reserved 0 --prefill-chunk 512 --aging-ms 0`） | 3244 ms | 3640 | 3905 | 15.8 ms | 429 | 127.4 tok/s | – |
| + 优先级 | 418 ms | 1312 | 1579 | 15.8 ms | 426 | 122.6 tok/s | – |
| + 预留 1 个 slot | 332 ms | 804 | 877 | 15.7 ms | 422 | 118.6 tok/s | – |
| + 分块 prefill 64 | 146 ms | 457 | 466 | 88.6 ms | 92 | 110.5 tok/s | – |
| 抢占代替预留（`--reserved 0 --preempt`，不保留 KV） | 117 ms | 456 | 497 | 88.1 ms | 92 | 91.2 tok/s | 15 / 3596 |
| 抢占 + KV 停放（再打开前缀缓存） | **98 ms** | **138** | **165** | 84.6 ms | 90 | **110.8 tok/s** | 19 / 1067 |

- **第 2 周的结论在开放到达下要修正**。第 2 周前台请求一个接一个顺序发，「预留 1 个 slot」的 p50 是 58 ms；现在前台每秒到 1 个、每个跑将近 1 秒，前后两个会重叠，预留的那个 slot 被上一个交互请求占着，p50 变成 332 ms。**预留 N 个 slot 只能保护 N 个并发的交互请求。**
- **分块 prefill 是拿 p95 换 p99**。chunk 512 时，一个后台请求的 prefill 是一个约 420 ms 的大 step，只占 decode 间隔的不到 5%，p95 看不出来，p99 是 429 ms；chunk 64 把它拆成约 6 个 80 ms 的 step，p95 从 16 ms 升到 89 ms，p99 从 429 ms 降到 92 ms。TTFT 的长尾从 877 ms 降到 466 ms。
- **预留 slot 和小 chunk 的代价**：后台吞吐从 127.4 降到 110.5 tok/s（−13%）。这是第 2 周没能测出来的数字。
- **只抢占、不保留 KV，比预留 slot 还差**：交互延迟差不多，但每轮要重算约 3600 个 token，后台吞吐掉到 91.2 tok/s。
- **抢占 + KV 停放同时拿到两边的好处**：交互 TTFT p95 138 ms [128..217]（预留 + 小 chunk 是 457 ms [456..458]），后台吞吐 110.8 tok/s [104.0..115.2]，与预留 + 小 chunk 持平。仍有约 1000 个 token 要重算，因为停放的 KV 有时会被 LRU 挤掉（只有 4 条缓存序列）。
- 不保留 KV 时 p95 也明显更差（456 对 138 ms）。我的推测是：后台请求因为重算变慢，更多请求等待超过了 aging 窗口而不能再被抢，交互请求只能等 slot 空出来。这一点**还没有验证**。

**指标 ③：前缀缓存，按 Orbit 结构构造的 Agent 负载**（`bench/agent_workload.py`：2 个用户各 6 轮对话，system prompt 约 700 token，每轮带完整历史；3 路后台 worker 轮流跑记忆抽取、反思、简报筛选、邮件解析四类 JSON 任务。`-c 8192 --slots 4 --prefill-chunk 64`）

| 配置 | 前台 TTFT p50 | 前台命中 | 后台命中 | 后台 prefill p50 | 后台吞吐 | 服务端总命中 |
|---|---|---|---|---|---|---|
| 无前缀缓存 | 1656 ms | 0 | 0 | 523 ms | 49.9 job/min | 0 |
| 前缀缓存，时间戳在开头（Orbit 现状） | 154 ms | 97% | **7%** | 440 ms | 90.6 job/min | 57% |
| 前缀缓存，时间戳在末尾（补丁 2） | 156 ms | 96% | **49%** | **173 ms** | **117.5 job/min** | 74% |

- **前台 TTFT 降为 1/10**：每轮约 850 个 prompt token 里 96–97% 来自缓存。只有第一个对话的第一轮是冷的（3 轮里有一轮的「首轮 TTFT」是 860 ms）。
- **时间戳的位置决定了后台缓存有没有用**：时间戳在开头时，后台只能复用模板头和「今天是 2026-12-17」这十几个 token（7%）；挪到末尾后命中 49%，后台 prefill 时间降为 2/5，后台吞吐再涨 30%。
- 时间戳在开头时后台吞吐也涨了 80%，但不是后台自己命中了缓存：前台不再每轮重算 850 个 token，空出来的算力给了后台。
- JSON 模式：所有自然结束（`finish_reason=stop`）的后台输出 100% 是合法 JSON；不合法的 0–4% 全部是被 `max_tokens=96` 截断的。语法约束只能保证「停下来时」合法，截断是调用方要处理的情况。
- 这组实验跑了两次（第二次加了截断统计）。p50 两次一致；前台 p95 每轮只有 12 个样本，基本等于最大值，两次差了一倍（同一配置 339 和 758 ms），所以表里不放 p95。

**指标 ④：保守预留 vs 乐观分配**（`--slots 8`，闭环 8 路并发，每轮 32 个请求，`--no-prefix-cache`；KV 占用由 `/metrics` 每 0.2 秒采样求平均）

| 负载 | 分配方式 | 吞吐 | TTFT p50 | 平均忙碌 slot | KV 预留 / 实际使用 | 每轮抢占 / 重算 |
|---|---|---|---|---|---|---|
| 短回答：`max_tokens 512`，实际约 20–40 token，`-c 2048` | 保守 | 169 tok/s | 750 ms | 2.6 | 1401 / 118 cells（8%） | – |
| | 乐观（`--kv-chunk 32`） | **236 tok/s** | **79 ms** | 5.9 | 399 / 278 cells（70%） | 0 / 0 |
| 长回答：`max_tokens 256`，实际接近上限，`-c 1024` | 保守 | 214 tok/s | 3264 ms | 2.8 | 836 / 320 cells（38%） | – |
| | 乐观（`--kv-chunk 32`） | **268 tok/s** | 321 ms | 6.1 | 815 / 712 cells（87%） | 17 / 1473 |

- 保守预留在 `max_tokens` 远大于实际输出时浪费严重：预留了 1401 个 cell，实际只用了 118 个，8 个 slot 平均只开了 2.6 个。
- 我原本预计长回答时乐观分配会因为反复抢占而吃亏。实测每轮抢占 17 次、重算约 1500 个 token（约占生成量的 20%），但并发从 2.8 提到 6.1，decode 是访存瓶颈，batch 变大的收益盖过了重算，吞吐仍高 25%。
- 代价在单个请求身上：ITL p50 从 13 ms 升到 20 ms，单请求 decode 速度从 76 降到 40 tok/s。总吞吐和单请求速度的取舍和指标 ① 相同。

**指标 ⑤：缓存前缀会不会拖慢 decode**（`-c 8192 --slots 1 --cache-seqs 8`：先灌入 7 条约 900 token 的缓存前缀，共 7336 个 cell，再测单个请求的 decode 速度）

| | 池里的缓存 | 单请求 decode 速度 | ITL p50 |
|---|---|---|---|
| `--no-prefix-cache` | 0 | 121.6 tok/s | 8.2 ms |
| 前缀缓存 | 7336 cells | 120.7 tok/s（−0.7%） | 8.3 ms |

我原本的假设是：attention 要扫到「已占用 cell 的最高下标」，缓存前缀占的 cell 会让每一步多读约 90 MB 的 K/V，decode 应该慢 20% 左右。**实测只慢 0.7%，假设不成立**。查源码：CPU 的 flash attention 内核（`ggml-cpu/ops.cpp`）逐个读 mask，遇到 `-INFINITY` 就 `continue`，不读这个 cell 的 K/V，所以被 mask 的 cell 只花读 mask 的代价。这个结论只对 CPU + flash attention（当前默认 `auto` 时开启）成立；关掉 flash attention 或换后端，要重测。

**这组数字的局限（面试会被问）**：
- 0.5B 模型、纯 CPU，一个 decode step 只要 10–20 ms。分块 prefill、抢占这些和 step 时长相关的结论，在 7B 或 GPU 上要重测。
- 指标 ② 每个配置 60 个前台样本（3 轮 × 20），p99 接近每轮的最大值。
- 指标 ③ 是合成负载：结构照 Orbit 的代码，文本是自己写的，**不是 Orbit 真实流量**；每轮前台只有 12 个样本。
- 指标 ④ 是闭环压测，只试了一组 `-c` 和 `--kv-chunk`；抢占次数对这两个参数很敏感。
- 整套实验在一台机器上跑了一遍（指标 ③ 跑了两遍），没有跨机器、跨时段的重复。

## 调度器设计（面试要能讲清）

**一个 step 做的事**（`Engine::step`）：

1. 检查取消
2. 乐观分配模式下，给每个要 decode 的 slot 确保有下一个 token 的 cell（`grow_kv`）
3. 组 batch。每个 slot 要处理的是输入（prompt + 已生成的 token）中还不在 KV 里的部分：只剩 1 个的是 decode，直接放入；剩多个的是 prefill，按「interactive 优先、先来先做」分配本 step 的 `--prefill-chunk` 预算。输入的最后一个 token 要 logits
4. 一次 `llama_process`，然后有 logits 的 slot 采样

prefill 和 decode 用同一套逻辑（「把 KV 补到输入长度」），所以前缀复用（KV 已有一部分）和抢占恢复（输入多了已生成的 token）都不需要特殊分支。

**准入**（`Engine::admit` / `plan`）在每个 step 前执行：

1. 队头请求（按虚拟时间）需要一个空 slot。`plan()` 在所有序列里找与它的输入前缀最长的那条，决定复用多少（最多 `输入长度 - 1`，最后一个 token 要重新算出 logits）、写进哪条序列，并检查 KV 预留是否装得下（可淘汰的缓存前缀不计入占用）
2. 装不下且开了 `--preempt`：如果队头是交互请求，就抢占一个排在它之后的后台请求，然后重试
3. 排队中被取消的请求不需要 slot，直接返回 `cancelled`

**取舍（都是面试题）**：

1. **slot 和 `seq_id` 解耦**。如果每个 slot 固定一个 `seq_id`，请求结束后 KV 只能留在这个 slot 里，slot 一被占用缓存就没了；被抢占的请求也没地方存 KV。现在 `n_seq_max = slots + cache_seqs`，空闲序列就是缓存条目。在统一 KV 池里，多出来的序列不占额外内存（cell 上只是多一个 seq 位）。`--kv-split` 下每个序列独占 `n_ctx / n_seq` 个 cell，多开序列会让每个 slot 变小，所以这时不开额外序列。
2. **前缀共享是零拷贝的**。同一个 KV stream 内，`llama_memory_seq_cp` 只给匹配位置的 cell 加上目标 `seq_id`（见 `llama-kv-cache.cpp` 的 `seq_cp`），不复制数据。跨 stream（`--kv-split`）只支持整段复制，所以分离模式下只能接管空闲序列自己留下的缓存。
3. **接管还是共享：让丢掉的缓存 token 最少**。最长匹配在一条空闲序列上时，有两种做法：直接接管它（它在匹配点之后的 token 被截掉），或者把前缀共享到另一条空闲序列（那条序列原有的内容被覆盖）。第一版总是接管，引擎测试抓到了问题：Qwen 的模板在没有 system 消息时会补一段默认 system prompt，前台和后台请求因此共享开头约 4 个 token，交互请求就为了复用 4 个 token 接管了被抢占请求停放的序列，毁掉了 34 个 token 的缓存，而旁边就有一条空序列。现在比较两种做法各丢多少 token，取少的。
4. **KV 预留在共享时是保守的**。运行中的请求按 `prompt + max_new` 记账，不扣除共享的前缀；缓存前缀按自身长度记账。实际占用的 cell 是并集，不超过这个总和，所以不会超卖，代价是共享带来的内存节省没有转化成更高的并发。要精确记账，需要按 cell 做引用计数，相当于自己维护一份 llama.cpp 内部的元数据。
5. **缓存前缀占着 cell，会不会拖慢 decode**。llama.cpp 的统一 KV 池用一张 mask 做 attention，扫描范围是「已占用 cell 的最高下标」（`get_n_kv`，按 256 对齐），不是当前序列自己的长度。我原以为缓存前缀会让每一步多读大量 K/V，指标 ⑤ 实测只慢 0.7%：CPU 的 flash attention 内核遇到被 mask 的 cell 直接跳过，不读 K/V。这个结论依赖后端和 flash attention，换环境要重测。（vLLM 的 PagedAttention 按每个序列的 block table 只算自己的 block，从结构上就没有这个问题。）
6. **前缀复用是精确的，前提是对比方式正确**。同一个 prompt 重跑一次（复用 65/66 个 token，最后 1 个 token 单独算），输出和第一次不同；但和「冷启动、在同一位置切分 prefill」的结果逐 token 一致。原因是一个 token 的 KV 取决于它所在 batch 的形状（不同 batch 大小走不同的矩阵乘路径，浮点累加顺序不同）。所以 `test_engine` 用后者作为参照：复用路径和冷启动只差在 batch 形状上，位置和数值都没有错。
7. **抢占的边界**。只有交互请求能抢，只抢后台请求，而且只抢虚拟时间比它晚的（后台请求的虚拟时间是 `t_submit + aging`）。所以一个已经等了超过 aging 的后台请求不会再被抢，抢占不会饿死后台。另外先估算「把所有可抢的都抢掉能不能装下」，装不下就一个都不抢，避免白白丢掉后台的进度。
8. **抢占的恢复成本**。被抢请求的生成进度（已生成的 token、采样器和语法状态、计时）保存在 `Request::gen` 里，按原 `t_submit` 插回队列。它的 KV 留作缓存前缀：恢复时如果还在，只需重新 decode 最后 1 个 token；被 LRU 淘汰了，就要重算 prompt + 已生成部分。测试里两种情况各测一次：保留 KV 时 `recomputed_tokens = 0`、输出与不抢占逐 token 一致；不保留时重算 40 个 token。
9. **乐观分配的规则**。准入只预留 `输入 + kv_chunk`；每个 step 前，按虚拟时间从早到晚给要 decode 的 slot 补 cell；不够时先淘汰缓存前缀，再抢占虚拟时间最晚的运行中请求（可能是它自己）。最早的请求永远不会被抢，而单个请求最多需要 `n_ctx_seq` 个 cell，所以系统总能推进，不会活锁。代价是请求实际输出接近 `max_tokens` 时会反复抢占和重算（指标 ④ 的长回答组）。被抢的请求按原 `t_submit` 回到队头，严格队头规则保证它先于新请求拿到 KV，抖动不会无限放大。
10. **JSON 模式的采样快路径**。语法采样器要逐个检查候选 token 的文本，Qwen 的词表有 15 万。照搬 llama.cpp `common` 的做法：先用普通采样链采出一个 token，只检查这一个；不合法时才对全词表做语法约束再重新采样。采样在引擎线程上串行进行，慢路径会拖住同一 batch 的所有 slot，所以这一步很关键。
11. **严格队头 vs 允许小请求插队**：最高优先级的请求装不下时，后面能装下的小请求也不放行。这样会损失一点利用率，但大请求不会被一直插队饿死。单测 `test_head_that_does_not_fit_blocks_smaller_ones` 固定了这个行为。被抢占的请求按原 `t_submit` 插回，通常就在队头，同样受这条规则保护。
12. **预留 slot vs 抢占**：预留 slot 实现简单，交互请求到来时一定有位置，代价是后台满载时始终有一个 slot 空着。抢占让后台能用满所有 slot，交互请求来了再让出，代价是被抢的请求要恢复（KV 还在就几乎免费，被淘汰了就要重算）。指标 ② 的最后三行是这组对比。
13. **老化用虚拟到达时间，而且不突破预留**：interactive 的虚拟时间是 `t_submit`，background 是 `t_submit + aging`，取更早的那个。后台请求只让给比它晚到不足 `aging` 的交互请求，两类都不会饿死。老化后的后台请求仍然不能占用预留 slot。
    - 第一版的规则是「后台请求等待超过 aging 就排到所有 interactive 前面」，但交互请求自己不会变老。指标 ② 的实验跑出了问题：单 slot、6 路后台的稳态下，队列里永远有等了超过 5 秒的后台请求，交互请求被饿死，实验超时。修复后补了回归测试 `test_old_background_flow_cannot_starve_interactive`。抢占沿用同一个虚拟时间（第 7 条），所以两条规则不会互相打架。
14. **prefill 预算按 step 算，不按 slot 算**：它限制的是「这个 step 让正在吐字的序列多等多久」。chunk 越小，decode 越平滑（ITL 越稳），但长 prompt 的 TTFT 越长，prefill 的 batch 效率也越低。
15. **统一 KV 池 vs 按序列切分**（`--kv-split`）：统一池（默认）让短请求和长请求共享容量，也是零拷贝前缀共享的前提；代价见第 5 条。llama.cpp 分配 cell 时不要求连续（`find_slot(ubatch, cont=false)`），所以统一池不会因碎片而分配失败，按 token 数记账就够了。
16. **批处理下 greedy 输出可能变**：同一个 prompt 单独跑和跟别的请求一起跑，greedy 输出可能不同。原因和第 6 条相同：batch 组成不同，矩阵乘的累加顺序就不同，top-2 logits 很接近时 argmax 会翻转（batch invariance 问题）。第 2 周实测：`--slots 8` 一个一个跑与 `--slots 1` 结果 8/8 一致，8 个一起跑只有 5~6/8 一致，输出仍然通顺切题，不是隔离 bug。

**HTTP 层与并发**：

1. **线程池容量**：cpp-httplib 是阻塞模型，排队中的请求也占着一个 worker，所以 worker 上限设为 `slots + queue + 32`。等待 worker 的连接也有上限，超出直接关闭。
2. **请求体上限 8 MiB、读超时 5 s**。
3. **优雅退出的顺序**：`engine.stop()`（运行中的请求以 `cancelled` 结束；排队中的没开始的收到 503，被抢占过、已经输出了一部分的以 `cancelled` 结束）-> `server.wait_idle(3s)` -> `server.stop()`。
4. **指标的线程安全**：引擎线程在每个 step 后把 gauge 快照和计数写进一个带锁的结构，HTTP 线程读快照。锁每个 step 拿几次，没有争用。
5. **`plan()` 在队列锁内执行**：`pop_next` 的 `fits` 回调里做前缀匹配，复杂度是「序列数 × 输入长度」，最坏约百万次比较（约 1 ms），期间入队的 HTTP 线程要等。当前规模可以接受；序列数或上下文再大一个量级，就该改成先 `peek` 在锁外算、再 `pop`。

6. **在途计数用 RAII**：流式响应的 `InFlight` 对象由两个回调共同持有，httplib 销毁 Response 时计数自动减一，不依赖哪个回调最后执行。

**早期就定下的点**：

1. **为什么只有一个引擎线程**：`llama_context` 不能多线程并发使用；开多个 context，KV 内存要翻 N 倍，而算力本来就只有一份。正确做法是把多个序列放进同一个 batch：decode 阶段瓶颈在访存，权重读一次就能服务所有序列。
2. **为什么分词放在 HTTP 线程**：引擎线程是瓶颈，只让它跑模型；准入控制要在入队前就知道 prompt 长度。`llama.h` 注明分词 API 线程安全。
3. **RAII 与析构顺序**：`Engine` 的成员按 model -> context -> batch -> slots/seqs 的顺序声明，析构时反过来。构造函数中途抛异常时，已构造的成员会自动释放。deleter 是空结构体，所以 `unique_ptr` 和裸指针一样大。请求结束时采样器在引擎线程上释放，不会在模型析构之后才由 HTTP 线程释放。
4. **Request 的生命周期**：由 HTTP worker 和引擎通过 `shared_ptr` 共同持有。客户端断开时，HTTP 侧设置 `cancelled` 后直接返回，不必等引擎。`Request::gen` 只有引擎线程读写。
5. **UTF-8**：一个 token 可能只包含半个汉字，引擎先扣住不完整的尾部，等后续 token 补全再发；非法字节直接放行，由 JSON 层替换。
6. **分词的两个坑**：`llama_tokenize` 溢出时返回 `INT32_MIN`，不能直接取负（有符号溢出是 UB）；有些模型的 chat template 自带 BOS，`add_special=true` 会再加一个，所以遇到两个连续 BOS 时去掉一个。
7. **为什么不手写 epoll**：瓶颈在推理，端侧客户端只有个位数，手写 epoll 没有收益。llama.cpp 自带的 server 用的也是 cpp-httplib。

## Orbit 接入

见 [examples/orbit/README.md](examples/orbit/README.md)。要点：

- Orbit 的 LLM 层本来就分成 `LLM_*`（前台 agent 循环，带 tools）、`BG_LLM_*`（记忆抽取、反思等）、`QUARANTINE_LLM_*`（解析不可信的邮件和网页）。后两类都是 `complete(json_mode=True)`，可以直接指向 Fugue；前台依赖 tool calling，Fugue 还不支持，继续用云端模型。
- 补丁 1：`{prefix}_PRIORITY` 作为 `X-Priority` 头发出，后台调用因此走 background。
- 补丁 2：读 Orbit 代码时发现，记忆抽取的 prompt 第一行是精确到分钟的 `今天是 {today}`，前缀缓存几乎完全失效。把这一行挪到末尾，效果见指标 ③。这条对云端 API 的 prompt caching 同样成立。
- 指标 ③ 用的是按 Orbit 结构构造的合成负载，**不是 Orbit 真实流量的回放**；真实数据要打上补丁跑一段时间后读 `/metrics`。

## llama.cpp 版本说明

锁定在 `b13414`。`llama_decode` / `llama_batch_init` / `llama_batch_get_one` 都已标记为**废弃**，代码用的是新接口：

- `llama_batch_ext_init(ctx)`（容量 = `n_batch`）、`llama_batch_ext_add_token`（返回 batch 下标）、`llama_batch_ext_set_pos`（位置手动设置）、`llama_batch_ext_set_output_logits`
- `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)`；`llama_sampler_sample(smpl, ctx, idx)`，`idx` 用 batch 下标
- `llama_memory_seq_rm(mem, seq, p0, -1)`：删除 `[p0, ∞)`，`p0 = -1` 删整条序列
- `llama_memory_seq_cp(mem, src, dst, p0, p1)`：复制 `[p0, p1)`；同一 stream 内只改元数据，跨 stream 只支持整段
- `kv_unified`（默认 false）：false 时每个序列独占 `n_ctx / n_seq_max` 个 cell；true 时 `n_ctx_seq = n_ctx`
- attention 的扫描范围 `n_kv` = 已占用 cell 的最高下标按 256 对齐（`llama_kv_cache::get_n_kv`）
- `llama_sampler_init_grammar(vocab, gbnf, "root")`：语法约束；JSON 语法照抄自 `grammars/json.gbnf`

大模型记忆里的大多是旧 API。**一律以 `third_party/llama.cpp/include/llama.h` 和 `src/llama-kv-cache.cpp` 为准。**

## 之后

- **Tool calling**：Orbit 前台迁过来的前提。需要 llama.cpp `common/` 的 Jinja 模板和输出解析（现在构建时关掉了 `LLAMA_BUILD_COMMON`）。
- **真实 Orbit 流量**：打补丁跑一段时间，用 `/metrics` 的数据替换指标 ③ 的合成负载；用 Orbit 的 LongMemEval 评测衡量 0.5B 模型做记忆抽取的质量。
- **更大的模型 / GPU**：0.5B 在 CPU 上一个 step 只要几十毫秒，所有「step 时长」相关的结论（分块 prefill、抢占的收益）在 7B 或更慢的设备上要重测。
- **精确的共享记账**：按 cell 引用计数，让前缀共享省下的 KV 变成更高的并发。
