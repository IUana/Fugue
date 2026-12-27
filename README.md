<p align="center">
  <img src="assets/logo.png" width="180" alt="Fugue">
</p>

<h1 align="center">Fugue</h1>

<p align="center">
  <i>Every voice in time. Every thought in flow.</i><br>
  让每一次对话及时得到回应，让每一段思考从容接续。
</p>

https://github.com/user-attachments/assets/831e25db-99fc-44e3-912a-026c6bb0b09e

面向 Agent 负载的端侧 LLM 推理调度服务。C++17，基于 llama.cpp 的 C API，对外提供 OpenAI 兼容的流式接口。

核心问题：**一台资源受限的设备上，多个 Agent 任务抢同一份算力时，怎么调度**。比如用户正在等的交互回复，不应该被后台的批量摘要任务卡住；几十个共享同一段 system prompt 的请求，不应该每次都把它重新算一遍。

<p align="center">
  <a href="assets/architecture.svg"><img src="assets/architecture.svg" width="100%" alt="Fugue 系统架构图：HTTP 线程池、线程间共享结构、引擎线程和 KV 池"></a>
</p>

## 当前状态：第 4 周（看板、GPU 对比、真实流量）

第 1–2 周：
- [x] llama.cpp 以 submodule 形式引入，锁定在 `b13414`（`ce8635e`）
- [x] RAII 封装；HTTP 线程负责解析和分词，单个引擎线程独占 `llama_context`
- [x] 连续批处理、按 KV 预留的准入控制、两级优先级 + 虚拟时间老化、预留 slot、分块 prefill、取消、优雅退出

第 3 周：
- [x] **slot 与序列解耦**：slot 是计算通道，`seq_id` 是 KV 句柄。没有 slot 持有的序列就是一条缓存的前缀
- [x] **前缀 KV 复用**：新请求取与它前缀最长的序列。在统一 KV 池里用 `llama_memory_seq_cp` 共享（只改 cell 元数据，零拷贝），只 prefill 剩下的部分；LRU 淘汰
- [x] **抢占**：交互请求等不到 slot 或 KV 时，踢掉一个后台请求，放回队列，保留生成进度。被抢请求的 KV 留作缓存前缀，没被淘汰的话恢复只需 1 个 decode step
- [x] **乐观 KV 分配**（`--kv-alloc optimistic`）：只预留 prompt + 一小段，按需增长；KV 用完时先淘汰缓存，再抢占排在最后的运行中请求
- [x] **JSON 模式**：`response_format: json_object` 映射成 llama.cpp 的语法约束采样（先采样再校验，不合法才对全词表做约束）
- [x] **`/metrics`**（Prometheus 文本格式）：队列、slot、KV、前缀命中、抢占、step 耗时、TTFT、ITL 直方图
- [x] **实验加固**：每组 3 轮报告中位数和范围；固定时间窗口测后台吞吐；测 ITL；采样 `/metrics` 算 KV 利用率
- [x] **Orbit 接入**：读了 Orbit 的 LLM 层，给出补丁和配置（`examples/orbit/`），并用按 Orbit 结构构造的 Agent 负载测前缀复用（指标 ③）
- [x] 引擎测试（真模型）：前缀复用与冷启动逐 token 一致、抢占恢复与不抢占逐 token 一致、乐观分配在 KV 紧张时全部完成、JSON 合法、排队中取消立即返回；ASan/UBSan、TSan 下全部通过，另有 TSan 下的 HTTP 并发压测

第 4 周：
- [x] **看板**：内置 `/dashboard` 页面，另有 Prometheus + Grafana 配置（`examples/monitoring/`）
- [x] **CUDA 构建**（`cuda` preset），在 Qwen3-8B 上跑通
- [x] **和 vLLM、SGLang 对比**：后台满载时，前台延迟守不守得住、代价是多少（指标 ⑥）
- [x] **真实 Orbit 流量**：影子模式跑了 6 天，配对比较两种 prompt 布局（指标 ③ 的补充）
- [x] **后台保底代替老化**（`--bg-share`）：前台优先，只有前台占满算力时后台才拿到保底份额，不再需要按负载调等待时间（调度器设计第 13 条）。32 路后台时，默认参数下前台 p95 从 2827 ms 降到 82 ms（指标 ⑥ 的补充实验）
- [x] **Qwen3-8B 重放真实 Orbit 流量**：查出并修复 JSON 模式只返回 `{}` 的问题；内容质量还不够，Orbit 继续用云端模型（指标 ⑦）
- [x] **和 Superfluid 对比**：它是最接近的同类项目；前台一直占满时，它的默认配置会饿死后台，Fugue 的保底能防住（见「相关工作」）

## 目录

```
src/
  main.cpp            参数解析与校验、组装、信号处理与优雅退出
  engine.h/.cpp       调度器：admit（plan -> start_slot / 抢占）-> step（grow_kv -> 组 batch -> llama_process -> 采样）
  request_queue.h     两级优先级的有界队列：pop_next、peek_next、requeue
  bg_share.h          后台保底份额：按生成的 token 记账，决定什么时候轮到后台
  request.h           Request（含跨抢占保留的 GenState）、Event、TokenChannel
  metrics.h/.cpp      Prometheus 直方图与文本格式
  engine_state.h      看板用的状态快照和调度事件日志（只含编号、token 数和时间）
  web/dashboard.html  看板页面，构建时编进二进制
  tokenizer.h/.cpp    chat template + 分词，只读，可多线程调用
  http_server.h/.cpp  /v1/chat/completions、/v1/models、/healthz、/metrics、/dashboard
  llama_handles.h     unique_ptr + 自定义 deleter 的 RAII 封装
  utf8.h              按完整 UTF-8 字符切分 token 片段
tests/test_basics.cpp 队列调度规则、后台保底、通道、UTF-8、直方图格式（不需要模型）
tests/test_engine.cpp 真模型上的前缀复用、抢占、后台保底、乐观分配、JSON、取消，以及 HTTP 层的排队名额和线程数（FUGUE_TEST_MODEL）
bench/bench.py        压测：closed / mixed（固定窗口）/ saturate（前台占满）三种模式，多轮，ITL，采样 /metrics
bench/agent_workload.py  按 Orbit 结构构造的 Agent 负载：多轮对话 + 四类后台 JSON 任务
bench/run_experiments.sh 指标 ①–⑤ 的完整实验，结果写到 results/
bench/compare.py      指标 ⑥：Fugue、vLLM、SGLang 对比；方案见 bench/COMPARE.md，环境用 bench/setup_compare.sh 装
bench/compare_share.py 指标 ⑥ 的补充实验：旧老化规则对比后台保底
bench/compare_superfluid.py  Fugue 和 Superfluid 对比；方案见 bench/COMPARE_SUPERFLUID.md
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
FUGUE_TEST_THREADS=2 ctest --preset asan -j 8   # 真模型用例可以并行；asan 和 tsan 各约 10 分钟
```

| preset | 用途 |
|---|---|
| `dev` | RelWithDebInfo，日常开发 |
| `release` | 压测出数字时用 |
| `cuda` | Release + CUDA，GPU 上跑；`nvcc` 不在 PATH 里时要设 `CUDACXX` 和 `CUDAToolkit_ROOT` |
| `asan` | ASan/UBSan，查内存错误和 batch 下标越界 |
| `tsan` | TSan，查数据竞争（会关掉 ggml 的 OpenMP，避免误报） |

指标 ①–⑤ 用纯 CPU 的 `release` 构建测，指标 ⑥ 用 `cuda` 构建测。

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
| `--bg-share` | 10 | 交互请求占满算力时，后台仍能拿到的生成 token 百分比（0–50）。这是目标值：每次只保一个后台请求，所以最多约 1/slot 数，16 个 slot 时实测 6.2%。0 表示不保底，后台可能饿死 |
| `--fifo` | 关 | 忽略优先级，按提交时间先来先服务，用作实验基线；不能和 `--preempt` 同时用 |
| `-c` | 4096 | KV 总容量（token） |
| `--kv-split` | 关 | 每个序列独占 `n_ctx / n_seq` 个 cell，而不是共享一个池 |
| `--no-prefix-cache` | 关 | 请求结束就释放 KV，不做前缀复用 |
| `--cache-seqs` | = slots | 只用来存缓存前缀的额外序列数（`--kv-split` 下为 0） |
| `--preempt` | 关 | 交互请求可以抢占运行中的后台请求 |
| `--kv-alloc` | conservative | `optimistic`：只预留 prompt + `--kv-chunk`，按需增长 |
| `--kv-chunk` | 64 | 乐观分配每次增长的 cell 数 |
| `--queue` | 64 | 交互和后台各自的排队上限，超过时只有这一类返回 429；`--fifo` 时两类合计 |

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

> 这组数字是用旧的老化规则测的（`--aging-ms`，默认 5 秒）。表里的 `--aging-ms 0` 现在写成 `--fifo`；换成后台保底之后还没有重测。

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

**指标 ③ 补充：真实 Orbit 流量（影子模式，2026-12-19 至 12-24）**

Orbit 照常用云端模型，每次后台调用的同一个请求同时复制给两个 Fugue 实例：`orig` 收原样的 prompt，`stamp_last` 收把时间戳挪到末尾的 prompt。所以这是同一请求、同一时刻的配对比较（做法见 [examples/orbit/README.md](examples/orbit/README.md)）。模型和 CPU 与上面相同，每个实例 `-t 6 -c 8192 --slots 4 --reserved 0 --prefill-chunk 64`。日志共 321 条，去掉 75 条不是日常使用产生的（主要是评测脚本），剩 246 条，全部成功返回。

| 调用类型 | 条数 | 前缀命中率 `orig` → `stamp_last` | prefill p50 | 配对平均节省（95% 区间） | 更快的条数 | 被截断的条数 |
|---|---|---|---|---|---|---|
| 记忆抽取（时间戳到分钟） | 54 | **4.1% → 26.9%** | 2447 → 1977 ms | 547 ms（468–622） | 48 / 54 | 1 → 5 |
| 记忆更新（时间戳到分钟） | 38 | **4.5% → 25.5%** | 1627 → 975 ms | 601 ms（483–715） | 34 / 38 | 0 → 0 |
| 其他（两边 prompt 完全相同，作对照） | 154 | 42.9% → 42.7% | 223 → 217 ms | 59 ms（18–102） | 88 / 154 | 6 → 3 |
| 合计 | 246 | 23.8% → 34.8% | 997 → 734 ms | 250 ms（203–297） | 170 / 246 | 7 → 8 |

- **方向和合成负载一致，幅度小得多**：合成负载的后台命中率（四类任务合计）是 7% → 49%，真实的记忆抽取是 4% → 27%。真实 prompt 长（中位数 1380 token），其中能复用的固定指令只有约 360 token，所以抽取的命中率上限本来就只有四分之一左右。要再提高，得让更多内容变成稳定前缀。
- **命中率可信，延迟的差值偏大一些**。对照组两边的 prompt 一样，命中率也一样，但 `orig` 仍然平均慢 59 ms，说明延迟里有和布局无关的偏差。可能是 `orig` 那边同时还在算更长的抽取 prefill，没有验证。结论以命中率为主。
- **JSON 不合法的输出全部是到 1024 token 上限被截断的**。抽取里 `stamp_last` 有 5 条、`orig` 有 1 条，按配对检验 p ≈ 0.22，样本不够，不能说布局影响了质量，也不能说没影响。对照组里同样的 prompt 也有一边截断、一边没截断的情况。
- **0.5B 模型还接不了记忆抽取**：云端模型判断「没有事实可记」的 16 条里，0.5B 两种布局都没有一条给出空结果。除 `stamp_last` 有 4 条被截断外，每条都至少输出了一条事实。
- 局限：只有一个用户的 6 天数据；两个实例共用一台机器的 CPU；内容质量没有系统评测。日志里有完整 prompt，涉及隐私，只公开汇总数字。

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
- 指标 ①–⑤ 都是 0.5B 模型、纯 CPU，一个 decode step 只要 10–20 ms。抢占的效果在 GPU + 8B 上重测过（指标 ⑥），分块 prefill 的取舍还没有。
- 指标 ② 每个配置 60 个前台样本（3 轮 × 20），p99 接近每轮的最大值。
- 指标 ③ 的主表是合成负载：结构照 Orbit 的代码，文本是自己写的；每轮前台只有 12 个样本。真实流量的数字在它的补充里，只覆盖后台调用。
- 指标 ④ 是闭环压测，只试了一组 `-c` 和 `--kv-chunk`；抢占次数对这两个参数很敏感。
- 整套实验在一台机器上跑了一遍（指标 ③ 跑了两遍），没有跨机器、跨时段的重复。

### 指标 ⑥：Fugue、vLLM、SGLang 对比（2026-12-24，GPU）

问题：同一张消费级显卡上，后台任务持续占用推理服务时，前台请求的首 token 延迟能不能守住，代价是多少后台吞吐？

方案在测量前写定并提交（[bench/COMPARE.md](bench/COMPARE.md)），看到结果后没有改配置，也没有换指标。

- **环境**：RTX 5070 Ti 16 GB，WSL2；vLLM 0.35.0，SGLang 1.0.1，llama.cpp `ce8635e`。
- **模型**：Qwen3-8B，都是 8 位。Fugue 用官方 Q8_0 GGUF，vLLM 和 SGLang 用官方 FP8。
- **资源**：KV 池都是 16384 token，并发上限都是 16。另加一组上限 64 的 vLLM，因为它的优先级调度不会为了腾并发位置而抢占，统一用 16 对它不利。
- **负载**：前台每秒 1 个请求（46 token 输入、64 输出）；后台 8 / 16 / 32 路持续发请求（约 380 token 输入、256 输出）。
- **轮数**：3 轮，每轮重启服务，每格每轮 60 个前台请求。63 格全部有效，没有失败的请求，所有请求都生成到了 `max_tokens`。
- **Fugue 的老化时间是 `--aging-ms 60000`，不是当时默认的 5000**。排队超过老化时间的后台请求不能再被抢占，而 32 路后台时排队约 8 秒，用默认值的话优先级会失效。测完之后，这条规则换成了不用按负载调的后台保底（调度器设计第 13 条），下面的数字仍是旧规则测的。

**前台 TTFT p95，单位 ms（主指标，越低越好；3 轮中位数 [范围]）**

| 配置 | 后台 8 路 | 16 路 | 32 路 |
|---|---|---|---|
| Fugue FIFO | 100 [80..123] | 2709 [2692..2725] | 7819 [7769..7908] |
| **Fugue 抢占** | 95 [92..97] | 81 [74..82] | 70 [63..86] |
| vLLM 默认 | 46 [42..83] | 1574 [1571..2065] | 5692 [5690..5962] |
| vLLM 优先级 | 43 [42..83] | 847 [847..940] | 910 [902..933] |
| vLLM 优先级，上限 64 | 47 [45..47] | 144 [124..222] | 328 [257..330] |
| SGLang 默认 | 88 [59..118] | 2133 [2017..2345] | 7085 [6524..7525] |
| SGLang 优先级 | 171 [112..187] | 66 [65..166] | 78 [48..124] |

**后台吞吐，单位 tok/s（代价，越高越好）**

| 配置 | 后台 8 路 | 16 路 | 32 路 |
|---|---|---|---|
| Fugue FIFO | 516 [514..517] | 761 [761..764] | 767 [755..769] |
| **Fugue 抢占** | 517 [517..517] | 752 [713..753] | 752 [728..756] |
| vLLM 默认 | 633 [623..633] | 1102 [944..1102] | 1102 [1100..1103] |
| vLLM 优先级 | 633 [614..633] | 1098 [1017..1099] | 1101 [1072..1101] |
| vLLM 优先级，上限 64 | 621 [600..636] | 1125 [1084..1126] | 1681 [1541..1683] |
| SGLang 默认 | 569 [501..573] | 934 [888..966] | 956 [918..972] |
| SGLang 优先级 | 528 [500..570] | 865 [819..936] | 851 [848..941] |

<details>
<summary>其他指标：和空载的比值、空载 p95、TTFT p50、ITL</summary>

每格是后台 8 / 16 / 32 路的中位数。

| 配置 | p95 是空载的几倍 | 空载 TTFT p95（ms） | TTFT p50（ms） | ITL p50（ms） | ITL p95（ms） | ITL p99（ms） |
|---|---|---|---|---|---|---|
| Fugue FIFO | 5.5 / 151 / 431 | 18 / 18 / 18 | 29 / 907 / 6239 | 13.7 / 15.7 / 15.7 | 16.5 / 77.4 / 77.3 | 66 / 81 / 80 |
| Fugue 抢占 | 5.3 / 4.5 / 3.9 | 18 / 18 / 18 | 29 / 35 / 34 | 13.7 / 15.7 / 15.7 | 16.5 / 76.2 / 76.1 | 63 / 82 / 83 |
| vLLM 默认 | 1.5 / 52 / 190 | 31 / 30 / 31 | 36 / 483 / 4206 | 11.8 / 12.5 / 12.4 | 22.4 / 24.5 / 13.9 | 24 / 51 / 68 |
| vLLM 优先级 | 1.4 / 28 / 30 | 30 / 30 / 30 | 36 / 393 / 494 | 11.8 / 12.5 / 12.5 | 22.5 / 14.2 / 13.5 | 24 / 51 / 52 |
| vLLM 优先级，上限 64 | 1.6 / 4.3 / 9.6 | 30 / 29 / 30 | 36 / 37 / 46 | 11.9 / 12.8 / 14.0 | 23.2 / 24.7 / 27.9 | 28 / 107 / 119 |
| SGLang 默认 | 3.9 / 103 / 369 | 20 / 20 / 19 | 38 / 805 / 4961 | 12.7 / 13.6 / 13.5 | 13.7 / 15.9 / 14.7 | 19 / 45 / 16 |
| SGLang 优先级 | 7.6 / 3.3 / 3.8 | 22 / 21 / 21 | 41 / 44 / 44 | 13.3 / 14.3 / 14.7 | 16.0 / 22.4 / 22.2 | 20 / 54 / 54 |

Fugue 抢占组每轮的抢占次数（中位数）：0 / 56 / 55。

</details>

**结论**

- **抢占有效，而且几乎不花吞吐**：32 路后台时，Fugue 自己的前台 p95 从 7819 ms 降到 70 ms，后台吞吐只少约 2%（两组的范围有重叠）。这组对比的内核、模型、量化都一样，差别只来自调度，是最干净的证据。
- **延迟和 SGLang 的优先级模式打平**：16 路和 32 路的范围都重叠，不能说谁更快。32 路时 SGLang 的后台吞吐高 13%。
- **上限同为 16 时，前台延迟远低于 vLLM**：32 路时 70 对 910 ms。vLLM 要等一个正在运行的请求结束才有位置，但它的后台吞吐高 46%。
- **把 vLLM 的上限放宽到 64，请求基本不用等并发位置，p95 降到 328 ms，吞吐是 Fugue 的 2.2 倍**。只要后台吞吐也重要，这个配置更划算。Fugue 只在「前台延迟优先」时占优。
- **后台只有 8 路时，Fugue 输给 vLLM**（95 对 43–47 ms）。这时并发位置没用完，抢占一次都没发生，调度帮不上忙。

**Fugue 输在哪里**（数字来自实测，因果是推断，还没做实验验证）

1. **吞吐**：上限同为 16 时，和 vLLM 的差距可以拆成两部分。decode 一步更慢，ITL p50 是 15.7 对 12.5 ms，慢约 26%。另外，按「16 路 ÷ ITL p50」估算，Fugue 约 20% 的时间花在纯 decode 之外（主要应该是 prefill），vLLM 约 9%。两部分相乘，和实测的总吞吐差距吻合。这主要是推理内核和量化格式的差别，前后台调度补不上。
2. **ITL 尾部**：16 路和 32 路时，前台 ITL p95 约 76 ms，其他两家的中位数都不超过 28 ms。原因应该是 `--prefill-chunk 512` 装得下一整个后台 prompt，带 prefill 的那一步因此从约 16 ms 拉长到约 76 ms。每个请求要 1 步 prefill、256 步 decode，16 路时约 6% 的步带 prefill，刚好落进 p95；8 路时约 3%，所以只在 p99 上看得到（63 ms）。把 chunk 调小应该能改善，代价是 prefill 更碎。
3. **并发上限没用满 KV**：16 个 slot 最多用约 1 万 token，KV 池有 16384。vLLM 上限 64 那组的吞吐主要就来自更大的 batch，它的日志里 KV 占用经常到 97% 以上，并因为 KV 不够而抢占。

**局限**

- Q8_0 和 FP8 不是同一种格式，GPU 内核也不同，跨引擎的绝对差距不能全归到调度上。
- 每轮的 p95 只由 60 个请求里最慢的几个决定。SGLang 优先级组的波动尤其大，它在 8 路时反而比 16 路慢，原因没有查。
- 只测了一张卡、短 prompt、几乎没有前缀命中的负载。大并发和多卡是 vLLM、SGLang 的强项，不在范围内。
- 各家基本用默认参数，都没有专门调优；显卡同时在输出 Windows 桌面。
- 原本还想加一组小模型的 CPU 对比，因为时间不够没有做。

以后调整 Fugue 的参数（chunk、slot 数）再测，会作为补充实验单独列出，不替换上面的数字。

复现：切到提交 `b8d7e84`，构建后运行 `python3 bench/compare.py run --models DIR`，约 2 小时。之后的版本已经没有 `--aging-ms`。

### 指标 ⑥ 补充：后台保底代替老化（2026-12-24，GPU）

正式对比里，Fugue 要手动把老化时间调到 60 秒，优先级才不会失效。换成后台保底（调度器设计第 13 条）之后，用默认参数能不能守住前台延迟？

负载、模型、轮数都和指标 ⑥ 一样，三组穿插着测。旧规则用正式对比时的那份程序（`b8d7e84`），另外两组用 `49f204c`。27 格全部有效，没有失败的请求。

| 配置 | 指标 | 后台 8 路 | 16 路 | 32 路 |
|---|---|---|---|---|
| FIFO（`--fifo`） | 前台 TTFT p95（ms） | 103 [87..125] | 2723 [2696..2770] | 7849 [7748..7900] |
| 旧规则，默认老化 5 秒 | | 85 [38..96] | 78 [75..86] | 2827 [2802..3264] |
| **后台保底，默认 10%** | | 93 [88..98] | 73 [72..82] | **82 [62..89]** |
| FIFO（`--fifo`） | 后台吞吐（tok/s） | 516 [503..516] | 761 [756..762] | 763 [762..769] |
| 旧规则，默认老化 5 秒 | | 517 [510..517] | 753 [752..756] | 758 [758..759] |
| **后台保底，默认 10%** | | 516 [516..517] | 753 [743..757] | 752 [752..757] |

- **测量前定的两条标准都达到了**：16 路和 32 路时，新规则的前台 p95 不超过 100 ms；后台吞吐比 FIFO 最多低 5%（实测最多低 1.4%）。
- **旧规则在 32 路时失效**：每轮只抢占了 3 次，新规则是 56 次。后台排队超过 5 秒就不能再被抢，前台只能等 slot 空出来。
- **不是全面更快**：16 路时新旧两组的范围重叠，8 路时三组没有差别（slot 没占满，不需要抢占）。新规则的好处是不用按负载调参数。
- **这个负载测不出保底本身的效果**：前台每秒只到 1 个请求，远没有占满 16 个 slot，后台不缺算力。保底只在引擎测试和一次 CPU 对照里验证过：1 个 slot、前台不停发请求时，默认参数下 200 token 的后台请求 23.6 秒做完；`--bg-share 0` 时，30 秒内一个 token 都没拿到。后来在 GPU 上补测了前台占满 16 个 slot 的情况，见「相关工作」的场景 B。

复现：先用 `cuda` preset 构建 `b8d7e84`，把程序另存一份，再构建当前版本，然后运行 `FUGUE_OLD=旧程序路径 python3 bench/compare_share.py run --models DIR`，约 50 分钟。

### 指标 ⑦：Qwen3-8B 能不能接 Orbit（2026-12-24，GPU，重放真实流量）

**后台**：把影子日志里 309 条日常使用的真实后台请求原样发给 Fugue（Qwen3-8B Q8_0，`-c 16384 --slots 8 --reserved 0 --prefill-chunk 512`，greedy），和云端模型当时的答案比较。

第一次重放发现一个 bug：输出 100% 是合法 JSON，但 309 条里有 **194 条恰好是 `{}`**。Qwen3 回答前要先写 `<think>`，JSON 语法不允许，模型就直接收尾。官方模板在关闭思考时会先填一段空的 `<think></think>`，`llama_chat_apply_template` 没有这段。补上之后 `{}` 为 0，**309 条全部字段齐全**。教训是「JSON 合法」不等于「有内容」，指标要查到字段。

| 和云端答案比较 | Qwen3-8B（修复后） | Qwen2.5-0.5B（影子日志） |
|---|---|---|
| 字段齐全 | 309 / 309 | 216 / 246 |
| 记忆抽取：覆盖云端抽到的事实（按摘抄的原话匹配） | 44 / 54 | 8 / 51 |
| 记忆抽取：摘抄的原话确实是用户说的 | 45 / 58 | 7 / 85 |
| 记忆抽取：云端判断没有可记的，也给出空结果 | 1 / 17 | 0 / 16 |
| 记忆更新：每条事实的操作一致 | 42 / 56 | 13 / 53 |
| 学习证据：云端为空时也为空 | 36 / 36 | 0 / 33 |
| 邮件和动态：普通内容误标成推广或钓鱼 | 34 / 118 | 71 / 86 |

**前台**：从最近 7 天的真实对话里抽 100 次调用（云端用了工具和没用工具的各 50 次，每次带 67 个工具、约 7900 token 的工具定义），用 vLLM 跑 Qwen3-8B-FP8，只看它想调用什么，不执行。云端用了工具的 50 次里，第一个工具相同的只有 18 次（关闭思考）和 14 次（开启思考），没有调用工具的有 19 次和 27 次。

- **结论**：8B 能稳定输出要求的格式，但没有事实可记时仍然会写，还会把普通内容标成钓鱼，所以 Orbit 的长期记忆和前台都留在云端，Fugue 不做 tool calling。
- 局限：云端答案只是参照，不是标准答案；只有一个用户的数据；前台样本来自 9 个会话，其中 57 次因为超过 32768 token 裁掉了旧历史。日志涉及隐私，只公开汇总数字。

## 相关工作

端侧大模型的前后台调度已经有人做，Fugue 不是第一个。最接近的几项（2026-12-26 调研）：

| 工作 | 和 Fugue 的关系 |
|---|---|
| [Superfluid](https://github.com/basecompute/superfluid)（[arXiv 2611.17753](https://arxiv.org/abs/2611.17753)） | **最接近**，比 Fugue 早公开。Rust 写的调度层，能驱动 llama.cpp、MLX 等；四级优先级、请求级抢占、前缀共享，还支持会话恢复和多机。下面有实测 |
| [Agent.xpu](https://arxiv.org/abs/2506.24045) | 同样面向个人 Agent 的前台和后台，有抢占和防饥饿；针对 Intel 核显 + NPU，自己写推理后端 |
| [CoolFill](https://arxiv.org/abs/2612.28004) | 本地共享引擎，用等工具返回的空隙跑后台任务；重点是散热，基于 MLX |
| [EdgePace](https://arxiv.org/abs/2610.37307) | 改 llama.cpp，在 prefill 和 decode 中间插暂停点；前台是传感器任务，不是大模型请求 |
| [BROS](https://arxiv.org/abs/2504.09590)、[VTC](https://arxiv.org/abs/2401.00588) | 服务器端：前者混跑实时和尽力而为的请求，后者按 token 记账做公平调度，和后台保底思路相近 |

### 和 Superfluid 的实测对比（2026-12-26，GPU）

同一张 RTX 5070 Ti、同一个 Qwen3-8B Q8_0 文件、同一个版本的 llama.cpp，并发上限都是 16。Superfluid 是 v0.2.12，调度参数用默认值。方案在正式测量前写定（[bench/COMPARE_SUPERFLUID.md](bench/COMPARE_SUPERFLUID.md)）。3 轮，36 格全部有效，没有失败的请求。表里是中位数 [范围]。

**场景 B：前台一直占满所有位置，后台还能不能跑？** 48 个前台客户端不停发请求，4 路后台，测 60 秒：

| 配置 | 后台收到的 token | 前台吞吐（tok/s） | 前台 TTFT p95（ms） |
|---|---|---|---|
| **Fugue（默认保底）** | **3514 [3465..3548]** | 895 [885..904] | 3248 [3206..3261] |
| Fugue，`--bg-share 0` | 0 [0..0] | 1014 [954..1015] | 2117 [2088..2397] |
| Superfluid（默认配置） | 0 [0..0] | 711 [624..716] | 3323 [3128..3857] |

- **默认配置下，Superfluid 的后台被饿死**：3 轮里一个 token 都没拿到，和关掉保底的 Fugue 一样。它的后台请求等得再久，也只能升到和前台同级，而同级时仍然前台先走。它可以用 `--class-lanes` 限制前台的并发数，也许能避免，没有测。
- **保底有代价**：和不保底相比，前台吞吐低 12%，TTFT p95 高 53%。
- **保底实际是 6.2%，不是 10%**：每次只放一个后台请求，16 个 slot 时最多约 1/16（调度器设计第 13 条）。
- 前台 TTFT p95 和 Superfluid 的范围重叠，不能说谁更快。24 个客户端时，后台的结果相同（Fugue 3521，另外两组都是 0）。

**场景 A：后台占满所有位置，前台每秒来 1 个请求。** 负载和指标 ⑥ 相同：

| 后台 | 配置 | 前台 TTFT p95（ms） | 空闲时 p95（ms） | p95 是空闲时的几倍 | 后台吞吐（tok/s） |
|---|---|---|---|---|---|
| 16 路 | **Fugue** | **97 [63..100]** | 18 [18..20] | 4.9 [3.6..5.7] | **746 [714..749]** |
| | Superfluid | 511 [484..532] | 91 [88..100] | 5.8 [4.9..5.8] | 404 [382..410] |
| 32 路 | **Fugue** | **93 [76..95]** | 19 [18..21] | 4.9 [3.6..5.2] | **737 [717..738]** |
| | Superfluid | 547 [400..553] | 88 [83..89] | 6.2 [4.8..6.2] | 412 [405..423] |

- **Fugue 的延迟更低、吞吐更高，但这不能证明调度更好**：变慢倍数的范围重叠，而且 Superfluid 空闲时就慢，说明差距主要在执行层。
- **原因只查清了一部分**：Superfluid 给每个并发位置单独一块 KV，常把整段 KV 经主机内存搬动。另外做的一次诊断里，这类拷贝约占负载时间的 1/5，其余的差距没有查清。它主要在 Apple 芯片上开发，统一内存上拷贝应该便宜得多，所以这个结果只说明独立显卡上的情况。
- 表里的 Superfluid 把会话日志放在内存。它默认每个 token 先同步到磁盘再发出，WSL 磁盘同步一次约 4 ms，32 路时后台吞吐只有 225 tok/s，这是测试环境造成的，不拿来比较。

**局限**：只有一台机器、一个模型、短 prompt，前缀缓存基本用不上；Superfluid 的功能更多，这些开销也算在它的延迟里；场景 B 是极端负载，个人助手很少遇到，它检验的是防饥饿机制，不代表日常体验。

## 调度器设计（面试要能讲清）

**一个 step 做的事**（`Engine::step`）：

1. 检查取消
2. 乐观分配模式下，给每个要 decode 的 slot 确保有下一个 token 的 cell（`grow_kv`）
3. 组 batch。每个 slot 要处理的是输入（prompt + 已生成的 token）中还不在 KV 里的部分：只剩 1 个的是 decode，直接放入；剩多个的是 prefill，按「interactive 优先、先来先做」分配本 step 的 `--prefill-chunk` 预算。输入的最后一个 token 要 logits
4. 一次 `llama_process`，然后有 logits 的 slot 采样

prefill 和 decode 用同一套逻辑（「把 KV 补到输入长度」），所以前缀复用（KV 已有一部分）和抢占恢复（输入多了已生成的 token）都不需要特殊分支。

**准入**（`Engine::admit` / `plan`）在每个 step 前执行：

1. 队头请求需要一个空 slot。队头平时是最早的交互请求，没有交互请求时是最早的后台请求；轮到后台保底、又没有后台在跑时，反过来后台先（第 13 条）。`plan()` 在所有序列里找与它的输入前缀最长的那条，决定复用多少（最多 `输入长度 - 1`，最后一个 token 要重新算出 logits）、写进哪条序列，并检查 KV 预留是否装得下（可淘汰的缓存前缀不计入占用）
2. 装不下且开了 `--preempt`：如果队头是交互请求，就抢占提交最晚的后台请求，然后重试
3. 排队中被取消的请求不需要 slot，直接返回 `cancelled`

**取舍（都是面试题）**：

1. **slot 和 `seq_id` 解耦**。如果每个 slot 固定一个 `seq_id`，请求结束后 KV 只能留在这个 slot 里，slot 一被占用缓存就没了；被抢占的请求也没地方存 KV。现在 `n_seq_max = slots + cache_seqs`，空闲序列就是缓存条目。在统一 KV 池里，多出来的序列不占额外内存（cell 上只是多一个 seq 位）。`--kv-split` 下每个序列独占 `n_ctx / n_seq` 个 cell，多开序列会让每个 slot 变小，所以这时不开额外序列。
2. **前缀共享是零拷贝的**。同一个 KV stream 内，`llama_memory_seq_cp` 只给匹配位置的 cell 加上目标 `seq_id`（见 `llama-kv-cache.cpp` 的 `seq_cp`），不复制数据。跨 stream（`--kv-split`）只支持整段复制，所以分离模式下只能接管空闲序列自己留下的缓存。
3. **接管还是共享：让丢掉的缓存 token 最少**。最长匹配在一条空闲序列上时，有两种做法：直接接管它（它在匹配点之后的 token 被截掉），或者把前缀共享到另一条空闲序列（那条序列原有的内容被覆盖）。第一版总是接管，引擎测试抓到了问题：Qwen 的模板在没有 system 消息时会补一段默认 system prompt，前台和后台请求因此共享开头约 4 个 token，交互请求就为了复用 4 个 token 接管了被抢占请求停放的序列，毁掉了 34 个 token 的缓存，而旁边就有一条空序列。现在比较两种做法各丢多少 token，取少的。
4. **KV 预留在共享时是保守的**。运行中的请求按 `prompt + max_new` 记账，不扣除共享的前缀；缓存前缀按自身长度记账。实际占用的 cell 是并集，不超过这个总和，所以不会超卖，代价是共享带来的内存节省没有转化成更高的并发。要精确记账，需要按 cell 做引用计数，相当于自己维护一份 llama.cpp 内部的元数据。
5. **缓存前缀占着 cell，会不会拖慢 decode**。llama.cpp 的统一 KV 池用一张 mask 做 attention，扫描范围是「已占用 cell 的最高下标」（`get_n_kv`，按 256 对齐），不是当前序列自己的长度。我原以为缓存前缀会让每一步多读大量 K/V，指标 ⑤ 实测只慢 0.7%：CPU 的 flash attention 内核遇到被 mask 的 cell 直接跳过，不读 K/V。这个结论依赖后端和 flash attention，换环境要重测。（vLLM 的 PagedAttention 按每个序列的 block table 只算自己的 block，从结构上就没有这个问题。）
6. **前缀复用是精确的，前提是对比方式正确**。同一个 prompt 重跑一次（复用 65/66 个 token，最后 1 个 token 单独算），输出和第一次不同；但和「冷启动、在同一位置切分 prefill」的结果逐 token 一致。原因是一个 token 的 KV 取决于它所在 batch 的形状（不同 batch 大小走不同的矩阵乘路径，浮点累加顺序不同）。所以 `test_engine` 用后者作为参照：复用路径和冷启动只差在 batch 形状上，位置和数值都没有错。
7. **抢占的边界**。只有交互请求能抢，只抢后台请求。唯一的例外是轮到后台保底时，提交最早的那个运行中的后台请求不能被抢，所以抢占不会饿死后台（第 13 条）。另外先估算「把所有可抢的都抢掉能不能装下」，装不下就一个都不抢，避免白白丢掉后台的进度。
8. **抢占的恢复成本**。被抢请求的生成进度（已生成的 token、采样器和语法状态、计时）保存在 `Request::gen` 里，按原 `t_submit` 插回队列。它的 KV 留作缓存前缀：恢复时如果还在，只需重新 decode 最后 1 个 token；被 LRU 淘汰了，就要重算 prompt + 已生成部分。测试里两种情况各测一次：保留 KV 时 `recomputed_tokens = 0`、输出与不抢占逐 token 一致；不保留时重算 40 个 token。
9. **乐观分配的规则**。准入只预留 `输入 + kv_chunk`；每个 step 前，按顺序给要 decode 的 slot 补 cell：正在用保底的后台请求最先，然后是交互请求，最后是其他后台请求，同类按提交时间。不够时先淘汰缓存前缀，再抢占排在最后的运行中请求（可能是它自己）。排第一的请求不会被抢，而单个请求最多需要 `n_ctx_seq` 个 cell，所以它总能推进；保底开关切换会改变顺序，但每次切换之前都必须先生成几十到几百个 token，所以也不会来回互抢而没有进展。代价是请求实际输出接近 `max_tokens` 时会反复抢占和重算（指标 ④ 的长回答组）。被抢的请求按原 `t_submit` 回到队头，严格队头规则保证它先于新请求拿到 KV，抖动不会无限放大。
10. **JSON 模式的采样快路径**。语法采样器要逐个检查候选 token 的文本，Qwen 的词表有 15 万。照搬 llama.cpp `common` 的做法：先用普通采样链采出一个 token，只检查这一个；不合法时才对全词表做语法约束再重新采样。采样在引擎线程上串行进行，慢路径会拖住同一 batch 的所有 slot，所以这一步很关键。模型的模板里有空思考段时，JSON 请求会在回答前补上它，否则 Qwen3 经常只输出 `{}`（指标 ⑦）；其他模型的 prompt 不变。
11. **严格队头 vs 允许小请求插队**：最高优先级的请求装不下时，后面能装下的小请求也不放行。这样会损失一点利用率，但大请求不会被一直插队饿死。单测 `test_head_that_does_not_fit_blocks_smaller_ones` 固定了这个行为。被抢占的请求按原 `t_submit` 插回，通常就在队头，同样受这条规则保护。
12. **预留 slot vs 抢占**：预留 slot 实现简单，交互请求到来时一定有位置，代价是后台满载时始终有一个 slot 空着。抢占让后台能用满所有 slot，交互请求来了再让出，代价是被抢的请求要恢复（KV 还在就几乎免费，被淘汰了就要重算）。指标 ② 的最后三行是这组对比。
13. **后台保底按生成的 token 算，不按等待时间算**（`bg_share.h`）。前台永远先走，也能抢占后台；只防一件事：前台一直占满所有 slot，后台一个 token 都拿不到。
    - **规则**（数字按默认的 10%）：有后台请求时记一笔「欠后台多少 token」。前台每生成 1 个加 0.1，后台每生成 1 个减 0.9，范围 0 到 64。涨到 64 就轮到后台：没有后台在跑时后台先出队，提交最早的那个运行中的后台不能被抢。降到 0 结束。没有后台请求时清零，后台不能攒份额。
    - **保证的内容**：每轮后台至少生成 72 个 token（或者提前做完）；两轮之间前台最多生成 640 个，再加上等一个正在跑的前台请求结束。这是按 token 保证的，不是按时间：前台回答很长，或者 prompt 很长而回答很短时，后台要等得更久。slot 多时保底是一个 slot，不到 10%：16 个 slot 时实测 6.2%。
    - **为什么不算 prefill**：如果算，长 prompt 的后台请求可能刚做完 prefill 份额就用光了，被抢时一个字都没输出。
    - **为什么换掉老化**。第一版规则是「后台等待超过 aging 就排到所有交互请求前面」，单 slot、6 路后台时交互请求被饿死。第二版给后台的到达时间加上 `aging` 再统一排序，不会饿死了，但等了多久反映的是队列有多长，不是后台有没有在跑：32 路后台时后台拿着 90% 以上的算力，却因为排队约 8 秒、超过默认的 5 秒而不能再被抢，优先级失效。没有一个等待时间能适合所有负载，所以改成直接看后台拿到了多少 token。
    - 保底的后台请求仍然不能占用预留 slot。回归测试 `test_waiting_long_gives_no_priority` 固定了「等得久不算理由」。
14. **prefill 预算按 step 算，不按 slot 算**：它限制的是「这个 step 让正在吐字的序列多等多久」。chunk 越小，decode 越平滑（ITL 越稳），但长 prompt 的 TTFT 越长，prefill 的 batch 效率也越低。
15. **统一 KV 池 vs 按序列切分**（`--kv-split`）：统一池（默认）让短请求和长请求共享容量，也是零拷贝前缀共享的前提；代价见第 5 条。llama.cpp 分配 cell 时不要求连续（`find_slot(ubatch, cont=false)`），所以统一池不会因碎片而分配失败，按 token 数记账就够了。
16. **批处理下 greedy 输出可能变**：同一个 prompt 单独跑和跟别的请求一起跑，greedy 输出可能不同。原因和第 6 条相同：batch 组成不同，矩阵乘的累加顺序就不同，top-2 logits 很接近时 argmax 会翻转（batch invariance 问题）。第 2 周实测：`--slots 8` 一个一个跑与 `--slots 1` 结果 8/8 一致，8 个一起跑只有 5~6/8 一致，输出仍然通顺切题，不是隔离 bug。
17. **排队名额按类别分开**：交互和后台各有 `--queue` 个名额。原来两类共用，优先级在入队之后才起作用，后台排满后交互请求直接收到 429。没有选「共用总数、给交互预留一部分」，因为那样交互请求仍能占满全部名额，后台连队都排不上，而第 13 条的保底只对已经入队的请求有效。被抢占的请求回队列时不受上限限制，但只计入后台。没标优先级的请求算交互。

**HTTP 层与并发**：

1. **线程池容量**：cpp-httplib 是阻塞模型，排队中的请求也占着一个 worker，所以 worker 上限设为 `2 × (slots + queue) + 32`。最坏情况是后台占满 slot 和自己的队列，随后运行中的后台全被抢占回队列，交互请求再占满 slot 和自己的队列。等待 worker 的连接也有上限，超出直接关闭。
2. **请求体上限 8 MiB、读超时 5 s**。
3. **优雅退出的顺序**：`engine.stop()`（运行中的请求以 `cancelled` 结束；排队中的没开始的收到 503，被抢占过、已经输出了一部分的以 `cancelled` 结束）-> `server.wait_idle(3s)` -> `server.stop()`。
4. **指标的线程安全**：引擎线程在每个 step 后把 gauge 快照和计数写进一个带锁的结构，HTTP 线程读快照。锁每个 step 拿几次，没有争用。
5. **`plan()` 在队列锁内执行**：`pop_next` 的 `fits` 回调里做前缀匹配，复杂度是「序列数 × 输入长度」，最坏约百万次比较（约 1 ms），期间入队的 HTTP 线程要等。当前规模可以接受；序列数或上下文再大一个量级，就该改成先 `peek` 在锁外算、再 `pop`。

6. **在途计数用 RAII**：流式响应的 `InFlight` 对象由两个回调共同持有，httplib 销毁 Response 时计数自动减一，不依赖哪个回调最后执行。
7. **一个端口只能有一个 Fugue**：httplib 默认开 `SO_REUSEPORT`，忘关旧服务又启动新的时不会报错，请求会被系统分给两个进程。这里换成 `SO_REUSEADDR`：端口被占用时启动失败，重启时也不用等旧连接的 TIME_WAIT 过去。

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
- 补丁 3：影子模式。Orbit 照常用云端模型，后台请求同时复制给 Fugue，结果只写日志。指标 ③ 补充里的真实流量数据就是这样来的。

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

- **用后台保底重测指标 ②**：表里的数字还是旧老化规则测的。
- **GPU 上的补充实验**：更小的 `--prefill-chunk`（验证 ITL 尾部的原因）、更多的 slot（把 KV 用满），以及缓存前缀的代价（指标 ⑤ 的结论只对 CPU 成立）。
- **精确的共享记账**：按 cell 引用计数，让前缀共享省下的 KV 变成更高的并发。
