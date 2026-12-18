# 把 Orbit 的后台模型调用接到 Lantern

Orbit 的 LLM 层已经把调用分成三组环境变量（`myagent/llm.py`、`myagent/cli.py`）：

| 前缀 | 用途 | 调用方式 | 放到 Lantern 上？ |
|---|---|---|---|
| `LLM_*` | 前台 agent 循环 | `stream()`，带 `tools` | **不行**：Lantern 不支持 tool calling，会直接返回 400 |
| `BG_LLM_*` | 记忆抽取、反思、事件记忆、概念图谱、学习路径…… | `complete()`，多数带 `json_mode=True` | 可以，优先级 `background` |
| `QUARANTINE_LLM_*` | 每日简报里解析不可信的邮件、网页、论文 | `complete(json_mode=True)` | 可以，优先级 `background`；不可信内容留在本机处理也更合适 |

所以现在能落地的分工是：**前台对话继续用云端模型，后台任务交给本机的 Lantern**。前台什么时候也能迁过来，取决于 Lantern 什么时候支持 tool calling（需要 llama.cpp `common/` 里的 Jinja 模板和输出解析，不在这一周的范围里）。

## 1. 启动 Lantern

```bash
~/build/lantern/release/lantern -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -c 8192 --slots 4 --prefill-chunk 64
```

注意 `-c`：Orbit 默认按 128k 上下文估算，而 Lantern 的单个请求最多 `-c - 1` 个 prompt token，超过会返回 400。记忆抽取的输入一般只有几百 token，问题不大；但 `/dream` 这类会把整个画像塞进去的任务要留意。

## 2. 打补丁并配置 Orbit

```bash
cd C:/Data/Project/Agents/MyAgent
git apply /path/to/lantern/examples/orbit/0001-llm-priority-header.patch
git apply /path/to/lantern/examples/orbit/0002-memory-prompts-timestamp-last.patch   # 可选，原因见第 3 节
```

`.env`（或 Orbit 设置页里对应的字段）：

```ini
BG_LLM_BASE_URL=http://127.0.0.1:8080/v1
BG_LLM_MODEL_ID=qwen2.5-0.5b-instruct-q4_k_m
BG_LLM_API_KEY=unused
BG_LLM_PRIORITY=background

QUARANTINE_LLM_BASE_URL=http://127.0.0.1:8080/v1
QUARANTINE_LLM_MODEL_ID=qwen2.5-0.5b-instruct-q4_k_m
QUARANTINE_LLM_API_KEY=unused
QUARANTINE_LLM_PRIORITY=background
```

补丁 1 只做一件事：把 `{prefix}_PRIORITY` 作为 `X-Priority` 请求头发出去（Lantern 已经支持这个头）。不设这个变量时行为和原来完全一样，其他 OpenAI 兼容服务也会忽略这个头。

`json_mode=True` 不需要改：Lantern 会把 `response_format: {"type": "json_object"}` 映射成 JSON 语法约束采样，0.5B 模型也能保证输出可解析的 JSON（`parse_json` 不会因为格式问题抛异常；内容质量是另一回事）。

## 3. 补丁 2：为什么要把时间戳挪到 prompt 末尾

`EXTRACT_PROMPT` 和 `UPDATE_PROMPT` 的第一行是 `今天是 {today}。`，而 `today = fmt_time(clock.now())` 精确到分钟。前缀缓存只能复用"从第一个 token 开始完全相同"的部分，所以两次记忆抽取只要不在同一分钟，就只能共享开头的十来个 token，后面四百多 token 的指令每次都要重新 prefill。

补丁把这一行挪到 system prompt 的最后，指令主体在一天之内都是稳定前缀。效果见主 README 的指标 ③：`stamp first` 对比 `stamp last`。同样的问题还出现在 `memory/dream.py`、`life/trips.py` 等 prompt 里，补丁只改了调用最频繁的两处。

这和云端 API（OpenAI、Anthropic、DeepSeek）的 prompt caching 是同一个规则：**稳定内容放前面，易变内容放后面**。所以即使不用 Lantern，这个改动对 Orbit 现在用的云端模型也省钱。

## 4. 怎么验证接上了

```bash
curl -s http://127.0.0.1:8080/metrics | grep -E 'lantern_requests_finished_total|lantern_prompt_(cached_)?tokens_total|lantern_slots_busy'
```

- `priority="background"` 的计数在涨，说明请求头生效了。
- `lantern_prompt_cached_tokens_total / lantern_prompt_tokens_total` 就是前缀命中率。

## 还没做的

- 真实 Orbit 流量下的数据：主 README 里的指标 ③ 用的是 `bench/agent_workload.py` 模拟的 Orbit 形状的负载（结构照 Orbit 代码，文本是合成的），不是 Orbit 的真实日志回放。打完补丁跑一天 Orbit，再读 `/metrics`，才是真实数据。
- 前台 tool calling（见上表）。
- 0.5B 模型做记忆抽取的**质量**没有评估。Orbit 的 LongMemEval 评测（`eval/`）可以直接指向 Lantern 跑，这是衡量"端侧模型能不能接这个活"的正确方法。
