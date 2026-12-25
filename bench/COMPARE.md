# 对比实验方案：Fugue、vLLM、SGLang

> **2026-12-24 补注**：正式结果测完之后，Fugue 用「后台保底份额」（`--bg-share`）换掉了 `--aging-ms`，`compare.py` 里 Fugue 的两组参数也随之改了。下面是测量前写定的原文，没有改动。要复现当时的结果，请用提交 `b8d7e84` 的代码。

这份方案在正式测量**之前**写定并提交。看到结果后不改配置、不换指标；Fugue 输了也照实写，再分析原因。

## 问题

同一张消费级显卡上，后台任务持续占用推理服务时，前台请求的首 token 延迟（TTFT）能不能守住？代价是多少后台吞吐？

## 指标

- **主指标**：前台 TTFT p95。同时给出它和自身空载 p95 的比值（slowdown），用来去掉大部分内核和量化格式的差异。
- **代价**：窗口内的后台吞吐（tok/s），按服务端报告的 token 数算。
- 参考：TTFT p50、ITL p95。

## 固定条件

| 项目 | 设定 |
|---|---|
| 硬件 | RTX 5070 Ti 16 GB，WSL2，驱动 591.86（CUDA 13.1） |
| 模型 | Qwen3-8B。Fugue 用官方 Q8_0 GGUF，vLLM 和 SGLang 用官方 FP8。都是 8 位，但格式不同 |
| KV 池 | 三家都是 16384 token，16 位 KV |
| 并发上限 | 16（另有一组 vLLM 为 64） |
| 前台 | 每秒到达 1 个，每轮 60 个，prompt 约 45 token，最多输出 64 token |
| 后台 | 8 / 16 / 32 路，每路做完一个立刻发下一个；prompt 约 380 token，最多输出 256 token |
| 采样 | temperature 0；prompt 末尾都加 `/no_think`；每个 prompt 开头带不同编号，前缀缓存基本用不上 |
| 轮数 | 3 轮。每轮每个配置重新启动服务，第 2 轮配置顺序反过来；每次启动后先跑一段不计数的预热 |

## 七组配置

| 名称 | 说明 |
|---|---|
| `fugue-fifo` | 连续批处理，先来先服务，不抢占 |
| `fugue-preempt` | 优先级 + 抢占 + KV 保留，`--aging-ms 60000` |
| `vllm-default` | 默认调度（先来先服务） |
| `vllm-priority` | `--scheduling-policy priority` |
| `vllm-priority-cap64` | 同上，并发上限 64 |
| `sglang-default` | 默认调度 |
| `sglang-priority` | `--enable-priority-scheduling`，优先级差 100，超过默认抢占阈值 10 |

- **为什么多一组上限 64**：并发到上限时，vLLM 0.35.0 只让高优先级请求排到队首，不会抢占正在运行的请求（KV 不够时才抢）；Fugue 和 SGLang 1.0.1 会抢。上限统一为 16 对 vLLM 不利，放宽到 64 才能看出不靠抢占能做到多好。32 路后台约需 2 万 token 的 KV，超过了 16384，所以这一组也会遇到 KV 不够的情况。
- **为什么老化是 60 秒**：后台排队超过老化时间后就不能再被抢占。Fugue 的默认值 5 秒小于 32 路后台时的正常排队时间（估算约 8 秒），优先级会失效。这个值在测量前定下。
- **vLLM 的注意力后端**：统一用 FlashInfer，在本机编译。它默认的 flash-attn 内核在这个驱动上加载失败。
- 其余参数都用各家默认值。Fugue 的 `--prefill-chunk 512` 沿用试跑时的值，没有专门调过。

## 判断有没有问题的依据

- 有请求失败的那一格不计入结果，重测。
- 超过 5% 的请求没生成到 `max_tokens` 就结束时，在结果里标出来，因为各家的工作量不同了。
- 显存几乎占满（剩余不到 500 MiB）的那一格会标出来：Windows 可能把部分显存挪到内存，拖慢引擎。这一格要腾出显存后重测。
- 开始前检查：显存占用不超过 2.5 GB、没有残留的压测或推理进程、CPU 和显卡空闲、代码已提交。不满足就不开始。
- 3 轮的范围如果重叠，就不下"谁更快"的结论。

## 已知的局限

- Q8_0 和 FP8 不是同一种格式，GPU 内核也不同，绝对值的差距不能全归到调度上。
- 显卡同时在输出 Windows 桌面，有少量干扰。
- 每轮的 p95 只来自 60 个请求，由最慢的几个决定，所以要看 3 轮的范围。
- 只测了短 prompt、单卡、单机。vLLM 和 SGLang 的强项（大并发、多卡）不在范围内。

## 运行

```bash
bash bench/setup_compare.sh                          # 装环境，只做一次，下载约 9 GB
python3 bench/compare.py run --models DIR --smoke    # 试跑，确认七组都能跑通
python3 bench/compare.py run --models DIR            # 正式测量
```

`DIR` 下要有 `Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf` 和 `Qwen3-8B-FP8/`。结果在 `results/compare-<时间>/`：`summary.md` 是表格，`raw.jsonl` 每格一行，`meta.json` 记录版本和完整启动命令。中断后用 `--resume 结果目录` 接着跑。
