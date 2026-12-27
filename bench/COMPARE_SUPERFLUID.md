# 对比实验方案：Fugue 和 Superfluid

[Superfluid](https://github.com/basecompute/superfluid)（arXiv 2611.17753）和 Fugue 最接近：同样在 llama.cpp 上做请求级优先级和抢占。这份方案在正式测量**之前**写定。看到结果后不改配置、不换指标；Fugue 输了也照实写。

> **2026-12-27 补注**：结果在 [README 的「相关工作」](../README.md#相关工作)。测完之后只加了这条补注和「运行」里的准备步骤，方案没有改。

## 问题

- **A，后台满载**：后台占满所有并发位置时，谁的前台延迟更低？后台吞吐差多少？
- **B，前台满载**：前台一直占满所有位置并且持续排队时，后台还能不能拿到算力？

B 的来由：Superfluid 的后台请求等得再久，最多升到和前台同级；从 v0.2.12 前后的源码看（`scheduler.rs` 的 `pop_admissible`），同级时仍然是前台先走。所以我推测这时后台一直轮不到。这只是读代码的推断，B 就是用来检验它的。Fugue 的保底（`--bg-share`，默认 10%）针对的正是这种情况。

## 固定条件

| 项目 | 设定 |
|---|---|
| 硬件 | RTX 5070 Ti 16 GB，WSL2 |
| 引擎 | 都是 llama.cpp `ce8635e`（b13414），同一台机器、同样的编译选项和 CUDA 13.1。Fugue 静态链接；Superfluid 用另编的动态库（`--llamacpp-lib`） |
| 模型 | 同一个文件：Qwen3-8B 官方 Q8_0 GGUF |
| KV 池 | 16384 token，f16 |
| 并发上限 | 16 |
| 采样 | temperature 0；prompt 末尾都加 `/no_think`；每个 prompt 开头带不同编号，前缀缓存基本用不上 |
| 轮数 | 3 轮。每轮每个配置重新启动服务，第 2 轮配置顺序反过来；启动后先跑一段不计数的预热 |
| 其余参数 | Superfluid 用默认值；Fugue 沿用指标 ⑥ 的参数，不重新调 |

前台请求在 Superfluid 里标 `interactive`，后台标 `background`（请求头 `x-superfluid-qos`）。

**A 的负载**与指标 ⑥ 相同：前台每秒 1 个，每轮 60 个，最多输出 64 token；后台 16 / 32 路，最多输出 256 token。

**B 的负载**：前台 24 / 48 个客户端，每个做完一个立刻发下一个，最多输出 64 token；3 秒后加入 4 路后台，再测 60 秒。48 个客户端时，即使 16 个位置同时空出来，队列里也还有前台在等，满足「持续排队」；24 个时，空位可能多于排队的前台，条件会断断续续地不满足。

## 配置

| 名称 | 场景 | 说明 |
|---|---|---|
| `fugue` | A、B | `--preempt`，默认保底 10% |
| `superfluid` | A、B | 默认调度参数，会话日志放内存（`--sessions /dev/shm/...`） |
| `superfluid-disk` | A | 同上，但会话日志按默认写磁盘，仅作参考 |
| `fugue-noshare` | B | `--preempt --bg-share 0`，对照组：确认负载真的能把后台饿死 |

**试跑之后、正式测量之前改过一次**（2026-12-26）。Superfluid 把每个 token 先同步到磁盘再发给客户端。这台机器的 WSL 磁盘同步一次约 4 ms，使它的 16 路吞吐从 783 降到 507 tok/s。这是测试环境的问题，不是调度的差别，所以主配置改成把会话日志放内存；A 另留一组默认配置。

## 指标和判断标准

- A：前台 TTFT p95（主指标）、后台吞吐。
- B：60 秒窗口内后台收到的 token 数（主指标）、窗口内做完的后台请求数、前台吞吐、前台 TTFT p95。
- 两家的 3 轮范围重叠，就不下「谁更好」的结论。
- B 里只有 48 个客户端的 3 轮后台 token 都是 0，才说「后台被饿死」；不是 0 就报告实际数字，不用这个词。
- 对照组 `fugue-noshare` 在 48 个客户端时后台不是 0，说明负载没有达到要求，B 作废，重新设计。
- 有请求失败的那一格不计入，重测。

## 已知的局限

- 只有一台机器、一张卡、一个模型，短 prompt。Superfluid 主要在 Apple 芯片上开发和测试，论文的数字也来自那里。
- b13414 不在 Superfluid 自己测过的版本列表里（它夹在测过的 b13405 和 b13559 之间）。
- Superfluid 要记会话日志，还隔了一层进程，功能比 Fugue 多，这些开销算在它的延迟里。日志放内存去掉了磁盘的部分，也就没有了断电后恢复会话的能力。
- Superfluid 的第一个数据块带 2 个 token（`<think>` 和换行），Fugue 每个 token 发一次。所以 Superfluid 的 TTFT 约多算一步 decode（十几毫秒），两家相差不到 20 ms 时不下结论。
- 按这组参数，Superfluid 的 KV 池是 17408 token（17 份 1024），比 Fugue 多 6%。这个负载最多用约 1 万 token，两家都用不满。
- B 是极端负载，个人助手很少遇到。它检验的是防饥饿机制，不代表日常体验。

## 运行

准备（只做一次）：CUDA 工具链沿用 `bench/setup_compare.sh` 装的；从 [Superfluid Releases](https://github.com/basecompute/superfluid/releases) 下载 v0.2.12 的 Linux x86-64 包，解压到 `~/cmp/superfluid/`；再用 Fugue 锁定的 llama.cpp 源码编一份动态库：

```bash
export CUDACXX=~/cmp/cuda/bin/nvcc CUDAToolkit_ROOT=~/cmp/cuda
cmake -S third_party/llama.cpp -B ~/build/fugue/llama-shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF
cmake --build ~/build/fugue/llama-shared --target llama -j
```

测量：

```bash
python3 bench/compare_superfluid.py A run --models DIR --smoke
python3 bench/compare_superfluid.py A run --models DIR
python3 bench/compare_superfluid.py B run --models DIR
```
