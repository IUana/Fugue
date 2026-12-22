# 用 Prometheus + Grafana 看 Fugue

自带看板（`/dashboard`）看单次调度过程，这里看一段时间内的趋势：TTFT、ITL、排队、slot、KV、前缀命中率、抢占和 step 耗时。

## 准备（WSL，只做一次）

把两个官方包解压到 `~/monitoring`，不需要 sudo，也不装系统服务。下载约 613 MB，解压后约 1.8 GB。

- Prometheus 3.17.0：<https://github.com/prometheus/prometheus/releases/download/v3.17.0/prometheus-3.17.0.linux-amd64.tar.gz>
- Grafana OSS 13.4.0：<https://dl.grafana.com/oss/release/grafana-13.4.0.linux-amd64.tar.gz>

## 运行

先启动 Fugue（默认 8080 端口），再在另一个终端运行：

```bash
bash examples/monitoring/run.sh
```

打开 <http://127.0.0.1:3000/d/fugue>。首次启动要等十几秒初始化数据库。按 Ctrl-C 会同时停掉两个服务。Fugue 用别的端口时，改 `prometheus.yml` 里的 `targets`。

日志里有两条 `no such file or directory`（`provisioning/plugins` 和 `provisioning/alerting`），是因为没用到这两项配置，不影响使用。

## 读图时注意

- TTFT、ITL 和 step 耗时的分位数由直方图桶估算。TTFT 在 5 秒以上只有 10 秒和 30 秒两个桶，读数会偏大：一次实测里压测脚本得到的 p95 是 8.5 秒，图上是 9.75 秒。**写报告用 `bench.py` 的数字，不用这里的。**
- 生成吞吐在请求结束时才计入，曲线有起伏是正常的。
