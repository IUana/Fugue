#!/usr/bin/env python3
"""Fugue vs vLLM vs SGLang under mixed load. The protocol is in bench/COMPARE.md. Run it in WSL/Linux.

  python3 bench/compare.py run --models DIR             all configurations, about 2.5 hours
  python3 bench/compare.py run --models DIR --smoke     the same path with short windows, to test the setup
  python3 bench/compare.py run --models DIR --resume results/compare-...    continue an interrupted run
  python3 bench/compare.py report results/compare-...   print the tables again

One pass starts every configuration once and measures every background load on it. Passes repeat
with the order reversed, so slow drift (temperature, other programs) does not favour one engine.
DIR holds Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf and Qwen3-8B-FP8/. The engines come from
bench/setup_compare.sh (--env, default ~/cmp).
"""

import argparse
import datetime as dt
import http.client
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from bench import fmt_range  # noqa: E402

PORT = 8110
KV_TOKENS = 16384
KV_BYTES = 36 * 2 * 8 * 128 * 2 * KV_TOKENS  # Qwen3-8B: 36 layers, K and V, 8 KV heads of 128, 16-bit
CAP = 16
CTX = 4096
SMI = "/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else "nvidia-smi"

# name -> (engine, extra server flags, bench.py flags)
CONFIGS = {
    "fugue-fifo": ("fugue", ["--slots", str(CAP), "--fifo"], ["--no-priority"]),
    "fugue-preempt": ("fugue", ["--slots", str(CAP), "--preempt"], []),
    "vllm-default": ("vllm", ["--max-num-seqs", str(CAP)], ["--no-priority"]),
    "vllm-priority": ("vllm", ["--max-num-seqs", str(CAP), "--scheduling-policy", "priority"], []),
    "vllm-priority-cap64": ("vllm", ["--max-num-seqs", "64", "--scheduling-policy", "priority"], []),
    "sglang-default": ("sglang", ["--max-running-requests", str(CAP)], ["--no-priority"]),
    "sglang-priority": ("sglang", ["--max-running-requests", str(CAP), "--enable-priority-scheduling"], []),
}
WORKLOAD = ["--mode", "mixed", "--fg-interval", "1.0", "--max-tokens", "64", "--bg-max-tokens", "256", "--unique", "--no-think"]
FULL = {"loads": [8, 16, 32], "passes": 3, "fg": 60, "idle": 20, "warmup_fg": 10}
SMOKE = {"loads": [8, 32], "passes": 1, "fg": 8, "idle": 4, "warmup_fg": 3}


GPU_HEADROOM = 500  # MiB. With less free than this, Windows may move GPU memory to system RAM, which slows an engine down


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu():
    """(used MiB, utilization %, temperature C)"""
    out = sh(SMI, "--query-gpu=memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits")
    return tuple(int(x) for x in out.splitlines()[0].split(","))


class GpuSampler:
    """Highest memory use and temperature while a cell is measured."""

    def __enter__(self):
        self.mem = self.temp = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        while not self.stop.wait(2):
            try:
                mem, _, temp = gpu()
            except (IndexError, ValueError):
                continue  # nvidia-smi gave no answer this time
            self.mem, self.temp = max(self.mem, mem), max(self.temp, temp)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def command(args, engine, extra):
    env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", FLASHINFER_NO_DOWNLOAD="1",
               CUDA_HOME=str(args.env / "cuda"), FLASHINFER_JIT_PREBUILD_MAX_JOBS="4")
    fp8 = str(args.models / "Qwen3-8B-FP8")
    net = ["--host", "127.0.0.1", "--port", str(PORT)]
    if engine == "fugue":
        cmd = [str(args.fugue), "-m", str(args.models / "Qwen3-8B-GGUF" / "Qwen3-8B-Q8_0.gguf"), "-ngl", "-1",
               "-c", str(KV_TOKENS), "--reserved", "0", "--prefill-chunk", "512", *net]
    elif engine == "vllm":
        cmd = [str(args.env / "venv-vllm/bin/vllm"), "serve", fp8, "--max-model-len", str(CTX), "--kv-cache-memory-bytes", str(KV_BYTES),
               "--gpu-memory-utilization", "0.85", "--attention-backend", "FLASHINFER", *net]
    else:
        cmd = [str(args.env / "venv-sglang/bin/python"), "-m", "sglang.launch_server", "--model-path", fp8, "--context-length", str(CTX),
               "--max-total-tokens", str(KV_TOKENS), "--mem-fraction-static", "0.85", *net]
    return cmd + extra, env


class Server:
    def __init__(self, args, name, log):
        self.args, self.name, self.log = args, name, log

    def __enter__(self):
        engine, extra, _ = CONFIGS[self.name]
        cmd, env = command(self.args, engine, extra)
        self.mem_before = gpu()[0]
        self.out = open(self.log, "a", encoding="utf-8")
        self.out.write(f"\n--- {dt.datetime.now():%F %T} {' '.join(cmd)}\n")
        self.out.flush()
        # its own session, so that stopping it reaches the worker processes; its own cwd, because
        # "python -m" imports from the current directory first
        self.proc = subprocess.Popen(cmd, env=env, cwd=self.args.env, stdout=self.out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            self.wait_ready()
        except BaseException:
            self.__exit__()
            raise
        return self

    def wait_ready(self, timeout=600):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited with {self.proc.returncode}, see {self.log}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
                conn.request("GET", "/v1/models")
                if conn.getresponse().status == 200:
                    return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError(f"{self.name} was not ready after {timeout} s, see {self.log}")

    def group_alive(self):
        self.proc.poll()  # reap the leader
        try:
            os.killpg(self.proc.pid, 0)
            return True
        except ProcessLookupError:
            return False

    def __exit__(self, *exc):
        for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
            if not self.group_alive():
                break
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            end = time.monotonic() + wait
            while self.group_alive() and time.monotonic() < end:
                time.sleep(0.5)
        self.out.close()
        end = time.monotonic() + 30  # the next engine needs the memory back
        while gpu()[0] > self.mem_before + 500 and time.monotonic() < end:
            time.sleep(1)


def preflight(args):
    """Things that would spoil the numbers without making anything fail."""
    problems = []
    me = {os.getpid(), os.getppid()}  # the parent can be a shell with this command line
    for line in sh("ps", "-eo", "pid,args").splitlines()[1:]:
        pid, _, cmd = line.strip().partition(" ")
        if int(pid) not in me and any(k in cmd for k in ("bench.py", "agent_workload.py", "compare.py run", "vllm serve", "sglang.launch_server", "cmake --build")):
            problems.append(f"still running: {pid} {cmd[:90]}")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            problems.append(f"port {PORT} is in use")
    load = os.getloadavg()[0]
    if load > 2:
        problems.append(f"the CPU is busy, 1-minute load average {load:.1f}")
    used, util, _ = gpu()
    if used > 2500:
        problems.append(f"{used} MiB of GPU memory in use before the start, close other GPU programs")
    if util > 40:
        problems.append(f"GPU utilization is {util}% before the start")
    for p in [args.fugue, args.env / "venv-vllm/bin/vllm", args.env / "venv-sglang/bin/python",
              args.models / "Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf", args.models / "Qwen3-8B-FP8/config.json"]:
        if not p.exists():
            problems.append(f"missing: {p}")
    return problems


def meta(args, plan):
    version = lambda venv, pkg: sh(str(args.env / venv / "bin/python"), "-c", f"import importlib.metadata as m; print(m.version('{pkg}'))")  # noqa: E731
    # core.autocrlf is off in WSL and on in Windows, so compare ignoring line endings
    code = ["src", "bench", "CMakeLists.txt", "CMakePresets.json"]
    dirty = sh("git", "-C", str(ROOT), "diff", "--ignore-cr-at-eol", "--name-only", "HEAD", "--", *code).splitlines()
    dirty += sh("git", "-C", str(ROOT), "ls-files", "--others", "--exclude-standard", "--", *code).splitlines()
    return {
        "started": f"{dt.datetime.now():%F %T}", "smoke": args.smoke, "plan": plan, "workload": WORKLOAD, "kv_tokens": KV_TOKENS,
        "configs": {n: {"command": command(args, e, x)[0], "bench": b} for n, (e, x, b) in CONFIGS.items() if n in args.configs},
        "git": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"), "uncommitted": dirty,
        "llama.cpp": sh("git", "-C", str(ROOT / "third_party/llama.cpp"), "rev-parse", "HEAD"),
        "vllm": version("venv-vllm", "vllm"), "sglang": version("venv-sglang", "sglang"),
        "gpu": sh(SMI, "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"),
    }


def load_flags(load, plan, warmup):
    flags = [*WORKLOAD, "--bg-concurrency", str(load), "--fg-requests", str(plan["warmup_fg"] if warmup else plan["fg"])]
    return flags if warmup else [*flags, "--idle-requests", str(plan["idle"])]


def measure(args, name, load, plan, out, label, warmup=False):
    engine, _, flags = CONFIGS[name]
    cmd = [sys.executable, str(ROOT / "bench/bench.py"), "--url", f"http://127.0.0.1:{PORT}", "--server", engine, *flags, *load_flags(load, plan, warmup)]
    if not warmup:
        cmd += ["--label", label, "--out", str(out / "raw.jsonl")]
    with GpuSampler() as g:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1800)
    if not warmup:
        with open(out / "gpu.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "mem_max": g.mem, "temp_max": g.temp}) + "\n")
    with open(out / "bench.log", "a", encoding="utf-8") as f:
        f.write(f"\n--- {label}{' warmup' if warmup else ''} exit {r.returncode}\n{r.stdout}")
    return r.returncode


def read_cells(out):
    """{(config, load, pass): record}. A cell that was measured again after a failure keeps the last record."""
    cells, gpus = {}, {}
    if (out / "gpu.jsonl").exists():
        for line in (out / "gpu.jsonl").read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            gpus[g["label"]] = g
    if (out / "raw.jsonl").exists():
        for line in (out / "raw.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            name, load, n = r["label"].split("|")
            cells[name, int(load), int(n)] = {**r, "gpu": gpus.get(r["label"], {})}
    return cells


def good(r):
    return r["ok"] == r["requests"] and r["bg_ok"] == r["bg_requests"] and not r.get("idle_failed")


def run(args):
    plan = SMOKE if args.smoke else FULL
    if args.resume:
        out = args.resume.resolve()
        old = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        args.smoke, plan = old["smoke"], old["plan"]
        args.configs = [n for n in CONFIGS if n in old["configs"]]
        now = meta(args, plan)
        changed = [k for k in ("configs", "workload", "kv_tokens", "git", "uncommitted", "llama.cpp", "vllm", "sglang", "gpu") if now[k] != old[k]]
        if changed:
            sys.exit(f"cannot resume, this changed since the run started: {', '.join(changed)}")
    problems = preflight(args)
    for p in problems:
        print("preflight:", p)
    if problems and not args.force:
        sys.exit("not starting; fix these, or pass --force for a run whose numbers you will not use")
    if not args.resume:
        info = meta(args, plan)
        if info["uncommitted"] and not args.smoke and not args.snapshot:
            sys.exit(f"commit first, a full run has to be reproducible: {', '.join(info['uncommitted'])}")
        out = ROOT / "results" / f"compare-{'smoke-' if args.smoke else ''}{dt.datetime.now():%Y%m%d-%H%M%S}"
        out.mkdir(parents=True)
        for f in info["uncommitted"]:
            if (ROOT / f).exists():
                (out / "code" / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, out / "code" / f)
        (out / "meta.json").write_text(json.dumps({**info, "forced": bool(problems)}, indent=1), encoding="utf-8")
    print(f"results: {out}", flush=True)

    failed = []
    for n in range(1, plan["passes"] + 1):
        order = args.configs if n % 2 else args.configs[::-1]
        for name in order:
            done = read_cells(out)
            todo = [x for x in plan["loads"] if not ((name, x, n) in done and good(done[name, x, n]))]
            if not todo:
                continue
            t0 = time.monotonic()
            try:
                with Server(args, name, out / f"server-{name}.log"):
                    print(f"{dt.datetime.now():%T} pass {n} {name}: ready after {time.monotonic() - t0:.0f} s", flush=True)
                    measure(args, name, max(plan["loads"]), plan, out, name, warmup=True)
                    for load in todo:
                        label = f"{name}|{load}|{n}"
                        code = measure(args, name, load, plan, out, label)
                        r = read_cells(out).get((name, load, n))
                        g = (r or {}).get("gpu", {})
                        if code or not r:
                            failed.append(label)
                        got = f"ttft p95 {r['ttft_p95']:.0f} ms, bg {r['bg_window_tok_s']:.0f} tok/s" if r and r.get("ttft_p95") else "no result"
                        print(f"{dt.datetime.now():%T}   bg={load}: {got}{'  FAILED' if code else ''}  (gpu {g.get('mem_max')} MiB, {g.get('temp_max')} C)", flush=True)
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                failed.append(f"{name} pass {n}")
                print(f"{dt.datetime.now():%T} {name}: {e}", flush=True)
    text = report(out)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    if failed:
        print("failed, use --resume to measure them again:", ", ".join(failed))
    return 1 if failed else 0


def report(out):
    info = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    cells = read_cells(out)
    lines = [f"# {out.name}", "", f"{info['gpu']}; vLLM {info['vllm']}, SGLang {info['sglang']}, Fugue {info['git'][:7]}, llama.cpp {info['llama.cpp'][:7]}"]
    if info["smoke"] or info.get("forced"):
        lines.append("\n**Test run. Do not quote these numbers.**")
    lines.append("\nMedian [min..max] across passes. Slowdown is loaded p95 / idle p95.")
    bad = [f"{k[0]} bg={k[1]} pass {k[2]}" for k, r in cells.items() if not good(r)]
    short = [f"{k[0]} bg={k[1]} pass {k[2]}" for k, r in cells.items() if good(r) and min(r["length_share"], r["bg_length_share"]) < 0.95]
    total = int(info["gpu"].split(",")[2].split()[0])
    full = [f"{k[0]} bg={k[1]} pass {k[2]}" for k, r in cells.items() if good(r) and r["gpu"].get("mem_max", 0) > total - GPU_HEADROOM]
    for load in info["plan"]["loads"]:
        lines += [f"\n## {load} background workers\n",
                  "| Configuration | Passes | TTFT p95 (ms) | Slowdown | TTFT p50 (ms) | Idle p95 (ms) | ITL p95 (ms) | Background (tok/s) |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in info["configs"]:
            rs = [r for (c, x, _), r in cells.items() if c == name and x == load and good(r)]
            if rs:
                col = lambda k, d=0: fmt_range([r[k] for r in rs], d)  # noqa: B023,E731
                lines.append(f"| {name} | {len(rs)}/{info['plan']['passes']} | {col('ttft_p95')} | {col('slowdown_p95', 1)} | {col('ttft_p50')} | "
                             f"{col('idle_ttft_p95')} | {col('itl_p95', 1)} | {col('bg_window_tok_s')} |")
            else:
                lines.append(f"| {name} | 0/{info['plan']['passes']} | | | | | | |")
    pre = [f"bg={x} {fmt_range([r['srv_preemptions'] for (c, y, _), r in cells.items() if c == 'fugue-preempt' and y == x and good(r)], 0)}"
           for x in info["plan"]["loads"] if any(c == "fugue-preempt" and y == x and good(r) for (c, y, _), r in cells.items())]
    if pre:
        lines.append(f"\nFugue preemptions per pass: {', '.join(pre)}.")
    if bad:
        lines.append(f"\nLeft out because requests failed: {', '.join(bad)}.")
    if full:
        lines.append(f"\nGPU memory was almost full, so these may be too slow; free some and measure again: {', '.join(full)}.")
    if short:
        lines.append(f"\nMore than 5% of requests stopped before max_tokens, so the work differs: {', '.join(short)}.")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--env", type=Path, default=Path.home() / "cmp")
    p.add_argument("--fugue", type=Path, default=Path.home() / "build/fugue/cuda/fugue")
    p.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS), metavar="NAME", help=", ".join(CONFIGS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--snapshot", action="store_true", help="allow uncommitted code; the changed files are copied into the results")
    p.add_argument("--resume", type=Path, metavar="RESULTS_DIR")
    p.add_argument("--force", action="store_true", help="start although the preflight checks failed; the report is marked as a test")
    p = sub.add_parser("report")
    p.add_argument("dir", type=Path)
    args = ap.parse_args()
    if args.cmd == "report":
        print(report(args.dir.resolve()))
        return 0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))  # so that "with Server" stops the engine
    try:
        return run(args)
    except KeyboardInterrupt:
        sys.exit("interrupted; the engine was stopped, continue with --resume")


if __name__ == "__main__":
    sys.exit(main())
