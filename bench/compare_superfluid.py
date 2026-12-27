#!/usr/bin/env python3
"""Fugue vs Superfluid on the same llama.cpp and the same model file. The protocol is in bench/COMPARE_SUPERFLUID.md.

  python3 bench/compare_superfluid.py A run --models DIR     background fills every slot, about 40 minutes
  python3 bench/compare_superfluid.py B run --models DIR     foreground fills every slot, about 30 minutes
  python3 bench/compare_superfluid.py B report results/compare-...

The other arguments and the checks are those of compare.py. Superfluid is expected in --env/superfluid, and
SUPERFLUID_LLAMA names a shared build of the pinned llama.cpp (default ~/build/fugue/llama-shared/bin).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import compare
from bench import fmt_range

SCENARIO = sys.argv.pop(1) if sys.argv[1:2] in (["A"], ["B"]) else sys.exit(__doc__)
LLAMA = Path(os.environ.get("SUPERFLUID_LLAMA", Path.home() / "build/fugue/llama-shared/bin"))
CAP = compare.CAP
BG_WORKERS = 4

compare.__doc__ = __doc__
compare.CONFIGS.clear()  # changed in place, because main() and report() read this dict
compare.CONFIGS["fugue"] = ("fugue", ["--slots", str(CAP), "--preempt"], [])
# Superfluid syncs its session log to disk before it sends a token. On the WSL disk one sync takes 4 ms, so the
# main configuration keeps the log in memory; superfluid-disk shows the default for reference.
SESSIONS = "/dev/shm/superfluid-sessions"
compare.CONFIGS["superfluid"] = ("superfluid", ["--sessions", SESSIONS], [])
if SCENARIO == "A":
    compare.CONFIGS["superfluid-disk"] = ("superfluid", [], [])
    compare.FULL["loads"] = [16, 32]
else:
    compare.CONFIGS["fugue-noshare"] = ("fugue", ["--slots", str(CAP), "--preempt", "--bg-share", "0"], [])
    compare.WORKLOAD = ["--mode", "saturate", "--max-tokens", "64", "--bg-max-tokens", "256", "--unique", "--no-think",
                        "--bg-warmup", "3", "--bg-concurrency", str(BG_WORKERS)]
    compare.FULL.update(loads=[24, 48], window=60, warmup_window=5)  # loads are foreground clients here
    compare.SMOKE.update(loads=[48], window=15, warmup_window=3)
    compare.load_flags = lambda load, plan, warmup: [
        *compare.WORKLOAD, "--concurrency", str(load), "--window", str(plan["warmup_window"] if warmup else plan["window"])]

base_command, base_meta, base_report = compare.command, compare.meta, compare.report


def superfluid_dir(args):
    return args.env / "superfluid/superfluid-x86_64-unknown-linux-gnu"


def command(args, engine, extra):
    if engine != "superfluid":
        return base_command(args, engine, extra)
    cuda = str(args.env / "cuda/lib")
    env = dict(os.environ, SUPERFLUID_HOME=str(args.env / "superfluid/home"), SUPERFLUID_NO_UPDATE="1", SUPERFLUID_NO_BASERT="1",
               LD_LIBRARY_PATH=f"{LLAMA}:{cuda}:/usr/lib/wsl/lib")
    cmd = [str(superfluid_dir(args) / "bin/superfluid"), "serve", str(args.models / "Qwen3-8B-GGUF/Qwen3-8B-Q8_0.gguf"), "--offline",
           "--runtime", "llamacpp", "--llamacpp-lib", str(LLAMA), "--max-batch", str(CAP), "--max-context", str(compare.KV_TOKENS // CAP),
           "--host", "127.0.0.1", "--port", str(compare.PORT), "--sessions-cache", "--no-tui"]
    return cmd + extra, env


def meta(args, plan):
    info = base_meta(args, plan)
    info["scenario"] = SCENARIO
    info["superfluid"] = subprocess.run([superfluid_dir(args) / "bin/superfluid", "--version"], capture_output=True, text=True).stdout.strip()
    return info


def report(out):
    info = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    if info["scenario"] == "A":
        return base_report(out).replace(f"vLLM {info['vllm']}, SGLang {info['sglang']}", info["superfluid"])
    lines = [f"# {out.name}", "", f"{info['gpu']}; {info['superfluid']}, Fugue {info['git'][:7]}, llama.cpp {info['llama.cpp'][:7]}", f"\n{BG_WORKERS} background workers, window {info['plan']['window']} s. Median [min..max] across passes."]
    if info["smoke"] or info.get("forced"):
        lines.append("\n**Test run. Do not quote these numbers.**")
    cells = compare.read_cells(out)
    for load in info["plan"]["loads"]:
        lines += [f"\n## {load} foreground clients\n",
                  "| Configuration | Passes | Background tokens | Background done | First background token (s) | Foreground (tok/s) | Foreground TTFT p95 (ms) |",
                  "|---|---|---|---|---|---|---|"]
        for name in info["configs"]:
            rs = [r for (c, x, _), r in cells.items() if c == name and x == load and compare.good(r)]
            col = lambda k, d=0: fmt_range([r[k] for r in rs], d)  # noqa: B023,E731
            lines.append(f"| {name} | {len(rs)}/{info['plan']['passes']} | " + (" | ".join(
                [col("bg_window_tokens"), col("bg_done_in_window"), col("bg_first_token_s", 1), col("fg_window_tok_s"), col("ttft_p95")]) if rs else " | | | |") + " |")
    bad = [f"{k[0]} fg={k[1]} pass {k[2]}" for k, r in cells.items() if not compare.good(r)]
    if bad:
        lines.append(f"\nLeft out because requests failed: {', '.join(bad)}.")
    return "\n".join(lines) + "\n"


compare.command, compare.meta, compare.report = command, meta, report

if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and not list(LLAMA.glob("libllama.so*")):
        sys.exit(f"missing: a shared libllama in {LLAMA}")
    sys.exit(compare.main())
