#!/usr/bin/env python3
"""Load generator for streaming chat APIs: Fugue, vLLM, SGLang and Superfluid. Standard library only.

Modes
  closed  --concurrency workers send requests back to back until --requests are done.
  mixed   --bg-concurrency workers keep sending background requests while foreground
          requests arrive open-loop, one every --fg-interval seconds, for --fg-requests.
          Background throughput counts only tokens streamed inside that window, so
          configurations are compared over the same time span and the same arrivals.
  saturate  --concurrency foreground workers send back to back and keep every slot busy. After
          --bg-warmup seconds --bg-concurrency background workers join, and what each side
          receives is counted for --window seconds. Shows whether background work starves.

Every mode can repeat --rounds times against the same server; the summary gives the
median and the min..max range across rounds. TTFT is measured to the first non-empty
content delta, ITL is the gap between consecutive content deltas of one request.
Fugue's server counters (/metrics) are read before and after each round.

Comparing servers
  --server picks how the priority of a request is written; see PRIORITY below.
  --no-priority leaves it out, for a server that runs without priority scheduling.
  --idle-requests N measures foreground TTFT on the idle server first. The slowdown is
  loaded p95 / idle p95, which takes out most of the difference in kernels and quantization.
  Tokens are counted from the server's running usage when it sends one, because vLLM and
  SGLang can put several tokens in one delta. ITL is then per delta, not per token.
"""

import argparse
import http.client
import json
import random
import statistics
import sys
import threading
import time
from urllib.parse import urlparse

# How each server spells priority. vLLM: lower first. SGLang: higher first, and it preempts only
# when the difference is larger than --priority-scheduling-preemption-threshold (default 10).
PRIORITY = {
    "fugue": {"interactive": "interactive", "background": "background"},
    "vllm": {"interactive": 0, "background": 1},
    "sglang": {"interactive": 100, "background": 0},
    "superfluid": {"interactive": "interactive", "background": "background"},
}
QOS_HEADER = "x-superfluid-qos"  # Superfluid reads the class from a header, the others from the body
WARMUP_REQUESTS = 3  # sent before the idle measurement and not counted

DEFAULT_PROMPT = "Explain in about 100 words why a KV cache speeds up autoregressive decoding."
DEFAULT_BG_PROMPT = ("Summarize the following notes into a detailed report with sections and bullet points. "
                     + "Notes: the team reviewed latency, memory use, batching, caching and failure handling. " * 20)


def percentile(values, p):
    if not values:
        return float("nan")
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p / 100 * (len(s) - 1))))
    return s[k]


def stream_request(url, payload, timeout, headers=None):
    """Sends one streaming chat request. Returns a dict; token_times are the perf_counter() values
    of the content deltas and token_counts the number of tokens in each."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    times, counts, text = [], [], []
    seen = 0  # completion tokens reported so far
    usage = {}
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(payload),
                     headers={"Content-Type": "application/json", **(headers or {})})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "error": resp.read().decode(errors="replace")[:200],
                    "t0": t0, "token_times": times, "token_counts": counts}
        final = None
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[len(b"data: "):]
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                return {"ok": False, "status": 200, "error": obj["error"].get("message", ""), "t0": t0, "token_times": times, "token_counts": counts}
            if obj.get("usage"):
                usage = obj["usage"]
            if not obj["choices"]:
                continue  # the usage chunk after the last delta
            choice = obj["choices"][0]
            # Superfluid sends Qwen3's empty thinking block as reasoning_content, the others as plain content
            content = choice["delta"].get("content") or choice["delta"].get("reasoning_content")
            if content:
                times.append(time.perf_counter())
                text.append(content)
                total = usage["completion_tokens"] if obj.get("usage") else seen + 1
                counts.append(max(0, total - seen))
                seen = max(seen, total)
            if choice.get("finish_reason"):
                final = obj
        t_end = time.perf_counter()
    except Exception as e:  # noqa: BLE001 - a bench run should report, not crash
        return {"ok": False, "status": None, "error": repr(e), "t0": t0, "token_times": times, "token_counts": counts}
    finally:
        conn.close()

    if final is None:
        return {"ok": False, "status": 200, "error": "stream ended without finish_reason", "t0": t0, "token_times": times, "token_counts": counts}
    return {
        "ok": True,
        "t0": t0,
        "ttft_s": (times[0] if times else t_end) - t0,
        "total_s": t_end - t0,
        "token_times": times,
        "token_counts": counts,
        "text": "".join(text),
        "finish_reason": final["choices"][0]["finish_reason"],
        "usage": usage,
        "server": final.get("timings", {}),
    }


def itl_gaps(results):
    gaps = []
    for r in results:
        t = r.get("token_times", [])
        gaps.extend(b - a for a, b in zip(t, t[1:]))
    return gaps


def cached_tokens(usage):
    # vLLM and SGLang send null here unless cache reporting is turned on
    return (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0


def model_id(url):
    """The first model the server lists."""
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
    try:
        conn.request("GET", "/v1/models")
        return json.loads(conn.getresponse().read())["data"][0]["id"]
    finally:
        conn.close()


def read_metrics(url):
    """Returns {series: value} from /metrics, or {} if the server has no such endpoint."""
    u = urlparse(url)
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=5)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        body = resp.read().decode()
        conn.close()
        if resp.status != 200:
            return {}
    except OSError:
        return {}
    out = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, value = line.rpartition(" ")
        try:
            out[name] = float(value)
        except ValueError:
            pass
    return out


def counter_delta(before, after, name):
    return after.get(name, 0.0) - before.get(name, 0.0)


class GaugeSampler:
    """Polls /metrics a few times per second and averages a few gauges."""

    NAMES = ["fugue_kv_booked_cells", "fugue_kv_used_cells", "fugue_prefix_cache_cells",
             'fugue_slots_busy{priority="interactive"}', 'fugue_slots_busy{priority="background"}']

    def __init__(self, url, period=0.2):
        self.url, self.period = url, period
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            m = read_metrics(self.url)
            if m:
                self.samples.append(m)
            self.stop.wait(self.period)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def mean(self, name):
        vals = [s.get(name, 0.0) for s in self.samples]
        return statistics.mean(vals) if vals else float("nan")


def make_payload(args, prompt, priority, max_tokens, nonce=None):
    content = prompt if nonce is None else f"[request {nonce}] {prompt}"
    if args.no_think:
        content += " /no_think"
    payload = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": args.temperature,
        "stream": True,
    }
    if not args.no_priority and args.server != "superfluid":
        payload["priority"] = PRIORITY[args.server][priority]
    if args.server != "fugue":  # Fugue sends one token per delta and always reports usage at the end
        payload["model"] = args.model
        payload["stream_options"] = {"include_usage": True, "continuous_usage_stats": True}
    return payload


def send(args, prompt, priority, max_tokens, nonce=None):
    headers = {QOS_HEADER: PRIORITY["superfluid"][priority]} if args.server == "superfluid" and not args.no_priority else None
    return stream_request(args.url, make_payload(args, prompt, priority, max_tokens, nonce), args.timeout, headers)


class Prompts:
    """Cycles through --prompt-list lines, or repeats one prompt. --unique prepends a counter
    so no two requests share more than the chat template header (defeats the prefix cache)."""

    def __init__(self, args, default):
        if args.prompt_list:
            with open(args.prompt_list, encoding="utf-8") as f:
                self.items = [line.strip() for line in f if line.strip()]
        elif args.prompt_file:
            with open(args.prompt_file, encoding="utf-8") as f:
                self.items = [f.read()]
        else:
            self.items = [default]
        self.unique = args.unique
        self.i = 0
        self.lock = threading.Lock()

    def next(self):
        with self.lock:
            i = self.i
            self.i += 1
        return self.items[i % len(self.items)], (f"{random.randrange(10**8):08d}-{i}" if self.unique else None)


# Load threads are daemons: Ctrl-C has to stop the load too, not leave workers sending forever.
def run_closed(args, prompts):
    results, lock = [], threading.Lock()
    remaining = [args.requests]

    def worker():
        while True:
            with lock:
                if remaining[0] == 0:
                    return
                remaining[0] -= 1
            prompt, nonce = prompts.next()
            r = send(args, prompt, args.priority, args.max_tokens, nonce)
            with lock:
                results.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, [], time.perf_counter() - t0


def run_idle(args, prompts):
    """Foreground requests one at a time on an otherwise idle server."""
    results = []
    for i in range(WARMUP_REQUESTS + args.idle_requests):
        prompt, nonce = prompts.next()
        r = send(args, prompt, args.priority, args.max_tokens, nonce)
        if i >= WARMUP_REQUESTS:
            results.append(r)
    return results


def run_mixed(args, prompts, bg_prompts):
    results, bg_results, lock = [], [], threading.Lock()
    stop_bg = threading.Event()

    def bg_worker():
        while not stop_bg.is_set():
            prompt, nonce = bg_prompts.next()
            r = send(args, prompt, "background", args.bg_max_tokens, nonce)
            with lock:
                bg_results.append(r)

    def fg_one():
        prompt, nonce = prompts.next()
        r = send(args, prompt, args.priority, args.max_tokens, nonce)
        with lock:
            results.append(r)

    bg_threads = [threading.Thread(target=bg_worker, daemon=True) for _ in range(args.bg_concurrency)]
    for t in bg_threads:
        t.start()
    time.sleep(args.bg_warmup)

    t0 = time.perf_counter()
    fg_threads = []
    for i in range(args.fg_requests):
        delay = t0 + i * args.fg_interval - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        t = threading.Thread(target=fg_one, daemon=True)
        t.start()
        fg_threads.append(t)
    window_end = t0 + args.fg_requests * args.fg_interval
    delay = window_end - time.perf_counter()
    if delay > 0:
        time.sleep(delay)
    for t in fg_threads:
        t.join()
    stop_bg.set()
    for t in bg_threads:
        t.join()

    window = window_end - t0
    return results, bg_results, window, tokens_between(bg_results, t0, window_end)


def tokens_between(results, t0, t1):
    return sum(n for r in results for ts, n in zip(r["token_times"], r["token_counts"]) if t0 <= ts < t1)


def run_saturate(args, prompts, bg_prompts):
    results, bg_results, lock, stop = [], [], threading.Lock(), threading.Event()

    def worker(source, priority, max_tokens, out):
        while not stop.is_set():
            prompt, nonce = source.next()
            r = send(args, prompt, priority, max_tokens, nonce)
            with lock:
                out.append(r)

    fg = [threading.Thread(target=worker, args=(prompts, args.priority, args.max_tokens, results), daemon=True) for _ in range(args.concurrency)]
    bg = [threading.Thread(target=worker, args=(bg_prompts, "background", args.bg_max_tokens, bg_results), daemon=True) for _ in range(args.bg_concurrency)]
    for t in fg:
        t.start()
    time.sleep(args.bg_warmup)
    t0 = time.perf_counter()
    for t in bg:
        t.start()
    time.sleep(args.window)
    t1 = time.perf_counter()
    stop.set()  # requests in flight still finish, so a starved background request completes after t1
    for t in fg + bg:
        t.join()
    first = [r["token_times"][0] for r in bg_results if r["token_times"]]
    extra = {
        "fg_window_tok_s": tokens_between(results, t0, t1) / (t1 - t0),
        "bg_window_tokens": tokens_between(bg_results, t0, t1),
        "bg_done_in_window": sum(r["ok"] and r["t0"] + r["total_s"] < t1 for r in bg_results),
        "bg_first_token_s": min(first) - t0 if first else float("nan"),
    }
    # TTFT is only about requests sent inside the window, the load is not steady before and after it
    return [r for r in results if t0 <= r["t0"] < t1], bg_results, t1 - t0, extra


def length_share(results):
    """Share of requests that ran to max_tokens. Below 1, servers may have done different amounts of work."""
    return sum(r["finish_reason"] == "length" for r in results) / len(results) if results else float("nan")


def summarize_round(args, results, bg_results, wall, bg_window_tokens, m0, m1, sampler, idle=()):
    ok = [r for r in results if r["ok"]]
    s = {
        "requests": len(results),
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "errors": sorted({str(r.get("status")) + " " + r.get("error", "")[:80] for r in results if not r["ok"]})[:3],
        "wall_s": wall,
    }
    if ok:
        ttft = [r["ttft_s"] * 1000 for r in ok]
        gaps = [g * 1000 for g in itl_gaps(ok)]
        completion = sum(r["usage"].get("completion_tokens", 0) for r in ok)
        s.update({
            "ttft_p50": percentile(ttft, 50), "ttft_p95": percentile(ttft, 95), "ttft_p99": percentile(ttft, 99),
            "ttft_max": max(ttft),
            "itl_p50": percentile(gaps, 50), "itl_p95": percentile(gaps, 95), "itl_p99": percentile(gaps, 99),
            "itl_max": max(gaps) if gaps else float("nan"),
            "tok_s": completion / wall if wall > 0 else 0,
            "prompt_tokens": sum(r["usage"].get("prompt_tokens", 0) for r in ok),
            "cached_tokens": sum(cached_tokens(r["usage"]) for r in ok),
            "length_share": length_share(ok),
            "tokens_per_delta": sum(sum(r["token_counts"]) for r in ok) / max(1, sum(len(r["token_counts"]) for r in ok)),
        })
        if all(r["server"] for r in ok):  # only Fugue reports timings
            s.update({
                "queue_p50": percentile([r["server"].get("queue_ms", 0) for r in ok], 50),
                "queue_p95": percentile([r["server"].get("queue_ms", 0) for r in ok], 95),
                "decode_tps": statistics.mean([r["server"].get("decode_tokens_per_s", 0) for r in ok]),
            })
    idle_ok = [r["ttft_s"] * 1000 for r in idle if r["ok"]]
    if idle:
        s["idle_failed"] = len(idle) - len(idle_ok)
    if idle_ok:
        s.update({"idle_ttft_p50": percentile(idle_ok, 50), "idle_ttft_p95": percentile(idle_ok, 95)})
        if ok:
            s["slowdown_p95"] = s["ttft_p95"] / s["idle_ttft_p95"]
    if args.mode != "closed":
        bg_ok = [r for r in bg_results if r["ok"]]
        s.update({
            "bg_requests": len(bg_results), "bg_ok": len(bg_ok),
            "bg_window_tok_s": bg_window_tokens / wall if wall > 0 else 0,
            "bg_itl_p95": percentile([g * 1000 for g in itl_gaps(bg_ok)], 95),
            "bg_length_share": length_share(bg_ok),
            "bg_errors": sorted({str(r.get("status")) + " " + r.get("error", "")[:80] for r in bg_results if not r["ok"]})[:3],
        })
    if m0 and m1:
        prompt = counter_delta(m0, m1, "fugue_prompt_tokens_total")
        s.update({
            "srv_preemptions": counter_delta(m0, m1, "fugue_preemptions_total"),
            "srv_recomputed": counter_delta(m0, m1, "fugue_recomputed_tokens_total"),
            "srv_evictions": counter_delta(m0, m1, "fugue_prefix_cache_evictions_total"),
            "srv_prefix_hit": counter_delta(m0, m1, "fugue_prompt_cached_tokens_total") / prompt if prompt else 0.0,
        })
    if sampler is not None and sampler.samples:
        s.update({
            "kv_booked_mean": sampler.mean("fugue_kv_booked_cells"),
            "kv_used_mean": sampler.mean("fugue_kv_used_cells"),
            "busy_mean": sampler.mean('fugue_slots_busy{priority="interactive"}') + sampler.mean('fugue_slots_busy{priority="background"}'),
        })
    return s


def fmt_range(vals, digits=1):
    vals = [v for v in vals if v == v]  # drop NaN
    if not vals:
        return "n/a"
    med = statistics.median(vals)
    if len(vals) == 1:
        return f"{med:.{digits}f}"
    return f"{med:.{digits}f} [{min(vals):.{digits}f}..{max(vals):.{digits}f}]"


def print_summary(args, rounds):
    n_ok = sum(r["ok"] for r in rounds)
    n_req = sum(r["requests"] for r in rounds)
    head = f"rounds: {len(rounds)}  requests: {n_req}  ok: {n_ok}  failed: {n_req - n_ok}"
    if args.mode != "closed":
        head += (f"  bg: {args.bg_concurrency} workers, {sum(r['bg_ok'] for r in rounds)}/"
                 f"{sum(r['bg_requests'] for r in rounds)} ok")
    print(head)
    for r in rounds:
        for e in r["errors"]:
            print(f"  failed: {e}")
        for e in r.get("bg_errors", []):
            print(f"  background failed: {e}")
        if r.get("idle_failed"):
            print(f"  idle requests failed: {r['idle_failed']}")

    def line(label, key, unit="", digits=1):
        vals = [r[key] for r in rounds if key in r]
        if vals:
            print(f"  {label:<26} {fmt_range(vals, digits)} {unit}")

    print("median [min..max] across rounds")
    line("ttft p50", "ttft_p50", "ms")
    line("ttft p95", "ttft_p95", "ms")
    line("ttft p99", "ttft_p99", "ms")
    line("idle ttft p50", "idle_ttft_p50", "ms")
    line("idle ttft p95", "idle_ttft_p95", "ms")
    line("slowdown (p95 / idle p95)", "slowdown_p95", "x", 2)
    line("itl p50", "itl_p50", "ms")
    line("itl p95", "itl_p95", "ms")
    line("itl p99", "itl_p99", "ms")
    line("itl max", "itl_max", "ms")
    line("queue p95 (server)", "queue_p95", "ms")
    line("throughput", "tok_s", "completion tok/s")
    line("decode speed per request", "decode_tps", "tok/s (server, mean)")
    line("fg throughput (window)", "fg_window_tok_s", "tok/s")
    line("bg tokens in window", "bg_window_tokens", "", 0)
    line("bg done in window", "bg_done_in_window", "", 0)
    line("bg first token after", "bg_first_token_s", "s")
    if args.mode != "closed":
        line("bg throughput (window)", "bg_window_tok_s", "tok/s")
        line("bg itl p95", "bg_itl_p95", "ms")
        line("bg ran to max_tokens", "bg_length_share", "", 2)
    line("ran to max_tokens", "length_share", "", 2)
    line("tokens per delta", "tokens_per_delta", "", 2)
    line("prefix hit (server)", "srv_prefix_hit", "", 3)
    line("preemptions", "srv_preemptions", "", 0)
    line("recomputed tokens", "srv_recomputed", "", 0)
    line("mean busy slots", "busy_mean", "", 2)
    line("mean kv booked", "kv_booked_mean", "cells", 0)
    line("mean kv used", "kv_used_mean", "cells", 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--server", choices=sorted(PRIORITY), default="fugue")
    ap.add_argument("--model", help="model name to send to vLLM or SGLang (default: the first one the server lists)")
    ap.add_argument("--no-priority", action="store_true", help="do not send a priority; vLLM rejects one unless it runs with --scheduling-policy priority")
    ap.add_argument("--no-think", action="store_true", help="append Qwen3's /no_think switch to every prompt, the same text for every server")
    ap.add_argument("--mode", choices=["closed", "mixed", "saturate"], default="closed")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("-n", "--requests", type=int, default=8, help="closed: requests per round")
    ap.add_argument("-c", "--concurrency", type=int, default=1, help="closed, saturate: workers")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--priority", choices=["interactive", "background"], default="interactive")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--prompt-file", help="read the user prompt from this file")
    ap.add_argument("--prompt-list", help="file with one prompt per line, requests cycle through them")
    ap.add_argument("--unique", action="store_true", help="make every prompt unique, so the prefix cache cannot help")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--fg-requests", type=int, default=20, help="mixed: foreground requests per round")
    ap.add_argument("--fg-interval", type=float, default=1.0, help="mixed: seconds between foreground arrivals")
    ap.add_argument("--bg-concurrency", type=int, default=0, help="mixed: background workers")
    ap.add_argument("--bg-max-tokens", type=int, default=256)
    ap.add_argument("--bg-warmup", type=float, default=2.0, help="mixed: seconds of background load before the window")
    ap.add_argument("--window", type=float, default=60, help="saturate: seconds measured")
    ap.add_argument("--idle-requests", type=int, default=0, help="mixed: first send this many foreground requests one by one to the idle server")
    ap.add_argument("--sample-metrics", action="store_true", help="poll /metrics during the run for mean KV and slot use")
    ap.add_argument("--label", default="", help="free text stored with --out records")
    ap.add_argument("--out", help="append one JSON line per round to this file")
    args = ap.parse_args()
    if args.server != "fugue" and not args.model:
        args.model = model_id(args.url)
    fugue = args.server == "fugue"
    if args.sample_metrics and not fugue:
        ap.error("--sample-metrics reads Fugue's gauges, it does not work with other servers")

    prompts = Prompts(args, DEFAULT_PROMPT)
    bg_args = argparse.Namespace(**{**vars(args), "prompt_list": None, "prompt_file": None})
    bg_prompts = Prompts(bg_args, DEFAULT_BG_PROMPT)

    rounds = []
    for _ in range(args.rounds):
        idle = run_idle(args, prompts) if args.mode == "mixed" and args.idle_requests else []
        m0 = read_metrics(args.url) if fugue else {}
        sampler = GaugeSampler(args.url) if args.sample_metrics else None
        if sampler:
            sampler.__enter__()
        extra = {}
        try:
            if args.mode == "saturate":
                results, bg_results, wall, extra = run_saturate(args, prompts, bg_prompts)
                bg_tokens = extra["bg_window_tokens"]
            elif args.mode == "closed":
                results, bg_results, wall = run_closed(args, prompts)
                bg_tokens = 0
            else:
                results, bg_results, wall, bg_tokens = run_mixed(args, prompts, bg_prompts)
        finally:
            if sampler:
                sampler.__exit__(None, None, None)
        m1 = read_metrics(args.url) if fugue else {}
        s = summarize_round(args, results, bg_results, wall, bg_tokens, m0, m1, sampler, idle)
        s.update(extra)
        rounds.append(s)
        if args.out:
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({"label": args.label, "server": args.server, "mode": args.mode, **s}) + "\n")

    print_summary(args, rounds)
    # a failed background or idle request means the load was not what the numbers claim
    bad = any(not r["ok"] or r.get("idle_failed") or r.get("bg_ok", 0) < r.get("bg_requests", 0) for r in rounds)
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("interrupted")
