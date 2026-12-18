#!/usr/bin/env bash
# Scheduler experiments. Every configuration gets a fresh server and $ROUNDS rounds.
#   m1  throughput and TTFT vs concurrency: serial baseline vs continuous batching
#   m2  interactive latency and background throughput in a fixed window, one feature at a time
#   m3  prefix cache on an agent-shaped workload, and where the timestamp line goes
#   m4  conservative vs optimistic KV booking, short and long answers
#   m5  decode cost of keeping cached prefixes in the shared KV pool
# Usage: bash bench/run_experiments.sh [MODEL.gguf]
# Env:   ROUNDS=3  THREADS=8  ONLY="m1 m2 m3 m4 m5"   (results go to results/)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BIN:-$HOME/build/lantern/release/lantern}"
MODEL="${1:-$ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
THREADS="${THREADS:-8}"
ROUNDS="${ROUNDS:-3}"
ONLY="${ONLY:-m1 m2 m3 m4 m5}"
PORT=8093
URL="http://127.0.0.1:$PORT"
OUT="$ROOT/results"
STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

PID=
start_server() {
  echo "--- $*" >>"$OUT/server-$STAMP.log"
  "$BIN" -m "$MODEL" -t "$THREADS" --port "$PORT" "$@" >>"$OUT/server-$STAMP.log" 2>&1 &
  PID=$!
  for _ in $(seq 1 600); do curl -sf "$URL/healthz" >/dev/null && return 0; sleep 0.1; done
  echo "server failed to start"; tail -20 "$OUT/server-$STAMP.log"; exit 1
}
stop_server() { kill -INT "$PID"; wait "$PID"; }
bench() { python3 "$ROOT/bench/bench.py" --url "$URL" --rounds "$ROUNDS" --out "$OUT/raw-$STAMP.jsonl" "$@"; }
agent() { python3 "$ROOT/bench/agent_workload.py" --url "$URL" --rounds "$ROUNDS" --out "$OUT/raw-$STAMP.jsonl" "$@"; }
want() { [[ " $ONLY " == *" $1 "* ]]; }

[ -x "$BIN" ] || { echo "build first: cmake --preset release && cmake --build --preset release -j"; exit 1; }

{
echo "# $(date)  model=$(basename "$MODEL")  threads=$THREADS  rounds=$ROUNDS  cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"

if want m1; then
  echo
  echo "## m1: concurrency sweep (--max-tokens 64, greedy, unique prompts, no prefix cache)"
  for slots in 1 8; do
    start_server --slots "$slots" --reserved 0 --no-prefix-cache
    python3 "$ROOT/bench/bench.py" --url "$URL" -n 4 -c 1 --max-tokens 16 --unique >/dev/null # warm up
    for c in 1 2 4 8; do
      n=$(( c < 4 ? 8 : 2 * c ))
      echo "### slots=$slots concurrency=$c"
      bench -n "$n" -c "$c" --max-tokens 64 --unique --label "m1 slots=$slots c=$c" | grep -E "^rounds|ttft p50|ttft p95|itl p95|throughput|decode speed"
    done
    stop_server
  done
fi

if want m2; then
  echo
  echo "## m2: fixed window, 6 background workers (--bg-max-tokens 128), 20 foreground requests 1 s apart (--max-tokens 32)"
  run_m2() { # label server-args...
    local label="$1"; shift
    start_server "$@"
    echo "### $label  ($*)"
    bench --mode mixed --fg-requests 20 --fg-interval 1.0 --max-tokens 32 --bg-concurrency 6 --bg-max-tokens 128 --unique \
      --label "m2 $label" | grep -vE "^median"
    stop_server
  }
  # --aging-ms 0 turns the priority queue into plain FIFO. Prompts are unique, so the prefix
  # cache only matters for the last configuration, where it keeps a preempted request's KV.
  run_m2 "serial FIFO"                 --slots 1 --aging-ms 0 --no-prefix-cache
  run_m2 "batching, FIFO"              --slots 4 --reserved 0 --prefill-chunk 512 --aging-ms 0 --no-prefix-cache
  run_m2 "+ priority"                  --slots 4 --reserved 0 --prefill-chunk 512 --no-prefix-cache
  run_m2 "+ reserved slot"             --slots 4 --reserved 1 --prefill-chunk 512 --no-prefix-cache
  run_m2 "+ chunked prefill 64"        --slots 4 --reserved 1 --prefill-chunk 64 --no-prefix-cache
  run_m2 "preempt, no reserved slot"   --slots 4 --reserved 0 --prefill-chunk 64 --preempt --no-prefix-cache
  run_m2 "preempt + KV parking"        --slots 4 --reserved 0 --prefill-chunk 64 --preempt
fi

if want m3; then
  echo
  echo "## m3: agent workload (2 users x 6 turns, 3 background JSON workers), -c 8192 --slots 4 --prefill-chunk 64"
  run_m3() { # label stamp server-args...
    local label="$1" stamp="$2"; shift 2
    start_server -c 8192 --slots 4 --prefill-chunk 64 "$@"
    echo "### $label  (stamp=$stamp $*)"
    agent --users 2 --turns 6 --think 1.0 --bg-workers 3 --stamp "$stamp" --label "m3 $label" | grep -vE "^median"
    stop_server
  }
  run_m3 "no prefix cache"                       first --no-prefix-cache
  run_m3 "prefix cache, stamp first (as Orbit)"  first
  run_m3 "prefix cache, stamp last"              last
fi

if want m4; then
  echo
  echo "## m4: KV booking, -c 2048 --slots 8, closed loop c=8, unique prompts, no prefix cache"
  run_m4() { # label bench-args -- server-args...
    local label="$1"; shift
    local bargs=()
    while [ "$1" != "--" ]; do bargs+=("$1"); shift; done; shift
    start_server -c 2048 --slots 8 --reserved 0 --no-prefix-cache "$@"
    echo "### $label  ($*)"
    bench -n 32 -c 8 --unique --sample-metrics --label "m4 $label" "${bargs[@]}" | grep -vE "^median"
    stop_server
  }
  SHORT=(--max-tokens 512 --prompt-list "$ROOT/bench/prompts/short_questions.txt")
  LONG=(--max-tokens 256 --prompt "Write the numbers from 1 to 200 in digits, one number per line, with no other text.")
  run_m4 "short answers, conservative" "${SHORT[@]}" -- --kv-alloc conservative
  run_m4 "short answers, optimistic"   "${SHORT[@]}" -- --kv-alloc optimistic --kv-chunk 32
  run_m4 "long answers, conservative"  "${LONG[@]}"  -- -c 1024 --kv-alloc conservative
  run_m4 "long answers, optimistic"    "${LONG[@]}"  -- -c 1024 --kv-alloc optimistic --kv-chunk 32
fi

if want m5; then
  echo
  echo "## m5: decode speed of one request while 8 cached prefixes of ~900 tokens sit in the pool (-c 8192 --slots 1 --cache-seqs 8)"
  LONG_PROMPT="$OUT/long-prompt-$STAMP.txt"
  python3 -c "print('Read these notes carefully. ' + 'The team reviewed latency, memory use, batching, caching and failure handling in detail. ' * 60)" >"$LONG_PROMPT"
  for mode in "--no-prefix-cache" ""; do
    start_server -c 8192 --slots 1 --reserved 0 --cache-seqs 8 $mode
    python3 "$ROOT/bench/bench.py" --url "$URL" -n 8 -c 1 --max-tokens 1 --unique --prompt-file "$LONG_PROMPT" >/dev/null # fill
    echo "### ${mode:-prefix cache on}  ($(curl -s "$URL/healthz"))"
    bench -n 4 -c 1 --max-tokens 128 --unique --label "m5 ${mode:-cache}" | grep -E "^rounds|decode speed|itl p50"
    stop_server
  done
fi
} 2>&1 | tee "$OUT/summary-$STAMP.txt"
