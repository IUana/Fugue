#!/usr/bin/env bash
# Starts Prometheus (:9090) and Grafana (:3000) for a Fugue server on :8080. Ctrl-C stops both.
# Usage: bash examples/monitoring/run.sh
# Env:   TOOLS=~/monitoring   directory with the unpacked prometheus-* and grafana-* releases
set -eu
export FUGUE_MONITORING_DIR="$(cd "$(dirname "$0")" && pwd)"
TOOLS="${TOOLS:-$HOME/monitoring}"

find_one() { # newest directory matching a pattern that contains the given file
  local d
  for d in $(ls -d "$TOOLS"/$1 2>/dev/null | sort -rV); do
    if [ -x "$d/$2" ]; then echo "$d"; return; fi
  done
  echo "error: no $1 with $2 in $TOOLS" >&2
  return 1
}
PROM="$(find_one 'prometheus-*' prometheus)"
GRAF="$(find_one 'grafana-*' bin/grafana)"
mkdir -p "$TOOLS/data/prometheus" "$TOOLS/data/grafana"

PIDS=()
trap 'kill "${PIDS[@]}" 2>/dev/null; wait' EXIT
trap 'exit 0' INT TERM

"$PROM/prometheus" --config.file="$FUGUE_MONITORING_DIR/prometheus.yml" --storage.tsdb.path="$TOOLS/data/prometheus" \
  --web.listen-address=127.0.0.1:9090 --log.level=warn &
PIDS+=($!)

# Listens on this machine only, so viewing needs no login.
GF_SERVER_HTTP_ADDR=127.0.0.1 GF_SERVER_HTTP_PORT=3000 \
GF_PATHS_DATA="$TOOLS/data/grafana" GF_PATHS_PROVISIONING="$FUGUE_MONITORING_DIR/grafana/provisioning" \
GF_AUTH_ANONYMOUS_ENABLED=true GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer \
GF_ANALYTICS_REPORTING_ENABLED=false GF_ANALYTICS_CHECK_FOR_UPDATES=false GF_LOG_LEVEL=warn \
  "$GRAF/bin/grafana" server --homepath "$GRAF" &
PIDS+=($!)

echo "Grafana: http://127.0.0.1:3000/d/fugue"
wait -n # if one of them exits, stop the other
