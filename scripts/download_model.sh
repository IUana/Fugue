#!/usr/bin/env bash
# Downloads a GGUF model from Hugging Face into models/.
# Usage: scripts/download_model.sh [REPO] [FILE]
set -euo pipefail

REPO="${1:-Qwen/Qwen2.5-0.5B-Instruct-GGUF}"
FILE="${2:-qwen2.5-0.5b-instruct-q4_k_m.gguf}"
DIR="$(cd "$(dirname "$0")/.." && pwd)/models"

mkdir -p "$DIR"
curl -fL --retry 3 -C - -o "$DIR/$FILE" "https://huggingface.co/$REPO/resolve/main/$FILE"
echo "saved to $DIR/$FILE"
