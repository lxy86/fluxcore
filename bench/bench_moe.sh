#!/bin/bash
# MoE benchmark: fluxcore cache sizes vs llama.cpp, same model/prompt.
# Usage: bench_moe.sh [model.gguf] [tokens]
set -u
cd "$(dirname "$0")/.."
MODEL=${1:-models/olmoe-1b-7b-instruct-q4_k_m.gguf}
TOKENS=${2:-64}
PROMPT="Explain in two sentences why the sky is blue."
for cfg in "--no-repack" "" "--repack-experts-mb 2048"; do
  for i in 1 2 3; do
    echo "== fluxcore cfg='$cfg' run $i"
    ./build/fluxcore run "$MODEL" -p "$PROMPT" --max-tokens "$TOKENS" \
      --temp 0 --expert-cache-mb 512 --threads 2 $cfg 2>&1 >/dev/null | grep fluxcore
  done
done
# llama-cli via $LLAMA_CLI, PATH, or the historical /tmp build dir;
# skip cleanly (instead of erroring per run) when it is not installed.
LLAMA_CLI=${LLAMA_CLI:-$(command -v llama-cli || true)}
if [ -z "$LLAMA_CLI" ] && [ -x /tmp/llama.cpp/build/bin/llama-cli ]; then
  LLAMA_CLI=/tmp/llama.cpp/build/bin/llama-cli
fi
if [ -z "$LLAMA_CLI" ]; then
  echo "== llama.cpp: skipped (llama-cli not found; set LLAMA_CLI=/path/to/llama-cli)"
else
  for i in 1 2 3; do
    echo "== llama.cpp run $i"
    "$LLAMA_CLI" -m "$MODEL" -p "$PROMPT" -n "$TOKENS" \
      --temp 0 -t 2 --no-warmup -no-cnv 2>&1 >/dev/null | grep -E "eval time|prompt eval"
  done
fi
