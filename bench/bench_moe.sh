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
for i in 1 2 3; do
  echo "== llama.cpp run $i"
  /tmp/llama.cpp/build/bin/llama-cli -m "$MODEL" -p "$PROMPT" -n "$TOKENS" \
    --temp 0 -t 2 --no-warmup -no-cnv 2>&1 >/dev/null | grep -E "eval time|prompt eval"
done
