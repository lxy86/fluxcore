#!/bin/sh
# One-command fluxcore vs llama.cpp comparison on the same GGUF.
#
#   bench/compare.sh [model.gguf|registry-name] [decode-tokens] [repeats]
#   THREADS=8 bench/compare.sh models/qwen2.5-0.5b-instruct-q8_0.gguf 64 3
#
# fluxcore side: `fluxcore bench` (built into the shipped binary;
# 1 warmup + repeats, greedy, median). llama.cpp side: llama-bench
# with the same model file, thread count, decode length and a prefill
# of the same token count fluxcore measured. Note llama-bench prefill
# uses synthetic tokens, not the same prompt text, so decode is the
# strictly comparable number; prefill is same-size, not same-content.
#
# llama-bench is located via $LLAMA_BENCH, then PATH, then the
# historical /tmp/llama.cpp build dir. If none is found the fluxcore
# numbers still print and the script says how to enable the other side.
set -eu
cd "$(dirname "$0")/.."

MODEL=${1:-qwen2.5-0.5b}
TOKENS=${2:-64}
REPEATS=${3:-3}
THREADS=${THREADS:-2}

BIN=${FLUXCORE_BIN:-./build/fluxcore}
if [ ! -x "$BIN" ]; then
  if command -v fluxcore >/dev/null 2>&1; then
    BIN=fluxcore
  else
    echo "error: no fluxcore binary (looked for ./build/fluxcore and PATH)." >&2
    echo "build it: cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j" >&2
    exit 1
  fi
fi

echo "== fluxcore ($BIN bench $MODEL, threads $THREADS) =="
JSON=$("$BIN" bench "$MODEL" --max-tokens "$TOKENS" --repeats "$REPEATS" \
        --threads "$THREADS" --json)
echo "$JSON"
PROMPT_TOKENS=$(echo "$JSON" | sed -n 's/.*"prompt_tokens":\([0-9]*\).*/\1/p')

LLAMA_BENCH=${LLAMA_BENCH:-}
if [ -z "$LLAMA_BENCH" ]; then
  LLAMA_BENCH=$(command -v llama-bench || true)
fi
if [ -z "$LLAMA_BENCH" ] && [ -x /tmp/llama.cpp/build/bin/llama-bench ]; then
  LLAMA_BENCH=/tmp/llama.cpp/build/bin/llama-bench
fi

if [ -z "$LLAMA_BENCH" ]; then
  echo "== llama.cpp: skipped (llama-bench not found) =="
  echo "to compare: build llama.cpp, then rerun with LLAMA_BENCH=/path/to/llama-bench"
  exit 0
fi
if [ ! -f "$MODEL" ]; then
  echo "== llama.cpp: skipped (llama-bench needs a .gguf path, got '$MODEL') =="
  echo "rerun with the model file path, e.g. bench/compare.sh models/<file>.gguf"
  exit 0
fi

echo "== llama.cpp ($LLAMA_BENCH, threads $THREADS) =="
"$LLAMA_BENCH" -m "$MODEL" -p "${PROMPT_TOKENS:-32}" -n "$TOKENS" \
  -r "$REPEATS" -t "$THREADS"
echo "note: same model/threads/decode length; llama-bench prefill is"
echo "synthetic tokens of the same count, not the same prompt text."
