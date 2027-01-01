#!/bin/sh
# CLI smoke test: version wiring, doctor, help, bench argument errors.
# Usage: test_cli.sh <fluxcore-binary> <expected-version>
# No model file needed (bench/doctor error and report paths only).
set -eu
BIN=$1
VER=$2

out=$("$BIN" --version)
[ "$out" = "fluxcore $VER" ] || { echo "FAIL --version: '$out' != 'fluxcore $VER'"; exit 1; }

out=$("$BIN" doctor)
echo "$out" | grep -q "version:.*$VER" || { echo "FAIL doctor version"; echo "$out"; exit 1; }
echo "$out" | grep -q "kernel dispatch:" || { echo "FAIL doctor kernel"; echo "$out"; exit 1; }
echo "$out" | grep -q "model dir:" || { echo "FAIL doctor model dir"; echo "$out"; exit 1; }

out=$("$BIN" --help)
echo "$out" | grep -q "fluxcore bench" || { echo "FAIL help lists bench"; exit 1; }
echo "$out" | grep -q "fluxcore doctor" || { echo "FAIL help lists doctor"; exit 1; }

# bench without a model is a usage error, not a crash.
if "$BIN" bench >/dev/null 2>&1; then echo "FAIL bench without model succeeded"; exit 1; fi
# bench with a missing model file fails cleanly with an error.
if "$BIN" bench /nonexistent/model.gguf >/dev/null 2>&1; then
  echo "FAIL bench with missing model succeeded"; exit 1
fi

echo "cli_smoke OK (version $VER)"
