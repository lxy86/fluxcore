# Changelog

## v0.3.0 — 2027-01-01

Usability / reproducibility release. No kernel or numerics changes;
model outputs are unchanged from v0.2.0.

### Added

- **`fluxcore bench <model>`** — one-command prefill/decode benchmark
  built into the shipped binary. Previously the only benchmark
  (`fluxcore-bench`, GEMV microbench + synthetic MoE streaming) was
  built from source only and was not in the prebuilt release
  tarballs, so `install.sh` users had no way to measure their
  machine. Fixed default prompt (chat template unless `--raw`),
  greedy decoding, 1 warmup run excluded, `--repeats N` measured
  runs (default 3), median with min–max spread, load time reported
  separately and excluded, `--json` for machine-readable output,
  `--max-tokens` / `--threads` / `-p` to vary the workload. MoE load
  options (`--expert-cache-mb`, `--no-repack-store`, …) pass through
  as with `run`.
- **`fluxcore doctor`** — version, OS/arch, kernel dispatch
  (scalar/AVX2/AVX-512 VNNI/NEON), OpenMP status, online cores, total
  RAM, model dir and which registry models are downloaded. For
  install checks and bug reports; no model needed.
- **`bench/compare.sh`** — one command runs `fluxcore bench` and,
  when `llama-bench` is found (`$LLAMA_BENCH`, PATH, or
  `/tmp/llama.cpp/build/bin`), the llama.cpp side on the same GGUF,
  thread count and decode length (prefill token count matched;
  llama-bench prefill tokens are synthetic, so decode is the strictly
  comparable number). Without llama.cpp it prints the fluxcore side
  and how to enable the comparison instead of failing.
- **`cli_smoke` ctest** — `--version` must equal the CMake project
  version; doctor/help output; bench argument errors. No model file
  needed, so it runs in CI on Linux and macOS.

### Fixed

- **`fluxcore --version` reported `0.1.0` in the v0.2.0 release**
  (hard-coded string never bumped). The version is now
  single-sourced from `project(fluxcore VERSION …)` in CMakeLists.txt
  and injected at compile time; ad-hoc non-CMake builds report
  `dev` rather than a wrong release number. `--help`/`-h`/`help` now
  print usage with exit 0.
- `bench/bench_moe.sh` hard-coded `/tmp/llama.cpp/build/bin/llama-cli`
  and errored on every run when llama.cpp was absent; it now locates
  `llama-cli` via `$LLAMA_CLI`/PATH/the old path and skips cleanly.

### Verification (this release, measured 2027-01-01)

Machine: AMD EPYC 9D25, 4 vCPUs (shared), 7.8 GiB RAM, Linux x86_64,
AVX-512 VNNI — the same benchmark VM as the README tables, currently
under noticeable host load, so treat these as a smoke check, not new
performance claims (README historical medians stand).

- Clean configure + build from scratch: OK.
- `ctest`: **8/8 passed** (7 existing suites + new `cli_smoke`).
- `fluxcore --version` → `fluxcore 0.3.0`; `fluxcore doctor` →
  kernel `avx512-vnni`, 4 cores, 7.81 GiB.
- `fluxcore bench models/qwen2.5-0.5b-instruct-q8_0.gguf --threads 2`
  (31 prompt tok, 64 decode tok, 1 warmup + 3 repeats): median
  prefill 178.2 tok/s (166.9–209.6), decode 22.5 tok/s
  (17.6–23.4) in one invocation; a `--json` rerun gave 232.5 /
  19.0 tok/s and `bench/compare.sh` 176.6 / 17.4 tok/s — the spread
  is the shared-vCPU noise the README already warns about, and is
  exactly why bench reports medians with min–max.
- `bench/compare.sh` with no llama.cpp installed: fluxcore side
  printed, llama.cpp side skipped with instructions, exit 0. The
  llama.cpp side was **not** re-measured for this release.
- Quickstart sanity: `fluxcore run qwen2.5-0.5b -p
  "用一句话说明什么是光合作用。" --temp 0` produced a correct
  one-sentence answer.

### Limitations (unchanged)

- No GPU backend (Metal/CUDA still roadmap); CPU-first only.
- macOS arm64: CI builds + tests on Apple Silicon, but still no
  author-measured Mac tok/s numbers.
- Muse Glimmer 1.5 text-only (no vision projector / DFlash-2
  drafter); outputs not claimed token-identical to llama.cpp.
