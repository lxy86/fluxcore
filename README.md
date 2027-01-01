[English](README.md) | [中文](README.zh-CN.md)

# fluxcore

**CPU-first LLM inference engine.** GGUF loading, Qwen2/Qwen3/Llama/Muse Glimmer dense and
OLMoE / Qwen2-MoE / Qwen3-MoE runners (RMSNorm, RoPE, GQA + KV cache,
SwiGLU, top-k router, shared expert), byte-level BPE tokenizer, chat
templates, and an OpenAI-compatible HTTP API — all on int8
block-quantized GEMV/GEMM kernels (AVX-512 VNNI / AVX2 on x86_64,
NEON DotProd + I8MM on aarch64/Apple Silicon, scalar reference;
runtime feature dispatch; batched GEMM prefill, GEMV decode). MoE experts are not
fully resident: they are computed zero-copy in place on the GGUF mmap,
with an madvise-managed LRU hot set bounding the guaranteed-resident
budget (`--expert-cache-mb`), and an optional Markov predictor over router
history prefetches (`--prefetch k`, default off). Resident MoE projections
(attention, output, shared expert) are R16-repacked at load into a
16-row-interleaved uint8 layout for shuffle-free VNNI GEMV
(`--no-repack` keeps them zero-copy), and top-k experts' gate/up/down
run as fused multi-matrix GEMVs in one parallel region.

```
            ┌─────────────┐   ┌──────────────────┐
  GGUF ───► │ gguf loader │──►│ int8 block quant │──┐
  (mmap)    │ F32/F16/BF16│   │  (Q8_0 native)   │  │
            │ Q8_0/Q4_K/  │   └──────────────────┘  ▼
            │ Q6_K/Q4_0   │              ┌────────────────────┐
            └─────────────┘              │ Qwen2/Qwen3 runner │
  prompt ─► BPE tokenizer ─► ChatML ───► │ RMSNorm·RoPE·GQA   │
                                         │ KV cache·SwiGLU    │
            ┌──────────────┐             └─────────┬──────────┘
            │ OpenAI API   │◄── SSE/JSON ──────────┤
            │ /v1/chat/... │                       ▼
            └──────────────┘        GEMV/GEMM kernels: VNNI / AVX2 / NEON / scalar
  MoE experts (mmap) ─► zero-copy + madvise hot set ─► same kernels
```

## Why

[Magnitude](https://github.com/magnitudedev/magnitude) is a Rust local
inference engine whose strengths are Metal/CUDA kernel autotuning and
streaming MoE experts from SSD. Its weak spot is CPU-only execution:
independent testing reported it roughly **21× slower than llama.cpp**
CPU-only (0.24–0.41 vs 4.92–6.19 tok/s, same model and GGUF; third-party
measurement, not reproduced here — Magnitude is not installed on the
benchmark machine, so this repo makes no direct head-to-head claim).

fluxcore attacks exactly that gap: a CPU is not a fallback path here, it is
the design target.

| | Magnitude | fluxcore |
|---|---|---|
| Primary target | Metal / CUDA | **CPU first** (GPU backends on the roadmap) |
| CPU int8 kernel | generic path | **AVX-512 VNNI `vpdpbusd`** (x86_64) / **NEON `sdot`+`smmla`** (aarch64) GEMV + batched GEMM prefill, AVX2 sign-trick, scalar reference |
| Expert streaming | SSD streaming | **zero-copy mmap compute** + madvise LRU hot set + Markov prefetch; R16 repacked resident weights, fused multi-expert GEMV |
| Model formats | GGUF (supported families) | GGUF v2/v3: F32/F16/BF16/Q8_0/Q4_K/Q6_K/Q4_0/Q5_0 |
| Architectures | popular open-weight families | Qwen2 / Qwen3 / Llama / Muse Glimmer dense, OLMoE / Qwen2-MoE / Qwen3-MoE |
| API | OpenAI + Anthropic compatible | OpenAI-compatible (`/v1/chat/completions`, SSE) |
| Desktop app | yes | no — CLI + server only |
| Language | Rust | C++17, CMake, no dependencies beyond OpenMP |

## Design

**Quantization.** Weights are int8 with one fp32 scale per block of 32
columns (per row), plus a precomputed int16 block sum. Activations are
dynamically quantized per block of 32, stored both signed (scalar/AVX2) and
unsigned-offset (VNNI). Values clamp to [-127, 127].

**Kernels** (`include/fluxcore/gemv.h`), one TU per ISA, CPUID dispatch:
- **AVX-512 VNNI GEMV** (decode): `vpdpbusd` over 64 columns (two blocks)
  per instruction; the unsigned-offset correction `128·sum(w_block)` uses
  the precomputed block sums.
- **AVX-512 VNNI GEMM** (batched prefill): activations are pre-packed so
  one `vpdpbusd` accumulates 16 tokens × 4 columns against a broadcast
  weight quad; rows are processed in tiles of 4 sharing each packed
  activation load, and each weight matrix is streamed once per projection
  instead of once per token. Only the last prompt token pays for the
  vocab logits projection.
- **AVX2**: `pmaddubsw` sign trick — `|w| × sign(w)·x` keeps pairwise sums
  inside int16, so no saturation. The GEMM form reuses each weight row
  across the batch from L1.
- **NEON** (aarch64 / Apple Silicon, `src/gemv_neon.cpp`): `sdot`
  (FEAT_DotProd — every Apple Silicon chip, Armv8.2+ servers) for
  GEMV, native Q4_K/Q6_K/Q8_0, and the R16/compact 16-row layouts
  (consumed as four 4-row `sdot`-lane ops per record; the layouts
  and the `.fluxrepack` sidecar format are arch-neutral
  little-endian, so a sidecar built on x86 reads fine on arm64).
  Unsigned weight codes are xor-biased to signed and corrected with
  `128·sum(x)` — mixed-sign `usdot` is FEAT_I8MM, not DotProd, and
  the baseline must not require it. Batched prefill uses an
  FEAT_I8MM `smmla` 2-rows×2-tokens tile when detected (Apple M1+;
  target-attributed, so one binary serves DotProd-only cores too),
  falling back to an SDOT GEMM otherwise. Grouped expert GEMM
  (below) is SDOT token-tiled (<=4 tokens/tile) on NEON too — same
  job semantics and bit-identical per-token results as x86; an
  `smmla` grouped tile would need a per-tile weight transpose that
  eats the amortization, so I8MM stays in the dense GEMM. Feature
  detection:
  `getauxval(AT_HWCAP/AT_HWCAP2)` on Linux,
  `hw.optional.arm.FEAT_DotProd/FEAT_I8MM` sysctls on macOS.
- **Scalar**: reference implementation, compiled without auto-vectorization
  so the baseline stays honest.

Integer dot products are exact in all kernels. Batched prefill goes
further: its float accumulation mirrors the GEMV kernels' order (and the
attention/quantization arithmetic mirrors the token-by-token path), so
prefill is **bit-identical** to token-by-token — same logits, same greedy
output, verified by `ctest` (`test_prefill`) and on the real model. This
matters more than it sounds: accumulation-order differences alone
(~1 ulp per projection) flip activation-quantization LSBs downstream and
measured 2.4% relative L2 in the final logits after 24 layers.
Quantization error vs fp32 is ~1% relative L2 at realistic widths.

**Zero-copy expert residency** (`ExpertResidency` in
`include/fluxcore/expert_cache.h`). Experts are computed in place on
their GGUF mmap slices — nothing is copied into an arena. Residency is
managed with `madvise`: an LRU hot set bounded by `--expert-cache-mb`
gets `MADV_WILLNEED` readahead (issued for a layer's whole top-k batch
up front, so page faults overlap), and the Markov predictor prefetches
predicted next-layer experts the same way. Default soft mode leaves
evicted pages in the page cache for kernel reclaim (llama.cpp-style);
`--expert-strict` additionally `MADV_DONTNEED`s evicted experts for a
hard page-cache budget — safe for read-only file mappings (pages
re-fault from the file), at the cost of re-reads. "Hit rate" is the
hot-set hit rate; demand-miss bytes are logical, not necessarily disk
reads in soft mode. (The synthetic bench still uses the older
`ExpertCache` arena + `O_DIRECT` file streaming to measure storage.)

**MoE numerics.** Resident projections (attention, embedding, output,
shared expert) and experts run in native GGUF quantization (Q4_K/Q6_K)
with fp32 activations and int8-activation VNNI dots — *not* requantized
to int8 weights. This matters: OLMoE's norm weights are heavy-tailed
(layer-0 attn_norm RMS ≈ 0.016 vs output_norm ≈ 2.2), and an earlier
build that requantized resident weights to int8 produced garbage output
on OLMoE while Qwen dense models were unaffected. With native weights,
fluxcore's top-5 logits for "The capital of France is" match an
independent NumPy reference forward (Paris 15.03) and llama.cpp's greedy
output. OLMoE gating is softmax → top-k **without** renormalization;
Qwen2/3-MoE renormalize — both are handled per architecture. Prefill
groups tokens by expert per layer, so each selected expert is loaded once
per layer for the whole prompt chunk.

**R16 repack + fused GEMV.** The native Q4_K/Q6_K kernels spend most
instructions expanding nibbles / 6-bit fields. Resident projections are
therefore expanded once at load to uint8 codes interleaved 16 rows x
4-column quads (64-byte records), with fp16 scale/correction per
16 columns: one `vpdpbusd` against a broadcast activation quad dots
16 rows, no shuffles. Measured 2 threads: Q4_K 1024x2048
14.5 -> 35.1 Gweight/s, Q6_K 2048x1024 14.2 -> 40.9, Q6_K output
50304x2048 13.9 -> 30.8. Cost is memory: 1.25 bytes/weight resident
(442.8 MiB for OLMoE attention+output, repacked in ~0.5 s) instead of
zero-copy mmap — `--no-repack` restores the old path. Experts stay
zero-copy by default; an optional lazy expert repack cache
(`--repack-experts-mb N`, admission after 3 sightings) exists but
measured *slower* end-to-end (below), so it defaults off.

**Persistent repacked-expert store (compact layout, sidecar v2).**
`fluxcore repack <model.gguf>` converts all expert gate/up/down
matrices once and writes a sidecar `<model>.fluxrepack` (atomic
temp+rename; header carries a source fingerprint — size, mtime,
FNV-1a64 of the first 64 KiB — and any mismatch/truncation/version
change invalidates and rebuilds; v1 R16 sidecars rebuild
automatically). Later runs mmap the sidecar and compute experts
zero-copy in place under the same `--expert-cache-mb` residency
budget; `--no-repack-store` ignores it.

The v2 layout keeps the 16-row interleave but codes stay packed:
Q4_K nibbles pair rows r/r+8 in one byte (0.5 B/weight) with scales
at native granularity (d/dmin fp16 + 6-bit sc/mn per row per 256
columns), total **0.578 B/weight**; Q6_K splits codes into low-4
nibbles + top-2 bits packed 4-per-byte with int8 sub-scales, total
**0.820 B/weight** — both <1 B/weight and within ~2% of the GGUF's
own expert bytes, vs 1.25 B/weight for R16. The kernel expands
nibbles with and/shift/insert (Q6_K hi bits via one `vpshufb` +
variable shift) and dots 16 rows per `vpdpbusd` exactly like R16.
Because these kernels are bandwidth-bound, halving the bytes makes
compact *faster* than R16 in microbenchmarks (2 threads,
`fluxcore-bench-compact`): Q4_K gate 1024x2048 native 16.4 / R16
37.4 / **compact 44.9 Gweight/s**; Q6_K down 2048x1024 14.0 / 42.5 /
**38.3**; Q4_K attn 2048x2048 14.8 / 41.7 / **59.2**; Q6_K output
50304x2048 14.5 / 32.4 / **45.3**.

For OLMoE the compact sidecar is 3,984,662,656 bytes (3.71 GiB,
3072 matrices) vs the 3.92 GiB GGUF and the v1 R16 sidecar's
7.50 GiB; building it took 124 s on this VM, almost all disk write
time. **RAM-fit gate:** the store is used when it fits in ~75% of
total RAM (`--repack-store-force` overrides). The compact sidecar
now passes the gate on this 7.8 GiB VM (3.71 < 5.85 GiB) where the
R16 sidecar was auto-skipped — and end-to-end it is the fastest
configuration measured here (table below): warm page cache, 512 MiB
hot set, decode **~21.4 tok/s** vs ~9.9 native zero-copy on the
same day (historical native median 11.05), prefill ~22 vs ~10,
greedy output byte-identical. Cold-cache first runs are disk-bound
for both paths (~1 tok/s decode) and warm up over repeated runs;
the table reports warm plateaus, see notes. The earlier v1 R16
sidecar results (Colab 52 GiB: +46%/+34% decode; forced on this VM:
0.34 tok/s thrash) are kept in the table for reference. Top-k
experts' gate+up and down projections, and q/k/v, run as fused
multi-matrix GEMVs: one OpenMP region, activation quantized once per
distinct input, contiguous per-thread weight streaming. End-to-end
fused vs sequential measured at parity (11.33 vs 11.31 tok/s median);
it is kept for the shared quantization and single fork, `--no-fused`
disables it. Native Q4_K/Q6_K kernels were also widened to AVX-512
(64 columns per `vpdpbusd`).

**Speculative decoding** (`--speculative`, any temperature). Draft
tokens come from prompt-lookup (most recent earlier occurrence of a
context suffix, `--spec-ngram` minimum match, `--draft-len K` per
round) or from a draft model (`--draft <model.gguf>`, identical
tokenizer vocab required and checked token-by-token at load). The
target verifies `[pending, draft...]` in one batched forward — the
same GEMM/grouped path as prefill, extended to return every
position's logits — and runs standard rejection sampling (Leviathan
et al.) over the drafts: with `p` the target distribution and `q`
the draft distribution, both after the same temperature / top-k /
top-p processing in that order, draft token `x` is accepted with
probability `min(1, p(x)/q(x))`; on the first rejection a correction
is sampled from the residual `norm(max(0, p - q))` and the round
ends; if all drafts accept, a bonus token is sampled from `p` after
the last draft. The output distribution is therefore **exactly**
the target distribution under the same sampling parameters — not an
approximation — for any `q`. Two `q`'s occur: a draft model supplies
its own distribution and drafts are drawn from it; prompt-lookup is
a deterministic proposal, `q` a point mass `delta_x`, so acceptance
probability is `p(x)` and the residual is `norm(max(0, p - delta_x))`
— the same code path, and exact by the same argument. Support
mismatches from top-k/top-p truncation are handled by construction:
`p(x) = 0` always rejects, and the residual only ever returns tokens
with `p(x) > q(x)`. Temperature 0 is the degenerate case
(`p = delta_argmax`): output stays token-identical to plain greedy
decoding, verified on real models below. Randomness comes from the
same seeded xorshift64* stream as plain sampling (`--seed`, or
`seed` in the API), so sampled speculative output is reproducible
under a fixed seed. Lookup misses fall back to a plain single-token
forward, so free-form text costs ~nothing. Both the CLI and the
OpenAI-compatible server run this path whenever speculative decoding
is enabled, at any temperature; acceptance is reported on stderr
(CLI).
**Grouped expert GEMM** (batched MoE forward: prefill and speculative
verification; `--no-grouped-gemm` restores the per-token reference
path). Tokens routed to one expert form one job in
`gguf_gemm_fused`: the expert's compact/R16/native weights are
expanded once per tile of up to 8 tokens instead of once per token,
and every expert's gate+up (then down) plus the batched q/k/v, output
and logits projections share a single OpenMP parallel region over
(job, row-group) units. That second part mattered most for
verification: at draft length 4 each expert group holds ~1 token, so
there is little weight reuse to win — the old path instead forked a
parallel region per expert per token (~100 forks per layer per
round). Per-token results are bit-identical to the GEMV kernels
(same quantization, integer dots and accumulation order; unit-tested
exact for compact/R16/native), and greedy output is token-identical
grouped vs not, speculative vs not. On aarch64 the same grouped
entry point runs a tiled NEON SDOT kernel (<=4-token tiles, one
parallel region, weight records expanded once per tile), verified
bit-identical to per-token NEON GEMV under qemu-aarch64; no Mac
timings yet. Measured below (x86): MoE speculative repetitive text
went from a small net loss to 1.63x, and 512-token MoE prefill
improved 1.64x. Speculative decoding still defaults off (it only
wins where drafts are accepted).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh
fluxcore pull qwen2.5-0.5b
fluxcore run qwen2.5-0.5b -p "用一句话说明什么是光合作用。"
```

`install.sh` detects OS/arch and CPU features (AVX-512 VNNI / AVX2 /
NEON DotProd+I8MM),
downloads the prebuilt binary from GitHub Releases
(`fluxcore-linux-x86_64` / `fluxcore-macos-arm64`), smoke-tests it, and
installs to `~/.local/bin/fluxcore` (`FLUXCORE_INSTALL_DIR` to override).
If no prebuilt binary works on your machine it falls back to building
from source (needs CMake + a C++17 compiler). Uninstall:
`curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh -s -- --uninstall`
(or just delete `~/.local/bin/fluxcore`).

### Platform support

| Platform | Kernels | Verification status |
|---|---|---|
| Linux x86_64 | AVX-512 VNNI / AVX2 / scalar | Measured on the benchmark VM (all numbers below) |
| macOS arm64 (Apple Silicon) | NEON DotProd + I8MM | **Not yet run on real Mac hardware by the author.** Cross-compiled and linked as Mach-O arm64 (zig cc), kernel correctness verified under qemu-aarch64 (below); CI (`.github/workflows/ci.yml`, macos-15) builds + `ctest` + bench smoke on real Apple Silicon, and the release workflow runs the full test suite before packaging `fluxcore-macos-arm64` |
| Linux aarch64 | NEON DotProd (+I8MM if present) / scalar | Cross-compiled (aarch64-linux-gnu), full `ctest` under qemu-aarch64 `-cpu max` (DotProd+I8MM), `-cpu cortex-a76` (DotProd only) and `-cpu cortex-a53` (scalar fallback) — correctness only; qemu timings are not performance numbers and none are quoted |
| Other | scalar | Link stubs; GGUF dequantize fallback |

NEON correctness under qemu: GEMV and batched GEMM are bit-identical
to the scalar reference (integer dots exact, same accumulation
order), grouped GEMM is bit-identical to per-token NEON GEMV for
compact/R16/native layouts (shuffled token indices, cross-tile;
`test_moe`), and native Q4_K/Q6_K, R16, compact and fused GEMV match
the native path within the same tolerances as x86 (`test_moe`,
`test_repack_store` green). No NEON tok/s or Gweight/s figures are
claimed until measured on real hardware.

### Models

`fluxcore pull <name>` downloads to `~/.fluxcore/models`
(`FLUXCORE_HOME` to override), resumable, SHA-256 verified against the
Hugging Face LFS object id. `fluxcore list` shows the registry and
local files; `run`/`serve`/`info` accept a registry name or a `.gguf` path.

| name | model | size | notes |
|---|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5-0.5B-Instruct Q8_0 | 0.63 GiB | dense, quick start |
| `llama3.2-1b` | Llama-3.2-1B-Instruct Q8_0 | 1.23 GiB | dense, Llama-3 chat template |
| `olmoe-1b-7b` | OLMoE-1B-7B-Instruct Q4_K_M | 3.92 GiB | MoE 64 experts, top-8 |
| `muse-glimmer-1.5-30b` | Muse Glimmer 1.5 30B INT4 Q4_K | ~14.6 GiB | dense, text only (see below) |
| `qwen3-30b-a3b` | Qwen3-30B-A3B Q4_K_M | 17.3 GiB | MoE 128 experts, top-8; experts stream from disk, runs in a few GiB RAM |

Any other GGUF with a supported architecture (`qwen2`, `qwen3`,
`llama`, `muse-glimmer`, `olmoe`, `qwen2moe`, `qwen3moe`) can be run
by path.

**Muse Glimmer 1.5** (`muse-glimmer`, 52 layers, hidden 6656, GQA
32Q/2KV x 128) runs text-only: gated attention output, 3:1
sliding-window (2048, RoPE theta 500000) / global NoPE attention,
sandwich post-norms, embedding norm, logit scale + tanh softcap 20.
The vision projector (`mmproj-*.gguf`) and the DFlash-2 drafter are
**not** supported. It is a 29.6B dense model: every decode token
streams the full ~15.7 GB INT4 weights, so CPU decode is bounded by
memory bandwidth. fluxcore compact-repacks the Q4_K weights resident
at load when RAM allows (0.578 B/weight, 14.27 GiB resident,
RAM-gated at 75% of total RAM) and runs the row-group VNNI kernels.
Colab re-verification (2026-12-21, Xeon 12 vCPU, pure CPU) measured
prefill 4.31 / 8.47 / 10.70 tok/s and decode 1.17 / 2.13 / 2.41
tok/s at 2 / 4 / 8 threads -- at 8 threads 102.6% of llama.cpp
prefill (10.43) and 106.1% of its decode (2.27) on the same machine.
Chat output is coherent (reasoning in the self channel). Honest
caveat: raw greedy output matches llama.cpp for the first sentence
and then diverges (both continuations are reasonable; llama.cpp
loops on France while fluxcore moves on to Italy/Spain), so outputs
are not claimed token-identical.

## Quick start (from source)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cd build && ctest --output-on-failure && cd ..

./build/fluxcore pull qwen2.5-0.5b
./build/fluxcore run qwen2.5-0.5b \
    -p "用一句话说明什么是光合作用。" --max-tokens 120

# MoE: OLMoE-1B-7B-Instruct Q4_K_M (~4.2 GB, allenai official GGUF)
./build/fluxcore pull olmoe-1b-7b
./build/fluxcore run olmoe-1b-7b \
    -p "Explain in two sentences why the sky is blue." \
    --max-tokens 64 --temp 0 --expert-cache-mb 512 --threads 2
# --prefetch 4 enables Markov prefetch (off by default: on
# bandwidth-saturated virtual disks it measured slower, see below)
./build/fluxcore info models/qwen2.5-0.5b-instruct-q8_0.gguf   # tensor directory
./build/fluxcore-bench    # GEMV microbench + MoE streaming (generates experts.bin, ~912 MiB)
```

`run` applies the model's chat template (ChatML / Llama-3 / OLMoE;
`--raw` for plain completion),
streams tokens to stdout, and reports prefill/decode tok/s on stderr.
Prefill is batched by default; `--no-batch-prefill` selects the
token-by-token reference path (bit-identical output, ~10× slower).
Default thread count is 2 (measured best on the benchmark VM; small GEMVs
plus shared vCPUs punish more threads) — override with `--threads N` or
`OMP_NUM_THREADS`.

## Benchmark your machine / check your install (v0.3.0)

`fluxcore bench` is built into the shipped binary (the prebuilt tarballs
never contained the source-only `fluxcore-bench` microbench), so any
install can reproduce a prefill/decode number in one command:

```sh
fluxcore doctor                 # version, kernel dispatch, cores/RAM, model dir
fluxcore bench qwen2.5-0.5b     # 1 warmup + 3 greedy repeats, median reported
fluxcore bench qwen2.5-0.5b --repeats 5 --max-tokens 128 --threads 4 --json
bench/compare.sh models/qwen2.5-0.5b-instruct-q8_0.gguf 64 3   # + llama.cpp side
```

Methodology, stated plainly: fixed default prompt (chat template unless
`--raw`), greedy decoding so every repeat does identical work, one warmup
run excluded (page-in/repack), load time reported separately and excluded,
median with min–max spread. It is a warm-page-cache number; the first run
after `pull` can be disk-bound. `bench/compare.sh` additionally runs
`llama-bench` on the same GGUF/threads/decode length when it finds one
(`$LLAMA_BENCH`, PATH, or `/tmp/llama.cpp/build/bin`); llama-bench prefill
uses synthetic tokens of the same count, not the same prompt text, so
decode is the strictly comparable figure. Without llama.cpp installed the
script prints the fluxcore side and says how to enable the comparison —
it does not invent the other side.

## OpenAI-compatible API

```sh
./build/fluxcore serve models/qwen2.5-0.5b-instruct-q8_0.gguf --port 8080

curl localhost:8080/health
curl localhost:8080/v1/models
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen2.5-0.5b-instruct",
  "messages": [{"role": "user", "content": "用一句话说明什么是光合作用。"}],
  "max_tokens": 60, "temperature": 0}'
# add "stream": true for SSE token streaming
```

Endpoints: `POST /v1/chat/completions` (JSON + SSE), `GET /v1/models`,
`GET /health`. POSIX sockets, thread per connection, generation serialized
behind a mutex (one model instance). No auth — bind to localhost (default)
or put it behind your own proxy.

Requires a C++17 compiler and CMake ≥ 3.16. OpenMP is used if found.
`-march=native` applies to non-kernel TUs (`-DFLUXCORE_NATIVE=OFF` to
disable); kernel TUs always use explicit per-ISA flags with runtime dispatch.

## Measured results

Machine: AMD EPYC 9D25 (AVX-512 VNNI/BF16, AVX2, FMA), 4 vCPUs, no GPU,
virtual-disk storage. All numbers below are from actual runs on this machine.

### GEMV microbenchmark (int8, weights streamed)

| kernel | threads | 4096×4096 (19 MiB) | 1024×1024 (1.2 MiB) |
|---|---|---|---|
| scalar | 1 | 1.30 GB/s | 1.25 GB/s |
| AVX2 | 1 | 12.23 GB/s | 12.65 GB/s |
| **AVX-512 VNNI** | 1 | **13.48 GB/s (22.7 GOPS)** | **13.87 GB/s (23.4 GOPS)** |
| AVX-512 VNNI | 4 | 18.71 GB/s (31.5 GOPS) | 13.89 GB/s |

Single-thread VNNI is **~10× the scalar kernel** and already close to this
VM's effective memory bandwidth (~13–14 GB/s single-stream), which is why
AVX2 and VNNI are close here and why thread scaling is modest and noisy on
4 shared vCPUs. On bare metal with more bandwidth headroom the VNNI kernel
has substantially more room than AVX2 (64 vs 32 MACs/instruction).

### MoE expert streaming (synthetic)

32 layers × 48 experts, top-6, hidden 1024, intermediate 256; expert blob
608 KiB; cache holds 25% of experts (384 slots, 228 MiB). Router: Zipf
popularity + persistent topic state (temporal/layer locality), fixed seed.
24 bench tokens after 300 warmup tokens (predictor training). Identical
route sequence for all configs.

| config | tok/s | hit rate | demand read | prefetch read | total read |
|---|---|---|---|---|---|
| (a) scalar, no cache | 3.77 | 0% | 2868.9 MB | — | 2868.9 MB |
| (b) VNNI + LRU | **5.76** | 80.2% | 568.4 MB | — | 568.4 MB |
| (c) VNNI + LRU + prefetch (k=3) | 4.55 | 82.6% | 499.9 MB | 123.3 MB | 623.2 MB |

Read this table honestly:

- The cache is the big win: 5× less storage traffic, 1.5× tok/s over the
  no-cache scalar baseline even though this workload is storage-bound.
- **Prefetch did not pay off on this machine.** It raised the hit rate
  (80.2% → 82.6%, precision 57.7% at k=3) but total bytes read grew and
  tok/s fell ~20%: the virtual disk is bandwidth-saturated, so wasted
  prefetch reads cost more than hidden latency saves. Prefetch is a
  latency-hiding tool; it needs bandwidth headroom (a real NVMe SSD) to win.
  `--prefetch-k` tunes the precision/waste trade-off (k=2: 77% precision;
  k=8: 37%).
- Run-to-run variance on this VM is large (config (b) observed 4.98–6.84
  tok/s across runs; host-side caching outside the VM can inflate storage
  speed despite `O_DIRECT` + `posix_fadvise(DONTNEED)`). Treat tok/s as
  ±20%, hit rates and byte counts as exact.

### Real model: Qwen2.5-0.5B-Instruct Q8_0

Same machine, 2 threads, greedy decoding, ChatML prompt
("Write a short paragraph about the history of the steam engine.",
31 prompt tokens, 64 generated). fluxcore numbers are medians of 7 runs
(batched) / 5 runs (token-by-token) on 2026-12-19; run-to-run VM noise is
large (batched prefill ranged 249–319 tok/s). The llama.cpp row is the
earlier same-machine measurement (107 generated tokens), not re-run —
llama.cpp is no longer installed here.

| engine | prefill | decode |
|---|---|---|
| **fluxcore (batched prefill)** | **271.8 tok/s** | **25.5 tok/s** |
| fluxcore (`--no-batch-prefill`) | 26.3 tok/s | 25.1 tok/s |
| llama.cpp (same GGUF, `-t 2 -tb 2`, earlier) | 117.8 tok/s | 27.6 tok/s |

Batched prefill is ~10.3× the token-by-token path and ~2.3× the earlier
llama.cpp prefill on this machine, with bit-identical logits and greedy
output; decode is unchanged (~92% of the earlier llama.cpp decode).
A longer prompt (159 tokens) measured 224.7 vs 25.4 tok/s batched vs
token-by-token, also with identical output. Thread scaling measured on
fluxcore decode: 1 thread 20.7 tok/s, 2 threads 26.0, 4 threads 11.9 —
OpenMP synchronization on small GEMVs plus shared-vCPU contention; hence
the default of 2. Model load (mmap + convert to int8 blocks + tokenizer)
takes ~1.4–4 s warm, up to ~7–10 s cold, dominated by page-in of the
644 MB file on virtual-disk storage. llama.cpp also slows down at
4 threads here (19.0 tok/s decode), confirming the shared-vCPU effect.

Sample output (temperature 0.7, seed 42), prompt
"用一句话介绍你自己，并解释什么是导波检测。":

> 我是一个AI语言模型，可以回答各种问题，提供各种信息。导波检测是通过检测电子设备的导波来判断其是否存在故障的一种检测技术。

### Real model: Llama-3.2-1B-Instruct Q8_0

`bartowski/Llama-3.2-1B-Instruct-GGUF`, 1,321,083,008 bytes, pulled via
`fluxcore pull llama3.2-1b` (SHA-256 verified). Llama arch runs native
weights with fp32 activations (like MoE; int8 activation quantization
degrades it), interleaved RoPE pairs with `rope_freqs` factors, and the
Llama-3 chat template. Same VM, 2 threads, greedy, 32 prompt tokens,
64 generated, 2026-12-20 (a large model download was competing for
disk/CPU during this run, so treat as a floor):

| prefill | decode |
|---|---|
| 5.93 tok/s | 7.62 tok/s |

Prefill is token-by-token for native dense (no batched GEMM yet) and
Q8_0 decode runs the VNNI `q8_row` kernel. Output (temp 0): "The sky
appears blue because of a phenomenon called Rayleigh scattering, in
which shorter wavelengths of light, such as blue and violet, are
scattered more than longer wavelengths..."

### Real MoE model: OLMoE-1B-7B-Instruct Q4_K_M

Model: `allenai/OLMoE-1B-7B-0924-Instruct-GGUF`,
`olmoe-1b-7b-0924-instruct-q4_k_m.gguf`, 4,213,512,672 bytes. 16 layers,
hidden 2048, 64 experts/layer, top-8, expert_ff 1024 (~1B active of 7B).
Same VM, 2 threads, greedy, chat prompt "Explain in two sentences why
the sky is blue." (23 prompt tokens, 64 generated), medians of 3 runs on
2026-12-20. llama.cpp is a same-day source build (`llama-bench -p 23
-n 64 -t 2 -r 3`, pp23/tg64). Shared-vCPU noise applies throughout.

| engine / config | prefill | decode | hot-set hit rate | notes |
|---|---|---|---|---|
| **fluxcore compact sidecar v2 (default), 512 MiB hot set** | **~22 tok/s** | **~21.4 tok/s** | 30.5% | warm page-cache plateau (runs 5-6 of 6; cold first run 1.08 tok/s decode, warming 3.0 -> 3.7 -> 10.1 -> 21.8); 3.71 GiB sidecar passes the RAM-fit gate on this VM; greedy output byte-identical to native |
| fluxcore compact sidecar v2, 1024 MiB hot set (default budget) | ~18.8 tok/s | ~21.4 tok/s | 44.3% | warm plateau, same session |
| fluxcore native zero-copy experts, 512 MiB hot set (same day) | ~9.9 tok/s | ~9.9 tok/s | 30.5% | warm plateau after 4 runs (cold first run 1.21 tok/s decode); `--no-repack-store` |
| fluxcore R16 repack resident + native experts (previous default), 512 MiB hot set | 10.23 tok/s | 11.05 tok/s | 30.5% | peak RSS 4.20 GiB; +442.8 MiB repacked resident, ~0.5 s load-time repack |
| fluxcore widened kernels + fused, `--no-repack` | 9.79 tok/s | 9.55 tok/s | 30.5% | peak RSS 3.76 GiB, fully zero-copy |
| fluxcore zero-copy, 512 MiB hot set (previous) | 8.46 tok/s | 7.93 tok/s | 30.5% | peak RSS 3.86 GiB (incl. mmap page cache) |
| fluxcore zero-copy, 512 MiB strict (`--expert-strict`) | 7.90 tok/s | 5.95 tok/s | 30.5% | hard page-cache budget, more re-reads |
| fluxcore arena cache, 512 MiB (previous design) | 7.37 tok/s | 6.88 tok/s | 29.1% | 24.5 GiB copied / 87 tok |
| llama.cpp (mmap, page-cache resident) | 33.06 ± 0.80 tok/s | 23.04 ± 0.69 tok/s | — | re-measured 2026-12-20, `llama-bench -p 23 -n 64 -t 2 -r 3` |
| fluxcore persistent repack store v1 R16, forced (`--repack-store-force`, 4096 MiB hot set) | 0.47 tok/s | 0.34 tok/s | 48.1% | **negative result on this VM**: 7.50 GiB sidecar > RAM, page-cache thrash; 16 generated tokens, greedy prefix identical to native. Superseded by compact v2 above |

Same model on a large-RAM machine (Colab, 52 GiB RAM, Xeon
@2.20 GHz, 12 vCPU, AVX512-VNNI; prompt "Explain why the sky is
blue.", 20 prompt tokens, 64 generated, greedy; 2026-12-20). The
7.50 GiB sidecar fits in RAM there, so the store auto-enables:

| config | threads | prefill | decode |
|---|---|---|---|
| native zero-copy experts (`--no-repack-store`) | 2 | 10.75 tok/s | 9.52 tok/s |
| **persistent repack store (default)** | 2 | **16.66 tok/s** | **13.93 tok/s (+46%)** |
| native zero-copy experts (`--no-repack-store`) | 8 | 19.86 tok/s | 17.74 tok/s |
| **persistent repack store (default)** | 8 | **25.48 tok/s** | **23.84 tok/s (+34%)** |

Warm-cache reruns matched within noise (13.79 / 23.53 tok/s);
all six runs produced byte-identical greedy output; sidecar build
took 22 s on that disk vs 142 s on the VM above; ctest 5/5.

Greedy output is byte-identical across zero-copy, `--no-repack`,
default repack, and `--repack-experts-mb` configurations (fp16
repack scales did not flip any greedy token in this run; kernel-level
max diff vs native ~2e-4 on the output projection).
Warm-cache disk reads are small (tens of MiB per run by `ru_inblock`);
the model largely lives in page cache on this 8 GB VM.

Read honestly:

- **Compact sidecar closes most of the llama.cpp gap on this VM**:
  warm-cache decode ~21.4 vs llama.cpp 23.04 tok/s (same-day native
  fluxcore ~9.9, historical median 11.05). The progression 6.88
  (arena) -> 7.93 (zero-copy) -> 9.55 (AVX-512-wide native kernels +
  fused scheduling) -> 11.05 (R16 resident repack) -> ~21.4 tok/s
  (compact expert sidecar) is mostly the expert kernel: compact
  experts run 38-59 Gweight/s vs ~14 native, at GGUF-sized bytes so
  the sidecar stays page-cache resident on a 7.8 GiB VM. Caveat:
  these are warm plateaus after repeated runs; cold-cache decode is
  ~1 tok/s for both paths on this slow virtual disk, and switching
  configs evicts the other path's pages. Lazy expert repacking does not fix
  this on short generations: `--repack-experts-mb 2048` measured
  3.37 tok/s decode because repacking ~273 experts cost ~13 s under
  memory pressure (7.5 MiB/expert at 1.25 B/weight, working set
  128 experts/token thrashes any affordable cache; 3788 hits vs
  4276 misses). It may pay in long-running serving; default off.
  The residency budget remains the point of the design — bounded
  guaranteed RAM for models that do *not* fit. The compact sidecar
  is ~GGUF-sized, so the RAM-fit gate now passes wherever the model
  itself roughly fits; when it does not (Qwen3-30B here), the gate
  falls back to native experts automatically.
- **Strict mode trades speed for a hard budget**: 5.95 vs 7.93 tok/s,
  because `MADV_DONTNEED` throws away pages the kernel would have kept.
  Use it only when the page-cache bound matters more than speed.
- Hit rate at 512 MiB (131 of 1024 experts) is only 29% for OLMoE top-8
  routing — far less local than the synthetic Zipf router (80%). Real
  router locality is the hard part of expert streaming.
- Markov prefetch (`--prefetch 4`, 32 generated): hit rate 21.2%,
  prefetch 5.8 GiB read with 935/1497 useful, decode 5.76 tok/s vs
  ~6.9 without — again slower on this bandwidth-saturated virtual disk,
  hence default off.
- Output (temp 0): "The sky appears blue due to a phenomenon called
  Rayleigh scattering, which occurs when sunlight enters Earth's
  atmosphere and is scattered in all directions by the molecules and
  particles present. Blue light, with its shorter wavelength, is more
  likely to be scattered in all directions, making the sky appear blue
  from all angles." Chinese prompt also coherent:
  "天空是蓝色的主要原因是由于大气中的空气蒙蔽了大部分光线，只有一部分光线
  能够穿过大气层…" (OLMoE's Chinese quality, not a tokenizer issue).
  `serve` + `/v1/chat/completions` verified on this model
  ("The capital of France is Paris.").

### Real MoE model: Qwen3-30B-A3B Q4_K_M

Model: `Qwen/Qwen3-30B-A3B-GGUF`, `Qwen3-30B-A3B-Q4_K_M.gguf`,
18,556,685,824 bytes, SHA-256 verified
(`0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`).
48 layers, hidden 2048, 128 experts/layer, top-8, expert_ff 768
(~3B active of 30B). Same VM (7 GiB RAM), 2 threads, greedy, chat
prompt "Explain why the sky is blue in two sentences." (30 prompt
tokens, 64 generated), 512 MiB expert hot set, 2026-12-20:

| prefill | decode | hot-set hit | demand read |
|---|---|---|---|
| 0.218 tok/s | 0.175 tok/s | 0% | 74,622 MiB / 94 tok |

Output is coherent (Qwen3 thinking trace: "Okay, the user wants an
explanation of why the sky is blue in two sentences. Let me start by
recalling the basic science behind it..."), and the 17.3 GiB model
runs in 7 GiB RAM via expert streaming — but read the speed honestly:
the per-token working set is 384 experts (~1.1 GiB) against a
175-expert hot set, so LRU hits ~0% and every token streams ~0.8 GiB
from this VM's slow virtual disk. This is a correctness / hard-RAM-cap
result, not a speed result; on fast NVMe or with RAM for a multi-GiB
hot set (or the compact repack sidecar — estimated 16.70 GiB here,
still auto-gated off by the RAM-fit gate on 7.81 GiB RAM, verified
in the log; building it on this disk was not completed) it should
be far faster, but that is not measured on this machine. Raising the hot set to 4096 MiB on
this 7 GiB VM was worse (page-cache thrash against the 1.45 GiB
repacked resident weights; 16 tokens did not finish in 600 s).


### Speculative decoding (prompt-lookup unless noted)

Same VM (EPYC, 2 threads), 64 generated tokens, median of 3
interleaved runs after warm-up; output token-identical to plain
greedy in every row. Host load noise is a few percent.

| model / prompt | plain decode | speculative | speedup | draft acceptance |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, repetitive list (raw) | 25.6 tok/s | **69.5 tok/s** | **2.71x** | 51/51 (100%) |
| Qwen2.5-0.5B, repetitive, `--draft-len 8` | 26.5 tok/s | **115.0 tok/s** | **4.34x** | 56/56 (100%) |
| Qwen2.5-0.5B, code generation (chat) | 25.6 tok/s | 24.6 tok/s | 0.96x | 0/4 (lookup rarely hits) |
| OLMoE-1B-7B, free-form (chat) | 19.6 tok/s | 19.6 tok/s | 1.00x | 0 drafted |
| OLMoE-1B-7B, repetitive list (raw) | 23.5 tok/s | **38.3 tok/s** | **1.63x** | 51/51 (100%) |
| Qwen2.5-0.5B, self-draft (`--draft` same model) | ~25.6 tok/s | 17.8 tok/s | 0.70x | 51/51 (100%) |

Reading: prompt-lookup is a large win exactly where the output
repeats the context (lists, code boilerplate, structured text), and
~free elsewhere thanks to the no-hit fallback. The OLMoE rows are
after grouped expert GEMM (above): the same repetitive prompt
measured 22.4 plain / 20.2 speculative (0.90x) before it, and the
`--no-grouped-gemm` path still measures ~23.5 speculative in the
same interleaved runs — the win is the grouped verification path,
not acceptance (100% here). Free-form OLMoE has no drafts to verify
and is unchanged (~1.00x; absolute numbers move with page-cache
state, hence lower than the repetitive row). Grouped GEMM also
speeds plain MoE prefill: 512-token prompt 25.2 -> 41.3 tok/s
median (1.64x), short-prompt prefill ~26 -> ~44 tok/s, plain decode
unchanged (23.4 vs 23.5 tok/s median, within noise).
Draft-model mode is correctness-verified (self-draft acceptance
100% after fixing draft KV bookkeeping on full accepts; tokenizer
mismatch is a load-time error), but a draft as expensive as the
target obviously loses — it needs a genuinely cheaper same-vocab
draft (e.g. Qwen2.5-0.5B drafting Qwen3-30B-A3B, whose acceptance
and speed could not be measured on this 7 GiB VM: plain Qwen3-30B
decode there is disk-bound at ~0.2 tok/s cold). Speculative
decoding therefore defaults off; enable it for repetitive/structured
dense workloads.

Sampled decoding (temperature 0.7, top-p 0.9, seed 42, prompt-lookup,
same VM, 2 threads, warm page cache, interleaved runs, median;
Qwen 96 generated tokens median of 5, OLMoE 64 tokens median of 3).
Acceptance is now probabilistic — a lookup draft is accepted with
probability `p(x)` — so it tracks how predictable the continuation
is, and the speedup follows acceptance exactly as in the greedy
case. Free-form text drafts rarely and costs ~nothing (within run
noise of plain); the no-hit fallback keeps it that way.

| model / prompt | plain decode | speculative | speedup | draft acceptance |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, repetitive list (raw) | 25.4 tok/s | **57.7 tok/s** | **2.28x** | 69/69 (100%) |
| Qwen2.5-0.5B, free-form (chat) | 24.1 tok/s | 23.5 tok/s | 0.98x | 3/24 (12%) |
| OLMoE-1B-7B, repetitive list (raw) | 22.7 tok/s | **37.9 tok/s** | **1.67x** | 48/49 (98%) |
| OLMoE-1B-7B, free-form (chat) | 21.0 tok/s | 20.7 tok/s | 0.99x | 0 drafted |

Correctness of the sampled path is unit-tested on synthetic
distributions (`test_speculative`): over 200k fixed-seed draws the
empirical output distribution matches the target `p` within 0.01
per bin (~9 sigma) for a general draft `q`, for `q` with support
strictly inside and strictly outside `p`'s (top-k/top-p mismatch),
and for the point-mass `q` of prompt-lookup, including a point mass
outside `p`'s support. On real models, temperature-0.7 speculative
output is reproducible under a fixed seed (prompt-lookup and
self-draft, where `q = p` and acceptance is 100% as it must be), and
greedy output remains token-identical to plain decoding. One
implementation note with measured consequences: building `p`/`q`
needs a top-512 selection over the vocab at every verified
position; `nth_element` over 151936 (logit, id) pairs cost 4.4
ms/call and capped the Qwen repetitive speedup at 1.96x, so
selection is a bounded min-heap scan (0.41 ms/call, same candidate
set up to boundary ties), which also speeds plain sampling.

### Limitations of the benchmark

The synthetic streaming bench above uses synthetic weights and router —
it measures kernel + cache + prefetch mechanics; the OLMoE and
Qwen3-30B-A3B sections are the real-model counterparts. Qwen2-MoE
shares the same code path (router, shared expert with sigmoid gate)
but has not been run against a real Qwen2-MoE GGUF yet.

## Roadmap

- [x] GGUF loading (F32/F16/BF16/Q8_0/Q4_K/Q6_K/Q4_0/Q5_0)
- [x] Real model runner: Qwen2/Qwen3/Llama dense, KV cache, sampling, BPE, chat templates
- [x] One-line install (`install.sh`, prebuilt linux-x86_64/macos-arm64 via GitHub Actions, source fallback) + `fluxcore pull/list` model registry with SHA-256 verification
- [x] OpenAI-compatible HTTP API (JSON + SSE)
- [x] Batched prefill (GEMM path, bit-identical to token-by-token)
- [x] Real MoE model runner on the expert-streaming layer (OLMoE and
      Qwen3-30B-A3B verified on real GGUFs; Qwen2-MoE code path incl.
      shared expert, not yet run on a real GGUF)
- [x] Zero-copy expert compute from mmap + madvise-bounded residency
      (soft hot set default; `--expert-strict` hard page-cache budget)
- [x] R16 repack kernel (Q4_K/Q6_K) for resident weights + fused
      multi-expert GEMV (decode 7.93 -> 11.05 tok/s; remaining ~2.1x
      gap vs llama.cpp is mostly zero-copy native expert compute)
- [x] Persistent repacked-expert store (`fluxcore repack`, sidecar
      mmap, fingerprint-validated, RAM-fit gate) — v1 R16 Colab
      52 GiB RAM end-to-end: decode +46% (2 threads) / +34% (8
      threads); on the 7.8 GiB VM the gate auto-skipped it
- [x] Compact repacked layout (<1 B/weight: Q4_K 0.578, Q6_K 0.820)
      as sidecar v2 default — kernel 38-59 Gweight/s (faster than
      R16, bandwidth-bound), OLMoE sidecar 3.71 GiB passes the
      RAM-fit gate on the 7.8 GiB VM, warm decode ~21.4 tok/s vs
      ~9.9 native same-day (llama.cpp 23.04)
- [ ] Prefetch policy v2: confidence-gated, bandwidth-aware (disable when
      storage is saturated), two-layer lookahead
- [x] ARM NEON kernels (DotProd GEMV/native/R16/compact/fused +
      I8MM `smmla` prefill tile, runtime detection) — qemu-verified
      correctness, macos-15 CI; real-Mac performance numbers pending
- [ ] Metal and CUDA backends behind the same expert-streaming layer
- [ ] NUMA-aware thread pool replacing OpenMP row parallelism
- [x] Speculative decoding (prompt-lookup + draft-model, batched
      verification; greedy output token-identical, sampled output
      exact via rejection sampling; dense repetitive workloads
      2.7-4.3x greedy, MoE repetitive 1.63x after grouped GEMM)
- [x] Grouped expert GEMM for batched MoE forward (prefill +
      speculative verification share one parallel region; expert
      weights expanded once per token tile — <=8 tokens x86 VNNI,
      <=4 tokens NEON SDOT; bit-identical per token; OLMoE
      512-token prefill 25.2 -> 41.3 tok/s on x86)
- [x] Tiled NEON grouped GEMM (sdot token tiles) for Apple Silicon
      — qemu-verified bit-identical; real-Mac timings pending
- [x] Rejection sampling so speculative decoding works at
      temperature > 0 (exact target distribution; prompt-lookup is
      the point-mass-q case, draft model uses its own q under the
      same temperature/top-k/top-p)
- [x] Built-in `fluxcore bench` (warmup + repeats, median, `--json`) +
      `fluxcore doctor` + `bench/compare.sh` one-command llama.cpp
      comparison (v0.3.0); version single-sourced from CMake
- [ ] Grammar-constrained sampling, Anthropic API

## License

MIT. See [LICENSE](LICENSE).
