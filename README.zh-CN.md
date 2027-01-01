[English](README.md) | [中文](README.zh-CN.md)

# fluxcore

**CPU-first LLM 推理引擎。** 支持 GGUF 加载、Qwen2/Qwen3/Llama dense 模型以及
OLMoE / Qwen2-MoE / Qwen3-MoE runner（RMSNorm、RoPE、GQA + KV cache、
SwiGLU、top-k router、shared expert）、byte-level BPE tokenizer、chat
template，以及 OpenAI-compatible HTTP API——全部运行在 int8
block-quantized GEMV/GEMM kernel 之上（x86_64 上为 AVX-512 VNNI / AVX2，
aarch64/Apple Silicon 上为 NEON DotProd + I8MM，并提供 scalar reference；
runtime feature dispatch；batched GEMM prefill、GEMV decode）。MoE expert 不会
全部常驻：它们直接在 GGUF mmap 上 zero-copy 计算，
由 madvise 管理的 LRU hot set 界定保证常驻的
预算（`--expert-cache-mb`），并可选用基于 router
history 的 Markov predictor 进行 prefetch（`--prefetch k`，默认关闭）。常驻的 MoE projection
（attention、output、shared expert）会在加载时 R16-repack 为
16-row-interleaved uint8 layout，以实现无 shuffle 的 VNNI GEMV
（`--no-repack` 使其保持 zero-copy），top-k expert 的 gate/up/down
则在一个 parallel region 内作为 fused multi-matrix GEMV 运行。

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

## 为什么做这个项目

[Magnitude](https://github.com/magnitudedev/magnitude) 是一个 Rust 本地
推理引擎，其优势在于 Metal/CUDA kernel autotuning 和
从 SSD streaming MoE expert。它的弱点是纯 CPU 执行：
独立测试报告称，在纯 CPU 条件下它比 llama.cpp 大约**慢 21×**
（0.24–0.41 vs 4.92–6.19 tok/s，相同模型和 GGUF；第三方
测量结果，未在此复现——benchmark 机器上未安装 Magnitude，
因此本仓库不作任何直接的 head-to-head 宣称）。

fluxcore 针对的正是这一差距：在这里，CPU 不是 fallback 路径，而是
设计目标。

| | Magnitude | fluxcore |
|---|---|---|
| 主要目标 | Metal / CUDA | **CPU first**（GPU backend 在 roadmap 上） |
| CPU int8 kernel | generic path | **AVX-512 VNNI `vpdpbusd`**（x86_64）/ **NEON `sdot`+`smmla`**（aarch64）GEMV + batched GEMM prefill、AVX2 sign-trick、scalar reference |
| Expert streaming | SSD streaming | **zero-copy mmap 计算** + madvise LRU hot set + Markov prefetch；R16 repacked 常驻权重、fused multi-expert GEMV |
| 模型格式 | GGUF（supported families） | GGUF v2/v3：F32/F16/BF16/Q8_0/Q4_K/Q6_K/Q4_0/Q5_0 |
| 架构 | popular open-weight families | Qwen2 / Qwen3 / Llama / Muse Glimmer dense、OLMoE / Qwen2-MoE / Qwen3-MoE |
| API | OpenAI + Anthropic compatible | OpenAI-compatible（`/v1/chat/completions`、SSE） |
| Desktop app | 有 | 无——只有 CLI + server |
| 语言 | Rust | C++17、CMake，除 OpenMP 外无依赖 |

## 设计

**Quantization。** 权重为 int8，每 32 列一个 block（按行），每个 block 有一个 fp32 scale，
并预计算 int16 block sum。激活按每 32 个元素一个 block 动态量化，
同时以 signed（scalar/AVX2）和
unsigned-offset（VNNI）两种形式存储。数值 clamp 到 [-127, 127]。

**Kernel**（`include/fluxcore/gemv.h`），每个 ISA 一个 TU，CPUID dispatch：
- **AVX-512 VNNI GEMV**（decode）：每条指令用 `vpdpbusd` 处理 64 列（两个 block）；
  unsigned-offset correction `128·sum(w_block)` 使用
  预计算的 block sum。
- **AVX-512 VNNI GEMM**（batched prefill）：激活预先 pack，使得
  一条 `vpdpbusd` 能将 16 个 token × 4 列累加到一个 broadcast
  weight quad 上；行按 4 行一个 tile 处理，共享每次 packed
  activation load，且每个 weight matrix 在每次 projection 时只 streaming 一次，
  而不是每个 token 一次。只有最后一个 prompt token 需要付出
  vocab logits projection 的代价。
- **AVX2**：`pmaddubsw` sign trick——`|w| × sign(w)·x` 使 pairwise sum
  保持在 int16 范围内，因此不会 saturation。GEMM 形式在整个 batch 中从 L1 复用
  每一行权重。
- **NEON**（aarch64 / Apple Silicon，`src/gemv_neon.cpp`）：`sdot`
  （FEAT_DotProd——每一款 Apple Silicon 芯片、Armv8.2+ server）用于
  GEMV、native Q4_K/Q6_K/Q8_0，以及 R16/compact 16-row layout
  （每个 record 作为四个 4-row `sdot`-lane op 消费；这些 layout
  和 `.fluxrepack` sidecar 格式都是 arch-neutral
  little-endian，因此在 x86 上构建的 sidecar 在 arm64 上也能正常读取）。
  Unsigned weight code 通过 xor bias 转为 signed，并用
  `128·sum(x)` 校正——mixed-sign `usdot` 属于 FEAT_I8MM，而非 DotProd，
  baseline 不能要求它。Batched prefill 在检测到时使用
  FEAT_I8MM `smmla` 2-rows×2-tokens tile（Apple M1+；
  target-attributed，因此单个 binary 也能服务仅支持 DotProd 的 core），
  否则 fallback 到 SDOT GEMM。Grouped expert GEMM
  （见下文）在 NEON 上同样是 SDOT token-tiled（<=4 tokens/tile）——job
  semantics 相同，每个 token 的结果与 x86 bit-identical；
  `smmla` grouped tile 需要 per-tile weight transpose，
  会吃掉 amortization，因此 I8MM 只留在 dense GEMM 中。Feature
  detection：
  Linux 上为 `getauxval(AT_HWCAP/AT_HWCAP2)`，
  macOS 上为 `hw.optional.arm.FEAT_DotProd/FEAT_I8MM` sysctl。
- **Scalar**：reference implementation，编译时禁用 auto-vectorization，
  以保证 baseline 诚实。

所有 kernel 中的 integer dot product 都是精确的。Batched prefill 更进一步：
它的 float accumulation 镜像 GEMV kernel 的顺序（attention/quantization
arithmetic 也镜像 token-by-token 路径），因此
prefill 与 token-by-token **bit-identical**——相同的 logits、相同的 greedy
output，已由 `ctest`（`test_prefill`）和真实模型验证。这
比听起来更重要：仅 accumulation-order 差异
（每次 projection 约 1 ulp）就会翻转下游 activation-quantization 的 LSB，
实测在 24 层之后最终 logits 出现 2.4% 的 relative L2。
在现实宽度下，相对于 fp32 的 quantization error 约为 1% relative L2。

**Zero-copy expert residency**（`include/fluxcore/expert_cache.h` 中的 `ExpertResidency`）。
Expert 直接在其 GGUF mmap slice 上原地计算——
不会复制到任何 arena 中。Residency
通过 `madvise` 管理：由 `--expert-cache-mb` 界定的 LRU hot set
获得 `MADV_WILLNEED` readahead（为一层的整个 top-k batch
预先发出，使 page fault 相互重叠），Markov predictor 也以同样方式 prefetch
预测的下一层 expert。默认的 soft mode 将
被 evict 的 page 留在 page cache 中等待 kernel reclaim（llama.cpp 风格）；
`--expert-strict` 还会对被 evict 的 expert 执行 `MADV_DONTNEED`，实现
hard page-cache budget——对 read-only file mapping 是安全的（page
会从文件重新 fault），代价是重新读取。“Hit rate”是
hot-set hit rate；demand-miss bytes 是逻辑值，在 soft mode 下不一定是
disk read。（Synthetic bench 仍使用较旧的
`ExpertCache` arena + `O_DIRECT` file streaming 来测量存储。）

**MoE numerics。** 常驻 projection（attention、embedding、output、
shared expert）和 expert 均以 native GGUF quantization（Q4_K/Q6_K）
运行，使用 fp32 activation 和 int8-activation VNNI dot——*不会* requantize
为 int8 权重。这一点很重要：OLMoE 的 norm 权重是 heavy-tailed
（layer-0 attn_norm RMS ≈ 0.016 vs output_norm ≈ 2.2），而一个较早的
将常驻权重 requantize 为 int8 的 build 在 OLMoE 上产生了垃圾输出，
而 Qwen dense 模型不受影响。使用 native 权重时，
fluxcore 对 "The capital of France is" 的 top-5 logits 与一个
独立的 NumPy reference forward（Paris 15.03）以及 llama.cpp 的 greedy
output 一致。OLMoE gating 是 softmax → top-k，**不做** renormalization；
Qwen2/3-MoE 则会 renormalize——两者均按架构处理。Prefill
按层将 token 按 expert 分组，因此每个被选中的 expert 在整个 prompt chunk 中
每层只加载一次。

**R16 repack + fused GEMV。** Native Q4_K/Q6_K kernel 的大部分
指令都花在展开 nibble / 6-bit field 上。因此，常驻 projection 会
在加载时一次性展开为 uint8 code，按 16 rows x
4-column quad 交错（64-byte record），每 16 列带有 fp16 scale/correction：
一条针对 broadcast activation quad 的 `vpdpbusd` 即可 dot
16 行，无需 shuffle。2 线程实测：Q4_K 1024x2048
14.5 -> 35.1 Gweight/s，Q6_K 2048x1024 14.2 -> 40.9，Q6_K output
50304x2048 13.9 -> 30.8。代价是内存：常驻 1.25 bytes/weight
（OLMoE attention+output 为 442.8 MiB，repack 约需 0.5 s），而非
zero-copy mmap——`--no-repack` 可恢复旧路径。Expert 默认保持
zero-copy；可选的 lazy expert repack cache
（`--repack-experts-mb N`，见过 3 次后 admission）确实存在，但实测
end-to-end *更慢*（见下文），因此默认关闭。

**Persistent repacked-expert store（compact layout，sidecar v2）。**
`fluxcore repack <model.gguf>` 一次性转换所有 expert gate/up/down
matrix，并写入 sidecar `<model>.fluxrepack`（atomic
temp+rename；header 携带 source fingerprint——size、mtime、
前 64 KiB 的 FNV-1a64——任何 mismatch/truncation/version
变化都会使其失效并重建；v1 R16 sidecar 会
自动重建）。后续运行会 mmap 该 sidecar，并在相同的 `--expert-cache-mb` residency
budget 下 zero-copy 原地计算 expert；`--no-repack-store` 会忽略它。

v2 layout 保留 16-row interleave，但 code 保持 packed：
Q4_K nibble 将 r/r+8 两行配对在一个 byte 中（0.5 B/weight），scale
为 native granularity（每行每 256 列 d/dmin fp16 + 6-bit sc/mn），
总计 **0.578 B/weight**；Q6_K 将 code 拆为 low-4
nibble + top-2 bits（每 byte pack 4 个），并带 int8 sub-scale，总计
**0.820 B/weight**——两者都 <1 B/weight，且与 GGUF 自身的
expert bytes 相差在约 2% 以内，而 R16 为 1.25 B/weight。Kernel 用 and/shift/insert 展开
nibble（Q6_K hi bits 通过一条 `vpshufb` +
variable shift），并与 R16 完全一样，每条 `vpdpbusd` dot 16 行。
由于这些 kernel 是 bandwidth-bound 的，将 bytes 减半使 compact
在 microbenchmark 中比 R16 *更快*（2 线程，
`fluxcore-bench-compact`）：Q4_K gate 1024x2048 native 16.4 / R16
37.4 / **compact 44.9 Gweight/s**；Q6_K down 2048x1024 14.0 / 42.5 /
**38.3**；Q4_K attn 2048x2048 14.8 / 41.7 / **59.2**；Q6_K output
50304x2048 14.5 / 32.4 / **45.3**。

对于 OLMoE，compact sidecar 为 3,984,662,656 bytes（3.71 GiB，
3072 matrices），而 GGUF 为 3.92 GiB，v1 R16 sidecar 为
7.50 GiB；在这台 VM 上构建它用了 124 s，几乎全部是 disk write
时间。**RAM-fit gate：**当 store 能装入总 RAM 的约 75% 时才使用它
（`--repack-store-force` 可 override）。Compact sidecar
现在能通过这台 7.8 GiB VM 上的 gate（3.71 < 5.85 GiB），而
R16 sidecar 此前被 auto-skip——并且 end-to-end 它是
这里测得的最快配置（见下表）：warm page cache、512 MiB
hot set，decode **~21.4 tok/s**，而同一天 native zero-copy 约为 ~9.9
（historical native median 为 11.05），prefill 约为 ~22 vs ~10，
greedy output byte-identical。Cold-cache 首次运行对两条路径都是
disk-bound 的（decode 约 1 tok/s），并会在重复运行中逐渐 warm up；
表中报告的是 warm plateau，见注释。较早的 v1 R16
sidecar 结果（Colab 52 GiB：decode +46%/+34%；在这台 VM 上强制启用：
0.34 tok/s thrash）保留在表中供参考。Top-k
expert 的 gate+up 和 down projection，以及 q/k/v，均作为 fused
multi-matrix GEMV 运行：一个 OpenMP region，每种 distinct input 只量化一次 activation，
per-thread weight streaming 连续。End-to-end
fused vs sequential 实测持平（median 11.33 vs 11.31 tok/s）；
保留它是为了 shared quantization 和 single fork，`--no-fused`
可禁用。Native Q4_K/Q6_K kernel 也已拓宽到 AVX-512
（每条 `vpdpbusd` 处理 64 列）。

**Speculative decoding**（`--speculative`，任意 temperature）。Draft
token 来自 prompt-lookup（context suffix 最近一次的先前出现位置，
`--spec-ngram` 为 minimum match，`--draft-len K` 为每轮长度）
或 draft model（`--draft <model.gguf>`，要求 tokenizer vocab 完全相同，
并在加载时逐 token 检查）。Target 在一次 batched forward 中验证
`[pending, draft...]`——与 prefill 相同的 GEMM/grouped 路径，扩展为返回每个
position 的 logits——并对 draft 运行标准 rejection sampling（Leviathan
et al.）：设 `p` 为 target distribution，`q`
为 draft distribution，两者都经过相同的 temperature / top-k /
top-p 处理（按此顺序），draft token `x` 以
概率 `min(1, p(x)/q(x))` 被接受；首次 rejection 时，从 residual
`norm(max(0, p - q))` 中采样一个 correction，本轮
结束；如果所有 draft 都被接受，则从最后一个 draft 之后的 `p` 中采样一个 bonus token。
因此，output distribution **恰好**是
相同 sampling parameter 下的 target distribution——不是
近似——对任意 `q` 都成立。`q` 有两种情形：draft model 提供
自身的 distribution，draft 从中抽取；prompt-lookup 是
deterministic proposal，`q` 是 point mass `delta_x`，因此 acceptance
probability 为 `p(x)`，residual 为 `norm(max(0, p - delta_x))`
——同一条 code path，且由同一论证保证精确。由 top-k/top-p truncation 造成的 support
mismatch 由构造方式处理：
`p(x) = 0` 总会被 reject，residual 只会返回满足
`p(x) > q(x)` 的 token。Temperature 0 是 degenerate case
（`p = delta_argmax`）：output 与 plain greedy
decoding 保持 token-identical，已在下文的真实模型上验证。Randomness 来自与
plain sampling 相同的 seeded xorshift64* stream（`--seed`，或
API 中的 `seed`），因此 sampled speculative output 在
fixed seed 下可复现。Lookup miss 时 fallback 到 plain single-token
forward，因此 free-form text 几乎不付出代价。只要启用 speculative decoding，
CLI 和 OpenAI-compatible server 都会在任意 temperature 下运行这条路径；
acceptance 报告在 stderr 上
（CLI）。
**Grouped expert GEMM**（batched MoE forward：prefill 和 speculative
verification；`--no-grouped-gemm` 恢复 per-token reference
path）。路由到同一个 expert 的 token 在
`gguf_gemm_fused` 中构成一个 job：该 expert 的 compact/R16/native 权重
在每个最多 8 个 token 的 tile 中只展开一次，而不是每个 token 一次，
且每个 expert 的 gate+up（然后是 down）加上 batched q/k/v、output
和 logits projection 共享一个 OpenMP parallel region，工作单元为
(job, row-group)。第二点对 verification 最为重要：
在 draft length 为 4 时，每个 expert group 约含 1 个 token，因此
几乎没有 weight reuse 可赢——旧路径反而会为每个 expert、每个 token
fork 一个 parallel region（每层每轮约 100 次 fork）。Per-token 结果与 GEMV kernel
bit-identical
（相同的 quantization、integer dot 和 accumulation order；compact/R16/native
均已 unit-test 为 exact），且 greedy output 在 grouped 与否、
speculative 与否之间均 token-identical。在 aarch64 上，同一个 grouped
entry point 运行 tiled NEON SDOT kernel（<=4-token tile，一个
parallel region，weight record 每个 tile 只展开一次），已在 qemu-aarch64 下
验证与 per-token NEON GEMV bit-identical；尚无 Mac
timing。下文实测（x86）：MoE speculative repetitive text
从小幅 net loss 变为 1.63x，512-token MoE prefill
提升 1.64x。Speculative decoding 仍默认关闭（它只在
draft 被接受时才有收益）。

## 安装

```sh
curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh
fluxcore pull qwen2.5-0.5b
fluxcore run qwen2.5-0.5b -p "用一句话说明什么是光合作用。"
```

`install.sh` 会检测 OS/arch 和 CPU feature（AVX-512 VNNI / AVX2 /
NEON DotProd+I8MM），
从 GitHub Releases 下载 prebuilt binary
（`fluxcore-linux-x86_64` / `fluxcore-macos-arm64`），对其做 smoke test，并
安装到 `~/.local/bin/fluxcore`（可用 `FLUXCORE_INSTALL_DIR` override）。
如果没有 prebuilt binary 能在你的机器上运行，它会 fallback 到从
source 构建（需要 CMake + C++17 compiler）。卸载：
`curl -fsSL https://raw.githubusercontent.com/lxy86/fluxcore/main/install.sh | sh -s -- --uninstall`
（或直接删除 `~/.local/bin/fluxcore`）。

### 平台支持

| 平台 | Kernel | 验证状态 |
|---|---|---|
| Linux x86_64 | AVX-512 VNNI / AVX2 / scalar | 已在 benchmark VM 上实测（下文所有数字） |
| macOS arm64 (Apple Silicon) | NEON DotProd + I8MM | **作者尚未在真实 Mac 硬件上运行。** 已 cross-compile 并链接为 Mach-O arm64（zig cc），kernel correctness 已在 qemu-aarch64 下验证（见下文）；CI（`.github/workflows/ci.yml`，macos-15）在真实 Apple Silicon 上构建 + `ctest` + bench smoke，release workflow 在打包 `fluxcore-macos-arm64` 前运行完整 test suite |
| Linux aarch64 | NEON DotProd（+I8MM if present） / scalar | 已 cross-compile（aarch64-linux-gnu），在 qemu-aarch64 `-cpu max`（DotProd+I8MM）、`-cpu cortex-a76`（仅 DotProd）和 `-cpu cortex-a53`（scalar fallback）下完整运行 `ctest`——仅 correctness；qemu timing 不是性能数字，文中未引用任何此类数字 |
| 其他 | scalar | Link stub；GGUF dequantize fallback |

qemu 下的 NEON correctness：GEMV 和 batched GEMM 与 scalar reference
bit-identical（integer dot exact、accumulation
order 相同），grouped GEMM 对 compact/R16/native layout
与 per-token NEON GEMV bit-identical（shuffled token indices、cross-tile；
`test_moe`），native Q4_K/Q6_K、R16、compact 和 fused GEMV 在与 x86
相同的 tolerance 内与 native path 一致（`test_moe`、
`test_repack_store` 均 green）。在真实硬件上实测之前，
不宣称任何 NEON tok/s 或 Gweight/s 数字。

### 模型

`fluxcore pull <name>` 下载到 `~/.fluxcore/models`
（可用 `FLUXCORE_HOME` override），支持 resumable，并根据
Hugging Face LFS object id 做 SHA-256 验证。`fluxcore list` 显示 registry 和
local file；`run`/`serve`/`info` 接受 registry name 或 `.gguf` path。

| name | model | size | notes |
|---|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5-0.5B-Instruct Q8_0 | 0.63 GiB | dense，quick start |
| `llama3.2-1b` | Llama-3.2-1B-Instruct Q8_0 | 1.23 GiB | dense，Llama-3 chat template |
| `olmoe-1b-7b` | OLMoE-1B-7B-Instruct Q4_K_M | 3.92 GiB | MoE 64 experts，top-8 |
| `muse-glimmer-1.5-30b` | Muse Glimmer 1.5 30B INT4 Q4_K | ~14.6 GiB | dense，仅文本（见下） |
| `qwen3-30b-a3b` | Qwen3-30B-A3B Q4_K_M | 17.3 GiB | MoE 128 experts，top-8；expert 从 disk streaming，可在几 GiB RAM 中运行 |

**Muse Glimmer 1.5**（`muse-glimmer`，52 层、hidden 6656、GQA
32Q/2KV x 128）仅支持纯文本：gated attention 输出、3:1
滑动窗口（2048，RoPE theta 500000）/ 全局 NoPE 注意力、
sandwich post-norm、embedding norm、logit scale + tanh softcap 20。
视觉投影（`mmproj-*.gguf`）与 DFlash-2 drafter **不支持**。它是
29.6B dense 模型，每个 decode token 都要流过全部约 15.7 GB INT4
权重，CPU decode 受内存带宽上限约束。fluxcore 在 RAM 允许时于
加载期把 Q4_K 权重紧凑 repack 常驻（0.578 B/weight，常驻
14.27 GiB，门控为总 RAM 的 75%）并走 row-group VNNI 内核。
2026-12-21 Colab 复验（Xeon 12 vCPU，纯 CPU）实测：2/4/8 线程
prefill 4.31 / 8.47 / 10.70 tok/s，decode 1.17 / 2.13 / 2.41
tok/s；8 线程为同机 llama.cpp prefill（10.43）的 102.6%、
decode（2.27）的 106.1%。chat 输出连贯（self 通道推理）。
如实说明：raw greedy 首句与 llama.cpp 一致后分叉（两者续写均
合理，llama.cpp 循环 France，fluxcore 转 Italy/Spain 等），
不宣称逐字一致。

任何其他具有 supported architecture（`qwen2`、`qwen3`、
`llama`、`muse-glimmer`、`olmoe`、`qwen2moe`、`qwen3moe`）的 GGUF 都可通过 path 运行。

## 快速开始（从 source 构建）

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

`run` 会应用模型的 chat template（ChatML / Llama-3 / OLMoE；
`--raw` 为 plain completion），
将 token streaming 到 stdout，并在 stderr 上报告 prefill/decode tok/s。
Prefill 默认 batched；`--no-batch-prefill` 选择
token-by-token reference path（output bit-identical，慢约 10×）。
默认 thread count 为 2（在 benchmark VM 上实测最佳；small GEMV
加上 shared vCPU 会惩罚更多 thread）——可用 `--threads N` 或
`OMP_NUM_THREADS` override。

## 在你的机器上跑基准 / 检查安装（v0.3.0）

`fluxcore bench` 内置于发布的 binary 中（预构建 tarball 里从来没有
source-only 的 `fluxcore-bench` 微基准），任何安装都能一条命令复现
prefill/decode 数字：

```sh
fluxcore doctor                 # 版本、kernel dispatch、核数/内存、model dir
fluxcore bench qwen2.5-0.5b     # 1 次 warmup + 3 次 greedy 重复，报告中位数
fluxcore bench qwen2.5-0.5b --repeats 5 --max-tokens 128 --threads 4 --json
bench/compare.sh models/qwen2.5-0.5b-instruct-q8_0.gguf 64 3   # + llama.cpp 一侧
```

方法学明说：固定默认 prompt（除非 `--raw`，否则走 chat template）、
greedy decoding 使每次重复做完全相同的工作、1 次 warmup 不计
（page-in/repack）、load 时间单独报告且不计入、报告中位数与
min–max 区间。这是 warm page cache 的数字；`pull` 后第一次运行
可能受磁盘限制。`bench/compare.sh` 在找到 `llama-bench` 时
（`$LLAMA_BENCH`、PATH 或 `/tmp/llama.cpp/build/bin`）会用同一
GGUF/线程数/decode 长度再跑一侧；llama-bench 的 prefill 用的是
同 token 数的合成 token、不是同一 prompt 文本，所以 decode 才是
严格可比的数字。没装 llama.cpp 时脚本只打印 fluxcore 一侧并说明
如何启用对比——不会编造另一侧。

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

Endpoint：`POST /v1/chat/completions`（JSON + SSE）、`GET /v1/models`、
`GET /health`。POSIX socket、thread per connection，generation 在
mutex 后 serialized（一个 model instance）。无 auth——绑定到 localhost（默认），
或将其置于你自己的 proxy 之后。
需要 C++17 编译器和 CMake ≥ 3.16。如找到 OpenMP 则会使用它。
`-march=native` 适用于非 kernel 的 TU（可用 `-DFLUXCORE_NATIVE=OFF`
禁用）；kernel TU 始终使用显式的 per-ISA flag 并进行运行时 dispatch。

## 实测结果

机器：AMD EPYC 9D25（AVX-512 VNNI/BF16、AVX2、FMA），4 个 vCPU，无 GPU，
虚拟磁盘存储。以下所有数字均来自在这台机器上的实际运行。

### GEMV 微基准测试（int8，权重流式读取）

| kernel | 线程 | 4096×4096 (19 MiB) | 1024×1024 (1.2 MiB) |
|---|---|---|---|
| scalar | 1 | 1.30 GB/s | 1.25 GB/s |
| AVX2 | 1 | 12.23 GB/s | 12.65 GB/s |
| **AVX-512 VNNI** | 1 | **13.48 GB/s (22.7 GOPS)** | **13.87 GB/s (23.4 GOPS)** |
| AVX-512 VNNI | 4 | 18.71 GB/s (31.5 GOPS) | 13.89 GB/s |

单线程 VNNI 是**标量 kernel 的约 10 倍**，而且已经接近这台
VM 的有效内存带宽（单流约 13–14 GB/s），这就是为什么
AVX2 与 VNNI 在这里相差不大，以及为什么在 4 个共享 vCPU 上
线程扩展幅度有限且噪声较大。在裸金属上、带宽余量更大时，VNNI kernel
比 AVX2 有大得多的发挥空间（每条指令 64 vs 32 个 MAC）。

### MoE 专家流式加载（合成）

32 层 × 48 个专家，top-6，hidden 1024，intermediate 256；专家 blob
608 KiB；缓存可容纳 25% 的专家（384 个 slot，228 MiB）。Router：Zipf
流行度 + 持久的 topic 状态（时间/层局部性），固定 seed。
300 个 warmup token（predictor 训练）之后 24 个 bench token。所有配置
使用完全相同的路由序列。

| 配置 | tok/s | 命中率 | demand 读取 | prefetch 读取 | 总读取 |
|---|---|---|---|---|---|
| (a) scalar，无缓存 | 3.77 | 0% | 2868.9 MB | — | 2868.9 MB |
| (b) VNNI + LRU | **5.76** | 80.2% | 568.4 MB | — | 568.4 MB |
| (c) VNNI + LRU + prefetch (k=3) | 4.55 | 82.6% | 499.9 MB | 123.3 MB | 623.2 MB |

请如实解读这张表：

- 缓存是最大的收益来源：存储流量减少 5 倍，即便这一工作负载
  受存储限制，tok/s 仍比无缓存的标量基线高 1.5 倍。
- **Prefetch 在这台机器上没有回本。** 它提高了命中率
  （80.2% → 82.6%，k=3 时 precision 为 57.7%），但总读取字节数增加了，
  tok/s 下降约 20%：虚拟磁盘的带宽已经饱和，因此浪费的
  prefetch 读取所付出的代价超过了隐藏延迟所节省的。Prefetch 是
  一种隐藏延迟的工具；它需要带宽余量（一块真正的 NVMe SSD）才能胜出。
  `--prefetch-k` 可调节 precision/浪费之间的权衡（k=2：77% precision；
  k=8：37%）。
- 这台 VM 的运行间方差很大（配置 (b) 在多次运行中观测到 4.98–6.84
  tok/s；VM 之外宿主侧的缓存即便在 `O_DIRECT` + `posix_fadvise(DONTNEED)`
  之下也能抬高存储速度）。请将 tok/s 视为 ±20%，命中率和字节数则视为精确值。

### 真实模型：Qwen2.5-0.5B-Instruct Q8_0

同一台机器，2 线程，greedy decoding，ChatML prompt
（"Write a short paragraph about the history of the steam engine."，
31 个 prompt token，生成 64 个）。fluxcore 的数字是 2026-12-19
7 次运行（batched）/ 5 次运行（逐 token）的中位数；VM 的运行间噪声
很大（batched prefill 在 249–319 tok/s 之间）。llama.cpp 那一行是
此前在同一台机器上的测量（生成 107 个 token），未重新运行——
llama.cpp 在这里已不再安装。

| 引擎 | prefill | decode |
|---|---|---|
| **fluxcore（batched prefill）** | **271.8 tok/s** | **25.5 tok/s** |
| fluxcore（`--no-batch-prefill`） | 26.3 tok/s | 25.1 tok/s |
| llama.cpp（同一 GGUF，`-t 2 -tb 2`，此前） | 117.8 tok/s | 27.6 tok/s |

在这台机器上，batched prefill 约为逐 token 路径的 10.3 倍、约为此前
llama.cpp prefill 的 2.3 倍，且 logits 与 greedy
输出逐比特相同；decode 不变（约为此前 llama.cpp decode 的 92%）。
更长的 prompt（159 个 token）测得 batched 与逐 token 分别为
224.7 与 25.4 tok/s，输出同样相同。fluxcore decode 的线程扩展
实测：1 线程 20.7 tok/s，2 线程 26.0，4 线程 11.9——
小 GEMV 上的 OpenMP 同步加上共享 vCPU 竞争；因此
默认值为 2。模型加载（mmap + 转换为 int8 block + tokenizer）
热时约 1.4–4 s，冷时长达约 7–10 s，主要耗时在虚拟磁盘存储上
644 MB 文件的 page-in。llama.cpp 在这里 4 线程时也会变慢
（decode 19.0 tok/s），证实了共享 vCPU 的影响。

示例输出（temperature 0.7，seed 42），prompt
"用一句话介绍你自己，并解释什么是导波检测。"：

> 我是一个AI语言模型，可以回答各种问题，提供各种信息。导波检测是通过检测电子设备的导波来判断其是否存在故障的一种检测技术。

### 真实模型：Llama-3.2-1B-Instruct Q8_0

`bartowski/Llama-3.2-1B-Instruct-GGUF`，1,321,083,008 字节，通过
`fluxcore pull llama3.2-1b` 拉取（SHA-256 已验证）。Llama arch 运行原生
权重配 fp32 activation（与 MoE 一样；int8 activation 量化
会使它退化），带 `rope_freqs` factor 的交错 RoPE pair，以及
Llama-3 chat template。同一台 VM，2 线程，greedy，32 个 prompt token，
生成 64 个，2026-12-20（本次运行期间有一个大模型下载在竞争
磁盘/CPU，因此请将其视为下限）：

| prefill | decode |
|---|---|
| 5.93 tok/s | 7.62 tok/s |

原生 dense 的 prefill 是逐 token 的（尚无 batched GEMM），
Q8_0 decode 运行 VNNI `q8_row` kernel。输出（temp 0）："The sky
appears blue because of a phenomenon called Rayleigh scattering, in
which shorter wavelengths of light, such as blue and violet, are
scattered more than longer wavelengths..."

### 真实 MoE 模型：OLMoE-1B-7B-Instruct Q4_K_M

模型：`allenai/OLMoE-1B-7B-0924-Instruct-GGUF`，
`olmoe-1b-7b-0924-instruct-q4_k_m.gguf`，4,213,512,672 字节。16 层，
hidden 2048，64 个专家/层，top-8，expert_ff 1024（7B 中约 1B active）。
同一台 VM，2 线程，greedy，chat prompt "Explain in two sentences why
the sky is blue."（23 个 prompt token，生成 64 个），2026-12-20
3 次运行的中位数。llama.cpp 是同日的源码构建（`llama-bench -p 23
-n 64 -t 2 -r 3`，pp23/tg64）。全程存在共享 vCPU 噪声。

| 引擎 / 配置 | prefill | decode | hot-set 命中率 | 备注 |
|---|---|---|---|---|
| **fluxcore compact sidecar v2（默认），512 MiB hot set** | **~22 tok/s** | **~21.4 tok/s** | 30.5% | 热 page-cache 平台期（6 次运行中的第 5-6 次；冷的首次运行 decode 1.08 tok/s，预热 3.0 -> 3.7 -> 10.1 -> 21.8）；3.71 GiB sidecar 在这台 VM 上通过 RAM-fit gate；greedy 输出与原生逐字节相同 |
| fluxcore compact sidecar v2，1024 MiB hot set（默认预算） | ~18.8 tok/s | ~21.4 tok/s | 44.3% | 热平台期，同一 session |
| fluxcore 原生 zero-copy 专家，512 MiB hot set（同日） | ~9.9 tok/s | ~9.9 tok/s | 30.5% | 4 次运行后的热平台期（冷的首次运行 decode 1.21 tok/s）；`--no-repack-store` |
| fluxcore R16 repack 常驻 + 原生专家（此前的默认），512 MiB hot set | 10.23 tok/s | 11.05 tok/s | 30.5% | 峰值 RSS 4.20 GiB；+442.8 MiB repack 常驻，约 0.5 s 加载时 repack |
| fluxcore 加宽 kernel + fused，`--no-repack` | 9.79 tok/s | 9.55 tok/s | 30.5% | 峰值 RSS 3.76 GiB，完全 zero-copy |
| fluxcore zero-copy，512 MiB hot set（此前） | 8.46 tok/s | 7.93 tok/s | 30.5% | 峰值 RSS 3.86 GiB（含 mmap page cache） |
| fluxcore zero-copy，512 MiB strict（`--expert-strict`） | 7.90 tok/s | 5.95 tok/s | 30.5% | 硬 page-cache 预算，更多重读 |
| fluxcore arena 缓存，512 MiB（此前的设计） | 7.37 tok/s | 6.88 tok/s | 29.1% | 24.5 GiB 拷贝 / 87 tok |
| llama.cpp（mmap，page-cache 常驻） | 33.06 ± 0.80 tok/s | 23.04 ± 0.69 tok/s | — | 2026-12-20 重新测量，`llama-bench -p 23 -n 64 -t 2 -r 3` |
| fluxcore 持久化 repack store v1 R16，强制（`--repack-store-force`，4096 MiB hot set） | 0.47 tok/s | 0.34 tok/s | 48.1% | **在这台 VM 上的负面结果**：7.50 GiB sidecar > RAM，page-cache thrash；生成 16 个 token，greedy 前缀与原生相同。已被上面的 compact v2 取代 |

同一模型在大内存机器上（Colab，52 GiB RAM，Xeon
@2.20 GHz，12 vCPU，AVX512-VNNI；prompt "Explain why the sky is
blue."，20 个 prompt token，生成 64 个，greedy；2026-12-20）。
7.50 GiB sidecar 在那里能装进 RAM，因此 store 会自动启用：

| 配置 | 线程 | prefill | decode |
|---|---|---|---|
| 原生 zero-copy 专家（`--no-repack-store`） | 2 | 10.75 tok/s | 9.52 tok/s |
| **持久化 repack store（默认）** | 2 | **16.66 tok/s** | **13.93 tok/s (+46%)** |
| 原生 zero-copy 专家（`--no-repack-store`） | 8 | 19.86 tok/s | 17.74 tok/s |
| **持久化 repack store（默认）** | 8 | **25.48 tok/s** | **23.84 tok/s (+34%)** |

热缓存重跑在噪声范围内一致（13.79 / 23.53 tok/s）；
全部六次运行产生了逐字节相同的 greedy 输出；sidecar 构建
在那块磁盘上耗时 22 s，而上面的 VM 上为 142 s；ctest 5/5。

Greedy 输出在 zero-copy、`--no-repack`、
默认 repack 和 `--repack-experts-mb` 配置之间逐字节相同（fp16
repack scale 在本次运行中没有翻转任何 greedy token；kernel 层
与原生相比在输出投影上的最大差约 2e-4）。
热缓存的磁盘读取很小（每次运行数十 MiB，以 `ru_inblock` 计）；
在这台 8 GB VM 上模型大体驻留在 page cache 中。

如实解读：

- **Compact sidecar 在这台 VM 上弥合了与 llama.cpp 的大部分差距**：
  热缓存 decode 约 21.4 vs llama.cpp 23.04 tok/s（同日原生
  fluxcore 约 9.9，历史中位数 11.05）。从 6.88
  （arena）-> 7.93（zero-copy）-> 9.55（AVX-512 宽度的原生 kernel +
  fused 调度）-> 11.05（R16 常驻 repack）-> 约 21.4 tok/s
  （compact 专家 sidecar）的进展主要来自专家 kernel：compact
  专家运行在 38-59 Gweight/s，而原生约 14，且字节数与 GGUF 相当，
  因此 sidecar 在 7.8 GiB VM 上能保持 page-cache 常驻。注意：
  这些是多次运行后的热平台期；在这块慢速虚拟磁盘上，两种路径的冷缓存 decode
  都约 1 tok/s，且切换配置会驱逐另一条路径的 page。惰性专家 repacking
  并不能在短生成中解决这一点：`--repack-experts-mb 2048` 测得
  decode 3.37 tok/s，因为在内存压力下 repack 约 273 个专家耗时约 13 s
  （1.25 B/weight 时 7.5 MiB/专家，每个 token 128 个专家的工作集
  会 thrash 任何负担得起的缓存；3788 次命中 vs
  4276 次未命中）。它在长时间运行的 serving 中可能回本；默认关闭。
  常驻预算仍然是这一设计的要点——为装不下的模型提供
  有界且有保证的 RAM。Compact sidecar
  大小与 GGUF 相当，因此只要模型本身大致能装下，RAM-fit gate 现在
  就能通过；当装不下时（这里的 Qwen3-30B），gate
  会自动回退到原生专家。
- **Strict 模式以速度换取硬预算**：5.95 vs 7.93 tok/s，
  因为 `MADV_DONTNEED` 丢弃了 kernel 本会保留的 page。
  仅当 page-cache 上界比速度更重要时才使用它。
- OLMoE top-8 路由在 512 MiB（1024 个专家中的 131 个）时的命中率
  只有 29%——远不如合成 Zipf router 那么局部（80%）。真实
  router 的局部性是专家流式加载的难点。
- Markov prefetch（`--prefetch 4`，生成 32 个）：命中率 21.2%，
  prefetch 读取 5.8 GiB，其中 935/1497 有用，decode 5.76 tok/s vs
  不使用时约 6.9——在这块带宽饱和的虚拟磁盘上再次更慢，
  因此默认关闭。
- 输出（temp 0）："The sky appears blue due to a phenomenon called
  Rayleigh scattering, which occurs when sunlight enters Earth's
  atmosphere and is scattered in all directions by the molecules and
  particles present. Blue light, with its shorter wavelength, is more
  likely to be scattered in all directions, making the sky appear blue
  from all angles." 中文 prompt 同样连贯：
  "天空是蓝色的主要原因是由于大气中的空气蒙蔽了大部分光线，只有一部分光线
  能够穿过大气层…"（这是 OLMoE 的中文质量问题，不是 tokenizer 问题）。
  `serve` + `/v1/chat/completions` 已在这个模型上验证
  （"The capital of France is Paris."）。

### 真实 MoE 模型：Qwen3-30B-A3B Q4_K_M

模型：`Qwen/Qwen3-30B-A3B-GGUF`，`Qwen3-30B-A3B-Q4_K_M.gguf`，
18,556,685,824 字节，SHA-256 已验证
（`0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5`）。
48 层，hidden 2048，128 个专家/层，top-8，expert_ff 768
（30B 中约 3B active）。同一台 VM（7 GiB RAM），2 线程，greedy，chat
prompt "Explain why the sky is blue in two sentences."（30 个 prompt
token，生成 64 个），512 MiB 专家 hot set，2026-12-20：

| prefill | decode | hot-set 命中 | demand 读取 |
|---|---|---|---|
| 0.218 tok/s | 0.175 tok/s | 0% | 74,622 MiB / 94 tok |

输出连贯（Qwen3 thinking trace："Okay, the user wants an
explanation of why the sky is blue in two sentences. Let me start by
recalling the basic science behind it..."），而且这个 17.3 GiB 模型
通过专家流式加载在 7 GiB RAM 中运行——但请如实看待速度：
每个 token 的工作集是 384 个专家（约 1.1 GiB），而 hot set 只有
175 个专家，因此 LRU 命中率约 0%，每个 token 都要从这台 VM 的慢速虚拟磁盘
流式读取约 0.8 GiB。这是一个正确性 / 硬 RAM 上限
结果，而不是速度结果；在快速 NVMe 上，或有 RAM 容纳多 GiB
hot set 时（或使用 compact repack sidecar——这里估计为 16.70 GiB，
在 7.81 GiB RAM 上仍被 RAM-fit gate 自动关掉，已在
日志中验证；在这块磁盘上构建它并未完成），它应该
快得多，但这并未在这台机器上测量。在这台 7 GiB VM 上将 hot set 提高到 4096 MiB
更糟（与 1.45 GiB
repack 常驻权重发生 page-cache thrash；16 个 token 在 600 s 内没有完成）。


### Speculative decoding（除注明外均为 prompt-lookup）

同一台 VM（EPYC，2 线程），生成 64 个 token，warm-up 后
3 次交错运行的中位数；每一行的输出都与普通
greedy 逐 token 相同。宿主负载噪声为几个百分点。

| 模型 / prompt | 普通 decode | speculative | 加速比 | draft 接受率 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B，重复列表（raw） | 25.6 tok/s | **69.5 tok/s** | **2.71x** | 51/51 (100%) |
| Qwen2.5-0.5B，重复，`--draft-len 8` | 26.5 tok/s | **115.0 tok/s** | **4.34x** | 56/56 (100%) |
| Qwen2.5-0.5B，代码生成（chat） | 25.6 tok/s | 24.6 tok/s | 0.96x | 0/4（lookup 很少命中） |
| OLMoE-1B-7B，自由形式（chat） | 19.6 tok/s | 19.6 tok/s | 1.00x | 0 drafted |
| OLMoE-1B-7B，重复列表（raw） | 23.5 tok/s | **38.3 tok/s** | **1.63x** | 51/51 (100%) |
| Qwen2.5-0.5B，self-draft（`--draft` 同一模型） | ~25.6 tok/s | 17.8 tok/s | 0.70x | 51/51 (100%) |

解读：prompt-lookup 恰好在输出重复上下文的地方
（列表、代码样板、结构化文本）带来大幅收益，而在其他地方
凭借无命中回退几乎免费。OLMoE 那几行是
grouped expert GEMM（见上）之后的结果：同样的重复 prompt
在此之前测得 22.4 普通 / 20.2 speculative（0.90x），而
`--no-grouped-gemm` 路径在同样的交错运行中仍测得 speculative 约 23.5
——收益来自 grouped 验证路径，
而非接受率（这里为 100%）。自由形式的 OLMoE 没有 draft 可验证，
保持不变（约 1.00x；绝对数字随 page-cache
状态变化，因此低于重复行）。Grouped GEMM 也
加速普通 MoE prefill：512-token prompt 中位数
25.2 -> 41.3 tok/s（1.64x），短 prompt prefill 约 26 -> 约 44 tok/s，普通 decode
不变（23.4 vs 23.5 tok/s 中位数，在噪声内）。
Draft-model 模式已验证正确性（在修复完全接受时 draft KV
记账后 self-draft 接受率为
100%；tokenizer 不匹配是加载时错误），但一个与
target 同样昂贵的 draft 显然会输——它需要一个真正更便宜的同 vocab
draft（例如用 Qwen2.5-0.5B 为 Qwen3-30B-A3B 做 draft，其接受率
和速度无法在这台 7 GiB VM 上测量：那里普通 Qwen3-30B
decode 冷时受磁盘限制，约 0.2 tok/s）。因此 speculative
decoding 默认关闭；为重复/结构化的
dense 工作负载启用它。

采样 decoding（temperature 0.7，top-p 0.9，seed 42，prompt-lookup，
同一台 VM，2 线程，热 page cache，交错运行，中位数；
Qwen 生成 96 个 token，5 次中位数，OLMoE 64 个 token，3 次中位数）。
接受现在是概率性的——lookup draft 以
概率 `p(x)` 被接受——因此它跟踪续写的可预测程度，
加速比也完全如 greedy 情形那样跟随接受率。
自由文本很少 draft，代价约等于零（在普通运行的
噪声内）；无命中回退使之保持如此。

| 模型 / prompt | 普通 decode | speculative | 加速比 | draft 接受率 |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B，重复列表（raw） | 25.4 tok/s | **57.7 tok/s** | **2.28x** | 69/69 (100%) |
| Qwen2.5-0.5B，自由形式（chat） | 24.1 tok/s | 23.5 tok/s | 0.98x | 3/24 (12%) |
| OLMoE-1B-7B，重复列表（raw） | 22.7 tok/s | **37.9 tok/s** | **1.67x** | 48/49 (98%) |
| OLMoE-1B-7B，自由形式（chat） | 21.0 tok/s | 20.7 tok/s | 0.99x | 0 drafted |

采样路径的正确性在合成
分布上做了单元测试（`test_speculative`）：在 200k 次固定 seed 抽样中，
经验输出分布在每个 bin 上与 target `p` 的差异在 0.01
以内（约 9 sigma），涵盖一般 draft `q`、`q` 的 support
严格位于 `p` 之内和严格位于其外（top-k/top-p 不匹配），
以及 prompt-lookup 的 point-mass `q`，包括 point mass
位于 `p` 的 support 之外。在真实模型上，temperature 0.7 的 speculative
输出在固定 seed 下可复现（prompt-lookup 和
self-draft，其中 `q = p` 且接受率为 100%，正如其应当的那样），
greedy 输出仍与普通 decoding 逐 token 相同。一个
有实测后果的实现说明：构建 `p`/`q`
需要在每个验证位置上对 vocab 做 top-512 选择；对 151936 个
（logit, id）pair 做 `nth_element` 耗时 4.4
ms/call，并将 Qwen 重复情形的加速比封顶在 1.96x，因此
选择改为有界 min-heap 扫描（0.41 ms/call，在边界并列范围内
候选集相同），这也加速了普通采样。

### 基准测试的局限性

上面的合成流式 bench 使用合成权重和 router——
它测量 kernel + cache + prefetch 机制；OLMoE 和
Qwen3-30B-A3B 两节是真实模型的对应部分。Qwen2-MoE
共享同一代码路径（router、带 sigmoid gate 的 shared expert），
但尚未对真实的 Qwen2-MoE GGUF 运行过。

## 路线图

- [x] GGUF 加载（F32/F16/BF16/Q8_0/Q4_K/Q6_K/Q4_0/Q5_0）
- [x] 真实模型 runner：Qwen2/Qwen3/Llama dense、KV cache、sampling、BPE、chat template
- [x] 一行安装（`install.sh`，通过 GitHub Actions 的预构建 linux-x86_64/macos-arm64，源码回退）+ 带 SHA-256 验证的 `fluxcore pull/list` 模型 registry
- [x] OpenAI 兼容 HTTP API（JSON + SSE）
- [x] Batched prefill（GEMM 路径，与逐 token 逐比特相同）
- [x] 在专家流式加载层上的真实 MoE 模型 runner（OLMoE 和
      Qwen3-30B-A3B 已在真实 GGUF 上验证；Qwen2-MoE 代码路径含
      shared expert，尚未在真实 GGUF 上运行）
- [x] 从 mmap 进行 zero-copy 专家计算 + madvise 限定的常驻
      （默认 soft hot set；`--expert-strict` 硬 page-cache 预算）
- [x] 用于常驻权重的 R16 repack kernel（Q4_K/Q6_K）+ fused
      多专家 GEMV（decode 7.93 -> 11.05 tok/s；与 llama.cpp 剩余约 2.1x
      的差距主要是 zero-copy 原生专家计算）
- [x] 持久化 repack 专家 store（`fluxcore repack`，sidecar
      mmap，fingerprint 验证，RAM-fit gate）——v1 R16 在 Colab
      52 GiB RAM 上端到端：decode +46%（2 线程）/ +34%（8
      线程）；在 7.8 GiB VM 上 gate 自动跳过了它
- [x] Compact repack 布局（<1 B/weight：Q4_K 0.578，Q6_K 0.820）
      作为 sidecar v2 默认——kernel 38-59 Gweight/s（比
      R16 更快，受带宽限制），OLMoE sidecar 3.71 GiB 在
      7.8 GiB VM 上通过 RAM-fit gate，热 decode 约 21.4 tok/s vs
      同日原生约 9.9（llama.cpp 23.04）
- [ ] Prefetch 策略 v2：confidence-gated、bandwidth-aware（存储
      饱和时禁用）、两层 lookahead
- [x] ARM NEON kernel（DotProd GEMV/native/R16/compact/fused +
      I8MM `smmla` prefill tile，运行时检测）——qemu 验证
      正确性，macos-15 CI；真实 Mac 性能数字待测
- [ ] 在同一专家流式加载层之下的 Metal 和 CUDA backend
- [ ] 替代 OpenMP 行并行的 NUMA-aware 线程池
- [x] Speculative decoding（prompt-lookup + draft-model，batched
      验证；greedy 输出逐 token 相同，采样输出
      通过 rejection sampling 精确；dense 重复工作负载
      greedy 2.7-4.3x，MoE 重复在 grouped GEMM 后 1.63x）
- [x] 用于 batched MoE forward 的 grouped expert GEMM（prefill +
      speculative 验证共享一个并行区域；专家
      权重每个 token tile 展开一次——<=8 个 token x86 VNNI，
      <=4 个 token NEON SDOT；逐 token 逐比特相同；OLMoE
      512-token prefill 在 x86 上 25.2 -> 41.3 tok/s）
- [x] 用于 Apple Silicon 的 tiled NEON grouped GEMM（sdot token tile）
      ——qemu 验证逐比特相同；真实 Mac 计时待测
- [x] Rejection sampling，使 speculative decoding 能在
      temperature > 0 时工作（精确的 target 分布；prompt-lookup 是
      point-mass-q 情形，draft model 在同一
      temperature/top-k/top-p 下使用自己的 q）
- [x] 内置 `fluxcore bench`（warmup + 重复、中位数、`--json`）+
      `fluxcore doctor` + `bench/compare.sh` 一条命令对比 llama.cpp
      （v0.3.0）；版本号由 CMake 单源管理
- [ ] Grammar-constrained sampling、Anthropic API

## 许可证

MIT。见 [LICENSE](LICENSE)。
