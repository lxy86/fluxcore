// Batched-prefill equivalence:
//  1. quantize_activation_batch produces byte-identical q/scales to
//     per-row quantize_activation (including the magic-rounding path).
//  2. gemm (every available kernel) matches per-token gemv: integer dots
//     are exact, so only float scale-accumulation order may differ.
//  3. If a model path is given as argv[1]: batched vs token-by-token
//     prefill logits (max diff, argmax) and greedy generation agreement.
//     ctest runs without a model, so part 3 is opt-in.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "fluxcore/chat.h"
#include "fluxcore/gemv.h"
#include "fluxcore/model.h"

using namespace fluxcore;

static int failures = 0;
#define CHECK(cond, ...)                                   \
  do {                                                     \
    if (!(cond)) {                                         \
      std::printf("::error::FAIL %s:%d: ", __FILE__, __LINE__);     \
      std::printf(__VA_ARGS__);                            \
      std::printf("\n");                                   \
      failures++;                                          \
    }                                                      \
  } while (0)

static void run_case(int rows, int cols, int T, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> W((size_t)rows * cols), X((size_t)T * cols);
  for (auto& v : W) v = nd(rng);
  for (auto& v : X) v = nd(rng);
  W[0] = 8.f;                    // outliers exercise per-block scales
  if (T > 1) X[cols + cols / 2] = -6.f;
  X[0] = 0.f;                    // exact-zero / tie-ish values
  if (cols > 1) X[1] = 1e-9f;

  QuantizedMatrix qm = quantize_matrix(W.data(), rows, cols);
  QuantizedActivationBatch qb;
  quantize_activation_batch(X.data(), T, cols, cols, qb);

  // 1. Batch quantization == per-row quantization, byte for byte.
  const int nb = cols / kBlock;
  for (int t = 0; t < T; ++t) {
    QuantizedActivation qa;
    quantize_activation(X.data() + (size_t)t * cols, cols, qa);
    CHECK(std::memcmp(qb.q.data() + (size_t)t * cols, qa.q.data(), cols) == 0,
          "batch q differs from per-row q (T=%d t=%d)", T, t);
    CHECK(std::memcmp(qb.scales.data() + (size_t)t * nb, qa.scales.data(),
                      nb * sizeof(float)) == 0,
          "batch scales differ from per-row scales (T=%d t=%d)", T, t);
  }

  // 2. GEMM vs per-token GEMV (scalar reference).
  std::vector<float> y_ref((size_t)T * rows), y((size_t)T * rows);
  for (int t = 0; t < T; ++t) {
    QuantizedActivation qa;
    quantize_activation(X.data() + (size_t)t * cols, cols, qa);
    gemv(qm.view(), qa, y_ref.data() + (size_t)t * rows, Kernel::Scalar);
  }
  auto check_kernel = [&](Kernel k) {
    std::fill(y.begin(), y.end(), -12345.f);
    gemm(qm.view(), qb, y.data(), rows, k);
    double max_rel = 0, max_abs = 0;
    for (size_t i = 0; i < y.size(); ++i) {
      double denom = std::max(1.0, (double)std::fabs(y_ref[i]));
      max_rel = std::max(max_rel, std::fabs(y[i] - y_ref[i]) / denom);
      max_abs = std::max(max_abs, (double)std::fabs(y[i] - y_ref[i]));
    }
    // Same-kernel GEMV reference: the GEMM accumulation mirrors the GEMV
    // kernel's, so this is expected to be bit-identical (bitdiff=0) with
    // the reference compiler; reported, not asserted, since another
    // compiler may contract the GEMV expression differently.
    std::vector<float> y_same((size_t)T * rows);
    for (int t = 0; t < T; ++t) {
      QuantizedActivation qa;
      quantize_activation(X.data() + (size_t)t * cols, cols, qa);
      gemv(qm.view(), qa, y_same.data() + (size_t)t * rows, k);
    }
    size_t bitdiff = 0;
    for (size_t i = 0; i < y.size(); ++i)
      if (std::memcmp(&y[i], &y_same[i], sizeof(float)) != 0) ++bitdiff;
    std::printf("  gemm %-12s rows=%d cols=%d T=%d max_rel=%.2e max_abs=%.2e "
                "bitdiff_vs_same_kernel=%zu/%zu\n",
                kernel_name(k), rows, cols, T, max_rel, max_abs, bitdiff,
                y.size());
    CHECK(max_rel < 1e-4, "gemm %s deviates from gemv: %g", kernel_name(k),
          max_rel);
  };
  check_kernel(Kernel::Scalar);
  if (cpu_has_avx2()) check_kernel(Kernel::AVX2);
  if (cpu_has_vnni()) check_kernel(Kernel::VNNI);
  if (cpu_has_neon()) check_kernel(Kernel::NEON);
}

static void model_case(const std::string& path) {
  Model model;
  std::string err;
  if (!model.load(path, err)) {
    std::printf("::error::FAIL model load: %s\n", err.c_str());
    failures++;
    return;
  }
  const std::string prompt =
      build_chatml({{"user", "Write a short paragraph about the history of "
                             "the steam engine."}});
  auto ids = model.tokenizer().encode(prompt);
  std::printf("  model %s, prompt %zu tokens\n", model.name().c_str(),
              ids.size());
  auto logits_ref = model.prompt_logits(ids, /*batched=*/false);
  auto logits_b = model.prompt_logits(ids, /*batched=*/true);
  double max_abs = 0, num = 0, den = 0;
  int arg_ref = 0, arg_b = 0;
  for (size_t i = 0; i < logits_ref.size(); ++i) {
    max_abs = std::max(max_abs, (double)std::fabs(logits_b[i] - logits_ref[i]));
    num += (double)(logits_b[i] - logits_ref[i]) * (logits_b[i] - logits_ref[i]);
    den += (double)logits_ref[i] * logits_ref[i];
    if (logits_ref[i] > logits_ref[arg_ref]) arg_ref = (int)i;
    if (logits_b[i] > logits_b[arg_b]) arg_b = (int)i;
  }
  // Top-2 margin in the reference: how close greedy was to flipping.
  float top1 = -1e30f, top2 = -1e30f;
  for (float v : logits_ref) {
    if (v > top1) { top2 = top1; top1 = v; }
    else if (v > top2) top2 = v;
  }
  std::printf("  logits: max_abs_diff=%.3e rel_l2=%.3e argmax %d vs %d "
              "top1-top2 margin=%.4f\n",
              max_abs, std::sqrt(num / den), arg_ref, arg_b, top1 - top2);
  CHECK(arg_ref == arg_b, "batched prefill argmax differs");
  CHECK(max_abs < 0.05, "batched prefill logits diff too large: %g", max_abs);

  // Greedy generation agreement (64 tokens, both paths).
  GenParams p;
  p.max_tokens = 64;
  p.temperature = 0.f;
  p.batched_prefill = false;
  GenResult r_ref = model.generate(ids, p);
  p.batched_prefill = true;
  GenResult r_b = model.generate(ids, p);
  size_t common = 0;
  while (common < r_ref.output_ids.size() && common < r_b.output_ids.size() &&
         r_ref.output_ids[common] == r_b.output_ids[common])
    ++common;
  std::printf("  greedy 64 tok: %zu/%zu identical prefix, prefill %.1f vs "
              "%.1f tok/s, decode %.1f vs %.1f tok/s\n",
              common, r_ref.output_ids.size(),
              ids.size() / r_ref.prefill_s, ids.size() / r_b.prefill_s,
              r_ref.output_ids.size() / r_ref.decode_s,
              r_b.output_ids.size() / r_b.decode_s);
  // A flip is only acceptable as a near-tie: require a long common prefix
  // (the logits check above bounds the actual numeric divergence).
  CHECK(common >= 16, "greedy outputs diverge too early: %zu", common);
}

int main(int argc, char** argv) {
  std::printf("::notice::cpu: avx2=%d vnni=%d neon=%d i8mm=%d best=%s\n", cpu_has_avx2(), cpu_has_vnni(), cpu_has_neon(), cpu_has_neon_i8mm(),
              kernel_name(best_kernel()));
  // Shapes mirror Qwen2.5-0.5B projections (hidden 896, ff 4864, kv 128)
  // plus edge cases: T around the 16-token VNNI group boundary, odd rows,
  // cols not a multiple of 64.
  run_case(896, 896, 31, 11);
  run_case(128, 896, 31, 12);
  run_case(4864, 896, 17, 13);
  run_case(896, 4864, 16, 14);
  run_case(130, 512, 15, 15);
  run_case(64, 96, 33, 16);
  run_case(256, 1024, 1, 17);
  run_case(256, 1024, 64, 18);
  run_case(37, 32, 5, 19);
  if (argc > 1) model_case(argv[1]);
  if (failures) {
    std::printf("::error::%d FAILURES\n", failures);
    return 1;
  }
  std::printf("all tests passed\n");
  return 0;
}
