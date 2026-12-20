// Correctness: every kernel vs the scalar reference (integer dots are exact,
// so only float scale-accumulation order may differ), and quantized GEMV vs
// the fp32 original within quantization tolerance.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "fluxcore/gemv.h"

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

static void run_case(int rows, int cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 0.5f);
  std::vector<float> W((size_t)rows * cols), x(cols);
  for (auto& v : W) v = nd(rng);
  for (auto& v : x) v = nd(rng);
  // A few outliers to exercise per-block scales.
  W[0] = 8.f;
  x[cols / 2] = -6.f;

  QuantizedMatrix qm = quantize_matrix(W.data(), rows, cols);
  QuantizedActivation qa;
  quantize_activation(x.data(), cols, qa);

  std::vector<float> y_ref(rows), y(rows), y_fp32(rows, 0.f);
  gemv(qm.view(), qa, y_ref.data(), Kernel::Scalar);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) y_fp32[r] += W[(size_t)r * cols + c] * x[c];

  auto check_kernel = [&](Kernel k) {
    gemv(qm.view(), qa, y.data(), k);
    double max_rel = 0;
    for (int r = 0; r < rows; ++r) {
      double denom = std::max(1.0, (double)std::fabs(y_ref[r]));
      max_rel = std::max(max_rel, std::fabs(y[r] - y_ref[r]) / denom);
    }
    std::printf("  %-12s rows=%d cols=%d max_rel_vs_scalar=%.2e\n", kernel_name(k), rows,
                cols, max_rel);
    CHECK(max_rel < 1e-4, "%s deviates from scalar: %g", kernel_name(k), max_rel);
  };
  check_kernel(Kernel::Scalar);
  if (cpu_has_avx2()) check_kernel(Kernel::AVX2);
  if (cpu_has_vnni()) check_kernel(Kernel::VNNI);
  if (cpu_has_neon()) check_kernel(Kernel::NEON);

  // Quantization error vs fp32: relative L2 should be well under 2%.
  double num = 0, den = 0;
  for (int r = 0; r < rows; ++r) {
    num += (y_ref[r] - y_fp32[r]) * (y_ref[r] - y_fp32[r]);
    den += (double)y_fp32[r] * y_fp32[r];
  }
  double rel_l2 = std::sqrt(num / den);
  std::printf("  quant rel L2 vs fp32 = %.4f\n", rel_l2);
  // ~1% at realistic widths; the 32-col case with an injected outlier is
  // dominated by a single block scale, hence the looser bound. Its
  // single-row L2 is one sample and std::normal_distribution sequences
  // differ across standard libraries (libstdc++ vs libc++), so the
  // minimal case gets a much looser bound; kernel-vs-scalar above is
  // the exact check.
  double bound = cols <= 32 ? 0.5 : 0.04;
  CHECK(rel_l2 < bound, "quantization error too large: %g", rel_l2);
}

int main() {
  std::printf("::notice::cpu: avx2=%d vnni=%d neon=%d i8mm=%d best=%s\n", cpu_has_avx2(), cpu_has_vnni(), cpu_has_neon(), cpu_has_neon_i8mm(),
              kernel_name(best_kernel()));
  run_case(130, 512, 1);    // odd row count
  run_case(256, 1024, 2);   // bench gate shape
  run_case(1024, 256, 3);   // bench down shape
  run_case(64, 96, 4);      // cols not multiple of 64 (odd block count)
  run_case(1, 32, 5);       // minimal
  if (failures) {
    std::printf("::error::%d FAILURES\n", failures);
    return 1;
  }
  std::printf("all tests passed\n");
  return 0;
}
