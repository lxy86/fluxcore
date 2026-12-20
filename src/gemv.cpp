#include "fluxcore/gemv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#elif defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace fluxcore {

QuantizedMatrix quantize_matrix(const float* W, int rows, int cols) {
  QuantizedMatrix m;
  m.rows = rows;
  m.cols = cols;
  const int nb = cols / kBlock;
  m.w.resize((size_t)rows * cols);
  m.scales.resize((size_t)rows * nb);
  m.sums.resize((size_t)rows * nb);
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb; ++b) {
      const float* src = W + (size_t)r * cols + b * kBlock;
      float amax = 0.f;
      for (int i = 0; i < kBlock; ++i) amax = std::max(amax, std::fabs(src[i]));
      const float scale = amax > 0 ? amax / 127.f : 1.f;
      const float inv = 1.f / scale;
      int8_t* dst = m.w.data() + (size_t)r * cols + b * kBlock;
      int sum = 0;
      for (int i = 0; i < kBlock; ++i) {
        int v = (int)std::lrint(src[i] * inv);
        v = std::max(-127, std::min(127, v));
        dst[i] = (int8_t)v;
        sum += v;
      }
      m.scales[(size_t)r * nb + b] = scale;
      m.sums[(size_t)r * nb + b] = (int16_t)sum;
    }
  }
  return m;
}

void QuantizedActivation::resize(int n_) {
  n = n_;
  q.resize(n);
  qu.resize(n);
  scales.resize(n / kBlock);
}

void quantize_activation(const float* x, int n, QuantizedActivation& out) {
  if (out.n != n) out.resize(n);
  const int nb = n / kBlock;
  for (int b = 0; b < nb; ++b) {
    const float* src = x + b * kBlock;
    float amax = 0.f;
    for (int i = 0; i < kBlock; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float scale = amax > 0 ? amax / 127.f : 1.f;
    const float inv = 1.f / scale;
    for (int i = 0; i < kBlock; ++i) {
      int v = (int)std::lrint(src[i] * inv);
      v = std::max(-127, std::min(127, v));
      out.q[b * kBlock + i] = (int8_t)v;
      out.qu[b * kBlock + i] = (uint8_t)(v + 128);
    }
    out.scales[b] = scale;
  }
}

bool cpu_has_avx2() {
#if defined(__x86_64__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

bool cpu_has_vnni() {
#if defined(__x86_64__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
#else
  return false;
#endif
}

bool cpu_has_neon() {
#if defined(__aarch64__) && defined(__linux__)
  // HWCAP_ASIMDDP (FEAT_DotProd). Constant spelled out so this TU
  // needs no asm/hwcap.h (absent in some cross sysroots).
  return (getauxval(AT_HWCAP) & (1UL << 20)) != 0;
#elif defined(__aarch64__) && defined(__APPLE__)
  // Every Apple Silicon chip (M1+) has FEAT_DotProd; ask sysctl
  // anyway so the answer stays honest on future hardware.
  int v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &len, nullptr, 0) == 0)
    return v != 0;
  return true;  // arm64 macOS implies Apple Silicon implies DotProd
#else
  return false;
#endif
}

bool cpu_has_neon_i8mm() {
#if defined(__aarch64__) && defined(__linux__)
  // HWCAP2_I8MM (FEAT_I8MM) lives in AT_HWCAP2, bit 13.
  return (getauxval(AT_HWCAP2) & (1UL << 13)) != 0;
#elif defined(__aarch64__) && defined(__APPLE__)
  int v = 0;
  size_t len = sizeof(v);
  if (sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &len, nullptr, 0) == 0)
    return v != 0;
  return false;
#else
  return false;
#endif
}

bool cpu_has_fast_kernels() { return cpu_has_vnni() || cpu_has_neon(); }

Kernel best_kernel() {
  if (cpu_has_vnni()) return Kernel::VNNI;
  if (cpu_has_neon()) return Kernel::NEON;
  if (cpu_has_avx2()) return Kernel::AVX2;
  return Kernel::Scalar;
}

const char* kernel_name(Kernel k) {
  switch (k) {
    case Kernel::Scalar: return "scalar";
    case Kernel::AVX2: return "avx2";
    case Kernel::VNNI: return "avx512-vnni";
    case Kernel::NEON: return "neon-dotprod";
    case Kernel::Auto: return "auto";
  }
  return "?";
}

// Implemented in per-ISA translation units.
void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemv_avx2(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemv_vnni(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemv_neon(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
                 int y_stride);
void gemm_avx2(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
               int y_stride);
void gemm_vnni(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
               int y_stride);
void gemm_neon(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
               int y_stride);

void gemv(const MatrixView& W, const QuantizedActivation& x, float* y, Kernel kernel) {
  if (kernel == Kernel::Auto) kernel = best_kernel();
  switch (kernel) {
    case Kernel::VNNI: gemv_vnni(W, x, y); break;
    case Kernel::NEON: gemv_neon(W, x, y); break;
    case Kernel::AVX2: gemv_avx2(W, x, y); break;
    default: gemv_scalar(W, x, y); break;
  }
}

void QuantizedActivationBatch::resize(int T_, int n_) {
  T = T_;
  n = n_;
  Tpad = (T + 15) & ~15;
  const int nb = n / kBlock;
  auto grow = [](auto& v, size_t need) {
    if (v.size() < need) v.resize(need);
  };
  grow(q, (size_t)T * n);
  grow(scales, (size_t)T * nb);
  grow(scales_packed, (size_t)nb * Tpad);
  grow(qu_packed, (size_t)(Tpad / 16) * nb * 8 * 64);
}

void quantize_activation_batch(const float* X, int T, int stride, int n,
                               QuantizedActivationBatch& out) {
  out.resize(T, n);
  if (T <= 0) return;
  const int nb = n / kBlock;
  // Padding lanes: zero activations and zero scales, so their (discarded)
  // outputs are 0 rather than garbage. Real tokens overwrite their bytes.
  std::memset(out.qu_packed.data(), 0, (size_t)(out.Tpad / 16) * nb * 512);
  std::memset(out.scales_packed.data(), 0, (size_t)nb * out.Tpad * sizeof(float));
#pragma omp parallel for schedule(static) if ((size_t)T * n >= 16384)
  for (int t = 0; t < T; ++t) {
    const float* row = X + (size_t)t * stride;
    int8_t* qrow = out.q.data() + (size_t)t * n;
    const int tg = t >> 4, lane = t & 15;
    for (int b = 0; b < nb; ++b) {
      const float* src = row + b * kBlock;
      float amax = 0.f;
      for (int i = 0; i < kBlock; ++i) amax = std::max(amax, std::fabs(src[i]));
      const float scale = amax > 0 ? amax / 127.f : 1.f;
      const float inv = 1.f / scale;
      uint8_t qu[kBlock];
      for (int i = 0; i < kBlock; ++i) {
        // Round-to-nearest-even via the 1.5*2^23 magic add: identical
        // results to lrintf for |v| <= 127 (verified in test_prefill),
        // but inlinable/vectorizable instead of a libm call per element.
        float y = src[i] * inv;
        float r = y + 12582912.f;
        int v;
        std::memcpy(&v, &r, sizeof(v));
        v -= 0x4b400000;
        v = std::max(-127, std::min(127, v));
        qrow[b * kBlock + i] = (int8_t)v;
        qu[i] = (uint8_t)(v + 128);
      }
      out.scales[(size_t)t * nb + b] = scale;
      out.scales_packed[(size_t)b * out.Tpad + t] = scale;
      uint8_t* dst = out.qu_packed.data() +
                     ((size_t)(tg * nb + b) * 8) * 64 + lane * 4;
      for (int g = 0; g < 8; ++g)
        std::memcpy(dst + g * 64, qu + g * 4, 4);
    }
  }
}

void gemm(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
          int y_stride, Kernel kernel) {
  if (X.T <= 0) return;
  if (kernel == Kernel::Auto) kernel = best_kernel();
  switch (kernel) {
    case Kernel::VNNI: gemm_vnni(W, X, Y, y_stride); break;
    case Kernel::NEON: gemm_neon(W, X, Y, y_stride); break;
    case Kernel::AVX2: gemm_avx2(W, X, Y, y_stride); break;
    default: gemm_scalar(W, X, Y, y_stride); break;
  }
}

}  // namespace fluxcore
