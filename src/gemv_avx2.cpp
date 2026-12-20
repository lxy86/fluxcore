// AVX2 kernel: pmaddubsw sign trick.
// |w| (unsigned, <=127) x sign(w)*x (signed, |.|<=127) keeps every pairwise
// sum within int16 range (2*127*127 = 32258 < 32767), so no saturation.
#if defined(__x86_64__)
#include <immintrin.h>

#include "fluxcore/gemv.h"

namespace fluxcore {

static inline int hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

void gemv_avx2(const MatrixView& W, const QuantizedActivation& x, float* y) {
  const int nb = W.cols / kBlock;
  const __m256i ones16 = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
      __m256i wv = _mm256_loadu_si256((const __m256i*)(w + b * kBlock));
      __m256i xv = _mm256_loadu_si256((const __m256i*)(x.q.data() + b * kBlock));
      __m256i aw = _mm256_abs_epi8(wv);
      __m256i sx = _mm256_sign_epi8(xv, wv);
      __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
      __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
      acc += ws[b] * x.scales[b] * (float)hsum_epi32(prod32);
    }
    y[r] = acc;
  }
}


// Batched GEMM, AVX2: rows are the parallel axis and each weight row is
// reused across all T tokens while it sits in L1 (vs streamed from DRAM
// once per token in the GEMV path). Same pmaddubsw sign trick per block.
void gemm_avx2(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
               int y_stride) {
  const int nb = W.cols / kBlock;
  const __m256i ones16 = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols * X.T >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    for (int t = 0; t < X.T; ++t) {
      const int8_t* xq = X.q.data() + (size_t)t * X.n;
      const float* xs = X.scales.data() + (size_t)t * nb;
      float acc = 0.f;
      for (int b = 0; b < nb; ++b) {
        __m256i wv = _mm256_loadu_si256((const __m256i*)(w + b * kBlock));
        __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + b * kBlock));
        __m256i prod16 = _mm256_maddubs_epi16(_mm256_abs_epi8(wv),
                                              _mm256_sign_epi8(xv, wv));
        __m256i prod32 = _mm256_madd_epi16(prod16, ones16);
        acc += ws[b] * xs[b] * (float)hsum_epi32(prod32);
      }
      Y[(size_t)t * y_stride + r] = acc;
    }
  }
}

}  // namespace fluxcore

#else  // non-x86 (e.g. Apple Silicon): scalar fallback, NEON kernel on roadmap
#include "fluxcore/gemv.h"
namespace fluxcore {
void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X, float* Y, int y_stride);
void gemv_avx2(const MatrixView& W, const QuantizedActivation& x, float* y) { gemv_scalar(W, x, y); }
void gemm_avx2(const MatrixView& W, const QuantizedActivationBatch& X, float* Y, int y_stride) {
  gemm_scalar(W, X, Y, y_stride);
}
}  // namespace fluxcore
#endif
