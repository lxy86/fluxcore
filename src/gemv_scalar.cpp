// Scalar reference kernel. This TU is compiled without auto-vectorization
// (see CMakeLists.txt) so it stays an honest baseline.
#include "fluxcore/gemv.h"

namespace fluxcore {

void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y) {
  const int nb = W.cols / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
      int dot = 0;
      const int8_t* wb = w + b * kBlock;
      const int8_t* xb = x.q.data() + b * kBlock;
      for (int i = 0; i < kBlock; ++i) dot += (int)wb[i] * (int)xb[i];
      acc += ws[b] * x.scales[b] * (float)dot;
    }
    y[r] = acc;
  }
}


// Batched GEMM, scalar reference: same row-reuse structure as the SIMD
// versions, no vectorization (this TU is compiled without it).
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
                 int y_stride) {
  const int nb = W.cols / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols * X.T >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    for (int t = 0; t < X.T; ++t) {
      const int8_t* xq = X.q.data() + (size_t)t * X.n;
      const float* xs = X.scales.data() + (size_t)t * nb;
      float acc = 0.f;
      for (int b = 0; b < nb; ++b) {
        int dot = 0;
        const int8_t* wb = w + b * kBlock;
        const int8_t* xb = xq + b * kBlock;
        for (int i = 0; i < kBlock; ++i) dot += (int)wb[i] * (int)xb[i];
        acc += ws[b] * xs[b] * (float)dot;
      }
      Y[(size_t)t * y_stride + r] = acc;
    }
  }
}

}  // namespace fluxcore
