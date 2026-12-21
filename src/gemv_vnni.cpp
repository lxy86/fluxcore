// AVX-512 VNNI kernel: vpdpbusd over 64 columns (two 32-wide blocks) per
// instruction. Activations are stored unsigned-offset (x+128); the offset
// contribution 128*sum(w_block) is removed with precomputed block sums.
// The 16 int32 lanes split cleanly: lanes 0-7 = block b, lanes 8-15 = b+1.
#if defined(__x86_64__)
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "fluxcore/gemv.h"

namespace fluxcore {

static inline int hsum256_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

void gemv_vnni(const MatrixView& W, const QuantizedActivation& x, float* y) {
  const int nb = W.cols / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    const int16_t* wsum = W.sums + (size_t)r * nb;
    float acc = 0.f;
    int b = 0;
    for (; b + 1 < nb; b += 2) {
      __m512i xv = _mm512_loadu_si512(x.qu.data() + b * kBlock);
      __m512i wv = _mm512_loadu_si512(w + b * kBlock);
      __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), xv, wv);
      int dot0 = hsum256_epi32(_mm512_castsi512_si256(prod)) - 128 * (int)wsum[b];
      int dot1 = hsum256_epi32(_mm512_extracti64x4_epi64(prod, 1)) - 128 * (int)wsum[b + 1];
      acc += ws[b] * x.scales[b] * (float)dot0 + ws[b + 1] * x.scales[b + 1] * (float)dot1;
    }
    if (b < nb) {  // odd trailing block, 32 wide
      __m256i xv = _mm256_loadu_si256((const __m256i*)(x.qu.data() + b * kBlock));
      __m256i wv = _mm256_loadu_si256((const __m256i*)(w + b * kBlock));
      __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, wv);
      int dot = hsum256_epi32(prod) - 128 * (int)wsum[b];
      acc += ws[b] * x.scales[b] * (float)dot;
    }
    y[r] = acc;
  }
}


// Batched GEMM: 16 tokens per vpdpbusd. Activations arrive pre-packed
// (see QuantizedActivationBatch): lane i of the packed record holds token
// i's 4 unsigned-offset activations for one column quad, and the weight
// quad is broadcast to all 16 lanes. Eight vpdpbusd (one per quad) give
// the exact per-block integer dots for 16 tokens; the unsigned offset is
// removed with the precomputed block sum, then float FMA applies
// ws[b] * xs[t][b] for all 16 tokens at once. Weights are read once per
// row for the whole batch instead of once per token, and rows are
// processed in tiles of 4 sharing each packed-activation load (the
// activation block is re-read from L2 per row otherwise, which dominates
// the traffic: rows*T*cols bytes vs rows*cols of weights).
//
// Accumulation mirrors gemv_vnni exactly (pairwise over blocks:
// acc += fma(sc_b, dot_b, sc_{b+1} * dot_{b+1})), so batched prefill is
// bit-identical to token-by-token GEMV, not merely close: a 1-ulp
// difference here flips activation-quantization LSBs downstream and
// amplifies through the layers (measured: 2.4% logits rel. L2 from
// accumulation-order differences alone).
namespace {

template <int R>
void gemm_vnni_tile(const MatrixView& W, const QuantizedActivationBatch& X,
                    float* Y, int y_stride, int r0, int nb, int ng) {
  const int8_t* w[R];
  const float* ws[R];
  const int16_t* wsum[R];
  for (int rr = 0; rr < R; ++rr) {
    w[rr] = W.w + (size_t)(r0 + rr) * W.cols;
    ws[rr] = W.scales + (size_t)(r0 + rr) * nb;
    wsum[rr] = W.sums + (size_t)(r0 + rr) * nb;
  }
  for (int tg = 0; tg < ng; ++tg) {
    const uint8_t* A = X.qu_packed.data() + (size_t)tg * nb * 512;
    __m512 accf[R];
    for (int rr = 0; rr < R; ++rr) accf[rr] = _mm512_setzero_ps();
    int b = 0;
    for (; b + 1 < nb; b += 2) {
      __m512i acci0[R], acci1[R];
      for (int rr = 0; rr < R; ++rr)
        acci0[rr] = acci1[rr] = _mm512_setzero_si512();
      const uint8_t* A0 = A + (size_t)b * 512;
      const uint8_t* A1 = A0 + 512;
#pragma GCC unroll 8
      for (int g = 0; g < 8; ++g) {
        __m512i av0 = _mm512_loadu_si512(A0 + g * 64);
        __m512i av1 = _mm512_loadu_si512(A1 + g * 64);
        for (int rr = 0; rr < R; ++rr) {
          int32_t wq0, wq1;
          __builtin_memcpy(&wq0, w[rr] + b * kBlock + g * 4, 4);
          __builtin_memcpy(&wq1, w[rr] + (b + 1) * kBlock + g * 4, 4);
          acci0[rr] = _mm512_dpbusd_epi32(acci0[rr], av0, _mm512_set1_epi32(wq0));
          acci1[rr] = _mm512_dpbusd_epi32(acci1[rr], av1, _mm512_set1_epi32(wq1));
        }
      }
      __m512 xs0 = _mm512_loadu_ps(X.scales_packed.data() +
                                   (size_t)b * X.Tpad + tg * 16);
      __m512 xs1 = _mm512_loadu_ps(X.scales_packed.data() +
                                   (size_t)(b + 1) * X.Tpad + tg * 16);
      for (int rr = 0; rr < R; ++rr) {
        __m512 dot0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            acci0[rr], _mm512_set1_epi32(128 * (int)wsum[rr][b])));
        __m512 dot1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            acci1[rr], _mm512_set1_epi32(128 * (int)wsum[rr][b + 1])));
        __m512 sc0 = _mm512_mul_ps(xs0, _mm512_set1_ps(ws[rr][b]));
        __m512 sc1 = _mm512_mul_ps(xs1, _mm512_set1_ps(ws[rr][b + 1]));
        accf[rr] = _mm512_add_ps(
            accf[rr], _mm512_fmadd_ps(sc0, dot0, _mm512_mul_ps(sc1, dot1)));
      }
    }
    if (b < nb) {
      __m512i acci[R];
      for (int rr = 0; rr < R; ++rr) acci[rr] = _mm512_setzero_si512();
      const uint8_t* A0 = A + (size_t)b * 512;
#pragma GCC unroll 8
      for (int g = 0; g < 8; ++g) {
        __m512i av = _mm512_loadu_si512(A0 + g * 64);
        for (int rr = 0; rr < R; ++rr) {
          int32_t wq;
          __builtin_memcpy(&wq, w[rr] + b * kBlock + g * 4, 4);
          acci[rr] = _mm512_dpbusd_epi32(acci[rr], av, _mm512_set1_epi32(wq));
        }
      }
      __m512 xs = _mm512_loadu_ps(X.scales_packed.data() +
                                  (size_t)b * X.Tpad + tg * 16);
      for (int rr = 0; rr < R; ++rr) {
        __m512 dot = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            acci[rr], _mm512_set1_epi32(128 * (int)wsum[rr][b])));
        __m512 sc = _mm512_mul_ps(xs, _mm512_set1_ps(ws[rr][b]));
        accf[rr] = _mm512_fmadd_ps(sc, dot, accf[rr]);
      }
    }
    const int t0 = tg * 16;
    const int t1 = X.T < t0 + 16 ? X.T : t0 + 16;
    for (int rr = 0; rr < R; ++rr) {
      alignas(64) float tmp[16];
      _mm512_store_ps(tmp, accf[rr]);
      for (int t = t0; t < t1; ++t)
        Y[(size_t)t * y_stride + r0 + rr] = tmp[t - t0];
    }
  }
}

}  // namespace

void gemm_vnni(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
               int y_stride) {
  const int nb = W.cols / kBlock;
  const int ng = X.Tpad / 16;
  const int ntiles = (W.rows + 3) / 4;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols * X.T >= (1u << 21))
  for (int tile = 0; tile < ntiles; ++tile) {
    const int r0 = tile * 4;
    switch (W.rows - r0 >= 4 ? 4 : W.rows - r0) {
      case 4: gemm_vnni_tile<4>(W, X, Y, y_stride, r0, nb, ng); break;
      case 3: gemm_vnni_tile<3>(W, X, Y, y_stride, r0, nb, ng); break;
      case 2: gemm_vnni_tile<2>(W, X, Y, y_stride, r0, nb, ng); break;
      default: gemm_vnni_tile<1>(W, X, Y, y_stride, r0, nb, ng); break;
    }
  }
}

}  // namespace fluxcore

// ---- GGUF Q4_K / Q6_K GEMV (MoE experts + native resident weights) ----
// Activations are quantized per 32 columns (signed int8 + fp32 scale),
// the same scheme as the int8 kernels. Weight nibbles / 6-bit values are
// expanded to uint8 and dotted with vpdpbusd (u8 x s8), so integer dots
// are exact; only the activation quantization is lossy (~1% rel. L2,
// same as ggml's Q8_K activation path in llama.cpp).
#include <cmath>
#include <cstring>
#include <vector>

#include "fluxcore/gguf.h"

namespace fluxcore {
namespace {

struct ActQ {
  std::vector<int8_t> q;    // signed, per 32
  std::vector<float> scales;
  std::vector<int> sums;    // per-32 sum of q
  std::vector<int> sums16;  // per-16 sum of q
};

ActQ quantize_act(const float* x, int n) {
  ActQ a;
  a.q.resize(n);
  a.scales.resize(n / 32);
  a.sums.resize(n / 32);
  a.sums16.resize(n / 16);
  for (int b = 0; b < n / 32; ++b) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
    float scale = amax > 0 ? amax / 127.f : 1.f;
    float inv = 1.f / scale;
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
      int v = (int)std::lrint(x[b * 32 + i] * inv);
      v = std::max(-127, std::min(127, v));
      a.q[b * 32 + i] = (int8_t)v;
      sum += v;
    }
    a.scales[b] = scale;
    a.sums[b] = sum;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 16; ++i) { s0 += a.q[b * 32 + i]; s1 += a.q[b * 32 + 16 + i]; }
    a.sums16[b * 2] = s0;
    a.sums16[b * 2 + 1] = s1;
  }
  return a;
}

inline void get_scale_min_k4_v(int j, const uint8_t* q, uint8_t& sc,
                               uint8_t& mn) {
  if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
  else {
    sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
    mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

inline float f16v(const uint8_t* p) {
  uint16_t h;
  std::memcpy(&h, p, 2);
  return f16_to_f32(h);
}

// dot of 32 uint8 weights with 32 int8 activations
inline int dot32_u8_s8(__m256i w, const int8_t* xq) {
  __m256i xv = _mm256_loadu_si256((const __m256i*)xq);
  __m256i prod = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv);
  return hsum256_epi32(prod);
}
// dot of 16 uint8 weights with 16 int8 activations
inline int dot16_u8_s8(__m128i w, const int8_t* xq) {
  __m128i xv = _mm_loadu_si128((const __m128i*)xq);
  __m128i prod = _mm_dpbusd_epi32(_mm_setzero_si128(), w, xv);
  __m128i s = _mm_hadd_epi32(prod, prod);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

}  // namespace

namespace {

// One row of Q4_K (AVX-512 width: 64 columns per vpdpbusd, lanes
// 0-7 / 8-15 = the two 32-wide sub-blocks, per-lane scale vector).
inline float q4k_row(const ActQ& a, const uint8_t* row, int blocks_per_row) {
  __m512 accf = _mm512_setzero_ps();
  float corr = 0.f;
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* s = row + (size_t)b * 144;
    float d = f16v(s), dmin = f16v(s + 2);
    const uint8_t* scales = s + 4;
    const uint8_t* qs = s + 16;
    // Sub-block pairs (2p, 2p+1) share one 32-byte packed chunk:
    // low nibbles = sub-block 2p, high nibbles = 2p+1.
    for (int p = 0; p < 4; ++p) {
      uint8_t sc0, mn0, sc1, mn1;
      get_scale_min_k4_v(2 * p, scales, sc0, mn0);
      get_scale_min_k4_v(2 * p + 1, scales, sc1, mn1);
      __m256i packed = _mm256_loadu_si256((const __m256i*)(qs + p * 32));
      __m512i w = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_and_si256(packed, mask0f)),
          _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f), 1);
      int blk = b * 8 + 2 * p;
      __m512i xv = _mm512_loadu_si512(a.q.data() + blk * 32);
      __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv);
      float s0 = a.scales[blk] * d * sc0;
      float s1 = a.scales[blk + 1] * d * sc1;
      __m512 scalev = _mm512_set_ps(s1, s1, s1, s1, s1, s1, s1, s1,
                                    s0, s0, s0, s0, s0, s0, s0, s0);
      accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), scalev, accf);
      corr += a.scales[blk] * dmin * mn0 * (float)a.sums[blk] +
              a.scales[blk + 1] * dmin * mn1 * (float)a.sums[blk + 1];
    }
  }
  return _mm512_reduce_add_ps(accf) - corr;
}

// One row of Q6_K. In each 128-column half the 64 ql bytes hold
// columns [0,32)+[32,64) in low nibbles and [64,96)+[96,128) in high
// nibbles, so one 64-byte load feeds both 64-column groups; qh
// (32 bytes) is duplicated into both halves of a 512-bit register and
// the two 2-bit fields are selected with a variable shift.
inline float q6k_row(const ActQ& a, const uint8_t* row, int blocks_per_row) {
  __m512 accf = _mm512_setzero_ps();
  float corr = 0.f;
  const __m512i mask0f = _mm512_set1_epi8(0x0f);
  const __m512i mask03 = _mm512_set1_epi8(0x03);
  const __m512i sh02 = _mm512_set_epi16(
      2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
  const __m512i sh46 = _mm512_set_epi16(
      6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4);
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* s = row + (size_t)b * 210;
    const uint8_t* ql = s;
    const uint8_t* qh = s + 128;
    const int8_t* sc = (const int8_t*)(s + 192);
    float d = f16v(s + 208);
    for (int n = 0; n < 2; ++n) {
      __m512i qlv = _mm512_loadu_si512(ql + n * 64);
      __m256i qh256 = _mm256_loadu_si256((const __m256i*)(qh + n * 32));
      __m512i qhv =
          _mm512_inserti64x4(_mm512_castsi256_si512(qh256), qh256, 1);
      __m512i ws[2];
      ws[0] = _mm512_or_si512(
          _mm512_and_si512(qlv, mask0f),
          _mm512_slli_epi16(
              _mm512_and_si512(_mm512_srlv_epi16(qhv, sh02), mask03), 4));
      ws[1] = _mm512_or_si512(
          _mm512_and_si512(_mm512_srli_epi16(qlv, 4), mask0f),
          _mm512_slli_epi16(
              _mm512_and_si512(_mm512_srlv_epi16(qhv, sh46), mask03), 4));
      for (int g = 0; g < 2; ++g) {
        int col = b * 256 + n * 128 + g * 64;
        int blk = col / 32;
        __m512i xv = _mm512_loadu_si512(a.q.data() + col);
        __m512i prod =
            _mm512_dpbusd_epi32(_mm512_setzero_si512(), ws[g], xv);
        float s0 = a.scales[blk] * d * sc[n * 8 + g * 4];
        float s1 = a.scales[blk] * d * sc[n * 8 + g * 4 + 1];
        float s2 = a.scales[blk + 1] * d * sc[n * 8 + g * 4 + 2];
        float s3 = a.scales[blk + 1] * d * sc[n * 8 + g * 4 + 3];
        __m512 scalev = _mm512_set_ps(s3, s3, s3, s3, s2, s2, s2, s2,
                                      s1, s1, s1, s1, s0, s0, s0, s0);
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), scalev, accf);
        corr += 32.f * (s0 * (float)a.sums16[col / 16] +
                        s1 * (float)a.sums16[col / 16 + 1] +
                        s2 * (float)a.sums16[col / 16 + 2] +
                        s3 * (float)a.sums16[col / 16 + 3]);
      }
    }
  }
  return _mm512_reduce_add_ps(accf) - corr;
}

// One row of Q8_0: 32 signed int8 + fp16 scale per block. dpbusd wants
// unsigned weights, so bias by +128 (xor 0x80) and correct with the
// activation block sum.
inline float q8_row(const ActQ& a, const uint8_t* row, int cols) {
  // Two 32-blocks per vpdpbusd; lanes 0-7 / 8-15 are the two blocks.
  __m512 accf = _mm512_setzero_ps();
  float corr = 0.f;
  const __m512i bias = _mm512_set1_epi8((char)0x80);
  int nb = cols / 32;
  int b = 0;
  for (; b + 1 < nb; b += 2) {
    const uint8_t* s0 = row + (size_t)b * 34;
    const uint8_t* s1 = s0 + 34;
    __m512i w = _mm512_inserti64x4(
        _mm512_castsi256_si512(
            _mm256_loadu_si256((const __m256i*)(s0 + 2))),
        _mm256_loadu_si256((const __m256i*)(s1 + 2)), 1);
    w = _mm512_xor_si512(w, bias);
    __m512i xv = _mm512_loadu_si512(a.q.data() + b * 32);
    __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv);
    float sc0 = f16v(s0) * a.scales[b];
    float sc1 = f16v(s1) * a.scales[b + 1];
    __m512 scalev = _mm512_set_ps(sc1, sc1, sc1, sc1, sc1, sc1, sc1, sc1,
                                  sc0, sc0, sc0, sc0, sc0, sc0, sc0, sc0);
    accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), scalev, accf);
    corr += 128.f * (sc0 * (float)a.sums[b] + sc1 * (float)a.sums[b + 1]);
  }
  float acc = _mm512_reduce_add_ps(accf) - corr;
  if (b < nb) {  // odd trailing block
    const uint8_t* s = row + (size_t)b * 34;
    __m256i w = _mm256_xor_si256(
        _mm256_loadu_si256((const __m256i*)(s + 2)),
        _mm256_set1_epi8((char)0x80));
    int dot = dot32_u8_s8(w, a.q.data() + b * 32);
    acc += f16v(s) * a.scales[b] * (float)(dot - 128 * a.sums[b]);
  }
  return acc;
}

inline float native_row(GgufType type, const ActQ& a, const uint8_t* row,
                        int cols) {
  if (type == GgufType::Q8_0) return q8_row(a, row, cols);
  return type == GgufType::Q4_K ? q4k_row(a, row, cols / 256)
                                : q6k_row(a, row, cols / 256);
}

const ActQ& act_for(const float* x, int cols,
                    std::vector<std::pair<const float*, ActQ>>& cache) {
  for (auto& kv : cache)
    if (kv.first == x) return kv.second;
  cache.push_back({x, quantize_act(x, cols)});
  return cache.back().second;
}

inline uint16_t f32_to_f16(float f) { return _cvtss_sh(f, 0); }

// Expand one row of Q4_K/Q6_K to uint8 codes; fill per-16 scale/corr.
void expand_row(GgufType type, const uint8_t* row, int cols, uint8_t* codes,
                float* sc16, float* corr16) {
  const int bpr = cols / 256;
  if (type == GgufType::Q4_K) {
    for (int b = 0; b < bpr; ++b) {
      const uint8_t* s = row + (size_t)b * 144;
      float d = f16v(s), dmin = f16v(s + 2);
      const uint8_t* scales = s + 4;
      const uint8_t* qs = s + 16;
      for (int j = 0; j < 8; ++j) {
        uint8_t sc, mn;
        get_scale_min_k4_v(j, scales, sc, mn);
        const uint8_t* q = qs + (j / 2) * 32;
        uint8_t* dst = codes + b * 256 + j * 32;
        if (j % 2 == 0)
          for (int i = 0; i < 32; ++i) dst[i] = q[i] & 0x0f;
        else
          for (int i = 0; i < 32; ++i) dst[i] = q[i] >> 4;
        sc16[b * 16 + j * 2] = sc16[b * 16 + j * 2 + 1] = d * sc;
        corr16[b * 16 + j * 2] = corr16[b * 16 + j * 2 + 1] = dmin * mn;
      }
    }
  } else {  // Q6_K
    for (int b = 0; b < bpr; ++b) {
      const uint8_t* s = row + (size_t)b * 210;
      const uint8_t* ql = s;
      const uint8_t* qh = s + 128;
      const int8_t* sc = (const int8_t*)(s + 192);
      float d = f16v(s + 208);
      for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
          uint8_t* dst = codes + b * 256 + n * 128 + l;
          dst[0]  = (uint8_t)((ql[n*64+l]    & 0x0f) | ((qh[n*32+l] & 0x03) << 4));
          dst[32] = (uint8_t)((ql[n*64+l+32] & 0x0f) | (((qh[n*32+l] >> 2) & 0x03) << 4));
          dst[64] = (uint8_t)((ql[n*64+l]    >> 4)   | (((qh[n*32+l] >> 4) & 0x03) << 4));
          dst[96] = (uint8_t)((ql[n*64+l+32] >> 4)   | (((qh[n*32+l] >> 6) & 0x03) << 4));
        }
        for (int i = 0; i < 8; ++i) {
          float s16 = d * sc[n * 8 + i];
          sc16[b * 16 + n * 8 + i] = s16;
          corr16[b * 16 + n * 8 + i] = 32.f * s16;
        }
      }
    }
  }
}

inline void repacked_rowgroup(const RepackedView& m, const ActQ& a, int g,
                              float* y) {
  const int quads = m.cols / 4, halves = m.cols / 16;
  const uint8_t* w = m.w + (size_t)g * quads * 64;
  __m512 accf = _mm512_setzero_ps();
  for (int h = 0; h < halves; ++h) {
    __m512i acci = _mm512_setzero_si512();
#pragma GCC unroll 4
    for (int qq = 0; qq < 4; ++qq) {
      int quad = h * 4 + qq;
      __m512i wv = _mm512_loadu_si512(w + (size_t)quad * 64);
      int32_t xquad;
      std::memcpy(&xquad, a.q.data() + quad * 4, 4);
      acci = _mm512_dpbusd_epi32(acci, wv, _mm512_set1_epi32(xquad));
    }
    __m512 scale = _mm512_cvtph_ps(_mm256_loadu_si256(
        (const __m256i*)(m.sc + ((size_t)g * halves + h) * 16)));
    __m512 corr = _mm512_cvtph_ps(_mm256_loadu_si256(
        (const __m256i*)(m.corr + ((size_t)g * halves + h) * 16)));
    float xs = a.scales[h / 2];
    accf = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                           _mm512_cvtepi32_ps(acci), accf);
    accf = _mm512_fnmadd_ps(corr, _mm512_set1_ps(xs * (float)a.sums16[h]),
                            accf);
  }
  alignas(64) float tmp[16];
  _mm512_store_ps(tmp, accf);
  int r0 = g * 16;
  int cnt = std::min(16, m.rows - r0);
  for (int r = 0; r < cnt; ++r) y[r0 + r] = tmp[r];
}

// ---- Compact layout kernels (see CompactView in gguf.h) ----
// Expand one 32-byte packed-nibble record to 16 rows x 4 cols uint8.
inline __m512i expand_nibbles(const uint8_t* p) {
  const __m256i mask0f = _mm256_set1_epi8(0x0f);
  __m256i packed = _mm256_loadu_si256((const __m256i*)p);
  return _mm512_inserti64x4(
      _mm512_castsi256_si512(_mm256_and_si256(packed, mask0f)),
      _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f), 1);
}

inline void compact_q4k_rowgroup(const CompactView& m, const ActQ& a, int g,
                                 float* y) {
  const int quads = m.cols / 4, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 320;
  __m512 accf = _mm512_setzero_ps();
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 320;
    __m512 dvec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)mb));
    __m512 dminvec =
        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(mb + 32)));
    const uint8_t* sc = mb + 64;    // [8][16]
    const uint8_t* mn = mb + 192;   // [8][16]
    for (int j = 0; j < 8; ++j) {
      __m512i acci = _mm512_setzero_si512();
#pragma GCC unroll 8
      for (int qq = 0; qq < 8; ++qq) {
        int quad = b * 64 + j * 8 + qq;
        __m512i wv = expand_nibbles(w + (size_t)quad * 32);
        int32_t xquad;
        std::memcpy(&xquad, a.q.data() + quad * 4, 4);
        acci = _mm512_dpbusd_epi32(acci, wv, _mm512_set1_epi32(xquad));
      }
      __m512 scale = _mm512_mul_ps(
          dvec, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128((const __m128i*)(sc + j * 16)))));
      __m512 corr = _mm512_mul_ps(
          dminvec, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                       _mm_loadu_si128((const __m128i*)(mn + j * 16)))));
      float xs = a.scales[b * 8 + j];
      accf = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                             _mm512_cvtepi32_ps(acci), accf);
      accf = _mm512_fnmadd_ps(corr, _mm512_set1_ps(xs * (float)a.sums[b * 8 + j]),
                              accf);
    }
  }
  alignas(64) float tmp[16];
  _mm512_store_ps(tmp, accf);
  int r0 = g * 16, cnt = std::min(16, m.rows - r0);
  for (int r = 0; r < cnt; ++r) y[r0 + r] = tmp[r];
}

inline void compact_q6k_rowgroup(const CompactView& m, const ActQ& a, int g,
                                 float* y) {
  const int quads = m.cols / 4, halves = m.cols / 16, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* hi = m.hi + (size_t)g * halves * 64;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 288;
  // vpshufb indices: for quad qq of a half, replicate lane bytes
  // qq*4..qq*4+3 (the four column bytes) across the lane's 4 dwords.
  alignas(64) static const uint8_t shuf_idx[4][64] = {
      {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3,
       0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3},
      {4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7,
       4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7},
      {8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11,
       8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11},
      {12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15,
       12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15}};
  const __m512i field_sh = _mm512_set_epi32(6,4,2,0, 6,4,2,0, 6,4,2,0, 6,4,2,0);
  const __m512i mask03 = _mm512_set1_epi8(0x03);
  __m512 accf = _mm512_setzero_ps();
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 288;
    __m512 dvec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)mb));
    const int8_t* sc = (const int8_t*)(mb + 32);  // [16][16]
    for (int h = 0; h < 16; ++h) {
      int half = b * 16 + h;
      __m512i hirec = _mm512_loadu_si512(hi + (size_t)half * 64);
      __m512i acci = _mm512_setzero_si512();
#pragma GCC unroll 4
      for (int qq = 0; qq < 4; ++qq) {
        int quad = half * 4 + qq;
        __m512i wlo = expand_nibbles(w + (size_t)quad * 32);
        __m512i whi = _mm512_and_si512(
            _mm512_srlv_epi32(
                _mm512_shuffle_epi8(
                    hirec, _mm512_load_si512(shuf_idx[qq])),
                field_sh),
            mask03);
        __m512i wv = _mm512_or_si512(wlo, _mm512_slli_epi16(whi, 4));
        int32_t xquad;
        std::memcpy(&xquad, a.q.data() + quad * 4, 4);
        acci = _mm512_dpbusd_epi32(acci, wv, _mm512_set1_epi32(xquad));
      }
      __m512 scale = _mm512_mul_ps(
          dvec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                    _mm_loadu_si128((const __m128i*)(sc + h * 16)))));
      float xs = a.scales[half / 2];
      __m512i acci_c = _mm512_sub_epi32(
          acci, _mm512_set1_epi32(32 * a.sums16[half]));
      accf = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                             _mm512_cvtepi32_ps(acci_c), accf);
    }
  }
  alignas(64) float tmp[16];
  _mm512_store_ps(tmp, accf);
  int r0 = g * 16, cnt = std::min(16, m.rows - r0);
  for (int r = 0; r < cnt; ++r) y[r0 + r] = tmp[r];
}

inline void compact_rowgroup(const CompactView& m, const ActQ& a, int g,
                             float* y) {
  if (m.type == GgufType::Q6_K) compact_q6k_rowgroup(m, a, g, y);
  else compact_q4k_rowgroup(m, a, g, y);
}

}  // namespace

bool gguf_gemv_fast(GgufType type, const uint8_t* data, int rows, int cols,
                    const float* x, float* y) {
  if (type == GgufType::Q8_0 ? cols % 32 != 0
      : (type != GgufType::Q4_K && type != GgufType::Q6_K) || cols % 256 != 0)
    return false;
  // Activation-quantization cache: gate/up and q/k/v projections share
  // the same input vector, so consecutive calls often re-quantize an
  // identical x. Keyed by exact memcmp against the cached copy.
  thread_local std::vector<float> cached_x;
  thread_local ActQ cached_a;
  const ActQ* ap;
  if ((int)cached_x.size() == cols &&
      std::memcmp(cached_x.data(), x, cols * sizeof(float)) == 0) {
    ap = &cached_a;
  } else {
    cached_a = quantize_act(x, cols);
    cached_x.assign(x, x + cols);
    ap = &cached_a;
  }
  const ActQ& a = *ap;
  const size_t row_bytes =
      (size_t)(cols / gguf_block_elems(type)) * gguf_block_bytes(type);
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r)
    y[r] = native_row(type, a, data + (size_t)r * row_bytes, cols);
  return true;
}

bool gguf_repack(GgufType type, const uint8_t* data, int rows, int cols,
                 RepackedMatrix& out) {
  if ((type != GgufType::Q4_K && type != GgufType::Q6_K) || cols % 256 != 0)
    return false;
  const int rg = (rows + 15) / 16, quads = cols / 4, halves = cols / 16;
  const int bb = gguf_block_bytes(type), bpr = cols / 256;
  out.rows = rows;
  out.cols = cols;
  out.w.assign((size_t)rg * quads * 64, 0);
  out.sc.assign((size_t)rg * halves * 16, 0);
  out.corr.assign((size_t)rg * halves * 16, 0);
#pragma omp parallel
  {
    std::vector<uint8_t> codes(cols);
    std::vector<float> sc16(halves), corr16(halves);
#pragma omp for schedule(static)
    for (int g = 0; g < rg; ++g) {
      int r0 = g * 16, cnt = std::min(16, rows - r0);
      for (int r = 0; r < cnt; ++r) {
        expand_row(type, data + (size_t)(r0 + r) * bpr * bb, cols,
                   codes.data(), sc16.data(), corr16.data());
        uint8_t* wdst = out.w.data() + (size_t)g * quads * 64 + r * 4;
        for (int q = 0; q < quads; ++q)
          std::memcpy(wdst + (size_t)q * 64, codes.data() + q * 4, 4);
        for (int h = 0; h < halves; ++h) {
          out.sc[((size_t)g * halves + h) * 16 + r] = f32_to_f16(sc16[h]);
          out.corr[((size_t)g * halves + h) * 16 + r] =
              f32_to_f16(corr16[h]);
        }
      }
    }
  }
  return true;
}

bool gguf_gemv_repacked_view(const RepackedView& m, const float* x, float* y) {
  if (m.empty()) return false;
  std::vector<std::pair<const float*, ActQ>> cache;
  const ActQ& a = act_for(x, m.cols, cache);
  const int rg = (m.rows + 15) / 16;
#pragma omp parallel for schedule(static)
  for (int g = 0; g < rg; ++g) repacked_rowgroup(m, a, g, y);
  return true;
}

bool gguf_gemv_repacked(const RepackedMatrix& m, const float* x, float* y) {
  if (m.empty()) return false;
  return gguf_gemv_repacked_view(m.view(), x, y);
}

bool gguf_repack_compact(GgufType type, const uint8_t* data, int rows,
                         int cols, CompactMatrix& out) {
  if ((type != GgufType::Q4_K && type != GgufType::Q6_K) || cols % 256 != 0)
    return false;
  const int rg = (rows + 15) / 16, quads = cols / 4, halves = cols / 16;
  const int blocks = cols / 256, bb = gguf_block_bytes(type);
  out.type = type;
  out.rows = rows;
  out.cols = cols;
  out.w.assign(CompactView::w_bytes_for(rows, cols), 0);
  out.hi.assign(CompactView::hi_bytes_for(type, rows, cols), 0);
  out.meta.assign(CompactView::meta_bytes_for(type, rows, cols), 0);
#pragma omp parallel
  {
    std::vector<uint8_t> codes(cols);
    std::vector<float> sc16(halves), corr16(halves);
#pragma omp for schedule(static)
    for (int g = 0; g < rg; ++g) {
      int r0 = g * 16, cnt = std::min(16, rows - r0);
      for (int r = 0; r < cnt; ++r) {
        const uint8_t* row = data + (size_t)(r0 + r) * blocks * bb;
        expand_row(type, row, cols, codes.data(), sc16.data(),
                   corr16.data());
        // Packed nibbles: low = rows 0-7, high = rows 8-15.
        uint8_t* wdst = out.w.data() + (size_t)g * quads * 32;
        for (int q = 0; q < quads; ++q)
          for (int c = 0; c < 4; ++c) {
            uint8_t& byte = wdst[(size_t)q * 32 + (r % 8) * 4 + c];
            uint8_t code = codes[q * 4 + c] & 0x0f;
            if (r < 8) byte = (byte & 0xf0) | code;
            else byte = (byte & 0x0f) | (code << 4);
          }
        if (type == GgufType::Q6_K) {
          uint8_t* hdst = out.hi.data() + (size_t)g * halves * 64;
          for (int h = 0; h < halves; ++h)
            for (int qq = 0; qq < 4; ++qq)
              for (int c = 0; c < 4; ++c) {
                int col = h * 16 + qq * 4 + c;
                uint8_t& byte =
                    hdst[(size_t)h * 64 + (r / 4) * 16 + qq * 4 + c];
                byte |= (uint8_t)(((codes[col] >> 4) & 0x03) << (2 * (r % 4)));
              }
        }
        // Meta at native granularity, straight from the GGUF blocks
        // (no fp16 rounding beyond the source d/dmin themselves).
        uint8_t* meta = out.meta.data() +
                        (size_t)g * blocks * (type == GgufType::Q6_K ? 288 : 320);
        for (int b = 0; b < blocks; ++b) {
          const uint8_t* s = row + (size_t)b * bb;
          if (type == GgufType::Q4_K) {
            uint8_t* mb = meta + (size_t)b * 320;
            std::memcpy(mb + r * 2, s, 2);        // d
            std::memcpy(mb + 32 + r * 2, s + 2, 2);  // dmin
            for (int j = 0; j < 8; ++j) {
              uint8_t sc, mn;
              get_scale_min_k4_v(j, s + 4, sc, mn);
              mb[64 + j * 16 + r] = sc;
              mb[192 + j * 16 + r] = mn;
            }
          } else {
            uint8_t* mb = meta + (size_t)b * 288;
            std::memcpy(mb + r * 2, s + 208, 2);  // d
            for (int h = 0; h < 16; ++h)
              mb[32 + h * 16 + r] = s[192 + h];   // int8 sub-scales
          }
        }
      }
    }
  }
  return true;
}

bool gguf_gemv_compact_view(const CompactView& m, const float* x, float* y) {
  if (m.empty()) return false;
  std::vector<std::pair<const float*, ActQ>> cache;
  const ActQ& a = act_for(x, m.cols, cache);
  const int rg = (m.rows + 15) / 16;
#pragma omp parallel for schedule(static)
  for (int g = 0; g < rg; ++g) compact_rowgroup(m, a, g, y);
  return true;
}

bool gguf_gemv_compact(const CompactMatrix& m, const float* x, float* y) {
  if (m.empty()) return false;
  return gguf_gemv_compact_view(m.view(), x, y);
}

// ---- Grouped GEMM (MoE expert groups / batched projections) ----
// Token-tiled versions of the rowgroup kernels above: weight records
// are expanded once per tile of TT tokens instead of once per token,
// and gguf_gemm_fused runs every job's row-groups in one parallel
// region. Accumulation order per token mirrors the GEMV kernels
// exactly, so results are bit-identical per token.
namespace {

template <int TT>
inline void compact_q4k_rowgroup_gemm(const CompactView& m,
                                      const ActQ* const* acts, int g, float* Y,
                                      const int* yidx, int y_stride) {
  const int quads = m.cols / 4, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 320;
  __m512 accf[TT];
  for (int t = 0; t < TT; ++t) accf[t] = _mm512_setzero_ps();
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 320;
    __m512 dvec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)mb));
    __m512 dminvec =
        _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(mb + 32)));
    const uint8_t* sc = mb + 64;
    const uint8_t* mn = mb + 192;
    for (int j = 0; j < 8; ++j) {
      __m512i acci[TT];
      for (int t = 0; t < TT; ++t) acci[t] = _mm512_setzero_si512();
#pragma GCC unroll 8
      for (int qq = 0; qq < 8; ++qq) {
        int quad = b * 64 + j * 8 + qq;
        __m512i wv = expand_nibbles(w + (size_t)quad * 32);
        for (int t = 0; t < TT; ++t) {
          int32_t xquad;
          std::memcpy(&xquad, acts[t]->q.data() + quad * 4, 4);
          acci[t] = _mm512_dpbusd_epi32(acci[t], wv,
                                        _mm512_set1_epi32(xquad));
        }
      }
      __m512 scale = _mm512_mul_ps(
          dvec, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                    _mm_loadu_si128((const __m128i*)(sc + j * 16)))));
      __m512 corr = _mm512_mul_ps(
          dminvec, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
                       _mm_loadu_si128((const __m128i*)(mn + j * 16)))));
      for (int t = 0; t < TT; ++t) {
        float xs = acts[t]->scales[b * 8 + j];
        accf[t] = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                                  _mm512_cvtepi32_ps(acci[t]), accf[t]);
        accf[t] = _mm512_fnmadd_ps(
            corr, _mm512_set1_ps(xs * (float)acts[t]->sums[b * 8 + j]),
            accf[t]);
      }
    }
  }
  int r0 = g * 16, cnt = std::min(16, m.rows - r0);
  for (int t = 0; t < TT; ++t) {
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, accf[t]);
    float* y = Y + (size_t)(yidx ? yidx[t] : t) * y_stride + r0;
    for (int r = 0; r < cnt; ++r) y[r] = tmp[r];
  }
}

template <int TT>
inline void compact_q6k_rowgroup_gemm(const CompactView& m,
                                      const ActQ* const* acts, int g, float* Y,
                                      const int* yidx, int y_stride) {
  const int quads = m.cols / 4, halves = m.cols / 16, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* hi = m.hi + (size_t)g * halves * 64;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 288;
  alignas(64) static const uint8_t shuf_idx[4][64] = {
      {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3,
       0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3},
      {4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7,
       4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7},
      {8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11,
       8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11},
      {12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15,
       12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15}};
  const __m512i field_sh = _mm512_set_epi32(6,4,2,0, 6,4,2,0, 6,4,2,0, 6,4,2,0);
  const __m512i mask03 = _mm512_set1_epi8(0x03);
  __m512 accf[TT];
  for (int t = 0; t < TT; ++t) accf[t] = _mm512_setzero_ps();
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 288;
    __m512 dvec = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)mb));
    const int8_t* sc = (const int8_t*)(mb + 32);
    for (int h = 0; h < 16; ++h) {
      int half = b * 16 + h;
      __m512i hirec = _mm512_loadu_si512(hi + (size_t)half * 64);
      __m512i acci[TT];
      for (int t = 0; t < TT; ++t) acci[t] = _mm512_setzero_si512();
#pragma GCC unroll 4
      for (int qq = 0; qq < 4; ++qq) {
        int quad = half * 4 + qq;
        __m512i wlo = expand_nibbles(w + (size_t)quad * 32);
        __m512i whi = _mm512_and_si512(
            _mm512_srlv_epi32(
                _mm512_shuffle_epi8(hirec, _mm512_load_si512(shuf_idx[qq])),
                field_sh),
            mask03);
        __m512i wv = _mm512_or_si512(wlo, _mm512_slli_epi16(whi, 4));
        for (int t = 0; t < TT; ++t) {
          int32_t xquad;
          std::memcpy(&xquad, acts[t]->q.data() + quad * 4, 4);
          acci[t] = _mm512_dpbusd_epi32(acci[t], wv,
                                        _mm512_set1_epi32(xquad));
        }
      }
      __m512 scale = _mm512_mul_ps(
          dvec, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                    _mm_loadu_si128((const __m128i*)(sc + h * 16)))));
      for (int t = 0; t < TT; ++t) {
        float xs = acts[t]->scales[half / 2];
        __m512i acci_c = _mm512_sub_epi32(
            acci[t], _mm512_set1_epi32(32 * acts[t]->sums16[half]));
        accf[t] = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                                  _mm512_cvtepi32_ps(acci_c), accf[t]);
      }
    }
  }
  int r0 = g * 16, cnt = std::min(16, m.rows - r0);
  for (int t = 0; t < TT; ++t) {
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, accf[t]);
    float* y = Y + (size_t)(yidx ? yidx[t] : t) * y_stride + r0;
    for (int r = 0; r < cnt; ++r) y[r] = tmp[r];
  }
}

template <int TT>
inline void repacked_rowgroup_gemm(const RepackedView& m, const ActQ* const* acts,
                                   int g, float* Y, const int* yidx,
                                   int y_stride) {
  const int quads = m.cols / 4, halves = m.cols / 16;
  const uint8_t* w = m.w + (size_t)g * quads * 64;
  __m512 accf[TT];
  for (int t = 0; t < TT; ++t) accf[t] = _mm512_setzero_ps();
  for (int h = 0; h < halves; ++h) {
    __m512i acci[TT];
    for (int t = 0; t < TT; ++t) acci[t] = _mm512_setzero_si512();
#pragma GCC unroll 4
    for (int qq = 0; qq < 4; ++qq) {
      int quad = h * 4 + qq;
      __m512i wv = _mm512_loadu_si512(w + (size_t)quad * 64);
      for (int t = 0; t < TT; ++t) {
        int32_t xquad;
        std::memcpy(&xquad, acts[t]->q.data() + quad * 4, 4);
        acci[t] = _mm512_dpbusd_epi32(acci[t], wv, _mm512_set1_epi32(xquad));
      }
    }
    __m512 scale = _mm512_cvtph_ps(_mm256_loadu_si256(
        (const __m256i*)(m.sc + ((size_t)g * halves + h) * 16)));
    __m512 corr = _mm512_cvtph_ps(_mm256_loadu_si256(
        (const __m256i*)(m.corr + ((size_t)g * halves + h) * 16)));
    for (int t = 0; t < TT; ++t) {
      float xs = acts[t]->scales[h / 2];
      accf[t] = _mm512_fmadd_ps(_mm512_mul_ps(scale, _mm512_set1_ps(xs)),
                                _mm512_cvtepi32_ps(acci[t]), accf[t]);
      accf[t] = _mm512_fnmadd_ps(
          corr, _mm512_set1_ps(xs * (float)acts[t]->sums16[h]), accf[t]);
    }
  }
  int r0 = g * 16, cnt = std::min(16, m.rows - r0);
  for (int t = 0; t < TT; ++t) {
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, accf[t]);
    float* y = Y + (size_t)(yidx ? yidx[t] : t) * y_stride + r0;
    for (int r = 0; r < cnt; ++r) y[r] = tmp[r];
  }
}

// Native-layout grouped rows: one row, TT tokens, weight expansion
// shared across the tile. Mirrors q4k_row/q6k_row accumulation.
template <int TT>
inline void native_row_gemm(GgufType type, const ActQ* const* acts,
                            const uint8_t* row, int cols, float* Y,
                            const int* yidx, int y_stride, int r) {
  __m512 accf[TT];
  float corr[TT];
  for (int t = 0; t < TT; ++t) { accf[t] = _mm512_setzero_ps(); corr[t] = 0.f; }
  const int blocks = cols / 256;
  if (type == GgufType::Q4_K) {
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    for (int b = 0; b < blocks; ++b) {
      const uint8_t* s = row + (size_t)b * 144;
      float d = f16v(s), dmin = f16v(s + 2);
      const uint8_t* scales = s + 4;
      const uint8_t* qs = s + 16;
      for (int p = 0; p < 4; ++p) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_v(2 * p, scales, sc0, mn0);
        get_scale_min_k4_v(2 * p + 1, scales, sc1, mn1);
        __m256i packed = _mm256_loadu_si256((const __m256i*)(qs + p * 32));
        __m512i w = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(packed, mask0f)),
            _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f), 1);
        int blk = b * 8 + 2 * p;
        for (int t = 0; t < TT; ++t) {
          __m512i xv = _mm512_loadu_si512(acts[t]->q.data() + blk * 32);
          __m512i prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv);
          float s0 = acts[t]->scales[blk] * d * sc0;
          float s1 = acts[t]->scales[blk + 1] * d * sc1;
          __m512 scalev = _mm512_set_ps(s1, s1, s1, s1, s1, s1, s1, s1,
                                        s0, s0, s0, s0, s0, s0, s0, s0);
          accf[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), scalev, accf[t]);
          corr[t] += acts[t]->scales[blk] * dmin * mn0 * (float)acts[t]->sums[blk] +
                     acts[t]->scales[blk + 1] * dmin * mn1 *
                         (float)acts[t]->sums[blk + 1];
        }
      }
    }
  } else {  // Q6_K
    const __m512i mask0f = _mm512_set1_epi8(0x0f);
    const __m512i mask03 = _mm512_set1_epi8(0x03);
    const __m512i sh02 = _mm512_set_epi16(
        2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);
    const __m512i sh46 = _mm512_set_epi16(
        6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6, 4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4);
    for (int b = 0; b < blocks; ++b) {
      const uint8_t* s = row + (size_t)b * 210;
      const uint8_t* ql = s;
      const uint8_t* qh = s + 128;
      const int8_t* sc = (const int8_t*)(s + 192);
      float d = f16v(s + 208);
      for (int n = 0; n < 2; ++n) {
        __m512i qlv = _mm512_loadu_si512(ql + n * 64);
        __m256i qh256 = _mm256_loadu_si256((const __m256i*)(qh + n * 32));
        __m512i qhv =
            _mm512_inserti64x4(_mm512_castsi256_si512(qh256), qh256, 1);
        __m512i ws[2];
        ws[0] = _mm512_or_si512(
            _mm512_and_si512(qlv, mask0f),
            _mm512_slli_epi16(
                _mm512_and_si512(_mm512_srlv_epi16(qhv, sh02), mask03), 4));
        ws[1] = _mm512_or_si512(
            _mm512_and_si512(_mm512_srli_epi16(qlv, 4), mask0f),
            _mm512_slli_epi16(
                _mm512_and_si512(_mm512_srlv_epi16(qhv, sh46), mask03), 4));
        for (int g = 0; g < 2; ++g) {
          int col = b * 256 + n * 128 + g * 64;
          int blk = col / 32;
          for (int t = 0; t < TT; ++t) {
            __m512i xv = _mm512_loadu_si512(acts[t]->q.data() + col);
            __m512i prod =
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), ws[g], xv);
            float s0 = acts[t]->scales[blk] * d * sc[n * 8 + g * 4];
            float s1 = acts[t]->scales[blk] * d * sc[n * 8 + g * 4 + 1];
            float s2 = acts[t]->scales[blk + 1] * d * sc[n * 8 + g * 4 + 2];
            float s3 = acts[t]->scales[blk + 1] * d * sc[n * 8 + g * 4 + 3];
            __m512 scalev = _mm512_set_ps(s3, s3, s3, s3, s2, s2, s2, s2,
                                          s1, s1, s1, s1, s0, s0, s0, s0);
            accf[t] =
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(prod), scalev, accf[t]);
            corr[t] += 32.f * (s0 * (float)acts[t]->sums16[col / 16] +
                               s1 * (float)acts[t]->sums16[col / 16 + 1] +
                               s2 * (float)acts[t]->sums16[col / 16 + 2] +
                               s3 * (float)acts[t]->sums16[col / 16 + 3]);
          }
        }
      }
    }
  }
  for (int t = 0; t < TT; ++t)
    Y[(size_t)(yidx ? yidx[t] : t) * y_stride + r] =
        _mm512_reduce_add_ps(accf[t]) - corr[t];
}

template <int TT>
inline void gemm_unit_ptrs(const GemmJob& jb, const ActQ* const* acts, int unit) {
  if (!jb.compact_view.empty()) {
    if (jb.compact_view.type == GgufType::Q6_K)
      compact_q6k_rowgroup_gemm<TT>(jb.compact_view, acts, unit, jb.Y,
                                    jb.y_tok_idx, jb.y_stride);
    else
      compact_q4k_rowgroup_gemm<TT>(jb.compact_view, acts, unit, jb.Y,
                                    jb.y_tok_idx, jb.y_stride);
  } else if (!jb.repacked_view.empty()) {
    repacked_rowgroup_gemm<TT>(jb.repacked_view, acts, unit, jb.Y,
                               jb.y_tok_idx, jb.y_stride);
  } else {
    size_t row_bytes = (size_t)(jb.cols / gguf_block_elems(jb.type)) *
                       gguf_block_bytes(jb.type);
    native_row_gemm<TT>(jb.type, acts, jb.data + (size_t)unit * row_bytes,
                        jb.cols, jb.Y, jb.y_tok_idx, jb.y_stride, unit);
  }
}

}  // namespace

bool gguf_gemm_fused(const std::vector<GemmJob>& jobs) {
  if (jobs.empty()) return true;
  for (const auto& jb : jobs) {
    if (jb.T <= 0) continue;
    if (!jb.compact_view.empty() || !jb.repacked_view.empty()) continue;
    if ((jb.type != GgufType::Q4_K && jb.type != GgufType::Q6_K) ||
        jb.cols % 256 != 0 || !jb.data)
      return false;
  }
  // Quantize each distinct activation row once (gate/up and q/k/v
  // jobs share rows), keyed by row pointer + cols. Collection is
  // serial (pointer dedup), quantization parallel: for a 600-token
  // Glimmer prefill this is ~18M elements per layer, which serially
  // rivalled the GEMM itself.
  std::vector<ActQ> act_store;
  std::vector<std::vector<const ActQ*>> job_acts(jobs.size());
  {
    std::vector<std::pair<const float*, int>> seen;  // (row, cols)
    std::vector<std::vector<int>> job_act_idx(jobs.size());
    for (size_t j = 0; j < jobs.size(); ++j) {
      const GemmJob& jb = jobs[j];
      job_act_idx[j].reserve(jb.T > 0 ? jb.T : 0);
      for (int t = 0; t < jb.T; ++t) {
        const float* row =
            jb.X + (size_t)(jb.tok_idx ? jb.tok_idx[t] : t) * jb.x_stride;
        int found = -1;
        for (int i = (int)seen.size() - 1; i >= 0; --i)
          if (seen[i].first == row && seen[i].second == jb.cols) {
            found = i;
            break;
          }
        if (found < 0) {
          found = (int)seen.size();
          seen.push_back({row, jb.cols});
        }
        job_act_idx[j].push_back(found);
      }
    }
    act_store.resize(seen.size());
#pragma omp parallel for schedule(static) if (seen.size() > 8)
    for (size_t i = 0; i < seen.size(); ++i)
      act_store[i] = quantize_act(seen[i].first, seen[i].second);
    for (size_t j = 0; j < jobs.size(); ++j) {
      job_acts[j].reserve(job_act_idx[j].size());
      for (int idx : job_act_idx[j]) job_acts[j].push_back(&act_store[idx]);
    }
  }
  // Work units: (job, token tile, row-group|row). Tiles of <=8 tokens
  // keep weight expansion amortized while bounding register pressure.
  struct Unit { int job, tile_begin, tile_len, idx; };
  std::vector<Unit> units;
  for (size_t j = 0; j < jobs.size(); ++j) {
    const GemmJob& jb = jobs[j];
    if (jb.T <= 0) continue;
    int nunits = (!jb.compact_view.empty() || !jb.repacked_view.empty())
                     ? (jb.rows + 15) / 16
                     : jb.rows;
    for (int tb = 0; tb < jb.T; tb += 8) {
      int tl = std::min(8, jb.T - tb);
      for (int u = 0; u < nunits; ++u)
        units.push_back({(int)j, tb, tl, u});
    }
  }
#pragma omp parallel for schedule(static)
  for (size_t ui = 0; ui < units.size(); ++ui) {
    const Unit& un = units[ui];
    GemmJob jb = jobs[un.job];
    // Tile-local view: shift token selection into the tile.
    const ActQ* acts_arr[8];
    for (int t = 0; t < un.tile_len; ++t)
      acts_arr[t] = job_acts[un.job][un.tile_begin + t];
    // y_tok_idx must be tile-local too; synthesize via offset pointer
    // when present, else bake the tile offset into Y.
    if (jb.y_tok_idx) {
      jb.y_tok_idx += un.tile_begin;
    } else {
      jb.Y += (size_t)un.tile_begin * jb.y_stride;
    }
    jb.T = un.tile_len;
    switch (un.tile_len) {
      case 8: gemm_unit_ptrs<8>(jb, acts_arr, un.idx); break;
      case 7: gemm_unit_ptrs<7>(jb, acts_arr, un.idx); break;
      case 6: gemm_unit_ptrs<6>(jb, acts_arr, un.idx); break;
      case 5: gemm_unit_ptrs<5>(jb, acts_arr, un.idx); break;
      case 4: gemm_unit_ptrs<4>(jb, acts_arr, un.idx); break;
      case 3: gemm_unit_ptrs<3>(jb, acts_arr, un.idx); break;
      case 2: gemm_unit_ptrs<2>(jb, acts_arr, un.idx); break;
      default: gemm_unit_ptrs<1>(jb, acts_arr, un.idx); break;
    }
  }
  return true;
}


bool gguf_gemv_fused(const std::vector<GemvJob>& jobs) {
  if (jobs.empty()) return true;
  // Quantize each distinct activation once, up front.
  std::vector<std::pair<const float*, ActQ>> cache;
  cache.reserve(jobs.size());  // acts[] holds pointers into cache
  std::vector<const ActQ*> acts(jobs.size());
  for (size_t j = 0; j < jobs.size(); ++j) {
    if (jobs[j].repacked || !jobs[j].repacked_view.empty() ||
        !jobs[j].compact_view.empty()) {
      if (jobs[j].repacked && jobs[j].repacked->empty()) return false;
    } else if (jobs[j].type == GgufType::Q8_0 ? jobs[j].cols % 32 != 0
               : (jobs[j].type != GgufType::Q4_K &&
                  jobs[j].type != GgufType::Q6_K) ||
                     jobs[j].cols % 256 != 0) {
      // Unsupported in the fused kernel: run every job through the
      // generic path instead of silently dropping the projections.
      bool ok = true;
      for (auto& jb : jobs)
        ok = gguf_gemv(jb.type, jb.data, jb.rows, jb.cols, jb.x, jb.y) && ok;
      return ok;
    }
    acts[j] = &act_for(jobs[j].x, jobs[j].cols, cache);
  }
  // One parallel region over all jobs' units (16-row groups for
  // repacked jobs, single rows for native), split into contiguous
  // per-thread ranges so weight streaming stays sequential. No
  // per-unit index arrays: each thread walks job boundaries itself.
  std::vector<int> job_units(jobs.size());
  int total = 0;
  for (size_t j = 0; j < jobs.size(); ++j) {
    job_units[j] = (jobs[j].repacked || !jobs[j].repacked_view.empty() ||
                    !jobs[j].compact_view.empty())
                       ? (jobs[j].rows + 15) / 16 : jobs[j].rows;
    total += job_units[j];
  }
#pragma omp parallel
  {
#ifdef _OPENMP
    int tid = omp_get_thread_num(), nth = omp_get_num_threads();
#else
    int tid = 0, nth = 1;
#endif
    int begin = (int)((int64_t)total * tid / nth);
    int end = (int)((int64_t)total * (tid + 1) / nth);
    int job = 0, job_begin = 0;
    while (job + 1 < (int)jobs.size() &&
           job_begin + job_units[job] <= begin) {
      job_begin += job_units[job];
      ++job;
    }
    for (int u = begin; u < end; ++u) {
      while (u >= job_begin + job_units[job]) {
        job_begin += job_units[job];
        ++job;
      }
      const GemvJob& jb = jobs[job];
      int idx = u - job_begin;
      if (!jb.compact_view.empty()) {
        compact_rowgroup(jb.compact_view, *acts[job], idx, jb.y);
      } else if (jb.repacked || !jb.repacked_view.empty()) {
        repacked_rowgroup(jb.repacked ? jb.repacked->view()
                                      : jb.repacked_view,
                          *acts[job], idx, jb.y);
      } else {
        size_t row_bytes = (size_t)(jb.cols / gguf_block_elems(jb.type)) *
                           gguf_block_bytes(jb.type);
        jb.y[idx] = native_row(jb.type, *acts[job],
                               jb.data + (size_t)idx * row_bytes, jb.cols);
      }
    }
  }
  return true;
}

}  // namespace fluxcore

#elif defined(__aarch64__)
// NEON kernels live in gemv_neon.cpp and provide every symbol below.
// (This TU is empty on aarch64.)
#else  // other arch: scalar fallback.
// cpu_has_fast_kernels() is false here, so these are link stubs only;
// gguf_gemv falls back to its dequantize path when gguf_gemv_fast
// returns false.
#include "fluxcore/gemv.h"
#include "fluxcore/gguf.h"
namespace fluxcore {
void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X, float* Y, int y_stride);
void gemv_vnni(const MatrixView& W, const QuantizedActivation& x, float* y) { gemv_scalar(W, x, y); }
void gemm_vnni(const MatrixView& W, const QuantizedActivationBatch& X, float* Y, int y_stride) {
  gemm_scalar(W, X, Y, y_stride);
}
bool gguf_gemv_fast(GgufType, const uint8_t*, int, int, const float*, float*) { return false; }
bool gguf_repack(GgufType, const uint8_t*, int, int, RepackedMatrix&) { return false; }
bool gguf_gemv_repacked_view(const RepackedView&, const float*, float*) { return false; }
bool gguf_gemv_repacked(const RepackedMatrix&, const float*, float*) { return false; }
bool gguf_repack_compact(GgufType, const uint8_t*, int, int, CompactMatrix&) { return false; }
bool gguf_gemv_compact_view(const CompactView&, const float*, float*) { return false; }
bool gguf_gemv_compact(const CompactMatrix&, const float*, float*) { return false; }
bool gguf_gemm_fused(const std::vector<GemmJob>&) { return false; }
bool gguf_gemv_fused(const std::vector<GemvJob>& jobs) {
  bool ok = true;
  for (auto& j : jobs) ok = gguf_gemv(j.type, j.data, j.rows, j.cols, j.x, j.y) && ok;
  return ok;
}
}  // namespace fluxcore
#endif
