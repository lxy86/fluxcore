// ARM NEON kernels (Apple Silicon / aarch64 Linux).
//
// Baseline: FEAT_DotProd (sdot), present on every Apple Silicon chip
// and most Armv8.2+ server cores; this TU is compiled with
// -march=armv8.2-a+dotprod+fp16 (Linux) / -mcpu=apple-m1 (macOS) and
// dispatched only when cpu_has_neon() reports DotProd. FEAT_I8MM
// (smmla, Apple M1+) is detected at runtime and used by one
// target-attributed GEMM tile; everything else needs only DotProd.
//
// Mixed-sign dots: USDOT is part of FEAT_I8MM, not DotProd, so the
// unsigned weight codes (Q4_K/Q6_K/R16/compact) are biased to signed
// with a xor 0x80 (code-128) and dotted with SDOT; the exact integer
// result is recovered with a +128*sum(x) correction, mirroring the
// VNNI path's offset correction. One extra veor per weight vector is
// the only cost vs USDOT, and the kernels stay bandwidth-bound.
//
// Layouts are shared with x86 unchanged: the R16 and compact 16-row
// interleaves and the .fluxrepack sidecar format are arch-neutral
// (little-endian, no ISA-specific packing), so a sidecar built on
// x86 is readable on arm64 and vice versa. NEON consumes a 16-row
// group as four 4-row SDOT-lane ops (128-bit vectors vs AVX-512's
// single 512-bit vpdpbusd).
#if defined(__aarch64__)
#include <arm_neon.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include "fluxcore/gemv.h"
#include "fluxcore/gguf.h"

namespace fluxcore {
namespace {

// sdot of 16 unsigned weight codes with 16 signed activations,
// returned as a 4-lane partial (exact code dot = lanes + 128*xsum).
inline int32x4_t dot16_u8_s8(uint8x16_t w, int8x16_t x) {
  int8x16_t ws = vreinterpretq_s8_u8(veorq_u8(w, vdupq_n_u8(0x80)));
  return vdotq_s32(vdupq_n_s32(0), ws, x);
}
inline int hsum_s32(int32x4_t v) { return vaddvq_s32(v); }

// 4 rows x 4 cols: w holds rows r..r+3, each row's 4 codes contiguous;
// xrep repeats the activation quad in all four lanes. Lane i of the
// result is row r+i's signed-biased dot; add 128*sum(xquad) per row
// for the exact unsigned-code dot.
inline int32x4_t dot4rows_u8_s8(int32x4_t acc, uint8x16_t w, int8x16_t xrep) {
  int8x16_t ws = vreinterpretq_s8_u8(veorq_u8(w, vdupq_n_u8(0x80)));
  return vdotq_laneq_s32(acc, ws, xrep, 0);
}
inline int8x16_t xquad_rep(const int8_t* xq) {
  uint32_t v;
  std::memcpy(&v, xq, 4);
  return vreinterpretq_s8_u32(vdupq_n_u32(v));
}

inline float32x4_t cvt_f16x4(const uint16_t* p) {
  return vcvt_f32_f16(vld1_f16(reinterpret_cast<const float16_t*>(p)));
}
inline float32x4_t cvt_u8x4(const uint8_t* p) {
  uint8x8_t v = vld1_u8(p);
  return vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(v))));
}
inline float32x4_t cvt_i8x4(const int8_t* p) {
  int8x8_t v = vld1_s8(p);
  return vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(v))));
}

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
inline uint16_t f32_to_f16(float f) {
  // float16_t is an arithmetic type (__fp16): converting it to
  // uint16_t truncates the value, it does not reinterpret the bits.
  __fp16 h = (__fp16)f;
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}

// Exact dot of 32 unsigned codes (two 16B halves) with activations.
inline int dot32_u8_s8(uint8x16_t w0, uint8x16_t w1, const int8_t* xq,
                       int xsum) {
  int32x4_t acc = dot16_u8_s8(w0, vld1q_s8(xq));
  acc = vaddq_s32(acc, dot16_u8_s8(w1, vld1q_s8(xq + 16)));
  return hsum_s32(acc) + 128 * xsum;
}

float q4k_row(const ActQ& a, const uint8_t* row, int blocks_per_row) {
  float acc = 0.f, corr = 0.f;
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* s = row + (size_t)b * 144;
    float d = f16v(s), dmin = f16v(s + 2);
    const uint8_t* scales = s + 4;
    const uint8_t* qs = s + 16;
    for (int p = 0; p < 4; ++p) {
      uint8_t sc0, mn0, sc1, mn1;
      get_scale_min_k4_v(2 * p, scales, sc0, mn0);
      get_scale_min_k4_v(2 * p + 1, scales, sc1, mn1);
      uint8x16_t pk0 = vld1q_u8(qs + p * 32);
      uint8x16_t pk1 = vld1q_u8(qs + p * 32 + 16);
      int blk = b * 8 + 2 * p;
      int dot0 = dot32_u8_s8(vandq_u8(pk0, mask0f), vandq_u8(pk1, mask0f),
                             a.q.data() + blk * 32, a.sums[blk]);
      int dot1 = dot32_u8_s8(vshrq_n_u8(pk0, 4), vshrq_n_u8(pk1, 4),
                             a.q.data() + (blk + 1) * 32, a.sums[blk + 1]);
      acc += a.scales[blk] * d * sc0 * (float)dot0 +
             a.scales[blk + 1] * d * sc1 * (float)dot1;
      corr += a.scales[blk] * dmin * mn0 * (float)a.sums[blk] +
              a.scales[blk + 1] * dmin * mn1 * (float)a.sums[blk + 1];
    }
  }
  return acc - corr;
}

float q6k_row(const ActQ& a, const uint8_t* row, int blocks_per_row) {
  float acc = 0.f;
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  const uint8x16_t mask03 = vdupq_n_u8(0x03);
  for (int b = 0; b < blocks_per_row; ++b) {
    const uint8_t* s = row + (size_t)b * 210;
    const uint8_t* ql = s;
    const uint8_t* qh = s + 128;
    const int8_t* sc = (const int8_t*)(s + 192);
    float d = f16v(s + 208);
    // 16 chunks of 16 columns. Chunk c of a 128-col half: ql segment
    // and nibble side, qh segment and 2-bit field (see gguf layout
    // notes in the VNNI TU's expand_row).
    for (int n = 0; n < 2; ++n) {
      for (int c = 0; c < 8; ++c) {
        int ql_off = n * 64 + (c % 4) * 16 + (c / 4) * 0;  // see below
        // c: 0,1 -> ql[0:32] low; 2,3 -> ql[32:64] low;
        //    4,5 -> ql[0:32] high; 6,7 -> ql[32:64] high
        ql_off = n * 64 + ((c / 2) % 2) * 32 + (c % 2) * 16;
        uint8x16_t qlv = vld1q_u8(ql + ql_off);
        uint8x16_t lo = (c < 4) ? vandq_u8(qlv, mask0f) : vshrq_n_u8(qlv, 4);
        int qh_off = n * 32 + (c % 2) * 16;
        int shift = (c / 2) * 2;
        uint8x16_t qhv = vld1q_u8(qh + qh_off);
        uint8x16_t hi = vandq_u8(vshlq_u8(qhv, vdupq_n_s8((int8_t)-shift)),
                                 mask03);
        uint8x16_t w = vorrq_u8(lo, vshlq_n_u8(hi, 4));
        int col = b * 256 + n * 128 + c * 16;
        int blk = col / 32;
        int dot = hsum_s32(dot16_u8_s8(w, vld1q_s8(a.q.data() + col))) +
                  128 * a.sums16[col / 16];
        float scale = a.scales[blk] * d * sc[n * 8 + c];
        acc += scale * (float)(dot - 32 * a.sums16[col / 16]);
      }
    }
  }
  return acc;
}

float q8_row(const ActQ& a, const uint8_t* row, int cols) {
  float acc = 0.f;
  int nb = cols / 32;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* s = row + (size_t)b * 34;
    int8x16_t w0 = vld1q_s8((const int8_t*)(s + 2));
    int8x16_t w1 = vld1q_s8((const int8_t*)(s + 18));
    int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a.q.data() + b * 32));
    p = vdotq_s32(p, w1, vld1q_s8(a.q.data() + b * 32 + 16));
    acc += f16v(s) * a.scales[b] * (float)hsum_s32(p);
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

// Expand one row of Q4_K/Q6_K to uint8 codes; fill per-16 scale/corr.
// (Arch-neutral; mirrors the VNNI TU so layouts stay identical.)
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

// 16-row group accumulators: accf[k] = rows 4k..4k+3.
struct Acc16 {
  float32x4_t v[4];
  Acc16() { v[0] = v[1] = v[2] = v[3] = vdupq_n_f32(0.f); }
  void store(float* y, int rows_left) const {
    alignas(16) float tmp[16];
    for (int k = 0; k < 4; ++k) vst1q_f32(tmp + k * 4, v[k]);
    int cnt = std::min(16, rows_left);
    for (int r = 0; r < cnt; ++r) y[r] = tmp[r];
  }
};

// accf += scale*xs*acci_signed + (128*scale - corr)*xs*xsum16
inline void apply16(Acc16& accf, const int32x4_t acci[4],
                    const float32x4_t scale[4], const float32x4_t corr[4],
                    float xs, int xsum16) {
  float32x4_t xs_v = vdupq_n_f32(xs);
  float32x4_t xsum_v = vdupq_n_f32(xs * (float)xsum16);
  for (int k = 0; k < 4; ++k) {
    accf.v[k] = vfmaq_f32(accf.v[k], vmulq_f32(scale[k], xs_v),
                          vcvtq_f32_s32(acci[k]));
    float32x4_t c = vsubq_f32(vmulq_n_f32(scale[k], 128.f), corr[k]);
    accf.v[k] = vfmaq_f32(accf.v[k], c, xsum_v);
  }
}

void repacked_rowgroup(const RepackedView& m, const ActQ& a, int g, float* y) {
  const int quads = m.cols / 4, halves = m.cols / 16;
  const uint8_t* w = m.w + (size_t)g * quads * 64;
  Acc16 accf;
  for (int h = 0; h < halves; ++h) {
    int32x4_t acci[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                         vdupq_n_s32(0)};
    for (int qq = 0; qq < 4; ++qq) {
      int quad = h * 4 + qq;
      const uint8_t* rec = w + (size_t)quad * 64;
      int8x16_t xr = xquad_rep(a.q.data() + quad * 4);
      for (int k = 0; k < 4; ++k)
        acci[k] = dot4rows_u8_s8(acci[k], vld1q_u8(rec + k * 16), xr);
    }
    float32x4_t scale[4], corr[4];
    const uint16_t* scp = m.sc + ((size_t)g * halves + h) * 16;
    const uint16_t* cop = m.corr + ((size_t)g * halves + h) * 16;
    for (int k = 0; k < 4; ++k) {
      scale[k] = cvt_f16x4(scp + k * 4);
      corr[k] = cvt_f16x4(cop + k * 4);
    }
    apply16(accf, acci, scale, corr, a.scales[h / 2], a.sums16[h]);
  }
  accf.store(y + g * 16, m.rows - g * 16);
}

// Expand a 32-byte compact record into four 4-row code vectors
// (rows 0-3, 4-7 from low nibbles; 8-11, 12-15 from high nibbles).
inline void expand_nibbles16(const uint8_t* p, uint8x16_t out[4]) {
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  uint8x16_t pk0 = vld1q_u8(p);
  uint8x16_t pk1 = vld1q_u8(p + 16);
  out[0] = vandq_u8(pk0, mask0f);
  out[1] = vandq_u8(pk1, mask0f);
  out[2] = vshrq_n_u8(pk0, 4);
  out[3] = vshrq_n_u8(pk1, 4);
}

void compact_q4k_rowgroup(const CompactView& m, const ActQ& a, int g,
                          float* y) {
  const int quads = m.cols / 4, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 320;
  Acc16 accf;
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 320;
    float32x4_t dvec[4], dminvec[4];
    for (int k = 0; k < 4; ++k) {
      dvec[k] = cvt_f16x4((const uint16_t*)(mb + k * 8));
      dminvec[k] = cvt_f16x4((const uint16_t*)(mb + 32 + k * 8));
    }
    const uint8_t* sc = mb + 64;   // [8][16]
    const uint8_t* mn = mb + 192;  // [8][16]
    for (int j = 0; j < 8; ++j) {
      int32x4_t acci[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                           vdupq_n_s32(0)};
      for (int qq = 0; qq < 8; ++qq) {
        int quad = b * 64 + j * 8 + qq;
        uint8x16_t wv[4];
        expand_nibbles16(w + (size_t)quad * 32, wv);
        int8x16_t xr = xquad_rep(a.q.data() + quad * 4);
        for (int k = 0; k < 4; ++k) acci[k] = dot4rows_u8_s8(acci[k], wv[k], xr);
      }
      float32x4_t scale[4], corr[4];
      for (int k = 0; k < 4; ++k) {
        scale[k] = vmulq_f32(dvec[k], cvt_u8x4(sc + j * 16 + k * 4));
        corr[k] = vmulq_f32(dminvec[k], cvt_u8x4(mn + j * 16 + k * 4));
      }
      // sums are per-32 here; apply16's correction uses the same sum
      // for the whole sub-block, which is exactly the 32 columns.
      apply16(accf, acci, scale, corr, a.scales[b * 8 + j],
              a.sums[b * 8 + j]);
    }
  }
  accf.store(y + g * 16, m.rows - g * 16);
}

void compact_q6k_rowgroup(const CompactView& m, const ActQ& a, int g,
                          float* y) {
  const int quads = m.cols / 4, halves = m.cols / 16, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* hi = m.hi + (size_t)g * halves * 64;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 288;
  // tbl indices replicating quad qq's 4 hi bytes across 4 rows.
  static const uint8_t tbl_idx[4][16] = {
      {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3},
      {4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7},
      {8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11},
      {12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15}};
  const int8x16_t field_sh = vld1q_s8(
      (const int8_t*)"\x00\x00\x00\x00\xfe\xfe\xfe\xfe\xfc\xfc\xfc\xfc\xfa\xfa\xfa\xfa");
  const uint8x16_t mask03 = vdupq_n_u8(0x03);
  Acc16 accf;
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 288;
    float32x4_t dvec[4];
    for (int k = 0; k < 4; ++k)
      dvec[k] = cvt_f16x4((const uint16_t*)(mb + k * 8));
    const int8_t* sc = (const int8_t*)(mb + 32);  // [16][16]
    for (int h = 0; h < 16; ++h) {
      int half = b * 16 + h;
      const uint8_t* hirec = hi + (size_t)half * 64;
      int32x4_t acci[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                           vdupq_n_s32(0)};
      for (int qq = 0; qq < 4; ++qq) {
        int quad = half * 4 + qq;
        uint8x16_t wv[4];
        expand_nibbles16(w + (size_t)quad * 32, wv);
        int8x16_t xr = xquad_rep(a.q.data() + quad * 4);
        uint8x16_t idx = vld1q_u8(tbl_idx[qq]);
        for (int k = 0; k < 4; ++k) {
          uint8x16_t lane = vld1q_u8(hirec + k * 16);
          uint8x16_t hiv = vandq_u8(
              vshlq_u8(vqtbl1q_u8(lane, idx), field_sh), mask03);
          wv[k] = vorrq_u8(wv[k], vshlq_n_u8(hiv, 4));
          acci[k] = dot4rows_u8_s8(acci[k], wv[k], xr);
        }
      }
      // value = (code - 32) * scale; signed-biased dot needs
      // code_dot - 32*sum = acci + (128-32)*sum.
      float xs = a.scales[half / 2];
      float32x4_t xs_v = vdupq_n_f32(xs);
      float32x4_t corr_v = vdupq_n_f32(xs * 96.f * (float)a.sums16[half]);
      for (int k = 0; k < 4; ++k) {
        float32x4_t scale =
            vmulq_f32(dvec[k], cvt_i8x4(sc + h * 16 + k * 4));
        accf.v[k] = vfmaq_f32(accf.v[k], vmulq_f32(scale, xs_v),
                              vcvtq_f32_s32(acci[k]));
        accf.v[k] = vfmaq_f32(accf.v[k], scale, corr_v);
      }
    }
  }
  accf.store(y + g * 16, m.rows - g * 16);
}

inline void compact_rowgroup(const CompactView& m, const ActQ& a, int g,
                             float* y) {
  if (m.type == GgufType::Q6_K) compact_q6k_rowgroup(m, a, g, y);
  else compact_q4k_rowgroup(m, a, g, y);
}

}  // namespace

// ---- int8 block GEMV / GEMM ----
void gemv_neon(const MatrixView& W, const QuantizedActivation& x, float* y) {
  const int nb = W.cols / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    float acc = 0.f;
    for (int b = 0; b < nb; ++b) {
      int32x4_t p = vdotq_s32(vdupq_n_s32(0), vld1q_s8(w + b * kBlock),
                              vld1q_s8(x.q.data() + b * kBlock));
      p = vdotq_s32(p, vld1q_s8(w + b * kBlock + 16),
                    vld1q_s8(x.q.data() + b * kBlock + 16));
      acc += ws[b] * x.scales[b] * (float)hsum_s32(p);
    }
    y[r] = acc;
  }
}

namespace {

// SDOT GEMM: per row, weights for a block load once and dot against
// every token (activations stay in L1/L2 across rows).
void gemm_neon_sdot(const MatrixView& W, const QuantizedActivationBatch& X,
                    float* Y, int y_stride) {
  const int nb = W.cols / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols * X.T >= (1u << 21))
  for (int r = 0; r < W.rows; ++r) {
    const int8_t* w = W.w + (size_t)r * W.cols;
    const float* ws = W.scales + (size_t)r * nb;
    // Token accumulators on stack for small T, heap otherwise.
    float stack_acc[64];
    std::vector<float> heap_acc;
    float* acc = stack_acc;
    if (X.T > 64) { heap_acc.assign(X.T, 0.f); acc = heap_acc.data(); }
    else std::memset(acc, 0, X.T * sizeof(float));
    for (int b = 0; b < nb; ++b) {
      int8x16_t w0 = vld1q_s8(w + b * kBlock);
      int8x16_t w1 = vld1q_s8(w + b * kBlock + 16);
      float wsc = ws[b];
      for (int t = 0; t < X.T; ++t) {
        const int8_t* xq = X.q.data() + (size_t)t * X.n + b * kBlock;
        int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xq));
        p = vdotq_s32(p, w1, vld1q_s8(xq + 16));
        acc[t] += wsc * X.scales[(size_t)t * nb + b] * (float)hsum_s32(p);
      }
    }
    for (int t = 0; t < X.T; ++t) Y[(size_t)t * y_stride + r] = acc[t];
  }
}

#if defined(__clang__)
// Clang AArch64 target features need the "+" spelling; noinline keeps
// the smmla body out of callers compiled without I8MM.
#define FLUXCORE_I8MM_TARGET __attribute__((target("+i8mm"), noinline))
#else
#define FLUXCORE_I8MM_TARGET \
  __attribute__((target("arch=armv8.2-a+dotprod+fp16+i8mm"), noinline))
#endif

// I8MM GEMM tile: 2 rows x 2 tokens per smmla. Activations are
// pre-packed per token pair / block / 8-column segment as
// [t0c0..t0c7, t1c0..t1c7] (the B operand layout smmla wants,
// verified against qemu: result lanes are [r0t0,r0t1,r1t0,r1t1]);
// weights load as two 8-byte row segments combined into one vector.
// Integer dots are exact; float accumulation order over blocks
// matches the scalar path (one FMA per block per output).
// One row pair per call; the OpenMP loop lives in the caller because
// clang's outlined parallel region does not inherit this function's
// target feature (smmla then fails to select on Apple clang + libomp).
FLUXCORE_I8MM_TARGET
void gemm_neon_i8mm_tile(const MatrixView& W,
                         const QuantizedActivationBatch& X,
                         const int8_t* packed, float* Y, int y_stride,
                         int nb, int r0) {
  const int npairs = (X.T + 1) / 2;
  {
    int rows_here = std::min(2, W.rows - r0);
    const int8_t* w0 = W.w + (size_t)r0 * W.cols;
    const int8_t* w1 = rows_here > 1 ? w0 + W.cols : w0;
    const float* ws0 = W.scales + (size_t)r0 * nb;
    const float* ws1 = rows_here > 1 ? ws0 + nb : ws0;
    for (int tp = 0; tp < npairs; ++tp) {
      int t0 = tp * 2;
      int toks_here = std::min(2, X.T - t0);
      float32x4_t accf = vdupq_n_f32(0.f);  // [r0t0, r0t1, r1t0, r1t1]
      const int8_t* B = packed + (size_t)tp * nb * 64;  // 32 cols x 2 tokens
      for (int b = 0; b < nb; ++b) {
        int32x4_t acci = vdupq_n_s32(0);
        for (int seg = 0; seg < 4; ++seg) {
          int8x16_t A = vcombine_s8(vld1_s8(w0 + b * kBlock + seg * 8),
                                    vld1_s8(w1 + b * kBlock + seg * 8));
          int8x16_t Bv = vld1q_s8(B + b * 64 + seg * 16);
          acci = vmmlaq_s32(acci, A, Bv);
        }
        float xs0 = X.scales[(size_t)t0 * nb + b];
        float xs1 = toks_here > 1 ? X.scales[(size_t)(t0 + 1) * nb + b] : 0.f;
        float32x4_t sc = {ws0[b] * xs0, ws0[b] * xs1, ws1[b] * xs0,
                          ws1[b] * xs1};
        accf = vfmaq_f32(accf, sc, vcvtq_f32_s32(acci));
      }
      alignas(16) float tmp[4];
      vst1q_f32(tmp, accf);
      Y[(size_t)t0 * y_stride + r0] = tmp[0];
      if (toks_here > 1) Y[(size_t)(t0 + 1) * y_stride + r0] = tmp[1];
      if (rows_here > 1) {
        Y[(size_t)t0 * y_stride + r0 + 1] = tmp[2];
        if (toks_here > 1) Y[(size_t)(t0 + 1) * y_stride + r0 + 1] = tmp[3];
      }
    }
  }
}

}  // namespace

void gemm_neon(const MatrixView& W, const QuantizedActivationBatch& X,
               float* Y, int y_stride) {
  if (X.T <= 0) return;
  if (!cpu_has_neon_i8mm() || X.T < 2) {
    gemm_neon_sdot(W, X, Y, y_stride);
    return;
  }
  const int nb = W.cols / kBlock;
  const int npairs = (X.T + 1) / 2;
  // Pack activations: [tp][b][seg][k][t] interleaved token pairs.
  std::vector<int8_t> packed((size_t)npairs * nb * 64, 0);
  for (int tp = 0; tp < npairs; ++tp) {
    for (int b = 0; b < nb; ++b) {
      int8_t* dst = packed.data() + ((size_t)tp * nb + b) * 64;
      for (int seg = 0; seg < 4; ++seg)
        for (int k = 0; k < 8; ++k) {
          int col = b * kBlock + seg * 8 + k;
          dst[seg * 16 + k] = X.q[(size_t)(tp * 2) * X.n + col];
          dst[seg * 16 + 8 + k] =
              tp * 2 + 1 < X.T ? X.q[(size_t)(tp * 2 + 1) * X.n + col] : 0;
        }
    }
  }
#pragma omp parallel for schedule(static) if ((size_t)W.rows * W.cols * X.T >= (1u << 21))
  for (int r0 = 0; r0 < W.rows; r0 += 2)
    gemm_neon_i8mm_tile(W, X, packed.data(), Y, y_stride, nb, r0);
}

// ---- GGUF fast path (native / R16 / compact / fused) ----
bool gguf_gemv_fast(GgufType type, const uint8_t* data, int rows, int cols,
                    const float* x, float* y) {
  if (type == GgufType::Q8_0 ? cols % 32 != 0
      : (type != GgufType::Q4_K && type != GgufType::Q6_K) || cols % 256 != 0)
    return false;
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
        uint8_t* meta = out.meta.data() +
                        (size_t)g * blocks * (type == GgufType::Q6_K ? 288 : 320);
        for (int b = 0; b < blocks; ++b) {
          const uint8_t* s = row + (size_t)b * bb;
          if (type == GgufType::Q4_K) {
            uint8_t* mb = meta + (size_t)b * 320;
            std::memcpy(mb + r * 2, s, 2);
            std::memcpy(mb + 32 + r * 2, s + 2, 2);
            for (int j = 0; j < 8; ++j) {
              uint8_t sc, mn;
              get_scale_min_k4_v(j, s + 4, sc, mn);
              mb[64 + j * 16 + r] = sc;
              mb[192 + j * 16 + r] = mn;
            }
          } else {
            uint8_t* mb = meta + (size_t)b * 288;
            std::memcpy(mb + r * 2, s + 208, 2);
            for (int h = 0; h < 16; ++h)
              mb[32 + h * 16 + r] = s[192 + h];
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
// Token-tiled (TT <= 4) versions of the rowgroup kernels above: each
// weight record is expanded once per tile instead of once per token,
// and gguf_gemm_fused runs every job's units in ONE OpenMP parallel
// region (the per-token GEMV loop it replaces forked a parallel
// region per expert per token). Accumulation order per token mirrors
// the GEMV kernels exactly, so results are bit-identical per token.
// SDOT is the grouped workhorse on both DotProd-only and I8MM
// machines: the 16-row interleaved layouts map to four 4-row SDOT
// lanes per token, and an smmla tile would need a weight transpose
// per tile that eats the amortization (smmla stays in the dense
// int8 GEMM above, where activations pack once per token pair).
namespace {

template <int TT>
inline void store16_gemm(const Acc16 accf[TT], int rows, int g, float* Y,
                         const int* yidx, int y_stride) {
  int r0 = g * 16, cnt = std::min(16, rows - r0);
  for (int t = 0; t < TT; ++t) {
    alignas(16) float tmp[16];
    for (int k = 0; k < 4; ++k) vst1q_f32(tmp + k * 4, accf[t].v[k]);
    float* y = Y + (size_t)(yidx ? yidx[t] : t) * y_stride + r0;
    for (int r = 0; r < cnt; ++r) y[r] = tmp[r];
  }
}

template <int TT>
void compact_q4k_rowgroup_gemm(const CompactView& m,
                               const ActQ* const* acts, int g, float* Y,
                               const int* yidx, int y_stride) {
  const int quads = m.cols / 4, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 320;
  Acc16 accf[TT];
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 320;
    float32x4_t dvec[4], dminvec[4];
    for (int k = 0; k < 4; ++k) {
      dvec[k] = cvt_f16x4((const uint16_t*)(mb + k * 8));
      dminvec[k] = cvt_f16x4((const uint16_t*)(mb + 32 + k * 8));
    }
    const uint8_t* sc = mb + 64;
    const uint8_t* mn = mb + 192;
    for (int j = 0; j < 8; ++j) {
      int32x4_t acci[TT][4];
      for (int t = 0; t < TT; ++t)
        for (int k = 0; k < 4; ++k) acci[t][k] = vdupq_n_s32(0);
      for (int qq = 0; qq < 8; ++qq) {
        int quad = b * 64 + j * 8 + qq;
        uint8x16_t wv[4];
        expand_nibbles16(w + (size_t)quad * 32, wv);  // once per tile
        for (int t = 0; t < TT; ++t) {
          int8x16_t xr = xquad_rep(acts[t]->q.data() + quad * 4);
          for (int k = 0; k < 4; ++k)
            acci[t][k] = dot4rows_u8_s8(acci[t][k], wv[k], xr);
        }
      }
      float32x4_t scale[4], corr[4];
      for (int k = 0; k < 4; ++k) {
        scale[k] = vmulq_f32(dvec[k], cvt_u8x4(sc + j * 16 + k * 4));
        corr[k] = vmulq_f32(dminvec[k], cvt_u8x4(mn + j * 16 + k * 4));
      }
      for (int t = 0; t < TT; ++t)
        apply16(accf[t], acci[t], scale, corr, acts[t]->scales[b * 8 + j],
                acts[t]->sums[b * 8 + j]);
    }
  }
  store16_gemm<TT>(accf, m.rows, g, Y, yidx, y_stride);
}

template <int TT>
void compact_q6k_rowgroup_gemm(const CompactView& m,
                               const ActQ* const* acts, int g, float* Y,
                               const int* yidx, int y_stride) {
  const int quads = m.cols / 4, halves = m.cols / 16, blocks = m.cols / 256;
  const uint8_t* w = m.w + (size_t)g * quads * 32;
  const uint8_t* hi = m.hi + (size_t)g * halves * 64;
  const uint8_t* meta = m.meta + (size_t)g * blocks * 288;
  static const uint8_t tbl_idx[4][16] = {
      {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3},
      {4,5,6,7, 4,5,6,7, 4,5,6,7, 4,5,6,7},
      {8,9,10,11, 8,9,10,11, 8,9,10,11, 8,9,10,11},
      {12,13,14,15, 12,13,14,15, 12,13,14,15, 12,13,14,15}};
  const int8x16_t field_sh = vld1q_s8(
      (const int8_t*)"\x00\x00\x00\x00\xfe\xfe\xfe\xfe\xfc\xfc\xfc\xfc\xfa\xfa\xfa\xfa");
  const uint8x16_t mask03 = vdupq_n_u8(0x03);
  Acc16 accf[TT];
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* mb = meta + (size_t)b * 288;
    float32x4_t dvec[4];
    for (int k = 0; k < 4; ++k)
      dvec[k] = cvt_f16x4((const uint16_t*)(mb + k * 8));
    const int8_t* sc = (const int8_t*)(mb + 32);
    for (int h = 0; h < 16; ++h) {
      int half = b * 16 + h;
      const uint8_t* hirec = hi + (size_t)half * 64;
      int32x4_t acci[TT][4];
      for (int t = 0; t < TT; ++t)
        for (int k = 0; k < 4; ++k) acci[t][k] = vdupq_n_s32(0);
      for (int qq = 0; qq < 4; ++qq) {
        int quad = half * 4 + qq;
        uint8x16_t wv[4];
        expand_nibbles16(w + (size_t)quad * 32, wv);  // once per tile
        uint8x16_t idx = vld1q_u8(tbl_idx[qq]);
        for (int k = 0; k < 4; ++k) {
          uint8x16_t lane = vld1q_u8(hirec + k * 16);
          uint8x16_t hiv = vandq_u8(
              vshlq_u8(vqtbl1q_u8(lane, idx), field_sh), mask03);
          wv[k] = vorrq_u8(wv[k], vshlq_n_u8(hiv, 4));
        }
        for (int t = 0; t < TT; ++t) {
          int8x16_t xr = xquad_rep(acts[t]->q.data() + quad * 4);
          for (int k = 0; k < 4; ++k)
            acci[t][k] = dot4rows_u8_s8(acci[t][k], wv[k], xr);
        }
      }
      float32x4_t scale[4];
      for (int k = 0; k < 4; ++k)
        scale[k] = vmulq_f32(dvec[k], cvt_i8x4(sc + h * 16 + k * 4));
      for (int t = 0; t < TT; ++t) {
        float xs = acts[t]->scales[half / 2];
        float32x4_t xs_v = vdupq_n_f32(xs);
        float32x4_t corr_v =
            vdupq_n_f32(xs * 96.f * (float)acts[t]->sums16[half]);
        for (int k = 0; k < 4; ++k) {
          accf[t].v[k] = vfmaq_f32(accf[t].v[k],
                                   vmulq_f32(scale[k], xs_v),
                                   vcvtq_f32_s32(acci[t][k]));
          accf[t].v[k] = vfmaq_f32(accf[t].v[k], scale[k], corr_v);
        }
      }
    }
  }
  store16_gemm<TT>(accf, m.rows, g, Y, yidx, y_stride);
}

template <int TT>
void repacked_rowgroup_gemm(const RepackedView& m, const ActQ* const* acts,
                            int g, float* Y, const int* yidx, int y_stride) {
  const int quads = m.cols / 4, halves = m.cols / 16;
  const uint8_t* w = m.w + (size_t)g * quads * 64;
  Acc16 accf[TT];
  for (int h = 0; h < halves; ++h) {
    int32x4_t acci[TT][4];
    for (int t = 0; t < TT; ++t)
      for (int k = 0; k < 4; ++k) acci[t][k] = vdupq_n_s32(0);
    for (int qq = 0; qq < 4; ++qq) {
      int quad = h * 4 + qq;
      const uint8_t* rec = w + (size_t)quad * 64;
      uint8x16_t wv[4];
      for (int k = 0; k < 4; ++k) wv[k] = vld1q_u8(rec + k * 16);
      for (int t = 0; t < TT; ++t) {
        int8x16_t xr = xquad_rep(acts[t]->q.data() + quad * 4);
        for (int k = 0; k < 4; ++k)
          acci[t][k] = dot4rows_u8_s8(acci[t][k], wv[k], xr);
      }
    }
    float32x4_t scale[4], corr[4];
    const uint16_t* scp = m.sc + ((size_t)g * halves + h) * 16;
    const uint16_t* cop = m.corr + ((size_t)g * halves + h) * 16;
    for (int k = 0; k < 4; ++k) {
      scale[k] = cvt_f16x4(scp + k * 4);
      corr[k] = cvt_f16x4(cop + k * 4);
    }
    for (int t = 0; t < TT; ++t)
      apply16(accf[t], acci[t], scale, corr, acts[t]->scales[h / 2],
              acts[t]->sums16[h]);
  }
  store16_gemm<TT>(accf, m.rows, g, Y, yidx, y_stride);
}

// Native-layout grouped row: one row, TT tokens, weight expansion
// shared across the tile. Mirrors q4k_row/q6k_row/q8_row exactly.
template <int TT>
void native_row_gemm(GgufType type, const ActQ* const* acts,
                     const uint8_t* row, int cols, float* Y,
                     const int* yidx, int y_stride, int r) {
  float acc[TT] = {}, corr[TT] = {};
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  if (type == GgufType::Q8_0) {
    int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
      const uint8_t* s = row + (size_t)b * 34;
      int8x16_t w0 = vld1q_s8((const int8_t*)(s + 2));
      int8x16_t w1 = vld1q_s8((const int8_t*)(s + 18));
      float d = f16v(s);
      for (int t = 0; t < TT; ++t) {
        const ActQ& a = *acts[t];
        int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0,
                                vld1q_s8(a.q.data() + b * 32));
        p = vdotq_s32(p, w1, vld1q_s8(a.q.data() + b * 32 + 16));
        acc[t] += d * a.scales[b] * (float)hsum_s32(p);
      }
    }
  } else if (type == GgufType::Q4_K) {
    const int blocks = cols / 256;
    for (int b = 0; b < blocks; ++b) {
      const uint8_t* s = row + (size_t)b * 144;
      float d = f16v(s), dmin = f16v(s + 2);
      const uint8_t* scales = s + 4;
      const uint8_t* qs = s + 16;
      for (int p = 0; p < 4; ++p) {
        uint8_t sc0, mn0, sc1, mn1;
        get_scale_min_k4_v(2 * p, scales, sc0, mn0);
        get_scale_min_k4_v(2 * p + 1, scales, sc1, mn1);
        uint8x16_t pk0 = vld1q_u8(qs + p * 32);
        uint8x16_t pk1 = vld1q_u8(qs + p * 32 + 16);
        uint8x16_t lo0 = vandq_u8(pk0, mask0f), lo1 = vandq_u8(pk1, mask0f);
        uint8x16_t hi0 = vshrq_n_u8(pk0, 4), hi1 = vshrq_n_u8(pk1, 4);
        int blk = b * 8 + 2 * p;
        for (int t = 0; t < TT; ++t) {
          const ActQ& a = *acts[t];
          int dot0 = dot32_u8_s8(lo0, lo1, a.q.data() + blk * 32,
                                 a.sums[blk]);
          int dot1 = dot32_u8_s8(hi0, hi1, a.q.data() + (blk + 1) * 32,
                                 a.sums[blk + 1]);
          acc[t] += a.scales[blk] * d * sc0 * (float)dot0 +
                    a.scales[blk + 1] * d * sc1 * (float)dot1;
          corr[t] += a.scales[blk] * dmin * mn0 * (float)a.sums[blk] +
                     a.scales[blk + 1] * dmin * mn1 *
                         (float)a.sums[blk + 1];
        }
      }
    }
  } else {  // Q6_K
    const uint8x16_t mask03 = vdupq_n_u8(0x03);
    const int blocks = cols / 256;
    for (int b = 0; b < blocks; ++b) {
      const uint8_t* s = row + (size_t)b * 210;
      const uint8_t* ql = s;
      const uint8_t* qh = s + 128;
      const int8_t* sc = (const int8_t*)(s + 192);
      float d = f16v(s + 208);
      for (int n = 0; n < 2; ++n) {
        for (int c = 0; c < 8; ++c) {
          int ql_off = n * 64 + ((c / 2) % 2) * 32 + (c % 2) * 16;
          uint8x16_t qlv = vld1q_u8(ql + ql_off);
          uint8x16_t lo = (c < 4) ? vandq_u8(qlv, mask0f)
                                  : vshrq_n_u8(qlv, 4);
          int qh_off = n * 32 + (c % 2) * 16;
          int shift = (c / 2) * 2;
          uint8x16_t qhv = vld1q_u8(qh + qh_off);
          uint8x16_t hi = vandq_u8(
              vshlq_u8(qhv, vdupq_n_s8((int8_t)-shift)), mask03);
          uint8x16_t w = vorrq_u8(lo, vshlq_n_u8(hi, 4));
          int col = b * 256 + n * 128 + c * 16;
          int blk = col / 32;
          for (int t = 0; t < TT; ++t) {
            const ActQ& a = *acts[t];
            int dot = hsum_s32(dot16_u8_s8(w, vld1q_s8(a.q.data() + col))) +
                      128 * a.sums16[col / 16];
            float scale = a.scales[blk] * d * sc[n * 8 + c];
            acc[t] += scale * (float)(dot - 32 * a.sums16[col / 16]);
          }
        }
      }
    }
  }
  for (int t = 0; t < TT; ++t)
    Y[(size_t)(yidx ? yidx[t] : t) * y_stride + r] = acc[t] - corr[t];
}

template <int TT>
inline void gemm_unit(const GemmJob& jb, const ActQ* const* acts, int unit) {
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
    if (!jb.X || !jb.Y || jb.rows <= 0) return false;
    if (!jb.compact_view.empty() || !jb.repacked_view.empty()) {
      if (jb.cols % 256 != 0) return false;
      continue;
    }
    if (!jb.data) return false;
    if (jb.type == GgufType::Q8_0 ? jb.cols % 32 != 0
        : (jb.type != GgufType::Q4_K && jb.type != GgufType::Q6_K) ||
              jb.cols % 256 != 0)
      return false;
  }
  // Quantize each distinct activation row once (gate/up and q/k/v
  // jobs share rows), keyed by row pointer + cols.
  std::vector<ActQ> act_store;
  std::vector<std::vector<const ActQ*>> job_acts(jobs.size());
  {
    std::vector<std::pair<const float*, int>> seen;
    size_t total_tok = 0;
    for (const auto& jb : jobs) total_tok += jb.T > 0 ? jb.T : 0;
    act_store.reserve(total_tok);
    for (size_t j = 0; j < jobs.size(); ++j) {
      const GemmJob& jb = jobs[j];
      job_acts[j].reserve(jb.T > 0 ? jb.T : 0);
      for (int t = 0; t < jb.T; ++t) {
        const float* row =
            jb.X + (size_t)(jb.tok_idx ? jb.tok_idx[t] : t) * jb.x_stride;
        const ActQ* found = nullptr;
        for (auto it = seen.rbegin(); it != seen.rend(); ++it)
          if (it->first == row) { found = &act_store[it->second]; break; }
        if (!found) {
          act_store.push_back(quantize_act(row, jb.cols));
          seen.push_back({row, (int)act_store.size() - 1});
          found = &act_store.back();
        }
        job_acts[j].push_back(found);
      }
    }
  }
  // Work units: (job, token tile, row-group|row) in ONE parallel
  // region. Tiles of <=4 tokens bound Acc16 register pressure
  // (4 float32x4 accumulators per token).
  struct Unit { int job, tile_begin, tile_len, idx; };
  std::vector<Unit> units;
  for (size_t j = 0; j < jobs.size(); ++j) {
    const GemmJob& jb = jobs[j];
    if (jb.T <= 0) continue;
    int nunits = (!jb.compact_view.empty() || !jb.repacked_view.empty())
                     ? (jb.rows + 15) / 16
                     : jb.rows;
    for (int tb = 0; tb < jb.T; tb += 4) {
      int tl = std::min(4, jb.T - tb);
      for (int u = 0; u < nunits; ++u)
        units.push_back({(int)j, tb, tl, u});
    }
  }
#pragma omp parallel for schedule(static)
  for (size_t ui = 0; ui < units.size(); ++ui) {
    const Unit& un = units[ui];
    GemmJob jb = jobs[un.job];
    const ActQ* acts_arr[4];
    for (int t = 0; t < un.tile_len; ++t)
      acts_arr[t] = job_acts[un.job][un.tile_begin + t];
    if (jb.y_tok_idx) {
      jb.y_tok_idx += un.tile_begin;
    } else {
      jb.Y += (size_t)un.tile_begin * jb.y_stride;
    }
    jb.T = un.tile_len;
    switch (un.tile_len) {
      case 4: gemm_unit<4>(jb, acts_arr, un.idx); break;
      case 3: gemm_unit<3>(jb, acts_arr, un.idx); break;
      case 2: gemm_unit<2>(jb, acts_arr, un.idx); break;
      default: gemm_unit<1>(jb, acts_arr, un.idx); break;
    }
  }
  return true;
}

bool gguf_gemv_fused(const std::vector<GemvJob>& jobs) {
  if (jobs.empty()) return true;
  std::vector<std::pair<const float*, ActQ>> cache;
  cache.reserve(jobs.size());
  std::vector<const ActQ*> acts(jobs.size());
  for (size_t j = 0; j < jobs.size(); ++j) {
    if (jobs[j].repacked || !jobs[j].repacked_view.empty() ||
        !jobs[j].compact_view.empty()) {
      if (jobs[j].repacked && jobs[j].repacked->empty()) return false;
    } else if (jobs[j].type == GgufType::Q8_0 ? jobs[j].cols % 32 != 0
               : (jobs[j].type != GgufType::Q4_K &&
                  jobs[j].type != GgufType::Q6_K) ||
                     jobs[j].cols % 256 != 0) {
      bool ok = true;
      for (auto& jb : jobs)
        ok = gguf_gemv(jb.type, jb.data, jb.rows, jb.cols, jb.x, jb.y) && ok;
      return ok;
    }
    acts[j] = &act_for(jobs[j].x, jobs[j].cols, cache);
  }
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

// x86 kernel symbols referenced by the arch-neutral dispatch in
// gemv.cpp; never selected on aarch64 (best_kernel returns NEON).
void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X,
                 float* Y, int y_stride);
void gemv_vnni(const MatrixView& W, const QuantizedActivation& x, float* y) {
  gemv_scalar(W, x, y);
}
void gemm_vnni(const MatrixView& W, const QuantizedActivationBatch& X,
               float* Y, int y_stride) {
  gemm_scalar(W, X, Y, y_stride);
}

}  // namespace fluxcore

#else  // non-aarch64: link stubs (dispatch never selects NEON here)
#include "fluxcore/gemv.h"
namespace fluxcore {
void gemv_scalar(const MatrixView& W, const QuantizedActivation& x, float* y);
void gemm_scalar(const MatrixView& W, const QuantizedActivationBatch& X,
                 float* Y, int y_stride);
void gemv_neon(const MatrixView& W, const QuantizedActivation& x, float* y) {
  gemv_scalar(W, x, y);
}
void gemm_neon(const MatrixView& W, const QuantizedActivationBatch& X,
               float* Y, int y_stride) {
  gemm_scalar(W, X, Y, y_stride);
}
}  // namespace fluxcore
#endif
