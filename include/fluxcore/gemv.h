#pragma once
// fluxcore int8 block-quantized GEMV.
//
// Weight format: int8, one fp32 scale per block of 32 columns (per row),
// plus a precomputed int16 block sum (used by the VNNI kernel to correct
// the unsigned-activation offset). Activations are dynamically quantized
// per block of 32, in both signed (scalar/AVX2) and unsigned-offset
// (VNNI vpdpbusd) form. Values are clamped to [-127, 127] so the AVX2
// sign-trick kernel cannot saturate pmaddubsw.
#include <cstdint>
#include <vector>

namespace fluxcore {

constexpr int kBlock = 32;

enum class Kernel { Scalar, AVX2, VNNI, NEON, Auto };

struct MatrixView {
  const int8_t* w = nullptr;      // [rows x cols] int8
  const float* scales = nullptr;  // [rows x cols/32] fp32
  const int16_t* sums = nullptr;  // [rows x cols/32] int16 block sums of w
  int rows = 0;
  int cols = 0;
};

struct QuantizedMatrix {
  int rows = 0, cols = 0;
  std::vector<int8_t> w;
  std::vector<float> scales;
  std::vector<int16_t> sums;
  MatrixView view() const { return {w.data(), scales.data(), sums.data(), rows, cols}; }
};

// Quantize a row-major fp32 matrix. cols must be a multiple of 32.
QuantizedMatrix quantize_matrix(const float* W, int rows, int cols);

struct QuantizedActivation {
  int n = 0;
  std::vector<int8_t> q;    // signed
  std::vector<uint8_t> qu;  // q + 128, for vpdpbusd
  std::vector<float> scales;
  void resize(int n_);
};

// Dynamic per-block quantization of an fp32 activation vector.
void quantize_activation(const float* x, int n, QuantizedActivation& out);

// y[rows] = W * x. Kernel::Auto dispatches at runtime
// (VNNI > NEON > AVX2 > scalar; the ISA families are arch-exclusive).
// Rows are parallelized with OpenMP when built with it.
void gemv(const MatrixView& W, const QuantizedActivation& x, float* y,
          Kernel kernel = Kernel::Auto);

// ---- Batched GEMM (prefill) ----
// T activation rows quantized with the same per-block-of-32 scheme as
// QuantizedActivation, so every integer dot product is identical to the
// per-token GEMV path; only float scale-accumulation order may differ.
// Two layouts are kept:
//   q / scales          : [T][n] signed, [T][n/32] — scalar/AVX2 kernels
//   qu_packed           : VNNI layout. Tokens are grouped in 16s (T padded
//                         to Tpad); for token group tg, block b and column
//                         quad g (cols b*32+g*4 .. +3) there is one 64-byte
//                         record whose 16 dwords are the unsigned-offset
//                         activations of the 16 tokens at those 4 columns:
//                         qu_packed[((tg*nb + b)*8 + g)*64 + lane*4 + j]
//                         = qu[token tg*16+lane][b*32 + g*4 + j].
//                         One vpdpbusd against a broadcast weight dword then
//                         accumulates 16 tokens x 4 columns at once.
//   scales_packed       : [nb][Tpad] fp32, so a block's 16 token scales
//                         load as one vector. Padding tokens have scale 0.
struct QuantizedActivationBatch {
  int T = 0;
  int n = 0;
  int Tpad = 0;
  std::vector<int8_t> q;
  std::vector<uint8_t> qu_packed;
  std::vector<float> scales;
  std::vector<float> scales_packed;
  // Grow-only: buffers keep their capacity across calls with other shapes.
  void resize(int T_, int n_);
};

// Quantize T rows of X (row stride `stride`, first n columns each).
// n must be a multiple of 32. Produces exactly the q/scales that
// quantize_activation would produce per row.
void quantize_activation_batch(const float* X, int T, int stride, int n,
                               QuantizedActivationBatch& out);

// Y[t*y_stride + r] = W[r] . X[t] for t in [0,T), r in [0,W.rows).
// The weight matrix is streamed once for the whole batch (rows are the
// OpenMP parallel axis), which is the whole point vs T GEMVs.
void gemm(const MatrixView& W, const QuantizedActivationBatch& X, float* Y,
          int y_stride, Kernel kernel = Kernel::Auto);

bool cpu_has_avx2();
bool cpu_has_vnni();
// ARM: FEAT_DotProd (sdot/udot; every Apple Silicon chip, most
// Armv8.2+ servers). The NEON kernels are compiled for this baseline
// and dispatched only when it is present.
bool cpu_has_neon();
// ARM: FEAT_I8MM (smmla/usdot; Apple M1+). Detected and used by the
// batched GEMM tile; the GEMV paths need only DotProd.
bool cpu_has_neon_i8mm();
// True when a fast GGUF kernel path exists on this CPU (AVX-512 VNNI
// on x86_64, NEON DotProd on aarch64): gates repacking, the expert
// sidecar and fused GEMV in the model runner.
bool cpu_has_fast_kernels();
Kernel best_kernel();
const char* kernel_name(Kernel k);

}  // namespace fluxcore
