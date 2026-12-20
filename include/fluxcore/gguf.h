#pragma once
// Minimal GGUF v2/v3 reader: metadata, tensor directory, mmap'd weights.
// Supported tensor types for dequantization / conversion to fluxcore's
// int8 block format: F32, F16, BF16, Q8_0 (native block match), Q4_K,
// Q6_K, Q4_0, Q5_0 (dequantized). Others are reported, not guessed.
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "fluxcore/gemv.h"

namespace fluxcore {

enum class GgufType : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8,
  Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14,
  Q8_K = 15, BF16 = 30,
};
const char* gguf_type_name(GgufType t);
// Elements per block / bytes per block; 0 if unsupported here.
int gguf_block_elems(GgufType t);
int gguf_block_bytes(GgufType t);

struct GgufValue {
  enum Kind { Int, UInt, Float, Bool, String, Array } kind = Int;
  int64_t i = 0;
  uint64_t u = 0;
  double f = 0;
  bool b = false;
  std::string s;
  std::vector<GgufValue> arr;  // elements are scalar kinds
};

struct GgufTensor {
  std::string name;
  std::vector<uint64_t> dims;  // GGUF order: dims[0] is the contiguous dim
  GgufType type = GgufType::F32;
  uint64_t offset = 0;         // relative to data start
  uint64_t numel() const;
  uint64_t nbytes() const;
};

class GgufFile {
 public:
  GgufFile() = default;
  ~GgufFile();
  GgufFile(const GgufFile&) = delete;
  GgufFile& operator=(const GgufFile&) = delete;

  // mmap the file and parse header/metadata/tensor directory.
  bool open(const std::string& path, std::string& err);
  const std::map<std::string, GgufValue>& meta() const { return meta_; }
  const std::vector<GgufTensor>& tensors() const { return tensors_; }
  const GgufTensor* find(const std::string& name) const;
  const uint8_t* tensor_data(const GgufTensor& t) const {
    return base_ + data_start_ + t.offset;
  }
  uint32_t version() const { return version_; }

  // Metadata helpers with defaults.
  int64_t meta_int(const std::string& key, int64_t dflt) const;
  double meta_float(const std::string& key, double dflt) const;
  std::string meta_string(const std::string& key, const std::string& dflt = "") const;

  // Dequantize a whole tensor to fp32 (row-major in GGUF dim order,
  // i.e. last dim outermost). Returns false for unsupported types.
  bool dequantize(const GgufTensor& t, std::vector<float>& out) const;

  // Convert a 2D tensor [cols, rows] to fluxcore int8 block format
  // (rows x cols). Q8_0 converts block-for-block with no requantization
  // error beyond clamping -128; other types dequantize then quantize.
  // cols must be a multiple of 32.
  bool to_quantized_matrix(const GgufTensor& t, QuantizedMatrix& out,
                           std::string& err) const;

  // Convert one slice of a 3D tensor [cols, rows, n_slices] (MoE expert
  // tensors) to int8 block format. Same conversion rules as above.
  bool to_quantized_matrix_slice(const GgufTensor& t, int slice,
                                 QuantizedMatrix& out, std::string& err) const;

 private:
  int fd_ = -1;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  uint64_t data_start_ = 0;
  uint32_t version_ = 0;
  std::map<std::string, GgufValue> meta_;
  std::vector<GgufTensor> tensors_;
};

float f16_to_f32(uint16_t h);

// y[rows] = W * x where W is a GGUF-quantized matrix (row-major,
// cols contiguous) at `data`. Dequantizes block-by-block and dots with
// the fp32 activation; used for MoE experts, whose weights stream in
// their native Q4_K/Q6_K form instead of being requantized to int8.
// Returns false for unsupported types.
// Dequantize one row (cols elements) of a GGUF-quantized matrix.
bool gguf_dequant_row(GgufType type, const uint8_t* data, int row, int cols,
                      float* out);
// Fast gguf_gemv for Q4_K/Q6_K/Q8_0 (int8 activation, exact integer
// dots): AVX-512 VNNI on x86_64, NEON sdot on aarch64. Implemented in
// the per-ISA kernel TU; call only if cpu_has_fast_kernels().
bool gguf_gemv_fast(GgufType type, const uint8_t* data, int rows, int cols,
                    const float* x, float* y);
bool gguf_gemv(GgufType type, const uint8_t* data, int rows, int cols,
               const float* x, float* y);

// ---- R16 repacked layout (Q4_K / Q6_K) ----
// Weights expanded to uint8 and interleaved 16 rows x 4-column quads
// (one 64-byte record per quad), so a single vpdpbusd against a
// broadcast activation quad dots 16 rows at once. Scales and the
// offset-correction coefficient are fp16 per 16 columns per row.
// Cost: ~1.25 bytes/weight resident (vs 0.56 Q4_K / 0.82 Q6_K in the
// GGUF) plus a one-time repack at load; benefit: no nibble/6-bit
// shuffle work in the inner loop. This trades the zero-copy property
// for speed, so it is applied to resident weights (attention, output)
// and is optional (--no-repack); MoE experts stay zero-copy.
struct RepackedView {
  const uint8_t* w = nullptr;    // [rowgroup][quad][16][4]
  const uint16_t* sc = nullptr;  // [rowgroup][half16][16] fp16
  const uint16_t* corr = nullptr;
  int rows = 0, cols = 0;
  bool empty() const { return w == nullptr; }
  size_t w_bytes() const {
    return (size_t)((rows + 15) / 16) * (cols / 4) * 64;
  }
  size_t sc_bytes() const {  // each of sc / corr
    return (size_t)((rows + 15) / 16) * (cols / 16) * 16 * 2;
  }
  size_t bytes() const { return w_bytes() + 2 * sc_bytes(); }
};
struct RepackedMatrix {
  int rows = 0, cols = 0;
  std::vector<uint8_t> w;     // [rowgroup][quad][16][4]
  std::vector<uint16_t> sc;   // [rowgroup][half16][16] fp16 scale
  std::vector<uint16_t> corr; // [rowgroup][half16][16] fp16 correction
  bool empty() const { return w.empty(); }
  size_t bytes() const { return w.size() + 2 * sc.size() + 2 * corr.size(); }
  RepackedView view() const {
    return {w.data(), sc.data(), corr.data(), rows, cols};
  }
};
bool gguf_repack(GgufType type, const uint8_t* data, int rows, int cols,
                 RepackedMatrix& out);
bool gguf_gemv_repacked(const RepackedMatrix& m, const float* x, float* y);
// Same kernel over a non-owning view (e.g. mmap'd persistent store).
bool gguf_gemv_repacked_view(const RepackedView& m, const float* x, float* y);

// ---- Compact repacked layout (Q4_K / Q6_K), <1 B/weight ----
// Same 16-row interleave idea as R16 (one vpdpbusd / four NEON
// sdot-lane ops dot 16 rows
// against a broadcast activation quad), but codes stay packed:
//   w    [rowgroup][quad][32] nibbles: byte j low nibble = code of
//        row j/4, high nibble = code of row 8+j/4, both at column
//        quad*4 + j%4. Kernel expands with and/shift/insert.
//        For Q6_K this holds the low 4 bits of each 6-bit code.
//   hi   Q6_K only, [rowgroup][half16][64]: the top 2 bits. Lane L
//        (rows 4L..4L+3) bytes quad*4+c pack the four rows' hi bits
//        at column c of that quad (2 bits per row), so one vpshufb
//        + variable shift expands a quad. 0.25 B/weight.
//   meta per rowgroup per 256-column block, scales kept at native
//        GGUF granularity instead of R16's fp16-per-16:
//        Q4_K: d[16] fp16, dmin[16] fp16, sc[8][16] u8, mn[8][16] u8
//              (320 B; total 0.578 B/weight vs 0.5625 in the GGUF)
//        Q6_K: d[16] fp16, sc[16][16] i8
//              (288 B; total 0.820 B/weight, same as the GGUF)
// This is the persistent-store layout (sidecar v2): roughly the
// GGUF's own size instead of R16's ~1.9x, so it fits the RAM-fit
// gate on much smaller machines and streams fewer bytes from SSD.
// Resident weights keep R16 (fastest, RAM is already paid).
struct CompactView {
  GgufType type = GgufType::Q4_K;
  const uint8_t* w = nullptr;
  const uint8_t* hi = nullptr;    // Q6_K only, else nullptr
  const uint8_t* meta = nullptr;
  int rows = 0, cols = 0;
  bool empty() const { return w == nullptr; }
  static size_t w_bytes_for(int rows, int cols) {
    return (size_t)((rows + 15) / 16) * (cols / 4) * 32;
  }
  static size_t hi_bytes_for(GgufType t, int rows, int cols) {
    return t == GgufType::Q6_K
               ? (size_t)((rows + 15) / 16) * (cols / 16) * 64
               : 0;
  }
  static size_t meta_bytes_for(GgufType t, int rows, int cols) {
    return (size_t)((rows + 15) / 16) * (cols / 256) *
           (t == GgufType::Q6_K ? 288 : 320);
  }
  static size_t bytes_for(GgufType t, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0;
    return w_bytes_for(rows, cols) + hi_bytes_for(t, rows, cols) +
           meta_bytes_for(t, rows, cols);
  }
  size_t w_bytes() const { return w_bytes_for(rows, cols); }
  size_t hi_bytes() const { return hi_bytes_for(type, rows, cols); }
  size_t meta_bytes() const { return meta_bytes_for(type, rows, cols); }
  size_t bytes() const { return bytes_for(type, rows, cols); }
};
struct CompactMatrix {
  GgufType type = GgufType::Q4_K;
  int rows = 0, cols = 0;
  std::vector<uint8_t> w, hi, meta;
  bool empty() const { return w.empty(); }
  size_t bytes() const { return w.size() + hi.size() + meta.size(); }
  CompactView view() const {
    return {type, w.data(), hi.empty() ? nullptr : hi.data(), meta.data(),
            rows, cols};
  }
};
bool gguf_repack_compact(GgufType type, const uint8_t* data, int rows,
                         int cols, CompactMatrix& out);
bool gguf_gemv_compact(const CompactMatrix& m, const float* x, float* y);
bool gguf_gemv_compact_view(const CompactView& m, const float* x, float* y);

// Fused multi-matrix GEMV: many small GEMVs (e.g. top-k experts'
// gate+up, or q/k/v) in ONE OpenMP parallel region, with activation
// quantization shared across jobs that read the same x pointer.
// Each job is either native GGUF (type+data) or repacked.
struct GemvJob {
  GgufType type = GgufType::Q4_K;
  const uint8_t* data = nullptr;
  const RepackedMatrix* repacked = nullptr;
  RepackedView repacked_view{};  // non-owning alternative to `repacked`
  CompactView compact_view{};    // compact-layout alternative (sidecar)
  int rows = 0, cols = 0;
  const float* x = nullptr;
  float* y = nullptr;
};
bool gguf_gemv_fused(const std::vector<GemvJob>& jobs);

// ---- Grouped / batched GEMM over GGUF layouts ----
// One job = one weight matrix applied to T activation rows. Token rows
// are selected by tok_idx (nullptr = 0..T-1): X row t is
// X + (tok_idx ? tok_idx[t] : t) * x_stride, Y row t likewise with
// y_tok_idx / y_stride. This is the MoE grouped-expert primitive: all
// tokens routed to one expert form one job, so the expert's weights
// are expanded/streamed once per token tile instead of once per token
// (compact/R16 layouts), and every job in the list shares ONE OpenMP
// parallel region over (job, row-group) units — the per-expert GEMV
// loop it replaces forked a parallel region per expert per token.
// Per-token results are bit-identical to the corresponding GEMV:
// same activation quantization, same integer dots, same float
// accumulation order within each row.
struct GemmJob {
  GgufType type = GgufType::Q4_K;   // native layout (data)
  const uint8_t* data = nullptr;
  RepackedView repacked_view{};     // R16 layout alternative
  CompactView compact_view{};       // compact layout alternative
  int rows = 0, cols = 0;
  const float* X = nullptr;
  const int* tok_idx = nullptr;
  int T = 0;
  int x_stride = 0;
  float* Y = nullptr;
  const int* y_tok_idx = nullptr;
  int y_stride = 0;
};
// Returns false if any job uses an unsupported layout/type (caller
// falls back to per-token GEMV). x86_64 uses the tiled VNNI grouped
// kernel (<=8-token tiles); aarch64 uses the tiled NEON SDOT grouped
// kernel (<=4-token tiles, same semantics).
bool gguf_gemm_fused(const std::vector<GemmJob>& jobs);

}  // namespace fluxcore
