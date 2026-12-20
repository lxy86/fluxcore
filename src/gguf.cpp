#include "fluxcore/gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fluxcore {

float f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t exp = (h >> 10) & 0x1f;
  uint32_t frac = h & 0x3ff;
  uint32_t bits;
  if (exp == 0) {
    if (frac == 0) { bits = sign; }
    else {  // subnormal: normalize
      exp = 1;
      while (!(frac & 0x400)) { frac <<= 1; exp--; }
      frac &= 0x3ff;
      bits = sign | ((exp + 112) << 23) | (frac << 13);
    }
  } else if (exp == 31) {
    bits = sign | (0xffu << 23) | (frac << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (frac << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

const char* gguf_type_name(GgufType t) {
  switch (t) {
    case GgufType::F32: return "F32";
    case GgufType::F16: return "F16";
    case GgufType::BF16: return "BF16";
    case GgufType::Q4_0: return "Q4_0";
    case GgufType::Q4_1: return "Q4_1";
    case GgufType::Q5_0: return "Q5_0";
    case GgufType::Q5_1: return "Q5_1";
    case GgufType::Q8_0: return "Q8_0";
    case GgufType::Q8_1: return "Q8_1";
    case GgufType::Q2_K: return "Q2_K";
    case GgufType::Q3_K: return "Q3_K";
    case GgufType::Q4_K: return "Q4_K";
    case GgufType::Q5_K: return "Q5_K";
    case GgufType::Q6_K: return "Q6_K";
    case GgufType::Q8_K: return "Q8_K";
  }
  return "unknown";
}

int gguf_block_elems(GgufType t) {
  switch (t) {
    case GgufType::F32: case GgufType::F16: case GgufType::BF16: return 1;
    case GgufType::Q4_0: case GgufType::Q5_0: case GgufType::Q8_0: return 32;
    case GgufType::Q4_K: case GgufType::Q6_K: return 256;
    default: return 0;
  }
}
int gguf_block_bytes(GgufType t) {
  switch (t) {
    case GgufType::F32: return 4;
    case GgufType::F16: case GgufType::BF16: return 2;
    case GgufType::Q4_0: return 18;
    case GgufType::Q5_0: return 22;
    case GgufType::Q8_0: return 34;
    case GgufType::Q4_K: return 144;
    case GgufType::Q6_K: return 210;
    default: return 0;
  }
}

uint64_t GgufTensor::numel() const {
  uint64_t n = 1;
  for (uint64_t d : dims) n *= d;
  return dims.empty() ? 0 : n;
}
uint64_t GgufTensor::nbytes() const {
  int be = gguf_block_elems(type), bb = gguf_block_bytes(type);
  if (!be) return 0;
  return numel() / (uint64_t)be * (uint64_t)bb;
}

namespace {
struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  bool ok = true;
  template <typename T> T get() {
    if (end - p < (ptrdiff_t)sizeof(T)) { ok = false; return T{}; }
    T v; std::memcpy(&v, p, sizeof(T)); p += sizeof(T); return v;
  }
  std::string str() {
    uint64_t n = get<uint64_t>();
    if (!ok || (uint64_t)(end - p) < n) { ok = false; return {}; }
    std::string s((const char*)p, (size_t)n); p += n; return s;
  }
};

GgufValue read_value(Reader& r, uint32_t type, int depth) {
  GgufValue v;
  switch (type) {
    case 0: v.kind = GgufValue::UInt; v.u = r.get<uint8_t>(); v.i = (int64_t)v.u; break;
    case 1: v.kind = GgufValue::Int; v.i = r.get<int8_t>(); break;
    case 2: v.kind = GgufValue::UInt; v.u = r.get<uint16_t>(); v.i = (int64_t)v.u; break;
    case 3: v.kind = GgufValue::Int; v.i = r.get<int16_t>(); break;
    case 4: v.kind = GgufValue::UInt; v.u = r.get<uint32_t>(); v.i = (int64_t)v.u; break;
    case 5: v.kind = GgufValue::Int; v.i = r.get<int32_t>(); break;
    case 6: v.kind = GgufValue::Float; v.f = r.get<float>(); break;
    case 7: v.kind = GgufValue::Bool; v.b = r.get<uint8_t>() != 0; break;
    case 8: v.kind = GgufValue::String; v.s = r.str(); break;
    case 9: {
      v.kind = GgufValue::Array;
      uint32_t et = r.get<uint32_t>();
      uint64_t n = r.get<uint64_t>();
      if (depth > 4 || n > (1u << 26)) { r.ok = false; break; }
      v.arr.reserve((size_t)std::min<uint64_t>(n, 1 << 20));
      for (uint64_t i = 0; i < n && r.ok; ++i) v.arr.push_back(read_value(r, et, depth + 1));
      break;
    }
    case 10: v.kind = GgufValue::UInt; v.u = r.get<uint64_t>(); v.i = (int64_t)v.u; break;
    case 11: v.kind = GgufValue::Int; v.i = r.get<int64_t>(); break;
    case 12: v.kind = GgufValue::Float; v.f = r.get<double>(); break;
    default: r.ok = false; break;
  }
  return v;
}
}  // namespace

GgufFile::~GgufFile() {
  if (base_) munmap((void*)base_, size_);
  if (fd_ >= 0) close(fd_);
}

bool GgufFile::open(const std::string& path, std::string& err) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) { err = "cannot open " + path; return false; }
  struct stat st;
  if (fstat(fd_, &st) != 0) { err = "fstat failed"; return false; }
  size_ = (size_t)st.st_size;
  void* m = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (m == MAP_FAILED) { err = "mmap failed"; return false; }
  base_ = (const uint8_t*)m;
  madvise((void*)base_, size_, MADV_WILLNEED);

  Reader r{base_, base_ + size_};
  uint32_t magic = r.get<uint32_t>();
  if (magic != 0x46554747u) { err = "not a GGUF file (bad magic)"; return false; }
  version_ = r.get<uint32_t>();
  if (version_ < 2 || version_ > 3) { err = "unsupported GGUF version"; return false; }
  uint64_t n_tensors = r.get<uint64_t>();
  uint64_t n_kv = r.get<uint64_t>();
  for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
    std::string key = r.str();
    uint32_t vt = r.get<uint32_t>();
    meta_[key] = read_value(r, vt, 0);
  }
  for (uint64_t i = 0; i < n_tensors && r.ok; ++i) {
    GgufTensor t;
    t.name = r.str();
    uint32_t nd = r.get<uint32_t>();
    if (nd > 8) { r.ok = false; break; }
    for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(r.get<uint64_t>());
    t.type = (GgufType)r.get<uint32_t>();
    t.offset = r.get<uint64_t>();
    tensors_.push_back(std::move(t));
  }
  if (!r.ok) { err = "truncated GGUF header"; return false; }
  uint64_t align = (uint64_t)meta_int("general.alignment", 32);
  if (align == 0) align = 32;
  uint64_t pos = (uint64_t)(r.p - base_);
  data_start_ = (pos + align - 1) / align * align;
  return true;
}

const GgufTensor* GgufFile::find(const std::string& name) const {
  for (auto& t : tensors_) if (t.name == name) return &t;
  return nullptr;
}
int64_t GgufFile::meta_int(const std::string& key, int64_t dflt) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return dflt;
  if (it->second.kind == GgufValue::Float) return (int64_t)it->second.f;
  return it->second.i;
}
double GgufFile::meta_float(const std::string& key, double dflt) const {
  auto it = meta_.find(key);
  if (it == meta_.end()) return dflt;
  if (it->second.kind == GgufValue::Float) return it->second.f;
  return (double)it->second.i;
}
std::string GgufFile::meta_string(const std::string& key, const std::string& dflt) const {
  auto it = meta_.find(key);
  if (it == meta_.end() || it->second.kind != GgufValue::String) return dflt;
  return it->second.s;
}

// ---- dequantization blocks (layouts per ggml) ----
namespace {
void deq_q8_0(const uint8_t* src, float* dst) {
  uint16_t h; std::memcpy(&h, src, 2);
  float d = f16_to_f32(h);
  const int8_t* q = (const int8_t*)(src + 2);
  for (int i = 0; i < 32; ++i) dst[i] = d * q[i];
}
void deq_q4_0(const uint8_t* src, float* dst) {
  uint16_t h; std::memcpy(&h, src, 2);
  float d = f16_to_f32(h);
  for (int i = 0; i < 16; ++i) {
    dst[i] = d * ((src[2 + i] & 0x0f) - 8);
    dst[i + 16] = d * ((src[2 + i] >> 4) - 8);
  }
}
void deq_q5_0(const uint8_t* src, float* dst) {
  uint16_t h; std::memcpy(&h, src, 2);
  float d = f16_to_f32(h);
  uint32_t qh; std::memcpy(&qh, src + 2, 4);
  for (int i = 0; i < 16; ++i) {
    int lo = (src[6 + i] & 0x0f) | (int)((qh >> i) & 1) << 4;
    int hi = (src[6 + i] >> 4) | (int)((qh >> (i + 16)) & 1) << 4;
    dst[i] = d * (lo - 16);
    dst[i + 16] = d * (hi - 16);
  }
}
void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
  if (j < 4) { sc = q[j] & 63; mn = q[j + 4] & 63; }
  else {
    sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
    mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}
void deq_q4_k(const uint8_t* src, float* dst) {
  uint16_t hd, hm;
  std::memcpy(&hd, src, 2); std::memcpy(&hm, src + 2, 2);
  float d = f16_to_f32(hd), dmin = f16_to_f32(hm);
  const uint8_t* scales = src + 4;
  const uint8_t* qs = src + 16;
  for (int j = 0; j < 8; ++j) {
    uint8_t sc, mn;
    get_scale_min_k4(j, scales, sc, mn);
    float dl = d * sc, ml = dmin * mn;
    const uint8_t* q = qs + (j / 2) * 32;
    for (int i = 0; i < 32; ++i) {
      int v = (j % 2 == 0) ? (q[i] & 0x0f) : (q[i] >> 4);
      dst[j * 32 + i] = dl * v - ml;
    }
  }
}
void deq_q6_k(const uint8_t* src, float* dst) {
  const uint8_t* ql = src;          // 128
  const uint8_t* qh = src + 128;    // 64
  const int8_t* sc = (const int8_t*)(src + 192);  // 16
  uint16_t hd; std::memcpy(&hd, src + 208, 2);
  float d = f16_to_f32(hd);
  for (int n = 0; n < 2; ++n) {
    for (int l = 0; l < 32; ++l) {
      int is = l / 16;
      int q1 = ((ql[n * 64 + l] & 0x0f) | ((qh[n * 32 + l] & 0x03) << 4)) - 32;
      int q2 = ((ql[n * 64 + l + 32] & 0x0f) | (((qh[n * 32 + l] >> 2) & 0x03) << 4)) - 32;
      int q3 = ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 0x03) << 4)) - 32;
      int q4 = ((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 0x03) << 4)) - 32;
      dst[n * 128 + l] = d * sc[n * 8 + is + 0] * q1;
      dst[n * 128 + l + 32] = d * sc[n * 8 + is + 2] * q2;
      dst[n * 128 + l + 64] = d * sc[n * 8 + is + 4] * q3;
      dst[n * 128 + l + 96] = d * sc[n * 8 + is + 6] * q4;
    }
  }
}
}  // namespace

bool GgufFile::dequantize(const GgufTensor& t, std::vector<float>& out) const {
  int be = gguf_block_elems(t.type), bb = gguf_block_bytes(t.type);
  if (!be) return false;
  uint64_t n = t.numel();
  out.resize((size_t)n);
  const uint8_t* src = tensor_data(t);
  if (t.type == GgufType::F32) {
    std::memcpy(out.data(), src, (size_t)n * 4);
    return true;
  }
  if (t.type == GgufType::F16) {
    for (uint64_t i = 0; i < n; ++i) {
      uint16_t h; std::memcpy(&h, src + 2 * i, 2);
      out[(size_t)i] = f16_to_f32(h);
    }
    return true;
  }
  if (t.type == GgufType::BF16) {
    for (uint64_t i = 0; i < n; ++i) {
      uint32_t bits = (uint32_t)(src[2 * i + 1]) << 24 | (uint32_t)src[2 * i] << 16;
      std::memcpy(&out[(size_t)i], &bits, 4);
    }
    return true;
  }
  uint64_t nblocks = n / (uint64_t)be;
  for (uint64_t b = 0; b < nblocks; ++b) {
    const uint8_t* s = src + b * (uint64_t)bb;
    float* d = out.data() + b * (uint64_t)be;
    switch (t.type) {
      case GgufType::Q8_0: deq_q8_0(s, d); break;
      case GgufType::Q4_0: deq_q4_0(s, d); break;
      case GgufType::Q5_0: deq_q5_0(s, d); break;
      case GgufType::Q4_K: deq_q4_k(s, d); break;
      case GgufType::Q6_K: deq_q6_k(s, d); break;
      default: break;
    }
  }
  return true;
}

bool gguf_dequant_row(GgufType type, const uint8_t* data, int row, int cols,
                      float* out) {
  int be = gguf_block_elems(type), bb = gguf_block_bytes(type);
  if (!be || cols % be != 0) return false;
  const uint8_t* src = data + (size_t)row * (cols / be) * bb;
  if (type == GgufType::F32) {
    std::memcpy(out, src, (size_t)cols * 4);
    return true;
  }
  if (type == GgufType::F16 || type == GgufType::BF16) {
    for (int i = 0; i < cols; ++i) {
      const uint8_t* p = src + 2 * i;
      if (type == GgufType::F16) {
        uint16_t h; std::memcpy(&h, p, 2); out[i] = f16_to_f32(h);
      } else {
        uint32_t bits = (uint32_t)p[1] << 24 | (uint32_t)p[0] << 16;
        std::memcpy(&out[i], &bits, 4);
      }
    }
    return true;
  }
  for (int b = 0; b < cols / be; ++b) {
    const uint8_t* s = src + (size_t)b * bb;
    float* d = out + b * be;
    switch (type) {
      case GgufType::Q8_0: deq_q8_0(s, d); break;
      case GgufType::Q4_0: deq_q4_0(s, d); break;
      case GgufType::Q5_0: deq_q5_0(s, d); break;
      case GgufType::Q4_K: deq_q4_k(s, d); break;
      case GgufType::Q6_K: deq_q6_k(s, d); break;
      default: return false;
    }
  }
  return true;
}

bool gguf_gemv(GgufType type, const uint8_t* data, int rows, int cols,
               const float* x, float* y) {
  if (cpu_has_fast_kernels() &&
      ((type == GgufType::Q8_0 && cols % 32 == 0) ||
       ((type == GgufType::Q4_K || type == GgufType::Q6_K) &&
        cols % 256 == 0)))
    return gguf_gemv_fast(type, data, rows, cols, x, y);
  int be = gguf_block_elems(type), bb = gguf_block_bytes(type);
  if (!be || cols % be != 0) return false;
  int blocks_per_row = cols / be;
  // Sub-block activation sums, reused by every row (Q4_K min term).
  std::vector<float> xsum32(cols / 32, 0.f);
  if (type == GgufType::Q4_K)
    for (int i = 0; i < cols; ++i) xsum32[i / 32] += x[i];
#pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const uint8_t* row = data + (size_t)r * blocks_per_row * bb;
    float acc = 0.f;
    if (type == GgufType::Q4_K) {
      for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* s = row + (size_t)b * 144;
        uint16_t hd, hm;
        std::memcpy(&hd, s, 2); std::memcpy(&hm, s + 2, 2);
        float d = f16_to_f32(hd), dmin = f16_to_f32(hm);
        const uint8_t* scales = s + 4;
        const uint8_t* qs = s + 16;
        const float* xb = x + b * 256;
        for (int j = 0; j < 8; ++j) {
          uint8_t sc, mn;
          get_scale_min_k4(j, scales, sc, mn);
          const uint8_t* q = qs + (j / 2) * 32;
          const float* xs = xb + j * 32;
          float dot = 0.f;
          if (j % 2 == 0)
            for (int i = 0; i < 32; ++i) dot += (q[i] & 0x0f) * xs[i];
          else
            for (int i = 0; i < 32; ++i) dot += (q[i] >> 4) * xs[i];
          acc += d * sc * dot - dmin * mn * xsum32[b * 8 + j];
        }
      }
    } else if (type == GgufType::Q6_K) {
      for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* s = row + (size_t)b * 210;
        const uint8_t* ql = s;
        const uint8_t* qh = s + 128;
        const int8_t* sc = (const int8_t*)(s + 192);
        uint16_t hd; std::memcpy(&hd, s + 208, 2);
        float d = f16_to_f32(hd);
        const float* xb = x + b * 256;
        for (int n = 0; n < 2; ++n) {
          float part[16] = {};
          for (int l = 0; l < 32; ++l) {
            int is = l / 16 + n * 8;
            int q1 = ((ql[n*64+l] & 0x0f) | ((qh[n*32+l] & 0x03) << 4)) - 32;
            int q2 = ((ql[n*64+l+32] & 0x0f) | (((qh[n*32+l] >> 2) & 0x03) << 4)) - 32;
            int q3 = ((ql[n*64+l] >> 4) | (((qh[n*32+l] >> 4) & 0x03) << 4)) - 32;
            int q4 = ((ql[n*64+l+32] >> 4) | (((qh[n*32+l] >> 6) & 0x03) << 4)) - 32;
            const float* xs = xb + n * 128 + l;
            part[is] += q1 * xs[0];
            part[is + 2] += q2 * xs[32];
            part[is + 4] += q3 * xs[64];
            part[is + 6] += q4 * xs[96];
          }
          for (int i = 0; i < 8; ++i) acc += d * sc[n * 8 + i] * part[n * 8 + i];
        }
      }
    } else if (type == GgufType::F32) {
      const float* w = (const float*)row;
      for (int i = 0; i < cols; ++i) acc += w[i] * x[i];
    } else {
      // Generic fallback: dequantize block, dot in fp32.
      float tmp[256];
      for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* s = row + (size_t)b * bb;
        switch (type) {
          case GgufType::Q8_0: deq_q8_0(s, tmp); break;
          case GgufType::Q4_0: deq_q4_0(s, tmp); break;
          case GgufType::Q5_0: deq_q5_0(s, tmp); break;
          case GgufType::F16:
          case GgufType::BF16:
            for (int i = 0; i < cols; ++i) {
              const uint8_t* p = row + 2 * i;
              float w;
              if (type == GgufType::F16) {
                uint16_t h; std::memcpy(&h, p, 2); w = f16_to_f32(h);
              } else {
                uint32_t bits = (uint32_t)p[1] << 24 | (uint32_t)p[0] << 16;
                std::memcpy(&w, &bits, 4);
              }
              acc += w * x[i];
            }
            b = blocks_per_row;
            break;
          default: break;
        }
        if (type == GgufType::F16 || type == GgufType::BF16) break;
        const float* xb = x + b * be;
        for (int i = 0; i < be; ++i) acc += tmp[i] * xb[i];
      }
    }
    y[r] = acc;
  }
  return true;
}

bool GgufFile::to_quantized_matrix(const GgufTensor& t, QuantizedMatrix& out,
                                   std::string& err) const {
  return to_quantized_matrix_slice(t, -1, out, err);
}

bool GgufFile::to_quantized_matrix_slice(const GgufTensor& t, int slice,
                                         QuantizedMatrix& out,
                                         std::string& err) const {
  if (slice < 0 && t.dims.size() != 2) {
    err = t.name + ": expected 2D tensor"; return false;
  }
  if (slice >= 0 && (t.dims.size() != 3 || slice >= (int64_t)t.dims[2])) {
    err = t.name + ": bad expert slice"; return false;
  }
  int cols = (int)t.dims[0], rows = (int)t.dims[1];
  if (cols % kBlock != 0) { err = t.name + ": cols not multiple of 32"; return false; }
  out.rows = rows; out.cols = cols;
  int nb = cols / kBlock;
  out.w.resize((size_t)rows * cols);
  out.scales.resize((size_t)rows * nb);
  out.sums.resize((size_t)rows * nb);
  const uint8_t* src = tensor_data(t);
  if (slice >= 0) {
    int be0 = gguf_block_elems(t.type), bb0 = gguf_block_bytes(t.type);
    if (!be0) { err = t.name + ": unsupported type"; return false; }
    src += (size_t)slice * rows * cols / be0 * bb0;
  }

  if (t.type == GgufType::Q8_0) {
    // Block-for-block: same 32-wide blocks, no requantization.
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < nb; ++b) {
        const uint8_t* s = src + ((size_t)r * nb + b) * 34;
        uint16_t h; std::memcpy(&h, s, 2);
        out.scales[(size_t)r * nb + b] = f16_to_f32(h);
        int8_t* dst = out.w.data() + (size_t)r * cols + b * kBlock;
        int sum = 0;
        for (int i = 0; i < kBlock; ++i) {
          int v = std::max(-127, (int)(int8_t)s[2 + i]);
          dst[i] = (int8_t)v; sum += v;
        }
        out.sums[(size_t)r * nb + b] = (int16_t)sum;
      }
    }
    return true;
  }
  // Generic path: dequantize row by row, quantize into blocks.
  int be = gguf_block_elems(t.type), bb = gguf_block_bytes(t.type);
  if (!be || (t.type != GgufType::F32 && t.type != GgufType::F16 &&
              t.type != GgufType::BF16 && t.type != GgufType::Q4_0 &&
              t.type != GgufType::Q5_0 && t.type != GgufType::Q4_K &&
              t.type != GgufType::Q6_K)) {
    err = t.name + ": unsupported type " + gguf_type_name(t.type);
    return false;
  }
  int blocks_per_row = cols / be;
#pragma omp parallel
  {
  std::vector<float> row((size_t)cols);
#pragma omp for schedule(static)
  for (int r = 0; r < rows; ++r) {
    if (t.type == GgufType::F32) {
      std::memcpy(row.data(), src + (size_t)r * cols * 4, (size_t)cols * 4);
    } else if (t.type == GgufType::F16 || t.type == GgufType::BF16) {
      for (int i = 0; i < cols; ++i) {
        const uint8_t* s = src + ((size_t)r * cols + i) * 2;
        if (t.type == GgufType::F16) {
          uint16_t h; std::memcpy(&h, s, 2); row[i] = f16_to_f32(h);
        } else {
          uint32_t bits = (uint32_t)s[1] << 24 | (uint32_t)s[0] << 16;
          std::memcpy(&row[i], &bits, 4);
        }
      }
    } else {
      for (int b = 0; b < blocks_per_row; ++b) {
        const uint8_t* s = src + ((size_t)r * blocks_per_row + b) * (size_t)bb;
        float* d = row.data() + b * be;
        switch (t.type) {
          case GgufType::Q4_0: deq_q4_0(s, d); break;
          case GgufType::Q5_0: deq_q5_0(s, d); break;
          case GgufType::Q4_K: deq_q4_k(s, d); break;
          case GgufType::Q6_K: deq_q6_k(s, d); break;
          default: break;
        }
      }
    }
    QuantizedMatrix one = quantize_matrix(row.data(), 1, cols);
    std::memcpy(out.w.data() + (size_t)r * cols, one.w.data(), (size_t)cols);
    std::memcpy(out.scales.data() + (size_t)r * nb, one.scales.data(), nb * 4);
    std::memcpy(out.sums.data() + (size_t)r * nb, one.sums.data(), nb * 2);
  }
  }  // omp parallel
  return true;
}

}  // namespace fluxcore
