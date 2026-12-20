// Tests: GGUF parsing/dequantization on a synthetic file written here,
// tokenizer round-trip, JSON round-trip. No model download needed.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "fluxcore/gguf.h"
#include "fluxcore/json.h"
#include "fluxcore/tokenizer.h"

using namespace fluxcore;
static int failures = 0;
#define CHECK(cond, msg)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      std::cerr << "::error::FAIL: " << msg << " (line " << __LINE__ << ")\n"; \
      ++failures;                                               \
    }                                                           \
  } while (0)

namespace {
struct Writer {
  std::string buf;
  template <typename T> void put(T v) { buf.append((char*)&v, sizeof(T)); }
  void str(const std::string& s) { put<uint64_t>(s.size()); buf += s; }
  void pad(size_t align) { while (buf.size() % align) buf += '\0'; }
};
uint16_t f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int exp = (int)((x >> 23) & 0xff) - 112;
  uint32_t frac = x & 0x7fffff;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00);
  return (uint16_t)(sign | (exp << 10) | (frac >> 13));
}
}  // namespace

int main() {
  std::printf("::notice::test_gguf_tokenizer start\n");
  // Build a tiny GGUF v3: metadata + tokenizer vocab/merges + tensors
  // (F32 vector, Q8_0 matrix 64x2, Q4_K matrix 256x1).
  Writer w;
  w.put<uint32_t>(0x46554747u);  // GGUF
  w.put<uint32_t>(3);
  w.put<uint64_t>(3);  // tensors
  // KV count computed below: arch, alignment, tokens, merges, token_type,
  // bos, eos = 7
  w.put<uint64_t>(7);
  auto kv_str = [&](const std::string& k, const std::string& v) {
    w.str(k); w.put<uint32_t>(8); w.str(v);
  };
  kv_str("general.architecture", "qwen2");
  w.str("general.alignment"); w.put<uint32_t>(4); w.put<uint32_t>(32);
  // vocab: byte-level tokens for a few strings. Use raw ASCII letters:
  // GPT-2 mapping keeps '!'..'~' as themselves; space maps to U+0120 (Ġ).
  std::vector<std::string> vocab = {"h", "e", "l", "o", "he", "hel", "hell",
                                    "hello", "\xc4\xa0world", "w", "or", "ld",
                                    "<|im_start|>", "<|im_end|>"};
  w.str("tokenizer.ggml.tokens"); w.put<uint32_t>(9);
  w.put<uint32_t>(8); w.put<uint64_t>(vocab.size());
  for (auto& t : vocab) w.str(t);
  std::vector<std::string> merges = {"h e", "he l", "hel l", "hell o",
                                     "w or", "wor ld"};
  // note: "wor" not in vocab as standalone merge result is fine for BPE here
  w.str("tokenizer.ggml.merges"); w.put<uint32_t>(9);
  w.put<uint32_t>(8); w.put<uint64_t>(merges.size());
  for (auto& m : merges) w.str(m);
  w.str("tokenizer.ggml.token_type"); w.put<uint32_t>(9);
  w.put<uint32_t>(5); w.put<uint64_t>(vocab.size());
  for (size_t i = 0; i < vocab.size(); ++i)
    w.put<int32_t>(i >= vocab.size() - 2 ? 3 : 1);
  w.str("tokenizer.ggml.bos_token_id"); w.put<uint32_t>(4); w.put<uint32_t>(12);
  w.str("tokenizer.ggml.eos_token_id"); w.put<uint32_t>(4); w.put<uint32_t>(13);

  // Tensor directory. Data layout offsets relative to aligned data start.
  // t0: norm F32 [4]; t1: mat Q8_0 [64,2]; t2: kmat Q4_K [256,1]
  auto tensor_hdr = [&](const std::string& name, std::vector<uint64_t> dims,
                        uint32_t type, uint64_t off) {
    w.str(name);
    w.put<uint32_t>((uint32_t)dims.size());
    for (auto d : dims) w.put<uint64_t>(d);
    w.put<uint32_t>(type);
    w.put<uint64_t>(off);
  };
  tensor_hdr("norm.weight", {4}, 0, 0);
  tensor_hdr("mat.weight", {64, 2}, 8, 32);
  tensor_hdr("kmat.weight", {256, 1}, 12, 32 + 2 * 2 * 34);
  w.pad(32);
  // data
  float norm[4] = {1.f, 2.f, 3.f, 4.f};
  w.buf.append((char*)norm, 16);
  w.pad(32);
  // Q8_0 rows: row0 blocks scale 0.5 values 0..31 / -32..-1; row1 scale 0.25 all 4
  for (int r = 0; r < 2; ++r)
    for (int b = 0; b < 2; ++b) {
      w.put<uint16_t>(f32_to_f16(r == 0 ? 0.5f : 0.25f));
      for (int i = 0; i < 32; ++i) {
        int8_t v = r == 0 ? (int8_t)(b == 0 ? i : i - 32) : (int8_t)4;
        w.put<int8_t>(v);
      }
    }
  // Q4_K block: d=1, dmin=0, scales all 1 (sub-block scale 1, min 0), qs pattern
  {
    w.put<uint16_t>(f32_to_f16(1.f));
    w.put<uint16_t>(f32_to_f16(0.f));
    uint8_t scales[12] = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};
    // get_scale_min_k4: j<4 sc=q[j]&63 mn=q[j+4]&63; j>=4 sc=(q[j+4]&0xf)|...
    // with above: j=0..3 sc=1 mn=0; j=4..7 sc=q[8..11]&0xf=1, mn=q[8..11]>>4=0
    w.buf.append((char*)scales, 12);
    for (int i = 0; i < 128; ++i) w.put<uint8_t>(0x21);  // lo=1 hi=2
  }

  const std::string path = "/tmp/fluxcore_test.gguf";
  { std::ofstream f(path, std::ios::binary); f << w.buf; }

  GgufFile g;
  std::string err;
  CHECK(g.open(path, err), "gguf open: " + err);
  CHECK(g.version() == 3, "version");
  CHECK(g.meta_string("general.architecture") == "qwen2", "arch meta");
  CHECK(g.tensors().size() == 3, "tensor count");
  const GgufTensor* norm_t = g.find("norm.weight");
  CHECK(norm_t != nullptr, "find norm");
  std::vector<float> nv;
  CHECK(g.dequantize(*norm_t, nv) && nv.size() == 4 && nv[2] == 3.f, "f32 dequant");

  const GgufTensor* mat = g.find("mat.weight");
  QuantizedMatrix qm;
  CHECK(g.to_quantized_matrix(*mat, qm, err), "q8_0 convert: " + err);
  CHECK(qm.rows == 2 && qm.cols == 64, "q8_0 shape");
  CHECK(qm.scales[0] == 0.5f && qm.w[5] == 5 && qm.w[32] == -32, "q8_0 values");
  CHECK(qm.sums[0] == (0 + 31) * 32 / 2, "q8_0 block sum");

  const GgufTensor* kmat = g.find("kmat.weight");
  std::vector<float> kv;
  CHECK(g.dequantize(*kmat, kv) && kv.size() == 256, "q4_k dequant size");
  // sub-block 0 uses low nibbles =1, sub-block1 high=2, alternating pairs
  CHECK(std::fabs(kv[0] - 1.f) < 1e-6 && std::fabs(kv[32] - 2.f) < 1e-6 &&
            std::fabs(kv[64] - 1.f) < 1e-6,
        "q4_k values");
  QuantizedMatrix kq;
  CHECK(g.to_quantized_matrix(*kmat, kq, err), "q4_k convert: " + err);
  CHECK(kq.rows == 1 && kq.cols == 256, "q4_k shape");

  Tokenizer tok;
  CHECK(tok.load(g, err), "tokenizer load: " + err);
  CHECK(tok.eos_id() == 13, "eos id");
  auto ids = tok.encode("hello");
  CHECK(ids.size() == 1 && ids[0] == 7, "bpe hello single token");
  CHECK(tok.decode(ids) == "hello", "decode hello");
  auto ids2 = tok.encode("<|im_start|>hello<|im_end|>");
  CHECK(ids2.size() == 3 && ids2[0] == 12 && ids2[2] == 13, "special tokens");
  CHECK(tok.decode(ids2) == "<|im_start|>hello<|im_end|>", "special round-trip");

  // JSON round-trip incl. unicode escape + nested
  json::Value v;
  CHECK(json::parse("{\"a\":[1,2.5,\"x\\u4e2d\\n\"],\"b\":true,\"c\":null}", v, err),
        "json parse: " + err);
  CHECK(v.get("a") && v.get("a")->arr.size() == 3, "json array");
  CHECK(v.get("a")->arr[2].str == "x\xe4\xb8\xad\n", "json unicode");
  std::string dumped = json::dump(v);
  json::Value v2;
  CHECK(json::parse(dumped, v2, err), "json reparse");
  CHECK(v2.get_bool("b", false), "json bool round-trip");

  if (failures == 0) std::cout << "all gguf/tokenizer/json tests passed\n";
  return failures ? 1 : 0;
}
