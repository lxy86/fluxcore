// Muse Glimmer (muse-glimmer) synthetic-fixture test: writes a tiny
// F32 GGUF with the Glimmer layer graph (gated attention, 3:1
// sliding-window/NoPE, sandwich post-norms, embed norm, logit scale +
// softcap), then checks Model logits against a scalar reference
// forward transcribed from llama.cpp's muse-glimmer graph
// (src/models/muse-glimmer.cpp + conversion/muse_glimmer.py: NORM
// interleaved RoPE on SWA layers only, gate = sigmoid(attn_gate(x))
// * attn_out, post-norms before residuals, logit scale then
// softcap), batched vs token-by-token
// equivalence, and greedy generation agreement.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "fluxcore/chat.h"
#include "fluxcore/model.h"

using namespace fluxcore;
static int failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    if (!(cond)) {                                      \
      std::printf("::error::FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
      failures++;                                       \
    }                                                   \
  } while (0)

// Tiny Glimmer geometry: 4 layers ([swa,swa,swa,global]), window 4 so
// a >4-token prompt exercises SWA masking.
constexpr int E = 64, H = 4, KV = 2, D = 16, QD = H * D, KVD = KV * D;
constexpr int FF = 128, NL = 4, VOCAB = 96, WIN = 4;
constexpr float EPS = 1e-5f, POST_EPS = 1e-8f, THETA = 500000.f;
constexpr float LOGIT_SCALE = 0.19611613f, SOFTCAP = 20.f;

static uint64_t rng_state = 0x123456789abcdefULL;
static float frand(float scale) {
  rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  uint64_t v = rng_state * 0x2545F4914F6CDD1DULL;
  return ((v >> 40) / 16777216.f - 0.5f) * 2.f * scale;
}

struct Tensor {
  std::string name;
  std::vector<uint64_t> dims;  // GGUF order [cols, rows]
  std::vector<float> data;     // row-major [rows][cols]
};
static std::vector<Tensor> tensors;
static std::map<std::string, const Tensor*> by_name;
static void add(const std::string& name, int rows, int cols, float scale,
                float base = 0.f) {
  Tensor t;
  t.name = name;
  t.dims = {(uint64_t)cols, (uint64_t)rows};
  t.data.resize((size_t)rows * cols);
  for (auto& v : t.data) v = base + frand(scale);
  tensors.push_back(std::move(t));
}
static const std::vector<float>& W(const std::string& name) {
  return by_name[name]->data;
}

static void build_tensors() {
  add("token_embd.weight", VOCAB, E, 0.5f);
  add("output_norm.weight", 1, E, 0.1f, 1.f);
  add("output.weight", VOCAB, E, 0.3f);
  for (int li = 0; li < NL; ++li) {
    std::string p = "blk." + std::to_string(li) + ".";
    add(p + "attn_norm.weight", 1, E, 0.1f, 1.f);
    add(p + "post_attention_norm.weight", 1, E, 0.1f, 1.f);
    add(p + "attn_q.weight", QD, E, 0.12f);
    add(p + "attn_k.weight", KVD, E, 0.12f);
    add(p + "attn_v.weight", KVD, E, 0.12f);
    add(p + "attn_q_norm.weight", 1, D, 0.05f, 3.87f);  // qk_scale folded
    add(p + "attn_k_norm.weight", 1, D, 0.0f, 1.f);
    add(p + "attn_gate.weight", QD, E, 0.12f);
    add(p + "attn_output.weight", E, QD, 0.12f);
    add(p + "ffn_norm.weight", 1, E, 0.1f, 1.f);
    add(p + "post_ffw_norm.weight", 1, E, 0.1f, 1.f);
    add(p + "ffn_gate.weight", FF, E, 0.12f);
    add(p + "ffn_up.weight", FF, E, 0.12f);
    add(p + "ffn_down.weight", E, FF, 0.12f);
  }
  for (auto& t : tensors) by_name[t.name] = &t;
}

// ---- GGUF writer (v3, F32 tensors) ----
struct Writer {
  std::vector<uint8_t> buf;
  template <typename T> void put(T v) {
    const uint8_t* p = (const uint8_t*)&v;
    buf.insert(buf.end(), p, p + sizeof(T));
  }
  void str(const std::string& s) {
    put<uint64_t>(s.size());
    buf.insert(buf.end(), s.begin(), s.end());
  }
  void kv_str(const std::string& k, const std::string& v) {
    str(k); put<uint32_t>(8); str(v);
  }
  void kv_u32(const std::string& k, uint32_t v) {
    str(k); put<uint32_t>(4); put<uint32_t>(v);
  }
  void kv_f32(const std::string& k, float v) {
    str(k); put<uint32_t>(6); put<float>(v);
  }
};
static bool write_gguf(const std::string& path) {
  Writer w;
  w.put<uint32_t>(0x46554747u);  // GGUF
  w.put<uint32_t>(3);
  w.put<uint64_t>(tensors.size());
  // KV count: arch,name,block,embd,ff,ctx,heads,kv,keylen,rope,eps,
  // swa,pattern,softcap,scale,tokens,types,bos,eos = 19
  w.put<uint64_t>(22);
  const std::string a = "muse-glimmer";
  w.kv_str("general.architecture", a);
  w.kv_str("general.name", "glimmer-tiny");
  w.kv_u32(a + ".block_count", NL);
  w.kv_u32(a + ".embedding_length", E);
  w.kv_u32(a + ".feed_forward_length", FF);
  w.kv_u32(a + ".context_length", 4096);
  w.kv_u32(a + ".attention.head_count", H);
  w.kv_u32(a + ".attention.head_count_kv", KV);
  w.kv_u32(a + ".attention.key_length", D);
  w.kv_f32(a + ".rope.freq_base", THETA);
  w.kv_f32(a + ".rope.freq_base_swa", THETA);
  w.kv_f32(a + ".attention.layer_norm_rms_epsilon", EPS);
  w.kv_u32(a + ".attention.sliding_window", WIN);
  w.str(a + ".attention.sliding_window_pattern");
  w.put<uint32_t>(9); w.put<uint32_t>(7); w.put<uint64_t>(NL);
  for (int i = 0; i < NL; ++i) w.put<uint8_t>(i % 4 != 3 ? 1 : 0);
  w.kv_f32(a + ".final_logit_softcapping", SOFTCAP);
  w.kv_f32(a + ".logit_scale", LOGIT_SCALE);
  w.str("tokenizer.ggml.tokens");
  w.put<uint32_t>(9); w.put<uint32_t>(8); w.put<uint64_t>(VOCAB);
  for (int i = 0; i < VOCAB; ++i) {
    if (i == 0) w.str("<|begin_of_text|>");
    else if (i == 1) w.str("<|end_of_text|>");
    else if (i == 2) w.str("<|start|>");
    else if (i == 3) w.str("<|message|>");
    else if (i == 4) w.str("<|eot|>");
    // inkling2 whole-piece tokens (byte-mapped forms).
    else if (i == 5) w.str("The");
    else if (i == 6) w.str("\xc4\xa0" "capital");   // " capital"
    else if (i == 7) w.str("123");
    else if (i == 8) w.str("4");
    else if (i == 9) w.str("camel");
    else if (i == 10) w.str("Case");
    else if (i == 11) w.str("\xc4\xa0" "don't");  // " don't"
    else w.str("tok" + std::to_string(i));
  }
  w.str("tokenizer.ggml.token_type");
  w.put<uint32_t>(9); w.put<uint32_t>(5); w.put<uint64_t>(VOCAB);
  for (int i = 0; i < VOCAB; ++i) w.put<int32_t>(i < 5 ? 3 : 1);
  w.kv_str("tokenizer.ggml.pre", "inkling2");
  w.kv_u32("tokenizer.ggml.add_bos_token", 1);
  w.kv_u32("tokenizer.ggml.bos_token_id", 0);
  w.kv_u32("tokenizer.ggml.eos_token_id", 1);
  uint64_t off = 0;
  for (auto& t : tensors) {
    w.str(t.name);
    w.put<uint32_t>((uint32_t)t.dims.size());
    for (uint64_t d : t.dims) w.put<uint64_t>(d);
    w.put<uint32_t>(0);  // F32
    w.put<uint64_t>(off);
    off += t.data.size() * 4;
    off = (off + 31) / 32 * 32;
  }
  while (w.buf.size() % 32) w.buf.push_back(0);
  size_t data_start = w.buf.size();
  w.buf.resize(data_start + off, 0);
  off = 0;
  for (auto& t : tensors) {
    std::memcpy(w.buf.data() + data_start + off, t.data.data(),
                t.data.size() * 4);
    off += t.data.size() * 4;
    off = (off + 31) / 32 * 32;
  }
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  std::fwrite(w.buf.data(), 1, w.buf.size(), f);
  std::fclose(f);
  return true;
}

// ---- independent scalar reference forward ----
static void rms(const float* x, const float* w, float* y, int n, float eps) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  float inv = 1.f / std::sqrt((float)(ss / n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.f);
}
static void matvec(const std::vector<float>& m, const float* x, float* y,
                   int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    double dot = 0;
    for (int i = 0; i < cols; ++i) dot += (double)m[(size_t)r * cols + i] * x[i];
    y[r] = (float)dot;
  }
}
static std::vector<float> reference_logits(const std::vector<int>& ids) {
  const int T = ids.size();
  std::vector<float> kc((size_t)NL * KV * T * D), vc(kc.size());
  std::vector<float> x(E), xb(E), q(QD), k(KVD), v(KVD), gate(QD), attn(QD);
  std::vector<float> fg(FF), fu(FF), logits(VOCAB);
  for (int pos = 0; pos < T; ++pos) {
    const float* emb = W("token_embd.weight").data() + (size_t)ids[pos] * E;
    rms(emb, nullptr, x.data(), E, EPS);
    for (int li = 0; li < NL; ++li) {
      std::string p = "blk." + std::to_string(li) + ".";
      bool swa = li % 4 != 3;
      rms(x.data(), W(p + "attn_norm.weight").data(), xb.data(), E, EPS);
      matvec(W(p + "attn_q.weight"), xb.data(), q.data(), QD, E);
      matvec(W(p + "attn_k.weight"), xb.data(), k.data(), KVD, E);
      matvec(W(p + "attn_v.weight"), xb.data(), v.data(), KVD, E);
      matvec(W(p + "attn_gate.weight"), xb.data(), gate.data(), QD, E);
      for (int h = 0; h < H; ++h)
        rms(q.data() + h * D, W(p + "attn_q_norm.weight").data(),
            q.data() + h * D, D, EPS);
      for (int h = 0; h < KV; ++h)
        rms(k.data() + h * D, W(p + "attn_k_norm.weight").data(),
            k.data() + h * D, D, EPS);
      if (swa) {
        auto rope = [&](float* vec, int nh) {
          for (int h = 0; h < nh; ++h)
            for (int i = 0; i < D / 2; ++i) {
              float ang = pos * std::pow(THETA, -2.f * i / D);
              float c = std::cos(ang), s = std::sin(ang);
              float* vv = vec + h * D;
              // llama.cpp NORM RoPE: interleaved pairs (2i, 2i+1).
              // The converter un-permutes HF rotate_half Q/K into
              // this layout; NeoX pairing (i, i+D/2) is the bug that
              // degenerated real-model output on Colab.
              float aa = vv[2 * i], bb = vv[2 * i + 1];
              vv[2 * i] = aa * c - bb * s;
              vv[2 * i + 1] = aa * s + bb * c;
            }
        };
        rope(q.data(), H);
        rope(k.data(), KV);
      }
      size_t lo = (size_t)li * KV * T * D;
      for (int h = 0; h < KV; ++h) {
        std::memcpy(&kc[lo + ((size_t)h * T + pos) * D], k.data() + h * D, D * 4);
        std::memcpy(&vc[lo + ((size_t)h * T + pos) * D], v.data() + h * D, D * 4);
      }
      int t0 = swa ? std::max(0, pos - WIN + 1) : 0;
      for (int h = 0; h < H; ++h) {
        int kvh = h / (H / KV);
        std::vector<float> sc(pos + 1, 0);
        float mx = -1e30f;
        for (int t = t0; t <= pos; ++t) {
          double dot = 0;
          const float* kt = &kc[lo + ((size_t)kvh * T + t) * D];
          for (int i = 0; i < D; ++i) dot += (double)q[h * D + i] * kt[i];
          sc[t] = (float)dot / std::sqrt((float)D);
          mx = std::max(mx, sc[t]);
        }
        double sum = 0;
        for (int t = t0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
        for (int i = 0; i < D; ++i) attn[h * D + i] = 0;
        for (int t = t0; t <= pos; ++t) {
          float wgt = (float)(sc[t] / sum);
          const float* vt = &vc[lo + ((size_t)kvh * T + t) * D];
          for (int i = 0; i < D; ++i) attn[h * D + i] += wgt * vt[i];
        }
      }
      for (int i = 0; i < QD; ++i)
        attn[i] *= 1.f / (1.f + std::exp(-gate[i]));
      matvec(W(p + "attn_output.weight"), attn.data(), xb.data(), E, QD);
      rms(xb.data(), W(p + "post_attention_norm.weight").data(), xb.data(),
          E, POST_EPS);
      for (int i = 0; i < E; ++i) x[i] += xb[i];
      rms(x.data(), W(p + "ffn_norm.weight").data(), xb.data(), E, EPS);
      matvec(W(p + "ffn_gate.weight"), xb.data(), fg.data(), FF, E);
      matvec(W(p + "ffn_up.weight"), xb.data(), fu.data(), FF, E);
      for (int i = 0; i < FF; ++i)
        fg[i] = fg[i] / (1.f + std::exp(-fg[i])) * fu[i];
      matvec(W(p + "ffn_down.weight"), fg.data(), xb.data(), E, FF);
      rms(xb.data(), W(p + "post_ffw_norm.weight").data(), xb.data(), E,
          POST_EPS);
      for (int i = 0; i < E; ++i) x[i] += xb[i];
    }
    rms(x.data(), W("output_norm.weight").data(), xb.data(), E, EPS);
    matvec(W("output.weight"), xb.data(), logits.data(), VOCAB, E);
    for (auto& v : logits) v = SOFTCAP * std::tanh(v * LOGIT_SCALE / SOFTCAP);
  }
  return logits;
}

int main() {
  build_tensors();
  const std::string path = "/tmp/fluxcore_glimmer_tiny.gguf";
  CHECK(write_gguf(path), "write fixture");
  Model model;
  std::string err;
  CHECK(model.load(path, err), "load: %s", err.c_str());
  if (failures) return 1;
  CHECK(model.config().arch == "muse-glimmer", "arch");
  CHECK(model.config().sliding_window == WIN, "window");
  CHECK(model.config().layer_is_swa(0) && !model.config().layer_is_swa(3),
        "swa pattern");
  // Prompt longer than the window: SWA masking + NoPE global layer.
  std::vector<int> ids = {0, 5, 9, 13, 21, 34, 55, 7, 42};
  auto ref = reference_logits(ids);
  auto got = model.prompt_logits(ids, false);
  double max_abs = 0;
  for (int i = 0; i < VOCAB; ++i)
    max_abs = std::max(max_abs, (double)std::fabs(got[i] - ref[i]));
  std::printf("  glimmer logits vs reference max_abs=%.3e\n", max_abs);
  CHECK(max_abs < 1e-3, "logits diverge: %g", max_abs);
  auto got_b = model.prompt_logits(ids, true);
  double max_b = 0;
  for (int i = 0; i < VOCAB; ++i)
    max_b = std::max(max_b, (double)std::fabs(got_b[i] - got[i]));
  std::printf("  glimmer batched vs token max_abs=%.3e\n", max_b);
  CHECK(max_b < 1e-3, "batched diverges: %g", max_b);
  // Greedy generation runs and is deterministic.
  GenParams p;
  p.max_tokens = 16; p.temperature = 0;
  auto r1 = model.generate(ids, p);
  auto r2 = model.generate(ids, p);
  CHECK(r1.output_ids == r2.output_ids && !r1.output_ids.empty(),
        "greedy deterministic");
  // Chat template shape.
  std::string chat = build_chat_prompt("muse-glimmer", {{"user", "hi"}});
  CHECK(chat.rfind("<|begin_of_text|><|start|>system<|message|>", 0) == 0,
        "chat prefix: %s", chat.c_str());
  CHECK(chat.size() >= 18 &&
            chat.compare(chat.size() - 18, 18, "<|start|>assistant") == 0,
        "chat generation prompt");
  CHECK(chat.find("Reasoning strength: 512.") != std::string::npos,
        "chat reasoning strength (xhigh default)");
  CHECK(chat.find("Knowledge cutoff: 2026-02-28.") != std::string::npos,
        "chat cutoff");
  CHECK(chat.find("# Valid recipients:") != std::string::npos,
        "chat recipients");
  // inkling2 tokenizer: GPT-4o pre-tokenization + ignore_merges
  // whole-piece shortcut (no merges in fixture, so only whole
  // pieces can resolve).
  auto& tok = model.tokenizer();
  CHECK(tok.encode("The capital") == std::vector<int>({0, 5, 6}),
        "inkling2 whole-piece");
  CHECK(tok.encode("1234", false) == std::vector<int>({7, 8}),
        "inkling2 digits 1-3");
  CHECK(tok.encode("camelCase", false) == std::vector<int>({9, 10}),
        "inkling2 case split");
  CHECK(tok.encode(" don't", false) == std::vector<int>({11}),
        "inkling2 contraction suffix");
  auto enc = model.tokenizer().encode(chat);
  CHECK(!enc.empty() && enc[0] == 0, "chat encodes with BOS");
  std::printf(failures ? "glimmer FAILED (%d)\n" : "glimmer ok\n", failures);
  return failures ? 1 : 0;
}
