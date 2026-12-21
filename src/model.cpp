#include "fluxcore/model.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <numeric>

namespace fluxcore {
namespace {

void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  float inv = 1.f / std::sqrt((float)(ss / n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void rms_norm_noweight(const float* x, float* y, int n, float eps) {
  double ss = 0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  float inv = 1.f / std::sqrt((float)(ss / n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
}

// Glimmer head: logits *= logit_scale, then tanh softcap.
void apply_logit_scale_softcap(float* logits, int n, float scale,
                               float softcap) {
  if (scale == 1.f && softcap <= 0.f) return;
  for (int i = 0; i < n; ++i) {
    float v = logits[i] * scale;
    if (softcap > 0.f) v = softcap * std::tanh(v / softcap);
    logits[i] = v;
  }
}

void rope(float* vec, int n_head, int head_dim, int pos, float theta,
          const float* freq_factors = nullptr, bool interleaved = false) {
  // NeoX style: rotate pairs (i, i + head_dim/2).
  int half = head_dim / 2;
  for (int h = 0; h < n_head; ++h) {
    float* v = vec + h * head_dim;
    for (int i = 0; i < half; ++i) {
      float freq = std::pow(theta, -2.f * i / head_dim);
      if (freq_factors) freq /= freq_factors[i];
      float ang = pos * freq;
      float c = std::cos(ang), s = std::sin(ang);
      if (interleaved) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
      } else {
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
      }
    }
  }
}

// RMSNorm for T rows (row stride = n). Same math as rms_norm per row.
void rms_norm_batch(const float* X, const float* w, float* Y, int T, int n,
                    float eps) {
#pragma omp parallel for schedule(static) if ((size_t)T * n >= 16384)
  for (int t = 0; t < T; ++t) rms_norm(X + (size_t)t * n, w, Y + (size_t)t * n, n, eps);
}

// NeoX RoPE with a precomputed cos/sin row for this position
// (cos_row[i] = cos(pos * theta^(-2i/head_dim)), i in [0, head_dim/2)).
// Identical values to rope(), without recomputing pow/cos/sin per head.
void rope_apply(float* vec, int n_head, int head_dim, const float* cos_row,
                const float* sin_row, bool interleaved = false) {
  int half = head_dim / 2;
  for (int h = 0; h < n_head; ++h) {
    float* v = vec + h * head_dim;
    for (int i = 0; i < half; ++i) {
      float c = cos_row[i], s = sin_row[i];
      if (interleaved) {
        float a = v[2 * i], b = v[2 * i + 1];
        v[2 * i] = a * c - b * s;
        v[2 * i + 1] = a * s + b * c;
      } else {
        float a = v[i], b = v[i + half];
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
      }
    }
  }
}

uint64_t rng_next(uint64_t& s) {  // xorshift64*
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545F4914F6CDD1DULL;
}
float rng_float(uint64_t& s) { return (rng_next(s) >> 40) * (1.f / 16777216.f); }

// Native-or-repacked projection job / direct call.
GemvJob proj_job(const GgufFile& g, const GgufTensor* t,
                 const RepackedMatrix& r, int rows, int cols,
                 const float* x, float* y,
                 const CompactMatrix& cm = CompactMatrix{}) {
  GemvJob j;
  j.type = t->type;
  j.data = g.tensor_data(*t);
  j.repacked = r.empty() ? nullptr : &r;
  if (!cm.empty() && cpu_has_fast_kernels()) j.compact_view = cm.view();
  j.rows = rows; j.cols = cols; j.x = x; j.y = y;
  return j;
}
void proj(const GgufFile& g, const GgufTensor* t, const RepackedMatrix& r,
          int rows, int cols, const float* x, float* y,
          const CompactMatrix& cm = CompactMatrix{}) {
  if (!cm.empty() && cpu_has_fast_kernels()) gguf_gemv_compact(cm, x, y);
  else if (!r.empty() && cpu_has_fast_kernels()) gguf_gemv_repacked(r, x, y);
  else gguf_gemv(t->type, g.tensor_data(*t), rows, cols, x, y);
}

// Batched-projection job: T token rows (stride = cols in, rows out).
GemmJob proj_gemm_job(const GgufFile& g, const GgufTensor* t,
                      const RepackedMatrix& r, int rows, int cols,
                      const float* X, int T, float* Y,
                      const CompactMatrix& cm = CompactMatrix{}) {
  GemmJob j;
  j.type = t->type;
  j.data = g.tensor_data(*t);
  if (!cm.empty() && cpu_has_fast_kernels()) j.compact_view = cm.view();
  else if (!r.empty() && cpu_has_fast_kernels()) j.repacked_view = r.view();
  j.rows = rows; j.cols = cols;
  j.X = X; j.T = T; j.x_stride = cols;
  j.Y = Y; j.y_stride = rows;
  return j;
}

}  // namespace

void moe_topk(const float* logits, int n_expert, int k, bool renorm,
              std::vector<int>& ids, std::vector<float>& weights) {
  k = std::min(k, n_expert);
  std::vector<int> idx(n_expert);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  float mx = *std::max_element(logits, logits + n_expert);
  double sum = 0;
  std::vector<double> prob(n_expert);
  for (int i = 0; i < n_expert; ++i) {
    prob[i] = std::exp((double)logits[i] - mx);
    sum += prob[i];
  }
  ids.assign(idx.begin(), idx.begin() + k);
  weights.resize(k);
  double wsum = 0;
  for (int i = 0; i < k; ++i) {
    weights[i] = (float)(prob[ids[i]] / sum);
    wsum += weights[i];
  }
  if (renorm && wsum > 0)
    for (float& w : weights) w = (float)(w / wsum);
}

bool Model::load(const std::string& path, std::string& err,
                 const LoadOptions& opts) {
  GgufFile& g = gguf_;
  if (!g.open(path, err)) return false;
  cfg_.arch = g.meta_string("general.architecture");
  if (cfg_.arch != "qwen2" && cfg_.arch != "qwen3" && cfg_.arch != "olmoe" &&
      cfg_.arch != "qwen2moe" && cfg_.arch != "qwen3moe" &&
      cfg_.arch != "llama" && cfg_.arch != "muse-glimmer") {
    err = "unsupported architecture '" + cfg_.arch +
          "' (qwen2/qwen3/llama/muse-glimmer dense, "
          "olmoe/qwen2moe/qwen3moe MoE)";
    return false;
  }
  const std::string& a = cfg_.arch;
  cfg_.n_layer = (int)g.meta_int(a + ".block_count", 0);
  cfg_.n_embd = (int)g.meta_int(a + ".embedding_length", 0);
  cfg_.n_head = (int)g.meta_int(a + ".attention.head_count", 0);
  cfg_.n_head_kv = (int)g.meta_int(a + ".attention.head_count_kv", cfg_.n_head);
  cfg_.n_ff = (int)g.meta_int(a + ".feed_forward_length", 0);
  cfg_.n_ctx_train = (int)g.meta_int(a + ".context_length", 4096);
  cfg_.rope_theta = (float)g.meta_float(a + ".rope.freq_base", 10000.0);
  cfg_.rms_eps = (float)g.meta_float(a + ".attention.layer_norm_rms_epsilon", 1e-6);
  cfg_.head_dim = cfg_.n_head ? cfg_.n_embd / cfg_.n_head : 0;
  // Qwen3 may carry explicit head dim via key/value lengths.
  int64_t kl = g.meta_int(a + ".attention.key_length", 0);
  if (kl > 0) cfg_.head_dim = (int)kl;
  cfg_.n_expert = (int)g.meta_int(a + ".expert_count", 0);
  cfg_.n_expert_used = (int)g.meta_int(a + ".expert_used_count", 0);
  cfg_.moe_renorm_topk = cfg_.arch != "olmoe";  // OLMoE norm_topk_prob=false
  // llama.cpp NORM (interleaved) RoPE layout: llama and muse-glimmer
  // (the Glimmer converter un-permutes Q/K from HF rotate_half layout
  // into interleaved pairs; NeoX pairing here degenerates output).
  cfg_.rope_interleaved = cfg_.arch == "llama" || cfg_.is_glimmer();
  cfg_.expert_ff = (int)g.meta_int(a + ".expert_feed_forward_length", 0);
  if (cfg_.is_glimmer()) {
    cfg_.sliding_window =
        (int)g.meta_int(a + ".attention.sliding_window", 2048);
    // SWA layers use rope.freq_base_swa when present (official GGUF
    // carries both keys, both 500000); global layers are NoPE.
    cfg_.rope_theta =
        (float)g.meta_float(a + ".rope.freq_base_swa", cfg_.rope_theta);
    cfg_.logit_scale = (float)g.meta_float(a + ".logit_scale", 1.0);
    cfg_.logit_softcap =
        (float)g.meta_float(a + ".final_logit_softcapping", 0.0);
    auto it = g.meta().find(a + ".attention.sliding_window_pattern");
    if (it != g.meta().end() &&
        it->second.kind == GgufValue::Array) {
      for (auto& v : it->second.arr)
        cfg_.swa_pattern.push_back(v.b || v.i ? 1 : 0);
    }
    // Scalar period form (older conversions): pattern length P means
    // the last layer of each period is global.
    if (cfg_.swa_pattern.empty()) {
      int64_t period =
          g.meta_int(a + ".attention.sliding_window_pattern", 4);
      if (period > 1)
        for (int i = 0; i < cfg_.n_layer; ++i)
          cfg_.swa_pattern.push_back(i % period != period - 1 ? 1 : 0);
    }
  }
  // OLMoE norm_topk_prob=false
  name_ = g.meta_string("general.name", path);
  if (!cfg_.n_layer || !cfg_.n_embd || !cfg_.n_head || !cfg_.head_dim) {
    err = "incomplete model metadata";
    return false;
  }
  if (!tok_.load(g, err)) return false;
  cfg_.n_vocab = tok_.vocab_size();

  auto load_mat = [&](const std::string& name, QuantizedMatrix& m) -> bool {
    const GgufTensor* t = g.find(name);
    if (!t) { err = "missing tensor " + name; return false; }
    return g.to_quantized_matrix(*t, m, err);
  };
  auto load_vec = [&](const std::string& name, std::vector<float>& v,
                      bool required) -> bool {
    const GgufTensor* t = g.find(name);
    if (!t) {
      if (required) err = "missing tensor " + name;
      return !required;
    }
    return g.dequantize(*t, v);
  };

  // Llama runs native like MoE: int8 activation quantization measurably
  // degrades it (heavy-tailed norms, same failure as OLMoE).
  native_dense_ = cfg_.arch == "llama" || cfg_.is_glimmer();
  const bool native = cfg_.is_moe() || native_dense_;
  if (native) {
    t_embd_ = g.find("token_embd.weight");
    t_output_ = g.find("output.weight");
    if (!t_embd_) { err = "missing token_embd.weight"; return false; }
    tied_ = t_output_ == nullptr;
    if (tied_) t_output_ = t_embd_;
  } else {
    if (!load_mat("token_embd.weight", tok_embd_)) return false;
    if (g.find("output.weight")) {
      if (!load_mat("output.weight", output_)) return false;
      tied_ = false;
    }
  }
  if (!load_vec("output_norm.weight", output_norm_, true)) return false;
  load_vec("rope_freqs.weight", rope_freqs_, false);  // Llama-3 RoPE scaling

  layers_.resize(cfg_.n_layer);
  for (int i = 0; i < cfg_.n_layer; ++i) {
    Layer& L = layers_[i];
    std::string p = "blk." + std::to_string(i) + ".";
    if (!load_vec(p + "attn_norm.weight", L.attn_norm, true)) return false;
    if (!load_vec(p + "ffn_norm.weight", L.ffn_norm, true)) return false;
    if (cfg_.is_glimmer()) {
      if (!load_vec(p + "post_attention_norm.weight", L.attn_post_norm,
                    true))
        return false;
      if (!load_vec(p + "post_ffw_norm.weight", L.ffn_post_norm, true))
        return false;
      L.t_attn_gate = g.find(p + "attn_gate.weight");
      if (!L.t_attn_gate)
        L.t_attn_gate = g.find(p + "attn_output_gate.weight");
      if (!L.t_attn_gate) {
        err = p + "missing attn_gate.weight";
        return false;
      }
    }
    load_vec(p + "attn_q_norm.weight", L.attn_q_norm, false);
    load_vec(p + "attn_k_norm.weight", L.attn_k_norm, false);
    if (native) {
      L.tq = g.find(p + "attn_q.weight");
      L.tk = g.find(p + "attn_k.weight");
      L.tv = g.find(p + "attn_v.weight");
      L.to = g.find(p + "attn_output.weight");
      if (!L.tq || !L.tk || !L.tv || !L.to) {
        err = p + "missing attention tensors";
        return false;
      }
    } else {
      if (!load_mat(p + "attn_q.weight", L.wq)) return false;
      if (!load_mat(p + "attn_k.weight", L.wk)) return false;
      if (!load_mat(p + "attn_v.weight", L.wv)) return false;
      if (!load_mat(p + "attn_output.weight", L.wo)) return false;
    }
    if (g.find(p + "ffn_gate_exps.weight")) {
      L.is_moe = true;
      if (!load_vec(p + "ffn_gate_inp.weight", L.router, true)) return false;
      load_vec(p + "ffn_gate_inp.bias", L.router_bias, false);
      const GgufTensor* ge = g.find(p + "ffn_gate_exps.weight");
      if (ge->dims.size() != 3) { err = ge->name + ": expected 3D"; return false; }
      if (cfg_.expert_ff == 0) cfg_.expert_ff = (int)ge->dims[1];
      if (cfg_.n_expert == 0) cfg_.n_expert = (int)ge->dims[2];
      if ((int)ge->dims[1] != cfg_.expert_ff ||
          (int)ge->dims[2] != cfg_.n_expert) {
        err = ge->name + ": inconsistent expert shape";
        return false;
      }
      L.exp_gate = ge;
      L.exp_up = g.find(p + "ffn_up_exps.weight");
      L.exp_down = g.find(p + "ffn_down_exps.weight");
      if (!L.exp_up || !L.exp_down) {
        err = p + "missing expert tensors";
        return false;
      }
      if (g.find(p + "ffn_gate_shexp.weight")) {
        L.sh_gate_t = g.find(p + "ffn_gate_shexp.weight");
        L.sh_up_t = g.find(p + "ffn_up_shexp.weight");
        L.sh_down_t = g.find(p + "ffn_down_shexp.weight");
        cfg_.shared_ff = (int)L.sh_gate_t->dims[1];
        L.sh_gate.rows = cfg_.shared_ff;  // marker for ffn_moe
        load_vec(p + "ffn_gate_inp_shexp.weight", L.sh_gate_inp, false);
      }
    } else if (native_dense_) {
      L.tgate = g.find(p + "ffn_gate.weight");
      L.tup = g.find(p + "ffn_up.weight");
      L.tdown = g.find(p + "ffn_down.weight");
      if (!L.tgate || !L.tup || !L.tdown) {
        err = p + "missing FFN tensors";
        return false;
      }
    } else {
      if (!load_mat(p + "ffn_gate.weight", L.wgate)) return false;
      if (!load_mat(p + "ffn_up.weight", L.wup)) return false;
      if (!load_mat(p + "ffn_down.weight", L.wdown)) return false;
    }
    load_vec(p + "attn_q.bias", L.bq, false);
    load_vec(p + "attn_k.bias", L.bk, false);
    load_vec(p + "attn_v.bias", L.bv, false);
  }

  if (native_dense_ && opts.repack && cpu_has_fast_kernels()) {
    // Compact-repack every Q4_K/Q6_K projection resident (Glimmer is
    // all Q4_K: ~0.578 B/weight, ~16 GiB for 30B). RAM-gated like the
    // MoE sidecar: above 75% of total RAM the copy would thrash the
    // page cache against the GGUF mmap, so stay on native kernels.
    struct Item { const GgufTensor* t; CompactMatrix* cm; int rows, cols; };
    std::vector<Item> items;
    const int E = cfg_.n_embd, QD = cfg_.n_head * cfg_.head_dim,
              KVD = cfg_.n_head_kv * cfg_.head_dim;
    for (auto& L : layers_) {
      items.push_back({L.tq, &L.cq, QD, E});
      items.push_back({L.tk, &L.ck, KVD, E});
      items.push_back({L.tv, &L.cv, KVD, E});
      items.push_back({L.to, &L.co, E, QD});
      if (L.t_attn_gate)
        items.push_back({L.t_attn_gate, &L.c_attn_gate, QD, E});
      if (L.tgate) {
        items.push_back({L.tgate, &L.cffn_gate, cfg_.n_ff, E});
        items.push_back({L.tup, &L.cffn_up, cfg_.n_ff, E});
        items.push_back({L.tdown, &L.cffn_down, E, cfg_.n_ff});
      }
    }
    items.push_back({t_output_, &output_c_, cfg_.n_vocab, E});
    uint64_t est = 0;
    for (auto& it : items)
      if (it.t && (it.t->type == GgufType::Q4_K ||
                   it.t->type == GgufType::Q6_K) && it.cols % 256 == 0)
        est += CompactView::bytes_for(it.t->type, it.rows, it.cols);
    uint64_t mem_total = 0;
#if defined(__APPLE__)
    {
      size_t len = sizeof(mem_total);
      if (sysctlbyname("hw.memsize", &mem_total, &len, nullptr, 0) != 0)
        mem_total = 0;
    }
#endif
    if (mem_total == 0) {
      if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
          if (std::sscanf(line, "MemTotal: %lu kB", &mem_total) == 1) break;
        std::fclose(f);
        mem_total *= 1024;
      }
    }
    if (est > 0 && (mem_total == 0 || est <= mem_total * 3 / 4)) {
      auto t0 = std::chrono::steady_clock::now();
      for (auto& it : items)
        if (it.t && gguf_repack_compact(it.t->type, g.tensor_data(*it.t),
                                        it.rows, it.cols, *it.cm))
          repack_stats_.resident_bytes += it.cm->bytes();
      repack_stats_.resident_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
      std::fprintf(stderr,
                   "[fluxcore] compact-repacked dense weights: %.2f GiB "
                   "in %.2f s\n",
                   repack_stats_.resident_bytes / 1073741824.0,
                   repack_stats_.resident_s);
    } else if (est > 0) {
      std::fprintf(stderr,
                   "[fluxcore] compact repack skipped: %.2f GiB > 75%% "
                   "of RAM %.2f GiB (native kernels)\n",
                   est / 1073741824.0, mem_total / 1073741824.0);
    }
  }
  if (cfg_.is_moe()) {
    if (cfg_.n_expert_used <= 0) cfg_.n_expert_used = 1;
    const int EFF = cfg_.expert_ff;
    // Zero-copy: experts stay in the GGUF mmap and are computed in
    // place. Slice sizes vary by layer under Q4_K_M (down is Q6_K in
    // some layers); residency tracks the LRU hot set within budget.
    const int n_expert = cfg_.n_expert;
    auto slice_bytes = [n_expert](const GgufTensor* t) -> size_t {
      return (size_t)t->nbytes() / n_expert;
    };
    exp_gate_b_.assign(cfg_.n_layer, 0);
    exp_up_b_.assign(cfg_.n_layer, 0);
    exp_down_b_.assign(cfg_.n_layer, 0);
    size_t blob_max = 0;
    for (int li = 0; li < cfg_.n_layer; ++li) {
      const Layer& L = layers_[li];
      if (!L.is_moe) continue;
      exp_gate_b_[li] = slice_bytes(L.exp_gate);
      exp_up_b_[li] = slice_bytes(L.exp_up);
      exp_down_b_[li] = slice_bytes(L.exp_down);
      blob_max = std::max(blob_max, exp_gate_b_[li] + exp_up_b_[li] +
                                        exp_down_b_[li]);
    }
    expert_blob_bytes_ = blob_max;
    // Persistent repacked-expert store: build once, mmap afterwards.
    // Failure (disk full, read-only dir) falls back to native experts.
    if (opts.repack_store && cpu_has_fast_kernels()) {
      std::vector<RepackStoreInput> inputs;
      inputs.reserve((size_t)cfg_.n_layer * cfg_.n_expert * 3);
      for (int li = 0; li < cfg_.n_layer; ++li) {
        const Layer& L = layers_[li];
        for (int ex = 0; ex < cfg_.n_expert; ++ex) {
          if (!L.is_moe) {
            inputs.push_back({GgufType::Q4_K, nullptr, 0, 0});
            inputs.push_back({GgufType::Q4_K, nullptr, 0, 0});
            inputs.push_back({GgufType::Q4_K, nullptr, 0, 0});
            continue;
          }
          inputs.push_back({L.exp_gate->type,
                            g.tensor_data(*L.exp_gate) +
                                (size_t)ex * exp_gate_b_[li],
                            EFF, cfg_.n_embd});
          inputs.push_back({L.exp_up->type,
                            g.tensor_data(*L.exp_up) +
                                (size_t)ex * exp_up_b_[li],
                            EFF, cfg_.n_embd});
          inputs.push_back({L.exp_down->type,
                            g.tensor_data(*L.exp_down) +
                                (size_t)ex * exp_down_b_[li],
                            cfg_.n_embd, EFF});
        }
      }
      std::string store_err;
      std::string store_path = RepackStore::sidecar_path(path);
      // RAM-fit gate: estimated sidecar size vs total RAM.
      uint64_t est_bytes = 0;
      for (auto& in : inputs) {
        est_bytes += (CompactView::bytes_for(in.type, in.rows, in.cols) +
                      63) &
                     ~uint64_t(63);
      }
      uint64_t mem_total = 0;
#if defined(__APPLE__)
      {
        size_t len = sizeof(mem_total);
        if (sysctlbyname("hw.memsize", &mem_total, &len, nullptr, 0) != 0)
          mem_total = 0;
      }
#endif
      if (mem_total == 0) {
        if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
          if (std::sscanf(line, "MemTotal: %lu kB", &mem_total) == 1) break;
          std::fclose(f);
          mem_total *= 1024;
        }
      }
      bool fits = mem_total == 0 || est_bytes <= mem_total * 3 / 4;
      if (!fits && !opts.repack_store_force) {
        std::fprintf(stderr,
                     "[fluxcore] repack store skipped: sidecar %.2f GiB "
                     "> 75%% of RAM %.2f GiB (would thrash page cache; "
                     "--repack-store-force to override)\n",
                     est_bytes / 1073741824.0, mem_total / 1073741824.0);
      } else if (store_.open_or_build(store_path, path, inputs, store_err)) {
        auto ss = store_.stats();
        size_t blob = 0;
        for (int li = 0; li < cfg_.n_layer; ++li)
          if (layers_[li].is_moe) {
            int base = (li * cfg_.n_expert) * 3;
            blob = std::max(blob, store_.entry_bytes(base) +
                                      store_.entry_bytes(base + 1) +
                                      store_.entry_bytes(base + 2));
          }
        expert_blob_bytes_ = blob;
        std::fprintf(stderr,
                     "[fluxcore] repack store %s: %.2f GiB, %d entries%s\n",
                     store_path.c_str(), ss.file_bytes / 1073741824.0,
                     ss.entries,
                     ss.built ? (" (built in " +
                                 std::to_string(ss.build_s) + " s)")
                                  .c_str()
                              : " (existing, fingerprint ok)");
      } else {
        std::fprintf(stderr,
                     "[fluxcore] repack store unavailable (%s); "
                     "native zero-copy experts\n",
                     store_err.c_str());
      }
    }
    const int total = cfg_.n_layer * cfg_.n_expert;
    const size_t budget = (size_t)opts.expert_cache_mb * 1024 * 1024;
    expert_cache_slots_ =
        blob_max ? (int)std::min<size_t>(budget / blob_max, total) : 0;
    prefetch_k_ = opts.prefetch_k;
    residency_ =
        std::make_unique<ExpertResidency>(budget, opts.expert_strict);
    std::fprintf(stderr,
                 "[fluxcore] MoE: %d experts/layer top-%d, expert_ff %d, "
                 "expert %.2f MiB, zero-copy residency budget %d MiB "
                 "(~%d hot, %s), prefetch_k %d\n",
                 cfg_.n_expert, cfg_.n_expert_used, EFF,
                 expert_blob_bytes_ / 1048576.0, opts.expert_cache_mb,
                 expert_cache_slots_,
                 opts.expert_strict ? "strict" : "soft", prefetch_k_);
    repack_cache_budget_ = (size_t)opts.repack_experts_mb * 1024 * 1024;
    fused_ = opts.fused;
    grouped_gemm_ = opts.grouped_gemm;
    if (opts.repack && cpu_has_fast_kernels()) {
      auto t_rp = std::chrono::steady_clock::now();
      auto try_repack = [&](const GgufTensor* t, RepackedMatrix& r,
                            int rows, int cols) {
        if (t && gguf_repack(t->type, g.tensor_data(*t), rows, cols, r))
          repack_stats_.resident_bytes += r.bytes();
      };
      const int E = cfg_.n_embd, QD = cfg_.n_head * cfg_.head_dim,
                KVD = cfg_.n_head_kv * cfg_.head_dim;
      for (auto& L : layers_) {
        try_repack(L.tq, L.rq, QD, E);
        try_repack(L.tk, L.rk, KVD, E);
        try_repack(L.tv, L.rv, KVD, E);
        try_repack(L.to, L.ro, E, QD);
        if (L.sh_gate_t) {
          try_repack(L.sh_gate_t, L.rsh_gate, cfg_.shared_ff, E);
          try_repack(L.sh_up_t, L.rsh_up, cfg_.shared_ff, E);
          try_repack(L.sh_down_t, L.rsh_down, E, cfg_.shared_ff);
        }
      }
      try_repack(t_output_, output_r_, cfg_.n_vocab, E);
      repack_stats_.resident_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        t_rp)
              .count();
      std::fprintf(stderr,
                   "[fluxcore] repacked resident weights: %.1f MiB in "
                   "%.2f s (expert repack cache %d MiB)\n",
                   repack_stats_.resident_bytes / 1048576.0,
                   repack_stats_.resident_s, opts.repack_experts_mb);
    }
    predictor_ = std::make_unique<MarkovPredictor>(cfg_.n_layer, cfg_.n_expert);
    prev_experts_.assign(cfg_.n_layer, {});
  }
  return true;
}

CacheStats Model::expert_stats() const {
  return residency_ ? residency_->stats() : CacheStats{};
}

ExpertSlices Model::expert_slices(int li, int ex) const {
  if (store_.active()) {
    int base = (li * cfg_.n_expert + ex) * 3;
    ExpertSlices sl;
    for (int p = 0; p < 3; ++p) {
      sl.ptr[p] = store_.entry_ptr(base + p);
      sl.bytes[p] = store_.entry_bytes(base + p);
    }
    return sl;
  }
  const Layer& L = layers_[li];
  ExpertSlices sl;
  sl.ptr[0] = gguf_.tensor_data(*L.exp_gate) + (size_t)ex * exp_gate_b_[li];
  sl.ptr[1] = gguf_.tensor_data(*L.exp_up) + (size_t)ex * exp_up_b_[li];
  sl.ptr[2] = gguf_.tensor_data(*L.exp_down) + (size_t)ex * exp_down_b_[li];
  sl.bytes[0] = exp_gate_b_[li];
  sl.bytes[1] = exp_up_b_[li];
  sl.bytes[2] = exp_down_b_[li];
  return sl;
}

const Model::RepackedExpert* Model::expert_repacked(
    int li, int ex, const ExpertSlices& slices) {
  if (store_.active() || repack_cache_budget_ == 0 || !cpu_has_fast_kernels())
    return nullptr;
  int key = li * cfg_.n_expert + ex;
  auto it = repack_cache_.find(key);
  if (it != repack_cache_.end()) {
    it->second.last_use = ++repack_clock_;
    ++repack_stats_.expert_hits;
    return &it->second;
  }
  ++repack_stats_.expert_misses;
  // Admission policy: repacking costs ~6 ms and saves ~0.25 ms/use,
  // and the per-token working set (layers x top-k) exceeds any
  // reasonable cache, so only experts seen repeatedly earn a slot.
  if (++repack_seen_[key] < 3) return nullptr;
  const Layer& L = layers_[li];
  RepackedExpert e;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = gguf_repack(L.exp_gate->type, slices.ptr[0], cfg_.expert_ff,
                        cfg_.n_embd, e.gate) &&
            gguf_repack(L.exp_up->type, slices.ptr[1], cfg_.expert_ff,
                        cfg_.n_embd, e.up) &&
            gguf_repack(L.exp_down->type, slices.ptr[2], cfg_.n_embd,
                        cfg_.expert_ff, e.down);
  repack_stats_.expert_repack_s +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  if (!ok) return nullptr;
  e.bytes = e.gate.bytes() + e.up.bytes() + e.down.bytes();
  e.last_use = ++repack_clock_;
  if (e.bytes > repack_cache_budget_) return nullptr;
  while (repack_cache_bytes_ + e.bytes > repack_cache_budget_ &&
         !repack_cache_.empty()) {
    auto lru = std::min_element(
        repack_cache_.begin(), repack_cache_.end(),
        [](const auto& a, const auto& b) {
          return a.second.last_use < b.second.last_use;
        });
    repack_cache_bytes_ -= lru->second.bytes;
    repack_cache_.erase(lru);
  }
  repack_cache_bytes_ += e.bytes;
  repack_stats_.expert_bytes = repack_cache_bytes_;
  auto res = repack_cache_.emplace(key, std::move(e));
  return &res.first->second;
}

void Model::ffn_moe(int li, Layer& L) {
  const auto& c = cfg_;
  const int E = c.n_embd, EFF = c.expert_ff;
  // Router logits (fp32; router matrix is small and resident).
  for (int ex = 0; ex < c.n_expert; ++ex) {
    const float* w = L.router.data() + (size_t)ex * E;
    double dot = 0;
    for (int i = 0; i < E; ++i) dot += (double)w[i] * xb_[i];
    router_logits_[ex] = (float)dot +
                         (L.router_bias.empty() ? 0.f : L.router_bias[ex]);
  }
  std::vector<int> ids;
  std::vector<float> weights;
  moe_topk(router_logits_.data(), c.n_expert, c.n_expert_used,
           c.moe_renorm_topk, ids, weights);

  if (prefetch_k_ > 0 && predictor_) {
    if (li > 0 && !prev_experts_[li - 1].empty())
      predictor_->observe_layer_transition(li - 1, prev_experts_[li - 1], ids);
    if (!prev_experts_[li].empty())
      predictor_->observe_token_transition(li, prev_experts_[li], ids);
    if (li + 1 < c.n_layer) {
      for (int ex : predictor_->predict_next_layer(li, ids, prefetch_k_))
        residency_->prefetch((li + 1) * c.n_expert + ex,
                             expert_slices(li + 1, ex));
    } else {
      for (int ex : predictor_->predict_next_token(0, ids, prefetch_k_))
        residency_->prefetch(ex, expert_slices(0, ex));
    }
  }
  prev_experts_[li] = ids;

  std::vector<int> global_ids;
  std::vector<ExpertSlices> slices;
  for (int ex : ids) {
    global_ids.push_back(li * c.n_expert + ex);
    slices.push_back(expert_slices(li, ex));
  }
  // Readahead for all top-k misses up front; compute in place (zero
  // copy) on the mmap slices. gguf_gemv parallelizes over rows.
  residency_->access_many(global_ids, slices);

  std::fill(moe_acc_.begin(), moe_acc_.end(), 0.f);
  const int K = (int)ids.size();
  if ((int)moe_gate_.size() < K * EFF) {
    moe_gate_.assign((size_t)K * EFF, 0);
    moe_up_.assign((size_t)K * EFF, 0);
    moe_down_.assign((size_t)K * E, 0);
  }
  // Fused gate+up for all top-k experts in one parallel region
  // (shared activation quantization), then SwiGLU, then fused down.
  std::vector<const RepackedExpert*> rex(K, nullptr);
  for (int j = 0; j < K; ++j)
    rex[j] = expert_repacked(li, ids[j], slices[j]);
  {
    std::vector<GemvJob> jobs;
    jobs.reserve(2 * K);
    for (int j = 0; j < K; ++j) {
      int base = (li * c.n_expert + ids[j]) * 3;
      GemvJob gj;
      gj.type = L.exp_gate->type; gj.data = slices[j].ptr[0];
      gj.repacked = rex[j] ? &rex[j]->gate : nullptr;
      if (store_.active()) gj.compact_view = store_.view(base);
      gj.rows = EFF; gj.cols = E; gj.x = xb_.data();
      gj.y = moe_gate_.data() + (size_t)j * EFF;
      GemvJob uj;
      uj.type = L.exp_up->type; uj.data = slices[j].ptr[1];
      uj.repacked = rex[j] ? &rex[j]->up : nullptr;
      if (store_.active()) uj.compact_view = store_.view(base + 1);
      uj.rows = EFF; uj.cols = E; uj.x = xb_.data();
      uj.y = moe_up_.data() + (size_t)j * EFF;
      jobs.push_back(gj);
      jobs.push_back(uj);
    }
    if (cpu_has_fast_kernels() && fused_) gguf_gemv_fused(jobs);
    else
      for (auto& j : jobs) {
        if (j.repacked) gguf_gemv_repacked(*j.repacked, j.x, j.y);
        else if (!j.compact_view.empty())
          gguf_gemv_compact_view(j.compact_view, j.x, j.y);
        else if (!j.repacked_view.empty())
          gguf_gemv_repacked_view(j.repacked_view, j.x, j.y);
        else gguf_gemv(j.type, j.data, j.rows, j.cols, j.x, j.y);
      }
  }
  for (int j = 0; j < K; ++j) {
    float* gate = moe_gate_.data() + (size_t)j * EFF;
    const float* up = moe_up_.data() + (size_t)j * EFF;
    for (int i = 0; i < EFF; ++i) {
      float gv = gate[i];
      gate[i] = gv / (1.f + std::exp(-gv)) * up[i];  // SwiGLU
    }
  }
  {
    std::vector<GemvJob> jobs;
    jobs.reserve(K);
    for (int j = 0; j < K; ++j) {
      GemvJob dj;
      dj.type = L.exp_down->type; dj.data = slices[j].ptr[2];
      dj.repacked = rex[j] ? &rex[j]->down : nullptr;
      if (store_.active())
        dj.compact_view = store_.view((li * c.n_expert + ids[j]) * 3 + 2);
      dj.rows = E; dj.cols = EFF;
      dj.x = moe_gate_.data() + (size_t)j * EFF;
      dj.y = moe_down_.data() + (size_t)j * E;
      jobs.push_back(dj);
    }
    if (cpu_has_fast_kernels() && fused_) gguf_gemv_fused(jobs);
    else
      for (auto& j : jobs) {
        if (j.repacked) gguf_gemv_repacked(*j.repacked, j.x, j.y);
        else if (!j.compact_view.empty())
          gguf_gemv_compact_view(j.compact_view, j.x, j.y);
        else if (!j.repacked_view.empty())
          gguf_gemv_repacked_view(j.repacked_view, j.x, j.y);
        else gguf_gemv(j.type, j.data, j.rows, j.cols, j.x, j.y);
      }
  }
  for (int j = 0; j < K; ++j) {
    float w = weights[j];
    const float* down = moe_down_.data() + (size_t)j * E;
    for (int i = 0; i < E; ++i) moe_acc_[i] += w * down[i];
  }

  // Shared expert (Qwen2-MoE): always-on FFN scaled by sigmoid gate.
  if (L.sh_gate.rows > 0) {
    float scale = 1.f;
    if (!L.sh_gate_inp.empty()) {
      double dot = 0;
      for (int i = 0; i < E; ++i) dot += (double)L.sh_gate_inp[i] * xb_[i];
      scale = 1.f / (1.f + std::exp(-(float)dot));
    }
    proj(gguf_, L.sh_gate_t, L.rsh_gate, L.sh_gate.rows, E, xb_.data(),
         gate_.data());
    proj(gguf_, L.sh_up_t, L.rsh_up, L.sh_gate.rows, E, xb_.data(),
         up_.data());
    for (int i = 0; i < L.sh_gate.rows; ++i) {
      float gv = gate_[i];
      gate_[i] = gv / (1.f + std::exp(-gv)) * up_[i];
    }
    proj(gguf_, L.sh_down_t, L.rsh_down, E, L.sh_gate.rows, gate_.data(),
         ffn_tmp_.data());
    for (int i = 0; i < E; ++i) moe_acc_[i] += scale * ffn_tmp_[i];
  }
}

void Model::forward(int token, int pos, float* logits) {
  const auto& c = cfg_;
  int E = c.n_embd, H = c.n_head, KV = c.n_head_kv, D = c.head_dim;
  if (t_embd_) {
    gguf_dequant_row(t_embd_->type, gguf_.tensor_data(*t_embd_), token, E,
                     x_.data());
  } else {
    // embedding row dequantized from int8 blocks
    const int nb = E / kBlock;
    const int8_t* w = tok_embd_.w.data() + (size_t)token * E;
    for (int b = 0; b < nb; ++b) {
      float s = tok_embd_.scales[(size_t)token * nb + b];
      for (int i = 0; i < kBlock; ++i) x_[b * kBlock + i] = s * w[b * kBlock + i];
    }
  }
  if (c.is_glimmer())  // weightless embedding RMSNorm
    rms_norm_noweight(x_.data(), x_.data(), E, c.rms_eps);
  int group = H / KV;
  for (int li = 0; li < c.n_layer; ++li) {
    Layer& L = layers_[li];
    rms_norm(x_.data(), L.attn_norm.data(), xb_.data(), E, c.rms_eps);
    if (L.tq) {
      if (cpu_has_fast_kernels() && fused_) {
        std::vector<GemvJob> jobs = {
            proj_job(gguf_, L.tq, L.rq, H * D, E, xb_.data(), q_.data(), L.cq),
            proj_job(gguf_, L.tk, L.rk, KV * D, E, xb_.data(), k_.data(), L.ck),
            proj_job(gguf_, L.tv, L.rv, KV * D, E, xb_.data(), v_.data(), L.cv)};
        if (L.t_attn_gate)
          jobs.push_back(proj_job(gguf_, L.t_attn_gate, L.r_attn_gate,
                                  H * D, E, xb_.data(), attn_gate_.data(),
                                  L.c_attn_gate));
        gguf_gemv_fused(jobs);
      } else {
        proj(gguf_, L.tq, L.rq, H * D, E, xb_.data(), q_.data(), L.cq);
        proj(gguf_, L.tk, L.rk, KV * D, E, xb_.data(), k_.data(), L.ck);
        proj(gguf_, L.tv, L.rv, KV * D, E, xb_.data(), v_.data(), L.cv);
        if (L.t_attn_gate)
          proj(gguf_, L.t_attn_gate, L.r_attn_gate, H * D, E, xb_.data(),
               attn_gate_.data(), L.c_attn_gate);
      }
    } else {
      quantize_activation(xb_.data(), E, qa_);
      gemv(L.wq.view(), qa_, q_.data());
      gemv(L.wk.view(), qa_, k_.data());
      gemv(L.wv.view(), qa_, v_.data());
    }
    if (!L.bq.empty()) for (int i = 0; i < H * D; ++i) q_[i] += L.bq[i];
    if (!L.bk.empty()) for (int i = 0; i < KV * D; ++i) k_[i] += L.bk[i];
    if (!L.bv.empty()) for (int i = 0; i < KV * D; ++i) v_[i] += L.bv[i];
    // Qwen3: per-head QK norm (weight size = head_dim).
    // OLMoE: norm over the full Q/K vector (weight size = H*D / KV*D).
    if ((int)L.attn_q_norm.size() == H * D)
      rms_norm(q_.data(), L.attn_q_norm.data(), q_.data(), H * D, c.rms_eps);
    else if (!L.attn_q_norm.empty())
      for (int h = 0; h < H; ++h)
        rms_norm(q_.data() + h * D, L.attn_q_norm.data(), q_.data() + h * D, D, c.rms_eps);
    if ((int)L.attn_k_norm.size() == KV * D)
      rms_norm(k_.data(), L.attn_k_norm.data(), k_.data(), KV * D, c.rms_eps);
    else if (!L.attn_k_norm.empty())
      for (int h = 0; h < KV; ++h)
        rms_norm(k_.data() + h * D, L.attn_k_norm.data(), k_.data() + h * D, D, c.rms_eps);
    if (!c.is_glimmer() || c.layer_is_swa(li)) {  // global layers: NoPE
      rope(q_.data(), H, D, pos, c.rope_theta,
           rope_freqs_.empty() ? nullptr : rope_freqs_.data(),
           c.rope_interleaved);
      rope(k_.data(), KV, D, pos, c.rope_theta,
           rope_freqs_.empty() ? nullptr : rope_freqs_.data(),
           c.rope_interleaved);
    }

    size_t layer_off = (size_t)li * KV * max_ctx_ * D;
    for (int h = 0; h < KV; ++h) {
      std::memcpy(&k_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                  k_.data() + h * D, D * 4);
      std::memcpy(&v_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                  v_.data() + h * D, D * 4);
    }
    float scale = 1.f / std::sqrt((float)D);
    std::vector<float> scores(pos + 1);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < H; ++h) {
      int kvh = h / group;
      const float* qh = q_.data() + h * D;
      const float* kc = &k_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      const float* vc = &v_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      const int t0 = c.layer_is_swa(li)
                         ? std::max(0, pos - c.sliding_window + 1)
                         : 0;
      std::vector<float> sc(pos + 1);
      float mx = -1e30f;
      for (int t = t0; t <= pos; ++t) {
        double dot = 0;
        const float* kt = kc + (size_t)t * D;
        for (int i = 0; i < D; ++i) dot += (double)qh[i] * kt[i];
        sc[t] = (float)dot * scale;
        mx = std::max(mx, sc[t]);
      }
      double sum = 0;
      for (int t = t0; t <= pos; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
      float* out = attn_out_.data() + h * D;
      std::memset(out, 0, D * 4);
      for (int t = t0; t <= pos; ++t) {
        float w = (float)(sc[t] / sum);
        const float* vt = vc + (size_t)t * D;
        for (int i = 0; i < D; ++i) out[i] += w * vt[i];
      }
    }
    (void)scores;
    if (L.t_attn_gate)
      for (int i = 0; i < H * D; ++i)
        attn_out_[i] *= 1.f / (1.f + std::exp(-attn_gate_[i]));
    if (L.to) {
      proj(gguf_, L.to, L.ro, E, H * D, attn_out_.data(), xb_.data(), L.co);
    } else {
      quantize_activation(attn_out_.data(), H * D, qa_);
      gemv(L.wo.view(), qa_, xb_.data());
    }
    if (!L.attn_post_norm.empty())
      rms_norm(xb_.data(), L.attn_post_norm.data(), xb_.data(), E, 1e-8f);
    for (int i = 0; i < E; ++i) x_[i] += xb_[i];

    rms_norm(x_.data(), L.ffn_norm.data(), xb_.data(), E, c.rms_eps);
    if (L.is_moe) {
      ffn_moe(li, L);
      for (int i = 0; i < E; ++i) x_[i] += moe_acc_[i];
    } else if (L.tgate) {
      proj(gguf_, L.tgate, L.rsh_gate, c.n_ff, E, xb_.data(), gate_.data(), L.cffn_gate);
      proj(gguf_, L.tup, L.rsh_up, c.n_ff, E, xb_.data(), up_.data(), L.cffn_up);
      for (int i = 0; i < c.n_ff; ++i) {
        float gv = gate_[i];
        gate_[i] = gv / (1.f + std::exp(-gv)) * up_[i];
      }
      proj(gguf_, L.tdown, L.rsh_down, E, c.n_ff, gate_.data(), xb_.data(), L.cffn_down);
      if (!L.ffn_post_norm.empty())
        rms_norm(xb_.data(), L.ffn_post_norm.data(), xb_.data(), E, 1e-8f);
      for (int i = 0; i < E; ++i) x_[i] += xb_[i];
    } else {
      quantize_activation(xb_.data(), E, qa_);
      gemv(L.wgate.view(), qa_, gate_.data());
      gemv(L.wup.view(), qa_, up_.data());
      for (int i = 0; i < c.n_ff; ++i) {
        float gv = gate_[i];
        gate_[i] = gv / (1.f + std::exp(-gv)) * up_[i];  // SwiGLU
      }
      quantize_activation(gate_.data(), c.n_ff, qa_);
      gemv(L.wdown.view(), qa_, xb_.data());
      for (int i = 0; i < E; ++i) x_[i] += xb_[i];
    }
  }
  rms_norm(x_.data(), output_norm_.data(), xb_.data(), E, c.rms_eps);
  if (t_output_) {
    proj(gguf_, t_output_, output_r_, c.n_vocab, E, xb_.data(), logits, output_c_);
  } else {
    quantize_activation(xb_.data(), E, qa_);
    gemv(tied_ ? tok_embd_.view() : output_.view(), qa_, logits);
  }
  if (c.is_glimmer())
    apply_logit_scale_softcap(logits, c.n_vocab, c.logit_scale,
                              c.logit_softcap);
}

void Model::forward_batch_moe(const int* ids, int T, int pos0, float* logits,
                              float* logits_all) {
  // Layer-by-layer prefill for MoE: attention per token (native GGUF
  // weights), FFN grouped by expert so each selected expert is loaded
  // into the cache once per layer for the whole chunk instead of once
  // per token. Router choices per token are identical to forward().
  const auto& c = cfg_;
  const int E = c.n_embd, H = c.n_head, KV = c.n_head_kv, D = c.head_dim;
  const int QD = H * D, KVD = KV * D, EFF = c.expert_ff;
  const int group = H / KV;
  if (T > batch_cap_) {
    batch_cap_ = T;
    bx_.assign((size_t)T * E, 0); bxb_.assign((size_t)T * E, 0);
    bq_.assign((size_t)T * QD, 0); battn_.assign((size_t)T * QD, 0);
    bk_.assign((size_t)T * KVD, 0); bv_.assign((size_t)T * KVD, 0);
    rope_cos_.assign((size_t)T * (D / 2), 0);
    rope_sin_.assign((size_t)T * (D / 2), 0);
  }
  if ((int)bgate_.size() < T * c.n_ff) {
    bgate_.assign((size_t)T * c.n_ff, 0);
    bup_.assign((size_t)T * c.n_ff, 0);
  }
  if ((int)battn_gate_.size() < T * QD)
    battn_gate_.assign((size_t)T * QD, 0);
  for (int t = 0; t < T; ++t) {
    int pos = pos0 + t;
    for (int i = 0; i < D / 2; ++i) {
      float freq = std::pow(c.rope_theta, -2.f * i / D);
      if (!rope_freqs_.empty()) freq /= rope_freqs_[i];
      float ang = pos * freq;
      rope_cos_[(size_t)t * (D / 2) + i] = std::cos(ang);
      rope_sin_[(size_t)t * (D / 2) + i] = std::sin(ang);
    }
    gguf_dequant_row(t_embd_->type, gguf_.tensor_data(*t_embd_), ids[t], E,
                     bx_.data() + (size_t)t * E);
    if (c.is_glimmer())
      rms_norm_noweight(bx_.data() + (size_t)t * E,
                        bx_.data() + (size_t)t * E, E, c.rms_eps);
  }
  const float attn_scale = 1.f / std::sqrt((float)D);
  std::vector<float> moe_out((size_t)T * E);
  for (int li = 0; li < c.n_layer; ++li) {
    Layer& L = layers_[li];
    rms_norm_batch(bx_.data(), L.attn_norm.data(), bxb_.data(), T, E,
                   c.rms_eps);
    const size_t layer_off = (size_t)li * KV * max_ctx_ * D;
    const bool grouped = grouped_gemm_ && cpu_has_fast_kernels();
    bool qkv_done = false;
    if (grouped && T > 1) {
      std::vector<GemmJob> jobs = {
          proj_gemm_job(gguf_, L.tq, L.rq, QD, E, bxb_.data(), T,
                        bq_.data(), L.cq),
          proj_gemm_job(gguf_, L.tk, L.rk, KVD, E, bxb_.data(), T,
                        bk_.data(), L.ck),
          proj_gemm_job(gguf_, L.tv, L.rv, KVD, E, bxb_.data(), T,
                        bv_.data(), L.cv)};
      if (L.t_attn_gate)
        jobs.push_back(proj_gemm_job(gguf_, L.t_attn_gate, L.r_attn_gate,
                                     QD, E, bxb_.data(), T,
                                     battn_gate_.data(), L.c_attn_gate));
      qkv_done = gguf_gemm_fused(jobs);
    }
    for (int t = 0; t < T; ++t) {
      float* xb = bxb_.data() + (size_t)t * E;
      float* q = bq_.data() + (size_t)t * QD;
      float* k = bk_.data() + (size_t)t * KVD;
      float* v = bv_.data() + (size_t)t * KVD;
      if (qkv_done) {
      } else if (cpu_has_fast_kernels() && fused_) {
        std::vector<GemvJob> jobs = {
            proj_job(gguf_, L.tq, L.rq, QD, E, xb, q, L.cq),
            proj_job(gguf_, L.tk, L.rk, KVD, E, xb, k, L.ck),
            proj_job(gguf_, L.tv, L.rv, KVD, E, xb, v, L.cv)};
        if (L.t_attn_gate)
          jobs.push_back(proj_job(gguf_, L.t_attn_gate, L.r_attn_gate, QD,
                                  E, xb,
                                  battn_gate_.data() + (size_t)t * QD,
                                  L.c_attn_gate));
        gguf_gemv_fused(jobs);
      } else {
        proj(gguf_, L.tq, L.rq, QD, E, xb, q, L.cq);
        proj(gguf_, L.tk, L.rk, KVD, E, xb, k, L.ck);
        proj(gguf_, L.tv, L.rv, KVD, E, xb, v, L.cv);
        if (L.t_attn_gate)
          proj(gguf_, L.t_attn_gate, L.r_attn_gate, QD, E, xb,
               battn_gate_.data() + (size_t)t * QD, L.c_attn_gate);
      }
      if (!L.bq.empty()) for (int i = 0; i < QD; ++i) q[i] += L.bq[i];
      if (!L.bk.empty()) for (int i = 0; i < KVD; ++i) k[i] += L.bk[i];
      if (!L.bv.empty()) for (int i = 0; i < KVD; ++i) v[i] += L.bv[i];
      if ((int)L.attn_q_norm.size() == QD)
        rms_norm(q, L.attn_q_norm.data(), q, QD, c.rms_eps);
      else if (!L.attn_q_norm.empty())
        for (int h = 0; h < H; ++h)
          rms_norm(q + h * D, L.attn_q_norm.data(), q + h * D, D, c.rms_eps);
      if ((int)L.attn_k_norm.size() == KVD)
        rms_norm(k, L.attn_k_norm.data(), k, KVD, c.rms_eps);
      else if (!L.attn_k_norm.empty())
        for (int h = 0; h < KV; ++h)
          rms_norm(k + h * D, L.attn_k_norm.data(), k + h * D, D, c.rms_eps);
      if (!c.is_glimmer() || c.layer_is_swa(li)) {
        const float* cr = rope_cos_.data() + (size_t)t * (D / 2);
        const float* sr = rope_sin_.data() + (size_t)t * (D / 2);
        rope_apply(q, H, D, cr, sr, c.rope_interleaved);
        rope_apply(k, KV, D, cr, sr, c.rope_interleaved);
      }
      const int pos = pos0 + t;
      for (int h = 0; h < KV; ++h) {
        std::memcpy(&k_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                    k + h * D, D * 4);
        std::memcpy(&v_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                    v + h * D, D * 4);
      }
    }
#pragma omp parallel for schedule(static) if (H * T >= 16)
    for (int ht = 0; ht < H * T; ++ht) {
      const int h = ht / T, t = ht % T;
      const int pos = pos0 + t;
      const int kvh = h / group;
      const float* qh = bq_.data() + (size_t)t * QD + h * D;
      const float* kc = &k_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      const float* vc = &v_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      float* out = battn_.data() + (size_t)t * QD + h * D;
      const int s0 = c.layer_is_swa(li)
                         ? std::max(0, pos - c.sliding_window + 1)
                         : 0;
      std::vector<float> sc(pos + 1);
      float mx = -1e30f;
      for (int s = s0; s <= pos; ++s) {
        const float* kt = kc + (size_t)s * D;
        double dot = 0;
        for (int i = 0; i < D; ++i) dot += (double)qh[i] * kt[i];
        sc[s] = (float)dot * attn_scale;
        mx = std::max(mx, sc[s]);
      }
      double sum = 0;
      for (int s = s0; s <= pos; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
      std::memset(out, 0, D * 4);
      for (int s = s0; s <= pos; ++s) {
        float w = (float)(sc[s] / sum);
        const float* vt = vc + (size_t)s * D;
        for (int i = 0; i < D; ++i) out[i] += w * vt[i];
      }
    }
    if (L.t_attn_gate)
#pragma omp parallel for schedule(static) if ((size_t)T * QD >= 16384)
      for (size_t i = 0; i < (size_t)T * QD; ++i)
        battn_[i] *= 1.f / (1.f + std::exp(-battn_gate_[i]));
    bool o_done = false;
    if (grouped && T > 1) {
      std::vector<GemmJob> jobs = {proj_gemm_job(
          gguf_, L.to, L.ro, E, QD, battn_.data(), T, bxb_.data(), L.co)};
      o_done = gguf_gemm_fused(jobs);
    }
    if (o_done && !L.attn_post_norm.empty())
      rms_norm_batch(bxb_.data(), L.attn_post_norm.data(), bxb_.data(), T,
                     E, 1e-8f);
    for (int t = 0; t < T; ++t) {
      if (!o_done) {
        proj(gguf_, L.to, L.ro, E, QD, battn_.data() + (size_t)t * QD,
             bxb_.data() + (size_t)t * E, L.co);
        if (!L.attn_post_norm.empty())
          rms_norm(bxb_.data() + (size_t)t * E, L.attn_post_norm.data(),
                   bxb_.data() + (size_t)t * E, E, 1e-8f);
      }
      float* x = bx_.data() + (size_t)t * E;
      const float* xb = bxb_.data() + (size_t)t * E;
      for (int i = 0; i < E; ++i) x[i] += xb[i];
    }
    // FFN: route all tokens, group by expert.
    rms_norm_batch(bx_.data(), L.ffn_norm.data(), bxb_.data(), T, E,
                   c.rms_eps);
    std::fill(moe_out.begin(), moe_out.end(), 0.f);
    if (L.is_moe) {
      std::vector<std::vector<int>> tok_ids(T);
      std::vector<std::vector<float>> tok_w(T);
      std::vector<int> union_ids;
      std::vector<char> seen(c.n_expert, 0);
      for (int t = 0; t < T; ++t) {
        const float* xb = bxb_.data() + (size_t)t * E;
        for (int ex = 0; ex < c.n_expert; ++ex) {
          const float* w = L.router.data() + (size_t)ex * E;
          double dot = 0;
          for (int i = 0; i < E; ++i) dot += (double)w[i] * xb[i];
          router_logits_[ex] =
              (float)dot + (L.router_bias.empty() ? 0.f : L.router_bias[ex]);
        }
        moe_topk(router_logits_.data(), c.n_expert, c.n_expert_used,
                 c.moe_renorm_topk, tok_ids[t], tok_w[t]);
        for (int ex : tok_ids[t])
          if (!seen[ex]) { seen[ex] = 1; union_ids.push_back(ex); }
      }
      prev_experts_[li] = tok_ids[T - 1];
      std::vector<int> global_ids;
      std::vector<ExpertSlices> slices;
      for (int ex : union_ids) {
        global_ids.push_back(li * c.n_expert + ex);
        slices.push_back(expert_slices(li, ex));
      }
      residency_->access_many(global_ids, slices);
      // Group assignments by expert: expert j owns a contiguous run
      // of (token, router weight) pairs in grp_tok/grp_w.
      std::vector<std::vector<int>> grp_tok(union_ids.size());
      std::vector<std::vector<float>> grp_w(union_ids.size());
      {
        std::vector<int> pos_of(c.n_expert, -1);
        for (size_t j = 0; j < union_ids.size(); ++j)
          pos_of[union_ids[j]] = (int)j;
        for (int t = 0; t < T; ++t)
          for (size_t s = 0; s < tok_ids[t].size(); ++s) {
            int j = pos_of[tok_ids[t][s]];
            grp_tok[j].push_back(t);
            grp_w[j].push_back(tok_w[t][s]);
          }
      }
      bool grouped_done = false;
      if (grouped && T > 1) {
        // One fused grouped GEMM for every expert's gate+up, SwiGLU,
        // one for every down. Assignment-major buffers: expert j's
        // group occupies rows [off_j, off_j + grp_tok[j].size()).
        std::vector<int> off(union_ids.size() + 1, 0);
        for (size_t j = 0; j < union_ids.size(); ++j)
          off[j + 1] = off[j] + (int)grp_tok[j].size();
        const int A = off.back();
        std::vector<float> gate_buf((size_t)A * EFF), up_buf((size_t)A * EFF),
            down_buf((size_t)A * E);
        auto expert_job = [&](size_t j, int which, int rows, int cols,
                              const float* X, const int* tok_idx,
                              int x_stride, float* Y, int y_stride) {
          GemmJob job;
          int ex = union_ids[j];
          if (store_.active()) {
            job.compact_view = store_.view((li * c.n_expert + ex) * 3 + which);
          } else {
            job.type = which == 0 ? L.exp_gate->type
                       : which == 1 ? L.exp_up->type
                                    : L.exp_down->type;
            job.data = slices[j].ptr[which];
          }
          job.rows = rows; job.cols = cols;
          job.X = X; job.tok_idx = tok_idx; job.T = (int)grp_tok[j].size();
          job.x_stride = x_stride;
          job.Y = Y; job.y_stride = y_stride;
          return job;
        };
        std::vector<GemmJob> jobs;
        jobs.reserve(2 * union_ids.size());
        for (size_t j = 0; j < union_ids.size(); ++j) {
          jobs.push_back(expert_job(j, 0, EFF, E, bxb_.data(),
                                    grp_tok[j].data(), E,
                                    gate_buf.data() + (size_t)off[j] * EFF,
                                    EFF));
          jobs.push_back(expert_job(j, 1, EFF, E, bxb_.data(),
                                    grp_tok[j].data(), E,
                                    up_buf.data() + (size_t)off[j] * EFF,
                                    EFF));
        }
        if (gguf_gemm_fused(jobs)) {
#pragma omp parallel for schedule(static) if ((size_t)A * EFF >= 16384)
          for (size_t i = 0; i < (size_t)A * EFF; ++i) {
            float gv = gate_buf[i];
            gate_buf[i] = gv / (1.f + std::exp(-gv)) * up_buf[i];
          }
          jobs.clear();
          for (size_t j = 0; j < union_ids.size(); ++j)
            jobs.push_back(expert_job(j, 2, E, EFF,
                                      gate_buf.data() + (size_t)off[j] * EFF,
                                      nullptr, EFF,
                                      down_buf.data() + (size_t)off[j] * E,
                                      E));
          if (gguf_gemm_fused(jobs)) {
            // Scatter-add with router weights. Accumulation order per
            // token differs from the per-token path (expert-major vs
            // top-k order) — float addition only; greedy output is
            // verified token-identical in tests/benchmarks.
            for (size_t j = 0; j < union_ids.size(); ++j)
              for (size_t s = 0; s < grp_tok[j].size(); ++s) {
                float wgt = grp_w[j][s];
                const float* tmp =
                    down_buf.data() + (size_t)(off[j] + (int)s) * E;
                float* out = moe_out.data() + (size_t)grp_tok[j][s] * E;
                for (int i = 0; i < E; ++i) out[i] += wgt * tmp[i];
              }
            grouped_done = true;
          }
        }
      }
      if (!grouped_done) {
        std::vector<float> gate(EFF), up(EFF), tmp(E);
        for (size_t j = 0; j < union_ids.size(); ++j) {
          int ex = union_ids[j];
          for (size_t s = 0; s < grp_tok[j].size(); ++s) {
            int t = grp_tok[j][s];
            float wgt = grp_w[j][s];
            const float* xb = bxb_.data() + (size_t)t * E;
            if (store_.active()) {
              int base = (li * c.n_expert + ex) * 3;
              gguf_gemv_compact_view(store_.view(base), xb, gate.data());
              gguf_gemv_compact_view(store_.view(base + 1), xb, up.data());
            } else {
              gguf_gemv(L.exp_gate->type, slices[j].ptr[0], EFF, E, xb,
                        gate.data());
              gguf_gemv(L.exp_up->type, slices[j].ptr[1], EFF, E, xb,
                        up.data());
            }
            for (int i = 0; i < EFF; ++i) {
              float gv = gate[i];
              gate[i] = gv / (1.f + std::exp(-gv)) * up[i];
            }
            if (store_.active())
              gguf_gemv_compact_view(
                  store_.view((li * c.n_expert + ex) * 3 + 2), gate.data(),
                  tmp.data());
            else
              gguf_gemv(L.exp_down->type, slices[j].ptr[2], E, EFF,
                        gate.data(), tmp.data());
            float* out = moe_out.data() + (size_t)t * E;
            for (int i = 0; i < E; ++i) out[i] += wgt * tmp[i];
          }
        }
      }
      if (L.sh_gate.rows > 0) {
        // Shared expert: every token, one batched GEMM per projection.
        std::vector<float> scales(T, 1.f);
        if (!L.sh_gate_inp.empty())
          for (int t = 0; t < T; ++t) {
            const float* xb = bxb_.data() + (size_t)t * E;
            double dot = 0;
            for (int i = 0; i < E; ++i) dot += (double)L.sh_gate_inp[i] * xb[i];
            scales[t] = 1.f / (1.f + std::exp(-(float)dot));
          }
        std::vector<float> gate_buf((size_t)T * c.shared_ff),
            up_buf((size_t)T * c.shared_ff), down_buf((size_t)T * E);
        bool sh_done = false;
        if (grouped && T > 1) {
          std::vector<GemmJob> jobs = {
              proj_gemm_job(gguf_, L.sh_gate_t, L.rsh_gate, c.shared_ff, E,
                            bxb_.data(), T, gate_buf.data()),
              proj_gemm_job(gguf_, L.sh_up_t, L.rsh_up, c.shared_ff, E,
                            bxb_.data(), T, up_buf.data())};
          if (gguf_gemm_fused(jobs)) {
            for (size_t i = 0; i < (size_t)T * c.shared_ff; ++i) {
              float gv = gate_buf[i];
              gate_buf[i] = gv / (1.f + std::exp(-gv)) * up_buf[i];
            }
            std::vector<GemmJob> djobs = {proj_gemm_job(
                gguf_, L.sh_down_t, L.rsh_down, E, c.shared_ff,
                gate_buf.data(), T, down_buf.data())};
            sh_done = gguf_gemm_fused(djobs);
          }
        }
        if (!sh_done) {
          std::vector<float> gate(c.shared_ff), up(c.shared_ff), tmp(E);
          for (int t = 0; t < T; ++t) {
            const float* xb = bxb_.data() + (size_t)t * E;
            gguf_gemv(L.sh_gate_t->type, gguf_.tensor_data(*L.sh_gate_t),
                      c.shared_ff, E, xb, gate.data());
            gguf_gemv(L.sh_up_t->type, gguf_.tensor_data(*L.sh_up_t),
                      c.shared_ff, E, xb, up.data());
            for (int i = 0; i < c.shared_ff; ++i) {
              float gv = gate[i];
              gate[i] = gv / (1.f + std::exp(-gv)) * up[i];
            }
            gguf_gemv(L.sh_down_t->type, gguf_.tensor_data(*L.sh_down_t), E,
                      c.shared_ff, gate.data(), tmp.data());
            std::memcpy(down_buf.data() + (size_t)t * E, tmp.data(),
                        E * sizeof(float));
          }
        }
        for (int t = 0; t < T; ++t) {
          float* out = moe_out.data() + (size_t)t * E;
          const float* tmp = down_buf.data() + (size_t)t * E;
          for (int i = 0; i < E; ++i) out[i] += scales[t] * tmp[i];
        }
      }
    } else if (L.tgate) {
      // Native dense FFN (Glimmer): batched GEMM gate/up/down.
      bool ff_done = false;
      if (grouped && T > 1) {
        std::vector<GemmJob> jobs = {
            proj_gemm_job(gguf_, L.tgate, L.rsh_gate, c.n_ff, E,
                          bxb_.data(), T, bgate_.data(), L.cffn_gate),
            proj_gemm_job(gguf_, L.tup, L.rsh_up, c.n_ff, E, bxb_.data(),
                          T, bup_.data(), L.cffn_up)};
        if (gguf_gemm_fused(jobs)) {
#pragma omp parallel for schedule(static) if ((size_t)T * c.n_ff >= 16384)
          for (size_t i = 0; i < (size_t)T * c.n_ff; ++i) {
            float gv = bgate_[i];
            bgate_[i] = gv / (1.f + std::exp(-gv)) * bup_[i];
          }
          std::vector<GemmJob> djobs = {proj_gemm_job(
              gguf_, L.tdown, L.rsh_down, E, c.n_ff, bgate_.data(), T,
              moe_out.data(), L.cffn_down)};
          ff_done = gguf_gemm_fused(djobs);
        }
      }
      if (!ff_done)
        for (int t = 0; t < T; ++t) {
          const float* xb = bxb_.data() + (size_t)t * E;
          proj(gguf_, L.tgate, L.rsh_gate, c.n_ff, E, xb, gate_.data(), L.cffn_gate);
          proj(gguf_, L.tup, L.rsh_up, c.n_ff, E, xb, up_.data(), L.cffn_up);
          for (int i = 0; i < c.n_ff; ++i) {
            float gv = gate_[i];
            gate_[i] = gv / (1.f + std::exp(-gv)) * up_[i];
          }
          proj(gguf_, L.tdown, L.rsh_down, E, c.n_ff, gate_.data(),
               moe_out.data() + (size_t)t * E, L.cffn_down);
        }
    } else {
      // Dense FFN inside an MoE model (hybrid layers): per token.
      for (int t = 0; t < T; ++t) {
        const float* xb = bxb_.data() + (size_t)t * E;
        quantize_activation(xb, E, qa_);
        gemv(L.wgate.view(), qa_, gate_.data());
        gemv(L.wup.view(), qa_, up_.data());
        for (int i = 0; i < c.n_ff; ++i) {
          float gv = gate_[i];
          gate_[i] = gv / (1.f + std::exp(-gv)) * up_[i];
        }
        quantize_activation(gate_.data(), c.n_ff, qa_);
        gemv(L.wdown.view(), qa_, moe_out.data() + (size_t)t * E);
      }
    }
    if (!L.ffn_post_norm.empty())
      rms_norm_batch(moe_out.data(), L.ffn_post_norm.data(), moe_out.data(),
                     T, E, 1e-8f);
    for (size_t i = 0; i < (size_t)T * E; ++i) bx_[i] += moe_out[i];
  }
  if (logits_all) {
    // Speculative verification needs every position's distribution.
    rms_norm_batch(bx_.data(), output_norm_.data(), bxb_.data(), T, E,
                   c.rms_eps);
    bool done = false;
    if (grouped_gemm_ && cpu_has_fast_kernels() && T > 1) {
      std::vector<GemmJob> jobs = {proj_gemm_job(
          gguf_, t_output_, output_r_, c.n_vocab, E, bxb_.data(), T,
          logits_all, output_c_)};
      done = gguf_gemm_fused(jobs);
    }
    if (!done)
      for (int t = 0; t < T; ++t)
        proj(gguf_, t_output_, output_r_, c.n_vocab, E,
             bxb_.data() + (size_t)t * E,
             logits_all + (size_t)t * c.n_vocab, output_c_);
    if (c.is_glimmer())
      for (int t = 0; t < T; ++t)
        apply_logit_scale_softcap(logits_all + (size_t)t * c.n_vocab,
                                  c.n_vocab, c.logit_scale,
                                  c.logit_softcap);
  }
  if (logits) {
    rms_norm(bx_.data() + (size_t)(T - 1) * E, output_norm_.data(),
             xb_.data(), E, c.rms_eps);
    proj(gguf_, t_output_, output_r_, c.n_vocab, E, xb_.data(), logits, output_c_);
    if (c.is_glimmer())
      apply_logit_scale_softcap(logits, c.n_vocab, c.logit_scale,
                                c.logit_softcap);
  }
}

void Model::forward_batch(const int* ids, int T, int pos0, float* logits,
                          float* logits_all) {
  const auto& c = cfg_;
  const int E = c.n_embd, H = c.n_head, KV = c.n_head_kv, D = c.head_dim;
  const int QD = H * D, KVD = KV * D, FF = c.n_ff;
  const int group = H / KV;
  if (T > batch_cap_) {
    batch_cap_ = T;
    bx_.assign((size_t)T * E, 0); bxb_.assign((size_t)T * E, 0);
    bq_.assign((size_t)T * QD, 0); battn_.assign((size_t)T * QD, 0);
    bk_.assign((size_t)T * KVD, 0); bv_.assign((size_t)T * KVD, 0);
    bgate_.assign((size_t)T * FF, 0); bup_.assign((size_t)T * FF, 0);
    rope_cos_.assign((size_t)T * (D / 2), 0);
    rope_sin_.assign((size_t)T * (D / 2), 0);
  }
  // RoPE tables for this chunk (shared by all layers).
  for (int t = 0; t < T; ++t) {
    int pos = pos0 + t;
    for (int i = 0; i < D / 2; ++i) {
      float freq = std::pow(c.rope_theta, -2.f * i / D);
      if (!rope_freqs_.empty()) freq /= rope_freqs_[i];
      float ang = pos * freq;
      rope_cos_[(size_t)t * (D / 2) + i] = std::cos(ang);
      rope_sin_[(size_t)t * (D / 2) + i] = std::sin(ang);
    }
  }
  // Embeddings.
  {
    const int nb = E / kBlock;
#pragma omp parallel for schedule(static) if ((size_t)T * E >= 16384)
    for (int t = 0; t < T; ++t) {
      const int8_t* w = tok_embd_.w.data() + (size_t)ids[t] * E;
      float* x = bx_.data() + (size_t)t * E;
      for (int b = 0; b < nb; ++b) {
        float s = tok_embd_.scales[(size_t)ids[t] * nb + b];
        for (int i = 0; i < kBlock; ++i) x[b * kBlock + i] = s * w[b * kBlock + i];
      }
    }
  }
  const float attn_scale = 1.f / std::sqrt((float)D);
  for (int li = 0; li < c.n_layer; ++li) {
    Layer& L = layers_[li];
    rms_norm_batch(bx_.data(), L.attn_norm.data(), bxb_.data(), T, E, c.rms_eps);
    quantize_activation_batch(bxb_.data(), T, E, E, qbatch_);
    gemm(L.wq.view(), qbatch_, bq_.data(), QD);
    gemm(L.wk.view(), qbatch_, bk_.data(), KVD);
    gemm(L.wv.view(), qbatch_, bv_.data(), KVD);
    // Biases, Q/K norms, RoPE, KV-cache write: per token.
    const size_t layer_off = (size_t)li * KV * max_ctx_ * D;
#pragma omp parallel for schedule(static) if (T >= 8)
    for (int t = 0; t < T; ++t) {
      float* q = bq_.data() + (size_t)t * QD;
      float* k = bk_.data() + (size_t)t * KVD;
      float* v = bv_.data() + (size_t)t * KVD;
      if (!L.bq.empty()) for (int i = 0; i < QD; ++i) q[i] += L.bq[i];
      if (!L.bk.empty()) for (int i = 0; i < KVD; ++i) k[i] += L.bk[i];
      if (!L.bv.empty()) for (int i = 0; i < KVD; ++i) v[i] += L.bv[i];
      if (!L.attn_q_norm.empty())
        for (int h = 0; h < H; ++h)
          rms_norm(q + h * D, L.attn_q_norm.data(), q + h * D, D, c.rms_eps);
      if (!L.attn_k_norm.empty())
        for (int h = 0; h < KV; ++h)
          rms_norm(k + h * D, L.attn_k_norm.data(), k + h * D, D, c.rms_eps);
      const float* cr = rope_cos_.data() + (size_t)t * (D / 2);
      const float* sr = rope_sin_.data() + (size_t)t * (D / 2);
      rope_apply(q, H, D, cr, sr, c.rope_interleaved);
      rope_apply(k, KV, D, cr, sr, c.rope_interleaved);
      const int pos = pos0 + t;
      for (int h = 0; h < KV; ++h) {
        std::memcpy(&k_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                    k + h * D, D * 4);
        std::memcpy(&v_cache_[layer_off + ((size_t)h * max_ctx_ + pos) * D],
                    v + h * D, D * 4);
      }
    }
    // Causal attention: query at position pos attends to cache [0, pos].
    // Arithmetic mirrors forward() exactly (double dot, two-pass
    // softmax) so batched prefill stays bit-identical to the
    // token-by-token path; see gemm_vnni for why that matters.
#pragma omp parallel for schedule(static) if (H * T >= 16)
    for (int ht = 0; ht < H * T; ++ht) {
      const int h = ht / T, t = ht % T;
      const int pos = pos0 + t;
      const int kvh = h / group;
      const float* qh = bq_.data() + (size_t)t * QD + h * D;
      const float* kc = &k_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      const float* vc = &v_cache_[layer_off + (size_t)kvh * max_ctx_ * D];
      float* out = battn_.data() + (size_t)t * QD + h * D;
      // Mirror forward(): double dot, two-pass softmax.
      std::vector<float> sc(pos + 1);
      float mx = -1e30f;
      for (int s = 0; s <= pos; ++s) {
        const float* kt = kc + (size_t)s * D;
        double dot = 0;
        for (int i = 0; i < D; ++i) dot += (double)qh[i] * kt[i];
        sc[s] = (float)dot * attn_scale;
        mx = std::max(mx, sc[s]);
      }
      double sum = 0;
      for (int s = 0; s <= pos; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
      std::memset(out, 0, D * 4);
      for (int s = 0; s <= pos; ++s) {
        float w = (float)(sc[s] / sum);
        const float* vt = vc + (size_t)s * D;
        for (int i = 0; i < D; ++i) out[i] += w * vt[i];
      }
    }
    quantize_activation_batch(battn_.data(), T, QD, QD, qbatch_);
    gemm(L.wo.view(), qbatch_, bxb_.data(), E);
#pragma omp parallel for schedule(static) if ((size_t)T * E >= 16384)
    for (size_t i = 0; i < (size_t)T * E; ++i) bx_[i] += bxb_[i];
    rms_norm_batch(bx_.data(), L.ffn_norm.data(), bxb_.data(), T, E, c.rms_eps);
    quantize_activation_batch(bxb_.data(), T, E, E, qbatch_);
    gemm(L.wgate.view(), qbatch_, bgate_.data(), FF);
    gemm(L.wup.view(), qbatch_, bup_.data(), FF);
#pragma omp parallel for schedule(static) if ((size_t)T * FF >= 16384)
    for (size_t i = 0; i < (size_t)T * FF; ++i) {
      float gv = bgate_[i];
      bgate_[i] = gv / (1.f + std::exp(-gv)) * bup_[i];  // SwiGLU
    }
    quantize_activation_batch(bgate_.data(), T, FF, FF, qbatch_);
    gemm(L.wdown.view(), qbatch_, bxb_.data(), E);
#pragma omp parallel for schedule(static) if ((size_t)T * E >= 16384)
    for (size_t i = 0; i < (size_t)T * E; ++i) bx_[i] += bxb_[i];
  }
  if (logits_all) {
    // Speculative verification: vocab projection for every position,
    // as one GEMM (weight streamed once for the whole draft block).
    rms_norm_batch(bx_.data(), output_norm_.data(), bxb_.data(), T, E,
                   c.rms_eps);
    quantize_activation_batch(bxb_.data(), T, E, E, qbatch_);
    gemm(tied_ ? tok_embd_.view() : output_.view(), qbatch_, logits_all,
         c.n_vocab);
  }
  if (logits) {
    // Only the last token's logits are needed to start decoding; the
    // vocab projection is ~27% of a token's weight traffic, so skipping
    // it for the other T-1 prompt tokens is a large part of the win.
    rms_norm(bx_.data() + (size_t)(T - 1) * E, output_norm_.data(), xb_.data(), E,
             c.rms_eps);
    quantize_activation(xb_.data(), E, qa_);
    gemv(tied_ ? tok_embd_.view() : output_.view(), qa_, logits);
  }
}

SamplingDist sampling_distribution(const float* logits, int n_vocab,
                                   const GenParams& p) {
  SamplingDist dist;
  if (n_vocab <= 0) return dist;
  if (p.temperature <= 0.f) {
    int best = (int)(std::max_element(logits, logits + n_vocab) - logits);
    dist.probs.push_back({best, 1.0});
    return dist;
  }
  // Only the top candidates can matter after temperature/top-p; avoid
  // sorting the full vocab every token. This candidate truncation is
  // part of the sampled distribution's definition (see model.h).
  int keep_n = std::min(n_vocab, std::max(512, p.top_k));
  // Top-keep_n selection. For the usual keep_n = 512 a bounded
  // min-heap scan beats nth_element over the whole vocab by ~10x
  // (measured 4.4 ms/call at 151936 vocab for nth_element on pairs:
  // speculative verification pays this K+1 times a round, plain
  // sampling once a token). Most logits fail the single comparison
  // against the heap minimum. Ties at the boundary keep the earlier
  // token id; nth_element's tie choice was arbitrary anyway, and
  // plain and speculative share this definition. Large keep_n
  // (top_k in the thousands) falls back to nth_element, where the
  // heap's log factor would dominate.
  thread_local std::vector<std::pair<float, int>> cand;
  cand.clear();
  float mx;
  if (keep_n < n_vocab && keep_n <= 2048) {
    auto worse = [](const std::pair<float, int>& a,
                    const std::pair<float, int>& b) {
      return a.first > b.first;  // min-heap by logit
    };
    cand.reserve(keep_n);
    for (int i = 0; i < n_vocab; ++i) {
      float l = logits[i];
      if ((int)cand.size() < keep_n) {
        cand.push_back({l, i});
        std::push_heap(cand.begin(), cand.end(), worse);
      } else if (l > cand.front().first) {
        std::pop_heap(cand.begin(), cand.end(), worse);
        cand.back() = {l, i};
        std::push_heap(cand.begin(), cand.end(), worse);
      }
    }
    mx = std::max_element(cand.begin(), cand.end(),
                          [](auto& a, auto& b) { return a.first < b.first; })
             ->first;
  } else {
    cand.reserve(n_vocab);
    mx = *std::max_element(logits, logits + n_vocab);
    for (int i = 0; i < n_vocab; ++i) cand.push_back({logits[i], i});
    if (keep_n < n_vocab)
      std::nth_element(cand.begin(), cand.begin() + keep_n, cand.end(),
                       [](auto& a, auto& b) { return a.first > b.first; });
    cand.resize(keep_n);
  }
  for (auto& pr : cand) pr.first = std::exp((pr.first - mx) / p.temperature);
  std::sort(cand.begin(), cand.end(),
            [](auto& a, auto& b) { return a.first > b.first; });
  if (p.top_k > 0 && (int)cand.size() > p.top_k) cand.resize(p.top_k);
  double sum = 0;
  for (auto& pr : cand) sum += pr.first;
  if (p.top_p < 1.f) {
    double cum = 0;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += cand[i].first / sum;
      if (cum >= p.top_p) { keep = i + 1; break; }
    }
    cand.resize(keep);
    sum = 0;
    for (auto& pr : cand) sum += pr.first;
  }
  // sum >= 1 always: the argmax contributes exp(0) = 1 and survives
  // every truncation above. Entries whose scaled weight underflowed
  // to 0 (very low temperature) carry probability exactly 0 and are
  // dropped, so support membership is prob_of(x) > 0.
  dist.probs.reserve(cand.size());
  for (auto& pr : cand)
    if (pr.first > 0.f) dist.probs.push_back({pr.second, pr.first / sum});
  return dist;
}

namespace {
// Same seeding convention as generate(): a zero state would stick
// xorshift64* at 0 forever, so substitute the fixed nonzero constant.
void rng_ensure(uint64_t& rng) {
  if (rng == 0) rng = 0x9e3779b97f4a7c15ULL;
}
}  // namespace

int sample_from_dist(const SamplingDist& dist, uint64_t& rng) {
  rng_ensure(rng);
  double r = rng_float(rng);  // in [0, 1)
  for (auto& pr : dist.probs) {
    r -= pr.second;
    if (r < 0) return pr.first;
  }
  return dist.probs.back().first;
}

bool speculative_accept(double p_x, double q_x, uint64_t& rng) {
  rng_ensure(rng);
  if (p_x <= 0.0) return false;  // outside target support: must reject
  if (q_x <= 0.0 || p_x >= q_x) return true;  // min(1, p_x/q_x) == 1
  return rng_float(rng) < p_x / q_x;
}

int speculative_residual_sample(const SamplingDist& p, const SamplingDist& q,
                                uint64_t& rng) {
  std::unordered_map<int, double> q_prob;
  q_prob.reserve(q.probs.size() * 2);
  for (auto& pr : q.probs) q_prob[pr.first] = pr.second;
  SamplingDist residual;
  double sum = 0;
  for (auto& pr : p.probs) {
    auto it = q_prob.find(pr.first);
    double w = pr.second - (it == q_prob.end() ? 0.0 : it->second);
    if (w > 0) {
      residual.probs.push_back({pr.first, w});
      sum += w;
    }
  }
  if (sum <= 0) return sample_from_dist(p, rng);  // p == q: unreachable
  for (auto& pr : residual.probs) pr.second /= sum;
  return sample_from_dist(residual, rng);
}

int speculative_sample_one(const SamplingDist& p, const SamplingDist& q,
                           uint64_t& rng) {
  int x = sample_from_dist(q, rng);
  if (speculative_accept(p.prob_of(x), q.prob_of(x), rng)) return x;
  return speculative_residual_sample(p, q, rng);
}

int Model::sample(const float* logits, const GenParams& p, uint64_t& rng) {
  if (p.temperature <= 0.f) {
    return (int)(std::max_element(logits, logits + cfg_.n_vocab) - logits);
  }
  return sample_from_dist(sampling_distribution(logits, cfg_.n_vocab, p), rng);
}

void Model::alloc_scratch(int max_ctx) {
  const auto& c = cfg_;
  max_ctx_ = max_ctx;
  k_cache_.assign((size_t)c.n_layer * c.n_head_kv * max_ctx_ * c.head_dim, 0.f);
  v_cache_.assign(k_cache_.size(), 0.f);
  x_.assign(c.n_embd, 0); xb_.assign(c.n_embd, 0);
  q_.assign(c.n_head * c.head_dim, 0);
  k_.assign(c.n_head_kv * c.head_dim, 0);
  v_.assign(c.n_head_kv * c.head_dim, 0);
  attn_out_.assign(c.n_head * c.head_dim, 0);
  attn_gate_.assign(c.n_head * c.head_dim, 0);
  int ff = std::max({c.n_ff, c.expert_ff, c.shared_ff});
  gate_.assign(ff, 0); up_.assign(ff, 0);
  logits_.assign(c.n_vocab, 0);
  router_logits_.assign(std::max(1, c.n_expert), 0);
  moe_acc_.assign(c.n_embd, 0);
  ffn_tmp_.assign(c.n_embd, 0);
}

std::vector<float> Model::prompt_logits(const std::vector<int>& prompt_ids,
                                        bool batched) {
  const auto& c = cfg_;
  max_ctx_ = std::min(c.n_ctx_train, (int)prompt_ids.size() + 8);
  max_ctx_ = std::max(max_ctx_, 64);
  alloc_scratch(max_ctx_);
  if (batched && (!native_dense_ || c.is_glimmer()) && prompt_ids.size() > 1) {
    constexpr int kChunk = 64;
    int pos = 0;
    const int n_prompt = std::min((int)prompt_ids.size(), max_ctx_);
    while (pos < n_prompt) {
      int T = std::min(kChunk, n_prompt - pos);
      if (c.is_moe() || c.is_glimmer())
        forward_batch_moe(prompt_ids.data() + pos, T, pos,
                          pos + T >= n_prompt ? logits_.data() : nullptr);
      else
        forward_batch(prompt_ids.data() + pos, T, pos,
                      pos + T >= n_prompt ? logits_.data() : nullptr);
      pos += T;
    }
  } else {
    int pos = 0;
    for (int id : prompt_ids) forward(id, pos++, logits_.data());
  }
  return logits_;
}


std::vector<int> prompt_lookup_draft(const std::vector<int>& history,
                                     int max_draft, int min_ngram) {
  const int n = (int)history.size();
  if (max_draft <= 0 || n < min_ngram + 1) return {};
  const int window = std::max(0, n - 4096);
  for (int match = std::min(10, n - 1); match >= min_ngram; --match) {
    const int suffix = n - match;
    // Most recent earlier occurrence of the suffix, with at least one
    // following token to draft from.
    for (int i = suffix - 1; i >= window; --i) {
      bool eq = true;
      for (int j = 0; j < match; ++j)
        if (history[i + j] != history[suffix + j]) { eq = false; break; }
      if (!eq) continue;
      int avail = n - (i + match);
      int take = std::min(max_draft, avail);
      if (take <= 0) continue;
      return std::vector<int>(history.begin() + i + match,
                              history.begin() + i + match + take);
    }
  }
  return {};
}

bool Model::check_draft(const Model& draft, std::string& err) const {
  if (draft.tok_.vocab_size() != tok_.vocab_size()) {
    err = "draft model vocab size " +
          std::to_string(draft.tok_.vocab_size()) + " != target " +
          std::to_string(tok_.vocab_size()) +
          "; speculative decoding needs the identical tokenizer";
    return false;
  }
  for (int i = 0; i < tok_.vocab_size(); ++i) {
    if (draft.tok_.token_str(i) != tok_.token_str(i)) {
      err = "draft model tokenizer differs from target at token " +
            std::to_string(i) + " ('" + draft.tok_.token_str(i) +
            "' vs '" + tok_.token_str(i) +
            "'); speculative decoding needs the identical tokenizer";
      return false;
    }
  }
  return true;
}

std::vector<float> Model::session_prefill(
    const std::vector<int>& prompt_ids, int max_ctx) {
  max_ctx_ = std::max(64, std::min(cfg_.n_ctx_train, max_ctx));
  alloc_scratch(max_ctx_);
  int pos = 0;
  if ((!native_dense_ || cfg_.is_glimmer()) && prompt_ids.size() > 1) {
    constexpr int kChunk = 64;
    const int n_prompt = std::min((int)prompt_ids.size(), max_ctx_);
    while (pos < n_prompt) {
      int T = std::min(kChunk, n_prompt - pos);
      bool last = pos + T >= n_prompt;
      if (cfg_.is_moe() || cfg_.is_glimmer())
        forward_batch_moe(prompt_ids.data() + pos, T, pos,
                          last ? logits_.data() : nullptr);
      else
        forward_batch(prompt_ids.data() + pos, T, pos,
                      last ? logits_.data() : nullptr);
      pos += T;
    }
  } else {
    for (int id : prompt_ids) forward(id, pos++, logits_.data());
  }
  return logits_;
}

void Model::session_step(int token, int pos, float* logits) {
  forward(token, pos, logits);
}

void Model::generate_speculative(const std::vector<int>& prompt_ids,
                                 const GenParams& params,
                                 const std::function<bool(int)>& on_token,
                                 GenResult& res, int pos) {
  // Invariant at round start: KV holds positions [0, pos); `pending` is
  // the already-emitted token that belongs at position pos but has not
  // been forwarded yet. A round drafts K tokens, batch-forwards
  // [pending, draft...] to get the target distribution p at every
  // draft position plus one bonus position, then runs rejection
  // sampling (Leviathan et al.) over the drafts:
  //
  //   accept draft x with probability min(1, p(x)/q(x));
  //   on the first rejection, emit a correction sampled from
  //   norm(max(0, p - q)) and end the round;
  //   if all K drafts accept, emit a bonus token sampled from p at
  //   the bonus position.
  //
  // The emitted sequence is therefore distributed exactly as plain
  // decoding under the same temperature/top-k/top-p, for any draft
  // distribution q. Two q's occur here:
  //   - draft model: q is that model's distribution under the same
  //     sampling parameters, and drafts are drawn from it;
  //   - prompt-lookup: the proposal is deterministic, q = delta_x
  //     (point mass). Then min(1, p(x)/q(x)) = p(x) and the residual
  //     is norm(max(0, p - delta_x)); the same code path handles it,
  //     and exactness follows from the general argument (output =
  //     x with prob p(x), else residual, which recombines to p).
  // Temperature 0 is the degenerate case p = delta_argmax (and, for a
  // draft model, q = delta_argmax too): acceptance is 1 exactly when
  // the draft equals the target argmax and the residual/bonus token
  // is the argmax, so greedy output stays token-identical to plain
  // decoding and consumes no acceptance randomness that could matter.
  const auto& c = cfg_;
  auto is_stop = [&](int id) {
    return id == tok_.eos_id() ||
           std::find(params.stop_ids.begin(), params.stop_ids.end(), id) !=
               params.stop_ids.end();
  };
  uint64_t rng = params.seed ? params.seed : 0x9e3779b97f4a7c15ULL;
  std::vector<int> history = prompt_ids;
  int pending = sample(logits_.data(), params, rng);
  if (is_stop(pending) || params.max_tokens <= 0) return;
  res.output_ids.push_back(pending);
  history.push_back(pending);
  if (on_token && !on_token(pending)) return;

  Model* draft = params.draft_model;
  std::vector<float> draft_logits;
  if (draft) {
    draft->session_prefill(prompt_ids, max_ctx_);
    draft_logits.assign(draft->config().n_vocab, 0.f);
  }
  const int kmax = std::max(0, params.spec_draft_len);
  std::vector<float> logits_all((size_t)(kmax + 1) * c.n_vocab);
  std::vector<int> batch;
  batch.reserve(kmax + 1);

  while ((int)res.output_ids.size() < params.max_tokens &&
         pos + 1 < max_ctx_) {
    int remaining = params.max_tokens - (int)res.output_ids.size();
    int K = std::min({kmax, remaining, max_ctx_ - pos - 1});
    std::vector<int> drafts;
    std::vector<SamplingDist> q_dists;  // one per draft token
    if (K > 0 && draft) {
      draft->session_step(pending, pos, draft_logits.data());
      for (int k = 0; k < K; ++k) {
        q_dists.push_back(sampling_distribution(
            draft_logits.data(), draft->config().n_vocab, params));
        int d = sample_from_dist(q_dists.back(), rng);
        drafts.push_back(d);
        // Forward every draft token, including the last: on a full
        // accept the correction token sits after it, and the draft KV
        // cache must contain it at pos+K for the next round.
        draft->session_step(d, pos + 1 + k, draft_logits.data());
      }
    } else if (K > 0) {
      drafts = prompt_lookup_draft(history, K,
                                   std::max(1, params.spec_ngram));
      q_dists.reserve(drafts.size());
      for (int d : drafts) {
        SamplingDist q;
        q.probs.push_back({d, 1.0});  // deterministic proposal
        q_dists.push_back(std::move(q));
      }
    }
    K = (int)drafts.size();
    if (K == 0 && !draft) {
      // No lookup hit: a plain single-token forward is cheaper than a
      // T=1 batched verify (GEMM setup dominates at T=1).
      forward(pending, pos, logits_.data());
      int correction = sample(logits_.data(), params, rng);
      res.spec_rounds++;
      if (is_stop(correction)) return;
      res.output_ids.push_back(correction);
      history.push_back(correction);
      pending = correction;
      pos += 1;
      if (on_token && !on_token(correction)) return;
      continue;
    }
    batch.clear();
    batch.push_back(pending);
    batch.insert(batch.end(), drafts.begin(), drafts.end());
    const int T = K + 1;
    if (c.is_moe() || c.is_glimmer()) {
      forward_batch_moe(batch.data(), T, pos, nullptr, logits_all.data());
    } else if (native_dense_) {
      // No batched GEMM path for native dense weights yet: verify
      // token-by-token (correct, but no verification speedup).
      for (int t = 0; t < T; ++t)
        forward(batch[t], pos + t, logits_all.data() + (size_t)t * c.n_vocab);
    } else {
      forward_batch(batch.data(), T, pos, nullptr, logits_all.data());
    }
    // Rejection sampling over the drafts. p distributions are built
    // lazily position by position: positions after a rejection are
    // never needed.
    int m = 0;
    int correction = -1;
    while (m < K) {
      SamplingDist p_dist = sampling_distribution(
          logits_all.data() + (size_t)m * c.n_vocab, c.n_vocab, params);
      int x = drafts[m];
      if (speculative_accept(p_dist.prob_of(x), q_dists[m].prob_of(x), rng)) {
        ++m;
        continue;
      }
      correction = speculative_residual_sample(p_dist, q_dists[m], rng);
      break;
    }
    if (m == K) {  // all accepted: bonus token from p after the drafts
      SamplingDist p_dist = sampling_distribution(
          logits_all.data() + (size_t)K * c.n_vocab, c.n_vocab, params);
      correction = sample_from_dist(p_dist, rng);
    }
    res.spec_rounds++;
    res.spec_drafted += K;
    res.spec_accepted += m;
    for (int i = 0; i < m; ++i) {
      if (is_stop(drafts[i])) return;
      res.output_ids.push_back(drafts[i]);
      history.push_back(drafts[i]);
      if (on_token && !on_token(drafts[i])) return;
      if ((int)res.output_ids.size() >= params.max_tokens) return;
    }
    if (is_stop(correction)) return;
    res.output_ids.push_back(correction);
    history.push_back(correction);
    pending = correction;
    pos += m + 1;
    if (on_token && !on_token(correction)) return;
  }
}

GenResult Model::generate(const std::vector<int>& prompt_ids,
                          const GenParams& params,
                          const std::function<bool(int)>& on_token) {
  GenResult res;
  res.prompt_ids = prompt_ids;
  const auto& c = cfg_;
  max_ctx_ = std::min(c.n_ctx_train, (int)prompt_ids.size() + params.max_tokens +
                                        params.spec_draft_len + 8);
  max_ctx_ = std::max(max_ctx_, 64);
  alloc_scratch(max_ctx_);

  auto t0 = std::chrono::steady_clock::now();
  int pos = 0;
  if (params.batched_prefill && (!native_dense_ || c.is_glimmer()) && prompt_ids.size() > 1) {
    // Chunked batched prefill: 64 tokens keeps the packed activation
    // block for the widest projection (64 x n_ff bytes) L2-resident
    // while still amortizing each weight stream over 64 tokens.
    constexpr int kChunk = 64;
    const int n_prompt = std::min((int)prompt_ids.size(), max_ctx_);
    while (pos < n_prompt) {
      int T = std::min(kChunk, n_prompt - pos);
      bool last = pos + T >= n_prompt;
      if (c.is_moe() || c.is_glimmer())
        forward_batch_moe(prompt_ids.data() + pos, T, pos,
                          last ? logits_.data() : nullptr);
      else
        forward_batch(prompt_ids.data() + pos, T, pos,
                      last ? logits_.data() : nullptr);
      pos += T;
    }
  } else {
    for (int id : prompt_ids) forward(id, pos++, logits_.data());
  }
  auto t1 = std::chrono::steady_clock::now();
  res.prefill_s = std::chrono::duration<double>(t1 - t0).count();

  if (params.speculative) {
    generate_speculative(prompt_ids, params, on_token, res, pos);
    auto t2 = std::chrono::steady_clock::now();
    res.decode_s = std::chrono::duration<double>(t2 - t1).count();
    return res;
  }
  uint64_t rng = params.seed ? params.seed : 0x9e3779b97f4a7c15ULL;
  for (int i = 0; i < params.max_tokens && pos < max_ctx_; ++i) {
    int id = sample(logits_.data(), params, rng);
    if (id == tok_.eos_id() ||
        std::find(params.stop_ids.begin(), params.stop_ids.end(), id) !=
            params.stop_ids.end())
      break;
    res.output_ids.push_back(id);
    if (on_token && !on_token(id)) break;
    if (i + 1 < params.max_tokens) forward(id, pos++, logits_.data());
  }
  auto t2 = std::chrono::steady_clock::now();
  res.decode_s = std::chrono::duration<double>(t2 - t1).count();
  return res;
}

}  // namespace fluxcore
