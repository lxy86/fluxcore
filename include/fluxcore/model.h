#pragma once
// Transformer runner on fluxcore GEMV kernels: Qwen2/Qwen3/Llama dense and
// MoE architectures (olmoe, qwen2moe, qwen3moe). RMSNorm, RoPE (NeoX
// style), GQA attention with KV cache, SwiGLU MLP / routed experts with
// optional shared expert, tied or untied embeddings. Dense projection
// weights are converted to the int8 block format at load and stay
// resident; MoE experts are computed zero-copy in place on their
// native GGUF quantization (Q4_K/Q6_K mmap slices), with an
// madvise-managed LRU hot set bounding the guaranteed-resident
// expert budget (expert_cache.h ExpertResidency).
#include <functional>
#include <memory>
#include <unordered_map>
#include <string>
#include <vector>

#include "fluxcore/expert_cache.h"
#include "fluxcore/gemv.h"
#include "fluxcore/gguf.h"
#include "fluxcore/repack_store.h"
#include "fluxcore/tokenizer.h"

namespace fluxcore {

struct ModelConfig {
  std::string arch;
  int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
  int n_ff = 0, n_vocab = 0, n_ctx_train = 0;
  float rope_theta = 10000.f;
  float rms_eps = 1e-6f;
  // MoE (n_expert == 0 for dense models)
  int n_expert = 0, n_expert_used = 0, expert_ff = 0, shared_ff = 0;
  bool moe_renorm_topk = true;  // false for OLMoE (norm_topk_prob=false)
  bool rope_interleaved = false;  // llama GGUF: pairs (2i, 2i+1); Qwen: NeoX
  // Muse Glimmer (muse-glimmer): hybrid sliding-window / global NoPE
  // attention, gated attention output, sandwich post-norms, logit
  // scale + tanh softcap. swa_pattern[li] true = sliding-window layer
  // (RoPE on), false = global layer (NoPE). Empty = period-4 fallback.
  int sliding_window = 0;
  std::vector<char> swa_pattern;
  float logit_scale = 1.f;
  float logit_softcap = 0.f;
  bool is_moe() const { return n_expert > 0; }
  bool is_glimmer() const { return arch == "muse-glimmer"; }
  bool layer_is_swa(int li) const {
    if (!is_glimmer() || sliding_window <= 0) return false;
    if (li < (int)swa_pattern.size()) return swa_pattern[li] != 0;
    return li % 4 != 3;  // [local, local, local, global] repeating
  }
};

struct LoadOptions {
  // Expert residency budget in MiB (MoE only): size of the LRU hot
  // set the kernel is asked to keep resident (MADV_WILLNEED). An
  // OLMoE expert is ~3.9 MiB, so 512 MiB hot-holds ~131 of 1024.
  // Soft mode (default) leaves evicted pages in the page cache for
  // kernel reclaim; strict mode MADV_DONTNEEDs them (hard budget,
  // more re-reads).
  int expert_cache_mb = 1024;
  bool expert_strict = false;
  // Markov-predicted experts to prefetch per layer; 0 = off (default).
  // Prefetch only pays when storage has bandwidth headroom; on a
  // bandwidth-saturated virtual disk it measured ~20% slower.
  int prefetch_k = 0;
  // R16-repack resident native weights (attention, output, shared
  // expert) at load: ~1.25 B/weight extra RAM, ~2.5x faster GEMV.
  // Only affects MoE models (dense already uses int8 blocks).
  bool repack = true;
  // Lazy expert repack cache budget in MiB (0 = off, experts stay
  // zero-copy). Repacking an expert costs ~6 ms and saves ~0.25 ms
  // per use, so this only pays for long-running serving where the
  // same experts recur many times.
  int repack_experts_mb = 0;
  bool fused = true;  // fused multi-expert / qkv GEMV scheduling
  // Grouped expert GEMM in batched forward (prefill + speculative
  // verify): tokens routed to one expert share one weight stream,
  // all experts share one parallel region. false = per-token GEMV
  // reference path (A/B + equivalence checks).
  bool grouped_gemm = true;
  // Persistent repacked-expert sidecar (<model>.fluxrepack): built on
  // first MoE load, mmap'd zero-copy afterwards. Experts then run the
  // R16 kernel (~35-41 Gw/s) instead of native (~14). Set false
  // (--no-repack-store) for pure zero-copy native experts.
  bool repack_store = true;
  // Use the store even when it exceeds ~75% of total RAM. Default
  // off: a sidecar that cannot stay page-cache resident doubles
  // expert disk traffic (1.25 vs ~0.65 B/weight) and measured
  // catastrophically slower on a 7 GiB VM (0.34 vs 11 tok/s).
  bool repack_store_force = false;
};

class Model;

struct GenParams {
  int max_tokens = 128;
  float temperature = 0.7f;
  float top_p = 0.9f;
  int top_k = 0;
  uint64_t seed = 42;
  std::vector<int> stop_ids;  // in addition to eos
  // Prefill the prompt as batched GEMMs (weights streamed once per
  // projection instead of once per token). false = token-by-token GEMV,
  // kept as the reference path for equivalence checks. MoE models
  // always prefill token-by-token (experts are per-token routed).
  bool batched_prefill = true;
  // Speculative decoding at any temperature. Draft tokens come from
  // prompt-lookup (n-gram match over the context) or, if draft_model
  // is set, from that model (must share the exact tokenizer vocab;
  // checked by check_draft()). The target verifies a whole draft
  // block in one batched forward. At temperature 0 the output is
  // token-identical to plain greedy decoding; at temperature > 0
  // standard rejection sampling (Leviathan et al.) makes the output
  // distribution exactly the target distribution under the same
  // temperature/top-k/top-p (see SamplingDist below).
  bool speculative = false;
  int spec_draft_len = 4;  // max drafted tokens per round (K)
  int spec_ngram = 3;      // min prompt-lookup match length
  Model* draft_model = nullptr;  // non-owning; enables draft-model path
};

struct GenResult {
  std::vector<int> prompt_ids;
  std::vector<int> output_ids;
  double prefill_s = 0, decode_s = 0;
  // Speculative-decoding counters (zero when not used).
  int spec_rounds = 0;    // verify rounds
  int spec_drafted = 0;   // draft tokens proposed
  int spec_accepted = 0;  // draft tokens accepted by the target
};

// Router gating: softmax over all experts, take top-k. If renorm, the
// selected weights are rescaled to sum to 1 (Qwen MoE); otherwise the
// raw softmax probabilities are kept (OLMoE). Exposed for unit tests.
// Prompt-lookup drafting: find the most recent earlier occurrence of a
// suffix of `history` (longest match first, at least min_ngram tokens)
// and return up to max_draft tokens that followed it. Empty if no match.
// Exposed for unit tests.
std::vector<int> prompt_lookup_draft(const std::vector<int>& history,
                                     int max_draft, int min_ngram);

// A sparse next-token distribution: (token, probability) pairs sorted
// by descending probability, probabilities summing to 1. Tokens not
// listed have probability exactly 0.
struct SamplingDist {
  std::vector<std::pair<int, double>> probs;
  double prob_of(int token) const {
    for (auto& pr : probs)
      if (pr.first == token) return pr.second;
    return 0.0;
  }
};

// The distribution the plain sampler draws from, made explicit:
// temperature scaling, then top-k truncation, then top-p (nucleus)
// truncation over the renormalized mass, in that order. Candidate
// selection first keeps the top max(512, top_k) logits, so the
// support has at most that many tokens (fewer after top-k/top-p);
// this truncation is part of the distribution definition and applies
// identically to the plain and speculative paths. Temperature <= 0
// gives the point mass on the argmax (greedy).
SamplingDist sampling_distribution(const float* logits, int n_vocab,
                                   const GenParams& p);

// Draw one token from `dist`, advancing the xorshift64* state `rng`
// (seeded from GenParams::seed exactly as in plain decoding; a zero
// state is replaced by the same nonzero constant generate() uses).
int sample_from_dist(const SamplingDist& dist, uint64_t& rng);

// One rejection-sampling acceptance test for a drafted token x with
// target probability p_x and draft probability q_x: accept with
// probability min(1, p_x / q_x). p_x == 0 (x outside the target's
// top-k/top-p support) always rejects. q_x == 0 cannot arise for a
// token actually drawn from q (a point-mass proposal has q_x == 1);
// it is treated as min(1, p_x/q_x) == 1.
bool speculative_accept(double p_x, double q_x, uint64_t& rng);

// Sample the correction token after a rejection, from the residual
// distribution norm(max(0, p - q)). Its support is {x : p(x) > q(x)};
// in particular a token with p(x) == 0 is never returned. The
// normalizer is 0 only when p == q, in which case rejection has
// probability 0 and this is unreachable in exact arithmetic; as a
// numerical guard it then falls back to sampling from p.
int speculative_residual_sample(const SamplingDist& p, const SamplingDist& q,
                                uint64_t& rng);

// One full speculative step for a single position: draw x ~ q, accept
// it with probability min(1, p(x)/q(x)), else return a residual
// sample. The returned token is distributed exactly as p, for any q
// (including a point mass q = delta_x, the prompt-lookup case:
// accept with probability p(x), else sample from
// norm(max(0, p - delta_x))). Exposed for unit tests.
int speculative_sample_one(const SamplingDist& p, const SamplingDist& q,
                           uint64_t& rng);

void moe_topk(const float* logits, int n_expert, int k, bool renorm,
              std::vector<int>& ids, std::vector<float>& weights);

class Model {
 public:
  bool load(const std::string& gguf_path, std::string& err,
            const LoadOptions& opts = LoadOptions{});
  const ModelConfig& config() const { return cfg_; }
  const Tokenizer& tokenizer() const { return tok_; }
  std::string name() const { return name_; }
  // Expert cache counters (zero for dense models), cumulative since load.
  CacheStats expert_stats() const;
  struct RepackStats {
    uint64_t resident_bytes = 0;
    double resident_s = 0;
    uint64_t expert_hits = 0, expert_misses = 0, expert_bytes = 0;
    double expert_repack_s = 0;
  };
  RepackStats repack_stats() const { return repack_stats_; }
  bool repack_store_active() const { return store_.active(); }
  RepackStoreStats repack_store_stats() const { return store_.stats(); }
  size_t expert_blob_bytes() const { return expert_blob_bytes_; }
  int expert_cache_slots() const { return expert_cache_slots_; }

  // Generate continuing from prompt_ids. on_token(id) called per output
  // token (return false to stop). KV cache is reset per call.
  GenResult generate(const std::vector<int>& prompt_ids, const GenParams& params,
                     const std::function<bool(int)>& on_token = nullptr);

  // Draft-model compatibility: identical vocab (size + every token
  // string). Returns false with a human-readable err otherwise.
  bool check_draft(const Model& draft, std::string& err) const;
  // Stateful session primitives used for a draft model: prefill the
  // prompt into a fresh KV cache sized max_ctx, then step one token at
  // an explicit position (overwriting any stale KV beyond a rejection).
  std::vector<float> session_prefill(const std::vector<int>& prompt_ids,
                                     int max_ctx);
  void session_step(int token, int pos, float* logits);

  // Logits after prefilling prompt_ids (batched GEMM or token-by-token).
  // Exists for prefill-equivalence checks; resets the KV cache.
  std::vector<float> prompt_logits(const std::vector<int>& prompt_ids,
                                   bool batched);

 private:
  struct Layer {
    std::vector<float> attn_norm, ffn_norm;
    std::vector<float> attn_post_norm, ffn_post_norm;  // Glimmer sandwich
    const GgufTensor* t_attn_gate = nullptr;           // Glimmer gate_proj
    RepackedMatrix r_attn_gate;
    std::vector<float> attn_q_norm, attn_k_norm;  // Qwen3 only
    QuantizedMatrix wq, wk, wv, wo, wgate, wup, wdown;
    std::vector<float> bq, bk, bv;  // Qwen2 only, may be empty
    // MoE layers: router stays resident (fp32), experts stream.
    bool is_moe = false;
    std::vector<float> router;       // [n_expert x n_embd]
    std::vector<float> router_bias;  // may be empty
    QuantizedMatrix sh_gate, sh_up, sh_down;  // shared expert, resident
    std::vector<float> sh_gate_inp;           // shared-expert sigmoid gate
    // Expert tensors in the mmap'd GGUF (valid while Model lives).
    const GgufTensor *exp_gate = nullptr, *exp_up = nullptr,
                     *exp_down = nullptr;
    // MoE models keep resident projections in native GGUF quantization
    // and run them with fp32 activations: OLMoE norm weights are
    // heavy-tailed, and int8 activation quantization measurably
    // destroys its hidden states (see README).
    const GgufTensor *tq = nullptr, *tk = nullptr, *tv = nullptr,
                     *to = nullptr;
    const GgufTensor *sh_gate_t = nullptr, *sh_up_t = nullptr,
                     *sh_down_t = nullptr;
    // Native dense FFN (llama): fp32 activations, no requantization.
    const GgufTensor *tgate = nullptr, *tup = nullptr, *tdown = nullptr;
    // R16-repacked resident projections (empty unless repack enabled).
    RepackedMatrix rq, rk, rv, ro, rsh_gate, rsh_up, rsh_down;
    // Compact-repacked resident projections for native dense models
    // (llama/Glimmer Q4_K/Q6_K): <1 B/weight, RAM-gated at load.
    // Without these a 30B dense model runs the native-layout kernels
    // (~14 Gw/s decode, per-row GEMM units in prefill) instead of the
    // compact row-group kernels (~45-59 Gw/s).
    CompactMatrix cq, ck, cv, co, c_attn_gate;
    CompactMatrix cffn_gate, cffn_up, cffn_down;
  };
  ModelConfig cfg_;
  GgufFile gguf_;  // kept alive: expert slices are read from its mmap
  Tokenizer tok_;
  std::string name_;
  QuantizedMatrix tok_embd_;
  const GgufTensor *t_embd_ = nullptr, *t_output_ = nullptr;  // MoE native
  QuantizedMatrix output_;       // empty if tied
  RepackedMatrix output_r_;      // MoE output projection, if repacked
  CompactMatrix output_c_;       // native-dense output, if compact-repacked
  bool tied_ = true;
  bool native_dense_ = false;  // llama: native weights + fp32 activations
  std::vector<float> output_norm_;
  std::vector<float> rope_freqs_;  // optional Llama-3 RoPE freq factors
  std::vector<Layer> layers_;

  // MoE expert streaming state
  std::unique_ptr<ExpertResidency> residency_;
  RepackStore store_;  // persistent repacked experts, if enabled
  std::unique_ptr<MarkovPredictor> predictor_;
  int prefetch_k_ = 0;
  size_t expert_blob_bytes_ = 0;
  // Per-layer expert slice byte sizes (Q4_K_M mixes Q6_K downs).
  std::vector<size_t> exp_gate_b_, exp_up_b_, exp_down_b_;
  ExpertSlices expert_slices(int li, int ex) const;
  int expert_cache_slots_ = 0;
  std::vector<std::vector<int>> prev_experts_;  // per layer, last token
  std::vector<float> router_logits_, moe_acc_, ffn_tmp_;
  // Fused expert scratch: [topk][expert_ff] gate/up, [topk][n_embd] down.
  std::vector<float> moe_gate_, moe_up_, moe_down_;
  // Lazy expert repack cache (LRU by bytes), key = global expert id.
  struct RepackedExpert {
    RepackedMatrix gate, up, down;
    size_t bytes = 0;
    uint64_t last_use = 0;
  };
  std::unordered_map<int, RepackedExpert> repack_cache_;
  std::unordered_map<int, int> repack_seen_;  // admission counter
  size_t repack_cache_budget_ = 0, repack_cache_bytes_ = 0;
  uint64_t repack_clock_ = 0;
  RepackStats repack_stats_;
  bool fused_ = true;
  bool grouped_gemm_ = true;
  const RepackedExpert* expert_repacked(int li, int ex,
                                        const ExpertSlices& slices);

  // scratch + KV cache, sized on first generate
  int max_ctx_ = 0;
  std::vector<float> k_cache_, v_cache_;  // [layer][kv_head][ctx][head_dim]
  std::vector<float> x_, xb_, q_, k_, v_, attn_out_, attn_gate_, gate_, up_, logits_;
  QuantizedActivation qa_;

  // batched-prefill scratch, sized to the largest chunk seen
  int batch_cap_ = 0;
  std::vector<float> bx_, bxb_, bq_, bk_, bv_, battn_, battn_gate_, bgate_, bup_;
  std::vector<float> rope_cos_, rope_sin_;  // [chunk][head_dim/2]
  QuantizedActivationBatch qbatch_;

  void forward(int token, int pos, float* logits);
  void ffn_moe(int layer_idx, Layer& L);  // xb_ (normed) -> moe_acc_
  // Prefill T tokens at positions pos0..pos0+T-1 as batched GEMMs, filling
  // the KV cache. If logits != nullptr, writes the last token's logits
  // (the only ones prefill needs; intermediate chunks pass nullptr).
  void forward_batch(const int* ids, int T, int pos0, float* logits,
                     float* logits_all = nullptr);
  void forward_batch_moe(const int* ids, int T, int pos0, float* logits,
                         float* logits_all = nullptr);
  int sample(const float* logits, const GenParams& p, uint64_t& rng_state);
  // Speculative decode; called by generate() after prefill with
  // logits_ holding the next-token distribution and pos == prompt length.
  void generate_speculative(const std::vector<int>& prompt_ids,
                            const GenParams& params,
                            const std::function<bool(int)>& on_token,
                            GenResult& res, int pos);
  void alloc_scratch(int max_ctx);
};

}  // namespace fluxcore
