// fluxcore benchmark.
//
// Part 1: int8 GEMV microbenchmark (scalar / AVX2 / AVX-512 VNNI).
// Part 2: synthetic MoE expert streaming. Experts live in a file read with
// O_DIRECT; three configurations run the identical route sequence:
//   (a) scalar kernel, no cache (read every expert, every time)
//   (b) VNNI kernel + LRU expert cache (25% of experts resident)
//   (c) (b) + Markov-predicted asynchronous prefetch
// Router: Zipf expert popularity + a persistent topic state, giving the
// temporal/layer locality real routers exhibit. Fixed seed, reproducible.
// This is a synthetic workload: it measures kernel + cache + prefetch
// mechanics, not any real model's quality or exact routing distribution.
#include <fcntl.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "fluxcore/expert_cache.h"
#include "fluxcore/gemv.h"

using namespace fluxcore;
using Clock = std::chrono::steady_clock;

static double secs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

// ---------- MoE shape ----------
constexpr int LAYERS = 32;
constexpr int EXPERTS = 48;      // per layer
constexpr int TOPK = 6;
constexpr int HIDDEN = 1024;
constexpr int INTER = 256;
constexpr int TOTAL_EXPERTS = LAYERS * EXPERTS;

// Expert blob: gate [INTER x HIDDEN], down [HIDDEN x INTER], each int8 with
// per-32-block fp32 scales and int16 block sums.
struct BlobLayout {
  size_t gate_w = 0;
  size_t gate_scales = INTER * HIDDEN;
  size_t gate_sums = gate_scales + (size_t)INTER * (HIDDEN / 32) * 4;
  size_t down_w = gate_sums + (size_t)INTER * (HIDDEN / 32) * 2;
  size_t down_scales = down_w + (size_t)HIDDEN * INTER;
  size_t down_sums = down_scales + (size_t)HIDDEN * (INTER / 32) * 4;
  size_t total = down_sums + (size_t)HIDDEN * (INTER / 32) * 2;
};
static const BlobLayout BL;

static MatrixView gate_view(const uint8_t* blob) {
  return {(const int8_t*)(blob + BL.gate_w), (const float*)(blob + BL.gate_scales),
          (const int16_t*)(blob + BL.gate_sums), INTER, HIDDEN};
}
static MatrixView down_view(const uint8_t* blob) {
  return {(const int8_t*)(blob + BL.down_w), (const float*)(blob + BL.down_scales),
          (const int16_t*)(blob + BL.down_sums), HIDDEN, INTER};
}

// ---------- expert file generation ----------
static uint64_t xs_state = 0x9E3779B97F4A7C15ull;
static uint64_t xorshift() {
  xs_state ^= xs_state << 13;
  xs_state ^= xs_state >> 7;
  xs_state ^= xs_state << 17;
  return xs_state;
}

static void fill_matrix(uint8_t* blob, size_t w_off, size_t s_off, size_t sum_off, int rows,
                        int cols) {
  int8_t* w = (int8_t*)(blob + w_off);
  float* scales = (float*)(blob + s_off);
  int16_t* sums = (int16_t*)(blob + sum_off);
  const int nb = cols / kBlock;
  for (size_t i = 0; i < (size_t)rows * cols; i += 8) {
    uint64_t r = xorshift();
    for (int j = 0; j < 8; ++j) {
      int v = (int)((r >> (8 * j)) & 0xFF) - 128;
      w[i + j] = (int8_t)std::max(-127, std::min(127, v / 2));  // ~N(0, ~37)
    }
  }
  for (int r = 0; r < rows; ++r) {
    for (int b = 0; b < nb; ++b) {
      scales[r * nb + b] = 0.004f + 0.008f * ((xorshift() & 0xFFFF) / 65535.f);
      int s = 0;
      for (int i = 0; i < kBlock; ++i) s += w[(size_t)r * cols + b * kBlock + i];
      sums[r * nb + b] = (int16_t)s;
    }
  }
}

static bool ensure_expert_file(const std::string& path) {
  struct stat st;
  const off_t want = (off_t)BL.total * TOTAL_EXPERTS;
  if (::stat(path.c_str(), &st) == 0 && st.st_size == want) return true;
  std::printf("generating expert file %s (%.0f MiB)...\n", path.c_str(), want / 1048576.0);
  int fd = ::open(path.c_str(),
                  O_WRONLY | O_CREAT | O_TRUNC
#ifdef O_DIRECT
                      | O_DIRECT
#endif
                  ,
                  0644);
  if (fd < 0) return false;
  uint8_t* blob = (uint8_t*)std::aligned_alloc(4096, BL.total);
  for (int e = 0; e < TOTAL_EXPERTS; ++e) {
    fill_matrix(blob, BL.gate_w, BL.gate_scales, BL.gate_sums, INTER, HIDDEN);
    fill_matrix(blob, BL.down_w, BL.down_scales, BL.down_sums, HIDDEN, INTER);
    if (::pwrite(fd, blob, BL.total, (off_t)e * BL.total) != (ssize_t)BL.total) {
      std::free(blob);
      ::close(fd);
      return false;
    }
  }
  std::free(blob);
  ::close(fd);
  return true;
}

// ---------- synthetic router ----------
using Routes = std::vector<std::vector<std::vector<int>>>;  // [token][layer][topk] local ids

static Routes make_routes(int tokens, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  constexpr int TOPICS = 16;
  // affinity[layer][topic][expert], popularity[layer][expert] (Zipf, permuted)
  std::vector<float> affinity((size_t)LAYERS * TOPICS * EXPERTS);
  for (auto& v : affinity) v = nd(rng);
  std::vector<float> pop((size_t)LAYERS * EXPERTS);
  std::vector<int> perm(EXPERTS);
  for (int l = 0; l < LAYERS; ++l) {
    for (int i = 0; i < EXPERTS; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int rank = 0; rank < EXPERTS; ++rank)
      pop[l * EXPERTS + perm[rank]] = -std::log((float)rank + 1.f);
  }
  Routes routes(tokens, std::vector<std::vector<int>>(LAYERS));
  int topic = 0;
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  std::vector<float> score(EXPERTS);
  std::vector<int> idx(EXPERTS);
  for (int t = 0; t < tokens; ++t) {
    if (uni(rng) > 0.93f) topic = (int)(rng() % TOPICS);  // topic persistence
    for (int l = 0; l < LAYERS; ++l) {
      for (int e = 0; e < EXPERTS; ++e) {
        score[e] = 1.5f * affinity[((size_t)l * TOPICS + topic) * EXPERTS + e] +
                   0.9f * pop[l * EXPERTS + e] + 0.6f * nd(rng);
        idx[e] = e;
      }
      std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(),
                        [&](int a, int b) { return score[a] > score[b]; });
      routes[t][l].assign(idx.begin(), idx.begin() + TOPK);
    }
  }
  return routes;
}

// ---------- GEMV microbenchmark ----------
static void micro_bench(int rows, int cols) {
  QuantizedMatrix m;
  m.rows = rows;
  m.cols = cols;
  m.w.resize((size_t)rows * cols);
  m.scales.assign((size_t)rows * cols / kBlock, 0.01f);
  m.sums.resize((size_t)rows * cols / kBlock);
  for (size_t i = 0; i < m.w.size(); i += 8) {
    uint64_t r = xorshift();
    std::memcpy(m.w.data() + i, &r, 8);
  }
  for (auto& v : m.w) v = (int8_t)std::max(-127, std::min(127, (int)v));
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < cols / kBlock; ++b) {
      int s = 0;
      for (int i = 0; i < kBlock; ++i) s += m.w[(size_t)r * cols + b * kBlock + i];
      m.sums[(size_t)r * cols / kBlock + b] = (int16_t)s;
    }
  std::vector<float> x(cols, 0.25f), y(rows);
  QuantizedActivation qa;
  quantize_activation(x.data(), cols, qa);
  const double bytes = (double)m.w.size() + m.scales.size() * 4 + m.sums.size() * 2;

  std::printf("== GEMV microbenchmark (%dx%d int8, %.1f MiB weights) ==\n", rows, cols,
              bytes / 1048576.0);
  std::printf("%-12s %7s %10s %10s\n", "kernel", "threads", "GB/s", "GOPS");
  for (Kernel k : {Kernel::Scalar, Kernel::AVX2, Kernel::VNNI, Kernel::NEON}) {
    if (k == Kernel::AVX2 && !cpu_has_avx2()) continue;
    if (k == Kernel::VNNI && !cpu_has_vnni()) continue;
    if (k == Kernel::NEON && !cpu_has_neon()) continue;
    for (int threads : {1, 4}) {
#ifdef _OPENMP
      omp_set_num_threads(threads);
#endif
      gemv(m.view(), qa, y.data(), k);  // warmup
      auto t0 = Clock::now();
      int reps = 0;
      double elapsed = 0;
      while (elapsed < 1.0) {
        gemv(m.view(), qa, y.data(), k);
        ++reps;
        elapsed = secs(t0, Clock::now());
      }
      std::printf("%-12s %7d %10.2f %10.1f   (checksum %.3f)\n", kernel_name(k), threads,
                  bytes * reps / elapsed / 1e9,
                  2.0 * rows * cols * reps / elapsed / 1e9, (double)y[0]);
    }
  }
#ifdef _OPENMP
  omp_set_num_threads(4);
#endif
}

// ---------- MoE streaming ----------
struct Result {
  std::string name;
  double seconds = 0;
  int tokens = 0;
  CacheStats stats;
  double checksum = 0;
};

static Result run_moe(const std::string& name, const std::string& path, Kernel kernel,
                      int capacity, bool use_prefetch, int prefetch_k, const Routes& warmup,
                      const Routes& bench_routes) {
  ExpertCache cache(path, BL.total, TOTAL_EXPERTS, capacity, 2);
  MarkovPredictor predictor(LAYERS, EXPERTS);
  if (use_prefetch) {
    for (size_t t = 0; t < warmup.size(); ++t) {
      for (int l = 0; l + 1 < LAYERS; ++l)
        predictor.observe_layer_transition(l, warmup[t][l], warmup[t][l + 1]);
      if (t > 0) predictor.observe_token_transition(0, warmup[t - 1][0], warmup[t][0]);
    }
  }
  std::vector<float> h(HIDDEN, 0.1f), inter(INTER), out(HIDDEN);
  QuantizedActivation qa_h, qa_i;
  double checksum = 0;
  std::vector<int> prev_layer0;

  auto t0 = Clock::now();
  for (size_t t = 0; t < bench_routes.size(); ++t) {
    for (int l = 0; l < LAYERS; ++l) {
      const std::vector<int>& chosen = bench_routes[t][l];
      if (use_prefetch && l + 1 < LAYERS) {
        for (int e : predictor.predict_next_layer(l, chosen, prefetch_k))
          cache.prefetch((l + 1) * EXPERTS + e);
      }
      quantize_activation(h.data(), HIDDEN, qa_h);
      std::fill(out.begin(), out.end(), 0.f);
      std::vector<int> global_ids;
      for (int e : chosen) global_ids.push_back(l * EXPERTS + e);
      std::vector<const uint8_t*> blobs;
      if (capacity > 0) blobs = cache.acquire_many(global_ids);
      for (size_t i = 0; i < chosen.size(); ++i) {
        const uint8_t* blob = capacity > 0 ? blobs[i] : cache.acquire(global_ids[i]);
        gemv(gate_view(blob), qa_h, inter.data(), kernel);
        for (auto& v : inter) v = v / (1.f + std::exp(-v));  // SiLU
        quantize_activation(inter.data(), INTER, qa_i);
        std::vector<float> down_out(HIDDEN);
        gemv(down_view(blob), qa_i, down_out.data(), kernel);
        cache.release(l * EXPERTS + chosen[i]);
        for (int j = 0; j < HIDDEN; ++j) out[j] += down_out[j] / TOPK;
      }
      // residual + RMS normalize to keep activations in a sane range
      double ss = 0;
      for (int j = 0; j < HIDDEN; ++j) {
        h[j] += 0.1f * out[j];
        ss += (double)h[j] * h[j];
      }
      float inv = (float)(1.0 / std::sqrt(ss / HIDDEN + 1e-6));
      for (auto& v : h) v *= inv;
      checksum += h[0];
      if (use_prefetch) {
        if (l + 1 < LAYERS)
          predictor.observe_layer_transition(l, chosen, bench_routes[t][l + 1]);
        if (l == 0) {
          if (!prev_layer0.empty())
            predictor.observe_token_transition(0, prev_layer0, chosen);
          prev_layer0 = chosen;
        }
      }
    }
    if (use_prefetch) {
      for (int e : predictor.predict_next_token(0, bench_routes[t][0], prefetch_k))
        cache.prefetch(e);
    }
  }
  cache.drain_prefetch();
  double elapsed = secs(t0, Clock::now());
  return {name, elapsed, (int)bench_routes.size(), cache.stats(), checksum};
}

int main(int argc, char** argv) {
  std::string path = "experts.bin";
  int tokens = 24, warmup_tokens = 300;
  double capacity_frac = 0.25;
  bool skip_micro = false;
  int prefetch_k = 3;  // precision/waste sweet spot on bandwidth-bound storage
  std::string only;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
    else if (a == "--warmup" && i + 1 < argc) warmup_tokens = std::atoi(argv[++i]);
    else if (a == "--capacity-frac" && i + 1 < argc) capacity_frac = std::atof(argv[++i]);
    else if (a == "--file" && i + 1 < argc) path = argv[++i];
    else if (a == "--skip-micro") skip_micro = true;
    else if (a == "--only" && i + 1 < argc) only = argv[++i];
    else if (a == "--prefetch-k" && i + 1 < argc) prefetch_k = std::atoi(argv[++i]);
  }
  std::printf("fluxcore bench: cpu avx2=%d vnni=%d neon=%d i8mm=%d, %d threads\n", cpu_has_avx2(),
              cpu_has_vnni(), cpu_has_neon(), cpu_has_neon_i8mm(),
#ifdef _OPENMP
              omp_get_max_threads()
#else
              1
#endif
              );
  if (!skip_micro) { micro_bench(4096, 4096); micro_bench(1024, 1024); }
  if (!ensure_expert_file(path)) {
    std::printf("cannot create expert file\n");
    return 1;
  }
  Routes all = make_routes(warmup_tokens + tokens, 42);
  Routes warmup(all.begin(), all.begin() + warmup_tokens);
  Routes bench_routes(all.begin() + warmup_tokens, all.end());
  const int capacity = (int)(TOTAL_EXPERTS * capacity_frac);
  std::printf("\n== MoE streaming: %d layers x %d experts, top-%d, hidden %d, inter %d ==\n",
              LAYERS, EXPERTS, TOPK, HIDDEN, INTER);
  std::printf("expert blob %.0f KiB, total %d experts (%.0f MiB file), cache %d slots "
              "(%.0f%%, %.0f MiB), %d bench tokens\n",
              BL.total / 1024.0, TOTAL_EXPERTS, BL.total * TOTAL_EXPERTS / 1048576.0,
              capacity, capacity_frac * 100, capacity * BL.total / 1048576.0, tokens);

  std::vector<Result> results;
  if (only.empty() || only == "a")
    results.push_back(run_moe("(a) scalar, no cache", path, Kernel::Scalar, 0, false, prefetch_k, warmup, bench_routes));
  if (only.empty() || only == "b")
    results.push_back(run_moe("(b) fast + LRU", path, Kernel::Auto, capacity, false, prefetch_k, warmup, bench_routes));
  if (only.empty() || only == "c")
    results.push_back(run_moe("(c) fast + LRU + prefetch", path, Kernel::Auto, capacity,
                              true, prefetch_k, warmup, bench_routes));

  std::printf("\n%-28s %8s %9s %8s %10s %10s %10s\n", "config", "tok/s", "hit%", "misses",
              "demand MB", "prefetch MB", "total MB");
  for (auto& r : results) {
    std::printf("%-28s %8.2f %8.1f%% %8llu %10.1f %10.1f %10.1f  (checksum %.3f)\n",
                r.name.c_str(), r.tokens / r.seconds, r.stats.hit_rate() * 100,
                (unsigned long long)r.stats.misses, r.stats.demand_bytes / 1e6,
                r.stats.prefetch_bytes / 1e6,
                (r.stats.demand_bytes + r.stats.prefetch_bytes) / 1e6, r.checksum);
    if (r.stats.prefetch_issued)
      std::printf("    prefetch: issued %llu, useful %llu (%.1f%%)\n",
                  (unsigned long long)r.stats.prefetch_issued,
                  (unsigned long long)r.stats.prefetch_useful,
                  100.0 * r.stats.prefetch_useful / r.stats.prefetch_issued);
  }
  return 0;
}
