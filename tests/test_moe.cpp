// MoE router gating unit tests (synthetic logits).
#include <cmath>
#include <cstdio>
#include <vector>

#include "fluxcore/model.h"
#include "fluxcore/expert_cache.h"
#include <sys/mman.h>
#include <unistd.h>
#include <cstring>
#include "fluxcore/gguf.h"
#include <cstdint>
#include <random>

using namespace fluxcore;

static int failures = 0;
#define CHECK(cond, msg)                                   \
  do {                                                     \
    if (!(cond)) {                                         \
      std::printf("::error::FAIL: %s\n", msg);                      \
      ++failures;                                          \
    }                                                      \
  } while (0)

int main() {
  std::printf("::notice::test_moe start\n");
  // logits: expert 2 highest, then 0, then 3, then 1.
  float logits[4] = {1.f, 0.f, 2.f, 0.5f};
  std::vector<int> ids;
  std::vector<float> w;

  // OLMoE style: softmax, top-2, no renormalization.
  moe_topk(logits, 4, 2, false, ids, w);
  CHECK(ids.size() == 2 && ids[0] == 2 && ids[1] == 0, "top2 order");
  double denom = std::exp(1.0) + std::exp(0.0) + std::exp(2.0) + std::exp(0.5);
  CHECK(std::fabs(w[0] - std::exp(2.0) / denom) < 1e-6, "softmax weight 0");
  CHECK(std::fabs(w[1] - std::exp(1.0) / denom) < 1e-6, "softmax weight 1");
  CHECK(w[0] + w[1] < 0.99, "no renorm: weights sum < 1");

  // Qwen MoE style: renormalize selected weights to sum 1.
  moe_topk(logits, 4, 2, true, ids, w);
  CHECK(std::fabs(w[0] + w[1] - 1.0) < 1e-6, "renorm sums to 1");
  double ratio = std::exp(2.0) / std::exp(1.0);
  CHECK(std::fabs(w[0] / w[1] - ratio) < 1e-5, "renorm keeps ratio");

  // k == n_expert, and k > n_expert clamps.
  moe_topk(logits, 4, 4, true, ids, w);
  CHECK(ids.size() == 4, "k=n");
  moe_topk(logits, 4, 8, false, ids, w);
  CHECK(ids.size() == 4, "k clamps");

  // Uniform logits -> uniform weights.
  float uni[8] = {};
  moe_topk(uni, 8, 8, false, ids, w);
  for (float x : w) CHECK(std::fabs(x - 0.125f) < 1e-6, "uniform softmax");

  // Large logits must not overflow (max subtraction).
  float big[3] = {1000.f, 999.f, -1000.f};
  moe_topk(big, 3, 2, true, ids, w);
  CHECK(ids[0] == 0 && ids[1] == 1, "big logits order");
  CHECK(std::isfinite(w[0]) && std::isfinite(w[1]), "big logits finite");

  // Q4_K / Q6_K GEMV vs dequantize+dot reference (random blocks).
  // Tolerance covers int8 activation quantization in the VNNI path.
  {
    std::mt19937 rng(7);
    const int rows = 8, cols = 512;
    std::vector<float> x(cols), y(rows), wrow(cols);
    std::normal_distribution<float> nd;
    for (auto& v : x) v = nd(rng);
    for (GgufType type : {GgufType::Q4_K, GgufType::Q6_K}) {
      int bb = gguf_block_bytes(type);
      std::vector<uint8_t> data((size_t)rows * (cols / 256) * bb);
      for (auto& byte : data) byte = (uint8_t)(rng() & 0xff);
      // Keep fp16 scales small/sane: d=0.01, dmin=0.005 (Q4_K) / d (Q6_K).
      auto set_f16 = [&](uint8_t* p, float v) {
        // crude fp16 encode for the two test values via bit pattern
        uint16_t h = v == 0.01f ? 0x211f : 0x1d1f;
        p[0] = h & 0xff; p[1] = h >> 8;
      };
      for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 256; ++b) {
          uint8_t* blk = data.data() + ((size_t)r * (cols / 256) + b) * bb;
          if (type == GgufType::Q4_K) { set_f16(blk, 0.01f); set_f16(blk + 2, 0.005f); }
          else set_f16(blk + 208, 0.01f);
        }
      CHECK(gguf_gemv(type, data.data(), rows, cols, x.data(), y.data()),
            "gguf_gemv runs");
      for (int r = 0; r < rows; ++r) {
        CHECK(gguf_dequant_row(type, data.data(), r, cols, wrow.data()),
              "dequant row");
        double ref = 0, wnorm = 0;
        for (int i = 0; i < cols; ++i) { ref += (double)wrow[i] * x[i]; wnorm += (double)wrow[i] * wrow[i]; }
        double tol = 0.05 * std::sqrt(wnorm) + 1e-3;
        if (std::fabs(y[r] - ref) > tol)
          std::printf("  type %d row %d y=%f ref=%f tol=%f\n", (int)type, r,
                      y[r], ref, tol);
        CHECK(std::fabs(y[r] - ref) <= tol, "gguf_gemv matches reference");
      }
    }
  }

  // R16 repack + fused GEMV vs native gguf_gemv (random blocks,
  // rows not a multiple of 16 to cover the tail rowgroup).
  if (cpu_has_fast_kernels()) {
    std::mt19937 rng(11);
    const int rows = 40, cols = 512;
    std::vector<float> x(cols), y(rows), yr(rows), yf(rows);
    std::normal_distribution<float> nd;
    for (auto& v : x) v = nd(rng);
    for (GgufType type : {GgufType::Q4_K, GgufType::Q6_K}) {
      int bb = gguf_block_bytes(type);
      std::vector<uint8_t> data((size_t)rows * (cols / 256) * bb);
      for (auto& byte : data) byte = (uint8_t)(rng() & 0xff);
      for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / 256; ++b) {
          uint8_t* blk = data.data() + ((size_t)r * (cols / 256) + b) * bb;
          uint16_t h = 0x211f;  // ~0.01
          if (type == GgufType::Q4_K) {
            std::memcpy(blk, &h, 2);
            uint16_t hm = 0x1d1f;
            std::memcpy(blk + 2, &hm, 2);
          } else {
            std::memcpy(blk + 208, &h, 2);
          }
        }
      CHECK(gguf_gemv(type, data.data(), rows, cols, x.data(), y.data()),
            "native gemv runs");
      RepackedMatrix m;
      CHECK(gguf_repack(type, data.data(), rows, cols, m), "repack runs");
      CHECK(gguf_gemv_repacked(m, x.data(), yr.data()), "repacked gemv runs");
      // Fused: same matrix twice (native + repacked jobs, shared x),
      // plus a compact-layout job on the same input.
      CompactMatrix cm;
      CHECK(gguf_repack_compact(type, data.data(), rows, cols, cm),
            "compact repack runs");
      std::vector<float> yc(rows);
      CHECK(gguf_gemv_compact(cm, x.data(), yc.data()),
            "compact gemv runs");
      std::vector<GemvJob> jobs = {
          {type, data.data(), nullptr, {}, {}, rows, cols, x.data(),
           yf.data()},
          {type, data.data(), &m, {}, {}, rows, cols, x.data(), yr.data()},
          {type, data.data(), nullptr, {}, cm.view(), rows, cols, x.data(),
           yc.data()}};
      CHECK(gguf_gemv_fused(jobs), "fused gemv runs");
      for (int r = 0; r < rows; ++r) {
        double tol = 0.02 * (1.0 + std::fabs(y[r]));
        if (std::fabs(yr[r] - y[r]) > tol || std::fabs(yf[r] - y[r]) > tol)
          std::printf("  repack type %d row %d y=%f yr=%f yf=%f\n",
                      (int)type, r, y[r], yr[r], yf[r]);
        CHECK(std::fabs(yr[r] - y[r]) <= tol, "repacked matches native");
        CHECK(std::fabs(yf[r] - y[r]) <= tol, "fused matches native");
        CHECK(std::fabs(yc[r] - y[r]) <= tol, "compact matches native");
      }

      // Grouped GEMM vs per-token GEMV of the same layout: exact
      // (bit-identical) for compact, R16 and native, with a shuffled
      // token-index subset spanning multiple tiles (13 tokens).
      {
        const int T = 13;
        std::vector<float> X((size_t)T * cols);
        for (auto& v : X) v = nd(rng);
        std::vector<int> idx = {12, 0, 5, 5, 3, 11, 1, 7, 2, 9, 4, 10, 6};
        std::vector<float> Yc((size_t)T * rows), Yr((size_t)T * rows),
            Yn((size_t)T * rows);
        GemmJob jc, jr, jn;
        jc.compact_view = cm.view();
        jr.repacked_view = m.view();
        jn.type = type; jn.data = data.data();
        for (GemmJob* j : {&jc, &jr, &jn}) {
          j->rows = rows; j->cols = cols; j->X = X.data();
          j->tok_idx = idx.data(); j->T = T; j->x_stride = cols;
          j->y_stride = rows;
        }
        jc.Y = Yc.data(); jr.Y = Yr.data(); jn.Y = Yn.data();
        CHECK(gguf_gemm_fused({jc, jr, jn}), "grouped gemm runs");
        for (int t = 0; t < T; ++t) {
          const float* xt = X.data() + (size_t)idx[t] * cols;
          std::vector<float> ec(rows), er(rows), en(rows);
          gguf_gemv_compact(cm, xt, ec.data());
          gguf_gemv_repacked(m, xt, er.data());
          gguf_gemv(type, data.data(), rows, cols, xt, en.data());
          for (int r = 0; r < rows; ++r) {
            CHECK(Yc[(size_t)t * rows + r] == ec[r],
                  "grouped compact == gemv (exact)");
            CHECK(Yr[(size_t)t * rows + r] == er[r],
                  "grouped R16 == gemv (exact)");
            CHECK(Yn[(size_t)t * rows + r] == en[r],
                  "grouped native == gemv (exact)");
          }
        }
      }
    }
  }

  // Zero-copy residency: LRU hot set bounded by budget, strict mode
  // DONTNEEDs evicted pages (re-fault returns file contents intact).
  {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);  // 16K on Apple Silicon
    uint8_t* mem = (uint8_t*)mmap(nullptr, page * 8, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(mem != MAP_FAILED, "mmap test region");
    std::memset(mem, 0x5a, page * 8);
    auto slices = [&](int i) {
      ExpertSlices sl;
      sl.ptr[0] = mem + i * page; sl.bytes[0] = page;
      return sl;
    };
    ExpertResidency soft(page * 2, false);
    soft.access_many({0, 1}, {slices(0), slices(1)});
    soft.access_many({0, 2}, {slices(0), slices(2)});  // 1 evicted (LRU)
    CHECK(soft.is_hot(0) && soft.is_hot(2) && !soft.is_hot(1),
          "residency LRU eviction");
    CHECK(soft.hot_bytes() <= page * 2, "residency budget bound");
    auto st = soft.stats();
    CHECK(st.demand_accesses == 4 && st.hits == 1 && st.misses == 3,
          "residency stats");
    soft.prefetch(3, slices(3));
    soft.access_many({3}, {slices(3)});
    CHECK(soft.stats().prefetch_useful == 1, "prefetch useful counted");
    ExpertResidency strict(page, true);
    strict.access_many({4}, {slices(4)});
    strict.access_many({5}, {slices(5)});  // evicts 4 with DONTNEED
    CHECK(!strict.is_hot(4) && strict.is_hot(5), "strict eviction");
#if defined(__linux__)
    // Linux MADV_DONTNEED drops anonymous pages immediately. Darwin's
    // is advisory only (pages may stay resident with contents intact),
    // so strict mode there is a hint, not a hard budget -- the LRU
    // bookkeeping above is what we can assert portably.
    CHECK(mem[4 * page] == 0, "strict DONTNEED drops anon page");
#endif
    munmap(mem, page * 8);
  }

  if (failures == 0) std::printf("test_moe: all passed\n");
  return failures ? 1 : 0;
}
