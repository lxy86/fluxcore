// Persistent repack store: roundtrip, fingerprint invalidation,
// truncation/shape validation. Synthetic Q4_K/Q6_K blocks.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

#include "fluxcore/repack_store.h"

using namespace fluxcore;

static int failures = 0;
#define CHECK(cond, msg)                                   \
  do {                                                     \
    if (!(cond)) {                                         \
      std::printf("::error::FAIL: %s\n", msg);                      \
      ++failures;                                          \
    }                                                      \
  } while (0)

// f16 bits for small positive values used as block scales.
static void put_f16(uint8_t* p, uint16_t bits) { std::memcpy(p, &bits, 2); }

static std::vector<uint8_t> make_q4k(int rows, int cols, std::mt19937& rng) {
  int bpr = cols / 256;
  std::vector<uint8_t> d((size_t)rows * bpr * 144);
  for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t)rng();
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < bpr; ++b) {
      uint8_t* blk = d.data() + ((size_t)r * bpr + b) * 144;
      put_f16(blk, 0x1c66);      // d ~= 0.01
      put_f16(blk + 2, 0x0c66);  // dmin ~= 0.001
      std::memset(blk + 4, 0x21, 12);  // modest sub-scales/mins
    }
  return d;
}
static std::vector<uint8_t> make_q6k(int rows, int cols, std::mt19937& rng) {
  int bpr = cols / 256;
  std::vector<uint8_t> d((size_t)rows * bpr * 210);
  for (size_t i = 0; i < d.size(); ++i) d[i] = (uint8_t)rng();
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < bpr; ++b) {
      uint8_t* blk = d.data() + ((size_t)r * bpr + b) * 210;
      std::memset(blk + 192, 2, 16);   // int8 sub-scales
      put_f16(blk + 208, 0x1c66);      // d ~= 0.01
    }
  return d;
}

int main() {
  std::printf("::notice::test_repack_store start\n");
  if (!cpu_has_fast_kernels()) {
    std::printf("skip: no AVX-512 VNNI\n");
    return 0;
  }
  std::mt19937 rng(1234);
  const int R1 = 48, C1 = 512, R2 = 512, C2 = 256;
  auto q4 = make_q4k(R1, C1, rng);
  auto q6 = make_q6k(R2, C2, rng);
  std::vector<RepackStoreInput> inputs = {
      {GgufType::Q4_K, q4.data(), R1, C1},
      {GgufType::Q6_K, q6.data(), R2, C2},
  };

  std::string dir = "/tmp/fluxcore_test_store_" + std::to_string(getpid());
  std::string src = dir + ".gguf";
  std::string store_path = RepackStore::sidecar_path(src);
  {
    FILE* f = std::fopen(src.c_str(), "wb");
    std::vector<uint8_t> blob(100000, 0x5a);
    std::fwrite(blob.data(), 1, blob.size(), f);
    std::fclose(f);
  }

  std::string err;
  RepackStore store;
  CHECK(store.open_or_build(store_path, src, inputs, err), "build sidecar");
  if (!err.empty()) std::printf("  err: %s\n", err.c_str());
  CHECK(store.active() && store.entries() == 2, "store active, 2 entries");
  CHECK(store.stats().built, "first open builds");
  uint64_t expect = 0;
  for (auto& in : inputs)
    expect += (CompactView::bytes_for(in.type, in.rows, in.cols) + 63) &
              ~uint64_t(63);
  // Compact density: <1 B/weight both types.
  CHECK(CompactView::bytes_for(GgufType::Q4_K, 1024, 2048) <
            (size_t)1024 * 2048,
        "compact Q4_K <1 B/weight");
  CHECK(CompactView::bytes_for(GgufType::Q6_K, 2048, 1024) <
            (size_t)2048 * 1024,
        "compact Q6_K <1 B/weight");
  CHECK(store.stats().file_bytes >= expect, "file holds all entries");

  // Roundtrip: view GEMV == in-RAM compact GEMV exactly, ~= native
  // and ~= R16 repacked (same integer dots, float order may differ).
  for (int e = 0; e < 2; ++e) {
    int rows = inputs[e].rows, cols = inputs[e].cols;
    std::vector<float> x(cols), yv(rows), ym(rows), yn(rows);
    for (auto& v : x) v = (rng() % 2000 - 1000) / 500.f;
    CompactMatrix m;
    CHECK(gguf_repack_compact(inputs[e].type, inputs[e].data, rows, cols, m),
          "reference compact repack");
    CHECK(gguf_gemv_compact_view(store.view(e), x.data(), yv.data()),
          "view gemv");
    CHECK(gguf_gemv_compact(m, x.data(), ym.data()), "matrix gemv");
    RepackedMatrix r16;
    std::vector<float> yr(rows);
    CHECK(gguf_repack(inputs[e].type, inputs[e].data, rows, cols, r16) &&
              gguf_gemv_repacked(r16, x.data(), yr.data()),
          "r16 reference gemv");
    double max_r16 = 0, r16_scale = 0;
    for (int r = 0; r < rows; ++r) {
      max_r16 = std::max(max_r16, (double)std::fabs(yv[r] - yr[r]));
      r16_scale = std::max(r16_scale, (double)std::fabs(yr[r]));
    }
    CHECK(max_r16 < 1e-3 * (1.0 + r16_scale), "compact ~= R16 (rel)");
    CHECK(gguf_gemv(inputs[e].type, inputs[e].data, rows, cols, x.data(),
                    yn.data()),
          "native gemv");
    double max_exact = 0, max_native = 0, scale = 0;
    for (int r = 0; r < rows; ++r) {
      max_exact = std::max(max_exact, (double)std::fabs(yv[r] - ym[r]));
      max_native = std::max(max_native, (double)std::fabs(yv[r] - yn[r]));
      scale = std::max(scale, (double)std::fabs(yn[r]));
    }
    CHECK(max_exact == 0.0, "view == matrix bit-exact");
    CHECK(scale > 0 && max_native / scale < 0.01, "view ~= native (<1%)");
  }

  // Reopen: valid fingerprint, no rebuild.
  {
    RepackStore s2;
    CHECK(s2.open(store_path, src, inputs, err), "reopen valid sidecar");
    CHECK(!s2.stats().built, "reopen does not rebuild");
  }
  // Shape mismatch rejected.
  {
    auto bad = inputs;
    bad[0].rows = 32;
    RepackStore s2;
    CHECK(!s2.open(store_path, src, bad, err), "shape mismatch rejected");
  }
  // Source content change (same size) -> fingerprint mismatch.
  {
    FILE* f = std::fopen(src.c_str(), "r+b");
    std::fseek(f, 100, SEEK_SET);
    std::fputc(0xa5, f);
    std::fclose(f);
    RepackStore s2;
    CHECK(!s2.open(store_path, src, inputs, err),
          "fingerprint mismatch rejected");
    // open_or_build rebuilds and is valid again.
    CHECK(s2.open_or_build(store_path, src, inputs, err),
          "rebuild after fingerprint mismatch");
    CHECK(s2.stats().built, "rebuild flagged");
  }
  // v1 (R16) sidecar: version check rejects, open_or_build rebuilds.
  {
    FILE* f = std::fopen(store_path.c_str(), "r+b");
    uint32_t v1 = 1;
    std::fseek(f, 8, SEEK_SET);  // version field after magic
    std::fwrite(&v1, 4, 1, f);
    std::fclose(f);
    RepackStore s2;
    CHECK(!s2.open(store_path, src, inputs, err), "v1 sidecar rejected");
    CHECK(s2.open_or_build(store_path, src, inputs, err),
          "v1 sidecar rebuilt as v2");
    CHECK(s2.stats().built, "v1 rebuild flagged");
  }
  // Truncated sidecar rejected.
  {
    std::string trunc = store_path + ".trunc";
    std::string cmd = "head -c 1000 " + store_path + " > " + trunc;
    CHECK(std::system(cmd.c_str()) == 0, "make truncated copy");
    RepackStore s2;
    CHECK(!s2.open(trunc, src, inputs, err), "truncated sidecar rejected");
    std::remove(trunc.c_str());
  }

  std::remove(src.c_str());
  std::remove(store_path.c_str());
  if (failures == 0) std::printf("all repack_store tests passed\n");
  return failures ? 1 : 0;
}
