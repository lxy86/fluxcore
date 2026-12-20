// Kernel microbenchmark: native Q4_K/Q6_K vs R16 repack vs compact
// repack, expert-shaped matrices, 2 threads (OMP_NUM_THREADS).
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fluxcore/gguf.h"

using namespace fluxcore;
using Clock = std::chrono::steady_clock;

static std::vector<uint8_t> make(GgufType t, int rows, int cols,
                                 std::mt19937& rng) {
  int bpr = cols / 256, bb = gguf_block_bytes(t);
  std::vector<uint8_t> d((size_t)rows * bpr * bb);
  for (auto& b : d) b = (uint8_t)rng();
  uint16_t d16 = 0x1c66, dm16 = 0x0c66;
  for (int r = 0; r < rows; ++r)
    for (int b = 0; b < bpr; ++b) {
      uint8_t* s = d.data() + ((size_t)r * bpr + b) * bb;
      if (t == GgufType::Q4_K) {
        std::memcpy(s, &d16, 2);
        std::memcpy(s + 2, &dm16, 2);
        std::memset(s + 4, 0x21, 12);
      } else {
        std::memset(s + 192, 2, 16);
        std::memcpy(s + 208, &d16, 2);
      }
    }
  return d;
}

template <typename F>
static double bench(F&& f, double weights) {
  f();  // warm
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    auto t0 = Clock::now();
    int iters = 0;
    double el = 0;
    while (el < 0.3) {
      f();
      ++iters;
      el = std::chrono::duration<double>(Clock::now() - t0).count();
    }
    best = std::min(best, el / iters);
  }
  return weights / best / 1e9;  // Gweight/s
}

int main() {
  std::mt19937 rng(42);
  struct Shape { GgufType t; int rows, cols; const char* name; };
  Shape shapes[] = {
      {GgufType::Q4_K, 1024, 2048, "Q4_K gate 1024x2048"},
      {GgufType::Q6_K, 2048, 1024, "Q6_K down 2048x1024"},
      {GgufType::Q4_K, 2048, 2048, "Q4_K attn 2048x2048"},
      {GgufType::Q6_K, 50304, 2048, "Q6_K output 50304x2048"},
  };
  for (auto& sh : shapes) {
    auto data = make(sh.t, sh.rows, sh.cols, rng);
    std::vector<float> x(sh.cols), y(sh.rows);
    for (auto& v : x) v = (rng() % 2000 - 1000) / 500.f;
    double w = (double)sh.rows * sh.cols;
    double native = bench(
        [&] { gguf_gemv(sh.t, data.data(), sh.rows, sh.cols, x.data(), y.data()); }, w);
    RepackedMatrix r16;
    gguf_repack(sh.t, data.data(), sh.rows, sh.cols, r16);
    double r16g = bench([&] { gguf_gemv_repacked(r16, x.data(), y.data()); }, w);
    CompactMatrix cm;
    gguf_repack_compact(sh.t, data.data(), sh.rows, sh.cols, cm);
    double comp = bench([&] { gguf_gemv_compact(cm, x.data(), y.data()); }, w);
    std::printf("%-24s native %6.2f  R16 %6.2f (%.2f B/w)  compact %6.2f "
                "Gw/s (%.3f B/w)\n",
                sh.name, native, r16g, r16.bytes() / w, comp, cm.bytes() / w);
  }
  return 0;
}
