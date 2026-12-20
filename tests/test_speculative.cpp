// Speculative decoding:
//  1. prompt_lookup_draft unit cases (match length, recency, caps).
//  2. Rejection sampling on synthetic distributions: the empirical
//     output distribution of speculative_sample_one must match the
//     target p (general q, q with smaller support than p, and the
//     point-mass q = delta_x prompt-lookup degeneration), p(x) = 0
//     must always reject, and the residual sampler's support must be
//     exactly {x : p(x) > q(x)}. Fixed seeds; N = 200k gives a
//     standard error <= 0.0012 per bin, so the 0.01 tolerance is
//     ~9 sigma -- a failure means a bug, not noise.
//  3. sampling_distribution parameter order (temperature, top-k,
//     top-p) on synthetic logits.
//  4. If a model path is given as argv[1]: greedy speculative output
//     must be token-identical to plain greedy, and temperature-0.7
//     speculative output must be reproducible under a fixed seed,
//     for prompt-lookup and (if argv[2] is a draft model path)
//     draft-model drafting. ctest runs without a model, so part 4
//     is opt-in.
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "fluxcore/model.h"

using namespace fluxcore;

static int failures = 0;
#define CHECK(cond, ...)                                   \
  do {                                                     \
    if (!(cond)) {                                         \
      std::printf("::error::FAIL %s:%d: ", __FILE__, __LINE__);     \
      std::printf(__VA_ARGS__);                            \
      std::printf("\n");                                   \
      failures++;                                          \
    }                                                      \
  } while (0)

static void check_draft(std::vector<int> hist, int k, int ngram,
                        std::vector<int> want, const char* name) {
  auto got = prompt_lookup_draft(hist, k, ngram);
  CHECK(got == want, "%s: got %zu tokens, want %zu", name, got.size(),
        want.size());
}

static SamplingDist dist_of(std::vector<std::pair<int, double>> probs) {
  SamplingDist d;
  d.probs = std::move(probs);
  return d;
}

// Empirical distribution of speculative_sample_one(p, q) over N draws
// must match p bin by bin (including bins q never proposes, which
// only the residual can produce, and zero-probability bins).
static void check_empirical(const SamplingDist& p, const SamplingDist& q,
                            const char* name) {
  const int N = 200000;
  uint64_t rng = 1234567;
  std::map<int, int> counts;
  for (int i = 0; i < N; ++i) counts[speculative_sample_one(p, q, rng)]++;
  for (auto& kv : counts) {
    double emp = (double)kv.second / N;
    double want = p.prob_of(kv.first);
    CHECK(std::fabs(emp - want) < 0.01,
          "%s: token %d empirical %.4f, target %.4f", name, kv.first, emp,
          want);
  }
  for (auto& pr : p.probs)
    CHECK(counts.count(pr.first) > 0, "%s: token %d never sampled", name,
          pr.first);
}

int main(int argc, char** argv) {
  std::printf("::notice::test_speculative start\n");
  // Periodic history: suffix "1 2 3" occurred before, followed by 4 5.
  check_draft({1, 2, 3, 4, 5, 1, 2, 3}, 4, 3, {4, 5, 1, 2}, "periodic");
  // Draft length cap.
  check_draft({1, 2, 3, 4, 5, 6, 7, 1, 2, 3}, 2, 3, {4, 5}, "cap");
  // Longest match wins over a more recent shorter one: suffix "9 1 2 3"
  // occurred at index 0 followed by 8; the later "1 2 3" is followed by 7.
  check_draft({9, 1, 2, 3, 8, 5, 1, 2, 3, 7, 9, 1, 2, 3}, 1, 3, {8},
              "longest");
  // No match at min_ngram.
  check_draft({1, 2, 3, 4, 5}, 4, 3, {}, "no-match");
  // Too-short history / zero draft length.
  check_draft({1, 2}, 4, 3, {}, "short");
  check_draft({1, 2, 3, 4, 1, 2, 3}, 0, 3, {}, "zero-k");
  // min_ngram=1: last token's previous occurrence.
  check_draft({7, 8, 9, 7}, 2, 1, {8, 9}, "ngram1");

  // --- Rejection sampling: empirical distribution == target ---
  // General q, same support, quite different shape.
  check_empirical(dist_of({{0, 0.5}, {1, 0.3}, {2, 0.15}, {3, 0.05}}),
                  dist_of({{0, 0.1}, {1, 0.2}, {2, 0.3}, {3, 0.4}}),
                  "general-q");
  // q support strictly inside p support (top-k/top-p mismatch):
  // token 2 has q(2) = 0 and can only arrive via the residual.
  check_empirical(dist_of({{0, 0.4}, {1, 0.4}, {2, 0.2}}),
                  dist_of({{0, 0.5}, {1, 0.5}}), "q-smaller-support");
  // q support strictly outside p support: token 2 has p(2) = 0 and
  // must always be rejected; it must never appear in the output.
  check_empirical(dist_of({{0, 0.6}, {1, 0.4}}),
                  dist_of({{0, 0.3}, {1, 0.3}, {2, 0.4}}),
                  "q-larger-support");
  // Point-mass q (prompt-lookup): accept x with prob p(x), residual
  // norm(max(0, p - delta_x)); output must still be exactly p.
  check_empirical(dist_of({{0, 0.5}, {1, 0.3}, {2, 0.15}, {3, 0.05}}),
                  dist_of({{1, 1.0}}), "point-mass-q");
  // Point-mass q on a token outside p's support: always reject,
  // residual is p itself.
  check_empirical(dist_of({{0, 0.6}, {1, 0.4}}), dist_of({{2, 1.0}}),
                  "point-mass-outside-support");
  // q == p: acceptance is certain, output is q == p.
  check_empirical(dist_of({{0, 0.7}, {1, 0.3}}),
                  dist_of({{0, 0.7}, {1, 0.3}}), "q-equals-p");

  // --- Acceptance edge cases ---
  {
    uint64_t rng = 99;
    for (int i = 0; i < 10000; ++i)
      CHECK(!speculative_accept(0.0, 0.5, rng), "p(x)=0 must reject");
    for (int i = 0; i < 10000; ++i) {
      CHECK(speculative_accept(0.5, 0.5, rng), "p(x)=q(x) must accept");
      CHECK(speculative_accept(0.9, 0.1, rng), "p(x)>q(x) must accept");
      CHECK(speculative_accept(1.0, 1.0, rng), "point mass hit accepts");
    }
    // Acceptance frequency at p/q = 0.25.
    int acc = 0;
    const int N = 100000;
    for (int i = 0; i < N; ++i)
      if (speculative_accept(0.1, 0.4, rng)) acc++;
    CHECK(std::fabs((double)acc / N - 0.25) < 0.01,
          "accept rate %.4f, want 0.25", (double)acc / N);
  }

  // --- Residual support is exactly {x : p(x) > q(x)} ---
  {
    // residual = norm(max(0, [-0.4, 0.4])) = delta_1.
    auto p = dist_of({{0, 0.5}, {1, 0.5}});
    auto q = dist_of({{0, 0.9}, {1, 0.1}});
    uint64_t rng = 7;
    for (int i = 0; i < 1000; ++i)
      CHECK(speculative_residual_sample(p, q, rng) == 1,
            "residual support must be {1}");
    // p == q: normalizer 0, guard falls back to p's support.
    for (int i = 0; i < 1000; ++i) {
      int x = speculative_residual_sample(p, p, rng);
      CHECK(x == 0 || x == 1, "residual fallback outside support: %d", x);
    }
  }

  // --- sampling_distribution: temperature / top-k / top-p order ---
  {
    // logits {2, 0} at T=2 -> softmax{1, 0}.
    float logits[2] = {2.f, 0.f};
    GenParams gp;
    gp.temperature = 2.f;
    gp.top_p = 1.f;
    auto d = sampling_distribution(logits, 2, gp);
    CHECK(d.probs.size() == 2, "dist size %zu", d.probs.size());
    CHECK(std::fabs(d.prob_of(0) - 0.7310586) < 1e-6, "p(0)=%.7f",
          d.prob_of(0));
    // Greedy is the argmax point mass.
    gp.temperature = 0.f;
    d = sampling_distribution(logits, 2, gp);
    CHECK(d.probs.size() == 1 && d.prob_of(0) == 1.0, "greedy dist");
    // Top-k truncates before top-p: logits {3,2,1,0}, T=1, top_k=2
    // keeps {0,1} renormalized; top_p then sees only that mass.
    float l4[4] = {3.f, 2.f, 1.f, 0.f};
    gp.temperature = 1.f;
    gp.top_k = 2;
    gp.top_p = 0.9f;  // cum after token0 = e/(e+1) = 0.731 < 0.9
    d = sampling_distribution(l4, 4, gp);
    CHECK(d.probs.size() == 2 && d.prob_of(2) == 0.0 && d.prob_of(3) == 0.0,
          "top-k support");
    CHECK(std::fabs(d.prob_of(0) - 0.7310586) < 1e-6, "top-k p(0)=%.7f",
          d.prob_of(0));
    // Top-p alone: cum {0.644, 0.881, 0.968, 1} -> top_p=0.9 keeps 3.
    gp.top_k = 0;
    d = sampling_distribution(l4, 4, gp);
    CHECK(d.probs.size() == 3 && d.prob_of(3) == 0.0, "top-p support %zu",
          d.probs.size());
    double sum = 0;
    for (auto& pr : d.probs) sum += pr.second;
    CHECK(std::fabs(sum - 1.0) < 1e-12, "dist sums to %.15f", sum);
  }

  if (argc > 1) {
    Model model;
    std::string err;
    if (!model.load(argv[1], err)) {
      std::printf("::error::FAIL load %s: %s\n", argv[1], err.c_str());
      return 1;
    }
    Model draft;
    bool have_draft = false;
    if (argc > 2) {
      if (!draft.load(argv[2], err) || !model.check_draft(draft, err)) {
        std::printf("::error::FAIL draft %s: %s\n", argv[2], err.c_str());
        return 1;
      }
      have_draft = true;
    }
    const std::vector<std::string> prompts = {
        "Explain why the sky is blue.",
        "alpha, beta, gamma, delta, alpha, beta, gamma, delta, alpha, beta,",
    };
    for (const auto& text : prompts) {
      auto ids = model.tokenizer().encode(text);
      GenParams plain;
      plain.max_tokens = 48;
      plain.temperature = 0.f;
      GenResult want = model.generate(ids, plain);
      for (int mode = 0; mode < (have_draft ? 2 : 1); ++mode) {
        GenParams spec = plain;
        spec.speculative = true;
        spec.spec_draft_len = 4;
        if (mode == 1) spec.draft_model = &draft;
        GenResult got = model.generate(ids, spec);
        CHECK(got.output_ids == want.output_ids,
              "speculative (%s) output differs from plain greedy (%zu vs %zu "
              "tokens)",
              mode ? "draft-model" : "prompt-lookup", got.output_ids.size(),
              want.output_ids.size());
        std::printf("%s mode=%s rounds=%d accepted=%d/%d\n", text.c_str(),
                    mode ? "draft" : "lookup", got.spec_rounds,
                    got.spec_accepted, got.spec_drafted);
        // Temperature 0.7: speculative path must run (not fall back),
        // generate, and be reproducible under a fixed seed.
        GenParams hot = spec;
        hot.temperature = 0.7f;
        hot.top_p = 0.9f;
        hot.seed = 42;
        GenResult h1 = model.generate(ids, hot);
        GenResult h2 = model.generate(ids, hot);
        CHECK(h1.spec_rounds > 0, "temp 0.7 speculative fell back (%s)",
              mode ? "draft" : "lookup");
        CHECK(!h1.output_ids.empty(), "temp 0.7 speculative empty output");
        CHECK(h1.output_ids == h2.output_ids,
              "temp 0.7 speculative not reproducible under fixed seed");
        std::printf("%s mode=%s temp0.7 rounds=%d accepted=%d/%d "
                    "out=%zu tok\n",
                    text.c_str(), mode ? "draft" : "lookup", h1.spec_rounds,
                    h1.spec_accepted, h1.spec_drafted, h1.output_ids.size());
      }
    }
  }
  std::printf(failures ? "::error::%d FAILURES\n" : "all speculative tests passed\n",
              failures);
  return failures ? 1 : 0;
}
