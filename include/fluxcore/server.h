#pragma once
// OpenAI-compatible HTTP API server: POST /v1/chat/completions
// (JSON + SSE streaming), GET /v1/models, GET /health.
// POSIX sockets + one thread per connection; generation is serialized
// with a mutex (single model instance, CPU inference).
#include <string>

#include "fluxcore/model.h"

namespace fluxcore {

struct ServeOptions {
  // Speculative decoding for every request: greedy requests stay
  // token-identical to plain decoding, sampled requests (temperature
  // > 0, with per-request top_p/top_k/seed) use rejection sampling
  // with the exact target distribution. draft_model is non-owning
  // and must pass Model::check_draft() against the target.
  bool speculative = false;
  int spec_draft_len = 4;
  int spec_ngram = 3;
  Model* draft_model = nullptr;
};

// Blocks serving until killed. Returns false with err on bind failure.
bool serve(Model& model, const std::string& host, int port, std::string& err,
           const ServeOptions& opts = ServeOptions{});

}  // namespace fluxcore
