#pragma once
// Built-in model registry for `fluxcore pull <name>` / `fluxcore list`.
// URLs are Hugging Face resolve links; sha256 is the LFS object id
// (X-Linked-ETag), verified after download.
#include <string>
#include <vector>

namespace fluxcore {

struct RegistryModel {
  const char* name;       // short name for pull/run
  const char* file;       // local filename in the model dir
  const char* url;        // HF resolve URL
  const char* sha256;     // expected LFS sha256
  long long size;         // bytes
  const char* desc;
};

inline const std::vector<RegistryModel>& model_registry() {
  static const std::vector<RegistryModel> reg = {
      {"qwen2.5-0.5b", "qwen2.5-0.5b-instruct-q8_0.gguf",
       "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/"
       "qwen2.5-0.5b-instruct-q8_0.gguf",
       "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
       675710816LL, "Qwen2.5-0.5B-Instruct Q8_0 (dense, 0.63 GiB)"},
      {"llama3.2-1b", "llama-3.2-1b-instruct-q8_0.gguf",
       "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/"
       "main/Llama-3.2-1B-Instruct-Q8_0.gguf",
       "432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3",
       1321083008LL, "Llama-3.2-1B-Instruct Q8_0 (dense, 1.23 GiB)"},
      {"olmoe-1b-7b", "olmoe-1b-7b-instruct-q4_k_m.gguf",
       "https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/"
       "resolve/main/olmoe-1b-7b-0924-instruct-q4_k_m.gguf",
       "8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f",
       4213512672LL, "OLMoE-1B-7B-Instruct Q4_K_M (MoE 64x top-8, 3.92 GiB)"},
      {"muse-glimmer-1.5-30b", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
       "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/"
       "resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
       "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
       15686273440LL,
       "Muse Glimmer 1.5 30B INT4 Q4_K (dense, text only, 14.61 GiB)"},
      {"qwen3-30b-a3b", "qwen3-30b-a3b-q4_k_m.gguf",
       "https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/"
       "Qwen3-30B-A3B-Q4_K_M.gguf",
       "0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5",
       18556685824LL, "Qwen3-30B-A3B Q4_K_M (MoE 128x top-8, 17.3 GiB)"},
  };
  return reg;
}

inline const RegistryModel* registry_find(const std::string& name) {
  for (auto& m : model_registry())
    if (name == m.name) return &m;
  return nullptr;
}

}  // namespace fluxcore
