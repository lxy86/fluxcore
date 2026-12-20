#pragma once
// GPT-2-style byte-level BPE tokenizer driven by GGUF vocab/merges
// (tokenizer.ggml.*), as used by Qwen2/Qwen3. Special tokens
// (token_type == 3) are matched literally before BPE.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "fluxcore/gguf.h"

namespace fluxcore {

class Tokenizer {
 public:
  bool load(const GgufFile& gguf, std::string& err);
  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;
  std::string decode_one(int id) const;  // raw bytes for one token
  int vocab_size() const { return (int)tokens_.size(); }
  int bos_id() const { return bos_; }
  int eos_id() const { return eos_; }
  const std::string& token_str(int id) const { return tokens_[id]; }

 private:
  std::vector<std::string> tokens_;            // unicode-mapped forms
  std::unordered_map<std::string, int> id_of_;
  std::unordered_map<std::string, int> merge_rank_;  // "A\x01B" -> rank
  std::vector<std::pair<std::string, int>> specials_;  // literal -> id, longest first
  int bos_ = -1, eos_ = -1;
  bool llama_bpe_ = false;  // digit runs grouped 1-3 (llama-bpe pre-tokenizer)
};

}  // namespace fluxcore
