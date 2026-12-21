#include "fluxcore/tokenizer.h"

#include <algorithm>
#include <climits>

namespace fluxcore {
namespace {

// GPT-2 bytes-to-unicode table.
struct ByteMap {
  uint32_t byte_to_cp[256];
  std::unordered_map<uint32_t, int> cp_to_byte;
  ByteMap() {
    std::vector<int> bs;
    for (int i = '!'; i <= '~'; ++i) bs.push_back(i);
    for (int i = 0xA1; i <= 0xAC; ++i) bs.push_back(i);
    for (int i = 0xAE; i <= 0xFF; ++i) bs.push_back(i);
    bool in[256] = {};
    for (int b : bs) in[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      uint32_t cp = in[b] ? (uint32_t)b : (uint32_t)(256 + n++);
      byte_to_cp[b] = cp;
      cp_to_byte[cp] = b;
    }
  }
};
const ByteMap& byte_map() { static ByteMap m; return m; }

void append_utf8(std::string& s, uint32_t cp) {
  if (cp < 0x80) s += (char)cp;
  else if (cp < 0x800) { s += (char)(0xC0 | cp >> 6); s += (char)(0x80 | (cp & 63)); }
  else if (cp < 0x10000) {
    s += (char)(0xE0 | cp >> 12); s += (char)(0x80 | ((cp >> 6) & 63));
    s += (char)(0x80 | (cp & 63));
  } else {
    s += (char)(0xF0 | cp >> 18); s += (char)(0x80 | ((cp >> 12) & 63));
    s += (char)(0x80 | ((cp >> 6) & 63)); s += (char)(0x80 | (cp & 63));
  }
}

// Decode UTF-8 into codepoints; invalid bytes become their byte value.
std::vector<uint32_t> utf8_decode(const std::string& s) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < s.size();) {
    uint8_t c = s[i];
    int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + len > s.size()) len = 1;
    uint32_t cp = len == 1 ? c : c & (0x7f >> len);
    bool bad = false;
    for (int j = 1; j < len; ++j) {
      uint8_t cc = s[i + j];
      if ((cc >> 6) != 2) { bad = true; break; }
      cp = (cp << 6) | (cc & 63);
    }
    if (bad) { out.push_back(c); i += 1; }
    else { out.push_back(cp); i += len; }
  }
  return out;
}

bool is_letter(uint32_t cp) {
  if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
  if (cp < 0x80) return false;
  // Broad approximation of \p{L}: most non-ASCII blocks except punctuation/
  // symbol ranges. Good enough for CJK + accented Latin pre-tokenization.
  if (cp >= 0x2000 && cp <= 0x2BFF) return false;  // punctuation/symbols
  if (cp >= 0x3000 && cp <= 0x303F) return false;  // CJK punctuation
  if (cp >= 0xFF00 && cp <= 0xFF65) return false;  // fullwidth forms
  return true;
}
bool is_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }
bool is_space(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0b || cp == 0x0c;
}

// Pre-tokenizer patterns, hand-rolled. mode 0 = Qwen2:
// (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
// | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// mode 1 = llama-bpe (digits grouped 1-3). mode 2 = GPT-4o/o200k
// (llama.cpp "inkling2" for Muse Glimmer): case-split words
// [^\r\n\p{L}\p{N}]?([\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*
// [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ | [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+
// [\p{Ll}\p{Lm}\p{Lo}\p{M}]*) + optional contraction, \p{N}{1,3},
// ?[^\s\p{L}\p{N}]+[\r\n/]*, whitespace as above. Case classes are
// ASCII-exact; non-ASCII letters count as both upper and lower
// (\p{Lo}/\p{Lm}/\p{M} behaviour), matching CJK text.
std::vector<std::string> pretokenize(const std::string& text, int mode = 0) {
  const bool llama_bpe = mode == 1;
  const bool gpt4o = mode == 2;
  auto cps = utf8_decode(text);
  // byte offsets per codepoint
  std::vector<size_t> off(cps.size() + 1, 0);
  for (size_t i = 0; i < cps.size(); ++i) {
    uint32_t cp = cps[i];
    off[i + 1] = off[i] + (cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4);
  }
  // If input had invalid UTF-8, offsets may drift; fall back to whole text.
  if (off.back() != text.size()) return {text};
  auto slice = [&](size_t a, size_t b) { return text.substr(off[a], off[b] - off[a]); };
  std::vector<std::string> out;
  size_t i = 0, n = cps.size();
  auto lower = [](uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
  while (i < n) {
    // contractions
    if (cps[i] == '\'' && i + 1 < n) {
      uint32_t a = lower(cps[i + 1]);
      size_t len = 0;
      if (a == 's' || a == 't' || a == 'm' || a == 'd') len = 2;
      else if (i + 2 < n) {
        uint32_t b = lower(cps[i + 2]);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) len = 3;
      }
      if (len) { out.push_back(slice(i, i + len)); i += len; continue; }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+  (gpt4o: case-split, see header)
    {
      size_t j = i;
      if (!is_letter(cps[j]) && !is_digit(cps[j]) && cps[j] != '\r' && cps[j] != '\n' &&
          j + 1 < n && is_letter(cps[j + 1]))
        ++j;
      if (is_letter(cps[j])) {
        if (!gpt4o) {
          while (j < n && is_letter(cps[j])) ++j;
        } else {
          auto is_upper = [](uint32_t c) {
            return (c >= 'A' && c <= 'Z') || (c >= 0x80 && is_letter(c));
          };
          auto is_lower = [](uint32_t c) {
            return (c >= 'a' && c <= 'z') || (c >= 0x80 && is_letter(c));
          };
          // Alt 1: upper* lower+ ; alt 2: upper+ lower*. Regex order
          // tries alt 1 first (greedy upper*, backtrack for lower+).
          size_t k = j;
          while (k < n && is_upper(cps[k])) ++k;
          size_t m = k;
          while (m < n && is_lower(cps[m]) && !(cps[m] >= 'A' && cps[m] <= 'Z')) ++m;
          if (m > k) {
            j = m;  // alt 1 matched (upper* may be empty)
          } else {
            // No lowercase tail: alt 2, upper+ (k > j here since the
            // first letter is not lowercase-class).
            j = k;
          }
          // Optional contraction suffix: (?i:'s|'t|'re|'ve|'m|'ll|'d)
          if (j + 1 < n && cps[j] == '\'') {
            uint32_t a = lower(cps[j + 1]);
            size_t len = 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') len = 2;
            else if (j + 2 < n) {
              uint32_t b = lower(cps[j + 2]);
              if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
                  (a == 'l' && b == 'l')) len = 3;
            }
            j += len;
          }
        }
        out.push_back(slice(i, j)); i = j; continue;
      }
    }
    // \p{N} single digit (Qwen) or \p{N}{1,3} (llama-bpe)
    if (is_digit(cps[i])) {
      size_t j = i + 1;
      if (llama_bpe || gpt4o) while (j < n && j - i < 3 && is_digit(cps[j])) ++j;
      out.push_back(slice(i, j)); i = j; continue;
    }
    // ?[^\s\p{L}\p{N}]+[\r\n]*
    {
      size_t j = i;
      if (cps[j] == ' ' && j + 1 < n && !is_space(cps[j + 1]) &&
          !is_letter(cps[j + 1]) && !is_digit(cps[j + 1]))
        ++j;
      if (!is_space(cps[j]) && !is_letter(cps[j]) && !is_digit(cps[j])) {
        while (j < n && !is_space(cps[j]) && !is_letter(cps[j]) && !is_digit(cps[j])) ++j;
        while (j < n && (cps[j] == '\r' || cps[j] == '\n' ||
                         (gpt4o && cps[j] == '/'))) ++j;
        out.push_back(slice(i, j)); i = j; continue;
      }
    }
    // whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (is_space(cps[i])) {
      size_t j = i;
      while (j < n && is_space(cps[j])) ++j;
      // If followed by non-space, leave the last space to attach to next word
      // (the \s+(?!\S) alternative), unless the run contains a newline at end.
      if (j < n && j - i > 1 && cps[j - 1] == ' ') {
        out.push_back(slice(i, j - 1));
        i = j - 1;
      } else {
        out.push_back(slice(i, j));
        i = j;
      }
      continue;
    }
    out.push_back(slice(i, i + 1));
    ++i;
  }
  return out;
}
}  // namespace

bool Tokenizer::load(const GgufFile& gguf, std::string& err) {
  auto& meta = gguf.meta();
  auto it = meta.find("tokenizer.ggml.tokens");
  if (it == meta.end() || it->second.kind != GgufValue::Array) {
    err = "GGUF missing tokenizer.ggml.tokens";
    return false;
  }
  tokens_.reserve(it->second.arr.size());
  for (auto& v : it->second.arr) tokens_.push_back(v.s);
  id_of_.reserve(tokens_.size() * 2);
  for (int i = 0; i < (int)tokens_.size(); ++i) id_of_[tokens_[i]] = i;

  auto im = meta.find("tokenizer.ggml.merges");
  if (im != meta.end() && im->second.kind == GgufValue::Array) {
    merge_rank_.reserve(im->second.arr.size() * 2);
    int rank = 0;
    for (auto& v : im->second.arr) {
      size_t sp = v.s.find(' ');
      if (sp == std::string::npos) continue;
      merge_rank_[v.s.substr(0, sp) + "\x01" + v.s.substr(sp + 1)] = rank++;
    }
  }
  auto ity = meta.find("tokenizer.ggml.token_type");
  if (ity != meta.end() && ity->second.kind == GgufValue::Array) {
    for (size_t i = 0; i < ity->second.arr.size() && i < tokens_.size(); ++i) {
      if (ity->second.arr[i].i == 3) specials_.push_back({tokens_[i], (int)i});
    }
    std::sort(specials_.begin(), specials_.end(),
              [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
  }
  {
    std::string pre = gguf.meta_string("tokenizer.ggml.pre");
    // llama.cpp maps inkling2 -> GPT-4o pre-tokenizer + ignore_merges.
    pre_mode_ = pre == "llama-bpe" ? 1
                : (pre == "inkling2" || pre == "gpt-4o") ? 2 : 0;
  }
  bos_ = (int)gguf.meta_int("tokenizer.ggml.bos_token_id", -1);
  add_bos_ = gguf.meta_int("tokenizer.ggml.add_bos_token", 0) != 0;
  eos_ = (int)gguf.meta_int("tokenizer.ggml.eos_token_id", -1);
  return true;
}

std::vector<int> Tokenizer::encode(const std::string& text,
                                   bool add_special) const {
  std::vector<int> out;
  size_t pos = 0;
  auto encode_plain = [&](const std::string& chunk) {
    for (auto& piece : pretokenize(chunk, pre_mode_)) {
      // ignore_merges (inkling2): a whole pre-token that is itself a
      // vocab token is emitted as one symbol, skipping BPE merges.
      if (pre_mode_ == 2) {
        std::string mapped;
        for (uint8_t b : piece) append_utf8(mapped, byte_map().byte_to_cp[b]);
        auto wit = id_of_.find(mapped);
        if (wit != id_of_.end()) { out.push_back(wit->second); continue; }
      }
      // bytes -> unicode-mapped symbols
      std::vector<std::string> syms;
      for (uint8_t b : piece) {
        std::string s;
        append_utf8(s, byte_map().byte_to_cp[b]);
        syms.push_back(std::move(s));
      }
      // BPE merges by rank
      while (syms.size() > 1) {
        int best_rank = INT_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
          auto it = merge_rank_.find(syms[i] + "\x01" + syms[i + 1]);
          if (it != merge_rank_.end() && it->second < best_rank) {
            best_rank = it->second; best_i = i;
          }
        }
        if (best_rank == INT_MAX) break;
        std::vector<std::string> next;
        for (size_t i = 0; i < syms.size();) {
          if (i + 1 < syms.size()) {
            auto it = merge_rank_.find(syms[i] + "\x01" + syms[i + 1]);
            if (it != merge_rank_.end() && it->second == best_rank) {
              next.push_back(syms[i] + syms[i + 1]);
              i += 2;
              continue;
            }
          }
          next.push_back(syms[i]);
          ++i;
        }
        syms = std::move(next);
      }
      for (auto& s : syms) {
        auto it = id_of_.find(s);
        if (it != id_of_.end()) out.push_back(it->second);
        // Unknown symbol: byte-level vocab should cover all bytes; skip.
      }
    }
  };
  while (pos < text.size()) {
    size_t best_pos = std::string::npos;
    int best_id = -1;
    size_t best_len = 0;
    for (auto& [lit, id] : specials_) {
      size_t p = text.find(lit, pos);
      if (p != std::string::npos &&
          (best_pos == std::string::npos || p < best_pos ||
           (p == best_pos && lit.size() > best_len))) {
        best_pos = p; best_id = id; best_len = lit.size();
      }
    }
    if (best_pos == std::string::npos) {
      encode_plain(text.substr(pos));
      break;
    }
    if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos));
    out.push_back(best_id);
    pos = best_pos + best_len;
  }
  if (add_special && add_bos_ && bos_ >= 0 &&
      (out.empty() || out[0] != bos_))
    out.insert(out.begin(), bos_);
  return out;
}

std::string Tokenizer::decode_one(int id) const {
  if (id < 0 || id >= (int)tokens_.size()) return {};
  const std::string& t = tokens_[id];
  // Special tokens decode to their literal text.
  for (auto& [lit, sid] : specials_) if (sid == id) return lit;
  std::string out;
  for (uint32_t cp : utf8_decode(t)) {
    auto it = byte_map().cp_to_byte.find(cp);
    if (it != byte_map().cp_to_byte.end()) out += (char)it->second;
    else append_utf8(out, cp);
  }
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) out += decode_one(id);
  return out;
}

}  // namespace fluxcore
