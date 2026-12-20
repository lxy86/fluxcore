#pragma once
// Chat prompt construction: ChatML (Qwen instruct) and OLMoE instruct
// templates, hardcoded per architecture.
#include <string>
#include <utility>
#include <vector>

namespace fluxcore {

inline std::string build_chatml(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt = true) {
  std::string out;
  bool has_system = !messages.empty() && messages[0].first == "system";
  if (!has_system)
    out += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
  for (auto& [role, content] : messages) {
    out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
  }
  if (add_generation_prompt) out += "<|im_start|>assistant\n";
  return out;
}

}  // namespace fluxcore

namespace fluxcore {
// OLMoE instruct template: <|endoftext|><|user|>\n... \n<|assistant|>
inline std::string build_olmoe_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt = true) {
  std::string out = "<|endoftext|>";
  for (auto& [role, content] : messages) {
    out += "<|" + role + "|>\n" + content + "\n";
  }
  if (add_generation_prompt) out += "<|assistant|>";
  return out;
}

// Llama-3 instruct template.
inline std::string build_llama3_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt = true) {
  std::string out = "<|begin_of_text|>";
  bool has_system = !messages.empty() && messages[0].first == "system";
  if (!has_system)
    out += "<|start_header_id|>system<|end_header_id|>\n\n"
           "You are a helpful assistant.<|eot_id|>";
  for (auto& [role, content] : messages)
    out += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + content +
           "<|eot_id|>";
  if (add_generation_prompt)
    out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
  return out;
}

inline std::string build_chat_prompt(
    const std::string& arch,
    const std::vector<std::pair<std::string, std::string>>& messages) {
  if (arch == "olmoe") return build_olmoe_chat(messages);
  if (arch == "llama") return build_llama3_chat(messages);
  return build_chatml(messages);
}
}  // namespace fluxcore
