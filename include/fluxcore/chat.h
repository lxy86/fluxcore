#pragma once
// Chat prompt construction: ChatML (Qwen instruct) and OLMoE instruct
// templates, hardcoded per architecture.
#include <ctime>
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

// Muse Glimmer chat format, rendered from the GGUF-embedded Jinja
// template with default arguments (no tools): BOS, then a system
// turn whose parts are joined by blank lines -- identity, knowledge
// cutoff 2026-02-28, current date, caller system instructions if
// any, "Reasoning strength: 512." (default reasoning_effort xhigh),
// and the valid-recipients block -- then <|start|>role<|message|>
// content<|eot|> turns (user content escapes "<|"), and generation
// prompt "<|start|>assistant"; the model emits its own
// " to=self/to=user<|message|>".
inline std::string build_glimmer_chat(
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt = true) {
  auto escape = [](std::string c) {
    // Template esc(): "<|" -> "< |", "<image>" -> "< image>", etc.
    for (auto [from, to] : {std::pair{"<|", "< |"},
                            {"<image>", "< image>"},
                            {"<video>", "< video>"}})
      for (size_t p = 0; (p = c.find(from, p)) != std::string::npos;)
        c.replace(p, std::string(from).size(), to), p += std::string(to).size();
    return c;
  };
  std::string out = "<|begin_of_text|>";
  size_t first = 0;
  std::string instructions;
  if (!messages.empty() &&
      (messages[0].first == "system" || messages[0].first == "developer")) {
    instructions = messages[0].second;
    first = 1;
  }
  char date[16] = "";
  {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_r(&t, &tm);
    std::strftime(date, sizeof(date), "%Y-%m-%d", &tm);
  }
  std::string sys =
      "You are an open source large language model trained by Meta "
      "Superintelligence Labs\n\n"
      "Knowledge cutoff: 2026-02-28.\n\n"
      "Current date: " +
      std::string(date) + ".";
  if (!instructions.empty()) sys += "\n\n" + instructions;
  sys +=
      "\n\nReasoning strength: 512.\n\n"
      "Use the appropriate recipient for each message:\n\n"
      "- \"self\": private reasoning and tool planning.\n"
      "- \"commentary\": user-visible intermediate updates while the "
      "assistant will continue working, including messages sent to the "
      "user before or between tool calls.\n"
      "- \"user\": messages that end the assistant turn, such as a "
      "completed response or clarification question that waits for the "
      "user's reply; do not use for pre-tool updates or partial "
      "responses.\n\n"
      "# Valid recipients: \"self\", \"commentary\", \"user\".";
  out += "<|start|>system<|message|>" + sys + "<|eot|>";
  for (size_t i = first; i < messages.size(); ++i) {
    auto& [role, content] = messages[i];
    out += "<|start|>" + role + "<|message|>" +
           (role == "user" ? escape(content) : content) + "<|eot|>";
  }
  if (add_generation_prompt) out += "<|start|>assistant";
  return out;
}

inline std::string build_chat_prompt(
    const std::string& arch,
    const std::vector<std::pair<std::string, std::string>>& messages) {
  if (arch == "olmoe") return build_olmoe_chat(messages);
  if (arch == "llama") return build_llama3_chat(messages);
  if (arch == "muse-glimmer") return build_glimmer_chat(messages);
  return build_chatml(messages);
}
}  // namespace fluxcore
