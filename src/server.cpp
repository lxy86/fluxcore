#include "fluxcore/server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>

#include "fluxcore/chat.h"
#include "fluxcore/json.h"

namespace fluxcore {
namespace {

std::mutex g_gen_mutex;

bool send_all(int fd, const std::string& data) {
  size_t off = 0;
  while (off < data.size()) {
    ssize_t n = send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
    if (n <= 0) return false;
    off += (size_t)n;
  }
  return true;
}

std::string http_response(int code, const std::string& body,
                          const std::string& ctype = "application/json") {
  const char* reason = code == 200 ? "OK" : code == 400 ? "Bad Request"
                       : code == 404 ? "Not Found" : "Error";
  return "HTTP/1.1 " + std::to_string(code) + " " + reason +
         "\r\nContent-Type: " + ctype +
         "\r\nContent-Length: " + std::to_string(body.size()) +
         "\r\nConnection: close\r\n\r\n" + body;
}

std::string error_json(const std::string& msg) {
  json::Value e = json::Value::object();
  json::Value inner = json::Value::object();
  inner.obj["message"] = json::Value::string(msg);
  inner.obj["type"] = json::Value::string("invalid_request_error");
  e.obj["error"] = inner;
  return json::dump(e);
}

int64_t now_unix() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

void handle_chat(Model& model, int fd, const std::string& body,
                 const ServeOptions& opts) {
  json::Value req;
  std::string err;
  if (!json::parse(body, req, err)) {
    send_all(fd, http_response(400, error_json("bad JSON: " + err)));
    return;
  }
  const json::Value* msgs = req.get("messages");
  if (!msgs || msgs->type != json::Value::Arr || msgs->arr.empty()) {
    send_all(fd, http_response(400, error_json("messages array required")));
    return;
  }
  std::vector<std::pair<std::string, std::string>> messages;
  for (auto& m : msgs->arr)
    messages.push_back({m.get_str("role", "user"), m.get_str("content")});
  GenParams p;
  p.speculative = opts.speculative;
  p.spec_draft_len = opts.spec_draft_len;
  p.spec_ngram = opts.spec_ngram;
  p.draft_model = opts.draft_model;
  p.max_tokens = (int)req.get_num("max_tokens", 256);
  p.temperature = (float)req.get_num("temperature", 0.7);
  p.top_p = (float)req.get_num("top_p", 0.9);
  p.top_k = (int)req.get_num("top_k", 0);
  if (req.get("seed")) p.seed = (uint64_t)req.get_num("seed", 42);
  bool stream = req.get_bool("stream", false);
  std::string model_id = req.get_str("model", model.name());

  std::string prompt = build_chat_prompt(model.config().arch, messages);
  auto prompt_ids = model.tokenizer().encode(prompt);
  // <|im_end|> as stop in addition to eos
  for (const char* stop : {"<|im_end|>", "<|eot_id|>"}) {
    auto ids = model.tokenizer().encode(stop, false);
    if (ids.size() == 1) p.stop_ids.push_back(ids[0]);
  }

  std::lock_guard<std::mutex> lock(g_gen_mutex);
  std::string id = "chatcmpl-fluxcore-" + std::to_string(now_unix());
  if (!stream) {
    GenResult r = model.generate(prompt_ids, p);
    std::string text = model.tokenizer().decode(r.output_ids);
    json::Value resp = json::Value::object();
    resp.obj["id"] = json::Value::string(id);
    resp.obj["object"] = json::Value::string("chat.completion");
    resp.obj["created"] = json::Value::number((double)now_unix());
    resp.obj["model"] = json::Value::string(model_id);
    json::Value choice = json::Value::object();
    choice.obj["index"] = json::Value::number(0);
    json::Value msg = json::Value::object();
    msg.obj["role"] = json::Value::string("assistant");
    msg.obj["content"] = json::Value::string(text);
    choice.obj["message"] = msg;
    choice.obj["finish_reason"] = json::Value::string(
        (int)r.output_ids.size() >= p.max_tokens ? "length" : "stop");
    json::Value choices = json::Value::array();
    choices.arr.push_back(choice);
    resp.obj["choices"] = choices;
    json::Value usage = json::Value::object();
    usage.obj["prompt_tokens"] = json::Value::number((double)r.prompt_ids.size());
    usage.obj["completion_tokens"] = json::Value::number((double)r.output_ids.size());
    usage.obj["total_tokens"] =
        json::Value::number((double)(r.prompt_ids.size() + r.output_ids.size()));
    resp.obj["usage"] = usage;
    send_all(fd, http_response(200, json::dump(resp)));
    return;
  }
  // SSE streaming
  send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
               "Cache-Control: no-cache\r\nConnection: close\r\n\r\n");
  auto chunk = [&](const std::string& delta, const char* finish) {
    json::Value c = json::Value::object();
    c.obj["id"] = json::Value::string(id);
    c.obj["object"] = json::Value::string("chat.completion.chunk");
    c.obj["created"] = json::Value::number((double)now_unix());
    c.obj["model"] = json::Value::string(model_id);
    json::Value choice = json::Value::object();
    choice.obj["index"] = json::Value::number(0);
    json::Value d = json::Value::object();
    if (!delta.empty()) d.obj["content"] = json::Value::string(delta);
    choice.obj["delta"] = d;
    choice.obj["finish_reason"] =
        finish ? json::Value::string(finish) : json::Value();
    json::Value choices = json::Value::array();
    choices.arr.push_back(choice);
    c.obj["choices"] = choices;
    return send_all(fd, "data: " + json::dump(c) + "\n\n");
  };
  // Buffer partial UTF-8 so each SSE delta is valid text.
  std::string pending;
  model.generate(prompt_ids, p, [&](int tok) {
    pending += model.tokenizer().decode_one(tok);
    // Flush up to last complete UTF-8 sequence.
    size_t cut = pending.size();
    for (size_t i = 1; i <= 3 && i <= pending.size(); ++i) {
      uint8_t c = pending[pending.size() - i];
      if ((c & 0xC0) != 0x80) {
        int need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
        if ((int)i < need) cut = pending.size() - i;
        break;
      }
    }
    if (cut > 0) {
      std::string delta = pending.substr(0, cut);
      pending.erase(0, cut);
      if (!chunk(delta, nullptr)) return false;
    }
    return true;
  });
  if (!pending.empty()) chunk(pending, nullptr);
  chunk("", "stop");
  send_all(fd, "data: [DONE]\n\n");
}

void handle_conn(Model& model, int fd, const ServeOptions& opts) {
  std::string req;
  char buf[8192];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos && req.size() < (1u << 20)) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) { close(fd); return; }
    req.append(buf, (size_t)n);
    header_end = req.find("\r\n\r\n");
  }
  if (header_end == std::string::npos) { close(fd); return; }
  std::string head = req.substr(0, header_end);
  std::string body = req.substr(header_end + 4);
  // method + path
  std::string method, path;
  {
    size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    method = head.substr(0, sp1);
    path = head.substr(sp1 + 1, sp2 - sp1 - 1);
  }
  size_t content_length = 0;
  {
    std::string lower = head;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    size_t p = lower.find("content-length:");
    if (p != std::string::npos)
      content_length = (size_t)std::stoll(lower.substr(p + 15));
  }
  while (body.size() < content_length) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    body.append(buf, (size_t)n);
  }

  if (method == "GET" && path == "/health") {
    send_all(fd, http_response(200, "{\"status\":\"ok\"}"));
  } else if (method == "GET" && path == "/v1/models") {
    json::Value resp = json::Value::object();
    resp.obj["object"] = json::Value::string("list");
    json::Value m = json::Value::object();
    m.obj["id"] = json::Value::string(model.name());
    m.obj["object"] = json::Value::string("model");
    m.obj["created"] = json::Value::number((double)now_unix());
    m.obj["owned_by"] = json::Value::string("fluxcore");
    json::Value data = json::Value::array();
    data.arr.push_back(m);
    resp.obj["data"] = data;
    send_all(fd, http_response(200, json::dump(resp)));
  } else if (method == "POST" && path == "/v1/chat/completions") {
    handle_chat(model, fd, body, opts);
  } else {
    send_all(fd, http_response(404, error_json("not found: " + method + " " + path)));
  }
  close(fd);
}

}  // namespace

bool serve(Model& model, const std::string& host, int port, std::string& err,
           const ServeOptions& opts) {
  int srv = socket(AF_INET, SOCK_STREAM, 0);
  if (srv < 0) { err = "socket() failed"; return false; }
  int one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    err = "bad host " + host;
    return false;
  }
  if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
    err = "bind failed on " + host + ":" + std::to_string(port);
    return false;
  }
  if (listen(srv, 64) != 0) { err = "listen failed"; return false; }
  std::cout << "fluxcore serving " << model.name() << " at http://" << host << ":"
            << port << " (OpenAI-compatible: /v1/chat/completions)\n";
  while (true) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    std::thread([&model, fd, &opts] { handle_conn(model, fd, opts); }).detach();
  }
}

}  // namespace fluxcore
