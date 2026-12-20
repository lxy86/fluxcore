#include "fluxcore/json.h"

#include <cctype>
#include <cmath>
#include <cstdio>

namespace fluxcore::json {
namespace {
struct Parser {
  const char* p;
  const char* end;
  std::string err;
  void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
  bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
  bool literal(const char* lit) {
    ws();
    size_t n = std::string(lit).size();
    if ((size_t)(end - p) >= n && std::string(p, p + n) == lit) { p += n; return true; }
    return false;
  }
  bool parse_string(std::string& out) {
    ws();
    if (p >= end || *p != '"') { err = "expected string"; return false; }
    ++p;
    while (p < end && *p != '"') {
      char c = *p++;
      if (c == '\\' && p < end) {
        char e = *p++;
        switch (e) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case '/': out += '/'; break;
          case '\\': out += '\\'; break;
          case '"': out += '"'; break;
          case 'u': {
            auto hex4 = [&]() -> int {
              if (end - p < 4) return -1;
              int v = 0;
              for (int i = 0; i < 4; ++i) {
                char h = *p++;
                v <<= 4;
                if (h >= '0' && h <= '9') v |= h - '0';
                else if (h >= 'a' && h <= 'f') v |= h - 'a' + 10;
                else if (h >= 'A' && h <= 'F') v |= h - 'A' + 10;
                else return -1;
              }
              return v;
            };
            int cp = hex4();
            if (cp < 0) { err = "bad \\u escape"; return false; }
            if (cp >= 0xD800 && cp <= 0xDBFF && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
              p += 2;
              int lo = hex4();
              if (lo >= 0xDC00 && lo <= 0xDFFF)
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            if (cp < 0x80) out += (char)cp;
            else if (cp < 0x800) { out += (char)(0xC0 | cp >> 6); out += (char)(0x80 | (cp & 63)); }
            else if (cp < 0x10000) {
              out += (char)(0xE0 | cp >> 12); out += (char)(0x80 | ((cp >> 6) & 63));
              out += (char)(0x80 | (cp & 63));
            } else {
              out += (char)(0xF0 | cp >> 18); out += (char)(0x80 | ((cp >> 12) & 63));
              out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63));
            }
            break;
          }
          default: err = "bad escape"; return false;
        }
      } else {
        out += c;
      }
    }
    if (p >= end) { err = "unterminated string"; return false; }
    ++p;
    return true;
  }
  bool parse_value(Value& out, int depth) {
    if (depth > 100) { err = "too deep"; return false; }
    ws();
    if (p >= end) { err = "unexpected end"; return false; }
    char c = *p;
    if (c == '{') {
      ++p; out = Value::object();
      if (eat('}')) return true;
      while (true) {
        std::string key;
        if (!parse_string(key)) return false;
        if (!eat(':')) { err = "expected ':'"; return false; }
        Value v;
        if (!parse_value(v, depth + 1)) return false;
        out.obj[key] = std::move(v);
        if (eat('}')) return true;
        if (!eat(',')) { err = "expected ','"; return false; }
      }
    }
    if (c == '[') {
      ++p; out = Value::array();
      if (eat(']')) return true;
      while (true) {
        Value v;
        if (!parse_value(v, depth + 1)) return false;
        out.arr.push_back(std::move(v));
        if (eat(']')) return true;
        if (!eat(',')) { err = "expected ','"; return false; }
      }
    }
    if (c == '"') { out = Value::string(""); return parse_string(out.str); }
    if (literal("true")) { out = Value::boolean(true); return true; }
    if (literal("false")) { out = Value::boolean(false); return true; }
    if (literal("null")) { out = Value(); return true; }
    // number
    const char* start = p;
    if (p < end && *p == '-') ++p;
    while (p < end && (std::isdigit((uint8_t)*p) || *p == '.' || *p == 'e' ||
                       *p == 'E' || *p == '+' || *p == '-'))
      ++p;
    if (p == start) { err = "unexpected character"; return false; }
    try { out = Value::number(std::stod(std::string(start, p))); }
    catch (...) { err = "bad number"; return false; }
    return true;
  }
};
}  // namespace

bool parse(const std::string& text, Value& out, std::string& err) {
  Parser ps{text.data(), text.data() + text.size(), ""};
  if (!ps.parse_value(out, 0)) { err = ps.err; return false; }
  return true;
}

std::string escape(const std::string& s) {
  std::string out = "\"";
  for (uint8_t c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else out += (char)c;
    }
  }
  out += '"';
  return out;
}

std::string dump(const Value& v) {
  switch (v.type) {
    case Value::Null: return "null";
    case Value::Bool: return v.b ? "true" : "false";
    case Value::Num: {
      if (v.num == std::floor(v.num) && std::fabs(v.num) < 1e15)
        return std::to_string((int64_t)v.num);
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%.10g", v.num);
      return buf;
    }
    case Value::Str: return escape(v.str);
    case Value::Arr: {
      std::string s = "[";
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) s += ",";
        s += dump(v.arr[i]);
      }
      return s + "]";
    }
    case Value::Obj: {
      std::string s = "{";
      bool first = true;
      for (auto& [k, val] : v.obj) {
        if (!first) s += ",";
        first = false;
        s += escape(k) + ":" + dump(val);
      }
      return s + "}";
    }
  }
  return "null";
}

}  // namespace fluxcore::json
