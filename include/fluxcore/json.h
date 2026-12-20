#pragma once
// Minimal JSON value/parser/serializer — enough for OpenAI-style APIs.
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace fluxcore::json {

struct Value {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  static Value boolean(bool v) { Value x; x.type = Bool; x.b = v; return x; }
  static Value number(double v) { Value x; x.type = Num; x.num = v; return x; }
  static Value string(std::string v) { Value x; x.type = Str; x.str = std::move(v); return x; }
  static Value array() { Value x; x.type = Arr; return x; }
  static Value object() { Value x; x.type = Obj; return x; }

  const Value* get(const std::string& key) const {
    if (type != Obj) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
  std::string get_str(const std::string& key, const std::string& dflt = "") const {
    const Value* v = get(key);
    return v && v->type == Str ? v->str : dflt;
  }
  double get_num(const std::string& key, double dflt) const {
    const Value* v = get(key);
    return v && v->type == Num ? v->num : dflt;
  }
  bool get_bool(const std::string& key, bool dflt) const {
    const Value* v = get(key);
    return v && v->type == Bool ? v->b : dflt;
  }
};

bool parse(const std::string& text, Value& out, std::string& err);
std::string dump(const Value& v);
std::string escape(const std::string& s);  // quoted JSON string

}  // namespace fluxcore::json
