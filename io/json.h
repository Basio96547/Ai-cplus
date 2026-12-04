#pragma once
// Tiny JSON parser: enough for config.json, vocab.json and safetensors headers.
#include <string>
#include <utility>
#include <vector>

namespace aic::io {

struct Member;  // object entry: key + value (defined below; keeps Json usable with libc++)

struct Json {
  enum class Type { Null, Bool, Num, Str, Arr, Obj } type = Type::Null;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::vector<Member> o;  // insertion order preserved

  const Json* get(const std::string& key) const;  // nullptr if absent or not an object
  double num(const std::string& key, double fallback) const;
};

struct Member { std::string first; Json second; };  // named like a pair so structured bindings read naturally

Json parse_json(const std::string& text);  // throws std::runtime_error on malformed input
std::string read_file(const std::string& path);

}  // namespace aic::io
