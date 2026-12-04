#pragma once
// Minimal JSON writer for the C API (events and results). NaN / unknown numbers are written as null.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace aic::engine {

class JsonOut {
 public:
  JsonOut& str(const char* key, const std::string& v) { k(key); s_ += '"'; esc(v); s_ += '"'; return *this; }
  JsonOut& num(const char* key, double v) {
    k(key);
    if (!std::isfinite(v)) s_ += "null";
    else { char b[40]; std::snprintf(b, sizeof b, "%.10g", v); s_ += b; }
    return *this;
  }
  JsonOut& integer(const char* key, long long v) { k(key); s_ += std::to_string(v); return *this; }
  JsonOut& boolean(const char* key, bool v) { k(key); s_ += v ? "true" : "false"; return *this; }
  JsonOut& raw(const char* key, const std::string& json) { k(key); s_ += json; return *this; }
  std::string done() const { return s_ + "}"; }
  static std::string array_of_strings(const std::vector<std::string>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) { JsonOut t; t.esc(v[i]); o += (i ? ",\"" : "\"") + t.s_.substr(1) + "\""; }
    return o + "]";
  }
 private:
  void k(const char* key) { s_ += s_.size() > 1 ? "," : ""; s_ += '"'; s_ += key; s_ += "\":"; }
  void esc(const std::string& v) {
    for (unsigned char c : v) {
      switch (c) {
        case '"': s_ += "\\\""; break;
        case '\\': s_ += "\\\\"; break;
        case '\n': s_ += "\\n"; break;
        case '\r': s_ += "\\r"; break;
        case '\t': s_ += "\\t"; break;
        default:
          if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); s_ += b; }
          else s_ += static_cast<char>(c);
      }
    }
  }
  std::string s_ = "{";
};

}  // namespace aic::engine
