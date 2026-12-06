#include "io/json.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace aic::io {

const Json* Json::get(const std::string& key) const {
  if (type != Type::Obj) return nullptr;
  for (const auto& kv : o) if (kv.first == key) return &kv.second;
  return nullptr;
}
double Json::num(const std::string& key, double fallback) const {
  const Json* j = get(key);
  return j && j->type == Type::Num ? j->n : fallback;
}

namespace {
struct Parser {
  const std::string& t;
  size_t i = 0;
  [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("json: ") + m + " at offset " + std::to_string(i)); }
  void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\t' || t[i] == '\r')) ++i; }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  }
  unsigned hex4() {
    if (i + 4 > t.size()) fail("bad \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {  // exactly four hex digits (std::stoul would also take spaces and signs, and throws invalid_argument)
      const char h = t[i + static_cast<size_t>(k)];
      const int d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1;
      if (d < 0) fail("bad \\u escape");
      v = v * 16 + static_cast<unsigned>(d);
    }
    i += 4;
    return v;
  }
  std::string str() {
    if (t[i] != '"') fail("expected string");
    ++i;
    std::string out;
    while (i < t.size() && t[i] != '"') {
      char c = t[i++];
      if (c != '\\') { out += c; continue; }
      if (i >= t.size()) fail("dangling escape");
      char e = t[i++];
      switch (e) {
        case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
        case 'b': out += '\b'; break; case 'f': out += '\f'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u') {  // surrogate pair
            i += 2;
            const unsigned lo = hex4();
            if (lo < 0xDC00 || lo >= 0xE000) fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          }
          utf8(out, cp);
          break;
        }
        default: out += e;  // \" \\ \/
      }
    }
    if (i >= t.size()) fail("unterminated string");
    ++i;
    return out;
  }
  // value() recurses once per nesting level: an untrusted file of 100000 '[' must be an error, not a stack overflow
  // (real configs, safetensors headers and tokenizer files nest fewer than 20 levels deep)
  static constexpr int kMaxDepth = 200;
  int depth = 0;
  struct DepthGuard {
    Parser& p;
    explicit DepthGuard(Parser& parser) : p(parser) { if (++p.depth > kMaxDepth) p.fail("nested too deeply"); }
    ~DepthGuard() { --p.depth; }
  };
  Json value() {
    DepthGuard guard(*this);
    ws();
    if (i >= t.size()) fail("unexpected end");
    Json j;
    const char c = t[i];
    if (c == '{') {
      j.type = Json::Type::Obj; ++i; ws();
      if (t[i] == '}') { ++i; return j; }
      for (;;) {
        ws(); std::string k = str(); ws();
        if (t[i++] != ':') fail("expected ':'");
        { Json v = value(); j.o.push_back(Member{std::move(k), std::move(v)}); } ws();
        if (t[i] == ',') { ++i; continue; }
        if (t[i] == '}') { ++i; break; }
        fail("expected ',' or '}'");
      }
    } else if (c == '[') {
      j.type = Json::Type::Arr; ++i; ws();
      if (t[i] == ']') { ++i; return j; }
      for (;;) {
        j.a.push_back(value()); ws();
        if (t[i] == ',') { ++i; continue; }
        if (t[i] == ']') { ++i; break; }
        fail("expected ',' or ']'");
      }
    } else if (c == '"') { j.type = Json::Type::Str; j.s = str(); }
    else if (t.compare(i, 4, "true") == 0) { j.type = Json::Type::Bool; j.b = true; i += 4; }
    else if (t.compare(i, 5, "false") == 0) { j.type = Json::Type::Bool; i += 5; }
    else if (t.compare(i, 4, "null") == 0) { i += 4; }
    else {
      char* end = nullptr;
      j.n = std::strtod(t.c_str() + i, &end);
      if (end == t.c_str() + i) fail("unexpected character");
      j.type = Json::Type::Num;
      i = static_cast<size_t>(end - t.c_str());
    }
    return j;
  }
};
}  // namespace

Json parse_json(const std::string& text) {
  Parser p{text};
  Json j = p.value();
  p.ws();
  if (p.i != text.size()) p.fail("trailing characters");
  return j;
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  // Read in blocks into one string sized from the file (a stringstream would hold the text twice, and swallow a failed allocation
  // by setting a bit and returning what it had: a truncated file that parses into a misleading error). A read error or an
  // allocation failure is reported as such.
  std::string out;
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec) && !ec) {
    const auto size = std::filesystem::file_size(path, ec);
    if (!ec) out.reserve(static_cast<size_t>(size));
  }
  std::vector<char> buf(size_t{1} << 16);
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    out.append(buf.data(), static_cast<size_t>(f.gcount()));
  }
  if (f.bad()) throw std::runtime_error("cannot read " + path);
  return out;
}

}  // namespace aic::io
