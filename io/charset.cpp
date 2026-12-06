#include "io/charset.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace aic::io {

namespace {
[[noreturn]] void bad(const std::string& m, size_t at) { throw std::runtime_error("utf-8: " + m + " at byte " + std::to_string(at)); }
std::string hex_cp(char32_t cp) {
  static const char* d = "0123456789ABCDEF";
  std::string h;
  for (int sh = 28; sh >= 0; sh -= 4) h += d[(static_cast<uint32_t>(cp) >> sh) & 15];
  const size_t nz = h.find_first_not_of('0');
  h = h.substr(nz == std::string::npos ? 7 : std::min<size_t>(nz, 4));
  return "U+" + h;
}
}  // namespace

std::vector<char32_t> utf8_decode(const std::string& s) {
  std::vector<char32_t> out;
  out.reserve(s.size());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { out.push_back(c); ++i; continue; }
    int len = 0;
    char32_t cp = 0, min = 0;
    if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; min = 0x80; }
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; min = 0x800; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; min = 0x10000; }
    else bad("invalid lead byte", i);
    if (n - i < static_cast<size_t>(len)) bad("truncated sequence", i);
    for (int k = 1; k < len; ++k) {
      const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
      if ((cc & 0xC0) != 0x80) bad("invalid continuation byte", i + static_cast<size_t>(k));
      cp = (cp << 6) | (cc & 0x3F);
    }
    if (cp < min) bad("overlong encoding", i);
    if (cp > 0x10FFFF) bad("code point beyond U+10FFFF", i);
    if (cp >= 0xD800 && cp <= 0xDFFF) bad("surrogate code point", i);
    out.push_back(cp);
    i += static_cast<size_t>(len);
  }
  return out;
}

std::string utf8_encode(char32_t cp) {
  std::string s;
  if (cp >= 0xD800 && cp <= 0xDFFF) throw std::runtime_error("utf-8: cannot encode a surrogate");
  if (cp > 0x10FFFF) throw std::runtime_error("utf-8: cannot encode a code point beyond U+10FFFF");
  if (cp < 0x80) s += static_cast<char>(cp);
  else if (cp < 0x800) { s += static_cast<char>(0xC0 | (cp >> 6)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
  else if (cp < 0x10000) { s += static_cast<char>(0xE0 | (cp >> 12)); s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
  else { s += static_cast<char>(0xF0 | (cp >> 18)); s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
  return s;
}

std::string utf8_encode(const std::vector<char32_t>& cps) {
  std::string s;
  for (char32_t c : cps) s += utf8_encode(c);
  return s;
}

Charset Charset::from_code_points(const std::vector<char32_t>& symbols) {
  if (symbols.empty()) throw std::runtime_error("charset: no symbols");
  if (symbols.size() > kMaxSymbols) throw std::runtime_error("charset: more than " + std::to_string(kMaxSymbols) + " symbols");
  Charset c;
  c.symbols_.reserve(symbols.size());
  for (char32_t s : symbols) {
    if (s < 0x20 || s == 0x7F || (s >= 0x80 && s < 0xA0)) throw std::runtime_error("charset: control character " + hex_cp(s) + " is not a symbol");
    if (s > 0x10FFFF || (s >= 0xD800 && s <= 0xDFFF)) throw std::runtime_error("charset: not a Unicode scalar value");
    if (!c.index_.emplace(s, static_cast<int>(c.symbols_.size()) + 1).second)
      throw std::runtime_error("charset: symbol '" + utf8_encode(s) + "' (" + hex_cp(s) + ") is listed twice");
    c.symbols_.push_back(s);
  }
  return c;
}

Charset Charset::from_text(const std::string& utf8) {
  std::vector<char32_t> cps = utf8_decode(utf8);
  std::vector<char32_t> syms;
  syms.reserve(cps.size());
  for (size_t i = 0; i < cps.size(); ++i) {
    const char32_t c = cps[i];
    if (c == U'\n' || c == U'\r') continue;
    if (i == 0 && c == 0xFEFF) continue;  // byte-order mark
    syms.push_back(c);
  }
  return from_code_points(syms);
}

Charset Charset::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("charset: cannot open " + path);
  std::string text(kMaxFileBytes + 1, '\0');
  f.read(text.data(), static_cast<std::streamsize>(text.size()));
  text.resize(static_cast<size_t>(f.gcount()));
  if (text.size() > kMaxFileBytes) throw std::runtime_error("charset: " + path + " is larger than " + std::to_string(kMaxFileBytes) + " bytes");
  return from_text(text);
}

int Charset::class_of(char32_t cp) const {
  auto it = index_.find(cp);
  return it == index_.end() ? -1 : it->second;
}

char32_t Charset::symbol_of(int cls) const {
  if (cls < 1 || cls > size()) throw std::out_of_range("charset: class " + std::to_string(cls) + " is not a symbol");
  return symbols_[static_cast<size_t>(cls) - 1];
}

bool Charset::try_encode(const std::string& utf8, std::vector<int>* out) const {
  std::vector<char32_t> cps;
  try { cps = utf8_decode(utf8); } catch (const std::runtime_error&) { return false; }
  std::vector<int> ids;
  ids.reserve(cps.size());
  for (char32_t c : cps) {
    const int k = class_of(c);
    if (k < 0) return false;
    ids.push_back(k);
  }
  if (out) *out = std::move(ids);
  return true;
}

std::vector<int> Charset::encode(const std::string& utf8) const {
  const std::vector<char32_t> cps = utf8_decode(utf8);
  std::vector<int> ids;
  ids.reserve(cps.size());
  for (char32_t c : cps) {
    const int k = class_of(c);
    if (k < 0) throw std::runtime_error("charset: '" + utf8_encode(c) + "' (" + hex_cp(c) + ") is not in the charset");
    ids.push_back(k);
  }
  return ids;
}

std::string Charset::decode(const std::vector<int>& classes) const {
  std::string s;
  for (int k : classes) if (k >= 1 && k <= size()) s += utf8_encode(symbols_[static_cast<size_t>(k) - 1]);
  return s;
}

std::string Charset::to_text() const {
  std::string s;
  for (char32_t c : symbols_) { s += utf8_encode(c); s += '\n'; }
  return s;
}

}  // namespace aic::io
