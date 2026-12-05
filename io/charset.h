#pragma once
// The alphabet of a text recogniser, read from a UTF-8 text file (any script: Latin, Arabic, CJK ...).
//
// File format: UTF-8 text; every Unicode code point in the file is one symbol, in file order, except the line breaks
// (LF, CR) and a leading byte-order mark, which are ignored. So one symbol per line, all symbols on one line, or any mix
// work, and a space is a symbol only when the file contains one. A symbol listed twice, a tab or another control
// character, a NUL, an invalid UTF-8 sequence (overlong form, surrogate, > U+10FFFF, truncated) is an error naming the
// byte offset, so a damaged file never turns into a silently shifted alphabet. Arabic letters are ordinary code points
// here: a label is matched code point by code point in logical (typing) order, and decode() returns them in that same
// order. No shaping, no joining, no bidi reordering is done or needed.
//
// Class numbering: 0 is the CTC blank, symbol i (0-based, file order) is class i + 1, so a net with Charset::num_classes()
// outputs works with blank = 0 (torch's default).
//
// Untrusted input: the file is read with a size cap (1 MiB), the symbol count is capped (65536), memory is proportional to
// the file, and nothing loops on a malformed value.
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aic::io {

// Strict UTF-8 decoding / encoding. utf8_decode throws std::runtime_error ("utf-8: ... at byte N") on malformed input.
std::vector<char32_t> utf8_decode(const std::string& s);
std::string utf8_encode(const std::vector<char32_t>& cps);
std::string utf8_encode(char32_t cp);  // throws for surrogates / values > U+10FFFF

class Charset {
 public:
  static constexpr size_t kMaxFileBytes = size_t{1} << 20;
  static constexpr size_t kMaxSymbols = 65536;

  Charset() = default;
  static Charset from_text(const std::string& utf8);                   // see the file format above
  static Charset from_code_points(const std::vector<char32_t>& symbols);
  static Charset load(const std::string& path);                        // throws std::runtime_error (missing file, too large, bad content)

  int size() const { return static_cast<int>(symbols_.size()); }       // symbols, without the blank
  int num_classes() const { return size() + 1; }
  const std::vector<char32_t>& symbols() const { return symbols_; }
  int class_of(char32_t cp) const;                                     // 1..size(), or -1 for a code point that is not in the set
  char32_t symbol_of(int cls) const;                                   // cls in 1..size(); throws std::out_of_range otherwise

  // Label text -> class ids. encode throws std::runtime_error naming the first unknown code point; try_encode returns false.
  std::vector<int> encode(const std::string& utf8) const;
  bool try_encode(const std::string& utf8, std::vector<int>* out) const;
  // Class ids -> UTF-8. Blank (0) and out-of-range ids are skipped (a decoder output never contains the blank anyway).
  std::string decode(const std::vector<int>& classes) const;
  std::string to_text() const;                                         // one symbol per line: from_text(to_text()) is the same charset

 private:
  std::vector<char32_t> symbols_;
  std::unordered_map<char32_t, int> index_;
};

}  // namespace aic::io
