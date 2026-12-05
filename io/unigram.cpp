#include "io/unigram.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "io/json.h"

namespace aic::io {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("unigram tokenizer: " + m); }

// ---- UTF-8 -----------------------------------------------------------------------------------------------------------
// Decodes the code point at s[i] (valid UTF-8 assumed: input is sanitised once at the entry points).
unsigned decode_cp(std::string_view s, size_t i, size_t& len) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) { len = 1; return c; }
  len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
  unsigned cp = c & (0xFFu >> (len + 1));
  for (size_t k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  return cp;
}

void append_cp(std::string& out, unsigned cp) {
  if (cp < 0x80) out += static_cast<char>(cp);
  else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
}

// Length of the well-formed sequence at s[i] (1..4), or 0 when it is not well-formed; `bad` gets the length of the maximal
// ill-formed prefix to replace by one U+FFFD (the Unicode recommendation, which is also what Python's "replace" does).
size_t utf8_seq(std::string_view s, size_t i, size_t& bad) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  bad = 1;
  if (c < 0x80) return 1;
  size_t need;
  unsigned char lo = 0x80, hi = 0xBF;
  if (c >= 0xC2 && c <= 0xDF) need = 1;
  else if (c >= 0xE0 && c <= 0xEF) { need = 2; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
  else if (c >= 0xF0 && c <= 0xF4) { need = 3; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
  else return 0;
  for (size_t k = 1; k <= need; ++k) {
    if (i + k >= s.size()) return 0;
    const unsigned char d = static_cast<unsigned char>(s[i + k]);
    if (d < lo || d > hi) return 0;
    lo = 0x80; hi = 0xBF;
    bad = k + 1;
  }
  return need + 1;
}

bool utf8_valid(std::string_view s) {
  for (size_t i = 0; i < s.size();) {
    if (static_cast<unsigned char>(s[i]) < 0x80) { ++i; continue; }
    size_t bad;
    const size_t n = utf8_seq(s, i, bad);
    if (!n) return false;
    i += n;
  }
  return true;
}

std::string sanitize_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    size_t bad;
    const size_t n = utf8_seq(s, i, bad);
    if (n) { out.append(s.data() + i, n); i += n; }
    else { out += "\xEF\xBF\xBD"; i += bad; }
  }
  return out;
}

// \s of the Rust regex crate (White_Space property).
bool is_space_cp(unsigned c) {
  return (c >= 9 && c <= 13) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

#include "io/unicode_tables.inc"
#include "io/grapheme_tables.inc"

template <size_t N>
bool in_pairs(const unsigned (&t)[N][2], unsigned cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < t[mid][0]) hi = mid;
    else if (cp > t[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

// Approximation of the regex crate's \w (single_word added tokens only): letters, numbers, '_' and combining marks.
bool is_word_cp(unsigned c) {
  if (c < 128) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
  return in_pairs(kLetter, c) || in_pairs(kNumber, c) || in_pairs(kInCbExtend, c);
}

// ---- grapheme clusters ---------------------------------------------------------------------------------------------------
GcCat gc_category(unsigned cp) {
  if (cp <= 0x7e) return cp >= 0x20 ? GC_Any : cp == '\n' ? GC_LF : cp == '\r' ? GC_CR : GC_Control;  // as unicode-segmentation
  size_t lo = 0, hi = sizeof(kGcTable) / sizeof(kGcTable[0]);
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < kGcTable[mid].lo) hi = mid;
    else if (cp > kGcTable[mid].hi) lo = mid + 1;
    else return kGcTable[mid].cat;
  }
  return GC_Any;
}
bool is_incb_linker(unsigned cp) {
  for (unsigned l : kInCbLinker) if (l == cp) return true;
  return false;
}

// Forward-only state of the UAX #29 rules that need look-behind (GB9c, GB11, GB12/13); updated after every code point.
struct GraphemeState {
  GcCat before = GC_Control;
  unsigned ris = 0;  // regional indicators immediately before
  int emoji = 0;     // 1: ExtPict Extend*, 2: ExtPict Extend* ZWJ
  int incb = 0;      // 1: InCB=Consonant [Extend|Linker]*, 2: the same with at least one Linker
  bool first = true;

  // Is there a boundary between the text so far and a code point of category `after`?
  bool boundary_before(GcCat after) const {
    if (first) return true;
    const GcCat b = before;
    if (b == GC_CR && after == GC_LF) return false;                                                 // GB3
    if (b == GC_Control || b == GC_CR || b == GC_LF) return true;                                   // GB4
    if (after == GC_Control || after == GC_CR || after == GC_LF) return true;                       // GB5
    if (b == GC_L && (after == GC_L || after == GC_V || after == GC_LV || after == GC_LVT)) return false;  // GB6
    if ((b == GC_LV || b == GC_V) && (after == GC_V || after == GC_T)) return false;                // GB7
    if ((b == GC_LVT || b == GC_T) && after == GC_T) return false;                                  // GB8
    if (after == GC_Extend || after == GC_ZWJ) return false;                                        // GB9
    if (after == GC_SpacingMark) return false;                                                      // GB9a
    if (b == GC_Prepend) return false;                                                              // GB9b
    if (after == GC_InCB_Consonant) return incb != 2;                                               // GB9c
    if (b == GC_ZWJ && after == GC_Extended_Pictographic) return emoji != 2;                        // GB11
    if (b == GC_Regional_Indicator && after == GC_Regional_Indicator) return ris % 2 == 0;          // GB12, GB13
    return true;                                                                                    // GB999
  }
  void push(unsigned cp, GcCat cat) {
    first = false;
    before = cat;
    ris = cat == GC_Regional_Indicator ? ris + 1 : 0;
    emoji = cat == GC_Extended_Pictographic ? 1 : (cat == GC_Extend && emoji == 1) ? 1 : (cat == GC_ZWJ && emoji == 1) ? 2 : 0;
    if (is_incb_linker(cp)) incb = incb >= 1 ? 2 : 0;
    else if (in_pairs(kInCbExtend, cp)) { /* Extend keeps the state */ }
    else incb = cat == GC_InCB_Consonant ? 1 : 0;
  }
};

// ---- base64 ----------------------------------------------------------------------------------------------------------------
int b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}

// ---- JSON scanning without a DOM ----------------------------------------------------------------------------------------------
struct Truncated {};  // the text ended inside a value (is_unigram_dir then reads more of the file)

struct Cur {
  const char* p;
  const char* e;
  bool done() const { return p >= e; }
  char peek() const { if (p >= e) throw Truncated{}; return *p; }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
  [[noreturn]] void bad(const char* m) const { fail(std::string("tokenizer.json: ") + m); }
  void expect(char c) { ws(); if (peek() != c) bad(c == ':' ? "expected ':'" : c == '[' ? "expected '['" : c == ']' ? "expected ']'" : c == '{' ? "expected '{'" : "unexpected character"); ++p; }
};

unsigned hex4(Cur& c) {
  unsigned v = 0;
  for (int k = 0; k < 4; ++k) {
    const char h = c.peek(); ++c.p;
    const unsigned d = h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : 99;
    if (d == 99) c.bad("bad \\u escape");
    v = v * 16 + d;
  }
  return v;
}

// Appends the decoded string at the cursor (on the opening quote) to `out`.
void parse_string_into(Cur& c, std::string& out) {
  if (c.peek() != '"') c.bad("expected a string");
  ++c.p;
  for (;;) {
    const char* q = c.p;
    while (q < c.e && *q != '"' && *q != '\\') ++q;
    out.append(c.p, q);
    c.p = q;
    const char ch = c.peek();
    ++c.p;
    if (ch == '"') return;
    const char e = c.peek(); ++c.p;
    switch (e) {
      case 'n': out += '\n'; break; case 't': out += '\t'; break; case 'r': out += '\r'; break;
      case 'b': out += '\b'; break; case 'f': out += '\f'; break;
      case 'u': {
        unsigned cp = hex4(c);
        if (cp >= 0xD800 && cp < 0xDC00) {  // serde_json rejects lone surrogates; so do we
          if (c.peek() != '\\') c.bad("lone leading surrogate in a \\u escape");
          ++c.p;
          if (c.peek() != 'u') c.bad("lone leading surrogate in a \\u escape");
          ++c.p;
          const unsigned lo = hex4(c);
          if (lo < 0xDC00 || lo > 0xDFFF) c.bad("unexpected end of a surrogate pair");
          cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) c.bad("lone trailing surrogate in a \\u escape");
        append_cp(out, cp);
        break;
      }
      default: out += e;  // \" \\ \/
    }
  }
}

void skip_string(Cur& c) {
  ++c.p;
  for (;;) {
    while (c.p < c.e && *c.p != '"' && *c.p != '\\') ++c.p;
    if (c.p >= c.e) throw Truncated{};
    if (*c.p == '"') { ++c.p; return; }
    c.p += 2;  // backslash and the escaped character (a \uXXXX tail is plain text for the scan)
  }
}

void skip_value(Cur& c) {
  c.ws();
  const char ch = c.peek();
  if (ch == '"') { skip_string(c); return; }
  if (ch == '{' || ch == '[') {
    int depth = 0;
    for (;;) {
      const char x = c.peek();
      if (x == '"') { skip_string(c); continue; }
      if (x == '{' || x == '[') ++depth;
      else if (x == '}' || x == ']') { if (--depth == 0) { ++c.p; return; } }
      ++c.p;
    }
  }
  while (c.p < c.e && !std::strchr(",}] \t\r\n", *c.p)) ++c.p;  // number, true, false, null
  if (c.p >= c.e) throw Truncated{};
}

// Reproduces serde_json's default (non float_roundtrip) number parsing, which is what Hugging Face's loader uses: the
// digits become an u64 significand that is converted to double and divided by 10^k. For 17-digit scores that is NOT
// always the correctly rounded double (about 13% are 1 ulp off), and Viterbi sums of such scores can tie differently.
double serde_number(Cur& c) {
  static const std::vector<double> pow10 = [] {
    std::vector<double> t(309);
    for (int i = 0; i < 309; ++i) t[i] = std::strtod(("1e" + std::to_string(i)).c_str(), nullptr);
    return t;
  }();
  const char* start = c.p;
  bool positive = true;
  if (c.peek() == '-') { positive = false; ++c.p; }
  uint64_t sig = 0;
  int exp10 = 0;
  const char first = c.peek();
  if (first == '0') {
    ++c.p;
    if (c.p < c.e && *c.p >= '0' && *c.p <= '9') c.bad("invalid number (leading zero)");
  } else if (first >= '1' && first <= '9') {
    bool overflow = false;
    while (c.p < c.e && *c.p >= '0' && *c.p <= '9') {
      const unsigned d = static_cast<unsigned>(*c.p - '0');
      if (!overflow && sig > (std::numeric_limits<uint64_t>::max() - d) / 10) overflow = true;
      if (overflow) ++exp10;  // digits that do not fit only scale the value
      else sig = sig * 10 + d;
      ++c.p;
    }
  } else c.bad("invalid number");
  bool is_float = false;
  if (c.p < c.e && *c.p == '.') {
    is_float = true;
    ++c.p;
    const char* digits = c.p;
    bool overflow = exp10 > 0;
    while (c.p < c.e && *c.p >= '0' && *c.p <= '9') {
      const unsigned d = static_cast<unsigned>(*c.p - '0');
      if (!overflow && sig > (std::numeric_limits<uint64_t>::max() - d) / 10) overflow = true;
      if (!overflow) { sig = sig * 10 + d; --exp10; }
      ++c.p;
    }
    if (c.p == digits) c.bad("invalid number (no digit after the decimal point)");
  }
  if (c.p < c.e && (*c.p == 'e' || *c.p == 'E')) {
    is_float = true;
    ++c.p;
    bool epos = true;
    if (c.peek() == '+') ++c.p;
    else if (c.peek() == '-') { epos = false; ++c.p; }
    if (c.peek() < '0' || c.peek() > '9') c.bad("invalid number (bad exponent)");
    long e = 0;
    while (c.p < c.e && *c.p >= '0' && *c.p <= '9') { if (e < 100000) e = e * 10 + (*c.p - '0'); ++c.p; }
    exp10 += static_cast<int>(epos ? e : -e);
  }
  if (c.p >= c.e) throw Truncated{};
  (void)start;
  double f = static_cast<double>(sig);
  if (!is_float && exp10 == 0) return positive ? f : -f;  // integers: U64/I64 -> f64 conversion
  for (;;) {
    const int a = exp10 < 0 ? -exp10 : exp10;
    if (a < 309) {
      if (exp10 >= 0) { f *= pow10[a]; if (std::isinf(f)) c.bad("number out of range"); }
      else f /= pow10[a];
      break;
    }
    if (f == 0.0) break;
    if (exp10 >= 0) c.bad("number out of range");
    f /= 1e308;
    exp10 += 308;
  }
  return positive ? f : -f;
}

// ---- model data ----------------------------------------------------------------------------------------------------------------
struct ModelData {
  std::string blob;               // every piece, in id order
  std::vector<uint32_t> off;      // piece id -> start in blob (size n+1)
  std::vector<double> score;
  std::vector<uint32_t> sorted;   // ids ordered by piece bytes; for duplicated pieces only the last id (HF: token_to_ids)
  int unk_id = -1;
  bool byte_fallback = false;
  double min_score = 0;
  bool have_vocab = false;
  std::string type;

  size_t size() const { return score.size(); }
  std::string_view piece(uint32_t id) const { return std::string_view(blob).substr(off[id], off[id + 1] - off[id]); }

  void build_index() {
    sorted.clear();
    sorted.reserve(size());
    for (uint32_t i = 0; i < size(); ++i) if (off[i + 1] > off[i]) sorted.push_back(i);  // an empty piece can never match
    std::sort(sorted.begin(), sorted.end(), [&](uint32_t a, uint32_t b) {
      const int c = piece(a).compare(piece(b));
      return c != 0 ? c < 0 : a < b;
    });
    size_t w = 0;
    for (size_t i = 0; i < sorted.size(); ++i)
      if (i + 1 == sorted.size() || piece(sorted[i]) != piece(sorted[i + 1])) sorted[w++] = sorted[i];
    sorted.resize(w);
    min_score = score.empty() ? 0.0 : *std::min_element(score.begin(), score.end());
  }

  // id of the piece with exactly these bytes (the last one when the vocabulary lists it twice), or -1
  int find(std::string_view s) const {
    size_t lo = 0, hi = sorted.size();
    while (lo < hi) {
      const size_t mid = (lo + hi) / 2;
      const int c = piece(sorted[mid]).compare(s);
      if (c == 0) return static_cast<int>(sorted[mid]);
      if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -1;
  }

  // Calls f(length, id) for every piece that is a prefix of text[pos..], shortest first: a trie walk done as repeated range
  // narrowing on the sorted ids (no node array to build or keep in memory).
  template <class F>
  void prefixes(std::string_view text, size_t pos, F&& f) const {
    size_t lo = 0, hi = sorted.size();
    for (size_t d = 0;; ++d) {
      if (d > 0 && lo < hi && piece(sorted[lo]).size() == d) { f(d, sorted[lo]); ++lo; }
      if (pos + d >= text.size() || lo >= hi) return;
      const unsigned char c = static_cast<unsigned char>(text[pos + d]);
      size_t a = lo, b = hi;
      while (a < b) { const size_t m = (a + b) / 2; if (static_cast<unsigned char>(piece(sorted[m])[d]) < c) a = m + 1; else b = m; }
      const size_t first = a;
      b = hi;
      while (a < b) { const size_t m = (a + b) / 2; if (static_cast<unsigned char>(piece(sorted[m])[d]) <= c) a = m + 1; else b = m; }
      lo = first; hi = a;
      if (lo >= hi) return;
    }
  }
};

// Reads the model object at the cursor (on its '{'). With want_vocab false only "type" is looked for (is_unigram_dir).
void parse_model(Cur& c, ModelData& m, bool want_vocab) {
  c.expect('{');
  c.ws();
  if (c.peek() == '}') { ++c.p; return; }
  for (;;) {
    c.ws();
    std::string key;
    parse_string_into(c, key);
    c.expect(':');
    c.ws();
    if (key == "type") {
      parse_string_into(c, m.type);
      if (!want_vocab) return;
    } else if (key == "unk_id") {
      if (c.peek() == 'n') { skip_value(c); m.unk_id = -1; }
      else { const double v = serde_number(c); if (v < 0 || v != std::floor(v)) c.bad("unk_id must be a non-negative integer"); m.unk_id = static_cast<int>(v); }
    } else if (key == "byte_fallback") {
      m.byte_fallback = c.peek() == 't';
      skip_value(c);
    } else if (key == "vocab" && want_vocab) {
      c.expect('[');
      m.have_vocab = true;
      m.off.assign(1, 0);
      m.blob.reserve(1 << 22);
      c.ws();
      if (c.peek() == ']') ++c.p;
      else for (;;) {
        c.expect('[');
        c.ws();
        parse_string_into(c, m.blob);
        if (m.blob.size() > 0xFFFFFFF0u) c.bad("vocabulary too large");
        m.off.push_back(static_cast<uint32_t>(m.blob.size()));
        c.expect(',');
        c.ws();
        m.score.push_back(serde_number(c));
        c.expect(']');
        c.ws();
        const char sep = c.peek(); ++c.p;
        if (sep == ']') break;
        if (sep != ',') c.bad("expected ',' or ']' in the vocabulary");
      }
    } else {
      skip_value(c);
    }
    c.ws();
    const char sep = c.peek(); ++c.p;
    if (sep == '}') return;
    if (sep != ',') c.bad("expected ',' or '}' in the model");
  }
}

struct TopLevel {
  struct Span { const char* b = nullptr; const char* e = nullptr; };
  Span added, normalizer, pre, post, decoder, truncation, version;
  ModelData model;
  bool have_model = false;
};

// Walks the top-level object; small sections are only located (parsed later with the regular parser), the model is parsed in place.
// stop_at_model: return as soon as model.type is known (is_unigram_dir).
void scan_top(Cur& c, TopLevel& t, bool stop_at_model) {
  c.expect('{');
  c.ws();
  if (c.peek() == '}') { ++c.p; return; }
  for (;;) {
    c.ws();
    std::string key;
    parse_string_into(c, key);
    c.expect(':');
    c.ws();
    TopLevel::Span* span = key == "added_tokens" ? &t.added : key == "normalizer" ? &t.normalizer : key == "pre_tokenizer" ? &t.pre
                         : key == "post_processor" ? &t.post : key == "decoder" ? &t.decoder : key == "truncation" ? &t.truncation
                         : key == "version" ? &t.version : nullptr;
    if (key == "model") {
      parse_model(c, t.model, !stop_at_model);
      t.have_model = true;
      if (stop_at_model) return;
    } else {
      const char* b = c.p;
      skip_value(c);
      if (span) { span->b = b; span->e = c.p; }
    }
    c.ws();
    const char sep = c.peek(); ++c.p;
    if (sep == '}') return;
    if (sep != ',') c.bad("expected ',' or '}' at the top level");
  }
}

Json parse_span(const TopLevel::Span& s) { return parse_json(std::string(s.b, s.e)); }

std::string read_prefix(const std::string& path, size_t max_bytes, bool* whole) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail("cannot open " + path);
  const size_t size = static_cast<size_t>(f.tellg());
  const size_t n = std::min(size, max_bytes);
  std::string s(n, '\0');
  f.seekg(0);
  f.read(s.data(), static_cast<std::streamsize>(n));
  if (whole) *whole = n == size;
  return s;
}

}  // namespace

// ---- base64, charsmap ---------------------------------------------------------------------------------------------------------------
std::string base64_decode(std::string_view in) {
  std::string out;
  out.reserve(in.size() / 4 * 3 + 3);
  unsigned acc = 0;
  int bits = 0;
  size_t pad = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(in[i]);
    if (ch == '=') { ++pad; continue; }
    if (pad) fail("base64: data after '=' padding");
    const int v = b64_val(ch);
    if (v < 0) fail("base64: invalid character at offset " + std::to_string(i));
    acc = (acc << 6) | static_cast<unsigned>(v);
    bits += 6;
    if (bits >= 8) { bits -= 8; out += static_cast<char>((acc >> bits) & 0xFF); }
  }
  if (pad > 2 || (bits == 6)) fail("base64: truncated input");
  return out;
}

CharsMap::CharsMap(std::string_view blob) {
  if (blob.size() < 4) fail("precompiled_charsmap is shorter than its header");
  uint32_t trie_bytes;
  std::memcpy(&trie_bytes, blob.data(), 4);  // little endian, like every target of this project
  const size_t units = trie_bytes / 4;       // the Rust crate ignores a trailing partial unit
  if (4 + units * 4 > blob.size()) fail("precompiled_charsmap: trie size exceeds the data");
  units_.resize(units);
  if (units) std::memcpy(units_.data(), blob.data() + 4, units * 4);
  pool_.assign(blob.substr(4 + units * 4));
  if (!utf8_valid(pool_)) fail("precompiled_charsmap: replacement pool is not valid UTF-8");
}

bool CharsMap::first_prefix_value(std::string_view key, uint32_t* value) const {
  if (units_.empty()) return false;
  const size_t n = units_.size();
  auto offset = [](uint32_t u) -> size_t { return static_cast<size_t>(u >> 10) << ((u & (1u << 9)) >> 6); };
  size_t pos = 0;
  uint32_t unit = units_[0];
  pos ^= offset(unit);
  for (unsigned char ch : key) {
    if (ch == 0) break;  // the Rust loop stops at a NUL byte
    pos ^= ch;
    if (pos >= n) return false;
    unit = units_[pos];
    if ((unit & (0x80000000u | 0xFFu)) != ch) return false;
    pos ^= offset(unit);
    if ((unit >> 8) & 1) {
      if (pos >= n) return false;
      *value = units_[pos] & 0x7FFFFFFFu;
      return true;
    }
  }
  return false;
}

bool CharsMap::transform(std::string_view chunk, std::string_view* replacement) const {
  uint32_t idx;
  if (!first_prefix_value(chunk, &idx)) return false;
  if (idx > pool_.size()) return false;
  size_t end = idx;
  while (end < pool_.size() && pool_[end] != 0) ++end;
  *replacement = std::string_view(pool_).substr(idx, end - idx);
  return true;
}

std::vector<size_t> grapheme_cluster_ends(std::string_view s) {
  std::vector<size_t> ends;
  GraphemeState st;
  for (size_t i = 0; i < s.size();) {
    size_t len;
    const unsigned cp = decode_cp(s, i, len);
    const GcCat cat = gc_category(cp);
    if (i > 0 && st.boundary_before(cat)) ends.push_back(i);
    st.push(cp, cat);
    i += len;
  }
  if (!s.empty()) ends.push_back(s.size());
  return ends;
}

std::string CharsMap::normalize(std::string_view s) const {
  std::string out;
  out.reserve(s.size());
  size_t b = 0;
  GraphemeState st;
  auto flush = [&](size_t e) {  // cluster [b, e)
    const std::string_view g = s.substr(b, e - b);
    std::string_view rep;
    if (g.size() < 6 && transform(g, &rep)) { out.append(rep); return; }
    for (size_t i = 0; i < g.size();) {
      size_t len;
      decode_cp(g, i, len);
      const std::string_view part = g.substr(i, len);
      if (transform(part, &rep)) out.append(rep); else out.append(part);
      i += len;
    }
  };
  for (size_t i = 0; i < s.size();) {
    size_t len;
    const unsigned cp = decode_cp(s, i, len);
    const GcCat cat = gc_category(cp);
    if (i > 0 && st.boundary_before(cat)) { flush(i); b = i; }
    st.push(cp, cat);
    i += len;
  }
  if (!s.empty()) flush(s.size());
  return out;
}

// ---- tokenizer ---------------------------------------------------------------------------------------------------------------------------
namespace {

struct NormStep {
  enum Kind { Charsmap, ReplaceRun, ReplaceString } kind = Charsmap;
  std::shared_ptr<CharsMap> map;
  std::string pattern, content;
  size_t min_run = 2;
};

struct AddedToken {
  std::string content;
  int id = 0;
  bool single_word = false, lstrip = false, rstrip = false, normalized = false, special = false;
};

enum class Prepend { Always, First, Never };
struct Metaspace {
  bool present = false;
  std::string replacement = "\xE2\x96\x81";  // U+2581
  Prepend prepend = Prepend::Always;
  bool split = true;
};

bool jbool(const Json* j, bool dflt) { return j && j->type == Json::Type::Bool ? j->b : dflt; }

// Hugging Face's Metaspace deserialiser: add_prefix_space (old) and prepend_scheme/split (new).
Metaspace parse_metaspace(const Json& j, const char* what) {
  Metaspace m;
  m.present = true;
  const Json* r = j.get("replacement");
  if (r && r->type == Json::Type::Str) {
    size_t len = 0;
    if (r->s.empty()) fail(std::string(what) + ": Metaspace replacement is empty");
    decode_cp(r->s, 0, len);
    if (len != r->s.size()) fail(std::string(what) + ": Metaspace replacement must be a single character");
    m.replacement = r->s;
  } else fail(std::string(what) + ": Metaspace needs a string \"replacement\"");
  const Json* ps = j.get("prepend_scheme");
  if (ps && ps->type == Json::Type::Str) {
    if (ps->s == "always") m.prepend = Prepend::Always;
    else if (ps->s == "first") m.prepend = Prepend::First;
    else if (ps->s == "never") m.prepend = Prepend::Never;
    else fail(std::string(what) + ": unknown prepend_scheme \"" + ps->s + "\"");
  }
  const Json* ap = j.get("add_prefix_space");
  if (ap && ap->type == Json::Type::Bool && !ap->b) {
    if (m.prepend != Prepend::Never) fail(std::string(what) + ": add_prefix_space does not match declared prepend_scheme (Hugging Face rejects this file too)");
  }
  m.split = jbool(j.get("split"), true);
  return m;
}

std::string json_type(const Json& j) {
  const Json* t = j.get("type");
  return t && t->type == Json::Type::Str ? t->s : std::string("?");
}

// Replace's regex, limited to what the XLM-R files use: one literal character followed by + or {n,}.
void parse_run_regex(const std::string& re, NormStep& s) {
  size_t len = 0;
  size_t i = 0;
  if (!re.empty() && re[0] == '\\' && re.size() > 1 && !std::isalnum(static_cast<unsigned char>(re[1]))) i = 1;  // \. etc.
  if (i >= re.size()) fail("normalizer: empty Replace regex");
  decode_cp(re, i, len);
  s.pattern = re.substr(i, len);
  const std::string rest = re.substr(i + len);
  if (rest == "+") { s.min_run = 1; return; }
  if (rest.size() >= 4 && rest[0] == '{' && rest.back() == '}' && rest[rest.size() - 2] == ',') {
    const std::string n = rest.substr(1, rest.size() - 3);
    if (!n.empty() && n.find_first_not_of("0123456789") == std::string::npos && std::stoul(n) >= 1) { s.min_run = std::stoul(n); return; }
  }
  fail("normalizer: unsupported Replace regex \"" + re + "\" (supported: a literal character followed by + or {n,}, e.g. \" {2,}\")");
}

void build_normalizer(const Json& j, std::vector<NormStep>& steps) {
  if (j.type == Json::Type::Null) return;
  const std::string type = json_type(j);
  if (type == "Sequence") {
    const Json* list = j.get("normalizers");
    if (!list || list->type != Json::Type::Arr) fail("normalizer: Sequence without \"normalizers\"");
    for (const Json& n : list->a) build_normalizer(n, steps);
  } else if (type == "Precompiled") {
    const Json* b = j.get("precompiled_charsmap");
    if (!b || b->type != Json::Type::Str) fail("normalizer: Precompiled without \"precompiled_charsmap\"");
    NormStep s;
    s.kind = NormStep::Charsmap;
    s.map = std::make_shared<CharsMap>(base64_decode(b->s));
    steps.push_back(std::move(s));
  } else if (type == "Replace") {
    const Json* pat = j.get("pattern");
    const Json* content = j.get("content");
    if (!pat || pat->type != Json::Type::Obj || !content || content->type != Json::Type::Str) fail("normalizer: malformed Replace");
    NormStep s;
    s.content = content->s;
    if (const Json* re = pat->get("Regex")) { s.kind = NormStep::ReplaceRun; parse_run_regex(re->s, s); }
    else if (const Json* str = pat->get("String")) {
      s.kind = NormStep::ReplaceString;
      s.pattern = str->s;
      if (s.pattern.empty()) return;  // replacing nothing is a no-op
    } else fail("normalizer: Replace pattern must be {\"Regex\": ...} or {\"String\": ...}");
    steps.push_back(std::move(s));
  } else {
    fail("unsupported normalizer type \"" + type + "\" (supported: Precompiled, Sequence of Precompiled/Replace, null)");
  }
}

std::string run_step(const NormStep& s, std::string text) {
  if (s.kind == NormStep::Charsmap) return s.map->normalize(text);
  std::string out;
  out.reserve(text.size());
  const std::string& p = s.pattern;
  for (size_t i = 0; i < text.size();) {
    if (text.compare(i, p.size(), p) != 0) { out += text[i++]; continue; }
    size_t j = i, runs = 0;
    while (text.compare(j, p.size(), p) == 0) { j += p.size(); ++runs; if (s.kind == NormStep::ReplaceString) break; }
    if (s.kind == NormStep::ReplaceString || runs >= s.min_run) out += s.content; else out.append(text, i, j - i);
    i = j;
  }
  return out;
}

}  // namespace

struct UnigramTokenizer::Impl {
  ModelData model;
  std::vector<NormStep> norm;
  Metaspace pre, dec;
  bool has_decoder = false;
  std::string dec_unsupported;
  std::vector<AddedToken> added;           // file order
  std::vector<size_t> raw_added, norm_added;  // indices into `added`, by `normalized`
  std::vector<std::string> norm_pattern;   // matching text of norm_added entries (the token's own normalised form)
  std::unordered_map<int, size_t> added_by_id;
  std::unordered_set<std::string> special_set;
  std::vector<int> tpl_pre, tpl_post;
  int max_len_file = 0;
  int total_ids = 0;
  int byte_ids[256];                        // <0xNN> piece ids for byte_fallback, -1 when absent

  std::string normalize(std::string_view text) const {
    std::string cur(text);
    for (const NormStep& s : norm) cur = run_step(s, std::move(cur));
    return cur;
  }

  int token_id(const std::string& content) const {
    for (const AddedToken& a : added) if (a.content == content) return a.id;
    return model.find(content);
  }

  // ---- added tokens: leftmost-longest literal matches (aho-corasick MatchKind::LeftmostLongest in the Rust code) ----------------
  struct Seg { size_t b, e; int tok; };  // tok: index into `added`, -1 for plain text

  std::vector<Seg> split_added(std::string_view text, const std::vector<size_t>& which, const std::vector<std::string>* patterns) const {
    std::vector<Seg> segs;
    if (text.empty()) return segs;
    if (which.empty()) { segs.push_back({0, text.size(), -1}); return segs; }
    const size_t npos = std::string_view::npos;
    std::vector<size_t> next(which.size(), 0);  // next occurrence of each pattern at or after `cursor` (valid once searched)
    std::vector<bool> exhausted(which.size(), false), searched(which.size(), false);
    auto pat = [&](size_t k) -> const std::string& { return patterns ? (*patterns)[k] : added[which[k]].content; };
    size_t cursor = 0, start_offset = 0;
    while (cursor <= text.size()) {
      size_t best = npos, best_len = 0;
      int best_k = -1;
      for (size_t k = 0; k < which.size(); ++k) {
        if (exhausted[k] || pat(k).empty()) continue;
        if (!searched[k] || next[k] < cursor) {
          searched[k] = true;
          next[k] = text.find(pat(k), cursor);
          if (next[k] == npos) { exhausted[k] = true; continue; }
        }
        if (next[k] < best || (next[k] == best && pat(k).size() > best_len)) { best = next[k]; best_len = pat(k).size(); best_k = static_cast<int>(k); }
      }
      if (best_k < 0) break;
      const AddedToken& tok = added[which[best_k]];
      size_t start = best, stop = best + best_len;
      cursor = stop;  // the matcher is non-overlapping whether or not the match is kept
      if (tok.single_word) {
        bool start_space = true, stop_space = true;
        if (start > 0) { size_t j = start - 1; while (j > 0 && (static_cast<unsigned char>(text[j]) & 0xC0) == 0x80) --j; size_t l; start_space = !is_word_cp(decode_cp(text, j, l)); }
        if (stop < text.size()) { size_t l; stop_space = !is_word_cp(decode_cp(text, stop, l)); }
        if (!start_space || !stop_space) continue;
      }
      if (tok.lstrip) {
        size_t i = start;
        while (i > 0) {
          size_t j = i - 1;
          while (j > 0 && (static_cast<unsigned char>(text[j]) & 0xC0) == 0x80) --j;
          size_t l;
          if (!is_space_cp(decode_cp(text, j, l))) break;
          i = j;
        }
        start = std::max(i, start_offset);
      }
      if (tok.rstrip) {
        while (stop < text.size()) { size_t l; if (!is_space_cp(decode_cp(text, stop, l))) break; stop += l; }
      }
      if (start_offset < start) segs.push_back({start_offset, start, -1});
      segs.push_back({start, stop, static_cast<int>(which[best_k])});
      start_offset = stop;
      if (cursor >= text.size()) break;
    }
    if (start_offset != text.size()) segs.push_back({start_offset, text.size(), -1});
    return segs;
  }

  // ---- Unigram -------------------------------------------------------------------------------------------------------------------------
  struct Best { double score = 0; uint32_t start = 0; int id = 0; bool has = false; };

  void unigram_word(std::string_view w, std::vector<int>& out) const {
    const size_t n = w.size();
    std::vector<Best> best(n + 1);
    const double unk_score = model.min_score - 10.0;  // kUnkPenalty
    for (size_t s = 0; s < n;) {
      const double till = best[s].score;
      const unsigned char lead = static_cast<unsigned char>(w[s]);
      const size_t mblen = lead < 0x80 ? 1 : lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : 2;
      bool single = false;
      model.prefixes(w, s, [&](size_t len, uint32_t id) {
        Best& t = best[s + len];
        const double cand = model.score[id] + till;
        if (!t.has || cand > t.score) { t.score = cand; t.start = static_cast<uint32_t>(s); t.id = static_cast<int>(id); t.has = true; }
        if (len == mblen) single = true;
      });
      if (!single) {
        if (model.unk_id < 0) { size_t l; char buf[16]; std::snprintf(buf, sizeof buf, "U+%04X", decode_cp(w, s, l)); fail(std::string("character ") + buf + " is not in the vocabulary and the model has no unk_id"); }
        Best& t = best[s + mblen];
        const double cand = unk_score + till;
        if (!t.has || cand > t.score) { t.score = cand; t.start = static_cast<uint32_t>(s); t.id = model.unk_id; t.has = true; }
      }
      s += mblen;
    }
    // Backtrack; runs of unknown nodes are fused into one string (HF fuse_unk), which is then looked up as a whole.
    std::vector<int> rev;
    size_t end = n, unk_end = 0;
    bool in_unk = false;
    auto flush_unk = [&](size_t begin) {
      const std::string_view str = w.substr(begin, unk_end - begin);
      int id = model.find(str);
      if (id >= 0) { rev.push_back(id); in_unk = false; return; }
      if (model.byte_fallback) {
        std::vector<int> ids;
        for (size_t k = str.size(); k-- > 0;) { const int b = byte_ids[static_cast<unsigned char>(str[k])]; if (b < 0) { ids.clear(); break; } ids.push_back(b); }
        if (ids.size() == str.size()) { rev.insert(rev.end(), ids.begin(), ids.end()); in_unk = false; return; }  // already reversed
      }
      rev.push_back(model.unk_id);
      in_unk = false;
    };
    while (end > 0) {
      const Best& b = best[end];
      if (b.id == model.unk_id) {
        if (!in_unk) { in_unk = true; unk_end = end; }
      } else {
        if (in_unk) flush_unk(end);  // the run is [end, unk_end)
        rev.push_back(b.id);
      }
      end = b.start;
    }
    if (in_unk) flush_unk(0);
    out.insert(out.end(), rev.rbegin(), rev.rend());
  }

  // Metaspace: spaces -> replacement, optional prefix, then split before every replacement character (kept with what follows).
  void metaspace_and_model(std::string_view piece, bool is_first, std::vector<int>& out) const {
    if (!pre.present) { unigram_word(piece, out); return; }
    std::string s;
    s.reserve(piece.size() + 3);
    for (char ch : piece) { if (ch == ' ') s += pre.replacement; else s += ch; }
    const bool starts = s.compare(0, pre.replacement.size(), pre.replacement) == 0;
    if (!starts && (pre.prepend == Prepend::Always || (pre.prepend == Prepend::First && is_first))) s.insert(0, pre.replacement);
    if (!pre.split) { unigram_word(s, out); return; }
    const std::string& r = pre.replacement;
    auto is_delim = [&](size_t i) { return s.compare(i, r.size(), r) == 0; };
    for (size_t i = 0; i < s.size();) {
      size_t j = i;
      if (is_delim(i)) {
        j = i + r.size();
        if (j < s.size() && !is_delim(j)) while (j < s.size() && !is_delim(j)) ++j;
      } else {
        while (j < s.size() && !is_delim(j)) ++j;
      }
      unigram_word(std::string_view(s).substr(i, j - i), out);
      i = j;
    }
  }

  std::vector<int> encode(std::string_view text_in) const {
    std::string clean;
    std::string_view text = text_in;
    if (!utf8_valid(text)) { clean = sanitize_utf8(text); text = clean; }
    std::vector<int> ids;
    const std::vector<Seg> raw = split_added(text, raw_added, nullptr);
    for (const Seg& rs : raw) {
      if (rs.tok >= 0) { ids.push_back(added[rs.tok].id); continue; }
      const std::string normed = normalize(text.substr(rs.b, rs.e - rs.b));
      const std::vector<Seg> segs = split_added(normed, norm_added, &norm_pattern);
      for (const Seg& s : segs) {
        if (s.tok >= 0) { ids.push_back(added[s.tok].id); continue; }
        metaspace_and_model(std::string_view(normed).substr(s.b, s.e - s.b), rs.b == 0 && s.b == 0, ids);
      }
    }
    return ids;
  }

  const std::string* id_to_token(int id, std::string& scratch) const {
    auto it = added_by_id.find(id);
    if (it != added_by_id.end()) return &added[it->second].content;
    if (id >= 0 && static_cast<size_t>(id) < model.size()) { scratch.assign(model.piece(static_cast<uint32_t>(id))); return &scratch; }
    return nullptr;
  }
};

// ---- loading ----------------------------------------------------------------------------------------------------------------------------------
namespace {

void configure(UnigramTokenizer::Impl& im, TopLevel& top) {
  if (top.version.b) {
    const Json v = parse_span(top.version);
    if (v.type == Json::Type::Str && v.s != "1.0") fail("unknown tokenizer.json version \"" + v.s + "\"");
  }
  if (!top.have_model) fail("tokenizer.json has no \"model\"");
  ModelData& m = top.model;
  if (m.type != "Unigram") fail("model.type is \"" + m.type + "\", not \"Unigram\" (use io::Tokenizer for byte-level BPE models)");
  if (!m.have_vocab) fail("model has no \"vocab\"");
  if (m.size() == 0) fail("the vocabulary is empty");
  if (m.unk_id >= 0 && static_cast<size_t>(m.unk_id) >= m.size()) fail("unk_id is larger than the vocabulary size");
  m.build_index();
  im.model = std::move(m);

  if (top.normalizer.b) build_normalizer(parse_span(top.normalizer), im.norm);

  if (top.pre.b) {
    const Json j = parse_span(top.pre);
    if (j.type != Json::Type::Null) {
      if (json_type(j) != "Metaspace") fail("unsupported pre_tokenizer type \"" + json_type(j) + "\" (supported: Metaspace, null)");
      im.pre = parse_metaspace(j, "pre_tokenizer");
    }
  }
  if (top.decoder.b) {
    const Json j = parse_span(top.decoder);
    if (j.type != Json::Type::Null) {
      im.has_decoder = true;
      if (json_type(j) == "Metaspace") im.dec = parse_metaspace(j, "decoder");
      else { im.dec_unsupported = json_type(j); }
    }
  }

  // Added tokens get ids the way HF's AddedVocabulary does: the model's id when the model has the string, else a fresh one.
  if (top.added.b) {
    const Json list = parse_span(top.added);
    if (list.type != Json::Type::Null) {
      if (list.type != Json::Type::Arr) fail("added_tokens must be an array");
      long next_id = static_cast<long>(im.model.size());
      long max_added = -1;
      for (const Json& t : list.a) {
        const Json* c = t.get("content");
        if (!c || c->type != Json::Type::Str) fail("added_tokens entry without \"content\"");
        if (c->s.empty()) continue;
        AddedToken a;
        a.content = c->s;
        a.single_word = jbool(t.get("single_word"), false);
        a.lstrip = jbool(t.get("lstrip"), false);
        a.rstrip = jbool(t.get("rstrip"), false);
        a.normalized = jbool(t.get("normalized"), false);
        a.special = jbool(t.get("special"), false);
        bool dup = false;
        for (AddedToken& old : im.added) if (old.content == a.content) { a.id = old.id; old = a; dup = true; break; }  // later entry replaces
        if (!dup) {
          const int mid = im.model.find(a.content);
          if (mid >= 0) a.id = mid;
          else {
            if (next_id <= max_added) next_id = max_added + 1;
            a.id = static_cast<int>(next_id++);
          }
          im.added.push_back(a);
        }
        max_added = std::max<long>(max_added, a.id);
      }
    }
  }
  int top_id = static_cast<int>(im.model.size());
  for (size_t i = 0; i < im.added.size(); ++i) {
    const AddedToken& a = im.added[i];
    im.added_by_id[a.id] = i;
    top_id = std::max(top_id, a.id + 1);
    if (a.special) im.special_set.insert(a.content);
    if (a.normalized) {
      im.norm_added.push_back(i);
      im.norm_pattern.push_back(im.normalize(a.content));
    } else im.raw_added.push_back(i);
  }
  im.total_ids = top_id;

  for (int b = 0; b < 256; ++b) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "<0x%02X>", b);
    im.byte_ids[b] = im.model.find(buf);
  }

  if (top.post.b) {
    const Json j = parse_span(top.post);
    if (j.type != Json::Type::Null) {
      const std::string type = json_type(j);
      if (type == "TemplateProcessing") {
        const Json* single = j.get("single");
        const Json* specials = j.get("special_tokens");
        if (!single || single->type != Json::Type::Arr) fail("post_processor: TemplateProcessing without \"single\"");
        bool seen_a = false;
        for (const Json& item : single->a) {
          if (const Json* st = item.get("SpecialToken")) {
            const Json* id = st->get("id");
            const Json* entry = id && specials ? specials->get(id->s) : nullptr;
            const Json* ids = entry ? entry->get("ids") : nullptr;
            if (!ids || ids->type != Json::Type::Arr) fail("post_processor: template token \"" + (id ? id->s : std::string("?")) + "\" is missing from special_tokens");
            for (const Json& v : ids->a) (seen_a ? im.tpl_post : im.tpl_pre).push_back(static_cast<int>(v.n));
          } else if (const Json* sq = item.get("Sequence")) {
            const Json* id = sq->get("id");
            if (!id || id->s != "A" || seen_a) fail("post_processor: the single template must contain $A exactly once");
            seen_a = true;
          } else fail("post_processor: unsupported template item");
        }
        if (!seen_a) fail("post_processor: the single template has no $A");
      } else if (type == "RobertaProcessing" || type == "BertProcessing") {
        const Json* sep = j.get("sep");
        const Json* cls = j.get("cls");
        if (!sep || !cls || sep->a.size() != 2 || cls->a.size() != 2) fail("post_processor: " + type + " needs sep and cls");
        im.tpl_pre.push_back(static_cast<int>(cls->a[1].n));
        im.tpl_post.push_back(static_cast<int>(sep->a[1].n));
      } else {
        fail("unsupported post_processor type \"" + type + "\" (supported: TemplateProcessing, RobertaProcessing, BertProcessing, null)");
      }
    }
  }
  if (top.truncation.b) {
    const Json j = parse_span(top.truncation);
    if (j.type == Json::Type::Obj) im.max_len_file = static_cast<int>(j.num("max_length", 0));
  }
}

}  // namespace

UnigramTokenizer UnigramTokenizer::from_json(std::string_view json) {
  TopLevel top;
  try {
    Cur c{json.data(), json.data() + json.size()};
    scan_top(c, top, false);
  } catch (const Truncated&) {
    fail("tokenizer.json ends in the middle of a value");
  }
  auto im = std::make_shared<Impl>();
  configure(*im, top);
  return UnigramTokenizer(std::move(im));
}

UnigramTokenizer UnigramTokenizer::from_dir(const std::string& dir) {
  const std::string path = dir + "/tokenizer.json";
  bool whole = false;
  const std::string text = read_prefix(path, std::numeric_limits<size_t>::max(), &whole);
  return from_json(text);
}

bool is_unigram_dir(const std::string& dir) {
  const std::string path = dir + "/tokenizer.json";
  size_t limit = 1 << 20;
  for (;;) {
    bool whole = false;
    std::string text;
    try { text = read_prefix(path, limit, &whole); } catch (const std::exception&) { return false; }  // missing file
    try {
      TopLevel top;
      Cur c{text.data(), text.data() + text.size()};
      scan_top(c, top, true);
      return top.have_model && top.model.type == "Unigram";
    } catch (const Truncated&) {
      if (whole) return false;  // cut off in the middle of a value: not a usable file
      limit *= 4;               // the model object comes later in the file than the part read so far
    } catch (const std::exception&) {
      return false;
    }
  }
}

std::vector<int> UnigramTokenizer::encode(const std::string& text) const { return p_->encode(text); }

std::vector<int> UnigramTokenizer::encode_for_model(const std::string& text, int max_len) const {
  const size_t extra = p_->tpl_pre.size() + p_->tpl_post.size();
  if (max_len < 0 || static_cast<size_t>(max_len) < extra)
    throw std::runtime_error("unigram tokenizer: max_len " + std::to_string(max_len) + " cannot hold the " + std::to_string(extra) + " special tokens of the template");
  std::vector<int> ids = p_->encode(text);
  const size_t room = static_cast<size_t>(max_len) - extra;
  if (ids.size() > room) ids.resize(room);
  std::vector<int> out(p_->tpl_pre);
  out.insert(out.end(), ids.begin(), ids.end());
  out.insert(out.end(), p_->tpl_post.begin(), p_->tpl_post.end());
  return out;
}

std::string UnigramTokenizer::decode(const std::vector<int>& ids, bool skip_special_tokens) const {
  const Impl& im = *p_;
  if (!im.dec_unsupported.empty()) throw std::runtime_error("unigram tokenizer: unsupported decoder type \"" + im.dec_unsupported + "\" (supported: Metaspace, null)");
  std::vector<std::string> tokens;
  std::string scratch;
  for (int id : ids) {
    const std::string* t = im.id_to_token(id, scratch);
    if (!t) continue;
    if (skip_special_tokens && im.special_set.count(*t)) continue;
    tokens.push_back(*t);
  }
  std::string out;
  if (!im.has_decoder) {
    for (size_t i = 0; i < tokens.size(); ++i) { if (i) out += ' '; out += tokens[i]; }
    return out;
  }
  const std::string& r = im.dec.replacement;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const std::string& t = tokens[i];
    for (size_t k = 0; k < t.size();) {
      if (t.compare(k, r.size(), r) == 0) {
        if (!(i == 0 && im.dec.prepend != Prepend::Never)) out += ' ';
        k += r.size();
      } else out += t[k++];
    }
  }
  return out;
}

std::string UnigramTokenizer::normalize(const std::string& text) const {
  return p_->normalize(utf8_valid(text) ? text : sanitize_utf8(text));
}
int UnigramTokenizer::vocab_size() const { return p_->total_ids; }
int UnigramTokenizer::cls_id() const { return p_->token_id("<s>"); }
int UnigramTokenizer::sep_id() const { return p_->token_id("</s>"); }
int UnigramTokenizer::pad_id() const { return p_->token_id("<pad>"); }
int UnigramTokenizer::unk_id() const { return p_->model.unk_id; }
int UnigramTokenizer::truncation_max_length() const { return p_->max_len_file; }

}  // namespace aic::io
