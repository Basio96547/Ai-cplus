#include "io/wordpiece.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "io/json.h"

namespace aic::io {

// ================================================================================================
// Unicode helpers
// ================================================================================================
namespace wp {
namespace {
#include "io/wordpiece_tables.inc"

template <size_t N>
bool in_ranges(const unsigned (&t)[N][2], unsigned cp) {
  if (cp < t[0][0] || cp > t[N - 1][1]) return false;
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < t[mid][0]) hi = mid;
    else if (cp > t[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

unsigned ccc(char32_t c) {
  constexpr size_t N = sizeof(kWpCcc) / sizeof(kWpCcc[0]);
  if (c < kWpCcc[0][0] || c > kWpCcc[N - 1][1]) return 0;
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (c < kWpCcc[mid][0]) hi = mid;
    else if (c > kWpCcc[mid][1]) lo = mid + 1;
    else return kWpCcc[mid][2];
  }
  return 0;
}

constexpr char32_t kSBase = 0xAC00, kLBase = 0x1100, kVBase = 0x1161, kTBase = 0x11A7;
constexpr char32_t kLCount = 19, kVCount = 21, kTCount = 28, kNCount = kVCount * kTCount, kSCount = kLCount * kNCount;

void push_decomposition(std::u32string& out, char32_t c) {
  if (c >= kSBase && c < kSBase + kSCount) {  // Hangul syllable -> conjoining jamo
    const char32_t s = c - kSBase;
    out.push_back(kLBase + s / kNCount);
    out.push_back(kVBase + (s % kNCount) / kTCount);
    if (s % kTCount) out.push_back(kTBase + s % kTCount);
    return;
  }
  const WpDecomp* b = std::begin(kWpNfd);
  const WpDecomp* e = std::end(kWpNfd);
  const WpDecomp* it = std::lower_bound(b, e, static_cast<unsigned>(c), [](const WpDecomp& d, unsigned v) { return d.cp < v; });
  if (it == e || it->cp != c) { out.push_back(c); return; }
  for (unsigned k = 0; k < it->len; ++k) out.push_back(kWpNfdPool[it->off + k]);
}

// Canonical ordering: inside every run of non-starters, stable by combining class. Runs are tiny in real text (insertion
// sort); a hostile run of 100k marks must not turn quadratic, so long runs use a stable sort.
void reorder(std::u32string& s) {
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    if (ccc(s[i]) == 0) { ++i; continue; }
    size_t j = i + 1;
    while (j < n && ccc(s[j]) != 0) ++j;
    if (j - i > 32) {
      std::vector<std::pair<unsigned, char32_t>> run;
      run.reserve(j - i);
      for (size_t a = i; a < j; ++a) run.emplace_back(ccc(s[a]), s[a]);
      std::stable_sort(run.begin(), run.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
      for (size_t a = i; a < j; ++a) s[a] = run[a - i].second;
    } else {
      for (size_t a = i + 1; a < j; ++a) {
        const char32_t c = s[a];
        const unsigned k = ccc(c);
        size_t b = a;
        while (b > i && ccc(s[b - 1]) > k) { s[b] = s[b - 1]; --b; }
        s[b] = c;
      }
    }
    i = j;
  }
}

char32_t compose_pair(char32_t a, char32_t b) {
  if (a >= kLBase && a < kLBase + kLCount && b >= kVBase && b < kVBase + kVCount)
    return kSBase + ((a - kLBase) * kVCount + (b - kVBase)) * kTCount;
  if (a >= kSBase && a < kSBase + kSCount && (a - kSBase) % kTCount == 0 && b > kTBase && b < kTBase + kTCount) return a + (b - kTBase);
  const unsigned (*e)[3] = std::end(kWpComp);
  const unsigned (*it)[3] = std::lower_bound(std::begin(kWpComp), e, std::pair<unsigned, unsigned>(a, b),
                                             [](const unsigned (&t)[3], const std::pair<unsigned, unsigned>& v) { return t[0] != v.first ? t[0] < v.first : t[1] < v.second; });
  if (it != e && (*it)[0] == a && (*it)[1] == b) return (*it)[2];
  return 0;
}

}  // namespace

std::u32string utf8_to_u32(const std::string& s) {
  std::u32string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b = static_cast<unsigned char>(s[i++]);
    if (b < 0x80) { out.push_back(b); continue; }
    unsigned need, lo = 0x80, hi = 0xBF;
    char32_t cp;
    if (b >= 0xC2 && b <= 0xDF) { need = 1; cp = b & 0x1F; }
    else if (b >= 0xE0 && b <= 0xEF) { need = 2; cp = b & 0x0F; if (b == 0xE0) lo = 0xA0; if (b == 0xED) hi = 0x9F; }
    else if (b >= 0xF0 && b <= 0xF4) { need = 3; cp = b & 0x07; if (b == 0xF0) lo = 0x90; if (b == 0xF4) hi = 0x8F; }
    else { out.push_back(0xFFFD); continue; }
    bool ok = true;
    for (unsigned k = 0; k < need; ++k) {
      if (i >= n) { ok = false; break; }
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if (c < lo || c > hi) { ok = false; break; }  // the offending byte is not consumed: it starts the next sequence
      cp = (cp << 6) | (c & 0x3F);
      lo = 0x80; hi = 0xBF;
      ++i;
    }
    out.push_back(ok ? cp : 0xFFFD);
  }
  return out;
}

void append_utf8(std::string& out, char32_t c) {
  if (c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
  if (c < 0x80) out += static_cast<char>(c);
  else if (c < 0x800) { out += static_cast<char>(0xC0 | (c >> 6)); out += static_cast<char>(0x80 | (c & 0x3F)); }
  else if (c < 0x10000) { out += static_cast<char>(0xE0 | (c >> 12)); out += static_cast<char>(0x80 | ((c >> 6) & 0x3F)); out += static_cast<char>(0x80 | (c & 0x3F)); }
  else { out += static_cast<char>(0xF0 | (c >> 18)); out += static_cast<char>(0x80 | ((c >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((c >> 6) & 0x3F)); out += static_cast<char>(0x80 | (c & 0x3F)); }
}

std::string u32_to_utf8(const std::u32string& s) {
  std::string out;
  out.reserve(s.size());
  for (char32_t c : s) append_utf8(out, c);
  return out;
}

bool valid_utf8(const std::string& s) {
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b = static_cast<unsigned char>(s[i++]);
    if (b < 0x80) continue;
    unsigned need, lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b >= 0xE0 && b <= 0xEF) { need = 2; if (b == 0xE0) lo = 0xA0; if (b == 0xED) hi = 0x9F; }
    else if (b >= 0xF0 && b <= 0xF4) { need = 3; if (b == 0xF0) lo = 0x90; if (b == 0xF4) hi = 0x8F; }
    else return false;
    for (unsigned k = 0; k < need; ++k, ++i) {
      if (i >= n) return false;
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if (c < lo || c > hi) return false;
      lo = 0x80; hi = 0xBF;
    }
  }
  return true;
}

bool is_whitespace(char32_t c) {
  if (c < 0x80) return c == ' ' || (c >= 9 && c <= 13);
  return std::binary_search(std::begin(kWpSpace), std::end(kWpSpace), static_cast<unsigned>(c));
}
bool is_bert_punct(char32_t c) {
  if (c < 128) return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
  return in_ranges(kWpPunct, c);
}
bool is_removed_control(char32_t c) {
  if (c >= 0x20 && c < 0x7F) return false;
  return in_ranges(kWpRemove, c);
}
bool is_cjk(char32_t c) { return c >= 0x3400 && in_ranges(kWpCjk, c); }
bool is_strip_mark(char32_t c) { return in_ranges(kWpMark, c); }
bool is_mark(char32_t c) { return in_ranges(kWpMarkAll, c); }

std::u32string nfd(const std::u32string& s) {
  std::u32string out;
  out.reserve(s.size());
  for (char32_t c : s) {
    if (c < 0xC0) out.push_back(c);
    else push_decomposition(out, c);
  }
  reorder(out);
  return out;
}

std::u32string nfc(const std::u32string& in) {
  const std::u32string d = nfd(in);
  std::u32string out;
  out.reserve(d.size());
  size_t starter = std::u32string::npos;  // index in `out` of the last starter
  for (char32_t c : d) {
    const unsigned k = ccc(c);
    if (starter != std::u32string::npos) {
      // c is blocked from the starter when a character between them has combining class 0 or >= c's; `out` is in
      // canonical order, so only the last character can block it
      const bool adjacent = starter + 1 == out.size();
      if (adjacent || ccc(out.back()) < k) {
        const char32_t comp = compose_pair(out[starter], c);
        if (comp) { out[starter] = comp; continue; }
      }
    }
    if (k == 0) starter = out.size();
    out.push_back(c);
  }
  return out;
}

std::u32string lowercase(const std::u32string& s) {
  std::u32string out;
  out.reserve(s.size());
  constexpr size_t N = sizeof(kWpLower) / sizeof(kWpLower[0]);
  for (char32_t c : s) {
    if (c < 0x80) { out.push_back(c >= 'A' && c <= 'Z' ? c + 32 : c); continue; }
    if (c == 0x130) { out.push_back('i'); out.push_back(0x307); continue; }  // the one multi-character lower-casing
    const WpLowerRun* it = std::upper_bound(std::begin(kWpLower), std::begin(kWpLower) + N, static_cast<unsigned>(c),
                                            [](unsigned v, const WpLowerRun& r) { return v < r.lo; });
    if (it != std::begin(kWpLower)) {
      --it;
      if (c <= it->hi && (c - it->lo) % it->stride == 0) { out.push_back(static_cast<char32_t>(static_cast<int>(c) + it->delta)); continue; }
    }
    out.push_back(c);
  }
  return out;
}

}  // namespace wp

// ================================================================================================
// JSON reading: a bounds-checked reader (the generic parse_json assumes well-formed input) that can also stream the
// vocabulary without building a DOM of 100k entries.
// ================================================================================================
namespace {

constexpr int kMaxDepth = 64;

struct Reader {
  const char* const b;
  const char* const e;
  const char* p;
  const char* what;  // file name used in messages
  Reader(const std::string& s, const char* w) : b(s.data()), e(s.data() + s.size()), p(s.data()), what(w) {}

  [[noreturn]] void fail(const std::string& m) const {
    throw std::runtime_error(std::string(what) + ": " + m + " (at byte " + std::to_string(p - b) + ")");
  }
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r')) ++p; }
  bool at_end() const { return p >= e; }
  char peek() { ws(); return p < e ? *p : '\0'; }
  bool take(char c) { ws(); if (p < e && *p == c) { ++p; return true; } return false; }
  void expect(char c) { if (!take(c)) fail(std::string("expected '") + c + "'"); }

  static void put_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += static_cast<char>(cp);
    else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  }
  unsigned hex4() {
    if (e - p < 4) fail("truncated \\u escape");
    unsigned v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
      else fail("bad hex digit in \\u escape");
    }
    return v;
  }
  // Reads a string whose opening quote is next; appends the decoded text to out.
  void string_into(std::string& out) {
    ws();
    if (p >= e || *p != '"') fail("expected a string");
    ++p;
    for (;;) {
      if (p >= e) fail("unterminated string");
      const char* q = p;
      while (q < e && *q != '"' && *q != '\\') ++q;
      out.append(p, static_cast<size_t>(q - p));
      p = q;
      if (p >= e) fail("unterminated string");
      if (*p == '"') { ++p; return; }
      ++p;  // backslash
      if (p >= e) fail("dangling escape");
      const char c = *p++;
      switch (c) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case '"': case '\\': case '/': out += c; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00) {
            if (e - p < 6 || p[0] != '\\' || p[1] != 'u') fail("lone surrogate in a \\u escape");
            p += 2;
            const unsigned lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("lone surrogate in a \\u escape");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("lone surrogate in a \\u escape");
          }
          put_utf8(out, cp);
          break;
        }
        default: fail(std::string("bad escape \\") + c);
      }
    }
  }
  std::string string() { std::string s; string_into(s); return s; }

  void skip_value(int depth) {
    if (depth > kMaxDepth) fail("nesting too deep");
    const char c = peek();
    if (c == '{') {
      ++p;
      if (take('}')) return;
      for (;;) {
        std::string scratch; string_into(scratch);
        expect(':');
        skip_value(depth + 1);
        if (take(',')) continue;
        expect('}');
        return;
      }
    } else if (c == '[') {
      ++p;
      if (take(']')) return;
      for (;;) {
        skip_value(depth + 1);
        if (take(',')) continue;
        expect(']');
        return;
      }
    } else if (c == '"') {
      std::string scratch; string_into(scratch);
    } else {
      number_or_literal();
    }
  }
  // true / false / null / a number; returns the number (0 for the literals)
  double number_or_literal(Json::Type* type = nullptr, bool* bval = nullptr) {
    ws();
    if (p >= e) fail("unexpected end of input");
    auto lit = [&](const char* s, size_t n) { if (static_cast<size_t>(e - p) >= n && std::memcmp(p, s, n) == 0) { p += n; return true; } return false; };
    if (lit("true", 4)) { if (type) *type = Json::Type::Bool; if (bval) *bval = true; return 1; }
    if (lit("false", 5)) { if (type) *type = Json::Type::Bool; if (bval) *bval = false; return 0; }
    if (lit("null", 4)) { if (type) *type = Json::Type::Null; return 0; }
    const char* q = p;
    if (q < e && *q == '-') ++q;
    const char* d = q;
    while (q < e && *q >= '0' && *q <= '9') ++q;
    if (q == d) fail("unexpected character");
    if (q < e && *q == '.') { ++q; while (q < e && *q >= '0' && *q <= '9') ++q; }
    if (q < e && (*q == 'e' || *q == 'E')) {
      ++q;
      if (q < e && (*q == '+' || *q == '-')) ++q;
      while (q < e && *q >= '0' && *q <= '9') ++q;
    }
    const std::string num(p, static_cast<size_t>(q - p));
    p = q;
    if (type) *type = Json::Type::Num;
    return std::strtod(num.c_str(), nullptr);
  }
  // A small value as a DOM (everything except the vocabulary).
  Json value(int depth) {
    if (depth > kMaxDepth) fail("nesting too deep");
    Json j;
    const char c = peek();
    if (c == '{') {
      ++p;
      j.type = Json::Type::Obj;
      if (take('}')) return j;
      for (;;) {
        std::string k = string();
        expect(':');
        Json v = value(depth + 1);
        j.o.push_back(Member{std::move(k), std::move(v)});
        if (take(',')) continue;
        expect('}');
        return j;
      }
    }
    if (c == '[') {
      ++p;
      j.type = Json::Type::Arr;
      if (take(']')) return j;
      for (;;) {
        j.a.push_back(value(depth + 1));
        if (take(',')) continue;
        expect(']');
        return j;
      }
    }
    if (c == '"') { j.type = Json::Type::Str; j.s = string(); return j; }
    Json::Type t = Json::Type::Num;
    bool bv = false;
    j.n = number_or_literal(&t, &bv);
    j.type = t;
    j.b = bv;
    return j;
  }
};

const Json* member(const Json& o, const char* k) { return o.get(k); }
bool is_null(const Json* j) { return !j || j->type == Json::Type::Null; }

bool get_bool(const Json& o, const char* key, bool dflt, const char* ctx) {
  const Json* j = member(o, key);
  if (is_null(j)) return dflt;
  if (j->type != Json::Type::Bool) throw std::runtime_error(std::string("wordpiece: ") + ctx + "." + key + " must be true or false");
  return j->b;
}
std::string type_of(const Json& o, const char* ctx) {
  const Json* t = member(o, "type");
  if (!t || t->type != Json::Type::Str) throw std::runtime_error(std::string("wordpiece: ") + ctx + " has no \"type\"");
  return t->s;
}

// ================================================================================================
// Vocabulary: one string pool + open-addressing hash table over (offset, length) entries.
// ================================================================================================
constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;
inline uint64_t hash_step(uint64_t h, unsigned char c) { return (h ^ c) * kFnvPrime; }
inline uint64_t hash_final(uint64_t h) { h ^= h >> 32; h *= 0x9E3779B97F4A7C15ull; return h ^ (h >> 29); }

struct Vocab {
  struct Ent { uint32_t off, len; int32_t id; uint64_t hash; };
  std::string pool;
  std::vector<Ent> ents;
  std::vector<uint32_t> slots;  // entry index + 1, 0 = empty; size is a power of two
  size_t max_bytes = 0;         // longest token in bytes

  Vocab() : slots(1u << 12, 0) {}
  std::string_view view(const Ent& en) const { return std::string_view(pool.data() + en.off, en.len); }

  // the entry index of `key` (hash already finalised), or -1
  int64_t find(uint64_t h, const char* key, size_t len) const {
    const size_t mask = slots.size() - 1;
    for (size_t i = static_cast<size_t>(h) & mask;; i = (i + 1) & mask) {
      const uint32_t s = slots[i];
      if (!s) return -1;
      const Ent& en = ents[s - 1];
      if (en.hash == h && en.len == len && std::memcmp(pool.data() + en.off, key, len) == 0) return s - 1;
    }
  }
  void grow() {
    std::vector<uint32_t> ns(slots.size() * 2, 0);
    const size_t mask = ns.size() - 1;
    for (uint32_t k = 0; k < ents.size(); ++k) {
      size_t i = static_cast<size_t>(ents[k].hash) & mask;
      while (ns[i]) i = (i + 1) & mask;
      ns[i] = k + 1;
    }
    slots.swap(ns);
  }
  // a later duplicate replaces the id of the earlier one (as a hash map insert does in Python and Rust)
  void add(const std::string& tok, int id) {
    uint64_t h = kFnvOffset;
    for (unsigned char c : tok) h = hash_step(h, c);
    h = hash_final(h);
    const int64_t at = find(h, tok.data(), tok.size());
    if (at >= 0) { ents[static_cast<size_t>(at)].id = id; return; }
    if (pool.size() + tok.size() > 0xFFFFFFF0u) throw std::runtime_error("wordpiece: vocabulary is larger than 4 GB");
    if ((ents.size() + 1) * 2 > slots.size()) grow();
    Ent en{static_cast<uint32_t>(pool.size()), static_cast<uint32_t>(tok.size()), id, h};
    pool += tok;
    ents.push_back(en);
    const size_t mask = slots.size() - 1;
    size_t i = static_cast<size_t>(h) & mask;
    while (slots[i]) i = (i + 1) & mask;
    slots[i] = static_cast<uint32_t>(ents.size());
    max_bytes = std::max(max_bytes, tok.size());
  }
  int id_of(const std::string& tok) const {
    uint64_t h = kFnvOffset;
    for (unsigned char c : tok) h = hash_step(h, c);
    const int64_t at = find(hash_final(h), tok.data(), tok.size());
    return at < 0 ? -1 : ents[static_cast<size_t>(at)].id;
  }
};

// ------------------------------------------------------------------------------------------------
enum class NormKind { Bert, Nfd, Nfc, Lowercase, StripAccents, Strip };
struct NormStep {
  NormKind kind = NormKind::Bert;
  bool clean = true, chinese = true, strip = false, lower = true;  // BertNormalizer (strip is already resolved)
  bool left = true, right = true;                                   // Strip
};

struct Added {
  std::string content;
  int id = -1;
  bool special = false, normalized = false, lstrip = false, rstrip = false;
};

// Leftmost-longest literal matcher (what Aho-Corasick with MatchKind::LeftmostLongest gives).
struct Matcher {
  std::vector<std::string> pats;
  std::vector<int> owner;               // index into Impl::added
  std::vector<int> by_byte[256];        // pattern indices by first byte, longest first
  bool empty() const { return pats.empty(); }
  void add(std::string pat, int added_idx) {
    if (pat.empty()) return;
    for (const std::string& q : pats) if (q == pat) return;
    pats.push_back(std::move(pat));
    owner.push_back(added_idx);
  }
  void build() {
    for (auto& v : by_byte) v.clear();
    for (size_t i = 0; i < pats.size(); ++i) by_byte[static_cast<unsigned char>(pats[i][0])].push_back(static_cast<int>(i));
    for (auto& v : by_byte)
      std::stable_sort(v.begin(), v.end(), [&](int x, int y) { return pats[static_cast<size_t>(x)].size() > pats[static_cast<size_t>(y)].size(); });
  }
  bool next(const std::string& text, size_t from, size_t& b, size_t& en, int& which) const {
    for (size_t i = from; i < text.size(); ++i) {
      for (int pi : by_byte[static_cast<unsigned char>(text[i])]) {
        const std::string& s = pats[static_cast<size_t>(pi)];
        if (text.size() - i >= s.size() && std::memcmp(text.data() + i, s.data(), s.size()) == 0) { b = i; en = i + s.size(); which = owner[static_cast<size_t>(pi)]; return true; }
      }
    }
    return false;
  }
};

struct Piece { bool added; int idx; size_t b, e; };

// Start of the last character before `pos` in valid UTF-8.
size_t prev_char_start(const std::string& t, size_t pos) {
  size_t q = pos - 1;
  while (q > 0 && (static_cast<unsigned char>(t[q]) & 0xC0) == 0x80) --q;
  return q;
}
// The code point at pos of valid UTF-8 (len = its byte length).
char32_t char_at(const std::string& t, size_t pos, size_t& len) {
  const unsigned char c = static_cast<unsigned char>(t[pos]);
  len = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
  if (len == 1 || pos + len > t.size()) return c < 0x80 ? c : 0xFFFD;
  char32_t cp = c & (0xFF >> (len + 1));
  for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(t[pos + k]) & 0x3F);
  return cp;
}

enum class PieceKind { Special, SeqA, SeqB };
struct TemplatePiece { PieceKind kind; std::vector<int> ids; int type_id; };
using Template = std::vector<TemplatePiece>;

}  // namespace

// ================================================================================================
// The tokenizer
// ================================================================================================
struct WordPieceTokenizer::Impl {
  Vocab vocab;
  std::vector<int32_t> id2ent;                 // id -> entry index in vocab, -1
  std::unordered_map<int, std::string> extra;  // text of the added tokens by id (a "normalized" token shows its normalized form, as tokenizers does)
  std::vector<char> special_id;                // id -> skipped by decode(skip_special)
  int max_id = -1;

  std::string unk_token = "[UNK]", prefix = "##";
  uint64_t prefix_hash = kFnvOffset;
  size_t max_chars = 100;
  std::vector<NormStep> norm;
  std::vector<Added> added;
  Matcher raw_matcher, norm_matcher;  // added tokens matched before / after normalisation
  int declared_max = 0;

  bool has_template = false;
  Template single, pair;  // pair may be empty
  std::string post_error;  // set when the post_processor is of an unsupported kind
  bool decoder_wordpiece = true, decoder_none = false, cleanup = true;
  std::string decoder_error;
  std::string cls_name = "[CLS]", sep_name = "[SEP]", pad_name = "[PAD]", mask_name = "[MASK]";
  int unk = -1, cls = -1, sep = -1, pad = -1, mask = -1;  // ids of the names above (-1: absent), resolved once the vocabulary is complete

  // ---------------------------------------------------------------- lookups
  int token_id(const std::string& t) const {
    for (const Added& a : added) if (a.content == t) return a.id;
    return vocab.id_of(t);
  }
  bool token_string(int id, std::string_view& out) const {
    auto it = extra.find(id);
    if (it != extra.end()) { out = it->second; return true; }
    if (id >= 0 && static_cast<size_t>(id) < id2ent.size() && id2ent[static_cast<size_t>(id)] >= 0) { out = vocab.view(vocab.ents[static_cast<size_t>(id2ent[static_cast<size_t>(id)])]); return true; }
    return false;
  }

  // ---------------------------------------------------------------- normalisation
  void apply(const NormStep& st, std::u32string& s) const {
    switch (st.kind) {
      case NormKind::Bert: {
        if (st.clean || st.chinese) {
          std::u32string t;
          t.reserve(s.size());
          for (char32_t c : s) {
            if (st.clean) {
              if (wp::is_removed_control(c)) continue;
              if (wp::is_whitespace(c)) c = ' ';
            }
            if (st.chinese && wp::is_cjk(c)) { t.push_back(' '); t.push_back(c); t.push_back(' '); }
            else t.push_back(c);
          }
          s.swap(t);
        }
        if (st.strip) {
          s = wp::nfd(s);
          s.erase(std::remove_if(s.begin(), s.end(), [](char32_t c) { return wp::is_strip_mark(c); }), s.end());
        }
        if (st.lower) s = wp::lowercase(s);
        break;
      }
      case NormKind::Nfd: s = wp::nfd(s); break;
      case NormKind::Nfc: s = wp::nfc(s); break;
      case NormKind::Lowercase: s = wp::lowercase(s); break;
      case NormKind::StripAccents: s.erase(std::remove_if(s.begin(), s.end(), [](char32_t c) { return wp::is_mark(c); }), s.end()); break;
      case NormKind::Strip: {
        size_t b = 0, e = s.size();
        if (st.left) while (b < e && wp::is_whitespace(s[b])) ++b;
        if (st.right) while (e > b && wp::is_whitespace(s[e - 1])) --e;
        s = s.substr(b, e - b);
        break;
      }
    }
  }
  void normalize(std::u32string& s) const { for (const NormStep& st : norm) apply(st, s); }

  // ---------------------------------------------------------------- added tokens
  std::vector<Piece> split_by(const Matcher& m, const std::string& text) const {
    std::vector<Piece> out;
    if (text.empty()) return out;
    if (m.empty()) { out.push_back({false, -1, 0, text.size()}); return out; }
    size_t start_offset = 0, from = 0, b = 0, en = 0;
    int which = -1;
    while (m.next(text, from, b, en, which)) {
      const Added& a = added[static_cast<size_t>(which)];
      size_t start = b, stop = en;
      from = en;
      if (a.lstrip) {
        size_t q = start;
        while (q > 0) {
          const size_t cs = prev_char_start(text, q);
          size_t len;
          if (!wp::is_whitespace(char_at(text, cs, len))) break;
          q = cs;
        }
        start = std::max(q, start_offset);
      }
      if (a.rstrip) {
        while (stop < text.size()) {
          size_t len;
          if (!wp::is_whitespace(char_at(text, stop, len))) break;
          stop += len;
        }
      }
      if (start_offset < start) out.push_back({false, -1, start_offset, start});
      out.push_back({true, which, start, stop});
      start_offset = std::max(start_offset, stop);
    }
    if (start_offset < text.size()) out.push_back({false, -1, start_offset, text.size()});
    return out;
  }

  // ---------------------------------------------------------------- WordPiece
  struct Scratch {
    std::string buf, key;
    std::vector<uint32_t> off;
    std::vector<uint64_t> hs;
  };

  void push_unk(std::vector<int>& ids) const {
    const int u = unk;
    if (u < 0) throw std::runtime_error("wordpiece: a word cannot be split into vocabulary pieces and the unknown token '" + unk_token + "' is not in the vocabulary");
    ids.push_back(u);
  }

  void wordpiece(const char32_t* w, size_t n, std::vector<int>& ids, Scratch& sc) const {
    if (n > max_chars) { push_unk(ids); return; }
    sc.buf.clear();
    sc.off.assign(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      sc.off[i] = static_cast<uint32_t>(sc.buf.size());
      wp::append_utf8(sc.buf, w[i]);
    }
    sc.off[n] = static_cast<uint32_t>(sc.buf.size());
    const size_t first = ids.size();
    const size_t plen = prefix.size();
    sc.hs.assign(n + 1, 0);
    size_t start = 0;
    while (start < n) {
      const size_t bstart = sc.off[start];
      const char* base;
      uint64_t h;
      size_t pl;
      if (start > 0) {
        sc.key.assign(prefix);
        sc.key.append(sc.buf, bstart, vocab.max_bytes);  // longer candidates cannot match anyway
        base = sc.key.data(); h = prefix_hash; pl = plen;
      } else {
        base = sc.buf.data(); h = kFnvOffset; pl = 0;
      }
      size_t maxend = start;
      for (size_t e = start + 1; e <= n; ++e) {
        if (pl + (sc.off[e] - bstart) > vocab.max_bytes) break;
        for (uint32_t k = sc.off[e - 1]; k < sc.off[e]; ++k) h = hash_step(h, static_cast<unsigned char>(sc.buf[k]));
        sc.hs[e] = h;
        maxend = e;
      }
      bool found = false;
      for (size_t e = maxend; e > start; --e) {
        const int64_t at = vocab.find(hash_final(sc.hs[e]), base, pl + (sc.off[e] - bstart));
        if (at >= 0) { ids.push_back(vocab.ents[static_cast<size_t>(at)].id); start = e; found = true; break; }
      }
      if (!found) { ids.resize(first); push_unk(ids); return; }
    }
  }

  // BertPreTokenizer: split on White_Space (dropped), isolate punctuation; WordPiece on every word
  void encode_words(const std::u32string& s, std::vector<int>& ids, Scratch& sc) const {
    size_t b = 0;
    for (size_t i = 0; i < s.size(); ++i) {
      const char32_t c = s[i];
      if (wp::is_whitespace(c)) { if (i > b) wordpiece(s.data() + b, i - b, ids, sc); b = i + 1; }
      else if (wp::is_bert_punct(c)) { if (i > b) wordpiece(s.data() + b, i - b, ids, sc); wordpiece(s.data() + i, 1, ids, sc); b = i + 1; }
    }
    if (s.size() > b) wordpiece(s.data() + b, s.size() - b, ids, sc);
  }

  std::vector<int> encode(const std::string& in) const {
    std::vector<int> ids;
    Scratch sc;
    // invalid UTF-8 becomes U+FFFD first, so that literal added tokens are matched on the text Hugging Face sees
    std::string fixed;
    const std::string* src = &in;
    if (!wp::valid_utf8(in)) { fixed = wp::u32_to_utf8(wp::utf8_to_u32(in)); src = &fixed; }
    const std::string& t = *src;
    for (const Piece& p : split_by(raw_matcher, t)) {
      if (p.added) { ids.push_back(added[static_cast<size_t>(p.idx)].id); continue; }
      std::u32string u = wp::utf8_to_u32(t.substr(p.b, p.e - p.b));
      normalize(u);
      if (norm_matcher.empty()) { encode_words(u, ids, sc); continue; }
      const std::string ns = wp::u32_to_utf8(u);
      for (const Piece& q : split_by(norm_matcher, ns)) {
        if (q.added) ids.push_back(added[static_cast<size_t>(q.idx)].id);
        else encode_words(wp::utf8_to_u32(ns.substr(q.b, q.e - q.b)), ids, sc);
      }
    }
    return ids;
  }

  // ---------------------------------------------------------------- post-processing
  static size_t specials_in(const Template& t) {
    size_t n = 0;
    for (const TemplatePiece& p : t) if (p.kind == PieceKind::Special) n += p.ids.size();
    return n;
  }
  void need_template() const {
    if (!post_error.empty()) throw std::runtime_error("wordpiece: " + post_error);
  }

  std::vector<int> assemble(const Template& t, const std::vector<int>& a, const std::vector<int>* b, std::vector<int>* type_ids) const {
    std::vector<int> out;
    for (const TemplatePiece& p : t) {
      static const std::vector<int> none;
      const std::vector<int>* src = p.kind == PieceKind::Special ? &p.ids : p.kind == PieceKind::SeqA ? &a : (b ? b : &none);
      out.insert(out.end(), src->begin(), src->end());
      if (type_ids) type_ids->insert(type_ids->end(), src->size(), p.type_id);
    }
    return out;
  }

  // the BERT convention when the file declares no template
  void ensure_default_template() {
    if (has_template) return;
    const int c = cls, s = sep;
    if (c < 0 || s < 0) return;
    single = {{PieceKind::Special, {c}, 0}, {PieceKind::SeqA, {}, 0}, {PieceKind::Special, {s}, 0}};
    pair = {{PieceKind::Special, {c}, 0}, {PieceKind::SeqA, {}, 0}, {PieceKind::Special, {s}, 0}, {PieceKind::SeqB, {}, 1}, {PieceKind::Special, {s}, 1}};
    has_template = true;
  }
};

namespace {

// ---- tokenizer.json sections --------------------------------------------------------------------
int to_id(const Json& v, const char* what) {
  if (v.type != Json::Type::Num || !(v.n >= 0 && v.n <= 2147483647.0) || v.n != std::floor(v.n))
    throw std::runtime_error(std::string("wordpiece: tokenizer.json: ") + what + " must be a non-negative integer");
  return static_cast<int>(v.n);
}

void parse_normalizer(const Json& j, std::vector<NormStep>& out, int depth) {
  if (is_null(&j)) return;
  if (depth > 8) throw std::runtime_error("wordpiece: tokenizer.json: normalizer Sequence nested too deeply");
  if (j.type != Json::Type::Obj) throw std::runtime_error("wordpiece: tokenizer.json: normalizer must be an object or null");
  const std::string t = type_of(j, "normalizer");
  NormStep st;
  if (t == "Sequence") {
    const Json* list = member(j, "normalizers");
    if (!list || list->type != Json::Type::Arr) throw std::runtime_error("wordpiece: tokenizer.json: normalizer Sequence has no \"normalizers\" list");
    for (const Json& n : list->a) parse_normalizer(n, out, depth + 1);
    return;
  }
  if (t == "BertNormalizer") {
    st.kind = NormKind::Bert;
    st.clean = get_bool(j, "clean_text", true, "BertNormalizer");
    st.chinese = get_bool(j, "handle_chinese_chars", true, "BertNormalizer");
    st.lower = get_bool(j, "lowercase", true, "BertNormalizer");
    const Json* sa = member(j, "strip_accents");
    st.strip = is_null(sa) ? st.lower : get_bool(j, "strip_accents", st.lower, "BertNormalizer");  // null: follows lowercase
  } else if (t == "NFD") st.kind = NormKind::Nfd;
  else if (t == "NFC") st.kind = NormKind::Nfc;
  else if (t == "Lowercase") st.kind = NormKind::Lowercase;
  else if (t == "StripAccents") st.kind = NormKind::StripAccents;
  else if (t == "Strip") {
    st.kind = NormKind::Strip;
    st.left = get_bool(j, "strip_left", true, "Strip");
    st.right = get_bool(j, "strip_right", true, "Strip");
  } else {
    throw std::runtime_error("wordpiece: tokenizer.json: normalizer type '" + t +
                             "' is not supported (supported: BertNormalizer, NFD, NFC, Lowercase, StripAccents, Strip, Sequence, null)");
  }
  out.push_back(st);
}

void parse_template_items(const Json* arr, const Json* specials, Template& out, const char* which) {
  if (!arr || arr->type != Json::Type::Arr) throw std::runtime_error(std::string("wordpiece: tokenizer.json: TemplateProcessing has no \"") + which + "\" list");
  for (const Json& item : arr->a) {
    if (const Json* sp = member(item, "SpecialToken")) {
      const Json* id = member(*sp, "id");
      if (!id || id->type != Json::Type::Str) throw std::runtime_error("wordpiece: tokenizer.json: TemplateProcessing SpecialToken without id");
      const Json* def = specials ? member(*specials, id->s.c_str()) : nullptr;
      const Json* ids = def ? member(*def, "ids") : nullptr;
      if (!ids || ids->type != Json::Type::Arr) throw std::runtime_error("wordpiece: tokenizer.json: TemplateProcessing special token '" + id->s + "' has no ids");
      TemplatePiece p{PieceKind::Special, {}, member(*sp, "type_id") ? to_id(*member(*sp, "type_id"), "a template type_id") : 0};
      for (const Json& v : ids->a) p.ids.push_back(to_id(v, "a template token id"));
      out.push_back(std::move(p));
    } else if (const Json* sq = member(item, "Sequence")) {
      const Json* id = member(*sq, "id");
      const std::string name = id && id->type == Json::Type::Str ? id->s : "";
      if (name != "A" && name != "B") throw std::runtime_error("wordpiece: tokenizer.json: TemplateProcessing Sequence id must be A or B");
      out.push_back({name == "A" ? PieceKind::SeqA : PieceKind::SeqB, {}, member(*sq, "type_id") ? to_id(*member(*sq, "type_id"), "a template type_id") : 0});
    } else {
      throw std::runtime_error("wordpiece: tokenizer.json: TemplateProcessing item is neither SpecialToken nor Sequence");
    }
  }
}

void parse_post_processor(WordPieceTokenizer::Impl& I, const Json& j) {
  if (is_null(&j)) return;
  try {
    const std::string t = j.type == Json::Type::Obj ? type_of(j, "post_processor") : "";
    if (t == "TemplateProcessing") {
      const Json* specials = member(j, "special_tokens");
      parse_template_items(member(j, "single"), specials, I.single, "single");
      for (const TemplatePiece& p : I.single)
        if (p.kind == PieceKind::SeqB) throw std::runtime_error("wordpiece: tokenizer.json: the TemplateProcessing \"single\" template refers to $B");
      if (!is_null(member(j, "pair"))) parse_template_items(member(j, "pair"), specials, I.pair, "pair");
      I.has_template = true;
    } else if (t == "BertProcessing") {
      const Json* sep = member(j, "sep");
      const Json* cls = member(j, "cls");
      if (!sep || !cls || sep->a.size() != 2 || cls->a.size() != 2) throw std::runtime_error("wordpiece: tokenizer.json: BertProcessing needs sep and cls as [token, id]");
      const int s = to_id(sep->a[1], "the BertProcessing sep id"), c = to_id(cls->a[1], "the BertProcessing cls id");
      I.single = {{PieceKind::Special, {c}, 0}, {PieceKind::SeqA, {}, 0}, {PieceKind::Special, {s}, 0}};
      I.pair = {{PieceKind::Special, {c}, 0}, {PieceKind::SeqA, {}, 0}, {PieceKind::Special, {s}, 0}, {PieceKind::SeqB, {}, 1}, {PieceKind::Special, {s}, 1}};
      I.has_template = true;
    } else {
      I.post_error = "tokenizer.json: post_processor type '" + t + "' is not supported (supported: TemplateProcessing, BertProcessing); encode() still works";
    }
  } catch (const std::runtime_error& e) {
    I.single.clear(); I.pair.clear(); I.has_template = false;
    I.post_error = e.what();
  }
}

void parse_decoder(WordPieceTokenizer::Impl& I, const Json& j) {
  if (is_null(&j)) { I.decoder_none = true; return; }
  const std::string t = j.type == Json::Type::Obj ? type_of(j, "decoder") : "";
  if (t == "WordPiece") {
    const Json* p = member(j, "prefix");
    if (p && p->type == Json::Type::Str) I.prefix = p->s;  // the decoder strips the same prefix the model adds
    I.cleanup = get_bool(j, "cleanup", true, "WordPiece decoder");
  } else {
    I.decoder_error = "tokenizer.json: decoder type '" + t + "' is not supported (supported: WordPiece, null); decode() is unavailable";
  }
}

// reads a "model" object; streams the vocabulary
void parse_model(Reader& r, WordPieceTokenizer::Impl& I) {
  r.expect('{');
  std::string type;
  bool have_vocab = false;
  if (!r.take('}')) {
    for (;;) {
      const std::string key = r.string();
      r.expect(':');
      if (key == "type") type = r.string();
      else if (key == "unk_token") { if (r.peek() == 'n') r.skip_value(0); else I.unk_token = r.string(); }
      else if (key == "continuing_subword_prefix") I.prefix = r.string();
      else if (key == "max_input_chars_per_word") {
        const double v = r.number_or_literal();
        if (v < 0 || v > 4e9) r.fail("max_input_chars_per_word is out of range");
        I.max_chars = static_cast<size_t>(v);
      } else if (key == "vocab") {
        have_vocab = true;
        r.expect('{');
        if (!r.take('}')) {
          std::string tok;
          for (;;) {
            tok.clear();
            r.string_into(tok);
            r.expect(':');
            Json::Type ty = Json::Type::Num;
            const double v = r.number_or_literal(&ty);
            if (ty != Json::Type::Num || v < 0 || v > 2147483647.0 || v != static_cast<double>(static_cast<int64_t>(v))) r.fail("vocab ids must be non-negative integers");
            I.vocab.add(tok, static_cast<int>(v));
            if (r.take(',')) continue;
            r.expect('}');
            break;
          }
        }
      } else {
        r.skip_value(0);
      }
      if (r.take(',')) continue;
      r.expect('}');
      break;
    }
  }
  if (type != "WordPiece") throw std::runtime_error("wordpiece: tokenizer.json: model type is '" + type + "', not WordPiece");
  if (!have_vocab) throw std::runtime_error("wordpiece: tokenizer.json: the WordPiece model has no \"vocab\"");
}

void parse_added_tokens(WordPieceTokenizer::Impl& I, const Json& arr) {
  if (is_null(&arr)) return;
  if (arr.type != Json::Type::Arr) throw std::runtime_error("wordpiece: tokenizer.json: added_tokens must be a list");
  for (const Json& a : arr.a) {
    const Json* c = member(a, "content");
    const Json* id = member(a, "id");
    if (!c || c->type != Json::Type::Str || !id || id->type != Json::Type::Num) throw std::runtime_error("wordpiece: tokenizer.json: an added token needs \"content\" and \"id\"");
    if (c->s.empty()) throw std::runtime_error("wordpiece: tokenizer.json: an added token has empty content");
    if (id->n < 0 || id->n > 2147483647.0) throw std::runtime_error("wordpiece: tokenizer.json: added token '" + c->s + "' has an invalid id");
    Added t;
    t.content = c->s;
    t.id = static_cast<int>(id->n);
    t.special = get_bool(a, "special", false, "added token");
    t.normalized = get_bool(a, "normalized", !t.special, "added token");
    t.lstrip = get_bool(a, "lstrip", false, "added token");
    t.rstrip = get_bool(a, "rstrip", false, "added token");
    if (get_bool(a, "single_word", false, "added token"))
      throw std::runtime_error("wordpiece: tokenizer.json: added token '" + t.content + "' uses \"single_word\": true, which is not supported");
    I.added.push_back(std::move(t));
  }
}

// Finishes loading: id tables, added tokens, matchers, default template. May throw.
void finalize(WordPieceTokenizer::Impl& I) {
  I.prefix_hash = kFnvOffset;
  for (unsigned char c : I.prefix) I.prefix_hash = hash_step(I.prefix_hash, c);
  // a token that is also in the model vocabulary keeps the model's id
  int max_id = -1;
  for (const Vocab::Ent& e : I.vocab.ents) max_id = std::max(max_id, e.id);
  for (Added& a : I.added) {
    const int m = I.vocab.id_of(a.content);
    if (m >= 0) a.id = m;
    max_id = std::max(max_id, a.id);
  }
  const int64_t limit = static_cast<int64_t>(I.vocab.ents.size() + I.added.size()) * 8 + 65536;
  if (max_id >= limit) throw std::runtime_error("wordpiece: vocabulary ids are not dense (largest id " + std::to_string(max_id) + " for " + std::to_string(I.vocab.ents.size()) + " tokens)");
  I.max_id = max_id;
  I.id2ent.assign(static_cast<size_t>(max_id + 1), -1);
  for (size_t i = 0; i < I.vocab.ents.size(); ++i) I.id2ent[static_cast<size_t>(I.vocab.ents[i].id)] = static_cast<int32_t>(i);
  I.special_id.assign(static_cast<size_t>(max_id + 1), 0);
  for (size_t i = 0; i < I.added.size(); ++i) {
    const Added& a = I.added[i];
    if (a.special) I.special_id[static_cast<size_t>(a.id)] = 1;
    if (!a.normalized) {
      I.extra[a.id] = a.content;
      I.raw_matcher.add(a.content, static_cast<int>(i));
    } else {
      std::u32string u = wp::utf8_to_u32(a.content);
      I.normalize(u);
      const std::string n = wp::u32_to_utf8(u);
      I.extra[a.id] = n;
      I.norm_matcher.add(n, static_cast<int>(i));
    }
  }
  I.raw_matcher.build();
  I.norm_matcher.build();
  I.unk = I.token_id(I.unk_token);
  I.cls = I.token_id(I.cls_name);
  I.sep = I.token_id(I.sep_name);
  I.pad = I.token_id(I.pad_name);
  I.mask = I.token_id(I.mask_name);
  I.ensure_default_template();
}

// "cls_token": "[CLS]" or {"content": "[CLS]", ...}
bool token_name(const Json& cfg, const char* key, std::string& out) {
  const Json* j = member(cfg, key);
  if (!j) return false;
  if (j->type == Json::Type::Str) { out = j->s; return true; }
  if (j->type == Json::Type::Obj) { const Json* c = member(*j, "content"); if (c && c->type == Json::Type::Str) { out = c->s; return true; } }
  return false;
}

Json parse_config(const std::string& text, const char* what) {
  if (text.empty()) return Json();
  Reader r(text, what);
  Json j = r.value(0);
  r.ws();
  if (!r.at_end()) r.fail("trailing characters");
  return j;
}

void apply_config_names(WordPieceTokenizer::Impl& I, const Json& cfg) {
  if (cfg.type != Json::Type::Obj) return;
  token_name(cfg, "cls_token", I.cls_name);
  token_name(cfg, "sep_token", I.sep_name);
  token_name(cfg, "pad_token", I.pad_name);
  token_name(cfg, "mask_token", I.mask_name);
}

}  // namespace

WordPieceTokenizer WordPieceTokenizer::from_tokenizer_json(const std::string& text, const std::string& config_json) {
  auto impl = std::make_shared<Impl>();
  Impl& I = *impl;
  Reader r(text, "tokenizer.json");
  r.expect('{');
  Json normalizer, pre, post, decoder, added, trunc;
  bool have_model = false;
  if (!r.take('}')) {
    for (;;) {
      const std::string key = r.string();
      r.expect(':');
      if (key == "model") { parse_model(r, I); have_model = true; }
      else if (key == "normalizer") normalizer = r.value(0);
      else if (key == "pre_tokenizer") pre = r.value(0);
      else if (key == "post_processor") post = r.value(0);
      else if (key == "decoder") decoder = r.value(0);
      else if (key == "added_tokens") added = r.value(0);
      else if (key == "truncation") trunc = r.value(0);
      else r.skip_value(0);
      if (r.take(',')) continue;
      r.expect('}');
      break;
    }
  }
  r.ws();
  if (!r.at_end()) r.fail("trailing characters after the JSON value");
  if (!have_model) throw std::runtime_error("wordpiece: tokenizer.json has no \"model\"");
  if (is_null(&pre) || pre.type != Json::Type::Obj || type_of(pre, "pre_tokenizer") != "BertPreTokenizer") {
    throw std::runtime_error("wordpiece: tokenizer.json: pre_tokenizer " + (is_null(&pre) ? std::string("is null") : "'" + (pre.type == Json::Type::Obj && member(pre, "type") && member(pre, "type")->type == Json::Type::Str ? member(pre, "type")->s : std::string("?")) + "'") +
                             " is not supported (only BertPreTokenizer)");
  }
  parse_normalizer(normalizer, I.norm, 0);
  parse_added_tokens(I, added);
  parse_decoder(I, decoder);
  if (trunc.type == Json::Type::Obj) {
    const double m = trunc.num("max_length", 0);
    I.declared_max = m >= 0 && m <= 2147483647.0 ? static_cast<int>(m) : 0;
  }
  // names of [CLS] / [SEP] ... from the template when it declares them
  parse_post_processor(I, post);
  if (!config_json.empty()) {
    // only the names of the special tokens come from tokenizer_config.json; a broken config is not fatal when tokenizer.json is complete
    try { apply_config_names(I, parse_config(config_json, "tokenizer_config.json")); } catch (const std::exception&) {}
  }
  finalize(I);
  return WordPieceTokenizer(std::move(impl));
}

WordPieceTokenizer WordPieceTokenizer::from_vocab_txt(const std::string& txt, const std::string& config_json) {
  auto impl = std::make_shared<Impl>();
  Impl& I = *impl;
  const Json cfg = parse_config(config_json, "tokenizer_config.json");
  // one token per line, id = line number; "\r\n" ends a line, a final newline does not start another one
  size_t pos = 0;
  int id = 0;
  while (pos < txt.size()) {
    size_t nl = txt.find('\n', pos);
    const bool last = nl == std::string::npos;
    if (last) nl = txt.size();
    size_t end = nl;
    if (!last && end > pos && txt[end - 1] == '\r') --end;
    I.vocab.add(txt.substr(pos, end - pos), id++);
    pos = nl + 1;
    if (id == INT_MAX) throw std::runtime_error("wordpiece: vocab.txt has too many lines");
  }
  if (I.vocab.ents.empty()) throw std::runtime_error("wordpiece: vocab.txt is empty");
  bool lower = true, chinese = true;
  const Json* sa = cfg.type == Json::Type::Obj ? member(cfg, "strip_accents") : nullptr;
  if (cfg.type == Json::Type::Obj) {
    lower = get_bool(cfg, "do_lower_case", true, "tokenizer_config.json");
    chinese = get_bool(cfg, "tokenize_chinese_chars", true, "tokenizer_config.json");
    token_name(cfg, "unk_token", I.unk_token);
  }
  NormStep st;
  st.kind = NormKind::Bert;
  st.clean = true; st.chinese = chinese; st.lower = lower;
  st.strip = is_null(sa) ? lower : get_bool(cfg, "strip_accents", lower, "tokenizer_config.json");
  I.norm.push_back(st);
  apply_config_names(I, cfg);
  // the special tokens transformers adds: literal, not normalised
  std::vector<std::pair<std::string, bool>> names = {{I.unk_token, true}, {I.sep_name, true}, {I.pad_name, true}, {I.cls_name, true}, {I.mask_name, true}};
  for (const auto& [name, special] : names) {
    const int v = I.vocab.id_of(name);
    if (v < 0) continue;
    bool dup = false;
    for (const Added& a : I.added) dup = dup || a.content == name;
    if (dup) continue;
    Added a; a.content = name; a.id = v; a.special = special; a.normalized = false;
    I.added.push_back(std::move(a));
  }
  if (cfg.type == Json::Type::Obj) {  // newer transformers: "added_tokens_decoder": {"0": {"content": "[PAD]", "special": true, ...}}
    const Json* d = member(cfg, "added_tokens_decoder");
    if (d && d->type == Json::Type::Obj) {
      for (const auto& [k, v] : d->o) {
        const Json* c = member(v, "content");
        if (!c || c->type != Json::Type::Str || c->s.empty()) continue;
        bool dup = false;
        for (const Added& a : I.added) dup = dup || a.content == c->s;
        if (dup) continue;
        char* endp = nullptr;
        const long idv = std::strtol(k.c_str(), &endp, 10);
        if (k.empty() || *endp || idv < 0 || idv > 2147483647L) continue;
        Added a; a.content = c->s; a.id = static_cast<int>(idv);
        a.special = get_bool(v, "special", false, "added_tokens_decoder");
        a.normalized = get_bool(v, "normalized", !a.special, "added_tokens_decoder");
        a.lstrip = get_bool(v, "lstrip", false, "added_tokens_decoder");
        a.rstrip = get_bool(v, "rstrip", false, "added_tokens_decoder");
        if (get_bool(v, "single_word", false, "added_tokens_decoder")) throw std::runtime_error("wordpiece: tokenizer_config.json: added token '" + a.content + "' uses \"single_word\": true, which is not supported");
        I.added.push_back(std::move(a));
      }
    }
  }
  finalize(I);
  return WordPieceTokenizer(std::move(impl));
}

WordPieceTokenizer WordPieceTokenizer::from_dir(const std::string& dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const bool has_json = fs::exists(fs::path(dir) / "tokenizer.json", ec);
  const bool has_cfg = fs::exists(fs::path(dir) / "tokenizer_config.json", ec);
  const std::string cfg = has_cfg ? read_file(dir + "/tokenizer_config.json") : "";
  if (has_json) return from_tokenizer_json(read_file(dir + "/tokenizer.json"), cfg);
  if (!fs::exists(fs::path(dir) / "vocab.txt", ec)) throw std::runtime_error("wordpiece: " + dir + " has neither tokenizer.json nor vocab.txt");
  return from_vocab_txt(read_file(dir + "/vocab.txt"), cfg);
}

bool is_wordpiece_dir(const std::string& dir) {
  namespace fs = std::filesystem;
  try {
    std::error_code ec;
    const bool has_json = fs::exists(fs::path(dir) / "tokenizer.json", ec);
    if (!has_json) return fs::exists(fs::path(dir) / "vocab.txt", ec) && !fs::exists(fs::path(dir) / "vocab.json", ec);
    // only the model's "type" is needed: it is the first key of the model, before the vocabulary, which is never parsed here
    const std::string text = read_file(dir + "/tokenizer.json");
    Reader r(text, "tokenizer.json");
    r.expect('{');
    if (r.take('}')) return false;
    for (;;) {
      const std::string key = r.string();
      r.expect(':');
      if (key == "model") {
        r.expect('{');
        if (r.take('}')) return false;
        for (;;) {
          const std::string k = r.string();
          r.expect(':');
          if (k == "type") return r.string() == "WordPiece";
          if (k == "vocab") return false;  // no type before the vocabulary: not written by the tokenizers library
          r.skip_value(0);
          if (r.take(',')) continue;
          return false;
        }
      }
      r.skip_value(0);
      if (r.take(',')) continue;
      return false;
    }
  } catch (const std::exception&) {
    return false;
  }
}

// ---------------------------------------------------------------------------------------------
std::vector<int> WordPieceTokenizer::encode(const std::string& text) const { return impl_->encode(text); }

std::vector<int> WordPieceTokenizer::encode_for_model(const std::string& text, int max_len) const {
  const Impl& I = *impl_;
  I.need_template();
  if (!I.has_template) throw std::runtime_error("wordpiece: this tokenizer has no post_processor and no [CLS] / [SEP] tokens, so there is no model input format");
  if (max_len <= 0) throw std::runtime_error("wordpiece: encode_for_model needs max_len >= 1");
  std::vector<int> ids = I.encode(text);
  const size_t n_special = Impl::specials_in(I.single);
  const size_t room = static_cast<size_t>(max_len) > n_special ? static_cast<size_t>(max_len) - n_special : 0;
  if (ids.size() > room) ids.resize(room);
  return I.assemble(I.single, ids, nullptr, nullptr);
}

std::vector<int> WordPieceTokenizer::encode_pair_for_model(const std::string& a, const std::string& b, int max_len, std::vector<int>* type_ids) const {
  const Impl& I = *impl_;
  I.need_template();
  if (!I.has_template || I.pair.empty()) throw std::runtime_error("wordpiece: this tokenizer declares no sentence-pair template");
  if (max_len <= 0) throw std::runtime_error("wordpiece: encode_pair_for_model needs max_len >= 1");
  std::vector<int> x = I.encode(a), y = I.encode(b);
  const size_t n_special = Impl::specials_in(I.pair);
  const size_t room = static_cast<size_t>(max_len) > n_special ? static_cast<size_t>(max_len) - n_special : 0;
  // longest first, as tokenizers does it (measured: the shorter sequence keeps at most room/2, the longer one the rest;
  // when both are longer than room/2 the SHORTER one gets the smaller half, so two equal lengths cut the first sequence)
  size_t nx = x.size(), ny = y.size();
  if (nx + ny > room) {
    const bool swap = nx > ny;
    size_t sh = swap ? ny : nx, lo = swap ? nx : ny;
    if (sh > room / 2) sh = room / 2;
    lo = room - sh;
    nx = swap ? lo : sh;
    ny = swap ? sh : lo;
    x.resize(nx);
    y.resize(ny);
  }
  if (type_ids) type_ids->clear();
  return I.assemble(I.pair, x, &y, type_ids);
}

std::string WordPieceTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  const Impl& I = *impl_;
  if (!I.decoder_error.empty()) throw std::runtime_error("wordpiece: " + I.decoder_error);
  std::vector<std::string> toks;
  for (int id : ids) {
    std::string_view v;
    if (!I.token_string(id, v)) continue;
    if (skip_special && id >= 0 && static_cast<size_t>(id) < I.special_id.size() && I.special_id[static_cast<size_t>(id)]) continue;
    toks.emplace_back(v);
  }
  auto replace_all = [](std::string& s, const std::string& from, const std::string& to) {
    for (size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size())) s.replace(at, from.size(), to);
  };
  std::string out;
  for (size_t i = 0; i < toks.size(); ++i) {
    std::string& t = toks[i];
    if (I.decoder_none) {
      if (i) t = " " + t;
    } else if (i != 0) {
      if (t.compare(0, I.prefix.size(), I.prefix) == 0) t.erase(0, I.prefix.size());  // replacen(prefix, "", 1) on a token that starts with it
      else t = " " + t;
    }
    if (I.cleanup && !I.decoder_none) {  // same chain of replacements as tokenizers' decoders::wordpiece::cleanup
      replace_all(t, " .", "."); replace_all(t, " ?", "?"); replace_all(t, " !", "!"); replace_all(t, " ,", ",");
      replace_all(t, " ' ", "'"); replace_all(t, " n't", "n't"); replace_all(t, " 'm", "'m"); replace_all(t, " do not", " don't");
      replace_all(t, " 's", "'s"); replace_all(t, " 've", "'ve"); replace_all(t, " 're", "'re");
    }
    out += t;
  }
  return out;
}

int WordPieceTokenizer::vocab_size() const { return impl_->max_id + 1; }
int WordPieceTokenizer::cls_id() const { return impl_->cls; }
int WordPieceTokenizer::sep_id() const { return impl_->sep; }
int WordPieceTokenizer::pad_id() const { return impl_->pad; }
int WordPieceTokenizer::unk_id() const { return impl_->unk; }
int WordPieceTokenizer::mask_id() const { return impl_->mask; }
int WordPieceTokenizer::declared_max_len() const { return impl_->declared_max; }
std::string WordPieceTokenizer::id_to_token(int id) const {
  std::string_view v;
  return impl_->token_string(id, v) ? std::string(v) : std::string();
}

}  // namespace aic::io
