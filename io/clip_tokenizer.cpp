#include "io/clip_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include "io/json.h"
#include "io/wordpiece.h"

namespace aic::io {

namespace {

#include "io/clip_tables.inc"

bool in_ranges(const unsigned (*t)[2], size_t n, unsigned cp) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (cp < t[mid][0]) hi = mid;
    else if (cp > t[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

enum class Cls { Letter, Number, Space, Other };

Cls classify(char32_t c) {
  if (c < 128) {
    if (c >= '0' && c <= '9') return Cls::Number;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return Cls::Letter;
    if (c == ' ' || (c >= 9 && c <= 13)) return Cls::Space;
    return Cls::Other;
  }
  if (in_ranges(kClipSpace, kClipSpace_N, c)) return Cls::Space;
  if (in_ranges(kClipLetter, kClipLetter_N, c)) return Cls::Letter;
  if (in_ranges(kClipNumber, kClipNumber_N, c)) return Cls::Number;
  return Cls::Other;
}

// GPT-2's byte <-> printable symbol table.
struct ByteMap {
  std::string sym[256];  // UTF-8 of the symbol of each byte
  std::unordered_map<char32_t, int> byte_of;
  ByteMap() {
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const char32_t cp = printable ? static_cast<char32_t>(b) : 256u + static_cast<char32_t>(n++);
      wp::append_utf8(sym[b], cp);
      byte_of[cp] = b;
    }
  }
};
const ByteMap& bytemap() {
  static const ByteMap m;
  return m;
}

constexpr size_t kMaxFile = size_t{256} << 20;  // refuse absurd files before reading them
constexpr int64_t kMaxId = int64_t{1} << 24;

std::string read_capped(const std::string& path, size_t cap = kMaxFile) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("clip tokenizer: cannot open " + path);
  const std::streamoff size = f.tellg();
  if (size < 0 || static_cast<uint64_t>(size) > cap) throw std::runtime_error("clip tokenizer: " + path + " is larger than " + std::to_string(cap >> 20) + " MiB");
  std::string s(static_cast<size_t>(size), '\0');
  f.seekg(0);
  if (size > 0) f.read(&s[0], size);
  if (!f) throw std::runtime_error("clip tokenizer: cannot read " + path);
  return s;
}

bool file_exists(const std::string& p) { return std::ifstream(p, std::ios::binary).good(); }

// The Split pattern of CLIPTokenizer in transformers 5 (the two special tokens spelled out) and the one the hub's older
// tokenizer.json files carry (the converter of transformers 4 left them out).
const char* const kClipSplitRegex =
    "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+";
const char* const kClipSplitRegexNoSpecials = "'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+";

// Leftmost-longest literal matcher (Aho-Corasick with MatchKind::LeftmostLongest).
struct Matcher {
  std::vector<std::string> pats;
  std::vector<int> owner;
  std::vector<int> by_byte[256];
  bool empty() const { return pats.empty(); }
  void add(std::string p, int idx) {
    if (p.empty()) return;
    for (const std::string& q : pats) if (q == p) return;
    pats.push_back(std::move(p));
    owner.push_back(idx);
  }
  void build() {
    for (auto& v : by_byte) v.clear();
    for (size_t i = 0; i < pats.size(); ++i) by_byte[static_cast<unsigned char>(pats[i][0])].push_back(static_cast<int>(i));
    for (auto& v : by_byte)
      std::stable_sort(v.begin(), v.end(), [&](int x, int y) { return pats[static_cast<size_t>(x)].size() > pats[static_cast<size_t>(y)].size(); });
  }
  bool next(const std::string& t, size_t from, size_t& b, size_t& e, int& which) const {
    for (size_t i = from; i < t.size(); ++i)
      for (int pi : by_byte[static_cast<unsigned char>(t[i])]) {
        const std::string& s = pats[static_cast<size_t>(pi)];
        if (t.size() - i >= s.size() && std::memcmp(t.data() + i, s.data(), s.size()) == 0) { b = i; e = i + s.size(); which = owner[static_cast<size_t>(pi)]; return true; }
      }
    return false;
  }
};

struct Piece { bool added; int idx; size_t b, e; };

// valid UTF-8 helpers (the text was sanitised by wp::utf8_to_u32 -> u32_to_utf8 first)
size_t prev_char_start(const std::string& t, size_t pos) {
  size_t q = pos - 1;
  while (q > 0 && (static_cast<unsigned char>(t[q]) & 0xC0) == 0x80) --q;
  return q;
}
char32_t char_at(const std::string& t, size_t pos, size_t& len) {
  const unsigned char c = static_cast<unsigned char>(t[pos]);
  len = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
  if (len == 1 || pos + len > t.size()) { len = 1; return c < 0x80 ? c : 0xFFFD; }
  char32_t cp = c & (0xFF >> (len + 1));
  for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(t[pos + k]) & 0x3F);
  return cp;
}

enum class NormKind { Nfc, ReplaceWs, Lowercase };

struct Added {
  std::string content;
  int id = -1;
  bool special = true, normalized = false, lstrip = false, rstrip = false;
};

uint64_t pair_key(int a, int b) { return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b); }

}  // namespace

struct ClipTokenizer::Impl {
  std::unordered_map<std::string, int> vocab;
  std::vector<std::string> id2tok;
  std::vector<char> special_id;
  std::unordered_map<uint64_t, std::pair<uint32_t, int>> merges;  // (id a, id b) -> (rank, merged id)
  std::string suffix = "</w>", unk_token = "<|endoftext|>", bos_token = "<|startoftext|>", eos_token = "<|endoftext|>";
  int unk = -1, bos = -1, eos = -1;
  std::vector<NormKind> norm{NormKind::Nfc, NormKind::ReplaceWs, NormKind::Lowercase};
  bool split_specials = true;   // the Split regex has the two <|...|> alternatives
  bool bytelevel_regex = true;  // ByteLevel(use_regex): every piece is split again with GPT-2's pattern (default of ByteLevel and of CLIPTokenizer)
  std::vector<Added> added;
  Matcher raw_matcher, norm_matcher;
  mutable std::unordered_map<std::string, std::vector<int>> cache;  // not thread-safe, like the other tokenizers

  int id_of(const std::string& t) const {
    auto it = vocab.find(t);
    return it == vocab.end() ? -1 : it->second;
  }

  // ---- normalisation --------------------------------------------------------------------------------------------
  void normalize(std::u32string& s) const {
    for (NormKind k : norm) {
      switch (k) {
        case NormKind::Nfc: s = wp::nfc(s); break;
        case NormKind::Lowercase: s = wp::lowercase(s); break;
        case NormKind::ReplaceWs: {
          std::u32string t;
          t.reserve(s.size());
          bool in_space = false;
          for (char32_t c : s) {
            if (classify(c) == Cls::Space) {
              if (!in_space) t.push_back(U' ');
              in_space = true;
            } else {
              t.push_back(c);
              in_space = false;
            }
          }
          s.swap(t);
          break;
        }
      }
    }
  }

  // ---- added tokens ---------------------------------------------------------------------------------------------
  std::vector<Piece> split_by(const Matcher& m, const std::string& text) const {
    std::vector<Piece> out;
    if (text.empty()) return out;
    if (m.empty()) { out.push_back({false, -1, 0, text.size()}); return out; }
    size_t start_offset = 0, from = 0, b = 0, e = 0;
    int which = -1;
    while (m.next(text, from, b, e, which)) {
      const Added& a = added[static_cast<size_t>(which)];
      size_t start = b, stop = e;
      from = e;
      if (a.lstrip) {
        size_t q = start;
        while (q > 0) {
          const size_t cs = prev_char_start(text, q);
          size_t len;
          if (classify(char_at(text, cs, len)) != Cls::Space) break;
          q = cs;
        }
        start = std::max(q, start_offset);
      }
      if (a.rstrip) {
        while (stop < text.size()) {
          size_t len;
          if (classify(char_at(text, stop, len)) != Cls::Space) break;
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

  // ---- pre-tokenizer: the CLIP regex, alternatives tried in order at every position ---------------------------------
  static bool starts_with(const std::u32string& s, size_t i, const char* lit) {
    size_t k = 0;
    for (; lit[k]; ++k)
      if (i + k >= s.size() || s[i + k] != static_cast<char32_t>(static_cast<unsigned char>(lit[k]))) return false;
    return true;
  }
  static size_t lit_len(const char* lit) { return std::strlen(lit); }

  // GPT-2's pattern on one piece of the Split (a piece holds no white space):
  //   's 't 're 've 'm 'll 'd | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+      (what ByteLevel(use_regex=true) applies)
  static void gpt2_split(const std::u32string& s, size_t from, size_t to, std::vector<std::pair<size_t, size_t>>& out) {
    static const char* const kContr[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    size_t i = from;
    while (i < to) {
      size_t len = 0;
      if (s[i] == U'\'') {
        for (const char* lit : kContr)
          if (i + lit_len(lit) <= to && starts_with(s, i, lit)) { len = lit_len(lit); break; }
      }
      if (!len) {
        const Cls c = classify(s[i]);
        size_t j = i + 1;
        while (j < to && classify(s[j]) == c) ++j;
        len = j - i;
      }
      out.push_back({i, i + len});
      i += len;
    }
  }

  void split_words(const std::u32string& s, std::vector<std::pair<size_t, size_t>>& out) const {
    static const char* const kContr[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
      const Cls c = classify(s[i]);
      if (c == Cls::Space) { ++i; continue; }  // the unmatched gap between two pieces is removed
      size_t len = 0;
      if (split_specials && s[i] == U'<') {
        if (starts_with(s, i, "<|startoftext|>")) len = lit_len("<|startoftext|>");
        else if (starts_with(s, i, "<|endoftext|>")) len = lit_len("<|endoftext|>");
      }
      if (!len && s[i] == U'\'') {
        for (const char* lit : kContr)
          if (starts_with(s, i, lit)) { len = lit_len(lit); break; }
      }
      if (!len) {
        size_t j = i;
        if (c == Cls::Letter) { while (j < n && classify(s[j]) == Cls::Letter) ++j; }
        else if (c == Cls::Number) { j = i + 1; }
        else { while (j < n && classify(s[j]) == Cls::Other) ++j; }
        len = j - i;
      }
      if (bytelevel_regex) gpt2_split(s, i, i + len, out);
      else out.push_back({i, i + len});
      i += len;
    }
  }

  // ---- BPE ----------------------------------------------------------------------------------------------------------
  struct Sym { int c; int prev, next; int len; };  // len 0: merged away
  struct Merge {
    uint32_t rank;
    int pos;
    int new_id;
    bool operator<(const Merge& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }  // min-heap on (rank, pos)
  };

  void bpe_word(const std::string& piece_utf8, std::vector<int>& out) const {
    auto hit = cache.find(piece_utf8);
    if (hit != cache.end()) { out.insert(out.end(), hit->second.begin(), hit->second.end()); return; }
    const ByteMap& bm = bytemap();
    // symbols: one per byte of the piece (byte-level), the last one carries the end-of-word suffix
    std::vector<Sym> sy;
    sy.reserve(piece_utf8.size());
    std::string s;
    int unk_pending = -2;  // fuse_unk is false: every unknown symbol is its own unk id
    (void)unk_pending;
    for (size_t k = 0; k < piece_utf8.size(); ++k) {
      s = bm.sym[static_cast<unsigned char>(piece_utf8[k])];
      if (k + 1 == piece_utf8.size()) s += suffix;
      const int id = id_of(s);
      if (id >= 0) sy.push_back({id, 0, 0, 1});
      else if (unk >= 0) sy.push_back({unk, 0, 0, 1});
      // an unknown symbol with no unk token in the vocabulary is dropped (Rust does the same)
    }
    const int n = static_cast<int>(sy.size());
    for (int i = 0; i < n; ++i) { sy[static_cast<size_t>(i)].prev = i - 1; sy[static_cast<size_t>(i)].next = i + 1 < n ? i + 1 : -1; }
    std::priority_queue<Merge> q;
    auto push_pair = [&](int pos) {
      const Sym& a = sy[static_cast<size_t>(pos)];
      if (a.next < 0) return;
      auto it = merges.find(pair_key(a.c, sy[static_cast<size_t>(a.next)].c));
      if (it != merges.end()) q.push({it->second.first, pos, it->second.second});
    };
    for (int i = 0; i + 1 < n; ++i) push_pair(i);
    while (!q.empty()) {
      const Merge top = q.top();
      q.pop();
      Sym& left = sy[static_cast<size_t>(top.pos)];
      if (left.len == 0 || left.next < 0) continue;
      const int next_pos = left.next;
      Sym& right = sy[static_cast<size_t>(next_pos)];
      auto cur = merges.find(pair_key(left.c, right.c));  // a queue entry is stale when its pair no longer merges into the same id
      if (cur == merges.end() || cur->second.second != top.new_id) continue;
      left.c = top.new_id;
      left.len += right.len;
      left.next = right.next;
      right.len = 0;
      if (right.next >= 0) sy[static_cast<size_t>(right.next)].prev = top.pos;
      if (left.prev >= 0) push_pair(left.prev);
      push_pair(top.pos);
    }
    std::vector<int> ids;
    ids.reserve(sy.size());
    for (const Sym& x : sy) if (x.len > 0) ids.push_back(x.c);
    if (cache.size() < 100000) cache[piece_utf8] = ids;
    out.insert(out.end(), ids.begin(), ids.end());
  }

  void encode_normalized(const std::string& norm_utf8, std::vector<int>& ids) const {
    const std::u32string u = wp::utf8_to_u32(norm_utf8);
    std::vector<std::pair<size_t, size_t>> words;
    split_words(u, words);
    for (const auto& [b, e] : words) bpe_word(wp::u32_to_utf8(u.substr(b, e - b)), ids);
  }

  std::vector<int> encode(const std::string& text) const {
    std::vector<int> ids;
    const std::string clean = wp::u32_to_utf8(wp::utf8_to_u32(text));  // invalid UTF-8 -> U+FFFD
    for (const Piece& p1 : split_by(raw_matcher, clean)) {
      if (p1.added) { ids.push_back(added[static_cast<size_t>(p1.idx)].id); continue; }
      std::u32string u = wp::utf8_to_u32(clean.substr(p1.b, p1.e - p1.b));
      normalize(u);
      const std::string normed = wp::u32_to_utf8(u);
      for (const Piece& p2 : split_by(norm_matcher, normed)) {
        if (p2.added) ids.push_back(added[static_cast<size_t>(p2.idx)].id);
        else encode_normalized(normed.substr(p2.b, p2.e - p2.b), ids);
      }
    }
    return ids;
  }
};

namespace {

[[noreturn]] void bad(const std::string& what) { throw std::runtime_error("clip tokenizer: " + what); }

bool get_bool(const Json& o, const char* key, bool dflt) {
  const Json* j = o.get(key);
  return j && j->type == Json::Type::Bool ? j->b : dflt;
}

int checked_id(double d, const std::string& what) {
  if (!(d >= 0) || d >= static_cast<double>(kMaxId) || d != static_cast<double>(static_cast<int64_t>(d))) bad("invalid id for " + what);
  return static_cast<int>(d);
}

void add_vocab(ClipTokenizer::Impl& m, const std::string& tok, int id) {
  if (static_cast<size_t>(id) >= m.id2tok.size()) {
    m.id2tok.resize(static_cast<size_t>(id) + 1);
    m.special_id.resize(static_cast<size_t>(id) + 1, 0);
  }
  m.vocab[tok] = id;
  m.id2tok[static_cast<size_t>(id)] = tok;
}

void load_vocab_json(ClipTokenizer::Impl& m, const Json& v) {
  if (v.type != Json::Type::Obj) bad("vocabulary must be a JSON object");
  if (v.o.empty()) bad("the vocabulary is empty");
  int64_t max_id = -1;
  for (const auto& [tok, id] : v.o) {
    if (id.type != Json::Type::Num) bad("vocabulary value of \"" + tok + "\" is not a number");
    max_id = std::max<int64_t>(max_id, checked_id(id.n, tok));
  }
  m.id2tok.assign(static_cast<size_t>(max_id + 1), std::string());
  m.special_id.assign(static_cast<size_t>(max_id + 1), 0);
  for (const auto& [tok, id] : v.o) add_vocab(m, tok, static_cast<int>(id.n));
}

void add_merge(ClipTokenizer::Impl& m, const std::string& a, const std::string& b, uint32_t rank, const std::string& where) {
  const int ia = m.id_of(a), ib = m.id_of(b), inew = m.id_of(a + b);
  if (ia < 0 || ib < 0) bad("merge " + where + " (\"" + a + "\" \"" + b + "\") uses a token that is not in the vocabulary");
  if (inew < 0) bad("merge " + where + " (\"" + a + "\" \"" + b + "\") produces \"" + a + b + "\", which is not in the vocabulary");
  m.merges[pair_key(ia, ib)] = {rank, inew};  // a repeated pair: the later line wins, as in the Rust HashMap
}

void load_merges_txt(ClipTokenizer::Impl& m, const std::string& txt) {
  uint32_t rank = 0;
  size_t pos = 0, lineno = 0;
  while (pos < txt.size()) {
    size_t nl = txt.find('\n', pos);
    if (nl == std::string::npos) nl = txt.size();
    std::string line = txt.substr(pos, nl - pos);
    pos = nl + 1;
    ++lineno;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (lineno == 1 && line.rfind("#version", 0) == 0) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string::npos || line.find(' ', sp + 1) != std::string::npos || sp == 0 || sp + 1 == line.size())
      bad("merges.txt line " + std::to_string(lineno) + " is not \"token token\"");
    add_merge(m, line.substr(0, sp), line.substr(sp + 1), rank++, "on line " + std::to_string(lineno));
  }
}

void load_merges_json(ClipTokenizer::Impl& m, const Json& arr) {
  if (arr.type != Json::Type::Arr) bad("tokenizer.json: model.merges must be an array");
  uint32_t rank = 0;
  for (size_t i = 0; i < arr.a.size(); ++i) {
    const Json& e = arr.a[i];
    std::string a, b;
    if (e.type == Json::Type::Str) {
      const size_t sp = e.s.find(' ');
      if (sp == std::string::npos || e.s.find(' ', sp + 1) != std::string::npos || sp == 0 || sp + 1 == e.s.size()) bad("tokenizer.json: merge " + std::to_string(i) + " is not \"token token\"");
      a = e.s.substr(0, sp);
      b = e.s.substr(sp + 1);
    } else if (e.type == Json::Type::Arr && e.a.size() == 2 && e.a[0].type == Json::Type::Str && e.a[1].type == Json::Type::Str) {
      a = e.a[0].s;
      b = e.a[1].s;
    } else {
      bad("tokenizer.json: merge " + std::to_string(i) + " has an unknown shape");
    }
    add_merge(m, a, b, rank++, "#" + std::to_string(i));
  }
}

// Checks that tokenizer.json describes the CLIP pipeline and reads what this implementation takes from it.
void read_tokenizer_json(ClipTokenizer::Impl& m, const Json& tj, bool want_vocab) {
  if (tj.type != Json::Type::Obj) bad("tokenizer.json must be a JSON object");
  const Json* model = tj.get("model");
  if (!model || model->type != Json::Type::Obj) bad("tokenizer.json has no model");
  const Json* mt = model->get("type");
  if (!mt || mt->s != "BPE") bad("tokenizer.json model is \"" + (mt ? mt->s : std::string("?")) + "\", not BPE: this is not a CLIP tokenizer");
  const Json* suf = model->get("end_of_word_suffix");
  if (!suf || suf->s != "</w>") bad("tokenizer.json has no \"</w>\" end_of_word_suffix: this is not a CLIP tokenizer");
  const Json* pre = model->get("continuing_subword_prefix");
  if (pre && pre->type == Json::Type::Str && !pre->s.empty()) bad("tokenizer.json uses a continuing_subword_prefix, which CLIP does not");
  if (get_bool(*model, "fuse_unk", false)) bad("tokenizer.json asks for fuse_unk, which CLIP does not");
  if (get_bool(*model, "byte_fallback", false) || get_bool(*model, "ignore_merges", false)) bad("tokenizer.json uses byte_fallback / ignore_merges, which CLIP does not");
  const Json* dropout = model->get("dropout");
  if (dropout && dropout->type == Json::Type::Num && dropout->n != 0) bad("tokenizer.json uses BPE dropout");
  const Json* unk = model->get("unk_token");
  m.unk_token = unk && unk->type == Json::Type::Str ? unk->s : std::string();

  // normalizer: NFC, Replace(\s+ -> " "), Lowercase (any order, any subset of those three, never anything else)
  const Json* nz = tj.get("normalizer");
  if (!nz || nz->type == Json::Type::Null) bad("tokenizer.json has no normalizer (CLIP lower-cases and collapses white space)");
  std::vector<const Json*> steps;
  const Json* t = nz->get("type");
  if (t && t->s == "Sequence") {
    const Json* list = nz->get("normalizers");
    if (!list || list->type != Json::Type::Arr) bad("tokenizer.json: malformed normalizer sequence");
    for (const Json& x : list->a) steps.push_back(&x);
  } else {
    steps.push_back(nz);
  }
  m.norm.clear();
  for (const Json* st : steps) {
    const Json* ty = st->get("type");
    const std::string name = ty ? ty->s : "";
    if (name == "NFC") m.norm.push_back(NormKind::Nfc);
    else if (name == "Lowercase") m.norm.push_back(NormKind::Lowercase);
    else if (name == "Replace") {
      const Json* pat = st->get("pattern");
      const Json* rx = pat ? pat->get("Regex") : nullptr;
      const Json* content = st->get("content");
      if (!rx || rx->s != "\\s+" || !content || content->s != " ") bad("tokenizer.json: only the Replace normalizer \\s+ -> \" \" is supported");
      m.norm.push_back(NormKind::ReplaceWs);
    } else {
      bad("tokenizer.json: normalizer '" + name + "' is not supported (CLIP uses NFC, Replace, Lowercase)");
    }
  }

  // pre-tokenizer: Split(<the CLIP regex>, Removed, invert) then ByteLevel without a prefix space
  const Json* pt = tj.get("pre_tokenizer");
  if (!pt || pt->type == Json::Type::Null) bad("tokenizer.json has no pre_tokenizer");
  std::vector<const Json*> pres;
  const Json* ptt = pt->get("type");
  if (ptt && ptt->s == "Sequence") {
    const Json* list = pt->get("pretokenizers");
    if (!list || list->type != Json::Type::Arr) bad("tokenizer.json: malformed pre_tokenizer sequence");
    for (const Json& x : list->a) pres.push_back(&x);
  } else {
    pres.push_back(pt);
  }
  bool split_ok = false, bytelevel_ok = false;
  for (const Json* p : pres) {
    const Json* ty = p->get("type");
    const std::string name = ty ? ty->s : "";
    if (name == "Split") {
      const Json* pat = p->get("pattern");
      const Json* rx = pat ? pat->get("Regex") : nullptr;
      const Json* beh = p->get("behavior");
      if (!rx || (rx->s != kClipSplitRegex && rx->s != kClipSplitRegexNoSpecials)) bad("tokenizer.json: the Split pattern is not CLIP's: this tokenizer is not supported");
      m.split_specials = rx->s == kClipSplitRegex;
      if (!beh || beh->s != "Removed" || !get_bool(*p, "invert", false)) bad("tokenizer.json: the CLIP Split must be behavior Removed with invert true");
      split_ok = true;
    } else if (name == "ByteLevel") {
      if (get_bool(*p, "add_prefix_space", false)) bad("tokenizer.json: ByteLevel with add_prefix_space is not CLIP's");
      m.bytelevel_regex = get_bool(*p, "use_regex", true);
      bytelevel_ok = true;
    } else {
      bad("tokenizer.json: pre-tokenizer '" + name + "' is not supported (CLIP uses Split + ByteLevel)");
    }
  }
  if (!split_ok || !bytelevel_ok) bad("tokenizer.json: the pre-tokenizer must be Split + ByteLevel");

  // post-processor: only the names of <|startoftext|> / <|endoftext|> are taken from it
  const Json* pp = tj.get("post_processor");
  if (pp && pp->type == Json::Type::Obj) {
    const Json* ty = pp->get("type");
    const std::string name = ty ? ty->s : "";
    if (name == "RobertaProcessing") {
      const Json* sep = pp->get("sep");
      const Json* cls = pp->get("cls");
      if (sep && sep->type == Json::Type::Arr && !sep->a.empty() && sep->a[0].type == Json::Type::Str) m.eos_token = sep->a[0].s;
      if (cls && cls->type == Json::Type::Arr && !cls->a.empty() && cls->a[0].type == Json::Type::Str) m.bos_token = cls->a[0].s;
    } else if (name == "TemplateProcessing") {
      const Json* single = pp->get("single");
      std::vector<std::string> sp;
      if (single && single->type == Json::Type::Arr)
        for (const Json& e : single->a)
          if (const Json* s = e.get("SpecialToken")) if (const Json* id = s->get("id")) if (id->type == Json::Type::Str) sp.push_back(id->s);
      if (sp.size() == 2) { m.bos_token = sp[0]; m.eos_token = sp[1]; }
    } else if (name != "") {
      bad("tokenizer.json: post-processor '" + name + "' is not supported");
    }
  }

  if (want_vocab) {
    const Json* v = model->get("vocab");
    if (!v) bad("tokenizer.json model has no vocab");
    load_vocab_json(m, *v);
  }

  const Json* at = tj.get("added_tokens");
  if (at && at->type == Json::Type::Arr) {
    for (const Json& a : at->a) {
      const Json* content = a.get("content");
      const Json* id = a.get("id");
      if (!content || content->type != Json::Type::Str || !id || id->type != Json::Type::Num) bad("tokenizer.json: malformed added token");
      if (get_bool(a, "single_word", false)) bad("tokenizer.json: added token '" + content->s + "' uses \"single_word\": true, which is not supported");
      Added t;
      t.content = content->s;
      t.id = checked_id(id->n, content->s);
      t.special = get_bool(a, "special", false);
      t.normalized = get_bool(a, "normalized", !t.special);
      t.lstrip = get_bool(a, "lstrip", false);
      t.rstrip = get_bool(a, "rstrip", false);
      if (t.content.empty()) continue;
      m.added.push_back(std::move(t));
    }
  }
}

}  // namespace

ClipTokenizer ClipTokenizer::from_texts(const std::string& vocab_json, const std::string& merges_txt, const std::string& tokenizer_json) {
  auto impl = std::make_shared<Impl>();
  Impl& m = *impl;
  Json tj;
  const bool have_tj = !tokenizer_json.empty();
  if (have_tj) tj = parse_json(tokenizer_json);
  const bool have_vocab = !vocab_json.empty();
  if (!have_vocab && !have_tj) bad("neither vocab.json nor tokenizer.json given");
  if (have_tj) read_tokenizer_json(m, tj, !have_vocab);
  if (have_vocab) load_vocab_json(m, parse_json(vocab_json));
  if (have_vocab || !have_tj) {
    load_merges_txt(m, merges_txt);
  } else {
    const Json* mg = tj.get("model")->get("merges");
    if (!mg) bad("tokenizer.json model has no merges");
    load_merges_json(m, *mg);
  }
  if (!have_tj) {  // the two special tokens as CLIPTokenizer of transformers 5 registers them (matched before normalisation)
    for (const std::string& name : {m.bos_token, m.eos_token}) {
      const int id = m.id_of(name);
      if (id < 0) continue;
      Added a;
      a.content = name;
      a.id = id;
      a.normalized = false;
      if (std::none_of(m.added.begin(), m.added.end(), [&](const Added& x) { return x.content == name; })) m.added.push_back(a);
    }
  }
  // added tokens: ids must exist as vocabulary entries (HF keeps the model's id for a token it already knows)
  for (Added& a : m.added) {
    const int known = m.id_of(a.content);
    if (known >= 0) a.id = known;
    else add_vocab(m, a.content, a.id);
    if (static_cast<size_t>(a.id) < m.special_id.size() && a.special) m.special_id[static_cast<size_t>(a.id)] = 1;
  }
  for (size_t i = 0; i < m.added.size(); ++i) {
    if (!m.added[i].normalized) { m.raw_matcher.add(m.added[i].content, static_cast<int>(i)); continue; }
    std::u32string pat = wp::utf8_to_u32(m.added[i].content);  // a "normalized" token is looked for in normalised text, so its pattern is normalised too
    m.normalize(pat);
    m.norm_matcher.add(wp::u32_to_utf8(pat), static_cast<int>(i));
  }
  m.raw_matcher.build();
  m.norm_matcher.build();
  m.unk = m.unk_token.empty() ? -1 : m.id_of(m.unk_token);
  m.bos = m.id_of(m.bos_token);
  m.eos = m.id_of(m.eos_token);
  return ClipTokenizer(std::move(impl));
}

ClipTokenizer ClipTokenizer::from_dir(const std::string& dir) {
  const bool has_vocab = file_exists(dir + "/vocab.json") && file_exists(dir + "/merges.txt");
  const bool has_tj = file_exists(dir + "/tokenizer.json");
  if (!has_vocab && !has_tj) bad(dir + " has neither vocab.json + merges.txt nor tokenizer.json");
  return from_texts(has_vocab ? read_capped(dir + "/vocab.json") : std::string(), has_vocab ? read_capped(dir + "/merges.txt") : std::string(),
                    has_tj ? read_capped(dir + "/tokenizer.json") : std::string());
}

std::vector<int> ClipTokenizer::encode(const std::string& text) const { return impl_->encode(text); }

std::vector<int> ClipTokenizer::encode_for_model(const std::string& text, int max_len) const {
  const Impl& m = *impl_;
  if (m.bos < 0 || m.eos < 0) bad("the vocabulary has no " + std::string(m.bos < 0 ? m.bos_token : m.eos_token));
  if (max_len < 2) throw std::invalid_argument("clip tokenizer: max_len must be at least 2 (<|startoftext|> and <|endoftext|>)");
  std::vector<int> ids = m.encode(text);
  if (ids.size() > static_cast<size_t>(max_len) - 2) ids.resize(static_cast<size_t>(max_len) - 2);
  ids.insert(ids.begin(), m.bos);
  ids.push_back(m.eos);
  return ids;
}

std::string ClipTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  const Impl& m = *impl_;
  const ByteMap& bm = bytemap();
  std::string bytes;
  for (int id : ids) {
    if (id < 0 || static_cast<size_t>(id) >= m.id2tok.size()) continue;
    if (skip_special && m.special_id[static_cast<size_t>(id)]) continue;
    const std::string& t = m.id2tok[static_cast<size_t>(id)];
    for (size_t i = 0; i < t.size();) {
      size_t len = 1;
      const char32_t cp = char_at(t, i, len);
      auto it = bm.byte_of.find(cp);
      if (it != bm.byte_of.end()) bytes += static_cast<char>(it->second);
      i += len;
    }
  }
  std::string text = wp::u32_to_utf8(wp::utf8_to_u32(bytes));  // lossy: bad byte sequences become U+FFFD
  for (size_t at = text.find(m.suffix); at != std::string::npos && !m.suffix.empty(); at = text.find(m.suffix, at + 1)) text.replace(at, m.suffix.size(), " ");
  const std::u32string u = wp::utf8_to_u32(text);
  size_t b = 0, e = u.size();
  auto py_space = [](char32_t c) { return wp::is_whitespace(c) || (c >= 0x1C && c <= 0x1F); };  // Python's str.strip(): White_Space plus U+001C..U+001F
  while (b < e && py_space(u[b])) ++b;
  while (e > b && py_space(u[e - 1])) --e;
  return wp::u32_to_utf8(u.substr(b, e - b));
}

int ClipTokenizer::vocab_size() const { return static_cast<int>(impl_->id2tok.size()); }
int ClipTokenizer::bos_id() const { return impl_->bos; }
int ClipTokenizer::eos_id() const { return impl_->eos; }
int ClipTokenizer::unk_id() const { return impl_->unk; }
std::string ClipTokenizer::id_to_token(int id) const {
  return id >= 0 && static_cast<size_t>(id) < impl_->id2tok.size() ? impl_->id2tok[static_cast<size_t>(id)] : std::string();
}

bool is_clip_tokenizer_dir(const std::string& dir) {
  try {
    if (file_exists(dir + "/tokenizer.json")) {
      const Json tj = parse_json(read_capped(dir + "/tokenizer.json"));
      const Json* model = tj.get("model");
      const Json* mt = model ? model->get("type") : nullptr;
      const Json* suf = model ? model->get("end_of_word_suffix") : nullptr;
      return mt && mt->s == "BPE" && suf && suf->s == "</w>";
    }
    if (file_exists(dir + "/vocab.json") && file_exists(dir + "/merges.txt")) {
      std::ifstream f(dir + "/merges.txt", std::ios::binary);
      std::string head(1 << 16, '\0');
      f.read(&head[0], static_cast<std::streamsize>(head.size()));
      head.resize(static_cast<size_t>(f.gcount()));
      return head.find("</w>") != std::string::npos;
    }
  } catch (const std::exception&) {
  }
  return false;
}

}  // namespace aic::io
