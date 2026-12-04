#include "io/tokenizer.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "io/json.h"

namespace aic::io {

namespace {

// ---- GPT-2 byte <-> printable-unicode mapping ----------------------------------------------
void utf8_append(std::string& out, unsigned cp) {
  if (cp < 0x80) out += static_cast<char>(cp);
  else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
}

struct ByteMap {
  std::string to_char[256];                      // byte -> UTF-8 of its mapped code point
  std::unordered_map<unsigned, int> from_cp;     // mapped code point -> byte
  ByteMap() {
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const unsigned cp = printable ? static_cast<unsigned>(b) : 256u + static_cast<unsigned>(n++);
      utf8_append(to_char[b], cp);
      from_cp[cp] = b;
    }
  }
};
const ByteMap& bytemap() { static const ByteMap m; return m; }

// ---- character classes over UTF-8 -------------------------------------------------------------
enum class Cls { Letter, Digit, Space, Punct };

// Decodes the code point starting at s[i]; sets len to its byte length (invalid bytes count as 1).
unsigned decode_cp(const std::string& s, size_t i, size_t& len) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  if (c < 0x80) { len = 1; return c; }
  const size_t n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
  if (n == 1 || i + n > s.size()) { len = 1; return c; }
  unsigned cp = c & (0xFF >> (n + 1));
  for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  len = n;
  return cp;
}

#include "io/unicode_tables.inc"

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

// \p{L}, \p{N} and \s exactly as the Hugging Face byte-level pre-tokenizer sees them; anything else (punctuation,
// symbols, combining marks, emoji, control characters) is "Punct", i.e. [^\s\p{L}\p{N}].
Cls classify(unsigned cp) {
  if (cp < 128) {
    if (cp >= '0' && cp <= '9') return Cls::Digit;
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return Cls::Letter;
    if (cp == ' ' || (cp >= 9 && cp <= 13)) return Cls::Space;
    return Cls::Punct;
  }
  if (in_ranges(kSpace, kSpace_N, cp)) return Cls::Space;
  if (in_ranges(kNumber, kNumber_N, cp)) return Cls::Digit;
  if (in_ranges(kLetter, kLetter_N, cp)) return Cls::Letter;
  return Cls::Punct;
}

struct Ch { size_t pos, len; Cls cls; unsigned cp; };

std::vector<Ch> chars_of(const std::string& s) {
  std::vector<Ch> v;
  for (size_t i = 0; i < s.size();) {
    size_t len = 1;
    const unsigned cp = decode_cp(s, i, len);
    v.push_back({i, len, classify(cp), cp});
    i += len;
  }
  return v;
}

// GPT-2 pattern on text that contains no digits:
//   's|'t|'re|'ve|'m|'ll|'d| ?L+| ?[^\sLN]+|\s+(?!\S)|\s+
void gpt2_split(const std::string& seg, std::vector<std::string>& out) {
  const std::vector<Ch> c = chars_of(seg);
  const size_t n = c.size();
  auto emit = [&](size_t from, size_t to) {  // chars [from, to)
    if (to > from) out.push_back(seg.substr(c[from].pos, c[to - 1].pos + c[to - 1].len - c[from].pos));
  };
  auto is_ch = [&](size_t i, unsigned cp) { return i < n && c[i].cp == cp; };
  size_t i = 0;
  while (i < n) {
    if (c[i].cp == '\'') {  // contractions
      static const char* const suf[] = {"s", "t", "m", "d", "re", "ve", "ll"};
      bool done = false;
      for (const char* sf : suf) {
        size_t k = 0;
        while (sf[k] && is_ch(i + 1 + k, static_cast<unsigned char>(sf[k]))) ++k;
        if (!sf[k]) { emit(i, i + 1 + k); i += 1 + k; done = true; break; }
      }
      if (done) continue;
    }
    const size_t start = i;
    size_t j = i;
    if (c[j].cp == ' ' && j + 1 < n && c[j + 1].cls != Cls::Space) ++j;  // optional single leading space
    if (j < n && c[j].cls == Cls::Letter) {
      while (j < n && c[j].cls == Cls::Letter) ++j;
      emit(start, j); i = j; continue;
    }
    if (j < n && c[j].cls == Cls::Punct) {
      while (j < n && c[j].cls == Cls::Punct) ++j;
      emit(start, j); i = j; continue;
    }
    // whitespace run: \s+(?!\S) then \s+
    size_t e = i;
    while (e < n && c[e].cls == Cls::Space) ++e;
    if (e < n && e - i >= 2) --e;  // leave the last space to attach to the next word
    emit(i, e); i = e;
  }
}

}  // namespace

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) {
  std::vector<std::string> out;
  const std::vector<Ch> c = chars_of(text);
  size_t seg_start = 0;  // byte offset
  for (size_t i = 0; i < c.size(); ++i) {
    if (c[i].cls != Cls::Digit) continue;
    gpt2_split(text.substr(seg_start, c[i].pos - seg_start), out);  // text before the digit
    out.push_back(text.substr(c[i].pos, c[i].len));                 // each digit on its own
    seg_start = c[i].pos + c[i].len;
  }
  gpt2_split(text.substr(seg_start), out);
  return out;
}

Tokenizer::Tokenizer(const std::string& vocab_json, const std::string& merges_txt) {
  const Json v = parse_json(vocab_json);
  if (v.type != Json::Type::Obj) throw std::runtime_error("tokenizer: vocab.json must be an object");
  int max_id = -1;
  for (const auto& [tok, id] : v.o) max_id = std::max(max_id, static_cast<int>(id.n));
  id_to_token_.assign(static_cast<size_t>(max_id + 1), std::string());
  is_special_.assign(static_cast<size_t>(max_id + 1), 0);
  for (const auto& [tok, idj] : v.o) {
    const int id = static_cast<int>(idj.n);
    token_to_id_[tok] = id;
    id_to_token_[static_cast<size_t>(id)] = tok;
    // Special tokens (<|endoftext|>, <|im_start|>, ...) sit at the start of the vocabulary.
    if (id < 32 && tok.size() > 2 && tok.front() == '<' && tok.back() == '>') { is_special_[static_cast<size_t>(id)] = 1; specials_.push_back(tok); }
  }
  auto eos = token_to_id_.find("<|endoftext|>");
  eos_ = eos == token_to_id_.end() ? 0 : eos->second;
  int rank = 0;
  size_t pos = 0;
  while (pos < merges_txt.size()) {
    size_t nl = merges_txt.find('\n', pos);
    if (nl == std::string::npos) nl = merges_txt.size();
    std::string line = merges_txt.substr(pos, nl - pos);
    pos = nl + 1;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    merge_rank_.emplace(line, rank++);
  }
}

std::string Tokenizer::byte_level_vocab_json() {
  std::string v = "{\"<|endoftext|>\": 0";
  for (int b = 0; b < 256; ++b) {
    const std::string& c = bytemap().to_char[b];
    v += ", \"" + (c == "\"" ? std::string("\\\"") : c == "\\" ? std::string("\\\\") : c) + "\": " + std::to_string(b + 1);
  }
  return v + "}";
}

Tokenizer Tokenizer::from_dir(const std::string& dir) { return Tokenizer(read_file(dir + "/vocab.json"), read_file(dir + "/merges.txt")); }

std::vector<int> Tokenizer::encode_piece(const std::string& piece) const {
  auto hit = cache_.find(piece);
  if (hit != cache_.end()) return hit->second;
  // bytes -> mapped unicode symbols
  std::vector<std::string> sym;
  for (unsigned char b : piece) sym.push_back(bytemap().to_char[b]);
  // repeatedly merge the adjacent pair with the lowest rank
  while (sym.size() > 1) {
    int best = INT_MAX; size_t at = 0;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
      if (it != merge_rank_.end() && it->second < best) { best = it->second; at = i; }
    }
    if (best == INT_MAX) break;
    sym[at] += sym[at + 1];
    sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  }
  std::vector<int> ids;
  for (const std::string& s : sym) {
    auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) { ids.push_back(it->second); continue; }
    // unknown merge result (should not happen with a consistent vocab): fall back to single bytes
    size_t i = 0;
    while (i < s.size()) {
      size_t len = 1;
      decode_cp(s, i, len);
      auto bt = token_to_id_.find(s.substr(i, len));
      if (bt != token_to_id_.end()) ids.push_back(bt->second);
      i += len;
    }
  }
  if (cache_.size() < 200000) cache_[piece] = ids;
  return ids;
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  std::vector<int> ids;
  size_t pos = 0;
  while (pos < text.size()) {
    // earliest literal special token at or after pos
    size_t sp = std::string::npos; const std::string* which = nullptr;
    for (const std::string& s : specials_) {
      const size_t f = text.find(s, pos);
      if (f != std::string::npos && (sp == std::string::npos || f < sp)) { sp = f; which = &s; }
    }
    const size_t end = sp == std::string::npos ? text.size() : sp;
    for (const std::string& p : pretokenize(text.substr(pos, end - pos)))
      for (int id : encode_piece(p)) ids.push_back(id);
    if (sp == std::string::npos) break;
    ids.push_back(token_to_id_.at(*which));
    pos = sp + which->size();
  }
  return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) {
    if (id < 0 || id >= vocab_size()) continue;
    const std::string& t = id_to_token_[static_cast<size_t>(id)];
    if (is_special_[static_cast<size_t>(id)]) { out += t; continue; }
    for (size_t i = 0; i < t.size();) {
      size_t len = 1;
      const unsigned cp = decode_cp(t, i, len);
      auto it = bytemap().from_cp.find(cp);
      if (it != bytemap().from_cp.end()) out += static_cast<char>(it->second);
      i += len;
    }
  }
  return out;
}

}  // namespace aic::io
