#include "io/whisper_tokenizer.h"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>

#include "io/json.h"

namespace aic::io {

namespace {

constexpr int kMaxId = 4000000;  // ids above this are refused (a hostile vocab.json must not allocate gigabytes)

// ---- GPT-2 byte <-> printable code point mapping ----------------------------------------------------------------------------------
void utf8_append(std::string& out, unsigned cp) {
  if (cp < 0x80) out += static_cast<char>(cp);
  else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
}

struct ByteMap {
  std::string to_char[256];     // byte -> UTF-8 of its mapped code point
  int byte_of[324];             // mapped code point (< 324) -> byte, -1 if none
  ByteMap() {
    for (int& v : byte_of) v = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
      const unsigned cp = printable ? static_cast<unsigned>(b) : 256u + static_cast<unsigned>(n++);
      utf8_append(to_char[b], cp);
      byte_of[cp] = b;
    }
  }
};
const ByteMap& bytemap() { static const ByteMap m; return m; }

// Decodes the (valid) UTF-8 character at s[i]; len = its byte length. Anything malformed counts as one byte (callers that need
// correctness feed repaired text; this keeps the loops bounded for token strings read from a file).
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
#include "io/whisper_decimal.inc"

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

enum class Cls : unsigned char { Letter, Digit, Space, Punct };
// \p{L}, \p{N}, \s as the Oniguruma regex of the tokenizers library sees them; everything else is [^\s\p{L}\p{N}]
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
bool is_decimal(unsigned cp) { return cp < 128 ? (cp >= '0' && cp <= '9') : in_ranges(kDecimal, kDecimal_N, cp); }

bool is_timestamp_token(const std::string& s) {  // <|d+.d+|> with ASCII digits (the added tokens of Whisper)
  if (s.size() < 7 || s.compare(0, 2, "<|") != 0 || s.compare(s.size() - 2, 2, "|>") != 0) return false;
  size_t i = 2;
  const size_t end = s.size() - 2;
  size_t d1 = 0, d2 = 0;
  while (i < end && s[i] >= '0' && s[i] <= '9') { ++i; ++d1; }
  if (i >= end || s[i] != '.') return false;
  ++i;
  while (i < end && s[i] >= '0' && s[i] <= '9') { ++i; ++d2; }
  return i == end && d1 > 0 && d2 > 0;
}

std::string token_to_bytes(const std::string& tok) {
  std::string out;
  const ByteMap& bm = bytemap();
  for (size_t i = 0; i < tok.size();) {
    size_t len = 1;
    const unsigned cp = decode_cp(tok, i, len);
    if (cp < 324 && bm.byte_of[cp] >= 0) out += static_cast<char>(bm.byte_of[cp]);  // characters outside the byte alphabet are dropped (tokenizers' ByteLevel decoder)
    i += len;
  }
  return out;
}

}  // namespace

// ---- UTF-8 repair / timestamps ------------------------------------------------------------------------------------------------------

std::string WhisperTokenizer::utf8_lossy(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    if (b < 0x80) { out += static_cast<char>(b); ++i; continue; }
    int need = 0;
    unsigned lo = 0x80, hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) need = 1;
    else if (b == 0xE0) { need = 2; lo = 0xA0; }
    else if (b >= 0xE1 && b <= 0xEC) need = 2;
    else if (b == 0xED) { need = 2; hi = 0x9F; }
    else if (b >= 0xEE && b <= 0xEF) need = 2;
    else if (b == 0xF0) { need = 3; lo = 0x90; }
    else if (b >= 0xF1 && b <= 0xF3) need = 3;
    else if (b == 0xF4) { need = 3; hi = 0x8F; }
    else { out += "\xEF\xBF\xBD"; ++i; continue; }
    size_t j = i + 1;
    int got = 0;
    while (got < need && j < n) {
      const unsigned char c = static_cast<unsigned char>(s[j]);
      if (c < lo || c > hi) break;
      lo = 0x80; hi = 0xBF;
      ++j; ++got;
    }
    if (got == need) out.append(s, i, j - i);
    else out += "\xEF\xBF\xBD";  // one replacement for the maximal valid prefix; the offending byte is looked at again
    i = j;
  }
  return out;
}

std::string WhisperTokenizer::strip_timestamps(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    if (s[i] == '<' && i + 1 < s.size() && s[i + 1] == '|') {
      size_t j = i + 2, digits = 0;
      auto run = [&]() {
        size_t d = 0;
        while (j < s.size()) {
          size_t len = 1;
          const unsigned cp = decode_cp(s, j, len);
          if (!is_decimal(cp)) break;
          j += len; ++d;
        }
        return d;
      };
      digits = run();
      if (digits > 0 && j < s.size() && s[j] == '.') {
        ++j;
        if (run() > 0 && j + 1 < s.size() && s[j] == '|' && s[j + 1] == '>') { i = j + 2; continue; }
      }
    }
    out += s[i++];
  }
  return out;
}

std::string WhisperTokenizer::byte_level_vocab_json() {
  std::string v = "{";
  for (int b = 0; b < 256; ++b) {
    const std::string& c = bytemap().to_char[b];
    v += (b ? ", \"" : "\"") + (c == "\"" ? std::string("\\\"") : c == "\\" ? std::string("\\\\") : c) + "\": " + std::to_string(b);
  }
  return v + "}";
}

// ---- pre-tokenizer: the GPT-2 regex ---------------------------------------------------------------------------------------------------

std::vector<std::pair<size_t, size_t>> WhisperTokenizer::pretokenize(const std::string& s) {
  struct Ch { size_t pos; unsigned cp; Cls cls; };
  std::vector<Ch> c;
  c.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    size_t len = 1;
    const unsigned cp = decode_cp(s, i, len);
    c.push_back({i, cp, classify(cp)});
    i += len;
  }
  const size_t n = c.size();
  std::vector<std::pair<size_t, size_t>> out;
  auto emit = [&](size_t from, size_t to) {  // chars [from, to)
    if (to > from) out.emplace_back(c[from].pos, (to < n ? c[to].pos : s.size()));
  };
  auto is_cp = [&](size_t i, unsigned cp) { return i < n && c[i].cp == cp; };
  size_t i = 0;
  while (i < n) {
    if (c[i].cp == '\'') {  // 's|'t|'re|'ve|'m|'ll|'d, in this order (case-sensitive)
      static const char* const suf[] = {"s", "t", "re", "ve", "m", "ll", "d"};
      bool done = false;
      for (const char* sf : suf) {
        size_t k = 0;
        while (sf[k] && is_cp(i + 1 + k, static_cast<unsigned char>(sf[k]))) ++k;
        if (!sf[k]) { emit(i, i + 1 + k); i += 1 + k; done = true; break; }
      }
      if (done) continue;
    }
    // ` ?\p{L}+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: one optional U+0020 (not any whitespace), then a run of one class
    size_t j = i;
    if (c[j].cp == ' ' && j + 1 < n) ++j;
    if (j < n && (c[j].cls == Cls::Letter || c[j].cls == Cls::Digit || c[j].cls == Cls::Punct)) {
      const Cls k = c[j].cls;
      while (j < n && c[j].cls == k) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    // \s+(?!\S): the whitespace run without its last character when a non-space follows, the whole run at the end; else \s+
    size_t e = i;
    while (e < n && c[e].cls == Cls::Space) ++e;
    if (e < n && e - i >= 2) --e;
    emit(i, e);
    i = e;
  }
  return out;
}

// ---- construction ---------------------------------------------------------------------------------------------------------------------

WhisperTokenizer WhisperTokenizer::build(const std::vector<std::pair<std::string, int>>& vocab, const std::vector<std::pair<std::string, std::string>>& merges,
                                         std::vector<Added> added) {
  WhisperTokenizer t;
  int max_id = -1;
  for (const auto& [tok, id] : vocab) {
    if (id < 0 || id > kMaxId) throw std::runtime_error("tokenizer: token id " + std::to_string(id) + " is outside 0.." + std::to_string(kMaxId));
    max_id = std::max(max_id, id);
  }
  for (const Added& a : added) {
    if (a.id < 0 || a.id > kMaxId) throw std::runtime_error("tokenizer: added token id " + std::to_string(a.id) + " is outside 0.." + std::to_string(kMaxId));
    max_id = std::max(max_id, a.id);
  }
  const size_t n = static_cast<size_t>(max_id + 1);
  t.id_to_token_.assign(n, std::string());
  t.bytes_.assign(n, std::string());
  t.present_.assign(n, 0);
  t.special_.assign(n, 0);
  for (const auto& [tok, id] : vocab) {
    if (t.present_[static_cast<size_t>(id)]) throw std::runtime_error("tokenizer: two vocabulary entries have the id " + std::to_string(id));
    if (!t.token_to_id_.emplace(tok, id).second) throw std::runtime_error("tokenizer: the token \"" + tok + "\" appears twice in the vocabulary");
    t.id_to_token_[static_cast<size_t>(id)] = tok;
    t.bytes_[static_cast<size_t>(id)] = token_to_bytes(tok);
    t.present_[static_cast<size_t>(id)] = 1;
  }
  // byte-level symbols: every byte needs its token
  const ByteMap& bm = bytemap();
  for (int b = 0; b < 256; ++b) {
    auto it = t.token_to_id_.find(bm.to_char[b]);
    if (it == t.token_to_id_.end()) throw std::runtime_error("tokenizer: the vocabulary has no token for byte " + std::to_string(b) + " (not a byte-level BPE vocabulary)");
    t.byte_id_[b] = it->second;
  }
  // merges: both parts and the result must be vocabulary tokens
  t.merges_.reserve(merges.size());
  int rank = 0;
  for (const auto& [a, b] : merges) {
    auto ia = t.token_to_id_.find(a), ib = t.token_to_id_.find(b), im = t.token_to_id_.find(a + b);
    if (ia == t.token_to_id_.end() || ib == t.token_to_id_.end() || im == t.token_to_id_.end())
      throw std::runtime_error("tokenizer: merge " + std::to_string(rank) + " (\"" + a + " " + b + "\") uses a token that is not in the vocabulary");
    const unsigned long long key = (static_cast<unsigned long long>(ia->second) << 32) | static_cast<unsigned>(ib->second);
    t.merges_.emplace(key, Merge{rank, im->second});
    ++rank;
  }
  // added tokens: override the id -> text table, matched literally in text
  t.trie_.emplace_back();
  for (const Added& a : added) {
    if (a.content.empty()) throw std::runtime_error("tokenizer: an added token has no content");
    const size_t id = static_cast<size_t>(a.id);
    t.token_to_id_[a.content] = a.id;
    t.id_to_token_[id] = a.content;
    t.bytes_[id] = token_to_bytes(a.content);
    t.present_[id] = 1;
    t.special_[id] = a.special ? 1 : 0;
    int node = 0;
    for (unsigned char ch : a.content) {
      if (t.trie_[static_cast<size_t>(node)].child[ch] < 0) {
        t.trie_[static_cast<size_t>(node)].child[ch] = static_cast<int>(t.trie_.size());
        t.trie_.emplace_back();
      }
      node = t.trie_[static_cast<size_t>(node)].child[ch];
    }
    t.trie_[static_cast<size_t>(node)].token = a.id;
  }
  t.prompt_id_ = t.token_id("<|startofprev|>");
  t.sot_id_ = t.token_id("<|startoftranscript|>");
  return t;
}

namespace {
std::vector<std::pair<std::string, std::string>> read_merges_txt(const std::string& txt) {
  std::vector<std::pair<std::string, std::string>> m;
  size_t pos = 0, line_no = 0;
  while (pos < txt.size()) {
    size_t nl = txt.find('\n', pos);
    if (nl == std::string::npos) nl = txt.size();
    std::string line = txt.substr(pos, nl - pos);
    pos = nl + 1;
    ++line_no;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line_no == 1 && line.rfind("#version", 0) == 0) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size() || line.find(' ', sp + 1) != std::string::npos)
      throw std::runtime_error("merges.txt line " + std::to_string(line_no) + ": expected two tokens separated by one space");
    m.emplace_back(line.substr(0, sp), line.substr(sp + 1));
  }
  return m;
}
int json_int_id(const Json& j, const char* what) {
  if (j.type != Json::Type::Num || !(j.n >= 0) || j.n > kMaxId || j.n != static_cast<double>(static_cast<long long>(j.n)))
    throw std::runtime_error(std::string("tokenizer: ") + what + " is not a token id");
  return static_cast<int>(j.n);
}
}  // namespace

WhisperTokenizer WhisperTokenizer::from_files(const std::string& vocab_json, const std::string& merges_txt, const std::string& added_tokens_json,
                                              const std::string& tokenizer_config_json) {
  const Json v = parse_json(vocab_json);
  if (v.type != Json::Type::Obj) throw std::runtime_error("vocab.json: not a JSON object");
  std::vector<std::pair<std::string, int>> vocab;
  vocab.reserve(v.o.size());
  for (const auto& m : v.o) vocab.emplace_back(m.first, json_int_id(m.second, "a vocab.json value"));
  std::vector<Added> added;
  if (!added_tokens_json.empty()) {
    const Json a = parse_json(added_tokens_json);
    if (a.type != Json::Type::Obj) throw std::runtime_error("added_tokens.json: not a JSON object");
    for (const auto& m : a.o) {
      Added x;
      x.content = m.first;
      x.id = json_int_id(m.second, "an added_tokens.json value");
      x.special = !is_timestamp_token(x.content);
      added.push_back(std::move(x));
    }
  }
  if (!tokenizer_config_json.empty()) {
    const Json c = parse_json(tokenizer_config_json);
    const Json* d = c.get("added_tokens_decoder");
    if (d && d->type == Json::Type::Obj) {
      for (const auto& m : d->o) {
        const Json* content = m.second.get("content");
        if (!content || content->type != Json::Type::Str) continue;
        const Json* sp = m.second.get("special");
        const bool special = sp && sp->type == Json::Type::Bool ? sp->b : !is_timestamp_token(content->s);
        bool found = false;
        for (Added& x : added) if (x.content == content->s) { x.special = special; found = true; }
        if (!found) {
          char* end = nullptr;
          const long id = std::strtol(m.first.c_str(), &end, 10);
          if (end == m.first.c_str() || *end || id < 0 || id > kMaxId) throw std::runtime_error("tokenizer_config.json: added_tokens_decoder key \"" + m.first + "\" is not a token id");
          Added x;
          x.content = content->s; x.id = static_cast<int>(id); x.special = special;
          added.push_back(std::move(x));
        }
      }
    }
  }
  return build(vocab, read_merges_txt(merges_txt), std::move(added));
}

WhisperTokenizer WhisperTokenizer::from_tokenizer_json(const std::string& text) {
  const Json j = parse_json(text);
  if (j.type != Json::Type::Obj) throw std::runtime_error("tokenizer.json: not a JSON object");
  if (const Json* nm = j.get("normalizer"); nm && nm->type != Json::Type::Null) throw std::runtime_error("tokenizer.json: a normalizer is not supported (Whisper's tokenizer has none)");
  if (const Json* pt = j.get("pre_tokenizer"); pt && pt->type == Json::Type::Obj) {
    const Json* ty = pt->get("type");
    if (!ty || ty->s != "ByteLevel") throw std::runtime_error("tokenizer.json: the pre-tokenizer \"" + (ty ? ty->s : std::string()) + "\" is not supported (ByteLevel only)");
    if (const Json* ap = pt->get("add_prefix_space"); ap && ap->type == Json::Type::Bool && ap->b) throw std::runtime_error("tokenizer.json: add_prefix_space is not supported");
    if (const Json* ur = pt->get("use_regex"); ur && ur->type == Json::Type::Bool && !ur->b) throw std::runtime_error("tokenizer.json: ByteLevel without the GPT-2 regex is not supported");
  }
  const Json* model = j.get("model");
  if (!model || model->type != Json::Type::Obj) throw std::runtime_error("tokenizer.json: no model section");
  if (const Json* ty = model->get("type"); ty && ty->s != "BPE") throw std::runtime_error("tokenizer.json: the model \"" + ty->s + "\" is not BPE");
  if (const Json* im = model->get("ignore_merges"); im && im->type == Json::Type::Bool && im->b) throw std::runtime_error("tokenizer.json: ignore_merges is not supported");
  const Json* vj = model->get("vocab");
  if (!vj || vj->type != Json::Type::Obj) throw std::runtime_error("tokenizer.json: model.vocab is missing");
  std::vector<std::pair<std::string, int>> vocab;
  vocab.reserve(vj->o.size());
  for (const auto& m : vj->o) vocab.emplace_back(m.first, json_int_id(m.second, "a model.vocab value"));
  std::vector<std::pair<std::string, std::string>> merges;
  if (const Json* mj = model->get("merges"); mj && mj->type == Json::Type::Arr) {
    merges.reserve(mj->a.size());
    size_t k = 0;
    for (const Json& e : mj->a) {
      ++k;
      if (e.type == Json::Type::Str) {  // "a b"
        const size_t sp = e.s.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= e.s.size() || e.s.find(' ', sp + 1) != std::string::npos)
          throw std::runtime_error("tokenizer.json: merge " + std::to_string(k) + " is not two tokens separated by one space");
        merges.emplace_back(e.s.substr(0, sp), e.s.substr(sp + 1));
      } else if (e.type == Json::Type::Arr && e.a.size() == 2 && e.a[0].type == Json::Type::Str && e.a[1].type == Json::Type::Str) {  // ["a", "b"]
        merges.emplace_back(e.a[0].s, e.a[1].s);
      } else {
        throw std::runtime_error("tokenizer.json: merge " + std::to_string(k) + " has an unknown form");
      }
    }
  }
  std::vector<Added> added;
  if (const Json* aj = j.get("added_tokens"); aj && aj->type == Json::Type::Arr) {
    for (const Json& e : aj->a) {
      const Json* content = e.get("content");
      const Json* id = e.get("id");
      if (!content || content->type != Json::Type::Str || !id) throw std::runtime_error("tokenizer.json: an added token lacks content or id");
      for (const char* flag : {"lstrip", "rstrip", "single_word"})
        if (const Json* f = e.get(flag); f && f->type == Json::Type::Bool && f->b) throw std::runtime_error(std::string("tokenizer.json: added tokens with ") + flag + " are not supported");
      Added a;
      a.content = content->s;
      a.id = json_int_id(*id, "an added token id");
      const Json* sp = e.get("special");
      a.special = sp && sp->type == Json::Type::Bool ? sp->b : !is_timestamp_token(a.content);
      added.push_back(std::move(a));
    }
  }
  return build(vocab, merges, std::move(added));
}

WhisperTokenizer WhisperTokenizer::from_dir(const std::string& dir) {
  auto exists = [](const std::string& p) { try { read_file(p); return true; } catch (const std::exception&) { return false; } };
  if (exists(dir + "/tokenizer.json")) return from_tokenizer_json(read_file(dir + "/tokenizer.json"));
  std::string added, config;
  if (exists(dir + "/added_tokens.json")) added = read_file(dir + "/added_tokens.json");
  if (exists(dir + "/tokenizer_config.json")) config = read_file(dir + "/tokenizer_config.json");
  return from_files(read_file(dir + "/vocab.json"), read_file(dir + "/merges.txt"), added, config);
}

// ---- encode ---------------------------------------------------------------------------------------------------------------------------

int WhisperTokenizer::token_id(const std::string& token) const {
  auto it = token_to_id_.find(token);
  return it == token_to_id_.end() ? -1 : it->second;
}
const std::string& WhisperTokenizer::token_text(int id) const {
  static const std::string empty;
  return known(id) ? id_to_token_[static_cast<size_t>(id)] : empty;
}
bool WhisperTokenizer::is_special(int id) const { return known(id) && special_[static_cast<size_t>(id)]; }

size_t WhisperTokenizer::match_added(const std::string& s, size_t at, int& id) const {
  int node = 0;
  size_t best = 0;
  for (size_t i = at; i < s.size(); ++i) {
    node = trie_[static_cast<size_t>(node)].child[static_cast<unsigned char>(s[i])];
    if (node < 0) break;
    if (trie_[static_cast<size_t>(node)].token >= 0) { best = i + 1 - at; id = trie_[static_cast<size_t>(node)].token; }
  }
  return best;
}

void WhisperTokenizer::bpe_word(const unsigned char* p, size_t n, std::vector<int>& out) const {
  if (n == 0) return;
  if (n == 1) { out.push_back(byte_id_[p[0]]); return; }
  std::vector<int> id(n), prev(n), next(n);
  std::vector<char> alive(n, 1);
  for (size_t i = 0; i < n; ++i) {
    id[i] = byte_id_[p[i]];
    prev[i] = static_cast<int>(i) - 1;
    next[i] = i + 1 < n ? static_cast<int>(i + 1) : -1;
  }
  struct Cand { int rank, pos, left, right, merged; };
  auto later = [](const Cand& a, const Cand& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };  // lowest rank first, then leftmost
  std::priority_queue<Cand, std::vector<Cand>, decltype(later)> heap(later);
  auto push = [&](int pos) {
    const int nx = next[static_cast<size_t>(pos)];
    if (nx < 0) return;
    const unsigned long long key = (static_cast<unsigned long long>(static_cast<unsigned>(id[static_cast<size_t>(pos)])) << 32) | static_cast<unsigned>(id[static_cast<size_t>(nx)]);
    auto it = merges_.find(key);
    if (it != merges_.end()) heap.push({it->second.rank, pos, id[static_cast<size_t>(pos)], id[static_cast<size_t>(nx)], it->second.merged});
  };
  for (size_t i = 0; i + 1 < n; ++i) push(static_cast<int>(i));
  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    const size_t pos = static_cast<size_t>(c.pos);
    if (!alive[pos] || id[pos] != c.left) continue;
    const int nx = next[pos];
    if (nx < 0 || id[static_cast<size_t>(nx)] != c.right) continue;  // the pair at this position changed since it was queued
    id[pos] = c.merged;
    alive[static_cast<size_t>(nx)] = 0;
    next[pos] = next[static_cast<size_t>(nx)];
    if (next[pos] >= 0) prev[static_cast<size_t>(next[pos])] = c.pos;
    if (prev[pos] >= 0) push(prev[pos]);
    push(c.pos);
  }
  for (int i = 0; i >= 0; i = next[static_cast<size_t>(i)]) out.push_back(id[static_cast<size_t>(i)]);
}

std::vector<int> WhisperTokenizer::encode(const std::string& raw) const {
  const std::string text = utf8_lossy(raw);
  std::vector<int> ids;
  size_t pos = 0, i = 0;
  auto flush = [&](size_t end) {
    if (end <= pos) return;
    const std::string seg = text.substr(pos, end - pos);
    for (const auto& [a, b] : pretokenize(seg)) bpe_word(reinterpret_cast<const unsigned char*>(seg.data()) + a, b - a, ids);
  };
  while (i < text.size()) {
    int id = -1;
    const size_t len = trie_.size() > 1 ? match_added(text, i, id) : 0;
    if (len > 0) {
      flush(i);
      ids.push_back(id);
      i += len;
      pos = i;
    } else {
      ++i;
    }
  }
  flush(text.size());
  return ids;
}

// ---- decode ---------------------------------------------------------------------------------------------------------------------------

std::string WhisperTokenizer::decode_bytes(const std::vector<int>& ids_in, bool skip_special) const {
  const std::vector<int>* ids = &ids_in;
  std::vector<int> stripped;
  if (skip_special && !ids_in.empty() && prompt_id_ >= 0 && ids_in[0] == prompt_id_) {  // _strip_prompt: a prompt is cut off before <|startoftranscript|>
    const auto sot = sot_id_ >= 0 ? std::find(ids_in.begin(), ids_in.end(), sot_id_) : ids_in.end();
    if (sot != ids_in.end()) stripped.assign(sot, ids_in.end());
    ids = &stripped;
  }
  std::string out;
  for (int id : *ids) {
    if (!known(id)) continue;
    if (skip_special && special_[static_cast<size_t>(id)]) continue;
    out += bytes_[static_cast<size_t>(id)];
  }
  return out;
}

std::string WhisperTokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  return strip_timestamps(utf8_lossy(decode_bytes(ids, skip_special)));
}

}  // namespace aic::io
