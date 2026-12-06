#include "io/esm_tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

#include "io/json.h"

namespace aic::io {

namespace {

constexpr size_t kMaxTokens = 1u << 20;
constexpr size_t kMaxTokenChars = 64;  // the Trie bookkeeping is O(token length) per character: bound it for hostile vocabularies

// Strict-enough UTF-8 decoder: every invalid byte becomes U+FFFD (the reference never sees invalid input).
std::u32string decode_utf8(const std::string& s) {
  std::u32string out;
  out.reserve(s.size());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { out.push_back(c); ++i; continue; }
    int len = 0;
    char32_t cp = 0, min = 0;
    if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; min = 0x80; }
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; min = 0x800; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; min = 0x10000; }
    bool ok = len > 0 && i + static_cast<size_t>(len) <= n;
    for (int k = 1; ok && k < len; ++k) {
      const unsigned char d = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
      if ((d & 0xC0) != 0x80) ok = false; else cp = (cp << 6) | (d & 0x3F);
    }
    if (ok && (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))) ok = false;
    if (ok) { out.push_back(cp); i += static_cast<size_t>(len); }
    else { out.push_back(0xFFFD); ++i; }
  }
  return out;
}

void append_utf8(std::string& out, char32_t cp) {
  if (cp < 0x80) out.push_back(static_cast<char>(cp));
  else if (cp < 0x800) { out.push_back(static_cast<char>(0xC0 | (cp >> 6))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
  else if (cp < 0x10000) { out.push_back(static_cast<char>(0xE0 | (cp >> 12))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
  else { out.push_back(static_cast<char>(0xF0 | (cp >> 18))); out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F))); out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F))); out.push_back(static_cast<char>(0x80 | (cp & 0x3F))); }
}

std::string to_utf8(const std::u32string& s, size_t a, size_t b) {
  std::string out;
  for (size_t i = a; i < b; ++i) append_utf8(out, s[i]);
  return out;
}

// Python str.isspace() (what str.split() / str.strip() use).
bool py_space(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// Python str.splitlines() line boundaries.
bool py_line_break(char32_t c) {
  return c == 0x0A || c == 0x0B || c == 0x0C || c == 0x0D || c == 0x1C || c == 0x1D || c == 0x1E || c == 0x85 || c == 0x2028 || c == 0x2029;
}

std::vector<std::string> split_vocab_lines(const std::string& text) {
  const std::u32string u = decode_utf8(text);
  std::vector<std::string> lines;
  size_t a = 0;
  auto flush = [&](size_t b) {
    size_t s = a, e = b;
    while (s < e && py_space(u[s])) ++s;
    while (e > s && py_space(u[e - 1])) --e;
    lines.push_back(to_utf8(u, s, e));
  };
  for (size_t i = 0; i < u.size(); ++i) {
    if (!py_line_break(u[i])) continue;
    flush(i);
    if (u[i] == 0x0D && i + 1 < u.size() && u[i + 1] == 0x0A) ++i;
    a = i + 1;
    if (lines.size() > kMaxTokens) throw std::runtime_error("esm vocab: more than " + std::to_string(kMaxTokens) + " lines");
  }
  if (a < u.size()) flush(u.size());
  return lines;
}

}  // namespace

// "eos_token" of one JSON text: absent -> nullopt-like (found = false); null -> add = false; string / AddedToken -> that token.
static bool eos_of(const std::string& text, const char* file, EsmEosPolicy& out) {
  if (text.empty()) return false;
  Json j;
  try { j = parse_json(text); } catch (const std::exception& e) { throw std::runtime_error(std::string("esm tokenizer: ") + file + ": " + e.what()); }
  if (j.type != Json::Type::Obj) throw std::runtime_error(std::string("esm tokenizer: ") + file + " is not a JSON object");
  const Json* v = nullptr;
  for (const Member& m : j.o) if (m.first == "eos_token") v = &m.second;  // the last duplicate wins, like Python's json
  if (!v) return false;
  if (v->type == Json::Type::Null) { out.add = false; return true; }
  const Json* str = v;
  if (v->type == Json::Type::Obj) str = v->get("content");
  if (!str || str->type != Json::Type::Str || str->s.empty()) throw std::runtime_error(std::string("esm tokenizer: ") + file + ": \"eos_token\" must be null or a token string");
  out.add = true;
  out.token = str->s;
  return true;
}

EsmEosPolicy parse_esm_eos_policy(const std::string& tokenizer_config_json, const std::string& special_tokens_map_json) {
  EsmEosPolicy p;
  // special_tokens_map.json overrides tokenizer_config.json, which overrides the constructor default
  if (!eos_of(special_tokens_map_json, "special_tokens_map.json", p)) eos_of(tokenizer_config_json, "tokenizer_config.json", p);
  return p;
}

EsmEosPolicy read_esm_eos_policy(const std::string& dir) {
  constexpr std::uintmax_t kMaxConfigBytes = 16u << 20;  // a tokenizer config is a few hundred bytes; do not slurp a hostile file
  auto slurp = [&](const char* name) {
    const std::string path = dir + "/" + name;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return std::string();
    if (std::filesystem::file_size(path, ec) > kMaxConfigBytes) throw std::runtime_error(std::string("esm tokenizer: ") + name + " is larger than 16 MB");
    return read_file(path);
  };
  return parse_esm_eos_policy(slurp("tokenizer_config.json"), slurp("special_tokens_map.json"));
}

EsmTokenizer EsmTokenizer::from_file(const std::string& path, const EsmEosPolicy& eos) { return from_text(read_file(path), eos); }
EsmTokenizer EsmTokenizer::from_dir(const std::string& dir) { return from_file(dir + "/vocab.txt", read_esm_eos_policy(dir)); }
EsmTokenizer EsmTokenizer::from_text(const std::string& text, const EsmEosPolicy& eos) {
  EsmTokenizer t;
  t.build(split_vocab_lines(text), eos);
  return t;
}
EsmTokenizer EsmTokenizer::from_tokens(const std::vector<std::string>& tokens, const EsmEosPolicy& eos) {
  EsmTokenizer t;
  t.build(tokens, eos);
  return t;
}

void EsmTokenizer::build(std::vector<std::string> tokens, const EsmEosPolicy& eos) {
  if (tokens.empty()) throw std::runtime_error("esm vocab: no tokens");
  if (tokens.size() > kMaxTokens) throw std::runtime_error("esm vocab: too many tokens");
  tokens_ = std::move(tokens);
  trie_.assign(1, Node{});
  for (size_t i = 0; i < tokens_.size(); ++i) {
    id_[tokens_[i]] = static_cast<int>(i);  // the last duplicate wins
    const std::u32string u = decode_utf8(tokens_[i]);
    if (u.size() > kMaxTokenChars) throw std::runtime_error("esm vocab: token " + std::to_string(i) + " is longer than " + std::to_string(kMaxTokenChars) + " characters");
    if (u.empty()) continue;  // Trie.add ignores the empty string
    int node = 0;
    for (char32_t ch : u) {
      auto it = trie_[static_cast<size_t>(node)].next.find(ch);
      if (it == trie_[static_cast<size_t>(node)].next.end()) {
        trie_.push_back(Node{});
        trie_[static_cast<size_t>(node)].next.emplace(ch, static_cast<int>(trie_.size()) - 1);
        node = static_cast<int>(trie_.size()) - 1;
      } else node = it->second;
    }
    trie_[static_cast<size_t>(node)].term = true;
  }
  auto need = [&](const char* name) {
    auto it = id_.find(name);
    if (it == id_.end()) throw std::runtime_error(std::string("esm vocab: the special token ") + name + " is missing");
    return it->second;
  };
  cls_ = need("<cls>");
  pad_ = need("<pad>");
  unk_ = need("<unk>");
  mask_ = need("<mask>");
  if (auto it = id_.find("<eos>"); it != id_.end()) eos_literal_ = it->second;
  eos_ = -1;
  if (eos.add) {
    auto it = id_.find(eos.token);
    if (it == id_.end()) throw std::runtime_error("esm vocab: the end token " + eos.token + " is missing" + (eos.token == "<eos>" ? " (a folder whose tokenizer_config.json says \"eos_token\": null needs no end token)" : ""));
    eos_ = it->second;
  }
}

const std::string& EsmTokenizer::token(int id) const {
  if (id < 0 || id >= vocab_size()) throw std::out_of_range("esm tokenizer: id " + std::to_string(id) + " is outside the vocabulary");
  return tokens_[static_cast<size_t>(id)];
}

int EsmTokenizer::id_of(const std::string& tok) const {
  auto it = id_.find(tok);
  return it == id_.end() ? unk_ : it->second;
}

// transformers.tokenization_python.Trie.split, same control flow (including the lookahead over `states` entries that were
// already marked for removal): returns the [begin, end) cut positions as pieces.
std::vector<std::pair<size_t, size_t>> EsmTokenizer::trie_split(const std::u32string& text) const {
  const long n = static_cast<long>(text.size());
  const auto child = [&](int node, char32_t ch) -> int {
    const auto& m = trie_[static_cast<size_t>(node)].next;
    auto it = m.find(ch);
    return it == m.end() ? -1 : it->second;
  };
  const auto term = [&](int node) { return trie_[static_cast<size_t>(node)].term; };
  bool any = false;
  for (char32_t ch : text) if (child(0, ch) >= 0) { any = true; break; }
  if (!any) {
    std::vector<std::pair<size_t, size_t>> whole;
    if (n > 0) whole.emplace_back(0, static_cast<size_t>(n));
    return whole;
  }
  std::vector<std::pair<long, int>> states;  // (start, trie node), insertion order = ascending start
  std::vector<long> offsets{0};
  long skip = 0;
  for (long current = 0; current < n; ++current) {
    const char32_t ch = text[static_cast<size_t>(current)];
    if (skip && current < skip) continue;
    std::vector<long> to_remove;
    bool reset = false;
    for (size_t si = 0; si < states.size(); ++si) {
      long start = states[si].first;
      const int ptr = states[si].second;
      if (term(ptr)) {
        long end = 0;
        for (size_t li = 0; li < states.size(); ++li) {
          const long lookstart = states[li].first;
          int lptr = states[li].second;
          long lookahead_index;
          if (lookstart > start) break;
          if (lookstart < start) { lookahead_index = current + 1; end = current + 1; }
          else { lookahead_index = current; end = current; }
          bool have = lookahead_index < n;
          char32_t next = have ? text[static_cast<size_t>(lookahead_index)] : 0;
          if (term(lptr)) { start = lookstart; end = lookahead_index; skip = lookahead_index; }
          while (have) {
            const int c = child(lptr, next);
            if (c < 0) break;
            lptr = c;
            ++lookahead_index;
            if (term(lptr)) { start = lookstart; end = lookahead_index; skip = lookahead_index; }
            if (lookahead_index == n) break;
            next = text[static_cast<size_t>(lookahead_index)];
          }
        }
        offsets.push_back(start);
        offsets.push_back(end);
        reset = true;
        break;
      }
      const int c = child(ptr, ch);
      if (c >= 0) states[si].second = c;
      else to_remove.push_back(start);
    }
    if (reset) states.clear();
    else
      for (long s : to_remove)
        states.erase(std::remove_if(states.begin(), states.end(), [&](const std::pair<long, int>& st) { return st.first == s; }), states.end());
    if (current >= skip && child(0, ch) >= 0) states.emplace_back(current, child(0, ch));
  }
  for (const auto& [start, ptr] : states)
    if (term(ptr)) { offsets.push_back(start); offsets.push_back(n); break; }
  // cut_text
  offsets.push_back(n);
  std::vector<std::pair<size_t, size_t>> pieces;
  long start = 0;
  for (long end : offsets) {
    if (start > end) continue;
    if (start == end) continue;
    pieces.emplace_back(static_cast<size_t>(start), static_cast<size_t>(end));
    start = end;
  }
  return pieces;
}

std::vector<std::string> EsmTokenizer::tokenize(const std::string& text) const {
  const std::u32string u = decode_utf8(text);
  std::vector<std::string> out;
  for (const auto& [a, b] : trie_split(u)) {
    const std::string piece = to_utf8(u, a, b);
    if (piece == "<cls>" || piece == "<pad>" || piece == "<eos>" || piece == "<unk>" || piece == "<mask>") { out.push_back(piece); continue; }
    size_t i = a;  // str.split(): maximal runs of non-whitespace
    while (i < b) {
      while (i < b && py_space(u[i])) ++i;
      size_t j = i;
      while (j < b && !py_space(u[j])) ++j;
      if (j > i) out.push_back(to_utf8(u, i, j));
      i = j;
    }
  }
  return out;
}

std::vector<int> EsmTokenizer::encode(const std::string& text, int max_length, bool add_special_tokens) const {
  std::vector<int> ids;
  for (const std::string& t : tokenize(text)) ids.push_back(id_of(t));
  const size_t specials = add_special_tokens ? static_cast<size_t>(num_specials()) : 0;
  if (max_length > 0 && ids.size() + specials > static_cast<size_t>(max_length))
    ids.resize(static_cast<size_t>(max_length) > specials ? static_cast<size_t>(max_length) - specials : 0);
  if (!add_special_tokens) return ids;
  std::vector<int> row;
  row.reserve(ids.size() + 2);
  row.push_back(cls_);
  row.insert(row.end(), ids.begin(), ids.end());
  if (has_eos()) row.push_back(eos_);
  return row;
}

std::vector<char> EsmTokenizer::structural_ids() const {
  std::vector<char> m(tokens_.size(), 0);
  for (int id : {cls_, pad_, eos_, eos_literal_}) if (id >= 0) m[static_cast<size_t>(id)] = 1;
  return m;
}

}  // namespace aic::io
