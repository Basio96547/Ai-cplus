// aic:cpu-only
#include "engine/encoder_data.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace aic::engine {

namespace {
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }
std::string_view trim(std::string_view s) {
  while (!s.empty() && is_space(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_space(s.back())) s.remove_suffix(1);
  return s;
}

// Lines of `data` without the LF / CRLF; the first line loses a UTF-8 BOM. `fn(line, number)` runs once per line (1-based).
template <class F> void for_each_line(std::string_view data, F&& fn) {
  size_t pos = 0, number = 0;
  while (pos <= data.size()) {
    size_t end = data.find('\n', pos);
    if (end == std::string_view::npos) end = data.size();
    std::string_view line = data.substr(pos, end - pos);
    ++number;
    if (number == 1 && line.substr(0, 3) == "\xEF\xBB\xBF") line.remove_prefix(3);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.size() > kMaxLineBytes) throw std::runtime_error("line " + std::to_string(number) + " is longer than " + std::to_string(kMaxLineBytes) + " bytes: not a text data file");
    if (!(end == data.size() && line.empty())) fn(line, number);  // no phantom empty line after the final newline
    if (end == data.size()) break;
    pos = end + 1;
  }
}
}  // namespace

std::string read_text_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff size = f.tellg();
  if (size < 0) throw std::runtime_error("cannot read " + path);
  if (static_cast<uint64_t>(size) > kMaxFileBytes) throw std::runtime_error(path + " is larger than " + std::to_string(kMaxFileBytes >> 20) + " MB");
  f.seekg(0);
  std::string out(static_cast<size_t>(size), '\0');
  f.read(out.data(), size);
  if (!f && size > 0) throw std::runtime_error("cannot read " + path);
  return out;
}

std::vector<ClsRow> parse_cls_tsv(std::string_view data, ParseStats* stats) {
  std::vector<ClsRow> rows;
  ParseStats st;
  for_each_line(data, [&](std::string_view line, size_t) {
    ++st.lines;
    const size_t tab = line.find('\t');
    const std::string_view label = tab == std::string_view::npos ? std::string_view() : trim(line.substr(0, tab));
    const std::string_view text = tab == std::string_view::npos ? std::string_view() : trim(line.substr(tab + 1));
    if (label.empty() || text.empty()) { ++st.skipped; return; }
    rows.push_back({std::string(label), std::string(text)});
  });
  if (stats) *stats = st;
  return rows;
}

std::vector<NerSentence> parse_ner_conll(std::string_view data, ParseStats* stats) {
  std::vector<NerSentence> out;
  NerSentence cur;
  ParseStats st;
  auto flush = [&] { if (!cur.words.empty()) out.push_back(std::move(cur)); cur = NerSentence(); };
  for_each_line(data, [&](std::string_view line, size_t number) {
    ++st.lines;
    const std::string_view t = trim(line);
    if (t.empty()) { flush(); return; }
    if (t.substr(0, 10) == "-DOCSTART-") { ++st.skipped; flush(); return; }
    // token = up to the first TAB (or first space when the line has no TAB), tag = after the last TAB / space
    const bool has_tab = line.find('\t') != std::string_view::npos;
    const auto sep = [&](char c) { return has_tab ? c == '\t' : (c == ' ' || c == '\t'); };
    size_t first = std::string_view::npos, last = std::string_view::npos;
    for (size_t i = 0; i < t.size(); ++i)
      if (sep(t[i])) { if (first == std::string_view::npos) first = i; last = i; }
    if (first == std::string_view::npos || first == 0) throw std::runtime_error("line " + std::to_string(number) + ": expected token<TAB>tag");
    const std::string_view word = trim(t.substr(0, first)), tag = trim(t.substr(last + 1));
    if (word.empty() || tag.empty()) throw std::runtime_error("line " + std::to_string(number) + ": expected token<TAB>tag");
    cur.words.emplace_back(word);
    cur.tags.emplace_back(tag);
  });
  flush();
  if (stats) *stats = st;
  return out;
}

std::vector<PairRow> parse_pair_tsv(std::string_view data, bool* has_negatives, ParseStats* stats) {
  std::vector<PairRow> rows;
  ParseStats st;
  size_t with_neg = 0;
  for_each_line(data, [&](std::string_view line, size_t) {
    ++st.lines;
    const size_t t1 = line.find('\t');
    if (t1 == std::string_view::npos) { ++st.skipped; return; }
    const size_t t2 = line.find('\t', t1 + 1);
    const std::string_view a = trim(line.substr(0, t1)), p = trim(line.substr(t1 + 1, t2 == std::string_view::npos ? std::string_view::npos : t2 - t1 - 1));
    std::string_view n;
    if (t2 != std::string_view::npos) {
      const size_t t3 = line.find('\t', t2 + 1);  // a fourth column and beyond is ignored
      n = trim(line.substr(t2 + 1, t3 == std::string_view::npos ? std::string_view::npos : t3 - t2 - 1));
    }
    if (a.empty() || p.empty()) { ++st.skipped; return; }
    with_neg += !n.empty();
    rows.push_back({std::string(a), std::string(p), std::string(n)});
  });
  if (with_neg != 0 && with_neg != rows.size())
    throw std::runtime_error("the hard negative column is present on " + std::to_string(with_neg) + " of " + std::to_string(rows.size()) + " rows: it must be on all of them or none");
  if (has_negatives) *has_negatives = with_neg != 0;
  if (stats) *stats = st;
  return rows;
}

// ---- tokenizer ---------------------------------------------------------------------------------------------------------------------
TextTokenizer::TextTokenizer(std::variant<io::UnigramTokenizer, io::WordPieceTokenizer> t) : t_(std::move(t)) {
  std::visit([&](const auto& tk) { cls_ = tk.cls_id(); sep_ = tk.sep_id(); }, t_);
  if (cls_ < 0 || sep_ < 0) throw std::runtime_error("the tokenizer has no start / end special tokens ([CLS] [SEP] or <s> </s>)");
}
TextTokenizer TextTokenizer::from_dir(const std::string& dir) {
  if (io::is_unigram_dir(dir)) return TextTokenizer(io::UnigramTokenizer::from_dir(dir));
  if (io::is_wordpiece_dir(dir)) return TextTokenizer(io::WordPieceTokenizer::from_dir(dir));
  throw std::runtime_error(dir + ": no supported tokenizer (a Unigram tokenizer.json, or a WordPiece tokenizer.json / vocab.txt)");
}
std::vector<int> TextTokenizer::encode(const std::string& text) const {
  return std::visit([&](const auto& tk) { return tk.encode(text); }, t_);
}
std::vector<int> TextTokenizer::encode_for_model(const std::string& text, int max_len) const {
  return std::visit([&](const auto& tk) { return tk.encode_for_model(text, max_len); }, t_);
}
int TextTokenizer::vocab_size() const {
  return std::visit([](const auto& tk) { return tk.vocab_size(); }, t_);
}

std::vector<std::string> split_words(std::string_view text) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < text.size()) {
    while (i < text.size() && is_space(text[i])) ++i;
    const size_t b = i;
    while (i < text.size() && !is_space(text[i])) ++i;
    if (i > b) out.emplace_back(text.substr(b, i - b));
  }
  return out;
}

EncodedNer encode_ner(const TextTokenizer& tok, const std::vector<std::string>& words, const std::vector<int>* tag_ids, int seq) {
  if (seq < 3) throw std::invalid_argument("encode_ner: seq must be >= 3");
  if (tag_ids && tag_ids->size() != words.size()) throw std::invalid_argument("encode_ner: one tag id per word is required");
  EncodedNer e;
  e.ids.push_back(tok.cls_id());
  e.labels.push_back(-1);
  e.first_tok.assign(words.size(), -1);
  const size_t budget = static_cast<size_t>(seq) - 1;  // room before the closing [SEP]
  bool full = false;
  for (size_t w = 0; w < words.size() && !full; ++w) {
    const std::vector<int> pieces = tok.encode(words[w]);
    if (pieces.empty()) continue;  // the normaliser removed the whole word: no token, no label
    const size_t room = budget - e.ids.size();
    const size_t take = std::min(pieces.size(), room);
    if (take == 0) { full = true; break; }
    e.first_tok[w] = static_cast<int>(e.ids.size());
    for (size_t k = 0; k < take; ++k) {
      e.ids.push_back(pieces[k]);
      e.labels.push_back(k == 0 && tag_ids ? (*tag_ids)[w] : -1);
    }
    if (take < pieces.size()) full = true;
  }
  e.ids.push_back(tok.sep_id());
  e.labels.push_back(-1);
  return e;
}

// ---- metrics -----------------------------------------------------------------------------------------------------------------------
namespace {
using Span = std::tuple<size_t, size_t, std::string>;  // start, end (inclusive), type
std::set<Span> spans_of(const std::vector<std::string>& tags) {
  std::set<Span> out;
  bool open = false;
  size_t start = 0;
  std::string type;
  auto close = [&](size_t end) { if (open) out.emplace(start, end, type); open = false; };
  for (size_t i = 0; i < tags.size(); ++i) {
    const std::string& t = tags[i];
    if (t.empty() || t == "O") { if (i) close(i - 1); continue; }
    const bool prefixed = t.size() > 2 && t[1] == '-' && std::string("BIESLU").find(t[0]) != std::string::npos;
    const char pre = prefixed ? t[0] : 'I';
    const std::string ty = prefixed ? t.substr(2) : t;
    const bool begins = pre == 'B' || pre == 'S' || pre == 'U';
    if (open && (begins || ty != type)) close(i - 1);
    if (!open) { open = true; start = i; type = ty; }
    if (pre == 'E' || pre == 'S' || pre == 'U' || pre == 'L') close(i);
  }
  if (!tags.empty()) close(tags.size() - 1);
  return out;
}
}  // namespace

SpanScore span_f1(const std::vector<std::vector<std::string>>& gold, const std::vector<std::vector<std::string>>& pred) {
  if (gold.size() != pred.size()) throw std::invalid_argument("span_f1: gold and predicted sentence counts differ");
  SpanScore s;
  for (size_t i = 0; i < gold.size(); ++i) {
    if (gold[i].size() != pred[i].size()) throw std::invalid_argument("span_f1: gold and predicted tag counts differ");
    const std::set<Span> g = spans_of(gold[i]), p = spans_of(pred[i]);
    s.gold += g.size();
    s.predicted += p.size();
    for (const Span& x : p) s.correct += g.count(x);
  }
  s.precision = s.predicted ? static_cast<double>(s.correct) / static_cast<double>(s.predicted) : 0.0;
  s.recall = s.gold ? static_cast<double>(s.correct) / static_cast<double>(s.gold) : 0.0;
  s.f1 = s.precision + s.recall > 0 ? 2 * s.precision * s.recall / (s.precision + s.recall) : 0.0;
  return s;
}

std::vector<double> softmax_row(const float* logits, size_t n) {
  std::vector<double> p(n);
  double mx = -1e300;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(logits[i]));
  double z = 0;
  for (size_t i = 0; i < n; ++i) { p[i] = std::exp(static_cast<double>(logits[i]) - mx); z += p[i]; }
  for (double& v : p) v /= z;
  return p;
}

namespace {
std::vector<double> unit(const std::vector<float>& v) {
  double ss = 0;
  for (float x : v) ss += static_cast<double>(x) * x;
  const double inv = ss > 0 ? 1.0 / std::sqrt(ss) : 0.0;
  std::vector<double> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = v[i] * inv;
  return o;
}
double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
// mean over rows of -log softmax(row)[label]
double ce_rows(const std::vector<std::vector<double>>& logits, const std::vector<size_t>& labels) {
  double loss = 0;
  for (size_t i = 0; i < logits.size(); ++i) {
    double mx = -1e300;
    for (double v : logits[i]) mx = std::max(mx, v);
    double z = 0;
    for (double v : logits[i]) z += std::exp(v - mx);
    loss += std::log(z) + mx - logits[i][labels[i]];
  }
  return logits.empty() ? 0.0 : loss / static_cast<double>(logits.size());
}
}  // namespace

double info_nce_host(const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& p, const std::vector<std::vector<float>>& neg, double temperature, bool symmetric) {
  if (a.size() != p.size() || a.empty()) throw std::invalid_argument("info_nce_host: anchors and positives must have the same, non-zero count");
  const size_t n = a.size();
  std::vector<std::vector<double>> ua, up, un;
  for (const auto& v : a) ua.push_back(unit(v));
  for (const auto& v : p) up.push_back(unit(v));
  for (const auto& v : neg) un.push_back(unit(v));
  std::vector<size_t> labels(n);
  std::vector<std::vector<double>> rows(n);
  for (size_t i = 0; i < n; ++i) {
    labels[i] = i;
    for (size_t j = 0; j < n; ++j) rows[i].push_back(dot(ua[i], up[j]) / temperature);
    for (size_t k = 0; k < un.size(); ++k) rows[i].push_back(dot(ua[i], un[k]) / temperature);
  }
  const double fwd = ce_rows(rows, labels);
  if (!neg.empty() || !symmetric) return fwd;
  std::vector<std::vector<double>> cols(n);
  for (size_t j = 0; j < n; ++j) for (size_t i = 0; i < n; ++i) cols[j].push_back(rows[i][j]);
  return 0.5 * (fwd + ce_rows(cols, labels));
}

double current_peak_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

uint64_t Rng::next() {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

}  // namespace aic::engine
