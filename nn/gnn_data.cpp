#include "nn/gnn_data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "core/index_ops.h"
#include "nn/line_source.h"

namespace aic::nn::gnn {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }
[[noreturn]] void fail_line(size_t line, const std::string& m) { throw std::runtime_error("graphset line " + std::to_string(line) + ": " + m); }
void need(bool ok, const std::string& m) { if (!ok) fail(m); }

constexpr int64_t kMaxNodes = int64_t{1} << 24, kMaxFeatures = int64_t{1} << 16, kMaxClasses = int64_t{1} << 20, kMaxGraphs = int64_t{1} << 22;

// Splits `line` at blanks into `t` (cleared first; the caller reuses one vector for every line of a file).
void tokens(std::string_view line, std::vector<std::string_view>& t) {
  t.clear();
  size_t i = 0;
  auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
  while (i < line.size()) {
    while (i < line.size() && space(line[i])) ++i;
    const size_t b = i;
    while (i < line.size() && !space(line[i])) ++i;
    if (i > b) t.push_back(line.substr(b, i - b));
  }
}

// A token quoted in an error message is cut to 40 bytes: a hostile file must not make the message as large as the file.
std::string clip(std::string_view s) { return s.size() <= 40 ? std::string(s) : std::string(s.substr(0, 40)) + "..."; }

int64_t to_int(std::string_view s, size_t line, const char* what) {
  if (s.empty() || s.size() > 18) fail_line(line, std::string(what) + " '" + clip(s) + "' is not a valid integer");
  int64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') fail_line(line, std::string(what) + " '" + clip(s) + "' is not a valid non-negative integer");
    v = v * 10 + (c - '0');
  }
  return v;
}

float to_float(std::string_view s, size_t line) {
  const std::string tmp(s);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) fail_line(line, "feature value '" + clip(tmp) + "' is not a finite number");
  if (std::fabs(v) > 3.0e38) fail_line(line, "feature value '" + clip(tmp) + "' does not fit a float");
  return static_cast<float>(v);
}

const char* split_name(Split s) { return s == Split::Train ? "train" : s == Split::Val ? "val" : s == Split::Test ? "test" : "none"; }

}  // namespace

// ---- graph set --------------------------------------------------------------------------------------------------------
int64_t GraphSet::total_nodes() const { int64_t t = 0; for (const auto& g : graphs) t += g.n; return t; }
int64_t GraphSet::total_edges() const { int64_t t = 0; for (const auto& g : graphs) t += static_cast<int64_t>(g.src.size()); return t; }

uint64_t heap_block_bytes(uint64_t payload) {
  if (payload == 0) return 0;  // an empty vector owns no block
#if defined(__GLIBC__)
  constexpr uint64_t kChunkHeader = 8;
#else
  constexpr uint64_t kChunkHeader = 16;
#endif
  return std::max<uint64_t>(32, (payload + kChunkHeader + 15) / 16 * 16);
}

uint64_t graph_host_bytes(const SmallGraph& g) {
  return heap_block_bytes(static_cast<uint64_t>(g.x.capacity()) * sizeof(float)) + heap_block_bytes(static_cast<uint64_t>(g.src.capacity()) * sizeof(int32_t)) +
         heap_block_bytes(static_cast<uint64_t>(g.dst.capacity()) * sizeof(int32_t));
}

uint64_t GraphSet::host_bytes() const {
  uint64_t t = heap_block_bytes(static_cast<uint64_t>(graphs.capacity()) * sizeof(SmallGraph));
  for (const SmallGraph& g : graphs) t += graph_host_bytes(g);
  return t;
}

void GraphSet::validate() const {
  need(features >= 1 && features <= kMaxFeatures, "graphset: feature count " + std::to_string(features) + " is outside [1, 2^16]");
  need(classes >= 1 && classes <= kMaxClasses, "graphset: class count " + std::to_string(classes) + " is outside [1, 2^20]");
  need(static_cast<int64_t>(graphs.size()) <= kMaxGraphs, "graphset: more than 2^22 graphs");
  int64_t nodes = 0, edges = 0;
  for (size_t i = 0; i < graphs.size(); ++i) {
    const SmallGraph& g = graphs[i];
    // the messages are built only when a check fails: this loop runs over millions of small graphs
    auto who = [&] { return "graphset: graph " + std::to_string(i); };
    if (g.n < 1) fail(who() + " has no nodes");
    if (g.x.size() != static_cast<size_t>(g.n) * static_cast<size_t>(features)) fail(who() + " has " + std::to_string(g.x.size()) + " feature values, expected n*F");
    if (g.label < -1 || g.label >= classes) fail(who() + ": label " + std::to_string(g.label) + " is outside [0, " + std::to_string(classes) + ") and not -1");
    for (float v : g.x) if (!std::isfinite(v)) fail(who() + ": non-finite feature value");
    check_edges(g.n, g.src, g.dst);
    nodes += g.n; edges += static_cast<int64_t>(g.src.size());
    if (nodes > kMaxNodes || edges > kMaxNodes) fail("graphset: more than 2^24 nodes or edges in total");
  }
}

namespace {

// How many lines of a text start with the record letter 'g' and a blank: the number of graphs the file declares (the first token of
// every other line is "aic-graphset", "features", "x", "e" or a comment). A hint for sizing the record array exactly, so that
// the array is allocated once (a vector that grows by doubling would hold, for a moment, two arrays of up to twice the final
// size). Wrong only for a file that the parser rejects anyway.
class GraphCounter {
 public:
  void feed(const char* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
      const char c = p[i];
      if (c == '\n') { state_ = 0; continue; }
      if (state_ == 0) {
        if (c == ' ' || c == '\t' || c == '\r') continue;
        state_ = c == 'g' ? 1 : 2;
      } else if (state_ == 1) {
        if (c == ' ' || c == '\t') ++count;
        state_ = 2;
      }
    }
  }
  uint64_t count = 0;

 private:
  int state_ = 0;  // 0: before the first non-blank of a line, 1: after a 'g' at the line start, 2: the rest of the line
};

uint64_t count_graphs(const std::string& text) {
  GraphCounter c;
  c.feed(text.data(), text.size());
  return c.count;
}

uint64_t count_graphs_in_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return 0;  // the real open reports the error
  std::vector<char> buf(size_t{1} << 20);
  GraphCounter c;
  while (f) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    c.feed(buf.data(), static_cast<size_t>(f.gcount()));
  }
  return c.count;
}

[[noreturn]] void too_large(uint64_t bytes, uint64_t limit, int64_t graphs, int64_t nodes, int64_t edges) {
  char b[256];
  std::snprintf(b, sizeof b, "graphset: the graphs read so far (%lld graphs, %lld nodes, %lld edges) already need %.1f MB of host memory, more than the limit of %.1f MB",
                static_cast<long long>(graphs), static_cast<long long>(nodes), static_cast<long long>(edges), static_cast<double>(bytes) / 1048576.0, static_cast<double>(limit) / 1048576.0);
  throw DataTooLarge(b, bytes, graphs, nodes, edges);
}

GraphSet parse_lines(LineSource& src, uint64_t graph_hint, uint64_t max_host_bytes) {
  GraphSet s;
  bool have_magic = false, have_header = false;
  int64_t want_x = 0, want_e = 0, total_nodes = 0, total_edges = 0;
  size_t line_no = 0;
  uint64_t records_bytes = 0, blocks_done = 0;  // host bytes: the record array, and the buffers of the finished graphs
  std::vector<std::string_view> tk;
  std::string_view line;
  auto check_limit = [&](uint64_t current_blocks) {
    if (max_host_bytes == 0) return;
    const uint64_t now = records_bytes + blocks_done + current_blocks;
    if (now > max_host_bytes) too_large(now, max_host_bytes, static_cast<int64_t>(s.graphs.size()), total_nodes, total_edges);
  };
  for (;;) {
    const int got = src.next(line, kMaxLineBytes);
    if (got == 0) break;
    ++line_no;
    if (got < 0) fail_line(line_no, "the line is longer than " + std::to_string(kMaxLineBytes >> 20) + " MiB");
    if (const size_t h = line.find('#'); h != std::string_view::npos) line = line.substr(0, h);
    tokens(line, tk);
    if (tk.empty()) continue;
    if (!have_magic) {
      if (tk.size() != 2 || tk[0] != "aic-graphset" || tk[1] != "1") fail_line(line_no, "expected the header 'aic-graphset 1'");
      have_magic = true;
    } else if (!have_header) {
      if (tk.size() != 4 || tk[0] != "features" || tk[2] != "classes") fail_line(line_no, "expected 'features <F> classes <C>'");
      s.features = to_int(tk[1], line_no, "feature count");
      s.classes = to_int(tk[3], line_no, "class count");
      if (s.features < 1 || s.features > kMaxFeatures || s.classes < 1 || s.classes > kMaxClasses) fail_line(line_no, "F or C is outside [1, 2^16] / [1, 2^20]");
      have_header = true;
      // the record array, sized once from the number of graph lines the file really has
      const uint64_t graphs = std::min<uint64_t>(graph_hint, static_cast<uint64_t>(kMaxGraphs));
      records_bytes = heap_block_bytes(graphs * sizeof(SmallGraph));
      check_limit(0);
      s.graphs.reserve(static_cast<size_t>(graphs));
    } else if (tk[0] == "g") {
      if (want_x || want_e) fail_line(line_no, "a new graph starts before the previous one is complete");
      if (tk.size() != 5) fail_line(line_no, "a graph line is 'g <label> <split> <n> <m>'");
      if (static_cast<int64_t>(s.graphs.size()) >= kMaxGraphs) fail_line(line_no, "more than 2^22 graphs");
      SmallGraph g;
      if (tk[1] != "-") {
        const int64_t label = to_int(tk[1], line_no, "label");
        if (label >= s.classes) fail_line(line_no, "label " + std::to_string(label) + " is outside [0, " + std::to_string(s.classes) + ")");
        g.label = static_cast<int32_t>(label);
      }
      if (tk[2] == "train") g.split = Split::Train;
      else if (tk[2] == "val") g.split = Split::Val;
      else if (tk[2] == "test") g.split = Split::Test;
      else if (tk[2] != "none") fail_line(line_no, "split must be train, val, test or none, not '" + clip(tk[2]) + "'");
      g.n = to_int(tk[3], line_no, "node count");
      want_e = to_int(tk[4], line_no, "edge count");
      if (g.n < 1) fail_line(line_no, "a graph needs at least one node");
      if (g.n > kMaxNodes || want_e > kMaxNodes || total_nodes + g.n > kMaxNodes || total_edges + want_e > kMaxNodes) fail_line(line_no, "node or edge totals exceed 2^24");
      total_nodes += g.n; total_edges += want_e;
      want_x = g.n;
      // Exact buffers (no regrowth, no slack) as far as the rest of the file can fill them: a value needs 2 bytes of text ("0 "),
      // an edge line 6 ("e 0 1\n"). The numbers in the g line alone never size anything.
      const uint64_t total = src.total_bytes(), used = src.consumed_bytes();
      const uint64_t left = total > used ? total - used : 0;
      g.x.reserve(static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(g.n) * static_cast<uint64_t>(s.features), left / 2)));
      g.src.reserve(static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(want_e), left / 6)));
      g.dst.reserve(static_cast<size_t>(std::min<uint64_t>(static_cast<uint64_t>(want_e), left / 6)));
      s.graphs.push_back(std::move(g));
      check_limit(graph_host_bytes(s.graphs.back()));
    } else if (tk[0] == "x") {
      if (s.graphs.empty() || want_x == 0) fail_line(line_no, "unexpected node feature line (expected 'g ...' first, or the edge lines)");
      if (tk.size() != 1 + static_cast<size_t>(s.features)) fail_line(line_no, "a node line needs exactly F = " + std::to_string(s.features) + " feature values");
      SmallGraph& g = s.graphs.back();
      for (size_t f = 1; f < tk.size(); ++f) g.x.push_back(to_float(tk[f], line_no));
      --want_x;
      if (want_x == 0 && want_e == 0) blocks_done += graph_host_bytes(g);
      else check_limit(graph_host_bytes(g));
    } else if (tk[0] == "e") {
      if (s.graphs.empty() || want_x != 0 || want_e == 0) fail_line(line_no, "unexpected edge line (expected after all node lines of a graph, and not more than announced)");
      if (tk.size() != 3) fail_line(line_no, "an edge line is 'e <src> <dst>'");
      SmallGraph& g = s.graphs.back();
      const int64_t a = to_int(tk[1], line_no, "edge source"), b = to_int(tk[2], line_no, "edge target");
      if (a >= g.n || b >= g.n) fail_line(line_no, "edge " + std::to_string(a) + " -> " + std::to_string(b) + " has a node id outside [0, " + std::to_string(g.n) + ")");
      g.src.push_back(static_cast<int32_t>(a));
      g.dst.push_back(static_cast<int32_t>(b));
      --want_e;
      if (want_e == 0) blocks_done += graph_host_bytes(g);
      else check_limit(graph_host_bytes(g));
    } else {
      fail_line(line_no, "unknown record '" + clip(tk[0]) + "' (expected g, x or e)");
    }
  }
  if (!have_magic) fail("graphset: empty file");
  if (!have_header) fail("graphset: the 'features <F> classes <C>' line is missing");
  if (want_x || want_e) fail("graphset: the file ends inside the last graph (" + std::to_string(want_x) + " node lines and " + std::to_string(want_e) + " edge lines missing)");
  check_limit(0);
  s.validate();
  return s;
}

}  // namespace

GraphSet parse_graphset(const std::string& text, uint64_t max_host_bytes) {
  StringLines src(text);
  return parse_lines(src, count_graphs(text), max_host_bytes);
}

GraphSet load_graphset(const std::string& path, uint64_t max_host_bytes) {
  FileLines src(path, "graphset");
  return parse_lines(src, count_graphs_in_file(path), max_host_bytes);
}

std::string to_text(const GraphSet& s) {
  std::string out = "aic-graphset 1\nfeatures " + std::to_string(s.features) + " classes " + std::to_string(s.classes) + "\n";
  char buf[64];
  for (const SmallGraph& g : s.graphs) {
    out += "g " + (g.label < 0 ? std::string("-") : std::to_string(g.label)) + " " + split_name(g.split) + " " + std::to_string(g.n) + " " + std::to_string(g.src.size()) + "\n";
    for (int64_t i = 0; i < g.n; ++i) {
      out += "x";
      for (int64_t f = 0; f < s.features; ++f) {
        std::snprintf(buf, sizeof buf, " %.9g", static_cast<double>(g.x[static_cast<size_t>(i * s.features + f)]));
        out += buf;
      }
      out += "\n";
    }
    for (size_t e = 0; e < g.src.size(); ++e) out += "e " + std::to_string(g.src[e]) + " " + std::to_string(g.dst[e]) + "\n";
  }
  return out;
}

// ---- generators -------------------------------------------------------------------------------------------------------
GraphSet make_cycles_vs_trees(const CyclesTrees& o) {
  need(o.graphs >= 1 && o.graphs <= 1000000, "make_cycles_vs_trees: graphs must be in [1, 1e6]");
  need(o.min_nodes >= 3 && o.max_nodes >= o.min_nodes && o.max_nodes <= 4096, "make_cycles_vs_trees: node counts must satisfy 3 <= min <= max <= 4096");
  need(o.train_frac >= 0 && o.val_frac >= 0 && o.train_frac + o.val_frac <= 1.0, "make_cycles_vs_trees: split fractions must be >= 0 and sum to at most 1");
  Rng rng(o.seed * 0x9E3779B97F4A7C15ull + 0xC0FFEEull);
  GraphSet s;
  s.features = 2;
  s.classes = 2;
  s.graphs.reserve(static_cast<size_t>(o.graphs));
  for (int64_t k = 0; k < o.graphs; ++k) {
    SmallGraph g;
    g.n = o.min_nodes + static_cast<int64_t>(rng.below(static_cast<uint64_t>(o.max_nodes - o.min_nodes + 1)));
    g.label = (k % 2 == 0) ? 1 : 0;  // balanced, order shuffled below
    std::vector<int32_t> perm(static_cast<size_t>(g.n));
    for (int64_t i = 0; i < g.n; ++i) perm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    for (int64_t i = g.n - 1; i > 0; --i) std::swap(perm[static_cast<size_t>(i)], perm[rng.below(static_cast<uint64_t>(i) + 1)]);
    std::vector<int> deg(static_cast<size_t>(g.n), 0);
    auto link = [&](int64_t a, int64_t b) {
      const int32_t u = perm[static_cast<size_t>(a)], v = perm[static_cast<size_t>(b)];
      g.src.push_back(u); g.dst.push_back(v);
      g.src.push_back(v); g.dst.push_back(u);
      ++deg[static_cast<size_t>(u)]; ++deg[static_cast<size_t>(v)];
    };
    if (g.label == 1) for (int64_t i = 0; i < g.n; ++i) link(i, (i + 1) % g.n);
    else for (int64_t i = 1; i < g.n; ++i) link(i, static_cast<int64_t>(rng.below(static_cast<uint64_t>(i))));
    g.x.resize(static_cast<size_t>(g.n) * 2);
    for (int64_t i = 0; i < g.n; ++i) { g.x[static_cast<size_t>(2 * i)] = 1.0f; g.x[static_cast<size_t>(2 * i + 1)] = static_cast<float>(deg[static_cast<size_t>(i)]) / 4.0f; }
    const double u = rng.uniform();
    g.split = u < o.train_frac ? Split::Train : u < o.train_frac + o.val_frac ? Split::Val : Split::Test;
    s.graphs.push_back(std::move(g));
  }
  for (size_t i = s.graphs.size(); i > 1; --i) std::swap(s.graphs[i - 1], s.graphs[rng.below(i)]);
  s.validate();
  return s;
}

GraphSet make_agreement_graphs(const AgreementGraphs& o) {
  need(o.graphs >= 1 && o.graphs <= 1000000, "make_agreement_graphs: graphs must be in [1, 1e6]");
  need(o.min_nodes >= 4 && o.max_nodes >= o.min_nodes && o.max_nodes <= 4096, "make_agreement_graphs: node counts must satisfy 4 <= min <= max <= 4096");
  need(o.avg_degree >= 0.5 && o.avg_degree <= 64, "make_agreement_graphs: avg_degree must be in [0.5, 64]");
  need(o.train_frac >= 0 && o.val_frac >= 0 && o.train_frac + o.val_frac <= 1.0, "make_agreement_graphs: split fractions must be >= 0 and sum to at most 1");
  Rng rng(o.seed * 0x9E3779B97F4A7C15ull + 0xA6EE3E47ull);
  GraphSet s;
  s.features = 2;
  s.classes = 2;
  s.graphs.reserve(static_cast<size_t>(o.graphs));
  for (int64_t k = 0; k < o.graphs; ++k) {
    SmallGraph g;
    g.n = o.min_nodes + static_cast<int64_t>(rng.below(static_cast<uint64_t>(o.max_nodes - o.min_nodes + 1)));
    g.label = (k % 2 == 0) ? 1 : 0;  // balanced, order shuffled below
    const size_t n = static_cast<size_t>(g.n);
    std::vector<uint8_t> colour(n);
    std::vector<int32_t> members[2];
    for (size_t i = 0; i < n; ++i) colour[i] = static_cast<uint8_t>(rng.below(2));
    for (int c = 0; c < 2; ++c) {  // both colours at least twice, so that every node has a partner of either kind
      for (;;) {
        size_t have = 0;
        for (size_t i = 0; i < n; ++i) have += colour[i] == c;
        if (have >= 2) break;
        colour[rng.below(n)] = static_cast<uint8_t>(c);
      }
    }
    for (size_t i = 0; i < n; ++i) members[colour[i]].push_back(static_cast<int32_t>(i));
    const size_t want = std::max<size_t>(1, static_cast<size_t>(std::llround(static_cast<double>(n) * o.avg_degree / 2.0)));
    std::unordered_set<uint64_t> seen;
    seen.reserve(want * 2);
    for (size_t attempts = 0, made = 0; made < want && attempts < 40 * want; ++attempts) {
      const int32_t u = static_cast<int32_t>(rng.below(n));
      const std::vector<int32_t>& pool = members[g.label == 1 ? colour[static_cast<size_t>(u)] : 1 - colour[static_cast<size_t>(u)]];
      const int32_t v = pool[rng.below(pool.size())];
      if (v == u) continue;
      const uint64_t key = static_cast<uint64_t>(std::min(u, v)) * n + static_cast<uint64_t>(std::max(u, v));
      if (!seen.insert(key).second) continue;
      g.src.push_back(u); g.dst.push_back(v);
      g.src.push_back(v); g.dst.push_back(u);
      ++made;
    }
    g.x.assign(n * 2, 0.0f);
    for (size_t i = 0; i < n; ++i) g.x[2 * i + colour[i]] = 1.0f;
    const double u = rng.uniform();
    g.split = u < o.train_frac ? Split::Train : u < o.train_frac + o.val_frac ? Split::Val : Split::Test;
    s.graphs.push_back(std::move(g));
  }
  for (size_t i = s.graphs.size(); i > 1; --i) std::swap(s.graphs[i - 1], s.graphs[rng.below(i)]);
  s.validate();
  return s;
}

GraphData make_citation_like(const CitationLike& o) {
  need(o.nodes >= 2 && o.nodes <= 4000000, "make_citation_like: nodes must be in [2, 4e6]");
  need(o.classes >= 2 && o.classes <= o.nodes, "make_citation_like: classes must be in [2, nodes]");
  need(o.features >= o.classes && o.features <= 65536, "make_citation_like: features must be in [classes, 65536]");
  need(o.words_per_node >= 1 && o.words_per_node <= 65536, "make_citation_like: words_per_node must be >= 1");
  need(o.avg_degree >= 0 && o.avg_degree <= 1000, "make_citation_like: avg_degree must be in [0, 1000]");
  need(o.homophily >= 0 && o.homophily <= 1 && o.topic_purity >= 0 && o.topic_purity <= 1, "make_citation_like: homophily and topic_purity must be in [0, 1]");
  need(static_cast<double>(o.nodes) * static_cast<double>(o.features) <= 4e9, "make_citation_like: nodes * features is too large for a dense feature matrix");
  Rng rng(o.seed * 0x9E3779B97F4A7C15ull + 0xC17A7104ull);
  const size_t N = static_cast<size_t>(o.nodes), F = static_cast<size_t>(o.features);
  GraphData g;
  g.num_nodes = o.nodes; g.num_features = o.features; g.num_classes = o.classes;
  g.x.assign(N * F, 0.0f);
  g.y.assign(N, 0);
  g.train.assign(N, 0); g.val.assign(N, 0); g.test.assign(N, 0);
  // balanced labels in random order
  std::vector<int32_t> order(N);
  for (size_t i = 0; i < N; ++i) order[i] = static_cast<int32_t>(i);
  for (size_t i = N; i > 1; --i) std::swap(order[i - 1], order[rng.below(i)]);
  std::vector<std::vector<int32_t>> members(static_cast<size_t>(o.classes));
  for (size_t k = 0; k < N; ++k) {
    const int32_t node = order[k], c = static_cast<int32_t>(k % static_cast<size_t>(o.classes));
    g.y[static_cast<size_t>(node)] = c;
    members[static_cast<size_t>(c)].push_back(node);
  }
  // features: class slice of the vocabulary with probability topic_purity, else any word
  const size_t slice = F / static_cast<size_t>(o.classes);
  for (size_t i = 0; i < N; ++i) {
    const size_t c = static_cast<size_t>(g.y[i]);
    for (int w = 0; w < o.words_per_node; ++w) {
      const size_t word = rng.uniform() < o.topic_purity ? c * slice + rng.below(slice) : rng.below(F);
      g.x[i * F + word] = 1.0f;
    }
  }
  // edges
  const uint64_t pairs_wanted = static_cast<uint64_t>(std::llround(static_cast<double>(o.nodes) * o.avg_degree / 2.0));
  std::unordered_set<uint64_t> seen;
  std::vector<uint64_t> keys;
  const uint64_t max_attempts = 50 * pairs_wanted + 1000;
  for (uint64_t attempt = 0; keys.size() < pairs_wanted && attempt < max_attempts; ++attempt) {
    const int32_t u = static_cast<int32_t>(rng.below(N));
    int32_t v;
    if (rng.uniform() < o.homophily) {
      const auto& m = members[static_cast<size_t>(g.y[static_cast<size_t>(u)])];
      v = m[rng.below(m.size())];
    } else {
      v = static_cast<int32_t>(rng.below(N));
      if (g.y[static_cast<size_t>(v)] == g.y[static_cast<size_t>(u)]) continue;
    }
    if (u == v) continue;
    const uint64_t key = pair_key(o.nodes, u, v);
    if (!seen.insert(key).second) continue;
    keys.push_back(key);
  }
  std::sort(keys.begin(), keys.end());
  for (uint64_t k : keys) {
    const int32_t a = static_cast<int32_t>(k / static_cast<uint64_t>(o.nodes)), b = static_cast<int32_t>(k % static_cast<uint64_t>(o.nodes));
    g.src.push_back(a); g.dst.push_back(b);
    g.src.push_back(b); g.dst.push_back(a);
  }
  // Planetoid-style split
  std::vector<int32_t> rest;
  std::vector<int64_t> taken(static_cast<size_t>(o.classes), 0);
  for (size_t k = 0; k < N; ++k) {
    const int32_t node = order[k];
    const size_t c = static_cast<size_t>(g.y[static_cast<size_t>(node)]);
    if (taken[c] < o.train_per_class) { ++taken[c]; g.train[static_cast<size_t>(node)] = 1; } else rest.push_back(node);
  }
  for (size_t i = rest.size(); i > 1; --i) std::swap(rest[i - 1], rest[rng.below(i)]);
  const size_t n_val = static_cast<size_t>(std::min<int64_t>(o.val, static_cast<int64_t>(rest.size())));
  const size_t n_test = static_cast<size_t>(std::min<int64_t>(o.test, static_cast<int64_t>(rest.size() - n_val)));
  for (size_t i = 0; i < n_val; ++i) g.val[static_cast<size_t>(rest[i])] = 1;
  for (size_t i = 0; i < n_test; ++i) g.test[static_cast<size_t>(rest[n_val + i])] = 1;
  if (o.row_normalize) row_normalize_features(g);
  g.validate();
  return g;
}

bool ensure_split(GraphData& g, double train_frac, double val_frac, uint64_t seed) {
  for (size_t i = 0; i < g.train.size(); ++i) if (g.train[i] || g.val[i] || g.test[i]) return false;
  need(train_frac > 0 && val_frac >= 0 && train_frac + val_frac < 1.0, "split fractions must satisfy train > 0, val >= 0, train + val < 1");
  std::vector<int32_t> lab;
  for (size_t i = 0; i < g.y.size(); ++i) if (g.y[i] >= 0) lab.push_back(static_cast<int32_t>(i));
  need(lab.size() >= 3, "the graph file has fewer than 3 labelled nodes: cannot make a train / val / test split");
  Rng rng(seed * 0x9E3779B97F4A7C15ull + 0x5117ull);
  for (size_t i = lab.size(); i > 1; --i) std::swap(lab[i - 1], lab[rng.below(i)]);
  const size_t n_train = std::max<size_t>(1, static_cast<size_t>(train_frac * static_cast<double>(lab.size())));
  const size_t n_val = val_frac > 0 ? std::max<size_t>(1, static_cast<size_t>(val_frac * static_cast<double>(lab.size()))) : 0;
  need(n_train + n_val < lab.size(), "the split leaves no test nodes");
  for (size_t i = 0; i < lab.size(); ++i) {
    const size_t node = static_cast<size_t>(lab[i]);
    if (i < n_train) g.train[node] = 1; else if (i < n_train + n_val) g.val[node] = 1; else g.test[node] = 1;
  }
  return true;
}

void row_normalize_features(GraphData& g) {
  const size_t F = static_cast<size_t>(g.num_features);
  for (size_t i = 0; i < static_cast<size_t>(g.num_nodes); ++i) {
    double s = 0;
    for (size_t f = 0; f < F; ++f) s += g.x[i * F + f];
    if (s == 0.0) continue;
    for (size_t f = 0; f < F; ++f) g.x[i * F + f] = static_cast<float>(g.x[i * F + f] / s);
  }
}

// ---- link prediction --------------------------------------------------------------------------------------------------
uint64_t pair_key(int64_t nodes, int32_t u, int32_t v) {
  const uint64_t a = static_cast<uint64_t>(std::min(u, v)), b = static_cast<uint64_t>(std::max(u, v));
  return a * static_cast<uint64_t>(nodes) + b;
}

std::vector<NodePair> sample_negatives(int64_t nodes, const std::vector<uint64_t>& known, const std::vector<uint64_t>& exclude, size_t count, Rng& rng) {
  need(nodes >= 2 && nodes <= kMaxNodes, "sample_negatives: needs 2 to 2^24 nodes");
  std::vector<NodePair> out;
  if (count == 0) return out;
  const uint64_t n = static_cast<uint64_t>(nodes), total = n * (n - 1) / 2;
  size_t common = 0;  // |known ∩ exclude| (both sorted)
  for (size_t i = 0, j = 0; i < known.size() && j < exclude.size();) {
    if (known[i] < exclude[j]) ++i; else if (known[i] > exclude[j]) ++j; else { ++common; ++i; ++j; }
  }
  const uint64_t taken = known.size() + exclude.size() - common;
  const uint64_t available = taken >= total ? 0 : total - taken;
  if (available < count) fail("the graph has only " + std::to_string(available) + " node pairs without an edge, but " + std::to_string(count) + " negative examples were requested (graph too dense)");
  auto blocked = [&](uint64_t key) { return std::binary_search(known.begin(), known.end(), key) || std::binary_search(exclude.begin(), exclude.end(), key); };
  if (available <= 4 * static_cast<uint64_t>(count) + 64) {  // dense: enumerate the non-edges (bounded by edges + 4 * count + 64) and pick without replacement
    std::vector<NodePair> all;
    for (int64_t u = 0; u < nodes; ++u)
      for (int64_t v = u + 1; v < nodes; ++v) if (!blocked(static_cast<uint64_t>(u) * n + static_cast<uint64_t>(v))) all.emplace_back(static_cast<int32_t>(u), static_cast<int32_t>(v));
    for (size_t i = 0; i < count; ++i) { std::swap(all[i], all[i + rng.below(all.size() - i)]); out.push_back(all[i]); }
    return out;
  }
  std::unordered_set<uint64_t> chosen;
  const uint64_t max_attempts = 100 * static_cast<uint64_t>(count) + 10000;
  for (uint64_t attempt = 0; out.size() < count; ++attempt) {
    if (attempt > max_attempts) fail("negative sampling gave up after " + std::to_string(max_attempts) + " draws (graph too dense)");
    const int32_t u = static_cast<int32_t>(rng.below(n)), v = static_cast<int32_t>(rng.below(n));
    if (u == v) continue;
    const uint64_t key = pair_key(nodes, u, v);
    if (blocked(key) || !chosen.insert(key).second) continue;
    out.emplace_back(std::min(u, v), std::max(u, v));
  }
  return out;
}

LinkSplit split_links(int64_t nodes, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, double val_frac, double test_frac, double disjoint_frac, uint64_t seed) {
  check_edges(nodes, src, dst);
  need(nodes >= 2, "link prediction needs at least 2 nodes");
  need(val_frac >= 0 && test_frac >= 0 && val_frac + test_frac < 1.0, "link split: val + test fractions must be in [0, 1)");
  need(disjoint_frac >= 0 && disjoint_frac < 1.0, "link split: disjoint fraction must be in [0, 1)");
  LinkSplit s;
  s.nodes = nodes;
  std::vector<uint64_t>& keys = s.known;
  for (size_t e = 0; e < src.size(); ++e) if (src[e] != dst[e]) keys.push_back(pair_key(nodes, src[e], dst[e]));
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  const size_t M = keys.size();
  std::vector<NodePair> pairs(M);
  for (size_t i = 0; i < M; ++i) pairs[i] = {static_cast<int32_t>(keys[i] / static_cast<uint64_t>(nodes)), static_cast<int32_t>(keys[i] % static_cast<uint64_t>(nodes))};
  Rng rng(seed * 0x9E3779B97F4A7C15ull + 0x11C7ull);
  for (size_t i = M; i > 1; --i) std::swap(pairs[i - 1], pairs[rng.below(i)]);
  const size_t n_val = val_frac > 0 ? std::max<size_t>(1, static_cast<size_t>(val_frac * static_cast<double>(M))) : 0;
  const size_t n_test = test_frac > 0 ? std::max<size_t>(1, static_cast<size_t>(test_frac * static_cast<double>(M))) : 0;
  need(M >= 4 && M > n_val + n_test + 1, "the graph has " + std::to_string(M) + " distinct undirected edges: too few for a train / val / test split of the edges");
  s.val_pos.assign(pairs.begin(), pairs.begin() + static_cast<long>(n_val));
  s.test_pos.assign(pairs.begin() + static_cast<long>(n_val), pairs.begin() + static_cast<long>(n_val + n_test));
  const std::vector<NodePair> train(pairs.begin() + static_cast<long>(n_val + n_test), pairs.end());
  const size_t n_sup = static_cast<size_t>(disjoint_frac * static_cast<double>(train.size()));
  need(train.size() > n_sup, "link split: no message-passing edge left");
  if (n_sup == 0) { s.msg_pos = train; s.train_pos = train; }
  else { s.train_pos.assign(train.begin(), train.begin() + static_cast<long>(n_sup)); s.msg_pos.assign(train.begin() + static_cast<long>(n_sup), train.end()); }
  Rng nrng(seed * 0x9E3779B97F4A7C15ull + 0x4E6ull);
  std::vector<uint64_t> none;
  s.val_neg = sample_negatives(nodes, keys, none, n_val, nrng);
  std::vector<uint64_t> vk;
  for (const NodePair& p : s.val_neg) vk.push_back(pair_key(nodes, p.first, p.second));
  std::sort(vk.begin(), vk.end());
  s.test_neg = sample_negatives(nodes, keys, vk, n_test, nrng);
  return s;
}

void pairs_to_edges(const std::vector<NodePair>& pairs, std::vector<int32_t>& src, std::vector<int32_t>& dst) {
  src.clear(); dst.clear();
  src.reserve(2 * pairs.size()); dst.reserve(2 * pairs.size());
  for (const NodePair& p : pairs) {
    src.push_back(p.first); dst.push_back(p.second);
    src.push_back(p.second); dst.push_back(p.first);
  }
}

// ---- batching ---------------------------------------------------------------------------------------------------------
BatchPlan plan_batches(const GraphSet& s, Kind kind, int64_t batch_graphs) {
  need(batch_graphs >= 1, "batch size must be >= 1");
  need(!s.graphs.empty(), "the graph set is empty");
  BatchPlan p;
  p.graphs = std::min<int64_t>(batch_graphs, static_cast<int64_t>(s.graphs.size()));
  // the sums of the `graphs` largest node counts and edge counts, kept in two small min-heaps (no per-graph copy of the sizes: the set
  // can hold millions of graphs)
  using MinHeap = std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>>;
  MinHeap nodes, edges;
  for (const SmallGraph& g : s.graphs) {
    nodes.push(g.n);
    if (static_cast<int64_t>(nodes.size()) > p.graphs) nodes.pop();
    edges.push(static_cast<int64_t>(g.src.size()));
    if (static_cast<int64_t>(edges.size()) > p.graphs) edges.pop();
  }
  for (; !nodes.empty(); nodes.pop()) p.node_cap += nodes.top();
  for (; !edges.empty(); edges.pop()) p.edge_cap += edges.top();
  // GCN / GAT add one self loop to EVERY row of the batch (padding rows included, see assemble_batch), so they need node_cap more
  // entries than the data edges. The node-largest and the edge-largest graphs of a set can differ (a big graph without edges next
  // to small dense ones), hence the two sums are taken separately.
  if (kind != Kind::Sage) p.edge_cap += p.node_cap;
  p.edge_cap = std::max<int64_t>(p.edge_cap, 1);
  need(p.node_cap <= kMaxNodes && p.edge_cap <= kMaxNodes, "a batch of " + std::to_string(p.graphs) + " graphs would exceed 2^24 nodes or edges: use a smaller batch");
  return p;
}

GraphBatch assemble_batch(const GraphSet& s, const std::vector<int32_t>& ids, const GnnConfig& cfg, const BatchPlan& plan) {
  need(static_cast<int64_t>(ids.size()) <= plan.graphs, "batch has " + std::to_string(ids.size()) + " graphs, capacity " + std::to_string(plan.graphs));
  GraphBatch b;
  b.ids = ids;
  b.x = Tensor({plan.node_cap, s.features}, 0.0f);
  b.labels = Tensor({plan.graphs}, -1.0f);
  std::vector<int32_t> src, dst;
  int64_t offset = 0;
  for (size_t k = 0; k < ids.size(); ++k) {
    need(ids[k] >= 0 && static_cast<size_t>(ids[k]) < s.graphs.size(), "batch graph id " + std::to_string(ids[k]) + " is outside the set");
    const SmallGraph& g = s.graphs[static_cast<size_t>(ids[k])];
    need(offset + g.n <= plan.node_cap, "batch exceeds its node capacity");
    std::copy(g.x.begin(), g.x.end(), b.x.data() + offset * s.features);
    for (size_t e = 0; e < g.src.size(); ++e) { src.push_back(static_cast<int32_t>(g.src[e] + offset)); dst.push_back(static_cast<int32_t>(g.dst[e] + offset)); }
    for (int64_t i = 0; i < g.n; ++i) b.graph_of_node.push_back(static_cast<int32_t>(k));
    b.labels[k] = static_cast<float>(g.label);
    offset += g.n;
  }
  b.edges = model_edges(cfg, plan.node_cap, src, dst);
  need(b.edges.size() <= plan.edge_cap, "batch edge list exceeds its capacity");
  return b;
}

// ---- metrics ----------------------------------------------------------------------------------------------------------
ClassMetrics classification_metrics(const float* logits, int64_t C, const int32_t* labels, const uint8_t* mask, int64_t rows) {
  ClassMetrics m;
  double loss = 0;
  int64_t hit = 0;
  for (int64_t r = 0; r < rows; ++r) {
    if (mask && !mask[r]) continue;
    const int32_t y = labels[r];
    if (y < 0 || y >= C) continue;
    const float* row = logits + r * C;
    double mx = row[0];
    int64_t best = 0;
    for (int64_t c = 1; c < C; ++c) if (row[c] > mx) { mx = row[c]; best = c; }
    double z = 0;
    for (int64_t c = 0; c < C; ++c) z += std::exp(static_cast<double>(row[c]) - mx);
    loss += std::log(z) + mx - row[y];
    hit += best == y;
    ++m.count;
  }
  m.loss = m.count ? loss / static_cast<double>(m.count) : std::numeric_limits<double>::quiet_NaN();
  m.acc = m.count ? static_cast<double>(hit) / static_cast<double>(m.count) : std::numeric_limits<double>::quiet_NaN();
  return m;
}

double roc_auc(const std::vector<float>& score, const std::vector<uint8_t>& positive) {
  need(score.size() == positive.size(), "roc_auc: score / label length mismatch");
  std::vector<size_t> idx(score.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return score[a] < score[b]; });
  double rank_sum = 0, n_pos = 0, n_neg = 0;
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j < idx.size() && score[idx[j]] == score[idx[i]]) ++j;
    const double avg_rank = 0.5 * (static_cast<double>(i) + static_cast<double>(j) + 1.0);  // ranks i+1 .. j
    for (size_t k = i; k < j; ++k) { if (positive[idx[k]]) { rank_sum += avg_rank; n_pos += 1; } else n_neg += 1; }
    i = j;
  }
  if (n_pos == 0 || n_neg == 0) return std::numeric_limits<double>::quiet_NaN();
  return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg);
}

double average_precision(const std::vector<float>& score, const std::vector<uint8_t>& positive) {
  need(score.size() == positive.size(), "average_precision: score / label length mismatch");
  std::vector<size_t> idx(score.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return score[a] > score[b]; });
  double total_pos = 0;
  for (uint8_t p : positive) total_pos += p ? 1 : 0;
  if (total_pos == 0) return std::numeric_limits<double>::quiet_NaN();
  double tp = 0, seen = 0, ap = 0, prev_recall = 0;
  for (size_t i = 0; i < idx.size();) {
    size_t j = i;
    while (j < idx.size() && score[idx[j]] == score[idx[i]]) { tp += positive[idx[j]] ? 1 : 0; seen += 1; ++j; }
    const double recall = tp / total_pos;
    ap += (recall - prev_recall) * (tp / seen);  // sklearn's definition: one step per distinct threshold
    prev_recall = recall;
    i = j;
  }
  return ap;
}

double bce_logits_mean(const std::vector<float>& logit, const std::vector<uint8_t>& positive) {
  need(logit.size() == positive.size() && !logit.empty(), "bce_logits_mean: needs one label per logit");
  double s = 0;
  for (size_t i = 0; i < logit.size(); ++i) {
    const double x = logit[i], t = positive[i] ? 1.0 : 0.0;
    s += std::max(x, 0.0) - x * t + std::log1p(std::exp(-std::fabs(x)));
  }
  return s / static_cast<double>(logit.size());
}

}  // namespace aic::nn::gnn
