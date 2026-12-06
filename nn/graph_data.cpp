#include "nn/graph_data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "nn/line_source.h"

namespace aic::nn {

namespace {
[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("graph: " + what); }
[[noreturn]] void fail_line(size_t line, const std::string& what) { throw std::runtime_error("graph line " + std::to_string(line) + ": " + what); }

constexpr int64_t kMaxNodes = int64_t{1} << 24, kMaxFeatures = int64_t{1} << 16, kMaxClasses = int64_t{1} << 20;

// splitmix64: tiny, fast and identical on every platform, so samples and generated graphs reproduce exactly.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint64_t below(uint64_t n) { return next() % n; }  // n > 0; the modulo bias (< 2^-32 for our n) is irrelevant here
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() {
    const double u1 = 1.0 - uniform(), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
};

std::vector<std::string_view> tokens(std::string_view line) {
  std::vector<std::string_view> t;
  size_t i = 0;
  while (i < line.size()) {
    auto space = [&](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    while (i < line.size() && space(line[i])) ++i;
    const size_t b = i;
    while (i < line.size() && !space(line[i])) ++i;
    if (i > b) t.push_back(line.substr(b, i - b));
  }
  return t;
}

int64_t to_int(std::string_view s, size_t line, const char* what) {
  if (s.empty() || s.size() > 18) fail_line(line, std::string(what) + " '" + std::string(s) + "' is not a valid integer");
  int64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') fail_line(line, std::string(what) + " '" + std::string(s) + "' is not a valid non-negative integer");
    v = v * 10 + (c - '0');
  }
  return v;
}

float to_float(std::string_view s, size_t line) {
  const std::string tmp(s);
  char* end = nullptr;
  const double v = std::strtod(tmp.c_str(), &end);
  if (end != tmp.c_str() + tmp.size() || !std::isfinite(v)) fail_line(line, "feature value '" + tmp + "' is not a finite number");
  if (std::fabs(v) > 3.0e38) fail_line(line, "feature value '" + tmp + "' does not fit a float");
  return static_cast<float>(v);
}
}  // namespace

void GraphData::validate() const {
  const size_t n = static_cast<size_t>(num_nodes);
  if (num_nodes < 0 || num_features < 0 || num_classes < 0) fail("negative size");
  if (x.size() != n * static_cast<size_t>(num_features)) fail("x has " + std::to_string(x.size()) + " values, expected N*F = " + std::to_string(n * static_cast<size_t>(num_features)));
  if (y.size() != n || train.size() != n || val.size() != n || test.size() != n) fail("labels and masks must have one entry per node");
  for (size_t i = 0; i < n; ++i) if (y[i] < -1 || y[i] >= num_classes) fail("label " + std::to_string(y[i]) + " of node " + std::to_string(i) + " is outside [0, " + std::to_string(num_classes) + ") and not -1");
  if (src.size() != dst.size()) fail("src and dst differ in length");
  for (size_t k = 0; k < src.size(); ++k)
    if (src[k] < 0 || src[k] >= num_nodes || dst[k] < 0 || dst[k] >= num_nodes) fail("edge " + std::to_string(k) + " (" + std::to_string(src[k]) + " -> " + std::to_string(dst[k]) + ") has a node id outside [0, N)");
}

namespace {

// The one parser behind parse_graph / load_graph / read_graph_header. With `header_only` it stops after the header line (nothing is
// allocated, the arrays stay empty); `file_bytes` receives the size of the input.
GraphData parse_lines(LineSource& src, bool header_only, uint64_t* file_bytes) {
  GraphData g;
  bool have_magic = false, have_header = false;
  std::vector<char> seen;
  int64_t n_seen = 0;
  size_t line_no = 0;
  std::string_view line;
  for (;;) {
    const int got = src.next(line, kMaxLineBytes);
    if (got == 0) break;
    ++line_no;
    if (got < 0) fail_line(line_no, "the line is longer than " + std::to_string(kMaxLineBytes >> 20) + " MiB");
    if (const size_t h = line.find('#'); h != std::string_view::npos) line = line.substr(0, h);
    const std::vector<std::string_view> tk = tokens(line);
    if (tk.empty()) continue;
    if (!have_magic) {
      if (tk.size() != 2 || tk[0] != "aic-graph" || tk[1] != "1") fail_line(line_no, "expected the header 'aic-graph 1'");
      have_magic = true;
    } else if (!have_header) {
      if (tk.size() != 6 || tk[0] != "nodes" || tk[2] != "features" || tk[4] != "classes") fail_line(line_no, "expected 'nodes <N> features <F> classes <C>'");
      g.num_nodes = to_int(tk[1], line_no, "node count");
      g.num_features = to_int(tk[3], line_no, "feature count");
      g.num_classes = to_int(tk[5], line_no, "class count");
      if (g.num_nodes > kMaxNodes || g.num_features > kMaxFeatures || g.num_classes > kMaxClasses) fail_line(line_no, "N, F or C exceeds the limits 2^24, 2^16, 2^20");
      // every node line holds at least F numbers of 2 bytes plus a prefix: a header claiming more than the file can hold is corrupt
      const uint64_t total = src.total_bytes();
      if (total == 0) fail_line(line_no, "the size of the input is unknown (a pipe?): the loader needs a regular file or a string");
      if (static_cast<uint64_t>(g.num_nodes) * (2 * static_cast<uint64_t>(g.num_features) + 8) > total) fail_line(line_no, "the header announces more nodes than the file can hold");
      if (file_bytes) *file_bytes = total;
      have_header = true;
      if (header_only) return g;
      const size_t n = static_cast<size_t>(g.num_nodes);
      g.x.assign(n * static_cast<size_t>(g.num_features), 0.0f);
      g.y.assign(n, -1);
      g.train.assign(n, 0); g.val.assign(n, 0); g.test.assign(n, 0);
      seen.assign(n, 0);
    } else if (tk[0] == "n") {
      if (tk.size() != 4 + static_cast<size_t>(g.num_features)) fail_line(line_no, "a node line needs 'n <id> <label> <split>' and exactly F = " + std::to_string(g.num_features) + " feature values");
      const int64_t id = to_int(tk[1], line_no, "node id");
      if (id >= g.num_nodes) fail_line(line_no, "node id " + std::to_string(id) + " is outside [0, " + std::to_string(g.num_nodes) + ")");
      if (seen[static_cast<size_t>(id)]) fail_line(line_no, "node " + std::to_string(id) + " is listed twice");
      seen[static_cast<size_t>(id)] = 1;
      ++n_seen;
      if (tk[2] != "-") {
        const int64_t label = to_int(tk[2], line_no, "label");
        if (label >= g.num_classes) fail_line(line_no, "label " + std::to_string(label) + " is outside [0, " + std::to_string(g.num_classes) + ")");
        g.y[static_cast<size_t>(id)] = static_cast<int32_t>(label);
      }
      if (tk[3] == "train") g.train[static_cast<size_t>(id)] = 1;
      else if (tk[3] == "val") g.val[static_cast<size_t>(id)] = 1;
      else if (tk[3] == "test") g.test[static_cast<size_t>(id)] = 1;
      else if (tk[3] != "none") fail_line(line_no, "split must be train, val, test or none, not '" + std::string(tk[3]) + "'");
      for (int64_t f = 0; f < g.num_features; ++f) g.x[static_cast<size_t>(id * g.num_features + f)] = to_float(tk[4 + static_cast<size_t>(f)], line_no);
    } else if (tk[0] == "e") {
      if (tk.size() != 3) fail_line(line_no, "an edge line is 'e <src> <dst>'");
      const int64_t s = to_int(tk[1], line_no, "edge source"), d = to_int(tk[2], line_no, "edge target");
      if (s >= g.num_nodes || d >= g.num_nodes) fail_line(line_no, "edge " + std::to_string(s) + " -> " + std::to_string(d) + " has a node id outside [0, " + std::to_string(g.num_nodes) + ")");
      g.src.push_back(static_cast<int32_t>(s));
      g.dst.push_back(static_cast<int32_t>(d));
    } else {
      fail_line(line_no, "unknown record '" + std::string(tk[0]) + "' (expected n or e)");
    }
  }
  if (!have_magic) fail("empty file: expected the header 'aic-graph 1'");
  if (!have_header) fail("missing the 'nodes <N> features <F> classes <C>' line");
  if (n_seen != g.num_nodes) {
    int64_t first = 0;
    while (seen[static_cast<size_t>(first)]) ++first;
    fail("only " + std::to_string(n_seen) + " of " + std::to_string(g.num_nodes) + " nodes are listed (first missing: " + std::to_string(first) + ")");
  }
  // the edge arrays grew by doubling: hand the slack back, so that the memory of the graph is what its size says
  g.src.shrink_to_fit();
  g.dst.shrink_to_fit();
  return g;
}

}  // namespace

GraphData parse_graph(const std::string& text) {
  StringLines src(text);
  return parse_lines(src, false, nullptr);
}

GraphData load_graph(const std::string& path) {
  FileLines src(path, "graph");
  return parse_lines(src, false, nullptr);
}

GraphHeader read_graph_header(const std::string& path) {
  FileLines src(path, "graph");
  GraphHeader h;
  const GraphData g = parse_lines(src, true, &h.file_bytes);
  h.num_nodes = g.num_nodes; h.num_features = g.num_features; h.num_classes = g.num_classes;
  return h;
}

std::string to_text(const GraphData& g) {
  g.validate();
  std::string s = "aic-graph 1\nnodes " + std::to_string(g.num_nodes) + " features " + std::to_string(g.num_features) + " classes " + std::to_string(g.num_classes) + "\n";
  char buf[48];
  for (int64_t i = 0; i < g.num_nodes; ++i) {
    const size_t u = static_cast<size_t>(i);
    s += "n " + std::to_string(i) + " " + (g.y[u] < 0 ? std::string("-") : std::to_string(g.y[u])) + " " + (g.train[u] ? "train" : g.val[u] ? "val" : g.test[u] ? "test" : "none");
    for (int64_t f = 0; f < g.num_features; ++f) { std::snprintf(buf, sizeof buf, " %.9g", static_cast<double>(g.x[u * static_cast<size_t>(g.num_features) + static_cast<size_t>(f)])); s += buf; }
    s += "\n";
  }
  for (size_t k = 0; k < g.src.size(); ++k) s += "e " + std::to_string(g.src[k]) + " " + std::to_string(g.dst[k]) + "\n";
  return s;
}

void make_undirected(GraphData& g) {
  g.validate();
  std::vector<uint64_t> keys;
  keys.reserve(g.src.size());
  for (size_t k = 0; k < g.src.size(); ++k) keys.push_back(static_cast<uint64_t>(g.src[k]) << 32 | static_cast<uint32_t>(g.dst[k]));
  std::sort(keys.begin(), keys.end());
  auto has = [&](int32_t a, int32_t b) { return std::binary_search(keys.begin(), keys.end(), static_cast<uint64_t>(a) << 32 | static_cast<uint32_t>(b)); };
  const size_t n0 = g.src.size();
  std::unordered_set<uint64_t> added;  // a duplicated edge a -> b must not add b -> a twice
  for (size_t k = 0; k < n0; ++k) {
    const int32_t a = g.src[k], b = g.dst[k];
    if (a == b || has(b, a)) continue;
    if (!added.insert(static_cast<uint64_t>(b) << 32 | static_cast<uint32_t>(a)).second) continue;
    g.src.push_back(b);
    g.dst.push_back(a);
  }
}

Csr in_csr(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
  if (n < 0 || src.size() != dst.size()) fail("in_csr: bad sizes");
  Csr c;
  c.n = n;
  c.indptr.assign(static_cast<size_t>(n) + 1, 0);
  for (size_t k = 0; k < dst.size(); ++k) {
    if (dst[k] < 0 || dst[k] >= n || src[k] < 0 || src[k] >= n) fail("in_csr: edge " + std::to_string(k) + " has a node id outside [0, N)");
    ++c.indptr[static_cast<size_t>(dst[k]) + 1];
  }
  for (int64_t v = 0; v < n; ++v) c.indptr[static_cast<size_t>(v) + 1] += c.indptr[static_cast<size_t>(v)];
  c.indices.assign(src.size(), 0);
  std::vector<int64_t> fill(c.indptr.begin(), c.indptr.end() - 1);
  for (size_t k = 0; k < dst.size(); ++k) c.indices[static_cast<size_t>(fill[static_cast<size_t>(dst[k])]++)] = src[k];
  return c;
}

WeightedEdges gcn_normalize(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
  if (n < 0 || src.size() != dst.size()) fail("gcn_normalize: bad sizes");
  WeightedEdges w;
  w.src = src;
  w.dst = dst;
  std::vector<char> loop(static_cast<size_t>(n), 0);
  std::vector<double> deg(static_cast<size_t>(n), 0.0);
  for (size_t k = 0; k < src.size(); ++k) {
    if (src[k] < 0 || src[k] >= n || dst[k] < 0 || dst[k] >= n) fail("gcn_normalize: edge " + std::to_string(k) + " has a node id outside [0, N)");
    deg[static_cast<size_t>(dst[k])] += 1.0;
    if (src[k] == dst[k]) loop[static_cast<size_t>(src[k])] = 1;
  }
  for (int64_t v = 0; v < n; ++v)
    if (!loop[static_cast<size_t>(v)]) { w.src.push_back(static_cast<int32_t>(v)); w.dst.push_back(static_cast<int32_t>(v)); deg[static_cast<size_t>(v)] += 1.0; }
  w.weight.resize(w.src.size());
  for (size_t k = 0; k < w.src.size(); ++k) w.weight[k] = static_cast<float>(1.0 / std::sqrt(deg[static_cast<size_t>(w.src[k])] * deg[static_cast<size_t>(w.dst[k])]));
  return w;
}

namespace {
// Node-id relabelling shared by the sampler and the induced subgraph.
struct Relabel {
  std::vector<int32_t> nodes;
  std::unordered_map<int32_t, int32_t> local;
  int32_t add(int32_t global) {
    auto it = local.find(global);
    if (it != local.end()) return it->second;
    const int32_t id = static_cast<int32_t>(nodes.size());
    nodes.push_back(global);
    local.emplace(global, id);
    return id;
  }
};
}  // namespace

Subgraph sample_neighbors(const Csr& in, const std::vector<int32_t>& seeds, const std::vector<int>& fanouts, uint64_t seed, bool replace) {
  for (int f : fanouts) if (f < 0) fail("sample_neighbors: negative fan-out");
  for (int32_t s : seeds) if (s < 0 || s >= in.n) fail("sample_neighbors: seed " + std::to_string(s) + " is outside [0, N)");
  Rng rng(seed);
  Relabel r;
  Subgraph sg;
  std::vector<int32_t> frontier;  // global ids of the nodes that draw neighbours in this hop
  for (int32_t s : seeds) { const size_t before = r.nodes.size(); r.add(s); if (r.nodes.size() > before) frontier.push_back(s); }
  sg.num_seeds = static_cast<int64_t>(r.nodes.size());
  std::unordered_map<int32_t, char> done;  // a node draws its neighbours once, in the first hop that reaches it: no duplicate edges
  for (int fan : fanouts) {
    std::vector<int32_t> next;
    std::unordered_map<int32_t, char> in_next;
    for (int32_t v : frontier) {
      if (!done.emplace(v, 1).second) continue;
      const int64_t lo = in.indptr[static_cast<size_t>(v)], deg = in.degree(v);
      if (deg == 0 || fan == 0) continue;
      std::vector<int64_t> picks;  // positions inside the neighbour list
      if (replace) {
        for (int i = 0; i < fan; ++i) picks.push_back(static_cast<int64_t>(rng.below(static_cast<uint64_t>(deg))));
      } else if (fan >= deg) {
        for (int64_t i = 0; i < deg; ++i) picks.push_back(i);
      } else {  // Floyd's algorithm: fan distinct positions out of deg, O(fan) draws
        std::vector<int64_t> sorted;
        for (int64_t j = deg - fan; j < deg; ++j) {
          int64_t t = static_cast<int64_t>(rng.below(static_cast<uint64_t>(j) + 1));
          auto at = std::lower_bound(sorted.begin(), sorted.end(), t);
          if (at != sorted.end() && *at == t) { t = j; at = std::lower_bound(sorted.begin(), sorted.end(), t); }
          sorted.insert(at, t);
          picks.push_back(t);
        }
      }
      const int32_t dst_local = r.add(v);
      for (int64_t p : picks) {
        const int32_t u = in.indices[static_cast<size_t>(lo + p)];
        sg.src.push_back(r.add(u));
        sg.dst.push_back(dst_local);
        if (in_next.emplace(u, 1).second) next.push_back(u);
      }
    }
    frontier = std::move(next);
  }
  sg.nodes = std::move(r.nodes);
  return sg;
}

Subgraph induced_subgraph(const GraphData& g, const std::vector<int32_t>& nodes, int64_t num_seeds) {
  g.validate();
  Relabel r;
  for (int32_t v : nodes) {
    if (v < 0 || v >= g.num_nodes) fail("induced_subgraph: node " + std::to_string(v) + " is outside [0, N)");
    r.add(v);
  }
  Subgraph sg;
  sg.num_seeds = num_seeds < 0 ? static_cast<int64_t>(r.nodes.size()) : std::min<int64_t>(num_seeds, static_cast<int64_t>(r.nodes.size()));
  for (size_t k = 0; k < g.src.size(); ++k) {
    auto a = r.local.find(g.src[k]);
    if (a == r.local.end()) continue;
    auto b = r.local.find(g.dst[k]);
    if (b == r.local.end()) continue;
    sg.src.push_back(a->second);
    sg.dst.push_back(b->second);
  }
  sg.nodes = std::move(r.nodes);
  return sg;
}

Tensor gather_features(const GraphData& g, const std::vector<int32_t>& nodes, int64_t rows) {
  const int64_t R = std::max<int64_t>(rows, static_cast<int64_t>(nodes.size()));
  Tensor t({R, g.num_features});
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (nodes[i] < 0 || nodes[i] >= g.num_nodes) fail("gather_features: node " + std::to_string(nodes[i]) + " is outside [0, N)");
    std::copy(g.x.begin() + nodes[i] * g.num_features, g.x.begin() + (nodes[i] + 1) * g.num_features, t.data() + static_cast<int64_t>(i) * g.num_features);
  }
  return t;
}

Tensor gather_labels(const GraphData& g, const std::vector<int32_t>& nodes, int64_t labelled, int64_t rows) {
  const int64_t R = std::max<int64_t>(rows, static_cast<int64_t>(nodes.size()));
  Tensor t({R}, -1.0f);
  for (int64_t i = 0; i < std::min<int64_t>(labelled, static_cast<int64_t>(nodes.size())); ++i) {
    if (nodes[static_cast<size_t>(i)] < 0 || nodes[static_cast<size_t>(i)] >= g.num_nodes) fail("gather_labels: node id outside [0, N)");
    t[static_cast<size_t>(i)] = static_cast<float>(g.y[static_cast<size_t>(nodes[static_cast<size_t>(i)])]);
  }
  return t;
}

Tensor pad_ids(const std::vector<int32_t>& ids, int64_t length) {
  if (static_cast<int64_t>(ids.size()) > length) fail("pad_ids: " + std::to_string(ids.size()) + " ids do not fit " + std::to_string(length) + " slots");
  Tensor t({length}, -1.0f);
  for (size_t i = 0; i < ids.size(); ++i) t[i] = static_cast<float>(ids[i]);
  return t;
}

GraphData make_planted_partition(const PlantedPartition& o) {
  if (o.classes < 1 || o.nodes_per_class < 1 || o.features < 1) fail("planted partition: classes, nodes_per_class and features must be positive");
  const int64_t N = o.classes * o.nodes_per_class;
  if (N > 20000 || o.features > kMaxFeatures) fail("planted partition: at most 20000 nodes (the generator is O(N^2)) and 2^16 features");
  if (o.p_in < 0 || o.p_in > 1 || o.p_out < 0 || o.p_out > 1 || o.train_frac < 0 || o.val_frac < 0 || o.train_frac + o.val_frac > 1) fail("planted partition: probabilities and split fractions must lie in [0, 1]");
  Rng rng(o.seed);
  GraphData g;
  g.num_nodes = N;
  g.num_features = o.features;
  g.num_classes = o.classes;
  const size_t n = static_cast<size_t>(N);
  g.y.resize(n);
  for (size_t i = 0; i < n; ++i) g.y[i] = static_cast<int32_t>(static_cast<int64_t>(i) / o.nodes_per_class);
  for (size_t i = n; i > 1; --i) std::swap(g.y[i - 1], g.y[static_cast<size_t>(rng.below(i))]);  // classes are not contiguous in the id space
  std::vector<float> centre(static_cast<size_t>(o.classes * o.features));
  for (float& c : centre) c = (rng.next() & 1) ? 1.0f : -1.0f;
  g.x.resize(n * static_cast<size_t>(o.features));
  for (size_t i = 0; i < n; ++i)
    for (int64_t f = 0; f < o.features; ++f)
      g.x[i * static_cast<size_t>(o.features) + static_cast<size_t>(f)] = static_cast<float>(o.signal * centre[static_cast<size_t>(g.y[i] * o.features + f)] + o.noise * rng.gauss());
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      if (rng.uniform() < (g.y[i] == g.y[j] ? o.p_in : o.p_out)) {
        g.src.push_back(static_cast<int32_t>(i)); g.dst.push_back(static_cast<int32_t>(j));
        g.src.push_back(static_cast<int32_t>(j)); g.dst.push_back(static_cast<int32_t>(i));
      }
  std::vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  for (size_t i = n; i > 1; --i) std::swap(order[i - 1], order[static_cast<size_t>(rng.below(i))]);
  g.train.assign(n, 0); g.val.assign(n, 0); g.test.assign(n, 0);
  const size_t n_train = static_cast<size_t>(std::llround(o.train_frac * static_cast<double>(n))), n_val = static_cast<size_t>(std::llround(o.val_frac * static_cast<double>(n)));
  for (size_t k = 0; k < n; ++k) (k < n_train ? g.train : k < n_train + n_val ? g.val : g.test)[order[k]] = 1;
  return g;
}

}  // namespace aic::nn
