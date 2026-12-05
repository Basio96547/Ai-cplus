// nn/graph_data: text loader (and its robustness against corrupt input), GCN normalisation, neighbour sampling, subgraph
// extraction, the planted-partition generator, and two end-to-end trainings of a small GCN made from gather_rows / scatter_add
// and the existing matmul / relu / mul / softmax_ce: full batch, and mini-batches of sampled subgraphs padded to fixed shapes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>

#include "nn/graph_data.h"
#include "runtime/executor.h"
#include "tests/gcn_model.h"
#include "tests/gradcheck.h"
#include "train/optimizer.h"

using namespace aic;
using namespace aic::nn;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

template <class F>
static bool throws_with(F&& f, const char* must_contain) {
  try { f(); } catch (const std::runtime_error& e) { return std::string(e.what()).find(must_contain) != std::string::npos; } catch (...) { return false; }
  return false;
}

static std::string fixture(const char* name) {
  for (const char* d : {"tests/data/graph/", "../tests/data/graph/", "../../tests/data/graph/"}) {
    FILE* f = std::fopen((std::string(d) + name).c_str(), "rb");
    if (f) { std::fclose(f); return std::string(d) + name; }
  }
  throw std::runtime_error(std::string("fixture tests/data/graph/") + name + " not found (run from the repository root)");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_loader() {
  const GraphData g = load_graph(fixture("tiny.graph"));
  bool ok = g.num_nodes == 6 && g.num_features == 2 && g.num_classes == 2 && g.num_edges() == 15;
  ok = ok && g.y[0] == 0 && g.y[2] == -1 && g.y[5] == 1 && g.train[0] && g.train[1] && !g.train[2] && g.val[3] && g.test[4] && g.test[5];
  ok = ok && g.x[0] == 1.0f && g.x[2 * 2 + 1] == 0.5f && g.x[3 * 2] == -0.1f && g.src[14] == 5 && g.dst[14] == 5;
  check(ok, "loader: tiny.graph (comments, blank lines, unlabelled node, self loop) parses to the expected dataset");
  const GraphData again = parse_graph(to_text(g));
  check(again.x == g.x && again.y == g.y && again.src == g.src && again.dst == g.dst && again.train == g.train && again.val == g.val && again.test == g.test,
        "loader: to_text / parse_graph round-trips exactly");
  PlantedPartition opt;
  const GraphData p = make_planted_partition(opt);
  const GraphData p2 = parse_graph(to_text(p));
  check(p2.x == p.x && p2.src == p.src && p2.y == p.y, "loader: a generated graph round-trips bit-exactly through the text format (9 digits per float)");

  const std::string good = "aic-graph 1\nnodes 2 features 1 classes 2\nn 0 0 train 1\nn 1 1 test 2\ne 0 1\n";
  check(parse_graph(good).num_edges() == 1, "loader: minimal file");
  check(parse_graph("aic-graph 1\r\nnodes 2 features 1 classes 2\r\nn 0 0 train 1\r\nn 1 1 test 2\r\ne 0 1").num_edges() == 1, "loader: CRLF line endings and no final newline");
  struct Bad { const char* what; std::string text; const char* msg; };
  const std::vector<Bad> bad = {
      {"empty file", "", "empty file"},
      {"wrong magic", "graph 1\n", "line 1"},
      {"wrong version", "aic-graph 2\n", "line 1"},
      {"missing size line", "aic-graph 1\n", "missing the 'nodes"},
      {"malformed size line", "aic-graph 1\nnodes 2 features 1\n", "line 2"},
      {"negative count", "aic-graph 1\nnodes -2 features 1 classes 2\n", "valid non-negative"},
      {"huge N with a tiny file", "aic-graph 1\nnodes 16000000 features 60000 classes 2\n", "more nodes than the file"},
      {"N over the limit", "aic-graph 1\nnodes 99999999999 features 1 classes 2\n", "line 2"},
      {"node twice", "aic-graph 1\nnodes 2 features 1 classes 2\nn 0 0 train 1\nn 0 1 test 2\n", "listed twice"},
      {"node id out of range", "aic-graph 1\nnodes 2 features 1 classes 2\nn 0 0 train 1\nn 5 1 test 2\n", "outside [0, 2)"},
      {"node missing", "aic-graph 1\nnodes 2 features 1 classes 2\nn 0 0 train 1\n", "only 1 of 2 nodes"},
      {"short node line", "aic-graph 1\nnodes 2 features 2 classes 2\nn 0 0 train 1\nn 1 1 test 2 3\n", "line 3"},
      {"trailing value", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train 1 2\n", "line 3"},
      {"label out of range", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 2 train 1\n", "label 2"},
      {"bad split", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 training 1\n", "split must be"},
      {"NaN feature", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train nan\n", "finite"},
      {"garbage feature", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train 1x\n", "finite"},
      {"edge out of range", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train 1\ne 0 1\n", "outside [0, 1)"},
      {"short edge", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train 1\ne 0\n", "line 4"},
      {"unknown record", "aic-graph 1\nnodes 1 features 1 classes 2\nn 0 0 train 1\nx 1 2\n", "unknown record"},
  };
  int rejected = 0;
  for (const Bad& b : bad) {
    const bool r = throws_with([&] { parse_graph(b.text); }, b.msg);
    if (!r) std::printf("FAIL loader should reject '%s' mentioning '%s'\n", b.what, b.msg);
    rejected += r;
    if (!r) ++g_failures;
  }
  char msg[96];
  std::snprintf(msg, sizeof msg, "loader: %zu malformed files are rejected with a message naming the problem", bad.size());
  check(rejected == static_cast<int>(bad.size()), msg);
  check(throws_with([] { load_graph("tests/data/graph/does_not_exist.graph"); }, ""), "loader: a missing file throws");
}

// Corrupt input never crashes, hangs or allocates wildly: every mutation either parses into a consistent dataset or throws.
static void test_loader_fuzz() {
  const std::string base = to_text(make_planted_partition({2, 6, 3}));
  std::mt19937 rng(77);
  int parsed = 0, rejected = 0, inconsistent = 0;
  for (int iter = 0; iter < 4000; ++iter) {
    std::string s = base;
    const int kind = static_cast<int>(rng() % 5);
    const int edits = 1 + static_cast<int>(rng() % 4);
    for (int e = 0; e < edits && !s.empty(); ++e) {
      const size_t at = rng() % s.size();
      if (kind == 0) s[at] = static_cast<char>(rng());                                   // random byte
      else if (kind == 1) s.resize(at);                                                  // truncation
      else if (kind == 2) s.insert(at, std::string(1 + rng() % 3, "0123456789- .e#\n\r\tnex"[rng() % 21]));  // structural characters
      else if (kind == 3) s.erase(at, 1 + rng() % 12);
      else { const size_t b = rng() % s.size(); std::swap(s[at], s[b]); }
    }
    if (iter % 50 == 0) s = std::string(rng() % 200, 'a') + s;                            // junk before the header
    try {
      const GraphData g = parse_graph(s);
      g.validate();
      ++parsed;
    } catch (const std::runtime_error&) { ++rejected; }
    catch (...) { ++inconsistent; }
  }
  // pure noise and huge claims
  for (int iter = 0; iter < 300; ++iter) {
    std::string s(rng() % 300, '\0');
    for (char& c : s) c = static_cast<char>(rng());
    try { parse_graph(s); } catch (const std::runtime_error&) { ++rejected; } catch (...) { ++inconsistent; }
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "loader fuzz: 4300 corrupted files -> %d parsed (and consistent), %d rejected with std::runtime_error, %d other", parsed, rejected, inconsistent);
  check(inconsistent == 0 && rejected > 1000, msg);
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_normalisation() {
  // 5 nodes: a duplicated edge, an existing self loop at 3, a node (4) without edges, a directed edge 1 -> 0 without return
  const std::vector<int32_t> src = {0, 0, 1, 2, 3, 3, 1}, dst = {1, 1, 2, 3, 3, 0, 0};
  const WeightedEdges w = gcn_normalize(5, src, dst);
  // dense reference: A[dst][src] += 1 per edge, plus I where there is no loop yet; deg = row sums; A_hat = D^-1/2 A D^-1/2 (PyG gcn_norm)
  std::vector<std::vector<double>> A(5, std::vector<double>(5, 0.0));
  for (size_t k = 0; k < src.size(); ++k) A[static_cast<size_t>(dst[k])][static_cast<size_t>(src[k])] += 1.0;
  for (int v = 0; v < 5; ++v) if (A[static_cast<size_t>(v)][static_cast<size_t>(v)] == 0.0) A[static_cast<size_t>(v)][static_cast<size_t>(v)] = 1.0;
  std::vector<double> deg(5, 0.0);
  for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) deg[static_cast<size_t>(i)] += A[static_cast<size_t>(i)][static_cast<size_t>(j)];
  std::vector<std::vector<double>> got(5, std::vector<double>(5, 0.0));
  for (size_t k = 0; k < w.src.size(); ++k) got[static_cast<size_t>(w.dst[k])][static_cast<size_t>(w.src[k])] += w.weight[k];
  double worst = 0;
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 5; ++j) worst = std::max(worst, std::fabs(got[static_cast<size_t>(i)][static_cast<size_t>(j)] - A[static_cast<size_t>(i)][static_cast<size_t>(j)] / std::sqrt(deg[static_cast<size_t>(i)] * deg[static_cast<size_t>(j)])));
  check(worst < 1e-6 && w.src.size() == src.size() + 4, "gcn_normalize == dense D^-1/2 (A + I) D^-1/2 (multi-edge, existing loop, isolated node, directed edge)");
  // symmetric graph: matrix is symmetric, and all rows of D^-1/2 A D^-1/2 applied to sqrt(d) give sqrt(d) (eigenvector with eigenvalue 1)
  const GraphData pp = make_planted_partition({3, 20, 4});
  const WeightedEdges s = gcn_normalize(pp.num_nodes, pp.src, pp.dst);
  std::vector<double> d(static_cast<size_t>(pp.num_nodes), 0.0), out(static_cast<size_t>(pp.num_nodes), 0.0);
  for (int32_t v : s.dst) d[static_cast<size_t>(v)] += 1.0;
  for (size_t k = 0; k < s.src.size(); ++k) out[static_cast<size_t>(s.dst[k])] += s.weight[k] * std::sqrt(d[static_cast<size_t>(s.src[k])]);
  double eig = 0;
  for (size_t i = 0; i < out.size(); ++i) eig = std::max(eig, std::fabs(out[i] - std::sqrt(d[i])));
  check(eig < 1e-4, "gcn_normalize on a symmetric graph: sqrt(degree) is an eigenvector with eigenvalue 1");
  GraphData h;
  h.num_nodes = 3; h.num_features = 1; h.num_classes = 1;
  h.x.assign(3, 0.f); h.y.assign(3, 0); h.train.assign(3, 0); h.val.assign(3, 0); h.test.assign(3, 0);
  h.src = {0, 0, 1}; h.dst = {1, 1, 2};
  make_undirected(h);
  std::set<std::pair<int, int>> es;
  for (size_t k = 0; k < h.src.size(); ++k) es.emplace(h.src[k], h.dst[k]);
  check(h.num_edges() == 5 && es.count({1, 0}) && es.count({2, 1}) && es.size() == 4, "make_undirected: reverse edges added once, originals (incl. duplicates) kept");
  check(throws_with([] { gcn_normalize(2, {0}, {5}); }, "outside [0, N)"), "gcn_normalize: node id out of range throws");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_sampling() {
  PlantedPartition po;
  po.classes = 4; po.nodes_per_class = 50; po.p_in = 0.2;
  const GraphData g = make_planted_partition(po);
  const Csr in = in_csr(g.num_nodes, g.src, g.dst);
  std::set<std::pair<int32_t, int32_t>> real;
  for (size_t k = 0; k < g.src.size(); ++k) real.emplace(g.src[k], g.dst[k]);
  const std::vector<int32_t> seeds = {7, 99, 7, 150, 3};  // 7 twice
  const Subgraph a = sample_neighbors(in, seeds, {4, 3}, 42), b = sample_neighbors(in, seeds, {4, 3}, 42), c = sample_neighbors(in, seeds, {4, 3}, 43);
  check(a.nodes == b.nodes && a.src == b.src && a.dst == b.dst, "sampling: same seed, same subgraph (deterministic)");
  check(a.nodes != c.nodes || a.src != c.src, "sampling: a different seed gives a different subgraph");
  check(a.num_seeds == 4 && a.nodes[0] == 7 && a.nodes[1] == 99 && a.nodes[2] == 150 && a.nodes[3] == 3, "sampling: seeds come first, in order, duplicates dropped");
  bool edges_real = true, no_dup = true, bounded = true;
  std::set<std::pair<int32_t, int32_t>> seen;
  std::map<int32_t, int> into;
  for (size_t k = 0; k < a.src.size(); ++k) {
    edges_real = edges_real && real.count({a.nodes[static_cast<size_t>(a.src[k])], a.nodes[static_cast<size_t>(a.dst[k])]});
    no_dup = no_dup && seen.emplace(a.src[k], a.dst[k]).second;
    ++into[a.dst[k]];
  }
  for (auto& [v, n] : into) bounded = bounded && n <= 4;  // every node was reached first at hop 0 (fan-out 4) or hop 1 (fan-out 3)
  std::set<int32_t> distinct(a.nodes.begin(), a.nodes.end());
  check(edges_real && no_dup && bounded && distinct.size() == a.nodes.size(), "sampling: every edge exists in the graph, no duplicate edges, nodes unique, in-degree <= fan-out");
  // fan-out >= degree keeps all neighbours
  const Subgraph all = sample_neighbors(in, {5}, {1000}, 1);
  check(static_cast<int64_t>(all.src.size()) == in.degree(5) && static_cast<int64_t>(all.nodes.size()) == in.degree(5) + 1, "sampling: fan-out above the degree takes every neighbour");
  const Subgraph rep = sample_neighbors(in, {5}, {9}, 1, true);
  check(rep.src.size() == 9, "sampling with replacement: exactly fan-out draws");
  // uniformity: one neighbour out of the neighbours of node 0, many seeds of the generator
  const int64_t deg0 = in.degree(0);
  std::vector<int> hits(static_cast<size_t>(deg0), 0);
  const int trials = 20000;
  for (int t = 0; t < trials; ++t) {
    const Subgraph s = sample_neighbors(in, {0}, {1}, 1000 + static_cast<uint64_t>(t));
    const int32_t picked = s.nodes[1];
    for (int64_t j = 0; j < deg0; ++j) if (in.indices[static_cast<size_t>(in.indptr[0] + j)] == picked) { ++hits[static_cast<size_t>(j)]; break; }
  }
  double chi2 = 0;
  const double expect = static_cast<double>(trials) / static_cast<double>(deg0);
  for (int h : hits) chi2 += (h - expect) * (h - expect) / expect;
  char msg[160];
  std::snprintf(msg, sizeof msg, "sampling: a fan-out of 1 over %lld neighbours is uniform (chi2 %.1f, 99.99%% limit for %lld dof is %.0f)", static_cast<long long>(deg0), chi2, static_cast<long long>(deg0 - 1), static_cast<double>(deg0 - 1) * 3.0 + 25.0);
  check(deg0 >= 4 && chi2 < static_cast<double>(deg0 - 1) * 3.0 + 25.0, msg);
  // without replacement, k of n distinct positions, each position equally likely (k = 3 of the neighbours of node 1)
  const int64_t deg1 = in.degree(1);
  std::vector<int> cnt(static_cast<size_t>(deg1), 0);
  bool distinct_ok = true;
  for (int t = 0; t < 8000; ++t) {
    const Subgraph s = sample_neighbors(in, {1}, {3}, 5000 + static_cast<uint64_t>(t));
    std::set<int32_t> uniq(s.nodes.begin() + 1, s.nodes.end());
    distinct_ok = distinct_ok && uniq.size() == 3 && s.src.size() == 3;
    for (int32_t u : uniq) for (int64_t j = 0; j < deg1; ++j) if (in.indices[static_cast<size_t>(in.indptr[1] + j)] == u) ++cnt[static_cast<size_t>(j)];
  }
  const double exp3 = 8000.0 * 3.0 / static_cast<double>(deg1);
  double dev = 0;
  for (int c3 : cnt) dev = std::max(dev, std::fabs(c3 - exp3) / exp3);
  check(deg1 >= 6 && distinct_ok && dev < 0.12, "sampling: 3 of the neighbours without replacement are distinct and every neighbour is picked with equal frequency");
  check(throws_with([&] { sample_neighbors(in, {-1}, {2}, 1); }, "outside [0, N)") && throws_with([&] { sample_neighbors(in, {0}, {-2}, 1); }, "negative fan-out"), "sampling: bad seed id / negative fan-out throw");

  // induced subgraph and batch tensors
  std::vector<int32_t> pick;
  for (int32_t v = 10; v < 70; ++v) pick.push_back(v);
  const Subgraph ind = induced_subgraph(g, pick);
  bool ind_ok = ind.nodes == pick && ind.num_seeds == 60;
  size_t expect_edges = 0;
  for (size_t k = 0; k < g.src.size(); ++k) expect_edges += (g.src[k] >= 10 && g.src[k] < 70 && g.dst[k] >= 10 && g.dst[k] < 70);
  ind_ok = ind_ok && ind.src.size() == expect_edges;
  for (size_t k = 0; k < ind.src.size(); ++k) ind_ok = ind_ok && real.count({pick[static_cast<size_t>(ind.src[k])], pick[static_cast<size_t>(ind.dst[k])]});
  check(ind_ok && expect_edges > 0, "induced_subgraph: all edges among the nodes, relabelled by position");
  const Tensor fx = gather_features(g, {pick[2], pick[0]}, 5);
  const Tensor lb = gather_labels(g, {pick[2], pick[0], pick[1]}, 2, 5);
  const Tensor pi = pad_ids({3, 1, 4}, 6);
  bool tens = fx.dim(0) == 5 && fx.dim(1) == g.num_features && fx[0] == g.x[static_cast<size_t>(12 * g.num_features)] && fx[static_cast<size_t>(g.num_features)] == g.x[static_cast<size_t>(10 * g.num_features)] && fx[static_cast<size_t>(3 * g.num_features)] == 0.0f;
  tens = tens && lb[0] == static_cast<float>(g.y[12]) && lb[1] == static_cast<float>(g.y[10]) && lb[2] == -1.0f && lb[4] == -1.0f;
  tens = tens && pi[0] == 3 && pi[2] == 4 && pi[3] == -1 && pi[5] == -1;
  check(tens && throws_with([] { pad_ids({1, 2, 3}, 2); }, "do not fit"), "gather_features / gather_labels / pad_ids: values and padding");
}

static void test_generator() {
  PlantedPartition o;
  o.classes = 4; o.nodes_per_class = 60; o.features = 6; o.p_in = 0.1; o.p_out = 0.005; o.seed = 9;
  const GraphData g = make_planted_partition(o), g2 = make_planted_partition(o);
  std::vector<int> per_class(4, 0);
  for (int32_t v : g.y) ++per_class[static_cast<size_t>(v)];
  int64_t same = 0, loops = 0;
  std::set<std::pair<int32_t, int32_t>> es;
  for (size_t k = 0; k < g.src.size(); ++k) {
    same += g.y[static_cast<size_t>(g.src[k])] == g.y[static_cast<size_t>(g.dst[k])];
    loops += g.src[k] == g.dst[k];
    es.emplace(g.src[k], g.dst[k]);
  }
  bool symmetric = es.size() == g.src.size();
  for (auto& [a, b] : es) symmetric = symmetric && es.count({b, a});
  const double homophily = static_cast<double>(same) / static_cast<double>(g.num_edges());
  int tr = 0, va = 0, te = 0, overlap = 0;
  for (size_t i = 0; i < g.y.size(); ++i) { tr += g.train[i]; va += g.val[i]; te += g.test[i]; overlap += g.train[i] + g.val[i] + g.test[i] != 1; }
  check(g.num_nodes == 240 && per_class[0] == 60 && per_class[1] == 60 && per_class[2] == 60 && per_class[3] == 60, "generator: balanced classes");
  check(g.x == g2.x && g.src == g2.src && g.dst == g2.dst && g.y == g2.y && g.train == g2.train, "generator: deterministic in the seed");
  check(symmetric && loops == 0 && g.num_edges() > 500, "generator: undirected (both directions listed once), no self loops");
  char msg[120];
  std::snprintf(msg, sizeof msg, "generator: edge homophily %.2f (expected %.2f)", homophily, 5.9 / (5.9 + 0.9));
  check(homophily > 0.80 && homophily < 0.93, msg);
  check(tr == 60 && va == 60 && te == 120 && overlap == 0, "generator: 25/25/50 split, disjoint");
  bool shuffled = false;
  for (int i = 1; i < 60; ++i) shuffled = shuffled || g.y[static_cast<size_t>(i)] != g.y[0];
  double lo = 1e9, hi = 0;  // |class mean of a feature| should be ~ signal = 0.5
  for (int c = 0; c < 4; ++c)
    for (int f = 0; f < 6; ++f) {
      double m = 0;
      for (size_t i = 0; i < g.y.size(); ++i) if (g.y[i] == c) m += g.x[i * 6 + static_cast<size_t>(f)];
      m = std::fabs(m / 60.0);
      lo = std::min(lo, m); hi = std::max(hi, m);
    }
  check(shuffled && lo > 0.05 && hi < 0.95, "generator: ids are shuffled across classes and class means sit at +-signal");
  PlantedPartition bad = o;
  bad.p_in = 1.5;
  check(throws_with([&] { make_planted_partition(bad); }, "probabilities"), "generator: bad probability throws");
}

// ---------------------------------------------------------------------------------------------------------------------
struct Fit { double first_loss = 0, last_loss = 0, train_acc = 0, val_acc = 0, test_acc = 0; };

static void init_params(Executor& ex, const Gcn& m, uint64_t seed) {
  ex.param(m.W1) = glorot({m.F, m.H}, seed);
  ex.param(m.W2) = glorot({m.H, m.C}, seed + 1);
  ex.param(m.b1) = Tensor({m.H}, 0.0f);
  ex.param(m.b2) = Tensor({m.C}, 0.0f);
}

static void bind_graph(Executor& ex, const Gcn& m, const Tensor& x, const Tensor& labels, const std::vector<int32_t>& s, const std::vector<int32_t>& d, const std::vector<float>& w) {
  ex.set_input(m.x, x);
  ex.set_input(m.src, pad_ids(s, m.E));
  ex.set_input(m.dst, pad_ids(d, m.E));
  ex.set_input(m.w1e, expand_weights(w, m.E, m.H));
  ex.set_input(m.w2e, expand_weights(w, m.E, m.C));
  ex.set_input(m.labels, labels);
}

// Full-batch training on the whole graph; `use_graph = false` keeps only the self loops, which turns the same model into a
// plain per-node MLP (the baseline that cannot see neighbours).
static Fit fit_full_batch(const GraphData& d, bool use_graph, int steps) {
  const std::vector<int32_t> s = use_graph ? d.src : std::vector<int32_t>{}, t = use_graph ? d.dst : std::vector<int32_t>{};
  const WeightedEdges w = gcn_normalize(d.num_nodes, s, t);
  Gcn m = build_gcn(d.num_nodes, static_cast<int64_t>(w.src.size()), d.num_features, 16, d.num_classes);
  Executor ex(compile(m.g, m.loss, {m.logits}));
  init_params(ex, m, 5);
  Tensor labels({d.num_nodes}, -1.0f);
  for (int64_t i = 0; i < d.num_nodes; ++i) if (d.train[static_cast<size_t>(i)]) labels[static_cast<size_t>(i)] = static_cast<float>(d.y[static_cast<size_t>(i)]);
  bind_graph(ex, m, Tensor(std::vector<int64_t>{d.num_nodes, d.num_features}, d.x), labels, w.src, w.dst, w.weight);
  auto opt = make_adamw(ex.program(), AdamWConfig{0.02f, 0.9f, 0.999f, 1e-8f, 5e-4f});
  Fit f;
  for (int i = 0; i < steps; ++i) {
    const float loss = train_step(ex, *opt);
    if (i == 0) f.first_loss = loss;
    f.last_loss = loss;
  }
  ex.run();
  f.train_acc = accuracy(ex.value(m.logits), m.C, d.y, d.train);
  f.val_acc = accuracy(ex.value(m.logits), m.C, d.y, d.val);
  f.test_acc = accuracy(ex.value(m.logits), m.C, d.y, d.test);
  return f;
}

static void test_training_full_batch() {
  PlantedPartition o;
  o.classes = 3; o.nodes_per_class = 50; o.features = 8;
  double gcn_acc = 0, mlp_acc = 0, first = 0, last = 0;
  const int seeds = 3;
  for (int sd = 0; sd < seeds; ++sd) {
    o.seed = 4 + static_cast<uint64_t>(sd);
    const GraphData d = make_planted_partition(o);
    const Fit a = fit_full_batch(d, true, 150), b = fit_full_batch(d, false, 150);
    gcn_acc += a.test_acc / seeds; mlp_acc += b.test_acc / seeds; first += a.first_loss / seeds; last += a.last_loss / seeds;
    std::printf("     graph seed %llu: GCN loss %.3f -> %.3f, train/val/test acc %.2f/%.2f/%.2f;  no-edges MLP test acc %.2f\n", static_cast<unsigned long long>(o.seed), a.first_loss, a.last_loss, a.train_acc, a.val_acc, a.test_acc, b.test_acc);
  }
  char msg[220];
  std::snprintf(msg, sizeof msg, "GCN (gather_rows / scatter_add / mul / matmul / relu) full-batch: loss %.3f -> %.3f, mean test accuracy %.2f vs %.2f without edges", first, last, gcn_acc, mlp_acc);
  check(first > 1.0 && last < 0.5 * first && gcn_acc > 0.85 && gcn_acc > mlp_acc + 0.08, msg);
}

// Mini-batches: seeds + sampled neighbours, nodes relabelled, padded to the fixed shapes of the static graph with id -1.
static void test_training_minibatch() {
  PlantedPartition o;
  o.classes = 3; o.nodes_per_class = 50; o.features = 8; o.seed = 4;
  const GraphData d = make_planted_partition(o);
  const Csr in = in_csr(d.num_nodes, d.src, d.dst);
  const int64_t Nb = d.num_nodes, Eb = 900, H = 16;
  Gcn mb = build_gcn(Nb, Eb, d.num_features, H, d.num_classes);
  Executor ex(compile(mb.g, mb.loss));
  init_params(ex, mb, 5);
  auto opt = make_adamw(ex.program(), AdamWConfig{0.02f, 0.9f, 0.999f, 1e-8f, 5e-4f});
  std::vector<int32_t> train_nodes;
  for (int64_t i = 0; i < d.num_nodes; ++i) if (d.train[static_cast<size_t>(i)]) train_nodes.push_back(static_cast<int32_t>(i));
  std::mt19937 rng(3);
  double first = 0, last = 0;
  size_t max_edges = 0, max_nodes = 0;
  const int steps = 160;
  for (int step = 0; step < steps; ++step) {
    std::shuffle(train_nodes.begin(), train_nodes.end(), rng);
    const std::vector<int32_t> seeds(train_nodes.begin(), train_nodes.begin() + 20);
    const Subgraph sg = sample_neighbors(in, seeds, {5, 5}, 100 + static_cast<uint64_t>(step));
    const WeightedEdges w = gcn_normalize(static_cast<int64_t>(sg.nodes.size()), sg.src, sg.dst);
    max_edges = std::max(max_edges, w.src.size()); max_nodes = std::max(max_nodes, sg.nodes.size());
    bind_graph(ex, mb, gather_features(d, sg.nodes, Nb), gather_labels(d, sg.nodes, sg.num_seeds, Nb), w.src, w.dst, w.weight);
    const float loss = train_step(ex, *opt);
    if (step < 5) first += loss / 5;
    if (step >= steps - 5) last += loss / 5;
  }
  // evaluate the trained weights on the whole graph
  const WeightedEdges wf = gcn_normalize(d.num_nodes, d.src, d.dst);
  Gcn full = build_gcn(d.num_nodes, static_cast<int64_t>(wf.src.size()), d.num_features, H, d.num_classes);
  Executor ef(compile(full.g, full.loss, {full.logits}));
  ef.param(full.W1) = ex.param(mb.W1); ef.param(full.W2) = ex.param(mb.W2); ef.param(full.b1) = ex.param(mb.b1); ef.param(full.b2) = ex.param(mb.b2);
  bind_graph(ef, full, Tensor(std::vector<int64_t>{d.num_nodes, d.num_features}, d.x), Tensor({d.num_nodes}, -1.0f), wf.src, wf.dst, wf.weight);
  ef.run();
  const double acc = accuracy(ef.value(full.logits), full.C, d.y, d.test);
  char msg[220];
  std::snprintf(msg, sizeof msg, "GCN mini-batch (20 seeds, fan-out 5,5, up to %zu nodes / %zu edges, padded to %lld edges with id -1): loss %.3f -> %.3f, full-graph test accuracy %.2f", max_nodes, max_edges, static_cast<long long>(Eb), first, last, acc);
  check(max_edges < static_cast<size_t>(Eb) && last < 0.6 * first && acc > 0.80, msg);
}

// Padding is neutral: the same subgraph in a bigger static graph (more node rows, more edge slots filled with -1) gives
// the same loss and the same gradients.
static void test_padding_is_neutral() {
  const GraphData d = make_planted_partition({3, 30, 6, 0.12, 0.01, 0.5, 1.0, 0.25, 0.25, 8});
  const Csr in = in_csr(d.num_nodes, d.src, d.dst);
  const Subgraph sg = sample_neighbors(in, {1, 2, 3, 4, 5, 6, 7, 8}, {4, 4}, 11);
  const WeightedEdges w = gcn_normalize(static_cast<int64_t>(sg.nodes.size()), sg.src, sg.dst);
  const int64_t N0 = static_cast<int64_t>(sg.nodes.size()), E0 = static_cast<int64_t>(w.src.size());
  std::vector<std::vector<float>> loss_and_grads;
  for (int variant = 0; variant < 3; ++variant) {
    Gcn m = build_gcn(N0 + (variant ? 9 : 0), E0 + (variant == 2 ? 137 : variant ? 5 : 0), 6, 7, 3);
    Executor ex(compile(m.g, m.loss));
    init_params(ex, m, 21);
    bind_graph(ex, m, gather_features(d, sg.nodes, m.N), gather_labels(d, sg.nodes, sg.num_seeds, m.N), w.src, w.dst, w.weight);
    ex.run();
    std::vector<float> v{ex.loss()};
    for (auto& [pn, gn] : ex.program().param_grads) v.insert(v.end(), ex.value(gn), ex.value(gn) + numel_of(ex.program().graph.node(pn).shape));
    loss_and_grads.push_back(v);
  }
  double worst = 0;
  for (int variant = 1; variant < 3; ++variant) {
    if (loss_and_grads[static_cast<size_t>(variant)].size() != loss_and_grads[0].size()) { worst = 1; continue; }
    for (size_t i = 0; i < loss_and_grads[0].size(); ++i)
      worst = std::max<double>(worst, std::fabs(loss_and_grads[0][i] - loss_and_grads[static_cast<size_t>(variant)][i]) / std::max(1e-3f, std::fabs(loss_and_grads[0][i])));
  }
  char msg[140];
  std::snprintf(msg, sizeof msg, "padding is neutral: extra node rows and -1 edge slots change neither the loss nor any gradient (worst rel diff %.1e)", worst);
  check(worst < 1e-5 && loss_and_grads[0].size() > 10, msg);
}

int main() {
  try {
    test_loader();
    test_loader_fuzz();
    test_normalisation();
    test_sampling();
    test_generator();
    test_padding_is_neutral();
    test_training_full_batch();
    test_training_minibatch();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
