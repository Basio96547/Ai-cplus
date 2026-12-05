// Host-side data of the GNN trainers (nn/gnn_data, nn/graph_data): the graph-set file format, the synthetic generators, the
// link-prediction edge split and negative sampling, batching of small graphs, the metrics (against scikit-learn / torch
// references in tests/data/gnn/metrics.json), and a mutation fuzz of both graph file loaders (only std::runtime_error may come
// out, nothing may crash, read out of bounds or allocate in proportion to what a header merely claims).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "io/json.h"
#include "nn/gnn.h"
#include "nn/gnn_data.h"
#include "nn/graph_data.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::nn;
using namespace aic::nn::gnn;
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

static std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.2e", v); return b; }

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// peak resident memory of this process in MB (VmHWM), or 0 when /proc is not readable
static double hwm_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

static std::string data_dir() {
  for (const char* d : {"tests/data/gnn", "../tests/data/gnn", "../../tests/data/gnn"}) {
    std::ifstream f(std::string(d) + "/metrics.json");
    if (f) return d;
  }
  throw std::runtime_error("tests/data/gnn/metrics.json not found (run the tests from the repository root)");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_metrics() {
  const io::Json doc = io::parse_json(io::read_file(data_dir() + "/metrics.json"));
  double worst_auc = 0, worst_ap = 0, worst_bce = 0;
  int nan_ok = 0, n_link = 0;
  for (const io::Json& c : doc.get("link")->a) {
    std::vector<float> score;
    std::vector<uint8_t> pos;
    for (const io::Json& v : c.get("score")->a) score.push_back(static_cast<float>(v.n));
    for (const io::Json& v : c.get("positive")->a) pos.push_back(static_cast<uint8_t>(v.n));
    const std::string name = c.get("name")->s;
    const io::Json* auc = c.get("auc");
    const io::Json* ap = c.get("ap");
    const double got_auc = roc_auc(score, pos), got_ap = average_precision(score, pos);
    if (auc->type == io::Json::Type::Null) nan_ok += std::isnan(got_auc) ? 1 : 0;
    else worst_auc = std::max(worst_auc, std::fabs(got_auc - auc->n));
    if (ap->type == io::Json::Type::Null) nan_ok += std::isnan(got_ap) ? 1 : 0;
    else worst_ap = std::max(worst_ap, std::fabs(got_ap - ap->n));
    worst_bce = std::max(worst_bce, std::fabs(bce_logits_mean(score, pos) - c.get("bce")->n));
    ++n_link;
  }
  // undefined values: AUC for the 2 single-class cases, AP for the all-negative case (3 NaN in all)
  check(worst_auc < 1e-12 && nan_ok == 3, "roc_auc vs scikit-learn on " + std::to_string(n_link) + " cases (ties, single class): max |diff| " + sci(worst_auc) + ", NaN where undefined");
  check(worst_ap < 1e-12, "average_precision vs scikit-learn: max |diff| " + sci(worst_ap));
  check(worst_bce < 1e-12, "bce_logits_mean vs torch binary_cross_entropy_with_logits: max |diff| " + sci(worst_bce));
  check(throws_with([] { roc_auc({0.1f}, {1, 0}); }, "mismatch") && throws_with([] { average_precision({0.1f}, {}); }, "mismatch") && throws_with([] { bce_logits_mean({}, {}); }, "needs"), "metric length mismatches are errors");

  double worst_loss = 0, worst_acc = 0;
  int n_class = 0, n_empty = 0;
  for (const io::Json& c : doc.get("class")->a) {
    const int64_t rows = static_cast<int64_t>(c.get("rows")->n), C = static_cast<int64_t>(c.get("classes")->n);
    std::vector<float> logits;
    std::vector<int32_t> labels;
    std::vector<uint8_t> mask;
    for (const io::Json& v : c.get("logits")->a) logits.push_back(static_cast<float>(v.n));
    for (const io::Json& v : c.get("labels")->a) labels.push_back(static_cast<int32_t>(v.n));
    for (const io::Json& v : c.get("mask")->a) mask.push_back(static_cast<uint8_t>(v.n));
    const ClassMetrics m = classification_metrics(logits.data(), C, labels.data(), c.get("masked")->b ? mask.data() : nullptr, rows);
    const io::Json* loss = c.get("loss");
    if (m.count != static_cast<int64_t>(c.get("count")->n)) { check(false, "classification_metrics count of " + c.get("name")->s); continue; }
    if (loss->type == io::Json::Type::Null) n_empty += std::isnan(m.loss) && std::isnan(m.acc) ? 1 : 0;
    else { worst_loss = std::max(worst_loss, std::fabs(m.loss - loss->n)); worst_acc = std::max(worst_acc, std::fabs(m.acc - c.get("acc")->n)); }
    ++n_class;
  }
  check(n_class == 6 && worst_loss < 1e-6 && worst_acc < 1e-12 && n_empty == 1, "classification_metrics vs torch cross_entropy / argmax on 6 cases (mask, unlabelled rows, nothing selected): loss diff " + sci(worst_loss) + ", accuracy diff " + sci(worst_acc));
}

// ---------------------------------------------------------------------------------------------------------------------
static bool is_connected(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
  std::vector<int64_t> parent(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i) parent[static_cast<size_t>(i)] = i;
  auto find = [&](int64_t a) { while (parent[static_cast<size_t>(a)] != a) a = parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(parent[static_cast<size_t>(a)])]; return a; };
  for (size_t e = 0; e < src.size(); ++e) parent[static_cast<size_t>(find(src[e]))] = find(dst[e]);
  for (int64_t i = 1; i < n; ++i) if (find(i) != find(0)) return false;
  return true;
}

static void test_graphset() {
  CyclesTrees o;
  o.graphs = 80; o.min_nodes = 5; o.max_nodes = 20; o.seed = 7;
  const GraphSet s = make_cycles_vs_trees(o);
  int cycles = 0, trees = 0, bad = 0, train = 0, val = 0, test = 0;
  for (const SmallGraph& g : s.graphs) {
    const size_t m = g.src.size();
    std::vector<int> deg(static_cast<size_t>(g.n), 0);
    for (size_t e = 0; e < m; ++e) ++deg[static_cast<size_t>(g.dst[e])];
    bool deg_feature = true;
    for (int64_t i = 0; i < g.n; ++i) deg_feature = deg_feature && g.x[static_cast<size_t>(2 * i)] == 1.0f && g.x[static_cast<size_t>(2 * i + 1)] == static_cast<float>(deg[static_cast<size_t>(i)]) / 4.0f;
    if (g.label == 1) {
      ++cycles;
      bool all2 = true;
      for (int d : deg) all2 = all2 && d == 2;
      if (!(m == static_cast<size_t>(2 * g.n) && all2 && is_connected(g.n, g.src, g.dst))) ++bad;
    } else {
      ++trees;
      if (!(m == static_cast<size_t>(2 * (g.n - 1)) && is_connected(g.n, g.src, g.dst))) ++bad;
    }
    if (!deg_feature || g.n < 5 || g.n > 20) ++bad;
    train += g.split == Split::Train; val += g.split == Split::Val; test += g.split == Split::Test;
  }
  check(bad == 0 && cycles == 40 && trees == 40, "cycles vs trees: 40 rings (all degrees 2, connected) and 40 trees (n-1 undirected edges, connected), features [1, deg/4], sizes in range");
  check(train > 30 && val > 5 && test > 5 && train + val + test == 80, "cycles vs trees: random split near 60/20/20 (" + std::to_string(train) + "/" + std::to_string(val) + "/" + std::to_string(test) + ")");
  const std::string text = to_text(s);
  check(to_text(parse_graphset(text)) == text, "graph set: to_text -> parse_graphset -> to_text is the identity");
  check(to_text(make_cycles_vs_trees(o)) == text, "graph set generator is deterministic in the seed");
  CyclesTrees o2 = o; o2.seed = 8;
  check(to_text(make_cycles_vs_trees(o2)) != text, "graph set generator differs for another seed");
  // comments, blank lines, tabs and CRLF are fine
  const std::string odd = "# comment\n\naic-graphset 1\r\nfeatures\t2 classes 2  # trailing\ng 1 train 2 2\nx 1 0.5\nx 0 -1e-3\n\ne 0 1\ne 1 0\n";
  const GraphSet p = parse_graphset(odd);
  check(p.graphs.size() == 1 && p.graphs[0].n == 2 && p.graphs[0].label == 1 && p.graphs[0].split == Split::Train && p.graphs[0].x[3] == -1e-3f && p.graphs[0].dst[0] == 1, "graph set: comments, blank lines, tabs and CRLF are accepted");
  const GraphSet unl = parse_graphset("aic-graphset 1\nfeatures 1 classes 3\ng - none 1 0\nx 4\n");
  check(unl.graphs[0].label == -1 && unl.graphs[0].split == Split::None && unl.graphs[0].src.empty(), "graph set: '-' label, split none, no edges");

  struct Bad { const char* what; std::string text; const char* msg; };
  const std::string H = "aic-graphset 1\nfeatures 2 classes 2\n";
  const std::vector<Bad> bads = {
      {"empty file", "", "empty"},
      {"wrong magic", "aic-graph 1\n", "aic-graphset 1"},
      {"missing header line", "aic-graphset 1\n", "missing"},
      {"bad header", "aic-graphset 1\nfeatures 2\n", "features <F> classes <C>"},
      {"zero features", "aic-graphset 1\nfeatures 0 classes 2\n", "outside"},
      {"too many features", "aic-graphset 1\nfeatures 65537 classes 2\n", "outside"},
      {"non-numeric feature count", "aic-graphset 1\nfeatures two classes 2\n", "not a valid"},
      {"label out of range", H + "g 2 train 1 0\nx 0 0\n", "label 2"},
      {"unknown split", H + "g 0 valid 1 0\nx 0 0\n", "split must be"},
      {"zero nodes", H + "g 0 train 0 0\n", "at least one node"},
      {"short graph line", H + "g 0 train 1\n", "graph line"},
      {"short x line", H + "g 0 train 1 0\nx 1\n", "exactly F"},
      {"long x line", H + "g 0 train 1 0\nx 1 2 3\n", "exactly F"},
      {"NaN feature", H + "g 0 train 1 0\nx nan 0\n", "not a finite"},
      {"inf feature", H + "g 0 train 1 0\nx 1e999 0\n", "not a finite"},
      {"float overflow feature", H + "g 0 train 1 0\nx 1e39 0\n", "does not fit"},
      {"edge before nodes", H + "g 0 train 2 1\nx 0 0\ne 0 1\nx 1 1\n", "unexpected edge"},
      {"edge id out of range", H + "g 0 train 2 1\nx 0 0\nx 1 1\ne 0 2\n", "outside [0, 2)"},
      {"negative edge id", H + "g 0 train 2 1\nx 0 0\nx 1 1\ne 0 -1\n", "not a valid"},
      {"more edges than announced", H + "g 0 train 2 1\nx 0 0\nx 1 1\ne 0 1\ne 1 0\n", "unexpected edge"},
      {"more nodes than announced", H + "g 0 train 1 0\nx 0 0\nx 1 1\n", "unexpected node"},
      {"file ends inside a graph", H + "g 0 train 3 2\nx 0 0\nx 1 1\n", "ends inside"},
      {"new graph before the old one is complete", H + "g 0 train 2 0\nx 0 0\ng 1 train 1 0\n", "before the previous"},
      {"unknown record", H + "g 0 train 1 0\nx 0 0\nzzz 1\n", "unknown record"},
      {"huge node count", H + "g 0 train 99999999999999999999 0\n", "not a valid"},
      {"node total above 2^24", H + "g 0 train 16777217 0\n", "exceed"},
      {"claimed edges above 2^24", H + "g 0 train 1 16777217\nx 0 0\n", "exceed"},
  };
  int rejected = 0;
  for (const Bad& b : bads) {
    const bool ok = throws_with([&] { parse_graphset(b.text); }, b.msg);
    rejected += ok;
    if (!ok) check(false, std::string("graph set error: ") + b.what + " (expected a message containing '" + b.msg + "')");
  }
  check(rejected == static_cast<int>(bads.size()), "graph set loader: " + std::to_string(bads.size()) + " malformed files each rejected with the right message");
  check(throws_with([] { load_graphset("/nonexistent/dir/set.txt"); }, "cannot open"), "load_graphset: missing file is an error");

  CyclesTrees bad_nodes = o; bad_nodes.min_nodes = 2;
  CyclesTrees bad_frac = o; bad_frac.train_frac = 0.9; bad_frac.val_frac = 0.3;
  check(throws_with([&] { make_cycles_vs_trees(bad_nodes); }, "node counts") && throws_with([&] { make_cycles_vs_trees(bad_frac); }, "fractions"), "make_cycles_vs_trees: bad node counts / fractions are errors");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_citation_like() {
  CitationLike o;
  o.nodes = 600; o.classes = 5; o.features = 100; o.avg_degree = 4.0; o.homophily = 0.8; o.words_per_node = 10; o.train_per_class = 10; o.val = 100; o.test = 200; o.seed = 3;
  const GraphData g = make_citation_like(o);
  g.validate();
  std::set<uint64_t> pairs;
  int64_t same = 0, loops = 0;
  std::set<std::pair<int32_t, int32_t>> directed;
  for (int64_t e = 0; e < g.num_edges(); ++e) {
    const int32_t a = g.src[static_cast<size_t>(e)], b = g.dst[static_cast<size_t>(e)];
    loops += a == b;
    directed.insert({a, b});
    pairs.insert(pair_key(g.num_nodes, a, b));
    same += g.y[static_cast<size_t>(a)] == g.y[static_cast<size_t>(b)];
  }
  bool symmetric = true;
  for (const auto& d : directed) symmetric = symmetric && directed.count({d.second, d.first});
  const double homophily = static_cast<double>(same) / static_cast<double>(g.num_edges());
  check(loops == 0 && symmetric && directed.size() == static_cast<size_t>(g.num_edges()) && pairs.size() * 2 == directed.size(), "citation-like: undirected (both directions), no self loops, no duplicate edges");
  check(g.num_edges() == 2 * std::llround(600 * 4.0 / 2.0), "citation-like: exact edge count N * avg_degree (" + std::to_string(g.num_edges()) + ")");
  check(std::fabs(homophily - 0.8) < 0.05, "citation-like: edge homophily " + std::to_string(homophily) + " near the requested 0.8");
  int tr = 0, va = 0, te = 0, overlap = 0;
  std::vector<int> per_class(5, 0);
  for (size_t i = 0; i < g.train.size(); ++i) { tr += g.train[i]; va += g.val[i]; te += g.test[i]; overlap += g.train[i] + g.val[i] + g.test[i] > 1; if (g.train[i]) ++per_class[static_cast<size_t>(g.y[i])]; }
  check(tr == 50 && va == 100 && te == 200 && overlap == 0 && std::all_of(per_class.begin(), per_class.end(), [](int c) { return c == 10; }), "citation-like: Planetoid split (10 train per class, 100 val, 200 test, disjoint)");
  bool binary = true;
  int words = 0;
  for (size_t i = 0; i < 100; ++i) { int w = 0; for (size_t f = 0; f < 100; ++f) { const float v = g.x[i * 100 + f]; binary = binary && (v == 0.0f || v == 1.0f); w += v == 1.0f; } words += w; }
  check(binary && words > 100 * 5 && words <= 100 * 10, "citation-like: sparse binary bag of words, at most words_per_node words per node");
  check(to_text(make_citation_like(o)) == to_text(g), "citation-like: deterministic in the seed");
  CitationLike o2 = o; o2.seed = 4;
  check(to_text(make_citation_like(o2)) != to_text(g), "citation-like: another seed gives another graph");
  CitationLike rn = o; rn.row_normalize = true;
  const GraphData gn = make_citation_like(rn);
  double worst = 0;
  for (size_t i = 0; i < 600; ++i) { double s = 0; for (size_t f = 0; f < 100; ++f) s += gn.x[i * 100 + f]; if (s > 0) worst = std::max(worst, std::fabs(s - 1.0)); }
  check(worst < 1e-5, "citation-like: row_normalize makes every non-empty row sum to 1");
  // the generator costs O(size): a quarter-million nodes must not take long
  CitationLike big; big.nodes = 250000; big.classes = 10; big.features = 64; big.avg_degree = 4; big.words_per_node = 8; big.val = 1000; big.test = 1000;
  const double t0 = now_s();
  const GraphData bg = make_citation_like(big);
  const double dt = now_s() - t0;
  check(bg.num_edges() == 2 * 500000 && dt < 20.0, "citation-like: 250000 nodes / 1M directed edges generated in " + std::to_string(dt) + " s");
  CitationLike bad = o; bad.classes = 1;
  CitationLike bad2 = o; bad2.features = 3;
  CitationLike bad3 = o; bad3.homophily = 1.5;
  check(throws_with([&] { make_citation_like(bad); }, "classes") && throws_with([&] { make_citation_like(bad2); }, "features") && throws_with([&] { make_citation_like(bad3); }, "homophily"), "citation-like: bad classes / features / homophily are errors");
  GraphData flagged = g;
  check(!ensure_split(flagged, 0.5, 0.2, 1), "ensure_split: a graph that already has a split is left alone");
  GraphData unflagged = g;
  std::fill(unflagged.train.begin(), unflagged.train.end(), 0); std::fill(unflagged.val.begin(), unflagged.val.end(), 0); std::fill(unflagged.test.begin(), unflagged.test.end(), 0);
  GraphData unflagged2 = unflagged;
  const bool did = ensure_split(unflagged, 0.5, 0.2, 9), did2 = ensure_split(unflagged2, 0.5, 0.2, 9);
  int a = 0, b = 0, c = 0;
  for (size_t i = 0; i < unflagged.train.size(); ++i) { a += unflagged.train[i]; b += unflagged.val[i]; c += unflagged.test[i]; }
  check(did && did2 && unflagged.train == unflagged2.train && a == 300 && b == 120 && c == 180, "ensure_split: seeded 50/20/30 split of the labelled nodes (" + std::to_string(a) + "/" + std::to_string(b) + "/" + std::to_string(c) + "), deterministic");
  GraphData tiny = g;
  std::fill(tiny.train.begin(), tiny.train.end(), 0); std::fill(tiny.val.begin(), tiny.val.end(), 0); std::fill(tiny.test.begin(), tiny.test.end(), 0);
  check(throws_with([&] { ensure_split(tiny, 0.9, 0.2, 1); }, "fractions") && throws_with([&] { ensure_split(tiny, 0.0, 0.2, 1); }, "fractions"), "ensure_split: fractions that leave no test nodes are errors");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_links() {
  // random undirected graph with both directions, duplicates and self loops
  const int64_t N = 80;
  Rng rng(5);
  std::vector<int32_t> src, dst;
  std::set<uint64_t> unique;
  for (int k = 0; k < 400; ++k) {
    const int32_t u = static_cast<int32_t>(rng.below(N)), v = static_cast<int32_t>(rng.below(N));
    src.push_back(u); dst.push_back(v);
    if (k % 3) { src.push_back(v); dst.push_back(u); }
    if (u != v) unique.insert(pair_key(N, u, v));
  }
  const LinkSplit s = split_links(N, src, dst, 0.1, 0.2, 0.0, 11);
  auto keys_of = [&](const std::vector<NodePair>& v) { std::vector<uint64_t> k; for (const auto& p : v) k.push_back(pair_key(N, p.first, p.second)); std::sort(k.begin(), k.end()); return k; };
  const std::vector<uint64_t> kv = keys_of(s.val_pos), kt = keys_of(s.test_pos), km = keys_of(s.msg_pos), ktr = keys_of(s.train_pos), kvn = keys_of(s.val_neg), ktn = keys_of(s.test_neg);
  auto disjoint = [](const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) { std::vector<uint64_t> i; std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(i)); return i.empty(); };
  std::vector<uint64_t> all;
  all.insert(all.end(), kv.begin(), kv.end()); all.insert(all.end(), kt.begin(), kt.end()); all.insert(all.end(), km.begin(), km.end());
  std::sort(all.begin(), all.end());
  check(std::equal(all.begin(), all.end(), unique.begin(), unique.end()) && all.size() == unique.size(), "link split: val + test + train pairs are exactly the distinct undirected pairs (duplicates, reverse edges and self loops folded), " + std::to_string(unique.size()) + " pairs");
  check(disjoint(kv, kt) && disjoint(kv, km) && disjoint(kt, km), "link split: val, test and message-passing pairs are pairwise disjoint (held-out edges never reach training)");
  check(km == ktr && s.known.size() == unique.size() && std::equal(s.known.begin(), s.known.end(), unique.begin()), "link split: without a disjoint share the loss uses the message-passing pairs; `known` lists every positive");
  const size_t M = unique.size();
  check(s.val_pos.size() == std::max<size_t>(1, static_cast<size_t>(0.1 * static_cast<double>(M))) && s.test_pos.size() == std::max<size_t>(1, static_cast<size_t>(0.2 * static_cast<double>(M))), "link split: val / test sizes follow the fractions");
  bool ordered = true;
  for (const auto* v : {&s.val_pos, &s.test_pos, &s.msg_pos, &s.val_neg, &s.test_neg}) for (const auto& p : *v) ordered = ordered && p.first < p.second;
  check(ordered, "link split: every pair is stored with u < v");
  check(s.val_neg.size() == s.val_pos.size() && s.test_neg.size() == s.test_pos.size() && disjoint(kvn, s.known) && disjoint(ktn, s.known) && disjoint(kvn, ktn) && std::adjacent_find(kvn.begin(), kvn.end()) == kvn.end() && std::adjacent_find(ktn.begin(), ktn.end()) == ktn.end(),
        "link split: as many fixed negatives as positives, distinct, not edges of the graph, val / test negatives disjoint");
  std::vector<int32_t> ms, md;
  pairs_to_edges(s.msg_pos, ms, md);
  std::set<uint64_t> msg_edges;
  for (size_t i = 0; i < ms.size(); ++i) msg_edges.insert(pair_key(N, ms[i], md[i]));
  bool leak = false;
  for (uint64_t k : kv) leak = leak || msg_edges.count(k);
  for (uint64_t k : kt) leak = leak || msg_edges.count(k);
  check(!leak && ms.size() == 2 * s.msg_pos.size() && ms[0] == s.msg_pos[0].first && md[0] == s.msg_pos[0].second && ms[1] == s.msg_pos[0].second, "pairs_to_edges: both directions of each message pair, no held-out pair among them");
  const LinkSplit same = split_links(N, src, dst, 0.1, 0.2, 0.0, 11), other = split_links(N, src, dst, 0.1, 0.2, 0.0, 12);
  check(same.val_pos == s.val_pos && same.test_neg == s.test_neg && same.msg_pos == s.msg_pos, "link split: deterministic in the seed");
  check(other.val_pos != s.val_pos && other.val_neg != s.val_neg, "link split: another seed gives another split");
  const LinkSplit dj = split_links(N, src, dst, 0.1, 0.2, 0.3, 11);
  const std::vector<uint64_t> kdm = keys_of(dj.msg_pos), kdt = keys_of(dj.train_pos);
  check(disjoint(kdm, kdt) && !dj.train_pos.empty() && dj.train_pos.size() == static_cast<size_t>(0.3 * static_cast<double>(dj.train_pos.size() + dj.msg_pos.size())) && dj.val_pos == s.val_pos,
        "link split: a disjoint share of the training edges supervises the loss but is removed from message passing (" + std::to_string(dj.train_pos.size()) + " supervision / " + std::to_string(dj.msg_pos.size()) + " message pairs)");

  // errors
  check(throws_with([&] { split_links(N, {0, 1, 2}, {1, 2, 3}, 0.1, 0.2, 0.0, 1); }, "too few"), "link split: a graph with 3 edges is refused");
  check(throws_with([&] { split_links(N, src, dst, 0.6, 0.5, 0.0, 1); }, "fractions") && throws_with([&] { split_links(N, src, dst, 0.1, 0.2, 1.0, 1); }, "disjoint"), "link split: bad fractions are errors");
  check(throws_with([&] { split_links(N, {0, 99}, {1, 1}, 0.1, 0.2, 0.0, 1); }, "outside") || throws_with([&] { split_links(N, {0, 99}, {1, 1}, 0.1, 0.2, 0.0, 1); }, "edge"), "link split: an edge id outside [0, N) is an error");
  std::vector<int32_t> ks, kd;
  for (int32_t u = 0; u < 7; ++u) for (int32_t v = u + 1; v < 7; ++v) { ks.push_back(u); kd.push_back(v); }
  check(throws_with([&] { split_links(7, ks, kd, 0.1, 0.2, 0.0, 1); }, "pairs without an edge"), "link split: a complete graph has no negatives -> readable error, not a hang");
  // negatives of a nearly complete graph are exactly the missing pairs
  std::vector<uint64_t> known;
  std::set<uint64_t> missing;
  for (int32_t u = 0; u < 10; ++u) for (int32_t v = u + 1; v < 10; ++v) { const uint64_t k = pair_key(10, u, v); if ((u * 7 + v * 3) % 9 == 0) missing.insert(k); else known.push_back(k); }
  std::sort(known.begin(), known.end());
  Rng nr(1);
  const std::vector<NodePair> got = sample_negatives(10, known, {}, missing.size(), nr);
  std::set<uint64_t> got_keys;
  for (const auto& p : got) got_keys.insert(pair_key(10, p.first, p.second));
  check(got_keys == missing && got.size() == missing.size(), "sample_negatives: asking for every non-edge of a dense graph returns exactly those " + std::to_string(missing.size()) + " pairs");
  check(throws_with([&] { Rng r(1); sample_negatives(10, known, {}, missing.size() + 1, r); }, "only"), "sample_negatives: more negatives than non-edges is an error");
  check(pair_key(10, 3, 7) == pair_key(10, 7, 3) && pair_key(10, 3, 7) != pair_key(10, 3, 8), "pair_key is symmetric");
  // sparse huge graph: rejection sampling must be quick and never produce an edge
  Rng big(2);
  std::vector<uint64_t> sparse_known;
  for (int k = 0; k < 1000; ++k) sparse_known.push_back(pair_key(1 << 20, static_cast<int32_t>(big.below(1 << 20)), static_cast<int32_t>(big.below(1 << 20))));
  std::sort(sparse_known.begin(), sparse_known.end());
  const double t0 = now_s();
  const std::vector<NodePair> neg = sample_negatives(1 << 20, sparse_known, {}, 50000, big);
  std::set<uint64_t> neg_keys;
  bool clean = true;
  for (const auto& p : neg) { const uint64_t k = pair_key(1 << 20, p.first, p.second); clean = clean && p.first < p.second && !std::binary_search(sparse_known.begin(), sparse_known.end(), k); neg_keys.insert(k); }
  check(clean && neg_keys.size() == 50000 && now_s() - t0 < 5.0, "sample_negatives: 50000 distinct non-edges of a million-node graph in " + std::to_string(now_s() - t0) + " s");
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_batching() {
  CyclesTrees o;
  o.graphs = 20; o.min_nodes = 5; o.max_nodes = 9; o.seed = 4;
  const GraphSet s = make_cycles_vs_trees(o);
  std::vector<int64_t> ns, ms;
  for (const SmallGraph& g : s.graphs) { ns.push_back(g.n); ms.push_back(static_cast<int64_t>(g.src.size())); }
  std::sort(ns.rbegin(), ns.rend());
  std::vector<int64_t> ms_gcn;
  for (const SmallGraph& g : s.graphs) ms_gcn.push_back(static_cast<int64_t>(g.src.size()) + g.n);
  std::sort(ms_gcn.rbegin(), ms_gcn.rend());
  std::sort(ms.rbegin(), ms.rend());
  const BatchPlan pg = plan_batches(s, Kind::Gcn, 4), ps = plan_batches(s, Kind::Sage, 4), pall = plan_batches(s, Kind::Gcn, 1000);
  check(pg.graphs == 4 && pg.node_cap == ns[0] + ns[1] + ns[2] + ns[3] && pg.edge_cap == ms_gcn[0] + ms_gcn[1] + ms_gcn[2] + ms_gcn[3], "plan_batches: capacity = the four largest graphs (nodes; edges + self loops for GCN)");
  check(ps.edge_cap == ms[0] + ms[1] + ms[2] + ms[3] && pall.graphs == 20, "plan_batches: SAGE needs no self-loop room; a batch larger than the set is clamped to the set");
  GnnConfig cfg;
  cfg.kind = Kind::Gcn; cfg.task = Task::Graph;
  const std::vector<int32_t> ids = {3, 17, 0, 9};
  const GraphBatch b = assemble_batch(s, ids, cfg, pg);
  bool ok = b.x.shape() == std::vector<int64_t>{pg.node_cap, 2} && b.labels.numel() == 4 && b.ids == ids;
  int64_t offset = 0;
  std::vector<int32_t> es, ed;
  for (size_t k = 0; k < ids.size(); ++k) {
    const SmallGraph& g = s.graphs[static_cast<size_t>(ids[k])];
    for (size_t i = 0; i < g.x.size(); ++i) ok = ok && b.x[static_cast<size_t>(offset * 2) + i] == g.x[i];
    for (int64_t i = 0; i < g.n; ++i) ok = ok && b.graph_of_node[static_cast<size_t>(offset + i)] == static_cast<int32_t>(k);
    ok = ok && b.labels[k] == static_cast<float>(g.label);
    for (size_t e = 0; e < g.src.size(); ++e) { es.push_back(static_cast<int32_t>(g.src[e] + offset)); ed.push_back(static_cast<int32_t>(g.dst[e] + offset)); }
    offset += g.n;
  }
  for (int64_t i = offset * 2; i < b.x.numel(); ++i) ok = ok && b.x[static_cast<size_t>(i)] == 0.0f;
  check(ok && static_cast<int64_t>(b.graph_of_node.size()) == offset, "assemble_batch: features and graph ids at the right offsets, zero padding rows");
  const EdgeList want = model_edges(cfg, pg.node_cap, es, ed);
  check(b.edges.src == want.src && b.edges.dst == want.dst && b.edges.weight == want.weight && b.edges.size() <= pg.edge_cap, "assemble_batch: the batch's edge list is the model edge list (GCN norm, self loops) of the offset graphs");
  // GCN adds a self loop to every row, padding rows included; those (beyond the real nodes) must be loops and nothing else
  bool inside = true;
  const size_t real = b.graph_of_node.size();
  for (size_t e = 0; e < b.edges.src.size(); ++e) {
    const size_t u = static_cast<size_t>(b.edges.src[e]), v = static_cast<size_t>(b.edges.dst[e]);
    if (u >= real || v >= real) inside = inside && u == v;
    else inside = inside && b.graph_of_node[u] == b.graph_of_node[v];
  }
  check(inside, "assemble_batch: no edge connects two graphs of the batch (padding rows only carry their own self loop)");
  const GraphBatch half = assemble_batch(s, {1, 2}, cfg, pg);
  check(half.labels.numel() == 4 && half.labels[2] == -1.0f && half.labels[3] == -1.0f, "assemble_batch: a short batch pads the label vector with -1");
  check(throws_with([&] { assemble_batch(s, {0, 1, 2, 3, 4}, cfg, pg); }, "capacity") && throws_with([&] { assemble_batch(s, {0, 99}, cfg, pg); }, "outside the set") && throws_with([&] { assemble_batch(s, {-1}, cfg, pg); }, "outside the set"), "assemble_batch: too many graphs / a bad graph id are errors");
  check(throws_with([&] { plan_batches(s, Kind::Gcn, 0); }, "batch size") && throws_with([&] { plan_batches(GraphSet{}, Kind::Gcn, 4); }, "empty"), "plan_batches: batch size 0 / an empty set are errors");

  // The node-largest graphs and the edge-largest graphs of a set need not be the same: a big graph without edges next to small dense
  // ones. Every possible batch (one, two or three graphs, every combination) must fit the capacity the plan reports; the self loops
  // of GCN / GAT are added for ALL node_cap rows, padding rows included, so the plan owes node_cap entries for them.
  GraphSet odd;
  odd.features = 1; odd.classes = 2;
  auto add_graph = [&](int64_t n, const std::vector<std::pair<int, int>>& edges) {
    SmallGraph g;
    g.n = n; g.x.assign(static_cast<size_t>(n), 1.0f); g.label = static_cast<int32_t>(odd.graphs.size() % 2); g.split = Split::Train;
    for (const auto& e : edges) { g.src.push_back(e.first); g.dst.push_back(e.second); }
    odd.graphs.push_back(std::move(g));
  };
  add_graph(10, {});
  add_graph(2, {{0, 1}, {0, 1}, {0, 1}, {1, 0}, {1, 0}, {1, 0}});
  add_graph(3, {{0, 1}, {1, 2}});
  add_graph(1, {});
  odd.validate();
  for (Kind kind : {Kind::Gcn, Kind::Sage, Kind::Gat}) {
    int tried = 0, failed = 0;
    for (int64_t batch = 1; batch <= 3; ++batch) {
      const BatchPlan plan = plan_batches(odd, kind, batch);
      GnnConfig c;
      c.kind = kind; c.task = Task::Graph;
      for (int mask = 1; mask < 16; ++mask) {
        std::vector<int32_t> ids;
        for (int k = 0; k < 4; ++k) if (mask >> k & 1) ids.push_back(k);
        if (static_cast<int64_t>(ids.size()) > batch) continue;
        ++tried;
        try { (void)assemble_batch(odd, ids, c, plan); } catch (const std::runtime_error&) { ++failed; }
      }
    }
    check(failed == 0 && tried == 4 + 10 + 14, std::string("plan_batches (") + kind_name(kind) + "): every combination of up to 3 graphs of a set whose biggest graph has no edges fits the planned capacity (" + std::to_string(tried) + " batches)");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fuzz: random mutations of valid files. The loaders may accept or reject, but only with std::runtime_error, and an accepted
// graph must be internally consistent and survive the text round trip.
static std::string mutate(const std::string& base, Rng& rng) {
  static const char* tokens[] = {"-1", "99999999999999999999", "nan", "inf", "1e999", "-0", "4294967296", "2147483648", "16777217", "16777216", "65537", "0", "#", "\n", "\n\n", "e 0 0\n", "g 0 train 1 0\n", "x", "n", " ", "\t", "\r", "e 1 1 1\n", "n 0 0 train\n",
                                 "nodes 16777216 features 65536 classes 1048576\n", "- ", "val", "none", "0x10", "1e-45", "3.4e38", "+1", "1.5", "\xff", "\xc3\x28"};
  const size_t nt = sizeof tokens / sizeof tokens[0];
  std::string s = base;
  const int rounds = 1 + static_cast<int>(rng.below(4));
  for (int r = 0; r < rounds; ++r) {
    if (s.empty()) s = "x";
    switch (rng.below(8)) {
      case 0: s[rng.below(s.size())] = static_cast<char>(rng.below(256)); break;
      case 1: { const size_t a = rng.below(s.size()), n = 1 + rng.below(std::min<size_t>(64, s.size() - a)); s.erase(a, n); break; }
      case 2: s.insert(rng.below(s.size() + 1), tokens[rng.below(nt)]); break;
      case 3: s.resize(rng.below(s.size() + 1)); break;
      case 4: {  // duplicate a line
        const size_t a = rng.below(s.size()), b = s.find('\n', a);
        const size_t from = s.rfind('\n', a) == std::string::npos ? 0 : s.rfind('\n', a) + 1;
        if (b != std::string::npos) s.insert(from, s.substr(from, b + 1 - from));
        break;
      }
      case 5: {  // replace a whole token by a dangerous one
        const size_t a = rng.below(s.size());
        size_t b = a, e = a;
        while (b > 0 && s[b - 1] != ' ' && s[b - 1] != '\n') --b;
        while (e < s.size() && s[e] != ' ' && s[e] != '\n') ++e;
        s.replace(b, e - b, tokens[rng.below(nt)]);
        break;
      }
      case 6: {  // swap two lines
        std::vector<std::string> lines;
        std::istringstream in(s);
        for (std::string l; std::getline(in, l);) lines.push_back(l);
        if (lines.size() > 1) { std::swap(lines[rng.below(lines.size())], lines[rng.below(lines.size())]); s.clear(); for (const auto& l : lines) s += l + "\n"; }
        break;
      }
      default: { const size_t a = rng.below(s.size() + 1); s.insert(a, s.substr(rng.below(s.size()), 1 + rng.below(40))); break; }
    }
  }
  return s;
}

template <class Parse, class Roundtrip>
static void fuzz_loader(const char* what, const std::vector<std::string>& bases, int iterations, Parse parse, Roundtrip roundtrip) {
  Rng rng(0xF00D);
  int ok = 0, rejected = 0, bad_exception = 0, inconsistent = 0;
  std::string first_bad;
  const double t0 = now_s();
  for (int it = 0; it < iterations; ++it) {
    std::string text;
    if (it % 10 == 9) {  // pure binary garbage
      text.resize(rng.below(300));
      for (char& c : text) c = static_cast<char>(rng.below(256));
    } else {
      text = mutate(bases[rng.below(bases.size())], rng);
    }
    try {
      parse(text);
      ++ok;
      if (!roundtrip(text)) { ++inconsistent; if (first_bad.empty()) first_bad = "round trip"; }
    } catch (const std::runtime_error&) {
      ++rejected;
    } catch (const std::exception& e) {
      ++bad_exception;
      if (first_bad.empty()) first_bad = e.what();
    } catch (...) {
      ++bad_exception;
    }
  }
  char msg[300];
  std::snprintf(msg, sizeof msg, "fuzz %s: %d mutations -> %d accepted, %d rejected with std::runtime_error, %d other exceptions, %d inconsistent in %.1f s%s%s", what, iterations, ok, rejected, bad_exception, inconsistent, now_s() - t0,
                first_bad.empty() ? "" : " first: ", first_bad.c_str());
  check(bad_exception == 0 && inconsistent == 0 && rejected > iterations / 10 && ok > 0, msg);
}

static void test_fuzz() {
  PlantedPartition pp;
  pp.classes = 3; pp.nodes_per_class = 8; pp.features = 3; pp.seed = 2;
  GraphData g = make_planted_partition(pp);
  const std::string graph_text = to_text(g);
  CyclesTrees ct;
  ct.graphs = 6; ct.min_nodes = 3; ct.max_nodes = 5; ct.seed = 1;
  const std::string set_text = to_text(make_cycles_vs_trees(ct));
  const std::string tiny_graph = "aic-graph 1\nnodes 2 features 1 classes 2\nn 0 0 train 1.5\nn 1 - none -2\ne 0 1\ne 1 0\n";
  const std::string tiny_set = "aic-graphset 1\nfeatures 1 classes 2\ng 1 test 2 2\nx 0.5\nx -1\ne 0 1\ne 1 0\ng - none 1 0\nx 3\n";
  fuzz_loader("parse_graph", {graph_text, tiny_graph}, 60000,
              [](const std::string& t) { parse_graph(t); },
              [](const std::string& t) {
                const GraphData d = parse_graph(t);
                try { d.validate(); } catch (...) { return false; }  // an accepted graph must be consistent
                const std::string again = to_text(d);
                return to_text(parse_graph(again)) == again;
              });
  fuzz_loader("parse_graphset", {set_text, tiny_set}, 60000,
              [](const std::string& t) { parse_graphset(t); },
              [](const std::string& t) {
                const GraphSet d = parse_graphset(t);
                try { d.validate(); } catch (...) { return false; }
                const std::string again = to_text(d);
                return to_text(parse_graphset(again)) == again;
              });

  // headers that claim huge sizes with no data behind them must not allocate in proportion to the claim
  const double before = hwm_mb();
  bool all_rejected = true;
  for (const char* t : {"aic-graph 1\nnodes 16777216 features 65536 classes 1048576\n", "aic-graph 1\nnodes 16777216 features 65536 classes 1048576\nn 0 0 train 1\n",
                        "aic-graph 1\nnodes 16777216 features 1 classes 2\ne 0 1\n"})
    all_rejected = all_rejected && throws_with([&] { parse_graph(t); }, "graph");
  for (const char* t : {"aic-graphset 1\nfeatures 65536 classes 1048576\ng 0 train 16777216 16777216\n", "aic-graphset 1\nfeatures 65536 classes 2\ng 0 train 16777216 0\nx 1\n",
                        "aic-graphset 1\nfeatures 2 classes 2\ng 0 train 1 16777216\nx 1 1\ne 0 0\n"})
    all_rejected = all_rejected && throws_with([&] { parse_graphset(t); }, "graphset");
  const double after = hwm_mb();
  check(all_rejected && (before == 0 || after - before < 64), "loaders: headers claiming 2^24 nodes x 2^16 features are rejected without allocating (VmHWM " + std::to_string(before) + " -> " + std::to_string(after) + " MB)");
  check(throws_with([] { load_graph("/nonexistent/g.txt"); }, "cannot open") && throws_with([] { load_graph("/"); }, "graph") && throws_with([] { load_graphset("/"); }, "graph"), "loaders: missing file / a directory are errors");

  // very long lines and many tokens: linear time, a clean error
  const double t0 = now_s();
  std::string long_line = "aic-graphset 1\nfeatures 2 classes 2\ng 0 train 1 0\nx";
  for (int i = 0; i < 400000; ++i) long_line += " 1";
  const bool long_ok = throws_with([&] { parse_graphset(long_line); }, "exactly F");
  std::string digits = "aic-graph 1\nnodes " + std::string(5000000, '9') + " features 1 classes 1\n";
  const bool digits_ok = throws_with([&] { parse_graph(digits); }, "graph");
  std::string many_edges = "aic-graph 1\nnodes 3 features 1 classes 2\nn 0 0 train 1\nn 1 1 val 1\nn 2 - none 1\n";
  for (int i = 0; i < 200000; ++i) many_edges += "e 0 1\n";
  const bool edges_ok = parse_graph(many_edges).num_edges() == 200000;
  check(long_ok && digits_ok && edges_ok && now_s() - t0 < 10.0, "loaders: a 400000-token line, a 5 MB number and 200000 edge lines are handled in linear time (" + std::to_string(now_s() - t0) + " s)");
}

int main() {
  try {
    test_metrics();
    test_graphset();
    test_citation_like();
    test_links();
    test_batching();
    test_fuzz();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
