// nn/gnn on the CPU executor: GCNConv / SAGEConv / GATConv, pooling, the link decoders and whole models against the PyTorch
// goldens of tests/data/gnn (forward values and every parameter gradient), host-side edge lists against torch_geometric's
// gcn_norm / remove_self_loops semantics, dropout masks, parameter names / init / persistence, error paths and bit-exact determinism.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <iterator>
#include <string>

#include <unistd.h>

#include "nn/gnn.h"
#include "tests/gnn_golden.h"
#include "tests/gradcheck.h"

using namespace aic;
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

// ---------------------------------------------------------------------------------------------------------------------
static void test_goldens() {
  const std::vector<GnnCase> cases = load_gnn_golden();
  std::map<std::string, double> per_op;
  std::map<std::string, int> count;
  int bad = 0, host_bad = 0;
  double worst = 0;
  for (const GnnCase& c : cases) {
    GnnRun r = build_gnn_case(c);
    GnnCpuRunner run(r.g, r.loss, r.keep);
    std::string label;
    const double e = evaluate_gnn_case(c, r, run, &label);
    const std::string group = c.op == "model" ? "model_" + c.task : c.op;
    per_op[group] = std::max(per_op[group], e);
    ++count[group];
    worst = std::max(worst, e);
    if (std::getenv("AIC_VERBOSE")) std::printf("     %-36s worst rel err %.2e (%s)\n", c.name.c_str(), e, label.c_str());
    if (r.host_errors) { ++host_bad; std::printf("FAIL host edge list of %s: %s\n", c.name.c_str(), r.host_what.c_str()); ++g_failures; }
    if (!(e < 2e-4)) { ++bad; std::printf("FAIL golden %-36s %.2e at %s\n", c.name.c_str(), e, label.c_str()); ++g_failures; }
  }
  for (auto& [op, e] : per_op) std::printf("     %-12s %2d cases, worst relative error vs PyTorch %.2e\n", op.c_str(), count[op], e);
  char msg[200];
  std::snprintf(msg, sizeof msg, "CPU: %zu PyTorch golden cases (layers, pooling, link decoders, models incl. dropout masks): worst %.2e (limit 2e-4)", cases.size(), worst);
  check(bad == 0 && host_bad == 0 && cases.size() >= 50, msg);
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_edge_lists() {
  // gcn_norm by hand: 3 nodes, edges 0->1, 1->2, 2->2 (self loop in the data), 0->1 (duplicate)
  const std::vector<int32_t> src = {0, 1, 2, 0}, dst = {1, 2, 2, 1};
  const EdgeList e = gcn_edges(3, src, dst);
  // the data self loop 2->2 is replaced by one loop per node (weight 1); in-degrees: node0: 1, node1: 2 + 1, node2: 1 + 1
  const std::vector<int32_t> es = {0, 1, 0, 0, 1, 2}, ed = {1, 2, 1, 0, 1, 2};
  bool ok = e.src == es && e.dst == ed && e.weight.size() == 6;
  const double d0 = 1, d1 = 3, d2 = 2;
  const double want[] = {1 / std::sqrt(d0 * d1), 1 / std::sqrt(d1 * d2), 1 / std::sqrt(d0 * d1), 1 / d0, 1 / d1, 1 / d2};
  for (int i = 0; i < 6; ++i) ok = ok && std::fabs(e.weight[static_cast<size_t>(i)] - want[i]) < 1e-6;
  check(ok, "gcn_edges: data self loop replaced by one loop per node, duplicates keep their multiplicity, deg^-1/2 weights");
  {  // improved: loops of nodes WITHOUT a data self loop weigh 2, the data self loop of node 2 keeps its own weight 1
     // (the documented A + 2I; torch_geometric 2.3 - 2.8 does this only for weighted edges, see the version note in nn/gnn.h)
    const EdgeList imp = gcn_edges(3, src, dst, nullptr, true);
    const double deg[3] = {2.0, 4.0, 2.0};  // node 0: loop 2; node 1: two edges 0->1 + loop 2; node 2: edge 1->2 + data loop 1
    const double w[6] = {1 / std::sqrt(deg[0] * deg[1]), 1 / std::sqrt(deg[1] * deg[2]), 1 / std::sqrt(deg[0] * deg[1]), 2 / deg[0], 2 / deg[1], 1 / deg[2]};
    bool iok = imp.src == es && imp.dst == ed;
    for (int i = 0; i < 6; ++i) iok = iok && std::fabs(imp.weight[static_cast<size_t>(i)] - w[i]) < 1e-6;
    check(iok, "gcn_edges: improved = true gives fresh loops weight 2 and keeps the weight of a self loop present in the data");
  }
  {  // an isolated node without self loops (add_self_loops = false) has degree 0: weight 0 instead of inf / NaN
    const EdgeList z = gcn_edges(3, {0}, {1}, nullptr, false, false);
    bool fin = true;
    for (float w : z.weight) fin = fin && std::isfinite(w);
    check(fin && z.src.size() == 1, "gcn_edges: degree 0 nodes never produce inf / NaN weights");
  }
  const EdgeList s = sage_edges(3, src, dst, true);
  check(s.src == src && std::fabs(s.weight[0] - 0.5f) < 1e-7 && std::fabs(s.weight[1] - 0.5f) < 1e-7 && std::fabs(s.weight[2] - 0.5f) < 1e-7 && std::fabs(s.weight[3] - 0.5f) < 1e-7,
        "sage_edges: mean weights 1 / in-degree, edges untouched (self loop stays an ordinary edge)");
  const EdgeList gt = gat_edges(3, src, dst);
  check(gt.src.size() == 6 && gt.src[3] == 0 && gt.dst[3] == 0 && gt.src[5] == 2 && gt.dst[5] == 2, "gat_edges: data self loops removed, one loop per node appended");
  check(edge_capacity(Kind::Gcn, 3, 4) == 7 && edge_capacity(Kind::Sage, 3, 4) == 4 && edge_capacity(Kind::Sage, 3, 0) == 1 && edge_capacity(Kind::Gat, 1, 0) == 1,
        "edge_capacity: edges + nodes (self loops), at least 1");
}

static void test_errors() {
  check(throws_with([] { gcn_edges(3, {0, 3}, {1, 1}); }, "edge 1 (3 -> 1)"), "error: edge endpoint >= N is named in the message");
  check(throws_with([] { sage_edges(3, {0, -1}, {1, 1}, true); }, "edge 1 (-1 -> 1)"), "error: negative edge endpoint rejected (padding is added by the program, not accepted from data)");
  check(throws_with([] { gat_edges(3, {0, 1}, {1}); }, "differ in length"), "error: src / dst of different length");
  {
    const std::vector<float> neg = {-1.0f};
    check(throws_with([&] { gcn_edges(3, {0}, {1}, &neg); }, "finite and >= 0"), "error: negative edge weight rejected");
    const std::vector<float> two = {1.0f, 1.0f};
    check(throws_with([&] { gcn_edges(3, {0}, {1}, &two); }, "2 entries for 1 edges"), "error: edge weight count mismatch");
  }
  {
    Graph g;
    const int64_t N = 5;
    const EdgeInputs ei = edge_inputs(g, N, 4, true);
    const GcnLayer p = gcn_params(g, "c", 3, 2);
    const int x_bad = g.input({N, 4}, "x");  // 4 features, the layer wants 3
    check(throws_with([&] { gcn_conv(g, x_bad, p, ei); }, "gcn_conv: x must be [5,3], got [5,4]"), "error: feature dimension mismatch names both shapes");
    const int x_rows = g.input({N + 1, 3}, "x2");
    check(throws_with([&] { gcn_conv(g, x_rows, p, ei); }, "x must be [5,3]"), "error: wrong node count");
    const EdgeInputs unweighted = edge_inputs(g, N, 4, false, "u");
    const int x = g.input({N, 3}, "x3");
    check(throws_with([&] { gcn_conv(g, x, p, unweighted); }, "weight Input"), "error: GCN without the weight Input");
    const SageLayer sp = sage_params(g, "s", 3, 2);
    check(throws_with([&] { sage_conv(g, x, sp, unweighted); }, "mean aggregation needs the weight"), "error: SAGE mean without the weight Input");
    EdgeList big;
    big.src.assign(5, 0); big.dst.assign(5, 1);
    check(throws_with([&] { edge_bindings(ei, big); }, "5 entries but the program was built for 4"), "error: more edges than the capacity");
    EdgeList oob;
    oob.src = {0}; oob.dst = {9};
    check(throws_with([&] { edge_bindings(ei, oob); }, "outside the node range"), "error: edge binding with an endpoint outside the nodes");
    const PoolInputs pi = pool_inputs(g, N, 2, true);
    check(throws_with([&] { pool_bindings(pi, {0, 1, 2}); }, "graph 2 outside [0, 2)"), "error: node assigned to a graph that does not exist");
    check(throws_with([&] { edge_inputs(g, 0, 4, true); }, "node count must be in [1"), "error: zero nodes");
    check(throws_with([&] { edge_inputs(g, N, 0, true); }, "edge capacity must be in [1"), "error: zero edge capacity (tensor ops reject empty dims)");
  }
  {  // build_model validation
    GnnConfig c;
    c.nodes = 5; c.edge_cap = 7; c.in_dim = 3; c.out_dim = 2;
    GnnConfig bad = c; bad.layers = 0;
    check(throws_with([&] { build_model(bad, false); }, "layers must be in [1, 32]"), "error: zero layers");
    bad = c; bad.in_dim = 0;
    check(throws_with([&] { build_model(bad, false); }, "in_dim must be in [1"), "error: zero input features");
    bad = c; bad.dropout = 1.0f;
    check(throws_with([&] { build_model(bad, true); }, "dropout rates"), "error: dropout rate 1");
    bad = c; bad.task = Task::Graph;
    check(throws_with([&] { build_model(bad, false); }, "graphs must be in [1"), "error: graph task without graphs");
    bad = c; bad.task = Task::Link;
    check(throws_with([&] { build_model(bad, false); }, "pairs must be in [1"), "error: link task without pairs");
    bad = c; bad.nodes = (int64_t{1} << 24) + 1;
    check(throws_with([&] { build_model(bad, false); }, "nodes must be in [1, 2^24]"), "error: more than 2^24 nodes");
    check(throws_with([] { parse_kind("gin"); }, "unknown GNN model"), "error: unknown model name");
    check(throws_with([] { parse_task("regress"); }, "unknown task"), "error: unknown task name");
    check(throws_with([] { parse_pool("median"); }, "unknown pooling"), "error: unknown pooling name");
  }
  {  // executor-level validation: ids out of range are rejected by set_input
    GnnConfig c;
    c.nodes = 5; c.edge_cap = 12; c.in_dim = 3; c.out_dim = 2;
    GnnModel m = build_model(c, false);
    Executor ex(compile(m.g, m.loss, {m.out}));
    Tensor bad({12}, 0.0f);
    bad[3] = 5.0f;
    check(throws_with([&] { ex.set_input(m.edges.src, bad); }, "out of range [0, 5)"), "error: executor rejects an edge id >= N before it reaches a kernel");
    bad[3] = 1.5f;
    check(throws_with([&] { ex.set_input(m.edges.dst, bad); }, "not an integer"), "error: executor rejects a fractional edge id");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_dropout_masks() {
  const Tensor a = make_dropout_mask({200, 50}, 0.3f, 7), b = make_dropout_mask({200, 50}, 0.3f, 7), c = make_dropout_mask({200, 50}, 0.3f, 8);
  size_t kept = 0, zeros = 0;
  bool values_ok = true;
  for (size_t i = 0; i < a.numel(); ++i) {
    if (a[i] == 0.0f) ++zeros;
    else { ++kept; values_ok = values_ok && std::fabs(a[i] - 1.0f / 0.7f) < 1e-6; }
  }
  const double frac = static_cast<double>(zeros) / static_cast<double>(a.numel());
  check(values_ok && std::fabs(frac - 0.3) < 0.02, "dropout mask: entries are 0 or 1/(1-p), about p of them dropped (" + std::to_string(frac) + ")");
  check(std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) == 0 && std::memcmp(a.data(), c.data(), a.numel() * sizeof(float)) != 0, "dropout mask: deterministic in the seed, different for another seed");
  const Tensor one = make_dropout_mask({4, 4}, 0.0f, 1);
  bool ones = true;
  for (size_t i = 0; i < one.numel(); ++i) ones = ones && one[i] == 1.0f;
  check(ones && throws_with([] { make_dropout_mask({2}, 1.0f, 1); }, "[0, 1)"), "dropout mask: rate 0 is the identity, rate 1 is rejected");
}

static void test_init_and_persistence() {
  for (Kind k : {Kind::Gcn, Kind::Sage, Kind::Gat}) {
    GnnConfig c;
    c.kind = k; c.task = Task::Graph; c.nodes = 20; c.edge_cap = 60; c.in_dim = 7; c.hidden = 6; c.heads = 3; c.out_dim = 4; c.graphs = 3; c.pool = Pool::MeanMax;
    const GnnModel m = build_model(c, false);
    const auto w1 = init_weights(m, 5), w2 = init_weights(m, 5), w3 = init_weights(m, 6);
    bool same = w1.size() == m.param_names.size(), diff = false, shapes = true, finite = true, zero_bias = true;
    for (size_t i = 0; i < w1.size(); ++i) {
      same = same && w1[i].first == m.param_names[i] && std::memcmp(w1[i].second.data(), w2[i].second.data(), w1[i].second.numel() * 4) == 0;
      diff = diff || std::memcmp(w1[i].second.data(), w3[i].second.data(), w1[i].second.numel() * 4) != 0;
      shapes = shapes && w1[i].second.shape() == m.g.node(m.params.at(w1[i].first)).shape;
      for (size_t j = 0; j < w1[i].second.numel(); ++j) finite = finite && std::isfinite(w1[i].second[j]);
      if (k != Kind::Sage && w1[i].first.find("convs.") == 0 && w1[i].first.find(".bias") != std::string::npos)
        for (size_t j = 0; j < w1[i].second.numel(); ++j) zero_bias = zero_bias && w1[i].second[j] == 0.0f;
    }
    check(same && diff && shapes && finite && zero_bias, std::string("init_weights(") + kind_name(k) + "): deterministic in the seed, right shapes, finite, conv biases zero");
    // glorot bound check on the first linear map
    const Tensor& W = w1[0].second;
    const double bound = k == Kind::Sage ? 1.0 / std::sqrt(7.0) : std::sqrt(6.0 / static_cast<double>(W.dim(0) + W.dim(1)));
    double mx = 0;
    for (size_t j = 0; j < W.numel(); ++j) mx = std::max<double>(mx, std::fabs(W[j]));
    check(mx <= bound * (1 + 1e-6) && mx > 0.5 * bound, std::string("init_weights(") + kind_name(k) + "): first weight within the torch_geometric init bound (max " + std::to_string(mx) + " <= " + std::to_string(bound) + ")");
  }
  {  // names follow torch_geometric
    GnnConfig c;
    c.kind = Kind::Gat; c.nodes = 5; c.edge_cap = 10; c.in_dim = 3; c.out_dim = 2;
    const GnnModel m = build_model(c, false);
    const std::vector<std::string> want = {"convs.0.lin.weight", "convs.0.att_src", "convs.0.att_dst", "convs.0.bias", "convs.1.lin.weight", "convs.1.att_src", "convs.1.att_dst", "convs.1.bias"};
    check(m.param_names == want, "GAT parameter names are convs.<l>.lin.weight / att_src / att_dst / bias (torch_geometric state_dict keys)");
    c.kind = Kind::Sage;
    const GnnModel s = build_model(c, false);
    check(s.param_names == std::vector<std::string>({"convs.0.lin_l.weight", "convs.0.lin_l.bias", "convs.0.lin_r.weight", "convs.1.lin_l.weight", "convs.1.lin_l.bias", "convs.1.lin_r.weight"}),
          "SAGE parameter names are convs.<l>.lin_l.weight / lin_l.bias / lin_r.weight");
  }
  {  // save / load round trip and config validation
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / ("aic_gnn_test_" + std::to_string(::getpid()))).string();
    GnnConfig c;
    c.kind = Kind::Gat; c.task = Task::Link; c.nodes = 9; c.edge_cap = 30; c.in_dim = 5; c.hidden = 4; c.heads = 2; c.out_heads = 2; c.out_dim = 6; c.pairs = 4;
    c.decoder = Decoder::Mlp; c.decoder_hidden = 7; c.pool = Pool::Max; c.negative_slope = 0.15f; c.sage_max = true; c.gcn_improved = true; c.gat_self_loops = false;
    const GnnModel m = build_model(c, false);
    const auto w = init_weights(m, 3);
    save_gnn(dir, c, w);
    const GnnConfig r = load_gnn_config(dir);
    check(r.kind == c.kind && r.task == c.task && r.in_dim == 5 && r.hidden == 4 && r.heads == 2 && r.out_heads == 2 && r.out_dim == 6 && r.decoder == Decoder::Mlp &&
              r.decoder_hidden == 7 && r.pool == Pool::Max && std::fabs(r.negative_slope - 0.15f) < 1e-6 && r.sage_max && r.gcn_improved && !r.gat_self_loops,
          "save_gnn / load_gnn_config round-trip the architecture");
    const auto back = load_gnn_weights(dir);
    bool eq = back.size() == w.size();
    for (auto& [name, t] : w) eq = eq && back.count(name) && std::memcmp(back.at(name).data(), t.data(), t.numel() * 4) == 0;
    check(eq, "save_gnn / load_gnn_weights round-trip every tensor bit-exactly");
    // corrupt configs: never crash, always a readable error
    std::string text;
    { std::ifstream f(dir + "/gnn_config.json"); text.assign(std::istreambuf_iterator<char>(f), {}); }
    int rejected = 0, accepted = 0, total = 0;
    for (size_t pos = 0; pos < text.size(); pos += 3) {
      for (char repl : {'x', '9', '"', '{', '-'}) {
        std::string mut = text;
        mut[pos] = repl;
        { std::ofstream f(dir + "/gnn_config.json"); f << mut; }
        ++total;
        try { load_gnn_config(dir); ++accepted; } catch (const std::runtime_error&) { ++rejected; }
      }
    }
    { std::ofstream f(dir + "/gnn_config.json"); f << text.substr(0, text.size() / 2); }
    bool trunc_rejected = false;
    try { load_gnn_config(dir); } catch (const std::runtime_error&) { trunc_rejected = true; }
    check(rejected > 0 && trunc_rejected && accepted + rejected == total, "load_gnn_config: " + std::to_string(total) + " byte-mutated and a truncated config -> " + std::to_string(rejected) + " clean errors, no crash");
    // the weights file: random byte mutations (header length, JSON header, offsets, payload) and truncations; only
    // std::runtime_error is allowed out, and a file that still loads must give tensors of finite sizes
    {
      std::string blob;
      { std::ifstream f(dir + "/gnn_model.safetensors", std::ios::binary); blob.assign(std::istreambuf_iterator<char>(f), {}); }
      Rng rng(99);
      int loaded = 0, refused = 0, other = 0;
      for (int it = 0; it < 4000; ++it) {
        std::string mut = blob;
        const int rounds = 1 + static_cast<int>(rng.below(3));
        for (int r = 0; r < rounds; ++r) {
          const size_t where = it % 3 == 0 ? rng.below(std::min<size_t>(mut.size(), 400)) : rng.below(mut.size());  // a third aimed at the header
          switch (rng.below(4)) {
            case 0: mut[where] = static_cast<char>(rng.below(256)); break;
            case 1: mut[where] = static_cast<char>(mut[where] ^ (1 << rng.below(8))); break;
            case 2: mut.resize(where); break;
            default: mut[where] = "0123456789"[rng.below(10)]; break;
          }
          if (mut.empty()) break;
        }
        { std::ofstream f(dir + "/gnn_model.safetensors", std::ios::binary); f.write(mut.data(), static_cast<std::streamsize>(mut.size())); }
        try {
          const auto w = load_gnn_weights(dir);
          for (const auto& kv : w) if (kv.second.numel() > (size_t{1} << 28)) ++other;
          ++loaded;
        } catch (const std::runtime_error&) { ++refused; } catch (...) { ++other; }
      }
      check(other == 0 && refused > 1000 && loaded > 0, "load_gnn_weights: 4000 mutated / truncated safetensors files -> " + std::to_string(refused) + " clean errors, " + std::to_string(loaded) + " still readable, " + std::to_string(other) + " other failures");
    }
    fs::remove_all(dir);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The same program run twice (and in two executors) gives bit-identical results: nothing in the index ops is atomic.
static void test_determinism() {
  int checked = 0, bad = 0;
  for (const GnnCase& c : load_gnn_golden()) {
    if (c.op != "model" && c.name.find("hub") == std::string::npos) continue;
    GnnRun r = build_gnn_case(c);
    std::vector<Tensor> first;
    for (int round = 0; round < 3; ++round) {
      GnnCpuRunner run(r.g, r.loss, r.keep);
      for (auto& [n, t] : r.params) run.param(n, t);
      for (auto& [n, t] : r.inputs) run.input(n, t);
      run.run(); run.run();
      std::vector<Tensor> now;
      for (int n : r.keep) now.push_back(run.read(n));
      for (auto& [pn, gn] : run.program().param_grads) now.push_back(run.read(gn));
      if (round == 0) first = now;
      else for (size_t i = 0; i < now.size(); ++i) if (std::memcmp(first[i].data(), now[i].data(), now[i].numel() * 4) != 0) ++bad;
    }
    ++checked;
  }
  check(bad == 0 && checked >= 15, "CPU results are bit-identical across runs and executors (" + std::to_string(checked) + " model / hub cases)");
}

int main() {
  try {
    test_goldens();
    test_edge_lists();
    test_errors();
    test_dropout_masks();
    test_init_and_persistence();
    test_determinism();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
