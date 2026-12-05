// aic:gpu
// Index op family on the OpenCL executor (PoCL on a PC, Adreno on the phone): forward outputs and every gradient against the
// CPU executor (limit 2e-4) and the PyTorch goldens, bit-for-bit determinism across runs, plan re-binding, hub nodes and a
// 1e6-entry skewed graph, padding / empty / N = 1 cases, host-side validation, and a small GCN-style model that trains.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "backends/adreno/index_gpu.h"
#include "backends/cpu/kernels_index.h"
#include "core/index_ops.h"
#include "nn/graph_data.h"
#include "tests/gcn_model.h"
#include "tests/gradcheck.h"
#include "tests/index_golden.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

static Tensor ids(std::initializer_list<int> v) {
  Tensor t({static_cast<int64_t>(v.size())});
  size_t i = 0;
  for (int x : v) t[i++] = static_cast<float>(x);
  return t;
}

// Same program on both executors. `keep` values are readable on both.
struct Pair {
  Executor cpu;
  AdrenoExecutor gpu;
  Pair(Graph g, int loss, std::vector<int> keep, cl::Device& dev)
      : cpu(compile(g, loss, keep)), gpu(compile(g, loss, keep, AdrenoExecutor::program_alignment_floats(dev)), dev) {}
  void param(int n, const Tensor& t) { cpu.param(n) = t; gpu.set_param(n, t); }
  void input(int n, const Tensor& t) { cpu.set_input(n, t); gpu.set_input(n, t); }
  void run() { cpu.run(); gpu.run(); }
};

// worst |gpu - cpu| over the loss, the kept values and every parameter gradient (same metric as max_rel_err)
static double compare(Pair& p, const std::vector<int>& keep) {
  const float gpu_loss = p.gpu.loss();
  double worst = max_rel_err(&gpu_loss, p.cpu.value(p.cpu.program().loss), 1);  // loss
  std::vector<int> nodes = keep;
  for (auto& pg : p.cpu.program().param_grads) nodes.push_back(pg.second);
  for (int n : nodes) {
    const Tensor g = p.gpu.read(n);
    worst = std::max(worst, max_rel_err(g.data(), p.cpu.value(n), g.numel()));
  }
  return worst;
}

static void test_goldens(cl::Device& dev) {
  const std::vector<GoldenCase> cases = load_golden();
  double worst_cpu = 0, worst_gold = 0;
  int bad = 0;
  std::map<std::string, double> per_op;
  for (const GoldenCase& c : cases) {
    CaseGraph k = build_case(c);
    Pair p(k.g, k.loss, {k.y}, dev);
    for (auto& [n, t] : k.params) p.param(n, t);
    for (auto& [n, t] : k.inputs) p.input(n, t);
    p.run();
    const double e_cpu = compare(p, {k.y});
    // GPU against the PyTorch values directly: forward and the stored gradients
    const Tensor y = p.gpu.read(k.y);
    double e_gold = max_rel_err(y.data(), k.y_ref.data(), k.y_ref.size(), static_cast<size_t>(k.y_stride));
    std::map<int, int> grad_of;
    for (auto& [pn, gn] : p.cpu.program().param_grads) grad_of[pn] = gn;
    for (auto& ch : k.grads) {
      const Tensor gr = p.gpu.read(grad_of.at(ch.node));
      const std::vector<float>& ref = c.arrays.at(ch.array);
      e_gold = std::max(e_gold, max_rel_err(gr.data(), ref.data(), ref.size(), static_cast<size_t>(ch.stride)));
    }
    worst_cpu = std::max(worst_cpu, e_cpu);
    worst_gold = std::max(worst_gold, e_gold);
    per_op[c.op] = std::max(per_op[c.op], e_cpu);
    if (std::getenv("AIC_VERBOSE")) std::printf("     %-40s GPU vs CPU %.2e, GPU vs PyTorch %.2e\n", c.name.c_str(), e_cpu, e_gold);
    if (!(e_cpu < 2e-4 && e_gold < 2e-4)) { ++bad; std::printf("FAIL golden %-40s GPU vs CPU %.2e, GPU vs PyTorch %.2e\n", c.name.c_str(), e_cpu, e_gold); ++g_failures; }
  }
  for (auto& [op, e] : per_op) std::printf("     %-22s worst GPU vs CPU rel err %.2e\n", op.c_str(), e);
  char msg[200];
  std::snprintf(msg, sizeof msg, "GPU: %zu golden cases, worst GPU vs CPU %.2e, worst GPU vs PyTorch %.2e (limit 2e-4)", cases.size(), worst_cpu, worst_gold);
  check(bad == 0, msg);
}

static bool same_bits(const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::memcmp(a.data(), b.data(), a.numel() * sizeof(float)) == 0; }

// The hub golden cases again, run several times and on separate executors: results must be bit-identical (no atomics anywhere).
static void test_determinism(cl::Device& dev) {
  int checked = 0, bad = 0;
  for (const GoldenCase& c : load_golden()) {
    if (!c.hub() && c.name.find("pad") == std::string::npos && c.op != "segment_softmax") continue;
    CaseGraph k = build_case(c);
    std::vector<Tensor> first;
    for (int round = 0; round < 3; ++round) {
      AdrenoExecutor gpu(compile(k.g, k.loss, {k.y}, AdrenoExecutor::program_alignment_floats(dev)), dev);
      for (auto& [n, t] : k.params) gpu.set_param(n, t);
      for (auto& [n, t] : k.inputs) gpu.set_input(n, t);
      for (int rep = 0; rep < 2; ++rep) gpu.run();  // running twice on the same executor as well
      std::vector<Tensor> now{gpu.read(k.y)};
      for (auto& [pn, gn] : gpu.program().param_grads) now.push_back(gpu.read(gn));
      if (round == 0) first = now;
      else for (size_t i = 0; i < now.size(); ++i) if (!same_bits(first[i], now[i])) ++bad;
    }
    ++checked;
  }
  check(bad == 0 && checked >= 12, "GPU results are bit-identical across runs and executors (" + std::to_string(checked) + " cases incl. hubs and padding)");
}

// ids that change between runs: the CSR plan (and its heavy-row chunk lists) is rebuilt on every set_input
static void test_rebinding(cl::Device& dev) {
  const int64_t E = 6000, N = 50, F = 5;
  Graph g;
  const int x = g.param({E, F}, "x"), idx = g.input({E}, "idx"), t = g.input({N, F}, "t");
  const int mx = g.input({E}, "seg");
  const int sum = g.add(g.scatter_add(x, idx, N), g.add(g.segment_max(x, mx, N), g.scatter_add(g.segment_softmax(x, mx, N), mx, N)));
  const int loss = g.mse(sum, t);
  Pair p(g, loss, {}, dev);
  p.param(x, Tensor::randn({E, F}, 3));
  p.input(t, Tensor::randn({N, F}, 4));
  std::mt19937 rng(8);
  double worst = 0;
  bool all_ok = true;
  for (int round = 0; round < 6; ++round) {
    Tensor a({E}), b({E});
    const int hub = static_cast<int>(rng() % N);
    const int mode = round % 3;  // 0: uniform, 1: hub with 4000 entries, 2: everything into one row (the chunk lists change size a lot)
    for (int64_t e = 0; e < E; ++e) {
      a[e] = mode == 2 ? static_cast<float>(hub) : (mode == 1 && e % 3 != 0) ? static_cast<float>(hub) : static_cast<float>(rng() % N);
      b[e] = (rng() % 9 == 0) ? -1.0f : static_cast<float>(mode == 0 ? rng() % N : hub);
    }
    p.input(idx, a);
    p.input(mx, b);
    p.run();
    const double e = compare(p, {});
    worst = std::max(worst, e);
    all_ok = all_ok && e < 2e-4;
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "GPU == CPU after re-binding ids six times (uniform / hub / single row): worst %.2e", worst);
  check(all_ok, msg);
}

static double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

// E = 1e6 entries over 1e5 nodes with a skewed (cubic) degree distribution plus a 100k-entry hub.
static void test_scale(cl::Device& dev) {
  const int64_t E = 1000000, N = 100000, F = 4;
  Graph g;
  const int x = g.param({N, F}, "x"), src = g.input({E}, "src"), dst = g.input({E}, "dst"), t = g.input({N, F}, "t");
  const int msg = g.gather_rows(x, src);                                       // [E,F]
  const int agg = g.scatter_add(msg, dst, N);                                  // [N,F] sum over incoming edges
  const int att = g.segment_softmax(msg, dst, N);                              // [E,F]
  const int pooled = g.segment_max(g.mul(att, msg), dst, N);                   // [N,F]
  const int loss = g.mse(g.add(agg, pooled), t);
  Pair p(g, loss, {agg, pooled}, dev);
  std::mt19937 rng(5);
  Tensor s({E}), d({E});
  std::vector<int> deg(static_cast<size_t>(N), 0);
  for (int64_t e = 0; e < E; ++e) {
    s[e] = static_cast<float>(rng() % N);
    const double u = (rng() & 0xFFFFFF) / 16777216.0;
    int row = e % 10 == 0 ? 777 : static_cast<int>(N * u * u * u);  // cubic skew + a hub with a tenth of all edges
    if (e % 41 == 0) row = -1;                                       // padding
    d[e] = static_cast<float>(row);
    if (row >= 0) ++deg[static_cast<size_t>(row)];
  }
  p.param(x, Tensor::randn({N, F}, 1, 0.5f));
  p.input(src, s);
  p.input(dst, d);
  p.input(t, Tensor::randn({N, F}, 2, 0.5f));
  const auto t0 = std::chrono::steady_clock::now();
  p.run();
  p.gpu.loss();
  const double gpu_ms = ms_since(t0);
  const int heavy = static_cast<int>(std::count_if(deg.begin(), deg.end(), [](int v) { return v > kIndexChunk; }));
  const double e = compare(p, {agg, pooled});
  p.gpu.run();
  p.gpu.loss();
  const double warm_ms = ms_since(t0) - gpu_ms;
  char msg2[220];
  std::snprintf(msg2, sizeof msg2, "GPU == CPU at E = 1e6 (max degree %d, %d heavy rows): worst %.2e   [GPU step %.0f ms cold, %.0f ms warm]", *std::max_element(deg.begin(), deg.end()), heavy, e, gpu_ms, warm_ms);
  check(e < 2e-4 && heavy >= 2, msg2);
}

static void test_edge_cases(cl::Device& dev) {
  {  // N = 1, E = 0, padding everywhere, through gather / index_add / segment ops
    Graph g;
    const int x = g.param({1, 3}, "x"), idx = g.input({0}, "idx"), t = g.input({1, 3}, "t"), seg = g.input({4}, "seg"), xs = g.param({4, 3}, "xs");
    const int base = g.index_add_rows(x, g.gather_rows(x, idx), idx);                         // E = 0
    const int pooled = g.segment_max(xs, seg, 1);                                              // all padding -> 0
    const int sm = g.scatter_add(g.segment_softmax(xs, seg, 1), seg, 1);                       // padding -> 0
    const int loss = g.mse(g.add(g.add(base, pooled), sm), t);
    Pair p(g, loss, {base, pooled, sm}, dev);
    p.param(x, Tensor::randn({1, 3}, 1));
    p.param(xs, Tensor::randn({4, 3}, 2));
    p.input(idx, Tensor({0}));
    p.input(seg, ids({-1, -1, -1, -1}));
    p.input(t, Tensor::randn({1, 3}, 3));
    p.run();
    const double e = compare(p, {base, pooled, sm});
    const Tensor pooled_v = p.gpu.read(pooled);
    check(e < 1e-5 && pooled_v[0] == 0.0f, "GPU: E = 0, N = 1 and all-padding segments equal the CPU (zeros)");
  }
  {  // executor built but ids never bound: zero ids on both sides (the GPU buffers are zero-filled, kernels never see garbage)
    Graph g;
    const int x = g.param({5, 3}, "x"), idx = g.input({7}, "idx"), t = g.input({5, 3}, "t");
    const int loss = g.mse(g.scatter_add(g.gather_rows(x, idx), idx, 5), t);
    Pair p(g, loss, {}, dev);
    p.param(x, Tensor::randn({5, 3}, 1));
    p.input(t, Tensor::randn({5, 3}, 2));
    p.run();
    check(compare(p, {}) < 2e-4, "GPU: ids that were never bound behave like the CPU (all zeros)");
  }
  {  // host-side validation on the GPU executor
    Graph g;
    const int x = g.param({3, 2}, "x"), idx = g.input({4}, "ids"), m = g.input({4, 2}, "mask"), t = g.input({4, 2}, "t");
    const int loss = g.mse(g.masked_fill(g.gather_rows(x, idx), m, 0.0f), t);
    AdrenoExecutor gpu(compile(g, loss, {}, AdrenoExecutor::program_alignment_floats(dev)), dev);
    auto rejects = [&](int node, const Tensor& v, const char* what) {
      try { gpu.set_input(node, v); } catch (const std::runtime_error& e) { return std::string(e.what()).find(what) != std::string::npos; } catch (...) { return false; }
      return false;
    };
    Tensor bad = ids({0, 1, 3, 2});
    check(rejects(idx, bad, "out of range [0, 3)"), "GPU set_input: id >= N rejected before it reaches a kernel");
    bad = ids({0, 1, 1, 2});
    bad[1] = NAN;
    check(rejects(idx, bad, "not an integer"), "GPU set_input: NaN id rejected");
    check(rejects(m, Tensor({4, 2}, 2.0f), "not 0 or 1"), "GPU set_input: mask value 2 rejected");
    bool ok = true;
    try { gpu.set_input(idx, ids({0, -1, 2, -4})); gpu.set_input(m, Tensor({4, 2}, 1.0f)); gpu.set_input(t, Tensor({4, 2}, 0.0f)); gpu.run(); gpu.loss(); } catch (...) { ok = false; }
    check(ok, "GPU set_input: negative ids (padding) and 0/1 masks run");
  }
}

// Defence in depth: AdrenoExecutor::set_input rejects bad ids, but the kernels must not trust that. This drives IndexGpu
// directly with garbage ids (NaN, +-inf, huge, fractions, == bound, negative) and checks every op against the CPU kernels run
// on the same ids with every invalid one replaced by padding (-1): no crash, no out-of-range access, same result.
static void test_garbage_ids(cl::Device& dev) {
  const int64_t N = 9, E = 700, F = 5, H = 3;
  Graph g;
  const int x = g.param({N, F}, "x"), src = g.param({E, F}, "src"), sc = g.param({E, H}, "scores"), ids = g.input({E}, "ids"), msk = g.input({E, F}, "mask");
  const int gat = g.gather_rows(x, ids), sca = g.scatter_add(src, ids, static_cast<int>(N)), sm = g.segment_softmax(sc, ids, static_cast<int>(N));
  const int mx = g.segment_max(src, ids, static_cast<int>(N)), mf = g.masked_fill(src, msk, 1.5f);
  // backward-only ops are built directly: dy values are plain parameters here
  const int dy_sm = g.param({E, H}, "dy_sm"), dy_mx = g.param({N, F}, "dy_mx");
  const int sm_g = g.add_node(Op::SegmentSoftmaxGrad, {sm, dy_sm, ids}, {E, H}, static_cast<int>(N));
  const int mx_g = g.add_node(Op::SegmentMaxGrad, {src, ids, dy_mx}, {E, F}, static_cast<int>(N));
  std::vector<cl::cl_mem> buf(g.size());
  for (size_t i = 0; i < g.size(); ++i) buf[i] = dev.alloc(sizeof(float) * static_cast<size_t>(numel_of(g.node(static_cast<int>(i)).shape)));
  IndexGpu ix(g, dev, buf);
  std::mt19937 rng(99);
  const float bad[] = {NAN, INFINITY, -INFINITY, 1e30f, -1e30f, 7.5f, 0.5f, -0.5f, static_cast<float>(N), static_cast<float>(N) + 1, 2147483648.0f, 4294967296.0f, 16777217.0f};
  auto fill = [&](int node, int64_t n, uint64_t seed) { const Tensor t = Tensor::randn({n}, seed); dev.write(buf[static_cast<size_t>(node)], t.data(), sizeof(float) * t.numel()); return t; };
  const Tensor X = fill(x, N * F, 1), SRC = fill(src, E * F, 2), SC = fill(sc, E * H, 3), DYS = fill(dy_sm, E * H, 4), DYM = fill(dy_mx, N * F, 5);
  int bad_runs = 0;
  double worst = 0;
  for (int round = 0; round < 12; ++round) {
    Tensor id({E});
    Tensor mask({E, F});
    for (int64_t e = 0; e < E; ++e) {
      const uint32_t r = rng();
      id[static_cast<size_t>(e)] = (r % 3 == 0) ? bad[(r >> 4) % (sizeof bad / sizeof bad[0])] : (r % 7 == 0 ? -1.0f : static_cast<float>((r >> 3) % N));
      if (round % 2 && e % 11 == 0) id[static_cast<size_t>(e)] = static_cast<float>(N - 1);  // a heavy-ish row as well
    }
    for (size_t i = 0; i < mask.numel(); ++i) mask[i] = (rng() % 4 == 0) ? 1.0f : 0.0f;
    dev.write(buf[static_cast<size_t>(ids)], id.data(), sizeof(float) * id.numel());  // bypasses the executor's validation on purpose
    dev.write(buf[static_cast<size_t>(msk)], mask.data(), sizeof(float) * mask.numel());
    ix.on_set_input(ids, id);
    Tensor clean = id;  // invalid ids -> padding
    for (size_t e = 0; e < clean.numel(); ++e) if (index_row(clean[e], N) < 0) clean[e] = -1.0f;
    for (int n : {gat, sca, sm, mx, mf, sm_g, mx_g}) ix.run(n, g.node(n), buf);
    auto got = [&](int n) { Tensor t(g.node(n).shape); dev.read(buf[static_cast<size_t>(n)], t.data(), sizeof(float) * t.numel()); return t; };
    auto cmp = [&](int n, const Tensor& want) {
      const Tensor have = got(n);
      for (size_t i = 0; i < have.numel(); ++i) if (!std::isfinite(have[i]) && std::isfinite(want[i])) ++bad_runs;
      worst = std::max(worst, max_rel_err(have.data(), want.data(), want.numel()));
    };
    Tensor w_gat({E, F}), w_sca({N, F}), w_sm({E, H}), w_mx({N, F}), w_mf({E, F}), w_smg({E, H}), w_mxg({E, F});
    cpu::k::gather_rows(X.data(), clean.data(), w_gat.data(), N, E, F);
    cpu::k::scatter_add(SRC.data(), clean.data(), w_sca.data(), E, N, F);
    cpu::k::segment_softmax(SC.data(), clean.data(), w_sm.data(), E, H, N);
    cpu::k::segment_max(SRC.data(), clean.data(), w_mx.data(), E, F, N);
    cpu::k::masked_fill(SRC.data(), mask.data(), 1.5f, w_mf.data(), E * F, 1);
    cpu::k::segment_softmax_grad(w_sm.data(), DYS.data(), clean.data(), w_smg.data(), E, H, N);
    cpu::k::segment_max_grad(SRC.data(), clean.data(), DYM.data(), w_mxg.data(), E, F, N);
    cmp(gat, w_gat); cmp(sca, w_sca); cmp(sm, w_sm); cmp(mx, w_mx); cmp(mf, w_mf); cmp(sm_g, w_smg); cmp(mx_g, w_mxg);
  }
  for (cl::cl_mem m : buf) dev.release(m);
  char msg[160];
  std::snprintf(msg, sizeof msg, "GPU kernels fed garbage ids (NaN, inf, 1e30, fractions, == N, 2^32) treat them as padding: == CPU on cleaned ids, worst %.1e", worst);
  check(bad_runs == 0 && worst < 2e-4, msg);
}

// The GCN of tests/gcn_model.h on a planted-partition graph: one forward / backward must agree with the CPU executor, and
// AdamW on the GPU must make the loss fall and the test accuracy rise.
static void test_gcn_training(cl::Device& dev) {
  nn::PlantedPartition o;
  o.classes = 3; o.nodes_per_class = 50; o.features = 8; o.seed = 4;
  const nn::GraphData d = nn::make_planted_partition(o);
  const nn::WeightedEdges w = nn::gcn_normalize(d.num_nodes, d.src, d.dst);
  Gcn m = build_gcn(d.num_nodes, static_cast<int64_t>(w.src.size()), d.num_features, 16, d.num_classes);
  Pair p(m.g, m.loss, {m.logits}, dev);
  p.param(m.W1, glorot({m.F, m.H}, 5));
  p.param(m.W2, glorot({m.H, m.C}, 6));
  p.param(m.b1, Tensor({m.H}, 0.0f));
  p.param(m.b2, Tensor({m.C}, 0.0f));
  Tensor labels({d.num_nodes}, -1.0f);
  for (int64_t i = 0; i < d.num_nodes; ++i) if (d.train[static_cast<size_t>(i)]) labels[static_cast<size_t>(i)] = static_cast<float>(d.y[static_cast<size_t>(i)]);
  p.input(m.x, Tensor(std::vector<int64_t>{d.num_nodes, d.num_features}, d.x));
  p.input(m.src, nn::pad_ids(w.src, m.E));
  p.input(m.dst, nn::pad_ids(w.dst, m.E));
  p.input(m.w1e, expand_weights(w.weight, m.E, m.H));
  p.input(m.w2e, expand_weights(w.weight, m.E, m.C));
  p.input(m.labels, labels);
  p.run();
  const double parity = compare(p, {m.logits});
  p.gpu.use_adamw({0.02f, 0.9f, 0.999f, 1e-8f, 5e-4f});
  const float first = p.gpu.train_step();
  float last = first;
  for (int i = 0; i < 150; ++i) last = p.gpu.train_step();
  p.gpu.run();
  const Tensor logits = p.gpu.read(m.logits);
  const double test_acc = accuracy(logits.data(), m.C, d.y, d.test);
  char msg[200];
  std::snprintf(msg, sizeof msg, "GPU GCN: first step == CPU (%.1e), AdamW loss %.3f -> %.4f, test accuracy %.2f", parity, first, last, test_acc);
  check(parity < 2e-4 && last < 0.2f * first && test_acc > 0.85, msg);
}

int main() {
  std::unique_ptr<cl::Device> dev;
  try { dev = std::make_unique<cl::Device>(); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", dev->name().c_str());
  try {
    test_goldens(*dev);
    test_determinism(*dev);
    test_rebinding(*dev);
    test_edge_cases(*dev);
    test_garbage_ids(*dev);
    test_scale(*dev);
    test_gcn_training(*dev);
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
