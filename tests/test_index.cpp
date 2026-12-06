// Index op family on the CPU executor: gather_rows, scatter_add, index_add_rows, segment_softmax, segment_max,
// masked_fill, where. Forward and backward against PyTorch goldens (tests/data/index, made by scripts/make_index_golden.py),
// finite-difference gradchecks through whole graphs (a GAT layer, a GraphSAGE max-pool layer), padding / empty / N=1 cases,
// host-side validation of ids and masks, the CSR plan builder the GPU uses, and a 1e6-entry scale case.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>

#include "backends/cpu/kernels_index.h"
#include "core/index_ops.h"
#include "runtime/executor.h"
#include "tests/gradcheck.h"
#include "tests/index_golden.h"

using namespace aic;
using namespace aic::test;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

template <class F>
static bool throws(F&& f, const char* must_contain, bool runtime = false) {
  try { f(); } catch (const std::runtime_error& e) { return runtime && std::string(e.what()).find(must_contain) != std::string::npos; }
  catch (const std::invalid_argument& e) { return !runtime && std::string(e.what()).find(must_contain) != std::string::npos; }
  catch (...) { return false; }
  return false;
}

static Tensor vec(std::initializer_list<float> v) { return Tensor({static_cast<int64_t>(v.size())}, std::vector<float>(v)); }
static Tensor mat(int64_t r, int64_t c, std::initializer_list<float> v) { return Tensor({r, c}, std::vector<float>(v)); }

// compile(g, loss) with the loss built in the same expression: g is passed by reference so the order of evaluation does not matter
static Program make(Graph& g, int loss, std::vector<int> keep = {}) { return compile(g, loss, std::move(keep)); }

// forward-only program whose kept value is `y`
static Executor fwd(Graph g, int y) { return Executor(compile(std::move(g), y, {}, 16, false)); }

// ---------------------------------------------------------------------------------------------------------------------
static void test_goldens() {
  const std::vector<GoldenCase> cases = load_golden();
  double worst_y = 0, worst_g = 0;
  std::map<std::string, std::pair<double, double>> per_op;
  int bad = 0;
  for (const GoldenCase& c : cases) {
    CaseGraph k = build_case(c);
    Executor ex(compile(k.g, k.loss, {k.y}));
    for (auto& [n, t] : k.params) ex.param(n) = t;
    for (auto& [n, t] : k.inputs) ex.set_input(n, t);
    ex.run();
    const double ey = max_rel_err(ex.value(k.y), k.y_ref.data(), k.y_ref.size(), static_cast<size_t>(k.y_stride));
    double eg = 0;
    std::map<int, int> grad_of;
    for (auto& [p, gn] : ex.program().param_grads) grad_of[p] = gn;
    for (auto& ch : k.grads) {
      const std::vector<float>& ref = c.arrays.at(ch.array);
      eg = std::max(eg, max_rel_err(ex.value(grad_of.at(ch.node)), ref.data(), ref.size(), static_cast<size_t>(ch.stride)));
    }
    auto& w = per_op[c.op];
    w.first = std::max(w.first, ey);
    w.second = std::max(w.second, eg);
    worst_y = std::max(worst_y, ey);
    worst_g = std::max(worst_g, eg);
    if (!(ey < 1e-4 && eg < 1e-4)) { ++bad; std::printf("FAIL golden %-40s y err %.2e grad err %.2e\n", c.name.c_str(), ey, eg); ++g_failures; }
  }
  for (auto& [op, w] : per_op) std::printf("     %-22s worst rel err: forward %.2e, gradient %.2e\n", op.c_str(), w.first, w.second);
  char msg[160];
  std::snprintf(msg, sizeof msg, "CPU vs PyTorch float64: %zu golden cases, worst forward %.2e, worst gradient %.2e (limit 1e-4)", cases.size(), worst_y, worst_g);
  check(bad == 0 && cases.size() >= 40, msg);
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_semantics() {
  {  // gather with duplicates and padding
    Graph g;
    const int x = g.input({3, 2}, "x"), idx = g.input({4}, "idx");
    const int y = g.gather_rows(x, idx);
    Executor ex = fwd(g, y);
    ex.set_input(x, mat(3, 2, {1, 2, 3, 4, 5, 6}));
    ex.set_input(idx, vec({2, 0, 0, -1}));
    ex.run();
    const float want[] = {5, 6, 1, 2, 1, 2, 0, 0};
    check(std::equal(want, want + 8, ex.value(y)), "gather_rows: duplicates, padding id -1 gives a zero row");
  }
  {  // scatter_add: sums, empty rows, padding
    Graph g;
    const int s = g.input({4, 2}, "s"), idx = g.input({4}, "idx");
    const int y = g.scatter_add(s, idx, 3);
    Executor ex = fwd(g, y);
    ex.set_input(s, mat(4, 2, {1, 2, 3, 4, 5, 6, 100, 100}));
    ex.set_input(idx, vec({1, 0, 1, -1}));
    ex.run();
    const float want[] = {3, 4, 6, 8, 0, 0};
    check(std::equal(want, want + 6, ex.value(y)), "scatter_add: rows with the same id add up, unused rows are 0, padding is skipped");
  }
  {  // segment_softmax: per column, per segment, stable for big scores, padding gets 0
    Graph g;
    const int x = g.input({6, 2}, "x"), seg = g.input({6}, "seg");
    const int y = g.segment_softmax(x, seg, 3);
    Executor ex = fwd(g, y);
    ex.set_input(x, mat(6, 2, {0, 1000, 1, 1000, 2, 0, 5, 5, 7, 7, 9, 9}));
    ex.set_input(seg, vec({0, 0, 2, 2, 2, -1}));
    ex.run();
    const float* v = ex.value(y);
    const double e1 = std::exp(1.0), a = 1.0 / (1.0 + e1), b = e1 / (1.0 + e1);
    bool ok = std::fabs(v[0] - a) < 1e-6 && std::fabs(v[2] - b) < 1e-6 && std::fabs(v[1] - 0.5) < 1e-6 && std::fabs(v[3] - 0.5) < 1e-6;  // 1000-scores do not overflow
    const double z = std::exp(2.0 - 7.0) + std::exp(5.0 - 7.0) + 1.0;
    ok = ok && std::fabs(v[4] - std::exp(-5.0) / z) < 1e-6 && std::fabs(v[6] - std::exp(-2.0) / z) < 1e-6 && std::fabs(v[8] - 1.0 / z) < 1e-6;
    ok = ok && v[10] == 0.0f && v[11] == 0.0f;
    check(ok, "segment_softmax: per column softmax inside each segment, no overflow, padding row is 0");
    float sum0 = v[0] + v[2], sum1 = v[1] + v[3];
    check(std::fabs(sum0 - 1) < 1e-6 && std::fabs(sum1 - 1) < 1e-6, "segment_softmax: every non-empty segment sums to 1");
  }
  {  // segment_max: empty segment -> 0, negative maxima, entries that tie for the maximum share the gradient evenly
    Graph g;
    const int s = g.param({5, 2}, "s"), seg = g.input({5}, "seg");
    const int y = g.segment_max(s, seg, 3);
    const int t = g.input({3, 2}, "t");
    const int loss = g.mse(y, t);
    Executor ex(compile(g, loss, {y}));
    ex.param(s) = mat(5, 2, {-3, 4, -1, 4, -7, 1, 2, 2, 9, 9});
    ex.set_input(seg, vec({0, 0, 0, 2, -1}));
    ex.set_input(t, Tensor({3, 2}, 0.0f));
    ex.run();
    const float want[] = {-1, 4, 0, 0, 2, 2};
    check(std::equal(want, want + 6, ex.value(y)), "segment_max: max per segment and column, empty segment gives 0, padding ignored");
    int gn = ex.program().param_grads[0].second;
    const float* d = ex.value(gn);
    // dy = 2 * y / 6; column 1 of segment 0 has a tie between entries 0 and 1 (value 4): each gets half of it
    const float expect_d[] = {0, 2.0f * 4 / 6 / 2, 2.0f * -1 / 6, 2.0f * 4 / 6 / 2, 0, 0, 2.0f * 2 / 6, 2.0f * 2 / 6, 0, 0};
    bool ok = true;
    for (int i = 0; i < 10; ++i) ok = ok && std::fabs(d[i] - expect_d[i]) < 1e-6;
    check(ok, "segment_max backward: tied maxima share the gradient evenly (torch amax), none goes to padding or to entries below the maximum");
  }
  {  // masked_fill / where, full and row masks, -inf value
    Graph g;
    const int x = g.input({3, 2}, "x"), m = g.input({3}, "m"), a = g.input({3, 2}, "a"), mf = g.input({3, 2}, "mf");
    const int f = g.masked_fill(x, m, -INFINITY), w = g.where(m, x, a), wf = g.where(mf, x, a);
    Executor ex(compile(g, wf, {f, w}, 16, false));
    ex.set_input(x, mat(3, 2, {1, 2, 3, 4, 5, 6}));
    ex.set_input(a, mat(3, 2, {-1, -2, -3, -4, -5, -6}));
    ex.set_input(m, vec({1, 0, 1}));
    ex.set_input(mf, mat(3, 2, {1, 0, 0, 1, 1, 1}));
    ex.run();
    const float* pf = ex.value(f);
    const bool fo = std::isinf(pf[0]) && pf[0] < 0 && std::isinf(pf[1]) && pf[2] == 3 && pf[3] == 4 && std::isinf(pf[4]) && std::isinf(pf[5]);
    check(fo, "masked_fill: row mask, -inf value");
    const float want_w[] = {1, 2, -3, -4, 5, 6}, want_wf[] = {1, -2, -3, 4, 5, 6};
    check(std::equal(want_w, want_w + 6, ex.value(w)), "where: row mask picks whole rows");
    check(std::equal(want_wf, want_wf + 6, ex.value(wf)), "where: element mask");
  }
  {  // N = 1 and E = 0 (empty) through a whole pipeline, backward included
    Graph g;
    const int x = g.param({1, 3}, "x"), idx = g.input({0}, "idx"), t = g.input({1, 3}, "t");
    const int gathered = g.gather_rows(x, idx);                 // [0,3]
    const int y = g.index_add_rows(x, gathered, idx);           // [1,3] = x + nothing
    Executor ex(make(g, g.mse(y, t), {y}));
    ex.param(x) = mat(1, 3, {1, 2, 3});
    ex.set_input(idx, Tensor({0}));
    ex.set_input(t, mat(1, 3, {0, 0, 0}));
    ex.run();
    const float* v = ex.value(y);
    check(v[0] == 1 && v[1] == 2 && v[2] == 3, "E = 0, N = 1: gather of nothing, index_add of nothing leaves the base unchanged");
    const float* d = ex.value(ex.program().param_grads[0].second);
    check(std::fabs(d[0] - 2.0f / 3) < 1e-6 && std::fabs(d[2] - 6.0f / 3) < 1e-6, "E = 0, N = 1: gradient reaches the base");
  }
  {  // empty segments / E = 0 for segment ops through scatter_add into a finite loss
    Graph g;
    const int s = g.param({0, 4}, "s"), seg = g.input({0}, "seg"), t = g.input({3, 4}, "t");
    const int mx = g.segment_max(s, seg, 3);
    const int sm = g.scatter_add(g.segment_softmax(s, seg, 3), seg, 3);
    const int loss = g.mse(g.add(mx, sm), t);
    Executor ex(compile(g, loss, {mx}));
    ex.param(s) = Tensor({0, 4});
    ex.set_input(seg, Tensor({0}));
    ex.set_input(t, Tensor({3, 4}, 1.0f));
    ex.run();
    check(std::fabs(ex.loss() - 1.0f) < 1e-6 && ex.value(mx)[5] == 0.0f, "E = 0: segment_max / segment_softmax / scatter_add of nothing give zeros, loss finite");
  }
  {  // fully masked segment: softmax is 0, never NaN, and the gradient is 0
    Graph g;
    const int x = g.param({4, 1}, "x"), seg = g.input({4}, "seg"), m = g.input({4, 1}, "m"), t = g.input({4, 1}, "t");
    const int y = g.segment_softmax(g.masked_fill(x, m, -INFINITY), seg, 2);
    Executor ex(make(g, g.mse(y, t), {y}));
    ex.param(x) = mat(4, 1, {0.5f, 1.5f, -1.0f, 2.0f});
    ex.set_input(seg, vec({0, 0, 1, 1}));
    ex.set_input(m, mat(4, 1, {1, 1, 0, 1}));  // segment 0 fully masked, segment 1 keeps entry 2
    ex.set_input(t, Tensor({4, 1}, 1.0f));
    ex.run();
    const float* v = ex.value(y);
    const float* d = ex.value(ex.program().param_grads[0].second);
    bool ok = v[0] == 0 && v[1] == 0 && v[2] == 1.0f && v[3] == 0;
    for (int i = 0; i < 4; ++i) ok = ok && std::isfinite(d[i]);
    ok = ok && d[0] == 0 && d[1] == 0 && d[3] == 0;
    check(ok, "fully masked segment: softmax 0 (not NaN), finite gradients, masked entries get no gradient");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_graph_validation() {
  Graph g;
  const int x = g.param({4, 3}, "x"), idx = g.input({5}, "idx"), p = g.param({5}, "pidx"), idx2 = g.input({5, 2}, "idx2"), s = g.input({5, 3}, "s");
  check(throws([&] { g.gather_rows(x, p); }, "gather_rows"), "gather_rows: ids must be an Input");
  check(throws([&] { g.gather_rows(x, idx2); }, "rank-1"), "gather_rows: ids must be rank 1");
  check(throws([&] { g.gather_rows(idx, idx); }, "rank 2"), "gather_rows: x must be rank 2");
  check(throws([&] { g.scatter_add(s, g.input({4}, "short"), 3); }, "one id per row"), "scatter_add: one id per row of src");
  check(throws([&] { g.scatter_add(s, idx, -1); }, "n_out"), "scatter_add: negative n_out");
  check(throws([&] { g.scatter_add(s, idx, 20000000); }, "2^24"), "scatter_add: n_out beyond 2^24 (float ids stop being exact)");
  check(throws([&] { g.segment_softmax(s, g.input({4}, "short2"), 3); }, "one id per row"), "segment_softmax: one id per row");
  check(throws([&] { g.segment_max(x, p, 3); }, "segment_max"), "segment_max: ids must be an Input");
  check(throws([&] { g.masked_fill(s, p, 0.0f); }, "must be an Input"), "masked_fill: mask must be an Input");
  check(throws([&] { g.masked_fill(s, g.input({3}, "badmask"), 0.0f); }, "mask shape"), "masked_fill: mask must be the data shape or [rows]");
  check(throws([&] { g.where(g.input({5, 3}, "m"), s, x); }, "same shape"), "where: a and b must have the same shape");
  check(throws([&] { g.index_add_rows(x, g.input({5, 2}, "narrow"), idx); }, "width"), "index_add_rows: src width must equal base width");
  // an index op whose loss does not reach a trainable param is still rejected by autodiff as before
  Graph h;
  const int hx = h.input({4, 2}, "hx"), hi = h.input({3}, "hi"), ht = h.input({3, 2}, "ht");
  check(throws([&] { make(h, h.mse(h.gather_rows(hx, hi), ht)); }, "does not depend on any trainable"), "autodiff: still requires a trainable param");
}

static void test_host_validation() {
  Graph g;
  const int x = g.param({3, 2}, "x"), idx = g.input({4}, "ids"), s = g.input({4, 2}, "src"), seg = g.input({4}, "seg"), m = g.input({4, 2}, "mask");
  const int y = g.add(g.gather_rows(x, idx), g.masked_fill(s, m, 0.0f));
  const int z = g.scatter_add(y, seg, 2);
  Executor ex(make(g, g.mse(z, g.input({2, 2}, "t"))));
  check(throws([&] { ex.set_input(idx, vec({0, 1, 3, 2})); }, "out of range [0, 3)", true), "set_input: id >= N is rejected with the input's name and position");
  check(throws([&] { ex.set_input(idx, vec({0, NAN, 1, 2})); }, "not an integer", true), "set_input: NaN id rejected");
  check(throws([&] { ex.set_input(idx, vec({0, 1.5f, 1, 2})); }, "not an integer", true), "set_input: fractional id rejected");
  check(throws([&] { ex.set_input(idx, vec({0, INFINITY, 1, 2})); }, "not an integer", true), "set_input: infinite id rejected");
  check(throws([&] { ex.set_input(seg, vec({0, 2, 1, 1})); }, "out of range [0, 2)", true), "set_input: segment id >= n_out rejected");
  check(throws([&] { ex.set_input(m, Tensor({4, 2}, 0.5f)); }, "not 0 or 1", true), "set_input: mask value 0.5 rejected");
  bool ok = true;
  try { ex.set_input(idx, vec({0, -1, -7, 2})); ex.set_input(seg, vec({-1, 1, 0, -3})); ex.set_input(m, Tensor({4, 2}, 1.0f)); } catch (...) { ok = false; }
  check(ok, "set_input: negative ids (padding) and 0/1 masks are accepted");
  // an id tensor used by two ops is checked against the smaller bound
  Graph g2;
  const int a = g2.param({5, 1}, "a"), b = g2.param({2, 1}, "b"), shared = g2.input({3}, "shared");
  const int y2 = g2.add(g2.gather_rows(a, shared), g2.gather_rows(b, shared));
  Executor ex2(make(g2, g2.mse(y2, g2.input({3, 1}, "t2"))));
  check(throws([&] { ex2.set_input(shared, vec({0, 1, 2})); }, "out of range [0, 2)", true), "set_input: an id tensor shared by two ops obeys the tighter bound");
  // Embedding ids get the same protection (negative ids would read before the table)
  Graph g3;
  const int table = g3.param({5, 2}, "table", false), eids = g3.input({3}, "eids"), w = g3.param({2, 2}, "w");
  const int h = g3.matmul(g3.embedding(table, eids), w);
  Executor ex3(make(g3, g3.mse(h, g3.input({3, 2}, "t3"))));
  check(throws([&] { ex3.set_input(eids, vec({0, 5, 1})); }, "out of range [0, 5)", true), "embedding: id >= V rejected by set_input");
  check(throws([&] { ex3.set_input(eids, vec({0, -1, 1})); }, "negative", true), "embedding: negative id rejected by set_input");
  // the kernels never trust the ids either
  float table_d[4] = {1, 2, 3, 4}, ids_bad[1] = {2}, out[2];
  check(throws([&] { cpu::k::gather_rows(table_d, ids_bad, out, 2, 1, 2); }, "out of range", true), "CPU gather_rows kernel throws on an id >= N");
  float nan_id[1] = {NAN}, seg_out[4];
  check(throws([&] { cpu::k::scatter_add(table_d, nan_id, seg_out, 1, 2, 2); }, "out of range", true), "CPU scatter_add kernel throws on a NaN id");
  float inf_id[1] = {INFINITY};
  check(throws([&] { cpu::k::segment_max(table_d, inf_id, seg_out, 1, 2, 2); }, "out of range", true), "CPU segment_max kernel throws on an infinite id");
}

// ---------------------------------------------------------------------------------------------------------------------
static void gradcheck_all(const char* label, Executor& ex, double eps = 1e-3, double tol = 2e-2) {
  ex.run();
  std::vector<std::pair<int, Tensor>> analytic;
  for (auto& [pn, gn] : ex.program().param_grads) {
    Tensor gr(ex.param(pn).shape());
    std::copy(ex.value(gn), ex.value(gn) + gr.numel(), gr.data());
    analytic.emplace_back(pn, std::move(gr));
  }
  for (auto& [pn, gr] : analytic) {
    char name[96];
    std::snprintf(name, sizeof name, "%s d%s", label, ex.program().graph.node(pn).name.c_str());
    Tensor orig = ex.param(pn);
    gradcheck(name, orig, [&](const Tensor& t) { ex.param(pn) = t; ex.run(); return static_cast<double>(ex.loss()); }, gr, eps, tol);
    ex.param(pn) = orig;
  }
}

static Tensor ids(std::initializer_list<int> v) {
  Tensor t({static_cast<int64_t>(v.size())});
  size_t i = 0;
  for (int x : v) t[i++] = static_cast<float>(x);
  return t;
}

static void test_gradchecks() {
  // each op on its own
  {
    Graph g;
    const int x = g.param({5, 4}, "x"), idx = g.input({9}, "idx"), t = g.input({9, 4}, "t");
    Executor ex(make(g, g.mse(g.gather_rows(x, idx), t)));
    ex.param(x) = Tensor::randn({5, 4}, 1);
    ex.set_input(idx, ids({0, 4, 4, 2, -1, 1, 0, 3, 3}));
    ex.set_input(t, Tensor::randn({9, 4}, 2));
    gradcheck_all("gather_rows", ex);
  }
  {
    Graph g;
    const int s = g.param({9, 4}, "src"), idx = g.input({9}, "idx"), t = g.input({6, 4}, "t");
    Executor ex(make(g, g.mse(g.scatter_add(s, idx, 6), t)));
    ex.param(s) = Tensor::randn({9, 4}, 3);
    ex.set_input(idx, ids({0, 5, 5, 2, -1, 1, 0, 3, 3}));
    ex.set_input(t, Tensor::randn({6, 4}, 4));
    gradcheck_all("scatter_add", ex);
  }
  {
    Graph g;
    const int x = g.param({10, 3}, "x"), seg = g.input({10}, "seg"), t = g.input({10, 3}, "t");
    Executor ex(make(g, g.mse(g.segment_softmax(x, seg, 4), t)));
    ex.param(x) = Tensor::randn({10, 3}, 5);
    ex.set_input(seg, ids({0, 0, 1, 3, 3, 3, -1, 0, 3, 1}));
    ex.set_input(t, Tensor::randn({10, 3}, 6));
    gradcheck_all("segment_softmax", ex);
  }
  {
    Graph g;
    const int x = g.param({10, 3}, "x"), seg = g.input({10}, "seg"), t = g.input({5, 3}, "t");
    Executor ex(make(g, g.mse(g.segment_max(x, seg, 5), t)));
    ex.param(x) = Tensor::randn({10, 3}, 7);
    ex.set_input(seg, ids({0, 0, 1, 3, 3, 3, -1, 0, 3, 1}));
    ex.set_input(t, Tensor::randn({5, 3}, 8));
    gradcheck_all("segment_max", ex);
  }
  {
    Graph g;
    const int a = g.param({4, 5}, "a"), b = g.param({4, 5}, "b"), m = g.input({4}, "m"), mf = g.input({4, 5}, "mf"), t = g.input({4, 5}, "t");
    const int y = g.add(g.where(m, a, b), g.masked_fill(a, mf, 0.7f));
    Executor ex(make(g, g.mse(y, t)));
    ex.param(a) = Tensor::randn({4, 5}, 9);
    ex.param(b) = Tensor::randn({4, 5}, 10);
    ex.set_input(m, ids({1, 0, 0, 1}));
    Tensor mask({4, 5});
    for (size_t i = 0; i < mask.numel(); ++i) mask[i] = (i * 7 % 3 == 0) ? 1.0f : 0.0f;
    ex.set_input(mf, mask);
    ex.set_input(t, Tensor::randn({4, 5}, 11));
    gradcheck_all("where+masked_fill", ex);
  }
  {  // GAT layer: h = xW; a_e = tanh(h_src A1 + h_dst A2); alpha = softmax over incoming edges (masked); out = relu(sum alpha * h_src)
    const int64_t N = 7, Fin = 5, D = 4, E = 16;
    Graph g;
    const int x = g.input({N, Fin}, "x"), src = g.input({E}, "src"), dst = g.input({E}, "dst"), em = g.input({E, D}, "emask"), t = g.input({N, D}, "t");
    const int W = g.param({Fin, D}, "W"), A1 = g.param({D, D}, "A1"), A2 = g.param({D, D}, "A2");
    const int h = g.matmul(x, W);
    const int hs = g.gather_rows(h, src), hd = g.gather_rows(h, dst);
    int score = g.tanh(g.add(g.matmul(hs, A1), g.matmul(hd, A2)));
    score = g.masked_fill(score, em, -1e9f);
    const int alpha = g.segment_softmax(score, dst, static_cast<int>(N));
    const int out = g.relu(g.scatter_add(g.mul(alpha, hs), dst, static_cast<int>(N)));
    Executor ex(make(g, g.mse(out, t)));
    std::mt19937 rng(3);
    Tensor s({E}), d({E}), mask({E, D});
    for (int64_t e = 0; e < E; ++e) {
      s[e] = static_cast<float>(rng() % N);
      d[e] = e % 6 == 5 ? -1.0f : static_cast<float>(rng() % 5);  // node 5, 6 get no edges; every sixth edge is padding
      for (int64_t k = 0; k < D; ++k) mask[e * D + k] = (rng() % 5 == 0) ? 1.0f : 0.0f;
    }
    ex.set_input(x, Tensor::randn({N, Fin}, 12));
    ex.set_input(src, s);
    ex.set_input(dst, d);
    ex.set_input(em, mask);
    ex.set_input(t, Tensor::randn({N, D}, 13, 0.5f));
    ex.param(W) = Tensor::randn({Fin, D}, 14, 0.5f);
    ex.param(A1) = Tensor::randn({D, D}, 15, 0.5f);
    ex.param(A2) = Tensor::randn({D, D}, 16, 0.5f);
    gradcheck_all("GAT layer", ex, 1e-3, 3e-2);
  }
  {  // GraphSAGE max pooling: pooled = max_{j in N(i)} relu(x_j Wp); out = [pooled] Wo
    const int64_t N = 8, Fin = 5, D = 6, E = 20;
    Graph g;
    const int x = g.input({N, Fin}, "x"), src = g.input({E}, "src"), dst = g.input({E}, "dst"), t = g.input({N, 3}, "t");
    const int Wp = g.param({Fin, D}, "Wp"), Wo = g.param({D, 3}, "Wo");
    const int pooled = g.segment_max(g.gather_rows(g.tanh(g.matmul(x, Wp)), src), dst, static_cast<int>(N));
    Executor ex(make(g, g.mse(g.matmul(pooled, Wo), t)));
    std::mt19937 rng(4);
    Tensor s({E}), d({E});
    for (int64_t e = 0; e < E; ++e) { s[e] = static_cast<float>(rng() % N); d[e] = static_cast<float>(rng() % (N - 1)); }  // node 7: empty segment
    ex.set_input(x, Tensor::randn({N, Fin}, 17));
    ex.set_input(src, s);
    ex.set_input(dst, d);
    ex.set_input(t, Tensor::randn({N, 3}, 18));
    ex.param(Wp) = Tensor::randn({Fin, D}, 19, 0.7f);
    ex.param(Wo) = Tensor::randn({D, 3}, 20, 0.5f);
    gradcheck_all("GraphSAGE max-pool", ex, 1e-3, 3e-2);
  }
}

static void count_ops(const Graph& g, Op op, int& n) { for (const Node& x : g.nodes()) n += x.op == op; }

static void test_frozen_pruning() {
  {  // frozen table: gradient only for W, so no ScatterAdd must be emitted for the gather
    Graph g;
    const int table = g.param({6, 3}, "table", false), W = g.param({3, 2}, "W"), idx = g.input({5}, "idx"), t = g.input({5, 2}, "t");
    Program p = make(g, g.mse(g.matmul(g.gather_rows(table, idx), W), t));
    int scatters = 0;
    count_ops(p.graph, Op::ScatterAdd, scatters);
    check(scatters == 0 && p.param_grads.size() == 1, "frozen gather_rows table: no ScatterAdd emitted, one gradient");
  }
  {  // trainable table: ScatterAdd present
    Graph g;
    const int table = g.param({6, 3}, "table"), idx = g.input({5}, "idx"), t = g.input({5, 3}, "t");
    Program p = make(g, g.mse(g.gather_rows(table, idx), t));
    int scatters = 0;
    count_ops(p.graph, Op::ScatterAdd, scatters);
    check(scatters == 1 && p.param_grads.size() == 1, "trainable gather_rows table: one ScatterAdd for its gradient");
  }
  {  // where with a frozen branch: only the trainable one gets a MaskKeep; masked_fill on a frozen value: none
    Graph g;
    const int a = g.param({3, 3}, "a"), b = g.param({3, 3}, "b", false), m = g.input({3, 3}, "m"), t = g.input({3, 3}, "t");
    Program p = make(g, g.mse(g.where(m, a, b), t));
    int keeps = 0;
    count_ops(p.graph, Op::MaskKeep, keeps);
    check(keeps == 1 && p.param_grads.size() == 1, "where with a frozen branch: one MaskKeep, one gradient");
    Graph h;
    const int fz = h.param({3, 3}, "fz", false), w = h.param({3, 3}, "w"), mh = h.input({3, 3}, "mh"), th = h.input({3, 3}, "th");
    Program q = make(h, h.mse(h.add(h.masked_fill(fz, mh, 1.0f), h.matmul(fz, w)), th));
    keeps = 0;
    count_ops(q.graph, Op::MaskKeep, keeps);
    check(keeps == 0, "masked_fill of a frozen value: no MaskKeep emitted");
  }
  {  // segment ops with frozen scores: nothing emitted, but a trainable value after them still trains
    Graph g;
    const int sc = g.param({6, 2}, "scores", false), v = g.param({6, 2}, "v"), seg = g.input({6}, "seg"), t = g.input({3, 2}, "t");
    Program p = make(g, g.mse(g.scatter_add(g.mul(g.segment_softmax(sc, seg, 3), v), seg, 3), t));
    int sg = 0;
    count_ops(p.graph, Op::SegmentSoftmaxGrad, sg);
    check(sg == 0 && p.param_grads.size() == 1, "frozen scores: no SegmentSoftmaxGrad emitted");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_plan_builder() {
  std::mt19937 rng(11);
  int bad = 0, plans = 0;
  for (int iter = 0; iter < 300; ++iter) {
    const int E = static_cast<int>(rng() % 3000), bound = 1 + static_cast<int>(rng() % 40);
    const int chunk = 1 + static_cast<int>(rng() % 70);
    std::vector<float> idx(static_cast<size_t>(E));
    for (auto& v : idx) v = (rng() % 11 == 0) ? -1.0f : static_cast<float>(rng() % bound) * ((rng() % 4 == 0) ? 0.0f : 1.0f);  // plenty of duplicates and padding, hub row 0
    const IndexPlan p = build_index_plan(idx.data(), E, bound, chunk);
    ++plans;
    // naive: entries of every row in ascending order
    std::vector<std::vector<int>> rows(static_cast<size_t>(bound));
    for (int e = 0; e < E; ++e) if (idx[static_cast<size_t>(e)] >= 0) rows[static_cast<size_t>(idx[static_cast<size_t>(e)])].push_back(e);
    bool ok = p.offsets.size() == static_cast<size_t>(bound) + 1;
    size_t pos = 0, chunks = 0, heavy = 0;
    for (int r = 0; r < bound && ok; ++r) {
      ok = ok && p.offsets[static_cast<size_t>(r)] == static_cast<int>(pos);
      for (int e : rows[static_cast<size_t>(r)]) ok = ok && pos < p.perm.size() && p.perm[pos++] == e;
      if (static_cast<int>(rows[static_cast<size_t>(r)].size()) > chunk) {  // heavy: chunks tile the row in order
        ok = ok && heavy < p.heavy_row.size() && p.heavy_row[heavy] == r && p.heavy_c0[heavy] == static_cast<int>(chunks);
        int at = p.offsets[static_cast<size_t>(r)];
        for (int c = p.heavy_c0[heavy]; c < p.heavy_c0[heavy + 1]; ++c, ++chunks) {
          ok = ok && p.chunk_beg[static_cast<size_t>(c)] == at && p.chunk_end[static_cast<size_t>(c)] > at && p.chunk_end[static_cast<size_t>(c)] - at <= chunk;
          at = p.chunk_end[static_cast<size_t>(c)];
        }
        ok = ok && at == p.offsets[static_cast<size_t>(r) + 1];
        ++heavy;
      }
    }
    ok = ok && pos == p.perm.size() && p.offsets[static_cast<size_t>(bound)] == static_cast<int>(pos) && heavy == p.heavy_row.size();
    ok = ok && static_cast<int64_t>(p.chunk_beg.size()) <= index_plan_max_chunks(E, chunk) && static_cast<int64_t>(p.heavy_row.size()) <= index_plan_max_heavy(E, chunk);
    if (!ok) ++bad;
  }
  check(bad == 0, "IndexPlan: CSR order, heavy-row chunks and capacity bounds match a naive build on " + std::to_string(plans) + " random index tensors");
  // garbage never leaves a valid range, whatever the bit pattern
  int garbage_bad = 0;
  for (int iter = 0; iter < 400; ++iter) {
    const int E = static_cast<int>(rng() % 500), bound = static_cast<int>(rng() % 20);
    std::vector<float> idx(static_cast<size_t>(E));
    for (auto& v : idx) { uint32_t bits = rng(); std::memcpy(&v, &bits, 4); if (rng() % 7 == 0) v = static_cast<float>(static_cast<int>(rng() % 60) - 30); }
    const IndexPlan p = build_index_plan(idx.data(), E, bound);
    bool ok = p.offsets.size() == static_cast<size_t>(bound) + 1 && p.offsets[0] == 0 && p.offsets.back() == static_cast<int>(p.perm.size());
    for (size_t r = 0; r < static_cast<size_t>(bound); ++r) ok = ok && p.offsets[r] <= p.offsets[r + 1];
    for (int e : p.perm) ok = ok && e >= 0 && e < E && index_row(idx[static_cast<size_t>(e)], bound) >= 0;
    if (!ok) ++garbage_bad;
  }
  check(garbage_bad == 0, "IndexPlan: random float bit patterns (NaN, inf, huge, fractions) never produce an entry outside [0, E) or a row outside [0, bound)");
  check(throws([] { build_index_plan(nullptr, -1, 3); }, "bad sizes"), "IndexPlan: negative sizes rejected");
}

// Random float bit patterns as ids and masks: set_input either rejects them with std::runtime_error or accepts them, and an
// accepted tensor must run without any exception or non-finite result (validation guarantees what the kernels assume).
static void test_fuzz_inputs() {
  const int64_t N = 6, E = 40;
  Graph g;
  const int x = g.param({N, 3}, "x"), ids = g.input({E}, "ids"), seg = g.input({E}, "seg"), m = g.input({E, 3}, "m"), t = g.input({E, 3}, "t");
  const int y = g.masked_fill(g.gather_rows(x, ids), m, 0.25f);
  const int sm = g.segment_softmax(y, seg, static_cast<int>(N));                                    // [E,3]
  const int pooled = g.add(g.segment_max(y, seg, static_cast<int>(N)), g.scatter_add(sm, ids, static_cast<int>(N)));  // [N,3]
  const int z = g.add(sm, g.gather_rows(pooled, ids));                                                // [E,3]
  const int loss = g.mse(z, t);
  Executor ex(compile(g, loss, {z}));
  ex.param(x) = Tensor::randn({N, 3}, 1);
  ex.set_input(t, Tensor::randn({E, 3}, 2));
  std::mt19937 rng(5);
  int accepted = 0, rejected = 0, failures = 0;
  const float specials[] = {NAN, INFINITY, -INFINITY, 0.5f, 5.0f, 6.0f, -1.0f, 1e30f, -1e30f, 2147483648.0f};
  for (int iter = 0; iter < 3000; ++iter) {
    Tensor a({E}), b({E}), mk({E, 3});
    const bool poison = iter % 3 != 0;  // a third of the rounds are clean
    for (int64_t e = 0; e < E; ++e) {
      a[static_cast<size_t>(e)] = (poison && rng() % 25 == 0) ? specials[rng() % 10] : (rng() % 6 == 0 ? -1.0f : static_cast<float>(rng() % N));
      b[static_cast<size_t>(e)] = (poison && rng() % 25 == 0) ? specials[rng() % 10] : (rng() % 6 == 0 ? -1.0f : static_cast<float>(rng() % N));
    }
    for (size_t i = 0; i < mk.numel(); ++i) mk[i] = (poison && rng() % 60 == 0) ? specials[rng() % 10] : static_cast<float>(rng() % 2);
    try {
      ex.set_input(ids, a); ex.set_input(seg, b); ex.set_input(m, mk);
    } catch (const std::runtime_error&) { ++rejected; continue; }
    ++accepted;
    try { ex.run(); const float* v = ex.value(z); for (int64_t i = 0; i < E * 3; ++i) if (!std::isfinite(v[i])) { ++failures; break; } }
    catch (...) { ++failures; }
  }
  char msg[160];
  std::snprintf(msg, sizeof msg, "fuzz: 3000 random id / mask tensors -> %d accepted and run cleanly, %d rejected by set_input, %d failures", accepted, rejected, failures);
  check(failures == 0 && accepted > 800 && rejected > 800, msg);
}

// ---------------------------------------------------------------------------------------------------------------------
// 1e6 entries, a hub with 100k of them: the CPU kernels against an independent sort-based double-precision reference.
static void test_scale_cpu() {
  const int64_t E = 1000000, n = 100000, F = 3, hub = 4242;
  std::vector<float> idx(static_cast<size_t>(E)), src(static_cast<size_t>(E * F)), scores(static_cast<size_t>(E * F));
  std::mt19937 rng(21);
  for (int64_t e = 0; e < E; ++e) {
    idx[static_cast<size_t>(e)] = (e % 10 == 0) ? static_cast<float>(hub) : (rng() % 37 == 0 ? -1.0f : static_cast<float>(rng() % n));
    for (int64_t f = 0; f < F; ++f) { src[static_cast<size_t>(e * F + f)] = hval(static_cast<uint64_t>(e * F + f), 3); scores[static_cast<size_t>(e * F + f)] = 4.0f * hval(static_cast<uint64_t>(e * F + f), 5); }
  }
  // reference by sorting entries by (row, entry id)
  std::vector<int32_t> order;
  for (int64_t e = 0; e < E; ++e) if (idx[static_cast<size_t>(e)] >= 0) order.push_back(static_cast<int32_t>(e));
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return idx[static_cast<size_t>(a)] < idx[static_cast<size_t>(b)]; });
  std::vector<double> ref_sum(static_cast<size_t>(n * F), 0.0), ref_max(static_cast<size_t>(n * F), 0.0), ref_sm(static_cast<size_t>(E * F), 0.0);
  int64_t hub_deg = 0;
  for (size_t i = 0; i < order.size();) {
    size_t j = i;
    const int row = static_cast<int>(idx[static_cast<size_t>(order[i])]);
    while (j < order.size() && static_cast<int>(idx[static_cast<size_t>(order[j])]) == row) ++j;
    if (row == hub) hub_deg = static_cast<int64_t>(j - i);
    for (int64_t f = 0; f < F; ++f) {
      double s = 0, mx = -1e300, z = 0;
      for (size_t k = i; k < j; ++k) { s += src[static_cast<size_t>(order[k] * F + f)]; mx = std::max<double>(mx, scores[static_cast<size_t>(order[k] * F + f)]); }
      for (size_t k = i; k < j; ++k) z += std::exp(scores[static_cast<size_t>(order[k] * F + f)] - mx);
      for (size_t k = i; k < j; ++k) ref_sm[static_cast<size_t>(order[k] * F + f)] = std::exp(scores[static_cast<size_t>(order[k] * F + f)] - mx) / z;
      ref_sum[static_cast<size_t>(row * F + f)] = s;
      ref_max[static_cast<size_t>(row * F + f)] = mx;
    }
    i = j;
  }
  std::vector<float> out(static_cast<size_t>(n * F)), sm(static_cast<size_t>(E * F));
  cpu::k::scatter_add(src.data(), idx.data(), out.data(), E, n, F);
  double e1 = 0;
  for (size_t i = 0; i < out.size(); ++i) e1 = std::max(e1, std::fabs(out[i] - ref_sum[i]) / std::max(1.0, std::fabs(ref_sum[i])));
  cpu::k::segment_max(scores.data(), idx.data(), out.data(), E, F, n);
  double e2 = 0;
  for (size_t i = 0; i < out.size(); ++i) e2 = std::max(e2, std::fabs(out[i] - ref_max[i]));
  cpu::k::segment_softmax(scores.data(), idx.data(), sm.data(), E, F, n);
  double e3 = 0;
  for (size_t i = 0; i < sm.size(); ++i) e3 = std::max(e3, std::fabs(sm[i] - ref_sm[i]) / std::max(1e-6, std::fabs(ref_sm[i]) + 1e-3));
  char msg[200];
  std::snprintf(msg, sizeof msg, "CPU kernels, E = 1e6, hub of %lld entries: scatter_add %.1e, segment_max %.1e, segment_softmax %.1e", static_cast<long long>(hub_deg), e1, e2, e3);
  check(hub_deg >= 100000 && e1 < 1e-5 && e2 == 0.0 && e3 < 1e-4, msg);
}

int main() {
  try {
    test_graph_validation();
    test_host_validation();
    test_semantics();
    test_frozen_pruning();
    test_gradchecks();
    test_plan_builder();
    test_fuzz_inputs();
    test_goldens();
    test_scale_cpu();
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
