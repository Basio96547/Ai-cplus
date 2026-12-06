#pragma once
// Shared by tests/test_gnn.cpp (CPU executor) and tests/test_gnn_gpu.cpp (OpenCL executor): loads the PyTorch goldens of
// tests/data/gnn (scripts/make_gnn_fixture.py), builds the graph of each case with nn/gnn and compares forward values and
// every parameter gradient (for the layer cases also the gradient of the input features x, made a Param there).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"
#include "nn/gnn.h"
#include "runtime/executor.h"

namespace aic::test {

struct GnnCase {
  std::string name, op, kind, task, pool, decoder;
  std::map<std::string, double> dims;
  std::map<std::string, std::vector<float>> arrays;
  std::vector<std::string> params, masks;
  int64_t d(const char* k) const { return static_cast<int64_t>(dims.at(k)); }
  const std::vector<float>& A(const std::string& k) const {
    auto it = arrays.find(k);
    if (it == arrays.end()) throw std::runtime_error("golden case " + name + " has no array " + k);
    return it->second;
  }
  bool has(const std::string& k) const { return arrays.count(k) != 0; }
};

inline std::string gnn_golden_dir() {
  for (const char* d : {"tests/data/gnn", "../tests/data/gnn", "../../tests/data/gnn"}) {
    std::ifstream f(std::string(d) + "/manifest.json");
    if (f) return d;
  }
  throw std::runtime_error("golden fixtures tests/data/gnn not found (run the tests from the repository root)");
}

inline std::vector<GnnCase> load_gnn_golden() {
  const std::string dir = gnn_golden_dir();
  const io::Json m = io::parse_json(io::read_file(dir + "/manifest.json"));
  std::ifstream bin(dir + "/golden.bin", std::ios::binary | std::ios::ate);
  if (!bin) throw std::runtime_error("cannot open " + dir + "/golden.bin");
  std::vector<float> data(static_cast<size_t>(bin.tellg()) / sizeof(float));
  bin.seekg(0);
  bin.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (static_cast<double>(data.size()) != m.num("floats", -1)) throw std::runtime_error("golden.bin does not match manifest.json");
  std::vector<GnnCase> out;
  auto str = [](const io::Json& c, const char* k) { const io::Json* v = c.get(k); return v ? v->s : std::string(); };
  for (const io::Json& c : m.get("cases")->a) {
    GnnCase g;
    g.name = str(c, "name"); g.op = str(c, "op"); g.kind = str(c, "kind"); g.task = str(c, "task"); g.pool = str(c, "pool"); g.decoder = str(c, "decoder");
    for (const io::Member& kv : c.get("dims")->o) g.dims[kv.first] = kv.second.n;
    for (const io::Member& kv : c.get("arrays")->o) {
      const size_t off = static_cast<size_t>(kv.second.a.at(0).n), cnt = static_cast<size_t>(kv.second.a.at(1).n);
      g.arrays[kv.first].assign(data.begin() + static_cast<long>(off), data.begin() + static_cast<long>(off + cnt));
    }
    if (const io::Json* p = c.get("params")) for (const io::Json& s : p->a) g.params.push_back(s.s);
    if (const io::Json* p = c.get("masks")) for (const io::Json& s : p->a) g.masks.push_back(s.s);
    out.push_back(std::move(g));
  }
  return out;
}

inline std::vector<int32_t> to_ids(const std::vector<float>& v) {
  std::vector<int32_t> r(v.size());
  for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<int32_t>(v[i]);
  return r;
}
inline Tensor tensor_of(std::vector<int64_t> shape, const std::vector<float>& v) {
  if (static_cast<int64_t>(v.size()) != numel_of(shape)) throw std::runtime_error("golden array has the wrong size");
  return Tensor(std::move(shape), v);
}

// max_i |got_i - ref_i| / max(|ref_i|, 1e-2 * max|ref|, 1e-12): relative error with a floor tied to the tensor's scale.
inline double gnn_rel_err(const float* got, const float* ref, size_t n) {
  double scale = 0.0;
  for (size_t i = 0; i < n; ++i) if (std::isfinite(ref[i])) scale = std::max<double>(scale, std::fabs(ref[i]));
  double worst = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = got[i], b = ref[i];
    if (a == b) continue;
    if (!std::isfinite(a) || !std::isfinite(b)) return INFINITY;
    worst = std::max(worst, std::fabs(a - b) / std::max({std::fabs(b), 1e-2 * scale, 1e-12}));
  }
  return worst;
}

// A case turned into a graph: the tensors to bind, the values to read back and what they must equal.
struct GnnRun {
  Graph g;
  int loss = -1;
  std::vector<int> keep;
  std::vector<std::pair<int, Tensor>> params, inputs;
  struct Check { std::string label; int node; bool grad; std::string array; };  // grad: gradient of Param `node`
  std::vector<Check> checks;
  int host_errors = 0;  // mismatches of the host-side edge lists against the PyTorch edge lists
  std::string host_what;
};

inline void host_check(GnnRun& r, bool ok, const std::string& what) {
  if (!ok) { ++r.host_errors; r.host_what += (r.host_what.empty() ? "" : "; ") + what; }
}

inline bool same_ids(const std::vector<int32_t>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) if (static_cast<float>(a[i]) != b[i]) return false;
  return true;
}
inline bool close_weights(const std::vector<float>& a, const std::vector<float>& b, double tol = 1e-5) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) if (std::fabs(a[i] - b[i]) > tol * std::max(1.0f, std::fabs(b[i]))) return false;
  return true;
}

inline GnnRun build_gnn_case(const GnnCase& c) {
  using namespace aic::nn::gnn;
  GnnRun r;
  Graph& g = r.g;
  auto param = [&](int node, const char* ref, const char* grad_ref) {
    r.params.emplace_back(node, tensor_of(g.node(node).shape, c.A(ref)));
    r.checks.push_back({std::string("d") + ref, node, true, grad_ref});
  };
  auto input = [&](int node, const std::vector<float>& v) { r.inputs.emplace_back(node, tensor_of(g.node(node).shape, v)); };
  const std::string& op = c.op;
  if (op == "gcn" || op == "sage" || op == "gat") {
    const int64_t N = c.d("N"), E = c.d("E"), Fin = c.d("Fin");
    const std::vector<int32_t> src = to_ids(c.A("src")), dst = to_ids(c.A("dst"));
    const int x = g.param({N, Fin}, "x");
    param(x, "x", "dx");
    EdgeList el;
    EdgeInputs ei;
    int y = -1;
    if (op == "gcn") {
      const GcnLayer p = gcn_params(g, "conv", Fin, c.d("Fout"), c.d("bias") != 0);
      param(p.w, "W", "dW");
      if (p.bias >= 0) param(p.bias, "b", "db");
      std::vector<float> ew;
      if (c.has("ew")) ew = c.A("ew");
      el = gcn_edges(N, src, dst, c.has("ew") ? &ew : nullptr, c.d("improved") != 0, c.d("add_self_loops") != 0, c.d("normalize") != 0);
      host_check(r, same_ids(el.src, c.A("n_src")) && same_ids(el.dst, c.A("n_dst")), "gcn_edges: edge list differs from torch_geometric's gcn_norm");
      if (c.has("n_w")) host_check(r, close_weights(el.weight, c.A("n_w")), "gcn_edges: normalisation weights differ from gcn_norm");
      ei = edge_inputs(g, N, edge_capacity(Kind::Gcn, N, E), true);
      y = gcn_conv(g, x, p, ei);
    } else if (op == "sage") {
      const bool mx = c.d("max") != 0;
      const SageLayer p = sage_params(g, "conv", Fin, c.d("Fout"), mx, c.d("root") != 0, c.d("normalize") != 0, c.d("bias") != 0);
      param(p.lin_l, "Wl", "dWl");
      if (p.lin_l_bias >= 0) param(p.lin_l_bias, "bl", "dbl");
      if (p.lin_r >= 0) param(p.lin_r, "Wr", "dWr");
      el = sage_edges(N, src, dst, !mx);
      if (!mx) host_check(r, close_weights(el.weight, c.A("m_w")), "sage_edges: mean weights differ");
      ei = edge_inputs(g, N, edge_capacity(Kind::Sage, N, E), !mx);
      y = sage_conv(g, x, p, ei);
    } else {
      const GatLayer p = gat_params(g, "conv", Fin, c.d("C"), c.d("heads"), c.d("concat") != 0, static_cast<float>(c.dims.at("slope")), c.d("bias") != 0);
      param(p.w, "W", "dW");
      param(p.att_src, "att_src", "datt_src");
      param(p.att_dst, "att_dst", "datt_dst");
      if (p.bias >= 0) param(p.bias, "b", "db");
      el = gat_edges(N, src, dst, c.d("add_self_loops") != 0);
      host_check(r, same_ids(el.src, c.A("e_src")) && same_ids(el.dst, c.A("e_dst")), "gat_edges: edge list differs from remove_self_loops + add_self_loops");
      ei = edge_inputs(g, N, edge_capacity(Kind::Gat, N, E), false);
      y = gat_conv(g, x, p, ei);
    }
    for (auto& b : edge_bindings(ei, el)) r.inputs.push_back(std::move(b));
    const int target = g.input(g.node(y).shape, "target");
    input(target, c.A("target"));
    r.loss = g.mse(y, target);
    r.keep = {y};
    r.checks.push_back({"y", y, false, "y"});
  } else if (op == "pool") {
    const int64_t N = c.d("N"), B = c.d("B"), Fd = c.d("F"), kind = c.d("kind");
    const int x = g.param({N, Fd}, "x");
    param(x, "x", "dx");
    const PoolInputs pi = pool_inputs(g, N, B, kind == 1);
    std::vector<int32_t> of_node;
    for (float v : c.A("batch")) if (v >= 0) of_node.push_back(static_cast<int32_t>(v));
    for (auto& b : pool_bindings(pi, of_node)) r.inputs.push_back(std::move(b));
    const int y = kind == 0 ? global_add_pool(g, x, pi) : kind == 1 ? global_mean_pool(g, x, pi) : global_max_pool(g, x, pi);
    const int target = g.input({B, Fd}, "target");
    input(target, c.A("target"));
    r.loss = g.mse(y, target);
    r.keep = {y};
    r.checks.push_back({"y", y, false, "y"});
  } else if (op == "link") {
    const int64_t N = c.d("N"), D = c.d("D"), P = c.d("P");
    const int z = g.param({N, D}, "z");
    param(z, "z", "dz");
    const int ps = g.input({P}, "ps"), pd = g.input({P}, "pd"), tg = g.input({P}, "targets");
    input(ps, c.A("ps")); input(pd, c.A("pd")); input(tg, c.A("targets"));
    int y;
    if (c.d("mlp")) {
      const MlpDecoder dec = mlp_decoder_params(g, "decoder", D, c.d("hidden"));
      param(dec.w1, "w1", "dw1"); param(dec.b1, "b1", "db1"); param(dec.w2, "w2", "dw2"); param(dec.b2, "b2", "db2");
      y = link_logits_mlp(g, z, ps, pd, dec);
    } else {
      y = link_logits_dot(g, z, ps, pd);
    }
    r.loss = g.bce_with_logits(y, tg);
    r.keep = {y};
    r.checks.push_back({"y", y, false, "y"});
    r.checks.push_back({"loss", r.loss, false, "loss"});
  } else if (op == "model") {
    GnnConfig cfg;
    cfg.kind = parse_kind(c.kind);
    cfg.task = parse_task(c.task);
    cfg.nodes = c.d("N");
    cfg.edge_cap = edge_capacity(cfg.kind, cfg.nodes, c.d("E"));
    cfg.in_dim = c.d("in_dim");
    cfg.layers = static_cast<int>(c.d("layers"));
    cfg.hidden = c.d("hidden");
    cfg.heads = static_cast<int>(c.d("heads"));
    cfg.out_heads = static_cast<int>(c.d("out_heads"));
    cfg.out_dim = c.d("out_dim");
    cfg.sage_max = c.d("sage_max") != 0;
    cfg.sage_root = c.d("sage_root") != 0;
    cfg.pool = parse_pool(c.pool);
    cfg.decoder = parse_decoder(c.decoder);
    cfg.decoder_hidden = c.d("dec_hidden");
    cfg.graphs = std::max<int64_t>(c.d("B"), 1);
    cfg.pairs = std::max<int64_t>(c.d("P"), 1);
    cfg.dropout = static_cast<float>(c.dims.at("dropout"));
    cfg.attn_dropout = static_cast<float>(c.dims.at("attn_dropout"));
    GnnModel m = build_model(cfg, !c.masks.empty());
    r.g = std::move(m.g);  // Graph is a plain value type: node ids stay valid
    const GnnModel& mm = m;
    for (const std::string& name : c.params) {
      auto it = mm.params.find(name);
      if (it == mm.params.end()) throw std::runtime_error("model case " + c.name + ": the C++ model has no parameter " + name);
      r.params.emplace_back(it->second, tensor_of(r.g.node(it->second).shape, c.A("p:" + name)));
      r.checks.push_back({"d" + name, it->second, true, "g:" + name});
    }
    if (mm.param_names.size() != c.params.size()) throw std::runtime_error("model case " + c.name + ": parameter count differs (" + std::to_string(mm.param_names.size()) + " vs " + std::to_string(c.params.size()) + ")");
    r.inputs.emplace_back(mm.x, tensor_of(r.g.node(mm.x).shape, c.A("x")));
    const EdgeList el = model_edges(cfg, cfg.nodes, to_ids(c.A("src")), to_ids(c.A("dst")));
    for (auto& b : edge_bindings(mm.edges, el)) r.inputs.push_back(std::move(b));
    if (cfg.task == Task::Graph) {
      std::vector<int32_t> of_node;
      for (float v : c.A("batch")) if (v >= 0) of_node.push_back(static_cast<int32_t>(v));
      for (auto& b : pool_bindings(mm.pool, of_node)) r.inputs.push_back(std::move(b));
    }
    if (cfg.task == Task::Link) {
      r.inputs.emplace_back(mm.pair_src, tensor_of({cfg.pairs}, c.A("ps")));
      r.inputs.emplace_back(mm.pair_dst, tensor_of({cfg.pairs}, c.A("pd")));
      r.inputs.emplace_back(mm.targets, tensor_of({cfg.pairs}, c.A("targets")));
    } else {
      r.inputs.emplace_back(mm.labels, tensor_of(r.g.node(mm.labels).shape, c.A("labels")));
    }
    if (mm.dropouts.size() != c.masks.size()) throw std::runtime_error("model case " + c.name + ": dropout input count differs");
    for (size_t i = 0; i < mm.dropouts.size(); ++i) {
      if (r.g.node(mm.dropouts[i].node).name != c.masks[i]) throw std::runtime_error("model case " + c.name + ": dropout input " + std::to_string(i) + " is " + r.g.node(mm.dropouts[i].node).name + ", expected " + c.masks[i]);
      r.inputs.emplace_back(mm.dropouts[i].node, tensor_of(mm.dropouts[i].shape, c.A("m:" + c.masks[i])));
    }
    r.loss = mm.loss;
    r.keep = {mm.out, mm.embed};
    r.checks.push_back({"out", mm.out, false, "out"});
    r.checks.push_back({"emb", mm.embed, false, "emb"});
    r.checks.push_back({"loss", mm.loss, false, "loss"});
  } else {
    throw std::runtime_error("unknown golden op " + op);
  }
  return r;
}

// CPU runner with the interface evaluate() needs (the GPU test provides the same for AdrenoExecutor).
struct GnnCpuRunner {
  Executor ex;
  GnnCpuRunner(Graph g, int loss, const std::vector<int>& keep) : ex(compile(std::move(g), loss, keep)) {}
  void param(int n, const Tensor& t) { ex.param(n) = t; }
  void input(int n, const Tensor& t) { ex.set_input(n, t); }
  void run() { ex.run(); }
  Tensor read(int n) {
    Tensor t(ex.program().graph.node(n).shape);
    std::copy(ex.value(n), ex.value(n) + t.numel(), t.data());
    return t;
  }
  const Program& program() const { return ex.program(); }
};

// Binds the case, runs it and returns the worst relative error over all checks (INFINITY when a value is missing).
template <class Runner>
double evaluate_gnn_case(const GnnCase& c, GnnRun& r, Runner& run, std::string* worst_label = nullptr) {
  for (auto& [n, t] : r.params) run.param(n, t);
  for (auto& [n, t] : r.inputs) run.input(n, t);
  run.run();
  std::map<int, int> grad_of;
  for (auto& [pn, gn] : run.program().param_grads) grad_of[pn] = gn;
  double worst = 0.0;
  for (const auto& ck : r.checks) {
    int node = ck.node;
    if (ck.grad) {
      auto it = grad_of.find(ck.node);
      if (it == grad_of.end()) { if (worst_label) *worst_label = ck.label + " (no gradient)"; return INFINITY; }
      node = it->second;
    }
    const Tensor got = run.read(node);
    const std::vector<float>& ref = c.A(ck.array);
    if (got.numel() != ref.size()) { if (worst_label) *worst_label = ck.label + " (size)"; return INFINITY; }
    const double e = gnn_rel_err(got.data(), ref.data(), ref.size());
    if (e > worst && worst_label) *worst_label = ck.label;
    worst = std::max(worst, e);
  }
  return worst;
}

}  // namespace aic::test
