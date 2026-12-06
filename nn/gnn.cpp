#include "nn/gnn.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "core/index_ops.h"
#include "io/json.h"
#include "io/safetensors.h"

namespace aic::nn::gnn {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }
void need(bool ok, const std::string& m) { if (!ok) fail(m); }
std::string sh(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
int id32(int64_t v) { return static_cast<int>(v); }

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  return h;
}

const std::vector<int64_t>& shape_of(const Graph& g, int node) { return g.node(node).shape; }

}  // namespace

// ---- names ------------------------------------------------------------------------------------------------------------
const char* kind_name(Kind k) { return k == Kind::Gcn ? "gcn" : k == Kind::Sage ? "sage" : "gat"; }
const char* task_name(Task t) { return t == Task::Node ? "node" : t == Task::Graph ? "graph" : "link"; }
const char* pool_name(Pool p) { return p == Pool::Mean ? "mean" : p == Pool::Max ? "max" : p == Pool::Sum ? "sum" : "meanmax"; }
const char* decoder_name(Decoder d) { return d == Decoder::Dot ? "dot" : "mlp"; }
Kind parse_kind(const std::string& s) {
  if (s == "gcn") return Kind::Gcn;
  if (s == "sage") return Kind::Sage;
  if (s == "gat") return Kind::Gat;
  fail("unknown GNN model '" + s + "' (expected gcn, sage or gat)");
}
Task parse_task(const std::string& s) {
  if (s == "node") return Task::Node;
  if (s == "graph") return Task::Graph;
  if (s == "link") return Task::Link;
  fail("unknown task '" + s + "' (expected node, graph or link)");
}
Pool parse_pool(const std::string& s) {
  if (s == "mean") return Pool::Mean;
  if (s == "max") return Pool::Max;
  if (s == "sum" || s == "add") return Pool::Sum;
  if (s == "meanmax") return Pool::MeanMax;
  fail("unknown pooling '" + s + "' (expected mean, max, sum or meanmax)");
}
Decoder parse_decoder(const std::string& s) {
  if (s == "dot") return Decoder::Dot;
  if (s == "mlp") return Decoder::Mlp;
  fail("unknown link decoder '" + s + "' (expected dot or mlp)");
}

// ---- host edge lists --------------------------------------------------------------------------------------------------
void check_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst) {
  need(src.size() == dst.size(), "edge lists differ in length (" + std::to_string(src.size()) + " sources, " + std::to_string(dst.size()) + " destinations)");
  need(n >= 0 && n <= kMaxIndexExtent, "node count " + std::to_string(n) + " is outside [0, 2^24]");
  for (size_t k = 0; k < src.size(); ++k)
    if (src[k] < 0 || src[k] >= n || dst[k] < 0 || dst[k] >= n)
      fail("edge " + std::to_string(k) + " (" + std::to_string(src[k]) + " -> " + std::to_string(dst[k]) + ") has an endpoint outside the node range [0, " + std::to_string(n) + ")");
}

EdgeList gcn_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, const std::vector<float>* ew, bool improved, bool add_self_loops, bool normalize) {
  check_edges(n, src, dst);
  const size_t E = src.size();
  if (ew) {
    need(ew->size() == E, "edge_weight has " + std::to_string(ew->size()) + " entries for " + std::to_string(E) + " edges");
    for (size_t e = 0; e < E; ++e) need(std::isfinite((*ew)[e]) && (*ew)[e] >= 0.0f, "edge_weight[" + std::to_string(e) + "] must be finite and >= 0");
  }
  auto weight = [&](size_t e) { return ew ? static_cast<double>((*ew)[e]) : 1.0; };
  EdgeList out;
  if (!normalize) {  // GCNConv(normalize=False): the edges and their raw weights, no self loops
    out.src = src; out.dst = dst;
    out.weight.resize(E);
    for (size_t e = 0; e < E; ++e) out.weight[e] = static_cast<float>(weight(e));
    return out;
  }
  std::vector<double> w;
  w.reserve(E + static_cast<size_t>(n));
  if (add_self_loops) {
    // add_remaining_self_loops: every data self loop is dropped, one loop per node is appended, weighted by the weight of the
    // last self loop the node had in the data, else by fill_value (2 when improved; see the version note in nn/gnn.h).
    std::vector<double> loop(static_cast<size_t>(n), improved ? 2.0 : 1.0);
    for (size_t e = 0; e < E; ++e) if (src[e] == dst[e]) loop[static_cast<size_t>(src[e])] = weight(e);
    for (size_t e = 0; e < E; ++e) if (src[e] != dst[e]) { out.src.push_back(src[e]); out.dst.push_back(dst[e]); w.push_back(weight(e)); }
    for (int64_t i = 0; i < n; ++i) { out.src.push_back(static_cast<int32_t>(i)); out.dst.push_back(static_cast<int32_t>(i)); w.push_back(loop[static_cast<size_t>(i)]); }
  } else {
    out.src = src; out.dst = dst;
    for (size_t e = 0; e < E; ++e) w.push_back(weight(e));
  }
  std::vector<double> deg(static_cast<size_t>(n), 0.0);
  for (size_t e = 0; e < w.size(); ++e) deg[static_cast<size_t>(out.dst[e])] += w[e];
  for (double& d : deg) d = d > 0.0 ? 1.0 / std::sqrt(d) : 0.0;  // deg^-1/2 with inf -> 0
  out.weight.resize(w.size());
  for (size_t e = 0; e < w.size(); ++e) out.weight[e] = static_cast<float>(deg[static_cast<size_t>(out.src[e])] * w[e] * deg[static_cast<size_t>(out.dst[e])]);
  return out;
}

EdgeList sage_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, bool mean) {
  check_edges(n, src, dst);
  EdgeList out;
  out.src = src; out.dst = dst;
  if (mean) {
    std::vector<int64_t> deg(static_cast<size_t>(n), 0);
    for (int32_t d : dst) ++deg[static_cast<size_t>(d)];
    out.weight.resize(src.size());
    for (size_t e = 0; e < src.size(); ++e) out.weight[e] = static_cast<float>(1.0 / static_cast<double>(deg[static_cast<size_t>(dst[e])]));
  }
  return out;
}

EdgeList gat_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, bool add_self_loops) {
  check_edges(n, src, dst);
  EdgeList out;
  if (!add_self_loops) { out.src = src; out.dst = dst; return out; }
  for (size_t e = 0; e < src.size(); ++e) if (src[e] != dst[e]) { out.src.push_back(src[e]); out.dst.push_back(dst[e]); }
  for (int64_t i = 0; i < n; ++i) { out.src.push_back(static_cast<int32_t>(i)); out.dst.push_back(static_cast<int32_t>(i)); }
  return out;
}

int64_t edge_capacity(Kind kind, int64_t nodes, int64_t edges) {
  const int64_t cap = kind == Kind::Sage ? edges : edges + nodes;
  return std::max<int64_t>(cap, 1);
}

EdgeInputs edge_inputs(Graph& g, int64_t nodes, int64_t cap, bool weighted, const std::string& name) {
  need(nodes >= 1 && nodes <= kMaxIndexExtent, "edge_inputs: the node count must be in [1, 2^24], got " + std::to_string(nodes));
  need(cap >= 1 && cap <= kMaxIndexExtent, "edge_inputs: the edge capacity must be in [1, 2^24], got " + std::to_string(cap));
  EdgeInputs e;
  e.cap = cap; e.nodes = nodes;
  e.src = g.input({cap}, name + "_src");
  e.dst = g.input({cap}, name + "_dst");
  if (weighted) e.weight = g.input({cap, 1}, name + "_weight");
  return e;
}

std::vector<std::pair<int, Tensor>> edge_bindings(const EdgeInputs& in, const EdgeList& el) {
  check_edges(in.nodes, el.src, el.dst);
  need(el.size() <= in.cap, "edge list has " + std::to_string(el.size()) + " entries but the program was built for " + std::to_string(in.cap));
  need(el.weight.empty() || el.weight.size() == el.src.size(), "edge list weights do not match the edges");
  std::vector<std::pair<int, Tensor>> out;
  Tensor s({in.cap}, -1.0f), d({in.cap}, -1.0f);
  for (size_t e = 0; e < el.src.size(); ++e) { s[e] = static_cast<float>(el.src[e]); d[e] = static_cast<float>(el.dst[e]); }
  out.emplace_back(in.src, std::move(s));
  out.emplace_back(in.dst, std::move(d));
  if (in.weight >= 0) {
    Tensor w({in.cap, 1}, 0.0f);
    for (size_t e = 0; e < el.src.size(); ++e) w[e] = el.weight.empty() ? 1.0f : el.weight[e];
    out.emplace_back(in.weight, std::move(w));
  }
  return out;
}

// ---- layers -----------------------------------------------------------------------------------------------------------
namespace {
void check_x(const Graph& g, int x, int64_t in, const EdgeInputs& e, const char* who) {
  const auto& s = shape_of(g, x);
  need(s.size() == 2 && s[0] == e.nodes && s[1] == in,
       std::string(who) + ": x must be [" + std::to_string(e.nodes) + "," + std::to_string(in) + "], got " + sh(s));
}
}  // namespace

GcnLayer gcn_params(Graph& g, const std::string& name, int64_t in, int64_t out, bool bias) {
  need(in >= 1 && out >= 1, "gcn_params: dimensions must be positive");
  GcnLayer p;
  p.in = in; p.out = out;
  p.w = g.param({out, in}, name + ".lin.weight");
  if (bias) p.bias = g.param({out}, name + ".bias");
  return p;
}

int gcn_conv(Graph& g, int x, const GcnLayer& p, const EdgeInputs& e) {
  need(e.weight >= 0, "gcn_conv: the edge inputs need a weight Input (build them with weighted = true)");
  check_x(g, x, p.in, e, "gcn_conv");
  const int h = g.matmul(x, p.w, false, true);                                  // [N,out]
  const int msg = g.bmul(g.gather_rows(h, e.src), e.weight);                    // [E,out] * [E,1]
  const int y = g.scatter_add(msg, e.dst, id32(e.nodes));                       // sum over the edges into each node
  return p.bias >= 0 ? g.add_bias(y, p.bias) : y;
}

SageLayer sage_params(Graph& g, const std::string& name, int64_t in, int64_t out, bool max_aggr, bool root_weight, bool normalize, bool bias) {
  need(in >= 1 && out >= 1, "sage_params: dimensions must be positive");
  SageLayer p;
  p.in = in; p.out = out; p.max_aggr = max_aggr; p.normalize = normalize;
  p.lin_l = g.param({out, in}, name + ".lin_l.weight");
  if (bias) p.lin_l_bias = g.param({out}, name + ".lin_l.bias");
  if (root_weight) p.lin_r = g.param({out, in}, name + ".lin_r.weight");
  return p;
}

int sage_conv(Graph& g, int x, const SageLayer& p, const EdgeInputs& e) {
  check_x(g, x, p.in, e, "sage_conv");
  const int n = id32(e.nodes);
  int y;
  if (p.max_aggr) {
    y = g.matmul(g.segment_max(g.gather_rows(x, e.src), e.dst, n), p.lin_l, false, true);
  } else {
    need(e.weight >= 0, "sage_conv: mean aggregation needs the weight Input of sage_edges(mean = true)");
    if (p.in <= p.out) y = g.matmul(g.scatter_add(g.bmul(g.gather_rows(x, e.src), e.weight), e.dst, n), p.lin_l, false, true);
    else y = g.scatter_add(g.bmul(g.gather_rows(g.matmul(x, p.lin_l, false, true), e.src), e.weight), e.dst, n);  // W mean(x) = mean(W x)
  }
  if (p.lin_l_bias >= 0) y = g.add_bias(y, p.lin_l_bias);
  if (p.lin_r >= 0) y = g.add(y, g.matmul(x, p.lin_r, false, true));
  if (p.normalize) y = g.l2_normalize(y, 1e-12f);
  return y;
}

GatLayer gat_params(Graph& g, const std::string& name, int64_t in, int64_t out, int64_t heads, bool concat, float negative_slope, bool bias) {
  need(in >= 1 && out >= 1 && heads >= 1, "gat_params: dimensions must be positive");
  GatLayer p;
  p.in = in; p.out = out; p.heads = heads; p.concat = concat; p.negative_slope = negative_slope;
  p.w = g.param({heads * out, in}, name + ".lin.weight");
  p.att_src = g.param({1, heads, out}, name + ".att_src");
  p.att_dst = g.param({1, heads, out}, name + ".att_dst");
  if (bias) p.bias = g.param({concat ? heads * out : out}, name + ".bias");
  return p;
}

int gat_conv(Graph& g, int x, const GatLayer& p, const EdgeInputs& e, int attn_mask) {
  check_x(g, x, p.in, e, "gat_conv");
  const int64_t N = e.nodes, E = e.cap, H = p.heads, C = p.out;
  const int h = g.matmul(x, p.w, false, true);                                          // [N,H*C]
  const int h3 = g.reshape(h, {N, H, C});
  const int a_src = g.reduce_sum(g.bmul(h3, p.att_src), {2}, false);                     // [N,H]
  const int a_dst = g.reduce_sum(g.bmul(h3, p.att_dst), {2}, false);
  const int logit = g.leaky_relu(g.add(g.gather_rows(a_src, e.src), g.gather_rows(a_dst, e.dst)), p.negative_slope);  // [E,H]
  int alpha = g.segment_softmax(logit, e.dst, id32(N));                                  // softmax over the edges into each node
  if (attn_mask >= 0) {
    need(shape_of(g, attn_mask) == std::vector<int64_t>({E, H}), "gat_conv: the attention mask must be [" + std::to_string(E) + "," + std::to_string(H) + "]");
    alpha = g.mul(alpha, attn_mask);
  }
  const int hj = g.reshape(g.gather_rows(h, e.src), {E, H, C});                          // source features per edge
  const int msg = g.reshape(g.bmul(hj, g.reshape(alpha, {E, H, 1})), {E, H * C});
  int y = g.scatter_add(msg, e.dst, id32(N));                                            // [N,H*C]
  if (!p.concat) y = g.reduce_mean(g.reshape(y, {N, H, C}), {1}, false);                 // [N,C]
  return p.bias >= 0 ? g.add_bias(y, p.bias) : y;
}

// ---- pooling ----------------------------------------------------------------------------------------------------------
PoolInputs pool_inputs(Graph& g, int64_t nodes, int64_t graphs, bool need_inv_count, const std::string& name) {
  need(nodes >= 1 && nodes <= kMaxIndexExtent && graphs >= 1 && graphs <= kMaxIndexExtent, "pool_inputs: node and graph counts must be in [1, 2^24]");
  PoolInputs p;
  p.nodes = nodes; p.graphs = graphs;
  p.batch = g.input({nodes}, name + "_batch");
  if (need_inv_count) p.inv_count = g.input({graphs, 1}, name + "_inv_count");
  return p;
}

std::vector<std::pair<int, Tensor>> pool_bindings(const PoolInputs& in, const std::vector<int32_t>& graph_of_node) {
  need(static_cast<int64_t>(graph_of_node.size()) <= in.nodes, "pool_bindings: " + std::to_string(graph_of_node.size()) + " nodes exceed the capacity " + std::to_string(in.nodes));
  Tensor b({in.nodes}, -1.0f);
  std::vector<int64_t> count(static_cast<size_t>(in.graphs), 0);
  for (size_t i = 0; i < graph_of_node.size(); ++i) {
    const int32_t id = graph_of_node[i];
    need(id >= 0 && id < in.graphs, "pool_bindings: node " + std::to_string(i) + " is assigned to graph " + std::to_string(id) + " outside [0, " + std::to_string(in.graphs) + ")");
    b[i] = static_cast<float>(id);
    ++count[static_cast<size_t>(id)];
  }
  std::vector<std::pair<int, Tensor>> out;
  out.emplace_back(in.batch, std::move(b));
  if (in.inv_count >= 0) {
    Tensor c({in.graphs, 1});
    for (int64_t k = 0; k < in.graphs; ++k) c[static_cast<size_t>(k)] = 1.0f / static_cast<float>(std::max<int64_t>(count[static_cast<size_t>(k)], 1));
    out.emplace_back(in.inv_count, std::move(c));
  }
  return out;
}

int global_add_pool(Graph& g, int x, const PoolInputs& p) {
  need(shape_of(g, x).size() == 2 && shape_of(g, x)[0] == p.nodes, "global pool: x must have one row per node");
  return g.scatter_add(x, p.batch, id32(p.graphs));
}
int global_mean_pool(Graph& g, int x, const PoolInputs& p) {
  need(p.inv_count >= 0, "global_mean_pool: the pool inputs need inv_count");
  return g.bmul(global_add_pool(g, x, p), p.inv_count);
}
int global_max_pool(Graph& g, int x, const PoolInputs& p) {
  need(shape_of(g, x).size() == 2 && shape_of(g, x)[0] == p.nodes, "global pool: x must have one row per node");
  return g.segment_max(x, p.batch, id32(p.graphs));
}
int readout(Graph& g, int x, const PoolInputs& p, Pool kind) {
  switch (kind) {
    case Pool::Mean: return global_mean_pool(g, x, p);
    case Pool::Max: return global_max_pool(g, x, p);
    case Pool::Sum: return global_add_pool(g, x, p);
    case Pool::MeanMax: return g.concat({global_mean_pool(g, x, p), global_max_pool(g, x, p)}, 1);
  }
  fail("readout: bad pooling kind");
}

// ---- link decoder -----------------------------------------------------------------------------------------------------
namespace {
int pair_product(Graph& g, int z, int ps, int pd) {
  need(shape_of(g, z).size() == 2, "link decoder: z must be [N,D]");
  need(shape_of(g, ps).size() == 1 && shape_of(g, ps) == shape_of(g, pd), "link decoder: pair_src / pair_dst must be [P] Inputs of the same length");
  return g.mul(g.gather_rows(z, ps), g.gather_rows(z, pd));  // [P,D]
}
}  // namespace

int link_logits_dot(Graph& g, int z, int pair_src, int pair_dst) { return g.reduce_sum(pair_product(g, z, pair_src, pair_dst), {1}, false); }

MlpDecoder mlp_decoder_params(Graph& g, const std::string& name, int64_t dim, int64_t hidden) {
  need(dim >= 1 && hidden >= 1, "mlp_decoder_params: dimensions must be positive");
  MlpDecoder d;
  d.dim = dim; d.hidden = hidden;
  d.w1 = g.param({hidden, dim}, name + ".0.weight");
  d.b1 = g.param({hidden}, name + ".0.bias");
  d.w2 = g.param({1, hidden}, name + ".2.weight");
  d.b2 = g.param({1}, name + ".2.bias");
  return d;
}

int link_logits_mlp(Graph& g, int z, int pair_src, int pair_dst, const MlpDecoder& d) {
  const int prod = pair_product(g, z, pair_src, pair_dst);
  const int hid = g.relu(g.add_bias(g.matmul(prod, d.w1, false, true), d.b1));
  const int logit = g.add_bias(g.matmul(hid, d.w2, false, true), d.b2);  // [P,1]
  return g.reshape(logit, {shape_of(g, pair_src)[0]});
}

// ---- dropout masks ----------------------------------------------------------------------------------------------------
Tensor make_dropout_mask(const std::vector<int64_t>& shape, float rate, uint64_t seed) {
  need(rate >= 0.0f && rate < 1.0f, "dropout rate must be in [0, 1), got " + std::to_string(rate));
  Tensor t(shape, 1.0f);
  if (rate == 0.0f) return t;
  Rng rng(seed);
  const float keep = 1.0f / (1.0f - rate);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = rng.uniform() < static_cast<double>(rate) ? 0.0f : keep;
  return t;
}

// ---- models -----------------------------------------------------------------------------------------------------------
namespace {

void validate(const GnnConfig& c) {
  need(c.nodes >= 1 && c.nodes <= kMaxIndexExtent, "GnnConfig.nodes must be in [1, 2^24], got " + std::to_string(c.nodes));
  need(c.edge_cap >= 1 && c.edge_cap <= kMaxIndexExtent, "GnnConfig.edge_cap must be in [1, 2^24], got " + std::to_string(c.edge_cap));
  need(c.in_dim >= 1 && c.in_dim <= 65536, "GnnConfig.in_dim must be in [1, 65536], got " + std::to_string(c.in_dim));
  need(c.layers >= 1 && c.layers <= 32, "GnnConfig.layers must be in [1, 32], got " + std::to_string(c.layers));
  need(c.hidden >= 1 && c.hidden <= 65536, "GnnConfig.hidden must be in [1, 65536], got " + std::to_string(c.hidden));
  need(c.heads >= 1 && c.heads <= 64 && c.out_heads >= 1 && c.out_heads <= 64, "GnnConfig.heads / out_heads must be in [1, 64]");
  need(c.out_dim >= 1 && c.out_dim <= 65536, "GnnConfig.out_dim must be in [1, 65536], got " + std::to_string(c.out_dim));
  need(c.dropout >= 0.0f && c.dropout < 1.0f && c.attn_dropout >= 0.0f && c.attn_dropout < 1.0f, "dropout rates must be in [0, 1)");
  need(c.label_smoothing >= 0.0f && c.label_smoothing <= 1.0f, "label_smoothing must be in [0, 1]");
  need(c.negative_slope >= 0.0f && c.negative_slope < 1e6f, "negative_slope must be >= 0");
  if (c.task == Task::Graph) need(c.graphs >= 1 && c.graphs <= kMaxIndexExtent, "GnnConfig.graphs must be in [1, 2^24] for graph classification");
  if (c.task == Task::Link) {
    need(c.pairs >= 1 && c.pairs <= kMaxIndexExtent, "GnnConfig.pairs must be in [1, 2^24] for link prediction");
    need(c.decoder_hidden >= 1 && c.decoder_hidden <= 65536, "GnnConfig.decoder_hidden must be in [1, 65536]");
  }
}

struct Registry {
  GnnModel& m;
  void add(int node) {
    const std::string& name = m.g.node(node).name;
    m.params[name] = node;
    m.param_names.push_back(name);
  }
};

}  // namespace

EdgeList model_edges(const GnnConfig& c, int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, const std::vector<float>* ew) {
  switch (c.kind) {
    case Kind::Gcn: return gcn_edges(n, src, dst, ew, c.gcn_improved, c.gcn_self_loops, c.gcn_normalize);
    case Kind::Sage: need(ew == nullptr, "SAGEConv takes no edge weights"); return sage_edges(n, src, dst, !c.sage_max);
    case Kind::Gat: need(ew == nullptr, "GATConv takes no edge weights"); return gat_edges(n, src, dst, c.gat_self_loops);
  }
  fail("model_edges: bad kind");
}

GnnModel build_model(const GnnConfig& c, bool with_dropout) {
  validate(c);
  GnnModel m;
  m.cfg = c;
  Graph& g = m.g;
  Registry reg{m};
  const int64_t N = c.nodes;
  m.x = g.input({N, c.in_dim}, "x");
  const bool weighted = c.kind == Kind::Gcn || (c.kind == Kind::Sage && !c.sage_max);
  m.edges = edge_inputs(g, N, c.edge_cap, weighted);
  if (c.task == Task::Graph) m.pool = pool_inputs(g, N, c.graphs, c.pool == Pool::Mean || c.pool == Pool::MeanMax);

  auto drop = [&](int v, const std::string& name, float rate) {
    if (!with_dropout || rate <= 0.0f) return v;
    DropoutInput d;
    d.shape = g.node(v).shape;
    d.rate = rate;
    d.node = g.input(d.shape, name);
    m.dropouts.push_back(d);
    return g.mul(v, d.node);
  };
  auto activate = [&](int v) { return c.kind == Kind::Gat ? g.elu(v, 1.0f) : g.relu(v); };

  // channel plan: node / link tasks end the conv stack in out_dim channels (the last GAT layer averages out_heads heads),
  // graph classification keeps `hidden` (x heads) channels through every layer and classifies after the readout
  const bool last_is_output = c.task != Task::Graph;
  int cur = m.x;
  int64_t cur_dim = c.in_dim;
  for (int l = 0; l < c.layers; ++l) {
    const bool last = l == c.layers - 1;
    const std::string name = "convs." + std::to_string(l);
    const bool is_out = last && last_is_output;
    const int in_v = drop(cur, "drop." + std::to_string(l), c.dropout);
    int64_t out_dim = 0;
    switch (c.kind) {
      case Kind::Gcn: {
        out_dim = is_out ? c.out_dim : c.hidden;
        const GcnLayer p = gcn_params(g, name, cur_dim, out_dim, c.bias);
        reg.add(p.w); if (p.bias >= 0) reg.add(p.bias);
        cur = gcn_conv(g, in_v, p, m.edges);
        break;
      }
      case Kind::Sage: {
        out_dim = is_out ? c.out_dim : c.hidden;
        const SageLayer p = sage_params(g, name, cur_dim, out_dim, c.sage_max, c.sage_root, c.sage_normalize, c.bias);
        reg.add(p.lin_l); if (p.lin_l_bias >= 0) reg.add(p.lin_l_bias); if (p.lin_r >= 0) reg.add(p.lin_r);
        cur = sage_conv(g, in_v, p, m.edges);
        break;
      }
      case Kind::Gat: {
        const int64_t heads = is_out ? c.out_heads : c.heads;
        const int64_t per_head = is_out ? c.out_dim : c.hidden;
        const bool concat = !is_out;
        out_dim = concat ? heads * per_head : per_head;
        const GatLayer p = gat_params(g, name, cur_dim, per_head, heads, concat, c.negative_slope, c.bias);
        reg.add(p.w); reg.add(p.att_src); reg.add(p.att_dst); if (p.bias >= 0) reg.add(p.bias);
        int mask = -1;
        if (with_dropout && c.attn_dropout > 0.0f) {
          DropoutInput d;
          d.shape = {c.edge_cap, heads};
          d.rate = c.attn_dropout;
          d.node = g.input(d.shape, "attn_drop." + std::to_string(l));
          m.dropouts.push_back(d);
          mask = d.node;
        }
        cur = gat_conv(g, in_v, p, m.edges, mask);
        break;
      }
    }
    cur_dim = out_dim;
    if (!is_out) cur = activate(cur);
  }
  m.embed = cur;

  switch (c.task) {
    case Task::Node:
      m.out = cur;
      m.labels = g.input({N}, "labels");
      m.loss = g.softmax_ce_ls(m.out, m.labels, c.label_smoothing);
      break;
    case Task::Graph: {
      int pooled = readout(g, cur, m.pool, c.pool);
      const int64_t pd = c.pool == Pool::MeanMax ? 2 * cur_dim : cur_dim;
      pooled = drop(pooled, "drop.head", c.dropout);
      const int hw = g.param({c.out_dim, pd}, "head.weight"), hb = g.param({c.out_dim}, "head.bias");
      reg.add(hw); reg.add(hb);
      m.out = g.add_bias(g.matmul(pooled, hw, false, true), hb);
      m.labels = g.input({c.graphs}, "labels");
      m.loss = g.softmax_ce_ls(m.out, m.labels, c.label_smoothing);
      break;
    }
    case Task::Link: {
      m.pair_src = g.input({c.pairs}, "pair_src");
      m.pair_dst = g.input({c.pairs}, "pair_dst");
      m.targets = g.input({c.pairs}, "targets");
      if (c.decoder == Decoder::Dot) {
        m.out = link_logits_dot(g, cur, m.pair_src, m.pair_dst);
      } else {
        const MlpDecoder d = mlp_decoder_params(g, "decoder", cur_dim, c.decoder_hidden);
        reg.add(d.w1); reg.add(d.b1); reg.add(d.w2); reg.add(d.b2);
        m.out = link_logits_mlp(g, cur, m.pair_src, m.pair_dst, d);
      }
      m.loss = g.bce_with_logits(m.out, m.targets);
      break;
    }
  }
  return m;
}

// ---- initialisation ---------------------------------------------------------------------------------------------------
namespace {
Tensor uniform_tensor(const std::vector<int64_t>& shape, double bound, Rng& rng) {
  Tensor t(shape);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>((2.0 * rng.uniform() - 1.0) * bound);
  return t;
}
bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::char_traits<char>::length(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
}  // namespace

std::vector<std::pair<std::string, Tensor>> init_weights(const GnnModel& m, uint64_t seed) {
  std::vector<std::pair<std::string, Tensor>> out;
  for (const std::string& name : m.param_names) {
    const std::vector<int64_t>& s = m.g.node(m.params.at(name)).shape;
    Rng rng(seed ^ (fnv1a(name) * 0x9E3779B97F4A7C15ull));
    Tensor t;
    if (ends_with(name, ".lin.weight")) {                 // glorot: GCN and GAT linear maps ([out,in])
      t = uniform_tensor(s, std::sqrt(6.0 / static_cast<double>(s[0] + s[1])), rng);
    } else if (ends_with(name, ".att_src") || ends_with(name, ".att_dst")) {  // glorot over the last two dims of [1,H,C]
      t = uniform_tensor(s, std::sqrt(6.0 / static_cast<double>(s[1] + s[2])), rng);
    } else if (ends_with(name, ".weight")) {              // torch.nn.Linear: kaiming_uniform(a = sqrt(5)) = U(+-1/sqrt(fan_in))
      t = uniform_tensor(s, 1.0 / std::sqrt(static_cast<double>(s[1])), rng);
    } else if (ends_with(name, "lin_l.bias") || ends_with(name, "head.bias") || ends_with(name, "decoder.0.bias") || ends_with(name, "decoder.2.bias")) {
      // torch.nn.Linear bias: U(+-1/sqrt(fan_in)); fan_in = the input width of the matching weight
      std::string wname = name.substr(0, name.size() - 4) + "weight";
      const double fan_in = static_cast<double>(m.g.node(m.params.at(wname)).shape[1]);
      t = uniform_tensor(s, 1.0 / std::sqrt(fan_in), rng);
    } else {                                              // GCN / GAT conv bias: zeros
      t = Tensor(s, 0.0f);
    }
    out.emplace_back(name, std::move(t));
  }
  return out;
}

// ---- persistence ------------------------------------------------------------------------------------------------------
void save_gnn(const std::string& dir, const GnnConfig& c, const std::vector<std::pair<std::string, Tensor>>& weights) {
  std::filesystem::create_directories(dir);
  io::write_safetensors(dir + "/gnn_model.safetensors", weights);
  std::ofstream f(dir + "/gnn_config.json");
  if (!f) fail("cannot write " + dir + "/gnn_config.json");
  f << "{\n  \"format\": \"aic-gnn\",\n  \"version\": 1,\n"
    << "  \"model\": \"" << kind_name(c.kind) << "\",\n  \"task\": \"" << task_name(c.task) << "\",\n"
    << "  \"in_dim\": " << c.in_dim << ",\n  \"layers\": " << c.layers << ",\n  \"hidden\": " << c.hidden << ",\n"
    << "  \"heads\": " << c.heads << ",\n  \"out_heads\": " << c.out_heads << ",\n  \"out_dim\": " << c.out_dim << ",\n"
    << "  \"bias\": " << (c.bias ? 1 : 0) << ",\n"
    << "  \"gcn_improved\": " << (c.gcn_improved ? 1 : 0) << ",\n  \"gcn_self_loops\": " << (c.gcn_self_loops ? 1 : 0) << ",\n  \"gcn_normalize\": " << (c.gcn_normalize ? 1 : 0) << ",\n"
    << "  \"sage_aggr\": \"" << (c.sage_max ? "max" : "mean") << "\",\n  \"sage_root\": " << (c.sage_root ? 1 : 0) << ",\n  \"sage_normalize\": " << (c.sage_normalize ? 1 : 0) << ",\n"
    << "  \"negative_slope\": " << c.negative_slope << ",\n  \"gat_self_loops\": " << (c.gat_self_loops ? 1 : 0) << ",\n"
    << "  \"pool\": \"" << pool_name(c.pool) << "\",\n  \"decoder\": \"" << decoder_name(c.decoder) << "\",\n  \"decoder_hidden\": " << c.decoder_hidden << ",\n"
    << "  \"row_normalize\": " << (c.row_normalize ? 1 : 0) << "\n}\n";
  if (!f) fail("failed writing " + dir + "/gnn_config.json");
}

GnnConfig load_gnn_config(const std::string& dir) {
  const io::Json j = io::parse_json(io::read_file(dir + "/gnn_config.json"));
  need(j.type == io::Json::Type::Obj, dir + "/gnn_config.json: not a JSON object");
  const io::Json* fmt = j.get("format");
  need(fmt && fmt->type == io::Json::Type::Str && fmt->s == "aic-gnn", dir + "/gnn_config.json: not an aic-gnn config");
  need(j.num("version", 0) == 1, dir + "/gnn_config.json: unsupported version");
  auto str = [&](const char* k) -> std::string {
    const io::Json* v = j.get(k);
    need(v && v->type == io::Json::Type::Str, std::string("gnn_config.json: missing string field '") + k + "'");
    return v->s;
  };
  auto num = [&](const char* k, double lo, double hi) -> int64_t {
    const io::Json* v = j.get(k);
    need(v && v->type == io::Json::Type::Num && std::isfinite(v->n) && v->n == std::floor(v->n), std::string("gnn_config.json: missing integer field '") + k + "'");
    need(v->n >= lo && v->n <= hi, std::string("gnn_config.json: field '") + k + "' = " + std::to_string(v->n) + " is outside [" + std::to_string(static_cast<long long>(lo)) + ", " + std::to_string(static_cast<long long>(hi)) + "]");
    return static_cast<int64_t>(v->n);
  };
  GnnConfig c;
  c.kind = parse_kind(str("model"));
  c.task = parse_task(str("task"));
  c.in_dim = num("in_dim", 1, 65536);
  c.layers = static_cast<int>(num("layers", 1, 32));
  c.hidden = num("hidden", 1, 65536);
  c.heads = static_cast<int>(num("heads", 1, 64));
  c.out_heads = static_cast<int>(num("out_heads", 1, 64));
  c.out_dim = num("out_dim", 1, 65536);
  c.bias = num("bias", 0, 1) != 0;
  c.gcn_improved = num("gcn_improved", 0, 1) != 0;
  c.gcn_self_loops = num("gcn_self_loops", 0, 1) != 0;
  c.gcn_normalize = num("gcn_normalize", 0, 1) != 0;
  const std::string aggr = str("sage_aggr");
  need(aggr == "mean" || aggr == "max", "gnn_config.json: sage_aggr must be mean or max");
  c.sage_max = aggr == "max";
  c.sage_root = num("sage_root", 0, 1) != 0;
  c.sage_normalize = num("sage_normalize", 0, 1) != 0;
  c.negative_slope = static_cast<float>(j.num("negative_slope", 0.2));
  need(std::isfinite(c.negative_slope) && c.negative_slope >= 0.0f && c.negative_slope < 1e6f, "gnn_config.json: bad negative_slope");
  c.gat_self_loops = num("gat_self_loops", 0, 1) != 0;
  c.pool = parse_pool(str("pool"));
  c.decoder = parse_decoder(str("decoder"));
  c.decoder_hidden = num("decoder_hidden", 1, 65536);
  // absent in models saved before the flag existed: those were trained without it being recorded, 0 is what the old CLI default was
  if (j.get("row_normalize")) c.row_normalize = num("row_normalize", 0, 1) != 0;
  return c;
}

std::map<std::string, Tensor> load_gnn_weights(const std::string& dir) {
  io::SafetensorsFile st(dir + "/gnn_model.safetensors");
  std::map<std::string, Tensor> out;
  for (const auto& kv : st.tensors()) out.emplace(kv.first, st.load(kv.first));
  return out;
}

}  // namespace aic::nn::gnn
