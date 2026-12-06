#pragma once
// Graph neural networks on the static graph IR: GCNConv, SAGEConv and GATConv with the semantics of torch_geometric,
// global pooling for batched graphs, a link-prediction decoder, and whole-model builders for node classification, graph
// classification and link prediction. Everything is composed from the existing index ops (gather_rows, scatter_add,
// segment_softmax, segment_max), matmul, the tensor family and the loss family, so forward AND backward run on the CPU
// executor and on the OpenCL executor with no new kernel. Host-side parts (self loops, normalisation weights, padding,
// dropout masks, weight init / safetensors I/O) live here too and need no OpenCL.
//
// Static shapes: a graph is built for N node rows and `edge_cap` edge entries. The edge list reaches the program through
// Inputs (float ids, core/index_ops.h): entries beyond the real edges carry id -1, which every index op skips, so one
// compiled program serves mini-batches of different sizes. edge_cap is always >= 1 (the tensor ops reject empty dims).
//
// ---- what is mirrored from torch_geometric (the reference implementations of tests/data/gnn follow the same source) ----
//  GCNConv(in, out, improved, add_self_loops, normalize, bias):
//    x' = x W^T  (W = lin.weight [out,in], no bias, glorot);  out[i] = sum_{j->i} norm_ji x'[j] + bias  (bias zeros).
//    gcn_norm: when add_self_loops, ALL self loops present in the data are removed and replaced by exactly one loop per
//    node with weight fill_value (1, or 2 when improved) -- unless the data had a self loop at that node, whose own
//    edge weight (1 without edge_weight) is kept instead (add_remaining_self_loops); deg[i] = sum of the weights of the
//    edges INTO i; norm_ji = deg[j]^-1/2 * w_ji * deg[i]^-1/2 with deg 0 -> 0 (so an isolated node without a self loop
//    outputs only the bias). Multi-edges keep their multiplicity. normalize = false: raw edge weights, no self loops.
//    VERSION NOTE (improved): the diagonal weight 2 of `improved` is the documented definition (A + 2I) and what torch_geometric
//    <= 2.2 computes, what every version computes when the edges carry weights, and what its SparseTensor path computes. In
//    torch_geometric 2.3 - 2.8 (sources read, not executed here) gcn_norm calls add_remaining_self_loops BEFORE it creates the unit
//    weights, and add_remaining_self_loops ignores fill_value without weights: GCNConv(improved=True) on a plain edge_index then
//    gives weight-1 loops, i.e. the same as improved=False. This implementation always follows the definition; to match a current
//    PyG GCNConv(improved=True) without edge weights, train with improved = false.
//  SAGEConv(in, out, aggr = mean | max, root_weight, normalize, bias):
//    out[i] = lin_l(aggr_{j->i} x[j]) + lin_r(x[i]) (lin_l has the bias, lin_r none); an empty neighbourhood aggregates to 0
//    (mean and max); neighbours that tie for the max of a feature share its gradient EVENLY (torch scatter_reduce "amax", as PyG's
//    max aggregation; not "the first one gets it all"); duplicate edges count twice in the mean; self loops in the data are ordinary edges; normalize applies
//    F.normalize (L2, eps 1e-12) to the output. lin_l / lin_r use the torch.nn.Linear init (uniform +-1/sqrt(in)).
//    For the mean the layer is evaluated as W (mean x) or mean (W x) -- whichever has the smaller edge tensor; both are the
//    same function (the bias is added once after the aggregation).
//  GATConv(in, out, heads, concat, negative_slope = 0.2, add_self_loops, bias)   (GATv1)
//    h = x lin.weight^T viewed as [N, heads, out]; a_src = sum_c h * att_src, a_dst = sum_c h * att_dst;
//    e_ji = leaky_relu(a_src[j] + a_dst[i]); alpha_ji = softmax of e over the edges INTO i, per head;
//    out[i] = sum_j alpha_ji h[j], heads concatenated or averaged, + bias. With add_self_loops every self loop in the data is
//    removed and one loop per node added (remove_self_loops + add_self_loops); without it the edge list is used as is and a node
//    without incoming edges outputs only the bias. edge_dim / edge features, GATv2 and the residual option are not implemented.
//  Dropout: there is no dropout op; instead the builders can take seeded 0 / 1/(1-p) mask Inputs (make_dropout_mask) on the
//  input of every conv layer, the head, and on the GAT attention coefficients. The same seed gives the same masks everywhere.
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::nn::gnn {

enum class Kind { Gcn, Sage, Gat };
enum class Task { Node, Graph, Link };
enum class Pool { Mean, Max, Sum, MeanMax };
enum class Decoder { Dot, Mlp };

// Deterministic generator shared by dropout masks, weight init, splits and negative sampling (splitmix64: the same stream on
// every platform and compiler).
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed) {}
  uint64_t next() {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }  // [0, 1)
  uint64_t below(uint64_t n) { return n <= 1 ? 0 : next() % n; }  // modulo bias < n / 2^64: irrelevant at graph sizes
};

const char* kind_name(Kind k);
const char* task_name(Task t);
Kind parse_kind(const std::string& s);      // "gcn" | "sage" | "gat"; throws std::runtime_error otherwise
Task parse_task(const std::string& s);      // "node" | "graph" | "link"
Pool parse_pool(const std::string& s);      // "mean" | "max" | "sum" | "meanmax"
Decoder parse_decoder(const std::string& s);  // "dot" | "mlp"
const char* pool_name(Pool p);
const char* decoder_name(Decoder d);

// ---------------------------------------------------------------------------------------------------------------------
// Host side: edge lists
// ---------------------------------------------------------------------------------------------------------------------
struct EdgeList {
  std::vector<int32_t> src, dst;  // a message flows src -> dst
  std::vector<float> weight;      // per-edge multiplier (GCN norm / SAGE mean weight); empty = all ones
  int64_t size() const { return static_cast<int64_t>(src.size()); }
};

// Throws std::runtime_error naming the first edge with an id outside [0, n) (or the length mismatch).
void check_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst);

// Edge list of a GCN layer: self loops and symmetric normalisation as described above. `edge_weight` (one per edge, must be
// finite and >= 0) may be null. Edge order: the original non-loop edges, then one loop per node.
EdgeList gcn_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, const std::vector<float>* edge_weight = nullptr,
                   bool improved = false, bool add_self_loops = true, bool normalize = true);
// SAGE: the edges unchanged; with `mean` the weight of an edge is 1 / (number of edges into its destination).
EdgeList sage_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, bool mean);
// GAT: the edge list the attention softmax runs over (self loops replaced by one per node when add_self_loops).
EdgeList gat_edges(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, bool add_self_loops = true);

// Upper bound of the entries an edge list of `kind` can have for `edges` input edges on `nodes` nodes (always >= 1).
int64_t edge_capacity(Kind kind, int64_t nodes, int64_t edges);

// Graph Inputs of an edge list, and the tensors to bind to them.
struct EdgeInputs {
  int src = -1, dst = -1, weight = -1;  // weight: [cap, 1] Input or -1
  int64_t cap = 0, nodes = 0;
};
EdgeInputs edge_inputs(Graph& g, int64_t nodes, int64_t cap, bool weighted, const std::string& name = "edge");
// (node, tensor) pairs to pass to set_input; ids padded with -1 and weights with 0 up to the capacity. Throws when the list does
// not fit the capacity or the ids leave [0, nodes).
std::vector<std::pair<int, Tensor>> edge_bindings(const EdgeInputs& in, const EdgeList& edges);

// ---------------------------------------------------------------------------------------------------------------------
// Layers (parameters are created in the graph with the torch_geometric names under `name`)
// ---------------------------------------------------------------------------------------------------------------------
struct GcnLayer {
  int w = -1, bias = -1;  // lin.weight [out,in], bias [out] (or -1)
  int64_t in = 0, out = 0;
};
GcnLayer gcn_params(Graph& g, const std::string& name, int64_t in, int64_t out, bool bias = true);
// x[N,in] -> [N,out]; `edges` must carry the weight Input made from gcn_edges.
int gcn_conv(Graph& g, int x, const GcnLayer& p, const EdgeInputs& edges);

struct SageLayer {
  int lin_l = -1, lin_l_bias = -1, lin_r = -1;  // lin_l.weight [out,in], lin_l.bias [out], lin_r.weight [out,in]
  int64_t in = 0, out = 0;
  bool max_aggr = false, normalize = false;
};
SageLayer sage_params(Graph& g, const std::string& name, int64_t in, int64_t out, bool max_aggr = false, bool root_weight = true, bool normalize = false, bool bias = true);
// mean: `edges` must carry the weight Input made from sage_edges(mean = true); max: no weights needed.
int sage_conv(Graph& g, int x, const SageLayer& p, const EdgeInputs& edges);

struct GatLayer {
  int w = -1, att_src = -1, att_dst = -1, bias = -1;  // lin.weight [heads*out, in], att_src / att_dst [1,heads,out], bias [heads*out] or [out]
  int64_t in = 0, out = 0, heads = 1;
  bool concat = true;
  float negative_slope = 0.2f;
};
GatLayer gat_params(Graph& g, const std::string& name, int64_t in, int64_t out, int64_t heads = 1, bool concat = true, float negative_slope = 0.2f, bool bias = true);
// x[N,in] -> [N, heads*out] (concat) or [N, out]. attn_mask (-1 = none): a [E, heads] Input of 0 / 1/(1-p) multiplied onto alpha.
int gat_conv(Graph& g, int x, const GatLayer& p, const EdgeInputs& edges, int attn_mask = -1);

// ---------------------------------------------------------------------------------------------------------------------
// Readout over batched graphs: node i belongs to graph batch[i] (id -1 = padding node), B graphs.
// ---------------------------------------------------------------------------------------------------------------------
struct PoolInputs {
  int batch = -1;      // [N] float graph ids
  int inv_count = -1;  // [B,1] 1 / max(nodes of the graph, 1) (mean pooling) or -1
  int64_t graphs = 0, nodes = 0;
};
PoolInputs pool_inputs(Graph& g, int64_t nodes, int64_t graphs, bool need_inv_count, const std::string& name = "pool");
// (node, tensor) pairs: graph_of_node has one entry per real node (rest of the capacity is padding)
std::vector<std::pair<int, Tensor>> pool_bindings(const PoolInputs& in, const std::vector<int32_t>& graph_of_node);
int global_add_pool(Graph& g, int x, const PoolInputs& p);                 // [N,F] -> [B,F]
int global_mean_pool(Graph& g, int x, const PoolInputs& p);                // needs inv_count
int global_max_pool(Graph& g, int x, const PoolInputs& p);                 // an empty graph pools to 0
int readout(Graph& g, int x, const PoolInputs& p, Pool kind);              // MeanMax = concat(mean, max) -> [B, 2F]

// ---------------------------------------------------------------------------------------------------------------------
// Link prediction decoder: z[N,D] and pair ids [P] -> logits [P]
// ---------------------------------------------------------------------------------------------------------------------
int link_logits_dot(Graph& g, int z, int pair_src, int pair_dst);          // sum_d z[i,d] z[j,d]
struct MlpDecoder { int w1 = -1, b1 = -1, w2 = -1, b2 = -1; int64_t dim = 0, hidden = 0; };
MlpDecoder mlp_decoder_params(Graph& g, const std::string& name, int64_t dim, int64_t hidden);  // decoder.0.* and decoder.2.*
int link_logits_mlp(Graph& g, int z, int pair_src, int pair_dst, const MlpDecoder& d);          // MLP(z_i * z_j): symmetric in (i, j)

// ---------------------------------------------------------------------------------------------------------------------
// Whole models
// ---------------------------------------------------------------------------------------------------------------------
struct GnnConfig {
  Kind kind = Kind::Gcn;
  Task task = Task::Node;
  int64_t nodes = 0;              // rows of x (node capacity; padding rows are zero)
  int64_t edge_cap = 0;           // entries of the edge Inputs (see edge_capacity)
  int64_t in_dim = 0;
  int layers = 2;
  int64_t hidden = 16;            // GCN / SAGE: channels of a hidden layer; GAT: channels PER HEAD (a hidden layer has heads * hidden)
  int heads = 8;                  // GAT hidden layers (concatenated)
  int out_heads = 1;              // GAT last conv layer of the node / link task (averaged)
  int64_t out_dim = 0;            // classes (node, graph) / embedding size (link)
  bool bias = true;
  // GCN
  bool gcn_improved = false, gcn_self_loops = true, gcn_normalize = true;
  // SAGE
  bool sage_max = false, sage_root = true, sage_normalize = false;
  // GAT
  float negative_slope = 0.2f;
  bool gat_self_loops = true;
  // regularisation (only effective when the model is built with dropout inputs)
  float dropout = 0.0f, attn_dropout = 0.0f;
  // graph classification
  int64_t graphs = 0;
  Pool pool = Pool::Mean;
  // link prediction
  int64_t pairs = 0;
  Decoder decoder = Decoder::Dot;
  int64_t decoder_hidden = 32;
  float label_smoothing = 0.0f;   // node / graph cross entropy
  // Preprocessing of the node features that the model was trained with and so expects at prediction time (node / link tasks):
  // every feature row divided by its sum. Not part of the graph the builders make, but stored with the model (gnn_config.json), so
  // that predicting with a model never depends on remembering a flag.
  bool row_normalize = false;
};

struct DropoutInput { int node = -1; std::vector<int64_t> shape; float rate = 0.0f; };

struct GnnModel {
  Graph g;
  GnnConfig cfg;
  int x = -1;                     // [N, in_dim]
  EdgeInputs edges;
  PoolInputs pool;                // graph task
  int labels = -1;                // node: [N], graph: [B] (class ids, -1 = ignore)
  int pair_src = -1, pair_dst = -1, targets = -1;  // link: [P], [P], [P] (1 / 0)
  std::vector<DropoutInput> dropouts;  // mask Inputs (empty when built without dropout)
  std::vector<std::string> param_names;  // in creation order
  std::map<std::string, int> params;     // name -> Param node
  int embed = -1;                 // node embeddings after the last conv layer [N, D]
  int out = -1;                   // logits: node [N,C], graph [B,C], link [P]
  int loss = -1;                  // scalar loss (node / graph: cross entropy over the labelled rows, link: BCE with logits)
};

// Validates the configuration (throws std::runtime_error) and builds the forward graph with its loss. `with_dropout` adds the
// mask Inputs (training programs); evaluation programs are built without them and the same parameter names.
GnnModel build_model(const GnnConfig& cfg, bool with_dropout);

// The edge list the model's layers expect, from the dataset's edges (applies the kind's self-loop / normalisation rules).
EdgeList model_edges(const GnnConfig& cfg, int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, const std::vector<float>* edge_weight = nullptr);

// 0 for dropped entries, 1/(1-rate) for kept ones; the same (seed) always gives the same mask (own splitmix64 stream).
Tensor make_dropout_mask(const std::vector<int64_t>& shape, float rate, uint64_t seed);

// Parameter values by name: torch_geometric / torch.nn.Linear initialisation (glorot for GCN and GAT weights and the attention
// vectors, uniform +-1/sqrt(in) for the SAGE and head / decoder linears, zero biases for GCN / GAT), deterministic in `seed`.
std::vector<std::pair<std::string, Tensor>> init_weights(const GnnModel& m, uint64_t seed);

// ---- persistence: <dir>/gnn_model.safetensors (parameter names as above) + <dir>/gnn_config.json ----
void save_gnn(const std::string& dir, const GnnConfig& cfg, const std::vector<std::pair<std::string, Tensor>>& weights);
// Reads the architecture back (capacities nodes / edge_cap / graphs / pairs are left 0 for the caller). Validates every field.
GnnConfig load_gnn_config(const std::string& dir);
std::map<std::string, Tensor> load_gnn_weights(const std::string& dir);

}  // namespace aic::nn::gnn
