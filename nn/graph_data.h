#pragma once
// Host-side graph data for graph neural networks built from the index ops (gather_rows / scatter_add / segment_*): a
// dataset type, a plain-text loader, GCN normalisation, deterministic neighbour sampling, mini-batch subgraphs with
// relabelled nodes, and a synthetic planted-partition generator for tests. Nothing here needs OpenCL.
//
// Text format "aic-graph 1" (UTF-8, one record per line, '#' starts a comment, blank lines are ignored):
//
//     aic-graph 1
//     nodes <N> features <F> classes <C>
//     n <id> <label> <split> <x_0> ... <x_{F-1}>     one line per node, any order, every id in [0, N) exactly once
//     e <src> <dst>                                  any number of directed edges (a message flows src -> dst)
//
// <label> is a class in [0, C) or '-' (unlabelled, stored as -1). <split> is train | val | test | none. Feature values
// are decimal floats (NaN / inf are rejected). For an undirected graph list both directions or call make_undirected().
// Every error (bad header, a node listed twice, an id out of range, a short line, trailing garbage) throws
// std::runtime_error naming the line. The loader allocates in proportion to the text it was given, never to numbers that
// the header merely claims (a header that needs more bytes than the file has is rejected before anything is allocated), and
// rejects N > 2^24, F > 2^16, C > 2^20. load_graph STREAMS the file (nn/line_source.h): its memory is the parsed graph and one
// line, not a copy of the file text. A line may be at most 16 MiB.
//
// How the pieces fit a GCN layer  h' = relu( scatter_add( gather_rows(h W, src) * norm_weight, dst ) ):
//   auto nw = gcn_normalize(N, g.src, g.dst);        // edges incl. self loops + symmetric weights 1/sqrt(d_i d_j)
//   src / dst ids -> Inputs of the graph (float32, see core/index_ops.h); nw.weight -> the edge-weight Input.
// For mini-batches: sample_neighbors() -> Subgraph (nodes relabelled 0..M-1, seeds first), then pad_ids() to the fixed
// number of edges the static graph was built for: the padding id -1 makes the ops skip the extra entries.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/tensor.h"

namespace aic::nn {

struct GraphData {
  int64_t num_nodes = 0, num_features = 0, num_classes = 0;
  std::vector<float> x;                    // [N*F] node features, row-major
  std::vector<int32_t> y;                  // [N] class in [0, C) or -1 (unlabelled)
  std::vector<uint8_t> train, val, test;   // [N] 0/1 masks
  std::vector<int32_t> src, dst;           // directed edges src[k] -> dst[k]
  int64_t num_edges() const { return static_cast<int64_t>(src.size()); }
  void validate() const;                   // throws std::runtime_error when sizes, labels or edge ids are inconsistent
};

GraphData parse_graph(const std::string& text);
GraphData load_graph(const std::string& path);
// The sizes in the header line of a file, read (and validated like load_graph does) without reading the rest: lets a caller refuse a
// graph that cannot fit its memory before a single feature value is parsed. file_bytes: size of the file.
struct GraphHeader {
  int64_t num_nodes = 0, num_features = 0, num_classes = 0;
  uint64_t file_bytes = 0;
};
GraphHeader read_graph_header(const std::string& path);
std::string to_text(const GraphData& g);   // the inverse of parse_graph (round-trips exactly)

// Adds the reverse of every edge that has none (no duplicates are created, nothing is removed).
void make_undirected(GraphData& g);

// In-neighbour lists in CSR form: the sources of the edges into v are indices[indptr[v] .. indptr[v+1]), in edge order.
struct Csr {
  int64_t n = 0;
  std::vector<int64_t> indptr;
  std::vector<int32_t> indices;
  int64_t degree(int64_t v) const { return indptr[static_cast<size_t>(v) + 1] - indptr[static_cast<size_t>(v)]; }
};
Csr in_csr(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst);

// Symmetric GCN normalisation A_hat = D^-1/2 (A + I) D^-1/2 (Kipf & Welling), as message weights: edge src -> dst gets
// 1/sqrt(deg[src] * deg[dst]) with deg[v] = number of edges into v after the self loops are added (PyG's gcn_norm).
// Nodes without a self loop get one (appended after the original edges, in node order); multi-edges keep their multiplicity.
struct WeightedEdges {
  std::vector<int32_t> src, dst;
  std::vector<float> weight;
};
WeightedEdges gcn_normalize(int64_t n, const std::vector<int32_t>& src, const std::vector<int32_t>& dst);

// A sampled mini-batch: `nodes` are global ids (the seeds first, in the given order with duplicates dropped, then the
// sampled neighbours in discovery order); src / dst index into `nodes` (local ids) and carry a message src -> dst.
struct Subgraph {
  std::vector<int32_t> nodes;
  int64_t num_seeds = 0;
  std::vector<int32_t> src, dst;
};
// Uniform fixed fan-out sampling over the in-neighbours: hop h draws fanouts[h] neighbours for every node reached in hop
// h-1 (the seeds for h = 0), without replacement (all of them when the node has fewer), or exactly fanouts[h] draws with
// replacement when `replace` is set (nodes without neighbours draw nothing). A neighbour is added as an edge into the
// node that drew it. Fully determined by `seed` (own splitmix64 generator, identical on every platform). Throws on a seed id
// outside [0, N) or a negative fan-out.
Subgraph sample_neighbors(const Csr& in, const std::vector<int32_t>& seeds, const std::vector<int>& fanouts, uint64_t seed, bool replace = false);
// All edges of `g` whose two endpoints are in `nodes` (global ids, duplicates dropped), relabelled by position in `nodes`.
Subgraph induced_subgraph(const GraphData& g, const std::vector<int32_t>& nodes, int64_t num_seeds = -1);

// Rows of the feature matrix for `nodes`, as [max(rows, nodes.size()), F] with zero padding rows.
Tensor gather_features(const GraphData& g, const std::vector<int32_t>& nodes, int64_t rows = -1);
// Labels of the first `labelled` nodes of `nodes` (typically the seeds), -1 for the rest and for padding: [rows].
Tensor gather_labels(const GraphData& g, const std::vector<int32_t>& nodes, int64_t labelled, int64_t rows = -1);
// Ids as a float tensor of length `length` (>= ids.size()), padded with -1 (the index ops skip padding).
Tensor pad_ids(const std::vector<int32_t>& ids, int64_t length);

// Planted partition (stochastic block model) with Gaussian features: `classes` blocks of `nodes_per_class` nodes; two nodes
// of the same block are linked with probability p_in, of different blocks with p_out (undirected: both directions are
// listed, no self loops); x = signal * center[class] + noise * N(0, 1) with random +-1 class centres. Node ids are
// shuffled across classes, labels are known for all nodes, the split is random (train_frac / val_frac, the rest test).
// O(N^2), N <= 20000. Deterministic in `seed`.
struct PlantedPartition {
  int64_t classes = 3, nodes_per_class = 40, features = 8;
  double p_in = 0.12, p_out = 0.01;
  double signal = 0.5, noise = 1.0;
  double train_frac = 0.25, val_frac = 0.25;
  uint64_t seed = 1;
};
GraphData make_planted_partition(const PlantedPartition& opt);

}  // namespace aic::nn
