#pragma once
// Host-side data for the GNN trainers (engine/graph_train): a set-of-small-graphs file format for graph classification,
// synthetic generators (cycles vs trees, citation-like sparse bag-of-words graphs, both O(size) and deterministic in the seed),
// the link-prediction edge split with negative sampling, batching of small graphs into one static-shape batch, and metrics.
// Node classification and link prediction read the existing "aic-graph 1" files of nn/graph_data.h unchanged.
//
// Text format "aic-graphset 1" (UTF-8, '#' starts a comment, blank lines are ignored), new and independent of aic-graph:
//
//     aic-graphset 1
//     features <F> classes <C>
//     g <label> <split> <n> <m>          one record per graph; <label> is a class in [0, C) or '-'; <split> is train|val|test|none
//     x <v_0> ... <v_{F-1}>              exactly n lines: the node features, in node order 0 .. n-1
//     e <src> <dst>                      exactly m lines: directed edges between the graph's own node ids (list both directions
//                                        for an undirected graph)
//
// The loader is strict about the order (g, then n x-lines, then m e-lines) and never allocates in proportion to numbers that the
// text merely claims: storage grows with the lines actually read (a graph's buffers are sized from its g line only as far as the
// rest of the file could hold them). The file is STREAMED (nn/line_source.h), never read into one string, and the graphs are stored
// with exact capacities, so the memory of a loaded set is GraphSet::host_bytes() plus one line, and a caller can bound it: the
// `max_host_bytes` argument stops the parse with DataTooLarge as soon as the graphs read so far need more. Limits: F <= 2^16,
// C <= 2^20, graphs <= 2^22, nodes in all graphs <= 2^24, edges in all graphs <= 2^24, a line <= 16 MiB. Every error is a
// std::runtime_error naming the line.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nn/gnn.h"
#include "nn/graph_data.h"

namespace aic::nn::gnn {

// ---- graph classification dataset ------------------------------------------------------------------------------------
enum class Split : uint8_t { None = 0, Train = 1, Val = 2, Test = 3 };

struct SmallGraph {
  int64_t n = 0;
  std::vector<float> x;           // [n*F]
  std::vector<int32_t> src, dst;  // local ids
  int32_t label = -1;
  Split split = Split::None;
};
struct GraphSet {
  int64_t features = 0, classes = 0;
  std::vector<SmallGraph> graphs;
  int64_t total_nodes() const;
  int64_t total_edges() const;
  // Bytes this set occupies on the heap: the record array (capacity, not size) plus the three buffers of every graph with the
  // allocator's own bookkeeping (see graph_host_bytes). What the memory planner of engine/graph_train counts for the data.
  uint64_t host_bytes() const;
  void validate() const;  // throws std::runtime_error (sizes, labels, edge ids)
};
// Heap bytes of one graph's buffers (x, src, dst; capacities, not sizes) without its SmallGraph record, and of one heap block of
// `payload` bytes (glibc: 8 bytes of chunk header, 16-byte granularity, 32-byte minimum chunk; other allocators are within the same
// order, the model keeps 16 bytes of header off glibc so that the estimate errs on the large side).
uint64_t heap_block_bytes(uint64_t payload);
uint64_t graph_host_bytes(const SmallGraph& g);

// Thrown by the loaders when `max_host_bytes` is exceeded: what was read so far already needs `bytes`.
struct DataTooLarge : std::runtime_error {
  DataTooLarge(const std::string& what, uint64_t bytes, int64_t graphs, int64_t nodes, int64_t edges)
      : std::runtime_error(what), bytes(bytes), graphs(graphs), nodes(nodes), edges(edges) {}
  uint64_t bytes;
  int64_t graphs, nodes, edges;
};
// max_host_bytes 0 = no limit.
GraphSet parse_graphset(const std::string& text, uint64_t max_host_bytes = 0);
GraphSet load_graphset(const std::string& path, uint64_t max_host_bytes = 0);
std::string to_text(const GraphSet& s);  // inverse of parse_graphset (round-trips exactly)

// Random graphs of two kinds, 50 / 50: class 1 = a ring (cycle) of n nodes, class 0 = a random tree on n nodes (random recursive
// tree, node ids shuffled). Both are undirected (both directions listed). Features are [1, degree / 4]: a constant alone cannot
// separate the classes for the mean / attention aggregators, the degree makes the task solvable by every layer type but still
// needs pooling over the whole graph. Splits are random per graph.
struct CyclesTrees {
  int64_t graphs = 200;
  int min_nodes = 8, max_nodes = 16;
  double train_frac = 0.6, val_frac = 0.2;
  uint64_t seed = 1;
};
GraphSet make_cycles_vs_trees(const CyclesTrees& o);
// NOTE: the degree feature alone separates these classes (all degrees are 2 on a ring, a tree has leaves and hubs): a model that
// ignores the edges but sees [1, degree / 4] scores ~0.97, so this set does not prove that message passing works. Use
// make_agreement_graphs for that.

// Graph classification that NEEDS the edges. Every node has a random colour (one-hot, 2 features, each colour with probability 1/2
// independently of the label); class 1 joins only nodes of the SAME colour ("agreeing" graph), class 0 only nodes of DIFFERENT
// colours. Node counts and the average degree are the same for both classes, and the node features of the two classes are drawn
// from the same distribution, so with the edges removed no model can beat 0.5 -- the label is a property of how the neighbours'
// features relate to a node's own. Undirected (both directions listed), splits random per graph.
struct AgreementGraphs {
  int64_t graphs = 200;
  int min_nodes = 10, max_nodes = 20;
  double avg_degree = 3.0;  // undirected edges per node = avg_degree / 2, no self loops, no duplicates
  double train_frac = 0.6, val_frac = 0.2;
  uint64_t seed = 1;
};
GraphSet make_agreement_graphs(const AgreementGraphs& o);

// Citation-like graph (Cora-sized by default): `classes` blocks, sparse binary bag-of-words features (each node draws
// `words_per_node` words, a `topic_purity` share of them from its class's own slice of the vocabulary), undirected edges with
// the given average degree whose endpoints share the class with probability `homophily`; no self loops, no duplicate edges.
// Planetoid-style split: `train_per_class` nodes per class for training, then `val` and `test` more nodes (clamped to what is
// left). O(N * words + E); deterministic in `seed`.
struct CitationLike {
  int64_t nodes = 2708, classes = 7, features = 1433;
  double avg_degree = 3.9, homophily = 0.81;
  int words_per_node = 18;
  double topic_purity = 0.5;
  int64_t train_per_class = 20, val = 500, test = 1000;
  bool row_normalize = false;  // divide each feature row by its sum (Planetoid's NormalizeFeatures)
  uint64_t seed = 1;
};
GraphData make_citation_like(const CitationLike& o);

// ---- node features ---------------------------------------------------------------------------------------------------
// Every node with no train / val / test flag gets a seeded random split (fractions of the labelled nodes). No-op when any node
// already has a flag. Returns true when it assigned the split.
bool ensure_split(GraphData& g, double train_frac, double val_frac, uint64_t seed);
void row_normalize_features(GraphData& g);  // x_i / sum(x_i) (rows summing to 0 stay 0), as Planetoid's NormalizeFeatures

// ---- link prediction --------------------------------------------------------------------------------------------------
using NodePair = std::pair<int32_t, int32_t>;
struct LinkSplit {
  int64_t nodes = 0;
  std::vector<NodePair> msg_pos;    // positive pairs (u < v) whose edges carry messages during training
  std::vector<NodePair> train_pos;  // positive pairs the loss is computed on (equal to msg_pos unless a disjoint share was asked)
  std::vector<NodePair> val_pos, test_pos;
  std::vector<NodePair> val_neg, test_neg;  // fixed negatives, as many as the positives of the split
  std::vector<uint64_t> known;      // sorted keys u * nodes + v of every positive pair of the graph (all splits)
};
// Unique undirected pairs of the graph's edges (self loops dropped), shuffled with `seed` and split: val_frac / test_frac of them
// are held out, `disjoint_frac` of the rest is used for the loss only and removed from the message-passing edges. Throws when
// the graph has too few edges for a non-empty train / val / test split or too few non-edges for the negatives.
LinkSplit split_links(int64_t nodes, const std::vector<int32_t>& src, const std::vector<int32_t>& dst, double val_frac, double test_frac, double disjoint_frac, uint64_t seed);
// `count` distinct pairs (u < v) that are not in `known` (sorted keys) and not in `exclude` (also sorted, may be empty). Uses
// rejection sampling, or enumerates the non-edges when the graph is dense. Throws when fewer than `count` exist.
std::vector<NodePair> sample_negatives(int64_t nodes, const std::vector<uint64_t>& known, const std::vector<uint64_t>& exclude, size_t count, Rng& rng);
uint64_t pair_key(int64_t nodes, int32_t u, int32_t v);  // key of the unordered pair
// Both directions of every pair as src / dst arrays (the undirected message-passing edge list).
void pairs_to_edges(const std::vector<NodePair>& pairs, std::vector<int32_t>& src, std::vector<int32_t>& dst);

// ---- batching small graphs --------------------------------------------------------------------------------------------
// Capacity of a static-shape batch of `batch_graphs` graphs of the set: the node count and edge-list length of the largest
// possible batch (the sum of the largest graphs), so every batch of the set fits one compiled program.
struct BatchPlan { int64_t graphs = 0, node_cap = 0, edge_cap = 0; };
BatchPlan plan_batches(const GraphSet& s, Kind kind, int64_t batch_graphs);
struct GraphBatch {
  Tensor x;                             // [node_cap, F] (zero padding rows)
  EdgeList edges;                       // the model's edge list for the batch (offsets applied)
  std::vector<int32_t> graph_of_node;   // batch position of every real node
  Tensor labels;                        // [graphs] class id or -1 (padding graphs, unlabelled)
  std::vector<int32_t> ids;             // dataset index of every graph in the batch (size <= graphs)
};
GraphBatch assemble_batch(const GraphSet& s, const std::vector<int32_t>& ids, const GnnConfig& cfg, const BatchPlan& plan);

// ---- metrics ----------------------------------------------------------------------------------------------------------
struct ClassMetrics { double loss = 0, acc = 0; int64_t count = 0; };
// Cross entropy and accuracy over the rows with label >= 0 (and mask != 0 when mask is given); count 0 -> loss / acc NaN.
ClassMetrics classification_metrics(const float* logits, int64_t C, const int32_t* labels, const uint8_t* mask, int64_t rows);
// Area under the ROC curve with tied scores averaged (Mann-Whitney U); NaN when a class is empty.
double roc_auc(const std::vector<float>& score, const std::vector<uint8_t>& positive);
double average_precision(const std::vector<float>& score, const std::vector<uint8_t>& positive);
// mean binary cross entropy with logits
double bce_logits_mean(const std::vector<float>& logit, const std::vector<uint8_t>& positive);

}  // namespace aic::nn::gnn
