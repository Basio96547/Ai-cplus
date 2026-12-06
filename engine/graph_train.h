#pragma once
// Graph neural network training and prediction (GCN / GraphSAGE / GAT; node classification, graph classification, link
// prediction) on the CPU executor or the OpenCL device. UI-free like engine/train.cpp: everything is reported through an EventSink
// and can be paused / cancelled through a Control; nothing prints, nothing needs Python.
//
// Data (see nn/graph_data.h and nn/gnn_data.h):
//   node classification   one "aic-graph 1" file, full batch; the file's train / val / test flags are used, or a seeded split of the
//                         labelled nodes when it has none
//   graph classification  one "aic-graphset 1" file (many small graphs), mini-batches of `batch_graphs` graphs padded to one static
//                         shape (capacity = the largest possible batch of the set), global pooling, a linear head
//   link prediction       one "aic-graph 1" file; its edges are split into train / val / test pairs (the held-out pairs and their
//                         edges never reach training), negatives are sampled anew every epoch from the non-edges
// Training: AdamW (decoupled weight decay), constant learning rate, early stopping on the validation loss (node / graph) or
// validation AUC (link) with the best weights restored, optional seeded dropout (see nn/gnn.h), deterministic for a given seed
// (the index ops use no atomics; CPU and OpenCL results agree to float rounding).
//
// Memory: before anything is allocated the planned footprint (planner arena + Input / Param buffers + optimizer state + the host
// copy of the data) is compared with `memory_mb`; a graph that does not fit is refused with a readable std::runtime_error. The data
// files are streamed, never read into one string, and the budget is checked as early as the data allows: a node / link graph is
// refused from its header line alone (the features are N * F * 4 bytes, three times over in training), a graph set stops being read
// the moment the graphs read so far exceed the budget, and the planned host memory counts what the loaders and the loop really keep
// (capacities, per-graph buffers with the allocator's bookkeeping, split lists, one epoch of sampled negatives, one batch of copies).
// A std::bad_alloc that still happens (a budget above the memory the machine has) becomes a readable error.
// Outputs: <out_dir>/gnn_model.safetensors + gnn_config.json (nn/gnn.h save_gnn), loadable by predict_graph_model.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "engine/engine.h"
#include "nn/gnn.h"
#include "nn/gnn_data.h"
#include "runtime/executor.h"
#include "train/optimizer.h"

namespace aic::engine {

struct Session;  // engine/runner.h

// ---- execution backends -----------------------------------------------------------------------------------------------
// One compiled program on a device. The CPU implementation lives in graph_train.cpp, the OpenCL one in graph_train_gpu.cpp (only
// linked where OpenCL is, it registers itself).
class GraphExec {
 public:
  virtual ~GraphExec() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;                    // forward (+ backward for programs compiled with a backward pass)
  virtual Tensor read(int node) = 0;         // kept values (extra_keep, loss, gradients)
  virtual float train_step() = 0;            // run + AdamW update, returns the loss
  virtual void set_adamw(const AdamWConfig& c) = 0;
};
class GraphBackend {
 public:
  virtual ~GraphBackend() = default;
  virtual std::string name() const = 0;
  virtual int64_t align_floats() const = 0;  // planner alignment the device needs
  // true when the kernels run on the host (CPU executor): the index kernels then allocate double-precision accumulators per call
  virtual bool host_kernels() const { return false; }
  // Largest single buffer the device can allocate (CL_DEVICE_MAX_MEM_ALLOC_SIZE); 0 = no such limit (CPU). The planner arena is one
  // buffer and so is every Input / Param, so a graph can fail on a phone long before the memory budget does.
  virtual int64_t max_alloc_bytes() const { return 0; }
  // Buffers the executor allocates on top of the planner arena and the Input / Param buffers (the OpenCL executor keeps transposed
  // copies of the largest matmul operands and a cache of transposed activations); 0 for the CPU executor.
  virtual double device_scratch_bytes(const Program&) const { return 0; }
  virtual std::unique_ptr<GraphExec> make(Program p) = 0;
};
std::unique_ptr<GraphBackend> make_cpu_graph_backend();
using GpuBackendFactory = std::function<std::unique_ptr<GraphBackend>(Session&)>;
void register_gpu_backend(GpuBackendFactory f);  // called by graph_train_gpu.cpp at start-up
// session == nullptr: the CPU executor. Throws std::runtime_error when an OpenCL backend is requested but not linked.
std::unique_ptr<GraphBackend> make_graph_backend(Session* session);

// ---- memory planning --------------------------------------------------------------------------------------------------
struct GraphMemory {
  double arena_mb = 0;   // planner arena: activations + gradients, reused by liveness
  double io_mb = 0;      // Input and Param buffers (features, edge lists, weights)
  double state_mb = 0;   // AdamW moments
  double host_mb = 0;    // host copy of the dataset (features, edges, labels) while training
  // Transient memory of one step on top of the above: the double-precision accumulators of the CPU index kernels (scatter_add,
  // segment softmax: n_out * F * 8 bytes, the largest one counts) plus the host copy of the model output read back for the metrics.
  double scratch_mb = 0;
  double base_mb = 0;    // the process itself: binary, C++ runtime, thread stacks, allocator bookkeeping (a fixed allowance)
  double total_mb() const { return arena_mb + io_mb + state_mb + host_mb + scratch_mb + base_mb; }
};
// `cpu_kernels`: the program runs on the CPU executor (adds the kernel scratch); `out_node` >= 0 is the value read back after run().
GraphMemory estimate_memory(const Program& p, bool training, double host_bytes = 0, bool cpu_kernels = false, int out_node = -1);
// Plans (compiles, without allocating) the training program of `cfg` and the forward-only evaluation program that a training run
// keeps next to it, and reports their summed footprint. `host_bytes` is added as host_mb.
GraphMemory estimate_training_memory(const nn::gnn::GnnConfig& cfg, bool with_dropout, int64_t align_floats = 16, double host_bytes = 0, bool cpu_kernels = true);
// The footprint of full-batch node-classification training of `cfg` (cfg.nodes / edge_cap are ignored) on a graph with `nodes` nodes
// and `edges` directed edges, as train_graph_model would plan it (training + evaluation program, optimizer state, host copies).
GraphMemory estimate_node_training(nn::gnn::GnnConfig cfg, int64_t nodes, int64_t edges, bool cpu_kernels = true);
// Largest node count N (with N * avg_degree edges, avg_degree counted per node as directed edges) whose training program of
// `cfg` (cfg.nodes / edge_cap are ignored) fits `budget_mb`; 0 when even 16 nodes do not. `at` receives the footprint there.
int64_t max_trainable_nodes(nn::gnn::GnnConfig cfg, double avg_degree, double budget_mb, GraphMemory* at = nullptr, int64_t* edges_at = nullptr, bool cpu_kernels = true);

// ---- training ---------------------------------------------------------------------------------------------------------
struct GraphTrainSpec {
  std::string task = "node";          // node | graph | link
  std::string model = "gcn";          // gcn | sage | gat
  std::string data;                   // aic-graph file (node, link) or aic-graphset file (graph)
  std::string out_dir;                // save the best weights here ("" = do not save)
  // architecture
  int layers = 2;
  int hidden = 16;                    // GCN / SAGE channels; GAT channels per head
  int heads = 8;                      // GAT hidden layers
  int out_heads = 1;                  // GAT output layer (node / link tasks)
  int embed = 16;                     // link prediction: node embedding size
  std::string sage_aggr = "mean";     // mean | max
  bool sage_root = true, sage_normalize = false;
  bool gcn_improved = false;          // self loops of weight 2 (A + 2I); torch_geometric 2.3 - 2.8 only does that with edge weights, see nn/gnn.h
  std::string pool = "mean";          // graph classification readout: mean | max | sum | meanmax
  std::string decoder = "dot";        // link prediction: dot | mlp
  int decoder_hidden = 32;
  double negative_slope = 0.2;
  double dropout = 0.0, attn_dropout = 0.0, label_smoothing = 0.0;
  // optimisation
  int epochs = 200;
  int patience = 0;                   // stop after this many epochs without validation improvement (0 = off)
  int batch_graphs = 32;              // graph classification
  int eval_every = 1;
  int log_every = 0;                  // 0: epochs / 20
  double lr = 0.01, weight_decay = 0.01;
  // data splits
  double train_frac = 0.6, val_frac = 0.2;              // node / graph tasks when the file carries no split (rest = test)
  double link_val = 0.1, link_test = 0.2;               // link prediction: held-out fractions of the undirected edges
  double link_disjoint = 0.0;                           // share of the training edges used for the loss only, not for messages
  bool row_normalize = false;                           // divide every feature row by its sum (node / link); stored with the model, predict-graph applies it by itself
  uint64_t seed = 1;
  // execution
  int64_t memory_mb = 1024;           // refuse graphs whose planned footprint exceeds this
  bool dry_run = false;               // plan and report the memory only
};

struct GraphTrainResult {
  bool cancelled = false, dry_run = false, early_stopped = false;
  std::string task, model, backend, out_dir;
  int epochs_done = 0, best_epoch = 0;
  double train_loss = kNaN;                       // mean loss of the last epoch
  double val_loss = kNaN, val_acc = kNaN;         // at the best epoch (acc: node / graph)
  double test_loss = kNaN, test_acc = kNaN;
  double val_auc = kNaN, test_auc = kNaN, test_ap = kNaN;  // link prediction
  double ms_per_epoch = kNaN, seconds = 0, peak_mb = kNaN;
  GraphMemory memory;                             // planned footprint: training + evaluation program (see estimate_training_memory)
  int64_t nodes = 0, edges = 0, graphs = 0, params = 0;
  std::vector<std::string> split_counts;          // human-readable sizes of the splits
};

// Blocks until done, cancelled or failed (throws std::runtime_error with a readable message). `session` null = CPU executor.
GraphTrainResult train_graph_model(Session* session, const GraphTrainSpec& spec, const EventSink& sink, Control& control);
// The same on a backend the caller made (tests plug in a backend with a small max_alloc_bytes()).
GraphTrainResult train_graph_model_on(GraphBackend& backend, const GraphTrainSpec& spec, const EventSink& sink, Control& control);

// ---- prediction -------------------------------------------------------------------------------------------------------
struct GraphPredictSpec {
  std::string model_dir;              // directory written by train_graph_model
  std::string data;                   // aic-graph file (node, link) or aic-graphset file (graph)
  std::string out_file;               // predictions as TSV ("" = only the summary)
  // link prediction: score the pairs of this file ("u v" per line), or rank the non-neighbours of `node`
  std::string pairs_file;
  int64_t node = -1;
  int top_k = 10;
  int batch_graphs = 32;
  // Row-normalised features (node / link): -1 = as the model was trained (gnn_config.json records it), 0 / 1 = force. A forced value
  // that contradicts the model is applied and reported in the log: the predictions are then not what the model learned.
  int row_normalize = -1;
  int64_t memory_mb = 1024;
};
struct GraphPredictResult {
  std::string task, model, backend;
  int64_t count = 0;                  // nodes / graphs / pairs scored
  double accuracy = kNaN;             // node / graph: over the labelled items of the file
  int labelled = 0;
  std::vector<int32_t> predicted;     // class per node / graph
  std::vector<float> score;           // link: probability per pair (pairs file) or per ranked candidate
  std::vector<nn::gnn::NodePair> pairs;  // link: the scored pairs
  double ms = 0;
};
GraphPredictResult predict_graph_model(Session* session, const GraphPredictSpec& spec, const EventSink& sink, Control& control);
GraphPredictResult predict_graph_model_on(GraphBackend& backend, const GraphPredictSpec& spec, const EventSink& sink, Control& control);

}  // namespace aic::engine
