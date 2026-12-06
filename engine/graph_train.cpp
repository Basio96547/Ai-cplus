// aic:cpu-only
#include "engine/graph_train.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <sstream>
#include <stdexcept>
#include <thread>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "core/index_ops.h"
#include "nn/gnn_data.h"
#include "nn/graph_data.h"
#include "train/optimizer.h"

namespace aic::engine {

namespace gnn = aic::nn::gnn;
using Clock = std::chrono::steady_clock;

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[640];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }
void need(bool ok, const std::string& m) { if (!ok) fail(m); }

struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

// Peak resident memory of the process (VmHWM on Linux / Android), 0 when unknown. Not engine::peak_rss_mb: that lives in
// runner.cpp, which the CPU-only test suite does not link.
double peak_rss() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr double kMB = 1048576.0;

// The text parser and the planners leave freed heap behind: hand it back to the OS before the arenas of a long run are in use, so
// that the resident set is what the plan says (glibc; elsewhere the allocator decides).
void release_free_heap() {
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

// ---- CPU backend ------------------------------------------------------------------------------------------------------
class CpuExec final : public GraphExec {
 public:
  explicit CpuExec(Program p) : ex_(std::move(p)) {}
  void set_param(int node, const Tensor& t) override {
    Tensor& dst = ex_.param(node);
    if (!dst.same_shape(t)) fail("parameter '" + ex_.program().graph.node(node).name + "': shape mismatch");
    dst = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::copy(ex_.value(node), ex_.value(node) + t.numel(), t.data());
    return t;
  }
  float train_step() override {
    if (!opt_) opt_ = make_adamw(ex_.program(), cfg_);
    return aic::train_step(ex_, *opt_);
  }
  void set_adamw(const AdamWConfig& c) override { cfg_ = c; opt_.reset(); }

 private:
  Executor ex_;
  AdamWConfig cfg_;
  std::unique_ptr<Optimizer> opt_;
};

class CpuBackend final : public GraphBackend {
 public:
  std::string name() const override { return "cpu"; }
  int64_t align_floats() const override { return 16; }
  bool host_kernels() const override { return true; }
  std::unique_ptr<GraphExec> make(Program p) override { return std::make_unique<CpuExec>(std::move(p)); }
};

GpuBackendFactory& gpu_factory() { static GpuBackendFactory f; return f; }

}  // namespace

std::unique_ptr<GraphBackend> make_cpu_graph_backend() { return std::make_unique<CpuBackend>(); }
void register_gpu_backend(GpuBackendFactory f) { gpu_factory() = std::move(f); }
std::unique_ptr<GraphBackend> make_graph_backend(Session* session) {
  if (!session) return make_cpu_graph_backend();
  if (!gpu_factory()) fail("the OpenCL backend is not linked into this binary (use the CPU executor)");
  return gpu_factory()(*session);
}

// ---- memory -----------------------------------------------------------------------------------------------------------
constexpr double kProcessBaseMB = 16.0;  // the process itself (about 8 MB) plus slack for allocator bookkeeping: measured 0-7 MB over the named allocations

// Largest temporary buffer a CPU index kernel allocates for one call (backends/cpu/kernels_index.cpp): scatter_add keeps a double per
// output element, segment softmax a max and a sum per (segment, column), its gradient one sum, segment max an int32 argmax per output.
static double cpu_kernel_scratch_bytes(const Program& p) {
  double most = 0;
  for (size_t i = 0; i < p.graph.size(); ++i) {
    const Node& n = p.graph.node(static_cast<int>(i));
    double b = 0;
    switch (n.op) {
      case Op::ScatterAdd: b = static_cast<double>(numel_of(n.shape)) * 8.0; break;
      case Op::SegmentSoftmax: b = static_cast<double>(n.attr[0]) * static_cast<double>(n.shape[1]) * 16.0; break;
      case Op::SegmentSoftmaxGrad: b = static_cast<double>(n.attr[0]) * static_cast<double>(n.shape[1]) * 8.0; break;
      case Op::SegmentMax: b = static_cast<double>(numel_of(n.shape)) * 4.0; break;
      case Op::SegmentMaxGrad: b = static_cast<double>(n.attr[0]) * static_cast<double>(n.shape[1]) * 4.0; break;
      default: break;
    }
    most = std::max(most, b);
  }
  return most;
}

GraphMemory estimate_memory(const Program& p, bool training, double host_bytes, bool cpu_kernels, int out_node) {
  GraphMemory m;
  m.arena_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / kMB;
  double io = 0, state = 0;
  for (size_t i = 0; i < p.graph.size(); ++i) {
    const Node& n = p.graph.node(static_cast<int>(i));
    if (n.op == Op::Input || n.op == Op::Param) io += static_cast<double>(numel_of(n.shape)) * 4.0;
  }
  if (training) for (const auto& pg : p.param_grads) state += 2.0 * static_cast<double>(numel_of(p.graph.node(pg.first).shape)) * 4.0;
  m.io_mb = io / kMB;
  m.state_mb = state / kMB;
  m.host_mb = host_bytes / kMB;
  // one step: the kernel scratch is alive during run(), the host copy of the output afterwards, but the allocator keeps what it
  // freed, so both are counted
  const double out_bytes = out_node >= 0 ? static_cast<double>(numel_of(p.graph.node(out_node).shape)) * 4.0 : 0.0;
  m.scratch_mb = ((cpu_kernels ? cpu_kernel_scratch_bytes(p) : 0.0) + out_bytes) / kMB;
  m.base_mb = kProcessBaseMB;
  return m;
}

// A training run keeps two programs alive: the training program (forward + backward + optimizer) and a forward-only evaluation
// program on the same shapes (own arena, own copies of the Inputs and weights). Their footprints add up.
static GraphMemory combined(const GraphMemory& train, const GraphMemory& eval) {
  GraphMemory sum = train;
  sum.arena_mb += eval.arena_mb;
  sum.io_mb += eval.io_mb;
  sum.scratch_mb = std::max(train.scratch_mb, eval.scratch_mb);  // the two programs never run at the same time
  return sum;
}

GraphMemory estimate_training_memory(const gnn::GnnConfig& cfg, bool with_dropout, int64_t align_floats, double host_bytes, bool cpu_kernels) {
  const gnn::GnnModel m = gnn::build_model(cfg, with_dropout);
  const Program p = compile(m.g, m.loss, {m.out}, align_floats, true);
  const gnn::GnnModel me = gnn::build_model(cfg, false);
  const Program pe = compile(me.g, me.loss, {me.out}, align_floats, false);
  return combined(estimate_memory(p, true, host_bytes, cpu_kernels, m.out), estimate_memory(pe, false, 0, cpu_kernels, me.out));
}

GraphMemory estimate_node_training(gnn::GnnConfig cfg, int64_t nodes, int64_t edges, bool cpu_kernels) {
  need(nodes >= 1 && edges >= 0, "estimate_node_training: bad sizes");
  cfg.task = gnn::Task::Node;
  cfg.nodes = nodes;
  cfg.edge_cap = gnn::edge_capacity(cfg.kind, nodes, edges);
  // the same host accounting as run_node: features, the model's edge list (src, dst, weight; the file's own edge arrays are released
  // before the programs are made), the labels and the three split masks (4 + 3 bytes per node) and the float label tensor handed to
  // the program (4 bytes per node)
  const double host = static_cast<double>(nodes) * (static_cast<double>(cfg.in_dim) * 4.0 + 11.0) + static_cast<double>(cfg.edge_cap) * 12.0;
  return estimate_training_memory(cfg, cfg.dropout > 0 || cfg.attn_dropout > 0, 16, host, cpu_kernels);
}

int64_t max_trainable_nodes(gnn::GnnConfig cfg, double avg_degree, double budget_mb, GraphMemory* at, int64_t* edges_at, bool cpu_kernels) {
  need(avg_degree >= 0 && budget_mb > 0, "max_trainable_nodes: bad arguments");
  auto fits = [&](int64_t n, GraphMemory* out, int64_t* edges) {
    const int64_t e = static_cast<int64_t>(static_cast<double>(n) * avg_degree);
    if (e > kMaxIndexExtent) return false;
    try {
      const GraphMemory m = estimate_node_training(cfg, n, e, cpu_kernels);
      if (out) *out = m;
      if (edges) *edges = e;
      return m.total_mb() <= budget_mb;
    } catch (const std::exception&) {
      return false;  // a tensor beyond the 2^31-element limit of the tensor ops
    }
  };
  int64_t lo = 0, hi = kMaxIndexExtent;  // largest n that fits lies in [lo, hi]
  if (!fits(16, nullptr, nullptr)) return 0;
  lo = 16;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid, nullptr, nullptr)) lo = mid; else hi = mid - 1;
  }
  if (at || edges_at) fits(lo, at, edges_at);
  return lo;
}

namespace {

// ---- shared training machinery ----------------------------------------------------------------------------------------
struct Planned {
  gnn::GnnModel model;
  Program prog;
  GraphMemory mem;
};

// The planner arena and every Input / Param are single device buffers: refuse, with the sizes, a graph whose buffer the device cannot
// allocate (the OpenCL executor's own message talks about batch * seq, which means nothing here).
void check_device_limits(const GraphBackend& be, const Program& p) {
  const int64_t lim = be.max_alloc_bytes();
  if (lim <= 0) return;
  const double limit_mb = static_cast<double>(lim) / kMB;
  const double arena_mb = static_cast<double>(p.plan.arena_floats) * 4.0 / kMB;
  if (arena_mb > limit_mb)
    fail(fmt("graph too large for the device: the activation arena needs %.1f MB in one buffer, but %s allocates at most %.1f MB per buffer. Use a smaller graph, reduce hidden / heads / layers, or run on the CPU (--cpu 1)",
             arena_mb, be.name().c_str(), limit_mb));
  for (size_t i = 0; i < p.graph.size(); ++i) {
    const Node& n = p.graph.node(static_cast<int>(i));
    if (n.op != Op::Input && n.op != Op::Param) continue;
    const double mb = static_cast<double>(numel_of(n.shape)) * 4.0 / kMB;
    if (mb > limit_mb)
      fail(fmt("graph too large for the device: '%s' needs %.1f MB in one buffer, but %s allocates at most %.1f MB per buffer. Use a smaller graph or run on the CPU (--cpu 1)", n.name.c_str(), mb, be.name().c_str(), limit_mb));
  }
}

Planned plan_program(GraphBackend& be, const gnn::GnnConfig& cfg, bool training, double host_bytes) {
  Planned p;
  const bool dropout = training && (cfg.dropout > 0.0f || cfg.attn_dropout > 0.0f);
  p.model = gnn::build_model(cfg, dropout);
  p.prog = compile(p.model.g, p.model.loss, {p.model.out}, be.align_floats(), training);
  check_device_limits(be, p.prog);
  p.mem = estimate_memory(p.prog, training, host_bytes, be.host_kernels(), p.model.out);
  p.mem.io_mb += be.device_scratch_bytes(p.prog) / kMB;  // persistent executor buffers: they live as long as the program
  return p;
}

struct Prog {
  gnn::GnnModel model;
  std::unique_ptr<GraphExec> ex;
};
Prog instantiate(GraphBackend& be, Planned&& p) {
  Prog r;
  r.model = std::move(p.model);
  r.ex = be.make(std::move(p.prog));
  return r;
}

// `at_least`: the plan is what the file header alone proves (the nodes and their features, no edge yet): the real need is larger.
void check_budget(const GraphMemory& train, const GraphMemory& eval, int64_t limit_mb, int64_t nodes, int64_t edges, const char* what, bool at_least = false) {
  const GraphMemory sum = combined(train, eval);
  if (sum.total_mb() > static_cast<double>(limit_mb)) {
    const std::string size = at_least ? fmt("%lld nodes (counted from the file header alone, the edges come on top)", static_cast<long long>(nodes))
                                      : fmt("%lld nodes and %lld edges", static_cast<long long>(nodes), static_cast<long long>(edges));
    fail(fmt("graph too large for the memory budget: %s needs %s %.0f MB (activations and gradients %.0f, input and weight buffers %.0f, optimizer state %.0f, host copy of the data %.0f, step scratch %.0f, process %.0f) "
             "for %s, the limit is %lld MB. Reduce hidden / heads / layers, use a smaller graph, or raise the limit (--memory-mb)",
             what, at_least ? "at least" : "about", sum.total_mb(), sum.arena_mb, sum.io_mb, sum.state_mb, sum.host_mb, sum.scratch_mb, sum.base_mb, size.c_str(), static_cast<long long>(limit_mb)));
  }
}

// What the header of an "aic-graph" file already proves, checked before a byte of the data is parsed: the nodes with their features
// (the dominant term of a wide graph), the labels and masks, and the Input / Param buffers of the programs for `cfg.nodes` rows
// with an edge list of the smallest possible size. The real need only grows with the edges, so a graph refused here is refused
// for good; one that passes is checked again with the real edge count after the file is read.
void refuse_from_header(GraphBackend& be, gnn::GnnConfig cfg, bool training, double host_bytes, int64_t limit_mb, const char* what) {
  cfg.edge_cap = gnn::edge_capacity(cfg.kind, cfg.nodes, 0);
  Planned a = plan_program(be, cfg, training, host_bytes);
  if (training) {
    Planned b = plan_program(be, cfg, false, 0);
    check_budget(a.mem, b.mem, limit_mb, cfg.nodes, 0, what, true);
  } else {
    check_budget(a.mem, GraphMemory{}, limit_mb, cfg.nodes, 0, what, true);
  }
}

// The budget left for a graph set once the process itself is counted: the loader stops reading as soon as the graphs alone exceed it.
uint64_t host_limit_bytes(int64_t memory_mb) {
  const double left = static_cast<double>(memory_mb) - kProcessBaseMB;
  return static_cast<uint64_t>(std::max(1.0, left) * kMB);
}

// The machine (or a ulimit) has less memory than the budget the caller allowed: the plan said yes, the allocator said no.
std::string out_of_memory_message(int64_t limit_mb, const char* what) {
  return fmt("out of memory during %s: the process could not allocate what the plan asked for although it fits the memory budget (%lld MB). The budget is larger than the memory this machine can give "
             "the process: lower it (--memory-mb), use a smaller graph, or reduce hidden / heads / layers",
             what, static_cast<long long>(limit_mb));
}

// A graph set that does not fit: the same refusal as check_budget, from the numbers the loader had when it stopped.
[[noreturn]] void refuse_set(const gnn::DataTooLarge& e, int64_t limit_mb) {
  if (e.graphs == 0)  // refused before the first graph: the records of the graphs the file lists are what does not fit
    fail(fmt("graph too large for the memory budget: the records of the graphs in the file alone need %.0f MB of host memory plus %.0f MB for the process, the limit is %lld MB. "
             "Use a smaller set of graphs, or raise the limit (--memory-mb)",
             static_cast<double>(e.bytes) / kMB, kProcessBaseMB, static_cast<long long>(limit_mb)));
  fail(fmt("graph too large for the memory budget: the graph set alone needs at least %.0f MB of host memory (%lld graphs, %lld nodes and %lld edges were read before the limit was hit) plus %.0f MB for the process, "
           "the limit is %lld MB. Use a smaller set of graphs, or raise the limit (--memory-mb)",
           static_cast<double>(e.bytes) / kMB, static_cast<long long>(e.graphs), static_cast<long long>(e.nodes), static_cast<long long>(e.edges), kProcessBaseMB, static_cast<long long>(limit_mb)));
}

void bind_inputs(GraphExec& ex, const std::vector<std::pair<int, Tensor>>& v) { for (const auto& [n, t] : v) ex.set_input(n, t); }

std::vector<std::pair<std::string, Tensor>> get_weights(Prog& p) {
  std::vector<std::pair<std::string, Tensor>> w;
  for (const std::string& name : p.model.param_names) w.emplace_back(name, p.ex->get_param(p.model.params.at(name)));
  return w;
}
void set_weights(Prog& p, const std::vector<std::pair<std::string, Tensor>>& w) {
  for (const auto& [name, t] : w) {
    auto it = p.model.params.find(name);
    if (it == p.model.params.end()) fail("weights contain a tensor '" + name + "' that the model does not have");
    p.ex->set_param(it->second, t);
  }
}
void copy_weights(Prog& from, Prog& to) {
  for (const std::string& name : from.model.param_names) to.ex->set_param(to.model.params.at(name), from.ex->get_param(from.model.params.at(name)));
}
int64_t count_params(const gnn::GnnModel& m) {
  int64_t n = 0;
  for (const auto& kv : m.params) n += numel_of(m.g.node(kv.second).shape);
  return n;
}

void bind_dropout(Prog& p, uint64_t seed, uint64_t step) {
  for (size_t k = 0; k < p.model.dropouts.size(); ++k) {
    const gnn::DropoutInput& d = p.model.dropouts[k];
    p.ex->set_input(d.node, gnn::make_dropout_mask(d.shape, d.rate, seed * 0x9E3779B97F4A7C15ull + step * 0xBF58476D1CE4E5B9ull + (k + 1) * 0x94D049BB133111EBull));
  }
}

// Waits while paused; false when cancelled.
bool gate(Control& c) {
  while (c.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
  return !c.cancelled();
}

// What one evaluation reports. `score` is maximised (negative validation loss, or validation AUC).
struct Eval {
  double score = -std::numeric_limits<double>::infinity();
  double train_loss = kNaN, train_acc = kNaN, val_loss = kNaN, val_acc = kNaN, test_loss = kNaN, test_acc = kNaN;
  double val_auc = kNaN, test_auc = kNaN, test_ap = kNaN;
};

struct LoopOut {
  bool cancelled = false, early = false;
  int epochs = 0, best_epoch = 0;
  double last_train_loss = kNaN, train_ms = 0;
  Eval best;
};

// The epoch loop shared by the three tasks. train_epoch(epoch) -> mean training loss; evaluate() -> Eval (with the current
// weights of `train`); the best weights by Eval::score are restored at the end and evaluated once more.
LoopOut run_loop(const GraphTrainSpec& spec, const Emit& em, Control& control, Prog& train, const std::function<double(int)>& train_epoch,
                 const std::function<Eval()>& evaluate, bool link) {
  LoopOut out;
  const int log_every = spec.log_every > 0 ? spec.log_every : std::max(1, spec.epochs / 20);
  std::vector<std::pair<std::string, Tensor>> best_w;
  double best_score = -std::numeric_limits<double>::infinity();
  for (int epoch = 1; epoch <= spec.epochs; ++epoch) {
    if (!gate(control)) { out.cancelled = true; break; }
    const auto t0 = Clock::now();
    const double loss = train_epoch(epoch);
    out.train_ms += ms_since(t0);
    out.epochs = epoch;
    out.last_train_loss = loss;
    if (!std::isfinite(loss)) fail(fmt("the training loss became %g at epoch %d: lower the learning rate (--lr)", loss, epoch));
    const bool eval_now = epoch % std::max(1, spec.eval_every) == 0 || epoch == spec.epochs;
    Eval ev;
    if (eval_now) {
      ev = evaluate();
      if (ev.score > best_score) { best_score = ev.score; out.best_epoch = epoch; best_w = get_weights(train); }
    }
    if (epoch % log_every == 0 || epoch == 1 || epoch == spec.epochs) {
      std::string line = fmt("epoch %4d/%d  loss %.4f", epoch, spec.epochs, loss);
      if (eval_now) {
        if (link) line += fmt("  val_loss %.4f  val_auc %.4f", ev.val_loss, ev.val_auc);
        else line += fmt("  train_acc %.3f  val_loss %.4f  val_acc %.3f", ev.train_acc, ev.val_loss, ev.val_acc);
      }
      line += fmt("  (%.1f ms/epoch)", out.train_ms / epoch);
      em.log(line);
      Event e;
      e.kind = Event::Kind::Progress; e.step = epoch; e.steps = spec.epochs; e.loss = loss; e.ms_per_step = out.train_ms / epoch; e.peak_mb = peak_rss(); e.text = line;
      em.progress(e);
    }
    if (spec.patience > 0 && eval_now && epoch - out.best_epoch >= spec.patience) {
      out.early = true;
      em.log(fmt("early stopping at epoch %d: no validation improvement since epoch %d (patience %d)", epoch, out.best_epoch, spec.patience));
      break;
    }
  }
  if (!best_w.empty()) set_weights(train, best_w);
  if (out.epochs > 0) out.best = evaluate();
  return out;
}

void fill_result(GraphTrainResult& r, const LoopOut& l, const GraphTrainSpec& spec) {
  r.cancelled = l.cancelled;
  r.early_stopped = l.early;
  r.epochs_done = l.epochs;
  r.best_epoch = l.best_epoch;
  r.train_loss = l.last_train_loss;
  r.val_loss = l.best.val_loss; r.val_acc = l.best.val_acc;
  r.test_loss = l.best.test_loss; r.test_acc = l.best.test_acc;
  r.val_auc = l.best.val_auc; r.test_auc = l.best.test_auc; r.test_ap = l.best.test_ap;
  r.ms_per_epoch = l.epochs ? l.train_ms / l.epochs : kNaN;
  (void)spec;
}

AdamWConfig adamw_of(const GraphTrainSpec& s) {
  AdamWConfig c;
  c.lr = static_cast<float>(s.lr);
  c.weight_decay = static_cast<float>(s.weight_decay);
  return c;
}

void validate_spec(const GraphTrainSpec& s) {
  need(!s.data.empty(), "no data file given");
  need(s.epochs >= 1 && s.epochs <= 1000000, "epochs must be in [1, 1000000]");
  need(s.lr > 0 && std::isfinite(s.lr) && s.lr < 100, "the learning rate must be in (0, 100)");
  need(s.weight_decay >= 0 && std::isfinite(s.weight_decay) && s.weight_decay < 10, "weight decay must be in [0, 10)");
  need(s.patience >= 0 && s.eval_every >= 1 && s.log_every >= 0 && s.batch_graphs >= 1, "patience / eval_every / log_every / batch_graphs out of range");
  need(s.memory_mb >= 1, "memory_mb must be >= 1");
  need(s.sage_aggr == "mean" || s.sage_aggr == "max", "sage aggregation must be mean or max");
}

// A typo in --out must not cost a whole training run: the directory is created and probed before anything is loaded.
void prepare_out_dir(const std::string& dir) {
  if (dir.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) fail("cannot create the output directory " + dir + ": " + ec.message());
  const std::string probe = dir + "/.write_test";
  {
    std::ofstream f(probe);
    if (!f) fail("cannot write into the output directory " + dir);
  }
  std::filesystem::remove(probe, ec);
}

gnn::GnnConfig base_config(const GraphTrainSpec& s) {
  gnn::GnnConfig c;
  c.kind = gnn::parse_kind(s.model);
  c.task = gnn::parse_task(s.task);
  c.layers = s.layers;
  c.hidden = s.hidden;
  c.heads = s.heads;
  c.out_heads = s.out_heads;
  c.sage_max = s.sage_aggr == "max";
  c.sage_root = s.sage_root;
  c.sage_normalize = s.sage_normalize;
  c.gcn_improved = s.gcn_improved;
  c.negative_slope = static_cast<float>(s.negative_slope);
  c.dropout = static_cast<float>(s.dropout);
  c.attn_dropout = static_cast<float>(s.attn_dropout);
  c.label_smoothing = static_cast<float>(s.label_smoothing);
  c.pool = gnn::parse_pool(s.pool);
  c.decoder = gnn::parse_decoder(s.decoder);
  c.decoder_hidden = s.decoder_hidden;
  c.row_normalize = s.row_normalize && c.task != gnn::Task::Graph;  // node / link features only
  return c;
}

// Moves the feature matrix out of `d` (the only copy on the host is the one handed to the executors, which is released right after):
// at 1 GB scale a second host copy of the features would be the difference between fitting and not fitting.
Tensor features_tensor(nn::GraphData& d) {
  Tensor t({d.num_nodes, d.num_features}, std::move(d.x));
  d.x.clear();
  d.x.shrink_to_fit();
  return t;
}

std::string split_line(const char* what, int64_t a, int64_t b, int64_t c) { return fmt("%s: train %lld, val %lld, test %lld", what, static_cast<long long>(a), static_cast<long long>(b), static_cast<long long>(c)); }

void save_best(const GraphTrainSpec& spec, const gnn::GnnConfig& cfg, Prog& train, GraphTrainResult& r, const Emit& em) {
  if (spec.out_dir.empty()) return;
  em.stage("save");
  gnn::save_gnn(spec.out_dir, cfg, get_weights(train));
  r.out_dir = spec.out_dir;
  em.log("saved " + spec.out_dir + "/gnn_model.safetensors and gnn_config.json");
}

// ---- node classification ----------------------------------------------------------------------------------------------
GraphTrainResult run_node(GraphBackend& be, const GraphTrainSpec& spec, const Emit& em, Control& control) {
  GraphTrainResult r;
  // The header alone gives the size of the features: a graph that cannot fit the budget is refused before the file is parsed
  const nn::GraphHeader hd = nn::read_graph_header(spec.data);
  need(hd.num_features >= 1, "the graph file has no node features (features 0): the GNN layers need at least one input feature per node");
  need(hd.num_classes >= 2, "the graph file declares fewer than 2 classes: node classification needs at least 2");
  need(hd.num_nodes >= 1, "the graph file has no nodes");
  gnn::GnnConfig cfg = base_config(spec);
  cfg.nodes = hd.num_nodes;
  cfg.in_dim = hd.num_features;
  cfg.out_dim = hd.num_classes;
  refuse_from_header(be, cfg, true, static_cast<double>(hd.num_nodes) * (static_cast<double>(hd.num_features) * 4.0 + 11.0), spec.memory_mb, "training");
  nn::GraphData d = nn::load_graph(spec.data);
  if (spec.row_normalize) gnn::row_normalize_features(d);
  if (gnn::ensure_split(d, spec.train_frac, spec.val_frac, spec.seed)) em.log("the file carries no train / val / test flags: seeded random split of the labelled nodes");
  int64_t n_tr = 0, n_va = 0, n_te = 0;
  for (size_t i = 0; i < d.y.size(); ++i) { n_tr += d.train[i] && d.y[i] >= 0; n_va += d.val[i] && d.y[i] >= 0; n_te += d.test[i] && d.y[i] >= 0; }
  need(n_tr >= 1, "no labelled training node: the train flags are missing or point at unlabelled nodes");
  r.split_counts.push_back(split_line("labelled nodes", n_tr, n_va, n_te));
  em.log(r.split_counts.back());

  const int64_t file_edges = d.num_edges();
  gnn::EdgeList el = gnn::model_edges(cfg, d.num_nodes, d.src, d.dst);
  cfg.edge_cap = std::max<int64_t>(el.size(), 1);  // the full-batch edge list is fixed: no padding needed
  d.src = {}; d.dst = {};                          // the model's edge list carries the edges from here on
  // host side while the programs are being filled: the feature matrix, the model's edge list (src, dst, weight) and the per-node
  // labels, masks and the float label tensor
  const double host = static_cast<double>(d.x.capacity()) * 4.0 + static_cast<double>(el.size()) * 12.0 + static_cast<double>(d.num_nodes) * 11.0;
  Planned ptrain = plan_program(be, cfg, true, host), peval = plan_program(be, cfg, false, 0);
  r.memory = combined(ptrain.mem, peval.mem);
  r.nodes = d.num_nodes; r.edges = file_edges; r.params = count_params(ptrain.model);
  em.log(fmt("%s on %lld nodes, %lld edges (%lld message entries), %lld features, %lld classes, %lld parameters; planned memory %.1f MB (activations %.1f, buffers %.1f, optimizer %.1f, host %.1f, step scratch %.1f, process %.1f)",
             spec.model.c_str(), static_cast<long long>(d.num_nodes), static_cast<long long>(file_edges), static_cast<long long>(el.size()), static_cast<long long>(d.num_features),
             static_cast<long long>(d.num_classes), static_cast<long long>(r.params), r.memory.total_mb(), r.memory.arena_mb, r.memory.io_mb, r.memory.state_mb, r.memory.host_mb, r.memory.scratch_mb, r.memory.base_mb));
  check_budget(ptrain.mem, peval.mem, spec.memory_mb, d.num_nodes, file_edges, "training");
  if (spec.dry_run) { r.dry_run = true; return r; }

  Prog train = instantiate(be, std::move(ptrain)), eval = instantiate(be, std::move(peval));
  const auto init = gnn::init_weights(train.model, spec.seed);
  set_weights(train, init);
  train.ex->set_adamw(adamw_of(spec));
  Tensor x = features_tensor(d);
  Tensor labels_train({d.num_nodes}, -1.0f);
  for (int64_t i = 0; i < d.num_nodes; ++i) if (d.train[static_cast<size_t>(i)] && d.y[static_cast<size_t>(i)] >= 0) labels_train[static_cast<size_t>(i)] = static_cast<float>(d.y[static_cast<size_t>(i)]);
  for (Prog* p : {&train, &eval}) {
    p->ex->set_input(p->model.x, x);
    bind_inputs(*p->ex, gnn::edge_bindings(p->model.edges, el));
  }
  x = Tensor();  // the executors hold the features now
  el = gnn::EdgeList{};
  release_free_heap();
  train.ex->set_input(train.model.labels, labels_train);
  em.stage("train");
  const uint64_t seed = spec.seed;
  auto train_epoch = [&](int epoch) {
    bind_dropout(train, seed, static_cast<uint64_t>(epoch));
    return static_cast<double>(train.ex->train_step());
  };
  auto evaluate = [&]() {
    copy_weights(train, eval);
    eval.ex->run();
    const Tensor logits = eval.ex->read(eval.model.out);
    Eval e;
    const int64_t C = d.num_classes, N = d.num_nodes;
    const auto tr = gnn::classification_metrics(logits.data(), C, d.y.data(), d.train.data(), N);
    const auto va = gnn::classification_metrics(logits.data(), C, d.y.data(), d.val.data(), N);
    const auto te = gnn::classification_metrics(logits.data(), C, d.y.data(), d.test.data(), N);
    e.train_loss = tr.loss; e.train_acc = tr.acc; e.val_loss = va.loss; e.val_acc = va.acc; e.test_loss = te.loss; e.test_acc = te.acc;
    e.score = va.count > 0 ? -va.loss : -tr.loss;  // no validation nodes: fall back to the training loss
    return e;
  };
  const LoopOut l = run_loop(spec, em, control, train, train_epoch, evaluate, false);
  fill_result(r, l, spec);
  if (!l.cancelled) save_best(spec, cfg, train, r, em);
  return r;
}

// ---- graph classification ---------------------------------------------------------------------------------------------
// Host memory of a graph-classification run on top of the graphs themselves: the id lists of the three splits, the shuffled copy of
// the training ids of an epoch, the logits and labels an evaluation collects for its largest split, and the temporary copies of one
// batch (feature tensor, edge lists, the id and weight tensors handed to the executor) that are alive while it is bound.
double graph_run_host_bytes(size_t n_tr, size_t n_va, size_t n_te, int64_t classes, int64_t features, const gnn::BatchPlan& plan) {
  const double ids = 4.0 * static_cast<double>(n_tr + n_va + n_te) + 4.0 * static_cast<double>(n_tr);
  const double eval = static_cast<double>(std::max({n_tr, n_va, n_te})) * (static_cast<double>(classes) * 4.0 + 4.0);
  const double batch = static_cast<double>(plan.node_cap) * (static_cast<double>(features) * 4.0 + 8.0) + static_cast<double>(plan.edge_cap) * 32.0 + static_cast<double>(plan.graphs) * 8.0;
  return ids + eval + batch;
}

GraphTrainResult run_graph(GraphBackend& be, const GraphTrainSpec& spec, const Emit& em, Control& control) {
  GraphTrainResult r;
  // The set is read as a stream and the read stops the moment the graphs alone no longer fit the budget
  gnn::GraphSet set;
  try {
    set = gnn::load_graphset(spec.data, host_limit_bytes(spec.memory_mb));
  } catch (const gnn::DataTooLarge& e) {
    refuse_set(e, spec.memory_mb);
  }
  release_free_heap();
  need(set.classes >= 2, "the graph set declares fewer than 2 classes");
  bool any_flag = false;
  for (const auto& g : set.graphs) any_flag = any_flag || g.split != gnn::Split::None;
  if (!any_flag) {  // seeded random split
    need(spec.train_frac > 0 && spec.val_frac >= 0 && spec.train_frac + spec.val_frac < 1.0, "split fractions must satisfy train > 0, val >= 0, train + val < 1");
    gnn::Rng rng(spec.seed * 0x9E3779B97F4A7C15ull + 0x6E5ull);
    for (auto& g : set.graphs) {
      const double u = rng.uniform();
      g.split = u < spec.train_frac ? gnn::Split::Train : u < spec.train_frac + spec.val_frac ? gnn::Split::Val : gnn::Split::Test;
    }
    em.log("the file carries no train / val / test flags: seeded random split of the graphs");
  }
  size_t n_tr = 0, n_va = 0, n_te = 0;
  for (const auto& g : set.graphs) {
    if (g.label < 0) continue;
    n_tr += g.split == gnn::Split::Train; n_va += g.split == gnn::Split::Val; n_te += g.split == gnn::Split::Test;
  }
  std::vector<int32_t> tr_ids, va_ids, te_ids;
  tr_ids.reserve(n_tr); va_ids.reserve(n_va); te_ids.reserve(n_te);
  for (size_t i = 0; i < set.graphs.size(); ++i) {
    const auto& g = set.graphs[i];
    if (g.label < 0) continue;
    if (g.split == gnn::Split::Train) tr_ids.push_back(static_cast<int32_t>(i));
    else if (g.split == gnn::Split::Val) va_ids.push_back(static_cast<int32_t>(i));
    else if (g.split == gnn::Split::Test) te_ids.push_back(static_cast<int32_t>(i));
  }
  need(!tr_ids.empty(), "no labelled training graph");
  r.split_counts.push_back(split_line("labelled graphs", static_cast<int64_t>(tr_ids.size()), static_cast<int64_t>(va_ids.size()), static_cast<int64_t>(te_ids.size())));
  em.log(r.split_counts.back());

  gnn::GnnConfig cfg = base_config(spec);
  const gnn::BatchPlan plan = gnn::plan_batches(set, cfg.kind, spec.batch_graphs);
  cfg.nodes = plan.node_cap; cfg.edge_cap = plan.edge_cap; cfg.graphs = plan.graphs; cfg.in_dim = set.features; cfg.out_dim = set.classes;
  const double host = static_cast<double>(set.host_bytes()) + graph_run_host_bytes(n_tr, n_va, n_te, set.classes, set.features, plan);
  Planned ptrain = plan_program(be, cfg, true, host), peval = plan_program(be, cfg, false, 0);
  r.memory = combined(ptrain.mem, peval.mem);
  r.nodes = set.total_nodes(); r.edges = set.total_edges(); r.graphs = static_cast<int64_t>(set.graphs.size()); r.params = count_params(ptrain.model);
  em.log(fmt("%s on %lld graphs (%lld nodes, %lld edges), batches of %lld graphs padded to %lld nodes / %lld edge entries, %lld features, %lld classes, %lld parameters; planned memory %.1f MB",
             spec.model.c_str(), static_cast<long long>(r.graphs), static_cast<long long>(r.nodes), static_cast<long long>(r.edges), static_cast<long long>(plan.graphs),
             static_cast<long long>(plan.node_cap), static_cast<long long>(plan.edge_cap), static_cast<long long>(set.features), static_cast<long long>(set.classes), static_cast<long long>(r.params), r.memory.total_mb()));
  check_budget(ptrain.mem, peval.mem, spec.memory_mb, plan.node_cap, plan.edge_cap, "one training batch");
  if (spec.dry_run) { r.dry_run = true; return r; }

  Prog train = instantiate(be, std::move(ptrain)), eval = instantiate(be, std::move(peval));
  set_weights(train, gnn::init_weights(train.model, spec.seed));
  train.ex->set_adamw(adamw_of(spec));
  auto bind_batch = [&](Prog& p, const gnn::GraphBatch& b) {
    p.ex->set_input(p.model.x, b.x);
    bind_inputs(*p.ex, gnn::edge_bindings(p.model.edges, b.edges));
    bind_inputs(*p.ex, gnn::pool_bindings(p.model.pool, b.graph_of_node));
    p.ex->set_input(p.model.labels, b.labels);
  };
  const uint64_t seed = spec.seed;
  uint64_t step = 0;
  auto train_epoch = [&](int epoch) {
    std::vector<int32_t> order = tr_ids;
    gnn::Rng rng(seed * 0xD1B54A32D192ED03ull + static_cast<uint64_t>(epoch));
    for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.below(i)]);
    double total = 0;
    int64_t n = 0;
    for (size_t s = 0; s < order.size(); s += static_cast<size_t>(plan.graphs)) {
      const std::vector<int32_t> ids(order.begin() + static_cast<long>(s), order.begin() + static_cast<long>(std::min(order.size(), s + static_cast<size_t>(plan.graphs))));
      bind_batch(train, gnn::assemble_batch(set, ids, cfg, plan));
      bind_dropout(train, seed, ++step);
      total += static_cast<double>(train.ex->train_step()) * static_cast<double>(ids.size());
      n += static_cast<int64_t>(ids.size());
    }
    return total / static_cast<double>(std::max<int64_t>(n, 1));
  };
  auto metrics_of = [&](const std::vector<int32_t>& ids) {
    std::vector<float> logits;
    std::vector<int32_t> labels;
    logits.reserve(ids.size() * static_cast<size_t>(set.classes));
    labels.reserve(ids.size());
    for (size_t s = 0; s < ids.size(); s += static_cast<size_t>(plan.graphs)) {
      const std::vector<int32_t> chunk(ids.begin() + static_cast<long>(s), ids.begin() + static_cast<long>(std::min(ids.size(), s + static_cast<size_t>(plan.graphs))));
      bind_batch(eval, gnn::assemble_batch(set, chunk, cfg, plan));
      eval.ex->run();
      const Tensor out = eval.ex->read(eval.model.out);
      logits.insert(logits.end(), out.data(), out.data() + chunk.size() * static_cast<size_t>(set.classes));
      for (int32_t id : chunk) labels.push_back(set.graphs[static_cast<size_t>(id)].label);
    }
    return gnn::classification_metrics(logits.data(), set.classes, labels.data(), nullptr, static_cast<int64_t>(labels.size()));
  };
  auto evaluate = [&]() {
    copy_weights(train, eval);
    Eval e;
    const auto tr = metrics_of(tr_ids), va = metrics_of(va_ids), te = metrics_of(te_ids);
    e.train_loss = tr.loss; e.train_acc = tr.acc; e.val_loss = va.loss; e.val_acc = va.acc; e.test_loss = te.loss; e.test_acc = te.acc;
    e.score = va.count > 0 ? -va.loss : -tr.loss;
    return e;
  };
  em.stage("train");
  const LoopOut l = run_loop(spec, em, control, train, train_epoch, evaluate, false);
  fill_result(r, l, spec);
  if (!l.cancelled) save_best(spec, cfg, train, r, em);
  return r;
}

// ---- link prediction --------------------------------------------------------------------------------------------------
struct PairBatch {
  Tensor src, dst, target;
  int64_t real = 0;
};
PairBatch make_pairs(const std::vector<gnn::NodePair>& pos, const std::vector<gnn::NodePair>& neg, int64_t cap) {
  PairBatch b;
  b.src = Tensor({cap}, -1.0f); b.dst = Tensor({cap}, -1.0f); b.target = Tensor({cap}, 0.0f);
  size_t k = 0;
  for (const auto& p : pos) { b.src[k] = static_cast<float>(p.first); b.dst[k] = static_cast<float>(p.second); b.target[k] = 1.0f; ++k; }
  for (const auto& p : neg) { b.src[k] = static_cast<float>(p.first); b.dst[k] = static_cast<float>(p.second); b.target[k] = 0.0f; ++k; }
  b.real = static_cast<int64_t>(k);
  return b;
}

GraphTrainResult run_link(GraphBackend& be, const GraphTrainSpec& spec, const Emit& em, Control& control) {
  GraphTrainResult r;
  const nn::GraphHeader hd = nn::read_graph_header(spec.data);
  need(hd.num_features >= 1, "the graph file has no node features (features 0): the GNN layers need at least one input feature per node");
  need(hd.num_nodes >= 4, "link prediction needs at least 4 nodes");
  gnn::GnnConfig cfg = base_config(spec);
  cfg.nodes = hd.num_nodes; cfg.in_dim = hd.num_features; cfg.out_dim = spec.embed;
  {  // refused from the header when even the features and the smallest edge list do not fit (two pairs: the least a program can have)
    gnn::GnnConfig lb = cfg;
    lb.pairs = 2;
    refuse_from_header(be, lb, true, static_cast<double>(hd.num_nodes) * (static_cast<double>(hd.num_features) * 4.0 + 7.0), spec.memory_mb, "training");
  }
  nn::GraphData d = nn::load_graph(spec.data);
  if (spec.row_normalize) gnn::row_normalize_features(d);
  const gnn::LinkSplit sp = gnn::split_links(d.num_nodes, d.src, d.dst, spec.link_val, spec.link_test, spec.link_disjoint, spec.seed);
  r.split_counts.push_back(fmt("undirected edges: %lld message, %lld supervised, %lld val, %lld test (negatives: 1 per positive)", static_cast<long long>(sp.msg_pos.size()),
                              static_cast<long long>(sp.train_pos.size()), static_cast<long long>(sp.val_pos.size()), static_cast<long long>(sp.test_pos.size())));
  em.log(r.split_counts.back());
  if (sp.val_pos.empty()) em.log("no validation edges (--link-val 0): the best epoch is chosen by the training loss");
  if (sp.test_pos.empty()) em.log("no test edges (--link-test 0): no test metrics are reported");

  const int64_t file_edges = d.num_edges();
  gnn::EdgeList el;
  {
    std::vector<int32_t> msrc, mdst;
    gnn::pairs_to_edges(sp.msg_pos, msrc, mdst);
    d.src = {}; d.dst = {};  // the split keeps every pair it needs
    el = gnn::model_edges(cfg, d.num_nodes, msrc, mdst);
  }
  cfg.edge_cap = std::max<int64_t>(el.size(), 1);
  const int64_t train_pairs = static_cast<int64_t>(2 * sp.train_pos.size());
  // the evaluation program scores one split at a time; a split that is empty (val or test 0) needs no pairs, but a program has >= 1
  const int64_t eval_pairs = std::max<int64_t>(2, static_cast<int64_t>(2 * std::max(sp.val_pos.size(), sp.test_pos.size())));
  gnn::GnnConfig tcfg = cfg, ecfg = cfg;
  tcfg.pairs = train_pairs; ecfg.pairs = eval_pairs;
  // Host side. What lives through the whole run is the split: the sorted keys of every edge (8 bytes) and the positive pairs of the
  // four splits and the fixed negatives (8 bytes each). While the programs are filled the features, the model's edge list and the
  // node arrays of the file are alive on top; during an epoch instead a fresh set of negatives (pairs, plus the hash set that draws
  // them: ~48 bytes per entry with its buckets) and the three pair tensors handed to the program (12 bytes per entry). The two
  // phases never overlap (the file data is released before the first epoch), so the larger one counts.
  const double split_bytes = static_cast<double>(sp.known.size()) * 8.0 +
                             static_cast<double>(sp.msg_pos.size() + sp.train_pos.size() + sp.val_pos.size() + sp.test_pos.size() + sp.val_neg.size() + sp.test_neg.size()) * 8.0;
  const double fill_bytes = static_cast<double>(d.x.capacity()) * 4.0 + static_cast<double>(el.size()) * 12.0 + static_cast<double>(d.num_nodes) * 7.0;
  const double epoch_bytes = static_cast<double>(sp.train_pos.size()) * (8.0 + 48.0) + static_cast<double>(train_pairs) * 12.0;
  const double host = split_bytes + std::max(fill_bytes, epoch_bytes);
  Planned ptrain = plan_program(be, tcfg, true, host), peval = plan_program(be, ecfg, false, 0);
  r.memory = combined(ptrain.mem, peval.mem);
  r.nodes = d.num_nodes; r.edges = file_edges; r.params = count_params(ptrain.model);
  em.log(fmt("%s link prediction (%s decoder) on %lld nodes, %lld edges, %lld features, embedding %d, %lld parameters; planned memory %.1f MB",
             spec.model.c_str(), spec.decoder.c_str(), static_cast<long long>(d.num_nodes), static_cast<long long>(file_edges), static_cast<long long>(d.num_features), spec.embed,
             static_cast<long long>(r.params), r.memory.total_mb()));
  check_budget(ptrain.mem, peval.mem, spec.memory_mb, d.num_nodes, file_edges, "training");
  if (spec.dry_run) { r.dry_run = true; return r; }

  const int64_t num_nodes = d.num_nodes;
  Prog train = instantiate(be, std::move(ptrain)), eval = instantiate(be, std::move(peval));
  set_weights(train, gnn::init_weights(train.model, spec.seed));
  train.ex->set_adamw(adamw_of(spec));
  Tensor x = features_tensor(d);
  for (Prog* p : {&train, &eval}) {
    p->ex->set_input(p->model.x, x);
    bind_inputs(*p->ex, gnn::edge_bindings(p->model.edges, el));
  }
  x = Tensor();  // the executors hold the features now
  el = gnn::EdgeList{};
  d = nn::GraphData{};  // nothing of the file is needed any more: the split holds the pairs
  release_free_heap();
  const uint64_t seed = spec.seed;
  double last_loss = kNaN;  // training loss of the latest epoch: what selects the best epoch when there are no validation edges
  auto train_epoch = [&](int epoch) {
    gnn::Rng rng(seed * 0xA24BAED4963EE407ull + static_cast<uint64_t>(epoch));
    const std::vector<gnn::NodePair> neg = gnn::sample_negatives(num_nodes, sp.known, {}, sp.train_pos.size(), rng);
    const PairBatch b = make_pairs(sp.train_pos, neg, train_pairs);
    train.ex->set_input(train.model.pair_src, b.src);
    train.ex->set_input(train.model.pair_dst, b.dst);
    train.ex->set_input(train.model.targets, b.target);
    bind_dropout(train, seed, static_cast<uint64_t>(epoch));
    last_loss = static_cast<double>(train.ex->train_step());
    return last_loss;
  };
  // An empty split (--link-val 0 / --link-test 0) has no metrics: they stay NaN.
  auto score_split = [&](const std::vector<gnn::NodePair>& pos, const std::vector<gnn::NodePair>& neg, double* auc, double* ap, double* loss) {
    if (pos.empty()) { *auc = kNaN; if (ap) *ap = kNaN; *loss = kNaN; return; }
    const PairBatch b = make_pairs(pos, neg, eval_pairs);
    eval.ex->set_input(eval.model.pair_src, b.src);
    eval.ex->set_input(eval.model.pair_dst, b.dst);
    eval.ex->set_input(eval.model.targets, b.target);
    eval.ex->run();
    const Tensor out = eval.ex->read(eval.model.out);
    std::vector<float> s(out.data(), out.data() + b.real);
    std::vector<uint8_t> y(static_cast<size_t>(b.real));
    for (int64_t i = 0; i < b.real; ++i) y[static_cast<size_t>(i)] = b.target[static_cast<size_t>(i)] > 0.5f;
    *auc = gnn::roc_auc(s, y);
    if (ap) *ap = gnn::average_precision(s, y);
    *loss = gnn::bce_logits_mean(s, y);
  };
  auto evaluate = [&]() {
    copy_weights(train, eval);
    Eval e;
    double ap_val = 0;
    score_split(sp.val_pos, sp.val_neg, &e.val_auc, &ap_val, &e.val_loss);
    score_split(sp.test_pos, sp.test_neg, &e.test_auc, &e.test_ap, &e.test_loss);
    e.score = sp.val_pos.empty() ? -last_loss : e.val_auc;  // no validation edges: fall back to the training loss, as node / graph do
    return e;
  };
  em.stage("train");
  const LoopOut l = run_loop(spec, em, control, train, train_epoch, evaluate, true);
  fill_result(r, l, spec);
  if (!l.cancelled) save_best(spec, cfg, train, r, em);
  return r;
}

}  // namespace

GraphTrainResult train_graph_model(Session* session, const GraphTrainSpec& spec, const EventSink& sink, Control& control) {
  // validated before the device is touched: a bad option must not cost an OpenCL context
  validate_spec(spec);
  gnn::parse_task(spec.task);
  std::unique_ptr<GraphBackend> be = make_graph_backend(session);
  return train_graph_model_on(*be, spec, sink, control);
}

GraphTrainResult train_graph_model_on(GraphBackend& be, const GraphTrainSpec& spec, const EventSink& sink, Control& control) {
  const Emit em{sink};
  em.stage("prepare");
  validate_spec(spec);
  if (!spec.dry_run) prepare_out_dir(spec.out_dir);
  const gnn::Task task = gnn::parse_task(spec.task);
  const auto t0 = Clock::now();
  GraphTrainResult r;
  if (spec.gcn_improved && spec.model == "gcn")
    em.log("note: gcn-improved puts weight 2 on the self loops (A + 2I, the documented definition). torch_geometric 2.3 - 2.8 applies that only when the edges carry weights: "
           "GCNConv(improved=True) on a plain edge_index silently uses weight-1 loops there (releases up to 2.2 and weighted edges follow the definition)");
  try {
    switch (task) {
      case gnn::Task::Node: r = run_node(be, spec, em, control); break;
      case gnn::Task::Graph: r = run_graph(be, spec, em, control); break;
      case gnn::Task::Link: r = run_link(be, spec, em, control); break;
    }
  } catch (const std::bad_alloc&) {
    fail(out_of_memory_message(spec.memory_mb, "training"));
  }
  r.task = spec.task; r.model = spec.model; r.backend = be.name();
  if (r.cancelled) em.log("cancelled: nothing saved");
  r.seconds = ms_since(t0) / 1000.0;
  r.peak_mb = peak_rss();
  if (r.dry_run) {
    em.log(fmt("dry run: planned memory %.1f MB of %lld MB", r.memory.total_mb(), static_cast<long long>(spec.memory_mb)));
  } else if (r.epochs_done > 0) {
    std::string line = fmt("done%s: %d epochs, best epoch %d, %.1f ms/epoch, %.1f s, peak memory %.0f MB (planned %.1f MB), backend %s", r.cancelled ? " (cancelled)" : r.early_stopped ? " (early stop)" : "",
                           r.epochs_done, r.best_epoch, r.ms_per_epoch, r.seconds, r.peak_mb, r.memory.total_mb(), r.backend.c_str());
    em.log(line);
    if (task == gnn::Task::Link) em.log(fmt("result: val AUC %.4f, test AUC %.4f, test AP %.4f", r.val_auc, r.test_auc, r.test_ap));
    else em.log(fmt("result: val loss %.4f acc %.4f, test loss %.4f acc %.4f", r.val_loss, r.val_acc, r.test_loss, r.test_acc));
  }
  Event e;
  e.kind = Event::Kind::Result; e.loss = r.train_loss; e.ms_per_step = r.ms_per_epoch; e.peak_mb = r.peak_mb; e.step = r.epochs_done; e.steps = spec.epochs;
  em.progress(e);
  em.stage("done");
  return r;
}

// =====================================================================================================================
// Prediction
// =====================================================================================================================
namespace {

// The weights file must provide exactly the parameters of the architecture, with the right shapes.
void load_weights_into(Prog& p, const std::string& dir) {
  const std::map<std::string, Tensor> w = gnn::load_gnn_weights(dir);
  for (const std::string& name : p.model.param_names) {
    auto it = w.find(name);
    if (it == w.end()) fail("the weights in " + dir + " have no tensor '" + name + "' (does the config belong to these weights?)");
    const std::vector<int64_t>& want = p.model.g.node(p.model.params.at(name)).shape;
    if (it->second.shape() != want) fail("tensor '" + name + "' in " + dir + " has a different shape than the architecture needs");
    p.ex->set_param(p.model.params.at(name), it->second);
  }
  for (const auto& kv : w) if (!p.model.params.count(kv.first)) fail("the weights in " + dir + " contain the unexpected tensor '" + kv.first + "'");
}

void write_text(const std::string& path, const std::string& text) {
  std::ofstream f(path);
  if (!f) fail("cannot write " + path);
  f << text;
  if (!f) fail("failed writing " + path);
}

std::vector<float> softmax_row(const float* row, int64_t C) {
  double mx = row[0];
  for (int64_t c = 1; c < C; ++c) mx = std::max<double>(mx, row[c]);
  std::vector<float> p(static_cast<size_t>(C));
  double z = 0;
  for (int64_t c = 0; c < C; ++c) z += std::exp(row[c] - mx);
  for (int64_t c = 0; c < C; ++c) p[static_cast<size_t>(c)] = static_cast<float>(std::exp(row[c] - mx) / z);
  return p;
}

}  // namespace

GraphPredictResult predict_graph_model(Session* session, const GraphPredictSpec& spec, const EventSink& sink, Control& control) {
  need(!spec.model_dir.empty() && !spec.data.empty(), "predict needs a model directory and a data file");
  std::unique_ptr<GraphBackend> be = make_graph_backend(session);
  return predict_graph_model_on(*be, spec, sink, control);
}

static GraphPredictResult predict_impl(GraphBackend& be_ref, const GraphPredictSpec& spec, const EventSink& sink, Control& control) {
  (void)control;
  const Emit em{sink};
  need(!spec.model_dir.empty() && !spec.data.empty(), "predict needs a model directory and a data file");
  gnn::GnnConfig cfg = gnn::load_gnn_config(spec.model_dir);
  GraphBackend* be = &be_ref;
  GraphPredictResult res;
  res.task = gnn::task_name(cfg.task);
  res.model = gnn::kind_name(cfg.kind);
  res.backend = be->name();
  const auto t0 = Clock::now();
  std::string tsv;

  // Row normalisation is part of what the model learned: use what it was trained with unless the caller forces it.
  const bool row_norm = spec.row_normalize < 0 ? cfg.row_normalize : spec.row_normalize != 0;
  if (cfg.task != gnn::Task::Graph && spec.row_normalize >= 0 && (spec.row_normalize != 0) != cfg.row_normalize)
    em.log(fmt("warning: the model was trained %s row-normalised features, but row normalisation is forced %s here: the predictions are not what the model learned",
               cfg.row_normalize ? "with" : "without", row_norm ? "on" : "off"));

  if (cfg.task == gnn::Task::Node) {
    const nn::GraphHeader hd = nn::read_graph_header(spec.data);
    need(hd.num_features == cfg.in_dim, fmt("feature dimension mismatch: the model was trained on %lld features per node, the data has %lld", static_cast<long long>(cfg.in_dim), static_cast<long long>(hd.num_features)));
    if (hd.num_classes > cfg.out_dim) fail(fmt("the data declares %lld classes but the model predicts %lld", static_cast<long long>(hd.num_classes), static_cast<long long>(cfg.out_dim)));
    cfg.nodes = hd.num_nodes;
    refuse_from_header(*be, cfg, false, static_cast<double>(hd.num_nodes) * (static_cast<double>(hd.num_features) * 4.0 + 7.0), spec.memory_mb, "inference");
    nn::GraphData d = nn::load_graph(spec.data);
    if (row_norm) gnn::row_normalize_features(d);
    cfg.nodes = d.num_nodes;
    gnn::EdgeList el = gnn::model_edges(cfg, d.num_nodes, d.src, d.dst);
    cfg.edge_cap = std::max<int64_t>(el.size(), 1);
    const int64_t file_edges = d.num_edges();
    d.src = {}; d.dst = {};  // the model's edge list carries the edges from here on
    Planned pe = plan_program(*be, cfg, false, static_cast<double>(d.x.capacity()) * 4.0 + static_cast<double>(el.size()) * 12.0 + static_cast<double>(d.num_nodes) * 7.0);
    check_budget(pe.mem, GraphMemory{}, spec.memory_mb, d.num_nodes, file_edges, "inference");
    Prog p = instantiate(*be, std::move(pe));
    load_weights_into(p, spec.model_dir);
    p.ex->set_input(p.model.x, features_tensor(d));
    bind_inputs(*p.ex, gnn::edge_bindings(p.model.edges, el));
    el = gnn::EdgeList{};
    release_free_heap();
    p.ex->run();
    const Tensor logits = p.ex->read(p.model.out);
    const int64_t C = cfg.out_dim;
    int64_t hit = 0, lab = 0, thit = 0, tlab = 0;
    for (int64_t i = 0; i < d.num_nodes; ++i) {
      const float* row = logits.data() + i * C;
      int64_t best = 0;
      for (int64_t c = 1; c < C; ++c) if (row[c] > row[best]) best = c;
      res.predicted.push_back(static_cast<int32_t>(best));
      const std::vector<float> pr = softmax_row(row, C);
      const int32_t y = d.y[static_cast<size_t>(i)];
      if (y >= 0) { ++lab; hit += best == y; if (d.test[static_cast<size_t>(i)]) { ++tlab; thit += best == y; } }
      tsv += fmt("%lld\t%lld\t%.4f\t%s\n", static_cast<long long>(i), static_cast<long long>(best), pr[static_cast<size_t>(best)], y >= 0 ? std::to_string(y).c_str() : "-");
    }
    res.count = d.num_nodes;
    res.labelled = static_cast<int>(lab);
    if (lab) em.log(fmt("accuracy on all %lld labelled nodes: %.4f", static_cast<long long>(lab), static_cast<double>(hit) / static_cast<double>(lab)));
    if (tlab) em.log(fmt("accuracy on the %lld test nodes of the file: %.4f", static_cast<long long>(tlab), static_cast<double>(thit) / static_cast<double>(tlab)));
    res.accuracy = tlab ? static_cast<double>(thit) / static_cast<double>(tlab) : lab ? static_cast<double>(hit) / static_cast<double>(lab) : kNaN;
    em.log(fmt("predicted %lld nodes", static_cast<long long>(d.num_nodes)));
  } else if (cfg.task == gnn::Task::Graph) {
    gnn::GraphSet set;
    try {
      set = gnn::load_graphset(spec.data, host_limit_bytes(spec.memory_mb));
    } catch (const gnn::DataTooLarge& e) {
      refuse_set(e, spec.memory_mb);
    }
    release_free_heap();
    need(set.features == cfg.in_dim, fmt("feature dimension mismatch: the model was trained on %lld features per node, the graphs have %lld", static_cast<long long>(cfg.in_dim), static_cast<long long>(set.features)));
    if (set.classes > cfg.out_dim) fail(fmt("the data declares %lld classes but the model predicts %lld", static_cast<long long>(set.classes), static_cast<long long>(cfg.out_dim)));
    const gnn::BatchPlan plan = gnn::plan_batches(set, cfg.kind, spec.batch_graphs);
    cfg.nodes = plan.node_cap; cfg.edge_cap = plan.edge_cap; cfg.graphs = plan.graphs;
    // the graphs, one batch of temporary copies, the class per graph and the text of the output file (about 24 bytes per graph)
    const double host = static_cast<double>(set.host_bytes()) + graph_run_host_bytes(0, 0, 0, set.classes, set.features, plan) + static_cast<double>(set.graphs.size()) * (4.0 + (spec.out_file.empty() ? 0.0 : 48.0));
    Planned pe = plan_program(*be, cfg, false, host);
    check_budget(pe.mem, GraphMemory{}, spec.memory_mb, plan.node_cap, plan.edge_cap, "inference");
    res.predicted.reserve(set.graphs.size());
    Prog p = instantiate(*be, std::move(pe));
    load_weights_into(p, spec.model_dir);
    const int64_t C = cfg.out_dim;
    int64_t hit = 0, lab = 0;
    for (size_t s = 0; s < set.graphs.size(); s += static_cast<size_t>(plan.graphs)) {
      std::vector<int32_t> ids;
      for (size_t k = s; k < std::min(set.graphs.size(), s + static_cast<size_t>(plan.graphs)); ++k) ids.push_back(static_cast<int32_t>(k));
      const gnn::GraphBatch b = gnn::assemble_batch(set, ids, cfg, plan);
      p.ex->set_input(p.model.x, b.x);
      bind_inputs(*p.ex, gnn::edge_bindings(p.model.edges, b.edges));
      bind_inputs(*p.ex, gnn::pool_bindings(p.model.pool, b.graph_of_node));
      p.ex->run();
      const Tensor logits = p.ex->read(p.model.out);
      for (size_t k = 0; k < ids.size(); ++k) {
        const float* row = logits.data() + static_cast<int64_t>(k) * C;
        int64_t best = 0;
        for (int64_t c = 1; c < C; ++c) if (row[c] > row[best]) best = c;
        res.predicted.push_back(static_cast<int32_t>(best));
        const int32_t y = set.graphs[static_cast<size_t>(ids[k])].label;
        if (y >= 0) { ++lab; hit += best == y; }
        if (!spec.out_file.empty()) tsv += fmt("%d\t%lld\t%.4f\t%s\n", ids[k], static_cast<long long>(best), softmax_row(row, C)[static_cast<size_t>(best)], y >= 0 ? std::to_string(y).c_str() : "-");
      }
    }
    res.count = static_cast<int64_t>(set.graphs.size());
    res.labelled = static_cast<int>(lab);
    res.accuracy = lab ? static_cast<double>(hit) / static_cast<double>(lab) : kNaN;
    if (lab) em.log(fmt("accuracy on the %lld labelled graphs: %.4f", static_cast<long long>(lab), res.accuracy));
    em.log(fmt("predicted %lld graphs", static_cast<long long>(res.count)));
  } else {  // link
    const nn::GraphHeader hd = nn::read_graph_header(spec.data);
    need(hd.num_features == cfg.in_dim, fmt("feature dimension mismatch: the model was trained on %lld features per node, the data has %lld", static_cast<long long>(cfg.in_dim), static_cast<long long>(hd.num_features)));
    {
      gnn::GnnConfig lb = cfg;
      lb.nodes = hd.num_nodes; lb.pairs = 1;
      refuse_from_header(*be, lb, false, static_cast<double>(hd.num_nodes) * (static_cast<double>(hd.num_features) * 4.0 + 7.0), spec.memory_mb, "inference");
    }
    nn::GraphData d = nn::load_graph(spec.data);
    if (row_norm) gnn::row_normalize_features(d);
    need(!spec.pairs_file.empty() || spec.node >= 0, "link prediction needs --pairs FILE (lines 'u v') or --node N (ranks the nodes N is not yet linked to)");
    // message passing over every known edge (made symmetric, like in training)
    std::vector<uint64_t> known;
    for (size_t e = 0; e < d.src.size(); ++e) if (d.src[e] != d.dst[e]) known.push_back(gnn::pair_key(d.num_nodes, d.src[e], d.dst[e]));
    std::sort(known.begin(), known.end());
    known.erase(std::unique(known.begin(), known.end()), known.end());
    std::vector<gnn::NodePair> kp;
    for (uint64_t k : known) kp.emplace_back(static_cast<int32_t>(k / static_cast<uint64_t>(d.num_nodes)), static_cast<int32_t>(k % static_cast<uint64_t>(d.num_nodes)));
    std::vector<int32_t> msrc, mdst;
    gnn::pairs_to_edges(kp, msrc, mdst);
    std::vector<gnn::NodePair> cand;
    if (!spec.pairs_file.empty()) {
      std::ifstream f(spec.pairs_file);
      need(static_cast<bool>(f), "cannot open the pairs file " + spec.pairs_file);
      std::string line;
      size_t ln = 0;
      while (std::getline(f, line)) {
        ++ln;
        if (const size_t h = line.find('#'); h != std::string::npos) line.resize(h);
        std::istringstream ss(line);
        long long u, v;
        if (!(ss >> u)) continue;
        need(static_cast<bool>(ss >> v), fmt("pairs file line %zu: expected two node ids", ln));
        need(u >= 0 && v >= 0 && u < d.num_nodes && v < d.num_nodes, fmt("pairs file line %zu: node id outside [0, %lld)", ln, static_cast<long long>(d.num_nodes)));
        cand.emplace_back(static_cast<int32_t>(u), static_cast<int32_t>(v));
        need(cand.size() <= (size_t{1} << 24), "the pairs file has more than 2^24 pairs");
      }
      need(!cand.empty(), "the pairs file has no pairs");
    } else {
      need(spec.node < d.num_nodes, fmt("--node %lld is outside [0, %lld)", static_cast<long long>(spec.node), static_cast<long long>(d.num_nodes)));
      need(spec.top_k >= 1, "--top-k must be >= 1");
      for (int32_t v = 0; v < d.num_nodes; ++v)
        if (v != spec.node && !std::binary_search(known.begin(), known.end(), gnn::pair_key(d.num_nodes, static_cast<int32_t>(spec.node), v))) cand.emplace_back(static_cast<int32_t>(spec.node), v);
      need(!cand.empty(), "node " + std::to_string(spec.node) + " is already linked to every other node");
    }
    cfg.nodes = d.num_nodes;
    gnn::EdgeList el = gnn::model_edges(cfg, d.num_nodes, msrc, mdst);
    cfg.edge_cap = std::max<int64_t>(el.size(), 1);
    cfg.pairs = static_cast<int64_t>(std::min<size_t>(cand.size(), 16384));
    // the features, the file's edges, the known keys, the message edges and the model's edge list, the candidate pairs (8 bytes) with
    // their probabilities, order and the per-chunk pair tensors
    const double host = static_cast<double>(d.x.capacity()) * 4.0 + static_cast<double>(d.src.capacity() + d.dst.capacity() + msrc.capacity() + mdst.capacity()) * 4.0 + static_cast<double>(el.size()) * 12.0 +
                        static_cast<double>(d.num_nodes) * 7.0 + static_cast<double>(known.capacity() + kp.capacity()) * 8.0 + static_cast<double>(cand.size()) * (8.0 + 4.0 + 8.0) + static_cast<double>(cfg.pairs) * 24.0;
    Planned pe = plan_program(*be, cfg, false, host);
    check_budget(pe.mem, GraphMemory{}, spec.memory_mb, d.num_nodes, d.num_edges(), "inference");
    Prog p = instantiate(*be, std::move(pe));
    load_weights_into(p, spec.model_dir);
    p.ex->set_input(p.model.x, features_tensor(d));
    bind_inputs(*p.ex, gnn::edge_bindings(p.model.edges, el));
    el = gnn::EdgeList{};
    msrc = {}; mdst = {};
    release_free_heap();
    std::vector<float> probs;
    for (size_t s = 0; s < cand.size(); s += static_cast<size_t>(cfg.pairs)) {
      const std::vector<gnn::NodePair> chunk(cand.begin() + static_cast<long>(s), cand.begin() + static_cast<long>(std::min(cand.size(), s + static_cast<size_t>(cfg.pairs))));
      const PairBatch b = make_pairs(chunk, {}, cfg.pairs);
      p.ex->set_input(p.model.pair_src, b.src);
      p.ex->set_input(p.model.pair_dst, b.dst);
      p.ex->set_input(p.model.targets, b.target);
      p.ex->run();
      const Tensor out = p.ex->read(p.model.out);
      for (int64_t i = 0; i < b.real; ++i) probs.push_back(1.0f / (1.0f + std::exp(-out[static_cast<size_t>(i)])));
    }
    std::vector<size_t> order(cand.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    size_t keep = order.size();
    if (spec.pairs_file.empty()) {
      keep = std::min<size_t>(order.size(), static_cast<size_t>(spec.top_k));
      std::partial_sort(order.begin(), order.begin() + static_cast<long>(keep), order.end(), [&](size_t a, size_t b) { return probs[a] != probs[b] ? probs[a] > probs[b] : a < b; });
    }
    for (size_t k = 0; k < keep; ++k) {
      const size_t i = order[k];
      res.pairs.push_back(cand[i]);
      res.score.push_back(probs[i]);
      tsv += fmt("%d\t%d\t%.4f\n", cand[i].first, cand[i].second, probs[i]);
    }
    res.count = static_cast<int64_t>(res.pairs.size());
    for (size_t k = 0; k < res.pairs.size() && k < 20; ++k) em.log(fmt("link %d - %d  probability %.4f", res.pairs[k].first, res.pairs[k].second, res.score[k]));
    if (res.pairs.size() > 20) em.log(fmt("... %zu more (see the output file)", res.pairs.size() - 20));
  }
  res.ms = ms_since(t0);
  if (!spec.out_file.empty()) { write_text(spec.out_file, tsv); em.log("wrote " + spec.out_file); }
  return res;
}

GraphPredictResult predict_graph_model_on(GraphBackend& be, const GraphPredictSpec& spec, const EventSink& sink, Control& control) {
  try {
    return predict_impl(be, spec, sink, control);
  } catch (const std::bad_alloc&) {
    fail(out_of_memory_message(spec.memory_mb, "prediction"));
  }
}

}  // namespace aic::engine
