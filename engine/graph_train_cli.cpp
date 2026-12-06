// Command line front end of the graph neural network trainer (see graph_train_cli.h for the options). Linked into the
// aic_lora tool (OpenCL); the trainer itself is engine/graph_train.cpp.
#include "engine/graph_train_cli.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

#include "engine/graph_train.h"
#include "engine/runner.h"
#include "nn/gnn_data.h"
#include "nn/graph_data.h"

namespace aic::engine {

namespace {

Control g_control;  // Ctrl-C stops training cleanly after the current epoch; like every cancelled run of the engine it saves nothing (exit code 130)
void on_sigint(int) { g_control.cancel(); std::signal(SIGINT, SIG_DFL); }

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

// Strictly parsed options: a typo, a malformed number or an out-of-range value is an error, never a silent default.
class Opts {
 public:
  Opts(const std::string& cmd, const std::map<std::string, std::string>& kv) : cmd_(cmd), kv_(kv) {}
  bool has(const std::string& k) const { used_.insert(k); return kv_.count(k) != 0; }
  std::string str(const std::string& k, const std::string& d = "") const {
    used_.insert(k);
    auto it = kv_.find(k);
    return it == kv_.end() ? d : it->second;
  }
  std::string required(const std::string& k) const {
    if (!has(k) || kv_.at(k).empty()) fail(cmd_ + ": --" + k + " is required");
    return kv_.at(k);
  }
  double num(const std::string& k, double d, double lo, double hi) const {
    used_.insert(k);
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const char* s = it->second.c_str();
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (it->second.empty() || end == s || *end != '\0' || errno == ERANGE || !std::isfinite(v)) fail("--" + k + " expects a number, got '" + it->second + "'");
    if (v < lo || v > hi) fail("--" + k + " must be in [" + fmt_num(lo) + ", " + fmt_num(hi) + "], got " + it->second);
    return v;
  }
  int64_t integer(const std::string& k, int64_t d, int64_t lo, int64_t hi) const {
    used_.insert(k);
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const char* s = it->second.c_str();
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (it->second.empty() || end == s || *end != '\0' || errno == ERANGE) fail("--" + k + " expects an integer, got '" + it->second + "'");
    if (v < lo || v > hi) fail("--" + k + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "], got " + it->second);
    return v;
  }
  uint64_t seed(const std::string& k, uint64_t d) const {
    used_.insert(k);
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const char* s = it->second.c_str();
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (it->second.empty() || it->second[0] == '-' || end == s || *end != '\0' || errno == ERANGE) fail("--" + k + " expects a non-negative integer, got '" + it->second + "'");
    return v;
  }
  bool flag(const std::string& k, bool d) const {
    used_.insert(k);
    auto it = kv_.find(k);
    if (it == kv_.end()) return d;
    const std::string& v = it->second;
    if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "off" || v == "no") return false;
    fail("--" + k + " expects 0 or 1, got '" + v + "'");
  }
  // After every option has been read: anything left over is a typo.
  void reject_unknown() const {
    for (const auto& kv : kv_)
      if (!used_.count(kv.first)) fail(cmd_ + ": unknown option --" + kv.first);
  }

 private:
  static std::string fmt_num(double v) { char b[40]; std::snprintf(b, sizeof b, "%g", v); return b; }
  std::string cmd_;
  const std::map<std::string, std::string>& kv_;
  mutable std::set<std::string> used_;
};

std::string num_s(double v, const char* f = "%.4f") {
  if (std::isnan(v)) return "nan";
  char b[48];
  std::snprintf(b, sizeof b, f, v);
  return b;
}

EventSink console_sink() {
  return [](const Event& e) {
    if (e.kind == Event::Kind::Log) { std::printf("%s\n", e.text.c_str()); std::fflush(stdout); }
  };
}

// The session is only opened for the OpenCL path. No device (a phone without a usable driver, a CI box): say so and use the CPU
// executor, which gives the same numbers to float rounding, instead of failing.
bool open_gpu(const Opts& o, Session& s, std::string& note) {
  if (o.flag("cpu", false)) { note = "executor: CPU (--cpu 1)"; return false; }
  const double share = o.num("gpu-share", 1.0, 0.1, 1.0), slice = o.num("slice-ms", 6.0, 0.5, 1000.0);
  try {
    s = open_session(share, slice);
    return true;
  } catch (const std::exception& e) {
    note = std::string("no OpenCL device (") + e.what() + "), using the CPU executor";
    return false;
  }
}

int cmd_gen(const Opts& o) {
  const std::string kind = o.str("kind", "citation");
  const std::string out = o.required("out");
  const uint64_t seed = o.seed("seed", 1);
  std::string text;
  std::string summary;
  char b[256];
  if (kind == "cycles") {
    nn::gnn::CyclesTrees c;
    c.graphs = o.integer("graphs", 200, 2, 1 << 20);
    c.min_nodes = static_cast<int>(o.integer("min-nodes", 8, 3, 100000));
    c.max_nodes = static_cast<int>(o.integer("max-nodes", 16, 3, 100000));
    c.train_frac = o.num("train-frac", 0.6, 0.0, 1.0);
    c.val_frac = o.num("val-frac", 0.2, 0.0, 1.0);
    c.seed = seed;
    o.reject_unknown();
    if (c.min_nodes > c.max_nodes) fail("--min-nodes must not exceed --max-nodes");
    if (c.train_frac + c.val_frac > 1.0) fail("--train-frac + --val-frac must not exceed 1");
    const nn::gnn::GraphSet s = nn::gnn::make_cycles_vs_trees(c);
    text = nn::gnn::to_text(s);
    std::snprintf(b, sizeof b, "graphs=%lld nodes=%lld edges=%lld features=%lld classes=%lld", static_cast<long long>(s.graphs.size()), static_cast<long long>(s.total_nodes()),
                  static_cast<long long>(s.total_edges()), static_cast<long long>(s.features), static_cast<long long>(s.classes));
  } else if (kind == "agreement") {
    nn::gnn::AgreementGraphs a;
    a.graphs = o.integer("graphs", 200, 2, 1 << 20);
    a.min_nodes = static_cast<int>(o.integer("min-nodes", 10, 4, 100000));
    a.max_nodes = static_cast<int>(o.integer("max-nodes", 20, 4, 100000));
    a.avg_degree = o.num("degree", 3.0, 0.5, 64.0);
    a.train_frac = o.num("train-frac", 0.6, 0.0, 1.0);
    a.val_frac = o.num("val-frac", 0.2, 0.0, 1.0);
    a.seed = seed;
    o.reject_unknown();
    if (a.min_nodes > a.max_nodes) fail("--min-nodes must not exceed --max-nodes");
    if (a.train_frac + a.val_frac > 1.0) fail("--train-frac + --val-frac must not exceed 1");
    const nn::gnn::GraphSet s = nn::gnn::make_agreement_graphs(a);
    text = nn::gnn::to_text(s);
    std::snprintf(b, sizeof b, "graphs=%lld nodes=%lld edges=%lld features=%lld classes=%lld", static_cast<long long>(s.graphs.size()), static_cast<long long>(s.total_nodes()),
                  static_cast<long long>(s.total_edges()), static_cast<long long>(s.features), static_cast<long long>(s.classes));
  } else if (kind == "citation" || kind == "planted") {
    nn::GraphData g;
    if (kind == "citation") {
      nn::gnn::CitationLike c;
      c.nodes = o.integer("nodes", 2708, 10, 4000000);
      c.classes = o.integer("classes", 7, 2, 1000);
      c.features = o.integer("features", 1433, 1, 65536);
      c.avg_degree = o.num("degree", 3.9, 0.0, 1000.0);
      c.homophily = o.num("homophily", 0.81, 0.0, 1.0);
      c.words_per_node = static_cast<int>(o.integer("words", 18, 1, 4096));
      c.topic_purity = o.num("purity", 0.5, 0.0, 1.0);
      // Cora's split (20 per class / 500 / 1000) at Cora's size, scaled down for smaller graphs so that no part is empty
      c.train_per_class = o.integer("train-per-class", std::max<int64_t>(1, std::min<int64_t>(20, c.nodes / (5 * c.classes))), 1, 1000000);
      c.val = o.integer("val", std::min<int64_t>(500, c.nodes / 5), 0, 4000000);
      c.test = o.integer("test", std::min<int64_t>(1000, 2 * c.nodes / 5), 0, 4000000);
      c.seed = seed;
      o.reject_unknown();
      g = nn::gnn::make_citation_like(c);
    } else {
      nn::PlantedPartition p;
      p.classes = o.integer("classes", 3, 2, 1000);
      const int64_t nodes = o.integer("nodes", 120, 4, 20000);
      p.nodes_per_class = std::max<int64_t>(1, nodes / p.classes);
      p.features = o.integer("features", 8, 1, 65536);
      const double degree = o.num("degree", 6.0, 0.0, 1000.0), homophily = o.num("homophily", 0.8, 0.0, 1.0);
      p.signal = o.num("signal", 0.5, 0.0, 100.0);
      p.noise = o.num("noise", 1.0, 0.0, 100.0);
      p.train_frac = o.num("train-frac", 0.25, 0.0, 1.0);
      p.val_frac = o.num("val-frac", 0.25, 0.0, 1.0);
      p.seed = seed;
      o.reject_unknown();
      const int64_t n = p.classes * p.nodes_per_class;
      p.p_in = std::min(1.0, degree * homophily / static_cast<double>(std::max<int64_t>(1, p.nodes_per_class - 1)));
      p.p_out = std::min(1.0, degree * (1.0 - homophily) / static_cast<double>(std::max<int64_t>(1, n - p.nodes_per_class)));
      g = nn::make_planted_partition(p);
    }
    text = nn::to_text(g);
    std::snprintf(b, sizeof b, "nodes=%lld edges=%lld features=%lld classes=%lld", static_cast<long long>(g.num_nodes), static_cast<long long>(g.num_edges()),
                  static_cast<long long>(g.num_features), static_cast<long long>(g.num_classes));
  } else {
    fail("--kind must be citation, planted, cycles or agreement, got '" + kind + "'");
  }
  summary = b;
  std::ofstream f(out, std::ios::binary);
  if (!f) fail("cannot write " + out);
  f << text;
  f.close();
  if (!f) fail("failed writing " + out);
  std::printf("wrote %s (%s kind=%s seed=%llu)\n", out.c_str(), summary.c_str(), kind.c_str(), static_cast<unsigned long long>(seed));
  return 0;
}

GraphTrainSpec train_spec(const Opts& o) {
  GraphTrainSpec t;
  t.task = o.str("task", "node");
  t.model = o.str("model", "gcn");
  t.data = o.required("data");
  t.out_dir = o.str("out", "");
  t.layers = static_cast<int>(o.integer("layers", t.layers, 1, 16));
  t.hidden = static_cast<int>(o.integer("hidden", t.hidden, 1, 4096));
  t.heads = static_cast<int>(o.integer("heads", t.heads, 1, 64));
  t.out_heads = static_cast<int>(o.integer("out-heads", t.out_heads, 1, 64));
  t.embed = static_cast<int>(o.integer("embed", t.embed, 1, 4096));
  t.sage_aggr = o.str("sage-aggr", t.sage_aggr);
  t.sage_root = o.flag("sage-root", t.sage_root);
  t.sage_normalize = o.flag("sage-normalize", t.sage_normalize);
  t.gcn_improved = o.flag("gcn-improved", t.gcn_improved);
  t.pool = o.str("pool", t.pool);
  t.decoder = o.str("decoder", t.decoder);
  t.decoder_hidden = static_cast<int>(o.integer("decoder-hidden", t.decoder_hidden, 1, 4096));
  t.negative_slope = o.num("slope", t.negative_slope, 0.0, 10.0);
  t.dropout = o.num("dropout", t.dropout, 0.0, 0.95);
  t.attn_dropout = o.num("attn-dropout", t.attn_dropout, 0.0, 0.95);
  t.label_smoothing = o.num("label-smoothing", t.label_smoothing, 0.0, 0.99);
  t.epochs = static_cast<int>(o.integer("epochs", t.epochs, 1, 1000000));
  t.patience = static_cast<int>(o.integer("patience", t.patience, 0, 1000000));
  t.batch_graphs = static_cast<int>(o.integer("batch-graphs", t.batch_graphs, 1, 1 << 20));
  t.eval_every = static_cast<int>(o.integer("eval-every", t.eval_every, 1, 1000000));
  t.log_every = static_cast<int>(o.integer("log", t.log_every, 0, 1000000));
  t.lr = o.num("lr", t.lr, 1e-9, 99.0);
  t.weight_decay = o.num("wd", t.weight_decay, 0.0, 9.9);
  t.train_frac = o.num("train-frac", t.train_frac, 0.0, 1.0);
  t.val_frac = o.num("val-frac", t.val_frac, 0.0, 1.0);
  t.link_val = o.num("link-val", t.link_val, 0.0, 0.9);
  t.link_test = o.num("link-test", t.link_test, 0.0, 0.9);
  t.link_disjoint = o.num("link-disjoint", t.link_disjoint, 0.0, 0.9);
  t.row_normalize = o.flag("row-normalize", t.row_normalize);
  t.seed = o.seed("seed", t.seed);
  t.memory_mb = o.integer("memory-mb", t.memory_mb, 1, int64_t{1} << 30);
  t.dry_run = o.flag("dry-run", false);
  return t;
}

void print_memory(const GraphMemory& m, int64_t budget_mb) {
  std::printf("planned memory: %.1f MB (activations+gradients %.1f, input+weight buffers %.1f, optimizer state %.1f, host data %.1f, step scratch %.1f, process %.1f), budget %lld MB\n", m.total_mb(),
              m.arena_mb, m.io_mb, m.state_mb, m.host_mb, m.scratch_mb, m.base_mb, static_cast<long long>(budget_mb));
}

int cmd_train(const Opts& o) {
  const GraphTrainSpec spec = train_spec(o);
  Session session;
  std::string note;
  const bool gpu = open_gpu(o, session, note);
  o.reject_unknown();
  if (!note.empty()) std::printf("%s\n", note.c_str());
  std::signal(SIGINT, on_sigint);
  const GraphTrainResult r = train_graph_model(gpu ? &session : nullptr, spec, console_sink(), g_control);
  print_memory(r.memory, spec.memory_mb);
  if (r.dry_run) {
    std::printf("RESULT task=%s model=%s backend=%s dry_run=1 planned_mb=%.1f nodes=%lld edges=%lld graphs=%lld params=%lld\n", r.task.c_str(), r.model.c_str(), r.backend.c_str(),
                r.memory.total_mb(), static_cast<long long>(r.nodes), static_cast<long long>(r.edges), static_cast<long long>(r.graphs), static_cast<long long>(r.params));
    return 0;
  }
  std::string metrics;
  if (r.task == "link") metrics = " val_auc=" + num_s(r.val_auc) + " test_auc=" + num_s(r.test_auc) + " test_ap=" + num_s(r.test_ap);
  else metrics = " val_acc=" + num_s(r.val_acc) + " test_acc=" + num_s(r.test_acc) + " val_loss=" + num_s(r.val_loss) + " test_loss=" + num_s(r.test_loss);
  std::printf("RESULT task=%s model=%s backend=%s epochs=%d best_epoch=%d%s train_loss=%s ms_per_epoch=%s seconds=%.2f peak_mb=%.0f planned_mb=%.1f nodes=%lld edges=%lld graphs=%lld params=%lld%s\n",
              r.task.c_str(), r.model.c_str(), r.backend.c_str(), r.epochs_done, r.best_epoch, metrics.c_str(), num_s(r.train_loss).c_str(), num_s(r.ms_per_epoch, "%.2f").c_str(), r.seconds,
              r.peak_mb, r.memory.total_mb(), static_cast<long long>(r.nodes), static_cast<long long>(r.edges), static_cast<long long>(r.graphs), static_cast<long long>(r.params),
              r.cancelled ? " cancelled=1" : "");
  return r.cancelled ? 130 : 0;
}

int cmd_predict(const Opts& o) {
  GraphPredictSpec p;
  p.model_dir = o.required("model-dir");
  p.data = o.required("data");
  p.out_file = o.str("out", "");
  p.pairs_file = o.str("pairs", "");
  p.node = o.integer("node", -1, -1, int64_t{1} << 40);
  p.top_k = static_cast<int>(o.integer("top-k", 10, 1, 1000000));
  p.batch_graphs = static_cast<int>(o.integer("batch-graphs", 32, 1, 1 << 20));
  p.row_normalize = o.has("row-normalize") ? (o.flag("row-normalize", false) ? 1 : 0) : -1;  // absent: as the model was trained
  p.memory_mb = o.integer("memory-mb", 1024, 1, int64_t{1} << 30);
  Session session;
  std::string note;
  const bool gpu = open_gpu(o, session, note);
  o.reject_unknown();
  if (!note.empty()) std::printf("%s\n", note.c_str());
  const GraphPredictResult r = predict_graph_model(gpu ? &session : nullptr, p, console_sink(), g_control);
  const size_t show = std::min<size_t>(r.pairs.empty() ? r.predicted.size() : r.pairs.size(), 10);
  if (r.task == "link") {
    for (size_t i = 0; i < show; ++i) std::printf("  %d %d  p=%.4f\n", r.pairs[i].first, r.pairs[i].second, i < r.score.size() ? r.score[i] : 0.0f);
  } else {
    for (size_t i = 0; i < show; ++i) std::printf("  %zu -> class %d\n", i, r.predicted[i]);
  }
  if (r.count > static_cast<int64_t>(show)) std::printf("  ... (%lld in total%s)\n", static_cast<long long>(r.count), p.out_file.empty() ? ", --out FILE writes them all" : "");
  std::printf("PREDICT task=%s model=%s backend=%s count=%lld labelled=%d accuracy=%s ms=%.1f\n", r.task.c_str(), r.model.c_str(), r.backend.c_str(), static_cast<long long>(r.count), r.labelled,
              num_s(r.accuracy).c_str(), r.ms);
  return 0;
}

}  // namespace

bool is_graph_command(const std::string& mode) { return mode == "train-graph" || mode == "predict-graph" || mode == "gen-graph"; }

int graph_cli(const std::string& mode, const std::map<std::string, std::string>& options) {
  const Opts o(mode, options);
  if (mode == "gen-graph") return cmd_gen(o);
  if (mode == "train-graph") return cmd_train(o);
  if (mode == "predict-graph") return cmd_predict(o);
  fail("unknown graph command: " + mode);
}

}  // namespace aic::engine
