#pragma once
// The end-to-end checks of the graph neural network trainer (engine/graph_train), shared by tests/test_gnn_train.cpp (CPU
// executor) and tests/test_gnn_train_gpu.cpp (OpenCL executor: PoCL on a PC, Adreno on the phone). Every function takes the
// Suite: which executor to use (session == nullptr: CPU), a scratch directory and the memory slack of the backend.
//
// What is checked, with data made on the fly by the generators of nn/graph_data and nn/gnn_data (deterministic in their seeds):
//   node classification   planted partition (stochastic block model) for GCN / SAGE / GAT on 3 datasets each, against the same
//                         graphs without edges (the graph must help), early stopping, seeded split, predict == training eval
//   graph classification  rings vs trees, batching with offsets (a graph's prediction must not depend on its batch-mates). NOTE: the degree
//                         feature of rings vs trees separates the classes without any edge, so it does not prove message passing; the
//                         edge-only task (agreement of neighbour colours) with its no-edge baseline is in tests/test_gnn_robust.cpp
//   link prediction       AUC / AP far above 0.5 on a community graph, ~0.5 on a graph whose edges carry no signal (so the
//                         held-out edges cannot leak into message passing), dot and MLP decoders, supervision-only edges
//   determinism           same seed -> bit-identical weights and metrics (also with dropout), another seed -> different weights
//   errors                bad edge index, feature-dimension mismatch, wrong file kind, bad hyper-parameters, unwritable output...
//   memory                dry run, budget boundary, the largest graph that fits 1 GB for each model, what happens beyond; a real run
//                         of the largest GCN graph under 1 GB (CPU, forked child) with its measured VmHWM
//   stress                ~100k edges per task with time and VmHWM; a Cora-sized run
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "engine/graph_train.h"
#include "nn/gnn.h"
#include "nn/gnn_data.h"
#include "nn/graph_data.h"
#include "tests/gradcheck.h"

// Under AddressSanitizer the resident set is inflated by the shadow memory, redzones and the quarantine, so the checks that compare
// the measured VmHWM with the planned footprint are only meaningful in a normal build (the sanitizer run is about memory errors).
#if defined(__SANITIZE_ADDRESS__)
#define AIC_ASAN_BUILD 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define AIC_ASAN_BUILD 1
#endif
#endif
#ifndef AIC_ASAN_BUILD
#define AIC_ASAN_BUILD 0
#endif

namespace aic::test::gt {

namespace fs = std::filesystem;
namespace gnn = aic::nn::gnn;
using engine::GraphPredictResult;
using engine::GraphPredictSpec;
using engine::GraphTrainResult;
using engine::GraphTrainSpec;

struct Suite {
  engine::Session* session = nullptr;  // nullptr: the CPU executor
  std::string tag = "CPU";
  std::string dir;                     // scratch directory
  double slack_mb = 48;                // VmHWM may exceed the planned footprint by this much (binary, loader copies, OpenCL runtime)
  double stress_scale = 1.0;           // 1: the full ~100k-edge stress
};

inline void check(const Suite& s, bool ok, const std::string& name) {
  std::printf("%s [%s] %s\n", ok ? "ok  " : "FAIL", s.tag.c_str(), name.c_str());
  std::fflush(stdout);
  if (!ok) ++g_failures;
}

inline void note(const Suite& s, const std::string& line) { std::printf("     [%s] %s\n", s.tag.c_str(), line.c_str()); std::fflush(stdout); }

template <class F>
inline bool throws_with(F&& f, const char* must_contain, std::string* what = nullptr) {
  try { f(); } catch (const std::runtime_error& e) { if (what) *what = e.what(); return std::string(e.what()).find(must_contain) != std::string::npos; } catch (...) { return false; }
  return false;
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

inline std::string fnum(double v, const char* f = "%.3f") { char b[48]; std::snprintf(b, sizeof b, f, v); return b; }

inline std::string write(const Suite& s, const std::string& name, const std::string& text) {
  const std::string path = s.dir + "/" + name;
  std::ofstream f(path, std::ios::binary);
  f << text;
  f.close();
  if (!f) throw std::runtime_error("cannot write " + path);
  return path;
}

inline std::string write_graph(const Suite& s, const std::string& name, const nn::GraphData& d) { return write(s, name, nn::to_text(d)); }

inline GraphTrainSpec spec_for(const std::string& task, const std::string& model, const std::string& data, const std::string& out = "") {
  GraphTrainSpec t;
  t.task = task; t.model = model; t.data = data; t.out_dir = out;
  t.epochs = 150; t.patience = 40; t.hidden = 16; t.heads = 4; t.embed = 16; t.lr = 0.01; t.weight_decay = 0.01;
  return t;
}

inline GraphTrainResult train_with(const Suite& s, const GraphTrainSpec& sp, const engine::EventSink& sink, engine::Control& control) {
  return engine::train_graph_model(s.session, sp, sink, control);
}

inline GraphTrainResult train(const Suite& s, const GraphTrainSpec& sp, std::vector<std::string>* log = nullptr) {
  engine::Control c;
  const engine::EventSink sink = [&](const engine::Event& e) { if (log && e.kind == engine::Event::Kind::Log) log->push_back(e.text); };
  return train_with(s, sp, sink, c);
}

inline GraphPredictResult predict(const Suite& s, const GraphPredictSpec& sp, std::vector<std::string>* log = nullptr) {
  engine::Control c;
  const engine::EventSink sink = [&](const engine::Event& e) { if (log && e.kind == engine::Event::Kind::Log) log->push_back(e.text); };
  return engine::predict_graph_model(s.session, sp, sink, c);
}

inline bool same_bits(const Tensor& a, const Tensor& b) { return a.shape() == b.shape() && std::memcmp(a.data(), b.data(), static_cast<size_t>(a.numel()) * sizeof(float)) == 0; }

// Weights saved by two runs: identical bit for bit?  Largest absolute difference otherwise.
inline bool same_weights(const std::string& a, const std::string& b) {
  const auto wa = gnn::load_gnn_weights(a), wb = gnn::load_gnn_weights(b);
  if (wa.size() != wb.size()) return false;
  for (const auto& kv : wa) {
    auto it = wb.find(kv.first);
    if (it == wb.end() || !same_bits(kv.second, it->second)) return false;
  }
  return true;
}
inline double weight_diff(const std::string& a, const std::string& b) {
  const auto wa = gnn::load_gnn_weights(a), wb = gnn::load_gnn_weights(b);
  double worst = 0;
  for (const auto& kv : wa) {
    const Tensor& y = wb.at(kv.first);
    for (size_t i = 0; i < kv.second.numel(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(kv.second[i]) - static_cast<double>(y[i])));
  }
  return worst;
}

inline bool same_value(double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

inline double accuracy_on(const std::vector<int32_t>& pred, const std::vector<int32_t>& label, const std::vector<uint8_t>* mask) {
  int64_t n = 0, hit = 0;
  for (size_t i = 0; i < pred.size() && i < label.size(); ++i) {
    if (label[i] < 0 || (mask && !(*mask)[i])) continue;
    ++n; hit += pred[i] == label[i];
  }
  return n ? static_cast<double>(hit) / static_cast<double>(n) : std::nan("");
}

inline nn::GraphData planted(int64_t classes, int64_t per_class, int64_t features, double p_in, double p_out, double signal, uint64_t seed, double train_frac = 0.2, double val_frac = 0.2) {
  nn::PlantedPartition p;
  p.classes = classes; p.nodes_per_class = per_class; p.features = features; p.p_in = p_in; p.p_out = p_out; p.signal = signal; p.train_frac = train_frac; p.val_frac = val_frac; p.seed = seed;
  return nn::make_planted_partition(p);
}

inline bool file_exists(const std::string& p) { return fs::exists(p); }

inline const char* const kModels[3] = {"gcn", "sage", "gat"};

// A device that cannot allocate a buffer above `limit` bytes (what CL_DEVICE_MAX_MEM_ALLOC_SIZE does on a phone), computing on the
// CPU executor: the planner has to refuse the graph before anything is allocated.
class LimitedBackend final : public engine::GraphBackend {
 public:
  explicit LimitedBackend(int64_t limit) : inner_(engine::make_cpu_graph_backend()), limit_(limit) {}
  std::string name() const override { return "limited-device"; }
  int64_t align_floats() const override { return inner_->align_floats(); }
  bool host_kernels() const override { return inner_->host_kernels(); }
  int64_t max_alloc_bytes() const override { return limit_; }
  std::unique_ptr<engine::GraphExec> make(Program p) override { return inner_->make(std::move(p)); }

 private:
  std::unique_ptr<engine::GraphBackend> inner_;
  int64_t limit_;
};

// ---------------------------------------------------------------------------------------------------------------------
// node classification
// ---------------------------------------------------------------------------------------------------------------------
inline void node_tests(const Suite& s) {
  // 3 classes x 100 nodes, 8 features of which each carries only a weak class signal, 20 / 20 / 60 split; the graph is the
  // main source of information (in-class degree ~10 vs ~2 across)
  double graph_acc[3] = {0, 0, 0}, flat_acc[3] = {0, 0, 0};
  const int kSeeds = 3;
  for (int m = 0; m < 3; ++m) {
    for (int ds = 1; ds <= kSeeds; ++ds) {
      nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.30, static_cast<uint64_t>(ds));
      const std::string path = write_graph(s, "pp_" + std::to_string(ds) + ".txt", d);
      nn::GraphData d0 = d;
      d0.src.clear(); d0.dst.clear();
      const std::string path0 = write_graph(s, "pp0_" + std::to_string(ds) + ".txt", d0);
      GraphTrainSpec sp = spec_for("node", kModels[m], path);
      sp.epochs = 200; sp.patience = 50; sp.lr = 0.02; sp.seed = static_cast<uint64_t>(ds);
      const GraphTrainResult r = train(s, sp);
      GraphTrainSpec sp0 = sp;
      sp0.data = path0;
      const GraphTrainResult r0 = train(s, sp0);
      graph_acc[m] += r.test_acc / kSeeds;
      flat_acc[m] += r0.test_acc / kSeeds;
    }
    note(s, std::string("planted partition, ") + kModels[m] + ": test accuracy " + fnum(graph_acc[m]) + " with the graph, " + fnum(flat_acc[m]) + " without edges (mean of " + std::to_string(kSeeds) + " datasets, chance 0.333)");
    check(s, graph_acc[m] > 0.80 && graph_acc[m] - flat_acc[m] > 0.08, std::string("node classification, planted partition, ") + kModels[m] + ": test accuracy " + fnum(graph_acc[m]) + " > 0.80 and " + fnum(graph_acc[m] - flat_acc[m]) + " above the no-edge baseline (> 0.08)");
  }

  // result bookkeeping, saved files, early stopping, predict == the evaluation inside training
  {
    nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.30, 1);
    const std::string path = write_graph(s, "pp_main.txt", d);
    // early stopping needs a validation loss that turns up: a copy whose training labels are 40% noise is memorised by a wide net
    nn::GraphData noisy = d;
    gnn::Rng nrng(3);
    for (size_t i = 0; i < noisy.y.size(); ++i)
      if (noisy.train[i] && nrng.uniform() < 0.4) noisy.y[i] = static_cast<int32_t>((noisy.y[i] + 1 + nrng.below(2)) % 3);
    const std::string noisy_path = write_graph(s, "pp_noisy.txt", noisy);
    const std::string out = s.dir + "/node_out";
    GraphTrainSpec sp = spec_for("node", "gcn", noisy_path, out);
    sp.epochs = 400; sp.patience = 15; sp.lr = 0.05; sp.hidden = 64; sp.weight_decay = 0;
    std::vector<std::string> log;
    const GraphTrainResult r = train(s, sp, &log);
    check(s, r.early_stopped && r.epochs_done < 400 && r.best_epoch >= 1 && r.epochs_done - r.best_epoch >= 15 && !r.cancelled,
          "early stopping: stopped at epoch " + std::to_string(r.epochs_done) + " of 400, best epoch " + std::to_string(r.best_epoch) + " (patience 15)");
    check(s, file_exists(out + "/gnn_model.safetensors") && file_exists(out + "/gnn_config.json") && r.out_dir == out, "the best weights and the config are saved to the output directory");
    check(s, std::isfinite(r.val_loss) && std::isfinite(r.test_loss) && r.test_acc >= 0 && r.test_acc <= 1 && std::isfinite(r.train_loss) && r.ms_per_epoch > 0 && r.peak_mb > 0 && r.params > 0 && r.nodes == 300 && r.edges == d.num_edges(),
          "result: finite losses, " + std::to_string(r.params) + " parameters, " + fnum(r.ms_per_epoch, "%.2f") + " ms/epoch, peak " + fnum(r.peak_mb, "%.0f") + " MB");
    bool has_split = false;
    for (const std::string& l : log) has_split = has_split || l.find("labelled nodes: train 60, val 60, test 180") != std::string::npos;
    check(s, has_split && r.split_counts.size() == 1, "the file's own split flags are used (train 60 / val 60 / test 180)");
    GraphPredictSpec ps;
    ps.model_dir = out; ps.data = noisy_path; ps.out_file = s.dir + "/node_pred.tsv";
    const GraphPredictResult pr = predict(s, ps);
    const nn::GraphData back = nn::load_graph(noisy_path);
    const double test_acc = accuracy_on(pr.predicted, back.y, &back.test);
    check(s, pr.count == 300 && pr.predicted.size() == 300 && pr.labelled == 300 && std::fabs(test_acc - r.test_acc) < 1e-12 && std::fabs(pr.accuracy - r.test_acc) < 1e-12 && file_exists(ps.out_file),
          "predict-graph on the training file reproduces the training run's test accuracy exactly (" + fnum(test_acc, "%.4f") + " vs " + fnum(r.test_acc, "%.4f") + ")");
    std::ifstream tsv(ps.out_file);
    std::string line;
    int rows = 0;
    bool fine = true;
    while (std::getline(tsv, line)) {
      std::istringstream ss(line);
      long long id, cls; double prob; std::string lab;
      fine = fine && (ss >> id >> cls >> prob >> lab) && id == rows && cls == pr.predicted[static_cast<size_t>(rows)] && prob > 0.0 && prob <= 1.0;
      ++rows;
    }
    check(s, fine && rows == 300, "predictions TSV: node, class, probability, label for every node");
    // another graph of the same feature width: predict works on any size
    nn::GraphData other = planted(3, 50, 8, 0.10, 0.01, 0.30, 9);
    GraphPredictSpec ps2 = ps;
    ps2.data = write_graph(s, "pp_other.txt", other); ps2.out_file = "";
    const GraphPredictResult pr2 = predict(s, ps2);
    // (the class centres of the generator depend on the seed, so the accuracy on a different dataset says nothing: only the shapes do)
    check(s, pr2.count == 150 && pr2.predicted.size() == 150 && pr2.labelled == 150 && pr2.accuracy >= 0.0 && pr2.accuracy <= 1.0, "predict-graph on a different graph of the same feature width: 150 nodes predicted");
  }

  // a file without split flags: seeded random split of the labelled nodes (deterministic)
  {
    nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.30, 4);
    std::fill(d.train.begin(), d.train.end(), 0); std::fill(d.val.begin(), d.val.end(), 0); std::fill(d.test.begin(), d.test.end(), 0);
    const std::string path = write_graph(s, "pp_nosplit.txt", d);
    GraphTrainSpec sp = spec_for("node", "sage", path);
    sp.epochs = 60; sp.train_frac = 0.3; sp.val_frac = 0.2; sp.seed = 5;
    std::vector<std::string> log;
    const GraphTrainResult a = train(s, sp, &log), b = train(s, sp);
    bool announced = false;
    for (const std::string& l : log) announced = announced || l.find("seeded random split") != std::string::npos;
    check(s, announced && a.split_counts[0].find("train 90, val 60, test 150") != std::string::npos && a.test_acc == b.test_acc && a.val_loss == b.val_loss && a.test_acc > 0.5,
          "no split flags in the file: seeded 30/20/50 split (" + a.split_counts[0] + "), repeatable, test accuracy " + fnum(a.test_acc));
    GraphTrainSpec sp2 = sp;
    sp2.row_normalize = true;
    const GraphTrainResult c = train(s, sp2);
    check(s, std::isfinite(c.val_loss) && c.test_acc > 0.5, "row-normalised features train too (test accuracy " + fnum(c.test_acc) + ")");
  }
  // architecture variants run and learn: deeper nets, SAGE max / no root / normalize, GCN improved, GAT multi-head output, dropout
  {
    nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.30, 2);
    const std::string path = write_graph(s, "pp_var.txt", d);
    struct Var { const char* name; std::function<void(GraphTrainSpec&)> f; };
    const std::vector<Var> vars = {
        {"gcn 3 layers", [](GraphTrainSpec& t) { t.model = "gcn"; t.layers = 3; }},
        {"gcn improved", [](GraphTrainSpec& t) { t.model = "gcn"; t.gcn_improved = true; }},
        {"gcn dropout 0.3", [](GraphTrainSpec& t) { t.model = "gcn"; t.dropout = 0.3; }},
        {"sage max aggregation", [](GraphTrainSpec& t) { t.model = "sage"; t.sage_aggr = "max"; }},
        {"sage no root weight", [](GraphTrainSpec& t) { t.model = "sage"; t.sage_root = false; }},
        {"sage normalize", [](GraphTrainSpec& t) { t.model = "sage"; t.sage_normalize = true; }},
        {"sage 1 layer", [](GraphTrainSpec& t) { t.model = "sage"; t.layers = 1; }},
        {"gat 2 output heads", [](GraphTrainSpec& t) { t.model = "gat"; t.out_heads = 2; }},
        {"gat dropout + attention dropout", [](GraphTrainSpec& t) { t.model = "gat"; t.dropout = 0.2; t.attn_dropout = 0.2; }},
        {"gat 3 layers, slope 0.1", [](GraphTrainSpec& t) { t.model = "gat"; t.layers = 3; t.heads = 2; t.negative_slope = 0.1; }},
        {"label smoothing 0.1", [](GraphTrainSpec& t) { t.model = "gcn"; t.label_smoothing = 0.1; }},
    };
    int ok = 0;
    for (const Var& v : vars) {
      GraphTrainSpec sp = spec_for("node", "gcn", path);
      sp.epochs = 120; sp.lr = 0.02; sp.patience = 0;
      v.f(sp);
      const GraphTrainResult r = train(s, sp);
      const bool good = std::isfinite(r.val_loss) && r.test_acc > 0.7;
      ok += good;
      if (!good) check(s, false, std::string("variant ") + v.name + ": test accuracy " + fnum(r.test_acc));
    }
    check(s, ok == static_cast<int>(vars.size()), std::to_string(vars.size()) + " architecture variants (depth, improved GCN, SAGE max / no root / normalize, multi-head output, dropout, label smoothing) all learn (test accuracy > 0.7)");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// graph classification
// ---------------------------------------------------------------------------------------------------------------------
inline void graph_tests(const Suite& s) {
  gnn::CyclesTrees ct;
  ct.graphs = 240; ct.min_nodes = 6; ct.max_nodes = 14; ct.seed = 3;
  const gnn::GraphSet set = gnn::make_cycles_vs_trees(ct);
  const std::string path = write(s, "ct.txt", gnn::to_text(set));
  for (int m = 0; m < 3; ++m) {
    GraphTrainSpec sp = spec_for("graph", kModels[m], path, s.dir + std::string("/graph_") + kModels[m]);
    sp.epochs = 80; sp.patience = 30; sp.batch_graphs = 16; sp.lr = 0.01; sp.pool = m == 1 ? "meanmax" : "mean";
    std::vector<std::string> log;
    const GraphTrainResult r = train(s, sp, &log);
    check(s, r.test_acc >= 0.9 && r.val_acc >= 0.9 && r.graphs == 240, std::string("graph classification, rings vs trees, ") + kModels[m] + " (" + sp.pool + " pool): test accuracy " + fnum(r.test_acc) + ", val " + fnum(r.val_acc) + " (chance 0.5)");
    GraphPredictSpec ps;
    ps.model_dir = sp.out_dir; ps.data = path; ps.batch_graphs = 16;
    ps.out_file = s.dir + "/graph_pred_" + kModels[m] + ".tsv";
    const GraphPredictResult pr = predict(s, ps);
    int64_t n = 0, hit = 0;
    for (size_t i = 0; i < set.graphs.size(); ++i)
      if (set.graphs[i].split == gnn::Split::Test) { ++n; hit += pr.predicted[i] == set.graphs[i].label; }
    check(s, pr.count == 240 && n > 0 && std::fabs(static_cast<double>(hit) / static_cast<double>(n) - r.test_acc) < 1e-12,
          std::string("predict-graph on the test graphs reproduces the training run's test accuracy exactly (") + fnum(r.test_acc, "%.4f") + ")");
    // batching with offsets: the prediction for a graph must not depend on which graphs share its batch
    GraphPredictSpec p1 = ps, p2 = ps, p3 = ps;
    p1.batch_graphs = 1; p1.out_file = s.dir + "/gp1.tsv";
    p2.batch_graphs = 7; p2.out_file = s.dir + "/gp2.tsv";
    p3.batch_graphs = 240; p3.out_file = s.dir + "/gp3.tsv";
    const GraphPredictResult r1 = predict(s, p1), r2 = predict(s, p2), r3 = predict(s, p3);
    auto probs = [](const std::string& f) { std::vector<double> v; std::ifstream in(f); std::string l; while (std::getline(in, l)) { std::istringstream ss(l); long long id, c; double p; ss >> id >> c >> p; v.push_back(p); } return v; };
    const auto a = probs(p1.out_file), b = probs(p2.out_file), c = probs(p3.out_file), d0 = probs(ps.out_file);
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max({worst, std::fabs(a[i] - b[i]), std::fabs(a[i] - c[i]), std::fabs(a[i] - d0[i])});
    check(s, r1.predicted == pr.predicted && r2.predicted == pr.predicted && r3.predicted == pr.predicted && a.size() == 240 && worst < 2e-3,
          std::string("batch-size independence (") + kModels[m] + "): batches of 1, 7, 16 and all 240 graphs give the same predictions, probabilities within " + fnum(worst, "%.1e"));
  }
  // readouts
  for (const char* pool : {"max", "sum", "meanmax"}) {
    GraphTrainSpec sp = spec_for("graph", "gcn", path);
    sp.epochs = 80; sp.patience = 30; sp.batch_graphs = 16; sp.pool = pool; sp.lr = 0.01;
    const GraphTrainResult r = train(s, sp);
    check(s, r.test_acc >= 0.85, std::string("graph classification with ") + pool + " pooling (gcn): test accuracy " + fnum(r.test_acc) + " >= 0.85");
  }
  // a graph set without split flags: seeded split of the graphs
  {
    gnn::GraphSet nosplit = set;
    for (auto& g : nosplit.graphs) g.split = gnn::Split::None;
    GraphTrainSpec sp = spec_for("graph", "sage", write(s, "ct_nosplit.txt", gnn::to_text(nosplit)));
    sp.epochs = 50; sp.batch_graphs = 16; sp.seed = 3;
    std::vector<std::string> log;
    const GraphTrainResult a = train(s, sp, &log), b = train(s, sp);
    bool announced = false;
    for (const std::string& l : log) announced = announced || l.find("seeded random split of the graphs") != std::string::npos;
    check(s, announced && a.test_acc == b.test_acc && a.val_loss == b.val_loss && a.test_acc >= 0.85, "graph set without split flags: seeded split, repeatable, test accuracy " + fnum(a.test_acc));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// link prediction
// ---------------------------------------------------------------------------------------------------------------------
inline void link_tests(const Suite& s) {
  // 8 communities of 40 nodes: 85% of the edges are inside a community, a random pair is inside one with probability 12%. A predictor
  // that knew the communities exactly would reach an AUC of about 0.86; the features only hint at them.
  nn::GraphData d = planted(8, 40, 8, 0.20, 0.005, 0.3, 6);
  const std::string path = write_graph(s, "pp_link.txt", d);
  for (int m = 0; m < 3; ++m) {
    GraphTrainSpec sp = spec_for("link", kModels[m], path, s.dir + std::string("/link_") + kModels[m]);
    sp.epochs = 150; sp.patience = 30; sp.lr = 0.01; sp.heads = 2;
    const GraphTrainResult r = train(s, sp);
    check(s, r.test_auc > 0.75 && r.val_auc > 0.70 && r.test_ap > 0.70,
          std::string("link prediction, community graph, ") + kModels[m] + ": test AUC " + fnum(r.test_auc) + ", val AUC " + fnum(r.val_auc) + ", test AP " + fnum(r.test_ap) + " (chance 0.5)");
  }
  {
    GraphTrainSpec sp = spec_for("link", "gcn", path, s.dir + "/link_mlp");
    sp.epochs = 150; sp.patience = 30; sp.decoder = "mlp"; sp.decoder_hidden = 16;
    const GraphTrainResult r = train(s, sp);
    check(s, r.test_auc > 0.75, "link prediction with the MLP decoder (gcn): test AUC " + fnum(r.test_auc) + " > 0.75");
    GraphTrainSpec sp2 = spec_for("link", "gcn", path);
    sp2.epochs = 100; sp2.patience = 30; sp2.link_disjoint = 0.3;
    const GraphTrainResult r2 = train(s, sp2);
    check(s, r2.test_auc > 0.70, "link prediction with a disjoint supervision share of 30% of the training edges (gcn): test AUC " + fnum(r2.test_auc) + " > 0.70");
  }
  // No leakage: a random graph whose edges carry no information about the features. Anything above chance would mean that held-out
  // edges reach the model (through message passing or the loss).
  {
    const nn::GraphData rnd = planted(2, 150, 8, 0.03, 0.03, 0.0, 8);  // same edge probability inside and across blocks, pure-noise features
    for (const char* model : {"gcn", "gat"}) {
      GraphTrainSpec sp = spec_for("link", model, write_graph(s, "rnd_link.txt", rnd));
      sp.epochs = 80; sp.patience = 0; sp.heads = 2;
      const GraphTrainResult r = train(s, sp);
      check(s, r.test_auc > 0.35 && r.test_auc < 0.65, std::string("no leakage of held-out edges (") + model + "): AUC " + fnum(r.test_auc) + " on a graph with random edges stays near 0.5");
    }
  }
  // predict: score given pairs, rank candidates of a node
  {
    GraphPredictSpec ps;
    ps.model_dir = s.dir + "/link_gcn"; ps.data = path;
    std::vector<std::string> log;
    ps.node = 5; ps.top_k = 6; ps.out_file = s.dir + "/link_rank.tsv";
    const GraphPredictResult r = predict(s, ps, &log);
    std::set<int32_t> neighbours;
    for (size_t e = 0; e < d.src.size(); ++e) { if (d.src[e] == 5) neighbours.insert(d.dst[e]); if (d.dst[e] == 5) neighbours.insert(d.src[e]); }
    bool sorted = r.pairs.size() == 6 && r.score.size() == 6, fine = true;
    for (size_t i = 0; i < r.pairs.size(); ++i) {
      sorted = sorted && (i == 0 || r.score[i] <= r.score[i - 1]) && r.score[i] >= 0 && r.score[i] <= 1;
      fine = fine && r.pairs[i].first == 5 && r.pairs[i].second != 5 && !neighbours.count(r.pairs[i].second);
    }
    check(s, sorted && fine && r.count == 6, "predict-graph --node: the 6 best-scored candidates, sorted, none already linked, none the node itself");
    // pairs file: all known edges (positives) against as many random non-edges: the trained model must rank them
    gnn::Rng rng(3);
    std::set<uint64_t> known;
    for (size_t e = 0; e < d.src.size(); ++e) known.insert(gnn::pair_key(d.num_nodes, d.src[e], d.dst[e]));
    std::vector<std::pair<int32_t, int32_t>> pos, neg;
    for (uint64_t k : known) pos.emplace_back(static_cast<int32_t>(k / static_cast<uint64_t>(d.num_nodes)), static_cast<int32_t>(k % static_cast<uint64_t>(d.num_nodes)));
    while (neg.size() < pos.size()) {
      const int32_t u = static_cast<int32_t>(rng.below(static_cast<uint64_t>(d.num_nodes))), v = static_cast<int32_t>(rng.below(static_cast<uint64_t>(d.num_nodes)));
      if (u != v && !known.count(gnn::pair_key(d.num_nodes, u, v))) neg.emplace_back(u, v);
    }
    std::string text = "# pairs to score\n";
    for (const auto& p : pos) text += std::to_string(p.first) + " " + std::to_string(p.second) + "\n";
    for (const auto& p : neg) text += std::to_string(p.first) + "\t" + std::to_string(p.second) + "\n";
    GraphPredictSpec pp = ps;
    pp.node = -1; pp.pairs_file = write(s, "pairs.txt", text); pp.out_file = "";
    const GraphPredictResult pr = predict(s, pp);
    std::vector<float> score = pr.score;
    std::vector<uint8_t> label(score.size(), 0);
    for (size_t i = 0; i < pos.size(); ++i) label[i] = 1;
    const double auc = gnn::roc_auc(score, label);
    check(s, pr.pairs.size() == pos.size() + neg.size() && pr.score.size() == pr.pairs.size() && auc > 0.80, "predict-graph --pairs: " + std::to_string(pr.pairs.size()) + " pairs scored in file order, AUC of the graph's edges against random non-edges " + fnum(auc));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// determinism
// ---------------------------------------------------------------------------------------------------------------------
inline void determinism_tests(const Suite& s) {
  nn::GraphData d = planted(3, 60, 8, 0.10, 0.01, 0.3, 2);
  const std::string node_path = write_graph(s, "det_node.txt", d);
  gnn::CyclesTrees ct; ct.graphs = 80; ct.seed = 2;
  const std::string set_path = write(s, "det_set.txt", gnn::to_text(gnn::make_cycles_vs_trees(ct)));
  const std::string link_path = write_graph(s, "det_link.txt", planted(3, 50, 8, 0.15, 0.01, 0.3, 3));
  struct Case { const char* name; GraphTrainSpec sp; };
  std::vector<Case> cases;
  { GraphTrainSpec sp = spec_for("node", "gcn", node_path); sp.epochs = 30; sp.dropout = 0.3; cases.push_back({"node gcn + dropout", sp}); }
  { GraphTrainSpec sp = spec_for("node", "gat", node_path); sp.epochs = 20; sp.heads = 2; sp.dropout = 0.2; sp.attn_dropout = 0.2; cases.push_back({"node gat + dropout + attention dropout", sp}); }
  { GraphTrainSpec sp = spec_for("node", "sage", node_path); sp.epochs = 30; sp.sage_aggr = "max"; cases.push_back({"node sage max", sp}); }
  { GraphTrainSpec sp = spec_for("graph", "sage", set_path); sp.epochs = 15; sp.batch_graphs = 8; cases.push_back({"graph sage", sp}); }
  { GraphTrainSpec sp = spec_for("graph", "gat", set_path); sp.epochs = 8; sp.batch_graphs = 8; sp.heads = 2; sp.dropout = 0.2; cases.push_back({"graph gat + dropout", sp}); }
  { GraphTrainSpec sp = spec_for("link", "gcn", link_path); sp.epochs = 20; cases.push_back({"link gcn", sp}); }
  { GraphTrainSpec sp = spec_for("link", "gat", link_path); sp.epochs = 10; sp.heads = 2; sp.decoder = "mlp"; cases.push_back({"link gat + mlp decoder", sp}); }
  int identical = 0, differ = 0;
  for (const Case& c : cases) {
    GraphTrainSpec a = c.sp, b = c.sp, o = c.sp;
    a.out_dir = s.dir + "/det_a"; b.out_dir = s.dir + "/det_b"; o.out_dir = s.dir + "/det_o";
    a.seed = b.seed = 7; o.seed = 8;
    const GraphTrainResult ra = train(s, a), rb = train(s, b), ro = train(s, o);
    const bool same = same_weights(a.out_dir, b.out_dir) && ra.epochs_done == rb.epochs_done && ra.best_epoch == rb.best_epoch && same_value(ra.train_loss, rb.train_loss) && same_value(ra.val_loss, rb.val_loss) &&
                      same_value(ra.test_loss, rb.test_loss) && same_value(ra.val_acc, rb.val_acc) && same_value(ra.val_auc, rb.val_auc) && same_value(ra.test_auc, rb.test_auc);
    const bool other = !same_weights(a.out_dir, o.out_dir);
    identical += same; differ += other;
    if (!same || !other) check(s, false, std::string("determinism, ") + c.name + ": same seed identical = " + (same ? "yes" : "NO") + ", other seed differs = " + (other ? "yes" : "NO"));
  }
  check(s, identical == static_cast<int>(cases.size()) && differ == static_cast<int>(cases.size()),
        std::to_string(cases.size()) + " configurations (node / graph / link, dropout, attention dropout, max aggregation, MLP decoder): the same seed gives bit-identical weights and metrics, another seed different weights");
}

// ---------------------------------------------------------------------------------------------------------------------
// error paths
// ---------------------------------------------------------------------------------------------------------------------
inline void error_tests(const Suite& s) {
  nn::GraphData d = planted(3, 30, 8, 0.12, 0.01, 0.3, 1);
  const std::string good = write_graph(s, "err_good.txt", d);
  std::string msg;
  auto expect = [&](const std::string& what, const GraphTrainSpec& sp, const char* contains) {
    std::string m;
    const bool ok = throws_with([&] { train(s, sp); }, contains, &m);
    check(s, ok, "error: " + what + (ok ? "" : " (got '" + m + "')"));
  };
  // the data
  {
    std::string text = nn::to_text(d);
    text += "e 0 999\n";
    expect("an edge index outside the graph", spec_for("node", "gcn", write(s, "err_edge.txt", text)), "outside");
    std::string neg = nn::to_text(d) + "e -1 2\n";
    expect("a negative edge index", spec_for("node", "gcn", write(s, "err_neg.txt", neg)), "graph");
    std::string badlabel = nn::to_text(d);
    badlabel.replace(badlabel.find("\nn 0 ") + 5, 1, "9");
    expect("a label outside [0, classes)", spec_for("node", "gcn", write(s, "err_label.txt", badlabel)), "label");
  }
  expect("a missing data file", spec_for("node", "gcn", s.dir + "/nope.txt"), "cannot open");
  expect("no data file given", spec_for("node", "gcn", ""), "no data file");
  expect("a graph-set file given to the node task", spec_for("node", "gcn", write(s, "err_set.txt", "aic-graphset 1\nfeatures 1 classes 2\ng 0 train 1 0\nx 1\n")), "aic-graph");
  expect("a node-graph file given to the graph task", spec_for("graph", "gcn", good), "aic-graphset");
  expect("a node-graph file with 3 edges for link prediction", spec_for("link", "gcn", write(s, "err_few.txt", "aic-graph 1\nnodes 4 features 1 classes 2\nn 0 0 train 1\nn 1 1 train 1\nn 2 0 val 1\nn 3 1 test 1\ne 0 1\ne 1 2\ne 2 3\n")), "too few");
  {
    nn::GraphData nolab = d;
    std::fill(nolab.train.begin(), nolab.train.end(), 0);
    nolab.train[0] = 1;
    nolab.y[0] = -1;
    expect("training nodes without labels", spec_for("node", "gcn", write_graph(s, "err_nolab.txt", nolab)), "no labelled training node");
    nn::GraphData one = d;
    one.num_classes = 1;
    std::fill(one.y.begin(), one.y.end(), 0);
    expect("a single class", spec_for("node", "gcn", write_graph(s, "err_oneclass.txt", one)), "fewer than 2 classes");
    gnn::CyclesTrees ct; ct.graphs = 10;
    gnn::GraphSet set = gnn::make_cycles_vs_trees(ct);
    for (auto& g : set.graphs) g.split = gnn::Split::Test;
    expect("no training graph in the set", spec_for("graph", "gcn", write(s, "err_notrain.txt", gnn::to_text(set))), "no labelled training graph");
    GraphTrainSpec sp = spec_for("graph", "gcn", write(s, "err_set_ok.txt", gnn::to_text(gnn::make_cycles_vs_trees(ct))));
    sp.epochs = 2;
    check(s, train(s, sp).epochs_done == 2, "(control) the same set with splits trains");
  }
  // hyper-parameters
  {
    gnn::CyclesTrees small; small.graphs = 12;
    const std::string set_ok = write(s, "err_set_ok2.txt", gnn::to_text(gnn::make_cycles_vs_trees(small)));
    nn::GraphData flagless = d;
    std::fill(flagless.train.begin(), flagless.train.end(), 0); std::fill(flagless.val.begin(), flagless.val.end(), 0); std::fill(flagless.test.begin(), flagless.test.end(), 0);
    const std::string no_flags = write_graph(s, "err_noflags.txt", flagless);
    auto bad = [&](const char* what, const char* contains, const std::function<void(GraphTrainSpec&)>& f) { GraphTrainSpec sp = spec_for("node", "gcn", good); sp.epochs = 3; f(sp); expect(what, sp, contains); };
    bad("an unknown model", "model", [](GraphTrainSpec& t) { t.model = "gin"; });
    bad("an unknown task", "task", [](GraphTrainSpec& t) { t.task = "edge"; });
    bad("zero layers", "layers", [](GraphTrainSpec& t) { t.layers = 0; });
    bad("zero hidden channels", "hidden", [](GraphTrainSpec& t) { t.hidden = 0; });
    bad("zero heads (gat)", "heads", [](GraphTrainSpec& t) { t.model = "gat"; t.heads = 0; });
    bad("dropout 1.0", "dropout", [](GraphTrainSpec& t) { t.dropout = 1.0; });
    bad("a negative learning rate", "learning rate", [](GraphTrainSpec& t) { t.lr = -1; });
    bad("zero epochs", "epochs", [](GraphTrainSpec& t) { t.epochs = 0; });
    bad("a NaN learning rate", "learning rate", [](GraphTrainSpec& t) { t.lr = std::nan(""); });
    bad("an unknown SAGE aggregation", "aggregation", [](GraphTrainSpec& t) { t.model = "sage"; t.sage_aggr = "sum"; });
    bad("memory_mb = 0", "memory", [](GraphTrainSpec& t) { t.memory_mb = 0; });
    bad("an unknown pooling", "pool", [&](GraphTrainSpec& t) { t.task = "graph"; t.data = set_ok; t.pool = "median"; });
    bad("an unknown link decoder", "decoder", [](GraphTrainSpec& t) { t.task = "link"; t.decoder = "bilinear"; });
    bad("split fractions that leave no test nodes (file without flags)", "split", [&](GraphTrainSpec& t) { t.data = no_flags; t.train_frac = 0.9; t.val_frac = 0.2; });
    bad("a zero training fraction (file without flags)", "split", [&](GraphTrainSpec& t) { t.data = no_flags; t.train_frac = 0.0; });
  }
  // a diverged run is reported, not hidden: features near the float limit overflow the first layer and make the loss non-finite
  {
    nn::GraphData huge = d;
    for (size_t i = 0; i < huge.x.size(); ++i) huge.x[i] = (i % 2 ? 2.5e38f : -2.5e38f);
    GraphTrainSpec sp = spec_for("node", "gcn", write_graph(s, "err_huge.txt", huge));
    sp.epochs = 20;
    std::string m;
    const bool threw = throws_with([&] { train(s, sp); }, "training loss became", &m);
    check(s, threw, "a diverging run (features of 2.5e38) ends in a readable error about the loss, not in silent NaN weights" + (threw ? std::string() : " (got '" + m + "')"));
  }
  // the output directory is checked before training starts
  {
    GraphTrainSpec sp = spec_for("node", "gcn", good, "/proc/aic_no_such_dir/out");
    std::vector<std::string> log;
    bool threw = false;
    try { train(s, sp, &log); } catch (const std::runtime_error& e) { threw = std::string(e.what()).find("output directory") != std::string::npos; }
    bool trained = false;
    for (const std::string& l : log) trained = trained || l.find("epoch") == 0;
    check(s, threw && !trained, "an unwritable output directory is refused before any epoch runs");
  }
  // prediction
  {
    GraphTrainSpec sp = spec_for("node", "gcn", good, s.dir + "/err_model");
    sp.epochs = 5;
    train(s, sp);
    GraphPredictSpec ps;
    ps.model_dir = s.dir + "/err_model";
    nn::GraphData f5 = planted(3, 30, 5, 0.12, 0.01, 0.3, 1);
    ps.data = write_graph(s, "err_f5.txt", f5);
    std::string m;
    bool ok = throws_with([&] { predict(s, ps); }, "feature dimension mismatch", &m);
    check(s, ok && m.find("8") != std::string::npos && m.find("5") != std::string::npos, "predict-graph: a feature-dimension mismatch is reported with both sizes (\"" + m + "\")");
    // training and prediction on a different feature width
    const nn::GraphData more_classes = planted(5, 30, 8, 0.12, 0.01, 0.3, 1);
    ps.data = write_graph(s, "err_c5.txt", more_classes);
    check(s, throws_with([&] { predict(s, ps); }, "classes"), "predict-graph: data with more classes than the model predicts is an error");
    ps.data = good; ps.model_dir = s.dir + "/no_such_model";
    check(s, throws_with([&] { predict(s, ps); }, "gnn_config.json") || throws_with([&] { predict(s, ps); }, "cannot"), "predict-graph: a missing model directory is an error");
    ps.model_dir = s.dir + "/err_model"; ps.data = s.dir + "/missing.txt";
    check(s, throws_with([&] { predict(s, ps); }, "cannot open"), "predict-graph: a missing data file is an error");
    // config of one architecture with the weights of another
    GraphTrainSpec gat = spec_for("node", "gat", good, s.dir + "/err_gat");
    gat.epochs = 3; gat.heads = 2;
    train(s, gat);
    fs::create_directories(s.dir + "/err_mix");
    fs::copy_file(s.dir + "/err_model/gnn_config.json", s.dir + "/err_mix/gnn_config.json", fs::copy_options::overwrite_existing);
    fs::copy_file(s.dir + "/err_gat/gnn_model.safetensors", s.dir + "/err_mix/gnn_model.safetensors", fs::copy_options::overwrite_existing);
    ps.model_dir = s.dir + "/err_mix"; ps.data = good;
    check(s, throws_with([&] { predict(s, ps); }, "tensor"), "predict-graph: a config that does not belong to the weights file is an error naming the tensor");
    // truncated / corrupt weights
    {
      const std::string st = s.dir + "/err_mix/gnn_model.safetensors";
      fs::copy_file(s.dir + "/err_model/gnn_model.safetensors", st, fs::copy_options::overwrite_existing);
      fs::resize_file(st, fs::file_size(st) / 2);
      check(s, throws_with([&] { predict(s, ps); }, "") , "predict-graph: a truncated weights file is an error, not a crash");
    }
    // link prediction without --pairs / --node
    GraphTrainSpec lk = spec_for("link", "gcn", good, s.dir + "/err_link");
    lk.epochs = 3;
    train(s, lk);
    GraphPredictSpec lp;
    lp.model_dir = s.dir + "/err_link"; lp.data = good;
    check(s, throws_with([&] { predict(s, lp); }, "--pairs"), "predict-graph (link) without --pairs or --node is an error");
    lp.node = 9999;
    check(s, throws_with([&] { predict(s, lp); }, "outside"), "predict-graph (link): a --node outside the graph is an error");
    lp.node = -1; lp.pairs_file = write(s, "bad_pairs.txt", "0 1\n2 99999\n");
    check(s, throws_with([&] { predict(s, lp); }, "outside"), "predict-graph (link): a pairs file with a node id outside the graph is an error");
    lp.pairs_file = write(s, "bad_pairs2.txt", "0 1\n7\n");
    check(s, throws_with([&] { predict(s, lp); }, "two node ids"), "predict-graph (link): a pairs line with one id is an error");
  }
  // cancelling stops cleanly and saves nothing
  {
    GraphTrainSpec sp = spec_for("node", "gcn", good, s.dir + "/cancel_out");
    sp.epochs = 500; sp.patience = 0; sp.log_every = 1;
    engine::Control control;
    int steps = 0;
    const engine::EventSink sink = [&](const engine::Event& e) { if (e.kind == engine::Event::Kind::Progress && ++steps == 3) control.cancel(); };
    const GraphTrainResult r = train_with(s, sp, sink, control);
    check(s, r.cancelled && r.epochs_done == 3 && !file_exists(s.dir + "/cancel_out/gnn_model.safetensors"), "cancelling from the event sink stops after the current epoch (" + std::to_string(r.epochs_done) + " epochs) and writes no model");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// memory
// ---------------------------------------------------------------------------------------------------------------------
inline void memory_tests(const Suite& s) {
  nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.3, 1);
  const std::string node_path = write_graph(s, "mem_node.txt", d);
  gnn::CyclesTrees ct; ct.graphs = 60; ct.seed = 1;
  const std::string set_path = write(s, "mem_set.txt", gnn::to_text(gnn::make_cycles_vs_trees(ct)));
  struct T { const char* task; const char* path; };
  for (const T& t : {T{"node", node_path.c_str()}, T{"graph", set_path.c_str()}, T{"link", node_path.c_str()}}) {
    const std::string mem_out = s.dir + "/mem_out_" + t.task;
    GraphTrainSpec sp = spec_for(t.task, "gat", t.path, mem_out);
    sp.dry_run = true; sp.heads = 4; sp.hidden = 8;
    const GraphTrainResult dry = train(s, sp);
    const double total = dry.memory.total_mb();
    check(s, dry.dry_run && dry.epochs_done == 0 && total > 0 && dry.memory.arena_mb > 0 && dry.memory.io_mb > 0 && dry.memory.state_mb > 0 && !file_exists(mem_out + "/gnn_model.safetensors") && !fs::exists(mem_out),
          std::string("dry run (") + t.task + "): plans " + fnum(total, "%.2f") + " MB (activations " + fnum(dry.memory.arena_mb, "%.2f") + ", buffers " + fnum(dry.memory.io_mb, "%.2f") + ", optimizer " + fnum(dry.memory.state_mb, "%.3f") + ", host " + fnum(dry.memory.host_mb, "%.2f") + "), trains nothing");
    // the budget is exact: one MB under the plan is refused with a readable message, one MB over trains
    GraphTrainSpec under = sp;
    under.dry_run = false; under.epochs = 2;
    under.memory_mb = std::max<int64_t>(1, static_cast<int64_t>(std::floor(total)) - 1);
    std::string m;
    const bool refused = total > 2.5 ? throws_with([&] { train(s, under); }, "too large", &m) : true;
    GraphTrainSpec over = under;
    over.memory_mb = static_cast<int64_t>(std::ceil(total)) + 1;
    const GraphTrainResult ok = train(s, over);
    check(s, refused && ok.epochs_done == 2 && (total <= 2.5 || (m.find("memory budget") != std::string::npos && m.find("--memory-mb") != std::string::npos)),
          std::string("memory budget (") + t.task + "): " + std::to_string(under.memory_mb) + " MB refused (\"" + m.substr(0, 90) + "...\"), " + std::to_string(over.memory_mb) + " MB trains");
  }
  // the device's single-buffer limit (the OpenCL max allocation) is a second way to run out: refused with the sizes, before allocating
  {
    GraphTrainSpec sp = spec_for("node", "gcn", node_path);
    sp.epochs = 2; sp.hidden = 16;
    std::string m;
    LimitedBackend tiny(4096), roomy(int64_t{1} << 30);
    engine::Control c1, c2;
    const engine::EventSink quiet = [](const engine::Event&) {};
    const bool refused = throws_with([&] { engine::train_graph_model_on(tiny, sp, quiet, c1); }, "too large for the device", &m);
    const GraphTrainResult ok = engine::train_graph_model_on(roomy, sp, quiet, c2);
    check(s, refused && m.find("limited-device") != std::string::npos && m.find("--cpu 1") != std::string::npos && ok.epochs_done == 2 && ok.backend == "limited-device",
          "a device whose largest buffer is 4 KB refuses the graph with the buffer sizes (\"" + m.substr(0, 110) + "...\"); a 1 GB limit trains");
  }
  // the standalone estimator (used for the 1 GB table below) agrees with the plan that a real run makes
  {
    GraphTrainSpec sp = spec_for("node", "gcn", node_path);
    sp.dry_run = true; sp.hidden = 16;
    const GraphTrainResult dry = train(s, sp);
    gnn::GnnConfig cfg;
    cfg.kind = gnn::Kind::Gcn; cfg.in_dim = 8; cfg.out_dim = 3; cfg.layers = 2; cfg.hidden = 16;
    const engine::GraphMemory est = engine::estimate_node_training(cfg, d.num_nodes, d.num_edges());
    const double rel = std::fabs(est.total_mb() - dry.memory.total_mb()) / dry.memory.total_mb();
    check(s, rel < 0.05, "estimate_node_training (" + fnum(est.total_mb(), "%.2f") + " MB) agrees with the plan of a real run (" + fnum(dry.memory.total_mb(), "%.2f") + " MB): " + fnum(100 * rel, "%.1f") + "% apart");
  }
  // the tightest budget never crashes: every task refuses cleanly
  {
    int refused = 0;
    for (const T& t : {T{"node", node_path.c_str()}, T{"graph", set_path.c_str()}, T{"link", node_path.c_str()}}) {
      GraphTrainSpec sp = spec_for(t.task, "gcn", t.path);
      sp.memory_mb = 1; sp.hidden = 256; sp.layers = 3;
      refused += throws_with([&] { train(s, sp); }, "too large");
    }
    check(s, refused == 3, "a 1 MB budget refuses node, graph and link training with 'too large' (no allocation, no crash)");
  }
  // largest graph that trains inside 1 GB, for the three models
  struct Ref { const char* name; int64_t features; int hidden, heads; double degree; };
  const std::vector<Ref> refs = {{"Cora-like features (1433), hidden 16", 1433, 16, 8, 4}, {"64 features, hidden 64", 64, 64, 8, 4}, {"16 features, hidden 16", 16, 16, 8, 4}};
  for (const Ref& ref : refs) {
    int64_t nodes[3] = {0, 0, 0};
    for (int m = 0; m < 3; ++m) {
      gnn::GnnConfig cfg;
      cfg.kind = gnn::parse_kind(kModels[m]); cfg.task = gnn::Task::Node;
      cfg.in_dim = ref.features; cfg.out_dim = 7; cfg.layers = 2; cfg.hidden = ref.hidden; cfg.heads = ref.heads; cfg.out_heads = 1;
      engine::GraphMemory at;
      int64_t edges = 0;
      const int64_t n = engine::max_trainable_nodes(cfg, ref.degree, 1024.0, &at, &edges);
      nodes[m] = n;
      note(s, std::string("largest node-classification graph under 1 GB, ") + kModels[m] + ", " + ref.name + ", avg degree " + fnum(ref.degree, "%.0f") + ": " + std::to_string(n) + " nodes, " + std::to_string(edges) + " edges (planned " + fnum(at.total_mb(), "%.0f") + " MB: activations " + fnum(at.arena_mb, "%.0f") + ", buffers " + fnum(at.io_mb, "%.0f") + ", optimizer " + fnum(at.state_mb, "%.1f") + ", host " + fnum(at.host_mb, "%.0f") + ")");
      // the search result is the boundary: it fits, a node more (or 1% more) does not
      const int64_t bigger = n + std::max<int64_t>(2, n / 100);
      bool too_big = false;
      try { too_big = engine::estimate_node_training(cfg, bigger, static_cast<int64_t>(static_cast<double>(bigger) * ref.degree)).total_mb() > 1024.0; } catch (const std::exception&) { too_big = true; }
      check(s, n > 10000 && at.total_mb() <= 1024.0 && too_big && edges == static_cast<int64_t>(static_cast<double>(n) * ref.degree), std::string("max_trainable_nodes (") + kModels[m] + ", " + ref.name + "): " + std::to_string(n) + " nodes fit 1024 MB (" + fnum(at.total_mb(), "%.1f") + "), 1% more do not");
    }
    check(s, nodes[2] <= nodes[0] && nodes[2] <= nodes[1], std::string("GAT (multi-head attention keeps per-edge activations) fits fewer nodes than GCN / SAGE: ") + std::to_string(nodes[2]) + " vs " + std::to_string(nodes[0]) + " / " + std::to_string(nodes[1]));
  }
  {
    gnn::GnnConfig cfg;
    cfg.kind = gnn::Kind::Gcn; cfg.task = gnn::Task::Node; cfg.in_dim = 64; cfg.out_dim = 7; cfg.layers = 2; cfg.hidden = 16;
    const int64_t a = engine::max_trainable_nodes(cfg, 4, 256.0), b = engine::max_trainable_nodes(cfg, 4, 512.0), c = engine::max_trainable_nodes(cfg, 4, 1024.0);
    const int64_t denser = engine::max_trainable_nodes(cfg, 16, 1024.0);
    gnn::GnnConfig wide = cfg;
    wide.hidden = 128;
    const int64_t wider = engine::max_trainable_nodes(wide, 4, 1024.0);
    // everything but the fixed process allowance grows with the graph: nodes ~ (budget - allowance)
    const double base = engine::estimate_node_training(cfg, 16, 64).base_mb;
    const double want = (1024.0 - base) / (256.0 - base);
    check(s, a < b && b < c && base > 0 && std::fabs(static_cast<double>(c) / static_cast<double>(a) - want) < 0.2 && denser < c && wider < c,
          "max_trainable_nodes scales linearly with the budget above the " + fnum(base, "%.0f") + " MB process allowance (" + std::to_string(a) + " / " + std::to_string(b) + " / " + std::to_string(c) +
              " nodes at 256 / 512 / 1024 MB, ratio " + fnum(static_cast<double>(c) / static_cast<double>(a), "%.2f") + " vs " + fnum(want, "%.2f") + ") and falls with degree (" + std::to_string(denser) + ") and width (" + std::to_string(wider) + ")");
    check(s, engine::max_trainable_nodes(cfg, 4, 0.0001) == 0, "max_trainable_nodes: a budget too small even for 16 nodes gives 0");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// stress and real size
// ---------------------------------------------------------------------------------------------------------------------
inline void stress_tests(const Suite& s) {
  const int64_t N = static_cast<int64_t>(20000 * s.stress_scale);
  gnn::CitationLike cl;
  cl.nodes = N; cl.classes = 8; cl.features = 128; cl.avg_degree = 5.0; cl.words_per_node = 12; cl.val = N / 10; cl.test = N / 5; cl.seed = 5;
  std::string path;
  {  // the generated graph is dropped before training: only the engine's own memory counts towards VmHWM
    const nn::GraphData d = gnn::make_citation_like(cl);
    path = write_graph(s, "stress_node.txt", d);
    note(s, "stress graph: " + std::to_string(d.num_nodes) + " nodes, " + std::to_string(d.num_edges()) + " directed edges, " + std::to_string(d.num_features) + " features, " + std::to_string(d.num_classes) + " classes");
  }
  for (int m = 0; m < 3; ++m) {
    GraphTrainSpec sp = spec_for("node", kModels[m], path);
    sp.epochs = 8; sp.patience = 0; sp.lr = 0.05; sp.row_normalize = true; sp.heads = 4; sp.hidden = 16; sp.log_every = 4;
    const double t0 = now_s();
    const GraphTrainResult r = train(s, sp);
    const double secs = now_s() - t0;
    note(s, std::string("stress node ") + kModels[m] + ": " + std::to_string(r.nodes) + " nodes / " + std::to_string(r.edges) + " edges, " + fnum(r.ms_per_epoch, "%.1f") + " ms/epoch, " + fnum(secs, "%.1f") + " s in all, VmHWM " + fnum(r.peak_mb, "%.0f") + " MB, planned " + fnum(r.memory.total_mb(), "%.0f") + " MB, val acc " + fnum(r.val_acc) + " (chance 0.125)");
    check(s, r.epochs_done == 8 && std::isfinite(r.train_loss) && r.train_loss < std::log(8.0) && r.val_acc > 0.2 && (AIC_ASAN_BUILD || r.peak_mb < 1024) && (AIC_ASAN_BUILD || r.peak_mb <= r.memory.total_mb() * 1.3 + s.slack_mb) && secs < 300,
          std::string("stress, node classification, ") + kModels[m] + ", 100k edges: loss " + fnum(r.train_loss) + " < ln 8, val acc " + fnum(r.val_acc) + ", VmHWM " + fnum(r.peak_mb, "%.0f") + " MB <= 1.3 x planned (" + fnum(r.memory.total_mb(), "%.0f") + ") + " + fnum(s.slack_mb, "%.0f"));
  }
  // a hub: one node with ~50k neighbours (degree 50000 against a mean of 2): the segment softmax / max / sum of that one segment must
  // stay exact and quick (a star: the label of a leaf is its own feature sign, the hub's neighbourhood carries no information)
  {
    const int64_t leaves = static_cast<int64_t>(50000 * s.stress_scale);
    nn::GraphData star;
    star.num_nodes = leaves + 1; star.num_features = 4; star.num_classes = 2;
    gnn::Rng rng(21);
    star.x.resize(static_cast<size_t>(star.num_nodes * 4));
    star.y.resize(static_cast<size_t>(star.num_nodes));
    star.train.assign(static_cast<size_t>(star.num_nodes), 0); star.val = star.train; star.test = star.train;
    for (int64_t i = 0; i < star.num_nodes; ++i) {
      const int label = static_cast<int>(rng.below(2));
      star.y[static_cast<size_t>(i)] = label;
      for (int f = 0; f < 4; ++f) star.x[static_cast<size_t>(i * 4 + f)] = (label ? 1.0f : -1.0f) * (f == 0 ? 1.0f : 0.2f) + static_cast<float>(rng.uniform() - 0.5);
      (i % 5 == 0 ? star.train : i % 5 == 1 ? star.val : star.test)[static_cast<size_t>(i)] = 1;
    }
    for (int64_t i = 1; i < star.num_nodes; ++i) { star.src.push_back(0); star.dst.push_back(static_cast<int32_t>(i)); star.src.push_back(static_cast<int32_t>(i)); star.dst.push_back(0); }
    const std::string star_path = write_graph(s, "stress_star.txt", star);
    for (int m = 0; m < 3; ++m) {
      GraphTrainSpec sp = spec_for("node", kModels[m], star_path);
      sp.epochs = 6; sp.patience = 0; sp.lr = 0.05; sp.heads = 2; sp.hidden = 8; sp.log_every = 3;
      if (m == 1) sp.sage_aggr = "max";
      const double t0 = now_s();
      const GraphTrainResult r = train(s, sp);
      const double secs = now_s() - t0;
      note(s, std::string("stress star (hub of degree ") + std::to_string(leaves) + ") " + kModels[m] + (m == 1 ? " (max aggregation)" : "") + ": " + fnum(r.ms_per_epoch, "%.1f") + " ms/epoch, " + fnum(secs, "%.1f") + " s in all, val acc " + fnum(r.val_acc));
      check(s, r.epochs_done == 6 && std::isfinite(r.train_loss) && r.val_acc > 0.9 && secs < 120,
            std::string("stress, hub of degree ") + std::to_string(leaves) + ", " + kModels[m] + ": finite loss " + fnum(r.train_loss) + ", val acc " + fnum(r.val_acc) + " (leaf labels are readable from the leaf's own features), " + fnum(secs, "%.1f") + " s");
    }
  }
  // graph classification: 4000 small graphs, ~120k directed edges in all
  {
    gnn::CyclesTrees ct;
    ct.graphs = static_cast<int64_t>(4000 * s.stress_scale); ct.min_nodes = 10; ct.max_nodes = 20; ct.seed = 6;
    const gnn::GraphSet set = gnn::make_cycles_vs_trees(ct);
    const std::string gp = write(s, "stress_set.txt", gnn::to_text(set));
    GraphTrainSpec sp = spec_for("graph", "gcn", gp);
    sp.epochs = 4; sp.patience = 0; sp.batch_graphs = 64; sp.lr = 0.01; sp.log_every = 2;
    const GraphTrainResult r = train(s, sp);
    note(s, "stress graph classification gcn: " + std::to_string(r.graphs) + " graphs, " + std::to_string(r.nodes) + " nodes, " + std::to_string(r.edges) + " edges, " + fnum(r.ms_per_epoch, "%.0f") + " ms/epoch, VmHWM " + fnum(r.peak_mb, "%.0f") + " MB, val acc " + fnum(r.val_acc));
    check(s, r.epochs_done == 4 && std::isfinite(r.train_loss) && r.val_acc > 0.6 && (AIC_ASAN_BUILD || r.peak_mb < 1024) && r.edges > 80000 * s.stress_scale, "stress, graph classification, gcn: " + std::to_string(r.graphs) + " graphs / " + std::to_string(r.edges) + " edges, val acc " + fnum(r.val_acc) + ", VmHWM " + fnum(r.peak_mb, "%.0f") + " MB");
  }
  // link prediction: 100k directed edges (50k undirected), with negatives sampled anew every epoch
  {
    gnn::CitationLike lc;
    lc.nodes = static_cast<int64_t>(10000 * s.stress_scale); lc.classes = 8; lc.features = 64; lc.avg_degree = 10.0; lc.homophily = 0.9; lc.words_per_node = 10; lc.val = 100; lc.test = 100; lc.seed = 7;
    const nn::GraphData ld = gnn::make_citation_like(lc);
    GraphTrainSpec sp = spec_for("link", "gcn", write_graph(s, "stress_link.txt", ld));
    sp.epochs = 6; sp.patience = 0; sp.lr = 0.01; sp.log_every = 3; sp.row_normalize = true;
    const GraphTrainResult r = train(s, sp);
    note(s, "stress link prediction gcn: " + std::to_string(r.nodes) + " nodes, " + std::to_string(r.edges) + " edges, " + fnum(r.ms_per_epoch, "%.0f") + " ms/epoch, VmHWM " + fnum(r.peak_mb, "%.0f") + " MB, test AUC " + fnum(r.test_auc));
    check(s, r.epochs_done == 6 && std::isfinite(r.train_loss) && r.test_auc > 0.6 && (AIC_ASAN_BUILD || r.peak_mb < 1024), "stress, link prediction, gcn, " + std::to_string(r.edges) + " edges: test AUC " + fnum(r.test_auc) + ", VmHWM " + fnum(r.peak_mb, "%.0f") + " MB");
  }
}

// The 1 GB claim, with a real run: the largest GCN graph the planner admits under 1024 MB (Cora-like degree 4, 16 features, 7
// classes) trains with a measured resident set (VmHWM) below the plan and below 1024 MB, and the same file is refused when the
// budget is 100 MB below its plan. It runs in a forked child: its ~1 GB resident set must not become the process-wide VmHWM
// that the other stress checks read. CPU executor only (PoCL adds its own runtime to the resident set).
inline void boundary_test(const Suite& s) {
  if (s.session) {
    note(s, "boundary run (largest graph under 1 GB): CPU suite only");
    return;
  }
  if (AIC_ASAN_BUILD) {
    note(s, "boundary run (largest graph under 1 GB): skipped in the AddressSanitizer build (its shadow memory distorts VmHWM)");
    return;
  }
  int fd[2];
  if (pipe(fd) != 0) {
    check(s, false, "boundary: pipe() failed");
    return;
  }
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid < 0) {
    check(s, false, "boundary: fork() failed");
    return;
  }
  if (pid == 0) {
    ::close(fd[0]);
    std::string out;
    try {
      gnn::GnnConfig cfg;
      cfg.kind = gnn::Kind::Gcn; cfg.task = gnn::Task::Node; cfg.in_dim = 16; cfg.out_dim = 7; cfg.layers = 2; cfg.hidden = 16;
      engine::GraphMemory at;
      int64_t edges = 0;
      const int64_t n = engine::max_trainable_nodes(cfg, 4.0, 1024.0, &at, &edges);
      const double bigger = engine::estimate_node_training(cfg, n + n / 10, (n + n / 10) * 4).total_mb();
      std::string path;
      {
        gnn::CitationLike cl;
        cl.nodes = n; cl.classes = 7; cl.features = 16; cl.avg_degree = 4.0; cl.words_per_node = 6; cl.val = 500; cl.test = 1000; cl.seed = 11;
        const nn::GraphData d = gnn::make_citation_like(cl);
        path = write_graph(s, "boundary_node.txt", d);
      }
      GraphTrainSpec sp = spec_for("node", "gcn", path);
      sp.epochs = 2; sp.patience = 0; sp.lr = 0.05; sp.memory_mb = 1024; sp.log_every = 1;
      const GraphTrainResult r = train(s, sp);
      GraphTrainSpec tight = sp;
      tight.dry_run = true;
      tight.memory_mb = static_cast<int64_t>(at.total_mb()) - 100;
      std::string what;
      const bool refused = throws_with([&] { train(s, tight); }, "too large", &what);
      char b[512];
      std::snprintf(b, sizeof b, "ok=1 nodes=%lld edges=%lld epochs=%d peak=%.1f planned=%.2f est=%.2f bigger=%.1f loss=%.4f refused=%d\n", static_cast<long long>(r.nodes), static_cast<long long>(r.edges), r.epochs_done,
                    r.peak_mb, r.memory.total_mb(), at.total_mb(), bigger, r.train_loss, refused ? 1 : 0);
      out = b;
    } catch (const std::exception& e) {
      out = std::string("ok=0 error=") + e.what() + "\n";
    }
    if (::write(fd[1], out.data(), out.size()) < 0) _exit(2);
    _exit(0);
  }
  ::close(fd[1]);
  std::string got;
  char buf[256];
  ssize_t k;
  while ((k = ::read(fd[0], buf, sizeof buf)) > 0) got.append(buf, static_cast<size_t>(k));
  ::close(fd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  auto field = [&](const char* key) {
    const size_t p = got.find(std::string(key) + "=");
    return p == std::string::npos ? std::string() : got.substr(p + std::strlen(key) + 1, got.find_first_of(" \n", p) - p - std::strlen(key) - 1);
  };
  if (field("ok") != "1") {
    check(s, false, "boundary run: child failed (" + got.substr(0, 300) + ")");
    return;
  }
  const double peak = std::atof(field("peak").c_str()), planned = std::atof(field("planned").c_str()), est = std::atof(field("est").c_str()), bigger = std::atof(field("bigger").c_str());
  note(s, "boundary: " + field("nodes") + " nodes, " + field("edges") + " edges, planned " + fnum(planned, "%.1f") + " MB, measured VmHWM " + fnum(peak, "%.0f") + " MB, train loss " + field("loss") +
               ", +10% nodes would plan " + fnum(bigger, "%.0f") + " MB");
  check(s, WIFEXITED(status) && WEXITSTATUS(status) == 0 && field("epochs") == "2" && planned <= 1024.0 && planned > 1000.0 && std::fabs(planned - est) < 0.5 && peak <= planned && peak < 1024.0 && bigger > 1024.0 &&
               field("refused") == "1",
        "largest GCN graph under 1 GB (" + field("nodes") + " nodes): trains, VmHWM " + fnum(peak, "%.0f") + " MB <= planned " + fnum(planned, "%.1f") + " MB <= 1024 MB, 10% more nodes plan " + fnum(bigger, "%.0f") +
            " MB, a budget 100 MB below the plan is refused");
}

inline void real_size_test(const Suite& s) {
  gnn::CitationLike cl;  // the defaults are Cora's size: 2708 nodes, 1433 features, 7 classes, 10.5k edges, 140 / 500 / 1000 split
  cl.seed = 2;
  const nn::GraphData d = gnn::make_citation_like(cl);
  const std::string path = write_graph(s, "cora_like.txt", d);
  note(s, "real-size graph (Cora-sized synthetic citation graph, the real Cora is not available offline): " + std::to_string(d.num_nodes) + " nodes, " + std::to_string(d.num_edges()) + " edges, " + std::to_string(d.num_features) + " features, " + std::to_string(d.num_classes) + " classes");
  for (int m = 0; m < 3; ++m) {
    GraphTrainSpec sp = spec_for("node", kModels[m], path);
    sp.row_normalize = true; sp.epochs = m == 0 ? 100 : m == 1 ? 60 : 40; sp.patience = 30; sp.lr = 0.02; sp.weight_decay = 0.01; sp.dropout = 0.5; sp.hidden = m == 2 ? 8 : 16; sp.heads = 8; sp.log_every = 50;
    const double t0 = now_s();
    const GraphTrainResult r = train(s, sp);
    const double secs = now_s() - t0;
    note(s, std::string("real-size ") + kModels[m] + ": test accuracy " + fnum(r.test_acc) + " (val " + fnum(r.val_acc) + "), best epoch " + std::to_string(r.best_epoch) + " of " + std::to_string(r.epochs_done) + ", " + fnum(r.ms_per_epoch, "%.1f") + " ms/epoch, " + fnum(secs, "%.1f") + " s, VmHWM " + fnum(r.peak_mb, "%.0f") + " MB, planned " + fnum(r.memory.total_mb(), "%.0f") + " MB, " + std::to_string(r.params) + " parameters");
    check(s, r.test_acc > 0.6 && (AIC_ASAN_BUILD || r.peak_mb < 1024) && secs < 600, std::string("real-size run (Cora-sized), ") + kModels[m] + ": test accuracy " + fnum(r.test_acc) + " > 0.6 (chance 0.143), VmHWM " + fnum(r.peak_mb, "%.0f") + " MB, " + fnum(r.ms_per_epoch, "%.1f") + " ms/epoch");
  }
}

// Everything. The stress tests go first: VmHWM is a process-wide high-water mark.
inline void run_all(Suite& s) {
  boundary_test(s);  // in a child process: its ~1 GB resident set is not this process's VmHWM
  stress_tests(s);  // first: VmHWM is a process-wide high-water mark, so it must belong to the biggest runs, not to earlier tests
  node_tests(s);
  graph_tests(s);
  link_tests(s);
  determinism_tests(s);
  error_tests(s);
  memory_tests(s);
  real_size_test(s);
}

struct Scratch {
  std::string dir;
  explicit Scratch(const std::string& tag) {
    dir = (fs::temp_directory_path() / ("aic_gnn_" + tag + "_" + std::to_string(::getpid()))).string();
    fs::remove_all(dir);
    fs::create_directories(dir);
  }
  ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
};

}  // namespace aic::test::gt
