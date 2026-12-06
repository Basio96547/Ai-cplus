// Regressions of the GNN review (the second round): ties of the max aggregator, and the engine's behaviour at the edges of its
// contract (streaming loaders, memory planning, empty validation / test splits, stored preprocessing, early stopping, structure-only
// tasks). The engine tests run train-graph on small generated data; the real-size checks live in tests/gnn_train_suite.h.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "io/json.h"
#include "tests/gnn_tie_case.h"
#include "tests/gnn_train_suite.h"
#include "tests/gradcheck.h"

using namespace aic;
using namespace aic::test;
using namespace aic::test::gt;

static void check(bool ok, const std::string& name) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
  if (!ok) ++g_failures;
}

// ---------------------------------------------------------------------------------------------------------------------
// F5: the max aggregator splits the gradient of a tie evenly (torch scatter_reduce "amax" / PyG), it does not crown the first entry
static void test_max_ties() {
  const TieCaseResult r = run_tie_case([](Graph g, int loss, std::vector<int> keep) { return GnnCpuRunner(std::move(g), loss, keep); });
  char msg[240];
  std::snprintf(msg, sizeof msg, "SAGE max on tied neighbours vs PyTorch: out %.1e, dx %.1e, dW_l %.1e, db_l %.1e, dW_r %.1e (limit 2e-5)", r.out, r.gx, r.gwl, r.gbl, r.gwr);
  check(r.out < 2e-5 && r.gx < 2e-5 && r.gwl < 2e-5 && r.gbl < 2e-5 && r.gwr < 2e-5, msg);
}

// ---------------------------------------------------------------------------------------------------------------------
// F3: --link-val 0 / --link-test 0 are legal (no held-out edges of that kind), not a cryptic internal error
static bool has_line(const std::vector<std::string>& log, const char* needle) {
  for (const std::string& l : log) if (l.find(needle) != std::string::npos) return true;
  return false;
}

static void test_link_empty_splits(const Suite& s) {
  const nn::GraphData d = planted(8, 40, 8, 0.20, 0.005, 0.3, 6);
  const std::string path = write_graph(s, "pp_link.txt", d);
  struct Case { const char* name; double val, test; };
  for (const Case& c : {Case{"val 0", 0.0, 0.2}, Case{"test 0", 0.1, 0.0}, Case{"val 0 and test 0", 0.0, 0.0}}) {
    GraphTrainSpec sp = spec_for("link", "gcn", path, s.dir + "/link0_" + std::to_string(static_cast<int>(c.val * 10)) + std::to_string(static_cast<int>(c.test * 10)));
    sp.epochs = 80; sp.patience = 20; sp.link_val = c.val; sp.link_test = c.test;
    std::vector<std::string> log;
    GraphTrainResult r;
    std::string what;
    try { r = train(s, sp, &log); } catch (const std::exception& e) { what = e.what(); }
    const bool val_ok = c.val == 0.0 ? std::isnan(r.val_auc) && has_line(log, "no validation edges") : std::isfinite(r.val_auc) && r.val_auc > 0.7;
    const bool test_ok = c.test == 0.0 ? std::isnan(r.test_auc) && std::isnan(r.test_ap) && has_line(log, "no test edges") : std::isfinite(r.test_auc) && r.test_auc > 0.7;
    check(s, what.empty() && r.epochs_done > 0 && r.best_epoch >= 1 && val_ok && test_ok && file_exists(sp.out_dir + "/gnn_model.safetensors"),
          std::string("link prediction with ") + c.name + ": trains" + (what.empty() ? "" : " (error: " + what + ")") + ", val AUC " + fnum(r.val_auc) + ", test AUC " + fnum(r.test_auc) + ", best epoch " + std::to_string(r.best_epoch) + " of " + std::to_string(r.epochs_done));
    GraphPredictSpec ps;
    ps.model_dir = sp.out_dir; ps.data = path; ps.node = 3; ps.top_k = 4;
    const GraphPredictResult pr = predict(s, ps);
    check(s, pr.pairs.size() == 4, std::string("the model trained with ") + c.name + " ranks candidates for a node");
  }
  std::string m;
  GraphTrainSpec bad = spec_for("link", "gcn", path);
  bad.link_val = 0.6; bad.link_test = 0.5;
  check(s, throws_with([&] { train(s, bad); }, "link split", &m) && m.find("[0, 1)") != std::string::npos, "link fractions that leave nothing to train on are refused by name (\"" + m.substr(0, 70) + "\")");
}

// ---------------------------------------------------------------------------------------------------------------------
// F4: early stopping restores the BEST weights. Proof by replay: training is deterministic, so a run that simply stops at the best
// epoch of the early-stopped run ends in exactly the weights the early-stopped run must have saved -- and not in the weights of the
// later, over-fitted epochs that the early-stopped run actually finished with (stopped_late: the best epoch lies before the end).
static void expect_restored_best(const Suite& s, const char* what, GraphTrainSpec sp) {
  const std::string early_dir = s.dir + "/es_early_" + what, replay_dir = s.dir + "/es_replay_" + what;
  sp.out_dir = early_dir;
  const GraphTrainResult early = train(s, sp);
  const bool stopped_late = early.early_stopped && early.best_epoch >= 1 && early.best_epoch < early.epochs_done;
  GraphTrainSpec replay = sp;
  replay.out_dir = replay_dir; replay.epochs = early.best_epoch; replay.patience = 0;
  const GraphTrainResult again = train(s, replay);
  const bool same = stopped_late && again.epochs_done == early.best_epoch && same_weights(early_dir, replay_dir);
  check(s, same, std::string("early stopping (") + what + "): stopped at epoch " + std::to_string(early.epochs_done) + ", best epoch " + std::to_string(early.best_epoch) +
                     "; the saved weights are bit-identical to a run that stops at the best epoch" + (stopped_late && !same ? " (largest difference " + fnum(weight_diff(early_dir, replay_dir), "%.2e") + ")" : ""));
}

static void test_early_stopping_restores_best(const Suite& s) {
  {  // node: 40% noisy training labels are memorised by a wide net, the validation loss turns up
    nn::GraphData d = planted(3, 100, 8, 0.10, 0.01, 0.30, 1);
    gnn::Rng nrng(3);
    for (size_t i = 0; i < d.y.size(); ++i)
      if (d.train[i] && nrng.uniform() < 0.4) d.y[i] = static_cast<int32_t>((d.y[i] + 1 + nrng.below(2)) % 3);
    GraphTrainSpec sp = spec_for("node", "gcn", write_graph(s, "es_node.txt", d));
    sp.epochs = 400; sp.patience = 15; sp.lr = 0.05; sp.hidden = 64; sp.weight_decay = 0;
    expect_restored_best(s, "node", sp);
  }
  {  // graph classification, noisy training labels
    gnn::CyclesTrees ct; ct.graphs = 160; ct.min_nodes = 6; ct.max_nodes = 12; ct.seed = 5;
    gnn::GraphSet set = gnn::make_cycles_vs_trees(ct);
    gnn::Rng nrng(9);
    for (gnn::SmallGraph& g : set.graphs) if (g.split == gnn::Split::Train && nrng.uniform() < 0.35) g.label = 1 - g.label;
    GraphTrainSpec sp = spec_for("graph", "sage", write(s, "es_graph.txt", gnn::to_text(set)));
    sp.epochs = 300; sp.patience = 12; sp.batch_graphs = 16; sp.lr = 0.05; sp.hidden = 64; sp.weight_decay = 0;
    expect_restored_best(s, "graph", sp);
  }
  {  // link: the criterion is the validation AUC
    GraphTrainSpec sp = spec_for("link", "gcn", write_graph(s, "es_link.txt", planted(8, 40, 8, 0.20, 0.005, 0.3, 6)));
    sp.epochs = 300; sp.patience = 10; sp.lr = 0.05; sp.embed = 32; sp.hidden = 64; sp.weight_decay = 0;
    expect_restored_best(s, "link", sp);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// F7: --row-normalize is stored with the model; predict-graph applies it by itself and reports a contradicting flag
static void test_row_normalize_is_stored(const Suite& s) {
  gnn::CitationLike cl;
  cl.nodes = 500; cl.classes = 4; cl.features = 64; cl.avg_degree = 4.0; cl.words_per_node = 8; cl.train_per_class = 25; cl.val = 100; cl.test = 200; cl.seed = 3;
  const nn::GraphData d = gnn::make_citation_like(cl);
  const std::string path = write_graph(s, "rn.txt", d);
  GraphTrainSpec sp = spec_for("node", "gcn", path, s.dir + "/rn_model");
  sp.row_normalize = true; sp.epochs = 80; sp.lr = 0.05; sp.patience = 0;
  const GraphTrainResult r = train(s, sp);
  check(s, gnn::load_gnn_config(sp.out_dir).row_normalize, "gnn_config.json records that the model was trained on row-normalised features");

  GraphPredictSpec ps;
  ps.model_dir = sp.out_dir; ps.data = path;
  std::vector<std::string> log;
  const GraphPredictResult dflt = predict(s, ps, &log);  // no flag: as trained
  const nn::GraphData back = nn::load_graph(path);
  check(s, std::fabs(accuracy_on(dflt.predicted, back.y, &back.test) - r.test_acc) < 1e-12 && !has_line(log, "warning"),
        "predict-graph without --row-normalize reproduces the training run's test accuracy (" + fnum(r.test_acc, "%.4f") + ") and says nothing");

  std::vector<std::string> log0;
  GraphPredictSpec off = ps;
  off.row_normalize = 0;
  const GraphPredictResult forced_off = predict(s, off, &log0);
  check(s, has_line(log0, "warning") && has_line(log0, "row-normalised") && forced_off.predicted != dflt.predicted,
        "--row-normalize 0 on a model trained with it is applied and reported (the predictions change: accuracy " + fnum(forced_off.accuracy, "%.3f") + " vs " + fnum(dflt.accuracy, "%.3f") + ")");

  std::vector<std::string> log1;
  GraphPredictSpec on = ps;
  on.row_normalize = 1;
  const GraphPredictResult forced_on = predict(s, on, &log1);
  check(s, forced_on.predicted == dflt.predicted && !has_line(log1, "warning"), "--row-normalize 1 on a model trained with it agrees with the default, no warning");

  // a model trained WITHOUT it: the default stays raw, forcing it warns
  GraphTrainSpec raw_sp = sp;
  raw_sp.row_normalize = false; raw_sp.out_dir = s.dir + "/rn_raw";
  const GraphTrainResult raw = train(s, raw_sp);
  GraphPredictSpec rp;
  rp.model_dir = raw_sp.out_dir; rp.data = path;
  std::vector<std::string> logr;
  const GraphPredictResult raw_default = predict(s, rp, &logr);
  GraphPredictSpec rp1 = rp;
  rp1.row_normalize = 1;
  std::vector<std::string> logr1;
  const GraphPredictResult raw_forced = predict(s, rp1, &logr1);
  check(s, !gnn::load_gnn_config(raw_sp.out_dir).row_normalize && std::fabs(accuracy_on(raw_default.predicted, back.y, &back.test) - raw.test_acc) < 1e-12 && !has_line(logr, "warning") &&
               has_line(logr1, "warning") && raw_forced.predicted != raw_default.predicted,
        "a model trained without row normalisation predicts raw features by default and warns when --row-normalize 1 contradicts it");

  // a model saved before the key existed: no key means no normalisation (what that trainer did)
  const std::string cfg_path = sp.out_dir + "/gnn_config.json";
  std::string cfg;
  { std::ifstream f(cfg_path, std::ios::binary); cfg.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
  const size_t at = cfg.find(",\n  \"row_normalize\": 1");
  bool stripped = false;
  if (at != std::string::npos) { cfg.erase(at, std::strlen(",\n  \"row_normalize\": 1")); stripped = true; }
  { std::ofstream f(cfg_path, std::ios::binary); f << cfg; }
  std::vector<std::string> logo;
  const GraphPredictResult old_model = predict(s, ps, &logo);
  check(s, stripped && !gnn::load_gnn_config(sp.out_dir).row_normalize && old_model.predicted == forced_off.predicted, "a gnn_config.json without the row_normalize key (older models) loads as false and predicts raw features");
}

// ---------------------------------------------------------------------------------------------------------------------
// F8a: a graph classification task that only the edges can solve, with the no-edge baseline next to it
static void test_structure_only_graph_task(const Suite& s) {
  gnn::AgreementGraphs ag;
  ag.graphs = 300; ag.seed = 1;
  const gnn::GraphSet set = gnn::make_agreement_graphs(ag);
  gnn::GraphSet flat = set;  // the same graphs and features without a single edge
  for (gnn::SmallGraph& g : flat.graphs) { g.src.clear(); g.dst.clear(); }
  const std::string with_edges = write(s, "agree.txt", gnn::to_text(set)), without = write(s, "agree0.txt", gnn::to_text(flat));
  // the feature distribution does not depend on the label: the mean colour of the two classes is the same (so no edge-free model has a cue)
  double colour[2] = {0, 0};
  int64_t cnt[2] = {0, 0};
  for (const gnn::SmallGraph& g : set.graphs) { for (int64_t i = 0; i < g.n; ++i) colour[g.label] += g.x[static_cast<size_t>(2 * i + 1)]; cnt[g.label] += g.n; }
  check(s, std::fabs(colour[0] / static_cast<double>(cnt[0]) - colour[1] / static_cast<double>(cnt[1])) < 0.03, "agreement graphs: the share of colour-1 nodes is the same in both classes (" + fnum(colour[0] / static_cast<double>(cnt[0])) + " vs " + fnum(colour[1] / static_cast<double>(cnt[1])) + ")");
  for (int m = 0; m < 3; ++m) {
    GraphTrainSpec sp = spec_for("graph", kModels[m], with_edges);
    sp.epochs = 120; sp.patience = 40; sp.batch_graphs = 16; sp.lr = 0.01; sp.pool = "meanmax";
    const GraphTrainResult r = train(s, sp);
    GraphTrainSpec sp0 = sp;
    sp0.data = without;
    const GraphTrainResult r0 = train(s, sp0);
    check(s, r.test_acc >= 0.9 && r0.test_acc <= 0.65 && r0.val_acc <= 0.65,
          std::string("graph classification that needs the edges (agreement vs disagreement of neighbour colours), ") + kModels[m] + ": test accuracy " + fnum(r.test_acc) + " with the edges, " + fnum(r0.test_acc) + " (val " + fnum(r0.val_acc) + ") without them (chance 0.5)");
  }
  // for the record: rings vs trees is NOT such a task -- its degree feature separates the classes without any message passing
  gnn::CyclesTrees ct; ct.graphs = 240; ct.min_nodes = 6; ct.max_nodes = 14; ct.seed = 3;
  gnn::GraphSet rings = gnn::make_cycles_vs_trees(ct);
  for (gnn::SmallGraph& g : rings.graphs) { g.src.clear(); g.dst.clear(); }
  GraphTrainSpec rs = spec_for("graph", "gcn", write(s, "ct0.txt", gnn::to_text(rings)));
  rs.epochs = 80; rs.patience = 30; rs.batch_graphs = 16; rs.lr = 0.01; rs.pool = "mean";
  const GraphTrainResult rr = train(s, rs);
  note(s, "rings vs trees WITHOUT edges: test accuracy " + fnum(rr.test_acc) + " -- the degree feature alone solves it, so that task does not show that message passing works (the agreement task does)");
  check(s, rr.test_acc >= 0.85, "rings vs trees keeps its degree feature: the no-edge baseline is " + fnum(rr.test_acc) + " (documented in nn/gnn_data.h)");
}

// ---------------------------------------------------------------------------------------------------------------------
// F1 / F2 / F8b: memory. The loaders stream, the budget is checked from the header (node / link) or while reading (graph sets), and
// the plan is never below what the process really needs. The measurements run in a forked child: VmHWM is a process-wide high-water
// mark, and the parent of the child holds no data.
static std::string in_child(const std::function<std::string()>& body) {
  int fd[2];
  if (pipe(fd) != 0) return "";
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid < 0) return "";
  if (pid == 0) {
    ::close(fd[0]);
    std::string out;
    try { out = body(); } catch (const std::exception& e) { out = std::string("error=") + e.what(); }
    out += "\n";
    if (::write(fd[1], out.data(), out.size()) < 0) _exit(2);
    _exit(0);
  }
  ::close(fd[1]);
  std::string got;
  char buf[512];
  ssize_t k;
  while ((k = ::read(fd[0], buf, sizeof buf)) > 0) got.append(buf, static_cast<size_t>(k));
  ::close(fd[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? got : "";
}

static double field_of(const std::string& line, const char* key) {
  const size_t p = line.find(std::string(key) + "=");
  return p == std::string::npos ? std::nan("") : std::atof(line.c_str() + p + std::strlen(key) + 1);
}

static double rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string l;
  while (std::getline(f, l)) if (l.rfind("VmRSS:", 0) == 0) return std::atof(l.c_str() + 6) / 1024.0;
  return 0;
}

// A "aic-graph 1" file written line by line (no GraphData in memory): `nodes` nodes of `features` 0/1 features, each node linked
// to the next `degree` nodes, 20 / 20 / 60 split, labels cycling through `classes`.
static std::string write_streamed_graph(const Suite& s, const std::string& name, int64_t nodes, int64_t features, int classes, int degree, int words) {
  const std::string path = s.dir + "/" + name;
  std::ofstream f(path, std::ios::binary);
  f << "aic-graph 1\nnodes " << nodes << " features " << features << " classes " << classes << "\n";
  std::string line;
  for (int64_t i = 0; i < nodes; ++i) {
    line = "n " + std::to_string(i) + " " + std::to_string(i % classes) + (i % 5 == 0 ? " train" : i % 5 == 1 ? " val" : " test");
    std::vector<char> on(static_cast<size_t>(features), 0);
    for (int w = 0; w < words; ++w) on[static_cast<size_t>((i * 7919 + w * 104729 + (i % classes) * 31) % features)] = 1;
    for (int64_t j = 0; j < features; ++j) line += on[static_cast<size_t>(j)] ? " 1" : " 0";
    f << line << "\n";
  }
  for (int64_t i = 0; i < nodes; ++i)
    for (int k = 1; k <= degree; ++k) f << "e " << i << " " << (i + k * 37) % nodes << "\n";
  f.close();
  if (!f) throw std::runtime_error("cannot write " + path);
  return path;
}

// An "aic-graphset 1" file written line by line: `graphs` graphs of `nodes` nodes (a ring), `features` features.
static std::string write_streamed_set(const Suite& s, const std::string& name, int64_t graphs, int nodes, int features) {
  const std::string path = s.dir + "/" + name;
  std::ofstream f(path, std::ios::binary);
  f << "aic-graphset 1\nfeatures " << features << " classes 2\n";
  std::string x;
  for (int j = 0; j < features; ++j) x += j == 0 ? " 1" : " 0.5";
  for (int64_t g = 0; g < graphs; ++g) {
    f << "g " << g % 2 << (g % 5 < 3 ? " train " : g % 5 == 3 ? " val " : " test ") << nodes << " " << 2 * nodes << "\n";
    for (int i = 0; i < nodes; ++i) f << "x" << x << "\n";
    for (int i = 0; i < nodes; ++i) f << "e " << i << " " << (i + 1) % nodes << "\ne " << (i + 1) % nodes << " " << i << "\n";
  }
  f.close();
  if (!f) throw std::runtime_error("cannot write " + path);
  return path;
}

// A file that is a valid header followed by `total` bytes of nothing (a sparse hole: no disk is used). It is as long as the loader's
// sanity check wants for the announced size, but it has no node lines: whoever tries to read them fails with "line too long".
static std::string write_header_only(const Suite& s, const std::string& name, const std::string& header, uint64_t total) {
  const std::string path = write(s, name, header);
  std::error_code ec;
  fs::resize_file(path, total, ec);
  if (ec) throw std::runtime_error("cannot make the sparse test file " + path + ": " + ec.message());
  return path;
}

static double status_mb(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string l;
  while (std::getline(f, l)) if (l.rfind(key, 0) == 0) return std::atof(l.c_str() + std::strlen(key)) / 1024.0;
  return std::nan("");
}
// VmHWM := current RSS (Linux >= 4.0), so that a measurement starts from the child's own footprint, not from what its parent peaked at.
static bool reset_hwm() {
  FILE* f = std::fopen("/proc/self/clear_refs", "w");
  if (!f) return false;
  const bool wrote = std::fputs("5", f) >= 0;
  return std::fclose(f) == 0 && wrote;
}

// F2: the loaders stream. The growth of the process while loading is about the parsed data, whatever the text looks like: this file
// spends 9 bytes of text on every 4-byte feature, so a loader that read it into a string (and copied that into a stream) would peak at
// 4 to 5 times the data.
static void test_loaders_stream(const Suite& s) {
  if (AIC_ASAN_BUILD) { note(s, "loader memory: skipped in the AddressSanitizer build"); return; }
  const int64_t N = 2500, F = 3000;
  const std::string path = s.dir + "/text_heavy.txt";
  {
    std::ofstream f(path, std::ios::binary);
    f << "aic-graph 1\nnodes " << N << " features " << F << " classes 4\n";
    std::string line;
    for (int64_t i = 0; i < N; ++i) {
      line = "n " + std::to_string(i) + " " + std::to_string(i % 4) + " train";
      for (int64_t j = 0; j < F; ++j) line += (j + i) % 7 == 0 ? " 0.123456" : " 0.000000";
      f << line << "\n";
    }
    for (int64_t i = 0; i < N; ++i) f << "e " << i << " " << (i + 1) % N << "\n";
  }
  const double text_mb = static_cast<double>(fs::file_size(path)) / 1048576.0, data_mb = static_cast<double>(N * F * 4) / 1048576.0;
  const std::string out = in_child([&] {
    if (!reset_hwm()) return std::string("skipped=1");
    const double before = status_mb("VmRSS:");
    const nn::GraphData d = nn::load_graph(path);
    const double peak = status_mb("VmHWM:");
    char b[200];
    std::snprintf(b, sizeof b, "growth=%.2f nodes=%lld", peak - before, static_cast<long long>(d.num_nodes));
    return std::string(b);
  });
  if (out.find("skipped=1") != std::string::npos) { note(s, "loader memory: /proc/self/clear_refs is not writable here, skipped"); return; }
  const double growth = field_of(out, "growth");
  check(s, field_of(out, "nodes") == N && growth <= data_mb * 1.10 + 4,
        "load_graph of a " + fnum(text_mb, "%.0f") + " MB file of " + fnum(data_mb, "%.0f") + " MB of features: the process grows by " + fnum(growth, "%.1f") + " MB (<= 110% of the data + 4 MB), not by a multiple of the text");

  // io::read_file used to swallow a failed allocation (a stringstream sets a bit and returns a truncated string): now the whole file
  // or an exception, never a silent prefix. 300 MB of address space is not there for a 400 MB file.
  const std::string big = s.dir + "/read_file_big.bin";
  { std::ofstream f(big, std::ios::binary); f << "x"; }
  fs::resize_file(big, uint64_t{400} << 20);
  const std::string res = in_child([&] {
    const double vm_mb = status_mb("VmSize:");
    struct rlimit lim;
    lim.rlim_cur = lim.rlim_max = static_cast<rlim_t>((vm_mb + 300.0) * 1048576.0);
    if (setrlimit(RLIMIT_AS, &lim) != 0) return std::string("skipped=1");
    std::string kind = "returned", detail;
    try {
      const std::string text = io::read_file(big);
      detail = std::to_string(text.size());
      kind = text.size() == (uint64_t{400} << 20) ? "full" : "truncated";
    } catch (const std::bad_alloc&) { kind = "bad_alloc"; }
    catch (const std::exception& e) { kind = "exception"; detail = e.what(); }
    return "kind=" + kind + " detail=" + detail;
  });
  if (res.find("skipped=1") != std::string::npos || res.empty()) { note(s, "read_file under a limited address space: setrlimit failed, skipped"); return; }
  check(s, res.find("kind=bad_alloc") != std::string::npos || res.find("kind=exception") != std::string::npos || res.find("kind=full") != std::string::npos,
        "io::read_file in a process that cannot hold the file throws instead of returning a truncated text (" + res.substr(0, 60) + ")");
}

// F1: the graph-set loader keeps what it reads in exact buffers, GraphSet::host_bytes() says how much, and a budget stops the parse
// as soon as the graphs read so far exceed it (the file may be 10 GB; it is not read to the end to find out).
static void test_set_loader_budget(const Suite& s) {
  const std::string path = write_streamed_set(s, "set_150k.txt", 150000, 3, 4);
  // (measured first: the child inherits the heap of this process, so nothing may have been allocated and freed here yet)
  const bool measure = !AIC_ASAN_BUILD;
  if (!measure) note(s, "host_bytes versus the measured growth: skipped in the AddressSanitizer build");
  if (measure) {
    const std::string out = in_child([&] {
      if (!reset_hwm()) return std::string("skipped=1");
      const double before = status_mb("VmRSS:");
      const gnn::GraphSet set = gnn::load_graphset(path);
      const double peak = status_mb("VmHWM:"), after = status_mb("VmRSS:");
      char b[200];
      std::snprintf(b, sizeof b, "peak=%.2f resident=%.2f counted=%.2f", peak - before, after - before, static_cast<double>(set.host_bytes()) / 1048576.0);
      return std::string(b);
    });
    if (out.find("skipped=1") != std::string::npos) { note(s, "host_bytes: /proc/self/clear_refs is not writable here, skipped"); return; }
    const double peak = field_of(out, "peak"), resident = field_of(out, "resident"), counted = field_of(out, "counted");
    note(s, "150000 tiny graphs: GraphSet::host_bytes() " + fnum(counted, "%.1f") + " MB, the process grew by " + fnum(resident, "%.1f") + " MB (peak " + fnum(peak, "%.1f") + " MB)");
    check(s, peak <= counted * 1.05 + 1.5 && counted <= peak * 1.35 + 2, "GraphSet::host_bytes() covers the loader's peak (" + fnum(peak, "%.1f") + " MB) without overshooting it (" + fnum(counted, "%.1f") + " MB counted)");
  }
  {  // the budget stops the parse early, with how far it got
    bool thrown = false;
    int64_t graphs_read = 0;
    uint64_t bytes = 0;
    try { (void)gnn::load_graphset(path, uint64_t{20} << 20); } catch (const gnn::DataTooLarge& e) { thrown = true; graphs_read = e.graphs; bytes = e.bytes; }
    check(s, thrown && graphs_read > 1000 && graphs_read < 120000 && bytes > (uint64_t{20} << 20),
          "load_graphset with a 20 MB limit (the 150000 graph records take 12 MB of it) stops after " + std::to_string(graphs_read) + " of 150000 graphs (" + fnum(static_cast<double>(bytes) / 1048576.0, "%.1f") + " MB read)");
    std::string m;
    GraphTrainSpec sp = spec_for("graph", "gcn", path);
    sp.memory_mb = 32;  // 16 MB of it are the process allowance
    check(s, throws_with([&] { train(s, sp); }, "memory budget", &m) && m.find("--memory-mb") != std::string::npos && m.find("too large") != std::string::npos && m.find(" graphs, ") != std::string::npos,
          "train-graph on 150000 graphs with a 32 MB budget is refused while reading, naming the graphs read so far (\"" + m.substr(0, 160) + "...\")");
    sp.memory_mb = 18;
    check(s, throws_with([&] { train(s, sp); }, "too large", &m) && m.find("records of the graphs") != std::string::npos, "an even smaller budget is refused as soon as the records of the file's graphs do not fit (\"" + m.substr(0, 120) + "...\")");
  }
}

static void test_memory_from_the_header(const Suite& s) {
  // a header that promises more than the budget allows is refused before one node line is read (the file has none)
  const std::string wide = write_header_only(s, "wide_header.txt", "aic-graph 1\nnodes 500000 features 600 classes 5\n", uint64_t{500000} * (2 * 600 + 8) + 4096);
  for (const char* task : {"node", "link"}) {
    for (const char* model : {"gcn", "gat"}) {
      std::string m;
      GraphTrainSpec sp = spec_for(task, model, wide);
      sp.memory_mb = 1024;
      const bool refused = throws_with([&] { train(s, sp); }, "memory budget", &m);
      check(s, refused && m.find("--memory-mb") != std::string::npos && m.find("too large") != std::string::npos && m.find("500000") != std::string::npos,
            std::string(task) + " / " + model + ": 500000 nodes x 600 features refused from the header line alone, with the budget and the option to raise (\"" + m.substr(0, 100) + "...\")");
    }
  }
  {  // predict-graph does the same with the model's own width
    const nn::GraphData d = planted(3, 40, 8, 0.10, 0.01, 0.30, 1);
    GraphTrainSpec sp = spec_for("node", "gcn", write_graph(s, "hd_train.txt", d), s.dir + "/hd_model");
    sp.epochs = 2;
    (void)train(s, sp);
    const std::string huge = write_header_only(s, "huge_header.txt", "aic-graph 1\nnodes 16000000 features 8 classes 3\n", uint64_t{16000000} * (2 * 8 + 8) + 4096);
    GraphPredictSpec ps;
    ps.model_dir = sp.out_dir; ps.data = huge; ps.memory_mb = 256;
    std::string m;
    check(s, throws_with([&] { predict(s, ps); }, "memory budget", &m) && m.find("too large") != std::string::npos, "predict-graph refuses 16e6 nodes from the header line alone (\"" + m.substr(0, 100) + "...\")");
  }
  {  // a header that cannot be a graph at all is still a plain parse error, not a memory message
    std::string m;
    GraphTrainSpec sp = spec_for("node", "gcn", write(s, "bad_header.txt", "aic-graph 1\nnodes 12 features 3 classes\n"));
    check(s, throws_with([&] { train(s, sp); }, "graph", &m) && m.find("memory") == std::string::npos, "a malformed header is reported as such (\"" + m.substr(0, 80) + "\")");
  }
}

static void test_planner_accuracy(const Suite& s) {
  if (AIC_ASAN_BUILD) { note(s, "plan versus VmHWM: skipped in the AddressSanitizer build"); return; }
  // wide node graph (the review's repro: the budget was checked only after the whole file had been parsed, and the parse peaked far above the plan)
  const std::string wide = write_streamed_graph(s, "wide.txt", 6000, 3000, 5, 4, 12);
  struct Run { const char* label; std::string task, model, path; int64_t batch; int hidden, heads; };
  const std::string set_path = write_streamed_set(s, "set_big.txt", 150000, 3, 4);
  const std::string link_path = write_streamed_graph(s, "link_big.txt", 40000, 64, 4, 5, 6);
  const std::string gat_set = write_streamed_set(s, "set_gat.txt", 6000, 40, 8);
  const std::vector<Run> runs = {
      {"wide node graph (6000 x 3000), gcn", "node", "gcn", wide, 32, 16, 4},
      {"wide node graph (6000 x 3000), gat", "node", "gat", wide, 32, 16, 4},
      {"link prediction (40000 nodes), gcn / dot", "link", "gcn", link_path, 32, 32, 4},
      {"link prediction (40000 nodes), gat / dot", "link", "gat", link_path, 32, 16, 4},
      {"graph set: 150000 tiny graphs, gcn", "graph", "gcn", set_path, 32, 16, 4},
      {"graph set: 6000 graphs, gat, batches of 512 graphs", "graph", "gat", gat_set, 512, 16, 8},
      {"graph set: 6000 graphs, sage, batches of 512 graphs", "graph", "sage", gat_set, 512, 16, 8},
  };
  for (const Run& r : runs) {
    const std::string out = in_child([&] {
      GraphTrainSpec sp = spec_for(r.task, r.model, r.path);
      sp.epochs = 2; sp.patience = 0; sp.hidden = r.hidden; sp.heads = r.heads; sp.batch_graphs = static_cast<int>(r.batch); sp.memory_mb = 4096; sp.embed = 32;
      const GraphTrainResult res = train(s, sp);
      char b[256];
      std::snprintf(b, sizeof b, "planned=%.2f peak=%.2f epochs=%d", res.memory.total_mb(), res.peak_mb, res.epochs_done);
      return std::string(b);
    });
    const double planned = field_of(out, "planned"), peak = field_of(out, "peak");
    note(s, std::string(r.label) + ": planned " + fnum(planned, "%.1f") + " MB, measured VmHWM " + fnum(peak, "%.1f") + " MB (" + fnum(100.0 * (planned - peak) / peak, "%.1f") + "% above the measurement)");
    check(s, field_of(out, "epochs") == 2 && peak <= planned && planned <= peak * 1.35 + 8, std::string("plan vs VmHWM, ") + r.label + ": never below the measurement, within 35% + 8 MB above it");
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// F6: GCN improved follows the definition (diagonal weight 2) and says where torch_geometric 2.3 - 2.8 differs
static void test_improved_note(const Suite& s) {
  const std::string path = write_graph(s, "imp.txt", planted(3, 40, 8, 0.10, 0.01, 0.30, 1));
  GraphTrainSpec sp = spec_for("node", "gcn", path);
  sp.epochs = 3; sp.gcn_improved = true;
  std::vector<std::string> log;
  (void)train(s, sp, &log);
  check(s, has_line(log, "gcn-improved") && has_line(log, "torch_geometric"), "gcn improved: training says that torch_geometric 2.3 - 2.8 ignores it on unweighted edges");
  sp.gcn_improved = false;
  std::vector<std::string> quiet;
  (void)train(s, sp, &quiet);
  check(s, !has_line(quiet, "gcn-improved"), "no such note without --gcn-improved");
  // the layer itself: improved changes the loop weights (2 vs 1) -- the dense A + 2I formula, not a plain A + I
  const std::vector<int32_t> src = {0, 1}, dst = {1, 2};
  const nn::gnn::EdgeList plain = nn::gnn::gcn_edges(3, src, dst, nullptr, false), imp = nn::gnn::gcn_edges(3, src, dst, nullptr, true);
  const double d_plain = 2.0, d_imp = 3.0;  // node 1: edge 0->1 + loop; with improved the loop weighs 2
  check(s, std::fabs(plain.weight[3] - 1.0 / d_plain) < 1e-6 && std::fabs(imp.weight[3] - 2.0 / d_imp) < 1e-6, "gcn_edges: loop of node 1 weighs 1 / 2 plain and 2 / 3 improved");
}

int main() {
  Scratch scratch("robust");
  Suite s;
  s.dir = scratch.dir;
  try {
    test_planner_accuracy(s);   // the memory measurements first: their children inherit this process's heap, which is still empty
    test_loaders_stream(s);
    test_set_loader_budget(s);
    test_memory_from_the_header(s);
    test_max_ties();
    test_improved_note(s);
    test_link_empty_splits(s);
    test_early_stopping_restores_best(s);
    test_row_normalize_is_stored(s);
    test_structure_only_graph_task(s);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ++g_failures;
  }
  if (g_failures) { std::printf("\n%d FAILED\n", g_failures); return 1; }
  std::printf("\nall passed\n");
  return 0;
}
