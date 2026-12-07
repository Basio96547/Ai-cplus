// aic:gpu
// Run-to-run determinism of the ESM-2 encoder on the OpenCL device, node by node. The real-size test (test_esm_gpu) found that a
// second forward pass of esm2_t12_35M on an Adreno 830 is not bit-identical to the first one; PoCL (CPU) is. Every kernel is meant to
// be deterministic (fixed summation order, no float atomics), so this program runs the SAME graph with the SAME inputs three times,
// keeps every intermediate value, and reports the FIRST node (in topological order) whose bits differ between runs: its operator,
// shape, how many elements differ, by how much, and whether run 2 == run 3 (a first-run effect, such as uninitialised memory) or
// every run differs (a race inside a kernel). Variants separate the usual suspects: fp16 frozen weights, per-node synchronisation
// (profile mode), and the batch size (which decides which GEMM kernel is taken).
//   AIC_DIAG_QUICK=1  only esm2_t6_8M at batch 2 (a PC without a GPU)
//   AIC_DIAG_BRIEF=1  three variants per model (engine configuration, synchronised, every node kept)
//   AIC_GPU_PRIORITY=normal  create the context without the low-priority hint
// The check at the end is the contract: the repeated forward of the engine's own configuration must be bit-identical.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "backends/adreno/adreno_executor.h"
#include "engine/runner.h"
#include "esm_fixture.h"
#include "esm_realsize.h"
#include "nn/esm.h"

using namespace aic;
using namespace esmtest;
namespace fs = std::filesystem;

static int g_fail = 0;
static void check(bool ok, const std::string& what) { std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n"; if (!ok) ++g_fail; }

struct Diff {
  size_t bad = 0, first = 0;
  double max_abs = 0;
  bool nan_pattern = false;  // the two runs disagree on being finite
};
static Diff diff(const Tensor& a, const Tensor& b) {
  Diff d;
  if (a.numel() != b.numel()) { d.bad = std::max(a.numel(), b.numel()); return d; }
  bool seen = false;
  for (size_t i = 0; i < a.numel(); ++i) {
    uint32_t x, y;
    std::memcpy(&x, &a.data()[i], 4);
    std::memcpy(&y, &b.data()[i], 4);
    if (x == y) continue;
    if (!seen) { d.first = i; seen = true; }
    ++d.bad;
    const double u = a[i], v = b[i];
    if (!std::isfinite(u) || !std::isfinite(v)) d.nan_pattern = true;
    else d.max_abs = std::max(d.max_abs, std::fabs(u - v));
  }
  return d;
}

struct Variant {
  const char* name;
  bool fp16;        // AdrenoExecutor::Options::fp16_frozen_weights
  int batch;        // rows of 512 tokens
  bool keep_all;    // keep every intermediate value (changes the memory plan: nothing is reused)
  bool profile;     // synchronise after every node
};

// Returns true when run 1, 2 and 3 are bit-identical on the two outputs the engine reads (pooled, hidden_out).
static bool run_variant(cl::Device& dev, const std::string& dir, const char* model, const Variant& v) {
  nn::EsmConfig cfg = nn::read_esm_config(dir);
  cfg.batch = v.batch;
  cfg.seq = 512;
  cfg.lm_rows = 0;
  const nn::EsmModel m = nn::build_esm(cfg);
  const Graph graph = m.g;  // the program owns its own copy; this one names the nodes
  std::vector<int> keep = {m.pooled, m.hidden_out};
  std::vector<int> report;  // kept intermediate nodes in topological (= id) order
  if (v.keep_all)
    for (size_t i = 0; i < graph.size(); ++i)
      if (!graph.node(static_cast<int>(i)).in.empty() && static_cast<int>(i) != m.pooled && static_cast<int>(i) != m.hidden_out) { keep.push_back(static_cast<int>(i)); report.push_back(static_cast<int>(i)); }
  Program prog = compile(m.g, m.pooled, keep, AdrenoExecutor::program_alignment_floats(dev), false);
  const double arena_mb = static_cast<double>(prog.plan.arena_floats) * 4.0 / (1 << 20);
  if (static_cast<size_t>(prog.plan.arena_floats) * 4 > dev.max_alloc_bytes()) {
    std::cout << "  [" << model << " / " << v.name << "] skipped: the activation arena (" << arena_mb << " MB) exceeds the device's single-allocation limit\n";
    return true;
  }
  AdrenoExecutor::Options opt;
  opt.fp16_frozen_weights = v.fp16;
  AdrenoExecutor ex(std::move(prog), dev, opt);
  ex.set_pacing({1.0, 6.0});
  nn::EsmWeights w(dir + "/model.safetensors", cfg);
  for (const auto& [name, id] : m.params) ex.set_param(id, w.param(name, graph.node(id).shape));
  // 8 rows of 510 residues (the real-size test's workload), ids drawn from the 20 amino-acid tokens
  std::vector<char> special(static_cast<size_t>(cfg.vocab), 0);
  for (int i = 0; i < cfg.vocab; ++i) special[static_cast<size_t>(i)] = (i < 4 || i >= 24) ? 1 : 0;
  std::vector<std::vector<int>> rows;
  uint64_t s = 0x9E3779B97F4A7C15ull;
  for (int b = 0; b < v.batch; ++b) {
    std::vector<int> row = {0};
    for (int k = 0; k < 510; ++k) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; row.push_back(4 + static_cast<int>(s % 20)); }
    row.push_back(2);
    rows.push_back(std::move(row));
  }
  const nn::EsmInputs in = nn::esm_fill_inputs(cfg, w.tables(), special, rows, nn::EsmPool::MeanResidues);
  ex.set_input(m.emb, in.emb);
  ex.set_input(m.lens, in.lens);
  ex.set_input(m.pool, in.pool);
  if (v.profile) ex.set_profile(true);

  std::vector<std::vector<Tensor>> got(3);  // [run][keep index]
  for (int run = 0; run < 3; ++run) {
    ex.run();
    for (int id : keep) got[static_cast<size_t>(run)].push_back(ex.read(id));
  }
  const Diff p01 = diff(got[0][0], got[1][0]), p12 = diff(got[1][0], got[2][0]);
  const Diff h01 = diff(got[0][1], got[1][1]), h12 = diff(got[1][1], got[2][1]);
  std::printf("  [%s / %s] arena %.0f MB\n", model, v.name, arena_mb);
  std::printf("      pooled     run1 vs run2: %zu of %zu differ (max |d| %.3g);  run2 vs run3: %zu differ (max |d| %.3g)\n", p01.bad, got[0][0].numel(), p01.max_abs, p12.bad, p12.max_abs);
  std::printf("      hidden_out run1 vs run2: %zu of %zu differ (max |d| %.3g);  run2 vs run3: %zu differ (max |d| %.3g)\n", h01.bad, got[0][1].numel(), h01.max_abs, h12.bad, h12.max_abs);
  if (h01.bad) {
    const int64_t cols = got[0][1].shape().back();
    std::printf("      first differing hidden element: row %lld (batch row %lld, token %lld), column %lld\n", static_cast<long long>(h01.first / cols),
                static_cast<long long>(h01.first / cols / 512), static_cast<long long>(h01.first / cols % 512), static_cast<long long>(h01.first % cols));
    // how the differing rows are spread: per batch row / per token range
    std::vector<size_t> per_row(static_cast<size_t>(v.batch), 0);
    size_t rows_bad = 0;
    for (int64_t r = 0; r < got[0][1].shape()[0]; ++r) {
      bool bad = false;
      for (int64_t c = 0; c < cols && !bad; ++c) bad = got[0][1][static_cast<size_t>(r * cols + c)] != got[1][1][static_cast<size_t>(r * cols + c)];
      if (bad) { ++rows_bad; ++per_row[static_cast<size_t>(r / 512)]; }
    }
    std::printf("      %zu differing token rows; per batch row:", rows_bad);
    for (size_t c : per_row) std::printf(" %zu", c);
    std::printf("\n");
  }
  if (v.keep_all) {
    int shown = 0, nodes_bad = 0;
    for (size_t ki = 2; ki < keep.size(); ++ki) {
      const Diff a = diff(got[0][ki], got[1][ki]), b = diff(got[1][ki], got[2][ki]);
      if (a.bad == 0 && b.bad == 0) continue;
      ++nodes_bad;
      if (shown >= 1) continue;  // only the FIRST diverging node is the cause; the rest is its propagation
      const Node& n = graph.node(keep[ki]);
      const int64_t cols = n.shape.empty() ? 1 : n.shape.back();
      std::printf("      FIRST diverging node #%d %s \"%s\" shape [", keep[ki], op_name(n.op), n.name.c_str());
      for (size_t d = 0; d < n.shape.size(); ++d) std::printf("%s%lld", d ? "," : "", static_cast<long long>(n.shape[d]));
      std::printf("], inputs:");
      for (int i : n.in) std::printf(" #%d(%s)", i, op_name(graph.node(i).op));
      std::printf("\n          run1 vs run2: %zu elements differ (max |d| %.3g, first at row %lld col %lld);  run2 vs run3: %zu differ (first at row %lld)\n", a.bad, a.max_abs,
                  static_cast<long long>(a.first / cols), static_cast<long long>(a.first % cols), b.bad, static_cast<long long>(b.first / cols));
      ++shown;
    }
    if (!nodes_bad) std::printf("      every kept intermediate value is bit-identical across the three runs\n");
    else std::printf("      %d kept nodes differ in all (the later ones carry the first one's difference forward)\n", nodes_bad);
  }
  return p01.bad == 0 && p12.bad == 0 && h01.bad == 0 && h12.bad == 0;
}

int main() {
  engine::Session session;
  try {
    session = engine::open_session(1.0, 6.0);
  } catch (const std::exception& e) {
    std::printf("no OpenCL device: %s\n", e.what());
    return 2;
  }
  std::printf("device: %s (max single allocation %zu MiB)\n", session.dev->name().c_str(), session.dev->max_alloc_bytes() >> 20);
  const bool quick = std::getenv("AIC_DIAG_QUICK") != nullptr;
  struct Model { const char* name; engine::EsmRandomSpec spec; };
  std::vector<Model> models;
  models.push_back({"esm2_t6_8M", spec_8m()});
  if (!quick) models.push_back({"esm2_t12_35M", spec_35m()});
  const bool brief = std::getenv("AIC_DIAG_BRIEF") != nullptr;
  const std::vector<Variant> variants = quick ? std::vector<Variant>{{"batch 2, keep all", true, 2, true, false}}
                                      : brief ? std::vector<Variant>{{"engine configuration: batch 8, fp16 weights", true, 8, false, false},
                                                                     {"batch 8, fp16 weights, sync after every node", true, 8, false, true},
                                                                     {"batch 2, fp16 weights, every node kept", true, 2, true, false}}
                                              : std::vector<Variant>{{"engine configuration: batch 8, fp16 weights", true, 8, false, false},
                                                                     {"batch 8, fp32 weights", false, 8, false, false},
                                                                     {"batch 8, fp16 weights, sync after every node", true, 8, false, true},
                                                                     {"batch 2, fp16 weights, every node kept", true, 2, true, false},
                                                                     {"batch 1, fp16 weights, every node kept", true, 1, true, false}};
  for (const Model& mo : models) {
    std::cout << "[" << mo.name << "]\n";
    const std::string dir = scratch_dir(std::string("det_") + mo.name);
    engine::write_random_esm_model(dir, mo.spec);
    bool engine_cfg_ok = true;
    for (size_t i = 0; i < variants.size(); ++i) {
      const bool ok = run_variant(*session.dev, dir, mo.name, variants[i]);
      if (i == 0) engine_cfg_ok = ok;
    }
    check(engine_cfg_ok, std::string(mo.name) + ": the repeated forward pass of the engine's configuration is bit-identical");
    fs::remove_all(dir);
  }
  if (g_fail) { std::cout << "\n" << g_fail << " FAILED\n"; return 1; }
  std::cout << "\nall passed\n";
  return 0;
}
