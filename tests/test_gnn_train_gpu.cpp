// aic:gpu
// The graph neural network trainer on the OpenCL executor (PoCL on a PC, Adreno on the phone): the same end-to-end checks as
// tests/test_gnn_train.cpp (shared in tests/gnn_train_suite.h), plus CPU executor vs OpenCL executor on identical runs.
//   test_gnn_train_gpu                 everything
//   test_gnn_train_gpu parity node ... only these groups: parity node graph link det err mem real stress bound
#include "engine/runner.h"
#include "tests/gnn_train_suite.h"

// The same training run on both executors: same data, same seed. The kernels sum in a different order than the CPU reference, so
// the results agree to float rounding that accumulates over the epochs.
static void parity_tests(const aic::test::gt::Suite& gpu) {
  using namespace aic::test;
  gt::Suite cpu = gpu;
  cpu.session = nullptr;
  cpu.tag = "CPU";
  const auto d = gt::planted(3, 60, 8, 0.10, 0.01, 0.3, 2);
  const std::string node_path = gt::write_graph(gpu, "par_node.txt", d);
  aic::nn::gnn::CyclesTrees ct;
  ct.graphs = 60;
  ct.seed = 2;
  const std::string set_path = gt::write(gpu, "par_set.txt", aic::nn::gnn::to_text(aic::nn::gnn::make_cycles_vs_trees(ct)));
  const std::string link_path = gt::write_graph(gpu, "par_link.txt", gt::planted(3, 50, 8, 0.15, 0.01, 0.3, 3));
  int ok = 0, total = 0;
  double worst_w = 0, worst_loss = 0, worst_val = 0;
  for (int m = 0; m < 3; ++m) {
    for (const char* task : {"node", "graph", "link"}) {
      const std::string path = std::string(task) == "node" ? node_path : std::string(task) == "graph" ? set_path : link_path;
      gt::GraphTrainSpec sp = gt::spec_for(task, gt::kModels[m], path);
      sp.epochs = 12; sp.patience = 0; sp.eval_every = 1; sp.heads = 2; sp.batch_graphs = 12; sp.seed = 3;
      gt::GraphTrainSpec a = sp, b = sp;
      a.out_dir = gpu.dir + "/par_cpu";
      b.out_dir = gpu.dir + "/par_gpu";
      const auto rc = gt::train(cpu, a), rg = gt::train(gpu, b);
      const double dw = gt::weight_diff(a.out_dir, b.out_dir);
      const double dl = std::fabs(rc.train_loss - rg.train_loss) / std::max(1e-6, std::fabs(rc.train_loss));
      worst_w = std::max(worst_w, dw);
      worst_loss = std::max(worst_loss, dl);
      ++total;
      // Function space first: training loss and the validation metric of the restored weights. The raw weights may differ by a few
      // learning-rate steps even when the loss agrees to 1e-5: Adam turns gradients that are zero up to float rounding (attention
      // parameters of the symmetric ring graphs, ...) into full-size steps, in either direction, depending on the rounding.
      const double dv = std::string(task) == "link" ? std::fabs(rc.val_auc - rg.val_auc) : std::fabs(rc.val_loss - rg.val_loss);
      worst_val = std::max(worst_val, dv);
      const bool good = dl < 2e-3 && dv < 5e-3 && dw < 0.1 && rc.epochs_done == rg.epochs_done && rc.best_epoch == rg.best_epoch;
      ok += good;
      if (!good) gt::check(gpu, false, std::string("CPU vs GPU, ") + task + " " + gt::kModels[m] + ": weight diff " + gt::fnum(dw, "%.2e") + ", loss diff " + gt::fnum(dl, "%.2e") + ", validation metric diff " + gt::fnum(dv, "%.2e"));
    }
  }
  gt::check(gpu, ok == total,
            std::to_string(total) + " runs (node / graph / link x gcn / sage / gat, 12 epochs): OpenCL and CPU executors end with the same training loss (max rel diff " + gt::fnum(worst_loss, "%.2e") +
                "), validation metric (max abs diff " + gt::fnum(worst_val, "%.2e") + ") and weights (max abs diff " + gt::fnum(worst_w, "%.2e") + ", < 0.1)");
}

int main(int argc, char** argv) {
  using namespace aic::test;
  aic::engine::Session session;
  try {
    session = aic::engine::open_session(1.0, 6.0);
  } catch (const std::exception& e) {
    std::printf("NO OPENCL DEVICE: %s\n", e.what());
    return 2;
  }
  std::printf("device: %s\n", session.dev->name().c_str());
  gt::Suite s;
  s.session = &session;
  s.tag = "GPU";
  gt::Scratch scratch("gpu");
  s.dir = scratch.dir;
  s.slack_mb = 320;  // the OpenCL runtime (PoCL: LLVM + compiled kernels) adds to the resident set
  try {
    if (argc > 1) {
      for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "node") gt::node_tests(s);
        else if (a == "graph") gt::graph_tests(s);
        else if (a == "link") gt::link_tests(s);
        else if (a == "det") gt::determinism_tests(s);
        else if (a == "err") gt::error_tests(s);
        else if (a == "mem") gt::memory_tests(s);
        else if (a == "stress") gt::stress_tests(s);
        else if (a == "real") gt::real_size_test(s);
        else if (a == "bound") gt::boundary_test(s);
        else if (a == "parity") parity_tests(s);
        else { std::printf("unknown group %s\n", a.c_str()); return 1; }
      }
    } else {
      parity_tests(s);
      gt::run_all(s);
    }
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
