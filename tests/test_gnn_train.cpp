// The graph neural network trainer (engine/graph_train: GCN / GraphSAGE / GAT; node classification, graph classification,
// link prediction) on the CPU executor, end to end: accuracy on planted-partition / rings-vs-trees / community graphs,
// predict == training evaluation, determinism, error paths, the memory budget, ~100k-edge stress runs with time and VmHWM and a
// Cora-sized run. The checks live in tests/gnn_train_suite.h and are shared with tests/test_gnn_train_gpu.cpp (OpenCL).
//   test_gnn_train                 everything
//   test_gnn_train node graph ...  only these groups: node graph link det err mem real stress bound
#include "tests/gnn_train_suite.h"

int main(int argc, char** argv) {
  using namespace aic::test;
  gt::Suite s;
  s.session = nullptr;
  s.tag = "CPU";
  gt::Scratch scratch("cpu");
  s.dir = scratch.dir;
  s.slack_mb = 48;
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
        else { std::printf("unknown group %s\n", a.c_str()); return 1; }
      }
    } else {
      gt::run_all(s);
    }
  } catch (const std::exception& e) {
    std::printf("FAIL uncaught exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
