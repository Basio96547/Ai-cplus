#pragma once
// OpenCL dispatch of the index family (kernels: kernels_index_src.cpp, rules: core/index_ops.h).
// AdrenoExecutor owns one IndexGpu. It keeps, for every id tensor that a scatter / segment op consumes, a CSR plan in
// device memory (rebuilt on the host whenever set_input binds new ids) and a few scratch buffers, so run() only enqueues
// kernels. Scatter and segment results are deterministic: no atomics, a fixed summation order, and hub rows are split
// into chunks that are summed in parallel and combined in order (see kernels_index_src.cpp).
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

#include "backends/adreno/cl_api.h"
#include "core/graph.h"
#include "core/index_ops.h"
#include "core/tensor.h"

namespace aic {

class IndexGpu {
 public:
  // `buf` holds the device buffer of every node (indexed by node id); id and mask Inputs start zero-filled, like on the CPU.
  IndexGpu(const Graph& g, cl::Device& dev, const std::vector<cl::cl_mem>& buf);
  ~IndexGpu();
  IndexGpu(const IndexGpu&) = delete;
  IndexGpu& operator=(const IndexGpu&) = delete;

  static bool handles(Op op);
  // Call after the ids of Input `node` were written to the device: rebuilds the plans that depend on it.
  void on_set_input(int node, const Tensor& t);
  // Enqueues the kernels of node `id` (an op of the family).
  void run(int id, const Node& n, const std::vector<cl::cl_mem>& buf);

 private:
  struct Plan {
    int node = -1;
    int64_t bound = 0, entries = 0;
    cl::cl_mem offsets = nullptr, perm = nullptr, heavy_row = nullptr, heavy_c0 = nullptr, chunk_beg = nullptr, chunk_end = nullptr;
    int n_heavy = 0, n_chunks = 0;  // of the plan currently on the device
  };
  Plan& plan_for(int node, int64_t bound);
  void upload(Plan& p, const IndexPlan& host);
  void go(const char* kernel, std::initializer_list<cl::Arg> args, size_t count);
  // out[r,:] = sum over row r of a[e,:] (* b[e,:] when mul)
  void row_sum(const Plan& p, int F, cl::cl_mem a, cl::cl_mem b, bool mul, cl::cl_mem out);
  void row_max(const Plan& p, int F, cl::cl_mem src, cl::cl_mem val, cl::cl_mem arg);
  void softmax_stats(const Plan& p, int H, cl::cl_mem x, cl::cl_mem m, cl::cl_mem z);

  const Graph& g_;
  cl::Device& dev_;
  std::map<std::pair<int, int64_t>, Plan> plans_;
  cl::cl_mem stat_a_ = nullptr, stat_b_ = nullptr, part_a_ = nullptr, part_b_ = nullptr;
};

}  // namespace aic
