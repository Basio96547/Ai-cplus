#include "backends/adreno/ctc_launch.h"

#include <stdexcept>
#include <string>

#include "core/graph_ctc.h"

namespace aic {

namespace {
constexpr size_t kLW = 128;  // lanes per work-group (CTC_LW in kernels_ctc_src.cpp)
}

size_t ctc_shared_scratch(const Graph& g, const Node& n) { return static_cast<size_t>(ctc_shared_scratch_floats(g, n)); }

void launch_ctc_node(cl::Device& dev, const Graph& g, const Node& n, cl::cl_mem out, const cl::cl_mem* in, cl::cl_mem shared, cl::cl_mem planned) {
  const CtcDims d = ctc_dims(g, n);
  const int B = static_cast<int>(d.B), T = static_cast<int>(d.T), C = static_cast<int>(d.C), S = static_cast<int>(d.S), Spm = static_cast<int>(d.Sp());
  const std::vector<size_t> global{static_cast<size_t>(B) * kLW}, local{kLW};
  switch (n.op) {
    case Op::CtcLoss: {
      const bool none = d.reduction == CtcReduction::None;
      const int nll_ofs = B * 2 * Spm;  // per-sample losses sit behind the alpha rows of every sample
      dev.launch("ctc_fwd", {B, T, C, S, d.blank, d.zero_infinity ? 1 : 0, in[0], in[1], in[2], in[3], shared, nll_ofs, none ? 1 : 0, out}, global, local);
      if (!none) dev.launch("ctc_finish", {B, S, d.reduction == CtcReduction::Mean ? 1 : 0, shared, nll_ofs, in[3], out}, {kLW}, local);
      break;
    }
    case Op::CtcLossGrad: {
      const bool has_dy = n.attr[3] != 0;
      const int per = (T + 2) * Spm + 2 * S + 4;
      dev.launch("ctc_bwd", {B, T, C, S, d.blank, static_cast<int>(d.reduction), has_dy ? 1 : 0, in[0], in[1], in[2], in[3], has_dy ? in[4] : in[0], planned, per, out}, global, local);
      break;
    }
    default: throw std::runtime_error(std::string("gpu: not a CTC op: ") + op_name(n.op));
  }
}

}  // namespace aic
