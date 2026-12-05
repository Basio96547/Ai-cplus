#include "backends/adreno/rnn_launch.h"

#include <stdexcept>
#include <string>

#include "core/graph_rnn.h"

namespace aic {

namespace {
constexpr size_t kLW = 128;  // lanes per work-group
constexpr int kRB = 4;       // batch rows per work-group (RNN_RB in kernels_rnn_src.cpp)
}  // namespace

void launch_rnn_node(cl::Device& dev, const Graph&, const Node& n, cl::cl_mem out, const cl::cl_mem* in) {
  const RnnSeqDims d = rnn_seq_dims(n);
  const int T = static_cast<int>(d.T), B = static_cast<int>(d.B), H = static_cast<int>(d.H), gru = d.gru ? 1 : 0, flags = n.attr[1];
  const size_t groups = static_cast<size_t>((B + kRB - 1) / kRB);
  const std::vector<size_t> global{groups * kLW}, local{kLW};
  switch (n.op) {
    case Op::RnnSeq:
      dev.launch("rnn_fwd", {gru, flags, T, B, H, in[0], in[1], d.has_bhh ? in[d.in_bhh()] : in[0], d.has_h0 ? in[d.in_h0()] : in[0],
                             d.has_c0 ? in[d.in_c0()] : in[0], d.has_mask ? in[d.in_mask()] : in[0], out}, global, local);
      break;
    case Op::RnnSeqGrad:
      dev.launch("rnn_bwd", {gru, flags, T, B, H, in[0], in[1], d.has_c0 ? in[d.g_c0()] : in[0], d.has_mask ? in[d.g_mask()] : in[0], in[d.g_dp()], out},
                 global, local);
      break;
    default: throw std::runtime_error(std::string("gpu: not a recurrent sequence op: ") + op_name(n.op));
  }
}

}  // namespace aic
