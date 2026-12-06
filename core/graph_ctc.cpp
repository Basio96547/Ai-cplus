// Builder and shape rules of the CTC loss (see core/graph_ctc.h for the definition and the conventions).
#include <stdexcept>
#include <string>

#include "core/graph.h"
#include "core/graph_ctc.h"
#include "core/tensor.h"

namespace aic {

namespace {
std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
const Node& node_of(const Graph& g, int id, const char* arg) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), std::string("ctc_loss: ") + arg + " is not a node of this graph (id " + std::to_string(id) + ")");
  return g.node(id);
}
}  // namespace

int Graph::ctc_loss(int log_probs, int targets, int input_lengths, int target_lengths, int blank, int reduction, bool zero_infinity) {
  const Node& lp = node_of(*this, log_probs, "log_probs");
  const Node& tg = node_of(*this, targets, "targets");
  const Node& il = node_of(*this, input_lengths, "input_lengths");
  const Node& tl = node_of(*this, target_lengths, "target_lengths");
  need(lp.shape.size() == 3 && lp.shape[0] > 0 && lp.shape[1] > 0 && lp.shape[2] > 0,
       "ctc_loss: log_probs must be a non-empty [B,T,C] tensor, got " + shape_str(lp.shape));
  const int64_t B = lp.shape[0], T = lp.shape[1], C = lp.shape[2];
  need(tg.shape.size() == 2 && tg.shape[0] == B && tg.shape[1] > 0,
       "ctc_loss: targets must be [" + std::to_string(B) + ",S] with S >= 1 (pad an all-empty batch to one column), got " + shape_str(tg.shape));
  need(il.shape == std::vector<int64_t>{B}, "ctc_loss: input_lengths must be " + shape_str({B}) + ", got " + shape_str(il.shape));
  need(tl.shape == std::vector<int64_t>{B}, "ctc_loss: target_lengths must be " + shape_str({B}) + ", got " + shape_str(tl.shape));
  need(tg.op == Op::Input && il.op == Op::Input && tl.op == Op::Input, "ctc_loss: targets, input_lengths and target_lengths must be Inputs (they carry no gradient)");
  need(blank >= 0 && blank < C, "ctc_loss: blank must be in [0," + std::to_string(C) + "), got " + std::to_string(blank));
  need(reduction >= 0 && reduction <= 2, "ctc_loss: reduction must be 0 (none), 1 (mean) or 2 (sum), got " + std::to_string(reduction));
  need(B * T * C < (int64_t{1} << 31) && (2 * tg.shape[1] + 1) * (T + 2) * B < (int64_t{1} << 31),
       "ctc_loss: [B,T,C] = " + shape_str(lp.shape) + " with S = " + std::to_string(tg.shape[1]) + " is too large (32-bit indexing)");
  return add_node(Op::CtcLoss, {log_probs, targets, input_lengths, target_lengths}, reduction == 0 ? std::vector<int64_t>{B} : std::vector<int64_t>{1},
                  {blank, reduction, zero_infinity ? 1 : 0});
}

CtcDims ctc_dims(const Graph& g, const Node& n) {
  CtcDims d;
  const auto& lp = g.node(n.in[0]).shape;
  d.B = lp[0]; d.T = lp[1]; d.C = lp[2];
  d.S = g.node(n.in[1]).shape[1];
  d.blank = n.attr[0];
  d.reduction = static_cast<CtcReduction>(n.attr[1]);
  d.zero_infinity = n.attr[2] != 0;
  return d;
}

// GPU scratch layout (floats), per sample, S' = 2S+1:
//   forward  : 2 alpha rows [2][S'] ; plus B per-sample losses at the end
//   backward : alpha table [T][S'], 2 beta rows [2][S'], successor / leader lists 2S, one loss slot
int64_t ctc_shared_scratch_floats(const Graph& g, const Node& n) {
  if (!is_ctc_op(n.op)) return 0;
  const CtcDims d = ctc_dims(g, n);
  return d.B * (2 * d.Sp() + 1) + 8;
}
int64_t ctc_scratch_floats(const Graph& g, int node) {
  const Node& n = g.node(node);
  if (n.op != Op::CtcLossGrad) return 0;
  const CtcDims d = ctc_dims(g, n);
  return d.B * ((d.T + 2) * d.Sp() + 2 * d.S + 4);
}

}  // namespace aic
