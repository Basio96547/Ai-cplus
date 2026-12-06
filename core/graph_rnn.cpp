// Builder and shape rules of the fused recurrent sequence ops (definition: core/graph_rnn.h).
#include <stdexcept>
#include <string>

#include "core/graph.h"
#include "core/graph_rnn.h"
#include "core/tensor.h"

namespace aic {

namespace {
std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("rnn_seq: " + msg);
}
const std::vector<int64_t>& shape_of(const Graph& g, int id, const char* what) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), std::string(what) + " is not a node of this graph (id " + std::to_string(id) + ")");
  return g.node(id).shape;
}
}  // namespace

RnnSeqDims rnn_seq_dims(const Node& n) {
  RnnSeqDims d;
  d.gru = n.attr[0] == 1;
  d.reverse = (n.attr[1] & kRnnReverse) != 0;
  d.has_bhh = (n.attr[1] & kRnnHasBhh) != 0;
  d.has_h0 = (n.attr[1] & kRnnHasH0) != 0;
  d.has_c0 = (n.attr[1] & kRnnHasC0) != 0;
  d.has_mask = (n.attr[1] & kRnnHasMask) != 0;
  d.T = n.attr[2]; d.B = n.attr[3]; d.H = n.attr[4];
  return d;
}

int Graph::rnn_seq(int kind, bool reverse, int xp, int w_hh, int b_hh, int h0, int c0, int mask, int T, int B, int H) {
  need(kind == 0 || kind == 1, "kind must be 0 (LSTM) or 1 (GRU)");
  need(T >= 1 && B >= 1 && H >= 1, "T, B and H must be >= 1");
  const bool gru = kind == 1;
  const int64_t G = gru ? 3 : 4;
  need(static_cast<int64_t>(T) * B * (G + 3) * H < (int64_t{1} << 31), "T*B*H = " + std::to_string(static_cast<int64_t>(T) * B * H) + " is too large (32-bit indexing)");
  const std::vector<int64_t> xs{static_cast<int64_t>(T) * B, G * H};
  need(shape_of(*this, xp, "xp") == xs, "xp must be " + shape_str(xs) + ", got " + shape_str(node(xp).shape));
  need(shape_of(*this, w_hh, "w_hh") == std::vector<int64_t>({G * H, H}), "w_hh must be " + shape_str({G * H, H}) + ", got " + shape_str(node(w_hh).shape));
  std::vector<int> in{xp, w_hh};
  int flags = reverse ? kRnnReverse : 0;
  if (b_hh >= 0) {
    need(gru, "b_hh is a GRU input (an LSTM folds it into xp)");
    need(shape_of(*this, b_hh, "b_hh") == std::vector<int64_t>({G * H}), "b_hh must be " + shape_str({G * H}) + ", got " + shape_str(node(b_hh).shape));
    flags |= kRnnHasBhh; in.push_back(b_hh);
  }
  if (h0 >= 0) {
    need(shape_of(*this, h0, "h0") == std::vector<int64_t>({B, H}), "h0 must be " + shape_str({B, H}) + ", got " + shape_str(node(h0).shape));
    flags |= kRnnHasH0; in.push_back(h0);
  }
  if (c0 >= 0) {
    need(!gru, "c0 only exists for LSTM");
    need(shape_of(*this, c0, "c0") == std::vector<int64_t>({B, H}), "c0 must be " + shape_str({B, H}) + ", got " + shape_str(node(c0).shape));
    flags |= kRnnHasC0; in.push_back(c0);
  }
  if (mask >= 0) {
    const auto& ms = shape_of(*this, mask, "mask");
    need(ms == std::vector<int64_t>({static_cast<int64_t>(T) * B, 1}) || ms == std::vector<int64_t>({static_cast<int64_t>(T) * B}), "mask must be [T*B,1], got " + shape_str(ms));
    flags |= kRnnHasMask; in.push_back(mask);
  }
  return add_node(Op::RnnSeq, std::move(in), {static_cast<int64_t>(T) * B, (G + 3) * H}, {kind, flags, T, B, H});
}

}  // namespace aic
