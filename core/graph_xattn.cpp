// Builder and names of the xattn op family (definitions and attribute layout: core/xattn.h).
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/graph.h"
#include "core/xattn.h"

namespace aic {

const char* xattn_op_name(Op op) {
  switch (op) {
    case Op::XAttn: return "XAttn";
    case Op::XAttnLse: return "XAttnLse";
    case Op::XAttnRowDot: return "XAttnRowDot";
    case Op::XAttnGradQ: return "XAttnGradQ";
    case Op::XAttnGradK: return "XAttnGradK";
    case Op::XAttnGradV: return "XAttnGradV";
    default: return nullptr;
  }
}

namespace {
std::string shape_text(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("xattn: " + msg);
}
const Node& arg(const Graph& g, int id, const char* name) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), std::string(name) + " is not a node of this graph (id " + std::to_string(id) + ")");
  return g.node(id);
}
}  // namespace

int Graph::xattn(int q, int k, int v, int lens, int B, int Tq, int Tk, int H, int D, bool causal, float scale) {
  need(B > 0 && Tq > 0 && Tk > 0 && H > 0 && D > 0, "B, Tq, Tk, H and D must be positive");
  need(static_cast<int64_t>(B) * std::max(Tq, Tk) <= (int64_t{1} << 24) && static_cast<int64_t>(H) * D <= (1 << 16), "sizes are out of range");
  need(!causal || Tq == Tk, "the causal mask needs Tq == Tk (self-attention), got Tq=" + std::to_string(Tq) + ", Tk=" + std::to_string(Tk));
  need(std::isfinite(scale), "scale must be finite");
  const int64_t hd = static_cast<int64_t>(H) * D;
  const auto& sq = arg(*this, q, "q").shape;
  const auto& sk = arg(*this, k, "k").shape;
  const auto& sv = arg(*this, v, "v").shape;
  const std::vector<int64_t> want_q{static_cast<int64_t>(B) * Tq, hd}, want_kv{static_cast<int64_t>(B) * Tk, hd};
  need(sq == want_q, "q must be [B*Tq, H*D] = " + shape_text(want_q) + ", got " + shape_text(sq));
  need(sk == want_kv, "k must be [B*Tk, H*D] = " + shape_text(want_kv) + ", got " + shape_text(sk));
  need(sv == want_kv, "v must be [B*Tk, H*D] = " + shape_text(want_kv) + ", got " + shape_text(sv));
  std::vector<int> in{q, k, v};
  int flags = causal ? kXAttnCausal : 0;
  if (lens >= 0) {
    const auto& sl = arg(*this, lens, "lens").shape;
    need(sl == std::vector<int64_t>{B}, "lens must be [B] = [" + std::to_string(B) + "] (one key count per sequence), got " + shape_text(sl));
    in.push_back(lens);
    flags |= kXAttnLens;
  }
  const float sc = scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(D)) : scale;
  return add_node(Op::XAttn, std::move(in), want_q, {B, Tq, Tk, H, D, flags, 0, 0}, sc);
}

}  // namespace aic
