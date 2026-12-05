// Graph builders of the convolution family: shape inference and validation with readable errors.
// Semantics are PyTorch's (NCHW, weights [Cout, Cin/groups, kh, kw]; transposed weights [Cin, Cout/groups, kh, kw]).
#include <algorithm>
#include <stdexcept>
#include <string>

#include "core/conv_geom.h"
#include "core/graph.h"
#include "core/tensor.h"

namespace aic {

namespace {

[[noreturn]] void fail(const std::string& op, const std::string& msg) { throw std::invalid_argument(op + ": " + msg); }
void need(bool ok, const std::string& op, const std::string& msg) { if (!ok) fail(op, msg); }

std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

constexpr int64_t kMaxAttr = 32767;     // pads share one int slot with their partner (16 bits each)
constexpr int64_t kMaxElems = 0x7FFFFFFF;  // the GPU kernels index with 32-bit ints

// by value: graph builders append nodes, which would invalidate a reference into the node vector
std::vector<int64_t> shape_of(const Graph& g, int id, const std::string& op, const char* what) {
  need(id >= 0 && static_cast<size_t>(id) < g.size(), op, std::string(what) + " refers to a missing node");
  return g.node(id).shape;
}

void check_common(const std::string& op, int sh, int sw, int dh, int dw, int groups) {
  need(sh >= 1 && sw >= 1 && sh <= kMaxAttr && sw <= kMaxAttr, op, "stride must be in [1, 32767], got " + std::to_string(sh) + "x" + std::to_string(sw));
  need(dh >= 1 && dw >= 1 && dh <= kMaxAttr && dw <= kMaxAttr, op, "dilation must be in [1, 32767], got " + std::to_string(dh) + "x" + std::to_string(dw));
  need(groups >= 1 && groups <= kMaxAttr, op, "groups must be >= 1, got " + std::to_string(groups));
}

void check_size(const std::string& op, const char* what, const std::vector<int64_t>& s) {
  need(numel_of(s) <= kMaxElems, op, std::string(what) + " " + shape_str(s) + " has more than 2^31-1 elements (the kernels use 32-bit indices)");
}

}  // namespace

int Graph::conv2d_pad(int x, int w, int b, int sh, int sw, int pt, int pb, int pl, int pr, int dh, int dw, int groups) {
  const std::string op = "conv2d_ex";
  const auto sx = shape_of(*this, x, op, "input");
  const auto sk = shape_of(*this, w, op, "weight");
  need(sx.size() == 4, op, "input must be [N,C,H,W], got " + shape_str(sx));
  need(sk.size() == 4, op, "weight must be [Cout,Cin/groups,KH,KW], got " + shape_str(sk));
  check_common(op, sh, sw, dh, dw, groups);
  need(pt >= 0 && pb >= 0 && pl >= 0 && pr >= 0 && pt <= kMaxAttr && pb <= kMaxAttr && pl <= kMaxAttr && pr <= kMaxAttr, op,
       "padding must be in [0, 32767]");
  const int64_t N = sx[0], C = sx[1], H = sx[2], W = sx[3], F = sk[0], KH = sk[2], KW = sk[3];
  need(N >= 1 && C >= 1 && H >= 1 && W >= 1, op, "input " + shape_str(sx) + " has an empty dimension");
  need(F >= 1 && KH >= 1 && KW >= 1, op, "weight " + shape_str(sk) + " has an empty dimension");
  need(C % groups == 0, op, "input channels " + std::to_string(C) + " are not divisible by groups " + std::to_string(groups));
  need(F % groups == 0, op, "output channels " + std::to_string(F) + " are not divisible by groups " + std::to_string(groups));
  need(sk[1] == C / groups, op, "weight " + shape_str(sk) + " must have Cin/groups = " + std::to_string(C / groups) + " input channels, got " + std::to_string(sk[1]));
  if (b >= 0) {
    const auto sb = shape_of(*this, b, op, "bias");
    need(sb.size() == 1 && sb[0] == F, op, "bias must be [" + std::to_string(F) + "], got " + shape_str(sb));
  } else {
    need(b == -1, op, "bias node id must be a node or -1 (no bias)");
  }
  const int64_t ekh = static_cast<int64_t>(dh) * (KH - 1) + 1, ekw = static_cast<int64_t>(dw) * (KW - 1) + 1;
  need(H + pt + pb >= ekh, op, "kernel is larger than the padded input: effective kernel height " + std::to_string(ekh) + " (kernel " + std::to_string(KH) +
       ", dilation " + std::to_string(dh) + ") > input height " + std::to_string(H) + " + padding " + std::to_string(pt + pb));
  need(W + pl + pr >= ekw, op, "kernel is larger than the padded input: effective kernel width " + std::to_string(ekw) + " (kernel " + std::to_string(KW) +
       ", dilation " + std::to_string(dw) + ") > input width " + std::to_string(W) + " + padding " + std::to_string(pl + pr));
  const int64_t OH = (H + pt + pb - ekh) / sh + 1, OW = (W + pl + pr - ekw) / sw + 1;
  const std::vector<int64_t> out{N, F, OH, OW};
  check_size(op, "input", sx);
  check_size(op, "output", out);
  std::vector<int> in{x, w};
  if (b >= 0) in.push_back(b);
  const int id = add_node(Op::Conv2dEx, std::move(in), out);
  ConvAttrs a;
  a.sh = sh; a.sw = sw; a.pt = pt; a.pb = pb; a.pl = pl; a.pr = pr; a.dh = dh; a.dw = dw; a.groups = groups;
  conv_pack_attrs(nodes_[static_cast<size_t>(id)], a);
  return id;
}

int Graph::conv2d_ex(int x, int w, int b, int sh, int sw, int ph, int pw, int dh, int dw, int groups) {
  return conv2d_pad(x, w, b, sh, sw, ph, ph, pw, pw, dh, dw, groups);
}

int Graph::conv2d_same(int x, int w, int b, int sh, int sw, int dh, int dw, int groups) {
  const std::string op = "conv2d_same";
  const auto sx = shape_of(*this, x, op, "input");
  const auto sk = shape_of(*this, w, op, "weight");
  need(sx.size() == 4 && sk.size() == 4, op, "input must be [N,C,H,W] and weight [Cout,Cin/groups,KH,KW], got " + shape_str(sx) + " and " + shape_str(sk));
  need(sh >= 1 && sw >= 1 && dh >= 1 && dw >= 1, op, "stride and dilation must be >= 1");
  // TF/timm: output = ceil(in / stride); total padding = max((out - 1) * stride + effective_kernel - in, 0), the extra
  // pixel of an odd total goes to the bottom / right.
  auto same = [](int64_t in, int64_t k, int64_t s, int64_t d, int64_t& before, int64_t& after) {
    const int64_t total = std::max<int64_t>(((in + s - 1) / s - 1) * s + (k - 1) * d + 1 - in, 0);
    before = total / 2;
    after = total - before;
  };
  int64_t pt = 0, pb = 0, pl = 0, pr = 0;
  same(sx[2], sk[2], sh, dh, pt, pb);
  same(sx[3], sk[3], sw, dw, pl, pr);
  need(pt <= kMaxAttr && pb <= kMaxAttr && pl <= kMaxAttr && pr <= kMaxAttr, op, "kernel too large for the input");
  return conv2d_pad(x, w, b, sh, sw, static_cast<int>(pt), static_cast<int>(pb), static_cast<int>(pl), static_cast<int>(pr), dh, dw, groups);
}

int Graph::conv1d(int x, int w, int b, int stride, int pad, int dil, int groups) {
  const std::string op = "conv1d";
  const auto sx = shape_of(*this, x, op, "input");
  const auto sk = shape_of(*this, w, op, "weight");
  need(sx.size() == 3, op, "input must be [N,C,L], got " + shape_str(sx));
  need(sk.size() == 3, op, "weight must be [Cout,Cin/groups,k], got " + shape_str(sk));
  need(stride >= 1 && dil >= 1 && pad >= 0, op, "stride and dilation must be >= 1 and padding >= 0");
  need(sx[2] + 2LL * pad >= static_cast<int64_t>(dil) * (sk[2] - 1) + 1, op,
       "kernel is larger than the padded input: effective kernel " + std::to_string(static_cast<int64_t>(dil) * (sk[2] - 1) + 1) + " (kernel " + std::to_string(sk[2]) +
       ", dilation " + std::to_string(dil) + ") > length " + std::to_string(sx[2]) + " + padding " + std::to_string(2LL * pad));
  const int x4 = reshape(x, {sx[0], sx[1], 1, sx[2]});
  const int w4 = reshape(w, {sk[0], sk[1], 1, sk[2]});
  int y;
  try { y = conv2d_ex(x4, w4, b, 1, stride, 0, pad, 1, dil, groups); }
  catch (const std::invalid_argument& e) { throw std::invalid_argument(std::string("conv1d (as conv2d over H=1): ") + e.what()); }
  const auto sy = node(y).shape;
  return reshape(y, {sy[0], sy[1], sy[3]});
}

int Graph::conv_transpose2d(int x, int w, int b, int sh, int sw, int ph, int pw, int oph, int opw, int dh, int dw, int groups) {
  const std::string op = "conv_transpose2d";
  const auto sx = shape_of(*this, x, op, "input");
  const auto sk = shape_of(*this, w, op, "weight");
  need(sx.size() == 4, op, "input must be [N,Cin,H,W], got " + shape_str(sx));
  need(sk.size() == 4, op, "weight must be [Cin,Cout/groups,KH,KW], got " + shape_str(sk));
  check_common(op, sh, sw, dh, dw, groups);
  need(ph >= 0 && pw >= 0 && ph <= kMaxAttr && pw <= kMaxAttr, op, "padding must be in [0, 32767]");
  need(oph >= 0 && opw >= 0 && oph <= kMaxAttr && opw <= kMaxAttr, op, "output_padding must be >= 0");
  need(oph < std::max(sh, dh) && opw < std::max(sw, dw), op,
       "output_padding must be smaller than either the stride or the dilation (got " + std::to_string(oph) + "x" + std::to_string(opw) + ")");
  const int64_t N = sx[0], Cin = sx[1], H = sx[2], W = sx[3], KH = sk[2], KW = sk[3];
  need(N >= 1 && Cin >= 1 && H >= 1 && W >= 1, op, "input " + shape_str(sx) + " has an empty dimension");
  need(sk[0] == Cin, op, "weight " + shape_str(sk) + " must have Cin = " + std::to_string(Cin) + " as its first dimension");
  need(KH >= 1 && KW >= 1 && sk[1] >= 1, op, "weight " + shape_str(sk) + " has an empty dimension");
  need(Cin % groups == 0, op, "input channels " + std::to_string(Cin) + " are not divisible by groups " + std::to_string(groups));
  const int64_t Cout = sk[1] * groups;
  if (b >= 0) {
    const auto sb = shape_of(*this, b, op, "bias");
    need(sb.size() == 1 && sb[0] == Cout, op, "bias must be [" + std::to_string(Cout) + "], got " + shape_str(sb));
  } else {
    need(b == -1, op, "bias node id must be a node or -1 (no bias)");
  }
  const int64_t OH = (H - 1) * sh - 2LL * ph + static_cast<int64_t>(dh) * (KH - 1) + oph + 1;
  const int64_t OW = (W - 1) * sw - 2LL * pw + static_cast<int64_t>(dw) * (KW - 1) + opw + 1;
  need(OH >= 1 && OW >= 1, op, "padding " + std::to_string(ph) + "x" + std::to_string(pw) + " leaves no output: output size would be " + std::to_string(OH) + "x" + std::to_string(OW));
  const std::vector<int64_t> out{N, Cout, OH, OW};
  check_size(op, "input", sx);
  check_size(op, "output", out);
  std::vector<int> in{x, w};
  if (b >= 0) in.push_back(b);
  const int id = add_node(Op::ConvTranspose2d, std::move(in), out);
  ConvAttrs a;
  a.sh = sh; a.sw = sw; a.pt = a.pb = ph; a.pl = a.pr = pw; a.dh = dh; a.dw = dw; a.groups = groups; a.oph = oph; a.opw = opw;
  conv_pack_attrs(nodes_[static_cast<size_t>(id)], a);
  return id;
}

int Graph::conv_transpose1d(int x, int w, int b, int stride, int pad, int out_pad, int dil, int groups) {
  const std::string op = "conv_transpose1d";
  const auto sx = shape_of(*this, x, op, "input");
  const auto sk = shape_of(*this, w, op, "weight");
  need(sx.size() == 3, op, "input must be [N,Cin,L], got " + shape_str(sx));
  need(sk.size() == 3, op, "weight must be [Cin,Cout/groups,k], got " + shape_str(sk));
  const int x4 = reshape(x, {sx[0], sx[1], 1, sx[2]});
  const int w4 = reshape(w, {sk[0], sk[1], 1, sk[2]});
  int y;
  try { y = conv_transpose2d(x4, w4, b, 1, stride, 0, pad, 0, out_pad, 1, dil, groups); }
  catch (const std::invalid_argument& e) { throw std::invalid_argument(std::string("conv_transpose1d (as conv_transpose2d over H=1): ") + e.what()); }
  const auto sy = node(y).shape;
  return reshape(y, {sy[0], sy[1], sy[3]});
}

}  // namespace aic
