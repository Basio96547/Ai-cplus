// Builders and shape rules of the "tensor" op family (see core/tensor_ops.h for the IR attribute layout).
// Every check throws std::runtime_error with the op name and the offending shapes.
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "core/graph.h"
#include "core/tensor.h"
#include "core/tensor_ops.h"

namespace aic {
namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error(m); }

// An existing node whose tensor this family can handle: 1..max_rank dimensions, none of them empty.
const Node& in_node(const Graph& g, int id, const char* op, size_t max_rank = kTnRank) {
  if (id < 0 || static_cast<size_t>(id) >= g.size()) fail(std::string(op) + ": input node " + std::to_string(id) + " does not exist");
  const Node& n = g.node(id);
  if (n.shape.empty() || n.shape.size() > max_rank)
    fail(std::string(op) + ": needs 1 to " + std::to_string(max_rank) + " dimensions, got " + tn_shape_str(n.shape));
  for (int64_t d : n.shape)
    if (d <= 0) fail(std::string(op) + ": zero-sized dimensions are not supported, got " + tn_shape_str(n.shape));
  if (numel_of(n.shape) >= (int64_t{1} << 31)) fail(std::string(op) + ": tensor " + tn_shape_str(n.shape) + " is too large (limit 2^31 elements)");
  return n;
}

using Attrs = TnAttrs;
inline int emit(Graph& g, Op op, std::vector<int> in, std::vector<int64_t> shape, const Attrs& a, float f = 0.0f) {
  return tn_emit(g, op, std::move(in), std::move(shape), a, f);
}

int act(Graph& g, TnAct k, int x, const char* name, float p0 = 0.0f, float p1 = 0.0f) {
  const Node& nx = in_node(g, x, name, 8);
  return emit(g, Op::Act, {x}, nx.shape, {static_cast<int>(k), float_to_attr(p1)}, p0);
}

int bin(Graph& g, TnBin k, int a, int b, const char* name) {
  const std::vector<int64_t> sa = in_node(g, a, name).shape, sb = in_node(g, b, name).shape;
  return emit(g, Op::BBin, {a, b}, tn_broadcast_shape(sa, sb, name), {static_cast<int>(k)});
}

int same_shape_bin(Graph& g, TnBin k, int a, int b, const char* name, const char* broadcasting) {
  const std::vector<int64_t> sa = in_node(g, a, name).shape, sb = in_node(g, b, name).shape;
  if (sa != sb) fail(std::string(name) + ": shape mismatch " + tn_shape_str(sa) + " vs " + tn_shape_str(sb) + " (use " + broadcasting + " to broadcast)");
  return emit(g, Op::BBin, {a, b}, sa, {static_cast<int>(k)});
}

int reduce_impl(Graph& g, int x, const std::vector<int>& axes, bool keepdim, TnRed mode, const char* name) {
  const Node& nx = in_node(g, x, name);
  const size_t r = nx.shape.size();
  int mask = 0;
  if (axes.empty()) mask = (1 << r) - 1;
  for (int a : axes) {
    const int k = tn_axis(a, r, name);
    if (mask >> k & 1) fail(std::string(name) + ": axis " + std::to_string(a) + " is listed twice");
    mask |= 1 << k;
  }
  std::vector<int64_t> shape;
  int64_t count = 1;
  for (size_t j = 0; j < r; ++j) {
    if (mask >> j & 1) { count *= nx.shape[j]; if (keepdim) shape.push_back(1); }
    else shape.push_back(nx.shape[j]);
  }
  if (shape.empty()) shape.push_back(1);
  return emit(g, Op::Reduce, {x}, shape, {mask, static_cast<int>(mode)}, mode == TnRed::Mean ? 1.0f / static_cast<float>(count) : 1.0f);
}

}  // namespace

// ---- activations ----------------------------------------------------------------------------
int Graph::sigmoid(int x) { return act(*this, TnAct::Sigmoid, x, "sigmoid"); }
int Graph::hardsigmoid(int x) { return act(*this, TnAct::Hardsigmoid, x, "hardsigmoid"); }
int Graph::hardswish(int x) { return act(*this, TnAct::Hardswish, x, "hardswish"); }
int Graph::relu6(int x) { return act(*this, TnAct::Relu6, x, "relu6"); }
int Graph::leaky_relu(int x, float slope) { return act(*this, TnAct::LeakyRelu, x, "leaky_relu", slope); }
int Graph::gelu_tanh(int x) { return act(*this, TnAct::GeluTanh, x, "gelu_tanh"); }
int Graph::quick_gelu(int x) { return act(*this, TnAct::QuickGelu, x, "quick_gelu"); }
int Graph::softplus(int x, float beta, float threshold) {
  if (!(beta > 0.0f)) fail("softplus: beta must be positive");
  return act(*this, TnAct::Softplus, x, "softplus", beta, threshold);
}
int Graph::elu(int x, float alpha) { return act(*this, TnAct::Elu, x, "elu", alpha); }
int Graph::mish(int x) { return act(*this, TnAct::Mish, x, "mish"); }

// ---- elementwise math -------------------------------------------------------------------------
int Graph::exp(int x) { return act(*this, TnAct::Exp, x, "exp"); }
int Graph::log(int x) { return act(*this, TnAct::Log, x, "log"); }
int Graph::sqrt(int x) { return act(*this, TnAct::Sqrt, x, "sqrt"); }
int Graph::rsqrt(int x) { return act(*this, TnAct::Rsqrt, x, "rsqrt"); }
int Graph::neg(int x) { return act(*this, TnAct::Neg, x, "neg"); }
int Graph::abs(int x) { return act(*this, TnAct::Abs, x, "abs"); }
int Graph::square(int x) { return act(*this, TnAct::Square, x, "square"); }
int Graph::pow_scalar(int x, float p) { return act(*this, TnAct::Pow, x, "pow_scalar", p); }
int Graph::clamp(int x, float lo, float hi) {
  if (!(lo <= hi)) fail("clamp: lo (" + std::to_string(lo) + ") must not exceed hi (" + std::to_string(hi) + ")");
  return act(*this, TnAct::Clamp, x, "clamp", lo, hi);
}
int Graph::sub(int a, int b) { return same_shape_bin(*this, TnBin::Sub, a, b, "sub", "bsub"); }
int Graph::div(int a, int b) { return same_shape_bin(*this, TnBin::Div, a, b, "div", "bdiv"); }

// ---- broadcasting ---------------------------------------------------------------------------
int Graph::badd(int a, int b) { return bin(*this, TnBin::Add, a, b, "badd"); }
int Graph::bsub(int a, int b) { return bin(*this, TnBin::Sub, a, b, "bsub"); }
int Graph::bmul(int a, int b) { return bin(*this, TnBin::Mul, a, b, "bmul"); }
int Graph::bdiv(int a, int b) { return bin(*this, TnBin::Div, a, b, "bdiv"); }

int Graph::expand(int x, std::vector<int64_t> shape) {
  const std::vector<int64_t> sx = in_node(*this, x, "expand").shape;
  for (int64_t d : shape) if (d <= 0) fail("expand: target dimensions must be positive, got " + tn_shape_str(shape));
  if (shape.size() > static_cast<size_t>(kTnRank) || shape.size() < sx.size())
    fail("expand: cannot expand " + tn_shape_str(sx) + " to " + tn_shape_str(shape));
  const size_t lead = shape.size() - sx.size();
  for (size_t j = 0; j < sx.size(); ++j)
    if (sx[j] != 1 && sx[j] != shape[lead + j]) fail("expand: cannot expand " + tn_shape_str(sx) + " to " + tn_shape_str(shape));
  const TnDims s = tn_expand_strides(sx, shape);
  return emit(*this, Op::Expand, {x}, shape, {static_cast<int>(s[0]), static_cast<int>(s[1]), static_cast<int>(s[2]), static_cast<int>(s[3]), static_cast<int>(s[4])}, 1.0f);
}

// ---- shape ops --------------------------------------------------------------------------------
int Graph::permute(int x, std::vector<int> perm) {
  const std::vector<int64_t> sx = in_node(*this, x, "permute").shape;
  if (perm.size() != sx.size()) fail("permute: perm has " + std::to_string(perm.size()) + " entries but the tensor " + tn_shape_str(sx) + " has " + std::to_string(sx.size()) + " axes");
  std::vector<char> seen(sx.size(), 0);
  Attrs a{};
  std::vector<int64_t> shape(sx.size());
  for (size_t k = 0; k < perm.size(); ++k) {
    const int p = tn_axis(perm[k], sx.size(), "permute");
    if (seen[static_cast<size_t>(p)]) fail("permute: axis " + std::to_string(p) + " appears twice in perm");
    seen[static_cast<size_t>(p)] = 1;
    a[k] = p;
    shape[k] = sx[static_cast<size_t>(p)];
  }
  return emit(*this, Op::Permute, {x}, shape, a);
}

int Graph::concat(std::vector<int> inputs, int axis) {
  if (inputs.empty()) fail("concat: needs at least one input");
  const std::vector<int64_t> s0 = in_node(*this, inputs[0], "concat").shape;
  const int ax = tn_axis(axis, s0.size(), "concat");
  std::vector<int64_t> shape = s0;
  shape[static_cast<size_t>(ax)] = 0;
  for (int id : inputs) {
    const std::vector<int64_t>& s = in_node(*this, id, "concat").shape;
    bool ok = s.size() == s0.size();
    for (size_t j = 0; ok && j < s.size(); ++j) ok = j == static_cast<size_t>(ax) || s[j] == s0[j];
    if (!ok) fail("concat: shapes " + tn_shape_str(s0) + " and " + tn_shape_str(s) + " differ outside the concatenation axis " + std::to_string(ax));
    shape[static_cast<size_t>(ax)] += s[static_cast<size_t>(ax)];
  }
  return emit(*this, Op::Concat, std::move(inputs), shape, {ax});
}

int Graph::slice(int x, int axis, int64_t start, int64_t length) {
  const std::vector<int64_t> sx = in_node(*this, x, "slice").shape;
  const int ax = tn_axis(axis, sx.size(), "slice");
  const int64_t dim = sx[static_cast<size_t>(ax)];
  if (start < 0) start += dim;
  if (start < 0 || length < 1 || start + length > dim)
    fail("slice: [" + std::to_string(start) + ", " + std::to_string(start + length) + ") does not fit axis " + std::to_string(ax) + " of " + tn_shape_str(sx));
  Attrs a{};
  a[static_cast<size_t>(ax)] = static_cast<int>(start);
  std::vector<int64_t> shape = sx;
  shape[static_cast<size_t>(ax)] = length;
  return emit(*this, Op::Slice, {x}, shape, a);
}

std::vector<int> Graph::split(int x, int axis, std::vector<int64_t> sizes) {
  const std::vector<int64_t> sx = in_node(*this, x, "split").shape;
  const int ax = tn_axis(axis, sx.size(), "split");
  int64_t total = 0;
  for (int64_t s : sizes) total += s;
  if (sizes.empty() || total != sx[static_cast<size_t>(ax)])
    fail("split: the sizes must add up to " + std::to_string(sx[static_cast<size_t>(ax)]) + " (axis " + std::to_string(ax) + " of " + tn_shape_str(sx) + ")");
  std::vector<int> parts;
  int64_t at = 0;
  for (int64_t s : sizes) { parts.push_back(slice(x, ax, at, s)); at += s; }
  return parts;
}

int Graph::pad_const(int x, std::vector<std::pair<int64_t, int64_t>> pads, float value) {
  const std::vector<int64_t> sx = in_node(*this, x, "pad_const").shape;
  if (pads.size() != sx.size()) fail("pad_const: needs one (low, high) pair per axis: " + std::to_string(sx.size()) + " for " + tn_shape_str(sx) + ", got " + std::to_string(pads.size()));
  Attrs a{};
  std::vector<int64_t> shape = sx;
  for (size_t j = 0; j < sx.size(); ++j) {
    if (pads[j].first < 0 || pads[j].second < 0) fail("pad_const: negative padding is not supported (use slice to crop)");
    shape[j] += pads[j].first + pads[j].second;
    a[j] = static_cast<int>(pads[j].first);
  }
  return emit(*this, Op::PadConst, {x}, shape, a, value);
}

int Graph::flip(int x, int axis) {
  const Node& nx = in_node(*this, x, "flip");
  return emit(*this, Op::Flip, {x}, nx.shape, {tn_axis(axis, nx.shape.size(), "flip")});
}

int Graph::roll(int x, int shift, int axis) {
  const Node& nx = in_node(*this, x, "roll");
  const int ax = tn_axis(axis, nx.shape.size(), "roll");
  const int64_t len = nx.shape[static_cast<size_t>(ax)];
  const int s = static_cast<int>(((shift % len) + len) % len);
  return emit(*this, Op::Roll, {x}, nx.shape, {ax, s});
}

// ---- reductions -------------------------------------------------------------------------------
int Graph::reduce_sum(int x, std::vector<int> axes, bool keepdim) { return reduce_impl(*this, x, axes, keepdim, TnRed::Sum, "reduce_sum"); }
int Graph::reduce_mean(int x, std::vector<int> axes, bool keepdim) { return reduce_impl(*this, x, axes, keepdim, TnRed::Mean, "reduce_mean"); }
int Graph::reduce_max(int x, std::vector<int> axes, bool keepdim) { return reduce_impl(*this, x, axes, keepdim, TnRed::Max, "reduce_max"); }
int Graph::reduce_argmax(int x, std::vector<int> axes, bool keepdim) { return reduce_impl(*this, x, axes, keepdim, TnRed::ArgMax, "reduce_argmax"); }
int Graph::reduce_min(int x, std::vector<int> axes, bool keepdim) {
  in_node(*this, x, "reduce_min");
  return neg(reduce_impl(*this, neg(x), axes, keepdim, TnRed::Max, "reduce_min"));  // min(x) = -max(-x); ties still go to the first
}

int Graph::var(int x, std::vector<int> axes, bool keepdim, bool unbiased) {
  const std::vector<int64_t> sx = in_node(*this, x, "var").shape;
  const int mean = reduce_mean(x, axes, true);
  const int sq = square(bsub(x, mean));
  const int total = reduce_sum(sq, axes, keepdim);
  const int64_t count = numel_of(sx) / std::max<int64_t>(1, numel_of(node(mean).shape));
  if (unbiased && count < 2) fail("var: the unbiased estimate needs at least 2 elements per reduction, got " + std::to_string(count));
  return scale(total, 1.0f / static_cast<float>(count - (unbiased ? 1 : 0)));
}

int Graph::softmax(int x) { return emit(*this, Op::SoftmaxLast, {x}, in_node(*this, x, "softmax").shape, {0}); }
int Graph::log_softmax(int x) { return emit(*this, Op::SoftmaxLast, {x}, in_node(*this, x, "log_softmax").shape, {1}); }

int Graph::cumsum(int x, int axis, bool reverse) {
  const Node& nx = in_node(*this, x, "cumsum");
  return emit(*this, Op::CumSum, {x}, nx.shape, {tn_axis(axis, nx.shape.size(), "cumsum"), reverse ? 1 : 0});
}

}  // namespace aic
