#pragma once
// "tensor" op family: elementwise activations and math, NumPy broadcasting, shape ops, reductions,
// softmax. Everything the CPU executor, the OpenCL executor and the autodiff share lives here, so the
// three agree on what an op means (index maps, attribute layout) and only the arithmetic is written twice.
//
// IR ops (builders are in Graph, see core/graph.h; the shape rules are in core/graph_tensor.cpp):
//   Act            x -> f(x)                         attr[0]=TnAct, fattr=p0, attr[1]=p1 (float bits)
//   ActGrad        (src, dy) -> dx                   same attrs; src is x, or y for kinds that differentiate from the output
//   BBin           (a, b) -> a op b, NumPy broadcast attr[0]=TnBin
//   Reduce         x -> reduction over the axes in   attr[0]=axis bitmask, attr[1]=TnRed, fattr=scale (1/R for mean)
//                  the mask; the node shape is the keepdim or the squeezed shape, the layout is the same
//   ReduceMaxGrad  (argmax, dy) -> dx                attr[0]=mask; node shape = x shape; gradient goes to the first maximum
//   Expand         x -> broadcast copy               attr[0..4]=element strides of x per (5-padded) output axis, 0 = broadcast; fattr=scale
//   SoftmaxLast    x -> softmax / log_softmax over the last axis     attr[0]=1 for log_softmax
//   SoftmaxLastGrad (y, dy) -> dx                    attr[0]=1 for log_softmax
//   Permute        attr[0..rank-1]=perm (out axis k is x axis perm[k])
//   Concat         (x0, x1, ...) along attr[0]
//   Slice          attr[0..rank-1]=start per axis; the lengths are the node shape
//   PadConst       attr[0..rank-1]=low padding per axis, fattr=fill value; the high padding is implied by the node shape
//   Flip           attr[0]=axis
//   Roll           attr[0]=axis, attr[1]=shift in [0, len)
//   CumSum         attr[0]=axis, attr[1]=1 for the reverse (suffix) sum
// Tensors have at most 5 dimensions (kTnRank) and no zero-sized dimension.
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "core/graph.h"

namespace aic {

constexpr int kTnRank = 5;
using TnDims = std::array<int64_t, kTnRank>;

enum class TnAct : int {
  Sigmoid, Hardsigmoid, Hardswish, Relu6, LeakyRelu, GeluTanh, QuickGelu, Softplus, Elu, Mish,
  Exp, Log, Sqrt, Rsqrt, Neg, Abs, Square, Pow, Clamp,
  Count
};
enum class TnBin : int { Add, Sub, Mul, Div };
enum class TnRed : int { Sum, Mean, Max, ArgMax };

// Switch labels of every op of the family (the executors and the autodiff route them to one function each).
#define AIC_TENSOR_OP_CASES \
  case Op::Act: case Op::ActGrad: case Op::BBin: case Op::Reduce: case Op::ReduceMaxGrad: case Op::Expand: \
  case Op::SoftmaxLast: case Op::SoftmaxLastGrad: case Op::Permute: case Op::Concat: case Op::Slice: \
  case Op::PadConst: case Op::Flip: case Op::Roll: case Op::CumSum:

const char* tensor_op_name(Op op);  // nullptr when `op` is not part of the family

// Appends a node with up to 8 integer attributes (Graph::add_node takes them as a fixed-size list).
using TnAttrs = std::array<int, 8>;
inline int tn_emit(Graph& g, Op op, std::vector<int> in, std::vector<int64_t> shape, const TnAttrs& a, float fattr = 0.0f) {
  return g.add_node(op, std::move(in), std::move(shape), {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]}, fattr);
}

// A second float parameter rides in an int attribute as its bit pattern.
inline int float_to_attr(float f) { int i; std::memcpy(&i, &f, sizeof i); return i; }
inline float attr_to_float(int i) { float f; std::memcpy(&f, &i, sizeof f); return f; }

inline TnAct act_kind(const Node& n) { return static_cast<TnAct>(n.attr[0]); }
inline float act_p0(const Node& n) { return n.fattr; }
inline float act_p1(const Node& n) { return attr_to_float(n.attr[1]); }
// The backward of these kinds is cheapest from the output y (as TanhGrad does); the others read x.
bool act_grad_reads_output(TnAct k);

std::string tn_shape_str(const std::vector<int64_t>& s);
// NumPy broadcast of two shapes (aligned at the right); throws std::runtime_error naming `what` when incompatible.
std::vector<int64_t> tn_broadcast_shape(const std::vector<int64_t>& a, const std::vector<int64_t>& b, const char* what);
// Bit mask of the axes of `from` that broadcasting to `to` repeats (leading axes that `from` lacks included),
// as an axis mask over `to`. Used by the backward of the broadcasting ops (gradient = sum over these axes).
int tn_broadcast_mask(const std::vector<int64_t>& from, const std::vector<int64_t>& to);
// Strides (in elements of the compact layout of `from`) for reading `from` as if it had shape `to`; 0 where repeated. 5-padded.
TnDims tn_expand_strides(const std::vector<int64_t>& from, const std::vector<int64_t>& to);
// Strides of a compact tensor of shape `shape` whose axes in `mask` are collapsed (stride 0); 5-padded to the right-aligned rank.
TnDims tn_collapsed_strides(const std::vector<int64_t>& shape, int mask);
int tn_axis(int axis, size_t rank, const char* what);  // normalises a negative axis, throws when out of range

// ---- index plans: every kernel works on at most 5 axes; adjacent axes that stay contiguous are merged and
// size-1 axes dropped, the rest is right-aligned and padded with dim 1 / stride 0.
struct TnBinPlan { TnDims d, sa, sb; int64_t n; };                    // out dims, element strides of a and b
TnBinPlan tn_plan_binary(const std::vector<int64_t>& a, const std::vector<int64_t>& b, const std::vector<int64_t>& out);

struct TnGatherPlan { TnDims d, s; int64_t base, n; float scale; };   // y[i] = scale * x[base + sum c_k s_k]
TnGatherPlan tn_plan_gather(const Graph& g, const Node& n);           // Expand, Permute, Slice, Flip

struct TnReducePlan { TnDims kd, ks, rd, rs; int64_t n_out, R; };     // kept / reduced axes: dims and input strides
TnReducePlan tn_plan_reduce(const std::vector<int64_t>& x_shape, int mask);

struct TnPadPlan { TnDims od, id, lo; int64_t n; };                   // 5-padded out dims, in dims, low padding
TnPadPlan tn_plan_pad(const Node& n, const std::vector<int64_t>& in_shape);

struct TnAxis { int64_t outer, len, inner; };                         // shape viewed as [outer, len, inner] around `axis`
TnAxis tn_axis_split(const std::vector<int64_t>& shape, int axis);

}  // namespace aic
