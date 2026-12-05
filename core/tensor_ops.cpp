#include "core/tensor_ops.h"

#include <algorithm>
#include <stdexcept>

namespace aic {

const char* tensor_op_name(Op op) {
  switch (op) {
    case Op::Act: return "Act";                       case Op::ActGrad: return "ActGrad";
    case Op::BBin: return "BBin";                     case Op::Reduce: return "Reduce";
    case Op::ReduceMaxGrad: return "ReduceMaxGrad";   case Op::Expand: return "Expand";
    case Op::SoftmaxLast: return "SoftmaxLast";       case Op::SoftmaxLastGrad: return "SoftmaxLastGrad";
    case Op::Permute: return "Permute";               case Op::Concat: return "Concat";
    case Op::Slice: return "Slice";                   case Op::PadConst: return "PadConst";
    case Op::Flip: return "Flip";                     case Op::Roll: return "Roll";
    case Op::CumSum: return "CumSum";
    default: return nullptr;
  }
}

bool act_grad_reads_output(TnAct k) {
  return k == TnAct::Sigmoid || k == TnAct::Exp || k == TnAct::Sqrt || k == TnAct::Rsqrt;
}

std::string tn_shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

std::vector<int64_t> tn_broadcast_shape(const std::vector<int64_t>& a, const std::vector<int64_t>& b, const char* what) {
  const size_t r = std::max(a.size(), b.size());
  if (r > static_cast<size_t>(kTnRank))
    throw std::runtime_error(std::string(what) + ": at most " + std::to_string(kTnRank) + " dimensions are supported, got " + tn_shape_str(a) + " and " + tn_shape_str(b));
  std::vector<int64_t> out(r);
  for (size_t k = 0; k < r; ++k) {
    const int64_t da = k + a.size() >= r ? a[k + a.size() - r] : 1;
    const int64_t db = k + b.size() >= r ? b[k + b.size() - r] : 1;
    if (da != db && da != 1 && db != 1)
      throw std::runtime_error(std::string(what) + ": shapes " + tn_shape_str(a) + " and " + tn_shape_str(b) + " cannot be broadcast together (axis " + std::to_string(k) + " of the result: " + std::to_string(da) + " vs " + std::to_string(db) + ")");
    out[k] = std::max(da, db);
  }
  return out;
}

int tn_broadcast_mask(const std::vector<int64_t>& from, const std::vector<int64_t>& to) {
  int mask = 0;
  const size_t lead = to.size() - from.size();
  for (size_t j = 0; j < to.size(); ++j)
    if (j < lead || (from[j - lead] == 1 && to[j] != 1)) mask |= 1 << j;
  return mask;
}

TnDims tn_expand_strides(const std::vector<int64_t>& from, const std::vector<int64_t>& to) {
  TnDims s{};
  const size_t lead = to.size() - from.size();
  int64_t acc = 1;
  for (size_t j = to.size(); j-- > 0;) {
    const int64_t pos = static_cast<int64_t>(kTnRank - to.size() + j);
    if (j < lead) { s[static_cast<size_t>(pos)] = 0; continue; }
    const int64_t d = from[j - lead];
    s[static_cast<size_t>(pos)] = d == 1 ? 0 : acc;
    acc *= d;
  }
  return s;
}

TnDims tn_collapsed_strides(const std::vector<int64_t>& shape, int mask) {
  TnDims s{};
  int64_t acc = 1;
  for (size_t j = shape.size(); j-- > 0;) {
    const size_t pos = kTnRank - shape.size() + j;
    if (mask >> j & 1) s[pos] = 0;
    else { s[pos] = acc; acc *= shape[j]; }
  }
  return s;
}

int tn_axis(int axis, size_t rank, const char* what) {
  const int r = static_cast<int>(rank);
  if (axis < -r || axis >= r)
    throw std::runtime_error(std::string(what) + ": axis " + std::to_string(axis) + " is out of range for a tensor of rank " + std::to_string(rank));
  return axis < 0 ? axis + r : axis;
}

TnAxis tn_axis_split(const std::vector<int64_t>& shape, int axis) {
  TnAxis a{1, shape[static_cast<size_t>(axis)], 1};
  for (int k = 0; k < axis; ++k) a.outer *= shape[static_cast<size_t>(k)];
  for (size_t k = static_cast<size_t>(axis) + 1; k < shape.size(); ++k) a.inner *= shape[k];
  return a;
}

namespace {

constexpr int kMaxOperands = 2;
struct Ax { int64_t d; int64_t s[kMaxOperands]; };

// Drops size-1 axes and merges neighbours that are contiguous for every operand (s_outer == s_inner * d_inner).
std::vector<Ax> coalesce(const std::vector<Ax>& axes, int operands) {
  std::vector<Ax> out;
  for (const Ax& a : axes) {
    if (a.d == 1) continue;
    if (!out.empty()) {
      Ax& p = out.back();
      bool mergeable = true;
      for (int k = 0; k < operands; ++k) mergeable = mergeable && p.s[k] == a.s[k] * a.d;
      if (mergeable) {
        p.d *= a.d;
        for (int k = 0; k < operands; ++k) p.s[k] = a.s[k];
        continue;
      }
    }
    out.push_back(a);
  }
  return out;
}

// Right-aligns the axes into 5-element arrays (padding: dim 1, strides 0).
void place(const std::vector<Ax>& ax, TnDims& d, TnDims* s0, TnDims* s1) {
  d.fill(1);
  if (s0) s0->fill(0);
  if (s1) s1->fill(0);
  const size_t off = kTnRank - ax.size();
  for (size_t k = 0; k < ax.size(); ++k) {
    d[off + k] = ax[k].d;
    if (s0) (*s0)[off + k] = ax[k].s[0];
    if (s1) (*s1)[off + k] = ax[k].s[1];
  }
}

std::vector<int64_t> compact_strides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> s(shape.size());
  int64_t acc = 1;
  for (size_t j = shape.size(); j-- > 0;) { s[j] = acc; acc *= shape[j]; }
  return s;
}

}  // namespace

TnBinPlan tn_plan_binary(const std::vector<int64_t>& a, const std::vector<int64_t>& b, const std::vector<int64_t>& out) {
  const TnDims ea = tn_expand_strides(a, out), eb = tn_expand_strides(b, out);
  std::vector<Ax> axes;
  for (size_t j = 0; j < out.size(); ++j) {
    const size_t pos = kTnRank - out.size() + j;
    axes.push_back({out[j], {ea[pos], eb[pos]}});
  }
  TnBinPlan p{};
  place(coalesce(axes, 2), p.d, &p.sa, &p.sb);
  p.n = 1;
  for (int64_t d : p.d) p.n *= d;
  return p;
}

TnGatherPlan tn_plan_gather(const Graph& g, const Node& n) {
  const std::vector<int64_t>& in = g.node(n.in[0]).shape;
  const std::vector<int64_t>& out = n.shape;
  const std::vector<int64_t> cs = compact_strides(in);
  std::vector<Ax> axes;
  int64_t base = 0;
  float scale = 1.0f;
  switch (n.op) {
    case Op::Expand:
      for (size_t j = 0; j < out.size(); ++j) axes.push_back({out[j], {n.attr[kTnRank - out.size() + j], 0}});
      scale = n.fattr;
      break;
    case Op::Permute:
      for (size_t j = 0; j < out.size(); ++j) axes.push_back({out[j], {cs[static_cast<size_t>(n.attr[j])], 0}});
      break;
    case Op::Slice:
      for (size_t j = 0; j < out.size(); ++j) { axes.push_back({out[j], {cs[j], 0}}); base += n.attr[j] * cs[j]; }
      break;
    case Op::Flip:
      for (size_t j = 0; j < out.size(); ++j) {
        if (static_cast<int>(j) == n.attr[0]) { axes.push_back({out[j], {-cs[j], 0}}); base += (out[j] - 1) * cs[j]; }
        else axes.push_back({out[j], {cs[j], 0}});
      }
      break;
    default: throw std::logic_error("tn_plan_gather: not a gather op");
  }
  TnGatherPlan p{};
  place(coalesce(axes, 1), p.d, &p.s, nullptr);
  p.base = base;
  p.scale = scale;
  p.n = 1;
  for (int64_t d : p.d) p.n *= d;
  return p;
}

TnReducePlan tn_plan_reduce(const std::vector<int64_t>& x, int mask) {
  const std::vector<int64_t> cs = compact_strides(x);
  std::vector<Ax> kept, red;
  for (size_t j = 0; j < x.size(); ++j) (mask >> j & 1 ? red : kept).push_back({x[j], {cs[j], 0}});
  TnReducePlan p{};
  place(coalesce(kept, 1), p.kd, &p.ks, nullptr);
  place(coalesce(red, 1), p.rd, &p.rs, nullptr);
  p.n_out = p.R = 1;
  for (int64_t d : p.kd) p.n_out *= d;
  for (int64_t d : p.rd) p.R *= d;
  return p;
}

TnPadPlan tn_plan_pad(const Node& n, const std::vector<int64_t>& in) {
  TnPadPlan p{};
  p.od.fill(1); p.id.fill(1); p.lo.fill(0);
  const size_t off = kTnRank - n.shape.size();
  p.n = 1;
  for (size_t j = 0; j < n.shape.size(); ++j) {
    p.od[off + j] = n.shape[j];
    p.id[off + j] = in[j];
    p.lo[off + j] = n.attr[j];
    p.n *= n.shape[j];
  }
  return p;
}

}  // namespace aic
