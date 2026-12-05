#include "backends/adreno/tensor_ops_gpu.h"

#include <stdexcept>

#include "core/tensor.h"
#include "core/tensor_ops.h"

namespace aic {
namespace {

using cl::cl_mem;

size_t up(int64_t v, size_t m) { return (static_cast<size_t>(v) + m - 1) / m * m; }
// Kernel arguments are 32-bit: every tensor of this family is checked at graph build time to stay below 2^31 elements.
int I(int64_t v) { return static_cast<int>(v); }

}  // namespace

void launch_tensor_op(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl_mem>& buf) {
  auto in = [&](size_t i) { return buf[static_cast<size_t>(n.in[i])]; };
  auto shape_of = [&](size_t i) -> const std::vector<int64_t>& { return g.node(n.in[i]).shape; };
  const cl_mem out = buf[static_cast<size_t>(id)];
  const int64_t cnt = numel_of(n.shape);
  if (cnt >= (int64_t{1} << 31)) throw std::runtime_error("gpu: tensor op output too large for 32-bit indexing");
  switch (n.op) {
    case Op::Act:
      dev.launch("tn_act", {I(cnt), n.attr[0], act_p0(n), act_p1(n), in(0), out}, {up(cnt, 64)}, {64});
      break;
    case Op::ActGrad:
      dev.launch("tn_act_grad", {I(cnt), n.attr[0], act_p0(n), act_p1(n), in(0), in(1), out}, {up(cnt, 64)}, {64});
      break;
    case Op::BBin: {
      const TnBinPlan p = tn_plan_binary(shape_of(0), shape_of(1), n.shape);
      dev.launch("tn_bin", {I(p.n), n.attr[0], I(p.d[1]), I(p.d[2]), I(p.d[3]), I(p.d[4]),
                            I(p.sa[0]), I(p.sa[1]), I(p.sa[2]), I(p.sa[3]), I(p.sa[4]),
                            I(p.sb[0]), I(p.sb[1]), I(p.sb[2]), I(p.sb[3]), I(p.sb[4]), in(0), in(1), out}, {up(p.n, 64)}, {64});
      break;
    }
    case Op::Expand: case Op::Permute: case Op::Slice: case Op::Flip: {
      const TnGatherPlan p = tn_plan_gather(g, n);
      dev.launch("tn_gather", {I(p.n), I(p.base), p.scale, I(p.d[1]), I(p.d[2]), I(p.d[3]), I(p.d[4]),
                               I(p.s[0]), I(p.s[1]), I(p.s[2]), I(p.s[3]), I(p.s[4]), in(0), out}, {up(p.n, 64)}, {64});
      break;
    }
    case Op::Reduce: {
      const TnReducePlan p = tn_plan_reduce(shape_of(0), n.attr[0]);
      const int mode = n.attr[1];
      // many elements per group: a 64-lane work-group per output; few: one work-item per output
      if (p.R >= 64)
        dev.launch("tn_reduce_g", {I(p.n_out), I(p.R), mode, n.fattr,
                                   I(p.kd[1]), I(p.kd[2]), I(p.kd[3]), I(p.kd[4]), I(p.ks[0]), I(p.ks[1]), I(p.ks[2]), I(p.ks[3]), I(p.ks[4]),
                                   I(p.rd[0]), I(p.rd[1]), I(p.rd[2]), I(p.rd[3]), I(p.rd[4]), I(p.rs[0]), I(p.rs[1]), I(p.rs[2]), I(p.rs[3]), I(p.rs[4]),
                                   in(0), out}, {static_cast<size_t>(p.n_out) * 64}, {64});
      else
        dev.launch("tn_reduce_t", {I(p.n_out), mode, n.fattr,
                                   I(p.kd[1]), I(p.kd[2]), I(p.kd[3]), I(p.kd[4]), I(p.ks[0]), I(p.ks[1]), I(p.ks[2]), I(p.ks[3]), I(p.ks[4]),
                                   I(p.rd[0]), I(p.rd[1]), I(p.rd[2]), I(p.rd[3]), I(p.rd[4]), I(p.rs[0]), I(p.rs[1]), I(p.rs[2]), I(p.rs[3]), I(p.rs[4]),
                                   in(0), out}, {up(p.n_out, 64)}, {64});
      break;
    }
    case Op::ReduceMaxGrad: {
      const TnReducePlan p = tn_plan_reduce(n.shape, n.attr[0]);
      dev.launch("tn_fill", {I(cnt), 0.0f, out}, {up(cnt, 64)}, {64});
      dev.launch("tn_reduce_scatter", {I(p.n_out), I(p.R),
                                       I(p.kd[1]), I(p.kd[2]), I(p.kd[3]), I(p.kd[4]), I(p.ks[0]), I(p.ks[1]), I(p.ks[2]), I(p.ks[3]), I(p.ks[4]),
                                       I(p.rd[0]), I(p.rd[1]), I(p.rd[2]), I(p.rd[3]), I(p.rd[4]), I(p.rs[0]), I(p.rs[1]), I(p.rs[2]), I(p.rs[3]), I(p.rs[4]),
                                       in(0), in(1), out}, {up(p.n_out, 64)}, {64});
      break;
    }
    case Op::SoftmaxLast: case Op::SoftmaxLastGrad: {
      const int cols = I(n.shape.back()), rows = I(cnt / n.shape.back());
      const bool grad = n.op == Op::SoftmaxLastGrad, small = cols <= 16;
      const char* k = grad ? (small ? "tn_softmax_grad_small" : "tn_softmax_grad") : (small ? "tn_softmax_small" : "tn_softmax");
      const size_t global = small ? up(rows, 64) : static_cast<size_t>(rows) * 64;
      if (grad) dev.launch(k, {rows, cols, n.attr[0], in(0), in(1), out}, {global}, {64});
      else dev.launch(k, {rows, cols, n.attr[0], in(0), out}, {global}, {64});
      break;
    }
    case Op::Concat: {
      const TnAxis ou = tn_axis_split(n.shape, n.attr[0]);
      int64_t at = 0;
      for (size_t i = 0; i < n.in.size(); ++i) {
        const TnAxis a = tn_axis_split(shape_of(i), n.attr[0]);
        const int64_t elems = a.outer * a.len * a.inner;
        dev.launch("tn_concat", {I(elems), I(a.len), I(ou.len), I(a.inner), I(at), in(i), out}, {up(elems, 64)}, {64});
        at += a.len;
      }
      break;
    }
    case Op::PadConst: {
      const TnPadPlan p = tn_plan_pad(n, shape_of(0));
      dev.launch("tn_pad", {I(p.n), n.fattr, I(p.od[1]), I(p.od[2]), I(p.od[3]), I(p.od[4]),
                            I(p.id[0]), I(p.id[1]), I(p.id[2]), I(p.id[3]), I(p.id[4]),
                            I(p.lo[0]), I(p.lo[1]), I(p.lo[2]), I(p.lo[3]), I(p.lo[4]), in(0), out}, {up(p.n, 64)}, {64});
      break;
    }
    case Op::Roll: {
      const TnAxis a = tn_axis_split(n.shape, n.attr[0]);
      dev.launch("tn_roll", {I(cnt), I(a.len), I(a.inner), n.attr[1], in(0), out}, {up(cnt, 64)}, {64});
      break;
    }
    case Op::CumSum: {
      const TnAxis a = tn_axis_split(n.shape, n.attr[0]);
      const int64_t lines = a.outer * a.inner;
      dev.launch("tn_cumsum", {I(lines), I(a.len), I(a.inner), n.attr[1], in(0), out}, {up(lines, 64)}, {64});
      break;
    }
    default: throw std::logic_error("launch_tensor_op: not a tensor op");
  }
}

}  // namespace aic
