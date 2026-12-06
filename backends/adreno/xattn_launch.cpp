#include "backends/adreno/xattn_launch.h"

#include <algorithm>
#include <string>
#include <vector>

#include "core/xattn.h"

namespace aic {

double xattn_flops(const Node& n) {
  const XAttnDims d = xattn_dims(n);
  double f = 4.0 * static_cast<double>(d.B) * d.Tq * d.Tk * d.H * d.D;
  if (d.causal) f *= 0.5;
  switch (n.op) {
    case Op::XAttnGradQ: case Op::XAttnGradK: return 1.5 * f;
    case Op::XAttnGradV: return 0.75 * f;
    case Op::XAttnRowDot: return 2.0 * static_cast<double>(d.rows()) * d.H * d.D;
    default: return f;
  }
}

void xattn_check_gpu_limits(const Node& n) {
  const XAttnDims d = xattn_dims(n);
  if (d.D > kXAttnMaxD || d.Tk > kXAttnMaxT)
    throw std::runtime_error("gpu xattn: needs head_dim D <= " + std::to_string(kXAttnMaxD) + " and at most " + std::to_string(kXAttnMaxT) +
                             " keys, got D=" + std::to_string(d.D) + ", Tk=" + std::to_string(d.Tk));
}

void launch_xattn_node(cl::Device& dev, const Node& n, const cl::cl_mem* in, cl::cl_mem out, int slices, const std::function<void()>& between) {
  const XAttnDims d = xattn_dims(n);
  const int flags = n.attr[5];
  const cl::cl_mem lens = d.has_lens ? in[n.in.size() - 1] : in[0];  // placeholder without a mask: never read (flag clear)
  const int B = static_cast<int>(d.B);
  constexpr size_t kWG = 64;  // XA_WG
  // Cuts [0, rows_total) into `slices` pieces of whole rows; launch(first row, work-groups of the piece).
  const auto sliced = [&](int rows_total, int groups_per_row, const std::function<void(int, int)>& launch) {
    const int pieces = std::max(1, std::min(slices, rows_total));
    const int per = (rows_total + pieces - 1) / pieces;
    for (int r0 = 0; r0 < rows_total; r0 += per) {
      launch(r0, std::min(per, rows_total - r0) * groups_per_row);
      if (r0 + per < rows_total) between();
    }
  };
  const int qrows = B * d.Tq, krows = B * d.Tk;
  const std::vector<size_t> local{kWG};
  const auto glob = [&](int groups) { return std::vector<size_t>{static_cast<size_t>(groups) * kWG}; };
  switch (n.op) {
    case Op::XAttn:
      sliced(qrows, d.H, [&](int r0, int ng) {
        dev.launch("xa_fwd", {r0, ng, d.Tq, d.Tk, d.H, d.D, flags, d.scale, in[0], in[1], in[2], lens, out}, glob(ng), local);
      });
      break;
    case Op::XAttnLse:
      sliced(qrows, d.H, [&](int r0, int ng) {
        dev.launch("xa_lse", {r0, ng, d.Tq, d.Tk, d.H, d.D, flags, d.scale, in[0], in[1], lens, out}, glob(ng), local);
      });
      break;
    case Op::XAttnRowDot: {
      const int cnt = qrows * d.H;
      dev.launch("xa_rowdot", {cnt, d.H, d.D, in[0], in[1], out}, {(static_cast<size_t>(cnt) + 63) / 64 * 64}, {64});
      break;
    }
    case Op::XAttnGradQ:  // (q, k, v, lse, dO, rd [, lens])
      sliced(qrows, d.H, [&](int r0, int ng) {
        dev.launch("xa_gq", {r0, ng, d.Tq, d.Tk, d.H, d.D, flags, d.scale, in[0], in[1], in[2], lens, in[3], in[4], in[5], out}, glob(ng), local);
      });
      break;
    case Op::XAttnGradK:  // (q, k, v, lse, dO, rd [, lens]) -> dk
      sliced(krows, d.H, [&](int r0, int ng) {
        dev.launch("xa_gkv", {r0, ng, d.Tq, d.Tk, d.H, d.D, flags, d.scale, 1, in[0], in[1], in[2], lens, in[3], in[4], in[5], out}, glob(ng), local);
      });
      break;
    case Op::XAttnGradV:  // (q, k, lse, dO [, lens]) -> dv; the v / rowdot arguments are placeholders the kernel does not read
      sliced(krows, d.H, [&](int r0, int ng) {
        dev.launch("xa_gkv", {r0, ng, d.Tq, d.Tk, d.H, d.D, flags, d.scale, 0, in[0], in[1], in[1], lens, in[2], in[3], in[3], out}, glob(ng), local);
      });
      break;
    default: throw std::logic_error("xattn: not an xattn op");
  }
}

}  // namespace aic
