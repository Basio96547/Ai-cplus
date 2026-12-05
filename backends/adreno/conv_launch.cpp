#include "backends/adreno/conv_launch.h"

#include <stdexcept>
#include <string>

#include "core/conv_geom.h"
#include "core/tensor.h"

namespace aic {

namespace {

size_t up(int64_t v, int64_t m) { return static_cast<size_t>((v + m - 1) / m * m); }
size_t tiles(int64_t v, int64_t m) { return static_cast<size_t>((v + m - 1) / m); }

// The geometry arguments every conv kernel starts with: N, C, H, W, F, OH, OW, KH, KW, sh, sw, pt, pl, dh, dw, G.
#define CV_GEO(d) static_cast<int>((d).N), static_cast<int>((d).C), static_cast<int>((d).H), static_cast<int>((d).W), static_cast<int>((d).F), \
                  static_cast<int>((d).OH), static_cast<int>((d).OW), static_cast<int>((d).KH), static_cast<int>((d).KW), (d).sh, (d).sw, (d).pt, (d).pl, \
                  (d).dh, (d).dw, (d).groups

// Implicit-GEMM launch shared by the forward (rows = Fg, columns = N*OH*OW) and the dx kernels (rows = Cg, columns = N*H*W).
void launch_igemm(cl::Device& dev, const char* base, const ConvGeom& d, int64_t rows, int64_t cols, bool has_bias, cl::cl_mem a, cl::cl_mem w,
                  cl::cl_mem bias, cl::cl_mem out) {
  const bool large = rows > 16;
  const std::string name = std::string(base) + (d.pointwise() ? "1_" : "_") + (large ? "l" : "s");
  dev.launch(name.c_str(), {CV_GEO(d), has_bias ? 1 : 0, a, w, bias, out}, {tiles(cols, 64) * 16, tiles(rows, large ? 64 : 16) * 16, static_cast<size_t>(d.groups)},
             {16, 16, 1});
}

constexpr int kDwWg = 64, kDwPer = 4, kRedWg = 128;

}  // namespace

void launch_conv_node(cl::Device& dev, const Graph& g, int id, const std::vector<cl::cl_mem>& buf, cl::cl_mem scratch) {
  const Node& n = g.node(id);
  auto in = [&](size_t i) { return buf.at(static_cast<size_t>(n.in.at(i))); };
  cl::cl_mem out = buf.at(static_cast<size_t>(id));
  if (n.op == Op::Conv2dExGradB) {
    const auto& s = g.node(n.in[0]).shape;
    dev.launch("cv_gb", {static_cast<int>(s[0]), static_cast<int>(s[1]), static_cast<int>(s[2] * s[3]), in(0), out}, {static_cast<size_t>(s[1]) * kRedWg}, {kRedWg});
    return;
  }
  const ConvGeom d = conv_geom(g, id);
  const bool dw = conv_use_depthwise(d);
  const bool has_bias = n.in.size() > 2;
  switch (n.op) {
    case Op::Conv2dEx:
      if (dw) {
        dev.launch("cv_dw_fwd", {CV_GEO(d), has_bias ? 1 : 0, in(0), in(1), has_bias ? in(2) : in(0), out},
                   {tiles(d.N * d.P(), static_cast<int64_t>(kDwWg) * kDwPer) * kDwWg, static_cast<size_t>(d.F)}, {kDwWg, 1});
      } else {
        launch_igemm(dev, "cv_fwd", d, d.Fg(), d.N * d.P(), has_bias, in(0), in(1), has_bias ? in(2) : in(0), out);
      }
      break;
    case Op::ConvTranspose2d:  // y is the "dx" of the equivalent convolution whose output gradient is x
    case Op::Conv2dExGradX: {
      const bool convT = n.op == Op::ConvTranspose2d;
      cl::cl_mem dy = convT ? in(0) : in(1), w = convT ? in(1) : in(0);
      cl::cl_mem bias = convT && has_bias ? in(2) : dy;
      if (dw) {
        dev.launch("cv_dw_gx", {CV_GEO(d), convT && has_bias ? 1 : 0, dy, w, bias, out},
                   {tiles(d.N * d.H * d.W, static_cast<int64_t>(kDwWg) * kDwPer) * kDwWg, static_cast<size_t>(d.C)}, {kDwWg, 1});
      } else {
        launch_igemm(dev, "cv_gx", d, d.Cg(), d.N * d.H * d.W, convT && has_bias, dy, w, bias, out);
      }
      break;
    }
    case Op::Conv2dExGradW: {
      cl::cl_mem x = in(0), dy = in(1);
      if (dw) {
        dev.launch("cv_dw_gw", {CV_GEO(d), dy, x, out}, {static_cast<size_t>(d.KHW()) * kRedWg, static_cast<size_t>(d.F)}, {kRedWg, 1});
        break;
      }
      const ConvGwPlan plan = conv_gw_plan(d);
      if (plan.splits > 1 && !scratch) throw std::logic_error("conv: Conv2dExGradW needs its planned scratch region");
      const bool large = d.Fg() > 16;
      const std::string name = std::string("cv_gw") + (d.pointwise() ? "1_" : "_") + (large ? "l" : "s");
      const int64_t stride = d.F * d.Kg();
      dev.launch(name.c_str(), {CV_GEO(d), static_cast<int>(plan.chunk), static_cast<int>(plan.splits > 1 ? stride : 0), dy, x, plan.splits > 1 ? scratch : out},
                 {tiles(d.Kg(), 64) * 16, tiles(d.Fg(), large ? 64 : 16) * 16, static_cast<size_t>(d.groups) * plan.splits}, {16, 16, 1});
      if (plan.splits > 1)
        dev.launch("cv_gw_sum", {plan.splits, static_cast<int>(stride), static_cast<int>(stride), scratch, out}, {up(stride, 64)}, {64});
      break;
    }
    default: throw std::logic_error("conv: not a convolution op");
  }
}

}  // namespace aic
