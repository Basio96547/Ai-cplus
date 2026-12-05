#include "backends/adreno/vision_launch.h"

#include <stdexcept>

#include "core/vision.h"

namespace aic {

namespace {
constexpr size_t kWG = 128;  // must equal VIS_WG in kernels_vision_src.cpp
size_t up(size_t v, size_t m) { return (v + m - 1) / m * m; }
int I(int64_t v) { return static_cast<int>(v); }
}  // namespace

size_t vision_scratch_floats(const Graph& g, const Node& n) {
  switch (n.op) {
    // (mean, invstd) per channel; the input gradient adds the two dy sums
    case Op::BatchNormInfer: case Op::BatchNormTrain: case Op::BatchNormInferGradX: case Op::BatchNormInferGradGamma:
    case Op::BatchNormTrainGradGamma:
      return 2 * static_cast<size_t>(n.shape.size() == 1 ? n.shape[0] : n.shape[1]);  // the gamma gradients are [C], the rest [N,C,H,W]
    case Op::BatchNormTrainGradX: return 4 * static_cast<size_t>(n.shape[1]);
    // four floats per (sample, group): mean, invstd, sum(dy*gamma), sum(dy*gamma*xhat)
    case Op::GroupNorm: case Op::GroupNormGradX: return 4 * static_cast<size_t>(n.shape[0]) * static_cast<size_t>(n.attr[0]);
    case Op::GroupNormGradGamma: return 4 * static_cast<size_t>(g.node(n.in[0]).shape[0]) * static_cast<size_t>(n.attr[0]);
    default: return 0;
  }
}

void launch_vision(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl::cl_mem>& bufs, cl::cl_mem scratch) {
  const auto in = [&](size_t i) { return bufs[static_cast<size_t>(n.in[i])]; };
  const auto shp = [&](size_t i) -> const std::vector<int64_t>& { return g.node(n.in[i]).shape; };
  const cl::cl_mem out = bufs[static_cast<size_t>(id)];
  const std::vector<int64_t>& os = n.shape;
  // one work-item per element of `count`; one 128-lane workgroup per item of `groups`
  const auto ew = [&](const char* k, size_t count, std::initializer_list<cl::Arg> a) { dev.launch(k, a, {up(count, 64)}, {64}); };
  const auto wg = [&](const char* k, size_t groups, std::initializer_list<cl::Arg> a) { dev.launch(k, a, {groups * kWG}, {kWG}); };
  const auto cnt = [](const std::vector<int64_t>& s) { return static_cast<size_t>(s[0] * s[1] * s[2] * s[3]); };
  const int a0 = n.attr[0], a1 = n.attr[1], a2 = n.attr[2], a3 = n.attr[3], a4 = n.attr[4], a5 = n.attr[5], a6 = n.attr[6], a7 = n.attr[7];
  switch (n.op) {
    // ---- pooling
    case Op::MaxPool2d: {
      const auto& xs = shp(0);
      ew("vis_maxpool_fwd", cnt(os), {I(xs[0] * xs[1]), I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), a0, a1, a2, a3, a4, a5, a6, a7, in(0), out});
      break;
    }
    case Op::MaxPool2dGrad: {  // (x, dy) -> dx
      const auto& ds = shp(1);
      ew("vis_maxpool_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), a0, a1, a2, a3, a4, a5, a6, a7, in(0), in(1), out});
      break;
    }
    case Op::AvgPool2d: {
      const auto& xs = shp(0);
      ew("vis_avgpool_fwd", cnt(os), {I(xs[0] * xs[1]), I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), a0, a1, a2, a3, a4, a5, a6, in(0), out});
      break;
    }
    case Op::AvgPool2dGrad: {
      const auto& ds = shp(0);
      ew("vis_avgpool_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), a0, a1, a2, a3, a4, a5, a6, in(0), out});
      break;
    }
    case Op::AdaptiveAvgPool2d: {
      const auto& xs = shp(0);
      const int NC = I(xs[0] * xs[1]);
      const int64_t bin = ((xs[2] + os[2] - 1) / os[2] + 1) * ((xs[3] + os[3] - 1) / os[3] + 1);  // largest bin area
      if (bin >= static_cast<int64_t>(kWG))
        wg("vis_adapool_wg", static_cast<size_t>(NC) * static_cast<size_t>(os[2] * os[3]), {NC, I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), in(0), out});
      else
        ew("vis_adapool_fwd", cnt(os), {NC, I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), in(0), out});
      break;
    }
    case Op::AdaptiveAvgPool2dGrad: {
      const auto& ds = shp(0);
      ew("vis_adapool_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), in(0), out});
      break;
    }
    // ---- batch norm (scratch: mean / invstd per channel, plus the dy sums for the input gradient)
    case Op::BatchNormInfer: {  // (x, gamma, beta, running_mean, running_var)
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]);
      ew("vis_bn_prep", static_cast<size_t>(C), {C, n.fattr, in(3), in(4), scratch});
      ew("vis_bn_apply", cnt(os), {N, C, HW, in(0), in(1), in(2), scratch, out});
      break;
    }
    case Op::BatchNormInferGradX: {  // (gamma, running_var, dy)
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]);
      ew("vis_bn_prep", static_cast<size_t>(C), {C, n.fattr, in(1), in(1), scratch});  // the mean slot is unused here
      ew("vis_bn_gx_infer", cnt(os), {N, C, HW, in(0), in(2), scratch, out});
      break;
    }
    case Op::BatchNormInferGradGamma: {  // (x, running_mean, running_var, dy)
      const auto& xs = shp(0);
      const int N = I(xs[0]), C = I(xs[1]), HW = I(xs[2] * xs[3]);
      ew("vis_bn_prep", static_cast<size_t>(C), {C, n.fattr, in(1), in(2), scratch});
      wg("vis_bn_ggamma", static_cast<size_t>(C), {N, C, HW, in(0), in(3), scratch, out});
      break;
    }
    case Op::BatchNormTrain: {
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]);
      wg("vis_bn_stats", static_cast<size_t>(C), {N, C, HW, n.fattr, 0, in(0), scratch});
      ew("vis_bn_apply", cnt(os), {N, C, HW, in(0), in(1), in(2), scratch, out});
      break;
    }
    case Op::BatchNormStats: {  // [2,C] = batch mean, unbiased variance
      const auto& xs = shp(0);
      wg("vis_bn_stats", static_cast<size_t>(xs[1]), {I(xs[0]), I(xs[1]), I(xs[2] * xs[3]), 0.0f, 1, in(0), out});
      break;
    }
    case Op::BatchNormTrainGradX: {  // (x, gamma, dy)
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]);
      wg("vis_bn_stats", static_cast<size_t>(C), {N, C, HW, n.fattr, 0, in(0), scratch});
      wg("vis_bn_sums", static_cast<size_t>(C), {N, C, HW, in(0), in(2), scratch});
      ew("vis_bn_gx_train", cnt(os), {N, C, HW, in(0), in(1), in(2), scratch, out});
      break;
    }
    case Op::BatchNormTrainGradGamma: {  // (x, dy)
      const auto& xs = shp(0);
      const int N = I(xs[0]), C = I(xs[1]), HW = I(xs[2] * xs[3]);
      wg("vis_bn_stats", static_cast<size_t>(C), {N, C, HW, n.fattr, 0, in(0), scratch});
      wg("vis_bn_ggamma", static_cast<size_t>(C), {N, C, HW, in(0), in(1), scratch, out});
      break;
    }
    case Op::ChannelSum: {
      const auto& ds = shp(0);
      wg("vis_chan_sum", static_cast<size_t>(ds[1]), {I(ds[0]), I(ds[1]), I(ds[2] * ds[3]), in(0), out});
      break;
    }
    // ---- group norm (scratch: per (sample, group) mean, invstd, dy sums)
    case Op::GroupNorm: {
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]), G = a0;
      wg("vis_gn_stats", static_cast<size_t>(N) * static_cast<size_t>(G), {N, C, HW, G, n.fattr, in(0), scratch});
      ew("vis_gn_apply", cnt(os), {N, C, HW, G, in(0), in(1), in(2), scratch, out});
      break;
    }
    case Op::GroupNormGradX: {  // (x, gamma, dy)
      const int N = I(os[0]), C = I(os[1]), HW = I(os[2] * os[3]), G = a0;
      wg("vis_gn_stats", static_cast<size_t>(N) * static_cast<size_t>(G), {N, C, HW, G, n.fattr, in(0), scratch});
      wg("vis_gn_sums", static_cast<size_t>(N) * static_cast<size_t>(G), {N, C, HW, G, in(0), in(1), in(2), scratch});
      ew("vis_gn_gx", cnt(os), {N, C, HW, G, in(0), in(1), in(2), scratch, out});
      break;
    }
    case Op::GroupNormGradGamma: {  // (x, dy)
      const auto& xs = shp(0);
      const int N = I(xs[0]), C = I(xs[1]), HW = I(xs[2] * xs[3]), G = a0;
      wg("vis_gn_stats", static_cast<size_t>(N) * static_cast<size_t>(G), {N, C, HW, G, n.fattr, in(0), scratch});
      wg("vis_gn_ggamma", static_cast<size_t>(C), {N, C, HW, G, in(0), in(1), scratch, out});
      break;
    }
    // ---- resampling and layout
    case Op::UpsampleNearest2d: {
      const auto& xs = shp(0);
      ew("vis_up_nearest_fwd", cnt(os), {I(xs[0] * xs[1]), I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), vision::i2f(a0), vision::i2f(a1), in(0), out});
      break;
    }
    case Op::UpsampleNearest2dGrad: {
      const auto& ds = shp(0);
      ew("vis_up_nearest_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), vision::i2f(a0), vision::i2f(a1), in(0), out});
      break;
    }
    case Op::UpsampleBilinear2d: {
      const auto& xs = shp(0);
      ew("vis_up_bilinear_fwd", cnt(os), {I(xs[0] * xs[1]), I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), a0, vision::i2f(a1), vision::i2f(a2), in(0), out});
      break;
    }
    case Op::UpsampleBilinear2dGrad: {
      const auto& ds = shp(0);
      ew("vis_up_bilinear_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), a0, vision::i2f(a1), vision::i2f(a2), in(0), out});
      break;
    }
    case Op::PixelShuffle:  // out [N, C, H*r, W*r], in [N, C*r*r, H, W]
      ew("vis_pixel_shuffle", cnt(os), {I(os[0]), I(os[1]), I(shp(0)[2]), I(shp(0)[3]), a0, in(0), out});
      break;
    case Op::PixelUnshuffle:  // out [N, C*r*r, OH, OW], in [N, C, OH*r, OW*r]
      ew("vis_pixel_unshuffle", cnt(os), {I(os[0]), I(shp(0)[1]), I(os[2]), I(os[3]), a0, in(0), out});
      break;
    case Op::Pad2d: {
      const auto& xs = shp(0);
      ew("vis_pad_fwd", cnt(os), {I(xs[0] * xs[1]), I(xs[2]), I(xs[3]), I(os[2]), I(os[3]), a0, a2, a4, n.fattr, in(0), out});
      break;
    }
    case Op::Pad2dGrad: {
      const auto& ds = shp(0);
      ew("vis_pad_bwd", cnt(os), {I(os[0] * os[1]), I(os[2]), I(os[3]), I(ds[2]), I(ds[3]), a0, a1, a2, a3, a4, in(0), out});
      break;
    }
    default: throw std::logic_error("launch_vision: not a vision op");
  }
}

}  // namespace aic
