// Graph builders of the vision family: shape inference and validation (every violation is a readable
// std::invalid_argument, like the rest of the graph API). Layout is NCHW, semantics are PyTorch's.
//
//  - Pooling: maxpool2d / avgpool2d with kernel, stride, padding, dilation (max only) and ceil_mode; adaptive and
//    global average pooling use PyTorch's bin boundaries. 1-D helpers reshape [N,C,L] to [N,C,1,L].
//  - Normalisation: batchnorm2d (frozen running statistics), batchnorm2d_train (batch statistics) and groupnorm.
//  - Resampling / layout: nearest and bilinear upsampling, pixel (un)shuffle, constant / reflect / replicate padding.
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/graph.h"
#include "core/tensor.h"
#include "core/vision.h"

namespace aic {

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::invalid_argument(msg);
}

std::string dims(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

// The kernels index with 32-bit ints on the device: every tensor of a vision op stays below 2^31 elements and
// every spatial side (and window extent) below 2^24, so products like oy * stride never overflow.
constexpr int64_t kMaxSide = int64_t{1} << 24;

void check_size(const std::vector<int64_t>& s, const char* op) {
  int64_t n = 1;
  for (size_t i = 0; i < s.size(); ++i) {
    const int64_t d = s[i];
    require(d >= 1, std::string(op) + ": empty or oversized shape " + dims(s));
    require(d <= std::numeric_limits<int>::max() && n <= std::numeric_limits<int>::max() / d, std::string(op) + ": tensor " + dims(s) + " is too large");
    require(s.size() != 4 || i < 2 || d <= kMaxSide, std::string(op) + ": spatial size of " + dims(s) + " is too large (limit 2^24)");
    n *= d;
  }
}

void check_window(int k, int s, int p, int d, const char* op) {
  require(k >= 1, std::string(op) + ": kernel size must be >= 1");
  require(s >= 1, std::string(op) + ": stride must be >= 1");
  require(d >= 1, std::string(op) + ": dilation must be >= 1");
  require(p >= 0, std::string(op) + ": padding must be >= 0");
  require(p <= k / 2, std::string(op) + ": padding must be at most half of the kernel size (like PyTorch)");
  require(static_cast<int64_t>(k - 1) * d + 1 <= kMaxSide && s <= kMaxSide, std::string(op) + ": kernel / stride / dilation too large (limit 2^24)");
}


const std::vector<int64_t>& nchw(const Graph& g, int x, const char* op) {
  const auto& s = g.node(x).shape;
  require(s.size() == 4, std::string(op) + ": input must be rank 4 [N,C,H,W], got " + dims(s));
  check_size(s, op);
  return s;
}

void check_channel_vec(const Graph& g, int v, int64_t C, const char* op, const char* what) {
  require(g.node(v).shape == std::vector<int64_t>{C}, std::string(op) + ": " + what + " must have shape [" + std::to_string(C) + "], got " + dims(g.node(v).shape));
}

void check_eps(float eps, const char* op) {
  require(std::isfinite(eps) && eps >= 0.0f, std::string(op) + ": eps must be finite and >= 0");
}

}  // namespace

// ---- pooling ----------------------------------------------------------------------------------------------

int Graph::maxpool2d(int x, int kh, int kw, int sh, int sw, int ph, int pw, int dh, int dw, bool ceil_mode) {
  const auto s = nchw(*this, x, "maxpool2d");
  check_window(kh, sh, ph, dh, "maxpool2d");
  check_window(kw, sw, pw, dw, "maxpool2d");
  const int64_t oh = vision::pool_out_size(s[2], kh, sh, ph, dh, ceil_mode), ow = vision::pool_out_size(s[3], kw, sw, pw, dw, ceil_mode);
  require(oh >= 1 && ow >= 1, "maxpool2d: kernel " + std::to_string(kh) + "x" + std::to_string(kw) + " (dilation " + std::to_string(dh) + "x" + std::to_string(dw) + ") is larger than the padded input " + dims(s));
  // With a large dilation a window can miss the input entirely (all its taps in the padding). PyTorch reads out of
  // bounds there; here it is an error, so a max pool output is always a real input value.
  const auto has_taps = [](int64_t out, int64_t in, int k, int s, int p, int d) {
    for (int64_t o = 0; o < out; ++o) {
      const int64_t start = o * s - p, k0 = start >= 0 ? 0 : (-start + d - 1) / d;
      if (k0 >= k || start + k0 * d >= in) return false;
    }
    return true;
  };
  require(has_taps(oh, s[2], kh, sh, ph, dh) && has_taps(ow, s[3], kw, sw, pw, dw),
          "maxpool2d: a pooling window would lie entirely in the padding (dilation " + std::to_string(dh) + "x" + std::to_string(dw) + " too large for the input " + dims(s) + ")");
  const std::vector<int64_t> out{s[0], s[1], oh, ow};
  check_size(out, "maxpool2d");
  return add_node(Op::MaxPool2d, {x}, out, {kh, kw, sh, sw, ph, pw, dh, dw}, ceil_mode ? 1.0f : 0.0f);
}

int Graph::maxpool2d(int x, int k, int stride, int pad, int dil, bool ceil_mode) {
  return maxpool2d(x, k, k, stride, stride, pad, pad, dil, dil, ceil_mode);
}

int Graph::avgpool2d(int x, int kh, int kw, int sh, int sw, int ph, int pw, bool count_include_pad, bool ceil_mode) {
  const auto s = nchw(*this, x, "avgpool2d");
  check_window(kh, sh, ph, 1, "avgpool2d");
  check_window(kw, sw, pw, 1, "avgpool2d");
  const int64_t oh = vision::pool_out_size(s[2], kh, sh, ph, 1, ceil_mode), ow = vision::pool_out_size(s[3], kw, sw, pw, 1, ceil_mode);
  require(oh >= 1 && ow >= 1, "avgpool2d: kernel " + std::to_string(kh) + "x" + std::to_string(kw) + " is larger than the padded input " + dims(s));
  const std::vector<int64_t> out{s[0], s[1], oh, ow};
  check_size(out, "avgpool2d");
  return add_node(Op::AvgPool2d, {x}, out, {kh, kw, sh, sw, ph, pw, count_include_pad ? 1 : 0}, ceil_mode ? 1.0f : 0.0f);
}

int Graph::avgpool2d(int x, int k, int stride, int pad, bool count_include_pad, bool ceil_mode) {
  return avgpool2d(x, k, k, stride, stride, pad, pad, count_include_pad, ceil_mode);
}

int Graph::adaptive_avg_pool2d(int x, int out_h, int out_w) {
  const auto s = nchw(*this, x, "adaptive_avg_pool2d");
  require(out_h >= 1 && out_w >= 1, "adaptive_avg_pool2d: output size must be >= 1");
  const std::vector<int64_t> out{s[0], s[1], out_h, out_w};
  check_size(out, "adaptive_avg_pool2d");
  return add_node(Op::AdaptiveAvgPool2d, {x}, out);
}

int Graph::global_avg_pool(int x) { return adaptive_avg_pool2d(x, 1, 1); }

namespace {
// [N,C,L] -> [N,C,1,L] (helpers for the 1-D variants; the data is not moved, only the shape changes)
std::vector<int64_t> as_2d(const Graph& g, int x, const char* op) {
  const auto& s = g.node(x).shape;
  require(s.size() == 3, std::string(op) + ": input must be rank 3 [N,C,L], got " + dims(s));
  return {s[0], s[1], 1, s[2]};
}
}  // namespace

int Graph::maxpool1d(int x, int k, int stride, int pad, int dil, bool ceil_mode) {
  const int y = maxpool2d(reshape(x, as_2d(*this, x, "maxpool1d")), 1, k, 1, stride, 0, pad, 1, dil, ceil_mode);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

int Graph::avgpool1d(int x, int k, int stride, int pad, bool count_include_pad, bool ceil_mode) {
  const int y = avgpool2d(reshape(x, as_2d(*this, x, "avgpool1d")), 1, k, 1, stride, 0, pad, count_include_pad, ceil_mode);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

int Graph::adaptive_avg_pool1d(int x, int out_l) {
  const int y = adaptive_avg_pool2d(reshape(x, as_2d(*this, x, "adaptive_avg_pool1d")), 1, out_l);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

// ---- normalisation ----------------------------------------------------------------------------------------

int Graph::batchnorm2d(int x, int gamma, int beta, int running_mean, int running_var, float eps) {
  const auto s = nchw(*this, x, "batchnorm2d");
  check_channel_vec(*this, gamma, s[1], "batchnorm2d", "gamma");
  check_channel_vec(*this, beta, s[1], "batchnorm2d", "beta");
  check_channel_vec(*this, running_mean, s[1], "batchnorm2d", "running_mean");
  check_channel_vec(*this, running_var, s[1], "batchnorm2d", "running_var");
  check_eps(eps, "batchnorm2d");
  check_size(s, "batchnorm2d");
  return add_node(Op::BatchNormInfer, {x, gamma, beta, running_mean, running_var}, s, {}, eps);
}

int Graph::batchnorm2d_train(int x, int gamma, int beta, float eps, int* stats) {
  const auto s = nchw(*this, x, "batchnorm2d_train");
  check_channel_vec(*this, gamma, s[1], "batchnorm2d_train", "gamma");
  check_channel_vec(*this, beta, s[1], "batchnorm2d_train", "beta");
  check_eps(eps, "batchnorm2d_train");
  check_size(s, "batchnorm2d_train");
  // PyTorch raises "Expected more than 1 value per channel when training": the unbiased variance would divide by
  // zero. The shapes are static here, so the error comes at graph build time.
  require(s[0] * s[2] * s[3] > 1, "batchnorm2d_train: needs more than one value per channel (N*H*W == 1), like PyTorch; use the frozen-statistics batchnorm2d for batch 1 with 1x1 maps");
  const int y = add_node(Op::BatchNormTrain, {x, gamma, beta}, s, {}, eps);
  if (stats) *stats = add_node(Op::BatchNormStats, {x}, {2, s[1]});
  return y;
}

int Graph::groupnorm(int x, int gamma, int beta, int groups, float eps) {
  const auto s = nchw(*this, x, "groupnorm");
  require(groups >= 1 && s[1] % groups == 0, "groupnorm: channels " + std::to_string(s[1]) + " are not divisible by groups " + std::to_string(groups));
  check_channel_vec(*this, gamma, s[1], "groupnorm", "gamma");
  check_channel_vec(*this, beta, s[1], "groupnorm", "beta");
  check_eps(eps, "groupnorm");
  check_size(s, "groupnorm");
  return add_node(Op::GroupNorm, {x, gamma, beta}, s, {groups}, eps);
}

// ---- resampling and layout --------------------------------------------------------------------------------

int Graph::upsample_nearest2d(int x, int out_h, int out_w) {
  const auto s = nchw(*this, x, "upsample_nearest2d");
  require(out_h >= 1 && out_w >= 1, "upsample_nearest2d: output size must be >= 1");
  const std::vector<int64_t> out{s[0], s[1], out_h, out_w};
  check_size(out, "upsample_nearest2d");
  return add_node(Op::UpsampleNearest2d, {x}, out, {vision::f2i(vision::nearest_scale(s[2], out_h, 0)), vision::f2i(vision::nearest_scale(s[3], out_w, 0))});
}

int Graph::upsample_nearest2d_scale(int x, double scale_h, double scale_w) {
  const auto s = nchw(*this, x, "upsample_nearest2d_scale");
  require(std::isfinite(scale_h) && std::isfinite(scale_w) && scale_h > 0 && scale_w > 0, "upsample_nearest2d_scale: scale factors must be positive");
  const double fh = std::floor(static_cast<double>(s[2]) * scale_h), fw = std::floor(static_cast<double>(s[3]) * scale_w);
  require(fh >= 1 && fw >= 1 && fh <= std::numeric_limits<int>::max() && fw <= std::numeric_limits<int>::max(), "upsample_nearest2d_scale: output size would be empty or too large");
  const std::vector<int64_t> out{s[0], s[1], static_cast<int64_t>(fh), static_cast<int64_t>(fw)};
  check_size(out, "upsample_nearest2d_scale");
  return add_node(Op::UpsampleNearest2d, {x}, out, {vision::f2i(vision::nearest_scale(s[2], out[2], scale_h)), vision::f2i(vision::nearest_scale(s[3], out[3], scale_w))});
}

int Graph::upsample_bilinear2d(int x, int out_h, int out_w, bool align_corners) {
  const auto s = nchw(*this, x, "upsample_bilinear2d");
  require(out_h >= 1 && out_w >= 1, "upsample_bilinear2d: output size must be >= 1");
  const std::vector<int64_t> out{s[0], s[1], out_h, out_w};
  check_size(out, "upsample_bilinear2d");
  return add_node(Op::UpsampleBilinear2d, {x}, out,
                  {align_corners ? 1 : 0, vision::f2i(vision::bilinear_scale(s[2], out_h, align_corners, 0)), vision::f2i(vision::bilinear_scale(s[3], out_w, align_corners, 0))});
}

int Graph::upsample_bilinear2d_scale(int x, double scale_h, double scale_w, bool align_corners) {
  const auto s = nchw(*this, x, "upsample_bilinear2d_scale");
  require(std::isfinite(scale_h) && std::isfinite(scale_w) && scale_h > 0 && scale_w > 0, "upsample_bilinear2d_scale: scale factors must be positive");
  const double fh = std::floor(static_cast<double>(s[2]) * scale_h), fw = std::floor(static_cast<double>(s[3]) * scale_w);
  require(fh >= 1 && fw >= 1 && fh <= std::numeric_limits<int>::max() && fw <= std::numeric_limits<int>::max(), "upsample_bilinear2d_scale: output size would be empty or too large");
  const std::vector<int64_t> out{s[0], s[1], static_cast<int64_t>(fh), static_cast<int64_t>(fw)};
  check_size(out, "upsample_bilinear2d_scale");
  return add_node(Op::UpsampleBilinear2d, {x}, out,
                  {align_corners ? 1 : 0, vision::f2i(vision::bilinear_scale(s[2], out[2], align_corners, scale_h)), vision::f2i(vision::bilinear_scale(s[3], out[3], align_corners, scale_w))});
}

int Graph::upsample_nearest1d(int x, int out_l) {
  const int y = upsample_nearest2d(reshape(x, as_2d(*this, x, "upsample_nearest1d")), 1, out_l);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

int Graph::upsample_linear1d(int x, int out_l, bool align_corners) {
  const int y = upsample_bilinear2d(reshape(x, as_2d(*this, x, "upsample_linear1d")), 1, out_l, align_corners);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

int Graph::pixel_shuffle(int x, int r) {
  const auto s = nchw(*this, x, "pixel_shuffle");
  require(r >= 1 && r <= 46340, "pixel_shuffle: upscale factor must be in [1, 46340]");
  require(s[1] % (static_cast<int64_t>(r) * r) == 0, "pixel_shuffle: channels " + std::to_string(s[1]) + " are not divisible by r*r = " + std::to_string(static_cast<int64_t>(r) * r));
  const std::vector<int64_t> out{s[0], s[1] / (static_cast<int64_t>(r) * r), s[2] * r, s[3] * r};
  check_size(out, "pixel_shuffle");
  return add_node(Op::PixelShuffle, {x}, out, {r});
}

int Graph::pixel_unshuffle(int x, int r) {
  const auto s = nchw(*this, x, "pixel_unshuffle");
  require(r >= 1 && r <= 46340, "pixel_unshuffle: downscale factor must be in [1, 46340]");
  require(s[2] % r == 0 && s[3] % r == 0, "pixel_unshuffle: height and width of " + dims(s) + " must be divisible by r = " + std::to_string(r));
  const std::vector<int64_t> out{s[0], s[1] * r * r, s[2] / r, s[3] / r};
  check_size(out, "pixel_unshuffle");
  return add_node(Op::PixelUnshuffle, {x}, out, {r});
}

int Graph::pad2d(int x, int left, int right, int top, int bottom, PadMode mode, float value) {
  const auto s = nchw(*this, x, "pad2d");
  require(mode == PadMode::Constant || mode == PadMode::Reflect || mode == PadMode::Replicate, "pad2d: unknown padding mode");
  if (mode != PadMode::Constant) {
    require(left >= 0 && right >= 0 && top >= 0 && bottom >= 0, "pad2d: reflect/replicate padding must be >= 0 (negative padding is constant mode only)");
  }
  if (mode == PadMode::Reflect)  // PyTorch: "Padding size should be less than the corresponding input dimension"
    require(left < s[3] && right < s[3] && top < s[2] && bottom < s[2], "pad2d: reflect padding must be smaller than the input size, got pads (" + std::to_string(left) + "," + std::to_string(right) + "," + std::to_string(top) + "," + std::to_string(bottom) + ") for " + dims(s));
  const int64_t oh = s[2] + static_cast<int64_t>(top) + bottom, ow = s[3] + static_cast<int64_t>(left) + right;
  require(oh >= 1 && ow >= 1, "pad2d: output would be empty (padding " + std::to_string(left) + "," + std::to_string(right) + "," + std::to_string(top) + "," + std::to_string(bottom) + " on " + dims(s) + ")");
  const std::vector<int64_t> out{s[0], s[1], oh, ow};
  check_size(out, "pad2d");
  return add_node(Op::Pad2d, {x}, out, {left, right, top, bottom, static_cast<int>(mode)}, value);
}

int Graph::pad1d(int x, int left, int right, PadMode mode, float value) {
  const int y = pad2d(reshape(x, as_2d(*this, x, "pad1d")), left, right, 0, 0, mode, value);
  const auto& s = node(y).shape;
  return reshape(y, {s[0], s[1], s[3]});
}

}  // namespace aic
