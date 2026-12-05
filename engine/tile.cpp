// aic:cpu-only
#include "engine/tile.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace aic::engine {

namespace {

void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

// Origins of the tiles along one axis of length L (the padded length): step through the image by `step`, the last tile is pushed
// back to end exactly at L (L - T is a multiple of align by construction of the padding).
std::vector<int> origins(int L, int T, int step, int align) {
  std::vector<int> o;
  for (int x = 0;; x += step) {
    if (x + T >= L) { o.push_back(L - T); break; }
    o.push_back(x);
  }
  (void)align;
  return o;
}

int padded_length(int n, int T, int align) {
  if (n <= T) return T;
  const int extra = n - T;
  return T + (extra + align - 1) / align * align;
}

int reflect_index(int i, int n) {  // mirror around the edge pixels, edge not repeated; period 2(n-1)
  if (n == 1) return 0;
  const int period = 2 * (n - 1);
  i %= period;
  if (i < 0) i += period;
  return i < n ? i : period - i;
}

}  // namespace

TilePlan make_tile_plan(int height, int width, const TileConfig& c, size_t max_tiles) {
  need(height >= 1 && width >= 1, "tiling: the image is empty");
  need(c.tile_h >= 1 && c.tile_w >= 1 && c.scale >= 1 && c.align >= 1 && c.margin >= 0 && c.overlap >= 0, "tiling: tile size, scale and align must be >= 1, margin and overlap >= 0");
  need(c.tile_h % c.align == 0 && c.tile_w % c.align == 0, "tiling: the tile size " + std::to_string(c.tile_h) + "x" + std::to_string(c.tile_w) + " must be a multiple of " + std::to_string(c.align));
  TilePlan p;
  p.cfg = c;
  p.in_h = height; p.in_w = width;
  p.pad_h = padded_length(height, c.tile_h, c.align);
  p.pad_w = padded_length(width, c.tile_w, c.align);
  auto axis = [&](int L, int T) {
    if (L == T) return std::vector<int>{0};
    const int core = T - 2 * c.margin;
    need(core >= 1, "tiling: the margin " + std::to_string(c.margin) + " leaves nothing of a " + std::to_string(T) + " pixel tile (use bigger tiles or a smaller margin)");
    int step = core - std::min(c.overlap, core - 1);
    step = std::max(c.align, step / c.align * c.align);
    return origins(L, T, step, c.align);
  };
  p.xs = axis(p.pad_w, c.tile_w);
  p.ys = axis(p.pad_h, c.tile_h);
  need(p.tiles() <= max_tiles, "tiling: " + std::to_string(p.tiles()) + " tiles would be needed for a " + std::to_string(width) + "x" + std::to_string(height) + " image; raise the tile size");
  return p;
}

Tensor tile_pad(const Tensor& image, const TilePlan& plan) {
  need(image.rank() == 3, "tiling: the image must be [C,H,W]");
  const int C = static_cast<int>(image.dim(0)), H = static_cast<int>(image.dim(1)), W = static_cast<int>(image.dim(2));
  need(H == plan.in_h && W == plan.in_w, "tiling: the image does not have the size the plan was made for");
  Tensor out({C, plan.pad_h, plan.pad_w});
  for (int c = 0; c < C; ++c) {
    for (int y = 0; y < plan.pad_h; ++y) {
      const float* src = image.data() + (static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(y < H ? y : reflect_index(y, H))) * static_cast<size_t>(W);
      float* dst = out.data() + (static_cast<size_t>(c) * static_cast<size_t>(plan.pad_h) + static_cast<size_t>(y)) * static_cast<size_t>(plan.pad_w);
      for (int x = 0; x < plan.pad_w; ++x) dst[x] = src[x < W ? x : reflect_index(x, W)];
    }
  }
  return out;
}

namespace {

// Weight of position p (output pixels) of a tile along one axis: 0 outside the kept region, 1 inside, linear ramps of width
// `ramp` inside the kept region at the edges that are interior tile edges.
struct Axis {
  int keep_lo, keep_hi;   // kept interval [lo, hi) in output pixels (tile local)
  int ramp_lo, ramp_hi;   // ramp widths (0 at an image edge)
  float weight(int p) const {
    if (p < keep_lo || p >= keep_hi) return 0.0f;
    float w = 1.0f;
    if (ramp_lo > 0) w = std::min(w, (static_cast<float>(p - keep_lo) + 0.5f) / static_cast<float>(ramp_lo));
    if (ramp_hi > 0) w = std::min(w, (static_cast<float>(keep_hi - 1 - p) + 0.5f) / static_cast<float>(ramp_hi));
    return w;
  }
};

Axis make_axis(int origin, int T, int L, int margin, int overlap, int scale) {
  Axis a;
  const bool first = origin == 0, last = origin + T == L;
  a.keep_lo = first ? 0 : margin * scale;
  a.keep_hi = last ? T * scale : (T - margin) * scale;
  // the ramp is at most as wide as the kept interval allows, never zero at an interior edge
  const int room = a.keep_hi - a.keep_lo;
  const int r = std::max(1, std::min(overlap * scale, room));
  a.ramp_lo = first ? 0 : r;
  a.ramp_hi = last ? 0 : r;
  return a;
}

}  // namespace

Tensor tile_run(const Tensor& padded, const TilePlan& plan, int out_channels, const TileFn& fn) {
  need(padded.rank() == 3 && padded.dim(1) == plan.pad_h && padded.dim(2) == plan.pad_w, "tiling: the padded image does not match the plan");
  need(out_channels >= 1 && out_channels <= 4096, "tiling: bad output channel count");
  const TileConfig& c = plan.cfg;
  const int C = static_cast<int>(padded.dim(0)), s = c.scale;
  const int th = c.tile_h, tw = c.tile_w, oh = th * s, ow = tw * s, PH = plan.pad_h * s, PW = plan.pad_w * s;
  need(static_cast<double>(out_channels) * PH * PW < 2e9, "tiling: the output image would be too large");
  Tensor acc({out_channels, PH, PW}, 0.0f);
  std::vector<float> wsum(static_cast<size_t>(PH) * static_cast<size_t>(PW), 0.0f);
  Tensor in({C, th, tw});
  Tensor out({out_channels, oh, ow});
  std::vector<float> wx(static_cast<size_t>(ow)), wy(static_cast<size_t>(oh));
  for (int y0 : plan.ys) {
    const Axis ay = make_axis(y0, th, plan.pad_h, c.margin, c.overlap, s);
    for (int x0 : plan.xs) {
      const Axis ax = make_axis(x0, tw, plan.pad_w, c.margin, c.overlap, s);
      for (int ch = 0; ch < C; ++ch) {
        for (int y = 0; y < th; ++y) {
          const float* src = padded.data() + (static_cast<size_t>(ch) * static_cast<size_t>(plan.pad_h) + static_cast<size_t>(y0 + y)) * static_cast<size_t>(plan.pad_w) + static_cast<size_t>(x0);
          std::copy(src, src + tw, in.data() + (static_cast<size_t>(ch) * static_cast<size_t>(th) + static_cast<size_t>(y)) * static_cast<size_t>(tw));
        }
      }
      fn(TileRect{x0, y0}, in.data(), out.data());
      for (int i = 0; i < ow; ++i) wx[static_cast<size_t>(i)] = ax.weight(i);
      for (int i = 0; i < oh; ++i) wy[static_cast<size_t>(i)] = ay.weight(i);
      for (int y = ay.keep_lo; y < ay.keep_hi; ++y) {
        const float wyv = wy[static_cast<size_t>(y)];
        const size_t row = static_cast<size_t>(y0 * s + y) * static_cast<size_t>(PW) + static_cast<size_t>(x0 * s);
        for (int x = ax.keep_lo; x < ax.keep_hi; ++x) {
          const float w = wyv * wx[static_cast<size_t>(x)];
          wsum[row + static_cast<size_t>(x)] += w;
          for (int ch = 0; ch < out_channels; ++ch) {
            acc[(static_cast<size_t>(ch) * static_cast<size_t>(PH) * static_cast<size_t>(PW)) + row + static_cast<size_t>(x)] +=
                w * out[(static_cast<size_t>(ch) * static_cast<size_t>(oh) + static_cast<size_t>(y)) * static_cast<size_t>(ow) + static_cast<size_t>(x)];
          }
        }
      }
    }
  }
  for (size_t i = 0; i < wsum.size(); ++i) {
    need(wsum[i] > 0.0f, "tiling: internal error, a pixel is covered by no tile");
    const float inv = 1.0f / wsum[i];
    for (int ch = 0; ch < out_channels; ++ch) acc[static_cast<size_t>(ch) * wsum.size() + i] *= inv;
  }
  return acc;
}

Tensor tile_crop(const Tensor& out, const TilePlan& plan) {
  const int s = plan.cfg.scale, H = plan.in_h * s, W = plan.in_w * s;
  need(out.rank() == 3 && out.dim(1) == plan.pad_h * s && out.dim(2) == plan.pad_w * s, "tiling: the output does not match the plan");
  const int C = static_cast<int>(out.dim(0));
  Tensor r({C, H, W});
  for (int c = 0; c < C; ++c) {
    for (int y = 0; y < H; ++y) {
      const float* src = out.data() + (static_cast<size_t>(c) * static_cast<size_t>(plan.pad_h * s) + static_cast<size_t>(y)) * static_cast<size_t>(plan.pad_w * s);
      std::copy(src, src + W, r.data() + (static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(y)) * static_cast<size_t>(W));
    }
  }
  return r;
}

Tensor tile_apply(const Tensor& image, const TileConfig& cfg, int out_channels, const TileFn& fn) {
  need(image.rank() == 3, "tiling: the image must be [C,H,W]");
  const TilePlan plan = make_tile_plan(static_cast<int>(image.dim(1)), static_cast<int>(image.dim(2)), cfg);
  return tile_crop(tile_run(tile_pad(image, plan), plan, out_channels, fn), plan);
}

}  // namespace aic::engine
