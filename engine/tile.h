#pragma once
// Tiled inference for the fixed-size image graphs of nn/imgnets.h: an image of any size is cut into overlapping tiles of the
// graph's size, every tile goes through the network, and the outputs are blended back together. Host side only (no OpenCL).
//
// How it stays exact. For a fully convolutional net a pixel depends on its neighbours only up to the receptive-field radius R
// (ImgNetConfig::receptive_radius()). Every tile keeps the output of its interior and DISCARDS `margin` >= R pixels at each
// edge that is not an edge of the image: those pixels saw the tile's zero padding instead of their real neighbours. The kept
// regions of neighbouring tiles overlap by `overlap` pixels, and there the two outputs are cross-faded with a linear ramp (the
// weights are normalised per pixel, so any number of overlapping tiles is a convex combination). A tile edge that coincides
// with the image edge is kept as is: the network's own zero padding is then exactly what the untiled run does. Result: tiled ==
// untiled up to float rounding for every image whose size fits the tile grid, whatever the tile size.
//
// Border handling that is NOT exact: an image smaller than a tile (or whose size does not fit the grid of `align`) is padded on
// the right / bottom by mirroring (PIL-style reflect) up to the grid and the output is cropped again, so the last few pixels
// (within R of the edge) see mirrored instead of zero context. Networks with global operations are not tileable exactly:
// GroupNorm U-Nets (statistics over the whole tile), bilinear upsampling with align_corners=true (the interpolation grid depends
// on the tile size). The BatchNorm U-Net with transposed convolution or align_corners=false, FSRCNN, ESPCN, DnCNN are exact.
//
// Tile origins are multiples of `align` (U-Net: 2^levels, so the pooling grid of every tile equals the whole image's).
#include <cstdint>
#include <functional>
#include <vector>

#include "core/tensor.h"

namespace aic::engine {

struct TileConfig {
  int tile_h = 128, tile_w = 128;  // input size of one tile = the size the graph was built for
  int margin = 8;                  // discarded at every interior tile edge: use ImgNetConfig::receptive_radius() for exactness
  int overlap = 16;                // width of the cross-fade between neighbouring tiles (input pixels)
  int scale = 1;                   // output pixels per input pixel (super resolution)
  int align = 1;                   // tile origins are multiples of this
};

struct TileRect { int x0 = 0, y0 = 0; };  // origin of a tile in the padded input

struct TilePlan {
  TileConfig cfg;
  int in_h = 0, in_w = 0;          // the image
  int pad_h = 0, pad_w = 0;        // the image after padding to the tile grid (>= tile size, aligned)
  std::vector<int> xs, ys;         // tile origins along each axis (padded input coordinates)
  size_t tiles() const { return xs.size() * ys.size(); }
};

// Throws std::runtime_error for impossible settings (margin so large that nothing is kept, tile not a multiple of align, ...)
// or an image that would need more than `max_tiles` tiles.
TilePlan make_tile_plan(int height, int width, const TileConfig& cfg, size_t max_tiles = 1u << 20);

// image [C,H,W] -> [C,pad_h,pad_w] (reflect on the right / bottom, replicate where the image is a single pixel wide)
Tensor tile_pad(const Tensor& image, const TilePlan& plan);

// fn(job, in, out): `in` is the tile [C,tile_h,tile_w] (CHW, contiguous), `out` receives [Co,tile_h*scale,tile_w*scale]. job.x0 / y0
// locate the tile in the PADDED input (a caller with a second input, like the bicubic base image of a residual SR net, crops it
// at x0*scale, y0*scale of its own padded copy). Returns the blended [Co,pad_h*scale,pad_w*scale].
using TileFn = std::function<void(const TileRect& job, const float* in, float* out)>;
Tensor tile_run(const Tensor& padded, const TilePlan& plan, int out_channels, const TileFn& fn);

// [Co,pad_h*scale,pad_w*scale] -> [Co,H*scale,W*scale]
Tensor tile_crop(const Tensor& out, const TilePlan& plan);

// pad + run + crop
Tensor tile_apply(const Tensor& image, const TileConfig& cfg, int out_channels, const TileFn& fn);

}  // namespace aic::engine
