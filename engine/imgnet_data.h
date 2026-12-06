#pragma once
// Data side of the image-to-image trainers (engine/imgnet_train.h): image folders, a built-in synthetic generator, the pair
// builders (bicubic-downscaled LR / HR for super resolution, seeded Gaussian noise for denoising, joint crops of photo and mask
// for segmentation) and the metrics (PSNR, mean IoU). Host side only, no OpenCL, no Python.
//
// Conventions
//   * Images are 8-bit interleaved (io::Image). A dataset is converted ONCE to the channel count of the network (1 = luma by
//     Pillow's convert("L") integer formula, 3 = RGB) and optionally downscaled so that the longer side is <= max_side
//     (Pillow-exact area-friendly bicubic), so a folder of 12-megapixel photos does not fill the phone's RAM; loading also
//     stops at max_bytes.
//   * Super resolution: the HR patch is a random crop of (patch*scale)^2 pixels, the LR patch is its bicubic downscale with
//     io::resize(Filter::Bicubic) (bit-exact with Pillow, the usual DIV2K / Set5 protocol), both divided by 255. Flips and
//     90-degree rotations are applied to the HR crop before the downscale.
//   * Denoising: x = clean + N(0, sigma/255) with sigma drawn per sample from [sigma, sigma_max] (DnCNN-B style blind training
//     when sigma_max > sigma). Not clipped and not quantised (the usual protocol).
//   * Segmentation: masks are PNGs whose pixel value is the class id (palette or gray, io/png_indexed.h); 255 and every id
//     >= classes are "void" and ignored by the loss (CE: label 255; BCE: -1 in every channel of the one-hot target). A net with
//     classes == 1 (one logit, BCE) is binary: mask ids 0 (background) and 1 (foreground), the logit is the foreground
//     indicator, everything else is void. Photo and mask are cropped and flipped / rotated together.
//   * Masks are looked up by file stem: images/a.jpg <-> masks/a.png (or the same folder with `_mask`, `_label` / `-mask` suffix).
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.h"
#include "io/image.h"
#include "nn/imgnets.h"

namespace aic::engine {

// Small deterministic generator (xorshift64*), identical on every platform.
struct ImgRng {
  uint64_t s;
  explicit ImgRng(uint64_t seed = 1) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) { if (!s) s = 1; next(); next(); }
  uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
  double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
  int below(int n) { return n <= 1 ? 0 : static_cast<int>(next() % static_cast<uint64_t>(n)); }
  double normal();
};

struct ImgDataset {
  std::vector<io::Image> images;                 // all with the same channel count
  std::vector<std::vector<uint8_t>> masks;       // per image, width*height class ids (segmentation only)
  std::vector<std::string> names;
  bool has_masks = false;
  int max_class = -1;                            // largest class id of the masks, void (255) excluded
  size_t skipped = 0;                            // files that could not be read / had no mask
  std::vector<std::string> notes;                // one line per problem (never more than 20)
};

struct LoadOptions {
  int channels = 1;                  // 1: luma, 3: RGB
  int max_side = 1024;               // longer side after loading (0 = keep)
  size_t max_bytes = size_t{1} << 30;
  size_t max_images = 100000;
  bool masks = false;
  std::string mask_dir;              // empty: <dir>/masks if it exists, else next to the images
  std::string image_subdir = "images";  // <dir>/images if it exists
};

// Reads png / jpg / jpeg / bmp / ppm / pgm / pnm files of `dir` in name order. Files that fail to decode are skipped and noted;
// throws std::runtime_error when the folder does not exist or no usable image remains.
ImgDataset load_image_folder(const std::string& dir, const LoadOptions& opt);

struct SyntheticSpec {
  int count = 48, size = 128, classes = 4;
  uint64_t seed = 1;
  bool masks = false;
  int channels = 1;
};
// Shapes with sharp edges (ellipses, rectangles, triangles, lines), stripe / checker / sine textures, smooth gradients and
// noise texture; with masks the class of every shape is its mask value (0 = background, 1..classes-1 = shape families with
// their own colour and texture statistics, so that the segmentation is learnable but not trivial).
ImgDataset make_synthetic(const SyntheticSpec& spec);

io::Image to_channels(const io::Image& img, int channels);      // RGBA composited on white, RGB -> luma, gray -> RGB
io::Image limit_side(const io::Image& img, int max_side);       // longer side <= max_side, Pillow bicubic (or area for big reductions)
// flip (mirror columns) and k quarter turns, in that order
io::Image transform_image(const io::Image& img, bool flip, int quarter_turns);
std::vector<uint8_t> transform_plane(const std::vector<uint8_t>& p, int w, int h, bool flip, int quarter_turns);

// ---- batches --------------------------------------------------------------------------------------------------------------------
// Each fills the tensors of one graph batch (shapes from `cfg`) with patches of `pool` (indices into ds.images) drawn with `rng`.
// augment = random flips / quarter turns. Returns nothing; throws std::runtime_error when an image is smaller than the patch.
struct SrBatch { Tensor lr, hr, base; };
SrBatch make_sr_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment);
struct DenoiseBatch { Tensor noisy, clean; };
DenoiseBatch make_denoise_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment, double sigma, double sigma_max);
struct SegBatch { Tensor image, target; };  // target: [N*H*W] class ids, 255 = void (CE) or [N,K,H,W] one-hot, -1 in all channels = void (BCE)
SegBatch make_seg_batch(const ImgDataset& ds, const std::vector<size_t>& pool, ImgRng& rng, const nn::ImgNetConfig& cfg, bool augment);

// Smallest image side the batch builders need for `cfg` (SR: patch * scale; others: patch).
int needed_side(const nn::ImgNetConfig& cfg);

// ---- metrics ----------------------------------------------------------------------------------------------------------------------
// PSNR in dB of two [0,1] images given as flat arrays (peak 1; identical images give 100). `shave` border pixels of each side of a
// [C,H,W] image are ignored (the SR convention: shave = scale).
double psnr_chw(const float* a, const float* b, int C, int H, int W, int shave = 0);
// round to the nearest 8-bit level, as saving a PNG does
inline float quantize8(float v) { return std::fmin(std::fmax(std::nearbyint(v * 255.0f), 0.0f), 255.0f) * (1.0f / 255.0f); }

struct SegConfusion {
  int classes = 0;
  std::vector<uint64_t> m;  // [truth][pred]
  explicit SegConfusion(int k = 0) : classes(k), m(static_cast<size_t>(k) * static_cast<size_t>(k), 0) {}
  void add(int truth, int pred) { if (truth >= 0 && truth < classes && pred >= 0 && pred < classes) ++m[static_cast<size_t>(truth) * static_cast<size_t>(classes) + static_cast<size_t>(pred)]; }
  double pixel_accuracy() const;
  // IoU per class (NaN for a class that is neither in the truth nor in the prediction) and the mean over the classes that occur
  std::vector<double> iou() const;
  double miou() const;
};

}  // namespace aic::engine
