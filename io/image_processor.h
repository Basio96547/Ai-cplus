#pragma once
// Hugging Face image processors (CLIPImageProcessor, ViTImageProcessor, DeiT ...) on top of io/image.h: the same steps in
// the same order as transformers' PIL backend -- convert to RGB (transparency composited over white with Pillow's
// alpha_composite), resize with Pillow's resample filter (bit-exact, see io::resize), centre crop (floor offsets, zero
// padding when the image is smaller), rescale (double multiply, rounded to float32), normalise in float32.
//
// transformers 5 builds "CLIPImageProcessor" on torchvision by default; its uint8 resize rounds differently from Pillow, so
// its pixel_values differ from the PIL backend (and from every transformers 4.x release the models were validated with)
// by up to two 8-bit levels (0.03 after normalisation) on a few pixels. We follow the PIL backend.
//
// What goes in here are decoded pixels. The engine's decoder (io::decode_image / decode_image_file) turns a JPEG upright from its EXIF
// orientation first, which transformers does not do (PIL.Image.open keeps the stored, sideways pixels): the vectors of a photo with an
// EXIF rotation equal those of a stock pipeline fed ImageOps.exif_transpose(image), not PIL.Image.open(path) -- on purpose, so a
// sideways file and its upright copy mean the same to a text query. From these pixels on, every step is transformers'.
//
// preprocessor_config.json is untrusted input: unknown or unsupported settings throw std::runtime_error, sizes are capped.
#include <array>
#include <string>
#include <utility>

#include "core/tensor.h"
#include "io/image.h"

namespace aic::io {

// How a bare number in "size" is read: CLIP means "shorter side", ViT / DeiT mean "height = width = size" (squash).
enum class ProcessorFamily { Clip, Vit };

struct ImageProcessorConfig {
  bool do_convert_rgb = true;
  bool do_resize = true;
  int resize_shortest = 0;                  // > 0: shorter side -> this, the other keeps the aspect ratio (int(size * long / short))
  int resize_height = 0, resize_width = 0;  // both > 0 (and resize_shortest == 0): exactly this size
  Filter resample = Filter::Bicubic;
  bool do_center_crop = true;
  int crop_height = 224, crop_width = 224;
  bool do_rescale = true;
  double rescale_factor = 1.0 / 255.0;
  bool do_normalize = true;
  std::array<float, 3> mean = {0.48145466f, 0.4578275f, 0.40821073f};
  std::array<float, 3> std = {0.26862954f, 0.26130258f, 0.27577711f};
};

// The defaults of transformers' processors when preprocessor_config.json does not say otherwise, for a model that takes
// `image_size` pixels: CLIP = bicubic shorter side, centre crop, OpenAI mean / std; ViT = bilinear squash to
// image_size x image_size, mean / std 0.5, no crop.
ImageProcessorConfig default_image_processor(ProcessorFamily family, int image_size);
// Applies the keys of a preprocessor_config.json text over the family defaults.
ImageProcessorConfig parse_image_processor_config(const std::string& json_text, ProcessorFamily family, int image_size);
// Reads <dir>/preprocessor_config.json when it exists (*found tells), else the defaults.
ImageProcessorConfig read_image_processor_config(const std::string& dir, ProcessorFamily family, int image_size, bool* found = nullptr);

// Size after the resize step for a width x height image (HF get_resize_output_image_size); returns {width, height}. Throws
// std::runtime_error when a side would not fit in an int (an absurd aspect ratio). It can be far larger than anything that is
// ever built: with a centre crop only the crop's pixels are computed (resize_window), so a 1 x 2500 banner is processed like
// transformers does (resize to 224 x 560000, crop 224 x 224) in the memory of the crop.
std::pair<int, int> processor_resized_size(int width, int height, const ImageProcessorConfig& c);
// RGBA over white exactly like PIL.Image.alpha_composite(white, img).convert("RGB"); gray -> RGB by replication.
Image convert_to_rgb_like_pillow(const Image& img);
// HF's center_crop on an interleaved image (zero padding when smaller than the crop).
Image hf_center_crop(const Image& img, int crop_height, int crop_width);
// Every setting that changes pixel_values as one canonical line (for the tag of a model: vectors made with other settings
// are not comparable).
std::string describe_image_processor(const ImageProcessorConfig& c);
// Whole pipeline: -> float32 [3, H, W].
Tensor process_image(const Image& img, const ImageProcessorConfig& c);
// Output {H, W} of process_image for a width x height input.
std::pair<int, int> processor_output_size(int width, int height, const ImageProcessorConfig& c);

}  // namespace aic::io
