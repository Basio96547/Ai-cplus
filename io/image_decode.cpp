#include "io/image_decode.h"

#include <stdexcept>
#include <utility>

#include "io/jpeg.h"
#include "io/json.h"  // read_file

namespace aic::io {

Image decode_image(const uint8_t* data, size_t size, const DecodeImageOptions& opt) {
  DecodeOptions d;
  d.max_pixels = opt.max_pixels;
  switch (detect_format(data, size)) {
    case Format::Png: return decode_png(data, size, d);
    case Format::Bmp: return decode_bmp(data, size, d);
    case Format::Pnm: return decode_pnm(data, size, d);
    case Format::Jpeg: {
      JpegImage j = decode_jpeg(data, size, opt.jpeg_scale_denom, static_cast<size_t>(opt.max_pixels));
      Image img;
      img.width = j.width;
      img.height = j.height;
      img.channels = j.channels;
      img.pixels = std::move(j.pixels);
      if (opt.apply_exif_orientation && j.exif_orientation != 1) return apply_orientation(img, j.exif_orientation);
      return img;
    }
    default: break;
  }
  throw std::runtime_error("unrecognised image format (PNG, BMP, PNM and JPEG are supported)");
}

Image decode_image_file(const std::string& path, const DecodeImageOptions& opt) {
  const std::string bytes = read_file(path);
  return decode_image(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), opt);
}

}  // namespace aic::io
