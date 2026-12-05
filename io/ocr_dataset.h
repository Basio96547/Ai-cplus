#pragma once
// Real text-line data for the OCR trainer: a folder of images plus a `labels.tsv`, and the preprocessing that turns any
// photo crop into the fixed-height gray line the recogniser reads (the same one is used by `predict-ocr`).
//
// labels.tsv (UTF-8, one record per line):   <image file name> TAB <text of the line>
//   * the file name is relative to the folder: no leading '/', no '..' component, no backslash, no NUL (a hostile list must
//     not read files outside the folder); the text is everything after the FIRST tab (it may contain spaces, not tabs);
//   * blank lines are skipped; CR before the LF is dropped; a text must be non-empty and valid UTF-8;
//   * caps: 64 MiB file, 2 000 000 records, 1024 bytes per name and per text.
// Every violation throws std::runtime_error naming the line. Images are decoded with io::decode_image (PNG, BMP, PNM, JPEG),
// each file is capped at 32 MiB and 16 Mpx before anything is allocated, and the whole dataset at `max_bytes` of pixels.
//
// Line preprocessing (prepare_gray_line): any decoded image -> gray (RGBA composited over white, luma 0.299 / 0.587 / 0.114),
// resized to `height` rows keeping the aspect ratio (Pillow-compatible bilinear), squashed horizontally when it would be wider
// than `max_width`; the right padding up to the network's fixed width is the mean of the image's top and bottom border rows.
#include <cstdint>
#include <string>
#include <vector>

#include "io/charset.h"
#include "io/image.h"

namespace aic::io {

struct LabelEntry {
  std::string file, text;
  int line = 0;  // 1-based line of labels.tsv
};

// Parses the text of a labels.tsv (see above). Never reads or allocates more than the text it is given warrants.
std::vector<LabelEntry> parse_labels_tsv(const std::string& tsv, size_t max_entries = 2000000);
// True for a name that stays inside the folder (see above).
bool safe_relative_path(const std::string& name);

struct GrayLine {
  int w = 0;            // columns of `px` (rows = the dataset height)
  int valid_w = 0;      // columns that carry text (synthetic lines are rendered at full width: valid_w < w there)
  uint8_t pad = 255;    // value the image is padded with on the right up to the network width
  std::vector<uint8_t> px;  // height * w, row-major
};

// Image -> GrayLine of exactly `height` rows and at most `max_width` columns. Throws std::invalid_argument for an empty image
// or sizes < 1.
GrayLine prepare_gray_line(const Image& img, int height, int max_width);

// Writes the line as floats in [0,1] (value / 255) into dst[height * width], padded on the right with `pad`.
void write_line_floats(const GrayLine& line, int height, int width, float* dst);

struct OcrDataset {
  int height = 0, width = 0;
  std::vector<GrayLine> lines;
  std::vector<std::vector<int>> labels;  // class ids (1..N)
  std::vector<std::string> texts;
  size_t skipped = 0;                    // records left out: label not drawable with the charset, or longer than the frames allow
  std::vector<std::string> skip_notes;   // the first few reasons
};
struct OcrLoadOptions {
  size_t max_bytes = size_t{1} << 29;    // pixel bytes of the whole dataset (512 MiB)
  size_t max_lines = 0;                  // 0: all
  int frames = 0;                        // > 0: skip lines whose label (plus the blanks its repeated symbols need) cannot fit in the frames its width gives
  bool strict = false;                   // true: an unknown character or an unreadable image throws instead of being skipped
};
// Loads `dir`/labels.tsv and the images it lists.
OcrDataset load_ocr_folder(const std::string& dir, const Charset& charset, int height, int width, const OcrLoadOptions& opt = OcrLoadOptions());

}  // namespace aic::io
