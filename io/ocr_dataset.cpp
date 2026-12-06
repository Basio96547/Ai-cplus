#include "io/ocr_dataset.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "io/image_decode.h"

namespace aic::io {

namespace {
constexpr size_t kMaxTsvBytes = size_t{64} << 20, kMaxFieldBytes = 1024, kMaxImageFileBytes = size_t{32} << 20;
constexpr uint64_t kMaxImagePixels = 16ull << 20;

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ocr data: " + m); }

std::string read_capped(const std::string& path, size_t cap, const char* what) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  if (ec) fail(std::string("cannot read ") + what + " " + path);
  if (size > cap) fail(std::string(what) + " " + path + " is larger than " + std::to_string(cap) + " bytes");
  std::ifstream f(path, std::ios::binary);
  if (!f) fail(std::string("cannot open ") + what + " " + path);
  std::string s(static_cast<size_t>(size), '\0');
  f.read(s.data(), static_cast<std::streamsize>(s.size()));
  s.resize(static_cast<size_t>(f.gcount()));
  return s;
}

uint8_t luma(const uint8_t* p) { return static_cast<uint8_t>((299 * p[0] + 587 * p[1] + 114 * p[2] + 500) / 1000); }
}  // namespace

bool safe_relative_path(const std::string& name) {
  if (name.empty() || name.size() > kMaxFieldBytes || name[0] == '/' ) return false;
  if (name.find('\\') != std::string::npos || name.find('\0') != std::string::npos) return false;
  if (name.size() >= 2 && name[1] == ':') return false;  // drive letter
  size_t i = 0;
  while (i <= name.size()) {
    const size_t j = std::min(name.find('/', i), name.size());
    const std::string part = name.substr(i, j - i);
    if (part == "..") return false;
    i = j + 1;
  }
  return true;
}

std::vector<LabelEntry> parse_labels_tsv(const std::string& tsv, size_t max_entries) {
  if (tsv.size() > kMaxTsvBytes) fail("labels.tsv is larger than " + std::to_string(kMaxTsvBytes) + " bytes");
  std::vector<LabelEntry> out;
  size_t pos = 0;
  int line = 0;
  if (tsv.compare(0, 3, "\xEF\xBB\xBF") == 0) pos = 3;  // byte-order mark
  while (pos < tsv.size()) {
    size_t end = tsv.find('\n', pos);
    if (end == std::string::npos) end = tsv.size();
    ++line;
    std::string rec = tsv.substr(pos, end - pos);
    pos = end + 1;
    if (!rec.empty() && rec.back() == '\r') rec.pop_back();
    if (rec.empty()) continue;
    const size_t tab = rec.find('\t');
    if (tab == std::string::npos) fail("labels.tsv line " + std::to_string(line) + ": no tab between the file name and the text");
    LabelEntry e;
    e.line = line;
    e.file = rec.substr(0, tab);
    e.text = rec.substr(tab + 1);
    if (!safe_relative_path(e.file)) fail("labels.tsv line " + std::to_string(line) + ": unsafe or empty file name");
    if (e.text.empty()) fail("labels.tsv line " + std::to_string(line) + ": empty text");
    if (e.text.size() > kMaxFieldBytes) fail("labels.tsv line " + std::to_string(line) + ": text longer than " + std::to_string(kMaxFieldBytes) + " bytes");
    if (e.text.find('\0') != std::string::npos || e.text.find('\t') != std::string::npos) fail("labels.tsv line " + std::to_string(line) + ": NUL or tab inside the text");
    try { utf8_decode(e.text); } catch (const std::exception& ex) { fail("labels.tsv line " + std::to_string(line) + ": " + ex.what()); }
    if (out.size() >= max_entries) fail("labels.tsv has more than " + std::to_string(max_entries) + " records");
    out.push_back(std::move(e));
  }
  return out;
}

GrayLine prepare_gray_line(const Image& src, int height, int max_width) {
  if (height < 1 || max_width < 1) throw std::invalid_argument("prepare_gray_line: height and max_width must be >= 1");
  if (src.empty() || src.width < 1 || src.height < 1) throw std::invalid_argument("prepare_gray_line: empty image");
  // gray, 8 bit
  Image gray;
  gray.width = src.width; gray.height = src.height; gray.channels = 1;
  gray.pixels.resize(static_cast<size_t>(src.width) * static_cast<size_t>(src.height));
  if (src.channels == 1) {
    gray.pixels = src.pixels;
  } else {
    const Image rgb = to_rgb(src);
    for (size_t i = 0; i < gray.pixels.size(); ++i) gray.pixels[i] = luma(&rgb.pixels[i * 3]);
  }
  const double scale = static_cast<double>(height) / static_cast<double>(gray.height);
  const int w = std::clamp(static_cast<int>(std::lround(static_cast<double>(gray.width) * scale)), 1, max_width);
  Image r = (w == gray.width && height == gray.height) ? gray : resize(gray, w, height, Filter::Bilinear);
  GrayLine line;
  line.w = line.valid_w = r.width;
  line.px = std::move(r.pixels);
  uint64_t sum = 0;
  for (int x = 0; x < line.w; ++x) sum += line.px[static_cast<size_t>(x)] + line.px[static_cast<size_t>(height - 1) * static_cast<size_t>(line.w) + static_cast<size_t>(x)];
  line.pad = static_cast<uint8_t>(sum / (2ull * static_cast<uint64_t>(line.w)));
  return line;
}

void write_line_floats(const GrayLine& line, int height, int width, float* dst) {
  const float pad = static_cast<float>(line.pad) / 255.0f;
  const int w = std::min(line.w, width);
  for (int y = 0; y < height; ++y) {
    const uint8_t* row = line.px.data() + static_cast<size_t>(y) * static_cast<size_t>(line.w);
    float* o = dst + static_cast<size_t>(y) * static_cast<size_t>(width);
    for (int x = 0; x < w; ++x) o[x] = static_cast<float>(row[x]) / 255.0f;
    for (int x = w; x < width; ++x) o[x] = pad;
  }
}

OcrDataset load_ocr_folder(const std::string& dir, const Charset& cs, int height, int width, const OcrLoadOptions& opt) {
  if (height < 1 || width < 1) throw std::invalid_argument("load_ocr_folder: height and width must be >= 1");
  OcrDataset ds;
  ds.height = height;
  ds.width = width;
  const auto entries = parse_labels_tsv(read_capped(dir + "/labels.tsv", kMaxTsvBytes, "labels.tsv"));
  if (entries.empty()) fail(dir + "/labels.tsv lists no images");
  size_t bytes = 0;
  auto skip = [&](const LabelEntry& e, const std::string& why) {
    if (opt.strict) fail("labels.tsv line " + std::to_string(e.line) + " (" + e.file + "): " + why);
    ++ds.skipped;
    if (ds.skip_notes.size() < 5) ds.skip_notes.push_back("line " + std::to_string(e.line) + " (" + e.file + "): " + why);
  };
  DecodeImageOptions dopt;
  dopt.max_pixels = kMaxImagePixels;
  for (const LabelEntry& e : entries) {
    if (opt.max_lines && ds.lines.size() >= opt.max_lines) break;
    std::vector<int> label;
    if (!cs.try_encode(e.text, &label)) { skip(e, "the text has a character that is not in the charset"); continue; }
    GrayLine line;
    try {
      const std::string data = read_capped(dir + "/" + e.file, kMaxImageFileBytes, "image");
      const Image img = decode_image(reinterpret_cast<const uint8_t*>(data.data()), data.size(), dopt);
      line = prepare_gray_line(img, height, width);
    } catch (const std::exception& ex) {
      skip(e, std::string("image not readable: ") + ex.what());
      continue;
    }
    if (opt.frames > 0) {
      const int avail = std::clamp(static_cast<int>(std::ceil(static_cast<double>(line.valid_w) * opt.frames / width)), 1, opt.frames);
      int need = static_cast<int>(label.size());
      for (size_t i = 1; i < label.size(); ++i) need += label[i] == label[i - 1];
      if (need > avail) { skip(e, "the label needs " + std::to_string(need) + " frames but the image gives " + std::to_string(avail)); continue; }
    }
    bytes += line.px.size();
    if (bytes > opt.max_bytes) fail("the images need more than " + std::to_string(opt.max_bytes) + " bytes of pixels: use a smaller set or a lower height");
    ds.lines.push_back(std::move(line));
    ds.labels.push_back(std::move(label));
    ds.texts.push_back(e.text);
  }
  if (ds.lines.empty()) fail("no usable line in " + dir + " (" + std::to_string(ds.skipped) + " skipped" + (ds.skip_notes.empty() ? "" : ", first: " + ds.skip_notes[0]) + ")");
  return ds;
}

}  // namespace aic::io
