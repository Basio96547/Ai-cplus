// aic:cpu-only (no OpenCL: linked into the CPU test suite; the OpenCL device glue is engine/imgcls_gpu.cpp)
// Image classification pipeline: dataset, preprocessing cache, head-only and full fine-tuning, prediction. See engine/imgcls.h.
#include "engine/imgcls.h"

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

#include "engine/json_out.h"
#include "io/image.h"
#include "io/image_decode.h"
#include "io/jpeg.h"
#include "io/json.h"
#include "io/safetensors.h"
#include "nn/batchnorm_stats.h"
#include "runtime/executor.h"
#include "runtime/thermal.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[640];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void waiting(const char* why) const { Event e; e.kind = Event::Kind::Waiting; e.text = why; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

double peak_mb_now() {  // VmHWM: peak resident memory of this process
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}
double elapsed(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// Deterministic xorshift64*: a run depends on the seed only.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(0x9E3779B97F4A7C15ull ^ (seed * 0xD1B54A32D192ED03ull + 0x632BE59BD9B4E019ull)) { for (int i = 0; i < 4; ++i) next(); }
  uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
  size_t below(size_t n) { return n ? static_cast<size_t>((next() >> 11) % n) : 0; }
};

// ---- CPU executor ---------------------------------------------------------------------------------------------------------------------
class CpuExec final : public ImgExec {
 public:
  CpuExec(Graph g, int loss, std::vector<int> keep, bool with_backward) : ex_(compile(std::move(g), loss, std::move(keep), 16, with_backward)), backward_(with_backward) {}
  void set_param(int node, const Tensor& t) override {
    Tensor& p = ex_.param(node);
    if (!p.same_shape(t)) throw std::invalid_argument("cpu: bad param shape");
    p = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::memcpy(t.data(), ex_.value(node), t.numel() * sizeof(float));
    return t;
  }
  float loss() override { return ex_.loss(); }
  void use_adamw(float lr, float wd) override {
    if (!backward_) throw std::logic_error("cpu: this program has no backward pass");
    lr_ = lr; wd_ = wd; step_ = 0;
    m_.clear(); v_.clear();
    for (const auto& pg : ex_.program().param_grads) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      m_.emplace_back(n, 0.0f);
      v_.emplace_back(n, 0.0f);
    }
    adam_ = true;
  }
  void set_lr(float lr) override { lr_ = lr; }
  float train_step() override {
    if (!adam_) throw std::logic_error("cpu: no optimizer selected");
    ex_.run();
    ++step_;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(step_)), bc2 = 1.0f - std::pow(b2, static_cast<float>(step_));
    const auto& pgs = ex_.program().param_grads;
    for (size_t i = 0; i < pgs.size(); ++i) {
      Tensor& w = ex_.param(pgs[i].first);
      const float* g = ex_.value(pgs[i].second);
      float* m = m_[i].data();
      float* v = v_[i].data();
      for (size_t k = 0; k < w.numel(); ++k) {
        m[k] = b1 * m[k] + (1.0f - b1) * g[k];
        v[k] = b2 * v[k] + (1.0f - b2) * g[k] * g[k];
        w[k] -= lr_ * (m[k] / bc1 / (std::sqrt(v[k] / bc2) + eps) + wd_ * w[k]);  // decoupled weight decay
      }
    }
    return ex_.loss();
  }
  std::string name() const override { return "CPU reference executor"; }
  double arena_mb() const override { return static_cast<double>(ex_.program().plan.arena_floats) * 4 / 1048576.0; }

 private:
  Executor ex_;
  bool backward_ = false, adam_ = false;
  float lr_ = 1e-3f, wd_ = 0.0f;
  long step_ = 0;
  std::vector<std::vector<float>> m_, v_;
};

// Blocks while the run must not proceed (paused, no charger, phone too hot, battery low). Returns false if cancelled.
class Gate {
 public:
  Gate(const ImgClsSpec& sp, Control& ctl, const Emit& em) : sp_(sp), ctl_(ctl), em_(em) {
    for (const auto& s : discover_thermal_sensors()) if (s.cls == ThermalClass::Skin) skin_.push_back(s);
  }
  bool pass() {
    std::string told;
    for (;;) {
      if (ctl_.cancelled()) return false;
      const char* why = reason();
      if (!why) return true;
      if (told != why) { em_.waiting(why); em_.log(fmt("waiting: %s", why)); told = why; }
      std::this_thread::sleep_for(std::chrono::milliseconds(ctl_.paused() ? 200 : 2000));
    }
  }
 private:
  const char* reason() {
    if (ctl_.paused()) return "paused";
    const bool need_power = sp_.plugged_only || sp_.min_battery_pct > 0;
    const PowerState ps = need_power ? read_power_state() : PowerState{};
    if (sp_.plugged_only && ps.known && !ps.plugged) return "charger";
    if (sp_.min_battery_pct > 0 && ps.known && !ps.plugged && ps.capacity >= 0 && ps.capacity < sp_.min_battery_pct) return "battery";
    if (sp_.pause_above_c > 0 && !skin_.empty()) {
      double hot = 0;
      for (const auto& s : skin_) { double c; if (read_thermal_sensor(s, &c)) hot = std::max(hot, c); }
      if (hot >= sp_.pause_above_c) hot_ = true;
      else if (hot < sp_.pause_above_c - 2.0) hot_ = false;  // hysteresis: resume 2 degrees below the limit
      if (hot_) return "hot";
    }
    return nullptr;
  }
  const ImgClsSpec& sp_;
  Control& ctl_;
  const Emit& em_;
  std::vector<ThermalSensor> skin_;
  bool hot_ = false;
};

// ---- model folders ----------------------------------------------------------------------------------------------------------------------
std::string lower(std::string s) { for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; }

struct Resolved {
  nn::MobileNetV3Config cfg;       // architecture (num_classes: of the checkpoint the weights come from)
  std::string weights;             // backbone (+ head when head_in_weights) checkpoint
  std::string head_file;           // separate head.safetensors, may be empty
  bool head_in_weights = true;     // `weights` holds a classifier of cfg.num_classes classes that matches the labels
  std::vector<std::string> labels;
  std::string prep_dir;            // folder whose config.json carries pretrained_cfg
  std::string weights_dir;         // folder of `weights`: the base model (a training run must not write into it)
};

std::string read_text(const std::string& path) { return io::read_file(path); }

// Class names stored in a folder: imgcls.json "labels" (written by training), else config.json "label_names" (hub files).
// lenient: a folder that only happens to sit next to a head file may hold unrelated or damaged JSON, which then just means "no names".
std::vector<std::string> read_label_names(const std::string& dir, bool lenient) {
  std::vector<std::string> out;
  auto strings = [&](const io::Json* a) {
    if (a && a->type == io::Json::Type::Arr) for (const io::Json& v : a->a) if (v.type == io::Json::Type::Str) out.push_back(v.s);
  };
  try {
    if (fs::exists(dir + "/imgcls.json")) strings(io::parse_json(read_text(dir + "/imgcls.json")).get("labels"));
    if (out.empty() && fs::exists(dir + "/config.json")) strings(io::parse_json(read_text(dir + "/config.json")).get("label_names"));
  } catch (const std::exception&) {
    if (!lenient) throw;
    out.clear();
  }
  return out;
}

// dir is a timm hub folder, or an out_dir of train_image_classifier (model.safetensors, or head.safetensors + imgcls.json -> base model).
Resolved resolve_model(const std::string& dir, const std::string& head_override) {
  if (dir.empty()) throw std::runtime_error("model folder is required");
  if (!fs::is_directory(dir)) throw std::runtime_error("model folder " + dir + " does not exist (e.g. sh scripts/mobilenetv3_phone.sh downloads timm/mobilenetv3_large_100.ra_in1k)");
  Resolved r;
  r.prep_dir = dir;
  std::string base = dir;
  std::vector<std::string> labels;
  if (fs::exists(dir + "/imgcls.json")) {
    const io::Json j = io::parse_json(read_text(dir + "/imgcls.json"));
    const io::Json* b = j.get("base_model");
    const io::Json* l = j.get("labels");
    if (l && l->type == io::Json::Type::Arr) for (const io::Json& v : l->a) if (v.type == io::Json::Type::Str) r.labels.push_back(v.s);
    if (!fs::exists(dir + "/model.safetensors")) {
      if (!b || b->type != io::Json::Type::Str || b->s.empty()) throw std::runtime_error(dir + "/imgcls.json names no base_model and the folder has no model.safetensors");
      base = b->s;
      if (!fs::exists(base + "/model.safetensors")) throw std::runtime_error("the base model " + base + " of " + dir + " is gone (" + base + "/model.safetensors not found)");
    }
  }
  if (!fs::exists(dir + "/config.json") && base == dir) throw std::runtime_error(dir + "/config.json not found: not a timm model folder");
  r.cfg = nn::read_mobilenetv3_config(fs::exists(dir + "/config.json") ? dir : base, &labels);
  if (r.labels.empty()) r.labels = labels;
  r.weights = base + "/model.safetensors";
  r.weights_dir = base;
  if (!fs::exists(r.weights)) throw std::runtime_error(r.weights + " not found (a timm hub folder holds config.json and model.safetensors)");
  {  // what config.json cannot tell: the real conv_head width (num_features is the trunk width in current timm files), the BatchNorm epsilon
    const io::SafetensorsFile wf(r.weights);
    nn::adapt_config_to_checkpoint(r.cfg, wf);
  }
  r.head_in_weights = true;
  std::string head = head_override;
  if (!head.empty() && fs::is_directory(head)) head += "/head.safetensors";
  if (head.empty() && base != dir && fs::exists(dir + "/head.safetensors")) head = dir + "/head.safetensors";
  if (!head.empty()) {
    if (!fs::exists(head)) throw std::runtime_error("head file " + head + " not found");
    r.head_file = head;
    r.head_in_weights = false;
    io::SafetensorsFile hf(head);
    if (!hf.has("classifier.weight") || !hf.has("classifier.bias")) throw std::runtime_error(head + " has no classifier.weight / classifier.bias");
    const auto& ws = hf.tensors().at("classifier.weight").shape;
    if (ws.size() != 2 || ws[0] < 1 || ws[0] > 100000) throw std::runtime_error(head + ": classifier.weight must be [classes, features]");
    r.cfg.num_classes = static_cast<int>(ws[0]);
    // the class names belong to the head: they sit next to it (an out_dir of train_image_classifier), not next to the base model
    const std::vector<std::string> hl = read_label_names(fs::path(head).parent_path().empty() ? "." : fs::path(head).parent_path().string(), true);
    if (static_cast<int>(hl.size()) == r.cfg.num_classes) r.labels = hl;
    if (!r.labels.empty() && static_cast<int>(r.labels.size()) != r.cfg.num_classes) r.labels.clear();  // labels of another head
  }
  return r;
}

// config.json read of the pretrained_cfg block (mean / std / interpolation / crop_pct / input_size)
}  // namespace

ImgPrep read_img_prep(const std::string& model_dir, int image_override) {
  ImgPrep p;
  int input = 224;
  double crop_pct = 0.875;
  if (fs::exists(model_dir + "/config.json")) {
    const io::Json j = io::parse_json(io::read_file(model_dir + "/config.json"));
    const io::Json* pc = j.get("pretrained_cfg");
    if (pc && pc->type == io::Json::Type::Obj) {
      const io::Json* is = pc->get("input_size");
      if (is && is->type == io::Json::Type::Arr && is->a.size() == 3 && is->a[1].type == io::Json::Type::Num && is->a[1].n >= 32 && is->a[1].n <= 2048) input = static_cast<int>(is->a[1].n);
      const double cp = pc->num("crop_pct", 0.875);
      if (cp > 0.1 && cp <= 1.5) crop_pct = cp;
      const io::Json* ip = pc->get("interpolation");
      if (ip && ip->type == io::Json::Type::Str) {
        const std::string n = lower(ip->s);
        if (n == "bilinear") p.filter = io::Filter::Bilinear;
        else if (n == "bicubic") p.filter = io::Filter::Bicubic;
        else if (n == "nearest") p.filter = io::Filter::Nearest;
        else if (n == "lanczos") p.filter = io::Filter::Lanczos;
        else if (n == "hamming") p.filter = io::Filter::Hamming;
        else if (n == "box") p.filter = io::Filter::Box;
      }
      for (const char* key : {"mean", "std"}) {
        const io::Json* a = pc->get(key);
        if (a && a->type == io::Json::Type::Arr && a->a.size() == 3) {
          for (size_t i = 0; i < 3; ++i) {
            const double v = a->a[i].n;
            if (a->a[i].type != io::Json::Type::Num || !std::isfinite(v) || (std::strcmp(key, "std") == 0 ? v <= 1e-3 || v > 100 : std::fabs(v) > 100))
              throw std::runtime_error(model_dir + "/config.json: bad pretrained_cfg." + key);
            (std::strcmp(key, "mean") == 0 ? p.mean : p.stdv)[i] = static_cast<float>(v);
          }
        }
      }
    }
  }
  p.size = image_override > 0 ? image_override : input;
  if (p.size < 32 || p.size > 2048) throw std::runtime_error("image size must be in [32, 2048]");
  // timm: floor(size / crop_pct); the epsilon keeps a crop_pct that was written with finite digits (size / resize) from rounding down by one
  p.resize = std::max(p.size, static_cast<int>(std::floor(static_cast<double>(p.size) / crop_pct + 1e-6)));
  return p;
}

namespace {

// ---- dataset ------------------------------------------------------------------------------------------------------------------------------
bool is_image_file(const fs::path& p) {
  const std::string e = lower(p.extension().string());
  return e == ".jpg" || e == ".jpeg" || e == ".jpe" || e == ".png" || e == ".bmp" || e == ".pgm" || e == ".ppm" || e == ".pnm" || e == ".pbm";
}

}  // namespace

std::vector<std::string> list_image_files(const std::string& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) throw std::runtime_error(dir + " is not a folder");
  std::vector<std::string> files;
  for (const auto& e : fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec))
    if (e.is_regular_file() && is_image_file(e.path()) && e.path().filename().string()[0] != '.') files.push_back(e.path().string());
  std::sort(files.begin(), files.end());
  return files;
}

ImgClsDataset load_image_dataset(const std::string& data) {
  ImgClsDataset d;
  std::error_code ec;
  constexpr size_t kMaxImages = 400000;
  std::vector<std::pair<std::string, std::string>> rows;  // path, label
  if (fs::is_directory(data, ec)) {
    std::vector<fs::path> classes;
    for (const auto& e : fs::directory_iterator(data, ec)) if (e.is_directory() && !e.path().filename().string().empty() && e.path().filename().string()[0] != '.') classes.push_back(e.path());
    std::sort(classes.begin(), classes.end());
    for (const fs::path& c : classes) {
      std::vector<std::string> files;
      for (const auto& e : fs::recursive_directory_iterator(c, fs::directory_options::skip_permission_denied, ec))
        if (e.is_regular_file() && is_image_file(e.path()) && e.path().filename().string()[0] != '.') files.push_back(e.path().string());
      std::sort(files.begin(), files.end());
      for (auto& f : files) { rows.emplace_back(f, c.filename().string()); if (rows.size() > kMaxImages) throw std::runtime_error("more than 400000 images: refusing"); }
    }
    if (rows.empty()) throw std::runtime_error(data + " has no class sub-folders with images (expected data/<class>/<image>.jpg|png|bmp|pnm)");
  } else if (fs::is_regular_file(data, ec)) {
    std::ifstream f(data);
    if (!f) throw std::runtime_error("cannot open " + data);
    const fs::path base = fs::path(data).parent_path();
    std::string line;
    size_t lineno = 0;
    while (std::getline(f, line)) {
      ++lineno;
      if (lineno == 1 && line.rfind("\xEF\xBB\xBF", 0) == 0) line.erase(0, 3);  // UTF-8 BOM
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos || tab == 0 || tab + 1 >= line.size()) throw std::runtime_error(fmt("%s line %zu: expected \"path<TAB>label\"", data.c_str(), lineno));
      fs::path p = line.substr(0, tab);
      if (p.is_relative()) p = base / p;
      std::string label = line.substr(tab + 1);
      while (!label.empty() && (label.front() == ' ' || label.front() == '\t')) label.erase(0, 1);
      if (label.empty()) throw std::runtime_error(fmt("%s line %zu: empty label", data.c_str(), lineno));
      if (!fs::is_regular_file(p, ec)) throw std::runtime_error(fmt("%s line %zu: image file not found: %s", data.c_str(), lineno, p.string().c_str()));
      rows.emplace_back(p.string(), std::move(label));
      if (rows.size() > kMaxImages) throw std::runtime_error("more than 400000 images: refusing");
    }
    if (rows.empty()) throw std::runtime_error(data + " lists no images (lines: path<TAB>label)");
  } else {
    throw std::runtime_error(data + " is neither a TSV file nor a folder of class sub-folders");
  }
  std::map<std::string, int> ids;
  for (const auto& r : rows) ids.emplace(r.second, 0);
  for (auto& kv : ids) { kv.second = static_cast<int>(d.names.size()); d.names.push_back(kv.first); }
  if (d.names.size() < 2) throw std::runtime_error("the data needs at least two different classes (found " + std::string(d.names.empty() ? "none" : "\"" + d.names[0] + "\"") + ")");
  for (const auto& r : rows) d.items.push_back({r.first, ids[r.second]});
  return d;
}

namespace {

// ---- decoding + preprocessing ---------------------------------------------------------------------------------------------------------
// torchvision's CenterCrop offset: round-half-even((dim - crop) / 2)
int center_offset(int dim, int crop) {
  const int d = dim - crop;
  const int k = d / 2;
  return (d & 1) ? (k & 1 ? k + 1 : k) : k;
}

// One image file -> RGB resize x resize square: shorter side to `resize` (Pillow-exact filter), then the window of that size around the
// centre. The window is placed so that its own centre crop of prep.size is torchvision's CenterCrop of the whole resized image: the offsets
// of the two crops add up to round((long - size) / 2) however odd the sizes are (f(a + n) - f(a) lies in [0, n] for the rounding f, so the
// window always fits). With fast_jpeg a big JPEG is decoded at the largest 1/2, 1/4, 1/8 size that still leaves the shorter side >= resize
// (libjpeg's scaled IDCT: faster, but a different low-pass filter than timm's full decode).
io::Image load_square(const std::string& path, const ImgPrep& prep) {
  std::error_code ec;
  const uintmax_t size = fs::file_size(path, ec);
  if (ec) throw std::runtime_error("cannot read " + path);
  if (size > (512ull << 20)) throw std::runtime_error(path + ": file larger than 512 MB");
  const std::string bytes = io::read_file(path);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(bytes.data());
  io::DecodeImageOptions o;
  if (prep.fast_jpeg && io::detect_format(p, bytes.size()) == io::Format::Jpeg) {
    const io::JpegInfo info = io::jpeg_info(p, bytes.size());
    const int mn = std::min(info.width, info.height);
    for (int d : {8, 4, 2}) if ((mn + d - 1) / d >= prep.resize) { o.jpeg_scale_denom = d; break; }
  }
  io::Image img = io::to_rgb(io::decode_image(p, bytes.size(), o));
  if (img.width > 4 * img.height) img = io::crop(img, (img.width - 4 * img.height) / 2, 0, 4 * img.height, img.height);  // absurd panoramas: the part that survives the centre crop anyway
  else if (img.height > 4 * img.width) img = io::crop(img, 0, (img.height - 4 * img.width) / 2, img.width, 4 * img.width);
  const io::Image r = io::resize_shorter_side(img, prep.resize, prep.filter);
  return io::crop(r, square_window_offset(r.width, prep.resize, prep.size), square_window_offset(r.height, prep.resize, prep.size), prep.resize, prep.resize);
}

// Writes the normalised CHW float crop (x/255 - mean) / std exactly like io::to_tensor, optionally mirrored.
void crop_to_chw(const io::Image& sq, int size, int x0, int y0, bool flip, const ImgPrep& p, float* dst) {
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < size; ++y) {
      const uint8_t* row = sq.row(y0 + y);
      float* o = dst + (static_cast<size_t>(c) * size + y) * size;
      for (int x = 0; x < size; ++x) {
        const int sx = x0 + (flip ? size - 1 - x : x);
        o[x] = (static_cast<float>(row[static_cast<size_t>(sx) * 3 + static_cast<size_t>(c)]) / 255.0f - p.mean[c]) / p.stdv[c];
      }
    }
}

// All images of a dataset as resize x resize squares, decoded once (in parallel) and kept while they fit into cache_mb.
class SquareCache {
 public:
  SquareCache(const ImgClsDataset& d, const ImgPrep& prep, size_t cache_mb, int threads, const Emit& em, Control& ctl, std::vector<char>* ok)
      : d_(d), prep_(prep), imgs_(d.items.size()) {
    const size_t per = static_cast<size_t>(prep.resize) * static_cast<size_t>(prep.resize) * 3;
    budget_ = cache_mb * (1ull << 20) / per;  // images that fit
    const size_t n = d.items.size();
    ok->assign(n, 1);
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int nt = std::max(1, std::min<int>(threads > 0 ? threads : std::min(4, hw > 0 ? hw : 1), static_cast<int>(std::min<size_t>(n, 16))));
    std::atomic<size_t> next{0}, done{0};
    std::mutex mu;
    std::string first_error;
    std::vector<std::string> errors;
    auto worker = [&] {
      for (;;) {
        const size_t i = next.fetch_add(1);
        if (i >= n || ctl.cancelled()) return;
        try {
          io::Image img = load_square(d.items[i].path, prep);
          if (i < budget_) imgs_[i] = std::move(img);
        } catch (const std::exception& e) {
          std::lock_guard<std::mutex> lk(mu);
          (*ok)[i] = 0;
          errors.push_back(d.items[i].path + ": " + e.what());
        }
        const size_t k = done.fetch_add(1) + 1;
        if (k % std::max<size_t>(1, n / 8) == 0 && k < n) { std::lock_guard<std::mutex> lk(mu); em.log(fmt("decoded %zu/%zu images", k, n)); }
      }
    };
    std::vector<std::thread> ts;
    for (int t = 1; t < nt; ++t) ts.emplace_back(worker);
    worker();
    for (auto& t : ts) t.join();
    std::sort(errors.begin(), errors.end());
    for (size_t i = 0; i < errors.size() && i < 5; ++i) em.log("skipped unreadable image " + errors[i]);
    if (errors.size() > 5) em.log(fmt("... and %zu more unreadable images", errors.size() - 5));
    cached_ = std::min(budget_, n);
    if (cached_ < n) em.log(fmt("image cache: %zu of %zu images fit in %zu MB, the rest is decoded again on use (raise --cache-mb)", cached_, n, cache_mb));
  }
  // The square of image i (decoded again when it did not fit into the cache).
  const io::Image& get(size_t i) {
    if (i < cached_) return imgs_[i];
    scratch_ = load_square(d_.items[i].path, prep_);
    return scratch_;
  }

 private:
  const ImgClsDataset& d_;
  const ImgPrep& prep_;
  std::vector<io::Image> imgs_;
  io::Image scratch_;
  size_t budget_ = 0, cached_ = 0;
};

// One step's worth of images [B,3,S,S] + labels; rows past `idx` end repeat the last example (callers ignore them).
struct BatchBuilder {
  SquareCache& cache;
  const ImgClsDataset& data;
  const ImgPrep& prep;
  void fill(const std::vector<size_t>& idx, size_t first, int B, bool augment, Rng& rng, Tensor& images, Tensor& labels, std::vector<size_t>* rows = nullptr) {
    const size_t per = static_cast<size_t>(3) * prep.size * prep.size;
    for (int b = 0; b < B; ++b) {
      const size_t e = idx[std::min(first + static_cast<size_t>(b), idx.size() - 1)];
      const io::Image& sq = cache.get(e);
      const int room = sq.width - prep.size;
      int x0 = center_offset(sq.width, prep.size), y0 = center_offset(sq.height, prep.size);
      bool flip = false;
      if (augment) {
        x0 = room > 0 ? static_cast<int>(rng.below(static_cast<size_t>(room) + 1)) : 0;
        y0 = sq.height - prep.size > 0 ? static_cast<int>(rng.below(static_cast<size_t>(sq.height - prep.size) + 1)) : 0;
        flip = rng.next() & 1;
      }
      crop_to_chw(sq, prep.size, x0, y0, flip, prep, images.data() + static_cast<size_t>(b) * per);
      labels[static_cast<size_t>(b)] = static_cast<float>(data.items[e].label);
      if (rows) rows->push_back(e);
    }
  }
};

// ---- head fit on cached features ---------------------------------------------------------------------------------------------------------------
struct HeadFit {
  Tensor w, b;                               // [C, H], [C] in the original (unscaled) feature space
  double train_loss = 0, val_loss = 0, val_acc = 0, train_acc = 0;
  std::vector<std::vector<int>> confusion;   // on the validation rows (or the training rows when there are none)
};

void head_logits(const float* x, const float* w, const float* b, int C, int H, float* out) {
  for (int c = 0; c < C; ++c) {
    const float* wc = w + static_cast<size_t>(c) * H;
    float s = 0;
    for (int d = 0; d < H; ++d) s += x[d] * wc[d];
    out[c] = s + b[c];
  }
}

double head_eval(const std::vector<float>& x, const std::vector<int>& y, const std::vector<size_t>& rows, const std::vector<float>& w, const std::vector<float>& b, int C, int H, double* acc,
                 std::vector<std::vector<int>>* conf) {
  double loss = 0;
  size_t ok = 0;
  std::vector<float> lg(static_cast<size_t>(C));
  if (conf) conf->assign(static_cast<size_t>(C), std::vector<int>(static_cast<size_t>(C), 0));
  for (size_t r : rows) {
    head_logits(&x[r * static_cast<size_t>(H)], w.data(), b.data(), C, H, lg.data());
    float mx = lg[0];
    int best = 0;
    for (int c = 1; c < C; ++c) if (lg[static_cast<size_t>(c)] > mx) { mx = lg[static_cast<size_t>(c)]; best = c; }
    double z = 0;
    for (int c = 0; c < C; ++c) z += std::exp(static_cast<double>(lg[static_cast<size_t>(c)] - mx));
    loss += std::log(z) - static_cast<double>(lg[static_cast<size_t>(y[r])] - mx);
    ok += best == y[r];
    if (conf) ++(*conf)[static_cast<size_t>(y[r])][static_cast<size_t>(best)];
  }
  if (acc) *acc = rows.empty() ? kNaN : static_cast<double>(ok) / static_cast<double>(rows.size());
  return rows.empty() ? kNaN : loss / static_cast<double>(rows.size());
}

// Softmax regression with bias, full-batch Adam on centred + scaled features (the scaling is folded back into w and b at the end).
HeadFit fit_head(const std::vector<float>& feats, const std::vector<int>& y, const std::vector<size_t>& tr, const std::vector<size_t>& va, int C, int H, int steps, double lr, double l2,
                 int log_every, const Emit& em, const std::function<bool()>& proceed, double* ms_per_step) {
  const size_t Hs = static_cast<size_t>(H);
  std::vector<double> mean(Hs, 0.0), scale(Hs, 0.0);
  for (size_t r : tr) for (size_t d = 0; d < Hs; ++d) mean[d] += feats[r * Hs + d];
  for (auto& m : mean) m /= static_cast<double>(std::max<size_t>(tr.size(), 1));
  double var_sum = 0;
  for (size_t r : tr) for (size_t d = 0; d < Hs; ++d) { const double v = feats[r * Hs + d] - mean[d]; scale[d] += v * v; }
  for (auto& s : scale) { s /= static_cast<double>(std::max<size_t>(tr.size(), 1)); var_sum += s; }
  const double floor_sd = 1e-3 * std::sqrt(var_sum / static_cast<double>(H)) + 1e-8;
  for (auto& s : scale) s = std::max(std::sqrt(s), floor_sd);
  std::vector<float> x(feats.size());
  for (size_t r = 0; r < y.size(); ++r) for (size_t d = 0; d < Hs; ++d) x[r * Hs + d] = static_cast<float>((feats[r * Hs + d] - mean[d]) / scale[d]);
  const size_t P = static_cast<size_t>(C) * Hs;
  std::vector<float> w(P, 0.0f), b(static_cast<size_t>(C), 0.0f), gw(P), gb(static_cast<size_t>(C)), lg(static_cast<size_t>(C));
  std::vector<double> mw(P, 0.0), vw(P, 0.0), mb(static_cast<size_t>(C), 0.0), vb(static_cast<size_t>(C), 0.0);
  const double b1 = 0.9, b2 = 0.999;
  HeadFit fit;
  double run = 0;
  int cnt = 0;
  const auto t0 = std::chrono::steady_clock::now();
  bool aborted = false;
  for (int step = 1; step <= steps; ++step) {
    if (step % 10 == 1 && !proceed()) { aborted = true; break; }
    std::fill(gw.begin(), gw.end(), 0.0f);
    std::fill(gb.begin(), gb.end(), 0.0f);
    double loss = 0;
    for (size_t r : tr) {
      const float* xr = &x[r * Hs];
      head_logits(xr, w.data(), b.data(), C, H, lg.data());
      float mx = lg[0];
      for (int c = 1; c < C; ++c) mx = std::max(mx, lg[static_cast<size_t>(c)]);
      double z = 0;
      for (int c = 0; c < C; ++c) { lg[static_cast<size_t>(c)] = std::exp(lg[static_cast<size_t>(c)] - mx); z += lg[static_cast<size_t>(c)]; }
      loss += std::log(z) - std::log(std::max(1e-30, static_cast<double>(lg[static_cast<size_t>(y[r])]))) ;
      for (int c = 0; c < C; ++c) {
        const float dl = static_cast<float>(lg[static_cast<size_t>(c)] / z) - (c == y[r] ? 1.0f : 0.0f);
        gb[static_cast<size_t>(c)] += dl;
        float* g = &gw[static_cast<size_t>(c) * Hs];
        for (size_t d = 0; d < Hs; ++d) g[d] += dl * xr[d];
      }
    }
    const double inv = 1.0 / static_cast<double>(std::max<size_t>(tr.size(), 1));
    loss *= inv;
    const double c1 = 1.0 - std::pow(b1, step), c2 = 1.0 - std::pow(b2, step);
    for (size_t i = 0; i < P; ++i) {
      const double gi = gw[i] * inv + l2 * w[i];
      mw[i] = b1 * mw[i] + (1 - b1) * gi; vw[i] = b2 * vw[i] + (1 - b2) * gi * gi;
      w[i] -= static_cast<float>(lr * (mw[i] / c1) / (std::sqrt(vw[i] / c2) + 1e-8));
    }
    for (size_t i = 0; i < static_cast<size_t>(C); ++i) {
      const double gi = gb[i] * inv;
      mb[i] = b1 * mb[i] + (1 - b1) * gi; vb[i] = b2 * vb[i] + (1 - b2) * gi * gi;
      b[i] -= static_cast<float>(lr * (mb[i] / c1) / (std::sqrt(vb[i] / c2) + 1e-8));
    }
    run += loss; ++cnt;
    if (step % log_every == 0 || step == steps) {
      double acc = 0;
      const double vl = head_eval(x, y, va.empty() ? tr : va, w, b, C, H, &acc, nullptr);
      Event e; e.kind = Event::Kind::Progress; e.step = step; e.steps = steps; e.loss = run / cnt; e.lr = lr; e.ms_per_step = 1000 * elapsed(t0) / step;
      em.log(fmt("head step %4d/%d  train loss %.4f  %s loss %.4f  accuracy %.1f%%", step, steps, run / cnt, va.empty() ? "training-set" : "held-out", vl, 100 * acc));
      em.progress(e);
      run = 0; cnt = 0;
    }
  }
  if (ms_per_step) *ms_per_step = 1000 * elapsed(t0) / std::max(1, steps);
  fit.w = Tensor({C, H});
  fit.b = Tensor({C});
  if (aborted) return fit;
  // fold the standardisation back: logit = sum_d w_d (f_d - mean_d) / scale_d + b
  for (int c = 0; c < C; ++c) {
    double bias = b[static_cast<size_t>(c)];
    for (size_t d = 0; d < Hs; ++d) {
      const double wc = static_cast<double>(w[static_cast<size_t>(c) * Hs + d]) / scale[d];
      fit.w[static_cast<size_t>(c) * Hs + d] = static_cast<float>(wc);
      bias -= wc * mean[d];
    }
    fit.b[static_cast<size_t>(c)] = static_cast<float>(bias);
  }
  fit.train_loss = head_eval(x, y, tr, w, b, C, H, &fit.train_acc, nullptr);
  fit.val_loss = head_eval(x, y, va.empty() ? tr : va, w, b, C, H, &fit.val_acc, &fit.confusion);
  return fit;
}

// ---- weights ------------------------------------------------------------------------------------------------------------------------------------------
void write_head(const std::string& path, const Tensor& w, const Tensor& b) { io::write_safetensors(path, {{"classifier.weight", w}, {"classifier.bias", b}}); }

// Loads the classifier of `head_file` into the model's head params.
void load_head_file(const std::string& path, const nn::MobileNetV3Model& m, const nn::SetParam& set) {
  io::SafetensorsFile f(path);
  const Tensor w = f.load("classifier.weight"), b = f.load("classifier.bias");
  if (w.shape() != m.g.node(m.head_w).shape || b.shape() != m.g.node(m.head_b).shape)
    throw std::runtime_error(path + ": the head has shape [" + std::to_string(w.dim(0)) + "," + std::to_string(w.rank() > 1 ? w.dim(1) : 0) + "] but the model needs [" +
                             std::to_string(m.g.node(m.head_w).shape[0]) + "," + std::to_string(m.g.node(m.head_w).shape[1]) + "]: a head for another backbone?");
  for (size_t i = 0; i < w.numel(); ++i) if (!std::isfinite(w[i])) throw std::runtime_error(path + ": the head contains NaN or infinity");
  set(m.head_w, w);
  set(m.head_b, b);
}

std::string arch_name(const nn::MobileNetV3Config& c) {
  const double m = c.channel_multiplier;
  const char* suffix = m == 1.0 ? "100" : m == 0.75 ? "075" : m == 0.5 ? "050" : m == 0.35 ? "035" : "100";
  return "mobilenetv3_" + c.arch + "_" + suffix;
}

void write_hub_config(const std::string& path, const nn::MobileNetV3Config& c, int head_features, const ImgPrep& prep, const std::vector<std::string>& labels) {
  std::string pc = "{";
  pc += "\"input_size\":[3," + std::to_string(prep.size) + "," + std::to_string(prep.size) + "],";
  pc += "\"interpolation\":\"";
  pc += prep.filter == io::Filter::Bilinear ? "bilinear" : prep.filter == io::Filter::Nearest ? "nearest" : prep.filter == io::Filter::Lanczos ? "lanczos" : prep.filter == io::Filter::Hamming ? "hamming" : prep.filter == io::Filter::Box ? "box" : "bicubic";
  pc += "\",\"crop_pct\":" + fmt("%.12g", static_cast<double>(prep.size) / prep.resize) + ",";
  pc += fmt("\"mean\":[%.6g,%.6g,%.6g],\"std\":[%.6g,%.6g,%.6g]}", prep.mean[0], prep.mean[1], prep.mean[2], prep.stdv[0], prep.stdv[1], prep.stdv[2]);
  JsonOut j;
  j.str("architecture", arch_name(c)).integer("num_classes", c.num_classes).integer("num_features", head_features).str("global_pool", "avg")
      .num("channel_multiplier", c.channel_multiplier).num("depth_multiplier", c.depth_multiplier)
      .raw("pretrained_cfg", pc).raw("label_names", JsonOut::array_of_strings(labels));
  std::ofstream(path) << j.done() << "\n";
}

// Host copies of the BatchNorm running statistics (the graphs never write them; train mode updates them here).
struct BnHost {
  std::map<int, Tensor> stats;   // param node -> tensor
};

// ---- the training pipeline ------------------------------------------------------------------------------------------------------------------------------

struct EvalResult { double loss = kNaN, acc = kNaN; std::vector<std::vector<int>> confusion; };

// Runs an inference program over the examples idx[lo, hi) and returns loss / accuracy / confusion.
EvalResult eval_examples(ImgExec& ex, const nn::MobileNetV3Model& m, BatchBuilder& bb, const std::vector<size_t>& idx, int C, Control& ctl) {
  const int B = m.cfg.batch;
  EvalResult r;
  r.confusion.assign(static_cast<size_t>(C), std::vector<int>(static_cast<size_t>(C), 0));
  if (idx.empty()) return r;
  Tensor images(m.g.node(m.image).shape), labels({B});
  Rng unused(0);
  double loss = 0;
  size_t ok = 0, n = 0;
  for (size_t at = 0; at < idx.size(); at += static_cast<size_t>(B)) {
    if (ctl.cancelled()) return r;
    bb.fill(idx, at, B, false, unused, images, labels);
    ex.set_input(m.image, images);
    ex.run();
    const Tensor lg = ex.read(m.logits);
    const size_t take = std::min<size_t>(static_cast<size_t>(B), idx.size() - at);
    for (size_t b = 0; b < take; ++b) {
      const float* row = lg.data() + b * static_cast<size_t>(C);
      int best = 0;
      for (int c = 1; c < C; ++c) if (row[c] > row[best]) best = c;
      double z = 0;
      for (int c = 0; c < C; ++c) z += std::exp(static_cast<double>(row[c] - row[best]));
      const int y = static_cast<int>(labels[b]);
      loss += std::log(z) - static_cast<double>(row[y] - row[best]);
      ok += best == y; ++n;
      ++r.confusion[static_cast<size_t>(y)][static_cast<size_t>(best)];
    }
  }
  r.loss = loss / static_cast<double>(n);
  r.acc = static_cast<double>(ok) / static_cast<double>(n);
  return r;
}

nn::MobileNetV3Config infer_config(const nn::MobileNetV3Config& base, int batch, int image, int classes) {
  nn::MobileNetV3Config c = base;
  c.batch = batch; c.image = image; c.num_classes = classes;
  c.tune = nn::Tune::None; c.bn = nn::MnV3BnMode::Infer; c.with_loss = false;
  return c;
}

void save_outputs(const ImgClsSpec& sp, const Resolved& base, const nn::MobileNetV3Config& cfg, const nn::MobileNetV3Model& model, const ImgPrep& prep, const ImgClsDataset& data,
                  const Tensor& head_w, const Tensor& head_b, const std::map<std::string, Tensor>* full_params, const ImgClsResult& res) {
  fs::create_directories(sp.out_dir);
  write_head(sp.out_dir + "/head.safetensors", head_w, head_b);
  if (full_params) {
    std::vector<std::pair<std::string, Tensor>> ts;
    for (const auto& kv : *full_params) ts.emplace_back(kv.first, kv.second);
    io::write_safetensors(sp.out_dir + "/model.safetensors", ts);
  }
  write_hub_config(sp.out_dir + "/config.json", cfg, static_cast<int>(model.g.node(model.head_w).shape[1]), prep, data.names);
  JsonOut j;
  j.str("base_model", fs::absolute(sp.model_dir).string()).str("mode", sp.mode == TrainMode::Full ? "full" : "head").integer("image", prep.size)
      .raw("labels", JsonOut::array_of_strings(data.names)).num("accuracy", res.accuracy_after).num("loss", res.loss_after).boolean("held_out", res.held_out)
      .integer("train_images", res.train_images).integer("heldout_images", res.heldout_images).integer("steps", res.steps_done).integer("seed", static_cast<long long>(sp.seed))
      .boolean("freeze_bn", sp.freeze_bn).str("architecture", arch_name(cfg));
  std::ofstream(sp.out_dir + "/imgcls.json") << j.done() << "\n";
  (void)base;
}

// Split of the examples into train / held-out, stratified per class so that every class with enough images shows up in both.
void split_examples(const ImgClsDataset& d, const std::vector<char>& ok, double holdout, Rng& rng, std::vector<size_t>& train, std::vector<size_t>& held) {
  std::vector<std::vector<size_t>> per(d.names.size());
  size_t total = 0;
  for (size_t i = 0; i < d.items.size(); ++i) if (ok[i]) { per[static_cast<size_t>(d.items[i].label)].push_back(i); ++total; }
  const bool do_hold = total >= 20 && holdout > 0;
  for (auto& v : per) {
    for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[rng.below(i)]);
    size_t h = do_hold && v.size() >= 3 ? std::max<size_t>(1, static_cast<size_t>(std::floor(static_cast<double>(v.size()) * holdout))) : 0;
    if (h >= v.size()) h = v.size() - 1;
    for (size_t i = 0; i < v.size(); ++i) (i < h ? held : train).push_back(v[i]);
  }
  for (size_t i = train.size(); i > 1; --i) std::swap(train[i - 1], train[rng.below(i)]);
  std::sort(held.begin(), held.end());
}

// The same folder after symlinks, ".", ".." and trailing slashes. A folder that does not exist yet is compared by its existing part.
bool same_folder(const std::string& a, const std::string& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code e1, e2;
  const fs::path ca = fs::weakly_canonical(a, e1), cb = fs::weakly_canonical(b, e2);
  if (!e1 && !e2) {
    if (ca == cb) return true;
    std::error_code e3;
    return fs::exists(ca, e3) && fs::exists(cb, e3) && fs::equivalent(ca, cb, e3) && !e3;  // bind mounts, hard-linked folders
  }
  auto plain = [](const std::string& x) { fs::path p = fs::path(x).lexically_normal(); if (!p.has_filename() && p.has_parent_path()) p = p.parent_path(); return p; };
  return plain(a) == plain(b);
}

// Training writes config.json (and model.safetensors in Full mode) into out_dir: into the pretrained folder it would replace the very
// files the next run starts from.
void refuse_overwriting_the_model(const std::string& out_dir, const std::string& model_dir, const Resolved& base) {
  const std::string* guarded[] = {&model_dir, &base.weights_dir, &base.prep_dir};
  for (const std::string* g : guarded)
    if (same_folder(out_dir, *g))
      throw std::runtime_error("the output folder " + out_dir + " is the model folder" + (*g == model_dir ? "" : " " + *g + " this run starts from") +
                               ": training would overwrite its config.json" + (fs::exists(*g + "/model.safetensors") ? " and model.safetensors" : "") + ". Give --out a different folder");
}

void validate_spec(const ImgClsSpec& sp) {
  if (sp.batch < 1 || sp.batch > 256) throw std::runtime_error("batch must be in [1, 256]");
  if (sp.steps < 0 || sp.steps > 10000000) throw std::runtime_error("steps must be >= 0");
  if (!std::isfinite(sp.lr) || sp.lr <= 0 || !std::isfinite(sp.weight_decay) || sp.weight_decay < 0 || !std::isfinite(sp.label_smoothing) || sp.label_smoothing < 0 || sp.label_smoothing >= 1)
    throw std::runtime_error("lr must be positive, weight_decay >= 0, label_smoothing in [0, 1)");
  if (!std::isfinite(sp.head_lr) || sp.head_lr <= 0 || !std::isfinite(sp.head_l2) || sp.head_l2 < 0) throw std::runtime_error("head_lr must be positive and head_l2 >= 0");
  if (!(sp.holdout >= 0 && sp.holdout <= 0.5)) throw std::runtime_error("holdout must be in [0, 0.5]");
  if (sp.aug_copies < 1 || sp.aug_copies > 50) throw std::runtime_error("aug_copies must be in [1, 50]");
  if (!std::isfinite(sp.pause_above_c) || sp.min_battery_pct < 0 || sp.min_battery_pct > 100) throw std::runtime_error("invalid pause_above_c / min_battery_pct");
  if (sp.out_dir.empty()) throw std::runtime_error("an output folder is required");
}

}  // namespace

int centre_crop_offset(int dim, int crop) { return center_offset(dim, crop); }

int square_window_offset(int dim, int resize, int size) {
  if (dim <= resize) return 0;
  return center_offset(dim, size) - center_offset(resize, size);
}

size_t image_cache_mb(const ImgClsSpec& sp) { return sp.cache_mb ? sp.cache_mb : (sp.mode == TrainMode::Full ? kImgCacheMbFull : kImgCacheMbHead); }

ImgExecFactory cpu_img_exec_factory() {
  return [](Graph g, int loss, std::vector<int> keep, bool with_backward) -> std::unique_ptr<ImgExec> {
    return std::make_unique<CpuExec>(std::move(g), loss, std::move(keep), with_backward);
  };
}

ImgClsResult train_image_classifier(const ImgExecFactory& device, const ImgClsSpec& sp, const EventSink& sink, Control& ctl) {
  const Emit em{sink};
  validate_spec(sp);
  ImgClsResult res;
  res.out_dir = sp.out_dir;
  res.full = sp.mode == TrainMode::Full;
  const auto t_total = std::chrono::steady_clock::now();
  // The model first: a missing model folder, or an output folder that would overwrite it, is refused before anything is written.
  const Resolved base = resolve_model(sp.model_dir, "");
  refuse_overwriting_the_model(sp.out_dir, sp.model_dir, base);
  // The output folder must be usable now, not after an hour of training.
  const bool out_existed = fs::exists(sp.out_dir);
  {
    std::error_code ec;
    fs::create_directories(sp.out_dir, ec);
    const std::string probe = sp.out_dir + "/.write_test";
    std::ofstream t(probe);
    if (ec || !t) throw std::runtime_error("cannot write to the output folder " + sp.out_dir);
    t.close();
    fs::remove(probe, ec);
  }
  auto drop_empty_out = [&] { if (!out_existed) { std::error_code ec; fs::remove(sp.out_dir, ec); } };  // remove() leaves a folder that holds results
  struct Cleanup { std::function<void()> f; ~Cleanup() { f(); } } cleanup{drop_empty_out};  // also on exceptions: a refused run leaves no empty folder behind

  em.stage("prepare");
  ImgPrep prep = read_img_prep(base.prep_dir, sp.image);
  prep.fast_jpeg = sp.fast_jpeg;
  ImgClsDataset data = load_image_dataset(sp.data);
  const int C = static_cast<int>(data.names.size());
  if (data.items.size() < 4) throw std::runtime_error("the data needs at least 4 images");
  {
    std::string names;
    for (size_t i = 0; i < data.names.size() && i < 12; ++i) names += " " + data.names[i];
    if (data.names.size() > 12) names += " ...";
    em.log(fmt("images: %zu in %d classes:%s", data.items.size(), C, names.c_str()));
  }
  em.log(fmt("model: %s (%s), input %dx%d, shorter side resized to %d (%s), centre crop", sp.model_dir.c_str(), arch_name(base.cfg).c_str(), prep.size, prep.size, prep.resize,
             prep.filter == io::Filter::Bicubic ? "bicubic" : prep.filter == io::Filter::Bilinear ? "bilinear" : "other filter"));
  Rng rng(sp.seed);

  em.stage("cache");
  auto t0 = std::chrono::steady_clock::now();
  std::vector<char> decoded;
  SquareCache cache(data, prep, image_cache_mb(sp), sp.threads, em, ctl, &decoded);
  if (ctl.cancelled()) { res.cancelled = true; drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
  {  // images that could not be read are skipped, but every class must keep some: a head with a class that never saw an example is useless
    size_t good = 0;
    std::vector<int> per(data.names.size(), 0);
    for (size_t i = 0; i < data.items.size(); ++i) if (decoded[i]) { ++good; ++per[static_cast<size_t>(data.items[i].label)]; }
    for (size_t c = 0; c < per.size(); ++c)
      if (per[c] == 0) throw std::runtime_error("class \"" + data.names[c] + "\" has no readable image (see the skipped files above)");
    if (good < 4) throw std::runtime_error("fewer than 4 readable images");
    if (good < data.items.size()) em.log(fmt("%zu of %zu images are unreadable and were skipped", data.items.size() - good, data.items.size()));
  }
  em.log(fmt("decoded %zu images in %.1fs", data.items.size(), elapsed(t0)));

  std::vector<size_t> train_idx, held_idx;
  split_examples(data, decoded, sp.holdout, rng, train_idx, held_idx);
  res.train_images = static_cast<int>(train_idx.size());
  res.heldout_images = static_cast<int>(held_idx.size());
  res.held_out = !held_idx.empty();
  res.labels = data.names;
  em.log(fmt("split: %zu training, %zu held-out", train_idx.size(), held_idx.size()));
  const std::vector<size_t>& eval_idx = held_idx.empty() ? train_idx : held_idx;
  res.loss_before = std::log(static_cast<double>(C));
  res.accuracy_before = 1.0 / C;

  // The model: backbone weights from the checkpoint, a new head (or the old one when it already has these classes).
  const bool keep_head = base.head_in_weights && base.cfg.num_classes == C && base.labels == data.names;
  nn::MobileNetV3Config tcfg = base.cfg;
  tcfg.batch = sp.batch; tcfg.image = prep.size; tcfg.num_classes = C;
  BatchBuilder bb{cache, data, prep};
  Gate gate(sp, ctl, em);
  ThermalConfig tc;
  tc.enabled = sp.thermal != "off";
  tc.observe_only = sp.thermal == "log";
  if (!std::isnan(sp.temp_soft)) tc.soft_gpu = sp.temp_soft;
  if (!std::isnan(sp.temp_hard)) tc.hard_gpu = sp.temp_hard;
  if (!std::isnan(sp.cpu_soft)) tc.soft_cpu = sp.cpu_soft;
  if (!std::isnan(sp.cpu_hard)) tc.hard_cpu = sp.cpu_hard;
  if (!std::isnan(sp.min_duty)) tc.min_duty = sp.min_duty;
  ThermalGovernor gov = ThermalGovernor::for_system(tc);

  // load_into: backbone from the checkpoint (+ head), recording BatchNorm statistics on the host
  auto load_into = [&](const nn::MobileNetV3Model& m, ImgExec& ex, BnHost* host) {
    io::SafetensorsFile file(base.weights);
    nn::LoadOptions lo;
    lo.skip_head = !keep_head;
    std::set<int> bn_nodes;
    for (const auto& b : m.bns) { bn_nodes.insert(b.mean); bn_nodes.insert(b.var); }
    nn::load_mobilenetv3(m, file, [&](int id, const Tensor& t) {
      ex.set_param(id, t);
      if (host && bn_nodes.count(id)) host->stats[id] = t;
    }, &lo);
    if (!keep_head) {
      Tensor w(m.g.node(m.head_w).shape), b(m.g.node(m.head_b).shape);
      nn::init_mobilenetv3_head(w, b, sp.seed * 31 + 7);
      ex.set_param(m.head_w, w);
      ex.set_param(m.head_b, b);
    }
  };

  if (sp.mode == TrainMode::HeadOnly) {
    // ---- features of the frozen backbone, once ----
    em.stage("load");
    const int steps = sp.steps > 0 ? sp.steps : 300;
    nn::MobileNetV3Config fcfg = infer_config(tcfg, sp.batch, prep.size, C);
    const nn::MobileNetV3Model fm = nn::build_mobilenetv3(fcfg);
    t0 = std::chrono::steady_clock::now();
    auto ex = device(fm.g, fm.logits, {fm.features}, false);
    load_into(fm, *ex, nullptr);
    const int H = static_cast<int>(fm.g.node(fm.features).shape[1]);
    em.log(fmt("backbone loaded in %.1fs on %s, forward-only program at batch %d: %.1f MB of activations", elapsed(t0), ex->name().c_str(), sp.batch, ex->arena_mb()));
    // rows: every training image `aug_copies` times (copy 0 = centre crop), then the held-out images (centre crop)
    std::vector<size_t> row_example;
    std::vector<char> row_aug;
    for (size_t k = 0; k < train_idx.size(); ++k) for (int c = 0; c < sp.aug_copies; ++c) { row_example.push_back(train_idx[k]); row_aug.push_back(c > 0); }
    const size_t n_train_rows = row_example.size();
    for (size_t e : held_idx) { row_example.push_back(e); row_aug.push_back(0); }
    const size_t N = row_example.size();
    std::vector<float> feats(N * static_cast<size_t>(H));
    std::vector<int> ys(N);
    for (size_t r = 0; r < N; ++r) ys[r] = data.items[row_example[r]].label;
    em.stage("features");
    const int B = sp.batch;
    const size_t batches = (N + static_cast<size_t>(B) - 1) / static_cast<size_t>(B);
    Tensor images({B, 3, prep.size, prep.size}), labels({B});
    t0 = std::chrono::steady_clock::now();
    auto tl = t0;
    const size_t every = std::max<size_t>(1, batches / 10);
    Rng aug_rng(sp.seed * 17 + 3);
    for (size_t bi = 0; bi < batches; ++bi) {
      if (!gate.pass()) { res.cancelled = true; break; }
      const auto st = std::chrono::steady_clock::now();
      const size_t first = bi * static_cast<size_t>(B);
      const size_t take = std::min<size_t>(static_cast<size_t>(B), N - first);
      const size_t per = static_cast<size_t>(3) * prep.size * prep.size;
      for (int b = 0; b < B; ++b) {
        const size_t r = std::min(first + static_cast<size_t>(b), N - 1);
        const io::Image& sq = cache.get(row_example[r]);
        int x0 = center_offset(sq.width, prep.size), y0 = center_offset(sq.height, prep.size);
        bool flip = false;
        if (row_aug[r]) {
          x0 = sq.width > prep.size ? static_cast<int>(aug_rng.below(static_cast<size_t>(sq.width - prep.size) + 1)) : 0;
          y0 = sq.height > prep.size ? static_cast<int>(aug_rng.below(static_cast<size_t>(sq.height - prep.size) + 1)) : 0;
          flip = aug_rng.next() & 1;
        }
        crop_to_chw(sq, prep.size, x0, y0, flip, prep, images.data() + static_cast<size_t>(b) * per);
      }
      ex->set_input(fm.image, images);
      ex->run();
      const Tensor pf = ex->read(fm.features);
      for (size_t b = 0; b < take; ++b) std::memcpy(&feats[(first + b) * static_cast<size_t>(H)], pf.data() + b * static_cast<size_t>(H), static_cast<size_t>(H) * sizeof(float));
      if (tc.enabled) {
        const double sleep_ms = gov.after_step(1000 * elapsed(st), elapsed(t0));
        if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
      }
      if ((bi + 1) % every == 0 || bi + 1 == batches) {
        Event e; e.kind = Event::Kind::Progress; e.step = static_cast<int>(bi + 1); e.steps = static_cast<int>(batches);
        e.ms_per_step = 1000 * elapsed(tl) / static_cast<double>(every); e.peak_mb = peak_mb_now();
        if (tc.enabled) { e.gpu_c = gov.hottest(ThermalClass::Gpu); e.cpu_c = gov.hottest(ThermalClass::Cpu); e.skin_c = gov.hottest(ThermalClass::Skin); }
        em.log(fmt("features: %zu/%zu images  %.0f ms per batch of %d  mem %.0f MB", std::min(N, (bi + 1) * static_cast<size_t>(B)), N, e.ms_per_step, B, e.peak_mb));
        em.progress(e);
        tl = std::chrono::steady_clock::now();
      }
    }
    ex.reset();
    if (res.cancelled) { drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
    const double feat_s = elapsed(t0);
    std::vector<size_t> tr, va;
    for (size_t r = 0; r < n_train_rows; ++r) tr.push_back(r);
    for (size_t r = n_train_rows; r < N; ++r) va.push_back(r);
    em.stage("fit");
    em.log(fmt("fitting the head on %zu cached feature vectors (%d classes x %d features): %d steps, lr %g, l2 %g", tr.size(), C, H, steps, sp.head_lr, sp.head_l2));
    double fit_ms = 0;
    HeadFit fit = fit_head(feats, ys, tr, va, C, H, steps, sp.head_lr, sp.head_l2, sp.log_every > 0 ? sp.log_every : std::max(1, steps / 10), em, [&] { return gate.pass(); }, &fit_ms);
    if (ctl.cancelled()) { res.cancelled = true; drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
    res.steps_done = steps;
    res.loss_after = fit.val_loss; res.accuracy_after = fit.val_acc; res.train_accuracy = fit.train_acc;
    res.confusion = fit.confusion;
    res.seconds = elapsed(t_total);
    res.ms_per_step = 1000 * feat_s / static_cast<double>(std::max<size_t>(batches, 1));
    res.peak_mb = peak_mb_now();
    em.log(fmt("%s accuracy after training: %.1f%%  loss %.4f  (chance %.1f%%, training accuracy %.1f%%)  features %.1fs, fit %.1fs, total %.1fs, peak %.0f MB", held_idx.empty() ? "training-set" : "held-out",
               100 * res.accuracy_after, res.loss_after, 100 * res.accuracy_before, 100 * res.train_accuracy, feat_s, fit_ms * steps / 1000, res.seconds, res.peak_mb));
    em.stage("save");
    nn::MobileNetV3Config hc = infer_config(tcfg, 1, prep.size, C);
    const nn::MobileNetV3Model hm = nn::build_mobilenetv3(hc);
    save_outputs(sp, base, hc, hm, prep, data, fit.w, fit.b, nullptr, res);
    em.log(fmt("classification head saved to %s/ (head.safetensors, config.json, imgcls.json); the backbone stays %s", sp.out_dir.c_str(), sp.model_dir.c_str()));
    Event done; done.kind = Event::Kind::Result; done.loss = res.loss_after; done.text = sp.out_dir;
    em.progress(done);
    em.stage("done");
    return res;
  }

  // ---- full fine-tuning ----
  em.stage("load");
  const int steps = sp.steps > 0 ? sp.steps : 120;
  nn::MobileNetV3Config fc = tcfg;
  fc.tune = nn::Tune::All;
  fc.bn = sp.freeze_bn ? nn::MnV3BnMode::Infer : nn::MnV3BnMode::Train;
  fc.train_bn_affine = sp.train_bn_affine;
  fc.with_loss = true;
  fc.label_smoothing = static_cast<float>(sp.label_smoothing);
  if (!sp.freeze_bn && sp.batch < 8) em.log("warning: batch-statistics BatchNorm with fewer than 8 images per step gives noisy statistics; use --freeze-bn 1 (the default) for small batches");
  const nn::MobileNetV3Model tm = nn::build_mobilenetv3(fc);
  std::vector<int> keep{tm.logits};
  for (const auto& b : tm.bns) if (b.stats >= 0) keep.push_back(b.stats);
  t0 = std::chrono::steady_clock::now();
  std::unique_ptr<ImgExec> ex = device(tm.g, tm.loss, keep, true);
  BnHost host;
  load_into(tm, *ex, &host);
  ex->use_adamw(static_cast<float>(sp.lr), static_cast<float>(sp.weight_decay));
  em.log(fmt("model loaded in %.1fs on %s: %lld parameters (%lld trainable), activations %.1f MB planned, BatchNorm %s, %s", elapsed(t0), ex->name().c_str(),
             static_cast<long long>(nn::mobilenetv3_param_count(tm)), static_cast<long long>(nn::mobilenetv3_param_count(tm, true)), ex->arena_mb(),
             sp.freeze_bn ? "frozen (pretrained running statistics)" : "batch statistics", keep_head ? "continuing from the saved head" : "new classification head"));
  em.log(fmt("full fine-tuning: batch %d, %d steps (%.1f epochs of %zu images), AdamW lr %g (10%% warm-up, cosine), %s", sp.batch, steps,
             static_cast<double>(steps) * sp.batch / static_cast<double>(train_idx.size()), train_idx.size(), sp.lr, sp.augment ? "random crop + flip" : "no augmentation"));
  const int warm = std::max(1, steps / 10);
  const int log_every = sp.log_every > 0 ? sp.log_every : std::max(1, steps / 10);
  Tensor images({sp.batch, 3, prep.size, prep.size}), labels({sp.batch});
  std::vector<size_t> order = train_idx;
  size_t pos = 0;
  double acc_loss = 0, acc_ms = 0, acc_duty = 0;
  int cnt = 0;
  auto tlog = std::chrono::steady_clock::now();
  em.stage("train");
  t0 = std::chrono::steady_clock::now();
  Rng aug_rng(sp.seed * 29 + 5);
  for (int step = 0; step < steps; ++step) {
    if (!gate.pass()) { res.cancelled = true; break; }
    const float f = step < warm ? static_cast<float>(step + 1) / static_cast<float>(warm)
                                : 0.1f + 0.45f * (1.0f + std::cos(3.14159265f * static_cast<float>(step - warm) / static_cast<float>(std::max(1, steps - warm))));
    ex->set_lr(static_cast<float>(sp.lr) * f);
    const auto st = std::chrono::steady_clock::now();
    if (pos + static_cast<size_t>(sp.batch) > order.size()) {  // next epoch: reshuffle, drop the incomplete tail so a batch never repeats an image
      for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[aug_rng.below(i)]);
      pos = 0;
    }
    bb.fill(order, pos, sp.batch, sp.augment, aug_rng, images, labels);
    pos += static_cast<size_t>(sp.batch);
    ex->set_input(tm.image, images);
    ex->set_input(tm.labels, labels);
    const float loss = ex->train_step();
    if (!std::isfinite(loss)) throw std::runtime_error("loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    if (!sp.freeze_bn) {  // running statistics of batch-statistics BatchNorm, folded in on the host (momentum 0.1 like torch)
      for (const auto& b : tm.bns) {
        const Tensor st_t = ex->read(b.stats);
        nn::update_running_stats(host.stats.at(b.mean), host.stats.at(b.var), st_t.data(), 0.1f);
      }
    }
    const double step_ms = 1000 * elapsed(st);
    if (tc.enabled) {
      const double sleep_ms = gov.after_step(step_ms, elapsed(t0));
      if (sleep_ms > 1.0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_ms));
      acc_duty += gov.duty();
    }
    acc_loss += loss; acc_ms += step_ms; ++cnt;
    res.steps_done = step + 1;
    if ((step + 1) % log_every == 0 || step + 1 == steps) {
      const double dt = elapsed(tlog);
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1; e.steps = steps; e.loss = acc_loss / cnt; e.lr = sp.lr * f; e.ms_per_step = 1000 * dt / cnt; e.compute_ms = acc_ms / cnt; e.peak_mb = peak_mb_now();
      if (tc.enabled) { e.duty = acc_duty / cnt; e.gpu_c = gov.hottest(ThermalClass::Gpu); e.cpu_c = gov.hottest(ThermalClass::Cpu); e.skin_c = gov.hottest(ThermalClass::Skin); }
      const PowerState ps = read_power_state();
      if (ps.known) { e.battery_pct = ps.capacity; e.battery_status = ps.status; e.battery_ma = ps.current_ma; }
      std::string line = fmt("step %4d/%d  loss %.4f  lr %.2e  %.0f ms/step (compute %.0f)  %.1f img/s  mem %.0f MB", e.step, e.steps, e.loss, e.lr, e.ms_per_step, e.compute_ms, 1000.0 * sp.batch / e.ms_per_step, e.peak_mb);
      if (tc.enabled) {
        line += fmt("  duty %.0f%%", 100 * e.duty);
        const double t[3] = {e.gpu_c, e.cpu_c, e.skin_c};
        const char* nm[3] = {"gpu", "cpu", "skin"};
        for (int k = 0; k < 3; ++k) if (!std::isnan(t[k])) line += fmt(" %s %.0fC", nm[k], t[k]);
      }
      if (ps.known) line += fmt("  batt %d%% %s", ps.capacity, ps.status.c_str());
      em.log(line);
      em.progress(e);
      acc_loss = 0; acc_ms = 0; acc_duty = 0; cnt = 0; tlog = std::chrono::steady_clock::now();
    }
  }
  const double train_s = elapsed(t0);
  if (res.cancelled) { drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
  res.ms_per_step = 1000 * train_s / std::max(1, res.steps_done);

  // ---- collect the weights, free the training program, evaluate with an inference program ----
  em.stage("evaluate");
  std::map<std::string, Tensor> params;
  for (const auto& [name, id] : tm.params) {
    if (host.stats.count(id)) params[name] = host.stats.at(id);
    else params[name] = ex->get_param(id);
  }
  ex.reset();
  nn::MobileNetV3Config ecfg = infer_config(tcfg, sp.batch, prep.size, C);
  if (tcfg.bn_eps != nn::kTimmBnEps) {
    // The weights come from a torchvision checkpoint (BatchNorm eps 1e-3). The folder is written as timm (eps 1e-5), and
    // gamma (x - mean) / sqrt(var + 1e-3) == gamma (x - mean) / sqrt((var + 1e-3 - 1e-5) + 1e-5): the running variances absorb the
    // difference, so the saved model computes the same function under timm's epsilon, in timm and in this engine alike. The model
    // that is evaluated below is the one that gets saved.
    const float shift = tcfg.bn_eps - nn::kTimmBnEps;
    for (auto& [name, t] : params)
      if (name.size() > 12 && name.compare(name.size() - 12, 12, ".running_var") == 0)
        for (size_t i = 0; i < t.numel(); ++i) t[i] += shift;
    ecfg.bn_eps = nn::kTimmBnEps;
  }
  const nn::MobileNetV3Model em_model = nn::build_mobilenetv3(ecfg);
  std::unique_ptr<ImgExec> ev = device(em_model.g, em_model.logits, {}, false);
  for (const auto& [name, id] : em_model.params) ev->set_param(id, params.at(name));
  const EvalResult er = eval_examples(*ev, em_model, bb, eval_idx, C, ctl);
  if (ctl.cancelled()) { res.cancelled = true; drop_empty_out(); em.log("cancelled: nothing saved"); em.stage("done"); return res; }
  res.loss_after = er.loss; res.accuracy_after = er.acc; res.confusion = er.confusion;
  const EvalResult tr_eval = held_idx.empty() ? er : eval_examples(*ev, em_model, bb, std::vector<size_t>(train_idx.begin(), train_idx.begin() + static_cast<std::ptrdiff_t>(std::min<size_t>(train_idx.size(), 64))), C, ctl);
  res.train_accuracy = tr_eval.acc;
  ev.reset();
  res.seconds = elapsed(t_total);
  res.peak_mb = peak_mb_now();
  em.log(fmt("%s accuracy after training: %.1f%%  loss %.4f  (chance %.1f%%)  %.0f ms/step, training %.1fs, total %.1fs, peak %.0f MB", held_idx.empty() ? "training-set" : "held-out", 100 * res.accuracy_after,
             res.loss_after, 100 * res.accuracy_before, res.ms_per_step, train_s, res.seconds, res.peak_mb));
  em.stage("save");
  save_outputs(sp, base, ecfg, em_model, prep, data, params.at("classifier.weight"), params.at("classifier.bias"), &params, res);
  em.log(fmt("fine-tuned model saved to %s/ (model.safetensors in timm naming, head.safetensors, config.json, imgcls.json)", sp.out_dir.c_str()));
  Event done; done.kind = Event::Kind::Result; done.loss = res.loss_after; done.text = sp.out_dir;
  em.progress(done);
  em.stage("done");
  return res;
}

// ---- prediction ------------------------------------------------------------------------------------------------------------------------------------------

std::vector<ImgPrediction> predict_images(const ImgExecFactory& device, const ImgPredictSpec& sp, ImgPredictStats* stats) {
  if (sp.images.empty()) throw std::runtime_error("no images to classify");
  if (sp.topk < 1 || sp.topk > 1000) throw std::runtime_error("topk must be in [1, 1000]");
  if (sp.batch < 1 || sp.batch > 256) throw std::runtime_error("batch must be in [1, 256]");
  const auto t_load = std::chrono::steady_clock::now();
  Resolved r = resolve_model(sp.model_dir, sp.head);
  ImgPrep prep = read_img_prep(r.prep_dir, sp.image);
  prep.fast_jpeg = sp.fast_jpeg;
  std::vector<std::string> labels = r.labels;
  if (!sp.labels_file.empty()) {
    labels.clear();
    std::ifstream f(sp.labels_file);
    if (!f) throw std::runtime_error("cannot open labels file " + sp.labels_file);
    std::string line;
    while (std::getline(f, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
      if (!line.empty()) labels.push_back(line);
    }
    if (static_cast<int>(labels.size()) != r.cfg.num_classes)
      throw std::runtime_error(fmt("%s lists %zu class names but the model has %d classes", sp.labels_file.c_str(), labels.size(), r.cfg.num_classes));
  }
  const int B = std::min<int>(sp.batch, static_cast<int>(sp.images.size()));
  nn::MobileNetV3Config c = infer_config(r.cfg, B, prep.size, r.cfg.num_classes);
  const nn::MobileNetV3Model m = nn::build_mobilenetv3(c);
  auto ex = device(m.g, m.logits, {}, false);
  {
    io::SafetensorsFile file(r.weights);
    nn::LoadOptions lo;
    lo.skip_head = !r.head_in_weights;
    nn::load_mobilenetv3(m, file, [&](int id, const Tensor& t) { ex->set_param(id, t); }, &lo);
    if (!r.head_in_weights) load_head_file(r.head_file, m, [&](int id, const Tensor& t) { ex->set_param(id, t); });
  }
  const int C = c.num_classes;
  if (stats) { stats->load_s = elapsed(t_load); stats->classes = C; stats->device = ex->name(); }
  std::vector<ImgPrediction> out(sp.images.size());
  Tensor images({B, 3, prep.size, prep.size});
  const size_t per = static_cast<size_t>(3) * prep.size * prep.size;
  const auto t_run = std::chrono::steady_clock::now();
  size_t good = 0;
  for (size_t at = 0; at < sp.images.size(); at += static_cast<size_t>(B)) {
    const size_t take = std::min<size_t>(static_cast<size_t>(B), sp.images.size() - at);
    std::vector<char> ok(take, 0);
    std::fill(images.data(), images.data() + images.numel(), 0.0f);
    for (size_t b = 0; b < take; ++b) {
      out[at + b].path = sp.images[at + b];
      try {
        const io::Image sq = load_square(sp.images[at + b], prep);
        crop_to_chw(sq, prep.size, center_offset(sq.width, prep.size), center_offset(sq.height, prep.size), false, prep, images.data() + b * per);
        ok[b] = 1;
        ++good;
      } catch (const std::exception& e) {
        out[at + b].error = e.what();
      }
    }
    ex->set_input(m.image, images);
    ex->run();
    const Tensor lg = ex->read(m.logits);
    for (size_t b = 0; b < take; ++b) {
      if (!ok[b]) continue;
      const float* row = lg.data() + b * static_cast<size_t>(C);
      std::vector<int> idx(static_cast<size_t>(C));
      std::iota(idx.begin(), idx.end(), 0);
      const size_t k = std::min<size_t>(static_cast<size_t>(sp.topk), static_cast<size_t>(C));
      std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), [&](int x, int y) { return row[x] > row[y] || (row[x] == row[y] && x < y); });
      double z = 0;
      for (int cc = 0; cc < C; ++cc) z += std::exp(static_cast<double>(row[cc] - row[idx[0]]));
      for (size_t j = 0; j < k; ++j) {
        ClassScore s;
        const int ci = idx[j];
        s.label = static_cast<size_t>(ci) < labels.size() ? labels[static_cast<size_t>(ci)] : "class " + std::to_string(ci);
        s.probability = std::exp(static_cast<double>(row[ci] - row[idx[0]])) / z;
        out[at + b].top.push_back(std::move(s));
      }
    }
  }
  if (stats && good) stats->ms_per_image = 1000 * elapsed(t_run) / static_cast<double>(good);
  return out;
}

}  // namespace aic::engine
