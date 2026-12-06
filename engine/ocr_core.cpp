// aic:cpu-only (no OpenCL: linked into the CPU test suite)
// Device-independent core of the OCR trainer: data, CRNN training loop, evaluation, saving and loading, prediction, and the CPU
// executor as an OcrDevice. See engine/ocr.h for the contract.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

#include "engine/ocr.h"
#include "io/json.h"
#include "io/ocr_dataset.h"
#include "io/safetensors.h"
#include "io/synth_text.h"
#include "nn/batchnorm_stats.h"
#include "nn/ctc_decode.h"

namespace aic::engine {

namespace fs = std::filesystem;
using nn::CrnnConfig;
using nn::CrnnMode;
using nn::CrnnNet;

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("ocr: " + m); }

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

void emit(const EventSink& sink, const Event& e) { if (sink) sink(e); }
void log(const EventSink& sink, const std::string& line) { Event e; e.kind = Event::Kind::Log; e.text = line; emit(sink, e); }
void stage(const EventSink& sink, const char* s) { Event e; e.kind = Event::Kind::Stage; e.text = s; emit(sink, e); }

double elapsed_s(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

// ---- CPU executor as a device ---------------------------------------------------------------------------------------------

class CpuRunner final : public OcrRunner {
 public:
  CpuRunner(Program p, const OcrOptimizer& o) : ex_(std::move(p)), opt_(o) {
    const auto& pgs = ex_.program().param_grads;
    for (const auto& pg : pgs) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      m_.emplace_back(n, 0.0f);
      v_.emplace_back(n, 0.0f);
    }
  }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void set_param(int node, const Tensor& t) override {
    Tensor& dst = ex_.param(node);
    if (!dst.same_shape(t)) fail("set_param: shape mismatch");
    dst = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::copy(ex_.value(node), ex_.value(node) + t.numel(), t.data());
    return t;
  }
  void run() override { ex_.run(); }
  float step(float lr, double clip, double* grad_norm) override {
    ex_.run();
    const auto& pgs = ex_.program().param_grads;
    double ss = 0;
    for (const auto& pg : pgs) {
      const float* g = ex_.value(pg.second);
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      for (size_t i = 0; i < n; ++i) ss += static_cast<double>(g[i]) * g[i];
    }
    const double gn = std::sqrt(ss);
    if (grad_norm) *grad_norm = gn;
    const float loss = ex_.loss();
    if (!std::isfinite(gn)) return loss;  // a poisoned step is skipped, the weights and the Adam state stay as they were
    const float scale = (clip > 0 && gn > clip) ? static_cast<float>(clip / gn) : 1.0f;
    ++t_;
    const float bc1 = 1.0f - std::pow(opt_.beta1, static_cast<float>(t_)), bc2 = 1.0f - std::pow(opt_.beta2, static_cast<float>(t_));
    for (size_t k = 0; k < pgs.size(); ++k) {
      Tensor& w = ex_.param(pgs[k].first);
      const float* g = ex_.value(pgs[k].second);
      float* m = m_[k].data();
      float* v = v_[k].data();
      float* wp = w.data();
      for (size_t i = 0; i < w.numel(); ++i) {
        const float gi = g[i] * scale;
        m[i] = opt_.beta1 * m[i] + (1.0f - opt_.beta1) * gi;
        v[i] = opt_.beta2 * v[i] + (1.0f - opt_.beta2) * gi * gi;
        wp[i] -= lr * (m[i] / bc1 / (std::sqrt(v[i] / bc2) + opt_.eps) + opt_.weight_decay * wp[i]);
      }
    }
    return loss;
  }

 private:
  Executor ex_;
  OcrOptimizer opt_;
  std::vector<std::vector<float>> m_, v_;
  long t_ = 0;
};

class CpuDevice final : public OcrDevice {
 public:
  std::string name() const override { return "cpu"; }
  int64_t align_floats() const override { return 16; }
  std::unique_ptr<OcrRunner> make_runner(Program p, const OcrOptimizer& o) override { return std::make_unique<CpuRunner>(std::move(p), o); }
};

// ---- configuration --------------------------------------------------------------------------------------------------------

CrnnConfig make_config(const OcrSpec& sp, int num_classes) {
  CrnnConfig c;
  if (sp.preset == "small") c = nn::crnn_small(num_classes, sp.batch);
  else if (sp.preset == "standard") c = nn::crnn_standard(num_classes, sp.batch);
  else fail("unknown preset '" + sp.preset + "' (small | standard)");
  if (sp.img_h > 0) c.img_h = sp.img_h;
  if (sp.img_w > 0) c.img_w = sp.img_w;
  if (sp.hidden > 0) c.hidden = sp.hidden;
  c.fused_rnn = sp.fused_rnn;
  c.validate();
  return c;
}

int frames_for(const io::GrayLine& l, int W, int T) {
  return std::clamp(static_cast<int>(std::ceil(static_cast<double>(l.valid_w) * T / W)), 1, T);
}

int frames_needed(const std::vector<int>& label) {
  int n = static_cast<int>(label.size());
  for (size_t i = 1; i < label.size(); ++i) n += label[i] == label[i - 1];
  return n;
}

std::vector<char32_t> cps(const std::string& s) { return io::utf8_decode(s); }

// ---- inference ------------------------------------------------------------------------------------------------------------

// One forward-only program (BatchNorm with running statistics) bound to a weight set.
class Inference {
 public:
  Inference(OcrDevice& dev, CrnnConfig cfg, const std::map<std::string, Tensor>& weights) : cfg_(std::move(cfg)) {
    Graph g;
    net_ = nn::build_crnn(g, cfg_, CrnnMode::Eval);
    Program p = compile(std::move(g), net_.log_probs, {net_.log_probs}, dev.align_floats(), false);
    runner_ = dev.make_runner(std::move(p), OcrOptimizer());
    for (const auto& [name, node] : net_.params) {
      auto it = weights.find(name);
      if (it == weights.end()) fail("weights are missing '" + name + "'");
      runner_->set_param(node, it->second);
    }
    x_ = Tensor({cfg_.batch, cfg_.in_ch, cfg_.img_h, cfg_.img_w});
  }
  // lines.size() <= batch; returns log-probabilities [T, C] per line (frames_for(line) valid rows are meaningful).
  std::vector<std::vector<float>> run(const std::vector<const io::GrayLine*>& lines) {
    if (lines.empty() || static_cast<int>(lines.size()) > cfg_.batch) fail("inference batch size");
    const size_t plane = static_cast<size_t>(cfg_.img_h) * static_cast<size_t>(cfg_.img_w);
    for (int b = 0; b < cfg_.batch; ++b) {
      const io::GrayLine& l = *lines[std::min(lines.size() - 1, static_cast<size_t>(b))];
      io::write_line_floats(l, cfg_.img_h, cfg_.img_w, x_.data() + static_cast<size_t>(b) * plane * static_cast<size_t>(cfg_.in_ch));
    }
    runner_->set_input(net_.x, x_);
    runner_->run();
    const Tensor lp = runner_->read(net_.log_probs);
    const size_t per = static_cast<size_t>(cfg_.seq_len()) * static_cast<size_t>(cfg_.num_classes);
    std::vector<std::vector<float>> out(lines.size());
    for (size_t b = 0; b < lines.size(); ++b) out[b].assign(lp.data() + b * per, lp.data() + (b + 1) * per);
    return out;
  }
  const CrnnConfig& cfg() const { return cfg_; }

 private:
  CrnnConfig cfg_;
  CrnnNet net_;
  std::unique_ptr<OcrRunner> runner_;
  Tensor x_;
};

struct Decoded { std::string greedy, beam; double beam_lp = 0; int frames = 0; };

Decoded decode_line(const std::vector<float>& lp, int frames, const CrnnConfig& cfg, const io::Charset& cs, int beam) {
  Decoded d;
  d.frames = frames;
  d.greedy = cs.decode(nn::ctc_greedy(lp.data(), frames, cfg.num_classes, 0));
  d.beam = d.greedy;
  if (beam > 1) {
    const auto h = nn::ctc_beam_search(lp.data(), frames, cfg.num_classes, 0, beam, 12, 1);
    if (!h.empty()) { d.beam = cs.decode(h[0].labels); d.beam_lp = h[0].log_prob; }
  }
  return d;
}

}  // namespace

std::unique_ptr<OcrDevice> make_cpu_ocr_device() { return std::make_unique<CpuDevice>(); }

double ocr_peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  }
  return 0;
}

// ---- model files ----------------------------------------------------------------------------------------------------------

void save_ocr_model(const std::string& dir, const OcrModel& m) {
  fs::create_directories(dir);
  std::vector<std::pair<std::string, Tensor>> ts;
  for (const auto& sp : nn::crnn_param_specs(m.cfg)) {
    auto it = m.weights.find(sp.name);
    if (it == m.weights.end()) fail("save: no weight '" + sp.name + "'");
    ts.push_back({sp.name, it->second});
  }
  io::write_safetensors(dir + "/model.safetensors", ts);
  std::string blocks;
  for (size_t i = 0; i < m.cfg.blocks.size(); ++i) {
    const auto& b = m.cfg.blocks[i];
    blocks += fmt("%s[%d,%d,%d,%d]", i ? "," : "", b.out, b.pool_h, b.pool_w, b.bn ? 1 : 0);
  }
  std::ofstream cj(dir + "/config.json");
  cj << "{\"format\":\"aic-ocr-1\",\"in_ch\":" << m.cfg.in_ch << ",\"img_h\":" << m.cfg.img_h << ",\"img_w\":" << m.cfg.img_w
     << ",\"blocks\":[" << blocks << "],\"hidden\":" << m.cfg.hidden << ",\"rnn_layers\":" << m.cfg.rnn_layers
     << ",\"bidirectional\":" << (m.cfg.bidirectional ? "true" : "false") << ",\"num_classes\":" << m.cfg.num_classes << "}\n";
  if (!cj) fail("cannot write " + dir + "/config.json");
  std::ofstream cs(dir + "/charset.txt", std::ios::binary);
  cs << m.charset.to_text();
  if (!cs) fail("cannot write " + dir + "/charset.txt");
}

OcrModel load_ocr_model(const std::string& dir) {
  OcrModel m;
  std::error_code ec;
  const auto cfg_size = fs::file_size(dir + "/config.json", ec);
  if (ec || cfg_size > (1u << 20)) fail("no readable config.json (at most 1 MiB) in " + dir);
  io::Json j;
  try { j = io::parse_json(io::read_file(dir + "/config.json")); } catch (const std::exception& e) { fail(std::string("config.json: ") + e.what()); }
  auto geti = [&](const char* k, int lo, int hi) {
    const io::Json* v = j.get(k);
    if (!v || v->type != io::Json::Type::Num || !(v->n >= lo && v->n <= hi) || v->n != std::floor(v->n)) fail(std::string("config.json: '") + k + "' must be an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return static_cast<int>(v->n);
  };
  const io::Json* fmtj = j.get("format");
  if (!fmtj || fmtj->type != io::Json::Type::Str || fmtj->s != "aic-ocr-1") fail("config.json: not an aic-ocr-1 model");
  CrnnConfig& c = m.cfg;
  c.in_ch = geti("in_ch", 1, 16); c.img_h = geti("img_h", 4, 512); c.img_w = geti("img_w", 4, 8192);
  c.hidden = geti("hidden", 1, 4096); c.rnn_layers = geti("rnn_layers", 1, 8); c.num_classes = geti("num_classes", 2, 70000);
  const io::Json* bi = j.get("bidirectional");
  c.bidirectional = !bi || bi->type != io::Json::Type::Bool || bi->b;
  const io::Json* bl = j.get("blocks");
  if (!bl || bl->type != io::Json::Type::Arr || bl->a.empty() || bl->a.size() > 16) fail("config.json: 'blocks' must hold 1..16 entries");
  for (const io::Json& e : bl->a) {
    if (e.type != io::Json::Type::Arr || e.a.size() != 4) fail("config.json: a block is [channels, pool_h, pool_w, batchnorm]");
    for (const io::Json& x : e.a) if (x.type != io::Json::Type::Num || x.n != std::floor(x.n) || x.n < 0 || x.n > 4096) fail("config.json: block numbers must be integers in [0, 4096]");
    c.blocks.push_back({static_cast<int>(e.a[0].n), static_cast<int>(e.a[1].n), static_cast<int>(e.a[2].n), e.a[3].n != 0});
  }
  c.batch = 1;
  try { c.validate(); } catch (const std::exception& e) { fail(std::string("config.json: ") + e.what()); }
  m.charset = io::Charset::load(dir + "/charset.txt");
  if (m.charset.num_classes() != c.num_classes) fail("charset.txt has " + std::to_string(m.charset.num_classes()) + " classes (with the blank) but config.json says " + std::to_string(c.num_classes));
  const io::SafetensorsFile st(dir + "/model.safetensors");
  for (const auto& sp : nn::crnn_param_specs(c)) {
    if (!st.has(sp.name)) fail("model.safetensors has no tensor '" + sp.name + "'");
    const io::TensorInfo& ti = st.tensors().at(sp.name);
    if (ti.shape != sp.shape) fail("tensor '" + sp.name + "' has the wrong shape");
    m.weights[sp.name] = st.load(sp.name);
  }
  return m;
}

// ---- prediction -----------------------------------------------------------------------------------------------------------

std::vector<OcrPrediction> predict_ocr_on(OcrDevice& device, const OcrModel& model, const std::vector<io::Image>& images, int beam) {
  std::vector<OcrPrediction> out;
  if (images.empty()) return out;
  CrnnConfig cfg = model.cfg;
  cfg.batch = static_cast<int>(std::min<size_t>(images.size(), 16));
  Inference inf(device, cfg, model.weights);
  const int T = cfg.seq_len();
  for (size_t i = 0; i < images.size(); i += static_cast<size_t>(cfg.batch)) {
    const size_t n = std::min(static_cast<size_t>(cfg.batch), images.size() - i);
    std::vector<io::GrayLine> lines;
    for (size_t k = 0; k < n; ++k) lines.push_back(io::prepare_gray_line(images[i + k], cfg.img_h, cfg.img_w));
    std::vector<const io::GrayLine*> ptrs;
    for (const auto& l : lines) ptrs.push_back(&l);
    const auto lps = inf.run(ptrs);
    for (size_t k = 0; k < n; ++k) {
      const int frames = frames_for(lines[k], cfg.img_w, T);
      const Decoded d = decode_line(lps[k], frames, cfg, model.charset, beam);
      out.push_back({d.beam, d.greedy, d.beam_lp, frames});
    }
  }
  return out;
}

// ---- training -------------------------------------------------------------------------------------------------------------

namespace {

struct Sample { io::GrayLine line; std::vector<int> label; std::string text; };

// One synthetic line whose label is certain to fit in the frames its width gives (retried with shorter text otherwise).
Sample synth_sample(io::SynthRng& rng, const OcrSpec& sp, const io::Charset& cs, const std::string& draw, const CrnnConfig& cfg) {
  const int T = cfg.seq_len();
  io::SynthStyle st;
  st.height = cfg.img_h; st.width = cfg.img_w; st.jitter = sp.jitter; st.noise = sp.noise;
  int hi = sp.max_len;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const int len = rng.range(std::min(sp.min_len, hi), hi);
    Sample s;
    s.text = io::random_text(rng, draw, len);
    int content = 0;
    io::Image img = io::render_text_line(s.text, st, rng, &content);
    s.label = cs.encode(s.text);
    s.line.w = img.width; s.line.valid_w = content; s.line.pad = 0; s.line.px = std::move(img.pixels);
    if (content < img.width && frames_needed(s.label) <= frames_for(s.line, cfg.img_w, T)) return s;  // content == width: the text may have been clipped
    if (attempt % 4 == 3 && hi > 1 && hi > sp.min_len) --hi;
  }
  fail("cannot render a line that fits " + std::to_string(cfg.img_w) + " px / " + std::to_string(T) + " frames: lower max_len or raise img_w");
}

void check_spec(const OcrSpec& sp) {
  if (sp.steps < 1 || sp.steps > 10000000) fail("steps must be in [1, 10000000]");
  if (sp.batch < 1 || sp.batch > 1024) fail("batch must be in [1, 1024]");
  if (!(sp.lr > 0 && sp.lr < 10) || !(sp.weight_decay >= 0 && sp.weight_decay < 10) || !(sp.clip >= 0)) fail("lr must be in (0, 10), weight_decay >= 0, clip >= 0");
  if (sp.min_len < 1 || sp.max_len < sp.min_len || sp.max_len > 256) fail("line length range must satisfy 1 <= min_len <= max_len <= 256");
  if (sp.eval_lines < 1 || sp.eval_lines > 1000000) fail("eval_lines must be in [1, 1000000]");
  if (!(sp.heldout > 0 && sp.heldout < 1)) fail("heldout must be in (0, 1)");
  if (sp.beam < 0 || sp.beam > 256) fail("beam must be in [0, 256]");
  if (sp.warmup < 0) fail("warmup must be >= 0");
}

}  // namespace

OcrResult train_ocr_on(OcrDevice& dev, const OcrSpec& sp, const EventSink& sink, Control& ctl) {
  check_spec(sp);
  const auto t_start = std::chrono::steady_clock::now();
  OcrResult res;
  res.device = dev.name();
  stage(sink, "prepare");

  // alphabet
  io::Charset cs = sp.charset_file.empty() ? io::Charset::from_text(sp.alphabet) : io::Charset::load(sp.charset_file);
  const bool synthetic = sp.data_dir.empty();
  std::string draw;
  if (synthetic) {
    size_t undrawable = 0;
    for (char32_t c : cs.symbols()) {
      if (c < 0x80 && io::synth_has_glyph(static_cast<char>(c))) draw += static_cast<char>(c);
      else ++undrawable;
    }
    if (draw.empty() || draw.find_first_not_of(' ') == std::string::npos) fail("none of the charset's symbols can be drawn by the built-in font (space, 0-9, A-Z, a-z): use data_dir for other scripts");
    if (undrawable) log(sink, fmt("note: %zu charset symbols have no glyph in the built-in font and are never drawn", undrawable));
  }
  CrnnConfig cfg = make_config(sp, cs.num_classes());
  const int B = cfg.batch, T = cfg.seq_len(), H = cfg.img_h, W = cfg.img_w;
  res.frames = T;
  res.parameters = nn::crnn_param_count(cfg);
  log(sink, fmt("CRNN %s: input %dx%d, %d frames, %d classes (%d symbols + blank), %lld parameters, batch %d, device %s", sp.preset.c_str(), H, W, T, cfg.num_classes, cs.size(),
                static_cast<long long>(res.parameters), B, dev.name().c_str()));

  // data
  io::SynthRng data_rng(sp.seed * 2 + 1);
  std::vector<Sample> heldout;
  io::OcrDataset real;
  std::vector<size_t> train_idx;
  int S = sp.max_len;  // padded label width
  if (synthetic) {
    io::SynthRng eval_rng(sp.seed * 2 + 0x5EED);
    for (int i = 0; i < sp.eval_lines; ++i) heldout.push_back(synth_sample(eval_rng, sp, cs, draw, cfg));
    res.heldout_lines = sp.eval_lines;
    log(sink, fmt("synthetic data: lines of %d-%d characters from \"%s\", %d held-out lines", sp.min_len, sp.max_len, draw.c_str(), sp.eval_lines));
  } else {
    io::OcrLoadOptions lo;
    lo.frames = T;
    real = io::load_ocr_folder(sp.data_dir, cs, H, W, lo);
    const size_t n = real.lines.size();
    if (n < 2) fail("need at least 2 usable lines in " + sp.data_dir);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    io::SynthRng split_rng(sp.seed * 2 + 0xF01D);
    for (size_t i = n - 1; i > 0; --i) std::swap(order[i], order[static_cast<size_t>(split_rng.range(0, static_cast<int>(i)))]);
    const size_t nh = std::clamp<size_t>(static_cast<size_t>(std::lround(sp.heldout * static_cast<double>(n))), 1, n - 1);
    for (size_t i = 0; i < n; ++i) {
      if (i < nh) heldout.push_back({real.lines[order[i]], real.labels[order[i]], real.texts[order[i]]});
      else train_idx.push_back(order[i]);
    }
    S = 1;
    for (size_t i : train_idx) S = std::max<int>(S, static_cast<int>(real.labels[i].size()));
    res.heldout_lines = static_cast<int>(nh);
    res.train_lines = static_cast<int>(train_idx.size());
    log(sink, fmt("data %s: %zu usable lines (%zu skipped), %zu for training, %zu held out", sp.data_dir.c_str(), n, real.skipped, train_idx.size(), nh));
    for (const auto& note : real.skip_notes) log(sink, "  skipped " + note);
  }

  // weights
  std::map<std::string, Tensor> master;
  for (const auto& spec : nn::crnn_param_specs(cfg)) master[spec.name] = nn::crnn_init_param(cfg, spec, sp.seed);

  // training program
  Graph g;
  const CrnnNet net = nn::build_crnn(g, cfg, CrnnMode::Train, S);
  std::vector<int> keep;
  for (const auto& s : net.bn_stats) keep.push_back(s.second);
  OcrOptimizer oo;
  oo.weight_decay = static_cast<float>(sp.weight_decay);
  stage(sink, "train");
  std::unique_ptr<OcrRunner> train;
  {
    const auto tc = std::chrono::steady_clock::now();
    Program prog = compile(std::move(g), net.loss, keep, dev.align_floats(), true);
    train = dev.make_runner(std::move(prog), oo);
    log(sink, fmt("compiled in %.2f s", elapsed_s(tc)));
  }
  for (const auto& [name, node] : net.params) train->set_param(node, master.at(name));

  Tensor xb({B, cfg.in_ch, H, W}), tb({B, S}), il({B}), tl({B});
  const int warm = sp.warmup > 0 ? sp.warmup : std::min(50, sp.steps / 10);
  auto lr_at = [&](int step) {
    const double f = step < warm ? static_cast<double>(step + 1) / warm
                                 : 0.1 + 0.45 * (1.0 + std::cos(3.14159265358979 * (step - warm) / std::max(1, sp.steps - warm)));
    return static_cast<float>(sp.lr * f);
  };
  const int every = sp.log_every > 0 ? sp.log_every : std::max(1, sp.steps / 20);
  size_t cursor = 0;
  std::vector<size_t> order = train_idx;
  io::SynthRng shuffle_rng(sp.seed * 2 + 0xABC);
  double win_loss = 0, win_ms = 0, win_gn = 0, total_ms = 0;
  int win_n = 0;
  bool first_window = true;
  const size_t plane = static_cast<size_t>(H) * static_cast<size_t>(W) * static_cast<size_t>(cfg.in_ch);
  for (int step = 0; step < sp.steps; ++step) {
    while (ctl.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    if (ctl.cancelled()) { res.cancelled = true; break; }
    const auto t0 = std::chrono::steady_clock::now();
    std::fill(tb.data(), tb.data() + tb.numel(), 0.0f);
    for (int b = 0; b < B; ++b) {
      Sample synth;
      const Sample* s = nullptr;
      if (synthetic) {
        synth = synth_sample(data_rng, sp, cs, draw, cfg);
        s = &synth;
        io::write_line_floats(s->line, H, W, xb.data() + static_cast<size_t>(b) * plane);
        for (size_t k = 0; k < s->label.size(); ++k) tb[static_cast<size_t>(b) * static_cast<size_t>(S) + k] = static_cast<float>(s->label[k]);
        tl[static_cast<size_t>(b)] = static_cast<float>(s->label.size());
        il[static_cast<size_t>(b)] = static_cast<float>(frames_for(s->line, W, T));
      } else {
        if (cursor == 0 || cursor >= order.size()) {
          cursor = 0;
          for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[static_cast<size_t>(shuffle_rng.range(0, static_cast<int>(i)))]);
        }
        const size_t idx = order[cursor++];
        io::write_line_floats(real.lines[idx], H, W, xb.data() + static_cast<size_t>(b) * plane);
        const auto& lab = real.labels[idx];
        for (size_t k = 0; k < lab.size(); ++k) tb[static_cast<size_t>(b) * static_cast<size_t>(S) + k] = static_cast<float>(lab[k]);
        tl[static_cast<size_t>(b)] = static_cast<float>(lab.size());
        il[static_cast<size_t>(b)] = static_cast<float>(frames_for(real.lines[idx], W, T));
      }
    }
    train->set_input(net.x, xb);
    train->set_input(net.targets, tb);
    train->set_input(net.input_lengths, il);
    train->set_input(net.target_lengths, tl);
    double gn = 0;
    const float loss = train->step(lr_at(step), sp.clip, &gn);
    if (!std::isfinite(loss)) fail("the loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    for (const auto& [name, node] : net.bn_stats) {  // running statistics follow the batch statistics (torch momentum 0.1)
      const Tensor st = train->read(node);
      nn::update_running_stats(master.at(name + ".running_mean"), master.at(name + ".running_var"), st.data(), 0.1f);
    }
    const double ms = 1000.0 * elapsed_s(t0);
    win_loss += loss; win_ms += ms; total_ms += ms; if (std::isfinite(gn)) win_gn += gn;
    ++win_n;
    res.steps_done = step + 1;
    if (win_n == every || step + 1 == sp.steps) {
      const double mean = win_loss / win_n;
      if (first_window) { res.loss_first = mean; first_window = false; }
      res.loss_last = mean;
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1; e.steps = sp.steps; e.loss = mean; e.lr = lr_at(step); e.ms_per_step = win_ms / win_n; e.grad_norm = win_gn / win_n; e.peak_mb = ocr_peak_rss_mb();
      e.text = fmt("step %d/%d  loss %.4f  lr %.2e  gnorm %.2f  %.1f ms/step  peak %.0f MB", e.step, e.steps, e.loss, e.lr, e.grad_norm, e.ms_per_step, e.peak_mb);
      emit(sink, e);
      log(sink, e.text);
      win_loss = win_ms = win_gn = 0;
      win_n = 0;
    }
  }
  res.ms_per_step = res.steps_done ? total_ms / res.steps_done : kNaN;
  // the trained weights back to the host, then free the training program before the inference one is built
  for (const auto& [name, node] : net.params) master[name] = train->get_param(node);
  train.reset();
  if (res.cancelled) {
    res.seconds = elapsed_s(t_start);
    res.peak_mb = ocr_peak_rss_mb();
    log(sink, "cancelled");
    return res;
  }

  // held-out evaluation
  stage(sink, "evaluate");
  nn::ErrorRate greedy_er, beam_er;
  {
    Inference inf(dev, cfg, master);
    for (size_t i = 0; i < heldout.size(); i += static_cast<size_t>(B)) {
      const size_t n = std::min(static_cast<size_t>(B), heldout.size() - i);
      std::vector<const io::GrayLine*> ptrs;
      for (size_t k = 0; k < n; ++k) ptrs.push_back(&heldout[i + k].line);
      const auto lps = inf.run(ptrs);
      for (size_t k = 0; k < n; ++k) {
        const Sample& s = heldout[i + k];
        const Decoded d = decode_line(lps[k], frames_for(s.line, W, T), cfg, cs, sp.beam);
        greedy_er.add(cps(s.text), cps(d.greedy));
        beam_er.add(cps(s.text), cps(d.beam));
        if (i + k < 5) log(sink, fmt("  \"%s\" -> \"%s\"", s.text.c_str(), d.greedy.c_str()));
      }
    }
  }
  res.cer = greedy_er.cer();
  res.exact = greedy_er.exact_match();
  if (sp.beam > 1) { res.beam_cer = beam_er.cer(); res.beam_exact = beam_er.exact_match(); }
  log(sink, fmt("held-out %d lines: character error rate %.2f%%, exact match %.1f%% (greedy)", res.heldout_lines, 100 * res.cer, 100 * res.exact));
  if (sp.beam > 1) log(sink, fmt("                  beam search (width %d): character error rate %.2f%%, exact match %.1f%%", sp.beam, 100 * res.beam_cer, 100 * res.beam_exact));

  if (!sp.out_dir.empty()) {
    stage(sink, "save");
    OcrModel m;
    m.cfg = cfg;
    m.charset = cs;
    m.weights = master;
    save_ocr_model(sp.out_dir, m);
    res.out_dir = sp.out_dir;
    log(sink, "saved the model to " + sp.out_dir);
  }
  res.seconds = elapsed_s(t_start);
  res.peak_mb = ocr_peak_rss_mb();
  log(sink, fmt("done in %.1f s, %.1f ms/step, peak memory %.0f MB", res.seconds, res.ms_per_step, res.peak_mb));
  Event done;
  done.kind = Event::Kind::Result;
  done.loss = res.loss_last; done.ms_per_step = res.ms_per_step; done.peak_mb = res.peak_mb;
  done.text = fmt("cer %.4f exact %.4f", res.cer, res.exact);
  emit(sink, done);
  stage(sink, "done");
  return res;
}

OcrResult train_ocr_cpu(const OcrSpec& spec, const EventSink& sink, Control& control) {
  auto dev = make_cpu_ocr_device();
  OcrSpec s = spec;
  s.device = "cpu";
  return train_ocr_on(*dev, s, sink, control);
}

}  // namespace aic::engine
