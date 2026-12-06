// aic:cpu-only
#include "engine/imgnet_train.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <thread>

#include "io/safetensors.h"
#include "nn/batchnorm_stats.h"
#include "runtime/executor.h"

namespace aic::engine {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double peak_memory_mb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) if (line.rfind("VmHWM:", 0) == 0) return std::atof(line.c_str() + 6) / 1024.0;
  return 0;
}

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[600];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof buf, f, ap);
  va_end(ap);
  return buf;
}

void need(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// ---- CPU backend ------------------------------------------------------------------------------------------------------------------
class CpuProgram final : public ImgProgram {
 public:
  explicit CpuProgram(Program p) : ex_(std::move(p)) {
    for (const auto& pg : ex_.program().param_grads) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      m_.emplace_back(n, 0.0f);
      v_.emplace_back(n, 0.0f);
    }
  }
  void set_param(int node, const Tensor& t) override {
    Tensor& dst = ex_.param(node);
    need(dst.shape() == t.shape(), "internal error: parameter shape mismatch for " + ex_.program().graph.node(node).name);
    dst = t;
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::copy(ex_.value(node), ex_.value(node) + t.numel(), t.data());
    return t;
  }
  void use_adamw(float lr, float wd) override { lr_ = lr; wd_ = wd; }
  void set_lr(float lr) override { lr_ = lr; }
  float step() override {
    ex_.run();
    ++t_;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(t_)), bc2 = 1.0f - std::pow(b2, static_cast<float>(t_));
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

 private:
  Executor ex_;
  std::vector<std::vector<float>> m_, v_;
  float lr_ = 1e-3f, wd_ = 0.0f;
  long t_ = 0;
};

class CpuBackend final : public ImgBackend {
 public:
  std::string name() const override { return "cpu"; }
  std::unique_ptr<ImgProgram> compile(const nn::ImgNetModel& m, bool train, const std::vector<int>& keep) override {
    return std::make_unique<CpuProgram>(train ? aic::compile(m.g, m.loss, keep, 16, true) : aic::compile(m.g, m.result, keep, 16, false));
  }
};

// ---- training ----------------------------------------------------------------------------------------------------------------------------
struct Emit {
  const EventSink& sink;
  void log(const std::string& line) const { Event e; e.kind = Event::Kind::Log; e.text = line; if (sink) sink(e); }
  void stage(const char* name) const { Event e; e.kind = Event::Kind::Stage; e.text = name; if (sink) sink(e); }
  void progress(const Event& e) const { if (sink) sink(e); }
};

enum class Task { Sr, Denoise, Seg };

struct EvalOut { double metric = 0, baseline = 0, pixel_acc = 0; std::vector<double> iou; };

struct Trainer {
  Task task;
  ImgBackend& be;
  ImgTrainSpec sp;
  const Emit& em;
  Control& ctl;
  nn::ImgNetConfig cfg;                 // training graph
  ImgDataset train_ds, val_ds;
  std::vector<size_t> train_pool, val_pool;
  std::unique_ptr<nn::ImgNetModel> train_model, eval_model;
  std::unique_ptr<ImgProgram> train_prog, eval_prog;
  std::map<std::string, Tensor> host_stats;   // BatchNorm running statistics, authoritative during training

  // trainable parameters from the device, running statistics from the host mirror
  std::map<std::string, Tensor> current_weights() {
    std::map<std::string, Tensor> w;
    for (const nn::ParamInfo& p : train_model->infos) {
      if (p.role == nn::ParamRole::NormRunningMean || p.role == nn::ParamRole::NormRunningVar) w[p.name] = host_stats.at(p.name);
      else w[p.name] = train_prog->get_param(p.node);
    }
    return w;
  }

  EvalOut evaluate(const std::map<std::string, Tensor>& weights) {
    for (const nn::ParamInfo& p : eval_model->infos) eval_prog->set_param(eval_model->params.at(p.name), weights.at(p.name));
    nn::ImgNetConfig dc = cfg;  // data geometry of the eval batches
    dc.base_input = task == Task::Sr;  // the bicubic base doubles as the baseline of the SR metric
    ImgRng er(sp.seed ^ 0xE5A1E5A1ull);
    const int batches = std::max(1, (sp.eval_patches + cfg.batch - 1) / cfg.batch);
    EvalOut out;
    double sum = 0, sum_base = 0;
    int n = 0;
    SegConfusion conf(task == Task::Seg ? cfg.mask_classes() : 0), conf_base(conf.classes);
    const nn::ImgNetModel& em_ = *eval_model;
    for (int bi = 0; bi < batches; ++bi) {
      const size_t per_in = static_cast<size_t>(cfg.channels) * static_cast<size_t>(cfg.height) * static_cast<size_t>(cfg.width);
      if (task == Task::Sr) {
        SrBatch b = make_sr_batch(val_ds, val_pool, er, dc, false);
        eval_prog->set_input(em_.input, b.lr);
        if (em_.base >= 0) eval_prog->set_input(em_.base, b.base);
        eval_prog->run();
        const Tensor y = eval_prog->read(em_.result);
        const int s = cfg.scale, H = cfg.height * s, W = cfg.width * s, C = cfg.channels;
        const size_t per = static_cast<size_t>(C) * static_cast<size_t>(H) * static_cast<size_t>(W);
        std::vector<float> q(per);
        for (int b2 = 0; b2 < cfg.batch; ++b2) {
          for (size_t i = 0; i < per; ++i) q[i] = quantize8(y[static_cast<size_t>(b2) * per + i]);
          sum += psnr_chw(q.data(), b.hr.data() + static_cast<size_t>(b2) * per, C, H, W, s);
          sum_base += psnr_chw(b.base.data() + static_cast<size_t>(b2) * per, b.hr.data() + static_cast<size_t>(b2) * per, C, H, W, s);
          ++n;
        }
      } else if (task == Task::Denoise) {
        const double sg = sp.sigma_max > sp.sigma ? 0.5 * (sp.sigma + sp.sigma_max) : sp.sigma;
        DenoiseBatch b = make_denoise_batch(val_ds, val_pool, er, cfg, false, sg, -1);
        eval_prog->set_input(em_.input, b.noisy);
        eval_prog->run();
        const Tensor y = eval_prog->read(em_.result);
        std::vector<float> a(per_in), c(per_in);
        for (int b2 = 0; b2 < cfg.batch; ++b2) {
          for (size_t i = 0; i < per_in; ++i) {
            a[i] = std::min(1.0f, std::max(0.0f, y[static_cast<size_t>(b2) * per_in + i]));
            c[i] = std::min(1.0f, std::max(0.0f, b.noisy[static_cast<size_t>(b2) * per_in + i]));
          }
          sum += psnr_chw(a.data(), b.clean.data() + static_cast<size_t>(b2) * per_in, cfg.channels, cfg.height, cfg.width);
          sum_base += psnr_chw(c.data(), b.clean.data() + static_cast<size_t>(b2) * per_in, cfg.channels, cfg.height, cfg.width);
          ++n;
        }
      } else {
        SegBatch b = make_seg_batch(val_ds, val_pool, er, cfg, false);
        eval_prog->set_input(em_.input, b.image);
        eval_prog->run();
        const Tensor y = eval_prog->read(em_.result);  // [B,K,H,W]
        const int K = cfg.classes, H = cfg.height, W = cfg.width;
        const size_t hw = static_cast<size_t>(H) * static_cast<size_t>(W);
        for (int b2 = 0; b2 < cfg.batch; ++b2) {
          for (size_t i = 0; i < hw; ++i) {
            int best = 0;
            float bv = y[(static_cast<size_t>(b2) * static_cast<size_t>(K)) * hw + i];
            for (int k = 1; k < K; ++k) { const float v = y[(static_cast<size_t>(b2) * static_cast<size_t>(K) + static_cast<size_t>(k)) * hw + i]; if (v > bv) { bv = v; best = k; } }
            int truth = -1;  // -1: void, not counted
            if (cfg.loss == nn::ImgLoss::CrossEntropy) { const float t = b.target[static_cast<size_t>(b2) * hw + i]; truth = t < static_cast<float>(K) ? static_cast<int>(t) : -1; }
            else if (K == 1) {  // one logit = the foreground indicator: target 1 / 0, -1 = void; the label is 1 where the logit is > 0 (as apply_seg)
              const float t = b.target[static_cast<size_t>(b2) * hw + i];
              truth = t < 0.0f ? -1 : (t > 0.5f ? 1 : 0);
              best = bv > 0 ? 1 : 0;
            } else {
              for (int k = 0; k < K; ++k) if (b.target[(static_cast<size_t>(b2) * static_cast<size_t>(K) + static_cast<size_t>(k)) * hw + i] > 0.5f) { truth = k; break; }
            }
            conf.add(truth, best);
            conf_base.add(truth, 0);
          }
          ++n;
        }
      }
    }
    if (task == Task::Seg) {
      out.metric = conf.miou(); out.baseline = conf_base.miou(); out.pixel_acc = conf.pixel_accuracy(); out.iou = conf.iou();
    } else {
      out.metric = sum / n; out.baseline = sum_base / n;
    }
    return out;
  }
};

ImgTrainResult run_training(Task task, ImgBackend& backend, ImgTrainSpec sp, const EventSink& sink, Control& ctl) {
  const Emit em{sink};
  ImgTrainResult res;
  res.task = sp.task = task == Task::Sr ? "sr" : task == Task::Denoise ? "denoise" : "seg";
  res.metric = task == Task::Seg ? "mean IoU" : "PSNR dB";
  res.backend = backend.name();
  res.out_dir = sp.out_dir;
  nn::ImgNetConfig& cfg = sp.net;
  const bool kind_ok = task == Task::Sr ? cfg.is_sr() : task == Task::Denoise ? cfg.kind == nn::ImgNetKind::Dncnn : cfg.kind == nn::ImgNetKind::Unet;
  need(kind_ok, std::string("task ") + sp.task + " needs " + (task == Task::Sr ? "fsrcnn or espcn" : task == Task::Denoise ? "dncnn" : "unet") + ", not " + nn::imgnet_kind_name(cfg.kind));
  need(sp.steps >= 1 && sp.steps <= 100000000, "steps must be >= 1");
  need(std::isfinite(sp.lr) && sp.lr > 0 && std::isfinite(sp.weight_decay) && sp.weight_decay >= 0 && sp.lr_final >= 0 && sp.lr_final <= 1, "lr must be > 0, weight_decay >= 0, lr_final in [0, 1]");
  need(sp.eval_patches >= 1 && sp.eval_patches <= 4096, "eval_patches must be in [1, 4096]");
  need(std::isfinite(sp.sigma) && sp.sigma >= 0 && sp.sigma <= 255 && std::isfinite(sp.sigma_max) && sp.sigma_max <= 255, "sigma must be in [0, 255]");
  need(sp.synthetic_images >= 1 && sp.synthetic_size >= 16 && sp.max_side >= 0 && sp.max_mb >= 1, "bad data settings");
  need(!sp.out_dir.empty(), "an output folder is required");
  {  // the output folder must be usable now, not after an hour of training
    std::error_code ec;
    fs::create_directories(sp.out_dir, ec);
    const std::string probe = sp.out_dir + "/.write_test";
    std::ofstream t(probe);
    need(!ec && t, "cannot write to the output folder " + sp.out_dir);
    t.close();
    fs::remove(probe, ec);
  }
  if (task == Task::Seg && cfg.classes <= 0) cfg.classes = 0;  // resolved after the data is known
  {  // the geometry of the network is checked before any data is made: an absurd --patch / --batch must fail with its own message,
     // not after a synthetic data set of that size was asked for (classes of a segmentation net are only known from the masks: a stand-in here)
    nn::ImgNetConfig probe = cfg;
    probe.with_loss = true; probe.training = true;
    if (task == Task::Seg && probe.classes < 1) probe.classes = 2;
    if (task == Task::Seg && probe.loss == nn::ImgLoss::CrossEntropy && probe.classes < 2) probe.loss = nn::ImgLoss::Bce;
    nn::validate_imgnet_config(probe);
  }
  em.stage("prepare");
  Trainer T{task, backend, sp, em, ctl, {}, {}, {}, {}, {}, nullptr, nullptr, nullptr, nullptr, {}};
  const auto t_prep = Clock::now();

  // ---- data
  const bool seg = task == Task::Seg;
  const int need_side = needed_side(cfg);
  auto load = [&](const std::string& dir) {
    LoadOptions lo;
    lo.channels = cfg.channels; lo.max_side = sp.max_side; lo.max_bytes = static_cast<size_t>(sp.max_mb) << 20; lo.masks = seg; lo.mask_dir = sp.mask_dir;
    return load_image_folder(dir, lo);
  };
  auto drop_small = [&](ImgDataset& ds) {
    ImgDataset k;
    k.has_masks = ds.has_masks; k.max_class = ds.max_class; k.skipped = ds.skipped; k.notes = ds.notes;
    for (size_t i = 0; i < ds.images.size(); ++i) {
      if (std::min(ds.images[i].width, ds.images[i].height) < need_side) { ++k.skipped; if (k.notes.size() < 20) k.notes.push_back(ds.names[i] + ": smaller than the " + std::to_string(need_side) + " px patch"); continue; }
      k.images.push_back(std::move(ds.images[i]));
      if (seg) k.masks.push_back(std::move(ds.masks[i]));
      k.names.push_back(ds.names[i]);
    }
    need(!k.images.empty(), "no image is at least " + std::to_string(need_side) + " px on its shorter side (the training patch" + (task == Task::Sr ? " times the scale" : "") + "): use a smaller --patch or bigger images");
    ds = std::move(k);
  };
  if (sp.data_dir.empty()) {
    SyntheticSpec ss;
    need(sp.synthetic_images <= 100000 && sp.synthetic_size <= 4096, "the built-in synthetic data makes 1..100000 images of 16..4096 px per side (--synthetic-images, --synthetic-size)");
    ss.count = sp.synthetic_images; ss.size = std::min(4096, std::max(sp.synthetic_size, need_side + need_side / 2)); ss.classes = std::max(2, cfg.classes > 0 ? cfg.classes : 4);
    ss.seed = sp.seed; ss.masks = seg; ss.channels = cfg.channels;
    need(ss.size >= need_side, "the training patch needs images of at least " + std::to_string(need_side) + " px on a side" + (task == Task::Sr ? " (patch x scale)" : "") +
                                   ", but the built-in synthetic data makes at most 4096 px: use a smaller --patch" + (task == Task::Sr ? " or --scale" : "") + ", or train on photos with --data DIR");
    const double syn_mb = static_cast<double>(ss.count + std::max(4, ss.count / 6)) * ss.size * ss.size * (cfg.channels + (seg ? 1 : 0)) / (1024.0 * 1024.0);
    need(syn_mb <= static_cast<double>(sp.max_mb), "the synthetic data (" + std::to_string(ss.count) + " images of " + std::to_string(ss.size) + "x" + std::to_string(ss.size) + " px) would need about " +
                                                       std::to_string(static_cast<long long>(syn_mb)) + " MB, more than --max-mb " + std::to_string(sp.max_mb) + ": use a smaller --patch, --synthetic-images or --synthetic-size");
    T.train_ds = make_synthetic(ss);
    ss.seed = sp.seed ^ 0xA5A5A5ull; ss.count = std::max(4, sp.synthetic_images / 6);
    T.val_ds = make_synthetic(ss);
    em.log(fmt("synthetic data: %zu training images and %zu held-out images of %dx%d (shapes, stripes, gradients, noise textures%s)", T.train_ds.images.size(), T.val_ds.images.size(), ss.size, ss.size, seg ? ", class masks" : ""));
  } else {
    ImgDataset all = load(sp.data_dir);
    drop_small(all);
    for (const std::string& n : all.notes) em.log("data: " + n);
    if (!sp.val_dir.empty()) {
      T.train_ds = std::move(all);
      T.val_ds = load(sp.val_dir);
      drop_small(T.val_ds);
    } else if (all.images.size() >= 5) {
      for (size_t i = 0; i < all.images.size(); ++i) {
        ImgDataset& d = i % 10 == 9 ? T.val_ds : T.train_ds;
        d.has_masks = all.has_masks;
        d.images.push_back(all.images[i]);
        if (seg) d.masks.push_back(all.masks[i]);
        d.names.push_back(all.names[i]);
      }
      T.train_ds.max_class = T.val_ds.max_class = all.max_class;
      if (T.val_ds.images.empty()) { T.val_ds.has_masks = all.has_masks; T.val_ds.images.push_back(T.train_ds.images.back()); T.val_ds.names.push_back(T.train_ds.names.back()); if (seg) T.val_ds.masks.push_back(T.train_ds.masks.back()); }
    } else {
      T.train_ds = all; T.val_ds = all;
      res.notes.push_back("fewer than 5 images: the held-out numbers are measured on the training images");
      em.log("note: fewer than 5 images, the held-out numbers are measured on the training images");
    }
    em.log(fmt("images: %zu training, %zu held-out (shorter side >= %d px)", T.train_ds.images.size(), T.val_ds.images.size(), need_side));
  }
  for (size_t i = 0; i < T.train_ds.images.size(); ++i) T.train_pool.push_back(i);
  for (size_t i = 0; i < T.val_ds.images.size(); ++i) T.val_pool.push_back(i);
  res.train_images = T.train_ds.images.size(); res.val_images = T.val_ds.images.size();
  if (seg) {
    const int seen = std::max(T.train_ds.max_class, T.val_ds.max_class) + 1;
    if (cfg.classes <= 0) cfg.classes = std::max(2, seen);
    if (seen > cfg.mask_classes()) em.log(fmt("note: the masks use class ids up to %d but the network has %d classes: the other pixels are ignored like 255", seen - 1, cfg.mask_classes()));
    if (cfg.loss == nn::ImgLoss::CrossEntropy && cfg.classes < 2) cfg.loss = nn::ImgLoss::Bce;
  }
  cfg.with_loss = true;
  cfg.training = true;
  T.cfg = cfg;
  nn::validate_imgnet_config(cfg);

  // ---- model, weights
  T.train_model = std::make_unique<nn::ImgNetModel>(nn::build_imgnet(cfg));
  nn::ImgNetConfig ec = cfg;
  ec.training = false; ec.with_loss = false;
  T.eval_model = std::make_unique<nn::ImgNetModel>(nn::build_imgnet(ec));
  std::map<std::string, Tensor> weights;
  if (!sp.init_weights.empty()) {
    const std::string file = fs::is_directory(sp.init_weights) ? sp.init_weights + "/model.safetensors" : sp.init_weights;
    nn::WeightReport rep;
    weights = nn::read_imgnet_weights(*T.train_model, file, sp.name_map, &rep);
    em.log("continuing from " + file + ": " + rep.text());
  } else {
    weights = nn::init_imgnet_params(*T.train_model, sp.seed);
  }
  for (const nn::ParamInfo& p : T.train_model->infos) if (p.role == nn::ParamRole::NormRunningMean || p.role == nn::ParamRole::NormRunningVar) T.host_stats[p.name] = weights.at(p.name);
  int64_t nparams = 0;
  for (const nn::ParamInfo& p : T.train_model->infos) if (p.role != nn::ParamRole::NormRunningMean && p.role != nn::ParamRole::NormRunningVar) nparams += numel_of(T.train_model->g.node(p.node).shape);
  std::vector<int> keep;
  for (const nn::BatchNormStatsRef& b : T.train_model->bn_stats) keep.push_back(b.stats);
  T.train_prog = backend.compile(*T.train_model, true, keep);
  T.eval_prog = backend.compile(*T.eval_model, false, {});
  for (const nn::ParamInfo& p : T.train_model->infos) T.train_prog->set_param(p.node, weights.at(p.name));
  T.train_prog->use_adamw(static_cast<float>(sp.lr), static_cast<float>(sp.weight_decay));
  em.log(fmt("%s %s on %s: %lld trainable parameters, batch %d, %s patches %dx%d%s, %s loss, AdamW lr %g", nn::imgnet_kind_name(cfg.kind), sp.task.c_str(), backend.name().c_str(), static_cast<long long>(nparams),
             cfg.batch, task == Task::Sr ? "LR" : "input", cfg.height, cfg.width, task == Task::Sr ? fmt(" (x%d -> %dx%d)", cfg.scale, cfg.height * cfg.scale, cfg.width * cfg.scale).c_str() : "", nn::imgloss_name(cfg.loss), sp.lr));
  res.notes.push_back(fmt("prepared in %.1fs", since(t_prep)));

  // ---- baseline
  em.stage("baseline");
  EvalOut before = T.evaluate(weights);
  res.metric_before = before.metric; res.baseline = before.baseline;
  const char* base_name = task == Task::Sr ? "bicubic" : task == Task::Denoise ? "noisy input" : "all background";
  if (seg) em.log(fmt("held-out before training: mean IoU %.3f (%s: %.3f)", before.metric, base_name, before.baseline));
  else em.log(fmt("held-out before training: %.2f dB (%s: %.2f dB)", before.metric, base_name, before.baseline));

  // ---- training loop
  em.stage("train");
  ImgRng rng(sp.seed * 7919ull + 3);
  const int steps = sp.steps, warm = sp.warmup >= 0 ? sp.warmup : std::max(1, steps / 20);
  const int log_every = sp.log_every > 0 ? sp.log_every : std::max(1, steps / 20);
  double acc = 0; int cnt = 0;
  double train_s = 0;
  auto tlog = Clock::now();
  const auto t_train = Clock::now();
  for (int step = 0; step < steps; ++step) {
    while (ctl.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (ctl.cancelled()) { res.cancelled = true; break; }
    const double f = step < warm ? static_cast<double>(step + 1) / warm
                                 : sp.lr_final + (1.0 - sp.lr_final) * 0.5 * (1.0 + std::cos(3.14159265358979 * static_cast<double>(step - warm) / std::max(1, steps - warm)));
    const float lr = static_cast<float>(sp.lr * f);
    T.train_prog->set_lr(lr);
    const nn::ImgNetModel& m = *T.train_model;
    if (task == Task::Sr) {
      SrBatch b = make_sr_batch(T.train_ds, T.train_pool, rng, cfg, sp.augment);
      T.train_prog->set_input(m.input, b.lr);
      T.train_prog->set_input(m.target, b.hr);
      if (m.base >= 0) T.train_prog->set_input(m.base, b.base);
    } else if (task == Task::Denoise) {
      DenoiseBatch b = make_denoise_batch(T.train_ds, T.train_pool, rng, cfg, sp.augment, sp.sigma, sp.sigma_max);
      T.train_prog->set_input(m.input, b.noisy);
      T.train_prog->set_input(m.target, b.clean);
    } else {
      SegBatch b = make_seg_batch(T.train_ds, T.train_pool, rng, cfg, sp.augment);
      T.train_prog->set_input(m.input, b.image);
      T.train_prog->set_input(m.target, b.target);
    }
    const auto st = Clock::now();
    const float loss = T.train_prog->step();
    for (const nn::BatchNormStatsRef& b : m.bn_stats) {
      const Tensor st_t = T.train_prog->read(b.stats);
      nn::update_running_stats(T.host_stats.at(m.g.node(b.running_mean).name), T.host_stats.at(m.g.node(b.running_var).name), st_t.data(), 0.1f);
    }
    train_s += since(st);
    need(std::isfinite(loss), "loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    if (step == 0) res.loss_first = loss;
    res.loss_last = loss;
    acc += loss; ++cnt;
    res.steps_done = step + 1;
    if ((step + 1) % log_every == 0 || step + 1 == steps) {
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1; e.steps = steps; e.loss = acc / cnt; e.lr = lr; e.ms_per_step = 1000.0 * since(tlog) / cnt; e.peak_mb = peak_memory_mb();
      em.log(fmt("step %5d/%d  loss %.5f  lr %.2e  %.1f ms/step  mem %.0f MB", e.step, e.steps, e.loss, e.lr, e.ms_per_step, e.peak_mb));
      em.progress(e);
      acc = 0; cnt = 0; tlog = Clock::now();
    }
    if (sp.eval_every > 0 && (step + 1) % sp.eval_every == 0 && step + 1 < steps) {
      const EvalOut mid = T.evaluate(T.current_weights());
      em.log(task == Task::Seg ? fmt("step %5d held-out mean IoU %.3f", step + 1, mid.metric) : fmt("step %5d held-out %.2f dB", step + 1, mid.metric));
    }
    if (sp.save_every > 0 && (step + 1) % sp.save_every == 0 && step + 1 < steps) {
      ImgModel mm; mm.cfg = cfg; mm.weights = T.current_weights(); mm.task = sp.task;
      save_imgnet_model(sp.out_dir, mm);
    }
  }
  res.seconds = since(t_train);
  res.ms_per_step = res.steps_done > 0 ? 1000.0 * train_s / res.steps_done : 0;
  res.peak_mb = peak_memory_mb();
  if (res.cancelled) { em.log("cancelled: nothing saved"); em.stage("done"); return res; }

  // ---- final evaluation and save
  em.stage("evaluate");
  const std::map<std::string, Tensor> final_w = T.current_weights();
  const EvalOut after = T.evaluate(final_w);
  res.metric_after = after.metric; res.pixel_accuracy = after.pixel_acc; res.class_iou = after.iou;
  if (seg) {
    em.log(fmt("held-out after training: mean IoU %.3f, pixel accuracy %.1f%%  (before %.3f, %s %.3f)", after.metric, 100 * after.pixel_acc, before.metric, base_name, before.baseline));
    std::string per;
    for (size_t k = 0; k < after.iou.size(); ++k) per += fmt(" %zu:%s", k, std::isnan(after.iou[k]) ? "-" : fmt("%.3f", after.iou[k]).c_str());
    em.log("IoU per class:" + per);
  } else {
    em.log(fmt("held-out after training: %.2f dB  (before %.2f dB, %s %.2f dB, gain over %s %+.2f dB)", after.metric, before.metric, base_name, before.baseline, base_name, after.metric - before.baseline));
  }
  em.log(fmt("%d steps in %.1fs (%.1f ms/step on %s), peak memory %.0f MB", res.steps_done, res.seconds, res.ms_per_step, backend.name().c_str(), res.peak_mb));
  em.stage("save");
  ImgModel mm;
  mm.cfg = cfg; mm.weights = final_w; mm.task = sp.task;
  char js[700];
  std::snprintf(js, sizeof js, "{\"metric\": \"%s\", \"before\": %.6g, \"after\": %.6g, \"baseline\": %.6g, \"baseline_name\": \"%s\", \"steps\": %d, \"seed\": %llu, \"backend\": \"%s\", \"ms_per_step\": %.4g, \"data\": \"%s\"}",
                res.metric.c_str(), res.metric_before, res.metric_after, res.baseline, base_name, res.steps_done, static_cast<unsigned long long>(sp.seed), backend.name().c_str(), res.ms_per_step, sp.data_dir.empty() ? "synthetic" : "folder");
  save_imgnet_model(sp.out_dir, mm, js);
  em.log("model saved to " + sp.out_dir + "/ (model.safetensors + imgnet.json)");
  Event done;
  done.kind = Event::Kind::Result; done.text = sp.out_dir; done.loss = res.loss_last;
  em.progress(done);
  em.stage("done");
  return res;
}

}  // namespace

std::unique_ptr<ImgBackend> make_cpu_backend() { return std::make_unique<CpuBackend>(); }

ImgTrainResult train_super_resolution(ImgBackend& b, ImgTrainSpec spec, const EventSink& sink, Control& control) { return run_training(Task::Sr, b, std::move(spec), sink, control); }
ImgTrainResult train_denoise(ImgBackend& b, ImgTrainSpec spec, const EventSink& sink, Control& control) { return run_training(Task::Denoise, b, std::move(spec), sink, control); }
ImgTrainResult train_segmentation(ImgBackend& b, ImgTrainSpec spec, const EventSink& sink, Control& control) { return run_training(Task::Seg, b, std::move(spec), sink, control); }

}  // namespace aic::engine
