// aic:cpu-only
// PointNet training / prediction loop (engine/points_train.h) on top of an abstract PointsDevice: the CPU reference executor lives
// here, the OpenCL one in engine/points_train.cpp. Everything above the device (data, schedule, BatchNorm running statistics,
// evaluation, saving) is shared, so the CPU tests exercise exactly the code the phone runs.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

#include "engine/json_out.h"
#include "engine/points_train.h"
#include "io/json.h"
#include "io/pointcloud.h"
#include "nn/batchnorm_stats.h"

namespace aic::engine {

namespace fs = std::filesystem;

namespace {

std::string fmt(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* f, ...) {
  char buf[1024];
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
  void progress(const Event& e) const { if (sink) sink(e); }
};

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

double vm_hwm_mb() {  // peak resident memory of this process, 0 where /proc is not readable
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  double mb = 0;
  while (std::fgets(line, sizeof line, f)) {
    long kb = 0;
    if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) mb = static_cast<double>(kb) / 1024.0;
  }
  std::fclose(f);
  return mb;
}

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// ---- CPU device ----------------------------------------------------------------------------------------------------------------

class CpuPointsDevice final : public PointsDevice {
 public:
  CpuPointsDevice(Program p, const PointsOptim& o) : ex_(std::move(p)), opt_(o), lr_(o.lr) {
    for (const auto& pg : ex_.program().param_grads) {
      const size_t n = static_cast<size_t>(numel_of(ex_.program().graph.node(pg.first).shape));
      m_.emplace_back(n, 0.0f);
      if (opt_.kind == "adamw") v_.emplace_back(n, 0.0f);
    }
  }
  void set_param(int node, const Tensor& t) override {
    Tensor& dst = ex_.param(node);
    if (dst.numel() != t.numel()) throw std::runtime_error("points: parameter " + ex_.program().graph.node(node).name + " has " + std::to_string(t.numel()) + " values, expected " + std::to_string(dst.numel()));
    std::copy(t.data(), t.data() + t.numel(), dst.data());
  }
  Tensor get_param(int node) override { return ex_.param(node); }
  void set_input(int node, const Tensor& t) override { ex_.set_input(node, t); }
  void run() override { ex_.run(); }
  Tensor read(int node) override {
    Tensor t(ex_.program().graph.node(node).shape);
    std::copy(ex_.value(node), ex_.value(node) + t.numel(), t.data());
    return t;
  }
  void set_lr(float lr) override { lr_ = lr; }
  float train_step() override {
    ex_.run();
    ++t_;
    const auto& pgs = ex_.program().param_grads;
    const float wd = opt_.weight_decay;
    for (size_t i = 0; i < pgs.size(); ++i) {
      float* w = ex_.param(pgs[i].first).data();
      const float* g = ex_.value(pgs[i].second);
      const size_t n = m_[i].size();
      float* m = m_[i].data();
      if (opt_.kind == "adamw") {
        float* v = v_[i].data();
        const float b1 = 0.9f, b2 = 0.999f, bc1 = 1.0f - std::pow(b1, static_cast<float>(t_)), bc2 = 1.0f - std::pow(b2, static_cast<float>(t_));
        for (size_t k = 0; k < n; ++k) {
          m[k] = b1 * m[k] + (1.0f - b1) * g[k];
          v[k] = b2 * v[k] + (1.0f - b2) * g[k] * g[k];
          w[k] -= lr_ * (m[k] / bc1 / (std::sqrt(v[k] / bc2) + 1e-8f) + wd * w[k]);  // decoupled decay
        }
      } else {
        for (size_t k = 0; k < n; ++k) {
          m[k] = opt_.momentum * m[k] + g[k] + wd * w[k];
          w[k] -= lr_ * m[k];
        }
      }
    }
    return ex_.loss();
  }

 private:
  Executor ex_;
  PointsOptim opt_;
  float lr_;
  long t_ = 0;
  std::vector<std::vector<float>> m_, v_;
};

}  // namespace

PointsDeviceFactory cpu_points_device() {
  return [](const nn::PointNetModel& m, bool train, const PointsOptim& o) -> std::unique_ptr<PointsDevice> {
    return std::make_unique<CpuPointsDevice>(compile(m.g, train ? m.loss : m.logits, m.keep(), 16, train), o);
  };
}

// ---- model description -----------------------------------------------------------------------------------------------------------

nn::PointNetConfig points_model_config(const std::string& size, bool seg, int batch, int points, int classes, bool input_transform, bool feature_transform, double reg_weight) {
  nn::PointNetConfig c;
  c.task = seg ? nn::PointNetTask::Seg : nn::PointNetTask::Cls;
  c.batch = batch;
  c.points = points;
  c.classes = classes;
  c.input_transform = input_transform;
  c.feature_transform = feature_transform;
  c.reg_weight = static_cast<float>(reg_weight);
  if (size == "small") {
    c.mlp1 = {32}; c.mlp2 = {64, 256}; c.tnet_local = {32, 64, 256}; c.tnet_global = {128, 64}; c.head = {128, 64}; c.seg_head = {256, 128, 64};
  } else if (size == "tiny") {
    c.mlp1 = {16}; c.mlp2 = {32, 128}; c.tnet_local = {16, 32, 64}; c.tnet_global = {32, 16}; c.head = {32, 16}; c.seg_head = {64, 32, 16};
  } else if (size != "full") {
    throw std::runtime_error("size must be full, small or tiny (got \"" + size + "\")");
  }
  return c;
}

namespace {

std::string int_array(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
  return s + "]";
}

std::vector<int> read_widths(const io::Json& j, const char* key, std::vector<int> fallback, bool required = false) {
  const io::Json* a = j.get(key);
  if (!a) { if (required) throw std::runtime_error(std::string("config: missing \"") + key + "\""); return fallback; }
  if (a->type != io::Json::Type::Arr || a->a.size() > 64) throw std::runtime_error(std::string("config: \"") + key + "\" must be a list of at most 64 widths");
  std::vector<int> v;
  for (const io::Json& e : a->a) {
    if (e.type != io::Json::Type::Num || !(e.n >= 1 && e.n <= 16384) || e.n != std::floor(e.n)) throw std::runtime_error(std::string("config: \"") + key + "\" holds a width outside 1..16384");
    v.push_back(static_cast<int>(e.n));
  }
  return v;
}

int read_int(const io::Json& j, const char* key, int fallback, int lo, int hi) {
  const io::Json* v = j.get(key);
  if (!v) return fallback;
  if (v->type != io::Json::Type::Num || !(v->n >= lo && v->n <= hi) || v->n != std::floor(v->n)) throw std::runtime_error(std::string("config: \"") + key + "\" must be an integer in " + std::to_string(lo) + ".." + std::to_string(hi));
  return static_cast<int>(v->n);
}

}  // namespace

void save_points_model(const std::string& dir, const nn::PointNetModel& m, const nn::PointNetWeights& w, const PointsModelInfo& info, long batches_tracked) {
  std::error_code ec;
  fs::create_directories(dir, ec);
  nn::save_pointnet_weights(m, w, dir + "/model.safetensors", batches_tracked);
  const nn::PointNetConfig& c = info.cfg;
  JsonOut j;
  j.str("format", "aic-pointnet-1").str("architecture", "PointNet (fxia22/pointnet.pytorch semantics, no dropout)")
      .str("task", c.task == nn::PointNetTask::Seg ? "seg" : "cls")
      .integer("points", c.points).integer("classes", c.classes)
      .boolean("input_transform", c.input_transform).boolean("feature_transform", c.feature_transform)
      .raw("mlp1", int_array(c.mlp1)).raw("mlp2", int_array(c.mlp2)).raw("tnet_local", int_array(c.tnet_local))
      .raw("tnet_global", int_array(c.tnet_global)).raw("head", int_array(c.head)).raw("seg_head", int_array(c.seg_head))
      .num("reg_weight", c.reg_weight).num("bn_eps", c.bn_eps)
      .str("normalize", "centroid at the origin, farthest point at distance 1").str("resample", info.resample)
      .raw("class_names", JsonOut::array_of_strings(info.class_names));
  std::ofstream f(dir + "/pointnet.json");
  if (!f) throw std::runtime_error(dir + "/pointnet.json: cannot write the file");
  f << j.done() << "\n";
}

PointsModelInfo read_points_model_info(const std::string& path) {
  const io::Json j = io::parse_json(io::read_file(path));
  if (j.type != io::Json::Type::Obj) throw std::runtime_error(path + ": expected a JSON object");
  PointsModelInfo info;
  nn::PointNetConfig& c = info.cfg;
  try {
    if (const io::Json* h = j.get("hparams")) {  // torch-pointcloud hub config.json
      if (h->type != io::Json::Type::Obj) throw std::runtime_error("config: \"hparams\" must be an object");
      const io::Json* t = j.get("task");
      const std::string task = t && t->type == io::Json::Type::Str ? lower(t->s) : "classification";
      if (task.find("class") == 0) c.task = nn::PointNetTask::Cls;
      else if (task.find("seg") != std::string::npos) c.task = nn::PointNetTask::Seg;
      else throw std::runtime_error("config: task \"" + task + "\" is not classification or segmentation");
      const int extra = read_int(*h, "in_channels", 0, 0, 4096);
      if (extra != 0)
        throw std::runtime_error("this checkpoint takes " + std::to_string(extra) + " extra input channels (colour / height / normals) besides the 3 coordinates; this engine's PointNet reads xyz only (in_channels 0)");
      if (const io::Json* af = h->get("act_first")) if (af->type == io::Json::Type::Bool && af->b) throw std::runtime_error("config: act_first = true (activation before the BatchNorm) is not supported");
      c.classes = read_int(*h, "num_classes", 40, 1, 1 << 20);
      c.mlp1 = read_widths(*h, "mlp1_channels", c.mlp1);
      c.mlp2 = read_widths(*h, "mlp2_channels", c.mlp2);
      c.tnet_local = read_widths(*h, "tnet_mlp1_dims", c.tnet_local);
      c.tnet_global = read_widths(*h, "tnet_mlp2_dims", c.tnet_global);
      if (c.task == nn::PointNetTask::Cls) c.head = read_widths(*h, "head_channels", c.head);
      else c.seg_head = read_widths(*h, "seg_head_dims", c.seg_head);
      info.cfg.points = 1024;
      if (const io::Json* cl = j.get("classes")) {
        if (cl->type == io::Json::Type::Arr && cl->a.size() <= (1u << 20))
          for (const io::Json& e : cl->a) if (e.type == io::Json::Type::Str) info.class_names.push_back(e.s);
      }
    } else {  // ours
      const io::Json* t = j.get("task");
      if (!t || t->type != io::Json::Type::Str || (t->s != "cls" && t->s != "seg")) throw std::runtime_error("config: \"task\" must be \"cls\" or \"seg\"");
      c.task = t->s == "seg" ? nn::PointNetTask::Seg : nn::PointNetTask::Cls;
      c.points = read_int(j, "points", 1024, 1, 1 << 20);
      c.classes = read_int(j, "classes", 0, 1, 1 << 20);
      if (!j.get("classes")) throw std::runtime_error("config: missing \"classes\"");
      c.mlp1 = read_widths(j, "mlp1", c.mlp1);
      c.mlp2 = read_widths(j, "mlp2", c.mlp2);
      c.tnet_local = read_widths(j, "tnet_local", c.tnet_local);
      c.tnet_global = read_widths(j, "tnet_global", c.tnet_global);
      c.head = read_widths(j, "head", c.head);
      c.seg_head = read_widths(j, "seg_head", c.seg_head);
      if (const io::Json* b = j.get("input_transform")) c.input_transform = b->type == io::Json::Type::Bool ? b->b : true;
      if (const io::Json* b = j.get("feature_transform")) c.feature_transform = b->type == io::Json::Type::Bool ? b->b : true;
      if (const io::Json* r = j.get("resample")) if (r->type == io::Json::Type::Str) info.resample = r->s;
      if (const io::Json* cn = j.get("class_names"))
        if (cn->type == io::Json::Type::Arr && cn->a.size() <= (1u << 20)) for (const io::Json& e : cn->a) if (e.type == io::Json::Type::Str) info.class_names.push_back(e.s);
    }
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
  return info;
}

// ---- evaluation ------------------------------------------------------------------------------------------------------------------

namespace {

struct EvalOut {
  double loss = kNaN, acc = kNaN, class_acc = kNaN, miou = kNaN;
  std::vector<double> iou;
  int64_t n = 0;
};

// Runs the frozen-statistics graph over `set` in batches of B (the last one padded by wrapping around) and scores the logits.
EvalOut evaluate_set(PointsDevice& dev, const nn::PointNetModel& m, const std::vector<PointsExample>& set, bool seg, int K, int N) {
  EvalOut out;
  if (set.empty()) return out;
  const int B = m.cfg.batch;
  std::vector<size_t> order(set.size());
  std::iota(order.begin(), order.end(), size_t{0});
  Confusion cm(K);
  double loss = 0;
  int64_t rows = 0;
  Tensor pts, lab;
  for (size_t first = 0; first < set.size(); first += static_cast<size_t>(B)) {
    fill_points_batch(set, order, first, B, N, seg, nullptr, 0, pts, lab);
    dev.set_input(m.points, pts);
    dev.run();
    const Tensor lg = dev.read(m.logits);
    const size_t valid = std::min<size_t>(static_cast<size_t>(B), set.size() - first);
    const size_t per = seg ? static_cast<size_t>(N) : 1;
    for (size_t r = 0; r < valid * per; ++r) {
      const int truth = static_cast<int>(lab[r]);
      if (truth < 0 || truth >= K) continue;
      const float* row = lg.data() + r * static_cast<size_t>(K);
      int best = 0;
      float mx = row[0];
      for (int k = 1; k < K; ++k) if (row[k] > mx) { mx = row[k]; best = k; }  // first maximum on ties, like argmax
      double z = 0;
      for (int k = 0; k < K; ++k) z += std::exp(static_cast<double>(row[k]) - mx);
      loss += std::log(z) + mx - row[truth];
      ++rows;
      cm.add(truth, best);
    }
  }
  out.n = rows;
  out.loss = rows ? loss / static_cast<double>(rows) : kNaN;
  out.acc = cm.accuracy();
  out.class_acc = cm.mean_class_accuracy();
  if (seg) {
    out.miou = cm.mean_iou();
    for (int c = 0; c < K; ++c) out.iou.push_back(cm.iou(c));
  }
  return out;
}

// The graph configuration of a spec with placeholder sizes (classes, batch): enough to ask the model what its smallest batch is.
nn::PointNetConfig probe_config(const PointsSpec& s, int batch) {
  nn::PointNetConfig c = points_model_config(s.size, s.task == "seg", batch, s.points, 2, s.input_transform, s.feature_transform, s.reg_weight);
  c.bn = s.freeze_bn ? nn::BnMode::Running : nn::BnMode::Batch;
  return c;
}

// 2 when the training graph has batch statistics over a [B,C] tensor (the FC BatchNorms of the T-Nets / the classification head), else 1:
// a segmentation model without T-Nets, or any model with frozen BatchNorm, trains on single clouds.
int min_batch_of(const PointsSpec& s) { return probe_config(s, 2).min_batch(); }

void check_spec(const PointsSpec& s) {
  if (s.task != "cls" && s.task != "seg") throw std::runtime_error("task must be cls or seg");
  if (s.points < 16 || s.points > (1 << 16)) throw std::runtime_error("points must be in [16, 65536]");
  const int min_b = min_batch_of(s);
  if (s.batch < min_b || s.batch > 1024)
    throw std::runtime_error("batch must be in [" + std::to_string(min_b) + ", 1024]" +
                             (min_b == 2 ? " (batch statistics of the T-Nets / classification head need at least two clouds; freeze_bn trains with the running statistics instead, a segmentation model without T-Nets accepts a single cloud)" : ""));
  if (s.steps < 0 || s.epochs < 0) throw std::runtime_error("steps and epochs must not be negative");
  if (s.optimizer != "adamw" && s.optimizer != "sgd") throw std::runtime_error("optimizer must be adamw or sgd");
  if (!std::isfinite(s.lr) || s.lr <= 0) throw std::runtime_error("lr must be positive");
  if (!std::isfinite(s.weight_decay) || s.weight_decay < 0) throw std::runtime_error("weight_decay must be >= 0");
  if (!std::isfinite(s.momentum) || s.momentum < 0 || s.momentum >= 1) throw std::runtime_error("momentum must be in [0, 1)");
  if (!(s.warmup >= 0 && s.warmup < 1) || !(s.lr_final >= 0 && s.lr_final <= 1)) throw std::runtime_error("warmup must be in [0, 1) and lr_final in [0, 1]");
  if (s.resample != "random" && s.resample != "fps") throw std::runtime_error("resample must be random or fps");
  if (s.data.empty()) throw std::runtime_error("data is required (a folder, a list file, or \"synthetic\")");
  if (!(s.reg_weight >= 0) || !std::isfinite(s.reg_weight)) throw std::runtime_error("reg_weight must be >= 0");
  if (s.synth_per_class < 2 || s.synth_per_class > 100000) throw std::runtime_error("synthetic clouds per class must be in [2, 100000]");
  if (s.init.empty() && s.reset_head) throw std::runtime_error("reset_head needs init");
  probe_config(s, std::max(2, min_b)).validate();
}

// hash of (seed, step) for the augmentation seeds
uint64_t mix64(uint64_t a, uint64_t b) {
  uint64_t z = a * 0x9E3779B97F4A7C15ull + b + 0x7F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

nn::PointNetWeights initial_weights(const nn::PointNetModel& m, const PointsSpec& spec, const Emit& em) {
  if (spec.init.empty()) return nn::init_pointnet_weights(m, spec.seed);
  std::vector<std::string> notes;
  nn::PointNetWeights w;
  if (!spec.reset_head) {
    w = nn::load_pointnet_weights(m, spec.init, spec.rename, &notes);
  } else {
    const int kf = nn::checkpoint_classes(m, spec.init, spec.rename);
    if (kf < 1) throw std::runtime_error(spec.init + ": no classification / segmentation layer found for this architecture (`predict-points --weights FILE --inspect 1` lists the file)");
    nn::PointNetConfig c = m.cfg;
    c.classes = kf;
    c.with_loss = false;
    const nn::PointNetModel mf = nn::build_pointnet(c);
    w = nn::load_pointnet_weights(mf, spec.init, spec.rename, &notes);
    const nn::PointNetWeights fresh = nn::init_pointnet_weights(m, spec.seed);
    const std::string last = m.cfg.task == nn::PointNetTask::Seg ? "conv" + std::to_string(m.cfg.seg_head.size() + 1) : "fc" + std::to_string(m.cfg.head.size() + 1);
    for (const char* f : {".weight", ".bias"}) w[last + f] = fresh.at(last + f);
    em.log(fmt("checkpoint has %d classes: the last layer (%s) is re-initialised for %d", kf, last.c_str(), m.cfg.classes));
  }
  for (const std::string& n : notes) em.log("checkpoint: " + n);
  return w;
}

}  // namespace

// ---- training --------------------------------------------------------------------------------------------------------------------

PointsResult run_points_training(const PointsSpec& spec, const EventSink& sink, Control& ctl, const PointsDeviceFactory& factory, const std::string& device_name) {
  const Emit em{sink};
  PointsResult res;
  res.out_dir = spec.out_dir;
  res.device = device_name;
  check_spec(spec);
  const bool seg = spec.task == "seg";
  {  // fail now, not after an hour of training
    std::error_code ec;
    fs::create_directories(spec.out_dir, ec);
    std::ofstream probe(spec.out_dir + "/.write_test");
    if (ec || !probe) throw std::runtime_error("cannot write to the output folder " + spec.out_dir);
    probe.close();
    fs::remove(spec.out_dir + "/.write_test", ec);
  }

  em.stage("prepare");
  const double t_load = now_s();
  PointsDataset ds;
  if (spec.data == "synthetic") {
    ds = synth_points_dataset(seg, spec.synth_per_class, spec.points, spec.seed, spec.test_fraction, spec.synth_noise);
    em.log(fmt("synthetic %s data: %s", seg ? "pedestal objects (base / column / head / ring)" : "shapes (sphere cube cylinder cone torus)", seg ? "segmentation" : "classification"));
  } else {
    PointsLoadOptions lo;
    lo.seg = seg;
    lo.points = spec.points;
    lo.resample = spec.resample == "fps" ? io::Resample::Farthest : io::Resample::Random;
    lo.seed = spec.seed;
    lo.mesh_points = spec.mesh_points;
    lo.label_column = spec.label_column;
    lo.label_offset = spec.label_offset;
    lo.classes = spec.classes;
    lo.test_fraction = spec.test_fraction;
    lo.max_per_class = spec.max_per_class;
    lo.max_clouds = spec.max_clouds;
    lo.log = [&](const std::string& s) { em.log(s); };
    ds = load_points_dataset(spec.data, lo);
  }
  const int min_b = min_batch_of(spec);
  if (ds.train.size() < static_cast<size_t>(min_b)) throw std::runtime_error("need at least " + std::to_string(min_b) + " training clouds, found " + std::to_string(ds.train.size()));
  const int K = ds.classes, N = ds.points;
  const int B = static_cast<int>(std::min<size_t>(static_cast<size_t>(spec.batch), ds.train.size()));
  const bool held = !ds.test.empty();
  const std::vector<PointsExample>& eval_set = held ? ds.test : ds.train;
  res.seg = seg; res.held_out = held; res.classes = K; res.points = N; res.batch = B;
  res.train_clouds = ds.train.size(); res.test_clouds = ds.test.size();
  res.class_names = ds.class_names;
  em.log(fmt("%zu training clouds, %zu %s, %d %s, N = %d points per cloud, load %.1fs", ds.train.size(), eval_set.size(), held ? "held-out" : "(none held out: metrics on the training clouds)", K, seg ? "part classes" : "classes", N, now_s() - t_load));
  if (B < spec.batch) em.log(fmt("batch reduced to %d (the training set has %zu clouds)", B, ds.train.size()));

  nn::PointNetConfig cfg = points_model_config(spec.size, seg, B, N, K, spec.input_transform, spec.feature_transform, spec.reg_weight);
  const bool frozen = spec.freeze_bn;  // training graph on the running statistics: no batch statistics, nothing to fold back
  cfg.bn = frozen ? nn::BnMode::Running : nn::BnMode::Batch;
  cfg.with_loss = true;
  const nn::PointNetModel train_m = nn::build_pointnet(cfg);
  nn::PointNetConfig ecfg = cfg;
  ecfg.bn = nn::BnMode::Running;
  ecfg.with_loss = false;
  const nn::PointNetModel eval_m = nn::build_pointnet(ecfg);
  size_t n_params = 0;
  for (const auto& [name, id] : train_m.params) if (train_m.g.node(id).trainable) n_params += static_cast<size_t>(numel_of(train_m.g.node(id).shape));
  em.log(fmt("PointNet %s (%s): %zu trainable parameters, T-Nets: input %s, feature %s, batch %d, %s %g, BatchNorm %s", seg ? "segmentation" : "classification", spec.size.c_str(), n_params,
             spec.input_transform ? "on" : "off", spec.feature_transform ? "on" : "off", B, spec.optimizer.c_str(), spec.lr, frozen ? "frozen (running statistics)" : "batch statistics"));
  if (frozen && spec.init.empty()) em.log("warning: freeze_bn without init: the running statistics are the initial ones (mean 0, variance 1), so BatchNorm does not normalise anything; freeze_bn is meant for fine-tuning pretrained weights");

  nn::PointNetWeights W = initial_weights(train_m, spec, em);
  PointsOptim po;
  po.kind = spec.optimizer;
  po.lr = static_cast<float>(spec.lr);
  po.weight_decay = static_cast<float>(spec.weight_decay);
  po.momentum = static_cast<float>(spec.momentum);

  em.stage("load");
  auto train_dev = factory(train_m, true, po);
  for (const auto& [name, id] : train_m.params) train_dev->set_param(id, W.at(name));
  for (const auto& [id, t] : train_m.constants) train_dev->set_input(id, t);
  std::unique_ptr<PointsDevice> eval_dev;
  bool dirty = true;
  auto pull = [&] {  // trained values back into the host copy
    for (const auto& [name, id] : train_m.params) if (train_m.g.node(id).trainable) W[name] = train_dev->get_param(id);
  };
  auto evaluate = [&]() {
    if (!eval_dev) {
      eval_dev = factory(eval_m, false, po);
      for (const auto& [id, t] : eval_m.constants) eval_dev->set_input(id, t);
    }
    if (dirty) {
      pull();
      for (const auto& [name, id] : eval_m.params) eval_dev->set_param(id, W.at(name));
      dirty = false;
    }
    return evaluate_set(*eval_dev, eval_m, eval_set, seg, K, N);
  };
  auto score_line = [&](const EvalOut& e) {
    if (seg) return fmt("point accuracy %.1f%%  mean IoU %.3f  loss %.4f  (%lld points)", 100 * e.acc, e.miou, e.loss, static_cast<long long>(e.n));
    return fmt("accuracy %.1f%%  mean class accuracy %.1f%%  loss %.4f  (%lld clouds)", 100 * e.acc, 100 * e.class_acc, e.loss, static_cast<long long>(e.n));
  };

  em.stage("baseline");
  {
    const EvalOut e = evaluate();
    res.accuracy_before = e.acc; res.class_accuracy_before = e.class_acc; res.miou_before = e.miou;
    em.log(fmt("%s before training: %s", held ? "held-out" : "training-set", score_line(e).c_str()));
  }

  const size_t per_epoch = std::max<size_t>(1, ds.train.size() / static_cast<size_t>(B));
  const int steps = spec.steps > 0 ? spec.steps : spec.epochs > 0 ? static_cast<int>(std::min<size_t>(1000000, per_epoch * static_cast<size_t>(spec.epochs))) : 300;
  const int log_every = spec.log_every > 0 ? spec.log_every : std::max(1, steps / 20);
  const int warm = static_cast<int>(std::lround(spec.warmup * steps));
  io::Augment aug;
  aug.rotate_max_deg = spec.rotate_deg; aug.scale_lo = spec.scale_lo; aug.scale_hi = spec.scale_hi;
  aug.jitter_sigma = spec.jitter; aug.jitter_clip = spec.jitter_clip;
  io::Rng shuffle(spec.seed ^ 0x5DEECE66Dull);
  std::vector<size_t> order(ds.train.size());
  std::iota(order.begin(), order.end(), size_t{0});
  auto reshuffle = [&] { for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[shuffle.below(i)]); };
  reshuffle();
  size_t pos = 0;
  Tensor pts, lab;
  double win_loss = 0, first_window = kNaN, last_window = kNaN, step_ms_sum = 0, first_step_ms = 0, win_t0 = now_s();
  int win_n = 0, timed = 0;
  const double t_train = now_s();
  em.stage("train");
  em.log(fmt("training %d steps (%.1f epochs), lr %g -> %g (cosine, %d warm-up steps), weight decay %g%s", steps, static_cast<double>(steps) * B / static_cast<double>(ds.train.size()), spec.lr, spec.lr * spec.lr_final, warm, spec.weight_decay,
             spec.augment ? ", augmentation: yaw / scale / jitter" : ", no augmentation"));
  for (int step = 0; step < steps; ++step) {
    while (ctl.paused()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (ctl.cancelled()) { res.cancelled = true; break; }
    const double f = step < warm ? static_cast<double>(step + 1) / warm
                                 : spec.lr_final + (1.0 - spec.lr_final) * 0.5 * (1.0 + std::cos(3.14159265358979323846 * static_cast<double>(step - warm) / std::max(1, steps - warm)));
    const float lr = static_cast<float>(spec.lr * f);
    if (pos + static_cast<size_t>(B) > order.size()) { reshuffle(); pos = 0; }
    fill_points_batch(ds.train, order, pos, B, N, seg, spec.augment ? &aug : nullptr, mix64(spec.seed, static_cast<uint64_t>(step) * 4096), pts, lab);
    pos += static_cast<size_t>(B);
    const double t0 = now_s();
    train_dev->set_lr(lr);
    train_dev->set_input(train_m.points, pts);
    train_dev->set_input(train_m.labels, lab);
    const float loss = train_dev->train_step();
    for (const nn::PointNetBn& b : train_m.bns) {  // the host folds the batch statistics into the running statistics
      if (b.stats < 0) continue;                    // frozen BatchNorm: the running statistics stay what the checkpoint had
      const Tensor st = train_dev->read(b.stats);
      nn::update_running_stats(W.at(b.name + ".running_mean"), W.at(b.name + ".running_var"), st.data(), 0.1f);
    }
    dirty = true;
    const double ms = 1000.0 * (now_s() - t0);
    if (!std::isfinite(loss)) throw std::runtime_error("loss became non-finite at step " + std::to_string(step) + ": lower the learning rate");
    if (step == 0) first_step_ms = ms; else { step_ms_sum += ms; ++timed; }
    win_loss += loss;
    ++win_n;
    res.steps_done = step + 1;
    const bool do_log = (step + 1) % log_every == 0 || step + 1 == steps;
    if (do_log) {
      const double dt = now_s() - win_t0;
      Event e;
      e.kind = Event::Kind::Progress;
      e.step = step + 1; e.steps = steps; e.loss = win_loss / win_n; e.lr = lr; e.ms_per_step = 1000.0 * dt / win_n; e.peak_mb = vm_hwm_mb();
      if (std::isnan(first_window)) first_window = e.loss;
      last_window = e.loss;
      em.log(fmt("step %4d/%d  loss %.4f  lr %.2e  %.0f ms/step  mem %.0f MB", e.step, e.steps, e.loss, e.lr, e.ms_per_step, e.peak_mb));
      em.progress(e);
      win_loss = 0; win_n = 0; win_t0 = now_s();
    }
    if (spec.eval_every > 0 && (step + 1) % spec.eval_every == 0 && step + 1 < steps) em.log(fmt("  %s after %d steps: %s", held ? "held-out" : "training-set", step + 1, score_line(evaluate()).c_str()));
  }
  res.seconds = now_s() - t_train;
  res.loss_first = first_window; res.loss_last = last_window;
  res.ms_per_step = timed ? step_ms_sum / timed : first_step_ms;
  res.peak_mb = vm_hwm_mb();
  if (res.cancelled) { em.log("cancelled: nothing saved"); em.stage("done"); return res; }
  em.log(fmt("trained %d steps in %.1fs: %.0f ms/step (the first step took %.0f ms, kernel compilation included), peak memory %.0f MB", res.steps_done, res.seconds, res.ms_per_step, first_step_ms, res.peak_mb));

  em.stage("evaluate");
  const EvalOut after = evaluate();
  res.accuracy_after = after.acc; res.class_accuracy_after = after.class_acc; res.miou_after = after.miou; res.iou_after = after.iou;
  em.log(fmt("%s after training: %s", held ? "held-out" : "training-set", score_line(after).c_str()));
  if (seg) {
    std::string per;
    for (int c = 0; c < K; ++c) per += fmt(" %s %.3f", K == kSynthParts && spec.data == "synthetic" ? synth_part_name(c) : std::to_string(c).c_str(), after.iou[static_cast<size_t>(c)]);
    em.log("per-part IoU:" + per);
  }

  em.stage("save");
  pull();
  PointsModelInfo info;
  info.cfg = cfg;
  info.class_names = ds.class_names;
  info.resample = spec.resample;
  save_points_model(spec.out_dir, train_m, W, info, frozen ? 0 : res.steps_done);  // num_batches_tracked counts the batches that updated the statistics
  em.log("model saved to " + spec.out_dir + "/ (model.safetensors in torch state_dict names + pointnet.json)");
  Event done;
  done.kind = Event::Kind::Result;
  done.loss = res.loss_last;
  done.text = spec.out_dir;
  em.progress(done);
  em.stage("done");
  return res;
}

PointsResult train_points_cpu(const PointsSpec& spec, const EventSink& sink, Control& control) {
  return run_points_training(spec, sink, control, cpu_points_device(), "cpu");
}

// ---- prediction -------------------------------------------------------------------------------------------------------------------

namespace {

bool is_mesh_extension(const std::string& path) {
  const std::string e = lower(fs::path(path).extension().string());
  return e == ".off" || e == ".ply";
}

// One output name per input file for the .seg files: the file stem, unless stems repeat (a/x.xyz and b/x.xyz would write the same x.seg and
// the second would silently replace the first). Then the colliding files get their parent folder names in front, as many as it takes
// (a_x, b_x); files of the same folder cannot be told apart that way, they get their extension (x_xyz, x_ply); and what still clashes (the
// same file given twice) is numbered (x_xyz, x_xyz_2). A name that does not collide stays the plain stem, so the usual case writes
// <stem>.seg. Names are compared case-insensitively: the output folder may sit on a case-insensitive file system (macOS, Windows, a phone's
// shared storage).
std::vector<std::string> unique_output_names(const std::vector<std::string>& files) {
  const size_t n = files.size();
  std::vector<std::vector<std::string>> cand(n);  // cand[i][d]: the stem with d parent folders in front; the last entry: stem + "_" + extension
  std::vector<std::string> folder(n);
  for (size_t i = 0; i < n; ++i) {
    std::error_code ec;
    fs::path p = fs::absolute(files[i], ec);
    if (ec) p = files[i];
    p = p.lexically_normal();
    folder[i] = p.parent_path().string();
    std::string name = p.stem().string();
    if (name.empty()) name = "cloud";  // a file called ".xyz"
    cand[i].push_back(name);
    for (fs::path d = p.parent_path(); d.has_filename() && d != d.parent_path(); d = d.parent_path()) {
      name = d.filename().string() + "_" + name;
      cand[i].push_back(name);
    }
    std::string ext = lower(p.extension().string());
    if (!ext.empty()) ext.erase(0, 1);
    cand[i].push_back(cand[i].front() + (ext.empty() ? "" : "_" + ext));
  }
  std::vector<size_t> level(n, 0);
  auto key = [&](size_t i) { return lower(cand[i][level[i]]); };
  for (;;) {
    std::map<std::string, std::vector<size_t>> by;
    for (size_t i = 0; i < n; ++i) by[key(i)].push_back(i);
    bool moved = false;
    for (const auto& kv : by) {
      const std::vector<size_t>& g = kv.second;
      if (g.size() < 2) continue;
      const bool one_folder = std::all_of(g.begin(), g.end(), [&](size_t i) { return folder[i] == folder[g[0]]; });
      for (size_t i : g) {
        const size_t last = cand[i].size() - 1;
        const size_t next = one_folder ? last : std::min(last, level[i] + 1);  // parents cannot separate files of one folder: straight to the extension
        if (next > level[i]) { level[i] = next; moved = true; }
      }
    }
    if (!moved) break;
  }
  std::map<std::string, size_t> count;
  for (size_t i = 0; i < n; ++i) ++count[key(i)];
  std::set<std::string> used;
  for (size_t i = 0; i < n; ++i) if (count[key(i)] == 1) used.insert(key(i));
  std::vector<std::string> out(n);
  for (size_t i = 0; i < n; ++i) {
    std::string name = cand[i][level[i]];
    if (count[key(i)] > 1) {
      for (int c = 2; used.count(lower(name)); ++c) name = cand[i][level[i]] + "_" + std::to_string(c);  // the same name again (the same file twice): number it
      used.insert(lower(name));
    }
    out[i] = name;
  }
  return out;
}

}  // namespace

std::vector<PointsPrediction> run_points_predict(const PointsPredictSpec& spec, const EventSink& sink, Control& ctl, const PointsDeviceFactory& factory) {
  const Emit em{sink};
  PointsModelInfo info;
  std::string weights = spec.weights;
  if (!spec.model_dir.empty()) {
    info = read_points_model_info(spec.model_dir + "/pointnet.json");
    if (weights.empty()) weights = spec.model_dir + "/model.safetensors";
  } else if (!spec.config.empty()) {
    info = read_points_model_info(spec.config);
  } else {
    info.cfg = points_model_config(spec.size, spec.task == "seg", 1, spec.points, spec.classes, spec.input_transform, spec.feature_transform, 0.001);
  }
  if (weights.empty()) throw std::runtime_error("give model_dir (a train-points output folder) or weights (a safetensors checkpoint)");
  if (!spec.class_names.empty()) info.class_names = spec.class_names;
  if (spec.model_dir.empty()) info.cfg.points = spec.points;  // a model folder remembers its N; for a bare checkpoint the caller says
  const bool seg = info.cfg.task == nn::PointNetTask::Seg;
  const int N = info.cfg.points, K = info.cfg.classes;
  if (spec.batch < 1 || spec.batch > 1024) throw std::runtime_error("batch must be in [1, 1024]");

  // inputs: files, or folders of clouds
  std::vector<std::string> files;
  for (const std::string& in : spec.inputs) {
    std::error_code ec;
    if (fs::is_directory(in, ec)) {
      std::vector<std::string> sub;
      for (fs::directory_iterator it(in, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string e = lower(it->path().extension().string());
        if (it->is_regular_file() && (e == ".xyz" || e == ".txt" || e == ".pts" || e == ".csv" || e == ".npy" || e == ".off" || e == ".ply")) sub.push_back(it->path().string());
      }
      std::sort(sub.begin(), sub.end());
      files.insert(files.end(), sub.begin(), sub.end());
    } else {
      files.push_back(in);
    }
  }

  info.cfg.batch = std::max(1, std::min<int>(spec.batch, static_cast<int>(std::max<size_t>(1, files.size()))));
  info.cfg.bn = nn::BnMode::Running;
  info.cfg.with_loss = false;
  const nn::PointNetModel m = nn::build_pointnet(info.cfg);
  if (spec.inspect) {
    for (const std::string& l : {nn::describe_pointnet_checkpoint(m, weights)}) em.log(l);
    return {};
  }
  if (files.empty()) throw std::runtime_error("no input point clouds given");
  std::vector<std::string> notes;
  const nn::PointNetWeights W = nn::load_pointnet_weights(m, weights, spec.rename, &notes);
  for (const std::string& n : notes) em.log("checkpoint: " + n);
  em.log(fmt("PointNet %s: %d classes, N = %d points, %zu tensors loaded from %s", seg ? "segmentation" : "classification", K, N, W.size(), weights.c_str()));
  if (!seg && !info.class_names.empty() && static_cast<int>(info.class_names.size()) != K) em.log(fmt("warning: %zu class names for %d classes", info.class_names.size(), K));

  auto dev = factory(m, false, PointsOptim{});
  for (const auto& [name, id] : m.params) dev->set_param(id, W.at(name));
  for (const auto& [id, t] : m.constants) dev->set_input(id, t);

  const int B = info.cfg.batch;
  std::vector<PointsPrediction> out;
  Tensor pts({B, 3, 1, N});
  const std::vector<std::string> out_names = unique_output_names(files);
  for (size_t first = 0; first < files.size(); first += static_cast<size_t>(B)) {
    if (ctl.cancelled()) break;
    const size_t valid = std::min<size_t>(static_cast<size_t>(B), files.size() - first);
    std::vector<io::PointCloud> clouds(valid);        // segmentation: the input points the labels are for
    std::vector<std::vector<float>> sampled(valid);   // segmentation: the points the network saw, in the input's own coordinates
    for (size_t b = 0; b < valid; ++b) {
      io::PointLoadOptions lo;
      lo.mesh_points = spec.mesh_points;
      lo.seed = spec.seed + first + b;
      lo.label_column = seg && spec.label_column;
      const io::Resample method = spec.resample == "fps" ? io::Resample::Farthest : io::Resample::Random;
      io::PointCloud mesh_in;           // a mesh sampled on its surface, or a classification input
      const io::PointCloud* net_src = &mesh_in;  // what is resampled to N
      if (seg) {
        // The labels are for the points of the input: a point cloud's own points, a mesh's vertices. A mesh is also sampled on its surface for
        // the network (the vertices alone cover flat areas badly); a file without faces gives the same points twice.
        io::PointLoadOptions all = lo;
        all.mesh_points = 0;
        clouds[b] = io::load_point_cloud(files[first + b], all);
        if (is_mesh_extension(files[first + b])) mesh_in = io::load_point_cloud(files[first + b], lo);
        else net_src = &clouds[b];
      } else {
        mesh_in = io::load_point_cloud(files[first + b], lo);
      }
      io::PointCloud pc = io::resample(*net_src, static_cast<size_t>(N), method, lo.seed);
      if (seg) sampled[b] = pc.xyz;
      io::normalize_unit_sphere(pc);
      for (int n = 0; n < N; ++n)
        for (size_t c = 0; c < 3; ++c) pts[(b * 3 + c) * static_cast<size_t>(N) + static_cast<size_t>(n)] = pc.xyz[static_cast<size_t>(n) * 3 + c];
    }
    for (size_t b = valid; b < static_cast<size_t>(B); ++b)  // a short last batch repeats the last cloud
      std::copy(pts.data() + (valid - 1) * 3 * static_cast<size_t>(N), pts.data() + valid * 3 * static_cast<size_t>(N), pts.data() + b * 3 * static_cast<size_t>(N));
    dev->set_input(m.points, pts);
    dev->run();
    const Tensor lg = dev->read(m.logits);
    for (size_t b = 0; b < valid; ++b) {
      PointsPrediction p;
      p.input = files[first + b];
      auto softmax_row = [&](const float* row, std::vector<double>& pr) {
        double mx = row[0];
        for (int k = 1; k < K; ++k) mx = std::max<double>(mx, row[k]);
        double z = 0;
        pr.resize(static_cast<size_t>(K));
        for (int k = 0; k < K; ++k) { pr[static_cast<size_t>(k)] = std::exp(row[k] - mx); z += pr[static_cast<size_t>(k)]; }
        for (double& v : pr) v /= z;
      };
      std::vector<double> pr;
      if (!seg) {
        softmax_row(lg.data() + b * static_cast<size_t>(K), pr);
        std::vector<int> idx(static_cast<size_t>(K));
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return pr[static_cast<size_t>(x)] > pr[static_cast<size_t>(y)]; });
        for (int r = 0; r < K && r < spec.top_k; ++r) {
          const int k = idx[static_cast<size_t>(r)];
          p.top.emplace_back(static_cast<size_t>(k) < info.class_names.size() ? info.class_names[static_cast<size_t>(k)] : "class " + std::to_string(k), pr[static_cast<size_t>(k)]);
        }
      } else {
        // a label for each of the N points the network saw, then for every input point the label of its nearest sampled point
        std::vector<int32_t> seen(static_cast<size_t>(N));
        for (int n = 0; n < N; ++n) {
          const float* row = lg.data() + (b * static_cast<size_t>(N) + static_cast<size_t>(n)) * static_cast<size_t>(K);
          int best = 0;
          for (int k = 1; k < K; ++k) if (row[k] > row[best]) best = k;
          seen[static_cast<size_t>(n)] = best;
        }
        const io::PointCloud& in = clouds[b];
        const std::vector<uint32_t> nearest = io::nearest_points(sampled[b], in.xyz);
        p.sampled = static_cast<size_t>(N);
        p.part.resize(in.size());
        p.part_counts.assign(static_cast<size_t>(K), 0);
        const bool scored = spec.label_column && in.labels.size() == in.size();
        int64_t ok = 0, tot = 0;
        for (size_t i = 0; i < in.size(); ++i) {
          const int32_t best = seen[nearest[i]];
          p.part[i] = best;
          ++p.part_counts[static_cast<size_t>(best)];
          if (scored) {
            const int32_t t = apply_label_offset(in.labels[i], spec.label_offset);  // negative = ignored, before and after the offset
            if (t >= 0) { ++tot; ok += t == best; }
          }
        }
        if (tot) p.accuracy = static_cast<double>(ok) / static_cast<double>(tot);
        if (!spec.out_dir.empty()) {
          std::error_code ec;
          fs::create_directories(spec.out_dir, ec);
          p.seg_file = spec.out_dir + "/" + out_names[first + b] + ".seg";
          io::write_labels(p.seg_file, p.part);
        }
      }
      out.push_back(std::move(p));
    }
  }
  return out;
}

std::vector<PointsPrediction> predict_points_cpu(const PointsPredictSpec& spec, const EventSink& sink, Control& control) {
  return run_points_predict(spec, sink, control, cpu_points_device());
}

}  // namespace aic::engine
