// aic:gpu
// Device and command-line half of the regression tests for the review findings on the PointNet engine (tests/test_points_fixes.cpp has
// the CPU half). Needs an OpenCL device; exits 2 without one.
//  * the evaluation / prediction graphs on the device give the CPU's logits to float rounding at every batch size: 1, 2, 6, 8 and 16 (the
//    sizes that take the fp16 fast matmul path used to be off by ~5e-4 relative), classification and segmentation; the executor's own
//    default (fp16 frozen weights) is still what it was, and the option really is what governs it
//  * predict on the device: one label per input point, equal to the CPU's labels, at batch 1 and 8
//  * training on the device at batch 1 (segmentation without T-Nets) and with freeze_bn (batch 1, statistics unchanged), same first loss as the CPU
//  * the command line: --freeze-bn, a byte-order mark in a class-name file, the .seg output of predict-points
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <unistd.h>

#include "backends/adreno/adreno_executor.h"
#include "engine/points_cli.h"
#include "engine/points_data.h"
#include "engine/points_train.h"
#include "io/pointcloud.h"
#include "io/safetensors.h"
#include "tests/pointnet_fixture.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;
namespace pn = aic::test::pn;
using Kv = std::map<std::string, std::string>;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
}
static std::string err_of(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); } catch (...) { return "<other>"; }
  return "";
}
static bool says(const std::string& msg, const char* needle) { return msg.find(needle) != std::string::npos; }

static std::string g_root;
static std::string fresh(const std::string& name) {
  const std::string d = g_root + "/" + name;
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}
static void put(const std::string& path, const std::string& text) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream(path, std::ios::binary) << text;
}
static size_t file_lines(const std::string& p) {
  std::ifstream f(p);
  size_t n = 0;
  std::string l;
  while (std::getline(f, l)) ++n;
  return n;
}
static bool same_bytes(const Tensor& a, const Tensor& b) { return a.numel() == b.numel() && std::memcmp(a.data(), b.data(), a.numel() * 4) == 0; }

static PointsSpec base_spec(const std::string& task, const std::string& out) {
  PointsSpec s;
  s.data = "synthetic";
  s.task = task;
  s.size = "tiny";
  s.out_dir = out;
  return s;
}

// ---- eval logits: device vs CPU at every batch size ------------------------------------------------------------------------------------
static Tensor logits_of(const PointsDeviceFactory& f, const nn::PointNetModel& m, const nn::PointNetWeights& w, const Tensor& pts) {
  auto dev = f(m, false, PointsOptim{});
  for (const auto& [name, id] : m.params) dev->set_param(id, w.at(name));
  for (const auto& [id, t] : m.constants) dev->set_input(id, t);
  dev->set_input(m.points, pts);
  dev->run();
  return dev->read(m.logits);
}

static void test_eval_precision(Session& session) {
  const PointsDeviceFactory gpu = gpu_points_device(session), cpu = cpu_points_device();
  double worst = 0, worst_fp16 = 0;
  std::string detail;
  for (const bool seg : {false, true})
    for (const int B : {1, 2, 6, 8, 16}) {
      nn::PointNetConfig c = points_model_config("tiny", seg, B, 64, seg ? 4 : 40, true, true, 0.001);
      c.bn = nn::BnMode::Running;
      c.with_loss = false;
      const nn::PointNetModel m = nn::build_pointnet(c);
      nn::PointNetWeights w = nn::init_pointnet_weights(m, 7);
      std::mt19937 rng(3);
      std::normal_distribution<float> nd;
      for (const std::string& pre : m.tnet_out_layers)  // the T-Net output layers start at zero (identity transform): make them count
        for (const char* sfx : {".weight", ".bias"}) { Tensor& t = w.at(pre + sfx); for (size_t i = 0; i < t.numel(); ++i) t[i] = 0.05f * nd(rng); }
      Tensor pts({B, 3, 1, 64});
      for (size_t i = 0; i < pts.numel(); ++i) pts[i] = 0.5f * nd(rng);
      const Tensor ref = logits_of(cpu, m, w, pts), got = logits_of(gpu, m, w, pts);
      const double e = pn::norm_err(got, ref);
      worst = std::max(worst, e);
      if (e > 1e-5) detail += std::string(" [") + (seg ? "seg" : "cls") + " B=" + std::to_string(B) + ": " + std::to_string(e) + "]";
      if (!seg && (B == 1 || B == 8)) {  // the executor's own default: frozen fully connected weights stored as fp16 on the fast path
        AdrenoExecutor ex(compile(m.g, m.logits, m.keep(), AdrenoExecutor::program_alignment_floats(*session.dev), false), *session.dev);
        for (const auto& [name, id] : m.params) ex.set_param(id, w.at(name));
        for (const auto& [id, t] : m.constants) ex.set_input(id, t);
        ex.set_input(m.points, pts);
        ex.run();
        worst_fp16 = std::max(worst_fp16, pn::norm_err(ex.read(m.logits), ref));
      }
    }
  check(worst < 1e-5, "device eval logits equal the CPU's to float rounding at batch 1, 2, 6, 8 and 16, cls and seg (worst relative error " + std::to_string(worst) + ")" + detail);
  check(worst_fp16 > 3e-5, "the executor's default still stores frozen fast-path weights as fp16 (batch 1 / 8 error " + std::to_string(worst_fp16) + "): the option is what the engine turns off");
  // the same through the options object, both ways
  nn::PointNetConfig c = points_model_config("tiny", false, 8, 64, 40, true, true, 0.001);
  c.bn = nn::BnMode::Running;
  c.with_loss = false;
  const nn::PointNetModel m = nn::build_pointnet(c);
  nn::PointNetWeights w = nn::init_pointnet_weights(m, 11);
  std::mt19937 rng(5);
  std::normal_distribution<float> nd;
  Tensor pts({8, 3, 1, 64});
  for (size_t i = 0; i < pts.numel(); ++i) pts[i] = 0.5f * nd(rng);
  const Tensor ref = logits_of(cpu, m, w, pts);
  double e32 = 0, e16 = 0;
  for (const bool fp16 : {false, true}) {
    AdrenoExecutor::Options o;
    o.fp16_frozen_weights = fp16;
    AdrenoExecutor ex(compile(m.g, m.logits, m.keep(), AdrenoExecutor::program_alignment_floats(*session.dev), false), *session.dev, o);
    for (const auto& [name, id] : m.params) ex.set_param(id, w.at(name));
    for (const auto& [id, t] : m.constants) ex.set_input(id, t);
    ex.set_input(m.points, pts);
    ex.run();
    (fp16 ? e16 : e32) = pn::norm_err(ex.read(m.logits), ref);
  }
  check(e32 < 1e-5 && e16 > 3e-5, "AdrenoExecutor::Options: fp16_frozen_weights = false gives " + std::to_string(e32) + ", true gives " + std::to_string(e16) + " (batch 8)");
}

// ---- prediction on the device -----------------------------------------------------------------------------------------------------------
static void test_predict_device(Session& session) {
  Control ctl;
  PointsSpec s = base_spec("seg", fresh("seg_model"));
  s.points = 128; s.batch = 8; s.steps = 200; s.synth_per_class = 10;
  const PointsResult tr = train_points_cpu(s, nullptr, ctl);
  const std::string d = fresh("pred_in");
  std::vector<std::string> in;
  for (size_t k = 0; k < 9; ++k) {
    io::PointCloud pc = synth_composite(150 + 37 * k, 40 + k);
    pc.labels.clear();
    in.push_back(d + "/c" + std::to_string(k) + ".xyz");
    io::write_xyz(in.back(), pc);
  }
  size_t agree = 0, total = 0;
  bool lens = true;
  for (const int batch : {1, 8}) {
    PointsPredictSpec p;
    p.model_dir = s.out_dir;
    p.inputs = in;
    p.batch = batch;
    p.out_dir = fresh("pred_out_b" + std::to_string(batch));
    const auto g = predict_points(session, p, nullptr, ctl);
    p.out_dir.clear();
    const auto c = predict_points_cpu(p, nullptr, ctl);
    lens = lens && g.size() == in.size() && c.size() == in.size();
    for (size_t k = 0; lens && k < in.size(); ++k) {
      lens = lens && g[k].part.size() == 150 + 37 * k && file_lines(g[k].seg_file) == 150 + 37 * k;
      for (size_t i = 0; lens && i < g[k].part.size(); ++i) { ++total; agree += g[k].part[i] == c[k].part[i]; }
    }
  }
  check(tr.accuracy_after > 0.75 && lens, "predict on the device: one label (and one .seg line) per input point, 9 clouds of 150..446 points, batch 1 and 8");
  check(total > 0 && agree * 1000 >= total * 998, "predict on the device: the labels equal the CPU's (" + std::to_string(agree) + " of " + std::to_string(total) + " points)");
}

// ---- training on the device: batch 1 and frozen BatchNorm ---------------------------------------------------------------------------------
static void test_train_device(Session& session) {
  Control ctl;
  // segmentation without T-Nets at batch 1: same first loss as the CPU, trains
  PointsSpec s = base_spec("seg", fresh("t_seg"));
  s.input_transform = false; s.feature_transform = false;
  s.points = 64; s.batch = 1; s.steps = 80; s.synth_per_class = 6; s.lr = 3e-3; s.log_every = 1;
  const PointsResult g = train_points(session, s, nullptr, ctl);
  PointsSpec sc = s;
  sc.out_dir = fresh("t_seg_cpu");
  const PointsResult c = train_points_cpu(sc, nullptr, ctl);
  check(g.batch == 1 && g.steps_done == 80 && std::isfinite(g.loss_last) && g.device != "cpu", "device, seg without T-Nets, batch 1: 80 steps, finite loss");
  check(std::fabs(g.loss_first - c.loss_first) <= 1e-4 * std::max(1.0, std::fabs(c.loss_first)), "device vs CPU at batch 1: the first step's loss agrees (" + std::to_string(g.loss_first) + " vs " + std::to_string(c.loss_first) + ")");
  // frozen BatchNorm on the device
  PointsSpec a = base_spec("cls", fresh("t_a"));
  a.points = 64; a.batch = 16; a.steps = 100; a.synth_per_class = 20;
  const PointsResult ra = train_points(session, a, nullptr, ctl);
  PointsSpec b = a;
  b.out_dir = fresh("t_b");
  b.init = a.out_dir + "/model.safetensors";
  b.freeze_bn = true; b.batch = 1; b.steps = 40; b.lr = 1e-4; b.augment = false;
  const PointsResult rb = train_points(session, b, nullptr, ctl);
  const io::SafetensorsFile fa(a.out_dir + "/model.safetensors"), fb(b.out_dir + "/model.safetensors");
  bool stats = true;
  size_t n = 0;
  for (const auto& kv : fa.tensors())
    if (kv.first.find(".running_") != std::string::npos) { ++n; stats = stats && same_bytes(fa.load(kv.first), fb.load(kv.first)); }
  check(rb.batch == 1 && rb.steps_done == 40 && std::isfinite(rb.loss_last) && n >= 16 && stats, "device, freeze_bn at batch 1: 40 steps, all " + std::to_string(n) + " running statistics bit-identical to the checkpoint");
  check(rb.accuracy_after + 0.15 >= ra.accuracy_after && rb.accuracy_after >= 0.7, "device, freeze_bn: accuracy kept (" + std::to_string(ra.accuracy_after) + " -> " + std::to_string(rb.accuracy_after) + ")");
}

// ---- the command line -------------------------------------------------------------------------------------------------------------------
static int run(const char* mode, const Kv& kv, std::string& msg) {
  msg.clear();
  try { return points_cli(mode, kv); } catch (const std::runtime_error& e) { msg = e.what(); return -1000; } catch (...) { msg = "<other>"; return -1001; }
}
// stdout of a call, through a temporary file
static std::string capture(const std::function<void()>& f) {
  const std::string path = g_root + "/stdout.txt";
  std::fflush(stdout);
  const int saved = dup(1);
  if (!std::freopen(path.c_str(), "w", stdout)) { f(); return ""; }
  f();
  std::fflush(stdout);
  dup2(saved, 1);
  close(saved);
  clearerr(stdout);
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static void test_cli() {
  std::string m;
  const std::string data = fresh("cli_cls");
  write_synthetic_points(data, false, 8, 64, 9, "xyz");
  Kv t = {{"data", data}, {"task", "cls"}, {"size", "tiny"}, {"points", "64"}, {"batch", "8"}, {"steps", "30"}, {"out", fresh("cli_a")}, {"backend", "cpu"}, {"log", "30"}};
  check(run("train-points", t, m) == 0, "cli: a small classification model to fine-tune from");
  Kv ft = t;
  ft["out"] = fresh("cli_b");
  ft["init"] = t["out"] + "/model.safetensors";
  ft["batch"] = "1";
  check(says([&] { run("train-points", ft, m); return m; }(), "batch must be in [2, 1024]") && says(m, "freeze_bn"), "cli: batch 1 with batch statistics is refused, the message points at freeze_bn");
  ft["freeze-bn"] = "1";
  ft["steps"] = "6";
  check(run("train-points", ft, m) == 0 && fs::exists(ft["out"] + "/model.safetensors"), "cli: --freeze-bn 1 trains at --batch 1");
  ft["freeze-bn"] = "maybe";
  check(says([&] { run("train-points", ft, m); return m; }(), "--freeze-bn"), "cli: --freeze-bn takes 0 / 1 (anything else is an error naming the option)");
  ft["freeze-bn"] = "0";
  ft.erase("freeze-bn");
  ft["freeze_bn"] = "1";
  check(says([&] { run("train-points", ft, m); return m; }(), "unknown option --freeze_bn"), "cli: a misspelled --freeze_bn is an unknown option, not ignored");

  // a byte-order mark in a class-name file does not end up in the names
  put(g_root + "/names.txt", std::string("\xEF\xBB\xBF") + "alpha\nbeta\ngamma\ndelta\nepsilon\n");
  const std::string out = capture([&] { run("predict-points", {{"model", t["out"]}, {"input", data + "/cone/cone_0001.xyz"}, {"class-names", g_root + "/names.txt"}, {"top", "5"}, {"backend", "cpu"}}, m); });
  check(out.find("alpha") != std::string::npos && out.find("\xEF\xBB\xBF") == std::string::npos, "cli: a class-name file with a byte-order mark: the first name is read intact");

  // segmentation output
  const std::string sd = fresh("cli_seg");
  write_synthetic_points(sd, true, 3, 200, 4, "xyz");
  Kv st = {{"data", sd}, {"task", "seg"}, {"size", "tiny"}, {"points", "64"}, {"batch", "4"}, {"steps", "20"}, {"out", fresh("cli_seg_model")}, {"backend", "cpu"}, {"log", "20"}};
  check(run("train-points", st, m) == 0, "cli: a small segmentation model");
  fs::create_directories(g_root + "/in/a");
  fs::create_directories(g_root + "/in/b");
  fs::copy_file(sd + "/points/0001.xyz", g_root + "/in/a/x.xyz", fs::copy_options::overwrite_existing);
  io::PointCloud second = synth_composite(130, 77);
  second.labels.clear();
  io::write_xyz(g_root + "/in/b/x.xyz", second);
  const std::string so = fresh("cli_seg_out");
  const std::string text = capture([&] { run("predict-points", {{"model", st["out"]}, {"input", g_root + "/in/a/x.xyz," + g_root + "/in/b/x.xyz"}, {"out", so}, {"backend", "gpu"}}, m); });
  check(fs::exists(so + "/a_x.seg") && fs::exists(so + "/b_x.seg") && file_lines(so + "/a_x.seg") == 200 && file_lines(so + "/b_x.seg") == 130,
        "cli: predict-points --out with two inputs of the same stem writes a_x.seg (200 labels) and b_x.seg (130 labels), on the device");
  check(text.find("200 points") != std::string::npos && text.find("130 points") != std::string::npos && text.find("a_x.seg") != std::string::npos && text.find("one integer per input point") != std::string::npos,
        "cli: the output lists each input's point count and the file written");
}

int main() {
  g_root = (fs::temp_directory_path() / ("aic_points_fixes_gpu_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  try {
    Session session;
    try { session = open_session(1.0, 6.0); } catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
    test_eval_precision(session);
    test_predict_device(session);
    test_train_device(session);
    test_cli();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ++g_failures;
  }
  std::error_code ec;
  fs::remove_all(g_root, ec);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
