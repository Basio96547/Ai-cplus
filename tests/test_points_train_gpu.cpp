// aic:gpu
// PointNet training / prediction on the OpenCL device (PoCL on a PC, Adreno on the phone): the same engine loop as the CPU test
// (tests/test_points_train.cpp) with the AdrenoExecutor behind it.
//  * synthetic classification and segmentation learn on the device (held-out accuracy / mean IoU), and land within a few clouds of
//    the CPU executor's numbers for the same seed
//  * save -> predict on the device agrees with the trainer's own accuracy and with the CPU predictions of the same model
//  * the same seed gives byte-identical weights on the device (two runs); cancel stops the loop; a session without a device is an error
//  * real size: the published widths (3.47 M parameters, T-Nets, 1024-wide feature), N = 1024 points, batch 32 (classification) and a
//    segmentation batch of 8, two training steps with time per step and peak memory (VmHWM), model saved
// Needs an OpenCL device; exits 2 without one.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <unistd.h>

#include "engine/points_train.h"
#include "io/safetensors.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
}
static std::string err_of(const std::function<void()>& f) {
  try { f(); } catch (const std::runtime_error& e) { return e.what(); } catch (...) { return "<other>"; }
  return "";
}
static bool says(const std::string& msg, const char* needle) { return msg.find(needle) != std::string::npos; }
static double secs_since(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }

static std::string g_root;
static std::string fresh(const std::string& name) {
  const std::string d = g_root + "/" + name;
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}
static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static PointsSpec base_spec(const std::string& task, const std::string& out) {
  PointsSpec s;
  s.data = "synthetic";
  s.task = task;
  s.size = "tiny";
  s.out_dir = out;
  return s;
}

static void test_cls(Session& session) {
  PointsSpec s = base_spec("cls", fresh("cls_gpu"));
  s.points = 128; s.batch = 16; s.steps = 200; s.synth_per_class = 40;
  Control ctl;
  const auto t0 = std::chrono::steady_clock::now();
  const PointsResult g = train_points(session, s, nullptr, ctl);
  const double dt = secs_since(t0);
  PointsSpec sc = s;
  sc.out_dir = fresh("cls_cpu");
  const PointsResult c = train_points_cpu(sc, nullptr, ctl);
  std::printf("     classification on %s: held-out accuracy %.1f%% (cpu %.1f%%), %.0f ms/step, peak %.0f MB, %.1fs\n", g.device.c_str(), 100 * g.accuracy_after, 100 * c.accuracy_after, g.ms_per_step, g.peak_mb, dt);
  check(g.held_out && g.test_clouds == 40 && g.steps_done == 200 && !g.cancelled && g.device != "cpu", "gpu cls: 200 steps on the device, 40 held-out clouds");
  check(g.accuracy_after >= 0.90 && g.accuracy_before < 0.6, "gpu cls: held-out accuracy >= 90 % (from near chance)");
  check(std::fabs(g.accuracy_after - c.accuracy_after) <= 0.1 && std::fabs(g.accuracy_before - c.accuracy_before) <= 0.1, "gpu cls: within 4 clouds of the CPU executor's accuracy for the same seed");
  check(g.loss_last < 0.7 * g.loss_first, "gpu cls: the loss falls by 30 % or more");
  check(fs::exists(s.out_dir + "/model.safetensors") && fs::exists(s.out_dir + "/pointnet.json"), "gpu cls: model saved");
  // the device-trained model, predicted on the device and on the CPU
  const std::string data = fresh("cls_files");
  write_synthetic_points(data, false, 6, 128, 4242, "mix");
  PointsPredictSpec p;
  p.model_dir = s.out_dir;
  p.top_k = 3;
  p.batch = 7;
  for (const char* n : {"cone", "cube", "cylinder", "sphere", "torus"}) p.inputs.push_back(data + "/" + n);
  const auto pg = predict_points(session, p, nullptr, ctl);
  const auto pc = predict_points_cpu(p, nullptr, ctl);
  bool agree = pg.size() == 30 && pc.size() == 30;
  double worst = 0;
  int good = 0;
  for (size_t i = 0; agree && i < pg.size(); ++i) {
    agree = pg[i].top.size() == 3 && pg[i].top[0].first == pc[i].top[0].first;
    worst = std::max(worst, std::fabs(pg[i].top[0].second - pc[i].top[0].second));
    good += pg[i].top[0].first == fs::path(pg[i].input).parent_path().filename().string();
  }
  check(agree && worst < 2e-3, "gpu predict: same top-1 class as the CPU executor for 30 files, probabilities within " + std::to_string(worst));
  check(good >= 25, "gpu predict: " + std::to_string(good) + " / 30 unseen files labelled correctly");
}

static void test_seg(Session& session) {
  PointsSpec s = base_spec("seg", fresh("seg_gpu"));
  s.points = 256; s.batch = 8; s.steps = 300; s.synth_per_class = 12;
  Control ctl;
  const auto t0 = std::chrono::steady_clock::now();
  const PointsResult g = train_points(session, s, nullptr, ctl);
  const double dt = secs_since(t0);
  std::printf("     segmentation on %s: point accuracy %.1f%%, mean IoU %.3f, %.0f ms/step, peak %.0f MB, %.1fs\n", g.device.c_str(), 100 * g.accuracy_after, g.miou_after, g.ms_per_step, g.peak_mb, dt);
  check(g.seg && g.classes == 4 && g.test_clouds == 12, "gpu seg: 4 parts, 12 held-out objects");
  check(g.miou_after >= 0.80 && g.accuracy_after >= 0.93, "gpu seg: held-out mean IoU >= 0.80 and point accuracy >= 93 %");
  check(g.iou_after.size() == 4 && *std::min_element(g.iou_after.begin(), g.iou_after.end()) > 0.6, "gpu seg: every part reaches IoU > 0.6");
  const std::string col = fresh("seg_files");
  write_synthetic_points(col, true, 3, 256, 777, "xyz", "column");
  PointsPredictSpec p;
  p.model_dir = s.out_dir;
  p.label_column = true;
  p.inputs = {col};
  const auto preds = predict_points(session, p, nullptr, ctl);
  double acc = 0;
  for (const auto& pr : preds) acc += pr.accuracy;
  acc /= std::max<size_t>(1, preds.size());
  check(preds.size() == 15 && acc >= 0.9, "gpu predict (segmentation): 15 labelled objects, mean point accuracy " + std::to_string(acc));
}

static void test_consistency_and_determinism(Session& session) {
  // trainer accuracy on the training clouds == accuracy of predict on the same files (same preprocessing, same weights, same device)
  const std::string data = fresh("cons_data");
  write_synthetic_points(data, false, 6, 64, 21, "mix");
  PointsSpec s = base_spec("cls", fresh("cons_model"));
  s.data = data; s.points = 64; s.batch = 8; s.steps = 60; s.test_fraction = 0.0;
  Control ctl;
  const PointsResult r = train_points(session, s, nullptr, ctl);
  PointsPredictSpec p;
  p.model_dir = s.out_dir;
  for (const char* n : {"cone", "cube", "cylinder", "sphere", "torus"}) p.inputs.push_back(data + "/" + n);
  const auto preds = predict_points(session, p, nullptr, ctl);
  int ok = 0;
  for (const auto& pr : preds) ok += pr.top[0].first == fs::path(pr.input).parent_path().filename().string();
  check(!r.held_out && preds.size() == 30 && std::fabs(ok / 30.0 - r.accuracy_after) < 1e-12, "gpu: predict accuracy on the training files (" + std::to_string(ok) + "/30) equals the trainer's " + std::to_string(r.accuracy_after));

  auto run = [&](const char* dir, uint64_t seed) {
    PointsSpec d = base_spec("cls", fresh(dir));
    d.points = 64; d.batch = 8; d.steps = 12; d.synth_per_class = 8; d.seed = seed;
    train_points(session, d, nullptr, ctl);
    return slurp(d.out_dir + "/model.safetensors");
  };
  const std::string a = run("det_a", 3), b = run("det_b", 3), c = run("det_c", 4);
  check(!a.empty() && a == b, "gpu determinism: the same seed gives byte-identical weights on the device");
  check(a != c, "gpu determinism: another seed gives other weights");

  PointsSpec k = base_spec("cls", fresh("cancel_gpu"));
  k.points = 64; k.batch = 8; k.steps = 500; k.synth_per_class = 8; k.log_every = 1;
  Control cancel;
  const PointsResult kr = train_points(session, k, [&](const Event& e) { if (e.kind == Event::Kind::Progress && e.step >= 3) cancel.cancel(); }, cancel);
  check(kr.cancelled && kr.steps_done == 3 && !fs::exists(k.out_dir + "/model.safetensors"), "gpu cancel: stops after step 3 of 500, nothing saved");

  Session none;  // no device in the session: a readable error, not a crash
  PointsSpec nd = base_spec("cls", fresh("none"));
  nd.points = 64; nd.batch = 8; nd.steps = 2; nd.synth_per_class = 4;
  check(says(err_of([&] { train_points(none, nd, nullptr, ctl); }), "no OpenCL device"), "gpu: a session without a device is an error");
  check(says(err_of([&] { predict_points(none, p, nullptr, ctl); }), "no OpenCL device"), "gpu predict: a session without a device is an error");
}

// The published PointNet at full size through the engine: N = 1024, 3.47 M parameters. Few steps: the point is that nothing breaks
// (memory plan, 1x1 convolutions over 32 x 1024 points, the 1088-channel segmentation concat) and what a step costs.

// train_points at full size, halving the batch while the device refuses the planned arena (Adreno 830: one allocation is capped at
// 1 GiB, batch 32 x 1024 points plans 1.4 GiB). Returns the result of the first batch that fits; `spec.batch` is left at that batch.
static PointsResult train_fitting(Session& session, PointsSpec& s, Control& ctl) {
  for (;;) {
    try { return train_points(session, s, nullptr, ctl); }
    catch (const std::runtime_error& e) {
      if (s.batch <= 1 || !std::strstr(e.what(), "max single allocation")) throw;
      std::printf("     batch %d: %s -> halving the batch\n", s.batch, e.what());
      s.batch /= 2;
    }
  }
}

static void test_real_size(Session& session) {
  Control ctl;
  {
    PointsSpec s = base_spec("cls", fresh("full_cls"));
    s.size = "full"; s.points = 1024; s.batch = 32; s.steps = 2; s.synth_per_class = 10; s.log_every = 1;
    const auto t0 = std::chrono::steady_clock::now();
    const PointsResult r = train_fitting(session, s, ctl);
    const double dt = secs_since(t0);
    std::printf("     full-size classification (N=1024, batch %d, %d steps) on %s: %.0f ms/step, peak memory %.0f MB (VmHWM), %.1fs in all, loss %.3f -> %.3f\n", r.batch, r.steps_done, r.device.c_str(), r.ms_per_step, r.peak_mb, dt, r.loss_first, r.loss_last);
    check(r.steps_done == 2 && r.batch == s.batch && r.points == 1024 && std::isfinite(r.loss_first) && std::isfinite(r.loss_last) && r.ms_per_step > 0, "full-size cls: 2 steps at N=1024, batch " + std::to_string(s.batch) + " (32 where the device allows it), finite losses");
    check(r.peak_mb > 0 && r.peak_mb < 8000, "full-size cls: peak memory " + std::to_string(r.peak_mb) + " MB is reported and sane");
    const std::string f = s.out_dir + "/model.safetensors";
    check(fs::exists(f) && fs::file_size(f) > 13u * 1000 * 1000 && fs::file_size(f) < 16u * 1000 * 1000, "full-size cls: the saved model is the published ~14 MB (" + std::to_string(fs::file_size(f)) + " bytes)");
    const io::SafetensorsFile st(f);
    check(st.has("feat.conv3.weight") && st.tensors().at("feat.conv3.weight").shape == std::vector<int64_t>({1024, 128, 1}) && st.tensors().at("fc3.weight").shape == std::vector<int64_t>({5, 256}), "full-size cls: widths 64 / 128 / 1024 and a 5-way head, torch names");
  }
  {
    PointsSpec s = base_spec("seg", fresh("full_seg"));
    s.size = "full"; s.points = 1024; s.batch = 8; s.steps = 2; s.synth_per_class = 4; s.log_every = 1;
    const auto t0 = std::chrono::steady_clock::now();
    const PointsResult r = train_fitting(session, s, ctl);
    const double dt = secs_since(t0);
    std::printf("     full-size segmentation (N=1024, batch %d, %d steps) on %s: %.0f ms/step, peak memory %.0f MB (VmHWM), %.1fs in all, loss %.3f -> %.3f\n", r.batch, r.steps_done, r.device.c_str(), r.ms_per_step, r.peak_mb, dt, r.loss_first, r.loss_last);
    check(r.steps_done == 2 && r.batch == s.batch && r.seg && r.classes == 4 && std::isfinite(r.loss_first) && std::isfinite(r.loss_last), "full-size seg: 2 steps at N=1024, batch " + std::to_string(s.batch) + " (8 where the device allows it), finite losses");
    check(r.peak_mb > 0 && r.peak_mb < 8000, "full-size seg: peak memory " + std::to_string(r.peak_mb) + " MB is reported and sane");
  }
}

int main() {
  Session session;
  try { session = open_session(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", session.dev->name().c_str());
  g_root = (fs::temp_directory_path() / ("aic_points_gpu_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  const auto t0 = std::chrono::steady_clock::now();
  try {
    test_cls(session);
    test_seg(session);
    test_consistency_and_determinism(session);
    test_real_size(session);
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("total %.1fs\n", secs_since(t0));
  std::error_code ec;
  fs::remove_all(g_root, ec);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
