// engine/points_train on the CPU reference executor (the same loop the OpenCL path runs; tests/test_points_train_gpu.cpp covers the device).
//  * classification on the built-in synthetic shapes learns: high held-out accuracy from ~20 % before training
//  * segmentation on the synthetic pedestal objects: per-part IoU / mean IoU on held-out objects
//  * the event contract (stages in order, progress, final result), cancellation, no model saved on cancel
//  * save -> predict: <out>/model.safetensors + pointnet.json reload and reproduce the training-set accuracy exactly, from a
//    model folder or from weights + config, with class names and top-k probabilities; segmentation prediction writes .seg files
//  * fine-tuning: --init loads a checkpoint (backbone unchanged at a vanishing learning rate), reset_head swaps the last layer,
//    a class-count mismatch without it is an error
//  * determinism: the same seed gives byte-identical weights, another seed does not
//  * configs: our pointnet.json and the torch-pointcloud hub config.json (hparams / classes), extra input channels refused,
//    a fuzz run over the config reader (only std::runtime_error may come out)
//  * every bad option / data / checkpoint is a readable std::runtime_error
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <unistd.h>

#include "engine/points_train.h"
#include "io/json.h"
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
static void put(const std::string& path, const std::string& text) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  std::ofstream(path, std::ios::binary) << text;
}

struct Recorder {
  std::vector<std::string> stages, logs;
  int progress = 0, results = 0, last_step = 0, steps = 0;
  bool monotone = true;
  std::string result_text;
  EventSink sink() {
    return [this](const Event& e) {
      if (e.kind == Event::Kind::Stage) stages.push_back(e.text);
      else if (e.kind == Event::Kind::Log) logs.push_back(e.text);
      else if (e.kind == Event::Kind::Progress) { ++progress; monotone = monotone && e.step > last_step; last_step = e.step; steps = e.steps; }
      else if (e.kind == Event::Kind::Result) { ++results; result_text = e.text; }
    };
  }
  bool logged(const char* needle) const { for (const std::string& l : logs) if (says(l, needle)) return true; return false; }
};

static PointsSpec base_spec(const std::string& task, const std::string& out) {
  PointsSpec s;
  s.data = "synthetic";
  s.task = task;
  s.size = "tiny";
  s.out_dir = out;
  return s;
}

static std::string g_cls_model, g_seg_model;

// ---- classification --------------------------------------------------------------------------------------------------------------
static void test_cls_training() {
  PointsSpec s = base_spec("cls", fresh("cls_model"));
  s.points = 128; s.batch = 16; s.steps = 200; s.synth_per_class = 40;
  Recorder rec;
  Control ctl;
  const auto t0 = std::chrono::steady_clock::now();
  const PointsResult r = train_points_cpu(s, rec.sink(), ctl);
  const double dt = secs_since(t0);
  char msg[400];
  std::snprintf(msg, sizeof msg, "synthetic classification (tiny, N=128, B=16, 200 steps): held-out accuracy %.1f%% (before %.1f%%), mean class accuracy %.1f%%, %.0f ms/step, peak %.0f MB, %.1fs",
                100 * r.accuracy_after, 100 * r.accuracy_before, 100 * r.class_accuracy_after, r.ms_per_step, r.peak_mb, dt);
  std::printf("     %s\n", msg);
  check(r.held_out && r.test_clouds == 40 && r.train_clouds == 160 && r.classes == 5 && r.points == 128 && r.batch == 16 && !r.seg && !r.cancelled, "cls: 160 train / 40 held-out clouds, 5 classes, nothing cancelled");
  check(r.accuracy_after >= 0.90, "cls: held-out accuracy >= 90 %");
  check(r.accuracy_before < 0.6 && r.accuracy_after > r.accuracy_before + 0.3, "cls: accuracy before training is near chance, training lifts it by > 30 points");
  check(r.class_accuracy_after >= 0.88, "cls: mean class accuracy >= 88 %");
  check(r.steps_done == 200 && std::isfinite(r.loss_first) && std::isfinite(r.loss_last) && r.loss_last < 0.7 * r.loss_first, "cls: the training loss falls by 30 % or more (first window " + std::to_string(r.loss_first) + ", last " + std::to_string(r.loss_last) + ")");
  check(r.ms_per_step > 0 && r.seconds > 0 && r.device == "cpu" && r.class_names.size() == 5 && r.class_names[0] == "sphere", "cls: ms/step, wall time, device and class names reported");
  check(rec.stages == std::vector<std::string>({"prepare", "load", "baseline", "train", "evaluate", "save", "done"}), "events: stages prepare, load, baseline, train, evaluate, save, done in order");
  check(rec.progress == 20 && rec.monotone && rec.steps == 200 && rec.results == 1 && rec.result_text == s.out_dir, "events: 20 progress events with rising steps, one final result naming the output folder");
  check(rec.logged("held-out before training") && rec.logged("held-out after training") && rec.logged("ms/step") && rec.logged("model saved"), "events: log lines before / after accuracy, ms/step, model saved");
  check(fs::exists(s.out_dir + "/model.safetensors") && fs::exists(s.out_dir + "/pointnet.json"), "model.safetensors and pointnet.json written");
  const io::SafetensorsFile f(s.out_dir + "/model.safetensors");
  check(f.has("feat.stn.conv1.weight") && f.has("fc3.weight") && f.has("feat.bn1.running_var") && f.has("bn2.num_batches_tracked") && f.tensors().at("fc3.weight").shape == std::vector<int64_t>({5, 16}), "weights use torch state_dict names (feat.stn.conv1.weight, fc3.weight, ...running_var, num_batches_tracked)");
  g_cls_model = s.out_dir;
}

// ---- segmentation ----------------------------------------------------------------------------------------------------------------
static void test_seg_training() {
  PointsSpec s = base_spec("seg", fresh("seg_model"));
  s.points = 256; s.batch = 8; s.steps = 300; s.synth_per_class = 12;
  Recorder rec;
  Control ctl;
  const auto t0 = std::chrono::steady_clock::now();
  const PointsResult r = train_points_cpu(s, rec.sink(), ctl);
  const double dt = secs_since(t0);
  std::printf("     synthetic segmentation (tiny, N=256, B=8, 300 steps): point accuracy %.1f%%, mean IoU %.3f (before %.3f), %.0f ms/step, peak %.0f MB, %.1fs; IoU per part:", 100 * r.accuracy_after, r.miou_after, r.miou_before, r.ms_per_step, r.peak_mb, dt);
  for (size_t c = 0; c < r.iou_after.size(); ++c) std::printf(" %s %.3f", synth_part_name(static_cast<int>(c)), r.iou_after[c]);
  std::printf("\n");
  check(r.seg && r.held_out && r.classes == 4 && r.test_clouds == 12 && r.train_clouds == 48, "seg: 48 train / 12 held-out objects, 4 parts");
  check(r.miou_after >= 0.80 && r.accuracy_after >= 0.93, "seg: held-out mean IoU >= 0.80 and point accuracy >= 93 %");
  check(r.iou_after.size() == 4 && *std::min_element(r.iou_after.begin(), r.iou_after.end()) > 0.6, "seg: every part reaches IoU > 0.6 (base, column, head, ring)");
  check(r.miou_before < 0.3, "seg: mean IoU before training is low");
  check(rec.logged("per-part IoU") && rec.logged("base"), "seg: the log lists the per-part IoU with the synthetic part names");
  g_seg_model = s.out_dir;
}

// ---- save -> predict ----------------------------------------------------------------------------------------------------------------
static void test_predict() {
  // the training-set accuracy the trainer reports must be exactly what predict gives on the same files: same preprocessing, same weights
  const std::string data = fresh("pred_data");
  write_synthetic_points(data, false, 6, 64, 21, "mix");
  PointsSpec s = base_spec("cls", fresh("pred_model"));
  s.data = data; s.points = 64; s.batch = 8; s.steps = 60; s.test_fraction = 0.0;
  Control ctl;
  const PointsResult r = train_points_cpu(s, nullptr, ctl);
  check(!r.held_out && r.test_clouds == 0 && r.train_clouds == 30 && r.class_names == std::vector<std::string>({"cone", "cube", "cylinder", "sphere", "torus"}), "folder data, test_fraction 0: metrics on the training clouds, class names from the folders");

  PointsPredictSpec p;
  p.model_dir = s.out_dir;
  p.points = 64;
  p.top_k = 3;
  p.batch = 7;  // not a divisor of 30: the short last batch is padded
  for (const char* c : {"cone", "cube", "cylinder", "sphere", "torus"}) p.inputs.push_back(data + "/" + c);
  Recorder rec;
  const std::vector<PointsPrediction> preds = predict_points_cpu(p, rec.sink(), ctl);
  int ok = 0;
  bool sorted = true, sums = true, names = true;
  for (const PointsPrediction& pr : preds) {
    const std::string cls = fs::path(pr.input).parent_path().filename().string();
    ok += !pr.top.empty() && pr.top[0].first == cls;
    sorted = sorted && pr.top.size() == 3 && pr.top[0].second >= pr.top[1].second && pr.top[1].second >= pr.top[2].second;
    double sum = 0;
    for (const auto& t : pr.top) sum += t.second;
    sums = sums && sum <= 1.0 + 1e-9 && sum > 0.3;
    names = names && pr.top[0].first.find("class ") == std::string::npos;
  }
  check(preds.size() == 30, "predict: one prediction per file of the five folders (30)");
  check(std::fabs(static_cast<double>(ok) / 30.0 - r.accuracy_after) < 1e-12, "predict: accuracy over the files (" + std::to_string(ok) + "/30) equals the trainer's own " + std::to_string(r.accuracy_after));
  check(sorted && sums && names, "predict: top-3 sorted by probability, probabilities valid, class names from pointnet.json");
  check(rec.logged("tensors loaded"), "predict: logs what it loaded");

  PointsPredictSpec q;  // the same model through weights + our config
  q.weights = s.out_dir + "/model.safetensors";
  q.config = s.out_dir + "/pointnet.json";
  q.points = 64;
  q.top_k = 3;
  q.inputs = p.inputs;
  const std::vector<PointsPrediction> viaw = predict_points_cpu(q, nullptr, ctl);
  bool same = viaw.size() == preds.size();
  for (size_t i = 0; same && i < preds.size(); ++i) same = viaw[i].top == preds[i].top;
  check(same, "predict: weights + config gives the same top-3 lists as the model folder");

  // a tensor rename table
  {
    const io::SafetensorsFile f(s.out_dir + "/model.safetensors");
    std::vector<std::pair<std::string, Tensor>> v;
    std::map<std::string, std::string> ren;
    for (const auto& [name, info] : f.tensors()) { (void)info; v.emplace_back("x_" + name, f.load(name)); ren["x_" + name] = name; }
    const std::string renamed = g_root + "/renamed.safetensors";
    io::write_safetensors(renamed, v);
    PointsPredictSpec rp = q;
    rp.weights = renamed;
    rp.inputs = {data + "/cone"};
    check(!err_of([&] { predict_points_cpu(rp, nullptr, ctl); }).empty(), "predict: unknown tensor names without a rename table are an error");
    rp.rename = ren;
    const auto rr = predict_points_cpu(rp, nullptr, ctl);
    check(rr.size() == 6 && rr[0].top == preds[0].top, "predict: a rename table maps the checkpoint's names onto ours");
  }
  PointsPredictSpec named = p;
  named.class_names = {"a", "b", "c", "d", "e"};
  named.inputs = {data + "/cone/cone_0001.xyz"};
  const auto nm = predict_points_cpu(named, nullptr, ctl);
  check(nm.size() == 1 && nm[0].top[0].first.size() == 1, "predict: class_names given by the caller replace the saved ones");

  // inspect lists the checkpoint
  PointsPredictSpec in = q;
  in.inspect = true;
  in.inputs.clear();
  Recorder irec;
  const auto none = predict_points_cpu(in, irec.sink(), ctl);
  check(none.empty() && irec.logged("fc1.weight") && irec.logged("covered"), "inspect: lists the tensors and the coverage, runs nothing");

  // errors
  PointsPredictSpec bad;
  check(says(err_of([&] { predict_points_cpu(bad, nullptr, ctl); }), "model_dir"), "predict: neither model_dir nor weights: says what to give");
  PointsPredictSpec noin = q;
  noin.inputs.clear();
  check(says(err_of([&] { predict_points_cpu(noin, nullptr, ctl); }), "no input point clouds"), "predict: no inputs is an error");
  PointsPredictSpec nofile = q;
  nofile.inputs = {g_root + "/missing.xyz"};
  check(says(err_of([&] { predict_points_cpu(nofile, nullptr, ctl); }), "missing.xyz"), "predict: a missing input file is an error naming it");
  put(g_root + "/garbage.xyz", "1 2 three\n");
  PointsPredictSpec garbage = q;
  garbage.inputs = {g_root + "/garbage.xyz"};
  check(says(err_of([&] { predict_points_cpu(garbage, nullptr, ctl); }), "garbage.xyz"), "predict: a malformed cloud is an error naming the file");
  PointsPredictSpec wrongsize = q;
  wrongsize.config.clear();
  wrongsize.size = "small";
  wrongsize.classes = 5;
  wrongsize.inputs = {data + "/cone"};
  check(says(err_of([&] { predict_points_cpu(wrongsize, nullptr, ctl); }), "--inspect"), "predict: a checkpoint of another architecture: the error points at --inspect");
  PointsPredictSpec nomodel = p;
  nomodel.model_dir = g_root + "/no_such_model";
  check(!err_of([&] { predict_points_cpu(nomodel, nullptr, ctl); }).empty(), "predict: a model folder without pointnet.json is an error");
  PointsPredictSpec bigbatch = p;
  bigbatch.batch = 5000;
  check(says(err_of([&] { predict_points_cpu(bigbatch, nullptr, ctl); }), "batch"), "predict: batch out of range is an error");

  // the models trained above: classification predictions on fresh synthetic files (new seed, not seen in training)
  const std::string fresh_data = fresh("pred_fresh");
  write_synthetic_points(fresh_data, false, 6, 128, 4242, "mix");
  PointsPredictSpec fp;
  fp.model_dir = g_cls_model;
  fp.top_k = 2;
  for (const char* c : {"cone", "cube", "cylinder", "sphere", "torus"}) fp.inputs.push_back(fresh_data + "/" + c);
  int good = 0;
  const auto fpreds = predict_points_cpu(fp, nullptr, ctl);
  for (const auto& pr : fpreds) good += pr.top[0].first == fs::path(pr.input).parent_path().filename().string();
  check(fpreds.size() == 30 && good >= 25, "predict: the 200-step model labels 30 unseen files (all four formats): " + std::to_string(good) + " / 30 correct");
  // a different point count than the model's: the clouds are resampled (here from 512 down to 128)
  const std::string big = fresh("pred_512");
  write_synthetic_points(big, false, 4, 512, 4343, "xyz");
  PointsPredictSpec bp = fp;
  bp.inputs = {big + "/cube", big + "/cone"};
  const auto bpreds = predict_points_cpu(bp, nullptr, ctl);
  check(bpreds.size() == 8 && std::all_of(bpreds.begin(), bpreds.end(), [](const PointsPrediction& pr) { return pr.top.size() == 2; }), "predict: clouds with more points than the model's N are resampled");

  // segmentation: labelled clouds (x y z label) -> accuracy; --out writes one .seg per cloud
  const std::string col = fresh("pred_seg");
  write_synthetic_points(col, true, 3, 256, 777, "xyz", "column");
  PointsPredictSpec sp;
  sp.model_dir = g_seg_model;
  sp.label_column = true;
  sp.inputs = {col};
  sp.out_dir = g_root + "/pred_seg_out";
  const auto spreds = predict_points_cpu(sp, nullptr, ctl);
  double acc = 0;
  bool seg_ok = spreds.size() == 15;
  for (const auto& pr : spreds) {
    acc += pr.accuracy;
    int total = 0;
    for (int c : pr.part_counts) total += c;
    seg_ok = seg_ok && pr.part.size() == 256 && pr.part_counts.size() == 4 && total == 256 && pr.top.empty();
  }
  acc /= static_cast<double>(spreds.size());
  check(seg_ok && acc >= 0.9, "predict (segmentation): 15 labelled objects, mean point accuracy " + std::to_string(acc) + " >= 0.9");
  size_t written = 0;
  bool labels_ok = true;
  for (const auto& e : fs::directory_iterator(sp.out_dir)) {
    if (e.path().extension() != ".seg") continue;
    ++written;
    const std::vector<int32_t> v = io::load_labels(e.path().string(), 256);
    labels_ok = labels_ok && std::all_of(v.begin(), v.end(), [](int32_t l) { return l >= 0 && l < 4; });
  }
  check(written == 15 && labels_ok, "predict (segmentation): --out holds 15 .seg files of 256 labels in 0..3");
}

// ---- cancel -------------------------------------------------------------------------------------------------------------------------
static void test_cancel() {
  PointsSpec s = base_spec("cls", fresh("cancel_model"));
  s.points = 64; s.batch = 8; s.steps = 500; s.synth_per_class = 8; s.log_every = 1;
  Control ctl;
  const PointsResult r = train_points_cpu(s, [&](const Event& e) { if (e.kind == Event::Kind::Progress && e.step >= 3) ctl.cancel(); }, ctl);
  check(r.cancelled && r.steps_done == 3, "cancel: a cancel request from the event sink stops the loop at the next step (3 of 500 done)");
  check(!fs::exists(s.out_dir + "/model.safetensors") && !fs::exists(s.out_dir + "/pointnet.json"), "cancel: nothing is saved");
  Control already;
  already.cancel();
  const PointsResult r0 = train_points_cpu(s, nullptr, already);
  check(r0.cancelled && r0.steps_done == 0, "cancel: a run that is cancelled before it starts does no step");
}

// ---- determinism ----------------------------------------------------------------------------------------------------------------------
static void test_determinism() {
  auto run = [&](const char* dir, uint64_t seed, const std::string& opt) {
    PointsSpec s = base_spec("cls", fresh(dir));
    s.points = 64; s.batch = 8; s.steps = 12; s.synth_per_class = 8; s.seed = seed; s.optimizer = opt;
    Control ctl;
    const PointsResult r = train_points_cpu(s, nullptr, ctl);
    return std::make_pair(slurp(s.out_dir + "/model.safetensors"), r);
  };
  const auto a = run("det_a", 3, "adamw"), b = run("det_b", 3, "adamw"), c = run("det_c", 4, "adamw");
  check(!a.first.empty() && a.first == b.first, "determinism: the same seed gives byte-identical weights (" + std::to_string(a.first.size()) + " bytes)");
  check(a.second.loss_last == b.second.loss_last && a.second.accuracy_after == b.second.accuracy_after && a.second.accuracy_before == b.second.accuracy_before, "determinism: identical losses and accuracies");
  check(a.first != c.first, "determinism: another seed gives other weights");
  const auto sgd1 = run("det_s1", 3, "sgd"), sgd2 = run("det_s2", 3, "sgd");
  check(sgd1.first == sgd2.first && sgd1.first != a.first, "determinism: SGD with momentum is reproducible too, and differs from AdamW");
  // the data order and augmentation depend on the seed only, not on the thread count of the loader: a folder load twice
  const std::string data = fresh("det_data");
  write_synthetic_points(data, false, 6, 64, 9, "mix");
  auto folder = [&](const char* dir) {
    PointsSpec s = base_spec("cls", fresh(dir));
    s.data = data; s.points = 64; s.batch = 8; s.steps = 8;
    Control ctl;
    train_points_cpu(s, nullptr, ctl);
    return slurp(s.out_dir + "/model.safetensors");
  };
  check(folder("det_f1") == folder("det_f2"), "determinism: training from a folder of mixed file formats is reproducible");
}

// ---- fine-tuning -----------------------------------------------------------------------------------------------------------------------
static void test_finetune() {
  const std::string data = fresh("ft_data");
  write_synthetic_points(data, false, 20, 128, 31, "xyz");
  for (const char* c : {"sphere", "cylinder"}) fs::remove_all(data + "/" + c);  // three classes left: cone cube torus
  PointsSpec s = base_spec("cls", fresh("ft_model"));
  s.data = data; s.points = 128; s.batch = 8; s.steps = 150; s.init = g_cls_model + "/model.safetensors";
  Control ctl;
  check(says(err_of([&] { train_points_cpu(s, nullptr, ctl); }), "shape"), "fine-tune: a 5-class checkpoint for a 3-class dataset is an error naming the shapes");
  s.reset_head = true;
  Recorder rec;
  const PointsResult r = train_points_cpu(s, rec.sink(), ctl);
  check(r.classes == 3 && rec.logged("re-initialised") && rec.logged("5 classes"), "fine-tune: reset_head keeps the backbone and re-initialises the last layer for 3 classes");
  check(r.test_clouds == 12 && r.accuracy_after >= 0.9, "fine-tune: 150 steps from the pre-trained backbone reach >= 90 % on the 3 held-out classes (got " + std::to_string(r.accuracy_after) + ")");
  // the backbone really came from the checkpoint: a near-zero learning rate leaves it (almost) untouched
  PointsSpec z = s;
  z.out_dir = fresh("ft_zero");
  z.steps = 2; z.lr = 1e-9; z.weight_decay = 0;
  train_points_cpu(z, nullptr, ctl);
  const io::SafetensorsFile before(g_cls_model + "/model.safetensors"), after(z.out_dir + "/model.safetensors");
  const Tensor w0 = before.load("feat.conv2.weight"), w1 = after.load("feat.conv2.weight");
  double d = 0;
  for (size_t i = 0; i < w0.numel(); ++i) d = std::max(d, std::fabs(double(w0[i]) - w1[i]));
  check(w0.numel() > 0 && w0.numel() == w1.numel() && d < 1e-6, "fine-tune: feat.conv2.weight equals the checkpoint's (max difference " + std::to_string(d) + ")");
  check(after.tensors().at("fc3.weight").shape == std::vector<int64_t>({3, 16}), "fine-tune: the saved model has the new 3-way head");
  // an architecture mismatch
  PointsSpec big = s;
  big.size = "small";
  big.reset_head = false;
  check(says(err_of([&] { train_points_cpu(big, nullptr, ctl); }), "has shape"), "fine-tune: a checkpoint of another size is an error naming the shapes");
  PointsSpec missing = s;
  missing.init = g_root + "/nope.safetensors";
  check(!err_of([&] { train_points_cpu(missing, nullptr, ctl); }).empty(), "fine-tune: a missing checkpoint is an error");
}

// ---- configs ---------------------------------------------------------------------------------------------------------------------------
static void test_configs() {
  const nn::PointNetConfig full = points_model_config("full", false, 4, 256, 40, true, true, 0.001), small = points_model_config("small", true, 4, 256, 4, true, false, 0.0), tiny = points_model_config("tiny", false, 4, 64, 3, false, false, 0.5);
  check(full.mlp2 == std::vector<int>({128, 1024}) && full.mlp1 == std::vector<int>({64}) && full.head == std::vector<int>({512, 256}) && full.task == nn::PointNetTask::Cls && full.classes == 40, "points_model_config full: the published widths (64 | 128 1024 | head 512 256)");
  check(small.task == nn::PointNetTask::Seg && !small.feature_transform && small.mlp2 == std::vector<int>({64, 256}) && tiny.reg_weight == 0.5f && !tiny.input_transform, "points_model_config: seg / transform flags / reg weight carried over");
  check(says(err_of([] { points_model_config("huge", false, 2, 64, 3, true, true, 0.001); }), "size must be"), "points_model_config: unknown size is an error");

  // our pointnet.json
  const PointsModelInfo ours = read_points_model_info(g_cls_model + "/pointnet.json");
  check(ours.cfg.task == nn::PointNetTask::Cls && ours.cfg.classes == 5 && ours.cfg.points == 128 && ours.cfg.mlp2 == std::vector<int>({32, 128}) && ours.class_names.size() == 5 && ours.class_names[4] == "torus", "pointnet.json: task, classes, N, widths and class names read back");
  const PointsModelInfo seg = read_points_model_info(g_seg_model + "/pointnet.json");
  check(seg.cfg.task == nn::PointNetTask::Seg && seg.cfg.classes == 4 && seg.cfg.points == 256 && seg.cfg.seg_head == std::vector<int>({64, 32, 16}), "pointnet.json (segmentation): seg head widths read back");

  // the torch-pointcloud hub config.json of pointnet.modelnet40.jiawei-ren
  const std::string hub = g_root + "/hub_config.json";
  put(hub, R"({"task": "classification", "hparams": {"in_channels": 0, "num_classes": 40, "mlp1_channels": [64], "mlp2_channels": [128, 1024],
    "tnet_mlp1_dims": [64, 128, 1024], "tnet_mlp2_dims": [512, 256], "head_channels": [512, 256], "act_first": false},
    "classes": ["airplane", "bathtub", "bed"]})");
  const PointsModelInfo h = read_points_model_info(hub);
  check(h.cfg.task == nn::PointNetTask::Cls && h.cfg.classes == 40 && h.cfg.mlp1 == std::vector<int>({64}) && h.cfg.mlp2 == std::vector<int>({128, 1024}) && h.cfg.tnet_local == std::vector<int>({64, 128, 1024}) &&
        h.cfg.tnet_global == std::vector<int>({512, 256}) && h.cfg.head == std::vector<int>({512, 256}) && h.class_names.size() == 3 && h.class_names[2] == "bed", "hub config.json: hparams widths, 40 classes, class names");
  put(hub, R"({"task": "classification", "hparams": {"in_channels": 3, "num_classes": 13}})");
  check(says(err_of([&] { read_points_model_info(hub); }), "extra input channels"), "hub config.json with in_channels 3 (colour / height): refused with the reason");
  put(hub, R"({"task": "classification", "hparams": {"num_classes": 13, "act_first": true}})");
  check(says(err_of([&] { read_points_model_info(hub); }), "act_first"), "hub config.json with act_first: refused");
  put(hub, R"({"task": "detection", "hparams": {}})");
  check(says(err_of([&] { read_points_model_info(hub); }), "not classification or segmentation"), "hub config.json of another task: refused");
  put(hub, R"({"task": "segmentation", "hparams": {"num_classes": 50, "seg_head_dims": [256, 128]}})");
  const PointsModelInfo hs = read_points_model_info(hub);
  check(hs.cfg.task == nn::PointNetTask::Seg && hs.cfg.classes == 50 && hs.cfg.seg_head == std::vector<int>({256, 128}), "hub config.json (segmentation): seg head widths");
  put(hub, R"({"hparams": {"num_classes": 40, "mlp2_channels": [128, 99999]}})");
  check(says(err_of([&] { read_points_model_info(hub); }), "mlp2_channels"), "config: a width outside 1..16384 is an error naming the key");
  put(hub, "[1, 2, 3]");
  check(says(err_of([&] { read_points_model_info(hub); }), "JSON object"), "config: not an object -> error");
  put(hub, R"({"format": "aic-pointnet-1", "task": "cls", "points": 100})");
  check(says(err_of([&] { read_points_model_info(hub); }), "classes"), "config: missing \"classes\" -> error");
  check(!err_of([&] { read_points_model_info(g_root + "/no_such_config.json"); }).empty(), "config: a missing file is an error");

  // fuzz the config reader: byte flips, truncations, inserted garbage; only std::runtime_error may leave
  const std::string text = slurp(g_cls_model + "/pointnet.json");
  io::Rng rng(12345);
  int rejected = 0, accepted = 0, escaped = 0;
  for (int i = 0; i < 1500; ++i) {
    std::string m = text;
    const int kind = static_cast<int>(rng.below(4));
    if (kind == 0) m[rng.below(m.size())] = static_cast<char>(rng.below(256));
    else if (kind == 1) m.resize(rng.below(m.size()));
    else if (kind == 2) m.insert(rng.below(m.size()), std::string(1 + rng.below(6), "0123456789[]{}\":,-eE."[rng.below(20)]));
    else { for (int k = 0; k < 4; ++k) m[rng.below(m.size())] = "0123456789[]{}\":,"[rng.below(16)]; }
    put(g_root + "/fuzz.json", m);
    try {
      const PointsModelInfo info = read_points_model_info(g_root + "/fuzz.json");
      (void)info;
      ++accepted;
    } catch (const std::runtime_error&) {
      ++rejected;
    } catch (...) {
      ++escaped;
    }
  }
  check(escaped == 0 && rejected > 100, "config fuzz: 1500 damaged pointnet.json files: " + std::to_string(rejected) + " rejected with std::runtime_error, " + std::to_string(accepted) + " still valid, " + std::to_string(escaped) + " other exceptions");
}

// ---- bad specs ---------------------------------------------------------------------------------------------------------------------------
static void test_bad_specs() {
  Control ctl;
  auto bad = [&](const char* what, const char* needle, const std::function<void(PointsSpec&)>& mutate) {
    PointsSpec s = base_spec("cls", g_root + "/bad_out");
    s.points = 64; s.batch = 8; s.steps = 2; s.synth_per_class = 4;
    mutate(s);
    const std::string e = err_of([&] { train_points_cpu(s, nullptr, ctl); });
    check(says(e, needle), std::string(what) + " -> \"" + e.substr(0, 90) + "\"");
  };
  bad("task foo", "task must be", [](PointsSpec& s) { s.task = "foo"; });
  bad("batch 1", "batch must", [](PointsSpec& s) { s.batch = 1; });
  bad("points 8", "points must", [](PointsSpec& s) { s.points = 8; });
  bad("optimizer rmsprop", "optimizer", [](PointsSpec& s) { s.optimizer = "rmsprop"; });
  bad("lr 0", "lr must", [](PointsSpec& s) { s.lr = 0; });
  bad("lr NaN", "lr must", [](PointsSpec& s) { s.lr = std::nan(""); });
  bad("momentum 1", "momentum", [](PointsSpec& s) { s.momentum = 1.0; });
  bad("negative weight decay", "weight_decay", [](PointsSpec& s) { s.weight_decay = -1; });
  bad("size huge", "size must be", [](PointsSpec& s) { s.size = "huge"; });
  bad("resample foo", "resample", [](PointsSpec& s) { s.resample = "foo"; });
  bad("negative steps", "negative", [](PointsSpec& s) { s.steps = -1; });
  bad("reset_head without init", "reset_head needs init", [](PointsSpec& s) { s.reset_head = true; });
  bad("empty data", "data is required", [](PointsSpec& s) { s.data = ""; });
  bad("missing folder", "no such file", [](PointsSpec& s) { s.data = "/nonexistent/clouds"; });
  bad("one synthetic cloud per class", "[2, 100000]", [](PointsSpec& s) { s.synth_per_class = 1; });
  bad("warm-up 1", "warmup", [](PointsSpec& s) { s.warmup = 1.0; });
  bad("unwritable output folder", "cannot write", [](PointsSpec& s) { s.out_dir = "/proc/aic_no_such_dir/out"; });
  bad("segmentation on a classification folder", "points_label", [&](PointsSpec& s) { s.task = "seg"; s.data = g_root + "/pred_data"; });
  bad("classification on a segmentation folder", "no class sub-folders", [&](PointsSpec& s) {
    const std::string d = g_root + "/segonly";
    write_synthetic_points(d, true, 2, 64, 1, "xyz", "column");  // loose x y z label files, no class sub-folders
    s.data = d;
  });
  bad("an empty folder", "no class sub-folders", [&](PointsSpec& s) { s.data = fresh("empty_dir"); });
}

int main() {
  g_root = (fs::temp_directory_path() / ("aic_points_train_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  const auto t0 = std::chrono::steady_clock::now();
  try {
    test_cls_training();
    test_seg_training();
    test_predict();
    test_cancel();
    test_determinism();
    test_finetune();
    test_configs();
    test_bad_specs();
  } catch (const std::exception& e) {
    std::printf("FAIL unexpected exception: %s\n", e.what());
    ++g_failures;
  }
  std::printf("total %.1fs\n", secs_since(t0));
  std::error_code ec;
  fs::remove_all(g_root, ec);
  if (g_failures) { std::printf("%d FAILED\n", g_failures); return 1; }
  std::printf("all passed\n");
  return 0;
}
