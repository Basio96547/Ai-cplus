// aic:gpu
// The PointNet command line (engine/points_cli.cpp): make-synthetic-points, train-points, predict-points called the way
// tools/aic_lora.cpp calls them (a map of --name value pairs). Option wiring (every option reaches the engine), strict parsing
// (unknown names, non-numbers, out-of-range values, bad rename / class-name files are readable errors), exit codes, the CPU and the
// OpenCL backend, and Ctrl-C (a real SIGINT sent to the process) stopping a run cleanly with exit code 130 and nothing saved.
// Needs an OpenCL device for the --backend gpu cases; exits 2 without one.
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>
#include <unistd.h>

#include "engine/points_cli.h"
#include "engine/points_train.h"

using namespace aic;
using namespace aic::engine;
namespace fs = std::filesystem;
using Kv = std::map<std::string, std::string>;

static int g_failures = 0;
static void check(bool ok, const std::string& msg) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg.c_str());
  if (!ok) ++g_failures;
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
static size_t count_files(const std::string& dir) {
  size_t n = 0;
  std::error_code ec;
  for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) n += it->is_regular_file();
  return n;
}
// the exit code, or -1000 with the error message in `msg` when the command throws
static int run(const char* mode, const Kv& kv, std::string& msg) {
  msg.clear();
  try { return points_cli(mode, kv); } catch (const std::runtime_error& e) { msg = e.what(); return -1000; } catch (...) { msg = "<other>"; return -1001; }
}
static std::string err(const char* mode, const Kv& kv) {
  std::string m;
  const int code = run(mode, kv, m);
  return code <= -1000 ? m : "<no error, exit code " + std::to_string(code) + ">";
}

static void test_make_synthetic() {
  std::string m;
  const std::string c = g_root + "/mk_cls";
  check(run("make-synthetic-points", {{"out", c}, {"per-class", "4"}, {"points", "64"}}, m) == 0 && count_files(c) == 20, "make-synthetic-points: classification, 4 per shape -> 20 files");
  const std::string s = g_root + "/mk_seg";
  check(run("make-synthetic-points", {{"out", s}, {"task", "seg"}, {"per-class", "2"}, {"points", "64"}, {"format", "ply"}, {"noise", "0.02"}, {"seed", "5"}}, m) == 0 && count_files(s + "/points") == 10 && count_files(s + "/points_label") == 10,
        "make-synthetic-points: segmentation shapenet layout, 10 objects, points/ + points_label/");
  const std::string col = g_root + "/mk_col";
  check(run("make-synthetic-points", {{"out", col}, {"task", "seg"}, {"per-class", "2"}, {"points", "64"}, {"layout", "column"}}, m) == 0 && count_files(col) == 10, "make-synthetic-points: segmentation column layout, 10 files with a label column");
  const std::string npy = g_root + "/mk_npy";
  run("make-synthetic-points", {{"out", npy}, {"per-class", "2"}, {"points", "32"}, {"format", "npy"}}, m);
  bool all_npy = count_files(npy) == 10;
  for (const auto& e : fs::recursive_directory_iterator(npy)) if (e.is_regular_file()) all_npy = all_npy && e.path().extension() == ".npy";
  check(all_npy, "make-synthetic-points: --format npy writes only .npy");
  check(says(err("make-synthetic-points", {}), "--out is required"), "make-synthetic-points: --out is required");
  check(says(err("make-synthetic-points", {{"out", c}, {"task", "foo"}}), "--task must be"), "make-synthetic-points: bad --task");
  check(says(err("make-synthetic-points", {{"out", c}, {"per-class", "0"}}), "--per-class"), "make-synthetic-points: --per-class 0 is out of range");
  check(says(err("make-synthetic-points", {{"out", c}, {"format", "bmp"}}), "format must be"), "make-synthetic-points: unknown --format");
  check(says(err("make-synthetic-points", {{"out", c}, {"layout", "column"}}), "--layout applies"), "make-synthetic-points: --layout without --task seg is refused");
  check(says(err("make-synthetic-points", {{"out", c}, {"task", "seg"}, {"layout", "flat"}}), "layout must be"), "make-synthetic-points: unknown --layout");
  check(says(err("make-synthetic-points", {{"out", c}, {"pnts", "9"}}), "unknown option --pnts"), "make-synthetic-points: a misspelled option is an error, not ignored");
  check(says(err("make-synthetic-points", {{"out", c}, {"points", "lots"}}), "not a number"), "make-synthetic-points: --points lots -> not a number");
  check(says(err("bogus-mode", {}), "unknown points mode"), "points_cli: unknown mode");
  check(says(err("make-synthetic-points", {{"out", "/proc/aic_nope/x"}}), "/proc/aic_nope/x"), "make-synthetic-points: an unwritable folder is an error naming it");
}

static Kv small_train(const std::string& data, const std::string& out) {
  return {{"data", data}, {"out", out}, {"size", "tiny"}, {"points", "64"}, {"batch", "8"}, {"steps", "10"}, {"backend", "cpu"}, {"log", "5"}};
}

static void test_train() {
  std::string m;
  const std::string d = g_root + "/mk_cls";  // 20 files from test_make_synthetic
  const std::string out = fresh("tr_out");
  check(run("train-points", small_train(d, out), m) == 0 && fs::exists(out + "/model.safetensors") && fs::exists(out + "/pointnet.json"), "train-points: folder data, CPU backend: exit 0, model + pointnet.json saved");
  const PointsModelInfo base = read_points_model_info(out + "/pointnet.json");
  check(base.cfg.points == 64 && base.cfg.classes == 5 && base.cfg.task == nn::PointNetTask::Cls && base.class_names.size() == 5 && base.cfg.input_transform && base.cfg.feature_transform, "train-points: --points, classes, class names from the folders reach pointnet.json");

  // every option, with non-default values: they must all be accepted and the architecture options must show in the saved config
  const std::string out2 = fresh("tr_all");
  Kv all = small_train("synthetic", out2);
  all.insert({{"task", "cls"}, {"size", "small"}, {"optimizer", "sgd"}, {"lr", "0.01"}, {"wd", "0.0005"}, {"momentum", "0.8"}, {"seed", "3"}, {"input-transform", "0"}, {"feature-transform", "0"}, {"reg-weight", "0.01"},
              {"augment", "1"}, {"rotate", "90"}, {"jitter", "0.02"}, {"jitter-clip", "0.04"}, {"scale-min", "0.9"}, {"scale-max", "1.1"}, {"resample", "fps"}, {"mesh-points", "512"}, {"test-fraction", "0.25"},
              {"max-per-class", "5"}, {"max-clouds", "50"}, {"label-column", "0"}, {"label-offset", "0"}, {"classes", "0"}, {"per-class", "6"}, {"noise", "0.02"}, {"reset-head", "0"}, {"eval-every", "5"},
              {"warmup", "0.1"}, {"lr-final", "0.1"}, {"gpu-share", "0.5"}, {"slice-ms", "4"}});
  all["size"] = "small";
  const int code = run("train-points", all, m);
  const PointsModelInfo ai = read_points_model_info(out2 + "/pointnet.json");
  check(code == 0 && ai.cfg.mlp2 == std::vector<int>({64, 256}) && !ai.cfg.input_transform && !ai.cfg.feature_transform && ai.cfg.points == 64 && ai.cfg.classes == 5, "train-points: every option accepted (" + m + "); --size small / the two transform flags show in pointnet.json");
  const std::string out3 = fresh("tr_epochs");
  Kv ep = small_train("synthetic", out3);
  ep.erase("steps");
  ep["epochs"] = "1";
  ep["per-class"] = "6";
  check(run("train-points", ep, m) == 0, "train-points: --epochs instead of --steps");

  // segmentation: shapenet layout and column layout
  Kv seg = small_train(g_root + "/mk_seg", fresh("tr_seg"));
  seg["task"] = "seg";
  check(run("train-points", seg, m) == 0 && read_points_model_info(seg["out"] + "/pointnet.json").cfg.task == nn::PointNetTask::Seg, "train-points: segmentation on the points/ + points_label/ layout");
  Kv col = small_train(g_root + "/mk_col", fresh("tr_col"));
  col["task"] = "seg";
  col["label-column"] = "1";
  check(run("train-points", col, m) == 0, "train-points: segmentation on the column layout with --label-column 1");
  check(says(err("train-points", [&] { Kv k = col; k["label-column"] = "0"; k["out"] = fresh("tr_x"); return k; }()), "label_column"), "train-points: column files without --label-column: the error says what to pass");

  // fine-tuning through the command line, with a rename table and an unknown-width error
  Kv ft = small_train(d, fresh("tr_ft"));
  ft["init"] = out + "/model.safetensors";
  ft["reset-head"] = "1";
  check(run("train-points", ft, m) == 0, "train-points: --init + --reset-head fine-tunes from a saved model");
  put(g_root + "/ren.tsv", "# checkpoint name -> ours\nx_fc1.weight\tfc1.weight\n\n");
  Kv rn = ft;
  rn["rename"] = g_root + "/ren.tsv";
  rn["out"] = fresh("tr_ren");
  check(run("train-points", rn, m) == 0, "train-points: --rename reads a table (comments and blank lines allowed)");
  put(g_root + "/ren_bad.tsv", "good\tname\nonlyonecolumn\n");
  rn["rename"] = g_root + "/ren_bad.tsv";
  check(says(err("train-points", rn), "ren_bad.tsv:2"), "train-points: a bad rename line names the file and the line number");
  put(g_root + "/ren_dup.tsv", "a\tb\na\tc\n");
  rn["rename"] = g_root + "/ren_dup.tsv";
  check(says(err("train-points", rn), "renamed twice"), "train-points: a tensor renamed twice is an error");
  rn["rename"] = g_root + "/missing.tsv";
  check(says(err("train-points", rn), "cannot open"), "train-points: a missing rename file is an error");

  // strict parsing
  const Kv ok = small_train(d, g_root + "/tr_err");
  auto with = [&](const char* k, const std::string& v) { Kv x = ok; x[k] = v; return x; };
  check(says(err("train-points", with("stpes", "5")), "unknown option --stpes"), "train-points: misspelled option");
  check(says(err("train-points", with("steps", "abc")), "--steps: \"abc\" is not a number"), "train-points: --steps abc");
  check(says(err("train-points", with("steps", "2.5")), "whole number"), "train-points: --steps 2.5");
  check(says(err("train-points", with("batch", "-3")), "--batch must be in"), "train-points: --batch -3");
  check(says(err("train-points", with("augment", "maybe")), "not 0 / 1"), "train-points: --augment maybe");
  check(says(err("train-points", with("lr", "nan")), "not a number"), "train-points: --lr nan");
  check(says(err("train-points", with("lr", "-1")), "lr must"), "train-points: --lr -1 (the engine's check)");
  check(says(err("train-points", with("scale-min", "2")), "scale-min"), "train-points: --scale-min above --scale-max");
  check(says(err("train-points", with("backend", "tpu")), "--backend must be"), "train-points: unknown --backend");
  check(says(err("train-points", with("gpu-share", "5")), "--gpu-share must be"), "train-points: --gpu-share 5");
  check(says(err("train-points", with("task", "detect")), "task must be"), "train-points: unknown --task");
  check(says(err("train-points", with("size", "huge")), "size must be"), "train-points: unknown --size");
  check(says(err("train-points", with("optimizer", "lion")), "optimizer"), "train-points: unknown --optimizer");
  check(says(err("train-points", with("task", "seg")), "points_label"), "train-points: segmentation on a classification folder");
  check(says(err("train-points", with("reset-head", "1")), "reset_head needs init"), "train-points: --reset-head without --init");
  check(says(err("train-points", with("data", "/nonexistent/clouds")), "no such file"), "train-points: missing data folder");
  Kv nodata = ok;
  nodata.erase("data");
  check(says(err("train-points", nodata), "--data is required"), "train-points: --data is required");
  check(says(err("train-points", with("init", g_root + "/none.safetensors")), "none.safetensors"), "train-points: a missing checkpoint names the file");
}

static void test_predict() {
  std::string m;
  const std::string model = g_root + "/tr_out";
  const std::string data = g_root + "/mk_cls";
  check(run("predict-points", {{"model", model}, {"input", data + "/cone"}, {"top", "2"}, {"backend", "cpu"}}, m) == 0, "predict-points: model folder + a class folder, CPU backend: exit 0");
  check(run("predict-points", {{"model", model}, {"input", data + "/cone/cone_0001.xyz," + data + "/cube/cube_0002.npy"}, {"batch", "1"}, {"resample", "fps"}, {"seed", "4"}, {"mesh-points", "128"}}, m) == 0, "predict-points: a comma list of files, default backend (auto)");
  put(g_root + "/names.txt", "alpha\nbeta\n\ngamma\ndelta\nepsilon\n");
  check(run("predict-points", {{"model", model}, {"input", data + "/cone"}, {"class-names", g_root + "/names.txt"}, {"backend", "cpu"}}, m) == 0, "predict-points: --class-names file");
  put(g_root + "/names_empty.txt", "\n\n");
  check(says(err("predict-points", {{"model", model}, {"input", data + "/cone"}, {"class-names", g_root + "/names_empty.txt"}}), "no class names"), "predict-points: an empty class-name file is an error");
  check(run("predict-points", {{"weights", model + "/model.safetensors"}, {"config", model + "/pointnet.json"}, {"inspect", "1"}}, m) == 0, "predict-points: --inspect 1 lists a checkpoint without any input");
  check(run("predict-points", {{"weights", model + "/model.safetensors"}, {"task", "cls"}, {"classes", "5"}, {"size", "tiny"}, {"points", "64"}, {"input", data + "/cube"}, {"backend", "cpu"}}, m) == 0, "predict-points: a bare checkpoint described by --task / --classes / --size / --points");
  const std::string segout = g_root + "/pr_seg";
  check(run("predict-points", {{"model", g_root + "/tr_seg"}, {"input", g_root + "/mk_seg/points"}, {"out", segout}, {"backend", "cpu"}}, m) == 0 && count_files(segout) == 10, "predict-points: segmentation writes one .seg per cloud");
  check(run("predict-points", {{"model", g_root + "/tr_col"}, {"input", g_root + "/mk_col"}, {"label-column", "1"}, {"backend", "cpu"}}, m) == 0, "predict-points: segmentation with --label-column reports the accuracy");
  check(says(err("predict-points", {{"input", data}}), "--model DIR"), "predict-points: neither --model nor --weights");
  check(says(err("predict-points", {{"model", model}}), "--input"), "predict-points: --input is required");
  check(says(err("predict-points", {{"model", model}, {"input", data}, {"top", "0"}}), "--top must be"), "predict-points: --top 0");
  check(says(err("predict-points", {{"model", model}, {"input", data}, {"resample", "grid"}}), "--resample"), "predict-points: unknown --resample");
  check(says(err("predict-points", {{"model", model}, {"input", data}, {"task", "x"}}), "--task must be"), "predict-points: unknown --task");
  check(says(err("predict-points", {{"model", model}, {"input", "/nonexistent/a.xyz"}}), "a.xyz"), "predict-points: a missing input names the file");
  check(says(err("predict-points", {{"model", g_root + "/nomodel"}, {"input", data}}), "pointnet.json"), "predict-points: a folder without pointnet.json");
  check(says(err("predict-points", {{"model", model}, {"input", data}, {"modl", "x"}}), "unknown option --modl"), "predict-points: misspelled option");
}

static void test_backends() {
  std::string m;
  Kv k = small_train(g_root + "/mk_cls", fresh("be_gpu"));
  k["backend"] = "gpu";
  check(run("train-points", k, m) == 0 && fs::exists(k["out"] + "/model.safetensors"), "train-points --backend gpu: trains on the OpenCL device");
  k["backend"] = "auto";
  k["out"] = fresh("be_auto");
  check(run("train-points", k, m) == 0, "train-points --backend auto: uses the device when there is one");
  check(run("predict-points", {{"model", k["out"]}, {"input", g_root + "/mk_cls/cube"}, {"backend", "gpu"}}, m) == 0, "predict-points --backend gpu");
}

static void test_sigint() {
  // a long run on the CPU backend; a real SIGINT from another thread must stop it at the next step: exit code 130, nothing saved
  const std::string out = fresh("sigint_out");
  Kv k = small_train("synthetic", out);
  k["steps"] = "1000000";
  k["per-class"] = "4";
  k["points"] = "64";
  std::signal(SIGINT, SIG_IGN);  // a stray early signal must not kill the test process (the command installs and restores its own handler)
  std::thread killer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(2500));  // long after the command has installed its handler and started stepping
    kill(getpid(), SIGINT);
  });
  const auto t0 = std::chrono::steady_clock::now();
  std::string m;
  const int code = run("train-points", k, m);
  killer.join();
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  check(code == 130 && secs < 60, "SIGINT: train-points stops with exit code 130 (after " + std::to_string(secs) + " s of a 1000000-step run)");
  check(!fs::exists(out + "/model.safetensors"), "SIGINT: nothing is saved");
  std::string m2;
  check(run("train-points", small_train("synthetic", fresh("after_sigint")), m2) == 0, "SIGINT: the next command in the same process runs normally (no sticky cancel)");
}

int main() {
  g_root = (fs::temp_directory_path() / ("aic_points_cli_" + std::to_string(getpid()))).string();
  fs::create_directories(g_root);
  try {
    // the backend tests need a device: probe it first and exit 2 without one, like the other GPU tests
    try { open_session(1.0, 6.0); } catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
    test_make_synthetic();
    test_train();
    test_predict();
    test_backends();
    test_sigint();
  } catch (const std::exception& e) {
    std::printf("FAIL exception: %s\n", e.what());
    ++g_failures;
  }
  std::error_code ec;
  fs::remove_all(g_root, ec);
  std::printf(g_failures ? "\n%d FAILED\n" : "\nall passed\n", g_failures);
  return g_failures ? 1 : 0;
}
