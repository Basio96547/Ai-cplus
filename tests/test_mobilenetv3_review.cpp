// MobileNetV3 image classifier: regression tests for the findings of the independent review (CPU executor).
//
//   1. config.json `num_features` is the trunk width in current timm files (960 / 576), not the conv_head width: the head width comes
//      from the checkpoint (real timm 1.0.31 config files, full-size Large / Small models, a width-reduced timm model whose config
//      carries the trunk width).
//   2. torchvision-named checkpoints run with BatchNorm eps 1e-3: end to end against torchvision (float64), and a fine-tuned
//      torchvision model is saved as plain timm (running variances absorb the epsilon difference).
//   3. scripts/mobilenetv3_phone.sh stops with the exit code of a failed imgcls-train (a stand-in command plays the classifier).
//   4. imgcls-train refuses an output folder that is the model folder (or the base model of an earlier output folder).
//   5. preprocessing equals timm's / torchvision's pipeline: centre-crop offsets of odd sizes, full JPEG decode (fast_jpeg is the
//      documented opt-in approximation), against the real timm / torchvision / Pillow pipelines (tests/data/mobilenetv3_review,
//      scripts/make_mobilenetv3_review_fixture.py).
//   6. the default image cache leaves the process well under 1.5 GB.
//   7. a head given on its own (--head DIR / head.safetensors) brings its class names.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>

#include <sys/wait.h>
#include <unistd.h>

#include "tests/mobilenetv3_review.h"

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
  if (!ok) ++g_fail;
}

static std::vector<eng::ImgPrediction> predict(const std::string& model, const std::vector<std::string>& files, const std::string& head = "", bool fast_jpeg = false, int batch = 1) {
  return predict_with(eng::cpu_img_exec_factory(), model, files, head, fast_jpeg, batch);
}
static double worst_vs_reference(const Review& rv, const std::string& model, const char* key, const std::vector<std::string>& names, bool fast_jpeg, std::string* worst_name = nullptr) {
  return worst_vs_reference(eng::cpu_img_exec_factory(), rv, model, key, names, fast_jpeg, worst_name);
}

// ---- 1. the head width comes from the checkpoint ----------------------------------------------------------------------------
// A random-init full-size model folder (1000 classes) with the given config.json text.
static std::string write_full_model(const Work& w, const std::string& name, const std::string& arch, const std::string& config_json, uint64_t seed) {
  const std::string d = w.dir(name);
  fs::create_directories(d);
  MobileNetV3Config c;
  c.arch = arch;
  const MobileNetV3Model m = build_mobilenetv3(c);
  std::map<int, Tensor> t;
  init_mobilenetv3_random(m, [&](int id, const Tensor& x) { t[id] = x; }, seed);
  save_mobilenetv3(d + "/model.safetensors", m, [&](int id) { return t.at(id); }, true);
  spit(d + "/config.json", config_json);
  return d;
}

static void test_head_width(const Work& w, const Review& rv) {
  std::cout << "[config.json num_features is not the conv_head width]\n";
  const fs::path hubs = find_data("mobilenetv3/hub_configs");
  struct Cfg { const char* file; const char* arch; int trunk, head; double crop_pct; float mean0; int resize; };
  for (const Cfg& c : {Cfg{"large_100_ra4_e3600_r224_in1k", "large", 960, 1280, 0.95, 0.5f, 235}, Cfg{"small_100_lamb_in1k_timm1031", "small", 576, 1024, 0.875, 0.485f, 256}}) {
    const std::string cfg_text = slurp((hubs / (std::string(c.file) + ".json")).string());
    check(cfg_text.find("\"num_features\": " + std::to_string(c.trunk)) != std::string::npos, std::string(c.file) + ": the file says num_features " + std::to_string(c.trunk) + " (timm 1.0.31's save_config_for_hf: the trunk width)");
    const std::string d = w.dir(std::string("cfg_") + c.file);
    fs::create_directories(d);
    spit(d + "/config.json", cfg_text);
    const MobileNetV3Config cfg = read_mobilenetv3_config(d);
    MobileNetV3Config bc = cfg;
    bc.batch = 1;
    const MobileNetV3Model m = build_mobilenetv3(bc);
    check(m.last_channels == c.trunk && m.g.node(m.head_w).shape == std::vector<int64_t>({1000, c.head}), std::string(c.file) + ": config alone builds the real graph (trunk " + std::to_string(m.last_channels) + ", classifier [1000, " + std::to_string(c.head) + "])");
    const eng::ImgPrep p = eng::read_img_prep(d, 0);
    check(p.size == 224 && p.resize == c.resize && std::fabs(p.mean[0] - c.mean0) < 1e-6 && (c.crop_pct != 0.95 || p.stdv[0] == 0.5f), std::string(c.file) + ": preprocessing 224, resize " + std::to_string(p.resize) + " (crop_pct " + num(c.crop_pct) + ")");
    // the full-size model with that config: predicts
    const std::string full = write_full_model(w, std::string("full_") + c.file, c.arch, cfg_text, 5);
    const auto r = predict(full, {rv.photo("png_97x97.png")});
    double sum = 0;
    for (const auto& s : r.empty() ? std::vector<eng::ClassScore>() : r[0].top) sum += s.probability;
    check(r.size() == 1 && r[0].error.empty() && r[0].top.size() == kClasses && sum > 0.0 && sum <= 1.0 + 1e-9, std::string(c.file) + ": a full-size model folder with this config.json loads and classifies" + (r.size() && !r[0].error.empty() ? " (" + r[0].error + ")" : ""));
  }
  {  // an old-style value that is no trunk width is still a usable hint for config-only readers; the weights win when there are any
    const std::string d = w.dir("cfg_hint");
    fs::create_directories(d);
    spit(d + "/config.json", "{\"architecture\":\"mobilenetv3_large_100\",\"num_classes\":1000,\"num_features\":1280}");
    check(read_mobilenetv3_config(d).head_features == 1280, "an old-style config (num_features 1280) still gives head_features 1280");
    spit(d + "/config.json", "{\"architecture\":\"mobilenetv3_large_100\",\"num_classes\":1000,\"num_features\":-4}");
    check(!error_of([&] { read_mobilenetv3_config(d); }).empty(), "an implausible num_features is refused");
  }
  {  // the width-reduced timm model of the fixture: config says 144 (trunk), the checkpoint says 32
    const std::string model = (rv.dir / "timm_e2e").string();
    io::SafetensorsFile f(model + "/model.safetensors");
    MobileNetV3Config c = read_mobilenetv3_config(model);
    check(c.head_features == 0, "reduced timm model: config num_features 144 is this model's trunk width, so it says nothing about the head (head_features " + std::to_string(c.head_features) + ")");
    adapt_config_to_checkpoint(c, f);
    check(c.head_features == 32 && c.bn_eps == kTimmBnEps && !is_torchvision_checkpoint(f), "adapt_config_to_checkpoint: conv_head width 32 and timm's eps from the file");
    const io::SafetensorsFile tv((rv.dir / "tv_e2e/model.safetensors").string());
    MobileNetV3Config t = read_mobilenetv3_config((rv.dir / "tv_e2e").string());
    t.head_features = 7;  // whatever a config claims
    adapt_config_to_checkpoint(t, tv);
    check(is_torchvision_checkpoint(tv) && t.head_features == 32 && t.bn_eps == kTorchvisionBnEps, "adapt_config_to_checkpoint on a torchvision file: classifier.0 width 32 and eps 1e-3");
  }
  {  // training reads the same config.json: head-only and full fine-tuning of the fixture model (config says 144, the head is 32)
    const std::string model = (rv.dir / "timm_e2e").string(), tsv = write_review_tsv(w, rv, "timm_train_data");
    eng::Control ctl;
    for (eng::TrainMode mode : {eng::TrainMode::HeadOnly, eng::TrainMode::Full}) {
      const bool full = mode == eng::TrainMode::Full;
      eng::ImgClsSpec s = base_spec(model, tsv, w.dir(full ? "timm_full" : "timm_head"));
      s.mode = mode; s.steps = full ? 1 : 5; s.batch = 4; s.holdout = 0; s.lr = 1e-9; s.augment = false;
      Logs lg;
      const std::string msg = error_of([&] { eng::train_image_classifier(eng::cpu_img_exec_factory(), s, lg.sink(), ctl); });
      const MobileNetV3Config oc = fs::exists(s.out_dir + "/config.json") ? read_mobilenetv3_config(s.out_dir) : MobileNetV3Config();
      check(msg.empty() && oc.num_classes == 2 && oc.head_features == 32, std::string(full ? "full" : "head-only") + " fine-tuning of a model whose config.json says num_features 144 runs" + (msg.empty() ? "; the output config.json records the real head width " + std::to_string(oc.head_features) : ": " + msg));
    }
  }
  {  // a head that really has the wrong width says so (not "a different number of classes")
    const std::string src = (rv.dir / "timm_e2e").string(), d = w.dir("wrong_head");
    fs::create_directories(d);
    fs::copy_file(src + "/config.json", d + "/config.json");
    io::SafetensorsFile f(src + "/model.safetensors");
    std::vector<std::pair<std::string, Tensor>> ts;
    for (const auto& [name, info] : f.tensors()) {
      if (info.dtype == "I64") continue;  // num_batches_tracked bookkeeping
      ts.emplace_back(name, name == "classifier.weight" ? Tensor({kClasses, 40}, 0.01f) : f.load(name));
    }
    io::write_safetensors(d + "/model.safetensors", ts);
    const std::string msg = error_of([&] { predict(d, {rv.photo("png_97x97.png")}); });
    check(msg.find("input features") != std::string::npos && msg.find("different number of classes") == std::string::npos, "classifier with the right classes but the wrong feature width: " + msg);
  }
}

// ---- 2 + 5. end to end against timm / torchvision ---------------------------------------------------------------------------
static void test_timm_pipeline(const Review& rv) {
  std::cout << "[timm: photo file -> probabilities equals timm's own transform + float64 model]\n";
  const std::string model = (rv.dir / "timm_e2e").string();
  std::string worst_at;
  const double d = worst_vs_reference(rv, model, "timm_e2e", rv.photos, false, &worst_at);
  check(d < 1e-4, "9 photos (PNG with odd crop offsets, JPEG 4:2:0): worst probability difference to timm " + num(d) + (d < 1e-4 ? "" : " at " + worst_at) + " (limit 1e-4)");
  // the check is only worth something when the old pipeline would have failed it
  double min_off = 1e9, min_jpg = 1e9;
  for (const char* n : {"png_300x200.png", "png_200x300.png", "png_251x170.png", "png_131x187.png"}) min_off = std::min(min_off, rv.margin(n, "two_stage_crop"));
  for (const char* n : {"jpg_640x480.jpg", "jpg_500x700.jpg"}) min_jpg = std::min(min_jpg, rv.margin(n, "reduced_jpeg"));
  check(min_off > 5e-2, "fixture discriminates: the two-stage crop the engine used to take is " + num(min_off) + " or more away from timm on the odd-offset photos");
  check(min_jpg > 3e-2, "fixture discriminates: a reduced-size JPEG decode is " + num(min_jpg) + " or more away from timm on the big JPEGs");
  // batching / order do not matter
  const auto all = predict(model, [&] { std::vector<std::string> f; for (const auto& n : rv.photos) f.push_back(rv.photo(n)); return f; }(), "", false, 4);
  double db = 0;
  for (size_t i = 0; i < rv.photos.size(); ++i) db = std::max(db, max_diff(prob_vector(all[i]), rv.want("timm_e2e", rv.photos[i])));
  check(all.size() == rv.photos.size() && db < 1e-4, "the same photos in batches of 4: worst difference " + num(db));
  // fast_jpeg: the documented approximation, equal to Pillow's draft() decode, and visibly not the exact decode
  const std::vector<std::string> big = {"jpg_640x480.jpg", "jpg_500x700.jpg"};
  const double df = worst_vs_reference(rv, model, "timm_e2e_fast_jpeg", big, true);
  check(df < 2e-3, "fast_jpeg on the big JPEGs equals Pillow's reduced-size decode pipeline (worst difference " + num(df) + ")");
  const double dx = worst_vs_reference(rv, model, "timm_e2e", big, true);
  check(dx > 1e-2 && dx < 0.5, "fast_jpeg is an approximation of timm (" + num(dx) + " away): off by default");
  const double dn = worst_vs_reference(rv, model, "timm_e2e", {"png_300x200.png", "png_97x97.png"}, true);
  check(dn < 1e-4, "fast_jpeg changes nothing for PNG photos (" + num(dn) + ")");
}

static void test_torchvision_pipeline(const Work& w, const Review& rv) {
  std::cout << "[torchvision-named checkpoint: BatchNorm eps 1e-3 end to end]\n";
  const std::string model = (rv.dir / "tv_e2e").string();
  std::string worst_at;
  const double d = worst_vs_reference(rv, model, "tv_e2e", rv.photos, false, &worst_at);
  check(d < 1e-4, "9 photos through the pipeline equal torchvision's float64 model: worst probability difference " + num(d) + (d < 1e-4 ? "" : " at " + worst_at));
  double min_eps = 1e9;
  for (const auto& n : rv.photos) min_eps = std::min(min_eps, rv.margin(n, "tv_eps_1e-5"));
  check(min_eps > 0.1, "fixture discriminates: running these weights with eps 1e-5 moves the probabilities by " + num(min_eps) + " or more");
  {  // the head width is the file's, not the config's
    const std::string d2 = w.dir("tv_wrong_cfg");
    fs::create_directories(d2);
    fs::copy_file(model + "/model.safetensors", d2 + "/model.safetensors");
    std::string cfg = slurp(model + "/config.json");
    const size_t at = cfg.find("\"num_features\": 32");
    cfg.replace(at, 18, "\"num_features\": 999");
    spit(d2 + "/config.json", cfg);
    check(worst_vs_reference(rv, d2, "tv_e2e", {"png_131x187.png"}, false) < 1e-4, "a config.json with a wrong num_features does not matter");
  }

  // Full fine-tuning from the torchvision weights, learning rate ~0: the saved folder is plain timm and computes the same function.
  const std::string tsv = write_review_tsv(w, rv, "tvdata");
  eng::ImgClsSpec s = base_spec(model, tsv, w.dir("tv_full"));
  s.mode = eng::TrainMode::Full; s.steps = 1; s.batch = 4; s.lr = 1e-9; s.holdout = 0; s.augment = false;
  eng::Control ctl;
  Logs lg;
  eng::train_image_classifier(eng::cpu_img_exec_factory(), s, lg.sink(), ctl);
  const io::SafetensorsFile saved(w.dir("tv_full") + "/model.safetensors"), orig(model + "/model.safetensors");
  check(saved.has("conv_stem.weight") && !is_torchvision_checkpoint(saved), "the fine-tuned model is saved with timm names");
  check(saved.has("bn1.running_var") && orig.has("features.0.1.running_var"), "both files carry the stem BatchNorm statistics");
  const Tensor vs = saved.load("bn1.running_var"), vo = orig.load("features.0.1.running_var");
  double shift_err = 0;
  for (size_t i = 0; i < vs.numel(); ++i) shift_err = std::max(shift_err, std::fabs(static_cast<double>(vs[i]) - vo[i] - (kTorchvisionBnEps - kTimmBnEps)));
  check(shift_err < 1e-6, "running variances are the torchvision ones + (1e-3 - 1e-5): the same function under timm's epsilon (error " + num(shift_err) + ")");
  const std::vector<std::string> files = {rv.photo("png_131x187.png"), rv.photo("jpg_500x700.jpg"), rv.photo("png_300x200.png")};
  const auto a = predict(w.dir("tv_full"), files);                              // timm folder, eps 1e-5, shifted variances
  const auto b = predict(model, files, w.dir("tv_full") + "/head.safetensors");  // torchvision weights, eps 1e-3, the trained head
  double dm = 0;
  for (size_t i = 0; i < files.size(); ++i) dm = std::max(dm, map_diff(prob_map(a[i]), prob_map(b[i])));
  check(a.size() == 3 && b.size() == 3 && dm < 1e-4, "predict(saved timm folder) == predict(torchvision base + the trained head): worst difference " + num(dm));
  const auto c = predict(w.dir("tv_full"), files);
  check(map_diff(prob_map(a[0]), prob_map(c[0])) == 0.0, "prediction from the saved folder is deterministic");
}

// ---- 5. crop geometry --------------------------------------------------------------------------------------------------------
static void test_crop_geometry() {
  std::cout << "[centre crop of the cached square = torchvision's CenterCrop of the resized photo]\n";
  size_t cases = 0, bad_sum = 0, bad_range = 0, bad_rule = 0, old_wrong = 0;
  for (int size = 32; size <= 320; size += (size < 64 ? 1 : 17))
    for (int resize : {size, size + 1, size + 2, size + 5, size + 6, static_cast<int>(size / 0.875), static_cast<int>(size / 0.95), size * 2})
      for (int dim = resize; dim <= resize + 130; ++dim) {
        ++cases;
        const int win = eng::square_window_offset(dim, resize, size), second = eng::centre_crop_offset(resize, size), tv = eng::centre_crop_offset(dim, size);
        bad_sum += win + second != tv;
        bad_range += win < 0 || win > dim - resize;
        // the two-stage crop the engine had: both crops rounded on their own
        old_wrong += eng::centre_crop_offset(dim, resize) + second != tv;
        // the rule itself, against io::center_crop on a ramp (pixel value = column): dim <= 255 only
        if (dim <= 255 && size <= 200) {
          io::Image ramp;
          ramp.width = dim; ramp.height = 1; ramp.channels = 3;
          ramp.pixels.resize(static_cast<size_t>(dim) * 3);
          for (int x = 0; x < dim; ++x) for (int c = 0; c < 3; ++c) ramp.pixels[static_cast<size_t>(x) * 3 + c] = static_cast<uint8_t>(x);
          bad_rule += io::center_crop(ramp, size, 1).pixels[0] != tv;
        }
      }
  check(bad_sum == 0 && bad_range == 0, std::to_string(cases) + " (size, resize, long side) combinations: window offset + second crop = torchvision's single offset, window inside the resized photo");
  check(bad_rule == 0, "centre_crop_offset is io::center_crop's (torchvision's) round-half-even rule");
  check(old_wrong > cases / 10, "the previous two-stage crop disagreed with torchvision in " + std::to_string(old_wrong) + " of those cases (so the check above is not vacuous)");
}

// ---- 3. phone script exit codes -------------------------------------------------------------------------------------------------
static int run_script(const Work& w, const std::string& stub_dir, const std::string& env, const std::string& model, const std::string& data, std::string* out) {
  const std::string log = w.dir("script.out");
  const std::string cmd = "TMPDIR=" + w.dir("script_tmp") + " DEVICE=cpu AIC=\"sh " + stub_dir + "/aic_stub.sh\" " + env + " sh scripts/mobilenetv3_phone.sh " + model + " " + data + " > " + log + " 2>&1";
  const int rc = std::system(cmd.c_str());
  *out = slurp(log);
  return WIFEXITED(rc) ? WEXITSTATUS(rc) : 255;
}

static void test_phone_script(const Work& w) {
  std::cout << "[scripts/mobilenetv3_phone.sh: a failed imgcls-train is a failed script]\n";
  if (!fs::exists("scripts/mobilenetv3_phone.sh") || find_data("jpeg").empty()) { check(false, "run from the repository root (scripts/ and tests/data/jpeg are needed)"); return; }
  fs::create_directories(w.dir("script_tmp"));
  const std::string stub = w.dir("stub");
  fs::create_directories(stub);
  // the stand-in classifier: predict works, head-only training succeeds unless FAIL_HEAD is set, full training fails
  spit(stub + "/aic_stub.sh",
       "case \"$1\" in\n"
       "  imgcls-predict) echo 'stub predict ok'; exit 0;;\n"
       "  imgcls-train)\n"
       "    case \"$*\" in\n"
       "      *'--mode full'*) echo 'error: stub full training failure'; exit 4;;\n"
       "      *) if [ -n \"$FAIL_HEAD\" ]; then echo 'error: stub head training failure'; exit 3; fi\n"
       "         echo 'held-out accuracy after training: 91.0%'; echo 'result: peak 123 MB'; exit 0;;\n"
       "    esac;;\n"
       "esac\n"
       "exit 9\n");
  const std::string model = w.dir("script_model");
  fs::create_directories(model);
  spit(model + "/config.json", "{\"architecture\":\"mobilenetv3_small_100\",\"num_classes\":3}");
  spit(model + "/model.safetensors", "not read: the stand-in does not look at it");
  const std::string data = w.dir("script_data.tsv");
  spit(data, "x\ty\n");
  std::string out;
  int rc = run_script(w, stub, "FAIL_HEAD=1", model, data, &out);
  check(rc == 3, "head-only training fails with exit code 3: the script exits with 3 (got " + std::to_string(rc) + ")");
  check(out.find("stub head training failure") != std::string::npos && out.find("exit code 3") != std::string::npos, "the failing command's own message and the exit code are printed");
  check(out.find("head-only summary") == std::string::npos && out.find("classify with the new head") == std::string::npos, "no summary and no 'classify with the new head' hint after a failed run");
  check(slurp(w.dir("script_tmp") + "/aic_mnv3_phone/head.log").find("stub head training failure") != std::string::npos, "the output of the failed run is still in the log file");
  rc = run_script(w, stub, "MODE=full", model, data, &out);
  check(rc == 4 && out.find("(full) failed") != std::string::npos && out.find("full fine-tuning summary") == std::string::npos, "MODE=full: a failed full fine-tuning is a failed script too (exit " + std::to_string(rc) + ")");
  check(out.find("head-only summary") != std::string::npos, "...after the head-only step that did succeed");
  rc = run_script(w, stub, "", model, data, &out);
  check(rc == 0 && out.find("head-only summary") != std::string::npos && out.find("classify with the new head") != std::string::npos && out.find("held-out accuracy after training: 91.0%") != std::string::npos,
        "control: all commands succeed -> exit 0, summary and hint printed");
}

// ---- 4. output folder == model folder -----------------------------------------------------------------------------------------
static std::string listing(const std::string& dir) {
  std::set<std::string> names;
  std::error_code ec;
  for (const auto& e : fs::recursive_directory_iterator(dir, ec)) names.insert(fs::relative(e.path(), dir).string() + (e.is_regular_file() ? ":" + std::to_string(e.file_size()) : ""));
  std::string s;
  for (const auto& n : names) s += n + "\n";
  return s;
}

static void test_out_is_model(const Work& w) {
  std::cout << "[the output folder must not be the model folder]\n";
  const std::string model = synth::make_model_dir(w.dir("om_model"), "small", 0.5, 64, 10, 48, 3);
  const std::string tsv = synth::write_dataset(w.dir("om_data"), 4, 71);
  eng::Control ctl;
  auto run = [&](eng::ImgClsSpec s) { Logs lg; return eng::train_image_classifier(eng::cpu_img_exec_factory(), s, lg.sink(), ctl); };
  const std::string before = listing(model), cfg_before = slurp(model + "/config.json"), w_before = slurp(model + "/model.safetensors");
  fs::create_directory_symlink(model, w.dir("om_link"));
  fs::create_directories(w.dir("om_sub"));
  struct Alias { std::string label, path; };
  const std::vector<Alias> aliases = {{"the same path", model}, {"with a trailing slash", model + "/"}, {"with ./ in it", model + "/./"}, {"through a symlink", w.dir("om_link")},
                                      {"through ..", w.dir("om_sub") + "/../om_model"}};
  for (eng::TrainMode mode : {eng::TrainMode::HeadOnly, eng::TrainMode::Full})
    for (const Alias& a : aliases) {
      eng::ImgClsSpec s = base_spec(model, tsv, a.path);
      s.mode = mode; s.steps = 2;
      const std::string msg = error_of([&] { run(s); });
      check(msg.find("is the model folder") != std::string::npos && msg.find("Give --out a different folder") != std::string::npos, std::string(mode == eng::TrainMode::Full ? "full" : "head-only") + ", out " + a.label + ": refused (" + msg.substr(0, 60) + "...)");
    }
  check(listing(model) == before && slurp(model + "/config.json") == cfg_before && slurp(model + "/model.safetensors") == w_before, "the model folder is byte for byte what it was: no file written, none replaced");
  // a base model reached through an output folder
  eng::ImgClsSpec a = base_spec(model, tsv, w.dir("om_out_a"));
  a.steps = 10;
  run(a);
  eng::ImgClsSpec b = base_spec(w.dir("om_out_a"), tsv, model);  // continue from out_a, write into its base model
  b.steps = 2;
  const std::string msg = error_of([&] { run(b); });
  check(msg.find("is the model folder") != std::string::npos && msg.find("starts from") != std::string::npos, "an output folder that is the base model of the input folder is refused: " + msg.substr(0, 80));
  check(listing(model) == before && slurp(model + "/config.json") == cfg_before, "...and the base model is untouched");
  // controls
  eng::ImgClsSpec c = base_spec(model, tsv, w.dir("om_out_c"));
  c.steps = 5;
  check(error_of([&] { run(c); }).empty() && fs::exists(w.dir("om_out_c") + "/head.safetensors"), "control: a different output folder works");
  eng::ImgClsSpec d = base_spec(w.dir("om_out_c"), tsv, w.dir("om_out_d"));  // continuing from an output folder into a new one
  d.steps = 5;
  check(error_of([&] { run(d); }).empty(), "control: training on from an output folder into another one works");
  eng::ImgClsSpec e = base_spec(w.dir("om_missing"), tsv, w.dir("om_never"));
  check(error_of([&] { run(e); }).find("does not exist") != std::string::npos && !fs::exists(w.dir("om_never")), "a missing model folder is still reported first and leaves no output folder");
}

// ---- 6. cache budget ------------------------------------------------------------------------------------------------------------
static void test_cache_budget() {
  std::cout << "[default image cache budget]\n";
  eng::ImgClsSpec s;
  check(s.cache_mb == 0 && eng::image_cache_mb(s) == eng::kImgCacheMbHead, "the default spec asks for the automatic budget: head-only " + std::to_string(eng::image_cache_mb(s)) + " MB");
  s.mode = eng::TrainMode::Full;
  check(eng::image_cache_mb(s) == eng::kImgCacheMbFull, "full fine-tuning: " + std::to_string(eng::image_cache_mb(s)) + " MB");
  s.cache_mb = 100;
  check(eng::image_cache_mb(s) == 100, "an explicit --cache-mb is honoured");
  // measured with scripts of the review: Large, batch 8, 224 px, CPU executor, 4100 photos: 511 MB without a cache, 877 MB peak with this default
  constexpr size_t kLargeBatch8PeakWithoutCacheMb = 511;
  check(kLargeBatch8PeakWithoutCacheMb + eng::kImgCacheMbFull <= 1000, "Large at batch 8: " + std::to_string(kLargeBatch8PeakWithoutCacheMb) + " MB + cache " + std::to_string(eng::kImgCacheMbFull) + " MB stays within 1000 MB (limit 1500)");
  check(eng::kImgCacheMbFull < eng::kImgCacheMbHead, "head-only needs less memory beside the cache than full fine-tuning, so it may cache more");
}

// ---- 7. labels of a head ---------------------------------------------------------------------------------------------------------
static void test_head_labels(const Work& w) {
  std::cout << "[class names travel with a head given on its own]\n";
  const std::string model = synth::make_model_dir(w.dir("hl_model"), "small", 0.5, 64, 10, 48, 4);
  const std::string tsv = synth::write_dataset(w.dir("hl_data"), 6, 81);
  eng::Control ctl;
  eng::ImgClsSpec s = base_spec(model, tsv, w.dir("hl_out"));
  s.steps = 40;
  Logs lg;
  eng::train_image_classifier(eng::cpu_img_exec_factory(), s, lg.sink(), ctl);
  std::vector<int> truth;
  const auto files = fresh_photos(w, "hl_p", 5000, 3, &truth);
  auto labels_of = [&](const eng::ImgPredictSpec& p) {
    std::vector<std::string> v;
    for (const auto& r : eng::predict_images(eng::cpu_img_exec_factory(), p)) for (const auto& c : r.top) v.push_back(c.label);
    return v;
  };
  eng::ImgPredictSpec p;
  p.model_dir = w.dir("hl_out"); p.images = files; p.topk = 3;
  const auto via_out = labels_of(p);
  const std::set<std::string> want = {"disc", "square", "triangle"};
  check(via_out.size() == 9 && std::all_of(via_out.begin(), via_out.end(), [&](const std::string& l) { return want.count(l) != 0; }), "control: --model OUT names the classes");
  p.model_dir = model; p.head = w.dir("hl_out");
  const auto via_dir = labels_of(p);
  check(via_dir == via_out, "--model BASE --head OUT_DIR gives the same class names");
  p.head = w.dir("hl_out") + "/head.safetensors";
  check(labels_of(p) == via_out, "--model BASE --head OUT_DIR/head.safetensors gives them too");
  {  // probabilities are identical (only the names were missing)
    eng::ImgPredictSpec q = p;
    q.model_dir = w.dir("hl_out"); q.head = "";
    const auto a = eng::predict_images(eng::cpu_img_exec_factory(), q), b = eng::predict_images(eng::cpu_img_exec_factory(), p);
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) for (size_t k = 0; k < a[i].top.size(); ++k) d = std::max(d, std::fabs(a[i].top[k].probability - b[i].top[k].probability));
    check(a.size() == b.size() && d == 0.0, "...and the same probabilities");
  }
  {  // names only in config.json (no imgcls.json next to the head)
    const std::string h = w.dir("hl_cfg_only");
    fs::create_directories(h);
    fs::copy_file(w.dir("hl_out") + "/head.safetensors", h + "/head.safetensors");
    fs::copy_file(w.dir("hl_out") + "/config.json", h + "/config.json");
    p.head = h;
    check(labels_of(p) == via_out, "a head folder with only config.json label_names works");
    // a head on its own in a bare folder: no names, numbered classes
    const std::string bare = w.dir("hl_bare");
    fs::create_directories(bare);
    fs::copy_file(w.dir("hl_out") + "/head.safetensors", bare + "/head.safetensors");
    p.head = bare;
    const auto l = labels_of(p);
    check(l.size() == 9 && l[0].rfind("class ", 0) == 0, "a bare head file has no names: classes are numbered (" + (l.empty() ? "" : l[0]) + ")");
    // damaged side files next to a head do not stop the prediction
    spit(bare + "/imgcls.json", "{ this is not json");
    check(error_of([&] { labels_of(p); }).empty(), "a damaged imgcls.json next to a head file is ignored");
  }
  {  // the base model is a 3-class model with its own names, but the head's win
    const std::string base3 = synth::make_model_dir(w.dir("hl_base3"), "small", 0.5, 64, 3, 48, 4);
    std::string cfg = slurp(base3 + "/config.json");
    cfg.insert(cfg.rfind('}'), ",\"label_names\":[\"x\",\"y\",\"z\"]");
    spit(base3 + "/config.json", cfg);
    p.model_dir = base3; p.head = "";
    const auto own = labels_of(p);
    check(own.size() == 9 && own[0].size() == 1, "control: the 3-class base model names its classes x / y / z");
    p.head = w.dir("hl_out");
    check(labels_of(p) == via_out, "the head's class names win over the base model's label_names");
  }
}

int main() {
  try {
    const fs::path rd = find_data("mobilenetv3_review");
    if (rd.empty()) { std::cout << "FAIL fixture tests/data/mobilenetv3_review not found (run from the repo root or set AIC_TEST_DATA)\n"; return 1; }
    const Review rv(rd);
    Work w;
    test_crop_geometry();
    test_cache_budget();
    test_head_width(w, rv);
    test_timm_pipeline(rv);
    test_torchvision_pipeline(w, rv);
    test_out_is_model(w);
    test_head_labels(w);
    test_phone_script(w);
  } catch (const std::exception& e) {
    std::cout << "  FAIL exception: " << e.what() << "\n";
    return 1;
  }
  std::cout << (g_fail ? "\nFAILURES: " + std::to_string(g_fail) + "\n" : "\nmobilenetv3 review tests passed\n");
  return g_fail ? 1 : 0;
}
