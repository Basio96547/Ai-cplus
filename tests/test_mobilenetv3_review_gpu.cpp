// aic:gpu
// MobileNetV3 image classifier, review regression tests on the OpenCL executor (PoCL on a PC, Adreno on the phone): the end-to-end
// fixtures of tests/data/mobilenetv3_review (timm model whose config.json carries the trunk width; torchvision-named model with
// BatchNorm eps 1e-3) must give the probabilities of timm / torchvision (float64) on the GPU too, and a full fine-tune of a
// torchvision model on the GPU must be saved as a plain timm folder that computes the same function. The CPU executor does the same
// checks in tests/test_mobilenetv3_review.cpp, together with everything that does not touch the device.
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include "backends/adreno/adreno_executor.h"
#include "engine/imgcls.h"
#include "engine/runner.h"
#include "tests/mobilenetv3_review.h"

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++g_fail;
}

// GPU kernels sum in another order than the reference; probabilities of these small models move by ~1e-5.
static constexpr double kTol = 2e-3;

static void test_pipeline(const Work& w, const Review& rv, engine::Session& session) {
  std::printf("[review fixtures on the GPU executor: %s]\n", session.dev->name().c_str());
  const eng::ImgExecFactory gpu = eng::gpu_img_exec_factory(session);
  std::string at;
  double d = worst_vs_reference(gpu, rv, (rv.dir / "timm_e2e").string(), "timm_e2e", rv.photos, false, &at);
  check(d < kTol, "timm model (config num_features = trunk width), 9 photos: worst probability difference to timm " + num(d) + " (limit " + num(kTol) + (d < kTol ? "" : ", at " + at) + ")");
  d = worst_vs_reference(gpu, rv, (rv.dir / "tv_e2e").string(), "tv_e2e", rv.photos, false, &at);
  check(d < kTol, "torchvision model (eps 1e-3), 9 photos: worst probability difference to torchvision " + num(d) + (d < kTol ? "" : " at " + at));
  const std::vector<std::string> big = {"jpg_640x480.jpg", "jpg_500x700.jpg"};
  d = worst_vs_reference(gpu, rv, (rv.dir / "timm_e2e").string(), "timm_e2e_fast_jpeg", big, true);
  check(d < kTol, "fast_jpeg on the GPU equals Pillow's reduced-size decode pipeline (" + num(d) + ")");

  // full fine-tuning of the torchvision weights on the GPU with a learning rate of ~0: saved as timm, same function
  const std::string model = (rv.dir / "tv_e2e").string();
  eng::ImgClsSpec s = base_spec(model, write_review_tsv(w, rv, "tvdata"), w.dir("tv_full_gpu"));
  s.mode = eng::TrainMode::Full; s.steps = 1; s.batch = 4; s.lr = 1e-9; s.holdout = 0; s.augment = false;
  eng::Control ctl;
  Logs lg;
  eng::train_image_classifier(gpu, s, lg.sink(), ctl);
  check(lg.has("OpenCL"), "the training log names the OpenCL device");
  const io::SafetensorsFile saved(w.dir("tv_full_gpu") + "/model.safetensors");
  check(saved.has("conv_stem.weight") && !is_torchvision_checkpoint(saved), "the fine-tuned model is saved with timm names");
  const std::vector<std::string> files = {rv.photo("png_131x187.png"), rv.photo("jpg_500x700.jpg"), rv.photo("png_300x200.png")};
  const auto a = predict_with(gpu, w.dir("tv_full_gpu"), files);
  const auto b = predict_with(gpu, model, files, w.dir("tv_full_gpu") + "/head.safetensors");
  double dm = 0;
  for (size_t i = 0; i < files.size(); ++i) dm = std::max(dm, map_diff(prob_map(a[i]), prob_map(b[i])));
  check(a.size() == 3 && b.size() == 3 && dm < kTol, "GPU: predict(saved timm folder) == predict(torchvision base + the trained head), worst difference " + num(dm));
}

int main() {
  engine::Session session;
  try { session = engine::open_session(1.0, 6.0); }
  catch (const std::exception& e) { std::printf("NO OPENCL DEVICE: %s\n", e.what()); return 2; }
  std::printf("device: %s\n", session.dev->name().c_str());
  try {
    const fs::path rd = find_data("mobilenetv3_review");
    if (rd.empty()) { std::printf("FAIL fixture tests/data/mobilenetv3_review not found (run from the repo root or set AIC_TEST_DATA)\n"); return 1; }
    const Review rv(rd);
    Work w;
    test_pipeline(w, rv, session);
  } catch (const std::exception& e) {
    std::printf("  FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_fail ? "\nFAILURES: %d\n" : "\nmobilenetv3 review GPU tests passed\n", g_fail);
  return g_fail ? 1 : 0;
}
