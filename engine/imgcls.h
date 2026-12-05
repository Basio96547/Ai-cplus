#pragma once
// Image classification on the phone: fine-tune a timm MobileNetV3 (nn/mobilenetv3.h) on your own photos and classify with it.
// UI-free like engine/train.cpp: an EventSink for progress, a Control for pause / cancel, exceptions (std::runtime_error with a
// readable message) for bad input. No Python anywhere.
//
// Data: a TSV file of lines "path<TAB>label" (relative paths are relative to the TSV), or a folder with one sub-folder per class.
// Any of PNG / BMP / PNM / JPEG (EXIF-upright) in any size. Preprocessing follows the checkpoint's own pretrained_cfg (config.json:
// interpolation, crop_pct, mean, std; ImageNet defaults): shorter side -> floor(size / crop_pct), centre crop. The resized square is
// cached once as 8-bit pixels (bounded by cache_mb); training draws a random crop + horizontal flip from it, evaluation takes the
// centre crop. Evaluation and prediction share this path, so the held-out accuracy printed by training is what predict() sees (it
// can differ from torchvision's Resize + CenterCrop by one pixel of crop offset for some photo sizes).
//
// Two ways to train (TrainMode):
//   HeadOnly  the frozen backbone runs once per image (forward only, small memory), its 1280-d (Large) / 1024-d (Small) pre-logits
//             features are cached and the new classifier is fitted on them on the host (softmax regression, full-batch Adam).
//             Seconds to minutes on a phone. `aug_copies` > 1 adds randomly cropped / flipped copies of the training images.
//   Full      every weight trains (AdamW, cosine schedule) at the given batch size. BatchNorm is either frozen (inference form with the
//             pretrained running statistics: the right choice for batch 4..16) or uses batch statistics with the running statistics
//             updated on the host (nn/batchnorm_stats.h). Large at batch 8 / 224 px plans 415 MB of activations.
//
// Output folder (out_dir):
//   head.safetensors   classifier.weight [classes, features], classifier.bias  (timm tensor names: loads into timm's Linear)
//   model.safetensors  Full mode only: the complete fine-tuned checkpoint in timm naming (float32, BatchNorm statistics included)
//   config.json        hub-style timm config (architecture, num_classes, num_features, pretrained_cfg, label_names)
//   imgcls.json        what was run: base model, mode, labels, accuracy, preprocessing
// predict() accepts either the base model folder (its own 1000-class head) or such an out_dir.
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "engine/engine.h"
#include "io/image.h"
#include "nn/mobilenetv3.h"

namespace aic::engine {

// ---- device abstraction ---------------------------------------------------------------------------------------------------------
// One compiled graph on a device. The pipeline is written against this so the same code runs on the OpenCL executor (the product,
// engine/imgcls_gpu.cpp) and on the CPU reference executor (tests, and PCs without OpenCL: cpu_img_exec_factory).
class ImgExec {
 public:
  virtual ~ImgExec() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;                      // forward (+ backward when the program has one)
  virtual Tensor read(int node) = 0;           // loss / gradients / values listed in `keep`
  virtual float loss() = 0;
  virtual void use_adamw(float lr, float weight_decay) = 0;
  virtual void set_lr(float lr) = 0;
  virtual float train_step() = 0;              // run + AdamW update + loss
  virtual std::string name() const = 0;
  virtual double arena_mb() const = 0;        // planned activation memory of the program
};
// Compiles `g` (loss node `loss`, extra values `keep` readable afterwards, backward pass iff with_backward) for a device.
using ImgExecFactory = std::function<std::unique_ptr<ImgExec>(Graph g, int loss, std::vector<int> keep, bool with_backward)>;

ImgExecFactory cpu_img_exec_factory();                 // engine/imgcls.cpp (no OpenCL needed)
ImgExecFactory gpu_img_exec_factory(Session& session); // engine/imgcls_gpu.cpp

// ---- training -----------------------------------------------------------------------------------------------------------------------
enum class TrainMode { HeadOnly, Full };

struct ImgClsSpec {
  std::string model_dir;            // timm hub folder: config.json + model.safetensors (or a previous out_dir)
  std::string data;                 // TSV "path<TAB>label" or a folder of class sub-folders
  std::string out_dir = "imgcls_out";
  TrainMode mode = TrainMode::HeadOnly;
  bool freeze_bn = true;            // Full: BatchNorm in inference form (pretrained running statistics stay fixed)
  bool train_bn_affine = true;      // Full + freeze_bn: BN gamma / beta still train
  int image = 0;                    // input side; 0 = pretrained_cfg.input_size of config.json (224)
  int batch = 8;
  int steps = 0;                    // Full: optimizer steps; HeadOnly: fitting iterations; 0 = 120 (Full) / 300 (HeadOnly)
  int aug_copies = 1;               // HeadOnly: copies of each training image in the feature cache (copy 0 = centre crop, others random crop + flip)
  bool augment = true;              // Full: random crop + flip
  double lr = 3e-4;                 // Full: AdamW peak learning rate (10% warm-up, cosine decay to 10%)
  double weight_decay = 0.0;
  double label_smoothing = 0.0;
  double head_lr = 0.05, head_l2 = 1e-3;  // HeadOnly fit
  double holdout = 0.1;             // fraction held out for the accuracy report when there are at least 20 images
  int log_every = 0;                // 0: steps / 10
  size_t cache_mb = 768;            // 8-bit square image cache; beyond this images are decoded again every time they are used
  int threads = 0;                  // decoding threads for the cache (0 = min(4, hardware))
  uint64_t seed = 1;
  // thermal / power policy as in TrainSpec
  std::string thermal = "auto";     // auto | off | log
  double temp_soft = kNaN, temp_hard = kNaN, cpu_soft = kNaN, cpu_hard = kNaN, min_duty = kNaN;
  bool plugged_only = false;
  double pause_above_c = 0;
  int min_battery_pct = 0;
};

struct ImgClsResult {
  bool cancelled = false, full = false, held_out = false;
  double loss_before = kNaN, accuracy_before = kNaN;  // an untrained head is chance level (ln classes, 1 / classes)
  double loss_after = kNaN, accuracy_after = kNaN;    // held-out when held_out, else training set
  double train_accuracy = kNaN;
  int train_images = 0, heldout_images = 0, steps_done = 0;
  double seconds = 0, ms_per_step = kNaN, peak_mb = kNaN;
  std::string out_dir;
  std::vector<std::string> labels;
  std::vector<std::vector<int>> confusion;            // [true][predicted] on the evaluation images
};

// Blocks until done / cancelled; throws std::runtime_error on bad input.
ImgClsResult train_image_classifier(const ImgExecFactory& device, const ImgClsSpec& spec, const EventSink& sink, Control& control);
inline ImgClsResult train_image_classifier(Session& session, const ImgClsSpec& spec, const EventSink& sink, Control& control) {
  return train_image_classifier(gpu_img_exec_factory(session), spec, sink, control);
}

// ---- prediction -----------------------------------------------------------------------------------------------------------------------
struct ImgPredictSpec {
  std::string model_dir;            // base timm folder (its own classifier) or an out_dir of train_image_classifier
  std::string head;                 // optional head.safetensors (or an out_dir holding one) to put on the base model
  std::string labels_file;          // optional: one class name per line (the ImageNet names for a stock timm model)
  std::vector<std::string> images;
  int topk = 5;
  int batch = 8;                    // images per device run
  int image = 0;
};
struct ImgPrediction { std::string path; std::vector<ClassScore> top; std::string error; };  // top: best first (softmax probabilities); error: the image could not be read (top is empty)
struct ImgPredictStats { double ms_per_image = kNaN, load_s = kNaN; int classes = 0; std::string device; };
std::vector<ImgPrediction> predict_images(const ImgExecFactory& device, const ImgPredictSpec& spec, ImgPredictStats* stats = nullptr);
inline std::vector<ImgPrediction> predict_images(Session& session, const ImgPredictSpec& spec, ImgPredictStats* stats = nullptr) {
  return predict_images(gpu_img_exec_factory(session), spec, stats);
}

// ---- helpers shared with the CLI and the tests ----------------------------------------------------------------------------------------
struct ImgExample { std::string path; int label = 0; };
struct ImgDataset { std::vector<ImgExample> items; std::vector<std::string> names; };  // names sorted
// TSV file or class-folder tree (see above). Throws for a missing file, a missing image, fewer than two classes.
ImgDataset load_image_dataset(const std::string& data);

// Image files (png / jpg / bmp / pnm by extension) under a folder, recursively, sorted; hidden files skipped. Throws when the folder is missing.
std::vector<std::string> list_image_files(const std::string& dir);

// Preprocessing taken from a model folder's config.json (pretrained_cfg).
struct ImgPrep {
  int size = 224, resize = 256;
  io::Filter filter = io::Filter::Bicubic;  // timm's mobilenetv3 evaluates with bicubic
  float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
};
ImgPrep read_img_prep(const std::string& model_dir, int image_override);

}  // namespace aic::engine
