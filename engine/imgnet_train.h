#pragma once
// Training and inference of the image-to-image networks of nn/imgnets.h on a folder of images, UI-free like engine/train.cpp:
// progress goes to an EventSink, Control pauses / cancels between steps, nothing prints or needs Python.
//
//   train_super_resolution  FSRCNN / ESPCN: bicubic-downscaled patches -> HR patches (L2 / L1 / Huber), PSNR vs bicubic
//   train_denoise           DnCNN: patch + seeded Gaussian noise -> clean patch, PSNR vs the noisy input
//   train_segmentation      U-Net: photo + class-id mask (palette / gray PNG) -> per-pixel CE (void ignored) or BCE, mean IoU
//   (with an empty data_dir a built-in synthetic generator (shapes, stripes, gradients, noise textures) makes the pipeline run
//   without any dataset)
//
// Execution is behind ImgBackend so the same code trains on the CPU executor (CpuBackend, below, linked into the CPU test suite)
// and on the OpenCL device (make_gpu_backend in engine/imgnet_gpu.cpp, GPU suite and CLI only). Optimiser: AdamW (the same
// update on both), linear warm-up then cosine decay. BatchNorm nets keep running statistics on the host (momentum 0.1) and write
// them into the inference graph.
//
// Checkpoint folder: model.safetensors (every parameter of the network by its torch-style name, BatchNorm running statistics
// included, float32) and imgnet.json (the network configuration, the task, the metrics): apply_* needs nothing else.
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "engine/imgnet_data.h"
#include "engine/tile.h"
#include "io/image.h"
#include "nn/imgnets.h"

namespace aic::engine {

// ---- execution backends ---------------------------------------------------------------------------------------------------------
class ImgProgram {
 public:
  virtual ~ImgProgram() = default;
  virtual void set_param(int node, const Tensor& t) = 0;
  virtual Tensor get_param(int node) = 0;
  virtual void set_input(int node, const Tensor& t) = 0;
  virtual void run() = 0;                         // forward (+ backward when compiled for training)
  virtual Tensor read(int node) = 0;              // the loss, the result or a node passed to keep
  virtual void use_adamw(float lr, float weight_decay) = 0;
  virtual void set_lr(float lr) = 0;
  virtual float step() = 0;                       // forward + backward + optimiser update, returns the loss
};

class ImgBackend {
 public:
  virtual ~ImgBackend() = default;
  virtual std::string name() const = 0;
  // train: forward + backward of m.loss, `keep` stay readable. !train: forward-only program whose output is m.result.
  virtual std::unique_ptr<ImgProgram> compile(const nn::ImgNetModel& m, bool train, const std::vector<int>& keep) = 0;
};
std::unique_ptr<ImgBackend> make_cpu_backend();                // engine/imgnet_train.cpp
std::unique_ptr<ImgBackend> make_gpu_backend(Session& session);  // engine/imgnet_gpu.cpp (needs an OpenCL device)

// ---- training ---------------------------------------------------------------------------------------------------------------------
struct ImgTrainSpec {
  std::string task;                 // "sr" | "denoise" | "seg"
  nn::ImgNetConfig net;             // kind and architecture; height / width = the training patch (the LR patch for SR), batch
  std::string data_dir;             // photos (seg: + masks); empty = synthetic
  std::string mask_dir;             // seg: default <data_dir>/masks, else masks next to the photos
  std::string val_dir;              // optional held-out folder; default: every 10th image of data_dir (at least one when >= 5 images)
  std::string out_dir = "imgnet_out";
  std::string init_weights;         // continue from a checkpoint folder (model.safetensors) or a .safetensors file (+ name_map)
  nn::NameMap name_map;
  int steps = 300;
  double lr = 1e-3, weight_decay = 0.0, lr_final = 0.05;   // lr_final: fraction of lr at the end of the cosine decay
  int warmup = -1;                  // steps; -1: steps / 20
  int log_every = 0;                // 0: steps / 20
  int eval_patches = 32;            // held-out patches per evaluation
  int eval_every = 0;               // steps between evaluations (0: before and after only)
  int save_every = 0;               // steps between checkpoints (0: at the end only)
  uint64_t seed = 1;
  bool augment = true;
  double sigma = 25, sigma_max = -1;  // denoise (0..255 scale); sigma_max > sigma: blind training
  int synthetic_images = 48, synthetic_size = 128;
  int max_side = 1024;              // photos are downscaled to this long side when loaded
  int max_mb = 1024;                // stop loading photos beyond this
};

struct ImgTrainResult {
  bool cancelled = false;
  std::string task, metric = "PSNR dB", backend;
  int steps_done = 0;
  double loss_first = 0, loss_last = 0;
  // held-out metric: PSNR (dB) for sr / denoise, mean IoU for seg. `baseline` is what doing the obvious thing scores: bicubic
  // upsampling (sr), the noisy input (denoise), predicting the background everywhere (seg). before / after = the network.
  double metric_before = 0, metric_after = 0, baseline = 0;
  double pixel_accuracy = 0;        // seg
  std::vector<double> class_iou;    // seg
  double seconds = 0, ms_per_step = 0, peak_mb = 0;
  size_t train_images = 0, val_images = 0;
  std::string out_dir;
  std::vector<std::string> notes;
};

// All three throw std::runtime_error with a readable message for bad settings / data; they set spec.task themselves.
ImgTrainResult train_super_resolution(ImgBackend& backend, ImgTrainSpec spec, const EventSink& sink, Control& control);
ImgTrainResult train_denoise(ImgBackend& backend, ImgTrainSpec spec, const EventSink& sink, Control& control);
ImgTrainResult train_segmentation(ImgBackend& backend, ImgTrainSpec spec, const EventSink& sink, Control& control);

// ---- models on disk ------------------------------------------------------------------------------------------------------------------
struct ImgModel {
  nn::ImgNetConfig cfg;             // as trained (batch / patch size of the training graph; apply_* rebuild the graph for their tile)
  std::map<std::string, Tensor> weights;
  std::string task;
  std::string notes;                // load_imgnet_weights_file: what the checkpoint had that the network did not use (and the reverse)
  nn::WeightReport report;          // the same as lists: report.clean() is false when a tensor was left out or defaulted
};
// A checkpoint folder written by the trainers: imgnet.json + model.safetensors. Throws std::runtime_error.
ImgModel load_imgnet_model(const std::string& dir);
// A foreign checkpoint: architecture from `cfg`, tensors by name through `names` (nn::read_imgnet_weights).
ImgModel load_imgnet_weights_file(const nn::ImgNetConfig& cfg, const std::string& safetensors_path, const nn::NameMap& names, const std::string& task);
void save_imgnet_model(const std::string& dir, const ImgModel& m, const std::string& metrics_json = "");

// ---- inference ----------------------------------------------------------------------------------------------------------------------------
struct ApplyOptions {
  int tile = 128;                   // input tile side (rounded to a multiple the network needs); the image is padded up when smaller
  int overlap = 16;
  int margin = -1;                  // -1: the network's receptive-field radius (capped so that half of the tile stays kept)
};
struct ApplyStats { double seconds = 0; int tiles = 0, tile_h = 0, tile_w = 0, margin = 0; std::string note; };

// RGB / RGBA / gray photos. A 1-channel network works on luma: SR upsamples Cb / Cr bicubically and recombines (the usual protocol),
// denoising runs channel by channel; a 3-channel network takes RGB directly.
io::Image apply_sr(ImgBackend& backend, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats = nullptr);
io::Image apply_denoise(ImgBackend& backend, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats = nullptr);

struct SegResult {
  int width = 0, height = 0, classes = 0;   // classes: the number of label values (2 for the one-logit binary head, whose logit > 0 is label 1)
  std::vector<uint8_t> labels;      // width * height class ids
  std::vector<uint64_t> histogram;  // pixels per class
};
SegResult apply_seg(ImgBackend& backend, const ImgModel& m, const io::Image& in, const ApplyOptions& opt, ApplyStats* stats = nullptr);
io::Image colorize_labels(const SegResult& r);                            // fixed distinct colours (class 0 black)
io::Image overlay_labels(const io::Image& photo, const SegResult& r, float alpha = 0.5f);
io::Image labels_to_gray(const SegResult& r);                             // the class ids as a gray image (a palette-free mask PNG)

// Helpers for demos and reports. Noise: Gaussian with std sigma (0..255 scale) per sample, clipped and rounded to 8 bit like a saved PNG.
io::Image add_gaussian_noise(const io::Image& img, double sigma, uint64_t seed);
double image_psnr(const io::Image& a, const io::Image& b);   // 8-bit, same size and channels, peak 255 (100 for identical images)

double peak_memory_mb();   // VmHWM of this process (0 when unknown)

}  // namespace aic::engine
