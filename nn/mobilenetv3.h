#pragma once
// MobileNetV3 (Large / Small) image classifier built as an ordinary Graph, with the exact structure, tensor names
// and channel arithmetic of timm's `mobilenetv3_{large,small}_{050,075,100}` (the checkpoints people download from
// the hub as timm/mobilenetv3_large_100.ra_in1k etc.). Verified against the real timm classes on random-init models
// (tests/test_mobilenetv3.cpp, scripts/make_mobilenetv3_fixture.py). NCHW, batch and image size are fixed per graph.
//
// Structure (timm MobileNetV3):
//   conv_stem 3x3/2 -> bn1 -> act            then   blocks.{stage}.{block}   then   global average pool
//   -> conv_head 1x1 (with bias) -> hardswish -> classifier (Linear)
//   InvertedResidual ("ir"): conv_pw+bn1+act, conv_dw+bn2+act, [SE], conv_pwl+bn3 (no act), residual when stride 1 and in == out
//   DepthwiseSeparable ("ds"): conv_dw+bn1+act, [SE], conv_pw+bn2 (no act), residual when stride 1 and in == out
//   ConvBnAct ("cn"): conv+bn1+act (the last 1x1 conv of the trunk)
//   SE: mean over H,W -> conv_reduce (bias) -> ReLU -> conv_expand (bias) -> hard-sigmoid -> x * gate,
//       reduced channels = make_divisible(mid_channels * 0.25, 8)  (timm: round_channels(in_chs * rd_ratio))
//   mid channels = make_divisible(in_channels * expansion, 8); block output channels = make_divisible(c * channel_multiplier, 8)
// Note the order of the head: timm pools FIRST and applies conv_head to the pooled [N, C, 1, 1] vector.
//
// Modes (what trains, what BatchNorm does):
//   Tune::None                inference graph: nothing trains
//   Tune::Head                only classifier.{weight,bias} train (backbone forward only)
//   Tune::All + MnV3BnMode::Train every weight trains, BatchNorm uses batch statistics (stats nodes for the running-stat update)
//   Tune::All + MnV3BnMode::Infer "frozen BN": BatchNorm runs in inference form with the loaded running statistics; every other
//                             weight trains (BN gamma/beta too, unless train_bn_affine = false). This is what batch 4..8
//                             fine-tuning on a phone needs: batch statistics from 4 images are noise.
// Running statistics are ordinary non-trainable params, updated on the host with nn/batchnorm_stats.h.
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "io/safetensors.h"

namespace aic::nn {

enum class MnV3BnMode { Infer, Train };
enum class Tune { None, Head, All };

// BatchNorm epsilon of the checkpoint's origin: timm's MobileNetV3 uses torch's default 1e-5, torchvision's mobilenet_v3 passes 1e-3.
// The graph has to be built with the epsilon the weights were trained with (adapt_config_to_checkpoint does that from the file).
constexpr float kTimmBnEps = 1e-5f;
constexpr float kTorchvisionBnEps = 1e-3f;

struct MobileNetV3Config {
  std::string arch = "large";      // "large" | "small"
  double channel_multiplier = 1.0; // timm: 1.0 (_100), 0.75 (_075), 0.5 (_050) ... (double: python floats, so 1.3 rounds like timm)
  double depth_multiplier = 1.0;
  int head_features = 0;           // conv_head width: 0 = 1280 (large) / 1024 (small). The checkpoint is the authority (adapt_config_to_checkpoint)
  int num_classes = 1000;
  int batch = 1, image = 224, in_chans = 3;
  float bn_eps = kTimmBnEps;       // timm default; torchvision's MobileNetV3 uses kTorchvisionBnEps
  MnV3BnMode bn = MnV3BnMode::Infer;
  Tune tune = Tune::None;
  bool train_bn_affine = true;     // Tune::All + MnV3BnMode::Infer: also train BN gamma / beta
  bool with_loss = false;          // add `labels` (float class ids [batch]) and the softmax cross-entropy `loss`
  float label_smoothing = 0.0f;    // > 0: softmax_ce_ls instead of plain cross entropy
};

// Config of a timm model name ("mobilenetv3_large_100", "mobilenetv3_small_075", "mobilenetv3_large_100.ra_in1k" ...);
// batch / image / classes keep their defaults. Throws std::runtime_error for names the builder does not implement
// (the "minimal" variants, other families).
MobileNetV3Config mobilenetv3_config_for(const std::string& timm_name);

// Reads config.json of a timm hub folder (architecture, num_classes, pretrained_cfg.input_size, label_names / label_descriptions).
// Fills `labels` when the file lists them. Throws a readable error for architectures that are not MobileNetV3 large/small.
// `num_features` is NOT reliable: timm's older repos write the conv_head width (1280 / 1024), timm 1.0.x writes the trunk width
// (960 / 576, e.g. mobilenetv3_large_100.ra4_e3600_r224_in1k). A value equal to the trunk width is therefore taken as "not given"
// (head_features stays 0 = 1280 / 1024); any other value is kept as a hint for config-only use. Weights are what decide:
// call adapt_config_to_checkpoint with the checkpoint that will be loaded.
MobileNetV3Config read_mobilenetv3_config(const std::string& model_dir, std::vector<std::string>* labels = nullptr);

// Makes `cfg` fit the checkpoint it will be loaded from, from what the file itself says:
//   head_features  the conv_head width of the file (timm "conv_head.weight" [H, C, 1, 1], torchvision "classifier.0.weight" [H, C]),
//                  whatever config.json claims; unchanged when the file has no conv_head (the loader then names the missing tensor)
//   bn_eps         kTorchvisionBnEps for a file with torchvision tensor names, kTimmBnEps otherwise: the epsilon belongs to the
//                  framework that trained the weights, and the same running statistics give different outputs under the other one.
void adapt_config_to_checkpoint(MobileNetV3Config& cfg, const io::SafetensorsFile& file);
// True for a torchvision state dict ("features.0.0.weight"), false for timm naming ("conv_stem.weight") and anything else.
bool is_torchvision_checkpoint(const io::SafetensorsFile& file);
// conv_head width stored in the file (see above), 0 when there is none.
int checkpoint_head_features(const io::SafetensorsFile& file);

struct MnV3BnLayer {
  std::string name;                // e.g. "blocks.2.0.bn1"
  int channels = 0;
  int gamma = -1, beta = -1, mean = -1, var = -1;
  int stats = -1;                  // MnV3BnMode::Train: [2, C] node (batch mean, unbiased batch variance); -1 otherwise
};

struct MobileNetV3Model {
  Graph g;
  MobileNetV3Config cfg;
  int image = -1;                  // Input [batch, in_chans, image, image]
  int labels = -1, loss = -1;      // with_loss only
  int logits = -1;                 // [batch, num_classes]
  int features = -1;               // [batch, head_features]: conv_head + hardswish output (timm forward_head(pre_logits=True)), the head's input
  int pooled = -1;                 // [batch, last_channels]: global average pool of the trunk
  int trunk = -1;                  // [batch, last_channels, h, w]: output of the last conv (timm forward_features)
  std::vector<std::pair<std::string, int>> taps;  // "stem", "stage0".."stageN" (last block of each stage), "trunk", "pooled", "features"
  std::map<std::string, int> params;              // every tensor of the checkpoint by timm name (running statistics included)
  std::vector<MnV3BnLayer> bns;                       // in forward order
  int stem_channels = 0, last_channels = 0;
  int num_stages = 0, num_blocks = 0;
  int head_w = -1, head_b = -1;    // classifier.weight / classifier.bias
};

MobileNetV3Model build_mobilenetv3(const MobileNetV3Config& cfg);

// timm's channel arithmetic, exposed for tests.
int make_divisible(double v, int divisor = 8, double round_limit = 0.9);

// ---- weights ----------------------------------------------------------------------------------------------
struct LoadOptions {
  bool skip_head = false;     // do not read classifier.*: the model has a new head (different num_classes); fresh init is the caller's job
  bool torchvision = false;   // (output) set when the file used torchvision names and was translated
};
using SetParam = std::function<void(int node, const Tensor& t)>;

// Loads every parameter and running statistic from a safetensors checkpoint with timm names ("conv_stem.weight",
// "blocks.0.0.bn1.running_mean", ...) or torchvision names ("features.0.0.weight", "classifier.0.weight" ...), converted to float.
// Each tensor is shape-checked. Throws std::runtime_error naming the offending tensor for: a missing tensor, a wrong shape,
// an unexpected extra tensor (another architecture), or a corrupt file. `num_batches_tracked` bookkeeping tensors are ignored.
// Returns the names of tensors that were loaded.
std::vector<std::string> load_mobilenetv3(const MobileNetV3Model& m, const io::SafetensorsFile& file, const SetParam& set, LoadOptions* opt = nullptr);

// Random weights with timm's initialisation (conv: N(0, sqrt(2 / (k*k*out / groups))), BN gamma 1 / beta 0 / mean 0 / var 1, head uniform):
// for tests, benchmarks and synthetic demos; deterministic for a seed. Real use loads a checkpoint.
void init_mobilenetv3_random(const MobileNetV3Model& m, const SetParam& set, uint64_t seed);

// Fresh classifier like timm's init: weight uniform(+-1/sqrt(in+out)), bias 0 (deterministic for a seed).
void init_mobilenetv3_head(Tensor& weight, Tensor& bias, uint64_t seed);

// All parameters of the model in checkpoint form (timm names). `get` returns the current value of a param node.
using GetParam = std::function<Tensor(int node)>;
void save_mobilenetv3(const std::string& path, const MobileNetV3Model& m, const GetParam& get, bool with_head = true);

// Name translation of torchvision's mobilenet_v3_{large,small} state dict to timm names (empty string: the tensor has no timm counterpart).
// `blocks` is the per-stage block count of the model; exposed for the tests.
std::string torchvision_to_timm_name(const MobileNetV3Model& m, const std::string& tv_name);

// Number of float parameters (running statistics excluded) / total tensor floats.
int64_t mobilenetv3_param_count(const MobileNetV3Model& m, bool trainable_only = false);

}  // namespace aic::nn
