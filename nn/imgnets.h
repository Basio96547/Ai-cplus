#pragma once
// Image-to-image and dense-prediction networks built from the conv / vision / tensor / loss families, so the same graph
// trains on the CPU executor and on the OpenCL device (Adreno):
//
//   FSRCNN  super resolution (Dong et al. 2016): 5x5 feature extraction, 1x1 shrink, m 3x3 mapping layers, 1x1 expand, 9x9
//           transposed convolution that upscales. FSRCNN(d=56, s=12, m=4) is the published model, FSRCNN-s is d=32, s=5, m=1.
//           The checkpoint tensor stays the ConvTranspose2d weight [d, C, 9, 9]; the graph evaluates it in the polyphase
//           (sub-pixel) form, see subpixel_deconv.
//   ESPCN   super resolution (Shi et al. 2016): 5x5 conv, 3x3 conv, 3x3 conv to C*r^2 channels, sub-pixel convolution
//           (pixel_shuffle). The paper uses tanh; relu is selectable.
//   DnCNN   denoising (Zhang et al. 2017): conv+ReLU, (depth-2) x conv+BN+ReLU, conv; residual learning: the network
//           predicts the NOISE and the result is input - noise. depth 17 is the "specific noise level" model, 20 the blind one.
//   U-Net   segmentation (Ronneberger et al. 2015), the layout of the widely used milesial/Pytorch-UNet port: DoubleConv
//           (conv3x3 same padding, norm, ReLU, twice), `levels` x [maxpool2, DoubleConv], `levels` x [upsample, concat the
//           skip, DoubleConv], 1x1 head. Upsampling is bilinear (align_corners) or a 2x2 stride-2 transposed convolution;
//           the norm is BatchNorm or GroupNorm. Per-pixel softmax cross entropy (labels outside [0, classes) are ignored,
//           the usual 255 "void" marker) or BCE-with-logits (one-hot targets, -1 in every channel = void = ignored, see
//           ImgNetModel::target). classes == 1 is the binary head: ONE logit that is the foreground indicator (target 1 where
//           the mask id is 1, 0 where it is 0), label 1 where the logit is > 0; use bce for it. Mask / label images of such a
//           net hold the ids 0 and 1 (ImgNetConfig::mask_classes()).
//
// Image size and batch are fixed per graph (static shapes). Larger inputs: engine/tile.h (overlapped tiles with blending).
//
// ---- Choices that the golden fixtures (scripts/make_imgnets_fixture.py, written from the papers) pin down -------------
//   * Padding is "same" everywhere (k/2); the FSRCNN deconvolution uses padding 4 and output_padding scale-1, so the
//     output is exactly scale * input.
//   * FSRCNN has a PReLU after every conv except the deconvolution, with ONE SLOPE PER CHANNEL (nn.PReLU(channels), init
//     0.25); a shared slope is the special case of equal values. PReLU is composed from the tensor family:
//     prelu(x) = relu(x) + a * (x - relu(x)).
//   * Biases: FSRCNN and ESPCN convs have biases. DnCNN: head and tail convs have biases, the convs in front of a BatchNorm
//     do not (the BN shift replaces them). U-Net convs have no bias (the norm follows), the 1x1 head has one.
//   * BatchNorm: eps 1e-5. Training graphs (cfg.training) normalise with batch statistics and expose a [2,C] stats node per
//     BN layer (ImgNetModel::bn_stats): after every run() the host folds it into the running statistics with
//     nn::update_running_stats (momentum 0.1, like torch). Inference graphs read the running statistics.
//
// ---- Parameter names = the torch state_dict names of the reference modules (so a safetensors file saved from them loads) ----
//   FSRCNN  first_part.0.{weight,bias}  first_part.1.weight (PReLU [d])   mid_part.0 conv 1x1 (d->s), mid_part.1 PReLU,
//           mid_part.{2+2i}/{3+2i} i < m: conv 3x3 + PReLU,   mid_part.{2+2m}/{3+2m}: conv 1x1 (s->d) + PReLU,
//           last_part.{weight,bias} (ConvTranspose2d [d,C,9,9])                  -- the layout of yjn870/FSRCNN-pytorch
//   ESPCN   first_part.0 conv5x5 (C->64), first_part.2 conv3x3 (64->32), last_part.0 conv3x3 (32->C*r^2)  (yjn870/ESPCN-pytorch)
//   DnCNN   dncnn.0 head conv, dncnn.{2+3k} body conv, dncnn.{3+3k} BatchNorm (weight, bias, running_mean, running_var), k <
//           depth-2, dncnn.{3*depth-4} tail conv                                  (SaoYan/DnCNN-PyTorch; KAIR uses `model.`)
//   U-Net   inc.double_conv.{0,1,3,4}, down{i}.maxpool_conv.1.double_conv.{0,1,3,4}, up{j}.conv.double_conv.{0,1,3,4},
//           up{j}.up.{weight,bias} (transposed-convolution variant only), outc.conv.{weight,bias}   (milesial/Pytorch-UNet)
//   The naming of other ports differs (KAIR: `model.N`, many U-Nets: `encoder1.enc1conv1`): load them through a NameMap
//   (exact renames and prefix rules, JSON file or built-in preset). NONE of the pretrained checkpoints of those ports could
//   be downloaded here (no network), so the NameMap presets are written from memory of the code of those repositories:
//   they are a starting point, check the report that read_imgnet_weights() returns (missing / unexpected tensors).
//   BatchNorm `num_batches_tracked` entries are ignored.
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "io/json.h"

namespace aic::nn {

enum class ImgNetKind { Fsrcnn, Espcn, Dncnn, Unet };
enum class ImgLoss { L2, L1, Huber, CrossEntropy, Bce };  // regression: L2 / L1 / Huber; U-Net: CrossEntropy / Bce
enum class UnetNorm { Batch, Group };

const char* imgnet_kind_name(ImgNetKind k);                // "fsrcnn" | "espcn" | "dncnn" | "unet"
bool parse_imgnet_kind(const std::string& s, ImgNetKind* k);
const char* imgloss_name(ImgLoss l);                       // "l2" | "l1" | "huber" | "ce" | "bce"
bool parse_imgloss(const std::string& s, ImgLoss* l);

struct ImgNetConfig {
  ImgNetKind kind = ImgNetKind::Fsrcnn;
  int batch = 1;
  int height = 32, width = 32;   // INPUT size (the low-resolution size for super resolution)
  int channels = 1;              // image channels in and out (1 = gray / Y, 3 = RGB); U-Net: input channels
  bool training = true;          // BatchNorm with batch statistics (+ stats nodes) instead of running statistics
  bool with_loss = true;         // add the target input and the loss node (false: inference graph)
  ImgLoss loss = ImgLoss::L2;
  float huber_delta = 1.0f;
  bool base_input = false;       // super resolution: extra input `base` [N,C,H*s,W*s] added to the network output (global residual)
  // FSRCNN
  int d = 56, s = 12, m = 4;
  // FSRCNN / ESPCN
  int scale = 2;
  // ESPCN
  int f1 = 64, f2 = 32;
  bool tanh_act = true;
  // DnCNN
  int depth = 17, features = 64;
  bool head_bias = true, body_bias = false, tail_bias = true;
  // U-Net
  int base = 64, levels = 4, classes = 2;
  bool bilinear = true;
  bool align_corners = true;     // bilinear upsampling like the milesial port; false (half-pixel centres) makes the net exactly tileable (engine/tile.h)
  UnetNorm norm = UnetNorm::Batch;
  int gn_groups = 8;             // GroupNorm uses the largest divisor of the channel count that is <= gn_groups
  float bn_eps = 1e-5f;

  bool is_sr() const { return kind == ImgNetKind::Fsrcnn || kind == ImgNetKind::Espcn; }
  int out_scale() const { return is_sr() ? scale : 1; }
  int out_channels() const { return kind == ImgNetKind::Unet ? classes : channels; }
  // Number of class ids a mask / label image of a U-Net holds: `classes`, but 2 for the one-logit binary head (background 0, foreground 1).
  int mask_classes() const { return classes < 2 ? 2 : classes; }
  bool has_batchnorm() const { return kind == ImgNetKind::Dncnn || (kind == ImgNetKind::Unet && norm == UnetNorm::Batch); }
  // Rows of padding-free context a pixel of the output depends on (receptive-field radius in INPUT pixels): used by the
  // tiler to size the margin that is discarded at every tile border.
  int receptive_radius() const;
  // Side multiple the input must have (U-Net: 2^levels; the others 1).
  int size_multiple() const { return kind == ImgNetKind::Unet ? (1 << levels) : 1; }
};

// "fsrcnn" | "fsrcnn-s" | "espcn" | "dncnn" | "dncnn-b" (depth 20) | "unet" | "unet-small" (base 16). Throws std::runtime_error.
ImgNetConfig imgnet_preset(const std::string& name);
// Throws std::runtime_error with a readable message for sizes the graph cannot represent (a U-Net side that is not a
// multiple of 2^levels, a zero channel count, absurd sizes, an unsupported loss for the net ...).
void validate_imgnet_config(const ImgNetConfig& c);
std::string imgnet_config_to_json(const ImgNetConfig& c);
ImgNetConfig imgnet_config_from_json(const io::Json& j);  // fields that are missing keep their defaults; everything is validated

enum class ParamRole { ConvWeight, ConvBias, DeconvWeight, DeconvBias, PreluSlope, NormGamma, NormBeta, NormRunningMean, NormRunningVar };
struct ParamInfo {
  std::string name;
  int node = -1;
  ParamRole role = ParamRole::ConvWeight;
  int64_t fan_in = 1;    // inputs feeding one output (conv weights)
  int64_t fan_out = 1;   // outputs per input pixel (He fan-out initialisation of the FSRCNN reference code)
};

struct BatchNormStatsRef { int stats = -1, running_mean = -1, running_var = -1; };

struct ImgNetModel {
  Graph g;
  ImgNetConfig cfg;
  int input = -1;     // [N,C,H,W]
  int base = -1;      // [N,C,Ho,Wo] only with cfg.base_input
  int target = -1;    // with_loss: SR / denoising: the clean image [N,C,Ho,Wo]; U-Net CrossEntropy: [N*H*W] class ids (outside [0,K) = void);
                      // Bce: [N,K,H,W] 0 / 1, with -1 in all K channels of a void pixel (ignored: no gradient, not in the mean)
  int pred = -1;      // the network output: SR: image [N,C,Ho,Wo] (before + base); DnCNN: the predicted noise; U-Net: logits [N,K,H,W]
  int result = -1;    // what the user wants: SR image, DnCNN: input - pred (the denoised image), U-Net: logits
  int loss = -1;      // [1]; -1 without with_loss
  std::map<std::string, int> params;     // by name (see the header comment), BN running statistics included (not trainable)
  std::vector<ParamInfo> infos;          // creation order
  std::vector<BatchNormStatsRef> bn_stats;  // training graphs: keep `stats` readable (compile's extra_keep)
  int out_height() const { return static_cast<int>(g.node(result).shape[2]); }
  int out_width() const { return static_cast<int>(g.node(result).shape[3]); }
  // The nodes a run() has to keep readable: result, pred and the BatchNorm statistics.
  std::vector<int> keep() const;
};

ImgNetModel build_imgnet(const ImgNetConfig& cfg);

// ConvTranspose2d(kernel 9x9, stride `scale`, padding 4, output_padding scale-1) of x [N,D,H,W] with the PyTorch weight
// w [D,C,9,9] and bias [C] -> [N,C,H*scale,W*scale], evaluated as the equivalent polyphase (sub-pixel) network: ONE ordinary
// T x T convolution (T = 4 for scale 3) to C*scale^2 channels followed by pixel_shuffle. The kernel is rebuilt from `w` inside
// the graph (zero pad, reshape, flip, permute), so weights, gradients and checkpoints are those of the transposed convolution.
// A direct transposed convolution at stride s spends (s^2 - 1)/s^2 of its multiply-adds on inserted zeros, which the OpenCL
// implicit-GEMM kernel pays in full (about 85x slower than the CPU executor at real size on PoCL); this form is ~40x faster
// there and 2x faster on the CPU executor, with the same result up to float summation order. scale == 1 is the plain call.
int subpixel_deconv(Graph& g, int x, int w, int bias, int scale);

inline ImgNetModel build_fsrcnn(ImgNetConfig c) { c.kind = ImgNetKind::Fsrcnn; return build_imgnet(c); }
inline ImgNetModel build_espcn(ImgNetConfig c) { c.kind = ImgNetKind::Espcn; return build_imgnet(c); }
inline ImgNetModel build_dncnn(ImgNetConfig c) { c.kind = ImgNetKind::Dncnn; return build_imgnet(c); }
inline ImgNetModel build_unet(ImgNetConfig c) { c.kind = ImgNetKind::Unet; return build_imgnet(c); }

// Deterministic initial values for every parameter of the model (He-normal convolutions, FSRCNN deconvolution N(0, 0.001),
// zero biases, PReLU slope 0.25, BatchNorm gamma 1 / beta 0, running mean 0 / var 1).
std::map<std::string, Tensor> init_imgnet_params(const ImgNetModel& m, uint64_t seed);

// ---- checkpoints ----------------------------------------------------------------------------------------------------
struct NameMap {
  std::map<std::string, std::string> exact;                     // checkpoint name -> model name
  std::vector<std::pair<std::string, std::string>> prefixes;    // checkpoint prefix -> model prefix (first match wins)
  std::string apply(const std::string& checkpoint_name) const;  // the model-side name (unchanged when nothing matches)
};
// {"exact": {"a.weight": "b.weight"}, "prefix": {"model.": "dncnn."}}. Throws std::runtime_error.
NameMap parse_name_map(const std::string& json_text);
// "none" | "kair" (`model.` -> `dncnn.`; KAIR flattens its nested Sequentials, so the indices are the same) | "torchvision-style
// wrappers" are handled by the automatic strip of "module." / "model." / "net." prefixes below.
NameMap name_map_preset(const std::string& name);

struct WeightReport {
  std::vector<std::string> missing;     // model parameters the file does not have (a missing BN running stat keeps its default)
  std::vector<std::string> unexpected;  // file tensors no model parameter took
  // The part of `unexpected` that is the bias of a convolution this configuration has no bias for (DnCNN head_bias / body_bias /
  // tail_bias are false): dropping it changes the output (a bias in front of an inference-mode BatchNorm is absorbed by the running
  // mean, it is not redundant), so text() says which flag to set.
  std::vector<std::string> unused_biases;
  std::string hint;                     // what to do about unused_biases (empty when there are none)
  std::string text() const;
  bool clean() const { return missing.empty() && unexpected.empty(); }
};
// Loads every parameter by name (after the NameMap and the automatic removal of a leading "module." / "model." / "net."
// when the plain name is absent). F32 / F16 / BF16 files work. Throws std::runtime_error on a shape mismatch (naming both
// shapes and the likely cause) and when parameters other than BN running statistics are missing; `report` receives the lists.
std::map<std::string, Tensor> read_imgnet_weights(const ImgNetModel& m, const std::string& path, const NameMap& names = {}, WeightReport* report = nullptr);
// F32 safetensors with the model's own names.
void write_imgnet_weights(const std::string& path, const std::map<std::string, Tensor>& values);

}  // namespace aic::nn
