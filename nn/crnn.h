#pragma once
// CRNN text-line recogniser (Shi, Bai, Yao 2015): a convolutional feature extractor, the feature map read column by column
// as a sequence, a bidirectional LSTM, and a linear classifier per time step, trained end to end with the CTC loss.
//
//   image [B, in_ch, H, W]
//     -> blocks:  conv 3x3 (stride 1, pad 1) -> BatchNorm -> ReLU -> max-pool (pool_h x pool_w, optional)   (per CrnnBlock)
//     -> height collapse: when the feature map is still h_f > 1 rows high, a max-pool (h_f x 1) makes it one row
//     -> map-to-sequence: [B, C, 1, T] -> [B, T, C]   (T = W / prod(pool_w): one frame per remaining image column)
//     -> num_layers-layer (bi)LSTM, `hidden` units per direction     (nn/recurrent.h, torch semantics)
//     -> linear (D*hidden -> num_classes)  ->  log_softmax over the classes  -> CTC loss (blank = class 0)
//
// Classes: 0 is the CTC blank, 1..N are the symbols of the charset (io/charset.h); num_classes = N + 1.
// A convolution followed by a BatchNorm has no bias (the norm's beta replaces it); a convolution without BatchNorm has one.
// BatchNorm: batch statistics in the training graph (CrnnMode::Train, running mean / variance updated by the host with
// nn/batchnorm_stats.h), running statistics in the inference graph (CrnnMode::Eval). Both graphs use the same parameter names.
//
// Parameter names (torch-style, our own module layout; this is NOT a drop-in for any published checkpoint):
//   conv{i}.weight [out,in,3,3], conv{i}.bias [out] (blocks without BatchNorm), bn{i}.weight / .bias / .running_mean /
//   .running_var [out], rnn.weight_ih_l{k}[_reverse] ... (nn/recurrent.h), fc.weight [num_classes, D*hidden], fc.bias.
//
// Presets and their size (tests/test_ocr.cpp asserts the counts against the real parameter tensors):
//   crnn_standard   32 x 400 input -> T = 100 frames; conv 64-M(2x2) 128-M(2x2) 256 256-M(2x1) 512 512-M(2x1), collapse,
//                   2-layer BiLSTM with 256 units per direction, linear to num_classes. The classic CRNN with the last 2x2
//                   convolution replaced by the height-collapsing pool: 7.69 M trainable parameters for 63 symbols + blank
//                   (crnn_param_count returns the exact number).
//   crnn_small      16 x 64 input -> T = 16 frames; conv 16-M(2x2) 32-M(2x2) 64-M(2x1), collapse, 2-layer BiLSTM with
//                   48 units per direction: about 0.12 M parameters; trains to a low character error rate on the synthetic
//                   font (io/synth_text.h) in well under two minutes on one CPU core.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"
#include "nn/recurrent.h"

namespace aic::nn {

struct CrnnBlock {
  int out = 64;                // output channels of the 3x3 convolution
  int pool_h = 1, pool_w = 1;  // max-pool after the ReLU (1 x 1 = none)
  bool bn = true;
};

struct CrnnConfig {
  int in_ch = 1, img_h = 32, img_w = 400;  // static input size [batch, in_ch, img_h, img_w]
  int batch = 16;
  std::vector<CrnnBlock> blocks;
  int hidden = 256, rnn_layers = 2;
  bool bidirectional = true;
  RnnKind rnn = RnnKind::Lstm;
  bool fused_rnn = false;                  // see RnnConfig::fused
  int num_classes = 0;                     // symbols + blank
  float bn_eps = 1e-5f;

  int seq_len() const;                     // T: frames per image
  int feature_dim() const;                 // channels fed to the recurrent layers
  int rnn_out_dim() const { return hidden * (bidirectional ? 2 : 1); }
  void validate() const;                   // throws std::runtime_error ("crnn: ...")
};

CrnnConfig crnn_standard(int num_classes, int batch = 16, int img_w = 400);
CrnnConfig crnn_small(int num_classes, int batch = 16, int img_w = 64);

enum class CrnnParamKind { ConvWeight, ConvBias, BnGamma, BnBeta, BnMean, BnVar, Rnn, FcWeight, FcBias };
struct CrnnParamSpec {
  std::string name;
  std::vector<int64_t> shape;
  bool trainable = true;      // running statistics are buffers: not trained
  CrnnParamKind kind = CrnnParamKind::ConvWeight;
};
// Every parameter and buffer, in registration order.
std::vector<CrnnParamSpec> crnn_param_specs(const CrnnConfig& cfg);
int64_t crnn_param_count(const CrnnConfig& cfg);  // trainable parameters (buffers excluded)
// Deterministic initial value: convolutions He-uniform, BatchNorm gamma 1 / beta 0 / running mean 0 / running variance 1,
// recurrent weights U(-1/sqrt(H), 1/sqrt(H)) (torch), linear U(-1/sqrt(in), 1/sqrt(in)). The name and the seed make every tensor differ.
Tensor crnn_init_param(const CrnnConfig& cfg, const CrnnParamSpec& spec, uint64_t seed);

enum class CrnnMode { Train, Eval };

struct CrnnNet {
  int x = -1;                    // [B, in_ch, H, W] input
  int logits = -1;               // [B, T, num_classes]
  int log_probs = -1;            // log_softmax(logits)
  // Train mode only:
  int targets = -1, input_lengths = -1, target_lengths = -1, loss = -1;  // loss: CTC mean over the batch, zero_infinity
  std::vector<std::pair<std::string, int>> bn_stats;  // BatchNorm name prefix ("bn0") -> its [2,C] statistics node (keep it in compile())
  std::vector<std::pair<std::string, int>> params;    // every parameter node by name (Eval: includes the running statistics)
  int param(const std::string& name) const;           // throws when absent
};
// Builds the network into `g`. max_target_len is the padded label width S of the targets input (Train mode only).
CrnnNet build_crnn(Graph& g, const CrnnConfig& cfg, CrnnMode mode, int max_target_len = 0);

}  // namespace aic::nn
