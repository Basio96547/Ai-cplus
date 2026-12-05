#pragma once
// Audio classification and speaker-embedding networks built as ordinary Graphs (static shapes, AOT autodiff, CPU and
// OpenCL executors), trained on log-mel / MFCC features from io/audio:
//
//   build_matchboxnet  NVIDIA NeMo MatchboxNet / QuartzNet / MarbleNet family (ConvASREncoder + ConvASRDecoderClassification):
//                      JasperBlocks of time-channel-separable 1-D convolutions (depthwise k x 1, pointwise 1 x 1, BatchNorm
//                      eps 1e-3), ReLU, a 1x1-conv + BatchNorm residual per block, average pooling over time, linear classifier.
//                      Keyword spotting (kws40 features), voice-activity detection, language ID.
//   build_ecapa        ECAPA-TDNN (Desplanques et al. 2020) in the SpeechBrain layout: TDNN block (conv -> ReLU -> BN, reflect
//                      "same" padding), SE-Res2 blocks with dilations 2,3,4, multi-layer feature aggregation, attentive
//                      statistics pooling with global context, BN, linear embedding (192). Speaker verification / diarisation.
//   build_melcnn       PANNs (Kong et al. 2020) CNN6 and MobileNetV1 audio taggers on [time, mel] patches: BN over the mel
//                      axis, conv blocks with 2x2 average pooling, mean over mel then (max + mean) over time, fc, multi-label
//                      head (BCE with logits, AudioSet style) or multi-class head (CE).
//
// Parameter names are those of the reference checkpoints (see each builder), so a state dict converted to safetensors
// loads by name (scripts/audio_convert.py does the conversion; Hugging Face hosts few of these networks as safetensors).
// Weight layouts are PyTorch's: conv [Cout, Cin/groups, k...], linear [out, in].
//
// Training and inference graphs differ only in BatchNorm: build with batch_stats = true for training (batch statistics, the
// graph keeps a `stats` node the host folds into the running statistics with update_bn_stats), with false for evaluation
// (frozen running statistics, also the right mode for fine-tuning with tiny batches). Dropout is not implemented (the
// references use it only in the PANNs heads; SpecAugment / mixup on the host and weight decay stand in for it).
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::nn {

// SoftCE: cross entropy against a probability row per example (mixup, label smoothing), mean over the batch. Built as
// KL(t || softmax(logits)): identical gradient, and the same value as the cross entropy for one-hot rows (otherwise lower by H(t)).
enum class AudioLoss { None, SoftmaxCE, Bce, SoftCE };

// One BatchNorm layer: tensors <name>.weight / .bias / .running_mean / .running_var (num_batches_tracked is not stored).
struct BnLayer {
  std::string name;
  int gamma = -1, beta = -1, mean = -1, var = -1;  // Param nodes
  int64_t channels = 0;
  int64_t stats_offset = 0;  // where this layer's [mean(C), unbiased var(C)] block starts inside AudioNet::stats
};

struct ParamInit {
  enum Kind { Weight, Bias, One, Zero } kind = Weight;  // Weight: He uniform, Bias: U(+-1/sqrt(fan_in)), One / Zero: BN gamma, var / beta, mean
  double fan_in = 1;
};

struct AudioNet {
  Graph g;
  int x = -1;           // Input: MatchboxNet / ECAPA [B, features, T]; MelCnn [B, 1, T, mels]
  int labels = -1;      // Input of the loss (-1 without one): SoftmaxCE [B] class ids; Bce / SoftCE [B, classes] targets in [0, 1]
  int logits = -1;      // [B, classes] (-1: embedding-only ECAPA)
  int embedding = -1;   // MatchboxNet pooled features [B, C]; ECAPA speaker embedding [B, emb]; MelCnn fc1 output [B, fc]
  int loss = -1;        // scalar mean loss (-1 without one)
  int stats = -1;       // batch_stats graphs: one vector holding every BN layer's [mean(C), var(C)] block, see BnLayer::stats_offset
  bool batch_stats = false;
  int64_t batch = 0, classes = 0;
  std::map<std::string, int> params;      // checkpoint name -> Param node
  std::map<std::string, ParamInit> init;  // how a fresh network is initialised
  std::vector<BnLayer> bns;               // in graph order

  int root() const { return loss >= 0 ? loss : logits >= 0 ? logits : embedding; }  // what compile() takes as the "loss"
  std::vector<int> keep() const;  // values compile() must keep readable: logits, embedding, stats
};

using AudioWeights = std::map<std::string, Tensor>;

// ---- MatchboxNet ---------------------------------------------------------------------------------------------------------
struct MatchboxBlock {
  int filters = 64, repeat = 1, kernel = 13, stride = 1, dilation = 1;
  bool residual = true, separable = true;
};
struct MatchboxConfig {
  int batch = 1, feat_in = 40, frames = 51, classes = 12;
  std::vector<MatchboxBlock> blocks;
  float bn_eps = 1e-3f;  // NeMo
  AudioLoss loss = AudioLoss::SoftmaxCE;
  // NeMo "matchboxnet_{B}x{R}x{C}": prologue (128, k 11), B blocks (C filters, kernel 13, 15, 17, ...), epilogue (128, k 29,
  // dilation 2) and (128, k 1). prologue_stride 1 follows the NeMo yaml files; the paper's table lists 2 (set it for the paper).
  static MatchboxConfig matchboxnet(int B = 3, int R = 1, int C = 64, int feat_in = 40, int classes = 12, int frames = 51, int batch = 1,
                                    int prologue_stride = 1);
};
AudioNet build_matchboxnet(const MatchboxConfig& cfg, bool batch_stats);

// ---- ECAPA-TDNN ----------------------------------------------------------------------------------------------------------
struct EcapaConfig {
  int batch = 1, feat_in = 80, frames = 300;
  std::vector<int> channels, kernels, dilations;  // layer 0 = TDNN, 1..n-2 = SE-Res2 blocks, n-1 = the MFA layer (SpeechBrain lists)
  int embedding = 192, res2_scale = 8, se_channels = 128, attention_channels = 128;
  bool global_context = true;
  bool final_bn = false;  // BatchNorm after the embedding linear (the paper's last layer; SpeechBrain's model has none)
  float bn_eps = 1e-5f;
  int classes = 0;        // > 0: classifier on the embedding (speaker ids), trained with softmax CE (or Bce)
  bool cosine_head = false;  // classifier logits = cosine_scale * cos(embedding, class weight) instead of a linear layer
  float cosine_scale = 30.0f;
  AudioLoss loss = AudioLoss::SoftmaxCE;  // only used with classes > 0
  // C = 512 (small) or 1024 (the published model): channels {C, C, C, C, 3C}, kernels {5, 3, 3, 3, 1}, dilations {1, 2, 3, 4, 1}.
  static EcapaConfig ecapa(int C = 512, int feat_in = 80, int frames = 300, int batch = 1, int classes = 0, int embedding = 192);
};
AudioNet build_ecapa(const EcapaConfig& cfg, bool batch_stats);

// ---- PANNs-style CNNs on [time, mel] patches ----------------------------------------------------------------------------
struct MelCnnConfig {
  enum class Arch { Cnn6, MobileNetV1 } arch = Arch::Cnn6;
  int batch = 1, frames = 1001, mels = 64, classes = 527;
  std::vector<int> widths = {64, 128, 256, 512};  // Cnn6: one ConvBlock5x5 (conv 5x5 -> BN -> ReLU -> 2x2 average pool) per entry
  struct Layer { int out = 0, stride = 1; };
  std::vector<Layer> layers;                      // MobileNetV1: layers[0] = conv_bn (3x3), the rest conv_dw (depthwise 3x3 + pointwise 1x1)
  int fc_dim = 512;
  float bn_eps = 1e-5f;
  AudioLoss loss = AudioLoss::Bce;
  static MelCnnConfig cnn6(int classes = 527, int frames = 1001, int mels = 64, int batch = 1, int width = 64);        // width = first stage (64 -> 64,128,256,512)
  static MelCnnConfig mobilenet_v1(int classes = 527, int frames = 1001, int mels = 64, int batch = 1, double width = 1.0);
};
AudioNet build_melcnn(const MelCnnConfig& cfg, bool batch_stats);

// ---- weights -----------------------------------------------------------------------------------------------------------------
// Fresh weights: He-uniform conv / linear weights, BatchNorm gamma 1, beta 0, running mean 0, var 1. Deterministic per seed
// (every tensor draws from its own stream keyed by seed and name).
AudioWeights init_weights(const AudioNet& net, uint64_t seed);
// Reads every parameter of `net` by name from a safetensors file (F32 / F16 / BF16), also when all names carry one of the
// prefixes "model.", "module.", "embedding_model.", "net.". Throws std::runtime_error naming the first missing / mismatching
// tensor. `unused` (optional) receives the file's tensors that no parameter claimed (e.g. PANNs' STFT / mel buffers).
// Parameters whose name starts with one of `skip_prefixes` (a classifier head of another size) are neither read nor required.
AudioWeights load_weights(const AudioNet& net, const std::string& safetensors_path, std::vector<std::string>* unused = nullptr,
                          const std::vector<std::string>& skip_prefixes = {});
void save_weights(const AudioNet& net, const AudioWeights& w, const std::string& safetensors_path);
// Folds one run's batch statistics (AudioNet::stats values) into the running statistics held in `w`:
// running = (1 - momentum) * running + momentum * batch, like torch.nn.BatchNorm.
void update_bn_stats(const AudioNet& net, AudioWeights& w, const float* stats, float momentum = 0.1f);
// Trainable parameter count / total element count of the weights (running statistics excluded from the first).
int64_t count_trainable(const AudioNet& net);

}  // namespace aic::nn
