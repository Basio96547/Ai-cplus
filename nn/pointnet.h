#pragma once
// PointNet (Qi et al., CVPR 2017) for 3-D point clouds: classification and per-point (part / semantic) segmentation,
// built as an ordinary static Graph with autodiff backward, on the CPU executor and on OpenCL alike.
//
// REFERENCE. Semantics follow fxia22/pointnet.pytorch (pointnet/model.py: STN3d, STNkd, PointNetfeat, PointNetCls,
// PointNetDenseCls, feature_transform_regularizer), which is also what the downloadable PyTorch checkpoints use.
// charlesq34/pointnet (the TensorFlow original) differs in small details; where it matters this file says which one it
// follows:
//   * T-Net output = fc3(.) + identity (fxia22 adds the identity in forward; charlesq34 folds it into the fc3 bias).
//     Numerically the same function; only the initialisation differs (fxia22: PyTorch default, ours: zero fc3, as charlesq34).
//   * Every Conv1d / Linear before a ReLU is followed by BatchNorm1d, i.e. conv -> bn -> relu. BatchNorm1d on the FC
//     layers of the T-Nets and of the classification head normalises over the batch dimension only; on per-point
//     tensors [B,C,N] over batch and points.
//   * The last shared layer (conv3: ... -> 1024) has BatchNorm but NO ReLU in the main branch (PointNetfeat) while the
//     T-Net convs do have it. The global feature is the max over points (first maximum wins ties, like torch.max).
//   * Regulariser (feature transform only, not the 3x3): mean over the batch of ||T T^T - I||_F (fxia22's
//     feature_transform_regularizer; charlesq34 uses sum(.^2)/2 instead). Loss = CE + reg_weight * reg, weight 0.001.
//   * Dropout is ABSENT. fxia22's PointNetCls applies Dropout(p=0.3) after fc2 while training; this engine's graphs are
//     static and deterministic, so training runs without it (inference is identical: dropout is the identity in eval).
//   * Shared MLP before the feature transform: fxia22 / yanx27 / torch-pointcloud use ONE layer (3 -> 64); the paper
//     draws (64,64). `mlp1` selects either; the default is the PyTorch ports' {64}, which is what real checkpoints have.
//
// Layout. Per-point tensors are channels-first [B, C, 1, N] (NCHW with H = 1) so that the shared MLPs are 1x1 convolutions
// and BatchNorm is the vision family's batchnorm2d: exactly torch's Conv1d / BatchNorm1d on [B, C, N]. Fully connected
// layers use [B, C] with matmul + add_bias, their BatchNorm1d goes through a [B, C, 1, 1] view. The per-sample
// "bmm(x^T, T)" of the T-Nets is a grouped 1x1 convolution (groups = B) whose weights are the transform matrices: no new
// op, and its backward (w.r.t. the matrices and the points) is the conv family's.
//
// Parameters carry the state_dict names of the PyTorch module (feat.stn.conv1.weight [64,3,1], feat.stn.bn1.running_mean,
// feat.fstn.fc3.weight, fc1.weight, ...), with torch's shapes. The running statistics are non-trainable Params in every
// graph. BatchNorm forms (like core/graph.h): BnMode::Batch = batch statistics (training; the graph also exposes the
// [2,C] statistics nodes so the host folds them into the running statistics with nn::update_running_stats, momentum
// 0.1 like torch), BnMode::Running = frozen running statistics (inference, or fine-tuning with tiny batches).
//
// Inputs of a graph: `points` [B,3,1,N], `labels` ([B] class ids, or [B*N] part ids for segmentation, negative = ignored,
// row b*N + n), and constants (identity matrices) that the host binds once: see PointNetModel::constants.
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::nn {

enum class PointNetTask { Cls, Seg };
enum class BnMode { Batch, Running };

struct PointNetConfig {
  PointNetTask task = PointNetTask::Cls;
  int batch = 32;                 // B: the graph is static
  int points = 1024;              // N points per cloud
  int classes = 40;               // cls: object classes; seg: part / semantic classes
  bool input_transform = true;    // STN3d (3x3 T-Net on the coordinates)
  bool feature_transform = true;  // STNkd (k x k T-Net on the mlp1 output, k = mlp1.back()) + orthogonality regulariser
  std::vector<int> mlp1{64};      // shared MLP before the feature transform ({64,64} = the paper's drawing)
  std::vector<int> mlp2{128, 1024};  // shared MLP after it; the last entry is the global feature size
  std::vector<int> tnet_local{64, 128, 1024};  // T-Net shared MLP (before its max-pool)
  std::vector<int> tnet_global{512, 256};      // T-Net FC layers after the max-pool (then a final FC to k*k)
  std::vector<int> head{512, 256};             // classification head hidden sizes (then FC to `classes`)
  std::vector<int> seg_head{512, 256, 128};    // segmentation head 1x1 convs (then a conv to `classes`)
  BnMode bn = BnMode::Batch;
  float bn_eps = 1e-5f;
  float reg_weight = 0.001f;      // weight of the orthogonality regulariser in the loss
  bool with_loss = true;          // false: forward graph without labels / loss (inference); `loss` is then -1
  int global_dim() const { return mlp2.back(); }
  // True when some BatchNorm acts on a [B,C] tensor (BatchNorm1d on a fully connected layer: the hidden layers of the T-Nets and of the
  // classification head). Those normalise over the batch dimension alone, so batch statistics need at least two clouds (torch refuses a
  // single one too). The per-point BatchNorms ([B,C,N]: shared MLPs, the segmentation head) average over batch AND points and are fine with
  // one cloud.
  bool has_fc_batchnorm() const {
    const bool tnets = (input_transform || feature_transform) && !tnet_global.empty();
    const bool cls_head = task == PointNetTask::Cls && !head.empty();
    return tnets || cls_head;
  }
  // The smallest batch the configuration can use: 2 when it has batch statistics over a [B,C] tensor, else 1.
  int min_batch() const { return bn == BnMode::Batch && has_fc_batchnorm() ? 2 : 1; }
  // Throws std::invalid_argument with a readable message for an unusable configuration.
  void validate() const;
};

struct PointNetBn {
  std::string name;               // state_dict prefix, e.g. "feat.stn.bn1"
  int channels = 0;
  int stats = -1;                 // BnMode::Batch: [2,C] node (batch mean, unbiased batch variance), keep it in compile()'s extra_keep
  int running_mean = -1, running_var = -1;  // non-trainable Params
};

struct PointNetModel {
  PointNetConfig cfg;
  Graph g;
  int points = -1;                // Input [B,3,1,N]
  int labels = -1;                // Input [B] (cls) or [B*N] (seg); -1 when the graph has no loss
  int logits = -1;                // [B, classes] (cls) / [B*N, classes] (seg)
  int trans = -1;                 // [B,3,3] input transform (-1 without it)
  int trans_feat = -1;            // [B,k,k] feature transform (-1 without it)
  int global_feat = -1;           // [B, global_dim] max-pooled feature
  int ce = -1, reg = -1, loss = -1;  // scalars [1]; reg = mean ||TT^T - I||_F (before the weight); loss = ce + reg_weight * reg
  std::map<std::string, int> params;   // state_dict name -> node (running statistics included, non-trainable)
  std::vector<PointNetBn> bns;
  std::vector<std::string> tnet_out_layers;  // state_dict prefixes of each T-Net's last FC (zero-initialised so the transform starts as the identity)
  // Inputs that hold constants (identity matrices); bind each once with set_input on every executor of this graph.
  std::vector<std::pair<int, Tensor>> constants;
  // Nodes a Program must keep readable: logits, transforms, global feature, ce / reg, the BN statistics.
  std::vector<int> keep() const;
};

PointNetModel build_pointnet(const PointNetConfig& cfg);

// ---- weights --------------------------------------------------------------------------------------------------
// Host copy of a state_dict: name -> tensor with torch's shape. Running statistics are float32 like the rest.
using PointNetWeights = std::map<std::string, Tensor>;

// PyTorch-default initialisation (kaiming-uniform(a = sqrt 5) weights and biases, BN gamma 1 / beta 0 / mean 0 / var 1),
// except the last FC of every T-Net which starts at zero (transform = identity). Deterministic in `seed`.
PointNetWeights init_pointnet_weights(const PointNetModel& m, uint64_t seed);

// Reads a safetensors file of fxia22 PointNetCls / PointNetDenseCls state_dict names (an optional "module." or "model."
// prefix is removed, "num_batches_tracked" entries are ignored). `rename` maps names of the file to ours first (the
// escape hatch for other naming schemes). The torch-pointcloud / PyG-MLP naming of the hub checkpoint
// torch-pointcloud/pointnet.modelnet40.jiawei-ren ("encoder.stnet.local_nn.lins.0.weight", ...) is recognised too.
// Shapes must match up to singleton dimensions (a Linear weight [64,3] loads into a Conv1d weight [64,3,1]). Throws
// std::runtime_error naming what is missing / mismatching, with the file's unknown names for diagnosis.
// `notes` (optional) receives one line per ignored or renamed entry.
PointNetWeights load_pointnet_weights(const PointNetModel& m, const std::string& path, const std::map<std::string, std::string>& rename = {},
                                      std::vector<std::string>* notes = nullptr);
// Writes the state_dict (and a torch-style num_batches_tracked scalar per BatchNorm) as float32 safetensors.
void save_pointnet_weights(const PointNetModel& m, const PointNetWeights& w, const std::string& path, long batches_tracked = 0);
// Output size of the last layer found in a checkpoint (fc{n+1}.weight for classification, conv{n+1}.weight for segmentation, under any
// of the recognised naming schemes), or -1 when the file has no such tensor. Lets a caller fine-tune with another number of classes.
int checkpoint_classes(const PointNetModel& m, const std::string& path, const std::map<std::string, std::string>& rename = {});
// Names and shapes of every tensor of a safetensors file, one line each, plus how many of our names it covers.
std::string describe_pointnet_checkpoint(const PointNetModel& m, const std::string& path);

}  // namespace aic::nn
