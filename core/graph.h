#pragma once
// Static graph IR (SSA: each node produces exactly one tensor, inputs refer to earlier nodes).
// Forward and backward live in the same graph: autodiff (compiler/autodiff.h) appends the
// backward nodes ahead of time, so nothing is recorded at run time.
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "core/vision.h"

namespace aic {

enum class Op : uint8_t {
  // leaves (externally bound, never placed in the arena)
  Input, Param,
  // forward ops
  MatMul,       // attrs: a0=transA, a1=transB
  AddBias,      // [M,N] + [N]
  Relu, Tanh,
  Conv2d,       // x[N,C,H,W], w[F,C,KH,KW], b[F]; attrs: a0=pad; stride 1
  MaxPool2,     // 2x2 stride 2, NCHW
  // ---- vision ---- (NCHW; semantics follow PyTorch, see core/vision.h and core/graph_vision.cpp)
  MaxPool2d,    // x[N,C,H,W]; attrs: kh,kw,sh,sw,ph,pw,dh,dw; fattr = ceil_mode (informational: the shape already encodes it)
  AvgPool2d,    // x; attrs: kh,kw,sh,sw,ph,pw,count_include_pad; fattr = ceil_mode
  AdaptiveAvgPool2d,  // x -> [N,C,oh,ow] (PyTorch bin boundaries); global average pooling is oh=ow=1
  BatchNormInfer,     // frozen statistics: (x, gamma, beta, running_mean, running_var); fattr = eps
  BatchNormTrain,     // batch statistics: (x, gamma, beta); fattr = eps
  BatchNormStats,     // x -> [2,C]: row 0 = batch mean, row 1 = unbiased batch variance (host updates the running stats)
  GroupNorm,          // (x, gamma[C], beta[C]); attr0 = groups; fattr = eps
  UpsampleNearest2d,  // attrs: bits of the h and w source scales (core/vision.h nearest_scale)
  UpsampleBilinear2d, // attrs: align_corners, bits of the h and w ratios (core/vision.h bilinear_scale)
  PixelShuffle,       // [N,C*r*r,H,W] -> [N,C,H*r,W*r]; attr0 = r
  PixelUnshuffle,     // [N,C,H*r,W*r] -> [N,C*r*r,H,W]; attr0 = r (space_to_depth)
  Pad2d,              // attrs: left, right, top, bottom, PadMode; fattr = constant value
  MaxPool2dGrad,      // (x, dy); attrs as MaxPool2d
  AvgPool2dGrad,      // (dy); attrs as AvgPool2d; the output has the shape of x
  AdaptiveAvgPool2dGrad,  // (dy)
  ChannelSum,         // dy[N,C,H,W] -> [C]: sum over N,H,W (beta gradient of the norm layers)
  BatchNormInferGradX,      // (gamma, running_var, dy); fattr = eps
  BatchNormInferGradGamma,  // (x, running_mean, running_var, dy) -> [C]; fattr = eps
  BatchNormTrainGradX,      // (x, gamma, dy); fattr = eps
  BatchNormTrainGradGamma,  // (x, dy) -> [C]; fattr = eps
  GroupNormGradX,           // (x, gamma, dy); attr0 = groups; fattr = eps
  GroupNormGradGamma,       // (x, dy) -> [C]; attr0 = groups; fattr = eps
  UpsampleNearest2dGrad,    // (dy); attrs as UpsampleNearest2d; the output has the shape of x
  UpsampleBilinear2dGrad,   // (dy)
  Pad2dGrad,                // (dy); attrs as Pad2d
  // ---- end vision ----
  Reshape,      // same data, new shape
  Add,          // elementwise a + b (also used for gradient accumulation)
  Mul,          // elementwise a * b
  Scale,        // x * fattr
  Silu,         // x * sigmoid(x)
  RmsNorm,      // x[R,H], w[H]; fattr = eps
  Rope,         // x[R, nh*D]; attrs: T, nh, D, inverse; fattr = theta (rotate-half layout)
  Attention,    // causal GQA self-attention: q[R,H*D], k[R,KV*D], v[R,KV*D]; attrs: T, H, KV, D
  // inference-only ops for KV-cache decoding (no backward): the caches are Inputs that persist across runs
  RopePos,      // x[R, nh*D], pos[1]; row r sits at position pos[0] + r; attrs: nh, D; fattr = theta
  KVWrite,      // (kcache[Tmax,KV*D], vcache, k[1,KV*D], v, pos[1]) -> [1] dummy; writes row pos[0] of both caches
  AttnDecode,   // (q[1,H*D], kcache, vcache, pos[1], dep) -> [1,H*D]; attends to cache rows 0..pos[0]; attrs: Tmax, H, KV, D
  Embedding,    // table[V,H], ids[R] (float class ids) -> [R,H]; table must be frozen
  SoftmaxCE,    // logits[B,C], labels[B] (float class ids) -> scalar mean loss
  Mse,          // pred, target -> scalar
  // backward-only ops
  SumRows,      // [M,N] -> [N]
  ReluGrad,     // (x, dy)
  TanhGrad,     // (y, dy)
  Conv2dGradX,  // (w, dy); attrs: a0=pad
  Conv2dGradW,  // (x, dy); attrs: a0=pad
  Conv2dGradB,  // (dy)
  MaxPool2Grad, // (x, dy)
  SoftmaxCEGrad,// (logits, labels)
  MseGrad,      // (pred, target)
  SiluGrad,     // (x, dy)
  RmsNormGradX, // (x, w, dy); fattr = eps
  RmsNormGradW, // (x, dy);    fattr = eps
  AttnLse,      // (q, k) -> [R*H] log-sum-exp of each attention row
  AttnRowDot,   // (dO, O) -> [R*H] sum_d dO*O
  AttnGradQ,    // (q, k, v, lse, dO, rowdot)
  AttnGradK,    // (q, k, v, lse, dO, rowdot)
  AttnGradV,    // (q, k, lse, dO)
};

const char* op_name(Op op);

struct Node {
  Op op{};
  std::vector<int> in;
  std::vector<int64_t> shape;
  int attr[8]{};
  float fattr = 0.0f;
  bool trainable = false;  // Param only
  std::string name;
};

class Graph {
 public:
  // --- leaves
  int input(std::vector<int64_t> shape, std::string name = "");
  int param(std::vector<int64_t> shape, std::string name = "", bool trainable = true);
  // --- forward ops (shapes are inferred and validated here)
  int matmul(int a, int b, bool trans_a = false, bool trans_b = false);
  int add_bias(int x, int bias);
  int relu(int x);
  int tanh(int x);
  int conv2d(int x, int w, int b, int pad);
  int maxpool2(int x);
  // ---- vision ---- (see core/graph_vision.cpp for the exact semantics; every size/attr error throws std::invalid_argument)
  int maxpool2d(int x, int k_h, int k_w, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, bool ceil_mode);
  int maxpool2d(int x, int k, int stride, int pad = 0, int dil = 1, bool ceil_mode = false);
  int avgpool2d(int x, int k_h, int k_w, int stride_h, int stride_w, int pad_h, int pad_w, bool count_include_pad, bool ceil_mode);
  int avgpool2d(int x, int k, int stride, int pad = 0, bool count_include_pad = true, bool ceil_mode = false);
  int adaptive_avg_pool2d(int x, int out_h, int out_w);
  int global_avg_pool(int x);  // [N,C,H,W] -> [N,C,1,1]
  // 1-D variants: [N,C,L] through reshape to [N,C,1,L]
  int maxpool1d(int x, int k, int stride, int pad = 0, int dil = 1, bool ceil_mode = false);
  int avgpool1d(int x, int k, int stride, int pad = 0, bool count_include_pad = true, bool ceil_mode = false);
  int adaptive_avg_pool1d(int x, int out_l);
  // Frozen statistics (fine-tuning with tiny batches): running_mean / running_var are non-trainable params.
  int batchnorm2d(int x, int gamma, int beta, int running_mean, int running_var, float eps = 1e-5f);
  // Batch statistics (biased variance for the normalisation, full backward through them). When `stats` is not
  // null it receives a [2,C] node (batch mean, unbiased batch variance): pass it in compile()'s extra_keep, read it
  // after run() and fold it into the running statistics with nn/batchnorm_stats.h update_running_stats().
  int batchnorm2d_train(int x, int gamma, int beta, float eps = 1e-5f, int* stats = nullptr);
  int groupnorm(int x, int gamma, int beta, int groups, float eps = 1e-5f);  // groups == C: instance norm; 1: whole-sample norm
  int upsample_nearest2d(int x, int out_h, int out_w);
  int upsample_nearest2d_scale(int x, double scale_h, double scale_w);  // out = floor(in * scale); source = floor(dst / scale)
  int upsample_bilinear2d(int x, int out_h, int out_w, bool align_corners);
  int upsample_bilinear2d_scale(int x, double scale_h, double scale_w, bool align_corners);
  int upsample_nearest1d(int x, int out_l);
  int upsample_linear1d(int x, int out_l, bool align_corners);
  int pixel_shuffle(int x, int r);
  int pixel_unshuffle(int x, int r);
  int space_to_depth(int x, int r) { return pixel_unshuffle(x, r); }  // PyTorch channel order (C, r, r)
  int depth_to_space(int x, int r) { return pixel_shuffle(x, r); }
  int pad2d(int x, int left, int right, int top, int bottom, PadMode mode = PadMode::Constant, float value = 0.0f);
  int pad1d(int x, int left, int right, PadMode mode = PadMode::Constant, float value = 0.0f);
  // ---- end vision ----
  int reshape(int x, std::vector<int64_t> shape);
  int softmax_ce(int logits, int labels);
  int mse(int pred, int target);
  int add(int a, int b);
  int mul(int a, int b);
  int scale(int x, float s);
  int silu(int x);
  int rmsnorm(int x, int w, float eps);
  int rope(int x, int T, int nh, int D, float theta, bool inverse = false);
  int attention(int q, int k, int v, int T, int H, int KV, int D);
  int embedding(int table, int ids);
  int rope_pos(int x, int pos, int nh, int D, float theta);
  int kv_write(int kcache, int vcache, int k, int v, int pos);
  int attn_decode(int q, int kcache, int vcache, int pos, int dep, int H, int KV, int D);
  // --- raw append, used by autodiff for backward-only ops
  int add_node(Op op, std::vector<int> in, std::vector<int64_t> shape, int a0 = 0, int a1 = 0);
  int add_node(Op op, std::vector<int> in, std::vector<int64_t> shape, std::initializer_list<int> attrs, float fattr = 0.0f);

  const Node& node(int id) const { return nodes_.at(static_cast<size_t>(id)); }
  size_t size() const { return nodes_.size(); }
  const std::vector<Node>& nodes() const { return nodes_; }

 private:
  std::vector<Node> nodes_;
};

}  // namespace aic
