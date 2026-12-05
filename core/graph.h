#pragma once
// Static graph IR (SSA: each node produces exactly one tensor, inputs refer to earlier nodes).
// Forward and backward live in the same graph: autodiff (compiler/autodiff.h) appends the
// backward nodes ahead of time, so nothing is recorded at run time.
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace aic {

enum class Op : uint8_t {
  // leaves (externally bound, never placed in the arena)
  Input, Param,
  // forward ops
  MatMul,       // attrs: a0=transA, a1=transB
  AddBias,      // [M,N] + [N]
  Relu, Tanh,
  Conv2d,       // x[N,C,H,W], w[F,C,KH,KW], b[F]; attrs: a0=pad; stride 1
  // ---- conv ---- (general convolution family, see core/conv_geom.h for the attribute packing)
  Conv2dEx,     // x[N,C,H,W], w[F,C/G,KH,KW], optional b[F] -> [N,F,OH,OW]; attrs: sh, sw, pad_h(top|bottom<<16), pad_w(left|right<<16), dh, dw, G
  ConvTranspose2d, // x[N,Cin,H,W], w[Cin,Cout/G,KH,KW], optional b[Cout] -> [N,Cout,OH,OW]; attrs as Conv2dEx + a7 = out_pad_h | out_pad_w<<16
  MaxPool2,     // 2x2 stride 2, NCHW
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
  // ---- conv ----
  Conv2dExGradX, // (w, dy) -> dx (the x of the equivalent forward convolution); attrs as the forward op
  Conv2dExGradW, // (x, dy) -> dw; attrs as the forward op; may need planner scratch (split-K partials)
  Conv2dExGradB, // (dy[N,F,...]) -> [F]: sum over batch and pixels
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
  // ---- conv ---- (definitions in core/graph_conv.cpp). b = -1: no bias. Weights are laid out exactly like PyTorch.
  int conv2d_ex(int x, int w, int b, int stride_h, int stride_w, int pad_h, int pad_w, int dil_h, int dil_w, int groups);
  // Same with explicit (possibly asymmetric) padding: top/bottom/left/right.
  int conv2d_pad(int x, int w, int b, int stride_h, int stride_w, int pad_top, int pad_bottom, int pad_left, int pad_right,
                 int dil_h, int dil_w, int groups);
  // TF / timm "same" padding: output = ceil(input / stride); the odd pixel of the padding goes to the bottom/right.
  int conv2d_same(int x, int w, int b, int stride_h, int stride_w, int dil_h = 1, int dil_w = 1, int groups = 1);
  // x[N,C,L], w[Cout,Cin/groups,k]: implemented as reshape + conv2d_ex over an H=1 image.
  int conv1d(int x, int w, int b, int stride, int pad, int dil = 1, int groups = 1);
  int conv_transpose2d(int x, int w, int b, int stride_h, int stride_w, int pad_h, int pad_w, int out_pad_h, int out_pad_w,
                       int dil_h, int dil_w, int groups);
  int conv_transpose1d(int x, int w, int b, int stride, int pad, int out_pad = 0, int dil = 1, int groups = 1);
  int maxpool2(int x);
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
