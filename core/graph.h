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
  // ---- index ---- gather / scatter / segment / mask ops (rules and padding convention: core/index_ops.h)
  GatherRows,   // x[N,F], idx[E] (Input of float ids) -> [E,F]; a negative id gives a zero row
  ScatterAdd,   // src[E,F], idx[E] -> [n_out,F], row r = sum of the src rows whose id is r; shape[0] = n_out
  SegmentSoftmax, // scores[E,H], seg[E] -> [E,H], softmax over the entries sharing a segment id, per column; attrs: a0 = n_seg
  SegmentMax,   // src[E,F], seg[E] -> [n_seg,F], max over each segment (empty segments give 0)
  MaskedFill,   // x, mask (Input of 0/1) -> x with the masked positions replaced by fattr; attrs: a0 = inner (mask[i / inner])
  Where,        // mask, a, b -> mask ? a : b; attrs: a0 = inner (mask[i / inner])
  // index backward-only ops
  SegmentSoftmaxGrad, // (y, dy, seg); attrs: a0 = n_seg
  SegmentMaxGrad,     // (src, seg, dy) -> [E,F]: dy of a segment goes to its first maximal entry; attrs: a0 = n_seg
  MaskKeep,           // (mask, dy): dy where mask != 0 (a1 = 1) or where mask == 0 (a1 = 0), else 0; attrs: a0 = inner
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
  // ---- index ---- (idx / seg / mask must be Inputs; see core/index_ops.h for the id and padding rules)
  int gather_rows(int x, int idx);
  int scatter_add(int src, int idx, int n_out);
  int index_add_rows(int base, int src, int idx);  // base + scatter_add(src, idx, rows of base) (torch index_add_)
  int segment_softmax(int scores, int seg, int n_seg);
  int segment_max(int src, int seg, int n_seg);
  int masked_fill(int x, int mask, float value);   // mask: x's shape, or [rows] to mask whole rows
  int where(int mask, int a, int b);               // mask: a's shape, or [rows]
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
