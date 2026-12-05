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
  // inference-only encoder ops for BERT / XLM-R (no backward: autodiff throws if it reaches them)
  LayerNorm,    // x[R,H], gamma[H], beta[H]; (x-mean)/sqrt(var+eps)*gamma+beta over the last dim, population variance; fattr = eps
  Gelu,         // exact erf form: 0.5*x*(1+erf(x/sqrt(2)))
  AttnBidir,    // (q,k,v[R,H*D], lens[B]) -> [R,H*D]; bidirectional attention, keys j >= lens[b] masked; attrs: T, H, D
  SoftmaxCE,    // logits[B,C], labels[B] (float class ids) -> scalar mean loss
  Mse,          // pred, target -> scalar
  // ---- loss ----  (definitions and attribute layout: core/graph_loss.h; builders: core/graph_loss.cpp)
  L2Normalize,        // x[R,D] -> rows scaled to unit length (F.normalize); fattr = eps
  BceWithLogits,      // logits, targets[, pos_weight[C]] -> scalar mean over all elements
  SoftmaxCELS,        // logits[R,V], labels[R] -> scalar; cross entropy with label smoothing (labels outside [0,V) ignored)
  KlDivLogits,        // student[R,V], teacher[R,V][, mask[R]] -> scalar; T^2 * KL(teacher || student) on softmax(./T)
  ContrastiveCE,      // S1[B,B][, S2[B,M]] -> scalar; InfoNCE on a similarity matrix (positives on the diagonal of S1)
  TripletLoss,        // anchor, positive, negative [B,D] -> scalar; margin ranking on euclidean or cosine distance
  HuberLoss,          // pred, target -> scalar; Huber / smooth-L1
  CosineEmbedLoss,    // x1[B,D], x2[B,D], y[B] (+1 / -1) -> scalar
  SeqLogprob,         // logits[R,V], labels[R] -> [R/T]: sum over each sequence of log p(label); labels outside [0,V) ignored
  DpoLoss,            // policy / reference sequence log-probs -> scalar (Direct Preference Optimisation)
  // gradient ops: the forward node's attributes are copied, attr[7] = which input the gradient is for
  L2NormalizeGrad,    // (x, dy)
  BceWithLogitsGrad,  // (logits, targets[, pos_weight])
  SoftmaxCELSGrad,    // (logits, labels)
  KlDivLogitsGrad,    // (student, teacher[, mask])
  ContrastiveCEGrad,  // (S1[, S2])
  TripletLossGrad,    // (anchor, positive, negative)
  HuberLossGrad,      // (pred, target)
  CosineEmbedLossGrad,// (x1, x2, y)
  SeqLogprobGrad,     // (logits, labels, dy[R/T])
  DpoLossGrad,        // (the forward op's inputs)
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
  // ---- loss ----  (exact definitions: core/graph_loss.h; every loss returns a [1] node)
  int l2_normalize(int x, float eps = 1e-12f);
  int bce_with_logits(int logits, int targets, int pos_weight = -1);
  int softmax_ce_ls(int logits, int labels, float smoothing);
  int kl_div_logits(int student, int teacher, float temperature, int mask = -1);
  int info_nce(int a, int b, float temperature, bool symmetric = true);
  int info_nce_bank(int a, int b, int bank, float temperature);
  int triplet_loss(int anchor, int positive, int negative, float margin, bool cosine = false);
  int huber_loss(int pred, int target, float delta);
  int smooth_l1(int pred, int target, float beta);
  int cosine_embedding_loss(int x1, int x2, int y, float margin = 0.0f);
  int seq_logprob(int logits, int labels, int T);
  int dpo_loss(int pi_chosen, int pi_rejected, int ref_chosen, int ref_rejected, float beta, float label_smoothing = 0.0f);
  int dpo_loss_packed(int pi, int ref, float beta, float label_smoothing = 0.0f);
  int add(int a, int b);
  int mul(int a, int b);
  int scale(int x, float s);
  int silu(int x);
  int rmsnorm(int x, int w, float eps);
  int rope(int x, int T, int nh, int D, float theta, bool inverse = false);
  int attention(int q, int k, int v, int T, int H, int KV, int D);
  int embedding(int table, int ids);
  // Encoder (BERT / XLM-R) ops, forward only. These throw std::runtime_error on bad shapes.
  int layer_norm(int x, int gamma, int beta, float eps);
  int gelu(int x);
  // q, k, v: [B*T, H*D]; lens: [B] float counts of valid tokens per sequence (clamped to 0..T when run).
  int attn_bidir(int q, int k, int v, int lens, int T, int H, int D);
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
