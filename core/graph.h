#pragma once
// Static graph IR (SSA: each node produces exactly one tensor, inputs refer to earlier nodes).
// Forward and backward live in the same graph: autodiff (compiler/autodiff.h) appends the
// backward nodes ahead of time, so nothing is recorded at run time.
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "core/rope.h"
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
  // ---- conv ---- (general convolution family, see core/conv_geom.h for the attribute packing)
  Conv2dEx,     // x[N,C,H,W], w[F,C/G,KH,KW], optional b[F] -> [N,F,OH,OW]; attrs: sh, sw, pad_h(top|bottom<<16), pad_w(left|right<<16), dh, dw, G
  ConvTranspose2d, // x[N,Cin,H,W], w[Cin,Cout/G,KH,KW], optional b[Cout] -> [N,Cout,OH,OW]; attrs as Conv2dEx + a7 = out_pad_h | out_pad_w<<16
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
  // ---- tensor ---- (attribute layout of each: core/tensor_ops.h)
  Act, ActGrad, BBin, Reduce, ReduceMaxGrad, Expand, SoftmaxLast, SoftmaxLastGrad,
  Permute, Concat, Slice, PadConst, Flip, Roll, CumSum,
  RmsNorm,      // x[R,H], w[H]; fattr = eps
  Rope,         // x[R, nh*D]; attrs: T, nh, D, inverse, [4..7] = RopeScaling (core/rope.h); fattr = theta (rotate-half layout)
  Attention,    // causal GQA self-attention: q[R,H*D], k[R,KV*D], v[R,KV*D]; attrs: T, H, KV, D
  // inference-only ops for KV-cache decoding (no backward): the caches are Inputs that persist across runs
  RopePos,      // x[R, nh*D], pos[1]; row r sits at position pos[0] + r; attrs: nh, D, [4..7] = RopeScaling; fattr = theta
  KVWrite,      // (kcache[Tmax,KV*D], vcache, k[1,KV*D], v, pos[1]) -> [1] dummy; writes row pos[0] of both caches
  AttnDecode,   // (q[1,H*D], kcache, vcache, pos[1], dep) -> [1,H*D]; attends to cache rows 0..pos[0]; attrs: Tmax, H, KV, D
  Embedding,    // table[V,H], ids[R] (float class ids) -> [R,H]; table must be frozen
  // encoder ops for BERT / XLM-R; their backward rules are in compiler/autodiff_encoder.cpp (grad ops at the end of this enum)
  LayerNorm,    // x[R,H], gamma[H], beta[H]; (x-mean)/sqrt(var+eps)*gamma+beta over the last dim, population variance; fattr = eps
  Gelu,         // exact erf form: 0.5*x*(1+erf(x/sqrt(2)))
  AttnBidir,    // (q,k,v[R,H*D], lens[B]) -> [R,H*D]; bidirectional attention, keys j >= lens[b] masked; attrs: T, H, D
  // ---- index ---- gather / scatter / segment / mask ops (rules and padding convention: core/index_ops.h)
  GatherRows,   // x[N,F], idx[E] (Input of float ids) -> [E,F]; a negative id gives a zero row
  ScatterAdd,   // src[E,F], idx[E] -> [n_out,F], row r = sum of the src rows whose id is r; shape[0] = n_out
  SegmentSoftmax, // scores[E,H], seg[E] -> [E,H], softmax over the entries sharing a segment id, per column; attrs: a0 = n_seg
  SegmentMax,   // src[E,F], seg[E] -> [n_seg,F], max over each segment (empty segments give 0)
  MaskedFill,   // x, mask (Input of 0/1) -> x with the masked positions replaced by fattr; attrs: a0 = inner (mask[i / inner])
  Where,        // mask, a, b -> mask ? a : b; attrs: a0 = inner (mask[i / inner])
  // index backward-only ops
  SegmentSoftmaxGrad, // (y, dy, seg); attrs: a0 = n_seg
  SegmentMaxGrad,     // (src, seg, dy) -> [E,F]: dy of a (segment, column) is split evenly among the entries that attain its maximum (torch amax); attrs: a0 = n_seg
  MaskKeep,           // (mask, dy): dy where mask != 0 (a1 = 1) or where mask == 0 (a1 = 0), else 0; attrs: a0 = inner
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
  // ---- ctc ---- (connectionist temporal classification; definitions and attribute layout: core/graph_ctc.h)
  CtcLoss,      // log_probs[B,T,C], targets[B,S], input_lengths[B], target_lengths[B] -> [B] per-sample loss, or [1] for mean / sum
  CtcLossGrad,  // (log_probs, targets, input_lengths, target_lengths[, dy[B]]) -> gradient w.r.t. log_probs
  // ---- rnn ---- (one direction of an LSTM / GRU layer over the whole sequence as one node; definitions: core/graph_rnn.h)
  RnnSeq,       // (xp[T*B,G*H], w_hh[G*H,H][, b_hh][, h0][, c0][, mask]) -> P[T*B,(G+3)*H]: states, gates and cell values of every step
  RnnSeqGrad,   // (P, w_hh[, c0][, mask], dP) -> D[(T+1)*B, W2]: gradients of the gate pre-activations and of the initial states
  // ---- xattn ---- cross-attention family (q and k/v of different lengths, key padding, optional causal): core/xattn.h
  XAttn, XAttnLse, XAttnRowDot, XAttnGradQ, XAttnGradK, XAttnGradV,
  // ---- encoder backward ---- (kernels: backends/cpu/kernels_encoder.*, backends/adreno/kernels_encoder_src.cpp; rules: compiler/autodiff_encoder.cpp)
  LayerNormGradX,     // (x, gamma, dy) -> dx; fattr = eps
  LayerNormGradGamma, // (x, dy) -> [H] = sum over rows of dy * xhat; fattr = eps (dbeta is SumRows(dy))
  GeluGrad,           // (x, dy) -> dy * gelu'(x), exact erf derivative
  AttnBidirLse,       // (q, k, lens) -> [R*H] log-sum-exp of each query row's masked scores; attrs: T, H, D
  AttnBidirGradQ,     // (q, k, v, lens, lse, dO, rowdot) -> dq; attrs: T, H, D (rowdot = AttnRowDot(dO, O) with attrs T, H, H, D)
  AttnBidirGradK,     // (q, k, v, lens, lse, dO, rowdot) -> dk (exactly 0 on padded key rows)
  AttnBidirGradV,     // (q, k, lens, lse, dO) -> dv (exactly 0 on padded key rows)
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
  // ---- tensor ---- (shape rules and errors: core/graph_tensor.cpp; at most 5 dimensions, no zero-sized dimension)
  // activations
  int sigmoid(int x);
  int hardsigmoid(int x);                 // relu6(x + 3) / 6
  int hardswish(int x);                   // x * relu6(x + 3) / 6
  int relu6(int x);
  int leaky_relu(int x, float slope = 0.01f);
  int gelu_tanh(int x);                   // the tanh approximation ("gelu_pytorch_tanh")
  int quick_gelu(int x);                  // x * sigmoid(1.702 x)
  int softplus(int x, float beta = 1.0f, float threshold = 20.0f);
  int elu(int x, float alpha = 1.0f);
  int mish(int x);
  // elementwise math
  int exp(int x);
  int log(int x);
  int sqrt(int x);
  int rsqrt(int x);
  int neg(int x);
  int abs(int x);
  int square(int x);
  int pow_scalar(int x, float p);
  int clamp(int x, float lo, float hi);
  int sub(int a, int b);                  // same shapes; use bsub to broadcast
  int div(int a, int b);                  // same shapes; use bdiv to broadcast
  // NumPy-broadcasting binary ops (the backward sums the gradient over the broadcast axes)
  int badd(int a, int b);
  int bsub(int a, int b);
  int bmul(int a, int b);
  int bdiv(int a, int b);
  int expand(int x, std::vector<int64_t> shape);  // broadcast copy of x to `shape`
  // shape ops (axes may be negative)
  int permute(int x, std::vector<int> perm);
  int concat(std::vector<int> inputs, int axis);
  int slice(int x, int axis, int64_t start, int64_t length);
  std::vector<int> split(int x, int axis, std::vector<int64_t> sizes);  // slices that tile the axis
  int pad_const(int x, std::vector<std::pair<int64_t, int64_t>> pads, float value = 0.0f);  // (low, high) per axis
  int flip(int x, int axis);
  int roll(int x, int shift, int axis);
  // reductions over `axes` (empty = all axes); with keepdim the reduced axes stay as size 1, otherwise they are
  // removed (a full reduction without keepdim has shape [1]). The gradient of max/min goes to the first extremum.
  int reduce_sum(int x, std::vector<int> axes = {}, bool keepdim = false);
  int reduce_mean(int x, std::vector<int> axes = {}, bool keepdim = false);
  int reduce_max(int x, std::vector<int> axes = {}, bool keepdim = false);
  int reduce_min(int x, std::vector<int> axes = {}, bool keepdim = false);
  int reduce_argmax(int x, std::vector<int> axes = {}, bool keepdim = false);  // row-major index (as float) of the first maximum
  int var(int x, std::vector<int> axes = {}, bool keepdim = false, bool unbiased = false);
  int softmax(int x);                     // over the last axis
  int log_softmax(int x);                 // over the last axis
  int cumsum(int x, int axis, bool reverse = false);
  int rmsnorm(int x, int w, float eps);
  int rope(int x, int T, int nh, int D, float theta, bool inverse = false, const RopeScaling& scaling = {});
  int attention(int q, int k, int v, int T, int H, int KV, int D);
  int embedding(int table, int ids);
  // Encoder (BERT / XLM-R) ops (with backward, see compiler/autodiff_encoder.cpp). These throw std::runtime_error on bad shapes.
  int layer_norm(int x, int gamma, int beta, float eps);
  int gelu(int x);
  // q, k, v: [B*T, H*D]; lens: [B] float counts of valid tokens per sequence (clamped to 0..T when run).
  int attn_bidir(int q, int k, int v, int lens, int T, int H, int D);
  int rope_pos(int x, int pos, int nh, int D, float theta, const RopeScaling& scaling = {});
  // ---- index ---- (idx / seg / mask must be Inputs; see core/index_ops.h for the id and padding rules)
  int gather_rows(int x, int idx);
  int scatter_add(int src, int idx, int n_out);
  int index_add_rows(int base, int src, int idx);  // base + scatter_add(src, idx, rows of base) (torch index_add_)
  int segment_softmax(int scores, int seg, int n_seg);
  int segment_max(int src, int seg, int n_seg);
  int masked_fill(int x, int mask, float value);   // mask: x's shape, or [rows] to mask whole rows
  int where(int mask, int a, int b);               // mask: a's shape, or [rows]
  int kv_write(int kcache, int vcache, int k, int v, int pos);
  int attn_decode(int q, int kcache, int vcache, int pos, int dep, int H, int KV, int D);
  // ---- ctc ---- log_probs[B,T,C] (log_softmax output); targets[B,S] (float class ids, padded), input_lengths[B], target_lengths[B]
  // must be Inputs. reduction: 0 none -> [B], 1 mean (loss / max(target_len,1), averaged over B, like torch) -> [1], 2 sum -> [1].
  int ctc_loss(int log_probs, int targets, int input_lengths, int target_lengths, int blank = 0, int reduction = 1, bool zero_infinity = false);
  // ---- rnn ---- fused LSTM / GRU sequence node, see core/graph_rnn.h (optional inputs: -1 = absent). kind: 0 LSTM, 1 GRU.
  int rnn_seq(int kind, bool reverse, int xp, int w_hh, int b_hh, int h0, int c0, int mask, int T, int B, int H);
  // ---- xattn ---- softmax(q k^T * scale) v per head with q [B*Tq, H*D], k and v [B*Tk, H*D]; lens [B] (float key counts, -1 = no
  // padding mask); causal needs Tq == Tk; scale 0 = 1/sqrt(D). Forward + backward on the CPU and OpenCL executors (core/xattn.h).
  int xattn(int q, int k, int v, int lens, int B, int Tq, int Tk, int H, int D, bool causal = false, float scale = 0.0f);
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
