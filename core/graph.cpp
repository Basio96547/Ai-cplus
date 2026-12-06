#include "core/graph.h"

#include <limits>
#include <stdexcept>

#include "core/index_ops.h"
#include "core/tensor.h"
#include "core/tensor_ops.h"
#include "core/xattn.h"

namespace aic {

const char* op_name(Op op) {
  switch (op) {
    case Op::Input: return "Input";            case Op::Param: return "Param";
    case Op::MatMul: return "MatMul";          case Op::AddBias: return "AddBias";
    case Op::Relu: return "Relu";              case Op::Tanh: return "Tanh";
    case Op::Conv2d: return "Conv2d";          case Op::MaxPool2: return "MaxPool2";
    // ---- conv ----
    case Op::Conv2dEx: return "Conv2dEx";      case Op::ConvTranspose2d: return "ConvTranspose2d";
    case Op::Conv2dExGradX: return "Conv2dExGradX"; case Op::Conv2dExGradW: return "Conv2dExGradW";
    case Op::Conv2dExGradB: return "Conv2dExGradB";
    // ---- vision ----
    case Op::MaxPool2d: return "MaxPool2d";    case Op::AvgPool2d: return "AvgPool2d";
    case Op::AdaptiveAvgPool2d: return "AdaptiveAvgPool2d";
    case Op::BatchNormInfer: return "BatchNormInfer";  case Op::BatchNormTrain: return "BatchNormTrain";
    case Op::BatchNormStats: return "BatchNormStats";  case Op::GroupNorm: return "GroupNorm";
    case Op::UpsampleNearest2d: return "UpsampleNearest2d";  case Op::UpsampleBilinear2d: return "UpsampleBilinear2d";
    case Op::PixelShuffle: return "PixelShuffle";      case Op::PixelUnshuffle: return "PixelUnshuffle";
    case Op::Pad2d: return "Pad2d";                    case Op::MaxPool2dGrad: return "MaxPool2dGrad";
    case Op::AvgPool2dGrad: return "AvgPool2dGrad";    case Op::AdaptiveAvgPool2dGrad: return "AdaptiveAvgPool2dGrad";
    case Op::ChannelSum: return "ChannelSum";
    case Op::BatchNormInferGradX: return "BatchNormInferGradX";  case Op::BatchNormInferGradGamma: return "BatchNormInferGradGamma";
    case Op::BatchNormTrainGradX: return "BatchNormTrainGradX";  case Op::BatchNormTrainGradGamma: return "BatchNormTrainGradGamma";
    case Op::GroupNormGradX: return "GroupNormGradX";            case Op::GroupNormGradGamma: return "GroupNormGradGamma";
    case Op::UpsampleNearest2dGrad: return "UpsampleNearest2dGrad";  case Op::UpsampleBilinear2dGrad: return "UpsampleBilinear2dGrad";
    case Op::Pad2dGrad: return "Pad2dGrad";
    case Op::Reshape: return "Reshape";
    case Op::Mul: return "Mul";                case Op::Scale: return "Scale";
    case Op::Silu: return "Silu";              case Op::RmsNorm: return "RmsNorm";
    // ---- tensor ----
    AIC_TENSOR_OP_CASES return tensor_op_name(op);
    case Op::Rope: return "Rope";              case Op::Attention: return "Attention";
    case Op::Embedding: return "Embedding";    case Op::SiluGrad: return "SiluGrad";
    // ---- index ----
    case Op::GatherRows: return "GatherRows";  case Op::ScatterAdd: return "ScatterAdd";
    case Op::SegmentSoftmax: return "SegmentSoftmax"; case Op::SegmentMax: return "SegmentMax";
    case Op::MaskedFill: return "MaskedFill";  case Op::Where: return "Where";
    case Op::SegmentSoftmaxGrad: return "SegmentSoftmaxGrad"; case Op::SegmentMaxGrad: return "SegmentMaxGrad";
    case Op::MaskKeep: return "MaskKeep";
    case Op::RmsNormGradX: return "RmsNormGradX"; case Op::RmsNormGradW: return "RmsNormGradW";
    case Op::AttnLse: return "AttnLse";        case Op::AttnRowDot: return "AttnRowDot";
    case Op::AttnGradQ: return "AttnGradQ";    case Op::AttnGradK: return "AttnGradK";
    case Op::AttnGradV: return "AttnGradV";        case Op::SoftmaxCE: return "SoftmaxCE";
    case Op::Mse: return "Mse";                case Op::Add: return "Add";
    case Op::SumRows: return "SumRows";        case Op::ReluGrad: return "ReluGrad";
    case Op::TanhGrad: return "TanhGrad";      case Op::Conv2dGradX: return "Conv2dGradX";
    case Op::Conv2dGradW: return "Conv2dGradW"; case Op::Conv2dGradB: return "Conv2dGradB";
    case Op::MaxPool2Grad: return "MaxPool2Grad"; case Op::SoftmaxCEGrad: return "SoftmaxCEGrad";
    case Op::MseGrad: return "MseGrad";
    // ---- loss ----
    case Op::L2Normalize: return "L2Normalize";            case Op::BceWithLogits: return "BceWithLogits";
    case Op::SoftmaxCELS: return "SoftmaxCELS";            case Op::KlDivLogits: return "KlDivLogits";
    case Op::ContrastiveCE: return "ContrastiveCE";        case Op::TripletLoss: return "TripletLoss";
    case Op::HuberLoss: return "HuberLoss";                case Op::CosineEmbedLoss: return "CosineEmbedLoss";
    case Op::SeqLogprob: return "SeqLogprob";              case Op::DpoLoss: return "DpoLoss";
    case Op::L2NormalizeGrad: return "L2NormalizeGrad";    case Op::BceWithLogitsGrad: return "BceWithLogitsGrad";
    case Op::SoftmaxCELSGrad: return "SoftmaxCELSGrad";    case Op::KlDivLogitsGrad: return "KlDivLogitsGrad";
    case Op::ContrastiveCEGrad: return "ContrastiveCEGrad"; case Op::TripletLossGrad: return "TripletLossGrad";
    case Op::HuberLossGrad: return "HuberLossGrad";        case Op::CosineEmbedLossGrad: return "CosineEmbedLossGrad";
    case Op::SeqLogprobGrad: return "SeqLogprobGrad";      case Op::DpoLossGrad: return "DpoLossGrad";
    case Op::RopePos: return "RopePos";        case Op::KVWrite: return "KVWrite";
    case Op::AttnDecode: return "AttnDecode";
    case Op::LayerNorm: return "LayerNorm";    case Op::Gelu: return "Gelu";
    case Op::AttnBidir: return "AttnBidir";
    case Op::CtcLoss: return "CtcLoss";        case Op::CtcLossGrad: return "CtcLossGrad";
    case Op::RnnSeq: return "RnnSeq";          case Op::RnnSeqGrad: return "RnnSeqGrad";
    AIC_XATTN_OP_CASES return xattn_op_name(op);  // ---- xattn ----
    // ---- encoder backward ----
    case Op::LayerNormGradX: return "LayerNormGradX";    case Op::LayerNormGradGamma: return "LayerNormGradGamma";
    case Op::GeluGrad: return "GeluGrad";                case Op::AttnBidirLse: return "AttnBidirLse";
    case Op::AttnBidirGradQ: return "AttnBidirGradQ";    case Op::AttnBidirGradK: return "AttnBidirGradK";
    case Op::AttnBidirGradV: return "AttnBidirGradV";
  }
  return "?";
}

static void require(bool ok, const char* msg) {
  if (!ok) throw std::invalid_argument(msg);
}

static std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
// The encoder-op builders report with the offending shapes in the message (std::runtime_error).
static void require_rt(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}
// Looks an argument up, naming the op and the argument if the id is not a node of this graph.
static const Node& arg_node(const Graph& g, int id, const char* op, const char* arg) {
  require_rt(id >= 0 && static_cast<size_t>(id) < g.size(), std::string(op) + ": " + arg + " is not a node of this graph (id " + std::to_string(id) + ")");
  return g.node(id);
}

int Graph::add_node(Op op, std::vector<int> in, std::vector<int64_t> shape, int a0, int a1) {
  for (int i : in) require(i >= 0 && static_cast<size_t>(i) < nodes_.size(), "graph: input refers to a later or missing node");
  Node n;
  n.op = op;
  n.in = std::move(in);
  n.shape = std::move(shape);
  n.attr[0] = a0;
  n.attr[1] = a1;
  nodes_.push_back(std::move(n));
  return static_cast<int>(nodes_.size()) - 1;
}

int Graph::add_node(Op op, std::vector<int> in, std::vector<int64_t> shape, std::initializer_list<int> attrs, float fattr) {
  int id = add_node(op, std::move(in), std::move(shape));
  Node& n = nodes_[static_cast<size_t>(id)];
  size_t i = 0;
  for (int a : attrs) { require(i < 8, "graph: too many attributes"); n.attr[i++] = a; }
  n.fattr = fattr;
  return id;
}

int Graph::input(std::vector<int64_t> shape, std::string name) {
  int id = add_node(Op::Input, {}, std::move(shape));
  nodes_[static_cast<size_t>(id)].name = std::move(name);
  return id;
}

int Graph::param(std::vector<int64_t> shape, std::string name, bool trainable) {
  int id = add_node(Op::Param, {}, std::move(shape));
  nodes_[static_cast<size_t>(id)].name = std::move(name);
  nodes_[static_cast<size_t>(id)].trainable = trainable;
  return id;
}

int Graph::matmul(int a, int b, bool ta, bool tb) {
  const auto& sa = node(a).shape;
  const auto& sb = node(b).shape;
  require(sa.size() == 2 && sb.size() == 2, "matmul: rank must be 2");
  const int64_t M = ta ? sa[1] : sa[0], K = ta ? sa[0] : sa[1];
  const int64_t K2 = tb ? sb[1] : sb[0], N = tb ? sb[0] : sb[1];
  require(K == K2, "matmul: inner dimensions differ");
  return add_node(Op::MatMul, {a, b}, {M, N}, ta, tb);
}

int Graph::add_bias(int x, int bias) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2 && node(bias).shape.size() == 1 && node(bias).shape[0] == sx[1], "add_bias: shape mismatch");
  return add_node(Op::AddBias, {x, bias}, sx);
}

int Graph::relu(int x) { return add_node(Op::Relu, {x}, node(x).shape); }
int Graph::tanh(int x) { return add_node(Op::Tanh, {x}, node(x).shape); }

int Graph::conv2d(int x, int w, int b, int pad) {
  const auto& sx = node(x).shape;
  const auto& sw = node(w).shape;
  require(sx.size() == 4 && sw.size() == 4 && sx[1] == sw[1], "conv2d: shape mismatch");
  require(node(b).shape.size() == 1 && node(b).shape[0] == sw[0], "conv2d: bias shape");
  const int64_t oh = sx[2] + 2 * pad - sw[2] + 1, ow = sx[3] + 2 * pad - sw[3] + 1;
  require(oh > 0 && ow > 0 && pad >= 0, "conv2d: kernel larger than padded input");
  return add_node(Op::Conv2d, {x, w, b}, {sx[0], sw[0], oh, ow}, pad);
}

int Graph::maxpool2(int x) {
  const auto& s = node(x).shape;
  require(s.size() == 4 && s[2] % 2 == 0 && s[3] % 2 == 0, "maxpool2: needs even H and W");
  return add_node(Op::MaxPool2, {x}, {s[0], s[1], s[2] / 2, s[3] / 2});
}

int Graph::reshape(int x, std::vector<int64_t> shape) {
  require(numel_of(shape) == numel_of(node(x).shape), "reshape: element count differs");
  return add_node(Op::Reshape, {x}, std::move(shape));
}

int Graph::add(int a, int b) {
  require(node(a).shape == node(b).shape, "add: shape mismatch");
  return add_node(Op::Add, {a, b}, node(a).shape);
}
int Graph::mul(int a, int b) {
  require(node(a).shape == node(b).shape, "mul: shape mismatch");
  return add_node(Op::Mul, {a, b}, node(a).shape);
}
int Graph::scale(int x, float s) { return add_node(Op::Scale, {x}, node(x).shape, {}, s); }
int Graph::silu(int x) { return add_node(Op::Silu, {x}, node(x).shape); }
int Graph::rmsnorm(int x, int w, float eps) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2 && node(w).shape.size() == 1 && node(w).shape[0] == sx[1], "rmsnorm: shape mismatch");
  return add_node(Op::RmsNorm, {x, w}, sx, {}, eps);
}
int Graph::rope(int x, int T, int nh, int D, float theta, bool inverse, const RopeScaling& scaling) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2 && sx[1] == static_cast<int64_t>(nh) * D && T > 0 && sx[0] % T == 0 && D % 2 == 0, "rope: shape mismatch");
  int a[8] = {T, nh, D, inverse ? 1 : 0};
  rope_scaling_pack(scaling, a + 4);
  return add_node(Op::Rope, {x}, sx, {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]}, theta);
}
int Graph::attention(int q, int k, int v, int T, int H, int KV, int D) {
  const auto& sq = node(q).shape;
  require(sq.size() == 2 && sq[1] == static_cast<int64_t>(H) * D && T > 0 && sq[0] % T == 0 && KV > 0 && H % KV == 0, "attention: bad q shape");
  const std::vector<int64_t> skv{sq[0], static_cast<int64_t>(KV) * D};
  require(node(k).shape == skv && node(v).shape == skv, "attention: k/v shape mismatch");
  return add_node(Op::Attention, {q, k, v}, sq, {T, H, KV, D});
}
int Graph::layer_norm(int x, int gamma, int beta, float eps) {
  const auto& sx = arg_node(*this, x, "layer_norm", "x").shape;
  const auto& sg = arg_node(*this, gamma, "layer_norm", "gamma").shape;
  const auto& sb = arg_node(*this, beta, "layer_norm", "beta").shape;
  require_rt(sx.size() == 2 && sx[1] > 0, "layer_norm: x must be [R,H] with H > 0, got " + shape_str(sx));
  const std::vector<int64_t> sh{sx[1]};
  require_rt(sg == sh, "layer_norm: gamma must be " + shape_str(sh) + " (x is " + shape_str(sx) + "), got " + shape_str(sg));
  require_rt(sb == sh, "layer_norm: beta must be " + shape_str(sh) + " (x is " + shape_str(sx) + "), got " + shape_str(sb));
  require_rt(eps >= 0.0f && eps <= 1e30f, "layer_norm: eps must be finite and >= 0");  // also rejects NaN
  return add_node(Op::LayerNorm, {x, gamma, beta}, sx, {}, eps);
}
int Graph::gelu(int x) { return add_node(Op::Gelu, {x}, arg_node(*this, x, "gelu", "x").shape); }
int Graph::attn_bidir(int q, int k, int v, int lens, int T, int H, int D) {
  require_rt(T > 0 && H > 0 && D > 0, "attn_bidir: T, H and D must be positive");
  const auto& sq = arg_node(*this, q, "attn_bidir", "q").shape;
  const auto& sk = arg_node(*this, k, "attn_bidir", "k").shape;
  const auto& sv = arg_node(*this, v, "attn_bidir", "v").shape;
  const auto& sl = arg_node(*this, lens, "attn_bidir", "lens").shape;
  require_rt(sq.size() == 2 && sq[1] == static_cast<int64_t>(H) * D, "attn_bidir: q must be [B*T, H*D] = [?," + std::to_string(static_cast<int64_t>(H) * D) + "], got " + shape_str(sq));
  require_rt(sq[0] > 0 && sq[0] % T == 0, "attn_bidir: q has " + std::to_string(sq[0]) + " rows, not a positive multiple of T=" + std::to_string(T));
  require_rt(sk == sq && sv == sq, "attn_bidir: k and v must have q's shape " + shape_str(sq) + ", got " + shape_str(sk) + " and " + shape_str(sv));
  const std::vector<int64_t> want{sq[0] / T};
  require_rt(sl == want, "attn_bidir: lens must be " + shape_str(want) + " (one count per sequence), got " + shape_str(sl));
  return add_node(Op::AttnBidir, {q, k, v, lens}, sq, {T, H, D});
}
int Graph::rope_pos(int x, int pos, int nh, int D, float theta, const RopeScaling& scaling) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2 && sx[1] == static_cast<int64_t>(nh) * D && D % 2 == 0 && node(pos).shape == std::vector<int64_t>{1}, "rope_pos: shape mismatch");
  int a[8] = {nh, D};
  rope_scaling_pack(scaling, a + 4);
  return add_node(Op::RopePos, {x, pos}, sx, {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]}, theta);
}
int Graph::kv_write(int kc, int vc, int k, int v, int pos) {
  const auto& sc = node(kc).shape;
  require(sc.size() == 2 && node(vc).shape == sc && node(k).shape == std::vector<int64_t>{1, sc[1]} && node(v).shape == node(k).shape &&
          node(pos).shape == std::vector<int64_t>{1} && node(kc).op == Op::Input && node(vc).op == Op::Input, "kv_write: shape mismatch");
  return add_node(Op::KVWrite, {kc, vc, k, v, pos}, {1});
}
int Graph::attn_decode(int q, int kc, int vc, int pos, int dep, int H, int KV, int D) {
  const auto& sq = node(q).shape; const auto& sc = node(kc).shape;
  require(sq == std::vector<int64_t>{1, static_cast<int64_t>(H) * D} && sc.size() == 2 && sc[1] == static_cast<int64_t>(KV) * D && node(vc).shape == sc &&
          KV > 0 && H % KV == 0 && node(pos).shape == std::vector<int64_t>{1}, "attn_decode: shape mismatch");
  return add_node(Op::AttnDecode, {q, kc, vc, pos, dep}, sq, {static_cast<int>(sc[0]), H, KV, D});
}
int Graph::embedding(int table, int ids) {
  require(node(table).shape.size() == 2 && node(ids).shape.size() == 1, "embedding: shape mismatch");
  return add_node(Op::Embedding, {table, ids}, {node(ids).shape[0], node(table).shape[1]});
}

// ---- index ----
// idx / seg / mask tensors must be Inputs so their values can be validated when they are bound (core/index_ops.h).
static void require_index_input(const Graph& g, int id, const char* who, const char* what) {
  const Node& n = g.node(id);
  if (n.op != Op::Input || n.shape.size() != 1)
    throw std::invalid_argument(std::string(who) + ": " + what + " must be a rank-1 Input holding float ids (it is " + op_name(n.op) + " with rank " + std::to_string(n.shape.size()) + ")");
  if (n.shape[0] > kMaxIndexExtent) throw std::invalid_argument(std::string(who) + ": " + what + " is longer than 2^24 entries (float32 ids stop being exact)");
}
static void require_extent(int64_t v, const char* who, const char* what) {
  if (v < 0 || v > kMaxIndexExtent) throw std::invalid_argument(std::string(who) + ": " + what + " " + std::to_string(v) + " is outside [0, 2^24]");
}
static void require_size(const std::vector<int64_t>& shape, const char* who) {
  if (numel_of(shape) > kMaxIndexElems) throw std::invalid_argument(std::string(who) + ": tensor has more than 2^31-1 elements");
}

int Graph::gather_rows(int x, int idx) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2, "gather_rows: x must be rank 2 [N,F]");
  require_index_input(*this, idx, "gather_rows", "idx");
  require_extent(sx[0], "gather_rows", "N =");
  const std::vector<int64_t> out{node(idx).shape[0], sx[1]};
  require_size(out, "gather_rows");
  return add_node(Op::GatherRows, {x, idx}, out);
}

int Graph::scatter_add(int src, int idx, int n_out) {
  const auto& ss = node(src).shape;
  require(ss.size() == 2, "scatter_add: src must be rank 2 [E,F]");
  require_index_input(*this, idx, "scatter_add", "idx");
  require(node(idx).shape[0] == ss[0], "scatter_add: idx must have one id per row of src");
  require_extent(n_out, "scatter_add", "n_out");
  const std::vector<int64_t> out{n_out, ss[1]};
  require_size(out, "scatter_add");
  require_size(ss, "scatter_add");
  return add_node(Op::ScatterAdd, {src, idx}, out, n_out);
}

int Graph::index_add_rows(int base, int src, int idx) {
  require(node(base).shape.size() == 2, "index_add_rows: base must be rank 2 [N,F]");
  require(node(src).shape.size() == 2 && node(src).shape[1] == node(base).shape[1], "index_add_rows: src must be [E,F] with the width of base");
  return add(base, scatter_add(src, idx, static_cast<int>(node(base).shape[0])));
}

int Graph::segment_softmax(int scores, int seg, int n_seg) {
  const auto& ss = node(scores).shape;
  require(ss.size() == 2, "segment_softmax: scores must be rank 2 [E,H]");
  require_index_input(*this, seg, "segment_softmax", "seg");
  require(node(seg).shape[0] == ss[0], "segment_softmax: seg must have one id per row of scores");
  require_extent(n_seg, "segment_softmax", "n_seg");
  require_size(ss, "segment_softmax");
  return add_node(Op::SegmentSoftmax, {scores, seg}, ss, n_seg);
}

int Graph::segment_max(int src, int seg, int n_seg) {
  const auto& ss = node(src).shape;
  require(ss.size() == 2, "segment_max: src must be rank 2 [E,F]");
  require_index_input(*this, seg, "segment_max", "seg");
  require(node(seg).shape[0] == ss[0], "segment_max: seg must have one id per row of src");
  require_extent(n_seg, "segment_max", "n_seg");
  const std::vector<int64_t> out{n_seg, ss[1]};
  require_size(out, "segment_max");
  require_size(ss, "segment_max");
  return add_node(Op::SegmentMax, {src, seg}, out, n_seg);
}

// A mask is the shape of the data (inner = 1) or one flag per leading row (inner = elements per row).
static int mask_inner(const Graph& g, int mask, const std::vector<int64_t>& data, const char* who) {
  const Node& m = g.node(mask);
  if (m.op != Op::Input) throw std::invalid_argument(std::string(who) + ": the mask must be an Input holding 0/1 floats (it is " + op_name(m.op) + ")");
  if (m.shape == data) return 1;
  if (m.shape.size() == 1 && data.size() >= 2 && m.shape[0] == data[0]) return data[0] > 0 ? static_cast<int>(numel_of(data) / data[0]) : 1;
  throw std::invalid_argument(std::string(who) + ": mask shape must equal the data shape or be [rows] of the data");
}

int Graph::masked_fill(int x, int mask, float value) {
  require_size(node(x).shape, "masked_fill");
  const int inner = mask_inner(*this, mask, node(x).shape, "masked_fill");
  return add_node(Op::MaskedFill, {x, mask}, node(x).shape, {inner}, value);
}

int Graph::where(int mask, int a, int b) {
  require(node(a).shape == node(b).shape, "where: a and b must have the same shape");
  require_size(node(a).shape, "where");
  const int inner = mask_inner(*this, mask, node(a).shape, "where");
  return add_node(Op::Where, {mask, a, b}, node(a).shape, inner);
}

int Graph::softmax_ce(int logits, int labels) {
  const auto& s = node(logits).shape;
  require(s.size() == 2 && node(labels).shape.size() == 1 && node(labels).shape[0] == s[0], "softmax_ce: shape mismatch");
  return add_node(Op::SoftmaxCE, {logits, labels}, {1});
}

int Graph::mse(int pred, int target) {
  require(node(pred).shape == node(target).shape, "mse: shape mismatch");
  return add_node(Op::Mse, {pred, target}, {1});
}

}  // namespace aic
