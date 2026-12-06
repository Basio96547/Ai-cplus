#include "runtime/executor.h"

#include <stdexcept>

#include "backends/cpu/kernels.h"
#include "backends/cpu/kernels_tensor.h"
#include "core/tensor_ops.h"
#include "backends/cpu/kernels_conv.h"
#include "backends/cpu/kernels_index.h"
#include "core/index_ops.h"
#include "backends/cpu/kernels_vision.h"
#include "backends/cpu/kernels_loss.h"
#include "backends/cpu/kernels_ctc.h"
#include "backends/cpu/kernels_rnn.h"
#include "backends/cpu/kernels_xattn.h"
#include "core/xattn.h"
#include "backends/cpu/kernels_encoder.h"

namespace aic {

Program compile(Graph g, int loss, std::vector<int> extra_keep, int64_t align_floats, bool with_backward) {
  Program p;
  GradResult gr;
  if (with_backward) gr = build_backward(g, loss);
  p.loss = loss;
  p.param_grads = std::move(gr.param_grads);
  std::vector<int> keep{loss};
  keep.insert(keep.end(), extra_keep.begin(), extra_keep.end());
  for (auto& pg : p.param_grads) keep.push_back(pg.second);
  p.plan = plan_memory(g, keep, align_floats);
  p.graph = std::move(g);
  return p;
}

Executor::Executor(Program p) : prog_(std::move(p)) {
  arena_.assign(prog_.plan.arena_floats, 0.0f);
  ext_.resize(prog_.graph.size());
  for (size_t i = 0; i < prog_.graph.size(); ++i) {
    const Node& n = prog_.graph.node(static_cast<int>(i));
    if (n.op == Op::Input || n.op == Op::Param) ext_[i] = Tensor(n.shape);
  }
}

float* Executor::ptr(int id) {
  const Node& n = prog_.graph.node(id);
  if (n.op == Op::Input || n.op == Op::Param) return ext_[static_cast<size_t>(id)].data();
  return arena_.data() + prog_.plan.offset[static_cast<size_t>(id)];
}
const float* Executor::ptr(int id) const { return const_cast<Executor*>(this)->ptr(id); }

Tensor& Executor::param(int node) {
  if (prog_.graph.node(node).op != Op::Param) throw std::invalid_argument("executor: not a param");
  return ext_[static_cast<size_t>(node)];
}

void Executor::set_input(int node, const Tensor& t) {
  if (prog_.graph.node(node).op != Op::Input) throw std::invalid_argument("executor: not an input");
  if (t.shape() != prog_.graph.node(node).shape) throw std::invalid_argument("executor: input shape mismatch");
  validate_index_input(prog_.graph, node, t);  // ids / masks of the index ops: reject bad values here, not inside a kernel
  ext_[static_cast<size_t>(node)] = t;
}

float Executor::loss() const { return *ptr(prog_.loss); }
const float* Executor::value(int node) const { return ptr(node); }

void Executor::run() {
  namespace K = cpu::k;
  const Graph& g = prog_.graph;
  for (int id = 0; id < static_cast<int>(g.size()); ++id) {
    const Node& n = g.node(id);
    if (n.op == Op::Input || n.op == Op::Param) continue;
    float* out = ptr(id);
    auto in = [&](int i) { return ptr(n.in[static_cast<size_t>(i)]); };
    auto shp = [&](int i) -> const std::vector<int64_t>& { return g.node(n.in[static_cast<size_t>(i)]).shape; };
    const int64_t cnt = numel_of(n.shape);
    auto conv_dims = [&](const std::vector<int64_t>& xs, const std::vector<int64_t>& ws, const std::vector<int64_t>& ys, int pad) {
      return K::ConvDims{xs[0], xs[1], xs[2], xs[3], ws[0], ws[2], ws[3], pad, ys[2], ys[3]};
    };
    switch (n.op) {
      case Op::MatMul: {
        const auto& sa = shp(0);
        const bool ta = n.attr[0];
        const int64_t Kdim = ta ? sa[0] : sa[1];
        K::gemm(in(0), in(1), out, n.shape[0], Kdim, n.shape[1], ta, n.attr[1]);
        break;
      }
      case Op::AddBias: K::add_bias(in(0), in(1), out, n.shape[0], n.shape[1]); break;
      case Op::Relu: K::relu(in(0), out, cnt); break;
      case Op::Tanh: K::tanh_fwd(in(0), out, cnt); break;
      case Op::Reshape: K::copy(in(0), out, cnt); break;
      case Op::Conv2d: K::conv2d(in(0), in(1), in(2), out, conv_dims(shp(0), shp(1), n.shape, n.attr[0])); break;
      // ---- conv ----
      case Op::Conv2dEx: case Op::ConvTranspose2d: case Op::Conv2dExGradX: case Op::Conv2dExGradW: case Op::Conv2dExGradB: {
        const float* ins[3] = {in(0), n.in.size() > 1 ? in(1) : nullptr, n.in.size() > 2 ? in(2) : nullptr};
        K::conv_run_node(g, id, ins, out);
        break;
      }
      case Op::MaxPool2: { const auto& s = shp(0); K::maxpool2(in(0), out, s[0], s[1], s[2], s[3]); break; }
      // ---- vision ----
      case Op::MaxPool2d: case Op::AvgPool2d: case Op::AdaptiveAvgPool2d: case Op::BatchNormInfer: case Op::BatchNormTrain:
      case Op::BatchNormStats: case Op::GroupNorm: case Op::UpsampleNearest2d: case Op::UpsampleBilinear2d:
      case Op::PixelShuffle: case Op::PixelUnshuffle: case Op::Pad2d: case Op::MaxPool2dGrad: case Op::AvgPool2dGrad:
      case Op::AdaptiveAvgPool2dGrad: case Op::ChannelSum: case Op::BatchNormInferGradX: case Op::BatchNormInferGradGamma:
      case Op::BatchNormTrainGradX: case Op::BatchNormTrainGradGamma: case Op::GroupNormGradX: case Op::GroupNormGradGamma:
      case Op::UpsampleNearest2dGrad: case Op::UpsampleBilinear2dGrad: case Op::Pad2dGrad: {
        const float* ins[8] = {};
        for (size_t i = 0; i < n.in.size() && i < 8; ++i) ins[i] = ptr(n.in[i]);
        K::run_vision(g, n, ins, out);
        break;
      }
      case Op::SoftmaxCE: *out = K::softmax_ce(in(0), in(1), shp(0)[0], shp(0)[1]); break;
      case Op::Mse: *out = K::mse(in(0), in(1), numel_of(shp(0))); break;
      case Op::Add: K::add(in(0), in(1), out, cnt); break;
      case Op::SumRows: K::sum_rows(in(0), out, shp(0)[0], shp(0)[1]); break;
      case Op::ReluGrad: K::relu_grad(in(0), in(1), out, cnt); break;
      case Op::TanhGrad: K::tanh_grad(in(0), in(1), out, cnt); break;
      case Op::Conv2dGradX: K::conv2d_gx(in(0), in(1), out, conv_dims(n.shape, shp(0), shp(1), n.attr[0])); break;
      case Op::Conv2dGradW: K::conv2d_gw(in(0), in(1), out, conv_dims(shp(0), n.shape, shp(1), n.attr[0])); break;
      case Op::Conv2dGradB: { const auto& s = shp(0); K::conv2d_gb(in(0), out, K::ConvDims{s[0], 0, 0, 0, s[1], 0, 0, 0, s[2], s[3]}); break; }
      case Op::MaxPool2Grad: { const auto& s = shp(0); K::maxpool2_grad(in(0), in(1), out, s[0], s[1], s[2], s[3]); break; }
      case Op::SoftmaxCEGrad: K::softmax_ce_grad(in(0), in(1), out, shp(0)[0], shp(0)[1]); break;
      case Op::MseGrad: K::mse_grad(in(0), in(1), out, cnt); break;
      // ---- loss ----
      case Op::L2Normalize: case Op::BceWithLogits: case Op::SoftmaxCELS: case Op::KlDivLogits: case Op::ContrastiveCE:
      case Op::TripletLoss: case Op::HuberLoss: case Op::CosineEmbedLoss: case Op::SeqLogprob: case Op::DpoLoss:
      case Op::L2NormalizeGrad: case Op::BceWithLogitsGrad: case Op::SoftmaxCELSGrad: case Op::KlDivLogitsGrad: case Op::ContrastiveCEGrad:
      case Op::TripletLossGrad: case Op::HuberLossGrad: case Op::CosineEmbedLossGrad: case Op::SeqLogprobGrad: case Op::DpoLossGrad: {
        const float* ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        cpu::run_loss_node(g, n, ins, out);
        break;
      }
      // ---- ctc ----
      case Op::CtcLoss: case Op::CtcLossGrad: {
        const float* ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        cpu::run_ctc_node(g, n, ins, out);
        break;
      }
      // ---- rnn ----
      case Op::RnnSeq: case Op::RnnSeqGrad: {
        const float* ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        cpu::run_rnn_node(g, n, ins, out);
        break;
      }
      case Op::Mul: K::mul(in(0), in(1), out, cnt); break;
      case Op::Scale: K::scale(in(0), n.fattr, out, cnt); break;
      case Op::Silu: K::silu(in(0), out, cnt); break;
      case Op::SiluGrad: K::silu_grad(in(0), in(1), out, cnt); break;
      // ---- tensor ----
      AIC_TENSOR_OP_CASES {
        const float* small[4];
        std::vector<const float*> many;  // only Concat can have more than 4 inputs
        const float** ins = small;
        if (n.in.size() > 4) { many.resize(n.in.size()); ins = many.data(); }
        for (size_t k = 0; k < n.in.size(); ++k) ins[k] = in(static_cast<int>(k));
        K::run_tensor_op(g, n, ins, out);
        break;
      }
      case Op::RmsNorm: K::rmsnorm(in(0), in(1), out, n.shape[0], n.shape[1], n.fattr); break;
      case Op::RmsNormGradX: K::rmsnorm_gx(in(0), in(1), in(2), out, n.shape[0], n.shape[1], n.fattr); break;
      case Op::RmsNormGradW: K::rmsnorm_gw(in(0), in(1), out, shp(0)[0], shp(0)[1], n.fattr); break;
      case Op::Rope: K::rope(in(0), out, n.shape[0], n.attr[0], n.attr[1], n.attr[2], n.fattr, n.attr[3] != 0, rope_scaling_unpack(n.attr + 4)); break;
      case Op::RopePos: K::rope_pos(in(0), in(1), out, n.shape[0], n.attr[0], n.attr[1], n.fattr, rope_scaling_unpack(n.attr + 4)); break;
      case Op::KVWrite: K::kv_write(in(2), in(3), in(4), ptr(n.in[0]), ptr(n.in[1]), shp(2)[1]); out[0] = 0.0f; break;
      case Op::AttnDecode: K::attn_decode(in(0), in(1), in(2), in(3), out, n.attr[1], n.attr[2], n.attr[3]); break;
      case Op::Embedding: K::embedding(in(0), in(1), out, n.shape[0], n.shape[1]); break;
      case Op::LayerNorm: K::layernorm(in(0), in(1), in(2), out, n.shape[0], n.shape[1], n.fattr); break;
      case Op::Gelu: K::gelu(in(0), out, cnt); break;
      case Op::AttnBidir: K::attn_bidir(in(0), in(1), in(2), in(3), out, K::BidirDims{n.shape[0], n.attr[0], n.attr[1], n.attr[2]}); break;
      // ---- index ----
      case Op::GatherRows: K::gather_rows(in(0), in(1), out, shp(0)[0], n.shape[0], n.shape[1]); break;
      case Op::ScatterAdd: K::scatter_add(in(0), in(1), out, shp(0)[0], n.shape[0], n.shape[1]); break;
      case Op::SegmentSoftmax: K::segment_softmax(in(0), in(1), out, n.shape[0], n.shape[1], n.attr[0]); break;
      case Op::SegmentSoftmaxGrad: K::segment_softmax_grad(in(0), in(1), in(2), out, n.shape[0], n.shape[1], n.attr[0]); break;
      case Op::SegmentMax: K::segment_max(in(0), in(1), out, shp(0)[0], n.shape[1], n.shape[0]); break;
      case Op::SegmentMaxGrad: K::segment_max_grad(in(0), in(1), in(2), out, n.shape[0], n.shape[1], n.attr[0]); break;
      case Op::MaskedFill: K::masked_fill(in(0), in(1), n.fattr, out, cnt, n.attr[0]); break;
      case Op::Where: K::where_select(in(0), in(1), in(2), out, cnt, n.attr[0]); break;
      case Op::MaskKeep: K::mask_keep(in(0), in(1), out, cnt, n.attr[0], n.attr[1] != 0); break;
      case Op::Attention: case Op::AttnLse: case Op::AttnRowDot: case Op::AttnGradQ: case Op::AttnGradK: case Op::AttnGradV: {
        // every attention op carries (T, H, KV, D); R is the row count of q (the first input, or dO for row-dot)
        const int64_t R = shp(0)[0];
        const K::AttnDims d{R, n.attr[0], n.attr[1], n.attr[2], n.attr[3]};
        switch (n.op) {
          case Op::Attention: K::attn_fwd(in(0), in(1), in(2), out, d); break;
          case Op::AttnLse: K::attn_lse(in(0), in(1), out, d); break;
          case Op::AttnRowDot: K::attn_rowdot(in(0), in(1), out, d); break;
          case Op::AttnGradQ: K::attn_gq(in(0), in(1), in(2), in(3), in(4), in(5), out, d); break;
          case Op::AttnGradK: K::attn_gk(in(0), in(1), in(2), in(3), in(4), in(5), out, d); break;
          default: K::attn_gv(in(0), in(1), in(2), in(3), out, d); break;
        }
        break;
      }
      AIC_XATTN_OP_CASES {  // ---- xattn ----
        const float* ins[8] = {};
        for (size_t k = 0; k < n.in.size() && k < 8; ++k) ins[k] = in(static_cast<int>(k));
        cpu::run_xattn_node(n, ins, out);
        break;
      }
      // ---- encoder backward ----
      case Op::LayerNormGradX: K::layernorm_gx(in(0), in(1), in(2), out, n.shape[0], n.shape[1], n.fattr); break;
      case Op::LayerNormGradGamma: K::layernorm_gw(in(0), in(1), out, shp(0)[0], shp(0)[1], n.fattr); break;
      case Op::GeluGrad: K::gelu_grad(in(0), in(1), out, cnt); break;
      case Op::AttnBidirLse: case Op::AttnBidirGradQ: case Op::AttnBidirGradK: case Op::AttnBidirGradV: {
        const K::BidirDims d{shp(0)[0], n.attr[0], n.attr[1], n.attr[2]};
        switch (n.op) {
          case Op::AttnBidirLse: K::attn_bidir_lse(in(0), in(1), in(2), out, d); break;
          case Op::AttnBidirGradQ: K::attn_bidir_gq(in(0), in(1), in(2), in(3), in(4), in(5), in(6), out, d); break;
          case Op::AttnBidirGradK: K::attn_bidir_gk(in(0), in(1), in(2), in(3), in(4), in(5), in(6), out, d); break;
          default: K::attn_bidir_gv(in(0), in(1), in(2), in(3), in(4), out, d); break;
        }
        break;
      }
      default: throw std::logic_error("executor: unhandled op");
    }
  }
}

}  // namespace aic
