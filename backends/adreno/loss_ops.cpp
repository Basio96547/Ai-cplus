#include "backends/adreno/loss_ops.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "core/graph_loss.h"
#include "core/tensor.h"

namespace aic {

namespace {
constexpr size_t kLW = 256;  // lanes per work-group of the row kernels (LOSS_LW in kernels_loss_src.cpp)
size_t up(size_t v, size_t m) { return (v + m - 1) / m * m; }
}  // namespace

size_t loss_scratch_floats(const Graph& g, const Node& n) {
  const auto rows = [&](int k) { return static_cast<size_t>(g.node(n.in[static_cast<size_t>(k)]).shape[0]); };
  switch (n.op) {
    // per-row loss + valid flag (+ the valid count for the backward)
    case Op::SoftmaxCELS: case Op::SoftmaxCELSGrad: case Op::KlDivLogits: case Op::KlDivLogitsGrad:
    case Op::TripletLoss: case Op::CosineEmbedLoss: case Op::SeqLogprob:
      return 2 * rows(0) + 4;
    case Op::BceWithLogits: case Op::HuberLoss:
      return static_cast<size_t>(numel_of(g.node(n.in[0]).shape)) + 4;
    case Op::ContrastiveCE: case Op::ContrastiveCEGrad:
      return 2 * rows(0) + 4;
    default: return 0;
  }
}

void launch_loss_node(cl::Device& dev, const Graph& g, const Node& n, cl::cl_mem out, const cl::cl_mem* in, cl::cl_mem sc) {
  const auto shp = [&](int k) -> const std::vector<int64_t>& { return g.node(n.in[static_cast<size_t>(k)]).shape; };
  const int which = n.attr[7];
  const std::vector<size_t> one_group{kLW}, local{kLW};
  const auto groups = [&](int64_t count) { return std::vector<size_t>{static_cast<size_t>(count) * kLW}; };
  const auto flat = [&](int64_t count) { return std::vector<size_t>{up(static_cast<size_t>(count), 64)}; };
  const std::vector<size_t> l64{64};
  // loss = scale * sum(per-row losses) [/ valid rows]
  const auto finish = [&](int count, float scale, int mode) { dev.launch("loss_finish", {count, scale, mode, sc, out}, one_group, local); };

  switch (n.op) {
    case Op::L2Normalize: {
      const int R = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_l2norm_fwd", {R, D, n.fattr, in[0], out}, groups(R), local);
      break;
    }
    case Op::L2NormalizeGrad: {
      const int R = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_l2norm_bwd", {R, D, n.fattr, in[0], in[1], out}, groups(R), local);
      break;
    }
    case Op::BceWithLogits: {
      const int cnt = static_cast<int>(numel_of(shp(0))), C = static_cast<int>(shp(0).back()), has_pw = n.attr[0];
      dev.launch("loss_bce_fwd", {cnt, C, has_pw, in[0], in[1], has_pw ? in[2] : in[0], sc}, flat(cnt), l64);
      finish(cnt, 1.0f / static_cast<float>(cnt), 0);
      break;
    }
    case Op::BceWithLogitsGrad: {
      const int cnt = static_cast<int>(numel_of(shp(0))), C = static_cast<int>(shp(0).back()), has_pw = n.attr[0];
      dev.launch("loss_bce_bwd", {cnt, C, has_pw, which, in[0], in[1], has_pw ? in[2] : in[0], out}, flat(cnt), l64);
      break;
    }
    case Op::SoftmaxCELS: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]);
      dev.launch("loss_cels_row", {R, V, n.fattr, in[0], in[1], sc}, groups(R), local);
      finish(R, 1.0f, 1);
      break;
    }
    case Op::SoftmaxCELSGrad: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]);
      dev.launch("loss_count", {R, V, 0, in[1], sc, 2 * R}, one_group, local);
      dev.launch("loss_cels_bwd", {R, V, n.fattr, in[0], in[1], sc, 2 * R, out}, groups(R), local);
      break;
    }
    case Op::KlDivLogits: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]), has_mask = n.attr[0];
      dev.launch("loss_kl_row", {R, V, 1.0f / n.fattr, has_mask, in[0], in[1], has_mask ? in[2] : in[0], sc}, groups(R), local);
      finish(R, n.fattr * n.fattr, 1);
      break;
    }
    case Op::KlDivLogitsGrad: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]), has_mask = n.attr[0];
      dev.launch("loss_count", {R, V, has_mask ? 1 : 2, has_mask ? in[2] : in[0], sc, 2 * R}, one_group, local);
      dev.launch("loss_kl_bwd", {R, V, 1.0f / n.fattr, n.fattr, has_mask, in[0], in[1], has_mask ? in[2] : in[0], sc, 2 * R, out}, groups(R), local);
      break;
    }
    case Op::ContrastiveCE: case Op::ContrastiveCEGrad: {
      const int B = static_cast<int>(shp(0)[0]), sym = n.attr[0], has_bank = n.attr[1];
      const int M = has_bank ? static_cast<int>(shp(1)[1]) : 0;
      const cl::cl_mem S2 = has_bank ? in[1] : in[0];
      const int fwd = n.op == Op::ContrastiveCE ? 1 : 0;  // 1: scratch gets the loss terms lse - S_ii, 0: the log-sum-exps
      if (n.op == Op::ContrastiveCEGrad && which == 1) {  // only the bank rows' log-sum-exps are needed
        dev.launch("loss_cce_rowlse", {B, M, has_bank, 0, in[0], S2, sc}, groups(B), local);
        dev.launch("loss_cce_grad2", {B, M, sym, S2, sc, out}, flat(static_cast<int64_t>(B) * M), l64);
        break;
      }
      dev.launch("loss_cce_rowlse", {B, M, has_bank, fwd, in[0], S2, sc}, groups(B), local);
      if (sym) dev.launch("loss_cce_collse", {B, fwd, in[0], sc}, groups(B), local);
      if (n.op == Op::ContrastiveCE) dev.launch("loss_cce_finish", {B, sym, sc, out}, one_group, local);
      else dev.launch("loss_cce_grad1", {B, sym, in[0], sc, out}, flat(static_cast<int64_t>(B) * B), l64);
      break;
    }
    case Op::TripletLoss: {
      const int B = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_triplet_row", {B, D, n.fattr, n.attr[0], in[0], in[1], in[2], sc}, groups(B), local);
      finish(B, 1.0f / static_cast<float>(B), 0);
      break;
    }
    case Op::TripletLossGrad: {
      const int B = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_triplet_bwd", {B, D, n.fattr, n.attr[0], which, in[0], in[1], in[2], out}, groups(B), local);
      break;
    }
    case Op::HuberLoss: {
      const int cnt = static_cast<int>(numel_of(shp(0)));
      dev.launch("loss_huber_fwd", {cnt, n.fattr, n.attr[0], in[0], in[1], sc}, flat(cnt), l64);
      finish(cnt, 1.0f / static_cast<float>(cnt), 0);
      break;
    }
    case Op::HuberLossGrad: {
      const int cnt = static_cast<int>(numel_of(shp(0)));
      dev.launch("loss_huber_bwd", {cnt, n.fattr, n.attr[0], which, in[0], in[1], out}, flat(cnt), l64);
      break;
    }
    case Op::CosineEmbedLoss: {
      const int B = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_cosemb_row", {B, D, n.fattr, in[0], in[1], in[2], sc}, groups(B), local);
      finish(B, 1.0f / static_cast<float>(B), 0);
      break;
    }
    case Op::CosineEmbedLossGrad: {
      const int B = static_cast<int>(shp(0)[0]), D = static_cast<int>(shp(0)[1]);
      dev.launch("loss_cosemb_bwd", {B, D, n.fattr, which, in[0], in[1], in[2], out}, groups(B), local);
      break;
    }
    case Op::SeqLogprob: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]), T = n.attr[0];
      dev.launch("loss_seq_row", {R, V, in[0], in[1], sc}, groups(R), local);
      dev.launch("loss_seq_sum", {R / T, T, sc, out}, flat(R / T), l64);
      break;
    }
    case Op::SeqLogprobGrad: {
      const int R = static_cast<int>(shp(0)[0]), V = static_cast<int>(shp(0)[1]), T = n.attr[0];
      dev.launch("loss_seq_bwd", {R, V, T, in[0], in[1], in[2], out}, groups(R), local);
      break;
    }
    case Op::DpoLoss: case Op::DpoLossGrad: {
      const bool packed = n.attr[0] != 0;
      const int B = static_cast<int>(packed ? shp(0)[0] / 2 : shp(0)[0]);
      const float ls = attr_to_float(n.attr[1]);
      const cl::cl_mem pic = in[0], pir = packed ? in[0] : in[1], rfc = packed ? in[1] : in[2], rfr = packed ? in[1] : in[3];
      const int ofs = packed ? B : 0;
      if (n.op == Op::DpoLoss) dev.launch("loss_dpo_fwd", {B, ofs, n.fattr, ls, pic, pir, rfc, rfr, out}, one_group, local);
      else dev.launch("loss_dpo_bwd", {B, ofs, n.fattr, ls, which, pic, pir, rfc, rfr, out}, flat(B), l64);
      break;
    }
    default: throw std::runtime_error(std::string("gpu: not a loss-family op: ") + op_name(n.op));
  }
}

}  // namespace aic
