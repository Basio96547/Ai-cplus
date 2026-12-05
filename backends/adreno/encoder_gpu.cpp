#include "backends/adreno/encoder_gpu.h"

#include <stdexcept>
#include <string>

#include "core/tensor.h"

namespace aic {

using cl::cl_mem;

size_t encoder_scratch_floats(const Graph& g, const Node& n) {
  if (n.op != Op::LayerNormGradGamma) return 0;
  return static_cast<size_t>(g.node(n.in[0]).shape[0]) * 3;
}

void launch_encoder_node(cl::Device& dev, const Graph& g, const Node& n, int id, const std::vector<cl_mem>& buf, cl_mem scratch) {
  const auto in = [&](size_t i) { return buf[static_cast<size_t>(n.in[i])]; };
  const cl_mem out = buf[static_cast<size_t>(id)];
  auto up = [](size_t v, size_t m) { return (v + m - 1) / m * m; };
  switch (n.op) {
    case Op::LayerNormGradX:
      dev.launch("layernorm_gx", {static_cast<int>(n.shape[0]), static_cast<int>(n.shape[1]), n.fattr, in(0), in(1), in(2), out},
                 {static_cast<size_t>(n.shape[0]) * 256}, {256});  // 256 = LNW
      break;
    case Op::LayerNormGradGamma: {
      const int R = static_cast<int>(g.node(n.in[0]).shape[0]), H = static_cast<int>(g.node(n.in[0]).shape[1]);
      dev.launch("ln_stats", {R, H, n.fattr, in(0), scratch}, {static_cast<size_t>(R) * 256}, {256});
      dev.launch("layernorm_gw", {R, H, in(0), in(1), scratch, out}, {up(static_cast<size_t>(H), 32), 8}, {32, 8});
      break;
    }
    case Op::GeluGrad: {
      const int cnt = static_cast<int>(numel_of(n.shape));
      dev.launch("gelu_grad", {cnt, in(0), in(1), out}, {up(static_cast<size_t>(cnt), 64)}, {64});
      break;
    }
    case Op::AttnBidirLse: case Op::AttnBidirGradQ: case Op::AttnBidirGradK: case Op::AttnBidirGradV: {
      const int T = n.attr[0], H = n.attr[1], D = n.attr[2], R = static_cast<int>(g.node(n.in[0]).shape[0]);
      if (D > 128 || T > 1024)
        throw std::invalid_argument("gpu attn_bidir backward: needs head_dim D <= 128 and T <= 1024, got D=" + std::to_string(D) + ", T=" + std::to_string(T));
      const size_t groups = static_cast<size_t>(R) * static_cast<size_t>(H) * 64;  // one 64-lane group per (row, head)
      switch (n.op) {
        case Op::AttnBidirLse: dev.launch("attn_bidir_lse", {R, T, H, D, in(0), in(1), in(2), out}, {groups}, {64}); break;
        case Op::AttnBidirGradQ: dev.launch("attn_bidir_gq", {R, T, H, D, in(0), in(1), in(2), in(3), in(4), in(5), in(6), out}, {groups}, {64}); break;
        case Op::AttnBidirGradK: dev.launch("attn_bidir_gk", {R, T, H, D, in(0), in(1), in(2), in(3), in(4), in(5), in(6), out}, {groups}, {64}); break;
        default: dev.launch("attn_bidir_gv", {R, T, H, D, in(0), in(1), in(2), in(3), in(4), out}, {groups}, {64}); break;
      }
      break;
    }
    default: throw std::logic_error("encoder_gpu: not an encoder backward op");
  }
}

}  // namespace aic
