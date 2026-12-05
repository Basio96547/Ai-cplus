#pragma once
// Geometry of the convolution family (Conv2dEx, ConvTranspose2d and their backward ops), shared by the graph
// builder, the autodiff rules, the memory planner, the CPU kernels and the OpenCL launcher so that every
// place agrees on one definition of "which tensor has which size" and of the scratch memory a node needs.
//
// Every op of the family is described by the geometry of ONE forward convolution (NCHW, weights
// [F, C/groups, KH, KW] like PyTorch):
//     y[n, f, oy, ox] = b[f] + sum_{c in group(f), ky, kx} x[n, c, oy*sh - pt + ky*dh, ox*sw - pl + kx*dw] * w[f, c, ky, kx]
//   Conv2dEx         forward of that convolution
//   Conv2dExGradX    its gradient w.r.t. x (a "transposed convolution" computed as a gather: no atomics)
//   Conv2dExGradW    its gradient w.r.t. w (reduction over batch * pixels)
//   ConvTranspose2d  the gradient-w.r.t.-x map used as a forward op: the equivalent convolution has the
//                    op's OUTPUT as its input and the op's INPUT as its output; the weight is [Cin, Cout/G, KH, KW],
//                    which is exactly the equivalent convolution's [F, C/G, KH, KW].
//
// Attribute packing in Node::attr (the Node has 8 int slots):
//   a0 = stride_h   a1 = stride_w   a2 = pad_top | pad_bottom << 16   a3 = pad_left | pad_right << 16
//   a4 = dil_h      a5 = dil_w      a6 = groups                        a7 = out_pad_h | out_pad_w << 16 (ConvTranspose2d only)
// Bias is present iff the node has three inputs (b = -1 in the builder). The bottom/right padding only changes the
// output size (it is implied by the bounds checks), so kernels only use pad_top / pad_left.
#include <cstdint>

#include "core/graph.h"

namespace aic {

struct ConvAttrs {
  int sh = 1, sw = 1, pt = 0, pb = 0, pl = 0, pr = 0, dh = 1, dw = 1, groups = 1, oph = 0, opw = 0;
};

// Writes the packed attributes of `a` into n.attr.
void conv_pack_attrs(Node& n, const ConvAttrs& a);
ConvAttrs conv_unpack_attrs(const Node& n);

struct ConvGeom {
  int64_t N = 0, C = 0, H = 0, W = 0;  // input of the equivalent convolution
  int64_t F = 0, OH = 0, OW = 0;       // output of the equivalent convolution
  int64_t KH = 0, KW = 0;
  int sh = 1, sw = 1, pt = 0, pl = 0, pb = 0, pr = 0, dh = 1, dw = 1, groups = 1;
  int64_t Cg() const { return C / groups; }      // input channels per group
  int64_t Fg() const { return F / groups; }      // output channels per group
  int64_t KHW() const { return KH * KW; }
  int64_t Kg() const { return Cg() * KH * KW; }  // reduction length of the forward GEMM
  int64_t P() const { return OH * OW; }          // output pixels per image
  bool pointwise() const { return KH == 1 && KW == 1 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && OH == H && OW == W; }
};

// Geometry of a Conv2dEx / ConvTranspose2d / Conv2dExGradX / Conv2dExGradW node. Throws std::logic_error when the
// shapes of the node and its inputs are not consistent (a hand-built graph), so no kernel ever sees bad geometry.
ConvGeom conv_geom(const Graph& g, int node);

// Depthwise convolutions (one input channel per group, few outputs per channel) run on dedicated direct kernels
// whose weights live in local memory; everything else is an implicit GEMM. The decision is shared with the planner.
bool conv_use_depthwise(const ConvGeom& d);

// ---- scratch memory ----------------------------------------------------------------------------------
// Conv2dExGradW reduces over batch * pixels. To keep the GPU busy and the sum deterministic (no float atomics) the
// reduction is cut into `splits` slices that write partial results to scratch, summed in a fixed order afterwards.
// Everything else (forward, gradient w.r.t. x, depthwise, bias gradient) needs no scratch at all: the implicit GEMM
// gathers the "im2col" operand on the fly instead of materialising it.
struct ConvGwPlan {
  int splits = 1;              // 1 = the kernel writes dw directly and no scratch is needed
  int64_t chunk = 0;           // reduction elements per slice (multiple of 16)
  int64_t scratch_floats = 0;  // splits * F * Kg when splits > 1
};
ConvGwPlan conv_gw_plan(const ConvGeom& d);

// Floats of transient scratch node `node` needs while it runs (0 for every other op). The memory planner
// reserves this region, live only during the node, inside the same arena as the activations.
int64_t node_scratch_floats(const Graph& g, int node);

}  // namespace aic
