#include "core/conv_geom.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "core/graph_ctc.h"
#include "core/tensor.h"

namespace aic {

void conv_pack_attrs(Node& n, const ConvAttrs& a) {
  n.attr[0] = a.sh;
  n.attr[1] = a.sw;
  n.attr[2] = a.pt | (a.pb << 16);
  n.attr[3] = a.pl | (a.pr << 16);
  n.attr[4] = a.dh;
  n.attr[5] = a.dw;
  n.attr[6] = a.groups;
  n.attr[7] = a.oph | (a.opw << 16);
}

ConvAttrs conv_unpack_attrs(const Node& n) {
  ConvAttrs a;
  a.sh = n.attr[0]; a.sw = n.attr[1];
  a.pt = n.attr[2] & 0xFFFF; a.pb = (n.attr[2] >> 16) & 0xFFFF;
  a.pl = n.attr[3] & 0xFFFF; a.pr = (n.attr[3] >> 16) & 0xFFFF;
  a.dh = n.attr[4]; a.dw = n.attr[5]; a.groups = n.attr[6];
  a.oph = n.attr[7] & 0xFFFF; a.opw = (n.attr[7] >> 16) & 0xFFFF;
  return a;
}

static void bad(const char* what) { throw std::logic_error(std::string("conv: inconsistent graph node (") + what + ")"); }

ConvGeom conv_geom(const Graph& g, int id) {
  const Node& n = g.node(id);
  const ConvAttrs a = conv_unpack_attrs(n);
  ConvGeom d;
  d.sh = a.sh; d.sw = a.sw; d.pt = a.pt; d.pl = a.pl; d.pb = a.pb; d.pr = a.pr; d.dh = a.dh; d.dw = a.dw; d.groups = a.groups;
  const std::vector<int64_t>* sx = nullptr;  // equivalent convolution's input
  const std::vector<int64_t>* sy = nullptr;  // its output
  const std::vector<int64_t>* sw = nullptr;  // weight
  switch (n.op) {
    case Op::Conv2dEx:        sx = &g.node(n.in.at(0)).shape; sw = &g.node(n.in.at(1)).shape; sy = &n.shape; break;
    case Op::ConvTranspose2d: sx = &n.shape; sw = &g.node(n.in.at(1)).shape; sy = &g.node(n.in.at(0)).shape; break;
    case Op::Conv2dExGradX:   sx = &n.shape; sw = &g.node(n.in.at(0)).shape; sy = &g.node(n.in.at(1)).shape; break;
    case Op::Conv2dExGradW:   sx = &g.node(n.in.at(0)).shape; sw = &n.shape; sy = &g.node(n.in.at(1)).shape; break;
    default: bad("not a convolution op");
  }
  if (sx->size() != 4 || sy->size() != 4 || sw->size() != 4) bad("rank");
  d.N = (*sx)[0]; d.C = (*sx)[1]; d.H = (*sx)[2]; d.W = (*sx)[3];
  d.F = (*sy)[1]; d.OH = (*sy)[2]; d.OW = (*sy)[3];
  d.KH = (*sw)[2]; d.KW = (*sw)[3];
  if ((*sy)[0] != d.N || (*sw)[0] != d.F) bad("batch or output channels");
  if (d.groups < 1 || d.C % d.groups != 0 || d.F % d.groups != 0 || (*sw)[1] != d.C / d.groups) bad("groups");
  if (d.sh < 1 || d.sw < 1 || d.dh < 1 || d.dw < 1) bad("stride or dilation");
  if (d.N < 1 || d.C < 1 || d.H < 1 || d.W < 1 || d.F < 1 || d.OH < 1 || d.OW < 1 || d.KH < 1 || d.KW < 1) bad("empty dimension");
  return d;
}

bool conv_use_depthwise(const ConvGeom& d) {
  return d.Cg() == 1 && d.Fg() <= 8 && d.Fg() * d.KHW() <= 1024;
}

static int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

ConvGwPlan conv_gw_plan(const ConvGeom& d) {
  ConvGwPlan p;
  const int64_t R = d.N * d.OH * d.OW;  // reduction length (batch * pixels)
  p.chunk = (R + 15) / 16 * 16;
  if (conv_use_depthwise(d)) return p;  // dedicated kernel: one work-group per (output channel, tap), no scratch
  const int64_t Fg = d.Fg(), Kg = d.Kg();
  const int64_t bm = Fg <= 16 ? 16 : 64;  // must match the row tile of the launcher
  const int64_t tiles = d.groups * ceil_div(Fg, bm) * ceil_div(Kg, 64);
  const int64_t want = ceil_div(128, tiles);         // aim for >= 128 work-groups so the whole GPU has work
  const int64_t by_len = R / 512;                    // every slice keeps >= 512 reduction steps (32 k-tiles)
  const int64_t by_mem = (int64_t{1} << 22) / (d.F * Kg);  // partials stay below 16 MiB
  const int64_t s = std::min<int64_t>({want, by_len, by_mem, 16});
  if (s < 2) return p;
  p.chunk = (ceil_div(R, s) + 15) / 16 * 16;
  p.splits = static_cast<int>(ceil_div(R, p.chunk));
  if (p.splits < 2) { p.splits = 1; return p; }
  p.scratch_floats = static_cast<int64_t>(p.splits) * d.F * Kg;
  return p;
}

int64_t node_scratch_floats(const Graph& g, int node) {
  if (is_ctc_op(g.node(node).op)) return ctc_scratch_floats(g, node);  // ---- ctc ----
  if (g.node(node).op != Op::Conv2dExGradW) return 0;
  return conv_gw_plan(conv_geom(g, node)).scratch_floats;
}

}  // namespace aic
