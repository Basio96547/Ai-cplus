// OpenCL C kernels of the convolution family (fp32, NCHW, PyTorch weight layouts), compiled together with
// kernels_src.cpp (see cl_api.cpp). Geometry and op semantics: core/conv_geom.h. Launch logic: conv_launch.cpp.
//
// DESIGN
//  * General convolutions are IMPLICIT GEMMs: the "im2col" operand is gathered straight from the NCHW tensor while the
//    tile is loaded into local memory, so no im2col buffer exists, whatever the image size. (Planner scratch is only
//    needed by the weight gradient, see below.) Per group the three products are
//        forward  y[f, q]   = sum_k W[f, k]    * X(k, q)         M = Fg  rows, N = N*OH*OW columns, K = Cg*KH*KW
//        dx       dx[c, q]  = sum_k W^T[c, k]  * dY(k, q)        M = Cg  rows, N = N*H*W  columns,  K = Fg*KH*KW
//        dw       dw[f, k]  = sum_q dY[f, q]   * X(k, q)         M = Fg  rows, N = Cg*KH*KW columns, reduction over N*OH*OW
//    with the batch folded into the column index q so that small images (7x7, 1x1) still fill the tiles. The weight
//    tensor [F, Cg, KH, KW] already is the row-major [F][K] matrix, and for stride 1 consecutive columns are
//    consecutive pixels, so NCHW needs no layout change and the gathers are coalesced.
//  * A tile is 16*TMI rows x 64 columns, the reduction advances 16 at a time, work-group 16x16: every work-item owns
//    TMI x 4 accumulators (registers) and the two operand tiles live in 16*(16*TMI+64) floats of local memory
//    (<= 5 KB for TMI=1, 8 KB for TMI=4; the device limit is 32 KB). TMI=4 ("l") for Fg > 16, TMI=1 ("s") otherwise,
//    so convolutions with Cout = 1, 3, 5 do not waste 95% of a tile. Tile shape is a tuning knob; it has not been tuned
//    on an Adreno (PoCL timings are meaningless), only checked for correctness.
//  * 1x1 stride-1 pad-0 convolutions (the "pointwise" variants) skip all index math: X(k, q) is x[n][c][p], i.e. a plain
//    GEMM of W[F][C] with the per-image [C][H*W] matrix in place, no im2col and no channels-last copy.
//  * dx is a GATHER (every dx element sums the dy elements that read it, found by an exact divisibility test), so there
//    are no float atomics anywhere. For stride > 1 only 1/(sh*sw) of the K loop is non-zero: the price of a
//    branch-free gather; transposed convolutions with stride 2 pay it too.
//  * dw reduces over batch*pixels with a fixed summation order: the reduction is cut into `splits` slices (one
//    work-group each), each slice sums its 16-wide tiles in order into a partial matrix in planner scratch
//    (splits * F * Kg floats, core/conv_geom.h), and cv_gw_sum adds the partials in slice order. Deterministic, no atomics.
//  * Depthwise (one input channel per group, few outputs per channel) uses direct kernels: one work-group handles a
//    channel and 64*4 consecutive output pixels, the channel's weights sit in local memory, every work-item computes
//    4 outputs strided by 64 (coalesced). dw of depthwise: one work-group per (channel, tap) with a tree reduction.
//  * Local memory per kernel is a compile-time constant <= 8 KB; nothing relies on get_local_size() or on more than
//    256 work-items per group; all barriers are in uniform control flow.
//  * Naming: every kernel and helper starts with cv_ (all kernels share one OpenCL program).
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace aic::cl {

namespace {

std::string subst(std::string t, const std::vector<std::pair<std::string, std::string>>& kv) {
  for (const auto& [k, v] : kv)
    for (size_t p = t.find(k); p != std::string::npos; p = t.find(k, p + v.size())) t.replace(p, k.size(), v);
  return t;
}

// Shared fragment: the 16-deep multiply-accumulate loop of a 16x16 work-group over the two operand tiles.
const char* const kCompute = R"CLC(
    for (int kk = 0; kk < 16; ++kk) {
      float a[@TMI@], b[4];
      #pragma unroll
      for (int i = 0; i < @TMI@; ++i) a[i] = As[kk][ty + 16 * i];
      #pragma unroll
      for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
      #pragma unroll
      for (int i = 0; i < @TMI@; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
      }
    }
)CLC";

// The index decoding of a tile (which channel / kernel tap / output pixel each of its 16 reduction rows is) is done once
// per tile by 16 work-items into local tables, double buffered so that it costs no extra barrier, instead of by integer
// divisions per gathered element.

// ---- forward: y[n,f,p] = bias[f] + sum_k W[f][k] * X(k, (n,p)) -----------------------------------------------------
// Table of reduction row kg = (c, ky, kx): koff = c*H*W (-1 when kg >= Kg), kyo = ky*dh, kxo = kx*dw.
const char* const kFwd = R"CLC(
__kernel void @NAME@(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                     const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                     const int dh, const int dw, const int G, const int has_bias,
                     __global const float* x, __global const float* w, __global const float* bias, __global float* y) {
  const int tx = get_local_id(0), ty = get_local_id(1), t = ty * 16 + tx;
  const int g = get_group_id(2);
  const int Cg = C / G, Fg = F / G, KHW = KH * KW, Kg = Cg * KHW, P = OH * OW, Q = N * P;
  const int m0 = get_group_id(1) * (16 * @TMI@), q0 = get_group_id(0) * 64;
  __local float As[16][16 * @TMI@];
  __local float Bs[16][64];
  __local int koff[2][16], kyo[2][16], kxo[2][16];
  // The B-tile column this work-item gathers never changes: 256 items cover 64 columns x 4 k-rows per pass.
  const int bcol = t & 63, bk0 = t >> 6;
  const int bq = q0 + bcol;
  const int bvalid = bq < Q;
  const int bn = bvalid ? bq / P : 0, bp = bvalid ? bq - bn * P : 0;
  const int boy = bp / OW, box = bp - boy * OW;
  const int iy0 = boy * sh - pt, ix0 = box * sw - pl;
  __global const float* xb = x + ((size_t)bn * C + (size_t)g * Cg) * H * W;
  float acc[@TMI@][4];
  #pragma unroll
  for (int i = 0; i < @TMI@; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }
  if (t < 16) {
    const int kg = t;
    if (kg < Kg) { const int c = kg / KHW, rr = kg - c * KHW, ky = rr / KW; koff[0][t] = c * H * W; kyo[0][t] = ky * dh; kxo[0][t] = (rr - ky * KW) * dw; }
    else { koff[0][t] = -1; kyo[0][t] = 0; kxo[0][t] = 0; }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int cur = 0;
  for (int k0 = 0; k0 < Kg; k0 += 16, cur ^= 1) {
    if (t < 16) {  // decode the next tile's rows into the other buffer
      const int kg = k0 + 16 + t;
      if (kg < Kg) { const int c = kg / KHW, rr = kg - c * KHW, ky = rr / KW; koff[cur ^ 1][t] = c * H * W; kyo[cur ^ 1][t] = ky * dh; kxo[cur ^ 1][t] = (rr - ky * KW) * dw; }
      else { koff[cur ^ 1][t] = -1; kyo[cur ^ 1][t] = 0; kxo[cur ^ 1][t] = 0; }
    }
    for (int e = t; e < 16 * 16 * @TMI@; e += 256) {
      const int kk = e & 15, r = e >> 4, fr = m0 + r, kg = k0 + kk;
      As[kk][r] = (fr < Fg && kg < Kg) ? w[(size_t)(g * Fg + fr) * Kg + kg] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = bk0 + 4 * j;
      float v = 0.0f;
      if (bvalid && koff[cur][kk] >= 0) {
        if (@ONE@) {
          v = xb[(size_t)(k0 + kk) * H * W + bp];  // pointwise: row kk is channel k0 + kk, columns are consecutive pixels
        } else {
          const int iy = iy0 + kyo[cur][kk], ix = ix0 + kxo[cur][kk];
          if (iy >= 0 && iy < H && ix >= 0 && ix < W) v = xb[(size_t)koff[cur][kk] + (size_t)iy * W + ix];
        }
      }
      Bs[kk][bcol] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
@COMPUTE@
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (int i = 0; i < @TMI@; ++i) {
    const int fr = m0 + ty + 16 * i;
    if (fr >= Fg) continue;
    const float bv = has_bias ? bias[g * Fg + fr] : 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int q = q0 + tx + 16 * j;
      if (q >= Q) continue;
      const int n = q / P, p = q - n * P;
      y[((size_t)n * F + g * Fg + fr) * P + p] = acc[i][j] + bv;
    }
  }
}
)CLC";

// ---- dx (and conv_transpose2d forward): dx[n,c,iy,ix] = init[c] + sum_{f,ky,kx} dy[n,f,oy,ox] * w[f,c,ky,kx] ----------
// Here the "input" of the equivalent convolution (N,C,H,W) is the tensor written, dy has dims (N,F,OH,OW).
// Table of reduction row kg = (f, ky, kx): kf = f (-1 when kg >= Kg), kyo = ky*dh, kxo = kx*dw, kr = ky*KW + kx.
const char* const kGx = R"CLC(
__kernel void @NAME@(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                     const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                     const int dh, const int dw, const int G, const int has_bias,
                     __global const float* dy, __global const float* w, __global const float* bias, __global float* dx) {
  const int tx = get_local_id(0), ty = get_local_id(1), t = ty * 16 + tx;
  const int g = get_group_id(2);
  const int Cg = C / G, Fg = F / G, KHW = KH * KW, Kg = Fg * KHW, HW = H * W, OHW = OH * OW, Q = N * HW;
  const int m0 = get_group_id(1) * (16 * @TMI@), q0 = get_group_id(0) * 64;
  __local float As[16][16 * @TMI@];
  __local float Bs[16][64];
  __local int kf[2][16], kyo[2][16], kxo[2][16], kr[2][16];
  const int bcol = t & 63, bk0 = t >> 6;
  const int bq = q0 + bcol;
  const int bvalid = bq < Q;
  const int bn = bvalid ? bq / HW : 0, bp = bvalid ? bq - bn * HW : 0;
  const int biy = bp / W, bix = bp - biy * W;
  __global const float* dyb = dy + ((size_t)bn * F + (size_t)g * Fg) * OHW;
  float acc[@TMI@][4];
  #pragma unroll
  for (int i = 0; i < @TMI@; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }
  if (t < 16) {
    const int kg = t;
    if (kg < Kg) { const int f = kg / KHW, rr = kg - f * KHW, ky = rr / KW; kf[0][t] = f; kr[0][t] = rr; kyo[0][t] = ky * dh; kxo[0][t] = (rr - ky * KW) * dw; }
    else { kf[0][t] = -1; kr[0][t] = 0; kyo[0][t] = 0; kxo[0][t] = 0; }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int cur = 0;
  for (int k0 = 0; k0 < Kg; k0 += 16, cur ^= 1) {
    if (t < 16) {
      const int kg = k0 + 16 + t;
      if (kg < Kg) { const int f = kg / KHW, rr = kg - f * KHW, ky = rr / KW; kf[cur ^ 1][t] = f; kr[cur ^ 1][t] = rr; kyo[cur ^ 1][t] = ky * dh; kxo[cur ^ 1][t] = (rr - ky * KW) * dw; }
      else { kf[cur ^ 1][t] = -1; kr[cur ^ 1][t] = 0; kyo[cur ^ 1][t] = 0; kxo[cur ^ 1][t] = 0; }
    }
    for (int e = t; e < 16 * 16 * @TMI@; e += 256) {
      const int kk = e & 15, r = e >> 4, cm = m0 + r, f = kf[cur][kk];
      As[kk][r] = (cm < Cg && f >= 0) ? w[((size_t)(g * Fg + f) * Cg + cm) * KHW + kr[cur][kk]] : 0.0f;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int kk = bk0 + 4 * j, f = kf[cur][kk];
      float v = 0.0f;
      if (bvalid && f >= 0) {
        if (@ONE@) {
          v = dyb[(size_t)f * OHW + bp];  // pointwise: dy[n][f] is the plane, columns are consecutive pixels
        } else {
          // dy pixel (oy, ox) reaches dx pixel (iy, ix) through tap (ky, kx) iff oy*sh = iy + pt - ky*dh and ox*sw = ix + pl - kx*dw
          const int ny = biy + pt - kyo[cur][kk], nx = bix + pl - kxo[cur][kk];
          if (ny >= 0 && nx >= 0 && (sh == 1 || ny % sh == 0) && (sw == 1 || nx % sw == 0)) {
            const int oy = ny / sh, ox = nx / sw;
            if (oy < OH && ox < OW) v = dyb[((size_t)f * OH + oy) * OW + ox];
          }
        }
      }
      Bs[kk][bcol] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
@COMPUTE@
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (int i = 0; i < @TMI@; ++i) {
    const int cm = m0 + ty + 16 * i;
    if (cm >= Cg) continue;
    const float bv = has_bias ? bias[g * Cg + cm] : 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int q = q0 + tx + 16 * j;
      if (q >= Q) continue;
      const int n = q / HW, p = q - n * HW;
      dx[((size_t)n * C + g * Cg + cm) * HW + p] = acc[i][j] + bv;
    }
  }
}
)CLC";

// ---- dw: out[split][f][k] = sum_{q in slice} dy[f, q] * X(k, q) ------------------------------------------------------
// grid: x = ceil(Kg/64) column tiles, y = ceil(Fg/(16*TMI)) row tiles, z = splits * G (g = z % G, slice = z / G).
// The columns k of this work-group are fixed, so their (c, ky, kx) decode is done once per work-item (4 columns each);
// the 16 reduction rows q of a tile are decoded into double-buffered local tables: qn = image (-1 past the slice end),
// qp = pixel, qy/qx = top-left input position of that output pixel.
const char* const kGw = R"CLC(
__kernel void @NAME@(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                     const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                     const int dh, const int dw, const int G, const int chunk, const int split_stride,
                     __global const float* dy, __global const float* x, __global float* out) {
  const int tx = get_local_id(0), ty = get_local_id(1), t = ty * 16 + tx;
  const int z = get_group_id(2), g = z % G, slice = z / G;
  const int Cg = C / G, Fg = F / G, KHW = KH * KW, Kg = Cg * KHW, P = OH * OW, R = N * P, HW = H * W;
  const int qs = slice * chunk, qe = min(R, qs + chunk);
  const int m0 = get_group_id(1) * (16 * @TMI@), k_0 = get_group_id(0) * 64;
  __local float As[16][16 * @TMI@];
  __local float Bs[16][64];
  __local int qn[2][16], qp[2][16], qy[2][16], qx[2][16];
  // B tile: this work-item always gathers reduction row bkk, columns bc0 + 16 j (consecutive items read consecutive q).
  const int bkk = t & 15, bc0 = t >> 4;
  int coff[4], cky[4], ckx[4];  // column j: channel plane offset (-1 = column past Kg), ky*dh, kx*dw
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int k = k_0 + bc0 + 16 * j;
    if (k < Kg) { const int c = k / KHW, rr = k - c * KHW, ky = rr / KW; coff[j] = c * HW; cky[j] = ky * dh; ckx[j] = (rr - ky * KW) * dw; }
    else { coff[j] = -1; cky[j] = 0; ckx[j] = 0; }
  }
  float acc[@TMI@][4];
  #pragma unroll
  for (int i = 0; i < @TMI@; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
  }
  if (t < 16) {
    const int q = qs + t;
    if (q < qe) { const int n = q / P, p = q - n * P, oy = p / OW; qn[0][t] = n; qp[0][t] = p; qy[0][t] = oy * sh - pt; qx[0][t] = (p - oy * OW) * sw - pl; }
    else { qn[0][t] = -1; qp[0][t] = 0; qy[0][t] = 0; qx[0][t] = 0; }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  int cur = 0;
  for (int q0 = qs; q0 < qe; q0 += 16, cur ^= 1) {
    if (t < 16) {
      const int q = q0 + 16 + t;
      if (q < qe) { const int n = q / P, p = q - n * P, oy = p / OW; qn[cur ^ 1][t] = n; qp[cur ^ 1][t] = p; qy[cur ^ 1][t] = oy * sh - pt; qx[cur ^ 1][t] = (p - oy * OW) * sw - pl; }
      else { qn[cur ^ 1][t] = -1; qp[cur ^ 1][t] = 0; qy[cur ^ 1][t] = 0; qx[cur ^ 1][t] = 0; }
    }
    for (int e = t; e < 16 * 16 * @TMI@; e += 256) {
      const int kk = e & 15, r = e >> 4, fr = m0 + r, n = qn[cur][kk];
      As[kk][r] = (n >= 0 && fr < Fg) ? dy[((size_t)n * F + g * Fg + fr) * P + qp[cur][kk]] : 0.0f;
    }
    const int n = qn[cur][bkk];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = 0.0f;
      if (n >= 0 && coff[j] >= 0) {
        if (@ONE@) {
          v = x[((size_t)n * C + g * Cg) * HW + (size_t)coff[j] + qp[cur][bkk]];  // pointwise: coff = channel * HW, pixel = qp
        } else {
          const int iy = qy[cur][bkk] + cky[j], ix = qx[cur][bkk] + ckx[j];
          if (iy >= 0 && iy < H && ix >= 0 && ix < W) v = x[((size_t)n * C + g * Cg) * HW + (size_t)coff[j] + (size_t)iy * W + ix];
        }
      }
      Bs[bkk][bc0 + 16 * j] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
@COMPUTE@
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  for (int i = 0; i < @TMI@; ++i) {
    const int fr = m0 + ty + 16 * i;
    if (fr >= Fg) continue;
    for (int j = 0; j < 4; ++j) {
      const int k = k_0 + tx + 16 * j;
      if (k < Kg) out[(size_t)slice * split_stride + (size_t)(g * Fg + fr) * Kg + k] = acc[i][j];
    }
  }
}
)CLC";

const char* const kShared = R"CLC(
// out[i] = sum over slices s = 0..S-1 (fixed order) of part[s * stride + i]
__kernel void cv_gw_sum(const int S, const int count, const int stride, __global const float* part, __global float* out) {
  const int i = get_global_id(0);
  if (i >= count) return;
  float s = 0.0f;
  for (int k = 0; k < S; ++k) s += part[(size_t)k * stride + i];
  out[i] = s;
}

// ---- depthwise: Cg == 1 (group g owns input channel g and outputs g*Fg .. g*Fg+Fg-1), weights of the channel in local memory
#define CVDW_P 4
#define CVDW_WG 64
__kernel void cv_dw_fwd(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                        const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                        const int dh, const int dw, const int G, const int has_bias,
                        __global const float* x, __global const float* w, __global const float* bias, __global float* y) {
  const int f = get_group_id(1), l = get_local_id(0);
  const int c = f / (F / G), KHW = KH * KW, P = OH * OW, Q = N * P;
  __local float wl[1024];
  for (int j = l; j < KHW; j += CVDW_WG) wl[j] = w[(size_t)f * KHW + j];
  barrier(CLK_LOCAL_MEM_FENCE);
  const float bv = has_bias ? bias[f] : 0.0f;
  for (int i = 0; i < CVDW_P; ++i) {
    const int q = (get_group_id(0) * CVDW_P + i) * CVDW_WG + l;
    if (q >= Q) continue;
    const int n = q / P, p = q - n * P, oy = p / OW, ox = p - oy * OW;
    __global const float* xp = x + ((size_t)n * C + c) * H * W;
    float acc = bv;
    for (int ky = 0; ky < KH; ++ky) {
      const int iy = oy * sh - pt + ky * dh;
      if (iy < 0 || iy >= H) continue;
      for (int kx = 0; kx < KW; ++kx) {
        const int ix = ox * sw - pl + kx * dw;
        if (ix >= 0 && ix < W) acc += wl[ky * KW + kx] * xp[(size_t)iy * W + ix];
      }
    }
    y[((size_t)n * F + f) * P + p] = acc;
  }
}

// dx of a depthwise convolution / forward of a depthwise transposed convolution: one work-group per input channel c
// (grid y), weights of its Fg output channels in local memory (Fg*KH*KW <= 1024, guaranteed by the launcher).
__kernel void cv_dw_gx(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                       const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                       const int dh, const int dw, const int G, const int has_bias,
                       __global const float* dy, __global const float* w, __global const float* bias, __global float* dx) {
  const int c = get_group_id(1), l = get_local_id(0);
  const int Fg = F / G, KHW = KH * KW, HW = H * W, OHW = OH * OW, Q = N * HW;
  __local float wl[1024];
  for (int j = l; j < Fg * KHW; j += CVDW_WG) wl[j] = w[(size_t)c * Fg * KHW + j];
  barrier(CLK_LOCAL_MEM_FENCE);
  const float bv = has_bias ? bias[c] : 0.0f;
  for (int i = 0; i < CVDW_P; ++i) {
    const int q = (get_group_id(0) * CVDW_P + i) * CVDW_WG + l;
    if (q >= Q) continue;
    const int n = q / HW, p = q - n * HW, iy = p / W, ix = p - iy * W;
    float acc = bv;
    for (int ky = 0; ky < KH; ++ky) {
      const int ny = iy + pt - ky * dh;
      if (ny < 0 || ny % sh != 0) continue;
      const int oy = ny / sh;
      if (oy >= OH) continue;
      for (int kx = 0; kx < KW; ++kx) {
        const int nx = ix + pl - kx * dw;
        if (nx < 0 || nx % sw != 0) continue;
        const int ox = nx / sw;
        if (ox >= OW) continue;
        for (int m = 0; m < Fg; ++m)
          acc += wl[(m * KH + ky) * KW + kx] * dy[((size_t)n * F + c * Fg + m) * OHW + (size_t)oy * OW + ox];
      }
    }
    dx[((size_t)n * C + c) * HW + p] = acc;
  }
}

// dw of a depthwise convolution: one work-group per (tap, output channel); fixed-order tree reduction.
#define CVDW_RED 128
__kernel void cv_dw_gw(const int N, const int C, const int H, const int W, const int F, const int OH, const int OW,
                       const int KH, const int KW, const int sh, const int sw, const int pt, const int pl,
                       const int dh, const int dw, const int G,
                       __global const float* dy, __global const float* x, __global float* out) {
  const int tap = get_group_id(0), f = get_group_id(1), l = get_local_id(0);
  const int ky = tap / KW, kx = tap - ky * KW, c = f / (F / G), P = OH * OW, Q = N * P;
  float acc = 0.0f;
  for (int q = l; q < Q; q += CVDW_RED) {
    const int n = q / P, p = q - n * P, oy = p / OW, ox = p - oy * OW;
    const int iy = oy * sh - pt + ky * dh, ix = ox * sw - pl + kx * dw;
    if (iy >= 0 && iy < H && ix >= 0 && ix < W) acc += dy[((size_t)n * F + f) * P + p] * x[(((size_t)n * C + c) * H + iy) * W + ix];
  }
  __local float red[CVDW_RED];
  red[l] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = CVDW_RED / 2; s > 0; s >>= 1) {
    if (l < s) red[l] += red[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) out[(size_t)f * KH * KW + tap] = red[0];
}

// db[f] = sum over batch and pixels of dy[n,f,:]; one work-group of 128 per channel, fixed-order reduction.
__kernel void cv_gb(const int N, const int F, const int P, __global const float* dy, __global float* db) {
  const int f = get_group_id(0), l = get_local_id(0);
  float acc = 0.0f;
  for (int n = 0; n < N; ++n)
    for (int p = l; p < P; p += CVDW_RED) acc += dy[((size_t)n * F + f) * P + p];
  __local float red[CVDW_RED];
  red[l] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = CVDW_RED / 2; s > 0; s >>= 1) {
    if (l < s) red[l] += red[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) db[f] = red[0];
}
)CLC";

std::string build_source() {
  std::string s;
  for (int pointwise = 0; pointwise < 2; ++pointwise)
    for (int large = 0; large < 2; ++large) {
      const std::string sfx = std::string(pointwise ? "1_" : "_") + (large ? "l" : "s");
      const std::vector<std::pair<std::string, std::string>> kv_tail{{"@COMPUTE@", kCompute}, {"@TMI@", large ? "4" : "1"}, {"@ONE@", pointwise ? "1" : "0"}};
      for (const auto& [tpl, name] : {std::pair<const char*, const char*>{kFwd, "cv_fwd"}, {kGx, "cv_gx"}, {kGw, "cv_gw"}}) {
        auto kv = kv_tail;
        kv.insert(kv.begin(), {"@NAME@", std::string(name) + sfx});
        s += subst(tpl, kv);
      }
    }
  s += kShared;
  return s;
}

}  // namespace

// The source is generated once (tile shape and the pointwise fast path are template parameters of the kernels above).
const char* conv_kernel_source() {
  static const std::string src = build_source();
  return src.c_str();
}

}  // namespace aic::cl
