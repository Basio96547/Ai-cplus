// OpenCL C kernels of the vision family (NCHW fp32), compiled together with kKernelSource (kernels_src.cpp)
// into one program: pooling, normalisation, resampling, pixel shuffle and padding, forward and backward.
//
// Rules the kernels follow (Adreno): no float atomics (every backward is a GATHER per input pixel, or a
// workgroup reduction with a fixed summation order, so results are deterministic), at most 128 floats of local
// memory per workgroup, workgroup size fixed at VIS_WG and always passed explicitly by the launcher
// (vision_launch.cpp), no fp16. Index math uses 32-bit ints (the builders reject tensors of 2^31 elements or
// more) and size_t only where a base offset is multiplied. All names start with vis_ to stay clear of the other
// kernel sources in the same program. The CPU kernels (backends/cpu/kernels_vision.cpp) define the semantics;
// the backward passes there scatter, here they gather, which is what the GPU-vs-CPU test cross-checks.
namespace aic::cl {
extern const char* const kKernelSourceVision;
const char* const kKernelSourceVision = R"CLC(
// Contractions (a*b+c -> fma) change float rounding and with it the floor() of source indices; keep the index
// math bit-identical to the CPU kernels. Restored at the end of this source.
#pragma OPENCL FP_CONTRACT OFF
#define VIS_WG 128

// Sum of v over the workgroup, returned to every lane. Fixed association order: deterministic.
inline float vis_wg_sum(float v, __local float* red) {
  const int l = get_local_id(0);
  red[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = VIS_WG / 2; o > 0; o >>= 1) {
    if (l < o) red[l] += red[l + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float t = red[0];
  red[l] = t;  // the load must complete before the barrier: see ce_max in kernels_src.cpp
  barrier(CLK_LOCAL_MEM_FENCE);  // red may be reused by the next reduction
  return t;
}

// ---- pooling ----------------------------------------------------------------------------------------------
// First maximum of the window in scan order, a NaN takes over (PyTorch); -1 when the window is all padding.
inline int vis_argmax(__global const float* p, const int H, const int W, const int oy, const int ox,
                      const int kh, const int kw, const int sh, const int sw, const int ph, const int pw, const int dh, const int dw) {
  // taps inside the input only (the work stays bounded by the input size even for huge kernels)
  const int hs = oy * sh - ph, ws = ox * sw - pw;
  if (H - 1 - hs < 0 || W - 1 - ws < 0) return -1;
  const int ky0 = hs >= 0 ? 0 : (-hs + dh - 1) / dh, ky1 = min(kh - 1, (H - 1 - hs) / dh);
  const int kx0 = ws >= 0 ? 0 : (-ws + dw - 1) / dw, kx1 = min(kw - 1, (W - 1 - ws) / dw);
  int best = -1; float bv = 0.0f;
  for (int ky = ky0; ky <= ky1; ++ky) {
    const int iy = hs + ky * dh;
    if (iy < 0 || iy >= H) continue;
    for (int kx = kx0; kx <= kx1; ++kx) {
      const int ix = ws + kx * dw;
      if (ix < 0 || ix >= W) continue;
      const float v = p[iy * W + ix];
      if (best < 0 || v > bv || isnan(v)) { best = iy * W + ix; bv = v; }
    }
  }
  return best;
}

__kernel void vis_maxpool_fwd(const int NC, const int H, const int W, const int OH, const int OW,
                              const int kh, const int kw, const int sh, const int sw, const int ph, const int pw, const int dh, const int dw,
                              __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  __global const float* p = x + (size_t)nc * H * W;
  const int b = vis_argmax(p, H, W, oy, ox, kh, kw, sh, sw, ph, pw, dh, dw);
  y[id] = b < 0 ? -INFINITY : p[b];
}

// Gather: the pixel collects dy of every window that contains it and whose first maximum it is. Window oy covers
// rows oy*sh - ph + ky*dh, so the windows holding row iy are those with (iy + ph - oy*sh) a multiple of dh in [0, (kh-1)*dh].
__kernel void vis_maxpool_bwd(const int NC, const int H, const int W, const int OH, const int OW,
                              const int kh, const int kw, const int sh, const int sw, const int ph, const int pw, const int dh, const int dw,
                              __global const float* x, __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  __global const float* p = x + (size_t)nc * H * W;
  __global const float* g = dy + (size_t)nc * OH * OW;
  const int ny = iy + ph - (kh - 1) * dh, nx = ix + pw - (kw - 1) * dw;
  const int ylo = ny <= 0 ? 0 : (ny + sh - 1) / sh, yhi = min(OH - 1, (iy + ph) / sh);
  const int xlo = nx <= 0 ? 0 : (nx + sw - 1) / sw, xhi = min(OW - 1, (ix + pw) / sw);
  float acc = 0.0f;
  for (int oy = ylo; oy <= yhi; ++oy) {
    if ((iy + ph - oy * sh) % dh != 0) continue;
    for (int ox = xlo; ox <= xhi; ++ox) {
      if ((ix + pw - ox * sw) % dw != 0) continue;
      if (vis_argmax(p, H, W, oy, ox, kh, kw, sh, sw, ph, pw, dh, dw) == iy * W + ix) acc += g[oy * OW + ox];
    }
  }
  dx[id] = acc;
}

// Average-pool window clipped like PyTorch: win = (y0, y1, x0, x1) in real pixels, *dv = divisor.
inline int4 vis_avg_win(const int oy, const int ox, const int H, const int W, const int kh, const int kw,
                        const int sh, const int sw, const int ph, const int pw, const int cip, float* dv) {
  int hs = oy * sh - ph, ws = ox * sw - pw;
  const int he = min(hs + kh, H + ph), we = min(ws + kw, W + pw);
  const int pool = (he - hs) * (we - ws);
  hs = max(hs, 0); ws = max(ws, 0);
  const int he2 = min(he, H), we2 = min(we, W);
  if (hs >= he2 || ws >= we2) { *dv = 1.0f; return (int4)(0, 0, 0, 0); }
  *dv = cip ? (float)pool : (float)((he2 - hs) * (we2 - ws));
  return (int4)(hs, he2, ws, we2);
}

__kernel void vis_avgpool_fwd(const int NC, const int H, const int W, const int OH, const int OW,
                              const int kh, const int kw, const int sh, const int sw, const int ph, const int pw, const int cip,
                              __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  float dv;
  const int4 w = vis_avg_win(oy, ox, H, W, kh, kw, sh, sw, ph, pw, cip, &dv);
  __global const float* p = x + (size_t)nc * H * W;
  float s = 0.0f;
  for (int iy = w.x; iy < w.y; ++iy)
    for (int ix = w.z; ix < w.w; ++ix) s += p[iy * W + ix];
  y[id] = s / dv;
}

__kernel void vis_avgpool_bwd(const int NC, const int H, const int W, const int OH, const int OW,
                              const int kh, const int kw, const int sh, const int sw, const int ph, const int pw, const int cip,
                              __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  __global const float* g = dy + (size_t)nc * OH * OW;
  // windows [o*s - p, o*s - p + k) that contain the pixel
  const int ylo = max(0, (iy + ph - kh + 1 + sh - 1) / sh), yhi = min(OH - 1, (iy + ph) / sh);
  const int xlo = max(0, (ix + pw - kw + 1 + sw - 1) / sw), xhi = min(OW - 1, (ix + pw) / sw);
  float acc = 0.0f;
  for (int oy = ylo; oy <= yhi; ++oy)
    for (int ox = xlo; ox <= xhi; ++ox) {
      float dv;
      vis_avg_win(oy, ox, H, W, kh, kw, sh, sw, ph, pw, cip, &dv);
      acc += g[oy * OW + ox] / dv;
    }
  dx[id] = acc;
}

// Adaptive average pooling, one work-item per output (small bins).
__kernel void vis_adapool_fwd(const int NC, const int H, const int W, const int OH, const int OW, __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  const int y0 = (int)((long)oy * H / OH), y1 = (int)(((long)(oy + 1) * H + OH - 1) / OH);
  const int x0 = (int)((long)ox * W / OW), x1 = (int)(((long)(ox + 1) * W + OW - 1) / OW);
  __global const float* p = x + (size_t)nc * H * W;
  float s = 0.0f;
  for (int iy = y0; iy < y1; ++iy)
    for (int ix = x0; ix < x1; ++ix) s += p[iy * W + ix];
  y[id] = s / (float)((y1 - y0) * (x1 - x0));
}

// One workgroup per output for big bins (global pooling): lanes stride over the bin, then a tree reduction.
__kernel void vis_adapool_wg(const int NC, const int H, const int W, const int OH, const int OW, __global const float* x, __global float* y) {
  const size_t id = get_group_id(0);
  const int l = get_local_id(0);
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  const int y0 = (int)((long)oy * H / OH), y1 = (int)(((long)(oy + 1) * H + OH - 1) / OH);
  const int x0 = (int)((long)ox * W / OW), x1 = (int)(((long)(ox + 1) * W + OW - 1) / OW);
  const int bw = x1 - x0, area = (y1 - y0) * bw;
  __global const float* p = x + (size_t)nc * H * W;
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < area; j += VIS_WG) s += p[(y0 + j / bw) * W + x0 + j % bw];
  const float t = vis_wg_sum(s, red);
  if (l == 0) y[id] = t / (float)area;
}

// Bins of output o: [floor(o*in/out), ceil((o+1)*in/out)); a pixel i is in bins floor(i*out/in) .. ceil((i+1)*out/in)-1.
__kernel void vis_adapool_bwd(const int NC, const int H, const int W, const int OH, const int OW, __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  __global const float* g = dy + (size_t)nc * OH * OW;
  const int ylo = (int)((long)iy * OH / H), yhi = (int)(((long)(iy + 1) * OH + H - 1) / H) - 1;
  const int xlo = (int)((long)ix * OW / W), xhi = (int)(((long)(ix + 1) * OW + W - 1) / W) - 1;
  float acc = 0.0f;
  for (int oy = ylo; oy <= yhi; ++oy) {
    const int y0 = (int)((long)oy * H / OH), y1 = (int)(((long)(oy + 1) * H + OH - 1) / OH);
    for (int ox = xlo; ox <= xhi; ++ox) {
      const int x0 = (int)((long)ox * W / OW), x1 = (int)(((long)(ox + 1) * W + OW - 1) / OW);
      acc += g[oy * OW + ox] / (float)((y1 - y0) * (x1 - x0));
    }
  }
  dx[id] = acc;
}

// ---- normalisation: per-channel reductions (one workgroup per channel) -------------------------------------
// Element j of the N*HW values of channel c.
#define VIS_CH(n_, c_, i_) (((size_t)(n_) * C + (c_)) * HW + (i_))

// Batch statistics. mode 0 (BatchNormTrain): ms[c] = mean, ms[C + c] = 1/sqrt(biased var + eps).
// mode 1 (BatchNormStats): out[c] = mean, out[C + c] = unbiased variance. Two passes (mean, then centred squares).
__kernel void vis_bn_stats(const int N, const int C, const int HW, const float eps, const int mode, __global const float* x, __global float* ms) {
  const int c = get_group_id(0), l = get_local_id(0);
  const int total = N * HW;
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < total; j += VIS_WG) { const int n = j / HW; s += x[VIS_CH(n, c, j - n * HW)]; }
  const float mean = vis_wg_sum(s, red) / (float)total;
  float q = 0.0f;
  for (int j = l; j < total; j += VIS_WG) { const int n = j / HW; const float d = x[VIS_CH(n, c, j - n * HW)] - mean; q += d * d; }
  const float var = vis_wg_sum(q, red) / (float)total;
  if (l == 0) {
    ms[c] = mean;
    ms[C + c] = mode == 0 ? rsqrt(var + eps) : var * (float)total / (float)(total - 1);
  }
}

// Frozen statistics: ms[c] = running_mean, ms[C + c] = 1/sqrt(running_var + eps).
__kernel void vis_bn_prep(const int C, const float eps, __global const float* mean, __global const float* var, __global float* ms) {
  const int c = get_global_id(0);
  if (c >= C) return;
  ms[c] = mean[c];
  ms[C + c] = rsqrt(var[c] + eps);
}

__kernel void vis_bn_apply(const int N, const int C, const int HW, __global const float* x, __global const float* gamma,
                           __global const float* beta, __global const float* ms, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * HW) return;
  const int c = (int)((id / HW) % C);
  y[id] = (x[id] - ms[c]) * ms[C + c] * gamma[c] + beta[c];
}

// sum(dy) and sum(dy * xhat) per channel -> ms[2C + c], ms[3C + c] (the stats must already be in ms[0 .. 2C)).
__kernel void vis_bn_sums(const int N, const int C, const int HW, __global const float* x, __global const float* dy, __global float* ms) {
  const int c = get_group_id(0), l = get_local_id(0);
  const int total = N * HW;
  const float mean = ms[c], inv = ms[C + c];
  __local float red[VIS_WG];
  float s1 = 0.0f, s2 = 0.0f;
  for (int j = l; j < total; j += VIS_WG) {
    const int n = j / HW;
    const size_t o = VIS_CH(n, c, j - n * HW);
    s1 += dy[o];
    s2 += dy[o] * ((x[o] - mean) * inv);
  }
  const float t1 = vis_wg_sum(s1, red), t2 = vis_wg_sum(s2, red);
  if (l == 0) { ms[2 * C + c] = t1; ms[3 * C + c] = t2; }
}

// Gamma gradient with the statistics in ms[0 .. 2C): sum over N,H,W of dy * (x - mean) * invstd.
__kernel void vis_bn_ggamma(const int N, const int C, const int HW, __global const float* x, __global const float* dy,
                            __global const float* ms, __global float* out) {
  const int c = get_group_id(0), l = get_local_id(0);
  const int total = N * HW;
  const float mean = ms[c], inv = ms[C + c];
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < total; j += VIS_WG) {
    const int n = j / HW;
    const size_t o = VIS_CH(n, c, j - n * HW);
    s += dy[o] * ((x[o] - mean) * inv);
  }
  const float t = vis_wg_sum(s, red);
  if (l == 0) out[c] = t;
}

// dx = gamma * invstd * (dy - sum(dy)/m - xhat * sum(dy*xhat)/m), sums from vis_bn_sums
__kernel void vis_bn_gx_train(const int N, const int C, const int HW, __global const float* x, __global const float* gamma,
                              __global const float* dy, __global const float* ms, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * HW) return;
  const int c = (int)((id / HW) % C);
  const float m = (float)(N * HW), inv = ms[C + c];
  const float xhat = (x[id] - ms[c]) * inv;
  dx[id] = gamma[c] * inv * (dy[id] - ms[2 * C + c] / m - xhat * ms[3 * C + c] / m);
}

// Frozen statistics: dx = dy * gamma * invstd
__kernel void vis_bn_gx_infer(const int N, const int C, const int HW, __global const float* gamma, __global const float* dy,
                              __global const float* ms, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * HW) return;
  const int c = (int)((id / HW) % C);
  dx[id] = dy[id] * gamma[c] * ms[C + c];
}

// beta gradient of every norm layer: sum of dy over N,H,W per channel
__kernel void vis_chan_sum(const int N, const int C, const int HW, __global const float* dy, __global float* out) {
  const int c = get_group_id(0), l = get_local_id(0);
  const int total = N * HW;
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < total; j += VIS_WG) { const int n = j / HW; s += dy[VIS_CH(n, c, j - n * HW)]; }
  const float t = vis_wg_sum(s, red);
  if (l == 0) out[c] = t;
}

// ---- group norm: one workgroup per (sample, group) over Cg*HW contiguous values; ms[4*gid + {0,1,2,3}] =
// mean, invstd, sum(dy*gamma), sum(dy*gamma*xhat) -----------------------------------------------------------
__kernel void vis_gn_stats(const int N, const int C, const int HW, const int G, const float eps, __global const float* x, __global float* ms) {
  const int gid = get_group_id(0), l = get_local_id(0);
  const int count = (C / G) * HW;
  __global const float* p = x + ((size_t)(gid / G) * C + (size_t)(gid % G) * (C / G)) * HW;
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < count; j += VIS_WG) s += p[j];
  const float mean = vis_wg_sum(s, red) / (float)count;
  float q = 0.0f;
  for (int j = l; j < count; j += VIS_WG) { const float d = p[j] - mean; q += d * d; }
  const float var = vis_wg_sum(q, red) / (float)count;
  if (l == 0) { ms[4 * gid] = mean; ms[4 * gid + 1] = rsqrt(var + eps); }
}

__kernel void vis_gn_apply(const int N, const int C, const int HW, const int G, __global const float* x, __global const float* gamma,
                           __global const float* beta, __global const float* ms, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * HW) return;
  const int c = (int)((id / HW) % C), n = (int)(id / ((size_t)C * HW));
  const int g = 4 * (n * G + c / (C / G));
  y[id] = (x[id] - ms[g]) * ms[g + 1] * gamma[c] + beta[c];
}

__kernel void vis_gn_sums(const int N, const int C, const int HW, const int G, __global const float* x, __global const float* gamma,
                          __global const float* dy, __global float* ms) {
  const int gid = get_group_id(0), l = get_local_id(0);
  const int cg = C / G, count = cg * HW;
  const size_t base = ((size_t)(gid / G) * C + (size_t)(gid % G) * cg) * HW;
  const float mean = ms[4 * gid], inv = ms[4 * gid + 1];
  __local float red[VIS_WG];
  float s1 = 0.0f, s2 = 0.0f;
  for (int j = l; j < count; j += VIS_WG) {
    const float dg = dy[base + j] * gamma[(gid % G) * cg + j / HW];
    s1 += dg;
    s2 += dg * ((x[base + j] - mean) * inv);
  }
  const float t1 = vis_wg_sum(s1, red), t2 = vis_wg_sum(s2, red);
  if (l == 0) { ms[4 * gid + 2] = t1; ms[4 * gid + 3] = t2; }
}

__kernel void vis_gn_gx(const int N, const int C, const int HW, const int G, __global const float* x, __global const float* gamma,
                        __global const float* dy, __global const float* ms, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * HW) return;
  const int c = (int)((id / HW) % C), n = (int)(id / ((size_t)C * HW));
  const int g = 4 * (n * G + c / (C / G));
  const float M = (float)((C / G) * HW), inv = ms[g + 1];
  const float xhat = (x[id] - ms[g]) * inv;
  dx[id] = inv * (dy[id] * gamma[c] - ms[g + 2] / M - xhat * ms[g + 3] / M);
}

// gamma gradient: one workgroup per channel, over all samples (the statistics of (n, group of c) come from ms)
__kernel void vis_gn_ggamma(const int N, const int C, const int HW, const int G, __global const float* x, __global const float* dy,
                            __global const float* ms, __global float* out) {
  const int c = get_group_id(0), l = get_local_id(0);
  const int total = N * HW, cgi = c / (C / G);
  __local float red[VIS_WG];
  float s = 0.0f;
  for (int j = l; j < total; j += VIS_WG) {
    const int n = j / HW;
    const size_t o = VIS_CH(n, c, j - n * HW);
    const int g = 4 * (n * G + cgi);
    s += dy[o] * ((x[o] - ms[g]) * ms[g + 1]);
  }
  const float t = vis_wg_sum(s, red);
  if (l == 0) out[c] = t;
}

// ---- resampling ---------------------------------------------------------------------------------------------
inline int vis_near_src(const int d, const float scale, const int in) { return min((int)floor((float)d * scale), in - 1); }

__kernel void vis_up_nearest_fwd(const int NC, const int H, const int W, const int OH, const int OW, const float sh, const float sw,
                                 __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  y[id] = x[((size_t)nc * H + vis_near_src(oy, sh, H)) * W + vis_near_src(ox, sw, W)];
}

// Destination indices d of one axis whose source is i: contiguous (the map is monotone), found from a generous
// estimate that is trimmed to the exact set with the same float expression the forward uses.
inline void vis_near_range(const int i, const int in, const int out, const float scale, int* lo, int* hi) {
  int a = max(0, (int)floor((float)i / scale) - 1), b = min(out - 1, (int)ceil((float)(i + 1) / scale) + 1);
  if (i == in - 1) b = out - 1;
  while (a <= b && vis_near_src(a, scale, in) != i) ++a;
  while (b >= a && vis_near_src(b, scale, in) != i) --b;
  *lo = a; *hi = b;
}

__kernel void vis_up_nearest_bwd(const int NC, const int H, const int W, const int OH, const int OW, const float sh, const float sw,
                                 __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  int ylo, yhi, xlo, xhi;
  vis_near_range(iy, H, OH, sh, &ylo, &yhi);
  vis_near_range(ix, W, OW, sw, &xlo, &xhi);
  __global const float* g = dy + (size_t)nc * OH * OW;
  float acc = 0.0f;
  for (int oy = ylo; oy <= yhi; ++oy)
    for (int ox = xlo; ox <= xhi; ++ox) acc += g[oy * OW + ox];
  dx[id] = acc;
}

// Bilinear taps of destination index d (PyTorch compute_source_index_and_lambda): i0, i1 and weights l0, l1.
inline void vis_bil_tap(const int d, const int in, const int out, const float scale, const int ac, int* i0, int* i1, float* l0, float* l1) {
  if (in == out) { *i0 = d; *i1 = d; *l0 = 1.0f; *l1 = 0.0f; return; }
  float src = ac ? scale * (float)d : scale * ((float)d + 0.5f) - 0.5f;
  if (!ac && src < 0.0f) src = 0.0f;
  const int a = min((int)floor(src), in - 1);
  const float w1 = min(max(src - (float)a, 0.0f), 1.0f);
  *i0 = a; *i1 = a + (a < in - 1 ? 1 : 0); *l0 = 1.0f - w1; *l1 = w1;
}

__kernel void vis_up_bilinear_fwd(const int NC, const int H, const int W, const int OH, const int OW, const int ac, const float sh, const float sw,
                                  __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  int y0, y1, x0, x1; float wy0, wy1, wx0, wx1;
  vis_bil_tap(oy, H, OH, sh, ac, &y0, &y1, &wy0, &wy1);
  vis_bil_tap(ox, W, OW, sw, ac, &x0, &x1, &wx0, &wx1);
  __global const float* p = x + (size_t)nc * H * W;
  const float top = wx0 * p[y0 * W + x0] + wx1 * p[y0 * W + x1];
  const float bot = wx0 * p[y1 * W + x0] + wx1 * p[y1 * W + x1];
  y[id] = wy0 * top + wy1 * bot;
}

// Gather: the weight with which destination d reads source pixel i (0 when it does not).
inline float vis_bil_weight(const int d, const int i, const int in, const int out, const float scale, const int ac) {
  int i0, i1; float l0, l1;
  vis_bil_tap(d, in, out, scale, ac, &i0, &i1, &l0, &l1);
  return (i0 == i ? l0 : 0.0f) + (i1 == i ? l1 : 0.0f);
}

// Destinations that can touch source i: those with source position in (i-1, i+1); generous bounds, exact weights.
inline void vis_bil_range(const int i, const int in, const int out, const float scale, const int ac, int* lo, int* hi) {
  int a, b;
  if (ac) {
    if (scale <= 0.0f) { a = 0; b = out - 1; }
    else { a = (int)floor((float)(i - 1) / scale) - 1; b = (int)ceil((float)(i + 1) / scale) + 1; }
  } else {
    a = (int)floor(((float)(i - 1) + 0.5f) / scale - 0.5f) - 1;
    b = (int)ceil(((float)(i + 1) + 0.5f) / scale - 0.5f) + 1;
    if (i == 0) a = 0;                 // sources below 0 are clamped to 0
  }
  if (i == in - 1) b = out - 1;        // sources past the end are clamped to the last pixel
  *lo = max(a, 0); *hi = min(b, out - 1);
}

__kernel void vis_up_bilinear_bwd(const int NC, const int H, const int W, const int OH, const int OW, const int ac, const float sh, const float sw,
                                  __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  int ylo, yhi, xlo, xhi;
  vis_bil_range(iy, H, OH, sh, ac, &ylo, &yhi);
  vis_bil_range(ix, W, OW, sw, ac, &xlo, &xhi);
  __global const float* g = dy + (size_t)nc * OH * OW;
  float acc = 0.0f;
  for (int oy = ylo; oy <= yhi; ++oy) {
    const float wy = vis_bil_weight(oy, iy, H, OH, sh, ac);
    if (wy == 0.0f) continue;
    for (int ox = xlo; ox <= xhi; ++ox) {
      const float wx = vis_bil_weight(ox, ix, W, OW, sw, ac);
      if (wx != 0.0f) acc += wy * wx * g[oy * OW + ox];
    }
  }
  dx[id] = acc;
}

// ---- pixel shuffle: both directions are gathers per output element ----------------------------------------------
// out[n, c, h*r+i, w*r+j] = in[n, c*r*r + i*r + j, h, w]    (x is [N, Cout*r*r, H, W])
__kernel void vis_pixel_shuffle(const int N, const int Cout, const int H, const int W, const int r, __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  const int OH = H * r, OW = W * r;
  if (id >= (size_t)N * Cout * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), c = (int)((id / ((size_t)OW * OH)) % Cout), n = (int)(id / ((size_t)OW * OH * Cout));
  const int ci = c * r * r + (oy % r) * r + (ox % r);
  y[id] = x[(((size_t)n * Cout * r * r + ci) * H + oy / r) * W + ox / r];
}

// out[n, c*r*r + i*r + j, h, w] = in[n, c, h*r+i, w*r+j]    (x is [N, C, OH*r, OW*r])
__kernel void vis_pixel_unshuffle(const int N, const int C, const int OH, const int OW, const int r, __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)N * C * r * r * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), co = (int)((id / ((size_t)OW * OH)) % (C * r * r)), n = (int)(id / ((size_t)OW * OH * C * r * r));
  const int c = co / (r * r), rem = co % (r * r);
  y[id] = x[(((size_t)n * C + c) * (OH * r) + oy * r + rem / r) * (OW * r) + ox * r + rem % r];
}

// ---- padding --------------------------------------------------------------------------------------------------
// Input index read by output index o (constant: -1 for the fill). Reflect needs pad < n (the builder enforces it).
inline int vis_pad_src(int o, const int n, const int lo, const int mode) {
  int i = o - lo;
  if (i >= 0 && i < n) return i;
  if (mode == 0) return -1;
  if (mode == 1) { if (i < 0) i = -i; if (i >= n) i = 2 * (n - 1) - i; return i; }
  return i < 0 ? 0 : n - 1;
}

__kernel void vis_pad_fwd(const int NC, const int H, const int W, const int OH, const int OW, const int l, const int t, const int mode,
                          const float value, __global const float* x, __global float* y) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * OH * OW) return;
  const int ox = (int)(id % OW), oy = (int)((id / OW) % OH), nc = (int)(id / ((size_t)OW * OH));
  const int iy = vis_pad_src(oy, H, t, mode), ix = vis_pad_src(ox, W, l, mode);
  y[id] = (iy < 0 || ix < 0) ? value : x[((size_t)nc * H + iy) * W + ix];
}

// Output indices of one axis that read input index i, as up to three inclusive ranges a[k]..b[k]:
// constant: the shifted index; reflect: that plus the mirrored positions inside the pads; replicate: an edge
// pixel also owns the whole pad on its side (one contiguous range).
inline int vis_pad_ranges(const int i, const int n, const int lo, const int hi, const int mode, int* a, int* b) {
  const int on = n + lo + hi;
  if (mode == 2) {
    a[0] = (i == 0) ? 0 : i + lo;
    b[0] = (i == n - 1) ? on - 1 : i + lo;
    return 1;
  }
  int cnt = 0;
  const int c = i + lo;
  if (c >= 0 && c < on) { a[cnt] = c; b[cnt] = c; ++cnt; }
  if (mode == 1) {
    if (i >= 1 && i <= lo) { a[cnt] = lo - i; b[cnt] = lo - i; ++cnt; }
    if (i >= n - 1 - hi && i <= n - 2) { a[cnt] = lo + 2 * (n - 1) - i; b[cnt] = lo + 2 * (n - 1) - i; ++cnt; }
  }
  return cnt;
}

__kernel void vis_pad_bwd(const int NC, const int H, const int W, const int OH, const int OW, const int l, const int r, const int t, const int b,
                          const int mode, __global const float* dy, __global float* dx) {
  const size_t id = get_global_id(0);
  if (id >= (size_t)NC * H * W) return;
  const int ix = (int)(id % W), iy = (int)((id / W) % H), nc = (int)(id / ((size_t)W * H));
  int ya[3], yb[3], xa[3], xb[3];
  const int ny = vis_pad_ranges(iy, H, t, b, mode, ya, yb), nx = vis_pad_ranges(ix, W, l, r, mode, xa, xb);
  __global const float* g = dy + (size_t)nc * OH * OW;
  float acc = 0.0f;
  for (int a = 0; a < ny; ++a)
    for (int oy = ya[a]; oy <= yb[a]; ++oy)
      for (int c = 0; c < nx; ++c)
        for (int ox = xa[c]; ox <= xb[c]; ++ox) acc += g[oy * OW + ox];
  dx[id] = acc;
}

#pragma OPENCL FP_CONTRACT ON
)CLC";
}  // namespace aic::cl
