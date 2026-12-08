// OpenCL C kernels of the "tensor" op family (core/tensor_ops.h). Compiled together with kernels_src.cpp as
// one program (see cl_api.cpp), so every name here starts with tn_. Portable OpenCL 1.2, fp32 only, no float
// atomics: reductions are one work-item per output (small reductions) or one 64-lane work-group per output with
// a fixed-order local-memory tree (large ones), so results are deterministic. Local memory use: <= 512 B.
// Index maps are 5-D: dims are padded with 1, strides with 0 (host side: core/tensor_ops.cpp plans).
namespace aic::cl {
extern const char* const kTensorKernelSource;
const char* const kTensorKernelSource = R"CLC(
// ---- tensor family ---------------------------------------------------------------------------
float tn_sigmoid(const float x) { return 1.0f / (1.0f + exp(-x)); }
// above the threshold softplus is the identity (and exp would overflow)
float tn_softplus(const float x, const float beta, const float thr) { return x * beta > thr ? x : log1p(exp(x * beta)) / beta; }
// integer exponents go through pown so a negative base is well defined whatever the driver does for pow()
float tn_pow(const float x, const float p) { return (p == rint(p) && fabs(p) <= 1024.0f) ? pown(x, (int)p) : pow(x, p); }

float tn_act_fwd(const int k, const float x, const float p0, const float p1) {
  switch (k) {
    case 0: return tn_sigmoid(x);
    case 1: return fmin(fmax(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    case 2: return x * fmin(fmax(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    case 3: return fmin(fmax(x, 0.0f), 6.0f);
    case 4: return x > 0.0f ? x : p0 * x;
    case 5: return x * tn_sigmoid(2.0f * 0.7978845608028654f * (x + 0.044715f * x * x * x));  // = 0.5 x (1 + tanh(u)), no cancellation
    case 6: return x * tn_sigmoid(1.702f * x);
    case 7: return tn_softplus(x, p0, p1);
    case 8: return x > 0.0f ? x : p0 * expm1(x);
    case 9: return x * tanh(tn_softplus(x, 1.0f, 20.0f));
    case 10: return exp(x);
    case 11: return log(x);
    case 12: return sqrt(x);
    case 13: return 1.0f / sqrt(x);
    case 14: return -x;
    case 15: return fabs(x);
    case 16: return x * x;
    case 17: return tn_pow(x, p0);
    case 18: return fmin(fmax(x, p0), p1);
  }
  return x;
}

// s is x, or the output y for sigmoid / exp / sqrt / rsqrt (act_grad_reads_output on the host)
float tn_act_bwd(const int k, const float s, const float g, const float p0, const float p1) {
  switch (k) {
    case 0: return g * s * (1.0f - s);
    case 1: return (s > -3.0f && s < 3.0f) ? g / 6.0f : 0.0f;
    case 2: return s <= -3.0f ? 0.0f : (s < 3.0f ? g * (s / 3.0f + 0.5f) : g);
    case 3: return (s > 0.0f && s < 6.0f) ? g : 0.0f;
    case 4: return s > 0.0f ? g : g * p0;
    case 5: {
      const float q = tn_sigmoid(2.0f * 0.7978845608028654f * (s + 0.044715f * s * s * s));
      return g * (q + s * 2.0f * q * (1.0f - q) * 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * s * s));
    }
    case 6: { const float q = tn_sigmoid(1.702f * s); return g * (q + 1.702f * s * q * (1.0f - q)); }
    case 7: return s * p0 > p1 ? g : g * tn_sigmoid(s * p0);
    case 8: return s > 0.0f ? g : g * p0 * exp(s);
    case 9: { const float t = tanh(tn_softplus(s, 1.0f, 20.0f)); return g * (t + s * tn_sigmoid(s) * (1.0f - t * t)); }
    case 10: return g * s;
    case 11: return g / s;
    case 12: return g / (2.0f * s);
    case 13: return -0.5f * g * s * s * s;
    case 14: return -g;
    case 15: return s > 0.0f ? g : (s < 0.0f ? -g : 0.0f);
    case 16: return 2.0f * s * g;
    case 17: return p0 == 0.0f ? 0.0f : g * p0 * tn_pow(s, p0 - 1.0f);
    case 18: return (s > p0 && s < p1) ? g : 0.0f;
  }
  return 0.0f;
}

__kernel void tn_act(const int n, const int kind, const float p0, const float p1, __global const float* x, __global float* y) {
  const int i = get_global_id(0);
  if (i < n) y[i] = tn_act_fwd(kind, x[i], p0, p1);
}
__kernel void tn_act_grad(const int n, const int kind, const float p0, const float p1, __global const float* s,
                          __global const float* dy, __global float* dx) {
  const int i = get_global_id(0);
  if (i < n) dx[i] = tn_act_bwd(kind, s[i], dy[i], p0, p1);
}
__kernel void tn_fill(const int n, const float v, __global float* y) { const int i = get_global_id(0); if (i < n) y[i] = v; }

// Broadcasting binary op: strides are 0 on the axes where an operand is repeated. kind: 0 add, 1 sub, 2 mul, 3 div.
__kernel void tn_bin(const int n, const int kind, const int d1, const int d2, const int d3, const int d4,
                     const int a0, const int a1, const int a2, const int a3, const int a4,
                     const int b0, const int b1, const int b2, const int b3, const int b4,
                     __global const float* a, __global const float* b, __global float* y) {
  const int i = get_global_id(0);
  if (i >= n) return;
  int r = i;
  const int c4 = r % d4; r /= d4;
  const int c3 = r % d3; r /= d3;
  const int c2 = r % d2; r /= d2;
  const int c1 = r % d1; r /= d1;
  const int c0 = r;
  const float u = a[c0 * a0 + c1 * a1 + c2 * a2 + c3 * a3 + c4 * a4];
  const float v = b[c0 * b0 + c1 * b1 + c2 * b2 + c3 * b3 + c4 * b4];
  y[i] = kind == 0 ? u + v : kind == 1 ? u - v : kind == 2 ? u * v : u / v;
}

// y[i] = scale * x[base + sum c_k s_k]: expand, permute, slice, flip (negative stride)
__kernel void tn_gather(const int n, const int base, const float scale, const int d1, const int d2, const int d3, const int d4,
                        const int s0, const int s1, const int s2, const int s3, const int s4,
                        __global const float* x, __global float* y) {
  const int i = get_global_id(0);
  if (i >= n) return;
  int r = i;
  const int c4 = r % d4; r /= d4;
  const int c3 = r % d3; r /= d3;
  const int c2 = r % d2; r /= d2;
  const int c1 = r % d1; r /= d1;
  const int c0 = r;
  y[i] = scale * x[base + c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3 + c4 * s4];
}

// constant padding: output coordinates minus the low padding must land inside the input
__kernel void tn_pad(const int n, const float value, const int od1, const int od2, const int od3, const int od4,
                     const int id0, const int id1, const int id2, const int id3, const int id4,
                     const int lo0, const int lo1, const int lo2, const int lo3, const int lo4,
                     __global const float* x, __global float* y) {
  const int i = get_global_id(0);
  if (i >= n) return;
  int r = i;
  const int q4 = r % od4 - lo4; r /= od4;
  const int q3 = r % od3 - lo3; r /= od3;
  const int q2 = r % od2 - lo2; r /= od2;
  const int q1 = r % od1 - lo1; r /= od1;
  const int q0 = r - lo0;
  if (q0 < 0 || q0 >= id0 || q1 < 0 || q1 >= id1 || q2 < 0 || q2 >= id2 || q3 < 0 || q3 >= id3 || q4 < 0 || q4 >= id4) y[i] = value;
  else y[i] = x[(((q0 * id1 + q1) * id2 + q2) * id3 + q3) * id4 + q4];
}

// y[o * alen_out + off + a, inner] = x[o, a, inner]: one input of a concatenation
__kernel void tn_concat(const int n, const int alen_in, const int alen_out, const int inner, const int off,
                        __global const float* x, __global float* y) {
  const int e = get_global_id(0);
  if (e >= n) return;
  const int in = e % inner;
  const int t = e / inner;
  y[((t / alen_in) * alen_out + off + t % alen_in) * inner + in] = x[e];
}

__kernel void tn_roll(const int n, const int len, const int inner, const int shift, __global const float* x, __global float* y) {
  const int i = get_global_id(0);
  if (i >= n) return;
  const int in = i % inner;
  const int t = i / inner;
  const int a = t % len;
  y[i] = x[((t / len) * len + (a - shift + len) % len) * inner + in];
}

// one work-item per line of [outer, len, inner]; sequential, with Neumaier compensation: the CPU reference accumulates in
// double, and a plain float running sum over thousands of elements would drift from it by far more than one rounding
__kernel void tn_cumsum(const int lines, const int len, const int inner, const int reverse, __global const float* x, __global float* y) {
  const int line = get_global_id(0);
  if (line >= lines) return;
  const int base = (line / inner) * len * inner + line % inner;
  float acc = 0.0f, comp = 0.0f;
  for (int i = 0; i < len; ++i) {
    const int at = base + (reverse ? len - 1 - i : i) * inner;
    const float v = x[at];
    const float t = acc + v;
    comp += (fabs(acc) >= fabs(v)) ? ((acc - t) + v) : ((v - t) + acc);
    acc = t;
    y[at] = acc + comp;
  }
}

// ---- reductions ----------------------------------------------------------------------------
// mode: 0 sum, 1 mean (sum * scale), 2 max, 3 index of the first max. Kept axes (kd/ks) enumerate the outputs,
// reduced axes (rd/rs) the elements of one group; the reduced index r counts row-major over rd.
#define TN_KEPT_BASE(o) \
  int kr = (o); \
  const int k4 = kr % kd4; kr /= kd4; \
  const int k3 = kr % kd3; kr /= kd3; \
  const int k2 = kr % kd2; kr /= kd2; \
  const int k1 = kr % kd1; kr /= kd1; \
  const int kb = kr * ks0 + k1 * ks1 + k2 * ks2 + k3 * ks3 + k4 * ks4;

#define TN_RED_ARGS \
  const int kd1, const int kd2, const int kd3, const int kd4, const int ks0, const int ks1, const int ks2, const int ks3, const int ks4, \
  const int rd0, const int rd1, const int rd2, const int rd3, const int rd4, const int rs0, const int rs1, const int rs2, const int rs3, const int rs4

// one work-item per output
__kernel void tn_reduce_t(const int n_out, const int mode, const float scale, TN_RED_ARGS, __global const float* x, __global float* y) {
  const int o = get_global_id(0);
  if (o >= n_out) return;
  TN_KEPT_BASE(o)
  float acc = 0.0f, best = 0.0f;
  int best_r = 0, r = 0;
  for (int r0 = 0; r0 < rd0; ++r0)
    for (int r1 = 0; r1 < rd1; ++r1)
      for (int r2 = 0; r2 < rd2; ++r2)
        for (int r3 = 0; r3 < rd3; ++r3)
          for (int r4 = 0; r4 < rd4; ++r4, ++r) {
            const float v = x[kb + r0 * rs0 + r1 * rs1 + r2 * rs2 + r3 * rs3 + r4 * rs4];
            if (mode < 2) acc += v;
            else if (r == 0 || v > best) { best = v; best_r = r; }  // strict '>' keeps the first of equal maxima
          }
  y[o] = mode == 3 ? (float)best_r : mode == 2 ? best : acc * scale;
}

// one 64-lane work-group per output: lane l takes r = l, l + 64, ... (increasing), then a tree in local memory
__kernel void tn_reduce_g(const int n_out, const int R, const int mode, const float scale, TN_RED_ARGS,
                          __global const float* x, __global float* y) {
  const int o = get_group_id(0), l = get_local_id(0);
  TN_KEPT_BASE(o)
  float acc = 0.0f, best = -INFINITY;
  int best_r = INT_MAX;
  for (int r = l; r < R; r += 64) {
    int t = r;
    const int t4 = t % rd4; t /= rd4;
    const int t3 = t % rd3; t /= rd3;
    const int t2 = t % rd2; t /= rd2;
    const int t1 = t % rd1; t /= rd1;
    const float v = x[kb + t * rs0 + t1 * rs1 + t2 * rs2 + t3 * rs3 + t4 * rs4];
    if (mode < 2) acc += v;
    else if (best_r == INT_MAX || v > best) { best = v; best_r = r; }
  }
  __local float pv[64];
  __local int pi[64];
  pv[l] = mode < 2 ? acc : best;
  pi[l] = best_r;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1) {
    if (l < s) {
      if (mode < 2) pv[l] += pv[l + s];
      else if (pv[l + s] > pv[l] || (pv[l + s] == pv[l] && pi[l + s] < pi[l])) { pv[l] = pv[l + s]; pi[l] = pi[l + s]; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (l == 0) y[o] = mode == 3 ? (float)pi[0] : mode == 2 ? pv[0] : pv[0] * scale;
}

// dx[group's first maximum] = dy[group]; dx must be zeroed first (groups are disjoint, so no write conflicts)
__kernel void tn_reduce_scatter(const int n_out, const int R, TN_RED_ARGS, __global const float* idx, __global const float* dy,
                                __global float* dx) {
  const int o = get_global_id(0);
  if (o >= n_out) return;
  TN_KEPT_BASE(o)
  int t = clamp((int)idx[o], 0, R - 1);
  const int t4 = t % rd4; t /= rd4;
  const int t3 = t % rd3; t /= rd3;
  const int t2 = t % rd2; t /= rd2;
  const int t1 = t % rd1; t /= rd1;
  dx[kb + t * rs0 + t1 * rs1 + t2 * rs2 + t3 * rs3 + t4 * rs4] = dy[o];
}

// ---- softmax over the last axis -------------------------------------------------------------
// one 64-lane group per row (stable: the row max is subtracted); islog: log_softmax
__kernel void tn_softmax(const int rows, const int cols, const int islog, __global const float* x, __global float* y) {
  const int row = get_group_id(0), l = get_local_id(0);
  __global const float* xr = x + (size_t)row * cols;
  __global float* yr = y + (size_t)row * cols;
  __local float red[64];
  float m = -INFINITY;
  for (int c = l; c < cols; c += 64) m = fmax(m, xr[c]);
  red[l] = m;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1) { if (l < s) red[l] = fmax(red[l], red[l + s]); barrier(CLK_LOCAL_MEM_FENCE); }
  m = red[0];
  red[l] = m;  // see ce_max in kernels_src.cpp
  barrier(CLK_LOCAL_MEM_FENCE);
  float sum = 0.0f;
  for (int c = l; c < cols; c += 64) sum += exp(xr[c] - m);
  red[l] = sum;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int s = 32; s > 0; s >>= 1) { if (l < s) red[l] += red[l + s]; barrier(CLK_LOCAL_MEM_FENCE); }
  sum = red[0];
  const float lse = log(sum);
  for (int c = l; c < cols; c += 64) yr[c] = islog ? xr[c] - m - lse : exp(xr[c] - m) / sum;
}
// short rows (<= 16 columns): one work-item per row
__kernel void tn_softmax_small(const int rows, const int cols, const int islog, __global const float* x, __global float* y) {
  const int row = get_global_id(0);
  if (row >= rows) return;
  __global const float* xr = x + (size_t)row * cols;
  __global float* yr = y + (size_t)row * cols;
  float m = xr[0];
  for (int c = 1; c < cols; ++c) m = fmax(m, xr[c]);
  float sum = 0.0f;
  for (int c = 0; c < cols; ++c) sum += exp(xr[c] - m);
  const float lse = log(sum);
  for (int c = 0; c < cols; ++c) yr[c] = islog ? xr[c] - m - lse : exp(xr[c] - m) / sum;
}
// softmax: dx = y (dy - sum(dy y));  log_softmax: dx = dy - exp(y) sum(dy)
__kernel void tn_softmax_grad(const int rows, const int cols, const int islog, __global const float* y, __global const float* dy,
                              __global float* dx) {
  const int row = get_group_id(0), l = get_local_id(0);
  __global const float* yr = y + (size_t)row * cols;
  __global const float* gr = dy + (size_t)row * cols;
  __global float* dr = dx + (size_t)row * cols;
  __local float red[64];
  float s = 0.0f;
  for (int c = l; c < cols; c += 64) s += islog ? gr[c] : gr[c] * yr[c];
  red[l] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int t = 32; t > 0; t >>= 1) { if (l < t) red[l] += red[l + t]; barrier(CLK_LOCAL_MEM_FENCE); }
  s = red[0];
  for (int c = l; c < cols; c += 64) dr[c] = islog ? gr[c] - exp(yr[c]) * s : yr[c] * (gr[c] - s);
}
__kernel void tn_softmax_grad_small(const int rows, const int cols, const int islog, __global const float* y, __global const float* dy,
                                    __global float* dx) {
  const int row = get_global_id(0);
  if (row >= rows) return;
  __global const float* yr = y + (size_t)row * cols;
  __global const float* gr = dy + (size_t)row * cols;
  __global float* dr = dx + (size_t)row * cols;
  float s = 0.0f;
  for (int c = 0; c < cols; ++c) s += islog ? gr[c] : gr[c] * yr[c];
  for (int c = 0; c < cols; ++c) dr[c] = islog ? gr[c] - exp(yr[c]) * s : yr[c] * (gr[c] - s);
}
)CLC";
}  // namespace aic::cl
