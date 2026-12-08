// OpenCL C kernels of the CTC loss. Compiled in the same program as the other kernel sources (every name starts with ctc_).
// Oracle: backends/cpu/kernels_ctc.cpp (same recursions in double; definitions and conventions: core/graph_ctc.h).
//
// One 128-lane work-group per sample. The lanes stride over the 2S+1 states of the extended label sequence; time is a
// sequential loop with a global-memory barrier per frame (the rows live in global scratch, so the number of states is not
// limited by local memory). "log 0" is -1e30 (never -inf: no arithmetic on infinities). No float atomics anywhere: the
// per-class posterior sums are done by one "leader" lane per distinct label (repeated labels are chained through a successor
// list), the blank by a fixed-order tree reduction, so results are deterministic.
namespace aic::cl {
extern const char* const kCtcKernelSource;
const char* const kCtcKernelSource = R"CLC(
#define CTC_LW 128
#define CTC_NEG (-1.0e30f)
#define CTC_DEAD (-1.0e29f)

inline float ctc_lse(float a, float b) {
  const float m = fmax(a, b);
  if (m <= CTC_DEAD) return CTC_NEG;
  return m + log(exp(a - m) + exp(b - m));
}
// log-probability as the kernels see it: garbage (NaN, huge) means "probability zero"
inline float ctc_lp(__global const float* lp, int idx) {
  const float x = lp[idx];
  return (x == x && x > -1.0e30f && x < 1.0e30f) ? x : CTC_NEG;
}
inline int ctc_len(float v, int hi) { return !(v >= 0.0f) ? 0 : (v >= (float)hi ? hi : (int)v); }
// label of state s of the extended sequence (blank, l1, blank, l2, ...); only called for validated targets
inline int ctc_lab(__global const float* trow, int blank, int s) { return (s & 1) ? (int)trow[s >> 1] : blank; }
inline float ctc_rsum(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = CTC_LW / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; red[l] = r; barrier(CLK_LOCAL_MEM_FENCE); return r;  // see ce_max
}
// number of target ids of this sample that are not integers in [0,C) or equal the blank (the same for every lane)
inline int ctc_bad_targets(__local float* red, __global const float* trow, int Sb, int C, int blank) {
  float bad = 0.0f;
  for (int k = get_local_id(0); k < Sb; k += CTC_LW) {
    const float v = trow[k];
    if (!(v >= 0.0f && v < (float)C && v == floor(v)) || (int)v == blank) bad += 1.0f;
  }
  return ctc_rsum(red, bad) > 0.5f;
}
inline float ctc_inf() { return as_float(0x7F800000); }

// Per-sample loss (after zero_infinity) into out[b] (to_out) or sc[nll_ofs + b]. sc also holds 2 * (2S+1) floats of rows per sample.
__kernel void ctc_fwd(const int B, const int T, const int C, const int S, const int blank, const int zero_inf,
                      __global const float* lp, __global const float* tgt, __global const float* il, __global const float* tl,
                      __global float* sc, const int nll_ofs, const int to_out, __global float* out) {
  const int b = get_group_id(0);
  if (b >= B) return;
  const int l = get_local_id(0);
  __local float red[CTC_LW];
  const int Tb = ctc_len(il[b], T), Sb = ctc_len(tl[b], S), Sp = 2 * Sb + 1, Spm = 2 * S + 1;
  __global const float* trow = tgt + (size_t)b * S;
  __global const float* lpb = lp + (size_t)b * T * C;
  __global float* r0 = sc + (size_t)b * 2 * Spm;
  __global float* r1 = r0 + Spm;
  float nll = 0.0f;
  const int bad = ctc_bad_targets(red, trow, Sb, C, blank);
  if (bad || (Tb == 0 && Sb > 0)) nll = ctc_inf();
  else if (Tb > 0) {
    for (int s = l; s < Sp; s += CTC_LW) r0[s] = s == 0 ? ctc_lp(lpb, blank) : (s == 1 ? ctc_lp(lpb, ctc_lab(trow, blank, 1)) : CTC_NEG);
    barrier(CLK_GLOBAL_MEM_FENCE);
    for (int t = 1; t < Tb; ++t) {
      __global const float* prev = (t & 1) ? r0 : r1;
      __global float* cur = (t & 1) ? r1 : r0;
      for (int s = l; s < Sp; s += CTC_LW) {
        const int c = ctc_lab(trow, blank, s);
        float a = prev[s];
        if (s >= 1) a = ctc_lse(a, prev[s - 1]);
        if (s >= 2 && c != blank && c != ctc_lab(trow, blank, s - 2)) a = ctc_lse(a, prev[s - 2]);
        cur[s] = a <= CTC_DEAD ? CTC_NEG : fmax(a + ctc_lp(lpb, t * C + c), CTC_NEG);
      }
      barrier(CLK_GLOBAL_MEM_FENCE);
    }
    __global const float* last = ((Tb - 1) & 1) ? r1 : r0;
    float ll = last[Sp - 1];
    if (Sp > 1) ll = ctc_lse(ll, last[Sp - 2]);
    nll = ll <= CTC_DEAD ? ctc_inf() : -ll;
  }
  if (zero_inf && isinf(nll)) nll = 0.0f;
  if (l == 0) (to_out ? out : sc + nll_ofs)[b] = nll;
}

// out[0] = sum_b nll_b / (mean ? max(target_len_b, 1) * B : 1); one work-group, fixed summation order.
__kernel void ctc_finish(const int B, const int S, const int mean, __global const float* sc, const int nll_ofs, __global const float* tl, __global float* out) {
  __global const float* nll = sc + nll_ofs;
  __local float red[CTC_LW];
  const int l = get_local_id(0);
  float a = 0.0f;
  for (int b = l; b < B; b += CTC_LW) {
    float v = nll[b];
    if (mean) v /= fmax((float)ctc_len(tl[b], S), 1.0f);
    a += v;
  }
  a = ctc_rsum(red, a);
  if (l == 0) out[0] = mean ? a / (float)B : a;
}

// Gradient w.r.t. the log-probabilities. scratch per sample (stride `per`): alpha table [T][2S+1], beta rows [2][2S+1],
// successor list [S], leader flags [S]. dy (may be unused) holds the upstream gradient of each per-sample loss.
__kernel void ctc_bwd(const int B, const int T, const int C, const int S, const int blank, const int reduction, const int has_dy,
                      __global const float* lp, __global const float* tgt, __global const float* il, __global const float* tl,
                      __global const float* dy, __global float* sc, const int per, __global float* dlp) {
  const int b = get_group_id(0);
  if (b >= B) return;
  const int l = get_local_id(0);
  __local float red[CTC_LW];
  const int Tb = ctc_len(il[b], T), Sb = ctc_len(tl[b], S), Sp = 2 * Sb + 1, Spm = 2 * S + 1;
  __global const float* trow = tgt + (size_t)b * S;
  __global const float* lpb = lp + (size_t)b * T * C;
  __global float* g = dlp + (size_t)b * T * C;
  __global float* A = sc + (size_t)b * per;
  __global float* beta0 = A + (size_t)T * Spm;
  __global float* beta1 = beta0 + Spm;
  __global float* succ = A + (size_t)(T + 2) * Spm;
  __global float* lead = succ + S;
  const int bad = ctc_bad_targets(red, trow, Sb, C, blank);
  if (bad || Tb == 0) {  // impossible or empty: zero gradient
    for (int i = l; i < T * C; i += CTC_LW) g[i] = 0.0f;
    return;
  }
  // ---- alpha table
  for (int s = l; s < Sp; s += CTC_LW) A[s] = s == 0 ? ctc_lp(lpb, blank) : (s == 1 ? ctc_lp(lpb, ctc_lab(trow, blank, 1)) : CTC_NEG);
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (int t = 1; t < Tb; ++t) {
    __global const float* prev = A + (size_t)(t - 1) * Spm;
    __global float* cur = A + (size_t)t * Spm;
    for (int s = l; s < Sp; s += CTC_LW) {
      const int c = ctc_lab(trow, blank, s);
      float a = prev[s];
      if (s >= 1) a = ctc_lse(a, prev[s - 1]);
      if (s >= 2 && c != blank && c != ctc_lab(trow, blank, s - 2)) a = ctc_lse(a, prev[s - 2]);
      cur[s] = a <= CTC_DEAD ? CTC_NEG : fmax(a + ctc_lp(lpb, t * C + c), CTC_NEG);
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
  __global const float* lastA = A + (size_t)(Tb - 1) * Spm;
  float ll = lastA[Sp - 1];
  if (Sp > 1) ll = ctc_lse(ll, lastA[Sp - 2]);
  if (ll <= CTC_DEAD) {  // impossible alignment: zero gradient
    for (int i = l; i < T * C; i += CTC_LW) g[i] = 0.0f;
    return;
  }
  const float nll = -ll;
  const float scale = (has_dy ? dy[b] : 1.0f) * (reduction == 1 ? 1.0f / ((float)B * fmax((float)Sb, 1.0f)) : 1.0f);
  // frames at or beyond the input length have no gradient
  for (int i = Tb * C + l; i < T * C; i += CTC_LW) g[i] = 0.0f;
  // ---- successor lists: succ[k] = next position with the same id (-1 = none), lead[k] = 1 when no earlier position has it
  for (int k = l; k < Sb; k += CTC_LW) {
    const float id = trow[k];
    float nx = -1.0f, ld = 1.0f;
    for (int j = 0; j < Sb; ++j) {
      if (trow[j] == id) { if (j < k) ld = 0.0f; else if (j > k && nx < 0.0f) nx = (float)j; }
    }
    succ[k] = nx; lead[k] = ld;
  }
  // ---- beta rows, backwards in time, gradient of each frame as soon as its beta row exists
  __global float* cb = beta0;
  __global float* nb = beta1;
  for (int s = l; s < Sp; s += CTC_LW) cb[s] = s >= Sp - 2 ? ctc_lp(lpb, (Tb - 1) * C + ctc_lab(trow, blank, s)) : CTC_NEG;
  barrier(CLK_GLOBAL_MEM_FENCE);
  for (int t = Tb - 1; t >= 0; --t) {
    for (int c = l; c < C; c += CTC_LW) g[(size_t)t * C + c] = 0.0f;
    barrier(CLK_GLOBAL_MEM_FENCE);
    __global const float* At = A + (size_t)t * Spm;
    // blank: the even states
    const float lpbl = ctc_lp(lpb, t * C + blank);
    float part = 0.0f;
    for (int e = l; 2 * e < Sp; e += CTC_LW) {
      const float ab = At[2 * e] + cb[2 * e];
      if (ab > CTC_DEAD) part += exp(fmin(ab - lpbl + nll, 30.0f));
    }
    part = ctc_rsum(red, part);
    if (l == 0) g[(size_t)t * C + blank] = -scale * part;
    // the other classes: one leader lane per distinct id walks the chain of its positions
    for (int k = l; k < Sb; k += CTC_LW) {
      if (lead[k] == 0.0f) continue;
      const int c = (int)trow[k];
      const float lpc = ctc_lp(lpb, t * C + c);
      float sum = 0.0f;
      for (int j = k; j >= 0; j = (int)succ[j]) {
        const float ab = At[2 * j + 1] + cb[2 * j + 1];
        if (ab > CTC_DEAD) sum += exp(fmin(ab - lpc + nll, 30.0f));
      }
      g[(size_t)t * C + c] = -scale * sum;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
    if (t > 0) {
      for (int s = l; s < Sp; s += CTC_LW) {
        const int c = ctc_lab(trow, blank, s);
        float v = cb[s];
        if (s + 1 < Sp) v = ctc_lse(v, cb[s + 1]);
        if (s + 2 < Sp) { const int c2 = ctc_lab(trow, blank, s + 2); if (c2 != blank && c2 != c) v = ctc_lse(v, cb[s + 2]); }
        nb[s] = v <= CTC_DEAD ? CTC_NEG : fmax(v + ctc_lp(lpb, (t - 1) * C + c), CTC_NEG);
      }
      barrier(CLK_GLOBAL_MEM_FENCE);
      __global float* tmp = cb; cb = nb; nb = tmp;
    }
  }
}
)CLC";
}  // namespace aic::cl
