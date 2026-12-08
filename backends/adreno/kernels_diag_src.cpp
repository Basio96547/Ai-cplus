// OpenCL C diagnostic kernels, built into the program only when AIC_DIAG_KERNELS is set (tests/test_gpu_determinism.cpp sets it).
// They exist to find out WHY the 256-lane LayerNorm of kernels_src.cpp returns a wrong row once in ~600 launches on an Adreno 830
// while the 64-lane attention reductions never do: copies of that kernel with a different group width, a stronger barrier, a
// volatile local pointer and a sequential lane-0 sum, plus a reduction micro-kernel with no global reads at all whose integer
// sums are exact, so any wrong group is a local-memory / barrier failure and nothing else. Uses LNW-independent macros only.
namespace aic::cl {
extern const char* const kDiagKernelSource;
const char* const kDiagKernelSource = R"CLC(
#define DBAR_L barrier(CLK_LOCAL_MEM_FENCE)
#define DBAR_LG barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)

// tree sum of one float2 per lane over W lanes, the same steps as ln_sum2
#define DIAG_SUM_TREE(NAME, W, BAR) \
inline float2 NAME(__local float2* red, float2 v) { \
  const int l = get_local_id(0); \
  red[l] = v; BAR; \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; BAR; } \
  const float2 r = red[0]; BAR; return r; \
}
DIAG_SUM_TREE(dsum_t32, 32, DBAR_L)
DIAG_SUM_TREE(dsum_t64, 64, DBAR_L)
DIAG_SUM_TREE(dsum_t128, 128, DBAR_L)
DIAG_SUM_TREE(dsum_t256, 256, DBAR_L)
DIAG_SUM_TREE(dsum_t256_fence, 256, DBAR_LG)
DIAG_SUM_TREE(dsum_t512, 512, DBAR_L)
// one barrier, then lane 0 adds everything in order: no step depends on a previous step's barrier
inline float2 dsum_seq256(__local float2* red, float2 v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  if (l == 0) { float2 a = red[0]; for (int i = 1; i < 256; ++i) a += red[i]; red[0] = a; }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float2 r = red[0]; barrier(CLK_LOCAL_MEM_FENCE); return r;
}
// the tree again, through a volatile pointer (the compiler may not keep local values in registers across the barrier)
inline float2 dsum_vol256(__local float2* red_in, float2 v) {
  volatile __local float2* red = red_in;
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) { const float2 a = red[l], b = red[l + o]; red[l] = a + b; } barrier(CLK_LOCAL_MEM_FENCE); }
  const float2 r = red[0]; barrier(CLK_LOCAL_MEM_FENCE); return r;
}

// the forward LayerNorm of kernels_src.cpp with the reduction SUM and W lanes per row
#define DIAG_LN(NAME, W, SUM) \
__kernel void NAME(const int R, const int H, const float eps, __global const float* x, __global const float* gamma, \
                   __global const float* beta, __global float* y) { \
  const int r = get_group_id(0); if (r >= R) return; \
  const int l = get_local_id(0); \
  __local float2 red[W]; \
  __global const float* xr = x + (size_t)r * H; \
  float s = 0.0f; for (int j = l; j < H; j += W) s += xr[j]; \
  const float mean = SUM(red, (float2)(s, 0.0f)).x / (float)H; \
  float sd = 0.0f, sq = 0.0f; \
  for (int j = l; j < H; j += W) { const float d = xr[j] - mean; sd += d; sq += d * d; } \
  const float2 t = SUM(red, (float2)(sd, sq)); \
  const float c = t.x / (float)H; \
  const float rs = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps); \
  for (int j = l; j < H; j += W) y[(size_t)r * H + j] = ((xr[j] - mean) - c) * rs * gamma[j] + beta[j]; \
}
DIAG_LN(dln_w32, 32, dsum_t32)
DIAG_LN(dln_w64, 64, dsum_t64)
DIAG_LN(dln_w128, 128, dsum_t128)
DIAG_LN(dln_w256, 256, dsum_t256)
DIAG_LN(dln_w256_fence, 256, dsum_t256_fence)
DIAG_LN(dln_w256_seq, 256, dsum_seq256)
DIAG_LN(dln_w256_vol, 256, dsum_vol256)
DIAG_LN(dln_w512, 512, dsum_t512)

// Pure local-memory reduction, no global reads: two tree sums of small integers per group (exact in float). Group g, lane l holds
// (l*7 + g*3) % 13 in the first sum and (l*5 + g) % 11 in the second; out[2g], out[2g+1] are the totals.
#define DIAG_RED(NAME, W) \
__kernel void NAME(const int G, __global float* out) { \
  const int g = get_group_id(0); if (g >= G) return; \
  const int l = get_local_id(0); \
  __local float red[W]; \
  red[l] = (float)((l * 7 + g * 3) % 13); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float a = red[0]; barrier(CLK_LOCAL_MEM_FENCE); \
  red[l] = (float)((l * 5 + g) % 11); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float b = red[0]; barrier(CLK_LOCAL_MEM_FENCE); \
  if (l == 0) { out[2 * g] = a; out[2 * g + 1] = b; } \
}
DIAG_RED(diag_red_w32, 32)
DIAG_RED(diag_red_w64, 64)
DIAG_RED(diag_red_w128, 128)
DIAG_RED(diag_red_w256, 256)
DIAG_RED(diag_red_w512, 512)

// Scalar-float LayerNorm, 256 lanes: three plain float tree sums (sum, sum of residuals, sum of squares) instead of two float2 ones.
// dln_w256_f1 reuses one local array; dln_w256_f1sep gives every phase its own (as MNN does).
inline float dsumf(__local float* red, float v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float r = red[0]; barrier(CLK_LOCAL_MEM_FENCE); return r;
}
inline float dsumf_nr(__local float* red, float v) {  // no trailing barrier: the caller uses a different array next
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  return red[0];
}
#define DIAG_LN_F1(NAME, SEP) \
__kernel void NAME(const int R, const int H, const float eps, __global const float* x, __global const float* gamma, \
                   __global const float* beta, __global float* y) { \
  const int r = get_group_id(0); if (r >= R) return; \
  const int l = get_local_id(0); \
  __local float ra[256]; __local float rb[256]; __local float rc[256]; \
  __global const float* xr = x + (size_t)r * H; \
  float s = 0.0f; for (int j = l; j < H; j += 256) s += xr[j]; \
  const float mean = (SEP ? dsumf_nr(ra, s) : dsumf(ra, s)) / (float)H; \
  float sd = 0.0f, sq = 0.0f; \
  for (int j = l; j < H; j += 256) { const float d = xr[j] - mean; sd += d; sq += d * d; } \
  const float c = (SEP ? dsumf_nr(rb, sd) : dsumf(ra, sd)) / (float)H; \
  const float q = (SEP ? dsumf_nr(rc, sq) : dsumf(ra, sq)) / (float)H; \
  const float rs = rsqrt(fmax(q - c * c, 0.0f) + eps); \
  for (int j = l; j < H; j += 256) y[(size_t)r * H + j] = ((xr[j] - mean) - c) * rs * gamma[j] + beta[j]; \
}
DIAG_LN_F1(dln_w256_f1, 0)
DIAG_LN_F1(dln_w256_f1sep, 1)

// The micro reduction again with a float2 local element (what ln_sum2 uses): out has 4 floats per group (two float2 sums)
#define DIAG_RED2(NAME, W) \
__kernel void NAME(const int G, __global float* out) { \
  const int g = get_group_id(0); if (g >= G) return; \
  const int l = get_local_id(0); \
  __local float2 red[W]; \
  red[l] = (float2)((float)((l * 7 + g * 3) % 13), (float)((l * 3 + g * 5) % 7)); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float2 a = red[0]; barrier(CLK_LOCAL_MEM_FENCE); \
  red[l] = (float2)((float)((l * 5 + g) % 11), (float)((l * 9 + g * 2) % 17)); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float2 b = red[0]; barrier(CLK_LOCAL_MEM_FENCE); \
  if (l == 0) { out[4 * g] = a.x; out[4 * g + 1] = a.y; out[4 * g + 2] = b.x; out[4 * g + 3] = b.y; } \
}
DIAG_RED2(diag_red2_w128, 128)
DIAG_RED2(diag_red2_w256, 256)

// ---- candidates for the fix: float2 tree, a separate local array per phase and no trailing barrier ----
#define DIAG_SUM_TREE_NR(NAME, W) \
inline float2 NAME(__local float2* red, float2 v) { \
  const int l = get_local_id(0); \
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  return red[0]; \
}
DIAG_SUM_TREE_NR(dsum_nr128, 128)
DIAG_SUM_TREE_NR(dsum_nr256, 256)
#define DIAG_LN_SEP(NAME, W, SUM) \
__kernel void NAME(const int R, const int H, const float eps, __global const float* x, __global const float* gamma, \
                   __global const float* beta, __global float* y) { \
  const int r = get_group_id(0); if (r >= R) return; \
  const int l = get_local_id(0); \
  __local float2 ra[W]; __local float2 rb[W]; \
  __global const float* xr = x + (size_t)r * H; \
  float s = 0.0f; for (int j = l; j < H; j += W) s += xr[j]; \
  const float mean = SUM(ra, (float2)(s, 0.0f)).x / (float)H; \
  float sd = 0.0f, sq = 0.0f; \
  for (int j = l; j < H; j += W) { const float d = xr[j] - mean; sd += d; sq += d * d; } \
  const float2 t = SUM(rb, (float2)(sd, sq)); \
  const float c = t.x / (float)H; \
  const float rs = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps); \
  for (int j = l; j < H; j += W) y[(size_t)r * H + j] = ((xr[j] - mean) - c) * rs * gamma[j] + beta[j]; \
}
DIAG_LN_SEP(dln_w256_sep2, 256, dsum_nr256)
DIAG_LN_SEP(dln_w128_sep2, 128, dsum_nr128)

// ---- wave skew micro-tests: do the barriers protect a local array that is reused? ----
// dly(n, zero) is a dependent integer chain of n steps that returns 0 (zero is 0 at run time, so the compiler cannot drop it):
// lanes of different waves are made to arrive at, and leave, a barrier at different times, as the uneven loads of LayerNorm do.
inline int dly(int n, int zero) { int t = n; for (int i = 0; i < n; ++i) t = t * 1664525 + 1013904223 + (t >> 3); return t & zero; }
// Two exact tree sums per group (the LayerNorm shape). The first result is READ late by the higher waves (they delay before
// reading red[0]); a fast wave 0 may then start the second phase. REUSE: same array; TWO: another array; DBL: the upper half of a
// 2W array; TRAIL: barrier after the broadcast read. Out: one (a, b) pair per wave leader (lane 64 * w).
#define DIAG_SKEW(NAME, W, SZA, SZB, USEB, OFF, TRAIL) \
__kernel void NAME(const int G, const int K, const int zero, __global float* out) { \
  const int g = get_group_id(0); if (g >= G) return; \
  const int l = get_local_id(0); \
  __local float rA[SZA]; __local float rB[SZB]; \
  __local float* r1 = rA; __local float* r2 = USEB ? rB : (rA + OFF); \
  r1[l] = (float)((l * 7 + g * 3) % 13) + (float)dly(((W - 1 - l) >> 6) * K, zero); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) r1[l] += r1[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float a = r1[dly((l >> 6) * K, zero)]; \
  if (TRAIL) barrier(CLK_LOCAL_MEM_FENCE); \
  r2[l] = (float)((l * 5 + g) % 11) + (float)dly(((W - 1 - l) >> 6) * K, zero); barrier(CLK_LOCAL_MEM_FENCE); \
  for (int o = W / 2; o > 0; o >>= 1) { if (l < o) r2[l] += r2[l + o]; barrier(CLK_LOCAL_MEM_FENCE); } \
  const float b = r2[dly((l >> 6) * K, zero)]; \
  barrier(CLK_LOCAL_MEM_FENCE); \
  if ((l & 63) == 0) { out[(g * (W / 64) + (l >> 6)) * 2] = a; out[(g * (W / 64) + (l >> 6)) * 2 + 1] = b; } \
}
DIAG_SKEW(dskew_reuse_trail_w256, 256, 256, 1, 0, 0, 1)
DIAG_SKEW(dskew_two_w256, 256, 256, 256, 1, 0, 0)
DIAG_SKEW(dskew_dbl_w256, 256, 512, 1, 0, 256, 0)
DIAG_SKEW(dskew_reuse_notrail_w256, 256, 256, 1, 0, 0, 0)
DIAG_SKEW(dskew_reuse_trail_w64, 64, 64, 1, 0, 0, 1)
DIAG_SKEW(dskew_reuse_notrail_w64, 64, 64, 1, 0, 0, 0)

// Tile loop (the pattern of the convolution / GEMM tile kernels): 24 iterations of "store a tile, barrier, read another lane's
// element, barrier". DBL alternates two tiles and has one barrier per iteration. Lanes of the higher waves read late.
#define DIAG_TILE(NAME, W, DBL) \
__kernel void NAME(const int G, const int K, const int zero, __global float* out) { \
  const int g = get_group_id(0); if (g >= G) return; \
  const int l = get_local_id(0); \
  __local float t0[W]; __local float t1[W]; \
  float acc = 0.0f; \
  for (int it = 0; it < 24; ++it) { \
    __local float* t = (DBL && (it & 1)) ? t1 : t0; \
    t[l] = (float)((l * 3 + g + it * 5) % 17) + (float)dly(((W - 1 - l) >> 6) * K, zero); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    acc += t[(l + 1 + it + dly((l >> 6) * K, zero)) % W]; \
    if (!DBL) barrier(CLK_LOCAL_MEM_FENCE); \
  } \
  out[(size_t)g * W + l] = acc; \
}
DIAG_TILE(dtile_single_w256, 256, 0)
DIAG_TILE(dtile_double_w256, 256, 1)
DIAG_TILE(dtile_single_w64, 64, 0)

// ---- which part of the reuse goes wrong? ----
// sepT: one array per sum but WITH the trailing barrier (is the barrier after the read harmful by itself?)
DIAG_LN_SEP(dln_w256_sepT, 256, dsum_t256)
// slot: one array, the total broadcast through an extra element red[W] that the next sum's lanes do not write
inline float2 dsum_slot256(__local float2* red, float2 v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  if (l == 0) red[256] = red[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return red[256];
}
// consume: one array, reuse after the trailing barrier, but the total is STORED (into another array) before that barrier, so the
// load must have returned before the wave reaches it (a load still in flight at the barrier is the suspected mechanism)
inline float2 dsum_consume256(__local float2* red, __local float2* sink, float2 v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float2 r = red[0];
  sink[l] = r;
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
// self: the production fix (ce_max etc.): every lane stores the total back into its own slot of red before the barrier
inline float2 dsum_self256(__local float2* red, float2 v) {
  const int l = get_local_id(0);
  red[l] = v; barrier(CLK_LOCAL_MEM_FENCE);
  for (int o = 128; o > 0; o >>= 1) { if (l < o) red[l] += red[l + o]; barrier(CLK_LOCAL_MEM_FENCE); }
  const float2 r = red[0];
  red[l] = r;
  barrier(CLK_LOCAL_MEM_FENCE);
  return r;
}
#define DIAG_LN_ONE(NAME, NRED, SUMCALL1, SUMCALL2) \
__kernel void NAME(const int R, const int H, const float eps, __global const float* x, __global const float* gamma, \
                   __global const float* beta, __global float* y) { \
  const int r = get_group_id(0); if (r >= R) return; \
  const int l = get_local_id(0); \
  __local float2 red[NRED]; __local float2 sink[256]; \
  __global const float* xr = x + (size_t)r * H; \
  float s = 0.0f; for (int j = l; j < H; j += 256) s += xr[j]; \
  const float mean = SUMCALL1.x / (float)H; \
  float sd = 0.0f, sq = 0.0f; \
  for (int j = l; j < H; j += 256) { const float d = xr[j] - mean; sd += d; sq += d * d; } \
  const float2 t = SUMCALL2; \
  const float c = t.x / (float)H; \
  const float rs = rsqrt(fmax(t.y / (float)H - c * c, 0.0f) + eps); \
  for (int j = l; j < H; j += 256) y[(size_t)r * H + j] = ((xr[j] - mean) - c) * rs * gamma[j] + beta[j]; \
}
DIAG_LN_ONE(dln_w256_slot, 257, dsum_slot256(red, (float2)(s, 0.0f)), dsum_slot256(red, (float2)(sd, sq)))
DIAG_LN_ONE(dln_w256_consume, 256, dsum_consume256(red, sink, (float2)(s, 0.0f)), dsum_consume256(red, sink, (float2)(sd, sq)))
DIAG_LN_ONE(dln_w256_self, 256, dsum_self256(red, (float2)(s, 0.0f)), dsum_self256(red, (float2)(sd, sq)))
)CLC";
}  // namespace aic::cl
