#include "backends/cpu/kernels_loss.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/graph_loss.h"
#include "core/tensor.h"

namespace aic::cpu::k {

namespace {

// log(1 + e^x) without overflow.
inline double softplus(double x) { return std::max(x, 0.0) + std::log1p(std::exp(-std::fabs(x))); }
inline double sigmoid(double x) { return x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }

// max and log-sum-exp of one row.
inline void row_lse(const float* r, int64_t V, double& mx, double& lse) {
  mx = r[0];
  for (int64_t c = 1; c < V; ++c) mx = std::max<double>(mx, r[c]);
  double se = 0.0;
  for (int64_t c = 0; c < V; ++c) se += std::exp(static_cast<double>(r[c]) - mx);
  lse = mx + std::log(se);
}

inline int64_t count_valid(const float* lab, int64_t R, int64_t V) {
  int64_t n = 0;
  for (int64_t r = 0; r < R; ++r) n += loss_label_valid(lab[r], V);
  return n;
}

}  // namespace

// ---- l2_normalize ---------------------------------------------------------------------------------------------------
void l2_normalize(const float* x, float* y, int64_t R, int64_t D, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float* xr = x + r * D;
    double ss = 0.0;
    for (int64_t j = 0; j < D; ++j) ss += static_cast<double>(xr[j]) * xr[j];
    const double denom = std::max(std::sqrt(ss), static_cast<double>(eps));
    for (int64_t j = 0; j < D; ++j) y[r * D + j] = static_cast<float>(xr[j] / denom);
  }
}

void l2_normalize_grad(const float* x, const float* dy, float* dx, int64_t R, int64_t D, float eps) {
  for (int64_t r = 0; r < R; ++r) {
    const float* xr = x + r * D;
    const float* g = dy + r * D;
    double ss = 0.0;
    for (int64_t j = 0; j < D; ++j) ss += static_cast<double>(xr[j]) * xr[j];
    const double n = std::sqrt(ss);
    if (n < static_cast<double>(eps)) {  // clamped: y = x / eps, the norm does not depend on x
      for (int64_t j = 0; j < D; ++j) dx[r * D + j] = static_cast<float>(g[j] / static_cast<double>(eps));
      continue;
    }
    double dot = 0.0;  // y . dy
    for (int64_t j = 0; j < D; ++j) dot += static_cast<double>(xr[j]) / n * g[j];
    for (int64_t j = 0; j < D; ++j) dx[r * D + j] = static_cast<float>((g[j] - xr[j] / n * dot) / n);
  }
}

// ---- bce_with_logits ------------------------------------------------------------------------------------------------
float bce_with_logits(const float* x, const float* t, const float* pw, int64_t n, int64_t C) {
  double s = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    const double w = pw ? pw[i % C] : 1.0, ti = t[i];
    s += (1.0 - ti) * x[i] + (1.0 + (w - 1.0) * ti) * softplus(-static_cast<double>(x[i]));
  }
  return static_cast<float>(s / static_cast<double>(n));
}

void bce_with_logits_grad(const float* x, const float* t, const float* pw, float* d, int64_t n, int64_t C, int which) {
  for (int64_t i = 0; i < n; ++i) {
    const double w = pw ? pw[i % C] : 1.0, ti = t[i], xi = x[i];
    const double g = which == 0 ? (1.0 + (w - 1.0) * ti) * sigmoid(xi) - w * ti  // d/dlogit
                                : (w - 1.0) * softplus(-xi) - xi;                // d/dtarget
    d[i] = static_cast<float>(g / static_cast<double>(n));
  }
}

// ---- softmax_ce_ls --------------------------------------------------------------------------------------------------
float softmax_ce_ls(const float* lg, const float* lab, int64_t R, int64_t V, float eps) {
  double total = 0.0;
  int64_t valid = 0;
  for (int64_t r = 0; r < R; ++r) {
    if (!loss_label_valid(lab[r], V)) continue;
    ++valid;
    const float* row = lg + r * V;
    double mx, lse, sum = 0.0;
    row_lse(row, V, mx, lse);
    for (int64_t c = 0; c < V; ++c) sum += row[c];
    total += lse - (1.0 - eps) * row[static_cast<int64_t>(lab[r])] - static_cast<double>(eps) * sum / static_cast<double>(V);
  }
  return static_cast<float>(total / static_cast<double>(std::max<int64_t>(valid, 1)));
}

void softmax_ce_ls_grad(const float* lg, const float* lab, float* d, int64_t R, int64_t V, float eps) {
  const double nv = static_cast<double>(std::max<int64_t>(count_valid(lab, R, V), 1));
  for (int64_t r = 0; r < R; ++r) {
    float* out = d + r * V;
    if (!loss_label_valid(lab[r], V)) { std::memset(out, 0, sizeof(float) * static_cast<size_t>(V)); continue; }
    const float* row = lg + r * V;
    double mx, lse;
    row_lse(row, V, mx, lse);
    const int64_t y = static_cast<int64_t>(lab[r]);
    for (int64_t c = 0; c < V; ++c) {
      const double p = std::exp(static_cast<double>(row[c]) - lse);
      out[c] = static_cast<float>((p - (c == y ? 1.0 - eps : 0.0) - static_cast<double>(eps) / static_cast<double>(V)) / nv);
    }
  }
}

// ---- kl_div_logits --------------------------------------------------------------------------------------------------
namespace {
inline bool row_active(const float* mask, int64_t r) { return mask == nullptr || mask[r] > 0.0f; }

// Softmax statistics of one row of student s and teacher t at temperature T: exponents are taken as (x - max) / T, which is
// exact where it matters (near the maximum) however small T is. kl = sum p_t (log p_t - log p_s).
struct KlRow { double ms, mt, zs, zt, kl; };
inline KlRow kl_row(const float* s, const float* t, int64_t V, double T) {
  KlRow k{};
  k.ms = s[0]; k.mt = t[0];
  for (int64_t c = 1; c < V; ++c) { k.ms = std::max<double>(k.ms, s[c]); k.mt = std::max<double>(k.mt, t[c]); }
  double w = 0.0;
  for (int64_t c = 0; c < V; ++c) {
    const double ds = (static_cast<double>(s[c]) - k.ms) / T, dt = (static_cast<double>(t[c]) - k.mt) / T;
    const double es = std::exp(ds), et = std::exp(dt);
    k.zs += es;
    k.zt += et;
    if (et > 0.0) w += et * (dt - ds);  // p_t == 0 contributes 0 even where log p_s = -inf
  }
  k.kl = w / k.zt - std::log(k.zt) + std::log(k.zs);
  return k;
}
}  // namespace

float kl_div_logits(const float* s, const float* t, const float* mask, int64_t R, int64_t V, float T) {
  double total = 0.0;
  int64_t valid = 0;
  for (int64_t r = 0; r < R; ++r) {
    if (!row_active(mask, r)) continue;
    ++valid;
    total += kl_row(s + r * V, t + r * V, V, T).kl;
  }
  return static_cast<float>(static_cast<double>(T) * T * total / static_cast<double>(std::max<int64_t>(valid, 1)));
}

void kl_div_logits_grad(const float* s, const float* t, const float* mask, float* d, int64_t R, int64_t V, float T) {
  int64_t valid = 0;
  for (int64_t r = 0; r < R; ++r) valid += row_active(mask, r);
  const double nv = static_cast<double>(std::max<int64_t>(valid, 1));
  for (int64_t r = 0; r < R; ++r) {
    float* out = d + r * V;
    if (!row_active(mask, r)) { std::memset(out, 0, sizeof(float) * static_cast<size_t>(V)); continue; }
    const float* sr = s + r * V;
    const float* tr = t + r * V;
    const KlRow k = kl_row(sr, tr, V, T);
    for (int64_t c = 0; c < V; ++c) {
      const double ps = std::exp((static_cast<double>(sr[c]) - k.ms) / T) / k.zs;
      const double pt = std::exp((static_cast<double>(tr[c]) - k.mt) / T) / k.zt;
      out[c] = static_cast<float>(static_cast<double>(T) * (ps - pt) / nv);
    }
  }
}

// ---- contrastive_ce -------------------------------------------------------------------------------------------------
namespace {
// log-sum-exp of row i of [S1 | S2] and of column j of S1.
inline double cce_row_lse(const float* S1, const float* S2, int64_t B, int64_t M, int64_t i) {
  double mx = S1[i * B];
  for (int64_t j = 1; j < B; ++j) mx = std::max<double>(mx, S1[i * B + j]);
  for (int64_t m = 0; m < M; ++m) mx = std::max<double>(mx, S2[i * M + m]);
  double se = 0.0;
  for (int64_t j = 0; j < B; ++j) se += std::exp(static_cast<double>(S1[i * B + j]) - mx);
  for (int64_t m = 0; m < M; ++m) se += std::exp(static_cast<double>(S2[i * M + m]) - mx);
  return mx + std::log(se);
}
inline double cce_col_lse(const float* S1, int64_t B, int64_t j) {
  double mx = S1[j];
  for (int64_t i = 1; i < B; ++i) mx = std::max<double>(mx, S1[i * B + j]);
  double se = 0.0;
  for (int64_t i = 0; i < B; ++i) se += std::exp(static_cast<double>(S1[i * B + j]) - mx);
  return mx + std::log(se);
}
}  // namespace

float contrastive_ce(const float* S1, const float* S2, int64_t B, int64_t M, bool symmetric) {
  double rows = 0.0, cols = 0.0;
  for (int64_t i = 0; i < B; ++i) {
    rows += cce_row_lse(S1, S2, B, M, i) - S1[i * B + i];
    if (symmetric) cols += cce_col_lse(S1, B, i) - S1[i * B + i];
  }
  return static_cast<float>(symmetric ? (rows + cols) / (2.0 * static_cast<double>(B)) : rows / static_cast<double>(B));
}

void contrastive_ce_grad(const float* S1, const float* S2, float* d, int64_t B, int64_t M, bool symmetric, int which) {
  const double wr = (symmetric ? 0.5 : 1.0) / static_cast<double>(B), wc = 0.5 / static_cast<double>(B);
  std::vector<double> col_lse(static_cast<size_t>(symmetric ? B : 0));
  if (symmetric) for (int64_t j = 0; j < B; ++j) col_lse[static_cast<size_t>(j)] = cce_col_lse(S1, B, j);
  for (int64_t i = 0; i < B; ++i) {
    const double lse = cce_row_lse(S1, S2, B, M, i);
    if (which == 0) {
      for (int64_t j = 0; j < B; ++j) {
        double g = wr * (std::exp(static_cast<double>(S1[i * B + j]) - lse) - (i == j ? 1.0 : 0.0));
        if (symmetric) g += wc * (std::exp(static_cast<double>(S1[i * B + j]) - col_lse[static_cast<size_t>(j)]) - (i == j ? 1.0 : 0.0));
        d[i * B + j] = static_cast<float>(g);
      }
    } else {
      for (int64_t m = 0; m < M; ++m) d[i * M + m] = static_cast<float>(wr * std::exp(static_cast<double>(S2[i * M + m]) - lse));
    }
  }
}

// ---- triplet --------------------------------------------------------------------------------------------------------
namespace {
constexpr double kTripletEps = 1e-6;   // F.pairwise_distance adds eps to the difference
constexpr double kCosineEps = 1e-8;    // F.cosine_similarity clamps each norm to eps

inline double euclid(const float* x, const float* y, int64_t D) {
  double s = 0.0;
  for (int64_t j = 0; j < D; ++j) { const double u = static_cast<double>(x[j]) - y[j] + kTripletEps; s += u * u; }
  return std::sqrt(s);
}
// gradient of ||x - y + eps|| wrt x, scaled by `w`, accumulated into g (wrt y it is the negative)
inline void euclid_grad(const float* x, const float* y, int64_t D, double d, double w, double* g) {
  if (d <= 0.0) return;
  for (int64_t j = 0; j < D; ++j) g[j] += w * (static_cast<double>(x[j]) - y[j] + kTripletEps) / d;
}
inline double norm_of(const float* x, int64_t D) {
  double s = 0.0;
  for (int64_t j = 0; j < D; ++j) s += static_cast<double>(x[j]) * x[j];
  return std::sqrt(s);
}
inline double cosine_sim(const float* x, const float* y, int64_t D) {
  const double cx = std::max(norm_of(x, D), kCosineEps), cy = std::max(norm_of(y, D), kCosineEps);
  double dot = 0.0;
  for (int64_t j = 0; j < D; ++j) dot += static_cast<double>(x[j]) * y[j];
  return dot / (cx * cy);
}
// d cos(x,y) / dx accumulated with weight w into g: (y^ - cos x^) / ||x||, or y^ / eps when ||x|| is clamped
inline void cosine_grad(const float* x, const float* y, int64_t D, double w, double* g) {
  const double nx = norm_of(x, D), ny = norm_of(y, D);
  const double cx = std::max(nx, kCosineEps), cy = std::max(ny, kCosineEps);
  double dot = 0.0;
  for (int64_t j = 0; j < D; ++j) dot += static_cast<double>(x[j]) * y[j];
  const double cs = dot / (cx * cy);
  for (int64_t j = 0; j < D; ++j) {
    const double yh = y[j] / cy, xh = x[j] / cx;
    g[j] += w * (nx >= kCosineEps ? (yh - cs * xh) / nx : yh / kCosineEps);
  }
}
}  // namespace

float triplet(const float* a, const float* p, const float* n, int64_t B, int64_t D, float margin, bool cosine) {
  double total = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    const float* ab = a + b * D; const float* pb = p + b * D; const float* nb = n + b * D;
    const double dap = cosine ? 1.0 - cosine_sim(ab, pb, D) : euclid(ab, pb, D);
    const double dan = cosine ? 1.0 - cosine_sim(ab, nb, D) : euclid(ab, nb, D);
    total += std::max(dap - dan + static_cast<double>(margin), 0.0);
  }
  return static_cast<float>(total / static_cast<double>(B));
}

void triplet_grad(const float* a, const float* p, const float* n, float* d, int64_t B, int64_t D, float margin, bool cosine, int which) {
  std::vector<double> g(static_cast<size_t>(D));
  const double inv = 1.0 / static_cast<double>(B);
  for (int64_t b = 0; b < B; ++b) {
    const float* ab = a + b * D; const float* pb = p + b * D; const float* nb = n + b * D;
    float* out = d + b * D;
    const double dap = cosine ? 1.0 - cosine_sim(ab, pb, D) : euclid(ab, pb, D);
    const double dan = cosine ? 1.0 - cosine_sim(ab, nb, D) : euclid(ab, nb, D);
    std::fill(g.begin(), g.end(), 0.0);
    if (dap - dan + static_cast<double>(margin) > 0.0) {  // active hinge: loss = d(a,p) - d(a,n) + margin
      if (cosine) {  // d = 1 - cos
        if (which == 0) { cosine_grad(ab, pb, D, -inv, g.data()); cosine_grad(ab, nb, D, inv, g.data()); }
        else if (which == 1) cosine_grad(pb, ab, D, -inv, g.data());
        else cosine_grad(nb, ab, D, inv, g.data());
      } else {
        // d||a-p+eps|| = (a-p+eps)/d  wrt a and the negative of it wrt p; the negative distance flips the sign
        if (which == 0) { euclid_grad(ab, pb, D, dap, inv, g.data()); euclid_grad(ab, nb, D, dan, -inv, g.data()); }
        else if (which == 1) euclid_grad(ab, pb, D, dap, -inv, g.data());
        else euclid_grad(ab, nb, D, dan, inv, g.data());
      }
    }
    for (int64_t j = 0; j < D; ++j) out[j] = static_cast<float>(g[static_cast<size_t>(j)]);
  }
}

// ---- huber / smooth L1 ----------------------------------------------------------------------------------------------
float huber(const float* p, const float* t, int64_t n, float param, bool smooth_l1) {
  double s = 0.0;
  const double q = param;
  for (int64_t i = 0; i < n; ++i) {
    const double r = std::fabs(static_cast<double>(p[i]) - t[i]);
    if (smooth_l1) s += r < q ? 0.5 * r * r / q : r - 0.5 * q;  // q == 0 never takes the first branch: plain L1
    else s += r <= q ? 0.5 * r * r : q * (r - 0.5 * q);
  }
  return static_cast<float>(s / static_cast<double>(n));
}

void huber_grad(const float* p, const float* t, float* d, int64_t n, float param, bool smooth_l1, int which) {
  const double q = param;
  for (int64_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(p[i]) - t[i], a = std::fabs(r);
    double g;
    if (smooth_l1) g = a < q ? r / q : (r > 0.0 ? 1.0 : (r < 0.0 ? -1.0 : 0.0));
    else g = std::max(-q, std::min(q, r));
    d[i] = static_cast<float>((which == 0 ? g : -g) / static_cast<double>(n));
  }
}

// ---- cosine_embed ---------------------------------------------------------------------------------------------------
namespace {
constexpr double kCosEmbEps = 1e-12;  // F.cosine_embedding_loss adds eps to each squared norm
}  // namespace

float cosine_embed(const float* x1, const float* x2, const float* y, int64_t B, int64_t D, float margin) {
  double total = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    const float* u = x1 + b * D; const float* v = x2 + b * D;
    double dot = 0.0, m1 = kCosEmbEps, m2 = kCosEmbEps;
    for (int64_t j = 0; j < D; ++j) { dot += static_cast<double>(u[j]) * v[j]; m1 += static_cast<double>(u[j]) * u[j]; m2 += static_cast<double>(v[j]) * v[j]; }
    const double cs = dot / std::sqrt(m1 * m2);
    if (y[b] == 1.0f) total += 1.0 - cs;
    else if (y[b] == -1.0f) total += std::max(cs - static_cast<double>(margin), 0.0);
  }
  return static_cast<float>(total / static_cast<double>(B));
}

void cosine_embed_grad(const float* x1, const float* x2, const float* y, float* d, int64_t B, int64_t D, float margin, int which) {
  for (int64_t b = 0; b < B; ++b) {
    const float* u = which == 0 ? x1 + b * D : x2 + b * D;   // the input being differentiated
    const float* v = which == 0 ? x2 + b * D : x1 + b * D;   // the other one
    double dot = 0.0, m1 = kCosEmbEps, m2 = kCosEmbEps;      // m1 belongs to u, m2 to v
    for (int64_t j = 0; j < D; ++j) { dot += static_cast<double>(u[j]) * v[j]; m1 += static_cast<double>(u[j]) * u[j]; m2 += static_cast<double>(v[j]) * v[j]; }
    const double denom = std::sqrt(m1 * m2), cs = dot / denom;
    double w = 0.0;  // dL/dcos
    if (y[b] == 1.0f) w = -1.0;
    else if (y[b] == -1.0f && cs > static_cast<double>(margin)) w = 1.0;
    w /= static_cast<double>(B);
    for (int64_t j = 0; j < D; ++j) d[b * D + j] = static_cast<float>(w * (v[j] / denom - cs * u[j] / m1));
  }
}

// ---- seq_logprob ----------------------------------------------------------------------------------------------------
void seq_logprob(const float* lg, const float* lab, float* out, int64_t R, int64_t V, int T) {
  for (int64_t s = 0; s < R / T; ++s) {
    double acc = 0.0;
    for (int64_t t = 0; t < T; ++t) {
      const int64_t r = s * T + t;
      if (!loss_label_valid(lab[r], V)) continue;
      double mx, lse;
      row_lse(lg + r * V, V, mx, lse);
      acc += static_cast<double>(lg[r * V + static_cast<int64_t>(lab[r])]) - lse;
    }
    out[s] = static_cast<float>(acc);
  }
}

void seq_logprob_grad(const float* lg, const float* lab, const float* dy, float* d, int64_t R, int64_t V, int T) {
  for (int64_t r = 0; r < R; ++r) {
    float* out = d + r * V;
    if (!loss_label_valid(lab[r], V)) { std::memset(out, 0, sizeof(float) * static_cast<size_t>(V)); continue; }
    double mx, lse;
    row_lse(lg + r * V, V, mx, lse);
    const int64_t y = static_cast<int64_t>(lab[r]);
    const double g = dy[r / T];
    for (int64_t c = 0; c < V; ++c) out[c] = static_cast<float>(g * ((c == y ? 1.0 : 0.0) - std::exp(static_cast<double>(lg[r * V + c]) - lse)));
  }
}

// ---- dpo ------------------------------------------------------------------------------------------------------------
float dpo(const float* pi_c, const float* pi_r, const float* ref_c, const float* ref_r, int64_t B, float beta, float ls) {
  double total = 0.0;
  for (int64_t b = 0; b < B; ++b) {
    const double z = static_cast<double>(beta) * ((static_cast<double>(pi_c[b]) - ref_c[b]) - (static_cast<double>(pi_r[b]) - ref_r[b]));
    total += (1.0 - ls) * softplus(-z) + static_cast<double>(ls) * softplus(z);  // -logsigmoid(z), -logsigmoid(-z)
  }
  return static_cast<float>(total / static_cast<double>(B));
}

void dpo_grad(const float* pi_c, const float* pi_r, const float* ref_c, const float* ref_r, float* d, int64_t B, float beta, float ls, int which) {
  for (int64_t b = 0; b < B; ++b) {
    const double z = static_cast<double>(beta) * ((static_cast<double>(pi_c[b]) - ref_c[b]) - (static_cast<double>(pi_r[b]) - ref_r[b]));
    const double dz = -(1.0 - ls) * sigmoid(-z) + static_cast<double>(ls) * sigmoid(z);
    d[b] = static_cast<float>((which == 0 ? 1.0 : -1.0) * static_cast<double>(beta) * dz / static_cast<double>(B));
  }
}

}  // namespace aic::cpu::k

// ---- node dispatch ----------------------------------------------------------------------------------------------------
namespace aic::cpu {

void run_loss_node(const Graph& g, const Node& n, const float* const* in, float* out) {
  namespace K = k;
  const auto shp = [&](int i) -> const std::vector<int64_t>& { return g.node(n.in[static_cast<size_t>(i)]).shape; };
  const int which = n.attr[7];
  switch (n.op) {
    case Op::L2Normalize: K::l2_normalize(in[0], out, shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::L2NormalizeGrad: K::l2_normalize_grad(in[0], in[1], out, shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::BceWithLogits: *out = K::bce_with_logits(in[0], in[1], n.attr[0] ? in[2] : nullptr, numel_of(shp(0)), shp(0).back()); break;
    case Op::BceWithLogitsGrad: K::bce_with_logits_grad(in[0], in[1], n.attr[0] ? in[2] : nullptr, out, numel_of(shp(0)), shp(0).back(), which); break;
    case Op::SoftmaxCELS: *out = K::softmax_ce_ls(in[0], in[1], shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::SoftmaxCELSGrad: K::softmax_ce_ls_grad(in[0], in[1], out, shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::KlDivLogits: *out = K::kl_div_logits(in[0], in[1], n.attr[0] ? in[2] : nullptr, shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::KlDivLogitsGrad: K::kl_div_logits_grad(in[0], in[1], n.attr[0] ? in[2] : nullptr, out, shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::ContrastiveCE: *out = K::contrastive_ce(in[0], n.attr[1] ? in[1] : nullptr, shp(0)[0], n.attr[1] ? shp(1)[1] : 0, n.attr[0] != 0); break;
    case Op::ContrastiveCEGrad: K::contrastive_ce_grad(in[0], n.attr[1] ? in[1] : nullptr, out, shp(0)[0], n.attr[1] ? shp(1)[1] : 0, n.attr[0] != 0, which); break;
    case Op::TripletLoss: *out = K::triplet(in[0], in[1], in[2], shp(0)[0], shp(0)[1], n.fattr, n.attr[0] != 0); break;
    case Op::TripletLossGrad: K::triplet_grad(in[0], in[1], in[2], out, shp(0)[0], shp(0)[1], n.fattr, n.attr[0] != 0, which); break;
    case Op::HuberLoss: *out = K::huber(in[0], in[1], numel_of(shp(0)), n.fattr, n.attr[0] != 0); break;
    case Op::HuberLossGrad: K::huber_grad(in[0], in[1], out, numel_of(shp(0)), n.fattr, n.attr[0] != 0, which); break;
    case Op::CosineEmbedLoss: *out = K::cosine_embed(in[0], in[1], in[2], shp(0)[0], shp(0)[1], n.fattr); break;
    case Op::CosineEmbedLossGrad: K::cosine_embed_grad(in[0], in[1], in[2], out, shp(0)[0], shp(0)[1], n.fattr, which); break;
    case Op::SeqLogprob: K::seq_logprob(in[0], in[1], out, shp(0)[0], shp(0)[1], n.attr[0]); break;
    case Op::SeqLogprobGrad: K::seq_logprob_grad(in[0], in[1], in[2], out, shp(0)[0], shp(0)[1], n.attr[0]); break;
    case Op::DpoLoss:
    case Op::DpoLossGrad: {
      const bool packed = n.attr[0] != 0;
      const int64_t B = packed ? shp(0)[0] / 2 : shp(0)[0];
      const float ls = attr_to_float(n.attr[1]);
      const float* pi_c = in[0];
      const float* pi_r = packed ? in[0] + B : in[1];
      const float* ref_c = packed ? in[1] : in[2];
      const float* ref_r = packed ? in[1] + B : in[3];
      if (n.op == Op::DpoLoss) { *out = K::dpo(pi_c, pi_r, ref_c, ref_r, B, n.fattr, ls); break; }
      if (which == 2) {  // packed layout: both halves of one [2B] gradient
        K::dpo_grad(pi_c, pi_r, ref_c, ref_r, out, B, n.fattr, ls, 0);
        K::dpo_grad(pi_c, pi_r, ref_c, ref_r, out + B, B, n.fattr, ls, 1);
      } else K::dpo_grad(pi_c, pi_r, ref_c, ref_r, out, B, n.fattr, ls, which);
      break;
    }
    default: throw std::logic_error(std::string("run_loss_node: not a loss-family op: ") + op_name(n.op));
  }
}

}  // namespace aic::cpu
