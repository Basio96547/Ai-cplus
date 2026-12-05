#include "backends/cpu/kernels_ctc.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace aic::cpu::k {

namespace {

constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kPosInf = std::numeric_limits<double>::infinity();

inline double lse2(double a, double b) {
  if (a == kNegInf) return b;
  if (b == kNegInf) return a;
  const double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}
inline double lse3(double a, double b, double c) { return lse2(lse2(a, b), c); }

// length input -> integer in [0, hi] (NaN -> 0, fractions truncated)
inline int64_t clamp_len(float v, int64_t hi) {
  if (!(v >= 0.0f)) return 0;
  if (v >= static_cast<float>(hi)) return hi;
  return static_cast<int64_t>(v);
}

struct Sample {
  int64_t Tb = 0, Sb = 0;
  bool valid = true;        // false: some target id is out of range / the blank / not an integer
  std::vector<int> lab;     // labels of the extended sequence [Sp]: blank, l1, blank, l2, ..., blank
  int64_t Sp() const { return 2 * Sb + 1; }
};

Sample prepare(const float* tgt_row, float il, float tl, const CtcDims& d) {
  Sample s;
  s.Tb = clamp_len(il, d.T);
  s.Sb = clamp_len(tl, d.S);
  s.lab.assign(static_cast<size_t>(s.Sp()), d.blank);
  for (int64_t k = 0; k < s.Sb; ++k) {
    const float v = tgt_row[k];
    if (!(v >= 0.0f && v < static_cast<float>(d.C) && v == std::floor(v)) || static_cast<int>(v) == d.blank) { s.valid = false; continue; }
    s.lab[static_cast<size_t>(2 * k + 1)] = static_cast<int>(v);
  }
  return s;
}

// A log-probability of "zero probability" (or garbage) is -inf, so a corrupt value can only make a path impossible.
inline double lp_at(const float* lp, const CtcDims& d, int64_t b, int64_t t, int c) {
  const double x = lp[(b * d.T + t) * d.C + c];
  return (x == x && x > -1e30 && x < 1e30) ? x : kNegInf;
}

// alpha table [Tb][Sp]; returns log p(target | input), -inf when impossible.
double fill_alpha(const float* lp, const CtcDims& d, int64_t b, const Sample& s, std::vector<double>& A) {
  const int64_t Sp = s.Sp();
  if (s.Tb == 0) return s.Sb == 0 ? 0.0 : kNegInf;
  A.assign(static_cast<size_t>(s.Tb * Sp), kNegInf);
  const auto at = [&](int64_t t, int64_t k) -> double& { return A[static_cast<size_t>(t * Sp + k)]; };
  at(0, 0) = lp_at(lp, d, b, 0, d.blank);
  if (Sp > 1) at(0, 1) = lp_at(lp, d, b, 0, s.lab[1]);
  for (int64_t t = 1; t < s.Tb; ++t)
    for (int64_t k = 0; k < Sp; ++k) {
      const int c = s.lab[static_cast<size_t>(k)];
      double a = at(t - 1, k);
      if (k >= 1) a = lse2(a, at(t - 1, k - 1));
      if (k >= 2 && c != d.blank && c != s.lab[static_cast<size_t>(k - 2)]) a = lse2(a, at(t - 1, k - 2));
      at(t, k) = a == kNegInf ? kNegInf : a + lp_at(lp, d, b, t, c);
    }
  double ll = at(s.Tb - 1, Sp - 1);
  if (Sp > 1) ll = lse2(ll, at(s.Tb - 1, Sp - 2));
  return ll;
}

}  // namespace

void ctc_nll(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const CtcDims& d, double* nll) {
  std::vector<double> A;
  for (int64_t b = 0; b < d.B; ++b) {
    const Sample s = prepare(tgt + b * d.S, in_len[b], tgt_len[b], d);
    if (!s.valid) { nll[b] = kPosInf; continue; }
    const double ll = fill_alpha(lp, d, b, s, A);
    nll[b] = ll == kNegInf ? kPosInf : -ll;
  }
}

void ctc_loss(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const CtcDims& d, float* out) {
  std::vector<double> nll(static_cast<size_t>(d.B));
  ctc_nll(lp, tgt, in_len, tgt_len, d, nll.data());
  double total = 0.0;
  for (int64_t b = 0; b < d.B; ++b) {
    double v = nll[static_cast<size_t>(b)];
    if (std::isinf(v) && d.zero_infinity) v = 0.0;
    if (d.reduction == CtcReduction::None) { out[b] = static_cast<float>(v); continue; }
    if (d.reduction == CtcReduction::Mean) v /= static_cast<double>(std::max<int64_t>(clamp_len(tgt_len[b], d.S), 1));
    total += v;
  }
  if (d.reduction == CtcReduction::None) return;
  out[0] = static_cast<float>(d.reduction == CtcReduction::Mean ? total / static_cast<double>(d.B) : total);
}

void ctc_loss_grad(const float* lp, const float* tgt, const float* in_len, const float* tgt_len, const float* dy, float gain, const CtcDims& d,
                   float* dlp) {
  std::fill(dlp, dlp + d.B * d.T * d.C, 0.0f);
  std::vector<double> A, beta_cur, beta_nxt, row(static_cast<size_t>(d.C));
  for (int64_t b = 0; b < d.B; ++b) {
    const Sample s = prepare(tgt + b * d.S, in_len[b], tgt_len[b], d);
    if (!s.valid || s.Tb == 0) continue;
    const double ll = fill_alpha(lp, d, b, s, A);
    if (ll == kNegInf) continue;  // impossible: zero gradient (zero_infinity or not, see core/graph_ctc.h)
    const double nll = -ll;
    double scale = static_cast<double>(gain) * (dy ? static_cast<double>(dy[b]) : 1.0);
    if (d.reduction == CtcReduction::Mean) scale /= static_cast<double>(d.B) * static_cast<double>(std::max<int64_t>(s.Sb, 1));
    const int64_t Sp = s.Sp();
    beta_cur.assign(static_cast<size_t>(Sp), kNegInf);
    beta_nxt.assign(static_cast<size_t>(Sp), kNegInf);
    for (int64_t t = s.Tb - 1; t >= 0; --t) {
      // beta_t(k) includes the emission at t, like alpha
      if (t == s.Tb - 1) {
        for (int64_t k = std::max<int64_t>(Sp - 2, 0); k < Sp; ++k) beta_cur[static_cast<size_t>(k)] = lp_at(lp, d, b, t, s.lab[static_cast<size_t>(k)]);
      } else {
        for (int64_t k = 0; k < Sp; ++k) {
          const int c = s.lab[static_cast<size_t>(k)];
          double v = beta_nxt[static_cast<size_t>(k)];
          if (k + 1 < Sp) v = lse2(v, beta_nxt[static_cast<size_t>(k + 1)]);
          if (k + 2 < Sp && s.lab[static_cast<size_t>(k + 2)] != d.blank && s.lab[static_cast<size_t>(k + 2)] != c) v = lse2(v, beta_nxt[static_cast<size_t>(k + 2)]);
          beta_cur[static_cast<size_t>(k)] = v == kNegInf ? kNegInf : v + lp_at(lp, d, b, t, c);
        }
      }
      // posterior of (class c at frame t): sum over the states labelled c of exp(alpha + beta - lp + nll)
      std::fill(row.begin(), row.end(), 0.0);
      for (int64_t k = 0; k < Sp; ++k) {
        const int c = s.lab[static_cast<size_t>(k)];
        const double ab = A[static_cast<size_t>(t * Sp + k)] + beta_cur[static_cast<size_t>(k)];
        if (ab == kNegInf) continue;
        row[static_cast<size_t>(c)] += std::exp(ab - lp_at(lp, d, b, t, c) + nll);
      }
      float* out = dlp + (b * d.T + t) * d.C;
      for (int64_t c = 0; c < d.C; ++c) out[c] = static_cast<float>(-scale * row[static_cast<size_t>(c)]);
      std::swap(beta_cur, beta_nxt);
    }
  }
}

}  // namespace aic::cpu::k

namespace aic::cpu {

void run_ctc_node(const Graph& g, const Node& n, const float* const* in, float* out) {
  const CtcDims d = ctc_dims(g, n);
  switch (n.op) {
    case Op::CtcLoss: k::ctc_loss(in[0], in[1], in[2], in[3], d, out); break;
    case Op::CtcLossGrad: k::ctc_loss_grad(in[0], in[1], in[2], in[3], n.attr[3] ? in[4] : nullptr, 1.0f, d, out); break;
    default: throw std::logic_error("cpu: not a CTC op");
  }
}

}  // namespace aic::cpu
