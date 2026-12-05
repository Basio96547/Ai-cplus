#include "backends/cpu/kernels_xattn.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/xattn.h"

namespace aic::cpu {

namespace {

// dot product with four independent accumulators (vectorises, and the order is fixed)
inline float dot(const float* a, const float* b, int D) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int d = 0;
  for (; d + 4 <= D; d += 4) { s0 += a[d] * b[d]; s1 += a[d + 1] * b[d + 1]; s2 += a[d + 2] * b[d + 2]; s3 += a[d + 3] * b[d + 3]; }
  for (; d < D; ++d) s0 += a[d] * b[d];
  return (s0 + s1) + (s2 + s3);
}

// Runs fn(i) for i in [0, n), on several threads when the job is big enough to pay for them. Each i writes its own outputs.
template <class F>
void parallel_for(int64_t n, double work, F fn) {
  const unsigned hw = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  if (hw == 1 || work < 4e6 || n < 2) { for (int64_t i = 0; i < n; ++i) fn(i); return; }
  std::atomic<int64_t> next{0};
  const int64_t chunk = std::max<int64_t>(1, n / (static_cast<int64_t>(hw) * 8));
  auto worker = [&] {
    for (;;) {
      const int64_t lo = next.fetch_add(chunk);
      if (lo >= n) return;
      for (int64_t i = lo; i < std::min(n, lo + chunk); ++i) fn(i);
    }
  };
  std::vector<std::thread> th;
  for (unsigned t = 1; t < hw; ++t) th.emplace_back(worker);
  worker();
  for (auto& t : th) t.join();
}

struct Ctx {
  XAttnDims d;
  const float* lens;
  int nv(int64_t b) const { return d.has_lens ? xattn_valid_keys(lens[b], d.Tk) : d.Tk; }
  int limit(int64_t b, int i) const { return xattn_limit(nv(b), i, d.causal); }
  double work() const { return static_cast<double>(d.B) * d.Tq * d.Tk * d.H * d.D; }
};

// Work item id -> (head, query row). Head-major: consecutive items share one head's K / V, which stays in cache.
struct Item { int h; int64_t r; int64_t b; int i; };
inline Item item_of(const XAttnDims& d, int64_t id) {
  Item t;
  t.h = static_cast<int>(id / d.rows());
  t.r = id % d.rows();
  t.b = t.r / d.Tq;
  t.i = static_cast<int>(t.r % d.Tq);
  return t;
}

// scores of the visible keys into s (scaled), returns the number of keys and the maximum
inline int row_scores(const Ctx& c, const float* k, int64_t b, int i, int h, const float* qq, float* s, float* mx_out) {
  const int lim = c.limit(b, i);
  float mx = -INFINITY;
  const int64_t stride = c.d.stride();
  for (int j = 0; j < lim; ++j) {
    s[j] = c.d.scale * dot(qq, k + (b * c.d.Tk + j) * stride + static_cast<int64_t>(h) * c.d.D, c.d.D);
    mx = std::max(mx, s[j]);
  }
  *mx_out = mx;
  return lim;
}

void fwd_or_lse(const Ctx& c, const float* q, const float* k, const float* v, float* o, float* lse) {
  const XAttnDims& d = c.d;
  const int64_t stride = d.stride();
  parallel_for(d.rows() * d.H, c.work(), [&](int64_t id) {
    thread_local std::vector<float> s, acc;
    if (s.size() < static_cast<size_t>(d.Tk)) s.resize(static_cast<size_t>(d.Tk));
    if (acc.size() < static_cast<size_t>(d.D)) acc.resize(static_cast<size_t>(d.D));
    const Item t = item_of(d, id);
    const float* qq = q + t.r * stride + static_cast<int64_t>(t.h) * d.D;
    float mx;
    const int lim = row_scores(c, k, t.b, t.i, t.h, qq, s.data(), &mx);
    float* out = o ? o + t.r * stride + static_cast<int64_t>(t.h) * d.D : nullptr;
    const int64_t li = t.r * d.H + t.h;  // lse layout: [row, head]
    if (lim == 0) {
      if (lse) lse[li] = 0.0f;
      if (out) std::fill(out, out + d.D, 0.0f);
      return;
    }
    double se = 0.0;
    for (int j = 0; j < lim; ++j) { s[static_cast<size_t>(j)] = std::exp(s[static_cast<size_t>(j)] - mx); se += s[static_cast<size_t>(j)]; }
    if (lse) lse[li] = mx + static_cast<float>(std::log(se));
    if (!out) return;
    std::fill(acc.begin(), acc.begin() + d.D, 0.0f);
    float* a = acc.data();
    for (int j = 0; j < lim; ++j) {
      const float* vv = v + (t.b * d.Tk + j) * stride + static_cast<int64_t>(t.h) * d.D;
      const float p = s[static_cast<size_t>(j)];
      for (int x = 0; x < d.D; ++x) a[x] += p * vv[x];
    }
    const float inv = static_cast<float>(1.0 / se);
    for (int x = 0; x < d.D; ++x) out[x] = a[x] * inv;
  });
}

void rowdot(const XAttnDims& d, const float* dO, const float* O, float* out) {
  const int64_t stride = d.stride();
  for (int64_t r = 0; r < d.rows(); ++r)
    for (int h = 0; h < d.H; ++h) {
      const int64_t o = r * stride + static_cast<int64_t>(h) * d.D;
      out[r * d.H + h] = dot(dO + o, O + o, d.D);
    }
}

// dS = P * (dP - rowdot) with P = exp(score - lse), dP = dO . v. dq = scale * sum_j dS k_j.
void grad_q(const Ctx& c, const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd, float* dq) {
  const XAttnDims& d = c.d;
  const int64_t stride = d.stride();
  parallel_for(d.rows() * d.H, 3.0 * c.work(), [&](int64_t id) {
    thread_local std::vector<float> acc;
    if (acc.size() < static_cast<size_t>(d.D)) acc.resize(static_cast<size_t>(d.D));
    const Item t = item_of(d, id);
    const int64_t o = t.r * stride + static_cast<int64_t>(t.h) * d.D, li = t.r * d.H + t.h;
    std::fill(acc.begin(), acc.begin() + d.D, 0.0f);
    float* a = acc.data();
    const int lim = c.limit(t.b, t.i);
    for (int j = 0; j < lim; ++j) {
      const int64_t at = (t.b * d.Tk + j) * stride + static_cast<int64_t>(t.h) * d.D;
      const float p = std::exp(d.scale * dot(q + o, k + at, d.D) - lse[li]);
      const float ds = p * (dot(dO + o, v + at, d.D) - rd[li]) * d.scale;
      for (int x = 0; x < d.D; ++x) a[x] += ds * k[at + x];
    }
    for (int x = 0; x < d.D; ++x) dq[o + x] = a[x];
  });
}

// One key row (b, j, h): the queries i that see it are all i (no causal mask) or i >= j (causal), when j < nv.
// want_k: dk = scale * sum_i dS q_i ; otherwise dv = sum_i P dO_i.
void grad_kv(const Ctx& c, bool want_k, const float* q, const float* k, const float* v, const float* lse, const float* dO, const float* rd,
             float* out) {
  const XAttnDims& d = c.d;
  const int64_t stride = d.stride();
  const int64_t krows = static_cast<int64_t>(d.B) * d.Tk;
  parallel_for(krows * d.H, 3.0 * c.work(), [&](int64_t id) {
    thread_local std::vector<float> acc;
    if (acc.size() < static_cast<size_t>(d.D)) acc.resize(static_cast<size_t>(d.D));
    const int h = static_cast<int>(id / krows);
    const int64_t row = id % krows, b = row / d.Tk;
    const int j = static_cast<int>(row % d.Tk);
    const int64_t at = row * stride + static_cast<int64_t>(h) * d.D;
    std::fill(acc.begin(), acc.begin() + d.D, 0.0f);
    float* a = acc.data();
    if (j < c.nv(b)) {
      for (int i = d.causal ? j : 0; i < d.Tq; ++i) {
        const int64_t qr = b * d.Tq + i, qo = qr * stride + static_cast<int64_t>(h) * d.D, li = qr * d.H + h;
        const float p = std::exp(d.scale * dot(q + qo, k + at, d.D) - lse[li]);
        if (want_k) {
          const float ds = p * (dot(dO + qo, v + at, d.D) - rd[li]) * d.scale;
          for (int x = 0; x < d.D; ++x) a[x] += ds * q[qo + x];
        } else {
          for (int x = 0; x < d.D; ++x) a[x] += p * dO[qo + x];
        }
      }
    }
    for (int x = 0; x < d.D; ++x) out[at + x] = a[x];
  });
}

}  // namespace

void run_xattn_node(const Node& n, const float* const* in, float* out) {
  Ctx c;
  c.d = xattn_dims(n);
  c.lens = c.d.has_lens ? in[n.in.size() - 1] : nullptr;
  switch (n.op) {
    case Op::XAttn: fwd_or_lse(c, in[0], in[1], in[2], out, nullptr); break;
    case Op::XAttnLse: fwd_or_lse(c, in[0], in[1], nullptr, nullptr, out); break;
    case Op::XAttnRowDot: rowdot(c.d, in[0], in[1], out); break;
    case Op::XAttnGradQ: grad_q(c, in[0], in[1], in[2], in[3], in[4], in[5], out); break;
    case Op::XAttnGradK: grad_kv(c, true, in[0], in[1], in[2], in[3], in[4], in[5], out); break;
    case Op::XAttnGradV: grad_kv(c, false, in[0], in[1], nullptr, in[2], in[3], nullptr, out); break;
    default: throw std::logic_error("xattn: not an xattn op");
  }
}

}  // namespace aic::cpu
