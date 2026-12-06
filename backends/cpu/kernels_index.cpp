#include "backends/cpu/kernels_index.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace aic::cpu::k {

namespace {
// Row selected by an id: -1 for padding (negative), throws for anything that is not a row of [0, bound).
int64_t row_of(float v, int64_t bound, const char* who, int64_t pos) {
  if (v < 0.0f) return -1;
  if (!(v < static_cast<float>(bound)))  // also catches NaN and +inf
    throw std::runtime_error(std::string(who) + ": id " + std::to_string(v) + " at position " + std::to_string(pos) + " is out of range [0, " + std::to_string(bound) + ")");
  return static_cast<int64_t>(v);
}
}  // namespace

void gather_rows(const float* x, const float* idx, float* y, int64_t N, int64_t E, int64_t F) {
  for (int64_t e = 0; e < E; ++e) {
    const int64_t r = row_of(idx[e], N, "gather_rows", e);
    float* o = y + e * F;
    if (r < 0) for (int64_t f = 0; f < F; ++f) o[f] = 0.0f;
    else for (int64_t f = 0; f < F; ++f) o[f] = x[r * F + f];
  }
}

void scatter_add(const float* src, const float* idx, float* out, int64_t E, int64_t n_out, int64_t F) {
  std::vector<double> acc(static_cast<size_t>(n_out * F), 0.0);
  for (int64_t e = 0; e < E; ++e) {
    const int64_t r = row_of(idx[e], n_out, "scatter_add", e);
    if (r < 0) continue;
    for (int64_t f = 0; f < F; ++f) acc[static_cast<size_t>(r * F + f)] += src[e * F + f];
  }
  for (size_t i = 0; i < acc.size(); ++i) out[i] = static_cast<float>(acc[i]);
}

void segment_softmax(const float* x, const float* seg, float* y, int64_t E, int64_t H, int64_t n_seg) {
  constexpr double kNegInf = -std::numeric_limits<double>::infinity();
  std::vector<double> mx(static_cast<size_t>(n_seg * H), kNegInf), z(static_cast<size_t>(n_seg * H), 0.0);
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = row_of(seg[e], n_seg, "segment_softmax", e);
    if (s < 0) continue;
    for (int64_t h = 0; h < H; ++h) { double& m = mx[static_cast<size_t>(s * H + h)]; if (x[e * H + h] > m) m = x[e * H + h]; }
  }
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = seg[e] < 0.0f ? -1 : static_cast<int64_t>(seg[e]);
    if (s < 0) continue;
    for (int64_t h = 0; h < H; ++h) {
      const double m = mx[static_cast<size_t>(s * H + h)];
      if (m != kNegInf) z[static_cast<size_t>(s * H + h)] += std::exp(static_cast<double>(x[e * H + h]) - m);
    }
  }
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = seg[e] < 0.0f ? -1 : static_cast<int64_t>(seg[e]);
    for (int64_t h = 0; h < H; ++h) {
      if (s < 0) { y[e * H + h] = 0.0f; continue; }
      const double m = mx[static_cast<size_t>(s * H + h)], zz = z[static_cast<size_t>(s * H + h)];
      y[e * H + h] = zz > 0.0 ? static_cast<float>(std::exp(static_cast<double>(x[e * H + h]) - m) / zz) : 0.0f;
    }
  }
}

void segment_softmax_grad(const float* y, const float* dy, const float* seg, float* dx, int64_t E, int64_t H, int64_t n_seg) {
  std::vector<double> dot(static_cast<size_t>(n_seg * H), 0.0);
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = row_of(seg[e], n_seg, "segment_softmax_grad", e);
    if (s < 0) continue;
    for (int64_t h = 0; h < H; ++h) dot[static_cast<size_t>(s * H + h)] += static_cast<double>(y[e * H + h]) * dy[e * H + h];
  }
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = seg[e] < 0.0f ? -1 : static_cast<int64_t>(seg[e]);
    for (int64_t h = 0; h < H; ++h)
      dx[e * H + h] = s < 0 ? 0.0f : static_cast<float>(y[e * H + h] * (static_cast<double>(dy[e * H + h]) - dot[static_cast<size_t>(s * H + h)]));
  }
}

namespace {
// First (lowest entry id) maximal entry of every (segment, column); -1 for empty segments.
std::vector<int32_t> segment_argmax(const float* src, const float* seg, int64_t E, int64_t F, int64_t n_seg, const char* who) {
  std::vector<int32_t> arg(static_cast<size_t>(n_seg * F), -1);
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = row_of(seg[e], n_seg, who, e);
    if (s < 0) continue;
    for (int64_t f = 0; f < F; ++f) {
      int32_t& a = arg[static_cast<size_t>(s * F + f)];
      if (a < 0 || src[e * F + f] > src[static_cast<int64_t>(a) * F + f]) a = static_cast<int32_t>(e);
    }
  }
  return arg;
}
}  // namespace

void segment_max(const float* src, const float* seg, float* out, int64_t E, int64_t F, int64_t n_seg) {
  const std::vector<int32_t> arg = segment_argmax(src, seg, E, F, n_seg, "segment_max");
  for (int64_t s = 0; s < n_seg; ++s)
    for (int64_t f = 0; f < F; ++f) {
      const int32_t a = arg[static_cast<size_t>(s * F + f)];
      out[s * F + f] = a < 0 ? 0.0f : src[static_cast<int64_t>(a) * F + f];
    }
}

// Every entry that attains the maximum of its (segment, column) gets dy / (number of entries that attain it): torch scatter_reduce
// "amax" (and PyG's max aggregation, which uses it) splits the gradient of a tie evenly instead of crowning one entry. A NaN maximum
// equals no entry, so it passes no gradient (the same as torch).
void segment_max_grad(const float* src, const float* seg, const float* dy, float* dsrc, int64_t E, int64_t F, int64_t n_seg) {
  const std::vector<int32_t> arg = segment_argmax(src, seg, E, F, n_seg, "segment_max_grad");
  const auto top = [&](int64_t s, int64_t f) { return src[static_cast<int64_t>(arg[static_cast<size_t>(s * F + f)]) * F + f]; };
  std::vector<int32_t> ties(static_cast<size_t>(n_seg * F), 0);
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = seg[e] < 0.0f ? -1 : static_cast<int64_t>(seg[e]);
    if (s < 0) continue;
    for (int64_t f = 0; f < F; ++f)
      if (src[e * F + f] == top(s, f)) ++ties[static_cast<size_t>(s * F + f)];
  }
  for (int64_t e = 0; e < E; ++e) {
    const int64_t s = seg[e] < 0.0f ? -1 : static_cast<int64_t>(seg[e]);
    for (int64_t f = 0; f < F; ++f)
      dsrc[e * F + f] = s >= 0 && src[e * F + f] == top(s, f) ? dy[s * F + f] / static_cast<float>(ties[static_cast<size_t>(s * F + f)]) : 0.0f;
  }
}

void masked_fill(const float* x, const float* mask, float value, float* y, int64_t n, int64_t inner) {
  for (int64_t i = 0; i < n; ++i) y[i] = mask[i / inner] != 0.0f ? value : x[i];
}

void where_select(const float* mask, const float* a, const float* b, float* y, int64_t n, int64_t inner) {
  for (int64_t i = 0; i < n; ++i) y[i] = mask[i / inner] != 0.0f ? a[i] : b[i];
}

void mask_keep(const float* mask, const float* dy, float* dx, int64_t n, int64_t inner, bool keep_masked) {
  for (int64_t i = 0; i < n; ++i) dx[i] = (mask[i / inner] != 0.0f) == keep_masked ? dy[i] : 0.0f;
}

}  // namespace aic::cpu::k
