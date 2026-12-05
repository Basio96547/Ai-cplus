#pragma once
// Random-shape cases of the tensor ops with a naive reference ("oracle") that uses plain coordinates and no
// strides, merging or kernels: it checks the index plans (broadcast strides, axis merging, reduction groups)
// that the CPU executor and the OpenCL kernels share. Used by tests/test_tensor.cpp and tests/test_tensor_gpu.cpp.
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::test {

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull) { for (int i = 0; i < 4; ++i) next(); }
  uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
  int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1)); }  // inclusive
  float uni() { return static_cast<float>(next() >> 40) / 16777216.0f; }                                    // [0,1)
  bool coin(int percent = 50) { return range(0, 99) < percent; }
};

using Builder = std::function<int(Graph&, const std::vector<int>&)>;

struct RandCase {
  std::string name;
  std::vector<Tensor> inputs;
  std::vector<char> trainable;            // inputs that get a gradient
  Builder build;
  std::function<Tensor()> oracle;         // expected forward output
  bool fd_ok = true;                      // smooth at the sampled point (finite differences are meaningful)
};

inline std::vector<int64_t> rand_shape(Rng& r, int rank, int max_dim, int64_t max_numel) {
  std::vector<int64_t> s(static_cast<size_t>(rank));
  for (auto& d : s) d = r.range(1, max_dim);
  while (numel_of(s) > max_numel) { auto it = std::max_element(s.begin(), s.end()); *it = std::max<int64_t>(1, *it / 2); }
  return s;
}

inline Tensor rand_tensor(Rng& r, const std::vector<int64_t>& shape, float scale = 1.0f) {
  Tensor t(shape);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = (r.uni() + r.uni() + r.uni() - 1.5f) * 2.0f * scale;
  return t;
}
// distinct values on a 0.07 grid in random order: no ties, no near-ties (finite differences stay valid)
inline Tensor spaced_tensor(Rng& r, const std::vector<int64_t>& shape) {
  Tensor t(shape);
  std::vector<int> idx(t.numel());
  std::iota(idx.begin(), idx.end(), 0);
  for (size_t i = idx.size(); i > 1; --i) std::swap(idx[i - 1], idx[static_cast<size_t>(r.next() % i)]);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = 0.07f * static_cast<float>(idx[i]) - 1.0f;
  return t;
}
inline Tensor nonzero_tensor(Rng& r, const std::vector<int64_t>& shape) {
  Tensor t(shape);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = (0.7f + 1.8f * r.uni()) * (r.coin() ? 1.0f : -1.0f);
  return t;
}
inline Tensor quantized_tensor(Rng& r, const std::vector<int64_t>& shape) {  // lots of exact ties
  Tensor t(shape);
  for (size_t i = 0; i < t.numel(); ++i) t[i] = static_cast<float>(r.range(0, 2));
  return t;
}

// ---- coordinate helpers (deliberately naive) ---------------------------------------------------------
inline std::vector<int64_t> unravel(int64_t i, const std::vector<int64_t>& shape) {
  std::vector<int64_t> c(shape.size());
  for (size_t k = shape.size(); k-- > 0;) { c[k] = i % shape[k]; i /= shape[k]; }
  return c;
}
inline int64_t ravel(const std::vector<int64_t>& c, const std::vector<int64_t>& shape) {
  int64_t i = 0;
  for (size_t k = 0; k < shape.size(); ++k) i = i * shape[k] + c[k];
  return i;
}

inline Tensor naive_broadcast_bin(const Tensor& a, const Tensor& b, int kind, const std::vector<int64_t>& out) {
  Tensor y(out);
  for (int64_t i = 0; i < numel_of(out); ++i) {
    const auto c = unravel(i, out);
    auto at = [&](const Tensor& t) {
      int64_t idx = 0;
      for (size_t d = 0; d < t.rank(); ++d) {
        const size_t axis = out.size() - t.rank() + d;
        idx = idx * t.dim(d) + (t.dim(d) == 1 ? 0 : c[axis]);
      }
      return t[static_cast<size_t>(idx)];
    };
    const float u = at(a), v = at(b);
    y[static_cast<size_t>(i)] = kind == 0 ? u + v : kind == 1 ? u - v : kind == 2 ? u * v : u / v;
  }
  return y;
}

// mode: 0 sum, 1 mean, 2 max, 3 argmax (index among the reduced elements in row-major order, first wins)
inline Tensor naive_reduce(const Tensor& x, int mask, int mode, bool keepdim) {
  std::vector<int64_t> kept, red, kept_axes, red_axes, out;
  for (size_t j = 0; j < x.rank(); ++j) {
    if (mask >> j & 1) { red.push_back(x.dim(j)); red_axes.push_back(static_cast<int64_t>(j)); if (keepdim) out.push_back(1); }
    else { kept.push_back(x.dim(j)); kept_axes.push_back(static_cast<int64_t>(j)); out.push_back(x.dim(j)); }
  }
  if (out.empty()) out.push_back(1);
  Tensor y(out);
  const int64_t nk = numel_of(kept), nr = numel_of(red);
  for (int64_t o = 0; o < nk; ++o) {
    const auto kc = unravel(o, kept);
    double acc = 0.0;
    float best = 0.0f;
    int64_t best_r = 0;
    for (int64_t r = 0; r < nr; ++r) {
      const auto rc = unravel(r, red);
      std::vector<int64_t> c(x.rank());
      for (size_t k = 0; k < kept_axes.size(); ++k) c[static_cast<size_t>(kept_axes[k])] = kc[k];
      for (size_t k = 0; k < red_axes.size(); ++k) c[static_cast<size_t>(red_axes[k])] = rc[k];
      const float v = x[static_cast<size_t>(ravel(c, x.shape()))];
      acc += v;
      if (r == 0 || v > best) { best = v; best_r = r; }
    }
    y[static_cast<size_t>(o)] = mode == 0 ? static_cast<float>(acc) : mode == 1 ? static_cast<float>(acc / static_cast<double>(nr)) : mode == 2 ? best : static_cast<float>(best_r);
  }
  return y;
}

inline RandCase rc_binary(Rng& r, int kind) {
  const int rank = r.range(1, 5);
  const std::vector<int64_t> out = rand_shape(r, rank, 6, 300);
  auto derive = [&](bool must_vary) {
    std::vector<int64_t> s = out;
    for (auto& d : s) if (r.coin(40)) d = 1;
    if (must_vary && s == out && rank > 0) s[static_cast<size_t>(r.range(0, rank - 1))] = 1;
    const int drop = r.coin(30) ? r.range(0, rank - 1) : 0;  // leading axes the operand lacks
    s.erase(s.begin(), s.begin() + drop);
    return s;
  };
  std::vector<int64_t> sa = derive(false), sb = derive(false);
  if (r.coin(10)) sb.assign(1, 1);
  RandCase c;
  static const char* names[] = {"badd", "bsub", "bmul", "bdiv"};
  c.name = std::string(names[kind]) + " " + std::to_string(sa.size()) + "d x " + std::to_string(sb.size()) + "d";
  c.inputs = {rand_tensor(r, sa), kind == 3 ? nonzero_tensor(r, sb) : rand_tensor(r, sb)};
  c.trainable = {1, 1};
  c.build = [kind](Graph& g, const std::vector<int>& in) {
    return kind == 0 ? g.badd(in[0], in[1]) : kind == 1 ? g.bsub(in[0], in[1]) : kind == 2 ? g.bmul(in[0], in[1]) : g.bdiv(in[0], in[1]);
  };
  const Tensor a = c.inputs[0], b = c.inputs[1];
  std::vector<int64_t> o(std::max(sa.size(), sb.size()));
  for (size_t k = 0; k < o.size(); ++k) {
    const int64_t da = k + sa.size() >= o.size() ? sa[k + sa.size() - o.size()] : 1, db = k + sb.size() >= o.size() ? sb[k + sb.size() - o.size()] : 1;
    o[k] = std::max(da, db);
  }
  c.oracle = [a, b, kind, o]() { return naive_broadcast_bin(a, b, kind, o); };
  return c;
}

inline RandCase rc_reduce(Rng& r, int mode) {
  const int rank = r.range(1, 5);
  const std::vector<int64_t> shape = rand_shape(r, rank, 70, 1500);  // groups of up to ~70+ elements: spans work-group lanes
  int mask = r.range(1, (1 << rank) - 1);
  const bool keep = r.coin();
  const bool ties = (mode >= 2) && r.coin(40);
  RandCase c;
  static const char* names[] = {"reduce_sum", "reduce_mean", "reduce_max", "reduce_argmax"};
  c.name = std::string(names[mode]) + " rank " + std::to_string(rank) + (ties ? " ties" : "") + (keep ? " keepdim" : "");
  c.inputs = {mode >= 2 ? (ties ? quantized_tensor(r, shape) : spaced_tensor(r, shape)) : rand_tensor(r, shape)};
  c.trainable = {static_cast<char>(mode != 3)};
  c.fd_ok = !ties;
  std::vector<int> axes;
  for (int j = 0; j < rank; ++j) if (mask >> j & 1) axes.push_back(r.coin(30) ? j - rank : j);  // negative axes too
  if (mask == (1 << rank) - 1 && r.coin()) axes.clear();                                         // empty list = all axes
  c.build = [mode, axes, keep](Graph& g, const std::vector<int>& in) {
    return mode == 0 ? g.reduce_sum(in[0], axes, keep) : mode == 1 ? g.reduce_mean(in[0], axes, keep) : mode == 2 ? g.reduce_max(in[0], axes, keep) : g.reduce_argmax(in[0], axes, keep);
  };
  const Tensor x = c.inputs[0];
  c.oracle = [x, mask, mode, keep]() { return naive_reduce(x, mask, mode, keep); };
  return c;
}

inline RandCase rc_permute(Rng& r) {
  const int rank = r.range(1, 5);
  const std::vector<int64_t> shape = rand_shape(r, rank, 6, 400);
  std::vector<int> perm(static_cast<size_t>(rank));
  std::iota(perm.begin(), perm.end(), 0);
  for (size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[static_cast<size_t>(r.next() % i)]);
  RandCase c;
  c.name = "permute rank " + std::to_string(rank);
  c.inputs = {rand_tensor(r, shape)};
  c.trainable = {1};
  c.build = [perm](Graph& g, const std::vector<int>& in) { return g.permute(in[0], perm); };
  const Tensor x = c.inputs[0];
  c.oracle = [x, perm, shape]() {
    std::vector<int64_t> os(shape.size());
    for (size_t k = 0; k < os.size(); ++k) os[k] = shape[static_cast<size_t>(perm[k])];
    Tensor y(os);
    for (int64_t i = 0; i < numel_of(os); ++i) {
      const auto oc = unravel(i, os);
      std::vector<int64_t> ic(shape.size());
      for (size_t k = 0; k < os.size(); ++k) ic[static_cast<size_t>(perm[k])] = oc[k];
      y[static_cast<size_t>(i)] = x[static_cast<size_t>(ravel(ic, shape))];
    }
    return y;
  };
  return c;
}

inline RandCase rc_slice_pad(Rng& r, bool pad) {
  const int rank = r.range(1, 5);
  const std::vector<int64_t> shape = rand_shape(r, rank, 8, 400);
  RandCase c;
  c.inputs = {rand_tensor(r, shape)};
  c.trainable = {1};
  const Tensor x = c.inputs[0];
  if (!pad) {
    const int axis = r.range(0, rank - 1);
    const int64_t len = r.range(1, static_cast<int>(shape[static_cast<size_t>(axis)])), start = r.range(0, static_cast<int>(shape[static_cast<size_t>(axis)] - len));
    c.name = "slice rank " + std::to_string(rank);
    c.build = [=](Graph& g, const std::vector<int>& in) { return g.slice(in[0], axis, start, len); };
    c.oracle = [=]() {
      std::vector<int64_t> os = shape;
      os[static_cast<size_t>(axis)] = len;
      Tensor y(os);
      for (int64_t i = 0; i < numel_of(os); ++i) {
        auto ic = unravel(i, os);
        ic[static_cast<size_t>(axis)] += start;
        y[static_cast<size_t>(i)] = x[static_cast<size_t>(ravel(ic, shape))];
      }
      return y;
    };
  } else {
    std::vector<std::pair<int64_t, int64_t>> pads;
    for (int k = 0; k < rank; ++k) pads.emplace_back(r.coin(50) ? r.range(0, 3) : 0, r.coin(50) ? r.range(0, 3) : 0);
    const float value = static_cast<float>(r.range(-3, 3)) * 0.5f;
    c.name = "pad_const rank " + std::to_string(rank);
    c.build = [=](Graph& g, const std::vector<int>& in) { return g.pad_const(in[0], pads, value); };
    c.oracle = [=]() {
      std::vector<int64_t> os = shape;
      for (size_t k = 0; k < os.size(); ++k) os[k] += pads[k].first + pads[k].second;
      Tensor y(os, value);
      for (int64_t i = 0; i < numel_of(shape); ++i) {
        auto oc = unravel(i, shape);
        for (size_t k = 0; k < oc.size(); ++k) oc[k] += pads[k].first;
        y[static_cast<size_t>(ravel(oc, os))] = x[static_cast<size_t>(i)];
      }
      return y;
    };
  }
  return c;
}

inline RandCase rc_concat(Rng& r) {
  const int rank = r.range(1, 5), parts = r.range(1, 4), axis = r.range(0, rank - 1);
  std::vector<int64_t> base = rand_shape(r, rank, 5, 120);
  RandCase c;
  c.name = "concat " + std::to_string(parts) + " inputs rank " + std::to_string(rank);
  std::vector<std::vector<int64_t>> shapes;
  for (int p = 0; p < parts; ++p) {
    auto s = base;
    s[static_cast<size_t>(axis)] = r.range(1, 70);  // long axes cross the 64-lane boundary
    if (numel_of(s) > 3000) s[static_cast<size_t>(axis)] = r.range(1, 5);
    shapes.push_back(s);
    c.inputs.push_back(rand_tensor(r, s));
    c.trainable.push_back(1);
  }
  const int neg_axis = r.coin(30) ? axis - rank : axis;
  c.build = [neg_axis](Graph& g, const std::vector<int>& in) { return g.concat(in, neg_axis); };
  const auto ins = c.inputs;
  c.oracle = [=]() {
    std::vector<int64_t> os = shapes[0];
    os[static_cast<size_t>(axis)] = 0;
    for (auto& s : shapes) os[static_cast<size_t>(axis)] += s[static_cast<size_t>(axis)];
    Tensor y(os);
    int64_t at = 0;
    for (size_t p = 0; p < shapes.size(); ++p) {
      for (int64_t i = 0; i < numel_of(shapes[p]); ++i) {
        auto c2 = unravel(i, shapes[p]);
        c2[static_cast<size_t>(axis)] += at;
        y[static_cast<size_t>(ravel(c2, os))] = ins[p][static_cast<size_t>(i)];
      }
      at += shapes[p][static_cast<size_t>(axis)];
    }
    return y;
  };
  return c;
}

inline RandCase rc_axis_op(Rng& r, int which) {  // 0 flip, 1 roll, 2 cumsum, 3 cumsum reverse
  const int rank = r.range(1, 5), axis = r.range(0, rank - 1);
  const std::vector<int64_t> shape = rand_shape(r, rank, 70, 600);
  const int shift = r.range(-9, 9);
  RandCase c;
  static const char* names[] = {"flip", "roll", "cumsum", "cumsum reverse"};
  c.name = std::string(names[which]) + " rank " + std::to_string(rank);
  c.inputs = {rand_tensor(r, shape)};
  c.trainable = {1};
  c.build = [=](Graph& g, const std::vector<int>& in) {
    return which == 0 ? g.flip(in[0], axis) : which == 1 ? g.roll(in[0], shift, axis) : g.cumsum(in[0], axis, which == 3);
  };
  const Tensor x = c.inputs[0];
  c.oracle = [=]() {
    Tensor y(shape);
    const int64_t len = shape[static_cast<size_t>(axis)];
    for (int64_t i = 0; i < numel_of(shape); ++i) {
      auto c2 = unravel(i, shape);
      if (which == 0) { c2[static_cast<size_t>(axis)] = len - 1 - c2[static_cast<size_t>(axis)]; y[static_cast<size_t>(i)] = x[static_cast<size_t>(ravel(c2, shape))]; }
      else if (which == 1) { c2[static_cast<size_t>(axis)] = ((c2[static_cast<size_t>(axis)] - shift) % len + len) % len; y[static_cast<size_t>(i)] = x[static_cast<size_t>(ravel(c2, shape))]; }
      else {
        double acc = 0.0;
        const int64_t me = c2[static_cast<size_t>(axis)];
        for (int64_t k = which == 2 ? 0 : me; k <= (which == 2 ? me : len - 1); ++k) { c2[static_cast<size_t>(axis)] = k; acc += x[static_cast<size_t>(ravel(c2, shape))]; }
        y[static_cast<size_t>(i)] = static_cast<float>(acc);
      }
    }
    return y;
  };
  return c;
}

inline RandCase rc_expand(Rng& r) {
  const int rank = r.range(1, 5);
  const std::vector<int64_t> out = rand_shape(r, rank, 6, 300);
  std::vector<int64_t> s = out;
  for (auto& d : s) if (r.coin(50)) d = 1;
  s.erase(s.begin(), s.begin() + (r.coin(30) ? r.range(0, rank - 1) : 0));
  RandCase c;
  c.name = "expand " + std::to_string(s.size()) + "d -> " + std::to_string(rank) + "d";
  c.inputs = {rand_tensor(r, s)};
  c.trainable = {1};
  c.build = [out](Graph& g, const std::vector<int>& in) { return g.expand(in[0], out); };
  const Tensor x = c.inputs[0];
  c.oracle = [x, out]() { return naive_broadcast_bin(x, Tensor({1}, 0.0f), 0, out); };  // x + 0 broadcast to `out`
  return c;
}

inline RandCase rc_softmax(Rng& r, bool log_form) {
  const int rank = r.range(1, 4);
  std::vector<int64_t> shape = rand_shape(r, rank, 5, 40);
  shape.back() = r.coin(30) ? r.range(1, 16) : r.range(17, 140);  // short rows, rows spanning several 64-lane strides
  RandCase c;
  c.name = std::string(log_form ? "log_softmax" : "softmax") + " cols " + std::to_string(shape.back());
  c.inputs = {rand_tensor(r, shape, 3.0f)};
  c.trainable = {1};
  c.build = [log_form](Graph& g, const std::vector<int>& in) { return log_form ? g.log_softmax(in[0]) : g.softmax(in[0]); };
  const Tensor x = c.inputs[0];
  c.oracle = [x, log_form]() {
    Tensor y(x.shape());
    const size_t cols = static_cast<size_t>(x.shape().back());
    for (size_t row = 0; row < x.numel() / cols; ++row) {
      double mx = -1e300, sum = 0.0;
      for (size_t k = 0; k < cols; ++k) mx = std::max(mx, static_cast<double>(x[row * cols + k]));
      for (size_t k = 0; k < cols; ++k) sum += std::exp(static_cast<double>(x[row * cols + k]) - mx);
      for (size_t k = 0; k < cols; ++k) {
        const double z = static_cast<double>(x[row * cols + k]) - mx;
        y[row * cols + k] = static_cast<float>(log_form ? z - std::log(sum) : std::exp(z) / sum);
      }
    }
    return y;
  };
  return c;
}

// A mixed list of `count` random cases (every kind appears), reproducible from `seed`.
inline std::vector<RandCase> random_cases(uint64_t seed, int count) {
  Rng r(seed);
  std::vector<RandCase> v;
  for (int i = 0; i < count; ++i) {
    switch (i % 13) {
      case 0: v.push_back(rc_binary(r, r.range(0, 3))); break;
      case 1: v.push_back(rc_reduce(r, r.range(0, 3))); break;
      case 2: v.push_back(rc_permute(r)); break;
      case 3: v.push_back(rc_slice_pad(r, false)); break;
      case 4: v.push_back(rc_slice_pad(r, true)); break;
      case 5: v.push_back(rc_concat(r)); break;
      case 6: v.push_back(rc_axis_op(r, r.range(0, 3))); break;
      case 7: v.push_back(rc_expand(r)); break;
      case 8: v.push_back(rc_softmax(r, r.coin())); break;
      case 9: v.push_back(rc_binary(r, r.range(0, 3))); break;
      case 10: v.push_back(rc_reduce(r, r.range(0, 3))); break;
      case 11: v.push_back(rc_permute(r)); break;
      default: v.push_back(rc_axis_op(r, r.range(0, 3))); break;
    }
  }
  return v;
}

}  // namespace aic::test
