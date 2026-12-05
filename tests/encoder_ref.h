#pragma once
// Shared by tests/test_ops.cpp (CPU executor vs double precision) and tests/test_gpu.cpp (OpenCL vs CPU executor):
// independent double-precision references for the encoder ops (LayerNorm, Gelu, AttnBidir) and for one BERT
// encoder layer, the graph that builds that layer, and the error metric. Nothing here calls the engine's kernels.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::test::enc {

using Vec = std::vector<double>;

inline Vec to_d(const Tensor& t) { return Vec(t.data(), t.data() + t.numel()); }

// error = |got - ref| / max(|ref|, floor). floor = 1 makes it relative for values >= 1 and absolute below (outputs of
// LayerNorm / attention / a BERT layer are O(1)); GELU uses a tiny floor so its tails are compared relatively too.
inline double max_err(const float* got, const Vec& ref, double floor = 1.0) {
  double worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double e = std::fabs(static_cast<double>(got[i]) - ref[i]) / std::max(std::fabs(ref[i]), floor);
    worst = std::max(worst, std::isfinite(e) ? e : 1e300);  // NaN / inf in the output counts as a failure
  }
  return worst;
}
inline double max_err(const float* got, const float* ref, size_t n, double floor = 1.0) {
  Vec r(ref, ref + n);
  return max_err(got, r, floor);
}
inline bool all_finite(const float* x, size_t n) {
  for (size_t i = 0; i < n; ++i) if (!std::isfinite(x[i])) return false;
  return true;
}

// ---- LayerNorm -------------------------------------------------------------------------------------
// x [R,H] -> (x - mean) / sqrt(var + eps) * gamma + beta, population variance. long double accumulators.
inline Vec ref_layernorm(const Vec& x, const Vec& gamma, const Vec& beta, int64_t R, int64_t H, float eps) {
  Vec y(x.size());
  for (int64_t r = 0; r < R; ++r) {
    long double mean = 0.0L;
    for (int64_t j = 0; j < H; ++j) mean += x[static_cast<size_t>(r * H + j)];
    mean /= static_cast<long double>(H);
    long double var = 0.0L;
    for (int64_t j = 0; j < H; ++j) { const long double d = x[static_cast<size_t>(r * H + j)] - mean; var += d * d; }
    var /= static_cast<long double>(H);
    const long double inv = 1.0L / std::sqrt(var + static_cast<long double>(eps));
    for (int64_t j = 0; j < H; ++j)
      y[static_cast<size_t>(r * H + j)] = static_cast<double>((x[static_cast<size_t>(r * H + j)] - mean) * inv * gamma[static_cast<size_t>(j)] + beta[static_cast<size_t>(j)]);
  }
  return y;
}

// Rows with different personalities, cycling with the row index: ordinary, large offset and scale, nearly constant
// around 1 (variance ~ eps = 1e-12), nearly constant around 1000, exactly constant, tiny values (variance << eps).
inline Tensor ln_rows(int64_t R, int64_t H, uint64_t seed) {
  Tensor noise = Tensor::randn({R, H}, seed, 1.0f), x({R, H});
  for (int64_t r = 0; r < R; ++r)
    for (int64_t j = 0; j < H; ++j) {
      const float n = noise[static_cast<size_t>(r * H + j)];
      float v = 0.0f;
      switch (r % 6) {
        case 0: v = n; break;
        case 1: v = 50.0f + 100.0f * n; break;
        case 2: v = 1.0f + 1e-6f * n; break;
        case 3: v = 1000.0f + 1e-3f * n; break;
        case 4: v = 3.14159f; break;
        default: v = 1e-3f + 1e-9f * n; break;
      }
      x[static_cast<size_t>(r * H + j)] = v;
    }
  return x;
}

// ---- GELU ------------------------------------------------------------------------------------------
// Exact erf form 0.5*x*(1+erf(x/sqrt 2)); the negative half goes through erfc (identical value, no cancellation).
inline double ref_gelu(double x) {
  const long double v = x, s = std::sqrt(2.0L);
  return static_cast<double>(x >= 0.0 ? 0.5L * v * (1.0L + std::erf(v / s)) : 0.5L * v * std::erfc(-v / s));
}

// ---- bidirectional attention with a key padding mask -------------------------------------------------
// q,k,v [B*T, H*D]; lens[b] valid keys (exact integers in the tests). Textbook softmax (no max subtraction: long double
// takes exp(+-400) without overflow) over keys s < lens[b]; zeros when no key is valid.
inline Vec ref_attn_bidir(const Vec& q, const Vec& k, const Vec& v, const Vec& lens, int B, int T, int H, int D) {
  const int64_t stride = static_cast<int64_t>(H) * D;
  Vec o(static_cast<size_t>(B) * T * stride, 0.0);
  std::vector<long double> w(static_cast<size_t>(T));
  for (int b = 0; b < B; ++b) {
    const int nv = static_cast<int>(std::min<double>(std::max<double>(lens[static_cast<size_t>(b)], 0.0), T));
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < H; ++h) {
        if (nv == 0) continue;
        const int64_t qr = (static_cast<int64_t>(b) * T + t) * stride + static_cast<int64_t>(h) * D;
        long double z = 0.0L;
        for (int s = 0; s < nv; ++s) {
          const int64_t kr = (static_cast<int64_t>(b) * T + s) * stride + static_cast<int64_t>(h) * D;
          long double dot = 0.0L;
          for (int d = 0; d < D; ++d) dot += static_cast<long double>(q[static_cast<size_t>(qr + d)]) * k[static_cast<size_t>(kr + d)];
          w[static_cast<size_t>(s)] = std::exp(dot / std::sqrt(static_cast<long double>(D)));
          z += w[static_cast<size_t>(s)];
        }
        for (int d = 0; d < D; ++d) {
          long double acc = 0.0L;
          for (int s = 0; s < nv; ++s) acc += w[static_cast<size_t>(s)] * v[static_cast<size_t>((static_cast<int64_t>(b) * T + s) * stride + static_cast<int64_t>(h) * D + d)];
          o[static_cast<size_t>(qr + d)] = static_cast<double>(acc / z);
        }
      }
  }
  return o;
}

// Test fixtures shared by the CPU and GPU attention tests.
struct AttnCase { int B, T, H, D; };

// Valid-token counts to try for a case: full rows, one token, none, and mixed.
inline std::vector<std::vector<float>> lens_sets(const AttnCase& c) {
  const float T = static_cast<float>(c.T);
  if (c.B == 1) return {{T}, {1}, {0}, {std::max(1.0f, T - 2)}};
  if (c.B == 2) return {{T - 1, std::floor(T / 2)}, {T, 1}, {0, T}};
  return {{T, 1, 0}, {T - 1, std::floor(T / 2), 2}};
}

// Overwrites rows t >= lens[b] of a [B*T, H*D] tensor with garbage (NaN if asked): the padding-mask property is that
// the output of the valid rows does not depend on them.
inline void scribble_padding(Tensor& x, const AttnCase& c, const std::vector<float>& lens, float scale, bool nan) {
  const int64_t W = static_cast<int64_t>(c.H) * c.D;
  Tensor junk = Tensor::randn({static_cast<int64_t>(c.B) * c.T, W}, 4242, scale);
  for (int b = 0; b < c.B; ++b)
    for (int t = static_cast<int>(lens[static_cast<size_t>(b)]); t < c.T; ++t)
      for (int64_t j = 0; j < W; ++j) x[(static_cast<int64_t>(b) * c.T + t) * W + j] = nan ? std::numeric_limits<float>::quiet_NaN() : junk[(static_cast<int64_t>(b) * c.T + t) * W + j];
}

// ---- one BERT encoder layer (post-LN) ------------------------------------------------------------------
struct BertCfg { int B, T, nh, D, ffn; float eps; int hid() const { return nh * D; } int64_t rows() const { return static_cast<int64_t>(B) * T; } };

// Weights in the Hugging Face [out][in] layout, as dense(x) = x W^T + b.
struct BertW { Tensor Wq, bq, Wk, bk, Wv, bv, Wo, bo, g1, be1, W1, bi, W2, bo2, g2, be2; };

// `round` maps every weight (identity by default): test_gpu rounds to fp16 so the GPU's fp16 weight copies equal the CPU's.
inline BertW make_bert_weights(const BertCfg& c, uint64_t seed, const std::function<float(float)>& round = nullptr) {
  const int64_t H = c.hid(), F = c.ffn;
  const float sw = 1.0f / std::sqrt(static_cast<float>(H));
  BertW w;
  auto fill = [&](Tensor& t, std::vector<int64_t> shape, float scale, float offset, uint64_t s) {
    t = Tensor::randn(std::move(shape), seed * 977 + s, scale);
    for (size_t i = 0; i < t.numel(); ++i) { t[i] += offset; if (round) t[i] = round(t[i]); }
  };
  fill(w.Wq, {H, H}, sw, 0.0f, 1); fill(w.bq, {H}, 0.1f, 0.0f, 2);
  fill(w.Wk, {H, H}, sw, 0.0f, 3); fill(w.bk, {H}, 0.1f, 0.0f, 4);
  fill(w.Wv, {H, H}, sw, 0.0f, 5); fill(w.bv, {H}, 0.1f, 0.0f, 6);
  fill(w.Wo, {H, H}, sw, 0.0f, 7); fill(w.bo, {H}, 0.1f, 0.0f, 8);
  fill(w.g1, {H}, 0.1f, 1.0f, 9); fill(w.be1, {H}, 0.1f, 0.0f, 10);
  fill(w.W1, {F, H}, sw, 0.0f, 11); fill(w.bi, {F}, 0.1f, 0.0f, 12);
  fill(w.W2, {H, F}, 1.0f / std::sqrt(static_cast<float>(F)), 0.0f, 13); fill(w.bo2, {H}, 0.1f, 0.0f, 14);
  fill(w.g2, {H}, 0.1f, 1.0f, 15); fill(w.be2, {H}, 0.1f, 0.0f, 16);
  return w;
}

// y[r,o] = sum_i x[r,i] W[o,i] + b[o]
inline Vec ref_dense(const Vec& x, int64_t R, int64_t in, const Tensor& W, const Tensor& b, int64_t out) {
  Vec y(static_cast<size_t>(R * out));
  for (int64_t r = 0; r < R; ++r)
    for (int64_t o = 0; o < out; ++o) {
      long double acc = b[static_cast<size_t>(o)];
      for (int64_t i = 0; i < in; ++i) acc += static_cast<long double>(x[static_cast<size_t>(r * in + i)]) * W[static_cast<size_t>(o * in + i)];
      y[static_cast<size_t>(r * out + o)] = static_cast<double>(acc);
    }
  return y;
}

// attn_out = LN(dense(ctx) + x); out = LN(dense2(gelu(dense1(attn_out))) + attn_out)
inline Vec ref_bert_layer(const BertCfg& c, const BertW& w, const Vec& x, const Vec& lens) {
  const int64_t R = c.rows(), H = c.hid(), F = c.ffn;
  const Vec q = ref_dense(x, R, H, w.Wq, w.bq, H), k = ref_dense(x, R, H, w.Wk, w.bk, H), v = ref_dense(x, R, H, w.Wv, w.bv, H);
  const Vec ctx = ref_attn_bidir(q, k, v, lens, c.B, c.T, c.nh, c.D);
  Vec r1 = ref_dense(ctx, R, H, w.Wo, w.bo, H);
  for (size_t i = 0; i < r1.size(); ++i) r1[i] += x[i];
  const Vec ao = ref_layernorm(r1, to_d(w.g1), to_d(w.be1), R, H, c.eps);
  Vec h = ref_dense(ao, R, H, w.W1, w.bi, F);
  for (double& e : h) e = ref_gelu(e);
  Vec r2 = ref_dense(h, R, F, w.W2, w.bo2, H);
  for (size_t i = 0; i < r2.size(); ++i) r2[i] += ao[i];
  return ref_layernorm(r2, to_d(w.g2), to_d(w.be2), R, H, c.eps);
}

// The same layer as a graph. Weights are Params (frozen) or Inputs, listed in `weights` with their values.
struct BertGraph {
  Graph g;
  int x = -1, lens = -1, out = -1;
  std::vector<std::pair<int, const Tensor*>> weights;
};
inline BertGraph build_bert_layer(const BertCfg& c, const BertW& w, bool as_params) {
  BertGraph bg;
  Graph& g = bg.g;
  const int64_t H = c.hid();
  bg.x = g.input({c.rows(), H}, "x");
  bg.lens = g.input({c.B}, "lens");
  auto weight = [&](const Tensor& t, const char* name) {
    const int id = as_params ? g.param(t.shape(), name, false) : g.input(t.shape(), name);
    bg.weights.emplace_back(id, &t);
    return id;
  };
  auto dense = [&](int x, const Tensor& W, const Tensor& b, const char* nw, const char* nb) {  // x W^T + b
    return g.add_bias(g.matmul(x, weight(W, nw), false, true), weight(b, nb));
  };
  const int q = dense(bg.x, w.Wq, w.bq, "Wq", "bq"), k = dense(bg.x, w.Wk, w.bk, "Wk", "bk"), v = dense(bg.x, w.Wv, w.bv, "Wv", "bv");
  const int ctx = g.attn_bidir(q, k, v, bg.lens, c.T, c.nh, c.D);
  const int g1 = weight(w.g1, "g1"), be1 = weight(w.be1, "be1");
  const int attn_out = g.layer_norm(g.add(dense(ctx, w.Wo, w.bo, "Wo", "bo"), bg.x), g1, be1, c.eps);
  const int h = g.gelu(dense(attn_out, w.W1, w.bi, "W1", "bi"));
  const int g2 = weight(w.g2, "g2"), be2 = weight(w.be2, "be2");
  bg.out = g.layer_norm(g.add(dense(h, w.W2, w.bo2, "W2", "bo2"), attn_out), g2, be2, c.eps);
  return bg;
}

}  // namespace aic::test::enc
