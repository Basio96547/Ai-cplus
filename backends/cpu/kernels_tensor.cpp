#include "backends/cpu/kernels_tensor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "core/tensor.h"
#include "core/tensor_ops.h"

namespace aic::cpu::k {
namespace {

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
// PyTorch semantics: above the threshold softplus is the identity (and exp would overflow).
inline float softplusf(float x, float beta, float thr) { return x * beta > thr ? x : std::log1p(std::exp(x * beta)) / beta; }
constexpr float kGeluK = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluA = 0.044715f;
constexpr float kQuick = 1.702f;

template <class F>
void binary_loop(const TnBinPlan& p, const float* a, const float* b, float* y, F op) {
  int64_t o = 0;
  for (int64_t c0 = 0; c0 < p.d[0]; ++c0)
    for (int64_t c1 = 0; c1 < p.d[1]; ++c1)
      for (int64_t c2 = 0; c2 < p.d[2]; ++c2)
        for (int64_t c3 = 0; c3 < p.d[3]; ++c3) {
          const int64_t ba = c0 * p.sa[0] + c1 * p.sa[1] + c2 * p.sa[2] + c3 * p.sa[3];
          const int64_t bb = c0 * p.sb[0] + c1 * p.sb[1] + c2 * p.sb[2] + c3 * p.sb[3];
          for (int64_t c4 = 0; c4 < p.d[4]; ++c4) y[o++] = op(a[ba + c4 * p.sa[4]], b[bb + c4 * p.sb[4]]);
        }
}

void gather(const TnGatherPlan& p, const float* x, float* y) {
  int64_t o = 0;
  for (int64_t c0 = 0; c0 < p.d[0]; ++c0)
    for (int64_t c1 = 0; c1 < p.d[1]; ++c1)
      for (int64_t c2 = 0; c2 < p.d[2]; ++c2)
        for (int64_t c3 = 0; c3 < p.d[3]; ++c3) {
          const int64_t b = p.base + c0 * p.s[0] + c1 * p.s[1] + c2 * p.s[2] + c3 * p.s[3];
          for (int64_t c4 = 0; c4 < p.d[4]; ++c4) y[o++] = x[b + c4 * p.s[4]] * p.scale;
        }
}

// Offset (in the input) of the r-th element of one reduction group, r counted row-major over the reduced axes.
inline int64_t reduced_offset(const TnReducePlan& p, int64_t r) {
  int64_t off = 0;
  for (int k = kTnRank - 1; k >= 0; --k) { off += (r % p.rd[static_cast<size_t>(k)]) * p.rs[static_cast<size_t>(k)]; r /= p.rd[static_cast<size_t>(k)]; }
  return off;
}

// Calls f(o, kept_offset) for every output element o (row-major over the kept axes).
template <class F>
void for_each_group(const TnReducePlan& p, F f) {
  int64_t o = 0;
  for (int64_t c0 = 0; c0 < p.kd[0]; ++c0)
    for (int64_t c1 = 0; c1 < p.kd[1]; ++c1)
      for (int64_t c2 = 0; c2 < p.kd[2]; ++c2)
        for (int64_t c3 = 0; c3 < p.kd[3]; ++c3)
          for (int64_t c4 = 0; c4 < p.kd[4]; ++c4, ++o)
            f(o, c0 * p.ks[0] + c1 * p.ks[1] + c2 * p.ks[2] + c3 * p.ks[3] + c4 * p.ks[4]);
}

void reduce(const TnReducePlan& p, TnRed mode, float scale, const float* x, float* y) {
  for_each_group(p, [&](int64_t o, int64_t kb) {
    double acc = 0.0;
    float best = 0.0f;
    int64_t best_r = 0, r = 0;
    for (int64_t r0 = 0; r0 < p.rd[0]; ++r0)
      for (int64_t r1 = 0; r1 < p.rd[1]; ++r1)
        for (int64_t r2 = 0; r2 < p.rd[2]; ++r2)
          for (int64_t r3 = 0; r3 < p.rd[3]; ++r3)
            for (int64_t r4 = 0; r4 < p.rd[4]; ++r4, ++r) {
              const float v = x[kb + r0 * p.rs[0] + r1 * p.rs[1] + r2 * p.rs[2] + r3 * p.rs[3] + r4 * p.rs[4]];
              if (mode == TnRed::Sum || mode == TnRed::Mean) acc += v;
              else if (r == 0 || v > best) { best = v; best_r = r; }  // strict '>' keeps the first of equal maxima
            }
    y[o] = mode == TnRed::ArgMax ? static_cast<float>(best_r) : mode == TnRed::Max ? best : static_cast<float>(acc) * scale;
  });
}

void reduce_max_grad(const TnReducePlan& p, const float* idx, const float* dy, float* dx, int64_t n) {
  std::memset(dx, 0, sizeof(float) * static_cast<size_t>(n));
  for_each_group(p, [&](int64_t o, int64_t kb) { dx[kb + reduced_offset(p, static_cast<int64_t>(idx[o]))] = dy[o]; });
}

void pad_const(const TnPadPlan& p, float value, const float* x, float* y) {
  int64_t o = 0;
  for (int64_t c0 = 0; c0 < p.od[0]; ++c0)
    for (int64_t c1 = 0; c1 < p.od[1]; ++c1)
      for (int64_t c2 = 0; c2 < p.od[2]; ++c2)
        for (int64_t c3 = 0; c3 < p.od[3]; ++c3)
          for (int64_t c4 = 0; c4 < p.od[4]; ++c4, ++o) {
            const int64_t q[kTnRank] = {c0 - p.lo[0], c1 - p.lo[1], c2 - p.lo[2], c3 - p.lo[3], c4 - p.lo[4]};
            bool inside = true;
            int64_t src = 0;
            for (size_t k = 0; k < kTnRank; ++k) {
              inside = inside && q[k] >= 0 && q[k] < p.id[k];
              src = src * p.id[k] + q[k];
            }
            y[o] = inside ? x[src] : value;
          }
}

void softmax_rows(const float* x, float* y, int64_t rows, int64_t cols, bool log_form) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* yr = y + r * cols;
    float mx = xr[0];
    for (int64_t c = 1; c < cols; ++c) mx = std::max(mx, xr[c]);
    double sum = 0.0;
    for (int64_t c = 0; c < cols; ++c) sum += std::exp(static_cast<double>(xr[c]) - mx);
    if (log_form) { const double lse = std::log(sum); for (int64_t c = 0; c < cols; ++c) yr[c] = static_cast<float>(static_cast<double>(xr[c]) - mx - lse); }
    else for (int64_t c = 0; c < cols; ++c) yr[c] = static_cast<float>(std::exp(static_cast<double>(xr[c]) - mx) / sum);
  }
}

// softmax: dx = y (dy - sum(dy y));  log_softmax: dx = dy - exp(y) sum(dy)
void softmax_rows_grad(const float* y, const float* dy, float* dx, int64_t rows, int64_t cols, bool log_form) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* yr = y + r * cols; const float* gr = dy + r * cols; float* dr = dx + r * cols;
    double s = 0.0;
    for (int64_t c = 0; c < cols; ++c) s += log_form ? static_cast<double>(gr[c]) : static_cast<double>(gr[c]) * yr[c];
    for (int64_t c = 0; c < cols; ++c)
      dr[c] = log_form ? static_cast<float>(gr[c] - std::exp(static_cast<double>(yr[c])) * s) : static_cast<float>(yr[c] * (gr[c] - s));
  }
}

void cumsum(const TnAxis& a, bool reverse, const float* x, float* y) {
  for (int64_t o = 0; o < a.outer; ++o)
    for (int64_t in = 0; in < a.inner; ++in) {
      double acc = 0.0;
      for (int64_t i = 0; i < a.len; ++i) {
        const int64_t k = reverse ? a.len - 1 - i : i;
        const int64_t at = (o * a.len + k) * a.inner + in;
        acc += x[at];
        y[at] = static_cast<float>(acc);
      }
    }
}

void roll(const TnAxis& a, int64_t shift, const float* x, float* y) {
  for (int64_t o = 0; o < a.outer; ++o)
    for (int64_t i = 0; i < a.len; ++i)
      std::memcpy(y + (o * a.len + i) * a.inner, x + (o * a.len + (i - shift + a.len) % a.len) * a.inner, sizeof(float) * static_cast<size_t>(a.inner));
}

}  // namespace

float tn_act_forward(int kind, float x, float p0, float p1) {
  switch (static_cast<TnAct>(kind)) {
    case TnAct::Sigmoid: return sigmoidf(x);
    case TnAct::Hardsigmoid: return std::min(std::max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    case TnAct::Hardswish: return x * std::min(std::max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    case TnAct::Relu6: return std::min(std::max(x, 0.0f), 6.0f);
    case TnAct::LeakyRelu: return x > 0.0f ? x : p0 * x;
    // 0.5 (1 + tanh(u)) = sigmoid(2u): the same function without the cancellation of 1 + tanh(u) for negative u
    case TnAct::GeluTanh: return x * sigmoidf(2.0f * kGeluK * (x + kGeluA * x * x * x));
    case TnAct::QuickGelu: return x * sigmoidf(kQuick * x);
    case TnAct::Softplus: return softplusf(x, p0, p1);
    case TnAct::Elu: return x > 0.0f ? x : p0 * std::expm1(x);
    case TnAct::Mish: return x * std::tanh(softplusf(x, 1.0f, 20.0f));
    case TnAct::Exp: return std::exp(x);
    case TnAct::Log: return std::log(x);
    case TnAct::Sqrt: return std::sqrt(x);
    case TnAct::Rsqrt: return 1.0f / std::sqrt(x);
    case TnAct::Neg: return -x;
    case TnAct::Abs: return std::fabs(x);
    case TnAct::Square: return x * x;
    case TnAct::Pow: return std::pow(x, p0);
    case TnAct::Clamp: return std::min(std::max(x, p0), p1);
    case TnAct::Count: break;
  }
  throw std::logic_error("tensor ops: unknown activation kind");
}

// `s` is x, or the output y for the kinds that act_grad_reads_output() lists.
float tn_act_backward(int kind, float s, float g, float p0, float p1) {
  switch (static_cast<TnAct>(kind)) {
    case TnAct::Sigmoid: return g * s * (1.0f - s);
    case TnAct::Hardsigmoid: return (s > -3.0f && s < 3.0f) ? g / 6.0f : 0.0f;
    // Kink conventions follow the PyTorch build the goldens come from: the gradient is 0 at x = -3, 1*g at x = 3 (hardswish)
    // and 0 at both bounds (clamp, relu6, hardsigmoid).
    case TnAct::Hardswish: return s <= -3.0f ? 0.0f : (s < 3.0f ? g * (s / 3.0f + 0.5f) : g);
    case TnAct::Relu6: return (s > 0.0f && s < 6.0f) ? g : 0.0f;
    case TnAct::LeakyRelu: return s > 0.0f ? g : g * p0;
    case TnAct::GeluTanh: {  // y = x q, q = sigmoid(2u):  dy/dx = q + x * 2 q (1 - q) * u',  u' = k (1 + 3 a x^2)
      const float q = sigmoidf(2.0f * kGeluK * (s + kGeluA * s * s * s));
      return g * (q + s * 2.0f * q * (1.0f - q) * kGeluK * (1.0f + 3.0f * kGeluA * s * s));
    }
    case TnAct::QuickGelu: { const float q = sigmoidf(kQuick * s); return g * (q + kQuick * s * q * (1.0f - q)); }
    case TnAct::Softplus: return s * p0 > p1 ? g : g * sigmoidf(s * p0);
    case TnAct::Elu: return s > 0.0f ? g : g * p0 * std::exp(s);
    case TnAct::Mish: { const float t = std::tanh(softplusf(s, 1.0f, 20.0f)); return g * (t + s * sigmoidf(s) * (1.0f - t * t)); }
    case TnAct::Exp: return g * s;
    case TnAct::Log: return g / s;
    case TnAct::Sqrt: return g / (2.0f * s);
    case TnAct::Rsqrt: return -0.5f * g * s * s * s;
    case TnAct::Neg: return -g;
    case TnAct::Abs: return s > 0.0f ? g : (s < 0.0f ? -g : 0.0f);
    case TnAct::Square: return 2.0f * s * g;
    case TnAct::Pow: return p0 == 0.0f ? 0.0f : g * p0 * std::pow(s, p0 - 1.0f);
    case TnAct::Clamp: return (s > p0 && s < p1) ? g : 0.0f;
    case TnAct::Count: break;
  }
  throw std::logic_error("tensor ops: unknown activation kind");
}

void run_tensor_op(const Graph& g, const Node& n, const float* const* in, float* out) {
  const int64_t cnt = numel_of(n.shape);
  auto shape_of = [&](size_t i) -> const std::vector<int64_t>& { return g.node(n.in[i]).shape; };
  switch (n.op) {
    case Op::Act: {
      const int kind = n.attr[0]; const float p0 = act_p0(n), p1 = act_p1(n);
      for (int64_t i = 0; i < cnt; ++i) out[i] = tn_act_forward(kind, in[0][i], p0, p1);
      break;
    }
    case Op::ActGrad: {
      const int kind = n.attr[0]; const float p0 = act_p0(n), p1 = act_p1(n);
      for (int64_t i = 0; i < cnt; ++i) out[i] = tn_act_backward(kind, in[0][i], in[1][i], p0, p1);
      break;
    }
    case Op::BBin: {
      const TnBinPlan p = tn_plan_binary(shape_of(0), shape_of(1), n.shape);
      switch (static_cast<TnBin>(n.attr[0])) {
        case TnBin::Add: binary_loop(p, in[0], in[1], out, [](float a, float b) { return a + b; }); break;
        case TnBin::Sub: binary_loop(p, in[0], in[1], out, [](float a, float b) { return a - b; }); break;
        case TnBin::Mul: binary_loop(p, in[0], in[1], out, [](float a, float b) { return a * b; }); break;
        case TnBin::Div: binary_loop(p, in[0], in[1], out, [](float a, float b) { return a / b; }); break;
      }
      break;
    }
    case Op::Reduce: reduce(tn_plan_reduce(shape_of(0), n.attr[0]), static_cast<TnRed>(n.attr[1]), n.fattr, in[0], out); break;
    case Op::ReduceMaxGrad: reduce_max_grad(tn_plan_reduce(n.shape, n.attr[0]), in[0], in[1], out, cnt); break;
    case Op::Expand: case Op::Permute: case Op::Slice: case Op::Flip: gather(tn_plan_gather(g, n), in[0], out); break;
    case Op::SoftmaxLast: softmax_rows(in[0], out, cnt / n.shape.back(), n.shape.back(), n.attr[0] != 0); break;
    case Op::SoftmaxLastGrad: softmax_rows_grad(in[0], in[1], out, cnt / n.shape.back(), n.shape.back(), n.attr[0] != 0); break;
    case Op::Concat: {
      const TnAxis ou = tn_axis_split(n.shape, n.attr[0]);
      int64_t at = 0;
      for (size_t i = 0; i < n.in.size(); ++i) {
        const TnAxis a = tn_axis_split(shape_of(i), n.attr[0]);
        for (int64_t o = 0; o < ou.outer; ++o)
          std::memcpy(out + (o * ou.len + at) * ou.inner, in[i] + o * a.len * a.inner, sizeof(float) * static_cast<size_t>(a.len * a.inner));
        at += a.len;
      }
      break;
    }
    case Op::PadConst: pad_const(tn_plan_pad(n, shape_of(0)), n.fattr, in[0], out); break;
    case Op::Roll: roll(tn_axis_split(n.shape, n.attr[0]), n.attr[1], in[0], out); break;
    case Op::CumSum: cumsum(tn_axis_split(n.shape, n.attr[0]), n.attr[1] != 0, in[0], out); break;
    default: throw std::logic_error("run_tensor_op: not a tensor op");
  }
}

}  // namespace aic::cpu::k
