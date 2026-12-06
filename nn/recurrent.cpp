#include "nn/recurrent.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "nn/recurrent_fused.h"

namespace aic::nn {

namespace {

[[noreturn]] void fail(const std::string& m) { throw std::runtime_error("rnn: " + m); }

std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

std::string suffix(int layer, bool reverse) { return "_l" + std::to_string(layer) + (reverse ? "_reverse" : ""); }

struct DirParams {
  int w_ih = -1, w_hh = -1, b_ih = -1, b_hh = -1;
};

// One time step of the unrolled recurrence. `h` / `c` are the previous states ([B,H] nodes, -1 = zeros).
struct State { int h = -1, c = -1; };

int slice_cols(Graph& g, int x, int64_t at, int64_t len) { return g.slice(x, 1, at, len); }

// gates [B,4H] (input + recurrent part already summed) -> new (h, c)
State lstm_cell(Graph& g, int gates, int c_prev, int H) {
  const int sg = g.sigmoid(gates), tg = g.tanh(gates);
  const int i = slice_cols(g, sg, 0, H), f = slice_cols(g, sg, H, H), o = slice_cols(g, sg, 3 * H, H), gg = slice_cols(g, tg, 2 * H, H);
  const int ig = g.mul(i, gg);
  const int c = c_prev < 0 ? ig : g.add(g.mul(f, c_prev), ig);
  return {g.mul(o, g.tanh(c)), c};
}

// xp [B,3H] = x W_ih^T + b_ih; hp [B,3H] = h W_hh^T + b_hh (-1: all zero: no bias and no state)  ->  new h
int gru_cell(Graph& g, int xp, int hp, int h_prev, int H) {
  const int xrz = slice_cols(g, xp, 0, 2 * H), xn = slice_cols(g, xp, 2 * H, H);
  const int rz = g.sigmoid(hp < 0 ? xrz : g.add(xrz, slice_cols(g, hp, 0, 2 * H)));
  const int r = slice_cols(g, rz, 0, H), z = slice_cols(g, rz, H, H);
  const int n = g.tanh(hp < 0 ? xn : g.add(xn, g.mul(r, slice_cols(g, hp, 2 * H, H))));
  // h' = (1-z) n + z h = n + z (h - n)
  if (h_prev < 0) return g.sub(n, g.mul(z, n));
  return g.add(n, g.mul(z, g.sub(h_prev, n)));
}

// Selects row block t of a time-major [T*B, F] tensor.
int step_rows(Graph& g, int x_tm, int t, int B) { return g.slice(x_tm, 0, static_cast<int64_t>(t) * B, B); }

// state' = state + m (new - state); m [B,1] is 1 for a real step. A missing previous state is zero, so the result is m * new.
int masked_update(Graph& g, int prev, int fresh, int m) {
  if (prev < 0) return g.bmul(m, fresh);
  return g.add(prev, g.bmul(m, g.sub(fresh, prev)));
}

struct DirResult {
  std::vector<int> y;  // per time step [B,H], index = t
  int h = -1, c = -1;  // final states
};

// Runs one direction of one layer over the time-major input x_tm [T*B, I].
DirResult run_direction(Graph& g, const RnnConfig& cfg, const DirParams& p, int x_tm, int mask_tm, int h0, int c0, bool reverse) {
  const int T = cfg.seq, B = cfg.batch, H = cfg.hidden_size;
  const bool lstm = cfg.kind == RnnKind::Lstm;
  int xp = g.matmul(x_tm, p.w_ih, false, true);  // [T*B, G*H]: the input projection of every step in one GEMM
  if (cfg.bias) xp = g.add_bias(xp, lstm ? g.add(p.b_ih, p.b_hh) : p.b_ih);
  DirResult r;
  r.y.assign(static_cast<size_t>(T), -1);
  State s{h0, c0};
  for (int k = 0; k < T; ++k) {
    const int t = reverse ? T - 1 - k : k;
    const int xt = step_rows(g, xp, t, B);
    int h_new, c_new = -1;
    if (lstm) {
      const int gates = s.h < 0 ? xt : g.add(xt, g.matmul(s.h, p.w_hh, false, true));
      State n = lstm_cell(g, gates, s.c, H);
      h_new = n.h;
      c_new = n.c;
    } else {
      int hp = -1;
      if (s.h < 0) {  // h = 0: the recurrent part is just the bias (or nothing)
        if (cfg.bias) hp = g.expand(p.b_hh, {B, 3 * H});
      } else {
        hp = g.matmul(s.h, p.w_hh, false, true);
        if (cfg.bias) hp = g.add_bias(hp, p.b_hh);
      }
      h_new = gru_cell(g, xt, hp, s.h, H);
    }
    if (mask_tm >= 0) {
      const int m = step_rows(g, mask_tm, t, B);  // [B,1]
      const int h_keep = masked_update(g, s.h, h_new, m);
      r.y[static_cast<size_t>(t)] = s.h < 0 ? h_keep : g.bmul(m, h_new);  // padded steps output 0
      s.h = h_keep;
      if (lstm) s.c = masked_update(g, s.c, c_new, m);
    } else {
      r.y[static_cast<size_t>(t)] = h_new;
      s.h = h_new;
      if (lstm) s.c = c_new;
    }
  }
  r.h = s.h;
  r.c = s.c;
  return r;
}

}  // namespace

std::vector<std::pair<std::string, std::vector<int64_t>>> rnn_param_specs(const RnnConfig& cfg) {
  std::vector<std::pair<std::string, std::vector<int64_t>>> out;
  const int64_t G = cfg.gates(), H = cfg.hidden_size;
  for (int l = 0; l < cfg.num_layers; ++l) {
    const int64_t in = l == 0 ? cfg.input_size : H * cfg.directions();
    for (int d = 0; d < cfg.directions(); ++d) {
      const std::string sfx = suffix(l, d == 1);
      out.push_back({cfg.prefix + "weight_ih" + sfx, {G * H, in}});
      out.push_back({cfg.prefix + "weight_hh" + sfx, {G * H, H}});
      if (cfg.bias) {
        out.push_back({cfg.prefix + "bias_ih" + sfx, {G * H}});
        out.push_back({cfg.prefix + "bias_hh" + sfx, {G * H}});
      }
    }
  }
  return out;
}

Tensor rnn_init_param(const std::vector<int64_t>& shape, int hidden_size, uint64_t seed) {
  Tensor t(shape);
  uint64_t s = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  const float k = 1.0f / std::sqrt(static_cast<float>(std::max(hidden_size, 1)));
  for (size_t i = 0; i < t.numel(); ++i) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;  // xorshift64
    const double u = static_cast<double>((s >> 11) & ((1ull << 53) - 1)) / static_cast<double>(1ull << 53);
    t[i] = static_cast<float>((2.0 * u - 1.0) * k);
  }
  return t;
}

void fill_length_mask(float* mask, const std::vector<int>& lens, int T) {
  for (size_t b = 0; b < lens.size(); ++b) {
    const int len = std::min(std::max(lens[b], 0), T);
    for (int t = 0; t < T; ++t) mask[b * static_cast<size_t>(T) + static_cast<size_t>(t)] = t < len ? 1.0f : 0.0f;
  }
}

RnnOutput build_rnn(Graph& g, const RnnConfig& cfg, const RnnInput& in) {
  if (cfg.input_size < 1 || cfg.hidden_size < 1 || cfg.num_layers < 1 || cfg.batch < 1 || cfg.seq < 1)
    fail("input_size, hidden_size, num_layers, batch and seq must all be >= 1");
  const int B = cfg.batch, T = cfg.seq, H = cfg.hidden_size, D = cfg.directions(), L = cfg.num_layers;
  const auto need_node = [&](int id, const char* what) {
    if (id < 0 || static_cast<size_t>(id) >= g.size()) fail(std::string(what) + " is not a node of this graph");
    return g.node(id).shape;
  };
  const auto sx = need_node(in.x, "x");
  if (sx != std::vector<int64_t>{B, T, cfg.input_size}) fail("x must be [batch, seq, input_size] = " + shape_str({B, T, cfg.input_size}) + ", got " + shape_str(sx));
  if (in.mask >= 0 && need_node(in.mask, "mask") != std::vector<int64_t>{B, T}) fail("mask must be [batch, seq] = " + shape_str({B, T}) + ", got " + shape_str(g.node(in.mask).shape));
  const std::vector<int64_t> want_state{static_cast<int64_t>(L) * D, B, H};
  if (in.h0 >= 0 && need_node(in.h0, "h0") != want_state) fail("h0 must be " + shape_str(want_state) + ", got " + shape_str(g.node(in.h0).shape));
  if (in.c0 >= 0) {
    if (cfg.kind != RnnKind::Lstm) fail("c0 only exists for LSTM");
    if (need_node(in.c0, "c0") != want_state) fail("c0 must be " + shape_str(want_state) + ", got " + shape_str(g.node(in.c0).shape));
  }

  RnnOutput out;
  std::vector<DirParams> dp(static_cast<size_t>(L) * static_cast<size_t>(D));
  for (const auto& [name, shape] : rnn_param_specs(cfg)) out.params[name] = g.param(shape, name, cfg.trainable);
  for (int l = 0; l < L; ++l)
    for (int d = 0; d < D; ++d) {
      DirParams& p = dp[static_cast<size_t>(l * D + d)];
      const std::string sfx = suffix(l, d == 1);
      p.w_ih = out.params.at(cfg.prefix + "weight_ih" + sfx);
      p.w_hh = out.params.at(cfg.prefix + "weight_hh" + sfx);
      if (cfg.bias) { p.b_ih = out.params.at(cfg.prefix + "bias_ih" + sfx); p.b_hh = out.params.at(cfg.prefix + "bias_hh" + sfx); }
    }

  // time-major views: [T*B, I] input, [T*B, 1] mask
  int layer_in = g.reshape(g.permute(in.x, {1, 0, 2}), {static_cast<int64_t>(T) * B, cfg.input_size});
  int mask_tm = -1;
  if (in.mask >= 0) mask_tm = g.reshape(g.permute(in.mask, {1, 0}), {static_cast<int64_t>(T) * B, 1});
  const auto init_state = [&](int whole, int idx) -> int {
    if (whole < 0) return -1;
    return g.reshape(g.slice(whole, 0, idx, 1), {B, H});
  };

  std::vector<int> h_fin, c_fin;
  for (int l = 0; l < L; ++l) {
    std::vector<int> dir_out;  // per direction [T*B, H]
    for (int d = 0; d < D; ++d) {
      const DirParams& p = dp[static_cast<size_t>(l * D + d)];
      const int h0 = init_state(in.h0, l * D + d), c0 = init_state(in.c0, l * D + d);
      int y_tm, hf, cf = -1;
      if (cfg.fused) {
        const FusedDir fr = run_fused_direction(g, cfg, p.w_ih, p.w_hh, p.b_ih, p.b_hh, layer_in, mask_tm, h0, c0, d == 1);
        y_tm = fr.y_tm; hf = fr.h; cf = fr.c;
      } else {
        const DirResult r = run_direction(g, cfg, p, layer_in, mask_tm, h0, c0, d == 1);
        y_tm = r.y.size() == 1 ? r.y[0] : g.concat(r.y, 0);
        hf = r.h; cf = r.c;
      }
      dir_out.push_back(y_tm);
      h_fin.push_back(g.reshape(hf, {1, B, H}));
      if (cfg.kind == RnnKind::Lstm) c_fin.push_back(g.reshape(cf, {1, B, H}));
    }
    layer_in = D == 1 ? dir_out[0] : g.concat(dir_out, 1);  // [T*B, D*H]
  }
  const int y_tm3 = g.reshape(layer_in, {T, B, static_cast<int64_t>(D) * H});
  out.y = g.permute(y_tm3, {1, 0, 2});
  out.h_n = h_fin.size() == 1 ? h_fin[0] : g.concat(h_fin, 0);
  if (cfg.kind == RnnKind::Lstm) out.c_n = c_fin.size() == 1 ? c_fin[0] : g.concat(c_fin, 0);
  return out;
}

}  // namespace aic::nn
