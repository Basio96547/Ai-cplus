#pragma once
// LSTM and GRU layers with torch.nn.LSTM / torch.nn.GRU semantics (batch_first=True), built into the static Graph.
//
// Two implementations of the same layer, selected by RnnConfig::fused:
//   unrolled (default)  every time step is a handful of existing nodes (matmul, slice, sigmoid / tanh, mul, add). It is the
//                       readable reference of the semantics and needs no new kernels, but a 2-layer BiLSTM over T = 100
//                       steps (256 units, B = 16) is 15 214 nodes with backward, 835 ms to compile and a 127 MB planned arena; at T = 200
//                       30 414 nodes and 4.5 s (128 units). The fused graph of the same layers has 110 nodes (tests/test_recurrent.cpp
//                       prints both).
//   fused               one RnnSeq node per layer and direction (core/graph_rnn.h; CPU + OpenCL, with backward).
//                       The recurrence runs inside one kernel, the weight gradients are ordinary matmuls.
// Both read and write the same parameters and give the same numbers (tests/test_recurrent.cpp compares them with PyTorch
// and with each other).
//
// Semantics (exactly torch's):
//   LSTM gate order i,f,g,o:  i = s(W_ii x + b_ii + W_hi h + b_hi) ...  c' = f*c + i*g,  h' = o*tanh(c')
//   GRU  gate order r,z,n:    r = s(W_ir x + b_ir + W_hr h + b_hr),  z likewise,  n = tanh(W_in x + b_in + r*(W_hn h + b_hn)),
//                             h' = (1-z)*n + z*h          (the hidden bias b_hn sits INSIDE the r product)
//   Two bias vectors per layer and direction (bias_ih, bias_hh), summed for LSTM, kept apart for GRU's n gate.
//   Bidirectional: the reverse direction runs over time t = T-1 .. 0 and its outputs are concatenated after the forward ones
//   ([..., 0:H] forward, [..., H:2H] reverse). Layer k > 0 reads the concatenated outputs of layer k-1.
//   Initial states are optional Inputs [num_layers*D, B, H] (index = layer*D + direction); absent = zeros.
//   Parameter names are torch's state_dict names: weight_ih_l{k}[_reverse] [G*H, in], weight_hh_l{k}[_reverse] [G*H, H],
//   bias_ih_l{k}[_reverse] [G*H], bias_hh_l{k}[_reverse] [G*H], with G = 4 (LSTM) or 3 (GRU), optionally behind cfg.prefix.
//
// Variable lengths: pass `mask` [B,T] (1 for t < len_b, else 0; fill_length_mask builds it). A padded step neither updates
// the state nor produces output: the outputs there are exactly 0 (what pad_packed_sequence returns) and h_n / c_n are the
// states after the last valid step of each sequence; the reverse direction starts at t = len_b - 1 from the initial state.
// Out of scope (documented, not silently wrong): proj_size (LSTM with projections), dropout between layers, non-batch-first
// layouts (permute the input), and packed sequences as such (use the mask).
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/graph.h"
#include "core/tensor.h"

namespace aic::nn {

enum class RnnKind { Lstm, Gru };

struct RnnConfig {
  RnnKind kind = RnnKind::Lstm;
  int input_size = 0, hidden_size = 0, num_layers = 1;
  bool bidirectional = false;
  bool bias = true;          // torch's bias=True: bias_ih / bias_hh exist
  int batch = 1, seq = 1;    // the graph is static
  bool trainable = true;     // false: all parameters are frozen (non-trainable params)
  bool fused = false;        // one fused node per layer and direction instead of ~15 nodes per time step
  std::string prefix;        // prepended to every parameter name, e.g. "rnn."
  int gates() const { return kind == RnnKind::Lstm ? 4 : 3; }
  int directions() const { return bidirectional ? 2 : 1; }
};

struct RnnInput {
  int x = -1;       // [B,T,input_size]
  int mask = -1;    // optional [B,T] Input of 0/1 (see fill_length_mask); -1 = every sequence has length T
  int h0 = -1;      // optional [num_layers*D, B, H] (Input or Param)
  int c0 = -1;      // optional, LSTM only
};

struct RnnOutput {
  int y = -1;       // [B,T,D*H]
  int h_n = -1;     // [num_layers*D, B, H]
  int c_n = -1;     // LSTM: [num_layers*D, B, H]; GRU: -1
  std::map<std::string, int> params;  // parameter nodes by name
};

// Throws std::runtime_error for impossible configurations or inputs of the wrong shape.
RnnOutput build_rnn(Graph& g, const RnnConfig& cfg, const RnnInput& in);

// The (name, shape) of every parameter build_rnn creates, in torch's registration order (layer by layer, forward then reverse,
// weight_ih, weight_hh, bias_ih, bias_hh). Use it to size checkpoints and to initialise.
std::vector<std::pair<std::string, std::vector<int64_t>>> rnn_param_specs(const RnnConfig& cfg);

// torch's default initialisation: every weight and bias ~ U(-1/sqrt(H), 1/sqrt(H)), deterministic for a seed.
Tensor rnn_init_param(const std::vector<int64_t>& shape, int hidden_size, uint64_t seed);

// mask[b*T + t] = t < lens[b] (lens are clamped to [0,T]).
void fill_length_mask(float* mask, const std::vector<int>& lens, int T);

}  // namespace aic::nn
