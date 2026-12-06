#pragma once
// Fused (sequence-level) direction of an LSTM / GRU layer: internal helper of nn/recurrent.cpp.
#include "nn/recurrent.h"

namespace aic::nn {

struct FusedDir {
  int y_tm = -1;      // [T*B, H] outputs in time-major order (padded steps are 0)
  int h = -1, c = -1; // final states [B,H] (c = -1 for GRU)
};

FusedDir run_fused_direction(Graph& g, const RnnConfig& cfg, int w_ih, int w_hh, int b_ih, int b_hh, int x_tm, int mask_tm,
                             int h0, int c0, bool reverse);

}  // namespace aic::nn
