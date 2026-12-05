#pragma once
// CPU reference kernels of the convolution family (see core/conv_geom.h for the geometry and the op set).
// Direct "shift and add" loops: every output element is a fixed-order sum, so results are deterministic. They are
// deliberately independent of the GPU algorithm (implicit GEMM, split-K) and serve as its oracle. The reductions
// that run over many terms (dw, db) accumulate in double.
#include "core/conv_geom.h"

namespace aic::cpu::k {

// y[n,f,oy,ox] = b[f] + sum_{c,ky,kx} x[...] * w[f,c,ky,kx]; `bias` may be null.
void conv_fwd(const float* x, const float* w, const float* bias, float* y, const ConvGeom& d);
// dx[n,c,iy,ix] = init[c] + sum_{f,ky,kx} dy[n,f,oy,ox] * w[f,c,ky,kx] over the (oy,ox) that read (iy,ix).
// `init` (may be null) is a per-input-channel start value: conv_transpose2d passes its bias here.
void conv_gx(const float* w, const float* dy, float* dx, const float* init, const ConvGeom& d);
void conv_gw(const float* x, const float* dy, float* dw, const ConvGeom& d);
// db[f] = sum over batch and pixels of dy[n,f,:]
void conv_gb(const float* dy, float* db, int64_t N, int64_t F, int64_t P);

// Runs one node of the family. `in` holds one pointer per node input (same order as Node::in).
void conv_run_node(const Graph& g, int id, const float* const* in, float* out);

}  // namespace aic::cpu::k
