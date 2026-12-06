#pragma once
// "xattn" op family: scaled dot-product attention between a query sequence and a key/value sequence of a DIFFERENT
// length (cross-attention of encoder-decoder models: Whisper, T5, Marian), with an optional key padding mask and an
// optional causal mask for self-attention. Same math as torch.nn.functional.scaled_dot_product_attention (per head,
// scale = 1/sqrt(D) unless the builder is given another one), forward and backward, on the CPU and OpenCL executors.
//
// IR ops (builder: Graph::xattn in core/graph.h; shape rules: core/graph_xattn.cpp; backward: compiler/autodiff_xattn.cpp):
//   XAttn         (q[B*Tq, H*D], k[B*Tk, H*D], v[B*Tk, H*D] [, lens[B]]) -> [B*Tq, H*D]
//                 head h of row (b, i) uses columns h*D .. h*D+D-1. The keys a query row may use are j < limit(b, i):
//                 limit = nv = clamp(round(lens[b]), 0, Tk)  (Tk without lens), and with the causal flag min(nv, i+1).
//                 A row without any key gives zeros (and zero gradients), never NaN.
//   XAttnLse      (q, k [, lens]) -> [B*Tq*H]            log-sum-exp of every score row (0 for a row without keys)
//   XAttnRowDot   (dO, O) -> [B*Tq*H]                    sum_d dO*O (the softmax backward needs it)
//   XAttnGradQ    (q, k, v, lse, dO, rd [, lens]) -> dq
//   XAttnGradK    (q, k, v, lse, dO, rd [, lens]) -> dk
//   XAttnGradV    (q, k, lse, dO [, lens]) -> dv
// Attributes (all ops): attr[0]=B, attr[1]=Tq, attr[2]=Tk, attr[3]=H, attr[4]=D, attr[5]=flags (kXAttnCausal | kXAttnLens);
// fattr = the score scale. lens is always the LAST input when the flag is set. lens (float counts) gets no gradient.
//
// For KV-cache decoding of the decoder self-attention use AttnDecode (core/graph.h); cross-attention in a decode step is
// this op with Tq = 1 and Tk = encoder length (the cross K/V are computed once per utterance).
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/graph.h"

namespace aic {

#define AIC_XATTN_OP_CASES \
  case Op::XAttn: case Op::XAttnLse: case Op::XAttnRowDot: case Op::XAttnGradQ: case Op::XAttnGradK: case Op::XAttnGradV:

constexpr int kXAttnCausal = 1, kXAttnLens = 2;
constexpr int kXAttnMaxD = 128;    // the GPU kernels keep one query head in local memory
constexpr int kXAttnMaxT = 1536;   // longest Tq / Tk on the GPU (a Whisper encoder has 1500 frames; one score row lives in local memory)

const char* xattn_op_name(Op op);  // nullptr when `op` is not part of the family
inline bool is_xattn_op(Op op) {
  switch (op) {
    AIC_XATTN_OP_CASES return true;
    default: return false;
  }
}

struct XAttnDims {
  int64_t B = 0;
  int Tq = 0, Tk = 0, H = 0, D = 0;
  bool causal = false, has_lens = false;
  float scale = 1.0f;
  int64_t rows() const { return B * Tq; }                       // query rows
  int64_t stride() const { return static_cast<int64_t>(H) * D; }  // floats per q / k / v row
};
inline XAttnDims xattn_dims(const Node& n) {
  XAttnDims d;
  d.B = n.attr[0]; d.Tq = n.attr[1]; d.Tk = n.attr[2]; d.H = n.attr[3]; d.D = n.attr[4];
  d.causal = (n.attr[5] & kXAttnCausal) != 0;
  d.has_lens = (n.attr[5] & kXAttnLens) != 0;
  d.scale = n.fattr;
  return d;
}

// Number of keys of a sequence that are real: the float count rounded, clamped to 0..Tk (NaN counts as 0). Shared rule of
// the CPU kernels and the OpenCL kernels (same as attn_bidir).
inline int xattn_valid_keys(float len, int Tk) {
  if (!(len > 0.0f)) return 0;
  return len >= static_cast<float>(Tk) ? Tk : static_cast<int>(len + 0.5f);
}
// Keys j in [0, limit) are visible to query row i.
inline int xattn_limit(int nv, int i, bool causal) { return causal ? std::min(nv, i + 1) : nv; }

}  // namespace aic
