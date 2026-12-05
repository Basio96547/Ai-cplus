#pragma once
// CPU kernels of the "tensor" op family (core/tensor_ops.h): activations, broadcasting binary ops, shape ops,
// reductions, softmax, each with its backward. Like the other CPU kernels they take raw arena pointers and are
// written for clarity (double accumulators in reductions), not speed.
#include "core/graph.h"

namespace aic::cpu::k {

// Runs the node `n` (one of AIC_TENSOR_OP_CASES): `in[i]` is the data of input n.in[i], `out` has room for n.shape.
void run_tensor_op(const Graph& g, const Node& n, const float* const* in, float* out);

// Scalar forms of the activations, shared with tests (x = input, y = output; p0/p1 as in core/tensor_ops.h).
float tn_act_forward(int kind, float x, float p0, float p1);
float tn_act_backward(int kind, float src, float dy, float p0, float p1);

}  // namespace aic::cpu::k
