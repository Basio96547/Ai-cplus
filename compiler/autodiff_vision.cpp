#include "compiler/autodiff_vision.h"

#include <stdexcept>

namespace aic {

void vision_backward(Graph& g, int i, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate) {
  const Node n = g.node(i);  // copy: add_node may reallocate
  const auto shape_of = [&](int v) { return g.node(v).shape; };
  // backward op with the forward node's attributes (the kernels need the same window / scale / pad geometry)
  const auto same_attrs = [&](Op op, std::vector<int> in, std::vector<int64_t> shape) {
    return g.add_node(op, std::move(in), std::move(shape), {n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4], n.attr[5], n.attr[6], n.attr[7]}, n.fattr);
  };
  switch (n.op) {
    case Op::MaxPool2d: accumulate(n.in[0], same_attrs(Op::MaxPool2dGrad, {n.in[0], dy}, shape_of(n.in[0]))); break;
    case Op::AvgPool2d: accumulate(n.in[0], same_attrs(Op::AvgPool2dGrad, {dy}, shape_of(n.in[0]))); break;
    case Op::AdaptiveAvgPool2d: accumulate(n.in[0], same_attrs(Op::AdaptiveAvgPool2dGrad, {dy}, shape_of(n.in[0]))); break;
    case Op::UpsampleNearest2d: accumulate(n.in[0], same_attrs(Op::UpsampleNearest2dGrad, {dy}, shape_of(n.in[0]))); break;
    case Op::UpsampleBilinear2d: accumulate(n.in[0], same_attrs(Op::UpsampleBilinear2dGrad, {dy}, shape_of(n.in[0]))); break;
    case Op::Pad2d: accumulate(n.in[0], same_attrs(Op::Pad2dGrad, {dy}, shape_of(n.in[0]))); break;
    // a pure permutation: the gradient is the inverse permutation
    case Op::PixelShuffle: accumulate(n.in[0], same_attrs(Op::PixelUnshuffle, {dy}, shape_of(n.in[0]))); break;
    case Op::PixelUnshuffle: accumulate(n.in[0], same_attrs(Op::PixelShuffle, {dy}, shape_of(n.in[0]))); break;
    case Op::BatchNormInfer: {  // inputs: x, gamma, beta, running_mean, running_var
      const int x = n.in[0], gamma = n.in[1], beta = n.in[2], mean = n.in[3], var = n.in[4];
      if (needs[mean] || needs[var])
        throw std::invalid_argument("autodiff: batchnorm2d running statistics are not trainable; freeze them (param trainable=false)");
      if (needs[x]) accumulate(x, same_attrs(Op::BatchNormInferGradX, {gamma, var, dy}, n.shape));
      if (needs[gamma]) accumulate(gamma, same_attrs(Op::BatchNormInferGradGamma, {x, mean, var, dy}, shape_of(gamma)));
      if (needs[beta]) accumulate(beta, g.add_node(Op::ChannelSum, {dy}, shape_of(beta)));
      break;
    }
    case Op::BatchNormTrain: {  // inputs: x, gamma, beta
      const int x = n.in[0], gamma = n.in[1], beta = n.in[2];
      if (needs[x]) accumulate(x, same_attrs(Op::BatchNormTrainGradX, {x, gamma, dy}, n.shape));
      if (needs[gamma]) accumulate(gamma, same_attrs(Op::BatchNormTrainGradGamma, {x, dy}, shape_of(gamma)));
      if (needs[beta]) accumulate(beta, g.add_node(Op::ChannelSum, {dy}, shape_of(beta)));
      break;
    }
    case Op::GroupNorm: {  // inputs: x, gamma, beta
      const int x = n.in[0], gamma = n.in[1], beta = n.in[2];
      if (needs[x]) accumulate(x, same_attrs(Op::GroupNormGradX, {x, gamma, dy}, n.shape));
      if (needs[gamma]) accumulate(gamma, same_attrs(Op::GroupNormGradGamma, {x, dy}, shape_of(gamma)));
      if (needs[beta]) accumulate(beta, g.add_node(Op::ChannelSum, {dy}, shape_of(beta)));
      break;
    }
    case Op::BatchNormStats:
      throw std::invalid_argument("autodiff: BatchNormStats is an output for the host (running-statistics update); it cannot feed the loss");
    default: throw std::logic_error("autodiff: vision op has no backward rule");
  }
}

}  // namespace aic
