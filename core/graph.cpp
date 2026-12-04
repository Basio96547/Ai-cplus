#include "core/graph.h"

#include <stdexcept>

#include "core/tensor.h"

namespace aic {

const char* op_name(Op op) {
  switch (op) {
    case Op::Input: return "Input";            case Op::Param: return "Param";
    case Op::MatMul: return "MatMul";          case Op::AddBias: return "AddBias";
    case Op::Relu: return "Relu";              case Op::Tanh: return "Tanh";
    case Op::Conv2d: return "Conv2d";          case Op::MaxPool2: return "MaxPool2";
    case Op::Reshape: return "Reshape";        case Op::SoftmaxCE: return "SoftmaxCE";
    case Op::Mse: return "Mse";                case Op::Add: return "Add";
    case Op::SumRows: return "SumRows";        case Op::ReluGrad: return "ReluGrad";
    case Op::TanhGrad: return "TanhGrad";      case Op::Conv2dGradX: return "Conv2dGradX";
    case Op::Conv2dGradW: return "Conv2dGradW"; case Op::Conv2dGradB: return "Conv2dGradB";
    case Op::MaxPool2Grad: return "MaxPool2Grad"; case Op::SoftmaxCEGrad: return "SoftmaxCEGrad";
    case Op::MseGrad: return "MseGrad";
  }
  return "?";
}

static void require(bool ok, const char* msg) {
  if (!ok) throw std::invalid_argument(msg);
}

int Graph::add_node(Op op, std::vector<int> in, std::vector<int64_t> shape, int a0, int a1) {
  for (int i : in) require(i >= 0 && static_cast<size_t>(i) < nodes_.size(), "graph: input refers to a later or missing node");
  Node n;
  n.op = op;
  n.in = std::move(in);
  n.shape = std::move(shape);
  n.attr[0] = a0;
  n.attr[1] = a1;
  nodes_.push_back(std::move(n));
  return static_cast<int>(nodes_.size()) - 1;
}

int Graph::input(std::vector<int64_t> shape, std::string name) {
  int id = add_node(Op::Input, {}, std::move(shape));
  nodes_[static_cast<size_t>(id)].name = std::move(name);
  return id;
}

int Graph::param(std::vector<int64_t> shape, std::string name, bool trainable) {
  int id = add_node(Op::Param, {}, std::move(shape));
  nodes_[static_cast<size_t>(id)].name = std::move(name);
  nodes_[static_cast<size_t>(id)].trainable = trainable;
  return id;
}

int Graph::matmul(int a, int b, bool ta, bool tb) {
  const auto& sa = node(a).shape;
  const auto& sb = node(b).shape;
  require(sa.size() == 2 && sb.size() == 2, "matmul: rank must be 2");
  const int64_t M = ta ? sa[1] : sa[0], K = ta ? sa[0] : sa[1];
  const int64_t K2 = tb ? sb[1] : sb[0], N = tb ? sb[0] : sb[1];
  require(K == K2, "matmul: inner dimensions differ");
  return add_node(Op::MatMul, {a, b}, {M, N}, ta, tb);
}

int Graph::add_bias(int x, int bias) {
  const auto& sx = node(x).shape;
  require(sx.size() == 2 && node(bias).shape.size() == 1 && node(bias).shape[0] == sx[1], "add_bias: shape mismatch");
  return add_node(Op::AddBias, {x, bias}, sx);
}

int Graph::relu(int x) { return add_node(Op::Relu, {x}, node(x).shape); }
int Graph::tanh(int x) { return add_node(Op::Tanh, {x}, node(x).shape); }

int Graph::conv2d(int x, int w, int b, int pad) {
  const auto& sx = node(x).shape;
  const auto& sw = node(w).shape;
  require(sx.size() == 4 && sw.size() == 4 && sx[1] == sw[1], "conv2d: shape mismatch");
  require(node(b).shape.size() == 1 && node(b).shape[0] == sw[0], "conv2d: bias shape");
  const int64_t oh = sx[2] + 2 * pad - sw[2] + 1, ow = sx[3] + 2 * pad - sw[3] + 1;
  require(oh > 0 && ow > 0 && pad >= 0, "conv2d: kernel larger than padded input");
  return add_node(Op::Conv2d, {x, w, b}, {sx[0], sw[0], oh, ow}, pad);
}

int Graph::maxpool2(int x) {
  const auto& s = node(x).shape;
  require(s.size() == 4 && s[2] % 2 == 0 && s[3] % 2 == 0, "maxpool2: needs even H and W");
  return add_node(Op::MaxPool2, {x}, {s[0], s[1], s[2] / 2, s[3] / 2});
}

int Graph::reshape(int x, std::vector<int64_t> shape) {
  require(numel_of(shape) == numel_of(node(x).shape), "reshape: element count differs");
  return add_node(Op::Reshape, {x}, std::move(shape));
}

int Graph::softmax_ce(int logits, int labels) {
  const auto& s = node(logits).shape;
  require(s.size() == 2 && node(labels).shape.size() == 1 && node(labels).shape[0] == s[0], "softmax_ce: shape mismatch");
  return add_node(Op::SoftmaxCE, {logits, labels}, {1});
}

int Graph::mse(int pred, int target) {
  require(node(pred).shape == node(target).shape, "mse: shape mismatch");
  return add_node(Op::Mse, {pred, target}, {1});
}

}  // namespace aic
