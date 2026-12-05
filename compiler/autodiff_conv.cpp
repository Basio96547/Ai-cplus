// Backward rules of Conv2dEx and ConvTranspose2d, appended ahead of time like every other rule.
// Gradients are only created for what is needed (`needs`): a frozen weight gets no Conv2dExGradW node (and no
// scratch), an Input x gets no Conv2dExGradX node.
//
//   Conv2dEx        y = conv(x, w, b)
//     dx = Conv2dExGradX(w, dy)   dw = Conv2dExGradW(x, dy)   db = Conv2dExGradB(dy)
//   ConvTranspose2d y = conv^T(x, w, b), i.e. y is what Conv2dExGradX would produce from x as the "dy"
//     dx = Conv2dEx(dy, w)        (the equivalent forward convolution, no bias)
//     dw = Conv2dExGradW(dy, x)   (the equivalent convolution's input is dy, its output gradient is x)
//     db = Conv2dExGradB(dy)
// A weight shared by several convolutions gets one gradient node per use; the generic accumulate() adds them.
#include <functional>
#include <vector>

#include "core/conv_geom.h"
#include "core/graph.h"

namespace aic {

void conv_backward(Graph& g, const Node& n, int dy, const std::vector<char>& needs, const std::function<void(int, int)>& accumulate) {
  const int a = n.in[0], w = n.in[1], b = n.in.size() > 2 ? n.in[2] : -1;
  const std::initializer_list<int> attrs{n.attr[0], n.attr[1], n.attr[2], n.attr[3], n.attr[4], n.attr[5], n.attr[6], 0};
  const auto shape = [&](int id) { return g.node(id).shape; };
  if (n.op == Op::Conv2dEx) {
    if (needs[a]) accumulate(a, g.add_node(Op::Conv2dExGradX, {w, dy}, shape(a), attrs));
    if (needs[w]) accumulate(w, g.add_node(Op::Conv2dExGradW, {a, dy}, shape(w), attrs));
  } else {
    // The explicit shape (that of x) is what keeps this correct when output_padding >= stride: the gather only reads dy
    // rows the transposed convolution produced.
    if (needs[a]) accumulate(a, g.add_node(Op::Conv2dEx, {dy, w}, shape(a), attrs));
    if (needs[w]) accumulate(w, g.add_node(Op::Conv2dExGradW, {dy, a}, shape(w), attrs));
  }
  if (b >= 0 && needs[b]) accumulate(b, g.add_node(Op::Conv2dExGradB, {dy}, shape(b)));
}

}  // namespace aic
