#!/opt/aic_ref/bin/python
"""Reference gradient of a SAGEConv(aggr="max") layer on a graph whose neighbours TIE for the maximum (the review repro of
tests/test_gnn_robust.cpp), computed with PyTorch in float64.

    /opt/aic_ref/bin/python scripts/make_gnn_tie_ref.py        (prints the C++ constants that tests/test_gnn_robust.cpp embeds)

Layer:  out_i = lin_l(max_{j -> i} x_j) + lin_r(x_i)   (lin_l has the bias, an empty neighbourhood aggregates to 0),
loss = mean((out - target)^2), exactly like sage_conv + g.mse. The maximum is torch's scatter_reduce("amax"): entries that tie for
it share the gradient EVENLY. Two ways to write the aggregation are cross-checked here:
  * zero start, include_self=False: what torch_geometric.utils.scatter(reduce="max") calls. torch counts the zero start as one more
    tied entry when the maximum is exactly 0, so this variant is only a valid reference when no maximum is 0 (true for this graph);
  * -inf start, include_self=True, empties masked to 0: correct for every input, and what scripts/make_index_golden.py uses.
"""
import torch

torch.set_default_dtype(torch.float64)

N, FIN, FOUT = 6, 3, 2
# x[1] = x[2] = x[3]; x[4][2] ties with them in column 2 (so node 0 sees a four-way tie there); no maximum is exactly 0
X = [[0.30, -0.20, 0.50],
     [0.70, 0.10, -0.40],
     [0.70, 0.10, -0.40],
     [0.70, 0.10, -0.40],
     [-0.50, 0.60, -0.40],
     [0.20, 0.20, 0.90]]
SRC = [1, 2, 3, 4, 1, 2, 5]
DST = [0, 0, 0, 0, 5, 5, 4]
WL = [[0.50, -0.30, 0.20], [0.10, 0.40, -0.60]]
BL = [0.05, -0.10]
WR = [[-0.20, 0.30, 0.40], [0.25, -0.15, 0.35]]
T = [[0.1, -0.2], [0.3, 0.0], [-0.4, 0.2], [0.5, 0.1], [0.0, -0.3], [0.2, 0.4]]


def aggregate_zero_start(x):
    src, dst = torch.tensor(SRC), torch.tensor(DST)
    return torch.zeros(N, FIN).scatter_reduce(0, dst[:, None].expand(-1, FIN), x[src], "amax", include_self=False)


def aggregate_inf_start(x):
    src, dst = torch.tensor(SRC), torch.tensor(DST)
    y = torch.full((N, FIN), float("-inf")).scatter_reduce(0, dst[:, None].expand(-1, FIN), x[src], "amax", include_self=True)
    return torch.where(torch.isinf(y), torch.zeros_like(y), y)


def grads(aggregate):
    x = torch.tensor(X, requires_grad=True)
    wl, bl, wr = (torch.tensor(a, requires_grad=True) for a in (WL, BL, WR))
    out = aggregate(x) @ wl.T + bl + x @ wr.T
    loss = ((out - torch.tensor(T)) ** 2).mean()
    gx, gwl, gbl, gwr = torch.autograd.grad(loss, [x, wl, bl, wr])
    return out.detach(), loss.detach(), gx, gwl, gbl, gwr


a, b = grads(aggregate_zero_start), grads(aggregate_inf_start)
for u, v in zip(a, b):
    assert torch.allclose(u, v), "the two formulations must agree on this graph"


def show(name, t):
    flat = t.reshape(-1).tolist()
    print(f"const double {name}[] = {{" + ", ".join(f"{v:.9g}" for v in flat) + "};")


out, loss, gx, gwl, gbl, gwr = a
print(f"// loss {loss.item():.9g}")
show("kOut", out)
show("kGradX", gx)
show("kGradWl", gwl)
show("kGradBl", gbl)
show("kGradWr", gwr)
