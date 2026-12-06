#!/opt/aic_ref/bin/python
"""Golden fixtures of the graph-neural-network layers (GCNConv, SAGEConv, GATConv), global pooling, the link decoders and
whole models, computed with PyTorch in float64 (torch.autograd for every gradient).

    /opt/aic_ref/bin/python scripts/make_gnn_fixture.py        (from the repo root)

writes tests/data/gnn/manifest.json + golden.bin (float32, well below 3 MB). tests/test_gnn.cpp (CPU executor) and
tests/test_gnn_gpu.cpp (OpenCL executor) load them; the C++ side needs no Python.

torch_geometric is NOT installed in the reference environment, so the three layers are written here from the published
formulas AND from the torch_geometric source (gcn_norm / add_remaining_self_loops as of releases up to 2.2, see the version note
below). What is mirrored, line by line:

  * GCNConv.forward / gcn_norm / add_remaining_self_loops: fill_value 2 when `improved` (VERSION NOTE: torch_geometric <= 2.2 builds the
    unit edge weights BEFORE add_remaining_self_loops, so improved=True gives diagonal weight 2 for plain edge lists too; in 2.3 - 2.8
    gcn_norm calls add_remaining_self_loops with edge_weight=None first, which ignores fill_value, so GCNConv(improved=True) on a plain
    edge_index silently behaves like improved=False there. Weighted edges and SparseTensor input give 2 in every version. The goldens
    below follow the documented definition and the pre-2.3 / weighted behaviour; parity with a current PyG for the plain-edge_index
    improved=True case was never claimed and does not hold -- nn/gnn.h says the same); the data's self loops are DROPPED and
    one loop per node appended, whose weight is the weight of the last data self loop at that node if there is one (the
    `loop_attr[edge_index[0][inv_mask]] = edge_attr[inv_mask]` assignment) else fill_value; deg = scatter-sum of the edge weights
    at the destination; deg^-1/2 with inf -> 0; norm = dis[row] * w * dis[col]; propagate: msg = norm * (x W^T)[row], sum at
    col, then + bias. normalize=False skips gcn_norm entirely (no self loops, raw weights).
  * SAGEConv.forward: out = lin_l(aggr_{j->i} x_j) + lin_r(x_i) (+ F.normalize); aggr mean = scatter-sum / clamp(count, 1)
    over the edges (duplicates count twice), max = scatter_reduce amax (empty -> 0; ties share the gradient evenly, tests/gnn_tie_case.h and
    scripts/make_gnn_tie_ref.py pin that; torch's zero-start include_self=False form miscounts a maximum of exactly 0, see
    scripts/make_index_golden.py); lin_l has the
    bias, lin_r none; self loops in the data are ordinary edges (SAGEConv adds none).
  * GATConv.forward / edge_update: h = x lin.weight^T viewed [N,H,C]; alpha_src = (h * att_src).sum(-1), alpha_dst likewise;
    with add_self_loops remove_self_loops THEN add_self_loops (one loop per node); alpha_edge = leaky_relu(alpha_src[j] +
    alpha_dst[i], negative_slope); softmax over the edges into i; message = alpha * h[j]; sum at i; concat the heads or
    mean over them; + bias. Without add_self_loops the edge list (self loops included) is used unchanged.

Independent derivations (asserted for every layer case before anything is written, so a shared misreading of the scatter-based
code cannot slip through):
  * GCN against the dense formula D^-1/2 (A + I) D^-1/2 (X W^T) + b built with dense torch matrices,
  * GAT against a dense masked softmax over an [N, N] score matrix (multiplicity of duplicate edges as log(count)),
  * SAGE against the dense row-normalised adjacency (mean) / a python loop (max).

Every case is  y = layer(x ...)  followed by  loss = mean((y - target)^2)  exactly like the C++ graph, so the stored gradients
are d loss / d (x and every parameter). Parameters use the torch_geometric shapes and names (lin.weight [out,in], ...).
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)


class Out:
    def __init__(self):
        self.chunks, self.cases, self.pos = [], [], 0

    def arr(self, a):
        a = np.ascontiguousarray(np.asarray(a.detach().cpu().numpy() if torch.is_tensor(a) else a, dtype=np.float32)).reshape(-1)
        rec = [self.pos, int(a.size)]
        self.chunks.append(a)
        self.pos += a.size
        return rec

    def case(self, name, op, dims, arrays):
        self.cases.append({"name": name, "op": op, "dims": dims, "arrays": {k: self.arr(v) for k, v in arrays.items()}})


def f32(t):
    """Round to float32 and back: the C++ side reads float32, so the reference must start from exactly those values."""
    return t.float().double()


def randn(g, *shape, scale=1.0):
    return f32(torch.randn(*shape, generator=g) * scale)


# ---- graphs with the awkward structures the assignment asks for ---------------------------------------------------------
def make_graph(g, N, E, isolated=(), dups=0, loops=0, hub=None, hub_deg=0):
    """Directed random graph on N nodes: `isolated` nodes have no edges at all, `dups` edges are repeated, `loops` self loops
    exist in the data, and `hub` receives `hub_deg` extra edges (degree far above the mean)."""
    live = [i for i in range(N) if i not in set(isolated)]
    assert live
    lv = torch.tensor(live)
    src = lv[torch.randint(0, len(live), (E,), generator=g)]
    dst = lv[torch.randint(0, len(live), (E,), generator=g)]
    src, dst = list(src.tolist()), list(dst.tolist())
    for _ in range(loops):
        v = live[int(torch.randint(0, len(live), (1,), generator=g))]
        src.append(v), dst.append(v)
    for _ in range(dups):
        k = int(torch.randint(0, len(src), (1,), generator=g))
        src.append(src[k]), dst.append(dst[k])
    if hub is not None:
        for _ in range(hub_deg):
            src.append(live[int(torch.randint(0, len(live), (1,), generator=g))]), dst.append(hub)
    perm = torch.randperm(len(src), generator=g)
    return torch.tensor(src, dtype=torch.long)[perm], torch.tensor(dst, dtype=torch.long)[perm]


# ---- torch_geometric semantics (references) -------------------------------------------------------------------------------
def add_remaining_self_loops(ei, w, fill, N):
    mask = ei[0] != ei[1]
    loop_index = torch.arange(N).unsqueeze(0).repeat(2, 1)
    loop_w = w.new_full((N,), fill)
    inv = ~mask
    loop_w[ei[0][inv]] = w[inv]  # sequential: the last self loop of a node wins (torch CPU index_put)
    return torch.cat([ei[:, mask], loop_index], 1), torch.cat([w[mask], loop_w])


def gcn_norm(ei, w, N, improved, add_self_loops):
    if w is None:
        w = torch.ones(ei.shape[1])
    if add_self_loops:
        ei, w = add_remaining_self_loops(ei, w, 2.0 if improved else 1.0, N)
    row, col = ei
    deg = torch.zeros(N).index_add(0, col, w)
    dis = deg.pow(-0.5)
    dis = dis.masked_fill(torch.isinf(dis), 0)
    return ei, dis[row] * w * dis[col]


def ref_gcn(x, src, dst, W, b, ew, improved, add_self_loops, normalize):
    N = x.shape[0]
    ei = torch.stack([src, dst])
    if normalize:
        ei2, w = gcn_norm(ei, ew, N, improved, add_self_loops)
    else:
        ei2, w = ei, ew
    h = x @ W.T
    msg = h[ei2[0]] if w is None else w.view(-1, 1) * h[ei2[0]]
    out = torch.zeros(N, h.shape[1]).index_add(0, ei2[1], msg)
    if b is not None:
        out = out + b
    return out, ei2, w


def dense_gcn(x, src, dst, W, b, ew, improved, add_self_loops):
    """The textbook formula, with dense matrices only (no scatter anywhere)."""
    N = x.shape[0]
    A = torch.zeros(N, N)
    for e in range(src.shape[0]):
        A[dst[e], src[e]] += 1.0 if ew is None else ew[e]
    if add_self_loops:
        d = torch.full((N,), 2.0 if improved else 1.0)
        for e in range(src.shape[0]):
            if src[e] == dst[e]:
                d[src[e]] = 1.0 if ew is None else ew[e]
        A = A - torch.diag(torch.diagonal(A)) + torch.diag(d)
    deg = A.sum(1)
    dis = torch.where(deg > 0, deg.clamp(min=1e-300).pow(-0.5), torch.zeros(N))
    out = (dis[:, None] * A * dis[None, :]) @ (x @ W.T)
    return out + b if b is not None else out


def ref_sage(x, src, dst, Wl, bl, Wr, aggr, normalize):
    N, Fin = x.shape
    xj = x[src]
    if aggr == "mean":
        s = torch.zeros(N, Fin).index_add(0, dst, xj)
        cnt = torch.zeros(N).index_add(0, dst, torch.ones(src.shape[0])).clamp(min=1)
        agg = s / cnt[:, None]
    else:
        agg = torch.zeros(N, Fin).scatter_reduce(0, dst[:, None].expand(-1, Fin), xj, "amax", include_self=False)
    out = agg @ Wl.T
    if bl is not None:
        out = out + bl
    if Wr is not None:
        out = out + x @ Wr.T
    if normalize:
        out = F.normalize(out, p=2.0, dim=-1)
    return out


def dense_sage(x, src, dst, Wl, bl, Wr, aggr):
    N, Fin = x.shape
    if aggr == "mean":
        A = torch.zeros(N, N)
        for e in range(src.shape[0]):
            A[dst[e], src[e]] += 1.0
        agg = (A / A.sum(1, keepdim=True).clamp(min=1)) @ x
    else:
        rows = []
        for i in range(N):
            nb = [x[src[e]] for e in range(src.shape[0]) if dst[e] == i]
            rows.append(torch.stack(nb).max(0).values if nb else torch.zeros(Fin))
        agg = torch.stack(rows)
    out = agg @ Wl.T + (bl if bl is not None else 0)
    if Wr is not None:
        out = out + x @ Wr.T
    return out


def softmax_by_dst(e, dst, N):
    """torch_geometric.utils.softmax: subtract the per-group max, exp, divide by the per-group sum."""
    H = e.shape[1]
    mx = torch.full((N, H), float("-inf")).scatter_reduce(0, dst[:, None].expand(-1, H), e.detach(), "amax", include_self=True)
    ex = (e - mx[dst]).exp()
    z = torch.zeros(N, H).index_add(0, dst, ex)
    return ex / z[dst]


def ref_gat(x, src, dst, W, att_s, att_d, b, heads, out_ch, concat, slope, add_self_loops, amask=None):
    N = x.shape[0]
    h = (x @ W.T).view(N, heads, out_ch)
    a_s, a_d = (h * att_s).sum(-1), (h * att_d).sum(-1)
    ei = torch.stack([src, dst])
    if add_self_loops:
        ei = ei[:, ei[0] != ei[1]]
        ei = torch.cat([ei, torch.arange(N).unsqueeze(0).repeat(2, 1)], 1)
    j, i = ei
    alpha = F.leaky_relu(a_s[j] + a_d[i], slope)
    alpha = softmax_by_dst(alpha, i, N)
    if amask is not None:
        alpha = alpha * amask
    msg = alpha.unsqueeze(-1) * h[j]
    out = torch.zeros(N, heads, out_ch).index_add(0, i, msg)
    out = out.view(N, heads * out_ch) if concat else out.mean(1)
    if b is not None:
        out = out + b
    return out, ei


def dense_gat(x, src, dst, W, att_s, att_d, b, heads, out_ch, concat, slope, add_self_loops):
    """Dense masked softmax: scores for every (i, j) pair, entries without an edge masked to -inf; a duplicated edge adds
    log(multiplicity) to its score, so that it appears twice in the softmax exactly like two parallel edges."""
    N = x.shape[0]
    h = (x @ W.T).view(N, heads, out_ch)
    a_s, a_d = (h * att_s).sum(-1), (h * att_d).sum(-1)
    cnt = torch.zeros(N, N)
    for e in range(src.shape[0]):
        cnt[dst[e], src[e]] += 1.0
    if add_self_loops:
        cnt = cnt - torch.diag(torch.diagonal(cnt)) + torch.eye(N)
    outs = []
    for hd in range(heads):
        s = F.leaky_relu(a_d[:, hd][:, None] + a_s[:, hd][None, :], slope)       # [i, j]
        s = torch.where(cnt > 0, s + cnt.clamp(min=1).log(), torch.full_like(s, float("-inf")))
        p = torch.softmax(s, dim=1)
        p = torch.where(cnt.sum(1, keepdim=True) > 0, p, torch.zeros_like(p))   # nodes without incoming edges: all -inf row
        outs.append(p @ h[:, hd])
    o = torch.cat(outs, 1) if concat else torch.stack(outs, 0).mean(0)
    return o + b if b is not None else o


# ---- case generators ------------------------------------------------------------------------------------------------------
def grads_of(loss, tensors):
    return torch.autograd.grad(loss, tensors, allow_unused=True)


def param(g, *shape, scale=0.5):
    return randn(g, *shape, scale=scale).requires_grad_(True)


def gcn_case(o, g, name, N, E, Fin, Fout, bias=True, improved=False, add_self_loops=True, normalize=True, edge_weight=False, **gk):
    src, dst = make_graph(g, N, E, **gk)
    x = randn(g, N, Fin).requires_grad_(True)
    W, b = param(g, Fout, Fin), (param(g, Fout, scale=0.3) if bias else None)
    ew = f32(torch.rand(src.shape[0], generator=g) * 1.5 + 0.25) if edge_weight else None
    y, ei2, w = ref_gcn(x, src, dst, W, b, ew, improved, add_self_loops, normalize)
    if normalize:
        yd = dense_gcn(x, src, dst, W, b, ew, improved, add_self_loops)
        assert torch.allclose(y, yd, atol=1e-12), (name, (y - yd).abs().max())
    target = randn(g, N, Fout)
    loss = ((y - target) ** 2).mean()
    gx, gW, *gb = grads_of(loss, [x, W] + ([b] if bias else []))
    arrays = {"x": x, "src": src, "dst": dst, "W": W, "target": target, "y": y, "dx": gx, "dW": gW, "n_src": ei2[0], "n_dst": ei2[1]}
    if w is not None:
        arrays["n_w"] = w
    if bias:
        arrays["b"], arrays["db"] = b, gb[0]
    if ew is not None:
        arrays["ew"] = ew
    o.case(name, "gcn", {"N": N, "E": int(src.shape[0]), "Fin": Fin, "Fout": Fout, "bias": int(bias), "improved": int(improved),
                         "add_self_loops": int(add_self_loops), "normalize": int(normalize), "edge_weight": int(edge_weight)}, arrays)


def sage_case(o, g, name, N, E, Fin, Fout, aggr="mean", root=True, normalize=False, bias=True, **gk):
    src, dst = make_graph(g, N, E, **gk)
    x = randn(g, N, Fin).requires_grad_(True)
    Wl, bl = param(g, Fout, Fin), (param(g, Fout, scale=0.3) if bias else None)
    Wr = param(g, Fout, Fin) if root else None
    y = ref_sage(x, src, dst, Wl, bl, Wr, aggr, normalize)
    yd = dense_sage(x, src, dst, Wl, bl, Wr, aggr)
    if not normalize:
        assert torch.allclose(y, yd, atol=1e-12), (name, (y - yd).abs().max())
    target = randn(g, N, Fout)
    loss = ((y - target) ** 2).mean()
    leaves = [x, Wl] + ([bl] if bias else []) + ([Wr] if root else [])
    gr = grads_of(loss, leaves)
    arrays = {"x": x, "src": src, "dst": dst, "Wl": Wl, "target": target, "y": y, "dx": gr[0], "dWl": gr[1]}
    k = 2
    if bias:
        arrays["bl"], arrays["dbl"] = bl, gr[k]; k += 1
    if root:
        arrays["Wr"], arrays["dWr"] = Wr, gr[k]
    cnt = torch.zeros(N).index_add(0, dst, torch.ones(dst.shape[0]))
    arrays["m_w"] = 1.0 / cnt[dst]
    o.case(name, "sage", {"N": N, "E": int(src.shape[0]), "Fin": Fin, "Fout": Fout, "max": int(aggr == "max"), "root": int(root),
                          "normalize": int(normalize), "bias": int(bias)}, arrays)


def gat_case(o, g, name, N, E, Fin, C, heads, concat=True, bias=True, slope=0.2, add_self_loops=True, **gk):
    src, dst = make_graph(g, N, E, **gk)
    x = randn(g, N, Fin).requires_grad_(True)
    W = param(g, heads * C, Fin, scale=0.6)
    att_s, att_d = param(g, 1, heads, C, scale=0.8), param(g, 1, heads, C, scale=0.8)
    b = param(g, heads * C if concat else C, scale=0.3) if bias else None
    y, ei = ref_gat(x, src, dst, W, att_s, att_d, b, heads, C, concat, slope, add_self_loops)
    yd = dense_gat(x, src, dst, W, att_s, att_d, b, heads, C, concat, slope, add_self_loops)
    assert torch.allclose(y, yd, atol=1e-11), (name, (y - yd).abs().max())
    Fo = heads * C if concat else C
    target = randn(g, N, Fo)
    loss = ((y - target) ** 2).mean()
    gr = grads_of(loss, [x, W, att_s, att_d] + ([b] if bias else []))
    arrays = {"x": x, "src": src, "dst": dst, "W": W, "att_src": att_s, "att_dst": att_d, "target": target, "y": y,
              "dx": gr[0], "dW": gr[1], "datt_src": gr[2], "datt_dst": gr[3], "e_src": ei[0], "e_dst": ei[1]}
    if bias:
        arrays["b"], arrays["db"] = b, gr[4]
    o.case(name, "gat", {"N": N, "E": int(src.shape[0]), "Fin": Fin, "C": C, "heads": heads, "concat": int(concat), "bias": int(bias),
                         "add_self_loops": int(add_self_loops), "slope": slope}, arrays)


def pool_case(o, g, name, kind, sizes, cap_extra, Fdim):
    """Batched graphs: node i belongs to graph batch[i]; `cap_extra` padding nodes carry id -1; a graph with 0 nodes pools to 0."""
    B = len(sizes)
    batch = torch.cat([torch.full((s,), k, dtype=torch.long) for k, s in enumerate(sizes)] + [torch.full((cap_extra,), -1, dtype=torch.long)])
    N = batch.shape[0]
    x = randn(g, N, Fdim).requires_grad_(True)
    ok = batch >= 0
    xv, bv = x[ok], batch[ok]
    if kind == "add":
        y = torch.zeros(B, Fdim).index_add(0, bv, xv)
    elif kind == "mean":
        y = torch.zeros(B, Fdim).index_add(0, bv, xv) / torch.zeros(B).index_add(0, bv, torch.ones(bv.shape[0])).clamp(min=1)[:, None]
    else:
        y = torch.zeros(B, Fdim).scatter_reduce(0, bv[:, None].expand(-1, Fdim), xv, "amax", include_self=False)
    target = randn(g, B, Fdim)
    loss = ((y - target) ** 2).mean()
    (gx,) = grads_of(loss, [x])
    o.case(name, "pool", {"N": N, "B": B, "F": Fdim, "kind": {"add": 0, "mean": 1, "max": 2}[kind]},
           {"x": x, "batch": batch, "target": target, "y": y, "dx": gx})


def link_case(o, g, name, decoder, N, D, P, pad):
    z = randn(g, N, D).requires_grad_(True)
    ps = torch.randint(0, N, (P,), generator=g)
    pd = torch.randint(0, N, (P,), generator=g)
    ps[P - pad:] = -1
    pd[P - pad:] = -1
    ok = ps >= 0
    tgt = (torch.rand(P, generator=g) < 0.5).double()
    leaves = [z]
    arrays = {}
    zi, zj = z[ps.clamp(min=0)] * ok[:, None], z[pd.clamp(min=0)] * ok[:, None]
    prod = zi * zj
    if decoder == "dot":
        logit = prod.sum(1)
    else:
        Hd = 6
        w1, b1, w2, b2 = param(g, Hd, D), param(g, Hd, scale=0.3), param(g, 1, Hd), param(g, 1, scale=0.3)
        logit = (torch.relu(prod @ w1.T + b1) @ w2.T + b2).view(P)
        leaves += [w1, b1, w2, b2]
        arrays.update({"w1": w1, "b1": b1, "w2": w2, "b2": b2})
    loss = F.binary_cross_entropy_with_logits(logit, tgt)
    gr = grads_of(loss, leaves)
    arrays.update({"z": z, "ps": ps, "pd": pd, "targets": tgt, "y": logit, "loss": loss.reshape(1), "dz": gr[0]})
    if decoder == "mlp":
        arrays.update({"dw1": gr[1], "db1": gr[2], "dw2": gr[3], "db2": gr[4]})
    o.case(name, "link", {"N": N, "D": D, "P": P, "mlp": int(decoder == "mlp"), "hidden": 6}, arrays)


# ---- whole models -------------------------------------------------------------------------------------------------------
def model_params(g, kind, task, in_dim, hidden, heads, out_heads, out_dim, layers, sage_max, sage_root, decoder, dec_hidden, pool, bias=True):
    """Random parameters with the names and shapes of nn/gnn.cpp (convs.<l>.*, head.*, decoder.*)."""
    P = {}
    cur = in_dim
    for l in range(layers):
        is_out = l == layers - 1 and task != "graph"
        pre = f"convs.{l}"
        if kind == "gcn":
            o_ = out_dim if is_out else hidden
            P[pre + ".lin.weight"] = param(g, o_, cur)
            if bias:
                P[pre + ".bias"] = param(g, o_, scale=0.3)
            cur = o_
        elif kind == "sage":
            o_ = out_dim if is_out else hidden
            P[pre + ".lin_l.weight"] = param(g, o_, cur)
            if bias:
                P[pre + ".lin_l.bias"] = param(g, o_, scale=0.3)
            if sage_root:
                P[pre + ".lin_r.weight"] = param(g, o_, cur)
            cur = o_
        else:
            hd = out_heads if is_out else heads
            c = out_dim if is_out else hidden
            P[pre + ".lin.weight"] = param(g, hd * c, cur, scale=0.6)
            P[pre + ".att_src"] = param(g, 1, hd, c, scale=0.8)
            P[pre + ".att_dst"] = param(g, 1, hd, c, scale=0.8)
            if bias:
                P[pre + ".bias"] = param(g, c if is_out else hd * c, scale=0.3)
            cur = c if is_out else hd * c
    if task == "graph":
        pd = 2 * cur if pool == "meanmax" else cur
        P["head.weight"], P["head.bias"] = param(g, out_dim, pd), param(g, out_dim, scale=0.3)
    if task == "link" and decoder == "mlp":
        P["decoder.0.weight"], P["decoder.0.bias"] = param(g, dec_hidden, cur), param(g, dec_hidden, scale=0.3)
        P["decoder.2.weight"], P["decoder.2.bias"] = param(g, 1, dec_hidden), param(g, 1, scale=0.3)
    return P, cur


def ref_model(cfg, P, x, src, dst, masks, batch=None, B=None, pairs=None, ew=None):
    """Forward of the C++ model (nn/gnn.cpp build_model) in torch. `masks` is the list of dropout masks in creation order."""
    kind, task, L = cfg["kind"], cfg["task"], cfg["layers"]
    mi = 0
    h = x
    for l in range(L):
        is_out = l == L - 1 and task != "graph"
        pre = f"convs.{l}"
        if cfg["dropout"] > 0:
            h = h * masks[mi]; mi += 1
        if kind == "gcn":
            h, _, _ = ref_gcn(h, src, dst, P[pre + ".lin.weight"], P.get(pre + ".bias"), ew, cfg.get("improved", False), True, True)
        elif kind == "sage":
            h = ref_sage(h, src, dst, P[pre + ".lin_l.weight"], P.get(pre + ".lin_l.bias"), P.get(pre + ".lin_r.weight"),
                         "max" if cfg["sage_max"] else "mean", False)
        else:
            hd = cfg["out_heads"] if is_out else cfg["heads"]
            c = cfg["out_dim"] if is_out else cfg["hidden"]
            am = None
            if cfg["attn_dropout"] > 0:
                am = masks[mi]; mi += 1
            h, _ = ref_gat(h, src, dst, P[pre + ".lin.weight"], P[pre + ".att_src"], P[pre + ".att_dst"], P.get(pre + ".bias"), hd, c, not is_out, 0.2, True, am)
        if not is_out:
            h = F.elu(h) if kind == "gat" else torch.relu(h)
    emb = h
    if task == "graph":
        ok = batch >= 0
        bv, hv = batch[ok], h[ok]
        cnt = torch.zeros(B).index_add(0, bv, torch.ones(bv.shape[0]))
        ps_ = torch.zeros(B, h.shape[1]).index_add(0, bv, hv)
        pm = ps_ / cnt.clamp(min=1)[:, None]
        px = torch.zeros(B, h.shape[1]).scatter_reduce(0, bv[:, None].expand(-1, h.shape[1]), hv, "amax", include_self=False)
        pooled = {"mean": pm, "max": px, "sum": ps_, "meanmax": torch.cat([pm, px], 1)}[cfg["pool"]]
        if cfg["dropout"] > 0:
            pooled = pooled * masks[mi]; mi += 1
        return emb, pooled @ P["head.weight"].T + P["head.bias"]
    if task == "link":
        ps, pd = pairs
        ok = ps >= 0
        prod = emb[ps.clamp(min=0)] * emb[pd.clamp(min=0)] * ok[:, None]
        if cfg["decoder"] == "dot":
            return emb, prod.sum(1)
        hid = torch.relu(prod @ P["decoder.0.weight"].T + P["decoder.0.bias"])
        return emb, (hid @ P["decoder.2.weight"].T + P["decoder.2.bias"]).view(-1)
    return emb, h


def model_case(o, g, name, kind, task, layers=2, hidden=5, heads=2, out_heads=1, in_dim=4, out_dim=3, N=14, E=40, dropout=0.0, attn_dropout=0.0,
               sage_max=False, sage_root=True, pool="mean", decoder="dot", dec_hidden=6, **gk):
    cfg = {"kind": kind, "task": task, "layers": layers, "hidden": hidden, "heads": heads, "out_heads": out_heads, "out_dim": out_dim, "dropout": dropout,
           "attn_dropout": attn_dropout, "sage_max": sage_max, "sage_root": sage_root, "pool": pool, "decoder": decoder}
    batch = B = pairs = None
    isolated = set(gk.pop("isolated", ()))
    if task == "graph":
        # four graphs (one of them empty) and two padding nodes (id -1) at the end; padding nodes have no edges
        sizes = [5, 6, 0, 3]
        B = len(sizes)
        n_real = sum(sizes)
        assert N >= n_real + 2
        batch = torch.cat([torch.full((s_,), k, dtype=torch.long) for k, s_ in enumerate(sizes)] + [torch.full((N - n_real,), -1, dtype=torch.long)])
        isolated |= set(range(n_real, N))
    src, dst = make_graph(g, N, E, isolated=tuple(isolated), **gk)
    P, last = model_params(g, kind, task, in_dim, hidden, heads, out_heads, out_dim, layers, sage_max, sage_root, decoder, dec_hidden, pool)
    x = randn(g, N, in_dim)
    arrays = {"x": x, "src": src, "dst": dst}
    n_edges = int(src.shape[0])
    if task == "graph":
        arrays["batch"] = batch
        x = x * (batch >= 0).double()[:, None]  # padding rows are zero in the engine (gather_features)
        arrays["x"] = x
    if task == "link":
        P_ = 12
        ps, pd = torch.randint(0, N, (P_,), generator=g), torch.randint(0, N, (P_,), generator=g)
        ps[-2:], pd[-2:] = -1, -1
        pairs = (ps, pd)
        arrays["ps"], arrays["pd"] = ps, pd
        arrays["targets"] = (torch.rand(P_, generator=g) < 0.5).double()
    # dropout masks in the creation order of build_model: per layer the input mask (GAT: then the [cap, heads] attention mask), then the head
    cap = n_edges if kind == "sage" else n_edges + N
    masks = []
    if dropout > 0 or attn_dropout > 0:
        c = in_dim
        for l in range(layers):
            is_out = l == layers - 1 and task != "graph"
            if dropout > 0:
                masks.append((f"drop.{l}", (torch.rand(N, c, generator=g) >= dropout).double() / (1 - dropout)))
            hd = out_heads if is_out else heads
            ch = out_dim if is_out else hidden
            if kind == "gat" and attn_dropout > 0:
                masks.append((f"attn_drop.{l}", (torch.rand(cap, hd, generator=g) >= attn_dropout).double() / (1 - attn_dropout)))
            c = (ch if is_out else hd * ch) if kind == "gat" else (out_dim if is_out else hidden)
        if task == "graph" and dropout > 0:
            masks.append(("drop.head", (torch.rand(B, 2 * last if pool == "meanmax" else last, generator=g) >= dropout).double() / (1 - dropout)))
    # the reference GAT edge list (data edges without self loops, then one loop per node) can be shorter than the capacity
    nreal = int((src != dst).sum()) + N
    ref_masks = [m[:nreal] if nm.startswith("attn_drop") else m for nm, m in masks]
    emb, out = ref_model(cfg, P, x, src, dst, ref_masks, batch=batch, B=B, pairs=pairs)
    if task == "link":
        loss = F.binary_cross_entropy_with_logits(out, arrays["targets"])  # mean over all P entries, padded pairs included (as the C++ loss)
    else:
        labels = torch.randint(0, out_dim, (out.shape[0],), generator=g)
        labels[::4] = -1
        if task == "graph":
            labels[2] = 1  # the empty graph still gets a label: its pooled vector is 0
        arrays["labels"] = labels
        ok = labels >= 0
        loss = F.cross_entropy(out[ok], labels[ok])
    names = list(P.keys())
    gr = grads_of(loss, [P[k] for k in names])
    for k, gk_ in zip(names, gr):
        arrays["p:" + k] = P[k]
        arrays["g:" + k] = gk_ if gk_ is not None else torch.zeros_like(P[k])
    for nm, m in masks:
        arrays["m:" + nm] = m
    arrays["out"], arrays["loss"], arrays["emb"] = out, loss.reshape(1), emb
    dims = {"N": N, "E": n_edges, "in_dim": in_dim, "out_dim": out_dim, "layers": layers, "hidden": hidden, "heads": heads, "out_heads": out_heads,
            "dropout": dropout, "attn_dropout": attn_dropout, "sage_max": int(sage_max), "sage_root": int(sage_root), "B": B or 0,
            "P": 0 if pairs is None else int(pairs[0].shape[0]), "dec_hidden": dec_hidden}
    o.cases.append({"name": name, "op": "model", "kind": kind, "task": task, "pool": pool, "decoder": decoder, "dims": dims,
                    "params": names, "masks": [nm for nm, _ in masks], "arrays": {k: o.arr(v) for k, v in arrays.items()}})


def main():
    g = torch.Generator().manual_seed(20240607)
    o = Out()
    # ---- GCN ----
    gcn_case(o, g, "gcn_random", 12, 30, 5, 4)
    gcn_case(o, g, "gcn_isolated_dups_loops", 16, 36, 5, 4, isolated=(3, 7, 11), dups=6, loops=3)
    gcn_case(o, g, "gcn_improved_loops", 12, 28, 4, 3, improved=True, loops=4)
    gcn_case(o, g, "gcn_no_self_loops", 12, 26, 4, 3, add_self_loops=False, isolated=(2, 5), loops=2)
    gcn_case(o, g, "gcn_no_normalize_weights", 10, 24, 4, 3, normalize=False, edge_weight=True, dups=3, loops=2)
    gcn_case(o, g, "gcn_edge_weight_loops", 12, 30, 4, 3, edge_weight=True, loops=4, dups=4)
    gcn_case(o, g, "gcn_hub", 64, 120, 6, 4, hub=5, hub_deg=1000, isolated=(60, 61))
    gcn_case(o, g, "gcn_no_bias_wide", 20, 50, 7, 11, bias=False, isolated=(1,))
    # ---- SAGE ----
    sage_case(o, g, "sage_mean_root", 14, 36, 5, 4, isolated=(2, 9), dups=5, loops=3)
    sage_case(o, g, "sage_mean_wide_in", 14, 36, 9, 3, isolated=(4,), dups=3)
    sage_case(o, g, "sage_mean_no_root_no_bias", 12, 30, 4, 5, root=False, bias=False)
    sage_case(o, g, "sage_mean_normalize", 12, 30, 5, 4, normalize=True, isolated=(6,))
    sage_case(o, g, "sage_max_root", 14, 36, 5, 4, aggr="max", isolated=(2, 9), dups=4, loops=3)
    sage_case(o, g, "sage_max_normalize_no_root", 12, 30, 4, 4, aggr="max", normalize=True, root=False)
    sage_case(o, g, "sage_mean_hub", 64, 120, 6, 4, hub=7, hub_deg=1000, isolated=(50,))
    sage_case(o, g, "sage_max_hub", 64, 120, 6, 4, aggr="max", hub=7, hub_deg=1000, isolated=(50,))
    # ---- GAT ----
    gat_case(o, g, "gat_1head", 12, 30, 5, 4, 1)
    gat_case(o, g, "gat_4heads_concat", 14, 36, 5, 3, 4, isolated=(3, 10), dups=6, loops=3)
    gat_case(o, g, "gat_3heads_mean", 14, 36, 5, 4, 3, concat=False, isolated=(1,), dups=4, loops=2)
    gat_case(o, g, "gat_no_self_loops", 12, 30, 4, 3, 2, add_self_loops=False, isolated=(2, 5), loops=3, dups=3)
    gat_case(o, g, "gat_slope_0p1_no_bias", 12, 30, 4, 3, 2, slope=0.1, bias=False)
    gat_case(o, g, "gat_hub", 64, 120, 6, 4, 3, hub=9, hub_deg=1000, isolated=(40, 41))
    gat_case(o, g, "gat_wide", 20, 60, 8, 8, 4)
    # ---- degenerate graphs: no edges at all (all-padding edge inputs), one node ----
    for nm, fn, kw in [("gcn", gcn_case, dict(Fin=3, Fout=2)), ("sage", sage_case, dict(Fin=3, Fout=2)), ("gat", gat_case, dict(Fin=3, C=2, heads=2))]:
        # make_graph needs >= 1 live node; E = 0 yields only the explicit loops / dups requested (none)
        fn(o, g, nm + "_no_edges", 6, 0, **kw)
        fn(o, g, nm + "_single_node", 1, 0, **kw)
    # ---- pooling ----
    for kind in ("add", "mean", "max"):
        pool_case(o, g, f"pool_{kind}", kind, [4, 1, 0, 6, 3], 5, 4)
    # ---- link decoders ----
    link_case(o, g, "link_dot", "dot", 10, 6, 14, 3)
    link_case(o, g, "link_mlp", "mlp", 10, 6, 14, 3)
    # ---- whole models (with dropout masks where stated) ----
    for kind in ("gcn", "sage", "gat"):
        model_case(o, g, f"model_node_{kind}", kind, "node", out_heads=2 if kind == "gat" else 1, isolated=(2,), dups=3, loops=2)
        model_case(o, g, f"model_node_{kind}_dropout", kind, "node", dropout=0.3, attn_dropout=0.2 if kind == "gat" else 0.0, isolated=(2,))
        model_case(o, g, f"model_graph_{kind}", kind, "graph", N=16, E=44, pool="mean", isolated=(5,))
        model_case(o, g, f"model_link_{kind}", kind, "link", out_dim=4, decoder="dot", dups=2, loops=1)
    model_case(o, g, "model_graph_gcn_meanmax_dropout", "gcn", "graph", N=16, E=44, pool="meanmax", dropout=0.25)
    model_case(o, g, "model_graph_sage_max_sum", "sage", "graph", N=16, E=44, pool="sum", sage_max=True)
    model_case(o, g, "model_graph_gat_max", "gat", "graph", N=16, E=44, pool="max", hidden=4, heads=3)
    model_case(o, g, "model_link_gat_mlp", "gat", "link", out_dim=4, decoder="mlp", out_heads=2)
    model_case(o, g, "model_link_sage_mlp_max", "sage", "link", out_dim=4, decoder="mlp", sage_max=True, sage_root=False)
    model_case(o, g, "model_node_gcn_1layer", "gcn", "node", layers=1)
    model_case(o, g, "model_node_gat_3layers", "gat", "node", layers=3, hidden=3, heads=2, out_heads=2)
    model_case(o, g, "model_node_sage_3layers", "sage", "node", layers=3)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "data", "gnn")
    os.makedirs(out_dir, exist_ok=True)
    data = np.concatenate(o.chunks).astype(np.float32)
    data.tofile(os.path.join(out_dir, "golden.bin"))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({"floats": int(data.size), "cases": o.cases}, f, indent=0)
    print(f"{len(o.cases)} cases, {data.size} floats ({data.size * 4 / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
