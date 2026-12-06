#!/opt/aic_ref/bin/python
"""Golden fixtures of the index op family (gather_rows, scatter_add, index_add_rows, segment_softmax, segment_max,
masked_fill, where) computed with PyTorch in float64 (torch.autograd for every gradient).

    /opt/aic_ref/bin/python scripts/make_index_golden.py        (from the repo root)

writes tests/data/index/manifest.json + golden.bin (float32, < 3 MB). tests/test_index.cpp (CPU executor) and
tests/test_index_gpu.cpp (OpenCL executor) load them; the C++ side needs no Python.

Every case is   y = op(x ...)   followed by   loss = mean((y - target)^2)   exactly like the C++ graph
(mse(op(...), target)), so the stored gradients are d loss / d (the differentiable inputs).

Conventions that PyTorch has no direct equivalent for are written out explicitly here:
  * ids < 0 are padding: gather gives a zero row, scatter / segment ops skip the entry.
  * a segment whose scores are all -inf (fully masked) gets softmax 0, not NaN.
  * segment_max of an empty segment is 0. Its gradient is torch's own scatter_reduce("amax") gradient: entries that tie for the
    maximum of a (segment, column) share it EVENLY (dy / number of tied entries), the convention PyG's max aggregation inherits.
    The random cases have no ties; the "ties" cases at the end of the file (quantised values, a heavy segment) pin the convention.
The reference for each op is torch's own primitive (index_select / index_add / scatter_reduce / softmax) where one
exists; the explicit torch loops below are cross-checked against it inside this script (see self_check()).

"Hub" cases are procedural: their inputs are not stored, only the outputs, because the inputs are regenerated bit-exactly
in C++ from the counter-based hash below (hash32 / val). Large gradients are stored sampled (every `stride`-th element).
"""
import json
import os

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
M32 = 0xFFFFFFFF


def hash32(i, salt):
    """lowbias32 of (i, salt), vectorised over uint64 arrays; the same arithmetic as tests/test_index.cpp."""
    x = (np.asarray(i, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(salt * 0x85EBCA6B + 0x1234567)) & np.uint64(M32)
    x ^= x >> np.uint64(16); x = (x * np.uint64(0x7FEB352D)) & np.uint64(M32)
    x ^= x >> np.uint64(15); x = (x * np.uint64(0x846CA68B)) & np.uint64(M32)
    x ^= x >> np.uint64(16)
    return x


def val(i, salt, scale=1.0):
    """Uniform in [-1, 1) * scale with 24 significant bits: exactly representable in float32 and float64."""
    h = hash32(i, salt)
    return ((h >> np.uint64(8)).astype(np.float64) - 8388608.0) / 8388608.0 * scale


def hub_rows(E, n, hub, salt):
    """Entry e goes to the hub unless e % 5 == 0 (80 % of the entries), else to a hashed row."""
    e = np.arange(E, dtype=np.uint64)
    other = (hash32(e, salt) % np.uint64(n)).astype(np.int64)
    return np.where(e % np.uint64(5) != 0, hub, other).astype(np.int64)


class Out:
    def __init__(self):
        self.chunks, self.cases, self.pos = [], [], 0

    def arr(self, a):
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float32)).reshape(-1)
        rec = [self.pos, int(a.size)]
        self.chunks.append(a)
        self.pos += a.size
        return rec

    def case(self, name, op, dims, arrays, **extra):
        c = {"name": name, "op": op, "dims": dims, "arrays": {k: self.arr(v) for k, v in arrays.items()}}
        c.update(extra)
        self.cases.append(c)


def f64(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float32).astype(np.float64))


# ---- the reference ops, in float64 --------------------------------------------------------------------------------
def t_gather(x, idx):
    valid = (idx >= 0).to(x.dtype)[:, None]
    return x[idx.clamp(min=0)] * valid


def t_scatter(src, idx, n_out):
    ok = idx >= 0
    return torch.zeros(n_out, src.shape[1]).index_add(0, idx[ok], src[ok])


def t_segsoftmax(x, seg, n):
    ok = (seg >= 0).nonzero().flatten()
    xv, sv = x[ok], seg[ok]
    H = x.shape[1]
    mx = torch.full((n, H), float("-inf")).scatter_reduce(0, sv[:, None].expand(-1, H), xv.detach(), "amax", include_self=True)
    m = mx[sv]
    masked = torch.isinf(xv) | torch.isinf(m)  # -inf entries and fully masked segments contribute 0
    e = torch.where(masked, torch.zeros_like(xv), torch.exp(torch.where(masked, torch.zeros_like(xv), xv - m)))
    z = torch.zeros(n, H).index_add(0, sv, e)
    zz = z[sv]
    yv = torch.where(zz > 0, e / zz.clamp(min=1e-300), torch.zeros_like(e))
    return torch.zeros_like(x).index_put((ok,), yv)


def segmax_arg(src, seg, n):
    """First (lowest entry id) maximal entry of each (segment, column); -1 for empty segments (used for the VALUES only)."""
    s, sg = src.detach().numpy(), seg.numpy()
    arg = -np.ones((n, s.shape[1]), dtype=np.int64)
    for e in range(s.shape[0]):
        if sg[e] < 0:
            continue
        a = arg[sg[e]]
        better = (a < 0) | (s[e] > s[np.maximum(a, 0), np.arange(s.shape[1])])
        arg[sg[e]] = np.where(better, e, a)
    return torch.from_numpy(arg)


def t_segmax(src, seg, n):
    """torch's own amax scatter_reduce: ties share the gradient evenly, an empty segment gives 0, padding (id < 0) is skipped.

    The accumulator starts at -inf with include_self=True. (With the zero start and include_self=False that PyG's scatter uses, torch
    counts the zero start as one more tied entry whenever the maximum is exactly 0 and hands each real entry dy / (ties + 1): a torch
    quirk that this reference deliberately does not reproduce.)"""
    ok = seg >= 0
    F = src.shape[1]
    y = torch.full((n, F), float("-inf")).scatter_reduce(0, seg[ok][:, None].expand(-1, F), src[ok], "amax", include_self=True)
    return torch.where(torch.isinf(y), torch.zeros_like(y), y)


def t_segmax_values(src, seg, n):
    """The same values from the explicit first-argmax loop (cross-check of t_segmax, which has no loop)."""
    arg = segmax_arg(src, seg, n)
    cols = torch.arange(src.shape[1])[None, :].expand(n, -1)
    return src[arg.clamp(min=0), cols] * (arg >= 0).to(src.dtype)


def self_check():
    """The explicit loops above agree with torch's own primitives (run once, fails loudly)."""
    g = torch.Generator().manual_seed(5)
    n, E, F = 7, 60, 5
    x = torch.randn(E, F, generator=g)
    seg = torch.randint(0, n, (E,), generator=g)
    seg[::9] = -1
    ok = seg >= 0
    # softmax against torch.softmax over each group
    y = t_segsoftmax(x, seg, n)
    for s in range(n):
        for h in range(F):
            sel = (seg == s).nonzero().flatten()
            if len(sel):
                assert torch.allclose(y[sel, h], torch.softmax(x[sel, h], 0))
    # max against scatter_reduce(amax)
    ref = torch.zeros(n, F).scatter_reduce(0, seg[ok][:, None].expand(-1, F), x[ok], "amax", include_self=False)  # values only
    assert torch.allclose(t_segmax(x, seg, n), ref)
    assert torch.equal(t_segmax(x, seg, n), t_segmax_values(x, seg, n))
    # ties share the gradient evenly: two equal maxima in one column get half of dy each, a lone third entry gets nothing
    for top in (3.0, 0.0, -2.0):  # including a maximum of exactly 0, where torch's zero-start variant miscounts
        xt = torch.tensor([[top - 1.0], [top], [top], [top - 2.0]], requires_grad=True)
        t_segmax(xt, torch.tensor([0, 0, 0, 0]), 2).sum().backward()
        assert torch.equal(xt.grad, torch.tensor([[0.0], [0.5], [0.5], [0.0]])), top
    # gather / scatter against index_select / index_add_
    idx = torch.randint(0, n, (E,), generator=g)
    table = torch.randn(n, F, generator=g)
    assert torch.equal(t_gather(table, idx), torch.index_select(table, 0, idx))
    ref = torch.zeros(n, F)
    ref.index_add_(0, idx, x)
    assert torch.allclose(t_scatter(x, idx, n), ref)


def loss_and_grads(y, target, params):
    loss = ((y - target) ** 2).mean() if y.numel() else y.sum()
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return [torch.zeros_like(p) if gr is None else gr for p, gr in zip(params, grads)]


def rand32(rng, *shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def main():
    self_check()
    rng = np.random.default_rng(20240607)
    out = Out()

    # ---------------- gather_rows ----------------
    for (N, E, F, pad) in [(1, 5, 1, 0), (1, 1, 7, 0), (3, 500, 64, 0), (17, 40, 129, 0), (50, 60, 7, 1), (9, 33, 1, 0)]:
        x = rand32(rng, N, F)
        idx = rng.integers(0, N, E).astype(np.float32)
        if pad:
            idx[::7] = -1
        t = rand32(rng, E, F)
        xt = f64(x).requires_grad_()
        y = t_gather(xt, torch.from_numpy(idx.astype(np.int64)))
        (dx,) = loss_and_grads(y, f64(t), [xt])
        out.case(f"gather_rows N{N} E{E} F{F}{' pad' if pad else ''}", "gather_rows", {"N": N, "E": E, "F": F},
                 {"x": x, "idx": idx, "target": t, "y": y.detach(), "dx": dx})

    # ---------------- scatter_add ----------------
    for (E, n_out, F, pad) in [(5, 1, 1, 0), (0, 3, 7, 0), (600, 5, 64, 0), (40, 17, 129, 0), (30, 10, 7, 1), (257, 4, 3, 0), (1000, 2, 1, 0)]:
        src = rand32(rng, E, F)
        idx = rng.integers(0, n_out, E).astype(np.float32)
        if pad and E:
            idx[::4] = -1
        t = rand32(rng, n_out, F)
        st = f64(src).requires_grad_()
        y = t_scatter(st, torch.from_numpy(idx.astype(np.int64)), n_out)
        (dsrc,) = loss_and_grads(y, f64(t), [st])
        out.case(f"scatter_add E{E} n{n_out} F{F}{' pad' if pad else ''}", "scatter_add", {"E": E, "n": n_out, "F": F},
                 {"src": src, "idx": idx, "target": t, "y": y.detach(), "dsrc": dsrc})

    # ---------------- index_add_rows (torch index_add_ with a base) ----------------
    for (N, E, F) in [(9, 30, 7), (1, 4, 129)]:
        base, src = rand32(rng, N, F), rand32(rng, E, F)
        idx = rng.integers(0, N, E).astype(np.float32)
        t = rand32(rng, N, F)
        bt, st = f64(base).requires_grad_(), f64(src).requires_grad_()
        y = bt.index_add(0, torch.from_numpy(idx.astype(np.int64)), st)
        db, dsrc = loss_and_grads(y, f64(t), [bt, st])
        out.case(f"index_add_rows N{N} E{E} F{F}", "index_add_rows", {"N": N, "E": E, "F": F},
                 {"base": base, "src": src, "idx": idx, "target": t, "y": y.detach(), "dbase": db, "dsrc": dsrc})

    # ---------------- segment_softmax ----------------
    for (E, H, n, pad, scale) in [(1, 1, 1, 0, 1.0), (200, 8, 13, 0, 1.0), (60, 4, 17, 1, 1.0), (50, 3, 1, 0, 1.0), (129, 1, 9, 0, 30.0), (90, 7, 64, 1, 5.0)]:
        x = rand32(rng, E, H, scale=scale)
        seg = rng.integers(0, n, E).astype(np.float32)
        if pad:
            seg[::5] = -1
        t = rand32(rng, E, H)
        xt = f64(x).requires_grad_()
        y = t_segsoftmax(xt, torch.from_numpy(seg.astype(np.int64)), n)
        (dx,) = loss_and_grads(y, f64(t), [xt])
        out.case(f"segment_softmax E{E} H{H} n{n}{' pad' if pad else ''}", "segment_softmax", {"E": E, "H": H, "n": n},
                 {"x": x, "seg": seg, "target": t, "y": y.detach(), "dx": dx})

    # ---------------- segment_max ----------------
    for (E, F, n, pad) in [(1, 1, 1, 0), (200, 7, 13, 0), (30, 64, 50, 0), (60, 129, 17, 1), (500, 1, 3, 0), (7, 5, 40, 0)]:
        src = rand32(rng, E, F)
        seg = rng.integers(0, n, E).astype(np.float32)
        if pad:
            seg[::5] = -1
        t = rand32(rng, n, F)
        st = f64(src).requires_grad_()
        y = t_segmax(st, torch.from_numpy(seg.astype(np.int64)), n)
        (dsrc,) = loss_and_grads(y, f64(t), [st])
        out.case(f"segment_max E{E} F{F} n{n}{' pad' if pad else ''}", "segment_max", {"E": E, "F": F, "n": n},
                 {"src": src, "seg": seg, "target": t, "y": y.detach(), "dsrc": dsrc})

    # ---------------- masked_fill (finite value) and where, full masks and row masks ----------------
    for (R, C, rowmask, value) in [(6, 7, 0, -3.5), (6, 7, 1, 2.25), (1, 1, 0, 9.0), (5, 129, 1, 0.5)]:
        x = rand32(rng, R, C)
        mask = (rng.random(R if rowmask else (R, C)) < 0.4).astype(np.float32)
        t = rand32(rng, R, C)
        xt = f64(x).requires_grad_()
        mb = torch.from_numpy(mask.astype(bool))
        mb = mb[:, None].expand(R, C) if rowmask else mb
        y = torch.where(mb, torch.full_like(xt, value), xt)
        (dx,) = loss_and_grads(y, f64(t), [xt])
        out.case(f"masked_fill {R}x{C}{' rowmask' if rowmask else ''}", "masked_fill", {"R": R, "C": C, "rowmask": rowmask, "value": value},
                 {"x": x, "mask": mask, "target": t, "y": y.detach(), "dx": dx})
    for (R, C, rowmask) in [(6, 7, 0), (6, 7, 1), (1, 1, 0), (4, 33, 1)]:
        a, b = rand32(rng, R, C), rand32(rng, R, C)
        mask = (rng.random(R if rowmask else (R, C)) < 0.5).astype(np.float32)
        t = rand32(rng, R, C)
        at, bt = f64(a).requires_grad_(), f64(b).requires_grad_()
        mb = torch.from_numpy(mask.astype(bool))
        mb = mb[:, None].expand(R, C) if rowmask else mb
        y = torch.where(mb, at, bt)
        da, db = loss_and_grads(y, f64(t), [at, bt])
        out.case(f"where {R}x{C}{' rowmask' if rowmask else ''}", "where", {"R": R, "C": C, "rowmask": rowmask},
                 {"a": a, "b": b, "mask": mask, "target": t, "y": y.detach(), "da": da, "db": db})

    # ---------------- GAT-style masked attention: segment_softmax(masked_fill(scores, mask, -inf)) ----------------
    for (E, H, n) in [(48, 4, 10), (25, 1, 25)]:
        x = rand32(rng, E, H)
        seg = rng.integers(0, n, E).astype(np.float32)
        mask = (rng.random((E, H)) < 0.35).astype(np.float32)
        mask[seg == 0] = 1.0  # segment 0 is fully masked: its output must be exactly 0, not NaN
        t = rand32(rng, E, H)
        xt = f64(x).requires_grad_()
        masked = torch.where(torch.from_numpy(mask.astype(bool)), torch.full_like(xt, float("-inf")), xt)
        y = t_segsoftmax(masked, torch.from_numpy(seg.astype(np.int64)), n)
        (dx,) = loss_and_grads(y, f64(t), [xt])
        out.case(f"masked_softmax E{E} H{H} n{n}", "masked_softmax", {"E": E, "H": H, "n": n},
                 {"x": x, "seg": seg, "mask": mask, "target": t, "y": y.detach(), "dx": dx})

    # ---------------- hub cases: 125 000 entries, 100 000 of them into one row ----------------
    E = 125000
    for (op, n, F, hub, stride) in [("scatter_add", 500, 1, 123, 1), ("scatter_add", 40, 7, 5, 211), ("scatter_add", 24, 129, 17, 4099),
                                    ("segment_softmax", 200, 1, 77, 13), ("segment_softmax", 33, 4, 8, 97), ("segment_max", 300, 1, 99, 1),
                                    ("segment_max", 20, 7, 3, 211)]:
        rows = hub_rows(E, n, hub, 7)
        k = np.arange(E * F, dtype=np.uint64)
        scale = 4.0 if op == "segment_softmax" else 1.0  # a power of two keeps every value exact in float32
        x = val(k, 11, scale).reshape(E, F)
        tshape = (E, F) if op == "segment_softmax" else (n, F)
        t = val(np.arange(tshape[0] * tshape[1], dtype=np.uint64), 13).reshape(tshape)
        xt = torch.from_numpy(x.copy()).requires_grad_()
        ri = torch.from_numpy(rows)
        if op == "scatter_add":
            y = t_scatter(xt, ri, n)
        elif op == "segment_softmax":
            y = t_segsoftmax(xt, ri, n)
        else:
            y = t_segmax(xt, ri, n)
        (dx,) = loss_and_grads(y, torch.from_numpy(t), [xt])
        yv = y.detach().numpy().reshape(-1)
        ys = yv if op != "segment_softmax" else yv[::stride]
        out.case(f"hub {op} E{E} n{n} F{F}", "hub_" + op, {"E": E, "n": n, "F": F, "hub": hub, "stride": stride},
                 {"y": ys if op == "segment_softmax" else yv, "dx_s": dx.numpy().reshape(-1)[::stride]},
                 hub_degree=int((rows == hub).sum()))

    # ---------------- segment_max with ties: the gradient of a tie is shared evenly (torch scatter_reduce amax) ----------------
    # quantised values make ties in most (segment, column) pairs; the last case has one segment of 2000 entries (longer than the
    # 256-entry chunk of the OpenCL kernels, so a tie that straddles several chunks is merged) and one empty segment.
    for (E, F, n, pad, levels, heavy) in [(40, 6, 7, 0, 3, 0), (60, 5, 9, 1, 2, 0), (24, 1, 3, 0, 4, 0), (2300, 3, 5, 1, 4, 1)]:
        src = (rng.integers(0, levels, (E, F)) * 0.5 - 0.5).astype(np.float32)
        seg = rng.integers(0, n - 1, E).astype(np.float32)  # segment n-1 stays empty
        if heavy:
            seg[:2000] = 0.0
        if pad:
            seg[::5] = -1
        t = rand32(rng, n, F)
        st = f64(src).requires_grad_()
        y = t_segmax(st, torch.from_numpy(seg.astype(np.int64)), n)
        (dsrc,) = loss_and_grads(y, f64(t), [st])
        out.case(f"segment_max ties E{E} F{F} n{n}{' pad' if pad else ''}", "segment_max", {"E": E, "F": F, "n": n},
                 {"src": src, "seg": seg, "target": t, "y": y.detach(), "dsrc": dsrc})

    data = np.concatenate(out.chunks)
    here = os.path.dirname(os.path.abspath(__file__))
    dest = os.path.join(here, "..", "tests", "data", "index")
    os.makedirs(dest, exist_ok=True)
    data.tofile(os.path.join(dest, "golden.bin"))
    with open(os.path.join(dest, "manifest.json"), "w") as f:
        json.dump({"note": "see scripts/make_index_golden.py", "floats": int(data.size), "cases": out.cases}, f, indent=0)
    print(f"{len(out.cases)} cases, {data.size * 4 / 1e6:.2f} MB of float32")


if __name__ == "__main__":
    main()
