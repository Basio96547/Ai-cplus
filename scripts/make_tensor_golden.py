#!/opt/aic_ref/bin/python
"""Golden data for the "tensor" op family (tests/test_tensor.cpp, tests/test_tensor_gpu.cpp).

Every case runs the op in float64 PyTorch (torch.autograd for the gradients) on float32 inputs that are stored
exactly, so the C++ side sees the same numbers. Writes tests/data/tensor/data.bin (little-endian float32, all arrays
back to back) and tests/data/tensor/index.json:
  {"arrays": {name: [offset_in_floats, shape]},
   "cases":  [{"name", "op", "args", "in": [array names], "out": name, "dy": name|null, "grad": [name|null per input]}]}
Run:  /opt/aic_ref/bin/python scripts/make_tensor_golden.py        (inputs are seeded: the output is reproducible)
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "tensor")

arrays = {}   # name -> float32 ndarray
cases = []
_seed = [1000]


def rng():
    _seed[0] += 1
    return np.random.RandomState(_seed[0])


def randn(*shape, scale=1.0):
    return (rng().randn(*shape) * scale).astype(np.float32)


def positive(*shape):
    return (0.3 + np.abs(rng().randn(*shape))).astype(np.float32)


def store(name, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    if name in arrays:
        assert arrays[name].shape == a.shape and np.array_equal(arrays[name], a), name
    arrays[name] = a
    return name


def T(a, grad=False):
    return torch.tensor(a, dtype=torch.float64, requires_grad=grad)


def add_case(name, op, args, inputs, fn, differentiable=None):
    """inputs: list of (array name, float32 array). fn(*float64 tensors) -> float64 tensor."""
    if differentiable is None:
        differentiable = [True] * len(inputs)
    ts = [T(a, d) for (_, a), d in zip(inputs, differentiable)]
    y = fn(*ts)
    case = {"name": name, "op": op, "args": args, "in": [], "out": None, "dy": None, "grad": []}
    for (n, a) in inputs:
        case["in"].append(store(n, a))
    case["out"] = store(name + "/y", y.detach().numpy())
    if any(differentiable):
        dy = randn(*y.shape)
        y.backward(T(dy))
        case["dy"] = store(name + "/dy", dy)
        for (n, _), t, d in zip(inputs, ts, differentiable):
            case["grad"].append(store(name + "/d_" + n.split("/")[-1], t.grad.numpy()) if d else None)
    else:
        case["grad"] = [None] * len(inputs)
    cases.append(case)


# ---- activations and elementwise math -------------------------------------------------------------------------
# Exact kink points (-3, 3, the clamp bounds) are included on purpose: the engine follows this PyTorch build there
# (hardswish: 0 at -3 and 1 at 3; hardsigmoid, relu6, clamp: 0 at both ends). Other builds may differ at these points only.
SPECIAL = np.array([-100, -20, -6, -3, -2.9, -1, -0.5, 0, 0.5, 1, 2.9, 3, 3.1, 6, 6.1, 20, 21, 100], dtype=np.float32)
CLAMP_SPECIAL = np.array([-2, -0.5, -0.25, 0, 0.25, 0.75, 0.875, 3], dtype=np.float32)

ACTS = {
    "sigmoid": ({}, lambda x, a: torch.sigmoid(x)),
    "hardsigmoid": ({}, lambda x, a: F.hardsigmoid(x)),
    "hardswish": ({}, lambda x, a: F.hardswish(x)),
    "relu6": ({}, lambda x, a: F.relu6(x)),
    "leaky_relu": ({"slope": 0.01}, lambda x, a: F.leaky_relu(x, a["slope"])),
    "gelu_tanh": ({}, lambda x, a: F.gelu(x, approximate="tanh")),
    "quick_gelu": ({}, lambda x, a: x * torch.sigmoid(1.702 * x)),
    "softplus": ({"beta": 1.0, "threshold": 20.0}, lambda x, a: F.softplus(x, a["beta"], a["threshold"])),
    "elu": ({"alpha": 1.0}, lambda x, a: F.elu(x, a["alpha"])),
    "mish": ({}, lambda x, a: F.mish(x)),
    "neg": ({}, lambda x, a: -x),
    "abs": ({}, lambda x, a: torch.abs(x)),
    "square": ({}, lambda x, a: x * x),
}
POSITIVE_ACTS = {
    "exp": ({}, lambda x, a: torch.exp(x)),
    "log": ({}, lambda x, a: torch.log(x)),
    "sqrt": ({}, lambda x, a: torch.sqrt(x)),
    "rsqrt": ({}, lambda x, a: torch.rsqrt(x)),
}


def gen_activations():
    for op, (args, fn) in ACTS.items():
        for tag, x in (("1", randn(1)), ("7", randn(7, scale=2)), ("4d", randn(2, 3, 4, 5, scale=2)), ("special", SPECIAL)):
            add_case(f"{op}/{tag}", op, args, [(f"{op}/{tag}/x", x)], lambda t, fn=fn, args=args: fn(t, args))
    for op in ("sigmoid", "hardswish", "mish"):  # realistic NCHW activation
        args, fn = ACTS[op]
        add_case(f"{op}/nchw", op, args, [(f"{op}/nchw/x", randn(2, 64, 7, 7, scale=2))], lambda t, fn=fn, args=args: fn(t, args))
    for op, args in (("leaky_relu", {"slope": 0.2}), ("elu", {"alpha": 1.5}), ("softplus", {"beta": 0.5, "threshold": 10.0}), ("softplus", {"beta": 2.0, "threshold": 5.0})):
        fn = ACTS[op][1]
        tag = "_".join(f"{k}{v}" for k, v in args.items())
        add_case(f"{op}/{tag}", op, args, [(f"{op}/{tag}/x", np.concatenate([randn(40, scale=3), SPECIAL]))], lambda t, fn=fn, args=args: fn(t, args))
    for op, (args, fn) in POSITIVE_ACTS.items():
        for tag, x in (("1", positive(1)), ("7", positive(7)), ("4d", positive(2, 3, 4, 5))):
            if op == "exp":
                x = (x - 1.5).astype(np.float32)  # exp of 0.3..4 is fine, shift to cover negatives too
            add_case(f"{op}/{tag}", op, args, [(f"{op}/{tag}/x", x)], lambda t, fn=fn, args=args: fn(t, args))
    for p in (2.0, 3.0, 1.0, 0.0):  # any sign of x: integer powers
        add_case(f"pow_scalar/p{p}", "pow_scalar", {"p": p}, [(f"pow_scalar/p{p}/x", randn(2, 3, 5, scale=1.5))], lambda t, p=p: torch.pow(t, p))
    for p in (0.5, -1.5, 2.5):  # positive x: fractional powers
        add_case(f"pow_scalar/p{p}", "pow_scalar", {"p": p}, [(f"pow_scalar/p{p}/x", positive(2, 3, 5))], lambda t, p=p: torch.pow(t, p))
    for tag, x in (("4d", randn(2, 3, 4, 5, scale=1.5)), ("special", CLAMP_SPECIAL), ("1", np.array([0.5], dtype=np.float32))):
        add_case(f"clamp/{tag}", "clamp", {"lo": -0.5, "hi": 0.75}, [(f"clamp/{tag}/x", x)], lambda t: torch.clamp(t, -0.5, 0.75))
    # same-shape sub / div
    a, b = randn(2, 3, 4, 5), (1.5 + np.abs(randn(2, 3, 4, 5))).astype(np.float32)
    add_case("sub/4d", "sub", {}, [("sub/4d/a", a), ("sub/4d/b", b)], lambda p, q: p - q)
    add_case("div/4d", "div", {}, [("div/4d/a", a), ("div/4d/b", b)], lambda p, q: p / q)
    add_case("sub/1", "sub", {}, [("sub/1/a", randn(1)), ("sub/1/b", randn(1))], lambda p, q: p - q)
    add_case("div/7", "div", {}, [("div/7/a", randn(7)), ("div/7/b", (0.5 + np.abs(randn(7))).astype(np.float32))], lambda p, q: p / q)


# ---- broadcasting binary ops ---------------------------------------------------------------------------------------
BINS = {"badd": lambda p, q: p + q, "bsub": lambda p, q: p - q, "bmul": lambda p, q: p * q, "bdiv": lambda p, q: p / q}


def nonzero(*shape):  # divisor: magnitude in [0.7, 2.5], random sign
    return ((0.7 + 1.8 * rng().rand(*shape)) * np.where(rng().rand(*shape) < 0.5, -1.0, 1.0)).astype(np.float32)


def gen_broadcast():
    pairs = {
        "se": ((2, 64, 7, 7), (2, 64, 1, 1)),        # squeeze-excitation channel scaling
        "bias": ((1, 64, 1, 1), (2, 64, 7, 7)),      # per-channel bias / scale (operand order swapped)
        "row": ((5,), (3, 5)),
        "scalar_l": ((1,), (2, 3, 4, 5)),
        "scalar_r": ((2, 3, 4, 5), (1,)),
        "outer": ((3, 1, 5), (1, 4, 1)),
        "mat": ((4, 1), (1, 3)),
        "rank": ((7,), (2, 3, 7)),
        "five_d": ((2, 1, 4, 1, 3), (1, 5, 1, 2, 1)),
        "same": ((2, 3, 4, 5), (2, 3, 4, 5)),
        "mask": ((2, 4, 5, 5), (1, 1, 5, 5)),        # attention scores + mask
        "attn_scale": ((2, 4, 5, 5), (1,)),
    }
    for tag, (sa, sb) in pairs.items():
        a = randn(*sa)
        b = randn(*sb)
        bd = nonzero(*sb)
        for op, fn in BINS.items():
            if tag in ("se", "bias") or op in ("badd", "bmul") or tag in ("row", "outer", "five_d", "scalar_l", "scalar_r", "mat", "rank", "same"):
                bb = bd if op == "bdiv" else b
                add_case(f"{op}/{tag}", op, {}, [(f"bc/{tag}/a", a), (f"bc/{tag}/{'bd' if op == 'bdiv' else 'b'}", bb)], fn)
    # divisor that is the *left* operand shape-wise: a / b with the broadcast operand being the dividend
    a, b = randn(1, 6, 1, 1), nonzero(2, 6, 3, 3)
    add_case("bdiv/bias_num", "bdiv", {}, [("bc/bias_num/a", a), ("bc/bias_num/b", b)], BINS["bdiv"])
    # frozen operand: only `a` gets a gradient
    a, b = randn(2, 3, 4), randn(3, 1)
    add_case("bmul/frozen_b", "bmul", {}, [("bc/frozen/a", a), ("bc/frozen/b", b)], BINS["bmul"], differentiable=[True, False])
    add_case("expand/lead", "expand", {"shape": [2, 3, 4, 5]}, [("expand/lead/x", randn(3, 1, 5))], lambda t: t.expand(2, 3, 4, 5))
    add_case("expand/scalar", "expand", {"shape": [2, 3]}, [("expand/scalar/x", randn(1))], lambda t: t.expand(2, 3))
    add_case("expand/col", "expand", {"shape": [4, 6]}, [("expand/col/x", randn(4, 1))], lambda t: t.expand(4, 6))


# ---- shape ops ----------------------------------------------------------------------------------------------------------
def gen_shape():
    for tag, shape, perm in (("nchw_nhwc", (2, 64, 7, 7), [0, 2, 3, 1]), ("swap_hw", (2, 3, 4, 5), [0, 1, 3, 2]),
                             ("t2d", (7, 13), [1, 0]), ("d3a", (3, 4, 5), [2, 0, 1]), ("d3b", (3, 4, 5), [1, 2, 0]),
                             ("d5a", (2, 3, 4, 5, 2), [4, 2, 0, 3, 1]), ("d5b", (2, 3, 4, 5, 2), [0, 2, 1, 4, 3]),
                             ("d5shuffle", (2, 3, 4, 5, 2), [0, 2, 1, 3, 4]), ("id1", (7,), [0]), ("neg_axes", (2, 3, 4), [-1, 0, 1])):
        add_case(f"permute/{tag}", "permute", {"perm": perm}, [(f"permute/{tag}/x", randn(*shape))], lambda t, perm=perm: t.permute(*perm))
    for tag, shapes, axis in (("channel", [(2, 3, 4, 5), (2, 5, 4, 5)], 1), ("last3", [(2, 3, 4, 1), (2, 3, 4, 5), (2, 3, 4, 7)], 3),
                              ("neg_axis", [(2, 3, 4), (2, 3, 6)], -1), ("axis0", [(1, 7), (2, 7), (3, 7)], 0), ("d1", [(3,), (5,)], 0),
                              ("single", [(2, 5)], 1), ("d5", [(2, 2, 3, 2, 2), (2, 2, 3, 2, 3)], 4), ("middle", [(2, 1, 3), (2, 4, 3), (2, 2, 3)], 1)):
        ins = [(f"concat/{tag}/x{i}", randn(*s)) for i, s in enumerate(shapes)]
        add_case(f"concat/{tag}", "concat", {"axis": axis}, ins, lambda *ts, axis=axis: torch.cat(ts, dim=axis))
    for tag, shape, axis, start, length in (("c", (2, 3, 4, 5), 1, 1, 2), ("last1", (2, 3, 4, 5), 3, 0, 1), ("h", (2, 3, 4, 5), 2, 3, 1), ("n", (2, 3, 4, 5), 0, 1, 1),
                                            ("vec", (10,), 0, 3, 5), ("neg_axis", (2, 3, 4, 5), -1, 2, 3), ("full", (4, 3), 0, 0, 4), ("nchw", (2, 64, 7, 7), 1, 16, 32)):
        add_case(f"slice/{tag}", "slice", {"axis": axis, "start": start, "length": length}, [(f"slice/{tag}/x", randn(*shape))],
                 lambda t, axis=axis, start=start, length=length: t.narrow(axis, start, length))
    for tag, shape, pads, value in (("hw", (2, 3, 4, 5), [[0, 0], [0, 0], [1, 1], [2, 0]], 0.0), ("all", (2, 3, 4, 5), [[1, 2], [0, 1], [0, 0], [3, 3]], -1.5),
                                    ("vec", (7,), [[2, 3]], 0.5), ("conv", (1, 16, 7, 7), [[0, 0], [0, 0], [1, 1], [1, 1]], 0.0), ("d5", (2, 2, 3, 2, 2), [[0, 1], [1, 0], [0, 0], [2, 1], [1, 2]], 2.0),
                                    ("none", (3, 4), [[0, 0], [0, 0]], 1.0)):
        flat = [p for pair in reversed(pads) for p in pair[::1]]  # F.pad wants (last_lo, last_hi, ..., first_lo, first_hi)
        add_case(f"pad_const/{tag}", "pad_const", {"pads": pads, "value": value}, [(f"pad_const/{tag}/x", randn(*shape))],
                 lambda t, flat=flat, value=value: F.pad(t, flat, mode="constant", value=value))
    for tag, shape, axis in (("a0", (2, 3, 4, 5), 0), ("a2", (2, 3, 4, 5), 2), ("last", (2, 3, 4, 5), -1), ("vec", (7,), 0), ("one", (3, 1), 1)):
        add_case(f"flip/{tag}", "flip", {"axis": axis}, [(f"flip/{tag}/x", randn(*shape))], lambda t, axis=axis: torch.flip(t, [axis]))
    for tag, shape, shift, axis in (("pos", (2, 5, 3), 2, 1), ("neg", (2, 5, 3), -1, 1), ("big", (2, 5, 3), 7, 1), ("last", (3, 4), 1, -1), ("zero", (4,), 0, 0), ("a0", (6, 2), 4, 0)):
        add_case(f"roll/{tag}", "roll", {"shift": shift, "axis": axis}, [(f"roll/{tag}/x", randn(*shape))], lambda t, shift=shift, axis=axis: torch.roll(t, shift, axis))


# ---- reductions, softmax, cumsum ---------------------------------------------------------------------------------
REDS = {
    "reduce_sum": lambda t, ax, k: t.sum(dim=ax, keepdim=k) if ax else (t.sum().reshape([1] * t.dim()) if k else t.sum().reshape(1)),
    "reduce_mean": lambda t, ax, k: t.mean(dim=ax, keepdim=k) if ax else (t.mean().reshape([1] * t.dim()) if k else t.mean().reshape(1)),
    "reduce_max": lambda t, ax, k: torch.amax(t, dim=ax, keepdim=k) if ax else (t.max().reshape([1] * t.dim()) if k else t.max().reshape(1)),
    "reduce_min": lambda t, ax, k: torch.amin(t, dim=ax, keepdim=k) if ax else (t.min().reshape([1] * t.dim()) if k else t.min().reshape(1)),
}


def gen_reductions():
    x4 = randn(2, 3, 4, 5)
    xn = randn(2, 64, 7, 7)
    lasts = {n: randn(3, n) for n in (1, 7, 1000)}
    for op, fn in REDS.items():
        for axes in ([0], [1], [2], [3], [-1], [1, 2], [0, 3], [0, 2, 3], []):
            for keep in (False, True):
                tag = "all" if not axes else "_".join(str(a) for a in axes)
                tag += "_keep" if keep else ""
                add_case(f"{op}/4d_{tag}", op, {"axes": axes, "keepdim": keep}, [(f"red/4d", x4)], lambda t, fn=fn, axes=axes, keep=keep: fn(t, axes, keep))
    for op, fn in REDS.items():
        for n in (1, 7, 1000):
            add_case(f"{op}/last{n}", op, {"axes": [-1], "keepdim": False}, [(f"red/last{n}", lasts[n])], lambda t, fn=fn: fn(t, [-1], False))
        add_case(f"{op}/gap", op, {"axes": [2, 3], "keepdim": True}, [("red/nchw", xn)], lambda t, fn=fn: fn(t, [2, 3], True))
        add_case(f"{op}/bn", op, {"axes": [0, 2, 3], "keepdim": False}, [("red/nchw", xn)], lambda t, fn=fn: fn(t, [0, 2, 3], False))
    for axes, keep, unb in (([1], False, False), ([2, 3], True, False), ([0], False, True), ([], False, False), ([-1], True, True)):
        tag = "_".join(str(a) for a in axes) or "all"
        add_case(f"var/{tag}_{int(keep)}{int(unb)}", "var", {"axes": axes, "keepdim": keep, "unbiased": unb}, [("red/4d", x4)],
                 lambda t, axes=axes, keep=keep, unb=unb: (torch.var(t, dim=axes, unbiased=unb, keepdim=keep) if axes else torch.var(t, unbiased=unb).reshape([1] * t.dim() if keep else [1])))
    for n in (7, 1000):
        add_case(f"var/last{n}", "var", {"axes": [-1], "keepdim": False, "unbiased": True}, [(f"red/last{n}", lasts[n])],
                 lambda t: torch.var(t, dim=-1, unbiased=True))
    for axis in (0, 1, 3):
        add_case(f"reduce_argmax/a{axis}", "reduce_argmax", {"axes": [axis], "keepdim": False}, [("red/4d", x4)],
                 lambda t, axis=axis: torch.argmax(t, dim=axis).to(torch.float64), differentiable=[False])
    add_case("reduce_argmax/last1000", "reduce_argmax", {"axes": [-1], "keepdim": True}, [("red/last1000", lasts[1000])],
             lambda t: torch.argmax(t, dim=-1, keepdim=True).to(torch.float64), differentiable=[False])
    # softmax / log_softmax
    cases_sm = (("len1", (4, 1), 1.0), ("len7", (3, 7), 1.0), ("len1000", (2, 1000), 1.0), ("4d", (2, 3, 4, 5), 1.0), ("vec", (13,), 1.0),
                ("huge", (2, 1000), 1e4), ("huge_small", (3, 7), 1e4), ("len16", (5, 16), 1.0), ("len17", (5, 17), 1.0), ("len64", (3, 64), 1.0), ("len65", (3, 65), 1.0))
    for tag, shape, sc in cases_sm:
        x = randn(*shape, scale=sc)
        add_case(f"softmax/{tag}", "softmax", {}, [(f"sm/{tag}", x)], lambda t: torch.softmax(t, dim=-1))
        add_case(f"log_softmax/{tag}", "log_softmax", {}, [(f"sm/{tag}", x)], lambda t: torch.log_softmax(t, dim=-1))
    # attention-style masked softmax: scores + causal mask (-1e9, finite: no -inf), mask is a frozen input
    mask = np.triu(np.full((5, 5), -1e9, dtype=np.float32), k=1).reshape(1, 1, 5, 5)
    add_case("masked_softmax/causal", "masked_softmax", {}, [("ms/scores", randn(2, 4, 5, 5)), ("ms/mask", mask)],
             lambda s, m: torch.softmax(s + m, dim=-1), differentiable=[True, False])
    for axis, rev in ((0, False), (1, False), (2, True), (3, False), (3, True), (-1, True)):
        add_case(f"cumsum/a{axis}_{int(rev)}", "cumsum", {"axis": axis, "reverse": rev}, [("red/4d", x4)],
                 lambda t, axis=axis, rev=rev: (torch.flip(torch.cumsum(torch.flip(t, [axis]), axis), [axis]) if rev else torch.cumsum(t, axis)))
    add_case("cumsum/last1000", "cumsum", {"axis": -1, "reverse": False}, [("red/last1000", lasts[1000])], lambda t: torch.cumsum(t, -1))
    add_case("cumsum/vec", "cumsum", {"axis": 0, "reverse": False}, [("cs/vec", randn(7))], lambda t: torch.cumsum(t, 0))


# ---- composed blocks ----------------------------------------------------------------------------------------------
def gen_composed():
    N, C, H, W, R = 2, 64, 7, 7, 4

    def se(x, w1, b1, w2, b2):  # MobileNetV3-style squeeze-excitation: mean -> fc -> relu -> fc -> hardsigmoid -> scale
        s = x.mean(dim=(2, 3))
        g = F.hardsigmoid(torch.relu(s @ w1 + b1) @ w2 + b2)
        return x * g[:, :, None, None]
    add_case("se_block", "se_block", {"n": N, "c": C, "h": H, "w": W, "r": R},
             [("se/x", randn(N, C, H, W)), ("se/w1", randn(C, R, scale=0.3)), ("se/b1", randn(R, scale=0.3)), ("se/w2", randn(R, C, scale=0.3)), ("se/b2", randn(C, scale=0.3))], se)
    groups = 3

    def shuffle(x):
        n, c, h, w = x.shape
        return x.reshape(n, groups, c // groups, h, w).transpose(1, 2).reshape(n, c, h, w)
    add_case("channel_shuffle", "channel_shuffle", {"groups": groups}, [("cs/x", randn(2, 12, 5, 5))], shuffle)


def main():
    torch.manual_seed(0)
    gen_activations()
    gen_broadcast()
    gen_shape()
    gen_reductions()
    gen_composed()
    os.makedirs(OUT, exist_ok=True)
    index = {"arrays": {}, "cases": cases}
    off = 0
    with open(os.path.join(OUT, "data.bin"), "wb") as f:
        for name, a in arrays.items():
            index["arrays"][name] = [off, list(a.shape)]
            f.write(a.astype("<f4").tobytes())
            off += a.size
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(f"{len(cases)} cases, {len(arrays)} arrays, {off * 4 / 1e6:.2f} MB of data -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
