#!/opt/aic_ref/bin/python
"""Reference values of the CTC loss (tests/test_ctc.cpp, tests/test_ctc_gpu.cpp), from REAL PyTorch in float64.

Each case is one batch passed to torch.nn.functional.ctc_loss (float64, CPU) with random logits -> log_softmax -> loss, for
  reduction in {none, mean, sum}, zero_infinity in {False, True}, random blank index, random per-sample input / target lengths
  (garbage frames beyond the input length, garbage ids in the target padding), repeated labels (a blank is required between
  equal neighbours), targets longer than the input (infinite loss), empty targets, T = 1.
Stored per case: logits (float32-rounded), targets, input / target lengths, the loss as torch returns it (value, and the
per-sample losses of reduction='none'), the gradient w.r.t. the logits (torch autograd through log_softmax, with the upstream
weight w_b for reduction none), and `dfree` = the gradient w.r.t. the log-probabilities treated as FREE variables, taken from
an independent float64 reference (a plain probability-space alpha recursion differentiated by autograd) which is also asserted
against torch itself here. Cases whose loss is infinite and zero_infinity is False have no meaningful gradient in torch (NaN):
their gradients are not stored.
Output: tests/data/ctc/golden.bin (float32) + golden.json.   /opt/aic_ref/bin/python scripts/make_ctc_golden.py
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "ctc")
torch.set_default_dtype(torch.float64)
rng = np.random.RandomState(4242)

parts, total, cases = [], 0, []


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def put(entry, key, v):
    global total
    a = v.detach().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
    a = np.ascontiguousarray(a, dtype=np.float32)
    entry["t"][key] = {"shape": list(a.shape), "off": total}
    parts.append(a.reshape(-1))
    total += a.size


def naive_nll(lp, target, blank):
    """-log p(target | lp) by the alpha recursion in probability space (lp: [T,C] float64 tensor with grad). inf if impossible."""
    T = lp.shape[0]
    ext = [blank]
    for c in target:
        ext += [c, blank]
    Sp = len(ext)
    if T == 0:
        return torch.tensor(0.0 if len(target) == 0 else math.inf)
    y = lp.exp()
    alpha = torch.zeros(Sp)
    alpha = alpha.clone()
    a = [torch.zeros(()) for _ in range(Sp)]
    a[0] = y[0, blank]
    if Sp > 1:
        a[1] = y[0, ext[1]]
    for t in range(1, T):
        n = []
        for s in range(Sp):
            v = a[s]
            if s >= 1:
                v = v + a[s - 1]
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                v = v + a[s - 2]
            n.append(v * y[t, ext[s]])
        a = n
    p = a[Sp - 1] + (a[Sp - 2] if Sp > 1 else 0.0)
    return -torch.log(p) if float(p.detach()) > 0 else torch.tensor(math.inf)


def make_case(name, B, T, C, S, blank, reduction, zero_inf, in_lens=None, tg_lens=None, targets=None, scale=1.5, check_free=True):
    logits = torch.tensor(f32(rng.randn(B, T, C) * scale), requires_grad=True)
    if in_lens is None:
        in_lens = [int(rng.randint(1, T + 1)) for _ in range(B)]
    if tg_lens is None:
        tg_lens = [int(rng.randint(0, S + 1)) for _ in range(B)]
    nonblank = [c for c in range(C) if c != blank]
    if targets is None:
        targets = np.zeros((B, S), dtype=np.int64)
        for b in range(B):
            targets[b] = rng.choice(nonblank, size=S)  # padding is random garbage too
    targets = np.asarray(targets, dtype=np.int64)
    lp = logits.log_softmax(-1)
    lp_tnc = lp.permute(1, 0, 2).contiguous()
    il = torch.tensor(in_lens, dtype=torch.long)
    tl = torch.tensor(tg_lens, dtype=torch.long)
    tgt = torch.tensor(targets)
    per = F.ctc_loss(lp_tnc, tgt, il, tl, blank=blank, reduction="none", zero_infinity=zero_inf)
    loss = F.ctc_loss(lp_tnc, tgt, il, tl, blank=blank, reduction=reduction, zero_infinity=zero_inf)
    per_raw = F.ctc_loss(lp_tnc.detach(), tgt, il, tl, blank=blank, reduction="none", zero_infinity=False)
    infinite = bool(torch.isinf(per_raw).any())
    w = torch.tensor(f32(rng.uniform(0.5, 1.5, size=B)))
    e = {"name": name, "B": B, "T": T, "C": C, "S": S, "blank": blank, "reduction": reduction, "zero_infinity": zero_inf,
         "infinite": infinite, "t": {}}
    # naive reference for every sample, differentiated by autograd (float64) w.r.t. free log-probs
    lpf = lp.detach().clone().requires_grad_(True)
    nl = []
    for b in range(B):
        nl.append(naive_nll(lpf[b, : in_lens[b]], [int(c) for c in targets[b, : tg_lens[b]]], blank))
    nl_t = torch.stack(nl)
    fin = torch.isfinite(per_raw)
    if check_free:
        assert torch.allclose(per_raw[fin], nl_t[fin].detach(), rtol=1e-9, atol=1e-9), (name, per_raw, nl_t)
        assert bool((torch.isinf(per_raw) == torch.isinf(nl_t.detach())).all()), (name, per_raw, nl_t)
    # upstream weights: reduction none -> w_b per sample; mean / sum -> the scalar loss itself
    if reduction == "none":
        obj = (per * w).sum()
        used = torch.where(torch.isfinite(nl_t), nl_t, torch.zeros(()))
        if zero_inf:
            ref_free = (used * w).sum()
        else:
            ref_free = (used * w).sum()
    else:
        obj = loss
        used = torch.where(torch.isfinite(nl_t), nl_t, torch.zeros(()))
        if reduction == "mean":
            ref_free = (used / torch.clamp(tl.double(), min=1)).mean()
        else:
            ref_free = used.sum()
    have_grad = zero_inf or not infinite
    if have_grad:
        if obj.requires_grad:
            obj.backward()
        if ref_free.requires_grad:
            ref_free.backward()
    put(e, "logits", logits)
    put(e, "targets", targets)
    put(e, "in_len", np.asarray(in_lens))
    put(e, "tg_len", np.asarray(tg_lens))
    put(e, "per", per)
    put(e, "loss", loss.reshape(-1))
    if reduction == "none":
        put(e, "w", w)
    if have_grad:
        put(e, "dlogits", logits.grad if logits.grad is not None else torch.zeros_like(logits))
        # d/dlp of the free-variable objective through the naive DP; frames beyond the input length get 0
        d = lpf.grad.clone() if lpf.grad is not None else torch.zeros_like(lpf)
        put(e, "dfree", d)
    cases.append(e)


# ---- random batches: every reduction, both zero_infinity settings, random blank ---------------------------------------------
for i in range(260):
    B = int(rng.randint(1, 7))
    T = int(rng.randint(1, 31))
    C = int(rng.randint(2, 11))
    S = int(rng.randint(1, 8))
    blank = int(rng.choice([0, C - 1, int(rng.randint(0, C))]))
    red = ["none", "mean", "sum"][i % 3]
    zi = bool(i % 2)
    if C == 2:
        S = min(S, 3)
    make_case("rand%03d" % i, B, T, C, S, blank, red, zi)

# ---- repeated labels need a blank in between ----------------------------------------------------------------------------------
for i, (T, tgt) in enumerate([(3, [1, 1]), (2, [1, 1]), (5, [1, 1, 1]), (4, [1, 2, 1]), (6, [2, 2, 3, 3]), (7, [1, 1, 1, 1])]):
    for red in ["none", "mean"]:
        S = len(tgt)
        make_case("repeat%d_%s" % (i, red), 1, T, 4, S, 0, red, True, in_lens=[T], tg_lens=[S], targets=[tgt])
# ---- target longer than the input: infinite loss ------------------------------------------------------------------------------
for zi in [False, True]:
    for red in ["none", "mean", "sum"]:
        make_case("toolong_%s_%s" % (red, zi), 3, 4, 5, 6, 0, red, zi, in_lens=[4, 2, 4], tg_lens=[6, 3, 2])
# ---- empty targets -------------------------------------------------------------------------------------------------------------
for red in ["none", "mean", "sum"]:
    make_case("empty_%s" % red, 4, 6, 5, 3, 0, red, False, in_lens=[6, 3, 1, 5], tg_lens=[0, 0, 0, 2])
    make_case("allempty_%s" % red, 2, 5, 4, 1, 3, red, False, in_lens=[5, 2], tg_lens=[0, 0])
# ---- T = 1 ----------------------------------------------------------------------------------------------------------------------
for red in ["none", "mean", "sum"]:
    make_case("t1_%s" % red, 5, 1, 6, 2, 0, red, True, in_lens=[1] * 5, tg_lens=[0, 1, 1, 2, 1])
# ---- OCR-like sizes -------------------------------------------------------------------------------------------------------------
make_case("ocr_like", 4, 40, 28, 12, 0, "mean", False, in_lens=[40, 33, 40, 25], tg_lens=[12, 9, 5, 10], scale=2.5)
make_case("ocr_like_sum", 3, 50, 20, 15, 0, "sum", False, in_lens=[50, 41, 30], tg_lens=[15, 7, 11], scale=3.0)
make_case("wide_classes", 2, 12, 60, 6, 59, "none", False, in_lens=[12, 9], tg_lens=[6, 4], scale=2.0)
# ---- extreme logits (probabilities that underflow in float32 probability space) -------------------------------------------------
make_case("peaky", 3, 20, 6, 5, 0, "mean", False, in_lens=[20, 15, 18], tg_lens=[4, 5, 3], scale=6.0)

os.makedirs(OUT, exist_ok=True)
data = np.concatenate(parts).astype(np.float32)
data.tofile(os.path.join(OUT, "golden.bin"))
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump({"floats": int(data.size), "cases": cases}, f)
n_inf = sum(1 for c in cases if c["infinite"])
print("cases", len(cases), "samples", sum(c["B"] for c in cases), "infinite-loss cases", n_inf, "floats", data.size, "bytes", data.size * 4)
