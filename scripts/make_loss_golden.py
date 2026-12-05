#!/opt/aic_ref/bin/python
"""Reference values for the loss family (tests/test_loss.cpp, tests/test_loss_gpu.cpp), from REAL PyTorch in float64.

Every case holds the inputs (rounded to float32 first, exactly what the C++ side reads), the loss and the gradients of
the loss w.r.t. each differentiable input, computed with torch.autograd on float64 tensors:
  * F.normalize, F.binary_cross_entropy_with_logits(pos_weight), F.cross_entropy(label_smoothing, ignore_index=-1),
    F.kl_div(batchmean) of the temperature-scaled softmaxes, F.triplet_margin_loss, F.triplet_margin_with_distance_loss
    with 1 - F.cosine_similarity, F.huber_loss, F.smooth_l1_loss, F.cosine_embedding_loss;
  * InfoNCE (SimCSE / CLIP) and DPO (TRL: -logsigmoid(beta z) (1-ls) - logsigmoid(-beta z) ls) written out as in the papers;
  * seq_logprob = per-sequence sum of log_softmax gathered at the labels (labels -1 ignored).
Conventions where PyTorch and this engine differ are reproduced explicitly and asserted against PyTorch where PyTorch is
defined: a batch without a valid row has loss 0 and gradient 0 here (PyTorch returns NaN).
Output: tests/data/loss/golden.bin (float32, concatenated) + golden.json (index: cases -> tensors {shape, off}).
  /opt/aic_ref/bin/python scripts/make_loss_golden.py
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "loss")
torch.set_default_dtype(torch.float64)

bin_parts = []
bin_len = 0
cases = []


def f32(a):
    """float32-rounded float64 copy (the C++ tests read float32)."""
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def add(name, op, attrs, tensors):
    """tensors: name -> np array / torch tensor (stored as float32)."""
    global bin_len
    entry = {"name": name, "op": op, "attrs": attrs, "t": {}}
    for k, v in tensors.items():
        a = v.detach().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        a = np.ascontiguousarray(a, dtype=np.float32)
        entry["t"][k] = {"shape": list(a.shape), "off": bin_len}
        bin_parts.append(a.reshape(-1))
        bin_len += a.size
    cases.append(entry)


def leaf(a):
    return torch.tensor(f32(a), requires_grad=True)


rng = np.random.RandomState(1234)


def randn(*shape, scale=1.0):
    return rng.randn(*shape) * scale


# ---- l2_normalize -----------------------------------------------------------------------------------------------------
def l2_case(name, x, eps):
    xt = leaf(x)
    w = f32(randn(*x.shape))
    y = F.normalize(xt, p=2.0, dim=1, eps=eps)
    (y * torch.tensor(w)).sum().backward()
    add(name, "l2_normalize", {"eps": eps}, {"x": xt, "w": w, "y": y, "dx": xt.grad})


x = randn(6, 7, scale=2.0)
x[1] = 0.0                      # zero row: eps handling
x[2] *= 1e-13                   # norm below eps = 1e-12: clamped branch
x[3] *= 1e-3                    # small but above eps
l2_case("l2_mixed_rows", x, 1e-12)
l2_case("l2_d1", randn(3, 1), 1e-12)
l2_case("l2_large", randn(4, 33, scale=1e3), 1e-12)
x = randn(5, 8, scale=1e-3)     # norms ~ 3e-3 < eps = 1e-2: every row clamped
l2_case("l2_eps_clamped", x, 1e-2)
l2_case("l2_r1", randn(1, 5), 1e-12)

# ---- bce_with_logits --------------------------------------------------------------------------------------------------
def bce_case(name, logits, targets, pw=None):
    lt, tt = leaf(logits), leaf(targets)
    pwt = torch.tensor(f32(pw)) if pw is not None else None
    loss = F.binary_cross_entropy_with_logits(lt, tt, pos_weight=pwt, reduction="mean")
    loss.backward()
    ts = {"logits": lt, "targets": tt, "loss": loss.reshape(1), "dlogits": lt.grad, "dtargets": tt.grad}
    if pw is not None:
        ts["pos_weight"] = pw
    add(name, "bce_with_logits", {"has_pw": pw is not None}, ts)


lg = randn(4, 6, scale=3.0)
tg = rng.rand(4, 6)
tg[0, :2] = [0.0, 1.0]
bce_case("bce_plain", lg, tg)
bce_case("bce_pos_weight", lg, tg, pw=rng.rand(6) * 4 + 0.2)
lg = rng.choice([-200.0, -50.0, -1.0, 0.0, 1.0, 50.0, 200.0], size=(3, 7))
bce_case("bce_extreme", lg, rng.rand(3, 7), pw=rng.rand(7) * 2 + 0.5)
bce_case("bce_rank1", randn(7, scale=2.0), rng.rand(7), pw=rng.rand(7) + 0.5)
bce_case("bce_b1", randn(1, 3), np.array([[0.0, 1.0, 0.3]]))

# ---- softmax_ce_ls ----------------------------------------------------------------------------------------------------
def ce_case(name, logits, labels, eps, keep_logits=True):
    lt = leaf(logits)
    lab = torch.tensor(labels.astype(np.int64))
    valid = lab >= 0
    if valid.sum() == 0:
        loss = lt.sum() * 0.0
        loss.backward()
    else:
        loss = F.cross_entropy(lt, lab, ignore_index=-1, label_smoothing=eps, reduction="mean")
        loss.backward()
        # the closed form the kernels implement: lse - (1-eps) x_y - eps mean(x), averaged over the valid rows
        x = torch.tensor(f32(logits))
        idx = torch.where(valid, lab, torch.zeros_like(lab))
        per = torch.logsumexp(x, 1) - (1 - eps) * x.gather(1, idx[:, None])[:, 0] - eps * x.mean(1)
        mine = (per * valid).sum() / valid.sum()
        assert abs(mine.item() - loss.item()) < 1e-10 * max(1.0, abs(loss.item())), (name, mine.item(), loss.item())
    ts = {"labels": labels.astype(np.float32), "loss": loss.reshape(1), "dlogits": lt.grad}
    if keep_logits:
        ts["logits"] = lt
    add(name, "softmax_ce_ls", {"eps": eps}, ts)


lab = np.array([0, 3, -1, 6, 2, -1, 5, 1, 4])
ce_case("ce_ls_v7", randn(9, 7, scale=3.0), lab, 0.1)
ce_case("ce_ls_v7_eps0", randn(9, 7, scale=3.0), lab, 0.0)
ce_case("ce_ls_v7_eps09", randn(9, 7, scale=3.0), lab, 0.9)
ce_case("ce_ls_v7_all_ignored", randn(3, 7), np.array([-1, -1, -1]), 0.1)
ce_case("ce_ls_v7_b1", randn(1, 7), np.array([4]), 0.2)
ce_case("ce_ls_v7_extreme", rng.choice([-50.0, 50.0, 0.0], size=(5, 7)), np.array([0, 1, 2, 3, 4]), 0.05)  # ties at +-50
ce_case("ce_ls_v32000", rng.uniform(-50, 50, size=(2, 32000)), np.array([31999, 17]), 0.1)

# ---- kl_div_logits ----------------------------------------------------------------------------------------------------
def kl_case(name, s, t, T, mask=None):
    st, tt = leaf(s), torch.tensor(f32(t))
    rows = np.ones(s.shape[0], bool) if mask is None else np.asarray(mask) > 0
    if rows.sum() == 0:
        loss = st.sum() * 0.0
    else:
        idx = torch.tensor(np.nonzero(rows)[0])
        kl = F.kl_div(F.log_softmax(st[idx] / T, -1), F.softmax(tt[idx] / T, -1), reduction="sum") / int(rows.sum())
        loss = kl * T * T
    loss.backward()
    ts = {"student": st, "teacher": t, "loss": loss.reshape(1), "dstudent": st.grad}
    if mask is not None:
        ts["mask"] = np.asarray(mask, dtype=np.float32)
    add(name, "kl_div_logits", {"T": T, "has_mask": mask is not None}, ts)


kl_case("kl_v7_T1", randn(5, 7, scale=2.0), randn(5, 7, scale=2.0), 1.0)
kl_case("kl_v7_T2_mask", randn(6, 7), randn(6, 7), 2.0, mask=[1, 0, 1, 1, 0, 1])
kl_case("kl_v7_T005_pm50", rng.uniform(-50, 50, (4, 7)), rng.uniform(-50, 50, (4, 7)), 0.05)
s = randn(4, 7, scale=2.0)
kl_case("kl_identical", s, s.copy(), 1.5)
kl_case("kl_b1", randn(1, 7), randn(1, 7), 1.0)
kl_case("kl_ties", np.zeros((3, 7)), np.tile(np.array([1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 2.0]), (3, 1)), 1.0)
kl_case("kl_all_masked", randn(3, 7), randn(3, 7), 1.0, mask=[0, 0, 0])
kl_case("kl_v32000", rng.uniform(-50, 50, (2, 32000)), rng.uniform(-50, 50, (2, 32000)), 2.0)

# ---- info_nce ---------------------------------------------------------------------------------------------------------
def nce_case(name, a, b, T, symmetric=True, bank=None):
    at, bt = leaf(a), leaf(b)
    an, bn = F.normalize(at, dim=-1), F.normalize(bt, dim=-1)
    B = a.shape[0]
    lab = torch.arange(B)
    if bank is not None:
        cand = torch.cat([bn, F.normalize(torch.tensor(f32(bank)), dim=-1)], 0)
        logits = an @ cand.T / T
        loss = F.cross_entropy(logits, lab)
    else:
        logits = an @ bn.T / T
        loss = F.cross_entropy(logits, lab)
        if symmetric:
            loss = (loss + F.cross_entropy(logits.T, lab)) / 2
    loss.backward()
    ts = {"a": at, "b": bt, "loss": loss.reshape(1), "da": at.grad, "db": bt.grad}
    if bank is not None:
        ts["bank"] = bank
    add(name, "info_nce", {"T": T, "symmetric": symmetric, "has_bank": bank is not None}, ts)


nce_case("nce_B2_T1", randn(2, 8), randn(2, 8), 1.0)
nce_case("nce_B2_T005", randn(2, 8), randn(2, 8), 0.05)
nce_case("nce_B64_T005", randn(64, 16), randn(64, 16), 0.05)
nce_case("nce_B64_T1", randn(64, 16), randn(64, 16), 1.0)
a = randn(4, 8)
nce_case("nce_identical", a, a.copy(), 0.1)
a, b = randn(5, 6), randn(5, 6)
a[2] = 0.0; b[3] = 0.0
nce_case("nce_zero_rows", a, b, 0.2)
nce_case("nce_B1", randn(1, 5), randn(1, 5), 0.5)
nce_case("nce_ties", np.tile(randn(1, 6), (4, 1)), np.tile(randn(1, 6), (4, 1)), 0.5)
nce_case("nce_one_sided", randn(6, 8), randn(6, 8), 0.1, symmetric=False)
nce_case("nce_bank", randn(4, 8), randn(4, 8), 0.07, bank=randn(9, 8))

# ---- triplet ----------------------------------------------------------------------------------------------------------
def trip_case(name, a, p, n, margin, cosine=False):
    at, pt, nt = leaf(a), leaf(p), leaf(n)
    if cosine:
        loss = F.triplet_margin_with_distance_loss(at, pt, nt, distance_function=lambda x, y: 1.0 - F.cosine_similarity(x, y, dim=1),
                                                   margin=margin, swap=False, reduction="mean")
    else:
        loss = F.triplet_margin_loss(at, pt, nt, margin=margin, p=2.0, eps=1e-6, swap=False, reduction="mean")
    loss.backward()
    add(name, "triplet", {"margin": margin, "cosine": cosine},
        {"a": at, "p": pt, "n": nt, "loss": loss.reshape(1), "da": at.grad, "dp": pt.grad, "dn": nt.grad})


a, p, n = randn(7, 6), randn(7, 6), randn(7, 6)
p[:3] = a[:3] + 0.1 * randn(3, 6)          # first rows: positive close, negative far -> mostly inactive hinge
trip_case("triplet_euclid", a, p, n, 1.0)
trip_case("triplet_cosine", a, p, n, 0.5, cosine=True)
a = randn(3, 5)
trip_case("triplet_identical_ap", a, a.copy(), randn(3, 5), 1.0)   # d(a,p) = eps-level distance
trip_case("triplet_b1_d1", np.array([[0.3]]), np.array([[0.1]]), np.array([[-0.5]]), 0.7)
trip_case("triplet_cosine_d1", np.array([[0.3], [0.2]]), np.array([[0.1], [-0.4]]), np.array([[-0.5], [0.9]]), 0.7, cosine=True)

# ---- huber / smooth_l1 ------------------------------------------------------------------------------------------------
def huber_case(name, pred, target, param, smooth):
    pt, tt = leaf(pred), leaf(target)
    loss = F.smooth_l1_loss(pt, tt, beta=param, reduction="mean") if smooth else F.huber_loss(pt, tt, delta=param, reduction="mean")
    loss.backward()
    add(name, "huber", {"param": param, "smooth": smooth}, {"pred": pt, "target": tt, "loss": loss.reshape(1), "dpred": pt.grad, "dtarget": tt.grad})


pred, target = randn(4, 5, scale=2.0), randn(4, 5)
target[0, 0] = pred[0, 0]                      # zero residual (kink of L1)
huber_case("huber_d1", pred, target, 1.0, False)
huber_case("huber_d03", pred, target, 0.3, False)
huber_case("smooth_l1_b1", pred, target, 1.0, True)
huber_case("smooth_l1_b05", pred, target, 0.5, True)
huber_case("smooth_l1_b0", pred, target, 0.0, True)
huber_case("huber_rank1", randn(9), randn(9), 2.0, False)

# ---- cosine_embedding_loss --------------------------------------------------------------------------------------------
def cosemb_case(name, x1, x2, y, margin):
    t1, t2 = leaf(x1), leaf(x2)
    loss = F.cosine_embedding_loss(t1, t2, torch.tensor(y.astype(np.int64)), margin=margin, reduction="mean")
    loss.backward()
    add(name, "cosine_embedding", {"margin": margin}, {"x1": t1, "x2": t2, "y": y.astype(np.float32), "loss": loss.reshape(1), "dx1": t1.grad, "dx2": t2.grad})


y = np.array([1, -1, 1, -1, -1, 1])
cosemb_case("cosemb_m0", randn(6, 5), randn(6, 5), y, 0.0)
cosemb_case("cosemb_m03", randn(6, 5), randn(6, 5), y, 0.3)
cosemb_case("cosemb_b1", randn(1, 4), randn(1, 4), np.array([-1]), -0.2)

# ---- seq_logprob ------------------------------------------------------------------------------------------------------
def seq_case(name, logits, labels, T):
    lt = leaf(logits)
    R = logits.shape[0]
    lab = torch.tensor(labels.astype(np.int64))
    lp = F.log_softmax(lt, -1)
    valid = lab >= 0
    tok = lp.gather(1, torch.where(valid, lab, torch.zeros_like(lab))[:, None])[:, 0] * valid
    seq = tok.reshape(R // T, T).sum(1)
    w = f32(randn(R // T))
    (seq * torch.tensor(w)).sum().backward()
    add(name, "seq_logprob", {"T": T}, {"logits": lt, "labels": labels.astype(np.float32), "w": w, "seq": seq, "dlogits": lt.grad})


lab = np.array([2, 5, -1, 0, 1, 6, 3, -1, -1, -1, -1, -1, 4, 4, 4, 0])
seq_case("seq_v7_T4", randn(16, 7, scale=3.0), lab, 4)
seq_case("seq_v7_T1", randn(5, 7), np.array([0, 6, -1, 3, 2]), 1)
seq_case("seq_v7_whole_batch_one_seq", randn(6, 7), np.array([1, 2, 3, 4, 5, 6]), 6)
seq_case("seq_v32000", rng.uniform(-50, 50, (2, 32000)), np.array([31999, 5]), 2)

# ---- dpo --------------------------------------------------------------------------------------------------------------
def dpo_case(name, pic, pir, rfc, rfr, beta, ls):
    pc, pr = leaf(pic), leaf(pir)
    rc, rr = torch.tensor(f32(rfc)), torch.tensor(f32(rfr))
    logits = (pc - pr) - (rc - rr)
    loss = (-F.logsigmoid(beta * logits) * (1 - ls) - F.logsigmoid(-beta * logits) * ls).mean()
    loss.backward()
    add(name, "dpo", {"beta": beta, "ls": ls},
        {"pi_c": pc, "pi_r": pr, "ref_c": rfc, "ref_r": rfr, "loss": loss.reshape(1), "dpi_c": pc.grad, "dpi_r": pr.grad})


dpo_case("dpo_b8", -50 + 20 * randn(8), -60 + 20 * randn(8), -55 + 20 * randn(8), -55 + 20 * randn(8), 0.1, 0.0)
dpo_case("dpo_b8_ls", -50 + 20 * randn(8), -60 + 20 * randn(8), -55 + 20 * randn(8), -55 + 20 * randn(8), 0.5, 0.1)
dpo_case("dpo_b1", np.array([-12.0]), np.array([-14.5]), np.array([-13.0]), np.array([-13.5]), 0.3, 0.0)
dpo_case("dpo_extreme", np.array([0.0, 0.0, 0.0, 0.0]), np.array([-400.0, 400.0, -1.0, 1.0]), np.zeros(4), np.zeros(4), 1.0, 0.2)
dpo_case("dpo_zero_margin", np.array([-10.0, -20.0]), np.array([-10.0, -20.0]), np.array([-11.0, -9.0]), np.array([-11.0, -9.0]), 0.1, 0.0)

# ---- write ------------------------------------------------------------------------------------------------------------
os.makedirs(OUT, exist_ok=True)
blob = np.concatenate(bin_parts).astype("<f4")
blob.tofile(os.path.join(OUT, "golden.bin"))
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump({"schema": "aic-loss-golden/1", "torch": torch.__version__, "floats": int(blob.size), "cases": cases}, f, separators=(",", ":"))
print("wrote %d cases, %d floats (%.2f MB), torch %s" % (len(cases), blob.size, blob.size * 4 / 1e6, torch.__version__))
