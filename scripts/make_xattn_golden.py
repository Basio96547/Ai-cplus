#!/opt/aic_ref/bin/python
"""Golden values for the xattn op (cross-attention, core/xattn.h): real PyTorch scaled_dot_product_attention, float64 + autograd.

Writes tests/data/xattn/golden.bin (float32 little endian, all tensors back to back) and tests/data/xattn/cases.json
(per case: attributes, and for every tensor its shape and float offset). The inputs are rounded to float32 FIRST and the
reference is computed in float64 from exactly those values, so the C++ tests start from bit-identical inputs.

Every case is  loss = mean((y - t)^2)  (the engine's Mse loss) with y = xattn(q, k, v): the gradients autograd returns
are the ones the C++ backward must produce. Layout: q [B*Tq, H*D], k and v [B*Tk, H*D], head h = columns h*D..h*D+D-1.
Key padding: lens[b] float key counts, rounded half up and clamped to 0..Tk; with `causal` key j is visible to query i iff
j <= i as well. A query row without any visible key gives zeros and zero gradients (torch would give NaN: handled below).
Run (needs the venv):  /opt/aic_ref/bin/python scripts/make_xattn_golden.py      Random tensors only, no pretrained weights.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "xattn")
rng = np.random.default_rng(20250611)
blob, cases = [], []
offset = 0


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def rnd(shape, scale=1.0):
    return torch.from_numpy(f32(rng.standard_normal(shape) * scale)).double()


def store(t):
    global offset
    a = f32(t.detach().cpu().numpy())
    entry = {"shape": list(a.shape), "off": offset}
    blob.append(a.reshape(-1))
    offset += a.size
    return entry


def sdpa_ref(q2, k2, v2, lens, B, Tq, Tk, H, D, causal, scale):
    """q2 [B*Tq, H*D], k2/v2 [B*Tk, H*D] -> [B*Tq, H*D] through F.scaled_dot_product_attention (float64)."""
    q = q2.reshape(B, Tq, H, D).permute(0, 2, 1, 3)
    k = k2.reshape(B, Tk, H, D).permute(0, 2, 1, 3)
    v = v2.reshape(B, Tk, H, D).permute(0, 2, 1, 3)
    nv = torch.full((B,), Tk, dtype=torch.long)
    if lens is not None:
        nv = torch.clamp(torch.floor(lens + 0.5), 0, Tk).long()  # the engine's rule (round half up, clamp, NaN excluded here)
    j = torch.arange(Tk)[None, None, None, :]
    i = torch.arange(Tq)[None, None, :, None]
    mask = j < nv[:, None, None, None]
    if causal:
        mask = mask & (j <= i)
    mask = mask.expand(B, 1, Tq, Tk)
    has = mask.any(-1, keepdim=True)  # query rows with at least one visible key
    safe = mask | (~has & (j == 0))   # give empty rows a dummy key so softmax is finite, then zero the output
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=safe, scale=scale)
    o = o * has.double()
    return o.permute(0, 2, 1, 3).reshape(B * Tq, H * D)


def case(name, B, Tq, Tk, H, D, lens=None, causal=False, scale=0.0, mag=1.0, tscale=1.0):
    q = rnd((B * Tq, H * D), mag).requires_grad_()
    k = rnd((B * Tk, H * D), mag).requires_grad_()
    v = rnd((B * Tk, H * D), 1.0).requires_grad_()
    ln = None if lens is None else torch.tensor(lens, dtype=torch.float64)
    sc = scale if scale != 0.0 else 1.0 / math.sqrt(D)
    y = sdpa_ref(q, k, v, ln, B, Tq, Tk, H, D, causal, sc)
    t = rnd(tuple(y.shape), tscale)
    loss = ((y - t) ** 2).mean()
    gq, gk, gv = torch.autograd.grad(loss, [q, k, v])
    tensors = {"q": store(q), "k": store(k), "v": store(v), "t": store(t), "y": store(y), "dq": store(gq), "dk": store(gk), "dv": store(gv)}
    if ln is not None:
        tensors["lens"] = store(ln)
    cases.append({"name": name, "attrs": {"B": B, "Tq": Tq, "Tk": Tk, "H": H, "D": D, "causal": int(causal), "scale": scale, "lens": int(ln is not None)},
                  "tensors": tensors})


# Whisper: decoder cross-attention (a few queries over the encoder frames), no padding
case("cross_B1_Tq3_Tk10_H2_D8", 1, 3, 10, 2, 8)
case("cross_decode_Tq1_Tk40_H6_D64", 1, 1, 40, 6, 64)                  # one decode step, head size of whisper-tiny/base/small
case("cross_B2_lens", 2, 5, 7, 3, 4, lens=[7, 4])
case("cross_lens_fractional_and_zero", 3, 4, 9, 2, 8, lens=[3.7, 0, 12.0])  # 3.7 -> 4 keys, 0 -> no key (zeros), 12 > Tk -> all 9
case("cross_B2_Tk150_lens", 2, 3, 150, 2, 8, lens=[130, 77])           # more keys than one work-group has lanes
case("cross_Tq70_Tk9", 1, 70, 9, 2, 8)                                 # more queries than lanes (dk / dv chunks)
case("cross_D128_H2", 1, 4, 33, 2, 128)                                # D = two lane strides
case("cross_D5_H3_odd", 2, 3, 6, 3, 5, lens=[6, 2])                    # D not a multiple of 4
case("cross_D96_H1", 1, 5, 20, 1, 96)
case("cross_custom_scale", 2, 4, 6, 2, 8, scale=0.3)
case("cross_large_scores", 1, 4, 12, 2, 16, mag=4.0)                   # softmax stability: scores of several tens
# Self-attention (Tq == Tk)
case("self_bidir_B2_T11_H3_D8_lens", 2, 11, 11, 3, 8, lens=[11, 6])
case("self_causal_B2_T6_H2_D8", 2, 6, 6, 2, 8, causal=True)
case("self_causal_lens_B2_T9", 2, 9, 9, 2, 8, causal=True, lens=[9, 4])  # query rows beyond lens see only the first lens keys
case("self_causal_T70_H2_D16", 1, 70, 70, 2, 16, causal=True)
case("self_causal_B1_T1", 1, 1, 1, 2, 8, causal=True)
case("self_bidir_whisper_tiny_like", 1, 24, 24, 6, 64)                  # 6 heads x 64: the encoder shape at a smaller T

os.makedirs(OUT, exist_ok=True)
data = np.concatenate(blob).astype("<f4")
with open(os.path.join(OUT, "golden.bin"), "wb") as f:
    f.write(data.tobytes())
with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"file": "golden.bin", "floats": int(data.size), "torch": torch.__version__, "cases": cases}, f, separators=(",", ":"))
print("cases: %d  floats: %d  bytes: %d" % (len(cases), data.size, data.size * 4))
