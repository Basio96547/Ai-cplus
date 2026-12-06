#!/opt/aic_ref/bin/python
"""Reference values for nn/recurrent (tests/test_recurrent.cpp, tests/test_recurrent_gpu.cpp), from REAL PyTorch in float64.

Every case is a torch.nn.LSTM / torch.nn.GRU (batch_first=True) with random weights that make every gate matter (uniform in
+-scale/sqrt(H), scale 1.5..3, biases included, so no layer is at its identity). The case stores the inputs (rounded to float32
first, exactly what the C++ side reads), all parameters under their state_dict names, the outputs (y, h_n, c_n) and the
gradients of  L = sum(y * wy) + sum(h_n * wh) + sum(c_n * wc)  w.r.t. the input, every parameter and the initial states, all
computed by torch.autograd in float64. Variable lengths use torch's own pack_padded_sequence / pad_packed_sequence
(enforce_sorted=False), i.e. exactly the semantics the engine's length mask has to reproduce.
Output: tests/data/recurrent/golden.bin (float32, concatenated) + golden.json (index).
  /opt/aic_ref/bin/python scripts/make_recurrent_fixture.py
"""
import json
import os

import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "recurrent")
torch.set_default_dtype(torch.float64)
torch.manual_seed(20240607)
rng = np.random.RandomState(777)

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


def make_case(name, kind, I, H, L, bi, B, T, lens=None, bias=True, h0=False, c0=False, scale=2.0):
    D = 2 if bi else 1
    cls = torch.nn.LSTM if kind == "lstm" else torch.nn.GRU
    m = cls(I, H, num_layers=L, bias=bias, batch_first=True, bidirectional=bi)
    k = scale / np.sqrt(H)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.tensor(f32(rng.uniform(-k, k, size=tuple(p.shape)))))
    x = torch.tensor(f32(rng.randn(B, T, I)), requires_grad=True)
    h0t = torch.tensor(f32(rng.randn(L * D, B, H) * 0.7), requires_grad=True) if h0 else None
    c0t = torch.tensor(f32(rng.randn(L * D, B, H) * 0.7), requires_grad=True) if (c0 and kind == "lstm") else None
    state = None
    if h0t is not None or c0t is not None:
        z = torch.zeros(L * D, B, H)
        if kind == "lstm":
            state = (h0t if h0t is not None else z, c0t if c0t is not None else z)
        else:
            state = h0t
    if lens is None:
        y, hn = m(x, state) if state is not None else m(x)
    else:
        packed = pack_padded_sequence(x, torch.tensor(lens), batch_first=True, enforce_sorted=False)
        y, hn = m(packed, state) if state is not None else m(packed)
        y, _ = pad_packed_sequence(y, batch_first=True, total_length=T)
    if kind == "lstm":
        h_n, c_n = hn
    else:
        h_n, c_n = hn, None
    wy = torch.tensor(f32(rng.randn(*y.shape)))
    wh = torch.tensor(f32(rng.randn(*h_n.shape)))
    loss = (y * wy).sum() + (h_n * wh).sum()
    wc = None
    if c_n is not None:
        wc = torch.tensor(f32(rng.randn(*c_n.shape)))
        loss = loss + (c_n * wc).sum()
    loss.backward()
    e = {"name": name, "kind": kind, "I": I, "H": H, "L": L, "bi": bi, "B": B, "T": T, "bias": bias,
         "has_lens": lens is not None, "has_h0": h0t is not None, "has_c0": c0t is not None, "t": {}}
    put(e, "x", x)
    if lens is not None:
        mask = np.zeros((B, T), dtype=np.float32)
        for b, n in enumerate(lens):
            mask[b, :n] = 1
        put(e, "mask", mask)
    if h0t is not None:
        put(e, "h0", h0t)
    if c0t is not None:
        put(e, "c0", c0t)
    for pname, p in m.named_parameters():
        put(e, "p." + pname, p)
        put(e, "g." + pname, p.grad)
    put(e, "wy", wy)
    put(e, "wh", wh)
    if wc is not None:
        put(e, "wc", wc)
    put(e, "y", y)
    put(e, "h_n", h_n)
    if c_n is not None:
        put(e, "c_n", c_n)
    put(e, "dx", x.grad)
    if h0t is not None:
        put(e, "dh0", h0t.grad)
    if c0t is not None:
        put(e, "dc0", c0t.grad)
    cases.append(e)


# plain, one layer
make_case("lstm_1l_uni", "lstm", 5, 6, 1, False, 3, 7)
make_case("gru_1l_uni", "gru", 5, 6, 1, False, 3, 7)
make_case("lstm_1l_bi", "lstm", 4, 5, 1, True, 2, 9)
make_case("gru_1l_bi", "gru", 4, 5, 1, True, 2, 9)
# two layers
make_case("lstm_2l_uni", "lstm", 6, 7, 2, False, 4, 8)
make_case("gru_2l_uni", "gru", 6, 7, 2, False, 4, 8)
make_case("lstm_2l_bi", "lstm", 5, 6, 2, True, 3, 10)
make_case("gru_2l_bi", "gru", 5, 6, 2, True, 3, 10)
# T = 1 and batch 1
make_case("lstm_t1", "lstm", 4, 4, 2, True, 3, 1)
make_case("gru_t1", "gru", 4, 4, 1, True, 2, 1)
make_case("lstm_b1", "lstm", 3, 5, 1, False, 1, 6)
# no bias
make_case("lstm_nobias", "lstm", 4, 5, 2, True, 2, 6, bias=False)
make_case("gru_nobias", "gru", 4, 5, 2, True, 2, 6, bias=False)
# initial states
make_case("lstm_h0c0_bi", "lstm", 4, 5, 2, True, 3, 6, h0=True, c0=True)
make_case("lstm_h0only", "lstm", 4, 5, 1, False, 2, 5, h0=True)
make_case("gru_h0_bi", "gru", 4, 5, 2, True, 3, 6, h0=True)
# variable lengths (pack_padded_sequence semantics); every length >= 1
make_case("lstm_len_uni", "lstm", 5, 6, 1, False, 4, 8, lens=[8, 3, 5, 1])
make_case("lstm_len_bi", "lstm", 5, 6, 2, True, 4, 9, lens=[9, 2, 6, 4])
make_case("gru_len_bi", "gru", 5, 6, 2, True, 4, 9, lens=[3, 9, 1, 7])
make_case("gru_len_uni", "gru", 5, 6, 1, False, 3, 7, lens=[7, 4, 2])
make_case("lstm_len_h0c0", "lstm", 4, 5, 2, True, 3, 7, lens=[7, 3, 5], h0=True, c0=True)
make_case("gru_len_h0", "gru", 4, 5, 1, True, 3, 7, lens=[2, 7, 5], h0=True)
# longer sequences
make_case("lstm_t50_bi", "lstm", 6, 8, 2, True, 3, 50, lens=[50, 37, 12], scale=1.5)
make_case("gru_t50_bi", "gru", 6, 8, 2, True, 3, 50, lens=[44, 50, 9], scale=1.5)
make_case("lstm_t30_uni_b8", "lstm", 4, 6, 1, False, 8, 30, scale=1.5)

os.makedirs(OUT, exist_ok=True)
data = np.concatenate(parts).astype(np.float32)
data.tofile(os.path.join(OUT, "golden.bin"))
with open(os.path.join(OUT, "golden.json"), "w") as f:
    json.dump({"floats": int(data.size), "cases": cases}, f)
print("cases", len(cases), "floats", data.size, "bytes", data.size * 4)
