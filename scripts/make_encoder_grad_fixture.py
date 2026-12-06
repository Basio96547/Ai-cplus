#!/usr/bin/env python3
"""PyTorch (autograd, float64) goldens for the encoder backward ops and for a whole BERT model.

  /opt/aic_ref/bin/python scripts/make_encoder_grad_fixture.py            # writes tests/data/encoder_grad and tests/data/bert_grad

tests/data/encoder_grad/{cases.json,data.bin}: op level, inputs and torch.autograd gradients rounded to float32
  layernorm  x[R,H] gamma beta dy  ->  y dx dgamma dbeta              (F.layer_norm; eps 1e-12 rows included)
  gelu       x dy                 ->  y dx                            (F.gelu, exact erf)
  attn       q k v [B*T,H*D] lens[B] dO -> o dq dk dv                  (softmax(q k^T / sqrt(D)) v over the first lens[b] keys of each
                                                                       sequence; a sequence with lens 0 gives zeros and zero gradients)
tests/data/bert_grad/{cases.json,data.bin}: a random-init Hugging Face BertModel (the weights of tests/data/bert_tiny, loaded
  with BertModel.load_state_dict, eval mode, so every layer matters) on a padded batch: gradients of three losses w.r.t. selected
  parameters, with torch.autograd:
  cls    mean-pooled (or CLS-pooled) sentence vector -> linear head -> cross entropy (label smoothing 0)
  ner    every token -> linear head -> cross entropy, label -1 = ignored (padding, special tokens, non-first sub-words)
  embed  in-batch InfoNCE on the L2-normalised mean-pooled vectors of anchors and positives (+ one hard negative per anchor)
Everything is a pure function of the seeds. The C++ tests never need Python: they read the committed files.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
torch.set_default_dtype(torch.float64)


class Pack:
    """float32 little-endian blob + json index {name: [offset_in_floats, shape]}."""

    def __init__(self):
        self.chunks, self.n = [], 0

    def add(self, name, t, index):
        a = np.ascontiguousarray(t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t), dtype=np.float32)
        index[name] = {"offset": self.n, "shape": list(a.shape)}
        self.chunks.append(a.reshape(-1))
        self.n += a.size

    def write(self, path):
        np.concatenate(self.chunks).astype("<f4").tofile(path)


def f32(t):  # the C++ tests start from float32 values: round the inputs first so both sides differentiate the same numbers
    return t.to(torch.float32).to(torch.float64)


def randn(rng, *shape, scale=1.0):
    return f32(torch.from_numpy(rng.standard_normal(shape) * scale))


# ---- op level ----------------------------------------------------------------------------------------------------------
def ln_case(pack, rng, name, R, H, eps, kind):
    x = randn(rng, R, H)
    if kind == "mixed":  # rows with different personalities, as tests/encoder_ref.h ln_rows
        for r in range(R):
            n = x[r].clone()
            m = r % 6
            x[r] = [n, 50 + 100 * n, 1 + 1e-6 * n, 1000 + 1e-3 * n, torch.full((H,), 3.14159), 1e-3 + 1e-9 * n][m]
        x = f32(x)
    elif kind == "scaled":
        x = f32(x * 30 + 7)
    gamma = f32(1 + 0.3 * randn(rng, H))
    beta = f32(0.2 * randn(rng, H))
    dy = randn(rng, R, H)
    x.requires_grad_(True); gamma.requires_grad_(True); beta.requires_grad_(True)
    y = F.layer_norm(x, (H,), gamma, beta, eps)
    y.backward(dy)
    c = {"kind": "layernorm", "name": name, "R": R, "H": H, "eps": eps, "t": {}}
    for k, v in [("x", x), ("gamma", gamma), ("beta", beta), ("dy", dy), ("y", y), ("dx", x.grad), ("dgamma", gamma.grad), ("dbeta", beta.grad)]:
        pack.add(k, v, c["t"])
    return c


def gelu_case(pack, rng, name, x):
    dy = randn(rng, *x.shape)
    x = f32(x).clone().requires_grad_(True)
    y = F.gelu(x)  # approximate="none": exact erf
    y.backward(dy)
    c = {"kind": "gelu", "name": name, "n": int(x.numel()), "t": {}}
    for k, v in [("x", x), ("dy", dy), ("y", y), ("dx", x.grad)]:
        pack.add(k, v, c["t"])
    return c


def attn_forward(q, k, v, lens, B, T, H, D):
    """softmax over the first lens[b] keys; padded query rows attend to them too; lens[b] == 0 -> zeros."""
    q4, k4, v4 = (t.reshape(B, T, H, D) for t in (q, k, v))
    outs = []
    for b in range(B):
        nv = int(lens[b])
        if nv == 0:
            outs.append(torch.zeros(T, H, D) + 0 * q4[b])  # keeps the graph (zero gradient)
            continue
        s = torch.einsum("thd,shd->hts", q4[b], k4[b, :nv]) / D ** 0.5
        p = torch.softmax(s, dim=-1)
        outs.append(torch.einsum("hts,shd->thd", p, v4[b, :nv]))
    return torch.stack(outs).reshape(B * T, H * D)


def attn_case(pack, rng, name, B, T, H, D, lens, scale=1.0, zero_pad_grad=False):
    q, k, v = (randn(rng, B * T, H * D, scale=scale).requires_grad_(True) for _ in range(3))
    dO = randn(rng, B * T, H * D)
    if zero_pad_grad:  # what a real loss does: nothing downstream reads the padded query rows
        for b in range(B):
            dO.reshape(B, T, H * D)[b, int(lens[b]):] = 0
    o = attn_forward(q, k, v, lens, B, T, H, D)
    o.backward(dO)
    c = {"kind": "attn", "name": name, "B": B, "T": T, "H": H, "D": D, "t": {}}
    pack.add("lens", torch.tensor([float(x) for x in lens]), c["t"])
    for key, val in [("q", q), ("k", k), ("v", v), ("dO", dO), ("o", o), ("dq", q.grad), ("dk", k.grad), ("dv", v.grad)]:
        pack.add(key, val, c["t"])
    return c


def make_ops(out):
    rng = np.random.default_rng(20240611)
    pack, cases = Pack(), []
    cases.append(ln_case(pack, rng, "ln_plain_eps1e-12", 6, 32, 1e-12, "plain"))
    cases.append(ln_case(pack, rng, "ln_plain_eps1e-5", 5, 48, 1e-5, "plain"))
    cases.append(ln_case(pack, rng, "ln_mixed_eps1e-12", 12, 64, 1e-12, "mixed"))
    cases.append(ln_case(pack, rng, "ln_scaled_384", 9, 384, 1e-12, "scaled"))
    cases.append(ln_case(pack, rng, "ln_h1", 4, 1, 1e-12, "plain"))
    cases.append(ln_case(pack, rng, "ln_h3_eps1e-2", 7, 3, 1e-2, "plain"))
    xs = torch.cat([torch.linspace(-9, 9, 181), torch.tensor([-1e4, -1e3, -50.0, -20.0, -14.0, 20.0, 50.0, 1e3, 1e4, 0.0])])
    cases.append(gelu_case(pack, rng, "gelu_range", xs))
    cases.append(gelu_case(pack, rng, "gelu_random_scaled", randn(rng, 300) * 4))
    # attention: full rows, padding, one token, no valid key, several heads / head sizes
    cases.append(attn_case(pack, rng, "attn_full", 2, 8, 2, 8, [8, 8]))
    cases.append(attn_case(pack, rng, "attn_padded", 3, 9, 3, 8, [9, 5, 2]))
    cases.append(attn_case(pack, rng, "attn_padded_zero_pad_grad", 3, 9, 3, 8, [9, 5, 2], zero_pad_grad=True))
    cases.append(attn_case(pack, rng, "attn_t1", 3, 1, 4, 16, [1, 1, 0]))
    cases.append(attn_case(pack, rng, "attn_len0_mixed", 3, 7, 2, 16, [0, 7, 3]))
    cases.append(attn_case(pack, rng, "attn_d32_t70", 2, 70, 2, 32, [70, 33]))   # more than one 64-lane chunk of keys / queries
    cases.append(attn_case(pack, rng, "attn_d128_h1", 2, 20, 1, 128, [20, 11]))   # the largest head size the GPU kernels take
    cases.append(attn_case(pack, rng, "attn_large_logits", 2, 10, 2, 8, [10, 6], scale=4.5))     # scores up to ~+-80
    cases.append(attn_case(pack, rng, "attn_huge_logits", 2, 10, 2, 8, [10, 6], scale=12.0))      # scores up to ~+-300
    os.makedirs(out, exist_ok=True)
    pack.write(os.path.join(out, "data.bin"))
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump({"schema": "aic-encoder-grad/1", "dtype": "f32", "cases": cases}, f, indent=1)
    print(f"{out}: {len(cases)} cases, {pack.n * 4 / 1e6:.2f} MB")


# ---- whole model -----------------------------------------------------------------------------------------------------------
def load_bert(model_dir):
    from safetensors.numpy import load_file
    from transformers import BertConfig, BertModel
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    hf = BertModel(BertConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "torch_dtype")}))
    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    hf.load_state_dict({k: torch.from_numpy(v.astype(np.float64)) for k, v in sd.items()}, strict=True)
    hf.eval()
    return hf, cfg


def make_model(out, model_dir):
    from transformers import BertConfig  # noqa: F401
    hf, cfg = load_bert(model_dir)
    hf = hf.double()
    H, V = cfg["hidden_size"], cfg["vocab_size"]
    rng = np.random.default_rng(777)
    S = 12
    lens = [12, 7, 1, 9]
    B = len(lens)
    ids = np.zeros((B, S), dtype=np.int64)
    for b, n in enumerate(lens):
        ids[b, :n] = rng.integers(1, V, size=n)
    mask = np.zeros((B, S))
    for b, n in enumerate(lens):
        mask[b, :n] = 1
    ids_t = torch.from_numpy(ids)
    attn = torch.from_numpy(mask)
    pack, index = Pack(), {}
    pack_idx = {"ids": ids.reshape(-1).tolist(), "lens": lens, "seq": S}

    def hidden():
        return hf(input_ids=ids_t, attention_mask=attn.to(torch.float64)).last_hidden_state  # [B,S,H]

    def mean_pool(h):
        return (h * attn[..., None]).sum(1) / attn.sum(1, keepdim=True)

    wanted = ["embeddings.position_embeddings.weight", "embeddings.token_type_embeddings.weight", "embeddings.LayerNorm.weight", "embeddings.LayerNorm.bias",
              "encoder.layer.0.attention.self.query.weight", "encoder.layer.0.attention.self.key.bias", "encoder.layer.0.attention.self.value.weight",
              "encoder.layer.0.attention.output.LayerNorm.weight", "encoder.layer.0.intermediate.dense.weight", "encoder.layer.0.intermediate.dense.bias",
              "encoder.layer.1.attention.output.dense.weight", "encoder.layer.1.output.dense.weight", "encoder.layer.1.output.dense.bias",
              "encoder.layer.1.output.LayerNorm.weight", "encoder.layer.1.output.LayerNorm.bias"]
    nparam = dict(hf.named_parameters())
    for w in wanted:
        assert w in nparam, w
    cases = []

    def run(name, kind, loss_fn, extra):
        hf.zero_grad()
        loss = loss_fn()
        loss.backward()
        t = {}
        pack.add("loss", loss.detach().reshape(1), t)
        for k, v in extra.items():
            pack.add(k, v, t)
        for w in wanted:
            g = nparam[w].grad
            pack.add("grad." + w, g if g is not None else torch.zeros_like(nparam[w]), t)
        cases.append({"kind": kind, "name": name, "t": t, **extra_meta[name]})

    extra_meta = {}
    torch.manual_seed(5)
    # classification: mean pooling and CLS pooling, 3 classes, label smoothing 0 and 0.1
    C = 3
    head_w = f32(torch.randn(C, H) * 0.3)
    head_b = f32(torch.randn(C) * 0.1)
    labels = torch.tensor([0, 2, 1, 2])
    for pool in ("mean", "cls"):
        for ls in (0.0, 0.1):
            name = f"cls_{pool}_ls{ls}"
            extra_meta[name] = {"pool": pool, "labels": labels.tolist(), "smoothing": ls, "classes": C}

            def loss_fn(pool=pool, ls=ls):
                h = hidden()
                p = mean_pool(h) if pool == "mean" else h[:, 0]
                return F.cross_entropy(p @ head_w.T + head_b, labels, label_smoothing=ls)

            run(name, "cls", loss_fn, {"head_w": head_w, "head_b": head_b})
    # token classification: first-sub-word style labels, -1 = ignore
    Ct = 4
    tw = f32(torch.randn(Ct, H) * 0.3)
    tb = f32(torch.randn(Ct) * 0.1)
    tok_labels = np.full((B, S), -1, dtype=np.int64)
    for b, n in enumerate(lens):
        for t in range(1, max(1, n - 1)):  # skip the first and last real token (the "special" ones), label the rest
            if (t + b) % 3 != 0:  # some inner tokens are continuation pieces: ignored
                tok_labels[b, t] = int(rng.integers(0, Ct))
    extra_meta["ner"] = {"labels": tok_labels.reshape(-1).tolist(), "classes": Ct}

    def ner_loss():
        h = hidden()
        logits = h.reshape(B * S, H) @ tw.T + tb
        return F.cross_entropy(logits, torch.from_numpy(tok_labels.reshape(-1)), ignore_index=-1)

    run("ner", "ner", ner_loss, {"head_w": tw, "head_b": tb})
    # contrastive: rows 0..1 anchors, 2..3 positives (the 4 sequences above are the encoder batch), temperature 0.05
    for hard in (False, True):
        name = "embed_hard" if hard else "embed_plain"
        extra_meta[name] = {"temperature": 0.05, "hard": hard}

        def embed_loss(hard=hard):
            h = hidden()
            e = F.normalize(mean_pool(h), dim=-1)
            a, p = e[0:2], e[2:4]
            if not hard:
                s = a @ p.T / 0.05
                lab = torch.arange(2)
                return 0.5 * (F.cross_entropy(s, lab) + F.cross_entropy(s.T, lab))
            n = e[2:4].flip(0)  # a stand-in "hard negative" built from rows already in the batch: the positive of the other anchor
            s = torch.cat([a @ p.T, a @ n.T], dim=1) / 0.05
            return F.cross_entropy(s, torch.arange(2))

        run(name, "embed", embed_loss, {})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "cases.json"), "w") as f:
        json.dump({"schema": "aic-bert-grad/1", "model_dir": "tests/data/bert_tiny", "ids": pack_idx["ids"], "lens": lens, "seq": S, "cases": cases}, f, indent=1)
    pack.write(os.path.join(out, "data.bin"))
    print(f"{out}: {len(cases)} cases, {pack.n * 4 / 1e6:.2f} MB")


def main():
    make_ops(os.path.join(ROOT, "tests/data/encoder_grad"))
    make_model(os.path.join(ROOT, "tests/data/bert_grad"), os.path.join(ROOT, "tests/data/bert_tiny"))


if __name__ == "__main__":
    main()
