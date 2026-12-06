#!/usr/bin/env python3
"""Fixtures of tests/test_esm.cpp / tests/test_esm_gpu.cpp: random-init transformers EsmForMaskedLM models and what they compute.

Needs the venv with torch + transformers (/opt/aic_ref/bin/python). Writes tests/data/esm/<name>/ with
  config.json, model.safetensors   the model exactly as transformers' save_pretrained writes it (EsmForMaskedLM naming,
                                   "esm." prefix, tied lm_head.decoder, rotary inv_freq buffers included)
  expected.json + expected.bin     per case: token ids and the outputs of transformers (float32, unpadded batch of one):
                                   hidden states [L,H], mean-over-residues and <cls> vectors, masked-LM logits [L,V];
                                   rotary_td also "marginal": one residue sequence and its masked marginals [n,V] (log-softmax of the
                                   logits at position p with p replaced by <mask>, the variant-effect score of Meier et al.)

The weights are randomised so that every layer matters: LayerNorm weight / bias, every linear bias, the embedding table
and the lm_head bias are drawn from non-trivial distributions (identity LayerNorms and zero biases would let a missing
parameter go unnoticed). Behaviour with real pretrained checkpoints is NOT covered: there is no hub access here.

Models:
  rotary_td    ESM-2 style: rotary, token_dropout, 3 layers, 4 heads, vocab 33 with <mask> = 32, layer_norm_eps 1e-5
  rotary_nt    a rotary encoder with the Nucleotide-Transformer-like settings (no token dropout, layer_norm_eps 1e-12, rope_theta 1000) over a made-up
               72-id vocabulary. It tests the encoder, NOT the NT v1 layout (v1 is absolute positions with token dropout and a 4107-line vocab.txt
               over a 4105-row table): that one is tests/data/esm/nt_v1, scripts/make_esm_nt_fixture.py
  absolute_eln ESM-1b style: learned absolute positions, emb_layer_norm_before, 2 layers
  long_rotary  2 layers, head_dim 16, one 1024-token sequence: rotary angles up to 1023 rad
Run:  /opt/aic_ref/bin/python scripts/make_esm_fixture.py
"""
import json
import os
import random

import numpy as np
import torch
from transformers import EsmConfig, EsmForMaskedLM

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "esm")


def randomise(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                if "LayerNorm" in name or "layer_norm" in name:
                    base = 1.0 if name.endswith("weight") else 0.0  # LayerNorm scale around 1, shift around 0, both far from the identity
                    p.copy_(base + 0.4 * torch.randn(p.shape, generator=g))
                else:
                    p.copy_(0.15 * torch.randn(p.shape, generator=g))
            elif "embeddings" in name:
                p.copy_(0.8 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / np.sqrt(p.shape[1]) * 1.2)
    return model


def build_cases(model, cfg, rng, lengths, mask_id, residue_ids, with_pad_inside=False, long_case=False):
    cases = []
    floats = []
    off = 0

    def put(t):
        nonlocal off
        a = t.detach().cpu().numpy().astype("<f4").ravel()
        floats.append(a)
        o = off
        off += a.size
        return o

    for L in lengths:
        n = L - 2
        body = [rng.choice(residue_ids) for _ in range(n)]
        if cfg.token_dropout:
            for _ in range(rng.choice([0, 0, 1, 2, max(1, n // 5)])):
                body[rng.randrange(n)] = mask_id
        ids = [0] + body + [2]
        if with_pad_inside and L > 6 and rng.random() < 0.5:
            ids[rng.randrange(2, L - 2)] = cfg.pad_token_id
        with torch.no_grad():
            x = torch.tensor([ids])
            out = model.esm(x, attention_mask=torch.ones_like(x))
            hidden = out.last_hidden_state[0]
            logits = model.lm_head(out.last_hidden_state)[0]
        # "mean over residues": every token except <cls>, <pad> and <eos> (a <pad> inside the row, only built for the absolute-position
        # model, is not a residue; <mask> and <unk> are)
        keep = [i for i in range(L) if ids[i] not in (0, 1, 2)]
        case = {"ids": ids, "len": L, "hidden": put(hidden), "mean": put(hidden[keep].mean(0)), "cls": put(hidden[0])}
        if not long_case:
            case["logits"] = put(logits)
        cases.append(case)
    return cases, np.concatenate(floats)


def build_marginal(model, cfg, rng, n, mask_id, residue_ids):
    """Masked marginals of one sequence (Meier et al. 2021): for every residue position p, log_softmax of the masked-LM logits at p
    with exactly that position replaced by <mask>. [n, V] floats appended to the blob by the caller."""
    body = [rng.choice(residue_ids) for _ in range(n)]
    rows = []
    with torch.no_grad():
        for p in range(n):
            ids = [0] + body[:p] + [mask_id] + body[p + 1:] + [2]
            x = torch.tensor([ids])
            out = model.esm(x, attention_mask=torch.ones_like(x))
            logits = model.lm_head(out.last_hidden_state)[0, p + 1]
            rows.append(torch.log_softmax(logits.double(), -1).float())
    return body, torch.stack(rows)


def padded_selfcheck(model, cases, pad_id):
    """transformers' own padded batch must equal its unpadded rows: guards the assumption the C++ test relies on."""
    worst = 0.0
    ids = [c["ids"] for c in cases]
    T = max(len(i) for i in ids)
    x = torch.full((len(ids), T), pad_id)
    m = torch.zeros((len(ids), T), dtype=torch.long)
    for b, i in enumerate(ids):
        x[b, : len(i)] = torch.tensor(i)
        m[b, : len(i)] = 1
    with torch.no_grad():
        h = model.esm(x, attention_mask=m).last_hidden_state
        for b, i in enumerate(ids):
            h1 = model.esm(torch.tensor([i]), attention_mask=torch.ones(1, len(i), dtype=torch.long)).last_hidden_state[0]
            worst = max(worst, float((h[b, : len(i)] - h1).abs().max()))
    return worst


def make(name, config, seed, lengths, mask_id, residue_ids, marginal_len=0, **kw):
    torch.manual_seed(seed)
    cfg = EsmConfig(**config)
    model = EsmForMaskedLM(cfg)
    randomise(model, seed)
    model.eval()
    d = os.path.join(ROOT, name)
    os.makedirs(d, exist_ok=True)
    model.save_pretrained(d, safe_serialization=True)
    for junk in ("generation_config.json",):
        if os.path.exists(os.path.join(d, junk)):
            os.unlink(os.path.join(d, junk))
    rng = random.Random(seed)
    cases, blob = build_cases(model, cfg, rng, lengths, mask_id, residue_ids, **kw)
    gap = padded_selfcheck(model, [c for c in cases if c["len"] <= 64], cfg.pad_token_id) if not kw.get("long_case") else 0.0
    extra = {}
    if marginal_len:
        body, lp = build_marginal(model, cfg, random.Random(seed + 100), marginal_len, mask_id, residue_ids)
        extra["marginal"] = {"ids": body, "offset": int(blob.size), "positions": marginal_len}
        blob = np.concatenate([blob, lp.numpy().astype("<f4").ravel()])
    blob.astype("<f4").tofile(os.path.join(d, "expected.bin"))
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump({"name": name, "padded_vs_unpadded_max_diff_in_transformers": gap, "floats": int(blob.size), "cases": cases, **extra}, f, separators=(",", ":"))
    size = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    print(f"{name}: {len(cases)} cases, {size // 1024} KiB, transformers padded-vs-unpadded diff {gap:.2e}")


def make_rope_fixture():
    """HF's EsmRotaryEmbedding + apply_rotary_pos_emb on 1026 positions (head_dim 24 as in esm2_t12_35M): the OpenCL and CPU rope
    kernels are compared with it at the positions where float32 angles are least accurate."""
    from transformers.models.esm.modeling_esm import EsmRotaryEmbedding, apply_rotary_pos_emb

    T, D = 1026, 24
    cfg = EsmConfig(vocab_size=33, hidden_size=D * 5, num_attention_heads=5, position_embedding_type="rotary")
    rot = EsmRotaryEmbedding(cfg)
    g = torch.Generator().manual_seed(11)
    x = 1.5 * torch.randn(1, 1, T, D, generator=g)
    cos, sin = rot(x, torch.arange(T)[None])
    q, _ = apply_rotary_pos_emb(x, x, cos, sin, unsqueeze_dim=1)
    d = os.path.join(ROOT, "rope_long")
    os.makedirs(d, exist_ok=True)
    x[0, 0].numpy().astype("<f4").tofile(os.path.join(d, "x.bin"))
    q[0, 0].numpy().astype("<f4").tofile(os.path.join(d, "y.bin"))
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"T": T, "D": D, "theta": 10000.0}, f)
    print(f"rope_long: T={T} D={D}")


make_rope_fixture()
residues = list(range(4, 24))
make("rotary_td", dict(vocab_size=33, hidden_size=48, num_hidden_layers=3, num_attention_heads=4, intermediate_size=96, max_position_embeddings=1026,
                       position_embedding_type="rotary", token_dropout=True, mask_token_id=32, pad_token_id=1, emb_layer_norm_before=False,
                       layer_norm_eps=1e-5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
     seed=1, lengths=[3, 4, 5, 8, 9, 17, 22, 33, 40, 64], mask_id=32, residue_ids=residues, marginal_len=14)
make("rotary_nt", dict(vocab_size=72, hidden_size=40, num_hidden_layers=2, num_attention_heads=4, intermediate_size=80, max_position_embeddings=1002,
                       position_embedding_type="rotary", token_dropout=False, mask_token_id=4, pad_token_id=1, emb_layer_norm_before=False,
                       layer_norm_eps=1e-12, rope_theta=1000.0, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
     seed=2, lengths=[3, 6, 7, 12, 31, 50], mask_id=4, residue_ids=list(range(11, 72)))
make("absolute_eln", dict(vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=64,
                          position_embedding_type="absolute", token_dropout=True, mask_token_id=32, pad_token_id=1, emb_layer_norm_before=True,
                          layer_norm_eps=1e-5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
     seed=3, lengths=[3, 5, 10, 20, 30, 40, 55], mask_id=32, residue_ids=residues, with_pad_inside=True)
make("long_rotary", dict(vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=1026,
                         position_embedding_type="rotary", token_dropout=True, mask_token_id=32, pad_token_id=1, emb_layer_norm_before=False,
                         layer_norm_eps=1e-5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0),
     seed=4, lengths=[1024, 700], mask_id=32, residue_ids=residues, long_case=True)
