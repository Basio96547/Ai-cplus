#!/usr/bin/env python3
"""Fixtures of tests/test_esm_nt_v1.cpp, built with transformers as the reference (venv /opt/aic_ref/bin/python):

  tests/data/esm/nt_v1/            the layout of the REAL InstaDeepAI Nucleotide Transformer v1 repositories, scaled down
      vocab.txt                    4107 lines, 28718 bytes: <unk> <pad> <mask> <cls>, the 4096 6-mers in A,T,C,G order, A T C G N <eos> <bos>
                                   (byte for byte the vocab.txt of nucleotide-transformer-500m-human-ref, checked on the hub)
      config.json                  every field of the real 500m-human-ref config.json except the sizes: vocab_size 4105 (two rows LESS than the
                                   vocabulary: <eos> and <bos> have no embedding row), absolute positions, token_dropout, mask_token_id 2,
                                   max_position_embeddings 1002, layer_norm_eps 1e-12
      tokenizer_config.json        "eos_token": null, special_tokens_map.json without eos_token (as on the hub): no <eos> is appended
      model.safetensors            EsmForMaskedLM, random weights, hidden 8
      expected.json                AutoTokenizer ids + EsmModel hidden states / mean over residues / <cls> vector for short DNA strings, and ids +
                                   mean / <cls> for strings at and beyond the 1000-token limit (truncation=True, max_length=1000)
      tokenizer_cases.json         300 random DNA strings: AutoTokenizer ids and ids truncated to a few max_length values
  tests/data/esm_tokenizer/eos_policy.json
                                   what EsmTokenizer.from_pretrained does with every combination of eos_token in tokenizer_config.json and
                                   special_tokens_map.json (absent / null / "<eos>" / another token / AddedToken dict)
  tests/data/esm/rotary_smallpos/  a rotary model whose config says max_position_embeddings 130: EsmModel runs 202 tokens on it (a rotary model has
                                   no position table), expected.json holds that result

Run:  /opt/aic_ref/bin/python scripts/make_esm_nt_fixture.py
"""
import itertools
import json
import os
import random
import shutil

import numpy as np
import torch
from transformers import AutoTokenizer, EsmConfig, EsmForMaskedLM, EsmModel, EsmTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data")


def randomise(model, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.ndim == 1:
                gain = 1.0 if (("LayerNorm" in n or "layer_norm" in n) and n.endswith("weight")) else 0.0
                p.copy_(gain + 0.3 * torch.randn(p.shape))
            else:
                p.copy_(torch.randn(p.shape) * 0.5 / (p.shape[-1] ** 0.5) * 1.5)


def floats(t):
    return [float(x) for x in np.asarray(t, dtype=np.float32).reshape(-1)]


# ---- Nucleotide Transformer v1 layout --------------------------------------------------------------------------------------------
nt_dir = os.path.join(ROOT, "esm", "nt_v1")
shutil.rmtree(nt_dir, ignore_errors=True)
os.makedirs(nt_dir)
vocab = ["<unk>", "<pad>", "<mask>", "<cls>"] + ["".join(p) for p in itertools.product("ATCG", repeat=6)] + ["A", "T", "C", "G", "N", "<eos>", "<bos>"]
text = "\n".join(vocab)
assert len(vocab) == 4107 and len(text.encode()) == 28718  # the real file: 4107 lines, no final newline
with open(os.path.join(nt_dir, "vocab.txt"), "w") as f:
    f.write(text)
json.dump({"clean_up_tokenization_spaces": True, "eos_token": None, "model_max_length": 1000, "tokenizer_class": "EsmTokenizer"},
          open(os.path.join(nt_dir, "tokenizer_config.json"), "w"), indent=2)
json.dump({"cls_token": "<cls>", "mask_token": "<mask>", "pad_token": "<pad>", "unk_token": "<unk>"},
          open(os.path.join(nt_dir, "special_tokens_map.json"), "w"), indent=2)
cfg = EsmConfig(vocab_size=4105, hidden_size=8, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16,
                max_position_embeddings=1002, position_embedding_type="absolute", token_dropout=True, mask_token_id=2, pad_token_id=1,
                emb_layer_norm_before=False, layer_norm_eps=1e-12, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                tie_word_embeddings=True)
mlm = EsmForMaskedLM(cfg).eval()
randomise(mlm, 11)
mlm.save_pretrained(nt_dir, safe_serialization=True)
os.remove(os.path.join(nt_dir, "generation_config.json")) if os.path.exists(os.path.join(nt_dir, "generation_config.json")) else None
tok = AutoTokenizer.from_pretrained(nt_dir)
assert tok.eos_token is None and tok("ACGTACGTACGTN")["input_ids"] == [3, 726, 3377, 4104], tok("ACGTACGTACGTN")["input_ids"]
model = EsmModel.from_pretrained(nt_dir, add_pooling_layer=False).eval()
rng = random.Random(2026)


def run(text, cut=1000):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=cut)
    with torch.no_grad():
        h = model(**enc).last_hidden_state[0]
    return enc["input_ids"][0].tolist(), h.numpy()


def dna(n):
    return "".join(rng.choice("ACGT") for _ in range(n))


short = ["ACGTACGTACGTN", "GGGGGGAAAAAATTTTTT", "A", "ACGTAC", "NNNNNNACGT", "ACGTACG", "TTTTTT" * 3 + "N" + "ACGTAC"] + [dna(rng.randint(8, 150)) for _ in range(5)]
cases = []
for t in short:
    ids, h = run(t)
    cases.append({"text": t, "ids": ids, "hidden": floats(h), "mean": floats(h[1:].mean(0)), "cls": floats(h[0])})
big = []
for n in (5994, 5995, 6000, 6001, 7000):  # 999 tokens (fits: <cls> + 999 = 1000), then 1000 and more tokens (cut to 999)
    t = "".join(rng.choice("ACGT") for _ in range(n))
    ids, h = run(t)
    full = tok(t)["input_ids"]
    big.append({"text": t, "ids_len": len(ids), "full_len": len(full), "mean": floats(h[1:].mean(0)), "cls": floats(h[0])})
json.dump({"hidden": 8, "cases": cases, "long": big}, open(os.path.join(nt_dir, "expected.json"), "w"), separators=(",", ":"))

tcases = []
specials = ["<mask>", "<cls>", "<pad>", "<unk>", "<eos>", "<bos>"]
for i in range(300):
    n = rng.choice([0, 1, 5, 6, 7, 11, 12, 13, 40, 100, 250])
    n = rng.randint(0, n) if n else 0
    t = "".join(rng.choice(["A", "C", "G", "T", "A", "C", "G", "T", "N", " ", "\n", "a", "<mask>"]) if rng.random() < 0.08 else rng.choice("ACGT") for _ in range(n))
    if i % 25 == 0:
        t += rng.choice(specials)
    cut = rng.choice([2, 3, 5, 8, 16, 64, 1000])
    tcases.append({"text": t, "ids": tok(t)["input_ids"], "cut": cut, "ids_cut": tok(t, truncation=True, max_length=cut)["input_ids"]})
json.dump({"cases": tcases}, open(os.path.join(nt_dir, "tokenizer_cases.json"), "w"), separators=(",", ":"))
print("nt_v1:", len(cases), "cases,", len(big), "long cases,", len(tcases), "tokenizer cases;", os.path.getsize(os.path.join(nt_dir, "model.safetensors")) // 1024, "KiB of weights")

# ---- end-token policy matrix ------------------------------------------------------------------------------------------------------
alpha = ["<cls>", "<pad>", "<eos>", "<unk>"] + list("LAGVSERTIDPKQNFYMHWCXBUZO.-") + ["<null_1>", "<mask>"]
full_map = {"cls_token": "<cls>", "eos_token": "<eos>", "mask_token": "<mask>", "pad_token": "<pad>", "unk_token": "<unk>"}
no_eos_map = {k: v for k, v in full_map.items() if k != "eos_token"}
combos = [
    ("nothing at all", None, None),
    ("NT v1: tokenizer_config null, map without eos", {"eos_token": None, "model_max_length": 1000, "tokenizer_class": "EsmTokenizer"}, no_eos_map),
    ("ESM-2: config without eos, map with eos", {"model_max_length": 1000000000000000019884624838656, "tokenizer_class": "EsmTokenizer"}, full_map),
    ("config null, map says <eos>: the map wins", {"eos_token": None}, full_map),
    ("map without eos, no config", None, no_eos_map),
    ("config string <eos>, map without eos", {"eos_token": "<eos>"}, no_eos_map),
    ("config AddedToken dict", {"eos_token": {"content": "<eos>", "__type": "AddedToken"}}, None),
    ("config names another token", {"eos_token": "<null_1>"}, None),
    ("map null alone", None, {"eos_token": None}),
    ("empty config", {}, None),
    ("map names another token", None, {"eos_token": "<null_1>"}),
    ("config another token, map <eos>: the map wins", {"eos_token": "<null_1>"}, {"eos_token": "<eos>"}),
    ("config <eos>, map null: the map wins", {"eos_token": "<eos>"}, {"eos_token": None}),
    ("config null, map another token", {"eos_token": None}, {"eos_token": "<null_1>"}),
]
tmp = os.path.join(ROOT, "esm_tokenizer", "_tmp_policy")
out = []
for name, tc, sm in combos:
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    open(os.path.join(tmp, "vocab.txt"), "w").write("\n".join(alpha))
    if tc is not None:
        json.dump(tc, open(os.path.join(tmp, "tokenizer_config.json"), "w"))
    if sm is not None:
        json.dump(sm, open(os.path.join(tmp, "special_tokens_map.json"), "w"))
    t = EsmTokenizer.from_pretrained(tmp)
    out.append({"name": name, "tokenizer_config": tc, "special_tokens_map": sm, "eos_token": t.eos_token,
                "ids_LAG": t("LAG")["input_ids"], "ids_empty": t("")["input_ids"], "ids_LAG_cut3": t("LAGVS", truncation=True, max_length=3)["input_ids"]})
shutil.rmtree(tmp)
json.dump({"vocab": alpha, "combos": out}, open(os.path.join(ROOT, "esm_tokenizer", "eos_policy.json"), "w"), indent=1)
print("eos_policy.json:", len(out), "combinations")

# ---- rotary model with a small max_position_embeddings -------------------------------------------------------------------------------
rp_dir = os.path.join(ROOT, "esm", "rotary_smallpos")
shutil.rmtree(rp_dir, ignore_errors=True)
os.makedirs(rp_dir)
open(os.path.join(rp_dir, "vocab.txt"), "w").write("\n".join(alpha))
cfg = EsmConfig(vocab_size=len(alpha), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                max_position_embeddings=130, position_embedding_type="rotary", token_dropout=True, mask_token_id=alpha.index("<mask>"), pad_token_id=1,
                emb_layer_norm_before=False, layer_norm_eps=1e-5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, tie_word_embeddings=True)
mlm = EsmForMaskedLM(cfg).eval()
randomise(mlm, 5)
mlm.save_pretrained(rp_dir, safe_serialization=True)
for extra in ("generation_config.json",):
    if os.path.exists(os.path.join(rp_dir, extra)):
        os.remove(os.path.join(rp_dir, extra))
rtok = EsmTokenizer.from_pretrained(rp_dir)
rmodel = EsmModel.from_pretrained(rp_dir, add_pooling_layer=False).eval()
rcases = []
for n in (60, 128, 129, 200):
    t = "".join(rng.choice("LAGVSERTIDPKQNFYMHWC") for _ in range(n))
    enc = rtok(t, return_tensors="pt")
    with torch.no_grad():
        h = rmodel(**enc).last_hidden_state[0]
    rcases.append({"text": t, "tokens": enc["input_ids"].shape[1], "mean": floats(h[1:-1].mean(0)), "cls": floats(h[0])})
json.dump({"hidden": 32, "cases": rcases}, open(os.path.join(rp_dir, "expected.json"), "w"), separators=(",", ":"))
print("rotary_smallpos:", [c["tokens"] for c in rcases], "tokens")
