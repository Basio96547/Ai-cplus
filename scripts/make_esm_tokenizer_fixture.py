#!/usr/bin/env python3
"""Fixture of tests/test_esm_tokenizer.cpp: transformers' EsmTokenizer as the reference for io/esm_tokenizer.

Needs the venv with transformers (/opt/aic_ref/bin/python). Writes tests/data/esm_tokenizer/:
  vocab_esm2.txt   the ESM-2 / ESM-1b alphabet (33 tokens, ids as in facebook/esm2_*)
  vocab_nt.txt     a Nucleotide-Transformer style vocabulary: 6 special tokens, A T C G N, all 4096 6-mers
                   (the ORDER is synthetic, only the structure matters, the tokenizer reads whatever vocab.txt it is given; the REAL
                   layout of the hub's vocab.txt - 4 specials, the 6-mers, A T C G N <eos> <bos> - and its tokenizer_config.json with
                   "eos_token": null are covered by scripts/make_esm_nt_fixture.py)
  vocab_quirk.txt  a small vocabulary full of overlapping tokens, to exercise the corners of transformers' Trie
  cases_*.json     [{"text", "ids", "tokens" (short texts only), "cut", "ids_cut" (truncation=True, max_length=cut; omitted when equal to ids)}];
                   add_special_tokens=False is ids[1:-1] (checked by the test against encode(), no stored copy)

Run:  /opt/aic_ref/bin/python scripts/make_esm_tokenizer_fixture.py
"""
import itertools
import json
import os
import random

from transformers import EsmTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "esm_tokenizer")
os.makedirs(ROOT, exist_ok=True)


def write_vocab(name, tokens):
    path = os.path.join(ROOT, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(tokens) + "\n")
    return path


esm2 = ["<cls>", "<pad>", "<eos>", "<unk>"] + list("LAGVSERTIDPKQNFYMHWCXBUZO.-") + ["<null_1>", "<mask>"]
nt = ["<unk>", "<pad>", "<mask>", "<cls>", "<eos>", "<bos>"] + list("ATCGN") + ["".join(p) for p in itertools.product("ACGT", repeat=6)]
quirk = ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>", "a", "ab", "abc", "abcd", "bcd", "cde", "b", "c", "xyz", "yz", "z", "xy", "q q", "dd", "e"]

WS = [" ", "\t", "\n", "\r\n", " ", "　", "\x85", "\x1c", " ", " "]
ODD = ["​", "﻿", "é", "漢", "😀", "́", "\x00", "*", "1", "_", "#", "<", ">", "<ma", "<mask", "mask>", "퟿"]


def rnd_text(rng, alphabet, specials, max_len, p_special=0.04, p_ws=0.06, p_odd=0.02):
    n = rng.choice([0, 1, 2, 3, 5, 6, 7, 11, 12, 13, 30, 60, 100, 250, max_len]) if rng.random() < 0.97 else max_len
    n = rng.randint(0, n) if n else 0
    out = []
    for _ in range(n):
        r = rng.random()
        if r < p_special:
            out.append(rng.choice(specials))
        elif r < p_special + p_ws:
            out.append(rng.choice(WS))
        elif r < p_special + p_ws + p_odd:
            out.append(rng.choice(ODD))
        else:
            out.append(rng.choice(alphabet))
    return "".join(out)


def make(vocab_name, tokens, cases_name, texts):
    path = write_vocab(vocab_name, tokens)
    tok = EsmTokenizer(vocab_file=path)
    cases = []
    rng = random.Random(7)
    for t in texts:
        cut = rng.choice([2, 3, 5, 8, 16, 64, 1000, 1026])
        ids = tok(t)["input_ids"]
        ids_cut = tok(t, truncation=True, max_length=cut)["input_ids"]
        assert tok(t, add_special_tokens=False)["input_ids"] == ids[1:-1]
        c = {"text": t, "ids": ids, "cut": cut}
        if len(t) <= 80:
            c["tokens"] = tok.tokenize(t)
        if ids_cut != ids:
            c["ids_cut"] = ids_cut
        cases.append(c)
    with open(os.path.join(ROOT, cases_name), "w") as f:
        json.dump({"vocab": vocab_name, "cases": cases}, f, separators=(",", ":"))  # ascii-only: \u escapes
    print(cases_name, len(cases), "cases,", os.path.getsize(os.path.join(ROOT, cases_name)) // 1024, "KiB")


rng = random.Random(1234)
specials = ["<mask>", "<cls>", "<eos>", "<pad>", "<unk>", "<null_1>"]
protein = list("LAGVSERTIDPKQNFYMHWCXBUZO.-") + list("lagvserti") + ["J", "*", " "]
texts = ["", " ", "M", "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG", "<mask>", "MK<mask>TV", "mktv", "MK*V", "<cls><eos>", "ABC123DEF", "MK<ma", "MK <mask> TV", "M" * 5000]
texts += [rnd_text(rng, protein, specials, 1500) for _ in range(1800)]
texts += ["".join(rng.choice("ACDEFGHIKLMNPQRSTVWY") for _ in range(rng.randint(1022, 1300))) for _ in range(8)]  # truncation territory
make("vocab_esm2.txt", esm2, "cases_esm2.json", texts)

rng = random.Random(99)
dna = list("ACGT") * 6 + list("N") + list("acgtn")
texts = ["", "A", "ACGTAC", "ACGTACG", "ACGTACGTACGT", "ACGTNACGTA", "NNNNNN", "acgtac", "ACGT ACGT", "ACGTAC<mask>GT", "ACGTACGTACGTACGT" * 100]
texts += [rnd_text(rng, dna, ["<mask>", "<cls>", "<eos>", "<pad>", "<unk>", "<bos>"], 1200, p_special=0.01, p_ws=0.01, p_odd=0.005) for _ in range(900)]
texts += ["".join(rng.choice("ACGT") for _ in range(rng.randint(5900, 6300))) for _ in range(4)]
make("vocab_nt.txt", nt, "cases_nt.json", texts)

rng = random.Random(5)
texts = [rnd_text(rng, list("abcdexyzq ") + ["q q"], ["<mask>", "<cls>"], 80, p_special=0.03, p_ws=0.0, p_odd=0.03) for _ in range(1200)]
make("vocab_quirk.txt", quirk, "cases_quirk.json", texts)

# Many random tiny vocabularies over a 3-letter alphabet: overlapping prefixes / suffixes everywhere, the situation in which
# the Trie's partial-match bookkeeping has its corner cases. Each vocabulary carries its own strings.
rng = random.Random(2024)
groups = []
for g in range(260):
    toks = ["<cls>", "<pad>", "<eos>", "<unk>", "<mask>"]
    body = set()
    want = rng.randint(3, 14)
    while len(body) < want:
        body.add("".join(rng.choice("abc") for _ in range(rng.randint(1, 5))))
    toks += sorted(body, key=lambda _: rng.random())
    path = write_vocab("_tmp_vocab.txt", toks)
    tk = EsmTokenizer(vocab_file=path)
    strings = []
    for _ in range(12):
        n = rng.randint(0, 40)
        strings.append("".join(rng.choice(["a", "b", "c", "a", "b", "c", "d", " ", "<mask>"]) for _ in range(n)))
    groups.append({"tokens": toks, "cases": [{"text": t, "ids": tk(t)["input_ids"]} for t in strings]})
os.unlink(os.path.join(ROOT, "_tmp_vocab.txt"))
with open(os.path.join(ROOT, "cases_random_vocabs.json"), "w") as f:
    json.dump({"groups": groups}, f, separators=(",", ":"))
print("cases_random_vocabs.json", len(groups), "vocabularies,", sum(len(g["cases"]) for g in groups), "cases")
