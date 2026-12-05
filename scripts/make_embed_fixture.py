#!/usr/bin/env python3
"""Fixture for the end-to-end sentence embedder test (tests/test_embedder.cpp): text in, vector out.

A random-weight BERT with the tiny dimensions of tests/data/bert_tiny but a 601-entry vocabulary (so that the XLM-R-layout
Unigram tokenizer of tests/data/unigram_tiny fits), plus expected vectors. The reference vectors come from the float64
numpy encoder (scripts/bert_reference.py) fed with the ids that Hugging Face's Rust tokenizers produce for the texts, so
the whole chain tokenizer -> embedding rows -> graph -> pooling is checked against code that shares nothing with the C++.
Writes tests/data/embed_tiny/{config.json, model.safetensors, expected.json}. Needs numpy and tokenizers only.
  python3 scripts/make_embed_fixture.py
expected.json: {"schema": "aic-embed-fixture/1", "max_len": 32, "cases": [{"text", "prefix", "ids", "pooled", "pooled_l2"}]}
(ids = what the encoder sees for prefix + text, <s> ... </s>, cut to max_len like HF truncation).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from bert_reference import BertModel  # noqa: E402

MAX_LEN = 32


def main():
    out = os.path.join(ROOT, "tests", "data", "embed_tiny")
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(HERE, "make_bert_fixture.py"), "--preset", "tiny", "--vocab", "601",
                        "--out", tmp, "--no-prefixed-copy", "--no-expected"], check=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(os.path.join(tmp, f), os.path.join(out, f))
    model = BertModel.load(out)

    tok = Tokenizer.from_file(os.path.join(ROOT, "tests", "data", "unigram_tiny", "tokenizer.json"))
    tok.enable_truncation(MAX_LEN)
    golden = json.load(open(os.path.join(ROOT, "tests", "data", "unigram_tiny", "golden.json"), encoding="utf-8"))
    cases = [c for c in golden["cases"] if "for_model_16" in c]
    pick = [cases[i] for i in np.linspace(0, len(cases) - 1, 22).astype(int)]
    texts = [c["text"] for c in pick]
    texts += ["", "   ", "ششششششششش xxxxxxxxx",  # empty, blanks, text full of unknown characters
              " ".join(c["text"] for c in cases[:14])]                                       # long: truncated to MAX_LEN
    jobs = [("", t) for t in texts] + [("query: ", t) for t in texts[:5]]
    res = []
    for prefix, t in jobs:
        ids = tok.encode(prefix + t).ids
        pooled = model.encode([ids], normalize=False, mode="single")[0]
        pooled_l2 = model.encode([ids], normalize=True, mode="single")[0]
        res.append({"text": t, "prefix": prefix, "ids": ids, "pooled": [float("%.10g" % x) for x in pooled],
                    "pooled_l2": [float("%.10g" % x) for x in pooled_l2]})
    json.dump({"schema": "aic-embed-fixture/1", "max_len": MAX_LEN, "cases": res}, open(os.path.join(out, "expected.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    lens = sorted({len(r["ids"]) for r in res})
    print("wrote %s: %d cases, id counts %s" % (out, len(res), lens))


if __name__ == "__main__":
    main()
