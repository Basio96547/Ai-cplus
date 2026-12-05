#!/usr/bin/env python3
"""Writes a BERT model directory with RANDOM weights plus reference outputs, to verify a BERT encoder implementation.

  python3 scripts/make_bert_fixture.py --preset tiny --out tests/data/bert_tiny          (the committed fixture)
  python3 scripts/make_bert_fixture.py --preset minilm --out /tmp/minilm --vocab 1000    (real MiniLM-L12 dimensions, on demand)

Presets   tiny    vocab 64, hidden 32, 2 layers, 4 heads, intermediate 64, max_position 32, layer_norm_eps 1e-2
          minilm  vocab --vocab (default 1000), hidden 384, 12 layers, 12 heads, intermediate 1536, max_position 512, eps 1e-12
Options   --seed N        weights and test ids are a pure function of the seed (numpy RandomState: its stream is frozen)
          --dtype f32|f16|bf16   storage dtype of the weights (the expected values are computed from what is STORED)
          --prefix bert.   tensor names get this prefix (default none: the sentence-transformers layout)
          --legacy-ln      LayerNorm tensors are named gamma/beta instead of weight/bias
          --no-prefixed-copy   by default a second file model_prefixed.safetensors (same weights, "bert." prefix) is written too
          --max-len N      longest test sequence (default: max_position of the preset)
          --digits N       significant digits kept in expected.json (default 10; 0 = full float64, see below)
          --no-expected    skip expected.json (the minilm cases take a few seconds)
Why the weights are loud: std 0.1-0.3, LayerNorm gamma 1 +- 0.2 / beta +- 0.1, non-zero biases, position and token-type
embeddings of the same size as the word embeddings. A wrong position offset, token type, bias, eps, GELU variant, mask or
pooling then moves the output by far more than float32 round-off (tests/test_bert_reference.py measures this). The tiny
preset uses layer_norm_eps 1e-2 (the real models: 1e-12) so that an eps that is hard-coded instead of read from config.json is
caught too. The pooler.dense.* tensors that real checkpoints carry are written as well; an encoder must ignore them.

Files written to --out
  config.json                  HuggingFace BertModel config (model_type bert, hidden_act gelu, absolute positions, pad_token_id 0)
  model.safetensors            weights (names: [prefix]embeddings.word_embeddings.weight, ... see bert_reference.py)
  model_prefixed.safetensors   same weights with the "bert." prefix (unless --prefix is given or --no-prefixed-copy)
  expected.json                reference outputs, schema below

expected.json schema (JSON numbers are float64, produced by scripts/bert_reference.py from the stored weights, every sequence
run alone; mean pooling over all its tokens; round-off differences of ~1e-16 between machines are why values are rounded to
"digits" significant digits: the file is byte-stable, the precision (1e-10) is far finer than any float32 comparison)
  {
    "schema": "aic-bert-fixture/1",
    "preset": "tiny" | "minilm",
    "seed": int,                          "dtype": "f32" | "f16" | "bf16",
    "weight_files": {"model.safetensors": "<prefix of its tensor names>", ...},
    "legacy_layernorm_names": bool,       "digits": int (0 = unrounded),
    "pooling": "mean",                    "token_type_ids": "all 0",     "position_ids": "0..len-1",
    "vocab_size": int, "hidden_size": int, "max_len": int (= max_position_embeddings of config.json),
    "cases": [
      { "name": str,
        "ids": [int, ...],                 plain token ids the encoder receives, 1 <= len <= max_len, never padded;
                                           id 0 occurs as a real token: derive the mask from lengths, not from ids
        "pooled": [float x hidden_size],    sum(h * mask) / max(sum(mask), 1e-9) of the last-layer hidden states
        "pooled_l2": [float x hidden_size], pooled / max(||pooled||, 1e-12)   (multilingual-e5 adds this)
        "hidden": [[float x hidden_size] x len]   last-layer hidden states; ONLY in the first two cases (for debugging)
      }, ...
    ]
  }
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bert_reference  # noqa: E402

DEFAULT_SEED = 20240607
SCHEMA = "aic-bert-fixture/1"
PRESETS = {
    "tiny": dict(vocab=64, hidden=32, layers=2, heads=4, inter=64, max_pos=32, type_vocab=2, eps=1e-2, std_emb=0.3, std_w=0.2),
    "minilm": dict(vocab=1000, hidden=384, layers=12, heads=12, inter=1536, max_pos=512, type_vocab=2, eps=1e-12, std_emb=0.3, std_w=0.1),
}


def make_config(p, dtype):
    return {
        "architectures": ["BertModel"],
        "attention_probs_dropout_prob": 0.1,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": p["hidden"],
        "initializer_range": 0.02,
        "intermediate_size": p["inter"],
        "layer_norm_eps": p["eps"],
        "max_position_embeddings": p["max_pos"],
        "model_type": "bert",
        "num_attention_heads": p["heads"],
        "num_hidden_layers": p["layers"],
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "torch_dtype": {"f32": "float32", "f16": "float16", "bf16": "bfloat16"}[dtype],
        "type_vocab_size": p["type_vocab"],
        "use_cache": True,
        "vocab_size": p["vocab"],
    }


# ------------------------------------------------------------------------------------------------ weights
def tensor_kinds(cfg):
    """(canonical name, shape, kind) in a fixed order (the order fixes the random stream). Pooler last."""
    c = bert_reference.BertConfig(cfg)
    kinds = []
    for name, shape in c.expected_shapes().items():
        kind = "emb" if name.startswith("embeddings.") and "LayerNorm" not in name else \
            "ln_w" if name.endswith("LayerNorm.weight") else "ln_b" if name.endswith("LayerNorm.bias") else \
            "b" if name.endswith(".bias") else "w"
        kinds.append((name, shape, kind))
    kinds.append(("pooler.dense.weight", [c.hidden, c.hidden], "w"))
    kinds.append(("pooler.dense.bias", [c.hidden], "b"))
    return kinds


def random_weights(cfg, p, seed):
    """float64 arrays name -> ndarray. RandomState is frozen across numpy versions, so the bytes are reproducible."""
    rs = np.random.RandomState(seed)
    out = {}
    for name, shape, kind in tensor_kinds(cfg):
        if kind == "emb":
            a = rs.normal(0.0, p["std_emb"], shape)
        elif kind == "w":
            a = rs.normal(0.0, p["std_w"], shape)
        elif kind == "b":
            a = rs.normal(0.0, 0.1, shape)
        elif kind == "ln_w":
            a = rs.uniform(0.8, 1.2, shape)
        else:
            a = rs.uniform(-0.1, 0.1, shape)
        out[name] = a
    return out


def encode_dtype(a64, dtype):
    """float64 -> (safetensors dtype name, little-endian bytes). bf16 = float32 rounded to nearest even on the top 16 bits."""
    if dtype == "f32":
        return "F32", a64.astype("<f4").tobytes()
    if dtype == "f16":
        h = a64.astype("<f2")
        if not np.isfinite(h).all():
            raise ValueError("a weight does not fit in float16")
        return "F16", h.tobytes()
    u = a64.astype("<f4").view("<u4").astype(np.uint64)
    return "BF16", ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes()


def stored_name(canon, prefix, legacy_ln):
    if legacy_ln and "LayerNorm." in canon:
        canon = canon[:-len("weight")] + "gamma" if canon.endswith(".weight") else canon[:-len("bias")] + "beta"
    return prefix + canon


def write_safetensors(path, tensors):
    """tensors: {name: (dtype, shape, bytes)}. Header JSON padded with spaces to a multiple of 8, like the reference library."""
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for name in sorted(tensors):
        dt, shape, raw = tensors[name]
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for name in sorted(tensors):
            f.write(tensors[name][2])


# ------------------------------------------------------------------------------------------------ test ids
def make_cases(vocab, max_len, seed):
    """[(name, ids)]. Lengths from 1 to max_len, repeated tokens, ids from 0 to vocab-1, <s>=0 / </s>=2 like the real models."""
    if vocab < 12 or max_len < 8:
        raise ValueError("vocab must be >= 12 and max_len >= 8 to build the test ids")
    rs = np.random.RandomState(seed + 7919)

    def rnd(n):
        return [int(t) for t in rs.randint(0, vocab, n)]

    def span(n):  # n ids rising from 0 to vocab-1
        return [i * (vocab - 1) // (n - 1) for i in range(n)]
    a, b = vocab * 2 // 3, 8
    cases = [
        ("typical", [0, vocab // 4, vocab // 2 + 1, 5, 2]),
        ("repeated_tokens", [0, a, a, a, b, b, 2]),
        ("single_token", [vocab * 3 // 5]),
        ("single_token_id0", [0]),
        ("cls_sep_only", [0, 2]),
        ("same_token_x3", [5, 5, 5]),
        ("alternating", [9, 4] * 4),
        ("ascending_12", list(range(12))),
        ("descending_high", list(range(vocab - 1, vocab - 1 - min(20, vocab), -1))),
    ]
    for n in (16, 24, 48, 96, 192, 384):
        if n < max_len - 1:
            cases.append(("random_%d" % n, [0] + rnd(n - 2) + [2]))
    cases.append(("span_vocab_len_max_minus_1", span(max_len - 1)[::-1]))
    cases.append(("random_len_max", [0] + rnd(max_len - 2) + [2]))
    for name, ids in cases:
        assert 1 <= len(ids) <= max_len and all(0 <= t < vocab for t in ids), name
    return cases


# ------------------------------------------------------------------------------------------------ expected.json
def rounded(a, digits):
    return [float("%.*g" % (digits, x)) if digits else float(x) for x in np.asarray(a, dtype=np.float64).ravel()]


def _fmt(v, ind):
    """Compact JSON: numbers/short lists on one line, one row per line for lists of vectors."""
    pad = "  " * ind
    if isinstance(v, dict):
        items = ["%s  %s: %s" % (pad, json.dumps(k), _fmt(x, ind + 1)) for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(v, list) and v and isinstance(v[0], (list, dict)):
        return "[\n" + ",\n".join(pad + "  " + _fmt(x, ind + 1) for x in v) + "\n" + pad + "]"
    return json.dumps(v)


def build_expected(out, weights_name, args, prefix_of, p, cfg):
    m = bert_reference.BertModel.load(out, weights=weights_name)
    cases = []
    for k, (name, ids) in enumerate(make_cases(p["vocab"], args.max_len, args.seed)):
        arr, mask = m.pad([ids])  # the sequence alone, no padding: one forward pass serves every output
        h = m.forward_padded(arr, mask)
        c = {"name": name, "ids": ids, "pooled": rounded(m.pool(h, mask)[0], args.digits),
             "pooled_l2": rounded(m.pool(h, mask, True)[0], args.digits)}
        if k < 2:
            c["hidden"] = [rounded(row, args.digits) for row in h[0]]
        cases.append(c)
    return {"schema": SCHEMA, "preset": args.preset, "seed": args.seed, "dtype": args.dtype, "weight_files": prefix_of,
            "legacy_layernorm_names": bool(args.legacy_ln), "digits": args.digits, "pooling": "mean",
            "token_type_ids": "all 0", "position_ids": "0..len-1", "vocab_size": p["vocab"], "hidden_size": p["hidden"],
            "max_len": cfg["max_position_embeddings"], "cases": cases}


def main(argv=None):
    ap = argparse.ArgumentParser(description="BERT fixture with random weights + float64 reference outputs")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    ap.add_argument("--out", required=True, help="output directory (created)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--dtype", choices=["f32", "f16", "bf16"], default="f32")
    ap.add_argument("--prefix", default="", help='prefix of every tensor name, e.g. "bert."')
    ap.add_argument("--legacy-ln", action="store_true", help="name LayerNorm tensors gamma/beta")
    ap.add_argument("--vocab", type=int, help="vocabulary size (default: 64 tiny, 1000 minilm)")
    ap.add_argument("--max-len", type=int, help="longest test sequence (default: max_position_embeddings)")
    ap.add_argument("--digits", type=int, default=10, help="significant digits in expected.json, 0 = full float64")
    ap.add_argument("--no-prefixed-copy", action="store_true", help="do not write model_prefixed.safetensors")
    ap.add_argument("--no-expected", action="store_true", help="do not write expected.json")
    args = ap.parse_args(argv)
    try:
        p = dict(PRESETS[args.preset])
        if args.vocab:
            p["vocab"] = args.vocab
        if p["vocab"] < 12:
            raise ValueError("--vocab must be at least 12")
        args.max_len = args.max_len or p["max_pos"]
        if not 8 <= args.max_len <= p["max_pos"]:
            raise ValueError("--max-len must be in [8, %d]" % p["max_pos"])
        if not 0 <= args.digits <= 17:
            raise ValueError("--digits must be in [0, 17]")
        cfg = make_config(p, args.dtype)
        weights = random_weights(cfg, p, args.seed)
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(cfg, f, indent=2)
            f.write("\n")
        enc = {n: encode_dtype(a, args.dtype) for n, a in weights.items()}
        files = {"model.safetensors": args.prefix}
        if not args.prefix and not args.no_prefixed_copy:
            files["model_prefixed.safetensors"] = "bert."
        for fname, prefix in files.items():
            write_safetensors(os.path.join(args.out, fname),
                              {stored_name(n, prefix, args.legacy_ln): (dt, weights[n].shape, raw) for n, (dt, raw) in enc.items()})
        if not args.no_expected:
            exp = build_expected(args.out, "model.safetensors", args, files, p, cfg)
            with open(os.path.join(args.out, "expected.json"), "w", encoding="utf-8", newline="\n") as f:
                f.write(_fmt(exp, 0) + "\n")
    except (ValueError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    print("wrote %s (%s, %s, %d weight file(s))" % (args.out, args.preset, args.dtype, len(files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
