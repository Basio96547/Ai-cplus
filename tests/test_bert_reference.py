#!/usr/bin/env python3
"""Tests for scripts/bert_reference.py and scripts/make_bert_fixture.py. Needs numpy only; torch + transformers are used for
the Hugging Face cross-check when they are importable (`--hf` makes their absence a failure instead of a skip).
Checks:
  * the committed tests/data/bert_tiny/ is reproduced byte for byte by make_bert_fixture.py (deterministic) and its
    expected.json equals what bert_reference.py computes from the committed weights (plain and "bert."-prefixed names),
  * a padded batch of different-length sequences gives the same vectors as every sequence alone (float64 round-off),
  * a second implementation written differently (own safetensors parser, per-head / per-row loops, math.erf GELU) agrees,
  * the fixture is DISCRIMINATIVE: a list of plausible implementation bugs each moves the output far above float32 noise,
  * name / dtype variants (prefix, legacy gamma/beta, f16, bf16), the real MiniLM dimensions, error messages and the CLI,
  * Hugging Face transformers.BertModel (the real reference) agrees, in float32 and in float64.
Run:  python3 tests/test_bert_reference.py [--hf]
"""
import contextlib
import copy
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import bert_reference as br  # noqa: E402
import make_bert_fixture as mk  # noqa: E402

FIXTURE = os.path.join(ROOT, "tests", "data", "bert_tiny")
FAILS = 0
TMP = tempfile.mkdtemp(prefix="bert_ref_test_", dir=os.environ.get("TMPDIR") or None)


def check(ok, what):
    global FAILS
    print("  %s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        FAILS += 1


def make(name, *args):
    out = os.path.join(TMP, name)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = mk.main(list(args) + ["--out", out])
    assert rc == 0, "make_bert_fixture failed for %s" % name
    return out


def read(path):
    with open(path, "rb") as f:
        return f.read()


def raises(fn, text):
    try:
        fn()
    except ValueError as e:
        return text in str(e)
    return False


# ------------------------------------------------------------------------------------------ second implementation
def ref2_load(d, weights="model.safetensors"):
    """Own safetensors parser (struct / bytes, pure-python F16 and BF16 decoding) and own name lookup."""
    cfg = json.load(open(os.path.join(d, "config.json")))
    raw = read(os.path.join(d, weights))
    n = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8:8 + n].decode())
    base = 8 + n
    T = {}
    for name, e in hdr.items():
        if name == "__metadata__":
            continue
        b, en = e["data_offsets"]
        buf = raw[base + b:base + en]
        if e["dtype"] == "F32":
            vals = struct.unpack("<%df" % (len(buf) // 4), buf)
        elif e["dtype"] == "F16":
            vals = struct.unpack("<%de" % (len(buf) // 2), buf)
        elif e["dtype"] == "BF16":
            vals = [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in struct.unpack("<%dH" % (len(buf) // 2), buf)]
        else:
            continue
        T[name] = np.array(vals, dtype=np.float64).reshape(e["shape"])

    def get(canon):
        alts = [canon]
        if "LayerNorm" in canon:
            alts += [canon.replace(".weight", ".gamma").replace(".bias", ".beta")]
        for a in alts:
            for pre in ("", "bert."):
                if pre + a in T:
                    return T[pre + a]
        raise KeyError(canon)
    return cfg, get


def ref2_encode(cfg, get, ids, normalize=False):
    H, nh = cfg["hidden_size"], cfg["num_attention_heads"]
    dh, eps, L = H // nh, cfg["layer_norm_eps"], len(ids)

    def ln(v, g, b):
        mu = sum(v) / len(v)
        var = sum((a - mu) ** 2 for a in v) / len(v)
        return np.array([(a - mu) / math.sqrt(var + eps) * gg + bb for a, gg, bb in zip(v, g, b)])
    x = np.stack([ln(get("embeddings.word_embeddings.weight")[tok] + get("embeddings.position_embeddings.weight")[t] +
                     get("embeddings.token_type_embeddings.weight")[0],
                     get("embeddings.LayerNorm.weight"), get("embeddings.LayerNorm.bias")) for t, tok in enumerate(ids)])
    for layer in range(cfg["num_hidden_layers"]):
        p = "encoder.layer.%d." % layer
        ctx = np.zeros((L, H))
        for h in range(nh):  # head h owns rows h*dh..(h+1)*dh of the Q/K/V weights
            sl = slice(h * dh, (h + 1) * dh)
            Q, K, V = [x @ get(p + "attention.self.%s.weight" % w)[sl].T + get(p + "attention.self.%s.bias" % w)[sl]
                       for w in ("query", "key", "value")]
            for i in range(L):
                s = [float(np.dot(Q[i], K[j])) / math.sqrt(dh) for j in range(L)]
                mx = max(s)
                e = [math.exp(a - mx) for a in s]
                z = sum(e)
                ctx[i, sl] = sum((e[j] / z) * V[j] for j in range(L))
        a = ctx @ get(p + "attention.output.dense.weight").T + get(p + "attention.output.dense.bias")
        x = np.stack([ln(a[i] + x[i], get(p + "attention.output.LayerNorm.weight"), get(p + "attention.output.LayerNorm.bias")) for i in range(L)])
        u = x @ get(p + "intermediate.dense.weight").T + get(p + "intermediate.dense.bias")
        g = np.array([[0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in row] for row in u])
        f = g @ get(p + "output.dense.weight").T + get(p + "output.dense.bias")
        x = np.stack([ln(f[i] + x[i], get(p + "output.LayerNorm.weight"), get(p + "output.LayerNorm.bias")) for i in range(L)])
    v = x.sum(axis=0) / L
    return v / max(math.sqrt(float((v * v).sum())), 1e-12) if normalize else v


# ------------------------------------------------------------------------------------------ helpers on models
def mutated(m, fn):
    """A copy of model m whose (float64) parameters / config were changed by fn(params, cfg)."""
    for c in m.names:
        m.p(c)
    m2 = br.BertModel(copy.copy(m.cfg), m.st)
    m2._cache = {k: v.copy() for k, v in m._cache.items()}
    fn(m2._cache, m2.cfg)
    return m2


def case_ids(exp):
    return [c["ids"] for c in exp["cases"]]


def maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


# ------------------------------------------------------------------------------------------ test sections
def test_fixture(exp):
    print("committed fixture tests/data/bert_tiny")
    out = make("repro", "--preset", "tiny")
    for f in ("config.json", "model.safetensors", "model_prefixed.safetensors", "expected.json"):
        check(read(os.path.join(out, f)) == read(os.path.join(FIXTURE, f)), "%s reproduced byte for byte by make_bert_fixture.py" % f)
    out2 = make("repro_again", "--preset", "tiny")
    check(read(os.path.join(out, "expected.json")) == read(os.path.join(out2, "expected.json")), "two runs give identical bytes")
    check(read(os.path.join(make("seed2", "--preset", "tiny", "--seed", "1", "--no-expected"), "model.safetensors"))
          != read(os.path.join(FIXTURE, "model.safetensors")), "another seed gives other weights")
    check(os.path.isfile(os.path.join(FIXTURE, "README.md")), "README.md present")

    cases = exp["cases"]
    lens = [len(c["ids"]) for c in cases]
    allids = [t for c in cases for t in c["ids"]]
    cfg = json.load(open(os.path.join(FIXTURE, "config.json")))
    check(len(cases) >= 10, "%d cases (>= 10)" % len(cases))
    check(min(lens) == 1 and max(lens) == cfg["max_position_embeddings"], "lengths from %d to %d = max_position_embeddings" % (min(lens), max(lens)))
    check(len(set(lens)) >= len(lens) - 1, "lengths %s are (nearly) all different" % sorted(lens))
    check(min(allids) == 0 and max(allids) == cfg["vocab_size"] - 1, "ids span 0..vocab-1 (%d of %d distinct ids used)" % (len(set(allids)), cfg["vocab_size"]))
    check(any(len(set(c["ids"])) < len(c["ids"]) for c in cases), "some case repeats tokens")
    check(any(c["ids"] == [t] for c in cases for t in range(cfg["vocab_size"])), "a case is a single token")
    check(sum("hidden" in c for c in cases) == 2 and "hidden" in cases[0] and "hidden" in cases[1], "hidden states only in the first two cases")
    check(all(len(c["pooled"]) == cfg["hidden_size"] and len(c["pooled_l2"]) == cfg["hidden_size"] for c in cases), "vector sizes")
    check(all(abs(sum(x * x for x in c["pooled_l2"]) - 1) < 1e-8 for c in cases), "pooled_l2 are unit vectors")

    # expected.json against the reference run on the committed weight files (plain and bert.-prefixed)
    for wf, prefix in exp["weight_files"].items():
        m = br.BertModel.load(FIXTURE, weights=wf)
        d = max(maxdiff(m.encode([c["ids"]])[0], c["pooled"]) for c in cases)
        dl = max(maxdiff(m.encode([c["ids"]], normalize=True)[0], c["pooled_l2"]) for c in cases)
        dh = max(maxdiff(m.hidden_states(c["ids"]), c["hidden"]) for c in cases[:2])
        check(d < 1e-9 and dl < 1e-9 and dh < 1e-9,
              "%s (prefix '%s'): expected.json equals bert_reference.py, max |diff| pooled %.1e, l2 %.1e, hidden %.1e" % (wf, prefix, d, dl, dh))
    return br.BertModel.load(FIXTURE)


def test_batching(m, exp):
    print("padded batch == each sequence alone")
    seqs = case_ids(exp)
    single = m.encode(seqs, mode="single")
    batch = m.encode(seqs, mode="batch")
    check(maxdiff(single, batch) < 1e-12, "all %d cases as one batch: max |diff| %.2e" % (len(seqs), maxdiff(single, batch)))
    check(maxdiff(m.encode(seqs, mode="batch", pad_to=m.cfg.max_pos), single) < 1e-12,
          "padded to max_position_embeddings (static shape): max |diff| %.2e" % maxdiff(m.encode(seqs, mode="batch", pad_to=m.cfg.max_pos), single))
    check(maxdiff(m.encode(seqs, True, "batch"), m.encode(seqs, True, "single")) < 1e-12, "same with L2 normalisation")
    rs = np.random.RandomState(5)
    worst = 0.0
    for trial in range(20):
        pick = rs.permutation(len(seqs))[:rs.randint(1, len(seqs) + 1)]
        sub = [seqs[i] for i in pick]
        pad_id = int(rs.randint(0, m.cfg.vocab))  # whatever sits in the padding must not matter
        got = m.encode(sub, mode="batch", pad_to=int(rs.randint(max(len(s) for s in sub), m.cfg.max_pos + 1)), pad_id=pad_id)
        worst = max(worst, maxdiff(got, single[pick]))
    check(worst < 1e-12, "20 random sub-batches / orders / pad lengths / pad ids: max |diff| %.2e" % worst)
    # hidden states of the real positions too
    ids, mask = m.pad(seqs)
    hs = m.forward_padded(ids, mask)
    w = max(maxdiff(hs[b, :len(s)], m.hidden_states(s)) for b, s in enumerate(seqs))
    check(w < 1e-12, "hidden states of real positions are the same in a batch: max |diff| %.2e" % w)


def test_second_implementation(d, weights, seqs, label, m=None):
    cfg, get = ref2_load(d, weights)
    m = m or br.BertModel.load(d, weights=weights)
    worst = 0.0
    for s in seqs:
        worst = max(worst, maxdiff(ref2_encode(cfg, get, s), m.encode([s])[0]), maxdiff(ref2_encode(cfg, get, s, True), m.encode([s], True)[0]))
    check(worst < 1e-12, "%s: second implementation agrees on %d sequences, max |diff| %.2e" % (label, len(seqs), worst))


def test_discriminative(m, exp):
    print("the fixture detects plausible bugs (float32 round-off is ~1e-6; limit 1e-2 unless noted)")
    seqs = case_ids(exp)
    base = m.encode(seqs)

    def rep(name, m2=None, got=None, limit=1e-2):
        with np.errstate(invalid="ignore"):  # a lone [0] with an id-derived mask has no key at all: softmax of nothing = NaN
            got = m2.encode(seqs) if got is None else got()
        d = maxdiff(got, base)
        check(not d <= limit, "%-38s changes the pooled vectors by %s (limit %g)" % (name, "NaN" if d != d else "%.2e" % d, limit))

    def setp(pred, fn):  # mutation: apply fn to every parameter whose name satisfies pred
        def f(P, c):
            for k in list(P):
                if pred(k):
                    P[k] = fn(P[k])
        return f
    rep("position ids offset by 2 (RoBERTa)", mutated(m, setp(lambda k: k == "embeddings.position_embeddings.weight", lambda a: np.roll(a, -2, axis=0))))
    rep("token_type id 1 instead of 0", mutated(m, setp(lambda k: "token_type" in k, lambda a: a[::-1].copy())))
    rep("token-type embedding left out", mutated(m, setp(lambda k: "token_type" in k, np.zeros_like)))
    rep("position embedding left out", mutated(m, setp(lambda k: "position_embeddings" in k, np.zeros_like)))
    rep("Q/K/V biases dropped", mutated(m, setp(lambda k: "attention.self." in k and k.endswith(".bias"), np.zeros_like)))
    rep("attention output bias dropped", mutated(m, setp(lambda k: "attention.output.dense.bias" in k, np.zeros_like)))
    rep("FFN input bias dropped", mutated(m, setp(lambda k: "intermediate.dense.bias" in k, np.zeros_like)))
    rep("FFN output bias dropped", mutated(m, setp(lambda k: k.endswith("output.dense.bias") and "attention" not in k, np.zeros_like)))
    rep("LayerNorm beta ignored", mutated(m, setp(lambda k: "LayerNorm.bias" in k, np.zeros_like)))
    rep("LayerNorm gamma ignored", mutated(m, setp(lambda k: "LayerNorm.weight" in k, np.ones_like)))
    rep("embedding LayerNorm affine ignored", mutated(m, setp(lambda k: k.startswith("embeddings.LayerNorm"), lambda a: np.ones_like(a) if a.min() > 0.5 else np.zeros_like(a))))
    rep("eps 1e-12 instead of config eps", mutated(m, lambda P, c: setattr(c, "eps", 1e-12)))
    rep("eps 1e-5 instead of config eps", mutated(m, lambda P, c: setattr(c, "eps", 1e-5)))
    rep("1/sqrt(head_dim) score scale missing", mutated(m, setp(lambda k: "self.query" in k, lambda a: a * math.sqrt(m.cfg.head_dim))))
    rep("Q weight transposed", mutated(m, setp(lambda k: "self.query.weight" in k, lambda a: a.reshape(a.shape[::-1]).T.copy())))
    rep("FFN weight read as [in, out] layout", mutated(m, setp(lambda k: k.endswith("intermediate.dense.weight"), lambda a: a.reshape(a.shape[::-1]).T.copy())))

    def half_heads(P, c):
        c.heads //= 2
        c.head_dim = c.hidden // c.heads
    rep("half the attention heads", mutated(m, half_heads))
    old = br.gelu
    try:
        # tanh-GELU differs from erf-GELU by at most 4.7e-4 per activation: a subtle bug, only a tight tolerance (1e-5 .. 1e-4) catches it
        for name, fn, limit in (("tanh-approximated GELU", lambda x: 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3))), 1e-4),
                                ("sigmoid-approximated GELU", lambda x: x / (1.0 + np.exp(-1.702 * x)), 1e-2),
                                ("ReLU", lambda x: np.maximum(x, 0.0), 1e-2)):
            br.gelu = fn
            rep(name, m, limit=limit)
    finally:
        br.gelu = old
    old_ln = br.layer_norm
    try:
        def ln_unbiased(x, g, b, eps):
            mu = x.mean(-1, keepdims=True)
            return (x - mu) / np.sqrt(((x - mu) ** 2).sum(-1, keepdims=True) / (x.shape[-1] - 1) + eps) * g + b
        br.layer_norm = ln_unbiased
        rep("LayerNorm with unbiased variance", m)
    finally:
        br.layer_norm = old_ln
    # mask / pooling mistakes: sequences of different lengths padded together
    ids, mask = m.pad(seqs)
    full = np.ones_like(mask)
    hs = m.forward_padded(ids, mask)
    check(any(s[0] == 0 for s in seqs) and [0] in seqs, "<s> (= pad_token_id 0) occurs as a real token, once even alone")
    rep("no key padding mask in attention", got=lambda: m.pool(m.forward_padded(ids, full), mask))
    rep("mean over the padded positions too", got=lambda: m.pool(hs, full))
    rep("mask built from id != pad_token_id", got=lambda: m.pool(m.forward_padded(ids, ids != 0), ids != 0))
    rep("CLS pooling (first token)", got=lambda: np.stack([hs[b, 0] for b in range(len(seqs))]))
    rep("max pooling", got=lambda: np.stack([hs[b, :len(s)].max(axis=0) for b, s in enumerate(seqs)]))
    rep("sum pooling", got=lambda: np.stack([hs[b, :len(s)].sum(axis=0) for b, s in enumerate(seqs)]))
    check(maxdiff(m.encode(seqs), base) == 0.0, "the unmodified model is restored afterwards")


def test_variants(exp):
    print("name and dtype variants")
    seqs = case_ids(exp)
    ref = br.BertModel.load(FIXTURE).encode(seqs)
    for label, args, wf in (("--prefix bert.", ["--prefix", "bert."], "model.safetensors"),
                            ("--legacy-ln", ["--legacy-ln"], "model.safetensors"),
                            ("--prefix bert. --legacy-ln", ["--prefix", "bert.", "--legacy-ln"], "model.safetensors"),
                            ("default model_prefixed.safetensors", [], "model_prefixed.safetensors")):
        d = make("v_" + label.replace(" ", "_"), "--preset", "tiny", "--no-expected", *args)
        names = list(br.SafeTensors(os.path.join(d, wf)).tensors)
        m = br.BertModel.load(d, weights=wf)
        check(maxdiff(m.encode(seqs), ref) == 0.0, "%s: identical vectors (%d tensors, e.g. %s)" % (label, len(names), sorted(names)[0]))
        if "legacy" in label:
            check(any(n.endswith("LayerNorm.gamma") for n in names) and not any(n.endswith("LayerNorm.weight") for n in names), "  gamma/beta names are used")
        if "prefix" in label:
            check(all(n.startswith("bert.") for n in names), "  every name starts with bert.")
        check(any(n.endswith("pooler.dense.weight") for n in names), "  pooler tensors are present (and ignored)")
        test_second_implementation(d, wf, seqs[:6], "  " + label)
    for dt, tol in (("f16", 0.05), ("bf16", 0.2)):
        d = make("dt_" + dt, "--preset", "tiny", "--dtype", dt)
        st = br.SafeTensors(os.path.join(d, "model.safetensors"))
        kinds = {v[0] for v in st.tensors.values()}
        m = br.BertModel.load(d)
        w32 = br.BertModel.load(FIXTURE)
        ew = {"f16": 2.0 ** -11, "bf16": 2.0 ** -8}[dt]
        rel = max(float(np.abs(m.p(c) - w32.p(c)).max() / np.abs(w32.p(c)).max()) for c in m.names)
        check(kinds == {dt.upper()} and rel <= ew * 1.01, "%s: stored as %s, weights equal the f32 ones to relative %.1e (<= %.1e)" % (dt, kinds, rel, ew))
        d_out = maxdiff(m.encode(seqs), ref)
        check(d_out < tol, "%s: outputs stay within %.3f of the f32 fixture (%.4f)" % (dt, tol, d_out))
        exp2 = json.load(open(os.path.join(d, "expected.json")))
        check(exp2["dtype"] == dt and max(maxdiff(m.encode([c["ids"]])[0], c["pooled"]) for c in exp2["cases"]) < 1e-9,
              "%s: expected.json is computed from the stored (rounded) weights" % dt)
        test_second_implementation(d, "model.safetensors", seqs[:6], dt + " (pure-python F16/BF16 decoding)")
    # bf16 rounding is round-to-nearest-even on the float32 value
    probe = np.array([1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, 1.0 + 2.0 ** -9, 1.0 - 2.0 ** -10])
    got = (np.frombuffer(mk.encode_dtype(probe, "bf16")[1], "<u2").astype(np.uint32) << 16).view(np.float32)
    check(list(got) == [1.0, 1.0 + 2.0 ** -6, 1.0, 1.0], "bf16 rounds to nearest even (1+2^-8 -> 1, 1+3*2^-8 -> 1+2^-6)")


def test_minilm():
    print("minilm preset (real MiniLM-L12 dimensions, small vocab)")
    d = make("minilm", "--preset", "minilm", "--vocab", "50", "--max-len", "40", "--no-prefixed-copy")
    cfg = json.load(open(os.path.join(d, "config.json")))
    dims = (cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["intermediate_size"], cfg["max_position_embeddings"],
            cfg["type_vocab_size"], cfg["layer_norm_eps"], cfg["vocab_size"])
    check(dims == (384, 12, 12, 1536, 512, 2, 1e-12, 50), "dimensions %s" % (dims,))
    check(not os.path.exists(os.path.join(d, "model_prefixed.safetensors")), "--no-prefixed-copy honoured")
    exp = json.load(open(os.path.join(d, "expected.json")))
    seqs = case_ids(exp)
    m = br.BertModel.load(d)
    check(max(len(s) for s in seqs) == 40 and min(len(s) for s in seqs) == 1, "cases from 1 to --max-len 40 tokens")
    check(max(maxdiff(m.encode([c["ids"]])[0], c["pooled"]) for c in exp["cases"]) < 1e-9, "expected.json equals the reference")
    check(maxdiff(m.encode(seqs, mode="batch"), m.encode(seqs, mode="single")) < 1e-11,
          "batch == single, max |diff| %.2e" % maxdiff(m.encode(seqs, mode="batch"), m.encode(seqs, mode="single")))
    base = m.encode(seqs)
    check(float(np.abs(base).max()) < 20 and float(base.std()) > 0.5, "activations are sane (|x| < 20, std %.2f)" % base.std())
    pick = [s for s in seqs if len(s) <= 24]
    test_second_implementation(d, "model.safetensors", pick, "minilm dims", m)
    d2 = make("minilm_bf16", "--preset", "minilm", "--vocab", "50", "--max-len", "10", "--dtype", "bf16", "--prefix", "bert.", "--legacy-ln", "--no-expected")
    m2 = br.BertModel.load(d2)
    check(m2.cfg.hidden == 384 and maxdiff(m2.encode(seqs[:3]), base[:3]) < 0.5, "bf16 + prefix + gamma/beta variant loads and stays close")
    return d


def test_errors(m):
    print("bad input raises readable errors")
    V, P = m.cfg.vocab, m.cfg.max_pos
    check(raises(lambda: m.encode([[0, V]]), "outside the vocabulary"), "token id == vocab_size")
    check(raises(lambda: m.encode([[0, -1]]), "outside the vocabulary"), "negative token id")
    check(raises(lambda: m.encode([[1] * (P + 1)]), "max_position_embeddings"), "sequence longer than max_position_embeddings")
    check(raises(lambda: m.encode([[]]), "empty"), "empty sequence")
    check(raises(lambda: m.encode([]), "no sequences"), "no sequences")
    check(raises(lambda: m.encode([[1, 2]], mode="batch", pad_to=1), "pad_to"), "pad_to shorter than the sequence")
    good = os.path.join(FIXTURE, "model.safetensors")
    raw = read(good)
    bad = os.path.join(TMP, "bad")
    os.makedirs(bad, exist_ok=True)
    shutil.copy(os.path.join(FIXTURE, "config.json"), bad)

    def write(b, name="model.safetensors"):
        with open(os.path.join(bad, name), "wb") as f:
            f.write(b)
    write(raw[:len(raw) // 2])
    check(raises(lambda: br.BertModel.load(bad), "truncated"), "truncated file")
    write(raw[:5])
    check(raises(lambda: br.BertModel.load(bad), "not a safetensors"), "file shorter than 8 bytes")
    write(struct.pack("<Q", 10 ** 9) + raw[8:])
    check(raises(lambda: br.BertModel.load(bad), "header size"), "absurd header size")
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    h2 = dict(hdr)
    del h2["encoder.layer.1.output.dense.bias"]
    hb = json.dumps(h2).encode()
    hb += b" " * (-len(hb) % 8)
    write(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
    check(raises(lambda: br.BertModel.load(bad), "missing tensor 'encoder.layer.1.output.dense.bias'"), "missing tensor named in the message")
    h3 = json.loads(json.dumps(hdr))
    h3["encoder.layer.0.intermediate.dense.weight"]["shape"] = [32, 65]
    hb = json.dumps(h3).encode()
    hb += b" " * (-len(hb) % 8)
    write(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
    check(raises(lambda: br.BertModel.load(bad), "needs"), "shape that disagrees with the byte range")
    h3["encoder.layer.0.intermediate.dense.weight"]["shape"] = [32, 64]
    hb = json.dumps(h3).encode()
    hb += b" " * (-len(hb) % 8)
    write(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
    check(raises(lambda: br.BertModel.load(bad), "has shape [32, 64], config says [64, 32]"), "transposed weight shape named in the message")
    h4 = json.loads(json.dumps(hdr))
    h4["encoder.layer.0.intermediate.dense.weight"]["dtype"] = "I32"
    hb = json.dumps(h4).encode()
    hb += b" " * (-len(hb) % 8)
    write(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
    check(raises(lambda: br.BertModel.load(bad).encode([[1]]), "unsupported dtype I32"), "unsupported dtype of a needed tensor")
    # config problems
    write(raw)
    cfg = json.load(open(os.path.join(FIXTURE, "config.json")))
    for key, val, text in (("position_embedding_type", "relative_key", "position_embedding_type"), ("hidden_act", "gelu_new", "hidden_act"),
                           ("model_type", "xlm-roberta", "model_type"), ("num_attention_heads", 5, "not divisible"), ("vocab_size", 70, "does not match")):
        c2 = dict(cfg)
        c2[key] = val
        json.dump(c2, open(os.path.join(bad, "config.json"), "w"))
        check(raises(lambda: br.BertModel.load(bad), text), "config %s=%r rejected" % (key, val))
    check(raises(lambda: br.BertModel.load(os.path.join(TMP, "nonexistent")), "not found"), "missing model directory")
    # pooler tensors of another dtype / extra tensors are ignored
    h5 = json.loads(json.dumps(hdr))
    h5["embeddings.position_ids"] = {"dtype": "I64", "shape": [1, 4], "data_offsets": [0, 32]}
    hb = json.dumps(h5).encode()
    hb += b" " * (-len(hb) % 8)
    write(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
    json.dump(cfg, open(os.path.join(bad, "config.json"), "w"))
    check(maxdiff(br.BertModel.load(bad).encode([[1, 2, 3]]), m.encode([[1, 2, 3]])) == 0.0, "an extra I64 embeddings.position_ids tensor is ignored")


def test_cli(exp):
    print("command line")
    script = os.path.join(ROOT, "scripts", "bert_reference.py")

    def run(*a):
        r = subprocess.run([sys.executable, script, *a], capture_output=True, text=True)
        return r.returncode, r.stdout, r.stderr
    c0 = exp["cases"][0]
    rc, out, err = run(FIXTURE, "--ids", ",".join(map(str, c0["ids"])))
    v = json.loads(out)
    check(rc == 0 and len(v) == 32 and maxdiff(v, c0["pooled"]) < 1e-9, "--ids prints the pooled vector as JSON (max |diff| to expected %.1e)" % maxdiff(v, c0["pooled"]))
    rc, out, err = run(FIXTURE, "--ids", ",".join(map(str, c0["ids"])), "--normalize")
    check(rc == 0 and maxdiff(json.loads(out), c0["pooled_l2"]) < 1e-9, "--normalize prints the L2-normalised vector")
    rc, out, err = run(FIXTURE, "--ids-file", os.path.join(FIXTURE, "expected.json"), "--check-batch")
    vs = json.loads(out)
    check(rc == 0 and len(vs) == len(exp["cases"]) and max(maxdiff(a, c["pooled"]) for a, c in zip(vs, exp["cases"])) < 1e-9 and "max |batch - single|" in err,
          "--ids-file expected.json (cases object) with --check-batch: %s" % err.strip())
    lst = os.path.join(TMP, "ids.json")
    json.dump([[0, 5, 9, 2], [7]], open(lst, "w"))
    rc, out, err = run(FIXTURE, "--ids-file", lst, "--batch", "--pad-to", "32", "--weights", "model_prefixed.safetensors")
    ref = br.BertModel.load(FIXTURE).encode([[0, 5, 9, 2], [7]])
    check(rc == 0 and maxdiff(json.loads(out), ref) < 1e-12, "--ids-file list of lists, --batch --pad-to 32, --weights model_prefixed.safetensors")
    rc, out, err = run(FIXTURE, "--ids-file", lst, "--batch", "--pad-to", "33")
    check(rc == 2 and "pad_to" in err, "--pad-to beyond max_position_embeddings")
    rc, out, err = run(FIXTURE, "--ids", "0,5,9,2", "--hidden")
    h = json.loads(out)
    check(rc == 0 and len(h) == 4 and len(h[0]) == 32 and maxdiff(h, br.BertModel.load(FIXTURE).hidden_states([0, 5, 9, 2])) < 1e-12, "--hidden prints [len][hidden]")
    rc, out, err = run(FIXTURE, "--ids", "0,5,99")
    check(rc == 2 and "outside the vocabulary" in err and out == "", "bad id: exit 2 and a message on stderr")
    rc, out, err = run(FIXTURE, "--ids", "0,x")
    check(rc == 2 and "comma separated" in err, "non-integer id")
    rc, out, err = run(os.path.join(TMP, "nope"), "--ids", "1")
    check(rc == 2 and "not found" in err, "missing model")


# ------------------------------------------------------------------------------------------ Hugging Face
def test_hf(dirs, required):
    print("Hugging Face transformers.BertModel cross-check")
    try:
        import torch
        import transformers
        from transformers import BertModel
    except Exception as e:  # ImportError, or OSError when the CUDA libs of a GPU wheel are missing
        if required:
            check(False, "torch / transformers could not be imported: %s" % e)
        else:
            print("  skip torch / transformers not importable (%s); run with --hf on a machine that has them" % str(e).splitlines()[0][:80])
        return
    print("  torch %s, transformers %s" % (torch.__version__, transformers.__version__))
    torch.manual_seed(0)
    worst32 = worst64 = 0.0
    for label, d, wf, seqs, tol32 in dirs:
        hf_dir = os.path.join(TMP, "hf_" + label.replace(" ", "_"))
        os.makedirs(hf_dir, exist_ok=True)
        shutil.copy(os.path.join(d, "config.json"), hf_dir)
        shutil.copy(os.path.join(d, wf), os.path.join(hf_dir, "model.safetensors"))
        m = br.BertModel.load(d, weights=wf)
        ref = m.encode(seqs)
        ref_l2 = m.encode(seqs, True)
        ref_h = [m.hidden_states(s) for s in seqs]
        for dt, name in ((torch.float32, "float32"), (torch.float64, "float64")):
            for impl in ("eager", "sdpa"):
                try:
                    model = BertModel.from_pretrained(hf_dir, attn_implementation=impl).eval().to(dt)
                except Exception as e:
                    check(False, "%s: BertModel.from_pretrained failed: %s" % (label, str(e).splitlines()[0][:100]))
                    continue
                # (1) one padded batch with an attention mask, (2) each sequence alone
                T = max(len(s) for s in seqs)
                ids = torch.zeros((len(seqs), T), dtype=torch.long)
                am = torch.zeros((len(seqs), T), dtype=torch.long)
                for b, s in enumerate(seqs):
                    ids[b, :len(s)] = torch.tensor(s)
                    am[b, :len(s)] = 1
                with torch.no_grad():
                    hb = model(input_ids=ids, attention_mask=am).last_hidden_state.double().numpy()
                    hs = [model(input_ids=torch.tensor([s])).last_hidden_state.double().numpy()[0] for s in seqs]
                mask = am.numpy().astype(bool)
                pooled_b = br.BertModel.pool(hb, mask)
                pooled_s = np.stack([h.mean(axis=0) for h in hs])
                l2 = pooled_b / np.maximum(np.linalg.norm(pooled_b, axis=1, keepdims=True), 1e-12)
                dpool = max(maxdiff(pooled_b, ref), maxdiff(pooled_s, ref))
                dl2 = maxdiff(l2, ref_l2)
                dhid = max(maxdiff(h, r) for h, r in zip(hs, ref_h))
                tol = tol32 if name == "float32" else 1e-10
                ok = max(dpool, dl2, dhid) < tol
                check(ok, "%-30s %-7s %-5s pooled %.2e, l2 %.2e, hidden %.2e (limit %.0e, %d sequences)" % (label, name, impl, dpool, dl2, dhid, tol, len(seqs)))
                if name == "float32":
                    worst32 = max(worst32, dpool, dl2, dhid)
                else:
                    worst64 = max(worst64, dpool, dl2, dhid)
    print("  worst difference: float32 %.2e, float64 %.2e" % (worst32, worst64))


def main():
    require_hf = "--hf" in sys.argv[1:]
    exp = json.load(open(os.path.join(FIXTURE, "expected.json")))
    try:
        m = test_fixture(exp)
        test_batching(m, exp)
        print("second implementation (own parser, per-head / per-row loops, math.erf)")
        test_second_implementation(FIXTURE, "model.safetensors", case_ids(exp), "tiny plain", m)
        test_second_implementation(FIXTURE, "model_prefixed.safetensors", case_ids(exp), "tiny prefixed")
        test_discriminative(m, exp)
        test_variants(exp)
        mini = test_minilm()
        test_errors(m)
        test_cli(exp)
        few = case_ids(exp)[:6]
        # float32 limit: 1e-5 absolute (entries are of order 1). The minilm dimensions (12 layers, fan-in up to 1536) get 4e-5: that
        # gap is HF's own float32 round-off, its float64 run agrees with the reference to ~1e-14
        hf = [("tiny", FIXTURE, "model.safetensors", case_ids(exp), 1e-5),
              ("tiny bert.-prefixed", FIXTURE, "model_prefixed.safetensors", few, 1e-5),
              ("tiny gamma/beta + bert.", make("hf_legacy", "--preset", "tiny", "--prefix", "bert.", "--legacy-ln", "--no-expected"), "model.safetensors", few, 1e-5),
              ("tiny stored as f16", make("hf_f16", "--preset", "tiny", "--dtype", "f16", "--no-expected"), "model.safetensors", few, 1e-5),
              ("tiny stored as bf16", make("hf_bf16", "--preset", "tiny", "--dtype", "bf16", "--no-expected"), "model.safetensors", few, 1e-5),
              ("minilm dims", mini, "model.safetensors", case_ids(json.load(open(os.path.join(mini, "expected.json")))), 4e-5)]
        test_hf(hf, require_hf)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("\n%s" % ("ALL BERT REFERENCE TESTS PASSED" if FAILS == 0 else "%d CHECK(S) FAILED" % FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
