#!/usr/bin/env python3
"""Independent float64 reference of a BERT sentence encoder (numpy only, no torch / safetensors package).

It exists to verify the C++ BERT graph numerically, so it shares no code with it. Models: paraphrase-multilingual-
MiniLM-L12-v2 and multilingual-e5-small (plain BertModel: absolute positions starting at 0, token_type 0, post-LN, GELU(erf),
mean pooling over the non-padding tokens; e5 additionally L2-normalises, paraphrase-multilingual does not).

Usage (MODEL_DIR holds config.json + model.safetensors; a path to a .safetensors file works too, config.json next to it):
  python3 scripts/bert_reference.py MODEL_DIR --ids 0,5,9,2 [--normalize]        pooled vector as a JSON list
  python3 scripts/bert_reference.py MODEL_DIR --ids-file cases.json [--normalize]  JSON list of pooled vectors
Options: --weights NAME  other weights file inside MODEL_DIR (e.g. model_prefixed.safetensors)
         --hidden        print the last-layer hidden states [len][hidden] instead of the pooled vector
         --batch         compute all sequences as ONE padded batch (default: each sequence alone); --pad-to N sets its length
         --check-batch   compute both ways and fail (exit 3) unless they agree to 1e-9 (max diff goes to stderr)
--ids-file is a JSON list of id lists, or an object with "cases": [{"ids": [...]}, ...] (tests/data/bert_tiny/expected.json).
The ids are what the encoder sees, <s> ... </s> included (the tokenizer is not part of this reference).

Library use:  m = BertModel.load(dir);  m.encode([[0, 5, 9, 2], [0, 7, 2]], normalize=False, mode="batch"|"single")

Checkpoint conventions handled (as found on the hub): tensor names with or without a prefix before "embeddings."
("bert.", "model.", ...), LayerNorm weight/bias or the old gamma/beta, F32 / F16 / BF16 / F64 storage, extra tensors
(pooler.*, cls.*, embeddings.position_ids as I64) are ignored. Linear weights are [out, in].

Padding: a batch is padded to the longest sequence (or --pad-to); the key padding mask hides pad positions from attention
and from the pooling, so a sequence gives the same vector alone and in a batch (float64 round-off only). The mask comes from
the sequence LENGTHS, never from comparing ids with pad_token_id (<s> can legitimately be id 0).
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------------------------------- safetensors
_NP_DTYPE = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "F64": "<f8"}
_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def to_float64(raw, dtype):
    """Raw stored array (numpy dtype '<f4' / '<f2' / '<u2' for BF16 / '<f8') -> float64 values, exactly."""
    if dtype == "BF16":  # bfloat16 is the top half of a float32
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return raw.astype(np.float64)


class SafeTensors:
    """Lazy reader: 8-byte little-endian header size N, N bytes of JSON header, then the raw tensor data."""

    def __init__(self, path):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) < 8:
                raise ValueError("%s: not a safetensors file (shorter than 8 bytes)" % path)
            n = struct.unpack("<Q", head)[0]
            if n > size - 8:
                raise ValueError("%s: header size %d exceeds the file size %d (truncated or not safetensors)" % (path, n, size))
            try:
                header = json.loads(f.read(n).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise ValueError("%s: unreadable safetensors header: %s" % (path, e))
        if not isinstance(header, dict):
            raise ValueError("%s: safetensors header is not a JSON object" % path)
        self.data_start = 8 + n
        self.data_size = size - self.data_start
        self.tensors = {}  # name -> (dtype, shape, begin, end)
        for name, v in header.items():
            if name == "__metadata__":
                continue
            try:
                dtype, shape, (begin, end) = v["dtype"], [int(d) for d in v["shape"]], v["data_offsets"]
            except (KeyError, TypeError, ValueError):
                raise ValueError("%s: malformed header entry for tensor '%s'" % (path, name))
            count = 1
            for d in shape:
                count *= d
            if dtype in _ITEMSIZE and (count * _ITEMSIZE[dtype] != end - begin):
                raise ValueError("%s: tensor '%s' %s %s needs %d bytes but data_offsets span %d" %
                                 (path, name, dtype, shape, count * _ITEMSIZE[dtype], end - begin))
            if begin < 0 or end < begin or end > self.data_size:
                raise ValueError("%s: tensor '%s' data_offsets [%d, %d) lie outside the data section (%d bytes): file truncated?" %
                                 (path, name, begin, end, self.data_size))
            self.tensors[name] = (dtype, shape, begin, end)

    def __contains__(self, name):
        return name in self.tensors

    def shape(self, name):
        return self.tensors[name][1]

    def _raw(self, name):
        dtype, shape, begin, _ = self.tensors[name]
        if dtype not in _NP_DTYPE:
            raise ValueError("%s: tensor '%s' has unsupported dtype %s (supported: F32, F16, BF16, F64)" % (self.path, name, dtype))
        if not shape or 0 in shape:
            raise ValueError("%s: tensor '%s' has empty shape %s" % (self.path, name, shape))
        return dtype, np.memmap(self.path, dtype=_NP_DTYPE[dtype], mode="r", offset=self.data_start + begin, shape=tuple(shape))

    def get(self, name):
        dtype, raw = self._raw(name)
        return to_float64(np.asarray(raw), dtype)

    def rows(self, name, index):
        """Gather rows of a 2-D tensor (embedding lookup) without converting the whole table to float64."""
        dtype, raw = self._raw(name)
        return to_float64(np.asarray(raw[index]), dtype)


# ---------------------------------------------------------------------------------------------------- config
class BertConfig:
    DEFAULTS = {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072,
                "hidden_act": "gelu", "layer_norm_eps": 1e-12, "max_position_embeddings": 512, "type_vocab_size": 2,
                "vocab_size": 30522, "position_embedding_type": "absolute", "model_type": "bert"}

    def __init__(self, d):
        c = dict(self.DEFAULTS)
        c.update({k: v for k, v in d.items() if v is not None})
        if c["model_type"] != "bert":
            raise ValueError("config model_type '%s' is not 'bert' (RoBERTa / XLM-R style models offset the position ids by 2: "
                             "not what this reference does)" % c["model_type"])
        if c["position_embedding_type"] != "absolute":
            raise ValueError("position_embedding_type '%s' is not supported (only 'absolute')" % c["position_embedding_type"])
        if c["hidden_act"] != "gelu":
            raise ValueError("hidden_act '%s' is not supported (only the exact erf 'gelu')" % c["hidden_act"])
        self.hidden = int(c["hidden_size"])
        self.layers = int(c["num_hidden_layers"])
        self.heads = int(c["num_attention_heads"])
        self.inter = int(c["intermediate_size"])
        self.eps = float(c["layer_norm_eps"])
        self.max_pos = int(c["max_position_embeddings"])
        self.type_vocab = int(c["type_vocab_size"])
        self.vocab = int(c["vocab_size"])
        if min(self.hidden, self.layers, self.heads, self.inter, self.max_pos, self.type_vocab, self.vocab) < 1:
            raise ValueError("config has a non-positive dimension")
        if self.hidden % self.heads:
            raise ValueError("hidden_size %d is not divisible by num_attention_heads %d" % (self.hidden, self.heads))
        self.head_dim = self.hidden // self.heads

    def expected_shapes(self):
        """Canonical tensor name (no prefix, LayerNorm weight/bias) -> shape; the pooler is deliberately absent."""
        H, I = self.hidden, self.inter
        s = {"embeddings.word_embeddings.weight": [self.vocab, H],
             "embeddings.position_embeddings.weight": [self.max_pos, H],
             "embeddings.token_type_embeddings.weight": [self.type_vocab, H],
             "embeddings.LayerNorm.weight": [H], "embeddings.LayerNorm.bias": [H]}
        for i in range(self.layers):
            p = "encoder.layer.%d." % i
            for proj in ("query", "key", "value"):
                s[p + "attention.self.%s.weight" % proj] = [H, H]
                s[p + "attention.self.%s.bias" % proj] = [H]
            s[p + "attention.output.dense.weight"] = [H, H]
            s[p + "attention.output.dense.bias"] = [H]
            s[p + "attention.output.LayerNorm.weight"] = [H]
            s[p + "attention.output.LayerNorm.bias"] = [H]
            s[p + "intermediate.dense.weight"] = [I, H]
            s[p + "intermediate.dense.bias"] = [I]
            s[p + "output.dense.weight"] = [H, I]
            s[p + "output.dense.bias"] = [H]
            s[p + "output.LayerNorm.weight"] = [H]
            s[p + "output.LayerNorm.bias"] = [H]
        return s


# ---------------------------------------------------------------------------------------------------- math
_erf = np.frompyfunc(math.erf, 1, 1)  # libm erf, correctly rounded to ~1 ulp: no approximation anywhere in GELU


def gelu(x):
    """Exact GELU: x * Phi(x) = 0.5 x (1 + erf(x / sqrt 2)). (Not the tanh approximation.)"""
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)).astype(np.float64))


def layer_norm(x, gamma, beta, eps):
    """Over the last axis: biased variance, eps inside the square root."""
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * gamma + beta


def linear(x, w, b):
    return x @ w.T + b  # w is [out, in]


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------------------------------- model
class BertModel:
    def __init__(self, cfg, st):
        self.cfg = cfg
        self.st = st
        self.names = self._map_names(cfg, st)
        self._cache = {}

    @staticmethod
    def _map_names(cfg, st):
        """canonical name -> name in the file: strips any prefix before 'embeddings.', accepts gamma/beta for LayerNorm."""
        anchor = "embeddings.word_embeddings.weight"
        prefixes = [n[:-len(anchor)] for n in st.tensors if n.endswith(anchor)]
        if len(prefixes) != 1:
            raise ValueError("%s: expected exactly one tensor named '[prefix]%s', found %d" % (st.path, anchor, len(prefixes)))
        prefix = prefixes[0]
        by_canon = {}
        for n in st.tensors:
            if not n.startswith(prefix):
                continue
            c = n[len(prefix):]
            if "LayerNorm." in c:  # TF-era checkpoints call the scale/shift gamma/beta
                for old, new in ((".gamma", ".weight"), (".beta", ".bias")):
                    if c.endswith(old):
                        c = c[:-len(old)] + new
            if c in by_canon:
                raise ValueError("%s: tensors '%s' and '%s' are the same parameter" % (st.path, by_canon[c], n))
            by_canon[c] = n
        problems = []
        names = {}
        for c, shape in cfg.expected_shapes().items():
            if c not in by_canon:
                problems.append("missing tensor '%s%s' %s" % (prefix, c, shape))
                continue
            names[c] = by_canon[c]
            if st.shape(by_canon[c]) != shape:
                problems.append("tensor '%s' has shape %s, config says %s" % (by_canon[c], st.shape(by_canon[c]), shape))
        if problems:
            raise ValueError("%s does not match config.json: %s%s" % (st.path, "; ".join(problems[:4]),
                                                                       " (+%d more)" % (len(problems) - 4) if len(problems) > 4 else ""))
        return names

    @classmethod
    def load(cls, path, weights="model.safetensors", config="config.json"):
        if os.path.isdir(path):
            wpath, cpath = os.path.join(path, weights), os.path.join(path, config)
        else:
            wpath, cpath = path, os.path.join(os.path.dirname(path), config)
        for p in (cpath, wpath):
            if not os.path.isfile(p):
                raise ValueError("file not found: %s" % p)
        with open(cpath, encoding="utf-8") as f:
            try:
                cfg = BertConfig(json.load(f))
            except json.JSONDecodeError as e:
                raise ValueError("%s: invalid JSON: %s" % (cpath, e))
        return cls(cfg, SafeTensors(wpath))

    def p(self, canon):
        if canon not in self._cache:
            self._cache[canon] = self.st.get(self.names[canon])
        return self._cache[canon]

    # -- input handling
    def _check(self, seqs):
        if not len(seqs):
            raise ValueError("no sequences given")
        out = []
        for i, s in enumerate(seqs):
            s = [int(t) for t in s]
            if not s:
                raise ValueError("sequence %d is empty (the encoder needs at least one token)" % i)
            if len(s) > self.cfg.max_pos:
                raise ValueError("sequence %d has %d tokens but max_position_embeddings is %d" % (i, len(s), self.cfg.max_pos))
            bad = [t for t in s if not 0 <= t < self.cfg.vocab]
            if bad:
                raise ValueError("sequence %d: token id %d is outside the vocabulary [0, %d)" % (i, bad[0], self.cfg.vocab))
            out.append(s)
        return out

    def forward_padded(self, ids, mask):
        """ids int [B, T], mask bool [B, T] (True = real token) -> last hidden states float64 [B, T, hidden].
        Position i is simply i; padded rows are computed too (they are garbage but finite and never read)."""
        c = self.cfg
        B, T = ids.shape
        x = self.st.rows(self.names["embeddings.word_embeddings.weight"], ids)
        x = x + self.p("embeddings.position_embeddings.weight")[:T][None, :, :]
        x = x + self.p("embeddings.token_type_embeddings.weight")[0][None, None, :]  # token_type_ids are all 0
        x = layer_norm(x, self.p("embeddings.LayerNorm.weight"), self.p("embeddings.LayerNorm.bias"), c.eps)
        key_ok = mask[:, None, None, :]  # [B, 1, 1, T]: queries of every head see only real keys
        scale = 1.0 / math.sqrt(c.head_dim)
        for i in range(c.layers):
            pre = "encoder.layer.%d." % i

            def heads(t):  # [B, T, hidden] -> [B, heads, T, head_dim]
                return t.reshape(B, T, c.heads, c.head_dim).transpose(0, 2, 1, 3)
            q = heads(linear(x, self.p(pre + "attention.self.query.weight"), self.p(pre + "attention.self.query.bias")))
            k = heads(linear(x, self.p(pre + "attention.self.key.weight"), self.p(pre + "attention.self.key.bias")))
            v = heads(linear(x, self.p(pre + "attention.self.value.weight"), self.p(pre + "attention.self.value.bias")))
            scores = np.where(key_ok, (q @ k.transpose(0, 1, 3, 2)) * scale, -np.inf)
            ctx = (softmax(scores) @ v).transpose(0, 2, 1, 3).reshape(B, T, c.hidden)
            a = linear(ctx, self.p(pre + "attention.output.dense.weight"), self.p(pre + "attention.output.dense.bias"))
            x = layer_norm(a + x, self.p(pre + "attention.output.LayerNorm.weight"), self.p(pre + "attention.output.LayerNorm.bias"), c.eps)
            h = gelu(linear(x, self.p(pre + "intermediate.dense.weight"), self.p(pre + "intermediate.dense.bias")))
            f = linear(h, self.p(pre + "output.dense.weight"), self.p(pre + "output.dense.bias"))
            x = layer_norm(f + x, self.p(pre + "output.LayerNorm.weight"), self.p(pre + "output.LayerNorm.bias"), c.eps)
        return x

    @staticmethod
    def pool(hidden, mask, normalize=False):
        """sentence-transformers mean pooling: sum(h * mask) / max(sum(mask), 1e-9); optional L2 normalisation."""
        m = mask[:, :, None].astype(np.float64)
        v = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
        if normalize:
            v = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return v

    def pad(self, seqs, pad_to=None, pad_id=None):
        """list of id lists -> (ids [B, T], mask [B, T]); T = longest sequence unless pad_to is larger."""
        seqs = self._check(seqs)
        T = max(len(s) for s in seqs)
        if pad_to is not None:
            if pad_to < T or pad_to > self.cfg.max_pos:
                raise ValueError("pad_to %d must be in [%d, %d]" % (pad_to, T, self.cfg.max_pos))
            T = pad_to
        ids = np.zeros((len(seqs), T), dtype=np.int64) if pad_id is None else np.full((len(seqs), T), int(pad_id), dtype=np.int64)
        mask = np.zeros((len(seqs), T), dtype=bool)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = s
            mask[b, :len(s)] = True
        return ids, mask

    def hidden_states(self, seq):
        """Last-layer hidden states of ONE sequence, run alone: float64 [len, hidden]."""
        ids, mask = self.pad([seq])
        return self.forward_padded(ids, mask)[0]

    def encode(self, seqs, normalize=False, mode="single", pad_to=None, pad_id=None):
        """Pooled vectors float64 [len(seqs), hidden]. mode 'single': every sequence alone; 'batch': one padded batch."""
        seqs = self._check(seqs)
        if mode == "single":
            return np.stack([self.encode([s], normalize, "batch", pad_to, pad_id)[0] for s in seqs])
        if mode != "batch":
            raise ValueError("mode must be 'single' or 'batch'")
        ids, mask = self.pad(seqs, pad_to, pad_id)
        return self.pool(self.forward_padded(ids, mask), mask, normalize)


# ---------------------------------------------------------------------------------------------------- CLI
def _read_cases(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and "cases" in d:
        d = [c["ids"] for c in d["cases"]]
    if not isinstance(d, list) or not all(isinstance(s, list) for s in d):
        raise ValueError("%s: expected a JSON list of id lists (or an object with \"cases\": [{\"ids\": [...]}])" % path)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description="float64 numpy reference of a BERT sentence encoder (mean pooling)")
    ap.add_argument("model", help="directory with config.json + model.safetensors, or a .safetensors file")
    ap.add_argument("--ids", action="append", help="comma separated token ids of one sequence (repeatable)")
    ap.add_argument("--ids-file", help="JSON list of id lists")
    ap.add_argument("--normalize", action="store_true", help="L2-normalise the pooled vector (multilingual-e5)")
    ap.add_argument("--weights", default="model.safetensors", help="weights file name inside MODEL_DIR")
    ap.add_argument("--hidden", action="store_true", help="print last-layer hidden states instead of the pooled vector")
    ap.add_argument("--batch", action="store_true", help="run all sequences as one padded batch")
    ap.add_argument("--pad-to", type=int, help="with --batch: pad to this length (e.g. the static shape of the C++ graph)")
    ap.add_argument("--check-batch", action="store_true", help="verify batch == single to 1e-9, report the max diff on stderr")
    a = ap.parse_args(argv)
    try:
        seqs = []
        for s in a.ids or []:
            try:
                seqs.append([int(t) for t in s.split(",") if t.strip() != ""])
            except ValueError:
                raise ValueError("--ids '%s' is not a comma separated list of integers" % s)
        if a.ids_file:
            seqs += _read_cases(a.ids_file)
        if not seqs:
            ap.error("give --ids and/or --ids-file")
        m = BertModel.load(a.model, weights=a.weights)
        if a.hidden:
            if a.batch or a.check_batch:
                ids, mask = m.pad(seqs, a.pad_to)
                hs = m.forward_padded(ids, mask)
                out = [hs[b, :len(s)] for b, s in enumerate(seqs)]
            else:
                out = [m.hidden_states(s) for s in seqs]
            out = [h.tolist() for h in out]
        else:
            out = m.encode(seqs, a.normalize, "batch" if a.batch else "single", a.pad_to if a.batch else None)
            if a.check_batch:
                diff = float(np.abs(m.encode(seqs, a.normalize, "batch", a.pad_to) - m.encode(seqs, a.normalize, "single")).max())
                print("max |batch - single| = %.3e" % diff, file=sys.stderr)
                if diff > 1e-9:
                    print("error: batch and single results differ", file=sys.stderr)
                    return 3
            out = out.tolist()
        single_query = (a.ids and len(a.ids) == 1 and not a.ids_file)
        print(json.dumps(out[0] if single_query else out))
    except (ValueError, OSError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
