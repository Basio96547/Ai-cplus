#!/usr/bin/env python3
"""Removes the vocabulary of other languages from a model: by default only English and Arabic stay.

    python3 scripts/prune_vocab.py SRC_MODEL_DIR DST_MODEL_DIR [--keep en,ar] [--no-emoji] [--dry-run] [--corpus FILE]

Why: the token table of a multilingual model is large (Qwen2.5-0.5B: 152k rows x 896; multilingual MiniLM / e5-small:
250k rows x 384 = 384 MB, more than the whole encoder) and the output layer of a language model computes a score for
every row at every position (batch x seq x vocab floats during training). Dropping the rows nobody on the phone will
use saves memory and time and changes nothing for the languages that stay.

What it does (standard library only, so it runs in Termux without any package):
  * keeps a token only if every character in it belongs to the kept scripts (ASCII, common punctuation and symbols,
    emoji and Arabic by default), plus the special / added tokens. Texts in the kept scripts therefore tokenise
    EXACTLY as before, with renumbered ids. Text in a dropped script still works: byte-level BPE models
    keep all 256 single-byte tokens (such text becomes bytes, never an error); Unigram models emit <unk>.
  * byte-level BPE (Qwen2, SmolLM2 / GPT-2): drops merges that involve a dropped token and tokens that no kept merge
    can produce; rewrites vocab.json, merges.txt, tokenizer.json.
  * Unigram / SentencePiece (XLM-R family): drops pieces; rewrites tokenizer.json.
  * rewrites the token table (and an untied lm_head) of model.safetensors keeping only the surviving rows, byte for
    byte (bf16/f16/f32 are never converted), remaps config.json / generation_config.json / tokenizer_config.json ids.
  * writes prune_report.json (what was dropped by script, and the new->old id map).
Not supported: sharded checkpoints (model.safetensors.index.json).
"""
import argparse, json, os, shutil, struct, sys
from bisect import bisect_right

# ---------------------------------------------------------------------------------------------------------------
# Which characters stay
# ---------------------------------------------------------------------------------------------------------------
COMMON = [  # language-neutral: always kept (an English text needs punctuation, digits, symbols)
    (0x00, 0x7F), (0xA0, 0xBF), (0xD7, 0xD7), (0xF7, 0xF7),
    (0x2000, 0x20FF),   # general punctuation, super/subscripts, currency, combining marks for symbols (keycap)
    (0x2100, 0x218F),   # letterlike symbols, number forms
    (0x2190, 0x23FF),   # arrows, mathematical operators, technical
    (0x2460, 0x27BF),   # enclosed numbers, box drawing, shapes, misc symbols, dingbats
    (0x2B00, 0x2BFF), (0xFE00, 0xFE0F), (0xFFFD, 0xFFFD),
]
EMOJI = [(0x1F000, 0x1FAFF), (0xE0020, 0xE007F)]
GROUPS = {
    "en": [],  # English needs nothing beyond COMMON
    "ar": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x0870, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "latin": [(0xC0, 0xD6), (0xD8, 0xF6), (0xF8, 0x24F), (0x1E00, 0x1EFF)],   # accented Latin: French, Spanish, German, ...
    "cyrillic": [(0x0400, 0x052F)],
    "greek": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "hebrew": [(0x0590, 0x05FF)],
    "devanagari": [(0x0900, 0x097F)],
    "thai": [(0x0E00, 0x0E7F)],
    "cjk": [(0x2E80, 0x2FDF), (0x3000, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF)],
}
SPACE_MARK = "▁"  # SentencePiece's visible space


class CharSet:
    def __init__(self, ranges):
        merged = []
        for lo, hi in sorted(ranges):
            if merged and lo <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        self.ranges = merged
        self.starts = [r[0] for r in merged]

    def __contains__(self, cp):
        i = bisect_right(self.starts, cp) - 1
        return i >= 0 and cp <= self.ranges[i][1]

    def codepoints(self):
        for lo, hi in self.ranges:
            for cp in range(lo, hi + 1):
                if not 0xD800 <= cp <= 0xDFFF:
                    yield cp


def make_charset(keep, emoji=True):
    ranges = list(COMMON) + (list(EMOJI) if emoji else [])
    for g in keep:
        if g not in GROUPS:
            raise SystemExit("unknown group '%s'; available: %s" % (g, ", ".join(sorted(GROUPS))))
        ranges += GROUPS[g]
    return CharSet(ranges)


def script_of(cp):
    for name, ranges in GROUPS.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return name
    return "other"


def utf8_fragments(cs):
    """Pieces of the UTF-8 encoding of kept characters, to judge tokens that cut a character: proper prefixes (a token
    that ends inside a character), suffixes (one that starts inside it) and every run of continuation bytes (a token
    from the middle of a 4-byte character: BPE can merge two continuation bytes of an emoji)."""
    pre, suf, cont = set(), set(), set()
    for cp in cs.codepoints():
        if cp < 0x80:
            continue
        b = chr(cp).encode("utf-8")
        for i in range(1, len(b)):
            pre.add(b[:i])
            suf.add(b[i:])
            for j in range(i + 1, len(b) + 1):
                cont.add(b[i:j])
    return pre, suf, cont


# ---------------------------------------------------------------------------------------------------------------
# Token classification
# ---------------------------------------------------------------------------------------------------------------
def bytes_to_unicode():  # GPT-2's byte <-> printable character table (byte-level BPE vocabularies are written with it)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class ByteLevelJudge:
    def __init__(self, cs):
        self.cs = cs
        self.pre, self.suf, self.cont = utf8_fragments(cs)
        self.decode = {c: b for b, c in bytes_to_unicode().items()}

    def raw(self, token):
        try:
            return bytes(self.decode[c] for c in token)
        except KeyError:
            return None

    def ok(self, token):
        """True when the bytes of `token` are whole kept characters, possibly cut at either end inside a kept character."""
        b = self.raw(token)
        if b is None:
            return False
        i, n = 0, len(b)
        j = i
        while j < n and 0x80 <= b[j] < 0xC0:  # leading continuation bytes: the tail of a character cut before this token
            j += 1
        if j and b[:j] not in (self.cont if j == n else self.suf):  # a bare run may come from the middle of a character
            return False
        i = j
        while i < n:
            lead = b[i]
            size = 1 if lead < 0x80 else 2 if 0xC2 <= lead < 0xE0 else 3 if 0xE0 <= lead < 0xF0 else 4 if 0xF0 <= lead < 0xF5 else 0
            if size == 0:
                return False
            if i + size > n:  # the head of a character cut after this token
                return b[i:] in self.pre
            chunk = b[i:i + size]
            try:
                ch = chunk.decode("utf-8")
            except UnicodeDecodeError:
                return False
            if ord(ch) not in self.cs:
                return False
            i += size
        return True


def piece_ok(piece, cs):
    return all(ord(c) in cs for c in piece.replace(SPACE_MARK, ""))


# ---------------------------------------------------------------------------------------------------------------
# safetensors (just enough to copy tensors and drop rows of the token tables)
# ---------------------------------------------------------------------------------------------------------------
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
VOCAB_TENSORS = ("embed_tokens.weight", "lm_head.weight", "word_embeddings.weight", "predictions.decoder.weight", "predictions.bias", "shared.weight")


def read_header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise SystemExit("%s: too short for a safetensors file" % path)
        hlen = struct.unpack("<Q", raw)[0]
        if hlen == 0 or hlen > (1 << 30) or 8 + hlen > size:
            raise SystemExit("%s: implausible safetensors header size" % path)
        header = json.loads(f.read(hlen).decode("utf-8"))
    meta = header.pop("__metadata__", None)
    for name, t in header.items():
        a, b = t["data_offsets"]
        n = DTYPE_BYTES.get(t["dtype"])
        if n is None:
            raise SystemExit("%s: unsupported dtype %s for %s" % (path, t["dtype"], name))
        count = 1
        for d in t["shape"]:
            count *= d
        if b - a != count * n or 8 + hlen + b > size:
            raise SystemExit("%s: tensor %s does not match its shape / the file size" % (path, name))
    return header, meta, 8 + hlen


def is_vocab_tensor(name, shape, rows):
    return any(name.endswith(s) for s in VOCAB_TENSORS) and len(shape) >= 1 and shape[0] == rows


def prune_safetensors(src, dst, keep_rows, rows):
    """Copies every tensor byte for byte, except the vocabulary tables, of which only `keep_rows` survive."""
    header, meta, data_start = read_header(src)
    plan, offset, pruned = [], 0, []
    for name, t in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        shape = list(t["shape"])
        eb = DTYPE_BYTES[t["dtype"]]
        if is_vocab_tensor(name, shape, rows):
            shape[0] = len(keep_rows)
            pruned.append(name)
        count = 1
        for d in shape:
            count *= d
        plan.append((name, t, shape, offset, count * eb))
        offset += count * eb
    if not pruned:
        raise SystemExit("%s has no token table with %d rows (looked for %s)" % (src, rows, ", ".join(VOCAB_TENSORS)))
    out_header = {} if meta is None else {"__metadata__": meta}
    for name, t, shape, off, nbytes in plan:
        out_header[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [off, off + nbytes]}
    hbytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * (-len(hbytes) % 8)
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(struct.pack("<Q", len(hbytes)))
        g.write(hbytes)
        for name, t, shape, off, nbytes in plan:
            begin = data_start + t["data_offsets"][0]
            if name in pruned:
                row = t["data_offsets"][1] - t["data_offsets"][0]
                row //= rows
                for r in keep_rows:
                    f.seek(begin + r * row)
                    chunk = f.read(row)
                    if len(chunk) != row:
                        raise SystemExit("%s: truncated while reading row %d of %s" % (src, r, name))
                    g.write(chunk)
            else:
                f.seek(begin)
                left = nbytes
                while left:
                    chunk = f.read(min(left, 8 << 20))
                    if not chunk:
                        raise SystemExit("%s: truncated while reading %s" % (src, name))
                    g.write(chunk)
                    left -= len(chunk)
    return pruned


# ---------------------------------------------------------------------------------------------------------------
# Tokenizer rewriting
# ---------------------------------------------------------------------------------------------------------------
def plan_bpe(tj, judge):
    model = tj["model"]
    vocab = model["vocab"]
    added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
    alphabet = set(bytes_to_unicode().values())
    for tok in vocab:
        if judge.raw(tok) is None and tok not in added:
            raise SystemExit("vocabulary entry %r is not byte-level BPE: this tokenizer is not supported" % tok)
    cand = {tok for tok in vocab if tok in added or tok in alphabet or judge.ok(tok)}
    merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in model.get("merges", [])]
    if model.get("ignore_merges"):
        reach = set(cand)
        kept_merges = [i for i, (a, b) in enumerate(merges) if a in cand and b in cand and a + b in cand]
    else:
        reach = {t for t in cand if t in alphabet}
        kept_merges, done = [], set()
        changed = True
        while changed:  # to a fixed point: a merge may need a piece that a later-ranked merge produces
            changed = False
            for i, (a, b) in enumerate(merges):
                if i not in done and a in reach and b in reach and a + b in cand:
                    done.add(i)
                    if a + b not in reach:
                        reach.add(a + b)
                    changed = True
        kept_merges = sorted(done)
    keep = {t for t in vocab if t in added or t in reach}
    return keep, kept_merges, merges, added


def plan_unigram(tj, cs):
    model = tj["model"]
    added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
    unk = model.get("unk_id")
    keep = set()
    for i, (piece, _score) in enumerate(model["vocab"]):
        if piece in added or i == unk or piece_ok(piece, cs):
            keep.add(i)
    return keep, added


def remap_ids_in(obj, m, what):
    def one(i):
        if i not in m:
            raise SystemExit("%s refers to token id %d, which would be dropped" % (what, i))
        return m[i]
    return [one(i) for i in obj] if isinstance(obj, list) else one(obj)


def remap_post_processor(pp, m):
    if not isinstance(pp, dict):
        return pp
    for key in ("sep", "cls"):
        if isinstance(pp.get(key), list) and len(pp[key]) == 2:
            pp[key][1] = remap_ids_in(pp[key][1], m, "post_processor." + key)
    if isinstance(pp.get("special_tokens"), dict):
        for st in pp["special_tokens"].values():
            if "ids" in st:
                st["ids"] = remap_ids_in(st["ids"], m, "post_processor.special_tokens")
    for sub in pp.get("processors", []) or []:
        remap_post_processor(sub, m)
    return pp


TOKEN_ID_KEYS = ("bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id", "cls_token_id", "unk_token_id", "mask_token_id", "decoder_start_token_id")


def remap_config(cfg, m, new_vocab, set_vocab_size, what):
    for k in TOKEN_ID_KEYS:
        if cfg.get(k) is not None:
            cfg[k] = remap_ids_in(cfg[k], m, "%s.%s" % (what, k))
    if set_vocab_size:
        cfg["vocab_size"] = new_vocab
    return cfg


def dump(obj, path, compact=True):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":") if compact else None)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Remove the vocabulary of other languages from a model (default: keep English and Arabic).")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep", default="en,ar", help="comma separated groups to keep besides the language-neutral ones: " + ", ".join(sorted(GROUPS)))
    ap.add_argument("--no-emoji", action="store_true", help="drop emoji tokens too")
    ap.add_argument("--dry-run", action="store_true", help="only report what would be dropped")
    ap.add_argument("--corpus", help="a text file: report how many of its characters lie outside the kept scripts")
    ap.add_argument("--force", action="store_true", help="write into a non-empty destination folder")
    a = ap.parse_args(argv)

    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    if src == dst:
        raise SystemExit("the destination must be a different folder")
    if os.path.exists(os.path.join(src, "model.safetensors.index.json")):
        raise SystemExit("sharded checkpoints (model.safetensors.index.json) are not supported")
    st_path = os.path.join(src, "model.safetensors")
    tj_path = os.path.join(src, "tokenizer.json")
    for p in (st_path, tj_path, os.path.join(src, "config.json")):
        if not os.path.exists(p):
            raise SystemExit("%s not found" % p)
    cs = make_charset([g.strip() for g in a.keep.split(",") if g.strip()], emoji=not a.no_emoji)

    tj = load(tj_path)
    kind = tj["model"]["type"]
    judge = ByteLevelJudge(cs) if kind == "BPE" else None
    if kind == "BPE":
        keep_tokens, kept_merges, merges, added = plan_bpe(tj, judge)
        vocab = tj["model"]["vocab"]
        keep_old = sorted({vocab[t] for t in keep_tokens} | set(added.values()))
        tok_of = {i: t for t, i in vocab.items()}
    elif kind == "Unigram":
        keep_idx, added = plan_unigram(tj, cs)
        keep_old = sorted(keep_idx | set(added.values()))
        tok_of = {i: p for i, (p, _s) in enumerate(tj["model"]["vocab"])}
    else:
        raise SystemExit("tokenizer model type %r is not supported (BPE and Unigram are)" % kind)
    new_of = {old: new for new, old in enumerate(keep_old)}
    total_old = len(set(tok_of) | set(added.values()))

    header, _meta, _ds = read_header(st_path)
    rows = None
    for name, t in header.items():
        if any(name.endswith(s) for s in ("embed_tokens.weight", "word_embeddings.weight", "shared.weight")):
            rows = t["shape"][0]
            break
    if rows is None:
        raise SystemExit("no token embedding table found in %s" % st_path)
    if keep_old and keep_old[-1] >= rows:
        raise SystemExit("token id %d is outside the embedding table (%d rows)" % (keep_old[-1], rows))

    by_script, n_dropped = {}, 0
    for i, tok in tok_of.items():
        if i in new_of:
            continue
        n_dropped += 1
        text = tok.replace(SPACE_MARK, "") if judge is None else (judge.raw(tok) or b"").decode("utf-8", "ignore")
        ch = next((c for c in text if ord(c) not in cs), None)
        key = script_of(ord(ch)) if ch is not None else "byte fragments"
        by_script[key] = by_script.get(key, 0) + 1

    print("model type: %s tokenizer, %d tokens, %d embedding rows" % (kind, total_old, rows))
    print("keeping: %s%s + language-neutral characters" % (a.keep, "" if not a.no_emoji else " (no emoji)"))
    print("tokens kept: %d   dropped: %d   (new table: %d rows instead of %d = %.1f%% of the old one)" %
          (len(keep_old), n_dropped, len(keep_old), rows, 100.0 * len(keep_old) / rows))
    for k, v in sorted(by_script.items(), key=lambda kv: -kv[1]):
        print("  dropped %-15s %d" % (k, v))

    if a.corpus:
        text = open(a.corpus, encoding="utf-8", errors="replace").read()
        bad = {}
        for c in text:
            if not c.isspace() and ord(c) not in cs:
                bad[c] = bad.get(c, 0) + 1
        total = sum(1 for c in text if not c.isspace())
        n_bad = sum(bad.values())
        print("corpus: %d characters, %d (%.2f%%) outside the kept scripts%s" % (total, n_bad, 100.0 * n_bad / max(total, 1),
              "" if not bad else "; most frequent: " + " ".join("%s(%d)" % kv for kv in sorted(bad.items(), key=lambda kv: -kv[1])[:10])))
    if a.dry_run:
        print("dry run: nothing written")
        return 0

    if os.path.exists(dst) and os.listdir(dst) and not a.force:
        raise SystemExit("%s is not empty (use --force)" % dst)
    os.makedirs(dst, exist_ok=True)

    # ---- tokenizer.json (+ vocab.json / merges.txt for byte-level BPE)
    out = json.loads(json.dumps(tj))
    out["added_tokens"] = sorted(({**t, "id": new_of[t["id"]]} for t in tj.get("added_tokens", [])), key=lambda t: t["id"])
    if kind == "BPE":
        new_vocab = {t: new_of[i] for t, i in vocab.items() if i in new_of}
        out["model"]["vocab"] = dict(sorted(new_vocab.items(), key=lambda kv: kv[1]))
        out["model"]["merges"] = [tj["model"]["merges"][i] for i in kept_merges]
        dump(out["model"]["vocab"], os.path.join(dst, "vocab.json"), compact=True)
        with open(os.path.join(dst, "merges.txt"), "w", encoding="utf-8") as f:
            f.write("#version: 0.2\n")
            for i in kept_merges:
                f.write("%s %s\n" % merges[i])
    else:
        n_list = len(tj["model"]["vocab"])  # added tokens may sit after the list (new ids stay in the same order)
        out["model"]["vocab"] = [tj["model"]["vocab"][i] for i in keep_old if i < n_list]
        if out["model"].get("unk_id") is not None:
            out["model"]["unk_id"] = new_of[out["model"]["unk_id"]]
    out["post_processor"] = remap_post_processor(out.get("post_processor"), new_of)
    if isinstance(out.get("padding"), dict) and out["padding"].get("pad_id") is not None:
        out["padding"]["pad_id"] = remap_ids_in(out["padding"]["pad_id"], new_of, "padding.pad_id")
    dump(out, os.path.join(dst, "tokenizer.json"))

    # ---- small files
    nv = len(keep_old)
    dump(remap_config(load(os.path.join(src, "config.json")), new_of, nv, True, "config.json"), os.path.join(dst, "config.json"), compact=False)
    gc = os.path.join(src, "generation_config.json")
    if os.path.exists(gc):
        dump(remap_config(load(gc), new_of, nv, False, "generation_config.json"), os.path.join(dst, "generation_config.json"), compact=False)
    tc = os.path.join(src, "tokenizer_config.json")
    if os.path.exists(tc):
        cfg = load(tc)
        if isinstance(cfg.get("added_tokens_decoder"), dict):
            cfg["added_tokens_decoder"] = {str(remap_ids_in(int(k), new_of, "tokenizer_config.added_tokens_decoder")): v for k, v in cfg["added_tokens_decoder"].items()}
        dump(cfg, os.path.join(dst, "tokenizer_config.json"), compact=False)
    skip = {"model.safetensors", "tokenizer.json", "config.json", "generation_config.json", "tokenizer_config.json", "vocab.json", "merges.txt", "prune_report.json"}
    for name in sorted(os.listdir(src)):  # copy the other small text files (sentence-transformers pooling config, licence, ...)
        p = os.path.join(src, name)
        if name in skip:
            continue
        if os.path.isdir(p) and name == "1_Pooling":
            shutil.copytree(p, os.path.join(dst, name), dirs_exist_ok=True)
        elif os.path.isfile(p) and os.path.getsize(p) <= (1 << 20) and (name.endswith(".json") or name.upper().startswith(("LICENSE", "NOTICE"))):
            shutil.copy2(p, os.path.join(dst, name))

    # ---- weights
    pruned = prune_safetensors(st_path, os.path.join(dst, "model.safetensors"), keep_old, rows)
    before, after = os.path.getsize(st_path), os.path.getsize(os.path.join(dst, "model.safetensors"))
    report = {"source": src, "kept_groups": a.keep, "emoji": not a.no_emoji, "tokenizer": kind, "old_tokens": total_old, "new_tokens": nv,
              "old_rows": rows, "new_rows": nv, "pruned_tensors": pruned, "bytes_before": before, "bytes_after": after,
              "dropped_by_script": by_script, "new_to_old": keep_old}
    dump(report, os.path.join(dst, "prune_report.json"))
    print("wrote %s: model.safetensors %.0f MB -> %.0f MB (tensors pruned: %s)" % (dst, before / 1e6, after / 1e6, ", ".join(pruned)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
