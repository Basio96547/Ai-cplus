#!/usr/bin/env python3
"""Removes the vocabulary of other languages from a model: by default only English and Arabic stay.

    python3 scripts/prune_vocab.py SRC_MODEL_DIR DST_MODEL_DIR [--family auto|bpe-bytelevel|bpe-sentencepiece|unigram|wordpiece|whisper]
                                   [--keep en,ar] [--keep-langs en,ar|all] [--no-emoji] [--drop-unused]
                                   [--dry-run] [--corpus FILE] [--force]

Why: the token table of a multilingual model is large and the output layer of a language model computes a score for
every row at every position (batch x seq x vocab floats during training). Dropping the rows nobody on the phone will
use saves memory and time and changes nothing for the languages that stay.

What it does (standard library only, so it runs in Termux without any package):
  * keeps a token only if every character in it belongs to the kept scripts (ASCII, common punctuation and symbols,
    emoji and Arabic by default), plus the special / added tokens. Texts in the kept scripts therefore tokenise
    EXACTLY as before, with renumbered ids (ids are renumbered by rank among the kept old ids; prune_report.json holds
    the new->old map). Text in a dropped script still works: byte-level BPE models and byte-fallback BPE models keep all
    256 single-byte tokens (such text becomes bytes, never an error); Unigram / WordPiece models emit <unk> / [UNK].
  * the character set is closed under what the tokenizer's normaliser does to a kept character (NFKC of the micro
    sign is a Greek letter, NFC of the Ohm sign too, lower-casing, accent stripping ...), repeatedly, so also under a
    pipeline of them (NFKC and then Lowercase: U+2107 -> U+0190 -> U+025B): a kept character never turns into a
    dropped one before the lookup, so the "exactly as before" guarantee has no hole.
  * merges stay reachable: a merge is kept only if both parts and its result are kept, and a token that no kept merge
    can produce is dropped.
  * rewrites the token tables of model.safetensors (embedding, tied/untied output head, MLM head, bias vectors) keeping
    only the surviving rows byte for byte (bf16/f16/f32 are never converted), and remaps every id in config.json,
    generation_config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, added_tokens.json,
    vocab.json, merges.txt, vocab.txt.
  * writes prune_report.json (what was dropped by script, files not copied, the new->old id map). The output has the
    files the source has (vocab.json / merges.txt only when the source has them: a tokenizer.json-only byte-level
    model such as Llama-3.x stays tokenizer.json-only).
  * is careful with the destination: it must not be the source under another name (a link, a '..' path, an alias:
    refused), and the files are assembled in a hidden folder inside the destination and moved into place only when all
    are complete, so a full disk or a read-only card leaves the destination as it was (no truncated model.safetensors
    beside finished tokenizer files) and a source file that a destination file links to is never written through.
  * --dry-run prints for every family: tokens kept / dropped (by script), the new table size and the estimated model
    size, and writes nothing. Nothing about the model's name is special-cased: the family is detected from
    tokenizer.json / config.json (override with --family; an override that contradicts a mark in the file, e.g.
    bpe-sentencepiece on a ByteLevel tokenizer, is refused; for a BPE vocabulary of neither style, or one that only
    looks byte-level because every piece is ASCII, it is the way to decide).

Families (detected automatically):
  bpe-bytelevel       GPT-2 style byte-level BPE: Qwen2.5 / Qwen3, Llama-3.x, SmolLM2, Mistral-Nemo ...
  bpe-sentencepiece   SentencePiece-style BPE with byte fallback (model.type BPE, normaliser Replace " " -> U+2581,
                      pieces "▁the", byte tokens "<0xE4>"): Gemma-3-270M / 1B (text-only), Gemma-2, Llama-2,
                      TinyLlama, Mistral-7B. tokenizer.model is stale afterwards and is not copied.
  unigram             XLM-R SentencePiece Unigram: multilingual-e5-small, paraphrase-multilingual-MiniLM,
                      xlm-roberta-base. The Precompiled charsmap in tokenizer.json is copied verbatim;
                      sentencepiece.bpe.model (if present) is stale afterwards and is NOT copied.
  wordpiece           multilingual BERT, DistilmBERT and similar (vocab.txt and / or tokenizer.json with
                      model.type WordPiece). [PAD] [UNK] [CLS] [SEP] [MASK] always stay.
  whisper             Whisper tiny / base / small ... (multilingual or .en): byte-level BPE plus the special tokens
                      <|endoftext|> <|startoftranscript|> <|xx|> (languages) <|translate|> <|transcribe|>
                      <|startoflm|> <|startofprev|> <|nocaptions|> <|notimestamps|> and the 1501 timestamps. Only the
                      languages in --keep-langs (default en,ar; "all" keeps every one) stay; the timestamp tokens
                      stay contiguous and in order, so timestamp_begin = no_timestamps_token_id + 1 still holds.
                      suppress_tokens / begin_suppress_tokens lose the ids that were dropped; forced_decoder_ids,
                      lang_to_id, task_to_id, no_timestamps_token_id, decoder_start_token_id ... are remapped.
                      KNOWN LIMIT: transformers' WhisperTokenizer.prefix_tokens computes a language id as
                      <|startoftranscript|> + 1 + (index in the full 99-language list), so after dropping languages
                      tokenizer.set_prefix_tokens(language=...) / get_decoder_prompt_ids() / tokenizer(...) with a
                      language set return wrong ids for every language except English (index 0). model.generate(
                      language=..., task=...) reads generation_config.lang_to_id and is correct. Use
                      --keep-langs all if you need the tokenizer-side arithmetic.

Examples (one per family):
  python3 scripts/prune_vocab.py models/Qwen3-0.6B            models/Qwen3-0.6B-enar            # bpe-bytelevel, tied embeddings
  python3 scripts/prune_vocab.py models/Llama-3.2-1B          models/Llama-3.2-1B-enar --dry-run # bpe-bytelevel (3B+: untied lm_head is pruned too)
  python3 scripts/prune_vocab.py models/gemma-3-270m          models/gemma-3-270m-enar --drop-unused   # bpe-sentencepiece
  python3 scripts/prune_vocab.py models/multilingual-e5-small models/e5-small-enar              # unigram (BERT weights without "bert." prefix)
  python3 scripts/prune_vocab.py models/bert-base-multilingual-cased models/mbert-enar          # wordpiece (+ MLM head tied decoder / bias)
  python3 scripts/prune_vocab.py models/whisper-tiny          models/whisper-tiny-enar --keep-langs ar,en

What to expect for the real models. The table sizes below are rows x hidden x bytes per value from the PUBLISHED
configs and parameter counts (not measured here: huggingface.co is not reachable from the build machine), and
the sizes AFTER pruning cannot be measured here either: print them on the phone with --dry-run, which needs only
tokenizer.json + config.json + the safetensors header. Only Qwen2.5-0.5B was measured on a phone (151936 -> 101079
rows, results bit-identical on a classification task, peak memory -189 MB). Everything else is verified on random-init
models built with the real transformers classes (tests/test_prune_vocab_families.py), NOT on pretrained weights.

  model                          family             rows x hidden      table (dtype)      share of the model file
  Qwen2.5-0.5B                   bpe-bytelevel      151936 x 896       272 MB (bf16)      ~28 %
  Qwen3-0.6B                     bpe-bytelevel      151936 x 1024      311 MB (bf16)      ~26 %
  Llama-3.2-1B (tied)            bpe-bytelevel      128256 x 2048      525 MB (bf16)      ~21 %
  Gemma-3-270M                   bpe-sentencepiece  262144 x 640       336 MB (bf16)      ~63 %  (168M of 270M parameters)
  multilingual-e5-small          unigram            250037 x 384       384 MB (f32)       ~80 %
  paraphrase-multilingual-MiniLM unigram            250037 x 384       384 MB (f32)       ~80 %
  bert-base-multilingual-cased   wordpiece          119547 x 768       367 MB (f32)       ~52 %
  distilbert-base-multilingual   wordpiece          119547 x 768       367 MB (f32)       ~68 %
  Whisper tiny                   whisper            51865 x 384        80 MB (f32)        ~53 %
  Whisper base                   whisper            51865 x 512        106 MB (f32)       ~37 %

  Refused (several shards): Llama-3.2-3B (tied, 788 MB table, 2 shards), Llama-3.1-8B (untied lm_head, 4 shards) and
  every other model of a few GB. The untied lm_head path (rows pruned in both the embedding and lm_head.weight) is
  covered by the test with a random-init Llama, not by a real 3B+ checkpoint.

The tokenizers are different, so are the shares of rows that survive: English + Arabic is a small part of the
vocabulary of the 250k-piece XLM-R and of the 262k-piece Gemma tokenizer and a bigger part of the 51k Whisper one.

Not supported (the script says which family of problem it is): sharded checkpoints (model.safetensors.index.json:
models of several GB, usually 3B+ / 4B+), pickle checkpoints (pytorch_model.bin: convert to safetensors first),
multimodal checkpoints (vision_config / nested text_config: Gemma-3 4B and larger, PaliGemma ...), tokenizers other
than the five families above, BPE with continuing_subword_prefix / end_of_word_suffix.
"""
import argparse, base64, binascii, json, os, re, shutil, struct, sys, tempfile, unicodedata
from bisect import bisect_right
from collections import defaultdict

FAMILIES = ("bpe-bytelevel", "bpe-sentencepiece", "unigram", "wordpiece", "whisper")


def die(msg):
    raise SystemExit(msg)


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
UNUSED_RE = re.compile(r"^(<unused\d+>|\[unused\d+\])$")   # Gemma / BERT placeholder tokens (dropped only with --drop-unused)
BYTE_TOKEN_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")        # SentencePiece byte fallback pieces
LANG_RE = re.compile(r"^<\|([a-z]{2,3})\|>$")              # Whisper language tokens <|en|> <|haw|>
TS_RE = re.compile(r"^<\|\d+(?:\.\d+)?\|>$")               # Whisper timestamp tokens <|0.00|> ... <|30.00|>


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

    def widened(self, forms):
        """A set that also holds what the tokenizer's normaliser turns the members into (see normalizer_forms), closed
        under repeated application: the normaliser is a pipeline (NFKC, then lower-casing ...), so the image of an
        image has to stay in the set too (U+2107 -> NFKC U+0190 -> lower U+025B). The fixed point of the forms applied
        in any order and any number of times contains the image of every real pipeline built from them."""
        if not forms:
            return self
        extra, todo = set(), list(self.codepoints())
        while todo:
            ch = chr(todo.pop())
            for f in forms:
                if f == "lower":
                    image = ch.lower()
                elif f == "strip":      # accent stripping: NFD without the combining marks (BERT uncased)
                    image = "".join(c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn")
                else:
                    image = unicodedata.normalize(f, ch)
                for c in image:
                    o = ord(c)
                    if o not in self and o not in extra:
                        extra.add(o)
                        todo.append(o)
        return CharSet(list(self.ranges) + [(c, c) for c in extra]) if extra else self


def make_charset(keep, emoji=True):
    ranges = list(COMMON) + (list(EMOJI) if emoji else [])
    for g in keep:
        if g not in GROUPS:
            die("unknown group '%s'; available: %s" % (g, ", ".join(sorted(GROUPS))))
        ranges += GROUPS[g]
    return CharSet(ranges)


def script_of(cp):
    for name, ranges in GROUPS.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return name
    return "other"


def normalizer_forms(normalizer, tok_cfg):
    """Unicode normalisations / case folding the tokenizer applies before it looks pieces up."""
    types, forms = [], set()

    def walk(n):
        if isinstance(n, dict):
            if isinstance(n.get("type"), str):
                types.append(n)
            for v in n.values():
                walk(v)
        elif isinstance(n, list):
            for v in n:
                walk(v)
    walk(normalizer)
    for n in types:
        t = n["type"]
        if t in ("NFC", "NFD", "NFKC", "NFKD"):
            forms.add(t)
        elif t == "Precompiled":      # sentencepiece's nmt_nfkc table: close to NFKC
            forms.add("NFKC")
            cm = n.get("precompiled_charsmap")
            if cm is not None:   # copied verbatim to the output, so a damaged one is refused here rather than passed on
                try:
                    if not isinstance(cm, str):
                        raise ValueError("not a string")
                    base64.b64decode(cm, validate=True)
                except (ValueError, binascii.Error):
                    die("tokenizer.json normalizer Precompiled: 'precompiled_charsmap' is not valid base64 (the file is damaged)")
        elif t == "Lowercase":
            forms.add("lower")
        elif t == "StripAccents":
            forms.add("strip")
        elif t == "BertNormalizer":
            low = n.get("lowercase", True)
            if low:
                forms.add("lower")
            if n.get("strip_accents") or (n.get("strip_accents") is None and low):
                forms.add("strip")
    if normalizer is None and isinstance(tok_cfg, dict) and tok_cfg.get("do_lower_case"):  # slow BERT tokenizers
        forms |= {"lower", "strip"}
    return sorted(forms)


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
# Token classification ("judges": does this token belong to the kept scripts?)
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

    def text(self, token):
        return (self.raw(token) or b"").decode("utf-8", "ignore")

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


class PieceJudge:
    """Pieces written in characters (SentencePiece, WordPiece): the visible space and the ## prefix are not content."""

    def __init__(self, cs, prefix=""):
        self.cs, self.prefix = cs, prefix

    def text(self, piece):
        if self.prefix and piece.startswith(self.prefix):
            piece = piece[len(self.prefix):]
        return piece.replace(SPACE_MARK, "")

    def ok(self, piece):
        return bool(BYTE_TOKEN_RE.match(piece)) or all(ord(c) in self.cs for c in self.text(piece))


def piece_ok(piece, cs):  # kept for callers of the old API
    return PieceJudge(cs).ok(piece)


# ---------------------------------------------------------------------------------------------------------------
# safetensors (just enough to copy tensors and drop rows of the token tables)
# ---------------------------------------------------------------------------------------------------------------
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "U16": 2, "U32": 4, "U64": 8, "F8_E4M3": 1, "F8_E5M2": 1}
# Tensors whose first axis is the vocabulary (matched by name suffix, and only when the row count agrees):
INPUT_TABLES = ("embed_tokens.weight", "word_embeddings.weight", "shared.weight", "wte.weight")
OUTPUT_TABLES = ("lm_head.weight", "lm_head.bias", "lm_head.decoder.weight", "lm_head.decoder.bias", "embed_out.weight",
                 "predictions.decoder.weight", "predictions.decoder.bias", "predictions.bias",   # BERT MLM head
                 "vocab_projector.weight", "vocab_projector.bias",                                # DistilBERT MLM head
                 "proj_out.weight")                                                               # Whisper (tied to embed_tokens)
VOCAB_TENSORS = INPUT_TABLES + OUTPUT_TABLES
MULTIMODAL_TENSOR_MARKS = ("vision_tower", "vision_model", "multi_modal_projector", "audio_tower", "visual.")


def read_header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            die("%s: too short for a safetensors file" % path)
        hlen = struct.unpack("<Q", raw)[0]
        if hlen == 0 or hlen > (64 << 20) or 8 + hlen > size:   # the safetensors library caps headers at 100 MB; real ones are < 1 MB
            die("%s: implausible safetensors header size" % path)
        try:
            header = json.loads(f.read(hlen).decode("utf-8"))
        except ValueError as e:
            die("%s: the safetensors header is not valid JSON (%s)" % (path, e))
    if not isinstance(header, dict):
        die("%s: the safetensors header is not an object" % path)
    meta = header.pop("__metadata__", None)
    for name, t in header.items():
        try:
            a, b = t["data_offsets"]
            n = DTYPE_BYTES.get(t["dtype"])
            shape = list(t["shape"])
            # real integers only: a float / string / bool offset would otherwise fail later in arithmetic or in a slice
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in (a, b, *shape)):
                raise TypeError("non-integer offset or dimension")
        except (KeyError, TypeError, ValueError):
            die("%s: tensor %s has a malformed header entry" % (path, name))
        if n is None:
            die("%s: unsupported dtype %s for %s" % (path, t["dtype"], name))
        count = 1
        for d in shape:
            if d < 0:
                die("%s: tensor %s has a negative dimension" % (path, name))
            count *= d
        if a < 0 or b - a != count * n or 8 + hlen + b > size:
            die("%s: tensor %s does not match its shape / the file size" % (path, name))
    return header, meta, 8 + hlen


def find_vocab_tensors(header, cfg, path):
    """-> (rows, [names of the tensors to prune]). Several token tables must agree on the row count."""
    for name in header:
        if any(m in name for m in MULTIMODAL_TENSOR_MARKS):
            die("%s holds multimodal weights (%s): only text-only checkpoints are handled. Gemma-3 4B and larger, "
                "PaliGemma, LLaVA, Qwen-VL ... also need their image tokens and projector kept in step; use a text-only model "
                "(Gemma-3-270M and 1B are text-only)" % (path, name))
    inputs = {n: t["shape"][0] for n, t in header.items() if any(n.endswith(s) for s in INPUT_TABLES) and len(t["shape"]) == 2}
    if not inputs:
        die("no token embedding table found in %s (looked for %s)" % (path, ", ".join(INPUT_TABLES)))
    want = cfg.get("vocab_size") if isinstance(cfg, dict) else None
    sizes = sorted(set(inputs.values()))
    if want in sizes:
        rows = want
    elif len(sizes) == 1:
        rows = sizes[0]
    else:
        die("%s has several token tables with different row counts (%s) and config.json vocab_size (%s) matches none of them"
            % (path, ", ".join("%s=%d" % kv for kv in sorted(inputs.items())), want))
    names = []
    for name, t in sorted(header.items()):
        if not any(name.endswith(s) for s in VOCAB_TENSORS):
            continue
        if len(t["shape"]) >= 1 and t["shape"][0] == rows:
            names.append(name)
        elif name in inputs or any(name.endswith(s) for s in OUTPUT_TABLES):
            die("%s: tensor %s looks like a token table but has %s rows while the embedding has %d: the checkpoint is "
                "not a plain tied/untied vocabulary layout" % (path, name, t["shape"][0] if t["shape"] else "no", rows))
    return rows, names


def estimate_size(header, hdr_bytes, names, rows, n_rows_kept):
    """-> (bytes of the pruned file, bytes of the pruned tables before, after)."""
    total, tb, ta = 0, 0, 0
    for name, t in header.items():
        n = t["data_offsets"][1] - t["data_offsets"][0]
        if name in names:
            tb += n
            n = n // rows * n_rows_kept
            ta += n
        total += n
    return 8 + hdr_bytes + total, tb, ta


def prune_safetensors(src, dst, keep_rows, rows, names):
    """Copies every tensor byte for byte, except the vocabulary tables, of which only `keep_rows` survive."""
    header, meta, data_start = read_header(src)
    plan, offset = [], 0
    for name, t in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        shape = list(t["shape"])
        eb = DTYPE_BYTES[t["dtype"]]
        if name in names:
            shape[0] = len(keep_rows)
        count = 1
        for d in shape:
            count *= d
        plan.append((name, t, shape, offset, count * eb))
        offset += count * eb
    out_header = {} if meta is None else {"__metadata__": meta}
    for name, t, shape, off, nbytes in plan:
        out_header[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [off, off + nbytes]}
    hbytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * (-len(hbytes) % 8)
    runs = []   # consecutive kept rows are read with one call
    for r in keep_rows:
        if runs and runs[-1][0] + runs[-1][1] == r:
            runs[-1][1] += 1
        else:
            runs.append([r, 1])
    chunk_max = 8 << 20
    with open(src, "rb") as f, open(dst, "wb") as g:
        g.write(struct.pack("<Q", len(hbytes)))
        g.write(hbytes)
        for name, t, shape, off, nbytes in plan:
            begin = data_start + t["data_offsets"][0]
            if name in names:
                row = (t["data_offsets"][1] - t["data_offsets"][0]) // rows
                for start, n in runs:
                    f.seek(begin + start * row)
                    left = n * row
                    while left:
                        chunk = f.read(min(left, chunk_max))
                        if not chunk:
                            die("%s: truncated while reading rows %d.. of %s" % (src, start, name))
                        g.write(chunk)
                        left -= len(chunk)
            else:
                f.seek(begin)
                left = nbytes
                while left:
                    chunk = f.read(min(left, chunk_max))
                    if not chunk:
                        die("%s: truncated while reading %s" % (src, name))
                    g.write(chunk)
                    left -= len(chunk)
    return [n for n, *_ in plan if n in names]


# ---------------------------------------------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------------------------------------------
def dump(obj, path, compact=True):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":") if compact else None)


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError, RecursionError, MemoryError) as e:   # ValueError covers JSONDecodeError and bad UTF-8
        die("%s: cannot be read as JSON (%s)" % (path, type(e).__name__ if isinstance(e, (RecursionError, MemoryError)) else e))


def field(obj, key, types, where):
    if not isinstance(obj, dict) or key not in obj:
        die("%s: field '%s' is missing" % (where, key))
    if not isinstance(obj[key], types):
        die("%s: field '%s' has an unexpected type %s" % (where, key, type(obj[key]).__name__))
    return obj[key]


def added_list(tj):
    out = tj.get("added_tokens")
    if out is None:
        return []
    if not isinstance(out, list):
        die("tokenizer.json: field 'added_tokens' is not a list")
    for a in out:
        if not isinstance(a, dict) or not isinstance(a.get("content"), str) or not isinstance(a.get("id"), int) or isinstance(a.get("id"), bool) or a["id"] < 0:
            die("tokenizer.json: an entry of 'added_tokens' has no string 'content' / non-negative integer 'id': %r" % (a,))
    return out


def token_contents(v):
    """Names of the tokens in a tokenizer_config / special_tokens_map value (a string, {'content': ..} or a list of them)."""
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict) and isinstance(v.get("content"), str):
        return [v["content"]]
    if isinstance(v, list):
        return [c for x in v for c in token_contents(x)]
    return []


# ---------------------------------------------------------------------------------------------------------------
# Everything the families need, loaded once
# ---------------------------------------------------------------------------------------------------------------
class Ctx:
    pass


class Plan:
    def __init__(self, family):
        self.family = family
        self.keep_old = []          # sorted old ids that stay (also ids beyond the table that belong to added tokens)
        self.tok_of = {}            # old id -> token text (vocabulary and added tokens)
        self.dropped_why = {}       # old id -> label for rules that are not "script": "unused placeholders", "whisper language tokens"
        self.text_of = None         # token -> text used to report the script of a dropped token
        self.kept_merges = None
        self.notes = []
        self.extra = {}


def same_folder(a, b):
    """True when two paths name the same folder: by resolved name (symlinks, '..') and by identity on disk (the same
    inode: aliases of one folder, e.g. a bind mount or a case-insensitive card that spells it two ways)."""
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:     # one of them does not exist (yet): it cannot be the other one
        return False


def load_ctx(a):
    c = Ctx()
    c.args = a
    c.notes = []        # what detect_family has to say, joined to the plan's notes
    c.src, c.dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    if same_folder(c.src, c.dst):
        die("the destination must be a different folder from the source (%s and %s are the same folder: a link, a '..' path "
            "or an alias of it)" % (c.src, c.dst))
    if not os.path.isdir(c.src):
        die("%s is not a folder" % c.src)
    names = os.listdir(c.src)
    if "model.safetensors.index.json" in names or any(re.match(r"^model-\d+-of-\d+\.safetensors$", n) for n in names):
        die("sharded checkpoint (model.safetensors.index.json): the model is stored in several files, which is the "
            "layout of models of a few GB and up (3B+ Llama / Qwen, Gemma-3 4B and larger). This tool rewrites a single "
            "model.safetensors; prune a smaller single-file model or merge the shards first")
    c.st_path = os.path.join(c.src, "model.safetensors")
    if not os.path.exists(c.st_path) and not a.dry_run:
        if any(n in names for n in ("pytorch_model.bin", "pytorch_model.bin.index.json", "tf_model.h5", "flax_model.msgpack")):
            die("%s has no model.safetensors, only a pickle/TF/Flax checkpoint (pytorch_model.bin ...): convert it to safetensors first" % c.src)
        die("%s not found" % c.st_path)
    cfg_path = os.path.join(c.src, "config.json")
    if not os.path.exists(cfg_path):
        die("%s not found" % cfg_path)
    c.cfg = load(cfg_path)
    if not isinstance(c.cfg, dict):
        die("%s: the top level is not an object" % cfg_path)
    mt = str(c.cfg.get("model_type", ""))
    if "vision_config" in c.cfg or "audio_config" in c.cfg or "text_config" in c.cfg or mt in ("gemma3", "paligemma", "llava", "gemma3n"):
        die("%s is a multimodal checkpoint (model_type '%s', config.json has %s): only text-only checkpoints are handled. "
            "The text model sits under 'text_config' / 'language_model.' there together with image-token ids of its own; "
            "Gemma-3-270M and 1B are text-only (model_type gemma3_text) and work"
            % (c.src, mt, "/".join(k for k in ("vision_config", "audio_config", "text_config") if k in c.cfg) or "a multimodal model_type"))
    c.model_type = mt
    def small(name, default):
        p = os.path.join(c.src, name)
        if not os.path.exists(p):
            return default
        v = load(p)
        if not isinstance(v, dict):
            die("%s: the top level is not an object" % p)
        return v
    c.tok_cfg = small("tokenizer_config.json", {})
    c.gen = small("generation_config.json", None)
    c.smap = small("special_tokens_map.json", {})
    c.tj = small("tokenizer.json", None)
    c.vocab_txt = os.path.join(c.src, "vocab.txt") if os.path.exists(os.path.join(c.src, "vocab.txt")) else None
    if c.tj is None and c.vocab_txt is None:
        die("%s not found (tokenizer.json is required; only WordPiece models may have a bare vocab.txt)" % os.path.join(c.src, "tokenizer.json"))
    c.base_cs = make_charset([g.strip() for g in a.keep.split(",") if g.strip()], emoji=not a.no_emoji)
    return c


def bpe_flavour(model, tj, added):
    """What the BPE tokenizer.json is written in. -> (flavour, why, sure): "bpe-bytelevel" / "bpe-sentencepiece", or
    (None, "", False) when neither can be told (a plain BPE vocabulary with characters outside the byte alphabet and no
    SentencePiece marks: only an explicit --family can decide). sure is False for the one guess, "every piece happens to
    lie in the byte alphabet" (a tiny ASCII vocabulary reads as both): --family may overrule a guess, not a mark."""
    vocab = field(model, "vocab", dict, "tokenizer.json model")
    blob = json.dumps([tj.get("pre_tokenizer"), tj.get("decoder")])
    if "ByteLevel" in blob:
        return "bpe-bytelevel", "it has a ByteLevel pre-tokenizer / decoder", True
    if model.get("byte_fallback"):
        return "bpe-sentencepiece", "it has byte_fallback", True
    if any(isinstance(t, str) and t.startswith(SPACE_MARK) for t in vocab):
        return "bpe-sentencepiece", "its pieces start with '%s'" % SPACE_MARK, True
    alphabet = set(bytes_to_unicode().values())
    if all(all(ch in alphabet for ch in t) for t in vocab if t not in added):
        return "bpe-bytelevel", "every piece is written in the byte-level alphabet", False
    return None, "", False


def detect_family(c):
    want = c.args.family
    if c.tj is None:
        fam = "wordpiece"
        if want not in ("auto", fam):
            die("--family %s needs tokenizer.json (only a vocab.txt was found, which is a WordPiece vocabulary)" % want)
        return fam
    model = field(c.tj, "model", dict, "tokenizer.json")
    kind = field(model, "type", str, "tokenizer.json model")
    added = [a["content"] for a in added_list(c.tj)]
    detected, why, sure = None, "", False
    if kind == "BPE":
        detected, why, sure = bpe_flavour(model, c.tj, added)
        if detected is None:
            if want == "auto":
                die("tokenizer.json model.vocab: this BPE tokenizer is neither byte-level (no ByteLevel pre-tokenizer/decoder) "
                    "nor SentencePiece style (no byte_fallback, no '%s' pieces); pass --family if you know better" % SPACE_MARK)
        elif detected == "bpe-bytelevel" and (c.model_type == "whisper" or "<|startoftranscript|>" in added):
            detected = "whisper"
    elif kind == "Unigram":
        detected = "unigram"
    elif kind == "WordPiece":
        detected = "wordpiece"
    else:
        die("tokenizer.json model.type %r is not supported (BPE, Unigram and WordPiece are)" % kind)
    if want == "auto":
        return detected
    ok = {"bpe-bytelevel": ("BPE",), "bpe-sentencepiece": ("BPE",), "whisper": ("BPE",), "unigram": ("Unigram",), "wordpiece": ("WordPiece",)}[want]
    if kind not in ok:
        die("--family %s does not fit tokenizer.json model.type %s (detected: %s)" % (want, kind, detected))
    # byte-level and SentencePiece vocabularies are written in different alphabets: the judge of the other one reads the
    # byte alphabet's characters as real text (or the reverse) and drops most of the vocabulary, so a forced family that
    # contradicts what the file shows is refused (when the file shows nothing, --family is the way to decide; when the
    # file only suggests something, --family decides and the report says what it overruled)
    if kind == "BPE" and detected is not None and (want == "bpe-sentencepiece") != (detected == "bpe-sentencepiece"):
        style = "SentencePiece-style BPE" if detected == "bpe-sentencepiece" else "byte-level BPE"
        if sure:
            die("--family %s contradicts tokenizer.json: %s, which is %s. Pruning it as %s would misjudge nearly every token; "
                "use --family %s (or leave --family out)" % (want, why, style, want, detected))
        c.notes.append("--family %s overrules the detection (%s: %s, a guess, not a mark of %s): check that the kept tokens are the ones you expect" % (want, why, style, style))
    return want


def special_names(c):
    """Tokens the configuration files name as special (kept even if they are not listed in tokenizer.json added_tokens)."""
    names = set()
    for src in (c.tok_cfg, c.smap):
        for k, v in src.items():
            if k.endswith("_token") or k == "additional_special_tokens" or k == "extra_special_tokens":
                if isinstance(v, dict) and k == "extra_special_tokens":
                    v = list(v.values())
                names.update(token_contents(v))
    return names


# ---------------------------------------------------------------------------------------------------------------
# Planning, per family. Each returns the set of old ids to keep (+ details in the Plan)
# ---------------------------------------------------------------------------------------------------------------
def vocab_table(tj, kind):
    """-> {old id: token} for the model's own vocabulary, with sanity checks (ids unique, added tokens not clashing)."""
    model = tj["model"]
    vocab = model.get("vocab")
    tok_of = {}
    if kind == "Unigram":
        if not isinstance(vocab, list) or not all(isinstance(e, list) and len(e) == 2 and isinstance(e[0], str) for e in vocab):
            die("tokenizer.json model.vocab: expected a list of [piece, score] for a Unigram model")
        for i, (p, _s) in enumerate(vocab):
            tok_of[i] = p
    else:
        if not isinstance(vocab, dict):
            die("tokenizer.json model.vocab: expected an object token -> id")
        for t, i in vocab.items():
            if not isinstance(i, int) or i < 0:
                die("tokenizer.json model.vocab: token %r has the id %r" % (t, i))
            if i in tok_of:
                die("tokenizer.json model.vocab: the id %d belongs to both %r and %r" % (i, tok_of[i], t))
            tok_of[i] = t
    return tok_of


def merge_table(model):
    raw = model.get("merges", [])
    if not isinstance(raw, list):
        die("tokenizer.json model.merges: expected a list")
    pairs = []
    for m in raw:
        if isinstance(m, str):
            ab = m.split(" ", 1)
            if len(ab) != 2:
                die("tokenizer.json model.merges: entry %r is not 'left right'" % m)
            pairs.append((ab[0], ab[1]))
        elif isinstance(m, list) and len(m) == 2 and all(isinstance(x, str) for x in m):
            pairs.append((m[0], m[1]))
        else:
            die("tokenizer.json model.merges: entry %r is neither 'left right' nor [left, right]" % (m,))
    return raw, pairs


def reach_merges(cand, pairs, base):
    """Fixed point without repeated passes: from the base tokens, a merge fires when both parts are reachable and the
    result is a candidate. -> (reachable tokens, sorted indices of the merges that stay)."""
    by_part = defaultdict(list)
    for i, (a, b) in enumerate(pairs):
        if a in cand and b in cand and a + b in cand:
            by_part[a].append(i)
            if b != a:
                by_part[b].append(i)
    reach, stack, done = set(base), list(base), set()
    while stack:
        t = stack.pop()
        for i in by_part.get(t, ()):
            if i in done:
                continue
            a, b = pairs[i]
            if a in reach and b in reach:
                done.add(i)
                r = a + b
                if r not in reach:
                    reach.add(r)
                    stack.append(r)
    return reach, sorted(done)


def plan_bpe(c, plan, judge, explicit, sentencepiece):
    tj = c.tj
    model = tj["model"]
    if model.get("continuing_subword_prefix") or model.get("end_of_word_suffix"):
        die("tokenizer.json model: BPE with continuing_subword_prefix / end_of_word_suffix is not supported")
    tok_of = vocab_table(tj, "BPE")
    vocab = model["vocab"]
    raw_merges, pairs = merge_table(model)
    plan.extra["raw_merges"], plan.extra["pairs"] = raw_merges, pairs
    added = {a["content"]: a["id"] for a in added_list(tj) if a["content"] not in explicit}
    keep_names = (special_names(c) - explicit) & set(vocab)
    alphabet = set(bytes_to_unicode().values())
    if not sentencepiece:
        for tok in vocab:
            if judge.raw(tok) is None and tok not in added and tok not in explicit:
                die("tokenizer.json model.vocab: entry %r is not byte-level BPE: this tokenizer is not supported "
                    "(try --family bpe-sentencepiece)" % tok)
    unk = model.get("unk_token") if isinstance(model.get("unk_token"), str) else None
    cand = {t for t in vocab if t not in explicit and (t in added or t in keep_names or t in alphabet or judge.ok(t) or (sentencepiece and t == unk))}
    if model.get("ignore_merges"):   # whole pre-tokens found in the vocabulary are emitted without merging (Llama-3)
        reach = set(cand)
        kept = [i for i, (a, b) in enumerate(pairs) if a in cand and b in cand and a + b in cand]
    else:
        if sentencepiece:   # base tokens: every candidate no merge produces (single characters, bytes, unk, orphans)
            produced = {a + b for a, b in pairs}
            base = {t for t in cand if t not in produced}
        else:
            base = {t for t in cand if t in alphabet}
        reach, kept = reach_merges(cand, pairs, base)
    keep = {t for t in vocab if t in added or t in keep_names or t in reach}
    ids = {vocab[t] for t in keep} | set(added.values())
    plan.kept_merges = kept
    plan.extra["added_kept"] = added
    plan.tok_of = dict(tok_of)
    for a in added_list(tj):
        plan.tok_of.setdefault(a["id"], a["content"])
    return ids


def plan_unigram(c, plan, judge, explicit):
    tj = c.tj
    model = tj["model"]
    tok_of = vocab_table(tj, "Unigram")
    added = {a["content"]: a["id"] for a in added_list(tj) if a["content"] not in explicit}
    unk = model.get("unk_id")
    keep_names = special_names(c) - explicit
    byte_fb = bool(model.get("byte_fallback"))
    keep = set()
    for i, piece in tok_of.items():
        if piece in explicit:
            continue
        if piece in added or piece in keep_names or i == unk or judge.ok(piece) or (byte_fb and BYTE_TOKEN_RE.match(piece)):
            keep.add(i)
    plan.tok_of = dict(tok_of)
    for a in added_list(tj):
        plan.tok_of.setdefault(a["id"], a["content"])
    plan.extra["added_kept"] = added
    return keep | set(added.values())


def read_vocab_txt(path):
    try:
        with open(path, encoding="utf-8", newline="\n") as f:   # newline="\n": no translation of a stray CR into a line break
            return [line.rstrip("\n").rstrip("\r") for line in f.readlines()]
    except (UnicodeDecodeError, OSError) as e:
        die("%s: cannot be read as UTF-8 text (%s)" % (path, e))


def plan_wordpiece(c, plan, judge, explicit):
    names = special_names(c)
    names |= {t for t in ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")}
    names -= explicit
    if c.tj is not None:
        model = c.tj["model"]
        tok_of = vocab_table(c.tj, "WordPiece")
        added = {a["content"]: a["id"] for a in added_list(c.tj) if a["content"] not in explicit}
        if isinstance(model.get("unk_token"), str):
            names.add(model["unk_token"])
        if c.vocab_txt:
            lines = read_vocab_txt(c.vocab_txt)
            for i, t in tok_of.items():
                if i >= len(lines) or lines[i] != t:
                    die("%s and tokenizer.json disagree on token id %d (%r in tokenizer.json, %r in vocab.txt): fix the source first"
                        % (c.vocab_txt, i, t, lines[i] if i < len(lines) else None))
            if len(lines) != len(tok_of):
                die("%s has %d lines but tokenizer.json model.vocab has %d tokens" % (c.vocab_txt, len(lines), len(tok_of)))
        prefix = model.get("continuing_subword_prefix", "##")
        prefix = prefix if isinstance(prefix, str) else "##"
        plan.extra["added_kept"] = added
        plan.tok_of = dict(tok_of)
        for a in added_list(c.tj):
            plan.tok_of.setdefault(a["id"], a["content"])
    else:
        lines = read_vocab_txt(c.vocab_txt)
        tok_of = dict(enumerate(lines))
        added, prefix = {}, "##"
        plan.extra["added_kept"] = added
        plan.tok_of = dict(tok_of)
    judge.prefix = prefix
    keep = {i for i, t in tok_of.items() if t not in explicit and (t in names or t in added or judge.ok(t))}
    return keep | set(added.values())


def plan_whisper(c, plan, judge, explicit_rules):
    """Byte-level BPE for the text tokens + special tokens: languages filtered, everything else (incl. all timestamps) stays."""
    tj = c.tj
    added = added_list(tj)
    langs = {a["content"][2:-2]: a for a in added if LANG_RE.match(a["content"])}
    sel = c.args.keep_langs
    if sel is None:
        sel = "en,ar"
        if set(g.strip() for g in c.args.keep.split(",")) - {"en", "ar", ""}:
            plan.notes.append("--keep names more scripts but --keep-langs was not given: only the language tokens en,ar stay (add --keep-langs ...)")
    drop_langs = set()
    if not langs:
        plan.notes.append("no language tokens in this tokenizer (English-only Whisper): --keep-langs has nothing to do")
    elif sel.strip().lower() != "all":
        want = [x.strip().lower() for x in sel.split(",") if x.strip()]
        missing = [x for x in want if x not in langs]
        if missing or not want:
            die("--keep-langs: %s not among the language tokens of this tokenizer (available: %s)"
                % (", ".join(missing) if missing else "nothing given", ", ".join(sorted(langs))))
        drop_langs = {langs[code]["content"] for code in langs if code not in want}
        plan.extra["kept_langs"] = sorted(want)
    else:
        plan.extra["kept_langs"] = sorted(langs)
    explicit = set(explicit_rules) | drop_langs
    ids = plan_bpe(c, plan, judge, explicit, False)
    plan.extra["drop_langs"] = drop_langs
    return ids, drop_langs


def check_whisper_timestamps(c, plan, new_of):
    """timestamp_begin = <|notimestamps|> + 1 and the timestamps contiguous in order (the decoder and the tokenizer's
    decode() rely on it): checked on the original, and then it must hold after renumbering."""
    by = {a["content"]: a["id"] for a in added_list(c.tj)}
    ts = sorted(i for t, i in by.items() if TS_RE.match(t))
    if not ts or "<|notimestamps|>" not in by:
        return
    ok_before = ts == list(range(ts[0], ts[0] + len(ts))) and ts[0] == by["<|notimestamps|>"] + 1
    if not ok_before:
        plan.notes.append("the timestamp tokens are not contiguous right after <|notimestamps|> in the source either: left as they are")
        return
    n = [new_of.get(i) for i in ts]
    if None in n or n != list(range(n[0], n[0] + len(n))) or n[0] != new_of[by["<|notimestamps|>"]] + 1:
        die("internal error: the timestamp tokens would not stay contiguous after <|notimestamps|>")


# ---------------------------------------------------------------------------------------------------------------
# Remapping of ids stored outside the tokenizer
# ---------------------------------------------------------------------------------------------------------------
class Remap:
    def __init__(self, new_of, tok_of, explicit_ids):
        self.new_of, self.tok_of, self.explicit_ids = new_of, tok_of, explicit_ids

    def one(self, i, what):
        if isinstance(i, bool) or not isinstance(i, int):
            die("%s: expected a token id, found %r" % (what, i))
        if i not in self.new_of:
            tok = self.tok_of.get(i)
            die("%s refers to token id %d%s, which %s" % (what, i, " (%r)" % tok if tok is not None else "",
                "would be dropped" if tok is not None else "does not exist in the tokenizer"))
        return self.new_of[i]

    def ids(self, v, what):
        return [self.one(i, what) for i in v] if isinstance(v, list) else self.one(v, what)

    def filtered(self, v, what):
        """suppress lists: an id that no longer exists needs no suppressing."""
        if not isinstance(v, list):
            return v
        for i in v:
            if isinstance(i, bool) or not isinstance(i, int):
                die("%s: expected a list of token ids, found %r" % (what, i))
        return [self.new_of[i] for i in v if i in self.new_of]


SCALAR_ID_KEYS = ("bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id", "cls_token_id", "unk_token_id", "mask_token_id",
                  "decoder_start_token_id", "forced_bos_token_id", "forced_eos_token_id", "no_timestamps_token_id", "prev_sot_token_id",
                  "image_token_id", "image_token_index", "boi_token_id", "eoi_token_id")
FILTER_ID_KEYS = ("suppress_tokens", "begin_suppress_tokens")


def remap_config(cfg, rm, new_rows, set_vocab_size, what):
    cfg = json.loads(json.dumps(cfg))
    for k in SCALAR_ID_KEYS:
        if cfg.get(k) is not None:
            cfg[k] = rm.ids(cfg[k], "%s.%s" % (what, k))
    for k in FILTER_ID_KEYS:
        if cfg.get(k) is not None:
            cfg[k] = rm.filtered(cfg[k], "%s.%s" % (what, k))
    if isinstance(cfg.get("forced_decoder_ids"), list):   # [[position, id or null], ...]
        for e in cfg["forced_decoder_ids"]:
            if not (isinstance(e, list) and len(e) == 2):
                die("%s.forced_decoder_ids: expected [position, token id] pairs, found %r" % (what, e))
        cfg["forced_decoder_ids"] = [[p, None if t is None else rm.one(t, "%s.forced_decoder_ids" % what)] for p, t in cfg["forced_decoder_ids"]]
    if isinstance(cfg.get("lang_to_id"), dict):           # Whisper: "<|xx|>" -> id; dropped languages disappear
        for k, i in cfg["lang_to_id"].items():
            if isinstance(i, bool) or not isinstance(i, int):
                die("%s.lang_to_id.%s: expected a token id, found %r" % (what, k, i))
        cfg["lang_to_id"] = {k: rm.new_of[i] for k, i in cfg["lang_to_id"].items() if i in rm.new_of}
    if isinstance(cfg.get("task_to_id"), dict):
        cfg["task_to_id"] = {k: rm.one(i, "%s.task_to_id.%s" % (what, k)) for k, i in cfg["task_to_id"].items()}
    if isinstance(cfg.get("bad_words_ids"), list):
        for seq in cfg["bad_words_ids"]:
            if not isinstance(seq, list):
                die("%s.bad_words_ids: expected a list of token id lists, found %r" % (what, seq))
            rm.filtered(seq, "%s.bad_words_ids" % what)
        cfg["bad_words_ids"] = [[rm.new_of[i] for i in seq] for seq in cfg["bad_words_ids"] if all(i in rm.new_of for i in seq)]
    if set_vocab_size:
        cfg["vocab_size"] = new_rows
    return cfg


def remap_post_processor(pp, rm):
    if not isinstance(pp, dict):
        return pp
    for key in ("sep", "cls"):
        if isinstance(pp.get(key), list) and len(pp[key]) == 2:
            pp[key][1] = rm.ids(pp[key][1], "post_processor." + key)
    if isinstance(pp.get("special_tokens"), dict):
        for st in pp["special_tokens"].values():
            if isinstance(st, dict) and "ids" in st:
                st["ids"] = rm.ids(st["ids"], "post_processor.special_tokens")
    if isinstance(pp.get("processors"), list):   # Sequence post-processor
        for sub in pp["processors"]:
            remap_post_processor(sub, rm)
    return pp


def names_dropped(v, dropped):
    """v is a token name, or an AddedToken-style object {"content": name, ...}, naming a token that is dropped."""
    if isinstance(v, dict):
        v = v.get("content")
    return isinstance(v, str) and v in dropped


def scrub_token_names(obj, dropped, where):
    """Removes dropped token names from the lists of a tokenizer_config / special_tokens_map; a single-valued field
    (bos_token ...) that names a dropped token is an error."""
    if not dropped:
        return obj
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "added_tokens_decoder":
                out[k] = v
            elif names_dropped(v, dropped):
                die("%s: field '%s' names the token %r, which would be dropped" % (where, k, v if isinstance(v, str) else v["content"]))
            else:
                out[k] = scrub_token_names(v, dropped, where)
        return out
    if isinstance(obj, list):
        return [scrub_token_names(x, dropped, where) for x in obj if not names_dropped(x, dropped)]
    return obj


# ---------------------------------------------------------------------------------------------------------------
def every_token_name(c, kind):
    names = set()
    if c.tj is not None:
        v = c.tj["model"].get("vocab")
        if kind == "Unigram" and isinstance(v, list):
            names |= {e[0] for e in v if isinstance(e, list) and e and isinstance(e[0], str)}
        elif isinstance(v, dict):
            names |= set(v)
        names |= {a["content"] for a in added_list(c.tj)}
    else:
        names |= set(read_vocab_txt(c.vocab_txt))
    return names


def human(n):
    return "%.1f MB" % (n / 1e6)


STAGE_PREFIX = ".prune_vocab_"     # hidden folder inside the destination where the output is assembled (see commit_stage)


def check_destination(c):
    """Refuses a destination that cannot take the output, before any work is done; with --force also sweeps the staging
    folders a killed run left behind."""
    p = c.dst
    while not os.path.lexists(p) and os.path.dirname(p) != p:    # nearest part of the path that exists
        p = os.path.dirname(p)
    if not os.path.isdir(p):
        die("cannot write into %s: %s is not a folder" % (c.dst, p) if p != c.dst else "cannot write into %s: it exists and is not a folder" % c.dst)
    if p != c.dst:
        return
    try:
        names = os.listdir(c.dst)
    except OSError as e:
        die("cannot read the destination folder %s: %s" % (c.dst, e.strerror or e))
    if names and not c.args.force:
        die("%s is not empty (use --force)" % c.dst)
    for n in names:
        q = os.path.join(c.dst, n)
        if n.startswith(STAGE_PREFIX) and os.path.isdir(q) and not os.path.islink(q):
            shutil.rmtree(q, ignore_errors=True)


def commit_stage(stage, dst):
    """Moves the finished files of the staging folder into the destination, the report last (its presence means the run
    is complete). A rename never writes through an existing file or link: a destination entry that is a link to a source
    file is replaced by the new file and the source stays as it was."""
    for name in sorted(os.listdir(stage), key=lambda n: n == "prune_report.json"):
        s, t = os.path.join(stage, name), os.path.join(dst, name)
        if os.path.isdir(s):
            if os.path.islink(t) or os.path.isfile(t):
                os.unlink(t)
            elif os.path.isdir(t):
                shutil.rmtree(t)
        os.replace(s, t)
    os.rmdir(stage)


def main(argv=None):
    """Entry point: every failure the files can cause ends as SystemExit with a readable message (never a traceback)."""
    try:
        return _main(argv)
    except (SystemExit, KeyboardInterrupt):
        raise
    except RecursionError:
        die("the input files are nested too deeply")
    except MemoryError:
        die("not enough memory for these files")
    except OSError as e:    # the write phase turns its own I/O errors into messages; what is left here is a file that could not be read
        if os.environ.get("PRUNE_VOCAB_TRACEBACK"):
            raise
        die("a file could not be read (%s: %s). Set PRUNE_VOCAB_TRACEBACK=1 for the traceback" % (type(e).__name__, e))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError, UnicodeError) as e:
        if os.environ.get("PRUNE_VOCAB_TRACEBACK"):   # for the fuzz test and for debugging
            raise
        die("unexpected structure in the input files (%s: %s); the tool refuses instead of guessing. Set PRUNE_VOCAB_TRACEBACK=1 for the traceback"
            % (type(e).__name__, e))


def _main(argv=None):
    ap = argparse.ArgumentParser(description="Remove the vocabulary of other languages from a model (default: keep English and Arabic).")
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--family", default="auto", choices=("auto",) + FAMILIES, help="tokenizer family (default: detect from tokenizer.json / config.json)")
    ap.add_argument("--keep", default="en,ar", help="comma separated groups to keep besides the language-neutral ones: " + ", ".join(sorted(GROUPS)))
    ap.add_argument("--keep-langs", default=None, help="Whisper only: language tokens to keep, e.g. ar,en (default en,ar; 'all' keeps every language)")
    ap.add_argument("--no-emoji", action="store_true", help="drop emoji tokens too")
    ap.add_argument("--drop-unused", action="store_true", help="also drop the <unusedN> / [unusedN] placeholder tokens (Gemma: thousands of rows)")
    ap.add_argument("--dry-run", action="store_true", help="only report what would be dropped (and the estimated size), write nothing")
    ap.add_argument("--corpus", help="a text file: report how many of its characters lie outside the kept scripts")
    ap.add_argument("--force", action="store_true", help="write into a non-empty destination folder")
    a = ap.parse_args(argv)

    c = load_ctx(a)
    if not a.dry_run:
        check_destination(c)
    fam = detect_family(c)
    kind = c.tj["model"]["type"] if c.tj is not None else "WordPiece"
    forms = normalizer_forms(c.tj.get("normalizer") if c.tj is not None else None, c.tok_cfg)
    cs = c.base_cs.widened(forms)

    # ---- which tokens are dropped by an explicit rule (not by script)
    explicit = set()
    if a.drop_unused:
        explicit = {t for t in every_token_name(c, kind) if UNUSED_RE.match(t)}
    plan = Plan(fam)
    if fam in ("bpe-bytelevel", "whisper"):
        judge = ByteLevelJudge(cs)
    elif fam == "wordpiece":
        judge = PieceJudge(cs, "##")
    else:
        judge = PieceJudge(cs)
    plan.text_of = judge.text
    plan.notes.extend(c.notes)
    if fam in ("bpe-bytelevel", "whisper") and not any(os.path.exists(os.path.join(c.src, n)) for n in ("vocab.json", "merges.txt")):
        plan.notes.append("the source has tokenizer.json only (no vocab.json / merges.txt), so the output has none either: tools that read "
                          "vocab.json + merges.txt (aic_lora tokenize) cannot load the source, and cannot load the output")
    drop_langs = set()
    if fam == "bpe-bytelevel":
        keep_ids = plan_bpe(c, plan, judge, explicit, False)
    elif fam == "bpe-sentencepiece":
        keep_ids = plan_bpe(c, plan, judge, explicit, True)
    elif fam == "whisper":
        keep_ids, drop_langs = plan_whisper(c, plan, judge, explicit)
    elif fam == "unigram":
        keep_ids = plan_unigram(c, plan, judge, explicit)
    else:
        keep_ids = plan_wordpiece(c, plan, judge, explicit)
    explicit_all = explicit | drop_langs
    tok_of = plan.tok_of
    total_old = len(tok_of)

    # ---- weights: the table(s)
    have_st = os.path.exists(c.st_path)
    header = None
    rows = None
    names = []
    if have_st:
        header, _meta, data_start = read_header(c.st_path)
        rows, names = find_vocab_tensors(header, c.cfg, c.st_path)
    else:
        rows = c.cfg.get("vocab_size") if isinstance(c.cfg.get("vocab_size"), int) else max(tok_of) + 1
    added_ids = {x["id"] for x in added_list(c.tj)} if c.tj is not None else set()
    keep_old = sorted(keep_ids)
    if not keep_old:
        die("nothing would be kept")
    for i in keep_old:
        if i >= rows and i not in added_ids:
            die("token id %d (%r) is outside the embedding table (%d rows): the tokenizer and the checkpoint do not belong together" % (i, tok_of.get(i), rows))
    new_of = {old: new for new, old in enumerate(keep_old)}
    table_rows = [i for i in keep_old if i < rows]           # rows that stay (ids beyond the table, e.g. Gemma's <image_soft_token>, have none)
    beyond = [i for i in keep_old if i >= rows]
    n_rows = len(table_rows)
    if fam == "whisper":
        check_whisper_timestamps(c, plan, new_of)

    # ---- numbers
    unused_ids = {i for i, t in tok_of.items() if t in explicit}
    lang_ids = {i for i, t in tok_of.items() if t in drop_langs}
    by_script, n_dropped = {}, 0
    for i, tok in tok_of.items():
        if i in new_of:
            continue
        n_dropped += 1
        if i in unused_ids:
            key = "unused placeholders"
        elif i in lang_ids:
            key = "whisper language tokens"
        else:
            text = plan.text_of(tok)
            ch = next((ch for ch in text if ord(ch) not in cs), None)
            key = script_of(ord(ch)) if ch is not None else "byte fragments / unreachable"
        by_script[key] = by_script.get(key, 0) + 1
    pad_rows = rows - len([i for i in tok_of if i < rows])    # table rows that no token uses (padding)
    names_desc = {"bpe-bytelevel": "byte-level BPE", "bpe-sentencepiece": "SentencePiece-style BPE (byte fallback)", "unigram": "Unigram",
                  "wordpiece": "WordPiece", "whisper": "Whisper byte-level BPE + special tokens"}[fam]
    print("family: %s (%s tokenizer%s)" % (fam, kind, ", normaliser closure: %s" % "+".join(forms) if forms else ""))
    print("model type: %s tokenizer, %d tokens, %d embedding rows%s" % (kind, total_old, rows, "" if not pad_rows else " (%d rows belong to no token: padding)" % pad_rows))
    print("keeping: %s%s + language-neutral characters%s" % (a.keep, "" if not a.no_emoji else " (no emoji)",
          "" if fam != "whisper" else "; language tokens: %s" % ",".join(plan.extra.get("kept_langs", []) or ["-"])))
    print("tokens kept: %d   dropped: %d   (new table: %d rows instead of %d = %.1f%% of the old one)" %
          (len(keep_old), n_dropped, n_rows, rows, 100.0 * n_rows / rows))
    for k, v in sorted(by_script.items(), key=lambda kv: -kv[1]):
        print("  dropped %-27s %d" % (k, v))
    if beyond:
        print("  note: %d kept token(s) have an id beyond the table (%s); they get new ids %d.. and still have no row, as before" %
              (len(beyond), ", ".join(repr(tok_of.get(i)) for i in beyond[:3]), n_rows))
    for n in plan.notes:
        print("  note:", n)
    est_after = None
    if have_st:
        hlen = data_start - 8
        before = os.path.getsize(c.st_path)
        est_after, tb, ta = estimate_size(header, hlen, names, rows, n_rows)
        print("tables pruned: %s" % ", ".join(names))
        print("estimated model.safetensors: %s -> %s (%d -> %d bytes; token tables %s -> %s)" % (human(before), human(est_after), before, est_after, human(tb), human(ta)))
    else:
        print("no model.safetensors here: the size estimate needs its header")

    if a.corpus:
        bad, total = {}, 0
        try:
            with open(a.corpus, encoding="utf-8", errors="replace") as f:
                while True:
                    chunk = f.read(1 << 20)   # in pieces: a corpus of several GB must not be held in memory
                    if not chunk:
                        break
                    for ch in chunk:
                        if not ch.isspace():
                            total += 1
                            if ord(ch) not in c.base_cs:
                                bad[ch] = bad.get(ch, 0) + 1
        except OSError as e:
            die("--corpus %s: cannot be read (%s)" % (a.corpus, e))
        n_bad = sum(bad.values())
        print("corpus: %d characters, %d (%.2f%%) outside the kept scripts%s" % (total, n_bad, 100.0 * n_bad / max(total, 1),
              "" if not bad else "; most frequent: " + " ".join("%s(%d)" % kv for kv in sorted(bad.items(), key=lambda kv: -kv[1])[:10])))
    stale = [n for n in sorted(os.listdir(c.src)) if n in ("tokenizer.model", "sentencepiece.bpe.model", "spiece.model") or n.endswith(".model")]
    heavy = [n for n in sorted(os.listdir(c.src)) if n in ("pytorch_model.bin", "tf_model.h5", "flax_model.msgpack", "onnx", "original", "coreml") or n.endswith((".gguf", ".onnx"))]
    for n in stale:
        print("  note: %s is a SentencePiece model that would be stale after pruning: not copied (the fast tokenizer.json is used)" % n)
    if a.dry_run:
        print("dry run: nothing written")
        return 0

    # ---- everything is computed before the first file is written, so that an error leaves no half-written folder
    rm = Remap(new_of, tok_of, unused_ids | lang_ids)
    nv = len(keep_old)
    outputs = {}   # file name -> (object, compact)
    if c.tj is not None:
        tj = c.tj
        out = json.loads(json.dumps(tj))
        out["added_tokens"] = sorted(({**t, "id": new_of[t["id"]]} for t in added_list(tj) if t["id"] in new_of), key=lambda t: t["id"])
        for t in added_list(tj):
            if t["id"] not in new_of and t["id"] not in unused_ids and t["id"] not in lang_ids:
                die("internal error: added token %r would be lost" % t["content"])
        model = out["model"]
        if fam in ("bpe-bytelevel", "bpe-sentencepiece", "whisper"):
            vocab = tj["model"]["vocab"]
            model["vocab"] = {t: new_of[i] for t, i in sorted(vocab.items(), key=lambda kv: kv[1]) if i in new_of}
            model["merges"] = [plan.extra["raw_merges"][i] for i in plan.kept_merges]
            if os.path.exists(os.path.join(c.src, "vocab.json")):    # the output has the files the source has: no more, no fewer
                outputs["vocab.json"] = (model["vocab"], True)
            if os.path.exists(os.path.join(c.src, "merges.txt")):
                outputs["merges.txt"] = ("#version: 0.2\n" + "".join("%s %s\n" % plan.extra["pairs"][i] for i in plan.kept_merges), None)
        elif fam == "wordpiece":
            vocab = tj["model"]["vocab"]
            model["vocab"] = {t: new_of[i] for t, i in sorted(vocab.items(), key=lambda kv: kv[1]) if i in new_of}
        else:
            n_list = len(tj["model"]["vocab"])  # added tokens may sit after the list (new ids stay in the same order)
            model["vocab"] = [tj["model"]["vocab"][i] for i in keep_old if i < n_list]
            if model.get("unk_id") is not None:
                model["unk_id"] = rm.one(model["unk_id"], "tokenizer.json model.unk_id")
        out["post_processor"] = remap_post_processor(out.get("post_processor"), rm)
        if isinstance(out.get("padding"), dict) and out["padding"].get("pad_id") is not None:
            out["padding"]["pad_id"] = rm.one(out["padding"]["pad_id"], "padding.pad_id")
        outputs["tokenizer.json"] = (out, True)
    if fam == "wordpiece" and c.vocab_txt:
        lines = read_vocab_txt(c.vocab_txt)
        outputs["vocab.txt"] = ("".join(lines[i] + "\n" for i in keep_old if i < len(lines)), None)
    ad = os.path.join(c.src, "added_tokens.json")
    if os.path.exists(ad):
        old = load(ad)
        if not isinstance(old, dict):
            die("added_tokens.json: expected an object token -> id")
        for t, i in old.items():   # a list / float / negative id would otherwise surface as a TypeError deep in the sort below
            if not isinstance(i, int) or isinstance(i, bool) or i < 0:
                die("added_tokens.json: token %r has the id %r (a non-negative integer is expected)" % (t, i))
        outputs["added_tokens.json"] = ({t: new_of[i] for t, i in sorted(old.items(), key=lambda kv: kv[1]) if i in new_of}, False)
        for t, i in old.items():
            if i not in new_of and i not in unused_ids and i not in lang_ids:
                die("added_tokens.json: %r (id %d) would be dropped" % (t, i))
    outputs["config.json"] = (remap_config(c.cfg, rm, n_rows, True, "config.json"), False)
    if c.gen is not None:
        outputs["generation_config.json"] = (remap_config(c.gen, rm, n_rows, False, "generation_config.json"), False)
    if os.path.exists(os.path.join(c.src, "tokenizer_config.json")):
        cfg = scrub_token_names(json.loads(json.dumps(c.tok_cfg)), explicit_all, "tokenizer_config.json")
        if isinstance(cfg.get("added_tokens_decoder"), dict):
            new_dec = {}
            for k, v in cfg["added_tokens_decoder"].items():
                try:
                    i = int(k)
                except ValueError:
                    die("tokenizer_config.json added_tokens_decoder: key %r is not a token id" % k)
                if i in new_of:
                    new_dec[new_of[i]] = v
                elif i in unused_ids or i in lang_ids:
                    continue
                else:
                    rm.one(i, "tokenizer_config.json added_tokens_decoder")
            cfg["added_tokens_decoder"] = {str(k): new_dec[k] for k in sorted(new_dec)}
        outputs["tokenizer_config.json"] = (cfg, False)
    if os.path.exists(os.path.join(c.src, "special_tokens_map.json")):
        outputs["special_tokens_map.json"] = (scrub_token_names(c.smap, explicit_all, "special_tokens_map.json"), False)
    skip = {"model.safetensors", "prune_report.json", "tokenizer.json", "vocab.json", "merges.txt", "vocab.txt"} | set(outputs)
    copy, not_copied = [], list(stale) + [h for h in heavy]
    for name in sorted(os.listdir(c.src)):  # the other small text files (sentence-transformers pooling config, chat template, licence ...)
        p = os.path.join(c.src, name)
        if name in skip or name in stale or name in heavy:
            continue
        if os.path.isdir(p) and re.match(r"^\d+_", name):   # sentence-transformers modules: 1_Pooling, 2_Normalize
            if sum(os.path.getsize(os.path.join(r, f)) for r, _d, fs in os.walk(p) for f in fs) <= (16 << 20):
                copy.append(name)
            else:
                not_copied.append(name)
        elif os.path.isfile(p) and os.path.getsize(p) <= (1 << 20) and (name.endswith((".json", ".jinja")) or name.upper().startswith(("LICENSE", "NOTICE"))):
            copy.append(name)
        elif os.path.isfile(p) and name.endswith((".txt", ".bin", ".safetensors", ".msgpack", ".h5")) and name not in ("vocab.txt", "merges.txt"):
            not_copied.append(name)

    # ---- write. The files are assembled in a hidden staging folder inside the destination and moved into place only
    # when every one of them is complete: an I/O error (disk full, read-only card, no permission) leaves the destination
    # as it was, not a truncated model.safetensors beside finished tokenizer files.
    for name in list(outputs) + (["model.safetensors"] if have_st else []) + ["prune_report.json"] + [n for n in copy if os.path.isfile(os.path.join(c.src, n))]:
        t = os.path.join(c.dst, name)
        if os.path.isdir(t) and not os.path.islink(t):
            die("cannot write %s: it is a folder" % t)
    created = not os.path.isdir(c.dst)
    stage = None
    pruned = []
    before = after = 0
    try:
        os.makedirs(c.dst, exist_ok=True)
        stage = tempfile.mkdtemp(prefix=STAGE_PREFIX, dir=c.dst)
        for name, (obj, compact) in outputs.items():
            p = os.path.join(stage, name)
            if isinstance(obj, str):
                with open(p, "w", encoding="utf-8", newline="\n") as f:
                    f.write(obj)
            else:
                dump(obj, p, compact=compact is True)
        for name in copy:
            p = os.path.join(c.src, name)
            if os.path.isdir(p):
                shutil.copytree(p, os.path.join(stage, name))
            else:
                shutil.copy2(p, os.path.join(stage, name))
        if have_st:
            staged = os.path.join(stage, "model.safetensors")
            pruned = prune_safetensors(c.st_path, staged, table_rows, rows, set(names))
            before, after = os.path.getsize(c.st_path), os.path.getsize(staged)
        report = {"source": c.src, "family": fam, "kept_groups": a.keep, "emoji": not a.no_emoji, "tokenizer": kind, "old_tokens": total_old, "new_tokens": nv,
                  "old_rows": rows, "new_rows": n_rows, "pruned_tensors": pruned, "bytes_before": before, "bytes_after": after,
                  "dropped_by_script": by_script, "normaliser_closure": forms, "not_copied": sorted(not_copied), "stale_sentencepiece_models": stale,
                  "keep_langs": plan.extra.get("kept_langs"), "drop_unused": bool(a.drop_unused), "beyond_table_old_ids": beyond,
                  "notes": plan.notes, "new_to_old": keep_old}
        dump(report, os.path.join(stage, "prune_report.json"))
        commit_stage(stage, c.dst)
    except BaseException as e:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        if created:
            try:
                os.rmdir(c.dst)
            except OSError:
                pass
        if isinstance(e, OSError):
            name = os.path.abspath(os.fsdecode(e.filename)) if e.filename else ""
            if name.startswith(c.src + os.sep):     # the error names a file of the source: a read problem, not an output problem
                die("cannot read %s: %s. The unfinished output was removed" % (name, e.strerror or e))
            where = os.path.basename(name)
            die("cannot write the output into %s%s: %s. The unfinished output was removed; free some space or pick another destination"
                % (c.dst, " (%s)" % where if where else "", e.strerror or e))
        raise
    if have_st:
        print("wrote %s: model.safetensors %.0f MB -> %.0f MB (tensors pruned: %s)" % (c.dst, before / 1e6, after / 1e6, ", ".join(pruned)))
    else:
        print("wrote %s (no model.safetensors in the source)" % c.dst)
    if not_copied:
        print("not copied (stale or large): %s" % ", ".join(sorted(not_copied)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
