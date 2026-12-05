#!/usr/bin/env python3
"""Builds tests/data/clip_tokenizer: a small CLIP-style BPE tokenizer and the ids Hugging Face gives for >= 2500 strings.

  /opt/aic_ref/bin/python scripts/make_clip_tokenizer_fixture.py [--out tests/data/clip_tokenizer] [--n 2600] [--seed 1]

The vocabulary has the layout of openai/clip-vit-*: 256 byte symbols, the same 256 with the "</w>" end-of-word suffix, the
learned merges, then <|startoftext|> and <|endoftext|> as the last two ids (so the EOS id is the largest, which the legacy
"argmax of the ids" pooling of CLIPTextModel relies on). The merges are learned (plain BPE, below) from a synthetic multilingual
corpus, because huggingface.co is not reachable here: the real 49408-token vocabulary is NOT part of the check.

Files written:
  vocab.json merges.txt     what every CLIP repository on the hub has
  tokenizer.json            in the shape of the hub's file (RobertaProcessing, ByteLevel use_regex false, added tokens "normalized": true)
  cases.json                [{"text", "ids" (no special tokens), "model" (with them, truncated to 16)}] from transformers' CLIPTokenizer
                            loaded from the folder above, cross-checked against the Rust tokenizer built straight from tokenizer.json
  cases_raw.json            the same strings through the folder WITHOUT tokenizer.json (the special tokens then match before normalisation)
  unk/                      a vocabulary with holes (no "x</w>", no "q", no "é" bytes ...) to exercise the unk path
"""
import collections, json, os, random, sys, unicodedata

from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers
from transformers import CLIPTokenizer

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SPLIT = r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


B2U = bytes_to_unicode()


# ---- a synthetic multilingual corpus and a plain BPE trainer ------------------------------------------------------------------
EN = ("the of and to in is you that it he was for on are as with his they at be this have from or one had by word but not what all were we when "
      "your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time "
      "has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may "
      "part photo cat dog bird car house tree sky sea mountain river city street food coffee cake pizza bread apple banana flower garden window door table "
      "chair book phone computer music guitar piano dancing running swimming smiling happy sad small large red blue green yellow black white brown old new "
      "beautiful picture portrait landscape sunset beach forest snow winter summer morning night family friends children woman man boy girl").split()
AR = "مرحبا بالعالم كيف حالك اليوم كتاب المدرسة الله الرياض ذكاء اصطناعي تطبيق الهاتف جميل صورة قطة كلب شجرة بحر سماء".split()
CJK = list("你好世界日本語猫犬山川空海花木火水金土") + ["こんにちは", "ありがとう", "한국어", "사진", "고양이"]
EMOJI = ["😀", "😂", "❤️", "🐱", "🐶", "🌅", "🏔️", "👍🏽", "🇸🇦", "🧑‍🚀", "🍕", "☕"]
PUNCT = [".", ",", "!", "?", "'s", "'t", "'re", "'ll", "-", "(", ")", "...", "?!", "#", "@", "/", ":", ";", "\"", "%", "$", "&"]


def corpus(rnd, n_lines):
    lines = []
    for _ in range(n_lines):
        parts = []
        for _ in range(rnd.randint(2, 12)):
            r = rnd.random()
            if r < 0.72:
                w = rnd.choice(EN[: rnd.choice([40, 80, 200])])
            elif r < 0.80:
                w = rnd.choice(AR)
            elif r < 0.85:
                w = rnd.choice(CJK)
            elif r < 0.88:
                w = rnd.choice(EMOJI)
            elif r < 0.93:
                w = str(rnd.randint(0, 2030))
            else:
                w = rnd.choice(PUNCT)
            if rnd.random() < 0.12:
                w = w.capitalize()
            parts.append(w)
        lines.append(" ".join(parts))
    return lines


def pretokenize_words(lines):
    norm = normalizers.Sequence([normalizers.NFC(), normalizers.Replace(Regex(r"\s+"), " "), normalizers.Lowercase()])
    pre = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(SPLIT), behavior="removed", invert=True), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    counts = collections.Counter()
    for l in lines:
        for w, _ in pre.pre_tokenize_str(norm.normalize_str(l)):
            counts[w] += 1
    return counts


def train_bpe(word_counts, n_merges):
    """Plain BPE over symbol tuples; the last symbol of every word carries the "</w>" suffix."""
    words = {tuple(list(w[:-1]) + [w[-1] + "</w>"]): c for w, c in word_counts.items()}
    merges = []
    for _ in range(n_merges):
        pairs = collections.Counter()
        for sy, c in words.items():
            for a, b in zip(sy, sy[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        merges.append(best)
        nw = {}
        for sy, c in words.items():
            out, i = [], 0
            while i < len(sy):
                if i + 1 < len(sy) and (sy[i], sy[i + 1]) == best:
                    out.append(sy[i] + sy[i + 1])
                    i += 2
                else:
                    out.append(sy[i])
                    i += 1
            nw[tuple(out)] = nw.get(tuple(out), 0) + c
        words = nw
    return merges


def build_vocab(merges, drop=()):
    vocab = {}
    base = list(B2U.values())
    for ch in base:
        if ch not in drop:
            vocab[ch] = len(vocab)
    for ch in base:
        if ch + "</w>" not in drop:
            vocab[ch + "</w>"] = len(vocab)
    for a, b in merges:
        if a in vocab and b in vocab:
            vocab[a + b] = len(vocab)
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    return vocab


SPLIT_NO_SPECIALS = r"""'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""


def variant(tj, split_specials, use_regex, normalized):
    """The tokenizer.json in another of the shapes that exist: Split with / without the two literal special tokens, ByteLevel
    use_regex true / false, special tokens normalized / not (CLIPTokenizer of transformers 5 builds split_specials, use_regex, not normalized)."""
    import copy
    v = copy.deepcopy(tj)
    v["added_tokens"] = [dict(t, normalized=normalized) for t in v["added_tokens"]]
    for p in v["pre_tokenizer"]["pretokenizers"]:
        if p["type"] == "ByteLevel":
            p["use_regex"] = use_regex
        if p["type"] == "Split":
            p["pattern"] = {"Regex": SPLIT if split_specials else SPLIT_NO_SPECIALS}
    return v


VARIANTS = {  # name -> (split_specials, use_regex, normalized); tests/test_clip_tokenizer.cpp builds the same ones by editing the text
    "v5_default": (True, True, False),
    "v5_normalized": (True, True, True),
    "specials_no_regex": (True, False, True),
    "no_specials_no_regex": (False, False, True),
    "no_specials_raw": (False, True, False),
}


def write_dir(path, vocab, merges, hub_json=True, extra_json=None):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, separators=(",", ":"))
    kept = [(a, b) for a, b in merges if a in vocab and b in vocab and a + b in vocab]
    with open(os.path.join(path, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n" + "".join("%s %s\n" % m for m in kept))
    tok = CLIPTokenizer(vocab=vocab, merges=kept)
    tj = json.loads(tok.backend_tokenizer.to_str())
    if hub_json:  # the shape of the file on the hub (written by the converter of transformers 4: no <|...|> alternatives in the Split)
        tj = variant(tj, split_specials=False, use_regex=True, normalized=True)
    if extra_json:
        extra_json(tj)
    with open(os.path.join(path, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False, separators=(",", ":"))
    return kept


# ---- the test strings --------------------------------------------------------------------------------------------------------
POOLS = {
    "en": ["the", "cat", "A", "photo", "of", "a", "DOG", "Beach", "sunset", "COFFEE", "iPhone", "NASA", "e-mail", "x2", "I", "Don't", "we'll", "THEY'RE", "it's", "'Tis", "rock'n'roll", "o'clock"],
    "contr": ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'RE", "''s", "'''", "s'", "'", "’s", "‘s", "'x", "can't", "ain't", "y'all", "ma'am"],
    "digits": ["0", "7", "42", "2024", "3.14", "1,000", "٣", "١٢٣", "²", "½", "①", "Ⅷ", "１２３", "x1y2"],
    "punct": [".", ",", "!", "?!", "...", "…", "-", "—", "(", ")", "[]", "{}", "<>", "<|", "|>", "<|startoftext", "|endoftext|>", "/", "\\", "@", "#", "$", "%", "&", "*", "+", "=", "~", "`", "_", "«»", "“”", "¿¡", "。", "、", "！", "？"],
    "special": ["<|startoftext|>", "<|endoftext|>", "<|STARTOFTEXT|>", "<|EndOfText|>", "<|startoftext|><|endoftext|>", "<|startoftext|>x", "x<|endoftext|>", "a<|endoftext|>b", "<|startoftext", "|startoftext|>", "<|start of text|>", "<|endoftext|><|endoftext|>", "!<|startoftext|>", "<|startoftext|>!", "<<|startoftext|>>"],
    "space": [" ", "  ", "   ", "\t", "\n", "\r\n", "\r", "\x0b", "\x0c", " ", " ", " ", "　", "\u0085", " ", " ", " ", " ", " ", "​", "‌", "﻿", "᠎", "\u001c", "\u001f"],
    "ar": ["مرحبا", "بالعالم", "السَّلامُ", "عَلَيْكُمْ", "ﻣﺮﺣﺒﺎ", "ﷲ", "ـــ", "؟", "،", "لا", "ٱلْعَرَبِيَّة", "١٢٣٤", "۱۲۳"],
    "cjk": ["你好", "世界", "日本語", "ひらがな", "カタカナ", "ｶﾀｶﾅ", "한국어", "ᄒ", "ᅡ", "ᆫ", "한", "각", "「", "」", "々", "ー", "漢字"],
    "indic": ["नमस्ते", "क्षत्रिय", "क़", "ऩ", "ক্ষ", "க்ஷ", "ก", "ไทย", "ັ", "བོད་", "ᠠᠨ"],
    "emoji": ["😀", "👨‍👩‍👧‍👦", "👩‍💻", "🇸🇦", "🇺🇸", "👍🏽", "1️⃣", "#️⃣", "❤️", "❤", "🏳️‍🌈", "🧑🏻‍🤝‍🧑🏿", "☺️", "✌🏻", "🧑‍🚀", "👁️‍🗨️", "\U0001F3FB", "🐱", "🍕"],
    "case": ["İstanbul", "İ", "I", "ı", "Σ", "ΑΣ", "ΣΑΣ", "ς", "ß", "ẞ", "ǅ", "Ǆ", "ǈ", "ŉ", "ǰ", "ﬁ", "ﬃ", "Å", "K", "Ω", "Ⓐ", "ⓐ", "Ꭰ", "Ა", "Ꙁ", "ᲀ", "Ǻ", "ꟻ"],
    "nfd": ["é", "ñ", "ü", "Å", "ệ", "ǭ", "ḯ", "ç", "ọ̈", "́", "̈", "⃝", "͡", "ẹ́", "ạ́", "각", "한", "ᄀ", "क़", "Ω", "Å", "יִ", "̈́", "ཱི", "ẛ̣"],
    "compat": ["℃", "№", "™", "㎏", "㌔", "㈱", "㍿", "ℌ", "ℍ", "…", "ⅷ", "ℵ", "ｱ", "ﾊﾟ", "Ａ", "ａ", "ﬆ", "ĳ"],
    "other": ["Привет", "Γειά", "ᚠᚢᚦ", "ሰላም", "ꙮ", "𒀀", "𝔘", "𝕏", "￿", "�", "\U000e0041", "ⴰⵣ", "ᱚ", "ꯍ", "Ᲊᲊ", "꟎", "\U00010d40", "\U00016d40", "\U0001e5d0", "\x00", "\x01", "\x7f", "\x80", "\x9f", "؀", "۝", "퟿"],
}
WEIGHTS = {"en": 12, "contr": 4, "digits": 3, "punct": 5, "special": 1.5, "space": 6, "ar": 3, "cjk": 2, "indic": 1, "emoji": 2, "case": 3, "nfd": 3, "compat": 1.5, "other": 2}


def assigned_code_points(rnd, n):
    out = []
    while len(out) < n:
        cp = rnd.choice((rnd.randrange(0x20, 0x3400), rnd.randrange(0x0300, 0x0370), rnd.randrange(0x0600, 0x0700), rnd.randrange(0x0900, 0x0e80), rnd.randrange(0x2000, 0x2600),
                         rnd.randrange(0xf900, 0x10000), rnd.randrange(0x10000, 0x2fa20), rnd.randrange(0x1f000, 0x1fb00), rnd.randrange(0xe0000, 0xe0200), rnd.randrange(0x1100, 0x1200),
                         rnd.randrange(0xa000, 0xd7a4), rnd.randrange(0x3000, 0x3100), rnd.randrange(0xff00, 0x10000), rnd.randrange(0x1c80, 0x1c90), rnd.randrange(0xa7c0, 0xa7e0)))
        if 0xD800 <= cp < 0xE000:
            continue
        out.append(chr(cp))  # unassigned (for Python) code points are kept on purpose: Rust's Unicode tables are newer
    return out


def gen_strings(n, seed):
    rnd = random.Random(seed)
    names = list(POOLS)
    weights = [WEIGHTS[k] for k in names]
    rand_cps = assigned_code_points(rnd, 6000)
    out = []
    for _ in range(n):
        kind = rnd.random()
        if kind < 0.10:
            parts = [rnd.choice(rand_cps) for _ in range(rnd.randint(1, 14))]
        elif kind < 0.18:
            parts = [rnd.choice(rand_cps + ["a", "ب", "क", "😀", " ", "e"])] + [rnd.choice(POOLS["nfd"] + POOLS["space"] + [rnd.choice(rand_cps)]) for _ in range(rnd.randint(1, 8))]
        elif kind < 0.30:  # a caption like the ones a user types
            words = rnd.choices(EN, k=rnd.randint(2, 14))
            parts = []
            for w in words:
                parts.append(rnd.choice([w, w.capitalize(), w.upper(), w]))
                parts.append(rnd.choice([" ", " ", " ", "  ", ", ", ". ", "! ", "\n", " - "]))
            if rnd.random() < 0.3:
                parts.append(str(rnd.randint(1, 9999)))
        else:
            parts = []
            for _ in range(rnd.randint(1, 12)):
                parts.append(rnd.choice(POOLS[rnd.choices(names, weights)[0]]))
                if rnd.random() < 0.5:
                    parts.append(rnd.choice([" ", " ", "  ", "\t", ""]))
        s = "".join(parts)
        if rnd.random() < 0.12:
            s = unicodedata.normalize(rnd.choice(["NFC", "NFD", "NFKC", "NFKD"]), s)
        out.append(s)
    out += ["", " ", "  ", "　", "​", "a", "A", "I'm", "<|startoftext|>", "<|endoftext|>", " <|endoftext|> ", "hello world", "Hello, World!", "a photo of a cat", "a photo of a dog."]
    out += ["a" * 3000, "ب" * 1500, " ".join(["word"] * 700), "😀" * 600, "é" * 800, "e" + "́" * 800, "1" * 500, "!" * 2000, "the cat " * 300]
    out += ["<|startoftext|>" * 40, "a<|endoftext|>" * 40, "the " * 100 + "<|endoftext|>" + " the" * 100]
    return out


def encode_all(tok, texts):
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def main():
    args = sys.argv[1:]
    out = os.path.join(ROOT, "tests", "data", "clip_tokenizer")
    n, seed = 2600, 1
    if "--out" in args:
        out = args[args.index("--out") + 1]
    if "--n" in args:
        n = int(args[args.index("--n") + 1])
    if "--seed" in args:
        seed = int(args[args.index("--seed") + 1])
    rnd = random.Random(seed)
    counts = pretokenize_words(corpus(rnd, 6000))
    merges = train_bpe(counts, 700)
    vocab = build_vocab(merges)
    kept = write_dir(out, vocab, merges, hub_json=True)
    print("vocab %d, merges %d" % (len(vocab), len(kept)))

    texts = gen_strings(n, seed + 100)
    tok = CLIPTokenizer.from_pretrained(out)  # transformers' class, loaded from the folder with tokenizer.json
    ref = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))  # the Rust tokenizer, straight from the file
    ref.no_truncation()
    ids = encode_all(tok, texts)
    ids_rust = [ref.encode(t, add_special_tokens=False).ids for t in texts]
    diff = sum(1 for a, b in zip(ids, ids_rust) if a != b)
    print("transformers vs rust tokenizer.json: %d of %d strings differ" % (diff, len(texts)))
    model_ids = [tok(t, truncation=True, max_length=16)["input_ids"] for t in texts]
    cases = [{"text": t, "ids": a, "model": m} for t, a, m in zip(texts, ids, model_ids)]
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, separators=(",", ":"))
    # decode behaviour of the same tokenizer on a subset (skip_special_tokens both ways)
    dec = [{"ids": a[:24], "text": tok.decode(a[:24], skip_special_tokens=False), "text_skip": tok.decode(a[:24] + [vocab["<|endoftext|>"]], skip_special_tokens=True)} for a in ids[:400]]
    with open(os.path.join(out, "decode_cases.json"), "w", encoding="utf-8") as f:
        json.dump(dec, f, ensure_ascii=False, separators=(",", ":"))

    # the same folder without tokenizer.json: transformers builds the tokenizer itself and its special tokens are "normalized": false
    import tempfile, shutil
    with tempfile.TemporaryDirectory() as d:
        for fn in ("vocab.json", "merges.txt"):
            shutil.copy(os.path.join(out, fn), d)
        tok_raw = CLIPTokenizer.from_pretrained(d)
        ids_raw = encode_all(tok_raw, texts)
    diff_raw = [i for i, (a, b) in enumerate(zip(ids, ids_raw)) if a != b]
    print("without tokenizer.json the ids of %d strings differ (the special-token spellings)" % len(diff_raw))
    cases_raw = [{"text": texts[i], "ids": ids_raw[i]} for i in diff_raw]
    with open(os.path.join(out, "cases_raw.json"), "w", encoding="utf-8") as f:
        json.dump(cases_raw, f, ensure_ascii=False, separators=(",", ":"))
    # the other shapes of tokenizer.json (see VARIANTS): ids from the Rust tokenizer built from that exact text, for the strings where
    # a variant differs from the main file plus a fixed sample of the others
    tj_main = json.load(open(os.path.join(out, "tokenizer.json"), encoding="utf-8"))
    sample = list(range(0, len(texts), 25))
    variants = {}
    for name, (ss, ur, nm) in VARIANTS.items():
        vt = Tokenizer.from_str(json.dumps(variant(tj_main, ss, ur, nm), ensure_ascii=False))
        vt.no_truncation()
        vids = [vt.encode(t, add_special_tokens=False).ids for t in texts]
        pick = sorted(set(i for i, (a, b) in enumerate(zip(ids, vids)) if a != b) | set(sample))
        variants[name] = {"cases": [{"text": texts[i], "ids": vids[i]} for i in pick], "differ_from_main": sum(1 for a, b in zip(ids, vids) if a != b)}
        if name == "v5_default":
            assert vids == ids_raw, "the v5 default shape must equal CLIPTokenizer(vocab, merges) without a tokenizer.json"
        print("variant %-22s differs from the main file on %d strings" % (name, variants[name]["differ_from_main"]))
    with open(os.path.join(out, "variants.json"), "w", encoding="utf-8") as f:
        json.dump(variants, f, ensure_ascii=False, separators=(",", ":"))

    # a vocabulary with holes: no end-of-word variant of some letters, no byte symbols for some bytes
    drop = {"x</w>", "q</w>", "q", B2U[0xC3], B2U[0xE4], "Ġ</w>", "z"}
    vocab2 = build_vocab(merges, drop=drop)
    udir = os.path.join(out, "unk")
    kept2 = write_dir(udir, vocab2, merges, hub_json=True)
    tok2 = CLIPTokenizer.from_pretrained(udir)
    ref2 = Tokenizer.from_file(os.path.join(udir, "tokenizer.json"))
    ref2.no_truncation()
    texts2 = [t for t in texts[:900]] + ["xxx x q qq z zz éé ä ä x x", "box fox quiz", "漢字 and é"]
    ids2 = encode_all(tok2, texts2)
    diff2 = sum(1 for t, a in zip(texts2, ids2) if a != ref2.encode(t, add_special_tokens=False).ids)
    print("unk fixture: vocab %d, transformers vs rust differ on %d strings" % (len(vocab2), diff2))
    with open(os.path.join(udir, "cases.json"), "w", encoding="utf-8") as f:
        json.dump([{"text": t, "ids": a} for t, a in zip(texts2, ids2)], f, ensure_ascii=False, separators=(",", ":"))
    for fn in ("tokenizer.json",):  # the unk folder is only used through vocab.json + merges.txt AND through tokenizer.json
        pass
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    print("written %s (%.0f KB)" % (out, total / 1024))


if __name__ == "__main__":
    main()
