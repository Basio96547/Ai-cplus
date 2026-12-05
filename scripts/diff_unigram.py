#!/usr/bin/env python3
"""Differential test of io/unigram.cpp (aic_lora tokenize) against Hugging Face `tokenizers` on generated strings.

  python3 scripts/diff_unigram.py [MODEL_DIR] [--n 5000] [--seed 1] [--variants]

MODEL_DIR holds a Unigram tokenizer.json (default tests/data/unigram_tiny). Strings are random mixes of: Arabic with and
without tashkeel, Arabic-Indic digits, presentation forms, full-width forms, ligatures, NFKC compatibility characters, every
kind of space / zero-width / control character, emoji sequences (ZWJ families, flags, skin tones, keycaps), CJK, Hangul jamo,
Indic conjuncts, accented Latin in NFC and NFD, runs of combining marks, added tokens, and uniformly random assigned code
points (so the charsmap and the grapheme segmentation see characters nobody thought of). Both encode(add_special_tokens=False)
and encode_for_model (truncation max_length 16 and 5) are compared.
--vocab-text adds strings concatenated from the model's own pieces (automatic for a big model).
--stress adds tiny models with 17-digit float32 scores that tie in decimal arithmetic (Viterbi tie-breaking, number parsing).
--variants repeats the comparison with the same model after rewriting its tokenizer.json in the other shapes the loader must
accept: a bare Precompiled normalizer, prepend_scheme first/never, the old add_prefix_space key, split=false, a pretty-printed file.
Exit code 0 only when there is no mismatch at all.
"""
import copy, json, os, random, subprocess, sys, tempfile, unicodedata

from tokenizers import Tokenizer

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def find_aic():
    for c in (os.environ.get("AIC_LORA"), os.path.join(os.environ.get("TMPDIR", "/tmp"), "aicplus-build", "aic_lora"), os.path.join(ROOT, "build", "aic_lora")):
        if c and os.path.exists(c):
            return c
    sys.exit("aic_lora is not built: run `sh scripts/aic.sh power` first (or set AIC_LORA=/path/to/aic_lora)")


# ---- string generator ----------------------------------------------------------------------------------------------------------------
POOLS = {
    "ar": ["مرحبا", "بالعالم", "كيف", "حالك", "اليوم", "كتاب", "المدرسة", "الله", "الرياض", "ذكاء", "اصطناعي", "تطبيق", "الهاتف", "جميل", "؟", "،", "؛", "ـ", "لا", "لأ"],
    "ar_tashkeel": ["السَّلامُ", "عَلَيْكُمْ", "كَتَبَ", "اللَّهِ", "مُحَمَّدٌ", "ً", "ٌ", "ٍ", "َ", "ُ", "ِ", "ّ", "ْ", "ٰ", "ٱ", "ـــ", "ٓ", "ٔ", "ٕ"],
    "ar_digits": ["٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩", "۰", "۱", "۲", "۹", "٫", "٬", "٪", "٢٠٢٤", "١٢٣٤٥"],
    "ar_forms": ["ﻣﺮﺣﺒﺎ", "ﻻ", "ﷲ", "ﷺ", "﷽", "ﺍﻟﻌﺮﺑﻴﺔ", "ﭘ", "ﹰ", "ﻷ", "ﻸ", "ﺂ", "ﻛ", "ﻜ"],
    "en": ["hello", "world", "the", "model", "phone", "training", "Café", "naïve", "123", "3.14", "A.I.", "e-mail", "don't", "x2", "NASA", "ID", "OK", "a", "I"],
    "fullwidth": ["ＡＢＣ", "１２３", "ｈｅｌｌｏ", "！", "？", "（", "）", "～", "＄", "ｱｲｳ", "ﾊﾟ", "　"],
    "ligatures": ["ﬁ", "ﬂ", "ﬃ", "ﬆ", "ĳ", "Ǆ", "ǅ", "ŉ", "ǰ", "œ", "Æ", "ß", "ﬓ"],
    "compat": ["℃", "№", "™", "①", "⑴", "ⓐ", "²", "³", "½", "㎏", "㌔", "㈱", "㍿", "⁰", "₁", "ℌ", "ℍ", "‥", "…", "ⅷ", "Ⅻ", "∕", "ℵ", "㏠", "︰", "ʰ", "ℒ", "ⅅ", "ⅆ"],
    "space": [" ", "  ", "   ", "\t", "\n", "\r\n", "\r", " ", " ", " ", " ", "　", " ", " ", "\x0b", "\x0c", "\u0085", " ", " ", "᠎"],
    "zw": ["​", "‌", "‍", "﻿", "⁠", "­", "‎", "‏", "‪", "‫", "‬", "‭", "‮", "⁦", "⁩", "؜", "️", "︎", "͏"],
    "ctrl": ["\x00", "\x01", "\x07", "\x08", "\x1b", "\x7f", "\x80", "\x9f", "؀", "؁", "۝", "܏", "￹", "￺", "￻"],
    "emoji": ["😀", "😃", "👨‍👩‍👧‍👦", "👩‍💻", "🇸🇦", "🇺🇸", "🇬🇧", "🇸", "👍🏽", "👍🏿", "1️⃣", "#️⃣", "❤️", "❤", "🏳️‍🌈", "🧑🏻‍🤝‍🧑🏿", "🤦🏼‍♂️", "©️", "™️", "☺️", "✌🏻", "😀‍", "🇦🇧🇨🇩🇪", "\U0001F3FB", "🧑‍🚀", "👁️‍🗨️"],
    "cjk": ["你好", "世界", "日本語", "ひらがな", "カタカナ", "한국어", "안녕", "ᄒ", "ᅡ", "ᆫ", "가", "각", "漢字", "「", "」", "。", "、", "々", "ー", "ｶﾞ"],
    "indic": ["नमस्ते", "क्षत्रिय", "श्रीमान", "क्‍ष", "क्‌ष", "ज्ञ", "क़", "ऩ", "कि", "र्क", "ক্ষ", "க்ஷ", "ക്ഷ", "ಕ್ಷ", "ఠ్ఠ", "ਕ੍ਸ", "ક્ષ", "ଫ୍ସ", "ස්‍රී", "ក្ខ", "က္က", "ᬓ᭄ᬓ", "𑀓𑁆𑀓", "ं", "ः", "ँ", "़", "्", "ा", "ि"],
    "other": ["Привет", "Γειά", "ᚠᚢᚦ", "ሰላም", "ꙮ", "𒀀", "𝔘", "𝕏", "", "￿", "�", "\U000e0041", "ⴰⵣ", "ᱚ", "ꯍ", "ก", "ไทย", "ั", "้", "ອ", "བོད་", "ཀྵ", "ᠠᠨ", "ꦲꦏ꧀ꦱꦫ"],
    "latin_nfc": ["é", "ñ", "ü", "Å", "ệ", "ǭ", "ḯ", "ç", "ø", "ł", "ı", "İ", "ǆ", "ȧ", "ọ̈"],
    "latin_nfd": ["é", "ñ", "ü", "Å", "ệ", "ệ", "ḯ", "ǭ", "ç", "Å", "aͅ", "́", "̈", "⃝", "͡"],
    "punct": [".", ",", "!", "?", "(", ")", "-", "—", "«", "»", "\"", "'", "/", "%", "$", "#", "&", "*", "+", "=", "<", ">", "[", "]", "{", "}", "|", "\\", "_", "~", "`", "@", ":", ";"],
    "added": ["<mask>", "<s>", "</s>", "<pad>", "<unk>", "<mask", "<S>"],
    "digits": ["0", "1", "5", "9", "42", "1234567890", "3.14"],
}
WEIGHTS = {"ar": 7, "ar_tashkeel": 2, "ar_digits": 2, "ar_forms": 1, "en": 7, "fullwidth": 2, "ligatures": 1, "compat": 2, "space": 5, "zw": 1.5, "ctrl": 0.6, "emoji": 2, "cjk": 1.5,
           "indic": 1.5, "other": 1.5, "latin_nfc": 2, "latin_nfd": 2, "punct": 4, "added": 0.4, "digits": 2}


def assigned_code_points(rnd, n):
    """n uniformly random assigned code points (no surrogates / unassigned), biased to marks, formats and symbols."""
    out = []
    while len(out) < n:
        cp = rnd.choice((rnd.randrange(0x20, 0x3400), rnd.randrange(0x0300, 0x0370), rnd.randrange(0x0600, 0x0700), rnd.randrange(0x0900, 0x0e80), rnd.randrange(0x2000, 0x2600),
                         rnd.randrange(0xf900, 0x10000), rnd.randrange(0x10000, 0x2fa20), rnd.randrange(0x1f000, 0x1fb00), rnd.randrange(0xe0000, 0xe0200), rnd.randrange(0x1100, 0x1200),
                         rnd.randrange(0xa000, 0xd7a4), rnd.randrange(0x3000, 0x3100), rnd.randrange(0xff00, 0x10000)))
        if 0xD800 <= cp < 0xE000 or unicodedata.category(chr(cp)) == "Cn":
            continue
        out.append(chr(cp))
    return out


def vocab_strings(model_dir, n, seed):
    """Strings made of the model's own pieces (U+2581 shown as a space) with a few random edits: lots of overlapping candidates for
    the Viterbi search, which random text rarely produces against a big vocabulary (the synthetic 250k model, a real one)."""
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        pieces = [p for p, _ in json.load(f)["model"]["vocab"][4:-1] if p]
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        parts = [rnd.choice(pieces).replace("\u2581", " ") for _ in range(rnd.randint(1, 8))]
        if rnd.random() < 0.3:
            parts.insert(rnd.randrange(len(parts) + 1), rnd.choice([" ", "  ", "\u00e9", "e\u0301", "\n", "\ufb01", "1", "<mask>", "\u200b"]))
        out.append("".join(parts))
    return out


def gen_strings(n, seed):
    rnd = random.Random(seed)
    names = list(POOLS)
    weights = [WEIGHTS[k] for k in names]
    rand_cps = assigned_code_points(rnd, 6000)
    out = []
    for i in range(n):
        kind = rnd.random()
        if kind < 0.12:  # uniformly random code points: the charsmap and the segmenter see everything
            parts = [rnd.choice(rand_cps) for _ in range(rnd.randint(1, 14))]
        elif kind < 0.22:  # a base character followed by many marks / joiners
            parts = [rnd.choice(rand_cps + ["a", "ب", "क", "😀", " ", "e"])] + [rnd.choice(POOLS["latin_nfd"] + POOLS["ar_tashkeel"] + POOLS["zw"] + [rnd.choice(rand_cps)]) for _ in range(rnd.randint(1, 8))]
        else:
            parts = []
            for _ in range(rnd.randint(1, 12)):
                pool = POOLS[rnd.choices(names, weights)[0]]
                parts.append(rnd.choice(pool))
                if rnd.random() < 0.5:
                    parts.append(" ")
        s = "".join(parts)
        if rnd.random() < 0.15:  # unicode normalisation forms of the same text
            s = unicodedata.normalize(rnd.choice(["NFC", "NFD", "NFKC", "NFKD"]), s)
        out.append(s)
    # a few very long ones (must not be quadratic) and corner cases
    out += ["", " ", "  ", "　", "​", "<mask>", " <mask> ", "a" * 50000, "ب" * 30000, " ".join(["word"] * 8000), "😀" * 5000, "á" * 5000, "e" + "́" * 20000]
    out += [rnd.choice(POOLS["ar"] + POOLS["en"]) + " " + "".join(rnd.choice(rand_cps) for _ in range(20000)) for _ in range(2)]
    return out


# ---- running ----------------------------------------------------------------------------------------------------------------------------
def ours(aic, model_dir, texts, extra=()):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
        path = f.name
    try:
        r = subprocess.run([aic, "tokenize", "--model", model_dir, "--text", path, *extra], capture_output=True, text=True, encoding="utf-8")
    finally:
        os.unlink(path)
    if r.returncode != 0:
        sys.exit("aic_lora failed: " + r.stderr[-2000:])
    lines = r.stdout.split("\n")
    if len(lines) < len(texts) + 1:
        sys.exit("aic_lora printed %d lines for %d strings" % (len(lines) - 1, len(texts)))
    return [[int(x) for x in ln.split()] for ln in lines[-len(texts) - 1:-1]]


def compare(aic, model_dir, texts, label, quiet=False, for_model=True):
    ref = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    ref.no_truncation()
    bad = 0

    def report(kind, t, mine, theirs):
        nonlocal bad
        bad += 1
        if bad <= 10:
            print("MISMATCH [%s] %s %s\n  ours %s\n  hf   %s" % (label, kind, ascii(t[:80]), mine[:30], theirs[:30]))

    exp = [ref.encode(t, add_special_tokens=False).ids for t in texts]
    got = ours(aic, model_dir, texts)
    for t, a, b in zip(texts, got, exp):
        if a != b:
            report("encode", t, a, b)
    for max_len in ((16, 5) if for_model else ()):
        ref.enable_truncation(max_len)
        exp = [ref.encode(t).ids for t in texts]
        got = ours(aic, model_dir, texts, ("--for-model", str(max_len)))
        for t, a, b in zip(texts, got, exp):
            if a != b:
                report("for_model_%d" % max_len, t, a, b)
    if not quiet:
        print("%-28s %6d strings x %d comparison%s: %s" % (label, len(texts), 1 + 2 * for_model, "s" if for_model else "", "all identical" if not bad else "%d MISMATCHES" % bad))
    return bad


def wide_vocab(tj, texts):
    """The same model plus a one-character piece for every character the Hugging Face normaliser outputs on `texts`, so that
    ids reveal the normalised text itself instead of collapsing every unknown character into <unk>."""
    ref = Tokenizer.from_str(json.dumps(tj, ensure_ascii=False))
    have = {p for p, _ in tj["model"]["vocab"]}
    chars = sorted({c for t in texts for c in ref.normalizer.normalize_str(t)} - {" "})
    v = copy.deepcopy(tj)
    rnd = random.Random(5)
    mask = v["model"]["vocab"].pop()  # keep <mask> last, like the real files
    for c in chars:
        for piece in (c, "\u2581" + c):
            if piece not in have:
                v["model"]["vocab"].append([piece, -8.0 - 6 * rnd.random()])
    v["model"]["vocab"].append(mask)
    for t in v["added_tokens"]:
        if t["content"] == "<mask>":
            t["id"] = len(v["model"]["vocab"]) - 1
    return v


def stress_model(seed, byte_fallback=False, fuse_chars="abcd"):
    """A tiny model over the alphabet abcd whose scores are float32 values with 17-digit decimal forms (like the real files'),
    arranged so that many segmentations tie in exact decimal arithmetic but not in doubles: the Viterbi tie-breaking and the
    way JSON numbers become doubles (serde_json's fast path is not always correctly rounded) both change the ids."""
    import itertools, struct
    rnd = random.Random(seed)
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]
    pieces = set()
    for n in (1, 2, 3, 4):
        for tup in itertools.product(fuse_chars, repeat=n):
            if n == 1 or rnd.random() < 0.55:
                pieces.add("".join(tup))
    pieces |= {"\u2581" + c for c in fuse_chars} | {"\u2581" + "".join(t) for t in itertools.product(fuse_chars, repeat=2) if rnd.random() < 0.4}
    unit = {c: f32(-round(rnd.uniform(0.2, 7.0) * 10) / 10) for c in fuse_chars}
    for p in sorted(pieces, key=lambda x: (len(x), x)):
        chars = p.lstrip("\u2581")
        if seed % 2 == 0 or len(chars) == 1:
            score = unit[chars[0]] if len(chars) == 1 else f32(-round(rnd.uniform(0.2, 7.0) * 10) / 10)
        else:  # exactly the double sum of its characters: ties with the split path unless a score is parsed 1 ulp off
            score = 0.0
            for c in chars:
                score += unit[c]
        vocab.append([p, score])
    if byte_fallback:
        vocab += [["<0x%02X>" % b, f32(-12.0 - b * 1e-3)] for b in range(256)]
    return {"version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [{"id": i, "content": c, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True} for i, c in enumerate(["<s>", "<pad>", "</s>", "<unk>"])],
            "normalizer": None, "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
            "post_processor": {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
                               "pair": [], "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}},
            "decoder": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "always", "split": True},
            "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": byte_fallback}}


def weird_model(seed):
    """Vocabulary oddities: duplicated pieces (HF keeps the last id), empty pieces, pieces with spaces / U+2581 in the middle,
    multi-byte and astral characters, unk_id not at 3, a 17-digit and an exponent-form score."""
    rnd = random.Random(seed)
    alpha = ["a", "b", "\u00e9", "\u2581", " ", "\U0001F600", "\u0301", "\u4e2d", "x"]
    unk = rnd.choice([0, 3, 5])
    vocab = []
    for i in range(40):
        piece = "".join(rnd.choice(alpha) for _ in range(rnd.randint(0, 4)))
        vocab.append([piece, float(round(-rnd.uniform(0.1, 9), rnd.choice([1, 2, 15])))])
    vocab[rnd.randrange(40)][1] = -1.2345678901234567e0
    vocab[rnd.randrange(40)][1] = -2.5e-3
    for a in ("a", "b", "\u2581", "\u2581a", "\u2581b"):  # duplicates of useful pieces with a different score and id
        vocab.insert(rnd.randrange(len(vocab)), [a, -rnd.uniform(0.1, 9)])
        vocab.insert(rnd.randrange(len(vocab)), [a, -rnd.uniform(0.1, 9)])
    vocab[unk] = ["<unk>", 0.0]
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
            "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": rnd.choice(["always", "first", "never"]), "split": rnd.random() < 0.7},
            "post_processor": None, "decoder": None,
            "model": {"type": "Unigram", "unk_id": unk, "vocab": vocab}}


def weird_strings(seed, n):
    rnd = random.Random(seed)
    alpha = ["a", "b", "\u00e9", " ", "  ", "\U0001F600", "\u0301", "\u4e2d", "x", "\u2581", "c", "\n"]
    return ["".join(rnd.choice(alpha) for _ in range(rnd.randint(0, 14))) for _ in range(n)]


def stress_strings(seed, n):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        out.append("".join(rnd.choice("abcdabcdabcd e") for _ in range(rnd.randint(1, 24))))
    return out


def variants(tj):
    """(label, modified tokenizer.json dict, indent) for each loader shape."""
    out = [("pretty-printed (e5 style)", tj, 2)]
    norm = tj["normalizer"]
    if norm["type"] == "Sequence":
        v = copy.deepcopy(tj); v["normalizer"] = norm["normalizers"][0]
        out.append(("bare Precompiled (MiniLM)", v, None))
    for scheme in ("first", "never"):
        v = copy.deepcopy(tj); v["pre_tokenizer"]["prepend_scheme"] = scheme
        out.append(("prepend_scheme=" + scheme, v, None))
    v = copy.deepcopy(tj); v["pre_tokenizer"] = {"type": "Metaspace", "replacement": "▁", "add_prefix_space": True}
    out.append(("old add_prefix_space=true", v, None))
    v = copy.deepcopy(tj); v["pre_tokenizer"] = {"type": "Metaspace", "replacement": "▁", "add_prefix_space": False, "prepend_scheme": "never"}
    out.append(("add_prefix_space=false + never", v, None))
    v = copy.deepcopy(tj); v["pre_tokenizer"]["split"] = False
    out.append(("split=false", v, None))
    v = copy.deepcopy(tj); v["added_tokens"][-1].update(lstrip=False, rstrip=True, single_word=True)
    out.append(("<mask> rstrip+single_word", v, None))
    v = copy.deepcopy(tj); v["added_tokens"][-1]["normalized"] = True
    out.append(("<mask> normalized=true", v, None))
    return out


def main():
    args = sys.argv[1:]
    n, seed, do_variants = 5000, 1, "--variants" in args
    for flag in ("--n", "--seed"):
        if flag in args:
            val = int(args[args.index(flag) + 1])
            n, seed = (val, seed) if flag == "--n" else (n, val)
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--n", "--seed"))]
    model_dir = pos[0] if pos else os.path.join(ROOT, "tests", "data", "unigram_tiny")
    aic = find_aic()
    texts = gen_strings(n, seed)
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        head = f.read(2 << 20)
    if "--vocab-text" in args or len(head) > (1 << 20) and "<mask>" in head:  # big model: add strings built from its own pieces
        texts += vocab_strings(model_dir, max(n // 2, 100), seed)
    print("model %s, %d strings (seed %d), aic_lora %s" % (model_dir, len(texts), seed, aic))
    bad = compare(aic, model_dir, texts, "as shipped")
    if do_variants:
        with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
            tj = json.load(f)
        sub = texts[:1500]
        todo = [("wide vocabulary (ids show the normalised text)", wide_vocab(tj, texts), None)] + variants(tj)
        for label, v, indent in todo:
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
                    json.dump(v, f, ensure_ascii=False, indent=indent, separators=(",", ":") if indent is None else None)
                bad += compare(aic, d, texts if label.startswith("wide") else sub, label)
    if "--stress" in args:  # score parsing and Viterbi ties
        for seed in range(1, 7):
            for bf in (False, True):
                with tempfile.TemporaryDirectory() as d:
                    with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
                        json.dump(stress_model(seed, bf), f, ensure_ascii=False, separators=(",", ":"))
                    bad += compare(aic, d, stress_strings(seed, 4000) + ["abcdéabcd", "ab\u00e9\u00e9\u00e9cd", "ée", "😀a"], "stress scores seed %d%s" % (seed, " byte_fallback" if bf else ""))
        for seed in range(1, 9):  # odd vocabularies (no post-processor: only the plain ids are compared)
            with tempfile.TemporaryDirectory() as d:
                with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
                    json.dump(weird_model(seed), f, ensure_ascii=False, separators=(",", ":"))
                bad += compare(aic, d, weird_strings(seed, 3000), "weird vocabulary seed %d" % seed, for_model=False)
    print("TOTAL MISMATCHES: %d" % bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
