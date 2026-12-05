#!/usr/bin/env python3
"""Builds tests/data/unigram_tiny/: a small SentencePiece-Unigram tokenizer.json shaped like the real XLM-R files
(paraphrase-multilingual-MiniLM-L12-v2, multilingual-e5-small) plus golden.json, the expected output of Hugging Face
`tokenizers` on a few hundred hard strings. tests/test_io.cpp compares io/unigram.cpp with golden.json.

  pip install sentencepiece tokenizers
  python3 scripts/make_unigram_fixture.py [OUT_DIR]        (default tests/data/unigram_tiny; deterministic)

What it does
  1. trains a ~600 piece Unigram model with sentencepiece, normalization_rule_name=nmt_nfkc, on a small Arabic / English /
     mixed corpus (+ data/*.tsv) and reads normalizer_spec.precompiled_charsmap out of the model proto;
  2. assembles tokenizer.json with the real XLM-R structure (added_tokens, Sequence[Precompiled, Replace(" {2,}")],
     Metaspace, TemplateProcessing, Unigram with unk_id), loads it with Python tokenizers;
  3. prints how close sentencepiece's own encoding is to Hugging Face's on the corpus, and whether the generated charsmap
     is the same data as the real XLM-R one (the real file starts "ALQCAACEAAAAAAC");
  4. writes golden.json: per string the ids (add_special_tokens=False), the normalised text, the decoded text, and for a subset
     the ids of encode with truncation max_length=16 (add_special_tokens=True); plus decoded random id sequences.
"""
import base64, json, os, random, struct, sys, tempfile, unicodedata

import sentencepiece as spm
from tokenizers import Tokenizer

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REAL_XLMR_PREFIX = "ALQCAACEAAAAAAC"  # first characters of the real precompiled_charsmap (MiniLM / e5 / xlm-roberta)
VOCAB_SIZE = 600
FOR_MODEL_LEN = 16


# ---- corpus ---------------------------------------------------------------------------------------------------------------------
AR = [
    "مرحبا بالعالم، كيف حالك اليوم؟", "السلام عليكم ورحمة الله وبركاته", "أحب القراءة في المساء بعد العمل",
    "ذهب الولد إلى المدرسة صباحا مع أصدقائه", "اللغة العربية من أجمل اللغات وأغناها بالمفردات",
    "تقع القاهرة على ضفاف نهر النيل وهي عاصمة مصر", "قال المعلم للطلاب: اكتبوا الدرس في الدفتر",
    "السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ", "كَتَبَ الطَّالِبُ الدَّرْسَ", "في عام ٢٠٢٤ زاد عدد السكان إلى ١٢٣٤٥٦٧ نسمة",
    "سعر الكتاب 25 ريالا والقلم 3 ريالات", "الطقس اليوم حار جدا والرطوبة عالية", "شكرا جزيلا لك على المساعدة",
    "هل تريد كوب شاي أم قهوة؟", "نحن نعمل على تطوير تطبيق جديد للهواتف الذكية", "يعتبر الذكاء الاصطناعي من أهم تقنيات العصر",
]
EN = [
    "Hello world, how are you today?", "The quick brown fox jumps over the lazy dog", "Machine learning on a phone is possible.",
    "I don't think we'll finish before 5:30 p.m.", "Version 2.0 costs $19.99 (tax included).", "Please send the report to the team by Friday.",
    "She said: \"Meet me at the station, and bring the tickets!\"", "The model has 12 layers, 384 hidden units and 118M parameters.",
    "Is this the real life? Is this just fantasy?", "Training a small adapter takes only a few minutes.",
]
MIXED = [
    "I love قراءة الكتب every evening", "My email is test@example.com و رقمي 0551234567", "iPhone 15 Pro سعره 999 دولار",
    "نموذج BERT يحتوي على 12 طبقة", "Windows 11 و macOS هما نظامان مختلفان", "Visit https://example.com/path?x=1&y=2 للمزيد",
    "AI = ذكاء اصطناعي (Artificial Intelligence)", "2024-12-31 هو آخر يوم في السنة", "ver 3.14 beta-2 / build #42",
    "C++ و Python و Rust لغات برمجة", "Q&A: ما هو أفضل كتاب؟", "100% صحيح! 50% خطأ؟",
]
EXTRA = [  # a few characters from other scripts, so that some of them are in the vocabulary and the others are unknown
    "你好世界，这是一个测试。", "日本語のテキストです", "नमस्ते दुनिया यह एक परीक्षण है", "Привет, мир! Как дела?", "Γειά σου Κόσμε",
    "café naïve résumé Zürich Ångström", "ﬁnal ﬂow ① ② ③ ½ ™ №",
]


def tsv_lines():
    out = []
    for name in sorted(os.listdir(os.path.join(ROOT, "data"))):
        if name.endswith(".tsv"):
            with open(os.path.join(ROOT, "data", name), encoding="utf-8") as f:
                out += [ln.rstrip("\n").split("\t", 1)[-1] for ln in f if ln.strip()]
    return out


def build_corpus():
    rnd = random.Random(1)
    lines = AR * 6 + EN * 6 + MIXED * 6 + EXTRA * 2 + tsv_lines()
    digits = "0123456789٠١٢٣٤٥٦٧٨٩"
    for _ in range(120):  # digits and punctuation
        lines.append(" ".join("".join(rnd.choice(digits[:10] if rnd.random() < .7 else digits[10:]) for _ in range(rnd.randint(1, 6)))
                              for _ in range(rnd.randint(1, 5))) + rnd.choice([".", "،", "!", "؟", "?", " - ok", "%"]))
    for _ in range(60):
        lines.append(rnd.choice(AR).split(" ")[0] + rnd.choice(["...", " (", ") ", " — ", " « ", " » ", " \"", "؛"]) + rnd.choice(EN).split(" ")[0])
    return lines


# ---- sentencepiece model proto (only the fields we need; avoids depending on the protobuf package) -----------------------
def _varint(b, i):
    v = s = 0
    while True:
        c = b[i]; i += 1
        v |= (c & 0x7F) << s; s += 7
        if not c & 0x80:
            return v, i


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v = b[i:i + 8]; i += 8
        elif w == 5:
            v = b[i:i + 4]; i += 4
        elif w == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        else:
            raise ValueError("unsupported protobuf wire type %d" % w)
        yield f, w, v


def read_model(blob):
    pieces, norm = [], {}
    for f, w, v in _fields(blob):
        if f == 1:
            p = {"piece": "", "score": 0.0, "type": 1}
            for g, gw, gv in _fields(v):
                if g == 1: p["piece"] = gv.decode("utf-8")
                elif g == 2: p["score"] = struct.unpack("<f", gv)[0]
                elif g == 3: p["type"] = gv
            pieces.append(p)
        elif f == 3:
            for g, gw, gv in _fields(v):
                if g == 1: norm["name"] = gv.decode()
                elif g == 2: norm["charsmap"] = gv
                elif g == 3: norm["add_dummy_prefix"] = bool(gv)
                elif g == 4: norm["remove_extra_whitespaces"] = bool(gv)
    return pieces, norm


def train(corpus):
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "corpus.txt")
        with open(src, "w", encoding="utf-8") as f:
            f.write("\n".join(corpus) + "\n")
        spm.SentencePieceTrainer.train(
            input=src, model_prefix=os.path.join(tmp, "m"), model_type="unigram", vocab_size=VOCAB_SIZE,
            character_coverage=0.995, normalization_rule_name="nmt_nfkc", bos_id=0, pad_id=1, eos_id=2, unk_id=3,
            hard_vocab_limit=False, seed_sentencepiece_size=100000, num_threads=1, minloglevel=2)
        with open(os.path.join(tmp, "m.model"), "rb") as f:
            blob = f.read()
        return blob, spm.SentencePieceProcessor(model_proto=blob)


# ---- tokenizer.json (the layout of the real XLM-R files) ----------------------------------------------------------------------
def build_tokenizer_json(pieces, norm):
    # transformers' XLMRobertaConverter: the four specials with score 0, the sentencepiece pieces, then <mask> with score 0
    vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]
    vocab += [[p["piece"], round(p["score"], 6)] for p in pieces[4:]]
    vocab.append(["<mask>", 0.0])
    n = len(vocab)

    def added(i, content, **kw):
        d = {"id": i, "content": content, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        d.update(kw)
        return d

    charsmap = base64.b64encode(norm["charsmap"]).decode("ascii")
    return {
        "version": "1.0",
        "truncation": {"direction": "Right", "max_length": 128, "strategy": "LongestFirst", "stride": 0},
        "padding": None,
        "added_tokens": [added(0, "<s>"), added(1, "<pad>"), added(2, "</s>"), added(3, "<unk>"), added(n - 1, "<mask>", lstrip=True)],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Precompiled", "precompiled_charsmap": charsmap},
            {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}]},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}},
                     {"SpecialToken": {"id": "</s>", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}, "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]}}},
        "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": False},
    }


# ---- golden strings ------------------------------------------------------------------------------------------------------------------
LONG_AR = "كان يا ما كان في قديم الزمان ملك عادل يحكم بلادا واسعة وكان الناس يحبونه كثيرا. "
LONG_EN = "The quick brown fox jumps over the lazy dog while the model trains on the phone. "


def snippets():
    """Hand-written categories (name, strings)."""
    zw = ["​", "‌", "‍", "﻿", "⁠", "­", "‎", "‏", "‪", "‬"]
    return [
        ("arabic", ["مرحبا", "مرحبا بالعالم", "  مرحبا   بالعالم  ", "السلام عليكم ورحمة الله", "ذهبت إلى المدرسة", "هل تحب القهوة؟", "أين الكتاب؟ هنا!",
                    "القاهرة، الرياض، دمشق", "الله أكبر", "كلمة"]),
        ("tashkeel", ["السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ", "كَتَبَ", "مُحَمَّدٌ", "قُرْآنٌ كَرِيمٌ", "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ", "عَرَبِيّ", "ـــ تطويل ـــ", "كتــــاب",
                      "ٱلْحَمْدُ لِلَّٰهِ", "ﷲ", "اَلْعَرَبِيَّةُ", "أَ", "ً", "بًٌٍَُِّْ"]),
        ("arabic_digits", ["٠١٢٣٤٥٦٧٨٩", "عام ٢٠٢٤", "۰۱۲۳۴۵۶۷۸۹", "رقم ٣٫١٤", "الساعة ١٠:٣٠", "١٢٣ 456 ٧٨٩", "٪ ٪٪", "٫٬"]),
        ("presentation_forms", ["ﻣﺮﺣﺒﺎ", "ﻻ", "ﻷ ﻹ ﻵ", "ﷺ", "﷽", "ﭘﺎﺭﺳﯽ", "ﹰﹱﹲ", "ﻛﺘﺎﺏ ﺍﻟﻌﺮﺑﻴﺔ", "ﷻ ﷼"]),
        ("fullwidth", ["ＡＢＣＤＥＦ", "１２３４５", "ｈｅｌｌｏ　ｗｏｒｌｄ", "！？，．：；", "（ｔｅｓｔ）", "ＡＩ　ｍｏｄｅｌ", "ｱｲｳｴｵ", "ﾊﾟｿｺﾝ", "＄１００", "～"]),
        ("ligatures", ["ﬁnal", "ﬂow", "ﬃce", "ﬆop", "ĳ", "Ǆ ǅ ǆ", "ŉ", "ǰ", "ﬀ", "œ Œ æ Æ ß", "ﬓ"]),
        ("compat", ["℃ ℉ № ™ © ®", "① ② ③ ⑩ ⑳", "⑴ ⒜ ⓐ", "x² y³ z¹", "½ ¼ ¾ ⅓", "㎏ ㎝ ㎡ ㌔", "㈱ ㍿", "⁰¹²³⁴", "₀₁₂₃", "ℌ ℍ ℕ ℝ", "‥ … ⁇ ⁈",
                   "ǅ", "ⅷ Ⅻ ⅲ", "㏠", "ℵ ℶ", "∕ ⁄", "︰ ﹐ ﹒", "ʰ ʲ ʳ", "ﬡ"]),
        ("whitespace", ["a b", "a b c d", "a b c　d", "tab\there", "line\nbreak", "cr\r\nlf", "a\rb", "a\x0bb\x0cc", "a b c", "a\u0085b",
                        "a  b", "a   b    c", " lead", "trail ", "  both  ", "\ta\t", "\n\n\n", " \n ", "a \n b", "a  b", "a   b", "​", "a​b"]),
        ("zero_width", ["a" + z + "b" for z in zw] + ["‍", "﻿hello", "hello​", "مر‌حبا", "ب‍ا"]),
        ("emoji", ["😀", "😀😃😄", "hello 😀 world", "👨‍👩‍👧‍👦", "👨‍👩‍👧‍👦 family", "🇸🇦", "🇸🇦🇺🇸", "🇸🇦🇺🇸🇬🇧", "🇸", "👍🏽", "👍🏿 ok", "1️⃣2️⃣", "❤️", "❤", "✌🏻",
                  "🏳️‍🌈", "🧑‍💻", "👩🏽‍🚀", "😀‍", "‍😀", "🤦🏼‍♂️", "©️", "®", "™️", "🇦🇧🇨🇩🇪", "👨‍👩", "🧑🏻‍🤝‍🧑🏿", "☺️", "☺"]),
        ("cjk", ["你好", "你好，世界！", "日本語", "ひらがなカタカナ", "한국어", "안녕하세요 세계", "가", "가", "한", "漢字とかな交じり文", "中文 English 混合", "「括弧」", "。、"]),
        ("hindi", ["नमस्ते", "नमस्ते दुनिया", "क्षत्रिय", "श्रीमान", "हिन्दी", "कि", "ज्ञान", "क़ ख़ ग़", "ऩ", "कः", "ँ", "क्‍ष", "क्‍ष", "अं", "धर्म"]),
        ("accents", ["café", "café", "naïve", "naïve", "Ångström", "Ångström", "ñandú", "ñ", "Zürich", "ệ", "ệ", "ệ", "ǭ", "ḯ",
                     "Å", "Å", "ﬁ́", "résumé", "résumé", "façade", "Ĳ", "ǈ"]),
        ("combining", ["́", "́abc", "á̂̃̄̅̆̇", "à́̂̃̄̅̆̇̈̉̊̋̌", " ́", "\ń", "😀́",
                       "ا́", "a⃝", "1⃣", "aͅ", "é́", "ٓ", "́́", "z͢͡z", "กั้", "ไทย่"]),
        ("unknown", ["ᚠᚢᚦᚨᚱᚲ", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "ꙮ", "𒀀𒀁", "", "￿", "�", "\U000e0041", "ሰላም", "ꯍꯥ", "ᱚᱞ", "𐎀𐎁", "𝕏", "⟦⟧", "ᴀʙ", "\U0010ffff", "x\U00010000y", "ⴰⵣⵓⵍ"]),
        ("added_tokens", ["<s>", "</s>", "<pad>", "<unk>", "<mask>", "<s></s>", "hello <mask> world", "hello<mask>world", "<mask><mask>", " <mask>", "  <mask>  x", "a <s> b </s> c", "<mask", "mask>",
                          "<S>", "<mask>.", "مرحبا <mask> بالعالم", "<s>hello</s>", "\n<mask>"]),
        ("empty_spaces", ["", " ", "  ", "     ", "\t", "\n", " \t\n ", "　", " ", "​ ", " ​"]),
        ("ascii", ["hello", "Hello World", "HELLO", "The quick brown fox", "a", "a b", "x=1+2", "a,b;c.d", "(a)[b]{c}", "--==**", "'quoted' \"double\"", "a_b-c.d", "foo/bar\\baz", "~`!@#$%^&*()",
                   "12345678901234567890", "3.14159", "1,234.56", "a1b2c3", "A.I.", "e.g. i.e.", "100%", "#hash @at", "!!!", "...", "\x00", "a\x00b", "\x01\x02\x7f", "\x1b[0m"]),
    ]


def random_mixes(n, seed):
    rnd = random.Random(seed)
    pools = [
        ["مرحبا", "بالعالم", "كيف", "حالك", "اليوم", "كتاب", "المدرسة", "الله", "٢٠٢٤", "الرياض", "ذكاء", "اصطناعي", "تطبيق", "الهاتف", "جميل"],
        ["hello", "world", "the", "model", "phone", "training", "Café", "naïve", "123", "3.14", "A.I.", "e-mail", "don't", "x2", "NASA"],
        ["السَّلامُ", "عَلَيْكُمْ", "كَتَبَ", "اللَّهِ", "مُحَمَّدٌ", "ـــ", "ً"],
        ["ＡＢＣ", "１２３", "ﬁnal", "①", "™", "㎏", "ℌ", "½", "ﷺ", "ﻣﺮﺣﺒﺎ", "²"],
        ["😀", "👨‍👩‍👧‍👦", "🇸🇦", "👍🏽", "❤️", "1️⃣", "🏳️‍🌈"],
        ["你好", "日本語", "한국어", "नमस्ते", "क्षत्रिय", "Привет", "Γειά", "ᚠᚢᚦ", "ሰላም"],
        ["é", "ä", "ñ", "́", "ộ", "ٓ"],
        [" ", "  ", "\t", "\n", " ", "　", "​", "‍", "﻿", " "],
        [".", ",", "!", "?", "،", "؟", "؛", "(", ")", "-", "—", "«", "»", "\"", "'", "/", "%", "$", "#"],
        ["<mask>", "<s>", "</s>", "<pad>", "<unk>"],
    ]
    weights = [6, 6, 2, 2, 1.5, 2, 1.5, 4, 3, 0.4]
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rnd.randint(1, 12)):
            pool = rnd.choices(pools, weights)[0]
            parts.append(rnd.choice(pool))
            if rnd.random() < 0.55:
                parts.append(" ")
        out.append("".join(parts))
    return out


def golden_strings():
    seen, out = set(), []

    def add(s):
        if s not in seen:
            seen.add(s)
            out.append(s)

    for _, items in snippets():
        for s in items:
            add(s)
    for s in tsv_lines()[::9][:60]:  # real sentences from the repo data
        add(s)
    for s in random_mixes(220, seed=20240607):
        add(s)
    add(LONG_AR * 120)           # ~9k characters of Arabic
    add(LONG_EN * 90)            # ~7k characters of English
    add("ب" * 4000)              # one 4000 character "word": must stay linear
    add("😀" * 600)              # a long run of unknown characters
    add("á" * 800)         # 800 grapheme clusters of base + mark
    add("e" + "́" * 3000)   # one huge cluster
    add(" ".join(["x"] * 3000))
    return out


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tests", "data", "unigram_tiny")
    os.makedirs(out_dir, exist_ok=True)
    corpus = build_corpus()
    blob, sp = train(corpus)
    pieces, norm = read_model(blob)
    print("sentencepiece %s: %d pieces, normalizer %s, charsmap %d bytes, add_dummy_prefix=%s remove_extra_whitespaces=%s"
          % (spm.__version__, len(pieces), norm["name"], len(norm["charsmap"]), norm.get("add_dummy_prefix", True), norm.get("remove_extra_whitespaces", True)))
    b64 = base64.b64encode(norm["charsmap"]).decode("ascii")
    print("charsmap base64 prefix %s...  real XLM-R prefix %s...  identical prefix: %s  (trie size field: 0x%X)"
          % (b64[:15], REAL_XLMR_PREFIX, b64.startswith(REAL_XLMR_PREFIX), struct.unpack("<I", norm["charsmap"][:4])[0]))

    tj = build_tokenizer_json(pieces, norm)
    path = os.path.join(out_dir, "tokenizer.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False, separators=(",", ":"))
    tok = Tokenizer.from_file(path)
    tok.no_truncation()  # the file asks for max_length 128; the plain ids must not be cut
    print("loaded with tokenizers: vocab %d, <s>=%d <pad>=%d </s>=%d <unk>=%d <mask>=%d" % (
        tok.get_vocab_size(), tok.token_to_id("<s>"), tok.token_to_id("<pad>"), tok.token_to_id("</s>"), tok.token_to_id("<unk>"), tok.token_to_id("<mask>")))

    # how close is sentencepiece's own encoding to Hugging Face's on the training corpus?
    texts = sorted(set(corpus))
    same = sum(sp.encode(t) == tok.encode(t, add_special_tokens=False).ids for t in texts)
    ar_same = sum(sp.encode(t) == tok.encode(t, add_special_tokens=False).ids for t in texts if any("؀" <= c <= "ۿ" for c in t))
    print("sentencepiece vs Hugging Face ids identical on %d/%d corpus strings (Arabic ones: %d)" % (same, len(texts), ar_same))

    strings = golden_strings()
    tok_full = Tokenizer.from_file(path)
    tok_full.enable_truncation(FOR_MODEL_LEN)
    cases = []
    for i, s in enumerate(strings):
        c = {"text": s, "ids": tok.encode(s, add_special_tokens=False).ids, "norm": tok.normalizer.normalize_str(s)}
        c["decode"] = tok.decode(c["ids"])
        if i % 3 == 0 or len(s) > 2000 or s in ("", " "):
            c["for_model_%d" % FOR_MODEL_LEN] = tok_full.encode(s).ids
            c["decode_keep_special"] = tok.decode(c["for_model_%d" % FOR_MODEL_LEN], skip_special_tokens=False)
        cases.append(c)
    rnd = random.Random(99)  # decode of arbitrary id sequences: specials, the leading U+2581 piece, ids outside the vocabulary
    decodes = []
    for _ in range(80):
        ids = [rnd.choice([0, 1, 2, 3, 4, 4, 600, rnd.randrange(0, 600), rnd.randrange(0, 600), 601, 5000]) for _ in range(rnd.randint(0, 12))]
        decodes.append({"ids": ids, "text": tok.decode(ids), "text_keep_special": tok.decode(ids, skip_special_tokens=False)})
    assert len(cases) >= 400, len(cases)
    with open(os.path.join(out_dir, "golden.json"), "w", encoding="utf-8") as f:
        json.dump({"note": "expected output of Hugging Face tokenizers %s on tokenizer.json (scripts/make_unigram_fixture.py)" % __import__("tokenizers").__version__,
                   "for_model_len": FOR_MODEL_LEN, "cases": cases, "decode_cases": decodes}, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    n_unk = sum(3 in c["ids"] for c in cases)
    print("wrote %s: %d cases (%d with <unk>, %d with for_model), tokenizer.json %d bytes" % (
        out_dir, len(cases), n_unk, sum("for_model_%d" % FOR_MODEL_LEN in c for c in cases), os.path.getsize(path)))


if __name__ == "__main__":
    main()
