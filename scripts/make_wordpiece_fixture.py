#!/usr/bin/env python3
"""Builds the BERT WordPiece test fixtures under tests/data/wordpiece_<variant>/ (needs the reference venv):

    /opt/aic_ref/bin/python scripts/make_wordpiece_fixture.py            (all variants)
    /opt/aic_ref/bin/python scripts/make_wordpiece_fixture.py uncased    (one variant)

Each variant is a small WordPiece tokenizer TRAINED here with Hugging Face `tokenizers` (WordPieceTrainer) on a built-in
corpus (no network, no pretrained weights), saved as tokenizer.json (+ vocab.txt and tokenizer_config.json), together
with golden.json: the ids Hugging Face gives for >= 500 tricky strings.  Every expected value is produced by the Rust
`tokenizers` package and then CHECKED EQUAL to transformers' BertTokenizerFast (loaded from the same folder) before
anything is written; a disagreement aborts the run.  tests/test_wordpiece.cpp asserts exact equality with golden.json.

Variants
    uncased          BertNormalizer lowercase + accent stripping (strip_accents null); tokenizer.json also declares truncation
    cased            BertNormalizer lowercase false, strip_accents false (the Arabic BERT style, English corpus); declares padding
    arabic           same normalizer, Arabic corpus (with and without tashkeel)
    uncased_nostrip  lowercase true, strip_accents false (lower-casing only, accents stay)
    seqnorm          normalizer is a Sequence [NFD, Lowercase, StripAccents]
    nonorm           normalizer null (the pre-tokenizer alone)
    added            uncased, plus added tokens: special / non-special, normalized true / false, lstrip, rstrip, overlapping, outside vocab.txt
Training is not bit-reproducible (the Rust trainer breaks ties in hash order), so re-running writes a different but equally valid
fixture; the committed files are what the tests use.
vocab.txt + tokenizer_config.json are written for every variant (not "added": its extra tokens are not in vocab.txt); tests load them without tokenizer.json to exercise the
fallback (golden_vocabtxt.json holds what BertTokenizerFast gives for such a folder).

golden.json layout (all strings JSON-escaped, so every control character survives):
    encode    [[text, ids], ...]                 ids without special tokens
    for_model [[text, max_len, ids], ...]        [CLS] ids [SEP], truncated
    pairs     [[a, b, max_len, ids, type_ids]]   sentence pairs, longest-first truncation
    decode    [[ids, text_skip_special, text_keep_special], ...]
    invalid   [[hex of bytes that are not valid UTF-8, ids of the text with U+FFFD for the bad parts], ...]
Fixtures are small on purpose (< 3 MB for the whole set) so they can be committed and run on a phone without Python.
"""
import json
import os
import random
import shutil
import sys
import unicodedata as ud

from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
import tokenizers

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "tests", "data")
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]

# ------------------------------------------------------------------------------------------------ corpora
ENGLISH = """
The quick brown fox jumps over the lazy dog. Machine learning models can run on a phone without sending any data to a server.
Training a small adapter on the device takes a few minutes when the battery is charging. Don't forget to save the checkpoint before you leave.
It's a beautiful day in Paris, and the café on the corner serves the best croissants; naïve tourists queue for an hour.
The résumé of the engineer from Zürich lists projects in Düsseldorf, Málaga and São Paulo. She said: "We'll ship it on Monday!"
Température: 21 degrees, humidity 45 percent, wind 12 km/h from the north-west. The meeting starts at 10:30 and ends at 11:45.
Prices rose by 3.5% in 2023, reaching $1,234.56 per unit; analysts expected €99 or £87. Visit https://example.com/path?x=1&y=2 for details.
She doesn't know whether they're coming, but we've prepared enough food for everyone. I'm sure he'll understand; you'd better call him.
Neural networks learn representations by gradient descent, adjusting millions of parameters to minimise a loss function over batches of text.
A tokenizer splits sentences into words and sub-words, so that rare words like unbelievable or uncharacteristically are still understood.
The library has 500 books, 20 magazines and 3 newspapers. Open from Monday to Friday, 9 am to 5 pm, closed on public holidays.
Please remember to bring your passport, a pen, two photographs and the completed form. Questions? Email support at the usual address.
The orchestra performed Beethoven's Ninth Symphony; the audience applauded for several minutes, and the conductor bowed twice.
In the beginning there was nothing, and then there was light, and then there were questions that nobody could answer quite properly.
Electric cars, solar panels, wind turbines and batteries are changing how energy is produced, stored and consumed around the world.
The recipe needs flour, butter, sugar, eggs, vanilla and a pinch of salt; bake for 25 minutes at 180 degrees until golden brown.
Mathematics is the language of science: x + y = z, a^2 + b^2 = c^2, and the integral of one over x is the natural logarithm.
He walked quickly through the crowded station, looking for platform nine, while the announcer repeated the delay in three languages.
Zoë and Chloé visited the Åland islands, ate smørrebrød in København, and bought a Fjällräven backpack in Göteborg.
The doctor's office is on the second floor; take the elevator, turn left, and ask the receptionist for Dr. Smith or Prof. Müller.
"""
ARABIC_WORDS = (
    "مرحبا بالعالم كيف حالك اليوم السلام عليكم ورحمة الله وبركاته الكتاب المدرسة الجامعة الطالب الطالبة يدرس يكتب يقرأ اللغة العربية جميلة كبيرة صغيرة "
    "القاهرة الرياض دمشق بغداد عمان بيروت تونس الجزائر المغرب الشمس القمر النجوم السماء البحر الجبل النهر الصحراء الطعام الماء الخبز الشاي القهوة الحليب "
    "العمل البيت السيارة الطريق المدينة القرية الحياة الصديق العائلة الأب الأم الأخ الأخت الولد البنت الطفل المعلم الطبيب المهندس التاريخ العلم المعرفة "
    "الحرية الأمل الحب الصبر النجاح التعليم الصحة الاقتصاد التكنولوجيا الحاسوب الهاتف الإنترنت البرمجة الذكاء الاصطناعي التعلم الآلي النموذج البيانات "
    "في من إلى على عن مع هذا هذه ذلك التي الذي كان يكون لا نعم ثم أو لكن قد كل بعض مؤسسة إسلام آمن أُسرة مُعلِّم قرآن شكرا جزيلا مستشفى سيارة "
    "يذهب الولد إلى المدرسة كل صباح ويعود في المساء ليساعد والدته في المنزل ثم يقرأ كتابه المفضل قبل النوم"
).split()
AR_MARKS = "ًٌٍَُِّْٰ"
EN_WORDS = sorted({w.strip(".,;:!?\"'()%$").lower() for w in ENGLISH.split() if w.strip(".,;:!?\"'()%$").isalpha()})


def english_corpus(rnd, n):
    sents = [s.strip() for s in ENGLISH.replace("\n", " ").split(". ") if s.strip()]
    out = list(sents) * 3
    words = ENGLISH.split()
    for _ in range(n):
        out.append(" ".join(rnd.choice(words) for _ in range(rnd.randint(4, 14))))
    return out


def tashkeel(word, rnd):
    out = []
    for ch in word:
        out.append(ch)
        if "ء" <= ch <= "ي" and rnd.random() < 0.6:
            out.append(rnd.choice(AR_MARKS))
    return "".join(out)


def arabic_corpus(rnd, n):
    out = []
    for _ in range(n):
        ws = [rnd.choice(ARABIC_WORDS) for _ in range(rnd.randint(3, 10))]
        if rnd.random() < 0.35:
            ws = [tashkeel(w, rnd) for w in ws]
        s = " ".join(ws)
        if rnd.random() < 0.3:
            s += rnd.choice(["،", "؟", ".", " ٢٠٢٣", " 2024", "!"])
        out.append(s)
    out += [" ".join(rnd.choice(EN_WORDS[:80]) for _ in range(6)) for _ in range(40)]  # a little Latin in the Arabic corpus
    return out


# ------------------------------------------------------------------------------------------------ variants
VARIANTS = {
    "uncased": dict(corpus="en", normalizer=lambda: normalizers.BertNormalizer(lowercase=True), cfg=dict(do_lower_case=True, strip_accents=None), truncation=128),
    "cased": dict(corpus="en", normalizer=lambda: normalizers.BertNormalizer(lowercase=False, strip_accents=False), cfg=dict(do_lower_case=False, strip_accents=False), padding=True),
    "arabic": dict(corpus="ar", normalizer=lambda: normalizers.BertNormalizer(lowercase=False, strip_accents=False), cfg=dict(do_lower_case=False, strip_accents=False)),
    "uncased_nostrip": dict(corpus="en", normalizer=lambda: normalizers.BertNormalizer(lowercase=True, strip_accents=False), cfg=dict(do_lower_case=True, strip_accents=False)),
    "seqnorm": dict(corpus="en", normalizer=lambda: normalizers.Sequence([normalizers.NFD(), normalizers.Lowercase(), normalizers.StripAccents()]), cfg=None),
    "nonorm": dict(corpus="en", normalizer=lambda: None, cfg=None),
    "added": dict(corpus="en", normalizer=lambda: normalizers.BertNormalizer(lowercase=True), cfg=None, added=True),
}
MAIN = ["uncased", "cased", "arabic", "uncased_nostrip", "added"]  # compared with BertTokenizerFast too (the others are not BertNormalizer based)
VOCAB = 2200


def train(name):
    spec = VARIANTS[name]
    rnd = random.Random(1234)
    corpus = english_corpus(rnd, 1500) if spec["corpus"] == "en" else arabic_corpus(rnd, 2500)
    # accented letters, digits of other scripts, CJK and symbols appear in the corpus so that some are vocabulary entries and others are not
    corpus += ["café naïve façade déjà vu Ångström İstanbul ünlü ß ﬁnal ﬂow", "٠١٢٣٤٥٦٧٨٩ ۰۱۲۳ 0123456789", "你好 世界 日本語 한국어", "😀 🎉 ©  ® ™ € £"] * 4
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", max_input_chars_per_word=100))
    tok.normalizer = spec["normalizer"]()
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = trainers.WordPieceTrainer(vocab_size=VOCAB, min_frequency=1, special_tokens=SPECIALS, limit_alphabet=150, continuing_subword_prefix="##")
    tok.train_from_iterator(corpus, trainer)
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    if spec.get("added"):
        tok.add_special_tokens([AddedToken("[SPECIAL_A]", special=True, normalized=False), AddedToken("<<x>>", special=True, normalized=False, lstrip=True),
                                AddedToken("<<xy>>", special=True, normalized=False, rstrip=True), AddedToken("<end>", special=True, normalized=True)])
        tok.add_tokens([AddedToken("unbelievably", normalized=True), AddedToken("Foo Bar", normalized=True), AddedToken("CaseSens", normalized=False)])
    if spec.get("truncation"):
        tok.enable_truncation(spec["truncation"])
    if spec.get("padding"):
        tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
    return tok


# ------------------------------------------------------------------------------------------------ test strings
SPACES = [" ", "  ", "\t", "\n", "\r\n", "\r", " ", " ", " ", " ", " ", " ", " ", " ", " ", "　", " ", "\u0085", "\x0b", "\x0c"]
CONTROLS = ["\x00", "\x01", "\x07", "\x08", "\x1b", "\x7f", "\x80", "\x9f", "​", "‌", "‍", "‎", "‏", "‪", "‮", "⁠", "⁦",
            "﻿", "­", "", "", "\U000f0000", "\U0010ffff", "�", "￹", "\U000e0001", "᠎", "؜"]
ASCII_PUNCT = list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
UNI_PUNCT = list("«»‹›“”‘’„‟‐‑‒–—―…•·¡¿§¶‰′″※‼⁇⁈⁉、。〈〉《》「」『』【】〔〕〖〗﹏！？，：；（）［］｛｝﹐﹑﹒﹔﹕﹖﹗﹙﹚﹛﹜؟،؛٪٫٬۔٭‚†‡⁅⁆"
                 "・﹣＿‿⁀⸺⸻")
SYMBOLS = list("€£¥©®™°±×÷∑∫√∞≠≤≥←→↑↓♠♥★☆✓✗¢¤¦¨¬¯´¸ªº¹²³¼½¾")
CJK = list("你好世界中文日本語漢字한국어こんにちはカタカナ") + ["𠀀", "𠀁", "豈", "更", "㐀", "鿿", "\U0002a700", "\U0002b81f", "\U0002b820", "\U0002ceaf", "\U0002f800"]
EMOJI = ["😀", "🎉", "🔥", "👍🏽", "👨‍👩‍👧", "🇸🇦", "❤️", "☺️", "✨", "🤖", "1️⃣", "🏳️‍🌈"]
ACCENTED = ["café", "naïve", "façade", "Zürich", "ÅNGSTRÖM", "Ångström", "ÉCOLE", "École", "İstanbul", "ıspanak", "straße", "ǅ", "ﬁnal", "ﬂow", "ﬃ", "œuvre", "Æsir", "ñandú",
            "Crème", "brûlée", "São", "Łódź", "Đà", "Ǆ", "ǈ", "ǋ", "ǲ", "ΟΔΥΣΣΕΥΣ", "Σίσυφος", "ὈΔΥΣΣΕΎΣ", "Ꭰ", "ⅷ", "Ⅻ", "①②③", "ｱｲｳ", "ﾊﾟ", "㎏", "℃", "™"]
AR_LETTERS = [chr(c) for c in range(0x0621, 0x064B)]
DIGITS = ["0123456789", "٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹", "०१२३४५६७८९", "０１２３４５６７８９", "²³¹⁰", "½¼¾", "٫٬"]
LITERALS = ["[MASK]", "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[mask]", "[Mask]", "[ MASK ]", "[MASK", "MASK]", "[[MASK]]", "[MASK][MASK]", "[SEP][CLS]", "x[MASK]y", "[MASK].", "([MASK])",
            "[SPECIAL_A]", "[special_a]", "<<x>>", "<<xy>>", "<<x>><<xy>>", "<end>", "<END>", "unbelievably", "Unbelievably", "xunbelievablyx", "foo bar", "FOO BAR", "Foo  Bar", "CaseSens", "casesens"]
MARK_POOL = [chr(c) for c in list(range(0x300, 0x370)) + list(range(0x591, 0x5BE)) + list(range(0x64B, 0x660)) + [0x670, 0x93C, 0x94D, 0xE31, 0xE34, 0xE47, 0x1AB0, 0x20D0, 0x3099, 0x309A]]
PRESENTATION = {}  # Arabic presentation forms grouped by the letter they stand for (found by compatibility decomposition, not typed)
for _c in list(range(0xFB50, 0xFDFF)) + list(range(0xFE70, 0xFEFF)):
    _n = ud.normalize("NFKC", chr(_c))
    if _n != chr(_c) and all("؀" <= x <= "ۿ" for x in _n):
        PRESENTATION.setdefault(_n, []).append(chr(_c))
JAMO_L, JAMO_V, JAMO_T = [chr(c) for c in range(0x1100, 0x1113)], [chr(c) for c in range(0x1161, 0x1176)], [chr(c) for c in range(0x11A8, 0x11C3)]
COMPOSABLE = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF and len(ud.decomposition(chr(c)).split()) == 2 and not ud.decomposition(chr(c)).startswith("<")]
FULLWIDTH = lambda s: "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)


def presentation_form(word, rnd):
    return "".join(rnd.choice(PRESENTATION[c]) if c in PRESENTATION and rnd.random() < 0.8 else c for c in word)


def ar_word(rnd):
    w = rnd.choice(ARABIC_WORDS)
    r = rnd.random()
    return tashkeel(w, rnd) if r < 0.3 else presentation_form(w, rnd) if r < 0.5 else w


def random_cp(rnd):
    while True:
        c = rnd.choice([rnd.randint(0, 0x7F), rnd.randint(0x80, 0x7FF), rnd.randint(0x800, 0xFFFF), rnd.randint(0x10000, 0x10FFFF), rnd.randint(0x300, 0x36F), rnd.randint(0x600, 0x6FF)])
        if not 0xD800 <= c <= 0xDFFF:
            return chr(c)


def fragment(rnd):
    """One random piece of text from one of the categories the tokenizer has to get right."""
    k = rnd.randrange(44)
    if k < 6:
        w = rnd.choice(EN_WORDS)
        return rnd.choice([w, w.capitalize(), w.upper(), w + rnd.choice(ASCII_PUNCT), rnd.choice(ASCII_PUNCT) + w])
    if k < 8:
        return "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rnd.randint(2, 14)))
    if k < 10:
        return rnd.choice(["don't", "can't", "it's", "'tis", "o'clock", "rock'n'roll", "we've", "I'M", "DON'T", "y'all"])
    if k < 13:
        a = rnd.choice(ACCENTED)
        return ud.normalize(rnd.choice(["NFC", "NFD", "NFC"]), a)
    if k < 17:
        return ar_word(rnd)
    if k < 18:
        return rnd.choice(["ـ" * rnd.randint(1, 4), "الـعـربـيـة", "كتاب" + "ـ" + "ي"])
    if k < 19:
        return "".join(rnd.choice(rnd.choice(DIGITS)) for _ in range(rnd.randint(1, 8)))
    if k < 20:
        return FULLWIDTH(rnd.choice(["ABC xyz", "Hello, World!", "123", "bert", "TEST"]))
    if k < 22:
        return "".join(rnd.choice(CJK) for _ in range(rnd.randint(1, 5)))
    if k < 23:
        return "".join(rnd.choice(EMOJI) for _ in range(rnd.randint(1, 3)))
    if k < 25:
        return "".join(rnd.choice(rnd.choice([ASCII_PUNCT, UNI_PUNCT, ASCII_PUNCT])) for _ in range(rnd.randint(1, 8)))
    if k < 26:
        return "".join(rnd.choice(SYMBOLS) for _ in range(rnd.randint(1, 4)))
    if k < 28:
        return "".join(rnd.choice(SPACES) for _ in range(rnd.randint(1, 4)))
    if k < 30:
        return "".join(rnd.choice(CONTROLS) for _ in range(rnd.randint(1, 3)))
    if k < 32:
        base = rnd.choice(["a", "e", "o", "u", "ك", "ب", "n", "c", "ก", "א"])
        return base + "".join(rnd.choice(MARK_POOL) for _ in range(rnd.randint(1, 5)))
    if k < 34:
        return rnd.choice(LITERALS)
    if k < 35:
        return rnd.choice(["a", "ك", "é", "z", "ب"]) * rnd.choice([99, 100, 101, 102, 150, 300])
    if k < 36:
        return "".join(chr(rnd.randint(0xAC00, 0xD7A3)) for _ in range(rnd.randint(1, 4)))  # Hangul syllables (NFD splits them into jamo)
    if k < 37:
        return rnd.choice(["http://example.com/a?b=c&d=e", "user@example.org", "x_y-z.txt", "3.14159", "1,234.5", "C++", "#tag", "@name", "a/b\\c"])
    if k < 38:
        return rnd.choice(["𝐀𝐁𝐂", "𝒳𝓎𝓏", "ℌ𝔢𝔩𝔩𝔬", "ＡＢＣ", "ⓐⓑⓒ", "ᴀʙᴄ", "ǆ", "Ǉ", "ʼn", "ŉ", "ẞ", "ᾈ", "ᾼ", "ǰ", "ẚ"])
    if k < 40:
        return random_cp(rnd) + random_cp(rnd)
    if k < 42:  # conjoining jamo: NFC builds Hangul syllables from them
        return "".join(rnd.choice(JAMO_L) + rnd.choice(JAMO_V) + (rnd.choice(JAMO_T) if rnd.random() < 0.5 else "") for _ in range(rnd.randint(1, 3)))
    c = chr(rnd.choice(COMPOSABLE))  # a composite character, as is or decomposed, maybe with a trailing mark (composition / canonical order edge cases)
    return rnd.choice([c, ud.normalize("NFD", c), ud.normalize("NFD", c) + rnd.choice(MARK_POOL)])


def random_string(rnd):
    n = rnd.choice([1, 1, 2, 3, 3, 4, 5, 6, 8, 12])
    parts = []
    for _ in range(n):
        parts.append(fragment(rnd))
        parts.append(rnd.choice(["", "", " ", " ", " ", "  ", "\t", "\n", ", ", ". "]))
    return "".join(parts)


def edge_cases():
    cases = [
        "", " ", "   ", "\t\n", " ", "​", "\x00", "a", "A", "Hello, World!", "hello world", "HELLO WORLD", "  leading", "trailing  ", "multiple   inner   spaces",
        "tab\tseparated\tvalues", "line1\nline2\r\nline3", "nbsp here", "zero​width​space", "zwj‍join‌non", "bom﻿start",
        "control\x01char\x07here", "vt\x0bff\x0c", "nel\u0085x", "ls ps ", "privateuse", "replacement�char",
        "café", "café", "CAFÉ", "Zürich", "Zürich", "ÅNGSTRÖM", "Ångström", "naïve résumé façade", "İstanbul ıspanak", "straße STRASSE", "ǅungla", "ﬁnal ﬂow ﬃ", "Ⅻ ⅷ ① ½",
        "ＡＢＣ ａｂｃ １２３ ！？", "ｱｲｳ ﾊﾟ", "𝐀𝐁𝐂 𝒳𝓎𝓏", "ΟΔΥΣΣΕΥΣ Σίσυφος", "한국어 텍스트", "각 힣 ᄀ", "你好世界", "你好 world 世界", "日本語のテキスト", "中文English混合text",
        "😀", "😀🎉🔥", "emoji 😀 mid", "👨‍👩‍👧 family", "🇸🇦 flag", "I ❤️ NLP",
        "!!!", "???", "...", "!?!?!?", "---===***", "(a)[b]{c}", "<tag>", "a,b;c:d", "'quoted' \"double\" `tick`", "«guillemets» „low“ ‘single’", "—dash— – … •", "$%^&*+=|~",
        "x.y", "x,y", "hello,world", "end.", "(hello)", "?", "!", "¿qué? ¡hola!",
        "[MASK]", "hello [MASK] world", "[MASK][MASK]", "[CLS] a [SEP]", "[PAD]", "[UNK]", "[mask]", "[ MASK ]", "x[MASK]y", "[MASK].", "([MASK])", "[SEP][CLS]", "[CLS", "[[MASK]]",
        "مرحبا بالعالم", "السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ", "السلام عليكم", "عَلَيْكُمْ", "كِتَاب", "ٱلْعَرَبِيَّة", "القرآن الكريم", "اللغة العربية جميلة",
        "الرقم ١٢٣٤٥ و 6789", "٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹", "عدد 5 كتب و١٠ أقلام", "مرحبا، كيف حالك؟", "هل أنت بخير؟ نعم؛ شكرا.", "الـعـربـيـة", "ﻣﺮﺣﺒﺎ ﺑﺎﻟﻌﺎﻟﻢ", "ﷲ ﷺ ﷻ", "ﻻ ﻵ ﻷ ﻹ", "لا لأ لإ لآ",
        "أإآ ءؤئ ىي ةه", "ـــ", "abـcd", "كَُِّ", "ạ́", "ạ́", "ẹ̈́", "́", "́́a",
        "ab" * 60, "a" * 99, "a" * 100, "a" * 101, "a" * 150, "z" * 300, "ك" * 100, "ك" * 101, "é" * 101, "😀" * 101, ("word " * 30).strip(), "x" * 100 + " y " + "x" * 101,
        "unknownword qzxjkv", "supercalifragilistic", "antidisestablishmentarianism", "zzzzzz", "qqqq wwww", "unaffordable", "internationalization",
        "The quick brown fox jumps over the lazy dog.", "Don't stop believing, it's 3.14!", "C++ and C# and F#", "e-mail: a.b@c.de", "https://example.com/a?b=c#d", "snake_case camelCase kebab-case",
        "1 2 3 4 5", "12345", "1,234,567.89", "3.14159", "2024-12-04", "10:30", "50%", "$100", "#1", "x^2+y^2=z^2",
        "\n\n\n", " \t \n ", "a b c　d", "a​b", "a­b", "﻿hello", "hello\x00world", "\x00", "\u0001\u0002\u0003",
        "ａ́", "ǅ́", "Å", "Å", "ẛ̣", "क़", "יִ", "Ω", "̈́", "ཱི", "ẞ",
    ]
    return cases


def make_strings(rnd, n):
    seen, out = set(), []
    for s in edge_cases():
        if s not in seen:
            seen.add(s); out.append(s)
    while len(out) < n:
        s = random_string(rnd)
        if s not in seen:
            seen.add(s); out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ writing
def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")


def hf_fast(path):
    from transformers import BertTokenizerFast
    return BertTokenizerFast.from_pretrained(path)


def build(name, n_strings):
    spec = VARIANTS[name]
    d = os.path.join(DATA, "wordpiece_" + name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    tok = train(name)
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)  # vocab.txt (only the model's vocabulary)
    if spec.get("added"):
        os.remove(os.path.join(d, "vocab.txt"))
    cfg = {"tokenizer_class": "BertTokenizer", "model_max_length": 512, "unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]",
           "tokenize_chinese_chars": True}
    if spec["cfg"] is not None:
        cfg.update(spec["cfg"])
    jdump(cfg, os.path.join(d, "tokenizer_config.json"))

    ref = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    ref.no_truncation()
    ref.no_padding()
    rnd = random.Random(20240601 + sum(map(ord, name)))
    strings = make_strings(rnd, n_strings)
    use_hf = name in MAIN
    hf = hf_fast(d) if use_hf else None

    encode = []
    for s in strings:
        ids = ref.encode(s, add_special_tokens=False).ids
        if hf is not None:
            hid = hf(s, add_special_tokens=False)["input_ids"]
            assert hid == ids, "BertTokenizerFast disagrees with tokenizers on %r: %r vs %r" % (s, hid, ids)
        encode.append([s, ids])

    for_model, pairs = [], []
    for s in strings[:: max(1, len(strings) // 48)]:
        for max_len in (3, 4, 6, 12, 64):
            t = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
            t.no_padding()
            t.enable_truncation(max_len)
            ids = t.encode(s).ids
            if hf is not None:
                hid = hf(s, truncation=True, max_length=max_len)["input_ids"]
                assert hid == ids, "BertTokenizerFast for_model differs on %r max_len=%d: %r vs %r" % (s, max_len, hid, ids)
            for_model.append([s, max_len, ids])
    pair_rnd = random.Random(7)
    for _ in range(150):
        a, b = pair_rnd.choice(strings), pair_rnd.choice(strings)
        max_len = pair_rnd.choice([5, 8, 16, 40, 200])
        t = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        t.no_padding()
        t.enable_truncation(max_len)
        e = t.encode(a, b)
        if hf is not None:
            h = hf(a, b, truncation=True, max_length=max_len)
            assert h["input_ids"] == e.ids and h["token_type_ids"] == e.type_ids, "BertTokenizerFast pair differs on %r %r" % (a, b)
        pairs.append([a, b, max_len, e.ids, e.type_ids])

    dec_rnd = random.Random(99)
    decode = []
    vocab_n = ref.get_vocab_size()
    seqs = [ref.encode(s, add_special_tokens=True).ids for s in strings[40:140]]
    seqs += [[dec_rnd.randrange(vocab_n) for _ in range(dec_rnd.randint(1, 12))] for _ in range(100)]
    seqs += [[vocab_n + 5, 0, 2], [], [2, 3]]  # unknown ids are skipped
    for ids in seqs:
        decode.append([ids, ref.decode(ids, skip_special_tokens=True), ref.decode(ids, skip_special_tokens=False)])

    bad_rnd = random.Random(5)
    bad_pieces = [b"\x80", b"\xc0", b"\xc1\xbf", b"\xf5\x80\x80\x80", b"\xff", b"\xfe", b"\xe2\x82", b"\xf0\x9f\x98", b"\xed\xa0\x80", b"\xc0\xaf", b"\xe0\x80\xaf",
                  b"\xf4\x90\x80\x80", b"\xf0\x80\x80\x80", b"\xe2", b"\xf0\x9f", b"\xc3", b"\xdf", b"\xef\xbf", b"\xed\xbf\xbf"]
    good = ["hello", " ", "caf\u00e9", "\u0645\u0631\u062d\u0628\u0627", "[MASK]", "\U0001f600", "x", ".", "\u4f60\u597d", "\n"]
    invalid = []
    for _ in range(80):
        raw = b"".join(bad_rnd.choice(bad_pieces) if bad_rnd.random() < 0.5 else bad_rnd.choice(good).encode() for _ in range(bad_rnd.randint(1, 6)))
        try:
            raw.decode("utf-8")
            continue
        except UnicodeDecodeError:
            pass
        invalid.append([raw.hex(), ref.encode(raw.decode("utf-8", errors="replace"), add_special_tokens=False).ids])
    golden = {"variant": name, "tokenizers": tokenizers.__version__, "vocab_size": ref.get_vocab_size(),
              "ids": {t: ref.token_to_id(t) for t in SPECIALS}, "encode": encode, "for_model": for_model, "pairs": pairs, "decode": decode, "invalid": invalid}
    jdump(golden, os.path.join(d, "golden.json"))

    # what BertTokenizerFast gives for a folder that has only vocab.txt + tokenizer_config.json (the fallback path)
    vt = None
    if use_hf and not spec.get("added"):
        d2 = os.path.join(d, "..", ".vocabtxt_tmp")
        shutil.rmtree(d2, ignore_errors=True)
        os.makedirs(d2)
        shutil.copy(os.path.join(d, "vocab.txt"), d2)
        shutil.copy(os.path.join(d, "tokenizer_config.json"), d2)
        hf2 = hf_fast(d2)
        vt = [[s, hf2(s, add_special_tokens=False)["input_ids"]] for s in strings]
        shutil.rmtree(d2)
        jdump({"variant": name, "source": "BertTokenizerFast from vocab.txt + tokenizer_config.json", "encode": vt}, os.path.join(d, "golden_vocabtxt.json"))
    same = sum(1 for (s, a), (_, b) in zip(encode, vt) if a == b) if vt else None
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
    print("%-16s vocab %d, %d strings, %d for_model, %d pairs, %d decode, %d KB%s" % (name, ref.get_vocab_size(), len(encode), len(for_model), len(pairs), len(decode), size // 1024,
          "" if vt is None else ", vocab.txt fallback identical on %d/%d" % (same, len(encode))))
    return size


def main():
    names = sys.argv[1:] or list(VARIANTS)
    total = sum(build(n, 640 if n in MAIN else 520) for n in names)
    print("total %d KB" % (total // 1024))


if __name__ == "__main__":
    main()
