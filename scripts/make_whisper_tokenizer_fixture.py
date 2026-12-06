#!/opt/aic_ref/bin/python
"""Whisper tokenizer fixtures: a byte-level BPE trained here (tokenizers library, a 2000-token vocabulary on a multilingual corpus)
wrapped with the real Whisper layout of added tokens, loaded with transformers' WhisperTokenizer, and >= 2000 test strings plus
random id sequences with transformers' encode / decode results.

Writes tests/data/whisper_tok/:
  files/        vocab.json merges.txt added_tokens.json special_tokens_map.json tokenizer_config.json   (the Hugging Face repo files)
  json/         tokenizer.json                                                                         (what save_pretrained writes)
  cases.json    {"encode": [{"text", "ids", "decoded", "decoded_skip"}], "decode": [{"ids", "plain", "skip"}]}

The added tokens follow openai/whisper-tiny (multilingual): <|endoftext|>, <|startoftranscript|>, the 99 languages and <|yue|> in
transformers' order, <|translate|>, <|transcribe|>, <|startoflm|>, <|startofprev|>, <|nocaptions|>, <|notimestamps|>, then <|0.00|> ...
<|30.00|>; specials carry special=true, timestamps special=false (as in the real tokenizer_config.json).
Run:  /opt/aic_ref/bin/python scripts/make_whisper_tokenizer_fixture.py
"""
import json
import os
import random
import shutil

from tokenizers import ByteLevelBPETokenizer
from transformers import WhisperTokenizer
from transformers.models.whisper.tokenization_whisper import LANGUAGES

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "data", "whisper_tok")
WORK = os.path.join(OUT, "files")
JSONDIR = os.path.join(OUT, "json")
for d in (OUT, WORK, JSONDIR):
    shutil.rmtree(d, ignore_errors=True) if d != OUT else None
    os.makedirs(d, exist_ok=True)
rng = random.Random(20260)

EN = "the of and to in is that it was for on are as with his they at be this from have or by one had not but what all were when we there can an your which their said if do will each about how up out them then she many some so these would other into has more her two like him see time could no make than first been its who now people my made over did down only way find use may water long little very after words called just where most know get through back much before go good new write our me man too any day same right look think also around another came come work three word must because does part even place well such here take why help put different away again off went old number great tell men say small every found still between name should home big give air line set own under read last never us left end along while might next sound below saw something thought both few those always looked show large often together asked house don't world going want school important until form food keep children feet land side without boy once animal life enough took sometimes four head above kind began almost live page got earth need far hand high year mother light country father let night picture being study second soon story since white ever paper hard near sentence better best across during today however sure knew try told young sun thing whole hear example heard several change answer room sea against top turned learn point city play toward five using himself usually".split()
AR = "في من على إلى عن هذا هذه التي الذي أن كان كانت مع بين بعد قبل حتى عند كل لا نعم شكرا مرحبا السلام عليكم ورحمة الله وبركاته كيف حالك أنا بخير الحمد لله اليوم غدا أمس الصباح المساء الليل النهار الماء الخبز البيت المدرسة الكتاب القلم الطالب المعلم الطبيب المهندس السيارة الطريق المدينة القرية البحر الجبل الشمس القمر النجوم السماء الأرض الحياة العمل الوقت السنة الشهر الأسبوع اللغة العربية الإنجليزية الفرنسية تعلم يتعلم أحب أريد أستطيع يجب ممكن لماذا ماذا متى أين من كم سوريا لبنان الأردن فلسطين العراق مصر السعودية الإمارات قطر الكويت عمان اليمن المغرب الجزائر تونس ليبيا السودان".split()
LAT = "café naïve résumé façade über Straße Mädchen größer niño señor mañana pequeño ação coração não também évènement où élève crème brûlée déjà voilà garçon cœur smörgåsbord fjörd Ångström Łódź Kraków İstanbul ığdır Šibenik Čech žluťoučký ångström".split()
CJK = "日本語 テキスト 中文 文本 你好 世界 こんにちは 안녕하세요 感謝 ありがとう 谢谢 语音识别 音声認識 한국어".split()
MISC = "123 4567 3.14 2024 1,000,000 $5.99 100% #1 @home user@example.com https://example.com/a?b=1&c=2 C++ x_y snake_case camelCase 0xFF ١٢٣ ٤٥٦ ۱۲۳ ½ ² ³ ① ❤ 😀 🙂 👍🏽 👨‍👩‍👧 🇸🇦 ✓ → ← — – … « » “ ” ‘ ’ „ ¿ ¡ ؟ ، ؛ ٪ ٫ ٬ ـ ّ َ ُ ِ ً ٌ ٍ ْ ٰ".split()
POOL = EN + AR + LAT + CJK + MISC
PUNCT = [".", ",", "!", "?", ";", ":", "...", " -", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "\"", "(", ")", "[", "]"]


def sentence(r, n=None, pool=POOL):
    n = n or r.randint(1, 14)
    out = []
    for _ in range(n):
        w = r.choice(pool)
        out.append(w)
        if r.random() < 0.25:
            out.append(r.choice(PUNCT))
    seps = [" ", " ", " ", " ", "  ", "\n", "\t", " \n", "\r\n", "   "]
    s = ""
    for w in out:
        s += w + (r.choice(seps) if r.random() < 0.9 else "")
    return s


corpus = [sentence(rng, pool=EN) for _ in range(3000)] + [sentence(rng, pool=AR) for _ in range(3000)] + [sentence(rng, pool=LAT + CJK) for _ in range(1500)] + [sentence(rng) for _ in range(4000)]
bpe = ByteLevelBPETokenizer()
bpe.train_from_iterator(corpus, vocab_size=2000, min_frequency=2, special_tokens=[])
bpe.save_model(WORK)
vocab = json.load(open(os.path.join(WORK, "vocab.json")))
n = len(vocab)
assert n == 2000, n

specials = ["<|endoftext|>", "<|startoftranscript|>"] + ["<|%s|>" % c for c in LANGUAGES] + ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]
added = {s: n + i for i, s in enumerate(specials)}
base = n + len(specials)
stamps = ["<|%.2f|>" % (i * 0.02) for i in range(1501)]
for i, s in enumerate(stamps):
    added[s] = base + i
json.dump(added, open(os.path.join(WORK, "added_tokens.json"), "w"), indent=1)
conf = {
    "added_tokens_decoder": {str(i): {"content": s, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": s in specials} for s, i in added.items()},
    "additional_special_tokens": specials[1:], "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
    "clean_up_tokenization_spaces": True, "model_max_length": 1024, "tokenizer_class": "WhisperTokenizer", "add_prefix_space": False, "errors": "replace",
    "language": None, "predict_timestamps": False, "task": None,
}
json.dump(conf, open(os.path.join(WORK, "tokenizer_config.json"), "w"))
json.dump({"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "unk_token": "<|endoftext|>", "pad_token": "<|endoftext|>", "additional_special_tokens": specials[1:]},
          open(os.path.join(WORK, "special_tokens_map.json"), "w"))

tok = WhisperTokenizer.from_pretrained(WORK)
tok.save_pretrained(JSONDIR)
for f in os.listdir(JSONDIR):
    if f != "tokenizer.json":
        os.remove(os.path.join(JSONDIR, f))
SOT, PREV, EOT = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|startofprev|>", "<|endoftext|>"])
print("vocab", n, "total ids", len(tok), "sot", SOT, "prev", PREV, "eot", EOT)

# ---- encode cases ------------------------------------------------------------------------------------------------------------------
texts = [
    "", " ", "  ", "\n", "\n\n", " \n ", "a", "A", "hello", "Hello, world!", " Hello, world! ", "Hello  world", "Hello   world   ", "  leading", "trailing  ",
    "don't can't it's we're they've I'll I'd I'm", "DON'T CAN'T IT'S WE'RE", "'s 't 're 've 'm 'll 'd", "x's y't z're", "rock'n'roll", "'tis", "o'clock",
    "123", "123 456", "3.14159", "1,000,000", "2024-01-05", "12:30", "$5.99", "100%", "a1b2c3", "abc123def", "١٢٣٤٥", "۱۲۳", "½ ² ³ ①",
    "مرحبا بالعالم", "السلام عليكم ورحمة الله وبركاته", "كيف حالك؟ أنا بخير، الحمد لله.", "مَرْحَبًا بِكُمْ", "ـــــــ", "اللّٰه", "٢٠٢٤ ١٢٣", "الساعة ١٢:٣٠", "هذا اختبار للتعرف على الكلام",
    "café", "naïve résumé", "Mädchen größer", "é (e + combining acute)", "é (precomposed)", "ﬁ ligature", "ǅ", "Ⅷ", "ǆ",
    "日本語のテキスト", "你好，世界！", "안녕하세요", "Привет, мир!", "שלום עולם", "สวัสดีชาวโลก", "नमस्ते दुनिया", "Γειά σου Κόσμε",
    "😀", "👍🏽", "👨‍👩‍👧", "🇸🇦", "a😀b", "❤️", "​", "a​b", "﻿BOM", " nbsp ", "tab\there", "cr\rlf\r\n", "\x0b\x0c", "  ", "　ideographic space",
    "\u0000", "a\u0000b", "\x1f\x7f", "\u0085", "�", "\U0010ffff", "",
    "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|ar|>", "<|yue|>", "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>",
    "<|0.00|>", "<|0.02|>", "<|30.00|>", "<|1.50|>", "<|0.0|>", "<|01.00|>", "<|31.00|>", "<|0.01|>", "<|en|", "<|en", "<en|>", "<| en|>", "<|EN|>", "<|xx|>", "< |en|>", "<|en|><|en|>", "<<|en|>>", "<|<|en|>|>",
    "Hello <|en|> world", "<|startoftranscript|><|ar|><|transcribe|><|notimestamps|> مرحبا<|endoftext|>", "<|0.00|> Hello<|2.40|> world<|4.00|>", "text<|endoftext|>more<|endoftext|>", " <|en|> ", "a<|en|>b", "<|en|>\n", "1<|0.00|>2",
    "<|1.2|> typed", "<|١.٢|> arabic digits", "<|1.2.3|>", "<|.5|>", "<|5.|>", "<||>", "<|a|>",
    "a" * 300, " " * 200, "ab" * 150, "\n" * 50, "مرحبا " * 60, "1" * 80, "!" * 120, "é" * 100, ("word " * 400).strip(),
]
r = random.Random(7)
for _ in range(900):
    texts.append(sentence(r))
for _ in range(300):
    texts.append(sentence(r, pool=AR))
for _ in range(120):
    texts.append(sentence(r, pool=MISC))

BLOCKS = [(0x20, 0x7E), (0xA0, 0xFF), (0x100, 0x24F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x5FF), (0x600, 0x6FF), (0x750, 0x77F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF),
          (0x900, 0x97F), (0xE00, 0xE7F), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0x1F300, 0x1FAFF), (0x300, 0x36F), (0x2000, 0x206F), (0x2190, 0x23FF), (0x0, 0x1F),
          (0xFF00, 0xFFEF), (0x10000, 0x1007F), (0x1D400, 0x1D7FF)]
SPACES = [" ", " ", " ", "\t", "\n", "\r", " ", " ", "　", " ", "\x0b", "\x0c", "\u0085", "​"]
for _ in range(600):
    s = ""
    for _ in range(r.randint(1, 40)):
        if r.random() < 0.2:
            s += r.choice(SPACES)
        else:
            lo, hi = r.choice(BLOCKS)
            cp = r.randint(lo, hi)
            if 0xD800 <= cp <= 0xDFFF:
                cp = 0x41
            s += chr(cp)
    texts.append(s)
SPECIALS_IN_TEXT = ["<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|ar|>", "<|transcribe|>", "<|notimestamps|>", "<|startofprev|>", "<|0.00|>", "<|12.34|>", "<|30.00|>", "<|0.01|>", "<|en|", "<|1.5|>"]
for _ in range(400):
    parts = []
    for _ in range(r.randint(1, 8)):
        parts.append(r.choice(SPECIALS_IN_TEXT) if r.random() < 0.4 else sentence(r, n=r.randint(1, 4)))
    texts.append("".join(parts) if r.random() < 0.5 else " ".join(parts))
assert len(texts) >= 2000, len(texts)

enc_cases = []
for t in texts:
    ids = tok.encode(t, add_special_tokens=False)
    enc_cases.append({"text": t, "ids": ids, "decoded": tok.decode(ids), "decoded_skip": tok.decode(ids, skip_special_tokens=True)})

# ---- decode cases: random id sequences (cut characters, specials, timestamps, prompts, unknown ids) ------------------------------------
dec_cases = []
total = len(tok)
pool_normal = list(range(0, n))
pool_bytes = list(range(0, 256))
pool_special = list(range(n, n + len(specials)))
pool_stamps = list(range(base, base + 1501))
for k in range(700):
    kind = k % 7
    ids = []
    for _ in range(r.randint(0, 24)):
        c = r.random()
        if kind == 0:
            ids.append(r.choice(pool_normal))
        elif kind == 1:
            ids.append(r.choice(pool_bytes))
        elif kind == 2:
            ids.append(r.choice(pool_special) if c < 0.5 else r.choice(pool_normal))
        elif kind == 3:
            ids.append(r.choice(pool_stamps) if c < 0.5 else r.choice(pool_normal))
        elif kind == 4:
            ids.append(r.choice(pool_normal + [total + r.randint(0, 5000)]) if c < 0.8 else total + r.randint(0, 5000))
        elif kind == 5:
            ids.append(r.choice(pool_bytes + pool_special[:4] + pool_stamps[:5]))
        else:
            ids.append(r.choice(pool_normal + pool_special + pool_stamps[:50]))
    if k % 11 == 0:
        ids = [PREV] + ids + [SOT] + [r.choice(pool_normal) for _ in range(r.randint(0, 6))]  # a prompt, then the transcript
    elif k % 13 == 0:
        ids = [PREV] + ids  # a prompt without <|startoftranscript|>
    elif k % 17 == 0:
        ids = ids + [PREV] + ids  # <|startofprev|> not first: not a prompt
    dec_cases.append({"ids": ids, "plain": tok.decode(ids), "skip": tok.decode(ids, skip_special_tokens=True)})
dec_cases.append({"ids": [], "plain": "", "skip": ""})

# ---- UTF-8 repair: Python's errors="replace" (the maximal-subpart rule) on structured and random byte strings ------------------------------
lossy = []
fixed = [b"", b"a", b"\xc3", b"\xc3\xa9", b"\xe0\x80", b"\xe0\xa0\x80", b"\xf0\x90\x80", b"\xf0\x90\x80a", b"\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xf4\x8f\xbf\xbf",
         b"a\xe2\x82", b"a\xe2\x82b", b"\x80", b"\xbf\xbf", b"\xff\xfe", b"\xe2\x82\xac", b"\xe2\x28\xa1", b"\xf8\x88\x80\x80\x80", b"\xc2", b"\xdf\xbf\xc2", b"\xd8\xa7\xd9"]
for b in fixed:
    lossy.append({"hex": b.hex(), "text": b.decode("utf-8", errors="replace")})
for _ in range(400):
    k = r.randint(0, 14)
    b = bytes(r.choice([r.randint(0x80, 0xBF), r.randint(0xC0, 0xFF), r.randint(0, 0x7F), 0xE0, 0xED, 0xF0, 0xF4, 0xC2, 0x80, 0xA0, 0x90, 0x8F, 0xBF]) for _ in range(k))
    lossy.append({"hex": b.hex(), "text": b.decode("utf-8", errors="replace")})

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"vocab_size": total, "sot": SOT, "prev": PREV, "eot": EOT, "encode": enc_cases, "decode": dec_cases, "lossy": lossy}, f, separators=(",", ":"), ensure_ascii=True)
size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT) for fn in fns)
print("encode cases", len(enc_cases), "decode cases", len(dec_cases), "bytes", size)
print("sample:", enc_cases[8]["ids"], repr(enc_cases[8]["decoded"]))
