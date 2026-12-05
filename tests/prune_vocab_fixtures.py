"""Corpus and tokenizer builders for tests/test_prune_vocab_families.py (needs the venv /opt/aic_ref/bin/python:
tokenizers, sentencepiece, transformers). Everything is generated on the fly, nothing big is committed."""
import json, os, random, re

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

# ---------------------------------------------------------------------------------------------------------------
# Corpus: hand written sentences per script + pseudo words (recombined fragments) so that BPE / Unigram / WordPiece
# trainers find several thousand distinct pieces in every script.
# ---------------------------------------------------------------------------------------------------------------
SENT = {
    "en": ["The quick brown fox jumps over the lazy dog.", "Machine learning on a phone is possible!", "Don't panic: it's 3.14159 and 2024-12-04.",
           "Hello, World! How are you today?", "Prices: $1,234.56 and 99 cents; email me at a.b@example.com", "Sports, economy, health and technology news.",
           "Training a small model with LoRA adapters, batch size 2, sequence 128.", "The weather is nice; we go to the park (maybe) at 5 p.m.",
           "Version 2.0 — “quoted” text … and ‘single’ marks → arrows ✓ done", "Please summarise the following article in three short sentences.",
           "She sells sea shells by the sea shore, and the shells she sells are surely sea shells.", "What is the capital of Saudi Arabia? Riyadh.",
           "An engineer should always measure twice and cut once, especially on a phone with limited memory.", "Tokenization splits text into subword units."],
    "ar": ["السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ وَبَرَكَاتُهُ", "مَرْحَبًا بِكُمْ فِي عَالَمِ الذَّكَاءِ الِاصْطِنَاعِيِّ", "تعلم الآلة على الهاتف الذكي ممكن بدون إنترنت",
           "ارتفع سعر النفط في الأسواق العالمية اليوم", "فاز الفريق بالمباراة بهدفين مقابل هدف واحد في الشوط الثاني",
           "الجامعة الإسلامية في المدينة المنورة تفتح باب القبول للطلاب الجدد", "قَالَ رَسُولُ اللَّهِ صَلَّى اللَّهُ عَلَيْهِ وَسَلَّمَ: إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ",
           "كتب الطالب رسالة طويلة إلى والده يشرح فيها ظروف الدراسة في الغربة", "وزارة الصحة تعلن عن حملة تطعيم جديدة ضد الأنفلونزا الموسمية", "ما هي عاصمة المملكة العربية السعودية؟",
           "أحب القهوة العربية مع التمر في الصباح الباكر", "الحاسوب هو آلة إلكترونية تعالج البيانات وفق مجموعة من التعليمات", "سافرنا إلى القاهرة ثم إلى الإسكندرية لزيارة المتحف والمكتبة الكبرى",
           "اللغة العربية من أقدم اللغات الحية وأكثرها انتشارا في العالم", "هل يمكنك مساعدتي في كتابة برنامج بلغة بايثون؟", "الرقم ١٢٣٤٥ و٦٧٨٩٠ في الجدول",
           "ظهرت نتائج الانتخابات مساء أمس وسط إقبال كبير من المواطنين", "الطقس اليوم معتدل مع هطول أمطار خفيفة في بعض المناطق الشمالية", "ﷲ أكبر ولله الحمد ﻻ إله إلا هو",
           "مُحَمَّدٌ وَعَلِيٌّ وَفَاطِمَةُ يَلْعَبُونَ فِي الْحَدِيقَةِ", "الذكاء الاصطناعي يساعد الأطباء في تشخيص الأمراض", "شركة تقنية جديدة تطلق هاتفاً بمعالج أسرع"],
    "fr": ["Bonjour le monde, comment allez-vous aujourd'hui ? Très bien, merci", "Les élèves étudient à l'école française près de Genève", "Où est la bibliothèque municipale ? Je voudrais un café crème",
           "Le cœur de la forêt était silencieux après l'été", "Ça fait longtemps qu'on n'a pas mangé des crêpes bretonnes"],
    "de": ["Größe Straße über Qualität", "Der schnelle braune Fuchs springt über den faulen Hund", "Käse und Würstchen schmecken gut in München", "Die Übung für Anfänger beginnt früh am Morgen"],
    "es": ["El niño come jalapeños en la mañana", "¿Dónde está la biblioteca? Mañana viajaremos a Sevilla", "La canción española es muy bonita, señor"],
    "ru": ["Привет, мир! Как дела сегодня?", "Машинное обучение на телефоне", "Москва является столицей России и крупнейшим городом страны", "Я люблю читать книги и пить чай по вечерам",
           "Нейронные сети обучаются на больших наборах данных", "Погода сегодня хорошая, мы пойдём гулять в парк"],
    "el": ["Γειά σου κόσμε", "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας", "Η μηχανική μάθηση λειτουργεί και σε κινητά τηλέφωνα", "Ωμέγα και μικρό μ, τιμή 5 Ω", "Καλημέρα, τι κάνεις σήμερα;"],
    "he": ["שלום עולם מה שלומך", "ירושלים היא בירת ישראל", "למידת מכונה על הטלפון הנייד אפשרית", "אני אוהב לקרוא ספרים בערב", "מזג האוויר היום נאה מאוד"],
    "hi": ["नमस्ते दुनिया, यह एक परीक्षण है", "भारत की राजधानी नई दिल्ली है", "मशीन लर्निंग मोबाइल फोन पर भी संभव है", "मुझे सुबह की चाय बहुत पसंद है", "आज मौसम बहुत अच्छा है"],
    "th": ["สวัสดีชาวโลก นี่คือการทดสอบ", "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย", "การเรียนรู้ของเครื่องบนโทรศัพท์มือถือเป็นไปได้", "ฉันชอบอ่านหนังสือในตอนเย็น"],
    "zh": ["今天天气很好，我们去公园散步。", "机器学习可以在手机上运行", "北京是中华人民共和国的首都", "我喜欢喝茶也喜欢读书", "人工智能正在改变我们的生活方式", "他昨天去了上海参加会议"],
    "ja": ["日本語のテキスト、これはテストです。", "東京は日本の首都であり最大の都市です", "機械学習は携帯電話でも実行できます", "私は毎朝コーヒーを飲みます", "今日は天気がとても良いですね"],
    "ko": ["한국어 텍스트입니다 안녕하세요", "서울은 대한민국의 수도입니다", "기계 학습은 휴대폰에서도 가능합니다"],
    "emoji": ["😀🎉 test 👨‍👩‍👧 flags 🇸🇦🇺🇸", "🔥🔥🔥 great 👍🏽", "❤️ love ☀️ sun", "🙂", "🤖 robots", "✅ done ❌ failed", "😂😂 lol 🙏", "🌍🚀 to the moon"],
    "code": ["def f(x):\n    return x ** 2  # square", "for (int i = 0; i < n; ++i) { sum += a[i] * b[i]; }", "SELECT name, COUNT(*) FROM users WHERE age > 21 GROUP BY name;",
             "import numpy as np\nx = np.zeros((3, 4), dtype=np.float32)", "<div class=\"box\"><a href=\"https://example.com/a?b=1&c=2\">link</a></div>", "{\"key\": [1, 2, 3], \"ok\": true}"],
}
ALLOWED_GROUPS = ("en", "ar", "emoji", "code")      # scripts the default prune keeps
POOL = {k: [w for s in v for w in (list(s) if k in ("zh", "ja", "th") else s.split())] for k, v in SENT.items()}


def _stdlib_english(n, rnd):
    import pydoc_data.topics as t
    lines = [l.strip() for v in t.topics.values() for l in v.split("\n") if 30 < len(l.strip()) < 160 and l.strip().isascii()]
    return [rnd.choice(lines) for _ in range(n)]


def pseudo_word(rnd, script):
    pool = POOL[script]
    if script in ("zh", "ja", "th"):
        return "".join(rnd.choice(pool) for _ in range(rnd.randint(2, 6)))
    r = rnd.random()
    if r < 0.5:
        return rnd.choice(pool)
    w = [rnd.choice(pool) for _ in range(rnd.randint(2, 3))]
    return "".join(x[rnd.randint(0, max(0, len(x) - 2)):][:rnd.randint(2, 5)] for x in w)


def pseudo_sentence(rnd, script, n=None):
    sep = "" if script in ("zh", "ja") else " "
    return sep.join(pseudo_word(rnd, script) for _ in range(n or rnd.randint(2, 8)))


def training_corpus(seed=1, n=4200):
    """~4700 lines: a third English / Arabic / mixed, the rest other scripts, so that 40-50 % of a 6000-token vocabulary is not English / Arabic."""
    rnd = random.Random(seed)
    lines = _stdlib_english(n // 8, rnd)
    scripts = ["fr", "de", "es", "ru", "ru", "ru", "el", "el", "he", "he", "hi", "hi", "th", "th", "zh", "zh", "zh", "ja", "ja", "ko", "ko", "emoji", "code"]
    for _ in range(n):
        r = rnd.random()
        if r < 0.06:
            lines.append(rnd.choice(SENT["en"]) + " " + pseudo_sentence(rnd, "ar"))     # mixed en / ar
        elif r < 0.20:
            lines.append(pseudo_sentence(rnd, "ar", rnd.randint(3, 10)))
        elif r < 0.25:
            lines.append(" ".join(str(rnd.randint(0, 99999)) for _ in range(rnd.randint(1, 4))) + " " + pseudo_sentence(rnd, "en"))
        else:
            sc = rnd.choice(scripts)
            lines.append(pseudo_sentence(rnd, sc) if sc not in ("emoji", "code") else rnd.choice(SENT[sc]))
    for k, v in SENT.items():
        lines += v * 3
    rnd.shuffle(lines)
    return lines


# characters inside the kept ranges whose NFKC / NFC image lies outside them (micro sign -> Greek mu, Ohm sign -> Greek Omega, ...):
# only the closure over the tokenizer's normaliser keeps these tokenising as before. Written as escapes on purpose.
NORM_SENSITIVE = "\u00b5\u00b2\u2122\u00bd\u2126\u2103\u2116\ufdf2\ufefb\u00aa"


def allowed_texts(rnd, n, extra=()):
    """Strings made only of English / Arabic / language-neutral characters (+ emoji): the ones that must tokenise as before."""
    out = []
    sources = SENT["en"] + SENT["ar"] + SENT["emoji"] + SENT["code"]
    letters = ("abcdefghijklmnopqrstuvwxyzABCXYZ0123456789 .,;:!?'\"()-_=+*/\n\t" + "ابتثجحخدذرزسشصضطظعغفقكلمنهويةىءآأإ" + "ًٌٍَُِّْ" + "٠١٢٣٤٥٦٧٨٩" + "😀🎉🔥👍" + "…—“”" + NORM_SENSITIVE)
    english = _stdlib_english(200, rnd)
    for i in range(n):
        r = rnd.random()
        if r < 0.15:
            out.append(rnd.choice(english))
        elif r < 0.30:
            out.append(pseudo_sentence(rnd, "ar", rnd.randint(1, 9)))
        elif r < 0.42:
            out.append(rnd.choice(SENT["en"]) + "\n" + rnd.choice(SENT["ar"]))        # mixed, newline
        elif r < 0.50:
            out.append(" ".join(rnd.choice(sources) for _ in range(rnd.randint(1, 3))))
        elif r < 0.56:
            out.append(" ".join(str(rnd.randint(0, 10 ** rnd.randint(1, 9))) for _ in range(rnd.randint(1, 5))))
        elif r < 0.62:
            out.append((" " * rnd.randint(0, 3)).join(rnd.choice(sources).split(" ")))
        elif r < 0.70 and extra:
            out.append(rnd.choice(extra).format(rnd.choice(english), pseudo_sentence(rnd, "ar", 3)))   # special tokens inside the text
        elif r < 0.78:
            out.append("\n\n".join(rnd.choice(english) for _ in range(rnd.randint(1, 3))) + "\t" + rnd.choice(SENT["emoji"]))
        else:
            out.append("".join(rnd.choice(letters) for _ in range(rnd.randint(1, 40))))
    for s in SENT["en"] + SENT["ar"] + SENT["emoji"] + SENT["code"]:
        out.append(s)
    return out


OTHER_TEXTS = [s for k in ("fr", "de", "es", "ru", "el", "he", "hi", "th", "zh", "ja", "ko") for s in SENT[k]] + ["mixed English 今天 and العربية Привет"]


# ---------------------------------------------------------------------------------------------------------------
# Tokenizer builders (tokenizers library; the files are written the way the hub repositories have them)
# ---------------------------------------------------------------------------------------------------------------
QWEN_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
LLAMA3_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def jread(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def jwrite(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def tread(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def bread(path):
    with open(path, "rb") as f:
        return f.read()


def added_decoder(tj):
    return {str(a["id"]): {"content": a["content"], "lstrip": a["lstrip"], "normalized": a["normalized"], "rstrip": a["rstrip"], "single_word": a["single_word"], "special": a["special"]}
            for a in tj["added_tokens"]}


def train_bytelevel(vocab_size, regex, specials_after, ignore_merges=False, nfc=False, seed=1, special_first=()):
    tok = Tokenizer(models.BPE())
    if nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(regex), behavior="isolated", invert=False),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=list(special_first), initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(training_corpus(seed), tr)
    return tok


def build_qwen_tokenizer(d, pad_rows=16, vocab=6000):
    """Qwen2.5 / Qwen3 layout: base vocabulary (specials AFTER it as added tokens), NFC normaliser, vocab.json + merges.txt."""
    os.makedirs(d, exist_ok=True)
    tok = train_bytelevel(vocab, QWEN_REGEX, None, nfc=True)
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>",
             "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>"]
    tok.add_special_tokens(names)
    extra = [AddedToken(t, special=False, normalized=False) for t in ["<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<think>", "</think>"]]
    tok.add_tokens(extra)
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)
    tj = jread(os.path.join(d, "tokenizer.json"))
    base = len(tj["model"]["vocab"])
    ids = {t: tok.token_to_id(t) for t in names}
    jdump({a["content"]: a["id"] for a in tj["added_tokens"]}, os.path.join(d, "added_tokens.json"))
    tmpl = "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    jdump({"add_prefix_space": False, "added_tokens_decoder": added_decoder(tj), "additional_special_tokens": names[1:], "bos_token": None, "chat_template": tmpl,
           "clean_up_tokenization_spaces": False, "eos_token": "<|im_end|>", "errors": "replace", "model_max_length": 131072, "pad_token": "<|endoftext|>", "split_special_tokens": False,
           "tokenizer_class": "Qwen2Tokenizer", "unk_token": None}, os.path.join(d, "tokenizer_config.json"))
    jdump({"additional_special_tokens": names[1:], "eos_token": {"content": "<|im_end|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False},
           "pad_token": {"content": "<|endoftext|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}}, os.path.join(d, "special_tokens_map.json"))
    return tok, ids, base + len(tj["added_tokens"]) + pad_rows


def build_llama3_tokenizer(d):
    """Llama-3 layout: tiktoken-style (ignore_merges), no vocab.json / merges.txt, reserved special tokens as added tokens, TemplateProcessing <|begin_of_text|>."""
    os.makedirs(d, exist_ok=True)
    tok = train_bytelevel(6000, LLAMA3_REGEX, None)
    tj = json.loads(tok.to_str())
    tj["model"]["ignore_merges"] = True
    tok = Tokenizer.from_str(json.dumps(tj))
    n_base = tok.get_vocab_size()
    head = ["<|begin_of_text|>", "<|end_of_text|>", "<|reserved_special_token_0|>", "<|reserved_special_token_1|>", "<|finetune_right_pad_id|>", "<|reserved_special_token_2|>",
            "<|start_header_id|>", "<|end_header_id|>", "<|eom_id|>", "<|eot_id|>", "<|python_tag|>"]
    specials = head + ["<|reserved_special_token_%d|>" % i for i in range(3, 3 + 245)]
    tok.add_special_tokens(specials)
    bos = tok.token_to_id("<|begin_of_text|>")
    tok.post_processor = processors.TemplateProcessing(single="<|begin_of_text|> $A", pair="<|begin_of_text|> $A <|begin_of_text|> $B:1", special_tokens=[("<|begin_of_text|>", bos)])
    tok.save(os.path.join(d, "tokenizer.json"))
    tj = jread(os.path.join(d, "tokenizer.json"))
    ids = {t: tok.token_to_id(t) for t in specials}
    jdump({"added_tokens_decoder": added_decoder(tj), "bos_token": "<|begin_of_text|>", "clean_up_tokenization_spaces": True, "eos_token": "<|eot_id|>", "model_input_names": ["input_ids", "attention_mask"],
           "model_max_length": 131072, "tokenizer_class": "PreTrainedTokenizerFast", "chat_template": "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"},
          os.path.join(d, "tokenizer_config.json"))
    jdump({"bos_token": {"content": "<|begin_of_text|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False},
           "eos_token": {"content": "<|eot_id|>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}}, os.path.join(d, "special_tokens_map.json"))
    return tok, ids, tok.get_vocab_size()


def build_gemma_tokenizer(d, n_unused=99, vocab=6400):
    """Gemma-3 layout (SentencePiece-style BPE): <pad> <eos> <bos> <unk> <mask> [multimodal] <unusedN> <start_of_turn> <end_of_turn> ... byte tokens,
    normaliser Replace ' ' -> U+2581, Split(' ') pre-tokenizer, byte fallback, the image tokens, HTML tags as plain added tokens and
    <image_soft_token> whose id lies BEYOND the embedding table (as in the 270M checkpoint)."""
    os.makedirs(d, exist_ok=True)
    head = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "[multimodal]"]
    unused = ["<unused%d>" % i for i in range(n_unused)]
    turns = ["<start_of_turn>", "<end_of_turn>"]
    unused_tail = ["<unused%d>" % i for i in range(n_unused, n_unused + 40)]
    bytes_ = ["<0x%02X>" % b for b in range(256)]
    images = ["<start_of_image>", "<end_of_image>"]
    html = ["<table>", "<caption>", "<thead>", "<tbody>", "<tr>", "<th>", "<td>", "</table>", "<h1>", "<h2>", "<strong>"]
    tok = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="merged_with_previous", invert=False)
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    specials = head + unused + turns + unused_tail + bytes_ + images + html
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=specials, show_progress=False)
    tok.train_from_iterator(training_corpus(1), tr)
    n_rows = tok.get_vocab_size()
    tok.add_special_tokens(["<image_soft_token>"])        # id == n_rows: beyond the table
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", pair="<bos> $A <bos> $B:1", special_tokens=[("<bos>", tok.token_to_id("<bos>"))])
    tok.save(os.path.join(d, "tokenizer.json"))
    tj = jread(os.path.join(d, "tokenizer.json"))
    # in the real file only the named tokens are 'special'; byte tokens are not added tokens at all
    keep_added = []
    for a in tj["added_tokens"]:
        if BYTE_RE.match(a["content"]):
            continue
        a["special"] = a["content"] in head + turns + images + ["<image_soft_token>"]
        keep_added.append(a)
    tj["added_tokens"] = keep_added
    jwrite(tj, os.path.join(d, "tokenizer.json"))
    ids = {t: tok.token_to_id(t) for t in head + turns + images + ["<image_soft_token>"]}
    chat = ("{{ bos_token }}{% for m in messages %}<start_of_turn>{{ 'model' if m['role'] == 'assistant' else m['role'] }}\n{{ m['content'] | trim }}<end_of_turn>\n{% endfor %}"
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
    jdump({"add_bos_token": True, "add_eos_token": False, "added_tokens_decoder": added_decoder(tj), "bos_token": "<bos>", "chat_template": chat, "clean_up_tokenization_spaces": False,
           "eos_token": "<eos>", "extra_special_tokens": {"boi_token": "<start_of_image>", "eoi_token": "<end_of_image>", "image_token": "<image_soft_token>"}, "model_max_length": 32768,
           "pad_token": "<pad>", "padding_side": "left", "sp_model_kwargs": None, "spaces_between_special_tokens": False, "tokenizer_class": "GemmaTokenizer", "unk_token": "<unk>", "use_default_system_prompt": False},
          os.path.join(d, "tokenizer_config.json"))
    jdump({"boi_token": "<start_of_image>", "bos_token": {"content": "<bos>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False},
           "eoi_token": "<end_of_image>", "eos_token": {"content": "<eos>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}, "image_token": "<image_soft_token>",
           "pad_token": {"content": "<pad>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}, "unk_token": {"content": "<unk>", "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}},
          os.path.join(d, "special_tokens_map.json"))
    jdump({"<image_soft_token>": ids["<image_soft_token>"]}, os.path.join(d, "added_tokens.json"))
    with open(os.path.join(d, "tokenizer.model"), "wb") as f:      # stale after pruning: must NOT be copied
        f.write(b"\x0a\x04fake sentencepiece model" * 10)
    return tok, ids, n_rows


BYTE_RE = re.compile(r"^<0x[0-9A-F]{2}>$")


def whisper_layout(languages):
    """The special tokens of multilingual Whisper, in the real order (all added tokens, after the byte-level BPE vocabulary)."""
    langs = [l for l in languages if l != "yue"]    # the 99 languages of tiny / base / small / medium / large-v1/v2
    head = ["<|endoftext|>", "<|startoftranscript|>"] + ["<|%s|>" % l for l in langs]
    tail = ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"]
    stamps = ["<|%.2f|>" % (i * 0.02) for i in range(1501)]
    return langs, head, tail, stamps


def build_whisper_tokenizer(d, languages, n_base=6000):
    """openai/whisper-tiny layout: byte-level BPE base vocabulary (vocab.json + merges.txt), then
    <|endoftext|> <|startoftranscript|> 99 languages <|translate|> <|transcribe|> <|startoflm|> <|startofprev|> <|nocaptions|> <|notimestamps|>
    then the 1501 timestamp tokens <|0.00|> .. <|30.00|> (plain added tokens)."""
    os.makedirs(d, exist_ok=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=True)
    tr = trainers.BpeTrainer(vocab_size=n_base, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(training_corpus(1), tr)
    langs, head, tail, stamps = whisper_layout(languages)
    specials = head + tail
    tok.add_special_tokens(specials)
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in stamps])
    eot = tok.token_to_id("<|endoftext|>")
    tok.post_processor = processors.TemplateProcessing(single="$A:0 <|endoftext|>:0", pair="$A:0 $B:1 <|endoftext|>:1", special_tokens=[("<|endoftext|>", eot)])
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)
    tj = jread(os.path.join(d, "tokenizer.json"))
    jdump({a["content"]: a["id"] for a in tj["added_tokens"]}, os.path.join(d, "added_tokens.json"))
    jdump({"add_prefix_space": False, "added_tokens_decoder": added_decoder(tj), "additional_special_tokens": specials, "bos_token": "<|endoftext|>", "clean_up_tokenization_spaces": True,
           "eos_token": "<|endoftext|>", "errors": "replace", "model_max_length": 1024, "pad_token": "<|endoftext|>", "processor_class": "WhisperProcessor", "return_attention_mask": False,
           "tokenizer_class": "WhisperTokenizer", "unk_token": "<|endoftext|>"}, os.path.join(d, "tokenizer_config.json"))
    sp = lambda c: {"content": c, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False}
    jdump({"additional_special_tokens": [sp(t) for t in specials], "bos_token": sp("<|endoftext|>"), "eos_token": sp("<|endoftext|>"), "pad_token": sp("<|endoftext|>"), "unk_token": sp("<|endoftext|>")},
          os.path.join(d, "special_tokens_map.json"))
    jdump({"accessorise": "accessorize", "analogue": "analog", "colour": "color"}, os.path.join(d, "normalizer.json"))
    jdump({"chunk_length": 30, "feature_extractor_type": "WhisperFeatureExtractor", "feature_size": 80, "hop_length": 160, "n_fft": 400, "n_samples": 480000, "nb_max_frames": 3000,
           "padding_side": "right", "padding_value": 0.0, "processor_class": "WhisperProcessor", "return_attention_mask": False, "sampling_rate": 16000}, os.path.join(d, "preprocessor_config.json"))
    ids = {t: tok.token_to_id(t) for t in specials}
    return tok, ids, tok.get_vocab_size(), langs, stamps


def build_wordpiece_tokenizer(d, cased=True, vocab_size=6000, with_decoder=True):
    """bert-base-multilingual-cased / distilbert-base-multilingual-cased layout: [PAD]=0, [unused1..99], [UNK]=100, [CLS], [SEP], [MASK];
    only the five real special tokens are added_tokens; vocab.txt next to tokenizer.json."""
    os.makedirs(d, exist_ok=True)
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=False if cased else None, lowercase=not cased)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece(prefix="##")
    specials = ["[PAD]"] + ["[unused%d]" % i for i in range(1, 100)] + ["[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tr = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=specials, continuing_subword_prefix="##", show_progress=False)
    tok.train_from_iterator(training_corpus(1), tr)
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]",
                                                       special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)
    tj = jread(os.path.join(d, "tokenizer.json"))
    five = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
    tj["added_tokens"] = [a for a in tj["added_tokens"] if a["content"] in five]
    jwrite(tj, os.path.join(d, "tokenizer.json"))
    cfg = {"do_lower_case": not cased, "model_max_length": 512, "tokenizer_class": "BertTokenizer"}
    if with_decoder:
        cfg["added_tokens_decoder"] = added_decoder(tj)
    jdump(cfg, os.path.join(d, "tokenizer_config.json"))
    jdump({"unk_token": "[UNK]", "sep_token": "[SEP]", "pad_token": "[PAD]", "cls_token": "[CLS]", "mask_token": "[MASK]"}, os.path.join(d, "special_tokens_map.json"))
    return tok, {t: tok.token_to_id(t) for t in five}, tok.get_vocab_size()


def build_xlmr_tokenizer(d, vocab_size=6000, pad_rows=0):
    """xlm-roberta / multilingual-e5-small layout: SentencePiece Unigram trained with the real sentencepiece library, converted the way
    transformers does (<s> <pad> </s> <unk> + pieces[3:] + <mask>, unk_id 3), the Precompiled charsmap of that model in the normaliser."""
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    os.makedirs(d, exist_ok=True)
    corpus_file = os.path.join(d, "_corpus.txt")
    with open(corpus_file, "w", encoding="utf-8") as f:
        f.write("\n".join(training_corpus(1)))
    spm.SentencePieceTrainer.train(input=corpus_file, model_prefix=os.path.join(d, "sentencepiece.bpe"), vocab_size=vocab_size, model_type="unigram", character_coverage=1.0,
                                   unk_id=0, bos_id=1, eos_id=2, pad_id=-1, num_threads=4, minloglevel=2)
    os.remove(corpus_file)
    os.remove(os.path.join(d, "sentencepiece.bpe.vocab"))
    proto = pb.ModelProto()
    proto.ParseFromString(bread(os.path.join(d, "sentencepiece.bpe.model")))
    charsmap = proto.normalizer_spec.precompiled_charsmap
    vocab = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)] + [(p.piece, p.score) for p in list(proto.pieces)[3:]] + [("<mask>", 0.0)]
    tok = Tokenizer(models.Unigram(vocab, unk_id=3, byte_fallback=False))
    tok.normalizer = normalizers.Sequence([normalizers.Precompiled(bytes(charsmap)), normalizers.Replace(Regex(" {2,}"), " ")])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    tok.add_special_tokens([AddedToken("<s>", special=True, normalized=False), AddedToken("<pad>", special=True, normalized=False), AddedToken("</s>", special=True, normalized=False),
                            AddedToken("<unk>", special=True, normalized=False), AddedToken("<mask>", special=True, normalized=False, lstrip=True)])
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                       special_tokens=[("<s>", tok.token_to_id("<s>")), ("</s>", tok.token_to_id("</s>"))])
    tok.save(os.path.join(d, "tokenizer.json"))
    mask = {"content": "<mask>", "lstrip": True, "normalized": True, "rstrip": False, "single_word": False, "special": True}
    jdump({"bos_token": "<s>", "clean_up_tokenization_spaces": True, "cls_token": "<s>", "eos_token": "</s>", "mask_token": mask, "model_max_length": 512, "pad_token": "<pad>", "sep_token": "</s>",
           "tokenizer_class": "XLMRobertaTokenizer", "unk_token": "<unk>"}, os.path.join(d, "tokenizer_config.json"))
    jdump({"bos_token": "<s>", "cls_token": "<s>", "eos_token": "</s>", "mask_token": mask, "pad_token": "<pad>", "sep_token": "</s>", "unk_token": "<unk>"}, os.path.join(d, "special_tokens_map.json"))
    return tok, {t: tok.token_to_id(t) for t in ("<s>", "<pad>", "</s>", "<unk>", "<mask>")}, tok.get_vocab_size() + pad_rows
