#!/usr/bin/env python3
"""Compares aic_lora's byte-level BPE tokenizer with Hugging Face `tokenizers` on tricky text.

Usage: python3 scripts/check_tokenizer.py [MODEL_DIR | --qwen]
(No Python `tokenizers`, e.g. on Termux? `sh scripts/check_tokenizer.sh MODEL_DIR` does the same check with Node.)
  A SentencePiece-Unigram folder (XLM-R family: multilingual-e5-small, paraphrase-multilingual-MiniLM-L12-v2; only tokenizer.json
  is read) works the same way; it is also compared with <s> ids </s> truncated to 16 (aic_lora tokenize --for-model 16), and the
  hard strings of tests/data/unigram_tiny/golden.json are added. `python3 scripts/diff_unigram.py MODEL_DIR` is the larger test.
  --qwen: synthetic reference with the Qwen2 pre-tokenizer regex (no NFC normaliser) and added special tokens.
  With a model directory (config + tokenizer.json + vocab.json + merges.txt, e.g. SmolLM2) the real tokenizer is checked.
  Without one, a byte-level BPE with the same pre-tokenizer (individual digits + GPT-2 regex) is trained on a small
  corpus, so the pre-tokenization rules (letters / numbers / marks / whitespace / contractions) are still compared.
"""
import json, os, random, subprocess, sys, tempfile, unicodedata

try:
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, decoders, trainers
except ImportError:
    sys.exit("The Python package `tokenizers` is missing (it needs a Rust toolchain on Termux).\n"
             "Use the Node version instead:  pkg install nodejs && sh scripts/check_tokenizer.sh MODEL_DIR")

def _find_aic():
    # scripts/aic.sh builds into $TMPDIR/aicplus-build (Termux: run `sh scripts/aic.sh power` once to build it)
    cands = [os.environ.get("AIC_LORA"), os.path.join(os.environ.get("TMPDIR", "/tmp"), "aicplus-build", "aic_lora"),
             os.path.join(os.path.dirname(__file__), "..", "build", "aic_lora")]
    for c in cands:
        if c and os.path.exists(c):
            return c
    sys.exit("aic_lora is not built: run `sh scripts/aic.sh power` first (or set AIC_LORA=/path/to/aic_lora)")

AIC = _find_aic()

TESTS = [
    "Hello world", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\r\n\r\nmixed", "don't won't I'm they're we've she'll he'd",
    "DON'T SHOULDN'T", "x = 3.14159 + 42 * (7 - 0)", "year 2024-12-04, 12:30:45", "a  b   c    d", " ", "  ", "\n\n", "",
    "مرحبا بالعالم، كيف حالك اليوم؟", "السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ", "الرقم ١٢٣٤٥ و 6789", "عدد 5 كتب و١٠ أقلام",
    "日本語のテキスト、これはテストです。", "한국어 텍스트입니다", "Привет, мир! Как дела?", "नमस्ते दुनिया, यह एक परीक्षण है", "ภาษาไทยทดสอบ",
    "emoji 😀🎉 test 👨‍👩‍👧 flags 🇸🇦", "café naïve résumé Zürich", "½ ² ³ ⅷ Ⅻ ①②③", "price: $1,234.56 €99 £5 ¥100", "#hashtag @user http://example.com/a?b=c&d=e",
    "def f(x):\n    return x**2  # square\n", "<|endoftext|>text after special", "before <|endoftext|> after", "a b c　d", "é combining ä",
    "I'M can't WE'LL they'RE 'S ''s hello 'RE", "\n\n\nfoo", "a\r\nb", " \n ", "hello\n\n world", "(hello", "x(y", ".\n\n", "word  \nword", "  \t x", "٣٤", "123abc4",
    "!\n\nhello", "  \n\n  x", "a\u00a0b\u2003c", "tab\tword", "-\nx", "عَلَيْكُمْ", "(مرحبا) [العالم]", "<|im_start|>user\nمرحبا<|im_end|>\n<|im_start|>assistant\n",
    "end.\n\nNew paragraph... ok?! (yes) [no] {maybe}", "---===***", "'quoted' \"double\" `tick`", "snake_case camelCase kebab-case", "tab\t\tdouble", "x\n y\n  z\n   w",
]

def random_strings(n, seed=7):
    rnd = random.Random(seed)
    pools = ["abcdefghijklmnopqrstuvwxyz", "ABCXYZ", "0123456789", " " * 4 + "\n\t", ".,;:!?'\"()-_=+*/", "ابتثجحخدذرزسشصضطظعغفقكلمنهوي", "ًٌٍَُِّْ", "٠١٢٣٤٥٦٧٨٩",
             "éèêëñüöäßçø", "日本語中文字", "😀🎉🔥", "αβγδεζ", "  　"]
    out = []
    for _ in range(n):
        out.append("".join(rnd.choice(rnd.choice(pools)) for _ in range(rnd.randint(1, 40))))
    return out

QWEN_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

def build_reference(workdir, qwen=False):
    corpus = [t for t in TESTS if t and "<|" not in t] + random_strings(600, seed=3)
    corpus += ["the quick brown fox jumps over the lazy dog " * 5, "مرحبا بالعالم " * 20, "def foo(bar): return bar + 1\n" * 10]
    tok = Tokenizer(models.BPE())
    if qwen:
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_REGEX), behavior="isolated", invert=False),
                                                     pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    else:
        tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
        specials = ["<|endoftext|>"]
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=1500, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, tr)
    tok.model.save(workdir)  # vocab.json + merges.txt
    tok.save(os.path.join(workdir, "tokenizer.json"))  # the loader reads the pre-tokenizer style and added tokens from here
    return tok

def main():
    qwen = "--qwen" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model_dir = args[0] if args else None
    with tempfile.TemporaryDirectory() as tmp:
        if model_dir:
            ref = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")); d = model_dir
        else:
            ref = build_reference(tmp, qwen); d = tmp
        ref.no_truncation()  # XLM-R's tokenizer.json asks for max_length 128; we compare the plain ids
        unigram = type(ref.model).__name__ == "Unigram"
        tests = TESTS + random_strings(3000, seed=11)
        if unigram:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "unigram_tiny", "golden.json"), encoding="utf-8") as f:
                tests += [c["text"] for c in json.load(f)["cases"]]
        # sanity: every string must also round-trip through HF
        with open(os.path.join(tmp, "tests.json"), "w", encoding="utf-8") as f:
            json.dump(tests, f, ensure_ascii=False)
        res = subprocess.run([AIC, "tokenize", "--model", d, "--text", os.path.join(tmp, "tests.json")], capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stderr); sys.exit(2)
        lines = res.stdout.split("\n")
        bad = 0
        for i, t in enumerate(tests):
            mine = [int(x) for x in lines[i].split()]
            theirs = ref.encode(t, add_special_tokens=False).ids
            if mine != theirs:
                bad += 1
                if bad <= 12:
                    print("MISMATCH", repr(t)); print("  ours  ", mine); print("  hf    ", theirs)
        print("%d/%d strings identical to Hugging Face" % (len(tests) - bad, len(tests)))
        if unigram:  # <s> ids </s>, truncation max_length=16 like the model would be fed
            res = subprocess.run([AIC, "tokenize", "--model", d, "--text", os.path.join(tmp, "tests.json"), "--for-model", "16"], capture_output=True, text=True)
            if res.returncode != 0:
                print(res.stderr); sys.exit(2)
            ref.enable_truncation(16)
            bad2 = sum([int(x) for x in ln.split()] != ref.encode(t).ids for ln, t in zip(res.stdout.split("\n"), tests))
            print("%d/%d strings identical to Hugging Face with <s> </s> and max_length 16" % (len(tests) - bad2, len(tests)))
            bad += bad2
        sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
