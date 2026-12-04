#!/usr/bin/env python3
"""Compares aic_lora's byte-level BPE tokenizer with Hugging Face `tokenizers` on tricky text.

Usage: python3 scripts/check_tokenizer.py [MODEL_DIR]
  With a model directory (config + tokenizer.json + vocab.json + merges.txt, e.g. SmolLM2) the real tokenizer is checked.
  Without one, a byte-level BPE with the same pre-tokenizer (individual digits + GPT-2 regex) is trained on a small
  corpus, so the pre-tokenization rules (letters / numbers / marks / whitespace / contractions) are still compared.
"""
import json, os, random, subprocess, sys, tempfile, unicodedata

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

AIC = os.environ.get("AIC_LORA", os.path.join(os.path.dirname(__file__), "..", "build", "aic_lora"))

TESTS = [
    "Hello world", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\r\n\r\nmixed", "don't won't I'm they're we've she'll he'd",
    "DON'T SHOULDN'T", "x = 3.14159 + 42 * (7 - 0)", "year 2024-12-04, 12:30:45", "a  b   c    d", " ", "  ", "\n\n", "",
    "مرحبا بالعالم، كيف حالك اليوم؟", "السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ", "الرقم ١٢٣٤٥ و 6789", "عدد 5 كتب و١٠ أقلام",
    "日本語のテキスト、これはテストです。", "한국어 텍스트입니다", "Привет, мир! Как дела?", "नमस्ते दुनिया, यह एक परीक्षण है", "ภาษาไทยทดสอบ",
    "emoji 😀🎉 test 👨‍👩‍👧 flags 🇸🇦", "café naïve résumé Zürich", "½ ² ³ ⅷ Ⅻ ①②③", "price: $1,234.56 €99 £5 ¥100", "#hashtag @user http://example.com/a?b=c&d=e",
    "def f(x):\n    return x**2  # square\n", "<|endoftext|>text after special", "before <|endoftext|> after", "a b c　d", "é combining ä",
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

def build_reference(workdir):
    corpus = [t for t in TESTS if t and "<|" not in t] + random_strings(600, seed=3)
    corpus += ["the quick brown fox jumps over the lazy dog " * 5, "مرحبا بالعالم " * 20, "def foo(bar): return bar + 1\n" * 10]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=1500, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, tr)
    tok.model.save(workdir)  # vocab.json + merges.txt
    return tok

def main():
    model_dir = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory() as tmp:
        if model_dir:
            ref = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json")); d = model_dir
        else:
            ref = build_reference(tmp); d = tmp
        tests = TESTS + random_strings(3000, seed=11)
        # sanity: every string must also round-trip through HF
        with open(os.path.join(tmp, "tests.json"), "w") as f:
            json.dump(tests, f)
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
        sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
