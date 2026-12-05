#!/usr/bin/env python3
"""Writes a synthetic XLM-R sized Unigram tokenizer.json (250,002 pieces) for load-time / memory / speed measurements.

  python3 scripts/gen_synthetic_unigram.py OUT_DIR [--pretty]      (needs tests/data/unigram_tiny for its ~240 KB charsmap)

The pieces are random but plausible (Latin, Arabic, Cyrillic, CJK syllable-like strings, with and without the leading U+2581,
scores sorted descending with 17-digit float32 decimal forms like the real files); the structure is the real one: <s> <pad> </s>
<unk> first, Sequence[Precompiled, Replace], Metaspace, TemplateProcessing, <mask> last. Compact output is about 9 MB, --pretty
(2-space indent, every vocabulary entry spread over lines like multilingual-e5-small's file) about 17 MB.
"""
import json, os, random, struct, sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
N = 250002


def main():
    out_dir = sys.argv[1]
    pretty = "--pretty" in sys.argv
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(ROOT, "tests", "data", "unigram_tiny", "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    rnd = random.Random(2024)
    alphabets = [("abcdefghijklmnopqrstuvwxyz", 10), ("ابتثجحخدذرزسشصضطظعغفقكلمنهوي", 3), ("абвгдежзийклмнопрстуфхцчшщыэюя", 2),
                 ("éèêëñüöäßçøåáíóúãõ", 1), ("0123456789", 1), ("".join(chr(c) for c in range(0x4E00, 0x4E00 + 3000)), 3),
                 ("".join(chr(c) for c in range(0x3041, 0x3097)), 1), ("".join(chr(c) for c in range(0xAC00, 0xAC00 + 800)), 1),
                 ("".join(chr(c) for c in range(0x0915, 0x0939)), 1)]
    chars, weights = zip(*alphabets)
    seen = set()
    pieces = []
    while len(pieces) < N - 5:
        alpha = rnd.choices(chars, weights)[0]
        n = min(8, 1 + int(rnd.expovariate(0.45)))
        p = "".join(rnd.choice(alpha) for _ in range(n))
        if rnd.random() < 0.6:
            p = "▁" + p
        if p not in seen:
            seen.add(p)
            pieces.append(p)
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]]
    for i, p in enumerate(pieces):
        vocab.append([p, f32(-(2.4 + 14.0 * (i / len(pieces)) ** 0.9))])
    vocab.append(["<mask>", 0.0])
    assert len(vocab) == N
    tj["model"]["vocab"] = vocab
    for t in tj["added_tokens"]:
        if t["content"] == "<mask>":
            t["id"] = N - 1
    path = os.path.join(out_dir, "tokenizer.json")
    with open(path, "w", encoding="utf-8") as f:
        if pretty:
            json.dump(tj, f, ensure_ascii=False, indent=2)
        else:
            json.dump(tj, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote %s: %d pieces, %.1f MB" % (path, len(vocab), os.path.getsize(path) / 1e6))


if __name__ == "__main__":
    main()
