#!/usr/bin/env python3
"""Differential test of io/wordpiece.cpp against Hugging Face's Rust `tokenizers` (needs the reference venv and a C++ compiler):

    /opt/aic_ref/bin/python scripts/diff_wordpiece.py                 (every committed variant, seeds 1-3, 5000 strings per seed)
    /opt/aic_ref/bin/python scripts/diff_wordpiece.py --strings 20000 --seeds 1 2 3 4 5
    /opt/aic_ref/bin/python scripts/diff_wordpiece.py uncased arabic  (only these variants)
    /opt/aic_ref/bin/python scripts/diff_wordpiece.py --no-big --no-allcp

For each tokenizer folder in tests/data/wordpiece_* (and temporary extra ones: NFC / Strip normalizers, and a ~30k-entry vocabulary trained on
a synthetic corpus) it checks, with ids from Rust `tokenizers` as the reference and 0 mismatches required:
  * random strings: random mixes of every category in make_wordpiece_fixture.py (Arabic with/without tashkeel, presentation forms, Arabic-Indic digits,
    full-width Latin, accented Latin NFC/NFD, ligatures, CJK + Latin, emoji, punctuation runs, controls, tabs/newlines/nbsp/zero-width, words > 100
    characters, unknown words, [MASK] inside text, combining-mark sequences in random order, Hangul jamo ...);
  * EVERY Unicode code point (all 1,112,000 scalar values), alone, between ASCII letters and after a letter: this is what catches a table
    that is wrong for a single character;
  * random byte strings (mostly invalid UTF-8) against Python's errors="replace";
  * sentence pairs with random truncation lengths (the longest-first rule), and encode_for_model;
  * transformers' BertTokenizerFast on a sample, for the BertNormalizer variants.
The C++ side is a tiny driver compiled from io/wordpiece.cpp + io/json.cpp, so the check also runs where the full build is not available.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import make_wordpiece_fixture as mk  # noqa: E402
from tokenizers import Tokenizer, normalizers  # noqa: E402

DRIVER = r'''
#include <cstdio>
#include <iostream>
#include <string>
#include "io/json.h"
#include "io/wordpiece.h"
using namespace aic::io;
static void line(const std::vector<int>& v) { for (size_t i = 0; i < v.size(); ++i) std::printf(i ? " %d" : "%d", v[i]); std::printf("\n"); }
static std::string utf8(unsigned c) { return wp::u32_to_utf8(std::u32string(1, c)); }
int main(int argc, char** argv) {
  if (argc < 3) return 2;
  try {
    WordPieceTokenizer t = WordPieceTokenizer::from_dir(argv[1]);
    const std::string mode = argv[2];
    if (mode == "json") {
      for (const Json& s : parse_json(read_file(argv[3])).a) { try { line(t.encode(s.s)); } catch (const std::exception& e) { std::printf("ERR %s\n", e.what()); } }
    } else if (mode == "hex") {
      std::ifstream f(argv[3]); std::string h;
      while (std::getline(f, h)) { std::string b; for (size_t i = 0; i + 1 < h.size(); i += 2) b += static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16)); try { line(t.encode(b)); } catch (const std::exception& e) { std::printf("ERR %s\n", e.what()); } }
    } else if (mode == "allcp") {  // three strings per scalar value: alone, between letters, after a letter
      for (unsigned c = std::stoul(argv[3]); c < std::stoul(argv[4]); ++c) {
        if (c >= 0xD800 && c <= 0xDFFF) continue;
        const std::string u = utf8(c);
        for (const std::string& s : {u, "x" + u + "y", "e" + u}) { try { line(t.encode(s)); } catch (const std::exception& e) { std::printf("ERR %s\n", e.what()); } }
      }
    } else if (mode == "pairs") {  // [[a, b, max_len], ...] -> ids line, type_ids line, single-sequence line
      for (const Json& p : parse_json(read_file(argv[3])).a) {
        try {
          std::vector<int> types;
          line(t.encode_pair_for_model(p.a[0].s, p.a[1].s, static_cast<int>(p.a[2].n), &types));
          line(types);
          line(t.encode_for_model(p.a[0].s, static_cast<int>(p.a[2].n)));
        } catch (const std::exception& e) { std::printf("ERR %s\nERR\nERR\n", e.what()); }
      }
    }
  } catch (const std::exception& e) { std::fprintf(stderr, "driver: %s\n", e.what()); return 1; }
  return 0;
}
'''


def build_driver(tmp):
    src = os.path.join(tmp, "driver.cpp")
    with open(src, "w") as f:
        f.write("#include <fstream>\n" + DRIVER)
    exe = os.path.join(tmp, "wp_driver")
    cxx = os.environ.get("CXX") or ("clang++" if subprocess.call(["which", "clang++"], stdout=subprocess.DEVNULL) == 0 else "g++")
    cmd = [cxx, "-std=c++20", "-O2", "-I" + ROOT, src, os.path.join(ROOT, "io", "wordpiece.cpp"), os.path.join(ROOT, "io", "json.cpp"), "-o", exe]
    subprocess.check_call(cmd)
    return exe


def run(exe, d, mode, *args):
    r = subprocess.run([exe, d, mode, *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        sys.exit("driver failed on %s: %s" % (d, r.stderr))
    return r.stdout.split("\n")[:-1]


def parse(line):
    return line if line.startswith("ERR") else [int(x) for x in line.split()]


def show(s):
    return repr(s) + "  [" + " ".join("U+%04X" % ord(c) for c in s[:12]) + ("..." if len(s) > 12 else "") + "]"


class Tally:
    def __init__(self):
        self.n = self.bad = 0
        self.examples = []

    def add(self, ok, info):
        self.n += 1
        if not ok:
            self.bad += 1
            if len(self.examples) < 6:
                self.examples.append(info)


def reference(d):
    t = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    t.no_truncation()
    t.no_padding()
    return t


def check_random(exe, d, tok, seeds, n, tmp):
    tally = Tally()
    for seed in seeds:
        rnd = random.Random(seed * 1000003 + 17)
        strings = [mk.random_string(rnd) for _ in range(n)]
        path = os.path.join(tmp, "strings.json")
        with open(path, "w") as f:
            json.dump(strings, f)
        want = [e.ids for e in tok.encode_batch(strings, add_special_tokens=False)]
        got = [parse(x) for x in run(exe, d, "json", path)]
        assert len(got) == len(strings)
        for s, w, g in zip(strings, want, got):
            tally.add(w == g, "%s\n      ours %s\n      hf   %s" % (show(s), g, w))
    return tally


def check_allcp(exe, d, tok, tmp):
    tally = Tally()
    step = 0x20000
    for lo in range(0, 0x110000, step):
        hi = min(lo + step, 0x110000)
        strings = []
        for c in range(lo, hi):
            if 0xD800 <= c <= 0xDFFF:
                continue
            u = chr(c)
            strings += [u, "x" + u + "y", "e" + u]
        want = [e.ids for e in tok.encode_batch(strings, add_special_tokens=False)]
        got = [parse(x) for x in run(exe, d, "allcp", str(lo), str(hi))]
        assert len(got) == len(strings), (len(got), len(strings))
        for s, w, g in zip(strings, want, got):
            tally.add(w == g, "%s\n      ours %s\n      hf   %s" % (show(s), g, w))
    return tally


def check_bytes(exe, d, tok, tmp, n=4000):
    tally = Tally()
    rnd = random.Random(99)
    raws = []
    for _ in range(n):
        parts = []
        for _ in range(rnd.randint(1, 8)):
            r = rnd.random()
            if r < 0.4:
                parts.append(bytes(rnd.randrange(256) for _ in range(rnd.randint(1, 4))))
            elif r < 0.6:
                parts.append(rnd.choice(["é", "ك", "😀", "你", "́", "[MASK]"]).encode()[: rnd.randint(1, 4)])
            else:
                parts.append(mk.fragment(rnd).encode("utf-8", "surrogatepass"))
        raws.append(b"".join(parts))
    path = os.path.join(tmp, "hex.txt")
    with open(path, "w") as f:
        f.write("\n".join(r.hex() for r in raws) + "\n")
    texts = [r.decode("utf-8", errors="replace") for r in raws]
    want = [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    got = [parse(x) for x in run(exe, d, "hex", path)]
    for r, w, g in zip(raws, want, got):
        tally.add(w == g, "%s\n      ours %s\n      hf   %s" % (r.hex(), g, w))
    return tally


def check_pairs(exe, d, name, tmp, n=1500):
    tally = Tally()
    rnd = random.Random(31)
    words = mk.EN_WORDS
    cases = []
    for _ in range(n):
        def seq():
            k = rnd.choice([0, 1, 2, 3, 5, 8, 12, 30, 60])
            return " ".join(rnd.choice(words) for _ in range(k))
        cases.append([seq(), seq(), rnd.choice([1, 2, 3, 4, 5, 6, 7, 9, 12, 20, 33, 64])])
    # exact-length cases around the truncation boundary
    for la in range(0, 9):
        for lb in range(0, 9):
            for m in (3, 5, 6, 8, 9):
                cases.append([" ".join(["hello"] * la), " ".join(["world"] * lb), m])
    path = os.path.join(tmp, "pairs.json")
    with open(path, "w") as f:
        json.dump(cases, f)
    lines = run(exe, d, "pairs", path)
    assert len(lines) == 3 * len(cases)
    for i, (a, b, m) in enumerate(cases):
        t = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        t.no_padding()
        t.enable_truncation(m)
        e = t.encode(a, b)
        single = t.encode(a)
        ours = (parse(lines[3 * i]), parse(lines[3 * i + 1]), parse(lines[3 * i + 2]))
        # [CLS]/[SEP] cannot be dropped: below 3 (pair) / 2 (single) positions tokenizers itself is not defined, skip those lengths
        specials_pair, specials_single = 3, 2
        ok_pair = m < specials_pair or ours[0] == e.ids and ours[1] == e.type_ids
        ok_single = m < specials_single or ours[2] == single.ids
        tally.add(ok_pair and ok_single, "pair %r | %r max_len %d\n      ours %s\n      hf   %s %s" % (a[:40], b[:40], m, ours[:2], e.ids, e.type_ids))
    return tally


def check_hf_fast(tok_dir, strings):
    try:
        hf = mk.hf_fast(tok_dir)
    except Exception as e:  # noqa: BLE001
        return "BertTokenizerFast not available: %s" % e
    ref = reference(tok_dir)
    bad = 0
    for s in strings:
        if hf(s, add_special_tokens=False)["input_ids"] != ref.encode(s, add_special_tokens=False).ids:
            bad += 1
    return "BertTokenizerFast == tokenizers on %d/%d strings" % (len(strings) - bad, len(strings))


def extra_variants(tmp):
    """Folders that are not committed: more normalizer shapes and a large vocabulary."""
    out = {}
    mk.VARIANTS["nfc_lower"] = dict(corpus="en", normalizer=lambda: normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()]), cfg=None)
    mk.VARIANTS["strip_nfd"] = dict(corpus="ar", normalizer=lambda: normalizers.Sequence([normalizers.Strip(), normalizers.NFD(), normalizers.StripAccents()]), cfg=None)
    mk.VARIANTS["bert_chinese_off"] = dict(corpus="en", normalizer=lambda: normalizers.BertNormalizer(clean_text=False, handle_chinese_chars=False, strip_accents=True, lowercase=False), cfg=None)
    for name in ("nfc_lower", "strip_nfd", "bert_chinese_off"):
        d = os.path.join(tmp, "wordpiece_" + name)
        os.makedirs(d)
        mk.train(name).save(os.path.join(d, "tokenizer.json"))
        out[name] = d
    return out


def big_variant(tmp, vocab=30000):
    """A ~30k vocabulary trained on a synthetic corpus (random syllable words, English text, Arabic text)."""
    from tokenizers import Tokenizer as T, decoders, models, pre_tokenizers, processors, trainers
    rnd = random.Random(2024)
    syl = ["ka", "to", "mi", "ra", "sen", "lu", "ber", "ing", "tion", "ex", "pro", "con", "al", "ment", "ous", "ly", "re", "de", "st", "ch", "th", "qu", "oo", "ea", "ai", "ph", "gr", "ty"]
    corpus = []
    for _ in range(150000):
        corpus.append(" ".join("".join(rnd.choice(syl) for _ in range(rnd.randint(1, 4))) for _ in range(rnd.randint(3, 10))))
    corpus += mk.english_corpus(rnd, 3000) + mk.arabic_corpus(rnd, 6000) + ["café Zürich ÅNGSTRÖM 你好 日本語 😀 ٠١٢ ﻣﺮﺣﺒﺎ"] * 50
    tok = T(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(corpus, trainers.WordPieceTrainer(vocab_size=vocab, min_frequency=2, special_tokens=mk.SPECIALS, limit_alphabet=1000, continuing_subword_prefix="##"))
    # real BERT files always carry the [CLS] / [SEP] template (a file without one gets the BERT convention from io/wordpiece.cpp instead, which is not what tokenizers does)
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
                                                       special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    tok.decoder = decoders.WordPiece(prefix="##", cleanup=True)
    d = os.path.join(tmp, "wordpiece_big")
    os.makedirs(d)
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)
    json.dump({"do_lower_case": True}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    return d, tok.get_vocab_size()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="*")
    ap.add_argument("--strings", type=int, default=5000, help="random strings per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--no-big", action="store_true")
    ap.add_argument("--no-extra", action="store_true")
    ap.add_argument("--no-allcp", action="store_true")
    args = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="aic_wp_diff_", dir=os.environ.get("TMPDIR"))
    exe = build_driver(tmp)
    dirs = {}
    data = os.path.join(ROOT, "tests", "data")
    for n in sorted(os.listdir(data)):
        if n.startswith("wordpiece_"):
            dirs[n[len("wordpiece_"):]] = os.path.join(data, n)
    if not args.no_extra:
        dirs.update(extra_variants(tmp))
    if not args.no_big:
        d, n = big_variant(tmp)
        dirs["big(%dk)" % (n // 1000)] = d
    if args.variants:
        dirs = {k: v for k, v in dirs.items() if k in args.variants or k.split("(")[0] in args.variants}
    failures = 0
    total_random = total_cp = 0
    for name, d in dirs.items():
        tok = reference(d)
        parts = []
        for label, fn in (("random", lambda: check_random(exe, d, tok, args.seeds, args.strings, tmp)),
                          ("all code points", lambda: check_allcp(exe, d, tok, tmp) if not args.no_allcp else None),
                          ("invalid UTF-8", lambda: check_bytes(exe, d, tok, tmp)),
                          ("pairs/for_model", lambda: check_pairs(exe, d, name, tmp))):
            t = fn()
            if t is None:
                continue
            parts.append("%s %d/%d" % (label, t.n - t.bad, t.n))
            if label == "random":
                total_random += t.n
            if label == "all code points":
                total_cp += t.n
            if t.bad:
                failures += t.bad
                print("MISMATCHES in %s / %s: %d of %d" % (name, label, t.bad, t.n))
                for ex in t.examples:
                    print("    " + ex)
        extra = ""
        if name in mk.MAIN and os.path.isdir(d):
            rnd = random.Random(5)
            extra = "; " + check_hf_fast(d, [mk.random_string(rnd) for _ in range(1500)])
        print("%-18s vocab %-6d %s%s" % (name, tok.get_vocab_size(), "  |  ".join(parts), extra))
        sys.stdout.flush()
    print("\n%d tokenizers, %d random strings and %d code-point strings compared, %d mismatches" % (len(dirs), total_random, total_cp, failures))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
