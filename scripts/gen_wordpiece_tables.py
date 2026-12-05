#!/usr/bin/env python3
"""Generates io/wordpiece_tables.inc: the Unicode data the BERT WordPiece tokenizer needs.

    /opt/aic_ref/bin/python scripts/gen_wordpiece_tables.py          (rewrites io/wordpiece_tables.inc)
    /opt/aic_ref/bin/python scripts/gen_wordpiece_tables.py --check  (exit 1 when the committed file is stale)

Which Unicode data?  The reference is Hugging Face's Rust `tokenizers` (what BertTokenizerFast, sentence-transformers,
the JS/ONNX ports ... run), and it does NOT use the same Unicode version as Python's `unicodedata`: its normalizer
crates carry older tables (e.g. U+061D ARABIC END OF TEXT MARK is not punctuation there, the Unicode 14 marks
U+0898..U+089F are not stripped, unassigned code points are not "control").  Tables built from `unicodedata` would give
different ids for those characters.  So every table here is *measured* on the installed Rust tokenizers, one code point at
a time, through its public normalizers / pre-tokenizer (no re-typing of any data):

    clean_text removal      BertNormalizer(clean_text=True)           char -> ""
    whitespace              BertPreTokenizer splits on it             "a<c>b" -> ["a", "b"]
    punctuation             BertPreTokenizer isolates it              "a<c>b" -> ["a", "<c>", "b"]
    Chinese characters      BertNormalizer(handle_chinese_chars=True) char -> " <c> "
    accent marks (Bert)     BertNormalizer(strip_accents=True)        char -> ""   (NFD, then drop Mn: nonspacing marks only)
    accent marks (all)      StripAccents()                            char -> ""   (the stand-alone normalizer drops every Mn, Mc and Me)
    NFD                     NFD()                                     char -> its full canonical decomposition
    lowercase               Lowercase()                               char -> lower-case form(s)

Python's unicodedata supplies only what cannot be probed per character: canonical combining classes (verified against
Rust's reordering for every mark; marks Rust does not know are dropped) and the canonical composition pairs for NFC
(each pair verified through Rust's NFC).  The header of the generated file lists how many code points differ from
unicodedata, so a reader sees the size of the gap.
"""
import os
import sys
import unicodedata as ud

from tokenizers import normalizers, pre_tokenizers
import tokenizers

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "io", "wordpiece_tables.inc")
ALL = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]


def ranges(cps):
    out = []
    for c in sorted(cps):
        if out and out[-1][1] == c - 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def probe():
    clean = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=False, strip_accents=False, lowercase=False)
    chin = normalizers.BertNormalizer(clean_text=False, handle_chinese_chars=True, strip_accents=False, lowercase=False)
    bert_strip = normalizers.BertNormalizer(clean_text=False, handle_chinese_chars=False, strip_accents=True, lowercase=False)
    strip = normalizers.StripAccents()
    nfd = normalizers.NFD()
    low = normalizers.Lowercase()
    bert = pre_tokenizers.BertPreTokenizer()
    t = dict(removed=[], space=[], cjk=[], mark=[], mark_all=[], punct=[], nfd={}, low={})
    for c in ALL:
        ch = chr(c)
        if clean.normalize_str(ch) == "":
            t["removed"].append(c)
        if chin.normalize_str(ch) != ch:
            t["cjk"].append(c)
        if bert_strip.normalize_str(ch) == "":
            t["mark"].append(c)
        if strip.normalize_str(ch) == "":
            t["mark_all"].append(c)
        r = nfd.normalize_str(ch)
        if r != ch:
            t["nfd"][c] = [ord(x) for x in r]
        r = low.normalize_str(ch)
        if r != ch:
            t["low"][c] = [ord(x) for x in r]
        parts = [p for p, _ in bert.pre_tokenize_str("a" + ch + "b")]
        if parts == ["a", ch, "b"]:
            t["punct"].append(c)
        elif parts == ["a", "b"]:
            t["space"].append(c)
        elif parts != ["a" + ch + "b"]:
            sys.exit("unexpected pre-tokenization of U+%04X: %r" % (c, parts))
    return t


def ccc_table(known):
    """Combining classes from unicodedata, kept only where Rust's NFD reorders the same way."""
    nfd = normalizers.NFD()
    lo_ref, hi_ref = "̴", "ͅ"  # classes 1 and 240
    assert ud.combining(lo_ref) == 1 and ud.combining(hi_ref) == 240
    kept, dropped = {}, []
    for c in range(0x110000):
        k = ud.combining(chr(c)) if not 0xD800 <= c <= 0xDFFF else 0
        if k == 0:
            continue
        ch = chr(c)
        # class 1 mark placed after c must move in front of it iff class(c) > 1; class 240 behind it iff class(c) < 240
        r1 = nfd.normalize_str(ch + lo_ref) == lo_ref + ch if k > 1 else nfd.normalize_str(ch + lo_ref) == ch + lo_ref
        r2 = nfd.normalize_str(hi_ref + ch) == ch + hi_ref if k < 240 else nfd.normalize_str(hi_ref + ch) == hi_ref + ch
        (kept.__setitem__(c, k) if r1 and r2 else dropped.append(c))
    return kept, dropped


def compositions(nfd_map):
    """Canonical composition pairs (first, second) -> composite: two-element canonical decompositions that are not excluded."""
    nfc = normalizers.NFC()
    pairs, bad = [], []
    for c in ALL:
        d = ud.decomposition(chr(c))
        if not d or d.startswith("<"):
            continue
        parts = [int(x, 16) for x in d.split()]
        if len(parts) != 2 or ud.normalize("NFC", chr(c)) != chr(c):
            continue  # singleton or composition-excluded: never produced by NFC
        if 0xAC00 <= c <= 0xD7A3:
            continue  # Hangul syllables compose algorithmically
        if c not in nfd_map:
            continue  # newer than Rust's tables: Rust would not compose it either
        if nfc.normalize_str(chr(parts[0]) + chr(parts[1])) != chr(c):
            bad.append(c)
            continue
        pairs.append((parts[0], parts[1], c))
    pairs.sort()
    return pairs, bad


def lower_runs(low):
    single = {c: v[0] - c for c, v in low.items() if len(v) == 1}
    multi = {c: v for c, v in low.items() if len(v) != 1}
    runs, i, keys = [], 0, sorted(single)
    done = set()
    for c in keys:
        if c in done:
            continue
        d = single[c]
        n1 = 1
        while single.get(c + n1) == d and c + n1 not in done:
            n1 += 1
        n2 = 1
        while single.get(c + 2 * n2) == d and (c + 2 * n2 - 1) not in single and c + 2 * n2 not in done:
            n2 += 1
        if n1 >= n2:
            runs.append((c, c + n1 - 1, 1, d)); done.update(range(c, c + n1))
        else:
            runs.append((c, c + 2 * (n2 - 1), 2, d)); done.update(c + 2 * k for k in range(n2))
    runs.sort()
    for a, b in zip(runs, runs[1:]):
        assert a[1] < b[0], "overlapping lowercase runs"
    return runs, multi


def fmt_list(items, per_line, indent="  "):
    lines = []
    for i in range(0, len(items), per_line):
        lines.append(indent + " ".join(items[i:i + per_line]))
    return "\n".join(lines)


def main():
    t = probe()
    removed = ranges(t["removed"])
    cjk = ranges(t["cjk"])
    mark = ranges(t["mark"])
    mark_all = ranges(t["mark_all"])
    punct = ranges([c for c in t["punct"] if c >= 128])  # ASCII punctuation is a code rule (every printable non-alphanumeric)
    space = sorted(t["space"])
    nfd_map = {c: v for c, v in t["nfd"].items() if not 0xAC00 <= c <= 0xD7A3}  # Hangul: algorithmic
    for c in range(0xAC00, 0xD7A4):
        assert c in t["nfd"], "Rust does not decompose Hangul"
    ccc, ccc_dropped = ccc_table(nfd_map)
    ccc_runs = []
    for c in sorted(ccc):
        if ccc_runs and ccc_runs[-1][1] == c - 1 and ccc_runs[-1][2] == ccc[c]:
            ccc_runs[-1][1] = c
        else:
            ccc_runs.append([c, c, ccc[c]])
    comps, comps_bad = compositions(t["nfd"])
    runs, multi = lower_runs(t["low"])
    assert set(multi) == {0x130}, "unexpected multi-character lower-casing: %r" % multi

    # ---- how far is Rust from unicodedata? (documented in the header) ----
    cat = lambda c: ud.category(chr(c))
    py_removed = {c for c in ALL if c == 0 or c == 0xFFFD or (cat(c) in ("Cc", "Cf", "Cn", "Co") and chr(c) not in "\t\n\r")}
    py_punct = {c for c in ALL if cat(c).startswith("P")}
    py_mn = {c for c in ALL if cat(c) == "Mn"}
    py_nfd = {c for c in ALL if ud.normalize("NFD", chr(c)) != chr(c)}
    py_low = {c for c in ALL if chr(c).lower() != chr(c)}
    diff = lambda a, b: len(set(a) ^ set(b))

    # ---- emit ----
    L = []
    L.append("// GENERATED by scripts/gen_wordpiece_tables.py from the Python `tokenizers` package %s (Rust) - do not edit." % tokenizers.__version__)
    L.append("// Measured per code point on Hugging Face's Rust normalizers (what BertTokenizerFast does), not copied from Python's")
    L.append("// unicodedata %s. Code points on which the two disagree: clean_text removal %d, punctuation %d (non-ASCII), accent" % (ud.unidata_version, diff(py_removed, t["removed"]), diff({c for c in py_punct if c >= 128}, [c for c in t["punct"] if c >= 128])))
    L.append("// strip set vs Mn %d, NFD %d, lowercase %d. See the generator's header for why." % (diff(py_mn, t["mark"]), diff(py_nfd, t["nfd"]), diff(py_low, t["low"])))
    L.append("")
    L.append("// code points BertNormalizer(clean_text) deletes (controls, format, private use, U+0000, U+FFFD; not \\t \\n \\r)")
    L.append("static const unsigned kWpRemove[][2] = {")
    L.append(fmt_list(["{0x%X,0x%X}," % (a, b) for a, b in removed], 6))
    L.append("};")
    L.append("// White_Space as the Rust pre-tokenizer sees it (also what clean_text turns into ' ')")
    L.append("static const unsigned kWpSpace[] = {")
    L.append(fmt_list(["0x%X," % c for c in space], 10))
    L.append("};")
    L.append("// non-ASCII punctuation (BertPreTokenizer isolates it); ASCII punctuation is every printable non-alphanumeric ASCII")
    L.append("static const unsigned kWpPunct[][2] = {")
    L.append(fmt_list(["{0x%X,0x%X}," % (a, b) for a, b in punct], 6))
    L.append("};")
    L.append("// handle_chinese_chars: ranges that get a space on both sides")
    L.append("static const unsigned kWpCjk[][2] = {")
    L.append(fmt_list(["{0x%X,0x%X}," % (a, b) for a, b in cjk], 6))
    L.append("};")
    L.append("// BertNormalizer strip_accents: code points removed after NFD (nonspacing marks only)")
    L.append("static const unsigned kWpMark[][2] = {")
    L.append(fmt_list(["{0x%X,0x%X}," % (a, b) for a, b in mark], 6))
    L.append("};")
    L.append("// the stand-alone StripAccents normalizer: every combining mark (Mn, Mc and Me in Rust's tables)")
    L.append("static const unsigned kWpMarkAll[][2] = {")
    L.append(fmt_list(["{0x%X,0x%X}," % (a, b) for a, b in mark_all], 6))
    L.append("};")
    L.append("// lowercase: {first, last, stride, delta}: cp in [first,last] with (cp-first)%stride==0 maps to cp+delta; U+0130 maps to two code points")
    L.append("struct WpLowerRun { unsigned lo, hi, stride; int delta; };")
    L.append("static const WpLowerRun kWpLower[] = {")
    L.append(fmt_list(["{0x%X,0x%X,%d,%d}," % r for r in runs], 5))
    L.append("};")
    L.append("// canonical combining classes: {first, last, class}")
    L.append("static const unsigned kWpCcc[][3] = {")
    L.append(fmt_list(["{0x%X,0x%X,%d}," % tuple(r) for r in ccc_runs], 6))
    L.append("};")
    # NFD: sorted entries {cp, pool offset, length} into a pool of code points
    pool, ents = [], []
    for c in sorted(nfd_map):
        ents.append((c, len(pool), len(nfd_map[c])))
        pool.extend(nfd_map[c])
    L.append("// full canonical decomposition (Hangul syllables are computed): {code point, offset in kWpNfdPool, length}")
    L.append("struct WpDecomp { unsigned cp; unsigned short off; unsigned char len; };")
    L.append("static const WpDecomp kWpNfd[] = {")
    L.append(fmt_list(["{0x%X,%d,%d}," % e for e in ents], 6))
    L.append("};")
    L.append("static const unsigned kWpNfdPool[] = {")
    L.append(fmt_list(["0x%X," % c for c in pool], 10))
    L.append("};")
    L.append("// canonical composition pairs sorted by (first, second): {first, second, composite}")
    L.append("static const unsigned kWpComp[][3] = {")
    L.append(fmt_list(["{0x%X,0x%X,0x%X}," % p for p in comps], 4))
    L.append("};")
    text = "\n".join(L) + "\n"
    if "--check" in sys.argv:
        cur = open(OUT).read() if os.path.exists(OUT) else ""
        print("up to date" if cur == text else "STALE: rerun scripts/gen_wordpiece_tables.py")
        sys.exit(0 if cur == text else 1)
    with open(OUT, "w") as f:
        f.write(text)
    print("wrote %s (%d bytes)" % (os.path.relpath(OUT), len(text)))
    print("remove %d ranges, space %d, punct %d ranges, cjk %d, mark %d ranges (+%d for StripAccents), lower %d runs, ccc %d runs (+%d dropped, unknown to Rust),"
          " nfd %d entries (pool %d), compositions %d (%d rejected by Rust NFC)"
          % (len(removed), len(space), len(punct), len(cjk), len(mark), len(mark_all), len(runs), len(ccc_runs), len(ccc_dropped), len(ents), len(pool), len(comps), len(comps_bad)))


if __name__ == "__main__":
    main()
