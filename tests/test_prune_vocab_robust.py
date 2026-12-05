#!/opt/aic_ref/bin/python
"""Options, refusals, fuzzing and timing of scripts/prune_vocab.py (the companion of tests/test_prune_vocab_families.py).

    /opt/aic_ref/bin/python tests/test_prune_vocab_robust.py                 # misc + a short fuzz run
    /opt/aic_ref/bin/python tests/test_prune_vocab_robust.py misc            # options, dry run, refusals, closure negative control
    /opt/aic_ref/bin/python tests/test_prune_vocab_robust.py fuzz [N [SEED]]  # N mutated inputs per family (default 120; the report run used 400), mutations drawn from SEED
    /opt/aic_ref/bin/python tests/test_prune_vocab_robust.py cpp             # aic_lora tokenize on a pruned byte-level BPE folder (skipped when aic_lora is not built)
    /opt/aic_ref/bin/python tests/test_prune_vocab_robust.py perf            # a prune of synthetic 250k / 262k / 152k vocabularies

Needs tokenizers, numpy, sentencepiece (the venv). The tool is plain Python: there is no native code to put under
-fsanitize=address,undefined; "never crash, never read out of bounds, bounded memory, no endless loop" means here: every
corrupt input ends as SystemExit with a readable message (never a traceback), within a time limit, with a bounded peak memory.
The fuzz run sets PRUNE_VOCAB_TRACEBACK=1 so that an unexpected exception inside the tool is NOT turned into a readable message
by the safety net: it must come from a check in the tool itself.
"""
import contextlib, copy, io, json, os, random, re, resource, shutil, signal, struct, sys, tempfile, time, tracemalloc

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import prune_vocab  # noqa: E402
import prune_vocab_fixtures as fx  # noqa: E402

FAILS = 0


def check(ok, what):
    global FAILS
    print("  %s %s" % ("ok  " if ok else "FAIL", what), flush=True)
    if not ok:
        FAILS += 1
    return ok


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = prune_vocab.main(argv)
    return code, buf.getvalue()


def refuses(argv, what, must_contain):
    try:
        run(argv)
    except SystemExit as e:
        msg = e.code if isinstance(e.code, str) else ""
        return check(bool(msg) and must_contain in msg, "%s -> %s" % (what, msg[:120] or repr(e.code)))
    return check(False, what + " (no error raised)")


def weights(path, rows, hidden=4, names=("model.embed_tokens.weight",), extra=None):
    rng = np.random.RandomState(1)
    t = {n: rng.randn(rows, hidden).astype("f4") for n in names}
    t["model.layers.0.q_proj.weight"] = rng.randn(hidden, hidden).astype("f4")
    t.update(extra or {})
    save_file(t, path, metadata={"format": "pt"})


def jload(p):
    return fx.jread(p)


def jsave(o, p):
    fx.jwrite(o, p)


def bwrite(p, data):
    with open(p, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------------------------------------------------------
def small_sources(tmp, vocab=900):
    """One small source folder per family (fast to prune: used by the misc and fuzz runs). -> {name: dir}"""
    out = {}
    d = os.path.join(tmp, "qwen")
    tok, ids, rows = fx.build_qwen_tokenizer(d, vocab=vocab)
    jsave({"model_type": "qwen3", "vocab_size": rows, "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|im_end|>"], "pad_token_id": ids["<|endoftext|>"], "tie_word_embeddings": True},
          os.path.join(d, "config.json"))
    jsave({"bos_token_id": ids["<|endoftext|>"], "eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]], "suppress_tokens": [3, 7, 200]}, os.path.join(d, "generation_config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    out["bpe-bytelevel"] = d
    d = os.path.join(tmp, "gemma")
    tok, ids, rows = fx.build_gemma_tokenizer(d, vocab=1000)
    jsave({"model_type": "gemma3_text", "vocab_size": rows, "bos_token_id": ids["<bos>"], "eos_token_id": [ids["<eos>"], ids["<end_of_turn>"]], "pad_token_id": ids["<pad>"]}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    out["bpe-sentencepiece"] = d
    d = os.path.join(tmp, "xlmr")
    tok, ids, rows = fx.build_xlmr_tokenizer(d, vocab_size=1500, pad_rows=35)
    jsave({"model_type": "bert", "vocab_size": rows, "pad_token_id": 0}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows, names=("embeddings.word_embeddings.weight",))
    out["unigram"] = d
    d = os.path.join(tmp, "wp")
    tok, ids, rows = fx.build_wordpiece_tokenizer(d, cased=False, vocab_size=1200)
    jsave({"model_type": "bert", "vocab_size": rows, "pad_token_id": 0}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows, names=("bert.embeddings.word_embeddings.weight", "cls.predictions.bias", "cls.predictions.decoder.weight"))
    out["wordpiece"] = d
    d = os.path.join(tmp, "whisper")
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    tok, ids, rows, langs, stamps = fx.build_whisper_tokenizer(d, list(LANGUAGES), n_base=900)
    jsave({"model_type": "whisper", "vocab_size": rows, "decoder_start_token_id": ids["<|startoftranscript|>"], "eos_token_id": ids["<|endoftext|>"], "bos_token_id": ids["<|endoftext|>"],
           "pad_token_id": ids["<|endoftext|>"], "suppress_tokens": [1, 2, 7, 8, 300, 5, ids["<|nocaptions|>"]], "begin_suppress_tokens": [220, ids["<|endoftext|>"]],
           "forced_decoder_ids": [[1, None], [2, ids["<|transcribe|>"]]]}, os.path.join(d, "config.json"))
    jsave({"decoder_start_token_id": ids["<|startoftranscript|>"], "eos_token_id": ids["<|endoftext|>"], "no_timestamps_token_id": ids["<|notimestamps|>"],
           "lang_to_id": {"<|%s|>" % l: ids["<|%s|>" % l] for l in langs}, "task_to_id": {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]},
           "alignment_heads": [[1, 2]], "suppress_tokens": [1, 2, 7], "forced_decoder_ids": [[1, None], [2, ids["<|transcribe|>"]]]}, os.path.join(d, "generation_config.json"))
    weights(os.path.join(d, "model.safetensors"), rows, names=("model.decoder.embed_tokens.weight", "proj_out.weight"))
    out["whisper"] = d
    return out


def count_mismatches(src, dst, texts):
    rep = jload(os.path.join(dst, "prune_report.json"))
    o2n = {old: new for new, old in enumerate(rep["new_to_old"])}
    a, b = Tokenizer.from_file(os.path.join(src, "tokenizer.json")), Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    return sum(1 for s in texts if [o2n.get(i, -1) for i in a.encode(s).ids] != b.encode(s).ids)


# ---------------------------------------------------------------------------------------------------------------
def run_misc(tmp):
    print("[misc: options, dry run, family override, normaliser closure, vocab.txt only, refusals]")
    srcs = small_sources(os.path.join(tmp, "misc"))
    texts = fx.allowed_texts(random.Random(21), 400)
    # --- dry run: numbers for every family, nothing written, equal to the real run
    for fam, src in srcs.items():
        dst = os.path.join(tmp, "dry_" + fam)
        code, out = run([src, dst, "--dry-run"])
        m = re.search(r"tokens kept: (\d+)\s+dropped: (\d+)\s+\(new table: (\d+) rows instead of (\d+)", out)
        s = re.search(r"estimated model.safetensors: .* \((\d+) -> (\d+) bytes", out)
        code2, out2 = run([src, dst + "_real"])
        rep = jload(os.path.join(dst + "_real", "prune_report.json"))
        ok = bool(m and s) and not os.path.exists(dst) and "dry run" in out and int(m.group(1)) == rep["new_tokens"] and int(m.group(3)) == rep["new_rows"] and \
            int(m.group(2)) == rep["old_tokens"] - rep["new_tokens"] and abs(int(s.group(2)) - rep["bytes_after"]) <= 64 and int(s.group(1)) == rep["bytes_before"] and rep["family"] == fam
        check(ok, "%s: --dry-run prints kept/dropped by script, the new table size and the estimated size (%s -> %s bytes, real %d), writes nothing" %
              (fam, s.group(1) if s else "?", s.group(2) if s else "?", rep["bytes_after"]))
        check("family: %s" % fam in out and sum(int(x) for x in re.findall(r"dropped [a-z /]+?\s+(\d+)\n", out)) == int(m.group(2)), "%s: the per-script lines add up to the dropped count" % fam)
    # --- family override
    q = srcs["bpe-bytelevel"]
    run([q, os.path.join(tmp, "ov1"), "--family", "bpe-bytelevel"])
    check(jload(os.path.join(tmp, "ov1", "prune_report.json"))["family"] == "bpe-bytelevel", "--family bpe-bytelevel accepted on a byte-level tokenizer")
    refuses([q, os.path.join(tmp, "ov2"), "--family", "unigram"], "--family unigram on a BPE tokenizer", "does not fit")
    try:   # argparse rejects an unknown family itself (exit code 2, usage on stderr)
        with contextlib.redirect_stderr(io.StringIO()):
            run([q, os.path.join(tmp, "ov3"), "--family", "klingon"])
        check(False, "--family klingon is rejected (no error raised)")
    except SystemExit as e:
        check(e.code == 2 and not os.path.exists(os.path.join(tmp, "ov3")), "--family with an unknown value is rejected by the argument parser (exit code %r)" % (e.code,))
    # --- normaliser closure negative control: without it, characters whose NFC / NFKC image is dropped tokenise differently
    saved = prune_vocab.normalizer_forms
    for fam, forms in (("bpe-bytelevel", ["NFC"]), ("unigram", ["NFKC"])):
        src = srcs[fam]
        sens = ["x %s y" % c for c in fx.NORM_SENSITIVE] + ["5µm", "10Ω", "ﷲ", "ﻻ", "²™½"]
        run([src, os.path.join(tmp, "cl_" + fam)])
        good = count_mismatches(src, os.path.join(tmp, "cl_" + fam), sens)
        prune_vocab.normalizer_forms = lambda *a, **k: []
        try:
            run([src, os.path.join(tmp, "nocl_" + fam)])
        finally:
            prune_vocab.normalizer_forms = saved
        bad = count_mismatches(src, os.path.join(tmp, "nocl_" + fam), sens)
        check(good == 0 and bad > 0, "%s: with the normaliser closure %s every sensitive string tokenises as before (%d mismatches); without it %d of %d differ" % (fam, "+".join(forms), good, bad, len(sens)))
    # --- WordPiece with a bare vocab.txt (no tokenizer.json)
    wp = os.path.join(tmp, "wp_txt")
    shutil.copytree(srcs["wordpiece"], wp)
    os.remove(os.path.join(wp, "tokenizer.json"))
    code, out = run([wp, os.path.join(tmp, "wp_txt_dst")])
    rep = jload(os.path.join(tmp, "wp_txt_dst", "prune_report.json"))
    full = jload(os.path.join(tmp, "dry_wordpiece_real", "prune_report.json"))
    lines = prune_vocab.read_vocab_txt(os.path.join(tmp, "wp_txt_dst", "vocab.txt"))
    check(rep["family"] == "wordpiece" and rep["new_to_old"] == full["new_to_old"] and len(lines) == rep["new_tokens"] and not os.path.exists(os.path.join(tmp, "wp_txt_dst", "tokenizer.json")),
          "wordpiece: a vocab.txt without tokenizer.json is pruned too (same %d ids as with tokenizer.json), no tokenizer.json invented" % rep["new_tokens"])
    # --- the stale sentencepiece model is not copied, and said so
    rep = jload(os.path.join(tmp, "dry_unigram_real", "prune_report.json"))
    check("sentencepiece.bpe.model" in rep["stale_sentencepiece_models"] and not os.path.exists(os.path.join(tmp, "dry_unigram_real", "sentencepiece.bpe.model")), "unigram: sentencepiece.bpe.model is stale after pruning: not copied, listed in the report")
    # --- refusals, each naming the field / the family of problem
    base = srcs["bpe-bytelevel"]

    def variant(name, edit_json=None, remove=(), add_files=None):
        d = os.path.join(tmp, "v_" + name)
        shutil.copytree(base, d)
        for f in remove:
            os.remove(os.path.join(d, f))
        for f, fn in (edit_json or {}).items():
            o = jload(os.path.join(d, f))
            r = fn(o)
            jsave(o if r is None else r, os.path.join(d, f))
        for f, data in (add_files or {}).items():
            bwrite(os.path.join(d, f), data)
        return d
    out_dir = lambda n: os.path.join(tmp, "o_" + n)
    refuses([variant("wordlevel", {"tokenizer.json": lambda t: t["model"].update(type="WordLevel")}), out_dir("a")], "tokenizer type WordLevel", "WordLevel")
    refuses([variant("prefix", {"tokenizer.json": lambda t: t["model"].update(continuing_subword_prefix="##")}), out_dir("b")], "BPE with continuing_subword_prefix", "continuing_subword_prefix")
    refuses([variant("notj", remove=("tokenizer.json",)), out_dir("c")], "no tokenizer.json", "tokenizer.json")
    refuses([variant("pickle", remove=("model.safetensors",), add_files={"pytorch_model.bin": b"x"}), out_dir("d")], "pickle checkpoint only", "pickle")
    refuses([variant("shard", add_files={"model-00001-of-00002.safetensors": b"x"}), out_dir("e")], "sharded checkpoint without index file", "sharded")
    refuses([variant("textcfg", {"config.json": lambda c: {"model_type": "x", "text_config": c}}), out_dir("f")], "nested text_config", "text_config")
    rep0 = jload(os.path.join(tmp, "ov1", "prune_report.json"))
    kept0 = set(rep0["new_to_old"])
    dropped_id = next(i for i in range(rep0["old_tokens"]) if i not in kept0)
    refuses([variant("eosdrop", {"config.json": lambda c: c.update(eos_token_id=dropped_id)}), out_dir("g")], "config eos_token_id points at a token the pruning drops", "would be dropped")
    refuses([variant("merge", {"tokenizer.json": lambda t: t["model"].update(merges=["justone"] + t["model"]["merges"])}), out_dir("h")], "malformed merge entry", "model.merges")
    refuses([variant("badjson", add_files={"config.json": b"{not json"}), out_dir("i")], "config.json is not JSON", "cannot be read as JSON")
    refuses([variant("deep", add_files={"special_tokens_map.json": b"[" * 100000 + b"]" * 100000}), out_dir("j")], "special_tokens_map.json nested 100000 deep", "")
    refuses([variant("dupid", {"tokenizer.json": lambda t: t["model"]["vocab"].update({"zzzdup": 5})}), out_dir("k")], "two tokens with the same id", "the id 5 belongs to both")
    refuses([variant("addid", {"tokenizer.json": lambda t: t["added_tokens"][0].update(id=-3)}), out_dir("l")], "added token with a negative id", "added_tokens")
    bw = variant("twotables")
    weights(os.path.join(bw, "model.safetensors"), 40, names=("model.embed_tokens.weight", "model.other.embed_tokens.weight"), extra={"model.third.embed_tokens.weight": np.zeros((7, 4), "f4")})
    refuses([bw, out_dir("n")], "token tables with different row counts", "several token tables")
    mm = variant("mm", add_files={})
    weights(os.path.join(mm, "model.safetensors"), 40, extra={"vision_tower.embeddings.weight": np.zeros((3, 4), "f4")})
    refuses([mm, out_dir("o")], "vision_tower weights", "multimodal")
    gem = srcs["bpe-sentencepiece"]
    g2 = os.path.join(tmp, "v_gem_drop")
    shutil.copytree(gem, g2)
    tc = jload(os.path.join(g2, "tokenizer_config.json"))
    tc["pad_token"] = "<unused5>"
    jsave(tc, os.path.join(g2, "tokenizer_config.json"))
    refuses([g2, out_dir("p"), "--drop-unused"], "tokenizer_config pad_token names a dropped <unusedN>", "<unused5>")
    # --- an empty destination that already exists is fine, a non-empty one needs --force, a --force run overwrites
    d = os.path.join(tmp, "force_dst")
    os.makedirs(d)
    run([q, d])
    refuses([q, d], "second run into the same destination", "is not empty")
    code, _ = run([q, d, "--force"])
    check(code == 0, "--force overwrites a previous result")
    # --- --corpus: counts characters outside the kept scripts; a missing file is a message
    corpus = os.path.join(tmp, "corpus.txt")
    with open(corpus, "w", encoding="utf-8") as f:
        f.write("hello world \u0645\u0631\u062d\u0628\u0627 " * 50 + "\u4f60\u597d\u4e16\u754c \u0436 " * 10)
    code, out = run([q, os.path.join(tmp, "corpus_dst"), "--dry-run", "--corpus", corpus])
    m = re.search(r"corpus: (\d+) characters, (\d+) \(([\d.]+)%\) outside the kept scripts", out)
    check(bool(m) and int(m.group(2)) == 10 * 5 and int(m.group(1)) == 50 * 15 + 10 * 5, "--corpus counts the characters outside en+ar (%s)" % (m.group(0) if m else out[-200:]))
    refuses([q, os.path.join(tmp, "corpus_dst2"), "--dry-run", "--corpus", os.path.join(tmp, "nope.txt")], "--corpus file missing", "cannot be read")
    # --- nothing is written when a refusal comes up late (all plans and remaps are computed before the first file)
    check(not os.path.exists(out_dir("g")) and not os.path.exists(out_dir("h")), "a refusal leaves no half-written destination folder")


# ---------------------------------------------------------------------------------------------------------------
# Fuzz
# ---------------------------------------------------------------------------------------------------------------
class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


BAD_VALUES = [None, -1, 0, 10 ** 30, 1.5, float("inf"), "x", "", [], {}, [[]], {"a": 1}, True, [1, 2, 3], "▁", "<0x41>", "Ġ", ["a", "b", "c"], [None], {"type": "NFC"}, {"type": "Sequence", "normalizers": 3}]


def mutate_json(obj, rnd):
    """One random structural edit somewhere in the tree (biased towards the top levels, where the structure lives)."""
    path = []
    node = obj
    depth_limit = rnd.choice([1, 2, 3, 4, 99])
    while isinstance(node, (dict, list)) and node and len(path) < depth_limit:
        k = rnd.choice(list(node.keys())) if isinstance(node, dict) else rnd.randrange(len(node))
        path.append(k)
        node = node[k]
        if rnd.random() < 0.15:
            break
    if not path:
        return rnd.choice([[], 3, "x", None])
    parent = obj
    for k in path[:-1]:
        parent = parent[k]
    last = path[-1]
    op = rnd.random()
    if op < 0.25:
        del parent[last]
    elif op < 0.65:
        parent[last] = copy.deepcopy(rnd.choice(BAD_VALUES))
    elif op < 0.8 and isinstance(parent, list):
        parent.insert(last, copy.deepcopy(parent[last]))
    elif op < 0.9 and isinstance(parent, dict):
        parent[last + "_"] = parent[last]
        del parent[last]
    elif isinstance(parent, list) and len(parent) > 1:
        j = rnd.randrange(len(parent))
        parent[last], parent[j] = parent[j], parent[last]
    else:
        parent[last] = [parent[last]]
    return obj


def mutate_bytes(data, rnd):
    r = rnd.random()
    b = bytearray(data)
    if r < 0.3:
        return bytes(b[:rnd.randrange(len(b))])
    if r < 0.5 and len(b) > 16:
        i = rnd.randrange(len(b))
        return bytes(b[:i] + b[i + rnd.randint(1, 40):])
    for _ in range(rnd.randint(1, 6)):
        b[rnd.randrange(len(b))] = rnd.randrange(256)
    return bytes(b)


def mutate_safetensors(path, rnd):
    data = fx.bread(path)
    hl = struct.unpack("<Q", data[:8])[0]
    r = rnd.random()
    if r < 0.35:   # mutate the header JSON structurally
        h = json.loads(data[8:8 + hl])
        h = mutate_json(h, rnd)
        hb = json.dumps(h).encode()
        hb += b" " * (-len(hb) % 8)
        return struct.pack("<Q", len(hb)) + hb + data[8 + hl:]
    if r < 0.5:   # a header length that lies
        return struct.pack("<Q", rnd.choice([0, 1, hl + 1, hl - 1, 1 << 40, 2 ** 64 - 1, len(data) + 7])) + data[8:]
    return mutate_bytes(data, rnd)


def check_output(src, dst):
    """A run that succeeded must have produced something consistent."""
    rep = jload(os.path.join(dst, "prune_report.json"))
    n2o = rep["new_to_old"]
    assert n2o == sorted(set(n2o)) and len(n2o) == rep["new_tokens"] and rep["new_rows"] <= rep["new_tokens"]
    if os.path.exists(os.path.join(dst, "model.safetensors")):
        header, _m, _s = prune_vocab.read_header(os.path.join(dst, "model.safetensors"))
        for n in rep["pruned_tensors"]:
            assert header[n]["shape"][0] == rep["new_rows"], n
    if os.path.exists(os.path.join(dst, "tokenizer.json")):
        # The tool rewrites vocab / merges / ids and copies the rest (normaliser, pre-tokeniser, decoder parameters) verbatim,
        # without a second parser for them. When the INPUT is already rejected by the tokenizers library for a reason in such a
        # copied part, the output keeps that defect (garbage in, same garbage out): only an input the library accepts must give
        # an output it accepts.
        try:
            Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
            src_ok = True
        except BaseException:   # the library PANICS (pyo3 PanicException is a BaseException) on a damaged Precompiled charsmap
            src_ok = False
        if src_ok:
            Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    cfg = jload(os.path.join(dst, "config.json"))
    assert cfg["vocab_size"] == rep["new_rows"]


def run_fuzz(tmp, n_per_family, seed=2024):
    print("[fuzz: %d mutated inputs per family (seed %d), 20 s limit each, PRUNE_VOCAB_TRACEBACK=1]" % (n_per_family, seed))
    srcs = small_sources(os.path.join(tmp, "fuzz"))
    os.environ["PRUNE_VOCAB_TRACEBACK"] = "1"
    signal.signal(signal.SIGALRM, _alarm)
    rnd = random.Random(seed)
    tracemalloc.start()
    stats = {"ok": 0, "refused": 0, "bug": 0, "timeout": 0, "output_bad": 0}
    reasons, bugs = {}, []
    files = ["tokenizer.json", "config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json", "vocab.txt", "model.safetensors", "vocab.json", "merges.txt"]
    t0 = time.time()
    worst_t = 0.0
    for fam, base in srcs.items():
        have = [f for f in files if os.path.exists(os.path.join(base, f))]
        for k in range(n_per_family):
            case = os.path.join(tmp, "fz_case")
            shutil.rmtree(case, ignore_errors=True)
            shutil.copytree(base, case)
            picks = rnd.sample(have, rnd.choice([1, 1, 1, 2]))
            desc = []
            for f in picks:
                p = os.path.join(case, f)
                if f == "model.safetensors":
                    new = mutate_safetensors(p, rnd)    # computed first: opening for writing would truncate the file that is about to be read
                    bwrite(p, new)
                elif f.endswith(".json") and rnd.random() < 0.8:
                    o = jload(p)
                    jsave(mutate_json(o, rnd), p)
                else:
                    new = mutate_bytes(fx.bread(p), rnd)
                    bwrite(p, new)
                desc.append(f)
            dst = os.path.join(tmp, "fz_out")
            shutil.rmtree(dst, ignore_errors=True)
            argv = [case, dst] + rnd.choice([[], [], ["--drop-unused"], ["--keep", "en,ar,cyrillic,cjk"], ["--no-emoji"], ["--keep-langs", "ar,en"], ["--dry-run"]])
            tt = time.time()
            signal.alarm(20)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    prune_vocab.main(argv)
                signal.alarm(0)
                if "--dry-run" not in argv:
                    try:
                        check_output(case, dst)
                        stats["ok"] += 1
                    except Exception as e:  # a success whose output is inconsistent is a bug as well
                        stats["output_bad"] += 1
                        bugs.append((fam, desc, "output: %s: %s" % (type(e).__name__, e)))
                else:
                    stats["ok"] += 1
            except SystemExit as e:
                signal.alarm(0)
                if isinstance(e.code, str) and e.code:
                    stats["refused"] += 1
                    key = re.sub(r"[0-9]+|'[^']*'|\"[^\"]*\"|/\S+", "#", e.code)[:70]
                    reasons[key] = reasons.get(key, 0) + 1
                else:
                    stats["bug"] += 1
                    bugs.append((fam, desc, "SystemExit(%r)" % (e.code,)))
            except Timeout:
                stats["timeout"] += 1
                bugs.append((fam, desc, "timeout"))
            except BaseException as e:   # includes MemoryError / RecursionError: they must have been turned into messages by the tool
                signal.alarm(0)
                stats["bug"] += 1
                import traceback
                bugs.append((fam, desc, "".join(traceback.format_exception_only(type(e), e)).strip()[:160] + " @ " + traceback.extract_tb(e.__traceback__)[-1].name + ":%d" % traceback.extract_tb(e.__traceback__)[-1].lineno))
            worst_t = max(worst_t, time.time() - tt)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    total = sum(stats.values())
    print("  %d inputs in %.0fs: %d succeeded with a consistent output, %d refused with a message, %d bugs, %d output problems, %d timeouts; slowest %.2fs, python heap peak %.0f MB, process peak RSS %.0f MB" %
          (total, time.time() - t0, stats["ok"], stats["refused"], stats["bug"], stats["output_bad"], stats["timeout"], worst_t, peak / 1e6, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3))
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:14]:
        print("    %4d x %s" % (v, k))
    for b in bugs[:12]:
        print("    BUG:", b)
    check(stats["bug"] == 0 and stats["timeout"] == 0 and stats["output_bad"] == 0, "no traceback, no hang, no inconsistent output over %d corrupt inputs" % total)
    os.environ.pop("PRUNE_VOCAB_TRACEBACK", None)
    return stats


# ---------------------------------------------------------------------------------------------------------------
# Timing on synthetic vocabularies of the real sizes
# ---------------------------------------------------------------------------------------------------------------
def synth_words(rnd, n):
    pools = [fx.POOL[k] for k in ("en", "ar", "ru", "el", "he", "hi", "th", "zh", "ja", "ko", "fr", "de") if fx.POOL[k]]
    out = set()
    while len(out) < n:
        p = rnd.choice(pools)
        w = "".join(rnd.choice(p) if len(p[0]) == 1 else rnd.choice(p)[rnd.randint(0, 2):rnd.randint(3, 9)] for _ in range(rnd.randint(1, 3)))
        w += "".join(chr(rnd.randint(0x41, 0x7A)) for _ in range(rnd.randint(0, 5)))
        if w:
            out.add(w)
    return sorted(out)


def write_big_weights(path, tables, hidden, dtype="BF16", extra_bytes=20 << 20):
    """A safetensors file of the given token tables (name -> rows) + one filler tensor; random bytes, written in chunks."""
    eb = 2 if dtype in ("BF16", "F16") else 4
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for name, rows in tables.items():
        header[name] = {"dtype": dtype, "shape": [rows, hidden], "data_offsets": [off, off + rows * hidden * eb]}
        off += rows * hidden * eb
    header["model.layers.0.mlp.weight"] = {"dtype": dtype, "shape": [extra_bytes // eb], "data_offsets": [off, off + extra_bytes]}
    off += extra_bytes
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        left = off
        while left:
            n = min(left, 32 << 20)
            f.write(np.random.bytes(n))
            left -= n


def run_perf(tmp):
    print("[perf: synthetic vocabularies of the real sizes, one prune each (python %s)]" % sys.version.split()[0])
    rnd = random.Random(7)
    res = []
    # --- 250002-piece Unigram, XLM-R / e5 layout: 250037 rows x 384, bf16
    d = os.path.join(tmp, "perf_unigram")
    os.makedirs(d)
    words = synth_words(rnd, 250000)
    vocab = [["<s>", 0.0], ["<pad>", 0.0], ["</s>", 0.0], ["<unk>", 0.0]] + [["▁" + w if rnd.random() < 0.5 else w, -rnd.random() * 15] for w in words] + [["<mask>", 0.0]]
    added = [{"id": i, "content": c, "single_word": False, "lstrip": c == "<mask>", "rstrip": False, "normalized": False, "special": True} for i, c in ((0, "<s>"), (1, "<pad>"), (2, "</s>"), (3, "<unk>"), (250001, "<mask>"))]
    tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": {"type": "Sequence", "normalizers": [{"type": "Precompiled", "precompiled_charsmap": "AAAA" * 80000}, {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}]},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}, "post_processor": {"type": "TemplateProcessing", "single": [], "pair": [], "special_tokens": {"<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]}}},
          "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}, "model": {"type": "Unigram", "unk_id": 3, "vocab": vocab, "byte_fallback": False}}
    jsave(tj, os.path.join(d, "tokenizer.json"))
    jsave({"model_type": "bert", "vocab_size": 250037, "pad_token_id": 0}, os.path.join(d, "config.json"))
    write_big_weights(os.path.join(d, "model.safetensors"), {"embeddings.word_embeddings.weight": 250037}, 384)
    t = time.time()
    code, out = run([d, os.path.join(tmp, "perf_unigram_out")])
    dt = time.time() - t
    rep = jload(os.path.join(tmp, "perf_unigram_out", "prune_report.json"))
    res.append(("unigram 250002 pieces, 250037 x 384 bf16 (%.0f MB)" % (rep["bytes_before"] / 1e6), dt, rep["new_tokens"], rep["bytes_after"]))
    print("  %s: %.2fs, kept %d of %d, %.0f MB -> %.0f MB" % (res[-1][0], dt, rep["new_tokens"], rep["old_tokens"], rep["bytes_before"] / 1e6, rep["bytes_after"] / 1e6))
    shutil.rmtree(d)
    shutil.rmtree(os.path.join(tmp, "perf_unigram_out"))
    # --- SentencePiece-style BPE, Gemma-3 layout: 262144 rows x 640, bf16, byte fallback, 6000 unused tokens
    for name, n_tok, hidden, family in (("gemma-like BPE", 262144, 640, "sp"), ("qwen-like byte-level BPE", 151665, 896, "bl")):
        d = os.path.join(tmp, "perf_" + family)
        os.makedirs(d)
        b2u = prune_vocab.bytes_to_unicode()
        words = synth_words(rnd, 70000 if family == "sp" else 45000)
        vocab, merges, seen = {}, [], set()

        def add(tok):
            if tok not in vocab:
                vocab[tok] = len(vocab)

        specials = ["<pad>", "<eos>", "<bos>", "<unk>"] + ["<unused%d>" % i for i in range(6000)] if family == "sp" else []
        for s_ in specials:
            add(s_)
        if family == "sp":
            for b in range(256):
                add("<0x%02X>" % b)
        else:
            for b in range(256):
                add(b2u[b])
        for w in words:
            unit = ["▁" if c == " " else c for c in w] if family == "sp" else [b2u[x] for x in w.encode("utf-8")]
            for c in unit:
                add(c)
            cur = unit[0]
            for c in unit[1:]:
                nxt = cur + c
                if nxt not in vocab and len(vocab) < n_tok:
                    merges.append([cur, c])
                    add(nxt)
                cur = nxt
            if len(vocab) >= n_tok:
                break
        n_real = len(vocab)
        add_list = [{"id": vocab[s_], "content": s_, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": not s_.startswith("<unused")} for s_ in specials]
        if family == "bl":
            for i, c in enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>"]):
                add_list.append({"id": n_real + i, "content": c, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
        model = {"type": "BPE", "dropout": None, "unk_token": "<unk>" if family == "sp" else None, "continuing_subword_prefix": None, "end_of_word_suffix": None, "fuse_unk": family == "sp", "byte_fallback": family == "sp",
                 "ignore_merges": False, "vocab": vocab, "merges": merges}
        tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": add_list,
              "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"} if family == "sp" else {"type": "NFC"},
              "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": False} if family == "sp" else {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
              "post_processor": None, "decoder": {"type": "ByteFallback"} if family == "sp" else {"type": "ByteLevel"}, "model": model}
        jsave(tj, os.path.join(d, "tokenizer.json"))
        rows = n_tok if family == "sp" else 151936
        jsave({"model_type": "gemma3_text" if family == "sp" else "qwen3", "vocab_size": rows, "bos_token_id": 2 if family == "sp" else n_real, "eos_token_id": 1 if family == "sp" else n_real + 2}, os.path.join(d, "config.json"))
        write_big_weights(os.path.join(d, "model.safetensors"), {"model.embed_tokens.weight": rows}, hidden)
        t = time.time()
        code, out = run([d, os.path.join(tmp, "perf_out_" + family)])
        dt = time.time() - t
        rep = jload(os.path.join(tmp, "perf_out_" + family, "prune_report.json"))
        res.append(("%s: %d tokens, %d merges, %d x %d bf16 (%.0f MB)" % (name, len(vocab), len(merges), rows, hidden, rep["bytes_before"] / 1e6), dt, rep["new_tokens"], rep["bytes_after"]))
        print("  %s: %.2fs, kept %d of %d, %.0f MB -> %.0f MB" % (res[-1][0], dt, rep["new_tokens"], rep["old_tokens"], rep["bytes_before"] / 1e6, rep["bytes_after"] / 1e6))
        shutil.rmtree(d)
        shutil.rmtree(os.path.join(tmp, "perf_out_" + family))
    check(all(r[1] < 120 for r in res), "every synthetic prune finished within two minutes (%s)" % ", ".join("%.1fs" % r[1] for r in res))
    print("  process peak RSS %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3))


# ---------------------------------------------------------------------------------------------------------------
# The C++ tokenizer (aic_lora tokenize) on a pruned byte-level BPE folder
# ---------------------------------------------------------------------------------------------------------------
def find_aic():
    for cand in (os.environ.get("AIC_LORA"), os.path.join(os.environ.get("TMPDIR", "/tmp"), "aicplus-build", "aic_lora"), os.path.join(HERE, "..", "build", "aic_lora")):
        if cand and os.path.exists(cand):
            return cand
    return None


def cpp_ids(aic, model_dir, texts, tmp):
    import subprocess
    f = os.path.join(tmp, "cpp_texts.json")
    with open(f, "w", encoding="utf-8") as h:
        json.dump(texts, h, ensure_ascii=False)
    r = subprocess.run([aic, "tokenize", "--model", model_dir, "--text", f], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError("aic_lora tokenize failed (%d): %s" % (r.returncode, r.stderr[-300:]))
    lines = r.stdout.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) != len(texts):
        raise RuntimeError("aic_lora printed %d lines for %d strings" % (len(lines), len(texts)))
    return [[int(x) for x in ln.split()] for ln in lines]


def run_cpp(tmp):
    import unicodedata
    print("[cpp: aic_lora tokenize on a pruned byte-level BPE folder (the C++ Unigram / WordPiece readers are not covered here)]")
    aic = find_aic()
    if aic is None:
        print("  skip: aic_lora is not built (run `sh scripts/aic.sh power` once, or set AIC_LORA)")
        return
    d = os.path.join(tmp, "cpp_src")
    tok, ids, rows = fx.build_qwen_tokenizer(d)
    jsave({"model_type": "qwen3", "vocab_size": rows, "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|im_end|>"], "tie_word_embeddings": True}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    dst = os.path.join(tmp, "cpp_dst")
    run([d, dst])
    rep = jload(os.path.join(dst, "prune_report.json"))
    n2o = rep["new_to_old"]
    o2n = {old: new for new, old in enumerate(n2o)}
    chat = ["<|im_start|>user\n{0}<|im_end|>\n<|im_start|>assistant\n{1}<|im_end|>\n", "<|endoftext|>{0}", "<think>{1}</think>{0}", "<tool_call>{0}</tool_call>"]
    allowed = fx.allowed_texts(random.Random(31), 700, chat)
    other = list(fx.OTHER_TEXTS)
    # the C++ tokenizer has no Unicode normaliser: the NFC step of the real Qwen tokenizers is outside its job, so only text that NFC
    # leaves alone is compared (the Python side applies NFC; the C++ side would differ on both folders alike, original and pruned)
    keep = lambda s: unicodedata.normalize("NFC", s) == s
    allowed, other = [s for s in allowed if keep(s)], [s for s in other if keep(s)]
    texts = allowed + other
    a, b = Tokenizer.from_file(os.path.join(d, "tokenizer.json")), Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    c_old, c_new = cpp_ids(aic, d, texts, tmp), cpp_ids(aic, dst, texts, tmp)
    p_old = [a.encode(s).ids for s in texts]
    p_new = [b.encode(s).ids for s in texts]
    base_ok = [x == y for x, y in zip(c_old, p_old)]
    check(sum(base_ok) >= 0.98 * len(texts), "baseline: C++ tokenizer equals Python tokenizers on the ORIGINAL folder for %d of %d NFC-invariant strings" % (sum(base_ok), len(texts)))
    n_allowed = len(allowed)
    ok_allowed = [c_new[i] == [o2n[x] for x in c_old[i]] for i in range(n_allowed) if base_ok[i]]
    check(all(ok_allowed), "C++ ids on the pruned folder == new_id[C++ ids on the original] for all %d allowed-script strings where the baseline agrees" % len(ok_allowed))
    check(all(c_new[i] == p_new[i] for i in range(len(texts)) if base_ok[i]), "C++ and Python tokenizers agree on the PRUNED folder (%d allowed-script and %d dropped-script strings)" %
          (sum(1 for i in range(n_allowed) if base_ok[i]), sum(1 for i in range(n_allowed, len(texts)) if base_ok[i])))
    check(all(0 <= x < rep["new_rows"] for r in c_new for x in r), "every C++ id is inside the pruned table (%d rows)" % rep["new_rows"])


def main(argv):
    mode = [a for a in argv if not a.startswith("-") and not a.isdigit()] or ["misc", "fuzz", "cpp"]
    nums = [int(a) for a in argv if a.isdigit()]
    tmp = tempfile.mkdtemp(prefix="aic_prune_robust_")
    t0 = time.time()
    try:
        if "misc" in mode:
            run_misc(tmp)
        if "fuzz" in mode:
            run_fuzz(tmp, nums[0] if nums else 120, nums[1] if len(nums) > 1 else 2024)
        if "cpp" in mode:
            run_cpp(tmp)
        if "perf" in mode:
            run_perf(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%s in %.0fs" % ("SOME ROBUSTNESS TESTS FAILED" if FAILS else "ALL ROBUSTNESS TESTS PASSED", time.time() - t0))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
