#!/opt/aic_ref/bin/python
"""Regression tests for five review findings on scripts/prune_vocab.py (each section names the finding):

    /opt/aic_ref/bin/python tests/test_prune_vocab_review.py            # all sections
    /opt/aic_ref/bin/python tests/test_prune_vocab_review.py same io    # some of: same io family files closure

  same     the destination is the source under another name (symlink, '..' path, hard link, link to a source file):
           refused, or at least the source stays byte for byte as it was
  io       output-side failures (disk full, a file where a folder is needed) are named as such, leave nothing half
           written and keep a previous result; the staging folder is gone after a run and a stale one is swept by --force
  family   --family that contradicts a mark in tokenizer.json is refused; --family is still the way to decide when
           the file shows nothing or only a guess (ASCII-only vocabulary)
  files    the output has the files the source has (no vocab.json / merges.txt invented for a tokenizer.json-only
           byte-level model), for every family
  closure  the normaliser closure is a fixed point of the composed pipeline (NFKC then Lowercase)

Needs tokenizers, numpy, safetensors (the venv). Everything is generated on the fly in a temporary folder.
"""
import contextlib, errno, hashlib, io, json, os, random, resource, shutil, subprocess, sys, tempfile, time, unicodedata

import numpy as np
from safetensors.numpy import save_file
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "prune_vocab.py")
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import prune_vocab  # noqa: E402
import prune_vocab_fixtures as fx  # noqa: E402

FAILS = 0
STAGE = getattr(prune_vocab, "STAGE_PREFIX", ".prune_vocab_")      # the hidden staging folder of the output (see commit_stage)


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


def refusal(argv):
    """-> the message of the SystemExit the tool ends with, or None when it did not refuse."""
    try:
        run(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, str) else "exit %r" % (e.code,)
    return None


def cli(argv, limit=None):
    """The real command line in a child process (optionally with a file size limit). -> (returncode, stdout, stderr)"""
    def lim():
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    env = {k: v for k, v in os.environ.items() if k != "PRUNE_VOCAB_TRACEBACK"}
    r = subprocess.run([sys.executable, SCRIPT] + argv, capture_output=True, text=True, timeout=300, env=env, preexec_fn=lim if limit else None)
    return r.returncode, r.stdout, r.stderr


def weights(path, rows, hidden=4):
    rng = np.random.RandomState(1)
    save_file({"model.embed_tokens.weight": rng.randn(rows, hidden).astype("f4"), "model.layers.0.q_proj.weight": rng.randn(hidden, hidden).astype("f4")}, path, metadata={"format": "pt"})


def qwen_source(d, hidden=4, vocab=900):
    tok, ids, rows = fx.build_qwen_tokenizer(d, vocab=vocab)
    fx.jwrite({"model_type": "qwen3", "vocab_size": rows, "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|im_end|>"], "pad_token_id": ids["<|endoftext|>"],
               "tie_word_embeddings": True}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows, hidden)
    return d


def digest(d):
    """{relative path: sha256} of every file under d"""
    out = {}
    for root, _dirs, files in os.walk(d):
        for f in files:
            p = os.path.join(root, f)
            with open(p, "rb") as h:
                out[os.path.relpath(p, d)] = hashlib.sha256(h.read()).hexdigest()
    return out


def mismatches(src, dst, texts):
    rep = fx.jread(os.path.join(dst, "prune_report.json"))
    o2n = {old: new for new, old in enumerate(rep["new_to_old"])}
    a, b = Tokenizer.from_file(os.path.join(src, "tokenizer.json")), Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    return [s for s in texts if [o2n.get(i, -1) for i in a.encode(s).ids] != b.encode(s).ids]


# ---------------------------------------------------------------------------------------------------------------
def run_same(tmp):
    print("[same: a destination that is the source under another name]")
    src = qwen_source(os.path.join(tmp, "same_src"))
    before = digest(src)
    link = os.path.join(tmp, "same_link")
    os.symlink(src, link)
    for force in ([], ["--force"]):
        m = refusal([src, link] + force)
        check(m is not None and "same folder" in m and digest(src) == before,
              "a symlink to the source as destination %s is refused, the source is untouched (%s)" % ("with --force" if force else "", (m or "no error")[:70]))
    m = refusal([src, os.path.join(src, "..", os.path.basename(src)), "--force"])
    check(m is not None and "same folder" in m and digest(src) == before, "a '..' spelling of the source is refused (%s)" % (m or "no error")[:50])
    rel = os.path.relpath(src)
    m = refusal([src, rel + os.sep, "--force"])
    check(m is not None and "same folder" in m and digest(src) == before, "a relative path with a trailing slash is refused")
    parent_link = os.path.join(tmp, "same_parent_link")
    os.symlink(tmp, parent_link)
    m = refusal([src, os.path.join(parent_link, os.path.basename(src)), "--force"])
    check(m is not None and "same folder" in m and digest(src) == before, "a path through a symlinked parent folder is refused")
    # a destination file that is a link to a source file: the new file replaces the link, the source file is not written through
    for kind in ("symlink", "hardlink"):
        dst = os.path.join(tmp, "same_dst_" + kind)
        os.makedirs(dst)
        for name in ("model.safetensors", "config.json"):
            (os.symlink if kind == "symlink" else os.link)(os.path.join(src, name), os.path.join(dst, name))
        code, _ = run([src, dst, "--force"])
        rep = fx.jread(os.path.join(dst, "prune_report.json"))
        ok = code == 0 and digest(src) == before and not os.path.islink(os.path.join(dst, "model.safetensors")) and \
            os.path.getsize(os.path.join(dst, "model.safetensors")) == rep["bytes_after"] < rep["bytes_before"]
        check(ok, "--force into a folder whose model.safetensors / config.json are a %s to the source's: the source is not written through (%d -> %d bytes in the output)" %
              (kind, rep["bytes_before"], rep["bytes_after"]))
    # a symlink to a DIFFERENT folder is an ordinary destination
    other = os.path.join(tmp, "same_other")
    os.makedirs(other)
    os.symlink(other, os.path.join(tmp, "same_link2"))
    code, _ = run([src, os.path.join(tmp, "same_link2")])
    check(code == 0 and os.path.exists(os.path.join(other, "prune_report.json")) and digest(src) == before, "a symlink to another empty folder is a normal destination")
    # the identity test of the folders themselves
    check(prune_vocab.same_folder(src, link) and not prune_vocab.same_folder(src, other) and not prune_vocab.same_folder(src, os.path.join(tmp, "nope")), "same_folder: link yes, other folder no, missing folder no")


# ---------------------------------------------------------------------------------------------------------------
def run_io(tmp):
    print("[io: output-side failures]")
    src = qwen_source(os.path.join(tmp, "io_src"), hidden=96)       # the pruned model.safetensors (~200 KB) is the biggest file
    run([src, os.path.join(tmp, "io_ref")])
    ref = {n: os.path.getsize(os.path.join(tmp, "io_ref", n)) for n in os.listdir(os.path.join(tmp, "io_ref"))}
    limit = 120000     # bytes (RLIMIT_FSIZE: write() fails with EFBIG): the json files fit, the pruned model.safetensors does not
    check(max(v for k, v in ref.items() if k != "model.safetensors") < limit < ref["model.safetensors"], "the test limit (%d bytes) lies between the biggest json file (%d) and the pruned model (%d)" %
          (limit, max(v for k, v in ref.items() if k != "model.safetensors"), ref["model.safetensors"]))
    # --- a new destination
    dst = os.path.join(tmp, "io_new")
    code, out, err = cli([src, dst], limit)
    check(code != 0 and "cannot write the output" in err and "File too large" in err and "input files" not in err and "Traceback" not in err, "disk-full style failure is reported as an output problem: %s" % err.strip()[:110])
    check(not os.path.exists(dst), "nothing is left behind (the destination folder that was created is removed again)")
    # --- an existing empty destination stays empty, so a rerun needs no --force
    dst = os.path.join(tmp, "io_empty")
    os.makedirs(dst)
    code, out, err = cli([src, dst], limit)
    check(code != 0 and os.listdir(dst) == [], "an existing empty destination is empty again after the failure (%s)" % os.listdir(dst))
    code, out, err = cli([src, dst])
    check(code == 0 and os.path.exists(os.path.join(dst, "prune_report.json")), "and the rerun without --force works")
    check([n for n in os.listdir(dst) if n.startswith(STAGE)] == [], "no staging folder after a successful run (%s)" % sorted(os.listdir(dst)))
    # --- a previous complete result survives a failed --force rerun
    good = digest(dst)
    code, out, err = cli([src, dst, "--force"], limit)
    check(code != 0 and "cannot write the output" in err and digest(dst) == good, "a failed --force rerun keeps the previous result byte for byte")
    # --- the staging folder never survives a run, a stale one (killed run) does not make a successful run fail and is swept by --force
    stale = os.path.join(dst, STAGE + "killed")
    os.makedirs(stale)
    with open(os.path.join(stale, "model.safetensors"), "wb") as f:
        f.write(b"x" * 1000)
    code, out, err = cli([src, dst, "--force"])
    check(code == 0 and not os.path.exists(stale) and digest(dst) == good, "--force sweeps the staging folder a killed run left behind")
    # --- a file where a folder is needed
    afile = os.path.join(tmp, "io_afile")
    with open(afile, "w") as f:
        f.write("x")
    for target, what in ((afile, "the destination is a regular file"), (os.path.join(afile, "out"), "a parent of the destination is a regular file")):
        code, out, err = cli([src, target])
        check(code != 0 and "not a folder" in err and "input files" not in err and "Traceback" not in err and "family:" not in out, "%s -> %s (refused before any work)" % (what, err.strip()[:90]))
    # --- a directory where an output file is needed
    dst = os.path.join(tmp, "io_dirfile")
    os.makedirs(os.path.join(dst, "config.json"))
    m = refusal([src, dst, "--force"])
    check(m is not None and "it is a folder" in m and sorted(os.listdir(dst)) == ["config.json"], "a folder named config.json in the destination is refused, nothing written (%s)" % (m or "no error")[:60])
    # --- an I/O error in the middle of the model (partial file written) in-process, with the previous result in place
    dst = os.path.join(tmp, "io_mid")
    run([src, dst])
    good = digest(dst)
    real = prune_vocab.prune_safetensors

    def failing(s, d, *a, **k):
        with open(d, "wb") as f:
            f.write(b"partial")
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
    prune_vocab.prune_safetensors = failing
    try:
        m = refusal([src, dst, "--force"])
    finally:
        prune_vocab.prune_safetensors = real
    check(m is not None and "cannot write the output" in m and "No space left" in m and digest(dst) == good and not any(n.startswith(STAGE) for n in os.listdir(dst)),
          "ENOSPC in the middle of model.safetensors: named as such, previous result and folder content unchanged (%s)" % (m or "no error")[:60])
    # --- an I/O error on a file of the SOURCE while the output is written is a read problem, named as such
    dst = os.path.join(tmp, "io_read")

    def unreadable_source(s, d, *a, **k):
        raise OSError(errno.EIO, os.strerror(errno.EIO), os.path.join(src, "model.safetensors"))
    prune_vocab.prune_safetensors = unreadable_source
    try:
        m = refusal([src, dst])
    finally:
        prune_vocab.prune_safetensors = real
    check(m is not None and "cannot read" in m and "model.safetensors" in m and "cannot write" not in m and not os.path.exists(dst),
          "EIO on the source's model.safetensors while writing: reported as a read problem, nothing left (%s)" % (m or "no error")[:70])
    # --- a read-side failure keeps its own wording
    unreadable = os.path.join(tmp, "io_unreadable")
    shutil.copytree(src, unreadable)
    os.remove(os.path.join(unreadable, "special_tokens_map.json"))
    os.mkdir(os.path.join(unreadable, "special_tokens_map.json"))      # a folder where a file should be: open() fails with IsADirectoryError
    code, out, err = cli([unreadable, os.path.join(tmp, "io_unreadable_out")])
    check(code != 0 and "Traceback" not in err and "cannot write" not in err and os.path.exists(os.path.join(tmp, "io_unreadable_out")) is False, "an unreadable input file is still reported as an input problem, no destination created (%s)" % err.strip()[:80])


# ---------------------------------------------------------------------------------------------------------------
def plain_bpe_source(d):
    """BPE tokenizer.json that is neither byte-level (no ByteLevel, Arabic / Greek characters written as themselves) nor SentencePiece (no
    byte_fallback, no U+2581 pieces): automatic detection cannot tell, --family has to decide."""
    os.makedirs(d, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tr = trainers.BpeTrainer(vocab_size=700, special_tokens=["<unk>"], show_progress=False)
    tok.train_from_iterator([s for k in ("en", "ar", "el", "ru") for s in fx.SENT[k]] * 20, tr)
    tok.save(os.path.join(d, "tokenizer.json"))
    rows = tok.get_vocab_size()
    fx.jwrite({"model_type": "llama", "vocab_size": rows, "unk_token_id": 0}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    return d, rows


def ascii_bpe_source(d):
    """BPE tokenizer.json whose pieces are all ASCII and that has no ByteLevel mark and no byte_fallback / U+2581: it reads as both families."""
    os.makedirs(d, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([s.encode("ascii", "ignore").decode() for s in fx.SENT["en"]] * 20, trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"], show_progress=False))
    tok.save(os.path.join(d, "tokenizer.json"))
    rows = tok.get_vocab_size()
    fx.jwrite({"model_type": "llama", "vocab_size": rows, "unk_token_id": 0}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    return d


def run_family(tmp):
    print("[family: --family against what tokenizer.json shows]")
    q = qwen_source(os.path.join(tmp, "fam_qwen"))
    auto = os.path.join(tmp, "fam_auto")
    run([q, auto])
    n_auto = fx.jread(os.path.join(auto, "prune_report.json"))["new_tokens"]
    m = refusal([q, os.path.join(tmp, "fam_bad"), "--family", "bpe-sentencepiece"])
    check(m is not None and "contradicts" in m and "ByteLevel" in m and "--family bpe-bytelevel" in m and not os.path.exists(os.path.join(tmp, "fam_bad")),
          "--family bpe-sentencepiece on a byte-level tokenizer is refused, naming the evidence and the right family: %s" % (m or "no error")[:100])
    ok_dir = os.path.join(tmp, "fam_ok")
    run([q, ok_dir, "--family", "bpe-bytelevel"])
    check(fx.jread(os.path.join(ok_dir, "prune_report.json"))["new_tokens"] == n_auto, "--family bpe-bytelevel on a byte-level tokenizer keeps the same %d tokens as auto" % n_auto)
    g = os.path.join(tmp, "fam_gemma")
    tok, ids, rows = fx.build_gemma_tokenizer(g, vocab=1000)
    fx.jwrite({"model_type": "gemma3_text", "vocab_size": rows, "bos_token_id": ids["<bos>"], "eos_token_id": ids["<eos>"], "pad_token_id": ids["<pad>"]}, os.path.join(g, "config.json"))
    weights(os.path.join(g, "model.safetensors"), rows)
    for fam in ("bpe-bytelevel", "whisper"):
        m = refusal([g, os.path.join(tmp, "fam_bad_" + fam), "--family", fam])
        check(m is not None and "contradicts" in m and "--family bpe-sentencepiece" in m, "--family %s on a SentencePiece-style tokenizer is refused: %s" % (fam, (m or "no error")[:90]))
    m = refusal([g, os.path.join(tmp, "fam_gemma_ok"), "--family", "bpe-sentencepiece"])
    check(m is None, "--family bpe-sentencepiece on a SentencePiece-style tokenizer is accepted")
    # when the file shows nothing, --family is the way to decide (not refused, and it works)
    p, rows = plain_bpe_source(os.path.join(tmp, "fam_plain"))
    m = refusal([p, os.path.join(tmp, "fam_plain_auto")])
    check(m is not None and "pass --family" in m, "a plain BPE vocabulary is not detected automatically (%s)" % (m or "no error")[:60])
    m = refusal([p, os.path.join(tmp, "fam_plain_sp"), "--family", "bpe-sentencepiece"])
    rep = fx.jread(os.path.join(tmp, "fam_plain_sp", "prune_report.json")) if m is None else None
    texts = [s for k in ("en", "ar") for s in fx.SENT[k]]
    check(m is None and rep["family"] == "bpe-sentencepiece" and 0 < rep["new_tokens"] < rep["old_tokens"] and not mismatches(p, os.path.join(tmp, "fam_plain_sp"), texts),
          "--family bpe-sentencepiece decides for it: %s" % ("%d of %d tokens kept, English / Arabic text tokenises as before" % (rep["new_tokens"], rep["old_tokens"]) if rep else m))
    # a vocabulary that only LOOKS byte-level (every piece is ASCII, no ByteLevel mark in the file) is a guess: --family overrules it, with a note
    a = ascii_bpe_source(os.path.join(tmp, "fam_ascii"))
    for fam in ("bpe-sentencepiece", "bpe-bytelevel"):
        out = os.path.join(tmp, "fam_ascii_" + fam)
        m = refusal([a, out, "--family", fam])
        rep = fx.jread(os.path.join(out, "prune_report.json")) if m is None else None
        notes = [n for n in rep["notes"] if "overrules" in n] if rep else []
        check(m is None and rep["family"] == fam and bool(notes) == (fam == "bpe-sentencepiece"),
              "an ASCII-only BPE vocabulary (guessed byte-level): --family %s is accepted%s" % (fam, ", with a note in the report" if notes else ", no note needed" if m is None else ": " + m[:60]))


# ---------------------------------------------------------------------------------------------------------------
def run_files(tmp):
    print("[files: the output has the files the source has]")
    sys.path.insert(0, HERE)
    import test_prune_vocab_robust as rb       # small sources of the five families (its own checks are not run)
    srcs = rb.small_sources(os.path.join(tmp, "files"))
    ll = os.path.join(tmp, "files_llama3")
    tok, ids, rows = fx.build_llama3_tokenizer(ll)
    fx.jwrite({"model_type": "llama", "vocab_size": rows, "bos_token_id": ids["<|begin_of_text|>"], "eos_token_id": ids["<|eot_id|>"], "tie_word_embeddings": True}, os.path.join(ll, "config.json"))
    weights(os.path.join(ll, "model.safetensors"), rows)
    srcs["llama3 (tokenizer.json only)"] = ll
    for name, s in srcs.items():
        d = os.path.join(tmp, "files_out_" + name.split()[0])
        run([s, d])
        extra = set(os.listdir(d)) - set(os.listdir(s)) - {"prune_report.json"}
        check(not extra, "%s: the output holds no file the source did not have%s" % (name, " (invented: %s)" % sorted(extra) if extra else ""))
    d = os.path.join(tmp, "files_out_llama3")
    rep = fx.jread(os.path.join(d, "prune_report.json"))
    check(not os.path.exists(os.path.join(d, "vocab.json")) and not os.path.exists(os.path.join(d, "merges.txt")) and any("tokenizer.json only" in n for n in rep["notes"]),
          "llama3: no vocab.json / merges.txt written, and the report says why")
    mm = mismatches(ll, d, fx.allowed_texts(random.Random(5), 120))
    check(not mm, "llama3: the tokenizer.json is still pruned correctly (ignore_merges kept; %d of 120 strings differ)" % len(mm))
    # a source that has only one of the two files gets only that one
    only = os.path.join(tmp, "files_vocab_only")
    shutil.copytree(srcs["bpe-bytelevel"], only)
    os.remove(os.path.join(only, "merges.txt"))
    d = os.path.join(tmp, "files_out_vocab_only")
    run([only, d])
    check(os.path.exists(os.path.join(d, "vocab.json")) and not os.path.exists(os.path.join(d, "merges.txt")), "a source with vocab.json but no merges.txt gets only vocab.json")
    d = os.path.join(tmp, "files_out_bpe-bytelevel")
    check(os.path.exists(os.path.join(d, "vocab.json")) and os.path.exists(os.path.join(d, "merges.txt")), "a source with both gets both (as before)")


# ---------------------------------------------------------------------------------------------------------------
def composed(ch):
    """What the pipeline NFKC -> Lowercase does to one character."""
    return unicodedata.normalize("NFKC", ch).lower()


def run_closure(tmp):
    print("[closure: the normaliser closure is a fixed point of the composed pipeline]")
    cs = prune_vocab.make_charset(["en"])
    wide = cs.widened(["NFKC", "lower"])
    check(0x190 in wide and 0x25B in wide and 0x2107 in cs and 0x190 not in cs and 0x25B not in cs, "U+2107 -> NFKC U+0190 -> lower U+025B: both are in the widened set (the first step alone found only U+0190)")
    chars = [chr(c) for c in wide.codepoints()]
    open_ = [ch for ch in chars if any(ord(x) not in wide for x in unicodedata.normalize("NFKC", ch) + unicodedata.normalize("NFKC", ch).lower() + ch.lower())]
    check(not open_, "closed: no member's NFKC / lower image (nor the lower image of its NFKC image) lies outside the set (%d members)" % len(chars))
    for forms in (["NFKC"], ["lower"], ["NFC"], ["strip", "lower"], []):
        w = cs.widened(forms)
        check(all(ord(c) in w for ch in (chr(x) for x in w.codepoints()) for f in forms for c in
                  ("".join(x for x in unicodedata.normalize("NFD", ch) if unicodedata.category(x) != "Mn") if f == "strip" else ch.lower() if f == "lower" else unicodedata.normalize(f, ch))),
              "forms %s: the widened set is closed under every form" % (forms or "none"))
    # --- end to end: byte-level BPE with the normaliser Sequence[NFKC, Lowercase]
    d = os.path.join(tmp, "clo_src")
    os.makedirs(d)
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    base = prune_vocab.make_charset(["en", "ar"])
    risky = [ch for ch in (chr(c) for c in base.codepoints()) if any(ord(x) not in base for x in composed(ch)) and ch.isprintable()]
    check(len(risky) > 20 and "ℇ" in risky, "%d characters of the kept ranges leave them under NFKC + lower-casing (the cases that matter)" % len(risky))
    corpus = fx.training_corpus(1)[:1200] + ["a %s b %s%s c" % (ch, ch, ch) for ch in risky] * 30
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=2600, special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.save(os.path.join(d, "tokenizer.json"))
    rows = tok.get_vocab_size()
    fx.jwrite({"model_type": "qwen3", "vocab_size": rows, "tie_word_embeddings": True}, os.path.join(d, "config.json"))
    weights(os.path.join(d, "model.safetensors"), rows)
    out = os.path.join(tmp, "clo_out")
    code, text = run([d, out, "--keep", "en"])
    check("normaliser closure: NFKC+lower" in text, "the closure forms are reported: %s" % text.splitlines()[0][:80])
    texts = ["a %s b" % ch for ch in risky] + ["a ℇ b", "xℇℇy ℇ"]
    bad = mismatches(d, out, texts)
    check(not bad, "every kept character whose composed image leaves the set tokenises as before after pruning (%d of %d strings differ%s)" %
          (len(bad), len(texts), ": %r" % bad[:3] if bad else ""))
    o, n = Tokenizer.from_file(os.path.join(d, "tokenizer.json")), Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
    check(o.encode("a ℇ b").tokens == n.encode("a ℇ b").tokens, "'a ℇ b' -> %s in both" % n.encode("a ℇ b").tokens)


SECTIONS = {"same": run_same, "io": run_io, "family": run_family, "files": run_files, "closure": run_closure}


def main(argv):
    want = [a for a in argv if not a.startswith("-")] or list(SECTIONS)
    unknown = [w for w in want if w not in SECTIONS]
    if unknown:
        print("unknown section:", ", ".join(unknown), "(one of: %s)" % ", ".join(SECTIONS))
        return 2
    tmp = tempfile.mkdtemp(prefix="aic_prune_review_")
    t0 = time.time()
    try:
        for w in want:
            SECTIONS[w](tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%s in %.0fs" % ("SOME REVIEW TESTS FAILED" if FAILS else "ALL REVIEW TESTS PASSED", time.time() - t0))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
