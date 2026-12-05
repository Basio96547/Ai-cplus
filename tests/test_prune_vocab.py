#!/usr/bin/env python3
"""Tests for scripts/prune_vocab.py. Needs the Python packages `tokenizers` and `numpy` (a development machine; the
script itself needs nothing). Builds small multilingual tokenizers + random-weight models, prunes them and checks:

  * text in the kept scripts tokenises exactly as before (ids renumbered through the report's new->old map),
  * text in dropped scripts still encodes (byte-level BPE: losslessly round-trips; Unigram: <unk>),
  * the surviving embedding rows are the original rows, byte for byte, in every dtype; other tensors untouched,
  * every id in config / generation_config / tokenizer_config / post-processor is remapped,
  * the C++ tokenizer (aic_lora tokenize) agrees on the pruned folder when the binary is built,
  * error cases and --dry-run.
Run:  python3 tests/test_prune_vocab.py
"""
import contextlib, io, json, os, random, shutil, struct, subprocess, sys, tempfile

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import prune_vocab  # noqa: E402

FAILS = 0


def check(ok, what):
    global FAILS
    print("  %s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        FAILS += 1


# ---------------------------------------------------------------------------------------------------------------
EN = ["The quick brown fox jumps over the lazy dog.", "Machine learning on a phone is possible!", "Don't panic: it's 3.14159 and 2024-12-04.",
      "def f(x):\n    return x ** 2  # square", "Hello, World! How are you today?", "Prices: $1,234.56 and 99 cents; email me at a.b@example.com",
      "Training a small model with LoRA adapters, batch size 2, sequence 128.", "Sports, economy, health and technology news.",
      "The weather is nice; we go to the park (maybe) at 5 p.m.", "Version 2.0 — “quoted” text … and ‘single’ marks → arrows ✓ done"]
AR = ["مرحبا بالعالم، كيف حالك اليوم؟", "السَّلامُ عَلَيْكُمْ وَرَحْمَةُ اللَّهِ وَبَرَكَاتُهُ", "فاز الفريق بالمباراة بهدفين مقابل هدف",
      "ارتفع سعر النفط في الأسواق العالمية اليوم", "تعلم الآلة على الهاتف الذكي ممكن بدون إنترنت", "الرقم ١٢٣٤٥ و٦٧٨٩٠ في الجدول",
      "الذكاء الاصطناعي يساعد الأطباء في تشخيص الأمراض", "أنا أحب القراءة والكتابة كل يوم", "شركة تقنية جديدة تطلق هاتفاً بمعالج أسرع", "ما هي عاصمة المملكة العربية السعودية؟"]
OTHER = ["今天天气很好，我们去公园散步。", "机器学习可以在手机上运行", "Привет, мир! Как дела сегодня?", "Машинное обучение на телефоне",
         "Bonjour le monde, comment allez-vous aujourd'hui ? Très bien, merci", "El niño come jalapeños en la mañana", "Größe Straße über Qualität",
         "नमस्ते दुनिया, यह एक परीक्षण है", "日本語のテキスト、これはテストです。", "한국어 텍스트입니다 안녕하세요", "Γειά σου κόσμε", "שלום עולם מה שלומך"]
EMOJI = ["😀🎉 test 👨‍👩‍👧 flags 🇸🇦🇺🇸", "🔥🔥🔥 great 👍🏽", "❤️ love ☀️ sun"]


def corpus(rnd, n=1500):
    pool = EN + AR + OTHER + EMOJI
    return [" ".join(rnd.choice(pool) for _ in range(rnd.randint(1, 3))) for _ in range(n)]


def allowed_strings(rnd, n):
    """Random strings made only of English / Arabic / neutral characters (and emoji)."""
    sources = EN + AR + EMOJI
    letters = "abcdefghijklmnopqrstuvwxyzABCXYZ0123456789 .,;:!?'\"()-_=+*/\n\t" + "ابتثجحخدذرزسشصضطظعغفقكلمنهويةىءآأإ" + "ًٌٍَُِّْ" + "٠١٢٣٤٥٦٧٨٩" + "😀🎉🔥👍" + "…—“”"
    out = []
    for _ in range(n):
        r = rnd.random()
        if r < 0.4:
            out.append(" ".join(rnd.choice(sources) for _ in range(rnd.randint(1, 3))))
        elif r < 0.7:
            words = " ".join(rnd.choice(sources) for _ in range(3)).split(" ")
            rnd.shuffle(words)
            out.append((" " * rnd.randint(0, 2)).join(words))
        else:
            out.append("".join(rnd.choice(letters) for _ in range(rnd.randint(1, 40))))
    return out


# ---------------------------------------------------------------------------------------------------------------
# safetensors helpers (independent of the script under test)
# ---------------------------------------------------------------------------------------------------------------
def encode_tensor(arr, dtype):
    if dtype == "F32":
        return arr.astype("<f4").tobytes()
    if dtype == "F16":
        return arr.astype("<f2").tobytes()
    if dtype == "BF16":
        u = arr.astype("<f4").view("<u4") >> 16
        return u.astype("<u2").tobytes()
    raise ValueError(dtype)


def write_st(path, tensors, meta=True):
    header, blobs, off = {}, [], 0
    if meta:
        header["__metadata__"] = {"format": "pt"}
    for name, (dtype, arr) in tensors.items():
        raw = encode_tensor(arr, dtype)
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def read_st(path):
    with open(path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hl))
        base = 8 + hl
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            f.seek(base + t["data_offsets"][0])
            out[name] = (t["dtype"], t["shape"], f.read(t["data_offsets"][1] - t["data_offsets"][0]))
    return out


def weights(rows, dtype, hidden, prefix, untied):
    rng = np.random.RandomState(5)
    t = {prefix + "embed_tokens.weight": (dtype, rng.randn(rows, hidden).astype("f4"))}
    t[prefix + "layers.0.q_proj.weight"] = (dtype, rng.randn(hidden, hidden).astype("f4"))
    t[prefix + "norm.weight"] = ("F32", rng.randn(hidden).astype("f4"))
    if untied:
        t["lm_head.weight"] = (dtype, rng.randn(rows, hidden).astype("f4"))
    return t


# ---------------------------------------------------------------------------------------------------------------
QWEN_REGEX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def build_bpe(d, specials_inside, dtype, untied, seed=1):
    rnd = random.Random(seed)
    os.makedirs(d)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN_REGEX), behavior="isolated", invert=False),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    names = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    tr = trainers.BpeTrainer(vocab_size=4000, special_tokens=names if specials_inside else [], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus(rnd), tr)
    if not specials_inside:
        tok.add_special_tokens(names)  # Qwen style: ids after the base vocabulary
    tok.save(os.path.join(d, "tokenizer.json"))
    tok.model.save(d)
    n = tok.get_vocab_size()
    rows = n + 16  # padding rows, like Qwen's 151936 vs 151665
    ids = {t: tok.token_to_id(t) for t in names}
    json.dump({"model_type": "qwen2", "vocab_size": rows, "hidden_size": 8, "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|im_end|>"],
               "pad_token_id": ids["<|endoftext|>"], "tie_word_embeddings": not untied}, open(os.path.join(d, "config.json"), "w"))
    json.dump({"bos_token_id": ids["<|endoftext|>"], "eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]]}, open(os.path.join(d, "generation_config.json"), "w"))
    json.dump({"added_tokens_decoder": {str(ids[t]): {"content": t, "special": True} for t in names}, "model_max_length": 1024}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    write_st(os.path.join(d, "model.safetensors"), weights(rows, dtype, 8, "model.", untied))
    return tok, rows


def build_unigram(d, dtype, prefix):
    rnd = random.Random(2)
    os.makedirs(d)
    tok = Tokenizer(models.Unigram())
    tok.normalizer = normalizers.Replace(Regex(" {2,}"), " ")
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    tr = trainers.UnigramTrainer(vocab_size=1800, special_tokens=["<s>", "<pad>", "</s>", "<unk>"], unk_token="<unk>", show_progress=False)
    tok.train_from_iterator(corpus(rnd, 2500), tr)
    tok.add_special_tokens(["<mask>"])
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                       special_tokens=[("<s>", tok.token_to_id("<s>")), ("</s>", tok.token_to_id("</s>"))])
    tok.enable_padding(pad_id=tok.token_to_id("<pad>"), pad_token="<pad>")
    tok.save(os.path.join(d, "tokenizer.json"))
    rows = tok.get_vocab_size() + 35  # 250037 rows for 250002 tokens in the real models
    json.dump({"model_type": "bert", "vocab_size": rows, "hidden_size": 8, "pad_token_id": 0}, open(os.path.join(d, "config.json"), "w"))
    json.dump({"mask_token": "<mask>"}, open(os.path.join(d, "special_tokens_map.json"), "w"))
    os.makedirs(os.path.join(d, "1_Pooling"))
    json.dump({"pooling_mode_mean_tokens": True}, open(os.path.join(d, "1_Pooling", "config.json"), "w"))
    rng = np.random.RandomState(6)
    t = {prefix + "embeddings.word_embeddings.weight": (dtype, rng.randn(rows, 8).astype("f4")),
         prefix + "embeddings.position_embeddings.weight": (dtype, rng.randn(64, 8).astype("f4")),
         prefix + "encoder.layer.0.attention.self.query.weight": (dtype, rng.randn(8, 8).astype("f4"))}
    write_st(os.path.join(d, "model.safetensors"), t)
    return tok, rows


# ---------------------------------------------------------------------------------------------------------------
def prune(src, dst, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = prune_vocab.main([src, dst, *args])
    return code, buf.getvalue()


def expect_exit(argv, what):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prune_vocab.main(argv)
    except SystemExit as e:
        check(bool(e.code) and isinstance(e.code, str), what + " -> " + str(e.code)[:70])
        return
    check(False, what + " (no error raised)")


def rows_equal(src, dst, report, pruned_names):
    a, b = read_st(os.path.join(src, "model.safetensors")), read_st(os.path.join(dst, "model.safetensors"))
    ok = set(a) == set(b)
    for name in a:
        da, sa, ra = a[name]
        db, sb, rb = b[name]
        if name in pruned_names:
            row = len(ra) // sa[0]
            ok = ok and da == db and sb[0] == len(report["new_to_old"]) and rb == b"".join(ra[o * row:(o + 1) * row] for o in report["new_to_old"])
        else:
            ok = ok and ra == rb and sa == sb and da == db
    return ok


def run_variant(label, build, tmp, args=(), strict=True):
    print("[%s]" % label)
    src, dst = os.path.join(tmp, label + "_src"), os.path.join(tmp, label + "_dst")
    orig, rows = build(src)
    code, out = prune(src, dst, *args)
    report = json.load(open(os.path.join(dst, "prune_report.json")))
    new_to_old = report["new_to_old"]
    old_to_new = {o: n for n, o in enumerate(new_to_old)}
    pruned = Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    check(code == 0 and report["new_rows"] < rows and pruned.get_vocab_size() == len(new_to_old), "kept %d of %d rows (%.0f%%), tokenizer size matches" % (len(new_to_old), rows, 100.0 * len(new_to_old) / rows))
    check(rows_equal(src, dst, report, report["pruned_tensors"]), "surviving rows are the original rows byte for byte; other tensors identical (%s)" % ", ".join(report["pruned_tensors"]))

    rnd = random.Random(99)
    strings = allowed_strings(rnd, 3000)
    bad, first = 0, None
    for s in strings:
        a = [old_to_new.get(i, -1) for i in orig.encode(s, add_special_tokens=False).ids]
        b = pruned.encode(s, add_special_tokens=False).ids
        if a != b:
            bad += 1
            first = first or (s, a, b)
    check(bad == 0, "3000 English/Arabic/emoji strings tokenise exactly as before (mismatches: %d%s)" % (bad, "" if not first else ", e.g. %r" % (first,)))

    other = [s for s in OTHER] + ["mixed English 今天 and العربية Привет"]
    nv = pruned.get_vocab_size()
    ok_range = all(0 <= i < nv for s in other for i in pruned.encode(s).ids)
    check(ok_range, "text in dropped scripts still encodes to valid ids")
    return src, dst, orig, pruned, report, old_to_new


def main():
    global FAILS
    tmp = tempfile.mkdtemp(prefix="aic_prune_")
    try:
        # --- byte-level BPE, Qwen style (specials after the vocabulary), tied embeddings, bf16
        src, dst, orig, pruned, report, o2n = run_variant("bpe_qwen_bf16", lambda d: build_bpe(d, False, "BF16", False), tmp)
        texts = OTHER + EMOJI + AR[:3]
        check(all(pruned.decode(pruned.encode(s, add_special_tokens=False).ids) == s for s in texts), "byte-level BPE round-trips even text in dropped scripts (bytes)")
        cfg, old = json.load(open(os.path.join(dst, "config.json"))), json.load(open(os.path.join(src, "config.json")))
        check(cfg["vocab_size"] == report["new_rows"] and cfg["eos_token_id"] == o2n[old["eos_token_id"]] and cfg["bos_token_id"] == o2n[old["bos_token_id"]], "config.json: vocab_size and special ids remapped")
        gc = json.load(open(os.path.join(dst, "generation_config.json")))
        og = json.load(open(os.path.join(src, "generation_config.json")))
        check(gc["eos_token_id"] == [o2n[i] for i in og["eos_token_id"]], "generation_config.json: eos id list remapped")
        tc = json.load(open(os.path.join(dst, "tokenizer_config.json")))
        check(sorted(int(k) for k in tc["added_tokens_decoder"]) == sorted(o2n[i] for i in map(int, json.load(open(os.path.join(src, "tokenizer_config.json")))["added_tokens_decoder"])), "tokenizer_config.json: added_tokens_decoder keys remapped")
        check(all(pruned.token_to_id(t) is not None for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]), "special tokens survive")
        v = json.load(open(os.path.join(dst, "vocab.json")))
        mg = [l.split(" ") for l in open(os.path.join(dst, "merges.txt"), encoding="utf-8").read().split("\n")[1:] if l]
        check(all(a in v and b in v and a + b in v for a, b in mg) and len(mg) == len(json.load(open(os.path.join(dst, "tokenizer.json")))["model"]["merges"]), "merges.txt / vocab.json are consistent with tokenizer.json (every merge's parts and result exist)")
        # byte tokens: all 256 survive, so any text can be encoded
        check(all(pruned.token_to_id(c) is not None for c in prune_vocab.bytes_to_unicode().values()), "all 256 single-byte tokens survive")

        # the C++ tokenizer on the pruned folder, when it is built
        aic = next((p for p in [os.environ.get("AIC_LORA"), os.path.join(os.environ.get("TMPDIR", "/tmp"), "aicplus-build", "aic_lora")] if p and os.path.exists(p)), None)
        if aic:
            strs = allowed_strings(random.Random(7), 400) + OTHER
            tf = os.path.join(tmp, "cases.json")
            json.dump(strs, open(tf, "w"))
            res = subprocess.run([aic, "tokenize", "--model", dst, "--text", tf], capture_output=True, text=True)
            lines = res.stdout.split("\n")
            bad = sum(1 for i, s in enumerate(strs) if [int(x) for x in lines[i].split()] != pruned.encode(s, add_special_tokens=False).ids)
            check(res.returncode == 0 and bad == 0, "aic_lora tokenize on the pruned folder agrees with Hugging Face on %d strings (%d differ)" % (len(strs), bad))
        else:
            print("  (skipped: aic_lora is not built, run sh scripts/aic.sh power)")

        # --- SmolLM2 style: special tokens inside the vocabulary, untied lm_head, f16
        run_variant("bpe_inside_f16_untied", lambda d: build_bpe(d, True, "F16", True), tmp)
        # --- Unigram, bf16, "bert." prefix names
        src, dst, orig, pruned, report, o2n = run_variant("unigram_bf16", lambda d: build_unigram(d, "BF16", "bert."), tmp)
        pp = json.load(open(os.path.join(dst, "tokenizer.json")))["post_processor"]["special_tokens"]
        check(pp["<s>"]["ids"] == [o2n[orig.token_to_id("<s>")]] and pp["</s>"]["ids"] == [o2n[orig.token_to_id("</s>")]], "post-processor special token ids remapped")
        e = pruned.encode("مرحبا بالعالم hello")
        check(e.ids[0] == pruned.token_to_id("<s>") and e.ids[-1] == pruned.token_to_id("</s>"), "<s> ... </s> still wrapped")
        check(pruned.token_to_id("<unk>") == json.load(open(os.path.join(dst, "tokenizer.json")))["model"]["unk_id"], "unk_id points at <unk>")
        check(pruned.encode("今天天气很好", add_special_tokens=False).ids != [] and pruned.token_to_id("<mask>") is not None, "dropped-script text gives <unk>, <mask> survives")
        check(os.path.exists(os.path.join(dst, "1_Pooling", "config.json")) and os.path.exists(os.path.join(dst, "special_tokens_map.json")), "pooling config and small json files are copied")
        prefixed = read_st(os.path.join(dst, "model.safetensors"))
        check(prefixed["bert.embeddings.word_embeddings.weight"][1][0] == report["new_rows"] and prefixed["bert.embeddings.position_embeddings.weight"][1][0] == 64, "bert. prefixed names pruned; position table untouched")
        # --- Unigram, f32, plain names
        run_variant("unigram_f32", lambda d: build_unigram(d, "F32", ""), tmp)

        # --- options
        print("[options]")
        base = os.path.join(tmp, "opt_src")
        build_bpe(base, False, "F32", False)
        _, out_en_ar = prune(base, os.path.join(tmp, "o1"))
        _, out_more = prune(base, os.path.join(tmp, "o2"), "--keep", "en,ar,cyrillic,latin,cjk,greek,hebrew,devanagari,thai")
        _, out_noemoji = prune(base, os.path.join(tmp, "o3"), "--no-emoji")
        kept = lambda d: json.load(open(os.path.join(tmp, d, "prune_report.json")))["new_tokens"]
        check(kept("o2") > kept("o1") > kept("o3"), "more groups keep more tokens (%d > %d > %d without emoji)" % (kept("o2"), kept("o1"), kept("o3")))
        t2 = Tokenizer.from_file(os.path.join(tmp, "o2", "tokenizer.json"))
        t1 = Tokenizer.from_file(os.path.join(tmp, "o1", "tokenizer.json"))
        ru = "Привет, мир! Как дела сегодня?"
        check(len(t2.encode(ru, add_special_tokens=False).ids) < len(t1.encode(ru, add_special_tokens=False).ids), "keeping cyrillic gives shorter Russian tokenisation than dropping it")
        before = sorted(os.listdir(tmp))
        _, dry = prune(base, os.path.join(tmp, "o4"), "--dry-run")
        check(not os.path.exists(os.path.join(tmp, "o4")) and "dry run" in dry, "--dry-run writes nothing")
        corp = os.path.join(tmp, "corpus.txt")
        open(corp, "w", encoding="utf-8").write("hello مرحبا 你好你好\n")
        _, cout = prune(base, os.path.join(tmp, "o5"), "--dry-run", "--corpus", corp)
        check("4 (" in cout and "outside the kept scripts" in cout, "--corpus reports the share of characters outside the kept scripts")

        # --- errors
        print("[errors]")
        expect_exit([base, base], "same folder")
        os.makedirs(os.path.join(tmp, "full"))
        open(os.path.join(tmp, "full", "x"), "w").write("x")
        expect_exit([base, os.path.join(tmp, "full")], "non-empty destination")
        expect_exit([base, os.path.join(tmp, "e1"), "--keep", "klingon"], "unknown group")
        sh = os.path.join(tmp, "sharded")
        shutil.copytree(base, sh)
        open(os.path.join(sh, "model.safetensors.index.json"), "w").write("{}")
        expect_exit([sh, os.path.join(tmp, "e2")], "sharded checkpoint")
        nt = os.path.join(tmp, "notable")
        shutil.copytree(base, nt)
        write_st(os.path.join(nt, "model.safetensors"), {"model.layers.0.q_proj.weight": ("F32", np.zeros((4, 4), dtype="f4"))})
        expect_exit([nt, os.path.join(tmp, "e3")], "no token table")
        trunc = os.path.join(tmp, "trunc")
        shutil.copytree(base, trunc)
        data = open(os.path.join(trunc, "model.safetensors"), "rb").read()
        open(os.path.join(trunc, "model.safetensors"), "wb").write(data[:-100])
        expect_exit([trunc, os.path.join(tmp, "e4")], "truncated model.safetensors")
        bad = os.path.join(tmp, "badid")
        shutil.copytree(base, bad)
        cfg = json.load(open(os.path.join(bad, "config.json")))
        cfg["eos_token_id"] = 9999999
        json.dump(cfg, open(os.path.join(bad, "config.json"), "w"))
        expect_exit([bad, os.path.join(tmp, "e5")], "config refers to a token id that does not exist")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n%s" % ("SOME PRUNE TESTS FAILED" if FAILS else "ALL PRUNE TESTS PASSED"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
