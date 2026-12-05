#!/opt/aic_ref/bin/python
"""Family tests for scripts/prune_vocab.py against the REAL transformers / tokenizers classes with random-init tiny models.

Run (needs the venv with torch, transformers 5.x, tokenizers, sentencepiece, numpy; the C++ suites never run this):

    /opt/aic_ref/bin/python tests/test_prune_vocab_families.py                  # every family and variant (a few minutes)
    /opt/aic_ref/bin/python tests/test_prune_vocab_families.py gemma3 whisper   # only these
    /opt/aic_ref/bin/python tests/test_prune_vocab_families.py --list

The old synthetic tests (tests/test_prune_vocab.py) still run with plain python3 (tokenizers + numpy only).
Options, refusals, the fuzz run, the timing on 250k-piece files and the comparison with the C++ tokenizer are in
tests/test_prune_vocab_robust.py (same venv, no torch needed).

What is checked for every family (a tiny model with a tokenizer trained on a multi-script corpus: English, Arabic with
tashkeel, French / German / Spanish accents, Russian, Greek, Hebrew, Hindi, Thai, Chinese, Japanese, Korean, emoji, digits,
code; about 6000 tokens so that a good part of them belongs to other scripts), saved with save_pretrained so that the
folder looks like a hub download:
  (a) AutoTokenizer.from_pretrained(pruned) loads and, for >= 500 allowed-script strings (mixed en/ar, emoji, numbers,
      newlines, tashkeel, special tokens inside the text, Gemma chat markers ...), yields EXACTLY new_id[old_id] of the
      original tokenizer; decode(encode(x)) equals the original's decode; text in dropped scripts still encodes.
  (b) model outputs after remapping: logits_pruned == logits_original[..., kept_old_ids] (float32, <= 1e-6) for decoder
      LMs; hidden states / pooled output identical for BERT / DistilBERT / XLM-R; Whisper encoder output identical and
      decoder logits equal on the kept ids for random input features and a prompt built from the REMAPPED specials.
  (c) greedy generation from the pruned model equals the original greedy loop restricted to the kept tokens (the
      original with the dropped tokens' logits set to -inf), 20 steps.
  (d) Whisper: model.generate with forced language / task from the pruned generation_config works, language
      detection only chooses among the kept languages and matches the original restricted to them.
  (e) AutoModel*.from_pretrained(pruned) loads without missing / unexpected / mismatched keys and without warnings.
Not verified here (no network): behaviour with real pretrained weights and the real files of the hub repositories.
"""
import contextlib, io, json, logging, os, random, shutil, subprocess, sys, tempfile, time

import numpy as np
import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import prune_vocab  # noqa: E402
import prune_vocab_fixtures as fx  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(4)
FAILS = 0
RESULTS = {}


def check(ok, what):
    global FAILS
    print("  %s %s" % ("ok  " if ok else "FAIL", what), flush=True)
    if not ok:
        FAILS += 1
    return ok


def prune(src, dst, *args):
    buf = io.StringIO()
    t = time.time()
    with contextlib.redirect_stdout(buf):
        code = prune_vocab.main([src, dst, *args])
    return code, buf.getvalue(), time.time() - t


def read_report(dst):
    return fx.jread(os.path.join(dst, "prune_report.json"))


def expect_exit(argv, what, must_contain=None):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prune_vocab.main(argv)
    except SystemExit as e:
        ok = bool(e.code) and isinstance(e.code, str) and (must_contain is None or must_contain in e.code)
        check(ok, "%s -> %s" % (what, str(e.code)[:110]))
        return
    check(False, what + " (no error raised)")


# ---------------------------------------------------------------------------------------------------------------
# Generic checks
# ---------------------------------------------------------------------------------------------------------------
class LogCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append(record.getMessage())


def load_clean(cls, path, label, **kw):
    """e) loads a folder with AutoModel* and requires: no missing / unexpected / mismatched keys, no warnings from transformers."""
    cap = LogCapture()
    lg = logging.getLogger("transformers")
    lg.addHandler(cap)
    try:
        model, info = cls.from_pretrained(path, dtype=torch.float32, output_loading_info=True, **kw)
    finally:
        lg.removeHandler(cap)
    bad = {k: v for k, v in info.items() if v}
    check(not bad and not cap.records, "%s: AutoModel loads without missing / unexpected / mismatched keys and without warnings%s" %
          (label, "" if not (bad or cap.records) else " -> %s %s" % (bad, cap.records[:2])))
    return model.eval()


def tokenizer_checks(label, src, dst, texts, report):
    """a) ids of the pruned tokenizer == remapped ids of the original; decode equal; dropped-script text encodes."""
    o = AutoTokenizer.from_pretrained(src)
    n = AutoTokenizer.from_pretrained(dst)
    o2n = {old: new for new, old in enumerate(report["new_to_old"])}
    A = o(texts)["input_ids"]
    B = n(texts)["input_ids"]
    bad, first = 0, None
    for s, a, b in zip(texts, A, B):
        m = [o2n.get(i, -1) for i in a]
        if m != b:
            bad += 1
            first = first or (s, m, b)
    check(bad == 0, "%s: %d allowed-script strings tokenise exactly as before through AutoTokenizer (mismatches: %d%s)" %
          (label, len(texts), bad, "" if not first else ", e.g. %r" % (first,)))
    da, db = o.batch_decode(A), n.batch_decode(B)
    bad_dec = sum(1 for x, y in zip(da, db) if x != y)
    check(bad_dec == 0, "%s: decode(encode(x)) equals the original's (mismatches: %d)" % (label, bad_dec))
    other = fx.OTHER_TEXTS
    ids = n(other)["input_ids"]
    nv = len(n)
    check(all(0 <= i < nv for seq in ids for i in seq), "%s: text in dropped scripts still encodes to valid ids" % label)
    # the raw tokenizers file as well (the C++ readers and other runtimes use tokenizer.json directly)
    rt_o = Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
    rt_n = Tokenizer.from_file(os.path.join(dst, "tokenizer.json"))
    bad_raw = 0
    for s in texts[:300]:
        a = [o2n.get(i, -1) for i in rt_o.encode(s).ids]
        if a != rt_n.encode(s).ids:
            bad_raw += 1
    check(bad_raw == 0, "%s: tokenizer.json read directly by tokenizers agrees too (300 strings, mismatches: %d)" % (label, bad_raw))
    return o, n, o2n


def encode_old_new(o, o2n, texts, limit=40):
    out = []
    for s in texts:
        ids = o(s)["input_ids"][:limit]
        if len(ids) >= 4 and all(i in o2n for i in ids):
            out.append((ids, [o2n[i] for i in ids]))
    return out


def causal_lm_checks(label, src, dst, report, o, o2n, texts, steps=20):
    """b) logits equal on the kept ids, c) greedy == original restricted to the kept ids, e) loads clean."""
    cls = AutoModelForCausalLM
    orig = cls.from_pretrained(src, dtype=torch.float32).eval()
    pruned = load_clean(cls, dst, label)
    rows = orig.config.vocab_size
    kept_rows = [i for i in report["new_to_old"] if i < rows]
    check(pruned.config.vocab_size == len(kept_rows) == report["new_rows"] and pruned.get_input_embeddings().weight.shape[0] == len(kept_rows),
          "%s: config.vocab_size and the table have %d rows (was %d)" % (label, len(kept_rows), rows))
    pairs = encode_old_new(o, o2n, texts[:48])
    rnd = random.Random(3)
    for _ in range(8):   # random sequences of kept tokens as well
        seq = [rnd.choice(kept_rows) for _ in range(rnd.randint(4, 40))]
        pairs.append((seq, [o2n[i] for i in seq]))
    worst = 0.0
    sel = torch.tensor(kept_rows)
    with torch.no_grad():
        for old, new in pairs:
            lo = orig(input_ids=torch.tensor([old])).logits[0][:, sel]
            ln = pruned(input_ids=torch.tensor([new])).logits[0]
            worst = max(worst, float((lo - ln).abs().max()))
    check(worst <= 1e-6, "%s: logits_pruned == logits_original[..., kept] on %d sequences, max abs diff %.2e (float32, limit 1e-6)" % (label, len(pairs), worst))
    # c) greedy generation; the original with the dropped tokens' logits at -inf
    mask = torch.zeros(rows, dtype=torch.bool)
    mask[sel] = True
    eos = pruned.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    eos_old = [report["new_to_old"][e] for e in eos]
    mask_eos = mask.clone()
    mask_eos[eos_old] = False          # generate(min_new_tokens=steps) forbids the end tokens: do the same in the manual loop
    agree, total = 0, 0
    for old, new in pairs[:6]:
        prompt = old[:6]
        cur = torch.tensor([prompt])
        with torch.no_grad():
            for _ in range(steps):
                lg = orig(input_ids=cur).logits[:, -1].masked_fill(~mask_eos, float("-inf"))
                cur = torch.cat([cur, lg.argmax(-1, keepdim=True)], 1)
            gen = pruned.generate(input_ids=torch.tensor([[o2n[i] for i in prompt]]), do_sample=False, max_new_tokens=steps, min_new_tokens=steps, attention_mask=torch.ones(1, 6, dtype=torch.long))
        exp = [o2n[i] for i in cur[0].tolist()]
        total += 1
        agree += int(gen[0].tolist() == exp)
    check(agree == total, "%s: greedy generation (%d steps, %d prompts) of the pruned model == the original restricted to the kept tokens" % (label, steps, total))
    return worst


def encoder_checks(label, src, dst, report, o, o2n, texts, base=None, mlm=None):
    """b) BERT / DistilBERT / XLM-R style encoders: hidden states (and pooled output of a base model checkpoint) identical, with padding
    and attention masks; for an MLM checkpoint also the MLM logits on the kept ids. `base` / `mlm` are the Auto classes that match the
    checkpoint (loading a base model from an MLM checkpoint would initialise a random pooler, which differs per load)."""
    cls = mlm or base
    orig = cls.from_pretrained(src, dtype=torch.float32).eval()
    pruned = load_clean(cls, dst, label)
    rows = orig.config.vocab_size
    kept = torch.tensor([i for i in report["new_to_old"] if i < rows])
    pairs = encode_old_new(o, o2n, texts[:48], limit=60)
    worst, worst_logits = 0.0, 0.0
    pad_old, pad_new = o.pad_token_id, o2n[o.pad_token_id]
    with torch.no_grad():
        for k in range(0, len(pairs) - 3, 4):
            grp = pairs[k:k + 4]
            L = max(len(a) for a, _ in grp)
            io_ = torch.tensor([a + [pad_old] * (L - len(a)) for a, _ in grp])
            in_ = torch.tensor([b + [pad_new] * (L - len(b)) for _, b in grp])
            am = torch.tensor([[1] * len(a) + [0] * (L - len(a)) for a, _ in grp])
            if mlm:
                ro, rn = orig(input_ids=io_, attention_mask=am, output_hidden_states=True), pruned(input_ids=in_, attention_mask=am, output_hidden_states=True)
                worst = max(worst, float((ro.hidden_states[-1] - rn.hidden_states[-1]).abs().max()))
                worst_logits = max(worst_logits, float((ro.logits[..., kept] - rn.logits).abs().max()))
            else:
                ro, rn = orig(input_ids=io_, attention_mask=am), pruned(input_ids=in_, attention_mask=am)
                worst = max(worst, float((ro.last_hidden_state - rn.last_hidden_state).abs().max()))
                if getattr(ro, "pooler_output", None) is not None:
                    worst = max(worst, float((ro.pooler_output - rn.pooler_output).abs().max()))
    check(worst <= 1e-6, "%s: hidden states%s identical on %d padded batches, max abs diff %.2e" % (label, "" if mlm else " and pooled output", len(pairs) // 4, worst))
    if mlm:
        check(worst_logits <= 1e-6, "%s: MLM logits_pruned == logits_original[..., kept], max abs diff %.2e" % (label, worst_logits))
    return max(worst, worst_logits)


def common_file_checks(label, src, dst, report, expect_missing=()):
    names = set(os.listdir(dst))
    check("prune_report.json" in names and "model.safetensors" in names, "%s: prune_report.json and model.safetensors written" % label)
    for n in expect_missing:
        check(n not in names and n in report["not_copied"] + report["stale_sentencepiece_models"], "%s: stale %s not copied and named in the report" % (label, n))
    # every id in every json file must lie inside the new id space
    nv = report["new_tokens"]
    bad = []
    for n in ("config.json", "generation_config.json"):
        p = os.path.join(dst, n)
        if os.path.exists(p):
            c = fx.jread(p)
            for k, v in c.items():
                if k.endswith("_token_id") and isinstance(v, int) and not 0 <= v < nv:
                    bad.append((n, k, v))
    check(not bad, "%s: every *_token_id in config.json / generation_config.json lies inside the new id space %s" % (label, bad or ""))


# ---------------------------------------------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------------------------------------------
def tmp_dirs(tmp, name):
    return os.path.join(tmp, name + "_src"), os.path.join(tmp, name + "_dst")


def run_gemma3(tmp):
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig
    print("[gemma3: SentencePiece-style BPE, byte fallback, tied embeddings, <image_soft_token> beyond the table]")
    src, dst = tmp_dirs(tmp, "gemma3")
    tok, ids, rows = fx.build_gemma_tokenizer(src)
    cfg = Gemma3TextConfig(vocab_size=rows, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                           sliding_window=64, layer_types=["sliding_attention", "full_attention"], query_pre_attn_scalar=16, bos_token_id=ids["<bos>"],
                           eos_token_id=[ids["<eos>"], ids["<end_of_turn>"]], pad_token_id=ids["<pad>"], initializer_range=0.3)
    Gemma3ForCausalLM(cfg).save_pretrained(src)
    chat = ["<start_of_turn>user\n{0}<end_of_turn>\n<start_of_turn>model\n{1}<end_of_turn>\n", "<bos>{0}<eos>", "<start_of_turn>user\n{1}<end_of_turn>\n", "{0}<end_of_turn>{1}",
            "<start_of_image>{0}<end_of_image>", "<table>{0}</table>", "<pad>{1}<mask>", "[multimodal] {0}"]
    texts = fx.allowed_texts(random.Random(11), 640, chat)
    out = {}
    for mode, args in (("default", []), ("--drop-unused", ["--drop-unused"])):
        d = dst + ("" if mode == "default" else "_unused")
        code, text, secs = prune(src, d, *args)
        rep = read_report(d)
        label = "gemma3 %s" % mode
        check(code == 0 and rep["family"] == "bpe-sentencepiece", "%s: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" %
              (label, rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
        common_file_checks(label, src, d, rep, expect_missing=("tokenizer.model",))
        check(rep["beyond_table_old_ids"] == [ids["<image_soft_token>"]] and fx.jread(os.path.join(d, "added_tokens.json"))["<image_soft_token>"] == rep["new_rows"],
              "%s: <image_soft_token> keeps its place after the table (new id %d = new rows)" % (label, rep["new_rows"]))
        o, n, o2n = tokenizer_checks(label, src, d, texts, rep)
        check(all(n.convert_tokens_to_ids(t) == o2n[ids[t]] for t in ("<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "<start_of_image>")), "%s: special token ids remapped" % label)
        msgs = [{"role": "user", "content": "مرحبا hello"}, {"role": "assistant", "content": "ok 😀"}]
        check(n.apply_chat_template(msgs, tokenize=False) == o.apply_chat_template(msgs, tokenize=False) and
              n.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)["input_ids"] == [o2n[i] for i in o.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)["input_ids"]],
              "%s: chat template renders and tokenises identically" % label)
        # byte fallback: a character of a dropped script becomes <0x..> bytes, never an error, and decodes back
        for s in ("naïve café", "日本語", "Привет"):
            ids_n = n(s, add_special_tokens=False)["input_ids"]
            check(n.decode(ids_n) == s and n.unk_token_id not in ids_n, "%s: %r round-trips through byte fallback (%d ids)" % (label, s, len(ids_n)))
        if mode == "--drop-unused":
            check(not any(t.startswith("<unused") for t in n.get_vocab()), "%s: no <unusedN> token left (%d dropped)" % (label, rep["dropped_by_script"].get("unused placeholders", 0)))
        else:
            check(sum(1 for t in n.get_vocab() if t.startswith("<unused")) == 139, "%s: the 139 <unusedN> tokens stay without --drop-unused" % label)
        out[mode] = causal_lm_checks(label, src, d, rep, o, o2n, texts)
    RESULTS["gemma3"] = dict(rows=(rows, read_report(dst)["new_rows"]), max_diff=max(out.values()), strings=len(texts))
    # a multimodal Gemma-3 checkpoint is refused, not mangled
    mm = os.path.join(tmp, "gemma3_mm")
    shutil.copytree(src, mm)
    c = fx.jread(os.path.join(mm, "config.json"))
    fx.jwrite({"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"], "text_config": c, "vision_config": {"model_type": "siglip_vision_model"}, "image_token_index": 262144}, os.path.join(mm, "config.json"))
    expect_exit([mm, os.path.join(tmp, "gemma3_mm_dst")], "multimodal Gemma-3 checkpoint", "multimodal")


def run_qwen3(tmp):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    print("[qwen3: byte-level BPE (same family as Qwen2.5), tied embeddings, padded table]")
    src, dst = tmp_dirs(tmp, "qwen3")
    tok, ids, rows = fx.build_qwen_tokenizer(src)
    cfg = Qwen3Config(vocab_size=rows, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True, bos_token_id=ids["<|endoftext|>"], eos_token_id=ids["<|im_end|>"], pad_token_id=ids["<|endoftext|>"], initializer_range=0.3)
    m = Qwen3ForCausalLM(cfg)
    m.generation_config.eos_token_id = [ids["<|im_end|>"], ids["<|endoftext|>"]]
    m.save_pretrained(src)
    chat = ["<|im_start|>user\n{0}<|im_end|>\n<|im_start|>assistant\n{1}<|im_end|>\n", "<|endoftext|>{0}", "<think>{1}</think>{0}", "<tool_call>{0}</tool_call>", "<|fim_prefix|>{0}<|fim_suffix|>{1}<|fim_middle|>"]
    texts = fx.allowed_texts(random.Random(12), 640, chat)
    code, text, secs = prune(src, dst)
    rep = read_report(dst)
    check(code == 0 and rep["family"] == "bpe-bytelevel", "qwen3: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" % (rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
    common_file_checks("qwen3", src, dst, rep)
    o, n, o2n = tokenizer_checks("qwen3", src, dst, texts, rep)
    v = fx.jread(os.path.join(dst, "vocab.json"))
    mg = [l.split(" ") for l in fx.tread(os.path.join(dst, "merges.txt")).split("\n")[1:] if l]
    check(all(a in v and b in v and a + b in v for a, b in mg) and len(mg) == len(fx.jread(os.path.join(dst, "tokenizer.json"))["model"]["merges"]), "qwen3: vocab.json / merges.txt consistent with tokenizer.json")
    check(fx.jread(os.path.join(dst, "added_tokens.json"))["<|im_end|>"] == o2n[ids["<|im_end|>"]], "qwen3: added_tokens.json remapped")
    msgs = [{"role": "user", "content": "مرحبا hello"}]
    check(n.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) == o.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), "qwen3: chat template identical")
    diff = causal_lm_checks("qwen3", src, dst, rep, o, o2n, texts)
    RESULTS["qwen3"] = dict(rows=(rows, rep["new_rows"]), max_diff=diff, strings=len(texts))
    return src, dst, rep, o2n


def run_llama(tmp, tied):
    from transformers import LlamaConfig, LlamaForCausalLM
    label = "llama3 %s" % ("tied (1B style)" if tied else "untied lm_head (3B+ style)")
    print("[%s: byte-level BPE with ignore_merges, reserved special tokens]" % label)
    src, dst = tmp_dirs(tmp, "llama_tied" if tied else "llama_untied")
    tok, ids, rows = fx.build_llama3_tokenizer(src)
    cfg = LlamaConfig(vocab_size=rows, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512,
                      tie_word_embeddings=tied, bos_token_id=ids["<|begin_of_text|>"], eos_token_id=[ids["<|eot_id|>"], ids["<|end_of_text|>"]], pad_token_id=ids["<|finetune_right_pad_id|>"], initializer_range=0.3)
    m = LlamaForCausalLM(cfg)
    m.save_pretrained(src)
    chat = ["<|start_header_id|>user<|end_header_id|>\n\n{0}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{1}", "<|begin_of_text|>{0}<|end_of_text|>", "<|python_tag|>{0}<|eom_id|>", "<|reserved_special_token_7|>{1}"]
    texts = fx.allowed_texts(random.Random(13), 640, chat)
    code, text, secs = prune(src, dst)
    rep = read_report(dst)
    check(code == 0 and rep["family"] == "bpe-bytelevel", "%s: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" % (label, rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
    check(("lm_head.weight" in rep["pruned_tensors"]) == (not tied), "%s: pruned tensors %s" % (label, rep["pruned_tensors"]))
    common_file_checks(label, src, dst, rep)
    o, n, o2n = tokenizer_checks(label, src, dst, texts, rep)
    check(fx.jread(os.path.join(dst, "tokenizer.json"))["model"].get("ignore_merges") is True, "%s: ignore_merges kept" % label)
    diff = causal_lm_checks(label, src, dst, rep, o, o2n, texts)
    RESULTS["llama3-" + ("tied" if tied else "untied")] = dict(rows=(rows, rep["new_rows"]), max_diff=diff, strings=len(texts))


def run_wordpiece(tmp, flavour):
    from transformers import BertConfig, BertForMaskedLM, BertModel, DistilBertConfig, DistilBertForMaskedLM
    label = {"bert": "bert-cased (BertForMaskedLM)", "distil": "distilbert-cased (DistilBertForMaskedLM)", "bert_uncased": "bert-uncased accent stripping (BertModel, no prefix)", "bert_head": "bert with explicit tied decoder tensors"}[flavour]
    print("[wordpiece / %s]" % label)
    src, dst = tmp_dirs(tmp, "wp_" + flavour)
    tok, ids, rows = fx.build_wordpiece_tokenizer(src, cased=flavour != "bert_uncased", with_decoder=flavour != "distil")
    pad = ids["[PAD]"]
    if flavour == "distil":
        cfg = DistilBertConfig(vocab_size=rows, dim=32, n_layers=2, n_heads=2, hidden_dim=64, max_position_embeddings=128, pad_token_id=pad, initializer_range=0.3)
        DistilBertForMaskedLM(cfg).save_pretrained(src)
    elif flavour == "bert_uncased":
        cfg = BertConfig(vocab_size=rows + 7, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=128, pad_token_id=pad, initializer_range=0.3)
        BertModel(cfg).save_pretrained(src)
    else:
        cfg = BertConfig(vocab_size=rows, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=128, pad_token_id=pad, initializer_range=0.3)
        BertForMaskedLM(cfg).save_pretrained(src)
    if flavour in ("bert_head", "distil"):     # checkpoints that store the tied decoder / projector explicitly
        from safetensors.torch import load_file, save_file
        t = load_file(os.path.join(src, "model.safetensors"))
        if flavour == "bert_head":
            t["cls.predictions.decoder.weight"] = t["bert.embeddings.word_embeddings.weight"].clone()
            t["cls.predictions.decoder.bias"] = t["cls.predictions.bias"].clone()
        else:
            t["vocab_projector.weight"] = t["distilbert.embeddings.word_embeddings.weight"].clone()
        save_file(t, os.path.join(src, "model.safetensors"), metadata={"format": "pt"})
    texts = fx.allowed_texts(random.Random(14), 640, ["[CLS] {0} [SEP] {1}", "{0} [MASK] {1}", "[PAD]{0}[UNK]", "[unused5] {1}"])
    texts += ["café naïve résumé", "ÅÄÖ Strasse ÀÉÎÕÜ", "\u0130stanbul \u2126mega \u00b5m \u00b2 \u2122 \u00bd \ufdf2 \ufefb"] if flavour == "bert_uncased" else []
    code, text, secs = prune(src, dst)
    rep = read_report(dst)
    check(code == 0 and rep["family"] == "wordpiece", "%s: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" % (label, rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
    common_file_checks(label, src, dst, rep)
    lines = fx.tread(os.path.join(dst, "vocab.txt")).split("\n")[:-1]
    tj = fx.jread(os.path.join(dst, "tokenizer.json"))
    check(len(lines) == rep["new_tokens"] and {t: i for i, t in enumerate(lines)} == tj["model"]["vocab"], "%s: vocab.txt == tokenizer.json model.vocab (%d lines)" % (label, len(lines)))
    check(all(lines[i] == t for i, t in enumerate(lines[:104])) and lines[0] == "[PAD]" and "[UNK]" in lines and "[MASK]" in lines, "%s: [PAD] [UNK] [CLS] [SEP] [MASK] kept" % label)
    o, n, o2n = tokenizer_checks(label, src, dst, texts, rep)
    o2 = AutoTokenizer.from_pretrained(src)
    rt = prune_vocab.read_vocab_txt(os.path.join(dst, "vocab.txt"))
    from transformers import BertTokenizerFast
    check(all(0 <= i < rep["new_tokens"] for i in n("[CLS] [SEP] [MASK]")["input_ids"]), "%s: special tokens in text encode" % label)
    diff = encoder_checks(label, src, dst, rep, o, o2n, texts, base=AutoModel if flavour == "bert_uncased" else None, mlm=None if flavour == "bert_uncased" else AutoModelForMaskedLM)
    if flavour == "bert_head":
        check({"cls.predictions.decoder.weight", "cls.predictions.decoder.bias", "cls.predictions.bias", "bert.embeddings.word_embeddings.weight"} <= set(rep["pruned_tensors"]), "%s: tied decoder weight + bias pruned as well (%s)" % (label, ", ".join(rep["pruned_tensors"])))
    if flavour == "distil":
        check({"distilbert.embeddings.word_embeddings.weight", "vocab_projector.weight", "vocab_projector.bias"} <= set(rep["pruned_tensors"]), "%s: vocab_projector weight + bias pruned (%s)" % (label, ", ".join(rep["pruned_tensors"])))
        check(not os.path.exists(os.path.join(dst, "added_tokens.json")), "%s: no file invented" % label)
    RESULTS["wordpiece-" + flavour] = dict(rows=(cfg.vocab_size, rep["new_rows"]), max_diff=diff, strings=len(texts))


def run_xlmr(tmp, flavour):
    from transformers import BertConfig, BertModel, XLMRobertaConfig, XLMRobertaModel
    label = {"xlmr": "xlm-roberta (XLMRobertaModel)", "e5": "multilingual-e5-small style (BertModel with the XLM-R tokenizer, padded table)"}[flavour]
    print("[unigram / %s]" % label)
    src, dst = tmp_dirs(tmp, "unigram_" + flavour)
    tok, ids, rows = fx.build_xlmr_tokenizer(src, pad_rows=35 if flavour == "e5" else 0)
    if flavour == "xlmr":
        cfg = XLMRobertaConfig(vocab_size=rows, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=200,
                               pad_token_id=ids["<pad>"], bos_token_id=ids["<s>"], eos_token_id=ids["</s>"], initializer_range=0.3)
        XLMRobertaModel(cfg).save_pretrained(src)
    else:
        cfg = BertConfig(vocab_size=rows, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, max_position_embeddings=200, pad_token_id=0, initializer_range=0.3)
        BertModel(cfg).save_pretrained(src)
        os.makedirs(os.path.join(src, "1_Pooling"))
        fx.jwrite({"word_embedding_dimension": 32, "pooling_mode_mean_tokens": True}, os.path.join(src, "1_Pooling", "config.json"))
        fx.jwrite([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"}], os.path.join(src, "modules.json"))
    texts = fx.allowed_texts(random.Random(15), 640, ["<s>{0}</s>", "{0}<mask>{1}", "<pad>{1}", "query: {0}", "passage: {1}"])
    texts += ["5\u00b5m \u00b2 \u2122 \u00bd \u2126 \u00aa \u2116 \ufdf2 \ufefb", "3 \u00b5s and 10 \u2126", "\u2026", "a   b    c"]
    code, text, secs = prune(src, dst)
    rep = read_report(dst)
    check(code == 0 and rep["family"] == "unigram", "%s: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" % (label, rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
    common_file_checks(label, src, dst, rep, expect_missing=("sentencepiece.bpe.model",))
    sj, dj = fx.jread(os.path.join(src, "tokenizer.json")), fx.jread(os.path.join(dst, "tokenizer.json"))
    check(dj["normalizer"] == sj["normalizer"] and dj["pre_tokenizer"] == sj["pre_tokenizer"], "%s: normaliser (Precompiled charsmap, %d bytes base64) and pre-tokenizer copied verbatim" % (label, len(sj["normalizer"]["normalizers"][0]["precompiled_charsmap"])))
    check(rep["normaliser_closure"] == ["NFKC"], "%s: normaliser closure NFKC applied to the kept character set" % label)
    o, n, o2n = tokenizer_checks(label, src, dst, texts, rep)
    check(dj["model"]["unk_id"] == o2n[sj["model"]["unk_id"]] and n.unk_token_id == dj["model"]["unk_id"], "%s: unk_id remapped" % label)
    if flavour == "e5":
        check(os.path.exists(os.path.join(dst, "1_Pooling", "config.json")) and os.path.exists(os.path.join(dst, "modules.json")), "%s: sentence-transformers files copied" % label)
    diff = encoder_checks(label, src, dst, rep, o, o2n, texts, base=AutoModel)
    RESULTS["unigram-" + flavour] = dict(rows=(rows, rep["new_rows"]), max_diff=diff, strings=len(texts))


def run_whisper(tmp):
    from transformers import GenerationConfig, WhisperConfig, WhisperForConditionalGeneration
    from transformers.models.whisper.tokenization_whisper import LANGUAGES
    print("[whisper: byte-level BPE + 99 language tokens + task tokens + 1501 timestamps, vocab like openai/whisper-tiny]")
    src, dst = tmp_dirs(tmp, "whisper")
    tok, ids, rows, langs, stamps = fx.build_whisper_tokenizer(src, list(LANGUAGES))
    eot, sot, notimestamps = ids["<|endoftext|>"], ids["<|startoftranscript|>"], ids["<|notimestamps|>"]
    check(rows == tok.token_to_id("<|30.00|>") + 1 and tok.token_to_id("<|0.00|>") == notimestamps + 1, "fixture: %d tokens, <|0.00|> = <|notimestamps|> + 1 (%d)" % (rows, notimestamps + 1))
    rnd = random.Random(5)
    base_ids = list(range(256, 256 + 3000))
    suppress = sorted(set(rnd.sample(base_ids, 70) + [ids["<|startoftranscript|>"], ids["<|startoflm|>"], ids["<|startofprev|>"], ids["<|nocaptions|>"]]))
    begin_suppress = [tok.token_to_id("Ġ"), eot]
    cfg = WhisperConfig(vocab_size=rows, num_mel_bins=80, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64,
                        max_source_positions=1500, max_target_positions=448, decoder_start_token_id=sot, eos_token_id=eot, bos_token_id=eot, pad_token_id=eot, suppress_tokens=suppress,
                        begin_suppress_tokens=begin_suppress, initializer_range=0.3)
    model = WhisperForConditionalGeneration(cfg)
    lang_to_id = {"<|%s|>" % l: ids["<|%s|>" % l] for l in langs}
    task_to_id = {"translate": ids["<|translate|>"], "transcribe": ids["<|transcribe|>"]}
    model.generation_config = GenerationConfig(
        alignment_heads=[[0, 0], [0, 1]], begin_suppress_tokens=begin_suppress, bos_token_id=eot, decoder_start_token_id=sot, eos_token_id=eot, forced_decoder_ids=[[1, None], [2, task_to_id["transcribe"]]],
        is_multilingual=True, lang_to_id=lang_to_id, max_initial_timestamp_index=50, max_length=448, no_timestamps_token_id=notimestamps, pad_token_id=eot, prev_sot_token_id=ids["<|startofprev|>"],
        return_timestamps=False, suppress_tokens=suppress, task_to_id=task_to_id)
    model.save_pretrained(src)
    gen_json = fx.jread(os.path.join(src, "generation_config.json"))
    check("lang_to_id" in gen_json and "task_to_id" in gen_json and "alignment_heads" in gen_json, "fixture: generation_config.json carries lang_to_id / task_to_id / alignment_heads (%d keys)" % len(gen_json))
    cfg_json = fx.jread(os.path.join(src, "config.json"))
    cfg_json["forced_decoder_ids"] = [[1, None], [2, task_to_id["transcribe"]]]     # old configs still carry it
    fx.jwrite(cfg_json, os.path.join(src, "config.json"))
    texts = fx.allowed_texts(random.Random(16), 640, ["<|startoftranscript|><|ar|><|transcribe|><|notimestamps|>{0}<|endoftext|>", "<|0.00|>{0}<|2.50|><|2.50|>{1}<|5.00|>", "<|en|>{0}", "<|startofprev|>{1}<|startoftranscript|>"])

    for keep_langs in ("ar,en", "all"):
        d = dst if keep_langs == "ar,en" else dst + "_all"
        label = "whisper keep-langs %s" % keep_langs
        code, text, secs = prune(src, d, "--keep-langs", keep_langs)
        rep = read_report(d)
        check(code == 0 and rep["family"] == "whisper", "%s: detected family %s; kept %d of %d tokens (%d rows of %d), %.1fs" % (label, rep["family"], rep["new_tokens"], rep["old_tokens"], rep["new_rows"], rep["old_rows"], secs))
        common_file_checks(label, src, d, rep)
        o2n = {old: new for new, old in enumerate(rep["new_to_old"])}
        gj, cj = fx.jread(os.path.join(d, "generation_config.json")), fx.jread(os.path.join(d, "config.json"))
        want_langs = sorted(l for l in langs) if keep_langs == "all" else ["ar", "en"]
        check(sorted(k[2:-2] for k in gj["lang_to_id"]) == want_langs and all(o2n[lang_to_id[k]] == v for k, v in gj["lang_to_id"].items()), "%s: lang_to_id keeps %s, remapped" % (label, want_langs if len(want_langs) < 5 else "all %d" % len(want_langs)))
        check(gj["task_to_id"] == {k: o2n[v] for k, v in task_to_id.items()} and gj["no_timestamps_token_id"] == o2n[notimestamps] and gj["prev_sot_token_id"] == o2n[ids["<|startofprev|>"]] and
              gj["decoder_start_token_id"] == o2n[sot] and cj["decoder_start_token_id"] == o2n[sot], "%s: task_to_id, no_timestamps_token_id, prev_sot_token_id, decoder_start_token_id remapped" % label)
        check(gj["forced_decoder_ids"] == [[1, None], [2, o2n[task_to_id["transcribe"]]]] and cj["forced_decoder_ids"] == gj["forced_decoder_ids"], "%s: forced_decoder_ids remapped (null stays null)" % label)
        want_sup = [o2n[i] for i in suppress if i in o2n]
        check(gj["suppress_tokens"] == want_sup and cj["suppress_tokens"] == want_sup and 0 < len(want_sup) <= len(suppress), "%s: suppress_tokens: %d of %d ids remain (the dropped tokens need no suppressing), remapped" % (label, len(want_sup), len(suppress)))
        check(gj["begin_suppress_tokens"] == [o2n[i] for i in begin_suppress] and gj["alignment_heads"] == [[0, 0], [0, 1]], "%s: begin_suppress_tokens remapped, alignment_heads untouched" % label)
        n_ts = [o2n[tok.token_to_id(t)] for t in stamps]
        check(n_ts == list(range(n_ts[0], n_ts[0] + 1501)) and n_ts[0] == gj["no_timestamps_token_id"] + 1, "%s: the 1501 timestamp tokens stay contiguous and in order, timestamp_begin = no_timestamps_token_id + 1 (%d)" % (label, n_ts[0]))
        o, n, o2n = tokenizer_checks(label, src, d, texts, rep)
        tj = fx.jread(os.path.join(d, "tokenizer.json"))
        av = fx.jread(os.path.join(d, "added_tokens.json"))
        sm = fx.jread(os.path.join(d, "special_tokens_map.json"))
        tc = fx.jread(os.path.join(d, "tokenizer_config.json"))
        names = [a["content"] for a in tj["added_tokens"]]
        check(av == {a["content"]: a["id"] for a in tj["added_tokens"]} and {int(k) for k in tc["added_tokens_decoder"]} == {a["id"] for a in tj["added_tokens"]}, "%s: added_tokens.json and tokenizer_config added_tokens_decoder agree with tokenizer.json (%d added tokens)" % (label, len(names)))
        if keep_langs != "all":
            check(not any(t in names for t in ("<|fr|>", "<|ja|>")) and "<|ar|>" in names and "<|en|>" in names and len(names) == 1608 - 97, "%s: only <|ar|> and <|en|> language tokens remain (%d added tokens)" % (label, len(names)))
            check(len(tc["additional_special_tokens"]) == len(sm["additional_special_tokens"]) == 107 - 97 and "<|fr|>" not in tc["additional_special_tokens"], "%s: additional_special_tokens in tokenizer_config / special_tokens_map lose the dropped languages" % label)
        for fn in ("normalizer.json", "preprocessor_config.json"):
            check(os.path.exists(os.path.join(d, fn)), "%s: %s copied" % (label, fn))
        v = fx.jread(os.path.join(d, "vocab.json"))
        mg = [l.split(" ") for l in fx.tread(os.path.join(d, "merges.txt")).split("\n")[1:] if l]
        check(all(a in v and b in v and a + b in v for a, b in mg) and len(v) == rep["new_tokens"] - len(names), "%s: vocab.json (%d) / merges.txt (%d) consistent" % (label, len(v), len(mg)))
        # tokenizer-side checks that depend on the layout
        ids_ts = [o2n[sot], o2n[ids["<|ar|>"]], o2n[ids["<|transcribe|>"]], o2n[notimestamps], o2n[tok.token_to_id("<|0.00|>")], *n("hello world", add_special_tokens=False)["input_ids"], o2n[tok.token_to_id("<|2.60|>")], o2n[eot]]
        old_ts = [sot, ids["<|ar|>"], ids["<|transcribe|>"], notimestamps, tok.token_to_id("<|0.00|>"), *o("hello world", add_special_tokens=False)["input_ids"], tok.token_to_id("<|2.60|>"), eot]
        check(n.decode(ids_ts, decode_with_timestamps=True) == o.decode(old_ts, decode_with_timestamps=True) and n.decode(ids_ts, skip_special_tokens=True) == o.decode(old_ts, skip_special_tokens=True) and
              n.decode(ids_ts, output_offsets=True) == o.decode(old_ts, output_offsets=True), "%s: decode with timestamps / skip_special_tokens / offsets identical (%r)" % (label, n.decode(ids_ts, decode_with_timestamps=True)[:70]))
        n.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
        o.set_prefix_tokens(language="english", task="transcribe", predict_timestamps=False)
        check(n.prefix_tokens == [o2n[i] for i in o.prefix_tokens], "%s: tokenizer prefix tokens for English are the remapped ones" % label)
        n.set_prefix_tokens(language="arabic", task="transcribe", predict_timestamps=False)
        o.set_prefix_tokens(language="arabic", task="transcribe", predict_timestamps=False)
        same = n.prefix_tokens == [o2n[i] for i in o.prefix_tokens]
        check(same == (keep_langs == "all"), "%s: KNOWN LIMIT as documented: WhisperTokenizer.prefix_tokens(language='arabic') %s (it computes sot + 1 + index in the full 99 list)" % (label, "is right with --keep-langs all" if same else "is wrong after pruning languages: use generation_config.lang_to_id / model.generate(language=...)"))
        n.set_prefix_tokens(language=None, task=None, predict_timestamps=True)
        o.set_prefix_tokens(language=None, task=None, predict_timestamps=True)
        # model
        orig = WhisperForConditionalGeneration.from_pretrained(src, dtype=torch.float32).eval()
        pruned = load_clean(WhisperForConditionalGeneration, d, label)
        kept_rows = torch.tensor([i for i in rep["new_to_old"] if i < rows])
        feats = torch.randn(2, 80, 3000)
        text_old = [i for i in o("السلام عليكم hello world 123", add_special_tokens=False)["input_ids"]]
        prompt_old = torch.tensor([[sot, ids["<|ar|>"], ids["<|transcribe|>"], notimestamps] + text_old] * 2)
        prompt_new = torch.tensor([[o2n[i] for i in row] for row in prompt_old.tolist()])
        with torch.no_grad():
            eo, en = orig.model.encoder(feats).last_hidden_state, pruned.model.encoder(feats).last_hidden_state
            lo = orig(input_features=feats, decoder_input_ids=prompt_old).logits[..., kept_rows]
            ln = pruned(input_features=feats, decoder_input_ids=prompt_new).logits
        enc_diff, dec_diff = float((eo - en).abs().max()), float((lo - ln).abs().max())
        check(enc_diff == 0.0 and dec_diff <= 1e-6, "%s: encoder output identical (max diff %.1e), decoder logits equal on the kept ids (max diff %.2e)" % (label, enc_diff, dec_diff))
        # d) generate with forced language / task from the pruned generation_config
        dropped = [i for i in range(rows) if i not in o2n]
        wanted = ("ar", "en") if keep_langs != "all" else ("ar", "en", "fr")
        gen_ok = True
        for code_ in wanted:
            with torch.no_grad():
                go = orig.generate(input_features=feats[:1], language=code_, task="transcribe", do_sample=False, max_new_tokens=20, min_new_tokens=20, suppress_tokens=suppress + dropped, return_timestamps=False)
                gn = pruned.generate(input_features=feats[:1], language=code_, task="transcribe", do_sample=False, max_new_tokens=20, min_new_tokens=20, return_timestamps=False)
            go_t = go.tolist() if isinstance(go, torch.Tensor) else go["sequences"].tolist()
            gn_t = gn.tolist() if isinstance(gn, torch.Tensor) else gn["sequences"].tolist()
            same = [[o2n.get(i, -1) for i in row] for row in go_t] == gn_t
            gen_ok &= same
            if not same:
                print("      language %s: original %s ... pruned %s" % (code_, go_t[0][:12], gn_t[0][:12]))
        check(gen_ok and len(gn_t[0]) >= 20, "%s: model.generate(language=..., task='transcribe') of the pruned model == the original restricted to the kept tokens (%s, %d tokens each)" % (label, "/".join(wanted), len(gn_t[0])))
        # language detection only among kept languages
        with torch.no_grad():
            det = pruned.detect_language(input_features=feats).tolist()
            lo_ = orig(input_features=feats, decoder_input_ids=torch.full((2, 1), sot)).logits[:, -1]
        kept_lang_old = [lang_to_id["<|%s|>" % l] for l in (want_langs)]
        expect = [o2n[kept_lang_old[int(lo_[b, kept_lang_old].argmax())]] for b in range(2)]
        check(det == expect and all(d_ in gj["lang_to_id"].values() for d_ in det), "%s: detect_language picks among the kept languages only and equals the original restricted to them (%s)" % (label, det))
        if keep_langs != "all":
            try:
                pruned.generate(input_features=feats[:1], language="fr", task="transcribe", max_new_tokens=5)
                check(False, "%s: language='fr' (dropped) is refused" % label)
            except (ValueError, KeyError) as e:
                check("fr" in str(e) or "language" in str(e).lower(), "%s: language='fr' (dropped) is refused with a readable message: %s" % (label, str(e)[:80]))
        worst = max(enc_diff, dec_diff)
    RESULTS["whisper"] = dict(rows=(rows, read_report(dst)["new_rows"]), max_diff=worst, strings=len(texts))
    expect_exit([src, os.path.join(tmp, "w_bad_lang"), "--keep-langs", "xx,en"], "--keep-langs with an unknown code", "xx")
    # a config that points at a dropped language token must not be pruned silently
    forced = os.path.join(tmp, "whisper_forced_ja")
    shutil.copytree(src, forced)
    gj = fx.jread(os.path.join(forced, "generation_config.json"))
    gj["forced_decoder_ids"] = [[1, ids["<|ja|>"]], [2, task_to_id["transcribe"]]]
    fx.jwrite(gj, os.path.join(forced, "generation_config.json"))
    expect_exit([forced, os.path.join(tmp, "whisper_forced_ja_dst")], "forced_decoder_ids names a dropped language", "<|ja|>")


FAMILY_RUNNERS = {
    "gemma3": lambda t: run_gemma3(t),
    "qwen3": lambda t: run_qwen3(t),
    "llama3-tied": lambda t: run_llama(t, True),
    "llama3-untied": lambda t: run_llama(t, False),
    "bert": lambda t: run_wordpiece(t, "bert"),
    "distilbert": lambda t: run_wordpiece(t, "distil"),
    "bert-uncased": lambda t: run_wordpiece(t, "bert_uncased"),
    "bert-head": lambda t: run_wordpiece(t, "bert_head"),
    "xlmr": lambda t: run_xlmr(t, "xlmr"),
    "e5": lambda t: run_xlmr(t, "e5"),
    "whisper": lambda t: run_whisper(t),
}


def main(argv):
    if "--list" in argv:
        print("\n".join(FAMILY_RUNNERS))
        return 0
    want = [a for a in argv if not a.startswith("-")] or list(FAMILY_RUNNERS)
    unknown = [w for w in want if w not in FAMILY_RUNNERS]
    if unknown:
        print("unknown family:", ", ".join(unknown), "(try --list)")
        return 2
    tmp = tempfile.mkdtemp(prefix="aic_prune_fam_")
    t0 = time.time()
    try:
        for w in want:
            t = time.time()
            FAMILY_RUNNERS[w](tmp)
            print("  (%s: %.1fs)" % (w, time.time() - t), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nfamily            table rows (before -> after)   max |logit diff|   strings")
    for k, v in RESULTS.items():
        print("%-17s %7d -> %-7d (%4.1f%%)        %.2e         %d" % (k, v["rows"][0], v["rows"][1], 100.0 * v["rows"][1] / v["rows"][0], v["max_diff"], v["strings"]))
    print("\n%s in %.0fs" % ("SOME FAMILY TESTS FAILED" if FAILS else "ALL FAMILY TESTS PASSED", time.time() - t0))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
