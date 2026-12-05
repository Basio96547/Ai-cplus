#!/opt/aic_ref/bin/python
"""Ground truth for the decoder-only (Llama family) model builder: tiny RANDOM-INIT models built with the REAL Hugging
Face transformers classes, saved exactly as transformers saves them (config.json + model.safetensors, HF tensor names),
plus everything a C++ test needs to compare against: logits of several token sequences, the greedy continuation, the
mean cross-entropy loss of a batch with -100 labels, and (rope variants) the inverse-frequency table of the real rotary
embedding.

    /opt/aic_ref/bin/python scripts/make_decoder_fixture.py            # all variants -> tests/data/decoder_<name>/
    /opt/aic_ref/bin/python scripts/make_decoder_fixture.py qwen3      # only variants whose name contains "qwen3"

The outputs are committed (a few hundred KB in total), so tests/test_decoder_parity*.cpp run anywhere without Python
or network. There are no pretrained weights here (huggingface.co is not reachable from the build machine): these
fixtures verify architecture, tensor names, rope and numerics, NOT the behaviour of a real pretrained checkpoint.

Variants (decoder_<name>):
  smollm2        LlamaForCausalLM, GQA 3:1, tied embeddings, rope_theta 1e5 (SmolLM2 recipe, tiny)
  llama_untied   LlamaForCausalLM with a separate lm_head
  qwen2          Qwen2ForCausalLM: q/k/v bias, tied, rope_theta 1e6
  qwen3          Qwen3ForCausalLM: per-head q_norm / k_norm applied before rope, explicit head_dim (16) != hidden / heads (8)
  llama3_rope    Llama-3.2 recipe: rope_scaling {rope_type llama3, factor 32, low 1, high 4} with original_max_position_embeddings
                 16 so that every inverse frequency differs from plain rope by more than 1 % (asserted below; for the lowest
                 frequencies that is still a small absolute angle inside the short tested positions)
  linear_rope    rope_scaling {linear, factor 4}, config in the transformers-5 `rope_parameters` layout
  llama_bias     attention_bias + mlp_bias (biases on q/k/v/o and gate/up/down)
  qwen3_bf16     Qwen3 stored as bfloat16 (rope_parameters layout)
  qwen2_f16      Qwen2 stored as float16
Layout of the configs: "hub" files carry top-level rope_theta / rope_scaling like every checkpoint on the Hub today;
"tf5" files carry the transformers-5 `rope_parameters` object. Both are reloaded with transformers to prove the file
means what we think it means.

Weights are discriminative: tensors ~ N(0, s) with s drawn from [0.1, 0.3], norm weights in [0.6, 1.4], biases N(0, 0.2).
For every variant the script also removes the feature under test (e.g. the q/k norms) in the HF model and records how
much the logits change ("discrimination"): a C++ implementation that gets that detail wrong cannot pass by accident.
Seeds are searched until the greedy continuation has a comfortable top-1 margin (robust against fp16 weights on the GPU).

For bf16 / f16 files the reference is HF running in float32 on the stored (rounded) weights, which is exactly what our
float32 engine computes after converting the stored numbers; the logits HF itself produces when computing natively in
bf16 / f16 are stored too ("logits_native") to show how large the pure compute-precision noise of that dtype is.
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = 96
MIN_MARGIN = 0.15        # smallest top-1 / top-2 logit gap allowed along the greedy continuation
MIN_DISCRIMINATION = 0.05  # removing the feature under test must move some logit by at least this much


def llama_kwargs(hidden, heads, kv, inter, eps, **extra):
    return dict(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=2, num_attention_heads=heads,
                num_key_value_heads=kv, rms_norm_eps=eps, max_position_embeddings=128, bos_token_id=None, eos_token_id=None,
                pad_token_id=None, **extra)


def default_inv_freq(theta, head_dim):
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))


# ---- ablations: the same model without the feature the variant exists to test ---------------------------------
def set_inv_freq(model, inv):
    re = model.model.rotary_emb
    re.inv_freq = inv.clone()
    if hasattr(re, "original_inv_freq"):
        re.original_inv_freq = inv.clone()


def ablate_theta(theta, head_dim):
    def f(model):
        set_inv_freq(model, default_inv_freq(theta, head_dim))
    return f


def ablate_tie(model):
    model.lm_head.weight = model.model.embed_tokens.weight


def ablate_bias(model):
    for n, p in model.named_parameters():
        if n.endswith(".bias"):
            p.data.zero_()


def ablate_qk_norm(model):
    for layer in model.model.layers:
        layer.self_attn.q_norm = torch.nn.Identity()
        layer.self_attn.k_norm = torch.nn.Identity()


VARIANTS = [
    dict(name="smollm2", cls=transformers.LlamaForCausalLM, config=lambda: LlamaConfig(**llama_kwargs(
            48, 6, 2, 96, 1e-5, tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 100000.0})),
         layout="hub", dtype="float32", seed=11, lengths=[4, 9, 17],
         feature="rope_theta 1e5 instead of 1e4", ablate=ablate_theta(10000.0, 8)),
    dict(name="llama_untied", cls=transformers.LlamaForCausalLM, config=lambda: LlamaConfig(**llama_kwargs(
            32, 4, 2, 64, 1e-6, tie_word_embeddings=False, rope_parameters={"rope_type": "default", "rope_theta": 10000.0})),
         layout="hub", dtype="float32", seed=21, lengths=[3, 8, 14],
         feature="separate lm_head.weight", ablate=ablate_tie),
    dict(name="qwen2", cls=transformers.Qwen2ForCausalLM, config=lambda: Qwen2Config(**llama_kwargs(
            48, 4, 2, 96, 1e-6, tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})),
         layout="hub", dtype="float32", seed=31, lengths=[5, 10, 16],
         feature="q/k/v bias", ablate=ablate_bias),
    dict(name="qwen3", cls=transformers.Qwen3ForCausalLM, config=lambda: Qwen3Config(**llama_kwargs(
            32, 4, 2, 64, 1e-6, head_dim=16, tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})),
         layout="hub", dtype="float32", seed=41, lengths=[4, 9, 15],
         feature="q_norm / k_norm and head_dim 16 != hidden / heads", ablate=ablate_qk_norm),
    dict(name="llama3_rope", cls=transformers.LlamaForCausalLM, config=lambda: LlamaConfig(**llama_kwargs(
            64, 4, 2, 96, 1e-5, tie_word_embeddings=True, rope_parameters={
                "rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 16})),
         layout="hub", dtype="float32", seed=51, lengths=[5, 12, 24],
         feature="llama3 rope scaling", ablate=ablate_theta(500000.0, 16), rope_theta=500000.0, head_dim=16),
    dict(name="linear_rope", cls=transformers.LlamaForCausalLM, config=lambda: LlamaConfig(**llama_kwargs(
            32, 4, 2, 64, 1e-6, tie_word_embeddings=True, rope_parameters={"rope_type": "linear", "rope_theta": 10000.0, "factor": 4.0})),
         layout="tf5", dtype="float32", seed=61, lengths=[6, 11, 20],
         feature="linear rope scaling", ablate=ablate_theta(10000.0, 8), rope_theta=10000.0, head_dim=8),
    dict(name="llama_bias", cls=transformers.LlamaForCausalLM, config=lambda: LlamaConfig(**llama_kwargs(
            32, 4, 2, 64, 1e-6, attention_bias=True, mlp_bias=True, tie_word_embeddings=True,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0})),
         layout="hub", dtype="float32", seed=71, lengths=[4, 7, 13],
         feature="attention_bias (q,k,v,o) and mlp_bias", ablate=ablate_bias),
    dict(name="qwen3_bf16", cls=transformers.Qwen3ForCausalLM, config=lambda: Qwen3Config(**llama_kwargs(
            32, 4, 2, 64, 1e-6, head_dim=16, tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})),
         layout="tf5", dtype="bfloat16", seed=81, lengths=[4, 10, 16],
         feature="q_norm / k_norm (weights stored as bfloat16)", ablate=ablate_qk_norm),
    dict(name="qwen2_f16", cls=transformers.Qwen2ForCausalLM, config=lambda: Qwen2Config(**llama_kwargs(
            32, 4, 2, 64, 1e-6, tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})),
         layout="hub", dtype="float16", seed=91, lengths=[5, 9, 14],
         feature="q/k/v bias (weights stored as float16)", ablate=ablate_bias),
]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def fill_weights(model, rng):
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):
            v = rng.uniform(0.6, 1.4, tuple(p.shape))
        elif name.endswith(".bias"):
            v = rng.normal(0.0, 0.2, tuple(p.shape))
        else:
            v = rng.normal(0.0, rng.uniform(0.1, 0.3), tuple(p.shape))
        p.data = torch.tensor(v, dtype=torch.float32)


def to_hub_layout(path):
    """transformers 5 writes `rope_parameters`; every checkpoint on the Hub has top-level rope_theta + rope_scaling."""
    cfg = json.load(open(path))
    rp = cfg.pop("rope_parameters")
    cfg["rope_theta"] = rp["rope_theta"]
    scaling = {k: v for k, v in rp.items() if k != "rope_theta"}
    cfg["rope_scaling"] = None if scaling.get("rope_type", "default") == "default" else scaling
    json.dump(cfg, open(path, "w"), indent=2, sort_keys=True)
    open(path, "a").write("\n")


def logits_of(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0].float().numpy()


def greedy_manual(model, prompt, n):
    """Reference loop without KV cache: full forward, argmax of the last row. Also returns the top-1 / top-2 margins."""
    ids, margins = list(prompt), []
    for _ in range(n):
        row = logits_of(model, ids)[-1]
        order = np.argsort(-row)
        margins.append(float(row[order[0]] - row[order[1]]))
        ids.append(int(order[0]))
    return ids[len(prompt):], margins


class Raw(str):
    """Marks text that is emitted verbatim into the JSON (float32 numbers with 9 significant digits, not 17)."""


def f32_text(a):
    return Raw("[" + ",".join(np.format_float_scientific(np.float32(v), unique=True, trim="-") for v in np.asarray(a, dtype=np.float32).ravel()) + "]")


def dump_json(obj, path):
    raws = []

    def enc(o):
        if isinstance(o, Raw):
            raws.append(str(o))
            return "@@RAW%d@@" % (len(raws) - 1)
        if isinstance(o, dict):
            return {k: enc(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [enc(v) for v in o]
        return o

    text = json.dumps(enc(obj), separators=(",", ":"))
    for i, r in enumerate(raws):
        text = text.replace('"@@RAW%d@@"' % i, r)
    with open(path, "w") as f:
        f.write(text + "\n")


def build_variant(v, seed, out_dir):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    cfg = v["config"]()
    cfg._attn_implementation = "eager"
    model = v["cls"](cfg).float().eval()
    fill_weights(model, rng)
    model.to(DTYPES[v["dtype"]])
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    model.save_pretrained(out_dir)
    for extra in ("generation_config.json",):
        if os.path.exists(os.path.join(out_dir, extra)):
            os.remove(os.path.join(out_dir, extra))
    if v["layout"] == "hub":
        to_hub_layout(os.path.join(out_dir, "config.json"))

    # The reference is always what the files on disk say, loaded back through transformers (float32 compute).
    ref = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.float32, attn_implementation="eager").eval()
    native = AutoModelForCausalLM.from_pretrained(out_dir, dtype=DTYPES[v["dtype"]], attn_implementation="eager").eval()
    probe = [int(x) for x in rng.integers(0, VOCAB, 7)]
    if v["layout"] == "hub":  # the reshaped config must mean the same to transformers as the file it came from
        a = logits_of(ref, probe)
        b = logits_of(model.float(), probe)
        assert np.abs(a - b).max() < 1e-5 or v["dtype"] != "float32", "hub-layout config reloads differently"

    sequences = []
    for T in v["lengths"]:
        ids = [int(x) for x in rng.integers(0, VOCAB, T)]
        sequences.append({"ids": ids, "logits": f32_text(logits_of(ref, ids))})
    native_seq = [logits_of(native, s["ids"]) for s in sequences]
    ref_seq = [logits_of(ref, s["ids"]) for s in sequences]
    native_err = max(float(np.abs(a - b).max()) for a, b in zip(native_seq, ref_seq))

    prompt = [int(x) for x in rng.integers(0, VOCAB, 5)]
    with torch.no_grad():
        gen = ref.generate(torch.tensor([prompt]), max_new_tokens=8, do_sample=False, pad_token_id=0)[0].tolist()
    cont = gen[len(prompt):]
    manual, margins = greedy_manual(ref, prompt, 8)
    assert cont == manual, "HF generate and the manual greedy loop disagree: %s vs %s" % (cont, manual)
    assert len(cont) == 8

    # loss batch: 3 sequences of 8 tokens, HF labels with -100 (prompt part, padding, and a masked first token)
    B, S = 3, 8
    lb_ids = rng.integers(0, VOCAB, (B, S)).astype(np.int64)
    labels = lb_ids.copy()
    labels[0, :3] = -100
    labels[1, :5] = -100
    labels[1, 7] = -100
    labels[2, 0] = -100
    with torch.no_grad():
        out = ref(torch.tensor(lb_ids), labels=torch.tensor(labels))
    hf_loss = float(out.loss)
    lg = out.logits.numpy().astype(np.float64)
    tot, cnt = 0.0, 0
    for b in range(B):
        for i in range(S - 1):
            t = labels[b, i + 1]
            if t == -100:
                continue
            row = lg[b, i]
            m = row.max()
            tot += np.log(np.exp(row - m).sum()) + m - row[t]
            cnt += 1
    assert abs(tot / cnt - hf_loss) < 1e-5, "numpy loss %.6f vs HF %.6f" % (tot / cnt, hf_loss)

    # discrimination: the logits without the feature under test
    abl = AutoModelForCausalLM.from_pretrained(out_dir, dtype=torch.float32, attn_implementation="eager").eval()
    v["ablate"](abl)
    disc = max(float(np.abs(logits_of(abl, s["ids"]) - r).max()) for s, r in zip(sequences, ref_seq))

    expected = {
        "name": "decoder_" + v["name"], "model_class": type(ref).__name__, "dtype": v["dtype"], "vocab": VOCAB, "seed": seed,
        "generator": {"torch": torch.__version__, "transformers": transformers.__version__},
        "sequences": sequences,
        "greedy": {"prompt": prompt, "continuation": cont, "margins": [round(m, 4) for m in margins], "min_margin": round(min(margins), 4)},
        "loss": {"ids": lb_ids.tolist(), "labels": labels.tolist(), "loss": hf_loss, "valid_targets": cnt},
        "discrimination": {"feature": v["feature"], "max_abs_logit_change_without_it": round(disc, 4)},
        "native_compute": {"dtype": v["dtype"], "max_abs_logit_diff_vs_float32_compute": round(native_err, 5),
                           "logits_native": [f32_text(x) for x in native_seq] if v["dtype"] != "float32" else None},
    }
    if "rope_theta" in v:  # inverse frequencies the real rotary embedding uses (and its attention_scaling, which must be 1)
        re = ref.model.rotary_emb
        assert abs(float(re.attention_scaling) - 1.0) < 1e-12
        expected["rope"] = {"inv_freq": f32_text(re.inv_freq.numpy()), "head_dim": v["head_dim"], "theta": v["rope_theta"]}
        dflt = default_inv_freq(v["rope_theta"], v["head_dim"]).numpy()
        changed = int((np.abs(re.inv_freq.numpy() - dflt) > 1e-3 * dflt).sum())
        expected["rope"]["pairs_changed"] = changed
        expected["rope"]["pairs"] = len(dflt)
        # every inverse frequency must differ from plain rope by more than 1 % (relative), otherwise the fixture proves nothing
        # (the logit-level effect is what "discrimination" measures)
        maxpos = max(len(s["ids"]) for s in sequences) - 1
        assert changed == len(dflt) and np.all(np.abs(re.inv_freq.numpy() - dflt) * maxpos > 0.01 * np.maximum(dflt * maxpos, 1e-9)), "rope scaling barely changes the angles"
    dump_json(expected, os.path.join(out_dir, "expected.json"))
    return min(margins), disc, native_err


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("only", nargs="*", help="build only variants whose name contains one of these words")
    ap.add_argument("--out", default=os.path.join(ROOT, "tests", "data"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    for v in VARIANTS:
        if args.only and not any(w in v["name"] for w in args.only):
            continue
        out_dir = os.path.join(args.out, "decoder_" + v["name"])
        for attempt in range(60):
            seed = v["seed"] + attempt * 1000
            margin, disc, native_err = build_variant(v, seed, out_dir)
            if margin >= MIN_MARGIN and disc >= MIN_DISCRIMINATION:
                break
            print("  %-14s seed %d rejected: min margin %.3f, discrimination %.3f" % (v["name"], seed, margin, disc))
        else:
            sys.exit("no usable seed for " + v["name"])
        size = sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))
        print("%-14s seed %d  min greedy margin %.3f  feature changes logits by up to %.3f  native-%s noise %.4f  %d KB" % (
            v["name"], seed, margin, disc, v["dtype"], native_err, size // 1024))


if __name__ == "__main__":
    main()
