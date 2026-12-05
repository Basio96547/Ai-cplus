#!/opt/aic_ref/bin/python
"""Whisper fixtures: a RANDOM-INIT transformers WhisperForConditionalGeneration (real library, no pretrained weights).

Writes tests/data/whisper/:
  model/config.json, model/generation_config.json, model/model.safetensors   a tiny checkpoint with hub tensor names
  golden.bin + index.json                                                    float32 tensors and generation results

Size: d_model 64, 2 + 2 layers, 4 heads, 80 mel bins, vocab 96, max_source_positions 40 (so the encoder takes 80 mel
frames instead of 3000: a config override that keeps the fixture small, the architecture is otherwise Whisper's),
max_target_positions 24. Every parameter is re-randomised after construction (LayerNorm affine, all biases, the encoder
sinusoid table, both position tables) so that every layer matters: transformers initialises most of them to identity.

Golden tensors (all computed by transformers in float32 from the stored weights):
  mel [2, 80, 80]            encoder_out [2*40, 64]      cross_k/cross_v per decoder layer [2*40, 64]
  dec_ids [2, 10]            dec_logits [2*10, 96]       dec_hidden [2*10, 64] (after the decoder layer norm)
  sinusoids [40, 64]         transformers' sinusoids() for the positions fallback
Generation: an explicit greedy loop written here (full recompute of the decoder at every step, no KV cache, no hidden
processors): logits of the last position, suppress_tokens set to -inf at every step, begin_suppress_tokens at the first
generated step, stop at eos. The same prompts are also run through model.generate (do_sample False, num_beams 1) and the
script asserts both agree, so the loop is not a private reading of the rules.
Run (needs the venv):  /opt/aic_ref/bin/python scripts/make_whisper_fixture.py
"""
import json
import os

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import WhisperConfig, WhisperForConditionalGeneration, GenerationConfig
from transformers.models.whisper.modeling_whisper import sinusoids

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "whisper")
os.makedirs(os.path.join(OUT, "model"), exist_ok=True)
torch.manual_seed(1234)
rng = np.random.default_rng(1234)

EMB_STD = float(os.environ.get('EMB_STD', '0.3'))
OUT_SCALE = float(os.environ.get('OUT_SCALE', '1.0'))
EOS_SCALE = float(os.environ.get('EOS_SCALE', '1.5'))
VOCAB, EOS, SOT, EN, AR, TRANSLATE, TRANSCRIBE, NOTS = 96, 89, 90, 91, 92, 93, 94, 95
SUPPRESS = [1, 2, 5, 8, 13, 21, 34, 55, SOT, EN, TRANSLATE, NOTS]
BEGIN_SUPPRESS = [3, EOS]
cfg = WhisperConfig(
    vocab_size=VOCAB, num_mel_bins=80, d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4,
    decoder_attention_heads=4, encoder_ffn_dim=128, decoder_ffn_dim=128, max_source_positions=40, max_target_positions=24,
    pad_token_id=EOS, bos_token_id=EOS, eos_token_id=EOS, decoder_start_token_id=SOT, suppress_tokens=SUPPRESS,
    begin_suppress_tokens=BEGIN_SUPPRESS, dropout=0.0, attention_dropout=0.0, activation_dropout=0.0,
)
model = WhisperForConditionalGeneration(cfg).eval()


def rnd(shape, std):
    return torch.from_numpy((rng.standard_normal(shape) * std).astype(np.float32))


with torch.no_grad():
    for name, p in list(model.named_parameters()):
        if p.ndim == 1:
            if "layer_norm" in name and name.endswith("weight"):
                p.copy_(1.0 + rnd(p.shape, 0.2))
            else:  # every bias, layer-norm bias
                p.copy_(rnd(p.shape, 0.2))
        elif "embed_tokens" in name:
            p.copy_(rnd(p.shape, EMB_STD))
        elif "embed_positions" in name:
            p.copy_(rnd(p.shape, 0.5))
        elif p.ndim == 3:      # conv: fan_in scaling
            p.copy_(rnd(p.shape, 1.0 / np.sqrt(p.shape[1] * p.shape[2])))
        else:                  # linear: fan_in scaling, a little larger than 1 so attention is not uniform
            p.copy_(rnd(p.shape, 1.3 / np.sqrt(p.shape[1])))
            if name.startswith("model.decoder.layers.") and (".out_proj." in name or ".fc2." in name):
                p.mul_(OUT_SCALE)  # keep the token-dependent part of the residual stream visible: otherwise greedy decoding repeats one token
    emb = model.model.decoder.embed_tokens.weight  # the end-of-text row points where the frequent tokens point, so that some greedy runs stop on eos
    emb[EOS].copy_(EOS_SCALE * emb[[16, 28, 29, 74]].mean(dim=0))
    model.model.encoder.embed_positions.weight.copy_(rnd(model.model.encoder.embed_positions.weight.shape, 0.5))

# ---- weights file with hub names (the tied output head is not stored, like in a real checkpoint) -----------------------------
state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items() if k != "proj_out.weight"}
save_file(state, os.path.join(OUT, "model", "model.safetensors"))
cfg.save_pretrained(os.path.join(OUT, "model"))
gen = {"lang_to_id": {"<|en|>": EN, "<|ar|>": AR}, "task_to_id": {"translate": TRANSLATE, "transcribe": TRANSCRIBE}, "no_timestamps_token_id": NOTS,
       "is_multilingual": True, "decoder_start_token_id": SOT, "eos_token_id": EOS, "pad_token_id": EOS, "suppress_tokens": SUPPRESS,
       "begin_suppress_tokens": BEGIN_SUPPRESS, "max_length": 24}
with open(os.path.join(OUT, "model", "generation_config.json"), "w") as f:
    json.dump(gen, f, indent=1)

# ---- golden tensors -----------------------------------------------------------------------------------------------------------
blob, index, offset = [], {"tensors": {}, "generation": []}, 0


def store(name, t):
    global offset
    a = np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
    index["tensors"][name] = {"shape": list(a.shape), "off": offset}
    blob.append(a.reshape(-1))
    offset += a.size


mel = torch.from_numpy((rng.standard_normal((2, 80, 80)) * 0.6 + 0.1).astype(np.float32))
with torch.no_grad():
    enc = model.model.encoder(mel).last_hidden_state                      # [2, 40, 64]
    enc2 = enc.reshape(-1, 64)
    ids = torch.from_numpy(rng.integers(0, VOCAB, size=(2, 10)).astype(np.int64))
    out = model.model.decoder(input_ids=ids, encoder_hidden_states=enc, use_cache=False)
    dec_hidden = out.last_hidden_state
    logits = model.proj_out(dec_hidden)
store("mel", mel)
store("encoder_out", enc2)
for i, layer in enumerate(model.model.decoder.layers):
    with torch.no_grad():
        store("cross_k.%d" % i, layer.encoder_attn.k_proj(enc).reshape(-1, 64))
        store("cross_v.%d" % i, layer.encoder_attn.v_proj(enc).reshape(-1, 64))
store("dec_ids", ids.float())
store("dec_hidden", dec_hidden.reshape(-1, 64))
store("dec_logits", logits.reshape(-1, VOCAB))
store("sinusoids", sinusoids(40, 64))

# ---- greedy generation: explicit loop, and the same through model.generate ----------------------------------------------------------


prompts = {"multilingual_ar_transcribe": [SOT, AR, TRANSCRIBE, NOTS], "multilingual_en_translate": [SOT, EN, TRANSLATE, NOTS], "english_only": [SOT, NOTS]}
MAX_NEW = 14
# Search random mels for informative cases: several distinct tokens, and some that stop on eos before MAX_NEW.
cands = []
for seed in range(120):
    r = np.random.default_rng(500 + seed)  # structured mels (two spectral shapes, switching at a random frame): iid noise gives near-identical encoder outputs
    cut = int(r.integers(10, 70))
    shape_a, shape_b = r.standard_normal((80, 1)) * 1.5, r.standard_normal((80, 1)) * 1.5
    mel_np = np.where(np.arange(80)[None, :] < cut, shape_a, shape_b) + r.standard_normal((80, 80)) * 0.3
    mel_c = torch.from_numpy(mel_np[None].astype(np.float32))
    with torch.no_grad():
        e = model.model.encoder(mel_c).last_hidden_state
    for pname, prompt in prompts.items():
        cands.append((seed, pname, prompt, mel_c, e))


def greedy(enc_h, prompt, max_new, suppress, begin_suppress):
    toks = list(prompt)
    new = []
    for step in range(max_new):
        with torch.no_grad():
            h = model.model.decoder(input_ids=torch.tensor([toks]), encoder_hidden_states=enc_h, use_cache=False).last_hidden_state
            lg = model.proj_out(h)[0, -1].clone()
        lg[suppress] = -float("inf")
        if step == 0:
            lg[begin_suppress] = -float("inf")
        t = int(lg.argmax())
        if t == EOS:
            return new, True
        toks.append(t)
        new.append(t)
    return new, False


def via_generate(mel1, prompt, max_new):
    with torch.no_grad():
        o = model.generate(input_features=mel1, decoder_input_ids=torch.tensor([prompt]), do_sample=False, num_beams=1, max_new_tokens=max_new,
                           suppress_tokens=SUPPRESS, begin_suppress_tokens=BEGIN_SUPPRESS, eos_token_id=EOS, pad_token_id=EOS,
                           decoder_start_token_id=SOT, return_timestamps=False, return_dict_in_generate=True)
    new = o["sequences"][0].tolist()[len(prompt):]
    return new[:new.index(EOS)] if EOS in new else new


results = []
for seed, pname, prompt, mel_c, e in cands:
    new, eos = greedy(e, prompt, MAX_NEW, SUPPRESS, BEGIN_SUPPRESS)
    results.append((seed, pname, prompt, mel_c, new, eos))
chosen = []
for pname in prompts:  # per prompt kind: two cases that run to the limit with >= 4 distinct tokens, one that stops on eos after >= 3 tokens
    mine = [r for r in results if r[1] == pname]
    full = [r for r in mine if not r[5] and len(set(r[4])) >= 4][:2]
    stop = [r for r in mine if r[5] and len(r[4]) >= 3 and len(set(r[4])) >= 2][:2]
    chosen += full + stop
agree = 0
for seed, pname, prompt, mel_c, new, eos in chosen:
    ref = None
    try:
        ref = via_generate(mel_c, prompt, MAX_NEW)
    except Exception as ex:  # report, do not hide
        print("generate() not usable for", pname, "->", type(ex).__name__, str(ex)[:200])
    if ref is not None:
        assert ref == new, ("loop and generate() disagree", pname, seed, ref, new)
        agree += 1
    name = "gen_mel.%d" % len(index["generation"])
    store(name, mel_c)
    index["generation"].append({"mel": name, "name": pname, "prompt": prompt, "max_new": MAX_NEW, "tokens": new, "stopped_by_eos": eos, "checked_against_generate": ref is not None})
print("loop == model.generate on %d of %d cases" % (agree, len(index["generation"])))
print("generated lengths:", [len(g["tokens"]) for g in index["generation"]], "eos stops:", sum(g["stopped_by_eos"] for g in index["generation"]))
print("tokens:", [g["tokens"] for g in index["generation"]])

data = np.concatenate(blob).astype("<f4")
with open(os.path.join(OUT, "golden.bin"), "wb") as f:
    f.write(data.tobytes())
index.update({"file": "golden.bin", "floats": int(data.size), "torch": torch.__version__, "suppress_tokens": SUPPRESS, "begin_suppress_tokens": BEGIN_SUPPRESS,
              "eos": EOS, "sot": SOT, "notimestamps": NOTS})
with open(os.path.join(OUT, "index.json"), "w") as f:
    json.dump(index, f, separators=(",", ":"))
tot = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(OUT) for fn in fns)
print("fixture bytes:", tot)
