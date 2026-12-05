#!/usr/bin/env python3
"""Fixtures for nn/clip.cpp + engine/image_embed.cpp: small random-initialised Hugging Face CLIPModel checkpoints (every
parameter randomised, including class_embedding, both position tables, the projections and logit_scale) saved with
save_pretrained, and the outputs of the real transformers forward pass:
  get_image_features(pixel_values), get_text_features(input_ids) one text at a time (padding cannot matter), and the
  forward() logits of a padded batch (attention_mask given), for text towers using both end-of-text rules of transformers
  (eos_token_id == 2: argmax of the ids; otherwise: first position holding eos_token_id).
Texts are taken from tests/data/clip_tokenizer/cases.json (ids made by transformers' own CLIPTokenizer), so the tiny model
shares that fixture's 1089-entry vocabulary; tests copy its vocab.json / merges.txt / tokenizer.json next to the weights.

  /opt/aic_ref/bin/python -I scripts/make_clip_fixture.py          (writes tests/data/clip_tiny/)

Real pretrained checkpoints are NOT used (huggingface.co is not reachable from the build machine).
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import CLIPConfig, CLIPModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "clip_tiny")
TOK = os.path.join(ROOT, "tests", "data", "clip_tokenizer")
B = 3
MAXPOS = 16


def randomise(model, seed):
    rs = np.random.RandomState(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            shape = tuple(p.shape)
            if name == "logit_scale":
                a = np.array(2.5)
            elif name.endswith(("token_embedding.weight", "class_embedding")):
                a = rs.randn(*shape) * 0.5
            elif name.endswith("position_embedding.weight"):
                a = rs.randn(*shape) * 0.3
            elif "norm" in name and name.endswith("weight"):
                a = 1.0 + 0.15 * rs.randn(*shape)
            elif name.endswith("bias"):
                a = 0.1 * rs.randn(*shape)
            elif p.ndim >= 2:
                a = rs.randn(*shape) / np.sqrt(int(np.prod(shape[1:])))
            else:
                a = rs.randn(*shape) * 0.1
            p.copy_(torch.from_numpy(np.asarray(a, dtype=np.float32).reshape(shape)))


class Blob:
    def __init__(self):
        self.buf = bytearray()
        self.index = {}

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype="<f4")
        self.index[name] = {"shape": list(arr.shape), "off": len(self.buf) // 4}
        self.buf += arr.tobytes()


def features(out):
    """transformers 5 returns an output object whose pooler_output is the projected feature; older ones return the tensor."""
    return (out.pooler_output if hasattr(out, "pooler_output") else out).detach().numpy()


def pick_texts():
    cases = json.load(open(os.path.join(TOK, "cases.json"), encoding="utf-8"))
    want = {}
    for c in cases:
        n = len(c["model"])
        if 3 <= n <= MAXPOS and n not in want and c["text"].strip():
            want[n] = c
    chosen = [want[n] for n in sorted(want)]
    # at least one Arabic and one CJK text among the chosen, when the corpus has them
    for probe in ("ا", "中"):
        if not any(probe in c["text"] for c in chosen):
            for c in cases:
                if probe in c["text"] and 3 <= len(c["model"]) <= MAXPOS:
                    chosen.append(c)
                    break
    return chosen


def build(name, eos_rule, text_act, vision_act, seed, texts, e2e_images):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    vocab = len(json.load(open(os.path.join(TOK, "vocab.json"), encoding="utf-8")))
    bos, eos = vocab - 2, vocab - 1
    cfg = CLIPConfig(
        text_config=dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         max_position_embeddings=MAXPOS, hidden_act=text_act, bos_token_id=bos, eos_token_id=(2 if eos_rule == "argmax" else eos),
                         pad_token_id=eos, layer_norm_eps=1e-5),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8,
                           hidden_act=vision_act, layer_norm_eps=1e-6),
        projection_dim=24)
    model = CLIPModel(cfg)
    randomise(model, seed)
    model.eval()
    model.save_pretrained(d)
    from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil
    proc = CLIPImageProcessorPil(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
    proc.save_pretrained(d)

    blob = Blob()
    rs = np.random.RandomState(seed + 3)
    pixels = torch.from_numpy(rs.randn(B, 3, 32, 32).astype(np.float32))
    blob.add("pixel_values", pixels.numpy())
    with torch.no_grad():
        blob.add("image_features", features(model.get_image_features(pixel_values=pixels)))
        # texts one at a time (no padding at all) ...
        ids = [c["model"] for c in texts]
        tf = []
        for t in ids:
            tf.append(features(model.get_text_features(input_ids=torch.tensor([t])))[0])
        blob.add("text_features", np.stack(tf))
        # ... and the same texts as one padded batch, as forward() gets them: the pooled row must not change
        S = max(len(t) for t in ids)
        pad = np.full((len(ids), S), eos, dtype=np.int64)
        mask = np.zeros((len(ids), S), dtype=np.int64)
        for i, t in enumerate(ids):
            pad[i, :len(t)] = t
            mask[i, :len(t)] = 1
        batch_tf = features(model.get_text_features(input_ids=torch.from_numpy(pad), attention_mask=torch.from_numpy(mask)))
        diff = float(np.abs(batch_tf - np.stack(tf)).max())
        assert diff < 1e-5, "padding changed the pooled text feature: %g" % diff
        fwd = model(input_ids=torch.from_numpy(pad), pixel_values=pixels, attention_mask=torch.from_numpy(mask))
        blob.add("logits_per_image", fwd.logits_per_image.numpy())
        blob.add("logits_per_text", fwd.logits_per_text.numpy())
        blob.add("logit_scale_exp", model.logit_scale.exp().numpy().reshape(1))
        # raw ids that make the two end-of-text rules differ
        raw = [[bos, 5, 900, 33, eos, eos], [10, 700, 3, 5, 700], [bos, 40, 41, eos, 1000, eos], [7], [bos, eos], list(range(100, 100 + MAXPOS))]
        rf = [features(model.get_text_features(input_ids=torch.tensor([t])))[0] for t in raw]
        blob.add("raw_features", np.stack(rf))
        # whole pipeline: image file -> transformers' PIL image processor -> model
        e2e = []
        for path in e2e_images:
            pv = proc(images=Image.open(os.path.join(ROOT, path)), return_tensors="pt")["pixel_values"]
            key = os.path.basename(path)
            blob.add("e2e_pixels_" + key, pv.numpy())
            blob.add("e2e_features_" + key, features(model.get_image_features(pixel_values=pv)))
            e2e.append(path)
    with open(os.path.join(d, "expected.bin"), "wb") as f:
        f.write(bytes(blob.buf))
    meta = {"schema": "aic-clip-fixture/1", "batch": B, "eos_rule": eos_rule, "tensors": blob.index, "texts": [c["text"] for c in texts],
            "text_ids": ids, "raw_ids": raw, "e2e": e2e, "bos": bos, "eos": eos}
    with open(os.path.join(d, "case.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, sort_keys=True)
    size = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    print("%-12s eos rule %-8s act %s/%s  %d texts  %6.1f KB" % (name, eos_rule, text_act, vision_act, len(texts), size / 1024))
    return size


def main():
    torch.manual_seed(0)
    photos = ["tests/data/jpeg/photo_128x96_420.jpg", "tests/data/image/png/pil_photo_160x120.png"]
    texts = pick_texts()
    print("texts:", [(len(c["model"]), c["text"][:30]) for c in texts])
    total = build("clip_quick", "argmax", "quick_gelu", "quick_gelu", 21, texts, photos)  # the openai/clip-vit-* configuration (eos_token_id 2)
    total += build("clip_gelu", "first", "gelu", "gelu", 22, texts, photos)                # laion-style: exact GELU, eos_token_id = the real id
    print("total %.1f KB" % (total / 1024))


if __name__ == "__main__":
    sys.exit(main())
