#!/usr/bin/env python3
"""Fixtures for nn/vit.cpp: small random-initialised Hugging Face ViT / DeiT models (weights randomised so that every
parameter matters: LayerNorm gains and biases, cls / distillation tokens, positions), their config.json + safetensors as
transformers' save_pretrained writes them, and the outputs of the real transformers forward pass.

  /opt/aic_ref/bin/python -I scripts/make_vit_fixture.py          (writes tests/data/vit_tiny/)

Real pretrained checkpoints are NOT used (huggingface.co is not reachable from the build machine): the reference is the
transformers model with random weights, which exercises exactly the same code.
"""
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import (DeiTConfig, DeiTForImageClassificationWithTeacher, ViTConfig, ViTForImageClassification, ViTModel)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "vit_tiny")
B = 3


def randomise(model, seed):
    rs = np.random.RandomState(seed)
    with torch.no_grad():
        for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            shape = tuple(p.shape)
            if name.endswith(("cls_token", "distillation_token", "position_embeddings")):
                a = rs.randn(*shape) * 0.5
            elif "layernorm" in name and name.endswith("weight"):
                a = 1.0 + 0.15 * rs.randn(*shape)
            elif name.endswith("bias"):
                a = 0.1 * rs.randn(*shape)
            elif p.ndim >= 2:
                fan_in = int(np.prod(shape[1:]))
                a = rs.randn(*shape) / np.sqrt(fan_in) * (0.6 if "classifier" in name else 1.0)
            else:
                a = rs.randn(*shape) * 0.1
            p.copy_(torch.from_numpy(a.astype(np.float32)))


class Blob:
    def __init__(self):
        self.buf = bytearray()
        self.index = {}

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype="<f4")
        self.index[name] = {"shape": list(arr.shape), "off": len(self.buf) // 4}
        self.buf += arr.tobytes()


def photo(path):
    return Image.open(os.path.join(ROOT, path)).convert("RGB")


def build_case(name, model, extra, seed, e2e_images, family):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    randomise(model, seed)
    model.eval()
    model.save_pretrained(d)
    cfg = model.config
    rs = np.random.RandomState(seed + 7)
    pixels = torch.from_numpy(rs.randn(B, cfg.num_channels, cfg.image_size, cfg.image_size).astype(np.float32))
    blob = Blob()
    blob.add("pixel_values", pixels.numpy())
    with torch.no_grad():
        out = model(pixel_values=pixels)
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        blob.add("last_hidden_state", out.last_hidden_state.numpy())
    if getattr(out, "pooler_output", None) is not None:
        blob.add("pooler_output", out.pooler_output.numpy())
    if getattr(out, "logits", None) is not None:
        blob.add("logits", out.logits.numpy())
    # whole pipeline: image file -> transformers' PIL image processor -> model
    from transformers.models.vit.image_processing_pil_vit import ViTImageProcessorPil
    proc = ViTImageProcessorPil(size={"height": cfg.image_size, "width": cfg.image_size}, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=2)
    proc.save_pretrained(d)
    e2e = []
    for path in e2e_images:
        pv = proc(images=photo(path), return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            o = model(pixel_values=pv)
        key = os.path.basename(path)
        blob.add("e2e_pixels_" + key, pv.numpy())
        entry = {"image": path}
        if getattr(o, "logits", None) is not None:
            blob.add("e2e_logits_" + key, o.logits.numpy())
        elif getattr(o, "pooler_output", None) is not None:
            blob.add("e2e_pooler_" + key, o.pooler_output.numpy())
        e2e.append(entry)
    with open(os.path.join(d, "expected.bin"), "wb") as f:
        f.write(bytes(blob.buf))
    meta = {"schema": "aic-vit-fixture/1", "family": family, "batch": B, "tensors": blob.index, "e2e": e2e, "extra": extra,
            "id2label": {str(k): v for k, v in getattr(cfg, "id2label", {}).items()} if getattr(cfg, "num_labels", 0) and "ForImageClassification" in type(model).__name__ else {}}
    with open(os.path.join(d, "case.json"), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    size = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d))
    print("%-18s %-44s %6.1f KB  tensors: %s" % (name, type(model).__name__, size / 1024, ", ".join(blob.index)))
    return size


def main():
    torch.manual_seed(0)
    photos = ["tests/data/jpeg/photo_128x96_420.jpg", "tests/data/image/png/pil_photo_160x120.png"]
    base = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, image_size=32, patch_size=8, layer_norm_eps=1e-6)
    total = 0
    # 1. ViTModel: exact GELU, with the dense + tanh pooler (no prefix in the checkpoint)
    total += build_case("vit_model", ViTModel(ViTConfig(hidden_act="gelu", qkv_bias=True, **base), add_pooling_layer=True), {}, 11, photos, "vit")
    # 2. ViTForImageClassification: tanh GELU ("gelu_new"), no q/k/v bias, three layers, five labels with real names ("vit." prefix)
    labels = {0: "tench", 1: "goldfish", 2: "قطة", 3: "tabby cat", 4: "cheeseburger"}
    cfg2 = ViTConfig(hidden_act="gelu_new", qkv_bias=False, num_labels=5, id2label=labels, label2id={v: k for k, v in labels.items()}, **{**base, "num_hidden_layers": 3})
    total += build_case("vit_cls", ViTForImageClassification(cfg2), {}, 12, photos, "vit")
    # 3. other geometry: 16 x 16 pixels in 4 x 4 patches (17 tokens), three heads of 16, GELU, a classifier of 3 labels
    cfg3 = ViTConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=3, intermediate_size=96, image_size=16, patch_size=4, hidden_act="gelu",
                     num_labels=3, layer_norm_eps=1e-12)
    total += build_case("vit_p4", ViTForImageClassification(cfg3), {}, 13, photos, "vit")
    # 4. DeiT with teacher: [CLS] + distillation token, two heads averaged
    cfg4 = DeiTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, image_size=32, patch_size=8, num_labels=4,
                      hidden_act="gelu", layer_norm_eps=1e-12)
    total += build_case("deit_teacher", DeiTForImageClassificationWithTeacher(cfg4), {}, 14, photos, "vit")
    print("total %.1f KB" % (total / 1024))


if __name__ == "__main__":
    sys.exit(main())
