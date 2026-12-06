#!/usr/bin/env python3
"""Fixtures for the windowed resize + centre crop of io/image_processor.cpp: what transformers' PIL-backend CLIPImageProcessor returns
for very thin photos (banners, dividers, 1 pixel wide strips) whose resized image is far larger than the crop: a 1 x 2500 photo is
resized to 224 x 560000 (125 Mpx) and cut to 224 x 224. Our code computes only the crop; the reference is the full PIL pipeline.

  tests/data/image_extreme/*.png        the photos (deterministic noise / smooth content)
  tests/data/image_extreme/cases.json   per case: photo, preprocessor_config.json content, expected tensor (shape, offset in expected.bin)
  tests/data/image_extreme/expected.bin float32 little-endian pixel_values

  /opt/aic_ref/bin/python -I scripts/make_image_extreme_fixture.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "image_extreme")


def noise(w, h, seed):
    rs = np.random.RandomState(seed)
    return rs.randint(0, 256, (h, w, 3)).astype(np.uint8)


def smooth(w, h, seed):
    rs = np.random.RandomState(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.stack([128 + 100 * np.sin(x / 17.0 + y / 91.0), 255 * x / max(1, w - 1) * 0.5 + 255 * y / max(1, h - 1) * 0.5, 128 + 110 * np.sin((x - y) / 23.0)], -1)
    img += rs.randn(h, w, 3) * 0.6
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    os.makedirs(OUT, exist_ok=True)
    from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil
    photos = {
        "thin_1x2500.png": noise(1, 2500, 1),       # the banner of the review: 224 x 560000 for a 224 px model
        "thin_2x2700.png": noise(2, 2700, 2),
        "thin_2500x1.png": noise(2500, 1, 3),
        "thin_3000x2.png": noise(3000, 2, 4),
        "thin_1x300.png": noise(1, 300, 5),
        "thin_50x1500.png": smooth(50, 1500, 6),  # the height shrinks much more than the width: Pillow's vertical pass comes first
        "thin_1500x50.png": smooth(1500, 50, 7),
    }
    for name, arr in photos.items():
        Image.fromarray(arr).save(os.path.join(OUT, name), optimize=True)
    clip32 = {"size": {"shortest_edge": 32}, "crop_size": {"height": 32, "width": 32}}
    hub224 = {"crop_size": 224, "do_center_crop": True, "do_normalize": True, "do_resize": True, "image_mean": [0.48145466, 0.4578275, 0.40821073],
              "image_std": [0.26862954, 0.26130258, 0.27577711], "resample": 3, "size": 224}
    cases, buf = [], bytearray()

    def add(photo, cfg, tag):
        im = Image.open(os.path.join(OUT, photo))
        p = CLIPImageProcessorPil.from_dict(dict(cfg))
        ref = np.ascontiguousarray(p(images=im, return_tensors="np", do_convert_rgb=True)["pixel_values"][0], dtype="<f4")
        cases.append({"image": photo, "config": cfg, "tag": tag, "shape": list(ref.shape), "off": len(buf) // 4})
        buf.extend(ref.tobytes())

    for name in photos:
        add(name, clip32, "clip32")
    add("thin_1x2500.png", hub224, "hub224")
    for code in range(6):  # every resample filter on the extreme photos (nearest included)
        add("thin_2x2700.png", {**clip32, "resample": code}, "resample%d" % code)
        add("thin_1500x50.png", {**clip32, "resample": code}, "resample%d_wide" % code)
    # a crop larger than the resized image in one or both directions: the window sits inside zero borders (odd differences: bottom / right)
    for name in ("thin_1x300.png", "thin_2500x1.png", "thin_50x1500.png"):
        add(name, {**clip32, "crop_size": {"height": 40, "width": 70}}, "crop40x70")
        add(name, {**clip32, "crop_size": {"height": 33, "width": 45}}, "crop33x45")
        add(name, {**clip32, "crop_size": {"height": 20, "width": 11}}, "crop20x11")
    with open(os.path.join(OUT, "expected.bin"), "wb") as f:
        f.write(bytes(buf))
    with open(os.path.join(OUT, "cases.json"), "w") as f:
        json.dump({"schema": "aic-imageextreme-fixture/1", "cases": cases}, f, indent=0, sort_keys=True)
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print("%d cases, total %.1f KB" % (len(cases), total / 1024))


if __name__ == "__main__":
    sys.exit(main())
