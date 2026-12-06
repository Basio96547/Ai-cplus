#!/usr/bin/env python3
"""Fixtures for io/image_processor.cpp: what transformers' image processors (CLIP, ViT, DeiT) return for photos of tests/data
and for three larger synthetic photos written here, over many preprocessor_config.json variants.

  reference  the PIL backend (CLIPImageProcessorPil, ViTImageProcessorPil, DeiTImageProcessorPil): bit-for-bit what
             transformers 4.x computed and what the models were validated with. Our code must match it to float rounding.
  torchvision  transformers 5's default `CLIPImageProcessor` (torchvision backend), stored too for the size-32 cases: its
             uint8 resize rounds differently from Pillow (up to two 8-bit levels: 0.030 after normalisation); the C++ test checks that we stay inside that.
  alpha_over_white.bin  PIL.Image.alpha_composite(white, rgba).convert("RGB") for all 256 alpha values x all 256 values
             of three colour patterns (what convert_to_rgb does for transparency).
  resize_sizes.json  transformers' get_resize_output_image_size for many (width, height).

  /opt/aic_ref/bin/python -I scripts/make_image_processor_fixture.py        (writes tests/data/image_processor/)
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "data", "image_processor")

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def photo_like(w, h, seed):
    rs = np.random.RandomState(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 128 + 100 * np.sin(x / 17.0) * np.cos(y / 23.0)
    g = 255 * x / max(1, w - 1) * 0.6 + 0.4 * 255 * y / max(1, h - 1)
    b = 128 + 120 * np.sin((x + y) / 11.0)
    img = np.stack([r, g, b], -1) + rs.randn(h, w, 3) * 3
    for _ in range(10):  # hard-edged blobs: edges are where resize filters differ
        cx, cy, rad = rs.randint(0, w), rs.randint(0, h), rs.randint(8, max(9, min(w, h) // 4))
        mask = (x - cx) ** 2 + (y - cy) ** 2 < rad ** 2
        img[mask] = rs.randint(0, 256, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


class Blob:
    def __init__(self):
        self.buf = bytearray()

    def add(self, arr):
        arr = np.ascontiguousarray(arr, dtype="<f4")
        off = len(self.buf) // 4
        self.buf += arr.tobytes()
        return {"shape": list(arr.shape), "off": off}


def main():
    os.makedirs(OUT, exist_ok=True)
    from transformers import CLIPImageProcessor, DeiTImageProcessor, ViTImageProcessor
    from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil
    from transformers.models.deit.image_processing_pil_deit import DeiTImageProcessorPil
    from transformers.models.vit.image_processing_pil_vit import ViTImageProcessorPil
    pil_cls = {"clip": CLIPImageProcessorPil, "vit": ViTImageProcessorPil, "deit": DeiTImageProcessorPil}
    tv_cls = {"clip": CLIPImageProcessor, "vit": ViTImageProcessor, "deit": DeiTImageProcessor}

    # larger photos (smooth content: they compress to small PNGs)
    synth = {"photo_400x300.png": (400, 300, 801), "tall_240x640.png": (240, 640, 802), "wide_1200x90.png": (1200, 90, 803)}
    for name, (w, h, seed) in synth.items():
        Image.fromarray(photo_like(w, h, seed)).save(os.path.join(OUT, name), optimize=True)
    rel = lambda p: p  # noqa: E731  (paths are relative to tests/data/)
    own = lambda n: "image_processor/" + n  # noqa: E731

    photos = ["jpeg/photo_128x96_420.jpg", "jpeg/photo_128x96_prog.jpg", "jpeg/pil_q50.jpg", "image/png/pil_photo_160x120.png",
              own("photo_400x300.png"), own("tall_240x640.png"), own("wide_1200x90.png")]
    odd = ["jpeg/pil_gray.jpg", "jpeg/pil_cmyk.jpg", "jpeg/exif_6_pillow.jpg", "jpeg/exif_3_II.jpg", "jpeg/adobe_rgb.jpg",
           "image/png/ct6_bd8_i0_17x33_none_huffman.png", "image/png/ct6_bd8_i1_17x33_paeth_fast.png", "image/png/ct6_bd8_i0_1x1_cycle_stored.png",
           "image/png/pil_LA_noise_17x33_z1.png", "image/png/pil_P8_trns.png", "image/png/pil_P_gradient_17x33_z1.png",
           "image/png/ct2_bd16_i0_17x33_none_huffman.png", "image/png/pil_1_noise_17x33_z9.png", "image/png/ct6_bd8_i0_255x2_sub_rle.png"]

    clip32 = {"size": {"shortest_edge": 32}, "crop_size": {"height": 32, "width": 32}}
    hub224 = {"crop_size": 224, "do_center_crop": True, "do_normalize": True, "do_resize": True, "feature_extractor_type": "CLIPFeatureExtractor",
              "image_mean": CLIP_MEAN, "image_std": CLIP_STD, "resample": 3, "size": 224}  # openai/clip-vit-base-patch32/preprocessor_config.json
    vit32 = {"do_normalize": True, "do_resize": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 2, "size": {"height": 32, "width": 32}}
    vit_int = {"do_normalize": True, "do_resize": True, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 2, "size": 32}   # google/vit-base-patch16-224 style
    deit = {"do_resize": True, "size": 40, "resample": 3, "do_center_crop": True, "crop_size": {"height": 32, "width": 32},
            "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}                                                    # facebook/deit-* style

    cases = []
    blob = Blob()

    def add(family, cfg, path, tag, with_tv=True, exif=False):
        im = Image.open(os.path.join(ROOT, "tests", "data", path))
        if exif:
            # The engine decodes JPEGs upright from their EXIF orientation (io::decode_image_file) and transformers' processors do NOT:
            # PIL.Image.open keeps the stored pixels. So the reference for these cases is fed the upright photo, which is what our
            # processor receives; a stock pipeline fed Image.open(path) would differ for such a file (documented in engine/image_embed.h,
            # pinned by tests/test_vitclip_robust.cpp "[EXIF: the engine embeds JPEGs upright]").
            im = ImageOps.exif_transpose(im)
        p = pil_cls[family].from_dict(dict(cfg))
        # ViT / DeiT configs do not set do_convert_rgb (a gray or RGBA photo would fail there); we always convert, so ask for it
        extra = {} if "do_convert_rgb" in cfg else {"do_convert_rgb": True}
        ref = p(images=im, return_tensors="np", **extra)["pixel_values"][0]
        entry = {"image": path, "family": "vit" if family in ("vit", "deit") else "clip", "config": cfg, "tag": tag, "out": blob.add(ref)}
        if with_tv:
            try:
                tv = tv_cls[family].from_dict(dict(cfg))(images=im, return_tensors="np", **extra)["pixel_values"][0]
                entry["tv"] = blob.add(tv.numpy() if hasattr(tv, "numpy") else tv)
                entry["tv_max_diff"] = float(np.abs(np.asarray(tv) - ref).max())
            except Exception as e:  # noqa: BLE001  (not every resample filter exists in the torchvision backend)
                entry["tv_error"] = type(e).__name__
        cases.append(entry)

    for p in photos + odd:
        add("clip", clip32, p, "clip32", with_tv=(p in photos), exif=("exif" in p))
    for p in photos[:4] + [odd[0], odd[5], odd[8], odd[9]]:
        add("vit", vit32, p, "vit32", with_tv=(p in photos))
        add("vit", vit_int, p, "vit_int", with_tv=False)
        add("deit", deit, p, "deit40_crop32", with_tv=(p in photos))
    # the hub configuration at the real size (only one photo: 602 KB per tensor)
    add("clip", hub224, own("photo_400x300.png"), "hub224", with_tv=False)
    # crop larger than the image: transformers pads with zeros (odd differences go to the bottom / right)
    for p in ["jpeg/pil_q50.jpg", "image/png/ct6_bd8_i0_17x33_none_huffman.png", "image/png/ct6_bd8_i0_255x2_sub_rle.png"]:
        add("clip", {"do_resize": False, "do_center_crop": True, "crop_size": {"height": 40, "width": 70}}, p, "pad_crop", with_tv=False)
        add("clip", {"do_resize": False, "do_center_crop": True, "crop_size": {"height": 9, "width": 8}}, p, "small_crop", with_tv=False)
    # every resample filter, a non-square result without crop, a custom rescale factor, no normalisation
    for code in range(6):
        add("vit", {"size": {"height": 24, "width": 40}, "resample": code, "do_center_crop": False, "image_mean": [0.5] * 3, "image_std": [0.5] * 3},
            photos[0], "resample%d_24x40" % code, with_tv=False)
        add("clip", {**clip32, "resample": code}, photos[4], "clip_resample%d" % code, with_tv=False)
    add("vit", {"size": {"height": 32, "width": 32}, "rescale_factor": 1 / 127.5, "do_normalize": False}, photos[3], "rescale_only", with_tv=False)
    add("vit", {"size": {"height": 32, "width": 32}, "do_rescale": False, "do_normalize": False}, photos[3], "raw_values", with_tv=False)
    add("vit", {"size": {"height": 32, "width": 32}, "do_rescale": False, "image_mean": [100, 110, 120], "image_std": [50, 60, 70]}, photos[3], "norm_without_rescale", with_tv=False)
    add("clip", {**clip32, "do_resize": False}, photos[3], "no_resize_crop")
    add("clip", {**clip32, "do_convert_rgb": False}, photos[0], "no_convert_rgb", with_tv=False)

    with open(os.path.join(OUT, "expected.bin"), "wb") as f:
        f.write(bytes(blob.buf))
    max_tv = max((c.get("tv_max_diff", 0.0) for c in cases), default=0.0)
    with open(os.path.join(OUT, "cases.json"), "w") as f:
        json.dump({"schema": "aic-imageproc-fixture/1", "cases": cases}, f, indent=0, sort_keys=True)

    # alpha compositing over white, all (alpha, value) pairs
    x = np.arange(256, dtype=np.int64)
    rgba = np.zeros((256, 256, 4), np.uint8)
    rgba[..., 0] = x[None, :]
    rgba[..., 1] = 255 - x[None, :]
    rgba[..., 2] = (x[None, :] * 7 + x[:, None] * 3) % 256
    rgba[..., 3] = x[:, None]
    comp = Image.alpha_composite(Image.new("RGBA", (256, 256), (255, 255, 255, 255)), Image.fromarray(rgba, "RGBA")).convert("RGB")
    with open(os.path.join(OUT, "alpha_over_white.bin"), "wb") as f:
        f.write(np.asarray(comp, np.uint8).tobytes())

    # resize geometry
    from transformers.image_transforms import get_resize_output_image_size
    rs = np.random.RandomState(5)
    dims = [(1, 1), (1, 9), (9, 1), (255, 2), (2, 255), (224, 224), (224, 300), (300, 224), (225, 224), (4000, 3), (640, 480), (480, 640)]
    dims += [(int(rs.randint(1, 1500)), int(rs.randint(1, 1500))) for _ in range(300)]
    sizes = []
    for (w, h) in dims:
        for s in (32, 224):
            hh, ww = get_resize_output_image_size(np.zeros((3, h, w), np.uint8), size=s, default_to_square=False, input_data_format="channels_first")
            sizes.append([w, h, s, int(ww), int(hh)])
    with open(os.path.join(OUT, "resize_sizes.json"), "w") as f:
        json.dump(sizes, f)

    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
    print("%d cases, %d resize sizes, torchvision backend max |diff| over the size-32 cases: %.5f (two 8-bit levels after normalisation = %.5f)" %
          (len(cases), len(sizes), max_tv, 2 / 255 / min(CLIP_STD)))
    print("total %.1f KB" % (total / 1024))


if __name__ == "__main__":
    sys.exit(main())
