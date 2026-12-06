#!/opt/aic_ref/bin/python
"""End-to-end fixtures for tests/test_mobilenetv3_review.cpp (tests/data/mobilenetv3_review/), made with the REAL timm / torchvision / Pillow.

Run:  /opt/aic_ref/bin/python scripts/make_mobilenetv3_review_fixture.py       (needs torch, timm, torchvision, safetensors, numpy, Pillow)

The first fixture set (scripts/make_mobilenetv3_fixture.py) checks the graph, the weights and the training maths tensor by tensor. This one
checks the whole prediction pipeline of the image classifier, photo file in -> class probabilities out, against the frameworks' own
pipelines in float64:

  timm_e2e/   a width-reduced timm MobileNetV3 (small, x0.25, 10 classes, input 48) with calibrated random weights. config.json is what
              timm 1.0.x writes: "num_features" is the TRUNK width (144 here), not the conv_head width (32), so reading the head width
              from config.json fails (finding: real repos such as mobilenetv3_large_100.ra4_e3600_r224_in1k say 960, not 1280).
  tv_e2e/     a torchvision mobilenet_v3_small of the same dimensions (torchvision tensor names, BatchNorm eps 1e-3) with calibrated
              random weights whose running variances are small, so the epsilon matters. config.json is the hub-style file of the
              equivalent timm model (the engine must notice the torchvision names by itself).
  photos/     PNG photos whose resized long side is odd (torchvision's single centre crop and a two-stage crop disagree by one pixel),
              and JPEG photos, two of them big enough for the reduced-size JPEG decode (shorter side / 8 >= 54).
  expected.json  per model and photo: the softmax probabilities of the reference pipeline
              timm:  timm.data.create_transform(eval)  = Resize(54, bicubic) + CenterCrop(48) + ToTensor + Normalize, model in float64
              tv:    torchvision Resize(54, bilinear) + CenterCrop(48) + ToTensor + Normalize, model in float64
              timm_e2e_fast_jpeg: the same for the JPEGs decoded at reduced size (Pillow's draft(): libjpeg's scaled IDCT), what fast_jpeg does;
              plus "margins": how far the reference is from each wrong variant (old two-stage crop, reduced JPEG decode, eps 1e-5), so the
              fixture can be shown to discriminate; the C++ test asserts those margins are what make its tolerance meaningful.

The weights are stored as float16 (rounded first, so the reference computes from exactly what the file holds): the fixtures stay < 1 MB.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from functools import partial
from PIL import Image
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_mobilenetv3_fixture as base  # make_model, randomize, tv_settings_from_timm
import timm
import torchvision.transforms as T
from torchvision.models import mobilenetv3 as tvm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "mobilenetv3_review")
SIZE, CROP_PCT = 48, 0.875
RESIZE = math.floor(SIZE / CROP_PCT)  # 54
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASSES, HEAD, MULT = 10, 32, 0.25


def photo(w, h, seed):
    """A busy synthetic picture: smooth random field + hard-edged shapes + noise, so a one pixel shift of the crop is visible."""
    rng = np.random.RandomState(seed)
    low = rng.rand(6, 8, 3)
    f = np.asarray(Image.fromarray((low * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float64)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(9):
        cx, cy, r = rng.rand() * w, rng.rand() * h, (0.05 + 0.15 * rng.rand()) * min(w, h)
        col = rng.rand(3) * 255
        if rng.rand() < 0.5:
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        else:
            m = (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r * 0.7)
        f[m] = col
    f += rng.randn(h, w, 3) * 2.5
    return Image.fromarray(np.clip(f, 0, 255).astype(np.uint8))


def long_side(w, h):
    return int(RESIZE * max(w, h) / min(w, h))


def two_stage(img, interp):
    """The pipeline the engine had before: cache the resize x resize centre square, then crop the centre of that."""
    r = T.Resize(RESIZE, interpolation=interp)(img)
    w, h = r.size
    off = lambda d: (d // 2) + ((d // 2) & 1 if d & 1 else 0)  # round-half-even(d / 2), as torchvision's CenterCrop
    sq = r.crop((off(w - RESIZE), off(h - RESIZE), off(w - RESIZE) + RESIZE, off(h - RESIZE) + RESIZE))
    return T.CenterCrop(SIZE)(sq)


def reduced_jpeg(path):
    """What the engine's fast_jpeg does: libjpeg decodes at 1/2, 1/4 or 1/8 (the largest keeping the shorter side >= RESIZE)."""
    im = Image.open(path)
    w, h = im.size
    for d in (8, 4, 2):
        if (min(w, h) + d - 1) // d >= RESIZE:
            im.draft("RGB", (w // d, h // d))  # Pillow picks the largest scale <= min(w // rw, h // rh)
            assert im.size == ((w + d - 1) // d, (h + d - 1) // d), (path, im.size, d)  # libjpeg's reduced size: ceil(dim / d)
            break
    return im.convert("RGB")


def probs(model, x):
    with torch.no_grad():
        return torch.softmax(model(x.double()[None]), 1)[0].double()


def main():
    os.makedirs(ROOT, exist_ok=True)
    ph = os.path.join(ROOT, "photos")
    os.makedirs(ph, exist_ok=True)
    # --- photos: (name, w, h, kind)
    specs = []
    odd = [(300, 200), (200, 300), (251, 170), (131, 187)]       # resized long side odd: torchvision's offset differs from a two-stage crop
    even = [(240, 180), (97, 97)]                                 # even / square: both pipelines agree
    for i, (w, h) in enumerate(odd + even):
        assert (long_side(w, h) % 2 == 1) == ((w, h) in odd) or (w == h), (w, h, long_side(w, h))
        specs.append(("png_%dx%d.png" % (w, h), photo(w, h, 10 + i), "png"))
    specs.append(("jpg_171x133.jpg", photo(171, 133, 30), "jpg"))   # small: needs no reduced decode
    specs.append(("jpg_640x480.jpg", photo(640, 480, 31), "jpg"))   # 480 / 8 = 60 >= 54: 1/8 decode with fast_jpeg
    specs.append(("jpg_500x700.jpg", photo(500, 700, 32), "jpg"))   # portrait, odd resized side (75), 1/8 decode
    for name, im, kind in specs:
        p = os.path.join(ph, name)
        if kind == "png":
            im.save(p, optimize=True)
        else:
            im.save(p, quality=88, subsampling=2)  # 4:2:0 like a phone
    norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    timm_tf = timm.data.create_transform(input_size=(3, SIZE, SIZE), interpolation="bicubic", crop_pct=CROP_PCT, mean=tuple(MEAN), std=tuple(STD), is_training=False)
    tv_tf = lambda img: norm(T.CenterCrop(SIZE)(T.Resize(RESIZE, interpolation=T.InterpolationMode.BILINEAR)(img)))
    pics = [Image.open(os.path.join(ph, n)).convert("RGB") for n, _, _ in specs]

    def soften(model, head, tf, spread=2.0):
        """Scales the classifier so that the logits over the photos have a standard deviation of ~`spread`: probabilities that are neither
        one-hot nor flat, i.e. sensitive to a one pixel shift of the crop."""
        with torch.no_grad():
            lg = torch.stack([model(tf(i)[None])[0] for i in pics])
            k = spread / float(lg.std())
            head.weight.data *= k
            head.bias.data *= k
        return k

    # --- timm model
    torch.manual_seed(321)
    tm = base.make_model("small", MULT, 1.0, HEAD, CLASSES)
    base.randomize(tm, 322, SIZE)
    print("timm logit scale", soften(tm, tm.classifier, timm_tf))
    with torch.no_grad():
        for v in tm.state_dict().values():
            if v.is_floating_point():
                v.copy_(v.to(torch.float16).to(torch.float32))
    d = os.path.join(ROOT, "timm_e2e")
    os.makedirs(d, exist_ok=True)
    save_file({k: v.detach().clone().to(torch.float16).contiguous() if v.is_floating_point() else v.detach().clone().contiguous() for k, v in tm.state_dict().items()},
              os.path.join(d, "model.safetensors"))
    trunk = tm.conv_head.in_channels
    cfg = {"architecture": "mobilenetv3_small_100", "num_classes": CLASSES, "num_features": trunk, "global_pool": "avg", "channel_multiplier": MULT,
           "pretrained_cfg": {"input_size": [3, SIZE, SIZE], "interpolation": "bicubic", "crop_pct": CROP_PCT, "mean": MEAN, "std": STD},
           "label_names": ["class_%d" % i for i in range(CLASSES)]}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    print("timm_e2e: num_features written as the trunk width", trunk, "(conv_head width", HEAD, ")")
    # --- torchvision model (same dimensions, eps 1e-3, small running variances)
    torch.manual_seed(654)
    ref = base.make_model("small", MULT, 1.0, HEAD, CLASSES)
    cfgs = base.tv_settings_from_timm(ref)
    vm = tvm.MobileNetV3(cfgs, HEAD, num_classes=CLASSES, norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.01))
    with torch.no_grad():  # conv weights followed by BatchNorm shrink, so the calibrated running variances are small (~1e-3 .. 1e-2): eps 1e-3 vs 1e-5 matters
        for mod in vm.modules():
            if isinstance(mod, nn.Conv2d) and mod.bias is None:
                mod.weight.data *= 0.06
    base.randomize(vm, 655, SIZE)  # calibrated BatchNorm statistics: the running variances follow the (small) activations
    print("tv logit scale", soften(vm, vm.classifier[3], tv_tf))
    with torch.no_grad():
        for v in vm.state_dict().values():
            if v.is_floating_point():
                v.copy_(v.to(torch.float16).to(torch.float32))
    d = os.path.join(ROOT, "tv_e2e")
    os.makedirs(d, exist_ok=True)
    save_file({k: v.detach().clone().to(torch.float16).contiguous() if v.is_floating_point() else v.detach().clone().contiguous() for k, v in vm.state_dict().items()},
              os.path.join(d, "model.safetensors"))
    tcfg = {"architecture": "mobilenetv3_small_100", "num_classes": CLASSES, "num_features": HEAD, "channel_multiplier": MULT,
            "pretrained_cfg": {"input_size": [3, SIZE, SIZE], "interpolation": "bilinear", "crop_pct": CROP_PCT, "mean": MEAN, "std": STD}}
    json.dump(tcfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    # --- references
    tm_d = tm.double().eval()
    vm_d = vm.double().eval()
    vm_wrong = base_copy_with_eps(vm, 1e-5)
    out = {"timm_e2e": {}, "tv_e2e": {}, "timm_e2e_fast_jpeg": {}, "margins": {}}
    worst_off, worst_jpg, worst_eps = 0.0, 0.0, 0.0
    for name, im, kind in specs:
        p = os.path.join(ph, name)
        img = Image.open(p).convert("RGB")
        px = timm_tf(img)
        pt = probs(tm_d, px)
        out["timm_e2e"][name] = [float(v) for v in pt]
        pv = probs(vm_d, tv_tf(img))
        out["tv_e2e"][name] = [float(v) for v in pv]
        m = {}
        m["two_stage_crop"] = float((probs(tm_d, norm(two_stage(img, T.InterpolationMode.BICUBIC))) - pt).abs().max())
        m["tv_eps_1e-5"] = float((probs(vm_wrong, tv_tf(img)) - pv).abs().max())
        if kind == "jpg":
            pr = probs(tm_d, timm_tf(reduced_jpeg(p)))
            out["timm_e2e_fast_jpeg"][name] = [float(v) for v in pr]
            m["reduced_jpeg"] = float((pr - pt).abs().max())
        out["margins"][name] = m
        print("%-18s %s" % (name, "  ".join("%s %.3g" % kv for kv in m.items())))
    json.dump(out, open(os.path.join(ROOT, "expected.json"), "w"), indent=0)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ROOT) for f in fs)
    print("total fixture bytes:", total)
    assert total < 1536 * 1024, "fixture exceeds 1.5 MB"


def base_copy_with_eps(m, eps):
    import copy
    c = copy.deepcopy(m).double().eval()
    for mod in c.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.eps = eps
    return c


if __name__ == "__main__":
    main()
