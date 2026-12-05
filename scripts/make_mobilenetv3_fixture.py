#!/opt/aic_ref/bin/python
"""Fixtures for the MobileNetV3 tests (tests/data/mobilenetv3/), generated with the REAL timm / torchvision classes.

Run:  /opt/aic_ref/bin/python scripts/make_mobilenetv3_fixture.py        (needs torch, timm, torchvision, safetensors, numpy)

What is written, per case (a directory):
  config.json         hub-style: architecture, num_classes, num_features, pretrained_cfg.input_size, label_names
                      (+ channel_multiplier / depth_multiplier, which timm encodes in the architecture NAME for the
                      registered widths but which the width-reduced test models need explicitly)
  model.safetensors   timm state dict (float32, including the int64 num_batches_tracked tensors the hub files have),
                      weights random but randomised so that every layer matters: BN statistics are first calibrated by
                      forward passes in train mode (so activations stay O(1) through all blocks) and then perturbed,
                      BN affine, conv biases, SE biases and the classifier are random.
  expected.safetensors float32 values computed in FLOAT64 by timm:
                      input, labels
                      eval.<tap>        stem, stage0.., trunk, pooled, features, logits   (BatchNorm with running stats)
                      train.logits / train.loss / train.grad.<param> / train.run_mean.<bn> / train.run_var.<bn>
                                        (BatchNorm with batch statistics; running statistics after ONE step, momentum 0.1)
                      frozen.loss / frozen.grad.<param>
                                        (eval-mode BatchNorm while all weights have gradients = the frozen-BN fine-tuning mode)
  tv_*                a torchvision mobilenet_v3 (same weights as the timm model is NOT possible: separate random model)
                      in tests/data/mobilenetv3/tv_small/ with torchvision tensor names + expected logits.
Also writes tests/data/mobilenetv3/realsize.json: every tensor name and shape of the REAL timm mobilenetv3_large_100 and
_small_100 (random weights, nothing downloaded) so the C++ builder is checked against the full-size architectures.

Also written: jpeg/ (six small synthetic JPEG photos for the image classifier tests, Pillow's libjpeg), and with --labels
data/imagenet1k_labels.txt (the 1000 ImageNet class names, torchvision's list = the order of the timm ra_in1k heads).
hub_configs/ is NOT generated: those four files are the config.json files the hub serves for timm/mobilenetv3_{large,small}_*
repos (read verbatim through the Hugging Face tool; byte counts 584 / 586 / 586 / 688), used to test config and preprocessing parsing.

No pretrained weights are involved (the weight downloads of huggingface.co are blocked here); the checks cover architecture,
tensor names, numerics and the real hub configs. Behaviour with real pretrained weights is verified on the phone by
scripts/mobilenetv3_phone.sh.
"""
import copy
import json
import os
import sys
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

import timm
from timm.models import mobilenetv3 as mnv3

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "mobilenetv3")


def make_model(arch, mult, depth, head, classes):
    """timm model of the given width / depth with a reduced head (num_features): the head modules are replaced exactly like
    timm builds them for num_features=head (1x1 conv with bias, hard-swish, linear)."""
    fn = mnv3._gen_mobilenet_v3
    variant = "mobilenetv3_%s_100" % arch
    m = fn(variant, channel_multiplier=mult, depth_multiplier=depth, pretrained=False, num_classes=classes)
    last = m.conv_head.in_channels
    m.conv_head = nn.Conv2d(last, head, 1, bias=True)
    m.classifier = nn.Linear(head, classes)
    m.num_features_head = head
    # timm's weight init for the replaced layers
    mnv3.efficientnet_init_weights(m)
    return m


def randomize(m, seed, image):
    g = torch.Generator().manual_seed(seed)
    # calibrate BN statistics with train-mode forwards (momentum 1.0: running stats = last batch stats), layer by layer
    m.train()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 1.0
            mod.weight.data = 0.7 + 0.6 * torch.rand(mod.weight.shape, generator=g)
            mod.bias.data = 0.25 * torch.randn(mod.bias.shape, generator=g)
    with torch.no_grad():
        for _ in range(3):
            m(torch.randn(8, 3, image, image, generator=g))
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.momentum = 0.1
            mod.running_mean.data = mod.running_mean.data + 0.15 * torch.randn(mod.running_mean.shape, generator=g)
            mod.running_var.data = mod.running_var.data * (0.8 + 0.4 * torch.rand(mod.running_var.shape, generator=g))
            mod.num_batches_tracked.fill_(int(torch.randint(1, 1000, (1,), generator=g)))
        elif isinstance(mod, nn.Conv2d) and mod.bias is not None:
            mod.bias.data = 0.15 * torch.randn(mod.bias.shape, generator=g)
        elif isinstance(mod, nn.Linear):
            mod.weight.data = mod.weight.data * 4.0
            mod.bias.data = 0.2 * torch.randn(mod.bias.shape, generator=g)
    m.eval()


def taps(m, x):
    """Eval-style forward returning every tap the C++ builder exposes."""
    out = {}
    x = m.bn1(m.conv_stem(x))
    out["stem"] = x
    for i, stage in enumerate(m.blocks):
        x = stage(x)
        out["stage%d" % i] = x
    out["trunk"] = x
    p = m.global_pool(x)
    out["pooled"] = p.flatten(1)
    h = m.act2(m.norm_head(m.conv_head(p)))
    out["features"] = h.flatten(1)
    out["logits"] = m.classifier(out["features"])
    return out


def grad_names(m, stages):
    """Stem, head and the whole first block of the given stages (every parameter kind of the block family is covered by
    choosing stages with ir+SE, ir without SE, ds and cn blocks)."""
    names = ["conv_stem.weight", "bn1.weight", "bn1.bias", "conv_head.weight", "conv_head.bias", "classifier.weight", "classifier.bias"]
    pn = [n for n, _ in m.named_parameters()]
    for s in stages:
        names += [n for n in pn if n.startswith("blocks.%d.0." % s)]
    return list(dict.fromkeys(names))


def f32(t):
    return t.detach().to(torch.float32).contiguous().clone()


def write_case(name, arch, mult, depth, head, classes, image, batch, seed, wdtype, train_stages, frozen_stages):
    d = os.path.join(ROOT, name)
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(seed)
    m = make_model(arch, mult, depth, head, classes)
    randomize(m, seed + 1, image)
    nparams = sum(p.numel() for p in m.parameters())
    with torch.no_grad():  # weights are stored in half precision (F16 / BF16): round them FIRST so the reference computes from exactly what the file holds
        for v in list(m.state_dict().values()):
            if v.is_floating_point():
                v.copy_(v.to(wdtype).to(torch.float32))
    sd = {k: (v.detach().clone().to(wdtype) if v.is_floating_point() else v.detach().clone()).contiguous() for k, v in m.state_dict().items()}
    save_file(sd, os.path.join(d, "model.safetensors"))
    cfg = {
        "architecture": "mobilenetv3_%s_100" % arch, "num_classes": classes, "num_features": head, "global_pool": "avg",
        "channel_multiplier": mult, "depth_multiplier": depth,
        "pretrained_cfg": {"input_size": [3, image, image], "interpolation": "bicubic", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "crop_pct": 0.875},
        "label_names": ["class_%d" % i for i in range(classes)],
        "batch": batch,
    }
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)

    g = torch.Generator().manual_seed(seed + 2)
    x = torch.randn(batch, 3, image, image, generator=g).double()
    labels = torch.randint(0, classes, (batch,), generator=g)
    exp = {"input": f32(x), "labels": labels.to(torch.float32)}

    md = copy.deepcopy(m).double()
    md.eval()
    with torch.no_grad():
        for k, v in taps(md, x).items():
            exp["eval." + k] = f32(v)

    # training mode: batch statistics, one step of running-stat update, gradients
    mt = copy.deepcopy(md)
    mt.train()
    for p in mt.parameters():
        p.grad = None
    tp = taps(mt, x)
    loss = F.cross_entropy(tp["logits"], labels)
    loss.backward()
    exp["train.logits"] = f32(tp["logits"])
    exp["train.loss"] = f32(loss.reshape(1))
    params = dict(mt.named_parameters())
    for n in grad_names(mt, train_stages):
        exp["train.grad." + n] = f32(params[n].grad)
    for bn_name, mod in mt.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            exp["train.run_mean." + bn_name] = f32(mod.running_mean)
            exp["train.run_var." + bn_name] = f32(mod.running_var)

    # frozen BN: eval-mode BatchNorm, every parameter with a gradient
    mf = copy.deepcopy(md)
    mf.eval()
    for p in mf.parameters():
        p.grad = None
    fl = F.cross_entropy(taps(mf, x)["logits"], labels)
    fl.backward()
    exp["frozen.loss"] = f32(fl.reshape(1))
    params = dict(mf.named_parameters())
    for n in grad_names(mf, frozen_stages):
        exp["frozen.grad." + n] = f32(params[n].grad)
    save_file(exp, os.path.join(d, "expected.safetensors"))
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
    print("%-14s params %8d  bytes %8d  stages %d" % (name, nparams, size, len(m.blocks)))
    return size


def realsize():
    out = {}
    for arch in ("large", "small"):
        m = timm.create_model("mobilenetv3_%s_100" % arch, pretrained=False, num_classes=1000)
        out[arch] = {k: list(v.shape) for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}
        out[arch + "_params"] = sum(p.numel() for p in m.parameters())
    json.dump(out, open(os.path.join(ROOT, "realsize.json"), "w"), separators=(",", ":"))
    print("realsize.json", os.path.getsize(os.path.join(ROOT, "realsize.json")), "bytes; params", out["large_params"], out["small_params"])


VARIANTS = [("large", 1.0, 1.0, 0), ("small", 1.0, 1.0, 0), ("large", 0.75, 1.0, 0), ("small", 0.75, 1.0, 0), ("large", 0.5, 1.0, 0), ("small", 0.5, 1.0, 0),
            ("large", 0.35, 1.0, 0), ("small", 0.35, 1.5, 100), ("large", 0.25, 1.0, 64), ("large", 0.75, 1.2, 0), ("small", 1.0, 2.0, 0), ("large", 1.3, 1.4, 0)]


def variants():
    """Names + shapes of timm models of several widths / depths (the builder must reproduce the channel arithmetic exactly)."""
    out = []
    for arch, mult, depth, head in VARIANTS:
        m = make_model(arch, mult, depth, head or (1280 if arch == "large" else 1024), 10) if head else \
            mnv3._gen_mobilenet_v3("mobilenetv3_%s_100" % arch, channel_multiplier=mult, depth_multiplier=depth, pretrained=False, num_classes=10)
        out.append({"arch": arch, "channel_multiplier": mult, "depth_multiplier": depth, "head": head or (1280 if arch == "large" else 1024), "classes": 10,
                    "tensors": {k: list(v.shape) for k, v in m.state_dict().items() if not k.endswith("num_batches_tracked")}})
    json.dump(out, open(os.path.join(ROOT, "variants.json"), "w"), separators=(",", ":"))
    print("variants.json", os.path.getsize(os.path.join(ROOT, "variants.json")), "bytes,", len(out), "variants")


def tv_settings_from_timm(m):
    """torchvision's InvertedResidualConfig list that has exactly the dimensions of a (width-reduced) timm model: torchvision defines
    absolute channel counts, so a width-scaled torchvision network is NOT the same architecture as a timm one at width < 1
    (torchvision scales the expansion sizes and the stem itself); building the config from the timm modules removes that difference
    while keeping torchvision's own classes (naming, SE rule, eps) as the reference."""
    from torchvision.models import mobilenetv3 as tvm
    cfgs = []
    for stage in m.blocks:
        for blk in stage:
            if hasattr(blk, "conv_pwl"):  # InvertedResidual
                cin, k, exp, out = blk.conv_pw.in_channels, blk.conv_dw.kernel_size[0], blk.conv_dw.in_channels, blk.conv_pwl.out_channels
                act, stride, se = blk.bn1.act, blk.conv_dw.stride[0], not isinstance(blk.se, nn.Identity)
            elif hasattr(blk, "conv_pw"):  # DepthwiseSeparable
                cin, k, exp, out = blk.conv_dw.in_channels, blk.conv_dw.kernel_size[0], blk.conv_dw.in_channels, blk.conv_pw.out_channels
                act, stride, se = blk.bn1.act, blk.conv_dw.stride[0], not isinstance(blk.se, nn.Identity)
            else:  # ConvBnAct: torchvision's lastconv
                continue
            cfgs.append(tvm.InvertedResidualConfig(cin, k, exp, out, se, "RE" if isinstance(act, nn.ReLU) else "HS", stride, 1, 1.0))
    return cfgs


def torchvision_case(name, arch, mult, head, classes, seed):
    """torchvision's mobilenet_v3 (random weights, randomised BN) with timm-equivalent dimensions and its float64 logits."""
    from torchvision.models import mobilenetv3 as tvm
    d = os.path.join(ROOT, name)
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(seed)
    ref = make_model(arch, mult, 1.0, head, classes)
    cfgs = tv_settings_from_timm(ref)
    m = tvm.MobileNetV3(cfgs, head, num_classes=classes, norm_layer=partial(nn.BatchNorm2d, eps=0.001, momentum=0.01))
    # the torchvision trunk must have the dimensions of the timm model: same conv weight shapes
    tv_shapes = [tuple(p.shape) for n, p in m.named_parameters() if p.dim() == 4 and "fc" not in n]
    timm_shapes = [tuple(p.shape) for n, p in ref.named_parameters() if p.dim() == 4 and "se." not in n and not n.startswith("conv_head")]
    assert sorted(tv_shapes) == sorted(timm_shapes), "torchvision / timm dimensions differ"
    g = torch.Generator().manual_seed(seed + 1)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.weight.data = 0.7 + 0.6 * torch.rand(mod.weight.shape, generator=g)
            mod.bias.data = 0.25 * torch.randn(mod.bias.shape, generator=g)
            mod.running_mean.data = 0.2 * torch.randn(mod.running_mean.shape, generator=g)
            mod.running_var.data = 0.6 + torch.rand(mod.running_var.shape, generator=g)
        elif isinstance(mod, nn.Conv2d) and mod.bias is not None:
            mod.bias.data = 0.15 * torch.randn(mod.bias.shape, generator=g)
        elif isinstance(mod, nn.Linear):
            mod.bias.data = 0.2 * torch.randn(mod.bias.shape, generator=g)
    with torch.no_grad():
        for v in m.state_dict().values():
            if v.is_floating_point():
                v.copy_(v.to(torch.float16).to(torch.float32))
    m.eval()
    save_file({k: (v.detach().clone().to(torch.float16) if v.is_floating_point() else v.detach().clone()).contiguous() for k, v in m.state_dict().items()}, os.path.join(d, "model.safetensors"))
    x = torch.randn(2, 3, 48, 48, generator=g)
    with torch.no_grad():
        y = m.double()(x.double())
    save_file({"input": f32(x), "logits": f32(y)}, os.path.join(d, "expected.safetensors"))
    json.dump({"arch": arch, "channel_multiplier": mult, "head": head, "classes": classes, "image": 48, "batch": 2, "eps": 0.001}, open(os.path.join(d, "config.json"), "w"))
    print("%-14s" % name, sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)), "bytes")


def synth_jpegs():
    """Six small JPEG photos (two per class: red disc / green square / blue triangle on a tinted noisy background, 200x150, 4:2:0)
    for the image classifier tests: they are mixed into the PNG training data so the pipeline decodes real JPEGs (with the reduced-size
    decode: 150 / 2 >= 54). Pillow's libjpeg writes them; the C++ decoder reads them."""
    from PIL import Image, ImageDraw
    d = os.path.join(ROOT, "jpeg")
    os.makedirs(d, exist_ok=True)
    rng = np.random.RandomState(5)
    cols = [(220, 40, 40), (40, 200, 50), (45, 60, 225)]
    names = ["disc", "square", "triangle"]
    w, h = 200, 150
    for cls in range(3):
        for k in range(2):
            tint = rng.randint(30, 90)
            bg = (tint + rng.randint(-12, 13, size=(h, w, 1)) + np.linspace(0, 20, w)[None, :, None] + np.array([10, 0, 0])[None, None, :]).clip(0, 255).astype(np.uint8)
            im = Image.fromarray(bg)
            dr = ImageDraw.Draw(im)
            sz = int(min(w, h) * (0.22 + 0.16 * rng.rand()))
            cx = int(sz + (w - 2 * sz) * rng.rand())
            cy = int(sz + (h - 2 * sz) * rng.rand())
            col = tuple(int(c + rng.randint(-25, 26)) for c in cols[cls])
            if cls == 0:
                dr.ellipse([cx - sz, cy - sz, cx + sz, cy + sz], fill=col)
            elif cls == 1:
                dr.rectangle([cx - sz, cy - sz, cx + sz, cy + sz], fill=col)
            else:
                dr.polygon([(cx, cy - sz), (cx - sz, cy + sz), (cx + sz, cy + sz)], fill=col)
            im.save(os.path.join(d, "%s_%d.jpg" % (names[cls], k)), quality=78, progressive=(k == 1))


def imagenet_labels(path):
    """data/imagenet1k_labels.txt: the 1000 ImageNet-1k class names in the order of the timm ra_in1k heads (torchvision's category list)."""
    from torchvision.models import MobileNet_V3_Large_Weights as W
    cats = W.IMAGENET1K_V1.meta["categories"]
    assert len(cats) == 1000
    with open(path, "w") as f:
        f.write("\n".join(cats) + "\n")


def main():
    os.makedirs(ROOT, exist_ok=True)
    total = 0
    synth_jpegs()
    if "--labels" in sys.argv:  # not part of the default run: the committed file only changes when the list does
        imagenet_labels(os.path.join(os.path.dirname(ROOT), "..", "..", "data", "imagenet1k_labels.txt"))
    # large: F16 weights, ir+SE (stage 2), ir without SE (1), ds (0) and cn (6) first blocks get gradients;
    # small: BF16 weights, ds+SE (0), ir+SE (2), cn (5)
    total += write_case("large_w25", "large", 0.25, 1.0, 32, 10, 48, 2, 101, torch.float16, [0, 2, 6], [0])
    total += write_case("small_w50", "small", 0.5, 1.0, 32, 7, 48, 2, 202, torch.bfloat16, [0, 2, 5], [0])
    realsize()
    variants()
    try:
        torchvision_case("tv_small", "small", 0.25, 32, 10, 77)
        torchvision_case("tv_large", "large", 0.25, 32, 10, 88)
    except ImportError as e:  # torchvision missing: the C++ test skips the cases
        print("torchvision cases skipped:", e)
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(ROOT) for f in fs)
    print("total fixture bytes:", total)
    assert total < 3 * 1024 * 1024, "fixture exceeds 3 MB"


if __name__ == "__main__":
    main()
