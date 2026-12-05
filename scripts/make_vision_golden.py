#!/opt/aic_ref/bin/python
"""Golden cases of the vision family (pooling, normalisation, resampling, padding; NCHW).

Every case runs the REAL PyTorch op in float64 on float32-representable inputs and records the forward output
and the autograd gradients of  loss = mean((op(inputs) - target)^2)  (the same loss the C++ test builds with the
Mse op), so the C++ side is checked end to end: forward, loss and every gradient through the AOT autodiff.

Output (small, committed, so the C++ tests need no Python and run on the phone):
  tests/data/vision/index.json   cases: op, attrs, tensors {name: {shape, off}}, loss, errors
  tests/data/vision/vision.bin   all tensors as little-endian float32, `off` counts floats
Run:  /opt/aic_ref/bin/python scripts/make_vision_golden.py
Pretrained weights are not involved: inputs are random, this checks architecture and numerics only.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "vision")
torch.set_default_dtype(torch.float64)

blob = bytearray()
cases = []
errors = []


def put(arr):
    """Append a tensor (stored as float32) and return its index entry."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    off = len(blob) // 4
    blob.extend(a.tobytes())
    return {"shape": list(a.shape), "off": off}


def rnd(shape, seed, scale=1.0, shift=0.0):
    """Deterministic float32 normal values."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) * scale + shift).astype(np.float32)


def tt(a, grad=False):
    """float32 array -> float64 torch tensor holding exactly the same values."""
    return torch.tensor(np.asarray(a, dtype=np.float32).astype(np.float64), requires_grad=grad)


def case(name, op, attrs, inputs, fn, seed, extra=None):
    """inputs: {name: (float32 array, trainable)}; fn(dict of torch tensors) -> output tensor (float64)."""
    t = {k: tt(v[0], v[1]) for k, v in inputs.items()}
    y = fn(t)
    target = rnd(tuple(y.shape), seed + 1_000_003, 0.5)  # an independent stream: with the input's own seed the target would be 0.5 * x
    loss = ((y - tt(target)) ** 2).mean()
    loss.backward()
    tens = {k: put(v[0]) for k, v in inputs.items()}
    tens["target"] = put(target)
    tens["y"] = put(y.detach().numpy())
    for k, v in inputs.items():
        if v[1]:
            tens["g_" + k] = put(t[k].grad.numpy())
    if extra:
        for k, v in extra(t).items():
            tens[k] = put(v)
    cases.append({"name": name, "op": op, "attrs": attrs, "tensors": tens, "loss": float(loss.detach())})
    return y


def expect_error(name, op, attrs, x_shape, fn):
    """A call PyTorch rejects: the C++ builder must reject it as well (std::invalid_argument)."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - any torch error counts, the message is documentation
        errors.append({"name": name, "op": op, "attrs": attrs, "x_shape": list(x_shape), "torch_error": f"{type(e).__name__}: {str(e)[:160]}"})
        return
    sys.exit(f"torch did not raise for {name}")


# ---------------------------------------------------------------- pooling
def maxpool(name, shape, k, s, p, d, ceil, seed):
    kh, kw = k; sh, sw = s; ph, pw = p; dh, dw = d
    attrs = dict(kh=kh, kw=kw, sh=sh, sw=sw, ph=ph, pw=pw, dh=dh, dw=dw, ceil=int(ceil))
    x = rnd(shape, seed)
    case(name, "maxpool2d", attrs, {"x": (x, True)},
         lambda t: F.max_pool2d(t["x"], (kh, kw), (sh, sw), (ph, pw), (dh, dw), ceil_mode=ceil), seed)


# ResNet stem pooling (3x3, stride 2, pad 1): 112x112 as is, scaled down and odd sizes
maxpool("maxpool_resnet_112", (1, 2, 112, 112), (3, 3), (2, 2), (1, 1), (1, 1), False, 101)
maxpool("maxpool_resnet_32", (2, 4, 32, 32), (3, 3), (2, 2), (1, 1), (1, 1), False, 102)
maxpool("maxpool_resnet_odd_15x13", (2, 3, 15, 13), (3, 3), (2, 2), (1, 1), (1, 1), False, 103)
maxpool("maxpool_resnet_odd_ceil", (2, 3, 15, 13), (3, 3), (2, 2), (1, 1), (1, 1), True, 104)
maxpool("maxpool_2x2_ceil_on_7x9", (1, 2, 7, 9), (2, 2), (2, 2), (0, 0), (1, 1), True, 105)
maxpool("maxpool_2x2_ceil_off_7x9", (1, 2, 7, 9), (2, 2), (2, 2), (0, 0), (1, 1), False, 106)
maxpool("maxpool_dilated_k3_d2", (1, 2, 11, 10), (3, 3), (2, 2), (1, 1), (2, 2), False, 107)
maxpool("maxpool_dilated_ceil", (1, 2, 12, 9), (3, 2), (2, 3), (1, 1), (2, 3), True, 108)
maxpool("maxpool_rect_stride1", (2, 2, 6, 8), (2, 3), (1, 2), (1, 1), (1, 1), False, 109)
maxpool("maxpool_1x1_map", (2, 3, 1, 1), (1, 1), (1, 1), (0, 0), (1, 1), False, 110)
maxpool("maxpool_overlap_k3s1", (1, 2, 5, 5), (3, 3), (1, 1), (1, 1), (1, 1), False, 111)


def avgpool(name, shape, k, s, p, cip, ceil, seed):
    kh, kw = k; sh, sw = s; ph, pw = p
    attrs = dict(kh=kh, kw=kw, sh=sh, sw=sw, ph=ph, pw=pw, cip=int(cip), ceil=int(ceil))
    x = rnd(shape, seed)
    case(name, "avgpool2d", attrs, {"x": (x, True)},
         lambda t: F.avg_pool2d(t["x"], (kh, kw), (sh, sw), (ph, pw), ceil_mode=ceil, count_include_pad=cip), seed)


avgpool("avgpool_k2s2", (2, 3, 8, 8), (2, 2), (2, 2), (0, 0), True, False, 201)
avgpool("avgpool_k3s2p1_cip", (2, 3, 9, 10), (3, 3), (2, 2), (1, 1), True, False, 202)
avgpool("avgpool_k3s2p1_nocip", (2, 3, 9, 10), (3, 3), (2, 2), (1, 1), False, False, 203)
avgpool("avgpool_k3s2p1_ceil_cip", (1, 2, 6, 7), (3, 3), (2, 2), (1, 1), True, True, 204)
avgpool("avgpool_k3s2p1_ceil_nocip", (1, 2, 6, 7), (3, 3), (2, 2), (1, 1), False, True, 205)
avgpool("avgpool_k2s2_ceil_odd", (2, 2, 7, 9), (2, 2), (2, 2), (0, 0), True, True, 206)
avgpool("avgpool_k3s1p1", (1, 3, 5, 6), (3, 3), (1, 1), (1, 1), True, False, 207)
avgpool("avgpool_k3s1p1_nocip", (1, 3, 5, 6), (3, 3), (1, 1), (1, 1), False, False, 208)
avgpool("avgpool_rect_k2x3", (2, 2, 7, 8), (2, 3), (1, 2), (1, 1), True, False, 209)
avgpool("avgpool_k2s2_1x1_map", (2, 3, 1, 1), (1, 1), (1, 1), (0, 0), True, False, 210)


def adaptive(name, shape, out, seed):
    x = rnd(shape, seed)
    case(name, "adaptive_avg_pool2d", dict(oh=out[0], ow=out[1]), {"x": (x, True)},
         lambda t: F.adaptive_avg_pool2d(t["x"], out), seed)


adaptive("global_pool_7x7", (2, 5, 7, 7), (1, 1), 301)
adaptive("global_pool_1x1_map", (3, 4, 1, 1), (1, 1), 302)
adaptive("adaptive_1x1_7x9", (2, 3, 7, 9), (1, 1), 303)
adaptive("adaptive_2x2_7x9", (2, 3, 7, 9), (2, 2), 304)
adaptive("adaptive_3x5_7x9", (2, 3, 7, 9), (3, 5), 305)
adaptive("adaptive_up_5x7_from_3x2", (1, 2, 3, 2), (5, 7), 306)
adaptive("adaptive_identity", (1, 2, 4, 5), (4, 5), 307)
adaptive("global_pool_big_30x31", (1, 3, 30, 31), (1, 1), 308)  # large bins: the workgroup-reduction kernel

# 1-D helpers (reshape to [N,C,1,L])
x1 = rnd((2, 3, 17), 351)
case("maxpool1d_k3s2p1", "maxpool1d", dict(k=3, s=2, p=1, d=1, ceil=0), {"x": (x1, True)},
     lambda t: F.max_pool1d(t["x"], 3, 2, 1, 1, ceil_mode=False), 351)
case("maxpool1d_k2s2_ceil", "maxpool1d", dict(k=2, s=2, p=0, d=1, ceil=1), {"x": (x1, True)},
     lambda t: F.max_pool1d(t["x"], 2, 2, 0, 1, ceil_mode=True), 352)
case("avgpool1d_k3s2p1_nocip", "avgpool1d", dict(k=3, s=2, p=1, cip=0, ceil=0), {"x": (x1, True)},
     lambda t: F.avg_pool1d(t["x"], 3, 2, 1, ceil_mode=False, count_include_pad=False), 353)
case("adaptive1d_5_from_17", "adaptive_avg_pool1d", dict(ol=5), {"x": (x1, True)},
     lambda t: F.adaptive_avg_pool1d(t["x"], 5), 354)

# ---------------------------------------------------------------- batch norm
def bn_frozen(name, shape, eps, seed, mixed=False):
    N, C, H, W = shape
    x = rnd(shape, seed)
    if mixed:  # per-channel scales over four decades and large offsets
        sc = (10.0 ** np.random.default_rng(seed + 1).uniform(-2, 2, C)).astype(np.float32)
        x = (x * sc[None, :, None, None] + np.random.default_rng(seed + 2).uniform(-50, 50, C).astype(np.float32)[None, :, None, None]).astype(np.float32)
    gamma = rnd((C,), seed + 3, 0.5, 1.0)
    beta = rnd((C,), seed + 4, 0.5)
    mean = rnd((C,), seed + 5, 1.0)
    var = np.abs(rnd((C,), seed + 6, 1.0)) + 0.1
    case(name, "batchnorm2d", dict(eps=eps), {"x": (x, True), "gamma": (gamma, True), "beta": (beta, True), "mean": (mean, False), "var": (var, False)},
         lambda t: F.batch_norm(t["x"], t["mean"], t["var"], t["gamma"], t["beta"], training=False, eps=eps), seed)


bn_frozen("bn_frozen_c1", (2, 1, 5, 6), 1e-5, 401)
bn_frozen("bn_frozen_c96_eps1e-3", (2, 96, 4, 5), 1e-3, 402)
bn_frozen("bn_frozen_batch1", (1, 8, 5, 5), 1e-5, 403)
bn_frozen("bn_frozen_1x1_map", (1, 6, 1, 1), 1e-5, 404)
bn_frozen("bn_frozen_mixed", (2, 8, 4, 4), 1e-5, 405, mixed=True)


def bn_train(name, shape, eps, seed, mixed=False, momentum=0.1):
    N, C, H, W = shape
    x = rnd(shape, seed)
    if mixed:
        sc = (10.0 ** np.random.default_rng(seed + 1).uniform(-2, 2, C)).astype(np.float32)
        x = (x * sc[None, :, None, None] + np.random.default_rng(seed + 2).uniform(-50, 50, C).astype(np.float32)[None, :, None, None]).astype(np.float32)
    gamma = rnd((C,), seed + 3, 0.5, 1.0)
    beta = rnd((C,), seed + 4, 0.5)
    rm = rnd((C,), seed + 5, 1.0)
    rv = np.abs(rnd((C,), seed + 6, 1.0)) + 0.1

    def extra(t):
        xd = t["x"].detach()
        mean = xd.mean(dim=(0, 2, 3))
        var_u = xd.var(dim=(0, 2, 3), unbiased=True)
        # the running update PyTorch performs (momentum 0.1) on the given initial statistics
        rm_t, rv_t = tt(rm), tt(rv)
        F.batch_norm(xd, rm_t, rv_t, None, None, training=True, momentum=momentum, eps=eps)
        return {"stats": np.concatenate([mean.numpy(), var_u.numpy()]).reshape(2, C), "running_mean0": rm, "running_var0": rv,
                "running_mean1": rm_t.numpy(), "running_var1": rv_t.numpy()}

    case(name, "batchnorm2d_train", dict(eps=eps, momentum=momentum), {"x": (x, True), "gamma": (gamma, True), "beta": (beta, True)},
         lambda t: F.batch_norm(t["x"], None, None, t["gamma"], t["beta"], training=True, eps=eps), seed, extra)


bn_train("bn_train_c1", (3, 1, 4, 5), 1e-5, 411)
bn_train("bn_train_c96_eps1e-3", (3, 96, 3, 4), 1e-3, 412)
bn_train("bn_train_batch1", (1, 6, 4, 4), 1e-5, 413)
bn_train("bn_train_n2_1x1", (2, 5, 1, 1), 1e-5, 414)
bn_train("bn_train_mixed", (4, 6, 3, 3), 1e-5, 415, mixed=True)
bn_train("bn_train_odd", (5, 7, 3, 5), 1e-5, 416)

# train mode with a single value per channel: PyTorch raises ValueError, so does the builder
expect_error("bn_train_batch1_1x1", "batchnorm2d_train", dict(eps=1e-5), (1, 4, 1, 1),
             lambda: F.batch_norm(tt(rnd((1, 4, 1, 1), 1)), None, None, None, None, training=True))


# ---------------------------------------------------------------- group norm
def gn(name, shape, groups, eps, seed, mixed=False):
    N, C, H, W = shape
    x = rnd(shape, seed)
    if mixed:
        sc = (10.0 ** np.random.default_rng(seed + 1).uniform(-2, 2, C)).astype(np.float32)
        x = (x * sc[None, :, None, None] + np.random.default_rng(seed + 2).uniform(-50, 50, C).astype(np.float32)[None, :, None, None]).astype(np.float32)
    gamma = rnd((C,), seed + 3, 0.5, 1.0)
    beta = rnd((C,), seed + 4, 0.5)
    case(name, "groupnorm", dict(groups=groups, eps=eps), {"x": (x, True), "gamma": (gamma, True), "beta": (beta, True)},
         lambda t: F.group_norm(t["x"], groups, t["gamma"], t["beta"], eps), seed)


gn("gn_g1_c64", (2, 64, 3, 4), 1, 1e-5, 501)
gn("gn_g2_c64", (2, 64, 3, 4), 2, 1e-5, 502)
gn("gn_g32_c64", (2, 64, 3, 4), 32, 1e-5, 503)
gn("gn_instance_c6", (2, 6, 4, 5), 6, 1e-5, 504)
gn("gn_g1_eps1e-3", (3, 4, 5, 2), 1, 1e-3, 505)
gn("gn_hw1", (2, 8, 1, 1), 2, 1e-5, 506)
gn("gn_mixed_g2", (2, 8, 4, 4), 2, 1e-5, 507, mixed=True)
gn("gn_mixed_g4_c8", (2, 8, 3, 3), 4, 1e-5, 508, mixed=True)
gn("gn_big_group", (1, 8, 9, 9), 1, 1e-5, 509)  # > 128 values per group: several strides of the reduction

# ---------------------------------------------------------------- resampling
def bilinear(name, shape, size, ac, seed, scale=None):
    x = rnd(shape, seed)
    if scale is None:
        case(name, "upsample_bilinear2d", dict(oh=size[0], ow=size[1], ac=int(ac)), {"x": (x, True)},
             lambda t: F.interpolate(t["x"], size=size, mode="bilinear", align_corners=ac), seed)
    else:
        y = case(name, "upsample_bilinear2d_scale", dict(sh=scale[0], sw=scale[1], ac=int(ac)), {"x": (x, True)},
                 lambda t: F.interpolate(t["x"], scale_factor=scale, mode="bilinear", align_corners=ac), seed)
        cases[-1]["attrs"]["oh"], cases[-1]["attrs"]["ow"] = int(y.shape[2]), int(y.shape[3])


for ac in (False, True):
    tag = "ac" if ac else "noac"
    bilinear(f"bilinear_2x_odd_{tag}", (2, 3, 5, 7), (10, 14), ac, 601 + ac)
    bilinear(f"bilinear_4x_odd_{tag}", (1, 2, 3, 5), (12, 20), ac, 603 + ac)
    bilinear(f"bilinear_down_{tag}", (1, 2, 9, 11), (4, 5), ac, 605 + ac)
    bilinear(f"bilinear_noninteger_{tag}", (1, 2, 5, 6), (8, 9), ac, 607 + ac)
    bilinear(f"bilinear_to_1x1_{tag}", (1, 2, 4, 5), (1, 1), ac, 609 + ac)
    bilinear(f"bilinear_identity_{tag}", (1, 2, 4, 5), (4, 5), ac, 611 + ac)
    bilinear(f"bilinear_1x1_source_{tag}", (2, 2, 1, 1), (3, 4), ac, 613 + ac)
bilinear("bilinear_scalefactor_1.5_noac", (1, 2, 5, 5), None, False, 615, scale=(1.5, 1.5))
bilinear("bilinear_scalefactor_2.3x1.7_noac", (1, 2, 4, 6), None, False, 616, scale=(2.3, 1.7))
bilinear("bilinear_scalefactor_1.5_ac", (1, 2, 5, 5), None, True, 617, scale=(1.5, 1.5))


def nearest(name, shape, seed, size=None, scale=None):
    x = rnd(shape, seed)
    if size is not None:
        fn = lambda t: F.interpolate(t["x"], size=size, mode="nearest")  # noqa: E731
        attrs = dict(oh=size[0], ow=size[1])
        op = "upsample_nearest2d"
    else:
        fn = lambda t: F.interpolate(t["x"], scale_factor=scale, mode="nearest")  # noqa: E731
        attrs = dict(sh=scale[0], sw=scale[1])
        op = "upsample_nearest2d_scale"
    # float32 and float64 must pick the same source pixels (a floor() on a boundary would make the golden
    # depend on the precision); choose other sizes if this ever fires
    t32 = torch.tensor(x)
    y32 = (F.interpolate(t32, size=size, mode="nearest") if size is not None else F.interpolate(t32, scale_factor=scale, mode="nearest")).double()
    y64 = fn({"x": tt(x)})
    assert torch.equal(y32, y64), f"{name}: float32 and float64 nearest differ"
    y = case(name, op, attrs, {"x": (x, True)}, fn, seed)
    if size is None:
        cases[-1]["attrs"]["oh"], cases[-1]["attrs"]["ow"] = int(y.shape[2]), int(y.shape[3])


nearest("nearest_2x", (2, 3, 4, 5), 701, size=(8, 10))
nearest("nearest_size_8x9_from_5x6", (1, 2, 5, 6), 702, size=(8, 9))
nearest("nearest_down_3x4_from_8x9", (1, 2, 8, 9), 703, size=(3, 4))
nearest("nearest_scale_1.5", (1, 2, 5, 6), 704, scale=(1.5, 1.5))
nearest("nearest_scale_2.5x1.3", (1, 2, 4, 7), 705, scale=(2.5, 1.3))
nearest("nearest_scale_0.6", (1, 2, 9, 10), 706, scale=(0.6, 0.6))
nearest("nearest_1x1_to_4x4", (2, 3, 1, 1), 707, size=(4, 4))
nearest("nearest_size_7x9_from_5x6", (1, 2, 5, 6), 708, size=(7, 9))  # the size ratio differs from scale_factor 1.5

x1 = rnd((2, 3, 6), 751)
case("nearest1d_9", "upsample_nearest1d", dict(ol=9), {"x": (x1, True)}, lambda t: F.interpolate(t["x"], size=9, mode="nearest"), 751)
case("linear1d_11_ac", "upsample_linear1d", dict(ol=11, ac=1), {"x": (x1, True)},
     lambda t: F.interpolate(t["x"], size=11, mode="linear", align_corners=True), 752)
case("linear1d_11_noac", "upsample_linear1d", dict(ol=11, ac=0), {"x": (x1, True)},
     lambda t: F.interpolate(t["x"], size=11, mode="linear", align_corners=False), 753)

# pixel shuffle / unshuffle
case("pixel_shuffle_r2", "pixel_shuffle", dict(r=2), {"x": (rnd((2, 12, 3, 4), 801), True)}, lambda t: F.pixel_shuffle(t["x"], 2), 801)
case("pixel_shuffle_r3", "pixel_shuffle", dict(r=3), {"x": (rnd((1, 18, 2, 3), 802), True)}, lambda t: F.pixel_shuffle(t["x"], 3), 802)
case("pixel_shuffle_r1", "pixel_shuffle", dict(r=1), {"x": (rnd((1, 3, 2, 3), 803), True)}, lambda t: F.pixel_shuffle(t["x"], 1), 803)
case("pixel_shuffle_super_res_r4", "pixel_shuffle", dict(r=4), {"x": (rnd((1, 16, 3, 3), 804), True)}, lambda t: F.pixel_shuffle(t["x"], 4), 804)
case("pixel_unshuffle_r2", "pixel_unshuffle", dict(r=2), {"x": (rnd((2, 3, 6, 8), 805), True)}, lambda t: F.pixel_unshuffle(t["x"], 2), 805)
case("pixel_unshuffle_r3", "pixel_unshuffle", dict(r=3), {"x": (rnd((1, 2, 6, 9), 806), True)}, lambda t: F.pixel_unshuffle(t["x"], 3), 806)
expect_error("pixel_shuffle_bad_channels", "pixel_shuffle", dict(r=2), (1, 6, 2, 2), lambda: F.pixel_shuffle(tt(rnd((1, 6, 2, 2), 1)), 2))
expect_error("pixel_unshuffle_bad_size", "pixel_unshuffle", dict(r=2), (1, 2, 5, 4), lambda: F.pixel_unshuffle(tt(rnd((1, 2, 5, 4), 1)), 2))

# padding
def pad(name, shape, pads, mode, seed, value=0.0):
    l, r, t_, b = pads
    x = rnd(shape, seed)
    kw = {"value": value} if mode == "constant" else {}
    case(name, "pad2d", dict(l=l, r=r, t=t_, b=b, mode=mode, value=value), {"x": (x, True)},
         lambda t: F.pad(t["x"], (l, r, t_, b), mode=mode, **kw), seed)


for p in (1, 2, 3):
    pad(f"pad_reflect_{p}", (2, 3, 5, 6), (p, p, p, p), "reflect", 900 + p)
pad("pad_reflect_asym", (2, 3, 5, 6), (2, 3, 1, 2), "reflect", 904)
pad("pad_reflect_max_3_on_4x4", (1, 2, 4, 4), (3, 3, 3, 3), "reflect", 905)
pad("pad_reflect_one_sided", (1, 2, 4, 5), (0, 3, 2, 0), "reflect", 906)
pad("pad_replicate_1", (2, 3, 5, 6), (1, 1, 1, 1), "replicate", 907)
pad("pad_replicate_asym", (2, 3, 4, 5), (1, 2, 3, 0), "replicate", 908)
pad("pad_replicate_big_on_3x3", (1, 2, 3, 3), (5, 5, 4, 6), "replicate", 909)
pad("pad_replicate_1x1", (1, 2, 1, 1), (2, 2, 2, 2), "replicate", 910)
pad("pad_constant_value", (2, 2, 4, 5), (1, 2, 3, 1), "constant", 911, value=0.5)
pad("pad_constant_negative", (1, 2, 6, 7), (-1, 2, 1, -2), "constant", 912, value=-0.25)
pad("pad_constant_zero", (1, 3, 3, 3), (2, 0, 0, 2), "constant", 913)
x1 = rnd((2, 3, 6), 951)
case("pad1d_reflect", "pad1d", dict(l=2, r=3, mode="reflect", value=0.0), {"x": (x1, True)}, lambda t: F.pad(t["x"], (2, 3), mode="reflect"), 951)
expect_error("pad_reflect_too_big", "pad2d", dict(l=4, r=0, t=0, b=0, mode="reflect", value=0.0), (1, 1, 4, 4),
             lambda: F.pad(tt(rnd((1, 1, 4, 4), 1)), (4, 0, 0, 0), mode="reflect"))

# invalid pooling / norm calls
expect_error("maxpool_pad_too_big", "maxpool2d", dict(kh=2, kw=2, sh=1, sw=1, ph=2, pw=2, dh=1, dw=1, ceil=0), (1, 1, 5, 5),
             lambda: F.max_pool2d(tt(rnd((1, 1, 5, 5), 1)), 2, 1, 2))
expect_error("maxpool_kernel_too_big", "maxpool2d", dict(kh=7, kw=7, sh=1, sw=1, ph=0, pw=0, dh=1, dw=1, ceil=0), (1, 1, 5, 5),
             lambda: F.max_pool2d(tt(rnd((1, 1, 5, 5), 1)), 7, 1, 0))
expect_error("avgpool_pad_too_big", "avgpool2d", dict(kh=2, kw=2, sh=1, sw=1, ph=2, pw=2, cip=1, ceil=0), (1, 1, 5, 5),
             lambda: F.avg_pool2d(tt(rnd((1, 1, 5, 5), 1)), 2, 1, 2))
expect_error("groupnorm_bad_groups", "groupnorm", dict(groups=3, eps=1e-5), (1, 4, 2, 2),
             lambda: F.group_norm(tt(rnd((1, 4, 2, 2), 1)), 3))

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "vision.bin"), "wb") as f:
    f.write(blob)
with open(os.path.join(OUT, "index.json"), "w") as f:
    json.dump({"version": 1, "torch": torch.__version__, "cases": cases, "errors": errors}, f, separators=(",", ":"))
print(f"{len(cases)} cases, {len(errors)} error cases, {len(blob)} bytes of tensors (torch {torch.__version__})")
