#!/opt/aic_ref/bin/python
"""Golden values for the convolution family: real PyTorch (float64 + autograd) on random-init tensors.

Writes tests/data/conv/golden.bin (float32, little endian, all tensors back to back) and tests/data/conv/cases.json
(name, op, attributes and for every tensor its shape and float offset). Inputs are rounded to float32 FIRST and
the reference is computed in float64 from exactly those values, so the C++ tests start from bit-identical inputs.

Every case is  loss = mean((y - t)^2)  (the engine's Mse loss) so the gradients that autograd returns are the ones
the C++ autodiff must produce. Run (needs the venv):  /opt/aic_ref/bin/python scripts/make_conv_golden.py
No pretrained weights are involved: the tensors are random, this checks architecture, layouts and numerics only.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from timm.layers import conv2d_same as timm_conv2d_same

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "conv")
rng = np.random.default_rng(20240607)
blob = []          # list of float32 arrays
offset = 0
cases = []


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def rnd(shape, scale=1.0):
    return torch.from_numpy(f32(rng.standard_normal(shape) * scale)).double()  # float32-exact values, float64 dtype


def store(t):
    """append a tensor to the blob, return its manifest entry"""
    global offset
    a = f32(t.detach().cpu().numpy())
    entry = {"shape": list(a.shape), "off": offset}
    blob.append(a.reshape(-1))
    offset += a.size
    return entry


def finish(name, op, attrs, tensors, grads):
    """tensors: dict name->tensor; grads: names whose autograd gradient is stored as 'd<name>'"""
    entry = {"name": name, "op": op, "attrs": attrs, "tensors": {k: store(v) for k, v in tensors.items()}}
    for k, g in grads.items():
        entry["tensors"]["d" + k] = store(g)
    cases.append(entry)


def run_conv2d(name, xs, ws, bias, stride=(1, 1), pad=(0, 0), dil=(1, 1), groups=1, op="conv2d"):
    x = rnd(xs).requires_grad_()
    fan = ws[1] * ws[2] * ws[3]
    w = rnd(ws, 1.0 / math.sqrt(fan)).requires_grad_()
    b = rnd((ws[0],), 0.5).requires_grad_() if bias else None
    if op == "conv2d_same":
        y = timm_conv2d_same(x, w, b, stride, (0, 0), dil, groups)
    else:
        y = F.conv2d(x, w, b, stride, pad, dil, groups)
    t = rnd(tuple(y.shape))
    loss = ((y - t) ** 2).mean()
    params = [x, w] + ([b] if bias else [])
    gr = torch.autograd.grad(loss, params)
    attrs = {"stride": list(stride), "pad": list(pad), "dil": list(dil), "groups": groups, "bias": bool(bias)}
    tens = {"x": x, "w": w, "t": t, "y": y}
    if bias:
        tens["b"] = b
    grads = {"x": gr[0], "w": gr[1]}
    if bias:
        grads["b"] = gr[2]
    finish(name, op, attrs, tens, grads)


def run_convt2d(name, xs, ws, bias, stride=(1, 1), pad=(0, 0), opad=(0, 0), dil=(1, 1), groups=1):
    x = rnd(xs).requires_grad_()
    fan = ws[1] * ws[2] * ws[3]
    w = rnd(ws, 1.0 / math.sqrt(fan)).requires_grad_()
    b = rnd((ws[1] * groups,), 0.5).requires_grad_() if bias else None
    y = F.conv_transpose2d(x, w, b, stride, pad, opad, groups, dil)
    t = rnd(tuple(y.shape))
    loss = ((y - t) ** 2).mean()
    params = [x, w] + ([b] if bias else [])
    gr = torch.autograd.grad(loss, params)
    attrs = {"stride": list(stride), "pad": list(pad), "opad": list(opad), "dil": list(dil), "groups": groups, "bias": bool(bias)}
    tens = {"x": x, "w": w, "t": t, "y": y}
    if bias:
        tens["b"] = b
    grads = {"x": gr[0], "w": gr[1]}
    if bias:
        grads["b"] = gr[2]
    finish(name, "conv_transpose2d", attrs, tens, grads)


def run_conv1d(name, xs, ws, bias, stride=1, pad=0, dil=1, groups=1):
    x = rnd(xs).requires_grad_()
    w = rnd(ws, 1.0 / math.sqrt(ws[1] * ws[2])).requires_grad_()
    b = rnd((ws[0],), 0.5).requires_grad_() if bias else None
    y = F.conv1d(x, w, b, stride, pad, dil, groups)
    t = rnd(tuple(y.shape))
    loss = ((y - t) ** 2).mean()
    params = [x, w] + ([b] if bias else [])
    gr = torch.autograd.grad(loss, params)
    attrs = {"stride": stride, "pad": pad, "dil": dil, "groups": groups, "bias": bool(bias)}
    tens = {"x": x, "w": w, "t": t, "y": y}
    if bias:
        tens["b"] = b
    grads = {"x": gr[0], "w": gr[1]}
    if bias:
        grads["b"] = gr[2]
    finish(name, "conv1d", attrs, tens, grads)


def run_convt1d(name, xs, ws, bias, stride=1, pad=0, opad=0, dil=1, groups=1):
    x = rnd(xs).requires_grad_()
    w = rnd(ws, 1.0 / math.sqrt(ws[1] * ws[2])).requires_grad_()
    b = rnd((ws[1] * groups,), 0.5).requires_grad_() if bias else None
    y = F.conv_transpose1d(x, w, b, stride, pad, opad, groups, dil)
    t = rnd(tuple(y.shape))
    loss = ((y - t) ** 2).mean()
    params = [x, w] + ([b] if bias else [])
    gr = torch.autograd.grad(loss, params)
    attrs = {"stride": stride, "pad": pad, "opad": opad, "dil": dil, "groups": groups, "bias": bool(bias)}
    tens = {"x": x, "w": w, "t": t, "y": y}
    if bias:
        tens["b"] = b
    grads = {"x": gr[0], "w": gr[1]}
    if bias:
        grads["b"] = gr[2]
    finish(name, "conv_transpose1d", attrs, tens, grads)


# ---- model-shaped cases (spatial sizes scaled down so that PoCL on a CPU stays fast) --------------------------------------
# ResNet-18
run_conv2d("resnet18_stem_7x7_s2_p3", (1, 3, 28, 28), (64, 3, 7, 7), True, stride=(2, 2), pad=(3, 3))
run_conv2d("resnet_3x3_64_64", (2, 64, 7, 7), (64, 64, 3, 3), False, pad=(1, 1))
run_conv2d("resnet_1x1_proj_64_128_s2", (2, 64, 8, 8), (128, 64, 1, 1), False, stride=(2, 2))
# MobileNetV3 / EfficientNet depthwise (groups = channels), expansion / projection pointwise
run_conv2d("mnv3_dw3x3_s1", (2, 24, 9, 9), (24, 1, 3, 3), True, pad=(1, 1), groups=24)
run_conv2d("mnv3_dw3x3_s2", (2, 24, 9, 9), (24, 1, 3, 3), True, stride=(2, 2), pad=(1, 1), groups=24)
run_conv2d("mnv3_dw5x5_s1", (2, 16, 10, 10), (16, 1, 5, 5), True, pad=(2, 2), groups=16)
run_conv2d("mnv3_dw5x5_s2", (2, 16, 10, 10), (16, 1, 5, 5), True, stride=(2, 2), pad=(2, 2), groups=16)
run_conv2d("effnet_dw5x5_c40", (1, 40, 11, 11), (40, 1, 5, 5), False, pad=(2, 2), groups=40)
run_conv2d("mnv3_expand_1x1_16_72", (2, 16, 5, 5), (72, 16, 1, 1), False)
run_conv2d("mnv3_project_1x1_72_24", (2, 72, 5, 5), (24, 72, 1, 1), True)
run_conv2d("dw_channel_multiplier2", (2, 6, 7, 7), (12, 1, 3, 3), True, pad=(1, 1), groups=6)
# ShuffleNet
run_conv2d("shufflenet_gconv1x1_g2", (2, 32, 6, 6), (64, 16, 1, 1), False, groups=2)
run_conv2d("shufflenet_gconv1x1_g4", (2, 32, 6, 6), (48, 8, 1, 1), False, groups=4)
run_conv2d("shufflenet_dw3x3_s2", (2, 48, 8, 8), (48, 1, 3, 3), False, stride=(2, 2), pad=(1, 1), groups=48)
run_conv2d("gconv3x3_g2", (2, 12, 7, 7), (18, 6, 3, 3), True, pad=(1, 1), groups=2)
# DeepLab dilation
run_conv2d("deeplab_dil2_3x3", (1, 8, 17, 17), (8, 8, 3, 3), True, pad=(2, 2), dil=(2, 2))
run_conv2d("deeplab_dil4_3x3", (1, 8, 17, 17), (8, 8, 3, 3), False, pad=(4, 4), dil=(4, 4))
# asymmetric kernels
run_conv2d("asym_1x7", (2, 6, 9, 11), (10, 6, 1, 7), True, pad=(0, 3))
run_conv2d("asym_7x1", (2, 6, 9, 11), (10, 6, 7, 1), True, pad=(3, 0))
run_conv2d("asym_stride_2x1_dil", (2, 5, 12, 10), (7, 5, 3, 2), True, stride=(2, 1), pad=(1, 0), dil=(1, 3))
# batch sizes, odd and degenerate spatial sizes, awkward channel counts
run_conv2d("batch3_3x3", (3, 5, 7, 9), (4, 5, 3, 3), True, pad=(1, 1))
run_conv2d("odd_7x9_3x3_s2", (2, 3, 7, 9), (6, 3, 3, 3), True, stride=(2, 2), pad=(1, 1))
run_conv2d("spatial_1x1_pw", (3, 8, 1, 1), (5, 8, 1, 1), True)
run_conv2d("spatial_1x1_3x3_pad1", (2, 4, 1, 1), (3, 4, 3, 3), True, pad=(1, 1))
run_conv2d("spatial_5x1_3x3", (2, 4, 5, 1), (6, 4, 3, 3), True, pad=(1, 1))
run_conv2d("cin1_gray", (2, 1, 9, 9), (8, 1, 3, 3), True, pad=(1, 1))
run_conv2d("cout1_head", (2, 7, 6, 6), (1, 7, 3, 3), True, pad=(1, 1))
run_conv2d("rgb_cin3_cout5", (2, 3, 8, 8), (5, 3, 5, 5), True, pad=(2, 2))
run_conv2d("cin5_cout5_s2", (2, 5, 9, 9), (5, 5, 3, 3), False, stride=(2, 2))
run_conv2d("big_kernel_equals_input", (2, 3, 5, 5), (4, 3, 5, 5), True)
run_conv2d("pad_larger_than_kernel", (1, 2, 4, 4), (3, 2, 3, 3), True, pad=(3, 3))
# larger-than-one-tile problem: >64 output channels and >64 pixels per image, all tile edges ragged
run_conv2d("tile_edges_3x3", (2, 20, 13, 11), (70, 20, 3, 3), True, pad=(1, 1))
# TF / timm "same" padding (timm's own conv2d_same is the reference)
run_conv2d("same_3x3_s1", (2, 6, 9, 8), (8, 6, 3, 3), True, op="conv2d_same")
run_conv2d("same_3x3_s2_even_input", (2, 6, 8, 8), (8, 6, 3, 3), True, stride=(2, 2), op="conv2d_same")
run_conv2d("same_3x3_s2_odd_input", (2, 6, 9, 7), (8, 6, 3, 3), True, stride=(2, 2), op="conv2d_same")
run_conv2d("same_5x5_s2_dw", (1, 12, 10, 10), (12, 1, 5, 5), False, stride=(2, 2), groups=12, op="conv2d_same")
run_conv2d("same_even_kernel_4x4", (1, 3, 7, 8), (4, 3, 4, 4), True, op="conv2d_same")
run_conv2d("same_dil2_3x3_s1", (1, 4, 9, 9), (4, 4, 3, 3), True, dil=(2, 2), op="conv2d_same")
# conv1d (audio front ends: Whisper stem k3 s1/s2, wav2vec k10 s5 style, keyword spotting, ECG)
run_conv1d("whisper_stem_k3_s2_p1", (2, 80, 50), (32, 80, 3), True, stride=2, pad=1)
run_conv1d("whisper_stem_k3_s1_p1", (2, 24, 31), (32, 24, 3), True, stride=1, pad=1)
run_conv1d("whisper_stem_long_L400_s2", (1, 80, 400), (32, 80, 3), True, stride=2, pad=1)  # 80 mel bins, 400 of 3000 frames
run_conv1d("wav2vec_k10_s5", (2, 1, 97), (16, 1, 10), False, stride=5)
run_conv1d("kws_dw_k5_dil2", (2, 12, 40), (12, 1, 5), True, pad=4, dil=2, groups=12)
run_conv1d("ecg_k7_g2", (3, 4, 33), (6, 2, 7), True, pad=3, groups=2)
# transposed convolutions
run_convt2d("convT_k2_s2", (2, 8, 5, 6), (8, 4, 2, 2), True, stride=(2, 2))
run_convt2d("convT_k4_s2_p1", (2, 8, 5, 6), (8, 6, 4, 4), True, stride=(2, 2), pad=(1, 1))
run_convt2d("convT_k3_s2_p1_op1", (2, 6, 5, 4), (6, 5, 3, 3), True, stride=(2, 2), pad=(1, 1), opad=(1, 1))
run_convt2d("convT_k3_s2_p1_op1_g2", (2, 6, 5, 4), (6, 3, 3, 3), False, stride=(2, 2), pad=(1, 1), opad=(1, 1), groups=2)
run_convt2d("convT_k3_s1_p1_dil2", (1, 4, 6, 6), (4, 3, 3, 3), True, pad=(2, 2), dil=(2, 2))
run_convt2d("convT_depthwise_k4_s2_p1", (2, 8, 5, 5), (8, 1, 4, 4), True, stride=(2, 2), pad=(1, 1), groups=8)
run_convt2d("convT_s3_k5_op2_asym", (1, 3, 4, 5), (3, 4, 5, 3), True, stride=(3, 2), pad=(2, 1), opad=(2, 1))
run_convt2d("convT_k1_pointwise", (2, 5, 4, 4), (5, 7, 1, 1), True)
run_convt2d("convT_op_lt_dil_not_stride", (1, 3, 4, 4), (3, 2, 3, 3), True, stride=(1, 1), dil=(2, 2), opad=(1, 1))
run_convt1d("convT1d_k4_s2_p1", (2, 8, 11), (8, 5, 4), True, stride=2, pad=1)
run_convt1d("convT1d_k3_s3_op2_g2", (2, 4, 7), (4, 3, 3), False, stride=3, opad=2, groups=2)

# ---- composite graphs --------------------------------------------------------------------------------------------------
# (a) one weight and one bias used by two convolutions: gradients must add
x = rnd((2, 4, 6, 6)).requires_grad_()
w = rnd((4, 4, 3, 3), 0.3).requires_grad_()
b = rnd((4,), 0.5).requires_grad_()
y1 = F.conv2d(x, w, b, 1, 1)
h = torch.relu(y1)
y2 = F.conv2d(h, w, b, 1, 1)
t = rnd(tuple(y2.shape))
loss = ((y2 - t) ** 2).mean()
gx, gw, gb = torch.autograd.grad(loss, [x, w, b])
finish("shared_weight_two_convs", "shared", {"pad": 1}, {"x": x, "w": w, "b": b, "t": t, "y": y2}, {"x": gx, "w": gw, "b": gb})

# (b) U-Net decoder step: transposed conv x2 upsampling, 3x3 conv, ReLU
x = rnd((1, 8, 4, 5)).requires_grad_()
w1 = rnd((8, 4, 2, 2), 0.3).requires_grad_()
b1 = rnd((4,), 0.5).requires_grad_()
w2 = rnd((6, 4, 3, 3), 0.3).requires_grad_()
b2 = rnd((6,), 0.5).requires_grad_()
u = F.conv_transpose2d(x, w1, b1, 2)
y = torch.relu(F.conv2d(u, w2, b2, 1, 1))
t = rnd(tuple(y.shape))
loss = ((y - t) ** 2).mean()
gs = torch.autograd.grad(loss, [x, w1, b1, w2, b2])
finish("unet_decoder_step", "unet", {}, {"x": x, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "t": t, "y": y},
       {"x": gs[0], "w1": gs[1], "b1": gs[2], "w2": gs[3], "b2": gs[4]})

# (c) depthwise-separable block (MobileNet): dw3x3 s2 -> pw1x1 with ReLU in between
x = rnd((2, 8, 9, 9)).requires_grad_()
wd = rnd((8, 1, 3, 3), 0.4).requires_grad_()
wp = rnd((12, 8, 1, 1), 0.4).requires_grad_()
bp = rnd((12,), 0.5).requires_grad_()
y = F.conv2d(torch.relu(F.conv2d(x, wd, None, 2, 1, 1, 8)), wp, bp)
t = rnd(tuple(y.shape))
loss = ((y - t) ** 2).mean()
gs = torch.autograd.grad(loss, [x, wd, wp, bp])
finish("separable_block", "separable", {}, {"x": x, "wd": wd, "wp": wp, "bp": bp, "t": t, "y": y},
       {"x": gs[0], "wd": gs[1], "wp": gs[2], "bp": gs[3]})

os.makedirs(OUT, exist_ok=True)
data = np.concatenate(blob).astype("<f4")
with open(os.path.join(OUT, "golden.bin"), "wb") as f:
    f.write(data.tobytes())
with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"file": "golden.bin", "floats": int(data.size), "torch": torch.__version__, "cases": cases}, f, separators=(",", ":"))
print("cases: %d  floats: %d  bytes: %d" % (len(cases), data.size, data.size * 4))
