#!/opt/aic_ref/bin/python
"""Golden values for nn/imgnets (FSRCNN, ESPCN, DnCNN, U-Net): plain torch reference modules written from the papers,
random-init, run in float64 with autograd.

There is no torch implementation of these four networks in an installed library (torchvision has no FSRCNN / ESPCN /
DnCNN / U-Net), so the modules below follow the published layer lists:
  * FSRCNN (Dong et al., ECCV 2016): Conv5x5(c->d)+PReLU, Conv1x1(d->s)+PReLU, m x [Conv3x3(s->s)+PReLU], Conv1x1(s->d)+PReLU,
    ConvTranspose9x9(d->c, stride=scale, padding=4, output_padding=scale-1). PReLU has one slope per channel (nn.PReLU(ch)),
    every conv has a bias, convs use "same" padding. State-dict names = the yjn870/FSRCNN-pytorch layout (first_part / mid_part /
    last_part), written from memory of that repository.
  * ESPCN (Shi et al., CVPR 2016): Conv5x5(c->64)+tanh, Conv3x3(64->32)+tanh, Conv3x3(32->c*r^2), PixelShuffle(r).
    Names first_part.{0,2} / last_part.0 (yjn870/ESPCN-pytorch layout).
  * DnCNN (Zhang et al., TIP 2017): Conv3x3(c->64)+ReLU, (depth-2) x [Conv3x3 + BatchNorm + ReLU], Conv3x3(64->c); the
    network outputs the NOISE, the denoised image is x - noise. Head and tail convs have biases, the convs in front of a BN
    do not. Names dncnn.<index> (SaoYan/DnCNN-PyTorch layout).
  * U-Net (Ronneberger et al., MICCAI 2015) in the layout of milesial/Pytorch-UNet: DoubleConv(conv3x3 no bias, norm, ReLU, x2),
    Down = MaxPool2 + DoubleConv, Up = bilinear (align_corners) upsample or ConvTranspose2x2 stride 2, concat([skip, up]),
    DoubleConv, OutConv = Conv1x1. `levels` downsamplings (the paper: 4), norm = BatchNorm or GroupNorm.
All weights are random (BatchNorm gamma / beta / running mean / running var are randomised too, PReLU slopes differ per
channel), so every layer matters. NO pretrained weights are used (huggingface.co is not reachable from the build machine).

Writes tests/data/imgnets/cases.json + imgnets.bin (float32 little endian, back to back) and a few torch-saved
safetensors files (state_dict incl. num_batches_tracked) for the checkpoint loader test.
Per case: config (same keys as nn::imgnet_config_to_json), x, [base], target / labels, every state_dict entry as w:<name>,
y_train / loss_train / g:<name> (training mode: BN batch statistics), rm_after:<bn> / rv_after:<bn> (running stats after that
step, momentum 0.1), y_eval (BN running statistics).
Run (needs the venv):  /opt/aic_ref/bin/python scripts/make_imgnets_fixture.py
"""
import copy
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "imgnets")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20250611)
blob = []
offset = 0
cases = []


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def rnd(shape, scale=1.0):
    return torch.from_numpy(f32(rng.standard_normal(shape) * scale)).double()


def store(t):
    global offset
    a = f32(t.detach().cpu().numpy())
    entry = {"shape": list(a.shape), "off": offset}
    blob.append(a.reshape(-1))
    offset += a.size
    return entry


# ---- reference modules -------------------------------------------------------------------------------------------------

class FSRCNN(nn.Module):
    def __init__(self, d=56, s=12, m=4, scale=2, channels=1):
        super().__init__()
        self.first_part = nn.Sequential(nn.Conv2d(channels, d, 5, padding=2), nn.PReLU(d))
        mid = [nn.Conv2d(d, s, 1), nn.PReLU(s)]
        for _ in range(m):
            mid += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        mid += [nn.Conv2d(s, d, 1), nn.PReLU(d)]
        self.mid_part = nn.Sequential(*mid)
        self.last_part = nn.ConvTranspose2d(d, channels, 9, stride=scale, padding=4, output_padding=scale - 1)

    def forward(self, x):
        return self.last_part(self.mid_part(self.first_part(x)))


class ESPCN(nn.Module):
    def __init__(self, scale=2, channels=1, f1=64, f2=32, tanh=True):
        super().__init__()
        act = (lambda: nn.Tanh()) if tanh else (lambda: nn.ReLU())
        self.first_part = nn.Sequential(nn.Conv2d(channels, f1, 5, padding=2), act(), nn.Conv2d(f1, f2, 3, padding=1), act())
        self.last_part = nn.Sequential(nn.Conv2d(f2, channels * scale ** 2, 3, padding=1), nn.PixelShuffle(scale))

    def forward(self, x):
        return self.last_part(self.first_part(x))


class DnCNN(nn.Module):
    def __init__(self, depth=17, channels=1, features=64, head_bias=True, body_bias=False, tail_bias=True):
        super().__init__()
        layers = [nn.Conv2d(channels, features, 3, padding=1, bias=head_bias), nn.ReLU(inplace=False)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(features, features, 3, padding=1, bias=body_bias), nn.BatchNorm2d(features), nn.ReLU(inplace=False)]
        layers += [nn.Conv2d(features, channels, 3, padding=1, bias=tail_bias)]
        self.dncnn = nn.Sequential(*layers)

    def forward(self, x):  # the predicted noise; the denoised image is x - forward(x)
        return self.dncnn(x)


def make_norm(kind, c, groups):
    if kind == "batch":
        return nn.BatchNorm2d(c)
    g = max(d for d in range(1, min(c, groups) + 1) if c % d == 0)
    return nn.GroupNorm(g, c)


class DoubleConv(nn.Module):
    def __init__(self, cin, cout, mid, norm, groups):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(cin, mid, 3, padding=1, bias=False), make_norm(norm, mid, groups), nn.ReLU(inplace=False),
            nn.Conv2d(mid, cout, 3, padding=1, bias=False), make_norm(norm, cout, groups), nn.ReLU(inplace=False))

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, cin, cout, norm, groups):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(cin, cout, cout, norm, groups))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, cin, cout, bilinear, norm, groups, align_corners=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=align_corners)
            self.conv = DoubleConv(cin, cout, cin // 2, norm, groups)
        else:
            self.up = nn.ConvTranspose2d(cin, cin // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(cin, cout, cout, norm, groups)

    def forward(self, x1, x2):
        return self.conv(torch.cat([x2, self.up(x1)], dim=1))


class OutConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, channels=1, classes=2, base=64, levels=4, bilinear=True, norm="batch", groups=8, align_corners=True):
        super().__init__()
        f = 2 if bilinear else 1
        ch = lambda i: base << i
        self.levels = levels
        self.inc = DoubleConv(channels, ch(0), ch(0), norm, groups)
        for i in range(1, levels + 1):
            cin = ch(i - 1)
            cout = ch(i) // f if i == levels else ch(i)
            setattr(self, f"down{i}", Down(cin, cout, norm, groups))
        for j in range(1, levels + 1):
            cin = ch(levels - j + 1)
            cout = ch(0) if j == levels else ch(levels - j) // f
            setattr(self, f"up{j}", Up(cin, cout, bilinear, norm, groups, align_corners))
        self.outc = OutConv(ch(0), classes)

    def forward(self, x):
        skips = [self.inc(x)]
        for i in range(1, self.levels + 1):
            skips.append(getattr(self, f"down{i}")(skips[-1]))
        h = skips[-1]
        for j in range(1, self.levels + 1):
            h = getattr(self, f"up{j}")(h, skips[self.levels - j])
        return self.outc(h)


# ---- randomisation ---------------------------------------------------------------------------------------------------------

def randomise(model):
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
                w = mod.weight
                fan = w.shape[1] * w.shape[2] * w.shape[3] if isinstance(mod, nn.Conv2d) else w.shape[0] * w.shape[2] * w.shape[3]
                w.copy_(rnd(tuple(w.shape), 1.0 / math.sqrt(fan)))
                if mod.bias is not None:
                    mod.bias.copy_(rnd(tuple(mod.bias.shape), 0.2))
            elif isinstance(mod, nn.PReLU):
                mod.weight.copy_(torch.from_numpy(f32(rng.uniform(0.05, 0.6, mod.weight.shape))).double())
            elif isinstance(mod, (nn.BatchNorm2d, nn.GroupNorm)):
                mod.weight.copy_(torch.from_numpy(f32(rng.uniform(0.5, 1.5, mod.weight.shape))).double())
                mod.bias.copy_(rnd(tuple(mod.bias.shape), 0.2))
                if isinstance(mod, nn.BatchNorm2d):
                    mod.running_mean.copy_(rnd(tuple(mod.running_mean.shape), 0.5))
                    mod.running_var.copy_(torch.from_numpy(f32(rng.uniform(0.5, 2.0, mod.running_var.shape))).double())


# ---- one case ----------------------------------------------------------------------------------------------------------------

def loss_of(kind, loss, result, target, delta):
    if kind == "unet":
        if loss == "ce":
            return F.cross_entropy(result, target.long(), ignore_index=255)
        return F.binary_cross_entropy_with_logits(result, target)
    if loss == "l2":
        return F.mse_loss(result, target)
    if loss == "l1":
        return F.l1_loss(result, target)
    return F.huber_loss(result, target, delta=delta)


def run_case(name, kind, cfg, model, in_shape, loss="l2", delta=1.0, base_input=False, ignore_frac=0.15):
    model = model.double()
    randomise(model)
    full = dict(net=kind, loss=loss, huber_delta=delta, base_input=base_input, batch=in_shape[0], channels=in_shape[1], height=in_shape[2], width=in_shape[3])
    full.update(cfg)
    x = rnd(in_shape)
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def forward(m, xin, base):
        out = m(xin)
        if kind == "dncnn":
            out = xin - out
        if base is not None:
            out = out + base
        return out

    base = None
    # eval mode first: uses the randomised running statistics
    ev = copy.deepcopy(model).eval()
    with torch.no_grad():
        out0 = ev(x)
        base = rnd(tuple(out0.shape), 0.5) if base_input else None
        y_eval = forward(ev, x, base)
    tr = copy.deepcopy(model).train()
    result = forward(tr, x, base)
    if kind == "unet":
        if loss == "ce":
            k = result.shape[1]
            target = torch.from_numpy(f32(rng.integers(0, k, (result.shape[0], result.shape[2], result.shape[3])))).double()
            mask = torch.from_numpy(rng.random(target.shape) < ignore_frac)
            target[mask] = 255.0
        else:
            target = torch.from_numpy(f32(rng.random(tuple(result.shape)) > 0.5)).double()
    else:
        target = rnd(tuple(result.shape))
    L = loss_of(kind, loss, result, target, delta)
    names = [n for n, p in tr.named_parameters()]
    grads = torch.autograd.grad(L, [p for _, p in tr.named_parameters()])
    entry = {"name": name, "config": full, "tensors": {}, "param_names": [k for k in sd.keys() if not k.endswith("num_batches_tracked")]}
    T = entry["tensors"]
    T["x"] = store(x)
    if base is not None:
        T["base"] = store(base)
    T["target"] = store(target)
    for k, v in sd.items():
        if k.endswith("num_batches_tracked"):
            continue
        T["w:" + k] = store(v)
    T["y_train"] = store(result)
    T["loss_train"] = store(L.reshape(1))
    T["y_eval"] = store(y_eval)
    for n, g in zip(names, grads):
        T["g:" + n] = store(g)
    for k, v in tr.state_dict().items():
        if k.endswith("running_mean"):
            T["rm_after:" + k[:-len(".running_mean")]] = store(v)
        elif k.endswith("running_var"):
            T["rv_after:" + k[:-len(".running_var")]] = store(v)
    entry["num_params"] = int(sum(p.numel() for p in model.parameters()))
    cases.append(entry)
    return model


def save_ckpt(fname, model):
    sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}  # includes num_batches_tracked (int64 -> float here)
    # keep the real dtype of num_batches_tracked: that is what torch.save of a BatchNorm model contains
    for k, v in model.state_dict().items():
        if k.endswith("num_batches_tracked"):
            sd[k] = v.detach().to(torch.int64).contiguous()
    save_file(sd, os.path.join(OUT, fname))


def png_chunk(tag, payload):
    import struct
    import zlib
    body = tag + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def raw_png(width, height, color_type, bit_depth, rows, interlace=0, palette=None):
    """A PNG written by hand (Pillow cannot write gray at 2 / 4 bits or interlaced files): `rows` are lists of samples."""
    import struct
    import zlib
    raw = bytearray()
    for r in rows:
        raw.append(0)  # filter None
        acc, nbits = 0, 0
        for v in r:
            acc = (acc << bit_depth) | v
            nbits += bit_depth
            while nbits >= 8:
                raw.append((acc >> (nbits - 8)) & 0xFF)
                nbits -= 8
        if nbits:
            raw.append((acc << (8 - nbits)) & 0xFF)
    out = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace))
    if palette is not None:
        out += png_chunk(b"PLTE", bytes(palette))
    return out + png_chunk(b"IDAT", zlib.compress(bytes(raw))) + png_chunk(b"IEND", b"")


def make_masks():
    """Segmentation masks in every flavour the loader supports (palette / gray PNGs at 1..16 bit, PGM) plus the ones it must
    refuse (RGB, interlaced): masks/*.png + masks.json {name: {width, height, index: [...], ok: bool}}."""
    from PIL import Image
    mdir = os.path.join(OUT, "masks")
    os.makedirs(mdir, exist_ok=True)
    rng = np.random.RandomState(7)
    W, H = 13, 9
    info = {}

    def ids(k, void=False):
        a = rng.randint(0, k, size=(H, W)).astype(np.uint8)
        if void:
            a[0, :3] = 255
            a[H - 1, W - 2:] = 255
        return a

    def save_p(name, a, bits):
        im = Image.fromarray(a, mode="P")
        pal = []
        for i in range(256):
            pal += [(i * 37) % 256, (i * 91 + 11) % 256, (i * 53 + 5) % 256]
        im.putpalette(pal)
        im.save(os.path.join(mdir, name), bits=bits) if bits < 8 else im.save(os.path.join(mdir, name))
        info[name] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)

    save_p("pal8.png", ids(21, True), 8)            # Pascal VOC style: ids 0..20, 255 = void border
    save_p("pal4.png", ids(16), 4)
    save_p("pal2.png", ids(4), 2)
    save_p("pal1.png", ids(2), 1)
    a = ids(6)
    Image.fromarray(a, mode="L").save(os.path.join(mdir, "gray8.png"))
    info["gray8.png"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    a = ids(2)
    Image.fromarray(a * 255, mode="L").convert("1").save(os.path.join(mdir, "gray1.png"))  # 1-bit gray: the sample is 0 / 1
    info["gray1.png"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    a = ids(4)
    open(os.path.join(mdir, "gray2.png"), "wb").write(raw_png(W, H, 0, 2, a.tolist()))
    info["gray2.png"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    a = ids(16)
    open(os.path.join(mdir, "gray4.png"), "wb").write(raw_png(W, H, 0, 4, a.tolist()))
    info["gray4.png"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    a = ids(9)
    open(os.path.join(mdir, "gray16.png"), "wb").write(raw_png(W, H, 0, 16, a.tolist()))  # 16-bit gray with every value <= 255
    info["gray16.png"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    a = ids(5)
    with open(os.path.join(mdir, "gray8.pgm"), "wb") as f:
        f.write(b"P5\n%d %d\n255\n" % (W, H) + a.tobytes())
    info["gray8.pgm"] = dict(width=W, height=H, index=a.flatten().tolist(), ok=True)
    # must be refused with a readable message
    Image.fromarray(rng.randint(0, 255, size=(H, W, 3)).astype(np.uint8), mode="RGB").save(os.path.join(mdir, "rgb.png"))
    info["rgb.png"] = dict(width=W, height=H, index=[], ok=False, why="colour")
    open(os.path.join(mdir, "interlaced.png"), "wb").write(raw_png(W, H, 0, 8, ids(5).tolist(), interlace=1))
    info["interlaced.png"] = dict(width=W, height=H, index=[], ok=False, why="interlaced")
    with open(os.path.join(mdir, "masks.json"), "w") as f:
        json.dump(info, f)
    print(f"{len(info)} mask files")


def main():
    torch.manual_seed(1)
    # --- FSRCNN
    run_case("fsrcnn_s2_small", "fsrcnn", dict(d=8, s=4, m=2, scale=2), FSRCNN(8, 4, 2, 2, 1), (2, 1, 6, 7))
    m = run_case("fsrcnn_s3_rgb", "fsrcnn", dict(d=10, s=5, m=1, scale=3), FSRCNN(10, 5, 1, 3, 3), (1, 3, 5, 6), loss="huber", delta=0.7)
    save_ckpt("fsrcnn_s3_rgb.safetensors", m)
    run_case("fsrcnn_s4_l1", "fsrcnn", dict(d=6, s=3, m=3, scale=4), FSRCNN(6, 3, 3, 4, 1), (2, 1, 5, 5), loss="l1")
    run_case("fsrcnn_s2_base_input", "fsrcnn", dict(d=8, s=4, m=1, scale=2), FSRCNN(8, 4, 1, 2, 1), (1, 1, 6, 6), base_input=True)
    run_case("fsrcnn_published_s3", "fsrcnn", dict(d=56, s=12, m=4, scale=3), FSRCNN(56, 12, 4, 3, 1), (1, 1, 8, 8))
    run_case("fsrcnn_s_published_s2", "fsrcnn", dict(d=32, s=5, m=1, scale=2), FSRCNN(32, 5, 1, 2, 1), (1, 1, 9, 7))
    # --- ESPCN
    run_case("espcn_s2_tanh", "espcn", dict(scale=2, f1=64, f2=32, tanh=True), ESPCN(2, 1, 64, 32, True), (1, 1, 7, 6))
    run_case("espcn_s3_relu_rgb", "espcn", dict(scale=3, f1=12, f2=8, tanh=False), ESPCN(3, 3, 12, 8, False), (2, 3, 5, 6))
    run_case("espcn_s4_tanh", "espcn", dict(scale=4, f1=10, f2=6, tanh=True), ESPCN(4, 1, 10, 6, True), (1, 1, 6, 5), loss="l1")
    # --- DnCNN
    m = run_case("dncnn_d5", "dncnn", dict(depth=5, features=8), DnCNN(5, 1, 8), (2, 1, 8, 9))
    save_ckpt("dncnn_d5.safetensors", m)
    run_case("dncnn_d4_rgb_bias", "dncnn", dict(depth=4, features=6, body_bias=True, head_bias=False), DnCNN(4, 3, 6, head_bias=False, body_bias=True), (1, 3, 7, 7), loss="huber", delta=0.5)
    run_case("dncnn_d17_full", "dncnn", dict(depth=17, features=8), DnCNN(17, 1, 8), (2, 1, 8, 8), loss="l1")
    # --- U-Net
    m = run_case("unet_bn_bilinear_ce", "unet", dict(unet_base=4, levels=2, classes=3, bilinear=True, norm="batch"), UNet(2, 3, 4, 2, True, "batch"), (2, 2, 8, 12), loss="ce")
    save_ckpt("unet_bn_bilinear_ce.safetensors", m)
    run_case("unet_bn_transposed", "unet", dict(unet_base=4, levels=2, classes=3, bilinear=False, norm="batch"), UNet(1, 3, 4, 2, False, "batch"), (2, 1, 8, 8), loss="ce")
    run_case("unet_gn_bilinear", "unet", dict(unet_base=8, levels=3, classes=2, bilinear=True, norm="group", gn_groups=4), UNet(3, 2, 8, 3, True, "group", 4), (1, 3, 16, 8), loss="ce")
    run_case("unet_gn_transposed_bce", "unet", dict(unet_base=4, levels=2, classes=2, bilinear=False, norm="group", gn_groups=8), UNet(1, 2, 4, 2, False, "group", 8), (2, 1, 8, 8), loss="bce")
    run_case("unet_bilinear_halfpixel", "unet", dict(unet_base=4, levels=3, classes=3, bilinear=True, align_corners=False, norm="batch"), UNet(1, 3, 4, 3, True, "batch", 8, False), (1, 1, 16, 16), loss="ce")
    run_case("unet_levels4_bn", "unet", dict(unet_base=2, levels=4, classes=3, bilinear=True, norm="batch"), UNet(1, 3, 2, 4, True, "batch"), (2, 1, 16, 16), loss="ce")
    run_case("unet_levels4_transposed", "unet", dict(unet_base=2, levels=4, classes=2, bilinear=False, norm="batch"), UNet(1, 2, 2, 4, False, "batch"), (2, 1, 16, 16), loss="ce")

    data = np.concatenate(blob)
    data.tofile(os.path.join(OUT, "imgnets.bin"))
    with open(os.path.join(OUT, "cases.json"), "w") as f:
        json.dump({"file": "imgnets.bin", "floats": int(data.size), "torch": torch.__version__, "cases": cases}, f)
    print(f"{len(cases)} cases, {data.size} floats ({data.size * 4 / 1e6:.2f} MB)")
    make_masks()


if __name__ == "__main__":
    main()
