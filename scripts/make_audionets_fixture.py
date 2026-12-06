#!/opt/aic_ref/bin/python
"""Torch references and golden values for nn/audionets (MatchboxNet, ECAPA-TDNN, PANNs CNN6 / MobileNetV1).

NeMo, SpeechBrain and the PANNs repository are NOT installed in the reference environment, so the three architectures
are re-implemented here in plain torch from the published code, with the SAME module names (hence the same state-dict
keys) as the originals. What was mirrored, from memory of the sources:

  MatchboxNet  nemo.collections.asr.modules.ConvASREncoder / ConvASRDecoderClassification with
               parts.submodules.jasper.JasperBlock: mconv = [depthwise MaskedConv1d(.conv), pointwise MaskedConv1d, BatchNorm1d
               (eps 1e-3, momentum 0.1)] per sub-block, [ReLU, Dropout] between sub-blocks, residual = res.0.0 (1x1 conv) +
               res.0.1 (BN), mout = [ReLU, Dropout]; decoder = AdaptiveAvgPool1d(1) + Linear (decoder_layers.0).
               Dropout is omitted (p = 0). Zero "same" padding. Stride on the first sub-block only (== NeMo for repeat 1).
  ECAPA-TDNN   speechbrain.lobes.models.ECAPA_TDNN: TDNNBlock (Conv1d reflect-"same" + bias -> ReLU -> BatchNorm1d), Res2NetBlock,
               SEBlock, SERes2NetBlock, AttentiveStatisticsPooling(global_context=True, eps 1e-12), asp_bn, fc (1x1 Conv1d).
               speechbrain.nnet.CNN.Conv1d / normalization.BatchNorm1d wrap nn.Conv1d / nn.BatchNorm1d as `.conv` / `.norm`.
               lengths = None (all frames valid).
  PANNs        qiuqiangkong/audioset_tagging_cnn pytorch/models.py: Cnn6 (ConvBlock5x5), MobileNetV1 (conv_bn / conv_dw with
               AvgPool2d(stride) after the convolution), bn0 over mel bins, mean over mel, max + mean over time, fc1, fc_audioset.
               Dropout omitted. The sigmoid is folded into BCE-with-logits.
Everything runs in float64 (weights are the float32 values that go into the fixture), so the C++ float32 results are
compared against an exact reference. Output: tests/data/audionets/index.json + audionets.bin.
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "audionets")


# ---------------------------------------------------------------------------------------------------------- MatchboxNet
class MaskedConv1d(nn.Module):
    def __init__(self, cin, cout, k, stride, dil, groups):
        super().__init__()
        self.pad = dil * (k - 1) // 2
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, padding=self.pad, dilation=dil, groups=groups, bias=False)

    def forward(self, x):
        return self.conv(x)


class JasperBlock(nn.Module):
    def __init__(self, cin, planes, repeat, k, stride, dil, residual, separable, eps=1e-3):
        super().__init__()

        def conv_bn(i, o, s):
            if separable:
                layers = [MaskedConv1d(i, i, k, s, dil, i), MaskedConv1d(i, o, 1, 1, 1, 1)]
            else:
                layers = [MaskedConv1d(i, o, k, s, dil, 1)]
            layers.append(nn.BatchNorm1d(o, eps=eps, momentum=0.1))
            return layers

        self.mconv = nn.ModuleList()
        loop = cin
        for r in range(repeat - 1):
            self.mconv.extend(conv_bn(loop, planes, stride if r == 0 else 1))
            self.mconv.extend([nn.ReLU(), nn.Dropout(0.0)])
            loop = planes
        self.mconv.extend(conv_bn(loop, planes, stride if repeat == 1 else 1))
        self.res = nn.ModuleList([nn.ModuleList([MaskedConv1d(cin, planes, 1, 1, 1, 1), nn.BatchNorm1d(planes, eps=eps, momentum=0.1)])]) if residual else None
        self.mout = nn.Sequential(nn.ReLU(), nn.Dropout(0.0))

    def forward(self, x):
        out = x
        for l in self.mconv:
            out = l(out)
        if self.res is not None:
            r = x
            for l in self.res[0]:
                r = l(r)
            out = out + r
        return self.mout(out)


class ConvASREncoder(nn.Module):
    def __init__(self, feat_in, blocks, eps=1e-3):
        super().__init__()
        enc = []
        cin = feat_in
        for b in blocks:
            enc.append(JasperBlock(cin, b["filters"], b["repeat"], b["kernel"], b["stride"], b["dilation"], b["residual"], b["separable"], eps))
            cin = b["filters"]
        self.encoder = nn.Sequential(*enc)

    def forward(self, x):
        return self.encoder(x)


class ConvASRDecoderClassification(nn.Module):
    def __init__(self, feat, classes):
        super().__init__()
        self.decoder_layers = nn.Sequential(nn.Linear(feat, classes, bias=True))

    def forward(self, x):
        return self.decoder_layers(x)


class MatchboxNet(nn.Module):
    def __init__(self, feat_in, blocks, classes):
        super().__init__()
        self.encoder = ConvASREncoder(feat_in, blocks)
        self.decoder = ConvASRDecoderClassification(blocks[-1]["filters"], classes)

    def forward(self, x):
        h = self.encoder(x).mean(dim=2)  # AdaptiveAvgPool1d(1) + squeeze
        return self.decoder(h), h


# -------------------------------------------------------------------------------------------------------------- ECAPA
class SBConv1d(nn.Module):
    def __init__(self, cin, cout, k, dilation=1, groups=1):
        super().__init__()
        self.k, self.d = k, dilation
        self.conv = nn.Conv1d(cin, cout, k, dilation=dilation, groups=groups, bias=True)

    def forward(self, x):
        p = self.d * (self.k - 1) // 2
        if p > 0:
            x = F.pad(x, (p, p), mode="reflect")
        return self.conv(x)


class SBBatchNorm1d(nn.Module):
    def __init__(self, c, eps=1e-5):
        super().__init__()
        self.norm = nn.BatchNorm1d(c, eps=eps, momentum=0.1)

    def forward(self, x):
        return self.norm(x)


class TDNNBlock(nn.Module):
    def __init__(self, cin, cout, k, dilation, eps):
        super().__init__()
        self.conv = SBConv1d(cin, cout, k, dilation)
        self.activation = nn.ReLU()
        self.norm = SBBatchNorm1d(cout, eps)

    def forward(self, x):
        return self.norm(self.activation(self.conv(x)))


class Res2NetBlock(nn.Module):
    def __init__(self, cin, cout, scale, k, dilation, eps):
        super().__init__()
        self.blocks = nn.ModuleList([TDNNBlock(cin // scale, cout // scale, k, dilation, eps) for _ in range(scale - 1)])
        self.scale = scale

    def forward(self, x):
        y = []
        for i, x_i in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                y_i = x_i
            elif i == 1:
                y_i = self.blocks[i - 1](x_i)
            else:
                y_i = self.blocks[i - 1](x_i + y_i)
            y.append(y_i)
        return torch.cat(y, dim=1)


class SEBlock(nn.Module):
    def __init__(self, cin, se, cout):
        super().__init__()
        self.conv1 = SBConv1d(cin, se, 1)
        self.conv2 = SBConv1d(se, cout, 1)

    def forward(self, x):
        s = x.mean(dim=2, keepdim=True)
        s = torch.relu(self.conv1(s))
        s = torch.sigmoid(self.conv2(s))
        return s * x


class SERes2NetBlock(nn.Module):
    def __init__(self, cin, cout, scale, se, k, dilation, eps):
        super().__init__()
        self.tdnn1 = TDNNBlock(cin, cout, 1, 1, eps)
        self.res2net_block = Res2NetBlock(cout, cout, scale, k, dilation, eps)
        self.tdnn2 = TDNNBlock(cout, cout, 1, 1, eps)
        self.se_block = SEBlock(cout, se, cout)
        self.shortcut = SBConv1d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        residual = x if self.shortcut is None else self.shortcut(x)
        x = self.tdnn1(x)
        x = self.res2net_block(x)
        x = self.tdnn2(x)
        x = self.se_block(x)
        return x + residual


class AttentiveStatisticsPooling(nn.Module):
    def __init__(self, channels, attention_channels, global_context, eps_bn):
        super().__init__()
        self.eps = 1e-12
        self.global_context = global_context
        self.tdnn = TDNNBlock(channels * 3 if global_context else channels, attention_channels, 1, 1, eps_bn)
        self.tanh = nn.Tanh()
        self.conv = SBConv1d(attention_channels, channels, 1)

    def forward(self, x):
        L = x.shape[-1]

        def _compute_statistics(x, m, dim=2, eps=self.eps):
            mean = (m * x).sum(dim)
            std = torch.sqrt((m * (x - mean.unsqueeze(dim)).pow(2)).sum(dim).clamp(eps))
            return mean, std

        mask = torch.ones(x.shape[0], 1, L)
        if self.global_context:
            total = mask.sum(dim=2, keepdim=True)
            mean, std = _compute_statistics(x, mask / total)
            mean = mean.unsqueeze(2).repeat(1, 1, L)
            std = std.unsqueeze(2).repeat(1, 1, L)
            attn = torch.cat([x, mean, std], dim=1)
        else:
            attn = x
        attn = self.conv(self.tanh(self.tdnn(attn)))
        attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=2)
        mean, std = _compute_statistics(x, attn)
        return torch.cat((mean, std), dim=1).unsqueeze(2)


class ECAPA_TDNN(nn.Module):
    def __init__(self, input_size, lin_neurons, channels, kernel_sizes, dilations, attention_channels, res2net_scale, se_channels,
                 global_context, final_bn, classes, cosine_head, cosine_scale, eps=1e-5):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.blocks.append(TDNNBlock(input_size, channels[0], kernel_sizes[0], dilations[0], eps))
        for i in range(1, len(channels) - 1):
            self.blocks.append(SERes2NetBlock(channels[i - 1], channels[i], res2net_scale, se_channels, kernel_sizes[i], dilations[i], eps))
        self.mfa = TDNNBlock(sum(channels[1:-1]), channels[-1], kernel_sizes[-1], dilations[-1], eps)
        self.asp = AttentiveStatisticsPooling(channels[-1], attention_channels, global_context, eps)
        self.asp_bn = SBBatchNorm1d(channels[-1] * 2, eps)
        self.fc = SBConv1d(channels[-1] * 2, lin_neurons, 1)
        self.fc_bn = SBBatchNorm1d(lin_neurons, eps) if final_bn else None
        self.cosine_head, self.cosine_scale = cosine_head, cosine_scale
        if classes > 0:
            if cosine_head:
                self.classifier = nn.Module()
                self.classifier.weight = nn.Parameter(torch.zeros(classes, lin_neurons))
            else:
                self.classifier = nn.Linear(lin_neurons, classes)
        else:
            self.classifier = None

    def forward(self, x):
        xl = []
        for layer in self.blocks:
            x = layer(x)
            xl.append(x)
        x = torch.cat(xl[1:], dim=1)
        x = self.mfa(x)
        x = self.asp(x)
        x = self.asp_bn(x)
        x = self.fc(x)
        if self.fc_bn is not None:
            x = self.fc_bn(x)
        emb = x.squeeze(2)
        if self.classifier is None:
            return None, emb
        if self.cosine_head:
            return self.cosine_scale * F.linear(F.normalize(emb, dim=1), F.normalize(self.classifier.weight, dim=1)), emb
        return self.classifier(emb), emb


# --------------------------------------------------------------------------------------------------------------- PANNs
class ConvBlock5x5(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, kernel_size=(5, 5), stride=(1, 1), padding=(2, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = F.relu_(self.bn1(self.conv1(x)))
        return F.avg_pool2d(x, kernel_size=(2, 2))


def pann_head(x, fc1, fc_audioset):
    x = torch.mean(x, dim=3)
    x1, _ = torch.max(x, dim=2)
    x2 = torch.mean(x, dim=2)
    x = x1 + x2
    emb = F.relu_(fc1(x))
    return fc_audioset(emb), emb


class Cnn6(nn.Module):
    def __init__(self, mels, widths, fc_dim, classes):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(mels)
        cin = 1
        for i, w in enumerate(widths):
            setattr(self, "conv_block%d" % (i + 1), ConvBlock5x5(cin, w))
            cin = w
        self.n = len(widths)
        self.fc1 = nn.Linear(cin, fc_dim, bias=True)
        self.fc_audioset = nn.Linear(fc_dim, classes, bias=True)

    def forward(self, x):  # x (B, 1, T, F)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)
        for i in range(self.n):
            x = getattr(self, "conv_block%d" % (i + 1))(x)
        return pann_head(x, self.fc1, self.fc_audioset)


class MobileNetV1(nn.Module):
    def __init__(self, mels, layers, fc_dim, classes):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(mels)

        def conv_bn(inp, oup, stride):
            return nn.Sequential(nn.Conv2d(inp, oup, 3, 1, 1, bias=False), nn.AvgPool2d(stride), nn.BatchNorm2d(oup), nn.ReLU(inplace=True))

        def conv_dw(inp, oup, stride):
            return nn.Sequential(nn.Conv2d(inp, inp, 3, 1, 1, groups=inp, bias=False), nn.AvgPool2d(stride), nn.BatchNorm2d(inp), nn.ReLU(inplace=True),
                                 nn.Conv2d(inp, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup), nn.ReLU(inplace=True))

        mods = []
        cin = 1
        for i, (out, stride) in enumerate(layers):
            mods.append(conv_bn(cin, out, stride) if i == 0 else conv_dw(cin, out, stride))
            cin = out
        self.features = nn.Sequential(*mods)
        self.fc1 = nn.Linear(cin, fc_dim, bias=True)
        self.fc_audioset = nn.Linear(fc_dim, classes, bias=True)

    def forward(self, x):
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)
        x = self.features(x)
        return pann_head(x, self.fc1, self.fc_audioset)


# ------------------------------------------------------------------------------------------------------------- fixture
class Writer:
    def __init__(self):
        self.blob = []
        self.n = 0

    def put(self, case, name, t):
        a = np.ascontiguousarray(t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t), dtype=np.float32)
        case["tensors"][name] = {"shape": list(a.shape), "off": self.n}
        self.blob.append(a.reshape(-1))
        self.n += a.size


def randomise(model, rng):
    """Random weights so that every layer matters: BN affine, running stats and biases are not left at their defaults."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                fan_in = int(np.prod(p.shape[1:]))
                p.copy_(torch.tensor(rng.normal(0, 1.0 / math.sqrt(fan_in) * 1.3, p.shape).astype(np.float32)))
            elif name.endswith(".weight"):  # BN gamma
                p.copy_(torch.tensor(rng.uniform(0.6, 1.4, p.shape).astype(np.float32)))
            else:
                p.copy_(torch.tensor(rng.normal(0, 0.2, p.shape).astype(np.float32)))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(torch.tensor(rng.normal(0, 0.3, b.shape).astype(np.float32)))
            elif name.endswith("running_var"):
                b.copy_(torch.tensor(rng.uniform(0.5, 1.5, b.shape).astype(np.float32)))
        if hasattr(model, "classifier") and model.classifier is not None and hasattr(model.classifier, "weight") and not isinstance(model.classifier, nn.Linear):
            model.classifier.weight.copy_(torch.tensor(rng.normal(0, 1.0, model.classifier.weight.shape).astype(np.float32)))


def make_case(w, name, arch, cfg, model, x_shape, loss_kind, rng):
    case = {"name": name, "arch": arch, "cfg": cfg, "loss": loss_kind, "tensors": {}}
    model.double()
    randomise(model, rng)
    model.double()
    x = torch.tensor(rng.normal(0, 1.0, x_shape).astype(np.float32)).double()
    B = x_shape[0]
    w.put(case, "x", x)
    state = {k: v.clone() for k, v in model.state_dict().items() if "num_batches_tracked" not in k}
    for k, v in state.items():
        w.put(case, "w:" + k, v)

    def loss_of(logits):
        if loss_kind == "none":
            return None
        if loss_kind == "ce":
            return F.cross_entropy(logits, labels)
        return F.binary_cross_entropy_with_logits(logits, labels)

    labels = None
    model.eval()
    with torch.no_grad():
        logits, emb = model(x)
    if loss_kind == "ce":
        labels = torch.tensor(rng.integers(0, logits.shape[1], B).astype(np.float32)).double()
        w.put(case, "labels", labels)
        labels = labels.long()
    elif loss_kind == "bce":
        labels = torch.tensor((rng.random(logits.shape) < 0.4).astype(np.float32)).double()
        w.put(case, "labels", labels)
    with torch.no_grad():
        if logits is not None:
            w.put(case, "eval_logits", logits)
        w.put(case, "eval_embedding", emb)
        if loss_kind != "none":
            w.put(case, "eval_loss", loss_of(logits).reshape(1))
    model.train()
    for p in model.parameters():
        p.grad = None
    logits, emb = model(x)
    if logits is not None:
        w.put(case, "train_logits", logits)
    w.put(case, "train_embedding", emb)
    if loss_kind != "none":
        loss = loss_of(logits)
        w.put(case, "train_loss", loss.reshape(1))
        loss.backward()
        for k, p in model.named_parameters():
            w.put(case, "g:" + k, p.grad if p.grad is not None else torch.zeros_like(p))
    for k, v in model.state_dict().items():
        if k.endswith("running_mean") or k.endswith("running_var"):
            w.put(case, "new:" + k, v)
    return case


def main():
    rng = np.random.default_rng(20240607)
    w = Writer()
    cases = []

    def mb(B, R, C, feat, classes, frames, batch, stride):
        blocks = [dict(filters=128 // 8, repeat=1, kernel=11, stride=stride, dilation=1, residual=False, separable=True)]
        for i in range(B):
            blocks.append(dict(filters=C, repeat=R, kernel=13 + 2 * i, stride=1, dilation=1, residual=True, separable=True))
        blocks.append(dict(filters=16, repeat=1, kernel=29, stride=1, dilation=2, residual=False, separable=True))
        blocks.append(dict(filters=16, repeat=1, kernel=1, stride=1, dilation=1, residual=False, separable=False))
        return dict(feat_in=feat, frames=frames, classes=classes, batch=batch, blocks=blocks)

    for name, args, loss in [("matchbox_3x1x8", (3, 1, 8, 10, 5, 24, 3, 1), "ce"),
                             ("matchbox_2x2x8_stride2", (2, 2, 8, 10, 5, 27, 3, 2), "ce"),
                             ("matchbox_3x1x8_multilabel", (3, 1, 8, 10, 5, 24, 3, 1), "bce")]:
        cfg = mb(*args)
        m = MatchboxNet(cfg["feat_in"], cfg["blocks"], cfg["classes"])
        cases.append(make_case(w, name, "matchbox", cfg, m, (cfg["batch"], cfg["feat_in"], cfg["frames"]), loss, rng))

    def ecapa_cfg(C, feat, frames, batch, classes, emb, scale=8, se=8, att=12, gc=True, fbn=False, cos=False, cscale=30.0):
        return dict(channels=[C, C, C, C, 3 * C], kernels=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1], feat_in=feat, frames=frames, batch=batch,
                    classes=classes, embedding=emb, res2_scale=scale, se_channels=se, attention_channels=att, global_context=gc, final_bn=fbn,
                    cosine_head=cos, cosine_scale=cscale)

    for name, cfg, loss in [("ecapa_linear_head", ecapa_cfg(16, 10, 24, 3, 4, 12), "ce"),
                            ("ecapa_cosine_head_final_bn", ecapa_cfg(16, 10, 24, 8, 4, 12, gc=True, fbn=True, cos=True), "ce"),  # batch 8: a BatchNorm over 3 values is too ill-conditioned for float32 gradients
                            ("ecapa_no_global_context_c24", dict(ecapa_cfg(24, 10, 30, 4, 5, 8, scale=4, se=6, att=10, gc=False), channels=[24, 24, 24, 48, 72], kernels=[5, 3, 3, 3, 1],
                                                                  dilations=[1, 2, 3, 4, 1]), "ce"),
                            ("ecapa_embedding_only", ecapa_cfg(16, 10, 24, 3, 0, 12), "none")]:
        m = ECAPA_TDNN(cfg["feat_in"], cfg["embedding"], cfg["channels"], cfg["kernels"], cfg["dilations"], cfg["attention_channels"], cfg["res2_scale"],
                       cfg["se_channels"], cfg["global_context"], cfg["final_bn"], cfg["classes"], cfg["cosine_head"], cfg["cosine_scale"])
        cases.append(make_case(w, name, "ecapa", cfg, m, (cfg["batch"], cfg["feat_in"], cfg["frames"]), loss, rng))

    for name, loss in [("cnn6_multilabel", "bce"), ("cnn6_multiclass", "ce")]:
        cfg = dict(widths=[4, 6, 8, 12], fc_dim=10, mels=16, frames=34, classes=7, batch=3)
        m = Cnn6(cfg["mels"], cfg["widths"], cfg["fc_dim"], cfg["classes"])
        cases.append(make_case(w, name, "cnn6", cfg, m, (cfg["batch"], 1, cfg["frames"], cfg["mels"]), loss, rng))

    layers = [(4, 2), (4, 1), (8, 2), (8, 1), (16, 2), (16, 1), (32, 2), (32, 1), (32, 1), (32, 1), (32, 1), (32, 1), (64, 2), (64, 1)]
    cfg = dict(layers=layers, fc_dim=64, mels=64, frames=130, classes=6, batch=3)  # large enough that the last BatchNorms see >= 24 values per channel
    m = MobileNetV1(cfg["mels"], cfg["layers"], cfg["fc_dim"], cfg["classes"])
    cases.append(make_case(w, "mobilenet_v1_small", "mobilenet", cfg, m, (cfg["batch"], 1, cfg["frames"], cfg["mels"]), "bce", rng))

    os.makedirs(OUT, exist_ok=True)
    blob = np.concatenate(w.blob).astype("<f4")
    blob.tofile(os.path.join(OUT, "audionets.bin"))
    json.dump({"torch": torch.__version__, "cases": cases}, open(os.path.join(OUT, "index.json"), "w"), separators=(",", ":"))
    print("wrote %d cases, %d floats (%.2f MB) to %s" % (len(cases), blob.size, blob.nbytes / 1e6, OUT))


if __name__ == "__main__":
    sys.exit(main())
