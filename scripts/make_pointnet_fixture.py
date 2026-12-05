#!/opt/aic_ref/bin/python
"""PyTorch ground truth for nn/pointnet (tests/test_pointnet.cpp, tests/test_pointnet_gpu.cpp).

PointNet is in none of torchvision / timm / transformers, so the reference is written out here as plain torch modules that
mirror fxia22/pointnet.pytorch (pointnet/model.py, fetched and diffed by eye): STN3d / STNkd, PointNetfeat, PointNetCls,
PointNetDenseCls and feature_transform_regularizer. Differences from that file, all deliberate and listed:
  * the channel widths are parameters (defaults = the published ones, so `--check-defaults` reproduces the 3.5 M parameter
    count and the exact state_dict names of PointNetCls(feature_transform=True));
  * `mlp1` may have more than one layer (the paper's (64,64); fxia22 has exactly one: conv1 3->64);
  * `input_transform=False` drops STN3d (charlesq34's "basic" model; fxia22 always has it);
  * dropout is a parameter and is 0 here: the engine's graphs have no dropout (documented in nn/pointnet.h). In eval mode
    fxia22's Dropout(0.3) is the identity, so the eval-mode outputs below are also what the unmodified fxia22 module gives;
  * the model returns logits; cross_entropy(logits) == nll_loss(log_softmax(logits)), which is what fxia22 trains with.

For every case the script writes into tests/data/pointnet/<case>/:
  config.json        the PointNetConfig fields + reg_weight
  model.safetensors  the module's state_dict with RANDOMISED weights, BN affine and BN running statistics (an identity
                     BatchNorm would prove nothing), including the int64 num_batches_tracked entries real files have
  io.safetensors     points [B,3,N], labels, and the expected results:
                       eval.*   logits / trans / trans_feat / global_feat with the running statistics (eval mode)
                       train.*  the same with batch statistics, plus loss / ce / reg, the running statistics after the forward
                                (train.running_mean.<bn>, train.running_var.<bn>) and grad.<param> for EVERY trainable parameter
                                of loss = ce + reg_weight * reg
Usage:  /opt/aic_ref/bin/python scripts/make_pointnet_fixture.py            (writes tests/data/pointnet)
        /opt/aic_ref/bin/python scripts/make_pointnet_fixture.py --full DIR  (published widths, B=8, N=256; not committed)
        /opt/aic_ref/bin/python scripts/make_pointnet_fixture.py --check-defaults
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

torch.set_num_threads(1)


class STN(nn.Module):
    """STN3d (k=3) / STNkd (k=64 in fxia22): conv1..nl, fc1..ng, fc{ng+1} -> k*k, bn1..bn{nl+ng}; x + I."""

    def __init__(self, k, local=(64, 128, 1024), glob=(512, 256)):
        super().__init__()
        self.k, self.nl, self.ng = k, len(local), len(glob)
        cin = k
        for i, c in enumerate(local):
            setattr(self, f"conv{i + 1}", nn.Conv1d(cin, c, 1))
            cin = c
        for j, c in enumerate(glob):
            setattr(self, f"fc{j + 1}", nn.Linear(cin, c))
            cin = c
        setattr(self, f"fc{self.ng + 1}", nn.Linear(cin, k * k))
        for i, c in enumerate(list(local) + list(glob)):
            setattr(self, f"bn{i + 1}", nn.BatchNorm1d(c))
        self.cl = local[-1]

    def forward(self, x):
        b = x.size()[0]
        for i in range(self.nl):
            x = F.relu(getattr(self, f"bn{i + 1}")(getattr(self, f"conv{i + 1}")(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, self.cl)
        for j in range(self.ng):
            x = F.relu(getattr(self, f"bn{self.nl + j + 1}")(getattr(self, f"fc{j + 1}")(x)))
        x = getattr(self, f"fc{self.ng + 1}")(x)
        iden = torch.from_numpy(np.eye(self.k).flatten().astype(np.float32)).view(1, self.k * self.k).repeat(b, 1)
        return (x + iden).view(-1, self.k, self.k)


class Feat(nn.Module):
    """PointNetfeat: [stn] conv/bn/relu x len(mlp1), [fstn], conv/bn/relu x (len(mlp2)-1), conv/bn (no relu), max."""

    def __init__(self, global_feat, input_transform, feature_transform, mlp1, mlp2, tl, tg):
        super().__init__()
        self.global_feat, self.n1, self.n2 = global_feat, len(mlp1), len(mlp2)
        self.input_transform, self.feature_transform = input_transform, feature_transform
        if input_transform:
            self.stn = STN(3, tl, tg)
        cin = 3
        for i, c in enumerate(list(mlp1) + list(mlp2)):
            setattr(self, f"conv{i + 1}", nn.Conv1d(cin, c, 1))
            setattr(self, f"bn{i + 1}", nn.BatchNorm1d(c))
            cin = c
            if i + 1 == self.n1 and feature_transform:
                self.fstn = STN(c, tl, tg)
        self.c1, self.c3 = mlp1[-1], mlp2[-1]

    def forward(self, x):
        n_pts = x.size()[2]
        trans = None
        if self.input_transform:
            trans = self.stn(x)
            x = torch.bmm(x.transpose(2, 1), trans).transpose(2, 1)
        trans_feat = None
        pointfeat = None
        for i in range(self.n1 + self.n2):
            x = getattr(self, f"bn{i + 1}")(getattr(self, f"conv{i + 1}")(x))
            if i + 1 < self.n1 + self.n2:
                x = F.relu(x)
            if i + 1 == self.n1:
                if self.feature_transform:
                    trans_feat = self.fstn(x)
                    x = torch.bmm(x.transpose(2, 1), trans_feat).transpose(2, 1)
                pointfeat = x
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, self.c3)
        if self.global_feat:
            return x, trans, trans_feat
        x = x.view(-1, self.c3, 1).repeat(1, 1, n_pts)
        return torch.cat([x, pointfeat], 1), trans, trans_feat


class Cls(nn.Module):
    """PointNetCls: feat -> fc/bn/relu x len(head) -> fc (dropout parameter; 0 here)."""

    def __init__(self, k, input_transform=True, feature_transform=True, mlp1=(64,), mlp2=(128, 1024), tl=(64, 128, 1024),
                 tg=(512, 256), head=(512, 256), dropout=0.0):
        super().__init__()
        self.feat = Feat(True, input_transform, feature_transform, mlp1, mlp2, tl, tg)
        cin = mlp2[-1]
        for i, c in enumerate(head):
            setattr(self, f"fc{i + 1}", nn.Linear(cin, c))
            setattr(self, f"bn{i + 1}", nn.BatchNorm1d(c))
            cin = c
        setattr(self, f"fc{len(head) + 1}", nn.Linear(cin, k))
        self.dropout = nn.Dropout(p=dropout)
        self.nh = len(head)

    def forward(self, x):
        x, trans, trans_feat = self.feat(x)
        for i in range(self.nh):
            x = getattr(self, f"fc{i + 1}")(x)
            if i == self.nh - 1:  # fxia22: relu(bn2(dropout(fc2(x))))
                x = self.dropout(x)
            x = F.relu(getattr(self, f"bn{i + 1}")(x))
        return getattr(self, f"fc{self.nh + 1}")(x), trans, trans_feat


class Seg(nn.Module):
    """PointNetDenseCls: feat(global_feat=False) -> conv/bn/relu x len(seg_head) -> conv -> [B,N,k]."""

    def __init__(self, k, input_transform=True, feature_transform=True, mlp1=(64,), mlp2=(128, 1024), tl=(64, 128, 1024),
                 tg=(512, 256), seg_head=(512, 256, 128)):
        super().__init__()
        self.k = k
        self.feat = Feat(False, input_transform, feature_transform, mlp1, mlp2, tl, tg)
        cin = mlp2[-1] + mlp1[-1]
        for i, c in enumerate(seg_head):
            setattr(self, f"conv{i + 1}", nn.Conv1d(cin, c, 1))
            setattr(self, f"bn{i + 1}", nn.BatchNorm1d(c))
            cin = c
        setattr(self, f"conv{len(seg_head) + 1}", nn.Conv1d(cin, k, 1))
        self.nh = len(seg_head)

    def forward(self, x):
        b, n = x.size()[0], x.size()[2]
        x, trans, trans_feat = self.feat(x)
        for i in range(self.nh):
            x = F.relu(getattr(self, f"bn{i + 1}")(getattr(self, f"conv{i + 1}")(x)))
        x = getattr(self, f"conv{self.nh + 1}")(x)
        x = x.transpose(2, 1).contiguous().view(-1, self.k)  # [B*N, k], row b*N + n
        return x, trans, trans_feat


def feature_transform_regularizer(trans):  # fxia22, verbatim
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    return torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))


def randomise(model, rng, tnet_scale=0.05):
    """Weights that make every layer matter: scaled-normal conv/linear, non-trivial BN affine and running statistics."""
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.Conv1d, nn.Linear)):
                fan_in = mod.weight[0].numel()
                scale = 1.0 / np.sqrt(fan_in)
                mod.weight.copy_(torch.from_numpy(rng.standard_normal(mod.weight.shape).astype(np.float32) * np.float32(scale)))
                mod.bias.copy_(torch.from_numpy(rng.standard_normal(mod.bias.shape).astype(np.float32) * np.float32(0.1)))
            elif isinstance(mod, nn.BatchNorm1d):
                c = mod.weight.shape[0]
                mod.weight.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, c).astype(np.float32)))
                mod.bias.copy_(torch.from_numpy((rng.standard_normal(c) * 0.2).astype(np.float32)))
                mod.running_mean.copy_(torch.from_numpy((rng.standard_normal(c) * 0.3).astype(np.float32)))
                mod.running_var.copy_(torch.from_numpy(rng.uniform(0.5, 1.5, c).astype(np.float32)))
                mod.num_batches_tracked.fill_(int(rng.integers(1, 1000)))
        # the last FC of each T-Net: a transform that is clearly not the identity, so the regulariser and the T-Net paths matter
        for name, mod in model.named_modules():
            if isinstance(mod, STN):
                last = getattr(mod, f"fc{mod.ng + 1}")
                last.weight.copy_(torch.from_numpy(rng.standard_normal(last.weight.shape).astype(np.float32) * np.float32(tnet_scale)))
                last.bias.copy_(torch.from_numpy(rng.standard_normal(last.bias.shape).astype(np.float32) * np.float32(0.1)))


def make_case(out, name, cfg, seed, dup=False, ignore=False, ref64=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task, B, N, K = cfg["task"], cfg["batch"], cfg["points"], cfg["classes"]
    kw = dict(input_transform=cfg["input_transform"], feature_transform=cfg["feature_transform"], mlp1=cfg["mlp1"], mlp2=cfg["mlp2"],
              tl=cfg["tnet_local"], tg=cfg["tnet_global"])
    model = Cls(K, head=cfg["head"], **kw) if task == "cls" else Seg(K, seg_head=cfg["seg_head"], **kw)
    randomise(model, rng)
    pts = (rng.standard_normal((B, 3, N)) * 0.5 + rng.standard_normal((B, 3, 1)) * 0.2).astype(np.float32)
    if dup:  # the second half of every cloud repeats the first half: every maximum of the global feature is a tie
        h = N // 2
        pts[:, :, h:2 * h] = pts[:, :, :h]
    nlab = B if task == "cls" else B * N
    labels = rng.integers(0, K, nlab).astype(np.int64)
    if ignore:
        labels[rng.random(nlab) < 0.15] = -1
    x = torch.from_numpy(pts)
    y = torch.from_numpy(labels)
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, os.path.join(d, "model.safetensors"))
    res = {"points": x, "labels": y.to(torch.float32)}

    model.eval()
    with torch.no_grad():
        lg, tr, tf = model(x)
        res["eval.logits"] = lg
        if tr is not None:
            res["eval.trans"] = tr
        if tf is not None:
            res["eval.trans_feat"] = tf
    model.train()
    lg, tr, tf = model(x)
    ce = F.cross_entropy(lg, y, ignore_index=-1)
    reg = feature_transform_regularizer(tf) if tf is not None else torch.zeros(())
    loss = ce + cfg["reg_weight"] * reg
    loss.backward()
    res.update({"train.logits": lg.detach(), "train.ce": ce.detach().reshape(1), "train.reg": reg.detach().reshape(1),
                "train.loss": loss.detach().reshape(1)})
    if tr is not None:
        res["train.trans"] = tr.detach()
    if tf is not None:
        res["train.trans_feat"] = tf.detach()
    for pn, p in model.named_parameters():
        res["grad." + pn] = p.grad.detach().clone()
    if ref64:
        # At the published widths a BatchNorm over a handful of pooled features is ill-conditioned: PyTorch's own float32 gradients
        # differ from the exact ones by far more than float32 epsilon. So the reference becomes the float64 gradient (grad.*) and
        # tol.<param> records how far PyTorch's float32 result is from it: the C++ test asks for no worse than a small multiple.
        m64 = copy.deepcopy(model).double()
        m64.zero_grad()
        lg64, _, tf64 = m64(x.double())
        ce64 = F.cross_entropy(lg64, y, ignore_index=-1)
        reg64 = feature_transform_regularizer(tf64) if tf64 is not None else torch.zeros((), dtype=torch.float64)
        (ce64 + cfg["reg_weight"] * reg64).backward()
        for pn, p in m64.named_parameters():
            res["tol." + pn] = (res["grad." + pn].double() - p.grad).abs().max().reshape(1).to(torch.float32)
            res["grad." + pn] = p.grad.detach().to(torch.float32).clone()
    for mn, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm1d):
            res[f"train.running_mean.{mn}"] = mod.running_mean.detach().clone()
            res[f"train.running_var.{mn}"] = mod.running_var.detach().clone()
    save_file({k: v.contiguous() for k, v in res.items()}, os.path.join(d, "io.safetensors"))
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1, sort_keys=True)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"{name}: {task} B={B} N={N} k={K} params={nparam} ce={ce.item():.4f} reg={reg.item():.4f}")
    return model


SMALL = dict(mlp1=[8], mlp2=[16, 32], tnet_local=[8, 16, 32], tnet_global=[24, 16], head=[24, 16], seg_head=[24, 16, 12])


def cases():
    base = dict(batch=6, points=24, classes=5, input_transform=True, feature_transform=True, reg_weight=0.05, **SMALL)
    out = []
    out.append(("cls_tnets", dict(base, task="cls"), 1, {}))
    out.append(("cls_dup", dict(base, task="cls"), 2, dict(dup=True)))
    out.append(("cls_notnet", dict(base, task="cls", input_transform=False, feature_transform=False), 3, {}))
    out.append(("cls_input_only", dict(base, task="cls", feature_transform=False), 4, {}))
    out.append(("cls_paper_mlp", dict(base, task="cls", mlp1=[8, 8], mlp2=[8, 16, 32]), 5, {}))
    out.append(("seg_tnets", dict(base, task="seg", classes=4), 6, dict(ignore=True)))
    out.append(("seg_notnet", dict(base, task="seg", classes=3, input_transform=False, feature_transform=False), 7, {}))
    out.append(("seg_ftonly", dict(base, task="seg", classes=4, input_transform=False), 8, {}))
    # wider than one 128-lane reduction stride so the max / BatchNorm reductions loop; odd sizes
    out.append(("cls_wide", dict(base, task="cls", batch=3, points=37, classes=7, mlp1=[16], mlp2=[40, 200], tnet_local=[12, 24, 140],
                                 tnet_global=[30, 20], head=[33, 21]), 9, {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "tests", "data", "pointnet"))
    ap.add_argument("--full", metavar="DIR", help="published widths (cls + seg, B=8, N=256) into DIR; not committed")
    ap.add_argument("--check-defaults", action="store_true")
    a = ap.parse_args()
    if a.check_defaults:
        m = Cls(40, feature_transform=True)
        n = sum(p.numel() for p in m.parameters())
        keys = list(m.state_dict().keys())
        print("PointNetCls(k=40, feature_transform=True): parameters", n, "state_dict entries", len(keys))
        print(keys[:6], "...", keys[-6:])
        s = Seg(50, feature_transform=True)
        print("PointNetDenseCls(k=50, feature_transform=True): parameters", sum(p.numel() for p in s.parameters()))
        return 0
    if a.full:
        for task in ("cls", "seg"):
            cfg = dict(task=task, batch=8, points=256, classes=40 if task == "cls" else 6, input_transform=True, feature_transform=True,
                       reg_weight=0.001, mlp1=[64], mlp2=[128, 1024], tnet_local=[64, 128, 1024], tnet_global=[512, 256], head=[512, 256],
                       seg_head=[512, 256, 128])
            make_case(a.full, "full_" + task, cfg, 77 if task == "cls" else 78, ref64=True)
        return 0
    for name, cfg, seed, kw in cases():
        make_case(a.out, name, cfg, seed, **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
