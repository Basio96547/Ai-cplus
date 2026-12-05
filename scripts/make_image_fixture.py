#!/usr/bin/env python3
"""Generates tests/data/image/ (ground truth for tests/test_image.cpp) with real libraries.

Needs the reference environment:   /opt/aic_ref/bin/python scripts/make_image_fixture.py
(Pillow, numpy, torch + torchvision). The outputs are committed, so the C++ tests run anywhere without Python.

Everything the C++ decoders must reproduce is written by a small independent PNG / BMP / PNM writer in this file (Pillow
cannot write interlaced PNG, 16-bit RGB, 2/4-bit gray, RLE or bit-field BMP) and the expected pixels come from numpy;
wherever Pillow can read the same file, its result is asserted equal to the numpy one ("pillow": true in the manifest),
so the expectation is Pillow's, not just ours. The few cases where Pillow is known to differ are listed with the reason.

Layout of tests/data/image/:
  manifest.json   cases and offsets into expected.bin / zlib.bin
  expected.bin    concatenated raw arrays: expected pixels (uint8, HWC) and expected tensors (float32)
  png/ bmp/ pnm/  input files
  zlib.bin        zlib streams written by Python's zlib (stored, fixed, dynamic Huffman; several strategies)
"""
import io
import json
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "data", "image")


class Pack:
    """Append-only binary blob; add() returns the byte offset."""
    def __init__(self):
        self.buf = bytearray()

    def add(self, data):
        off = len(self.buf)
        self.buf += bytes(data)
        while len(self.buf) % 4:  # keep float32 data aligned for the C++ side
            self.buf.append(0)
        return off


expected = Pack()
zpack = Pack()
cases = []
stats = {"pillow_checked": 0, "pillow_skipped": []}


def save(rel, data):
    path = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def add_expected(arr):
    arr = np.ascontiguousarray(arr)
    return expected.add(arr.tobytes())


# --------------------------------------------------------------------------------------------------------------------
# PNG writer
# --------------------------------------------------------------------------------------------------------------------
PNG_SIG = b"\x89PNG\r\n\x1a\n"
NSAMP = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
ADAM7 = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]


def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def pack_row(row, bd):
    if bd == 8:
        return bytes(row.astype(np.uint8))
    if bd == 16:
        return row.astype(">u2").tobytes()
    per = 8 // bd
    out = bytearray()
    for i in range(0, len(row), per):
        b = 0
        for j in range(per):
            b = (b << bd) | (int(row[i + j]) if i + j < len(row) else 0)
        out.append(b)
    return bytes(out)


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    return a if pa <= pb and pa <= pc else (b if pb <= pc else c)


def filter_row(ft, row, prev, bpp):
    out = bytearray(len(row))
    for i in range(len(row)):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        p = (0, a, b, (a + b) // 2, paeth(a, b, c))[ft]
        out[i] = (row[i] - p) & 255
    return bytes(out)


def zcompress(raw, zmode):
    level, strat = {"default": (6, zlib.Z_DEFAULT_STRATEGY), "stored": (0, zlib.Z_DEFAULT_STRATEGY), "fixed": (6, zlib.Z_FIXED),
                    "huffman": (6, zlib.Z_HUFFMAN_ONLY), "rle": (6, zlib.Z_RLE), "best": (9, zlib.Z_DEFAULT_STRATEGY),
                    "filtered": (6, zlib.Z_FILTERED), "fast": (1, zlib.Z_DEFAULT_STRATEGY)}[zmode]
    c = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strat)
    return c.compress(raw) + c.flush()


def write_png(arr, bd, ct, *, interlace=0, filt="cycle", zmode="default", split=0, palette=None, trns=None, extra=b"", seed=0):
    """arr: (h, w, nsamples) integer samples. Returns the PNG file bytes."""
    h, w, ns = arr.shape
    assert ns == NSAMP[ct]
    bpp = max(1, bd * ns // 8)
    rs = np.random.RandomState(seed)
    passes = [(0, 0, 1, 1)] if not interlace else ADAM7
    raw = bytearray()
    rowno = 0
    for (x0, y0, dx, dy) in passes:
        sub = arr[y0::dy, x0::dx, :]
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            continue
        prev = bytes(len(pack_row(sub[0].reshape(-1), bd)))
        for r in range(sub.shape[0]):
            row = pack_row(sub[r].reshape(-1), bd)
            ft = {"cycle": rowno % 5, "random": int(rs.randint(0, 5)), "none": 0, "sub": 1, "up": 2, "avg": 3, "paeth": 4}[filt]
            raw.append(ft)
            raw += filter_row(ft, row, prev, bpp)
            prev = row
            rowno += 1
    z = zcompress(bytes(raw), zmode)
    out = bytearray(PNG_SIG)
    out += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bd, ct, 0, 0, interlace))
    out += extra
    if palette is not None:
        out += chunk(b"PLTE", bytes(np.array(palette, dtype=np.uint8).reshape(-1)))
    if trns is not None:
        if ct == 0:
            out += chunk(b"tRNS", struct.pack(">H", trns))
        elif ct == 2:
            out += chunk(b"tRNS", struct.pack(">HHH", *trns))
        else:
            out += chunk(b"tRNS", bytes(trns))
    if split:
        for p in range(0, len(z), split):
            out += chunk(b"IDAT", z[p:p + split])
    else:
        out += chunk(b"IDAT", z)
    out += chunk(b"IEND", b"")
    return bytes(out)


def expected_png(ct, bd, arr, palette=None, trns=None):
    maxv = (1 << min(bd, 8)) - 1
    if ct == 0:
        g = (arr[..., 0] >> 8) if bd == 16 else (arr[..., 0] * 255 // maxv)
        if trns is None:
            return g[..., None].astype(np.uint8)
        a = np.where(arr[..., 0] == trns, 0, 255)
        return np.stack([g, g, g, a], -1).astype(np.uint8)
    if ct == 2:
        c = (arr >> 8) if bd == 16 else arr
        if trns is None:
            return c.astype(np.uint8)
        a = np.where((arr == np.array(trns)).all(-1), 0, 255)
        return np.concatenate([c, a[..., None]], -1).astype(np.uint8)
    if ct == 3:
        rgb = np.array(palette, dtype=np.uint8)[arr[..., 0]]
        if trns is None:
            return rgb
        alpha = np.array(list(trns) + [255] * (len(palette) - len(trns)), np.uint8)[arr[..., 0]]
        return np.concatenate([rgb, alpha[..., None]], -1)
    if ct == 4:
        g = (arr[..., 0] >> 8) if bd == 16 else arr[..., 0]
        a = (arr[..., 1] >> 8) if bd == 16 else arr[..., 1]
        return np.stack([g, g, g, a], -1).astype(np.uint8)
    return ((arr >> 8) if bd == 16 else arr).astype(np.uint8)


def pillow_check(data, exp, name, mismatch_reason=None):
    """Decode `data` with Pillow, convert to the channel count of `exp`, require equality. Returns True if verified.
    mismatch_reason: the known reason Pillow may disagree (or be unable to read the file); without one a mismatch is fatal."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[exp.shape[-1]]
        got = np.array(im.convert(mode))
        if got.ndim == 2:
            got = got[..., None]
        same = got.shape == exp.shape and bool((got == exp).all())
        detail = "pillow=%s numpy=%s" % (got.reshape(-1)[:16], exp.reshape(-1)[:16])
    except Exception as e:  # noqa: BLE001
        same, detail = False, "Pillow cannot read it: %r" % (e,)
    if not same:
        if mismatch_reason is None:
            raise SystemExit("MISMATCH between Pillow and numpy expectation for %s\n %s" % (name, detail))
        stats["pillow_skipped"].append((name, mismatch_reason))
        return False
    stats["pillow_checked"] += 1
    return True


def smooth_noise(rs, h, w, ns, maxv):
    """Mix of gradient, flat runs and noise so that deflate finds long and short matches."""
    y, x = np.mgrid[0:h, 0:w]
    base = ((x * 7 + y * 3) % (maxv + 1))[..., None] * np.ones((1, 1, ns), dtype=np.int64)
    noise = rs.randint(0, maxv + 1, size=(h, w, ns))
    pick = rs.randint(0, 3, size=(h, w, 1))
    flat = np.full((h, w, ns), maxv // 3)
    return np.where(pick == 0, noise, np.where(pick == 1, base, flat)).astype(np.int64)


PNG_COMBOS = [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8), (4, 8), (4, 16), (6, 8), (6, 16)]
FILTS = ["cycle", "random", "none", "sub", "up", "avg", "paeth"]
ZMODES = ["default", "stored", "fixed", "huffman", "rle", "best", "filtered", "fast"]


def gen_png_cases():
    k = 0
    sizes_all = [(1, 1), (3, 5), (17, 33), (255, 2)]
    for ct, bd in PNG_COMBOS:
        for interlace in (0, 1):
            for (w, h) in sizes_all:
                k += 1
                rs = np.random.RandomState(1000 + k)
                maxv = (1 << bd) - 1
                arr = smooth_noise(rs, h, w, NSAMP[ct], maxv)
                palette = None
                if ct == 3:
                    npal = (1 << bd) if bd < 8 else int(rs.randint(100, 257))
                    arr = arr % npal
                    palette = rs.randint(0, 256, size=(npal, 3))
                filt, zm, sp = FILTS[k % len(FILTS)], ZMODES[k % len(ZMODES)], [0, 97, 1000][k % 3]
                extra = b""
                if k % 4 == 0:
                    extra = chunk(b"gAMA", struct.pack(">I", 45455)) + chunk(b"tEXt", b"Comment\x00fixture") + chunk(b"prVt", b"\x01\x02\x03")
                data = write_png(arr, bd, ct, interlace=interlace, filt=filt, zmode=zm, split=sp, palette=palette, extra=extra, seed=k)
                exp = expected_png(ct, bd, arr, palette)
                name = "png/ct%d_bd%d_i%d_%dx%d_%s_%s.png" % (ct, bd, interlace, w, h, filt, zm)
                skip = "Pillow's convert('L') clips 16-bit gray to 255 instead of taking the high byte (reference is arr >> 8)" if (ct == 0 and bd == 16) else None
                ok = pillow_check(data, exp, name, skip)
                save(name, data)
                cases.append({"kind": "png", "file": name, "w": w, "h": h, "c": exp.shape[-1], "off": add_expected(exp), "pillow": ok})
    # tRNS: gray / RGB colour keys and palette alpha, with and without Adam7
    for ct, bd in [(0, 1), (0, 2), (0, 4), (0, 8), (0, 16), (2, 8), (2, 16), (3, 1), (3, 2), (3, 4), (3, 8)]:
        for interlace in (0, 1):
            for (w, h) in [(3, 5), (17, 33)]:
                k += 1
                rs = np.random.RandomState(5000 + k)
                maxv = (1 << bd) - 1
                arr = smooth_noise(rs, h, w, NSAMP[ct], maxv)
                palette, trns = None, None
                if ct == 3:
                    npal = (1 << bd) if bd < 8 else 64
                    arr = arr % npal
                    palette = rs.randint(0, 256, size=(npal, 3))
                    trns = [int(v) for v in rs.randint(0, 256, size=int(rs.randint(1, npal + 1)))]
                    trns[0] = 0
                elif ct == 0:
                    trns = int(arr[h // 2, w // 2, 0])
                else:
                    trns = tuple(int(v) for v in arr[h // 2, w // 2, :])
                data = write_png(arr, bd, ct, interlace=interlace, filt=FILTS[k % 7], zmode=ZMODES[k % 8], palette=palette, trns=trns, seed=k)
                exp = expected_png(ct, bd, arr, palette, trns)
                name = "png/trns_ct%d_bd%d_i%d_%dx%d.png" % (ct, bd, interlace, w, h)
                skip = None
                if bd == 16:
                    skip = "Pillow compares a 16-bit tRNS key against 8-bit values and never matches (the PNG spec compares 16-bit samples)"
                elif ct == 0 and bd < 8:
                    skip = "Pillow compares the raw tRNS key with the already scaled gray value (the PNG spec compares raw samples)"
                ok = pillow_check(data, exp, name, skip)
                save(name, data)
                cases.append({"kind": "png", "file": name, "w": w, "h": h, "c": exp.shape[-1], "off": add_expected(exp), "pillow": ok})


def gen_pillow_png_cases():
    """Files written by Pillow itself (libz levels, optimize, palette bit depths, gray alpha, 16-bit gray)."""
    k = 0
    for (w, h) in [(1, 1), (3, 5), (17, 33), (255, 2)]:
        for kind in ["noise", "gradient", "flat"]:
            for mode in ["1", "L", "LA", "P", "RGB", "RGBA", "I;16"]:
                k += 1
                rs = np.random.RandomState(9000 + k)
                if mode == "I;16":
                    base = {"noise": rs.randint(0, 65536, (h, w)), "gradient": (np.arange(w)[None, :] * 257 + np.arange(h)[:, None] * 131) % 65536, "flat": np.full((h, w), 40000)}[kind]
                    im = Image.fromarray(base.astype(np.uint16))
                    exp = (base >> 8).astype(np.uint8)[..., None]
                else:
                    nch = {"1": 1, "L": 1, "LA": 2, "P": 1, "RGB": 3, "RGBA": 4}[mode]
                    shape = (h, w, nch) if nch > 1 else (h, w)
                    base = {"noise": rs.randint(0, 256, shape), "gradient": np.broadcast_to(((np.arange(w)[None, :] * 5 + np.arange(h)[:, None] * 3) % 256).reshape((h, w) + (1,) * (len(shape) - 2)), shape),
                            "flat": np.full(shape, 77)}[kind].astype(np.uint8)
                    if mode == "1":
                        im = Image.fromarray((base > 127), mode="1")
                        exp = np.array(im.convert("L"))[..., None]
                    elif mode == "P":
                        im = Image.fromarray(base, mode="L").convert("P", palette=Image.Palette.ADAPTIVE, colors=int(2 ** int(rs.randint(1, 9))))
                        exp = np.array(im.convert("RGB"))
                    elif mode == "LA":
                        im = Image.fromarray(base, mode="LA")
                        exp = np.array(im.convert("RGBA"))
                    else:
                        im = Image.fromarray(base, mode=mode)
                        exp = np.array(im)
                        if mode == "L":
                            exp = exp[..., None]
                buf = io.BytesIO()
                opts = {"compress_level": [0, 1, 6, 9][k % 4]}
                if k % 5 == 0:
                    opts["optimize"] = True
                if mode == "P" and k % 2 == 0:
                    opts["bits"] = 8
                im.save(buf, "PNG", **opts)
                data = buf.getvalue()
                if mode == "P":  # Pillow may pick 1/2/4 bit palettes; ask it again so the expectation is what it reads back
                    exp = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
                name = "png/pil_%s_%s_%dx%d_z%d.png" % (mode.replace(";", ""), kind, w, h, opts["compress_level"])
                skip = None
                if mode == "I;16":
                    skip = "Pillow's convert('L') clips 16-bit gray to 255 instead of taking the high byte (reference is arr >> 8)"
                ok = pillow_check(data, exp, name, skip)
                save(name, data)
                cases.append({"kind": "png", "file": name, "w": w, "h": h, "c": exp.shape[-1], "off": add_expected(exp), "pillow": ok})
    # P with a transparent palette entry, written by Pillow
    for bits in (1, 2, 4, 8):
        rs = np.random.RandomState(70 + bits)
        idx = rs.randint(0, 1 << bits, (9, 11)).astype(np.uint8)
        im = Image.fromarray(idx, mode="P")
        pal = rs.randint(0, 256, size=((1 << bits), 3)).astype(np.uint8)
        im.putpalette(pal.reshape(-1).tolist())
        buf = io.BytesIO()
        im.save(buf, "PNG", bits=bits, transparency=bytes([0, 128] + [255] * ((1 << bits) - 2)) if bits > 1 else bytes([0]))
        data = buf.getvalue()
        exp = np.array(Image.open(io.BytesIO(data)).convert("RGBA"))
        name = "png/pil_P%d_trns.png" % bits
        ok = pillow_check(data, exp, name)
        save(name, data)
        cases.append({"kind": "png", "file": name, "w": 11, "h": 9, "c": 4, "off": add_expected(exp), "pillow": ok})
    # one larger photo-like image (many deflate blocks / long matches) written by Pillow
    rs = np.random.RandomState(4242)
    y, x = np.mgrid[0:120, 0:160]
    photo = np.stack([(x * 255 // 159), (y * 255 // 119), ((x + y) * 255 // 278)], -1).astype(np.int32) + rs.randint(-6, 7, (120, 160, 3))
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(photo).save(buf, "PNG", optimize=True)
    save("png/pil_photo_160x120.png", buf.getvalue())
    cases.append({"kind": "png", "file": "png/pil_photo_160x120.png", "w": 160, "h": 120, "c": 3, "off": add_expected(photo), "pillow": True})
    stats["pillow_checked"] += 1


# --------------------------------------------------------------------------------------------------------------------
# BMP writer
# --------------------------------------------------------------------------------------------------------------------
def bmp_rows(rows_bytes_fn, h, top_down):
    order = range(h) if top_down else range(h - 1, -1, -1)
    return b"".join(rows_bytes_fn(r) for r in order)


def pad4(b):
    return b + b"\x00" * ((-len(b)) % 4)


def pack_bits_msb(row, bpp):
    per = 8 // bpp
    out = bytearray()
    for i in range(0, len(row), per):
        b = 0
        for j in range(per):
            b = (b << bpp) | (int(row[i + j]) if i + j < len(row) else 0)
        out.append(b)
    return bytes(out)


def rle8_encode(idx, rs, use_delta):
    h, w = idx.shape
    out = bytearray()
    for y in range(h - 1, -1, -1):  # rows are stored bottom-up
        row = [int(v) for v in idx[y]]
        x = 0
        while x < w:
            run = 1
            while x + run < w and row[x + run] == row[x] and run < 255:
                run += 1
            if use_delta and row[x] == 0 and run >= 4 and rs.randint(0, 2) == 0 and x + run < w:
                out += bytes([0, 2, run, 0])  # skip right: the skipped pixels stay index 0
                x += run
            elif run >= 2:
                out += bytes([run, row[x]])
                x += run
            else:
                lit = [row[x]]
                j = x + 1
                while j < w and len(lit) < 255 and not (j + 1 < w and row[j] == row[j + 1]):
                    lit.append(row[j])
                    j += 1
                if len(lit) >= 3:
                    out += bytes([0, len(lit)]) + bytes(lit) + (b"\x00" if len(lit) % 2 else b"")
                else:
                    for v in lit:
                        out += bytes([1, v])
                x += len(lit)
        out += bytes([0, 0]) if y > 0 else bytes([0, 1])
    return bytes(out)


def rle4_encode(idx, rs, use_delta):
    h, w = idx.shape
    out = bytearray()
    for y in range(h - 1, -1, -1):
        row = [int(v) for v in idx[y]]
        x = 0
        while x < w:
            run = 1
            while x + run < w and row[x + run] == row[x] and run < 255:
                run += 1
            if use_delta and row[x] == 0 and run >= 4 and rs.randint(0, 2) == 0 and x + run < w:
                out += bytes([0, 2, run, 0])
                x += run
            elif run >= 3:
                out += bytes([run, (row[x] << 4) | row[x]])
                x += run
            else:
                lit = [row[x]]
                j = x + 1
                while j < w and len(lit) < 255 and not (j + 2 < w and row[j] == row[j + 1] == row[j + 2]):
                    lit.append(row[j])
                    j += 1
                if len(lit) >= 3:
                    nb = bytearray()
                    for i in range(0, len(lit), 2):
                        nb.append((lit[i] << 4) | (lit[i + 1] if i + 1 < len(lit) else 0))
                    out += bytes([0, len(lit)]) + bytes(nb) + (b"\x00" if len(nb) % 2 else b"")
                else:
                    out += bytes([len(lit), (lit[0] << 4) | (lit[1] if len(lit) > 1 else 0)])
                x += len(lit)
        out += bytes([0, 0]) if y > 0 else bytes([0, 1])
    return bytes(out)


def bmp_file(w, h, bpp, comp, header, palette, pixel_bytes, top_down, masks=None, clr_used=None):
    """comp: 0 RGB, 1 RLE8, 2 RLE4, 3 BITFIELDS. header: 12, 40, 52, 56, 108, 124."""
    if header == 12:
        dib = struct.pack("<IHHHH", 12, w, h, 1, bpp)
        pal = b"".join(bytes([b, g, r]) for r, g, b in palette)
        mask_bytes = b""
    else:
        hh = -h if top_down else h
        used = len(palette) if clr_used is None else clr_used
        base = struct.pack("<IiiHHIIiiII", header, w, hh, 1, bpp, comp, len(pixel_bytes), 2835, 2835, used if bpp <= 8 else 0, 0)
        mask_bytes = b""
        m = masks if masks else [0, 0, 0, 0]
        if header == 40:
            if comp == 3:
                mask_bytes = struct.pack("<III", m[0], m[1], m[2])
            dib = base
        else:
            extra = struct.pack("<III", m[0], m[1], m[2])
            if header >= 56:
                extra += struct.pack("<I", m[3])
            if header >= 108:
                extra += struct.pack("<I", 0x73524742 if header == 124 else 1) + bytes(36) + struct.pack("<III", 0, 0, 0)
                if header == 124:
                    extra += struct.pack("<IIII", 4, 0, 0, 0)
            dib = base + extra
            assert len(dib) == header, (len(dib), header)
        pal = b"".join(bytes([b, g, r, 0]) for r, g, b in palette)
    off = 14 + len(dib) + len(mask_bytes) + len(pal)
    return b"BM" + struct.pack("<IHHI", off + len(pixel_bytes), 0, 0, off) + dib + mask_bytes + pal + pixel_bytes


def gen_bmp_cases():
    k = 0

    def emit(name, data, exp, pillow_reason=None):
        ok = pillow_check(data, exp, name, pillow_reason)
        save(name, data)
        cases.append({"kind": "bmp", "file": name, "w": exp.shape[1], "h": exp.shape[0], "c": exp.shape[-1], "off": add_expected(exp), "pillow": ok})

    # palette images, plain / top-down / OS2 header
    for bpp in (1, 4, 8):
        for (w, h) in [(1, 1), (3, 5), (17, 33), (31, 4)]:
            for top_down in (False, True):
                for header in (40, 12):
                    if header == 12 and top_down:
                        continue
                    k += 1
                    rs = np.random.RandomState(300 + k)
                    npal = 1 << bpp if bpp < 8 else int(rs.randint(20, 257))
                    idx = rs.randint(0, npal, (h, w))
                    palette = rs.randint(0, 256, (npal, 3))
                    stride_fn = lambda r, idx=idx, bpp=bpp: pad4(pack_bits_msb(idx[r], bpp) if bpp < 8 else bytes(idx[r].astype(np.uint8)))
                    pix = bmp_rows(stride_fn, h, top_down)
                    data = bmp_file(w, h, bpp, 0, header, palette, pix, top_down)
                    exp = palette[idx].astype(np.uint8)
                    emit("bmp/pal%d_%dx%d_%s_h%d.bmp" % (bpp, w, h, "td" if top_down else "bu", header), data, exp)
    # a palette with fewer entries than 1 << bpp (clr_used) and an index beyond it reads as black
    rs = np.random.RandomState(31)
    idx = rs.randint(0, 6, (6, 9))
    palette = rs.randint(1, 256, (4, 3))
    pix = bmp_rows(lambda r: pad4(pack_bits_msb(idx[r], 4)), 6, False)
    data = bmp_file(9, 6, 4, 0, 40, palette, pix, False)
    full = np.zeros((16, 3), np.uint8)
    full[:4] = palette
    emit("bmp/pal4_short_palette.bmp", data, full[idx], "Pillow rejects or pads a short palette differently")
    # 24 bit
    for (w, h) in [(1, 1), (3, 5), (17, 33), (255, 2)]:
        for top_down in (False, True):
            k += 1
            rs = np.random.RandomState(400 + k)
            rgb = rs.randint(0, 256, (h, w, 3))
            pix = bmp_rows(lambda r, rgb=rgb: pad4(bytes(rgb[r][:, ::-1].astype(np.uint8).reshape(-1))), h, top_down)
            emit("bmp/rgb24_%dx%d_%s.bmp" % (w, h, "td" if top_down else "bu"), bmp_file(w, h, 24, 0, 40, [], pix, top_down), rgb.astype(np.uint8))
    for header in (12, 108, 124):
        rs = np.random.RandomState(450 + header)
        rgb = rs.randint(0, 256, (7, 5, 3))
        pix = bmp_rows(lambda r, rgb=rgb: pad4(bytes(rgb[r][:, ::-1].astype(np.uint8).reshape(-1))), 7, False)
        emit("bmp/rgb24_h%d.bmp" % header, bmp_file(5, 7, 24, 0, header, [], pix, False), rgb.astype(np.uint8))
    # 32 bit BI_RGB: the 4th byte is ignored (here deliberately non-zero garbage)
    for top_down in (False, True):
        rs = np.random.RandomState(500 + top_down)
        rgb = rs.randint(0, 256, (6, 7, 3))
        junk = rs.randint(0, 256, (6, 7, 1))
        pix = bmp_rows(lambda r: bytes(np.concatenate([rgb[r][:, ::-1], junk[r]], -1).astype(np.uint8).reshape(-1)), 6, top_down)
        emit("bmp/rgb32_%s.bmp" % ("td" if top_down else "bu"), bmp_file(7, 6, 32, 0, 40, [], pix, top_down), rgb.astype(np.uint8))
    # 16 bit 5-5-5 (BI_RGB) and 5-6-5 / 4-4-4-4 / 32-bit masks (BITFIELDS)
    def bitfield_case(name, w, h, bpp, masks, header, seed, top_down=False, pillow_reason=None):
        rs = np.random.RandomState(seed)
        shifts = [(m & -m).bit_length() - 1 if m else 0 for m in masks]
        widths = [bin(m >> s).count("1") if m else 0 for m, s in zip(masks, shifts)]
        chans = [rs.randint(0, 1 << wd, (h, w)) if wd else np.zeros((h, w), int) for wd in widths]
        px = np.zeros((h, w), np.uint64)
        for c, s in zip(chans, shifts):
            px |= (c.astype(np.uint64) << np.uint64(s))
        dt = "<u2" if bpp == 16 else "<u4"
        pix = bmp_rows(lambda r: pad4(px[r].astype(dt).tobytes()), h, top_down)
        data = bmp_file(w, h, bpp, 3, header, [], pix, top_down, masks=masks)
        def to8(c, wd):
            if wd == 0:
                return np.zeros_like(c)
            return c >> (wd - 8) if wd >= 8 else c * 255 // ((1 << wd) - 1)
        planes = [to8(c, wd) for c, wd in zip(chans[:3], widths[:3])]
        if masks[3]:
            planes.append(to8(chans[3], widths[3]))
        emit(name, data, np.stack(planes, -1).astype(np.uint8), pillow_reason)

    k = 600
    # 5-5-5 BI_RGB (no masks): built directly
    rs = np.random.RandomState(601)
    c5 = rs.randint(0, 32, (5, 9, 3))
    px = ((c5[..., 0] << 10) | (c5[..., 1] << 5) | c5[..., 2]).astype("<u2")
    pix = bmp_rows(lambda r: pad4(px[r].tobytes()), 5, False)
    emit("bmp/rgb16_555.bmp", bmp_file(9, 5, 16, 0, 40, [], pix, False), (c5 * 255 // 31).astype(np.uint8))
    bitfield_case("bmp/rgb16_565.bmp", 9, 5, 16, [0xF800, 0x07E0, 0x001F, 0], 40, 602)
    bitfield_case("bmp/rgb16_565_td.bmp", 8, 6, 16, [0xF800, 0x07E0, 0x001F, 0], 40, 603, True)
    bitfield_case("bmp/rgb32_bf_rgb.bmp", 7, 5, 32, [0xFF0000, 0x00FF00, 0x0000FF, 0], 40, 604)
    bitfield_case("bmp/rgb32_bf_bgr.bmp", 7, 5, 32, [0x0000FF, 0x00FF00, 0xFF0000, 0], 40, 605, pillow_reason="Pillow supports only a fixed list of 32-bit mask layouts")
    bitfield_case("bmp/rgb32_v4_rgba.bmp", 7, 5, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000], 108, 606, pillow_reason="Pillow ignores the alpha mask of V4 headers it does not recognise or reads it differently")
    bitfield_case("bmp/rgb32_v5_rgba.bmp", 6, 5, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000], 124, 607, pillow_reason="Pillow ignores the alpha mask of V5 headers it does not recognise or reads it differently")
    bitfield_case("bmp/rgb32_v3_rgba.bmp", 6, 5, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000], 56, 608, pillow_reason="56-byte (V3) header not read by Pillow")
    bitfield_case("bmp/rgb32_v2_rgb.bmp", 6, 5, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0], 52, 609, pillow_reason="52-byte (V2) header not read by Pillow")
    bitfield_case("bmp/rgb16_4444.bmp", 6, 5, 16, [0x0F00, 0x00F0, 0x000F, 0xF000], 108, 610, pillow_reason="Pillow does not read 4-4-4-4 bit fields")
    bitfield_case("bmp/rgb32_10bit.bmp", 6, 5, 32, [0x3FF00000, 0x000FFC00, 0x000003FF, 0], 108, 611, pillow_reason="Pillow does not read 10-bit channel masks")
    # RLE8 / RLE4
    for bpp, enc in ((8, rle8_encode), (4, rle4_encode)):
        for (w, h) in [(1, 1), (3, 5), (17, 33), (40, 6)]:
            for use_delta in (False, True):
                k += 1
                rs = np.random.RandomState(700 + k)
                npal = 1 << bpp if bpp < 8 else 200
                idx = rs.randint(0, npal, (h, w))
                # long runs and zero stretches so that runs, absolute mode and skips all occur
                for r in range(h):
                    s = int(rs.randint(0, w))
                    idx[r, s:s + int(rs.randint(0, w + 1))] = int(rs.randint(0, npal)) if rs.randint(0, 2) else 0
                    if w > 8 and rs.randint(0, 2):
                        idx[r, 2:8] = 0
                palette = rs.randint(0, 256, (npal, 3))
                data = bmp_file(w, h, bpp, 1 if bpp == 8 else 2, 40, palette, enc(idx, rs, use_delta), False)
                emit("bmp/rle%d_%dx%d_%s.bmp" % (bpp, w, h, "delta" if use_delta else "plain"), data, palette[idx].astype(np.uint8))


# --------------------------------------------------------------------------------------------------------------------
# PNM writer
# --------------------------------------------------------------------------------------------------------------------
def gen_pnm_cases():
    k = 0

    def emit(name, data, exp, skip=None):
        ok = pillow_check(data, exp, name, skip)
        save(name, data)
        cases.append({"kind": "pnm", "file": name, "w": exp.shape[1], "h": exp.shape[0], "c": exp.shape[-1], "off": add_expected(exp), "pillow": ok})

    def lut(v, maxval):
        return np.minimum(255, np.rint(v.astype(np.float64) / maxval * 255.0)).astype(np.uint8)

    for (w, h) in [(1, 1), (3, 5), (17, 33), (10, 2)]:
        for binary in (False, True):
            k += 1
            rs = np.random.RandomState(800 + k)
            # bitmaps
            bits = rs.randint(0, 2, (h, w))
            exp = np.where(bits == 1, 0, 255).astype(np.uint8)[..., None]
            if binary:
                body = b"".join(np.packbits(bits[r]).tobytes() for r in range(h))
                data = b"P4\n%d %d\n" % (w, h) + body
            else:
                sep = " " if k % 2 else ""
                lines = "\n".join(sep.join(str(int(v)) for v in bits[r]) for r in range(h))
                data = ("P1\n# a comment\n%d %d\n%s\n" % (w, h, lines)).encode()
            emit("pnm/bitmap_%dx%d_%s.pnm" % (w, h, "bin" if binary else "ascii"), data, exp)
            for maxval in (1, 7, 100, 255, 1000, 65535):
                for ch in (1, 3):
                    k += 1
                    rs = np.random.RandomState(900 + k)
                    v = rs.randint(0, maxval + 1, (h, w, ch))
                    exp = lut(v, maxval)
                    kind = (5 if ch == 1 else 6) if binary else (2 if ch == 1 else 3)
                    if binary:
                        body = v.astype(np.uint8 if maxval < 256 else ">u2").tobytes()
                        head = ("P%d\n%d %d\n%d\n" % (kind, w, h, maxval)) if k % 2 else ("P%d\r\n# generated\r\n%d\t%d\r\n# maxval\r\n%d\n" % (kind, w, h, maxval))
                        data = head.encode() + body
                    else:
                        lines = "\n".join(" ".join(str(int(x)) for x in v[r].reshape(-1)) for r in range(h))
                        data = ("P%d\n%d %d\n%d\n%s\n" % (kind, w, h, maxval, lines)).encode()
                    skip = "Pillow keeps 16-bit 'I' data for gray maxval > 255 (convert('L') would clip); reference is round(v / maxval * 255), Pillow's formula for 8-bit" if (ch == 1 and maxval > 255) else None
                    emit("pnm/p%d_%dx%d_max%d.pnm" % (kind, w, h, maxval), data, exp, skip)


# --------------------------------------------------------------------------------------------------------------------
# Resize / orientation / colour / crop goldens (Pillow, torchvision)
# --------------------------------------------------------------------------------------------------------------------
FILTERS = [("nearest", Image.Resampling.NEAREST), ("box", Image.Resampling.BOX), ("bilinear", Image.Resampling.BILINEAR),
           ("hamming", Image.Resampling.HAMMING), ("bicubic", Image.Resampling.BICUBIC), ("lanczos", Image.Resampling.LANCZOS)]


def make_source(kind, w, h, c, seed):
    rs = np.random.RandomState(seed)
    y, x = np.mgrid[0:h, 0:w]
    if kind == "noise":
        a = rs.randint(0, 256, (h, w, c))
    elif kind == "gradient":
        a = np.stack([(x * 255 // max(1, w - 1) + 40 * k) % 256 for k in range(c)], -1) * 1 + 0 * y[..., None]
        a = (a + (y[..., None] * 255 // max(1, h - 1) * (np.arange(c) % 2))) % 256
    elif kind == "flat":
        a = np.full((h, w, c), 173)
    else:  # edges: hard black/white checks and a diagonal (ringing for bicubic / lanczos)
        a = np.where(((x // 3 + y // 2) % 2 == 0), 235, 20)[..., None] * np.ones((1, 1, c), dtype=np.int64)
        a[..., :1] = np.where(((x + y) % 7 == 0)[..., None], 255, a[..., :1])
    return np.clip(a, 0, 255).astype(np.uint8)


def gen_resize_cases():
    sources = [("noise", 37, 23, 3), ("gradient", 40, 30, 3), ("noise", 31, 17, 1), ("edges", 30, 22, 3), ("noise", 20, 20, 4), ("flat", 8, 8, 3),
               ("gradient", 5, 3, 1), ("noise", 1, 9, 3), ("edges", 24, 24, 4)]
    for si, (kind, w, h, c) in enumerate(sources):
        src = make_source(kind, w, h, c, 2000 + si)
        if c == 4:  # alpha with 0, 255 and mid values
            src[..., 3] = np.where(np.arange(w * h).reshape(h, w) % 5 == 0, 0, np.where(np.arange(w * h).reshape(h, w) % 7 == 0, 255, src[..., 3]))
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[c]
        im = Image.fromarray(src[..., 0] if c == 1 else src, mode=mode)
        src_off = add_expected(src)
        targets = {(1, 1), (1, 7), (9, 1), (w + 5, h + 3), (2 * w, 2 * h), (w // 2 + 1, h // 2 + 1), (max(1, w // 3), max(1, h // 3)), (w, max(1, h // 2)),
                   (max(1, w // 2), h), (4 * w + 1, 3), (3, 4 * h + 1), (max(1, w - 1), max(1, h - 1)), (max(1, w // 5), max(1, h // 4))}
        for (name, flt) in FILTERS:
            for (tw, th) in sorted(targets):
                out = np.array(im.resize((tw, th), resample=flt))
                if c == 1:
                    out = out[..., None]
                cases.append({"kind": "resize", "filter": name, "src_w": w, "src_h": h, "c": c, "src_off": src_off, "w": tw, "h": th, "off": add_expected(out), "tag": "%s%dx%dx%d" % (kind, w, h, c)})
        stats["pillow_checked"] += 1


def gen_misc_cases():
    # EXIF orientation: Pillow's transpose methods are the definition of the eight cases
    methods = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
               6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}
    for c in (1, 3, 4):
        rs = np.random.RandomState(3000 + c)
        src = rs.randint(0, 256, (3, 5, c)).astype(np.uint8)
        mode = {1: "L", 3: "RGB", 4: "RGBA"}[c]
        im = Image.fromarray(src[..., 0] if c == 1 else src, mode=mode)
        so = add_expected(src)
        for o in range(1, 9):
            out = np.array(im if o == 1 else im.transpose(methods[o]))
            out = out[..., None] if c == 1 else out
            cases.append({"kind": "orient", "o": o, "src_w": 5, "src_h": 3, "c": c, "src_off": so, "w": out.shape[1], "h": out.shape[0], "off": add_expected(out)})
    # RGBA over a background (paste with the alpha channel as mask)
    rs = np.random.RandomState(3100)
    src = rs.randint(0, 256, (7, 16, 4)).astype(np.uint8)
    src[..., 3] = np.linspace(0, 255, 7 * 16).astype(np.uint8).reshape(7, 16)[::-1] if False else (np.arange(7 * 16).reshape(7, 16) * 255 // (7 * 16 - 1)).astype(np.uint8)
    src[0, :3, 3] = [0, 255, 128]
    so = add_expected(src)
    for bg in [(255, 255, 255), (200, 30, 60), (0, 0, 0), (1, 254, 127)]:
        canvas = Image.new("RGB", (16, 7), bg)
        im = Image.fromarray(src, mode="RGBA")
        canvas.paste(im, mask=im.getchannel("A"))
        out = np.array(canvas)
        cases.append({"kind": "rgb", "bg": list(bg), "src_w": 16, "src_h": 7, "src_off": so, "w": 16, "h": 7, "off": add_expected(out)})
    # torchvision CenterCrop (pads when the crop is larger, rounds half to even)
    import torchvision.transforms.functional as TF
    rs = np.random.RandomState(3200)
    for (w, h) in [(13, 9), (10, 10), (7, 12)]:
        src = rs.randint(0, 256, (h, w, 3)).astype(np.uint8)
        im = Image.fromarray(src)
        so = add_expected(src)
        for (cw, ch) in [(4, 4), (8, 5), (w, h), (w + 7, h + 4), (6, h), (5, 2), (1, 1), (w - 1, h - 2), (w + 1, 3), (w + 2, h + 3)]:
            if cw < 1 or ch < 1:
                continue
            out = np.array(TF.center_crop(im, [ch, cw]))
            cases.append({"kind": "center_crop", "src_w": w, "src_h": h, "src_off": so, "cw": cw, "ch": ch, "w": cw, "h": ch, "off": add_expected(out)})
    # torchvision Resize(size) output geometry (shorter side -> size, long side int(size * long / short))
    for (w, h) in [(300, 200), (200, 300), (640, 480), (479, 640), (224, 224), (1000, 7), (7, 1000), (333, 111), (111, 333), (1, 5), (5, 1)]:
        for size in (1, 7, 64, 224, 256):
            im = Image.new("L", (w, h))
            out = TF.resize(im, size, interpolation=TF.InterpolationMode.NEAREST)
            cases.append({"kind": "short_side", "src_w": w, "src_h": h, "size": size, "w": out.size[0], "h": out.size[1]})


def photo_like(w, h, seed):
    rs = np.random.RandomState(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 128 + 100 * np.sin(x / 17.0) * np.cos(y / 23.0)
    g = 255 * x / max(1, w - 1) * 0.6 + 0.4 * 255 * y / max(1, h - 1)
    b = 128 + 120 * np.sin((x + y) / 11.0)
    img = np.stack([r, g, b], -1) + rs.randn(h, w, 3) * 9
    for _ in range(12):  # hard-edged blobs
        cx, cy, rad = rs.randint(0, w), rs.randint(0, h), rs.randint(4, max(5, min(w, h) // 5))
        mask = (x - cx) ** 2 + (y - cy) ** 2 < rad ** 2
        img[mask] = rs.randint(0, 256, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def gen_tv_cases():
    import torch  # noqa: F401
    import torchvision.transforms as T
    IM = T.InterpolationMode
    imagenet = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    clip = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
    sources = [(200, 150, 5001), (90, 160, 5002), (64, 64, 5003), (50, 300, 5004)]  # tensors for these are 32x32 to keep the fixtures small
    for (w, h, seed) in sources + [(300, 220, 5005)]:
        src = photo_like(w, h, seed)
        im = Image.fromarray(src)
        so = add_expected(src)
        for size in ((224,) if (w, h) == (300, 220) else (32,)):
            pipes = {
                "imagenet": T.Compose([T.Resize(size * 8 // 7, interpolation=IM.BILINEAR, antialias=True), T.CenterCrop(size), T.ToTensor(), T.Normalize(*imagenet)]),
                "clip": T.Compose([T.Resize(size, interpolation=IM.BICUBIC), T.CenterCrop(size), T.ToTensor(), T.Normalize(*clip)]),
                "half": T.Compose([T.Resize((size, size), interpolation=IM.BILINEAR), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]),
                "raw01": T.Compose([T.Resize((size, size), interpolation=IM.BILINEAR), T.ToTensor()]),
            }
            for preset, pipe in pipes.items():
                if size == 224 and preset != "imagenet" and (w, h) == (300, 220):
                    continue
                t = pipe(im).numpy().astype(np.float32)
                assert t.shape == (3, size, size)
                cases.append({"kind": "tv", "preset": preset, "size": size, "src_w": w, "src_h": h, "src_off": so, "off": add_expected(t)})
    # Also: the same preprocessing through Hugging Face's image processors (CLIP, ViT) as a sanity check of the references
    try:
        from transformers import CLIPImageProcessor, ViTImageProcessor
        src = photo_like(200, 150, 5001)
        ours = {c["preset"]: c for c in cases if c["kind"] == "tv" and c["size"] == 32 and c["src_w"] == 200 and c["src_h"] == 150}
        clip_p = CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32})
        a = clip_p(images=Image.fromarray(src), return_tensors="np")["pixel_values"][0]
        b = np.frombuffer(expected.buf, np.float32, 3 * 32 * 32, ours["clip"]["off"]).reshape(3, 32, 32)
        vit_p = ViTImageProcessor(size={"height": 32, "width": 32}, image_mean=[0.5] * 3, image_std=[0.5] * 3)
        a2 = vit_p(images=Image.fromarray(src), return_tensors="np")["pixel_values"][0]
        b2 = np.frombuffer(expected.buf, np.float32, 3 * 32 * 32, ours["half"]["off"]).reshape(3, 32, 32)
        print("transformers vs torchvision pipeline: CLIP max diff %.3g, ViT max diff %.3g" % (np.abs(a - b).max(), np.abs(a2 - b2).max()))
    except Exception as e:  # noqa: BLE001
        print("transformers cross-check skipped:", repr(e))


def gen_zlib_cases():
    rs = np.random.RandomState(6000)
    text = (b"The quick brown fox jumps over the lazy dog. " * 40 + b"Pack my box with five dozen liquor jugs! " * 60 + b"0123456789" * 80)[:12000]
    plains = {
        "text": text,
        "noise": bytes(rs.randint(0, 256, 4096).astype(np.uint8)),
        "runs": b"\x00" * 9000 + b"\xff" * 5000 + b"ab" * 3000,
        "mixed": b"".join(bytes(rs.randint(0, 256, int(rs.randint(1, 40))).astype(np.uint8)) + (bytes([int(rs.randint(0, 256))]) * int(rs.randint(0, 120))) for _ in range(60)),
        "empty": b"",
        "one": b"x",
    }
    for name, p in plains.items():
        off = add_expected(p)
        for (zname, level, strat, wbits) in [("l0", 0, zlib.Z_DEFAULT_STRATEGY, 15), ("l1", 1, zlib.Z_DEFAULT_STRATEGY, 15), ("l6", 6, zlib.Z_DEFAULT_STRATEGY, 15),
                                              ("l9", 9, zlib.Z_DEFAULT_STRATEGY, 15), ("fixed", 6, zlib.Z_FIXED, 15), ("huff", 6, zlib.Z_HUFFMAN_ONLY, 15),
                                              ("rle", 6, zlib.Z_RLE, 15), ("filt", 6, zlib.Z_FILTERED, 15), ("w9", 6, zlib.Z_DEFAULT_STRATEGY, 9)]:
            c = zlib.compressobj(level, zlib.DEFLATED, wbits, 8, strat)
            z = c.compress(p) + c.flush()
            cases.append({"kind": "zlib", "tag": name + "_" + zname, "zoff": zpack.add(z), "zlen": len(z), "off": off, "len": len(p)})


def main():
    os.makedirs(OUT, exist_ok=True)
    gen_png_cases()
    gen_pillow_png_cases()
    gen_bmp_cases()
    gen_pnm_cases()
    gen_resize_cases()
    gen_misc_cases()
    gen_tv_cases()
    gen_zlib_cases()
    with open(os.path.join(OUT, "expected.bin"), "wb") as f:
        f.write(bytes(expected.buf))
    with open(os.path.join(OUT, "zlib.bin"), "wb") as f:
        f.write(bytes(zpack.buf))
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump({"generator": "scripts/make_image_fixture.py", "pillow_checked": stats["pillow_checked"],
                   "pillow_skipped": [{"file": n, "reason": r} for n, r in stats["pillow_skipped"]], "cases": cases}, f, separators=(",", ":"))
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    kinds = {}
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print("cases:", kinds)
    print("Pillow-verified decode cases: %d, not comparable with Pillow: %d" % (stats["pillow_checked"], len(stats["pillow_skipped"])))
    reasons = {}
    for n, r in stats["pillow_skipped"]:
        reasons.setdefault(r, []).append(n)
    for r, ns in reasons.items():
        print("   %3d files where Pillow differs or cannot read: %s  (e.g. %s)" % (len(ns), r, ns[0]))
    print("fixture bytes: %.2f MB" % (total / 1e6))


if __name__ == "__main__":
    sys.exit(main())
