#!/usr/bin/env python3
"""Fixtures for tests/test_jpeg.cpp (io/jpeg.cpp), checked against real libjpeg-turbo through Pillow.

Needs the reference venv (Pillow, numpy):   /opt/aic_ref/bin/python scripts/make_jpeg_fixture.py [options]

  (no option)        writes the small committed fixture set to tests/data/jpeg/ : name.jpg + name.ppm/.pgm (what Pillow
                     decodes, i.e. the bit-exact reference) + manifest.json. A few files also get name.s2/.s4/.s8 references
                     (Pillow's Image.draft(), i.e. libjpeg's scaled IDCT decode).
  --corpus DIR [N]   writes a larger random corpus (default 400 cases, mostly up to 300x200 pixels, a few up to 1500x1000;
                     --seed S changes the random draw) in the same layout; compare it offline with
                       AIC_JPEG_CORPUS=DIR sh scripts/run_tests.sh test_jpeg
  --bench DIR        writes 12 MP photo-like files (4000x3000 baseline 4:2:0, progressive, 4:4:4) for timing the decoder:
                       AIC_JPEG_BENCH=DIR sh scripts/run_tests.sh test_jpeg

Why a hand-written encoder as well as Pillow: Pillow can only write 4:4:4 / 4:2:2 / 4:2:0, interleaved baseline or the one
libjpeg progressive script. The decoder has to cope with everything the standard allows, so the Jpeg class below produces
4:4:0, 4:1:1, any sampling factors, Adobe RGB / YCCK, 16-bit quantisation tables, SOF1, non-interleaved scans, restart
intervals, redefined Huffman tables and arbitrary progressive scan scripts. The files it writes are not trusted blindly:
the expected pixels always come from Pillow decoding the very same bytes with libjpeg-turbo.
"""
import argparse
import io
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DEFAULT = os.path.join(HERE, "..", "tests", "data", "jpeg")

ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14,
          21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60,
          61, 54, 47, 55, 62, 63]  # zigzag index -> natural position
LUMA_Q = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51,
          87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120,
          101, 72, 92, 95, 98, 112, 100, 103, 99]
CHROMA_Q = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99,
            99, 99, 99, 99] + [99] * 32


def quality_table(base, quality, sixteen_bit=False):
    """libjpeg's jpeg_quality_scaling, natural order."""
    scale = 5000 // quality if quality < 50 else 200 - quality * 2
    hi = 65535 if sixteen_bit else 255
    return [int(min(max((v * scale + 50) // 100, 1), hi)) for v in base]


# ---------------------------------------------------------------------------------------------------------- DCT
# orthonormal 8-point DCT-II matrix: C[k][n] = a(k) cos((2n+1) k pi / 16), a(0)=sqrt(1/8), a(k>0)=sqrt(2/8)
_C = np.array([[(math.sqrt(1 / 8) if k == 0 else math.sqrt(2 / 8)) * math.cos((2 * n + 1) * k * math.pi / 16)
                for n in range(8)] for k in range(8)])


def fdct_blocks(plane):
    """plane (H, W) float, H and W multiples of 8 -> (H/8, W/8, 64) float DCT coefficients, natural order."""
    h, w = plane.shape
    b = plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3) - 128.0
    c = np.einsum("ij,abjk,lk->abil", _C, b, _C)
    return c.reshape(h // 8, w // 8, 64)


# ------------------------------------------------------------------------------------------------- Huffman
def std_tables():
    """The Annex K Huffman tables as libjpeg writes them (taken from a Pillow-written file)."""
    b = io.BytesIO()
    Image.new("RGB", (16, 16), (90, 80, 70)).save(b, "JPEG", quality=75)
    data = b.getvalue()
    tables = {}
    p = 2
    while p < len(data):
        m = data[p + 1]
        ln = struct.unpack(">H", data[p + 2:p + 4])[0]
        if m == 0xC4:
            seg = data[p + 4:p + 2 + ln]
            while seg:
                tc, th = seg[0] >> 4, seg[0] & 15
                counts = list(seg[1:17])
                n = sum(counts)
                tables[("ac" if tc else "dc", th)] = (counts, list(seg[17:17 + n]))
                seg = seg[17 + n:]
        if m == 0xDA:
            break
        p += 2 + ln
    return tables


def gen_optimal_table(freq):
    """jchuff.c jpeg_gen_optimal_table: freq is a dict symbol -> count; returns (counts[16], symbols)."""
    f = [0] * 257
    for s, c in freq.items():
        f[s] = c
    f[256] = 1
    codesize = [0] * 257
    others = [-1] * 257
    while True:
        c1 = -1
        v = 1 << 60
        for i in range(257):
            if f[i] and f[i] <= v:
                v = f[i]
                c1 = i
        c2 = -1
        v = 1 << 60
        for i in range(257):
            if f[i] and f[i] <= v and i != c1:
                v = f[i]
                c2 = i
        if c2 < 0:
            break
        f[c1] += f[c2]
        f[c2] = 0
        codesize[c1] += 1
        while others[c1] >= 0:
            c1 = others[c1]
            codesize[c1] += 1
        others[c1] = c2
        codesize[c2] += 1
        while others[c2] >= 0:
            c2 = others[c2]
            codesize[c2] += 1
    bits = [0] * 33
    for i in range(257):
        if codesize[i]:
            bits[codesize[i]] += 1
    for i in range(32, 16, -1):
        while bits[i] > 0:
            j = i - 2
            while bits[j] == 0:
                j -= 1
            bits[i] -= 2
            bits[i - 1] += 1
            bits[j + 1] += 2
            bits[j] -= 1
    i = 16
    while bits[i] == 0:
        i -= 1
    bits[i] -= 1  # drop the reserved all-ones pseudo symbol 256
    symbols = []
    for ln in range(1, 33):
        for j in range(256):
            if codesize[j] == ln:
                symbols.append(j)
    return bits[1:17], symbols


def code_map(counts, symbols):
    """symbol -> (code, length)"""
    m = {}
    code = 0
    k = 0
    for ln in range(1, 17):
        for _ in range(counts[ln - 1]):
            m[symbols[k]] = (code, ln)
            code += 1
            k += 1
        code <<= 1
    return m


class BitWriter:
    def __init__(self):
        self.out = bytearray()
        self.acc = 0
        self.n = 0

    def put(self, val, nbits):
        if nbits == 0:
            return
        self.acc = (self.acc << nbits) | (val & ((1 << nbits) - 1))
        self.n += nbits
        while self.n >= 8:
            b = (self.acc >> (self.n - 8)) & 0xFF
            self.out.append(b)
            if b == 0xFF:
                self.out.append(0)
            self.n -= 8
        self.acc &= (1 << self.n) - 1

    def align(self):
        if self.n:
            self.put((1 << (8 - self.n)) - 1, 8 - self.n)


def bitlen(v):
    return int(v).bit_length()


# ------------------------------------------------------------------------------------------------ encoder
class Comp:
    def __init__(self, cid, h, v, tq, dc_tid=0, ac_tid=0):
        self.id, self.h, self.v, self.tq, self.dc_tid, self.ac_tid = cid, h, v, tq, dc_tid, ac_tid
        self.coef = None  # (mcus_y * v, mcus_x * h, 64) int, natural order, padded MCU grid


class Jpeg:
    """A JPEG frame: component planes in, quantised coefficients out, scan scripts and marker layout under full control."""

    def __init__(self, planes, samp, qtables, ids=None, tqs=None, progressive=False, sof=None, sixteen_bit_dqt=False):
        # planes: list of float arrays (H, W) at full resolution (0..255); samp: [(h, v)...]; qtables: {tq: natural list};
        # tqs: quantisation table per component (default: table 0 for the first, 1 for the others)
        self.H, self.W = planes[0].shape
        self.progressive = progressive
        self.sof = sof if sof is not None else (0xC2 if progressive else 0xC0)
        self.sixteen = sixteen_bit_dqt
        self.hmax = max(h for h, v in samp)
        self.vmax = max(v for h, v in samp)
        self.mcus_x = -(-self.W // (8 * self.hmax))
        self.mcus_y = -(-self.H // (8 * self.vmax))
        self.qtables = qtables
        ids = ids or list(range(1, len(planes) + 1))
        tqs = tqs or [0 if i == 0 or len(qtables) == 1 else 1 for i in range(len(planes))]
        self.comps = []
        for pl, (h, v), cid, tq in zip(planes, samp, ids, tqs):
            c = Comp(cid, h, v, tq, dc_tid=tq, ac_tid=tq)  # Huffman slot = quantisation slot: luma 0, chroma 1
            c.coef = self._quantise(pl, h, v, qtables[tq])
            self.comps.append(c)
        self.app = []       # raw segments (marker bytes included) after SOI
        self.dri = 0
        self.scans = None   # list of dicts
        self.std = None
        self.optimize = False
        self.trailer = b""

    def comp_dims(self, c):
        """real block grid of a component"""
        cw = -(-self.W * c.h // self.hmax)
        ch = -(-self.H * c.v // self.vmax)
        return -(-ch // 8), -(-cw // 8)  # (hb, wb)

    def _quantise(self, plane, h, v, q):
        PW, PH = self.mcus_x * 8 * self.hmax, self.mcus_y * 8 * self.vmax
        p = np.pad(plane, ((0, PH - self.H), (0, PW - self.W)), mode="edge")
        fy, fx = self.vmax / v, self.hmax / h
        ch, cw = self.mcus_y * v * 8, self.mcus_x * h * 8
        if fy == int(fy) and fx == int(fx):
            fy, fx = int(fy), int(fx)
            sm = p.reshape(ch, fy, cw, fx).mean(axis=(1, 3))
        else:  # fractional ratios (only used for files that must be rejected): nearest neighbour
            yi = np.minimum((np.arange(ch) * fy).astype(int), PH - 1)
            xi = np.minimum((np.arange(cw) * fx).astype(int), PW - 1)
            sm = p[yi][:, xi]
        d = fdct_blocks(sm)
        return np.rint(d / np.array(q, dtype=float)).astype(np.int32)

    # -------- blocks of a scan, in coding order, as (comp_index, by, bx) grouped per MCU
    def mcus(self, comp_idx):
        if len(comp_idx) == 1:
            c = self.comps[comp_idx[0]]
            hb, wb = self.comp_dims(c)
            for by in range(hb):
                for bx in range(wb):
                    yield [(comp_idx[0], by, bx)]
        else:
            for my in range(self.mcus_y):
                for mx in range(self.mcus_x):
                    m = []
                    for ci in comp_idx:
                        c = self.comps[ci]
                        for v in range(c.v):
                            for h in range(c.h):
                                m.append((ci, my * c.v + v, mx * c.h + h))
                    yield m

    # -------- scan encoders produce ops: ("H", table_key, symbol) | ("B", value, nbits) | ("R",) restart boundary
    def scan_ops(self, sc):
        ops = []
        comp_idx = sc["comps"]
        ss, se, ah, al = sc.get("ss", 0), sc.get("se", 63), sc.get("ah", 0), sc.get("al", 0)
        dc_key = lambda ci: ("dc", self.comps[ci].dc_tid)
        ac_key = lambda ci: ("ac", self.comps[ci].ac_tid)
        pred = {ci: 0 for ci in comp_idx}
        eobrun = [0]
        be = []  # buffered correction bits belonging to the pending EOB run

        def emit_eobrun():
            if eobrun[0] > 0:
                t = eobrun[0]
                nb = t.bit_length() - 1
                ops.append(("H", ac_key(comp_idx[0]), nb << 4))
                if nb:
                    ops.append(("B", t & ((1 << nb) - 1), nb))
                eobrun[0] = 0
            for b in be:
                ops.append(("B", b, 1))
            be.clear()

        n_mcu = 0
        for mcu in self.mcus(comp_idx):
            if self.dri and n_mcu and n_mcu % self.dri == 0:
                if self.progressive and ss > 0:
                    emit_eobrun()
                ops.append(("R",))
                pred = {ci: 0 for ci in comp_idx}
            n_mcu += 1
            for (ci, by, bx) in mcu:
                blk = self.comps[ci].coef[by, bx]
                if not self.progressive:
                    d = int(blk[0]) - pred[ci]
                    pred[ci] = int(blk[0])
                    nb = bitlen(abs(d))
                    ops.append(("H", dc_key(ci), nb))
                    if nb:
                        ops.append(("B", (d if d >= 0 else d - 1) & ((1 << nb) - 1), nb))
                    r = 0
                    for k in range(1, 64):
                        v = int(blk[ZIGZAG[k]])
                        if v == 0:
                            r += 1
                            continue
                        while r > 15:
                            ops.append(("H", ac_key(ci), 0xF0))
                            r -= 16
                        nb = bitlen(abs(v))
                        ops.append(("H", ac_key(ci), (r << 4) | nb))
                        ops.append(("B", (v if v >= 0 else v - 1) & ((1 << nb) - 1), nb))
                        r = 0
                    if r > 0:
                        ops.append(("H", ac_key(ci), 0x00))
                elif ss == 0 and ah == 0:  # DC first
                    t = int(blk[0]) >> al
                    d = t - pred[ci]
                    pred[ci] = t
                    nb = bitlen(abs(d))
                    ops.append(("H", dc_key(ci), nb))
                    if nb:
                        ops.append(("B", (d if d >= 0 else d - 1) & ((1 << nb) - 1), nb))
                elif ss == 0:  # DC refinement
                    ops.append(("B", (int(blk[0]) >> al) & 1, 1))
                elif ah == 0:  # AC first
                    r = 0
                    for k in range(ss, se + 1):
                        v = int(blk[ZIGZAG[k]])
                        a = abs(v) >> al
                        if a == 0:
                            r += 1
                            continue
                        emit_eobrun()
                        while r > 15:
                            ops.append(("H", ac_key(ci), 0xF0))
                            r -= 16
                        nb = bitlen(a)
                        ops.append(("H", ac_key(ci), (r << 4) | nb))
                        ops.append(("B", (a if v >= 0 else ~a) & ((1 << nb) - 1), nb))
                        r = 0
                    if r > 0:
                        eobrun[0] += 1
                        if eobrun[0] == 0x7FFF:
                            emit_eobrun()
                else:  # AC refinement (jcphuff.c encode_mcu_AC_refine)
                    absv = [0] * 64
                    eob = 0
                    for k in range(ss, se + 1):
                        absv[k] = abs(int(blk[ZIGZAG[k]])) >> al
                        if absv[k] == 1:
                            eob = k
                    r = 0
                    br = []
                    for k in range(ss, se + 1):
                        t = absv[k]
                        if t == 0:
                            r += 1
                            continue
                        while r > 15 and k <= eob:
                            emit_eobrun()
                            ops.append(("H", ac_key(ci), 0xF0))
                            r -= 16
                            for b in br:
                                ops.append(("B", b, 1))
                            br = []
                        if t > 1:
                            br.append(t & 1)
                            continue
                        emit_eobrun()
                        ops.append(("H", ac_key(ci), (r << 4) | 1))
                        ops.append(("B", 0 if int(blk[ZIGZAG[k]]) < 0 else 1, 1))
                        for b in br:
                            ops.append(("B", b, 1))
                        br = []
                        r = 0
                    if r > 0 or br:
                        eobrun[0] += 1
                        be.extend(br)
                        if eobrun[0] == 0x7FFF or len(be) > 900 - 63:
                            emit_eobrun()
        if self.progressive and ss > 0:
            emit_eobrun()
        return ops

    # -------- file assembly
    def seg(self, marker, payload):
        return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload

    def dht_seg(self, tables):
        payload = b""
        for (cls, tid), (counts, symbols) in sorted(tables.items()):
            payload += bytes([(1 if cls == "ac" else 0) << 4 | tid]) + bytes(counts) + bytes(symbols)
        return self.seg(0xC4, payload)

    def build(self):
        out = bytearray(b"\xff\xd8")
        for a in self.app:
            out += a
        for tq, q in sorted(self.qtables.items()):
            if self.sixteen:
                out += self.seg(0xDB, bytes([0x10 | tq]) + b"".join(struct.pack(">H", q[ZIGZAG[i]]) for i in range(64)))
            else:
                out += self.seg(0xDB, bytes([tq]) + bytes(q[ZIGZAG[i]] for i in range(64)))
        sof = struct.pack(">BHHB", 8, self.H, self.W, len(self.comps))
        for c in self.comps:
            sof += bytes([c.id, c.h << 4 | c.v, c.tq])
        out += self.seg(self.sof, sof)
        if self.dri:
            out += self.seg(0xDD, struct.pack(">H", self.dri))
        scans = self.scans or [{"comps": list(range(len(self.comps)))}]
        std = self.std if self.std is not None else (not self.progressive and not self.optimize)
        if std:
            out += self.dht_seg(std_tables())
        for sc in scans:
            for tq, q in sorted(sc.get("dqt", {}).items()):  # a table redefined between scans (libjpeg latches it per component)
                out += self.seg(0xDB, bytes([tq]) + bytes(q[ZIGZAG[i]] for i in range(64)))
            ops = self.scan_ops(sc)
            if std:
                tables = std_tables()
            else:
                freq = {}
                for o in ops:
                    if o[0] == "H":
                        freq.setdefault(o[1], {})
                        freq[o[1]][o[2]] = freq[o[1]].get(o[2], 0) + 1
                tables = {k: gen_optimal_table(v) for k, v in freq.items()}
                out += self.dht_seg(tables)
            maps = {k: code_map(*v) for k, v in tables.items()}
            sos = bytes([len(sc["comps"])])
            for ci in sc["comps"]:
                c = self.comps[ci]
                sos += bytes([c.id, c.dc_tid << 4 | c.ac_tid])
            sos += bytes([sc.get("ss", 0), sc.get("se", 63), sc.get("ah", 0) << 4 | sc.get("al", 0)])
            out += self.seg(0xDA, sos)
            bw = BitWriter()
            rst = 0
            for o in ops:
                if o[0] == "H":
                    code, ln = maps[o[1]][o[2]]
                    bw.put(code, ln)
                elif o[0] == "B":
                    bw.put(o[1], o[2])
                else:
                    bw.align()
                    bw.out += bytes([0xFF, 0xD0 + (rst & 7)])
                    rst += 1
            bw.align()
            out += bw.out
        out += b"\xff\xd9" + self.trailer
        return bytes(out)


def progressive_script(ncomp, kind="libjpeg"):
    """Scan scripts. 'libjpeg' is jpeg_simple_progression for 3 components (and its grayscale form)."""
    if ncomp == 1:
        if kind == "libjpeg":
            return [dict(comps=[0], ss=0, se=0, ah=0, al=1), dict(comps=[0], ss=1, se=5, ah=0, al=2),
                    dict(comps=[0], ss=6, se=63, ah=0, al=2), dict(comps=[0], ss=1, se=63, ah=2, al=1),
                    dict(comps=[0], ss=0, se=0, ah=1, al=0), dict(comps=[0], ss=1, se=63, ah=1, al=0)]
    allc = list(range(ncomp))
    if kind == "libjpeg":
        s = [dict(comps=allc, ss=0, se=0, ah=0, al=1), dict(comps=[0], ss=1, se=5, ah=0, al=2)]
        for c in range(ncomp - 1, 0, -1):
            s.append(dict(comps=[c], ss=1, se=63, ah=0, al=1))
        s += [dict(comps=[0], ss=6, se=63, ah=0, al=2), dict(comps=[0], ss=1, se=63, ah=2, al=1),
              dict(comps=allc, ss=0, se=0, ah=1, al=0)]
        for c in range(ncomp - 1, 0, -1):
            s.append(dict(comps=[c], ss=1, se=63, ah=1, al=0))
        s.append(dict(comps=[0], ss=1, se=63, ah=1, al=0))
        return s
    if kind == "spectral":  # spectral selection only, no successive approximation
        s = [dict(comps=allc, ss=0, se=0, ah=0, al=0)]
        for c in range(ncomp):
            s += [dict(comps=[c], ss=1, se=9, ah=0, al=0), dict(comps=[c], ss=10, se=63, ah=0, al=0)]
        return s
    if kind == "deep":  # four-step successive approximation of every band, DC in two refinements, one scan per component
        s = []
        for c in range(ncomp):
            s.append(dict(comps=[c], ss=0, se=0, ah=0, al=3))
        for c in range(ncomp):
            s.append(dict(comps=[c], ss=1, se=63, ah=0, al=3))
        for al in (2, 1, 0):
            for c in range(ncomp):
                s.append(dict(comps=[c], ss=1, se=63, ah=al + 1, al=al))
            for c in range(ncomp):
                s.append(dict(comps=[c], ss=0, se=0, ah=al + 1, al=al))
        return s
    if kind == "mozjpeg_like":  # many bands, DC first without approximation, late DC scan per component
        s = [dict(comps=allc, ss=0, se=0, ah=0, al=0)]
        for c in range(ncomp):
            s.append(dict(comps=[c], ss=1, se=2, ah=0, al=1))
        for c in range(ncomp):
            s.append(dict(comps=[c], ss=3, se=63, ah=0, al=1))
        for c in range(ncomp):
            s.append(dict(comps=[c], ss=1, se=63, ah=1, al=0))
        return s
    raise ValueError(kind)


# ----------------------------------------------------------------------------------------- content, EXIF, helpers
def photo(w, h, rng, noise=5.0):
    """Smooth gradients, a few sharp edges and mild noise: what a camera produces."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    r = 128 + 100 * np.sin(x / 11.0 + 0.3) * np.cos(y / 17.0)
    g = 128 + 90 * np.sin((x + y) / 23.0)
    b = 100 + 120 * (x / max(w, 1)) * (y / max(h, 1))
    a = np.stack([r, g, b], -1)
    a[(x > w * 0.55) & (y > h * 0.4) & (x < w * 0.8) & (y < h * 0.7)] = [230, 40, 40]  # a hard-edged patch
    a += rng.normal(0, noise, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def noise_img(w, h, rng):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def rgb_to_ycc(a):
    a = a.astype(float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128
    return [y, cb, cr]


def exif_app1(orient, big=False, extra_first=False):
    bo = ">" if big else "<"
    entries = []
    if extra_first:  # an unrelated tag in front of the orientation: ImageWidth (LONG)
        entries.append(struct.pack(bo + "HHII", 0x0100, 4, 1, 640))
    entries.append(struct.pack(bo + "HHI", 0x0112, 3, 1) + struct.pack(bo + "H", orient) + b"\x00\x00")
    tiff = (b"MM\x00*" if big else b"II*\x00") + struct.pack(bo + "I", 8)
    ifd = struct.pack(bo + "H", len(entries)) + b"".join(entries) + struct.pack(bo + "I", 0)
    return b"\xff\xe1" + struct.pack(">H", 2 + 6 + len(tiff) + len(ifd)) + b"Exif\x00\x00" + tiff + ifd


def app_seg(marker, payload):
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


JFIF = app_seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")


def adobe(transform):
    return app_seg(0xEE, b"Adobe\x00\x64\x00\x00\x00\x00" + bytes([transform]))


def pil_encode(im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", **kw)
    return b.getvalue()


def make(im, samp=None, q=85, qtabs=None, **kw):
    """Hand encoder front end for a PIL image (RGB -> YCbCr planes, L -> one plane) -> Jpeg."""
    a = np.asarray(im)
    sixteen = kw.get("sixteen_bit_dqt", False)
    if a.ndim == 2:
        planes = [a.astype(float)]
        samp = samp or [(1, 1)]
        qt = {0: quality_table(LUMA_Q, q, sixteen)}
    else:
        planes = rgb_to_ycc(a)
        samp = samp or [(2, 2), (1, 1), (1, 1)]
        qt = {0: quality_table(LUMA_Q, q, sixteen), 1: quality_table(CHROMA_Q, q, sixteen)}
    return Jpeg(planes, samp, qtabs or qt, **kw)


# --------------------------------------------------------------------------------------------- reference decode
def decode_ref(data, scale=1):
    """Pillow = libjpeg-turbo: the pixels the C++ decoder must reproduce (CMYK is converted like Image.convert('RGB'))."""
    im = Image.open(io.BytesIO(data))
    if scale > 1:
        w, h = im.size
        im.draft("RGB" if im.mode != "L" else "L", (max(w // scale, 1), max(h // scale, 1)))
        # draft() picks the largest scale that keeps the requested size: for tiny images that can be a smaller one than asked
        if im.size != (-(-w // scale), -(-h // scale)) or im.decoderconfig[0] != scale:
            return None
    im.load()
    if im.mode == "CMYK":
        im = im.convert("RGB")
    return np.asarray(im)


def write_ppm(path, a):
    h, w = a.shape[:2]
    with open(path, "wb") as f:
        f.write((b"P6" if a.ndim == 3 else b"P5") + b" %d %d 255\n" % (w, h))
        f.write(np.ascontiguousarray(a).tobytes())


class Writer:
    def __init__(self, outdir):
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.entries = []
        self.names = set()

    def add(self, name, data, scales=(), kind="", orientation=1, note=""):
        assert name not in self.names, name
        self.names.add(name)
        ref = decode_ref(data)
        ext = "ppm" if ref.ndim == 3 else "pgm"
        with open(os.path.join(self.outdir, name + ".jpg"), "wb") as f:
            f.write(data)
        write_ppm(os.path.join(self.outdir, f"{name}.{ext}"), ref)
        e = {"name": name, "jpg": name + ".jpg", "ref": f"{name}.{ext}", "scale": 1, "width": int(ref.shape[1]),
             "height": int(ref.shape[0]), "channels": int(ref.shape[2]) if ref.ndim == 3 else 1, "orientation": orientation,
             "kind": kind}
        if note:
            e["note"] = note
        self.entries.append(e)
        for s in scales:
            r = decode_ref(data, s)
            if r is None:
                continue
            e2 = dict(e)
            e2["name"] = f"{name}@{s}"
            e2["ref"] = f"{name}.s{s}.{ext}"
            e2["scale"] = s
            e2["width"], e2["height"] = int(r.shape[1]), int(r.shape[0])
            write_ppm(os.path.join(self.outdir, e2["ref"]), r)
            self.entries.append(e2)

    def add_reject(self, name, data, note, try_pillow=True):
        """A file the decoder must refuse with std::runtime_error. Records whether Pillow refuses it too."""
        assert name not in self.names, name
        self.names.add(name)
        with open(os.path.join(self.outdir, name + ".jpg"), "wb") as f:
            f.write(data)
        pillow = "not tried"
        if try_pillow:
            try:
                decode_ref(data)
                pillow = "accepts"
            except Exception:
                pillow = "rejects"
        self.entries.append({"name": name, "jpg": name + ".jpg", "expect": "error", "kind": "reject", "note": note,
                             "pillow": pillow})

    def finish(self):
        with open(os.path.join(self.outdir, "manifest.json"), "w") as f:
            json.dump({"cases": self.entries}, f, indent=1)
        total = sum(os.path.getsize(os.path.join(self.outdir, n)) for n in os.listdir(self.outdir))
        print(f"{len(self.entries)} cases, {total / 1024:.0f} KiB in {self.outdir}")


def segments(data):
    """[(marker, offset, total_length)] of the header segments up to and including the first SOS."""
    out = []
    p = 2
    while p + 4 <= len(data) and data[p] == 0xFF:
        m = data[p + 1]
        ln = struct.unpack(">H", data[p + 2:p + 4])[0]
        out.append((m, p, 2 + ln))
        if m == 0xDA:
            break
        p += 2 + ln
    return out


def drop_segments(data, markers):
    out = bytearray(data[:2])
    last = 2
    for m, off, ln in segments(data):
        if m in markers:
            out += data[last:off]
            last = off + ln
    out += data[last:]
    return bytes(out)


def patch(data, offset, new):
    return data[:offset] + bytes(new) + data[offset + len(new):]


def seg_offset(data, marker, nth=0):
    return [off for m, off, ln in segments(data) if m == marker][nth]


def rejects(wr, rng):
    ph = photo(48, 40, rng)
    base = make(ph, q=80).build()
    base_restart = make(ph, q=80)
    base_restart.dri = 3
    base_restart = base_restart.build()
    prog = make(ph, q=80, progressive=True)
    prog.scans = progressive_script(3)
    prog = prog.build()
    sof = seg_offset(base, 0xC0)
    sos = seg_offset(base, 0xDA)
    wr.add_reject("rej_arithmetic_sof9", patch(base, sof + 1, [0xC9]), "arithmetic coding (SOF9)")
    wr.add_reject("rej_arithmetic_sof10_progressive", patch(prog, seg_offset(prog, 0xC2) + 1, [0xCA]), "arithmetic progressive (SOF10)")
    wr.add_reject("rej_lossless_sof3", patch(base, sof + 1, [0xC3]), "lossless (SOF3)")
    wr.add_reject("rej_hierarchical_sof5", patch(base, sof + 1, [0xC5]), "differential sequential (SOF5)")
    wr.add_reject("rej_12bit", patch(base, sof + 4, [12]), "12-bit precision")
    wr.add_reject("rej_no_dht", drop_segments(base, {0xC4}), "no Huffman tables")
    wr.add_reject("rej_no_dqt", drop_segments(base, {0xDB}), "no quantisation tables")
    wr.add_reject("rej_quant_slot_undefined", patch(base, sof + 4 + 6 + 3 * 1 + 2, [2]), "component uses quantisation table 2, never defined")
    wr.add_reject("rej_huffman_slot_undefined", patch(base, sos + 6, [0x33]), "scan selects Huffman tables 3, never defined")
    wr.add_reject("rej_reserved_marker", base[:2] + b"\xff\x02" + base[2:], "reserved marker FF02 in the header")
    wr.add_reject("rej_junk_in_header", base[:2] + b"\x00\x00\x00" + base[2:], "non-marker bytes between header segments", try_pillow=True)
    wr.add_reject("rej_no_soi", b"\x00" + base[1:], "no SOI")
    wr.add_reject("rej_empty", b"", "empty input", try_pillow=False)
    wr.add_reject("rej_one_byte", b"\xff", "one byte", try_pillow=False)
    wr.add_reject("rej_only_soi", b"\xff\xd8", "SOI only", try_pillow=False)
    wr.add_reject("rej_only_soi_eoi", b"\xff\xd8\xff\xd9", "SOI EOI", try_pillow=False)
    wr.add_reject("rej_not_a_jpeg", b"\x89PNG\r\n\x1a\n" + bytes(100), "a PNG header", try_pillow=False)
    wr.add_reject("rej_zero_width", patch(base, sof + 7, [0, 0]), "width 0")
    wr.add_reject("rej_zero_height", patch(base, sof + 5, [0, 0]), "height 0 (DNL)")
    wr.add_reject("rej_two_components", patch(base, sof + 9, [2]), "2 components")
    wr.add_reject("rej_five_components", patch(base, sof + 9, [5]), "5 components")
    wr.add_reject("rej_duplicate_sof", base[:sof] + base[sof:sof + 2 + struct.unpack(">H", base[sof + 2:sof + 4])[0]] + base[sof:], "two SOF segments")
    wr.add_reject("rej_sos_unknown_component", patch(base, sos + 5, [99]), "SOS names a component that is not in the frame")
    wr.add_reject("rej_dht_bad_class", patch(base, seg_offset(base, 0xC4) + 4, [0x24]), "DHT with class 2 / id 4")
    wr.add_reject("rej_sof_bad_length", patch(base, sof + 2, [0, 10]), "SOF length does not fit the component count")
    wr.add_reject("rej_segment_past_eof", base[:sof + 2] + b"\xff\xff" + base[sof + 4:sof + 20], "segment length beyond the end of the file")
    # unsupported sampling
    j = make(ph, samp=[(3, 1), (2, 1), (2, 1)], q=80)
    wr.add_reject("rej_fractional_sampling", j.build(), "luma 3x1 with chroma 2x1: libjpeg cannot upsample it either")
    j = make(ph, samp=[(2, 2), (2, 2), (2, 2)], q=80)
    wr.add_reject("rej_mcu_12_blocks", j.build(), "12 blocks in an interleaved MCU (limit 10)")
    # truncation
    n = len(base)
    wr.add_reject("rej_truncated_baseline_50", base[: sos + (n - sos) // 2], "baseline cut in the middle of the scan")
    wr.add_reject("rej_truncated_baseline_90", base[: sos + (n - sos) * 9 // 10], "baseline cut near the end")
    wr.add_reject("rej_truncated_after_sos", base[: sos + 14], "scan header and nothing else")
    wr.add_reject("rej_truncated_restart", base_restart[: len(base_restart) * 3 // 4], "baseline with restart markers, cut")
    wr.add_reject("rej_truncated_progressive_50", prog[: len(prog) // 2], "progressive cut in the middle")
    # progressive that ends before every coefficient is refined (policy: reject; Pillow returns the blurry image)
    scans = [m for m, off, ln in segments(prog)]
    j = make(ph, q=80, progressive=True)
    j.scans = progressive_script(3)[:-1]
    wr.add_reject("rej_progressive_missing_last_scan", j.build(), "last refinement scan missing: image would be damaged")
    j = make(ph, q=80, progressive=True)
    j.scans = progressive_script(3)[:1]
    wr.add_reject("rej_progressive_dc_only", j.build(), "only the DC scan present")
    j = make(ph, q=80)
    j.scans = [dict(comps=[0]), dict(comps=[1])]
    wr.add_reject("rej_missing_component_scan", j.build(), "baseline with a scan missing for the third component")
    # restart marker with the wrong number (libjpeg resynchronises; this decoder refuses)
    rs = bytearray(base_restart)
    i = base_restart.index(b"\xff\xd0", sos)
    rs[i + 1] = 0xD3
    wr.add_reject("rej_wrong_restart_number", bytes(rs), "RST0 replaced by RST3")
    # dimension bombs: a few bytes claiming a huge image
    wr.add_reject("rej_dims_65535x65535", patch(base, sof + 5, [0xFF, 0xFF, 0xFF, 0xFF]), "4.3 gigapixel claim", try_pillow=False)
    wr.add_reject("rej_dims_12000x12000_tiny_file", patch(base, sof + 5, struct.pack(">HH", 12000, 12000)),
                  "144 MP (inside max_pixels) claimed by a 1 KB file", try_pillow=False)
    # entropy data that is not a Huffman stream: sixteen 1-bits in a row is not a code of the standard tables
    g = bytearray(base[:sos + 14])
    g += b"\xff\x00" * ((len(base) - sos - 14) // 2) + b"\xff\xd9"
    wr.add_reject("rej_invalid_huffman_code", bytes(g), "scan data of all one-bits (no such Huffman code)", try_pillow=False)


# ------------------------------------------------------------------------------------------ the committed set
def committed(wr):
    rng = np.random.default_rng(20240607)
    ph = photo(64, 48, rng)
    # --- Pillow: every quality, subsampling and mode
    for q in (5, 50, 75, 95, 100):
        wr.add(f"pil_q{q}", pil_encode(ph, quality=q), scales=(2, 8) if q in (50, 95) else (), kind="quality")
    for name, sub in (("444", 0), ("422", 1), ("420", 2)):
        wr.add(f"pil_sub{name}", pil_encode(ph, quality=80, subsampling=sub), scales=(2, 4, 8), kind="subsampling")
        wr.add(f"pil_prog_sub{name}", pil_encode(ph, quality=80, subsampling=sub, progressive=True), scales=(2, 4),
               kind="progressive")
    wr.add("pil_optimize", pil_encode(ph, quality=75, optimize=True), kind="optimize")
    wr.add("pil_prog_opt_q100", pil_encode(ph, quality=100, progressive=True, optimize=True), kind="progressive")
    wr.add("pil_prog_q5", pil_encode(ph, quality=5, progressive=True), kind="progressive")
    g = ph.convert("L")
    wr.add("pil_gray", pil_encode(g, quality=85), scales=(2, 4, 8), kind="gray")
    wr.add("pil_gray_prog", pil_encode(g, quality=85, progressive=True), kind="gray")
    wr.add("pil_cmyk", pil_encode(ph.convert("CMYK"), quality=90), scales=(2, 8), kind="cmyk")
    wr.add("pil_cmyk_prog", pil_encode(ph.convert("CMYK"), quality=90, progressive=True), kind="cmyk")
    # --- noise: every coefficient busy, largest magnitudes, long Huffman codes
    nz = noise_img(40, 32, rng)
    for q in (25, 75, 100):
        wr.add(f"noise_q{q}", pil_encode(nz, quality=q, optimize=(q == 75)), scales=(2, 4) if q == 75 else (), kind="noise")
    wr.add("noise_prog_q90", pil_encode(nz, quality=90, progressive=True), kind="noise")
    wr.add("noise_gray_q100", pil_encode(nz.convert("L"), quality=100), kind="noise")
    # --- odd sizes
    for (w, h) in ((1, 1), (7, 7), (17, 33), (16, 16), (100, 1), (1, 100), (9, 9), (2, 2), (33, 17), (3, 130)):
        im = photo(w, h, rng)
        wr.add(f"size_{w}x{h}", pil_encode(im, quality=90),
               scales=(2, 8) if (w, h) in ((17, 33), (7, 7), (1, 1)) else (), kind="size")
        wr.add(f"size_{w}x{h}_444_prog", pil_encode(im, quality=90, subsampling=0, progressive=True), kind="size")
    # --- EXIF orientation 1..8, both byte orders
    for o in range(1, 9):
        ex = Image.Exif()
        ex[0x0112] = o
        wr.add(f"exif_{o}_pillow", pil_encode(photo(24, 16, rng), quality=85, exif=ex), kind="exif", orientation=o)
        j = make(photo(24, 16, rng), q=85)
        j.app = [JFIF, exif_app1(o, big=(o % 2 == 0), extra_first=(o > 4))]
        wr.add(f"exif_{o}_{'MM' if o % 2 == 0 else 'II'}", j.build(), kind="exif", orientation=o)
    j = make(photo(24, 16, rng), q=85)
    j.app = [exif_app1(9)]
    wr.add("exif_invalid_value", j.build(), kind="exif", orientation=1)  # out of range: reported as 1
    # --- restart intervals
    p2 = photo(70, 50, rng)
    for sub in (0, 1, 2):
        wr.add(f"pil_restart_blocks_sub{sub}", pil_encode(p2, quality=80, subsampling=sub, restart_marker_blocks=3), kind="restart")
        wr.add(f"pil_restart_rows_sub{sub}", pil_encode(p2, quality=80, subsampling=sub, restart_marker_rows=1), kind="restart")
    wr.add("pil_restart_prog", pil_encode(p2, quality=80, progressive=True, restart_marker_blocks=2), kind="restart")
    wr.add("pil_restart_gray", pil_encode(p2.convert("L"), quality=80, restart_marker_blocks=1), kind="restart")
    for dri in (1, 2, 5, 11):
        j = make(p2, q=80)
        j.dri = dri
        wr.add(f"hand_restart_{dri}", j.build(), kind="restart")
    # --- sampling factors the Pillow encoder cannot write
    ph2 = photo(61, 45, rng)
    layouts = {
        "440": [(1, 2), (1, 1), (1, 1)],
        "411": [(4, 1), (1, 1), (1, 1)],
        "410": [(4, 2), (1, 1), (1, 1)],
        "422_v2": [(2, 2), (1, 2), (1, 2)],      # chroma h2v1
        "420_h1v2": [(2, 2), (2, 1), (2, 1)],    # chroma h1v2 (fancy)
        "luma_small": [(1, 1), (2, 2), (2, 2)],  # luma upsampled from a smaller grid
        "mixed": [(2, 2), (1, 1), (2, 1)],
        "wide": [(4, 1), (2, 1), (1, 1)],
        "int3x1": [(3, 1), (1, 1), (1, 1)],
        "int2x4": [(2, 4), (1, 1), (1, 1)],
        "taller": [(1, 3), (1, 1), (1, 1)],
    }
    for name, samp in layouts.items():
        for prog in (False, True):
            j = make(ph2, samp=samp, q=85, progressive=prog)
            if prog:
                j.scans = progressive_script(3)
            wr.add(f"samp_{name}{'_prog' if prog else ''}", j.build(),
                   scales=(2, 4) if not prog and name in ("440", "411", "mixed", "int3x1") else (), kind="sampling")
    for hv in ((2, 2), (4, 4), (1, 3), (3, 1)):
        j = make(ph2.convert("L"), samp=[hv], q=85)
        wr.add(f"gray_samp_{hv[0]}x{hv[1]}", j.build(), kind="sampling")
    j = make(ph2, samp=[(1, 1), (1, 1), (1, 1)], q=60)
    j.scans = [dict(comps=[0]), dict(comps=[1]), dict(comps=[2])]
    wr.add("scans_noninterleaved", j.build(), kind="scans")
    j = make(ph2, q=60)
    j.scans = [dict(comps=[0]), dict(comps=[1, 2])]
    wr.add("scans_y_then_cbcr", j.build(), kind="scans")
    j = make(ph2, q=60)
    j.scans = [dict(comps=[2]), dict(comps=[0]), dict(comps=[1])]
    j.dri = 4
    wr.add("scans_reordered_restart", j.build(), kind="scans")
    # --- table features
    j = make(ph2, q=70, sixteen_bit_dqt=True, qtabs={0: [v * 3 + 200 for v in quality_table(LUMA_Q, 70)],
                                                   1: [v * 5 + 300 for v in quality_table(CHROMA_Q, 70)]})
    wr.add("dqt_16bit", j.build(), kind="tables")
    j = make(ph2, q=80, sof=0xC1)
    wr.add("sof1_extended", j.build(), kind="tables")
    # slot 1 is redefined between the scans of Cb and Cr: each component keeps the table that was current when its scan began
    j = make(ph2, samp=[(1, 1)] * 3, q=80)
    q_b = quality_table(CHROMA_Q, 30)
    j.comps[2].coef = j._quantise(rgb_to_ycc(np.asarray(ph2))[2], 1, 1, q_b)
    j.scans = [dict(comps=[0]), dict(comps=[1]), dict(comps=[2], dqt={1: q_b})]
    wr.add("dqt_redefined_between_scans", j.build(), kind="tables")
    j = make(ph2, q=80)
    j.optimize = True
    j.std = False
    j.scans = [dict(comps=[0]), dict(comps=[1]), dict(comps=[2])]   # three scans, three redefinitions of the same slots
    wr.add("dht_redefined_per_scan", j.build(), kind="tables")
    j = make(ph2, q=80)
    j.optimize = True
    j.std = False
    wr.add("dht_optimal", j.build(), kind="tables")
    # --- colour spaces (the pixel data is plain RGB or CMYK where the file says so: the decoder must not convert it)
    a = np.asarray(ph2).astype(float)
    rgb = [a[..., 0], a[..., 1], a[..., 2]]
    qt = {0: quality_table(LUMA_Q, 90), 1: quality_table(CHROMA_Q, 90)}
    for name, ids, app, samp in (("adobe_rgb", [1, 2, 3], [adobe(0)], [(1, 1)] * 3),
                                 ("adobe_rgb_sub", [1, 2, 3], [adobe(0)], [(2, 2), (1, 1), (1, 1)]),
                                 ("ids_RGB", [ord("R"), ord("G"), ord("B")], [], [(1, 1)] * 3)):
        j = Jpeg(rgb, samp, qt, ids=ids)
        j.app = list(app)
        wr.add(name, j.build(), scales=(2, 4) if "sub" in name or name == "adobe_ycc" else (), kind="colour")
    for name, ids, app in (("adobe_ycc", [1, 2, 3], [adobe(1)]), ("jfif_rgb_ids", [ord("R"), ord("G"), ord("B")], [JFIF]),
                           ("ids_odd_ycc", [7, 8, 9], [])):  # all of these are YCbCr for libjpeg
        j = make(ph2, q=90)
        for c, cid in zip(j.comps, ids):
            c.id = cid
        j.app = list(app)
        wr.add(name, j.build(), scales=(2, 4) if "sub" in name or name == "adobe_ycc" else (), kind="colour")
    cm = np.asarray(ph2.convert("CMYK")).astype(float)
    # Adobe CMYK stores inverted ink (255 = no ink), like Photoshop and Pillow write it
    j = Jpeg([255 - cm[..., i] for i in range(4)], [(1, 1)] * 4, qt, ids=[1, 2, 3, 4], tqs=[0, 0, 0, 0])
    j.app = [adobe(0)]
    wr.add("adobe_cmyk_hand", j.build(), scales=(2, 8), kind="cmyk")
    j = Jpeg([255 - cm[..., i] for i in range(4)], [(2, 2), (1, 1), (1, 1), (2, 2)], qt, ids=[1, 2, 3, 4], tqs=[0, 0, 0, 0])
    j.app = [adobe(0)]
    wr.add("adobe_cmyk_sub_hand", j.build(), scales=(2, 4, 8), kind="cmyk")
    # YCCK: the ink amounts C, M, Y are stored as YCC of (255 - ink), K stays K (inverted like in plain CMYK)
    ycc = rgb_to_ycc((255 - cm[..., :3]).clip(0, 255))
    j = Jpeg(ycc + [255 - cm[..., 3]], [(2, 2), (1, 1), (1, 1), (2, 2)], qt, ids=[1, 2, 3, 4], tqs=[0, 1, 1, 0])
    j.app = [adobe(2)]
    j.scans = [dict(comps=[0, 1, 2]), dict(comps=[3])]
    wr.add("adobe_ycck_hand", j.build(), scales=(2, 4, 8), kind="cmyk")
    # --- progressive scan scripts
    for kind in ("libjpeg", "spectral", "deep", "mozjpeg_like"):
        for samp_name, samp in (("420", None), ("444", [(1, 1)] * 3), ("440", [(1, 2), (1, 1), (1, 1)]),
                                ("411", [(4, 1), (1, 1), (1, 1)])):
            j = make(ph2, samp=samp, q=85, progressive=True)
            j.scans = progressive_script(3, kind)
            if kind == "deep" and samp_name == "420":
                j.dri = 3
            wr.add(f"prog_{kind}_{samp_name}", j.build(),
                   scales=(4,) if samp_name == "420" and kind == "libjpeg" else (), kind="progressive")
    j = make(ph2.convert("L"), q=85, progressive=True)
    j.scans = progressive_script(1)
    wr.add("prog_gray_hand", j.build(), kind="progressive")
    j = make(nz, q=95, progressive=True, samp=[(1, 1)] * 3)
    j.scans = progressive_script(3, "deep")
    wr.add("prog_noise_deep", j.build(), kind="progressive")
    flat = Image.new("RGB", (200, 120), (120, 130, 140))  # a flat image: every AC band empty, very long EOB runs
    j = make(flat, q=90, progressive=True)
    j.scans = progressive_script(3)
    wr.add("prog_flat_eobrun", j.build(), kind="progressive")
    wr.add("flat_baseline", make(flat, q=90).build(), kind="baseline")
    # --- marker oddities
    j = make(ph2, q=85)
    j.app = [JFIF, app_seg(0xE2, b"ICC_PROFILE\x00\x01\x01" + bytes(range(200))), app_seg(0xFE, b"a comment"),
             app_seg(0xE1, b"http://ns.adobe.com/xap/1.0/\x00<x/>"), app_seg(0xED, b"Photoshop 3.0\x00" + b"8BIM" * 30)]
    wr.add("markers_app_com_icc", j.build(), kind="markers")
    j = make(ph2, q=85)
    j.trailer = b"\xff\xd8\xff\xe0" + bytes(300) + b"\xff\xd9"  # a second picture behind the first (MPF-style): ignored
    wr.add("trailing_second_image", j.build(), kind="markers")
    data = make(ph2, q=85).build()
    wr.add("fill_bytes_before_marker", data[:2] + b"\xff\xff" + data[2:], kind="markers")
    # photographic content at thumbnail size, also the input of the speed sanity test
    wr.add("photo_128x96_420", pil_encode(photo(128, 96, rng, 4), quality=85), scales=(2, 4, 8), kind="photo")
    wr.add("photo_128x96_prog", pil_encode(photo(128, 96, rng, 4), quality=85, progressive=True), scales=(2,), kind="photo")
    rejects(wr, rng)


# ------------------------------------------------------------------------------------------- random corpus
def corpus(wr, count, seed=7):
    rng = np.random.default_rng(seed)
    layouts = [None, [(1, 1)] * 3, [(2, 1), (1, 1), (1, 1)], [(1, 2), (1, 1), (1, 1)], [(4, 1), (1, 1), (1, 1)],
               [(2, 2), (1, 2), (1, 2)], [(2, 2), (2, 1), (2, 1)], [(1, 1), (2, 2), (2, 2)], [(2, 2), (1, 1), (2, 1)],
               [(3, 1), (1, 1), (1, 1)], [(4, 2), (1, 1), (1, 1)], [(2, 4), (1, 1), (1, 1)], [(4, 1), (2, 1), (1, 1)]]
    for i in range(count):
        w, h = int(rng.integers(1, 300)), int(rng.integers(1, 200))
        r0 = rng.random()
        if r0 < 0.2:
            w, h = int(rng.integers(1, 20)), int(rng.integers(1, 20))
        elif r0 > 0.96:  # a few big ones: many MCU rows, long restart runs, big progressive bands
            w, h = int(rng.integers(300, 1500)), int(rng.integers(200, 1000))
        kind = rng.choice(["photo", "noise", "flat", "gray", "cmyk"], p=[0.5, 0.15, 0.1, 0.15, 0.1])
        q = int(rng.choice([1, 5, 20, 50, 75, 90, 95, 100]))
        im = noise_img(w, h, rng) if kind == "noise" else photo(w, h, rng, float(rng.choice([0, 3, 12]))) if kind != "flat" else \
            Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(0, 256, 3)))
        scales = tuple(s for s in (2, 4, 8) if rng.random() < 0.5)
        mode = rng.choice(["pillow", "pillow_prog", "hand", "hand_prog"], p=[0.3, 0.3, 0.2, 0.2])
        if kind == "gray":
            im = im.convert("L")
        if kind == "cmyk":
            im = im.convert("CMYK")
        try:
            if mode.startswith("pillow") or kind == "cmyk":
                kw = dict(quality=q, progressive=mode.endswith("prog"), optimize=bool(rng.random() < 0.3))
                if kind not in ("gray", "cmyk"):
                    kw["subsampling"] = int(rng.integers(0, 3))
                if rng.random() < 0.3:
                    kw["restart_marker_blocks"] = int(rng.integers(1, 6))
                data = pil_encode(im, **kw)
            else:
                lay = layouts[int(rng.integers(0, len(layouts)))] if kind != "gray" else None
                j = make(im, samp=lay, q=q, progressive=mode.endswith("prog"))
                if mode.endswith("prog"):
                    j.scans = progressive_script(1 if kind == "gray" else 3, str(rng.choice(["libjpeg", "spectral", "deep", "mozjpeg_like"]))) \
                        if kind != "gray" else progressive_script(1)
                else:
                    j.optimize = bool(rng.random() < 0.4)
                    j.std = not j.optimize
                if rng.random() < 0.3:
                    j.dri = int(rng.integers(1, 9))
                data = j.build()
            wr.add(f"c{i:04d}_{kind}_{mode}_{w}x{h}", data, scales=scales, kind="corpus")
        except Exception as e:  # a layout libjpeg itself cannot decode: not a decoder test
            print(f"skip case {i}: {type(e).__name__}: {e}", file=sys.stderr)


def bench(outdir):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(3)
    w, h = 4000, 3000
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.stack([128 + 100 * np.sin(x / 150) * np.cos(y / 210), 128 + 90 * np.sin((x + y) / 330), 100 + 120 * x / w * y / h], -1)
    # camera-like detail: fine luma noise, mid-scale texture and some colour noise, so that the entropy decoder has realistic
    # work (a 12 MP q90 4:2:0 file of about 4-6 MB, like a phone photo)
    a += rng.normal(0, 9, (h, w, 1)).astype(np.float32)
    a += np.kron(rng.normal(0, 12, (h // 3 + 1, w // 3 + 1, 1)), np.ones((3, 3, 1)))[:h, :w].astype(np.float32)
    a += np.kron(rng.normal(0, 14, (h // 16 + 1, w // 16 + 1, 3)), np.ones((16, 16, 1)))[:h, :w].astype(np.float32)
    a += rng.normal(0, 4, a.shape).astype(np.float32)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    for name, kw in (("photo12mp_420.jpg", dict(quality=90, subsampling=2)), ("photo12mp_420_prog.jpg", dict(quality=90, subsampling=2, progressive=True)),
                     ("photo12mp_444.jpg", dict(quality=90, subsampling=0))):
        with open(os.path.join(outdir, name), "wb") as f:
            f.write(pil_encode(im, **kw))
        print(name, os.path.getsize(os.path.join(outdir, name)) // 1024, "KiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", metavar=("DIR", "N"))
    ap.add_argument("--bench", metavar="DIR")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--seed", type=int, default=7, help="seed of the random corpus")
    args = ap.parse_args()
    if args.bench:
        bench(args.bench)
    elif args.corpus:
        wr = Writer(args.corpus[0])
        corpus(wr, int(args.corpus[1]) if len(args.corpus) > 1 else 400, args.seed)
        wr.finish()
    else:
        wr = Writer(os.path.abspath(args.out))
        committed(wr)
        wr.finish()


if __name__ == "__main__":
    main()
