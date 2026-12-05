#!/usr/bin/env python3
"""Reference values for the audio metrics of engine/audio_data.cpp (average precision, mean AP, equal error rate, minDCF).

Writes tests/data/audionets/metrics.json from scikit-learn / SciPy:
  * average precision  = sklearn.metrics.average_precision_score
  * mAP                = mean of the per-class AP over the classes with a positive (what PANNs' evaluation reports)
  * EER                = the usual speaker-verification recipe: brentq(lambda x: 1 - x - interp1d(fpr, tpr)(x), 0, 1)
                         on sklearn.metrics.roc_curve (linear interpolation of the ROC polyline)
  * minDCF(p_target = 0.01, c_miss = c_fa = 1) = min over the ROC points of (0.01 * FRR + 0.99 * FAR) / 0.01, capped at 1
    (the "accept nothing" point has DCF 1)

Run with a Python that has numpy, scikit-learn and scipy:   python scripts/make_audio_metrics_fixture.py
The data is generated from fixed seeds, so the file is reproducible.
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score, roc_curve


def eer_and_dcf(scores, target):
    fpr, tpr, thr = roc_curve(target, scores, drop_intermediate=False)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    frr = 1.0 - tpr
    dcf = np.minimum(1.0, np.min((0.01 * frr + 0.99 * fpr) / 0.01))
    return float(eer), float(dcf)


def main():
    rng = np.random.default_rng(20240607)
    out = {"ap": [], "map": [], "eer": []}

    def add_ap(scores, truth):
        out["ap"].append({"scores": [float(s) for s in scores], "truth": [int(t) for t in truth],
                          "ap": float(average_precision_score(truth, scores))})

    add_ap([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])  # the scikit-learn documentation example: 0.8333...
    for n, pos, sep, rounding in [(60, 0.4, 1.0, None), (200, 0.3, 0.7, None), (200, 0.5, 1.2, 1), (500, 0.1, 0.5, 2), (40, 0.5, 3.0, None)]:
        truth = (rng.random(n) < pos).astype(int)
        truth[0], truth[1] = 1, 0  # at least one of each
        scores = rng.normal(size=n) + sep * truth
        if rounding is not None:
            scores = np.round(scores, rounding)
        add_ap(scores, truth)

    for n, k in [(120, 5), (80, 3), (300, 8)]:
        truth = (rng.random((n, k)) < rng.uniform(0.1, 0.5, size=k)).astype(int)
        truth[0, :] = 1
        truth[1, :] = 0
        truth[2, 0] = 0
        scores = rng.normal(size=(n, k)) + 0.9 * truth
        scores = np.round(scores, 3)
        aps = [average_precision_score(truth[:, c], scores[:, c]) for c in range(k) if truth[:, c].any()]
        out["map"].append({"n": n, "classes": k, "scores": [float(s) for s in scores.ravel()], "truth": [int(t) for t in truth.ravel()],
                           "map": float(np.mean(aps))})

    def add_eer(scores, target):
        eer, dcf = eer_and_dcf(scores, target)
        out["eer"].append({"scores": [float(s) for s in scores], "target": [int(t) for t in target], "eer": eer, "min_dcf": dcf})

    for nt, nn, mu, rounding in [(300, 300, 2.0, None), (200, 800, 1.0, None), (150, 150, 0.3, 1), (400, 400, 3.5, None), (50, 120, 1.5, 2), (7, 9, 0.8, None)]:
        scores = np.concatenate([rng.normal(mu, 1.0, nt), rng.normal(0.0, 1.0, nn)])
        target = np.concatenate([np.ones(nt, dtype=int), np.zeros(nn, dtype=int)])
        if rounding is not None:
            scores = np.round(scores, rounding)
        add_eer(scores, target)
    add_eer(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0]))  # perfectly separated: EER 0
    add_eer(np.array([0.1, 0.2, 0.8, 0.9]), np.array([1, 1, 0, 0]))  # reversed: EER 1
    add_eer(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1, 0, 1, 0]))  # all tied: EER 0.5

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "audionets", "metrics.json")
    with open(path, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print("wrote", os.path.normpath(path), os.path.getsize(path), "bytes;",
          len(out["ap"]), "AP,", len(out["map"]), "mAP,", len(out["eer"]), "EER cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
