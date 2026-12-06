#!/usr/bin/env python3
"""Reference values for the host-side metrics of nn/gnn_data (tests/test_gnn_data.cpp).

Writes tests/data/gnn/metrics.json:
  link    cases: scores + 0/1 labels with scikit-learn's roc_auc_score and average_precision_score (ties included),
          and torch's binary_cross_entropy_with_logits mean
  class   cases: logits, labels (-1 = unlabelled), mask and torch's F.cross_entropy / argmax accuracy over the selected rows

Run with the reference venv:   /opt/aic_ref/bin/python scripts/make_gnn_metrics_fixture.py
Deterministic (fixed seeds); the output is committed, nothing at test time needs Python.
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def link_cases(rng):
    cases = []

    def add(name, score, pos):
        score = np.asarray(score, dtype=np.float32)
        pos = np.asarray(pos, dtype=np.int64)
        both = 0 < pos.sum() < len(pos)
        t = torch.tensor(score, dtype=torch.float64)
        bce = F.binary_cross_entropy_with_logits(t, torch.tensor(pos, dtype=torch.float64)).item()
        cases.append({
            "name": name,
            "score": [float(x) for x in score],
            "positive": [int(x) for x in pos],
            "auc": float(roc_auc_score(pos, score)) if both else None,
            "ap": float(average_precision_score(pos, score)) if pos.sum() > 0 else None,
            "bce": bce,
        })

    add("sklearn_doc_example", [0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1])
    add("perfect", [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    add("reversed", [0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1])
    add("all_tied", [0.5] * 8, [1, 0, 1, 0, 0, 0, 1, 0])
    add("one_positive", [0.3, 0.9, 0.2, 0.9, 0.1], [0, 1, 0, 0, 0])
    add("one_negative", [0.3, 0.9, 0.2, 0.9, 0.1], [1, 1, 1, 0, 1])
    add("single_class_positive", [0.3, 0.9], [1, 1])
    add("single_class_negative", [0.3, 0.9], [0, 0])
    for n, ties in [(40, False), (200, False), (200, True), (1000, True), (1000, False)]:
        pos = (rng.random(n) < 0.35).astype(np.int64)
        score = rng.normal(size=n) + 0.8 * pos
        if ties:
            score = np.round(score, 1)
        add(f"random_{n}{'_ties' if ties else ''}", score, pos)
    return cases


def class_cases(rng):
    cases = []

    def add(name, rows, C, masked, unlabelled):
        logits = (rng.normal(size=(rows, C)) * 2.0).astype(np.float32)
        labels = rng.integers(0, C, size=rows).astype(np.int64)
        labels[rng.random(rows) < unlabelled] = -1
        mask = (rng.random(rows) < 0.6).astype(np.int64) if masked else np.ones(rows, dtype=np.int64)
        sel = (labels >= 0) & (mask > 0)
        if sel.sum() > 0:
            t = torch.tensor(logits[sel], dtype=torch.float64)
            y = torch.tensor(labels[sel])
            loss = F.cross_entropy(t, y).item()
            acc = float((t.argmax(1) == y).double().mean().item())
        else:
            loss, acc = None, None
        cases.append({
            "name": name, "rows": rows, "classes": C, "masked": masked,
            "logits": [float(x) for x in logits.reshape(-1)],
            "labels": [int(x) for x in labels],
            "mask": [int(x) for x in mask],
            "loss": loss, "acc": acc, "count": int(sel.sum()),
        })

    add("plain_7x3", 7, 3, False, 0.0)
    add("masked_30x5", 30, 5, True, 0.0)
    add("unlabelled_40x4", 40, 4, True, 0.3)
    add("binary_200x2", 200, 2, False, 0.1)
    add("many_classes_50x40", 50, 40, False, 0.0)
    add("nothing_selected", 5, 3, True, 1.0)
    return cases


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(20240607)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "data", "gnn")
    os.makedirs(out_dir, exist_ok=True)
    doc = {"link": link_cases(rng), "class": class_cases(rng)}
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    print(f"{len(doc['link'])} link cases, {len(doc['class'])} classification cases")


if __name__ == "__main__":
    main()
