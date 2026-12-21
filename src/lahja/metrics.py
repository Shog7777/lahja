"""Accuracy and macro F1 with a bootstrap interval."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def score(y_true, y_pred, n_boot: int = 500, seed: int = 0) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    hit = (y_true == y_pred).astype(float)
    rng = np.random.default_rng(seed)
    boots = [hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(n_boot)]
    low, high = np.percentile(boots, [2.5, 97.5])
    return {
        "n": len(hit),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "accuracy_95": [round(float(low), 4), round(float(high), 4)],
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)), 4
        ),
    }
