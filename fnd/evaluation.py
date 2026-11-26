"""Metrics, statistical significance and plotting helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)

from .config import SEED


def metrics(y, pred, score=None) -> dict:
    m = {
        "accuracy": accuracy_score(y, pred),
        "precision_fake": precision_score(y, pred, zero_division=0),
        "recall_fake": recall_score(y, pred, zero_division=0),
        "f1_fake": f1_score(y, pred, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
    }
    if score is not None and len(np.unique(y)) == 2:
        m["roc_auc"] = roc_auc_score(y, score)
        m["pr_auc"] = average_precision_score(y, score)
    return {k: round(float(v), 4) for k, v in m.items()}


def mcnemar(y, pred_a, pred_b) -> dict:
    """McNemar's test with continuity correction (Dietterich 1998) for paired classifiers."""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok))
    n10 = int(np.sum(~a_ok & b_ok))
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if (n01 + n10) else 0.0
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "chi2": round(stat, 3),
            "p_value": float(f"{chi2.sf(stat, 1):.3g}")}


def bootstrap_ci(y, pred, fn=lambda y, p: f1_score(y, p, average="macro"), n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = [fn(y[i], pred[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def to_table(rows: dict, cols=("accuracy", "macro_f1", "f1_fake", "precision_fake", "recall_fake",
                               "mcc", "roc_auc")) -> pd.DataFrame:
    df = pd.DataFrame(rows).T
    return df[[c for c in cols if c in df.columns]]
