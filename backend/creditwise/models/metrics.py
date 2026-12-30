"""Evaluation metrics used everywhere, so every table and API number is computed the same way."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)


def calibration_bins(y, p, bins: int = 10) -> list[dict]:
    """Equal-count reliability bins: mean predicted PD against the observed default rate."""
    y, p = np.asarray(y), np.asarray(p)
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return [{"predicted": float(p[i].mean()), "observed": float(y[i].mean()), "n": int(len(i))}
            for i in parts if len(i)]


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Average gap between predicted and observed rates, weighted by bin size."""
    b = calibration_bins(y, p, bins)
    return float(sum(abs(x["predicted"] - x["observed"]) * x["n"] for x in b) / len(y))


def ks_statistic(y, p) -> float:
    """Largest gap between the cumulative score distributions of goods and bads."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def probability_metrics(y, p) -> dict:
    """Threshold-free quality: ranking, probability accuracy and calibration."""
    base = float(np.mean(y))
    brier = float(brier_score_loss(y, p))
    return {
        "n": int(len(y)), "default_rate": base, "mean_pd": float(np.mean(p)),
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "brier": brier, "brier_skill": 1 - brier / (base * (1 - base)),
        "log_loss": float(log_loss(y, p)), "ece": expected_calibration_error(y, p), "ks": ks_statistic(y, p),
    }


def threshold_metrics(y, p, threshold: float) -> dict:
    """Metrics when loans with PD >= threshold are flagged for review."""
    flag = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "flag_rate": float(flag.mean()),
        "precision": float(precision_score(y, flag, zero_division=0)),
        "recall": float(recall_score(y, flag, zero_division=0)),
        "f1": float(f1_score(y, flag, zero_division=0)),
        "accuracy": float((tp + tn) / len(flag)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_f1_threshold(y, p) -> float:
    """Threshold with the highest F1 (chosen on validation, never on test)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def curve_points(y, p, n: int = 80) -> dict:
    """ROC and PR curves thinned to about n points for charting."""
    fpr, tpr, _ = roc_curve(y, p)
    grid = np.linspace(0, 1, n)
    prec, rec, _ = precision_recall_curve(y, p)
    order = np.argsort(rec, kind="stable")
    rgrid = np.linspace(0.005, 1, n)  # the first points of a PR curve are noise
    return {
        "roc": [{"fpr": float(a), "tpr": float(b)} for a, b in zip(grid, np.interp(grid, fpr, tpr))],
        "pr": [{"recall": float(a), "precision": float(b)}
               for a, b in zip(rgrid, np.interp(rgrid, rec[order], prec[order]))],
    }


def bootstrap_auc_ci(y, p, rounds: int = 100, seed: int = 42) -> list[float]:
    """95% percentile bootstrap interval for ROC-AUC."""
    y, p, rng = np.asarray(y), np.asarray(p), np.random.default_rng(seed)
    vals = []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        vals.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index on reference deciles; missing values form their own bin."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))

    def share(x):
        miss = np.isnan(x)
        counts = np.bincount(np.searchsorted(edges, x[~miss], side="right"), minlength=len(edges) + 1)
        return np.clip(np.append(counts, miss.sum()) / max(len(x), 1), 1e-4, None)

    a, b = share(ref), share(cur)
    return float(np.sum((b - a) * np.log(b / a)))
