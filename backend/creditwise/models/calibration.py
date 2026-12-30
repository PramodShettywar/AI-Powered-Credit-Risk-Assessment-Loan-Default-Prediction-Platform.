"""Probability calibration wrapper around a fitted pipeline."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Calibrator:
    """Maps raw model probabilities to calibrated PDs. Monotone, so ranking is preserved."""

    def __init__(self, method: str = "none"):
        self.method = method

    def fit(self, p, y) -> "Calibrator":
        if self.method == "sigmoid":
            m = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
            self.slope_, self.intercept_ = float(m.coef_[0, 0]), float(m.intercept_[0])
        elif self.method == "isotonic":
            self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=1e-3, y_max=1 - 1e-3).fit(p, y)
        return self

    def predict(self, p) -> np.ndarray:
        if self.method == "sigmoid":
            return 1 / (1 + np.exp(-(self.slope_ * logit(p) + self.intercept_)))
        if self.method == "isotonic":
            return self.iso_.predict(p)
        return np.asarray(p, float)
