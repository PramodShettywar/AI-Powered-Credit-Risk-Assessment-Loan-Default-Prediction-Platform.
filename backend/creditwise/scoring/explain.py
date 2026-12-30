"""SHAP explanations expressed in calibrated log-odds, grouped to user-facing features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.pipeline import source_feature


class Explainer:
    """Exact additive explanations: base + sum(contributions) == log-odds of the served PD."""

    def __init__(self, bundle: dict):
        import shap
        self.prep = bundle["pipeline"].named_steps["prep"]
        self.model = bundle["pipeline"].named_steps["model"]
        cal = bundle["calibrator"]
        self.slope, self.intercept = (cal.slope_, cal.intercept_) if cal.method == "sigmoid" else (1.0, 0.0)
        self.linear = bundle["model_key"] == "logistic"
        if not self.linear:
            self.tree = shap.TreeExplainer(self.model)

    def engineered(self, X: pd.DataFrame) -> pd.DataFrame:
        """Borrower values after feature engineering, before encoding."""
        return self.prep.named_steps["engineer"].transform(self.prep.named_steps["fill"].transform(X))

    @property
    def filled_inputs(self) -> set[str]:
        """Inputs that receive a training median when missing."""
        return set(self.prep.named_steps["fill"].fill_)

    def contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        """Per-row contribution of each feature, and the shared base value."""
        Z = self.prep.transform(X)
        if self.linear:  # coefficient x value; base = average numeric inputs and no category set
            vals, base = Z.to_numpy() * self.model.coef_[0], float(self.model.intercept_[0])
        else:
            vals = self.tree.shap_values(Z)
            vals = vals[1] if isinstance(vals, list) else vals
            base = float(np.ravel(self.tree.expected_value)[-1])
        df = pd.DataFrame(np.asarray(vals) * self.slope, columns=[source_feature(c) for c in Z.columns], index=X.index)
        return df.T.groupby(level=0).sum().T, base * self.slope + self.intercept
