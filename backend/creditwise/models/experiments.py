"""Ablations that justify design choices. Compared on the validation split only.

Uses the tuned LightGBM settings so the only thing that changes is the design choice.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from ..features.pipeline import MODEL_INPUTS, monotone_vector, tree_preprocessor
from ..paths import ARTIFACTS_DIR
from .metrics import probability_metrics
from .train import WORK, load_split
from .zoo import SEED


def main() -> None:
    train = load_split("train", extra=["int_rate", "sub_grade"])
    val = load_split("validation", extra=["int_rate", "sub_grade"])
    params = json.loads((WORK / "lightgbm.json").read_text())["params"]
    prep = tree_preprocessor().fit(train[MODEL_INPUTS])
    A, B = prep.transform(train[MODEL_INPUTS]), prep.transform(val[MODEL_INPUTS])
    y, yv = train["default_36m"], val["default_36m"]
    grades = sorted(train["sub_grade"].unique())
    pricing = lambda d: pd.DataFrame({"int_rate": d["int_rate"], "sub_grade": d["sub_grade"].map(grades.index)}, index=d.index)

    def run(a, b, mono=True, **kw):
        m = LGBMClassifier(n_jobs=1, random_state=SEED, subsample_freq=1, deterministic=True, force_row_wise=True, verbose=-1,
                           monotone_constraints=monotone_vector(a.columns) if mono else None, **params, **kw)
        r = probability_metrics(yv, m.fit(a, y).predict_proba(b)[:, 1])
        return {k: r[k] for k in ("roc_auc", "pr_auc", "brier", "ece", "mean_pd", "default_rate")}

    drop = [c for c in A if c.startswith(("home_ownership", "emp_length"))]
    out = {
        "note": "Uncalibrated LightGBM, trained on the training split, compared on validation",
        "variants": [
            {"name": "Reference (production feature set)", "why": "Baseline for the comparisons below", **run(A, B)},
            {"name": "Without monotonic constraints", "why": "Cost of guaranteeing sensible risk directions", **run(A, B, mono=False)},
            {"name": "With class weighting", "why": "Common imbalance fix; distorts probabilities", **run(A, B, class_weight="balanced")},
            {"name": "Plus lender interest rate and sub-grade", "why": "Value of the lender's own pricing, excluded as circular",
             **run(pd.concat([A, pricing(train)], axis=1), pd.concat([B, pricing(val)], axis=1))},
            {"name": "Without home ownership and employment length", "why": "Cost of removing possible proxy features",
             **run(A.drop(columns=drop), B.drop(columns=drop))},
        ]}
    (ARTIFACTS_DIR / "experiments.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out["variants"]).drop(columns="why").round(4).to_string())


if __name__ == "__main__":
    main()
