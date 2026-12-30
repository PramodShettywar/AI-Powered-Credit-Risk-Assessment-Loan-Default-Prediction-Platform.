"""Second dataset: Statlog German Credit (1,000 applicants).

Its fields differ from LendingClub's, so the main model cannot score it. It is used for
(1) checking that the modelling approach carries over to another lender and country, and
(2) an age and sex fairness audit, which LendingClub data cannot support.
Sex, age and foreign-worker status are withheld from the model and used only to audit it.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.io import arff
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..models.metrics import bootstrap_auc_ci, probability_metrics
from ..paths import ARTIFACTS_DIR, GERMAN_RAW

PROTECTED = ["age", "personal_status", "foreign_worker"]


def load_german() -> pd.DataFrame:
    """Read the ARFF file and decode its byte strings."""
    data, _ = arff.loadarff(GERMAN_RAW)
    df = pd.DataFrame(data)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].map(lambda b: b.decode() if isinstance(b, bytes) else b).str.strip("'")
    return df


def oof(X: pd.DataFrame, y: np.ndarray, model) -> np.ndarray:
    """Average out-of-fold PD over 5x4 repeated cross-validation; no row is scored by a model that saw it."""
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pred = np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=42).split(X, y):
        pipe = make_pipeline(make_column_transformer(
            (StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)), model)
        pred[te] += pipe.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1] / 4
    return pred


def main() -> None:
    df = load_german()
    y = (df["class"] == "bad").astype(int).to_numpy()
    allowed = df.drop(columns=["class", *PROTECTED])
    lr = LogisticRegression(C=0.1, max_iter=2000)
    gbm = LGBMClassifier(n_estimators=120, learning_rate=0.04, num_leaves=7, min_child_samples=25,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.6, random_state=42, verbose=-1, n_jobs=2)
    preds = {"Logistic Regression": oof(allowed, y, lr), "LightGBM": oof(allowed, y, gbm)}
    with_protected = roc_auc_score(y, oof(df.drop(columns="class"), y, lr))
    best = max(preds, key=lambda k: roc_auc_score(y, preds[k]))
    p, thr = preds[best], float(np.quantile(preds[best], 0.70))  # flag the riskiest 30%, matching the base rate

    groups = {"Sex": np.where(df["personal_status"].str.startswith("female"), "Female", "Male"),
              "Age": np.where(df["age"] <= 25, "25 and under", np.where(df["age"] <= 45, "26-45", "Over 45"))}
    audit = {}
    for name, g in groups.items():
        rows = []
        for label in sorted(set(g)):
            m = g == label
            flag = p[m] >= thr
            rows.append({"group": label, "n": int(m.sum()), "observed_default_rate": float(y[m].mean()), "mean_pd": float(p[m].mean()),
                         "calibration_ratio": float(y[m].mean() / p[m].mean()), "roc_auc": float(roc_auc_score(y[m], p[m])),
                         "auc_ci95": bootstrap_auc_ci(y[m], p[m]), "flag_rate": float(flag.mean()),
                         "false_positive_rate": float(flag[y[m] == 0].mean()), "true_positive_rate": float(flag[y[m] == 1].mean())})
        fr = [r["flag_rate"] for r in rows]
        audit[name] = {"groups": rows, "flag_rate_ratio": min(fr) / max(fr)}
    out = {
        "dataset": "Statlog German Credit (OpenML 31)", "rows": len(df), "default_rate": float(y.mean()),
        "validation": "5-fold cross-validation repeated 4 times, out-of-fold predictions", "best_model": best,
        "models": {k: {**probability_metrics(y, v), "auc_ci95": bootstrap_auc_ci(y, v)} for k, v in preds.items()},
        "auc_with_protected_features": float(with_protected),
        "auc_without_protected_features": float(roc_auc_score(y, preds["Logistic Regression"])),
        "flag_threshold": thr, "audit": audit}
    (ARTIFACTS_DIR / "german_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"best": best, "auc": {k: round(v["roc_auc"], 4) for k, v in out["models"].items()}, "with_prot": with_protected}))
    for k, a in audit.items():
        print(k, round(a["flag_rate_ratio"], 3), [(r["group"], r["n"], round(r["observed_default_rate"], 3), round(r["flag_rate"], 3)) for r in a["groups"]])


if __name__ == "__main__":
    main()
