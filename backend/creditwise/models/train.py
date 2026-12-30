"""Tune and fit one candidate model.

    python -m creditwise.models.train --model lightgbm --trials 12 --jobs 1

Tuning uses expanding-window temporal folds *inside the training split*. The
calibration, validation and test periods are never read here.
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from ..features.pipeline import MODEL_INPUTS, tree_preprocessor
from ..paths import LOANS_PARQUET, PROCESSED_DIR
from .zoo import SEED, build, suggest

WORK = PROCESSED_DIR / "work"
# (fit on loans issued up to, score on loans issued in)
FOLDS = [("2013-09-01", "2013-10-01", "2013-12-01"),
         ("2013-12-01", "2014-01-01", "2014-03-01"),
         ("2014-03-01", "2014-04-01", "2014-06-01")]


def load_split(*names: str, extra: list[str] | None = None) -> pd.DataFrame:
    """Read only the requested splits and columns."""
    cols = list(dict.fromkeys(MODEL_INPUTS + ["default_36m", "issue_date", "split"] + (extra or [])))
    df = pd.read_parquet(LOANS_PARQUET, columns=cols, filters=[("split", "in", list(names))])
    df["default_36m"] = df["default_36m"].astype(int)
    return df


def encoded_columns(df: pd.DataFrame) -> list[str]:
    return list(tree_preprocessor().fit(df[MODEL_INPUTS]).get_feature_names_out())


def temporal_cv(name: str, params: dict, df: pd.DataFrame, n_jobs: int, max_rows: int) -> tuple[float, list[float]]:
    """Mean log loss and per-fold AUC over the expanding-window folds."""
    losses, aucs = [], []
    for fit_to, lo, hi in FOLDS:
        tr = df[df["issue_date"] <= fit_to]
        if len(tr) > max_rows:
            tr = tr.sample(max_rows, random_state=SEED)
        va = df[df["issue_date"].between(lo, hi)]
        cols = None if name == "logistic" else encoded_columns(tr)
        pipe = build(name, params, cols, n_jobs).fit(tr[MODEL_INPUTS], tr["default_36m"])
        p = pipe.predict_proba(va[MODEL_INPUTS])[:, 1]
        losses.append(log_loss(va["default_36m"], p))
        aucs.append(roc_auc_score(va["default_36m"], p))
    return float(np.mean(losses)), [round(a, 5) for a in aucs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tune-rows", type=int, default=60_000, help="training rows per CV fold while tuning")
    ap.add_argument("--reuse-params", action="store_true", help="skip tuning and refit with saved parameters")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    df = load_split("train")
    t0 = time.time()
    if args.reuse_params:
        info = json.loads((WORK / f"{args.model}.json").read_text())
        cols = None if args.model == "logistic" else encoded_columns(df)
        pipe = build(args.model, info["params"], cols, args.jobs).fit(df[MODEL_INPUTS], df["default_36m"])
        joblib.dump(pipe, WORK / f"{args.model}.joblib", compress=3)
        print(f"{args.model} refitted in {time.time() - t0:.0f}s")
        return

    # Seeded search so the same command gives the same parameters
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))

    def objective(t: optuna.Trial) -> float:
        loss, aucs = temporal_cv(args.model, suggest(args.model, t), df, args.jobs, args.tune_rows)
        t.set_user_attr("aucs", aucs)
        return loss

    study.optimize(objective, n_trials=args.trials)
    params = study.best_params
    tuned = time.time()

    # Refit the winner on the full training split
    cols = None if args.model == "logistic" else encoded_columns(df)
    pipe = build(args.model, params, cols, args.jobs).fit(df[MODEL_INPUTS], df["default_36m"])
    joblib.dump(pipe, WORK / f"{args.model}.joblib", compress=3)
    info = {
        "params": params, "trials": args.trials, "tune_rows_per_fold": args.tune_rows,
        "cv_log_loss": study.best_value, "cv_auc_folds": study.best_trial.user_attrs["aucs"],
        "tune_seconds": round(tuned - t0, 1), "fit_seconds": round(time.time() - tuned, 1),
    }
    (WORK / f"{args.model}.json").write_text(json.dumps(info, indent=2))
    print(args.model, json.dumps(info))


if __name__ == "__main__":
    main()
