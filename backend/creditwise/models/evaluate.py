"""Calibrate, select, and evaluate the candidates; write the production bundle.

Order matters for honesty:
1. calibrators are fitted on the calibration split,
2. calibration method, champion and thresholds are chosen on the validation split,
3. the test split is scored once, after every choice is fixed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import __version__
from ..features.pipeline import (FEATURE_LABELS, MODEL_INPUTS, MONOTONE, NUMERIC_INPUTS, source_feature)
from ..paths import ARTIFACTS_DIR, CONFIG_DIR
from .calibration import Calibrator
from .metrics import (best_f1_threshold, bootstrap_auc_ci, calibration_bins, curve_points,
                      probability_metrics, threshold_metrics)
from .train import WORK, load_split
from .zoo import MODEL_NAMES

AUC_TOLERANCE = 0.003  # models closer than this are treated as equally good rankers


def choose_calibration(raw_cal, y_cal, raw_val, y_val) -> tuple[Calibrator, dict]:
    """Compare no / sigmoid / isotonic calibration on validation log loss.

    Only 'none' and 'sigmoid' can be deployed: both are linear in log-odds, so SHAP
    values still add up exactly to the calibrated PD. Isotonic is reported for reference.
    """
    fitted = {m: Calibrator(m).fit(raw_cal, y_cal) for m in ("none", "sigmoid", "isotonic")}
    scores = {m: {k: v for k, v in probability_metrics(y_val, c.predict(raw_val)).items()
                  if k in ("log_loss", "brier", "ece")} for m, c in fitted.items()}
    best = min(("none", "sigmoid"), key=lambda m: scores[m]["log_loss"])
    return fitted[best], scores


def select_champion(val: dict[str, dict]) -> tuple[str, list[str], str]:
    """Rule fixed before test: interpretability first among practical ties, then log loss."""
    best_auc = max(m["roc_auc"] for m in val.values())
    shortlist = [n for n, m in val.items() if best_auc - m["roc_auc"] <= AUC_TOLERANCE]
    if "logistic" in shortlist:
        return "logistic", shortlist, "Logistic regression ties the best model and is the most interpretable."
    # Random forest carries no monotonic guarantees, so it needs to win outright to be chosen
    constrained = [n for n in shortlist if n != "random_forest"] or shortlist
    pick = min(constrained, key=lambda n: val[n]["log_loss"])
    return pick, shortlist, (
        f"{MODEL_NAMES[pick]} has the lowest validation log loss among models within "
        f"{AUC_TOLERANCE} ROC-AUC of the best that also enforce monotonic risk directions "
        "and support exact SHAP values.")


def serving_package_warning(champion: str, requirements: str) -> str | None:
    """The app image installs requirements.txt only, so the chosen model's package must be listed there."""
    package = {"xgboost": "xgboost-cpu", "catboost": "catboost"}.get(champion)
    listed = {line.split("==")[0].strip() for line in requirements.splitlines()}
    if package and package not in listed:
        return f"WARNING: add {package} (version in requirements-dev.txt) to requirements.txt before deploying this model."
    return None


def derive_bands(y, p, rules: dict) -> dict:
    """Pick PD cut-offs whose bands hit target multiples of the base default rate."""
    order = np.argsort(p)
    ps, ys = np.asarray(p)[order], np.asarray(y)[order]
    base, n = ys.mean(), len(ys)
    below = np.cumsum(ys) / np.arange(1, n + 1)
    above = np.cumsum(ys[::-1])[::-1] / np.arange(n, 0, -1)
    floor = int(0.02 * n)  # ignore unstable estimates built on under 2% of loans
    low_ok = np.where(below[floor:] <= rules["low_target_multiple_of_base_rate"] * base)[0]
    high_ok = np.where(above[: n - floor] >= rules["high_target_multiple_of_base_rate"] * base)[0]
    return {"low_max_pd": round(float(ps[floor + low_ok[-1]]), 3),
            "high_min_pd": round(float(ps[high_ok[0]]), 3)}


def band_table(y, p, bands: dict) -> list[dict]:
    """Observed outcome per risk band."""
    y, p = np.asarray(y), np.asarray(p)
    masks = {"Low": p < bands["low_max_pd"], "High": p >= bands["high_min_pd"]}
    masks["Medium"] = ~(masks["Low"] | masks["High"])
    return [{"band": b, "n": int(masks[b].sum()), "share": float(masks[b].mean()),
             "mean_pd": float(p[masks[b]].mean()), "observed_default_rate": float(y[masks[b]].mean()),
             "share_of_defaults": float(y[masks[b]].sum() / y.sum())} for b in ("Low", "Medium", "High")]


def main() -> None:
    t0 = time.time()
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    cal, val = load_split("calibration"), load_split("validation")
    y_cal, y_val = cal["default_36m"].to_numpy(), val["default_36m"].to_numpy()

    # Steps 1-2: calibration and selection, without touching the test split
    pipes, cals, val_metrics, val_pd, calib_cmp, info = {}, {}, {}, {}, {}, {}
    for name in MODEL_NAMES:
        pipes[name] = joblib.load(WORK / f"{name}.joblib")
        info[name] = json.loads((WORK / f"{name}.json").read_text())
        raw_cal = pipes[name].predict_proba(cal[MODEL_INPUTS])[:, 1]
        raw_val = pipes[name].predict_proba(val[MODEL_INPUTS])[:, 1]
        cals[name], calib_cmp[name] = choose_calibration(raw_cal, y_cal, raw_val, y_val)
        val_pd[name] = cals[name].predict(raw_val)
        val_metrics[name] = probability_metrics(y_val, val_pd[name])
    champion, shortlist, reason = select_champion(val_metrics)
    rules = json.loads((CONFIG_DIR / "risk_config.json").read_text())["band_rules"]
    bands = derive_bands(y_val, val_pd[champion], rules)
    f1_thr = {n: best_f1_threshold(y_val, val_pd[n]) for n in MODEL_NAMES}

    # Step 3: every choice is now fixed, so the test period may be scored
    test = load_split("test", extra=["loan_id", "sub_grade", "grade", "int_rate", "addr_state",
                                     "loan_status", "funded_amnt", "ead_observed", "lgd_observed", "net_recovery"])
    y_test, results, test_pd = test["default_36m"].to_numpy(), {}, {}
    for name in MODEL_NAMES:
        t = time.time()
        p = cals[name].predict(pipes[name].predict_proba(test[MODEL_INPUTS])[:, 1])
        secs, test_pd[name] = time.time() - t, p
        results[name] = {
            "name": MODEL_NAMES[name], "training": info[name],
            "calibration_method": cals[name].method, "calibration_comparison_validation": calib_cmp[name],
            "validation": val_metrics[name], "test": probability_metrics(y_test, p),
            "test_auc_ci95": bootstrap_auc_ci(y_test, p, rounds=60),
            "test_at_best_f1": threshold_metrics(y_test, p, f1_thr[name]),
            "test_at_0_5": threshold_metrics(y_test, p, 0.5),
            "test_at_high_risk": threshold_metrics(y_test, p, bands["high_min_pd"]),
            "calibration_curve": calibration_bins(y_test, p, 10), **curve_points(y_test, p),
            "scoring_ms_per_1000": round(secs / len(test) * 1e6, 2),
        }

    # Benchmark: how well does LendingClub's own sub-grade rank the same loans?
    grade_rank = test["sub_grade"].rank(method="dense")
    from sklearn.metrics import average_precision_score, roc_auc_score
    metrics = {
        "champion": champion, "shortlist": shortlist, "selection_reason": reason,
        "selection_rule": f"ROC-AUC within {AUC_TOLERANCE} of the best on validation, then interpretability, then log loss",
        "splits": {s: {"n": int(len(d)), "default_rate": float(d["default_36m"].mean()),
                       "from": str(d["issue_date"].min().date())[:7], "to": str(d["issue_date"].max().date())[:7]}
                   for s, d in {"train": load_split("train"), "calibration": cal, "validation": val, "test": test}.items()},
        "benchmarks": {
            "base_rate_brier": float(y_test.mean() * (1 - y_test.mean())),
            "lendingclub_sub_grade": {"roc_auc": float(roc_auc_score(y_test, grade_rank)),
                                      "pr_auc": float(average_precision_score(y_test, grade_rank))},
        },
        "models": results,
        "risk_bands_validation": band_table(y_val, val_pd[champion], bands),
        "risk_bands_test": band_table(y_test, test_pd[champion], bands),
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (ARTIFACTS_DIR / "thresholds.json").write_text(json.dumps({
        **bands, "best_f1": f1_thr[champion], "derived_on": "validation", "rules": rules,
        "base_rate": float(y_val.mean())}, indent=2))

    # Production bundle: everything inference needs, with nothing to refit
    train = load_split("train")
    num = train[NUMERIC_INPUTS]
    bundle = {
        "version": __version__, "model_key": champion, "model_name": MODEL_NAMES[champion],
        "pipeline": pipes[champion], "calibrator": cals[champion], "inputs": MODEL_INPUTS,
        "train_ranges": {c: [float(num[c].quantile(q)) for q in (0.005, 0.5, 0.995)] for c in NUMERIC_INPUTS},
        "train_base_rate": float(train["default_36m"].mean()),
        "trained_on": metrics["splits"]["train"],
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model.joblib", compress=3)
    test["pd"] = test_pd[champion]
    test.to_parquet(WORK / "test_scored.parquet", index=False)

    global_explanation(bundle, test)
    if warning := serving_package_warning(champion, (Path(__file__).resolve().parents[3] / "requirements.txt").read_text()):
        print(warning)
    print(f"champion={champion} ({reason}) bands={bands} in {time.time() - t0:.0f}s")
    for n, r in results.items():
        t = r["test"]
        print(f"{n:14s} cal={r['calibration_method']:8s} val_auc={r['validation']['roc_auc']:.4f} val_ll={r['validation']['log_loss']:.5f} | "
              f"test auc={t['roc_auc']:.4f} {np.round(r['test_auc_ci95'], 4)} pr={t['pr_auc']:.4f} brier={t['brier']:.5f} ece={t['ece']:.4f} ks={t['ks']:.3f} "
              f"f1={r['test_at_best_f1']['f1']:.3f}")
    print("sub-grade benchmark", metrics["benchmarks"]["lendingclub_sub_grade"])
    print(pd.DataFrame(metrics["risk_bands_test"]))


def global_explanation(bundle: dict, test: pd.DataFrame) -> None:
    """Global SHAP importance, beeswarm points and dependence curves on a test sample."""
    from ..scoring.explain import Explainer
    sample = test.sample(4000, random_state=42)
    ex = Explainer(bundle)
    contrib, base = ex.contributions(sample[MODEL_INPUTS])
    values = ex.engineered(sample[MODEL_INPUTS])
    imp = contrib.abs().mean().sort_values(ascending=False)
    rng = np.random.default_rng(42).choice(len(sample), 250, replace=False)
    features = []
    for f in imp.index:
        v, item = values[f], {"feature": f, "label": FEATURE_LABELS[f], "mean_abs_log_odds": float(imp[f]),
                              "direction": MONOTONE.get(f, 0)}
        if f in ("purpose", "home_ownership"):
            g = contrib[f].groupby(v.to_numpy()).agg(["mean", "size"])
            item["effect"] = [{"x": str(k), "shap": float(r["mean"]), "n": int(r["size"])}
                              for k, r in g.iterrows() if r["size"] >= 10]
        else:
            q = pd.qcut(v.rank(method="first"), 12, labels=False)
            item["effect"] = [{"x": float(v[q == k].median()), "shap": float(contrib[f][q == k].mean()),
                               "n": int((q == k).sum())} for k in range(12) if (q == k).any()]
            rank = v.rank(pct=True).to_numpy()
            item["points"] = [{"shap": round(float(contrib[f].iloc[i]), 4),
                               "rank": None if np.isnan(rank[i]) else round(float(rank[i]), 3)} for i in rng]
        features.append(item)
    (ARTIFACTS_DIR / "global_shap.json").write_text(json.dumps(
        {"model": bundle["model_name"], "sample_size": len(sample), "base_log_odds": base,
         "unit": "calibrated log-odds of 36-month default", "features": features}))


if __name__ == "__main__":
    main()
