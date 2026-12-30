"""Build every analytics artifact the application serves.

Outputs (all in artifacts/):
  band_facts.csv.gz     exact aggregates over the full 2.26M-loan portfolio
  sample_loans.csv.gz   test-period borrowers with their out-of-sample PD
  portfolio.json        ECL back-test, segments, watch-list, drift
  fairness.json         group performance, sensitivity
  eda.json              missingness, outliers, class balance, separation power
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..data.schema import RAW_COLUMNS
from ..features.pipeline import FEATURE_LABELS, MODEL_INPUTS, NUMERIC_INPUTS, Winsorizer
from ..models.metrics import psi
from ..models.train import WORK
from ..paths import ARTIFACTS_DIR, LOANS_PARQUET, PROCESSED_DIR
from .bands import DIMENSIONS, add_dimensions, band_order

SEG_FEATURES = ["annual_inc", "loan_amnt", "dti", "fico_score", "revol_util", "credit_history_years",
                "acc_open_past_24mths", "tot_cur_bal"]


def dump(name: str, obj) -> None:
    (ARTIFACTS_DIR / name).write_text(json.dumps(obj, indent=1))


def band_facts(df: pd.DataFrame) -> pd.DataFrame:
    """Counts and sums by dimension x vintage year x term. Rates are derived at query time."""
    dims = add_dimensions(df)
    lab = df["default_36m"].notna()
    d = df["default_36m"].fillna(0).astype(float)
    base = pd.DataFrame({
        "year": df["issue_date"].dt.year, "term": df["term"].astype(int), "loans": 1,
        "funded": df["funded_amnt"], "outstanding": df["out_prncp"], "int_rate_sum": df["int_rate"],
        "dti_sum": df["dti"].fillna(0), "dti_n": df["dti"].notna().astype(int),
        "labelled": lab.astype(int), "defaults": d, "labelled_funded": df["funded_amnt"].where(lab, 0),
        "defaulted_funded": df["funded_amnt"] * d,
    })
    parts = []
    for dim in DIMENSIONS:
        g = base.assign(band=dims[dim]).groupby(["band", "year", "term"], as_index=False).sum()
        g.insert(0, "dim", dim)
        g["band_order"] = [band_order(dim, b) for b in g["band"]]
        parts.append(g)
    return pd.concat(parts, ignore_index=True).round(2)


def loss_parameters(df: pd.DataFrame) -> dict:
    """Observed EAD and LGD by term from 36-month defaults issued before the test period."""
    hist = df[(df["issue_date"] <= "2014-12-01") & df["default_36m"].eq(1)]
    out = {}
    for term, g in hist.groupby("term"):
        out[str(int(term))] = {
            "ead_factor": float(g["ead_observed"].sum() / g["funded_amnt"].sum()),
            "lgd": float(1 - g["net_recovery"].sum() / g["ead_observed"].sum()),
            "n_defaults": int(len(g)),
        }
    return out


def ecl(test: pd.DataFrame, params: dict, scenarios: dict) -> dict:
    """ECL = PD x EAD x LGD on the test cohort, compared with the losses that really happened."""
    term = test["term"].astype(int).astype(str)
    ead = test["funded_amnt"] * term.map(lambda t: params[t]["ead_factor"])
    lgd = term.map(lambda t: params[t]["lgd"])
    out = {}
    for name, s in scenarios.items():
        loss = (test["pd"] * s["pd_multiplier"]).clip(upper=1) * ead * (lgd + s["lgd_add"]).clip(0, 1)
        out[name] = {**s, "ecl": float(loss.sum()), "ecl_rate": float(loss.sum() / test["funded_amnt"].sum())}
    realised = (test["ead_observed"] - test["net_recovery"]).where(test["default_36m"] == 1, 0).fillna(0)
    test["ecl_base"] = test["pd"] * ead * lgd
    by_band = test.assign(real=realised).groupby("risk_band", as_index=False).agg(
        loans=("pd", "size"), funded=("funded_amnt", "sum"), ecl=("ecl_base", "sum"), realised=("real", "sum"))
    return {
        "cohort": "Out-of-time test loans issued 2015-01 to 2015-10",
        "loans": int(len(test)), "funded": float(test["funded_amnt"].sum()),
        "parameters": params, "scenarios": out,
        # Sums by term let the UI recompute ECL for any user-chosen assumptions
        "pd_weighted_funded": {t: float((test["pd"] * test["funded_amnt"])[term == t].sum()) for t in params},
        "max_pd": float(test["pd"].max()),
        "realised_loss": float(realised.sum()),
        "realised_loss_rate": float(realised.sum() / test["funded_amnt"].sum()),
        "by_risk_band": by_band.to_dict("records"),
    }


def segmentation(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """K-means on borrower profile (no outcome used); k chosen by silhouette score."""
    fit = train.sample(40_000, random_state=42)[SEG_FEATURES]
    prep = Pipeline([("clip", Winsorizer(0.01, 0.99)), ("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler())]).fit(fit)
    Z = prep.transform(fit)
    scores = {}
    for k in range(3, 8):
        labels = KMeans(k, n_init=3, random_state=42).fit_predict(Z)
        scores[k] = float(silhouette_score(Z, labels, sample_size=5000, random_state=42))
    k = max(scores, key=scores.get)
    km = KMeans(k, n_init=10, random_state=42).fit(Z)
    test["segment"] = km.predict(prep.transform(test[SEG_FEATURES]))
    # Name each cluster by its two most distinctive features, so names come from the data
    words = {"annual_inc": "income", "loan_amnt": "loan amount", "dti": "DTI", "fico_score": "FICO",
             "revol_util": "utilisation", "credit_history_years": "credit history length",
             "acc_open_past_24mths": "recent accounts", "tot_cur_bal": "total balances"}
    segs = []
    for i, c in enumerate(km.cluster_centers_):
        top = np.argsort(-np.abs(c))[:2]
        name = ", ".join(f"{'high' if c[j] > 0 else 'low'} {words[SEG_FEATURES[j]]}" for j in top)
        g = test[test["segment"] == i]
        segs.append({"id": i, "name": name[0].upper() + name[1:], "loans": int(len(g)), "share": len(g) / len(test),
                     "observed_default_rate": float(g["default_36m"].mean()), "mean_pd": float(g["pd"].mean()),
                     "medians": {f: float(g[f].median()) for f in SEG_FEATURES}})
    joblib.dump({"prep": prep, "km": km, "names": {s["id"]: s["name"] for s in segs}},
                ARTIFACTS_DIR / "segments.joblib", compress=3)
    return {"k": k, "silhouette_by_k": scores, "segments": sorted(segs, key=lambda s: -s["observed_default_rate"])}


def wilson_low(k: float, n: float, z: float = 2.58) -> float:
    """Lower 99% confidence bound for a rate."""
    p = k / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def watchlist(test: pd.DataFrame, dims: pd.DataFrame) -> list[dict]:
    """Two-way segments whose default rate is reliably above 1.4x average, or that the model under-predicts."""
    base, rows = test["default_36m"].mean(), []
    pairs = [("purpose", "income_band"), ("purpose", "fico_band"), ("income_band", "dti_band"), ("fico_band", "dti_band")]
    for a, b in pairs:
        g = pd.DataFrame({"a": dims[a], "b": dims[b], "y": test["default_36m"], "pd": test["pd"], "f": test["funded_amnt"]})
        for (x, y), r in g.groupby(["a", "b"]).agg(n=("y", "size"), k=("y", "sum"), pd=("pd", "mean"), f=("f", "sum")).iterrows():
            if r["n"] < 400:
                continue
            rate = r["k"] / r["n"]
            high, under = wilson_low(r["k"], r["n"]) > 1.4 * base, wilson_low(r["k"], r["n"]) > 1.1 * r["pd"]
            if high or under:
                rows.append({"dimensions": [DIMENSIONS[a], DIMENSIONS[b]], "segment": f"{DIMENSIONS[a]}: {x}; {DIMENSIONS[b]}: {y}", "loans": int(r["n"]),
                             "funded": float(r["f"]), "observed_default_rate": float(rate), "mean_pd": float(r["pd"]),
                             "reasons": [t for t, on in (("Default rate well above average", high),
                                                         ("Model under-predicts this group", under)) if on]})
    return sorted(rows, key=lambda r: -r["observed_default_rate"])[:15]


def drift(df: pd.DataFrame, bundle: dict, train: pd.DataFrame) -> list[dict]:
    """PSI of inputs and score per quarter against training, plus performance where outcomes exist."""
    def score(x):
        return bundle["calibrator"].predict(bundle["pipeline"].predict_proba(x[MODEL_INPUTS])[:, 1])
    ref = train.sample(40_000, random_state=42)
    ref_pd, rows = score(ref), []
    later = df[(df["issue_date"] >= "2014-07-01") & df["individual"]]
    for q, g in later.groupby(later["issue_date"].dt.to_period("Q")):
        g = g.sample(min(len(g), 25_000), random_state=42)
        p = score(g)
        feats = {c: psi(ref[c], g[c]) for c in NUMERIC_INPUTS}
        top = sorted(feats.items(), key=lambda t: -t[1])[:5]
        row = {"quarter": str(q), "n": int(len(g)), "score_psi": psi(ref_pd, p), "mean_pd": float(p.mean()),
               "max_feature_psi": top[0][1], "top_features": [{"feature": FEATURE_LABELS[f], "psi": v} for f, v in top],
               "observed_default_rate": None, "roc_auc": None}
        if g["default_36m"].notna().all():
            y = g["default_36m"].astype(int)
            row.update(observed_default_rate=float(y.mean()), roc_auc=float(roc_auc_score(y, p)))
        rows.append(row)
    return rows


def group_audit(test: pd.DataFrame, dims: pd.DataFrame, high: float) -> dict:
    """Performance and error rates by borrower group. 'Flagged' means placed in the High band."""
    out = {}
    for dim in ("income_band", "home_ownership", "employment_band", "region"):
        rows = []
        for label, idx in dims.groupby(dim).groups.items():
            g = test.loc[idx]
            y, p = g["default_36m"], g["pd"]
            if len(g) < 500:
                continue
            flag = p >= high
            rows.append({"group": label, "order": band_order(dim, label), "n": int(len(g)), "observed_default_rate": float(y.mean()),
                         "mean_pd": float(p.mean()), "calibration_ratio": float(y.mean() / p.mean()),
                         "roc_auc": float(roc_auc_score(y, p)), "flag_rate": float(flag.mean()),
                         "false_positive_rate": float(flag[y == 0].mean()), "true_positive_rate": float(flag[y == 1].mean())})
        rows.sort(key=lambda r: (r["order"], r["group"]))
        fr, fpr = [r["flag_rate"] for r in rows], [r["false_positive_rate"] for r in rows]
        out[dim] = {"label": DIMENSIONS[dim], "groups": rows,
                    "flag_rate_ratio": min(fr) / max(fr), "fpr_gap": max(fpr) - min(fpr),
                    "auc_gap": max(r["roc_auc"] for r in rows) - min(r["roc_auc"] for r in rows)}
    return out


def sensitivity(test: pd.DataFrame, bundle: dict) -> list[dict]:
    """How much the average PD moves when one input changes and all others stay fixed."""
    x = test.sample(20_000, random_state=42)[MODEL_INPUTS]
    score = lambda z: bundle["calibrator"].predict(bundle["pipeline"].predict_proba(z)[:, 1])
    base = score(x)
    shocks = [("fico_score", "FICO score 20 points lower", lambda v: v - 20),
              ("annual_inc", "Income 20% lower", lambda v: v * 0.8),
              ("dti", "DTI 5 points higher", lambda v: v + 5),
              ("loan_amnt", "Loan amount 20% higher", lambda v: v * 1.2),
              ("term", "60-month term instead of 36", lambda v: v * 0 + 60),
              ("acc_open_past_24mths", "2 more accounts opened in 24 months", lambda v: v + 2),
              ("inq_last_6mths", "1 more inquiry in 6 months", lambda v: v + 1),
              ("revol_util", "Utilisation 20 points higher", lambda v: v + 20)]
    rows = []
    for col, label, fn in shocks:
        p = score(x.assign(**{col: fn(x[col])}))
        rows.append({"feature": col, "change": label, "mean_pd_before": float(base.mean()),
                     "mean_pd_after": float(p.mean()), "mean_change": float((p - base).mean())})
    return sorted(rows, key=lambda r: -abs(r["mean_change"]))


def eda(df: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Data-quality and exploratory facts reported in the docs and the UI."""
    raw = pd.read_parquet(PROCESSED_DIR / "ingested.parquet", columns=["annual_inc", "dti", "revol_util", "bc_util"])
    y = train["default_36m"].astype(int)
    feats = []
    for c in NUMERIC_INPUTS:
        s = train[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        ok = s.notna()
        auc = roc_auc_score(y[ok], s[ok])
        feats.append({"feature": c, "label": FEATURE_LABELS[c], "missing": float(s.isna().mean()),
                      "missing_full_file": float(df[c].isna().mean()),
                      "p01": float(s.quantile(.01)), "median": float(s.median()), "p99": float(s.quantile(.99)),
                      "outlier_share": float(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).mean()),
                      "univariate_auc": float(max(auc, 1 - auc))})
    mature = df[df["default_36m"].notna()]
    return {
        "rows": int(len(df)), "raw_columns_read": len(RAW_COLUMNS), "issue_from": str(df["issue_date"].min().date()),
        "issue_to": str(df["issue_date"].max().date()), "labelled_loans": int(len(mature)),
        "labelled_default_rate": float(mature["default_36m"].mean()),
        "class_balance_train": {"defaults": int(y.sum()), "non_defaults": int((1 - y).sum()), "default_rate": float(y.mean())},
        "status_counts": df["loan_status"].value_counts().to_dict(),
        "invalid_values_set_missing": {
            "annual_inc": int(((raw["annual_inc"] < 1000) | (raw["annual_inc"] > 1e7)).sum()),
            "dti": int(((raw["dti"] < 0) | (raw["dti"] > 100)).sum()),
            "revol_util": int((raw["revol_util"] > 200).sum()), "bc_util": int((raw["bc_util"] > 200).sum())},
        "features": feats,
        "censoring": [{"year": int(yr), "resolved_share": float(g["res"].mean()),
                       "naive_default_rate": float(g.loc[g["res"], "bad"].mean())}
                      for yr, g in df.assign(bad=df["ead_observed"].notna(),
                                             res=df["ead_observed"].notna() | df["loan_status"].str.contains("Fully Paid"))
                      .groupby(df["issue_date"].dt.year)],
    }


def main() -> None:
    df = pd.read_parquet(LOANS_PARQUET)
    bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
    thr = json.loads((ARTIFACTS_DIR / "thresholds.json").read_text())
    from ..paths import CONFIG_DIR
    scenarios = json.loads((CONFIG_DIR / "risk_config.json").read_text())["ecl_scenarios"]
    train = df[df["split"] == "train"]
    test = pd.read_parquet(WORK / "test_scored.parquet")
    test["risk_band"] = np.select([test["pd"] < thr["low_max_pd"], test["pd"] >= thr["high_min_pd"]], ["Low", "High"], "Medium")
    dims = add_dimensions(test)

    band_facts(df).to_csv(ARTIFACTS_DIR / "band_facts.csv.gz", index=False)
    params = loss_parameters(df)
    port = {"ecl": ecl(test, params, scenarios), "segmentation": segmentation(train, test),
            "watchlist": watchlist(test, dims), "drift": drift(df, bundle, train),
            "score_histogram": [{"from": float(a), "to": float(b), "n": int(n)} for a, b, n in
                                zip(*(lambda h: (h[1][:-1], h[1][1:], h[0]))(np.histogram(test["pd"], bins=np.arange(0, 0.625, 0.025))))]}
    dump("portfolio.json", port)
    dump("fairness.json", {"high_threshold": thr["high_min_pd"], "groups": group_audit(test, dims, thr["high_min_pd"]),
                           "sensitivity": sensitivity(test, bundle)})
    dump("eda.json", eda(df, train))

    # Browsable borrowers: a random sample of test loans (public, anonymised records)
    cols = ["loan_id", "issue_date", *MODEL_INPUTS, "grade", "int_rate", "funded_amnt", "default_36m", "pd", "risk_band", "segment"]
    s = test.sample(5000, random_state=42)[cols].copy()
    s["issue_date"] = s["issue_date"].dt.strftime("%Y-%m")
    s.to_csv(ARTIFACTS_DIR / "sample_loans.csv.gz", index=False)

    e = port["ecl"]
    print("LGD/EAD", params)
    print("ECL base %.1fM vs realised %.1fM" % (e["scenarios"]["base"]["ecl"] / 1e6, e["realised_loss"] / 1e6))
    print("segments", [(x["name"], round(x["observed_default_rate"], 3), round(x["share"], 2)) for x in port["segmentation"]["segments"]], port["segmentation"]["silhouette_by_k"])
    print("drift", [(d["quarter"], round(d["score_psi"], 3), round(d["max_feature_psi"], 3), d["top_features"][0]["feature"]) for d in port["drift"]])
    print("watch", [(w["segment"], round(w["observed_default_rate"], 3), round(w["mean_pd"], 3)) for w in port["watchlist"]])


if __name__ == "__main__":
    main()
