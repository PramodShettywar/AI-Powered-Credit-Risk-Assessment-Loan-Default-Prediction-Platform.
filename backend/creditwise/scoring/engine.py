"""Credit-risk scoring engine: PD, band, score, drivers and suggested checks.

The engine supports an analyst's judgement. It never returns approve or reject.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from ..analytics.bands import HOME_LABELS, PURPOSE_LABELS
from ..data.schema import apply_valid_ranges
from ..features.pipeline import DERIVED_FROM, FEATURE_LABELS, MODEL_INPUTS, NUMERIC_INPUTS
from ..paths import ARTIFACTS_DIR, CONFIG_DIR
from .explain import Explainer

DISCLAIMER = ("Decision support only. This is an estimated probability of default, not a lending "
              "decision. A qualified analyst must review every application.")

MONEY = {"loan_amnt", "annual_inc", "revol_bal", "tot_cur_bal", "total_rev_hi_lim"}
PERCENT = {"dti", "revol_util", "bc_util"}
RATIO = {"loan_to_income", "principal_to_income", "revol_bal_to_income", "total_balance_to_income", "open_account_share"}


def format_value(feature: str, value) -> str:
    """Human-readable borrower value for explanations."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not provided"
    if feature == "purpose":
        return PURPOSE_LABELS.get(value, str(value))
    if feature == "home_ownership":
        return HOME_LABELS.get(value, str(value))
    if feature == "ever_delinquent":
        return "yes" if value else "none recorded"
    if feature in MONEY:
        return f"${value:,.0f}"
    if feature in PERCENT:
        return f"{value:.1f}%"
    if feature in RATIO:
        return f"{value * 100:.1f}%"
    if feature == "term":
        return f"{value:.0f} months"
    if feature == "credit_history_years":
        return f"{value:.1f} years"
    if feature == "emp_length":
        return "10+ years" if value >= 10 else f"{value:g} year{'' if value == 1 else 's'}"
    return f"{value:,.0f}"


class ScoringEngine:
    """Loads the saved bundle once and scores borrowers with the training-time pipeline."""

    def __init__(self):
        self.bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
        self.explainer = Explainer(self.bundle)
        self.config = json.loads((CONFIG_DIR / "risk_config.json").read_text())
        self.derived = json.loads((ARTIFACTS_DIR / "thresholds.json").read_text())
        self.bands = self._resolve_bands()
        port = json.loads((ARTIFACTS_DIR / "portfolio.json").read_text())
        self.loss_params = port["ecl"]["parameters"]
        self.segments = joblib.load(ARTIFACTS_DIR / "segments.joblib")
        self.segment_stats = {s["id"]: s for s in port["segmentation"]["segments"]}
        s = self.config["score"]
        self.factor = s["points_to_double_odds"] / math.log(2)
        self.offset = s["anchor_score"] - self.factor * math.log(s["anchor_odds"])

    def _resolve_bands(self) -> dict:
        """Environment variable, then config file, then the validation-derived value."""
        out = {}
        for key in ("low_max_pd", "high_min_pd"):
            v = os.getenv(f"CREDITWISE_{key.upper()}") or self.config["bands"][key]
            out[key] = float(self.derived[key] if v == "auto" else v)
        if not 0 < out["low_max_pd"] < out["high_min_pd"] < 1:
            raise ValueError(f"Risk bands must satisfy 0 < low < high < 1, got {out}")
        return out

    # --- scoring -------------------------------------------------------------

    def frame(self, borrowers: list[dict]) -> pd.DataFrame:
        """Borrower dicts to the exact input layout used in training."""
        df = pd.DataFrame(borrowers).reindex(columns=MODEL_INPUTS)
        df[NUMERIC_INPUTS] = df[NUMERIC_INPUTS].astype("float64")
        return apply_valid_ranges(df)

    def predict_pd(self, df: pd.DataFrame) -> np.ndarray:
        """Calibrated 36-month probability of default."""
        return self.bundle["calibrator"].predict(self.bundle["pipeline"].predict_proba(df[MODEL_INPUTS])[:, 1])

    def band(self, pd_: float) -> str:
        if pd_ < self.bands["low_max_pd"]:
            return "Low"
        return "High" if pd_ >= self.bands["high_min_pd"] else "Medium"

    def score(self, pd_: float) -> int:
        """Points-to-double-odds score. Higher is safer. This is not a FICO score."""
        s = self.config["score"]
        raw = self.offset + self.factor * math.log((1 - pd_) / pd_)
        return int(round(min(max(raw, s["min"]), s["max"])))

    def assess(self, borrower: dict) -> dict:
        """Full assessment of one borrower."""
        df = self.frame([borrower])
        pd_ = float(self.predict_pd(df)[0])
        contrib, base = self.explainer.contributions(df)
        values = self.explainer.engineered(df).iloc[0]
        # Inputs replaced by a training median, and the ratios built from them
        assumed = {c for c in self.explainer.filled_inputs if pd.isna(df[c].iloc[0])}
        assumed |= {f for f, src in DERIVED_FROM.items() if assumed & set(src)}
        show = lambda f: format_value(f, values[f]) + (" assumed" if f in assumed else "")
        factors = [{
            "feature": f, "label": FEATURE_LABELS[f], "value": show(f), "assumed": f in assumed,
            "log_odds": float(c), "score_points": round(-float(c) * self.factor, 1),
            "effect": "raises risk" if c > 0 else "lowers risk",
        } for f, c in contrib.iloc[0].items()]
        factors.sort(key=lambda x: -abs(x["log_odds"]))
        up = [f for f in factors if f["log_odds"] > 0.005][:6]
        down = [f for f in factors if f["log_odds"] < -0.005][:6]
        band = self.band(pd_)
        warnings = self.input_warnings(df.iloc[0], borrower)
        lp = self.loss_params[str(int(df["term"].iloc[0]))]
        ead = float(df["loan_amnt"].iloc[0]) * lp["ead_factor"]
        seg = int(self.segments["km"].predict(self.segments["prep"].transform(df[self.segments["prep"].feature_names_in_]))[0])
        return {
            "probability_of_default": pd_, "horizon_months": 36, "risk_category": band, "credit_score": self.score(pd_),
            "bands": self.bands, "portfolio_default_rate": self.derived["base_rate"],
            "top_risk_increasing": up, "top_risk_decreasing": down, "all_factors": factors,
            "base_log_odds": base, "baseline_pd": 1 / (1 + math.exp(-base)), "prediction_log_odds": math.log(pd_ / (1 - pd_)),
            "explanation": self.explain_text(pd_, band, up, down),
            "verification_steps": self.verification_steps(df.iloc[0], values, up, band, warnings),
            "data_warnings": warnings,
            "segment": {"id": seg, "name": self.segments["names"][seg],
                        "observed_default_rate": self.segment_stats[seg]["observed_default_rate"]},
            "expected_loss": {"pd": pd_, "ead": ead, "lgd": lp["lgd"], "amount": pd_ * ead * lp["lgd"],
                              "basis": "Model PD (estimated) x historical average EAD and LGD for this term (observed)"},
            "model": {"name": self.bundle["model_name"], "version": self.bundle["version"]},
            "disclaimer": DISCLAIMER,
        }

    # --- wording -------------------------------------------------------------

    def explain_text(self, pd_: float, band: str, up: list, down: list) -> str:
        """Plain summary built only from the numbers above; describes the model, not causes."""
        rel = pd_ / self.derived["base_rate"]
        text = (f"The model estimates a {pd_:.1%} probability of default within 36 months, placing this application in the "
                f"{band} risk band. That is {rel:.1f}x the {self.derived['base_rate']:.1%} default rate seen in the validation portfolio.")
        phrase = lambda fs: ", ".join(f"{f['label'].lower() if not f['label'].startswith('FICO') else f['label']} ({f['value']})" for f in fs[:3])
        if up:
            text += f" The inputs that raised the estimate most were {phrase(up)}."
        if down:
            text += f" The inputs that lowered it most were {phrase(down)}."
        return text + " These are statistical associations learned from past loans, not proven causes."

    def input_warnings(self, row: pd.Series, borrower: dict) -> list[str]:
        """Flag missing inputs and values outside the range the model was trained on."""
        out = []
        for c in NUMERIC_INPUTS:
            given, v = borrower.get(c), row[c]
            if given is not None and pd.isna(v):
                out.append(f"{FEATURE_LABELS[c]} of {given} is not a usable value and was treated as missing.")
                continue
            lo, _, hi = self.bundle["train_ranges"][c]
            if pd.notna(v) and not lo <= v <= hi:
                out.append(f"{FEATURE_LABELS[c]} ({format_value(c, v)}) is outside the usual training range "
                           f"({format_value(c, lo)} to {format_value(c, hi)}); the estimate is less reliable.")
        # A gap in these fields means "none on record", so it must agree with the matching count
        for count, months in (("inq_last_6mths", "mths_since_recent_inq"), ("delinq_2yrs", "mths_since_last_delinq")):
            if row[count] > 0 and pd.isna(row[months]):
                out.append(f"{FEATURE_LABELS[count]} is {row[count]:.0f} but {FEATURE_LABELS[months].lower()} is empty; an empty value means none on record.")
        gaps = [FEATURE_LABELS[c].lower() for c in NUMERIC_INPUTS if c in self.explainer.filled_inputs and pd.isna(row[c])]
        if gaps:
            out.append(f"Not provided, so typical training values were assumed: {', '.join(gaps)}. Add them for a borrower-specific estimate.")
        return out

    def verification_steps(self, row, values, up: list, band: str, warnings: list) -> list[dict]:
        """Rule-based checks. Each one states the condition that triggered it."""
        raised, steps = {f["feature"] for f in up}, []

        def add(when: bool, step: str, why: str):
            if when:
                steps.append({"step": step, "reason": why})

        lti = values["loan_to_income"]
        add(pd.isna(row["annual_inc"]) or (pd.notna(lti) and lti > 0.35) or "annual_inc" in raised,
            "Verify income with recent payslips, tax returns or bank statements",
            "Income is missing, the loan is large relative to income, or income raised the estimate")
        add(pd.isna(row["dti"]) or row["dti"] >= 25,
            "Reconcile declared debts against the credit report and recalculate DTI",
            "Debt-to-income is missing or at least 25%")
        add(pd.isna(row["emp_length"]) or row["emp_length"] < 2, "Confirm employment status and start date with the employer",
            "Employment length is missing or under two years")
        add(row["acc_open_past_24mths"] >= 6 or row["inq_last_6mths"] >= 2,
            "Review recent credit applications for undisclosed or stacked borrowing",
            "Six or more accounts opened in 24 months, or two or more recent inquiries")
        add(row["delinq_2yrs"] >= 1 or row["pub_rec"] >= 1 or row["pub_rec_bankruptcies"] >= 1,
            "Ask for details and evidence of resolution for past delinquencies or public records",
            "The credit file shows a delinquency, public record or bankruptcy")
        add(row["revol_util"] >= 80, "Check current card balances and limits", "Revolving utilisation is at least 80%")
        add(row["purpose"] == "small_business", "Request business financials and evidence of trading history", "Loan purpose is small business")
        add(bool(warnings), "Check the entered data against source documents", "One or more inputs are missing or unusual")
        add(band == "High", "Refer to a senior analyst for a documented manual review", "The estimate falls in the High risk band")
        if not steps:
            steps.append({"step": "Complete standard identity and document checks", "reason": "No specific trigger was found"})
        return steps


@lru_cache(maxsize=1)
def get_engine() -> ScoringEngine:
    """Shared engine instance."""
    return ScoringEngine()
