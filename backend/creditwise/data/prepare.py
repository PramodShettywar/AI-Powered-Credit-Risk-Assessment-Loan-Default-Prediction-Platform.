"""Clean raw loans, build the 36-month default label and assign out-of-time splits.

Label
-----
``default_36m`` = 1 when the loan was charged off and the borrower's last payment
fell within 36 months of origination. Only loans issued up to 2015-10 are labelled:
the snapshot ends 2019-03 and a charge-off follows about 5 months after the last
payment, so later loans have not had time to reveal their outcome (right-censoring).
Loans still being repaid after 36 months are non-defaults at this horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..paths import LOANS_PARQUET, PROCESSED_DIR
from .ingest import INGESTED
from .schema import DEFAULT_STATUSES, apply_valid_ranges

HORIZON_MONTHS = 36
LABEL_CUTOFF = pd.Timestamp("2015-10-01")   # last origination month with a complete outcome
MODEL_START = pd.Timestamp("2012-10-01")    # bureau fields are fully populated from here

# Out-of-time splits: each period is strictly later than the one before it
SPLITS = {
    "train": ("2012-10-01", "2014-06-01"),
    "calibration": ("2014-07-01", "2014-09-01"),
    "validation": ("2014-10-01", "2014-12-01"),
    "test": ("2015-01-01", "2015-10-01"),
}

HOME_MAP = {"MORTGAGE": "MORTGAGE", "RENT": "RENT", "OWN": "OWN"}


def months_between(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole calendar months from start to end."""
    return (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)


def parse_emp_length(s: pd.Series) -> pd.Series:
    """'< 1 year' -> 0, '10+ years' -> 10, missing stays missing."""
    years = s.str.extract(r"(\d+)")[0].astype("float64")
    return years.mask(s.str.startswith("<", na=False), 0.0)


def to_model_inputs(raw: pd.DataFrame) -> pd.DataFrame:
    """Map raw LendingClub fields to the canonical borrower inputs used by the API and the model."""
    issue = pd.to_datetime(raw["issue_d"], format="%b-%Y")
    first_line = pd.to_datetime(raw["earliest_cr_line"], format="%b-%Y")
    out = pd.DataFrame({
        "loan_amnt": raw["loan_amnt"],
        "term": raw["term"].str.extract(r"(\d+)")[0].astype("float64"),
        "purpose": raw["purpose"].str.lower(),
        "annual_inc": raw["annual_inc"],
        "emp_length": parse_emp_length(raw["emp_length"]),
        "home_ownership": raw["home_ownership"].map(HOME_MAP).fillna("OTHER"),
        "dti": raw["dti"],
        "fico_score": (raw["fico_range_low"] + raw["fico_range_high"]) / 2,
        "credit_history_years": months_between(first_line, issue) / 12,
    })
    same_name = ["delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc", "pub_rec",
                 "pub_rec_bankruptcies", "revol_bal", "revol_util", "mths_since_last_delinq",
                 "mort_acc", "acc_open_past_24mths", "tot_cur_bal", "total_rev_hi_lim",
                 "bc_util", "mths_since_recent_inq"]
    out[same_name] = raw[same_name]
    return apply_valid_ranges(out)


def build_label(raw: pd.DataFrame, issue: pd.Series) -> pd.Series:
    """36-month default flag; <NA> where the outcome is not yet observable."""
    defaulted = raw["loan_status"].isin(DEFAULT_STATUSES)
    last_pay = pd.to_datetime(raw["last_pymnt_d"], format="%b-%Y")
    months = months_between(issue, last_pay).fillna(0)  # never paid = month 0
    label = (defaulted & (months <= HORIZON_MONTHS)).astype("Int8")
    return label.mask(issue > LABEL_CUTOFF)


def assign_split(issue: pd.Series, individual: pd.Series) -> pd.Series:
    """Label each loan with its out-of-time split, or 'none' if unused for modelling."""
    split = pd.Series("none", index=issue.index, dtype="object")
    for name, (lo, hi) in SPLITS.items():
        split[issue.between(lo, hi) & individual] = name
    return split


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Full raw-to-processed transformation."""
    issue = pd.to_datetime(raw["issue_d"], format="%b-%Y")
    df = to_model_inputs(raw)
    df.insert(0, "loan_id", raw["id"])
    df["issue_date"] = issue
    df["default_36m"] = build_label(raw, issue)
    individual = raw["application_type"].eq("Individual")
    df["split"] = assign_split(issue, individual)

    # Context for grouping and benchmarks; never model inputs
    df["individual"] = individual
    df["addr_state"] = raw["addr_state"]
    df["grade"] = raw["grade"]
    df["sub_grade"] = raw["sub_grade"]
    df["int_rate"] = raw["int_rate"]
    df["funded_amnt"] = raw["funded_amnt"]
    df["out_prncp"] = raw["out_prncp"]
    df["loan_status"] = raw["loan_status"]

    # Observed loss quantities, defined only for loans that actually charged off
    co = raw["loan_status"].isin(DEFAULT_STATUSES)
    ead = (raw["funded_amnt"] - raw["total_rec_prncp"]).clip(lower=0).where(co)
    net_recovery = (raw["recoveries"] - raw["collection_recovery_fee"]).clip(lower=0).where(co)
    df["ead_observed"] = ead
    df["net_recovery"] = net_recovery
    df["lgd_observed"] = (1 - net_recovery / ead.where(ead > 0)).clip(0, 1)
    return df


def validate_processed(df: pd.DataFrame) -> list[str]:
    """Data-quality gates. Returns a list of problems (empty means the data passed)."""
    problems = []
    if df["loan_id"].duplicated().any():
        problems.append("duplicate loan ids")
    if df["loan_amnt"].isna().any() or (df["loan_amnt"] <= 0).any():
        problems.append("missing or non-positive loan amounts")
    if not df["term"].isin([36, 60]).all():
        problems.append("unexpected loan terms")
    if not df["fico_score"].dropna().between(300, 850).all():
        problems.append("FICO outside 300-850")
    if df.loc[df["split"] != "none", "default_36m"].isna().any():
        problems.append("unlabelled loans inside a modelling split")
    bounds = df[df["split"] != "none"].groupby("split")["issue_date"].agg(["min", "max"])
    order = [s for s in SPLITS if s in bounds.index]
    for a, b in zip(order, order[1:]):
        if bounds.loc[a, "max"] >= bounds.loc[b, "min"]:
            problems.append(f"split {a} overlaps {b} in time")
    return problems


if __name__ == "__main__":
    frame = prepare(pd.read_parquet(INGESTED))
    issues = validate_processed(frame)
    if issues:
        raise SystemExit("Data validation FAILED: " + "; ".join(issues))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(LOANS_PARQUET, index=False)
    s = frame[frame["split"] != "none"]
    print("Validation passed.")
    print(s.groupby("split")["default_36m"].agg(["size", "mean"]).loc[list(SPLITS)])
