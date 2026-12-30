"""Shared grouping definitions so charts, audits and the API always bucket loans the same way."""
from __future__ import annotations

import numpy as np
import pandas as pd

INF = np.inf
NUMERIC_BANDS = {
    "income_band": ("annual_inc", [0, 30e3, 50e3, 75e3, 100e3, 150e3, INF],
                    ["Under $30K", "$30K-50K", "$50K-75K", "$75K-100K", "$100K-150K", "$150K and over"]),
    "loan_amount_band": ("loan_amnt", [0, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, INF],
                         ["Under $5K", "$5K-10K", "$10K-15K", "$15K-20K", "$20K-25K", "$25K-30K", "$30K and over"]),
    "interest_rate_band": ("int_rate", [0, 8, 11, 14, 17, 20, 24, INF],
                           ["Under 8%", "8-11%", "11-14%", "14-17%", "17-20%", "20-24%", "24% and over"]),
    "dti_band": ("dti", [0, 5, 10, 15, 20, 25, 30, INF],
                 ["Under 5", "5-10", "10-15", "15-20", "20-25", "25-30", "30 and over"]),
    "fico_band": ("fico_score", [0, 680, 700, 720, 740, 780, INF],
                  ["Under 680", "680-699", "700-719", "720-739", "740-779", "780 and over"]),
    "credit_history_band": ("credit_history_years", [0, 5, 10, 15, 20, 30, INF],
                            ["Under 5 years", "5-10 years", "10-15 years", "15-20 years", "20-30 years", "30+ years"]),
    "employment_band": ("emp_length", [0, 2, 5, 10, INF],
                        ["Under 2 years", "2-4 years", "5-9 years", "10+ years"]),
}

_NE = "CT ME MA NH RI VT NJ NY PA"
_MW = "IL IN MI OH WI IA KS MN MO NE ND SD"
_SO = "DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX"
REGION = {**{s: "Northeast" for s in _NE.split()}, **{s: "Midwest" for s in _MW.split()},
          **{s: "South" for s in _SO.split()}}

PURPOSE_LABELS = {
    "debt_consolidation": "Debt consolidation", "credit_card": "Credit card refinancing",
    "home_improvement": "Home improvement", "other": "Other", "major_purchase": "Major purchase",
    "medical": "Medical", "small_business": "Small business", "car": "Car", "vacation": "Vacation",
    "moving": "Moving", "house": "House", "wedding": "Wedding", "renewable_energy": "Renewable energy",
    "educational": "Educational",
}
HOME_LABELS = {"MORTGAGE": "Mortgage", "RENT": "Rent", "OWN": "Own", "OTHER": "Other"}

DIMENSIONS = {
    "purpose": "Loan purpose", "income_band": "Annual income", "loan_amount_band": "Loan amount",
    "interest_rate_band": "Interest rate", "dti_band": "Debt-to-income ratio", "fico_band": "FICO score",
    "credit_history_band": "Credit history length", "employment_band": "Employment length",
    "home_ownership": "Home ownership", "grade": "LendingClub grade", "region": "US region",
    "issue_month": "Origination month",
}


def band(df: pd.DataFrame, name: str) -> pd.Series:
    """Left-closed bucket label for one numeric dimension; missing values become 'Not reported'."""
    col, edges, labels = NUMERIC_BANDS[name]
    out = pd.cut(df[col], edges, right=False, labels=labels).astype("object")
    return out.fillna("Not reported")


def add_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach every grouping column available from the frame."""
    out = pd.DataFrame(index=df.index)
    for name, (col, _, _) in NUMERIC_BANDS.items():
        if col in df:
            out[name] = band(df, name)
    if "purpose" in df:
        out["purpose"] = df["purpose"].map(PURPOSE_LABELS).fillna("Other")
    if "home_ownership" in df:
        out["home_ownership"] = df["home_ownership"].map(HOME_LABELS)
    if "addr_state" in df:
        out["region"] = df["addr_state"].map(REGION).fillna("West")
    if "grade" in df:
        out["grade"] = df["grade"]
    if "issue_date" in df:
        out["issue_month"] = df["issue_date"].dt.strftime("%Y-%m")
    return out


def band_order(dim: str, label: str) -> int:
    """Natural order for ordered bands, so '$30K-50K' never sorts alphabetically."""
    if dim in NUMERIC_BANDS:
        labels = NUMERIC_BANDS[dim][2]
        return labels.index(label) if label in labels else len(labels)
    return 0
