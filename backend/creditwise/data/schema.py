"""Column contracts: which raw columns may be read, and what each may be used for.

Leakage prevention starts here. Model inputs are an explicit *allow-list* of
fields known when the borrower applies; everything recorded after origination
is listed separately and may only be used to build labels or observed losses.
"""
from __future__ import annotations

import pandas as pd

# Fields known at application time and permitted as model inputs
APPLICATION_COLUMNS = [
    "loan_amnt", "term", "purpose", "annual_inc", "emp_length", "home_ownership", "dti",
]
BUREAU_COLUMNS = [
    "fico_range_low", "fico_range_high", "earliest_cr_line", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies", "revol_bal", "revol_util",
    "mths_since_last_delinq", "mort_acc", "acc_open_past_24mths", "tot_cur_bal",
    "total_rev_hi_lim", "bc_util", "mths_since_recent_inq",
]

# Known at origination, but outputs of LendingClub's own risk pricing. Kept for
# benchmarking and analytics, never used by the production model.
LENDER_PRICING_COLUMNS = ["int_rate", "grade", "sub_grade", "installment"]

# Descriptive fields used for grouping only
CONTEXT_COLUMNS = ["id", "issue_d", "addr_state", "application_type", "verification_status", "funded_amnt"]

# Recorded AFTER origination: label and loss construction only
OUTCOME_COLUMNS = [
    "loan_status", "last_pymnt_d", "total_rec_prncp", "recoveries",
    "collection_recovery_fee", "out_prncp",
]

# Any of these reaching the model is target leakage (asserted in tests)
FORBIDDEN_MODEL_INPUTS = set(OUTCOME_COLUMNS) | {
    "total_pymnt", "total_pymnt_inv", "total_rec_int", "total_rec_late_fee", "last_pymnt_amnt",
    "next_pymnt_d", "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "out_prncp_inv", "hardship_flag", "debt_settlement_flag", "settlement_status",
    "pymnt_plan", "funded_amnt_inv",
}

# Excluded from the model on fairness grounds (protected, or a likely proxy)
PROTECTED_OR_PROXY = {
    "addr_state", "zip_code", "emp_title", "personal_status", "sex", "age", "foreign_worker",
}

RAW_COLUMNS = (
    CONTEXT_COLUMNS + APPLICATION_COLUMNS + BUREAU_COLUMNS + LENDER_PRICING_COLUMNS + OUTCOME_COLUMNS
)

DEFAULT_STATUSES = {
    "Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off",
}

# Values outside these ranges are data errors and become missing (reported in the EDA)
VALID_RANGES = {
    "annual_inc": (1_000, 10_000_000),
    "dti": (0, 100),
    "revol_util": (0, 200),
    "bc_util": (0, 200),
    "credit_history_years": (0, 80),
}


def apply_valid_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible values into missing so the pipeline can handle them explicitly."""
    df = df.copy()
    for col, (lo, hi) in VALID_RANGES.items():
        df[col] = df[col].where(df[col].between(lo, hi))
    return df
