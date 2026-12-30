"""One preprocessing pipeline shared by training and inference.

Every fitted statistic (medians, winsor limits, scales, category levels) is learned
from the training split only and stored inside the saved pipeline object.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_INPUTS = [
    "loan_amnt", "term", "annual_inc", "emp_length", "dti", "fico_score", "credit_history_years",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies",
    "revol_bal", "revol_util", "mths_since_last_delinq", "mort_acc", "acc_open_past_24mths",
    "tot_cur_bal", "total_rev_hi_lim", "bc_util", "mths_since_recent_inq",
]
CATEGORICAL_INPUTS = ["purpose", "home_ownership"]
MODEL_INPUTS = NUMERIC_INPUTS + CATEGORICAL_INPUTS

# Inputs each engineered feature is built from
DERIVED_FROM = {
    "loan_to_income": ["annual_inc"], "principal_to_income": ["annual_inc"],
    "revol_bal_to_income": ["revol_bal", "annual_inc"], "total_balance_to_income": ["tot_cur_bal", "annual_inc"],
    "open_account_share": ["open_acc", "total_acc"],
}
ENGINEERED = [
    "loan_to_income", "principal_to_income", "revol_bal_to_income",
    "total_balance_to_income", "open_account_share", "ever_delinquent",
]
NUMERIC_FEATURES = NUMERIC_INPUTS + ENGINEERED

# Heavily right-skewed amounts, log-scaled for the linear model
SKEWED = ["annual_inc", "revol_bal", "tot_cur_bal", "total_rev_hi_lim",
          "revol_bal_to_income", "total_balance_to_income"]

# Economically justified directions (+1: more of it can only raise PD). These keep
# explanations sensible, e.g. a higher FICO can never increase the predicted risk.
MONOTONE = {
    "fico_score": -1, "annual_inc": -1, "credit_history_years": -1,
    "dti": 1, "term": 1, "loan_to_income": 1, "principal_to_income": 1,
    "inq_last_6mths": 1, "acc_open_past_24mths": 1, "delinq_2yrs": 1,
    "pub_rec": 1, "pub_rec_bankruptcies": 1,
}

FEATURE_LABELS = {
    "loan_amnt": "Loan amount", "term": "Loan term", "annual_inc": "Annual income",
    "emp_length": "Employment length", "dti": "Debt-to-income ratio", "fico_score": "FICO score",
    "credit_history_years": "Length of credit history", "delinq_2yrs": "Delinquencies (last 2 years)",
    "inq_last_6mths": "Credit inquiries (last 6 months)", "open_acc": "Open credit accounts",
    "total_acc": "Total credit accounts", "pub_rec": "Derogatory public records",
    "pub_rec_bankruptcies": "Bankruptcies on record", "revol_bal": "Revolving balance",
    "revol_util": "Revolving utilisation", "mths_since_last_delinq": "Months since last delinquency",
    "mort_acc": "Mortgage accounts", "acc_open_past_24mths": "Accounts opened (last 24 months)",
    "tot_cur_bal": "Total current balance", "total_rev_hi_lim": "Total revolving limit",
    "bc_util": "Bankcard utilisation", "mths_since_recent_inq": "Months since last inquiry",
    "loan_to_income": "Loan-to-income ratio", "principal_to_income": "Monthly principal vs income",
    "revol_bal_to_income": "Revolving balance vs income",
    "total_balance_to_income": "Total balance vs income",
    "open_account_share": "Share of accounts still open", "ever_delinquent": "Any recorded delinquency",
    "purpose": "Loan purpose", "home_ownership": "Home ownership",
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-wise ratios. Uses only the row itself, so it cannot leak across rows."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[MODEL_INPUTS].copy()
        df[NUMERIC_INPUTS] = df[NUMERIC_INPUTS].astype("float64")
        income = df["annual_inc"].where(df["annual_inc"] > 0)
        df["loan_to_income"] = df["loan_amnt"] / income
        df["principal_to_income"] = (df["loan_amnt"] / df["term"]) / (income / 12)
        df["revol_bal_to_income"] = df["revol_bal"] / income
        df["total_balance_to_income"] = df["tot_cur_bal"] / income
        df["open_account_share"] = df["open_acc"] / df["total_acc"].where(df["total_acc"] > 0)
        df["ever_delinquent"] = df["mths_since_last_delinq"].notna().astype("float64")
        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_INPUTS + ENGINEERED)


class RareMissingFiller(BaseEstimator, TransformerMixin):
    """Fill numeric inputs that were (almost) never missing in training with their training median.

    A model cannot learn what a missing value means when it hardly ever saw one, so leaving
    the gap would give arbitrary results. Inputs that are often missing (such as months since
    last delinquency) carry real information and are left as they are.
    """

    def __init__(self, max_missing: float = 0.02):
        self.max_missing = max_missing

    def fit(self, X: pd.DataFrame, y=None):
        num = X[NUMERIC_INPUTS].astype("float64")
        rare = num.columns[num.isna().mean() <= self.max_missing]
        self.fill_ = {c: float(num[c].median()) for c in rare}
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[MODEL_INPUTS].copy()
        X[NUMERIC_INPUTS] = X[NUMERIC_INPUTS].astype("float64")
        return X.fillna(self.fill_)

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_INPUTS)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training 0.5%-99.5% range to limit outlier leverage."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        self.lo_ = np.nanquantile(np.asarray(X, dtype=float), self.lower, axis=0)
        self.hi_ = np.nanquantile(np.asarray(X, dtype=float), self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return X.clip(self.lo_, self.hi_, axis=1) if hasattr(X, "iloc") else np.clip(X, self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_)


def _one_hot() -> OneHotEncoder:
    """Rare and unseen categories share an 'infrequent' level instead of failing."""
    return OneHotEncoder(min_frequency=200, handle_unknown="infrequent_if_exist",
                         sparse_output=False, dtype=np.float32)


def tree_preprocessor() -> Pipeline:
    """Trees split on raw values and learn from informative gaps natively, so no scaling is needed."""
    encode = ColumnTransformer(
        [("num", "passthrough", NUMERIC_FEATURES), ("cat", _one_hot(), CATEGORICAL_INPUTS)],
        verbose_feature_names_out=False)
    return Pipeline([("fill", RareMissingFiller()), ("engineer", FeatureEngineer()), ("encode", encode)]).set_output(transform="pandas")


def linear_preprocessor() -> Pipeline:
    """Logistic regression needs winsorising, log scaling, imputation and standardisation."""
    plain = [c for c in NUMERIC_FEATURES if c not in SKEWED]
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    tail = [("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]
    encode = ColumnTransformer([
        ("num", Pipeline([("clip", Winsorizer()), *tail]), plain),
        ("log", Pipeline([("clip", Winsorizer()), ("log1p", log), *tail]), SKEWED),
        ("cat", _one_hot(), CATEGORICAL_INPUTS),
    ], verbose_feature_names_out=False)
    return Pipeline([("fill", RareMissingFiller()), ("engineer", FeatureEngineer()), ("encode", encode)]).set_output(transform="pandas")


def source_feature(column: str) -> str:
    """Map an encoded column (e.g. 'purpose_car') back to the feature a user recognises."""
    column = column.removeprefix("missingindicator_")
    for cat in CATEGORICAL_INPUTS:
        if column.startswith(cat + "_"):
            return cat
    return column


def monotone_vector(columns) -> list[int]:
    """Constraint per encoded column, in model input order."""
    return [MONOTONE.get(c, 0) for c in columns]
