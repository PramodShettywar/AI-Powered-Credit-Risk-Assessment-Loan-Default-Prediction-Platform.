"""Data validation, labelling and leakage prevention."""
import numpy as np
import pandas as pd
import pytest

from creditwise.data import schema
from creditwise.data.prepare import SPLITS, prepare, validate_processed
from creditwise.features.pipeline import MODEL_INPUTS


def test_label_uses_fixed_36_month_horizon(raw):
    y = prepare(raw)["default_36m"]
    assert y.iloc[0] == 0          # repaid
    assert y.iloc[1] == 1          # stopped paying in month 10
    assert y.iloc[2] == 0          # stopped paying in month 48, outside the horizon
    assert pd.isna(y.iloc[3])      # issued too recently to be labelled, even though it defaulted
    assert y.iloc[4] == 0          # still paying after 36 months
    assert y.iloc[5] == 1          # never made a payment


def test_impossible_values_become_missing(raw):
    d = prepare(raw)
    assert np.isnan(d["annual_inc"].iloc[1]) and d["dti"].iloc[1:3].isna().all()
    assert d["emp_length"].iloc[:3].tolist()[:2] == [10, 0] and np.isnan(d["emp_length"].iloc[2])
    assert d["home_ownership"].tolist() == ["RENT", "OTHER", "OWN", "MORTGAGE", "OTHER", "RENT"]
    assert d["credit_history_years"].iloc[0] == 10


def test_observed_loss_only_for_charged_off_loans(raw):
    d = prepare(raw)
    assert np.isnan(d["lgd_observed"].iloc[0])
    assert d["ead_observed"].iloc[1] == 8000 and d["lgd_observed"].iloc[1] == pytest.approx(1 - 800 / 8000)


def test_no_leaky_or_protected_field_reaches_the_model():
    banned = schema.FORBIDDEN_MODEL_INPUTS | schema.PROTECTED_OR_PROXY | set(schema.LENDER_PRICING_COLUMNS)
    assert not banned & set(MODEL_INPUTS)


def test_changing_the_outcome_never_changes_the_inputs(raw):
    """Stronger than a name check: rewrite everything recorded after origination."""
    changed = raw.assign(loan_status="Fully Paid", last_pymnt_d="Feb-2019", total_rec_prncp=1.0, recoveries=5.0, out_prncp=99.0)
    pd.testing.assert_frame_equal(prepare(raw)[MODEL_INPUTS], prepare(changed)[MODEL_INPUTS])


def test_splits_are_strictly_ordered_in_time():
    edges = [pd.Timestamp(t) for s in SPLITS.values() for t in s]
    assert edges == sorted(edges) and len(set(edges)) == len(edges)


def test_validation_gate_catches_bad_data(raw):
    good = prepare(raw)
    assert validate_processed(good) == []
    assert "duplicate loan ids" in validate_processed(pd.concat([good, good]))
    assert any("FICO" in p for p in validate_processed(good.assign(fico_score=900.0)))
