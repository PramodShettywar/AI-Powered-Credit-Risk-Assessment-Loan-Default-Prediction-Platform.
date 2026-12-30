"""Inference, SHAP explanations and training/serving consistency."""
import math

import numpy as np
import pytest

from creditwise.data.prepare import prepare
from creditwise.features.pipeline import MODEL_INPUTS


def as_input(row):
    return {k: (None if isinstance(row[k], float) and math.isnan(row[k]) else row[k]) for k in MODEL_INPUTS}


def test_serving_reproduces_the_offline_predictions(engine, loans):
    """The PD stored during evaluation must equal the PD served today, for every sample loan."""
    served = engine.predict_pd(engine.frame([as_input(r) for r in loans.to_dict("records")]))
    np.testing.assert_allclose(served, loans["pd"], rtol=1e-6)


def test_raw_path_equals_api_path(engine, raw):
    """Raw file -> training preparation gives the same PD as posting the same borrower as JSON."""
    df = prepare(raw)
    offline = engine.predict_pd(df[MODEL_INPUTS])
    online = [engine.assess(as_input(r))["probability_of_default"] for r in df[MODEL_INPUTS].to_dict("records")]
    np.testing.assert_allclose(online, offline, rtol=1e-9)


def test_shap_contributions_add_up_to_the_served_pd(engine, loans):
    df = engine.frame([as_input(r) for r in loans.head(300).to_dict("records")])
    contrib, base = engine.explainer.contributions(df)
    rebuilt = 1 / (1 + np.exp(-(base + contrib.sum(axis=1))))
    np.testing.assert_allclose(rebuilt, engine.predict_pd(df), rtol=1e-4)


def test_explanation_structure(engine, borrower):
    r = engine.assess(borrower)
    assert all(f["log_odds"] > 0 for f in r["top_risk_increasing"]) and all(f["log_odds"] < 0 for f in r["top_risk_decreasing"])
    assert f"{r['probability_of_default']:.1%}" in r["explanation"]
    total = r["base_log_odds"] + sum(f["log_odds"] for f in r["all_factors"])
    assert total == pytest.approx(r["prediction_log_odds"], abs=1e-4)
    assert not {"approve", "reject"} & set(r["explanation"].lower().split())


@pytest.mark.parametrize("field,safer,riskier", [
    ("fico_score", 780, 660), ("annual_inc", 150000, 30000), ("dti", 5, 35), ("term", 36, 60), ("inq_last_6mths", 0, 4), ("acc_open_past_24mths", 0, 10)])
def test_risk_moves_in_the_sensible_direction(engine, borrower, field, safer, riskier):
    pd_ = lambda v: engine.assess({**borrower, field: v})["probability_of_default"]
    assert pd_(safer) <= pd_(riskier)


def test_bands_and_score_are_consistent(engine):
    lo, hi = engine.bands["low_max_pd"], engine.bands["high_min_pd"]
    assert [engine.band(p) for p in (lo - 1e-6, lo, hi - 1e-6, hi)] == ["Low", "Medium", "Medium", "High"]
    s = [engine.score(p) for p in (1e-9, 0.05, 0.2, 0.5, 1 - 1e-9)]
    assert s == sorted(s, reverse=True) and s[0] == 850 and s[-1] == 300


def test_thresholds_can_be_overridden(monkeypatch, engine):
    monkeypatch.setenv("CREDITWISE_LOW_MAX_PD", "0.05")
    assert engine._resolve_bands()["low_max_pd"] == 0.05
    monkeypatch.setenv("CREDITWISE_LOW_MAX_PD", "0.9")
    with pytest.raises(ValueError):
        engine._resolve_bands()


def test_missing_inputs_are_disclosed_and_do_not_look_safe(engine, borrower):
    sparse = {k: borrower[k] for k in ("loan_amnt", "term", "purpose", "annual_inc", "home_ownership", "fico_score")}
    r = engine.assess(sparse)
    assert any("typical training values were assumed" in w for w in r["data_warnings"])
    assert all("assumed" in f["value"] for f in r["all_factors"] if f["feature"] in ("tot_cur_bal", "open_account_share"))
    assert r["probability_of_default"] > 0.08


def test_out_of_range_and_contradictory_inputs_warn(engine, borrower):
    assert any("outside the usual training range" in w for w in engine.assess({**borrower, "annual_inc": 5_000_000})["data_warnings"])
    assert any("none on record" in w for w in engine.assess({**borrower, "delinq_2yrs": 2})["data_warnings"])
    assert engine.assess(borrower)["data_warnings"] == []
