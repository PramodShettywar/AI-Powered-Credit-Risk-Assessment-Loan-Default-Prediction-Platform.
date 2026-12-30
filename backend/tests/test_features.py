"""Feature engineering and preprocessing behaviour."""
import numpy as np
import pandas as pd
import pytest

from creditwise.features.pipeline import (MODEL_INPUTS, FeatureEngineer, RareMissingFiller, linear_preprocessor,
                                          source_feature, tree_preprocessor)


def test_engineered_ratios(borrower):
    out = FeatureEngineer().fit_transform(pd.DataFrame([borrower]))
    assert out["loan_to_income"].iloc[0] == pytest.approx(15000 / 65000)
    assert out["principal_to_income"].iloc[0] == pytest.approx((15000 / 36) / (65000 / 12))
    assert out["open_account_share"].iloc[0] == pytest.approx(10 / 22)
    assert out["ever_delinquent"].iloc[0] == 0


def test_features_depend_only_on_their_own_row(loans):
    """Row-wise features cannot leak information between borrowers."""
    X = loans[MODEL_INPUTS].head(200)
    fe = FeatureEngineer().fit(X)
    pd.testing.assert_frame_equal(fe.transform(X).iloc[[7]], fe.transform(X.iloc[[7]]))


def test_statistics_come_from_training_rows_only(loans):
    a, b = loans[MODEL_INPUTS].iloc[:1500], loans[MODEL_INPUTS].iloc[1500:].copy()
    prep = linear_preprocessor().fit(a)
    before = prep.transform(a.head(5))
    b["annual_inc"] = 9e6  # extreme later data must not affect the fitted pipeline
    prep.transform(b)
    pd.testing.assert_frame_equal(before, prep.transform(a.head(5)))


def test_rarely_missing_inputs_are_filled_and_informative_gaps_kept(loans):
    X = loans[MODEL_INPUTS]
    f = RareMissingFiller().fit(X)
    gap = X.head(1).assign(tot_cur_bal=np.nan, mths_since_last_delinq=np.nan)
    out = f.transform(gap)
    assert out["tot_cur_bal"].iloc[0] == X["tot_cur_bal"].median()
    assert np.isnan(out["mths_since_last_delinq"].iloc[0])


def test_unseen_category_and_all_missing_row(loans):
    X = loans[MODEL_INPUTS]
    odd = X.head(1).assign(purpose="space_travel", home_ownership="IGLOO")
    odd[[c for c in MODEL_INPUTS if c not in ("purpose", "home_ownership")]] = np.nan
    for prep in (tree_preprocessor(), linear_preprocessor()):
        Z = prep.fit(X).transform(odd)
        assert Z.shape[0] == 1
    assert np.isfinite(Z.to_numpy()).all()  # linear pipeline must leave no gaps


def test_encoded_names_map_back():
    assert source_feature("purpose_car") == "purpose"
    assert source_feature("missingindicator_emp_length") == "emp_length"
    assert source_feature("dti") == "dti"
