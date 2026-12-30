"""Model training, calibration, selection and reproducibility."""
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from creditwise.features.pipeline import MODEL_INPUTS, tree_preprocessor
from creditwise.models.calibration import Calibrator
from creditwise.models.evaluate import band_table, derive_bands, select_champion
from creditwise.models.metrics import probability_metrics, psi, threshold_metrics
from creditwise.models.zoo import build

SMALL = {
    "logistic": {"C": 0.1}, "random_forest": {"max_depth": 6, "min_samples_leaf": 30, "max_features": 0.3},
    "xgboost": {"n_estimators": 40, "max_depth": 3}, "lightgbm": {"n_estimators": 40, "num_leaves": 8}, "catboost": {"iterations": 40, "depth": 4},
}


@pytest.mark.parametrize("name", SMALL)
def test_each_model_trains_learns_and_is_reproducible(name, loans):
    a, b = loans.iloc[:3500], loans.iloc[3500:]
    cols = None if name == "logistic" else list(tree_preprocessor().fit(a[MODEL_INPUTS]).get_feature_names_out())
    fit = lambda: build(name, SMALL[name], cols, 2).fit(a[MODEL_INPUTS], a["default_36m"]).predict_proba(b[MODEL_INPUTS])[:, 1]
    p, again = fit(), fit()
    assert roc_auc_score(b["default_36m"], p) > 0.6
    np.testing.assert_allclose(p, again, rtol=1e-6)


@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_calibration_keeps_ranking_and_fixes_bias(method):
    rng = np.random.default_rng(0)
    true = rng.uniform(0.02, 0.5, 20_000)
    y, biased = rng.binomial(1, true), true ** 0.5
    p = Calibrator(method).fit(biased, y).predict(biased)
    assert (np.diff(p[np.argsort(biased)]) >= -1e-12).all()
    if method != "none":
        assert abs(p.mean() - y.mean()) < 0.005


def test_selection_rule():
    m = lambda auc, ll: {"roc_auc": auc, "log_loss": ll}
    assert select_champion({"logistic": m(.699, .5), "lightgbm": m(.70, .4)})[0] == "logistic"
    assert select_champion({"logistic": m(.60, .5), "lightgbm": m(.70, .41), "xgboost": m(.699, .40)})[0] == "xgboost"
    assert select_champion({"logistic": m(.60, .5), "lightgbm": m(.70, .41), "random_forest": m(.70, .40)})[0] == "lightgbm"


def test_bands_hit_their_targets_and_partition_the_book():
    rng = np.random.default_rng(1)
    p = rng.beta(2, 10, 50_000)
    y = rng.binomial(1, p)
    b = derive_bands(y, p, {"low_target_multiple_of_base_rate": 0.5, "high_target_multiple_of_base_rate": 1.75})
    t = {r["band"]: r for r in band_table(y, p, b)}
    assert t["Low"]["observed_default_rate"] <= 0.52 * y.mean() and t["High"]["observed_default_rate"] >= 1.73 * y.mean()
    assert sum(r["n"] for r in t.values()) == len(y)


def test_metrics_on_known_values():
    m = threshold_metrics([0, 0, 1, 1], [.1, .6, .4, .9], 0.5)
    assert m["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1} and m["precision"] == m["recall"] == m["f1"] == 0.5
    assert probability_metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .8, .9]))["roc_auc"] == 1


def test_psi_detects_shift_only_when_present():
    x = np.random.default_rng(0).normal(size=20_000)
    assert psi(x[:10_000], x[10_000:]) < 0.01 < 0.25 < psi(x, x + 1)


def test_warns_when_the_chosen_model_cannot_be_deployed():
    from creditwise.models.evaluate import serving_package_warning
    runtime = (Path(__file__).parents[2] / "requirements.txt").read_text()
    assert serving_package_warning("lightgbm", runtime) is None
    assert "add catboost" in serving_package_warning("catboost", runtime)
    assert serving_package_warning("catboost", runtime + "catboost==1.2.10\n") is None
