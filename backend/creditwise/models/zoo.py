"""Model definitions: how each candidate is built and which hyperparameters are searched."""
from __future__ import annotations

import optuna
from sklearn.pipeline import Pipeline

from ..features.pipeline import linear_preprocessor, monotone_vector, tree_preprocessor

SEED = 42
MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
}


def suggest(name: str, t: optuna.Trial) -> dict:
    """Search space per model."""
    if name == "logistic":
        return {"C": t.suggest_float("C", 1e-4, 10, log=True)}
    if name == "random_forest":
        return {
            "max_depth": t.suggest_int("max_depth", 8, 18),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 20, 150, log=True),
            "max_features": t.suggest_float("max_features", 0.15, 0.5),
        }
    if name == "xgboost":
        return {
            "n_estimators": t.suggest_int("n_estimators", 200, 700, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "max_depth": t.suggest_int("max_depth", 3, 6),
            "min_child_weight": t.suggest_float("min_child_weight", 5, 100, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 0.1, 30, log=True),
        }
    if name == "lightgbm":
        return {
            "n_estimators": t.suggest_int("n_estimators", 200, 700, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "num_leaves": t.suggest_int("num_leaves", 8, 48, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 50, 800, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 0.1, 30, log=True),
        }
    if name == "catboost":
        return {
            "iterations": t.suggest_int("iterations", 200, 600, step=50),
            "learning_rate": t.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "depth": t.suggest_int("depth", 4, 7),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True),
        }
    raise ValueError(name)


def build(name: str, params: dict, columns: list[str] | None = None, n_jobs: int = 4) -> Pipeline:
    """Create an unfitted preprocessing + classifier pipeline.

    ``columns`` are the encoded column names, needed to align monotonic constraints.
    No class weights or resampling are used: they would distort the predicted
    probabilities, and probability quality is the point of a PD model.
    """
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        return Pipeline([("prep", linear_preprocessor()),
                         ("model", LogisticRegression(max_iter=1000, **params))])
    mono = monotone_vector(columns) if columns is not None else None
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=200, max_samples=0.5, n_jobs=n_jobs,
                                       random_state=SEED, **params)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=n_jobs, random_state=SEED,
                              monotone_constraints=tuple(mono) if mono else None, **params)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_jobs=n_jobs, random_state=SEED, subsample_freq=1, deterministic=True,
                               force_row_wise=True, verbose=-1, monotone_constraints=mono, **params)
    elif name == "catboost":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(thread_count=n_jobs, random_seed=SEED, verbose=0, allow_writing_files=False,
                                   monotone_constraints=mono, **params)
    else:
        raise ValueError(name)
    return Pipeline([("prep", tree_preprocessor()), ("model", model)])
