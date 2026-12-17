"""Outcome-class and lab-value models (choices made in 03_modelling) and prediction from partial inputs.

A question rarely gives every feature. Instead of filling the gaps with a typical value (which fakes
certainty), predictions are averaged over every patient in the training data with the given features
overwritten, so the unknown ones vary as they do in the population.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from patient_data_agent.data import CATEGORICAL, FEATURES, NUMERIC, TARGET_LAB, TARGET_CLASS


def _encoder():
    return make_column_transformer((OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)), (StandardScaler(), NUMERIC))


def _bundle(pipeline, X: pd.DataFrame, metrics: dict) -> dict:
    return {"pipeline": pipeline, "reference": X, "metrics": metrics,
            "ranges": {c: (float(X[c].min()), float(X[c].max())) for c in NUMERIC}}


def train_outcome(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df[TARGET_CLASS]
    pipeline = make_pipeline(_encoder(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    metrics = {"cv_log_loss": float(-cross_val_score(pipeline, X, y, cv=cv, scoring="neg_log_loss").mean()),
               "baseline_log_loss": float(-cross_val_score(DummyClassifier(strategy="prior"), X, y, cv=cv, scoring="neg_log_loss").mean())}
    return _bundle(pipeline.fit(X, y), X, metrics)


def train_lab(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df[TARGET_LAB]
    pipeline = make_pipeline(make_column_transformer(("passthrough", ["bmi"])), LinearRegression())
    cv = KFold(5, shuffle=True, random_state=0)
    metrics = {"cv_mae": float(-cross_val_score(pipeline, X, y, cv=cv, scoring="neg_mean_absolute_error").mean())}
    bundle = _bundle(pipeline.fit(X, y), X, metrics)
    bundle["residual_q"] = tuple(np.quantile(y - pipeline.predict(X), [0.025, 0.975]))
    return bundle


def save_bundle(bundle: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def _scenarios(features: dict, bundle: dict) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Every reference patient with the given features overwritten, plus the unknown features and range warnings."""
    unknown_names = [f for f in features if f not in FEATURES]
    if unknown_names:
        raise ValueError(f"Unknown feature(s) {unknown_names}; known features: {FEATURES}")
    for col, levels in CATEGORICAL.items():
        if col in features and features[col] not in levels:
            raise ValueError(f"{col}={features[col]!r} is not one of {levels}")
    warnings = [f"{c}={features[c]} is outside the training range {lo:g} to {hi:g}"
                for c, (lo, hi) in bundle["ranges"].items() if c in features and not lo <= features[c] <= hi]
    return bundle["reference"].assign(**features), [f for f in FEATURES if f not in features], warnings


def predict_outcome(features: dict, bundle: dict) -> dict:
    X, unknown, warnings = _scenarios(features, bundle)
    pipeline = bundle["pipeline"]
    probabilities = dict(zip(pipeline.classes_, pipeline.predict_proba(X).mean(axis=0).round(4).tolist()))
    return {"probabilities": probabilities, "most_likely": max(probabilities, key=probabilities.get),
            "unknown_features": unknown, "warnings": warnings}


def predict_lab(features: dict, bundle: dict) -> dict:
    X, unknown, warnings = _scenarios(features, bundle)
    predictions = bundle["pipeline"].predict(X)
    low, high = np.quantile(predictions, [0.025, 0.975]) + np.array(bundle["residual_q"])
    return {"value": round(float(predictions.mean()), 2), "interval_95": (round(float(low), 2), round(float(high), 2)),
            "unknown_features": unknown, "warnings": warnings}
