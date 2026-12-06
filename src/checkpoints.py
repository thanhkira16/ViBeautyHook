"""Fit and persist a regressor for one released outer-fold matrix."""

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features as f


def fit_checkpoint(cache, groups, train, test, y, learner, params, study, arm, fold):
    matrix = np.column_stack([cache[group][0] for group in groups])
    estimator = f.model(learner, params)
    if learner == "ridge":
        estimator = make_pipeline(StandardScaler(), estimator)
    estimator.fit(matrix[train], y[train])
    path = f.DEST / "models" / study / f"{learner}-{arm}-fold{fold}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"estimator": estimator, "groups": groups, "fold": fold}, path, compress=3
    )
    return estimator.predict(matrix[test])
