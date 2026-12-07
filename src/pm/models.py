"""Candidate models.

Two deliberately: a scaled logistic regression as the honest baseline, and a gradient
boosted tree as the model that can find the thresholds the physical rules use, which
are step changes rather than straight lines.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic(seed: int) -> Pipeline:
    """Linear baseline. Balanced class weights because failures are 3.4 percent."""
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_gradient_boosting(seed: int) -> HistGradientBoostingClassifier:
    """Small boosted tree ensemble.

    Shallow and strongly regularised on purpose: 8,000 training rows and 300 positive
    examples do not support a large model, and a big one would memorise the run order.
    """
    return HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )


BUILDERS = {
    "logistic": build_logistic,
    "gradient_boosting": build_gradient_boosting,
}
