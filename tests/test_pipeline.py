"""Tests for the modelling behaviour: metrics, the cost threshold and determinism."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pm.config import Config
from pm.data import load_frame, time_split, validate
from pm.evaluate import choose_threshold, expected_cost, metrics_at_threshold
from pm.features import build_features
from pm.models import build_gradient_boosting

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.from_json(ROOT / "configs" / "default.json")


@pytest.fixture(scope="module")
def small_split():
    frame = validate(load_frame(ROOT / CONFIG.data_path), CONFIG).sort_values(
        CONFIG.order_column
    )
    head = frame.head(2500).reset_index(drop=True)
    return time_split(head, CONFIG)


def test_metrics_at_threshold_counts_every_row() -> None:
    y_true = np.array([0, 0, 1, 1, 0])
    probability = np.array([0.1, 0.4, 0.6, 0.9, 0.2])
    stats = metrics_at_threshold(y_true, probability, 0.5)
    total = (
        stats["true_positive"] + stats["false_positive"] + stats["true_negative"] + stats["false_negative"]
    )
    assert total == len(y_true)
    assert stats["true_positive"] == 2
    assert stats["false_positive"] == 0


def test_perfect_prediction_scores_one() -> None:
    y_true = np.array([0, 0, 1, 1])
    probability = np.array([0.01, 0.02, 0.98, 0.99])
    stats = metrics_at_threshold(y_true, probability, 0.5)
    assert stats["precision"] == 1.0
    assert stats["recall"] == 1.0
    assert stats["f1"] == 1.0


def test_expected_cost_matches_the_arithmetic() -> None:
    stats = {"false_positive": 3, "false_negative": 2}
    assert expected_cost(stats, 50.0, 2500.0) == pytest.approx(3 * 50.0 + 2 * 2500.0)


def test_threshold_moves_lower_when_a_miss_gets_more_expensive() -> None:
    rng = np.random.default_rng(0)
    y_true = (rng.random(400) < 0.15).astype(int)
    probability = np.clip(0.5 * y_true + rng.random(400) * 0.5, 0, 1)

    cheap_miss = choose_threshold(y_true, probability, inspection_cost=50.0, missed_failure_cost=100.0)
    dear_miss = choose_threshold(y_true, probability, inspection_cost=50.0, missed_failure_cost=50_000.0)
    assert dear_miss["threshold"] <= cheap_miss["threshold"]


def test_threshold_is_inside_the_searched_grid() -> None:
    rng = np.random.default_rng(1)
    y_true = (rng.random(200) < 0.1).astype(int)
    probability = rng.random(200)
    chosen = choose_threshold(y_true, probability, 50.0, 2500.0)
    assert 0.0 < float(chosen["threshold"]) < 1.0


def test_model_outputs_probabilities(small_split) -> None:
    x_train = build_features(small_split.train, CONFIG)
    y_train = small_split.train[CONFIG.target].to_numpy()
    x_test = build_features(small_split.test, CONFIG)

    model = build_gradient_boosting(CONFIG.seed)
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]

    assert probability.shape == (len(x_test),)
    assert probability.min() >= 0.0
    assert probability.max() <= 1.0


def test_training_is_reproducible(small_split) -> None:
    x_train = build_features(small_split.train, CONFIG)
    x_test = build_features(small_split.test, CONFIG)
    y_train = small_split.train[CONFIG.target].to_numpy()

    first = build_gradient_boosting(CONFIG.seed).fit(x_train, y_train)
    second = build_gradient_boosting(CONFIG.seed).fit(x_train, y_train)
    np.testing.assert_allclose(
        first.predict_proba(x_test)[:, 1], second.predict_proba(x_test)[:, 1], rtol=1e-9
    )


def test_model_learns_something_on_a_small_sample(small_split) -> None:
    from sklearn.metrics import average_precision_score

    x_train = build_features(small_split.train, CONFIG)
    x_test = build_features(small_split.test, CONFIG)
    y_train = small_split.train[CONFIG.target].to_numpy()
    y_test = small_split.test[CONFIG.target].to_numpy()

    model = build_gradient_boosting(CONFIG.seed).fit(x_train, y_train)
    ap = average_precision_score(y_test, model.predict_proba(x_test)[:, 1])
    # a quarter of the data still has to beat the 3 percent base rate comfortably
    assert ap > 0.35
