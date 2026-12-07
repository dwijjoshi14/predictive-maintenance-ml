"""Tests for the engineered features.

The arithmetic is checked against hand computed values, not against the code's own
output, and the design matrix is checked for anything that would leak the answer.
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from pm.config import Config
from pm.data import load_frame
from pm.features import ENGINEERED_FEATURES, add_physics_features, build_features, feature_names

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.from_json(ROOT / "configs" / "default.json")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_frame(ROOT / CONFIG.data_path)


def test_temperature_rise_is_process_minus_air(frame: pd.DataFrame) -> None:
    out = add_physics_features(frame).head(20)
    expected = out["Process temperature [K]"] - out["Air temperature [K]"]
    assert (out["temp_rise_k"] - expected).abs().max() < 1e-9


def test_shaft_power_matches_the_hand_calculation(frame: pd.DataFrame) -> None:
    row = frame.iloc[0]
    out = add_physics_features(frame).iloc[0]
    torque = float(row["Torque [Nm]"])
    rpm = float(row["Rotational speed [rpm]"])
    expected = torque * rpm * 2.0 * math.pi / 60.0
    assert out["shaft_power_w"] == pytest.approx(expected, rel=1e-9)


def test_shaft_power_sits_inside_the_healthy_band(frame: pd.DataFrame) -> None:
    # The power failure rule fails below 3500 W and above 9000 W, and most rows are
    # healthy, so the median has to fall inside that band. Measured median is about
    # 6270 W, which is 40 Nm at 1500 rpm.
    power = add_physics_features(frame)["shaft_power_w"]
    assert power.min() > 0
    assert 3500 < power.median() < 9000


def test_wear_torque_is_a_product_not_a_sum(frame: pd.DataFrame) -> None:
    out = add_physics_features(frame).head(50)
    assert (out["wear_torque"] - out["Tool wear [min]"] * out["Torque [Nm]"]).abs().max() < 1e-9
    # a sum would let a worn tool with no load look dangerous, so pin the zero case
    zero_load = pd.DataFrame(
        [{"Air temperature [K]": 300.0, "Process temperature [K]": 310.0,
          "Rotational speed [rpm]": 1500.0, "Torque [Nm]": 0.0,
          "Tool wear [min]": 200.0, "Type": "L"}]
    )
    assert add_physics_features(zero_load)["wear_torque"].iloc[0] == 0.0


def test_torque_per_rpm_is_the_quotient(frame: pd.DataFrame) -> None:
    out = add_physics_features(frame).head(50)
    expected = out["Torque [Nm]"] / out["Rotational speed [rpm]"]
    assert (out["torque_per_rpm"] - expected).abs().max() < 1e-12


def test_design_matrix_has_the_documented_columns(frame: pd.DataFrame) -> None:
    matrix = build_features(frame.head(100), CONFIG)
    assert list(matrix.columns) == feature_names(CONFIG)
    assert set(ENGINEERED_FEATURES) <= set(matrix.columns)


def test_design_matrix_is_numeric_and_complete(frame: pd.DataFrame) -> None:
    matrix = build_features(frame.head(500), CONFIG)
    assert all(str(dtype).startswith("float") for dtype in matrix.dtypes)
    assert not matrix.isna().any().any()


def test_product_type_is_one_hot_with_exactly_one_active(frame: pd.DataFrame) -> None:
    matrix = build_features(frame.head(500), CONFIG)
    type_columns = [name for name in matrix.columns if name.startswith("type_")]
    assert type_columns == ["type_H", "type_L", "type_M"]
    assert (matrix[type_columns].sum(axis=1) == 1.0).all()


def test_nothing_from_the_answer_reaches_the_features(frame: pd.DataFrame) -> None:
    forbidden = {CONFIG.target, *CONFIG.failure_columns, *CONFIG.id_columns}
    assert forbidden.isdisjoint(feature_names(CONFIG))


def test_missing_type_variant_does_not_change_the_layout(frame: pd.DataFrame) -> None:
    subset = frame[frame["Type"] == "L"].head(20)
    matrix = build_features(subset, CONFIG)
    assert list(matrix.columns) == feature_names(CONFIG)
    assert (matrix["type_L"] == 1.0).all()
    assert (matrix["type_H"] == 0.0).all()
