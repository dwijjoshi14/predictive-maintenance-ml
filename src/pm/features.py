"""Physics informed features.

The dataset's failure modes are functions of the process variables: heat dissipation
depends on the temperature rise and the speed, power depends on the torque and the
speed, overstrain depends on the tool wear times the torque. Giving a model those
combinations directly is the difference between asking it to learn a product of two
inputs and telling it the product matters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pm.config import Config

TWO_PI = 2.0 * np.pi
SECONDS_PER_MINUTE = 60.0

#: Derived columns, in the order they are appended.
ENGINEERED_FEATURES: tuple[str, ...] = (
    "temp_rise_k",
    "shaft_power_w",
    "wear_torque",
    "torque_per_rpm",
)


def add_physics_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the engineered columns added.

    All four are exact functions of existing measurements, no fitting involved, so
    there is nothing to leak from the target.
    """
    out = frame.copy()
    out["temp_rise_k"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    # Rotational speed is given in rpm, power needs radians per second.
    out["shaft_power_w"] = (
        out["Torque [Nm]"] * out["Rotational speed [rpm]"] * TWO_PI / SECONDS_PER_MINUTE
    )
    # Multiply rather than add: the strain rule is a product, and at zero torque a
    # worn tool is harmless, which a sum would get wrong.
    out["wear_torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["torque_per_rpm"] = out["Torque [Nm]"] / out["Rotational speed [rpm]"]
    return out


def feature_names(config: Config) -> list[str]:
    """Column names of the design matrix, in order."""
    numeric = [name for name in config.raw_features if name != "Type"]
    return numeric + list(ENGINEERED_FEATURES) + ["type_H", "type_L", "type_M"]


def build_features(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Turn a raw frame into the numeric design matrix.

    Product type is one hot encoded rather than ordered: the quality variants change
    the failure thresholds, they are not small, medium and large amounts of anything.
    """
    engineered = add_physics_features(frame)
    numeric = [name for name in config.raw_features if name != "Type"]

    matrix = engineered[numeric + list(ENGINEERED_FEATURES)].astype(float)
    # reindex so a small subset missing one quality variant still yields the same
    # columns in the same order, which keeps model input stable across splits
    types = pd.get_dummies(engineered["Type"], prefix="type", dtype=float).reindex(
        columns=["type_H", "type_L", "type_M"], fill_value=0.0
    )
    matrix = pd.concat([matrix, types], axis=1)

    matrix.columns = [str(column) for column in matrix.columns]
    ordered = matrix[feature_names(config)]
    if ordered.isna().any().any():
        raise ValueError("engineered feature matrix contains missing values")
    return ordered
