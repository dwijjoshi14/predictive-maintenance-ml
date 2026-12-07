"""Load, validate and split the AI4I 2020 machine data.

The validation is deliberately strict. A pipeline that silently accepts a shifted
column or a target that disagrees with its own failure flags will produce a
respectable looking number that means nothing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pm.config import Config


def load_frame(path: str | Path) -> pd.DataFrame:
    """Read the CSV and normalise the header.

    The published file carries a UTF-8 byte order mark, which shows up as a stray
    character in the first column name.
    """
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def validate(frame: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Check the data contract and return the frame unchanged.

    Raises ValueError with the first violation found, so a broken input fails at the
    door instead of at the end of a training run.
    """
    missing = [column for column in config.required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    if len(frame) == 0:
        raise ValueError("dataset is empty")

    label = frame[config.target]
    if label.isna().any():
        raise ValueError("target contains missing values")
    if not set(label.unique()) <= {0, 1}:
        raise ValueError(f"target must be binary 0/1, saw {sorted(set(label.unique()))}")

    duplicated = frame[config.order_column].duplicated().sum()
    if duplicated:
        raise ValueError(f"{duplicated} duplicated values in {config.order_column}")

    feature_missing = frame[list(config.raw_features)].isna().sum().sum()
    if feature_missing:
        raise ValueError(f"{feature_missing} missing feature values")

    # The label should be the OR of the five failure mode flags, and it nearly is.
    # The published file has 27 rows out of 10000 where they disagree, five random
    # failures with the label clear and twenty two failures with no mode set. That is
    # a property of the file, so it is bounded rather than forbidden: a materially
    # different file still fails here.
    flags = frame[list(config.failure_columns)]
    if not flags.isin([0, 1]).all().all():
        raise ValueError("failure mode columns must be 0 or 1")

    mismatches = label_flag_mismatches(frame, config)
    rate = mismatches / len(frame)
    if rate > config.max_label_mismatch_rate:
        raise ValueError(
            f"target disagrees with failure flags on {mismatches} rows "
            f"({rate:.2%}), above the {config.max_label_mismatch_rate:.2%} allowed"
        )

    # Type is the product quality variant and drives the failure thresholds.
    unknown_types = set(frame["Type"].unique()) - {"L", "M", "H"}
    if unknown_types:
        raise ValueError(f"unknown product types: {sorted(unknown_types)}")

    return frame


def label_flag_mismatches(frame: pd.DataFrame, config: Config) -> int:
    """Rows where the label is not the OR of the failure mode flags."""
    derived = frame[list(config.failure_columns)].sum(axis=1).clip(upper=1)
    return int((derived != frame[config.target]).sum())


@dataclass(frozen=True)
class Split:
    """Three consecutive blocks of the run, earliest first."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def __len__(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)


def time_split(frame: pd.DataFrame, config: Config) -> Split:
    """Split by run order into train, validation and test blocks.

    A random split lets a model see a machine state from the end of the run while being
    scored on one from the middle, which no plant can do. Ordering by the record index
    copies deployment: the model only ever sees older data than the point it scores.

    Three blocks rather than two, so the alarm threshold can be chosen on data that is
    neither the training set nor the set the final numbers are reported on.
    """
    ordered = frame.sort_values(config.order_column).reset_index(drop=True)
    n_test = max(1, int(round(len(ordered) * config.test_fraction)))
    n_validation = max(1, int(round(len(ordered) * config.validation_fraction)))
    if n_test + n_validation >= len(ordered):
        raise ValueError("validation and test fractions leave no training rows")

    split_at = len(ordered) - n_test - n_validation
    train = ordered.iloc[:split_at].copy()
    validation = ordered.iloc[split_at:-n_test].copy()
    test = ordered.iloc[-n_test:].copy()

    boundaries = [
        train[config.order_column].max(),
        validation[config.order_column].min(),
        validation[config.order_column].max(),
        test[config.order_column].min(),
    ]
    if not (boundaries[0] < boundaries[1] <= boundaries[2] < boundaries[3]):
        raise ValueError("time split produced overlapping ranges")

    return Split(train=train, validation=validation, test=test)


def summarise(frame: pd.DataFrame, config: Config) -> dict[str, object]:
    """Small facts about the dataset, used in the README and the run log."""
    failures = int(frame[config.target].sum())
    by_mode = {column: int(frame[column].sum()) for column in config.failure_columns}
    by_type = {
        str(name): int(count)
        for name, count in frame["Type"].value_counts().sort_index().items()
    }
    return {
        "rows": int(len(frame)),
        "failures": failures,
        "failure_rate": round(failures / len(frame), 5),
        "failures_by_mode": by_mode,
        "rows_by_type": by_type,
        "label_flag_mismatches": label_flag_mismatches(frame, config),
    }
