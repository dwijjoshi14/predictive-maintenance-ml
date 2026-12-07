"""Tests for loading, validating and splitting the dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pm.config import Config
from pm.data import label_flag_mismatches, load_frame, summarise, time_split, validate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.from_json(ROOT / "configs" / "default.json")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_frame(ROOT / CONFIG.data_path)


def test_dataset_shape(frame: pd.DataFrame) -> None:
    assert len(frame) == 10000
    assert CONFIG.target in frame.columns


def test_validation_accepts_the_published_file(frame: pd.DataFrame) -> None:
    assert validate(frame, CONFIG) is frame


def test_failure_rate_is_in_the_rare_class_range(frame: pd.DataFrame) -> None:
    summary = summarise(frame, CONFIG)
    assert 50 < summary["failures"] < 500
    assert 0.005 < summary["failure_rate"] < 0.05


def test_target_is_the_or_of_the_failure_modes_apart_from_a_known_quirk(frame: pd.DataFrame) -> None:
    # 27 rows out of 10000 in the published file break the rule: five random failures
    # with the label clear, twenty two failures carrying no mode flag. Pinning the
    # number means a different file version cannot slip through unnoticed.
    mismatches = label_flag_mismatches(frame, CONFIG)
    assert mismatches == 27
    assert mismatches / len(frame) <= CONFIG.max_label_mismatch_rate


def test_missing_column_is_rejected(frame: pd.DataFrame) -> None:
    broken = frame.drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="missing columns"):
        validate(broken, CONFIG)


def test_non_binary_target_is_rejected(frame: pd.DataFrame) -> None:
    broken = frame.copy()
    broken.loc[0, CONFIG.target] = 2
    with pytest.raises(ValueError, match="binary"):
        validate(broken, CONFIG)


def test_duplicated_ids_are_rejected(frame: pd.DataFrame) -> None:
    broken = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        validate(broken, CONFIG)


def test_label_flag_mismatch_is_reported_in_the_summary(frame: pd.DataFrame) -> None:
    summary = summarise(frame, CONFIG)
    assert summary["label_flag_mismatches"] == 27


def test_widespread_label_disagreement_is_rejected(frame: pd.DataFrame) -> None:
    broken = frame.copy()
    failing = broken.index[broken[CONFIG.target] == 1][:100]
    for column in CONFIG.failure_columns:
        broken.loc[failing, column] = 0
    with pytest.raises(ValueError, match="above the"):
        validate(broken, CONFIG)


def test_time_split_is_ordered_and_disjoint(frame: pd.DataFrame) -> None:
    split = time_split(frame, CONFIG)
    assert len(split) == len(frame)
    assert split.train[CONFIG.order_column].max() < split.validation[CONFIG.order_column].min()
    assert split.validation[CONFIG.order_column].max() < split.test[CONFIG.order_column].min()

    blocks = [split.train, split.validation, split.test]
    for index, block in enumerate(blocks):
        for other in blocks[index + 1 :]:
            assert set(block[CONFIG.order_column]).isdisjoint(set(other[CONFIG.order_column]))


def test_time_split_keeps_both_classes_in_test(frame: pd.DataFrame) -> None:
    split = time_split(frame, CONFIG)
    assert split.test[CONFIG.target].nunique() == 2


def test_time_split_sizes_match_the_configured_fractions(frame: pd.DataFrame) -> None:
    split = time_split(frame, CONFIG)
    assert len(split.test) == round(len(frame) * CONFIG.test_fraction)
    assert len(split.validation) == round(len(frame) * CONFIG.validation_fraction)
    assert len(split.train) == len(frame) - len(split.test) - len(split.validation)
