"""Configuration objects for the predictive maintenance pipeline."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    """Everything the pipeline needs that is not code.

    Costs are the part a plant would change first, so they live here rather than in
    the model: an inspection that turns out to be unnecessary, and a failure that
    reaches the machine because the alarm stayed quiet.
    """

    data_path: str
    target: str
    failure_columns: tuple[str, ...]
    id_columns: tuple[str, ...]
    order_column: str
    raw_features: tuple[str, ...]
    validation_fraction: float
    test_fraction: float
    seed: int
    max_label_mismatch_rate: float
    inspection_cost: float
    missed_failure_cost: float
    artifacts_dir: str

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {field for field in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(
            data_path=raw["data_path"],
            target=raw["target"],
            failure_columns=tuple(raw["failure_columns"]),
            id_columns=tuple(raw["id_columns"]),
            order_column=raw["order_column"],
            raw_features=tuple(raw["raw_features"]),
            validation_fraction=float(raw["validation_fraction"]),
            test_fraction=float(raw["test_fraction"]),
            seed=int(raw["seed"]),
            max_label_mismatch_rate=float(raw["max_label_mismatch_rate"]),
            inspection_cost=float(raw["inspection_cost"]),
            missed_failure_cost=float(raw["missed_failure_cost"]),
            artifacts_dir=raw["artifacts_dir"],
        )

    @property
    def required_columns(self) -> tuple[str, ...]:
        columns = list(self.id_columns) + list(self.raw_features) + [self.target]
        columns += list(self.failure_columns)
        # dict preserves order and drops duplicates, so UDI does not appear twice
        return tuple(dict.fromkeys(columns))
