"""Save and load the trained model plus the numbers the API needs.

The training script already produces metrics.json. The demo endpoint needs one more
thing: an actual fitted model on disk, together with the alarm threshold, so a server
process can answer a request without retraining.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "inference.json"


@dataclass(frozen=True)
class InferenceBundle:
    """A fitted model and the decision numbers that go with it."""

    model: object
    threshold: float
    inspection_cost: float
    missed_failure_cost: float
    model_name: str
    features: tuple[str, ...]
    metrics: dict


def save(model, metadata: dict, directory: str | Path) -> Path:
    """Write the model and its metadata side by side."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / MODEL_FILENAME)
    (target / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return target / MODEL_FILENAME


def load(directory: str | Path) -> InferenceBundle:
    """Load what `save` wrote. Raises FileNotFoundError with a useful message."""
    source = Path(directory)
    model_path = source / MODEL_FILENAME
    metadata_path = source / METADATA_FILENAME
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"no model in {source}. Run `python -m pm.train` first, which writes "
            f"{MODEL_FILENAME} and {METADATA_FILENAME}."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return InferenceBundle(
        model=joblib.load(model_path),
        threshold=float(metadata["threshold"]["threshold"]),
        inspection_cost=float(metadata["threshold"]["inspection_cost"]),
        missed_failure_cost=float(metadata["threshold"]["missed_failure_cost"]),
        model_name=str(metadata["selected_model"]),
        features=tuple(metadata["features"]),
        metrics=metadata,
    )
