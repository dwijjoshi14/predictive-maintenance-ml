"""Two questions worth answering before believing the headline number.

1. Does a bigger model do better? If the answer is no, the reported model is the small
   one on purpose, not by accident.
2. Do the physics features earn their place? Compare against the raw sensors only.

Both are scored on the validation block. The test block stays shut until train.py
opens it once.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from pm.config import Config
from pm.data import load_frame, time_split, validate
from pm.features import ENGINEERED_FEATURES, build_features

#: Candidate capacities, smallest first.
CAPACITIES: tuple[dict[str, float], ...] = (
    {"max_leaf_nodes": 15, "min_samples_leaf": 20, "learning_rate": 0.08, "max_iter": 300},
    {"max_leaf_nodes": 31, "min_samples_leaf": 20, "learning_rate": 0.08, "max_iter": 300},
    {"max_leaf_nodes": 31, "min_samples_leaf": 10, "learning_rate": 0.05, "max_iter": 500},
    {"max_leaf_nodes": 63, "min_samples_leaf": 10, "learning_rate": 0.05, "max_iter": 500},
    {"max_leaf_nodes": 31, "min_samples_leaf": 40, "learning_rate": 0.03, "max_iter": 800},
)


def _score(x_train, y_train, x_validation, y_validation, seed: int, **params) -> float:
    model = HistGradientBoostingClassifier(
        l2_regularization=1.0, random_state=seed, **params
    )
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_validation)[:, 1]
    return round(float(average_precision_score(y_validation, probability)), 4)


def run(config: Config) -> dict[str, object]:
    frame = validate(load_frame(config.data_path), config)
    split = time_split(frame, config)

    x_train = build_features(split.train, config)
    x_validation = build_features(split.validation, config)
    y_train = split.train[config.target].to_numpy()
    y_validation = split.validation[config.target].to_numpy()
    raw_only = [name for name in x_train.columns if name not in ENGINEERED_FEATURES]

    capacity = []
    for params in CAPACITIES:
        capacity.append(
            {
                **params,
                "validation_average_precision": _score(
                    x_train, y_train, x_validation, y_validation, config.seed, **params
                ),
            }
        )

    # the same size model with and without the derived columns
    baseline = CAPACITIES[0]
    ablation = {
        "raw_sensors_only": {
            "features": len(raw_only),
            "validation_average_precision": _score(
                x_train[raw_only],
                y_train,
                x_validation[raw_only],
                y_validation,
                config.seed,
                **baseline,
            ),
        },
        "with_physics_features": {
            "features": len(x_train.columns),
            "validation_average_precision": _score(
                x_train, y_train, x_validation, y_validation, config.seed, **baseline
            ),
        },
    }

    return {"capacity": capacity, "ablation": ablation}


def main() -> int:
    import json

    config = Config.from_json("configs/default.json")
    result = run(config)

    print("capacity sweep, validation average precision")
    for row in result["capacity"]:
        print(
            f"  leaves {row['max_leaf_nodes']:2d}  min leaf {row['min_samples_leaf']:2d}  "
            f"lr {row['learning_rate']:.2f}  iters {row['max_iter']:3d}  "
            f"AP {row['validation_average_precision']:.4f}"
        )

    print("ablation")
    for name, row in result["ablation"].items():
        print(
            f"  {name:22s} {row['features']:2d} features  "
            f"AP {row['validation_average_precision']:.4f}"
        )

    from pathlib import Path

    output = Path(config.artifacts_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "ablation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {output / 'ablation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
