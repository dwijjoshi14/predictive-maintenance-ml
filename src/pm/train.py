"""Train, select a threshold and write the artefacts.

Protocol, in order, so the reported numbers are not tuned on the data they are
reported on:

1. Split by run order into train, validation and test. The test block is the last
   20 percent of the run and is touched exactly once, at the end.
2. Fit each candidate on train, score average precision on validation, keep the best.
3. Choose the alarm threshold on validation predictions with the maintenance cost
   model.
4. Refit the winner on train plus validation, then report on test at 0.5 and at the
   chosen threshold.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import pandas as pd
import sklearn

from pm import __version__
from pm.config import Config
from pm.data import load_frame, summarise, time_split, validate
from pm.evaluate import (
    choose_threshold,
    expected_cost,
    metrics_at_threshold,
    ranking_metrics,
    save_confusion_matrix,
    save_feature_importance,
    save_pr_curve,
)
from pm.features import build_features, feature_names
from pm.models import BUILDERS
from pm.persist import save as save_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument(
        "--rows",
        type=int,
        default=0,
        help="only use the first N rows, for a fast smoke run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = Config.from_json(args.config)

    frame = validate(load_frame(config.data_path), config)
    if args.rows:
        frame = frame.sort_values(config.order_column).head(args.rows).reset_index(drop=True)
        frame = validate(frame, config)

    facts = summarise(frame, config)
    split = time_split(frame, config)
    print(
        f"rows {facts['rows']}  failures {facts['failures']} "
        f"({facts['failure_rate']:.2%})  label flag quirks {facts['label_flag_mismatches']}"
    )
    print(
        f"split train {len(split.train)} / validation {len(split.validation)} / "
        f"test {len(split.test)}"
    )

    x_train = build_features(split.train, config)
    x_validation = build_features(split.validation, config)
    x_test = build_features(split.test, config)
    y_train = split.train[config.target].to_numpy()
    y_validation = split.validation[config.target].to_numpy()
    y_test = split.test[config.target].to_numpy()

    candidates: dict[str, dict[str, float]] = {}
    fitted: dict[str, object] = {}
    for name, builder in BUILDERS.items():
        model = builder(config.seed)
        model.fit(x_train, y_train)
        scores = ranking_metrics(y_validation, model.predict_proba(x_validation)[:, 1])
        candidates[name] = scores
        fitted[name] = model
        print(f"  {name:18s} validation average precision {scores['average_precision']:.4f}")

    selected = max(candidates, key=lambda name: candidates[name]["average_precision"])
    print(f"selected {selected}")

    validation_probability = fitted[selected].predict_proba(x_validation)[:, 1]
    threshold = choose_threshold(
        y_validation,
        validation_probability,
        inspection_cost=config.inspection_cost,
        missed_failure_cost=config.missed_failure_cost,
    )
    print(
        f"alarm threshold {threshold['threshold']:.2f} chosen on validation, "
        f"expected cost {threshold['expected_cost']:.0f} per {len(split.validation)} observations"
    )

    # Refit on everything except the test block, which has still not been touched.
    combined = pd.concat([split.train, split.validation], ignore_index=True)
    final_model = BUILDERS[selected](config.seed)
    final_model.fit(build_features(combined, config), combined[config.target].to_numpy())

    test_probability = final_model.predict_proba(x_test)[:, 1]
    ranking = ranking_metrics(y_test, test_probability)
    at_half = metrics_at_threshold(y_test, test_probability, 0.5)
    at_threshold = metrics_at_threshold(y_test, test_probability, float(threshold["threshold"]))

    cost_half = expected_cost(at_half, config.inspection_cost, config.missed_failure_cost)
    cost_threshold = expected_cost(
        at_threshold, config.inspection_cost, config.missed_failure_cost
    )

    print(f"test average precision {ranking['average_precision']:.4f}  roc auc {ranking['roc_auc']:.4f}")
    print(
        f"  at 0.50      precision {at_half['precision']:.3f} recall {at_half['recall']:.3f} "
        f"tp {at_half['true_positive']} fp {at_half['false_positive']} "
        f"fn {at_half['false_negative']} cost {cost_half:.0f}"
    )
    print(
        f"  at {at_threshold['threshold']:.2f}      precision {at_threshold['precision']:.3f} "
        f"recall {at_threshold['recall']:.3f} tp {at_threshold['true_positive']} "
        f"fp {at_threshold['false_positive']} fn {at_threshold['false_negative']} "
        f"cost {cost_threshold:.0f}"
    )

    artifacts = Path(config.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    save_pr_curve(
        y_test,
        test_probability,
        float(threshold["threshold"]),
        artifacts / "precision_recall.png",
        f"{selected}, test block, {facts['failures']} failures in {facts['rows']} rows",
    )
    save_confusion_matrix(
        y_test, test_probability, float(threshold["threshold"]), artifacts / "confusion_matrix.png"
    )
    importance = save_feature_importance(
        final_model, x_test, y_test, artifacts / "feature_importance.png", config.seed
    )
    print("top features")
    for item in importance[:5]:
        print(f"  {item['feature']:22s} {item['importance']:+.4f}")

    payload = {
        "version": __version__,
        "seed": config.seed,
        "dataset": facts,
        "split": {
            "train_rows": len(split.train),
            "validation_rows": len(split.validation),
            "test_rows": len(split.test),
            "test_failures": int(y_test.sum()),
        },
        "candidates": candidates,
        "selected_model": selected,
        "threshold": {
            **threshold,
            "chosen_on": "validation",
            "inspection_cost": config.inspection_cost,
            "missed_failure_cost": config.missed_failure_cost,
        },
        "test": {
            **ranking,
            "at_0_5": {**at_half, "expected_cost": cost_half},
            "at_chosen_threshold": {**at_threshold, "expected_cost": cost_threshold},
        },
        "top_features": importance,
        "features": feature_names(config),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    }
    (artifacts / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {artifacts / 'metrics.json'}")
    # The same numbers double as the metadata the demo service loads, so a served model
    # can never disagree with the metrics in the README.
    save_model(final_model, payload, artifacts)
    print(f"wrote {artifacts / 'model.joblib'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
