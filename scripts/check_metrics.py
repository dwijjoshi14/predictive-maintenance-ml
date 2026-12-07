"""Guard the published numbers.

The README quotes measured values. CI retrains from scratch, so this compares the fresh
result with what the README claims: a dependency upgrade or a code change that quietly
moves the score fails the build instead of leaving the documentation wrong.

Run from the repository root after `python -m pm.train`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

#: Below this the pipeline has stopped working, whatever the README says.
FLOOR = 0.70

#: The figure quoted in README.md and docs/model_card.md.
README_FIGURE = 0.773

#: How far the fresh run may drift before the documentation is considered stale.
TOLERANCE = 0.02


def main() -> int:
    path = Path("artifacts/metrics.json")
    if not path.exists():
        print(f"missing {path}, run python -m pm.train first", file=sys.stderr)
        return 1

    metrics = json.loads(path.read_text(encoding="utf-8"))
    average_precision = float(metrics["test"]["average_precision"])
    caught = int(metrics["test"]["at_chosen_threshold"]["true_positive"])
    missed = int(metrics["test"]["at_chosen_threshold"]["false_negative"])

    print(f"test average precision {average_precision:.4f} (README says {README_FIGURE})")
    print(f"at the chosen threshold: {caught} caught, {missed} missed")

    if average_precision < FLOOR:
        print(
            f"average precision fell to {average_precision:.4f}, below the {FLOOR} floor",
            file=sys.stderr,
        )
        return 1

    if abs(average_precision - README_FIGURE) > TOLERANCE:
        print(
            f"average precision {average_precision:.4f} no longer matches the README "
            f"figure {README_FIGURE} within {TOLERANCE}",
            file=sys.stderr,
        )
        return 1

    print("metrics match the documented figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
