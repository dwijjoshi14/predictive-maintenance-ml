# Machine failure prediction from process telemetry

[![ci](https://github.com/dwijjoshi14/predictive-maintenance-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dwijjoshi14/predictive-maintenance-ml/actions/workflows/ci.yml)

A pipeline that reads air temperature, process temperature, spindle speed, torque and
tool wear, and raises an alarm before a machine tool fails. The interesting part is not
the classifier, it is everything around it: the split that respects time, the physics
features that make the model cheap, and the alarm threshold that comes from a
maintenance cost model rather than a default of 0.5.

Python 3.12, scikit-learn. No GPU, no deep learning, nothing that needs more than a
laptop. `python -m pytest` runs 30 tests, and CI retrains the model on every push.

## Results, as measured

Test block is the last 2,000 records of the run, opened once after all choices were
made on earlier data.

| Metric | Value |
| --- | --- |
| Dataset | 10,000 rows, 339 failures, 3.39 percent |
| Test average precision | **0.773** (base rate 0.020, so 39 times better than random ranking) |
| Test ROC AUC | **0.952** |
| At the default 0.50 | precision 0.931, recall 0.692, 27 caught, 2 false alarms, 12 missed |
| At the chosen 0.03 | precision 0.583, recall 0.718, 28 caught, 20 false alarms, 11 missed |
| Baseline, validation | logistic regression 0.409 average precision against 0.865 for the boosted tree |

![Precision recall curve](artifacts/precision_recall.png)

## Read this before the numbers

The dataset is **synthetic**, published to reflect industrial failure data, and its
labels come from stated physical rules: heat dissipation fails when the temperature
rise is under 8.6 K and speed is under 1380 rpm, power fails outside 3500 to 9000 W,
overstrain fails when tool wear times torque passes a variant dependent threshold. A
model given those combinations can recover most of the rules, so a high score here
measures whether the feature work found the physics, not whether the model is clever.
Two things keep it from being perfect, and both are visible in the results:

- **Five random failures are unpredictable by construction**, plus 22 failing rows in
  the file carry no failure flag at all. That is 0.27 percent of rows, and it is
  documented and pinned by `tests/test_data.py`.
- **The failure rate falls across the run**, from 3.97 percent in the training block to
  2.20 in validation to 1.95 in test. The later block is a different operating regime
  with fewer positives, which is why test average precision (0.773) is lower than
  validation (0.865). Reporting the validation number instead would have been easy and
  dishonest.

## The threshold is the decision

A classifier outputs a probability; a plant needs an alarm. Those are different things,
and the gap between them is where this project does its actual work.

With an inspection costing 50 and a missed failure costing 2,500, the cost model puts
the alarm at 0.03, not 0.50. On the test block that trades 18 extra inspections for one
fewer missed failure:

```text
at 0.50:  2 inspections + 12 missed failures  =    100 + 30,000 = 30,100
at 0.03: 20 inspections + 11 missed failures  =  1,000 + 27,500 = 28,500
```

Precision falls from 0.93 to 0.58 and that looks worse in a table, but it is better in
the plant: 900 of inspection buys back a 2,500 failure. Both rows are printed by the
training script so the trade is visible rather than hidden behind one number.

## Reproduce it

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt

python -m pytest                # 30 tests
PYTHONPATH=src python -m pm.train     # trains, writes artifacts/ and metrics.json
PYTHONPATH=src python -m pm.ablation  # capacity sweep and feature ablation
```

Everything is seeded, so the numbers above reproduce exactly. Pinned versions matter:
they are in `requirements.txt`.

## How it works

```text
data/ai4i2020.csv
   -> validate      strict contract: columns, binary target, no duplicates, label
                    agreeing with the failure flags to within 0.5 percent
   -> time split    70 % train, 10 % validation, 20 % test, in run order
   -> features      temperature rise, shaft power, wear x torque, torque per rpm,
                    one hot product type
   -> models        scaled logistic regression, boosted trees; best on validation wins
   -> threshold     cost model applied to validation probabilities
   -> refit         winner refit on train + validation
   -> report        average precision, ROC AUC, both thresholds, permutation
                    importance, all on the test block
```

Choices worth defending:

| Choice | Why |
| --- | --- |
| Split by run order, not at random | A random split lets the model see a late machine state while being scored on an early one, which no plant can do |
| Three blocks, not two | The alarm threshold is a decision, so it gets its own data; the test block is only used to report |
| Average precision as the headline | At a 3.4 percent base rate, a model that never alarms is 96.6 percent accurate |
| Physics features | The rules are written as products and differences; 8 raw columns score 0.750, the same model with 12 scores 0.865 |
| A small boosted tree | The sweep in `pm.ablation` shows 15 leaves beats 31, 63 and a slow 800 iteration model on validation, so the extra capacity only memorises run order |
| Permutation importance | Measures the drop in the metric that is actually reported, and works the same for the linear baseline |

![Feature importance](artifacts/feature_importance.png)

![Confusion matrix](artifacts/confusion_matrix.png)

## Layout

```text
configs/default.json   data path, feature list, split fractions, cost model, seed
data/                  the published dataset, unmodified, with licence and citation
src/pm/                config, data, features, models, evaluate, train, ablation
tests/                 30 tests: data contract, feature arithmetic, leakage, metrics,
                       threshold behaviour, reproducibility
artifacts/             metrics.json, ablation.json, the three plots above
docs/model_card.md     intended use, limitations and what would have to change
```

## Limits

- **The data is synthetic and its rules are published.** Any claim that this transfers
  to a real machining centre is untested. The pipeline is written so a real export
  would only need a config change, but that is a statement about design, not evidence.
- **39 failures in the test block.** The confusion counts are small integers, so the
  confidence interval on recall is wide. Read 0.718 as "somewhere around 0.6 to 0.8".
- **No time series features.** Each row is scored alone, with no rolling window, no
  rate of change, no time since last inspection. All three would likely help.
- **Calibration is not checked.** The cost model treats the probability as a
  probability, and `sklearn`'s boosted tree is not calibrated by default. A reliability
  curve is the next thing to add.
- **Single machine, single operating regime.** There is no per machine drift handling
  and no retraining policy.

## What I would do next

1. Calibrate the probabilities (isotonic on validation) and add a reliability curve, so
   the cost model is fed honest numbers.
2. Add rolling window features on a real time series, where the ordering is timestamps
   rather than a record index.
3. Wrap the model in a FastAPI endpoint with the threshold in configuration, so the
   plant tunes the alarm without touching code.
4. Shadow mode: score live data for a month against the maintenance log and compare the
   cost model's predictions with what actually happened.
