# Machine failure prediction from process telemetry

[![ci](https://github.com/dwijjoshi14/predictive-maintenance-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dwijjoshi14/predictive-maintenance-ml/actions/workflows/ci.yml)

A pipeline that reads air temperature, process temperature, spindle speed, torque and
tool wear, and raises an alarm before a machine tool fails. The interesting part is not
the classifier, it is everything around it: the split that respects time, the physics
features that make the model cheap, and the alarm threshold that comes from a
maintenance cost model rather than a default of 0.5.

Python 3.12, scikit-learn. No GPU, no deep learning, nothing that needs more than a
laptop. `python -m pytest` runs 46 tests, CI retrains the model on every push, and the
same model is served by a FastAPI endpoint with a page you can use in a browser.

## Live demo

[![Live prediction page with process inputs and a decision panel](docs/demo.png)](https://predictive-maintenance-ml-black.vercel.app)

**Open the live app:** https://predictive-maintenance-ml-black.vercel.app

The real FastAPI app and model are deployed on Vercel. Enter operating values and press **Score this observation** to get a failure probability, the alarm threshold and the run or alarm decision.

- **What is real:** the deployed FastAPI app and fitted model. The page returns the failure probability, the cost based alarm threshold and the decision from the same code the repo serves.
- **What is simulated:** the dataset is synthetic, as the page itself says. This is a demonstration of the pipeline, not a validated plant predictor.
- **How to run:** open the live link and press Score this observation. The local server command is under Run the demo locally below.

Story page: https://dwijjoshi14.github.io/#/work/predictive-maintenance-ml · Portfolio: https://dwijjoshi14.github.io/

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

## Run the demo locally

```bash
PYTHONPATH=src python -m uvicorn pm.serve:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and move tool wear, torque and speed. The page returns the
failure probability, the alarm, and what the decision costs per thousand observations
against inspecting every one.

The cost arithmetic is worth stating because it is where a demo like this usually goes
wrong. A decision is charged for itself, not for the probability:

| Decision | Cost |
| --- | --- |
| Alarm | one inspection, 50 |
| No alarm | the failures that slip through, probability x 2,500 |

Charging an inspection in the no-alarm branch is the tempting mistake, and it produces
the absurd result that a healthy machine costs more to run than one that is inspected
every time. `tests/test_serve.py` pins the invariant: following the alarm must never cost
more than inspecting everything.

Setting those two expressions equal gives the break-even probability, 50 / 2,500 = 0.02.
Below it, running on is cheaper; above it, an inspection pays for itself. The released
threshold is 0.03, which is where the validation sweep landed, one step above the pure
break-even. Both numbers are returned by the endpoint so the gap is visible rather than
implied.

`/health` reports the model name, threshold and test metrics, so a deployment can be
checked without scoring a row. The service refuses to answer rather than guessing if
`artifacts/` is missing.

### Deploying it

`index.py` at the root re-exports the app. Vercel reads `requirements.txt`, detects
FastAPI, and serves that one object as a single function. There is no `vercel.json`: the
current Python presets do not need one, and a legacy `builds` entry fights the preset and
triggers a configuration mismatch warning.

The dependency split is deliberate. `requirements.txt` holds only what the function
imports. `requirements-dev.txt` adds matplotlib, pytest and the test client. Measured in
a local virtualenv, matplotlib drags in fontTools and Pillow, and those three are larger
than the model and the dataset combined. The runtime set comes to roughly 350 MB
uncompressed against a 500 MB function limit, so the split is what keeps the deploy
inside it, and it shortens the cold start too.

The fitted model is committed in `artifacts/model.joblib` (about 550 KB) so the function
does not train on a cold start. Paths are resolved from the source file rather than the
working directory, because a serverless runtime does not promise what its cwd is.

The honest caveat: this is a demonstration on a synthetic dataset with published failure
rules. It shows the pipeline and the decision logic, not a validated plant predictor.

## Reproduce it

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements-dev.txt   # requirements.txt alone is the runtime set

python -m pytest                # 46 tests
PYTHONPATH=src python -m pm.train     # trains, writes artifacts/ and metrics.json
PYTHONPATH=src python -m pm.ablation  # capacity sweep and feature ablation
PYTHONPATH=src python -m uvicorn pm.serve:app --port 8000   # the demo
```

Everything is seeded, so the numbers above reproduce exactly. Pinned versions matter:
they are split between `requirements.txt` (runtime) and `requirements-dev.txt` (reports,
tests, and the local test client).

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
src/pm/                config, data, features, models, evaluate, train, ablation,
                       persist (saved model), serve (FastAPI app and page)
index.py               Vercel entrypoint, re-exports the same app
tests/                 46 tests: data contract, feature arithmetic, leakage, metrics,
                       threshold behaviour, reproducibility, the served endpoint
artifacts/             metrics.json, ablation.json, model.joblib, the three plots
docs/demo.png          screenshot of the live app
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
3. Log every scored observation with its decision, so the cost model can be audited
   against what actually happened rather than against a held out block.
4. Shadow mode: score live data for a month against the maintenance log and compare the
   cost model's predictions with what actually happened.
