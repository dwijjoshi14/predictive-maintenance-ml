# Model card

## What this model is

A gradient boosted tree that scores one process observation and returns the probability
that the machine fails. Released with the alarm threshold that a maintenance cost model
recommends, not with a default of 0.5.

Version 0.1.0. Trained on the AI4I 2020 Predictive Maintenance Dataset.

## Intended use

- Deciding whether a process observation deserves an inspection, on a machine tool whose
  operators can supply a cost per inspection and a cost per unplanned failure.
- Teaching and portfolio demonstration of a full pipeline: contract check, time ordered
  split, feature engineering, cost based decision, reproducible artefacts.
- A starting point for a real plant, where the data source changes and the model is
  retrained.

## Not intended for

- **Automatic shutdown or control.** The output is a prompt to inspect, nothing more.
  It must not be wired to stop a spindle, and it cannot see a fault that no sensor in
  the dataset measures.
- **Safety critical decisions.** No redundancy, no failure analysis, no certification.
- **Machines outside the training distribution.** The data covers one synthetic
  machining process with a fixed set of sensors and three product variants.
- **Claims about real factory performance.** See the limitation on synthetic data.

## Data

10,000 rows, 339 failures (3.39 percent), five published failure modes and a known
quirk: 27 rows where the label and the failure flags disagree. Licence CC BY 4.0,
citation in `data/README.md`. Split by record order into 7,000 training, 1,000
validation and 2,000 test rows.

Failure rate is not stationary across the run: 3.97 percent in training, 2.20 in
validation, 1.95 in test. This is the single most important fact about the evaluation,
because it means the test block is drawn from a slightly different regime.

## Performance

Measured on the last 2,000 records, one row per observation:

| Setting | Precision | Recall | Caught | False alarms | Missed | Expected cost |
| --- | --- | --- | --- | --- | --- | --- |
| threshold 0.50 | 0.931 | 0.692 | 27 of 39 | 2 | 12 | 30,100 |
| threshold 0.03, cost tuned | 0.583 | 0.718 | 28 of 39 | 20 | 11 | 28,500 |

Average precision 0.773, ROC AUC 0.952. Base rate in the test block 0.020.

Threshold free comparison on validation, where model selection happened: logistic
regression 0.409 average precision, boosted tree 0.865, boosted tree on raw sensors
only 0.750.

## Limitations

1. **Synthetic data with published rules.** The failure modes are functions of the same
   columns the model sees, so high scores measure feature engineering and not insight
   into an unknown process. Transfer to real telemetry is untested.
2. **Small positive count in test.** 39 failures. Recall of 0.718 carries a wide
   interval, and the difference between 27 and 28 caught failures is one machine.
3. **Uncalibrated probabilities.** The cost model treats the score as a probability.
   That assumption is unchecked; an isotonic calibration step on validation is the next
   improvement and would likely move the optimal threshold.
4. **No temporal structure.** Observations are scored independently, with no rolling
   statistics, degradation trend or maintenance history.
5. **Cost model defaults are assumptions.** 50 per inspection and 2,500 per failure are
   placeholders. The threshold is only as good as those two numbers, which is why they
   live in `configs/default.json` and not in code.
6. **One process, one regime, no drift handling.**

## Retraining and monitoring

Retrain when the observed failure rate in production leaves the 2 to 4 percent band the
model was fitted in, when a new product variant appears, or when the sensor set changes.
Monitor the alarm rate weekly: a jump in alarms with no change in the maintenance log is
usually drift, not failing machines.

## Where the code is

`src/pm/train.py` produces every number in this card into `artifacts/metrics.json`.
`src/pm/ablation.py` produces the capacity sweep and the feature ablation into
`artifacts/ablation.json`. Both are seeded and pinned, so the numbers reproduce.
