# Changelog

All notable changes to this project. Version numbers follow semantic versioning, and
dates are the date of the change, not the date of publication.

## 0.1.0, first public release

First version published, 2026-12-07.

- Data contract for the AI4I 2020 dataset: required columns, binary target, no
  duplicated records, and the label checked against the five failure flags, with the 27
  known disagreements bounded rather than rejected.
- Run ordered three way split, so model selection and threshold selection happen on
  data the reported numbers are not measured on.
- Physics features: temperature rise, shaft power from torque and speed, wear times
  torque, and torque per rpm, plus one hot product variant.
- Two candidates, scaled logistic regression and a regularised boosted tree, selected
  on validation average precision.
- Alarm threshold chosen by a maintenance cost model instead of a fixed 0.5, with both
  operating points reported.
- Artefacts: `metrics.json`, `ablation.json`, precision recall curve, confusion matrix,
  permutation importance.
- 30 tests covering the data contract, feature arithmetic, absence of target leakage,
  metric arithmetic, threshold behaviour and reproducibility.
- CI that installs the pinned dependencies, runs the tests, retrains and uploads the
  artefacts on every push.
