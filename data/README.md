# Data

`ai4i2020.csv` is the AI4I 2020 Predictive Maintenance Dataset, unmodified, as
published by the UCI Machine Learning Repository.

- 10,000 rows, 14 columns, one row per process observation
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode)
- DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)

Citation:

```text
AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020).
UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C.
```

The dataset accompanies S. Matzka, *Explainable Artificial Intelligence for
Predictive Maintenance Applications*, 2020 IEEE International Conference on
Artificial Intelligence for Industries.

## What it is, and is not

The publisher describes it as a synthetic dataset that reflects real predictive
maintenance data. The failure modes are generated from stated physical rules, for
example heat dissipation failure when the temperature rise is under 8.6 K and speed
is under 1380 rpm, and power failure outside 3500 to 9000 W. That matters for how the
results should be read, and `docs/model_card.md` deals with it directly.

## Columns

| Column | Role | Notes |
| --- | --- | --- |
| `UDI` | record order | 1 to 10000, used for the time ordered split |
| `Product ID` | identifier | quality variant plus serial |
| `Type` | feature | L, M or H quality variant, 50, 30 and 20 percent of rows |
| `Air temperature [K]` | feature | random walk, sigma 2 K around 300 K |
| `Process temperature [K]` | feature | air temperature plus about 10 K |
| `Rotational speed [rpm]` | feature | from a 2860 W power figure plus noise |
| `Torque [Nm]` | feature | about 40 Nm, sigma 10 Nm |
| `Tool wear [min]` | feature | minutes the tool has run |
| `Machine failure` | target | 1 if any failure mode is true |
| `TWF` | failure mode | tool wear failure |
| `HDF` | failure mode | heat dissipation failure |
| `PWF` | failure mode | power failure |
| `OSF` | failure mode | overstrain failure |
| `RNF` | failure mode | random failure, 5 rows in the whole file |

The five failure mode columns are not features in this pipeline, they are the
explanation of the label. Training on them would leak the answer.

## A quirk worth knowing

The label is meant to be the OR of the five failure mode flags, and in 9,973 of
10,000 rows it is. In the other 27 rows they disagree: five random failure rows carry
the flag with the label clear, and twenty two failures carry no flag at all. The
pipeline treats this as a bounded property of the file (under 0.5 percent) rather than
rejecting the data, and `tests/test_data.py` pins the count so a different file version
cannot arrive unnoticed.
