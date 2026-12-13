# Credit Risk Modelling

An exploration of credit-card payment default using the UCI Default of Credit Card Clients dataset. The original notebooks are retained; the executable benchmark provides a separate, repeatable evaluation.

**Contents:** [Data and method](#data-and-method) · [Held-out results](#held-out-results) · [Run](#run)

## Data and method

The [UCI dataset](https://doi.org/10.24432/C55S3H) contains 30,000 observations. The benchmark uses credit limits, repayment status, bill amounts and payment amounts. Identifiers and demographic variables are excluded.

A stratified 75/25 holdout separates training from evaluation. Median imputation and scaling are fitted within a logistic regression pipeline using only training observations.

## Held-out results

| Metric | Value |
| --- | ---: |
| Training / test observations | 22,500 / 7,500 |
| ROC-AUC | 0.7142 |
| Balanced accuracy | 0.6051 |
| Brier score | 0.1461 |

[Recorded benchmark run](https://github.com/ANJALI1928/Credit_Risk_Modeling/actions/runs/49094614528).

## Run

```bash
python -m pip install -r requirements-benchmark.txt
python benchmark.py
python -m unittest discover -s tests -v
```

The benchmark retrieves the public dataset at runtime. Alternatively, pass an approved local CSV with `python benchmark.py --data path/to/data.csv`.

The notebooks document earlier experiments; their original metrics have not been reproduced. This benchmark is educational, not a lending decision system. Excluding demographic variables does not establish fairness.
