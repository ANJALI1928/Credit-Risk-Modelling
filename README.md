# Credit risk modelling

Exploratory credit risk modelling experiments in Python and Jupyter.

## Existing experiments
- `credit risk modeling-2.py`: Python script.
- `credit modelling.ipynb`, `credit risk modeling.ipynb`, `credit risk modeling_code.ipynb`, `credit_simple_logistic[1].ipynb`: notebook variants.

The canonical experiment, data source, dependency versions and evaluation protocol require verification. Keep all variants until their differences are understood. No production readiness or performance claim is made. Assess calibration, leakage and fairness before any real-world use.

## Reproducible educational benchmark

Run `python -m pip install -r requirements-benchmark.txt` then `python benchmark.py`. Downloads the original UCI dataset (Yeh, 2009, DOI 10.24432/C55S3H, CC BY 4.0). Raw records are not committed. The benchmark uses a stratified holdout and training-only transformations; excludes demographic features and identifiers. It is a new reference implementation, not a reproduction of the historic notebook results or a lending decision system. Excluding demographics does not establish fairness. A local approved CSV can be passed with `--data`.
