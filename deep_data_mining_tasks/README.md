# BigQuery PyTorch Tasks

This package contains two new task-driven PyTorch tasks that load data from Google BigQuery public datasets.

## Tasks

1. `bq_linreg_penguin_body_mass`
   - Linear Regression
   - Predicts penguin `body_mass_g` from physical measurements.

2. `bq_logreg_penguin_species`
   - Logistic Regression
   - Classifies penguin species from physical measurements.

## Required packages

```bash
pip install torch numpy pandas google-cloud-bigquery db-dtypes
```

## Run

```bash
python tasks/bq_linreg_penguin_body_mass/task.py
python tasks/bq_logreg_penguin_species/task.py
```

## BigQuery note

These scripts use `google.cloud.bigquery.Client()`, so they require Google Cloud authentication in the environment.
