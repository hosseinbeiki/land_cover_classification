# T10 - Phase 1 Report: Enhanced Hyperparameter Search

## Summary

Extended hyperparameter search did not improve baseline models.

This is documented as a scientific finding.

## Results

| Model | T09 CV | T10 CV | Delta | T09 Test | T10 Test | Delta |
|-------|--------|--------|-------|----------|----------|-------|
| RandomForest | 0.7297 | 0.7145 | -0.0152 | 0.7817 | 0.7797 | -0.0019 |
| XGBoost | 0.7418 | 0.7475 | +0.0057 | 0.7919 | 0.7886 | -0.0033 |

## Interpretation

1. Both models are at their performance ceiling for the current feature stack.

2. All deltas are within the across-fold standard deviation (CV std >= 0.026).

3. Extended search space did not identify better hyperparameters than T09.

4. The XGBoost early stopping experiment found best_iteration = 1032,

   but this did NOT improve test performance, indicating that more trees

   lead to overfitting on the training data with a small early stopping

   validation holdout (15% of ~96k samples).

## Decision

- Adopt T09 hyperparameters as the final model configuration.

- Hyperparameter tuning is confirmed to have diminishing returns for this

  project.

- Focus shifts to feature engineering and ablation (Phases 3, 5, 6).

## Reproducibility

- Script: src/models/t10_phase1_hyperparameter.py

- Results: experiments/T10/phase1_hyperparameter_search/phase1_results.json

- Random seed: 42
