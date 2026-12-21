# T10 - Phase 2 Report: SVM Sample Size Study

## Objective

Address the unfair SVM comparison in T09 (SVM: 20k samples vs RF/XGB: 96k samples)

by testing whether increasing SVM training sample size improves performance.

## Method

Using best hyperparameters from Phase 1 (C=10.0, gamma="scale"), SVM was

retrained and evaluated at three sample sizes under the same Nested

Spatial CV protocol as T09.

## Results

| Sample Size | CV Mean F1 | CV Std | Test Macro F1 | Test Accuracy |
|-------------|------------|--------|---------------|---------------|
| 20,000 | 0.6223 | 0.0637 | 0.7463 | 0.7519 |
| 35,000 | 0.6234 | 0.0641 | 0.7549 | 0.7613 |
| 50,000 | 0.6291 | 0.0615 | 0.7497 | 0.7486 |
| Delta (20k->50k) | +0.0068 | — | +0.0034 | -0.0033 |

## Interpretation

1. Increasing sample size from 20k to 50k produced negligible improvement

   (CV: +0.0068, Test: +0.0034), both well within the across-fold standard

   deviation (CV std >= 0.06).

2. SVM exhibits a performance ceiling at approximately F1 = 0.75.

3. The limitation of SVM for this dataset is model-intrinsic, not

   sample-size-dependent.

4. The T09 unfair comparison concern is resolved: SVM would not have

   performed significantly better with more samples.

## Scientific Conclusion

XGBoost (Test F1 = 0.79) is genuinely the best model for this task, and

its superiority over SVM (Test F1 = 0.75) is not an artifact of

different sample sizes.

## Hyperparameter Search Result

Phase 1 GridSearch confirmed the T09 hyperparameters:

- Best C = 10.0 (consistent with T09)

- Best gamma = "scale" (consistent with T09)

- CV F1 = 0.6285 +/- 0.0682 (compared to T09: 0.6259 +/- 0.0698)

No improvement was observed from the extended search.

## Files

- experiments/T10/svm_combined/phase1_results.json

- experiments/T10/svm_combined/phase2_results.json

- experiments/T10/svm_combined/SVM_20000.joblib

- experiments/T10/svm_combined/SVM_35000.joblib

- experiments/T10/svm_combined/SVM_50000.joblib
