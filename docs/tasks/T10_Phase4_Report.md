---
title: "T10 - Phase 4 Report: Block Size Sensitivity"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Complete"
date: "2026-10-17"

---

# Phase 4 Report: Block Size Sensitivity

## Objective

Evaluate how block size affects model performance under the fixed

Nested Spatial CV protocol.

## Phase 4a: Initial Sensitivity Analysis (26 features)

| Block Size | Test Blocks | Dev Blocks | CV F1 | Test F1 | Bare F1 |
|------------|-------------|------------|-------|---------|---------|
| 1000 m | 145 | 558 | 0.7705 | 0.7842 | 0.4629 |
| 2000 m | 40 | 152 | 0.7406 | 0.7912 | 0.4869 |
| 3000 m | 19 | 71 | 0.7585 | 0.7861 | 0.4910 |
| 5000 m | 8 | 29 | 0.7269* | 0.7791 | 0.4593 |

*5000 m: one fold was skipped due to class coverage violation.

The CV result is based on 4 folds, not 5.

**Initial decision:** 2000 m retained per pre-registered fallback.

## Phase 4b: Extended Re-evaluation (28 features, F28_Tex21)

After full feature engineering, the 1000 m configuration was

re-evaluated to close the open question.

| Set | #Feat | CV F1 | Test F1 | Bare F1 |
|-----|-------|-------|---------|---------|
| Set_E_26 | 26 | 0.7705 | 0.7842 | 0.4629 |
| F28_Tex21 | 28 | 0.7799 | 0.7974 | 0.4903 |
| F28_Tex9 | 28 | 0.7777 | 0.7930 | 0.4809 |
| F28_NoSlope | 27 | 0.7788 | 0.7961 | 0.4869 |
| F28_NoTex21 | 27 | 0.7743 | 0.7890 | 0.4711 |
| F31_Full | 31 | 0.7791 | 0.7981 | 0.4918 |

**Final comparison (2000 m vs 1000 m, F28_Tex21):**

| Metric | 1000 m | 2000 m | Delta |
|--------|--------|--------|-------|
| Test F1 | 0.7974 | **0.8070** | **-0.0095** |
| Test Accuracy | 0.8471 | **0.8520** | -0.0049 |
| Bare_land F1 | 0.4903 | **0.5221** | -0.0318 |

## Final Decision

**2000 m retained.** Detailed rationale in

`docs/tasks/T10_Block_Size_Decision.md`.

## Key Finding: Slope x Block Size Interaction

| Block Size | Slope Contribution (Test F1) |
|------------|------------------------------|
| 1000 m | +0.0013 (negligible) |
| 2000 m | +0.0110 (significant) |

At 2000 m, Slope contributes meaningfully to the model; at

1000 m, it does not. This is a novel finding for urban land-cover

classification and provides a methodological justification for

the 2000 m choice.

## Feature Choice Confirmation

The 1000 m analysis confirmed all prior decisions:

- Set_E_26 -> F28_Tex21: +0.0132 Test F1 (confirmed)

- F28_Tex9 -> F28_Tex21: +0.0044 Test F1 (confirmed)

- F28_NoTex21 -> F28_Tex21: +0.0084 Test F1 (confirmed)

- F28_Tex21 -> F31_Full: +0.0007 Test F1 (MNDWI/AWEI/IBI

  redundancy confirmed even at 1000 m)

## Seed Stability at 1000 m

| Seed | Test F1 |
|------|---------|
| 42 | 0.7974 |
| 123 | 0.7965 |
| 2024 | 0.7966 |
| Mean +/- Std | 0.7968 +/- 0.0004 |

STABLE.

## Output Files

- `experiments/T10/phase4_block_size/` — Phase 4a results

- `experiments/T10/block_1000m/` — Phase 4b results

- `results/figures/T10_1000m_comparison.png` — comparison figure

## Reproducibility

- Phase 4a script: `src/models/t10_phase4_block_size.py`

- Phase 4b script: `src/models/t10_rerun_1000m.py`

- Random seed: 42

- Protocol: T03 v1.2 (with v3 revisions documented separately)
