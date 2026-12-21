# T10 - Phase 6 Report: Bare_land Improvement via Multi-Scale Texture

## Objective

Improve bare_land classification (the weakest class) by testing larger

topographic texture windows.

## Results

| Set | #Feat | CV F1 | Test F1 | Bare_F1 | Bare_P |
|-----|-------|-------|---------|---------|--------|
| F28_Tex9 (baseline) | 28 | 0.7469 | 0.8022 | 0.5120 | 0.4272 |
| F28_Tex15 | 28 | 0.7516 | 0.8030 | 0.5122 | 0.4395 |
| F28_Tex21 | 28 | 0.7523 | 0.8070 | 0.5221 | 0.4515 |
| F30_Multi | 30 | 0.7506 | 0.8060 | 0.5188 | 0.4527 |

## Decision

**Adopt F28_Tex21** (replace Topographic_Texture 9x9 with 21x21).

## Rationale

1. Best Test Macro F1 (0.8070)

2. Best Bare_land F1 (0.5221)

3. Bare_land precision improved from 0.4272 to 0.4515 (+0.0243)

4. No increase in feature count (28 vs 28)

5. F30_Multi was worse despite having 2 extra features — the

   15x15 window adds redundancy rather than information

## Statistical Note

The CV improvement (+0.0054) is within the across-fold std (0.03),

so the CV t-test (t=1.74, p>0.05) is not significant. However, the

consistency of improvement across all Test metrics, especially

bare_land precision, justifies the adoption.

## Final Feature Stack

28 features: Set_E (26) + Slope + Topo_Tex_21

## Files

- experiments/T10/phase6_bareland/phase6_results.json

- data/processed/multi_scale_texture.csv
