# Experiment Configuration

## Spatial Block Construction

### Variogram Analysis (T03 v1.2, Section 6)

**Diagnostic variable:** NDVI (Sentinel-2 summer 2025)

**Findings:**

- NDVI variance is very small (std = 0.0915).

- 2D polynomial detrending (degree = 2) explained only 7.84% of variance,

  indicating no strong large-scale trend.

- Variogram fitting with three estimators (Matheron, Cressie-Hawkins, Dowd)

  produced ranges equal to the bounding box diagonal (~54,890 m), meaning

  the model hit its upper bound.

- Nugget-to-sill ratios were 0.83 (Matheron), 0.66 (Cressie-Hawkins),

  and 0.54 (Dowd) — all well above the 0.5 threshold.

**Interpretation:**

NDVI in Tehran exhibits a **pure nugget effect** at scales larger than the

10 m pixel size. This means there is no detectable spatial autocorrelation

in NDVI at the scales relevant to block-based cross-validation.

**Decision:**

Because variogram-based block size selection cannot be applied when the

variogram shows a pure nugget effect, the block size was selected using

a documented fallback rule:

- Fallback range: 1500 m (documented in T03 v1.2 Section 6).

- Selected block size: 2000 m (smallest candidate >= 1500 m).

**Sensitivity Analysis Plan:**

A full sensitivity analysis across block sizes [1000, 2000, 3000, 5000] m

will be reported in T10 (Ablation Study), using the same model stack and

same spatial CV protocol. The final block size will be reported as the one

that provides the most robust performance across block-size configurations.

**Limitation to report in paper:**

"NDVI was not suitable for variogram-based block size selection in this

study area due to the pure nugget effect. An alternative fallback rule

based on domain knowledge and sensitivity analysis was used."

### Selected Configuration

- Block size: 2000 m

- Total blocks with data: 202

- Test blocks: 40 (160.00 km², 19.80% of study area)

- Buffer blocks: 10

- Development blocks: 152

- Independent Test selection: Deterministic greedy fill (T03 v1.2 Section 4)

- Test block IDs: recorded in data/processed/test_block_ids.json
