# T10 - Phase 6B Report: Full Stack Comparison

## Objective

Close the open question from Phase 3: with Slope and Topo_Tex_21 added,

are the Water/Urban indices (MNDWI, AWEI, IBI) still redundant?

## Results

| Metric | F28_Tex21 | F31_Full | Delta |
|--------|-----------|----------|-------|
| #Features | 28 | 31 | +3 |
| CV Mean F1 | 0.7523 | 0.7482 | -0.0040 |
| Test Macro F1 | 0.8070 | 0.8075 | +0.0006 |
| Test Accuracy | 0.8520 | 0.8537 | +0.0017 |
| Water F1 | 0.9950 | 0.9935 | -0.0014 |
| Vegetation F1 | 0.7899 | 0.7921 | +0.0022 |
| Built_up F1 | 0.9209 | 0.9219 | +0.0011 |
| Bare_land F1 | 0.5221 | 0.5225 | +0.0004 |

## Decision

**KEEP F28_Tex21** (28 features, no MNDWI/AWEI/IBI).

## Rationale

1. Test F1 delta (+0.0006) is well within the across-fold std (~0.03).

2. CV F1 actually decreases slightly with F31 (-0.0040).

3. Bare_land is essentially unchanged (+0.0004).

4. Water F1 marginally decreases (-0.0014), suggesting the

   Water/Urban indices add noise without information.

5. Simpler model (28 features) preferred when results are equivalent.

## Scientific Conclusion

The Water/Urban indices (MNDWI, AWEI, IBI) are confirmed redundant

in the full feature stack. The base NDWI captures water information

sufficiently, and the additional indices do not add discriminative

value. This closes the open question from Phase 3 with full evidence.

## Final Feature Stack

28 features:

- G1 Base bands (6): B2, B3, B4, B8, B11, B12

- G2 Base indices (3): NDVI, NDWI, NDBI

- G3 Water mask (1): Water_Mask

- G4 Specialized (5): BAEI, DBSI, BSI, MNDBaI, NDBI_NDVI_ratio

- G5 DEM (1): DEM_elevation

- G6 Red Edge (4): B5, B6, B7, B8A

- G7 Adv Veg (3): EVI, MSAVI, NDRE

- G9 Veg Texture (3): NDVI_std, B11_std, B8A_std

- G10 Slope (1): Slope

- G11 Topo Texture (1): Topo_Tex_21

## Files

- experiments/T10/phase6b_full_stack/phase6b_results.json

- experiments/T10/phase6b_full_stack/final_decision.json
