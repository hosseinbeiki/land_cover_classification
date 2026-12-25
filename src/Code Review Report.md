# T06 — Code Review Report
**Reviewer:** سهیل عظیمی (Software)
**File:** `src/data/build_feature_stack.py`
**Date:** 2026-09-26
**Status:** ⚠️ PASS with minor issues

---

## 1. Overall Logic
✅ **Correct.** Pipeline order is sound:
`grid → bands → SCL mask → indices → save`.
Double-applying the mask after indices is a nice touch.

❌ **Issue:** `SAFE_ZIP_NAME`, `GRANULE`, `TARGET_CRS`, `TARGET_RES`, `NODATA`, `BUFFER_M` are hardcoded. Should be in `config.yaml`.

---

## 2. Config Usage
🟡 **Partial.**
- ✅ `load_config()` imported correctly.
- ✅ Only `random_seed` is read from config.
- ❌ All other constants are hardcoded.
- ❌ `config.py` expects `configs/config.yaml`, but file appears elsewhere.

---

## 3. Seed = 42
✅ **Correct.** Reads `project.random_seed` from config, validated in `config.py`.

---

## 4. SCL Masking
✅ **Good approach:**
- Vectorized with `np.isin()`
- NoData = -9999 (no neighbor-mean fill)
- Re-applied after indices
- Reports masked percentage

💡 **Suggestion:** Read masked classes from `config.yaml` instead of hardcoding.

---

## 5. Readability & Maintainability
**Score: 8/10**

✅ Strengths: docstrings, type hints, function separation, clear comments.
❌ Weaknesses: hardcoded constants, `import random` inside `main()`, `find_band()` defined inside `main()`.

---

## 6. What I Would Do Differently
1. Move all constants to `config.yaml`.
2. Move `find_band()` outside `main()`.
3. Move `import random` to top of file.
4. Guard against `inf` explicitly (not just `np.errstate`).
5. Add checkpoint save after each major step (optional).
6. Consider dask for large rasters (optional).

---

## 🐛 Bugs Found

1. **Config path mismatch:** `config.py` looks for `configs/config.yaml`, but file location is unclear.
2. **SAFE directory:** If `SAFE_ZIP_NAME` is a `.zip`, must extract before reading.
3. **Unused config key:** `paths.study_area` exists in config but script hardcodes it.

---

## ✅ Conclusion
Script is functional and well-written. With minor refactoring (config-driven constants), it will meet all T06 requirements.

**Recommendation:** Approve with minor changes.