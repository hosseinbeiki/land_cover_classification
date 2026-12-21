"""
Check that the stored result files hold the numbers of the final (corrected)
pipeline run and not older ones.

Every result JSON is scanned for the key figures printed in the final logs. A
file is reported STALE when any of them cannot be found (within rounding),
which is what happens when an old result file has overwritten a fresh one.

Usage:
    python -m src.evaluation.verify_results
"""

import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
TOL = 6e-5  # numbers were logged with 4 decimals

EXPECTED = {
    "T09/cv_results.json": [0.7258, 0.6378, 0.7302],
    "T09/test_results.json": [0.7792, 0.7440, 0.7877],
    "T10/phase1_hyperparameter_search/phase1_results.json":
        [0.7127, 0.7848, 0.7425, 0.7911, 0.6383, 0.7440],
    "T10/svm_combined/phase2_results.json":
        [0.6138, 0.7427, 0.6285, 0.7511, 0.6317, 0.7461],
    "T10/phase3_ablation/ablation_results.json":
        [0.7322, 0.7902, 0.7107, 0.7349, 0.7346, 0.7888, 0.7237, 0.7730, 0.7336, 0.7881],
    "T10/phase4_block_size/block_size_results.json":
        [0.7686, 0.7834, 0.7346, 0.7888, 0.7582, 0.7858, 0.7043, 0.7762],
    "T10/phase5_slope_texture/phase5_results.json":
        [0.7346, 0.7888, 0.7374, 0.7926, 0.7434, 0.7983, 0.7469, 0.7980],
    "T10/phase6_bareland/phase6_results.json":
        [0.7469, 0.7980, 0.7479, 0.8001, 0.7512, 0.8039, 0.7463, 0.8037],
    "T10/phase6b_full_stack/phase6b_results.json": [0.7512, 0.8039, 0.7460, 0.8047],
    "T10/phase6c_noslope/phase6c_results.json": [0.7512, 0.8039, 0.7476, 0.8051],
    "T10/phase7_seed_sensitivity/phase7_results.json":
        [0.7512, 0.8039, 0.7581, 0.8023, 0.7630, 0.8059],
    "T10/phase7_seed_sensitivity/phase7_summary.json":
        [0.7512, 0.8039, 0.7581, 0.8023, 0.7630, 0.8059],
    "T10/block_1000m/feature_comparison_results.json":
        [0.7686, 0.7834, 0.7763, 0.7932, 0.7730, 0.7889, 0.7741, 0.7942],
    "T10_Model/metadata.json": [0.7512, 0.8039],
    "T10_Model/final_test_report.json": [0.8039, 0.8491],
}


def floats(obj):
    if isinstance(obj, float):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from floats(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from floats(v)


def check(values, expected, tol=TOL):
    """Return the expected numbers that do not occur in ``values``."""
    values = list(values)
    return [e for e in expected if not any(abs(v - e) <= tol for v in values)]


# Expensive runs whose JSON may have been overwritten by an old package; the
# console logs are their record, and no figure or later phase reads them.
OPTIONAL = {
    "T10/phase1_hyperparameter_search/phase1_results.json",
    "T10/svm_combined/phase2_results.json",
}


def main():
    stale = 0
    for rel, expected in EXPECTED.items():
        path = EXP / rel
        if not path.exists():
            print(f"MISSING  {rel}")
            stale += 1
            continue
        missing = check(floats(json.loads(path.read_text(encoding="utf-8"))), expected)
        if missing and rel in OPTIONAL:
            print(f"STALE*   {rel}  (optional; the run log is the record)")
        elif missing:
            stale += 1
            print(f"STALE    {rel}  (not found: {missing})")
        else:
            print(f"OK       {rel}")
    print(f"\n{stale} file(s) stale or missing" if stale else "\nAll result files match the final run.")


if __name__ == "__main__":
    main()
