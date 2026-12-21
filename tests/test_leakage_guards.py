"""Tests for the leakage safeguards and the NaN-aware texture helper."""

import numpy as np
import pandas as pd
import pytest

from src.utils.spatial_cv import (
    drop_training_near_validation,
    select_params_by_inner_score,
)


def _grid_blocks(n=4, size=1000.0):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    rows = []
    bid = 0
    for i in range(n):
        for j in range(n):
            rows.append({"spatial_block_id": bid,
                         "geometry": box(i * size, j * size, (i + 1) * size, (j + 1) * size)})
            bid += 1
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32639")


def test_buffer_removes_only_a_strip():
    blocks = _grid_blocks()
    rng = np.random.default_rng(0)
    pts = pd.DataFrame({"x": rng.uniform(0, 4000, 20000), "y": rng.uniform(0, 4000, 20000)})
    pts["spatial_block_id"] = ((pts.x // 1000).astype(int) * 4 + (pts.y // 1000).astype(int))
    val = pts[pts["spatial_block_id"] == 5]          # block at grid (1, 1)
    train = pts[pts["spatial_block_id"] != 5]
    out = drop_training_near_validation(train, val, blocks, buffer_m=200)
    assert 0 < len(out) < len(train)
    # nothing left within 200 m of block 5 = [1000, 2000] x [1000, 2000]
    dx = np.maximum(np.maximum(1000 - out.x, out.x - 2000), 0)
    dy = np.maximum(np.maximum(1000 - out.y, out.y - 2000), 0)
    assert (np.hypot(dx, dy) >= 199).all()
    # a 200 m strip around one block is a small share of the data, not ~all of it
    assert len(out) / len(train) > 0.8


def test_buffer_zero_keeps_everything():
    blocks = _grid_blocks()
    df = pd.DataFrame({"x": [10.0, 3500.0], "y": [10.0, 3500.0], "spatial_block_id": [0, 15]})
    out = drop_training_near_validation(df.iloc[[1]], df.iloc[[0]], blocks, buffer_m=0)
    assert len(out) == 1


def test_label_safe_xgb_handles_missing_class():
    pytest.importorskip("xgboost")
    from src.utils.estimators import LabelSafeXGBClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4))
    y = np.repeat([1, 2, 3], 100)                    # class 0 is absent
    X[y == 2] += 3
    X[y == 3] -= 3
    clf = LabelSafeXGBClassifier(n_estimators=10, max_depth=3).fit(X, y)
    assert set(clf.predict(X)) <= {1, 2, 3}
    assert (clf.predict(X) == y).mean() > 0.9


def test_param_selection_uses_inner_scores_only():
    folds = [
        # outer F1 is deliberately absent / misleading: only inner scores count
        {"best_params": {"max_depth": 4}, "inner_best_score": 0.70, "f1_macro": 0.60},
        {"best_params": {"max_depth": 8}, "inner_best_score": 0.80, "f1_macro": 0.99},
        {"best_params": {"max_depth": 4}, "inner_best_score": 0.72, "f1_macro": 0.99},
    ]
    assert select_params_by_inner_score(folds) == {"max_depth": 8}


def test_local_std_ignores_nan_and_keeps_mask():
    from scipy.ndimage import uniform_filter  # noqa: F401  (needed by the module)
    pytest.importorskip("rasterio")
    from src.features.build_feature_stack import local_std

    a = np.full((20, 20), 5.0, dtype=np.float32)
    a[0:3, 0:3] = np.nan
    out = local_std(a, 5)
    # constant field -> zero texture everywhere valid (NaN must not create edges)
    assert np.nanmax(out) < 1e-3
    assert np.isnan(out[0, 0])


def test_winsorizer_clips_to_training_percentiles():
    from src.utils.estimators import Winsorizer

    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 2))
    X[0, 0] = 1e6                                    # extreme outlier in the training data
    w = Winsorizer().fit(X)
    out = w.transform(np.array([[1e9, -1e9], [0.0, 0.0]]))
    assert out[0, 0] < 10 and out[0, 1] > -10          # outliers are pulled in
    assert abs(out[1, 0]) < 0.1                       # the bulk is untouched
    assert w.hi_[0] < 10                              # percentile ignores the 1e6 outlier


def test_stale_results_are_moved_when_inputs_change(tmp_path):
    from src.utils.results_cache import ensure_fresh_results

    data = tmp_path / "table.csv"
    data.write_text("a,b\n1,2\n")
    out = tmp_path / "phase"
    out.mkdir()
    (out / "results.json").write_text("{}")

    assert ensure_fresh_results(out, [data]) is False      # no fingerprint yet -> stale
    assert not (out / "results.json").exists()
    assert any(p.name.startswith("_stale_") for p in out.iterdir())

    (out / "results.json").write_text("{}")
    assert ensure_fresh_results(out, [data]) is True       # same inputs -> kept

    data.write_text("a,b\n1,3\n")                          # inputs change
    assert ensure_fresh_results(out, [data]) is False
    assert not (out / "results.json").exists()
