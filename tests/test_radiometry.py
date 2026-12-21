"""Tests for the Sentinel-2 L2A radiometric offset handling."""

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("geopandas")

from src.features.build_feature_stack import apply_boa_offset, get_boa_offset


def test_offset_subtracted_and_clipped():
    dn = np.array([1000.0, 3500.0, 500.0, np.nan], dtype=np.float32)
    out = apply_boa_offset(dn, -1000.0)
    assert out[1] == 2500.0
    assert out[0] == 1.0 and out[2] == 1.0      # clipped to the minimum valid DN
    assert np.isnan(out[3])


def test_offset_from_metadata(tmp_path):
    safe = tmp_path / "S2A_MSIL2A_20250702T072321_N0511_R006_T39SWV_x.SAFE"
    safe.mkdir()
    (safe / "MTD_MSIL2A.xml").write_text(
        '<BOA_ADD_OFFSET band_id="0">-1000</BOA_ADD_OFFSET>')
    assert get_boa_offset(safe) == -1000.0


def test_offset_fallback_by_baseline(tmp_path):
    new = tmp_path / "S2A_MSIL2A_20250702T072321_N0511_R006_T39SWV_x.SAFE"
    old = tmp_path / "S2A_MSIL2A_20200702T072321_N0214_R006_T39SWV_x.SAFE"
    new.mkdir(); old.mkdir()
    assert get_boa_offset(new) == -1000.0
    assert get_boa_offset(old) == 0.0


def test_ndvi_changes_with_offset():
    b8, b4 = np.float32(3839.0), np.float32(3214.0)   # mean DN from the T06 statistics
    raw = (b8 - b4) / (b8 + b4)
    fixed = (b8 - 1000 - (b4 - 1000)) / (b8 - 1000 + b4 - 1000)
    assert fixed > raw                                   # the offset compresses NDVI
