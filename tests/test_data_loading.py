"""
Unit tests for src/data/load.py

Run with:
    pytest tests/test_data_loading.py -v
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.load import (
    load_class_table,
    load_processed_data,
    load_study_area,
    load_valid_reference_pixels,
)
from src.utils.config import load_config, load_and_validate


# ============================================================
# Config tests
# ============================================================
def test_config_loads():
    """Config file loads and contains required keys."""
    cfg = load_config()
    assert "paths" in cfg
    assert "features" in cfg
    assert "project" in cfg
    assert cfg["project"]["random_seed"] == 42
    assert cfg["features"]["features_count"] == 28
    assert len(cfg["features"]["feature_names"]) == 28


def test_final_config_validates():
    """The final 28-feature config passes validation."""
    cfg = load_and_validate("configs/config.yaml")
    assert cfg["features"]["features_count"] == 28
    assert not {"MNDWI", "AWEI", "IBI"} & set(cfg["features"]["feature_names"])


def test_baseline_config_validates():
    """The archived 29-feature baseline config still passes validation."""
    cfg = load_and_validate("configs/archive/config_baseline.yaml")
    assert cfg["features"]["features_count"] == 29


# ============================================================
# load_processed_data tests
# ============================================================
def test_missing_processed_data_raises():
    """Missing features.parquet raises FileNotFoundError."""
    cfg = load_config()
    # Temporarily point to a non-existent path
    cfg["features"]["path"] = "data/processed/__nonexistent__.parquet"

    with pytest.raises(FileNotFoundError):
        load_processed_data(cfg)


def test_load_processed_data_with_mock(tmp_path):
    """Loading a valid parquet file returns a DataFrame."""
    cfg = load_config()

    # Create a small mock parquet file
    mock_path = tmp_path / "mock_features.parquet"
    mock_df = pd.DataFrame({
        "B2": [0.1, 0.2, 0.3],
        "B3": [0.2, 0.3, 0.4],
        "NDVI": [0.5, 0.6, 0.7],
        "label": [1, 2, 3],
    })
    mock_df.to_parquet(mock_path)

    cfg["features"]["path"] = str(mock_path)
    result = load_processed_data(cfg)

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 3
    assert "label" in result.columns
    assert list(result.columns) == ["B2", "B3", "NDVI", "label"]


# ============================================================
# load_class_table tests
# ============================================================
def test_load_class_table():
    """Class table loads successfully from T05 output."""
    cfg = load_config()
    path = Path(cfg["paths"]["data_processed"]) / "qa_audit_sample.csv"

    if not path.exists():
        pytest.skip(f"Class table not found: {path}")

    df = load_class_table(cfg)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 200

    # Standard columns from T05
    assert "pixel_id" in df.columns
    assert "class_id" in df.columns
    assert "class_name" in df.columns
    assert "x" in df.columns
    assert "y" in df.columns

    # Only 4 valid classes
    unique_classes = set(df["class_name"].unique())
    assert unique_classes.issubset(
        {"water", "vegetation", "built_up", "bare_land"}
    )


def test_class_table_missing_raises():
    """Missing class table raises FileNotFoundError."""
    cfg = load_config()
    cfg["paths"]["data_processed"] = "data/processed/__nonexistent_dir__"

    with pytest.raises(FileNotFoundError):
        load_class_table(cfg)


# ============================================================
# load_study_area tests
# ============================================================
def test_load_study_area():
    """Study Area loads with correct CRS."""
    pytest.importorskip("geopandas")

    cfg = load_config()
    path = Path(cfg["paths"]["study_area"])

    if not path.exists():
        pytest.skip(f"Study Area not found: {path}")

    gdf = load_study_area(cfg)

    assert len(gdf) >= 1
    assert gdf.crs is not None
    assert gdf.crs.to_epsg() == 32639


# ============================================================
# load_valid_reference_pixels tests
# ============================================================
def test_valid_reference_pixels_exists():
    """Large file exists (full load skipped due to size)."""
    cfg = load_config()
    path = Path(cfg["paths"]["data_interim"]) / "valid_reference_pixels.csv"

    if not path.exists():
        pytest.skip(f"Valid reference pixels not found: {path}")

    # Just verify the file exists and has reasonable size (> 100 MB)
    size_mb = path.stat().st_size / (1024 * 1024)
    assert size_mb > 100, f"File too small: {size_mb:.1f} MB"


def test_load_valid_reference_pixels_head():
    """Read only the first 5 rows of the large file."""
    cfg = load_config()
    path = Path(cfg["paths"]["data_interim"]) / "valid_reference_pixels.csv"

    if not path.exists():
        pytest.skip(f"Valid reference pixels not found: {path}")

    df = pd.read_csv(path, nrows=5)

    assert len(df) == 5
    assert list(df.columns) == [
        "pixel_id", "class_id", "class_name", "x", "y", "worldcover_value",
    ]
    assert df["class_name"].iloc[0] in {
        "water", "vegetation", "built_up", "bare_land",
    }