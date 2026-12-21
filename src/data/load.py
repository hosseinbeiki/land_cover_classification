"""
Data loading utilities.

Provides functions to load processed datasets from disk and to load
the project configuration. The actual features.parquet will be generated
in T06 (Preprocessing) and T07 (Sample Extraction).

Reference: T04 — Software Project Structure & Data Pipeline Foundation
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import load_config


def load_processed_data(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """
    Load the processed feature dataset from disk.

    The dataset path is read from config['features']['path'].
    Expected format: Parquet.

    Parameters
    ----------
    cfg : dict, optional
        Configuration dictionary. If None, load_config() is called.

    Returns
    -------
    pd.DataFrame
        Processed feature dataset.

    Raises
    ------
    FileNotFoundError
        If the processed dataset does not exist yet.
    """
    if cfg is None:
        cfg = load_config()

    path = Path(cfg["features"]["path"])

    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at: {path.resolve()}\n"
            f"This file will be generated in T06/T07. "
            f"Run the preprocessing pipeline first."
        )

    return pd.read_parquet(path)


def load_class_table(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """
    Load the reference class table (from T05).

    Parameters
    ----------
    cfg : dict, optional
        Configuration dictionary. If None, load_config() is called.

    Returns
    -------
    pd.DataFrame
        Reference class table.

    Raises
    ------
    FileNotFoundError
        If the class table does not exist.
    """
    if cfg is None:
        cfg = load_config()

    path = Path(cfg["paths"]["data_processed"]) / "qa_audit_sample.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Class table not found at: {path.resolve()}\n"
            f"Expected output from T05."
        )

    return pd.read_csv(path, encoding="utf-8")


def load_valid_reference_pixels(
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Load the valid reference pixels (from T05).

    This is the large file (7.5M rows) with columns:
    pixel_id, class_id, class_name, x, y, worldcover_value

    Parameters
    ----------
    cfg : dict, optional
        Configuration dictionary. If None, load_config() is called.

    Returns
    -------
    pd.DataFrame
        Valid reference pixels.
    """
    if cfg is None:
        cfg = load_config()

    path = Path(cfg["paths"]["data_interim"]) / "valid_reference_pixels.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Valid reference pixels not found at: {path.resolve()}\n"
            f"Expected output from T05."
        )

    return pd.read_csv(path, encoding="utf-8")


def load_study_area(cfg: dict[str, Any] | None = None):
    """
    Load the Study Area boundary as a GeoDataFrame.

    Requires geopandas to be installed.

    Parameters
    ----------
    cfg : dict, optional
        Configuration dictionary. If None, load_config() is called.

    Returns
    -------
    geopandas.GeoDataFrame
        Study Area polygon in EPSG:32639.
    """
    import geopandas as gpd

    if cfg is None:
        cfg = load_config()

    path = Path(cfg["paths"]["study_area"])

    if not path.exists():
        raise FileNotFoundError(
            f"Study Area not found at: {path.resolve()}"
        )

    return gpd.read_file(path)