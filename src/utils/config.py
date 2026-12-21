"""
Configuration loader for the Tehran Land-Cover Classification project.

Loads configs/config.yaml and validates required keys.

Two feature stacks are supported:
  - 29 features (baseline, configs/archive/config_baseline.yaml, per T03 v1.2)
  - 28 features (final model, configs/config.yaml, after the T10 ablation:
    MNDWI, AWEI and IBI removed; Slope and Topo_Tex_21 added)
GNDVI and UI_urban are intentionally excluded (perfectly correlated
with NDWI and NDBI respectively).

Reference: T04 — Software Project Structure & Data Pipeline Foundation
"""

from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = "configs/config.yaml"

# Project-wide constants
# Baseline stack = 29 features, final production stack = 28 features
BASELINE_FEATURES_COUNT = 29
FINAL_FEATURES_COUNT = 28
ALLOWED_FEATURES_COUNTS = {BASELINE_FEATURES_COUNT, FINAL_FEATURES_COUNT}
EXPECTED_CLASSES_COUNT = 4
EXPECTED_RANDOM_SEED = 42
EXPECTED_MIN_DEV_BLOCKS = 7

# Features that were deliberately removed and must NOT reappear
FORBIDDEN_FEATURES = {"GNDVI", "UI_urban"}

# Feature groups common to both stacks
COMMON_FEATURE_GROUPS = [
    "spectral_bands",               # G1 (6)
    "indices",                      # G2 (3)
    "water_mask",                   # G3 (1)
    "specialized_indices",          # G4 (5)
    "dem_features",                 # G5 (1, nested)
    "red_edge_bands",               # G6 (4)
    "advanced_vegetation_indices",  # G7 (3)
]

# Groups that differ between the two stacks
BASELINE_ONLY_GROUPS = [
    "water_urban_indices",          # G8 (3): MNDWI, AWEI, IBI
    "texture_features",             # G9 (3)
]
FINAL_ONLY_GROUPS = [
    "vegetation_texture",           # NDVI_std, B11_std, B8A_std
    "slope",                        # Slope
    "topographic_texture",          # Topo_Tex_21
]

# Features removed after the T10 ablation (must not appear in the final stack)
FINAL_REMOVED_FEATURES = {"MNDWI", "AWEI", "IBI"}

# Kept for backward compatibility with older scripts
REQUIRED_FEATURE_GROUPS = COMMON_FEATURE_GROUPS + BASELINE_ONLY_GROUPS


def load_config(path: str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """
    Load the YAML configuration file.

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.
        Defaults to 'configs/config.yaml'.

    Returns
    -------
    dict
        Parsed configuration as a dictionary.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    yaml.YAMLError
        If the YAML file is malformed.
    """
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found at: {config_path.resolve()}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError(f"Config file is empty: {config_path.resolve()}")

    return config


def validate_config(config: dict[str, Any]) -> None:
    """
    Validate that the configuration contains all required keys
    and that the feature stack matches either the 29-feature baseline or
    the 28-feature final specification.

    Parameters
    ----------
    config : dict
        Configuration dictionary as returned by load_config().

    Raises
    ------
    KeyError
        If a required key is missing.
    ValueError
        If a required value is invalid.
    """
    # --- Top-level required keys ---
    required_top_level = [
        "project",
        "paths",
        "target",
        "features",
        "spatial_cv",
    ]
    for key in required_top_level:
        if key not in config:
            raise KeyError(f"Missing required top-level key: '{key}'")

    # Baseline config uses 'models' (+ 'experiment'); final config uses 'model'
    if "model" not in config and "models" not in config:
        raise KeyError("Missing required top-level key: 'model' (or 'models')")

    # --- Project section ---
    if "random_seed" not in config["project"]:
        raise KeyError("Missing 'project.random_seed'")

    if config["project"]["random_seed"] != EXPECTED_RANDOM_SEED:
        raise ValueError(
            f"random_seed must be {EXPECTED_RANDOM_SEED} per T03 v1.2, "
            f"got {config['project']['random_seed']}"
        )

    # --- Target section ---
    if "classes" not in config["target"]:
        raise KeyError("Missing 'target.classes'")

    if len(config["target"]["classes"]) != EXPECTED_CLASSES_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_CLASSES_COUNT} target classes per T02 v1.1, "
            f"got {len(config['target']['classes'])}"
        )

    # --- Features section ---
    features = config["features"]

    if "features_count" not in features:
        raise KeyError("Missing 'features.features_count'")

    expected_count = features["features_count"]
    if expected_count not in ALLOWED_FEATURES_COUNTS:
        raise ValueError(
            f"features_count must be one of {sorted(ALLOWED_FEATURES_COUNTS)} "
            f"(baseline / final), got {expected_count}"
        )

    if "feature_names" not in features:
        raise KeyError("Missing 'features.feature_names'")

    feature_names = features["feature_names"]

    # Length check
    if len(feature_names) != expected_count:
        raise ValueError(
            f"'features.feature_names' must contain exactly "
            f"{expected_count} entries, got {len(feature_names)}"
        )

    # Duplicate check
    if len(set(feature_names)) != len(feature_names):
        duplicates = [
            f for f in feature_names if feature_names.count(f) > 1
        ]
        raise ValueError(
            f"Duplicate entries in 'features.feature_names': "
            f"{sorted(set(duplicates))}"
        )

    # Forbidden features must NOT appear
    forbidden_present = FORBIDDEN_FEATURES.intersection(feature_names)
    if forbidden_present:
        raise ValueError(
            f"Forbidden features present (removed for being perfectly "
            f"correlated): {sorted(forbidden_present)}"
        )

    # The final stack must not contain the features removed in T10
    is_final = expected_count == FINAL_FEATURES_COUNT
    if is_final:
        removed_present = FINAL_REMOVED_FEATURES.intersection(feature_names)
        if removed_present:
            raise ValueError(
                f"Features removed after T10 ablation are present: "
                f"{sorted(removed_present)}"
            )

    # All required groups must exist
    required_groups = COMMON_FEATURE_GROUPS + (
        FINAL_ONLY_GROUPS if is_final else BASELINE_ONLY_GROUPS
    )
    for group_key in required_groups:
        if group_key not in features:
            raise KeyError(
                f"Missing required feature group: 'features.{group_key}'"
            )

    # --- Spatial CV section ---
    if "min_development_blocks" not in config["spatial_cv"]:
        raise KeyError("Missing 'spatial_cv.min_development_blocks'")

    if config["spatial_cv"]["min_development_blocks"] < EXPECTED_MIN_DEV_BLOCKS:
        raise ValueError(
            f"min_development_blocks must be >= {EXPECTED_MIN_DEV_BLOCKS} "
            f"per T03 v1.2, got "
            f"{config['spatial_cv']['min_development_blocks']}"
        )


def get_path(config: dict[str, Any], key: str) -> Path:
    """
    Retrieve a path from the config's 'paths' section as a Path object.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    key : str
        Key within config['paths'] (e.g., 'data_processed').

    Returns
    -------
    Path
        Path object for the requested key.
    """
    if "paths" not in config:
        raise KeyError("Config has no 'paths' section")

    if key not in config["paths"]:
        raise KeyError(f"Path key '{key}' not found in config['paths']")

    return Path(config["paths"][key])


def load_and_validate(path: str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """
    Load and validate the configuration in one step.

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.

    Returns
    -------
    dict
        Validated configuration dictionary.
    """
    config = load_config(path)
    validate_config(config)
    return config


def get_feature_names(config: dict[str, Any]) -> list[str]:
    """
    Return the ordered list of feature names (28 final / 29 baseline).

    Parameters
    ----------
    config : dict
        Validated configuration dictionary.

    Returns
    -------
    list[str]
        Ordered feature names.
    """
    return list(config["features"]["feature_names"])
