"""
Spatial cross-validation helpers.

Two leakage safeguards used by the training scripts:

1. ``drop_training_near_validation`` -- training samples within ``buffer_m``
   metres of the validation blocks of an outer CV fold are removed, so that
   spatially autocorrelated neighbours of a validation block cannot sit on the
   training side (the independent test set already has a one-block buffer).

2. ``select_params_by_inner_score`` -- chooses the hyper-parameters for the
   final model from the INNER-CV scores only. The outer-fold validation F1
   must never be used for selection, otherwise the outer CV estimate is no
   longer an honest estimate.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Iterable

import numpy as np


def drop_training_near_validation(train_df, val_df, blocks_gdf, buffer_m: float = 500.0,
                                  group_col: str = "spatial_block_id",
                                  x_col: str = "x", y_col: str = "y"):
    """Remove training samples closer than ``buffer_m`` to the validation blocks.

    The validation blocks are merged, buffered by ``buffer_m`` metres and every
    training sample falling inside that zone is dropped, so only a strip along
    the fold boundary is lost. (Dropping whole neighbouring blocks is far too
    aggressive when folds are made of scattered blocks: it removes about 75-80%
    of the training data and often all water samples.)

    ``x``/``y`` must be in the same CRS as ``blocks_gdf`` (EPSG:32639).
    """
    import shapely

    if buffer_m <= 0 or len(train_df) == 0:
        return train_df
    val_blocks = blocks_gdf[blocks_gdf[group_col].isin(val_df[group_col].unique())]
    if val_blocks.empty:
        return train_df
    zone = val_blocks.geometry.union_all().buffer(buffer_m) \
        if hasattr(val_blocks.geometry, "union_all") else val_blocks.geometry.unary_union.buffer(buffer_m)
    inside = shapely.contains_xy(zone, train_df[x_col].to_numpy(), train_df[y_col].to_numpy())
    return train_df.loc[~inside].copy()


def select_params_by_inner_score(fold_details: list[dict]) -> dict:
    """Pick final hyper-parameters using inner-CV scores only.

    Each element of ``fold_details`` needs ``best_params`` and
    ``inner_best_score``. The parameter set with the highest mean inner score
    across the outer folds wins (ties broken by how often it was selected).
    """
    scores = defaultdict(list)
    for d in fold_details:
        key = json.dumps(d["best_params"], sort_keys=True)
        scores[key].append(d["inner_best_score"])
    if not scores:
        raise ValueError("No fold details available for parameter selection")
    best_key = max(scores, key=lambda k: (np.mean(scores[k]), len(scores[k])))
    return json.loads(best_key)
