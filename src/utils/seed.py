"""
Random seed management for reproducibility.

Ensures that all stochastic operations in the project are reproducible
by fixing random seeds across Python, NumPy, and other libraries.

Reference: T03 v1.1 (RANDOM_SEED = 42), T04 — Software Project Structure
"""

import os
import random

import numpy as np

from src.utils.config import load_config


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across libraries.

    Fixes seeds for:
    - Python's built-in `random` module
    - NumPy
    - PYTHONHASHSEED environment variable

    Parameters
    ----------
    seed : int
        Random seed value. Defaults to 42 (project standard per T03 v1.1).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Optional: fix seeds for sklearn/tensorflow/torch if installed
    try:
        import sklearn  # noqa: F401
        # sklearn uses numpy's seed; no separate setter needed
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    print(f"✅ Random seed set to: {seed}")


def set_seed_from_config() -> int:
    """
    Read the random seed from configs/config.yaml and apply it.

    Returns
    -------
    int
        The seed value that was set.
    """
    config = load_config()
    seed = config["project"]["random_seed"]
    set_seed(seed)
    return seed


def get_seed_from_config() -> int:
    """
    Read the random seed from config without applying it.

    Useful for logging or documentation purposes.

    Returns
    -------
    int
        The seed value from config.
    """
    config = load_config()
    return config["project"]["random_seed"]


# Default project seed (can be overridden via config)
RANDOM_SEED = 42