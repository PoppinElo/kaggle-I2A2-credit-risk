"""Utilities for generating cross-validation splits."""

import numpy as np

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
)


SPLITTER_REGISTRY = {
    "stratified_kfold": StratifiedKFold,
    "stratified_shuffle_split": StratifiedShuffleSplit,
}


def build_cross_validation_splits(y, config):
    """Generate cross-validation splits from a configuration."""

    method = config["method"]
    params = config.get("params", {})

    if method not in SPLITTER_REGISTRY:
        raise ValueError(
            f"Unsupported cross-validation method: {method}. "
            f"Available methods: {list(SPLITTER_REGISTRY)}"
        )

    splitter_class = SPLITTER_REGISTRY[method]
    splitter = splitter_class(**params)

    return list(
        splitter.split(
            np.zeros((len(y), 1)),
            y,
        )
    )