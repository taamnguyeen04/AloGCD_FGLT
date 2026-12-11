"""Per-sample training labels for audit tooling, independent of dataset adapter.

The ImageNet wrapper exposes `base_dataset.targets_arr`; the CUB wrapper does
not (it keeps a pandas frame plus a class map). Diagnostics and the schedule
auditor only need the truth array indexed by the split-local sample id, so this
helper normalises both layouts.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def training_truth(dist_dataset: Any) -> np.ndarray:
    """Class id per training sample, in the loader's sample-id space.

    Returns int64 with -1 for samples whose class is outside the mapped set.
    Raises AttributeError when the adapter exposes nothing usable, so callers
    can disable their audit path instead of crashing training.
    """
    base = getattr(dist_dataset, "base_dataset", None)
    if base is not None and hasattr(base, "targets_arr"):
        return np.asarray(base.targets_arr, dtype=np.int64).copy()

    inner = getattr(dist_dataset, "dataset", None)
    if inner is not None:
        if hasattr(inner, "targets_arr"):
            return np.asarray(inner.targets_arr, dtype=np.int64).copy()
        targets = getattr(inner, "targets", None)
        if targets is not None:
            arr = targets.numpy() if hasattr(targets, "numpy") else np.asarray(targets)
            return np.asarray(arr, dtype=np.int64).copy()
        data = getattr(inner, "data", None)
        columns = getattr(data, "columns", None)
        if data is not None and columns is not None and "target" in columns:
            # CUB metadata stores 1-based original class ids.
            raw = np.asarray(data["target"].to_numpy(), dtype=np.int64) - 1
            mapping = getattr(dist_dataset, "class_to_id", None)
            if mapping:
                return np.asarray(
                    [int(mapping.get(int(c), -1)) for c in raw], dtype=np.int64
                )
            return raw
    raise AttributeError(
        "distribution dataset exposes no training labels "
        f"({type(dist_dataset).__name__})"
    )
