"""Validate the sample axis before stripping a pandas index or broadcasting."""
from __future__ import annotations

import numpy as np


def aligned(*values):
    first = None
    for value in values:
        if value is None:
            continue
        index = getattr(value, "index", None)
        if hasattr(index, "equals"):
            if not index.is_unique or (first is not None and not index.equals(first)):
                raise ValueError("Sample IDs must be unique and in the same order")
            first = index
        if np.ndim(value) != 1:
            raise ValueError("Expected one-dimensional event vectors with the same shape")
    return values


def numeric(*values):
    arrays = tuple(np.asarray(v, dtype=float) for v in aligned(*values))
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Event vectors must have the same shape")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite measurements or intervals")
    return arrays


def checked_bounds(low, high, *other):
    arrays = numeric(low, high, *other)
    if np.any(arrays[0] > arrays[1]):
        raise ValueError("Inverted interval")
    return arrays


def check_clip(clip):
    if np.shape(clip) != (2,) or not np.isfinite(clip).all() or not clip[0] < clip[1]:
        raise ValueError("Expected two strictly increasing finite clipping bounds")
