"""Keyed estimator comparisons and held-out interval checks for benchmark tables."""

import numpy as np
import pandas as pd

from benchmarks.headtohead import head_to_head_coverage as H
from braid.target.conformal import conformal_quantile

STUDIES = ("TRA2", "Circ", "PC3E")


def vectors(*data):
    labeled = [s for s in data if isinstance(s, pd.Series)]
    if any(not s.index.equals(labeled[0].index) or not s.index.is_unique for s in labeled):
        raise ValueError("Series IDs or order do not agree")
    arrays = [np.asarray(s, dtype=float) for s in data]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Expected aligned one-dimensional vectors")
    return arrays


def metrics(y, lo, hi):
    y, lo, hi = vectors(y, lo, hi)
    if not (len(y) and np.isfinite(y + lo + hi).all() and np.all(lo <= hi)):
        raise ValueError("Missing target or invalid interval")
    hit = (lo <= y) & (y <= hi)
    n = len(y)
    p = hit.mean()
    z = H.Z95
    a = (p + z * z / (2 * n)) / (1 + z * z / n)
    b = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    score = hi - lo + 40 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return dict(
        n=n,
        hits=int(hit.sum()),
        coverage=p,
        low=a - b,
        high=a + b,
        width=np.mean(hi - lo),
        score=score.mean(),
    )


def folds(d, mode, seed=0):
    """Study or gene blocking keeps every block together. IDs are never used to fit."""
    if mode == "held_study":
        if d.study.isna().any() or set(d.study) != set(STUDIES):
            raise ValueError("Missing or unknown study")
        return [np.flatnonzero(d.study.to_numpy() == s) for s in STUDIES]
    if mode == "held_gene":
        keys = d[["study", "gene"]]
        if keys.empty or keys.isna().any().any() or keys.eq("").any().any():
            raise ValueError("Missing study or gene group")
        block = pd.factorize(pd.MultiIndex.from_frame(keys))[0]
        return [
            np.flatnonzero(np.isin(block, f))
            for f in np.array_split(np.random.default_rng(seed).permutation(max(block) + 1), 5)
        ]
    if mode != "fivefold":
        raise ValueError("Unknown fold design " + mode)
    return np.array_split(np.random.default_rng(seed).permutation(len(d)), 5)


def crossfit(point, y, groups):
    point, y = vectors(point, y)
    if not np.isfinite(point + y).all():
        raise ValueError("Unmeasured event in calibration")
    resid = np.abs(point - y)
    fold = np.zeros(len(y), int)
    q = np.full(len(y), np.nan)
    for k, test in enumerate(groups, 1):
        test = np.asarray(test)
        if (
            test.ndim != 1
            or test.dtype.kind not in "iu"
            or not 0 < test.size < len(y)
            or np.any(test < 0)
            or np.any(test >= len(y))
            or len(np.unique(test)) != test.size
            or fold[test].any()
        ):
            raise ValueError("Invalid or overlapping test indices")
        train = np.ones(len(y), bool)
        train[test] = False
        q[test] = conformal_quantile(resid[train], 0.05)
        fold[test] = k
    if not len(y) or not fold.all():
        raise ValueError("Missing test assignment")
    return np.maximum(-1, point - q), np.minimum(1, point + q), fold, q


def attach(d, b):
    for frame in (d, b):
        keys = frame[["id", "digest"]]
        if keys.empty or keys.isna().any().any() or keys.eq("").any().any():
            raise ValueError("Missing id or digest")
    if (
        not d.id.is_unique
        or not b.id.is_unique
        or set(zip(d.id, d.digest, strict=True)) != set(zip(b.id, b.digest, strict=True))
    ):
        raise ValueError("betAS count, group, coordinate or identifier mismatch")
    if (
        not np.isfinite(b[["betas", "betas_lo", "betas_hi"]]).all().all()
        or (b.betas_lo > b.betas_hi).any()
        or not b[["betas", "betas_lo", "betas_hi"]].abs().le(1).all().all()
    ):
        raise ValueError("Invalid comparator output")
    return d.merge(b, on=["id", "digest"], validate="one_to_one", sort=False)
