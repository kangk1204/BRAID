"""Hand-checked and property oracles for helpers outside the publication path."""

from concurrent.futures import Future

import numpy as np
import pandas as pd
import pytest

from braid.scoring.model import TranscriptScorer
from braid.splicing.statistics import beta_binomial_ci
from braid.target.conformal import nonconformity_scores, split_conformal_intervals
from braid.utils.interval import compute_coverage, find_overlapping, intersect_sorted_intervals


def test_enclosing_interval():
    assert list(find_overlapping(50, 51, np.array([0, 1, 4]), np.array([100, 2, 6]))) == [0]


def test_interval_oracle():
    # A set of integer cells is an exact independent oracle for half-open genomic intervals.
    rng = np.random.default_rng(41)
    for _ in range(75):
        left = np.sort(rng.integers(0, 60, 30))
        right = left + rng.integers(1, 40, 30)
        a, b = sorted(rng.integers(0, 85, 2))
        truth = [
            i
            for i, (l, r) in enumerate(zip(left, right, strict=True))
            if set(range(a, b)).intersection(range(l, r))
        ]
        assert list(find_overlapping(a, b, left, right)) == truth
        ref = [sum(l <= x < r for l, r in zip(left, right, strict=True)) for x in range(a, b)]
        assert list(compute_coverage(left, right, a, b)) == ref
    s, e = intersect_sorted_intervals(
        np.array([1, 3]), np.array([9, 7]), np.array([2]), np.array([8])
    )
    assert list(zip(s, e, strict=True)) == [(2, 8)]


@pytest.mark.parametrize("a,b", [(1, 0), (-1, 4), (np.nan, 1)])
def test_beta_domain(a, b):
    with pytest.raises(ValueError):
        beta_binomial_ci(a, b)


def test_scores_negative_scale():
    with pytest.raises(ValueError):
        nonconformity_scores([1], [0.4], [-0.3])


def test_no_conformal_broadcast():
    with pytest.raises(ValueError):
        split_conformal_intervals([1], [1], [1], np.array([0, 1]), np.array([[1], [2]]))


def test_distinct_class_ids():
    m = TranscriptScorer()
    x = np.zeros((4, m.n_features))
    with pytest.raises(ValueError):
        m.train(x, [0, 0.2, 1, 1], n_estimators=2)


def test_ml_order():
    m = TranscriptScorer()
    x = pd.DataFrame(np.zeros((4, m.n_features)), columns=m._feature_names, index=list("abcd"))
    with pytest.raises(ValueError):
        m.train(x, pd.Series([0, 1, 0, 1], index=list("acbd")), n_estimators=2)
    with pytest.raises(ValueError):
        m.score_batch(x[x.columns[::-1]])


def test_binary_class_matching():
    m = TranscriptScorer()

    class Swapped:
        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.tile([0.8, 0.2], (len(X), 1))

    m._model = Swapped()
    m._trained = True
    x = np.zeros((3, m.n_features))
    assert np.allclose(m.score_batch(x), 0.8) and m.score(x[0]) == 0.8


def test_parallel_order(monkeypatch):
    from braid.pipeline import AssemblyPipeline, PipelineConfig

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def submit(self, worker, config, chrom):
            fut = Future()
            fut.set_result([chrom])
            return fut

    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", Pool)
    monkeypatch.setattr("concurrent.futures.as_completed", lambda futures: reversed(list(futures)))
    p = AssemblyPipeline(PipelineConfig(bam_path="x"))
    assert p._process_chromosomes_parallel(["chr1", "chr2"], 2) == ["chr1", "chr2"]


def test_state_reset(monkeypatch):
    from braid.pipeline import AssemblyPipeline, PipelineConfig

    p = AssemblyPipeline(PipelineConfig(bam_path="a"))

    def once():
        p._stats.total_loci += 1
        return p._stats.total_loci

    monkeypatch.setattr(p, "_run_once", once)
    assert p.run() == p.run() == 1
