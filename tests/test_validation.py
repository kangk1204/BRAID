"""Exercise the comparison code without study data."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.validation import attach, crossfit, folds, metrics
from braid.flow.decompose import solve_nnls_regularized


def test_join_uses_keys_and_counts():
    data = pd.DataFrame({"id": ["first", "second"], "digest": ["A", "B"]})
    other = (
        data.assign(betas=[0.3, 0.5], betas_lo=[0.1, 0.2], betas_hi=[0.6, 0.7]).iloc[::-1].copy()
    )
    result = attach(data, other)
    assert result.id.tolist() == data.id.tolist()
    assert result.betas.tolist() == [0.3, 0.5]
    with pytest.raises(ValueError):
        attach(data, other.iloc[:1])
    with pytest.raises(ValueError):
        attach(data, other.assign(id=["first", "first"]))
    with pytest.raises(ValueError):
        attach(data, other.assign(digest=["A", "B"]))


def test_isolation_and_rank():
    n = 90
    d = pd.DataFrame(
        {
            "study": np.repeat(["TRA2", "Circ", "PC3E"], 30),
            "gene": np.tile(np.repeat(["a", "b", "c", "d", "e"], 6), 3),
            "braid": np.zeros(n),
            "y": np.arange(n) / 100,
        }
    )
    for design in ("fivefold", "held_study", "held_gene"):
        groups = folds(d, design)
        _, _, _, q = crossfit(d.braid, d.y, groups)
        for g in groups:
            z = d.y.to_numpy(copy=True)
            other = np.delete(z, g)
            k = int(np.ceil(0.95 * (len(other) + 1))) - 1
            assert np.all(q[g] == sorted(other)[k])
            z[g] = 1
            _, _, _, changed = crossfit(d.braid, z, groups)
            np.testing.assert_array_equal(q[g], changed[g])


def test_matrix_empty_shapes():
    for m, n in [(0, 3), (4, 0)]:
        w, c = solve_nnls_regularized(np.zeros((m, n)), np.zeros(m))
        assert w.shape == (n,) and np.isnan(c) and not w.any()
    with pytest.raises(ValueError):
        solve_nnls_regularized(np.zeros((3, 0)), np.zeros(0))


def test_missing_endpoint_is_an_error():
    with pytest.raises(ValueError):
        metrics([np.nan], [-1], [1])
