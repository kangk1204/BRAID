"""Consistency across historical and manuscript workflows."""

import argparse

import numpy as np
import pytest

from benchmarks.headtohead.depth_titration import _recompute_inclevel
from benchmarks.psi_comparison import load_rmats_psi
from braid.commands.run import _run_differential_mode
from braid.flow.nmf_decompose import _build_read_fragment_matrix
from braid.target.psi_bootstrap import bootstrap_psi
from braid.target.rmats_bootstrap import parse_rmats_output


@pytest.mark.parametrize("kw", [{"skip_form_len": 0}, {"inc_form_len": np.inf}, {"model": "typo"}])
def test_psi_invalid(kw):
    with pytest.raises(ValueError):
        bootstrap_psi(2, 3, **kw)


def test_pairs_required():
    with pytest.raises(ValueError):
        _build_read_fragment_matrix(
            np.array([0, 0]), np.array([100, 105]), [[10]], [[20]], [(0, 10)]
        )
    with pytest.raises(ValueError):
        _build_read_fragment_matrix(np.array([0]), np.array([100]), [[10, 15]], [[20]], [(0, 10)])
    with pytest.raises(ValueError):
        _recompute_inclevel((1, 2), (3,), 2, 1)


def test_dispatch(monkeypatch, tmp_path):
    import braid.commands.differential as df

    seen = {}
    monkeypatch.setattr(df, "run_differential", lambda opts: seen.update(vars(opts)))
    args = argparse.Namespace(
        ctrl=["b"],
        treat=["a"],
        rmats="a",
        replicates=303,
        confidence=0.95,
        seed=73,
        swap_groups=True,
        strict=True,
        calibration="p",
        differential_model="sum",
    )
    _run_differential_mode(args, str(tmp_path))
    for k in (
        "strict",
        "swap_groups",
        "confidence",
        "seed",
        "calibration",
        "differential_model",
        "ctrl",
        "treat",
    ):
        assert seen[k] == getattr(args, k)


def test_non_se_named_coordinates(tmp_path):
    p = tmp_path / "RI.MATS.JC.txt"
    p.write_text(
        "chr\tstrand\triExonEnd\tIJC_SAMPLE_2\tSJC_SAMPLE_1\triExonStart_0base\tIJC_SAMPLE_1\tSJC_SAMPLE_2\n"
        "chr13\t-\t145\t17\t18\t12\t35\t21\n"
    )
    r = parse_rmats_output(str(tmp_path), strict=True)[0]
    assert r.event_id == "RI:chr13:-:12-145"
    assert (
        r.sample_1_inc_count,
        r.sample_1_exc_count,
        r.sample_2_inc_count,
        r.sample_2_exc_count,
    ) == (35, 18, 17, 21)


def test_flanks_legacy(tmp_path):
    p = tmp_path / "SE.MATS.JC.txt"
    p.write_text(
        "chr\tstrand\texonStart_0base\texonEnd\tupstreamEE\tdownstreamES\tIJC_SAMPLE_1\tSJC_SAMPLE_1\tIJC_SAMPLE_2\tSJC_SAMPLE_2\tIncLevel1\n"
        "c\t+\t200\t240\t100\t310\t1,3\t2,4\t2,3\t1,4\t0.4,NA\n"
        "c\t+\t200\t240\t111\t310\t1,3\t2,4\t2,3\t1,4\t0.5,0.3\n"
    )
    rows = load_rmats_psi(str(tmp_path))
    assert len(rows) == 2 and {r["psi"] for r in rows.values()} == {0.4}
