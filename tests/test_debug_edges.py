"""Independent edge cases for adjacent APIs used by the CLI and benchmarks."""

import argparse

import numpy as np
import pandas as pd
import pytest

from benchmarks import validation as r
from benchmarks.headtohead import head_to_head_coverage as h
from braid.adapters.base import CallerEvent, calibrate_event
from braid.adapters.parsers import parse_majiq, parse_suppa2
from braid.commands.psi import _combine_replicate_results, _resolve_effective_replicate_count
from braid.target.conformal import load_differential_conformal_calibrator
from braid.target.extractor import load_gene_transcripts, parse_region_string
from braid.target.psi_bootstrap import PSIResult


@pytest.mark.parametrize("bad", ["2,NA,4", "1.5,2", "1,-1"])
def test_bench_counts(bad):
    with pytest.raises(ValueError):
        h._ivec(bad)


@pytest.mark.parametrize("bad", [[0, 0, 1], [0, -1], [0.1, 1]])
def test_fold_partition(bad):
    with pytest.raises(ValueError):
        r.crossfit([0, 1, 0], [0, 0, 0], [bad, [2]])


def test_vector_no_broadcast():
    with pytest.raises(ValueError):
        r.metrics([0, 1], [[0], [0]], [0, 0])
    with pytest.raises(ValueError):
        r.crossfit([0], [0, 1], [[0], [1]])


def test_series_indices():
    a = pd.Series([0, 1], index=["A", "B"])
    with pytest.raises(ValueError):
        r.crossfit(a, a.iloc[::-1], [[0], [1]])


def test_permuted_psi():
    def row(k, psi):
        return PSIResult(
            k,
            "SE",
            "G",
            "chr1",
            psi,
            psi - 0.05,
            psi + 0.05,
            0.1,
            int(psi * 100),
            int((1 - psi) * 100),
        )

    a, b = row("a", 0.2), row("b", 0.8)
    out = _combine_replicate_results([[a, b], [b, a]], 0.95)
    assert out[0].psi == pytest.approx(0.2) and out[1].inclusion_count == 160
    with pytest.raises(ValueError):
        _combine_replicate_results([[a, b], [a]], 0.95)


def test_zero_depth_psi():
    a = PSIResult("a", "SE", "G", "chr1", 0.8, 0.7, 0.9, 0.1, 80, 20)
    z = PSIResult("a", "SE", "G", "chr1", 0, 0, 0, np.nan, 0, 0)
    assert _combine_replicate_results([[a], [z]], 0.95)[0].psi == 0.8


def test_ragged_replicates():
    ev = lambda n: argparse.Namespace(
        sample_1_inc_replicates=(1,) * n, sample_1_exc_replicates=(3,) * n
    )
    with pytest.raises((ValueError, SystemExit)):
        _resolve_effective_replicate_count([ev(2), ev(3)], 2, True)


def test_gtf_replaced(tmp_path):
    f = tmp_path / "x.gtf"

    def lookup(end):
        f.write_text(
            f'chr1\ts\texon\t2\t{end}\t.\t+\t.\tgene_name "A"; gene_id "a"; transcript_id "x";\n'
        )
        return load_gene_transcripts(str(f), "A")[0].exons

    assert lookup(3) == ((1, 3),)
    assert lookup(21) == ((1, 21),)


@pytest.mark.parametrize("bad", ["chr1:0-2", "chr2:8-7", ":2-5"])
def test_bad_region(bad):
    with pytest.raises(ValueError):
        parse_region_string(bad)


@pytest.mark.parametrize(
    "kw", [{"fdr": -1}, {"pvalue": 1.2}, {"sampling_std": -0.1}, {"total_support": -1}]
)
def test_bad_significance(kw):
    with pytest.raises(ValueError):
        calibrate_event(
            CallerEvent("id", "G", "SE", 0.8, kw.pop("total_support", 2), "other", **kw),
            load_differential_conformal_calibrator(),
        )


def test_majiq_alignment(tmp_path):
    f = tmp_path / "a.tsv"
    f.write_text(
        "lsv_id\tE(dPSI)\tprobability_nonchanging\tdpsi_std\tnum_reads\nG\t.2;-.7\t.99;.05\t.01;.22\t5;18\n"
    )
    ev = parse_majiq(str(f))[0]
    assert ev.dpsi == -0.7 and ev.pvalue is None
    assert ev.sampling_std == 0.22 and ev.total_support == 18


def test_suppa_contrast(tmp_path):
    f = tmp_path / "s.tsv"
    f.write_text("id\tX_dPSI\tY_p-val\tY_dPSI\tX_p-val\nG\t.8\t.02\t.4\t.8\n")
    assert parse_suppa2(str(f))[0].pvalue == 0.8


def test_suppa_no_id_header_missing_last(tmp_path):
    f = tmp_path / "s.tsv"
    f.write_text("X_dPSI\tX_p-val\nG\t.8\t\nH\t.6\t.9\n")
    ev = parse_suppa2(str(f))
    assert [(x.dpsi, x.pvalue) for x in ev] == [(0.8, None), (0.6, 0.9)]
