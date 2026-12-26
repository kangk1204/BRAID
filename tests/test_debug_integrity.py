"""Adversarial and oracle checks for strict input parsing, group direction and output precision."""

import argparse
import csv

import pytest

from braid.commands.differential import add_differential_subparser, run_differential
from braid.target.conformal import load_differential_conformal_calibrator
from braid.target.rmats_bootstrap import parse_rmats_output

HEADER = "ID GeneID geneSymbol chr strand exonStart_0base exonEnd upstreamES upstreamEE downstreamES downstreamEE ID IJC_SAMPLE_1 SJC_SAMPLE_1 IJC_SAMPLE_2 SJC_SAMPLE_2 IncFormLen SkipFormLen PValue FDR IncLevel1 IncLevel2 IncLevelDifference".split()
ROW = "7 ENSG1 A chr8 + 17 23 1 10 25 41 7 55,49 2,4 3,4 36,50 200 100 1e-15 0.04999996 0.932,0.860 0.04,0.038 0.857".split()


def table(folder, row=None, header=None):
    p = folder / "SE.MATS.JC.txt"
    p.write_text("\t".join(header or HEADER) + "\n" + "\t".join(row or ROW) + "\n")
    return p


def run(folder, *extra, out=None):
    dest = out or folder / "out.tsv"
    parser = argparse.ArgumentParser()
    add_differential_subparser(parser.add_subparsers())
    args = parser.parse_args(
        [
            "differential",
            "--rmats-dir",
            str(folder),
            "--output",
            str(dest),
            "--seed",
            "123",
            "--replicates",
            "103",
            *extra,
        ]
    )
    run_differential(args)
    with dest.open() as f:
        return next(csv.DictReader(f, delimiter="\t"))


@pytest.mark.parametrize(
    "col,bad",
    [
        (13, "2"),
        (13, ""),
        (13, "2,4,"),
        (16, "NA"),
        (17, "0"),
        (19, "-0.1"),
        (19, "garbage"),
        (20, "2.5"),
        (22, "2.0"),
        (6, "15"),
        (4, "?"),
        (11, "8"),
    ],
)
def test_strict_input(tmp_path, col, bad):
    row = ROW.copy()
    row[col] = bad
    table(tmp_path, row)
    with pytest.raises(ValueError):
        parse_rmats_output(str(tmp_path), strict=True)


def test_extra_col_and_duplicate(tmp_path):
    path = table(tmp_path, [*ROW, "XX"])
    with pytest.raises(ValueError):
        parse_rmats_output(str(tmp_path), strict=True)
    table(tmp_path, [*ROW, "0"], [*HEADER, "FDR"])
    with pytest.raises(ValueError):
        parse_rmats_output(str(tmp_path), strict=True)
    table(tmp_path)
    with path.open("a") as f:
        f.write("\t".join(ROW) + "\n")
    with pytest.raises(ValueError):
        parse_rmats_output(str(tmp_path), strict=True)


def test_tsv_threshold_round_trip(tmp_path):
    table(tmp_path)
    r = run(tmp_path)
    assert r["caller_significant"] == "yes" and float(r["rmats_fdr"]) == float(ROW[19])


@pytest.mark.parametrize("model", ["sum", "rep", "auto"])
def test_swap_draw_invariance(tmp_path, model):
    table(tmp_path)
    a = run(tmp_path, "--differential-model", model)
    b = run(tmp_path, "--differential-model", model, "--swap-groups")
    for x, y in [
        ("dpsi", "dpsi"),
        ("ci_low", "ci_high"),
        ("ci_high", "ci_low"),
        ("rmats_dpsi", "rmats_dpsi"),
    ]:
        assert float(a[x]) == pytest.approx(-float(b[y]), abs=1e-14)
    for x, y in [
        ("ctrl_psi", "treat_psi"),
        ("ctrl_support", "treat_support"),
        ("tier", "tier"),
        ("prob_large_effect", "prob_large_effect"),
    ]:
        assert a[x] == b[y]


@pytest.mark.parametrize(
    "option,x", [("--effect-cutoff", "nan"), ("--effect-cutoff", "inf"), ("--confidence", "0.99")]
)
def test_invalid_settings(tmp_path, option, x):
    table(tmp_path)
    with pytest.raises(ValueError):
        run(tmp_path, option, x)


def test_input_alias(tmp_path):
    p = table(tmp_path)
    before = p.read_bytes()
    with pytest.raises(ValueError):
        run(tmp_path, out=p)
    assert p.read_bytes() == before


def test_calibration_cache_isolation():
    a = load_differential_conformal_calibrator()
    original = dict(a.q_by_bin)
    try:
        a.q_by_bin.clear()
        assert load_differential_conformal_calibrator().q_by_bin == original
    finally:
        a.q_by_bin.update(original)
