"""Independent controls for quantitative, binary and event matching paths."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from benchmarks import prepare_public_validation_metadata as meta
from benchmarks import validation as val
from benchmarks.headtohead import head_to_head_coverage as h

ROW = dict(gene="X", chrom="chr1", exon_start="121", exon_end="150", strand="+",
           delta_psi_rtpcr="0", suppa_event_id="X;SE:chr1:100-121:150-201:+")
EV = h.SEEvent("X", "chr1", "+", 120, 150, (41,), (7,), (2,), (17,),
               160., 80., (.73,), (.09,), .64, .001, 100, 200)


def test_s10_label_only():
    assert h._target_from_row(ROW, is_positive=True).dpsi_rtpcr == 0
    assert np.isnan(h._target_from_row(ROW, is_positive=False).dpsi_rtpcr)
    with pytest.raises(ValueError):
        h._target_from_row(dict(ROW, delta_psi_rtpcr=""), is_positive=True)


def test_missing_requested_source(tmp_path):
    table = tmp_path / "yes.tsv"
    table.write_text("\t".join(ROW)+"\n" + "\t".join(ROW.values())+"\n")
    with pytest.raises(FileNotFoundError):
        h.load_targets(table, tmp_path / "absent.tsv")


def test_conflicting_structure():
    with pytest.raises(ValueError):
        h._target_from_row(dict(ROW, exon_start=166, exon_end=177), is_positive=True)
    with pytest.raises(ValueError):
        h._target_from_row(dict(ROW, strand="-"), is_positive=True)


def test_skip_boundary():
    assert EV.skip_junction == (100, 201)


def test_junction_linkage(tmp_path):
    p = tmp_path / "circ.tsv"
    p.write_text("gene\tchrom\tstrand\tinclusion_junction\texclusion_junction\tdelta_psi_rtpcr\n"
                 "X\tchr1\t+\t100-121\t100-201\t.4\n")
    target, = h.load_circadian_targets(p)
    distract = replace(EV, exon_start=140, ijc1=(900,))
    opposite = replace(EV, strand="-", ijc1=(1000,))
    assert h.match_event(target, [opposite, distract, EV]) == EV
    assert h.match_event(target, [distract, opposite]) is None


def test_event_ambiguity():
    target = h._target_from_row(ROW, is_positive=True)
    other = replace(EV, ijc1=(7,), sjc1=(41,))
    for pair in ([EV, other], [other, EV]):
        with pytest.raises(ValueError):
            h.match_event(target, pair)


def test_auroc_nonbinary():
    # Positive scores 1,3 against 1,2. Three strict/half wins sum to 2.5.
    assert h.auc([1., 3., 1., 2.], [1, 1, 0, 0]) == .625
    with pytest.raises(ValueError):
        h.auc([1., 3., 2.], [2, 1, 0])


def test_auroc_nan():
    with pytest.raises(ValueError):
        h.auc([.5, np.nan], [0, 1])


def test_auroc_reordered_labels():
    x = pd.Series([.05, .8], index=["A", "B"])
    y = pd.Series([1, 0], index=["B", "A"])
    with pytest.raises(ValueError):
        h.auc(x, y)


def test_holdout_tuple_key():
    d = pd.DataFrame({"study": ["a|b","a","d","d","d"],
                      "gene": ["c","b|c","g","h","i"]})
    assert sorted(map(len, val.folds(d, "held_gene"))) == [1]*5


def test_comparator_null_key():
    a = pd.DataFrame({"id": ["x", None], "digest": ["p", "q"]})
    with pytest.raises(ValueError):
        val.attach(a, a.assign(betas=.1, betas_lo=0., betas_hi=.2))


def test_missing_fold_group():
    d = pd.DataFrame({"study": ["TRA2","Circ","PC3E","TRA2","TRA2","TRA2"],
                      "gene": ["a","b","c","d","e",None]})
    with pytest.raises(ValueError):
        val.folds(d, "held_gene")


def test_zero_scale_no_nan():
    a = np.zeros(8)
    lo, hi = h.conformal_crossfit(a, a, a, a, alpha=.05)
    assert np.all(lo == -1) and np.all(hi == 1)


def test_mixed_panel_does_not_change_rmse(monkeypatch):
    monkeypatch.setattr(h, "parse_se_table", lambda path: [EV])
    pos = h._target_from_row(dict(ROW, delta_psi_rtpcr=".9"), is_positive=True)
    neg = h._target_from_row(ROW, is_positive=False)
    x = h.run_dataset("unused", None, None, "test", targets=[pos])
    y = h.run_dataset("unused", None, None, "test", targets=[pos, neg])
    assert y["n_negative"] == 1 and y["n_positive"] == 1
    assert x["length_norm_diagnostic"] == y["length_norm_diagnostic"]


def test_betas_interval_domain(tmp_path):
    table = tmp_path / "bad.tsv"
    row = {"key": "ev0", "dpsi_mean": .18}
    for level in h.NOMINAL_LEVELS:
        row.update({f"low_{level:.2f}": -.22, f"high_{level:.2f}": .42})
    row["low_0.95"] = .65
    pd.DataFrame([row]).to_csv(table, sep="\t", index=False)
    with pytest.raises(ValueError):
        h._load_betas_intervals(table, 1)


def test_truth_sheet_no_imputation(monkeypatch, tmp_path):
    sheets = {
        "Table S4": pd.DataFrame([["RT-PCR","X","chr1",121,150,"+",0,ROW["suppa_event_id"]]],
            columns="Source Gene chr exon_start exon_end strand deltaPSI Event_id".split()),
        "Table S10": pd.DataFrame([["RT-PCR_negative","Y","chr4",1,3]],
            columns="Source Gene_symbol Chr Exon_start Exon_end".split()),
        "Table S6": pd.DataFrame([["RT-PCR","Z","chr3","-","1-3","1-5",.2]],
            columns=["Source","Gene ID","chr","strand","InclusionJunction","ExclusionJunction","deltaPSI"])}
    monkeypatch.setattr(meta, "ROOT", tmp_path)
    monkeypatch.setattr(meta, "OUT_DIR", tmp_path)
    monkeypatch.setattr(meta, "_read_sheet", sheets.__getitem__)
    paths = meta.build_truth_tables()
    row = pd.read_csv(tmp_path/paths["gse59335_negative_tsv"], sep="\t")
    assert row.delta_psi_rtpcr.isna().all()

def test_point_metric_measured_only():
    stats = h._finalize("test", {"0.95":dict(coverage=1,width=.3,interval_score=.4)},
                       np.array([.4, .8]), np.array([True,True]), np.array([.5, np.nan]),
                       np.array([1,0]), np.ones(2))
    assert stats["rmse_point"] == pytest.approx(.1)


def test_joint_endpoint_path():
    target = h._target_from_row(ROW, is_positive=False)
    y = np.array([.5, target.dpsi_rtpcr])
    stats = h._finalize("test", {"0.95":dict(coverage=1,width=.3,interval_score=.4)},
                       np.array([.4, .8]), np.array([True,True]), y, np.array([1,0]), np.ones(2))
    assert stats["rmse_point"] == pytest.approx(.1)
    assert np.isnan(y[1])
