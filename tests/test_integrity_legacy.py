
import numpy as np
import pandas as pd
import pytest

from benchmarks.headtohead import comprehensive_benchmark as comp
from benchmarks.headtohead import head_to_head_coverage as h
from benchmarks.headtohead import multitool_compare as multi
from benchmarks.headtohead import suppa2_recalibration as sup


def test_direction_is_not_fitted():
    y = np.arange(1, 101)/200
    assert sup.recalibrate(-y,y)["mean_width"] > 1


def test_s5_structural_reconciliation(monkeypatch):
    a = "X;SE:chr1:80-100:105-140:+"
    b = "X;SE:chr1:180-200:205-240:+"
    sheet = pd.DataFrame([["SUPPA",a,-.25,.03,.12,"X"],["SUPPA",b,.09,.07,-.3,"X"],
                          ["rMATS",b,.1,.02,.12,"X"],["rMATS",a,-.4,.03,-.3,"X"]])
    monkeypatch.setattr(pd, "read_excel", lambda *args,**kwargs: sheet.copy())
    values = multi.load_s5("unused")
    assert [r["rtpcr"] for r in values["SUPPA2"]] == [-.3,.12]


def test_ambiguous_betas_id(tmp_path):
    iv, tru = tmp_path/"a.tsv",tmp_path/"b.tsv"
    header = "key\tsource_sha256\tlow_0.95\thigh_0.95\tdpsi_mean\tdpsi_std\n"
    row = "ev0\tA\t.12\t.3\t.19\t.03\n"
    tru.write_text("key\tsource_sha256\ttruth\nev0\tA\t.2\n")
    iv.write_text(header + row)
    assert comp.load_real_betas(iv, tru) == ({0: (.12,.3)}, {0: .2})
    iv.write_text(header + row + "ev0\tB\t-.7\t-.1\t-.22\t.04\n")
    with pytest.raises(ValueError, match="Duplicate"):
        comp.load_real_betas(iv, tru)


def test_same_key_replaced_counts(tmp_path):
    iv = tmp_path/"a.tsv"
    iv.write_text("key\tsource_sha256\tlow_0.95\thigh_0.95\tdpsi_mean\tdpsi_std\n"
                  "ev1\tA\t.12\t.3\t.19\t.03\nev0\tB\t-.7\t-.1\t-.22\t.04\n")
    tru = tmp_path/"b.tsv"
    tru.write_text("key\tsource_sha256\ttruth\nev0\tC\t.11\nev1\tA\t.23\n")
    with pytest.raises(ValueError, match="Different count tables"):
        comp.load_real_betas(iv, tru)
    assert [r["key"] for r in h.bound_betas(iv, ["A", "B"])] == ["ev1", "ev0"]
    with pytest.raises(ValueError, match="counts differ"):
        h.bound_betas(iv, ["A", "C"])


def test_sampling_95_reuse(monkeypatch):
    e = h.SEEvent("g","chr1","+",5,10,(6,),(2,),(3,),(17,),90,65,(.6,),(.1,),.5,.01,2,22)
    monkeypatch.setattr(h,"parse_se_table",lambda f:[e])
    calls = []
    def fake(ec, alpha, jeffreys, rng):
        if jeffreys == 0 and abs(alpha-.05)<1e-10:
            calls.append(1)
            if len(calls)>1:
                return .04,.1,-.2,.2
        return .53,.1,.43,.63
    monkeypatch.setattr(h,"beta_interval",fake)
    dataset = h.run_dataset("a",None,None,"b",targets=[h.Target("g","chr1",5,10,.56,True)])
    assert dataset["methods"]["betAS"]["coverage95"] == 1.
    assert dataset["methods"]["betAS"]["sensitivity95"] == 1.


def test_silent_interval_penalty():
    with pytest.raises(ValueError):
        h.interval_score(float("nan"),.2,.6,.05)


def test_detection_coverage_measured_denominator():
    from benchmarks.headtohead import detection_filter_sweep as sweep
    rows = [dict(truth=.2,l=.17,h=.21),dict(truth=np.nan,l=.55,h=.8)]
    assert sweep._cov(rows,"l","h") == 1


def test_duplicate_targets_prevent_leakage(tmp_path):
    p = tmp_path/"y.tsv"
    p.write_text("gene\tchrom\texon_start\texon_end\tdelta_psi_rtpcr\n"+"a\tchr1\t6\t9\t.2\n"*2)
    with pytest.raises(ValueError):
        h.load_targets(p,None)

def test_tail_mass_does_not_round_to_zero():
    from benchmarks.headtohead import detection_filter_sweep as sweep
    # Sum of both normal tail probabilities, reference evaluated at 50 decimal places.
    assert sweep._two_sided_p(.9,.1) == pytest.approx(2.2571768119076813e-19, abs=1e-32)
    assert sweep._prob_abs_ge(0.,.1,.9) == pytest.approx(2.2571768119076813e-19, abs=1e-32)


def test_unbound_comparator_rejected(tmp_path,monkeypatch):
    e = h.SEEvent("g","chr1","+",5,10,(6,),(2,),(3,),(17,),90,65,(.6,),(.1,),.5,.01,2,22)
    monkeypatch.setattr(h,"parse_se_table",lambda f:[e])
    target = h.Target("g","chr1",5,10,.56,True)
    row = {"key":"ev0","dpsi_mean":-.56}
    for lev in h.NOMINAL_LEVELS:
        row.update({f"low_{lev:.2f}":-.8,f"high_{lev:.2f}":-.32})
    p=tmp_path/"b.tsv"
    pd.DataFrame([row]).to_csv(p,sep="\t",index=False)
    with pytest.raises(ValueError):
        h.run_dataset("a",None,None,"b",targets=[target],betas_tsv=p)
