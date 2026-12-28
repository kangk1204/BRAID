"""Public API paths including validation when there are no matched events."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from braid.commands.psi import _bootstrap_per_replicate, _combine_replicate_results
from braid.scoring.filter import TranscriptFilter
from braid.target import psi_bootstrap as p
from braid.target import rmats_bootstrap as rm
from braid.target.conformal import ConformalCalibrator


def test_scale_units_checked_before_sampling():
    cal = ConformalCalibrator(.05,.32,{},scale_kind="absolute_dpsi")
    with pytest.raises(ValueError):
        p.bootstrap_psi(4,17,seed=1,conformal_calibrator=cal)


def test_nominal_level_not_ignored():
    cal = ConformalCalibrator(.10,1.,{})
    with pytest.raises(ValueError):
        p.bootstrap_psi(4,17,seed=1,confidence_level=.95,conformal_calibrator=cal)
    assert p.bootstrap_psi(4,17,seed=1,confidence_level=.90,conformal_calibrator=cal)[0] == 4/21


def test_calibration_scale_finite():
    with pytest.raises(ValueError):
        p.effective_count_scale(19,3,base_scale=np.nan)
    with pytest.raises(ValueError):
        p.sample_psi_posterior(0,0,base_scale=-1)


def test_schedule_base_propagates():
    x = p.effective_count_scale_metadata(400,100,event_type="A5SS",
                                         calibration_schedule={"base_scale":.025})
    expected = p.native_count_scale_schedule(event_type="A5SS",base_scale=.025)["250+"]
    assert x["base_scale"] == .025
    assert x["effective_scale"] == pytest.approx(expected["effective_scale"])


def test_reject_unknown_schedule():
    with pytest.raises(ValueError):
        p.bootstrap_psi(5,2,schedule_mode="naitve",seed=1)


def test_invalid_schedule_bin():
    with pytest.raises(ValueError):
        p.bootstrap_psi(900,30,event_type="A3SS",seed=1,
                        calibration_schedule={"scale_by_bin":{"0250+":0.1}})


def test_empty_rmats_sample():
    assert rm.add_bootstrap_ci([],use_conformal=False)==[]
    with pytest.raises(ValueError):
        rm.add_bootstrap_ci([],use_conformal=False,sample="sample_3")


def test_empty_rmats_parameters():
    with pytest.raises(ValueError):
        rm.add_bootstrap_ci([],n_replicates=0,use_conformal=False)
    with pytest.raises(ValueError):
        rm.add_bootstrap_ci([],confidence_level=1.,use_conformal=False)


def test_negative_replicate():
    with pytest.raises(ValueError):
        _bootstrap_per_replicate([], -1)


def test_combine_empty_validation():
    with pytest.raises(ValueError):
        _combine_replicate_results([],0.0)


def test_combine_invalid_member():
    ok = p.PSIResult("01","SE","gene","chrX",.21,.11,.3,.11,4,13)
    for bad in [replace(ok, psi=np.nan),replace(ok, ci_low=.5),replace(ok,inclusion_count=-2)]:
        with pytest.raises(ValueError):
            _combine_replicate_results([[ok],[bad]],.95)


def test_no_bam_before_validation(monkeypatch):
    opened=[]
    def fake(**kw):
        opened.append(kw)
        return {},[]
    monkeypatch.setattr(p,"_extract_region_evidence",fake)
    with pytest.raises(ValueError):
        p.compute_psi_from_junctions("ignored","chr1",1,100,n_replicates=0)
    assert opened==[]


def test_filter_missing_prediction():
    f=SimpleNamespace(mean_coverage=45, min_junction_support=3)
    tx=SimpleNamespace(exon_coords=[(10,350)],weight=1)
    with pytest.raises(ValueError):
        TranscriptFilter().filter_transcripts([tx], [np.nan], [f])


def test_singular_score_shape():
    with pytest.raises(ValueError):
        TranscriptFilter().filter_transcripts([], .5, [])


def test_one_draw_not_confident():
    with pytest.raises(ValueError):
        p.bootstrap_psi(7, 4, n_replicates=1, seed=12)


def test_seeded_event_order_independent(tmp_path):
    import csv
    from braid.commands.differential import run_differential
    import runpy
    from pathlib import Path
    helper = runpy.run_path(str(Path(__file__).with_name("test_differential.py")))
    header = helper["_HEADER"]
    row = helper["_row"]
    part = tmp_path/"rmats"
    part.mkdir()
    rows = [row(1, "X", 1000, 91, 12, 33, 44, .02, .4),
            row(2, "Y", 4000, 22, 76, 92, 24, .05,-.52)]
    def run(events):
        with open(part/"SE.MATS.JC.txt","w",newline="") as fh:
            writer=csv.writer(fh, delimiter="\t")
            writer.writerows([header,*events])
        opt=helper["_args"](part,tmp_path/"out.tsv",replicates=75)
        opt.seed_mode="event"
        run_differential(opt)
        with open(opt.output) as fh:
            return {r["gene"]:r for r in csv.DictReader(fh,delimiter="\t")}
    original=run(rows)
    assert len(original)==2
    assert run(rows[::-1])==original
    assert run(rows[1:])["Y"]==original["Y"]


def test_insufficient_draws_precede_file_access(tmp_path):
    from argparse import Namespace
    import runpy
    from pathlib import Path
    from braid.commands.differential import run_differential
    helper = runpy.run_path(str(Path(__file__).with_name("test_differential.py")))
    out = tmp_path/"results.tsv"
    helper["_write_se_table"](tmp_path/"rmats")
    with pytest.raises(ValueError,match="replicates"):
        run_differential(helper["_args"](tmp_path/"rmats",out,replicates=1))
    assert not out.exists()
    with pytest.raises(ValueError,match="replicates"):
        run_differential(Namespace(verbose=False,replicates=1))
