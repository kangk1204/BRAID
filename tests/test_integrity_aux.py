"""SG-NEx stage contracts on controlled contrasts and read failures."""
import json
from types import SimpleNamespace

import pytest

from benchmarks import sgnex_dpsi_validation as sg


def surface(tmp_path, monkeypatch):
    f, dest = tmp_path/"surface.json", tmp_path/"eval.json"
    monkeypatch.setattr(sg,"SURFACE",f)
    monkeypatch.setattr(sg,"EVAL",dest)
    events = [{"event_type":t, "event_id":f"{t}:{j}", "support":70,
               "lr_dpsi":-(j+1)/100, "braid_dpsi":(j+1)/100}
              for t in ["A3SS","A5SS","SE"] for j in range(30)]
    data = {"by_type":{"A3SS":30, "A5SS":30, "SE":30}, "n":90, "events":events,
            "cond_ctrl":"HepG2", "cond_treat":"K562"}
    f.write_text(json.dumps(data))
    return f,dest,data


def test_no_target_sign_fit(tmp_path,monkeypatch):
    surface(tmp_path,monkeypatch)
    result = sg.stage_analyze()
    assert result["median_abs_residual"] == pytest.approx(.31)


def test_stale_contrast(tmp_path,monkeypatch):
    f,dest,data = surface(tmp_path,monkeypatch)
    data.update(cond_ctrl="K562",cond_treat="HepG2")
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        sg.stage_analyze()
    assert not dest.exists()


def test_duplicate_surface(tmp_path,monkeypatch):
    f,dest,data = surface(tmp_path,monkeypatch)
    data["events"][1]["event_id"] = data["events"][0]["event_id"]
    f.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        sg.stage_analyze()
    assert not dest.exists()


def test_partial_replicates():
    row = dict(IJC_SAMPLE_1="8,2",SJC_SAMPLE_1="1,3",IJC_SAMPLE_2="4,2",
               SJC_SAMPLE_2="10,1",IncFormLen=160,SkipFormLen=80)
    assert sg.jeffreys_dpsi(row) == pytest.approx((10.5/19-6.5/29,31))
    for bad in ("NA,2", "-6,2", "1", "3.5,1","1,,2"):
        with pytest.raises(ValueError):
            sg.jeffreys_dpsi(dict(row,IJC_SAMPLE_1=bad))


def test_bad_effective_length():
    row = dict(IJC_SAMPLE_1="8",SJC_SAMPLE_1="1",IJC_SAMPLE_2="4",SJC_SAMPLE_2="10",
               IncFormLen=160,SkipFormLen=0)
    with pytest.raises(ValueError):
        sg.jeffreys_dpsi(row)


def test_bam_fetch_not_zero():
    def broken(*a):
        raise ValueError("unindexed")
    bam = SimpleNamespace(references=["1"],fetch=broken)
    with pytest.raises(ValueError,match="unindexed"):
        sg.count_psi([bam],"chr1",(1,50),[(10,17)],(10,35))


def test_incomplete_surfacing_no_publication(tmp_path,monkeypatch):
    out = tmp_path/"surface.json"
    out.write_text("original")
    monkeypatch.setattr(sg,"SURFACE",out)
    monkeypatch.setattr(sg,"stage_lrpsi",lambda:{})
    with pytest.raises(ValueError):
        sg.stage_surface()
    assert out.read_text()=="original"


def test_event_id_tracks_both_flanks(tmp_path,monkeypatch):
    import csv
    monkeypatch.setattr(sg,"RMATS_OUT",tmp_path)
    monkeypatch.setattr(sg,"_bams",lambda kind,c:[c])
    class Reader:
        def __init__(self,*a):pass
        def close(self):pass
    monkeypatch.setattr(sg.pysam,"AlignmentFile",Reader)
    monkeypatch.setattr(sg,"count_psi",lambda *a:(12,3))
    row = dict(chr="chr2",strand="+",geneSymbol="Z",exonStart_0base=170,exonEnd=211,
               upstreamEE=82,downstreamES=320,IJC_SAMPLE_1=8,SJC_SAMPLE_1=1,
               IJC_SAMPLE_2=4,SJC_SAMPLE_2=10,IncFormLen=160,SkipFormLen=80,
               IncLevelDifference=.35)
    with open(tmp_path/"SE.MATS.JC.txt","w") as f:
        writer = csv.DictWriter(f,fieldnames=row,delimiter="\t")
        writer.writeheader()
        writer.writerows([row,dict(row,upstreamEE=120)])
    events = sg.stage_lrpsi()["SE"]
    assert len({e["event_id"] for e in events}) == 2
