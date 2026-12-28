"""Check that an unrelated, better covered MAJIQ row does not win by depth."""
from benchmarks.headtohead import comprehensive_benchmark as comp
from benchmarks.headtohead import head_to_head_coverage as h
import pytest

target=h.Target("Gene","chr1",121,150,.35,True,has_structure=True,sup_up=100,
                sup_cs=121,sup_ce=150,sup_down=212,sup_strand="+")
valid=dict(seqid="chr1",strand="+",is_intron="False",other_exon_start=121,other_exon_end=150,
           start=100,end=121,KD_raw_psi_mean=.6,CTRL_raw_psi_mean=.2,KD_raw_coverage=1,
           CTRL_raw_coverage=10,dpsi_std=.04)

def choose(rows):
    return comp.majiq_interval(target,None,"exon",rows,"KD","CTRL")

def test_wrong_strand():
    wrong=dict(valid,strand="-",KD_raw_psi_mean=.1,KD_raw_coverage=5000)
    assert choose([wrong,valid])[0] == pytest.approx(.4)

def test_retained_intron_is_not_cassette_inclusion():
    wrong=dict(valid,is_intron="True",KD_raw_psi_mean=.1,KD_raw_coverage=5000)
    assert choose([wrong,valid])[0] == pytest.approx(.4)

def test_wrong_flank():
    wrong=dict(valid,start=30,KD_raw_psi_mean=.1,KD_raw_coverage=5000)
    assert choose([wrong,valid])[0] == pytest.approx(.4)
    assert choose([wrong]) is None

def test_majiq_ambiguous_record():
    wrong=dict(valid,KD_raw_psi_mean=.1)
    with pytest.raises(ValueError):
        choose([valid,wrong])


def test_support_within_declared_tolerance():
    offset = dict(valid,start=103,KD_raw_psi_mean=.9,KD_raw_coverage=50)
    assert choose([valid,offset])[0] == pytest.approx(.7)


def test_file_order_tie_after_shuffle(tmp_path):
    import csv
    p = tmp_path/"majiq.tsv"
    first=dict(valid, event_type="t", ref_exon_start=50,ref_exon_end=100)
    second=dict(valid,event_type="s",ref_exon_start=121,ref_exon_end=150,KD_raw_psi_mean=.91)
    with p.open("w",newline="") as fp:
        w=csv.DictWriter(fp,delimiter="\t",fieldnames=first)
        w.writeheader()
        w.writerows([first,second])
    loaded = comp.load_majiq(p)
    assert choose(loaded[::-1])[0] == pytest.approx(.4)

def test_mouse_junction_annotation_tolerance():
    t=h.Target("g","chr1",0,0,.35,True,strand="+",inclusion=(91,121))
    ev=h.SEEvent("g","chr1","+",120,150,(6,),(2,),(3,),(17,),90,65,(.6,),(.1,),.5,.01,100,211)
    x=comp.majiq_interval(t,t.inclusion,"junction",[valid],"KD","CTRL",event=ev)
    assert x[0]==pytest.approx(.4)
