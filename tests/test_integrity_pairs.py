import numpy as np
import pandas as pd
import pytest

from benchmarks.headtohead import comprehensive_benchmark as comp


def test_paired_hits_axis():
    # 3 wins vs 1 loss. Two-sided exact tail 2 * (1 + 4) / 16.
    a=np.array([1,1,1,0,1])
    b=np.array([0,0,0,1,1])
    assert comp.mcnemar_exact(a,b)==(3,1,.625)
    with pytest.raises(ValueError):
        comp.mcnemar_exact(a[:,None],b)


def test_paired_hits_domain():
    for val in (np.nan, 2, -1):
        with pytest.raises(ValueError):
            comp.mcnemar_exact([0,1],[val,1])


def test_paired_hits_permuted_index():
    a=pd.Series([1,0,1],index=["x","y","z"])
    with pytest.raises(ValueError):
        comp.mcnemar_exact(a,a.iloc[::-1])


def test_no_single_interval_broadcast():
    with pytest.raises(ValueError):
        comp.cov_row(np.array([0.]),np.array([.2]),np.array([.11,.81]))


def test_method_flags_do_not_broadcast():
    z=np.zeros(24)
    d=dict(pts=z,trs=z,sup=z+40)
    for prefix in ["m","b","r"]:
        d[prefix+"lo"]=z-.1
        d[prefix+"hi"]=z+.1
    assert all(x.shape==(24,) and x.all() for x in comp.method_flags(d).values())
    with pytest.raises(ValueError):
        comp.method_flags(dict(d,mlo=(z-.1)[:,None]))


def simulated_main(tmp_path,monkeypatch):
    # The same symbol in three studies does not imply independent events.
    work=tmp_path/"work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(comp,"_HERE",str(tmp_path/"benchmarks/headtohead"))
    for name in ("measured_targets","load_circadian_targets","load_targets"):
        monkeypatch.setattr(comp.H,name,lambda *a: [],raising=False)
    monkeypatch.setattr(comp,"load_circ_incl",lambda *a: [])
    z=np.zeros(25)
    d=dict(pts=z,trs=z,sup=z+40,gene=np.repeat(["X"],25))
    for prefix in ["m","b","r"]:
        d[prefix+"lo"]=z-.1
        d[prefix+"hi"]=z+.1
    monkeypatch.setattr(comp,"run_dataset",lambda cfg:dict(name=cfg['name'],common=d,full=d,
        n_common=25,n_full=25,n_majiq=25,corr=.3))
    dest=tmp_path/"benchmarks/results/headtohead_coverage.json"
    dest.parent.mkdir(parents=True)
    dest.write_text("original")
    return work,dest

def test_benchmark_does_not_change_cwd(tmp_path,monkeypatch):
    from pathlib import Path
    work,_=simulated_main(tmp_path,monkeypatch)
    comp.main()
    assert Path.cwd()==work

def test_no_independence_from_event_gene_ratio(tmp_path,monkeypatch,capsys):
    simulated_main(tmp_path,monkeypatch)
    comp.main()
    text=capsys.readouterr().out
    assert "pseudoreplication negligible" not in text
    assert "shared samples" in text

def test_comparison_json_disk_error(tmp_path,monkeypatch):
    _,dest=simulated_main(tmp_path,monkeypatch)
    def fail(obj,f,**kw):
        f.write("{")
        raise OSError("injected write")
    monkeypatch.setattr(comp.json,"dump",fail)
    with pytest.raises(OSError,match="injected write"):
        comp.main()
    assert dest.read_text()=="original"
