import json
import pandas as pd
import pytest


def fixture(tmp_path, monkeypatch):
    from benchmarks.scripts import make_f2_benchmark as fig
    p=tmp_path/'stats.json'
    monkeypatch.setattr(fig,"_HEADTOHEAD_JSON",p)
    data=dict(pooled_common=dict(n=10,methods={"betAS":dict(coverage=.7,width=.6,iscore=.74,wilson95=[.4,.9])}))
    local=pd.DataFrame([dict(dataset="Pooled",method="betAS",n=10,covered=7,coverage=.7,
                       mean_width=.6,interval_score=.74,wilson_low=.4,wilson_high=.9)])
    p.write_text(json.dumps(data))
    pd.testing.assert_frame_equal(fig._reconcile_with_canonical(local),local)
    return fig,p,data,local


def test_wrong_denominator(tmp_path,monkeypatch):
    fig,p,data,local=fixture(tmp_path,monkeypatch)
    data["pooled_common"]["n"]=20
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        fig._reconcile_with_canonical(local)


def test_same_denominator_stale_score(tmp_path,monkeypatch):
    fig,p,data,local=fixture(tmp_path,monkeypatch)
    data["pooled_common"]["methods"]["betAS"]["iscore"]=.75
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        fig._reconcile_with_canonical(local)


def test_missing_canonical_method(tmp_path,monkeypatch):
    fig,p,data,local=fixture(tmp_path,monkeypatch)
    data["pooled_common"]["methods"]={}
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        fig._reconcile_with_canonical(local)


def test_foreign_workbook(tmp_path,monkeypatch):
    from benchmarks.scripts import make_manuscript_tables as tables
    p=tmp_path/"wrong.xlsx"
    r=dict(dataset="Pooled",method="betAS",n=10,covered=7,coverage=.7,
           mean_width=.6,interval_score=.74,wilson_low=.4,wilson_high=.9)
    pd.DataFrame([r]).to_excel(p,index=False,sheet_name="panel_BC_pooled")
    monkeypatch.setattr(tables,"ROOT",tmp_path)
    monkeypatch.setattr(tables,"F2_SOURCE",p)
    with pytest.raises(ValueError):
        tables.build_table_1()


def test_welch_clipped_like_plot(monkeypatch):
    from benchmarks.headtohead import comprehensive_benchmark as c
    h=c.H
    e=h.SEEvent("g","chr1","+",120,150,(6,5,4),(2,7,11),(3,5,7),(17,5,19),
                90,65,(0.,1.,1.),(0.,0.,0.),.23,.01,100,211)
    t=h.Target("g","chr1",121,150,.56,True)
    monkeypatch.setattr(h,"parse_se_table",lambda p:[e])
    monkeypatch.setattr(h,"match_event",lambda *a:e)
    monkeypatch.setattr(c,"load_majiq",lambda p:[])
    monkeypatch.setattr(c,"load_real_betas",lambda *a:({0:(.2,.7)},{0:.56}))
    data=c.run_dataset(dict(targets=[t],rmats_se="x",majiq_tsv="y",betas_iv="z",betas_truth="b",
          swap=False,majiq_groups=["KD","CTRL"],kind="exon",name="small"))
    assert data["full"]["rhi"][0]==1.
    assert data["full"]["rlo"][0]==pytest.approx(2/3-4.302652729696142/3)


def test_draws_precede_common_subset(monkeypatch):
    from benchmarks.scripts import make_f2_benchmark as fig
    f,h=fig.MF,fig.MF.H
    e=h.SEEvent("g","chr1","+",120,150,(6,),(2,),(3,),(17,),90,65,(.6,),(.1,),.23,.01,100,211)
    t=h.Target("g","chr1",121,150,.56,True)
    monkeypatch.setattr(h,"parse_se_table",lambda p:[e])
    monkeypatch.setattr(h,"match_event",lambda *a:e)
    monkeypatch.setattr(f.C,"load_majiq",lambda p:[])
    monkeypatch.setattr(h,"expected_digests",lambda *a:["A","B"],raising=False)
    record={k+f"_{lv:.2f}":v for lv in f.LEVELS for k,v in [("low",.2),("high",.7)]}
    monkeypatch.setattr(h,"bound_betas",lambda *a:[dict(record,truth=.56)]*2,raising=False)
    monkeypatch.setattr(f,"load_betas_alllevels",lambda *a:{0:{},1:{}},raising=False)
    monkeypatch.setattr(f,"betas_truth",lambda *a:{0:.56,1:.56},raising=False)
    selected=iter([None,(.1,.2)])
    monkeypatch.setattr(f,"majiq_center_std",lambda *a,**kw:next(selected))
    stream=iter([.13,.61])
    monkeypatch.setattr(h,"beta_interval",lambda *a:(next(stream),.2,.0,.9))
    rows=f.build(dict(targets=[t,t],rmats_se="x",majiq_tsv="y",betas_iv="z",betas_truth="b",
           swap=False,majiq_groups=["KD","CTRL"],kind="exon",short="test"))
    assert [r["point"] for r in rows]==[.61]
