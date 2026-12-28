"""Use the actual R reader with an independent asymmetric count table."""
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from benchmarks.headtohead import export_for_betas as export

ROOT=Path(__file__).resolve().parents[1]
R=shutil.which("Rscript")

def run_r(path, change):
    source=path/"c.tsv"
    labels=path/"y.tsv"
    result=path/"r.tsv"
    lookup=path/"lookup.tsv"
    lookup.write_text("cov\tmaxIncr\n"+"".join(f"{i}\t0.01\n" for i in range(1,101)))
    rows=[("ctrl",0,42,17),("ctrl",1,21,3),("treat",0,5,16),("treat",1,7,25)]
    expected="|".join(f"{arm}:{rep}:{inc:.4f}:{exc:.4f}" for arm,rep,inc,exc in rows)
    labels.write_text("key\ttruth\tis_positive\tsupport\tsource_sha256\treplicate_values\n"
                      f"ev0\t0.61\t1\t136\tX\t{expected}\n")
    if change=="replace": rows[1]=("ctrl",1,11,3)
    if change=="missing": rows.pop()
    source.write_text("key\tgroup\trep\tinc\texc\tsource_sha256\n"+
        "".join(f"ev0\t{a}\t{b}\t{c}\t{d}\tX\n" for a,b,c,d in rows[::-1]))
    result.write_text("prior")
    p=subprocess.run([R,"--vanilla",str(ROOT/"benchmarks/headtohead/run_betas.R"),
                str(source),str(labels),str(result),"500",str(lookup)],
                capture_output=True, text=True, timeout=30)
    return p,result

@pytest.mark.skipif(not R, reason="Rscript required for comparator")
def test_count_value_change_detected(tmp_path):
    clean,path=run_r(tmp_path,"none")
    assert clean.returncode==0,clean.stderr
    with path.open() as f:
        assert float(next(csv.DictReader(f,delimiter="\t"))["dpsi_mean"])>.5
    bad,path=run_r(tmp_path,"replace")
    assert bad.returncode!=0 and "payload" in bad.stderr and path.read_text()=="prior"

@pytest.mark.skipif(not R, reason="Rscript required for comparator")
def test_replicate_removal_detected(tmp_path):
    clean,_=run_r(tmp_path,"none")
    assert clean.returncode==0,clean.stderr
    bad,path=run_r(tmp_path,"missing")
    assert bad.returncode!=0 and "payload" in bad.stderr and path.read_text()=="prior"


def config(tmp_path,monkeypatch):
    t=tmp_path/"y.tsv"
    c=tmp_path/"c.tsv"
    t.write_text("prior_y")
    c.write_text("prior_c")
    monkeypatch.setattr(sys,"argv",["export","--rmats-se","source","--validated","input",
                              "--out-counts",str(c),"--out-truth",str(t)])
    return c,t

def test_export_conflict_precedes_input(tmp_path,monkeypatch):
    c,t=config(tmp_path,monkeypatch)
    sys.argv[-1]=str(c)
    monkeypatch.setattr(export,"parse_se_table",lambda p: pytest.fail("should not read"))
    with pytest.raises(ValueError):
        export.main()
    assert c.read_text()=="prior_c"

def test_export_failure_preserves_pair(tmp_path,monkeypatch):
    from types import SimpleNamespace
    c,t=config(tmp_path,monkeypatch)
    e=SimpleNamespace(chrom="chr1",strand="+",upstream_ee=100,exon_start=131,exon_end=172,
           downstream_es=208,ijc1=(3,),sjc1=(5,),ijc2=(7,),sjc2=(11,),inc_form_len=120,skip_form_len=80)
    monkeypatch.setattr(export,"parse_se_table",lambda p:[e])
    monkeypatch.setattr(export,"load_targets",lambda *a:[SimpleNamespace(dpsi_rtpcr=.14,is_positive=True)])
    monkeypatch.setattr(export,"match_event",lambda *a:e)
    original=csv.writer
    def fail(f,*args,**kw):
        if Path(f.name).name==t.name:raise OSError("disk full")
        return original(f,*args,**kw)
    monkeypatch.setattr(csv,"writer",fail)
    with pytest.raises(OSError,match="disk full"):
        export.main()
    assert (c.read_text(),t.read_text())==("prior_c","prior_y")
