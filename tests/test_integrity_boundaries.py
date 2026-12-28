"""Adversarial checks. Expectations are based on direct arithmetic or exact IDs."""
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from braid import atomic
from braid.dashboard import data_loader as dashboard
from braid.target import calibration_metrics as metrics
from braid.target import conformal as c


def test_score_rank_boundary():
    # ceil(25 * 0.28) = 7; binary multiplication rounds up to 7.000000000000001.
    assert c.conformal_quantile(np.arange(1, 25), .72) == 7
    assert c.conformal_quantile(np.arange(1, 25), np.nextafter(.72, 0)) == 8


def test_no_outer_product():
    lo, hi, y = [0, .8], [.2, 1], np.array([.1, .91])
    assert metrics.empirical_coverage(lo, hi, y) == 1
    with pytest.raises(ValueError):
        metrics.empirical_coverage(lo, hi, y[:, None])
    for cls in (c.ConformalIntervals, c.MondrianConformalIntervals):
        obj = cls(low=np.array(lo), high=np.array(hi), alpha=.05,
                  **({"q": .1} if cls is c.ConformalIntervals else {}))
        with pytest.raises(ValueError):
            obj.coverage(y[:, None])


def test_interval_score_missing_truth():
    # One miss by 0.2 contributes 40*0.2; exact hit on the other boundary.
    assert metrics.interval_score([.2, .1], [.4, .3], [.6, .1]) == pytest.approx(4.2)
    with pytest.raises(ValueError):
        metrics.interval_score([.2, .1], [.4, .3], [.6, np.nan])


def test_width_reversed():
    with pytest.raises(ValueError):
        metrics.mean_width([.1, .85], [.9, .25])


def test_misaligned_calibration_series():
    x = pd.Series([.1, .9], index=["01", "1"])
    y = pd.Series([.2, .61], index=x.index)
    np.testing.assert_allclose(c.nonconformity_scores(x, y, [1, 2]), [.1, .145])
    with pytest.raises(ValueError):
        c.nonconformity_scores(x, y.iloc[::-1], [1, 2])
    with pytest.raises(ValueError):
        metrics.sharpness_report(x-.05, x+.05, x, y.iloc[::-1])


def test_infinite_calibration_scale():
    with pytest.raises(ValueError):
        c.nonconformity_scores([.2], [.95], [np.inf])


def test_strict_unknown_bin():
    obj = c.mondrian_conformal_intervals([.3]*24, [.35]*24, [1]*24, ["A"]*24,
                                         [.7], [1], ["new"], fallback_to_global=False)
    assert (obj.low.item(), obj.high.item()) == (0., 1.)


def test_strict_fitted_bin_roundtrip(tmp_path):
    cal = c.fit_conformal_calibrator([.3]*24, [.35]*24, [1]*24, [5]+[300]*23,
                                     fallback_to_global=False)
    path = tmp_path / "cal.json"
    cal.to_json(path)
    for model in (cal, c.ConformalCalibrator.from_json(path)):
        assert model.interval(.6, 1, 5) == (0., 1.)
        assert model.interval(.6, 1, 60) == (0., 1.)
        assert model.interval(.6, 1, 300) == pytest.approx((.55, .65))


def test_invalid_clip_even_if_empty():
    with pytest.raises(ValueError):
        c.split_conformal_intervals([], [], [], [], [], clip=(1., 0.))


def test_identifier_roundtrip(tmp_path):
    path = tmp_path / "x.tsv"
    path.write_text("gene_id\tevent_id\tpsi\tevent_type\n001\t01\t0\tSE\n"
                    "1\t1\tNA\tSE\nNA\t02\t0.1\tSE\n", encoding="utf8")
    t = dashboard.load_events(path)
    assert t.gene_id.tolist() == ["001", "1", "NA"]
    assert t.event_id.tolist() == ["01", "1", "02"]
    assert t.psi[0] == 0 and np.isnan(t.psi[1])


def test_identifier_escapes(tmp_path):
    from braid.output_safety import csv_safe
    ids = ["'ABC", "+1", "@α", " a ", "É", "E\u0301", "a", "A"]
    p = tmp_path / "t.tsv"
    p.write_text("gene_id\tpsi\tevent_type\n" + "".join(
        f"{csv_safe(i)}\t0.4\tSE\n" for i in ids), encoding="utf8")
    assert dashboard.load_events(p).gene_id.tolist() == ids


def test_duplicate_dashboard_header(tmp_path):
    p = tmp_path / "t.tsv"
    p.write_text("gene_id\tpsi\tevent_type\tpsi\ng\t.1\tSE\t.9\n")
    with pytest.raises(ValueError):
        dashboard.load_events(p)


def test_corrupt_dashboard_value(tmp_path):
    p = tmp_path / "t.tsv"
    for val in ("O.25", "inf", "1.02", "-.3"):
        p.write_text(f"gene_id\tpsi\tevent_type\ng\t{val}\tSE\n")
        with pytest.raises(ValueError):
            dashboard.load_events(p)


def test_gtf_mixed_locus(tmp_path):
    p = tmp_path / "g.gtf"
    p.write_text("".join(f'{chrom}\ts\texon\t10\t17\t.\t+\t.\tgene_id "g"; transcript_id "t";\n'
                         for chrom in ("chr1", "chr2")))
    with pytest.raises(ValueError):
        dashboard.load_gtf_transcripts(p)


def test_same_path_replacement(tmp_path, monkeypatch):
    from braid.dashboard import app
    ev, gt = tmp_path / "events", tmp_path / "gtf"
    gt.write_text("")
    seen = []
    class Done(Exception):
        pass
    def title(*args):
        raise Done
    def cache_data(func):
        def inner(*args):
            key = (func.__name__, args)
            if key not in cached:
                cached[key] = func(*args)
            return cached[key]
        return inner
    cached = {}
    read = dashboard.load_events
    def track(path):
        t = read(path)
        seen.append(t.psi.item())
        return t
    monkeypatch.setattr(app, "parse_dashboard_args", lambda: SimpleNamespace(events_tsv=str(ev), gtf=str(gt)))
    monkeypatch.setattr(dashboard, "load_events", track)
    monkeypatch.setitem(sys.modules, "streamlit", SimpleNamespace(
        cache_data=cache_data, set_page_config=lambda **kwargs: None, sidebar=SimpleNamespace(title=title)))
    for y in (".1", ".9"):
        ev.write_text(f"gene_id\tpsi\tevent_type\nG\t{y}\tSE\n")
        os.utime(ev, (1700000000, 1700000000))
        with pytest.raises(Done):
            app.main()
    assert seen == [.1, .9]


def test_primary_error_survives_cleanup(tmp_path, monkeypatch):
    target = tmp_path / "table.tsv"
    target.write_text("original")
    def reject(*args, **kwargs):
        raise PermissionError("cleanup")
    with monkeypatch.context() as ctx:
        ctx.setattr(Path, "unlink", reject)
        with pytest.raises(RuntimeError, match="original error") as exc:
            with atomic.atomic_open(target) as f:
                f.write("partial")
                raise RuntimeError("original error")
    assert target.read_text() == "original"
    assert "cleanup" in str(getattr(exc.value, "__notes__", ""))


def test_stage_forbids_absolute_backup(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    target = root / "old.tsv"
    target.write_text("keep")
    with pytest.raises(ValueError):
        with atomic.stage_files(root, remove=[target]):
            pass
    assert target.read_text() == "keep"
