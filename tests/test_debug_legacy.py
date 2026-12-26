"""Historical benchmark drivers must not publish stale or cross-run results."""

import gzip
import json
import os
from pathlib import Path

import pytest

from benchmarks import regenerate_pacbio_validation as driver


def test_star_missing_output(tmp_path, monkeypatch):
    parent = tmp_path / "bam"
    parent.mkdir()
    old = parent / f"{driver.SRR}.sorted.bam"
    old.write_bytes(b"previous")
    monkeypatch.setattr(driver, "_run", lambda *a, **kw: None)
    with pytest.raises((OSError, ValueError)):
        driver.step_align(tmp_path, tmp_path, Path("reference"), "STAR", 1, dry_run=False)
    assert old.read_bytes() == b"previous"


def test_prefix(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "_run", lambda args, **kw: calls.append(args))
    driver.step_align(tmp_path, tmp_path, Path("genome.v38"), "hisat2", 1, dry_run=True)
    assert calls[0][calls[0].index("-x") + 1] == "genome.v38"


def test_child_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAID_PACBIO_BAM", "parent")
    data = tmp_path / "data.gtf.gz"
    data.write_bytes(gzip.compress(b"new"))
    data.with_suffix("").write_bytes(b"stale")
    calls = []

    def run(args, **kw):
        calls.append(kw)
        out = Path(args[args.index("--output") + 1])
        out.write_text(
            '{"pacbio_psi":{"per_event":[{"gene":"G","event_id":"e","psi_hat":0.5,"lr_psi":0.4,"support":42,"ci_low":0.2,"ci_high":0.9}]}}'
        )

    monkeypatch.setattr(driver, "_run", run)
    driver.step_validate(tmp_path, Path("x"), data, Path("a"), dry_run=False)
    assert os.environ["BRAID_PACBIO_BAM"] == "parent"
    assert calls[-1]["env"]["BRAID_PACBIO_BAM"] == "x"
    assert data.with_suffix("").read_bytes() == b"new"


@pytest.mark.parametrize("bad", ["missing", "empty", "duplicate", "nonfinite", "reverse", "alias"])
def test_invalid_fixture(tmp_path, bad):
    dst, src = tmp_path / "out", tmp_path / "in"
    dst.write_bytes(b"old")
    row = dict(gene="G", event_id="a", psi_hat=0.4, lr_psi=0.1, support=21, ci_low=0.2, ci_high=0.7)
    if bad == "nonfinite":
        row["support"] = float("nan")
    if bad == "reverse":
        row["ci_low"] = 0.9
    if bad != "missing":
        src.write_text(
            json.dumps(
                {"pacbio_psi": {"per_event": [row] * {"duplicate": 2, "empty": 0}.get(bad, 1)}}
            )
        )
    if bad == "alias":
        dst = src
    before = dst.read_bytes()
    with pytest.raises((ValueError, OSError)):
        driver.step_emit_fixture(src, dst, dry_run=False)
    assert dst.read_bytes() == before


def test_fixture_matches_historical_records(tmp_path):
    src = Path(driver.__file__).parent / "results/rtpcr_benchmark.json"
    dst = tmp_path / "output.json"
    driver.step_emit_fixture(src, dst, dry_run=False)
    events = json.loads(src.read_text())["pacbio_psi"]["per_event"]
    assert len(events) == 252
    assert json.loads(dst.read_text())["per_event"] == events
