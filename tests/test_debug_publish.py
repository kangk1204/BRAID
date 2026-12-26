"""Failures must not silently become good measurements or partial archives."""

import os
import sys
from pathlib import Path

import pytest

from benchmarks.run_benchmark import (
    BenchmarkConfig,
    BenchmarkRunner,
    resolve_assembled_annotation_path,
)
from braid.atomic import atomic_open, protect_inputs, stage_files


def test_atomic_interrupted(tmp_path):
    p = tmp_path / "existing.tsv"
    p.write_bytes(b"old")
    with pytest.raises(OSError):
        with atomic_open(p) as out:
            out.write("incomplete")
            raise OSError("simulated disk failure")
    assert p.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [p]
    link = tmp_path / "alias"
    os.link(p, link)
    with pytest.raises(ValueError):
        protect_inputs(link, [p])


def test_rollback(tmp_path, monkeypatch):
    for k in ("a", "b"):
        (tmp_path / k).write_text("old")
    real = os.replace

    def inject(a, b):
        if Path(b).name == "b" and Path(a).parent.name == "new":
            raise PermissionError("locked output")
        real(a, b)

    monkeypatch.setattr(os, "replace", inject)
    with pytest.raises(PermissionError):
        with stage_files(tmp_path) as stage:
            for k in ("a", "b"):
                (stage / k).write_text("changed")
    assert [p.read_text() for p in tmp_path.iterdir()] == ["old", "old"]


def test_two_writers(tmp_path):
    with stage_files(tmp_path) as stage:
        (stage / "x").write_text("new")
        with pytest.raises(RuntimeError):
            with stage_files(tmp_path):
                pass
    assert (tmp_path / "x").read_text() == "new"


@pytest.mark.parametrize(
    "chrom,strand,single", [("chr2", "+", False), ("chr1", "-", False), ("chr1", "+", True)]
)
def test_gtf_identity(tmp_path, chrom, strand, single):
    def gtf(p, chrom, strand, exons):
        p.write_text(
            "".join(
                f'{chrom}\ts\texon\t{a}\t{b}\t.\t{strand}\t.\ttranscript_id "t";\n'
                for a, b in exons
            )
        )
        return str(p)

    pair = [(1, 8), (20, 33)]
    truth = gtf(tmp_path / "t.gtf", "chr1", "+", [(1, 8)] if single else pair)
    pred = gtf(tmp_path / "p.gtf", chrom, strand, [(55, 80)] if single else pair)
    runner = BenchmarkRunner(BenchmarkConfig(output_dir=str(tmp_path)))
    bad = runner.evaluate_gtf(pred, truth)
    assert bad["transcript_precision"] == bad["exon_precision"] == bad["intron_precision"] == 0
    correct = runner.evaluate_gtf(truth, truth)
    assert correct["transcript_precision"] == correct["exon_precision"] == 1


def test_multiple_gtfs(tmp_path):
    for n in ["a.gtf", "b.gtf"]:
        (tmp_path / n).write_text("#")
    with pytest.raises(ValueError):
        resolve_assembled_annotation_path(tmp_path)


def test_subprocess_failure(tmp_path):
    r = BenchmarkRunner(BenchmarkConfig(output_dir=str(tmp_path)))
    with pytest.raises(RuntimeError):
        r._run_command([sys.executable, "-c", "raise SystemExit(7)"])


def test_stale_gtf(tmp_path, monkeypatch):
    runner = BenchmarkRunner(BenchmarkConfig(output_dir=str(tmp_path)))
    old = tmp_path / "braid_output.gtf"
    old.write_text("old")
    monkeypatch.setattr(runner, "_run_command", lambda cmd: (0, 0))
    with pytest.raises(RuntimeError):
        runner.run_braid("x", "y")
    assert old.read_text() == "old"
