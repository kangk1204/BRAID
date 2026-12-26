"""Provoked errors in AS scoring, publishing, state, and cache invalidation."""

import numpy as np
import pytest

from braid.commands.filter_cmd import add_filter_subparser, run_filter
from braid.splicing.classifier import EventClassifier, TransformerEventClassifier
from braid.splicing.events import ASEvent, EventType
from braid.splicing.psi import PSIResult


@pytest.mark.parametrize("cls", [EventClassifier, TransformerEventClassifier])
def test_shuffle_and_missing_scores(cls):
    c = cls()
    events = [ASEvent(k, EventType.SE, "gene", "chr1", "+") for k in ("one", "two")]
    p = [
        PSIResult("one", 0.5, 50, 50, 1, 1, 100, 0.45, 0.55),
        PSIResult("two", 1.0, 1, 0, 1, 1, 1, 0.1, 1.0),
    ]
    expected = c.score_batch(events, p)
    assert expected[0] != expected[1]
    assert c.score_batch(events, p[::-1]) == expected
    with pytest.raises(ValueError):
        c.score_batch(events, p[:1])
    with pytest.raises(ValueError):
        c.score_batch(events, [p[1], p[1]])
    assert c.score_batch([], []) == []


def test_train_state_and_bad_labels():
    c = EventClassifier(n_estimators=3)
    x = np.random.default_rng(31).normal(size=(20, 21))
    y = np.array([0, 1] * 10)
    c.train(x, y)
    assert c.is_trained
    c.train(x[:4], y[:4])
    assert not c.is_trained
    with pytest.raises(ValueError):
        c.train(x, y * 2)


def test_repeat_filter(tmp_path):
    import argparse

    p = argparse.ArgumentParser()
    add_filter_subparser(p.add_subparsers())
    args = p.parse_args(["filter", "--caller", "rmats", "--example", "-o", str(tmp_path / "test")])
    args.make_figure = False
    run_filter(args)
    expected = (tmp_path / "test.tsv").read_bytes()
    assert args.input is None
    run_filter(args)
    assert (tmp_path / "test.tsv").read_bytes() == expected


def test_sorter_cannot_pick_old_bam(monkeypatch, tmp_path):
    from braid.target import fastq_pipeline as fp

    p = tmp_path / "stale.bam"
    p.write_bytes(b"old")
    monkeypatch.setattr(fp.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(fp, "_pipe_aligner_to_sorter", lambda *a, **k: (0, b"", 0, b""))
    monkeypatch.setattr(fp.pysam, "AlignmentFile", lambda *a, **k: pytest.fail("old BAM consumed"))
    with pytest.raises(RuntimeError):
        fp.align_fastq_to_target(["read.fq"], "target.fa", str(p))
    assert p.read_bytes() == b"old"


def test_loader_invalidates_same_size(tmp_path):
    import os

    from braid.target.extractor import load_gene_transcripts

    p = tmp_path / "a.gtf"

    def write(n):
        p.write_text(f'chr1\ts\texon\t{n}\t9\t.\t+\t.\tgene_name "A"; transcript_id "a";\n')
        os.utime(p, (1200000000, 1200000000))
        return load_gene_transcripts(str(p), "A")[0].exons

    assert write(2) == ((1, 9),) and write(3) == ((2, 9),)
