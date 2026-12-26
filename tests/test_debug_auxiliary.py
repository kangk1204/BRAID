"""Independent truth for previously unexecuted annotation, graph and validation helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from braid.graph import coverage
from braid.graph.splice_graph import EdgeType, NodeType, SpliceGraph
from braid.io.bam_reader import _empty_read_data
from braid.target import denovo_hybrid as dh
from braid.target import gencode_index as anno
from braid.target import self_validate as sv


def gtf(tmp_path, entries):
    path = tmp_path / "test.gtf"
    path.write_text(
        "".join(
            f'{c}\ttest\t{k}\t{a}\t{b}\t.\t+\t.\ttranscript_id "{t}";\n'
            for c, k, a, b, t in entries
        ),
        encoding="utf8",
    )
    return anno.load_annotation_index(str(path))


def test_million_base_overlap(tmp_path):
    idx = gtf(
        tmp_path, [("a", "transcript", 1, 2000001, "long"), ("a", "transcript", 20, 200, "short")]
    )
    assert [r["transcript_id"] for r in anno.query_region(idx, "a", 2000000, 2000001)] == ["long"]
    assert anno.query_region(idx, "a", 2000001, 2000002) == []


def test_exon_order_and_state(tmp_path):
    idx = gtf(
        tmp_path,
        [
            ("a", "exon", 11, 12, "x"),
            ("a", "transcript", 1, 20, "x"),
            ("a", "exon", 1, 4, "x"),
            ("a", "exon", 41, 42, "y"),
        ],
    )
    hits = anno.query_region(idx, "a", 0, 42)
    assert [v["exons"] for v in hits] == [[(0, 4), (10, 12)], [(40, 42)]]
    hits[0]["exons"].clear()
    assert len(anno.query_region(idx, "a", 0, 3)[0]["exons"]) == 2
    assert not anno.query_region(idx, "a", 2, 2)


@pytest.mark.parametrize("chrom,b", [("b", 20), ("a", 25)])
def test_invalid_annotation(tmp_path, chrom, b):
    with pytest.raises(ValueError):
        gtf(tmp_path, [("a", "transcript", 1, 20, "x"), (chrom, "exon", 1, b, "x")])


def read():
    return SimpleNamespace(
        n_reads=1,
        chrom_ids=np.array([0]),
        positions=np.array([10]),
        end_positions=np.array([21]),
        cigar_offsets=np.array([0, 6]),
        cigar_ops=np.array([0, 3, 7, 2, 1, 8]),
        cigar_lens=np.array([2, 4, 1, 2, 1, 2]),
    )


def test_bases_not_span():
    result = coverage.compute_region_coverage(read(), 0, 9, 22)
    assert result.tolist() == [int(i in {10, 11, 16, 19, 20}) for i in range(9, 22)]
    assert not coverage.compute_region_coverage(read(), 1, 0, 30).any()


def test_clear_graph():
    g = SpliceGraph("a", "+", 0, 30)
    a = g.add_node(10, 12, NodeType.EXON)
    b = g.add_node(16, 21, NodeType.EXON)
    g.add_edge(a, b, EdgeType.INTRON)
    for data, x in [(read(), 1), (_empty_read_data(), 0)]:
        coverage.compute_node_coverages(g, data, 0)
        coverage.compute_edge_coverages(g, data, 0)
        assert g.get_node(a).coverage == x
        assert g.get_edge(a, b).coverage == x
    coverage.compute_node_coverages(g, read(), 0)
    assert g.get_node(b).coverage == pytest.approx(0.6)
    coverage.compute_node_coverages(g, read(), 1)
    assert g.get_node(b).coverage == 0


@pytest.mark.parametrize("field", ["cigar_offsets", "cigar_lens", "end_positions"])
def test_corrupt_cigar(field):
    data = read()
    getattr(data, field)[-1] += 1
    with pytest.raises(ValueError):
        coverage.compute_region_coverage(data, 0, 0, 30)


def fake_fasta(monkeypatch, mod, ref):
    from contextlib import nullcontext

    fasta = SimpleNamespace(fetch=lambda chrom, start, end: ref[start:end])
    monkeypatch.setattr(mod, "pysam", SimpleNamespace(FastaFile=lambda p: nullcontext(fasta)))


def test_best_coverage_is_fraction(monkeypatch):
    fake_fasta(monkeypatch, sv, "AAAACCCC")
    monkeypatch.setattr(sv, "_run_denovo_for_validation", lambda *a: ["AAAACCCC"])
    res = sv.self_validate_isoforms("b", "r", "a", 0, 8, [[(0, 8)]], k=4)
    assert res[0]["best_contig_coverage"] == 1


def test_reverse_reference_and_last_window(monkeypatch, tmp_path):
    fake_fasta(monkeypatch, dh, "A" * 50)
    path = tmp_path / "seq.fa"
    path.write_text(">rev\n" + "T" * 50 + "\n>tail\nG" + "A" * 50 + "\n>other\n" + "C" * 50 + "\n")
    hits = dh._align_contigs_to_reference(str(path), "r", "a", 0, 50)
    assert [h["name"] for h in hits] == ["other"]


def test_truncated_reference(monkeypatch):
    fake_fasta(monkeypatch, sv, "ACTG")
    monkeypatch.setattr(sv, "_run_denovo_for_validation", lambda *a: ["ACTG"])
    with pytest.raises(ValueError):
        sv.self_validate_isoforms("b", "r", "a", 0, 9, [[(0, 9)]], k=4)


@pytest.mark.parametrize("missing", [False, True])
def test_unavailable_assembly(monkeypatch, missing):
    monkeypatch.setattr(dh, "_extract_reads_as_fastq", lambda *a: 20)

    def fail(config):
        if missing:
            return ["unwritten"], {}
        raise OSError("disk unavailable")

    monkeypatch.setattr(dh, "run_denovo_assembly", fail)
    with pytest.raises((RuntimeError, OSError)):
        dh.run_target_denovo("b", "a", 0, 100, "r")


def test_many_intervals_match_brute_force(tmp_path):
    import random

    rng = random.Random(241)
    intervals = [(rng.randint(1, 4000000), rng.randint(1, 2200000), str(i)) for i in range(150)]
    idx = gtf(tmp_path, [("a", "transcript", a, a + length, t) for a, length, t in intervals])
    for _ in range(200):
        pos = rng.randrange(6100000)
        expected = {t for a, length, t in intervals if a <= pos + 1 <= a + length}
        assert expected == {v["transcript_id"] for v in anno.query_region(idx, "a", pos, pos + 1)}


def test_random_coverage_brute_force():
    import random

    r = random.Random(281)
    arrays = {
        k: []
        for k in (
            "positions",
            "end_positions",
            "chrom_ids",
            "cigar_ops",
            "cigar_lens",
            "cigar_offsets",
        )
    }
    truth = np.zeros(250, dtype=int)
    for i in range(120):
        pos = r.randrange(100)
        arrays["positions"].append(pos)
        arrays["chrom_ids"].append(i % 3)
        arrays["cigar_offsets"].append(len(arrays["cigar_ops"]))
        for op in [4, 0, 1, 7, 2, 8, 3, 0, 5]:
            length = r.randint(1, 8)
            arrays["cigar_ops"].append(op)
            arrays["cigar_lens"].append(length)
            if op in [0, 7, 8] and i % 3 == 1:
                truth[pos : pos + length] += 1
            if op not in [1, 4, 5]:
                pos += length
        arrays["end_positions"].append(pos)
    arrays["cigar_offsets"].append(len(arrays["cigar_ops"]))
    data = SimpleNamespace(n_reads=120, **{k: np.array(v) for k, v in arrays.items()})
    np.testing.assert_array_equal(coverage.compute_region_coverage(data, 1, 13, 123), truth[13:123])
