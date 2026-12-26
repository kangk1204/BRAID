"""Pre-indexed GENCODE annotation for fast region queries.

Loads the entire GENCODE GTF once and builds chromosome-indexed
data structures for overlap lookup of reference transcripts overlapping
any genomic region.
"""

from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class IndexedAnnotation:
    """Pre-indexed GENCODE annotation for fast region queries.

    Attributes:
        n_transcripts: Total number of transcripts loaded.
        n_chromosomes: Number of chromosomes with transcripts.
    """

    # chrom -> sorted list of (start, end, transcript_dict)
    _chrom_data: dict[str, list[tuple[int, int, dict]]] = field(
        default_factory=dict,
    )
    # chrom -> sorted start positions for binary search
    _chrom_starts: dict[str, list[int]] = field(default_factory=dict)
    n_transcripts: int = 0
    n_chromosomes: int = 0
    _prefix_end: dict[str, list[int]] = field(default_factory=dict)


def load_annotation_index(gtf_path: str) -> IndexedAnnotation:
    """Load and index a GTF annotation file.

    Reads the entire GTF once and builds sorted per-chromosome
    transcript lists for efficient region overlap queries.

    Args:
        gtf_path: Path to GTF annotation file.

    Returns:
        Indexed annotation ready for fast queries.
    """
    import time

    t0 = time.perf_counter()

    # Parse all transcripts
    bounds: dict[str, tuple[int, int]] = {}
    tx_data: dict[str, dict] = {}  # tid -> {exons, ...}
    chrom_txs: dict[str, list] = defaultdict(list)

    with open(gtf_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9:
                raise ValueError("Incomplete GTF row")

            chrom = fields[0]
            feat_type = fields[2]
            if feat_type not in {"transcript", "exon"}:
                continue
            start, end = int(fields[3]) - 1, int(fields[4])
            attrs = fields[8]
            tid = _parse_attr(attrs, "transcript_id")
            if not tid or start < 0 or start >= end:
                raise ValueError(f"Invalid GTF {feat_type} at {chrom}:{start}-{end}")
            name = _parse_attr(attrs, "gene_name")
            tx = tx_data.setdefault(
                tid,
                {
                    "transcript_id": tid,
                    "gene_name": name,
                    "chrom": chrom,
                    "strand": fields[6],
                    "exons": [],
                },
            )
            if tx["chrom"] != chrom or tx["strand"] != fields[6]:
                raise ValueError(f"Inconsistent locus for {tid}")
            if name and tx["gene_name"] not in (None, name):
                raise ValueError(f"Inconsistent gene for {tid}")
            tx["gene_name"] = tx["gene_name"] or name
            if feat_type == "transcript":
                if tid in bounds and bounds[tid] != (start, end):
                    raise ValueError(f"Conflicting bounds for {tid}")
                bounds[tid] = (start, end)
            else:
                tx["exons"].append((start, end))

    # Sort exons and build chromosome index
    idx = IndexedAnnotation()
    for tid, tx in tx_data.items():
        exons = tx["exons"] = sorted(set(tx["exons"]))
        if tid in bounds:
            tx["start"], tx["end"] = bounds[tid]
            if any(a < tx["start"] or b > tx["end"] for a, b in exons):
                raise ValueError(f"Exon outside transcript {tid}")
        else:
            tx["start"], tx["end"] = exons[0][0], max(b for _, b in exons)
        chrom = tx["chrom"]
        chrom_txs[chrom].append((tx["start"], tx["end"], tx))

    for chrom, txs in chrom_txs.items():
        txs.sort(key=lambda x: x[0])
        idx._chrom_data[chrom] = txs
        idx._chrom_starts[chrom] = [t[0] for t in txs]
        from itertools import accumulate

        idx._prefix_end[chrom] = list(accumulate((t[1] for t in txs), max))

    idx.n_transcripts = len(tx_data)
    idx.n_chromosomes = len(chrom_txs)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Loaded GENCODE index: %d transcripts, %d chroms in %.2fs",
        idx.n_transcripts,
        idx.n_chromosomes,
        elapsed,
    )

    return idx


def query_region(
    idx: IndexedAnnotation,
    chrom: str,
    start: int,
    end: int,
) -> list[dict]:
    """Query reference transcripts overlapping a region.

    Binary searches on starts and maximum ends bound candidate transcripts.

    Args:
        idx: Pre-indexed annotation.
        chrom: Chromosome name.
        start: Region start.
        end: Region end.

    Returns:
        List of transcript dicts overlapping the region.
    """
    if start < 0 or end < start:
        raise ValueError("Invalid 0-based annotation interval")
    if start == end or chrom not in idx._chrom_data:
        return []

    starts = idx._chrom_starts[chrom]
    data = idx._chrom_data[chrom]

    lo = bisect.bisect_right(idx._prefix_end.get(chrom, []), start)
    hi = bisect.bisect_left(starts, end)
    results: list[dict] = []
    for i in range(lo, hi):
        _, tx_end, tx = data[i]
        if tx_end > start:
            results.append({**tx, "exons": tx["exons"].copy()})

    return results


def _parse_attr(attrs: str, key: str) -> str | None:
    """Extract an attribute value from a GTF attribute string."""
    for part in attrs.split(";"):
        part = part.strip()
        if not part:
            continue
        tokens = part.split(None, 1)
        if len(tokens) == 2 and tokens[0] == key:
            return tokens[1].strip('"')
    return None
