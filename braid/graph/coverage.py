"""Coverage computation for splice graph nodes and edges.

Computes per-base and per-node coverage from aligned reads,
using either GPU-accelerated or CPU-based parallel scanning.
"""

from __future__ import annotations

import logging

import numpy as np

from braid.cuda.kernels import parallel_coverage_scan
from braid.graph.splice_graph import NodeType, SpliceGraph
from braid.io.bam_reader import ReadData

logger = logging.getLogger(__name__)


def compute_node_coverages(
    graph: SpliceGraph,
    read_data: ReadData,
    chrom_id: int,
) -> None:
    """Compute and assign per-node average coverage from read data.

    Modifies the graph in-place, setting coverage on each EXON node.

    Args:
        graph: The splice graph to update.
        read_data: Bulk-extracted read data for the relevant region.
        chrom_id: Numeric chromosome ID to filter reads.
    """
    positions, end_positions, _ = _aligned_segments(read_data, chrom_id)

    for node_id in range(graph.n_nodes):
        node = graph.get_node(node_id)
        if node.node_type != NodeType.EXON:
            continue

        cov = _region_mean_coverage(positions, end_positions, node.start, node.end)
        graph._nodes[node_id] = type(node)(
            node_id=node.node_id,
            start=node.start,
            end=node.end,
            node_type=node.node_type,
            coverage=cov,
            length=node.length,
        )


def compute_edge_coverages(
    graph: SpliceGraph,
    read_data: ReadData,
    chrom_id: int,
) -> None:
    """Compute and assign edge coverages from junction-spanning reads.

    For intron edges, coverage is the number of reads spanning the junction.
    For other edges, coverage is the average of the two endpoint node coverages.

    Args:
        graph: The splice graph to update.
        read_data: Bulk-extracted read data.
        chrom_id: Numeric chromosome ID.
    """
    from collections import Counter

    junctions = Counter(_extract_read_junctions(read_data, chrom_id))
    empty = not np.any(read_data.chrom_ids == chrom_id)

    for key, edge in list(graph._edges.items()):
        src_node = graph.get_node(edge.src)
        dst_node = graph.get_node(edge.dst)

        if edge.edge_type.value == 0:  # INTRON
            # Count reads with this exact junction
            count = junctions[(src_node.end, dst_node.start)]
            graph._edges[key] = type(edge)(
                src=edge.src,
                dst=edge.dst,
                edge_type=edge.edge_type,
                weight=edge.weight,
                coverage=float(count),
            )
        else:
            # Average of endpoint coverages
            avg = 0.0 if empty else (src_node.coverage + dst_node.coverage) / 2.0
            graph._edges[key] = type(edge)(
                src=edge.src,
                dst=edge.dst,
                edge_type=edge.edge_type,
                weight=edge.weight,
                coverage=avg,
            )


def compute_region_coverage(
    read_data: ReadData,
    chrom_id: int,
    region_start: int,
    region_end: int,
) -> np.ndarray:
    """Compute per-base coverage for a genomic region.

    Uses the optimized parallel scan kernel.

    Args:
        read_data: Bulk-extracted read data.
        chrom_id: Chromosome ID to filter reads.
        region_start: 0-based region start.
        region_end: 0-based exclusive region end.

    Returns:
        1D array of per-base coverage values.
    """
    if region_start < 0 or region_end < region_start:
        raise ValueError("Invalid half-open coverage interval")
    positions, end_positions, _ = _aligned_segments(read_data, chrom_id)
    return parallel_coverage_scan(positions, end_positions, region_start, region_end)


def _region_mean_coverage(
    positions: np.ndarray,
    end_positions: np.ndarray,
    region_start: int,
    region_end: int,
) -> float:
    """Compute mean coverage over a region using delta-encoding."""
    length = region_end - region_start
    if length <= 0:
        return 0.0

    cov = parallel_coverage_scan(positions, end_positions, region_start, region_end)
    return float(np.mean(cov))


def _extract_read_junctions(
    read_data: ReadData,
    chrom_id: int,
) -> list[tuple[int, int]]:
    """Extract all splice junctions from reads on a chromosome.

    Args:
        read_data: Bulk-extracted read data.
        chrom_id: Chromosome ID to filter.

    Returns:
        List of (intron_start, intron_end) tuples.
    """
    return _aligned_segments(read_data, chrom_id)[2]


def _aligned_segments(read_data: ReadData, chrom_id: int):
    """Separate aligned bases from deletions and introns before computing depth."""
    n = read_data.n_reads
    offsets = read_data.cigar_offsets
    ops, lens = read_data.cigar_ops, read_data.cigar_lens
    vectors = (read_data.chrom_ids, read_data.positions, read_data.end_positions)
    if any(v.ndim != 1 or len(v) != n for v in vectors):
        raise ValueError("Mismatched read coordinates")
    if (
        offsets.ndim != 1
        or len(offsets) != n + 1
        or offsets[0] != 0
        or offsets[-1] != len(ops)
        or len(ops) != len(lens)
        or np.any(offsets[1:] <= offsets[:-1])
        or any(v.ndim != 1 or v.dtype.kind not in "iu" for v in (*vectors, ops, lens, offsets))
    ):
        raise ValueError("Invalid CIGAR arrays")
    starts, ends, junctions = [], [], []
    for i in np.flatnonzero(read_data.chrom_ids == chrom_id):
        pos = int(read_data.positions[i])
        if pos < 0:
            raise ValueError("Negative read position")
        for j in range(int(offsets[i]), int(offsets[i + 1])):
            op, size = int(ops[j]), int(lens[j])
            if op not in range(9) or size <= 0:
                raise ValueError("Invalid CIGAR operation or length")
            if op in (0, 7, 8):
                starts.append(pos)
                ends.append(pos + size)
            elif op == 3:
                junctions.append((pos, pos + size))
            if op in (0, 2, 3, 7, 8):
                pos += size
        if pos != int(read_data.end_positions[i]):
            raise ValueError("CIGAR disagrees with read end position")
    return np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64), junctions
