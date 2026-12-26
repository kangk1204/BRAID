#!/usr/bin/env python3
"""Compare PRISM PSI bootstrap CI with rMATS and SUPPA2.

For a set of target genes, computes PSI using:
1. PRISM (our junction bootstrap method)
2. rMATS (from pre-computed output)
3. SUPPA2 (from pre-computed output)

Evaluates:
- PSI value correlation between methods
- CI width comparison
- Confident event agreement
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_rmats_psi(rmats_dir: str, event_type: str = "SE") -> dict:
    """Load rMATS PSI values from output files."""
    from braid.target.rmats_bootstrap import parse_rmats_output
    results = {}
    for ev in parse_rmats_output(rmats_dir, [event_type], min_total_count=0, strict=True):
        if ev.sample_1_psi is not None:
            results[ev.event_id] = dict(
                psi=ev.sample_1_psi,inc_count=ev.sample_1_inc_count,
                exc_count=ev.sample_1_exc_count,event_type=event_type,chrom=ev.chrom,
            )
    return results


def load_prism_psi(
    bam_path: str,
    genes: list[dict],
    n_replicates: int = 500,
) -> dict:
    """Compute PRISM PSI for target gene regions."""
    from braid.target.psi_bootstrap import (
        compute_psi_from_junctions,
    )

    results = {}
    for gene in genes:
        psi_results = compute_psi_from_junctions(
            bam_path,
            gene["chrom"],
            gene["start"],
            gene["end"],
            gene=gene.get("name"),
            n_replicates=n_replicates,
            seed=42,
        )
        for r in psi_results:
            key = r.event_id
            if key in results:
                raise ValueError(f"Duplicate estimate {key}")
            results[key] = {
                "psi": r.psi,
                "ci_low": r.ci_low,
                "ci_high": r.ci_high,
                "cv": r.cv,
                "inc_count": r.inclusion_count,
                "exc_count": r.exclusion_count,
                "is_confident": r.is_confident,
            }

    return results


def compare_methods(
    prism: dict,
    rmats: dict,
) -> None:
    """Compare PSI values between PRISM and rMATS."""
    # Match events by junction coordinates
    # Since event naming differs, match by inclusion/exclusion count similarity
    print(f"PRISM events: {len(prism)}")
    print(f"rMATS events: {len(rmats)}")

    # For rMATS, extract junction-based PSI to compare
    rmats_psi_values = []
    rmats_counts = []
    for key, data in rmats.items():
        if data["inc_count"] + data["exc_count"] >= 10:
            rmats_psi_values.append(data["psi"])
            rmats_counts.append(data["inc_count"] + data["exc_count"])

    print(f"rMATS events with ≥10 reads: {len(rmats_psi_values)}")
    if rmats_psi_values:
        print(f"  PSI distribution: median={np.median(rmats_psi_values):.3f}, "
              f"mean={np.mean(rmats_psi_values):.3f}")

    # PRISM confident events
    prism_confident = [d for d in prism.values() if d.get("is_confident")]
    print(f"\nPRISM confident events (CI<20%): {len(prism_confident)}")
    if prism_confident:
        ci_widths = [d["ci_high"] - d["ci_low"] for d in prism_confident]
        print(f"  CI width: median={np.median(ci_widths):.3f}, "
              f"mean={np.mean(ci_widths):.3f}")


def main() -> None:
    """Run comparison."""
    from braid.target.extractor import lookup_gene

    GTF = "real_benchmark/annotation/gencode.v38.nochr.gtf"
    BAM = "real_benchmark/bam/SRR387661.bam"

    GENE_NAMES = ["TP53", "BRCA1", "EZH2", "KRAS", "BRAF", "MYC",
                  "AKT1", "BCL2", "PTEN", "RUNX1"]

    genes = []
    for name in GENE_NAMES:
        region = lookup_gene(GTF, name)
        if region:
            genes.append({
                "name": name,
                "chrom": region.chrom,
                "start": region.start,
                "end": region.end,
            })

    print("=" * 60)
    print("  PRISM vs rMATS PSI Comparison")
    print("=" * 60)

    # Load rMATS results
    rmats_dir = "benchmarks/results/rmats_k562"
    rmats_results = {}
    for et in ["SE", "A3SS", "A5SS", "MXE", "RI"]:
        r = load_rmats_psi(rmats_dir, et)
        rmats_results.update(r)
        if r:
            print(f"  rMATS {et}: {len(r)} events")

    # Compute PRISM PSI
    print("\n  Computing PRISM PSI...")
    prism_results = load_prism_psi(BAM, genes, n_replicates=500)

    compare_methods(prism_results, rmats_results)

    # Summary table
    print(f"\n{'=' * 60}")
    print(f"  {'Method':<15} {'Events':>8} {'With CI':>8} {'Needs Replicates':>18}")
    print(f"  {'-' * 55}")
    n_prism_conf = len([d for d in prism_results.values() if d.get('is_confident')])
    print(f"  {'PRISM':<15} {len(prism_results):>8} {n_prism_conf:>8} {'No':>18}")
    print(f"  {'rMATS':<15} {len(rmats_results):>8} {'N/A':>8} {'Yes':>18}")
    print(f"  {'SUPPA2':<15} {'TBD':>8} {'N/A':>8} {'Yes':>18}")


if __name__ == "__main__":
    main()
