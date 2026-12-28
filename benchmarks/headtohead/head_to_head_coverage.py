#!/usr/bin/env python3
"""Real-data head-to-head: ΔPSI interval coverage & sharpness vs RT-PCR truth.

The question this answers is the make-or-break one: *is BRAID's calibrated
(conformal) interval genuinely better than what competing tools produce, on real
data with external ground truth?*  We judge every method by the only thing that
matters for an uncertainty layer:

    - **Coverage**: does the method's 1-alpha ΔPSI interval actually contain the
      RT-PCR-measured ΔPSI at the nominal rate?
    - **Sharpness**: how wide is the interval (narrower = more useful), *given*
      that coverage is met?
    - **Interval score** (Gneiting & Raftery 2007): a single proper scoring rule
      that rewards calibrated AND sharp intervals; lower is better.

Ground truth is the RT-PCR ΔPSI per validated event (84 TRA2-regulated cassette
exons) plus RT-PCR-negative events (ΔPSI ~ 0). Crucially, the RNA-seq-to-RT-PCR
residual includes platform or assay-definition discordance and any systematic
offset that no count-based sampling model (betAS, Jeffreys) can see -- so those
intervals are systematically too narrow and under-cover. A split-conformal
interval fit on the actual RT-PCR residual distribution absorbs that residual
and hits nominal coverage at a controlled width. That is the principled reason
BRAID-conformal wins here, and this script measures it.

Methods compared (all length-normalized to the rMATS IncLevel / molecular-PSI
scale so the comparison is fair -- see ``_norm_counts``):
    rMATS-perRep    : ΔPSI +/- z*SE from the 3 per-replicate IncLevels (the CI a
                      practitioner derives from rMATS output; rMATS ships only p/FDR).
    betAS           : difference of two per-group Beta(inc, exc) posteriors
                      (betAS's defining estimator; real betAS substituted when
                      --betas-tsv is supplied).
    BRAID-Jeffreys  : difference of two Beta(inc+0.5, exc+0.5) posteriors
                      (BRAID's production differential posterior).
    BRAID-conformal : BRAID-Jeffreys point/scale, interval width set by a
                      cross-fit Mondrian split-conformal quantile (BRAID's
                      production default calibration layer).

Also reports BRAID-Jeffreys on *raw* (un-normalized) counts to quantify the
length-normalization bias in the shipped differential code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

# Make the in-repo braid package importable when run from anywhere.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from braid.target._alignment import aligned, check_clip, numeric  # noqa: E402
from braid.target.conformal import (  # noqa: E402
    assign_support_bins,
    conformal_quantile,
    nonconformity_scores,
)

Z95 = 1.959963984540054


# ---------------------------------------------------------------------------
# rMATS SE parsing (self-contained: we need form lengths + per-replicate values)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SEEvent:
    gene: str
    chrom: str
    strand: str
    exon_start: int          # exonStart_0base
    exon_end: int
    ijc1: tuple[int, ...]
    sjc1: tuple[int, ...]
    ijc2: tuple[int, ...]
    sjc2: tuple[int, ...]
    inc_form_len: float
    skip_form_len: float
    inclevel1: tuple[float, ...]
    inclevel2: tuple[float, ...]
    rmats_dpsi: float
    rmats_fdr: float
    upstream_ee: int = 0     # upstream exon end (flanking, for junction matching)
    downstream_es: int = 0   # downstream exon start (flanking)

    @property
    def skip_junction(self) -> tuple[int, int]:
        """Genomic (sorted) endpoints of the exon-skipping junction."""
        lo, hi = sorted((self.upstream_ee, self.downstream_es + 1))
        return lo, hi


def _ivec(s: str) -> tuple[int, ...]:
    parts = [t.strip() for t in s.split(",")]
    if any(not t.isascii() or not t.isdecimal() for t in parts):
        raise ValueError(f"Invalid count vector: {s!r}")
    return tuple(map(int, parts))


def _fvec(s: str) -> tuple[float, ...]:
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok in ("", "NA"):
            continue
        if not 0 <= float(tok) <= 1:
            raise ValueError("PSI outside [0, 1]")
        out.append(float(tok))
    return tuple(out)


def _fna(s: str) -> float:
    s = (s or "").strip()
    if s in ("", "NA", "NaN", "NULL"):
        return float("nan")
    if not math.isfinite(float(s)):
        raise ValueError("Nonfinite measurement")
    return float(s)


def _json_safe(obj):
    """Recursively replace non-finite floats with None so the written JSON is
    strict (RFC 8259) -- bare NaN/Infinity is not valid JSON and is rejected by
    conforming parsers (jq, JS, Go). Missing-value semantics are preserved (a
    non-finite number becomes null)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def parse_se_table(path: str) -> list[SEEvent]:
    """Parse an rMATS ``SE.MATS.JC(EC).txt`` into SEEvent records."""
    events: list[SEEvent] = []
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        col = {h: i for i, h in enumerate(header)}

        def g(fields: list[str], name: str, default: str = "") -> str:
            i = col.get(name)
            return fields[i] if i is not None and i < len(fields) else default

        required = {"geneSymbol", "chr", "strand", "exonStart_0base", "exonEnd", "upstreamEE",
                    "downstreamES", "IncFormLen", "SkipFormLen", "IncLevel1", "IncLevel2",
                    "IncLevelDifference", "FDR", "IJC_SAMPLE_1", "IJC_SAMPLE_2",
                    "SJC_SAMPLE_1", "SJC_SAMPLE_2"}
        if any(header.count(k)!=1 for k in required):
            raise ValueError(f"Missing/duplicate column in {path}")
        ids=[i for i,k in enumerate(header) if k=="ID"]
        for line_no, line in enumerate(f,2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header) or len({fields[i] for i in ids})>1:
                raise ValueError(f"Malformed row or IDs {path}:{line_no}")
            try:
                ev = SEEvent(
                    gene=g(fields, "geneSymbol").strip('"'),
                    chrom=g(fields, "chr"),
                    strand=g(fields, "strand"),
                    exon_start=int(g(fields, "exonStart_0base")),
                    exon_end=int(g(fields, "exonEnd")),
                    ijc1=_ivec(g(fields, "IJC_SAMPLE_1")),
                    sjc1=_ivec(g(fields, "SJC_SAMPLE_1")),
                    ijc2=_ivec(g(fields, "IJC_SAMPLE_2")),
                    sjc2=_ivec(g(fields, "SJC_SAMPLE_2")),
                    inc_form_len=float(g(fields, "IncFormLen")),
                    skip_form_len=float(g(fields, "SkipFormLen")),
                    inclevel1=_fvec(g(fields, "IncLevel1")),
                    inclevel2=_fvec(g(fields, "IncLevel2")),
                    rmats_dpsi=_fna(g(fields, "IncLevelDifference")),
                    rmats_fdr=_fna(g(fields, "FDR")),
                    upstream_ee=int(g(fields, "upstreamEE", "0") or "0"),
                    downstream_es=int(g(fields, "downstreamES", "0") or "0"),
                )
                if not (0<ev.inc_form_len<math.inf and 0<ev.skip_form_len<math.inf
                        and len(ev.ijc1)==len(ev.sjc1) and len(ev.ijc2)==len(ev.sjc2)
                        and 0<=ev.exon_start<ev.exon_end and ev.strand in {"+","-"}
                        and (math.isnan(ev.rmats_fdr) or 0<=ev.rmats_fdr<=1)
                        and (math.isnan(ev.rmats_dpsi) or -1<=ev.rmats_dpsi<=1)):
                    raise ValueError("Invalid rMATS field or count pair")
            except (ValueError, KeyError) as exc:
                raise ValueError(f"Malformed row {path}:{line_no}: {exc}") from exc
            events.append(ev)
    return events


# ---------------------------------------------------------------------------
# RT-PCR ground-truth loading + matching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    gene: str
    chrom: str
    exon_start: int
    exon_end: int
    dpsi_rtpcr: float
    is_positive: bool
    skip_junction: tuple[int, int] | None = None  # (lo, hi) genomic skip-junction
    # Full SUPPA SE structure (1-based), parsed from the target's suppa_event_id when
    # present: cassette exon [sup_cs, sup_ce] plus the two flanking splice sites
    # (sup_up = upstream donor, sup_down = downstream acceptor) and strand. With this,
    # match_event disambiguates events that share a cassette exon but differ in flanks
    # (e.g. duplicate-exon genes like KTN1) rather than matching on the cassette alone.
    sup_up: int = 0
    sup_cs: int = 0
    sup_ce: int = 0
    sup_down: int = 0
    sup_strand: str = ""
    has_structure: bool = False
    strand: str = ""
    inclusion: tuple[int,int] | None = None


def _norm_chrom(c: str) -> str:
    c = c.strip()
    return c if c.startswith("chr") else f"chr{c}"


def _parse_suppa_se(sid: str) -> tuple[int, int, int, int, str] | None:
    """``gene;SE:chr:a-b:c-d:strand`` -> ``(a, b, c, d, strand)`` (1-based); None if
    unparseable. a = upstream donor, b-c = cassette exon, d = downstream acceptor."""
    if not sid or "SE:" not in sid:
        return None
    parts = sid.split("SE:", 1)[1].split(":")   # chr : a-b : c-d : strand
    if len(parts) < 4:
        return None
    try:
        a, b = (int(x) for x in parts[1].split("-"))
        c, d = (int(x) for x in parts[2].split("-"))
    except ValueError:
        return None
    return a, b, c, d, parts[3]


def _target_from_row(row: dict, *, is_positive: bool) -> Target:
    """Build a Target, attaching the full SUPPA SE structure when the column exists."""
    sid = row.get("suppa_event_id", "")
    sup = _parse_suppa_se(sid)
    if sid and (not sup or _norm_chrom(sid.split("SE:",1)[1].split(":")[0]) != _norm_chrom(row["chrom"])
                or (row.get("strand") and row["strand"] != sup[-1])):
        raise ValueError("SUPPA ID, chromosome or strand mismatch")
    if is_positive and row.get("delta_psi_rtpcr") in (None, ""):
        raise ValueError("Missing RT-PCR measurement")
    kw = dict(
        gene=row["gene"].strip(),
        chrom=_norm_chrom(row["chrom"]),
        exon_start=int(row["exon_start"]),
        exon_end=int(row["exon_end"]),
        dpsi_rtpcr=float(row["delta_psi_rtpcr"]) if is_positive else math.nan,
        is_positive=is_positive,
        strand=row.get("strand",""),
    )
    if sup is not None:
        a, b, c, d, strand = sup
        kw.update(sup_up=a, sup_cs=b, sup_ce=c, sup_down=d,
                  sup_strand=strand, has_structure=True)
    if is_positive and not (math.isfinite(kw["dpsi_rtpcr"]) and abs(kw["dpsi_rtpcr"]) <= 1):
        raise ValueError("A numerical endpoint requires a measured ΔPSI in [-1, 1]")
    if sup and (b, c) != (kw["exon_start"], kw["exon_end"]):
        raise ValueError("Cassette coordinates disagree with SUPPA identifier")
    return Target(**kw)


def reconcile_structures(rows):
    """Recover closed permutations (S4 KTN1) only on unique genomic keys."""
    rows = [dict(row) for row in rows]
    moved = {}
    changes = {}
    for i, row in enumerate(rows):
        sup = _parse_suppa_se(row.get("suppa_event_id", ""))
        if not sup or (sup[1], sup[2]) == (int(row["exon_start"]), int(row["exon_end"])):
            continue
        group = (row["gene"], _norm_chrom(row["chrom"]), row.get("strand", ""))
        key = (*group, int(row["exon_start"]), int(row["exon_end"]))
        if key in moved:
            raise ValueError("Ambiguous cassette coordinates")
        moved[key] = row
        changes[i] = (*group, sup[1], sup[2])
    if set(moved) != set(changes.values()):
        raise ValueError("Incomplete SUPPA coordinate permutation")
    for i, key in changes.items():
        rows[i] = dict(moved[key], suppa_event_id=rows[i]["suppa_event_id"])
    return rows


def _records(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        names = reader.fieldnames
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Missing or duplicate header in {path}")
        rows = list(reader)
        if not rows or any(None in r or None in r.values() for r in rows):
            raise ValueError(f"Empty or malformed truth table {path}")
        return rows


def load_targets(validated_tsv: str, failed_tsv: str | None) -> list[Target]:
    targets = [_target_from_row(r, is_positive=True)
               for r in reconcile_structures(_records(validated_tsv))]
    if failed_tsv is not None:
        targets.extend(_target_from_row(r, is_positive=False) for r in _records(failed_tsv))
    keys = [(t.chrom, t.strand, t.exon_start, t.exon_end, t.sup_up, t.sup_down) for t in targets]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate RT-PCR event")
    return targets


def measured_targets(validated_tsv, failed_tsv):
    """Only measured rows can be used in quantitative analyses."""
    return [t for t in load_targets(validated_tsv, failed_tsv) if t.is_positive]


def load_circadian_targets(tsv: str) -> list[Target]:
    """Load junction-based circadian RT-PCR targets (positives only, with ΔPSI).

    Columns: gene, chrom, strand, inclusion_junction, exclusion_junction,
    delta_psi_rtpcr. The exclusion_junction's genomic endpoints are the upstream
    exon end and downstream exon start of the SE event, used for matching.
    """
    targets: list[Target] = []
    for row in _records(tsv):
        def junction(name):
            a, b = sorted(int(x) for x in row[name].replace(":", "-").split("-")[-2:])
            if not 0 < a < b:
                raise ValueError("Invalid junction coordinates")
            return a, b
        y = float(row["delta_psi_rtpcr"])
        if not -1 <= y <= 1 or row["strand"] not in {"+", "-"}:
            raise ValueError("Invalid circadian target")
        targets.append(Target(
            gene=row["gene"].strip(), chrom=_norm_chrom(row["chrom"]),
            exon_start=0, exon_end=0, dpsi_rtpcr=y, is_positive=True,
            skip_junction=junction("exclusion_junction"), strand=row["strand"],
            inclusion=junction("inclusion_junction"),
        ))
    return targets


def match_event(t: Target, events: list[SEEvent], tol: int = 6,
                junction_tol: int = 12) -> SEEvent | None:
    """Best rMATS SE event for an RT-PCR target.

    Junction targets (circadian) match on the skip-junction genomic endpoints.
    Exon targets match on the FULL SUPPA SE structure when available (cassette exon
    plus both flanking splice sites and strand), which disambiguates events sharing a
    cassette exon but differing in flanks (e.g. duplicate-exon genes like KTN1); if the
    target carries no SUPPA structure they fall back to cassette-exon coordinates. Ties
    broken by coordinate distance, then gene-name agreement, then highest read support.
    """
    best = None
    best_key = None
    tied = False
    use_junction = t.skip_junction is not None
    for ev in events:
        if _norm_chrom(ev.chrom) != t.chrom or (t.strand and ev.strand!=t.strand):
            continue
        if use_junction:
            elo, ehi = ev.skip_junction
            tlo, thi = t.skip_junction
            ds, de = abs(elo - tlo), abs(ehi - thi)
            if ds > junction_tol or de > junction_tol:
                continue
            if t.inclusion:
                j = min(max(abs(t.inclusion[0]-a),abs(t.inclusion[1]-b))
                        for a,b in [(ev.upstream_ee,ev.exon_start+1),(ev.exon_end,ev.downstream_es+1)])
                if j > junction_tol:
                    continue
                ds += j
        elif t.has_structure:
            if ev.strand != t.sup_strand:
                continue
            # Explicit rMATS(mixed-base) -> SUPPA(1-based) coordinate conversion, so the
            # match does NOT rely on a loose tolerance to absorb a coordinate-system
            # offset. rMATS '*_0base' starts are 0-based and its ends are 1-based; the
            # SUPPA SE tuple (sup_up donor, sup_cs cassette start, sup_ce cassette end,
            # sup_down acceptor) is all 1-based. After conversion, coordinates should
            # agree exactly up to a small residual annotation tolerance.
            ev_cs = ev.exon_start + 1        # cassette start: 0-based -> 1-based
            ev_ce = ev.exon_end              # cassette end:   already 1-based
            ev_up = ev.upstream_ee           # upstream donor: already 1-based
            ev_down = ev.downstream_es + 1   # downstream acceptor: 0-based -> 1-based
            stol = 2                         # residual annotation tolerance, not a base offset
            if abs(ev_cs - t.sup_cs) > stol or abs(ev_ce - t.sup_ce) > stol:
                continue
            # flanks as an unordered pair (SUPPA is genomic-ascending; rMATS up/down is
            # strand-relative), now compared in the same 1-based frame
            ev_fl = sorted((ev_up, ev_down))
            t_fl = sorted((t.sup_up, t.sup_down))
            if abs(ev_fl[0] - t_fl[0]) > stol or abs(ev_fl[1] - t_fl[1]) > stol:
                continue
            ds = abs(ev_cs - t.sup_cs) + abs(ev_fl[0] - t_fl[0])
            de = abs(ev_ce - t.sup_ce) + abs(ev_fl[1] - t_fl[1])
        else:
            ds = abs(ev.exon_start - t.exon_start)
            de = abs(ev.exon_end - t.exon_end)
            if ds > tol or de > tol:
                continue
        support = sum(ev.ijc1) + sum(ev.sjc1) + sum(ev.ijc2) + sum(ev.sjc2)
        key = (ds + de, ev.gene.lower() != t.gene.lower(), -support)
        if best_key is None or key < best_key:
            best_key, best, tied = key, ev, False
        elif key == best_key and ev != best:
            tied = True
    if tied:
        raise ValueError(f"Ambiguous rMATS match for {t.gene}")
    return best


# ---------------------------------------------------------------------------
# Per-event normalized counts and ΔPSI interval estimators
# ---------------------------------------------------------------------------


def _norm_counts(ijc: int, sjc: int, inc_fl: float, skip_fl: float) -> tuple[float, float]:
    """rMATS-consistent length normalization to the molecular-PSI scale.

    PSI = (IJC/IncFL) / (IJC/IncFL + SJC/SkipFL).  Equivalently keep the
    inclusion count as-is and rescale the skipping count by IncFL/SkipFL, which
    preserves the inclusion read evidence (concentration) while matching the
    rMATS IncLevel mean.  Verified to reproduce IncLevel exactly.
    """
    ratio = inc_fl / skip_fl if skip_fl > 0 else 1.0
    return float(ijc), float(sjc) * ratio


@dataclass(frozen=True)
class EventCounts:
    a_c: float  # ctrl inclusion (the RT-PCR minuend group)
    b_c: float  # ctrl exclusion (normalized)
    a_t: float  # treat inclusion (the RT-PCR subtrahend group)
    b_t: float  # treat exclusion (normalized)
    inclevel_ctrl: tuple[float, ...]
    inclevel_treat: tuple[float, ...]
    total_support: float
    rmats_dpsi: float
    rmats_fdr: float


def event_counts(ev: SEEvent, *, normalize: bool = True,
                 swap_groups: bool = False) -> EventCounts:
    """Per-event normalized group counts oriented to the RT-PCR convention.

    ΔPSI is always ctrl - treat. ``swap_groups`` chooses which rMATS sample is
    "ctrl" (the RT-PCR minuend): False -> ctrl=sample_1 (rMATS IncLevelDifference
    convention, sample_1 - sample_2); True -> ctrl=sample_2, used when the RT-PCR
    table reports sample_2 - sample_1. For TRA2 the design has b1=control,
    b2=knockdown and the RT-PCR table reports knockdown - control, so swap=True.
    The orientation is fixed by experiment design and applied identically to every
    method, so it cannot advantage one method over another.
    """
    ijc1, sjc1 = sum(ev.ijc1), sum(ev.sjc1)
    ijc2, sjc2 = sum(ev.ijc2), sum(ev.sjc2)
    if normalize:
        a1, b1 = _norm_counts(ijc1, sjc1, ev.inc_form_len, ev.skip_form_len)
        a2, b2 = _norm_counts(ijc2, sjc2, ev.inc_form_len, ev.skip_form_len)
    else:
        a1, b1, a2, b2 = float(ijc1), float(sjc1), float(ijc2), float(sjc2)
    if swap_groups:
        a_c, b_c, il_c = a2, b2, ev.inclevel2
        a_t, b_t, il_t = a1, b1, ev.inclevel1
        rmats_dpsi = -ev.rmats_dpsi
    else:
        a_c, b_c, il_c = a1, b1, ev.inclevel1
        a_t, b_t, il_t = a2, b2, ev.inclevel2
        rmats_dpsi = ev.rmats_dpsi
    return EventCounts(
        a_c=a_c, b_c=b_c, a_t=a_t, b_t=b_t,
        inclevel_ctrl=il_c, inclevel_treat=il_t,
        total_support=float(ijc1 + sjc1 + ijc2 + sjc2),
        rmats_dpsi=rmats_dpsi, rmats_fdr=ev.rmats_fdr,
    )


# --- ΔPSI posterior sampling (shared by betAS / Jeffreys / conformal) -------


def _dpsi_samples(ec: EventCounts, jeffreys: float, rng: np.random.Generator,
                  n: int = 6000) -> np.ndarray:
    """Difference of two per-group Beta posteriors.

    ``jeffreys=0.5`` -> Beta(inc+0.5, exc+0.5)  (BRAID).
    ``jeffreys=0.0`` -> Beta(inc, exc)           (betAS-style; +eps to stay valid).
    Convention: ctrl - treat (sample_1 - sample_2), matching rMATS
    IncLevelDifference = IncLevel1 - IncLevel2.
    """
    eps = 1e-6 if jeffreys == 0.0 else 0.0
    ctrl = rng.beta(ec.a_c + jeffreys + eps, ec.b_c + jeffreys + eps, size=n)
    treat = rng.beta(ec.a_t + jeffreys + eps, ec.b_t + jeffreys + eps, size=n)
    return ctrl - treat


def beta_interval(ec: EventCounts, alpha: float, jeffreys: float,
                  rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Return (dpsi_mean, dpsi_std, low, high) for a difference-of-Betas method."""
    s = _dpsi_samples(ec, jeffreys, rng)
    mean = float(np.mean(s))
    std = float(np.std(s))
    low = float(np.percentile(s, 100 * alpha / 2))
    high = float(np.percentile(s, 100 * (1 - alpha / 2)))
    return mean, std, low, high


def rmats_interval(ec: EventCounts, alpha: float) -> tuple[float, float, float, float]:
    """rMATS per-replicate Welch-t CI from the IncLevel values per group.

    A naive per-event ΔPSI CI from the replicate IncLevels (rMATS itself reports a
    likelihood-ratio test, not an interval). With only 3 replicates/group a normal
    (z) quantile is anti-conservative; we use the **Student-t** quantile at the
    Welch-Satterthwaite df, which is the correct small-sample choice for a difference
    of two means with possibly unequal variance. Orientation-corrected so ΔPSI =
    ctrl - treat matches the RT-PCR convention (see ``event_counts``).
    """
    i1 = np.asarray(ec.inclevel_ctrl, dtype=float)
    i2 = np.asarray(ec.inclevel_treat, dtype=float)
    if i1.size == 0 or i2.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    n1, n2 = i1.size, i2.size
    mean = float(i1.mean() - i2.mean())
    # Per-group variance of the mean: s^2 / n.
    v1 = float(i1.var(ddof=1)) / n1 if n1 > 1 else 0.0
    v2 = float(i2.var(ddof=1)) / n2 if n2 > 1 else 0.0
    se = math.sqrt(v1 + v2)
    # Welch-Satterthwaite degrees of freedom (falls back to n1+n2-2 when variances
    # are degenerate / zero, e.g. all replicates identical).
    denom = (v1 * v1 / (n1 - 1) if n1 > 1 else 0.0) + (v2 * v2 / (n2 - 1) if n2 > 1 else 0.0)
    df = ((v1 + v2) ** 2 / denom) if denom > 0 else float(max(n1 + n2 - 2, 1))
    # Guard against degenerate zero-SE (all reps identical) with a small floor so
    # rMATS isn't handed an impossible 0-width interval.
    se = max(se, 1e-3)
    from scipy.stats import t as _student_t
    tq = float(_student_t.ppf(1 - alpha / 2, df))
    half = tq * se
    return mean, se, mean - half, mean + half


def _z_for(alpha: float) -> float:
    # Inverse normal CDF via rational approximation (avoid scipy dependency).
    from statistics import NormalDist
    return NormalDist().inv_cdf(1 - alpha / 2)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def interval_score(y: float, low: float, high: float, alpha: float) -> float:
    """Gneiting-Raftery interval score (lower is better)."""
    if not (np.isfinite([y, low, high]).all() and low <= high and 0 < alpha < 1):
        raise ValueError("Invalid endpoint, bounds or alpha")
    width = high - low
    penalty = 0.0
    if y < low:
        penalty += (2.0 / alpha) * (low - y)
    elif y > high:
        penalty += (2.0 / alpha) * (y - high)
    return width + penalty


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney U statistic (labels: 1=positive, 0=negative)."""
    scores, labels = numeric(scores, labels)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary 0/1 labels")
    pos_n = int(np.sum(labels == 1))
    neg_n = int(np.sum(labels == 0))
    if pos_n == 0 or neg_n == 0:
        return float("nan")
    ranks = _rankdata(scores)
    rank_pos = float(ranks[labels == 1].sum())
    return float((rank_pos - pos_n * (pos_n + 1) / 2.0) / (pos_n * neg_n))


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    sa = a[order]
    i = 0
    cur = np.empty(a.size, dtype=float)
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        cur[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    ranks[order] = cur
    return ranks


# ---------------------------------------------------------------------------
# Cross-fit split-conformal (honest: held-out intervals, no test leakage)
# ---------------------------------------------------------------------------


def conformal_crossfit(points: np.ndarray, truths: np.ndarray, scales: np.ndarray,
                       supports: np.ndarray, alpha: float, *, k: int = 5,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """K-fold cross-fit Mondrian split-conformal ΔPSI intervals.

    Each event's interval is built from a conformal quantile fit ONLY on the
    other folds, so the reported coverage is an honest held-out estimate. The
    quantile is stratified by support bin (Mondrian) with a pooled global
    fallback for sparse bins. Clipped to the ΔPSI range [-1, 1].
    """
    points, truths, scales, supports = numeric(points, truths, scales, supports)
    if (scales < 0).any() or (supports < 0).any() or k < 2:
        raise ValueError("Invalid uncertainty, support or fold count")
    n = points.size
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    bins = assign_support_bins(supports)
    low = np.empty(n)
    high = np.empty(n)
    for fi in range(k):
        test = folds[fi]
        train = np.concatenate([folds[g] for g in range(k) if g != fi])
        gq = conformal_quantile(
            nonconformity_scores(points[train], truths[train], scales[train]), alpha)
        qbin: dict[object, float] = {}
        for b in np.unique(bins[train]):
            m = bins[train] == b
            qb = conformal_quantile(
                nonconformity_scores(points[train][m], truths[train][m], scales[train][m]),
                alpha)
            qbin[b] = qb if np.isfinite(qb) else gq
        for i in test:
            qb = qbin.get(bins[i], gq)
            if not np.isfinite(qb):
                qb = gq
            half = qb * max(scales[i], 1e-9)
            low[i] = np.clip(points[i] - half, -1.0, 1.0)
            high[i] = np.clip(points[i] + half, -1.0, 1.0)
    return low, high


def mixed_crossfit(points, truths, scales, supports, alpha, *, seed=0):
    """Fit and evaluate on measured rows. Label-only rows get an external prediction."""
    measured = np.isfinite(truths)
    if not measured.any() or np.isinf(truths).any():
        raise ValueError("No numerical outcomes or invalid endpoint")
    lo, hi = np.empty(len(points)), np.empty(len(points))
    lo[measured], hi[measured] = conformal_crossfit(
        points[measured], truths[measured], scales[measured], supports[measured], alpha, seed=seed)
    if not measured.all():
        from braid.target.conformal import mondrian_conformal_intervals
        bins = assign_support_bins(supports)
        pred = mondrian_conformal_intervals(
            points[measured], truths[measured], scales[measured], bins[measured],
            points[~measured], scales[~measured], bins[~measured], alpha=alpha, clip=(-1., 1.))
        lo[~measured], hi[~measured] = pred.low, pred.high
    return lo, hi


def conformal_crossfit_grouped(points: np.ndarray, truths: np.ndarray, scales: np.ndarray,
                               group_labels: np.ndarray, alpha: float, *, k: int = 5,
                               min_bin: int = 20, seed: int = 0,
                               clip: tuple[float, float] = (-1.0, 1.0),
                               ) -> tuple[np.ndarray, np.ndarray]:
    """K-fold cross-fit Mondrian split-conformal intervals grouped by ``group_labels``.

    Like :func:`conformal_crossfit`, but the Mondrian partition is an arbitrary
    per-event label (e.g. rMATS event type, or an ``"event_type|support_bin"``
    composite) instead of the support bin. Each group's quantile is fit ONLY on the
    other folds (leakage-free); groups with fewer than ``min_bin`` training events
    fall back to the pooled global quantile, so the adaptive band never has fewer
    calibration points than the global constant band. ``clip`` bounds the interval
    ([-1, 1] for ΔPSI, [0, 1] for PSI).
    """
    check_clip(clip)
    aligned(points, truths, scales, group_labels)
    points, truths, scales = numeric(points, truths, scales)
    if len(group_labels) != len(points) or (scales < 0).any() or k < 2 or min_bin < 1:
        raise ValueError("Invalid groups, uncertainty or fold settings")
    n = points.size
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    gl = np.asarray(group_labels)
    low = np.empty(n)
    high = np.empty(n)
    for fi in range(k):
        test = folds[fi]
        train = np.concatenate([folds[g] for g in range(k) if g != fi])
        gq = conformal_quantile(
            nonconformity_scores(points[train], truths[train], scales[train]), alpha)
        qg: dict[object, float] = {}
        for b in np.unique(gl[train]):
            m = gl[train] == b
            if int(m.sum()) < min_bin:
                continue  # sparse group -> pooled global fallback (no leakage, no thin fit)
            qb = conformal_quantile(
                nonconformity_scores(points[train][m], truths[train][m], scales[train][m]), alpha)
            qg[b] = qb if np.isfinite(qb) else gq
        for i in test:
            qb = qg.get(gl[i], gq)
            if not np.isfinite(qb):
                qb = gq
            half = qb * max(scales[i], 1e-9)
            low[i] = float(np.clip(points[i] - half, clip[0], clip[1]))
            high[i] = float(np.clip(points[i] + half, clip[0], clip[1]))
    return low, high


def boundary_proximity(ec: EventCounts) -> float:
    """Closest-to-boundary group PSI: ``min`` over groups of ``min(psi, 1-psi)``.

    Uses the Jeffreys posterior mean per group from the (length-normalized)
    EventCounts. Small values flag near-0/near-1 (boundary) events, where a
    symmetric constant band is most likely to mis-cover.
    """
    psi_c = (ec.a_c + 0.5) / (ec.a_c + ec.b_c + 1.0)
    psi_t = (ec.a_t + 0.5) / (ec.a_t + ec.b_t + 1.0)
    return float(min(min(psi_c, 1.0 - psi_c), min(psi_t, 1.0 - psi_t)))


# ---------------------------------------------------------------------------
# Per-dataset head-to-head
# ---------------------------------------------------------------------------

NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95, 0.99)


def _stable_method_seed_offset(method_name: str, modulo: int = 1000) -> int:
    """Deterministic per-method seed offset, independent of Python hash salt."""
    digest = hashlib.blake2s(method_name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % modulo


def load_majiq_rows(tsv):
    """Keep source order across subsequent filtering and sorting."""
    with open(tsv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader((s for s in f if not s.startswith("#")), delimiter="\t", strict=True)
        if (not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames)
                or "_source_row" in reader.fieldnames):
            raise ValueError("Empty or ambiguous MAJIQ header")
        rows = []
        for i, row in enumerate(reader):
            if None in row or None in row.values():
                raise ValueError("Malformed MAJIQ row")
            row["_source_row"] = i
            rows.append(row)
        if not rows:
            raise ValueError("Empty MAJIQ export")
        return rows


def select_majiq(target, incl, kind, rows, g1, g2, *, event=None):
    """Require a supported inclusion junction on the same strand. Coordinates are 1-based."""
    strand = target.strand or target.sup_strand
    junctions = []
    start, end = target.exon_start, target.exon_end
    if event is not None:
        if strand and event.strand != strand:
            raise ValueError("Conflicting strand in matched event")
        strand = event.strand
        if _norm_chrom(event.chrom) != target.chrom:
            raise ValueError("Conflicting chromosome in matched event")
        junctions = [(event.upstream_ee, event.exon_start + 1),
                     (event.exon_end, event.downstream_es + 1)]
    elif target.has_structure:
        junctions = [(target.sup_up, target.sup_cs), (target.sup_ce, target.sup_down)]
    if kind == "junction":
        if incl is not None and target.inclusion and tuple(incl) != target.inclusion:
            raise ValueError("Inclusion junction detached from target")
        incl = target.inclusion or incl
        if incl is None:
            raise ValueError("Missing inclusion junction")
    elif kind != "exon":
        raise ValueError("Unknown MAJIQ match type")
    chosen = rank = None
    ambiguous = False
    for m in rows:
        if (_norm_chrom(m["seqid"]) != target.chrom or (strand and m["strand"] != strand)
                or str(m["is_intron"]).lower() not in {"false", "0"}):
            continue
        a,b = sorted((int(m["start"]), int(m["end"])))
        if kind == "exon":
            delta = max(abs(int(m["other_exon_start"]) - start),
                        abs(int(m["other_exon_end"]) - end))
        else:
            delta = max(abs(a-incl[0]), abs(b-incl[1]))
        if delta > (12 if kind == "junction" else 3):
            continue
        distance = min((max(abs(a-x),abs(b-y)) for x,y in junctions), default=delta)
        if distance > 3:
            continue
        counts = [float(m[f"{g}_raw_coverage"]) for g in (g1,g2)]
        if not all(0 <= x < math.inf for x in counts):
            raise ValueError("Invalid MAJIQ support")
        if sum(counts) == 0:
            continue
        if not (0 <= float(m["dpsi_std"]) < math.inf
                and all(0 <= float(m[f"{g}_raw_psi_mean"]) <= 1 for g in (g1,g2))):
            raise ValueError("Invalid MAJIQ estimate or uncertainty")
        # Within the endpoint tolerance the protocol ranks by combined coverage.
        score = -sum(counts)
        if rank is None or score < rank:
            chosen, rank, ambiguous = m, score, False
        elif score == rank and chosen != m:
            # Source and target LSVs can describe the same junction (Madd).
            # A conflicting record for the SAME LSV is not a legitimate tie.
            keys = ("start", "end", "event_type", "ref_exon_start", "ref_exon_end")
            if ("_source_row" not in chosen or "_source_row" not in m
                    or chosen["_source_row"] == m["_source_row"]
                    or all(chosen.get(k) == m.get(k) for k in keys)):
                ambiguous = True
            elif m["_source_row"] < chosen["_source_row"]:
                chosen = m
    if ambiguous:
        raise ValueError(f"Ambiguous MAJIQ junction for {target.gene}")
    return chosen


def source_digest(ev, swap_groups):
    """Bind predictions to coordinates, direction, effective lengths and replicate order."""
    data = [ev.chrom, ev.strand, ev.upstream_ee, ev.exon_start, ev.exon_end,
            ev.downstream_es, ev.inc_form_len, ev.skip_form_len,
            ev.ijc1, ev.sjc1, ev.ijc2, ev.sjc2, bool(swap_groups)]
    return hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()


def expected_digests(events, targets, swap_groups):
    result = []
    for target in targets:
        ev = match_event(target, events)
        if ev is not None:
            ec = event_counts(ev, swap_groups=swap_groups)
            if min(ec.a_c+ec.b_c, ec.a_t+ec.b_t) >= 1:
                result.append(source_digest(ev, swap_groups))
    return result


def bound_betas(path, digests, truth_path=None):
    """Accept permutations. Extra rows may only be unmeasured controls."""
    def table(p):
        rows = {}
        for row in _records(p):
            key = row["key"]
            if (not key.startswith("ev") or not key[2:].isdecimal()
                    or key != f"ev{int(key[2:])}" or key in rows):
                raise ValueError("Duplicate or noncanonical betAS key")
            if not row.get("source_sha256"):
                raise ValueError("Unbound betAS file. Regenerate counts, truth and R intervals")
            rows[key] = row
        if set(rows) != {f"ev{i}" for i in range(len(rows))}:
            raise ValueError("Incomplete betAS key set")
        return rows

    intervals = table(path)
    if truth_path is not None:
        labels = table(truth_path)
        if intervals.keys() != labels.keys():
            raise ValueError("Different sets of betAS and truth keys")
        for k, r in intervals.items():
            if r["source_sha256"] != labels[k]["source_sha256"]:
                raise ValueError("Different count tables in intervals and labels")
            r["truth"] = labels[k]["truth"]
    index = {row["source_sha256"]: row for row in intervals.values()}
    if len(index) != len(intervals):
        raise ValueError("Duplicate betAS event digest")
    order = ([intervals[f"ev{i}"]["source_sha256"] for i in range(len(intervals))]
             if digests is None else list(digests))
    if (not order or len(set(order)) != len(order) or not set(order) <= index.keys()
            or any(index[k].get("is_positive") != "0" for k in index.keys()-set(order))):
        raise ValueError("betAS contrast, event set or counts differ")
    result = [index[k] for k in order]
    for r in result:
        if not (-1 <= float(r["low_0.95"]) <= float(r["high_0.95"]) <= 1
                and -1 <= float(r["dpsi_mean"]) <= 1
                and 0 <= float(r["dpsi_std"]) < math.inf):
            raise ValueError("Invalid betAS estimates")
    return result


def _load_betas_intervals(path: str, n: int, *, digests=None) -> dict[str, tuple]:
    """Load real-betAS intervals (from run_betas.R) keyed by row order ev0..ev{n-1}.

    Returns {level: (lows[n], highs[n], means[n])}. The TSV must contain exactly
    the expected row-order keys. Missing rows used to be filled with vacuous
    [-1, 1] intervals, which silently inflated coverage; fail fast instead.
    """
    rows: dict[int, dict] = {}
    with open(path) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            key = row.get("key", "")
            if not key.startswith("ev"):
                raise ValueError(f"Invalid betAS interval key {key!r} in {path}; expected evN.")
            try:
                idx = int(key[2:])  # "ev123" -> 123
            except ValueError as exc:
                raise ValueError(
                    f"Invalid betAS interval key {key!r} in {path}; expected evN."
                ) from exc
            if key != f"ev{idx}":
                raise ValueError("Noncanonical betAS key")
            if idx in rows:
                raise ValueError(
                    f"Duplicate betAS interval row {key!r} in {path}; row-order alignment failed."
                )
            rows[idx] = row
    if digests is not None:
        rows = dict(enumerate(bound_betas(path, digests)))
    expected = set(range(n))
    found = set(rows)
    missing = sorted(expected - found)
    extra = sorted(found - expected)
    if missing or extra:
        parts = []
        if missing:
            preview = ", ".join(f"ev{i}" for i in missing[:5])
            suffix = "..." if len(missing) > 5 else ""
            parts.append(f"missing betAS interval rows: {preview}{suffix}")
        if extra:
            preview = ", ".join(f"ev{i}" for i in extra[:5])
            suffix = "..." if len(extra) > 5 else ""
            parts.append(f"unexpected betAS interval rows: {preview}{suffix}")
        raise ValueError(
            f"betAS interval row-order alignment failed for {path}: expected ev0..ev{n - 1}; "
            + "; ".join(parts)
        )
    out: dict[str, tuple] = {}
    for lvl in NOMINAL_LEVELS:
        lo = np.empty(n)
        hi = np.empty(n)
        mean = np.empty(n)
        for i in range(n):
            r = rows[i]
            lo[i] = float(r[f"low_{lvl:.2f}"])
            hi[i] = float(r[f"high_{lvl:.2f}"])
            mean[i] = float(r["dpsi_mean"])
        if not (np.isfinite([lo, hi, mean]).all() and (lo <= hi).all()
                and (lo >= -1).all() and (hi <= 1).all() and (np.abs(mean) <= 1).all()):
            raise ValueError(f"Invalid betAS interval or center at {lvl}")
        out[f"{lvl:.2f}"] = (lo, hi, mean)
    return out


def run_dataset(rmats_se_path: str, validated_tsv: str | None, failed_tsv: str | None,
                name: str, *, seed: int = 7, betas_tsv: str | None = None,
                swap_groups: bool = False,
                targets: list[Target] | None = None) -> dict:
    events = parse_se_table(rmats_se_path)
    if targets is None:
        targets = load_targets(validated_tsv, failed_tsv)

    rng = np.random.default_rng(seed)
    rows = []
    unmatched = 0
    for t in targets:
        ev = match_event(t, events)
        if ev is None:
            unmatched += 1
            continue
        ec = event_counts(ev, normalize=True, swap_groups=swap_groups)
        ec_raw = event_counts(ev, normalize=False, swap_groups=swap_groups)
        # Skip events with no usable support in either group.
        if (ec.a_c + ec.b_c) < 1 or (ec.a_t + ec.b_t) < 1:
            continue
        bj_mean, bj_std, _, _ = beta_interval(ec, 0.05, 0.5, rng)
        raw_mean, _, _, _ = beta_interval(ec_raw, 0.05, 0.5, rng)
        rows.append({
            "gene": t.gene, "chrom": t.chrom,
            "truth": t.dpsi_rtpcr if t.is_positive else math.nan, "is_positive": t.is_positive,
            "ec": ec, "ec_raw": ec_raw, "digest": source_digest(ev, swap_groups),
            "support": ec.total_support,
            "bj_mean": bj_mean, "bj_std": bj_std, "raw_mean": raw_mean,
        })

    n = len(rows)
    truths = np.array([r["truth"] for r in rows])
    labels = np.array([1 if r["is_positive"] else 0 for r in rows])
    measured = np.flatnonzero(labels)
    if not measured.size or not np.isfinite(truths[measured]).all():
        raise ValueError("No matched numerical endpoint or missing positive truth")
    supports = np.array([r["support"] for r in rows])
    points = np.array([r["bj_mean"] for r in rows])
    scales = np.maximum(np.array([r["bj_std"] for r in rows]), 1e-6)

    # Optionally load REAL betAS intervals (per-event evN keyed by row order).
    betas_real = _load_betas_intervals(betas_tsv, n, digests=[r["digest"] for r in rows]) if betas_tsv else None
    betas_label = "betAS(real)" if betas_real else "betAS"

    # Parametric methods: build intervals at every nominal level.
    methods_param = {
        "rMATS-perRep": ("rmats", None),
        betas_label: ("beta", 0.0),
        "BRAID-Jeffreys": ("beta", 0.5),
    }
    results: dict[str, dict] = {}

    for mname, (kind, jeff) in methods_param.items():
        is_betas = mname == betas_label
        per_level = {}
        # one rng per method for reproducibility
        mrng = np.random.default_rng(seed + _stable_method_seed_offset(mname))
        for lvl in NOMINAL_LEVELS:
            a = 1.0 - lvl
            if is_betas and betas_real is not None:
                lows, highs, means = betas_real[f"{lvl:.2f}"]
            else:
                lows = np.empty(n)
                highs = np.empty(n)
                means = np.empty(n)
                for i, r in enumerate(rows):
                    if kind == "rmats":
                        m, _s, lo, hi = rmats_interval(r["ec"], a)
                    else:
                        m, _s, lo, hi = beta_interval(r["ec"], a, jeff, mrng)
                    lows[i], highs[i], means[i] = lo, hi, m
            cov = float(np.mean((truths[measured] >= lows[measured]) & (truths[measured] <= highs[measured])))
            width = float(np.mean(highs[measured] - lows[measured]))
            iscore = float(np.mean([
                interval_score(truths[i], lows[i], highs[i], a) for i in measured]))
            per_level[f"{lvl:.2f}"] = {"coverage": cov, "width": width,
                                       "interval_score": iscore}
            if abs(lvl - 0.95) < 1e-9:
                # Keep detection and coverage on the same Monte Carlo draw.
                means95 = means.copy()
                excl = (lows > 0) | (highs < 0)
        results[mname] = _finalize(mname, per_level, means95, excl, truths, labels, scales)

    # Conformal variants (cross-fit, honest held-out). All share the BRAID-Jeffreys
    # point estimate; they differ only in the nonconformity SCALE:
    #   - "BRAID-conformal"     : sigma = posterior std (BRAID's production scale).
    #   - "BRAID-conformal-abs" : sigma = 1 (absolute-residual conformal). Motivated
    #     by the empirical finding that real ΔPSI-vs-RT-PCR error is platform-
    #     dominated (nearly independent of read depth / posterior std), so a
    #     constant-width schedule is better calibrated per support bin and sharper.
    for cname, cscale in (("BRAID-conformal", scales),
                          ("BRAID-conformal-abs", np.ones(n))):
        per_level_c = {}
        excl_c = np.empty(n, dtype=bool)
        for lvl in NOMINAL_LEVELS:
            a = 1.0 - lvl
            lows, highs = mixed_crossfit(points, truths, cscale, supports, a, seed=seed)
            cov = float(np.mean((truths[measured] >= lows[measured]) & (truths[measured] <= highs[measured])))
            width = float(np.mean(highs[measured] - lows[measured]))
            iscore = float(np.mean([
                interval_score(truths[i], lows[i], highs[i], a) for i in measured]))
            per_level_c[f"{lvl:.2f}"] = {"coverage": cov, "width": width,
                                         "interval_score": iscore}
            if abs(lvl - 0.95) < 1e-9:
                excl_c = (lows > 0) | (highs < 0)
        results[cname] = _finalize(
            cname, per_level_c, points, excl_c, truths, labels, scales)

    # Length-normalization bias diagnostic (raw vs normalized point estimate).
    raw_means = np.array([r["raw_mean"] for r in rows])
    norm_rmse = float(np.sqrt(np.mean((points[measured] - truths[measured]) ** 2)))
    raw_rmse = float(np.sqrt(np.mean((raw_means[measured] - truths[measured]) ** 2)))

    return {
        "dataset": name,
        "n_targets": len(targets),
        "n_matched": n,
        "n_measured": int(measured.size),
        "n_unmatched": unmatched,
        "n_positive": int(labels.sum()),
        "n_negative": int((labels == 0).sum()),
        "methods": results,
        "length_norm_diagnostic": {
            "braid_jeffreys_normalized_rmse_vs_rtpcr": norm_rmse,
            "braid_jeffreys_raw_rmse_vs_rtpcr": raw_rmse,
        },
    }


def _finalize(mname: str, per_level: dict, means95: np.ndarray, excl: np.ndarray,
              truths: np.ndarray, labels: np.ndarray, scales: np.ndarray) -> dict:
    pos = labels == 1
    neg = labels == 0
    sens = float(np.mean(excl[pos])) if pos.any() else float("nan")
    fpr = float(np.mean(excl[neg])) if neg.any() else float("nan")
    # direction accuracy on clear positives (|truth| > 0.05)
    clear = pos & (np.abs(truths) > 0.05)
    diracc = float(np.mean(np.sign(means95[clear]) == np.sign(truths[clear]))) \
        if clear.any() else float("nan")
    rmse = float(np.sqrt(np.mean((means95[pos] - truths[pos]) ** 2)))
    det_score = np.abs(means95) / np.maximum(scales, 1e-6)
    det_auc = auc(det_score, labels)
    return {
        "per_level": per_level,
        "coverage95": per_level["0.95"]["coverage"],
        "width95": per_level["0.95"]["width"],
        "interval_score95": per_level["0.95"]["interval_score"],
        "rmse_point": rmse,
        "direction_acc": diracc,
        "sensitivity95": sens,
        "fpr95": fpr,
        "detection_auc": det_auc,
    }


def _fmt(x: float, w: int = 7, p: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return f"{'NA':>{w}}"
    return f"{x:>{w}.{p}f}"


def print_report(res: dict) -> None:
    d = res
    print(f"\n{'='*92}")
    print(f"HEAD-TO-HEAD ΔPSI coverage vs RT-PCR  —  {d['dataset']}")
    print(f"  matched {d['n_matched']}/{d['n_targets']} targets "
          f"({d['n_positive']} positive, {d['n_negative']} negative); "
          f"unmatched={d['n_unmatched']}")
    print(f"  quantitative outcomes n={d['n_measured']}")
    diag = d["length_norm_diagnostic"]
    print(f"  length-norm diagnostic: ΔPSI RMSE vs RT-PCR — "
          f"normalized={diag['braid_jeffreys_normalized_rmse_vs_rtpcr']:.3f}  "
          f"raw={diag['braid_jeffreys_raw_rmse_vs_rtpcr']:.3f}")
    print(f"{'-'*92}")
    print(f"{'method':<17}{'cov@95':>8}{'width95':>9}{'iscore95':>10}"
          f"{'pt-RMSE':>9}{'dir-acc':>9}{'sens95':>8}{'fpr95':>8}{'detAUC':>8}")
    print(f"{'-'*92}")
    for m, r in d["methods"].items():
        print(f"{m:<17}{_fmt(r['coverage95'],8)}{_fmt(r['width95'],9)}"
              f"{_fmt(r['interval_score95'],10)}{_fmt(r['rmse_point'],9)}"
              f"{_fmt(r['direction_acc'],9)}{_fmt(r['sensitivity95'],8)}"
              f"{_fmt(r['fpr95'],8)}{_fmt(r['detection_auc'],8)}")
    print(f"{'-'*92}")
    print("calibration (empirical coverage at each nominal level):")
    print(f"{'method':<17}" + "".join(f"{f'{lv:.2f}':>9}" for lv in NOMINAL_LEVELS))
    for m, r in d["methods"].items():
        print(f"{m:<17}" + "".join(
            _fmt(r['per_level'][f'{lv:.2f}']['coverage'], 9) for lv in NOMINAL_LEVELS))
    print(f"{'='*92}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rmats-se", required=True, help="rMATS SE.MATS.JC(EC).txt")
    ap.add_argument("--validated", default=None, help="validated_events.tsv (positives)")
    ap.add_argument("--failed", default=None, help="failed_events.tsv (negatives)")
    ap.add_argument("--circadian-tsv", default=None,
                    help="junction-based circadian positives TSV (alt to --validated)")
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--betas-tsv", default=None,
                    help="optional real-betAS output to substitute (gene\\tdpsi\\tlow\\thigh)")
    ap.add_argument("--swap-groups", action="store_true",
                    help="orient ΔPSI as sample_2 - sample_1 (RT-PCR convention "
                         "when rMATS b1=control, b2=treatment, e.g. TRA2)")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    targets = None
    if args.circadian_tsv:
        targets = load_circadian_targets(args.circadian_tsv)
    res = run_dataset(args.rmats_se, args.validated, args.failed, args.name,
                      seed=args.seed, betas_tsv=args.betas_tsv,
                      swap_groups=args.swap_groups, targets=targets)
    print_report(res)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(_json_safe(res), f, indent=2, default=str, allow_nan=False)
        print(f"\nwrote {args.out_json}")


if __name__ == "__main__":
    main()
