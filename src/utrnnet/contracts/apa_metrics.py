"""Authoritative APA Metric Definition Registry and Semantic Validation Gate.

This module enforces mathematical consistency and epistemic provenance for alternative
polyadenylation (APA) metrics across UTRNNet, preventing sign inversions and ambiguous
naming collisions between rank-based Shortening Index (SI), fixed-basis genomic
magnetization, and proximal PAS fractions.

References:
    - Fabrizio Corzini Master's Thesis (2024): Multisite Shortening Index:
      SI = \\sum_{i=1}^N p_i \\frac{i - 1}{N - 1}, where i=1 is proximal (SI=0) and i=N is distal (SI=1).
    - scPolASeq_downstream/src/scpolaseq_downstream/apa.py@365c072: Rank-based SI,
      bipolar fixed-basis genomic magnetization [-1, 1], and entropy.
    - martings/scpolaseq_utrnet@0028b73 (docs/contracts/APA_METRIC_REGISTRY.md).
    - UTRNNet Issue #2 (reconciled cross-repository contract, including explicit
      `shortening_index_log2_contrast` for pairwise log2 proximal/distal odds contrasts).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import numpy as np


MetricOrientation = Literal[
    "distal_high_proximal_low",    # 0 = 100% proximal (shorter), 1 = 100% distal (longer)
    "proximal_high_distal_low",    # 1 = 100% proximal (shorter), 0 = 100% distal (longer)
    "symmetric_bipolar",           # -1 = 100% proximal, +1 = 100% distal
    "dispersion_entropy",          # >= 0, measures usage diversity across sites
]

MetricBasis = Literal[
    "rank_order",                  # Discrete ordinal rank (0, 1, ..., N-1)
    "genomic_distance",            # Physical nucleotide distance in a shared reference basis
    "single_site_fraction",        # Isolated usage fraction of a single PAS
    "information_theory",          # Shannon entropy in bits or normalized
]


@dataclass(frozen=True)
class APAMetricDefinition:
    """Rigorous metadata definition for an APA metric."""

    metric_name: str
    version: str
    formula_latex: str
    orientation: MetricOrientation
    basis: MetricBasis
    range_min: float
    range_max: float
    strand_aware: bool
    description: str
    contrast_interpretation: str
    provenance: str


APA_METRIC_REGISTRY: dict[str, APAMetricDefinition] = {
    "shortening_index": APAMetricDefinition(
        metric_name="shortening_index",
        version="scpolaseq_downstream_apa_v1.0",
        formula_latex=r"SI = \sum_{i=1}^N p_i \frac{i - 1}{N - 1}",
        orientation="distal_high_proximal_low",
        basis="rank_order",
        range_min=0.0,
        range_max=1.0,
        strand_aware=True,
        description=(
            "Rank-weighted distal usage index. PAS are ordered from proximal (i=1) to distal (i=N). "
            "Values near 0 indicate predominant proximal PAS usage (shorter 3'UTRs). "
            "Values near 1 indicate predominant distal PAS usage (longer 3'UTRs)."
        ),
        contrast_interpretation=(
            "Delta SI = SI_A - SI_B. A positive Delta SI indicates relatively more distal usage "
            "(lengthening) in condition A compared to B; a negative Delta SI indicates relatively "
            "more proximal usage (shortening) in condition A compared to B."
        ),
        provenance="scPolASeq_downstream/src/scpolaseq_downstream/apa.py@365c072; scpolaseq_utrnet@0028b73; Corzini Thesis (2024)",
    ),
    "shortening_index_log2_contrast": APAMetricDefinition(
        metric_name="shortening_index_log2_contrast",
        version="utrnnet_log2_ratio_contrast_v1.0",
        formula_latex=r"SI_{\log_2} = \log_2\left(\frac{(p_{prox,target}+\epsilon)/(p_{dist,target}+\epsilon)}{(p_{prox,ref}+\epsilon)/(p_{dist,ref}+\epsilon)}\right)",
        orientation="proximal_high_distal_low",
        basis="single_site_fraction",
        range_min=float("-inf"),
        range_max=float("inf"),
        strand_aware=True,
        description=(
            "Pairwise log2 fold change in proximal-to-distal usage ratio between target and reference states. "
            "Positive values indicate relative shortening in target vs reference; negative values indicate relative lengthening. "
            "Distinct from single-condition canonical `shortening_index` in [0, 1]."
        ),
        contrast_interpretation=(
            "Positive SI_log2 indicates a higher proximal-to-distal usage ratio in the target state than "
            "the reference state (shortening); negative SI_log2 indicates a lower ratio (lengthening)."
        ),
        provenance="UTRNNet Issue #2 (explicit log2 ratio contrast metric)",
    ),
    "proximal_pas_fraction": APAMetricDefinition(
        metric_name="proximal_pas_fraction",
        version="sierra_proximal_fraction_v1.0",
        formula_latex=r"p_{proximal} = \frac{\text{UMI}_{proximal}}{\sum_i \text{UMI}_i}",
        orientation="proximal_high_distal_low",
        basis="single_site_fraction",
        range_min=0.0,
        range_max=1.0,
        strand_aware=True,
        description=(
            "Usage proportion of the most proximal (5'-most) cleavage site. "
            "Values near 1 indicate high proximal site usage (shortening)."
        ),
        contrast_interpretation=(
            "Delta = p_A - p_B. A positive delta indicates higher proximal site usage (shortening) "
            "in condition A compared to B."
        ),
        provenance="scPolASeq Sierra PAS proportion",
    ),
    "magnetization_genomic": APAMetricDefinition(
        metric_name="magnetization_genomic",
        version="scpolaseq_downstream_apa_v1.0",
        formula_latex=r"M_{genomic} = \sum_i p_i (2 x_i^{genomic} - 1)",
        orientation="symmetric_bipolar",
        basis="genomic_distance",
        range_min=-1.0,
        range_max=1.0,
        strand_aware=True,
        description=(
            "Fixed-basis genomic magnetization. Each site is placed at fractional genomic position "
            "x_i in [0, 1] across the gene's global coordinate span, mapped to spin d_i = 2*x_i - 1. "
            "Values near -1 indicate proximal usage; values near +1 indicate distal usage."
        ),
        contrast_interpretation=(
            "Delta M = M_A - M_B. Positive Delta M indicates a shift toward distal genomic coordinates in A."
        ),
        provenance="scPolASeq_downstream/src/scpolaseq_downstream/apa.py@365c072; scpolaseq_utrnet@0028b73",
    ),
    "magnetization_rank": APAMetricDefinition(
        metric_name="magnetization_rank",
        version="scpolaseq_downstream_apa_v1.0",
        formula_latex=r"M_{rank} = 2 \cdot SI - 1",
        orientation="symmetric_bipolar",
        basis="rank_order",
        range_min=-1.0,
        range_max=1.0,
        strand_aware=True,
        description=(
            "Bipolar rank magnetization. Linear transformation of Shortening Index from [0, 1] to [-1, 1]."
        ),
        contrast_interpretation=(
            "Delta M_rank = 2 * Delta SI. Preserves the exact sign of Delta SI."
        ),
        provenance="scPolASeq_downstream/src/scpolaseq_downstream/apa.py",
    ),
    "apa_entropy": APAMetricDefinition(
        metric_name="apa_entropy",
        version="scpolaseq_downstream_apa_v1.0",
        formula_latex=r"H = -\sum_i p_i \log_2(p_i)",
        orientation="dispersion_entropy",
        basis="information_theory",
        range_min=0.0,
        range_max=float("inf"),
        strand_aware=False,
        description=(
            "Shannon entropy of PAS usage distribution, quantifying usage dispersion across multiple cleavage sites."
        ),
        contrast_interpretation=(
            "Delta H = H_A - H_B. Positive Delta H indicates higher polyadenylation site diversity in A."
        ),
        provenance="scPolASeq_downstream/src/scpolaseq_downstream/apa.py",
    ),
}


def compute_strand_ordered_pas(
    pas_records: list[dict[str, Any]],
    strand: str,
) -> list[dict[str, Any]]:
    """Sort PAS records from proximal (5') to distal (3') respecting genomic strand.

    For '+' strand genes: transcription goes from smaller start_coord to larger start_coord.
    Proximal is min start_coord; distal is max start_coord.

    For '-' strand genes: transcription goes from larger start_coord to smaller start_coord.
    Proximal is max start_coord; distal is min start_coord.
    """
    if strand not in ("+", "-"):
        raise ValueError(f"Strand must be '+' or '-', got {strand!r}")

    # Key function: on '+' strand, order_coord = +start_coord; on '-' strand, order_coord = -start_coord
    def _order_key(item: dict[str, Any]) -> float:
        coord = float(item["start_coord"])
        return coord if strand == "+" else -coord

    return sorted(pas_records, key=_order_key)


def compute_rank_shortening_index(
    pas_records: list[dict[str, Any]],
    strand: str,
) -> float:
    """Compute canonical multisite Shortening Index (`shortening_index`).

    SI = sum_i [p_i * (i - 1) / (N - 1)]
    Proximal site has rank 0 -> weight 0.0.
    Distal site has rank N-1 -> weight 1.0.

    Returns float in [0.0, 1.0].
    """
    ordered = compute_strand_ordered_pas(pas_records, strand)
    n_sites = len(ordered)
    if n_sites == 0:
        raise ValueError("Cannot compute SI on empty PAS list")
    if n_sites == 1:
        return 0.0  # Single site has no alternative choice; proximal by definition

    total_umi = sum(float(p.get("umi_sum", p.get("pas_proportion", 0.0))) for p in ordered)
    if total_umi <= 0.0:
        raise ValueError("Total UMI count or proportion sum must be > 0")

    si_sum = 0.0
    for rank, p in enumerate(ordered):
        val = float(p.get("umi_sum", p.get("pas_proportion", 0.0)))
        p_i = val / total_umi
        r_i = float(rank) / float(n_sites - 1)
        si_sum += p_i * r_i

    return float(np.round(si_sum, 5))


def compute_shortening_index_contrast(
    target_proximal: float,
    target_distal: float,
    reference_proximal: float,
    reference_distal: float,
    *,
    pseudocount: float = 1e-8,
) -> float:
    """Compute `shortening_index_log2_contrast`: log2 fold change of proximal-to-distal usage ratios."""
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError("pseudocount must be finite and > 0")
    values = (target_proximal, target_distal, reference_proximal, reference_distal)
    if any(not np.isfinite(v) or v < 0 for v in values):
        raise ValueError("PAS usage values must be finite and non-negative")
    target_ratio = (target_proximal + pseudocount) / (target_distal + pseudocount)
    reference_ratio = (reference_proximal + pseudocount) / (reference_distal + pseudocount)
    return float(np.log2(target_ratio / reference_ratio))


def compute_fixed_basis_genomic_magnetization(
    pas_records: list[dict[str, Any]],
    strand: str,
    ref_min_genomic: float,
    ref_max_genomic: float,
) -> float:
    """Compute Fixed-Basis Genomic Magnetization (M_genomic).

    M_genomic = sum_i [p_i * (2 * x_i^{genomic} - 1)]
    where x_i^{genomic} = (order_coord - ref_start) / ref_span in [0, 1]
    along the strand-oriented reference coordinate span.

    Returns float in [-1.0, 1.0].
    """
    if ref_max_genomic < ref_min_genomic:
        raise ValueError(f"ref_max ({ref_max_genomic}) must be >= ref_min ({ref_min_genomic})")

    ordered = compute_strand_ordered_pas(pas_records, strand)
    if not ordered:
        raise ValueError("Cannot compute genomic magnetization on empty PAS list")

    total_umi = sum(float(p.get("umi_sum", p.get("pas_proportion", 0.0))) for p in ordered)
    if total_umi <= 0.0:
        raise ValueError("Total UMI count or proportion sum must be > 0")

    # Reference coordinate bounds in strand-oriented space
    if strand == "+":
        ref_start = ref_min_genomic
        ref_span = ref_max_genomic - ref_min_genomic
    else:
        # On '-' strand, proximal is max coord, distal is min coord
        ref_start = -ref_max_genomic
        ref_span = ref_max_genomic - ref_min_genomic

    m_sum = 0.0
    for p in ordered:
        coord = float(p["start_coord"])
        if coord < ref_min_genomic or coord > ref_max_genomic:
            raise ValueError(f"PAS coordinate {coord} lies outside the fixed reference span")
        order_coord = coord if strand == "+" else -coord
        val = float(p.get("umi_sum", p.get("pas_proportion", 0.0)))
        p_i = val / total_umi
        if ref_span == 0.0:
            x_gen = 0.5
        else:
            x_gen = (order_coord - ref_start) / ref_span
        d_gen = 2.0 * x_gen - 1.0
        m_sum += p_i * d_gen

    return float(np.round(m_sum, 5))


def validate_apa_metric_semantics(
    metric_name: str,
    value: float | None,
    *,
    expected_orientation: str | None = None,
    allow_unregistered: bool = False,
) -> bool:
    """Validation gate rejecting ambiguously defined or out-of-range APA metrics.

    Ensures downstream GNN training, edge construction, and Gemma evidence packets
    never conflate proximal fractions with rank-based SI.
    """
    if metric_name not in APA_METRIC_REGISTRY:
        if allow_unregistered:
            return True
        raise KeyError(
            f"Unrecognized APA metric {metric_name!r}. Must be registered in APA_METRIC_REGISTRY: "
            f"{list(APA_METRIC_REGISTRY.keys())}"
        )

    defn = APA_METRIC_REGISTRY[metric_name]

    if expected_orientation is not None and defn.orientation != expected_orientation:
        raise ValueError(
            f"Metric {metric_name!r} has orientation {defn.orientation!r}, but caller expected "
            f"{expected_orientation!r}. Conflating these would invert downstream contrast interpretations!"
        )

    if value is not None:
        if not np.isfinite(value):
            raise ValueError(f"Metric {metric_name!r} value is non-finite: {value}")
        if value < (defn.range_min - 1e-4) or value > (defn.range_max + 1e-4):
            raise ValueError(
                f"Metric {metric_name!r} value {value} is out of expected theoretical bounds "
                f"[{defn.range_min}, {defn.range_max}] for definition {defn.version!r}."
            )

    return True
