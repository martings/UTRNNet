"""Tests for APA metric semantic consistency, strand-aware ordering, and registry validation gate."""
from __future__ import annotations

import pytest

from utrnnet.contracts.apa_metrics import (
    APA_METRIC_REGISTRY,
    compute_fixed_basis_genomic_magnetization,
    compute_rank_shortening_index,
    compute_shortening_index_contrast,
    compute_strand_ordered_pas,
    validate_apa_metric_semantics,
)


def test_strand_aware_pas_ordering_two_sites_positive_strand():
    # On '+' strand: smaller start_coord is proximal, larger is distal
    pas = [
        {"start_coord": 5000, "umi_sum": 30, "site_id": "pas_distal"},
        {"start_coord": 1000, "umi_sum": 70, "site_id": "pas_proximal"},
    ]
    ordered = compute_strand_ordered_pas(pas, strand="+")
    assert ordered[0]["site_id"] == "pas_proximal"
    assert ordered[1]["site_id"] == "pas_distal"

    # SI = 0.70 * 0 + 0.30 * 1 = 0.30
    si = compute_rank_shortening_index(pas, strand="+")
    assert abs(si - 0.30) < 1e-4


def test_strand_aware_pas_ordering_two_sites_negative_strand():
    # On '-' strand: larger start_coord is proximal (5'), smaller is distal (3')
    pas = [
        {"start_coord": 1000, "umi_sum": 30, "site_id": "pas_distal"},
        {"start_coord": 5000, "umi_sum": 70, "site_id": "pas_proximal"},
    ]
    ordered = compute_strand_ordered_pas(pas, strand="-")
    assert ordered[0]["site_id"] == "pas_proximal"
    assert ordered[1]["site_id"] == "pas_distal"

    # SI = 0.70 * 0 + 0.30 * 1 = 0.30
    si = compute_rank_shortening_index(pas, strand="-")
    assert abs(si - 0.30) < 1e-4


def test_three_sites_multisite_shortening_index_both_strands():
    # 3 sites on '+' strand: coords 1000, 2500, 5000
    # Ranks: 0 (1000), 1 (2500), 2 (5000)
    # Weights: r_0 = 0.0, r_1 = 0.5, r_2 = 1.0
    pas_plus = [
        {"start_coord": 2500, "umi_sum": 40},
        {"start_coord": 5000, "umi_sum": 10},
        {"start_coord": 1000, "umi_sum": 50},
    ]
    # Total UMI = 100.
    # SI = 0.50 * 0.0 + 0.40 * 0.5 + 0.10 * 1.0 = 0.0 + 0.20 + 0.10 = 0.30
    si_plus = compute_rank_shortening_index(pas_plus, strand="+")
    assert abs(si_plus - 0.30) < 1e-4

    # 3 sites on '-' strand: coords 5000 (proximal), 3500 (middle), 1000 (distal)
    pas_minus = [
        {"start_coord": 3500, "umi_sum": 40},
        {"start_coord": 1000, "umi_sum": 10},
        {"start_coord": 5000, "umi_sum": 50},
    ]
    si_minus = compute_rank_shortening_index(pas_minus, strand="-")
    assert abs(si_minus - 0.30) < 1e-4


def test_pure_proximal_and_pure_distal_boundary_conditions():
    # 100% proximal -> SI = 0.0
    pas_prox_only = [
        {"start_coord": 100, "umi_sum": 100},
        {"start_coord": 500, "umi_sum": 0},
    ]
    assert compute_rank_shortening_index(pas_prox_only, strand="+") == 0.0

    # 100% distal -> SI = 1.0
    pas_dist_only = [
        {"start_coord": 100, "umi_sum": 0},
        {"start_coord": 500, "umi_sum": 100},
    ]
    assert compute_rank_shortening_index(pas_dist_only, strand="+") == 1.0


def test_contrast_direction_a_minus_b():
    # Condition A: mostly distal (longer 3'UTR)
    cond_a = [
        {"start_coord": 1000, "umi_sum": 20},
        {"start_coord": 5000, "umi_sum": 80},
    ]
    # Condition B: mostly proximal (shorter 3'UTR)
    cond_b = [
        {"start_coord": 1000, "umi_sum": 80},
        {"start_coord": 5000, "umi_sum": 20},
    ]

    si_a = compute_rank_shortening_index(cond_a, strand="+")
    si_b = compute_rank_shortening_index(cond_b, strand="+")

    assert si_a == 0.80
    assert si_b == 0.20

    delta_si = si_a - si_b
    assert delta_si == pytest.approx(0.60)
    # Positive delta SI means A is more distal than B (lengthening in A vs B)
    assert delta_si > 0


def test_shortening_index_is_proximal_distal_log_ratio_contrast():
    si_log2 = compute_shortening_index_contrast(0.8, 0.2, 0.2, 0.8)
    assert si_log2 == pytest.approx(4.0)
    assert compute_shortening_index_contrast(0.2, 0.8, 0.8, 0.2) == pytest.approx(-4.0)
    assert APA_METRIC_REGISTRY["shortening_index_log2_contrast"].basis == "single_site_fraction"
    assert APA_METRIC_REGISTRY["shortening_index_log2_contrast"].orientation == "proximal_high_distal_low"
    assert APA_METRIC_REGISTRY["shortening_index"].basis == "rank_order"
    assert APA_METRIC_REGISTRY["shortening_index"].orientation == "distal_high_proximal_low"


def test_genomic_magnetization_mathematically_distinct_from_rank_si():
    # In rank-based SI, PAS rank is uniformly spaced: 0, 0.5, 1.0.
    # But physically in the genome, site 2 might be at coord 1050 (almost identical to site 1 at 1000),
    # while site 3 is at 5000.
    pas_clustered = [
        {"start_coord": 1000, "umi_sum": 0},
        {"start_coord": 1050, "umi_sum": 100},  # middle site gets all counts
        {"start_coord": 5000, "umi_sum": 0},
    ]
    # Rank SI uses r_1 = 0.5 -> SI = 0.50
    si = compute_rank_shortening_index(pas_clustered, strand="+")
    assert abs(si - 0.50) < 1e-4

    # Fixed-basis genomic magnetization:
    # span is 1000 to 5000 (span = 4000)
    # site 2 is at (1050 - 1000) / 4000 = 50 / 4000 = 0.0125
    # d_genomic = 2 * 0.0125 - 1 = -0.975 (strongly proximal!)
    m_gen = compute_fixed_basis_genomic_magnetization(
        pas_clustered, strand="+", ref_min_genomic=1000, ref_max_genomic=5000
    )
    assert abs(m_gen - (-0.975)) < 1e-4
    # Confirms that rank SI and genomic magnetization are mathematically distinct!
    assert si != m_gen

    # Coordinates outside the supplied fixed reference span must raise
    with pytest.raises(ValueError, match="outside the fixed reference span"):
        compute_fixed_basis_genomic_magnetization(
            pas_clustered, strand="+", ref_min_genomic=1100, ref_max_genomic=5000
        )


def test_validation_gate_rejects_orientation_mismatch_and_unregistered_metric():
    # Canonical shortening_index has orientation "distal_high_proximal_low" in [0, 1]
    assert validate_apa_metric_semantics("shortening_index", 0.45)

    # Attempting to treat shortening_index as proximal_high_distal_low must be rejected
    with pytest.raises(ValueError, match="orientation"):
        validate_apa_metric_semantics(
            "shortening_index", 0.45, expected_orientation="proximal_high_distal_low"
        )

    # Out of range values rejected for canonical shortening_index
    with pytest.raises(ValueError, match="theoretical bounds"):
        validate_apa_metric_semantics("shortening_index", 1.5)

    # Explicit log2 ratio contrast metric accepts unbounded values and proximal_high_distal_low orientation
    assert validate_apa_metric_semantics(
        "shortening_index_log2_contrast", 4.0, expected_orientation="proximal_high_distal_low"
    )

    # Bipolar fixed-basis genomic magnetization accepts [-1, 1] and symmetric_bipolar orientation
    assert validate_apa_metric_semantics(
        "magnetization_genomic", -0.975, expected_orientation="symmetric_bipolar"
    )
    with pytest.raises(ValueError, match="theoretical bounds"):
        validate_apa_metric_semantics("magnetization_genomic", 1.5)

    # Unregistered metric rejected unless explicitly allowed
    with pytest.raises(KeyError, match="Unrecognized APA metric"):
        validate_apa_metric_semantics("arbitrary_unknown_metric", 0.5)

    assert validate_apa_metric_semantics("arbitrary_unknown_metric", 0.5, allow_unregistered=True)


def test_v02_simplex_ipa_and_extended3p_metrics():
    from utrnnet.contracts import (
        APA_METRIC_REGISTRY,
        derive_apa_metrics_from_simplex,
    )

    for key in ("ipa_fraction", "extended3p_fraction", "pas_simplex_distribution"):
        assert key in APA_METRIC_REGISTRY

    derived = derive_apa_metrics_from_simplex(
        [0.2, 0.3, 0.4, 0.1],
        site_classes=["intronic_ipa", "exonic_proximal", "exonic_distal", "3primeExtended"],
        genomic_positions=[0.0, 0.25, 0.75, 1.0],
    )
    assert abs(sum(derived["pas_simplex_distribution"]) - 1.0) < 1e-6
    assert abs(derived["ipa_fraction"] - 0.2) < 1e-6
    assert abs(derived["extended3p_fraction"] - 0.1) < 1e-6
    assert 0.0 <= derived["shortening_index"] <= 1.0
    assert -1.0 <= derived["magnetization_genomic"] <= 1.0
    assert validate_apa_metric_semantics("pas_simplex_distribution", derived["pas_simplex_distribution"])
    assert validate_apa_metric_semantics("ipa_fraction", derived["ipa_fraction"])
    assert validate_apa_metric_semantics("extended3p_fraction", derived["extended3p_fraction"])

    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_apa_metric_semantics("pas_simplex_distribution", [0.2, 0.2])

    # Omitting genomic_positions or site_classes must leave those optional metrics as None
    no_pos = derive_apa_metrics_from_simplex([0.0, 1.0, 0.0])
    assert no_pos["magnetization_rank"] == pytest.approx(0.0)
    assert no_pos["magnetization_genomic"] is None
    assert no_pos["ipa_fraction"] is None
    assert no_pos["extended3p_fraction"] is None

    # Reject non-finite or non-1D genomic_positions
    for bad_pos in ([float("nan"), 1.0], [float("inf"), 1.0], [[0.0, 1.0]]):
        with pytest.raises(ValueError, match="genomic_positions"):
            derive_apa_metrics_from_simplex([0.5, 0.5], genomic_positions=bad_pos)
