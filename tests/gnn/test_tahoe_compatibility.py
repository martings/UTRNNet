"""Tests for Tahoe domain compatibility assessment and out-of-domain safeguard assertions."""
from __future__ import annotations

import pytest

from utrnnet.tahoe import (
    REFERENCE_FUNCTIONAL_PROGRAMS,
    evaluate_domain_compatibility,
)


def test_domain_compatibility_high_for_matched_program_profiles():
    # Synthetic target with matched antiviral and RNA processing programs
    genes = REFERENCE_FUNCTIONAL_PROGRAMS["interferon_antiviral"]["genes"] + \
            REFERENCE_FUNCTIONAL_PROGRAMS["rna_processing_apa"]["genes"] + \
            REFERENCE_FUNCTIONAL_PROGRAMS["cell_cycle_proliferation"]["genes"]

    # Perfectly correlated expression profiles
    ref_expr = {g: float(i + 1) for i, g in enumerate(genes)}
    tgt_expr = {g: float(2 * (i + 1)) for i, g in enumerate(genes)}

    assessment = evaluate_domain_compatibility(
        ref_expr,
        tgt_expr,
        reference_context="Tahoe:reference",
        target_context="Target:compatible",
    )

    assert not assessment.is_out_of_domain
    assert assessment.shared_gene_fraction == 1.0
    assert assessment.mean_functional_correlation > 0.90
    assert assessment.domain_compatibility_index > 0.80
    assert len(assessment.safeguard_warnings) == 0


def test_domain_compatibility_flags_out_of_domain_on_low_gene_overlap():
    ref_expr = {"A": 1.0, "B": 2.0, "C": 3.0}
    tgt_expr = {"X": 1.0, "Y": 2.0, "Z": 3.0, "A": 1.0}  # Only 1 shared gene out of 3

    assessment = evaluate_domain_compatibility(
        ref_expr,
        tgt_expr,
        reference_context="Tahoe:LoVo",
        target_context="Target:PBMC_resting",
        min_shared_gene_fraction=0.60,
    )

    assert assessment.is_out_of_domain
    assert assessment.shared_gene_fraction < 0.60
    assert any("Low shared gene coverage" in w for w in assessment.safeguard_warnings)
    assert any("OUT-OF-DOMAIN" in w for w in assessment.safeguard_warnings)
