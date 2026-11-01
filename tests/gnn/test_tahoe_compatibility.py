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


def test_run_domain_compatibility_benchmark_if_inputs_available(tmp_path):
    """Test full benchmark runner execution on real local datasets."""
    from pathlib import Path
    from utrnnet.tahoe.benchmark_domain_compatibility import run_domain_compatibility_benchmark

    gene_meta = Path("/home/megas/.cache/huggingface/hub/datasets--tahoebio--Tahoe-100M/snapshots/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/gene_metadata.parquet")
    pbmc1k = Path("/home/megas/agents/scpolaseq_utrnet/outputs/pbmc1k")
    dengue_tsv = Path("/scratch/users/megas/scPolASeq_downstream/outputs/cell_labels/immune_gene_expression_by_celltype.tsv")
    dengue_cpa = Path("/scratch/users/megas/scPolASeq_downstream/outputs/dengue_utrnet_longitudinal/tables/dengue_cpa_machinery_abundance.csv")

    if not (gene_meta.exists() and pbmc1k.exists() and dengue_tsv.exists()):
        pytest.skip("Required benchmark inputs not available locally")

    res = run_domain_compatibility_benchmark(
        gene_metadata_path=gene_meta,
        pbmc1k_dir=pbmc1k,
        dengue_tsv=dengue_tsv,
        dengue_cpa_csv=dengue_cpa,
        output_dir=tmp_path / "test_out",
    )
    assert res["total_evaluations"] >= 20
    assert res["out_of_domain_count"] >= 18
    assert res["in_domain_count"] >= 2
    assert (tmp_path / "test_out" / "domain_compatibility_benchmark_results.json").exists()
