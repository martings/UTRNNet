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
    assert assessment.shared_gene_jaccard == 1.0
    assert assessment.mean_functional_correlation > 0.90
    assert assessment.functional_compatibility_score > 0.80
    assert len(assessment.safeguard_warnings) == 0


def test_domain_compatibility_flags_out_of_domain_on_low_gene_overlap():
    ref_expr = {"A": 1.0, "B": 2.0, "C": 3.0}
    tgt_expr = {"X": 1.0, "Y": 2.0, "Z": 3.0, "A": 1.0}  # Only 1 shared gene out of 3

    assessment = evaluate_domain_compatibility(
        ref_expr,
        tgt_expr,
        reference_context="Tahoe:LoVo",
        target_context="Target:PBMC_resting",
        min_shared_gene_jaccard=0.60,
    )

    assert assessment.is_out_of_domain
    assert assessment.shared_gene_jaccard < 0.60
    assert any("Low shared gene Jaccard overlap" in w for w in assessment.safeguard_warnings)


def test_shared_gene_overlap_uses_jaccard_union():
    assessment = evaluate_domain_compatibility(
        {"A": 1.0, "B": 2.0, "C": 3.0},
        {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0},
        min_shared_gene_jaccard=0.0,
    )
    assert assessment.shared_gene_jaccard == 0.75


@pytest.mark.parametrize(
    ("include_monocytes", "include_targets"),
    [(True, True), (False, True), (False, False)],
)
def test_run_domain_compatibility_benchmark_with_local_fixtures(tmp_path, include_monocytes, include_targets):
    """Exercise benchmark input loading with portable synthetic fixtures."""
    import pandas as pd

    from utrnnet.tahoe.benchmark_domain_compatibility import run_domain_compatibility_benchmark

    gene_meta = tmp_path / "gene_metadata.parquet"
    pd.DataFrame(
        {"ensembl_id": ["ENSG00000000001"], "gene_symbol": ["GENE1"]}
    ).to_parquet(gene_meta, index=False)
    pbmc1k = tmp_path / "pbmc"
    gene_dir = pbmc1k / "ENSG00000000001"
    gene_dir.mkdir(parents=True)
    celltypes = ["CD16+ NK cells"] if include_targets else []
    if include_monocytes:
        celltypes.append("Classical monocytes")
    pd.DataFrame(
        {"celltype_corrected": celltypes, "total_gene_umi": [10.0] * len(celltypes)}
    ).to_csv(gene_dir / "apa_profiles.csv", index=False)

    all_genes = list(dict.fromkeys(
        gene
        for program in REFERENCE_FUNCTIONAL_PROGRAMS.values()
        for gene in program["genes"]
    ))
    dengue_tsv = tmp_path / "dengue.tsv"
    dengue_rows = [
        {"celltype": celltype, "group": group, "gene": gene, "mean_expr": float(i + 1)}
        for celltype in ("Classical monocytes", "CD16+ NK cells")
        for group in ("DF", "DHF")
        for i, gene in enumerate(all_genes)
    ]
    pd.DataFrame(
        dengue_rows if include_targets else [],
        columns=["celltype", "group", "gene", "mean_expr"],
    ).to_csv(dengue_tsv, sep="\t", index=False)

    if not include_targets:
        with pytest.raises(ValueError, match="No target population profiles"):
            run_domain_compatibility_benchmark(
                gene_metadata_path=gene_meta,
                pbmc1k_dir=pbmc1k,
                dengue_tsv=dengue_tsv,
                output_dir=tmp_path / "test_out",
            )
        return
    res = run_domain_compatibility_benchmark(
        gene_metadata_path=gene_meta,
        pbmc1k_dir=pbmc1k,
        dengue_tsv=dengue_tsv,
        output_dir=tmp_path / "test_out",
    )
    assert res["total_evaluations"] == (21 if include_monocytes else 17)
    assert any(
        a["reference_context"] == "NegativeControl:Scrambled_Profile"
        for a in res["assessments"]
    ) is include_monocytes
    assert res["synthetic_calibration_only"] is True
    assert "not Tahoe-100M" in res["reference_profile_source"]
    assert (tmp_path / "test_out" / "domain_compatibility_benchmark_results.json").exists()


def test_mammary_epithelial_programs_with_mouse_ortholog_bridge():
    from utrnnet.priors.orthologs import to_mouse_symbol
    from utrnnet.tahoe import MAMMARY_EPITHELIAL_PROGRAMS

    assert len(MAMMARY_EPITHELIAL_PROGRAMS) == 5
    human_genes = [g for prog in MAMMARY_EPITHELIAL_PROGRAMS.values() for g in prog["genes"]]
    ref_human = {g: float(i + 1) for i, g in enumerate(human_genes)}
    tgt_mouse = {to_mouse_symbol(g): float(i + 1) for i, g in enumerate(human_genes)}

    bridged = evaluate_domain_compatibility(
        ref_human,
        tgt_mouse,
        reference_species="human",
        target_species="mouse",
        use_ortholog_bridge=True,
        programs=MAMMARY_EPITHELIAL_PROGRAMS,
    )
    assert bridged.is_out_of_domain is False
    assert bridged.shared_gene_jaccard == 1.0
    assert bridged.functional_compatibility_score >= 0.9

    unbridged = evaluate_domain_compatibility(
        ref_human,
        tgt_mouse,
        reference_species="human",
        target_species="mouse",
        use_ortholog_bridge=False,
        programs=MAMMARY_EPITHELIAL_PROGRAMS,
    )
    assert unbridged.is_out_of_domain is True
    assert unbridged.n_shared_genes == 0

    # When MAMMARY_EPITHELIAL_PROGRAMS is active (no cell_cycle_proliferation key), cc_penalty must be 0.0
    assert bridged.cell_cycle_divergence_penalty == 0.0
    assert bridged.functional_compatibility_score == pytest.approx(1.0)


def test_human_ensembl_normalization_and_jaccard_ood_warning():
    from utrnnet.tahoe import MAMMARY_EPITHELIAL_PROGRAMS

    # Human Ensembl IDs must normalize via ortholog bridge even when reference_species='human'
    human_ens = {
        "ENSG00000066044": 1.0,  # ELAVL1
        "ENSG00000128016": 2.0,  # ZFP36
        "ENSG00000167005": 3.0,  # NUDT21
        "ENSG00000111605": 4.0,  # CPSF6
    }
    mouse_ens = {
        "ENSMUSG00000040028": 1.0,  # Elavl1
        "ENSMUSG00000044786": 2.0,  # Zfp36
        "ENSMUSG00000031754": 3.0,  # Nudt21
        "ENSMUSG00000055531": 4.0,  # Cpsf6
    }
    res = evaluate_domain_compatibility(
        human_ens,
        mouse_ens,
        reference_species="human",
        target_species="mouse",
        use_ortholog_bridge=True,
        programs={"rna_apa": MAMMARY_EPITHELIAL_PROGRAMS["mammary_rna_apa_machinery"]},
    )
    assert res.n_shared_genes == 4
    assert res.shared_gene_jaccard == 1.0
    assert res.program_correlations["rna_apa"] == pytest.approx(1.0)
    assert res.is_out_of_domain is False

    # OOD triggered purely by low Jaccard (while score >= threshold) must not emit score < threshold warning
    genes = REFERENCE_FUNCTIONAL_PROGRAMS["rna_processing_apa"]["genes"]
    ref = {g: float(i + 1) for i, g in enumerate(genes)}
    tgt = {**ref, **{f"EXTRA_{j}": float(j) for j in range(12)}}
    jaccard_ood = evaluate_domain_compatibility(
        ref,
        tgt,
        min_shared_gene_jaccard=0.60,
        min_compatibility_score=0.50,
    )
    assert jaccard_ood.is_out_of_domain is True
    assert jaccard_ood.shared_gene_jaccard < 0.60
    assert jaccard_ood.functional_compatibility_score >= 0.50
    joined = " ".join(jaccard_ood.safeguard_warnings)
    assert "Shared gene Jaccard overlap" in joined
    assert "< 0.500" not in joined

    # Identical single-gene maps with zero evaluable non-cell-cycle programs must be rejected as OOD
    no_prog = evaluate_domain_compatibility(
        {"ELAVL1": 2.0},
        {"Elavl1": 2.0},
        reference_species="human",
        target_species="mouse",
        use_ortholog_bridge=True,
        programs=MAMMARY_EPITHELIAL_PROGRAMS,
    )
    assert no_prog.is_out_of_domain is True
    assert any("Insufficient functional evidence" in w for w in no_prog.safeguard_warnings)
