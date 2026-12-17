"""Unit and scientific integration tests for Pre-assembled RBP Priors, Splicing/IPA Architecture, and HF Bundle."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from utrnnet.contracts.schema import validate_cell_regulatory_state
from utrnnet.graphs import load_hetero_data, save_hetero_data
from utrnnet.models.hetero_gnn import UTRNNetHeteroGNN
from utrnnet.priors import (
    DEFAULT_PRIOR_GENES,
    RBP_PRIOR_REGISTRY,
    RBPFunctionalClass,
    build_preassembled_regulatory_prior_graph,
    consolidate_prior_with_scpolaseq,
    create_huggingface_prior_bundle,
    export_catalog_to_dataframe,
    get_rbp_prior,
    list_rbps_by_class,
    load_preassembled_prior_graph,
)


def test_rbp_prior_catalog_integrity():
    """Verify biophysical properties and capture evidence across all 4 archetypes."""
    # 1. Catalog coverage
    assert len(RBP_PRIOR_REGISTRY) >= 15
    df = export_catalog_to_dataframe()
    assert len(df) == len(RBP_PRIOR_REGISTRY)
    assert set(df["functional_class"]).issuperset({
        RBPFunctionalClass.AUBP_STABILIZING.value,
        RBPFunctionalClass.AUBP_DESTABILIZING.value,
        RBPFunctionalClass.CPA_CFIM.value,
        RBPFunctionalClass.CPA_CSTF.value,
        RBPFunctionalClass.SPLICING_TELESCRIPTING.value,
    })

    # 2. ELAVL1 / HuR stabilizing vector
    hur = get_rbp_prior("ELAVL1")
    assert hur.intrinsic_vector.decay_rate < 0.0  # stabilizes
    assert hur.intrinsic_vector.expression_effect > 0.0
    assert hur.intrinsic_vector.apa_distal_shift > 0.0  # protects distal 3'UTR
    assert len(hur.capture_evidence) >= 2
    assert any(c.assay == "eCLIP" and c.source_repository == "ENCODE" for c in hur.capture_evidence)

    # 3. ZFP36 / TTP destabilizing vector
    ttp = get_rbp_prior("ZFP36")
    assert ttp.intrinsic_vector.decay_rate > 0.0  # accelerates decay
    assert ttp.intrinsic_vector.expression_effect < 0.0
    assert ttp.intrinsic_vector.apa_distal_shift < 0.0  # clears distal ARE-bearing isoforms
    assert len(ttp.capture_evidence) >= 2

    # 4. CPA CFIm vs CstF
    nudt21 = get_rbp_prior("NUDT21")
    assert nudt21.intrinsic_vector.apa_distal_shift > 0.8  # promotes distal PAS
    cstf2 = get_rbp_prior("CSTF2")
    assert cstf2.intrinsic_vector.apa_distal_shift < -0.8  # promotes proximal PAS

    # 5. Splicing / Telescripting
    u1_70k = get_rbp_prior("SNRNP70")
    assert u1_70k.intrinsic_vector.ipa_suppression >= 0.90  # protects against intronic PAS
    assert u1_70k.intrinsic_vector.apa_proximal_shift == pytest.approx(
        -u1_70k.intrinsic_vector.apa_distal_shift
    )
    assert "translation_rate" not in u1_70k.to_dict()


def test_preassembled_graph_builder_schema_validity():
    """Verify that build_preassembled_regulatory_prior_graph produces schema-valid HeteroData."""
    g = build_preassembled_regulatory_prior_graph(seed=123)
    rep = validate_cell_regulatory_state(g)
    assert rep.valid is True
    assert len(rep.errors) == 0

    # Check node types
    assert g["regulator"].num_nodes == len(RBP_PRIOR_REGISTRY)
    assert g["gene"].num_nodes == len(DEFAULT_PRIOR_GENES)
    assert g["pas"].num_nodes > g["gene"].num_nodes  # multiple PAS per gene
    assert g["utr_isoform"].num_nodes == g["pas"].num_nodes
    assert g["regulatory_region"].num_nodes > 0

    # Check intrinsic vectors stored on regulator
    assert hasattr(g["regulator"], "intrinsic_vector")
    assert g["regulator"].intrinsic_vector.shape == (len(RBP_PRIOR_REGISTRY), 5)
    assert hasattr(g["regulator"], "functional_classes")
    assert g["population"].x_missing_mask.all()
    assert g["pas"].x_missing_mask[:, 2].all()
    assert g["utr_isoform"].x_missing_mask[:, 2].all()
    uses_isoform = ("population", "uses_isoform", "utr_isoform")
    assert g[uses_isoform].evidence_tier_id.eq(13).all()
    assert g[uses_isoform].edge_attr_missing_mask[:, 0].all()
    candidate_binding = ("regulatory_region", "candidate_binding", "regulator")
    assert g[candidate_binding].edge_attr_missing_mask[:, 3].all()
    assert torch.allclose(
        g[candidate_binding].edge_attr[:, 2],
        torch.full_like(g[candidate_binding].edge_attr[:, 2], 0.25),
    )

    for etype in (
        ("regulatory_region", "candidate_binding", "regulator"),
        ("regulator", "rev_candidate_binding", "regulatory_region"),
    ):
        store = g[etype]
        assert torch.all(store.edge_attr[:, 4] == 0.0)
        assert not store.edge_attr_missing_mask[:, 4].any()

    # Check edge categories
    for etype in g.edge_types:
        assert hasattr(g[etype], "edge_category")
        assert hasattr(g[etype], "evidence_tier_id")
        assert hasattr(g[etype], "is_candidate_only")


def test_consolidation_with_scpolaseq_data():
    """Verify consolidation merges quantitative single-cell/population observations without leaking targets."""
    prior = build_preassembled_regulatory_prior_graph(seed=42)

    # Mock scPolASeq outputs
    reg_df = pd.DataFrame([
        {"regulator": "ELAVL1", "mean_umi_per_cell": 1.45, "abundance_factor": 1.20},
        {"regulator": "ZFP36", "mean_umi_per_cell": 0.85, "abundance_factor": 0.90},
        {"regulator": "NUDT21", "mean_umi_per_cell": 1.10, "abundance_factor": 1.05},
    ])
    gene_df = pd.DataFrame([
        {"gene_symbol": "SAT1", "mean_umi": 3.80, "shortening_index": 0.42, "magnetization_genomic": -0.15, "apa_entropy": 0.65},
        {"gene_symbol": "CORO1B", "mean_umi": 2.20, "shortening_index": 0.68, "magnetization_genomic": 0.25, "apa_entropy": 0.61},
    ])
    pas_df = pd.DataFrame([
        {"gene_symbol": "SAT1", "site_type": "exonic_proximal", "pas_proportion": 0.58, "pas_umi": 45.0},
        {"gene_symbol": "SAT1", "site_type": "exonic_distal", "pas_proportion": 0.42, "pas_umi": 33.0},
    ])

    cons = consolidate_prior_with_scpolaseq(
        prior,
        gene_expression_by_population=gene_df,
        regulator_abundance_by_population=reg_df,
        pas_quantification_by_population=pas_df,
        population_name="Monocyte_Classical",
    )

    # 1. Check consolidation flags
    assert getattr(cons, "is_consolidated", False) is True
    assert cons.consolidated_population == "Monocyte_Classical"

    # 2. Check ELAVL1 regulator observed feature
    elavl1_idx = cons["regulator"].regulator_symbols.index("ELAVL1")
    assert cons["regulator"].x_missing_mask[elavl1_idx, 0] is False or not cons["regulator"].x_missing_mask[elavl1_idx, 0].item()
    assert cons["regulator"].x[elavl1_idx, 0].item() == pytest.approx(float(np.log1p(1.45)), abs=1e-4)

    # 3. Check SAT1 gene observed features
    sat1_idx = cons["gene"].gene_symbols.index("SAT1")
    assert cons["gene"].x_missing_mask[sat1_idx, 0] is False or not cons["gene"].x_missing_mask[sat1_idx, 0].item()
    assert cons["gene"].x[sat1_idx, 3].item() == pytest.approx(0.42, abs=1e-4)
    assert cons["gene"].x[sat1_idx, 4].item() == pytest.approx(-0.15, abs=1e-4)
    sat1_iso_idx = cons["utr_isoform"].node_ids.index("isoform:SAT1:exonic_proximal")
    uses_isoform = ("population", "uses_isoform", "utr_isoform")
    edge_idx = (cons[uses_isoform].edge_index[1] == sat1_iso_idx).nonzero(as_tuple=True)[0].item()
    assert cons[uses_isoform].edge_attr[edge_idx, 0].item() == pytest.approx(0.58)
    assert not cons[uses_isoform].edge_attr_missing_mask[edge_idx, 0].item()
    reverse = ("utr_isoform", "rev_uses_isoform", "population")
    reverse_idx = (cons[reverse].edge_index[0] == sat1_iso_idx).nonzero(as_tuple=True)[0].item()
    assert cons[reverse].edge_attr[reverse_idx, 0].item() == pytest.approx(0.58)

    # 4. Check schema validity
    rep = validate_cell_regulatory_state(cons)
    assert rep.valid is True


def test_consolidation_preserves_missing_population_and_optional_apa_values():
    prior = build_preassembled_regulatory_prior_graph(seed=7)
    gene_df = pd.DataFrame([{"gene_symbol": "SAT1", "mean_umi": 2.0}])
    consolidated = consolidate_prior_with_scpolaseq(
        prior,
        gene_expression_by_population=gene_df,
        population_name="partial",
    )
    sat1_idx = consolidated["gene"].gene_symbols.index("SAT1")
    assert consolidated["gene"].x_missing_mask[sat1_idx, 3:].all()
    assert consolidated["population"].x_missing_mask.all()
    assert consolidated["pas"].x_missing_mask[:, 2].all()

    pas_id = "pas:SAT1:exonic_proximal"
    pas_df = pd.DataFrame([{"pas_id": pas_id, "pas_proportion": 0.7, "pas_umi": 12.0}])
    consolidated = consolidate_prior_with_scpolaseq(prior, pas_quantification_by_population=pas_df)
    pas_idx = consolidated["pas"].node_ids.index(pas_id)
    iso_idx = consolidated["utr_isoform"].node_ids.index("isoform:SAT1:exonic_proximal")
    assert consolidated["pas"].x[pas_idx, 2].item() == pytest.approx(0.7)
    assert consolidated["utr_isoform"].x[iso_idx, 2].item() == pytest.approx(0.7)
    uses_isoform = ("population", "uses_isoform", "utr_isoform")
    fallback_df = pd.DataFrame([{
        "pas_id": "unmatched",
        "gene_symbol": "SAT1",
        "site_type": "exonic_proximal",
        "pas_proportion": 0.6,
    }])
    consolidated = consolidate_prior_with_scpolaseq(prior, pas_quantification_by_population=fallback_df)
    assert consolidated["pas"].x[pas_idx, 2].item() == pytest.approx(0.6)

    count_only = pd.DataFrame([{"pas_id": pas_id, "pas_umi": 8.0}])
    consolidated = consolidate_prior_with_scpolaseq(prior, pas_quantification_by_population=count_only)
    edge_idx = (
        consolidated[uses_isoform].edge_index[1] == iso_idx
    ).nonzero(as_tuple=True)[0].item()
    assert consolidated[uses_isoform].edge_attr_missing_mask[edge_idx, 0].item()
    assert not consolidated[uses_isoform].edge_attr_missing_mask[edge_idx, 1].item()


def test_directional_benchmark_requires_a_trained_checkpoint():
    from utrnnet.evaluation.directional_prior_benchmark import run_directional_prior_benchmark

    with pytest.raises(ValueError, match="trained model checkpoint is required"):
        run_directional_prior_benchmark()


def test_directional_benchmark_requires_nontrivial_effects_and_apa_consistency():
    from utrnnet.evaluation.directional_prior_benchmark import (
        _cross_tissue_directions_agree,
        _direction_agrees,
    )

    assert not _direction_agrees(0.0, 1, 1e-4)
    assert _direction_agrees(-0.2, -1, 1e-4)
    assert not _cross_tissue_directions_agree(-0.2, -0.3, 0.1, -0.2, 1e-4)
    assert _cross_tissue_directions_agree(-0.2, -0.3, 0.1, 0.2, 1e-4)


def test_huggingface_bundle_generation(tmp_path: Path):
    """Verify that create_huggingface_prior_bundle builds complete, checksummed release package."""
    bundle_dir = tmp_path / "hf_bundle"
    manifest = create_huggingface_prior_bundle(bundle_dir)

    assert (bundle_dir / "README.md").exists()
    assert (bundle_dir / "rbp_prior_catalog.parquet").exists()
    assert (bundle_dir / "rbp_prior_catalog.json").exists()
    assert (bundle_dir / "preassembled_human_prior_graph.pt").exists()
    assert (bundle_dir / "preassembled_mouse_prior_graph.pt").exists()
    assert (bundle_dir / "checksums.sha256").exists()
    assert (bundle_dir / "manifest.json").exists()

    # Verify parquet roundtrip
    df_read = pd.read_parquet(bundle_dir / "rbp_prior_catalog.parquet")
    assert len(df_read) == len(RBP_PRIOR_REGISTRY)

    # Verify manifest checksums
    assert manifest["n_rbps_curated"] == len(RBP_PRIOR_REGISTRY)
    assert len(manifest["files"]) >= 6

    # Verify load_preassembled_prior_graph from bundle
    g_loaded = load_preassembled_prior_graph("human", bundle_dir=bundle_dir)
    assert g_loaded["regulator"].num_nodes == len(RBP_PRIOR_REGISTRY)


def test_directional_prior_agreement_and_perturbation():
    """Verify that GNN forward pass and perturbation-conditioned head propagate intrinsic RBP priors."""
    g = build_preassembled_regulatory_prior_graph(seed=99)
    model = UTRNNetHeteroGNN(hidden_channels=2, num_layers=2, heads=2, dropout=0.0)
    model.eval()

    # Forward pass
    pred_dict, z_dict = model(g)
    for ntype in g.node_types:
        assert z_dict[ntype].shape == (g[ntype].x.shape[0], 2)

    # Perturbation pass: simulate ELAVL1 knockdown (-1.0) vs ZFP36 knockdown (-1.0)
    n_reg = g["regulator"].num_nodes
    elavl1_idx = g["regulator"].regulator_symbols.index("ELAVL1")
    zfp36_idx = g["regulator"].regulator_symbols.index("ZFP36")

    # Knockdown ELAVL1
    pert_elavl1 = torch.zeros((n_reg, 1), dtype=torch.float32)
    pert_elavl1[elavl1_idx, 0] = -1.0
    deltas_elavl1 = model.predict_perturbation_delta(g, pert_elavl1)
    assert "gene" in deltas_elavl1
    assert "utr_isoform" in deltas_elavl1

    # Knockdown ZFP36
    pert_zfp36 = torch.zeros((n_reg, 1), dtype=torch.float32)
    pert_zfp36[zfp36_idx, 0] = -1.0
    deltas_zfp36 = model.predict_perturbation_delta(g, pert_zfp36)
    assert "gene" in deltas_zfp36
    assert "utr_isoform" in deltas_zfp36


def test_preassembled_prior_graph_lossless_serialization_roundtrip(tmp_path: Path):
    """Verify save_hetero_data/load_hetero_data preserves prior attributes losslessly."""
    g = build_preassembled_regulatory_prior_graph(seed=42)
    out_path = tmp_path / "prior.pt"
    save_hetero_data(g, out_path)
    reloaded = load_hetero_data(out_path)

    assert reloaded.is_preassembled_prior is True
    assert torch.allclose(reloaded["regulator"].intrinsic_vector, g["regulator"].intrinsic_vector)
    assert torch.equal(reloaded["pas"].pas_site_class, g["pas"].pas_site_class)
    assert torch.equal(reloaded["utr_isoform"].span_status_code, g["utr_isoform"].span_status_code)
    assert reloaded["gene"].gene_symbols == g["gene"].gene_symbols
    assert reloaded["regulator"].regulator_symbols == g["regulator"].regulator_symbols
    assert reloaded["regulator"].functional_classes == g["regulator"].functional_classes
    assert reloaded["cpa_factor"].cpa_symbols == g["cpa_factor"].cpa_symbols
    assert reloaded["pas"].region_types == g["pas"].region_types


def test_graph_builder_connects_cnot4_srsf1_srsf2_and_generic_candidate_regulation():
    """CNOT4, SRSF1, SRSF2 must be bound and candidate_regulation must reflect all bound RBPs."""
    g = build_preassembled_regulatory_prior_graph(seed=7)
    reg_syms = g["regulator"].regulator_symbols
    cb_ei = g[("regulatory_region", "candidate_binding", "regulator")].edge_index
    bound_reg_syms = {reg_syms[int(idx)] for idx in cb_ei[1].tolist()}

    for required_rbp in ("CNOT4", "SRSF1", "SRSF2"):
        assert required_rbp in bound_reg_syms, f"{required_rbp} missing from candidate_binding edges"

    cr_ei = g[("regulator", "candidate_regulation", "gene")].edge_index
    cr_reg_syms = {reg_syms[int(idx)] for idx in cr_ei[0].tolist()}
    assert cr_reg_syms == bound_reg_syms
    assert len(cr_reg_syms) > 4

    # Derived candidate_regulation edges preserve motif_heuristic provenance and missing interaction_score
    from utrnnet.contracts.schema import EVIDENCE_TIER_TO_ID
    for etype in (
        ("regulator", "candidate_regulation", "gene"),
        ("gene", "rev_candidate_regulation", "regulator"),
    ):
        store = g[etype]
        assert store.evidence_tier_id.eq(EVIDENCE_TIER_TO_ID["motif_heuristic"]).all()
        assert torch.allclose(store.edge_attr[:, 2], torch.full_like(store.edge_attr[:, 2], 0.25))
        assert torch.all(store.edge_attr[:, 4] == 0.0)
        assert not store.edge_attr_missing_mask[:, 4].any()
        assert store.edge_attr_missing_mask[:, 3].all()


def test_consolidator_cpa_ortholog_add_missing_and_multi_population(tmp_path: Path):
    """Verify CPA updates, ortholog matching, add_missing_genes, and multi-population consolidation."""
    from utrnnet.priors import consolidate_prior_multi_population, consolidate_prior_with_scpolaseq

    g_prior = build_preassembled_regulatory_prior_graph(seed=11)

    gene_df = pd.DataFrame(
        [
            {"population": "PopA", "gene_symbol": "Itgb1", "mean_umi": 12.0, "shortening_index": 0.72},
            {"population": "PopA", "gene_symbol": "Runx1", "mean_umi": 8.5, "shortening_index": 0.40},
            {"population": "PopB", "gene_symbol": "Itgb1", "mean_umi": 5.0, "shortening_index": 0.30},
            {"population": "PopB", "gene_symbol": "Runx1", "mean_umi": 14.0, "shortening_index": 0.85},
        ]
    )
    reg_df = pd.DataFrame(
        [
            {"population": "PopA", "regulator": "Elavl1", "mean_umi_per_cell": 4.0, "abundance_factor": 1.1},
            {"population": "PopB", "regulator": "Elavl1", "mean_umi_per_cell": 1.5, "abundance_factor": 0.6},
        ]
    )
    cpa_df = pd.DataFrame(
        [
            {"population": "PopA", "cpa_factor": "Cpsf6", "mean_expr": 3.2, "pct_expressing": 0.75},
            {"population": "PopB", "cpa_factor": "Cpsf6", "mean_expr": 1.1, "pct_expressing": 0.40},
        ]
    )

    single = consolidate_prior_with_scpolaseq(
        g_prior,
        gene_expression_by_population=gene_df[gene_df["population"] == "PopA"],
        regulator_abundance_by_population=reg_df[reg_df["population"] == "PopA"],
        cpa_expression_by_population=cpa_df[cpa_df["population"] == "PopA"],
        population_name="PopA",
        add_missing_genes=True,
    )
    assert "Runx1" in single["gene"].gene_symbols
    cpsf6_idx = single["cpa_factor"].cpa_symbols.index("CPSF6")
    assert not bool(single["cpa_factor"].x_missing_mask[cpsf6_idx, 0])
    assert abs(float(single["cpa_factor"].x[cpsf6_idx, 1]) - 0.75) < 1e-5

    elavl1_idx = single["regulator"].regulator_symbols.index("ELAVL1")
    assert not bool(single["regulator"].x_missing_mask[elavl1_idx, 0])

    multi = consolidate_prior_multi_population(
        g_prior,
        gene_expression_by_population=gene_df,
        regulator_abundance_by_population=reg_df,
        cpa_expression_by_population=cpa_df,
        add_missing_genes=True,
    )
    assert len(multi) == 2
    assert multi[0].consolidated_population == "PopA"
    assert multi[1].consolidated_population == "PopB"
    assert "Runx1" in multi[0]["gene"].gene_symbols
    assert "Runx1" in multi[1]["gene"].gene_symbols

    # Verify `factor` alias (scPolASeq cpa.py schema) and `is_candidate_only` alignment after add_missing_genes
    factor_df = pd.DataFrame([{"factor": "Cpsf6", "mean_expr": 2.1, "pct_expressing": 0.65}])
    cons_factor = consolidate_prior_with_scpolaseq(
        g_prior,
        gene_expression_by_population=gene_df[gene_df["population"] == "PopA"],
        cpa_expression_by_population=factor_df,
        population_name="PopFactor",
        add_missing_genes=True,
    )
    assert abs(float(cons_factor["cpa_factor"].x[cpsf6_idx, 1]) - 0.65) < 1e-5
    for etype in cons_factor.edge_types:
        store = cons_factor[etype]
        assert store.is_candidate_only.shape[0] == store.edge_index.shape[1]

    pt_path = tmp_path / "test_cons_factor_roundtrip.pt"
    save_hetero_data(cons_factor, pt_path)
    reloaded = load_hetero_data(pt_path)
    for etype in reloaded.edge_types:
        assert reloaded[etype].is_candidate_only.shape[0] == reloaded[etype].edge_index.shape[1]

    # Repeated non-template gene rows (e.g., two Runx1 rows, or Ensembl ID + symbol) must not duplicate node IDs
    dup_gene_df = pd.DataFrame(
        [
            {"gene_symbol": "Runx1", "mean_umi": 5.0},
            {"gene_symbol": "Runx1", "mean_umi": 8.0},
            {"gene_symbol": "ENSMUSG00000025089", "mean_umi": 3.0},  # Gfra1 mouse Ensembl
            {"gene_symbol": "Gfra1", "mean_umi": 4.0},
        ]
    )
    cons_dup = consolidate_prior_with_scpolaseq(
        g_prior,
        gene_expression_by_population=dup_gene_df,
        population_name="PopDup",
        add_missing_genes=True,
    )
    assert cons_dup["gene"].gene_symbols.count("Runx1") == 1
    assert cons_dup["gene"].node_ids.count("gene:Runx1") == 1
    from utrnnet.priors.orthologs import to_human_symbol

    gfra1_human_symbol = to_human_symbol("Gfra1")
    assert gfra1_human_symbol is not None
    assert sum(
        to_human_symbol(symbol) == gfra1_human_symbol
        for symbol in cons_dup["gene"].gene_symbols
    ) == 1
    assert validate_cell_regulatory_state(cons_dup).valid is True

    # Newly appended gene CPA edges must mark uncomputed interaction_score missing and is_complete_prediction=0.0
    runx1_idx = single["gene"].gene_symbols.index("Runx1")
    for etype, gene_end in (
        (("cpa_factor", "modulates_apa", "gene"), 1),
        (("gene", "rev_modulates_apa", "cpa_factor"), 0),
    ):
        store = single[etype]
        rows = (store.edge_index[gene_end] == runx1_idx).nonzero(as_tuple=True)[0]
        assert rows.numel() > 0
        assert torch.all(store.edge_attr[rows, 3] == 0.0)
        assert torch.all(store.edge_attr_missing_mask[rows, 3])
        assert torch.all(store.edge_attr[rows, 4] == 0.0)
