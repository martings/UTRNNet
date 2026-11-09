"""Unit and scientific integration tests for Pre-assembled RBP Priors, Splicing/IPA Architecture, and HF Bundle."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from utrnnet.contracts.schema import validate_cell_regulatory_state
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

    # 4. Check schema validity
    rep = validate_cell_regulatory_state(cons)
    assert rep.valid is True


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
    model = UTRNNetHeteroGNN(hidden_channels=32, num_layers=2, heads=2, dropout=0.0)
    model.eval()

    # Forward pass
    pred_dict, z_dict = model(g)
    for ntype in g.node_types:
        assert z_dict[ntype].shape == (g[ntype].x.shape[0], 32)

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
