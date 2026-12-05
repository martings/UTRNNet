"""Tests for the Multimodal Regulatory State Framework (`multimodal-regulatory-state/v0.1`).

Verifies that the multimodal container supports both PBMC-like immune observations
and non-immune contexts (cancer cell lines, perturbation assays, breast/adipose contexts)
with explicit missing modalities and no hardcoded cell-type assumptions.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from examples.make_fixture import make_fixture
from scpolaseq_utrnet.config import load_config
from scpolaseq_utrnet.pipeline import build_gene_graphs

from utrnnet.contracts.multimodal import (
    MULTIMODAL_SCHEMA_VERSION,
    BiologicalContext,
    FunctionalProgram,
    ModalityPayload,
    MultimodalRegulatoryState,
    ObservationUnit,
    PerturbationSpec,
    from_cell_regulatory_state_v0_1,
    validate_multimodal_regulatory_state,
)
from utrnnet.graphs.adapter import from_utrnet_directory


def test_pbmc_conversion_to_multimodal_regulatory_state(tmp_path: Path):
    """Verify backward compatibility: convert an existing cell-regulatory-state/v0.1 graph."""
    cfg = load_config(make_fixture(tmp_path))
    built = build_gene_graphs(cfg)
    gene_dir = built["directory"]

    data = from_utrnet_directory(gene_dir)
    state = from_cell_regulatory_state_v0_1(
        data,
        context=BiologicalContext(
            species="Homo sapiens",
            tissue="peripheral_blood",
            disease_context="healthy_reference",
        ),
        observation=ObservationUnit(
            observation_id="pbmc_obs_001",
            resolution="cell_population",
            technology="10x_3prime_scPolASeq",
            sample_id="pbmc1k",
        ),
    )

    assert state.schema_version == MULTIMODAL_SCHEMA_VERSION
    assert state.context.tissue == "peripheral_blood"
    assert "gene_expression" in state.modalities
    assert "apa_usage" in state.modalities
    assert "endogenous_mirna_abundance" in state.declared_missing_modalities
    assert "continuous_timecourse" in state.declared_missing_modalities
    assert validate_multimodal_regulatory_state(state)


def test_non_immune_cancer_perturbation_multimodal_state():
    """Verify a non-immune cancer context (e.g., LoVo colorectal adenocarcinoma with Adagrasib)."""
    # 5 genes evaluated
    gene_ids = ["ENSG00000105393", "ENSG00000130066", "ENSG00000172725", "ENSG00000118515", "ENSG00000090447"]
    expr_vals = np.array([[2.4, 0.8], [1.1, 0.4], [0.5, 0.2], [3.1, 1.2], [1.8, 0.7]], dtype=np.float32)
    expr_mask = np.zeros_like(expr_vals, dtype=bool)

    expr_payload = ModalityPayload(
        modality_type="gene_expression",
        entity_ids=gene_ids,
        feature_names=["log1p_cpm", "relative_variance"],
        values=expr_vals,
        missing_mask=expr_mask,
        measurement_unit="log1p_cpm",
    )

    # APA usage is NOT measured in Tahoe-100M: explicitly marked missing
    apa_missing_vals = np.zeros((len(gene_ids), 2), dtype=np.float32)
    apa_missing_mask = np.ones((len(gene_ids), 2), dtype=bool)
    apa_payload = ModalityPayload(
        modality_type="apa_usage",
        entity_ids=gene_ids,
        feature_names=["shortening_index", "pas_proportion"],
        values=apa_missing_vals,
        missing_mask=apa_missing_mask,
        measurement_unit="proportion",
    )

    kras_program = FunctionalProgram(
        program_id="REACTOME:R-HSA-5683057",
        program_name="MAPK/KRAS signaling in colorectal cancer",
        database="Reactome",
        gene_set=gene_ids,
        observed_coverage=1.0,
        activity_score=-0.42,
        score_type="signed_expression_program",
        p_value=0.0012,
    )

    perturbation = PerturbationSpec(
        perturbation_id="pert_adagrasib_0_05um",
        target_type="small_molecule",
        target_name="Adagrasib",
        concentration_um=0.05,
        exposure_hours=24.0,
        matched_control_id="sample_lovo_dmso_control",
    )

    state = MultimodalRegulatoryState(
        schema_version=MULTIMODAL_SCHEMA_VERSION,
        context=BiologicalContext(
            species="Homo sapiens",
            tissue="colon",
            cell_line="LoVo",
            cell_ontology_id="CVCL_0399",
            disease_context="colorectal_adenocarcinoma_kras_mutant",
            donor_id=None,
        ),
        observation=ObservationUnit(
            observation_id="tahoe_lovo_adagrasib_rep1",
            resolution="pseudobulk",
            technology="Tahoe-100M",
            sample_id="plate13_sample_02325",
            batch_id="plate13",
            qc_metrics={"n_cells": 42.0, "mean_umi_per_cell": 1850.0},
        ),
        modalities={
            "gene_expression": expr_payload,
            "apa_usage": apa_payload,
        },
        perturbation=perturbation,
        functional_programs=[kras_program],
        declared_missing_modalities=["apa_usage"],
    )

    assert state.context.cell_line == "LoVo"
    assert state.perturbation.target_name == "Adagrasib"
    assert state.functional_programs[0].program_id == "REACTOME:R-HSA-5683057"
    assert validate_multimodal_regulatory_state(state)


def test_validator_rejects_declared_missing_modality_with_false_mask():
    """Verify that if a modality is declared missing, non-missing mask positions are rejected."""
    gene_ids = ["ENSG00000105393"]
    vals = np.array([[1.0]], dtype=np.float32)
    # Mask is False (asserting observed data), but caller declared it missing
    bad_mask = np.array([[False]], dtype=bool)

    payload = ModalityPayload(
        modality_type="gene_expression",
        entity_ids=gene_ids,
        feature_names=["log1p_cpm"],
        values=vals,
        missing_mask=bad_mask,
    )

    state = MultimodalRegulatoryState(
        modalities={"gene_expression": payload},
        declared_missing_modalities=["gene_expression"],
    )

    with pytest.raises(ValueError, match="declared in missing_modalities but contains non-missing values"):
        validate_multimodal_regulatory_state(state, raise_on_error=True)


def test_validator_rejects_unknown_modalities_and_payload_key_mismatch():
    payload = ModalityPayload(
        modality_type="gene_expression",
        entity_ids=["gene_1"],
        feature_names=["log1p_cpm"],
        values=np.array([[1.0]], dtype=np.float32),
        missing_mask=np.array([[False]], dtype=bool),
    )
    state = MultimodalRegulatoryState(
        modalities={"pas_proportion": payload},
        declared_missing_modalities=["pas_proportion"],
    )
    with pytest.raises(ValueError, match="Unknown modality declaration"):
        validate_multimodal_regulatory_state(state)
