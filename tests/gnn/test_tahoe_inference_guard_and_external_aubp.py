"""Tests for Tahoe inference compatibility guard, observed Tahoe transfer, external AUBP, CLIP ablation, and IFIBYNE provenance."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    EDGE_FEATURE_SCHEMAS,
    EVIDENCE_TIER_FACTORS,
    EVIDENCE_TIER_TO_ID,
    NODE_FEATURE_SCHEMAS,
    SCHEMA_VERSION,
)
from utrnnet.evaluation.external_aubp_benchmark import (
    CANONICAL_AUBP_STUDY_SPECS,
    DATASET_EV2_TTP_3H_STUDY,
    DATASET_EV2_TTP_6H_STUDY,
    GSE157052_ELAVL1_STUDY,
    CalibrationProvenanceManifest,
    ExternalAUBPStudySpec,
    LiftoverAuditSummary,
    VersionedOrthologyMap,
    audit_liftover_intervals,
    degree_matched_permute_edges,
    evaluate_clip_prior_ablation,
    evaluate_external_aubp_stability_benchmark,
    evaluate_mouse_ttp_timepoints_separately,
)
from utrnnet.evaluation.ifibyne_validation import (
    IFIBYNEValidationReport,
    build_synthetic_ifibyne_cohort,
    run_ifibyne_validation_suite,
)
from utrnnet.models.perturbation_v02 import UTRNNetV02PerturbationModel
from utrnnet.tahoe import (
    ABSTENTION_REASON_UNMEASURED_TAHOE,
    DATASET_REVISION,
    OBSERVED_TAHOE_TAG,
    REFERENCE_FUNCTIONAL_PROGRAMS,
    SYNTHETIC_CALIBRATION_TAG,
    CoverageErrorPoint,
    DomainCompatibilityAssessment,
    MammaryTahoeCompatibilityAssessment,
    ObservedTahoeBenchmarkConfig,
    TahoeGuardedInferenceWrapper,
    TahoeSplitManifest,
    evaluate_domain_compatibility,
    evaluate_mammary_tahoe_compatibility,
    evaluate_observed_tahoe_expression_transfer,
    predict_tahoe_with_compatibility_guard,
)
from utrnnet.training import set_reproducible_seed


def _make_in_domain_assessment(score: float = 0.96) -> DomainCompatibilityAssessment:
    return DomainCompatibilityAssessment(
        reference_context="Tahoe:reference",
        target_context="Target:compatible",
        n_shared_genes=40,
        shared_gene_jaccard=0.95,
        program_correlations={"rna_processing_apa": 0.97},
        mean_functional_correlation=0.97,
        cell_cycle_divergence_penalty=0.01,
        functional_compatibility_score=score,
        is_out_of_domain=False,
        safeguard_warnings=[],
    )


def _make_in_domain_mammary_assessment(score: float = 0.95) -> MammaryTahoeCompatibilityAssessment:
    return MammaryTahoeCompatibilityAssessment(
        reference_context="IntraAtlas:E5",
        target_context="IntraAtlas:E6",
        n_shared_genes=50,
        shared_gene_jaccard=1.0,
        program_correlations={"mammary_luminal_hormone_sensing": 0.95},
        mean_functional_correlation=0.95,
        cell_cycle_divergence_penalty=0.02,
        functional_compatibility_score=score,
        is_out_of_domain=False,
        unmeasured_modalities=(),
        provenance_tag="[INTRA_ATLAS_CONTROL]",
        is_synthetic_calibration=False,
        ortholog_bridge_used=True,
        safeguard_warnings=[],
    )


def test_tahoe_guarded_inference_apa_ipa_abstention_and_ood_fallback():
    set_reproducible_seed(42)
    # 1. Independent modality abstention even with maximal expression DCI (score=1.0, is_out_of_domain=False)
    high_dci = _make_in_domain_assessment(score=1.0)
    high_mammary = _make_in_domain_mammary_assessment(score=1.0)
    raw_pred = np.array([[0.42, -0.31, 0.19]], dtype=np.float32)

    for assessment in (high_dci, high_mammary):
        for ep in ("APA", "apa", "IPA", "ipa"):
            res = predict_tahoe_with_compatibility_guard(assessment, ep, raw_pred)
            assert res.abstained is True
            assert res.abstention_reason == ABSTENTION_REASON_UNMEASURED_TAHOE
            assert res.output_delta is None
            assert res.fallback_triggered is False
            assert res.requested_endpoint == ep.upper()

    # 2. OOD expression triggers automatic fallback (zero_delta or provided matched baseline)
    genes = REFERENCE_FUNCTIONAL_PROGRAMS["rna_processing_apa"]["genes"]
    ref = {g: float(i + 1) for i, g in enumerate(genes)}
    tgt = {f"UNRELATED_{i}": float(i + 1) for i in range(len(genes))}
    ood_assessment = evaluate_domain_compatibility(ref, tgt)
    assert ood_assessment.is_out_of_domain is True

    ood_zero = predict_tahoe_with_compatibility_guard(ood_assessment, "expression", raw_pred)
    assert ood_zero.abstained is False
    assert ood_zero.abstention_reason is None
    assert ood_zero.fallback_triggered is True
    assert ood_zero.fallback_strategy == "zero_delta"
    assert ood_zero.output_delta is not None
    assert np.array_equal(ood_zero.output_delta, np.zeros_like(raw_pred))

    ridge_base = np.array([[0.05, -0.04, 0.01]], dtype=np.float32)
    wrapper = TahoeGuardedInferenceWrapper(fallback_strategy="ridge")
    ood_ridge = wrapper.predict(
        ood_assessment,
        "EXPRESSION",
        torch.from_numpy(raw_pred),
        baseline_prediction=ridge_base,
    )
    assert ood_ridge.abstained is False
    assert ood_ridge.fallback_triggered is True
    assert ood_ridge.fallback_strategy == "ridge"
    assert np.allclose(ood_ridge.output_delta, ridge_base)

    # 3. In-domain expression passes calibrated prediction through without fallback
    in_dom = wrapper(high_dci, "expression", torch.from_numpy(raw_pred))
    assert in_dom.abstained is False
    assert in_dom.fallback_triggered is False
    assert in_dom.fallback_strategy is None
    assert np.allclose(in_dom.output_delta, raw_pred)
    assert in_dom.to_dict()["requested_endpoint"] == "expression"

    # 4. Mammary synthetic Tahoe guard is always OOD for expression & abstains on APA/IPA
    mam_ood = evaluate_mammary_tahoe_compatibility(
        {g: float(i + 1) for i, g in enumerate(genes)},
        {g: float(i + 1) for i, g in enumerate(genes)},
        is_synthetic_calibration=True,
    )
    assert mam_ood.is_out_of_domain is True
    mam_expr = wrapper.predict(mam_ood, "expression", raw_pred, fallback_strategy="zero_delta")
    assert mam_expr.fallback_triggered is True
    assert np.array_equal(mam_expr.output_delta, np.zeros_like(raw_pred))

    with pytest.raises(ValueError, match="Unsupported Tahoe endpoint"):
        predict_tahoe_with_compatibility_guard(high_dci, "splicing_ratio", raw_pred)


def test_observed_tahoe_expression_transfer_pinned_provenance_and_dci_calibration():
    set_reproducible_seed(42)
    rng = np.random.default_rng(42)
    n_samples, n_genes = 20, 16

    sample_ids = tuple(f"smp_treated_{i:03d}" for i in range(n_samples))
    vehicle_ids = tuple(f"smp_dmso_{i:03d}" for i in range(n_samples))
    cell_lines = ["CVCL_0031" if i < 10 else "CVCL_0179" for i in range(n_samples)]

    vehicle_expr = rng.uniform(1.0, 4.0, size=(n_samples, n_genes))
    true_delta = rng.normal(0.0, 0.8, size=(n_samples, n_genes))
    treated_expr = vehicle_expr + true_delta

    # Construct graded DCI scores in [0.10, 0.95] where higher DCI has strictly lower prediction noise
    dci_scores = np.linspace(0.10, 0.95, n_samples)
    noise_scale = np.linspace(1.10, 0.05, n_samples)[:, None]
    pred_delta = true_delta + rng.normal(0.0, 1.0, size=(n_samples, n_genes)) * noise_scale
    baseline_delta = np.zeros_like(true_delta)

    # 1. Rejects is_synthetic_data=False without real shard IDs
    bad_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=("CVCL_0031", "CVCL_0179"),
        normalization_method="log1p_cp10k_delta_vs_dmso",
        is_synthetic_data=False,
        shard_ids=(),
    )
    with pytest.raises(ValueError, match="requires non-empty real Tahoe shard IDs"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=true_delta,
            predicted_delta=pred_delta,
            dci_scores=dci_scores,
            config=bad_cfg,
        )

    # 2. Synthetic evaluation automatically discloses [SYNTHETIC_CALIBRATION]
    syn_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=("CVCL_0031", "CVCL_0179"),
        normalization_method="log1p_cp10k_delta_vs_dmso",
        is_synthetic_data=True,
        dci_thresholds=(0.0, 0.3, 0.5, 0.7, 0.9),
        seed=42,
    )
    syn_report = evaluate_observed_tahoe_expression_transfer(
        treated_expression=treated_expr,
        vehicle_control_expression=vehicle_expr,
        predicted_delta=pred_delta,
        baseline_delta=baseline_delta,
        dci_scores=dci_scores,
        cell_line_ids=cell_lines,
        config=syn_cfg,
    )
    assert syn_report.provenance_tag == SYNTHETIC_CALIBRATION_TAG
    assert SYNTHETIC_CALIBRATION_TAG in syn_report.epistemic_disclosure
    assert syn_report.tahoe_revision == DATASET_REVISION
    assert syn_report.sample_ids == sample_ids
    assert syn_report.vehicle_control_sample_ids == vehicle_ids
    assert syn_report.held_out_cell_lines == ("CVCL_0031", "CVCL_0179")
    assert syn_report.model_mae < syn_report.zero_delta_mae
    assert syn_report.model_mae_ci95[0] <= syn_report.model_mae <= syn_report.model_mae_ci95[1]
    assert syn_report.delta_mae_vs_zero_ci95[1] < 0.0
    assert syn_report.matched_vehicle_delta_pearson > 0.7
    assert syn_report.matched_vehicle_directional_agreement > 0.75
    assert syn_report.dci_error_spearman_r < -0.7
    assert syn_report.coverage_error_monotonic is True
    assert len(syn_report.coverage_error_curve) == 5
    assert all(isinstance(pt, CoverageErrorPoint) for pt in syn_report.coverage_error_curve)
    assert syn_report.coverage_error_curve[0].coverage_fraction == pytest.approx(1.0)
    assert (
        syn_report.coverage_error_curve[-1].mean_transfer_error
        < syn_report.coverage_error_curve[0].mean_transfer_error
    )
    as_json = json.dumps(syn_report.to_dict())
    assert SYNTHETIC_CALIBRATION_TAG in as_json

    # 3. Observed shard config succeeds when real shard IDs, cell_line_ids, and frozen split_manifest are pinned
    obs_manifest = TahoeSplitManifest(
        manifest_id="tahoe_split_v1",
        tahoe_revision=DATASET_REVISION,
        shard_ids=("train-00000-of-03388.parquet", "train-00001-of-03388.parquet"),
        train_cell_lines=("CVCL_TRAIN_01",),
        held_out_cell_lines=("CVCL_0031", "CVCL_0179"),
        treated_to_vehicle=dict(zip(sample_ids, vehicle_ids)),
        normalization_method="log1p_cp10k_delta_vs_dmso",
        sample_to_cell_line=dict(zip(sample_ids, cell_lines)),
    )
    obs_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=("CVCL_0031", "CVCL_0179"),
        normalization_method="log1p_cp10k_delta_vs_dmso",
        is_synthetic_data=False,
        shard_ids=("train-00000-of-03388.parquet", "train-00001-of-03388.parquet"),
        split_manifest=obs_manifest,
        seed=42,
    )
    obs_report = evaluate_observed_tahoe_expression_transfer(
        observed_delta=true_delta,
        predicted_delta=pred_delta,
        dci_scores=dci_scores,
        cell_line_ids=cell_lines,
        config=obs_cfg,
    )
    assert obs_report.provenance_tag == OBSERVED_TAHOE_TAG
    assert obs_report.is_synthetic_data is False
    assert obs_report.shard_ids == ("train-00000-of-03388.parquet", "train-00001-of-03388.parquet")
    assert obs_report.split_manifest_id == "tahoe_split_v1"
    assert obs_report.n_input_samples == n_samples
    assert obs_report.n_excluded_out_of_holdout == 0

    # 4. Rejects aliasing vehicle controls with treated sample IDs
    aliased_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=sample_ids,
        held_out_cell_lines=("CVCL_0031",),
        is_synthetic_data=True,
    )
    with pytest.raises(ValueError, match="distinct from perturbed sample_ids"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=true_delta,
            predicted_delta=pred_delta,
            dci_scores=dci_scores,
            config=aliased_cfg,
        )


def test_observed_tahoe_split_manifest_holdout_guards_codex_p1_3():
    # Codex P1 #3 regression: declared holdout test_A, rows test_A (err=10) + training_B (err=0).
    obs_delta = np.array([[10.0, 10.0], [0.0, 0.0]], dtype=np.float64)
    pred_delta = np.zeros_like(obs_delta)
    veh_expr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    trt_expr = veh_expr + obs_delta
    base_delta = np.array([[2.0, 2.0], [1.0, 1.0]], dtype=np.float64)
    dci = np.array([0.9, 0.1], dtype=np.float64)
    sample_ids = ("smp_test_A", "smp_train_B")
    vehicle_ids = ("veh_test_A", "veh_train_B")
    cell_lines = ("test_A", "training_B")
    shards = ("train-00000-of-03388.parquet",)

    manifest = TahoeSplitManifest(
        manifest_id="frozen_split_p1_3",
        tahoe_revision=DATASET_REVISION,
        shard_ids=shards,
        train_cell_lines=("training_B",),
        held_out_cell_lines=("test_A",),
        treated_to_vehicle={"smp_test_A": "veh_test_A", "smp_train_B": "veh_train_B"},
        normalization_method="log1p_cp10k_delta_vs_dmso",
        sample_to_cell_line={"smp_test_A": "test_A", "smp_train_B": "training_B"},
    )
    cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=("test_A",),
        normalization_method="log1p_cp10k_delta_vs_dmso",
        is_synthetic_data=False,
        shard_ids=shards,
        split_manifest=manifest,
        n_bootstrap=20,
        seed=42,
    )

    # 1. Mixed out-of-holdout rows raise by default (never silently report n=2, MAE=5.0)
    with pytest.raises(ValueError, match="Out-of-holdout rows detected"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta,
            predicted_delta=pred_delta,
            dci_scores=dci,
            cell_line_ids=cell_lines,
            config=cfg,
        )

    # 2. With subset_to_holdout=True, every aligned array is consistently subset to test_A -> n=1, MAE=10.0
    sub_report = evaluate_observed_tahoe_expression_transfer(
        treated_expression=trt_expr,
        vehicle_control_expression=veh_expr,
        predicted_delta=pred_delta,
        baseline_delta=base_delta,
        dci_scores=dci,
        cell_line_ids=cell_lines,
        config=cfg,
        subset_to_holdout=True,
    )
    assert sub_report.provenance_tag == OBSERVED_TAHOE_TAG
    assert sub_report.n_samples == 1
    assert sub_report.n_input_samples == 2
    assert sub_report.n_excluded_out_of_holdout == 1
    assert sub_report.model_mae == pytest.approx(10.0)
    assert sub_report.baseline_mae == pytest.approx(8.0)
    assert sub_report.sample_ids == ("smp_test_A",)
    assert sub_report.vehicle_control_sample_ids == ("veh_test_A",)
    assert sub_report.cell_line_ids == ("test_A",)
    assert sub_report.coverage_error_curve[0].n_covered_samples == 1

    # 3. cell_line_ids=None rejected in observed mode
    with pytest.raises(ValueError, match="requires per-row cell_line_ids"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta,
            predicted_delta=pred_delta,
            dci_scores=dci,
            cell_line_ids=None,
            config=cfg,
        )

    # 4. Duplicate sample_ids rejected
    dup_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=("smp_test_A", "smp_test_A"),
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=("test_A",),
        is_synthetic_data=False,
        shard_ids=shards,
        split_manifest=manifest,
    )
    with pytest.raises(ValueError, match="unique per-row sample IDs"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta,
            predicted_delta=pred_delta,
            dci_scores=dci,
            cell_line_ids=("test_A", "test_A"),
            config=dup_cfg,
        )

    # 5. Missing split_manifest rejected in observed mode
    no_manifest_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=("smp_test_A",),
        vehicle_control_sample_ids=("veh_test_A",),
        held_out_cell_lines=("test_A",),
        is_synthetic_data=False,
        shard_ids=shards,
    )
    with pytest.raises(ValueError, match="requires a frozen split_manifest"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta[:1],
            predicted_delta=pred_delta[:1],
            dci_scores=dci[:1],
            cell_line_ids=("test_A",),
            config=no_manifest_cfg,
        )

    # 6. Overlapping train/held-out lines, mismatched revision/shards/vehicle mapping rejected
    with pytest.raises(ValueError, match="overlap"):
        TahoeSplitManifest(
            tahoe_revision=DATASET_REVISION,
            shard_ids=shards,
            train_cell_lines=("test_A",),
            held_out_cell_lines=("test_A",),
            treated_to_vehicle={"smp_test_A": "veh_test_A"},
        )
    bad_rev_manifest = TahoeSplitManifest(
        tahoe_revision="deadbeef",
        shard_ids=shards,
        train_cell_lines=("training_B",),
        held_out_cell_lines=("test_A",),
        treated_to_vehicle={"smp_test_A": "veh_test_A", "smp_train_B": "veh_train_B"},
    )
    with pytest.raises(ValueError, match="tahoe_revision"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta[:1],
            predicted_delta=pred_delta[:1],
            dci_scores=dci[:1],
            cell_line_ids=("test_A",),
            config=no_manifest_cfg,
            split_manifest=bad_rev_manifest,
        )
    bad_veh_cfg = ObservedTahoeBenchmarkConfig(
        tahoe_revision=DATASET_REVISION,
        sample_ids=sample_ids,
        vehicle_control_sample_ids=("veh_train_B", "veh_test_A"),  # swapped!
        held_out_cell_lines=("test_A",),
        is_synthetic_data=False,
        shard_ids=shards,
        split_manifest=manifest,
        subset_to_holdout=True,
    )
    with pytest.raises(ValueError, match="treated_to_vehicle pairing"):
        evaluate_observed_tahoe_expression_transfer(
            observed_delta=obs_delta,
            predicted_delta=pred_delta,
            dci_scores=dci,
            cell_line_ids=cell_lines,
            config=bad_veh_cfg,
        )


def test_external_aubp_stability_benchmark_gse157052_and_dataset_ev2():
    set_reproducible_seed(42)
    rng = np.random.default_rng(42)

    # 1. GSE157052 ELAVL1 KO/WT (human THP-1): ELAVL1 KO reduces stability (negative log2 half-life FC)
    genes_human = [f"ARE_GENE_{i:02d}" for i in range(40)]
    obs_gse = {g: float(-0.8 - 0.1 * (i % 5) + rng.normal(0.0, 0.08)) for i, g in enumerate(genes_human)}
    # Predict 35 of 40 genes accurately
    pred_gse = {g: float(obs_gse[g] + rng.normal(0.0, 0.10)) for g in genes_human[:35]}

    clean_manifest = CalibrationProvenanceManifest(
        manifest_id="aubp_cal_manifest_v1",
        revision="r1",
        training_accessions=("ENCSR000EEO",),
        calibration_accessions=("POSTAR3_CLIP_0012",),
        feature_source_accessions=("GENCODE_V44_3UTR",),
    )

    res_gse = evaluate_external_aubp_stability_benchmark(
        GSE157052_ELAVL1_STUDY,
        obs_gse,
        pred_gse,
        prediction_units="log2_half_life_fold_change",
        provenance_manifest=clean_manifest,
        seed=42,
    )
    assert res_gse.study_accession == "GSE157052"
    assert res_gse.n_genes_evaluated == 35
    assert res_gse.coverage_fraction == pytest.approx(35 / 40)
    assert res_gse.mae < res_gse.zero_effect_mae
    assert res_gse.mae_improvement_vs_zero > 0.5
    assert res_gse.delta_mae_ci_95[1] < 0.0
    assert res_gse.sign_accuracy == 1.0
    assert res_gse.zero_effect_sign_accuracy == 0.0
    assert res_gse.pearson_r > 0.65
    assert res_gse.spearman_r > 0.60
    assert res_gse.calibration_holdout_verified is True
    assert res_gse.calibration_holdout_status == "verified_manifest"
    assert res_gse.provenance_manifest_id == "aubp_cal_manifest_v1"

    # 2. Calibration provenance leakage rejection (series + constituent GSM + alias)
    with pytest.raises(ValueError, match="Calibration holdout violation"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            calibration_provenance_studies=["GSE157052"],
        )

    # Codex P1 #6 regression A: omitted provenance is NEVER verified
    with pytest.raises(ValueError, match="unverified_unknown_provenance"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
        )
    unver = evaluate_external_aubp_stability_benchmark(
        GSE157052_ELAVL1_STUDY,
        obs_gse,
        pred_gse,
        require_verified_holdout=False,
    )
    assert unver.calibration_holdout_verified is False
    assert unver.calibration_holdout_status == "unverified_unknown_provenance"

    # Legacy study list without pinned manifest cannot mark verified
    with pytest.raises(ValueError, match="unverified_missing_manifest"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            calibration_provenance_studies=["ENCSR000EEO"],
        )
    unver_list = evaluate_external_aubp_stability_benchmark(
        GSE157052_ELAVL1_STUDY,
        obs_gse,
        pred_gse,
        calibration_provenance_studies=["ENCSR000EEO"],
        require_verified_holdout=False,
    )
    assert unver_list.calibration_holdout_verified is False
    assert unver_list.calibration_holdout_status == "unverified_missing_manifest"

    # Incomplete manifest (missing feature_source_accessions) cannot mark verified
    incomplete_manifest = CalibrationProvenanceManifest(
        manifest_id="incomplete_v1",
        revision="r1",
        training_accessions=("ENCSR000EEO",),
        calibration_accessions=("POSTAR3_CLIP_0012",),
    )
    with pytest.raises(ValueError, match="unverified_incomplete_manifest"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            provenance_manifest=incomplete_manifest,
        )

    # Codex P1 #6 regression B: GSM4751731 (constituent of GSE157052) triggers holdout violation
    with pytest.raises(ValueError, match="Calibration holdout violation"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            calibration_provenance_studies=["GSM4751731"],
        )
    leaked_manifest = CalibrationProvenanceManifest(
        manifest_id="leaked_v1",
        revision="r1",
        training_accessions=("ENCSR000EEO",),
        calibration_accessions=("POSTAR3_CLIP_0012",),
        feature_source_accessions=("GENCODE_V44_3UTR",),
        reused_source_accessions=("gsm4751731_rep2",),
    )
    with pytest.raises(ValueError, match="Calibration holdout violation"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            provenance_manifest=leaked_manifest,
        )

    # Custom canonical alias resolution catches transitive reused-source IDs
    alias_manifest = CalibrationProvenanceManifest(
        manifest_id="alias_v1",
        revision="r1",
        training_accessions=("CUSTOM_SRC_99",),
        calibration_accessions=("POSTAR3_CLIP_0012",),
        feature_source_accessions=("GENCODE_V44_3UTR",),
        canonical_series_aliases={"GSM4751731": ("CUSTOM_SRC_99",)},
    )
    with pytest.raises(ValueError, match="Calibration holdout violation"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            provenance_manifest=alias_manifest,
        )

    # 3. Unit mismatch rejections & explicit linear conversion
    with pytest.raises(ValueError, match="Incompatible units"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            prediction_units="decay_rate",
            provenance_manifest=clean_manifest,
        )
    with pytest.raises(ValueError, match="Incompatible units"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            prediction_units="delta_decay_rate",
            unit_scale=-1.0,
            provenance_manifest=clean_manifest,
        )
    with pytest.raises(ValueError, match="Silent unit conversion"):
        evaluate_external_aubp_stability_benchmark(
            GSE157052_ELAVL1_STUDY,
            obs_gse,
            pred_gse,
            prediction_units="ln_half_life_fold_change",
            provenance_manifest=clean_manifest,
        )

    pred_ln = {g: val * math.log(2.0) for g, val in pred_gse.items()}
    res_ln = evaluate_external_aubp_stability_benchmark(
        GSE157052_ELAVL1_STUDY,
        obs_gse,
        pred_ln,
        prediction_units="ln_half_life_fold_change",
        unit_scale=1.0 / math.log(2.0),
        provenance_manifest=clean_manifest,
    )
    assert res_ln.mae == pytest.approx(res_gse.mae, abs=1e-10)

    # 4. Dataset_EV2 mouse BMDM TTP KO/WT 3h vs 6h kept strictly separate
    assert set(CANONICAL_AUBP_STUDY_SPECS.keys()) == {
        "GSE157052_ELAVL1",
        "Dataset_EV2_TTP_3h",
        "Dataset_EV2_TTP_6h",
    }
    genes_mouse = [f"Bmdm_Are_{i:02d}" for i in range(30)]
    obs_3h = {g: float(1.1 + 0.05 * i + rng.normal(0.0, 0.06)) for i, g in enumerate(genes_mouse)}
    obs_6h = {g: float(0.45 + 0.03 * i + rng.normal(0.0, 0.06)) for i, g in enumerate(genes_mouse)}
    pred_3h = {g: float(obs_3h[g] + rng.normal(0.0, 0.09)) for g in genes_mouse}
    pred_6h = {g: float(obs_6h[g] + rng.normal(0.0, 0.09)) for g in genes_mouse}

    ev2_manifest = CalibrationProvenanceManifest(
        manifest_id="ev2_cal_manifest_v1",
        revision="r1",
        training_accessions=("GSE157052",),
        calibration_accessions=("ENCSR000EEO",),
        feature_source_accessions=("GENCODE_VM25_3UTR",),
    )
    ev2_res = evaluate_mouse_ttp_timepoints_separately(
        obs_3h,
        obs_6h,
        pred_3h,
        pred_6h,
        provenance_manifest=ev2_manifest,
        seed=42,
    )
    assert set(ev2_res.keys()) == {"3h", "6h"}
    assert ev2_res["3h"].assay_timepoint == "3h"
    assert ev2_res["6h"].assay_timepoint == "6h"
    assert ev2_res["3h"].calibration_holdout_verified is True
    assert ev2_res["3h"].zero_effect_mae != pytest.approx(ev2_res["6h"].zero_effect_mae)
    assert ev2_res["3h"].mae < ev2_res["3h"].zero_effect_mae
    assert ev2_res["6h"].mae < ev2_res["6h"].zero_effect_mae

    for bad_ev2_acc in ("Dataset_EV2", "GSE63466", "GSE63468"):
        with pytest.raises(ValueError, match="Calibration holdout violation"):
            evaluate_mouse_ttp_timepoints_separately(
                obs_3h,
                obs_6h,
                pred_3h,
                pred_6h,
                calibration_provenance_studies=[bad_ev2_acc],
            )

    pooled_spec = ExternalAUBPStudySpec(
        study_accession="Dataset_EV2",
        regulator_symbol="ZFP36",
        species="mouse",
        assay_timepoint="pooled_3h_6h",
    )
    with pytest.raises(ValueError, match="distinct timepoints"):
        evaluate_mouse_ttp_timepoints_separately(
            obs_3h,
            obs_6h,
            pred_3h,
            pred_6h,
            spec_3h=pooled_spec,
            spec_6h=DATASET_EV2_TTP_6H_STUDY,
        )


def test_clip_prior_ablation_degree_matched_permutation_leakage_and_liftover():
    set_reproducible_seed(42)

    # 1. Exact per-regulator & per-gene degree preservation under degree_matched_permute_edges
    bipartite = {
        ("ZFP36", "G1"): 0.9,
        ("ZFP36", "G2"): 0.8,
        ("ZFP36", "G3"): 0.7,
        ("ELAVL1", "G2"): 0.85,
        ("ELAVL1", "G4"): 0.75,
        ("KHSRP", "G1"): 0.65,
        ("KHSRP", "G5"): 0.60,
        ("KHSRP", "G6"): 0.55,
    }
    perm1, ok1 = degree_matched_permute_edges(bipartite, seed=42)
    perm2, ok2 = degree_matched_permute_edges(bipartite, seed=42)
    assert ok1 is True and ok2 is True
    assert perm1 == perm2
    assert set(perm1.keys()) != set(bipartite.keys())
    assert Counter(r for r, _ in perm1) == Counter(r for r, _ in bipartite)
    assert Counter(g for _, g in perm1) == Counter(g for _, g in bipartite)

    # 2. Motif-only vs motif+CLIP vs degree-matched permutation on held-out targets
    regs = ["ZFP36", "ELAVL1", "KHSRP"]
    genes = [f"G{i:02d}" for i in range(24)]
    pos_pairs = {("ZFP36", f"G{i:02d}") for i in range(0, 8)} | {
        ("ELAVL1", f"G{i:02d}") for i in range(8, 16)
    } | {("KHSRP", f"G{i:02d}") for i in range(16, 20)}

    # Motif edges cover only half of positives + some false positives (typed by species/assembly)
    motif_edges = []
    for i, (r, g) in enumerate(sorted(pos_pairs)):
        if i % 2 == 0:
            motif_edges.append(
                {
                    "regulator": r,
                    "gene": g,
                    "weight": 0.40,
                    "evidence_tier": "motif_heuristic",
                    "species": "mouse" if r == "ZFP36" else "human",
                    "assembly": "mm10" if r == "ZFP36" else "hg38",
                }
            )
    for r, g in [("ZFP36", "G21"), ("ELAVL1", "G22"), ("KHSRP", "G23"), ("ZFP36", "G20")]:
        motif_edges.append(
            {
                "regulator": r,
                "gene": g,
                "weight": 0.35,
                "evidence_tier": "motif_heuristic",
                "species": "mouse" if r == "ZFP36" else "human",
                "assembly": "mm10" if r == "ZFP36" else "hg38",
            }
        )

    # CLIP edges carry full provenance, liftover outcomes, and cover remaining/strong positives
    clip_edges = [
        {
            "regulator": r,
            "gene": g,
            "weight": 0.90,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP" if r == "ELAVL1" else "HITS-CLIP",
            "species": "mouse" if r == "ZFP36" else "human",
            "assembly": "mm9->mm10" if r == "ZFP36" else "hg38",
            "liftover_status": "mapped" if r == "ZFP36" else "native",
            "accession": "GSE60043" if r == "ZFP36" else "ENCSR000EEO",
            "context": "BMDM_LPS" if r == "ZFP36" else "K562",
        }
        for (r, g) in sorted(pos_pairs)
    ]

    held_out_targets = [
        {
            "species": "mouse" if r == "ZFP36" else "human",
            "assembly": "mm10" if r == "ZFP36" else "hg38",
            "context": "BMDM_LPS" if r == "ZFP36" else "K562",
            "regulator": r,
            "gene": g,
            "label": 1.0 if (r, g) in pos_pairs else 0.0,
        }
        for r in regs
        for g in genes
    ]

    # 3. mm9->mm10 strand-aware liftover audit (mapped + ambiguous + dropped == total)
    intervals = [
        {"status": "mapped", "source_strand": "+", "target_strand": "+"},
        {"status": "mapped", "source_strand": "-", "target_strand": "+"},  # strand inversion is still mapped
        {"status": "mapped", "source_strand": "+", "target_strand": "."},  # invalid strand -> ambiguous
        {"status": "ambiguous", "n_target_hits": 2},
        {"status": "dropped", "n_target_hits": 0},
        {"target_chrom": "chr1", "target_start": 100, "target_end": 200, "target_strand": "+"},
        {"target_chrom": None, "target_start": None, "target_end": None},
    ]
    lo_audit = audit_liftover_intervals(
        intervals, source_assembly="mm9", target_assembly="mm10", strand_aware=True
    )
    assert lo_audit.n_total_intervals == len(intervals)
    assert lo_audit.n_mapped == 3
    assert lo_audit.n_ambiguous == 2
    assert lo_audit.n_dropped == 2
    assert lo_audit.n_mapped + lo_audit.n_ambiguous + lo_audit.n_dropped == lo_audit.n_total_intervals

    with pytest.raises(ValueError, match="interval conservation violated"):
        LiftoverAuditSummary(
            source_assembly="mm9",
            target_assembly="mm10",
            strand_aware=True,
            n_total_intervals=10,
            n_mapped=5,
            n_ambiguous=2,
            n_dropped=2,
        )

    res = evaluate_clip_prior_ablation(
        motif_edges,
        held_out_targets,
        held_out_study_accession="GSE_HELDOUT_999",
        clip_edges=clip_edges,
        target_mode="binding",
        liftover_audit=lo_audit,
        n_permutations=8,
        seed=42,
    )
    assert res.degree_matching_verified is True
    assert res.motif_plus_clip.auroc > res.motif_only.auroc
    assert res.motif_plus_clip.auprc > res.motif_only.auprc
    assert res.motif_plus_clip.auroc > res.degree_matched_permutation.auroc + 0.25
    assert res.delta_auroc_clip_vs_motif > 0.0
    assert res.delta_auroc_clip_vs_perm > 0.25
    assert res.liftover_audit == lo_audit
    assert res.to_dict()["edge_provenance_summary"]["held_out_isolation_verified"] is True

    # 4. Held-out study peak leakage rejection
    with pytest.raises(ValueError, match="Held-out study peak/target leakage detected"):
        evaluate_clip_prior_ablation(
            motif_edges,
            held_out_targets,
            held_out_study_accession="GSE60043",
            clip_edges=clip_edges,
        )

    # 5. Missing experimental metadata rejection
    bad_clip = [dict(clip_edges[0])]
    del bad_clip[0]["context"]
    with pytest.raises(ValueError, match="missing required provenance metadata fields"):
        evaluate_clip_prior_ablation(
            motif_edges,
            held_out_targets,
            held_out_study_accession="GSE_HELDOUT_999",
            clip_edges=bad_clip,
        )

    # 6. Invalid motif evidence_tier rejection
    bad_motif = [{"regulator": "ZFP36", "gene": "G00", "weight": 0.5, "evidence_tier": "prior_only"}]
    with pytest.raises(ValueError, match="unrecognized evidence_tier"):
        evaluate_clip_prior_ablation(
            bad_motif,
            held_out_targets,
            held_out_study_accession="GSE_HELDOUT_999",
            clip_edges=clip_edges,
        )

    # 7. HeteroData prior edge ingestion works without mutating caller HeteroData
    hd = HeteroData()
    hd.schema_version = SCHEMA_VERSION
    hd["regulator"].x = torch.zeros((2, len(NODE_FEATURE_SCHEMAS["regulator"])))
    hd["regulator"].regulator_symbols = ["ZFP36", "ELAVL1"]
    hd["gene"].x = torch.zeros((4, len(NODE_FEATURE_SCHEMAS["gene"])))
    hd["gene"].gene_symbols = ["G00", "G01", "G08", "G09"]
    et = ("regulator", "candidate_regulation", "gene")
    hd[et].edge_index = torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]], dtype=torch.long)
    hd[et].edge_attr = torch.tensor(
        [
            [0.4, 0.8, EVIDENCE_TIER_FACTORS["motif_heuristic"], 0.0, 0.0],
            [0.9, 0.9, EVIDENCE_TIER_FACTORS["experimental_matching_context"], 0.0, 0.0],
            [0.4, 0.8, EVIDENCE_TIER_FACTORS["motif_heuristic"], 0.0, 0.0],
            [0.9, 0.9, EVIDENCE_TIER_FACTORS["experimental_matching_context"], 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    hd[et].evidence_tier_id = torch.tensor(
        [
            EVIDENCE_TIER_TO_ID["motif_heuristic"],
            EVIDENCE_TIER_TO_ID["experimental_matching_context"],
            EVIDENCE_TIER_TO_ID["motif_heuristic"],
            EVIDENCE_TIER_TO_ID["experimental_matching_context"],
        ],
        dtype=torch.long,
    )
    hd[et].edge_metadata = [
        {"evidence_tier": "motif_heuristic", "species": "mouse", "assembly": "mm10"},
        {
            "evidence_tier": "experimental_matching_context",
            "assay": "HITS-CLIP",
            "species": "mouse",
            "assembly": "mm10",
            "liftover_status": "native",
            "accession": "GSE60043",
            "context": "BMDM",
        },
        {"evidence_tier": "motif_heuristic", "species": "human", "assembly": "hg38"},
        {
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg38",
            "liftover_status": "native",
            "accession": "ENCSR000EEO",
            "context": "K562",
        },
    ]
    hd_targets = [
        {"species": "mouse", "assembly": "mm10", "context": "BMDM", "regulator": "ZFP36", "gene": "G00", "label": 1.0},
        {"species": "mouse", "assembly": "mm10", "context": "BMDM", "regulator": "ZFP36", "gene": "G01", "label": 1.0},
        {"species": "mouse", "assembly": "mm10", "context": "BMDM", "regulator": "ZFP36", "gene": "G08", "label": 0.0},
        {"species": "mouse", "assembly": "mm10", "context": "BMDM", "regulator": "ZFP36", "gene": "G09", "label": 0.0},
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "G08", "label": 1.0},
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "G09", "label": 1.0},
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "G00", "label": 0.0},
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "G01", "label": 0.0},
    ]
    hd_res = evaluate_clip_prior_ablation(
        hd, hd_targets, held_out_study_accession="GSE_OTHER", n_permutations=4, seed=42
    )
    assert hd_res.n_motif_edges == 2 and hd_res.n_clip_edges == 2
    assert hd[et].edge_index.device.type == "cpu"


def test_clip_ablation_mixed_species_liftover_context_and_orthology_codex_p1_7():
    # Codex P1 #7 negative test: murine mm10 BMDM ELAVL1->ACTB edge vs human hg38 K562 targets.
    human_targets = [
        {
            "species": "human",
            "assembly": "hg38",
            "context": "K562",
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "label": 1.0,
        },
        {
            "species": "human",
            "assembly": "hg38",
            "context": "K562",
            "regulator": "ELAVL1",
            "gene": "GAPDH",
            "label": 0.0,
        },
    ]
    mouse_clip_edge = [
        {
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "iCLIP",
            "species": "mouse",
            "assembly": "mm10",
            "liftover_status": "native",
            "accession": "GSE_MOUSE_BMDM",
            "context": "BMDM",
        }
    ]
    # 1. Mixed-species murine edge MUST NOT raise human motif+CLIP AUROC above baseline 0.5
    mixed_res = evaluate_clip_prior_ablation(
        [],
        human_targets,
        held_out_study_accession="GSE_HUMAN_K562_HOLDOUT",
        clip_edges=mouse_clip_edge,
        n_permutations=4,
        seed=42,
    )
    assert mixed_res.motif_only.auroc == pytest.approx(0.5)
    assert mixed_res.motif_plus_clip.auroc == pytest.approx(0.5)
    assert mixed_res.edge_provenance_summary["n_clip_edges_scored_same_species"] == 0
    assert mixed_res.edge_provenance_summary["n_clip_edges_excluded_species_mismatch"] == 1
    assert mixed_res.cross_species_motif_plus_clip is None

    # 2. Explicit cross-species orthology map creates a SEPARATE arm without contaminating same-species arm
    ortho_map = VersionedOrthologyMap(
        map_id="mm10_to_hg38_probe",
        version="v1.0",
        source_taxon_id="mouse",
        target_taxon_id="human",
        source_assembly="mm10",
        target_assembly="hg38",
        regulator_pairs={"ELAVL1": ("ELAVL1",)},
        gene_pairs={"ACTB": ("ACTB",)},
    )
    xs_res = evaluate_clip_prior_ablation(
        [],
        human_targets,
        held_out_study_accession="GSE_HUMAN_K562_HOLDOUT",
        clip_edges=mouse_clip_edge,
        allowed_contexts=("K562", "BMDM"),
        cross_species_orthology_map=ortho_map,
        n_permutations=4,
        seed=42,
    )
    assert xs_res.motif_plus_clip.auroc == pytest.approx(0.5)
    assert xs_res.cross_species_motif_plus_clip is not None
    assert xs_res.cross_species_motif_plus_clip.auroc == pytest.approx(1.0)
    assert xs_res.cross_species_orthology_summary["n_projected_edges"] == 1

    # 3. Same-species assembly mismatch (hg19 vs hg38), context mismatch (HeLa vs K562),
    # versioned ID mismatch (.15 vs .16), and ambiguous/dropped liftover outcomes are excluded
    filtered_edges = [
        {
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg19",
            "accession": "ENCSR_HG19",
            "context": "K562",
        },
        {
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg38",
            "accession": "ENCSR_HELA",
            "context": "HeLa",
        },
        {
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "mm9->hg38",
            "liftover_status": "ambiguous",
            "accession": "ENCSR_AMB",
            "context": "K562",
        },
        {
            "regulator": "ELAVL1",
            "gene": "ACTB",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg19->hg38",
            "liftover_status": "dropped",
            "accession": "ENCSR_DROP",
            "context": "K562",
        },
    ]
    filt_res = evaluate_clip_prior_ablation(
        [],
        human_targets,
        held_out_study_accession="GSE_HUMAN_K562_HOLDOUT",
        clip_edges=filtered_edges,
        n_permutations=2,
        seed=42,
    )
    assert filt_res.motif_plus_clip.auroc == pytest.approx(0.5)
    assert filt_res.edge_provenance_summary["n_clip_edges_scored_same_species"] == 0
    assert filt_res.edge_provenance_summary["n_clip_edges_excluded_assembly_mismatch"] == 1
    assert filt_res.edge_provenance_summary["n_clip_edges_excluded_context_mismatch"] == 1
    assert filt_res.edge_provenance_summary["n_clip_edges_excluded_liftover"] == 2

    # Versioned Ensembl ID mismatch does not join
    ver_targets = [
        {
            "species": "human",
            "assembly": "hg38",
            "context": "K562",
            "regulator": "ELAVL1",
            "regulator_id": "ENSG00000066044.16",
            "gene": "ACTB",
            "gene_id": "ENSG00000075624.16",
            "label": 1.0,
        },
        {
            "species": "human",
            "assembly": "hg38",
            "context": "K562",
            "regulator": "ELAVL1",
            "regulator_id": "ENSG00000066044.16",
            "gene": "GAPDH",
            "gene_id": "ENSG00000111640.15",
            "label": 0.0,
        },
    ]
    ver_edge = [
        {
            "regulator": "ELAVL1",
            "regulator_id": "ENSG00000066044.16",
            "gene": "ACTB",
            "gene_id": "ENSG00000075624.15",
            "weight": 1.0,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg38",
            "accession": "ENCSR_OLD_VER",
            "context": "K562",
        }
    ]
    ver_res = evaluate_clip_prior_ablation(
        [],
        ver_targets,
        held_out_study_accession="GSE_VER_HOLDOUT",
        clip_edges=ver_edge,
        n_permutations=2,
        seed=42,
    )
    assert ver_res.motif_plus_clip.auroc == pytest.approx(0.5)

    # Bare untyped {(reg, gene): label} target dicts are rejected
    with pytest.raises(ValueError, match="Typed join keys required"):
        evaluate_clip_prior_ablation(
            [],
            {("ELAVL1", "ACTB"): 1.0, ("ELAVL1", "GAPDH"): 0.0},
            held_out_study_accession="GSE_HUMAN_K562_HOLDOUT",
            clip_edges=mouse_clip_edge,
        )

    # Canonicalized accession leakage rejects GSM4751731 edge when holding out GSE157052
    leaked_gsm_edge = [dict(mouse_clip_edge[0], species="human", assembly="hg38", context="K562", accession="GSM4751731")]
    with pytest.raises(ValueError, match="Held-out study peak/target leakage detected"):
        evaluate_clip_prior_ablation(
            [],
            human_targets,
            held_out_study_accession="GSE157052",
            clip_edges=leaked_gsm_edge,
        )


def test_clip_ablation_paired_bootstrap_uses_all_permutations_codex_p2_8(monkeypatch):
    # Codex P2 #8 regression: two differing permutation draws where draw 0 equals CLIP scores
    # (delta=0) and draw 1 inverts scores on positives/negatives. Bootstrap CIs must subtract the
    # mean across ALL null permutations in every paired resample (never collapse to (0, 0)).
    from utrnnet.evaluation import external_aubp_benchmark as mod

    pos_genes = [f"P{i}" for i in range(6)]
    neg_genes = [f"N{i}" for i in range(6)]
    targets = [
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": g, "label": 1.0}
        for g in pos_genes
    ] + [
        {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": g, "label": 0.0}
        for g in neg_genes
    ]
    clip_edges = [
        {
            "regulator": "ELAVL1",
            "gene": g,
            "weight": 0.9,
            "evidence_tier": "experimental_matching_context",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg38",
            "liftover_status": "native",
            "accession": "ENCSR000EEO",
            "context": "K562",
        }
        for g in pos_genes
    ]

    draw_counter = {"i": 0}

    def _fake_perm(edge_weights, *, candidate_genes=None, seed=42, n_swaps_multiplier=25):
        idx = draw_counter["i"]
        draw_counter["i"] += 1
        if idx == 0:
            # First draw matches CLIP exactly -> delta=0 if only draw 0 were used
            return dict(edge_weights), True
        # Second draw assigns weights mostly to negatives -> strong positive delta
        return {("ELAVL1", g): 0.9 for g in neg_genes[:4]} | {("ELAVL1", g): 0.9 for g in pos_genes[:2]}, True

    monkeypatch.setattr(mod, "degree_matched_permute_edges", _fake_perm)

    res = evaluate_clip_prior_ablation(
        [],
        targets,
        held_out_study_accession="GSE_BOOT_HOLDOUT",
        clip_edges=clip_edges,
        resampling_unit="gene",
        n_permutations=2,
        n_bootstrap=400,
        seed=42,
    )
    assert res.resampling_unit == "gene"
    assert res.n_resampling_units == 12
    assert res.delta_auroc_clip_vs_perm > 0.20
    assert res.delta_auprc_clip_vs_perm > 0.20
    auroc_ci = res.paired_delta_ci_95["delta_auroc_clip_vs_perm"]
    auprc_ci = res.paired_delta_ci_95["delta_auprc_clip_vs_perm"]
    assert auroc_ci != (0.0, 0.0)
    assert auprc_ci != (0.0, 0.0)
    assert auroc_ci[0] > 0.0 and auroc_ci[0] <= res.delta_auroc_clip_vs_perm <= auroc_ci[1]
    assert auprc_ci[0] > 0.0 and auprc_ci[0] <= res.delta_auprc_clip_vs_perm <= auprc_ci[1]

    # Cluster resampling unit validation
    with pytest.raises(ValueError, match="requires non-empty resampling_group"):
        evaluate_clip_prior_ablation(
            [],
            targets,
            held_out_study_accession="GSE_BOOT_HOLDOUT",
            clip_edges=clip_edges,
            resampling_unit="cluster",
            n_permutations=1,
            n_bootstrap=10,
        )


def test_ifibyne_validation_report_mechanistic_prior_provenance_distinction(tmp_path: Path):
    set_reproducible_seed(42)
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=12, n_val=4, n_test=8, seed=42)
    batch = datasets["test"].as_batch()
    model = UTRNNetV02PerturbationModel(
        hidden_channels=16,
        state_dim=int(batch.state_vectors.shape[1]),
        num_layers=1,
        heads=2,
        dropout=0.0,
        scaffold_graph=scaffold,
    )
    report = run_ifibyne_validation_suite(
        scaffold,
        datasets["test"],
        model=model,
        output_dir=tmp_path / "ifibyne_out",
    )
    assert isinstance(report, IFIBYNEValidationReport)
    assert report.validation_stage == "mechanistic_prior_consistency"
    expected_notice = (
        "Evaluates mechanistic propagation of v_intrinsic and cis-topology priors; "
        "independent empirical perturbation outcomes are required for biological acceptance."
    )
    assert report.biological_acceptance_notice == expected_notice
    d = report.to_dict()
    assert d["validation_stage"] == "mechanistic_prior_consistency"
    assert d["biological_acceptance_notice"] == expected_notice

    saved = json.loads((tmp_path / "ifibyne_out" / "ifibyne_validation_summary.json").read_text(encoding="utf-8"))
    assert saved["validation_stage"] == "mechanistic_prior_consistency"
    assert saved["biological_acceptance_notice"] == expected_notice


def test_wrapper_callable_predictors_dataframe_aubp_and_stability_ablation():
    set_reproducible_seed(42)

    # 1. Wrapper initialized with assessment + callable model & baseline_predictor
    ood = evaluate_domain_compatibility({"A": 1.0, "B": 2.0}, {"C": 1.0, "D": 2.0})
    in_dom = _make_in_domain_assessment(0.95)
    calls = {"model": 0, "base": 0}

    def _model_fn(x: np.ndarray) -> np.ndarray:
        calls["model"] += 1
        return x * 2.0

    def _base_fn(x: np.ndarray) -> np.ndarray:
        calls["base"] += 1
        return np.zeros_like(x)

    x_in = np.array([[1.0, -2.0]], dtype=np.float32)
    wrapped_ood = TahoeGuardedInferenceWrapper(ood, model=_model_fn, baseline_predictor=_base_fn, fallback_strategy="zero_delta")
    # APA request must abstain without even calling model/baseline
    apa_res = wrapped_ood.predict("apa", model_inputs={"x": x_in})
    assert apa_res.abstained is True
    assert apa_res.output_delta is None
    assert calls["model"] == 0 and calls["base"] == 0

    expr_ood = wrapped_ood.predict("expression", model_inputs={"x": x_in})
    assert expr_ood.fallback_triggered is True
    assert np.array_equal(expr_ood.output_delta, np.zeros_like(x_in))

    wrapped_in = TahoeGuardedInferenceWrapper(in_dom, model=_model_fn, baseline_predictor=_base_fn)
    expr_in = wrapped_in.predict("expression", model_inputs={"x": x_in})
    assert expr_in.fallback_triggered is False
    assert np.allclose(expr_in.output_delta, x_in * 2.0)

    # 2. DataFrame inputs to external AUBP benchmark
    obs_df = pd.DataFrame(
        {"gene_symbol": ["G1", "G2", "G3", "G4"], "log2_half_life_fold_change": [-0.9, -0.7, -0.5, -0.3]}
    )
    pred_df = pd.DataFrame({"gene_symbol": ["G1", "G2", "G3", "G4"], "predicted_effect": [-0.85, -0.65, -0.45, -0.25]})
    df_manifest = CalibrationProvenanceManifest(
        manifest_id="df_cal_manifest_v1",
        revision="r1",
        training_accessions=("ENCSR000EEO",),
        calibration_accessions=("POSTAR3_CLIP_0012",),
        feature_source_accessions=("GENCODE_V44_3UTR",),
    )
    df_res = evaluate_external_aubp_stability_benchmark(
        GSE157052_ELAVL1_STUDY,
        obs_df,
        pred_df,
        provenance_manifest=df_manifest,
        seed=42,
    )
    assert df_res.n_genes_evaluated == 4
    assert df_res.mae == pytest.approx(0.05)

    # 3. Single-regulator degree-matched permutation & stability-mode CLIP ablation
    single_reg = {("ELAVL1", f"G{i:02d}"): 0.8 for i in range(4)}
    cand_genes = [f"G{i:02d}" for i in range(12)]
    p_single, ok_single = degree_matched_permute_edges(single_reg, candidate_genes=cand_genes, seed=42)
    assert ok_single is True
    assert len(p_single) == 4
    assert set(p_single.keys()) != set(single_reg.keys())

    stab_edges = [
        {"regulator": "ZFP36", "gene": "Tnf", "weight": 0.4, "evidence_tier": "motif_heuristic", "species": "mouse", "assembly": "mm10"},
        {"regulator": "ELAVL1", "gene": "Stat3", "weight": 0.4, "evidence_tier": "motif_heuristic", "species": "human", "assembly": "hg38"},
        {
            "regulator": "ZFP36",
            "gene": "Lif",
            "weight": 0.9,
            "evidence_tier": "direct_capture_gold",
            "assay": "PAR-CLIP",
            "species": "mouse",
            "assembly": "mm10",
            "liftover_status": "native",
            "accession": "POSTAR3_CLIP_0045",
            "context": "HEK293",
        },
        {
            "regulator": "ELAVL1",
            "gene": "Ifitm3",
            "weight": 0.9,
            "evidence_tier": "direct_capture_gold",
            "assay": "eCLIP",
            "species": "human",
            "assembly": "hg38",
            "liftover_status": "native",
            "accession": "ENCSR000EEO",
            "context": "K562",
        },
    ]
    stab_targets = pd.DataFrame(
        [
            {"species": "mouse", "assembly": "mm10", "context": "HEK293", "regulator": "ZFP36", "gene": "Tnf", "stability_effect": 0.8},
            {"species": "mouse", "assembly": "mm10", "context": "HEK293", "regulator": "ZFP36", "gene": "Lif", "stability_effect": 1.2},
            {"species": "mouse", "assembly": "mm10", "context": "HEK293", "regulator": "ZFP36", "gene": "Stat3", "stability_effect": 0.01},
            {"species": "mouse", "assembly": "mm10", "context": "HEK293", "regulator": "ZFP36", "gene": "Ifitm3", "stability_effect": 0.02},
            {"species": "mouse", "assembly": "mm10", "context": "HEK293", "regulator": "ZFP36", "gene": "Actb", "stability_effect": 0.0},
            {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "Stat3", "stability_effect": -0.8},
            {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "Ifitm3", "stability_effect": -1.2},
            {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "Tnf", "stability_effect": -0.01},
            {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "Lif", "stability_effect": -0.02},
            {"species": "human", "assembly": "hg38", "context": "K562", "regulator": "ELAVL1", "gene": "Actb", "stability_effect": 0.0},
        ]
    )
    stab_res = evaluate_clip_prior_ablation(
        stab_edges,
        stab_targets,
        held_out_study_accession="GSE_STABILITY_TEST",
        target_mode="stability",
        apply_regulator_sign=True,
        n_permutations=4,
        seed=42,
    )
    assert stab_res.target_mode == "stability"
    assert stab_res.motif_plus_clip.spearman_r > stab_res.motif_only.spearman_r
    assert stab_res.motif_plus_clip.auroc > stab_res.degree_matched_permutation.auroc
