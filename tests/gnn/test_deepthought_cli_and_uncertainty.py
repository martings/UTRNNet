"""Tests for DeepThought CLI runner, paired block bootstrap CI, Phase 2 replay manifest, and longitudinal provenance audit."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_utrnnet_v02_deepthought as deepthought_cli
from utrnnet.data.factorized_mammary import build_synthetic_mammary_cohort
from utrnnet.evaluation.longitudinal_benchmarks import (
    LongitudinalBenchmarkConfig,
    run_longitudinal_field_benchmark,
)
from utrnnet.evaluation.uncertainty import (
    BlockBootstrapCI,
    LongitudinalProvenanceAudit,
    Phase2ReplayManifest,
    build_and_verify_phase2_replay_manifest,
    build_longitudinal_provenance_audit,
    paired_block_bootstrap_ci,
)
from utrnnet.models.longitudinal_field import (
    EpochTransportCoupling,
    LongitudinalPushforwardDataset,
    build_synthetic_longitudinal_cohort,
)
from utrnnet.tahoe.mammary_compatibility import SYNTHETIC_CALIBRATION_TAG

SCRIPT_PATH = REPO_ROOT / "scripts" / "run_utrnnet_v02_deepthought.py"
BUNDLE_DIR = Path(
    os.environ.get(
        "MAMMARY_UTRNNET_BUNDLE",
        "/scratch/users/megas/scPolASeq_downstream/mammary_gland/utrnnet_v02_bundle",
    )
)
SCAFFOLD_PT = BUNDLE_DIR / "priors" / "mammary_static_scaffold_graph.pt"


def test_paired_block_bootstrap_ci_resamples_blocks_not_flat_cells():
    """Verify paired_block_bootstrap_ci resamples complete blocks identically regardless of within-block cell duplication."""
    block_deltas = [-0.10, 0.30, 0.50, 0.70]
    block_names = ["lib_A", "lib_B", "lib_C", "lib_D"]

    # 1 observation per block
    m_1 = np.array([0.40, 0.80, 1.00, 1.20])
    b_1 = np.array([0.50, 0.50, 0.50, 0.50])
    res_1 = paired_block_bootstrap_ci(
        m_1, b_1, block_names, metric_name="si_pearson", higher_is_better=True, n_boot=500, seed=17
    )

    # 25 identical cell observations per block (naive flat resampling would spuriously shrink CI width ~5x)
    m_25 = np.repeat(m_1, 25)
    b_25 = np.repeat(b_1, 25)
    blk_25 = np.repeat(block_names, 25)
    res_25 = paired_block_bootstrap_ci(
        m_25, b_25, blk_25, metric_name="si_pearson", higher_is_better=True, n_boot=500, seed=17
    )

    assert isinstance(res_1, BlockBootstrapCI)
    assert res_25.n_blocks == 4
    assert res_25.n_obs_raw == 100
    assert res_25.n_obs_valid == 100
    assert res_25.block_ids == ("lib_A", "lib_B", "lib_C", "lib_D")
    assert res_25.paired_delta == pytest.approx(float(np.mean(block_deltas)))
    assert res_25.ci_low == pytest.approx(res_1.ci_low, abs=1e-12)
    assert res_25.ci_high == pytest.approx(res_1.ci_high, abs=1e-12)
    assert res_25.p_value == pytest.approx(res_1.p_value, abs=1e-12)
    assert (res_25.ci_high - res_25.ci_low) >= 0.35


def test_paired_block_bootstrap_ci_higher_is_better_and_edge_cases():
    """Verify lower-is-better polarity, NaN filtering with warning, single-block fallback, and tied values."""
    # 1. higher_is_better=False (e.g. JSD: model < baseline is an improvement)
    m_jsd = np.array([0.05, 0.06, 0.04, 0.05, 0.07, 0.05])
    b_jsd = np.array([0.15, 0.16, 0.14, 0.15, 0.17, 0.15])
    blks = ["rep1", "rep1", "rep2", "rep2", "rep3", "rep4"]
    res_jsd = paired_block_bootstrap_ci(
        m_jsd, b_jsd, blks, metric_name="jsd", higher_is_better=False, n_boot=400, seed=7
    )
    assert res_jsd.paired_delta < 0.0
    assert res_jsd.directional_improvement == pytest.approx(-res_jsd.paired_delta)
    assert res_jsd.directional_improvement > 0.0
    assert res_jsd.improvement_ci_low == pytest.approx(-res_jsd.ci_high)
    assert res_jsd.improvement_ci_high == pytest.approx(-res_jsd.ci_low)

    # 2. NaN/Inf/None filtering with RuntimeWarning
    m_nan = np.array([0.8, np.nan, 0.9, 0.7, np.inf, 0.85])
    b_nan = np.array([0.5, 0.5, 0.6, 0.4, 0.5, 0.5])
    blk_nan = ["b1", "b1", "b2", "b3", "b3", None]
    with pytest.warns(RuntimeWarning, match="Filtered 3/6"):
        res_nan = paired_block_bootstrap_ci(m_nan, b_nan, blk_nan, metric_name="si", n_boot=200, seed=3)
    assert res_nan.n_obs_raw == 6
    assert res_nan.n_obs_valid == 3
    assert res_nan.n_nan_filtered == 3
    assert len(res_nan.warnings) == 1

    # 3. Single block edge case
    with pytest.warns(RuntimeWarning, match="Only 1 unique block"):
        res_single = paired_block_bootstrap_ci(
            [0.8, 0.9], [0.5, 0.6], ["only_lib", "only_lib"], metric_name="single", n_boot=200, seed=5
        )
    assert res_single.n_blocks == 1
    assert res_single.ci_low == pytest.approx(res_single.paired_delta)
    assert res_single.ci_high == pytest.approx(res_single.paired_delta)
    assert res_single.p_value == 1.0

    # 4. Exact zero-tie across all blocks
    res_tie = paired_block_bootstrap_ci(
        [0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], ["b1", "b2", "b3", "b4"], n_boot=200, seed=5
    )
    assert res_tie.paired_delta == 0.0
    assert res_tie.ci_low == 0.0 and res_tie.ci_high == 0.0
    assert res_tie.p_value == 1.0
    assert res_tie.bootstrap_p_value == 1.0

    # 5. Constant positive delta across 8 blocks -> zero bootstrap spread but valid exact sign-flip p-value
    res_const = paired_block_bootstrap_ci(
        [0.7] * 8, [0.5] * 8, [f"b{i}" for i in range(8)], n_boot=200, seed=5
    )
    assert res_const.ci_low == pytest.approx(0.2)
    assert res_const.ci_high == pytest.approx(0.2)
    assert res_const.permutation_p_value == pytest.approx(2.0 / 256.0)

    # 6. Median statistic and one-sided alternative
    res_med = paired_block_bootstrap_ci(
        [0.8, 0.9, 0.7, 0.85, 0.95, 0.75],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ["b1", "b1", "b2", "b2", "b3", "b4"],
        statistic="median",
        alternative="greater",
        n_boot=200,
        seed=5,
    )
    assert res_med.paired_delta == pytest.approx(0.325)
    assert res_med.p_value < 0.25

    # 6b. Codex P2 #10 six-block median regression: mean deltas are all +33.33, medians are all 0.0
    m_six = np.tile([100.0, 0.0, 0.0], 6)
    b_six = np.tile([0.0, 0.0, 0.0], 6)
    blk_six = np.repeat([f"blk_{i}" for i in range(6)], 3)
    res_six_two = paired_block_bootstrap_ci(
        m_six, b_six, blk_six, statistic="median", alternative="two-sided", n_boot=500, seed=13
    )
    assert res_six_two.paired_delta == pytest.approx(0.0)
    assert res_six_two.ci_low == pytest.approx(0.0)
    assert res_six_two.ci_high == pytest.approx(0.0)
    assert res_six_two.p_value == pytest.approx(1.0)
    assert res_six_two.permutation_p_value == pytest.approx(1.0)

    res_six_gt = paired_block_bootstrap_ci(
        m_six, b_six, blk_six, statistic="median", alternative="greater", n_boot=500, seed=13
    )
    assert res_six_gt.p_value == pytest.approx(1.0)

    # 6c. Monte Carlo median block-swap path (B > 12)
    m_mc = np.tile([100.0, 0.0, 0.0], 14)
    b_mc = np.tile([0.0, 0.0, 0.0], 14)
    blk_mc = np.repeat([f"blk_{i:02d}" for i in range(14)], 3)
    res_mc = paired_block_bootstrap_ci(
        m_mc, b_mc, blk_mc, statistic="median", alternative="two-sided", n_boot=200, seed=13
    )
    assert res_mc.paired_delta == pytest.approx(0.0)
    assert res_mc.p_value == pytest.approx(1.0)

    # 7. Invalid inputs
    with pytest.raises(ValueError, match="Length mismatch"):
        paired_block_bootstrap_ci([1.0, 2.0], [1.0], ["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        paired_block_bootstrap_ci([], [], [])
    with pytest.raises(ValueError, match="ci must be in"):
        paired_block_bootstrap_ci([1.0], [0.5], ["a"], ci=1.2)


def test_phase2_replay_manifest_synthetic_bundle_and_disconnected_audit(tmp_path: Path):
    """Verify replay manifest SHA-256, tier mapping, intentional vs unexpected disconnected proteins, and partial bundle support."""
    scaffold, _ = build_synthetic_mammary_cohort(n_genes=4, n_train=8, n_val=4, n_test=4, seed=19)
    # Disconnect regulator 0 intentionally and cpa_factor 0 unexpectedly
    sc = scaffold.clone()
    for etype in list(sc.edge_types):
        ei = sc[etype].edge_index
        keep = torch.ones(ei.shape[1], dtype=torch.bool)
        if etype[0] == "regulator":
            keep &= ei[0] != 0
        if etype[2] == "regulator":
            keep &= ei[1] != 0
        if etype[0] == "cpa_factor":
            keep &= ei[0] != 0
        if etype[2] == "cpa_factor":
            keep &= ei[1] != 0
        sc[etype].edge_index = ei[:, keep]
        sc[etype].edge_attr = sc[etype].edge_attr[keep]
        sc[etype].edge_attr_missing_mask = sc[etype].edge_attr_missing_mask[keep]
        sc[etype].evidence_tier_id = sc[etype].evidence_tier_id[keep]
        sc[etype].is_candidate_only = sc[etype].is_candidate_only[keep]
        if hasattr(sc[etype], "evidence_tier_labels"):
            sc[etype].evidence_tier_labels = [
                lbl for lbl, k in zip(sc[etype].evidence_tier_labels, keep.tolist()) if k
            ]

    bdir = tmp_path / "syn_bundle"
    (bdir / "priors").mkdir(parents=True)
    sc_path = bdir / "priors" / "mammary_static_scaffold_graph.pt"
    torch.save(sc, sc_path)

    import hashlib

    sc_sha = hashlib.sha256(sc_path.read_bytes()).hexdigest()
    man_path = bdir / "manifest.json"
    man_path.write_text(
        json.dumps(
            {
                "schema_version": "synthetic-phase2/v0.2",
                "created_utc": "2026-12-18T00:00:00Z",
                "genome_assembly": "GRCm38",
                "gene_annotation": "GENCODE_vM25",
                "artifacts": [{"path": "priors/mammary_static_scaffold_graph.pt", "sha256": sc_sha}],
            }
        ),
        encoding="utf-8",
    )
    man_sha = hashlib.sha256(man_path.read_bytes()).hexdigest()
    (bdir / "checksums.sha256").write_text(
        f"{man_sha}  manifest.json\n{sc_sha}  priors/mammary_static_scaffold_graph.pt\n",
        encoding="utf-8",
    )

    intentional_id = str(sc["regulator"].node_ids[0])
    unexpected_id = str(sc["cpa_factor"].node_ids[0])
    out_man = tmp_path / "replay_manifest.json"
    manifest = build_and_verify_phase2_replay_manifest(
        bdir,
        scaffold_path=sc_path,
        generator_commit="deadbeef",
        verify_via_phase3_loader=True,
        output_manifest_path=out_man,
        intentional_exclusions=[intentional_id],
    )
    assert isinstance(manifest, Phase2ReplayManifest)
    assert manifest.scaffold_checksum_verified is True
    assert manifest.bundle_manifest_sha256 == man_sha
    assert manifest.scaffold_sha256 == sc_sha
    assert manifest.generator_commit == "deadbeef"
    assert manifest.genome_assembly == "GRCm38/GENCODE_vM25"
    assert manifest.schema_valid is True
    assert manifest.node_counts["gene"] == 4
    assert manifest.node_counts["pas"] == 12
    assert "experimental_matching_context" in manifest.evidence_tier_counts
    assert len(manifest.intentional_exclusions) == 1
    assert manifest.intentional_exclusions[0]["node_label"] == intentional_id
    assert len(manifest.unexpected_disconnected_proteins) == 1
    assert manifest.unexpected_disconnected_proteins[0]["node_label"] == unexpected_id
    assert manifest.phase3_loader_verified is False
    assert manifest.phase3_loader_status == "skipped_partial_bundle"
    assert out_man.is_file()


@pytest.mark.skipif(
    not (BUNDLE_DIR.is_dir() and SCAFFOLD_PT.is_file()),
    reason="utrnnet_v02_bundle or mammary_static_scaffold_graph.pt not present on disk",
)
def test_phase2_replay_manifest_real_bundle(tmp_path: Path):
    """Verify Phase 2 replay manifest and Phase 3 loader conservation on real mammary_gland/utrnnet_v02_bundle/."""
    out_man = tmp_path / "real_phase2_replay_manifest.json"
    manifest = build_and_verify_phase2_replay_manifest(
        BUNDLE_DIR,
        scaffold_path=SCAFFOLD_PT,
        tier="tier_a",
        verify_via_phase3_loader=True,
        output_manifest_path=out_man,
    )
    assert manifest.schema_valid is True
    assert manifest.scaffold_checksum_verified is True
    assert manifest.node_counts["gene"] == 3831
    assert manifest.node_counts["pas"] == 25358
    assert manifest.node_counts["utr_isoform"] == 25358
    assert manifest.node_counts["regulatory_region"] == 25358
    assert manifest.node_counts["regulator"] == 110
    assert manifest.node_counts["cpa_factor"] == 63
    assert manifest.edge_counts["regulatory_region__candidate_binding__regulator"] == 1637341
    assert manifest.evidence_tier_counts["motif_heuristic"] == 3274682
    assert manifest.unexpected_disconnected_proteins == []
    assert manifest.phase3_loader_verified is True
    assert manifest.phase3_loader_status == "verified"
    assert manifest.phase3_conservation["all_conserved"] is True
    assert all(manifest.phase3_conservation["id_conservation"].values())
    assert all(manifest.phase3_conservation["edge_count_conservation"].values())
    assert all(manifest.phase3_conservation["x_missing_mask_conservation"].values())
    assert manifest.phase3_conservation["utr_isoform_ambiguity_conserved"] is True
    assert manifest.phase3_conservation["n_fallback_pas_unmapped"] == 1
    assert manifest.phase3_conservation["reg_observed_count"] == 173
    assert manifest.phase3_conservation["reg_total_count"] == 173
    assert out_man.is_file()


def test_longitudinal_provenance_audit_transductive_vs_strict_and_rollout_separation():
    """Verify transductive vs strict_source_forecast classification, one-step vs rollout split, and WOT vs CR2 comparison."""
    scaffold, ds = build_synthetic_longitudinal_cohort(n_genes=4, n_per_epoch=5, seed=42)
    couplings = []
    for cp in ds.couplings:
        kernel = 0.6 * cp.transport_matrix + 0.4 * torch.full_like(cp.transport_matrix, 1.0 / cp.transport_matrix.shape[1])
        couplings.append(replace(cp, cellrank2_matrix=kernel))
    full_ds = LongitudinalPushforwardDataset(ds.dataset, couplings)

    cfg = LongitudinalBenchmarkConfig(
        epochs=1, hidden_channels=16, num_layers=1, heads=2, n_permutations=5, device="cpu"
    )
    report = run_longitudinal_field_benchmark(
        scaffold,
        full_ds.subset_by_steps(["E3_to_E4"]),
        full_ds.subset_by_steps(["E0_to_E1", "E1_to_E2", "E4_to_E5", "E5_to_E6"]),
        config=cfg,
        split_name="held_out_E1_E5",
        held_out_epochs=(1, 5),
        rollout_paths=((0, 1, 2), (4, 5, 6)),
    )

    # 1. Global fit across epochs 0..7 -> transductive on held-out (1, 5)
    audit_trans = build_longitudinal_provenance_audit(
        report,
        wot_fit_epochs=list(range(8)),
        embedding_fit_epochs=list(range(8)),
        cellrank_fit_epochs=list(range(8)),
        held_out_epochs=(1, 5),
        uncertainty_unit="biological_replicate_or_library_block",
    )
    assert isinstance(audit_trans, LongitudinalProvenanceAudit)
    assert audit_trans.overall_regime == "transductive"
    assert audit_trans.is_transductive is True
    assert audit_trans.is_strict_source_forecast is False
    for uname in ("wot_couplings", "manifold_embeddings", "cellrank2_kernel"):
        assert audit_trans.upstream_inputs[uname].regime == "transductive"
        assert audit_trans.upstream_inputs[uname].overlapping_epochs == [1, 5]

    # One-step E1/E5 metrics separated cleanly from closed-loop rollouts
    assert audit_trans.one_step_interpolation_metrics["eval_steps"] == ["E0_to_E1", "E4_to_E5"]
    assert audit_trans.one_step_interpolation_metrics["held_out_target_epochs"] == ["E1", "E5"]
    assert audit_trans.closed_loop_rollout_metrics["paths"] == ["E0->E1->E2", "E4->E5->E6"]
    assert "utrnnet_v02_vector_field" in audit_trans.closed_loop_rollout_metrics["models"]

    # WOT-only vs WOT+CellRank common support comparison
    cmp = audit_trans.wot_vs_cellrank_comparison
    assert cmp["available"] is True
    assert cmp["common_support_verified"] is True
    assert "sinkhorn_w2_distance" in cmp["one_step_metric_deltas"]
    assert "E0->E1->E2" in cmp["closed_loop_rollout_comparison"]
    assert audit_trans.uncertainty_unit_valid is True

    # 2. Fit lists excluding held-out (1, 5) but containing future epochs relative to forecast origin E0 -> transductive
    audit_future_vs_origin = build_longitudinal_provenance_audit(
        report.to_dict(),
        wot_fit_epochs=[0, 2, 3, 4, 6, 7],
        embedding_fit_epochs=[0, 2, 3, 4, 6, 7],
        cellrank_fit_epochs=[0, 2, 3, 4, 6, 7],
        held_out_epochs=(1, 5),
        uncertainty_unit="library_block",
    )
    assert audit_future_vs_origin.overall_regime == "transductive"
    assert audit_future_vs_origin.is_transductive is True
    assert audit_future_vs_origin.is_strict_source_forecast is False
    for uname in ("wot_couplings", "manifold_embeddings", "cellrank2_kernel"):
        assert audit_future_vs_origin.upstream_inputs[uname].regime == "transductive"
        assert audit_future_vs_origin.upstream_inputs[uname].overlapping_epochs == []
        assert audit_future_vs_origin.upstream_inputs[uname].future_epochs_relative_to_origin == [2, 3, 4, 6, 7]

    # 2b. True strict source-only forecast: all fit epochs <= forecast origin E4 and disjoint from held-out E5
    strict_report = run_longitudinal_field_benchmark(
        scaffold,
        full_ds.subset_by_steps(["E0_to_E1", "E1_to_E2", "E2_to_E3"]),
        full_ds.subset_by_steps(["E4_to_E5"]),
        config=cfg,
        split_name="strict_E4_to_E5",
        held_out_epochs=(5,),
    )
    audit_strict = build_longitudinal_provenance_audit(
        strict_report.to_dict(),
        wot_fit_epochs=[0, 1, 2, 3, 4],
        embedding_fit_epochs=[0, 1, 2, 3, 4],
        cellrank_fit_epochs=[0, 1, 2, 3, 4],
        held_out_epochs=(5,),
        uncertainty_unit="library_block",
        strict=True,
    )
    assert audit_strict.overall_regime == "strict_source_forecast"
    assert audit_strict.is_strict_source_forecast is True
    assert audit_strict.is_transductive is False
    for uname in ("wot_couplings", "manifold_embeddings", "cellrank2_kernel"):
        assert audit_strict.upstream_inputs[uname].regime == "strict_source_forecast"
        assert audit_strict.upstream_inputs[uname].overlapping_epochs == []
        assert audit_strict.upstream_inputs[uname].future_epochs_relative_to_origin == []

    # 3. Invalid flat cell uncertainty_unit detection
    audit_bad_unit = build_longitudinal_provenance_audit(
        report,
        wot_fit_epochs=[0, 2, 3, 4],
        embedding_fit_epochs=[0, 2, 3, 4],
        cellrank_fit_epochs=[0, 2, 3, 4],
        held_out_epochs=(1, 5),
        uncertainty_unit="flat_cell",
    )
    assert audit_bad_unit.uncertainty_unit_valid is False
    assert audit_bad_unit.uncertainty_unit_warning is not None
    with pytest.raises(ValueError, match="flat/unblocked"):
        build_longitudinal_provenance_audit(
            report,
            wot_fit_epochs=[0, 2, 3, 4],
            embedding_fit_epochs=[0, 2, 3, 4],
            cellrank_fit_epochs=[0, 2, 3, 4],
            held_out_epochs=(1, 5),
            uncertainty_unit="flat_cell",
            strict_uncertainty_unit=True,
        )


def test_longitudinal_provenance_audit_negative_cases():
    """Codex P1 #5: reject missing provenance, training/held-out overlap, and future-dependent upstream fit epochs."""
    # 1. Empty report / missing provenance must NOT be labeled strict_source_forecast
    empty_audit = build_longitudinal_provenance_audit({})
    assert empty_audit.overall_regime == "unverified_missing_provenance"
    assert empty_audit.is_strict_source_forecast is False
    with pytest.raises(ValueError, match="Missing or incomplete longitudinal provenance"):
        build_longitudinal_provenance_audit({}, strict=True)

    # Missing upstream fit list
    partial_report = {
        "train_steps": ["E2_to_E3"],
        "eval_steps": ["E0_to_E1"],
        "held_out_epochs": [1],
        "metrics_by_model": {},
        "closed_loop_by_model": {},
    }
    missing_fit_audit = build_longitudinal_provenance_audit(
        partial_report,
        wot_fit_epochs=[0],
        embedding_fit_epochs=None,
        cellrank_fit_epochs=[0],
        held_out_epochs=[1],
    )
    assert missing_fit_audit.overall_regime == "unverified_missing_provenance"
    assert missing_fit_audit.is_strict_source_forecast is False
    assert missing_fit_audit.upstream_inputs["manifold_embeddings"].regime == "unverified_missing_provenance"
    with pytest.raises(ValueError, match="manifold_embeddings"):
        build_longitudinal_provenance_audit(
            partial_report,
            wot_fit_epochs=[0],
            embedding_fit_epochs=None,
            cellrank_fit_epochs=[0],
            held_out_epochs=[1],
            strict=True,
        )

    # 2. Held-out epoch present in model training transitions MUST raise ValueError
    leak_report = {
        "train_steps": ["E0_to_E1"],
        "eval_steps": ["E0_to_E1"],
        "held_out_epochs": [1],
        "metrics_by_model": {},
        "closed_loop_by_model": {},
    }
    with pytest.raises(ValueError, match="leakage violation"):
        build_longitudinal_provenance_audit(
            leak_report,
            wot_fit_epochs=[0],
            embedding_fit_epochs=[0],
            cellrank_fit_epochs=[0],
            held_out_epochs=[1],
        )

    # 3. Future-dependent upstream fit epoch distinct from scored target (epoch 5 when forecasting E0->E1, held_out=[1])
    future_audit = build_longitudinal_provenance_audit(
        partial_report,
        wot_fit_epochs=[0, 5],
        embedding_fit_epochs=[0],
        cellrank_fit_epochs=[0],
        held_out_epochs=[1],
    )
    assert future_audit.overall_regime == "transductive"
    assert future_audit.is_transductive is True
    assert future_audit.is_strict_source_forecast is False
    wot_prov = future_audit.upstream_inputs["wot_couplings"]
    assert wot_prov.regime == "transductive"
    assert wot_prov.overlapping_epochs == []
    assert wot_prov.future_epochs_relative_to_origin == [5]
    assert wot_prov.future_epochs_by_eval_step == {"E0_to_E1": [5]}


def test_deepthought_cli_synthetic_smoke_inprocess_and_subprocess(tmp_path: Path):
    """End-to-end test of scripts/run_utrnnet_v02_deepthought.py via in-process main() and subprocess."""
    out_inproc = tmp_path / "inproc_out"
    rc = deepthought_cli.main(
        ["--synthetic-smoke", "--output-dir", str(out_inproc), "--device", "cpu", "--seed", "42"]
    )
    assert rc == 0

    json_path = out_inproc / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json"
    md_path = out_inproc / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.md"
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")
    assert payload["stages_completed"] == [0, 1, 2, 3]
    assert payload["run_mode"] == "synthetic_smoke"
    assert payload["mode"] == "synthetic_smoke"
    assert "RUN MODE: `synthetic_smoke`" in md_text
    assert "runner_git_revision" in payload
    assert payload["phase2_producer_revision"] == "unknown"
    assert "stage_peak_cuda_bytes" in payload
    assert "stage_1/tier_a/replicate" in payload["split_membership_hashes"]
    assert "stage_2/held_out_E1_E5_interpolation" in payload["split_membership_hashes"]
    assert "stage_3/perturbation" in payload["split_membership_hashes"]
    assert len(payload["split_membership_hashes"]["stage_1/tier_a/replicate"]["train_sample_ids_sha256"]) == 64
    assert payload["stage_0_phase2_replay"]["checksum_verification"]["passed"] is True
    assert payload["stage_0_phase2_replay"]["checksum_verification"]["verification_status"] == "fully_verified"
    assert "tier_a/replicate" in payload["stage_1_simplex_benchmark"]["runs"]
    assert "paired_block_bootstrap_comparisons" in payload["stage_1_simplex_benchmark"]["runs"]["tier_a/replicate"]
    # Absent chromosome metadata on synthetic gene split must report unavailable instead of mislabeling genes
    gene_ci = payload["stage_1_simplex_benchmark"]["runs"]["tier_a/gene"]["paired_block_bootstrap_comparisons"]["zero_delta"]
    assert gene_ci["status"] == "unavailable"
    assert gene_ci["block_unit"] == "unavailable"
    assert gene_ci["metrics"]["jsd"]["ci"] is None
    assert "held_out_E1_E5_interpolation" in payload["stage_2_longitudinal_field"]["runs"]
    assert payload["stage_3_perturbation_and_tahoe"]["validation_stage"] == "mechanistic_prior_consistency"
    assert payload["stage_3_perturbation_and_tahoe"]["calibration_result"]["checkpoint_reload_verified"] is True
    assert payload["stage_3_perturbation_and_tahoe"]["ifibyne_validation"]["all_gates_passed"] is True
    assert payload["stage_3_perturbation_and_tahoe"]["gate4_tahoe_compatibility"]["provenance_tag"] == SYNTHETIC_CALIBRATION_TAG

    # Subprocess execution with config file override & stage subset
    cfg_path = tmp_path / "smoke_cfg.json"
    out_sub = tmp_path / "subproc_out"
    cfg_path.write_text(
        json.dumps({"synthetic_smoke": True, "stages": "0,3", "device": "cpu", "seed": 11}),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out_sub),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    sub_json = json.loads((out_sub / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json").read_text(encoding="utf-8"))
    assert sub_json["stages_completed"] == [0, 3]
    assert (out_sub / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.md").read_text(encoding="utf-8").strip() != ""

    # Verify default temp output dir never creates outputs inside git repo
    proc_tmp = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--synthetic-smoke", "--stages", "0", "--device", "cpu"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_tmp.returncode == 0, proc_tmp.stderr
    assert not (REPO_ROOT / "outputs").exists()
    # Clean up the temp dir printed in stdout
    for tok in proc_tmp.stdout.split():
        if "utrnnet_v02_deepthought_" in tok and "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json" in tok:
            shutil.rmtree(Path(tok).parent, ignore_errors=True)

    # Verify YAML --config override
    yaml_cfg = tmp_path / "smoke_cfg.yaml"
    out_yaml = tmp_path / "yaml_out"
    yaml_cfg.write_text(
        "synthetic_smoke: true\nstages: '0'\ndevice: cpu\nseed: 99\n",
        encoding="utf-8",
    )
    rc_yaml = deepthought_cli.main(["--config", str(yaml_cfg), "--output-dir", str(out_yaml)])
    assert rc_yaml == 0
    yaml_payload = json.loads((out_yaml / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json").read_text(encoding="utf-8"))
    assert yaml_payload["stages_completed"] == [0]
    assert yaml_payload["config"]["seed"] == 99


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_deepthought_cli_synthetic_smoke_cuda_peak_memory(tmp_path: Path):
    """Verify CUDA peak memory tracking and clean GPU execution under --synthetic-smoke --device cuda."""
    out_cuda = tmp_path / "cuda_out"
    rc = deepthought_cli.main(
        ["--synthetic-smoke", "--output-dir", str(out_cuda), "--device", "cuda", "--seed", "42"]
    )
    assert rc == 0
    payload = json.loads((out_cuda / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json").read_text(encoding="utf-8"))
    assert payload["stages_completed"] == [0, 1, 2, 3]
    assert payload["peak_cuda_bytes_overall"] is not None and payload["peak_cuda_bytes_overall"] > 0
    assert payload["peak_cuda_bytes_by_stage"]["stage_1"] > 0
    assert payload["peak_cuda_bytes_by_stage"]["stage_2"] > 0
    assert payload["peak_cuda_bytes_by_stage"]["stage_3"] > 0
    assert payload["stage_peak_cuda_bytes"]["stage_1"] == payload["peak_cuda_bytes_by_stage"]["stage_1"]


def _make_minimal_bundle(bundle_dir: Path, *, include_stage1_placeholders: bool = True, producer_commit: str | None = None) -> tuple[Path, Path]:
    """Create a minimal checksum-valid bundle for CLI preflight regression tests."""
    (bundle_dir / "priors").mkdir(parents=True, exist_ok=True)
    scaffold, _ = build_synthetic_mammary_cohort(n_genes=4, n_train=8, n_val=4, n_test=4, seed=23)
    sc_path = bundle_dir / "priors" / "mammary_static_scaffold_graph.pt"
    torch.save(scaffold, sc_path)

    tracked_files: list[Path] = [sc_path]
    if include_stage1_placeholders:
        for rel in (
            "catalogs/genes_catalog_mm10.parquet",
            "catalogs/pas_catalog_22lib_consensus.parquet",
            "matrices/cell_by_gene_counts_index.json",
            "matrices/metacell_by_pas_counts.npz",
            "matrices/metacell_by_gene_counts.npz",
            "matrices/metacell_by_pas_reliable_mask.npz",
            "metadata/cell_metadata.parquet",
            "metadata/metacell_metadata.parquet",
        ):
            fp = bundle_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(f"placeholder:{rel}\n".encode("utf-8"))
            tracked_files.append(fp)

    sc_sha = hashlib.sha256(sc_path.read_bytes()).hexdigest()
    manifest_obj: dict[str, object] = {
        "schema_version": "test-bundle/v0.2",
        "genome_assembly": "GRCm38",
        "gene_annotation": "GENCODE_vM25",
        "artifacts": [{"path": "priors/mammary_static_scaffold_graph.pt", "sha256": sc_sha}],
    }
    if producer_commit is not None:
        manifest_obj["producer_git_revision"] = producer_commit
    man_path = bundle_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")
    tracked_files.append(man_path)

    lines = []
    for fp in sorted(tracked_files):
        rel = fp.relative_to(bundle_dir).as_posix()
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        lines.append(f"{sha}  {rel}")
    (bundle_dir / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return bundle_dir, sc_path


def test_deepthought_cli_preflight_gates_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Codex P1 #4: training stages must never be invoked on missing, malformed, corrupt, or unverified bundles."""
    called = {"stage_1": False, "stage_2": False, "stage_3": False, "bench": False}

    def _fail_s1(*args, **kwargs):
        called["stage_1"] = True
        raise AssertionError("_run_stage_1 should not have been called")

    def _fail_s2(*args, **kwargs):
        called["stage_2"] = True
        raise AssertionError("_run_stage_2 should not have been called")

    def _fail_s3(*args, **kwargs):
        called["stage_3"] = True
        raise AssertionError("_run_stage_3 should not have been called")

    def _fail_bench(*args, **kwargs):
        called["bench"] = True
        raise AssertionError("run_v02_simplex_benchmark should not have been called")

    monkeypatch.setattr(deepthought_cli, "_run_stage_1", _fail_s1)
    monkeypatch.setattr(deepthought_cli, "_run_stage_2", _fail_s2)
    monkeypatch.setattr(deepthought_cli, "_run_stage_3", _fail_s3)
    monkeypatch.setattr(deepthought_cli, "run_v02_simplex_benchmark", _fail_bench)

    # 1. Missing checksums.sha256
    b_missing, _ = _make_minimal_bundle(tmp_path / "b_missing")
    (b_missing / "checksums.sha256").unlink()
    with pytest.raises(RuntimeError, match="missing checksum manifest"):
        deepthought_cli.main(["--bundle-dir", str(b_missing), "--stages", "1", "--output-dir", str(tmp_path / "o1"), "--device", "cpu"])
    assert not any(called.values())

    # 2. Malformed checksums.sha256
    b_malformed, _ = _make_minimal_bundle(tmp_path / "b_malformed")
    with (b_malformed / "checksums.sha256").open("a", encoding="utf-8") as fh:
        fh.write("NOT_A_VALID_SHA  matrices/metacell_by_pas_counts.npz\n")
    with pytest.raises(RuntimeError, match="malformed"):
        deepthought_cli.main(["--bundle-dir", str(b_malformed), "--stages", "1", "--output-dir", str(tmp_path / "o2"), "--device", "cpu"])
    assert not any(called.values())

    # 3. --stages 1 with corrupt consumed matrix (no Stage 0 requested)
    b_corrupt, _ = _make_minimal_bundle(tmp_path / "b_corrupt")
    (b_corrupt / "matrices" / "metacell_by_pas_counts.npz").write_bytes(b"corrupted_bytes")
    with pytest.raises(RuntimeError, match="checksum verification failed"):
        deepthought_cli.main(["--bundle-dir", str(b_corrupt), "--stages", "1", "--output-dir", str(tmp_path / "o3"), "--device", "cpu"])
    assert not any(called.values())

    # 4. --stages 0,1 when Phase 2 replay reports scaffold checksum mismatch
    b_mismatch, _ = _make_minimal_bundle(tmp_path / "b_mismatch", producer_commit="abc123producer")
    orig_replay = deepthought_cli.build_and_verify_phase2_replay_manifest

    def _bad_replay(*args, **kwargs):
        kw = dict(kwargs)
        kw["verify_via_phase3_loader"] = False
        rep = orig_replay(*args, **kw)
        return replace(rep, scaffold_checksum_verified=False)

    monkeypatch.setattr(deepthought_cli, "build_and_verify_phase2_replay_manifest", _bad_replay)
    with pytest.raises(RuntimeError, match="scaffold checksum verification"):
        deepthought_cli.main(["--bundle-dir", str(b_mismatch), "--stages", "0,1", "--output-dir", str(tmp_path / "o4"), "--device", "cpu"])
    assert not any(called.values())
    monkeypatch.setattr(deepthought_cli, "build_and_verify_phase2_replay_manifest", orig_replay)

    # 5. Explicit unverified external scaffold path
    b_ext, sc_ext = _make_minimal_bundle(tmp_path / "b_ext")
    external_sc = tmp_path / "untracked_custom_scaffold.pt"
    shutil.copy2(sc_ext, external_sc)
    with pytest.raises(RuntimeError, match="explicit --scaffold-path"):
        deepthought_cli.main(
            [
                "--bundle-dir",
                str(b_ext),
                "--scaffold-path",
                str(external_sc),
                "--stages",
                "1",
                "--output-dir",
                str(tmp_path / "o5"),
                "--device",
                "cpu",
            ]
        )
    assert not any(called.values())

    # 6. Tracked large file skipped without --verify-all-checksums blocks training (--stages 1)
    #    and reports partial diagnostic status (passed=False) for --stages 0
    b_large, sc_large = _make_minimal_bundle(tmp_path / "b_large", producer_commit="feedfaceproducer")
    big_file = b_large / "matrices" / "big_tracked_matrix.npz"
    big_file.write_bytes(b"X" * (sc_large.stat().st_size + 5000))
    big_sha = hashlib.sha256(big_file.read_bytes()).hexdigest()
    with (b_large / "checksums.sha256").open("a", encoding="utf-8") as fh:
        fh.write(f"{big_sha}  matrices/big_tracked_matrix.npz\n")

    orig_max = deepthought_cli.DEFAULT_MAX_CHECKSUM_BYTES
    monkeypatch.setattr(deepthought_cli, "DEFAULT_MAX_CHECKSUM_BYTES", sc_large.stat().st_size + 100)
    with pytest.raises(RuntimeError, match="tracked large file"):
        deepthought_cli.main(["--bundle-dir", str(b_large), "--stages", "1", "--output-dir", str(tmp_path / "o6"), "--device", "cpu"])
    assert not any(called.values())

    # Diagnostics-only Stage 0 succeeds only with explicit partial status (NOT passed=True)
    def _mock_replay_ok(*args, **kwargs):
        kw = dict(kwargs)
        kw["verify_via_phase3_loader"] = False
        rep = orig_replay(*args, **kw)
        return replace(rep, scaffold_checksum_verified=True, phase3_loader_verified=False, phase3_loader_status="skipped_partial_bundle")

    b_diag, sc_diag = _make_minimal_bundle(tmp_path / "b_diag", include_stage1_placeholders=False, producer_commit="feedfaceproducer")
    big_diag = b_diag / "matrices" / "big_tracked_matrix.npz"
    big_diag.parent.mkdir(parents=True, exist_ok=True)
    big_diag.write_bytes(b"Y" * (sc_diag.stat().st_size + 5000))
    big_diag_sha = hashlib.sha256(big_diag.read_bytes()).hexdigest()
    with (b_diag / "checksums.sha256").open("a", encoding="utf-8") as fh:
        fh.write(f"{big_diag_sha}  matrices/big_tracked_matrix.npz\n")
    monkeypatch.setattr(deepthought_cli, "DEFAULT_MAX_CHECKSUM_BYTES", sc_diag.stat().st_size + 100)
    monkeypatch.setattr(deepthought_cli, "build_and_verify_phase2_replay_manifest", _mock_replay_ok)

    out_diag = tmp_path / "o_diag"
    rc = deepthought_cli.main(["--bundle-dir", str(b_diag), "--stages", "0", "--output-dir", str(out_diag), "--device", "cpu"])
    assert rc == 0
    diag_payload = json.loads((out_diag / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json").read_text(encoding="utf-8"))
    chk = diag_payload["stage_0_phase2_replay"]["checksum_verification"]
    assert chk["verification_status"] == "partial_large_files_skipped"
    assert chk["fully_verified"] is False
    assert chk["passed"] is False
    assert diag_payload["run_mode"] == "empirical_real_bundle"
    assert diag_payload["phase2_producer_revision"] == "feedfaceproducer"
    assert diag_payload["phase2_producer_revision"] != diag_payload["runner_git_revision"]
    assert not any(called.values())
    monkeypatch.setattr(deepthought_cli, "DEFAULT_MAX_CHECKSUM_BYTES", orig_max)


def test_block_resolution_no_heuristics_and_metadata_validation(tmp_path: Path):
    """Codex P2 #9: unstructured sample IDs and absent chromosome metadata must yield unavailable blocks."""
    scaffold, ds_map = build_synthetic_mammary_cohort(n_genes=4, n_train=6, n_val=2, n_test=4, seed=31)
    test_ds = ds_map["test"]
    test_ds.sample_ids = ["alpha", "beta", "gamma", "delta"]
    test_ds.metadata.pop("block_ids", None)

    # 1. Unstructured sample IDs without metadata -> unavailable (no string splitting!)
    blks, unit, src, reason = deepthought_cli._resolve_sample_block_ids(test_ds, bundle_dir=None)
    assert blks is None
    assert unit == "unavailable"
    assert src is None
    assert reason is not None

    # 2. Validated metacell_metadata.parquet with sample_id column -> library_block
    bdir = tmp_path / "meta_bundle"
    (bdir / "metadata").mkdir(parents=True)
    pd.DataFrame(
        {"metacell_id": ["alpha", "beta", "gamma", "delta"], "sample_id": ["lib1", "lib1", "lib2", "lib2"]}
    ).to_parquet(bdir / "metadata" / "metacell_metadata.parquet", index=False)
    blks_ok, unit_ok, src_ok, reason_ok = deepthought_cli._resolve_sample_block_ids(test_ds, bundle_dir=bdir)
    assert blks_ok == ["lib1", "lib1", "lib2", "lib2"]
    assert unit_ok == "library_block"
    assert src_ok == "metadata/metacell_metadata.parquet:sample_id"
    assert reason_ok is None

    # 3. Missing/null sample_id in metadata -> unavailable
    pd.DataFrame(
        {"metacell_id": ["alpha", "beta", "gamma", "delta"], "sample_id": ["lib1", None, "lib2", "lib2"]}
    ).to_parquet(bdir / "metadata" / "metacell_metadata.parquet", index=False)
    blks_null, unit_null, _, _ = deepthought_cli._resolve_sample_block_ids(test_ds, bundle_dir=bdir)
    assert blks_null is None
    assert unit_null == "unavailable"

    # 4. Absent chromosome metadata -> unavailable (never label individual genes as chromosome!)
    eval_cols = np.array([0, 1, 2, 3], dtype=np.int64)
    g_blks, g_unit, g_src, g_reason = deepthought_cli._resolve_gene_block_ids(scaffold, eval_cols, bundle_dir=None)
    assert g_blks is None
    assert g_unit == "unavailable"
    assert g_src is None
    assert g_reason is not None

    # 5. Catalog fallback recovers real chromosome metadata when scaffold lacks chroms
    (bdir / "catalogs").mkdir(parents=True)
    gids = [str(x).removeprefix("gene:") for x in scaffold["gene"].node_ids]
    pd.DataFrame({"ensembl_id_mouse": gids, "chrom": ["chr1", "chr1", "chr2", "chr3"]}).to_parquet(
        bdir / "catalogs" / "genes_catalog_mm10.parquet", index=False
    )
    g_blks_cat, g_unit_cat, g_src_cat, g_reason_cat = deepthought_cli._resolve_gene_block_ids(
        scaffold, eval_cols, bundle_dir=bdir
    )
    assert g_blks_cat == ["chr:chr1", "chr:chr1", "chr:chr2", "chr:chr3"]
    assert g_unit_cat == "chromosome_block"
    assert g_src_cat == "catalogs/genes_catalog_mm10.parquet:chrom"
    assert g_reason_cat is None

    # 6. Null/invalid chrom inside scaffold["gene"].chroms -> unavailable
    sc_bad_chr = scaffold.clone()
    sc_bad_chr["gene"].chroms = ["chr1", "None", "chr2", "chr3"]
    g_blks_bad, g_unit_bad, _, _ = deepthought_cli._resolve_gene_block_ids(sc_bad_chr, eval_cols, bundle_dir=None)
    assert g_blks_bad is None
    assert g_unit_bad == "unavailable"
