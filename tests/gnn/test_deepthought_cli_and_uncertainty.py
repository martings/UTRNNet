"""Tests for DeepThought CLI runner, paired block bootstrap CI, Phase 2 replay manifest, and longitudinal provenance audit."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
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

    # 2. Strict source-only fit excluding held-out epochs (1, 5)
    audit_strict = build_longitudinal_provenance_audit(
        report.to_dict(),
        wot_fit_epochs=[0, 2, 3, 4, 6, 7],
        embedding_fit_epochs=[0, 2, 3, 4, 6, 7],
        cellrank_fit_epochs=[0, 2, 3, 4, 6, 7],
        held_out_epochs=(1, 5),
        uncertainty_unit="library_block",
    )
    assert audit_strict.overall_regime == "strict_source_forecast"
    assert audit_strict.is_strict_source_forecast is True
    for uname in ("wot_couplings", "manifold_embeddings", "cellrank2_kernel"):
        assert audit_strict.upstream_inputs[uname].regime == "strict_source_forecast"
        assert audit_strict.upstream_inputs[uname].overlapping_epochs == []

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
    assert payload["stages_completed"] == [0, 1, 2, 3]
    assert payload["stage_0_phase2_replay"]["checksum_verification"]["passed"] is True
    assert "tier_a/replicate" in payload["stage_1_simplex_benchmark"]["runs"]
    assert "paired_block_bootstrap_comparisons" in payload["stage_1_simplex_benchmark"]["runs"]["tier_a/replicate"]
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
