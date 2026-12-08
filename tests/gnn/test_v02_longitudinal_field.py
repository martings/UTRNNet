"""Phase 4 tests: longitudinal vector field, Waddington-OT / CellRank 2 pushforward, RK2/Euler rollout, and 4-baseline suite."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from utrnnet.evaluation import (
    LongitudinalBenchmarkConfig,
    NonGraphMLPField,
    UTRNNetV02VectorField,
    run_longitudinal_field_benchmark,
)
from utrnnet.evaluation.v02_baselines import _spearman_corr
from utrnnet.models import (
    LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY,
    EpochTransportCoupling,
    LongitudinalPushforwardDataset,
    LongitudinalTransitionBatch,
    MammaryLongitudinalVectorField,
    build_synthetic_longitudinal_cohort,
    coarsen_cellrank2_to_metacells,
    compute_sinkhorn_w2_distance,
)
from utrnnet.training import set_reproducible_seed

BUNDLE_DIR = Path("/scratch/users/megas/scPolASeq_downstream/mammary_gland/utrnnet_v02_bundle")


def test_allow_cell_level_pairing_strict_guard_rejection():
    """All longitudinal dataset, transport, model, and benchmark APIs must reject allow_cell_level_pairing=True."""
    scaffold, long_ds = build_synthetic_longitudinal_cohort(n_genes=4, n_per_epoch=6, seed=42)
    cp = long_ds.couplings[0]
    tb = long_ds.get_transition_batch(0)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        EpochTransportCoupling(
            step_id="bad",
            source_epoch_idx=0,
            target_epoch_idx=1,
            source_indices=cp.source_indices,
            target_indices=cp.target_indices,
            transport_matrix=cp.transport_matrix,
            allow_cell_level_pairing=True,
        )

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        LongitudinalTransitionBatch(
            step_id="bad",
            source_epoch_idx=0,
            target_epoch_idx=1,
            src_batch=tb.src_batch,
            tgt_batch=tb.tgt_batch,
            transport_matrix=tb.transport_matrix,
            allow_cell_level_pairing=True,
        )

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        LongitudinalPushforwardDataset(long_ds.dataset, long_ds.couplings, allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        long_ds.get_transition_batch(0, allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        long_ds.iter_transitions(allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        MammaryLongitudinalVectorField(scaffold_graph=scaffold, allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        LongitudinalBenchmarkConfig(allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        NonGraphMLPField(
            n_reg_total=int(long_ds.dataset.regulator_dosage.shape[1]),
            pas_in_dim=int(scaffold["pas"].x.shape[1]),
            gene_in_dim=int(scaffold["gene"].x.shape[1]),
            allow_cell_level_pairing=True,
        )

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        UTRNNetV02VectorField(scaffold_graph=scaffold, allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        build_synthetic_longitudinal_cohort(allow_cell_level_pairing=True)

    assert "NOT pair individual destructive single-cell snapshots" in LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY
    assert "SLAM-seq" in LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY


def test_ot_barycentric_pushforward_simplex_and_sinkhorn_w2():
    """Verify row-stochastic OT pushforward targets, simplex sums, CR2 fate simplex, and Sinkhorn W2."""
    scaffold, long_ds = build_synthetic_longitudinal_cohort(n_genes=5, n_per_epoch=8, seed=7)
    tb = long_ds.get_transition_batch(0)
    targets = tb.compute_pushforward_targets(min_gene_umi=1.0)

    n_src = tb.src_batch.batch_size
    n_genes = tb.src_batch.gene_log1p_cp10k.shape[1]
    idx_g = tb.src_batch.pas_to_gene_idx

    # Pushed-forward PAS probabilities sum strictly to 1.0 per gene
    p_sums = torch.zeros((n_src, n_genes), dtype=torch.float32)
    p_sums.index_add_(1, idx_g, targets["pas_probs_push"])
    assert torch.allclose(p_sums, torch.ones_like(p_sums), atol=1e-5)

    # Pushed-forward CellRank 2 fates sum strictly to 1.0
    cr_sums = targets["cr_fates_push"].sum(dim=-1)
    assert torch.allclose(cr_sums, torch.ones_like(cr_sums), atol=1e-5)
    assert torch.all(targets["si_push"] >= 0.0) and torch.all(targets["si_push"] <= 1.0)
    assert torch.all(targets["m_genomic_push"] >= -1.0) and torch.all(targets["m_genomic_push"] <= 1.0)
    assert torch.all(targets["ipa_push"] >= 0.0) and torch.all(targets["ipa_push"] <= 1.0)

    # Debiased Sinkhorn W2 is near 0 on identical clouds and positive on shifted clouds
    cloud = torch.randn((10, 6), dtype=torch.float32)
    w2_same = compute_sinkhorn_w2_distance(cloud, cloud, eps=0.1, n_iters=30)
    w2_diff = compute_sinkhorn_w2_distance(cloud, cloud + 1.5, eps=0.1, n_iters=30)
    assert float(w2_same.item()) < 1e-4
    assert float(w2_diff.item()) > 0.5


def test_rk2_euler_rollout_stability_and_gradient_flow():
    """Verify Euler & RK2 integrators, multi-step discrete rollout, and end-to-end gradient flow into simplex/ODE."""
    set_reproducible_seed(13)
    scaffold, long_ds = build_synthetic_longitudinal_cohort(n_genes=4, n_per_epoch=6, seed=13)
    tb = long_ds.get_transition_batch(4)  # E4 -> E5

    for integ in ("euler", "rk2"):
        vf = MammaryLongitudinalVectorField(
            hidden_channels=32,
            num_layers=2,
            heads=4,
            dropout=0.0,
            integrator=integ,
            n_substeps=2,
            scaffold_graph=scaffold,
        )
        sb = tb.src_batch
        out = vf(
            scaffold,
            sb.state_vectors,
            sb.regulator_dosage,
            sb.pas_to_gene_idx,
            sb.pas_relative_pos,
            sb.pas_rank_pos,
            sb.pas_site_class,
            source_epoch_idx=tb.source_epoch_idx,
            target_epoch_idx=tb.target_epoch_idx,
            pas_reliable_mask=sb.pas_reliable_mask,
            total_umi_per_sample=sb.total_umi_per_sample,
        )
        assert torch.all(torch.isfinite(out.pred_next_state))
        assert torch.all(out.pred_next_state[:, 0] >= 0.0) and torch.all(out.pred_next_state[:, 0] <= 1.0)
        assert torch.allclose(out.pred_next_cr_fates.sum(dim=-1), torch.ones(sb.batch_size), atol=1e-5)
        assert torch.all(out.pred_next_reg >= 0.0)

        loss, stats = vf.compute_pushforward_loss(out, tb, min_gene_umi=1.0)
        assert torch.isfinite(loss)
        assert all(np.isfinite(v) for v in stats.values())

        loss.backward()
        vel_grad = sum(float(p.grad.abs().sum().item()) for p in vf.velocity_net.parameters() if p.grad is not None)
        sim_grad = sum(float(p.grad.abs().sum().item()) for p in vf.simplex_model.parameters() if p.grad is not None)
        assert vel_grad > 0.0, f"{integ} velocity_net received zero gradient"
        assert sim_grad > 0.0, f"{integ} simplex_model received zero gradient"

    # Multi-step rollout E0 -> E7
    vf_rk2 = MammaryLongitudinalVectorField(
        hidden_channels=32, integrator="rk2", n_substeps=2, scaffold_graph=scaffold
    )
    e0_batch = long_ds.get_transition_batch(0).src_batch
    roll_full = vf_rk2.rollout(
        scaffold,
        e0_batch.state_vectors,
        e0_batch.regulator_dosage,
        e0_batch.pas_to_gene_idx,
        e0_batch.pas_relative_pos,
        e0_batch.pas_rank_pos,
        e0_batch.pas_site_class,
        start_epoch=0,
        end_epoch=7,
    )
    assert roll_full.epoch_sequence == list(range(8))
    assert len(roll_full.states) == 8
    assert len(roll_full.apa_metrics) == 8
    for p_step, apa_step in zip(roll_full.pas_probs, roll_full.apa_metrics):
        assert torch.all(torch.isfinite(p_step))
        assert torch.all((apa_step["shortening_index"] >= 0.0) & (apa_step["shortening_index"] <= 1.0))
        assert torch.all((apa_step["magnetization_genomic"] >= -1.0) & (apa_step["magnetization_genomic"] <= 1.0))
        assert torch.all(apa_step["apa_entropy"] >= 0.0)


def test_four_baseline_longitudinal_benchmark_synthetic_held_out_involution(tmp_path: Path):
    """Train on E0->E1..E5->E6 and evaluate all 4 longitudinal models on held-out E6->E7 involution."""
    scaffold, full_ds = build_synthetic_longitudinal_cohort(n_genes=6, n_per_epoch=12, seed=42)
    train_ds = full_ds.subset_by_steps([f"E{i}_to_E{i+1}" for i in range(6)])
    eval_ds = full_ds.subset_by_steps(["E6_to_E7"])

    cfg = LongitudinalBenchmarkConfig(
        seed=42,
        hidden_channels=48,
        num_layers=2,
        heads=4,
        dropout=0.0,
        integrator="rk2",
        n_substeps=2,
        lr=4e-3,
        epochs=30,
        min_gene_umi_eval=5.0,
        n_permutations=100,
        device="cpu",
        allow_cell_level_pairing=False,
    )
    report = run_longitudinal_field_benchmark(
        scaffold,
        train_ds,
        eval_ds,
        config=cfg,
        split_name="held_out_involution_E6_to_E7",
        output_dir=tmp_path,
    )
    assert (tmp_path / "longitudinal_benchmark_report.json").exists()
    assert report.allow_cell_level_pairing is False
    assert set(report.metrics_by_model.keys()) == {
        "zero_velocity",
        "linear_drift",
        "non_graph_mlp_field",
        "utrnnet_v02_vector_field",
    }

    zv = report.metrics_by_model["zero_velocity"]
    utr = report.metrics_by_model["utrnnet_v02_vector_field"]
    for m in report.metrics_by_model.values():
        assert np.isfinite(m.sinkhorn_w2_distance)
        assert np.isfinite(m.barycentric_cosine_sim)
        assert np.isfinite(m.cr2_fate_brier)
        assert np.isfinite(m.cr2_fate_ece)

    assert utr.barycentric_cosine_sim > 0.25
    assert utr.cosine_p_value < 0.05
    assert utr.sinkhorn_w2_distance < zv.sinkhorn_w2_distance
    assert "E6_to_E7" in utr.epoch_ipa_trajectory
    assert any(k.startswith("E6_to_E7::") for k in utr.ifibyne_transitions)


def test_four_baseline_longitudinal_benchmark_synthetic_cross_replicate():
    """Verify all 4 baselines across all 7 chronological transitions (E0->E1..E6->E7) on held-out replicates."""
    scaffold, full_ds = build_synthetic_longitudinal_cohort(n_genes=6, n_per_epoch=16, seed=42)
    tr_c, ev_c = [], []
    for cp in full_ds.couplings:
        tr_c.append(
            EpochTransportCoupling(
                cp.step_id,
                cp.source_epoch_idx,
                cp.target_epoch_idx,
                cp.source_indices[:8],
                cp.target_indices[:8],
                cp.transport_matrix[:8, :8],
            )
        )
        ev_c.append(
            EpochTransportCoupling(
                cp.step_id,
                cp.source_epoch_idx,
                cp.target_epoch_idx,
                cp.source_indices[8:],
                cp.target_indices[8:],
                cp.transport_matrix[8:, 8:],
            )
        )
    train_ds = LongitudinalPushforwardDataset(full_ds.dataset, tr_c)
    eval_ds = LongitudinalPushforwardDataset(full_ds.dataset, ev_c)

    cfg = LongitudinalBenchmarkConfig(
        seed=42,
        hidden_channels=48,
        num_layers=2,
        heads=4,
        dropout=0.0,
        integrator="rk2",
        n_substeps=2,
        lr=3e-3,
        epochs=35,
        min_gene_umi_eval=5.0,
        n_permutations=100,
        device="cpu",
        allow_cell_level_pairing=False,
    )
    report = run_longitudinal_field_benchmark(
        scaffold, train_ds, eval_ds, config=cfg, split_name="synthetic_cross_replicate"
    )
    zv = report.metrics_by_model["zero_velocity"]
    mlp = report.metrics_by_model["non_graph_mlp_field"]
    utr = report.metrics_by_model["utrnnet_v02_vector_field"]

    assert utr.barycentric_cosine_sim > 0.65
    assert utr.cosine_p_value < 0.05
    assert utr.sinkhorn_w2_distance < zv.sinkhorn_w2_distance
    assert utr.cr2_fate_brier < zv.cr2_fate_brier
    assert utr.delta_si_pearson > 0.75
    assert utr.delta_ipa_pearson > 0.60 and utr.delta_ipa_pearson > mlp.delta_ipa_pearson
    assert utr.delta_log1p_mu_pearson > 0.75 and utr.delta_log1p_mu_pearson > mlp.delta_log1p_mu_pearson


def test_reconciled_phase3_guards_all_pas_reliable_exposure_and_tie_spearman():
    """Verify 390dead reconciliation: all_pas_reliable, gene_abundance_eval_mask, exposure scaling, and tie-aware Spearman."""
    scaffold, long_ds = build_synthetic_longitudinal_cohort(n_genes=4, n_per_epoch=6, include_tier_b_pal2017=False, seed=9)
    tb = long_ds.get_transition_batch(0)

    # 1. Partial PAS masking on target gene 0 must exclude gene 0 via all_pas_reliable
    tb.tgt_batch.pas_reliable_mask[:, 0] = False  # 1 of 3 PAS unreliable for gene 0
    # 2. Regulator/target overlap masking on gene 1 via gene_abundance_eval_mask
    tb.src_batch.gene_abundance_eval_mask[:, 1] = False
    tgts = tb.compute_pushforward_targets(min_gene_umi=1.0)
    assert not bool(tgts["valid_apa_tgt_mask"][:, 0].any())
    assert not bool(tgts["valid_delta_apa_mask"][:, 0].any())
    assert bool(tgts["valid_delta_apa_mask"][:, 2].all())
    assert not bool(tgts["valid_gene_mask"][:, 1].any())
    assert bool(tgts["valid_gene_mask"][:, 2].all())

    # 3. Exposure scaling: log1p_mu_cp10k stays invariant while log1p_mu_gene scales with total_umi_per_sample
    set_reproducible_seed(9)
    vf = MammaryLongitudinalVectorField(hidden_channels=32, scaffold_graph=scaffold)
    vf.eval()
    sb = tb.src_batch
    with torch.no_grad():
        out_10k = vf(
            scaffold,
            sb.state_vectors,
            sb.regulator_dosage,
            sb.pas_to_gene_idx,
            sb.pas_relative_pos,
            sb.pas_rank_pos,
            sb.pas_site_class,
            source_epoch_idx=0,
            target_epoch_idx=1,
            pas_reliable_mask=sb.pas_reliable_mask,
            total_umi_per_sample=torch.full_like(sb.total_umi_per_sample, 10000.0),
        )
        out_40k = vf(
            scaffold,
            sb.state_vectors,
            sb.regulator_dosage,
            sb.pas_to_gene_idx,
            sb.pas_relative_pos,
            sb.pas_rank_pos,
            sb.pas_site_class,
            source_epoch_idx=0,
            target_epoch_idx=1,
            pas_reliable_mask=sb.pas_reliable_mask,
            total_umi_per_sample=torch.full_like(sb.total_umi_per_sample, 40000.0),
        )
    assert torch.allclose(out_10k.src_output.log1p_mu_cp10k, out_40k.src_output.log1p_mu_cp10k, atol=1e-5)
    assert torch.all(out_40k.src_output.mu_gene > out_10k.src_output.mu_gene)

    # 4. Tie-aware Spearman correlation
    assert _spearman_corr(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) == 0.0
    assert abs(_spearman_corr(np.array([1.0, 1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0, 3.0])) - 1.0) < 1e-6


@pytest.mark.skipif(not BUNDLE_DIR.exists(), reason="utrnnet_v02_bundle not present on disk")
def test_real_bundle_ot_couplings_cr2_and_heldout_involution_benchmark():
    """Validate real `utrnnet_v02_bundle/` OT couplings, CR2 coarsening, and held-out E6->E7 & E1/E5 splits."""
    manifest = json.loads((BUNDLE_DIR / "dynamics" / "mammary_longitudinal_manifest_v0_2.json").read_text())
    assert manifest["allow_cell_level_pairing"] is False
    assert manifest["schema_version"] == "mammary-longitudinal/v0.2"

    import pandas as pd

    genes_df = pd.read_parquet(BUNDLE_DIR / "catalogs" / "genes_catalog_mm10.parquet")
    active = genes_df[genes_df["is_active"] & (genes_df["pas_count"] >= 1)].copy()
    ifibyne_ids = active[
        active["is_ifibyne_landmark"] & active["gene_symbol"].isin(["Zfp36", "Wap", "Lif", "Stat3", "Lifr", "Itgb1"])
    ]["ensembl_id_mouse"].astype(str).tolist()
    top_multi = (
        active[active["pas_count"] >= 2]
        .sort_values("total_starsolo_umi", ascending=False)
        .head(8)["ensembl_id_mouse"]
        .astype(str)
        .tolist()
    )
    selected_ids = list(dict.fromkeys(ifibyne_ids + top_multi))

    full_ds = LongitudinalPushforwardDataset.from_bundle(
        BUNDLE_DIR,
        tier="tier_b",
        split="all",
        split_strategy="replicate",
        gene_ensembl_ids=selected_ids,
        allow_cell_level_pairing=False,
        seed=42,
    )
    assert full_ds.allow_cell_level_pairing is False
    assert full_ds.step_ids == [f"E{i}_to_E{i+1}" for i in range(7)]

    # Verify CellRank 2 transition kernel coarsening over first 16 metacells
    ot_npz = np.load(BUNDLE_DIR / "dynamics" / "ot_epoch_couplings_8epochs.npz", allow_pickle=True)
    p_cr2_mc = coarsen_cellrank2_to_metacells(BUNDLE_DIR, ot_npz["metacell_idxs"][:16], allow_cell_level_pairing=False)
    assert p_cr2_mc.shape == (16, 16)
    assert np.all(np.isfinite(p_cr2_mc))

    # Held-out E6->E7 involution benchmark
    cfg = LongitudinalBenchmarkConfig(
        seed=42,
        hidden_channels=32,
        num_layers=2,
        heads=4,
        dropout=0.0,
        integrator="rk2",
        n_substeps=2,
        lr=3e-3,
        epochs=6,
        min_gene_umi_eval=5.0,
        n_permutations=40,
        device="cpu",
        allow_cell_level_pairing=False,
    )
    report_e67 = run_longitudinal_field_benchmark(
        full_ds.scaffold_graph,
        full_ds.subset_by_steps([f"E{i}_to_E{i+1}" for i in range(6)]),
        full_ds.subset_by_steps(["E6_to_E7"]),
        config=cfg,
        split_name="bundle_held_out_involution_E6_to_E7",
    )
    assert set(report_e67.metrics_by_model.keys()) == {
        "zero_velocity",
        "linear_drift",
        "non_graph_mlp_field",
        "utrnnet_v02_vector_field",
    }
    utr = report_e67.metrics_by_model["utrnnet_v02_vector_field"]
    assert np.isfinite(utr.sinkhorn_w2_distance)
    assert np.isfinite(utr.cr2_fate_brier)
    assert "E6_to_E7" in utr.epoch_ipa_trajectory
    assert any(k.startswith("E6_to_E7::") for k in utr.ifibyne_transitions)

    # Held-out E1/E5 epoch interpolation check (E0->E1 & E4->E5 held out)
    report_e15 = run_longitudinal_field_benchmark(
        full_ds.scaffold_graph,
        full_ds.subset_by_steps(["E1_to_E2", "E2_to_E3", "E3_to_E4", "E5_to_E6", "E6_to_E7"]),
        full_ds.subset_by_steps(["E0_to_E1", "E4_to_E5"]),
        config=cfg,
        split_name="bundle_held_out_E1_E5_interpolation",
    )
    utr_15 = report_e15.metrics_by_model["utrnnet_v02_vector_field"]
    zv_15 = report_e15.metrics_by_model["zero_velocity"]
    assert utr_15.sinkhorn_w2_distance < zv_15.sinkhorn_w2_distance
    assert "E0_to_E1" in utr_15.epoch_ipa_trajectory
    assert "E4_to_E5" in utr_15.epoch_ipa_trajectory
