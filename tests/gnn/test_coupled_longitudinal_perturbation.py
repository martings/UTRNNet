"""Issue #20 (M12) tests: coupled longitudinal differentiation + 5-channel aUTR-gated perturbations."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.data import HeteroData

from utrnnet.data.factorized_mammary import FactorizedMammaryBatch
from utrnnet.evaluation.ifibyne_validation import build_synthetic_ifibyne_cohort
from utrnnet.evaluation.longitudinal_benchmarks import UTRNNetV02VectorField
from utrnnet.models.coupled_counterfactual import (
    COUPLED_VALIDATION_STAGE,
    CoupledCounterfactualStep,
    CoupledCounterfactualTrajectory,
    CoupledLongitudinalPerturbationRollout,
    simulate_coupled_longitudinal_perturbation,
)
from utrnnet.models.longitudinal_field import (
    EPOCH_ONEHOT_SLICE,
    EpochTransportCoupling,
    LongitudinalPushforwardDataset,
)
from utrnnet.training.perturbation_calibration import (
    PerturbationCalibrationConfig,
    calibrate_perturbation_model,
)
from utrnnet.training.trainer import set_reproducible_seed


def _assert_heterodata_on_cpu(graph: HeteroData) -> None:
    for nt in graph.node_types:
        for key, val in graph[nt].items():
            if isinstance(val, torch.Tensor):
                assert val.device.type == "cpu", f"Expected {nt}.{key} on cpu, got {val.device}"
    for et in graph.edge_types:
        for key, val in graph[et].items():
            if isinstance(val, torch.Tensor):
                assert val.device.type == "cpu", f"Expected {et}.{key} on cpu, got {val.device}"


def _assert_batch_on_cpu(batch: FactorizedMammaryBatch) -> None:
    for name in (
        "state_vectors",
        "regulator_dosage",
        "pas_counts",
        "pas_reliable_mask",
        "gene_counts",
        "gene_log1p_cp10k",
        "gene_eval_mask",
        "pas_to_gene_idx",
        "pas_relative_pos",
        "pas_rank_pos",
        "pas_site_class",
        "total_umi_per_sample",
        "gene_abundance_eval_mask",
    ):
        val = getattr(batch, name, None)
        if isinstance(val, torch.Tensor):
            assert val.device.type == "cpu", f"Expected batch.{name} on cpu, got {val.device}"
    if batch.scaffold_graph is not None:
        _assert_heterodata_on_cpu(batch.scaffold_graph)


def _build_trained_coupled_models(seed: int = 42):
    set_reproducible_seed(seed)
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=64, n_val=32, n_test=16, seed=seed)

    pert_cfg = PerturbationCalibrationConfig(
        epochs=18,
        batch_size=16,
        hidden_channels=32,
        num_layers=2,
        heads=4,
        dropout=0.05,
        seed=seed,
        device="cpu",
    )
    pert_model, _ = calibrate_perturbation_model(scaffold, datasets["train"], config=pert_cfg)
    pert_model.eval()

    ds_tr = datasets["train"]
    ep_idx = ds_tr.state_vectors[:, EPOCH_ONEHOT_SLICE].argmax(dim=-1).numpy()
    feat = np.concatenate([ds_tr.state_vectors[:, :7].numpy(), ds_tr.regulator_dosage.numpy()], axis=1)
    couplings: list[EpochTransportCoupling] = []
    for t in range(7):
        si = np.where(ep_idx == t)[0]
        di = np.where(ep_idx == t + 1)[0]
        if len(si) == 0 or len(di) == 0:
            continue
        cost = ((feat[si][:, None, :] - feat[di][None, :, :]) ** 2).mean(axis=-1)
        t_mat = np.exp(-cost / 0.25)
        t_mat = (t_mat / t_mat.sum(axis=1, keepdims=True)).astype(np.float32)
        couplings.append(
            EpochTransportCoupling(
                step_id=f"E{t}_to_E{t + 1}",
                source_epoch_idx=t,
                target_epoch_idx=t + 1,
                source_indices=torch.from_numpy(si),
                target_indices=torch.from_numpy(di),
                transport_matrix=torch.from_numpy(t_mat),
                allow_cell_level_pairing=False,
            )
        )

    long_ds = LongitudinalPushforwardDataset(ds_tr, couplings, allow_cell_level_pairing=False)
    vf_model = UTRNNetV02VectorField(
        hidden_channels=32,
        num_layers=2,
        heads=4,
        dropout=0.05,
        integrator="rk2",
        n_substeps=2,
        scaffold_graph=scaffold,
        allow_cell_level_pairing=False,
    )
    tr_s = ds_tr.state_vectors
    vf_model.field.set_manifold_normalization(
        tr_s[:, :3].mean(dim=0),
        tr_s[:, :3].std(dim=0, unbiased=False).clamp_min(0.1),
    )
    optimizer = torch.optim.AdamW(vf_model.parameters(), lr=3e-3, weight_decay=1e-4)
    transitions = long_ds.iter_transitions(attach_scaffold=False)
    vf_model.train()
    for _ in range(10):
        for tb in transitions:
            optimizer.zero_grad()
            vf_out = vf_model.forward_transition(scaffold, tb)
            loss, _ = vf_model.field.compute_pushforward_loss(vf_out, tb, min_gene_umi=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vf_model.parameters(), max_norm=2.0)
            optimizer.step()
    vf_model.eval()

    ds_val = datasets["val"]
    val_ep = ds_val.state_vectors[:, EPOCH_ONEHOT_SLICE].argmax(dim=-1)
    e5_indices = torch.where(val_ep == 5)[0].tolist()
    if not e5_indices:
        e5_indices = list(range(min(4, len(ds_val))))
    anchor_batch = ds_val.as_batch(e5_indices, attach_scaffold=True)
    return scaffold, datasets, vf_model, pert_model, anchor_batch


@pytest.fixture(scope="module")
def coupled_fixture():
    return _build_trained_coupled_models(seed=42)


def test_allow_cell_level_pairing_rejected_at_init_rollout_and_dataclasses(coupled_fixture):
    """Enforce allow_cell_level_pairing=False at init, rollout, forward, helper, and dataclasses."""
    scaffold, _, vf_model, pert_model, anchor_batch = coupled_fixture

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        CoupledLongitudinalPerturbationRollout(vf_model, pert_model, allow_cell_level_pairing=True)

    coupled = CoupledLongitudinalPerturbationRollout(vf_model, pert_model, allow_cell_level_pairing=False)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        coupled(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), allow_cell_level_pairing=True)

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        simulate_coupled_longitudinal_perturbation(
            vf_model,
            pert_model,
            scaffold,
            anchor_batch,
            epoch_sequence=(5, 6, 7),
            allow_cell_level_pairing=True,
        )

    valid_traj = coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), perturbations={})
    step0 = valid_traj.steps[0]

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        CoupledCounterfactualStep(
            horizon_idx=0,
            epoch_idx=5,
            epoch_label=step0.epoch_label,
            baseline_state=step0.baseline_state,
            perturbed_state=step0.perturbed_state,
            baseline_regulators=step0.baseline_regulators,
            perturbed_regulators=step0.perturbed_regulators,
            baseline_pas_probs=step0.baseline_pas_probs,
            perturbed_pas_probs=step0.perturbed_pas_probs,
            delta_pas_probs=step0.delta_pas_probs,
            baseline_log1p_mu_gene=step0.baseline_log1p_mu_gene,
            perturbed_log1p_mu_gene=step0.perturbed_log1p_mu_gene,
            delta_log1p_mu=step0.delta_log1p_mu,
            baseline_shortening_index=step0.baseline_shortening_index,
            perturbed_shortening_index=step0.perturbed_shortening_index,
            delta_si=step0.delta_si,
            baseline_m_genomic=step0.baseline_m_genomic,
            perturbed_m_genomic=step0.perturbed_m_genomic,
            delta_m_genomic=step0.delta_m_genomic,
            baseline_ipa_fraction=step0.baseline_ipa_fraction,
            perturbed_ipa_fraction=step0.perturbed_ipa_fraction,
            delta_ipa=step0.delta_ipa,
            autr_retention_weight=step0.autr_retention_weight,
            delta_decay_rate=step0.delta_decay_rate,
            delta_utr_survival=step0.delta_utr_survival,
            channel_responses=step0.channel_responses,
            allow_cell_level_pairing=True,
        )

    with pytest.raises(ValueError, match="allow_cell_level_pairing=True"):
        CoupledCounterfactualTrajectory(
            epoch_sequence=(5, 6, 7),
            steps=valid_traj.steps,
            allow_cell_level_pairing=True,
        )


def test_zero_perturbation_and_identity_produce_exact_zero_deltas_across_horizons(coupled_fixture):
    """Empty dict, multiplier=1.0, and delta=0.0 produce < 1e-5 deltas across all horizons (5, 6, 7)."""
    scaffold, _, vf_model, pert_model, anchor_batch = coupled_fixture
    coupled = CoupledLongitudinalPerturbationRollout(vf_model, pert_model)

    cases = [
        ({}, "multiplier", 1.0),
        ({"ZFP36": 1.0}, "multiplier", 1.0),
        ({"ZFP36": 0.0}, "delta", 1.0),
        ({}, "multiplier", 0.5),
    ]
    for pert_spec, mode, dt in cases:
        traj = coupled.rollout(
            scaffold,
            anchor_batch,
            epoch_sequence=(5, 6, 7),
            perturbations=pert_spec,
            mode=mode,
            dt=dt,
        )
        assert traj.epoch_sequence == (5, 6, 7)
        assert traj.n_horizons == 3
        assert traj.allow_cell_level_pairing is False
        assert traj.validation_stage == COUPLED_VALIDATION_STAGE

        for h, step in enumerate(traj.steps):
            assert step.horizon_idx == h
            assert step.epoch_idx == (5, 6, 7)[h]
            assert float((step.perturbed_state - step.baseline_state).abs().max().item()) < 1e-5
            assert float((step.perturbed_regulators - step.baseline_regulators).abs().max().item()) < 1e-5
            assert float(step.delta_pas_probs.abs().max().item()) < 1e-5
            assert float(step.delta_log1p_mu.abs().max().item()) < 1e-5
            assert float(step.delta_si.abs().max().item()) < 1e-5
            assert float(step.delta_m_genomic.abs().max().item()) < 1e-5
            assert float(step.delta_ipa.abs().max().item()) < 1e-5
            assert float(step.delta_decay_rate.abs().max().item()) < 1e-5
            # Valid PAS simplex sum = 1.0 per gene
            p_sum = torch.zeros_like(step.perturbed_log1p_mu_gene)
            p_sum.index_add_(1, anchor_batch.pas_to_gene_idx, step.perturbed_pas_probs)
            assert torch.allclose(p_sum, torch.ones_like(p_sum), atol=1e-5)
            # Propagated epoch one-hot matches target horizon epoch
            assert torch.all(step.perturbed_state[:, EPOCH_ONEHOT_SLICE].argmax(dim=-1) == step.epoch_idx)

    # Even if caller leaves models in .train() mode with dropout > 0, rollout is deterministic & restores flags
    vf_model.train()
    pert_model.train()
    try:
        traj_train = coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), perturbations={})
        assert float(traj_train.delta_log1p_mu.abs().max().item()) < 1e-5
        assert vf_model.training is True and pert_model.training is True
    finally:
        vf_model.eval()
        pert_model.eval()

    # Input validation checks
    with pytest.raises(ValueError, match="epoch_sequence"):
        coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5,))
    with pytest.raises(ValueError, match="dt"):
        coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), dt=0.0)
    with pytest.raises(ValueError, match="mode"):
        coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), perturbations={"ZFP36": 0.0}, mode="invalid")
    with pytest.raises(KeyError):
        coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), perturbations={"NO_SUCH_RBP": 0.0})


def test_kd_zfp36_persists_with_autr_retention_and_collapses_when_survival_zero(coupled_fixture):
    """KD_Zfp36 boosts Lif/Tnf across all horizons ONLY when distal aUTR survival_probability > 0."""
    scaffold, _, vf_model, pert_model, anchor_batch = coupled_fixture
    g_syms = list(scaffold["gene"].gene_symbols)
    lif_idx = g_syms.index("Lif")
    tnf_idx = g_syms.index("Tnf")

    traj_retained = simulate_coupled_longitudinal_perturbation(
        vf_model,
        pert_model,
        scaffold,
        anchor_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": 0.0},
        mode="multiplier",
    )
    assert traj_retained.validation_stage == "mechanistic_counterfactual_rollout"
    assert traj_retained.perturbation_spec == {"ZFP36": 0.0}
    assert traj_retained.epoch_sequence == (5, 6, 7)

    for step in traj_retained.steps:
        assert float(step.autr_retention_weight[:, lif_idx].mean().item()) > 0.1
        assert float(step.autr_retention_weight[:, tnf_idx].mean().item()) > 0.1
        assert float(step.delta_log1p_mu[:, lif_idx].mean().item()) > 0.05
        assert float(step.delta_log1p_mu[:, tnf_idx].mean().item()) > 0.05
        assert float(step.delta_decay_rate[:, lif_idx].mean().item()) < -0.05
        assert float(step.delta_decay_rate[:, tnf_idx].mean().item()) < -0.05
        assert float(step.perturbed_log1p_mu_gene[:, lif_idx].mean().item()) > float(
            step.baseline_log1p_mu_gene[:, lif_idx].mean().item()
        )

    # Mutate distal aUTR survival_probability == 0.0 on a cloned scaffold
    mut_scaffold = scaffold.clone()
    mut_scaffold["regulatory_region"].x = scaffold["regulatory_region"].x.clone()
    mut_scaffold["regulatory_region"].x_missing_mask = scaffold["regulatory_region"].x_missing_mask.clone()
    is_autr = mut_scaffold["regulatory_region"].x[:, 4] > 0.5
    mut_scaffold["regulatory_region"].x[is_autr, 3] = 0.0
    mut_scaffold["regulatory_region"].x_missing_mask[is_autr, 3] = False

    traj_collapsed = simulate_coupled_longitudinal_perturbation(
        vf_model,
        pert_model,
        mut_scaffold,
        anchor_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": 0.0},
        mode="multiplier",
    )
    for step in traj_collapsed.steps:
        assert float(step.autr_retention_weight[:, lif_idx].abs().max().item()) == 0.0
        assert float(step.autr_retention_weight[:, tnf_idx].abs().max().item()) == 0.0
        assert float(step.delta_log1p_mu[:, lif_idx].abs().max().item()) < 1e-5
        assert float(step.delta_log1p_mu[:, tnf_idx].abs().max().item()) < 1e-5
        assert float(step.delta_decay_rate[:, lif_idx].abs().max().item()) < 1e-5
        assert float(step.delta_decay_rate[:, tnf_idx].abs().max().item()) < 1e-5
        assert float(step.delta_si[:, lif_idx].abs().max().item()) < 1e-5
        assert float(step.delta_si[:, tnf_idx].abs().max().item()) < 1e-5

    # Also verify stacked trajectory property collapses across ALL horizons simultaneously
    assert float(traj_collapsed.delta_log1p_mu[:, :, [lif_idx, tnf_idx]].abs().max().item()) < 1e-5

    # Delta mode (-0.5) also rescues Lif/Tnf with retention and collapses when survival_probability == 0
    traj_delta = simulate_coupled_longitudinal_perturbation(
        vf_model,
        pert_model,
        scaffold,
        anchor_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": -0.5},
        mode="delta",
    )
    assert float(traj_delta.delta_log1p_mu[:, :, lif_idx].min().item()) > 0.01
    traj_delta_mut = simulate_coupled_longitudinal_perturbation(
        vf_model,
        pert_model,
        mut_scaffold,
        anchor_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": -0.5},
        mode="delta",
    )
    assert float(traj_delta_mut.delta_log1p_mu[:, :, [lif_idx, tnf_idx]].abs().max().item()) < 1e-5


def test_kd_snrnp70_elevates_ipa_on_multi_ipa_landmarks_only(coupled_fixture):
    """KD_Snrnp70 increases ipa_fraction on multi-IPA targets across horizons while Actb/Gapdh stay unchanged."""
    scaffold, _, vf_model, pert_model, anchor_batch = coupled_fixture
    g_syms = list(scaffold["gene"].gene_symbols)
    multi_ipa_syms = ("Lifr", "Stat3", "Gfra1", "Trp63", "Runx1")
    hk_syms = ("Actb", "Gapdh")

    coupled = CoupledLongitudinalPerturbationRollout(vf_model, pert_model)
    traj = coupled(
        scaffold,
        anchor_batch,
        epoch_sequence=(4, 5, 6),
        perturbations={"SNRNP70": 0.0},
        mode="multiplier",
    )
    assert traj.epoch_sequence == (4, 5, 6)
    assert traj.validation_stage == "mechanistic_counterfactual_rollout"

    for step in traj.steps:
        for sym in multi_ipa_syms:
            gi = g_syms.index(sym)
            assert float(step.delta_ipa[:, gi].mean().item()) > 1e-3, (
                f"Expected positive delta_ipa for {sym} at h={step.horizon_idx}"
            )
            assert float(step.perturbed_ipa_fraction[:, gi].mean().item()) > float(
                step.baseline_ipa_fraction[:, gi].mean().item()
            )
        for hk in hk_syms:
            hi = g_syms.index(hk)
            assert float(step.delta_ipa[:, hi].abs().max().item()) < 1e-5, (
                f"Expected zero delta_ipa for housekeeping {hk} at h={step.horizon_idx}"
            )


def test_zero_target_leakage_and_cpu_scaffold_preservation(coupled_fixture):
    """Corrupting anchor count/expression targets does not alter rollout; CPU scaffold & batch stay on CPU."""
    scaffold, datasets, vf_model, pert_model, anchor_batch = coupled_fixture
    coupled = CoupledLongitudinalPerturbationRollout(vf_model, pert_model)

    # 1. Zero target leakage check: corrupt observed gene_counts, gene_log1p_cp10k, and pas_counts
    corrupt_batch = datasets["val"].as_batch(list(range(anchor_batch.batch_size)), attach_scaffold=False)
    corrupt_batch.state_vectors = anchor_batch.state_vectors.clone()
    corrupt_batch.regulator_dosage = anchor_batch.regulator_dosage.clone()
    corrupt_batch.pas_reliable_mask = anchor_batch.pas_reliable_mask.clone()
    corrupt_batch.total_umi_per_sample = anchor_batch.total_umi_per_sample.clone()
    corrupt_batch.gene_counts = torch.full_like(anchor_batch.gene_counts, 1e6)
    corrupt_batch.gene_log1p_cp10k = torch.full_like(anchor_batch.gene_log1p_cp10k, 13.8)
    corrupt_batch.pas_counts = torch.full_like(anchor_batch.pas_counts, 1e5)

    traj_clean = coupled.rollout(
        scaffold,
        anchor_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": 0.0},
    )
    traj_corrupt = coupled.rollout(
        scaffold,
        corrupt_batch,
        epoch_sequence=(5, 6, 7),
        perturbations={"ZFP36": 0.0},
    )
    torch.testing.assert_close(traj_clean.delta_log1p_mu, traj_corrupt.delta_log1p_mu, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(traj_clean.delta_si, traj_corrupt.delta_si, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(traj_clean.delta_ipa, traj_corrupt.delta_ipa, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(traj_clean.delta_decay_rate, traj_corrupt.delta_decay_rate, atol=1e-6, rtol=1e-6)

    # 2. CPU scaffold preservation on CPU
    _assert_heterodata_on_cpu(scaffold)
    _assert_batch_on_cpu(anchor_batch)

    # 3. CUDA + mixed CPU/CUDA device safety when CUDA is available
    if torch.cuda.is_available():
        try:
            # Mixed device: vf on CPU, pert_model on CUDA
            pert_cuda = pert_model.to("cuda")
            traj_mixed = coupled.rollout(
                scaffold,
                anchor_batch,
                epoch_sequence=(5, 6, 7),
                perturbations={"ZFP36": 0.0},
            )
            _assert_heterodata_on_cpu(scaffold)
            _assert_batch_on_cpu(anchor_batch)
            assert traj_mixed.validation_stage == "mechanistic_counterfactual_rollout"
            assert traj_mixed.delta_log1p_mu.device.type == "cuda"
            torch.testing.assert_close(
                traj_mixed.delta_log1p_mu.cpu(), traj_clean.delta_log1p_mu.cpu(), atol=1e-4, rtol=1e-4
            )

            # Both models on CUDA
            vf_cuda = vf_model.to("cuda")
            traj_cuda = coupled.rollout(
                scaffold,
                anchor_batch,
                epoch_sequence=(5, 6, 7),
                perturbations={"ZFP36": 0.0},
            )
            _assert_heterodata_on_cpu(scaffold)
            _assert_batch_on_cpu(anchor_batch)
            assert traj_cuda.validation_stage == "mechanistic_counterfactual_rollout"
            assert traj_cuda.delta_log1p_mu.device.type == "cuda"
            torch.testing.assert_close(
                traj_cuda.delta_log1p_mu.cpu(), traj_clean.delta_log1p_mu.cpu(), atol=1e-4, rtol=1e-4
            )
        finally:
            pert_model.to("cpu")
            vf_model.to("cpu")


def test_non_finite_interventions_and_invalid_dt_rejected_without_side_effects(coupled_fixture):
    """NaN, infinities, booleans, invalid mode, and bad dt raise ValueError before cloning or flipping model state."""
    scaffold, _, vf_model, pert_model, anchor_batch = coupled_fixture
    coupled = CoupledLongitudinalPerturbationRollout(vf_model, pert_model)

    # Warm up once so simplex incidence cache IDs are populated and verify rejected calls do not clear them.
    valid_traj = coupled.rollout(scaffold, anchor_batch, epoch_sequence=(5, 6, 7), perturbations={})
    vf_cache_before = vf_model.field.simplex_model._cached_scaffold_id
    pert_cache_before = pert_model.simplex_model._cached_scaffold_id

    bad_dosages = (
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
        True,
        False,
        np.bool_(True),
    )
    bad_dts = (
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.5,
        True,
        False,
    )

    def _forbid_clone(self, *args, **kwargs):  # pragma: no cover - test fails if reached
        raise AssertionError("scaffold.clone must not be called before intervention validation.")

    vf_model.train()
    pert_model.eval()
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(HeteroData, "clone", _forbid_clone)

            for mode in ("multiplier", "delta"):
                for bad_val in bad_dosages:
                    with pytest.raises(ValueError, match="ZFP36"):
                        coupled.rollout(
                            scaffold,
                            anchor_batch,
                            epoch_sequence=(5, 6, 7),
                            perturbations={"ZFP36": bad_val},
                            mode=mode,
                        )
                    assert vf_model.training is True
                    assert pert_model.training is False
                    _assert_heterodata_on_cpu(scaffold)
                    _assert_batch_on_cpu(anchor_batch)

                    with pytest.raises(ValueError, match="ZFP36"):
                        coupled(
                            scaffold,
                            anchor_batch,
                            epoch_sequence=(5, 6, 7),
                            perturbations={"ZFP36": bad_val},
                            mode=mode,
                        )
                    with pytest.raises(ValueError, match="ZFP36"):
                        simulate_coupled_longitudinal_perturbation(
                            vf_model,
                            pert_model,
                            scaffold,
                            anchor_batch,
                            epoch_sequence=(5, 6, 7),
                            perturbations={"ZFP36": bad_val},
                            mode=mode,
                        )

            for bad_dt in bad_dts:
                with pytest.raises(ValueError, match="dt"):
                    coupled.rollout(
                        scaffold,
                        anchor_batch,
                        epoch_sequence=(5, 6, 7),
                        perturbations={"ZFP36": 0.0},
                        dt=bad_dt,
                    )
                with pytest.raises(ValueError, match="dt"):
                    simulate_coupled_longitudinal_perturbation(
                        vf_model,
                        pert_model,
                        scaffold,
                        anchor_batch,
                        epoch_sequence=(5, 6, 7),
                        perturbations={"ZFP36": 0.0},
                        dt=bad_dt,
                    )

            for bad_mode in ("override", "invalid"):
                with pytest.raises(ValueError, match="mode"):
                    coupled.rollout(
                        scaffold,
                        anchor_batch,
                        epoch_sequence=(5, 6, 7),
                        perturbations={"ZFP36": 0.0},
                        mode=bad_mode,
                    )
                with pytest.raises(ValueError, match="mode"):
                    simulate_coupled_longitudinal_perturbation(
                        vf_model,
                        pert_model,
                        scaffold,
                        anchor_batch,
                        epoch_sequence=(5, 6, 7),
                        perturbations={"ZFP36": 0.0},
                        mode=bad_mode,
                    )

            # Confirm dataclass constructor also rejects non-finite interventions and bad dt.
            with pytest.raises(ValueError, match="ZFP36"):
                CoupledCounterfactualTrajectory(
                    epoch_sequence=(5, 6, 7),
                    steps=valid_traj.steps,
                    perturbation_spec={"ZFP36": float("nan")},
                    mode="multiplier",
                )
            with pytest.raises(ValueError, match="dt"):
                CoupledCounterfactualTrajectory(
                    epoch_sequence=(5, 6, 7),
                    steps=valid_traj.steps,
                    dt=float("inf"),
                )

        assert vf_model.training is True
        assert pert_model.training is False
        assert vf_model.field.simplex_model._cached_scaffold_id == vf_cache_before
        assert pert_model.simplex_model._cached_scaffold_id == pert_cache_before
        _assert_heterodata_on_cpu(scaffold)
        _assert_batch_on_cpu(anchor_batch)

        # Also guard the opposite mixed training-mode polarity and finite float64 values overflowing float32.
        vf_model.eval()
        pert_model.train()
        with pytest.raises(ValueError, match="Non-finite perturbed regulator dosage"):
            coupled.rollout(
                scaffold,
                anchor_batch,
                epoch_sequence=(5, 6, 7),
                perturbations={"ZFP36": 1e308},
                mode="delta",
            )
        assert vf_model.training is False
        assert pert_model.training is True
        _assert_heterodata_on_cpu(scaffold)
        _assert_batch_on_cpu(anchor_batch)
    finally:
        vf_model.eval()
        pert_model.eval()
