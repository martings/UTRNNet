"""Phase 3 tests: factorized FiLM GNN, Multi-PAS simplex head, Dirichlet-Multinomial masking, UTR-decay coupling, and 5-baseline benchmark."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.contracts.apa_metrics import derive_apa_metrics_from_simplex
from utrnnet.contracts.schema import AMBIGUITY_STATUS_TO_CODE, EVIDENCE_TIER_FACTORS
from utrnnet.data import (
    FactorizedMammaryDataset,
    build_mammary_scaffold_from_bundle,
    build_synthetic_mammary_cohort,
    create_factorized_mammary_loader,
)
from utrnnet.evaluation import (
    NonGraphMLPBaseline,
    RidgeRegressionBaseline,
    V02BenchmarkConfig,
    ZeroDeltaBaseline,
    evaluate_v02_predictions,
    run_v02_simplex_benchmark,
)
from utrnnet.evaluation.v02_baselines import _spearman_corr
from utrnnet.models import (
    UTRNNetV02SimplexModel,
    compute_masked_dirichlet_multinomial_nll,
    compute_masked_simplex_jsd,
    compute_masked_simplex_with_concentration,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.models.simplex_field import _FactorizedEdgeAttnLayer
from utrnnet.training import set_reproducible_seed

BUNDLE_DIR = Path(os.environ.get(
    "MAMMARY_UTRNNET_BUNDLE",
    "/scratch/users/megas/scPolASeq_downstream/mammary_gland/utrnnet_v02_bundle",
))


def test_per_gene_simplex_normalization_and_isoform_conservation():
    set_reproducible_seed(42)
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=6, n_train=12, n_val=6, n_test=6, seed=42)
    loader = create_factorized_mammary_loader(datasets["train"], batch_size=6, shuffle=False)
    batch = next(iter(loader))

    model = UTRNNetV02SimplexModel(
        hidden_channels=32,
        state_dim=int(batch.state_vectors.shape[1]),
        num_layers=2,
        heads=4,
        dropout=0.0,
        scaffold_graph=scaffold,
    )
    out = model(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
    )

    n_genes = int(scaffold["gene"].x.shape[0])
    bsz = batch.batch_size
    gene_prob_sums = torch.zeros((bsz, n_genes), dtype=out.pas_probs.dtype)
    gene_prob_sums.index_add_(1, batch.pas_to_gene_idx, out.pas_probs)
    assert torch.allclose(gene_prob_sums, torch.ones_like(gene_prob_sums), atol=1e-5)
    assert torch.all(out.pas_probs >= 0.0)
    assert torch.all(out.pas_concentrations > 0.0)
    assert torch.all(out.mu_gene >= 0.0)
    assert torch.all(out.mu_isoform >= 0.0)

    # Expected isoform availability sums strictly to gene availability
    iso_sums = torch.zeros((bsz, n_genes), dtype=out.mu_isoform.dtype)
    iso_sums.index_add_(1, batch.pas_to_gene_idx, out.mu_isoform)
    assert torch.allclose(iso_sums, out.mu_gene, atol=1e-4, rtol=1e-4)


def test_masked_dirichlet_multinomial_zero_gradient_on_pal2017_plus_strand():
    """Verify sites with pas_reliable_mask == False (Pal_2017 (+) guard) receive EXACTLY 0.0 gradient."""
    set_reproducible_seed(7)
    # 2 samples x 2 genes (gene 0 on '+' strand with 3 PAS; gene 1 on '-' strand with 3 PAS)
    pas_to_gene = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    pas_counts = torch.tensor(
        [
            [20.0, 5.0, 15.0, 10.0, 8.0, 12.0],  # sample 0: Tier-A (both strands reliable)
            [30.0, 10.0, 5.0, 14.0, 6.0, 20.0],  # sample 1: Pal_2017 (+ unreliable, - reliable)
        ],
        dtype=torch.float32,
    )
    reliable_mask = torch.tensor(
        [
            [True, True, True, True, True, True],
            [False, False, False, True, True, True],
        ],
        dtype=torch.bool,
    )

    logits = torch.randn((2, 6), dtype=torch.float32, requires_grad=True)
    alpha = F.softplus(logits) + 0.05
    pas_probs = torch.cat(
        [
            torch.softmax(logits[:, :3], dim=-1),
            torch.softmax(logits[:, 3:], dim=-1),
        ],
        dim=-1,
    )

    # 1. Masked Dirichlet-Multinomial NLL gradient check
    dm_loss = compute_masked_dirichlet_multinomial_nll(
        alpha,
        pas_counts,
        pas_to_gene,
        pas_reliable_mask=reliable_mask,
        n_genes=2,
        min_gene_umi=1.0,
    )
    assert dm_loss.requires_grad
    dm_loss.backward()
    assert logits.grad is not None
    # Exact bit-for-bit zero gradient on masked (+) strand sites in sample 1
    assert torch.all(logits.grad[~reliable_mask] == 0.0)
    assert float(logits.grad[reliable_mask].abs().max().item()) > 0.0

    # 2. Masked JSD gradient check
    logits_jsd = logits.detach().clone().requires_grad_(True)
    probs_jsd = torch.cat(
        [
            torch.softmax(logits_jsd[:, :3], dim=-1),
            torch.softmax(logits_jsd[:, 3:], dim=-1),
        ],
        dim=-1,
    )
    jsd_loss = compute_masked_simplex_jsd(
        probs_jsd,
        pas_counts,
        pas_to_gene,
        pas_reliable_mask=reliable_mask,
        n_genes=2,
        min_gene_umi=5.0,
    )
    jsd_loss.backward()
    assert logits_jsd.grad is not None
    assert torch.all(logits_jsd.grad[~reliable_mask] == 0.0)
    assert float(logits_jsd.grad[reliable_mask].abs().max().item()) > 0.0

    # 3. Also test partial masking within a single gene
    partial_mask = torch.tensor([[True, False, True, True, True, True]], dtype=torch.bool)
    logits_p = torch.randn((1, 6), dtype=torch.float32, requires_grad=True)
    dm_partial = compute_masked_dirichlet_multinomial_nll(
        F.softplus(logits_p) + 0.05,
        pas_counts[:1],
        pas_to_gene,
        pas_reliable_mask=partial_mask,
        n_genes=2,
    )
    dm_partial.backward()
    assert float(logits_p.grad[0, 1].item()) == 0.0


def test_differentiable_apa_metrics_parity_against_canonical_contract():
    """Verify exact numerical parity between PyTorch simplex derivation and `utrnnet.contracts.apa_metrics`."""
    # Gene 0: 4 PAS (exonic_3utr, intronic_ipa, exonic_3utr, extended_3p)
    # Gene 1: 1 PAS (single-PAS gene -> SI=0.0, M_rank=-1.0)
    pas_to_gene = torch.tensor([0, 0, 0, 0, 1], dtype=torch.long)
    pas_rel_pos = torch.tensor([0.05, 0.35, 0.70, 0.98, 0.50], dtype=torch.float32)
    pas_rank_pos = torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0, 0.0], dtype=torch.float32)
    pas_site_cls = torch.tensor([0, 1, 0, 2, 0], dtype=torch.long)  # 0=exonic_3utr, 1=intronic_ipa, 2=extended_3p

    logits = torch.tensor([[1.2, -0.4, 0.7, 0.9, 0.0], [-1.0, 0.5, 0.2, 2.0, 0.0]], requires_grad=True)
    p0 = torch.softmax(logits[:, :4], dim=-1)
    p1 = torch.ones((2, 1), dtype=torch.float32)
    pas_probs = torch.cat([p0, p1], dim=-1)

    torch_out = derive_apa_metrics_from_simplex_torch(
        pas_probs, pas_to_gene, pas_rank_pos, pas_rel_pos, pas_site_cls, n_genes=2
    )

    cls_names = ["exonic_3utr", "intronic_ipa", "exonic_3utr", "extended_3p"]
    for b in range(2):
        ref0 = derive_apa_metrics_from_simplex(
            p0[b].detach().numpy(),
            site_classes=cls_names,
            genomic_positions=pas_rel_pos[:4].numpy(),
            normalize=False,
        )
        ref1 = derive_apa_metrics_from_simplex(
            [1.0],
            site_classes=["exonic_3utr"],
            genomic_positions=[0.50],
            normalize=False,
        )
        for key in ("shortening_index", "magnetization_rank", "magnetization_genomic", "ipa_fraction", "extended3p_fraction", "apa_entropy"):
            assert abs(float(torch_out[key][b, 0].item()) - float(ref0[key])) < 1e-5, f"Mismatch on gene 0 {key}"
            assert abs(float(torch_out[key][b, 1].item()) - float(ref1[key])) < 1e-5, f"Mismatch on gene 1 {key}"

    # Verify differentiability back to logits
    loss = torch_out["shortening_index"].sum() + torch_out["magnetization_genomic"].sum() + torch_out["ipa_fraction"].sum()
    loss.backward()
    assert logits.grad is not None
    assert float(logits.grad[:, :4].abs().max().item()) > 0.0


def test_utr_decay_coupling_zfp36_distal_vs_proximal_escape():
    """High Zfp36 (decay_rate=+0.95) selectively depresses log1p_mu when distal ARE-bearing aUTR dominates vs proximal escape."""
    set_reproducible_seed(11)
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=4, n_train=8, n_val=4, n_test=4, seed=11)
    batch = datasets["train"].as_batch([0])
    n_genes = int(scaffold["gene"].x.shape[0])
    n_pas = int(scaffold["pas"].x.shape[0])
    n_reg = int(batch.regulator_dosage.shape[1])

    model = UTRNNetV02SimplexModel(hidden_channels=32, state_dim=int(batch.state_vectors.shape[1]), scaffold_graph=scaffold)
    model.eval()
    v_iv = model._get_v_intrinsic(scaffold, torch.device("cpu"))
    cis_ei, cis_ew = model._get_cis_incidence(scaffold, n_pas, n_reg)

    # Zero out neural AUBP residual weights slightly so test cleanly inspects calibrated biophysical prior + full head
    # AND also verify gradients flow to all 5 v_intrinsic channels!
    z_dict = model.encoder(scaffold, batch.state_vectors, batch.regulator_dosage, v_iv)

    # Gene 0 is ARE-bearing (Zfp36 bound to distal p_dist=2, NOT proximal p_prox=0)
    probs_distal = torch.zeros((1, n_pas), dtype=torch.float32)
    probs_proximal = torch.zeros((1, n_pas), dtype=torch.float32)
    for g in range(n_genes):
        probs_distal[0, g * 3 : g * 3 + 3] = torch.tensor([0.05, 0.05, 0.90])
        probs_proximal[0, g * 3 : g * 3 + 3] = torch.tensor([0.90, 0.05, 0.05])

    r_low_zfp36 = batch.regulator_dosage.clone()
    r_low_zfp36[0, 0] = 0.1  # Zfp36 low
    r_high_zfp36 = batch.regulator_dosage.clone()
    r_high_zfp36[0, 0] = 3.5  # Zfp36 peak (Lactation_6dpp)

    with torch.no_grad():
        mu_low_dist, *_ = model.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_distal, batch.state_vectors, r_low_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
        mu_high_dist, *_ = model.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_distal, batch.state_vectors, r_high_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
        mu_low_prox, *_ = model.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_proximal, batch.state_vectors, r_low_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
        mu_high_prox, *_ = model.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_proximal, batch.state_vectors, r_high_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )

    # Distal ARE-bearing gene 0 must experience much stronger Zfp36 depression than proximal escape
    delta_dist = float((mu_high_dist[0, 0] - mu_low_dist[0, 0]).item())
    delta_prox = float((mu_high_prox[0, 0] - mu_low_prox[0, 0]).item())
    assert delta_dist < -0.25, f"Expected strong Zfp36 repression on distal ARE isoform, got {delta_dist}"
    assert delta_dist < delta_prox - 0.20, f"Expected proximal escape (delta_dist={delta_dist} vs delta_prox={delta_prox})"

    # Verify all 5 channels of v_intrinsic receive non-zero gradient in full forward + loss
    v_iv_req = v_iv.clone().detach().requires_grad_(True)
    out = model(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        v_intrinsic=v_iv_req,
    )
    loss, _ = model.compute_loss(
        out,
        pas_counts=batch.pas_counts,
        gene_log1p_cp10k=batch.gene_log1p_cp10k,
        pas_to_gene_idx=batch.pas_to_gene_idx,
        pas_reliable_mask=batch.pas_reliable_mask,
        gene_eval_mask=batch.gene_eval_mask,
    )
    loss.backward()
    assert v_iv_req.grad is not None
    channel_grad_norms = v_iv_req.grad.abs().sum(dim=0)
    assert torch.all(channel_grad_norms > 0.0), f"Expected all 5 v_intrinsic channels active, got {channel_grad_norms}"

    # Verify NoUTRCouplingAblation ignores pas_probs in abundance head
    model_nocoup = UTRNNetV02SimplexModel(
        hidden_channels=32, state_dim=int(batch.state_vectors.shape[1]), couple_utr_abundance=False, scaffold_graph=scaffold
    )
    model_nocoup.eval()
    with torch.no_grad():
        mu_nc_dist, _, _, _, _, _, surv_dist, *_ = model_nocoup.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_distal, batch.state_vectors, r_high_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
        mu_nc_prox, _, _, _, _, _, surv_prox, *_ = model_nocoup.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_proximal, batch.state_vectors, r_high_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
    assert torch.all(surv_dist == 0.0) and torch.all(surv_prox == 0.0)
    assert torch.allclose(mu_nc_dist, mu_nc_prox, atol=1e-6)


def test_five_baseline_benchmark_synthetic_cohort(tmp_path: Path):
    """Run full 6-way benchmark (5 baselines/ablations + UTRNNetV02SimplexModel) on biophysical synthetic cohort."""
    scaffold, datasets = build_synthetic_mammary_cohort(
        n_genes=6, n_train=48, n_val=16, n_test=24, include_tier_b_pal2017=True, seed=42
    )
    cfg = V02BenchmarkConfig(
        seed=42,
        hidden_channels=48,
        num_layers=2,
        heads=4,
        dropout=0.0,
        lr=4e-3,
        epochs=40,
        batch_size=16,
        min_gene_umi_eval=5.0,
        device="cpu",
    )
    report = run_v02_simplex_benchmark(
        scaffold, datasets["train"], datasets["test"], config=cfg, output_dir=tmp_path
    )
    assert (tmp_path / "v02_benchmark_report.json").exists()
    expected_keys = {
        "zero_delta",
        "ridge",
        "non_graph_mlp",
        "random_edge_control",
        "no_utr_coupling",
        "utrnnet_v02_full",
    }
    assert set(report.metrics_by_model.keys()) == expected_keys

    full = report.metrics_by_model["utrnnet_v02_full"]
    zd = report.metrics_by_model["zero_delta"]
    ridge = report.metrics_by_model["ridge"]

    for m in report.metrics_by_model.values():
        assert np.isfinite(m.jsd) and 0.0 <= m.jsd <= 1.0
        assert np.isfinite(m.log1p_mu_mse)
        assert np.isfinite(m.log1p_mu_isoform_mse)
        assert np.isfinite(m.dirichlet_nll)
        assert np.isfinite(m.dirichlet_calibration_error)

    # Full model strictly outperforms ZeroDelta & Ridge NLL with calibrated simplex/abundance convergence
    assert full.jsd < 0.35 * zd.jsd and full.jsd < 0.03
    assert full.si_pearson > 0.85 and full.si_pearson > zd.si_pearson
    assert full.ipa_pearson > zd.ipa_pearson
    assert full.log1p_mu_mse < 0.35 * zd.log1p_mu_mse
    assert full.log1p_mu_isoform_mse < 0.35 * zd.log1p_mu_isoform_mse
    assert full.dirichlet_nll < zd.dirichlet_nll
    assert full.dirichlet_nll < ridge.dirichlet_nll
    assert full.dirichlet_calibration_error < zd.dirichlet_calibration_error
    assert full.dirichlet_calibration_error < 0.10

    import typing
    from utrnnet.evaluation.v02_baselines import _train_and_eval_v02_model

    hints = typing.get_type_hints(_train_and_eval_v02_model)
    assert hints["model"] is UTRNNetV02SimplexModel


@pytest.mark.skipif(not BUNDLE_DIR.exists(), reason="utrnnet_v02_bundle not present on disk")
def test_bundle_metacell_and_cell_loader_tier_a_tier_b_and_smoke_benchmark():
    """Verify real `utrnnet_v02_bundle/` loading across Tier-A, Tier-B (Pal_2017 (+) guard), splits, and cell resolution."""
    # 1. Tier-A metacell train/test (replicate split)
    ds_a_train = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="train",
        split_strategy="replicate",
        max_genes=24,
        max_samples=48,
        seed=42,
    )
    ds_a_test = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="test",
        split_strategy="replicate",
        scaffold_graph=ds_a_train.scaffold_graph,
        max_samples=24,
        seed=42,
    )
    assert len(ds_a_train) > 0 and len(ds_a_test) > 0
    assert bool(ds_a_train.pas_reliable_mask.all())

    # 2. Tier-B metacell check: Pal_2017 (+) strand MUST be False in pas_reliable_mask
    ds_b_only = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_b_only",
        split="all",
        scaffold_graph=ds_a_train.scaffold_graph,
        max_samples=32,
        seed=42,
    )
    plus_pas = ds_a_train.scaffold_graph["pas"].is_plus_strand
    if bool(plus_pas.any()):
        assert not bool(ds_b_only.pas_reliable_mask[:, plus_pas].any()), "Pal_2017 (+) strand must be masked False!"
    minus_pas = ~plus_pas
    if bool(minus_pas.any()):
        assert bool(ds_b_only.pas_reliable_mask[:, minus_pas].all()), "Pal_2017 (-) strand must remain reliable True!"

    # 3. Epoch holdout and gene holdout splits
    ds_ep_test = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_b",
        split="test",
        split_strategy="epoch",
        scaffold_graph=ds_a_train.scaffold_graph,
        max_samples=24,
        seed=42,
    )
    assert len(ds_ep_test) > 0

    ds_gene_test = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="test",
        split_strategy="gene",
        scaffold_graph=ds_a_train.scaffold_graph,
        max_samples=16,
        seed=42,
    )
    assert ds_gene_test.gene_eval_mask.shape == (len(ds_gene_test), int(ds_a_train.scaffold_graph["gene"].x.shape[0]))

    # 4. Cell resolution factored mask smoke test
    ds_cell = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="cell",
        tier="tier_b",
        split="train",
        split_strategy="replicate",
        scaffold_graph=ds_a_train.scaffold_graph,
        max_samples=16,
        seed=42,
    )
    assert len(ds_cell) == 16
    assert ds_cell.pas_reliable_mask.shape == ds_cell.pas_counts.shape

    # 5. Quick 6-model smoke benchmark on Tier-A real bundle metacells
    cfg = V02BenchmarkConfig(
        seed=42,
        hidden_channels=32,
        num_layers=2,
        heads=4,
        dropout=0.0,
        lr=3e-3,
        epochs=5,
        batch_size=16,
        min_gene_umi_eval=5.0,
        device="cpu",
    )
    report = run_v02_simplex_benchmark(ds_a_train.scaffold_graph, ds_a_train, ds_a_test, config=cfg)
    assert len(report.metrics_by_model) == 6
    for name, m in report.metrics_by_model.items():
        assert np.isfinite(m.jsd), f"{name} JSD non-finite"
        assert np.isfinite(m.log1p_mu_mse), f"{name} log1p_mu_mse non-finite"


@pytest.mark.skipif(os.environ.get("UTRNNET_RUN_FULL_BENCHMARK") != "1", reason="full GPU benchmark is opt-in")
@pytest.mark.parametrize("tier", ["tier_a", "tier_b"])
@pytest.mark.parametrize("split_strategy", ["replicate", "gene"])
def test_full_canonical_scaffold_benchmark(tier, split_strategy, tmp_path):
    """Evaluate all five controls against the full model on the canonical graph."""
    scaffold_path = BUNDLE_DIR / "priors" / "mammary_static_scaffold_graph.pt"
    assert scaffold_path.is_file(), f"Canonical scaffold is missing at {scaffold_path}"
    device = torch.device(os.environ.get("UTRNNET_BENCHMARK_DEVICE", "cuda"))
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but unavailable"

    train = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR, tier=tier, split="train", split_strategy=split_strategy, scaffold_path=scaffold_path
    )
    test = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR, tier=tier, split="test", split_strategy=split_strategy, scaffold_graph=train.scaffold_graph
    )
    assert train.scaffold_graph["gene"].num_nodes == 3831
    assert bool(train.gene_eval_mask.any()) and bool(test.gene_eval_mask.any())
    if split_strategy == "replicate":
        assert set(train.sample_ids).isdisjoint(test.sample_ids)
    else:
        assert not bool((train.gene_eval_mask.any(dim=0) & test.gene_eval_mask.any(dim=0)).any())

    output_root = Path(os.environ.get("UTRNNET_BENCHMARK_OUTPUT", str(tmp_path)))
    report = run_v02_simplex_benchmark(
        train.scaffold_graph,
        train,
        test,
        config=V02BenchmarkConfig(device=str(device), measure_cuda_peak=True),
        output_dir=output_root / tier / split_strategy,
    )
    if device.type == "cuda":
        assert report.full_model_peak_cuda_bytes is not None
        assert report.full_model_peak_cuda_bytes < 10_000_000_000

    assert len(report.metrics_by_model) == 6
    full = report.metrics_by_model["utrnnet_v02_full"]
    assert full.n_reliable_pas_genes > 0
    lower_is_better = ("jsd", "log1p_mu_isoform_mse", "dirichlet_calibration_error")
    higher_is_better = (
        "si_pearson", "si_spearman", "m_genomic_pearson", "m_genomic_spearman", "ipa_pearson", "ipa_spearman"
    )
    failed = []
    for name, baseline in report.metrics_by_model.items():
        if name == "utrnnet_v02_full":
            continue
        failed.extend(
            f"{name}/{metric}" for metric in lower_is_better if not getattr(full, metric) < getattr(baseline, metric)
        )
        failed.extend(
            f"{name}/{metric}" for metric in higher_is_better if not getattr(full, metric) > getattr(baseline, metric)
        )
    assert not failed, failed


def test_chunked_attention_parity_and_gradients():
    """Verify two-pass memory-bounded chunked attention matches unchunked forward outputs and gradients."""
    set_reproducible_seed(17)
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=6, n_train=8, n_val=4, n_test=4, seed=17)
    batch = datasets["train"].as_batch([0, 1, 2, 3])

    model_full = UTRNNetV02SimplexModel(
        hidden_channels=32,
        state_dim=int(batch.state_vectors.shape[1]),
        num_layers=2,
        heads=4,
        dropout=0.0,
        scaffold_graph=scaffold,
        edge_chunk_size=100_000,
    )
    model_chunked = UTRNNetV02SimplexModel(
        hidden_channels=32,
        state_dim=int(batch.state_vectors.shape[1]),
        num_layers=2,
        heads=4,
        dropout=0.0,
        scaffold_graph=scaffold,
        edge_chunk_size=3,  # Force multi-chunk attention across all edge types
    )
    model_chunked.load_state_dict(model_full.state_dict())
    model_full.eval()
    model_chunked.eval()

    out_full = model_full(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        pas_reliable_mask=batch.pas_reliable_mask,
        total_umi_per_sample=batch.total_umi_per_sample,
    )
    out_chk = model_chunked(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        pas_reliable_mask=batch.pas_reliable_mask,
        total_umi_per_sample=batch.total_umi_per_sample,
    )

    assert torch.allclose(out_full.pas_logits, out_chk.pas_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_full.pas_probs, out_chk.pas_probs, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_full.pas_concentrations, out_chk.pas_concentrations, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_full.log1p_mu_gene, out_chk.log1p_mu_gene, atol=1e-5, rtol=1e-5)

    loss_f, _ = model_full.compute_loss(
        out_full,
        pas_counts=batch.pas_counts,
        pas_to_gene_idx=batch.pas_to_gene_idx,
        gene_counts=batch.gene_counts,
        pas_reliable_mask=batch.pas_reliable_mask,
        gene_eval_mask=batch.gene_eval_mask,
        gene_abundance_eval_mask=batch.gene_abundance_eval_mask,
    )
    loss_c, _ = model_chunked.compute_loss(
        out_chk,
        pas_counts=batch.pas_counts,
        pas_to_gene_idx=batch.pas_to_gene_idx,
        gene_counts=batch.gene_counts,
        pas_reliable_mask=batch.pas_reliable_mask,
        gene_eval_mask=batch.gene_eval_mask,
        gene_abundance_eval_mask=batch.gene_abundance_eval_mask,
    )
    loss_f.backward()
    loss_c.backward()

    for (n1, p1), (n2, p2) in zip(model_full.named_parameters(), model_chunked.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Gradient mismatch in {n1}"


def test_chunked_attention_does_not_save_edge_activations():
    edge_type = ("regulatory_region", "candidate_binding", "regulator")
    scaffold = HeteroData()
    edge_ids = torch.arange(37)
    edges = scaffold[edge_type]
    edges.edge_index = torch.stack([edge_ids % 5, edge_ids % 6])
    edges.edge_attr = torch.randn(37, 5)
    edges.edge_attr_missing_mask = torch.zeros_like(edges.edge_attr, dtype=torch.bool)
    x = {"regulatory_region": torch.randn(3, 5, 8), "regulator": torch.randn(3, 7, 8)}
    layer = _FactorizedEdgeAttnLayer(hidden_channels=8, state_dim=2, heads=2, edge_chunk_size=11)
    saved_edge_shapes = []

    def record_saved_tensor(tensor):
        if tensor.is_floating_point() and tensor.ndim >= 2 and tensor.shape[0] == 11:
            saved_edge_shapes.append(tensor.shape)
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(record_saved_tensor, lambda tensor: tensor):
        out = layer(x, scaffold, torch.randn(3, 10))["regulator"]
        out.square().mean().backward()

    assert not saved_edge_shapes
    assert torch.isfinite(out).all()  # Includes a destination with no edges.


def test_ridge_pas_fit_does_not_depend_on_held_out_gene_counts():
    _, datasets = build_synthetic_mammary_cohort(n_genes=3, n_train=8, n_val=2, n_test=2, seed=29)
    ds = datasets["train"]
    ds.gene_eval_mask[:, 1] = False
    held_out_sites = ds.pas_to_gene_idx == 1
    original = RidgeRegressionBaseline().fit(ds)

    ds.pas_counts[:, held_out_sites] = 0.0
    ds.pas_counts[:, int(torch.where(held_out_sites)[0][0])] = torch.arange(1, len(ds) + 1) * 1000.0
    changed = RidgeRegressionBaseline().fit(ds)

    assert torch.equal(original.w_pas, changed.w_pas)
    assert torch.equal(original.b_pas, changed.b_pas)


def test_partial_pas_masking_zero_gradient_and_dirichlet_mean_consistency():
    """Verify partial PAS masking zeroes masked-site probs/grads and E[Dir(alpha)] == pas_probs across models."""
    set_reproducible_seed(23)
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=4, n_train=12, n_val=4, n_test=4, seed=23)
    train_ds = datasets["train"]
    n_genes = int(scaffold["gene"].x.shape[0])
    n_pas = int(scaffold["pas"].x.shape[0])

    # Create partially masked reliability on gene 0 ([True, False, True]) and fully masked gene 1 ([False, False, False])
    partial_mask = torch.ones_like(train_ds.pas_reliable_mask)
    partial_mask[:, 1] = False
    partial_mask[:, 3:6] = False
    masked_ds = FactorizedMammaryDataset(
        sample_ids=train_ds.sample_ids,
        state_vectors=train_ds.state_vectors,
        regulator_dosage=train_ds.regulator_dosage,
        pas_counts=train_ds.pas_counts,
        pas_reliable_mask=partial_mask,
        gene_counts=train_ds.gene_counts,
        gene_log1p_cp10k=train_ds.gene_log1p_cp10k,
        gene_eval_mask=train_ds.gene_eval_mask,
        gene_abundance_eval_mask=train_ds.gene_abundance_eval_mask,
        pas_to_gene_idx=train_ds.pas_to_gene_idx,
        pas_relative_pos=train_ds.pas_relative_pos,
        pas_rank_pos=train_ds.pas_rank_pos,
        pas_site_class=train_ds.pas_site_class,
        total_umi_per_sample=train_ds.total_umi_per_sample,
        scaffold_graph=scaffold,
    )

    # 1. Exact zero gradient through compute_masked_simplex_with_concentration + DM NLL on partially masked site
    logits = torch.randn((2, n_pas), dtype=torch.float32, requires_grad=True)
    conc = torch.full((2, n_genes), 8.0, dtype=torch.float32)
    alpha, probs = compute_masked_simplex_with_concentration(
        logits, conc, train_ds.pas_to_gene_idx, partial_mask[:2], min_concentration=0.05
    )
    assert torch.all(alpha[:, 1] == 0.0)
    assert torch.all(probs[:, 1] == 0.0)
    # Exact E[Dir(alpha)] == probs
    alpha_sum = torch.zeros((2, n_genes), dtype=torch.float32).index_add_(1, train_ds.pas_to_gene_idx, alpha)
    assert torch.allclose(alpha / alpha_sum[:, train_ds.pas_to_gene_idx], probs, atol=1e-6)

    dm_loss = compute_masked_dirichlet_multinomial_nll(
        alpha, train_ds.pas_counts[:2], train_ds.pas_to_gene_idx, partial_mask[:2], n_genes=n_genes
    )
    dm_loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[:, 1] == 0.0)
    assert torch.all(logits.grad[:, 3:6] == 0.0)

    # 2. Verify UTRNNetV02SimplexModel head masking and exact Dirichlet mean
    batch = masked_ds.as_batch([0, 1])
    model = UTRNNetV02SimplexModel(
        hidden_channels=32, state_dim=int(batch.state_vectors.shape[1]), dropout=0.0, scaffold_graph=scaffold
    )
    out = model(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        pas_reliable_mask=batch.pas_reliable_mask,
        total_umi_per_sample=batch.total_umi_per_sample,
    )
    assert torch.all(out.pas_probs[:, 1] == 0.0)
    assert torch.all(out.pas_concentrations[:, 1] == 0.0)
    v2_sum = torch.zeros((2, n_genes), dtype=torch.float32).index_add_(
        1, batch.pas_to_gene_idx, out.pas_concentrations
    )
    assert torch.allclose(out.pas_concentrations / v2_sum[:, batch.pas_to_gene_idx], out.pas_probs, atol=1e-6)

    # 3. Verify Ridge & NonGraphMLP baselines also satisfy E[Dir(alpha)] == probs and mask unreliable sites
    ridge = RidgeRegressionBaseline(alpha=5.0).fit(masked_ds)
    rp, ra, _ = ridge.predict(masked_ds)
    assert torch.all(rp[:, 1] == 0.0) and torch.all(ra[:, 1] == 0.0)
    r_sum = torch.zeros((len(masked_ds), n_genes), dtype=torch.float32).index_add_(1, masked_ds.pas_to_gene_idx, ra)
    assert torch.allclose(ra / r_sum[:, masked_ds.pas_to_gene_idx], rp, atol=1e-6)

    mlp = NonGraphMLPBaseline(
        state_dim=int(batch.state_vectors.shape[1]),
        n_reg_total=int(batch.regulator_dosage.shape[1]),
        pas_in_dim=int(scaffold["pas"].x.shape[1]),
        gene_in_dim=int(scaffold["gene"].x.shape[1]),
        hidden_channels=32,
        dropout=0.0,
    )
    _, ma, mp, _ = mlp(scaffold, batch)
    assert torch.all(mp[:, 1] == 0.0) and torch.all(ma[:, 1] == 0.0)
    m_sum = torch.zeros((2, n_genes), dtype=torch.float32).index_add_(1, batch.pas_to_gene_idx, ma)
    assert torch.allclose(ma / m_sum[:, batch.pas_to_gene_idx], mp, atol=1e-6)


def test_spearman_tie_handling_and_complete_reliability_eval_support():
    """Verify tie-aware Spearman returns 0.0 on constant vectors and evaluator excludes partially reliable genes."""
    from scipy.stats import spearmanr

    assert _spearman_corr(np.array([1.0, 1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0, 4.0])) == 0.0
    assert _spearman_corr(np.array([5.0, 5.0, 5.0]), np.array([5.0, 5.0, 5.0])) == 0.0
    x_tied = np.array([1.0, 2.0, 2.0, 3.0, 4.0, 4.0])
    y_tied = np.array([10.0, 20.0, 20.0, 15.0, 30.0, 40.0])
    ref_rho = float(spearmanr(x_tied, y_tied).statistic)
    assert abs(_spearman_corr(x_tied, y_tied) - ref_rho) < 1e-12

    # Partial reliability on gene 0 -> excluded from valid_apa_gene; only gene 1 counted
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=2, n_train=4, n_val=2, n_test=2, include_tier_b_pal2017=False, seed=31)
    ds = datasets["test"]
    part_mask = ds.pas_reliable_mask.clone()
    part_mask[:, 1] = False  # Gene 0 partially unreliable; Gene 1 completely reliable
    ds_part = FactorizedMammaryDataset(
        sample_ids=ds.sample_ids,
        state_vectors=ds.state_vectors,
        regulator_dosage=ds.regulator_dosage,
        pas_counts=ds.pas_counts,
        pas_reliable_mask=part_mask,
        gene_counts=ds.gene_counts,
        gene_log1p_cp10k=ds.gene_log1p_cp10k,
        gene_eval_mask=ds.gene_eval_mask,
        gene_abundance_eval_mask=ds.gene_abundance_eval_mask,
        pas_to_gene_idx=ds.pas_to_gene_idx,
        pas_relative_pos=ds.pas_relative_pos,
        pas_rank_pos=ds.pas_rank_pos,
        pas_site_class=ds.pas_site_class,
        total_umi_per_sample=ds.total_umi_per_sample,
        scaffold_graph=scaffold,
    )
    zd = ZeroDeltaBaseline().fit(ds_part)
    p, a, m = zd.predict(ds_part)
    metrics = evaluate_v02_predictions("zero_delta", ds_part, pas_probs=p, pas_concentrations=a, log1p_mu_gene=m, min_gene_umi=1.0)
    assert metrics.n_reliable_pas_genes == len(ds_part)  # Only 1 completely reliable gene per sample


def test_depth_exposure_scaling_and_synthetic_scaffold_no_leakage():
    """Verify raw-count exposure scaling and that static scaffold gene.x[:, 0] is masked."""
    set_reproducible_seed(29)
    scaffold, datasets = build_synthetic_mammary_cohort(n_genes=4, n_train=6, n_val=2, n_test=2, seed=29)
    assert torch.all(scaffold["gene"].x[:, 0] == 0.0)
    assert torch.all(scaffold["gene"].x_missing_mask[:, 0])

    batch = datasets["train"].as_batch([0, 0])
    batch.total_umi_per_sample = torch.tensor([10_000.0, 100_000.0], dtype=torch.float32)

    model = UTRNNetV02SimplexModel(
        hidden_channels=32, state_dim=int(batch.state_vectors.shape[1]), dropout=0.0, scaffold_graph=scaffold
    )
    model.eval()
    with torch.no_grad():
        out = model(
            scaffold,
            batch.state_vectors,
            batch.regulator_dosage,
            batch.pas_to_gene_idx,
            batch.pas_relative_pos,
            batch.pas_rank_pos,
            batch.pas_site_class,
            pas_reliable_mask=batch.pas_reliable_mask,
            total_umi_per_sample=batch.total_umi_per_sample,
        )
    assert torch.allclose(out.log1p_mu_cp10k[0], out.log1p_mu_cp10k[1], atol=1e-5)
    assert torch.allclose(out.mu_gene[1], 10.0 * out.mu_gene[0], rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not BUNDLE_DIR.exists(), reason="utrnnet_v02_bundle not present on disk")
def test_bundle_scaffold_leakage_guards_unresolved_isoforms_and_empty_motifs(monkeypatch):
    """Verify bundle scaffold fixes: masked gene.x[:,0], gene_holdout leakage guard, unresolved isoforms, motif_heuristic, empty motifs."""
    scaffold, meta = build_mammary_scaffold_from_bundle(BUNDLE_DIR, max_genes=12, seed=42)
    assert torch.all(scaffold["gene"].x[:, 0] == 0.0)
    assert torch.all(scaffold["gene"].x_missing_mask[:, 0])
    assert torch.all(scaffold["utr_isoform"].is_unresolved_mask)
    assert torch.all(scaffold["utr_isoform"].ambiguity_code == AMBIGUITY_STATUS_TO_CODE["no_compatible_3utr_model"])
    assert torch.all(scaffold["utr_isoform"].x[:, 0:2] == 0.0)
    assert torch.all(scaffold["utr_isoform"].x_missing_mask[:, 0:2])
    assert torch.all(scaffold["utr_isoform"].x[:, 5] == 1.0)
    assert torch.all(scaffold["regulatory_region"].x[:, 2] == 0.0)
    assert torch.all(scaffold["regulatory_region"].x_missing_mask[:, 2])
    assert scaffold[("regulatory_region", "candidate_binding", "regulator")].evidence_tier_labels[0] == "motif_heuristic"
    assert torch.all(
        scaffold[("regulatory_region", "candidate_binding", "regulator")].edge_attr_missing_mask[:, [1, 3]]
    )
    assert torch.allclose(
        scaffold[("regulatory_region", "candidate_binding", "regulator")].edge_attr[:, 2],
        torch.tensor(EVIDENCE_TIER_FACTORS["motif_heuristic"]),
    )

    # External scaffold sanitization at load time
    dirty_scaffold = scaffold.clone()
    dirty_scaffold["gene"].x[:, 0] = 99.0
    dirty_scaffold["gene"].x_missing_mask[:, 0] = False
    ds_clean = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="train",
        split_strategy="replicate",
        scaffold_graph=dirty_scaffold,
        max_samples=8,
    )
    assert torch.all(ds_clean.scaffold_graph["gene"].x[:, 0] == 0.0)
    assert torch.all(ds_clean.scaffold_graph["gene"].x_missing_mask[:, 0])

    # Overlapping regulator/target abundance guard + gene_holdout regulator dosage zeroing
    # Include Elavl1 (ENSMUSG00000040028) + a few other genes
    elavl1_ens = "ENSMUSG00000040028"
    other_ens = [g for g in meta["gene_ensembl_ids"] if g != elavl1_ens][:4]
    ds_overlap = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="train",
        split_strategy="replicate",
        gene_ensembl_ids=[elavl1_ens] + other_ens,
        max_samples=8,
    )
    elavl1_local_idx = ds_overlap.metadata["gene_ensembl_ids"].index(elavl1_ens)
    assert not bool(ds_overlap.gene_abundance_eval_mask[:, elavl1_local_idx].any())
    assert bool(ds_overlap.gene_eval_mask[:, elavl1_local_idx].all())

    ds_gene_val = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_a",
        split="val",
        split_strategy="gene",
        scaffold_graph=scaffold,
        max_samples=8,
    )
    reg_obs = np.array(ds_gene_val.metadata["reg_observed_mask"], dtype=bool)
    if not bool(reg_obs.all()):
        assert torch.all(ds_gene_val.regulator_dosage[:, ~reg_obs] == 0.0)

    # Empty motif matches must preserve (2, 0) empty edge stores instead of fabricating index-0 edges
    import utrnnet.data.factorized_mammary as fm

    monkeypatch.setattr(fm, "_load_curated_motifs", lambda: {})
    monkeypatch.setattr(fm, "RBP_PRIOR_REGISTRY", {})
    empty_scaffold, _ = build_mammary_scaffold_from_bundle(BUNDLE_DIR, max_genes=4, seed=42)
    assert empty_scaffold[("regulatory_region", "candidate_binding", "regulator")].edge_index.shape == (2, 0)
    assert empty_scaffold[("regulator", "candidate_regulation", "gene")].edge_index.shape == (2, 0)
