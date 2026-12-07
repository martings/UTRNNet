"""Phase 3 tests: factorized FiLM GNN, Multi-PAS simplex head, Dirichlet-Multinomial masking, UTR-decay coupling, and 5-baseline benchmark."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from utrnnet.contracts.apa_metrics import derive_apa_metrics_from_simplex
from utrnnet.data import (
    FactorizedMammaryDataset,
    build_synthetic_mammary_cohort,
    create_factorized_mammary_loader,
)
from utrnnet.evaluation import (
    V02BenchmarkConfig,
    run_v02_simplex_benchmark,
)
from utrnnet.models import (
    UTRNNetV02SimplexModel,
    compute_masked_dirichlet_multinomial_nll,
    compute_masked_simplex_jsd,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.training import set_reproducible_seed

BUNDLE_DIR = Path("/scratch/users/megas/scPolASeq_downstream/mammary_gland/utrnnet_v02_bundle")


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
        mu_nc_dist, _, _, _, _, surv_dist, *_ = model_nocoup.abundance_head(
            z_dict["gene"], z_dict["pas"], probs_distal, batch.state_vectors, r_high_zfp36, v_iv,
            batch.pas_to_gene_idx, batch.pas_relative_pos, batch.pas_site_class, cis_ei, cis_ew
        )
        mu_nc_prox, _, _, _, _, surv_prox, *_ = model_nocoup.abundance_head(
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
    mlp = report.metrics_by_model["non_graph_mlp"]
    rand_c = report.metrics_by_model["random_edge_control"]

    for m in report.metrics_by_model.values():
        assert np.isfinite(m.jsd) and 0.0 <= m.jsd <= 1.0
        assert np.isfinite(m.log1p_mu_mse)
        assert np.isfinite(m.log1p_mu_isoform_mse)
        assert np.isfinite(m.dirichlet_nll)
        assert np.isfinite(m.dirichlet_calibration_error)

    # Full model strictly outperforms ZeroDelta, NonGraphMLP, Ridge, and RandomEdgeControl on key v0.2 targets
    assert full.jsd < zd.jsd
    assert full.jsd < mlp.jsd
    assert full.jsd < rand_c.jsd
    assert full.si_pearson > zd.si_pearson
    assert full.ipa_pearson > rand_c.ipa_pearson
    assert full.ipa_pearson > mlp.ipa_pearson
    assert full.log1p_mu_mse < zd.log1p_mu_mse
    assert full.log1p_mu_mse < mlp.log1p_mu_mse
    assert full.log1p_mu_isoform_mse < zd.log1p_mu_isoform_mse
    assert full.log1p_mu_isoform_mse < mlp.log1p_mu_isoform_mse
    assert full.log1p_mu_isoform_mse < rand_c.log1p_mu_isoform_mse
    assert full.dirichlet_nll < zd.dirichlet_nll
    assert full.dirichlet_nll < ridge.dirichlet_nll
    assert full.dirichlet_nll < mlp.dirichlet_nll
    assert full.dirichlet_nll < rand_c.dirichlet_nll
    assert full.dirichlet_calibration_error < zd.dirichlet_calibration_error
    assert full.dirichlet_calibration_error < ridge.dirichlet_calibration_error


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
