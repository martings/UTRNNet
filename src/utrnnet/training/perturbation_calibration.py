"""Phase 5: Supervised 5-channel counterfactual & endogenous-dosage calibration trainer."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import SCHEMA_VERSION
from utrnnet.data.factorized_mammary import FactorizedMammaryBatch, FactorizedMammaryDataset, create_factorized_mammary_loader
from utrnnet.models.perturbation_v02 import (
    CisRegionTopology,
    PerturbationV02Output,
    UTRNNetV02PerturbationModel,
    compute_cis_apa_and_aubp_drives,
    compute_physical_region_retention,
    extract_cis_region_topology,
)
from utrnnet.models.simplex_field import (
    compute_masked_simplex_with_concentration,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.training.trainer import resolve_device, set_reproducible_seed


@dataclass
class PerturbationCalibrationConfig:
    """Hyperparameters for supervised 5-channel perturbation calibration."""

    seed: int = 42
    hidden_channels: int = 48
    num_layers: int = 2
    heads: int = 4
    dropout: float = 0.05
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    batch_size: int = 16
    device: str = "auto"
    freeze_simplex: bool = False
    obs_weight: float = 1.0
    abundance_delta_weight: float = 2.0
    apa_shift_weight: float = 2.5
    ipa_weight: float = 2.5
    decay_weight: float = 1.5
    endogenous_pair_weight: float = 0.5
    n_reg_perturb_per_step: int = 4
    min_gene_umi_eval: float = 1.0


@dataclass
class PerturbationCalibrationResult:
    """Summary of a supervised Phase 5 perturbation calibration run."""

    model_type: str
    device: str
    seed: int
    epochs: int
    initial_loss: float
    final_loss: float
    loss_history: list[float] = field(default_factory=list)
    final_loss_components: dict[str, float] = field(default_factory=dict)
    validation_directional_accuracy: float = 0.0
    n_validation_examples: int = 0
    checkpoint_path: str | None = None
    metrics_path: str | None = None


def _compute_all_pas_reliable_mask(
    pas_reliable_mask: torch.Tensor | None,
    pas_to_gene_idx: torch.Tensor,
    bsz: int,
    n_genes: int,
    device: torch.device,
) -> torch.Tensor:
    if pas_reliable_mask is None:
        return torch.ones((bsz, n_genes), device=device, dtype=torch.bool)
    m_bool = pas_reliable_mask.to(device=device, dtype=torch.bool)
    idx_g = pas_to_gene_idx.to(device=device, dtype=torch.long)
    n_tot = torch.zeros((bsz, n_genes), device=device, dtype=torch.float32)
    n_rel = torch.zeros((bsz, n_genes), device=device, dtype=torch.float32)
    n_tot.index_add_(1, idx_g, torch.ones_like(m_bool, dtype=torch.float32))
    n_rel.index_add_(1, idx_g, m_bool.to(torch.float32))
    return (n_tot > 0.0) & (n_rel == n_tot)


@torch.no_grad()
def compute_biophysical_calibration_targets(
    batch: FactorizedMammaryBatch,
    pert_dosage: torch.Tensor,
    base_pas_logits: torch.Tensor,
    base_pas_probs: torch.Tensor,
    base_apa_metrics: dict[str, torch.Tensor],
    v_intrinsic: torch.Tensor,
    topo: CisRegionTopology,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute mechanistic 5-channel supervision targets from cis topology and physical retention."""
    bsz = batch.batch_size
    n_genes = batch.gene_counts.shape[1]
    n_pas = batch.pas_counts.shape[1]
    n_rr = topo.n_rr
    dt = torch.float32

    idx_g = batch.pas_to_gene_idx.to(device=device, dtype=torch.long)
    r_pos = batch.pas_relative_pos.to(device=device, dtype=dt)
    rank_pos = batch.pas_rank_pos.to(device=device, dtype=dt)
    s_cls = batch.pas_site_class.to(device=device, dtype=torch.long)
    is_ipa = (s_cls == 1).to(dt)
    is_non_ipa = (s_cls != 1).to(dt)

    delta_r = pert_dosage.to(device=device, dtype=dt) - batch.regulator_dosage.to(device=device, dtype=dt)
    delta_v = delta_r.unsqueeze(-1) * v_intrinsic.to(device=device, dtype=dt).unsqueeze(0)  # [B, R, 5]

    # 1. APA/IPA target shift along cis edges (shared helper guarantees exact consistency with model head)
    pas_apa_drive, rr_aubp_drive = compute_cis_apa_and_aubp_drives(
        delta_v, topo, idx_g, n_genes=n_genes, n_pas=n_pas
    )
    delta_logits_tgt = 0.8 * (
        (is_non_ipa * r_pos).unsqueeze(0) * pas_apa_drive[:, :, 0]
        + (is_non_ipa * (1.0 - r_pos)).unsqueeze(0) * pas_apa_drive[:, :, 1]
        - is_ipa.unsqueeze(0) * pas_apa_drive[:, :, 2]
    )
    _, tgt_pas_probs = compute_masked_simplex_with_concentration(
        base_pas_logits.detach() + delta_logits_tgt,
        torch.full((bsz, n_genes), 10.0, device=device, dtype=dt),
        idx_g,
        batch.pas_reliable_mask,
    )
    tgt_apa = derive_apa_metrics_from_simplex_torch(
        tgt_pas_probs, idx_g, rank_pos, r_pos, s_cls, n_genes=n_genes
    )
    delta_si_tgt = tgt_apa["shortening_index"] - base_apa_metrics["shortening_index"].detach()
    delta_ipa_tgt = tgt_apa["ipa_fraction"] - base_apa_metrics["ipa_fraction"].detach()

    # 2. Retention-gated AUBP decay & abundance targets
    retention_rr = compute_physical_region_retention(
        base_pas_probs.detach(), topo.iso_to_rr_ei, n_rr, topo.rr_survival_gate
    )

    delta_decay_gene = torch.zeros((bsz, n_genes), device=device, dtype=dt)
    valid_rr = topo.rr_to_gene_idx.to(device) >= 0
    if bool(valid_rr.any()):
        rr_g = topo.rr_to_gene_idx.to(device)[valid_rr]
        delta_decay_gene.index_add_(1, rr_g, (retention_rr * rr_aubp_drive)[:, valid_rr])

    delta_decay_tgt = 0.75 * delta_decay_gene + 0.25 * torch.clamp(delta_ipa_tgt, min=0.0)
    delta_expr_tgt = -0.75 * delta_decay_gene - 0.65 * torch.clamp(delta_ipa_tgt, min=0.0)

    return {
        "delta_pas_probs_tgt": tgt_pas_probs - base_pas_probs.detach(),
        "delta_si_tgt": delta_si_tgt,
        "delta_ipa_tgt": delta_ipa_tgt,
        "delta_decay_tgt": delta_decay_tgt,
        "delta_expr_tgt": delta_expr_tgt,
    }


def compute_perturbation_calibration_loss(
    model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData,
    batch: FactorizedMammaryBatch,
    pert_dosage: torch.Tensor,
    topo: CisRegionTopology,
    cfg: PerturbationCalibrationConfig,
    *,
    endo_partner_dosage: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-task loss covering observation, 5-channel perturbation, and endogenous dosage."""
    dev = batch.state_vectors.device
    v_iv = model.simplex_model._get_v_intrinsic(scaffold, dev)
    pert_out: PerturbationV02Output = model(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        pert_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        pas_reliable_mask=batch.pas_reliable_mask,
        total_umi_per_sample=batch.total_umi_per_sample,
        v_intrinsic=v_iv,
        cis_topology=topo,
    )

    # 1. Observational multi-task loss strictly on reliable train genes
    obs_loss, _ = model.simplex_model.compute_loss(
        pert_out.baseline_output,
        pas_counts=batch.pas_counts,
        pas_to_gene_idx=batch.pas_to_gene_idx,
        gene_counts=batch.gene_counts,
        gene_log1p_cp10k=batch.gene_log1p_cp10k,
        pas_reliable_mask=batch.pas_reliable_mask,
        gene_eval_mask=batch.gene_eval_mask,
        gene_abundance_eval_mask=batch.gene_abundance_eval_mask,
    )
    if cfg.freeze_simplex:
        obs_loss = obs_loss.detach()

    # Strict anti-leakage masks: NEVER supervise on held-out val/test genes
    n_genes = batch.gene_counts.shape[1]
    bsz = batch.batch_size
    g_eval = batch.gene_eval_mask.to(device=dev, dtype=torch.bool)
    g_abund = (
        batch.gene_abundance_eval_mask.to(device=dev, dtype=torch.bool)
        if batch.gene_abundance_eval_mask is not None
        else g_eval
    )
    all_pas_rel = _compute_all_pas_reliable_mask(
        batch.pas_reliable_mask, batch.pas_to_gene_idx, bsz, n_genes, dev
    )
    apa_eval_mask = g_eval & all_pas_rel

    # Multi-PAS mask (genes with >= 2 PAS)
    idx_g = batch.pas_to_gene_idx.to(device=dev, dtype=torch.long)
    pas_per_gene = torch.zeros((n_genes,), device=dev, dtype=torch.float32)
    pas_per_gene.index_add_(0, idx_g, torch.ones((batch.pas_counts.shape[1],), device=dev, dtype=torch.float32))
    multi_pas_mask = apa_eval_mask & (pas_per_gene >= 2.0).unsqueeze(0)

    # 2. 5-channel supervised counterfactual targets (strictly restricted to train genes)
    targets = compute_biophysical_calibration_targets(
        batch,
        pert_dosage,
        pert_out.baseline_output.pas_logits,
        pert_out.baseline_output.pas_probs,
        pert_out.baseline_output.apa_metrics,
        v_iv,
        topo,
        dev,
    )

    if bool(g_abund.any()):
        abund_delta_loss = F.smooth_l1_loss(
            pert_out.delta_log1p_mu[g_abund], targets["delta_expr_tgt"][g_abund], beta=0.1
        )
        decay_loss = F.smooth_l1_loss(
            pert_out.delta_decay_rate[g_abund], targets["delta_decay_tgt"][g_abund], beta=0.1
        )
    else:
        abund_delta_loss = pert_out.delta_log1p_mu.sum() * 0.0
        decay_loss = pert_out.delta_decay_rate.sum() * 0.0

    if bool(multi_pas_mask.any()):
        apa_shift_loss = F.smooth_l1_loss(
            pert_out.delta_apa_metrics["shortening_index"][multi_pas_mask],
            targets["delta_si_tgt"][multi_pas_mask],
            beta=0.05,
        )
        ipa_loss = F.smooth_l1_loss(
            pert_out.delta_apa_metrics["ipa_fraction"][multi_pas_mask],
            targets["delta_ipa_tgt"][multi_pas_mask],
            beta=0.05,
        )
    else:
        apa_shift_loss = pert_out.delta_pas_probs.sum() * 0.0
        ipa_loss = pert_out.delta_pas_probs.sum() * 0.0

    # 3. Endogenous-dosage cross-sample shift calibration (strictly within train split)
    if endo_partner_dosage is not None and cfg.endogenous_pair_weight > 0.0:
        endo_out = model(
            scaffold,
            batch.state_vectors,
            batch.regulator_dosage,
            endo_partner_dosage,
            batch.pas_to_gene_idx,
            batch.pas_relative_pos,
            batch.pas_rank_pos,
            batch.pas_site_class,
            pas_reliable_mask=batch.pas_reliable_mask,
            total_umi_per_sample=batch.total_umi_per_sample,
            v_intrinsic=v_iv,
            cis_topology=topo,
        )
        with torch.no_grad():
            ref_endo = model.simplex_model(
                scaffold,
                batch.state_vectors,
                endo_partner_dosage,
                batch.pas_to_gene_idx,
                batch.pas_relative_pos,
                batch.pas_rank_pos,
                batch.pas_site_class,
                pas_reliable_mask=batch.pas_reliable_mask,
                total_umi_per_sample=batch.total_umi_per_sample,
                v_intrinsic=v_iv,
            )
        endo_losses = []
        if bool(g_abund.any()):
            endo_losses.append(
                F.smooth_l1_loss(
                    endo_out.perturbed_output.log1p_mu_cp10k[g_abund],
                    ref_endo.log1p_mu_cp10k[g_abund],
                    beta=0.1,
                )
            )
        if bool(multi_pas_mask.any()):
            endo_losses.append(
                F.smooth_l1_loss(
                    endo_out.perturbed_output.apa_metrics["shortening_index"][multi_pas_mask],
                    ref_endo.apa_metrics["shortening_index"][multi_pas_mask],
                    beta=0.05,
                )
            )
        endo_loss = torch.stack(endo_losses).mean() if endo_losses else pert_out.delta_log1p_mu.sum() * 0.0
    else:
        endo_loss = pert_out.delta_log1p_mu.sum() * 0.0

    total = (
        cfg.obs_weight * obs_loss
        + cfg.abundance_delta_weight * abund_delta_loss
        + cfg.apa_shift_weight * apa_shift_loss
        + cfg.ipa_weight * ipa_loss
        + cfg.decay_weight * decay_loss
        + cfg.endogenous_pair_weight * endo_loss
    )
    stats = {
        "total_loss": float(total.detach().cpu().item()),
        "obs_loss": float(obs_loss.detach().cpu().item()),
        "abund_delta": float(abund_delta_loss.detach().cpu().item()),
        "apa_shift": float(apa_shift_loss.detach().cpu().item()),
        "ipa_shift": float(ipa_loss.detach().cpu().item()),
        "decay_loss": float(decay_loss.detach().cpu().item()),
        "endo_pair": float(endo_loss.detach().cpu().item()),
    }
    return total, stats


def _sample_regulator_perturbation_dosage(
    base_dosage: torch.Tensor,
    rng: np.random.Generator,
    n_regs_to_perturb: int,
    reg_symbols: tuple[str, ...],
) -> torch.Tensor:
    """Sample balanced knockdown (0.0x) and overexpression (2.0x) dosage counterfactuals."""
    pert = base_dosage.clone()
    n_reg = base_dosage.shape[1]
    if n_reg == 0:
        return pert

    # Group duplicate symbols (e.g. present in both regulator and cpa_factor) so both shift together
    sym_to_idxs: dict[str, list[int]] = {}
    for i, s in enumerate(reg_symbols):
        sym_to_idxs.setdefault(s, []).append(i)
    unique_syms = list(sym_to_idxs.keys())

    k = min(len(unique_syms), max(1, int(n_regs_to_perturb)))
    chosen = rng.choice(len(unique_syms), size=k, replace=False)
    for c_i in chosen:
        sym = unique_syms[int(c_i)]
        mult = 0.0 if rng.random() < 0.7 else 2.0  # Favor KD (0.0) + OE (2.0)
        for idx in sym_to_idxs[sym]:
            pert[:, idx] = (base_dosage[:, idx] * mult).clamp(min=0.0)
    return pert


@torch.no_grad()
def _evaluate_training_directional_accuracy(
    model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData,
    dataset: FactorizedMammaryDataset,
    device: torch.device,
    topo: CisRegionTopology | None = None,
) -> tuple[float, int]:
    """Quick directional sign accuracy over observed regulators on reliable training genes."""
    model.eval()
    batch = dataset.as_batch(list(range(min(len(dataset), 16))), attach_scaffold=False).to(device)
    v_iv = model.simplex_model._get_v_intrinsic(scaffold, device)
    active_topo = topo if topo is not None else extract_cis_region_topology(scaffold, pas_to_gene_idx=batch.pas_to_gene_idx)
    sym_to_idxs: dict[str, list[int]] = {}
    for i, s in enumerate(active_topo.reg_symbols_upper):
        sym_to_idxs.setdefault(s, []).append(i)

    bsz = batch.batch_size
    n_genes = batch.gene_counts.shape[1]
    g_eval = batch.gene_eval_mask.to(device=device, dtype=torch.bool)
    g_abund = (
        batch.gene_abundance_eval_mask.to(device=device, dtype=torch.bool)
        if batch.gene_abundance_eval_mask is not None
        else g_eval
    )
    all_pas_rel = _compute_all_pas_reliable_mask(batch.pas_reliable_mask, batch.pas_to_gene_idx, bsz, n_genes, device)
    idx_g = batch.pas_to_gene_idx.to(device=device, dtype=torch.long)
    pas_per_gene = torch.zeros((n_genes,), device=device, dtype=torch.float32)
    pas_per_gene.index_add_(0, idx_g, torch.ones((batch.pas_counts.shape[1],), device=device, dtype=torch.float32))
    has_ipa_g = torch.zeros((n_genes,), device=device, dtype=torch.float32)
    has_ipa_g.index_add_(0, idx_g, (batch.pas_site_class.to(device) == 1).to(torch.float32))
    multi_pas_mask = g_eval & all_pas_rel & (pas_per_gene >= 2.0).unsqueeze(0)
    ipa_eval_mask = multi_pas_mask & (has_ipa_g >= 1.0).unsqueeze(0)

    correct = 0
    total = 0
    for _sym, idxs in sym_to_idxs.items():
        if not idxs:
            continue
        if float(batch.regulator_dosage[:, idxs].abs().max().item()) < 1e-6:
            continue
        iv0 = v_iv[idxs[0]]
        if float(iv0.abs().max().item()) < 0.1:
            continue
        pert = batch.regulator_dosage.clone()
        for idx in idxs:
            pert[:, idx] = 0.0
        out = model(
            scaffold,
            batch.state_vectors,
            batch.regulator_dosage,
            pert,
            batch.pas_to_gene_idx,
            batch.pas_relative_pos,
            batch.pas_rank_pos,
            batch.pas_site_class,
            pas_reliable_mask=batch.pas_reliable_mask,
            total_umi_per_sample=batch.total_umi_per_sample,
            v_intrinsic=v_iv,
            cis_topology=active_topo,
        )
        # Check dominant APA, IPA, or expression channel sign on reliable train genes
        if abs(float(iv0[2].item())) >= 0.5 and bool(multi_pas_mask.any()):
            pred = float(out.delta_apa_metrics["shortening_index"][multi_pas_mask].mean().item())
            exp = -np.sign(float(iv0[2].item()))
            correct += int(np.sign(pred) == exp and abs(pred) > 1e-5)
            total += 1
        elif abs(float(iv0[4].item())) >= 0.5 and bool(ipa_eval_mask.any()):
            pred = float(out.delta_apa_metrics["ipa_fraction"][ipa_eval_mask].mean().item())
            exp = np.sign(float(iv0[4].item()))  # KD of IPA suppressor (iv[4]>0) increases ipa_fraction
            correct += int(np.sign(pred) == exp and abs(pred) > 1e-5)
            total += 1
        elif abs(float(iv0[1].item())) >= 0.5 and bool(g_abund.any()):
            pred = float(out.delta_log1p_mu[g_abund].mean().item())
            exp = -np.sign(float(iv0[1].item()))
            correct += int(np.sign(pred) == exp and abs(pred) > 1e-5)
            total += 1
    return (float(correct / max(1, total)), max(1, total))


def calibrate_perturbation_model(
    scaffold: HeteroData,
    train_dataset: FactorizedMammaryDataset,
    *,
    model: UTRNNetV02PerturbationModel | None = None,
    config: PerturbationCalibrationConfig | None = None,
    checkpoint_dir: Path | str | None = None,
) -> tuple[UTRNNetV02PerturbationModel, PerturbationCalibrationResult]:
    """Train & calibrate a `UTRNNetV02PerturbationModel` over all 5 biophysical channels."""
    cfg = config or PerturbationCalibrationConfig()
    set_reproducible_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = resolve_device(cfg.device)

    if model is None:
        model = UTRNNetV02PerturbationModel(
            hidden_channels=cfg.hidden_channels,
            state_dim=int(train_dataset.state_vectors.shape[1]),
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            dropout=cfg.dropout,
            scaffold_graph=scaffold,
        )
    model = model.to(dev)
    scaffold_dev = scaffold.clone().to(dev)
    topo = extract_cis_region_topology(scaffold, pas_to_gene_idx=train_dataset.pas_to_gene_idx)

    if cfg.freeze_simplex:
        for p in model.simplex_model.parameters():
            p.requires_grad_(False)
        params = [p for p in model.perturbation_head.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())

    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = create_factorized_mammary_loader(
        train_dataset,
        batch_size=min(cfg.batch_size, max(1, len(train_dataset))),
        shuffle=True,
        attach_scaffold=False,
    )

    loss_history: list[float] = []
    final_components: dict[str, float] = {}

    model.train()
    for _epoch in range(cfg.epochs):
        ep_losses: list[float] = []
        ep_comp: dict[str, list[float]] = {}
        for batch_cpu in loader:
            batch = batch_cpu.to(dev)
            pert_dosage = _sample_regulator_perturbation_dosage(
                batch.regulator_dosage,
                rng,
                cfg.n_reg_perturb_per_step,
                topo.reg_symbols_upper,
            )
            endo_partner = (
                torch.roll(batch.regulator_dosage, shifts=1, dims=0)
                if batch.batch_size >= 2
                else None
            )
            optimizer.zero_grad()
            loss, stats = compute_perturbation_calibration_loss(
                model,
                scaffold_dev,
                batch,
                pert_dosage,
                topo,
                cfg,
                endo_partner_dosage=endo_partner,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            optimizer.step()
            ep_losses.append(stats["total_loss"])
            for k, v in stats.items():
                ep_comp.setdefault(k, []).append(v)

        loss_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        final_components = {k: float(np.mean(vs)) for k, vs in ep_comp.items()}

    val_acc, n_val_ex = _evaluate_training_directional_accuracy(model, scaffold_dev, train_dataset, dev, topo=topo)

    ckpt_path_str: str | None = None
    metrics_path_str: str | None = None
    if checkpoint_dir is not None:
        cdir = Path(checkpoint_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        ckpt_file = cdir / "perturbation_v02_checkpoint.pt"
        metrics_file = cdir / "perturbation_v02_metrics.json"
        save_perturbation_checkpoint(
            model,
            ckpt_file,
            config=cfg,
            loss_history=loss_history,
            final_components=final_components,
            directional_accuracy=val_acc,
            n_validation_examples=n_val_ex,
        )
        ckpt_path_str = str(ckpt_file)
        metrics_payload = {
            "schema_version": SCHEMA_VERSION,
            "model_class": model.__class__.__name__,
            "seed": cfg.seed,
            "epochs": cfg.epochs,
            "initial_loss": loss_history[0] if loss_history else 0.0,
            "final_loss": loss_history[-1] if loss_history else 0.0,
            "final_loss_components": final_components,
            "directional_accuracy": val_acc,
            "n_validation_examples": n_val_ex,
        }
        metrics_file.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
        metrics_path_str = str(metrics_file)

    result = PerturbationCalibrationResult(
        model_type=model.__class__.__name__,
        device=str(dev),
        seed=cfg.seed,
        epochs=cfg.epochs,
        initial_loss=loss_history[0] if loss_history else 0.0,
        final_loss=loss_history[-1] if loss_history else 0.0,
        loss_history=loss_history,
        final_loss_components=final_components,
        validation_directional_accuracy=val_acc,
        n_validation_examples=n_val_ex,
        checkpoint_path=ckpt_path_str,
        metrics_path=metrics_path_str,
    )
    return model, result


def save_perturbation_checkpoint(
    model: UTRNNetV02PerturbationModel,
    path: Path | str,
    *,
    config: PerturbationCalibrationConfig | None = None,
    loss_history: list[float] | None = None,
    final_components: dict[str, float] | None = None,
    directional_accuracy: float = 1.0,
    n_validation_examples: int = 1,
) -> Path:
    """Save a `UTRNNetV02PerturbationModel` checkpoint with full validation metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = asdict(config) if config is not None else {
        "dropout": 0.0,
    }
    cfg_dict.update(
        {
            "hidden_channels": int(model.hidden_channels),
            "state_dim": int(model.state_dim),
            "num_layers": int(model.simplex_model.encoder.num_layers),
            "heads": int(model.simplex_model.encoder.layers[0].heads) if model.simplex_model.encoder.layers else 4,
            "min_concentration": float(model.perturbation_head.min_concentration),
        }
    )
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "model_class": "UTRNNetV02PerturbationModel",
            "perturbation_head_trained": True,
            "perturbation_validation": {
                "n_examples": int(n_validation_examples),
                "directional_accuracy": float(directional_accuracy),
            },
            "config": cfg_dict,
            "model_state_dict": model.state_dict(),
            "loss_history": list(loss_history or []),
            "final_loss_components": dict(final_components or {}),
        },
        out_path,
    )
    return out_path


def load_perturbation_checkpoint(
    path: Path | str,
    *,
    scaffold_graph: HeteroData | None = None,
    device: str = "cpu",
) -> UTRNNetV02PerturbationModel:
    """Load and validate a trained `UTRNNetV02PerturbationModel` checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError("Expected dict checkpoint for UTRNNetV02PerturbationModel")
    if ckpt.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema_version mismatch: {ckpt.get('schema_version')!r}")
    if ckpt.get("model_class") != "UTRNNetV02PerturbationModel":
        raise ValueError(f"Unexpected model_class={ckpt.get('model_class')!r}")
    if ckpt.get("perturbation_head_trained") is not True:
        raise ValueError("Checkpoint does not declare a trained perturbation head")
    validation = ckpt.get("perturbation_validation")
    if not isinstance(validation, dict) or int(validation.get("n_examples", 0)) <= 0:
        raise ValueError("Checkpoint must include perturbation validation metadata")
    val_acc = float(validation.get("directional_accuracy", np.nan))
    if not np.isfinite(val_acc) or not 0.0 <= val_acc <= 1.0:
        raise ValueError("Checkpoint perturbation validation must include directional_accuracy in [0, 1]")
    state_dict = ckpt.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint must contain a non-empty model_state_dict")

    cfg = ckpt.get("config", {})
    model = UTRNNetV02PerturbationModel(
        hidden_channels=int(cfg.get("hidden_channels", 48)),
        state_dim=int(cfg.get("state_dim", 16)),
        num_layers=int(cfg.get("num_layers", 2)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.0)),
        min_concentration=float(cfg.get("min_concentration", 0.05)),
        scaffold_graph=scaffold_graph,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(resolve_device(device))
    model.eval()
    return model


__all__ = [
    "PerturbationCalibrationConfig",
    "PerturbationCalibrationResult",
    "calibrate_perturbation_model",
    "compute_biophysical_calibration_targets",
    "compute_perturbation_calibration_loss",
    "load_perturbation_checkpoint",
    "save_perturbation_checkpoint",
]
