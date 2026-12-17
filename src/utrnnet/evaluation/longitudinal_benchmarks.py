"""Phase 4 longitudinal vector field benchmark suite (4-baseline comparison, OT Sinkhorn, CR2 calibration, IFIBYNE transitions)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.data.factorized_mammary import N_EPOCHS, STATE_DIM, FactorizedMammaryBatch
from utrnnet.evaluation.v02_baselines import NonGraphMLPBaseline, _pearson_corr, _spearman_corr
from utrnnet.models.longitudinal_field import (
    CR2_FATE_SLICE,
    EPOCH_ONEHOT_SLICE,
    EpochTransportCoupling,
    IntegratorType,
    LongitudinalPushforwardDataset,
    LongitudinalTransitionBatch,
    MammaryLongitudinalVectorField,
    assert_no_cell_level_pairing,
    compute_sinkhorn_w2_distance,
)
from utrnnet.models.simplex_field import (
    compute_masked_simplex_with_concentration,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.training.trainer import resolve_device, set_reproducible_seed

CANONICAL_IFIBYNE_LANDMARKS: tuple[str, ...] = (
    "Zfp36",
    "Csn2",
    "Wap",
    "Lalba",
    "Lif",
    "Stat3",
    "Lifr",
    "Itgb1",
    "Elavl1",
    "Snrnp70",
    "Stat5a",
    "Il6st",
    "Trp63",
    "Runx1",
    "Gfra1",
)


@dataclass(frozen=True)
class LongitudinalEvalMetrics:
    """Distributional OT, APA trajectory shift, CR2 fate calibration, and IFIBYNE metrics."""

    model_name: str
    n_transitions: int
    n_source_samples: int
    n_valid_delta_apa: int
    sinkhorn_w2_distance: float
    barycentric_cosine_sim: float
    permuted_cosine_sim: float
    cosine_z_score: float
    cosine_p_value: float
    delta_si_pearson: float
    delta_si_spearman: float
    delta_si_mae: float
    delta_m_genomic_pearson: float
    delta_m_genomic_spearman: float
    delta_ipa_pearson: float
    delta_ipa_spearman: float
    delta_ipa_mae: float
    delta_log1p_mu_pearson: float
    delta_log1p_mu_spearman: float
    delta_log1p_mu_mse: float
    cr2_fate_brier: float
    cr2_fate_ece: float
    ifibyne_transitions: dict[str, dict[str, float]] = field(default_factory=dict)
    epoch_ipa_trajectory: dict[str, dict[str, float]] = field(default_factory=dict)
    n_cellrank2_kernel_targets: int = 0
    cellrank2_kernel_brier: float | None = None


@dataclass
class LongitudinalBenchmarkConfig:
    """Shared training & evaluation hyperparameters for longitudinal vector field benchmarks."""

    seed: int = 42
    hidden_channels: int = 48
    num_layers: int = 2
    heads: int = 4
    dropout: float = 0.05
    integrator: IntegratorType = "rk2"
    n_substeps: int = 2
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    ridge_alpha: float = 10.0
    min_gene_umi_eval: float = 5.0
    n_permutations: int = 200
    device: str = "auto"
    allow_cell_level_pairing: bool = False
    cellrank2_kernel_weight: float = 5.0

    def __post_init__(self) -> None:
        assert_no_cell_level_pairing(self.allow_cell_level_pairing, context="LongitudinalBenchmarkConfig")
        if not np.isfinite(self.cellrank2_kernel_weight) or self.cellrank2_kernel_weight < 0:
            raise ValueError("cellrank2_kernel_weight must be finite and non-negative.")


@dataclass
class LongitudinalBenchmarkReport:
    """Full 4-model longitudinal benchmark report under identical OT pushforward splits."""

    seed: int
    device: str
    split_name: str
    allow_cell_level_pairing: bool
    train_steps: list[str]
    eval_steps: list[str]
    metrics_by_model: dict[str, LongitudinalEvalMetrics]
    training_losses: dict[str, list[float]] = field(default_factory=dict)
    held_out_epochs: list[int] = field(default_factory=list)
    closed_loop_by_model: dict[str, dict[str, list[dict[str, float | int | None]]]] = field(default_factory=dict)
    n_cellrank2_training_targets: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "device": self.device,
            "split_name": self.split_name,
            "allow_cell_level_pairing": self.allow_cell_level_pairing,
            "train_steps": self.train_steps,
            "eval_steps": self.eval_steps,
            "metrics_by_model": {k: asdict(v) for k, v in self.metrics_by_model.items()},
            "training_losses": self.training_losses,
            "held_out_epochs": self.held_out_epochs,
            "closed_loop_by_model": self.closed_loop_by_model,
            "n_cellrank2_training_targets": self.n_cellrank2_training_targets,
        }


@dataclass
class LongitudinalPredictionPacket:
    """Unified prediction container returned by all 4 longitudinal models/baselines."""

    pred_next_state: torch.Tensor
    pred_next_reg: torch.Tensor
    pred_next_cr_fates: torch.Tensor
    src_pas_probs: torch.Tensor
    next_pas_probs: torch.Tensor
    src_log1p_mu: torch.Tensor
    next_log1p_mu: torch.Tensor
    src_apa_metrics: dict[str, torch.Tensor]
    next_apa_metrics: dict[str, torch.Tensor]


def _compute_multiclass_ece(pred_probs: np.ndarray, target_probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error comparing predicted top-fate confidence to OT-pushed soft fate probability."""
    if pred_probs.shape[0] == 0:
        return 0.0
    top_idx = np.argmax(pred_probs, axis=-1)
    confs = pred_probs[np.arange(pred_probs.shape[0]), top_idx]
    accs = target_probs[np.arange(target_probs.shape[0]), top_idx]
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = float(len(confs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n_tot) * abs(float(confs[mask].mean()) - float(accs[mask].mean()))
    return float(ece)


def _cosine_sim_rows(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape[0] == 0:
        return 0.0
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = na * nb
    valid = denom > 1e-6
    if not np.any(valid):
        return 0.0
    sims = np.sum(a[valid] * b[valid], axis=-1) / denom[valid]
    return float(np.mean(sims))


class ZeroVelocityBaseline:
    """Baseline 1: Zero dynamical velocity (delta_state=0, delta_reg=0, delta_APA=0, delta_expr=0)."""

    def __init__(self) -> None:
        self.mean_pas_probs: torch.Tensor | None = None
        self.mean_log1p_mu: torch.Tensor | None = None

    def fit(self, train_ds: LongitudinalPushforwardDataset) -> "ZeroVelocityBaseline":
        assert_no_cell_level_pairing(train_ds.allow_cell_level_pairing, context="ZeroVelocityBaseline.fit")
        ds = train_ds.dataset
        # Restrict static mean strictly to metacells participating in training transitions
        idx_t = train_ds.endpoint_indices
        if not idx_t.numel():
            raise ValueError("train_ds contains zero transitions to fit.")

        y_pas = ds.pas_counts[idx_t].cpu().to(torch.float32)
        m_pas = ds.pas_reliable_mask[idx_t].cpu().to(torch.bool)
        g_mask = ds.gene_eval_mask[idx_t].cpu().to(torch.bool)
        g_abund = ds.gene_abundance_eval_mask[idx_t].cpu().to(torch.bool)
        idx_g = ds.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = ds.gene_log1p_cp10k.shape[1]

        n_tot_g = torch.zeros((len(idx_t), n_genes), dtype=torch.float32)
        n_rel_g = torch.zeros((len(idx_t), n_genes), dtype=torch.float32)
        n_tot_g.index_add_(1, idx_g, torch.ones_like(y_pas))
        n_rel_g.index_add_(1, idx_g, m_pas.to(torch.float32))
        all_pas_reliable = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)

        active = m_pas & all_pas_reliable[:, idx_g] & g_mask[:, idx_g]
        y_sum = torch.where(active, y_pas.clamp(min=0.0), torch.zeros_like(y_pas)).sum(dim=0)
        g_sum = torch.zeros((n_genes,), dtype=torch.float32)
        g_sum.index_add_(0, idx_g, y_sum)
        k_per_gene = torch.zeros((n_genes,), dtype=torch.float32)
        k_per_gene.index_add_(0, idx_g, torch.ones_like(y_sum))
        unif = 1.0 / k_per_gene[idx_g].clamp(min=1.0)
        self.mean_pas_probs = torch.where(g_sum[idx_g] > 0.0, y_sum / g_sum[idx_g].clamp(min=1.0), unif)

        g_cnt = g_abund.to(torch.float32).sum(dim=0)
        g_expr = (ds.gene_log1p_cp10k[idx_t].cpu() * g_abund.to(torch.float32)).sum(dim=0)
        global_m = float(g_expr.sum() / g_cnt.sum().clamp(min=1.0))
        self.mean_log1p_mu = torch.where(g_cnt > 0.0, g_expr / g_cnt.clamp(min=1.0), torch.full((n_genes,), global_m))
        return self

    @torch.no_grad()
    def predict_transition(
        self,
        scaffold: HeteroData,
        t_batch: LongitudinalTransitionBatch,
    ) -> LongitudinalPredictionPacket:
        assert_no_cell_level_pairing(t_batch.allow_cell_level_pairing, context="ZeroVelocityBaseline.predict")
        if self.mean_pas_probs is None or self.mean_log1p_mu is None:
            raise RuntimeError("ZeroVelocityBaseline must be fit before calling predict_transition().")

        src_b = t_batch.src_batch
        dev = src_b.state_vectors.device
        bsz = src_b.batch_size
        n_genes = self.mean_log1p_mu.numel()

        next_s = src_b.state_vectors.clone()
        tgt_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=next_s.dtype)
        tgt_oh[:, int(t_batch.target_epoch_idx)] = 1.0
        next_s[:, EPOCH_ONEHOT_SLICE] = tgt_oh

        next_r = src_b.regulator_dosage.clone()
        next_cr = next_s[:, CR2_FATE_SLICE].clone()

        probs = self.mean_pas_probs.to(dev).unsqueeze(0).expand(bsz, -1).clone()
        mu = self.mean_log1p_mu.to(dev).unsqueeze(0).expand(bsz, -1).clone()
        apa = derive_apa_metrics_from_simplex_torch(
            probs, src_b.pas_to_gene_idx.to(dev), src_b.pas_rank_pos.to(dev), src_b.pas_relative_pos.to(dev), src_b.pas_site_class.to(dev), n_genes=n_genes
        )
        return LongitudinalPredictionPacket(
            pred_next_state=next_s,
            pred_next_reg=next_r,
            pred_next_cr_fates=next_cr,
            src_pas_probs=probs,
            next_pas_probs=probs,
            src_log1p_mu=mu,
            next_log1p_mu=mu,
            src_apa_metrics=apa,
            next_apa_metrics=apa,
        )


class LinearDriftBaseline:
    """Baseline 2: L2-regularized linear drift model supervised by Waddington-OT barycentric targets."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.x_mean: torch.Tensor | None = None
        self.x_std: torch.Tensor | None = None
        self.w_state: torch.Tensor | None = None
        self.w_reg: torch.Tensor | None = None
        self.w_pas_src: torch.Tensor | None = None
        self.w_pas_delta: torch.Tensor | None = None
        self.w_mu_src: torch.Tensor | None = None
        self.w_mu_delta: torch.Tensor | None = None

    @staticmethod
    def _build_features(
        state_vectors: torch.Tensor,
        reg_dosage: torch.Tensor,
        tgt_epoch_idx: int,
    ) -> torch.Tensor:
        bsz = state_vectors.shape[0]
        src_ep = torch.argmax(state_vectors[:, EPOCH_ONEHOT_SLICE].cpu(), dim=-1).to(torch.float32)
        denom = float(max(N_EPOCHS - 1, 1))
        src_norm = (src_ep / denom).unsqueeze(-1)
        tgt_norm = torch.full((bsz, 1), float(np.clip(tgt_epoch_idx, 0, N_EPOCHS - 1)) / denom, dtype=torch.float32)
        dt_norm = tgt_norm - src_norm
        return torch.cat(
            [state_vectors[:, :7].cpu(), reg_dosage.cpu(), src_norm, tgt_norm, dt_norm],
            dim=-1,
        ).to(torch.float32)

    def _solve_ridge(self, x_aug: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = x_aug.shape[1]
        reg = torch.eye(d, dtype=torch.float32) * self.alpha
        reg[-1, -1] = 0.0
        return torch.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y)

    def fit(self, train_ds: LongitudinalPushforwardDataset, *, min_gene_umi: float = 1.0) -> "LinearDriftBaseline":
        assert_no_cell_level_pairing(train_ds.allow_cell_level_pairing, context="LinearDriftBaseline.fit")
        batches = train_ds.iter_transitions(shuffle=False, attach_scaffold=False)
        if not batches:
            raise ValueError("LinearDriftBaseline requires at least one training transition.")

        feats, d_states, d_regs = [], [], []
        src_logits_list, d_logits_list = [], []
        src_mu_list, d_mu_list, abund_mask_list = [], [], []
        idx_g = train_ds.dataset.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = train_ds.dataset.gene_log1p_cp10k.shape[1]
        n_pas = len(idx_g)
        k_per_gene = torch.zeros((n_genes,), dtype=torch.float32)
        k_per_gene.index_add_(0, idx_g, torch.ones(n_pas, dtype=torch.float32))

        for tb in batches:
            tgt = tb.compute_pushforward_targets(min_gene_umi=min_gene_umi)
            feats.append(self._build_features(tb.src_batch.state_vectors, tb.src_batch.regulator_dosage, tb.target_epoch_idx))
            d_states.append((tgt["state_push"][:, :7] - tb.src_batch.state_vectors[:, :7].cpu()).to(torch.float32))
            d_regs.append(tgt["delta_reg_push"].cpu().to(torch.float32))

            # Source empirical smoothed logits
            y_src = torch.where(tb.src_batch.pas_reliable_mask.cpu(), tb.src_batch.pas_counts.cpu().clamp(min=0.0), torch.zeros_like(tb.src_batch.pas_counts.cpu()))
            Yg = torch.zeros((tb.src_batch.batch_size, n_genes), dtype=torch.float32)
            Yg.index_add_(1, idx_g, y_src)
            p_src = (y_src + 0.5) / (Yg[:, idx_g] + 0.5 * k_per_gene[idx_g]).clamp(min=1.0)
            l_src = torch.log(p_src.clamp(min=1e-4))
            l_src = l_src - l_src.mean(dim=1, keepdim=True)
            l_next = torch.log(tgt["pas_probs_push"].cpu().clamp(min=1e-4))
            l_next = l_next - l_next.mean(dim=1, keepdim=True)

            src_logits_list.append(l_src)
            d_logits_list.append(l_next - l_src)
            src_mu_list.append(tb.src_batch.gene_log1p_cp10k.cpu().to(torch.float32))
            d_mu_list.append(tgt["delta_log1p_mu_push"].cpu().to(torch.float32))
            abund_mask_list.append(tgt["valid_gene_mask"].cpu())

        x = torch.cat(feats, dim=0)
        self.x_mean = x.mean(dim=0, keepdim=True)
        self.x_std = x.std(dim=0, keepdim=True).clamp(min=1e-4)
        x_norm = (x - self.x_mean) / self.x_std
        x_aug = torch.cat([x_norm, torch.ones((x_norm.shape[0], 1), dtype=torch.float32)], dim=-1)

        self.w_state = self._solve_ridge(x_aug, torch.cat(d_states, dim=0))
        self.w_reg = self._solve_ridge(x_aug, torch.cat(d_regs, dim=0))
        self.w_pas_src = self._solve_ridge(x_aug, torch.cat(src_logits_list, dim=0))
        self.w_pas_delta = self._solve_ridge(x_aug, torch.cat(d_logits_list, dim=0))

        # Per-gene Ridge on abundance respecting gene_abundance_eval_mask (zero overlap leakage)
        src_mu_cat = torch.cat(src_mu_list, dim=0)
        d_mu_cat = torch.cat(d_mu_list, dim=0)
        abund_cat = torch.cat(abund_mask_list, dim=0)
        d_aug = x_aug.shape[1]
        w_mu_src = torch.zeros((d_aug, n_genes), dtype=torch.float32)
        w_mu_delta = torch.zeros((d_aug, n_genes), dtype=torch.float32)
        for g_i in range(n_genes):
            rows = abund_cat[:, g_i]
            if int(rows.sum()) < 2:
                continue
            w_mu_src[:, g_i] = self._solve_ridge(x_aug[rows], src_mu_cat[rows, g_i])
            w_mu_delta[:, g_i] = self._solve_ridge(x_aug[rows], d_mu_cat[rows, g_i])
        self.w_mu_src = w_mu_src
        self.w_mu_delta = w_mu_delta
        return self

    @torch.no_grad()
    def predict_transition(
        self,
        scaffold: HeteroData,
        t_batch: LongitudinalTransitionBatch,
    ) -> LongitudinalPredictionPacket:
        assert_no_cell_level_pairing(t_batch.allow_cell_level_pairing, context="LinearDriftBaseline.predict")
        if self.x_mean is None or self.w_state is None:
            raise RuntimeError("LinearDriftBaseline must be fit before calling predict_transition().")
        src_b = t_batch.src_batch
        dev = src_b.state_vectors.device
        bsz = src_b.batch_size
        idx_g = src_b.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = src_b.gene_log1p_cp10k.shape[1]

        x = self._build_features(src_b.state_vectors, src_b.regulator_dosage, t_batch.target_epoch_idx)
        x_norm = (x - self.x_mean) / self.x_std
        x_aug = torch.cat([x_norm, torch.ones((bsz, 1), dtype=torch.float32)], dim=-1)

        d_s = x_aug @ self.w_state
        d_r = x_aug @ self.w_reg
        l_src = x_aug @ self.w_pas_src
        d_l = x_aug @ self.w_pas_delta
        mu_src = (x_aug @ self.w_mu_src).clamp(min=0.0)
        d_mu = x_aug @ self.w_mu_delta
        mu_next = (mu_src + d_mu).clamp(min=0.0)

        total_conc = torch.full((bsz, n_genes), 15.0, dtype=torch.float32)
        _, p_src = compute_masked_simplex_with_concentration(
            l_src, total_conc, idx_g, src_b.pas_reliable_mask.cpu(), min_concentration=0.05
        )
        _, p_next = compute_masked_simplex_with_concentration(
            l_src + d_l, total_conc, idx_g, None, min_concentration=0.05
        )

        next_s = src_b.state_vectors.cpu().clone()
        next_s[:, :7] = next_s[:, :7] + d_s
        next_s[:, 0] = next_s[:, 0].clamp(0.0, 1.0)
        cr = next_s[:, CR2_FATE_SLICE].clamp(min=1e-4)
        cr = cr / cr.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        next_s[:, CR2_FATE_SLICE] = cr
        tgt_oh = torch.zeros((bsz, N_EPOCHS), dtype=torch.float32)
        tgt_oh[:, int(np.clip(t_batch.target_epoch_idx, 0, N_EPOCHS - 1))] = 1.0
        next_s[:, EPOCH_ONEHOT_SLICE] = tgt_oh
        next_r = (src_b.regulator_dosage.cpu() + d_r).clamp(min=0.0)

        apa_src = derive_apa_metrics_from_simplex_torch(
            p_src.to(dev), src_b.pas_to_gene_idx.to(dev), src_b.pas_rank_pos.to(dev), src_b.pas_relative_pos.to(dev), src_b.pas_site_class.to(dev), n_genes=n_genes
        )
        apa_next = derive_apa_metrics_from_simplex_torch(
            p_next.to(dev), src_b.pas_to_gene_idx.to(dev), src_b.pas_rank_pos.to(dev), src_b.pas_relative_pos.to(dev), src_b.pas_site_class.to(dev), n_genes=n_genes
        )
        return LongitudinalPredictionPacket(
            pred_next_state=next_s.to(dev),
            pred_next_reg=next_r.to(dev),
            pred_next_cr_fates=cr.to(dev),
            src_pas_probs=p_src.to(dev),
            next_pas_probs=p_next.to(dev),
            src_log1p_mu=mu_src.to(dev),
            next_log1p_mu=mu_next.to(dev),
            src_apa_metrics=apa_src,
            next_apa_metrics=apa_next,
        )


class NonGraphMLPField(nn.Module):
    """Baseline 3: Edge-free neural ODE vector field + edge-free MLP PAS/abundance decoder."""

    def __init__(
        self,
        *,
        state_dim: int = STATE_DIM,
        n_reg_total: int,
        pas_in_dim: int,
        gene_in_dim: int,
        hidden_channels: int = 48,
        dropout: float = 0.05,
        integrator: IntegratorType = "rk2",
        n_substeps: int = 2,
        allow_cell_level_pairing: bool = False,
    ) -> None:
        super().__init__()
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="NonGraphMLPField")
        self.integrator = integrator
        self.n_substeps = int(n_substeps)
        self.decoder = NonGraphMLPBaseline(
            state_dim=state_dim,
            n_reg_total=n_reg_total,
            pas_in_dim=pas_in_dim,
            gene_in_dim=gene_in_dim,
            hidden_channels=hidden_channels,
            dropout=dropout,
        )
        vel_in = 3 + 4 + n_reg_total + 4
        self.vel_mlp = nn.Sequential(
            nn.Linear(vel_in, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
        )
        self.vel_out = nn.Linear(hidden_channels, 3 + 4 + n_reg_total)
        nn.init.xavier_uniform_(self.vel_out.weight, gain=0.05)
        nn.init.zeros_(self.vel_out.bias)
        self.register_buffer("cont_shift", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("cont_scale", torch.ones(3, dtype=torch.float32))

    def set_manifold_normalization(self, cont_shift: torch.Tensor, cont_scale: torch.Tensor) -> None:
        self.cont_shift.copy_(cont_shift.to(device=self.cont_shift.device, dtype=torch.float32))
        self.cont_scale.copy_(cont_scale.to(device=self.cont_scale.device, dtype=torch.float32).clamp(min=0.1))

    def _velocity(
        self,
        t_scalar: torch.Tensor,
        cont: torch.Tensor,
        f_logits: torch.Tensor,
        reg: torch.Tensor,
        ep_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = cont.shape[0]
        t_col = t_scalar.view(1, 1).expand(bsz, 1)
        f_probs = F.softmax(f_logits, dim=-1)
        h = self.vel_mlp(torch.cat([cont, f_probs, reg, ep_cond, t_col], dim=-1))
        out = self.vel_out(h)
        return out[:, :3], out[:, 3:7], out[:, 7:]

    def forward_transition(
        self,
        scaffold: HeteroData,
        t_batch: LongitudinalTransitionBatch,
    ) -> LongitudinalPredictionPacket:
        assert_no_cell_level_pairing(t_batch.allow_cell_level_pairing, context="NonGraphMLPField.forward")
        src_b = t_batch.src_batch
        dev = src_b.state_vectors.device
        dt = src_b.state_vectors.dtype
        bsz = src_b.batch_size
        n_genes = src_b.gene_log1p_cp10k.shape[1]

        _, _, src_probs, src_mu_raw = self.decoder(scaffold, src_b)
        exposure = (src_b.total_umi_per_sample.to(dev).view(bsz, 1) / 1e4).clamp(min=1e-6)
        src_mu = torch.log1p((torch.expm1(src_mu_raw.clamp(max=15.0)) / exposure).clamp(min=0.0))

        cont = (src_b.state_vectors[:, :3] - self.cont_shift) / self.cont_scale
        f0 = src_b.state_vectors[:, CR2_FATE_SLICE].clamp(min=1e-4)
        f0 = f0 / f0.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        f_logits = torch.log(f0)
        reg = src_b.regulator_dosage

        denom = float(max(N_EPOCHS - 1, 1))
        src_ep_norm = float(np.clip(t_batch.source_epoch_idx, 0, N_EPOCHS - 1)) / denom
        tgt_ep_norm = float(np.clip(t_batch.target_epoch_idx, 0, N_EPOCHS - 1)) / denom
        dt_ep_norm = tgt_ep_norm - src_ep_norm
        ep_cond = torch.tensor([src_ep_norm, tgt_ep_norm, dt_ep_norm], device=dev, dtype=dt).unsqueeze(0).expand(bsz, -1)

        src_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=dt)
        tgt_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=dt)
        src_oh[:, int(np.clip(t_batch.source_epoch_idx, 0, N_EPOCHS - 1))] = 1.0
        tgt_oh[:, int(np.clip(t_batch.target_epoch_idx, 0, N_EPOCHS - 1))] = 1.0

        h = 1.0 / float(self.n_substeps)
        for k in range(self.n_substeps):
            t0 = torch.tensor(k * h, device=dev, dtype=dt)
            k1_c, k1_f, k1_r = self._velocity(t0, cont, f_logits, reg, ep_cond)
            if self.integrator == "euler":
                cont = cont + h * k1_c
                f_logits = f_logits + h * k1_f
                reg = reg + h * k1_r
            else:
                t1 = torch.tensor((k + 1) * h, device=dev, dtype=dt)
                k2_c, k2_f, k2_r = self._velocity(t1, cont + h * k1_c, f_logits + h * k1_f, (reg + h * k1_r).clamp(min=0.0), ep_cond)
                cont = cont + 0.5 * h * (k1_c + k2_c)
                f_logits = f_logits + 0.5 * h * (k1_f + k2_f)
                reg = reg + 0.5 * h * (k1_r + k2_r)

        cont_phys = cont * self.cont_scale + self.cont_shift
        next_cr = F.softmax(f_logits, dim=-1)
        next_s = torch.cat([cont_phys[:, 0:1].clamp(0.0, 1.0), cont_phys[:, 1:3], next_cr, src_b.state_vectors[:, 7:8], tgt_oh], dim=-1)
        next_r = reg.clamp(min=0.0)

        next_b = FactorizedMammaryBatch(
            sample_ids=src_b.sample_ids,
            state_vectors=next_s,
            regulator_dosage=next_r,
            pas_counts=src_b.pas_counts,
            pas_reliable_mask=torch.ones_like(src_b.pas_reliable_mask),
            gene_counts=src_b.gene_counts,
            gene_log1p_cp10k=src_b.gene_log1p_cp10k,
            gene_eval_mask=src_b.gene_eval_mask,
            gene_abundance_eval_mask=src_b.gene_abundance_eval_mask,
            pas_to_gene_idx=src_b.pas_to_gene_idx,
            pas_relative_pos=src_b.pas_relative_pos,
            pas_rank_pos=src_b.pas_rank_pos,
            pas_site_class=src_b.pas_site_class,
            total_umi_per_sample=src_b.total_umi_per_sample,
            scaffold_graph=src_b.scaffold_graph,
        )
        _, _, next_probs, next_mu_raw = self.decoder(scaffold, next_b)
        next_mu = torch.log1p((torch.expm1(next_mu_raw.clamp(max=15.0)) / exposure).clamp(min=0.0))

        apa_src = derive_apa_metrics_from_simplex_torch(
            src_probs, src_b.pas_to_gene_idx, src_b.pas_rank_pos, src_b.pas_relative_pos, src_b.pas_site_class, n_genes=n_genes
        )
        apa_next = derive_apa_metrics_from_simplex_torch(
            next_probs, src_b.pas_to_gene_idx, src_b.pas_rank_pos, src_b.pas_relative_pos, src_b.pas_site_class, n_genes=n_genes
        )
        return LongitudinalPredictionPacket(
            pred_next_state=next_s,
            pred_next_reg=next_r,
            pred_next_cr_fates=next_cr,
            src_pas_probs=src_probs,
            next_pas_probs=next_probs,
            src_log1p_mu=src_mu,
            next_log1p_mu=next_mu,
            src_apa_metrics=apa_src,
            next_apa_metrics=apa_next,
        )

    @torch.no_grad()
    def predict_transition(self, scaffold: HeteroData, t_batch: LongitudinalTransitionBatch) -> LongitudinalPredictionPacket:
        return self.forward_transition(scaffold, t_batch)


class UTRNNetV02VectorField(nn.Module):
    """Full UTRNNet v0.2 cis-graph FiLM + 5D v_intrinsic + RK2/Euler longitudinal vector field."""

    def __init__(
        self,
        *,
        hidden_channels: int = 48,
        state_dim: int = STATE_DIM,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.05,
        integrator: IntegratorType = "rk2",
        n_substeps: int = 2,
        scaffold_graph: HeteroData | None = None,
        edge_chunk_size: int = 16384,
        allow_cell_level_pairing: bool = False,
    ) -> None:
        super().__init__()
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="UTRNNetV02VectorField")
        self.field = MammaryLongitudinalVectorField(
            hidden_channels=hidden_channels,
            state_dim=state_dim,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
            integrator=integrator,
            n_substeps=n_substeps,
            scaffold_graph=scaffold_graph,
            edge_chunk_size=edge_chunk_size,
            allow_cell_level_pairing=False,
        )

    def forward_transition(self, scaffold: HeteroData, t_batch: LongitudinalTransitionBatch):
        sb = t_batch.src_batch
        return self.field(
            scaffold,
            sb.state_vectors,
            sb.regulator_dosage,
            sb.pas_to_gene_idx,
            sb.pas_relative_pos,
            sb.pas_rank_pos,
            sb.pas_site_class,
            source_epoch_idx=t_batch.source_epoch_idx,
            target_epoch_idx=t_batch.target_epoch_idx,
            pas_reliable_mask=sb.pas_reliable_mask,
            total_umi_per_sample=sb.total_umi_per_sample,
        )

    @torch.no_grad()
    def predict_transition(
        self,
        scaffold: HeteroData,
        t_batch: LongitudinalTransitionBatch,
    ) -> LongitudinalPredictionPacket:
        out = self.forward_transition(scaffold, t_batch)
        return LongitudinalPredictionPacket(
            pred_next_state=out.pred_next_state,
            pred_next_reg=out.pred_next_reg,
            pred_next_cr_fates=out.pred_next_cr_fates,
            src_pas_probs=out.src_output.pas_probs,
            next_pas_probs=out.next_output.pas_probs,
            src_log1p_mu=out.src_output.log1p_mu_cp10k,
            next_log1p_mu=out.next_output.log1p_mu_cp10k,
            src_apa_metrics=out.src_output.apa_metrics,
            next_apa_metrics=out.next_output.apa_metrics,
        )


def _compute_packet_loss(
    pkt: LongitudinalPredictionPacket,
    t_batch: LongitudinalTransitionBatch,
    *,
    cont_shift: torch.Tensor | None = None,
    cont_scale: torch.Tensor | None = None,
    min_gene_umi: float = 1.0,
) -> torch.Tensor:
    """Shared pushforward loss used identically for NonGraphMLPField baseline."""
    targets = t_batch.compute_pushforward_targets(min_gene_umi=min_gene_umi)
    dev = pkt.pred_next_state.device
    idx_g = t_batch.src_batch.pas_to_gene_idx.to(dev)
    n_genes = pkt.next_log1p_mu.shape[1]

    c_sh = cont_shift.to(dev) if cont_shift is not None else torch.zeros(3, device=dev)
    c_sc = cont_scale.to(dev) if cont_scale is not None else torch.ones(3, device=dev)
    pred_c_n = (pkt.pred_next_state[:, 0:3] - c_sh) / c_sc
    tgt_c_n = (targets["state_push"][:, 0:3] - c_sh) / c_sc
    src_c_n = (t_batch.src_batch.state_vectors[:, 0:3].to(dev) - c_sh) / c_sc

    s_loss = F.smooth_l1_loss(pred_c_n, tgt_c_n, beta=0.05)
    r_loss = F.smooth_l1_loss(pkt.pred_next_reg, targets["reg_push"], beta=0.05)
    pred_disp = torch.cat(
        [pred_c_n - src_c_n, pkt.pred_next_cr_fates - t_batch.src_batch.state_vectors[:, CR2_FATE_SLICE].to(dev), pkt.pred_next_reg - t_batch.src_batch.regulator_dosage.to(dev)],
        dim=-1,
    )
    tgt_disp = torch.cat(
        [tgt_c_n - src_c_n, targets["cr_fates_push"] - t_batch.src_batch.state_vectors[:, CR2_FATE_SLICE].to(dev), targets["delta_reg_push"]],
        dim=-1,
    )
    disp_norm_ok = tgt_disp.norm(dim=-1) > 1e-4
    cos_loss = (1.0 - F.cosine_similarity(pred_disp[disp_norm_ok], tgt_disp[disp_norm_ok], dim=-1)).mean() if bool(disp_norm_ok.any()) else pred_disp.sum() * 0.0
    ot_bary_loss = 2.0 * (s_loss + r_loss) + 0.5 * cos_loss
    pred_cloud = torch.cat([pred_c_n, pkt.pred_next_cr_fates, pkt.pred_next_reg], dim=-1)
    tgt_cloud = torch.cat([(targets["tgt_state"][:, 0:3] - c_sh) / c_sc, targets["tgt_state"][:, CR2_FATE_SLICE], targets["tgt_reg"]], dim=-1)
    w2_loss = compute_sinkhorn_w2_distance(pred_cloud, tgt_cloud, b=targets["tgt_marginal"], eps=0.25, n_iters=20)

    p_cr_pred = pkt.pred_next_cr_fates.clamp(min=1e-6)
    p_cr_tgt = targets["cr_fates_push"].clamp(min=1e-6)
    cr_loss = (p_cr_tgt * (torch.log(p_cr_tgt) - torch.log(p_cr_pred))).sum(dim=-1).mean() + (
        pkt.pred_next_cr_fates - targets["cr_fates_push"]
    ).pow(2).sum(dim=-1).mean()

    valid_apa_tgt = targets["valid_apa_tgt_mask"]
    if bool(valid_apa_tgt.any()):
        p_t = targets["pas_probs_push"].clamp(min=1e-6)
        p_p = pkt.next_pas_probs.clamp(min=1e-6)
        kl_gene = torch.zeros((p_t.shape[0], n_genes), device=dev, dtype=p_t.dtype)
        kl_gene.index_add_(1, idx_g, p_t * (torch.log(p_t) - torch.log(p_p)))
        pas_kl = kl_gene[valid_apa_tgt].mean()
    else:
        pas_kl = pkt.next_pas_probs.sum() * 0.0

    valid_d_apa = targets["valid_delta_apa_mask"]
    if bool(valid_d_apa.any()):
        apa_loss = (
            F.smooth_l1_loss(
                (pkt.next_apa_metrics["shortening_index"] - pkt.src_apa_metrics["shortening_index"])[valid_d_apa],
                targets["delta_si_push"][valid_d_apa],
            )
            + F.smooth_l1_loss(
                (pkt.next_apa_metrics["magnetization_genomic"] - pkt.src_apa_metrics["magnetization_genomic"])[valid_d_apa],
                targets["delta_m_genomic_push"][valid_d_apa],
            )
            + F.smooth_l1_loss(
                (pkt.next_apa_metrics["ipa_fraction"] - pkt.src_apa_metrics["ipa_fraction"])[valid_d_apa],
                targets["delta_ipa_push"][valid_d_apa],
            )
        )
    else:
        apa_loss = pkt.next_pas_probs.sum() * 0.0

    valid_g = targets["valid_gene_mask"]
    if bool(valid_g.any()):
        expr_loss = F.huber_loss(pkt.next_log1p_mu[valid_g], targets["log1p_mu_push"][valid_g], delta=1.0) + F.huber_loss(
            (pkt.next_log1p_mu - pkt.src_log1p_mu)[valid_g], targets["delta_log1p_mu_push"][valid_g], delta=1.0
        )
    else:
        expr_loss = pkt.next_log1p_mu.sum() * 0.0

    return 4.0 * ot_bary_loss + 2.0 * w2_loss + 5.0 * cr_loss + 1.5 * pas_kl + 2.0 * apa_loss + 2.0 * expr_loss


@torch.no_grad()
def evaluate_longitudinal_predictions(
    model_name: str,
    scaffold: HeteroData,
    eval_ds: LongitudinalPushforwardDataset,
    predictor: Any,
    *,
    min_gene_umi: float = 5.0,
    n_permutations: int = 200,
    seed: int = 42,
    device: torch.device | str = "cpu",
    feature_scale: torch.Tensor | None = None,
    permutation_pool: torch.Tensor | None = None,
) -> LongitudinalEvalMetrics:
    """Evaluate a longitudinal predictor across held-out Waddington-OT transitions."""
    assert_no_cell_level_pairing(eval_ds.allow_cell_level_pairing, context="evaluate_longitudinal_predictions")
    dev = torch.device(device)
    scaffold_dev = scaffold.to(dev)
    transitions = eval_ds.iter_transitions(shuffle=False, attach_scaffold=False)
    if not transitions:
        raise ValueError("eval_ds contains zero transitions to evaluate.")

    gene_symbols = [str(s) for s in getattr(scaffold["gene"], "gene_symbols", [])]
    sym_to_gidx = {sym: idx for idx, sym in enumerate(gene_symbols)}
    tracked_syms = [s for s in CANONICAL_IFIBYNE_LANDMARKS if s in sym_to_gidx]
    if not tracked_syms and gene_symbols:
        tracked_syms = gene_symbols[: min(4, len(gene_symbols))]

    eval_rows = eval_ds.endpoint_indices
    pool = torch.cat([
        eval_ds.dataset.state_vectors[eval_rows, :7], eval_ds.dataset.regulator_dosage[eval_rows]
    ], dim=-1)
    if feature_scale is None:
        feature_scale = pool.std(dim=0, unbiased=False).clamp_min(0.1)
    feat_scale_t = feature_scale.to(dev)
    feat_scale_np = feature_scale.cpu().numpy()
    if permutation_pool is None:
        permutation_pool = pool
    full_pool = permutation_pool.cpu().numpy() / feat_scale_np

    w2_list: list[float] = []
    pred_disp_all: list[np.ndarray] = []
    tgt_disp_all: list[np.ndarray] = []
    perm_disp_batches: list[tuple[np.ndarray, np.ndarray]] = []

    pred_d_si, true_d_si = [], []
    pred_d_mg, true_d_mg = [], []
    pred_d_ipa, true_d_ipa = [], []
    pred_d_mu, true_d_mu = [], []
    cr_pred_all, cr_tgt_all = [], []
    kernel_squared_errors: list[np.ndarray] = []
    ifibyne_summary: dict[str, dict[str, float]] = {}
    epoch_ipa_summary: dict[str, dict[str, float]] = {}
    n_src_total = 0

    for tb in transitions:
        tb_dev = tb.to(dev)
        pkt = predictor.predict_transition(scaffold_dev, tb_dev)
        tgts = tb_dev.compute_pushforward_targets(min_gene_umi=min_gene_umi)
        n_src_total += tb_dev.src_batch.batch_size

        pred_cloud = torch.cat([pkt.pred_next_state[:, :7], pkt.pred_next_reg], dim=-1) / feat_scale_t
        tgt_cloud = torch.cat([tgts["tgt_state"][:, :7], tgts["tgt_reg"]], dim=-1) / feat_scale_t
        w2 = float(compute_sinkhorn_w2_distance(pred_cloud, tgt_cloud, b=tgts["tgt_marginal"], eps=0.2, n_iters=25).item())
        w2_list.append(w2)

        src_feat = (torch.cat([tb_dev.src_batch.state_vectors[:, :7], tb_dev.src_batch.regulator_dosage], dim=-1) / feat_scale_t).cpu().numpy()
        pred_disp = pred_cloud.cpu().numpy() - src_feat
        tgt_disp = (
            np.concatenate([tgts["state_push"][:, :7].cpu().numpy(), tgts["reg_push"].cpu().numpy()], axis=-1) / feat_scale_np
            - src_feat
        )
        pred_disp_all.append(pred_disp)
        tgt_disp_all.append(tgt_disp)
        perm_disp_batches.append((tb_dev.transport_matrix.cpu().numpy(), src_feat))

        cr_pred_all.append(pkt.pred_next_cr_fates.cpu().numpy())
        cr_tgt_all.append(tgts["cr_fates_push"].cpu().numpy())
        kernel_targets = tb_dev.cellrank2_fate_targets()
        if kernel_targets is not None:
            kernel_fates, kernel_valid = kernel_targets
            if bool(kernel_valid.any()):
                sq_error = (pkt.pred_next_cr_fates[kernel_valid] - kernel_fates[kernel_valid]).square().sum(dim=-1)
                kernel_squared_errors.append(sq_error.cpu().numpy())

        v_apa = tgts["valid_delta_apa_mask"].cpu().numpy()
        d_si_p = (pkt.next_apa_metrics["shortening_index"] - pkt.src_apa_metrics["shortening_index"]).cpu().numpy()
        d_mg_p = (pkt.next_apa_metrics["magnetization_genomic"] - pkt.src_apa_metrics["magnetization_genomic"]).cpu().numpy()
        d_ipa_p = (pkt.next_apa_metrics["ipa_fraction"] - pkt.src_apa_metrics["ipa_fraction"]).cpu().numpy()
        if np.any(v_apa):
            pred_d_si.append(d_si_p[v_apa])
            true_d_si.append(tgts["delta_si_push"].cpu().numpy()[v_apa])
            pred_d_mg.append(d_mg_p[v_apa])
            true_d_mg.append(tgts["delta_m_genomic_push"].cpu().numpy()[v_apa])
            pred_d_ipa.append(d_ipa_p[v_apa])
            true_d_ipa.append(tgts["delta_ipa_push"].cpu().numpy()[v_apa])

        v_g = tgts["valid_gene_mask"].cpu().numpy()
        d_mu_p = (pkt.next_log1p_mu - pkt.src_log1p_mu).cpu().numpy()
        d_mu_t = tgts["delta_log1p_mu_push"].cpu().numpy()
        if np.any(v_g):
            pred_d_mu.append(d_mu_p[v_g])
            true_d_mu.append(d_mu_t[v_g])

        # Epoch-level IPA & SI curve summary at target epoch
        v_tgt_apa = tgts["valid_apa_tgt_mask"].cpu().numpy()
        if np.any(v_tgt_apa):
            epoch_ipa_summary[tb.step_id] = {
                "pred_mean_ipa": float(pkt.next_apa_metrics["ipa_fraction"].cpu().numpy()[v_tgt_apa].mean()),
                "emp_mean_ipa": float(tgts["ipa_push"].cpu().numpy()[v_tgt_apa].mean()),
                "pred_mean_si": float(pkt.next_apa_metrics["shortening_index"].cpu().numpy()[v_tgt_apa].mean()),
                "emp_mean_si": float(tgts["si_push"].cpu().numpy()[v_tgt_apa].mean()),
            }

        # Canonical mammary IFIBYNE gene transition summary
        for sym in tracked_syms:
            g_i = sym_to_gidx[sym]
            vg_col = v_g[:, g_i]
            va_col = v_apa[:, g_i]
            if not np.any(vg_col) and not np.any(va_col):
                continue
            entry: dict[str, float] = {}
            if np.any(vg_col):
                entry["pred_delta_log1p_mu"] = float(d_mu_p[vg_col, g_i].mean())
                entry["emp_delta_log1p_mu"] = float(d_mu_t[vg_col, g_i].mean())
            if np.any(va_col):
                entry["pred_delta_si"] = float(d_si_p[va_col, g_i].mean())
                entry["emp_delta_si"] = float(tgts["delta_si_push"].cpu().numpy()[va_col, g_i].mean())
                entry["pred_delta_ipa"] = float(d_ipa_p[va_col, g_i].mean())
                entry["emp_delta_ipa"] = float(tgts["delta_ipa_push"].cpu().numpy()[va_col, g_i].mean())
            ifibyne_summary[f"{tb.step_id}::{sym}"] = entry

    pred_disp_cat = np.concatenate(pred_disp_all, axis=0)
    tgt_disp_cat = np.concatenate(tgt_disp_all, axis=0)
    obs_cos = _cosine_sim_rows(pred_disp_cat, tgt_disp_cat)

    # Permutation test against permuted transition targets across the longitudinal cohort
    rng = np.random.default_rng(seed)
    null_cos = np.zeros(int(n_permutations), dtype=np.float64)
    if float(np.linalg.norm(pred_disp_cat)) <= 1e-10:
        null_mean = 0.0
        z_score = 0.0
        p_val = 1.0
    else:
        for p_i in range(int(n_permutations)):
            perm_tgts = []
            for T_np, src_f in perm_disp_batches:
                col_perm = rng.permutation(T_np.shape[1])
                pool_idx = rng.choice(
                    full_pool.shape[0],
                    size=T_np.shape[1],
                    replace=full_pool.shape[0] < T_np.shape[1],
                )
                perm_tgts.append(T_np[:, col_perm] @ full_pool[pool_idx] - src_f)
            null_cos[p_i] = _cosine_sim_rows(pred_disp_cat, np.concatenate(perm_tgts, axis=0))
        null_mean = float(null_cos.mean())
        null_std = float(null_cos.std())
        z_score = float((obs_cos - null_mean) / max(null_std, 1e-8))
        p_val = float((1 + np.sum(null_cos >= obs_cos)) / (1 + int(n_permutations)))

    def _corr_pair(p_list: list[np.ndarray], t_list: list[np.ndarray]) -> tuple[float, float, float, int]:
        if not p_list:
            return 0.0, 0.0, 0.0, 0
        pa = np.concatenate(p_list)
        ta = np.concatenate(t_list)
        return _pearson_corr(pa, ta), _spearman_corr(pa, ta), float(np.mean(np.abs(pa - ta))), int(pa.size)

    si_p, si_s, si_mae, n_d_apa = _corr_pair(pred_d_si, true_d_si)
    mg_p, mg_s, _, _ = _corr_pair(pred_d_mg, true_d_mg)
    ip_p, ip_s, ip_mae, _ = _corr_pair(pred_d_ipa, true_d_ipa)

    if pred_d_mu:
        mu_pa = np.concatenate(pred_d_mu)
        mu_ta = np.concatenate(true_d_mu)
        mu_p = _pearson_corr(mu_pa, mu_ta)
        mu_s = _spearman_corr(mu_pa, mu_ta)
        mu_mse = float(np.mean((mu_pa - mu_ta) ** 2))
    else:
        mu_p = mu_s = mu_mse = 0.0

    cr_p_arr = np.concatenate(cr_pred_all, axis=0)
    cr_t_arr = np.concatenate(cr_tgt_all, axis=0)
    cr_brier = float(np.mean(np.sum((cr_p_arr - cr_t_arr) ** 2, axis=-1)))
    cr_ece = _compute_multiclass_ece(cr_p_arr, cr_t_arr)
    kernel_errors = np.concatenate(kernel_squared_errors) if kernel_squared_errors else np.empty(0)

    return LongitudinalEvalMetrics(
        model_name=model_name,
        n_transitions=len(transitions),
        n_source_samples=n_src_total,
        n_valid_delta_apa=n_d_apa,
        sinkhorn_w2_distance=float(np.mean(w2_list)),
        barycentric_cosine_sim=obs_cos,
        permuted_cosine_sim=null_mean,
        cosine_z_score=z_score,
        cosine_p_value=p_val,
        delta_si_pearson=si_p,
        delta_si_spearman=si_s,
        delta_si_mae=si_mae,
        delta_m_genomic_pearson=mg_p,
        delta_m_genomic_spearman=mg_s,
        delta_ipa_pearson=ip_p,
        delta_ipa_spearman=ip_s,
        delta_ipa_mae=ip_mae,
        delta_log1p_mu_pearson=mu_p,
        delta_log1p_mu_spearman=mu_s,
        delta_log1p_mu_mse=mu_mse,
        cr2_fate_brier=cr_brier,
        cr2_fate_ece=cr_ece,
        ifibyne_transitions=ifibyne_summary,
        epoch_ipa_trajectory=epoch_ipa_summary,
        n_cellrank2_kernel_targets=int(kernel_errors.size),
        cellrank2_kernel_brier=float(kernel_errors.mean()) if kernel_errors.size else None,
    )


def _validate_benchmark_split(
    train_ds: LongitudinalPushforwardDataset,
    eval_ds: LongitudinalPushforwardDataset,
    held_out_epochs: set[int],
) -> torch.Tensor:
    train_rows = train_ds.endpoint_indices
    if not train_rows.numel() or not eval_ds.couplings:
        raise ValueError("Training and evaluation must each contain at least one transition.")
    for dataset in (train_ds, eval_ds):
        row_epochs = dataset.dataset.state_vectors[:, EPOCH_ONEHOT_SLICE].argmax(dim=1)
        for coupling in dataset.couplings:
            if not bool((row_epochs[coupling.source_indices] == coupling.source_epoch_idx).all()) or not bool(
                (row_epochs[coupling.target_indices] == coupling.target_epoch_idx).all()
            ):
                raise ValueError(f"Observed epochs do not match the endpoints of {coupling.step_id}.")
    train_epochs = {epoch for c in train_ds.couplings for epoch in (c.source_epoch_idx, c.target_epoch_idx)}
    overlap_epochs = held_out_epochs & train_epochs
    if overlap_epochs:
        raise ValueError(f"Held-out epochs appear in training transitions: {sorted(overlap_epochs)}.")
    if not held_out_epochs <= {c.target_epoch_idx for c in eval_ds.couplings}:
        raise ValueError("Each held-out epoch must be a target in the evaluation transitions.")
    train_ids = {train_ds.dataset.sample_ids[i] for i in train_rows.tolist()}
    eval_targets = {eval_ds.dataset.sample_ids[i] for c in eval_ds.couplings for i in c.target_indices.tolist()}
    if train_ids & eval_targets:
        raise ValueError("Evaluation target metacells appear in training transitions.")
    return train_rows


def _closed_loop_rollouts(
    model: UTRNNetV02VectorField,
    scaffold: HeteroData,
    dataset: LongitudinalPushforwardDataset,
    paths: Sequence[tuple[EpochTransportCoupling, EpochTransportCoupling]],
    feature_scale: torch.Tensor,
    min_gene_umi: float,
    device: torch.device,
) -> dict[str, list[dict[str, int | float | None]]]:
    """Score free-running trajectories against held-out one- and two-step OT pushforwards."""
    results = {}
    for first, second in paths:
        index = next(i for i, coupling in enumerate(dataset.couplings) if coupling is first)
        first_batch = dataset.get_transition_batch(index, attach_scaffold=False).to(device)
        anchor = first_batch.src_batch
        sequence = (first.source_epoch_idx, first.target_epoch_idx, second.target_epoch_idx)
        rollout = model.field.rollout(
            scaffold, anchor.state_vectors, anchor.regulator_dosage, anchor.pas_to_gene_idx,
            anchor.pas_relative_pos, anchor.pas_rank_pos, anchor.pas_site_class,
            epoch_sequence=sequence, pas_reliable_mask=anchor.pas_reliable_mask,
            total_umi_per_sample=anchor.total_umi_per_sample,
        )

        # Align the intermediate support by metacell ID through the row positions of one evaluation dataset.
        second_source = {i: j for j, i in enumerate(second.source_indices.tolist())}
        link = [(j, second_source[i]) for j, i in enumerate(first.target_indices.tolist()) if i in second_source]
        if not link:
            raise ValueError(f"No shared intermediate metacells between {first.step_id} and {second.step_id}.")
        first_columns, second_rows = zip(*link)
        path_transport = first.transport_matrix[:, list(first_columns)] @ second.transport_matrix[list(second_rows)]
        supported = path_transport.sum(dim=1) > 1e-8
        if not bool(supported.any()):
            raise ValueError(f"No composed OT transport mass between {first.step_id} and {second.step_id}.")
        path_transport = path_transport[supported]
        path_transport = path_transport / path_transport.sum(dim=1, keepdim=True)
        second_batch = LongitudinalTransitionBatch(
            step_id=f"E{sequence[0]}_to_E{sequence[2]}",
            source_epoch_idx=sequence[0], target_epoch_idx=sequence[2],
            src_batch=dataset.dataset.as_batch(first.source_indices[supported].tolist(), attach_scaffold=False),
            tgt_batch=dataset.dataset.as_batch(second.target_indices.tolist(), attach_scaffold=False),
            transport_matrix=path_transport,
        ).to(device)

        path_metrics = []
        for horizon, tb, rows in (
            (1, first_batch, slice(None)), (2, second_batch, supported.to(device)),
        ):
            targets = tb.compute_pushforward_targets(min_gene_umi=min_gene_umi)
            pred_cloud = torch.cat([rollout.states[horizon][rows, :7], rollout.regulators[horizon][rows]], dim=-1)
            tgt_cloud = torch.cat([targets["tgt_state"][:, :7], targets["tgt_reg"]], dim=-1)
            scale = feature_scale.to(device)
            sinkhorn = compute_sinkhorn_w2_distance(
                pred_cloud / scale, tgt_cloud / scale, b=targets["tgt_marginal"], eps=0.2, n_iters=25,
            )
            valid_ipa = targets["valid_delta_apa_mask"]
            path_metrics.append({
                "epoch": sequence[horizon],
                "n_source_samples": tb.src_batch.batch_size,
                "n_valid_ipa": int(valid_ipa.sum().item()),
                "sinkhorn_w2_distance": float(sinkhorn.item()),
                "pred_mean_ipa": float(rollout.apa_metrics[horizon]["ipa_fraction"][rows][valid_ipa].mean().item())
                if bool(valid_ipa.any()) else None,
                "emp_mean_ipa": float(targets["ipa_push"][valid_ipa].mean().item()) if bool(valid_ipa.any()) else None,
            })
        results["->".join(f"E{epoch}" for epoch in sequence)] = path_metrics
    return results


def run_longitudinal_field_benchmark(
    scaffold: HeteroData,
    train_ds: LongitudinalPushforwardDataset,
    eval_ds: LongitudinalPushforwardDataset,
    config: LongitudinalBenchmarkConfig | None = None,
    *,
    split_name: str = "held_out_involution",
    output_dir: Path | str | None = None,
    held_out_epochs: Sequence[int] = (),
    rollout_paths: Sequence[tuple[int, int, int]] = (),
) -> LongitudinalBenchmarkReport:
    """Train on selected transitions and evaluate held-out targets and closed-loop epoch paths."""
    cfg = config or LongitudinalBenchmarkConfig()
    assert_no_cell_level_pairing(cfg.allow_cell_level_pairing, context="run_longitudinal_field_benchmark.cfg")
    assert_no_cell_level_pairing(train_ds.allow_cell_level_pairing, context="run_longitudinal_field_benchmark.train")
    assert_no_cell_level_pairing(eval_ds.allow_cell_level_pairing, context="run_longitudinal_field_benchmark.eval")

    held_out = set(held_out_epochs)
    train_rows = _validate_benchmark_split(train_ds, eval_ds, held_out)
    one_step_eval = eval_ds.subset_by_steps([c.step_id for c in eval_ds.couplings if c.source_epoch_idx not in held_out])
    if not one_step_eval.couplings:
        raise ValueError("One-step evaluation requires transitions with an observed source outside the held-out epochs.")
    paths = []
    for path in rollout_paths:
        start, middle, end = path
        if start in held_out or start + 1 != middle or middle + 1 != end:
            raise ValueError(f"Rollout {path} must cover consecutive epochs from an observed anchor.")
        first = [c for c in eval_ds.couplings if (c.source_epoch_idx, c.target_epoch_idx) == (start, middle)]
        second = [c for c in eval_ds.couplings if (c.source_epoch_idx, c.target_epoch_idx) == (middle, end)]
        if len(first) != 1 or len(second) != 1:
            raise ValueError(f"Rollout {path} requires exactly one evaluation coupling per step.")
        paths.append((first[0], second[0]))

    dev = resolve_device(cfg.device)
    scaffold_dev = scaffold.to(dev)
    state_dim = int(train_ds.dataset.state_vectors.shape[1])
    n_reg_total = int(train_ds.dataset.regulator_dosage.shape[1])

    train_state = train_ds.dataset.state_vectors[train_rows].cpu()
    cont_shift = train_state[:, :3].mean(dim=0)
    cont_scale = train_state[:, :3].std(dim=0, unbiased=False).clamp_min(0.1)
    train_features = torch.cat([train_state[:, :7], train_ds.dataset.regulator_dosage[train_rows].cpu()], dim=-1)
    feature_scale = train_features.std(dim=0, unbiased=False).clamp_min(0.1)
    # Use the selected cohort for a cross-epoch null, counting shared forecast anchors once.
    train_ids = {train_ds.dataset.sample_ids[i] for i in train_rows.tolist()}
    novel_rows = [i for i in eval_ds.endpoint_indices.tolist() if eval_ds.dataset.sample_ids[i] not in train_ids]
    eval_features = torch.cat([
        eval_ds.dataset.state_vectors[novel_rows, :7], eval_ds.dataset.regulator_dosage[novel_rows],
    ], dim=-1).cpu()
    permutation_pool = torch.cat([train_features, eval_features], dim=0)

    def evaluate(name: str, predictor: Any) -> LongitudinalEvalMetrics:
        return evaluate_longitudinal_predictions(
            name, scaffold, one_step_eval, predictor,
            min_gene_umi=cfg.min_gene_umi_eval, n_permutations=cfg.n_permutations, seed=cfg.seed,
            device=dev, feature_scale=feature_scale, permutation_pool=permutation_pool,
        )

    metrics_by_model: dict[str, LongitudinalEvalMetrics] = {}
    training_losses: dict[str, list[float]] = {}
    closed_loop_by_model: dict[str, dict[str, list[dict[str, int | float | None]]]] = {}

    # 1. ZeroVelocityBaseline
    zv = ZeroVelocityBaseline().fit(train_ds)
    metrics_by_model["zero_velocity"] = evaluate("zero_velocity", zv)

    # 2. LinearDriftBaseline
    lin = LinearDriftBaseline(alpha=cfg.ridge_alpha).fit(train_ds)
    metrics_by_model["linear_drift"] = evaluate("linear_drift", lin)

    # 3. NonGraphMLPField
    set_reproducible_seed(cfg.seed)
    mlp_field = NonGraphMLPField(
        state_dim=state_dim,
        n_reg_total=n_reg_total,
        pas_in_dim=int(scaffold["pas"].x.shape[1]),
        gene_in_dim=int(scaffold["gene"].x.shape[1]),
        hidden_channels=cfg.hidden_channels,
        dropout=cfg.dropout,
        integrator=cfg.integrator,
        n_substeps=cfg.n_substeps,
        allow_cell_level_pairing=False,
    ).to(dev)
    mlp_field.set_manifold_normalization(cont_shift, cont_scale)
    opt_mlp = torch.optim.AdamW(mlp_field.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    mlp_losses: list[float] = []
    train_batches = [tb.to(dev) for tb in train_ds.iter_transitions(shuffle=False, attach_scaffold=False)]

    mlp_field.train()
    for ep in range(cfg.epochs):
        ep_loss = []
        order = torch.randperm(len(train_batches)).tolist()
        for idx in order:
            tb = train_batches[idx]
            opt_mlp.zero_grad()
            pkt = mlp_field.forward_transition(scaffold_dev, tb)
            loss = _compute_packet_loss(pkt, tb, cont_shift=cont_shift, cont_scale=cont_scale, min_gene_umi=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp_field.parameters(), max_norm=2.0)
            opt_mlp.step()
            ep_loss.append(float(loss.detach().cpu().item()))
        mlp_losses.append(float(np.mean(ep_loss)) if ep_loss else 0.0)
    mlp_field.eval()
    training_losses["non_graph_mlp_field"] = mlp_losses
    metrics_by_model["non_graph_mlp_field"] = evaluate("non_graph_mlp_field", mlp_field)

    # Fit matched UTRNNet variants when cross-epoch CellRank 2 mass is available.
    n_kernel_targets = 0
    for tb in train_batches:
        targets = tb.cellrank2_fate_targets()
        if targets is not None:
            n_kernel_targets += int(targets[1].sum().item())
    variants = {"utrnnet_v02_vector_field": cfg.cellrank2_kernel_weight}
    if n_kernel_targets and cfg.cellrank2_kernel_weight > 0:
        variants["utrnnet_v02_vector_field_wot_only"] = 0.0

    for name, kernel_weight in variants.items():
        set_reproducible_seed(cfg.seed)
        utr_vf = UTRNNetV02VectorField(
            hidden_channels=cfg.hidden_channels,
            state_dim=state_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            dropout=cfg.dropout,
            integrator=cfg.integrator,
            n_substeps=cfg.n_substeps,
            scaffold_graph=scaffold,
            allow_cell_level_pairing=False,
        ).to(dev)
        utr_vf.field.set_manifold_normalization(cont_shift, cont_scale)
        opt_utr = torch.optim.AdamW(utr_vf.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        utr_losses: list[float] = []

        utr_vf.train()
        for _ in range(cfg.epochs):
            ep_loss = []
            order = torch.randperm(len(train_batches)).tolist()
            for idx in order:
                tb = train_batches[idx]
                opt_utr.zero_grad()
                vf_out = utr_vf.forward_transition(scaffold_dev, tb)
                loss, _ = utr_vf.field.compute_pushforward_loss(
                    vf_out, tb, min_gene_umi=1.0, cellrank2_kernel_weight=kernel_weight,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(utr_vf.parameters(), max_norm=2.0)
                opt_utr.step()
                ep_loss.append(float(loss.detach().cpu().item()))
            utr_losses.append(float(np.mean(ep_loss)))
        utr_vf.eval()
        training_losses[name] = utr_losses
        metrics_by_model[name] = evaluate(name, utr_vf)
        if paths:
            closed_loop_by_model[name] = _closed_loop_rollouts(
                utr_vf, scaffold_dev, eval_ds, paths, feature_scale, cfg.min_gene_umi_eval, dev,
            )

    report = LongitudinalBenchmarkReport(
        seed=cfg.seed,
        device=str(dev),
        split_name=split_name,
        allow_cell_level_pairing=False,
        train_steps=train_ds.step_ids,
        eval_steps=one_step_eval.step_ids,
        metrics_by_model=metrics_by_model,
        training_losses=training_losses,
        held_out_epochs=sorted(held_out),
        closed_loop_by_model=closed_loop_by_model,
        n_cellrank2_training_targets=n_kernel_targets,
    )
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "longitudinal_benchmark_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    return report


__all__ = [
    "CANONICAL_IFIBYNE_LANDMARKS",
    "LinearDriftBaseline",
    "LongitudinalBenchmarkConfig",
    "LongitudinalBenchmarkReport",
    "LongitudinalEvalMetrics",
    "LongitudinalPredictionPacket",
    "NonGraphMLPField",
    "UTRNNetV02VectorField",
    "ZeroVelocityBaseline",
    "evaluate_longitudinal_predictions",
    "run_longitudinal_field_benchmark",
]
