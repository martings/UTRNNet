"""Mandatory 5-baseline & ablation benchmark suite for UTRNNet v0.2 simplex and UTR-abundance models."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.data.factorized_mammary import (
    FactorizedMammaryBatch,
    FactorizedMammaryDataset,
    create_factorized_mammary_loader,
)
from utrnnet.graphs.controls import randomize_hetero_graph_edges
from utrnnet.models.simplex_field import (
    UTRNNetV02SimplexModel,
    compute_masked_dirichlet_multinomial_nll,
    compute_masked_simplex_jsd,
    compute_masked_simplex_with_concentration,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.training.trainer import resolve_device, set_reproducible_seed


@dataclass(frozen=True)
class V02EvalMetrics:
    """Masked evaluation metrics for PAS simplex, derived APA scalars, expression, and Dirichlet calibration."""

    model_name: str
    n_samples: int
    n_reliable_pas_genes: int
    jsd: float
    si_pearson: float
    si_spearman: float
    m_genomic_pearson: float
    m_genomic_spearman: float
    ipa_pearson: float
    ipa_spearman: float
    log1p_mu_mse: float
    log1p_mu_isoform_mse: float
    dirichlet_nll: float
    dirichlet_coverage_90: float
    dirichlet_calibration_error: float
    dirichlet_variance_ratio: float


@dataclass
class V02BenchmarkConfig:
    """Training & evaluation configuration shared across neural models and baselines."""

    seed: int = 42
    hidden_channels: int = 64
    num_layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    batch_size: int = 32
    ridge_alpha: float = 10.0
    min_gene_umi_eval: float = 5.0
    device: str = "auto"
    measure_cuda_peak: bool = False


@dataclass
class V02BenchmarkReport:
    """Full 6-way benchmark comparison (5 baselines/ablations + full UTRNNet v0.2)."""

    seed: int
    device: str
    metrics_by_model: dict[str, V02EvalMetrics]
    training_losses: dict[str, list[float]] = field(default_factory=dict)
    full_model_peak_cuda_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {
            "seed": self.seed,
            "device": self.device,
            "metrics_by_model": {k: asdict(v) for k, v in self.metrics_by_model.items()},
            "training_losses": self.training_losses,
        }
        if self.full_model_peak_cuda_bytes is not None:
            result["full_model_peak_cuda_bytes"] = self.full_model_peak_cuda_bytes
        return result


def _pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    if denom <= 1e-12:
        return 0.0
    return float((xc * yc).sum() / denom)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Tie-aware Spearman rank correlation using average tie ranking."""
    if x.size < 2:
        return 0.0
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rx = rankdata(x, method="average").astype(np.float64)
    ry = rankdata(y, method="average").astype(np.float64)
    return _pearson_corr(rx, ry)


def _safe_randomize_scaffold(scaffold: HeteroData, seed: int) -> HeteroData:
    """Randomize cis/regulatory edges while preserving node features and edge counts."""
    try:
        return randomize_hetero_graph_edges(scaffold, seed=seed)
    except Exception:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        ctrl = scaffold.clone()
        for etype in [et for et in ctrl.edge_types if not et[1].startswith("rev_")]:
            src_t, rel, dst_t = etype
            store = ctrl[etype]
            n_e = int(store.edge_index.shape[1])
            n_s = int(ctrl[src_t].x.shape[0])
            n_d = int(ctrl[dst_t].x.shape[0])
            if n_e == 0 or n_s == 0 or n_d == 0:
                continue
            dev = store.edge_index.device
            rs = torch.randint(0, n_s, (n_e,), generator=gen, dtype=torch.long).to(dev)
            rd = torch.randint(0, n_d, (n_e,), generator=gen, dtype=torch.long).to(dev)
            perm = torch.randperm(n_e, generator=gen, dtype=torch.long).to(dev)
            store.edge_index = torch.stack([rs, rd], dim=0)
            store.edge_attr = store.edge_attr[perm].clone()
            if hasattr(store, "edge_attr_missing_mask"):
                store.edge_attr_missing_mask = store.edge_attr_missing_mask[perm].clone()
            if hasattr(store, "evidence_tier_id"):
                store.evidence_tier_id = store.evidence_tier_id[perm].clone()
            rev_et = (dst_t, f"rev_{rel}", src_t)
            if rev_et in ctrl.edge_types:
                rstore = ctrl[rev_et]
                rstore.edge_index = torch.stack([rd, rs], dim=0)
                rstore.edge_attr = store.edge_attr.clone()
                if hasattr(rstore, "edge_attr_missing_mask"):
                    rstore.edge_attr_missing_mask = store.edge_attr_missing_mask.clone()
                if hasattr(rstore, "evidence_tier_id"):
                    rstore.evidence_tier_id = store.evidence_tier_id.clone()
        return ctrl


@torch.no_grad()
def evaluate_v02_predictions(
    model_name: str,
    dataset: FactorizedMammaryDataset,
    *,
    pas_probs: torch.Tensor,
    pas_concentrations: torch.Tensor,
    log1p_mu_gene: torch.Tensor,
    min_gene_umi: float = 5.0,
) -> V02EvalMetrics:
    """Evaluate predicted PAS simplex, Dirichlet concentrations, and gene abundance under strict masking."""
    pas_probs_c = pas_probs.detach().cpu().to(torch.float32)
    alpha_c = pas_concentrations.detach().cpu().to(torch.float32).clamp(min=1e-4)
    log1p_mu_c = log1p_mu_gene.detach().cpu().to(torch.float32)

    y_pas = dataset.pas_counts.cpu().to(torch.float32)
    m_pas = dataset.pas_reliable_mask.cpu().to(torch.bool)
    g_mask = dataset.gene_eval_mask.cpu().to(torch.bool)
    g_abund_mask = dataset.gene_abundance_eval_mask.cpu().to(torch.bool)
    idx_g = dataset.pas_to_gene_idx.cpu().to(torch.long)
    r_pos = dataset.pas_rank_pos.cpu().to(torch.float32)
    x_pos = dataset.pas_relative_pos.cpu().to(torch.float32)
    s_cls = dataset.pas_site_class.cpu().to(torch.long)
    raw_gene_counts = dataset.gene_counts.cpu().to(torch.float32).clamp(min=0.0)
    tgt_log1p_mu = torch.log1p(raw_gene_counts)

    bsz, n_genes = tgt_log1p_mu.shape

    # Empirical reliable simplex & complete-gene reliability support
    y_rel = torch.where(m_pas, y_pas.clamp(min=0.0), torch.zeros_like(y_pas))
    Y_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    n_rel_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    n_tot_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    Y_g.index_add_(1, idx_g, y_rel)
    n_rel_g.index_add_(1, idx_g, m_pas.to(torch.float32))
    n_tot_g.index_add_(1, idx_g, torch.ones_like(y_pas))

    all_pas_reliable = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)
    valid_apa_gene = g_mask & all_pas_reliable & (Y_g >= min_gene_umi) & (n_tot_g >= 2.0)

    p_emp = torch.where(
        m_pas & (Y_g[:, idx_g] > 0.0),
        y_rel / Y_g[:, idx_g].clamp(min=1.0),
        torch.zeros_like(y_rel),
    )

    pred_metrics = derive_apa_metrics_from_simplex_torch(
        pas_probs_c, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes
    )
    emp_metrics = derive_apa_metrics_from_simplex_torch(
        p_emp, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes
    )

    jsd_val = float(
        compute_masked_simplex_jsd(
            pas_probs_c,
            y_pas,
            idx_g,
            pas_reliable_mask=m_pas,
            gene_eval_mask=g_mask & all_pas_reliable,
            n_genes=n_genes,
            min_gene_umi=min_gene_umi,
        ).item()
    )
    dm_nll = float(
        compute_masked_dirichlet_multinomial_nll(
            alpha_c,
            y_pas,
            idx_g,
            pas_reliable_mask=m_pas,
            gene_eval_mask=g_mask,
            n_genes=n_genes,
            min_gene_umi=1.0,
        ).item()
    )

    if bool(valid_apa_gene.any()):
        mask_np = valid_apa_gene.numpy()
        si_pred = pred_metrics["shortening_index"].numpy()[mask_np]
        si_true = emp_metrics["shortening_index"].numpy()[mask_np]
        mg_pred = pred_metrics["magnetization_genomic"].numpy()[mask_np]
        mg_true = emp_metrics["magnetization_genomic"].numpy()[mask_np]
        ip_pred = pred_metrics["ipa_fraction"].numpy()[mask_np]
        ip_true = emp_metrics["ipa_fraction"].numpy()[mask_np]
        si_p, si_s = _pearson_corr(si_pred, si_true), _spearman_corr(si_pred, si_true)
        mg_p, mg_s = _pearson_corr(mg_pred, mg_true), _spearman_corr(mg_pred, mg_true)
        ip_p, ip_s = _pearson_corr(ip_pred, ip_true), _spearman_corr(ip_pred, ip_true)
    else:
        si_p = si_s = mg_p = mg_s = ip_p = ip_s = 0.0

    # Gene expression MSE (restricted to non-overlapping target genes via gene_abundance_eval_mask)
    if bool(g_abund_mask.any()):
        log1p_mu_mse = float(F.mse_loss(log1p_mu_c[g_abund_mask], tgt_log1p_mu[g_abund_mask]).item())
    else:
        log1p_mu_mse = 0.0

    # Isoform expected availability MSE restricted strictly to completely reliable genes
    valid_site = m_pas & all_pas_reliable[:, idx_g] & g_abund_mask[:, idx_g] & (Y_g[:, idx_g] >= 1.0)
    if bool(valid_site.any()):
        mu_pred_iso = torch.expm1(log1p_mu_c.clamp(max=15.0))[:, idx_g] * pas_probs_c
        mu_true_iso = raw_gene_counts[:, idx_g] * p_emp
        log1p_iso_mse = float(
            F.mse_loss(torch.log1p(mu_pred_iso[valid_site]), torch.log1p(mu_true_iso[valid_site])).item()
        )
    else:
        log1p_iso_mse = 0.0

    # Dirichlet-Multinomial predictive calibration on reliable sites
    alpha_rel = torch.where(m_pas, alpha_c, torch.zeros_like(alpha_c))
    A_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    A_g.index_add_(1, idx_g, alpha_rel)
    calib_site = m_pas & valid_apa_gene[:, idx_g]
    if bool(calib_site.any()):
        A_s = A_g[:, idx_g][calib_site].clamp(min=1e-4)
        Y_s = Y_g[:, idx_g][calib_site].clamp(min=1.0)
        p_tilde = (alpha_c[calib_site] / A_s).clamp(1e-6, 1.0 - 1e-6)
        p_obs = p_emp[calib_site]
        var_dm = (p_tilde * (1.0 - p_tilde) / Y_s) * ((Y_s + A_s) / (1.0 + A_s))
        sq_err = (p_obs - p_tilde).pow(2)
        z_scores = (p_obs - p_tilde).abs() / torch.sqrt(var_dm.clamp(min=1e-8))
        cov90 = float((z_scores <= 1.6448536).to(torch.float32).mean().item())
        var_ratio = float((sq_err / var_dm.clamp(min=1e-8)).mean().item())
        calib_err = abs(cov90 - 0.90)
    else:
        cov90 = 0.0
        calib_err = 0.0
        var_ratio = 1.0

    return V02EvalMetrics(
        model_name=model_name,
        n_samples=int(bsz),
        n_reliable_pas_genes=int(valid_apa_gene.sum().item()),
        jsd=jsd_val,
        si_pearson=si_p,
        si_spearman=si_s,
        m_genomic_pearson=mg_p,
        m_genomic_spearman=mg_s,
        ipa_pearson=ip_p,
        ipa_spearman=ip_s,
        log1p_mu_mse=log1p_mu_mse,
        log1p_mu_isoform_mse=log1p_iso_mse,
        dirichlet_nll=dm_nll,
        dirichlet_coverage_90=cov90,
        dirichlet_calibration_error=calib_err,
        dirichlet_variance_ratio=var_ratio,
    )


class ZeroDeltaBaseline:
    """Baseline 1: Constant training-mean PAS simplex and gene expression (zero condition/regulator delta)."""

    def __init__(self, default_concentration: float = 15.0) -> None:
        self.default_concentration = float(default_concentration)
        self.mean_pas_probs: torch.Tensor | None = None
        self.mean_log1p_mu: torch.Tensor | None = None

    def fit(self, train_ds: FactorizedMammaryDataset) -> "ZeroDeltaBaseline":
        y_pas = train_ds.pas_counts.cpu().to(torch.float32)
        m_pas = train_ds.pas_reliable_mask.cpu().to(torch.bool)
        g_mask = train_ds.gene_eval_mask.cpu().to(torch.bool)
        idx_g = train_ds.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = train_ds.gene_log1p_cp10k.shape[1]

        # Sum reliable PAS counts across training samples observed for each gene
        active_site = m_pas & g_mask[:, idx_g]
        y_sum = torch.where(active_site, y_pas.clamp(min=0.0), torch.zeros_like(y_pas)).sum(dim=0)
        g_sum = torch.zeros((n_genes,), dtype=torch.float32)
        g_sum.index_add_(0, idx_g, y_sum)

        # Fallback to uniform per-gene simplex when a gene has zero training counts (e.g., gene_holdout)
        k_per_gene = torch.zeros((n_genes,), dtype=torch.float32)
        k_per_gene.index_add_(0, idx_g, torch.ones_like(y_sum))
        uniform_p = 1.0 / k_per_gene[idx_g].clamp(min=1.0)
        has_obs = g_sum[idx_g] > 0.0
        self.mean_pas_probs = torch.where(has_obs, y_sum / g_sum[idx_g].clamp(min=1.0), uniform_p)

        # Mean expression rate (CP10k) per gene (fallback to global training mean for unseen genes)
        g_abund = train_ds.gene_abundance_eval_mask.cpu().to(torch.bool)
        g_count = g_abund.to(torch.float32).sum(dim=0)
        g_expr_sum = (train_ds.gene_log1p_cp10k.cpu() * g_abund.to(torch.float32)).sum(dim=0)
        global_mean = float(g_expr_sum.sum() / g_count.sum().clamp(min=1.0))
        self.mean_log1p_mu = torch.where(g_count > 0.0, g_expr_sum / g_count.clamp(min=1.0), torch.full((n_genes,), global_mean))
        return self

    def predict(self, ds: FactorizedMammaryDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mean_pas_probs is None or self.mean_log1p_mu is None:
            raise RuntimeError("ZeroDeltaBaseline must be fit before calling predict().")
        n = len(ds)
        idx_g = ds.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = self.mean_log1p_mu.shape[0]
        logits_const = torch.log(self.mean_pas_probs.clamp(min=1e-6)).unsqueeze(0).expand(n, -1)
        total_conc = torch.full((n, n_genes), self.default_concentration, dtype=torch.float32)
        alpha, probs = compute_masked_simplex_with_concentration(
            logits_const, total_conc, idx_g, ds.pas_reliable_mask.cpu(), min_concentration=0.05
        )
        exposure = (ds.total_umi_per_sample.cpu().view(n, 1) / 1e4).clamp(min=1e-6)
        mu_raw = torch.expm1(self.mean_log1p_mu.unsqueeze(0).expand(n, -1).clamp(max=15.0)) * exposure
        log1p_mu = torch.log1p(mu_raw)
        return probs, alpha, log1p_mu


class RidgeRegressionBaseline:
    """Baseline 2: Closed-form L2-regularized linear Ridge mapping [s_c, r_c] -> PAS logits & log1p_mu."""

    def __init__(self, alpha: float = 10.0, default_concentration: float = 15.0) -> None:
        self.alpha = float(alpha)
        self.default_concentration = float(default_concentration)
        self.x_mean: torch.Tensor | None = None
        self.x_std: torch.Tensor | None = None
        self.w_pas: torch.Tensor | None = None
        self.b_pas: torch.Tensor | None = None
        self.w_gene: torch.Tensor | None = None
        self.b_gene: torch.Tensor | None = None
        self.fallback_probs: torch.Tensor | None = None
        self.fallback_expr: float = 0.0

    def _features(self, ds: FactorizedMammaryDataset) -> torch.Tensor:
        return torch.cat([ds.state_vectors.cpu(), ds.regulator_dosage.cpu()], dim=-1).to(torch.float32)

    def fit(self, train_ds: FactorizedMammaryDataset) -> "RidgeRegressionBaseline":
        x = self._features(train_ds)
        self.x_mean = x.mean(dim=0, keepdim=True)
        self.x_std = x.std(dim=0, keepdim=True).clamp(min=1e-4)
        x_norm = (x - self.x_mean) / self.x_std

        n_samp, d_in = x_norm.shape
        x_aug = torch.cat([x_norm, torch.ones((n_samp, 1), dtype=torch.float32)], dim=-1)  # [N, D+1]
        reg = torch.eye(d_in + 1, dtype=torch.float32) * self.alpha
        reg[-1, -1] = 0.0  # Do not penalize intercept

        y_pas = train_ds.pas_counts.cpu().to(torch.float32)
        m_pas = train_ds.pas_reliable_mask.cpu().to(torch.bool)
        g_mask = train_ds.gene_eval_mask.cpu().to(torch.bool)
        idx_g = train_ds.pas_to_gene_idx.cpu().to(torch.long)
        n_genes = train_ds.gene_log1p_cp10k.shape[1]

        # Center log counts within each reliably observed training simplex. A shared
        # row mean would make the fitted targets depend on held-out genes' counts.
        y_rel = torch.where(m_pas, y_pas.clamp(min=0.0), torch.zeros_like(y_pas))
        Y_g = torch.zeros((n_samp, n_genes), dtype=torch.float32)
        Y_g.index_add_(1, idx_g, y_rel)
        pas_valid = m_pas & g_mask[:, idx_g] & (Y_g[:, idx_g] >= 1.0)
        log_counts = torch.log(y_rel + 0.5)
        log_sum = torch.zeros_like(Y_g).index_add_(1, idx_g, log_counts.masked_fill(~pas_valid, 0))
        log_count = torch.zeros_like(Y_g).index_add_(1, idx_g, pas_valid.to(torch.float32))
        log_mean = log_sum / log_count.clamp_min(1.0)
        pas_target_logits = log_counts - log_mean[:, idx_g]

        # Solve per-PAS Ridge weighted by reliable mask
        n_pas = y_pas.shape[1]
        w_pas = torch.zeros((d_in, n_pas), dtype=torch.float32)
        b_pas = torch.zeros((n_pas,), dtype=torch.float32)
        for p_idx in range(n_pas):
            rows = pas_valid[:, p_idx]
            if int(rows.sum()) < 2:
                continue
            xa = x_aug[rows]
            yt = pas_target_logits[rows, p_idx]
            sol = torch.linalg.solve(xa.T @ xa + reg, xa.T @ yt)
            w_pas[:, p_idx] = sol[:-1]
            b_pas[p_idx] = sol[-1]

        # Solve per-gene Ridge for depth-normalized log1p_cp10k (masked by gene_abundance_eval_mask)
        g_abund = train_ds.gene_abundance_eval_mask.cpu().to(torch.bool)
        tgt_expr = train_ds.gene_log1p_cp10k.cpu().to(torch.float32)
        self.fallback_expr = float(tgt_expr[g_abund].mean().item()) if bool(g_abund.any()) else 0.0
        w_gene = torch.zeros((d_in, n_genes), dtype=torch.float32)
        b_gene = torch.full((n_genes,), self.fallback_expr, dtype=torch.float32)
        for g_idx in range(n_genes):
            rows = g_abund[:, g_idx]
            if int(rows.sum()) < 2:
                continue
            xa = x_aug[rows]
            yt = tgt_expr[rows, g_idx]
            sol = torch.linalg.solve(xa.T @ xa + reg, xa.T @ yt)
            w_gene[:, g_idx] = sol[:-1]
            b_gene[g_idx] = sol[-1]

        self.w_pas = w_pas
        self.b_pas = b_pas
        self.w_gene = w_gene
        self.b_gene = b_gene
        return self

    @torch.no_grad()
    def predict(self, ds: FactorizedMammaryDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.x_mean is None or self.x_std is None or self.w_pas is None or self.w_gene is None:
            raise RuntimeError("RidgeRegressionBaseline must be fit before calling predict().")
        x_norm = (self._features(ds) - self.x_mean) / self.x_std
        logits = x_norm @ self.w_pas + self.b_pas.unsqueeze(0)
        idx_g = ds.pas_to_gene_idx.cpu().to(torch.long)
        n_samp = x_norm.shape[0]
        n_genes = ds.gene_log1p_cp10k.shape[1]
        total_conc = torch.full((n_samp, n_genes), self.default_concentration, dtype=torch.float32)
        alpha, probs = compute_masked_simplex_with_concentration(
            logits, total_conc, idx_g, ds.pas_reliable_mask.cpu(), min_concentration=0.05
        )
        log1p_cp10k = (x_norm @ self.w_gene + self.b_gene.unsqueeze(0)).clamp(min=0.0, max=15.0)
        exposure = (ds.total_umi_per_sample.cpu().view(n_samp, 1) / 1e4).clamp(min=1e-6)
        log1p_mu = torch.log1p(torch.expm1(log1p_cp10k) * exposure)
        return probs, alpha, log1p_mu


class NonGraphMLPBaseline(nn.Module):
    """Baseline 3: Edge-free neural MLP conditioned on sample states, dosages, and static node features."""

    def __init__(
        self,
        *,
        state_dim: int,
        n_reg_total: int,
        pas_in_dim: int,
        gene_in_dim: int,
        hidden_channels: int = 64,
        dropout: float = 0.1,
        min_concentration: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.min_concentration = float(min_concentration)

        self.sample_mlp = nn.Sequential(
            nn.Linear(state_dim + n_reg_total, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.GELU(),
        )
        self.pas_node_proj = nn.Sequential(
            nn.Linear(pas_in_dim * 2, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
        )
        self.gene_node_proj = nn.Sequential(
            nn.Linear(gene_in_dim * 2, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
        )
        self.pas_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 1),
        )
        self.gene_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 1),
        )
        self.conc_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels // 2),
            nn.GELU(),
            nn.Linear(self.hidden_channels // 2, 1),
        )
        nn.init.constant_(self.conc_head[-1].bias, 2.0)

    def forward(
        self,
        scaffold: HeteroData,
        batch: FactorizedMammaryBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = batch.state_vectors.device
        bsz = batch.batch_size
        s_in = torch.cat([batch.state_vectors, batch.regulator_dosage], dim=-1)
        h_samp = self.sample_mlp(s_in)  # [B, D]

        px = scaffold["pas"].x.to(dev)
        pm = (~scaffold["pas"].x_missing_mask.to(dev)).to(px.dtype)
        h_pas = self.pas_node_proj(torch.cat([px * pm, pm], dim=-1))  # [N_pas, D]

        gx = scaffold["gene"].x.to(dev)
        gm = (~scaffold["gene"].x_missing_mask.to(dev)).to(gx.dtype)
        h_gene = self.gene_node_proj(torch.cat([gx * gm, gm], dim=-1))  # [N_genes, D]

        n_pas = h_pas.shape[0]
        n_genes = h_gene.shape[0]
        pas_pair = torch.cat([h_samp.unsqueeze(1).expand(-1, n_pas, -1), h_pas.unsqueeze(0).expand(bsz, -1, -1)], dim=-1)
        gene_pair = torch.cat([h_samp.unsqueeze(1).expand(-1, n_genes, -1), h_gene.unsqueeze(0).expand(bsz, -1, -1)], dim=-1)

        logits = self.pas_head(pas_pair).squeeze(-1)
        idx_g = batch.pas_to_gene_idx.to(dev)
        total_conc = F.softplus(self.conc_head(gene_pair).squeeze(-1)) + 1.0
        alpha, pas_probs = compute_masked_simplex_with_concentration(
            logits, total_conc, idx_g, batch.pas_reliable_mask, min_concentration=self.min_concentration
        )
        log1p_cp10k = F.softplus(self.gene_head(gene_pair).squeeze(-1).clamp(min=-15.0, max=15.0))
        exposure = (batch.total_umi_per_sample.to(dev).view(bsz, 1) / 1e4).clamp(min=1e-6)
        log1p_mu_gene = torch.log1p(torch.expm1(log1p_cp10k) * exposure)
        return logits, alpha, pas_probs, log1p_mu_gene


def _train_and_eval_v02_model(
    model_name: str,
    model: UTRNNetV02SimplexModel,
    scaffold: HeteroData,
    train_ds: FactorizedMammaryDataset,
    test_ds: FactorizedMammaryDataset,
    cfg: V02BenchmarkConfig,
    dev: torch.device,
) -> tuple[V02EvalMetrics, list[float]]:
    model = model.to(dev)
    scaffold_dev = scaffold.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = create_factorized_mammary_loader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    loss_history: list[float] = []
    model.train()
    for _ in range(cfg.epochs):
        ep_losses: list[float] = []
        for batch in loader:
            b = batch.to(dev)
            optimizer.zero_grad()
            out = model(
                scaffold_dev,
                b.state_vectors,
                b.regulator_dosage,
                b.pas_to_gene_idx,
                b.pas_relative_pos,
                b.pas_rank_pos,
                b.pas_site_class,
                pas_reliable_mask=b.pas_reliable_mask,
                total_umi_per_sample=b.total_umi_per_sample,
            )
            loss, _ = model.compute_loss(
                out,
                pas_counts=b.pas_counts,
                pas_to_gene_idx=b.pas_to_gene_idx,
                gene_counts=b.gene_counts,
                pas_reliable_mask=b.pas_reliable_mask,
                gene_eval_mask=b.gene_eval_mask,
                gene_abundance_eval_mask=b.gene_abundance_eval_mask,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            ep_losses.append(float(loss.detach().cpu().item()))
        loss_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

    model.eval()
    test_loader = create_factorized_mammary_loader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    probs_all, alpha_all, mu_all = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            b = batch.to(dev)
            out = model(
                scaffold_dev,
                b.state_vectors,
                b.regulator_dosage,
                b.pas_to_gene_idx,
                b.pas_relative_pos,
                b.pas_rank_pos,
                b.pas_site_class,
                pas_reliable_mask=b.pas_reliable_mask,
                total_umi_per_sample=b.total_umi_per_sample,
            )
            probs_all.append(out.pas_probs.cpu())
            alpha_all.append(out.pas_concentrations.cpu())
            mu_all.append(out.log1p_mu_gene.cpu())

    metrics = evaluate_v02_predictions(
        model_name,
        test_ds,
        pas_probs=torch.cat(probs_all, dim=0),
        pas_concentrations=torch.cat(alpha_all, dim=0),
        log1p_mu_gene=torch.cat(mu_all, dim=0),
        min_gene_umi=cfg.min_gene_umi_eval,
    )
    return metrics, loss_history


def _train_and_eval_non_graph_mlp(
    scaffold: HeteroData,
    train_ds: FactorizedMammaryDataset,
    test_ds: FactorizedMammaryDataset,
    cfg: V02BenchmarkConfig,
    dev: torch.device,
) -> tuple[V02EvalMetrics, list[float]]:
    mlp = NonGraphMLPBaseline(
        state_dim=int(train_ds.state_vectors.shape[1]),
        n_reg_total=int(train_ds.regulator_dosage.shape[1]),
        pas_in_dim=int(scaffold["pas"].x.shape[1]),
        gene_in_dim=int(scaffold["gene"].x.shape[1]),
        hidden_channels=cfg.hidden_channels,
        dropout=cfg.dropout,
    ).to(dev)
    scaffold_dev = scaffold.to(dev)
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loader = create_factorized_mammary_loader(train_ds, batch_size=cfg.batch_size, shuffle=True)

    loss_history: list[float] = []
    mlp.train()
    for _ in range(cfg.epochs):
        ep_losses: list[float] = []
        for batch in loader:
            b = batch.to(dev)
            optimizer.zero_grad()
            _, alpha, pas_probs, log1p_mu = mlp(scaffold_dev, b)
            n_genes = log1p_mu.shape[1]
            dm = compute_masked_dirichlet_multinomial_nll(
                alpha, b.pas_counts, b.pas_to_gene_idx, b.pas_reliable_mask, b.gene_eval_mask, n_genes=n_genes
            )
            jsd = compute_masked_simplex_jsd(
                pas_probs, b.pas_counts, b.pas_to_gene_idx, b.pas_reliable_mask, b.gene_eval_mask, n_genes=n_genes, min_gene_umi=20.0
            )
            g_mask = b.gene_abundance_eval_mask if b.gene_abundance_eval_mask is not None else b.gene_eval_mask
            tgt_raw_log1p = torch.log1p(b.gene_counts.clamp(min=0.0))
            expr_loss = F.huber_loss(log1p_mu[g_mask], tgt_raw_log1p[g_mask], delta=1.0) if bool(g_mask.any()) else log1p_mu.sum() * 0.0
            loss = dm + 0.5 * jsd + 4.0 * expr_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), max_norm=2.0)
            optimizer.step()
            ep_losses.append(float(loss.detach().cpu().item()))
        loss_history.append(float(np.mean(ep_losses)) if ep_losses else 0.0)

    mlp.eval()
    test_loader = create_factorized_mammary_loader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    probs_all, alpha_all, mu_all = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            b = batch.to(dev)
            _, alpha, pas_probs, log1p_mu = mlp(scaffold_dev, b)
            probs_all.append(pas_probs.cpu())
            alpha_all.append(alpha.cpu())
            mu_all.append(log1p_mu.cpu())

    metrics = evaluate_v02_predictions(
        "non_graph_mlp",
        test_ds,
        pas_probs=torch.cat(probs_all, dim=0),
        pas_concentrations=torch.cat(alpha_all, dim=0),
        log1p_mu_gene=torch.cat(mu_all, dim=0),
        min_gene_umi=cfg.min_gene_umi_eval,
    )
    return metrics, loss_history


class RandomEdgeControlRunner:
    """Baseline 4: Trains and evaluates `UTRNNetV02SimplexModel` on a randomized-edge cis scaffold."""

    def __init__(self, config: V02BenchmarkConfig | None = None) -> None:
        self.config = config or V02BenchmarkConfig()

    def run(
        self,
        scaffold: HeteroData,
        train_ds: FactorizedMammaryDataset,
        test_ds: FactorizedMammaryDataset,
    ) -> tuple[V02EvalMetrics, list[float]]:
        dev = resolve_device(self.config.device)
        rand_scaffold = _safe_randomize_scaffold(scaffold, seed=self.config.seed + 999)
        set_reproducible_seed(self.config.seed)
        model = UTRNNetV02SimplexModel(
            hidden_channels=self.config.hidden_channels,
            state_dim=int(train_ds.state_vectors.shape[1]),
            num_layers=self.config.num_layers,
            heads=self.config.heads,
            dropout=self.config.dropout,
            couple_utr_abundance=True,
            scaffold_graph=rand_scaffold,
        )
        return _train_and_eval_v02_model(
            "random_edge_control", model, rand_scaffold, train_ds, test_ds, self.config, dev
        )


class NoUTRCouplingAblation:
    """Baseline 5: Ablates UTR-to-abundance coupling (`couple_utr_abundance=False`) on true scaffold."""

    def __init__(self, config: V02BenchmarkConfig | None = None) -> None:
        self.config = config or V02BenchmarkConfig()

    def run(
        self,
        scaffold: HeteroData,
        train_ds: FactorizedMammaryDataset,
        test_ds: FactorizedMammaryDataset,
    ) -> tuple[V02EvalMetrics, list[float]]:
        dev = resolve_device(self.config.device)
        set_reproducible_seed(self.config.seed)
        model = UTRNNetV02SimplexModel(
            hidden_channels=self.config.hidden_channels,
            state_dim=int(train_ds.state_vectors.shape[1]),
            num_layers=self.config.num_layers,
            heads=self.config.heads,
            dropout=self.config.dropout,
            couple_utr_abundance=False,
            scaffold_graph=scaffold,
        )
        return _train_and_eval_v02_model(
            "no_utr_coupling", model, scaffold, train_ds, test_ds, self.config, dev
        )


def run_v02_simplex_benchmark(
    scaffold: HeteroData,
    train_ds: FactorizedMammaryDataset,
    test_ds: FactorizedMammaryDataset,
    config: V02BenchmarkConfig | None = None,
    *,
    output_dir: Path | str | None = None,
) -> V02BenchmarkReport:
    """Run all 5 mandatory baselines/ablations + full `UTRNNetV02SimplexModel` under identical splits."""
    cfg = config or V02BenchmarkConfig()
    dev = resolve_device(cfg.device)
    state_dim = int(train_ds.state_vectors.shape[1])

    metrics_by_model: dict[str, V02EvalMetrics] = {}
    training_losses: dict[str, list[float]] = {}

    # 1. ZeroDeltaBaseline
    zd = ZeroDeltaBaseline().fit(train_ds)
    zd_p, zd_a, zd_m = zd.predict(test_ds)
    metrics_by_model["zero_delta"] = evaluate_v02_predictions(
        "zero_delta", test_ds, pas_probs=zd_p, pas_concentrations=zd_a, log1p_mu_gene=zd_m, min_gene_umi=cfg.min_gene_umi_eval
    )

    # 2. RidgeRegressionBaseline
    ridge = RidgeRegressionBaseline(alpha=cfg.ridge_alpha).fit(train_ds)
    rg_p, rg_a, rg_m = ridge.predict(test_ds)
    metrics_by_model["ridge"] = evaluate_v02_predictions(
        "ridge", test_ds, pas_probs=rg_p, pas_concentrations=rg_a, log1p_mu_gene=rg_m, min_gene_umi=cfg.min_gene_umi_eval
    )

    # 3. NonGraphMLPBaseline
    set_reproducible_seed(cfg.seed)
    mlp_m, mlp_loss = _train_and_eval_non_graph_mlp(scaffold, train_ds, test_ds, cfg, dev)
    metrics_by_model["non_graph_mlp"] = mlp_m
    training_losses["non_graph_mlp"] = mlp_loss

    # 4. RandomEdgeControlRunner
    rand_m, rand_loss = RandomEdgeControlRunner(cfg).run(scaffold, train_ds, test_ds)
    metrics_by_model["random_edge_control"] = rand_m
    training_losses["random_edge_control"] = rand_loss

    # 5. NoUTRCouplingAblation
    nocoup_m, nocoup_loss = NoUTRCouplingAblation(cfg).run(scaffold, train_ds, test_ds)
    metrics_by_model["no_utr_coupling"] = nocoup_m
    training_losses["no_utr_coupling"] = nocoup_loss

    # 6. Full UTRNNetV02SimplexModel
    set_reproducible_seed(cfg.seed)
    full_model = UTRNNetV02SimplexModel(
        hidden_channels=cfg.hidden_channels,
        state_dim=state_dim,
        num_layers=cfg.num_layers,
        heads=cfg.heads,
        dropout=cfg.dropout,
        couple_utr_abundance=True,
        scaffold_graph=scaffold,
    )
    measure_peak = cfg.measure_cuda_peak and dev.type == "cuda"
    if measure_peak:
        torch.cuda.reset_peak_memory_stats(dev)
    full_m, full_loss = _train_and_eval_v02_model(
        "utrnnet_v02_full", full_model, scaffold, train_ds, test_ds, cfg, dev
    )
    metrics_by_model["utrnnet_v02_full"] = full_m
    training_losses["utrnnet_v02_full"] = full_loss

    report = V02BenchmarkReport(
        seed=cfg.seed,
        device=str(dev),
        metrics_by_model=metrics_by_model,
        training_losses=training_losses,
        full_model_peak_cuda_bytes=torch.cuda.max_memory_allocated(dev) if measure_peak else None,
    )
    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "v02_benchmark_report.json").write_text(json.dumps(report.to_dict(), indent=2) + "\n")

    return report
