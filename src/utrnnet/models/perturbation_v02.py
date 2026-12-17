"""Phase 5: Supervised 5-channel biophysical perturbation model with physical aUTR ARE retention gating."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import EDGE_CATEGORIES
from utrnnet.models.simplex_field import (
    UTRNNetV02Output,
    UTRNNetV02SimplexModel,
    compute_active_pas_mask,
    compute_masked_simplex_with_concentration,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.priors.catalog import RBP_PRIOR_REGISTRY, RBPFunctionalClass

BIOPHYSICAL_CHANNEL_NAMES: tuple[str, ...] = (
    "decay_rate",
    "expression_effect",
    "apa_distal_shift",
    "apa_proximal_shift",
    "ipa_suppression",
)


@dataclass(frozen=True)
class CisRegionTopology:
    """Extracted static cis-regulatory topology linking regulators, regions, isoforms, PAS, and genes."""

    n_pas: int
    n_rr: int
    n_genes: int
    n_reg_total: int
    reg_symbols_upper: tuple[str, ...]
    rr_to_reg_ei: torch.Tensor        # [2, E_rb]: (reg_global_idx, rr_idx)
    rr_to_reg_weight: torch.Tensor    # [E_rb]
    iso_to_rr_ei: torch.Tensor        # [2, E_ir]: (pas_idx, rr_idx)
    rr_to_gene_idx: torch.Tensor      # [N_rr]: parent gene index (-1 if unlinked)
    rr_survival_gate: torch.Tensor    # [N_rr]: static survival_probability gate in [0, 1]
    rr_is_autr: torch.Tensor          # [N_rr]: bool tensor for distal aUTR regions
    cpa_to_gene_ei: torch.Tensor      # [2, E_cg]: (cpa_global_idx, gene_idx)
    cpa_to_gene_weight: torch.Tensor  # [E_cg]


@dataclass
class PerturbationV02Output:
    """Structured output of `UTRNNetV02PerturbationModel`."""

    baseline_output: UTRNNetV02Output
    perturbed_output: UTRNNetV02Output
    delta_log1p_mu: torch.Tensor
    delta_pas_probs: torch.Tensor
    delta_pas_logits: torch.Tensor
    delta_apa_metrics: dict[str, torch.Tensor]
    delta_utr_survival: torch.Tensor
    delta_decay_rate: torch.Tensor
    channel_responses: torch.Tensor
    autr_retention_weight: torch.Tensor
    perturbed_regulator_dosage: torch.Tensor


def _extract_upper_regulator_symbols(scaffold: HeteroData) -> tuple[str, ...]:
    """Return canonical uppercase symbols ordered `[regulator..., cpa_factor...]`."""
    out: list[str] = []
    for nt, attr_candidates in (
        ("regulator", ("human_symbols", "regulator_symbols", "gene_symbols", "mouse_symbols")),
        ("cpa_factor", ("human_symbols", "cpa_symbols", "gene_symbols", "mouse_symbols")),
    ):
        if nt not in scaffold.node_types or scaffold[nt].x.shape[0] == 0:
            continue
        store = scaffold[nt]
        n_nodes = int(store.x.shape[0])
        chosen: list[str] | None = None
        for attr in attr_candidates:
            vals = getattr(store, attr, None)
            if vals is not None and len(vals) == n_nodes:
                chosen = [str(v).strip().upper() for v in vals]
                break
        if chosen is None:
            chosen = [str(v).strip().upper() for v in getattr(store, "node_ids", [f"{nt}_{i}" for i in range(n_nodes)])]
        out.extend(chosen)
    return tuple(out)


def _edge_prior_weight(estore: Any) -> torch.Tensor:
    ea = estore.edge_attr
    em = estore.edge_attr_missing_mask
    n_e = int(estore.edge_index.shape[1])
    if n_e == 0:
        return torch.zeros((0,), dtype=torch.float32, device=ea.device)
    half = torch.full((n_e,), 0.5, dtype=ea.dtype, device=ea.device)
    prior = torch.where(~em[:, 0], ea[:, 0], half)
    if ea.shape[1] > 2:
        ev = torch.where(~em[:, 2], ea[:, 2], half)
    else:
        ev = half
    return torch.clamp(prior * ev, min=0.05, max=1.0).to(torch.float32)


def extract_cis_region_topology(
    scaffold: HeteroData,
    pas_to_gene_idx: torch.Tensor | None = None,
) -> CisRegionTopology:
    """Extract mechanistic cis-region topology from `HeteroData` without global co-expression shortcuts."""
    n_pas = int(scaffold["pas"].x.shape[0]) if "pas" in scaffold.node_types else 0
    n_rr = int(scaffold["regulatory_region"].x.shape[0]) if "regulatory_region" in scaffold.node_types else 0
    n_genes = int(scaffold["gene"].x.shape[0]) if "gene" in scaffold.node_types else 0
    n_rbp = int(scaffold["regulator"].x.shape[0]) if "regulator" in scaffold.node_types else 0
    n_cpa = int(scaffold["cpa_factor"].x.shape[0]) if "cpa_factor" in scaffold.node_types else 0
    n_reg_total = n_rbp + n_cpa
    reg_symbols = _extract_upper_regulator_symbols(scaffold)

    if pas_to_gene_idx is not None:
        p2g = pas_to_gene_idx.detach().cpu().to(torch.long)
    elif "pas" in scaffold.node_types and hasattr(scaffold["pas"], "pas_to_gene_idx"):
        p2g = scaffold["pas"].pas_to_gene_idx.detach().cpu().to(torch.long)
    elif ("gene", "has_pas", "pas") in scaffold.edge_types:
        gp_ei = scaffold[("gene", "has_pas", "pas")].edge_index.detach().cpu()
        p2g = torch.full((n_pas,), -1, dtype=torch.long)
        p2g[gp_ei[1]] = gp_ei[0]
    else:
        p2g = torch.full((n_pas,), -1, dtype=torch.long)

    # 1. regulatory_region <-> regulator binding edges
    etype_rb = ("regulator", "rev_candidate_binding", "regulatory_region")
    etype_br = ("regulatory_region", "candidate_binding", "regulator")
    if etype_rb in scaffold.edge_types and scaffold[etype_rb].edge_index.numel() > 0:
        rb_store = scaffold[etype_rb]
        rb_ei = rb_store.edge_index.detach().cpu().to(torch.long)
        rb_w = _edge_prior_weight(rb_store).detach().cpu()
    elif etype_br in scaffold.edge_types and scaffold[etype_br].edge_index.numel() > 0:
        br_store = scaffold[etype_br]
        br_ei = br_store.edge_index.detach().cpu().to(torch.long)
        rb_ei = torch.stack([br_ei[1], br_ei[0]], dim=0)
        rb_w = _edge_prior_weight(br_store).detach().cpu()
    else:
        rb_ei = torch.zeros((2, 0), dtype=torch.long)
        rb_w = torch.zeros((0,), dtype=torch.float32)

    # 2. pas <-> utr_isoform <-> regulatory_region containment edges
    etype_ip = ("utr_isoform", "rev_defines_isoform", "pas")
    etype_ir = ("utr_isoform", "contains_site", "regulatory_region")
    if (
        etype_ip in scaffold.edge_types
        and etype_ir in scaffold.edge_types
        and scaffold[etype_ip].edge_index.numel() > 0
        and scaffold[etype_ir].edge_index.numel() > 0
    ):
        ip_ei = scaffold[etype_ip].edge_index.detach().cpu().to(torch.long)
        ir_ei = scaffold[etype_ir].edge_index.detach().cpu().to(torch.long)
        iso_to_pas: dict[int, int] = {}
        for iso_i, pas_i in zip(ip_ei[0].tolist(), ip_ei[1].tolist()):
            iso_to_pas[int(iso_i)] = int(pas_i)

        pairs: set[tuple[int, int]] = set()
        for iso_i, rr_i in zip(ir_ei[0].tolist(), ir_ei[1].tolist()):
            pas_i = iso_to_pas.get(int(iso_i))
            if pas_i is not None:
                pairs.add((pas_i, int(rr_i)))
        if pairs:
            sorted_pairs = sorted(pairs)
            iso_to_rr_ei = torch.tensor(
                [[p for p, _ in sorted_pairs], [r for _, r in sorted_pairs]],
                dtype=torch.long,
            )
        else:
            iso_to_rr_ei = torch.zeros((2, 0), dtype=torch.long)
    elif n_pas > 0 and n_pas == n_rr:
        ar = torch.arange(n_pas, dtype=torch.long)
        iso_to_rr_ei = torch.stack([ar, ar], dim=0)
    else:
        iso_to_rr_ei = torch.zeros((2, 0), dtype=torch.long)

    # Map each regulatory_region to its parent gene via PAS linkage
    rr_to_gene = torch.full((n_rr,), -1, dtype=torch.long)
    if iso_to_rr_ei.numel() > 0 and p2g.numel() > 0:
        rr_to_gene[iso_to_rr_ei[1]] = p2g[iso_to_rr_ei[0]]

    # 3. Physical survival_probability and aUTR annotations on regulatory_region
    if n_rr > 0 and "regulatory_region" in scaffold.node_types:
        rr_x = scaffold["regulatory_region"].x.detach().cpu().to(torch.float32)
        rr_miss = scaffold["regulatory_region"].x_missing_mask.detach().cpu().to(torch.bool)
        rr_is_autr = rr_x[:, 4] > 0.5
        surv_obs = ~rr_miss[:, 3]
        rr_survival_gate = torch.where(
            surv_obs,
            rr_x[:, 3].clamp(0.0, 1.0),
            torch.ones((n_rr,), dtype=torch.float32),
        )
    else:
        rr_is_autr = torch.zeros((n_rr,), dtype=torch.bool)
        rr_survival_gate = torch.ones((n_rr,), dtype=torch.float32)

    # 4. cpa_factor -> modulates_apa -> gene edges (exclude AUBPs so they act strictly via cis ARE retention)
    etype_cg = ("cpa_factor", "modulates_apa", "gene")
    if etype_cg in scaffold.edge_types and scaffold[etype_cg].edge_index.numel() > 0:
        cg_store = scaffold[etype_cg]
        cg_ei_raw = cg_store.edge_index.detach().cpu().to(torch.long)
        cg_w_raw = _edge_prior_weight(cg_store).detach().cpu()

        cpa_store = scaffold["cpa_factor"] if "cpa_factor" in scaffold.node_types else None
        cpa_fcls = list(getattr(cpa_store, "functional_classes", [])) if cpa_store is not None else []
        aubp_cpa_local: set[int] = set()
        for local_i in range(n_cpa):
            sym_u = reg_symbols[n_rbp + local_i] if (n_rbp + local_i) < len(reg_symbols) else ""
            fcls = str(cpa_fcls[local_i]).upper() if local_i < len(cpa_fcls) else ""
            is_aubp_cls = fcls.startswith("AUBP")
            rec = RBP_PRIOR_REGISTRY.get(sym_u)
            is_aubp_reg = rec is not None and rec.functional_class in (
                RBPFunctionalClass.AUBP_STABILIZING,
                RBPFunctionalClass.AUBP_DESTABILIZING,
            )
            if is_aubp_cls or is_aubp_reg:
                aubp_cpa_local.add(local_i)

        if aubp_cpa_local:
            keep = torch.tensor(
                [int(ci) not in aubp_cpa_local for ci in cg_ei_raw[0].tolist()],
                dtype=torch.bool,
            )
            cg_ei_raw = cg_ei_raw[:, keep]
            cg_w_raw = cg_w_raw[keep]

        cpa_to_gene_ei = torch.stack([cg_ei_raw[0] + n_rbp, cg_ei_raw[1]], dim=0)
        cpa_to_gene_weight = cg_w_raw
    else:
        cpa_to_gene_ei = torch.zeros((2, 0), dtype=torch.long)
        cpa_to_gene_weight = torch.zeros((0,), dtype=torch.float32)

    return CisRegionTopology(
        n_pas=n_pas,
        n_rr=n_rr,
        n_genes=n_genes,
        n_reg_total=n_reg_total,
        reg_symbols_upper=reg_symbols,
        rr_to_reg_ei=rb_ei,
        rr_to_reg_weight=rb_w,
        iso_to_rr_ei=iso_to_rr_ei,
        rr_to_gene_idx=rr_to_gene,
        rr_survival_gate=rr_survival_gate,
        rr_is_autr=rr_is_autr,
        cpa_to_gene_ei=cpa_to_gene_ei,
        cpa_to_gene_weight=cpa_to_gene_weight,
    )


def compute_physical_region_retention(
    pas_probs: torch.Tensor,  # [B, N_pas]
    iso_to_rr_ei: torch.Tensor,  # [2, E_ir]
    n_rr: int,
    rr_survival_gate: torch.Tensor | None = None,  # [N_rr]
) -> torch.Tensor:
    """Compute physical retention `G[b, r]` of each cis regulatory region given isoform simplex `pas_probs`."""
    bsz = pas_probs.shape[0]
    dev = pas_probs.device
    dt = pas_probs.dtype
    if n_rr == 0:
        return torch.zeros((bsz, 0), device=dev, dtype=dt)

    retention = torch.zeros((bsz, n_rr), device=dev, dtype=dt)
    if iso_to_rr_ei.numel() > 0:
        ei = iso_to_rr_ei.to(device=dev, dtype=torch.long)
        retention.index_add_(1, ei[1], pas_probs[:, ei[0]])
    retention = retention.clamp(0.0, 1.0)
    if rr_survival_gate is not None and rr_survival_gate.numel() == n_rr:
        retention = retention * rr_survival_gate.to(device=dev, dtype=dt).unsqueeze(0)
    return retention


def compute_cis_apa_and_aubp_drives(
    delta_v: torch.Tensor,  # [B, R, 5]
    topo: CisRegionTopology,
    pas_to_gene_idx: torch.Tensor,  # [N_pas]
    n_genes: int,
    n_pas: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mechanistic cis-region APA/IPA drive `[B, N_pas, 3]` and AUBP drive `[B, N_rr]`."""
    bsz = delta_v.shape[0]
    dev = delta_v.device
    dt = delta_v.dtype
    n_rr = topo.n_rr
    idx_g = pas_to_gene_idx.to(device=dev, dtype=torch.long)

    rr_apa_drive = torch.zeros((bsz, n_rr, 3), device=dev, dtype=dt)
    rr_aubp_drive = torch.zeros((bsz, n_rr), device=dev, dtype=dt)
    if topo.rr_to_reg_ei.numel() > 0 and n_rr > 0:
        rb_ei = topo.rr_to_reg_ei.to(dev)
        rb_w = topo.rr_to_reg_weight.to(dev, dtype=dt)
        reg_i, rr_i = rb_ei[0], rb_ei[1]

        deg_rr = torch.zeros((n_rr,), device=dev, dtype=dt)
        deg_rr.index_add_(0, rr_i, rb_w)
        deg_rr_safe = torch.sqrt(deg_rr.clamp(min=1.0))

        rr_apa_drive.index_add_(1, rr_i, delta_v[:, reg_i, 2:5] * rb_w.view(1, -1, 1))
        rr_apa_drive = rr_apa_drive / deg_rr_safe.view(1, n_rr, 1)

        # For distal aUTR regions, zero out survival_probability=0 regions
        surv_gate_rr = topo.rr_survival_gate.to(dev, dtype=dt)
        autr_mask = topo.rr_is_autr.to(dev)
        apa_rr_gate = torch.where(autr_mask, (surv_gate_rr > 0.0).to(dt), torch.ones_like(surv_gate_rr))
        rr_apa_drive = rr_apa_drive * apa_rr_gate.view(1, n_rr, 1)

        # Channel 0 (decay_rate > 0 destabilizes) and Channel 1 (expression_effect > 0 stabilizes)
        reg_decay_scalar = 0.5 * (delta_v[:, reg_i, 0] - delta_v[:, reg_i, 1])
        rr_aubp_drive.index_add_(1, rr_i, reg_decay_scalar * rb_w.unsqueeze(0))
        rr_aubp_drive = rr_aubp_drive / deg_rr_safe.unsqueeze(0)

    pas_rbp_drive = torch.zeros((bsz, n_pas, 3), device=dev, dtype=dt)
    if topo.iso_to_rr_ei.numel() > 0 and n_pas > 0 and n_rr > 0:
        ir_ei = topo.iso_to_rr_ei.to(dev)
        pas_i, rr_i = ir_ei[0], ir_ei[1]
        pas_rbp_drive.index_add_(1, pas_i, rr_apa_drive[:, rr_i, :])
        deg_ir = torch.zeros((n_pas,), device=dev, dtype=dt)
        deg_ir.index_add_(0, pas_i, torch.ones((ir_ei.shape[1],), device=dev, dtype=dt))
        pas_rbp_drive = pas_rbp_drive / deg_ir.clamp(min=1.0).view(1, n_pas, 1)

    gene_cpa_drive = torch.zeros((bsz, n_genes, 3), device=dev, dtype=dt)
    if topo.cpa_to_gene_ei.numel() > 0 and n_genes > 0:
        cg_ei = topo.cpa_to_gene_ei.to(dev)
        cg_w = topo.cpa_to_gene_weight.to(dev, dtype=dt)
        cpa_i, g_i = cg_ei[0], cg_ei[1]
        gene_cpa_drive.index_add_(1, g_i, delta_v[:, cpa_i, 2:5] * cg_w.view(1, -1, 1))
        deg_cg = torch.zeros((n_genes,), device=dev, dtype=dt)
        deg_cg.index_add_(0, g_i, cg_w)
        gene_cpa_drive = gene_cpa_drive / torch.sqrt(deg_cg.clamp(min=1.0)).view(1, n_genes, 1)

    pas_apa_drive = pas_rbp_drive + gene_cpa_drive[:, idx_g, :]
    return pas_apa_drive, rr_aubp_drive


def find_regulator_indices(scaffold: HeteroData, symbol: str) -> list[int]:
    """Return all global regulator/CPA indices matching `symbol` (case-insensitive)."""
    target = str(symbol).strip().upper()
    symbols = _extract_upper_regulator_symbols(scaffold)
    return [idx for idx, s in enumerate(symbols) if s == target]


def build_perturbation_dosage(
    base_dosage: torch.Tensor,
    scaffold: HeteroData,
    perturbations: dict[str, float],
    *,
    mode: str = "multiplier",
) -> torch.Tensor:
    """Construct `pert_dosage` from `base_dosage` for named regulators.

    Modes:
    - `'multiplier'`: sets `pert[:, idx] = base[:, idx] * factor` (e.g., `0.0` for full knockdown, `2.0` for OE).
    - `'delta'`: sets `pert[:, idx] = (base[:, idx] + delta).clamp(min=0.0)`.
    """
    pert = base_dosage.clone()
    for sym, val in perturbations.items():
        idxs = find_regulator_indices(scaffold, sym)
        if not idxs:
            raise KeyError(f"Regulator {sym!r} not found in scaffold regulator/cpa_factor nodes.")
        for idx in idxs:
            if mode == "multiplier":
                pert[:, idx] = (base_dosage[:, idx] * float(val)).clamp(min=0.0)
            elif mode == "delta":
                pert[:, idx] = (base_dosage[:, idx] + float(val)).clamp(min=0.0)
            else:
                raise ValueError(f"Unsupported mode={mode!r}; expected 'multiplier' or 'delta'.")
    return pert


class BiophysicalPerturbationHead(nn.Module):
    """Mechanistic 5-channel perturbation head gated by physical cis-region ARE retention."""

    def __init__(
        self,
        hidden_channels: int = 64,
        state_dim: int = 16,
        min_concentration: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.state_dim = int(state_dim)
        self.min_concentration = float(min_concentration)

        # Positive calibrated scales for all 5 biophysical channels:
        # (decay_rate, expression_effect, apa_distal_shift, apa_proximal_shift, ipa_suppression)
        self.raw_channel_scales = nn.Parameter(torch.zeros(5, dtype=torch.float32))

        self.apa_sens_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels * 2 + self.state_dim + 2, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 3),
        )
        nn.init.zeros_(self.apa_sens_mlp[-1].weight)
        nn.init.zeros_(self.apa_sens_mlp[-1].bias)

        self.aubp_sens_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels + self.state_dim + 2, max(16, self.hidden_channels // 2)),
            nn.GELU(),
            nn.Linear(max(16, self.hidden_channels // 2), 1),
        )
        nn.init.zeros_(self.aubp_sens_mlp[-1].weight)
        nn.init.zeros_(self.aubp_sens_mlp[-1].bias)

        self.ipa_loss_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels + self.state_dim + 1, max(16, self.hidden_channels // 2)),
            nn.GELU(),
            nn.Linear(max(16, self.hidden_channels // 2), 1),
        )
        nn.init.zeros_(self.ipa_loss_mlp[-1].weight)
        nn.init.zeros_(self.ipa_loss_mlp[-1].bias)

        self.raw_ipa_decay_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(
        self,
        *,
        z_gene: torch.Tensor,
        z_pas: torch.Tensor,
        z_rr: torch.Tensor,
        state_vectors: torch.Tensor,
        base_out: UTRNNetV02Output,
        base_regulator_dosage: torch.Tensor,
        pert_regulator_dosage: torch.Tensor,
        v_intrinsic: torch.Tensor,
        topo: CisRegionTopology,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
    ) -> PerturbationV02Output:
        bsz, n_genes, _ = z_gene.shape
        n_pas = z_pas.shape[1]
        n_rr = topo.n_rr
        dev = z_gene.device
        dt = z_gene.dtype

        idx_g = pas_to_gene_idx.to(device=dev, dtype=torch.long)
        r_pos = pas_relative_pos.to(device=dev, dtype=dt)
        s_cls = pas_site_class.to(device=dev, dtype=torch.long)
        is_ipa = (s_cls == 1).to(dt)
        is_non_ipa = (s_cls != 1).to(dt)

        scales = F.softplus(self.raw_channel_scales) + 0.1  # [5], strictly positive
        delta_r = (pert_regulator_dosage.to(dev, dtype=dt) - base_regulator_dosage.to(dev, dtype=dt))  # [B, R]
        v_scaled = v_intrinsic.to(dev, dtype=dt) * scales.unsqueeze(0)  # [R, 5]
        delta_v = delta_r.unsqueeze(-1) * v_scaled.unsqueeze(0)  # [B, R, 5]

        # ------------------------------------------------------------------
        # 1. Mechanistic APA & IPA Simplex Shift (channels 2, 3, 4)
        # ------------------------------------------------------------------
        pas_apa_drive, rr_aubp_drive = compute_cis_apa_and_aubp_drives(
            delta_v, topo, idx_g, n_genes=n_genes, n_pas=n_pas
        )

        # Positive learned per-PAS sensitivity conditioned on (z_pas, z_gene, state_vectors, rel_pos, is_ipa)
        s_pas = state_vectors.unsqueeze(1).expand(-1, n_pas, -1)
        apa_feat = torch.cat(
            [
                z_pas,
                z_gene[:, idx_g, :],
                s_pas,
                r_pos.view(1, n_pas, 1).expand(bsz, -1, -1),
                is_ipa.view(1, n_pas, 1).expand(bsz, -1, -1),
            ],
            dim=-1,
        )
        apa_sens = F.softplus(self.apa_sens_mlp(apa_feat)) + 0.5  # [B, N_pas, 3], strictly > 0.5

        dist_w = (is_non_ipa * r_pos).unsqueeze(0)
        prox_w = (is_non_ipa * (1.0 - r_pos)).unsqueeze(0)
        ipa_w = is_ipa.unsqueeze(0)

        delta_pas_logits = (
            dist_w * apa_sens[:, :, 0] * pas_apa_drive[:, :, 0]
            + prox_w * apa_sens[:, :, 1] * pas_apa_drive[:, :, 1]
            - ipa_w * apa_sens[:, :, 2] * pas_apa_drive[:, :, 2]
        )
        pert_pas_logits = base_out.pas_logits + delta_pas_logits

        # Recover exact baseline total_conc (subtracting active min_concentration offsets) for zero-perturbation identity
        active_mask = compute_active_pas_mask(
            pas_reliable_mask, idx_g, n_genes, bsz=bsz, n_pas=n_pas, device=dev
        )
        n_active_g = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        n_active_g.index_add_(1, idx_g, active_mask.to(dt))
        alpha_gene_sum = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        alpha_gene_sum.index_add_(1, idx_g, base_out.pas_concentrations)
        base_total_conc = (alpha_gene_sum - n_active_g * self.min_concentration).clamp(min=1e-6)
        pert_alpha, pert_pas_probs = compute_masked_simplex_with_concentration(
            pert_pas_logits,
            base_total_conc,
            idx_g,
            pas_reliable_mask,
            min_concentration=self.min_concentration,
        )
        pert_apa_metrics = derive_apa_metrics_from_simplex_torch(
            pert_pas_probs, idx_g, pas_rank_pos, r_pos, s_cls, n_genes=n_genes
        )

        # ------------------------------------------------------------------
        # 2. Physical Retention-Gated AUBP Decay & Rescue (channels 0 & 1)
        # ------------------------------------------------------------------
        base_retention_rr = compute_physical_region_retention(
            base_out.pas_probs,
            topo.iso_to_rr_ei,
            n_rr,
            topo.rr_survival_gate,
        )  # [B, N_rr]

        if n_rr > 0:
            s_rr = state_vectors.unsqueeze(1).expand(-1, n_rr, -1)
            is_autr_f = topo.rr_is_autr.to(dev, dtype=dt).view(1, n_rr, 1).expand(bsz, -1, -1)
            aubp_feat = torch.cat([z_rr, s_rr, base_retention_rr.unsqueeze(-1), is_autr_f], dim=-1)
            aubp_sens = F.softplus(self.aubp_sens_mlp(aubp_feat)).squeeze(-1) + 0.5  # [B, N_rr]
        else:
            aubp_sens = torch.zeros((bsz, 0), device=dev, dtype=dt)

        # Strict physical retention gate: zero sensitivity when distal aUTR is not retained or survival_prob=0
        delta_decay_rr = base_retention_rr * aubp_sens * rr_aubp_drive  # [B, N_rr]
        delta_surv_rr = -delta_decay_rr

        delta_aubp_surv_gene = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        delta_aubp_decay_gene = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        valid_rr = topo.rr_to_gene_idx.to(dev) >= 0
        if bool(valid_rr.any()):
            rr_g = topo.rr_to_gene_idx.to(dev)[valid_rr]
            delta_aubp_surv_gene.index_add_(1, rr_g, delta_surv_rr[:, valid_rr])
            delta_aubp_decay_gene.index_add_(1, rr_g, delta_decay_rr[:, valid_rr])

        # ------------------------------------------------------------------
        # 3. IPA Truncation Penalty & Isoform-Shift Survival Coupling (channel 4)
        # ------------------------------------------------------------------
        # Indirect stability shift from APA redistribution across baseline PAS survival scores
        pas_base_psi = base_out.psi_aubp_pas + base_out.psi_ipa_pas
        delta_pas_probs = pert_pas_probs - base_out.pas_probs
        delta_iso_shift_surv = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        delta_iso_shift_surv.index_add_(1, idx_g, delta_pas_probs * pas_base_psi)

        # Direct IPA truncation loss when telescripting (Snrnp70/Pabpn1) is lost
        ipa_feat = torch.cat([z_pas, s_pas, is_ipa.view(1, n_pas, 1).expand(bsz, -1, -1)], dim=-1)
        ipa_sens = F.softplus(self.ipa_loss_mlp(ipa_feat)).squeeze(-1) + 0.5  # [B, N_pas]
        delta_ipa_drive_pas = is_ipa.unsqueeze(0) * pas_apa_drive[:, :, 2]  # < 0 under Snrnp70/Pabpn1 KD
        # Positive delta_ipa_frac combined with negative ipa_suppression drive reduces full-length survival
        delta_ipa_frac_gene = pert_apa_metrics["ipa_fraction"] - base_out.apa_metrics["ipa_fraction"]
        ipa_trunc_pas = pert_pas_probs * ipa_sens * torch.clamp(delta_ipa_drive_pas, max=0.0)
        delta_ipa_surv_gene = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        delta_ipa_surv_gene.index_add_(1, idx_g, ipa_trunc_pas)
        delta_ipa_surv_gene = delta_ipa_surv_gene - (F.softplus(self.raw_ipa_decay_scale) + 0.3) * torch.clamp(
            delta_ipa_frac_gene, min=0.0
        )

        # Total post-transcriptional UTR/IPA survival & abundance update
        delta_utr_survival = delta_aubp_surv_gene + delta_iso_shift_surv + delta_ipa_surv_gene
        pert_utr_survival = base_out.utr_survival_gene + delta_utr_survival
        delta_decay_rate = delta_aubp_decay_gene + 0.25 * torch.clamp(delta_ipa_frac_gene, min=0.0)

        if total_umi_per_sample is not None:
            exposure = (total_umi_per_sample.to(device=dev, dtype=dt).view(bsz, 1) / 1e4).clamp(min=1e-6)
        else:
            exposure = torch.ones((bsz, 1), device=dev, dtype=dt)

        pert_eta = (base_out.tx_drive + pert_utr_survival).clamp(min=-15.0, max=15.0)
        pert_log1p_mu_cp10k = F.softplus(pert_eta)
        pert_mu_cp10k = torch.expm1(pert_log1p_mu_cp10k)
        pert_mu_gene = pert_mu_cp10k * exposure
        pert_log1p_mu_gene = torch.log1p(pert_mu_gene)
        pert_mu_isoform = pert_mu_gene[:, idx_g] * pert_pas_probs
        pert_log1p_mu_isoform = torch.log1p(pert_mu_isoform)

        pert_out = UTRNNetV02Output(
            pas_logits=pert_pas_logits,
            pas_concentrations=pert_alpha,
            pas_probs=pert_pas_probs,
            log1p_mu_gene=pert_log1p_mu_gene,
            log1p_mu_cp10k=pert_log1p_mu_cp10k,
            mu_gene=pert_mu_gene,
            mu_isoform=pert_mu_isoform,
            log1p_mu_isoform=pert_log1p_mu_isoform,
            tx_drive=base_out.tx_drive,
            utr_survival_gene=pert_utr_survival,
            psi_aubp_pas=base_out.psi_aubp_pas,
            psi_ipa_pas=base_out.psi_ipa_pas,
            apa_metrics=pert_apa_metrics,
        )

        delta_log1p_mu = pert_log1p_mu_cp10k - base_out.log1p_mu_cp10k
        delta_apa = {
            k: pert_apa_metrics[k] - base_out.apa_metrics[k]
            for k in base_out.apa_metrics
        }

        # Aggregate gene-level physical retention of aUTR regions (or total active regions)
        autr_retention_gene = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        if bool(valid_rr.any()):
            autr_valid = valid_rr & topo.rr_is_autr.to(dev)
            if bool(autr_valid.any()):
                autr_retention_gene.index_add_(1, topo.rr_to_gene_idx.to(dev)[autr_valid], base_retention_rr[:, autr_valid])
            else:
                autr_retention_gene.index_add_(1, topo.rr_to_gene_idx.to(dev)[valid_rr], base_retention_rr[:, valid_rr])

        # 5-channel gene-level summary matching BIOPHYSICAL_CHANNEL_NAMES
        channel_responses = torch.stack(
            [
                delta_decay_rate,
                delta_log1p_mu,
                delta_apa["shortening_index"],
                -delta_apa["shortening_index"],
                -delta_apa["ipa_fraction"],
            ],
            dim=-1,
        )

        return PerturbationV02Output(
            baseline_output=base_out,
            perturbed_output=pert_out,
            delta_log1p_mu=delta_log1p_mu,
            delta_pas_probs=delta_pas_probs,
            delta_pas_logits=delta_pas_logits,
            delta_apa_metrics=delta_apa,
            delta_utr_survival=delta_utr_survival,
            delta_decay_rate=delta_decay_rate,
            channel_responses=channel_responses,
            autr_retention_weight=autr_retention_gene,
            perturbed_regulator_dosage=pert_regulator_dosage,
        )


class UTRNNetV02PerturbationModel(nn.Module):
    """End-to-end Phase 5 perturbation model combining `UTRNNetV02SimplexModel` with 5-channel gated head."""

    def __init__(
        self,
        *,
        simplex_model: UTRNNetV02SimplexModel | None = None,
        hidden_channels: int = 64,
        state_dim: int = 16,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        min_concentration: float = 0.05,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        scaffold_graph: HeteroData | None = None,
        edge_chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        if simplex_model is not None:
            self.simplex_model = simplex_model
            self.hidden_channels = simplex_model.hidden_channels
            self.state_dim = simplex_model.state_dim
        else:
            self.hidden_channels = int(hidden_channels)
            self.state_dim = int(state_dim)
            self.simplex_model = UTRNNetV02SimplexModel(
                hidden_channels=self.hidden_channels,
                state_dim=self.state_dim,
                num_layers=num_layers,
                heads=heads,
                dropout=dropout,
                couple_utr_abundance=True,
                min_concentration=min_concentration,
                allowed_edge_categories=allowed_edge_categories,
                scaffold_graph=scaffold_graph,
                edge_chunk_size=edge_chunk_size,
            )

        eff_min_conc = float(self.simplex_model.simplex_head.min_concentration)
        self.perturbation_head = BiophysicalPerturbationHead(
            hidden_channels=self.hidden_channels,
            state_dim=self.state_dim,
            min_concentration=eff_min_conc,
        )
        self._cached_topo_key: tuple[int, int] | None = None
        self._cached_topo: CisRegionTopology | None = None

    def _get_cis_topology(self, scaffold: HeteroData, pas_to_gene_idx: torch.Tensor) -> CisRegionTopology:
        key = (id(scaffold), int(scaffold["regulatory_region"].x.shape[0]) if "regulatory_region" in scaffold.node_types else 0)
        if self._cached_topo_key != key or self._cached_topo is None:
            self._cached_topo = extract_cis_region_topology(scaffold, pas_to_gene_idx=pas_to_gene_idx)
            self._cached_topo_key = key
        return self._cached_topo

    def invalidate_cache(self) -> None:
        """Clear cached cis-region topology (call after mutating scaffold features/edges in-place)."""
        self._cached_topo_key = None
        self._cached_topo = None

    def forward(
        self,
        scaffold: HeteroData,
        state_vectors: torch.Tensor,
        base_regulator_dosage: torch.Tensor,
        pert_regulator_dosage: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        *,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
        v_intrinsic: torch.Tensor | None = None,
        use_cached_topology: bool = False,
        cis_topology: CisRegionTopology | None = None,
    ) -> PerturbationV02Output:
        dev = state_vectors.device
        v_iv = (
            v_intrinsic.to(dev)
            if v_intrinsic is not None
            else self.simplex_model._get_v_intrinsic(scaffold, dev)
        )
        z_dict = self.simplex_model.encoder(scaffold, state_vectors, base_regulator_dosage, v_iv)
        z_pas = z_dict["pas"]
        z_gene = z_dict["gene"]
        z_rr = z_dict.get(
            "regulatory_region",
            torch.zeros((state_vectors.shape[0], 0, self.hidden_channels), device=dev, dtype=z_gene.dtype),
        )
        n_pas = z_pas.shape[1]
        n_genes = z_gene.shape[1]
        n_reg_total = v_iv.shape[0]

        cis_ei, cis_ew = self.simplex_model._get_cis_incidence(scaffold, n_pas, n_reg_total)
        pas_logits, pas_alpha, pas_probs = self.simplex_model.simplex_head(
            z_pas=z_pas,
            z_gene=z_gene,
            state_vectors=state_vectors,
            regulator_dosage=base_regulator_dosage,
            v_intrinsic=v_iv,
            pas_to_gene_idx=pas_to_gene_idx,
            pas_relative_pos=pas_relative_pos,
            pas_site_class=pas_site_class,
            cis_reg_pas_edge_index=cis_ei,
            cis_reg_pas_edge_weight=cis_ew,
            pas_reliable_mask=pas_reliable_mask,
        )
        (
            log1p_mu_gene,
            log1p_mu_cp10k,
            mu_gene,
            mu_isoform,
            log1p_mu_isoform,
            tx_drive,
            utr_survival_gene,
            psi_aubp_pas,
            psi_ipa_pas,
        ) = self.simplex_model.abundance_head(
            z_gene=z_gene,
            z_pas=z_pas,
            pas_probs=pas_probs,
            state_vectors=state_vectors,
            regulator_dosage=base_regulator_dosage,
            v_intrinsic=v_iv,
            pas_to_gene_idx=pas_to_gene_idx,
            pas_relative_pos=pas_relative_pos,
            pas_site_class=pas_site_class,
            cis_reg_pas_edge_index=cis_ei,
            cis_reg_pas_edge_weight=cis_ew,
            total_umi_per_sample=total_umi_per_sample,
        )
        apa_metrics = derive_apa_metrics_from_simplex_torch(
            pas_probs=pas_probs,
            pas_to_gene_idx=pas_to_gene_idx,
            pas_rank_pos=pas_rank_pos,
            pas_relative_pos=pas_relative_pos,
            pas_site_class=pas_site_class,
            n_genes=n_genes,
        )
        base_out = UTRNNetV02Output(
            pas_logits=pas_logits,
            pas_concentrations=pas_alpha,
            pas_probs=pas_probs,
            log1p_mu_gene=log1p_mu_gene,
            log1p_mu_cp10k=log1p_mu_cp10k,
            mu_gene=mu_gene,
            mu_isoform=mu_isoform,
            log1p_mu_isoform=log1p_mu_isoform,
            tx_drive=tx_drive,
            utr_survival_gene=utr_survival_gene,
            psi_aubp_pas=psi_aubp_pas,
            psi_ipa_pas=psi_ipa_pas,
            apa_metrics=apa_metrics,
        )

        if cis_topology is not None:
            topo = cis_topology
        elif use_cached_topology:
            topo = self._get_cis_topology(scaffold, pas_to_gene_idx)
        else:
            topo = extract_cis_region_topology(scaffold, pas_to_gene_idx=pas_to_gene_idx)
        return self.perturbation_head(
            z_gene=z_gene,
            z_pas=z_pas,
            z_rr=z_rr,
            state_vectors=state_vectors,
            base_out=base_out,
            base_regulator_dosage=base_regulator_dosage,
            pert_regulator_dosage=pert_regulator_dosage,
            v_intrinsic=v_iv,
            topo=topo,
            pas_to_gene_idx=pas_to_gene_idx,
            pas_relative_pos=pas_relative_pos,
            pas_rank_pos=pas_rank_pos,
            pas_site_class=pas_site_class,
            pas_reliable_mask=pas_reliable_mask,
            total_umi_per_sample=total_umi_per_sample,
        )

    def perturb_regulators(
        self,
        batch: Any,
        perturbations: dict[str, float],
        *,
        scaffold: HeteroData | None = None,
        mode: str = "multiplier",
        use_cached_topology: bool = False,
    ) -> PerturbationV02Output:
        """Convenience wrapper predicting counterfactual response for named regulator perturbations."""
        sc = scaffold if scaffold is not None else batch.scaffold_graph
        if sc is None:
            raise ValueError("A `scaffold` HeteroData graph must be provided or attached to `batch`.")
        dev = next(self.parameters()).device
        sc_dev = sc.clone().to(dev)
        base_reg = batch.regulator_dosage.to(dev)
        pert_dosage = build_perturbation_dosage(base_reg, sc_dev, perturbations, mode=mode)
        return self.forward(
            sc_dev,
            batch.state_vectors.to(dev),
            base_reg,
            pert_dosage,
            batch.pas_to_gene_idx.to(dev),
            batch.pas_relative_pos.to(dev),
            batch.pas_rank_pos.to(dev),
            batch.pas_site_class.to(dev),
            pas_reliable_mask=batch.pas_reliable_mask.to(dev) if batch.pas_reliable_mask is not None else None,
            total_umi_per_sample=batch.total_umi_per_sample.to(dev) if batch.total_umi_per_sample is not None else None,
            use_cached_topology=use_cached_topology,
        )

    def predict_perturbation_delta(
        self,
        scaffold: HeteroData,
        state_vectors: torch.Tensor,
        base_regulator_dosage: torch.Tensor,
        regulator_perturbation: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        *,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict deltas aligned with `PerturbationConditionedHead` (`gene`, `utr_isoform`, `channel_responses`)."""
        pert_dosage = (base_regulator_dosage + regulator_perturbation.reshape(1, -1).to(base_regulator_dosage.device)).clamp(min=0.0)
        out = self.forward(
            scaffold,
            state_vectors,
            base_regulator_dosage,
            pert_dosage,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            pas_reliable_mask=pas_reliable_mask,
            total_umi_per_sample=total_umi_per_sample,
        )
        return {
            "gene": out.delta_log1p_mu,
            "utr_isoform": out.delta_pas_probs,
            "channel_responses": out.channel_responses,
            "decay_rate": out.delta_decay_rate,
            "ipa_fraction": out.delta_apa_metrics["ipa_fraction"],
            "shortening_index": out.delta_apa_metrics["shortening_index"],
        }


__all__ = [
    "BIOPHYSICAL_CHANNEL_NAMES",
    "BiophysicalPerturbationHead",
    "CisRegionTopology",
    "PerturbationV02Output",
    "UTRNNetV02PerturbationModel",
    "build_perturbation_dosage",
    "compute_cis_apa_and_aubp_drives",
    "compute_physical_region_retention",
    "extract_cis_region_topology",
    "find_regulator_indices",
]
