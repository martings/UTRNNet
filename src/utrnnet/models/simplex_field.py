"""UTRNNet v0.2 factorized FiLM GNN, Multi-PAS Simplex Head, and UTR-Decay-Coupled Abundance Head."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch_geometric.data import HeteroData
from torch_geometric.utils import softmax as pyg_softmax

from utrnnet.contracts.schema import (
    CANONICAL_EDGE_TYPES,
    EDGE_CATEGORIES,
    EDGE_FEATURE_SCHEMAS,
    EVIDENCE_TIER_TO_ID,
    NODE_FEATURE_SCHEMAS,
    NODE_TYPES,
)


def _edge_key(etype: tuple[str, str, str]) -> str:
    return f"{etype[0]}__{etype[1]}__{etype[2]}"


@dataclass
class UTRNNetV02Output:
    """Structured forward outputs of `UTRNNetV02SimplexModel`."""

    pas_logits: torch.Tensor
    pas_concentrations: torch.Tensor
    pas_probs: torch.Tensor
    log1p_mu_gene: torch.Tensor
    log1p_mu_cp10k: torch.Tensor
    mu_gene: torch.Tensor
    mu_isoform: torch.Tensor
    log1p_mu_isoform: torch.Tensor
    tx_drive: torch.Tensor
    utr_survival_gene: torch.Tensor
    psi_aubp_pas: torch.Tensor
    psi_ipa_pas: torch.Tensor
    apa_metrics: dict[str, torch.Tensor]


def compute_active_pas_mask(
    pas_reliable_mask: torch.Tensor | None,
    pas_to_gene_idx: torch.Tensor,
    n_genes: int,
    *,
    bsz: int,
    n_pas: int,
    device: torch.device,
) -> torch.Tensor:
    """Return `[B, N_pas]` active mask excluding unreliable sites only when a gene has >= 1 reliable site."""
    if pas_reliable_mask is None:
        return torch.ones((bsz, n_pas), dtype=torch.bool, device=device)
    rel = pas_reliable_mask.to(device=device, dtype=torch.bool)
    idx_g = pas_to_gene_idx.to(device=device, dtype=torch.long)
    n_rel_g = torch.zeros((bsz, n_genes), device=device, dtype=torch.float32)
    n_rel_g.index_add_(1, idx_g, rel.to(torch.float32))
    gene_has_rel = (n_rel_g > 0.0)[:, idx_g]
    return torch.where(gene_has_rel, rel, torch.ones_like(rel))


def compute_masked_simplex_with_concentration(
    logits: torch.Tensor,
    total_conc: torch.Tensor,
    pas_to_gene_idx: torch.Tensor,
    pas_reliable_mask: torch.Tensor | None,
    *,
    min_concentration: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize per-gene simplex and Dirichlet concentrations with exact `E[Dir(alpha)] == pas_probs`."""
    bsz, n_pas = logits.shape
    n_genes = total_conc.shape[1]
    dev = logits.device
    dt = logits.dtype
    idx_g = pas_to_gene_idx.to(device=dev, dtype=torch.long)

    active_mask = compute_active_pas_mask(
        pas_reliable_mask, idx_g, n_genes, bsz=bsz, n_pas=n_pas, device=dev
    )
    logits_masked = logits.masked_fill(~active_mask, -1e9)
    probs_raw = pyg_softmax(logits_masked.transpose(0, 1), idx_g, num_nodes=n_genes, dim=0).transpose(0, 1)
    probs_raw = torch.where(active_mask, probs_raw, torch.zeros_like(probs_raw))

    alpha_raw = total_conc[:, idx_g] * probs_raw + min_concentration
    alpha = torch.where(active_mask, alpha_raw, torch.zeros_like(alpha_raw))
    alpha_gene_sum = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
    alpha_gene_sum.index_add_(1, idx_g, alpha)
    pas_probs = torch.where(
        active_mask,
        alpha / alpha_gene_sum[:, idx_g].clamp(min=1e-12),
        torch.zeros_like(alpha),
    )
    return alpha, pas_probs


def derive_apa_metrics_from_simplex_torch(
    pas_probs: torch.Tensor,
    pas_to_gene_idx: torch.Tensor,
    pas_rank_pos: torch.Tensor,
    pas_relative_pos: torch.Tensor,
    pas_site_class: torch.Tensor,
    n_genes: int,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Differentiably derive canonical scalar APA metrics directly from the per-gene PAS simplex.

    Matches `utrnnet.contracts.apa_metrics.derive_apa_metrics_from_simplex`:
    - `shortening_index`: in `[0, 1]`, `0=proximal`, `1=distal`.
    - `magnetization_genomic`: in `[-1, +1]`, bipolar genomic span magnetization.
    - `magnetization_rank`: `2 * shortening_index - 1` in `[-1, +1]`.
    - `ipa_fraction`: sum of probabilities on `intronic_ipa` (`site_class == 1`).
    - `extended3p_fraction`: sum of probabilities on `extended_3p` (`site_class == 2`).
    - `apa_entropy`: Shannon entropy in bits (`-sum p * log2(p)`).
    """
    bsz = pas_probs.shape[0]
    dev = pas_probs.device
    dt = pas_probs.dtype

    idx = pas_to_gene_idx.to(device=dev, dtype=torch.long)
    r_pos = pas_rank_pos.to(device=dev, dtype=dt).unsqueeze(0)
    x_pos = pas_relative_pos.to(device=dev, dtype=dt).unsqueeze(0)
    s_cls = pas_site_class.to(device=dev, dtype=torch.long)

    def _gene_sum(vals: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((bsz, n_genes), device=dev, dtype=dt)
        out.index_add_(1, idx, vals)
        return out

    si = _gene_sum(pas_probs * r_pos).clamp(0.0, 1.0)
    m_rank = (2.0 * si - 1.0).clamp(-1.0, 1.0)
    m_gen = _gene_sum(pas_probs * (2.0 * x_pos - 1.0)).clamp(-1.0, 1.0)

    is_ipa = (s_cls == 1).to(dt).unsqueeze(0)
    is_ext3p = (s_cls == 2).to(dt).unsqueeze(0)
    ipa_frac = _gene_sum(pas_probs * is_ipa).clamp(0.0, 1.0)
    ext3p_frac = _gene_sum(pas_probs * is_ext3p).clamp(0.0, 1.0)

    p_safe = pas_probs.clamp(min=eps)
    ent_terms = torch.where(pas_probs > eps, -pas_probs * torch.log2(p_safe), torch.zeros_like(pas_probs))
    entropy = _gene_sum(ent_terms).clamp(min=0.0)

    return {
        "shortening_index": si,
        "magnetization_rank": m_rank,
        "magnetization_genomic": m_gen,
        "ipa_fraction": ipa_frac,
        "extended3p_fraction": ext3p_frac,
        "apa_entropy": entropy,
    }


def compute_masked_dirichlet_multinomial_nll(
    alpha: torch.Tensor,
    pas_counts: torch.Tensor,
    pas_to_gene_idx: torch.Tensor,
    pas_reliable_mask: torch.Tensor | None = None,
    gene_eval_mask: torch.Tensor | None = None,
    *,
    n_genes: int | None = None,
    min_gene_umi: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact masked Dirichlet-Multinomial NLL with strictly zero gradient on masked sites.

    For sites with `pas_reliable_mask == False` (e.g., `Pal_2017` `(+)` strand under `10x_v1`),
    `alpha` at those indices is detached/masked before summation so `grad == 0.0` exactly.
    """
    bsz, _ = alpha.shape
    dev = alpha.device
    dt = alpha.dtype
    idx = pas_to_gene_idx.to(device=dev, dtype=torch.long)
    g_count = int(n_genes) if n_genes is not None else (int(idx.max().item()) + 1 if idx.numel() > 0 else 0)
    if g_count == 0:
        return alpha.sum() * 0.0

    if pas_reliable_mask is None:
        m_bool = torch.ones_like(alpha, dtype=torch.bool)
    else:
        m_bool = pas_reliable_mask.to(device=dev, dtype=torch.bool)
    m_float = m_bool.to(dt)

    # Zero-gradient mask guard: unmasked values pass through, masked values become constant 0
    alpha_rel = torch.where(m_bool, alpha.clamp(min=eps), torch.zeros_like(alpha))
    y_rel = torch.where(m_bool, pas_counts.to(dt).clamp(min=0.0), torch.zeros_like(pas_counts, dtype=dt))

    A_g = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    Y_g = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    n_rel_g = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    A_g.index_add_(1, idx, alpha_rel)
    Y_g.index_add_(1, idx, y_rel)
    n_rel_g.index_add_(1, idx, m_float)

    valid_gene = (n_rel_g > 0.0) & (Y_g >= min_gene_umi)
    if gene_eval_mask is not None:
        valid_gene = valid_gene & gene_eval_mask.to(device=dev, dtype=torch.bool)

    if not bool(valid_gene.any()):
        return alpha.sum() * 0.0

    A_safe = torch.where(valid_gene, A_g.clamp(min=eps), torch.ones_like(A_g))
    Y_safe = torch.where(valid_gene, Y_g, torch.zeros_like(Y_g))
    gene_term = -(torch.lgamma(A_safe) + torch.lgamma(Y_safe + 1.0) - torch.lgamma(Y_safe + A_safe))

    valid_site = m_bool & valid_gene[:, idx]
    alpha_site_safe = torch.where(valid_site, alpha.clamp(min=eps), torch.ones_like(alpha))
    y_site_safe = torch.where(valid_site, pas_counts.to(dt).clamp(min=0.0), torch.zeros_like(pas_counts, dtype=dt))
    site_term = -(
        torch.lgamma(y_site_safe + alpha_site_safe)
        - torch.lgamma(alpha_site_safe)
        - torch.lgamma(y_site_safe + 1.0)
    )
    site_term = torch.where(valid_site, site_term, torch.zeros_like(site_term))

    gene_site_sum = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    gene_site_sum.index_add_(1, idx, site_term)

    nll = gene_term + gene_site_sum
    return nll[valid_gene].mean()


def compute_masked_simplex_jsd(
    pas_probs: torch.Tensor,
    pas_counts: torch.Tensor,
    pas_to_gene_idx: torch.Tensor,
    pas_reliable_mask: torch.Tensor | None = None,
    gene_eval_mask: torch.Tensor | None = None,
    *,
    n_genes: int | None = None,
    min_gene_umi: float = 20.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute base-2 Jensen-Shannon divergence (bounded `[0, 1]`) strictly on reliable genes."""
    bsz, _ = pas_probs.shape
    dev = pas_probs.device
    dt = pas_probs.dtype
    idx = pas_to_gene_idx.to(device=dev, dtype=torch.long)
    g_count = int(n_genes) if n_genes is not None else (int(idx.max().item()) + 1 if idx.numel() > 0 else 0)
    if g_count == 0:
        return pas_probs.sum() * 0.0

    m_bool = torch.ones_like(pas_probs, dtype=torch.bool) if pas_reliable_mask is None else pas_reliable_mask.to(device=dev, dtype=torch.bool)
    y_rel = torch.where(m_bool, pas_counts.to(dt).clamp(min=0.0), torch.zeros_like(pas_counts, dtype=dt))
    p_rel = torch.where(m_bool, pas_probs, torch.zeros_like(pas_probs))

    Y_g = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    P_g = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    Y_g.index_add_(1, idx, y_rel)
    P_g.index_add_(1, idx, p_rel)

    valid_gene = (Y_g >= min_gene_umi) & (P_g > eps)
    if gene_eval_mask is not None:
        valid_gene = valid_gene & gene_eval_mask.to(device=dev, dtype=torch.bool)
    if not bool(valid_gene.any()):
        return pas_probs.sum() * 0.0

    valid_site = m_bool & valid_gene[:, idx]
    Y_site = torch.where(valid_site, Y_g[:, idx].clamp(min=eps), torch.ones_like(pas_probs))
    P_site = torch.where(valid_site, P_g[:, idx].clamp(min=eps), torch.ones_like(pas_probs))

    p_emp = torch.where(valid_site, y_rel / Y_site, torch.zeros_like(pas_probs))
    p_hat = torch.where(valid_site, p_rel / P_site, torch.zeros_like(pas_probs))
    m_mix = 0.5 * (p_emp + p_hat)

    kl_emp = torch.where(
        valid_site & (p_emp > eps),
        p_emp * torch.log2(p_emp.clamp(min=eps) / m_mix.clamp(min=eps)),
        torch.zeros_like(pas_probs),
    )
    kl_hat = torch.where(
        valid_site & (p_hat > eps),
        p_hat * torch.log2(p_hat.clamp(min=eps) / m_mix.clamp(min=eps)),
        torch.zeros_like(pas_probs),
    )
    jsd_site = 0.5 * (kl_emp + kl_hat)
    jsd_gene = torch.zeros((bsz, g_count), device=dev, dtype=dt)
    jsd_gene.index_add_(1, idx, jsd_site)
    return jsd_gene[valid_gene].mean()


def extract_cis_regulator_pas_incidence(
    scaffold: HeteroData,
    n_pas: int,
    n_reg_total: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract directed `(reg_global_idx, pas_idx)` edges and `edge_attr`-derived cis weights.

    Combines `regulator -> regulatory_region -> utr_isoform -> pas` paths and `cpa_factor -> gene -> pas`
    so every PAS site receives edge-weighted exposure from its cis-bound RBPs and CPA factors.
    """
    edges: dict[tuple[int, int], float] = {}
    n_rbp = int(scaffold["regulator"].x.shape[0]) if "regulator" in scaffold.node_types else 0

    etype_rb = ("regulator", "rev_candidate_binding", "regulatory_region")
    etype_ri = ("regulatory_region", "rev_contains_site", "utr_isoform")
    etype_ip = ("utr_isoform", "rev_defines_isoform", "pas")

    if (
        etype_rb in scaffold.edge_types
        and etype_ri in scaffold.edge_types
        and etype_ip in scaffold.edge_types
        and scaffold[etype_rb].edge_index.numel() > 0
        and scaffold[etype_ri].edge_index.numel() > 0
        and scaffold[etype_ip].edge_index.numel() > 0
    ):
        iso_to_pas: dict[int, list[int]] = {}
        ip_ei = scaffold[etype_ip].edge_index.cpu()
        for iso_i, pas_i in zip(ip_ei[0].tolist(), ip_ei[1].tolist()):
            iso_to_pas.setdefault(int(iso_i), []).append(int(pas_i))

        rr_to_pas: dict[int, list[int]] = {}
        ri_ei = scaffold[etype_ri].edge_index.cpu()
        for rr_i, iso_i in zip(ri_ei[0].tolist(), ri_ei[1].tolist()):
            for pas_i in iso_to_pas.get(int(iso_i), ()):
                rr_to_pas.setdefault(int(rr_i), []).append(pas_i)

        rb_store = scaffold[etype_rb]
        rb_ei = rb_store.edge_index.cpu()
        rb_ea = rb_store.edge_attr.cpu()
        rb_em = rb_store.edge_attr_missing_mask.cpu()
        for e_i in range(rb_ei.shape[1]):
            reg_i = int(rb_ei[0, e_i])
            rr_i = int(rb_ei[1, e_i])
            prior_w = float(rb_ea[e_i, 0]) if not bool(rb_em[e_i, 0]) else 0.5
            ev_w = float(rb_ea[e_i, 2]) if (rb_ea.shape[1] > 2 and not bool(rb_em[e_i, 2])) else 0.5
            w = max(0.05, prior_w * ev_w)
            for pas_i in rr_to_pas.get(rr_i, ()):
                key = (reg_i, pas_i)
                edges[key] = max(edges.get(key, 0.0), w)

    # Also include cpa_factor -> gene -> pas modulation edges
    etype_cg = ("cpa_factor", "modulates_apa", "gene")
    etype_gp = ("gene", "has_pas", "pas")
    if (
        etype_cg in scaffold.edge_types
        and etype_gp in scaffold.edge_types
        and scaffold[etype_cg].edge_index.numel() > 0
        and scaffold[etype_gp].edge_index.numel() > 0
    ):
        gene_to_pas: dict[int, list[int]] = {}
        gp_ei = scaffold[etype_gp].edge_index.cpu()
        for g_i, p_i in zip(gp_ei[0].tolist(), gp_ei[1].tolist()):
            gene_to_pas.setdefault(int(g_i), []).append(int(p_i))

        cg_store = scaffold[etype_cg]
        cg_ei = cg_store.edge_index.cpu()
        cg_ea = cg_store.edge_attr.cpu()
        cg_em = cg_store.edge_attr_missing_mask.cpu()
        for e_i in range(cg_ei.shape[1]):
            cpa_i = n_rbp + int(cg_ei[0, e_i])
            if cpa_i >= n_reg_total:
                continue
            g_i = int(cg_ei[1, e_i])
            prior_w = float(cg_ea[e_i, 0]) if not bool(cg_em[e_i, 0]) else 0.5
            ev_w = float(cg_ea[e_i, 2]) if (cg_ea.shape[1] > 2 and not bool(cg_em[e_i, 2])) else 0.5
            w = max(0.05, prior_w * ev_w)
            for pas_i in gene_to_pas.get(g_i, ()):
                key = (cpa_i, pas_i)
                edges[key] = max(edges.get(key, 0.0), w)

    if not edges:
        return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.float32)

    items = sorted(edges.items())
    ei = torch.tensor([[k[0] for k, _ in items], [k[1] for k, _ in items]], dtype=torch.long)
    ew = torch.tensor([v for _, v in items], dtype=torch.float32)
    return ei, ew


class _FactorizedEdgeAttnLayer(nn.Module):
    """Single FiLM-conditioned, edge_attr-weighted heterogeneous attention message-passing layer."""

    def __init__(
        self,
        hidden_channels: int,
        state_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        extra_edge_schemas: dict[tuple[str, str, str], int] | None = None,
        edge_chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        if hidden_channels % heads != 0:
            raise ValueError(f"hidden_channels ({hidden_channels}) must be divisible by heads ({heads})")
        self.hidden_channels = int(hidden_channels)
        self.heads = int(heads)
        self.head_dim = self.hidden_channels // self.heads
        self.allowed_edge_categories = set(allowed_edge_categories)
        self.edge_chunk_size = max(1, int(edge_chunk_size))

        self.evidence_emb = nn.Embedding(len(EVIDENCE_TIER_TO_ID) + 2, self.hidden_channels)

        # FiLM generator per node type conditioned on [state_vectors, reg_summary]
        self.film_gen = nn.ModuleDict()
        for nt in NODE_TYPES:
            self.film_gen[nt] = nn.Sequential(
                nn.Linear(state_dim + self.hidden_channels, self.hidden_channels),
                nn.GELU(),
                nn.Linear(self.hidden_channels, self.hidden_channels * 2),
            )
            nn.init.zeros_(self.film_gen[nt][-1].weight)
            nn.init.zeros_(self.film_gen[nt][-1].bias)

        self.edge_proj = nn.ModuleDict()
        self.q_proj = nn.ModuleDict()
        self.k_proj = nn.ModuleDict()
        self.v_proj = nn.ModuleDict()
        self.e_gate_proj = nn.ModuleDict()

        edge_dims: dict[tuple[str, str, str], int] = {}
        for etype, cat in CANONICAL_EDGE_TYPES.items():
            if cat in self.allowed_edge_categories:
                edge_dims[etype] = len(EDGE_FEATURE_SCHEMAS[cat])
        if extra_edge_schemas:
            for etype, e_dim in extra_edge_schemas.items():
                if etype not in edge_dims:
                    edge_dims[etype] = int(e_dim)

        for etype, efeat_dim in edge_dims.items():
            ekey = _edge_key(etype)
            self.edge_proj[ekey] = nn.Sequential(
                nn.Linear(efeat_dim * 2 + self.hidden_channels, self.hidden_channels),
                nn.LayerNorm(self.hidden_channels),
                nn.GELU(),
            )
            self.q_proj[ekey] = nn.Linear(self.hidden_channels, self.hidden_channels)
            self.k_proj[ekey] = nn.Linear(self.hidden_channels, self.hidden_channels)
            self.v_proj[ekey] = nn.Linear(self.hidden_channels, self.hidden_channels)
            self.e_gate_proj[ekey] = nn.Linear(self.hidden_channels, self.hidden_channels * 2)

        self.norms = nn.ModuleDict({nt: nn.LayerNorm(self.hidden_channels) for nt in NODE_TYPES})
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def _edge_emb_slice(
        self,
        estore: Any,
        ekey: str,
        start: int,
        end: int,
    ) -> torch.Tensor:
        ea = estore.edge_attr[start:end]
        em = estore.edge_attr_missing_mask[start:end]
        obs_e = (~em).to(ea.dtype)
        ea_clean = ea * obs_e
        if hasattr(estore, "evidence_tier_id") and estore.evidence_tier_id is not None:
            ev_ids = estore.evidence_tier_id[start:end].clamp(min=0, max=len(EVIDENCE_TIER_TO_ID) + 1)
            ev_vec = self.evidence_emb(ev_ids)
        else:
            ev_vec = torch.zeros((end - start, self.hidden_channels), dtype=ea.dtype, device=ea.device)
        return self.edge_proj[ekey](torch.cat([ea_clean, obs_e, ev_vec], dim=-1))

    def _chunk_weighted_msg(
        self,
        q_d: torch.Tensor,
        k_s: torch.Tensor,
        v_s: torch.Tensor,
        edge_emb_c: torch.Tensor,
        src_c: torch.Tensor,
        dst_c: torch.Tensor,
        max_logit_dst: torch.Tensor,
        sum_exp_dst: torch.Tensor,
        ekey: str,
        scale: float,
    ) -> torch.Tensor:
        c_len = src_c.shape[0]
        bsz = q_d.shape[1]
        ke_ge = self.e_gate_proj[ekey](edge_emb_c).view(c_len, 1, self.heads, self.head_dim * 2)
        k_e, g_e = ke_ge.chunk(2, dim=-1)
        logits_c = ((q_d[dst_c] * (k_s[src_c] + k_e)).sum(dim=-1)) * scale
        attn_c = torch.exp(logits_c - max_logit_dst) / sum_exp_dst.clamp(min=1e-12)
        msg_c = attn_c.unsqueeze(-1) * torch.sigmoid(g_e) * v_s[src_c]
        return msg_c.reshape(c_len, bsz, self.hidden_channels)

    def forward(
        self,
        z_dict: dict[str, torch.Tensor],  # {nt: [B, N_nt, D]}
        scaffold: HeteroData,
        cond_vec: torch.Tensor,  # [B, state_dim + D]
    ) -> dict[str, torch.Tensor]:
        bsz = cond_vec.shape[0]
        # 1. FiLM modulation per node type: (1 + gamma) * z + beta
        z_film: dict[str, torch.Tensor] = {}
        for nt, z in z_dict.items():
            if z.shape[1] == 0:
                z_film[nt] = z
                continue
            gb = self.film_gen[nt](cond_vec)  # [B, 2D]
            gamma, beta = gb.chunk(2, dim=-1)
            z_film[nt] = (1.0 + gamma.unsqueeze(1)) * z + beta.unsqueeze(1)

        # 2. Edge_attr-weighted multi-head attention (two-pass memory-bounded chunking when E > edge_chunk_size)
        agg_messages: dict[str, list[torch.Tensor]] = {nt: [] for nt in z_film}
        scale = 1.0 / math.sqrt(float(self.head_dim))

        for etype in scaffold.edge_types:
            ekey = _edge_key(etype)
            if ekey not in self.edge_proj:
                continue
            src_t, _, dst_t = etype
            if src_t not in z_film or dst_t not in z_film:
                continue
            n_src = z_film[src_t].shape[1]
            n_dst = z_film[dst_t].shape[1]
            estore = scaffold[etype]
            ei = estore.edge_index
            n_edges = int(ei.shape[1])
            if n_edges == 0 or n_src == 0 or n_dst == 0:
                continue

            cat = getattr(estore, "edge_category", None)
            if isinstance(cat, (list, tuple)) and cat:
                cat = cat[0]
            if cat is not None and cat not in self.allowed_edge_categories:
                continue

            # Transpose node features to [N, B, D] for edge indexing along dim=0
            z_s = z_film[src_t].transpose(0, 1)  # [N_src, B, D]
            z_d = z_film[dst_t].transpose(0, 1)  # [N_dst, B, D]

            q_d = self.q_proj[ekey](z_d).view(n_dst, bsz, self.heads, self.head_dim)
            k_s = self.k_proj[ekey](z_s).view(n_src, bsz, self.heads, self.head_dim)
            v_s = self.v_proj[ekey](z_s).view(n_src, bsz, self.heads, self.head_dim)

            src_idx = ei[0]
            dst_idx = ei[1]

            if n_edges <= self.edge_chunk_size:
                edge_emb = self._edge_emb_slice(estore, ekey, 0, n_edges)
                ke_ge = self.e_gate_proj[ekey](edge_emb).view(n_edges, 1, self.heads, self.head_dim * 2)
                k_e, g_e = ke_ge.chunk(2, dim=-1)
                attn_logits = ((q_d[dst_idx] * (k_s[src_idx] + k_e)).sum(dim=-1)) * scale
                attn_weights = pyg_softmax(attn_logits, dst_idx, num_nodes=n_dst, dim=0)
                msg_e = (attn_weights.unsqueeze(-1) * torch.sigmoid(g_e) * v_s[src_idx]).reshape(
                    n_edges, bsz, self.hidden_channels
                )
                dst_buf = torch.zeros((n_dst, bsz, self.hidden_channels), dtype=z_d.dtype, device=z_d.device)
                dst_buf.index_add_(0, dst_idx, msg_e)
            else:
                chunk = self.edge_chunk_size
                # Pass 1: numerical stability max_logit per destination node (no_grad)
                with torch.no_grad():
                    max_logit = torch.full(
                        (n_dst, bsz, self.heads), float("-inf"), dtype=z_d.dtype, device=z_d.device
                    )
                    for c0 in range(0, n_edges, chunk):
                        c1 = min(c0 + chunk, n_edges)
                        edge_emb_c = self._edge_emb_slice(estore, ekey, c0, c1)
                        k_e_c, _ = (
                            self.e_gate_proj[ekey](edge_emb_c)
                            .view(c1 - c0, 1, self.heads, self.head_dim * 2)
                            .chunk(2, dim=-1)
                        )
                        logits_c = ((q_d[dst_idx[c0:c1]] * (k_s[src_idx[c0:c1]] + k_e_c)).sum(dim=-1)) * scale
                        dst_exp = dst_idx[c0:c1].view(-1, 1, 1).expand(-1, bsz, self.heads)
                        max_logit.scatter_reduce_(0, dst_exp, logits_c, reduce="amax", include_self=True)
                    max_logit = torch.where(torch.isfinite(max_logit), max_logit, torch.zeros_like(max_logit))

                # Pass 2a: accumulate softmax denominator sum_exp [N_dst, B, H]
                sum_exp = torch.zeros((n_dst, bsz, self.heads), dtype=z_d.dtype, device=z_d.device)
                for c0 in range(0, n_edges, chunk):
                    c1 = min(c0 + chunk, n_edges)
                    edge_emb_c = self._edge_emb_slice(estore, ekey, c0, c1)
                    k_e_c, _ = (
                        self.e_gate_proj[ekey](edge_emb_c)
                        .view(c1 - c0, 1, self.heads, self.head_dim * 2)
                        .chunk(2, dim=-1)
                    )
                    dst_c = dst_idx[c0:c1]
                    logits_c = ((q_d[dst_c] * (k_s[src_idx[c0:c1]] + k_e_c)).sum(dim=-1)) * scale
                    exp_c = torch.exp(logits_c - max_logit[dst_c])
                    sum_exp.index_add_(0, dst_c, exp_c)

                # Pass 2b: weighted message aggregation per chunk (checkpointed to bound backward memory)
                dst_buf = torch.zeros((n_dst, bsz, self.hidden_channels), dtype=z_d.dtype, device=z_d.device)
                use_ckpt = torch.is_grad_enabled() and any(
                    t.requires_grad for t in (q_d, k_s, v_s)
                )
                for c0 in range(0, n_edges, chunk):
                    c1 = min(c0 + chunk, n_edges)
                    src_c = src_idx[c0:c1]
                    dst_c = dst_idx[c0:c1]
                    edge_emb_c = self._edge_emb_slice(estore, ekey, c0, c1)
                    max_c = max_logit[dst_c]
                    sum_c = sum_exp[dst_c]
                    if use_ckpt:
                        msg_c = torch_checkpoint(
                            partial(self._chunk_weighted_msg, ekey=ekey, scale=scale),
                            q_d,
                            k_s,
                            v_s,
                            edge_emb_c,
                            src_c,
                            dst_c,
                            max_c,
                            sum_c,
                            use_reentrant=False,
                        )
                    else:
                        msg_c = self._chunk_weighted_msg(
                            q_d, k_s, v_s, edge_emb_c, src_c, dst_c, max_c, sum_c, ekey, scale
                        )
                    dst_buf.index_add_(0, dst_c, msg_c)

            agg_messages[dst_t].append(dst_buf.transpose(0, 1))  # [B, N_dst, D]

        out_dict: dict[str, torch.Tensor] = {}
        for nt, z in z_film.items():
            if z.shape[1] == 0 or not agg_messages[nt]:
                out_dict[nt] = z
            else:
                stacked = torch.stack(agg_messages[nt], dim=0).sum(dim=0)
                out_dict[nt] = self.norms[nt](z + self.drop(self.act(stacked)))
        return out_dict


class FactorizedFiLMMessagePassing(nn.Module):
    """Factorized encoder applying FiLM conditioning and edge-weighted attention over static cis scaffold."""

    def __init__(
        self,
        hidden_channels: int = 64,
        state_dim: int = 16,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        extra_edge_schemas: dict[tuple[str, str, str], int] | None = None,
        edge_chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.state_dim = int(state_dim)
        self.num_layers = int(num_layers)
        self.edge_chunk_size = max(1, int(edge_chunk_size))

        self.input_proj = nn.ModuleDict()
        for nt in NODE_TYPES:
            in_dim = len(NODE_FEATURE_SCHEMAS[nt])
            self.input_proj[nt] = nn.Sequential(
                nn.Linear(in_dim * 2, self.hidden_channels),
                nn.LayerNorm(self.hidden_channels),
                nn.GELU(),
            )

        self.reg_dosage_proj = nn.Sequential(
            nn.Linear(6, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
        )
        self.reg_summary_proj = nn.Sequential(
            nn.Linear(6, self.hidden_channels),
            nn.GELU(),
        )

        self.layers = nn.ModuleList(
            [
                _FactorizedEdgeAttnLayer(
                    hidden_channels=self.hidden_channels,
                    state_dim=self.state_dim,
                    heads=heads,
                    dropout=dropout,
                    allowed_edge_categories=allowed_edge_categories,
                    extra_edge_schemas=extra_edge_schemas,
                    edge_chunk_size=self.edge_chunk_size,
                )
                for _ in range(self.num_layers)
            ]
        )

    def forward(
        self,
        scaffold: HeteroData,
        state_vectors: torch.Tensor,  # [B, state_dim]
        regulator_dosage: torch.Tensor,  # [B, N_reg_total]
        v_intrinsic: torch.Tensor,  # [N_reg_total, 5]
    ) -> dict[str, torch.Tensor]:
        bsz = state_vectors.shape[0]
        dev = state_vectors.device

        # 1. Encode static node features [1, N_nt, D] -> expand [B, N_nt, D]
        z_dict: dict[str, torch.Tensor] = {}
        for nt in scaffold.node_types:
            if nt not in self.input_proj:
                continue
            x = scaffold[nt].x.to(dev)
            mask = scaffold[nt].x_missing_mask.to(dev)
            if x.shape[0] == 0:
                z_dict[nt] = torch.zeros((bsz, 0, self.hidden_channels), dtype=state_vectors.dtype, device=dev)
                continue
            obs = (~mask).to(x.dtype)
            z_static = self.input_proj[nt](torch.cat([x * obs, obs], dim=-1))
            z_dict[nt] = z_static.unsqueeze(0).expand(bsz, -1, -1).contiguous()

        # 2. Inject per-sample observed regulator/CPA dosage + 5D intrinsic prior
        n_rbp = z_dict["regulator"].shape[1] if "regulator" in z_dict else 0
        n_cpa = z_dict["cpa_factor"].shape[1] if "cpa_factor" in z_dict else 0
        n_reg_total = n_rbp + n_cpa
        if n_reg_total > 0:
            r_in = regulator_dosage.to(dev).unsqueeze(-1)  # [B, N_reg_total, 1]
            iv_exp = v_intrinsic.to(dev).unsqueeze(0).expand(bsz, -1, -1)  # [B, N_reg_total, 5]
            reg_feat = torch.cat([r_in, iv_exp], dim=-1)  # [B, N_reg_total, 6]
            reg_emb = self.reg_dosage_proj(reg_feat)
            if n_rbp > 0:
                z_dict["regulator"] = z_dict["regulator"] + reg_emb[:, :n_rbp, :]
            if n_cpa > 0:
                z_dict["cpa_factor"] = z_dict["cpa_factor"] + reg_emb[:, n_rbp:n_reg_total, :]
            reg_summary = self.reg_summary_proj(reg_feat).mean(dim=1)  # [B, D]
        else:
            reg_summary = torch.zeros((bsz, self.hidden_channels), dtype=state_vectors.dtype, device=dev)

        cond_vec = torch.cat([state_vectors, reg_summary], dim=-1)  # [B, state_dim + D]

        for layer in self.layers:
            z_dict = layer(z_dict, scaffold, cond_vec)
        return z_dict


class MultiPASSimplexHead(nn.Module):
    """Gene-grouped PAS simplex head producing logits, positive Dirichlet concentrations, and simplex probabilities."""

    def __init__(
        self,
        hidden_channels: int = 64,
        state_dim: int = 16,
        min_concentration: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.min_concentration = float(min_concentration)

        self.site_class_emb = nn.Embedding(4, 16)
        self.state_proj = nn.Linear(state_dim, self.hidden_channels)
        self.logit_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels * 3 + 16 + 1, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 1),
        )
        # Gene-level Dirichlet total concentration head (separates simplex shape from overdispersion)
        self.conc_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels // 2),
            nn.GELU(),
            nn.Linear(self.hidden_channels // 2, 1),
        )
        nn.init.constant_(self.conc_mlp[-1].bias, 2.0)
        # Learnable non-negative biophysical APA/IPA prior scale for v_intrinsic channels 2, 3, 4
        self.raw_apa_prior_scale = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    def forward(
        self,
        z_pas: torch.Tensor,  # [B, N_pas, D]
        z_gene: torch.Tensor,  # [B, N_genes, D]
        state_vectors: torch.Tensor,  # [B, state_dim]
        regulator_dosage: torch.Tensor,  # [B, N_reg_total]
        v_intrinsic: torch.Tensor,  # [N_reg_total, 5]
        pas_to_gene_idx: torch.Tensor,  # [N_pas]
        pas_relative_pos: torch.Tensor,  # [N_pas]
        pas_site_class: torch.Tensor,  # [N_pas]
        cis_reg_pas_edge_index: torch.Tensor,  # [2, E_rp]
        cis_reg_pas_edge_weight: torch.Tensor,  # [E_rp]
        pas_reliable_mask: torch.Tensor | None = None,  # [B, N_pas]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_pas, _ = z_pas.shape
        n_genes = z_gene.shape[1]
        dev = z_pas.device
        dt = z_pas.dtype

        idx_gene = pas_to_gene_idx.to(device=dev, dtype=torch.long)
        z_g_expanded = z_gene[:, idx_gene, :]  # [B, N_pas, D]
        s_emb = self.state_proj(state_vectors).unsqueeze(1).expand(-1, n_pas, -1)
        cls_emb = self.site_class_emb(pas_site_class.to(device=dev, dtype=torch.long).clamp(0, 3))
        cls_emb = cls_emb.unsqueeze(0).expand(bsz, -1, -1)
        rel_pos = pas_relative_pos.to(device=dev, dtype=dt).view(1, n_pas, 1).expand(bsz, -1, -1)

        feat = torch.cat([z_pas, z_g_expanded, s_emb, cls_emb, rel_pos], dim=-1)
        logits = self.logit_mlp(feat).squeeze(-1)  # [B, N_pas]

        # Biophysical APA/IPA directional residual using channels 2 (distal), 3 (proximal), 4 (ipa_suppression)
        if cis_reg_pas_edge_index.numel() > 0:
            ei = cis_reg_pas_edge_index.to(dev)
            ew = cis_reg_pas_edge_weight.to(dev, dtype=dt)
            reg_idx, pas_idx = ei[0], ei[1]

            # Net regulator signal per channel across cis edges onto each PAS
            reg_v_apa = regulator_dosage.to(dev).unsqueeze(-1) * v_intrinsic.to(dev)[:, 2:5].unsqueeze(0)  # [B, R, 3]
            pas_apa_drive = torch.zeros((bsz, n_pas, 3), device=dev, dtype=dt)
            edge_contrib = reg_v_apa[:, reg_idx, :] * ew.view(1, -1, 1)
            pas_apa_drive.index_add_(1, pas_idx, edge_contrib)

            #Normalize by total incoming edge weight per PAS
            deg = torch.zeros((n_pas,), device=dev, dtype=dt)
            deg.index_add_(0, pas_idx, ew)
            pas_apa_drive = pas_apa_drive / deg.clamp(min=1.0).view(1, n_pas, 1)

            s_cls = pas_site_class.to(dev)
            r_pos = pas_relative_pos.to(dev, dtype=dt)
            is_ipa = (s_cls == 1).to(dt).unsqueeze(0)
            is_non_ipa = (s_cls != 1).to(dt).unsqueeze(0)

            # Distal sites gain from apa_distal_shift; proximal sites gain from apa_proximal_shift; IPA suppressed by ipa_suppression
            dist_weight = is_non_ipa * r_pos.unsqueeze(0)
            prox_weight = is_non_ipa * (1.0 - r_pos.unsqueeze(0))
            prior_logit = (
                dist_weight * pas_apa_drive[:, :, 0]
                + prox_weight * pas_apa_drive[:, :, 1]
                - is_ipa * pas_apa_drive[:, :, 2]
            )
            logits = logits + F.softplus(self.raw_apa_prior_scale) * prior_logit

        # Strict masked per-gene simplex & Dirichlet concentrations with exact E[Dir(alpha)] == pas_probs
        s_gene_emb = self.state_proj(state_vectors).unsqueeze(1).expand(-1, n_genes, -1)
        total_conc = F.softplus(self.conc_mlp(torch.cat([z_gene, s_gene_emb], dim=-1)).squeeze(-1)) + 1.0  # [B, N_genes]
        alpha, pas_probs = compute_masked_simplex_with_concentration(
            logits,
            total_conc,
            idx_gene,
            pas_reliable_mask,
            min_concentration=self.min_concentration,
        )
        return logits, alpha, pas_probs


class UTRDecayAbundanceHead(nn.Module):
    """Factorizes transcriptional drive f_tx(s_c, z_g) and isoform-weighted UTR/IPA survival."""

    def __init__(
        self,
        hidden_channels: int = 64,
        state_dim: int = 16,
        couple_utr_abundance: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.couple_utr_abundance = bool(couple_utr_abundance)

        self.state_proj = nn.Linear(state_dim, self.hidden_channels)
        self.tx_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 1),
        )
        self.tx_skip = nn.Linear(self.hidden_channels * 2, 1)
        nn.init.constant_(self.tx_skip.bias, 2.0)
        nn.init.zeros_(self.tx_mlp[-1].weight)
        nn.init.zeros_(self.tx_mlp[-1].bias)

        # Post-transcriptional AUBP survival head (uses decay_rate & expression_effect channels)
        self.aubp_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels + 3, self.hidden_channels // 2),
            nn.GELU(),
            nn.Linear(self.hidden_channels // 2, 1),
        )
        nn.init.zeros_(self.aubp_mlp[-1].weight)
        nn.init.zeros_(self.aubp_mlp[-1].bias)
        # Intronic polyadenylation survival / NMD penalty head (uses ipa_suppression channel)
        self.ipa_mlp = nn.Sequential(
            nn.Linear(self.hidden_channels + 2, self.hidden_channels // 2),
            nn.GELU(),
            nn.Linear(self.hidden_channels // 2, 1),
        )
        nn.init.zeros_(self.ipa_mlp[-1].weight)
        nn.init.zeros_(self.ipa_mlp[-1].bias)

        # Non-negative biophysical decay & IPA coupling scales
        self.raw_decay_prior_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_ipa_prior_scale = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

    def forward(
        self,
        z_gene: torch.Tensor,  # [B, N_genes, D]
        z_pas: torch.Tensor,  # [B, N_pas, D]
        pas_probs: torch.Tensor,  # [B, N_pas]
        state_vectors: torch.Tensor,  # [B, state_dim]
        regulator_dosage: torch.Tensor,  # [B, N_reg_total]
        v_intrinsic: torch.Tensor,  # [N_reg_total, 5]
        pas_to_gene_idx: torch.Tensor,  # [N_pas]
        pas_relative_pos: torch.Tensor,  # [N_pas]
        pas_site_class: torch.Tensor,  # [N_pas]
        cis_reg_pas_edge_index: torch.Tensor,  # [2, E_rp]
        cis_reg_pas_edge_weight: torch.Tensor,  # [E_rp]
        total_umi_per_sample: torch.Tensor | None = None,  # [B]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz, n_genes, _ = z_gene.shape
        n_pas = z_pas.shape[1]
        dev = z_gene.device
        dt = z_gene.dtype
        idx_gene = pas_to_gene_idx.to(device=dev, dtype=torch.long)

        if total_umi_per_sample is not None:
            exposure = (total_umi_per_sample.to(device=dev, dtype=dt).view(bsz, 1) / 1e4).clamp(min=1e-6)
        else:
            exposure = torch.ones((bsz, 1), device=dev, dtype=dt)

        s_emb = self.state_proj(state_vectors).unsqueeze(1).expand(-1, n_genes, -1)
        tx_in = torch.cat([s_emb, z_gene], dim=-1)
        tx_drive = (self.tx_skip(tx_in) + self.tx_mlp(tx_in)).squeeze(-1)  # [B, N_genes]

        if not self.couple_utr_abundance:
            zeros_g = torch.zeros_like(tx_drive)
            zeros_p = torch.zeros((bsz, n_pas), device=dev, dtype=dt)
            log1p_mu_cp10k = F.softplus(tx_drive.clamp(min=-15.0, max=15.0))
            mu_cp10k = torch.expm1(log1p_mu_cp10k)
            mu_gene = mu_cp10k * exposure
            log1p_mu_gene = torch.log1p(mu_gene)
            mu_isoform = mu_gene[:, idx_gene] * pas_probs
            log1p_mu_isoform = torch.log1p(mu_isoform)
            return (
                log1p_mu_gene,
                log1p_mu_cp10k,
                mu_gene,
                mu_isoform,
                log1p_mu_isoform,
                tx_drive,
                zeros_g,
                zeros_p,
                zeros_p,
            )

        # Aggregate cis-bound AUBP (decay_rate, expression_effect) and IPA (ipa_suppression) exposure per PAS
        aubp_ctx = torch.zeros((bsz, n_pas, 2), device=dev, dtype=dt)
        ipa_ctx = torch.zeros((bsz, n_pas, 1), device=dev, dtype=dt)
        if cis_reg_pas_edge_index.numel() > 0:
            ei = cis_reg_pas_edge_index.to(dev)
            ew = cis_reg_pas_edge_weight.to(dev, dtype=dt)
            reg_idx, pas_idx = ei[0], ei[1]

            r_d = regulator_dosage.to(dev).unsqueeze(-1)  # [B, R, 1]
            v_aubp = v_intrinsic.to(dev)[:, 0:2].unsqueeze(0)  # [1, R, 2] -> (decay_rate, expression_effect)
            v_ipa = v_intrinsic.to(dev)[:, 4:5].unsqueeze(0)  # [1, R, 1] -> (ipa_suppression)

            aubp_msg = (r_d * v_aubp)[:, reg_idx, :] * ew.view(1, -1, 1)
            ipa_msg = (r_d * v_ipa)[:, reg_idx, :] * ew.view(1, -1, 1)
            aubp_ctx.index_add_(1, pas_idx, aubp_msg)
            ipa_ctx.index_add_(1, pas_idx, ipa_msg)

            deg = torch.zeros((n_pas,), device=dev, dtype=dt)
            deg.index_add_(0, pas_idx, ew)
            norm_deg = deg.clamp(min=1.0).view(1, n_pas, 1)
            aubp_ctx = aubp_ctx / norm_deg
            ipa_ctx = ipa_ctx / norm_deg

        rel_pos = pas_relative_pos.to(device=dev, dtype=dt).view(1, n_pas, 1).expand(bsz, -1, -1)
        is_ipa = (pas_site_class.to(device=dev) == 1).to(dt).view(1, n_pas, 1).expand(bsz, -1, -1)

        psi_aubp_nn = self.aubp_mlp(torch.cat([z_pas, aubp_ctx, rel_pos], dim=-1)).squeeze(-1)
        # Signed biophysical decay prior: positive decay_rate & negative expression_effect depress stability
        net_decay_drive = 0.5 * (aubp_ctx[:, :, 0] - aubp_ctx[:, :, 1])
        psi_aubp = psi_aubp_nn - F.softplus(self.raw_decay_prior_scale) * net_decay_drive

        psi_ipa_nn = self.ipa_mlp(torch.cat([z_pas, ipa_ctx, is_ipa], dim=-1)).squeeze(-1)
        ipa_penalty = is_ipa.squeeze(-1) * F.relu(1.0 - ipa_ctx.squeeze(-1))
        psi_ipa = psi_ipa_nn - F.softplus(self.raw_ipa_prior_scale) * ipa_penalty

        idx_gene = pas_to_gene_idx.to(device=dev, dtype=torch.long)
        utr_survival_gene = torch.zeros_like(tx_drive)
        utr_survival_gene.index_add_(1, idx_gene, pas_probs * (psi_aubp + psi_ipa))

        eta = (tx_drive + utr_survival_gene).clamp(min=-15.0, max=15.0)
        log1p_mu_cp10k = F.softplus(eta)
        mu_cp10k = torch.expm1(log1p_mu_cp10k)
        mu_gene = mu_cp10k * exposure
        log1p_mu_gene = torch.log1p(mu_gene)
        mu_isoform = mu_gene[:, idx_gene] * pas_probs
        log1p_mu_isoform = torch.log1p(mu_isoform)

        return (
            log1p_mu_gene,
            log1p_mu_cp10k,
            mu_gene,
            mu_isoform,
            log1p_mu_isoform,
            tx_drive,
            utr_survival_gene,
            psi_aubp,
            psi_ipa,
        )


class UTRNNetV02SimplexModel(nn.Module):
    """End-to-end UTRNNet v0.2 factorized simplex & UTR-regulation-aware abundance model."""

    def __init__(
        self,
        *,
        hidden_channels: int = 64,
        state_dim: int = 16,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        couple_utr_abundance: bool = True,
        min_concentration: float = 0.05,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        scaffold_graph: HeteroData | None = None,
        edge_chunk_size: int = 16384,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.state_dim = int(state_dim)
        self.couple_utr_abundance = bool(couple_utr_abundance)

        extra_edge_schemas: dict[tuple[str, str, str], int] = {}
        if scaffold_graph is not None:
            for etype in scaffold_graph.edge_types:
                if etype not in CANONICAL_EDGE_TYPES and "edge_attr" in scaffold_graph[etype]:
                    extra_edge_schemas[etype] = int(scaffold_graph[etype].edge_attr.shape[1])

        self.encoder = FactorizedFiLMMessagePassing(
            hidden_channels=self.hidden_channels,
            state_dim=self.state_dim,
            num_layers=num_layers,
            heads=heads,
            dropout=dropout,
            allowed_edge_categories=allowed_edge_categories,
            extra_edge_schemas=extra_edge_schemas or None,
            edge_chunk_size=edge_chunk_size,
        )
        self.simplex_head = MultiPASSimplexHead(
            hidden_channels=self.hidden_channels,
            state_dim=self.state_dim,
            min_concentration=min_concentration,
        )
        self.abundance_head = UTRDecayAbundanceHead(
            hidden_channels=self.hidden_channels,
            state_dim=self.state_dim,
            couple_utr_abundance=self.couple_utr_abundance,
        )

        self._cached_scaffold_id: int | None = None
        self._cached_cis_ei: torch.Tensor | None = None
        self._cached_cis_ew: torch.Tensor | None = None

    def _get_v_intrinsic(self, scaffold: HeteroData, device: torch.device) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for nt in ("regulator", "cpa_factor"):
            if nt not in scaffold.node_types or scaffold[nt].x.shape[0] == 0:
                continue
            if hasattr(scaffold[nt], "intrinsic_vector") and scaffold[nt].intrinsic_vector is not None:
                parts.append(scaffold[nt].intrinsic_vector.to(device=device, dtype=torch.float32)[:, :5])
            else:
                parts.append(torch.zeros((scaffold[nt].x.shape[0], 5), device=device, dtype=torch.float32))
        if not parts:
            return torch.zeros((0, 5), device=device, dtype=torch.float32)
        return torch.cat(parts, dim=0)

    def _get_cis_incidence(self, scaffold: HeteroData, n_pas: int, n_reg_total: int) -> tuple[torch.Tensor, torch.Tensor]:
        sc_id = id(scaffold)
        if self._cached_scaffold_id != sc_id or self._cached_cis_ei is None or self._cached_cis_ew is None:
            ei, ew = extract_cis_regulator_pas_incidence(scaffold, n_pas, n_reg_total)
            self._cached_scaffold_id = sc_id
            self._cached_cis_ei = ei
            self._cached_cis_ew = ew
        return self._cached_cis_ei, self._cached_cis_ew

    def forward(
        self,
        scaffold: HeteroData,
        state_vectors: torch.Tensor,
        regulator_dosage: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        *,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
        v_intrinsic: torch.Tensor | None = None,
    ) -> UTRNNetV02Output:
        dev = state_vectors.device
        v_iv = v_intrinsic.to(dev) if v_intrinsic is not None else self._get_v_intrinsic(scaffold, dev)
        z_dict = self.encoder(scaffold, state_vectors, regulator_dosage, v_iv)

        z_pas = z_dict["pas"]
        z_gene = z_dict["gene"]
        n_pas = z_pas.shape[1]
        n_genes = z_gene.shape[1]
        n_reg_total = v_iv.shape[0]

        cis_ei, cis_ew = self._get_cis_incidence(scaffold, n_pas, n_reg_total)
        pas_logits, pas_alpha, pas_probs = self.simplex_head(
            z_pas=z_pas,
            z_gene=z_gene,
            state_vectors=state_vectors,
            regulator_dosage=regulator_dosage,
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
        ) = self.abundance_head(
            z_gene=z_gene,
            z_pas=z_pas,
            pas_probs=pas_probs,
            state_vectors=state_vectors,
            regulator_dosage=regulator_dosage,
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

        return UTRNNetV02Output(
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

    def compute_loss(
        self,
        out: UTRNNetV02Output,
        *,
        pas_counts: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        gene_counts: torch.Tensor | None = None,
        gene_log1p_cp10k: torch.Tensor | None = None,
        pas_reliable_mask: torch.Tensor | None = None,
        gene_eval_mask: torch.Tensor | None = None,
        gene_abundance_eval_mask: torch.Tensor | None = None,
        dm_weight: float = 1.0,
        jsd_weight: float = 0.5,
        abundance_weight: float = 4.0,
        isoform_weight: float = 0.5,
        min_gene_umi_dm: float = 1.0,
        min_gene_umi_jsd: float = 10.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute joint masked Dirichlet-Multinomial + JSD + depth-aware UTR-coupled abundance loss."""
        dev = out.pas_probs.device
        n_genes = out.log1p_mu_gene.shape[1]

        dm_loss = compute_masked_dirichlet_multinomial_nll(
            out.pas_concentrations,
            pas_counts,
            pas_to_gene_idx,
            pas_reliable_mask=pas_reliable_mask,
            gene_eval_mask=gene_eval_mask,
            n_genes=n_genes,
            min_gene_umi=min_gene_umi_dm,
        )
        jsd_loss = compute_masked_simplex_jsd(
            out.pas_probs,
            pas_counts,
            pas_to_gene_idx,
            pas_reliable_mask=pas_reliable_mask,
            gene_eval_mask=gene_eval_mask,
            n_genes=n_genes,
            min_gene_umi=min_gene_umi_jsd,
        )

        # Raw-count gene expression supervision (depth/exposure scaled) with fallback to CP10k if raw counts omitted
        abund_mask = gene_abundance_eval_mask if gene_abundance_eval_mask is not None else gene_eval_mask
        if gene_counts is not None:
            raw_g = gene_counts.to(dev).clamp(min=0.0)
            tgt_expr = torch.log1p(raw_g)
            mu_gene_emp = raw_g
            pred_expr = out.log1p_mu_gene
        elif gene_log1p_cp10k is not None:
            tgt_expr = gene_log1p_cp10k.to(dev)
            mu_gene_emp = torch.expm1(tgt_expr.clamp(max=15.0))
            pred_expr = out.log1p_mu_cp10k
        else:
            raise ValueError("compute_loss requires either `gene_counts` or `gene_log1p_cp10k`.")

        if abund_mask is not None:
            g_mask = abund_mask.to(device=dev, dtype=torch.bool)
            expr_loss = F.huber_loss(pred_expr[g_mask], tgt_expr[g_mask], delta=1.0) if bool(g_mask.any()) else pred_expr.sum() * 0.0
        else:
            expr_loss = F.huber_loss(pred_expr, tgt_expr, delta=1.0)

        # Expected isoform availability loss restricted strictly to genes with COMPLETE PAS reliability
        m_bool = torch.ones_like(out.pas_probs, dtype=torch.bool) if pas_reliable_mask is None else pas_reliable_mask.to(device=dev, dtype=torch.bool)
        idx_g = pas_to_gene_idx.to(device=dev, dtype=torch.long)
        y_rel = torch.where(m_bool, pas_counts.to(dev).clamp(min=0.0), torch.zeros_like(out.pas_probs))
        y_gene = torch.zeros((out.pas_probs.shape[0], n_genes), device=dev, dtype=out.pas_probs.dtype)
        y_gene.index_add_(1, idx_g, y_rel)

        n_tot_g = torch.zeros((out.pas_probs.shape[0], n_genes), device=dev, dtype=torch.float32)
        n_rel_g = torch.zeros((out.pas_probs.shape[0], n_genes), device=dev, dtype=torch.float32)
        n_tot_g.index_add_(1, idx_g, torch.ones_like(m_bool, dtype=torch.float32))
        n_rel_g.index_add_(1, idx_g, m_bool.to(torch.float32))
        all_pas_reliable = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)

        valid_iso = m_bool & all_pas_reliable[:, idx_g] & (y_gene[:, idx_g] >= min_gene_umi_dm)
        if abund_mask is not None:
            valid_iso = valid_iso & abund_mask.to(device=dev, dtype=torch.bool)[:, idx_g]
        if bool(valid_iso.any()):
            p_emp = y_rel / y_gene[:, idx_g].clamp(min=1.0)
            log1p_iso_emp = torch.log1p(mu_gene_emp[:, idx_g] * p_emp)
            iso_loss = F.huber_loss(out.log1p_mu_isoform[valid_iso], log1p_iso_emp[valid_iso], delta=1.0)
        else:
            iso_loss = out.log1p_mu_isoform.sum() * 0.0

        total = (
            dm_weight * dm_loss
            + jsd_weight * jsd_loss
            + abundance_weight * expr_loss
            + isoform_weight * iso_loss
        )
        stats = {
            "total_loss": float(total.detach().cpu().item()),
            "dm_nll": float(dm_loss.detach().cpu().item()),
            "jsd": float(jsd_loss.detach().cpu().item()),
            "expr_huber": float(expr_loss.detach().cpu().item()),
            "iso_huber": float(iso_loss.detach().cpu().item()),
        }
        return total, stats
