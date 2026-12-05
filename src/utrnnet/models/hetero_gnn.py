"""Two-layer heterogeneous message-passing encoder and reconstruction/perturbation heads for UTRNNet."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import TransformerConv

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


class TypedHeteroMessagePassingLayer(nn.Module):
    """Single heterogeneous message-passing layer preserving edge categories, evidence tiers, and missingness."""

    def __init__(
        self,
        hidden_channels: int = 64,
        heads: int = 4,
        dropout: float = 0.1,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        use_evidence_tiers: bool = True,
    ) -> None:
        super().__init__()
        if hidden_channels % heads != 0:
            raise ValueError(f"hidden_channels ({hidden_channels}) must be divisible by heads ({heads})")
        self.hidden_channels = int(hidden_channels)
        self.heads = int(heads)
        self.allowed_edge_categories = set(allowed_edge_categories)
        self.use_evidence_tiers = bool(use_evidence_tiers)

        self.evidence_emb = nn.Embedding(len(EVIDENCE_TIER_TO_ID) + 2, self.hidden_channels)
        self.edge_proj = nn.ModuleDict()
        self.convs = nn.ModuleDict()

        for etype, cat in CANONICAL_EDGE_TYPES.items():
            if cat not in self.allowed_edge_categories:
                continue
            ekey = _edge_key(etype)
            efeat_dim = len(EDGE_FEATURE_SCHEMAS[cat])
            self.edge_proj[ekey] = nn.Sequential(
                nn.Linear(efeat_dim * 2 + self.hidden_channels, self.hidden_channels),
                nn.LayerNorm(self.hidden_channels),
                nn.GELU(),
            )
            self.convs[ekey] = TransformerConv(
                in_channels=(self.hidden_channels, self.hidden_channels),
                out_channels=self.hidden_channels // self.heads,
                heads=self.heads,
                concat=True,
                beta=True,
                dropout=dropout,
                edge_dim=self.hidden_channels,
            )

        self.norms = nn.ModuleDict({nt: nn.LayerNorm(self.hidden_channels) for nt in NODE_TYPES})
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        z_dict: dict[str, torch.Tensor],
        data: HeteroData,
    ) -> dict[str, torch.Tensor]:
        agg_messages: dict[str, list[torch.Tensor]] = {nt: [] for nt in z_dict}

        for etype in data.edge_types:
            ekey = _edge_key(etype)
            if ekey not in self.convs:
                continue
            src_t, _, dst_t = etype
            if src_t not in z_dict or dst_t not in z_dict:
                continue
            estore = data[etype]
            cat = getattr(estore, "edge_category", None)
            if isinstance(cat, (list, tuple)) and cat:
                cat = cat[0]
            if cat not in self.allowed_edge_categories:
                continue
            ei = estore.edge_index
            if ei.numel() == 0 or z_dict[src_t].shape[0] == 0 or z_dict[dst_t].shape[0] == 0:
                continue

            ea = estore.edge_attr
            em = estore.edge_attr_missing_mask
            obs_e = (~em).to(ea.dtype)
            ea_clean = ea * obs_e
            if not self.use_evidence_tiers:
                # Ablation mode: replace evidence_factor column with uniform 1.0 and zero evidence embedding
                ea_clean = ea_clean.clone()
                if cat in EDGE_FEATURE_SCHEMAS and "evidence_factor" in EDGE_FEATURE_SCHEMAS[cat]:
                    ev_col = EDGE_FEATURE_SCHEMAS[cat].index("evidence_factor")
                    ea_clean[:, ev_col] = 1.0
                ev_vec = torch.zeros((ei.shape[1], self.hidden_channels), dtype=ea.dtype, device=ea.device)
            else:
                ev_ids = estore.evidence_tier_id.clamp(min=0, max=len(EVIDENCE_TIER_TO_ID) + 1)
                ev_vec = self.evidence_emb(ev_ids)
            edge_emb = self.edge_proj[ekey](torch.cat([ea_clean, obs_e, ev_vec], dim=-1))

            msg = self.convs[ekey]((z_dict[src_t], z_dict[dst_t]), ei, edge_attr=edge_emb)
            agg_messages[dst_t].append(msg)

        out_dict: dict[str, torch.Tensor] = {}
        for ntype, z in z_dict.items():
            if z.shape[0] == 0 or not agg_messages[ntype]:
                out_dict[ntype] = z
            else:
                stacked = torch.stack(agg_messages[ntype], dim=0).sum(dim=0)
                out_dict[ntype] = self.norms[ntype](z + self.drop(self.act(stacked)))
        return out_dict


class PerturbationConditionedHead(nn.Module):
    """Scaffold head for predicting post-perturbation transcriptomic/APA state deltas from regulator perturbations.

    Supports biophysically guided perturbation vectors via `data['regulator'].intrinsic_vector`
    (decay_rate, expression_effect, distal_pas, proximal_pas, ipa_suppression) to bias
    predicted responses toward the corresponding mechanisms.
    """

    def __init__(self, hidden_channels: int = 64) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.pert_proj = nn.Linear(1, self.hidden_channels)
        self.biophysical_proj = nn.Linear(5, self.hidden_channels)
        with torch.no_grad():
            self.biophysical_proj.weight.fill_(0.0)
            for c in range(min(self.hidden_channels, 5)):
                self.biophysical_proj.weight[c, c] = 1.0
            if self.biophysical_proj.bias is not None:
                self.biophysical_proj.bias.fill_(0.0)

        self.gene_delta_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, len(NODE_FEATURE_SCHEMAS["gene"])),
        )
        self.iso_delta_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, len(NODE_FEATURE_SCHEMAS["utr_isoform"])),
        )

    def forward(
        self,
        z_dict: dict[str, torch.Tensor],
        data: HeteroData,
        regulator_perturbation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict feature deltas `{'gene': delta_gene, 'utr_isoform': delta_iso}` under `regulator_perturbation`."""
        z_reg = z_dict["regulator"]
        pert_scalar = regulator_perturbation.reshape(-1, 1).to(z_reg.device)
        pert_vec = self.pert_proj(pert_scalar)

        has_intrinsic = (
            hasattr(data["regulator"], "intrinsic_vector")
            and data["regulator"].intrinsic_vector is not None
            and data["regulator"].intrinsic_vector.numel() > 0
        )
        if has_intrinsic:
            iv = data["regulator"].intrinsic_vector.to(z_reg.device)
            if iv.ndim != 2 or iv.size(1) < 5:
                raise ValueError("regulator.intrinsic_vector must contain five prior components")
            # Directed biophysical perturbation vector: pert_scalar * intrinsic_vector
            # e.g., knockdown (-1.0) of stabilizer (expr=+0.90) yields -0.90
            # e.g., knockdown (-1.0) of decay factor (expr=-0.90) yields +0.90
            bio_pert = pert_scalar * iv
            pert_vec = pert_vec + self.biophysical_proj(bio_pert)

        reg_shifted = z_reg + pert_vec

        # Aggregate regulator perturbation context onto genes via ("regulator", "candidate_regulation", "gene")
        z_gene = z_dict["gene"]
        gene_ctx = torch.zeros_like(z_gene)
        etype_rg = ("regulator", "candidate_regulation", "gene")
        if etype_rg in data.edge_types and data[etype_rg].edge_index.numel() > 0:
            ei = data[etype_rg].edge_index
            gene_ctx.index_add_(0, ei[1], reg_shifted[ei[0]] - z_reg[ei[0]])

        # Aggregate onto isoforms via region -> isoform if available
        z_iso = z_dict["utr_isoform"]
        iso_ctx = torch.zeros_like(z_iso)
        etype_rb = ("regulator", "rev_candidate_binding", "regulatory_region")
        etype_ri = ("regulatory_region", "rev_contains_site", "utr_isoform")
        if (
            etype_rb in data.edge_types
            and etype_ri in data.edge_types
            and data[etype_rb].edge_index.numel() > 0
            and data[etype_ri].edge_index.numel() > 0
        ):
            reg_delta = reg_shifted - z_reg
            region_ctx = torch.zeros_like(z_dict["regulatory_region"])
            ei_rb = data[etype_rb].edge_index
            region_ctx.index_add_(0, ei_rb[1], reg_delta[ei_rb[0]])
            ei_ri = data[etype_ri].edge_index
            iso_ctx.index_add_(0, ei_ri[1], region_ctx[ei_ri[0]])

        pred_delta_gene = self.gene_delta_head(torch.cat([z_gene, gene_ctx], dim=-1))
        pred_delta_iso = self.iso_delta_head(torch.cat([z_iso, iso_ctx], dim=-1))

        # Direct biophysical prior residual coupling:
        if has_intrinsic:
            if pred_delta_gene.size(1) < 1 or pred_delta_iso.size(1) < 3:
                raise ValueError("gene and isoform delta heads lack the required output features")
            gene_prior_effect = torch.zeros_like(pred_delta_gene[:, 0])
            if etype_rg in data.edge_types and data[etype_rg].edge_index.numel() > 0:
                ei = data[etype_rg].edge_index
                expression_delta = pert_scalar.squeeze(-1) * iv[:, 1]
                gene_prior_effect.index_add_(0, ei[1], expression_delta[ei[0]])
            pred_delta_gene = pred_delta_gene.clone()
            pred_delta_gene[:, 0] = pred_delta_gene[:, 0] + gene_prior_effect
            # Project the PAS-specific intrinsic component onto the corresponding isoform.
            iso_prior_effect = torch.zeros_like(pred_delta_iso[:, 2])
            if (
                etype_rb in data.edge_types
                and etype_ri in data.edge_types
                and ("utr_isoform", "rev_defines_isoform", "pas") in data.edge_types
                and data[etype_rb].edge_index.numel() > 0
                and data[etype_ri].edge_index.numel() > 0
            ):
                iso_pas_edge = data[("utr_isoform", "rev_defines_isoform", "pas")].edge_index
                iso_to_pas = torch.full(
                    (z_iso.size(0),), -1, dtype=torch.long, device=z_iso.device
                )
                if iso_pas_edge.numel() > 0:
                    iso_to_pas[iso_pas_edge[0]] = iso_pas_edge[1]

                pas_ids = getattr(data["pas"], "node_ids", [])
                if pas_ids and isinstance(pas_ids[0], (list, tuple)):
                    pas_ids = [item for group in pas_ids for item in group]
                pas_classes = getattr(data["pas"], "pas_site_class", None)
                pas_coords = data["pas"].x[:, 0] if "x" in data["pas"] else None
                iso_component = torch.full(
                    (z_iso.size(0),), 2, dtype=torch.long, device=z_iso.device
                )
                iso_sign = torch.ones_like(iso_component, dtype=iv.dtype)
                for iso_idx, pas_idx in enumerate(iso_to_pas.tolist()):
                    if pas_idx < 0:
                        continue
                    pas_id = str(pas_ids[pas_idx]) if pas_idx < len(pas_ids) else ""
                    if pas_classes is not None:
                        pas_class = int(pas_classes[pas_idx].item())
                    elif "intronic" in pas_id:
                        pas_class = 2
                    elif "proximal" in pas_id:
                        pas_class = 0
                    elif "distal" in pas_id:
                        pas_class = 1
                    else:
                        pas_class = 3
                    if pas_class == 2:
                        iso_component[iso_idx] = 4
                        iso_sign[iso_idx] = -1.0
                    elif pas_class == 0:
                        iso_component[iso_idx] = 3
                    elif pas_class == 1:
                        iso_component[iso_idx] = 2
                    elif pas_coords is not None and pas_coords[pas_idx] < 0.5:
                        iso_component[iso_idx] = 3

                region_to_iso = data[etype_ri].edge_index
                region_component = torch.full(
                    (z_dict["regulatory_region"].size(0),),
                    2,
                    dtype=torch.long,
                    device=z_iso.device,
                )
                region_sign = torch.ones_like(region_component, dtype=iv.dtype)
                if region_to_iso.numel() > 0:
                    region_component[region_to_iso[0]] = iso_component[region_to_iso[1]]
                    region_sign[region_to_iso[0]] = iso_sign[region_to_iso[1]]
                intrinsic_response = pert_scalar.squeeze(-1).unsqueeze(1) * iv
                ei_rb = data[etype_rb].edge_index
                region_prior = torch.zeros_like(region_sign)
                region_prior.index_add_(
                    0,
                    ei_rb[1],
                    intrinsic_response[ei_rb[0], region_component[ei_rb[1]]]
                    * region_sign[ei_rb[1]],
                )
                iso_prior_effect.index_add_(0, region_to_iso[1], region_prior[region_to_iso[0]])
            pred_delta_iso = pred_delta_iso.clone()
            pred_delta_iso[:, 2] = pred_delta_iso[:, 2] + iso_prior_effect

        return {
            "gene": pred_delta_gene,
            "utr_isoform": pred_delta_iso,
        }


class UTRNNetHeteroGNN(nn.Module):
    """Two-layer heterogeneous message-passing encoder for `cell-regulatory-state/v0.1` graphs."""

    def __init__(
        self,
        hidden_channels: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        allowed_edge_categories: tuple[str, ...] = EDGE_CATEGORIES,
        use_evidence_tiers: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.dropout = float(dropout)
        self.allowed_edge_categories = tuple(allowed_edge_categories)
        self.use_evidence_tiers = bool(use_evidence_tiers)

        self.input_proj = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        for ntype in NODE_TYPES:
            in_dim = len(NODE_FEATURE_SCHEMAS[ntype])
            self.input_proj[ntype] = nn.Sequential(
                nn.Linear(in_dim * 2, self.hidden_channels),
                nn.LayerNorm(self.hidden_channels),
                nn.GELU(),
            )
            self.decoders[ntype] = nn.Sequential(
                nn.Linear(self.hidden_channels, self.hidden_channels),
                nn.LayerNorm(self.hidden_channels),
                nn.GELU(),
                nn.Linear(self.hidden_channels, in_dim),
            )

        self.layers = nn.ModuleList(
            [
                TypedHeteroMessagePassingLayer(
                    hidden_channels=self.hidden_channels,
                    heads=self.heads,
                    dropout=self.dropout,
                    allowed_edge_categories=self.allowed_edge_categories,
                    use_evidence_tiers=self.use_evidence_tiers,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.perturbation_head = PerturbationConditionedHead(hidden_channels=self.hidden_channels)

    def encode(self, data: HeteroData) -> dict[str, torch.Tensor]:
        """Encode node features and typed regulatory topology into `hidden_channels` embeddings."""
        z_dict: dict[str, torch.Tensor] = {}
        for ntype in data.node_types:
            if ntype not in self.input_proj:
                continue
            x = data[ntype].x
            mask = data[ntype].x_missing_mask
            if x.shape[0] == 0:
                z_dict[ntype] = torch.zeros((0, self.hidden_channels), dtype=x.dtype, device=x.device)
                continue
            obs = (~mask).to(x.dtype)
            x_clean = x * obs
            z_dict[ntype] = self.input_proj[ntype](torch.cat([x_clean, obs], dim=-1))

        for layer in self.layers:
            z_dict = layer(z_dict, data)
        return z_dict

    def decode(self, z_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Decode latent embeddings back to node feature space for masked feature reconstruction."""
        pred_dict: dict[str, torch.Tensor] = {}
        for ntype, z in z_dict.items():
            if ntype not in self.decoders:
                continue
            if z.shape[0] == 0:
                out_dim = len(NODE_FEATURE_SCHEMAS[ntype])
                pred_dict[ntype] = torch.zeros((0, out_dim), dtype=z.dtype, device=z.device)
            else:
                pred_dict[ntype] = self.decoders[ntype](z)
        return pred_dict

    def forward(self, data: HeteroData) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Execute forward pass returning `(reconstructed_features_dict, latent_embeddings_dict)`."""
        z_dict = self.encode(data)
        pred_dict = self.decode(z_dict)
        return pred_dict, z_dict

    def predict_perturbation_delta(
        self,
        data: HeteroData,
        regulator_perturbation: torch.Tensor,
        baseline_subtraction: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Predict post-perturbation state deltas from a regulator perturbation vector.

        When `baseline_subtraction=True` (default), subtracts the unperturbed baseline response
        (perturbation = 0.0) so the output represents the net differential response (treated minus vehicle).
        """
        z_dict = self.encode(data)
        out_pert = self.perturbation_head(z_dict, data, regulator_perturbation)
        if not baseline_subtraction:
            return out_pert

        zero_pert = torch.zeros_like(regulator_perturbation)
        out_base = self.perturbation_head(z_dict, data, zero_pert)
        return {
            nt: out_pert[nt] - out_base[nt]
            for nt in out_pert
        }
