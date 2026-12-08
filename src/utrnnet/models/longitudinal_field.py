"""Phase 4: Longitudinal Vector Field supervised by Waddington-OT & CellRank 2 distributional pushforward."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Sequence
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.utils import softmax as pyg_softmax

from utrnnet.contracts.mammary_longitudinal import (
    CANONICAL_MAMMARY_EPOCHS_V02,
    MAMMARY_CONTRACT_V02_VERSION,
    MammaryOTTransitionSpec,
    MammaryV02StateRecord,
    validate_mammary_v02_cohort,
)
from utrnnet.data.factorized_mammary import (
    N_EPOCHS,
    STATE_DIM,
    FactorizedMammaryBatch,
    FactorizedMammaryDataset,
    _compute_rank_pos,
    build_synthetic_mammary_cohort,
)
from utrnnet.models.simplex_field import (
    UTRNNetV02Output,
    UTRNNetV02SimplexModel,
    compute_masked_dirichlet_multinomial_nll,
    compute_masked_simplex_jsd,
    derive_apa_metrics_from_simplex_torch,
)

IntegratorType = Literal["euler", "rk2"]

EPOCH_IDX_TO_LABEL: dict[int, str] = {idx: lbl for lbl, idx in CANONICAL_MAMMARY_EPOCHS_V02.items()}
CR2_FATE_SLICE = slice(3, 7)
EPOCH_ONEHOT_SLICE = slice(8, 16)

LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY = (
    "UTRNNet v0.2 MammaryLongitudinalVectorField models a quasi-steady optimal-transport "
    "regulatory vector field over distributional population/metacell snapshots "
    "(T_mc(epoch_t -> epoch_{t+1}) and CellRank 2 fate vectors, allow_cell_level_pairing=False). "
    "It does NOT pair individual destructive single-cell snapshots 1-to-1 and does NOT "
    "identify biochemical SLAM-seq synthesis/degradation kinetic rate constants (k_syn, k_deg)."
)


def assert_no_cell_level_pairing(allow_cell_level_pairing: bool, *, context: str = "") -> None:
    """Hard guard rejecting any attempt to enable 1-to-1 destructive single-cell pairing."""
    if bool(allow_cell_level_pairing):
        prefix = f"[{context}] " if context else ""
        raise ValueError(
            f"{prefix}allow_cell_level_pairing=True is strictly forbidden under "
            f"{MAMMARY_CONTRACT_V02_VERSION}: destructive cross-sectional scRNA-seq snapshots "
            "must only be supervised via distributional Waddington-OT / CellRank 2 pushforward."
        )


def compute_sinkhorn_w2_distance(
    x_pred: torch.Tensor,
    x_tgt: torch.Tensor,
    *,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    eps: float = 0.1,
    n_iters: int = 30,
) -> torch.Tensor:
    """Compute debiased entropic Sinkhorn W2 divergence between two weighted empirical distributions.

    Uses stabilized log-domain Sinkhorn updates on dimension-normalized squared Euclidean cost.
    """
    n_src, d_dim = x_pred.shape
    n_tgt = x_tgt.shape[0]
    if n_src == 0 or n_tgt == 0:
        return x_pred.sum() * 0.0

    dev = x_pred.device
    dt = x_pred.dtype
    scale = float(max(d_dim, 1))

    if a is None:
        a_w = torch.full((n_src,), 1.0 / float(n_src), device=dev, dtype=dt)
    else:
        a_w = a.to(device=dev, dtype=dt).clamp(min=0.0)
        a_w = a_w / a_w.sum().clamp(min=1e-12)

    if b is None:
        b_w = torch.full((n_tgt,), 1.0 / float(n_tgt), device=dev, dtype=dt)
    else:
        b_w = b.to(device=dev, dtype=dt).clamp(min=0.0)
        b_w = b_w / b_w.sum().clamp(min=1e-12)

    def _ot_eps(u_x: torch.Tensor, v_x: torch.Tensor, w_u: torch.Tensor, w_v: torch.Tensor) -> torch.Tensor:
        cost = torch.cdist(u_x, v_x, p=2.0).pow(2) / scale
        log_k = -cost / float(max(eps, 1e-4))
        log_u = torch.log(w_u.clamp(min=1e-12))
        log_v = torch.log(w_v.clamp(min=1e-12))
        f = torch.zeros_like(log_u)
        g = torch.zeros_like(log_v)
        for _ in range(int(n_iters)):
            f = log_u - torch.logsumexp(log_k + g.unsqueeze(0), dim=1)
            g = log_v - torch.logsumexp(log_k + f.unsqueeze(1), dim=0)
        log_pi = f.unsqueeze(1) + log_k + g.unsqueeze(0)
        pi = torch.exp(log_pi)
        return (pi * cost).sum()

    ot_ab = _ot_eps(x_pred, x_tgt, a_w, b_w)
    ot_aa = _ot_eps(x_pred, x_pred, a_w, a_w)
    ot_bb = _ot_eps(x_tgt, x_tgt, b_w, b_w)
    return torch.clamp(ot_ab - 0.5 * (ot_aa + ot_bb), min=0.0)


@dataclass
class EpochTransportCoupling:
    """Distributional Waddington-OT transition coupling between two chronological epochs."""

    step_id: str
    source_epoch_idx: int
    target_epoch_idx: int
    source_indices: torch.Tensor
    target_indices: torch.Tensor
    transport_matrix: torch.Tensor
    source_epoch_label: str = ""
    target_epoch_label: str = ""
    allow_cell_level_pairing: bool = False
    transition_spec: MammaryOTTransitionSpec | None = None
    cellrank2_matrix: torch.Tensor | None = None

    def __post_init__(self) -> None:
        assert_no_cell_level_pairing(self.allow_cell_level_pairing, context=f"EpochTransportCoupling:{self.step_id}")
        if not 0 <= self.source_epoch_idx < self.target_epoch_idx < N_EPOCHS:
            raise ValueError(
                f"EpochTransportCoupling {self.step_id} must advance forward in epoch order: "
                f"{self.source_epoch_idx} -> {self.target_epoch_idx}."
            )
        self.source_indices = self.source_indices.to(torch.long)
        self.target_indices = self.target_indices.to(torch.long)
        self.transport_matrix = self.transport_matrix.to(torch.float32)

        n_src = int(self.source_indices.numel())
        n_tgt = int(self.target_indices.numel())
        if n_src == 0 or n_tgt == 0:
            raise ValueError(f"EpochTransportCoupling {self.step_id} has empty source or target indices.")
        if self.transport_matrix.shape != (n_src, n_tgt):
            raise ValueError(
                f"transport_matrix shape {tuple(self.transport_matrix.shape)} != ({n_src}, {n_tgt})."
            )
        if not bool(torch.isfinite(self.transport_matrix).all()) or bool((self.transport_matrix < -1e-7).any()):
            raise ValueError(f"transport_matrix for {self.step_id} must be finite and non-negative.")

        t_clean = self.transport_matrix.clamp(min=0.0)
        row_sums = t_clean.sum(dim=1, keepdim=True)
        if bool((row_sums <= 1e-8).any()):
            raise ValueError(f"transport_matrix for {self.step_id} contains zero-mass source rows.")
        self.transport_matrix = t_clean / row_sums
        if self.cellrank2_matrix is not None:
            kernel = self.cellrank2_matrix.to(torch.float32)
            if kernel.shape != (n_src, n_tgt) or not bool(torch.isfinite(kernel).all()) or bool((kernel < 0).any()):
                raise ValueError(f"CellRank 2 matrix for {self.step_id} must match OT shape and be finite and non-negative.")
            self.cellrank2_matrix = kernel

        if not self.source_epoch_label:
            self.source_epoch_label = EPOCH_IDX_TO_LABEL.get(int(self.source_epoch_idx), f"E{self.source_epoch_idx}")
        if not self.target_epoch_label:
            self.target_epoch_label = EPOCH_IDX_TO_LABEL.get(int(self.target_epoch_idx), f"E{self.target_epoch_idx}")


@dataclass
class LongitudinalTransitionBatch:
    """Distributional epoch-transition batch carrying source/target metacells and OT matrix T."""

    step_id: str
    source_epoch_idx: int
    target_epoch_idx: int
    src_batch: FactorizedMammaryBatch
    tgt_batch: FactorizedMammaryBatch
    transport_matrix: torch.Tensor
    allow_cell_level_pairing: bool = False
    cellrank2_matrix: torch.Tensor | None = None

    def __post_init__(self) -> None:
        assert_no_cell_level_pairing(
            self.allow_cell_level_pairing, context=f"LongitudinalTransitionBatch:{self.step_id}"
        )

    def to(self, device: torch.device | str) -> "LongitudinalTransitionBatch":
        dev = torch.device(device)
        return LongitudinalTransitionBatch(
            step_id=self.step_id,
            source_epoch_idx=self.source_epoch_idx,
            target_epoch_idx=self.target_epoch_idx,
            src_batch=self.src_batch.to(dev),
            tgt_batch=self.tgt_batch.to(dev),
            transport_matrix=self.transport_matrix.to(dev),
            allow_cell_level_pairing=self.allow_cell_level_pairing,
            cellrank2_matrix=self.cellrank2_matrix.to(dev) if self.cellrank2_matrix is not None else None,
        )

    @torch.no_grad()
    def cellrank2_fate_targets(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Predict target-epoch fates via metacell Markov mass on the transition's support."""
        if self.cellrank2_matrix is None:
            return None
        target_fates = self.tgt_batch.state_vectors[:, CR2_FATE_SLICE].to(self.cellrank2_matrix)
        fate_mass = self.cellrank2_matrix @ target_fates.clamp_min(0.0)
        totals = fate_mass.sum(dim=1, keepdim=True)
        return fate_mass / totals.clamp_min(1e-8), totals.squeeze(1) > 1e-8

    @torch.no_grad()
    def compute_pushforward_targets(self, min_gene_umi: float = 1.0) -> dict[str, torch.Tensor]:
        """Compute empirical distributional Waddington-OT pushforward targets T @ X_tgt."""
        T = self.transport_matrix  # [N_src, N_tgt], row-stochastic
        dev = T.device
        dt = T.dtype

        tgt_s = self.tgt_batch.state_vectors.to(dev, dtype=dt)
        tgt_r = self.tgt_batch.regulator_dosage.to(dev, dtype=dt)
        src_s = self.src_batch.state_vectors.to(dev, dtype=dt)
        src_r = self.src_batch.regulator_dosage.to(dev, dtype=dt)

        state_push = T @ tgt_s
        # Preserve target epoch one-hot cleanly on pushed-forward state
        tgt_ep_oh = torch.zeros((src_s.shape[0], N_EPOCHS), device=dev, dtype=dt)
        tgt_ep_oh[:, int(self.target_epoch_idx)] = 1.0
        state_push[:, EPOCH_ONEHOT_SLICE] = tgt_ep_oh

        cr_fates_push = state_push[:, CR2_FATE_SLICE].clamp(min=0.0)
        cr_fates_push = cr_fates_push / cr_fates_push.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        state_push[:, CR2_FATE_SLICE] = cr_fates_push

        reg_push = (T @ tgt_r).clamp(min=0.0)

        # Gene abundance pushforward masked by target gene_abundance_eval_mask (excludes overlapping regulators)
        tgt_expr = self.tgt_batch.gene_log1p_cp10k.to(dev, dtype=dt)
        tgt_gmask = (
            self.tgt_batch.gene_abundance_eval_mask
            if self.tgt_batch.gene_abundance_eval_mask is not None
            else self.tgt_batch.gene_eval_mask
        ).to(dev, dtype=dt)
        src_gmask = (
            self.src_batch.gene_abundance_eval_mask
            if self.src_batch.gene_abundance_eval_mask is not None
            else self.src_batch.gene_eval_mask
        ).to(dev, dtype=torch.bool)
        expr_w = T @ tgt_gmask  # [N_src, N_genes]
        log1p_mu_push = (T @ (tgt_expr * tgt_gmask)) / expr_w.clamp(min=1e-6)
        valid_gene_mask = src_gmask & (expr_w > 1e-4)

        # Reliable PAS simplex pushforward per gene (requires COMPLETE PAS reliability)
        idx_g = self.tgt_batch.pas_to_gene_idx.to(dev, dtype=torch.long)
        r_pos = self.tgt_batch.pas_rank_pos.to(dev, dtype=dt)
        x_pos = self.tgt_batch.pas_relative_pos.to(dev, dtype=dt)
        s_cls = self.tgt_batch.pas_site_class.to(dev, dtype=torch.long)
        n_genes = tgt_expr.shape[1]

        def _empirical_gene_simplex(batch: FactorizedMammaryBatch) -> tuple[torch.Tensor, torch.Tensor]:
            y_pas = batch.pas_counts.to(dev, dtype=dt).clamp(min=0.0)
            m_pas = batch.pas_reliable_mask.to(dev, dtype=torch.bool)
            g_mask = batch.gene_eval_mask.to(dev, dtype=torch.bool)
            y_rel = torch.where(m_pas, y_pas, torch.zeros_like(y_pas))
            Y_g = torch.zeros((batch.batch_size, n_genes), device=dev, dtype=dt)
            n_rel_g = torch.zeros((batch.batch_size, n_genes), device=dev, dtype=dt)
            n_tot_g = torch.zeros((batch.batch_size, n_genes), device=dev, dtype=dt)
            Y_g.index_add_(1, idx_g, y_rel)
            n_rel_g.index_add_(1, idx_g, m_pas.to(dt))
            n_tot_g.index_add_(1, idx_g, torch.ones_like(y_pas))
            all_pas_reliable = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)
            valid_g = g_mask & all_pas_reliable & (Y_g >= float(min_gene_umi)) & (n_tot_g >= 2.0)
            p_emp = torch.where(
                m_pas & valid_g[:, idx_g],
                y_rel / Y_g[:, idx_g].clamp(min=1.0),
                torch.zeros_like(y_rel),
            )
            return p_emp, valid_g

        p_tgt_emp, tgt_valid_g = _empirical_gene_simplex(self.tgt_batch)
        p_src_emp, src_valid_g = _empirical_gene_simplex(self.src_batch)

        # Push target reliable simplices forward via T, weighted by target reliability per gene
        tgt_rel_w = T @ tgt_valid_g.to(dt)  # [N_src, N_genes]
        p_push_raw = T @ p_tgt_emp  # [N_src, N_pas]
        pas_probs_push = p_push_raw / tgt_rel_w[:, idx_g].clamp(min=1e-6)
        # Fallback uniform simplex on invalid genes so simplex sums cleanly to 1
        k_per_gene = torch.zeros((n_genes,), device=dev, dtype=dt)
        k_per_gene.index_add_(0, idx_g, torch.ones(p_tgt_emp.shape[1], device=dev, dtype=dt))
        unif = (1.0 / k_per_gene[idx_g].clamp(min=1.0)).unsqueeze(0).expand(src_s.shape[0], -1)
        valid_apa_tgt = tgt_rel_w > 1e-4
        pas_probs_push = torch.where(valid_apa_tgt[:, idx_g], pas_probs_push, unif)
        # Normalize numerically per gene
        p_sum_g = torch.zeros((src_s.shape[0], n_genes), device=dev, dtype=dt)
        p_sum_g.index_add_(1, idx_g, pas_probs_push)
        pas_probs_push = pas_probs_push / p_sum_g[:, idx_g].clamp(min=1e-8)

        apa_push = derive_apa_metrics_from_simplex_torch(
            pas_probs_push, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes
        )
        apa_src = derive_apa_metrics_from_simplex_torch(
            torch.where(src_valid_g[:, idx_g], p_src_emp, unif),
            idx_g,
            r_pos,
            x_pos,
            s_cls,
            n_genes=n_genes,
        )
        valid_delta_apa = src_valid_g & valid_apa_tgt

        src_expr = self.src_batch.gene_log1p_cp10k.to(dev, dtype=dt)
        return {
            "state_push": state_push,
            "reg_push": reg_push,
            "cr_fates_push": cr_fates_push,
            "delta_state_push": state_push - src_s,
            "delta_reg_push": reg_push - src_r,
            "log1p_mu_push": log1p_mu_push,
            "delta_log1p_mu_push": log1p_mu_push - src_expr,
            "valid_gene_mask": valid_gene_mask,
            "pas_probs_push": pas_probs_push,
            "valid_apa_tgt_mask": valid_apa_tgt,
            "valid_delta_apa_mask": valid_delta_apa,
            "si_push": apa_push["shortening_index"],
            "m_genomic_push": apa_push["magnetization_genomic"],
            "ipa_push": apa_push["ipa_fraction"],
            "entropy_push": apa_push["apa_entropy"],
            "delta_si_push": apa_push["shortening_index"] - apa_src["shortening_index"],
            "delta_m_genomic_push": apa_push["magnetization_genomic"] - apa_src["magnetization_genomic"],
            "delta_ipa_push": apa_push["ipa_fraction"] - apa_src["ipa_fraction"],
            "delta_entropy_push": apa_push["apa_entropy"] - apa_src["apa_entropy"],
            "tgt_state": tgt_s,
            "tgt_reg": tgt_r,
            "tgt_marginal": T.mean(dim=0),
        }


class LongitudinalPushforwardDataset:
    """Dataset of metacell observations paired strictly via Waddington-OT epoch couplings."""

    def __init__(
        self,
        dataset: FactorizedMammaryDataset,
        couplings: Sequence[EpochTransportCoupling],
        *,
        allow_cell_level_pairing: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="LongitudinalPushforwardDataset")
        self.dataset = dataset
        self.couplings = list(couplings)
        self.allow_cell_level_pairing = False
        self.metadata = metadata or {}

        for cp in self.couplings:
            assert_no_cell_level_pairing(cp.allow_cell_level_pairing, context=f"coupling:{cp.step_id}")

    def __len__(self) -> int:
        return len(self.couplings)

    @property
    def step_ids(self) -> list[str]:
        return [c.step_id for c in self.couplings]

    @property
    def endpoint_indices(self) -> torch.Tensor:
        """Distinct row positions used by the selected transitions."""
        if not self.couplings:
            return torch.empty(0, dtype=torch.long)
        return torch.cat([
            indices.cpu()
            for coupling in self.couplings
            for indices in (coupling.source_indices, coupling.target_indices)
        ]).unique()

    @property
    def scaffold_graph(self) -> HeteroData | None:
        return self.dataset.scaffold_graph

    def subset_by_steps(self, step_ids: Sequence[str]) -> "LongitudinalPushforwardDataset":
        keep = set(step_ids)
        sub_couplings = [c for c in self.couplings if c.step_id in keep]
        return LongitudinalPushforwardDataset(
            self.dataset,
            sub_couplings,
            allow_cell_level_pairing=False,
            metadata={**self.metadata, "step_filter": sorted(keep)},
        )

    def get_transition_batch(
        self,
        coupling_idx: int,
        *,
        attach_scaffold: bool = True,
        allow_cell_level_pairing: bool = False,
    ) -> LongitudinalTransitionBatch:
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="get_transition_batch")
        cp = self.couplings[coupling_idx]
        src_batch = self.dataset.as_batch(cp.source_indices.tolist(), attach_scaffold=attach_scaffold)
        tgt_batch = self.dataset.as_batch(cp.target_indices.tolist(), attach_scaffold=attach_scaffold)
        return LongitudinalTransitionBatch(
            step_id=cp.step_id,
            source_epoch_idx=cp.source_epoch_idx,
            target_epoch_idx=cp.target_epoch_idx,
            src_batch=src_batch,
            tgt_batch=tgt_batch,
            transport_matrix=cp.transport_matrix.clone(),
            allow_cell_level_pairing=False,
            cellrank2_matrix=cp.cellrank2_matrix,
        )

    def iter_transitions(
        self,
        *,
        shuffle: bool = False,
        attach_scaffold: bool = False,
        seed: int = 42,
        allow_cell_level_pairing: bool = False,
    ) -> list[LongitudinalTransitionBatch]:
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="iter_transitions")
        order = list(range(len(self.couplings)))
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)
        return [self.get_transition_batch(i, attach_scaffold=attach_scaffold) for i in order]

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        tier: Literal["tier_a", "tier_b", "tier_b_only", "all"] = "tier_b",
        split: Literal["train", "val", "test", "all"] = "all",
        split_strategy: Literal["replicate", "epoch", "gene"] = "replicate",
        scaffold_graph: HeteroData | None = None,
        gene_ensembl_ids: Sequence[str] | None = None,
        max_genes: int = 120,
        min_pas_sites: int = 2,
        include_niche: bool = False,
        allow_cell_level_pairing: bool = False,
        seed: int = 42,
    ) -> "LongitudinalPushforwardDataset":
        """Load metacell observations and Waddington-OT couplings from `utrnnet_v02_bundle/`."""
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="LongitudinalPushforwardDataset.from_bundle")
        bdir = Path(bundle_dir)

        manifest_path = bdir / "dynamics" / "mammary_longitudinal_manifest_v0_2.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("allow_cell_level_pairing", False):
            raise ValueError(f"Manifest {manifest_path} violates allow_cell_level_pairing=False!")

        if scaffold_graph is None and gene_ensembl_ids is None:
            gene_catalog = pd.read_parquet(
                bdir / "catalogs" / "genes_catalog_mm10.parquet",
                columns=["ensembl_id_mouse", "is_active", "is_ifibyne_landmark", "pas_count"],
            )
            candidates = gene_catalog.loc[gene_catalog["is_active"] & (gene_catalog["pas_count"] >= min_pas_sites)]
            # Keep landmarks first and use stable IDs rather than held-out expression to rank the panel.
            gene_ensembl_ids = candidates.sort_values(
                ["is_ifibyne_landmark", "ensembl_id_mouse"], ascending=[False, True],
            )["ensembl_id_mouse"].head(max_genes).astype(str).tolist()

        dataset = FactorizedMammaryDataset.from_bundle(
            bdir,
            resolution="metacell",
            tier=tier,
            split=split,
            split_strategy=split_strategy,
            scaffold_graph=scaffold_graph,
            gene_ensembl_ids=gene_ensembl_ids,
            max_genes=max_genes,
            min_pas_sites=min_pas_sites,
            include_niche=include_niche,
            seed=seed,
        )

        ot_npz = np.load(bdir / "dynamics" / "ot_epoch_couplings_8epochs.npz", allow_pickle=True)
        ot_mc_ids = [str(x) for x in ot_npz["metacell_ids"]]
        ds_id_to_pos = {sid: idx for idx, sid in enumerate(dataset.sample_ids)}
        cellrank2 = None
        if (bdir / "dynamics" / "cellrank2_transition_matrix.npz").is_file():
            ot_mc_indices = ot_npz["metacell_idxs"]
            if len(ot_mc_ids) != len(ot_mc_indices) or len(set(ot_mc_ids)) != len(ot_mc_ids):
                raise ValueError("CellRank 2 metacell mapping must align unique Waddington-OT IDs and indices.")
            # Align the coarsened kernel to the very same IDs and order as the OT artifact.
            cellrank2 = coarsen_cellrank2_to_metacells(bdir, ot_mc_indices)

        couplings: list[EpochTransportCoupling] = []
        for t_idx in range(N_EPOCHS - 1):
            step_id = f"E{t_idx}_to_E{t_idx + 1}"
            key_data = f"metacell_{step_id}_data"
            if key_data not in ot_npz:
                continue

            src_pos_in_ot = ot_npz[f"metacell_{step_id}_src_idx"].astype(np.int64)
            dst_pos_in_ot = ot_npz[f"metacell_{step_id}_dst_idx"].astype(np.int64)
            shape = tuple(int(v) for v in ot_npz[f"metacell_{step_id}_shape"])
            T_csr = sp.csr_matrix(
                (
                    ot_npz[f"metacell_{step_id}_data"],
                    ot_npz[f"metacell_{step_id}_indices"],
                    ot_npz[f"metacell_{step_id}_indptr"],
                ),
                shape=shape,
            ).toarray().astype(np.float32)

            src_ds_pairs = [(i, ds_id_to_pos[ot_mc_ids[int(ot_i)]]) for i, ot_i in enumerate(src_pos_in_ot) if ot_mc_ids[int(ot_i)] in ds_id_to_pos]
            dst_ds_pairs = [(j, ds_id_to_pos[ot_mc_ids[int(ot_j)]]) for j, ot_j in enumerate(dst_pos_in_ot) if ot_mc_ids[int(ot_j)] in ds_id_to_pos]
            if not src_ds_pairs or not dst_ds_pairs:
                continue

            src_ot_keep = np.array([p[0] for p in src_ds_pairs], dtype=np.int64)
            src_ds_idx = np.array([p[1] for p in src_ds_pairs], dtype=np.int64)
            dst_ot_keep = np.array([p[0] for p in dst_ds_pairs], dtype=np.int64)
            dst_ds_idx = np.array([p[1] for p in dst_ds_pairs], dtype=np.int64)

            T_sub = T_csr[np.ix_(src_ot_keep, dst_ot_keep)]
            row_sums = T_sub.sum(axis=1)
            valid_rows = row_sums > 1e-8
            if not np.any(valid_rows):
                continue
            T_sub = T_sub[valid_rows]
            src_ds_idx = src_ds_idx[valid_rows]
            T_sub = T_sub / T_sub.sum(axis=1, keepdims=True)
            kernel_sub = None
            if cellrank2 is not None:
                src_mc = src_pos_in_ot[src_ot_keep[valid_rows]]
                tgt_mc = dst_pos_in_ot[dst_ot_keep]
                kernel_sub = torch.from_numpy(cellrank2[np.ix_(src_mc, tgt_mc)])

            couplings.append(
                EpochTransportCoupling(
                    step_id=step_id,
                    source_epoch_idx=t_idx,
                    target_epoch_idx=t_idx + 1,
                    source_indices=torch.from_numpy(src_ds_idx),
                    target_indices=torch.from_numpy(dst_ds_idx),
                    transport_matrix=torch.from_numpy(T_sub),
                    allow_cell_level_pairing=False,
                    cellrank2_matrix=kernel_sub,
                )
            )

        return cls(
            dataset,
            couplings,
            allow_cell_level_pairing=False,
            metadata={
                "bundle_dir": str(bdir),
                "contract_version": MAMMARY_CONTRACT_V02_VERSION,
                "manifest_schema_version": manifest.get("schema_version"),
                "allow_cell_level_pairing": False,
                "tier": tier,
                "split": split,
                "split_strategy": split_strategy,
            },
        )


def coarsen_cellrank2_to_metacells(
    bundle_dir: Path | str,
    metacell_idxs: Sequence[int],
    *,
    allow_cell_level_pairing: bool = False,
) -> np.ndarray:
    """Coarsen the epithelial CellRank 2 Markov kernel to metacell distributions (no cell pairing)."""
    assert_no_cell_level_pairing(allow_cell_level_pairing, context="coarsen_cellrank2_to_metacells")
    bdir = Path(bundle_dir)
    cm = pd.read_parquet(bdir / "metadata" / "cell_metadata.parquet")
    epi = cm[cm["is_epithelial"].astype(bool)].reset_index(drop=True)
    cr_csr = sp.load_npz(bdir / "dynamics" / "cellrank2_transition_matrix.npz")
    if cr_csr.shape != (len(epi), len(epi)):
        raise ValueError(f"CR2 matrix shape {cr_csr.shape} does not match epithelial cell count {len(epi)}.")
    if not np.isfinite(cr_csr.data).all() or (cr_csr.data < 0).any():
        raise ValueError("CR2 matrix must be finite and non-negative.")

    mc_to_pos = {int(m): i for i, m in enumerate(metacell_idxs)}
    n_mc = len(metacell_idxs)
    if len(mc_to_pos) != n_mc:
        raise ValueError("CR2 coarsening requires unique metacell indices.")
    col_map = np.array([mc_to_pos.get(int(m), -1) for m in epi["metacell_idx"].to_numpy()], dtype=np.int64)
    valid_cells = col_map >= 0

    # Indicator matrix M: [N_cells, N_mc]
    rows = np.where(valid_cells)[0]
    cols = col_map[valid_cells]
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(epi), n_mc))
    counts = np.asarray(M.sum(axis=0)).ravel().clip(min=1.0)
    # Row-averaged metacell Markov kernel: diag(1/n_c) @ M^T @ P_cr @ M
    P_mc = (M.T @ cr_csr @ M).toarray().astype(np.float32)
    P_mc = P_mc / counts[:, None]
    row_sums = P_mc.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 1e-8, row_sums, 1.0)
    return P_mc / row_sums


class CoupledStateRegulatorVelocity(nn.Module):
    """Continuous-time coupled ODE velocity f_theta(t, s, r, epoch_cond) in factorized (s, r) space."""

    def __init__(
        self,
        *,
        state_dim: int = STATE_DIM,
        hidden_channels: int = 64,
        n_epochs: int = N_EPOCHS,
    ) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_channels = int(hidden_channels)
        self.n_epochs = int(n_epochs)

        # Regulator feature encoder: [r_j, v_intrinsic_j (5D)] -> D
        self.reg_feat_enc = nn.Sequential(
            nn.Linear(6, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
        )
        # Global developmental context encoder: [pt, ent, mellon, cr_probs(4), src_ep_norm, tgt_ep_norm, dt_ep_norm, t(1), reg_mean(D), reg_max(D)]
        ctx_in_dim = 3 + 4 + 4 + self.hidden_channels * 2
        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_in_dim, self.hidden_channels),
            nn.LayerNorm(self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, self.hidden_channels),
            nn.GELU(),
        )
        self.cont_vel_head = nn.Linear(self.hidden_channels, 3)
        self.fate_vel_head = nn.Linear(self.hidden_channels, 4)
        self.reg_vel_head = nn.Sequential(
            nn.Linear(self.hidden_channels * 2, self.hidden_channels),
            nn.GELU(),
            nn.Linear(self.hidden_channels, 1),
        )
        # Small near-zero initialization (non-zero so ctx_enc receives gradients from step 1)
        nn.init.xavier_uniform_(self.cont_vel_head.weight, gain=0.05)
        nn.init.zeros_(self.cont_vel_head.bias)
        nn.init.xavier_uniform_(self.fate_vel_head.weight, gain=0.05)
        nn.init.zeros_(self.fate_vel_head.bias)
        nn.init.xavier_uniform_(self.reg_vel_head[-1].weight, gain=0.05)
        nn.init.zeros_(self.reg_vel_head[-1].bias)

    def forward(
        self,
        t_scalar: torch.Tensor,  # [] or [B, 1]
        cont_state: torch.Tensor,  # [B, 3] -> (pt, ent, mellon)
        fate_logits: torch.Tensor,  # [B, 4]
        reg_dosage: torch.Tensor,  # [B, R]
        v_intrinsic: torch.Tensor,  # [R, 5]
        epoch_pair_cond: torch.Tensor,  # [B, 2 * n_epochs]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_reg = reg_dosage.shape
        dev = reg_dosage.device
        dt = reg_dosage.dtype

        if t_scalar.ndim == 0:
            t_col = t_scalar.to(device=dev, dtype=dt).view(1, 1).expand(bsz, 1)
        else:
            t_col = t_scalar.to(device=dev, dtype=dt).view(bsz, 1)

        if n_reg > 0:
            iv_exp = v_intrinsic.to(device=dev, dtype=dt).unsqueeze(0).expand(bsz, -1, -1)
            reg_in = torch.cat([reg_dosage.unsqueeze(-1), iv_exp], dim=-1)  # [B, R, 6]
            h_reg = self.reg_feat_enc(reg_in)  # [B, R, D]
            h_reg_pool = torch.cat([h_reg.mean(dim=1), h_reg.max(dim=1).values], dim=-1)  # [B, 2D]
        else:
            h_reg = torch.zeros((bsz, 0, self.hidden_channels), device=dev, dtype=dt)
            h_reg_pool = torch.zeros((bsz, self.hidden_channels * 2), device=dev, dtype=dt)

        f_probs = F.softmax(fate_logits, dim=-1)
        ctx_in = torch.cat([cont_state, f_probs, epoch_pair_cond, t_col, h_reg_pool], dim=-1)
        h_ctx = self.ctx_enc(ctx_in)  # [B, D]

        d_cont = self.cont_vel_head(h_ctx)
        d_fate = self.fate_vel_head(h_ctx)
        if n_reg > 0:
            h_ctx_exp = h_ctx.unsqueeze(1).expand(-1, n_reg, -1)
            d_reg = self.reg_vel_head(torch.cat([h_reg, h_ctx_exp], dim=-1)).squeeze(-1)
        else:
            d_reg = torch.zeros((bsz, 0), device=dev, dtype=dt)
        return d_cont, d_fate, d_reg


@dataclass
class LongitudinalVectorFieldOutput:
    """Structured output of a single-step distributional pushforward transition."""

    src_output: UTRNNetV02Output
    next_output: UTRNNetV02Output
    pred_next_state: torch.Tensor
    pred_next_reg: torch.Tensor
    pred_next_cr_fates: torch.Tensor
    delta_state: torch.Tensor
    delta_reg: torch.Tensor
    delta_pas_logits: torch.Tensor
    delta_pas_probs: torch.Tensor
    delta_log1p_mu: torch.Tensor
    delta_apa_metrics: dict[str, torch.Tensor]


@dataclass
class LongitudinalRolloutResult:
    """Multi-step discrete trajectory rollout across developmental epochs."""

    epoch_sequence: list[int]
    states: list[torch.Tensor]
    regulators: list[torch.Tensor]
    pas_probs: list[torch.Tensor]
    log1p_mu_gene: list[torch.Tensor]
    apa_metrics: list[dict[str, torch.Tensor]]


class MammaryLongitudinalVectorField(nn.Module):
    """Coupled ODE/Euler/RK2 pushforward vector field over factorized (s_c, r_c) and UTRNNet v0.2 decoders."""

    epistemic_boundary: str = LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY

    def __init__(
        self,
        *,
        simplex_model: UTRNNetV02SimplexModel | None = None,
        hidden_channels: int = 64,
        state_dim: int = STATE_DIM,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        integrator: IntegratorType = "rk2",
        n_substeps: int = 2,
        scaffold_graph: HeteroData | None = None,
        edge_chunk_size: int = 16384,
        allow_cell_level_pairing: bool = False,
    ) -> None:
        super().__init__()
        assert_no_cell_level_pairing(allow_cell_level_pairing, context="MammaryLongitudinalVectorField")
        if integrator not in ("euler", "rk2"):
            raise ValueError(f"Unsupported integrator={integrator!r}; expected 'euler' or 'rk2'.")
        if n_substeps < 1:
            raise ValueError(f"n_substeps must be >= 1, got {n_substeps}.")

        self.allow_cell_level_pairing = False
        self.integrator = integrator
        self.n_substeps = int(n_substeps)
        self.state_dim = int(state_dim)

        if simplex_model is not None:
            self.simplex_model = simplex_model
            self.hidden_channels = simplex_model.hidden_channels
        else:
            self.hidden_channels = int(hidden_channels)
            self.simplex_model = UTRNNetV02SimplexModel(
                hidden_channels=self.hidden_channels,
                state_dim=self.state_dim,
                num_layers=num_layers,
                heads=heads,
                dropout=dropout,
                couple_utr_abundance=True,
                scaffold_graph=scaffold_graph,
                edge_chunk_size=edge_chunk_size,
            )

        self.velocity_net = CoupledStateRegulatorVelocity(
            state_dim=self.state_dim,
            hidden_channels=self.hidden_channels,
            n_epochs=N_EPOCHS,
        )
        self.register_buffer("cont_shift", torch.zeros(3, dtype=torch.float32))
        self.register_buffer("cont_scale", torch.ones(3, dtype=torch.float32))

    def set_manifold_normalization(self, cont_shift: torch.Tensor, cont_scale: torch.Tensor) -> None:
        """Set shift/scale buffers for continuous manifold coordinates (pt, ent, mellon)."""
        self.cont_shift.copy_(cont_shift.to(device=self.cont_shift.device, dtype=torch.float32))
        self.cont_scale.copy_(cont_scale.to(device=self.cont_scale.device, dtype=torch.float32).clamp(min=0.1))

    def _integrate_step(
        self,
        src_state: torch.Tensor,
        src_reg: torch.Tensor,
        v_intrinsic: torch.Tensor,
        src_epoch_idx: int,
        tgt_epoch_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = src_state.shape[0]
        dev = src_state.device
        dt = src_state.dtype

        cont_raw = src_state[:, 0:3]
        cont = (cont_raw - self.cont_shift) / self.cont_scale
        f_probs_0 = src_state[:, CR2_FATE_SLICE].clamp(min=1e-4)
        f_probs_0 = f_probs_0 / f_probs_0.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        f_logits = torch.log(f_probs_0)
        reg = src_reg

        denom = float(max(N_EPOCHS - 1, 1))
        src_ep_norm = float(np.clip(src_epoch_idx, 0, N_EPOCHS - 1)) / denom
        tgt_ep_norm = float(np.clip(tgt_epoch_idx, 0, N_EPOCHS - 1)) / denom
        dt_ep_norm = tgt_ep_norm - src_ep_norm
        ep_cond = torch.tensor([src_ep_norm, tgt_ep_norm, dt_ep_norm], device=dev, dtype=dt).unsqueeze(0).expand(bsz, -1)

        src_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=dt)
        tgt_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=dt)
        src_oh[:, int(np.clip(src_epoch_idx, 0, N_EPOCHS - 1))] = 1.0
        tgt_oh[:, int(np.clip(tgt_epoch_idx, 0, N_EPOCHS - 1))] = 1.0

        h = 1.0 / float(self.n_substeps)
        for step_k in range(self.n_substeps):
            t0 = torch.tensor(step_k * h, device=dev, dtype=dt)
            k1_c, k1_f, k1_r = self.velocity_net(t0, cont, f_logits, reg, v_intrinsic, ep_cond)
            if self.integrator == "euler":
                cont = cont + h * k1_c
                f_logits = f_logits + h * k1_f
                reg = reg + h * k1_r
            else:
                # RK2 (Heun's method)
                t1 = torch.tensor((step_k + 1) * h, device=dev, dtype=dt)
                k2_c, k2_f, k2_r = self.velocity_net(
                    t1,
                    cont + h * k1_c,
                    f_logits + h * k1_f,
                    (reg + h * k1_r).clamp(min=0.0),
                    v_intrinsic,
                    ep_cond,
                )
                cont = cont + 0.5 * h * (k1_c + k2_c)
                f_logits = f_logits + 0.5 * h * (k1_f + k2_f)
                reg = reg + 0.5 * h * (k1_r + k2_r)

        cont_phys = cont * self.cont_scale + self.cont_shift
        pred_cr_fates = F.softmax(f_logits, dim=-1)
        pred_next_state = torch.cat(
            [
                cont_phys[:, 0:1].clamp(0.0, 1.0),
                cont_phys[:, 1:3],
                pred_cr_fates,
                src_state[:, 7:8],
                tgt_oh,
            ],
            dim=-1,
        )
        pred_next_reg = reg.clamp(min=0.0)
        return pred_next_state, pred_next_reg, pred_cr_fates

    def forward(
        self,
        scaffold: HeteroData,
        src_state_vectors: torch.Tensor,
        src_regulator_dosage: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        *,
        source_epoch_idx: int,
        target_epoch_idx: int,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
        v_intrinsic: torch.Tensor | None = None,
    ) -> LongitudinalVectorFieldOutput:
        dev = src_state_vectors.device
        v_iv = (
            v_intrinsic.to(dev)
            if v_intrinsic is not None
            else self.simplex_model._get_v_intrinsic(scaffold, dev)
        )

        src_out = self.simplex_model(
            scaffold,
            src_state_vectors,
            src_regulator_dosage,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            pas_reliable_mask=pas_reliable_mask,
            total_umi_per_sample=total_umi_per_sample,
            v_intrinsic=v_iv,
        )

        pred_next_state, pred_next_reg, pred_next_cr_fates = self._integrate_step(
            src_state_vectors,
            src_regulator_dosage,
            v_iv,
            src_epoch_idx=source_epoch_idx,
            tgt_epoch_idx=target_epoch_idx,
        )

        next_out = self.simplex_model(
            scaffold,
            pred_next_state,
            pred_next_reg,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            pas_reliable_mask=None,
            total_umi_per_sample=total_umi_per_sample,
            v_intrinsic=v_iv,
        )

        delta_apa = {
            k: next_out.apa_metrics[k] - src_out.apa_metrics[k]
            for k in src_out.apa_metrics
        }

        return LongitudinalVectorFieldOutput(
            src_output=src_out,
            next_output=next_out,
            pred_next_state=pred_next_state,
            pred_next_reg=pred_next_reg,
            pred_next_cr_fates=pred_next_cr_fates,
            delta_state=pred_next_state - src_state_vectors,
            delta_reg=pred_next_reg - src_regulator_dosage,
            delta_pas_logits=next_out.pas_logits - src_out.pas_logits,
            delta_pas_probs=next_out.pas_probs - src_out.pas_probs,
            delta_log1p_mu=next_out.log1p_mu_cp10k - src_out.log1p_mu_cp10k,
            delta_apa_metrics=delta_apa,
        )

    @torch.no_grad()
    def rollout(
        self,
        scaffold: HeteroData,
        init_state_vectors: torch.Tensor,
        init_regulator_dosage: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        *,
        epoch_sequence: Sequence[int] | None = None,
        start_epoch: int = 0,
        end_epoch: int = 7,
        pas_reliable_mask: torch.Tensor | None = None,
        total_umi_per_sample: torch.Tensor | None = None,
    ) -> LongitudinalRolloutResult:
        """Integrate multi-step discrete trajectory rollout across chronological epochs."""
        if epoch_sequence is None:
            if end_epoch <= start_epoch:
                raise ValueError(f"end_epoch ({end_epoch}) must be > start_epoch ({start_epoch}).")
            ep_seq = list(range(int(start_epoch), int(end_epoch) + 1))
        else:
            ep_seq = [int(e) for e in epoch_sequence]
            if len(ep_seq) < 2:
                raise ValueError("epoch_sequence must contain at least 2 epochs.")

        dev = init_state_vectors.device
        v_iv = self.simplex_model._get_v_intrinsic(scaffold, dev)
        cur_s = init_state_vectors
        cur_r = init_regulator_dosage

        out0 = self.simplex_model(
            scaffold,
            cur_s,
            cur_r,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            pas_reliable_mask=pas_reliable_mask,
            total_umi_per_sample=total_umi_per_sample,
            v_intrinsic=v_iv,
        )
        states = [cur_s]
        regs = [cur_r]
        probs = [out0.pas_probs]
        mus = [out0.log1p_mu_cp10k]
        apas = [out0.apa_metrics]

        for k in range(len(ep_seq) - 1):
            cur_s, cur_r, _ = self._integrate_step(
                cur_s, cur_r, v_iv, src_epoch_idx=ep_seq[k], tgt_epoch_idx=ep_seq[k + 1]
            )
            out_k = self.simplex_model(
                scaffold,
                cur_s,
                cur_r,
                pas_to_gene_idx,
                pas_relative_pos,
                pas_rank_pos,
                pas_site_class,
                pas_reliable_mask=None,
                total_umi_per_sample=total_umi_per_sample,
                v_intrinsic=v_iv,
            )
            states.append(cur_s)
            regs.append(cur_r)
            probs.append(out_k.pas_probs)
            mus.append(out_k.log1p_mu_cp10k)
            apas.append(out_k.apa_metrics)

        return LongitudinalRolloutResult(
            epoch_sequence=ep_seq,
            states=states,
            regulators=regs,
            pas_probs=probs,
            log1p_mu_gene=mus,
            apa_metrics=apas,
        )

    def compute_pushforward_loss(
        self,
        vf_out: LongitudinalVectorFieldOutput,
        t_batch: LongitudinalTransitionBatch,
        *,
        ot_state_weight: float = 4.0,
        sinkhorn_weight: float = 2.0,
        cr2_fate_weight: float = 5.0,
        pas_kl_weight: float = 1.5,
        apa_shift_weight: float = 2.0,
        abundance_weight: float = 2.0,
        src_anchor_weight: float = 0.25,
        min_gene_umi: float = 1.0,
        cellrank2_kernel_weight: float = 5.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Waddington-OT pushforward + CellRank 2 calibration + APA trajectory shift loss."""
        assert_no_cell_level_pairing(t_batch.allow_cell_level_pairing, context="compute_pushforward_loss")
        targets = t_batch.compute_pushforward_targets(min_gene_umi=min_gene_umi)
        dev = vf_out.pred_next_state.device

        # 1. Standardized barycentric OT pushforward matching on continuous manifold & regulators + direction cosine
        pred_cont_n = (vf_out.pred_next_state[:, 0:3] - self.cont_shift) / self.cont_scale
        tgt_cont_n = (targets["state_push"][:, 0:3] - self.cont_shift) / self.cont_scale
        s_loss = F.smooth_l1_loss(pred_cont_n, tgt_cont_n, beta=0.05)
        r_loss = F.smooth_l1_loss(vf_out.pred_next_reg, targets["reg_push"], beta=0.05)

        src_cont_n = (t_batch.src_batch.state_vectors[:, 0:3].to(dev) - self.cont_shift) / self.cont_scale
        pred_disp = torch.cat(
            [pred_cont_n - src_cont_n, vf_out.pred_next_cr_fates - t_batch.src_batch.state_vectors[:, CR2_FATE_SLICE].to(dev), vf_out.delta_reg],
            dim=-1,
        )
        tgt_disp = torch.cat(
            [tgt_cont_n - src_cont_n, targets["cr_fates_push"] - t_batch.src_batch.state_vectors[:, CR2_FATE_SLICE].to(dev), targets["delta_reg_push"]],
            dim=-1,
        )
        disp_norm_ok = tgt_disp.norm(dim=-1) > 1e-4
        if bool(disp_norm_ok.any()):
            cos_loss = (1.0 - F.cosine_similarity(pred_disp[disp_norm_ok], tgt_disp[disp_norm_ok], dim=-1)).mean()
        else:
            cos_loss = pred_disp.sum() * 0.0
        ot_bary_loss = 2.0 * (s_loss + r_loss) + 0.5 * cos_loss

        # 2. Distributional Sinkhorn W2 divergence in normalized [cont_state, cr_fates, reg] space
        tgt_cont_cloud_n = (targets["tgt_state"][:, 0:3] - self.cont_shift) / self.cont_scale
        pred_cloud = torch.cat([pred_cont_n, vf_out.pred_next_cr_fates, vf_out.pred_next_reg], dim=-1)
        tgt_cloud = torch.cat([tgt_cont_cloud_n, targets["tgt_state"][:, CR2_FATE_SLICE], targets["tgt_reg"]], dim=-1)
        sinkhorn_loss = compute_sinkhorn_w2_distance(
            pred_cloud, tgt_cloud, b=targets["tgt_marginal"], eps=0.25, n_iters=20
        )

        # 3. CellRank 2 fate probability calibration (KL + Brier)
        p_cr_pred = vf_out.pred_next_cr_fates.clamp(min=1e-6)
        p_cr_tgt = targets["cr_fates_push"].clamp(min=1e-6)
        cr_kl = (p_cr_tgt * (torch.log(p_cr_tgt) - torch.log(p_cr_pred))).sum(dim=-1).mean()
        cr_brier = (vf_out.pred_next_cr_fates - targets["cr_fates_push"]).pow(2).sum(dim=-1).mean()
        cr_loss = cr_kl + cr_brier

        kernel_loss = p_cr_pred.sum() * 0.0
        if cellrank2_kernel_weight > 0.0:
            kernel_targets = t_batch.cellrank2_fate_targets()
            if kernel_targets is not None:
                kernel_fates, kernel_valid = kernel_targets
                if bool(kernel_valid.any()):
                    kernel_loss = (vf_out.pred_next_cr_fates[kernel_valid] - kernel_fates[kernel_valid]).square().sum(dim=-1).mean()

        # 4. Pushed-forward PAS simplex KL + canonical APA trajectory shift fidelity (masked!)
        idx_g = t_batch.src_batch.pas_to_gene_idx.to(dev)
        valid_apa_tgt = targets["valid_apa_tgt_mask"]
        if bool(valid_apa_tgt.any()):
            p_tgt_site = targets["pas_probs_push"].clamp(min=1e-6)
            p_pred_site = vf_out.next_output.pas_probs.clamp(min=1e-6)
            kl_site = p_tgt_site * (torch.log(p_tgt_site) - torch.log(p_pred_site))
            n_genes = valid_apa_tgt.shape[1]
            kl_gene = torch.zeros((p_tgt_site.shape[0], n_genes), device=dev, dtype=p_tgt_site.dtype)
            kl_gene.index_add_(1, idx_g, kl_site)
            pas_kl_loss = kl_gene[valid_apa_tgt].mean()
        else:
            pas_kl_loss = vf_out.next_output.pas_probs.sum() * 0.0

        valid_delta_apa = targets["valid_delta_apa_mask"]
        if bool(valid_delta_apa.any()):
            d_si_loss = F.smooth_l1_loss(
                vf_out.delta_apa_metrics["shortening_index"][valid_delta_apa],
                targets["delta_si_push"][valid_delta_apa],
            )
            d_mg_loss = F.smooth_l1_loss(
                vf_out.delta_apa_metrics["magnetization_genomic"][valid_delta_apa],
                targets["delta_m_genomic_push"][valid_delta_apa],
            )
            d_ipa_loss = F.smooth_l1_loss(
                vf_out.delta_apa_metrics["ipa_fraction"][valid_delta_apa],
                targets["delta_ipa_push"][valid_delta_apa],
            )
            apa_shift_loss = d_si_loss + d_mg_loss + d_ipa_loss
        else:
            apa_shift_loss = vf_out.next_output.pas_probs.sum() * 0.0

        # 5. Pushed-forward depth-normalized CP10k log1p_mu & Delta log1p_mu abundance loss (masked by gene_abundance_eval_mask)
        valid_g = targets["valid_gene_mask"]
        if bool(valid_g.any()):
            mu_next_loss = F.huber_loss(
                vf_out.next_output.log1p_mu_cp10k[valid_g],
                targets["log1p_mu_push"][valid_g],
                delta=1.0,
            )
            d_mu_loss = F.huber_loss(
                vf_out.delta_log1p_mu[valid_g],
                targets["delta_log1p_mu_push"][valid_g],
                delta=1.0,
            )
            expr_shift_loss = mu_next_loss + d_mu_loss
        else:
            expr_shift_loss = vf_out.next_output.log1p_mu_cp10k.sum() * 0.0

        # 6. Source snapshot anchor loss (raw count exposure-scaled + gene_abundance_eval_mask)
        if src_anchor_weight > 0.0:
            src_loss, _ = self.simplex_model.compute_loss(
                vf_out.src_output,
                pas_counts=t_batch.src_batch.pas_counts,
                pas_to_gene_idx=idx_g,
                gene_counts=t_batch.src_batch.gene_counts,
                gene_log1p_cp10k=t_batch.src_batch.gene_log1p_cp10k,
                pas_reliable_mask=t_batch.src_batch.pas_reliable_mask,
                gene_eval_mask=t_batch.src_batch.gene_eval_mask,
                gene_abundance_eval_mask=t_batch.src_batch.gene_abundance_eval_mask,
                dm_weight=0.5,
                jsd_weight=0.25,
                abundance_weight=1.0,
                isoform_weight=0.25,
            )
        else:
            src_loss = vf_out.next_output.log1p_mu_cp10k.sum() * 0.0

        total = (
            ot_state_weight * ot_bary_loss
            + sinkhorn_weight * sinkhorn_loss
            + cr2_fate_weight * cr_loss
            + cellrank2_kernel_weight * kernel_loss
            + pas_kl_weight * pas_kl_loss
            + apa_shift_weight * apa_shift_loss
            + abundance_weight * expr_shift_loss
            + src_anchor_weight * src_loss
        )
        stats = {
            "total_loss": float(total.detach().cpu().item()),
            "ot_bary": float(ot_bary_loss.detach().cpu().item()),
            "sinkhorn_w2": float(sinkhorn_loss.detach().cpu().item()),
            "cr2_fate": float(cr_loss.detach().cpu().item()),
            "cellrank2_kernel": float(kernel_loss.detach().cpu().item()),
            "pas_kl": float(pas_kl_loss.detach().cpu().item()),
            "apa_shift": float(apa_shift_loss.detach().cpu().item()),
            "expr_shift": float(expr_shift_loss.detach().cpu().item()),
            "src_anchor": float(src_loss.detach().cpu().item()),
        }
        return total, stats


def build_synthetic_longitudinal_cohort(
    *,
    n_genes: int = 6,
    n_per_epoch: int = 12,
    include_tier_b_pal2017: bool = True,
    seed: int = 42,
    allow_cell_level_pairing: bool = False,
) -> tuple[HeteroData, LongitudinalPushforwardDataset]:
    """Build an 8-epoch synthetic longitudinal cohort with Waddington-OT couplings (`allow_cell_level_pairing=False`)."""
    assert_no_cell_level_pairing(allow_cell_level_pairing, context="build_synthetic_longitudinal_cohort")
    rng = np.random.default_rng(seed)

    scaffold, base_ds_dict = build_synthetic_mammary_cohort(
        n_genes=n_genes, n_train=8, n_val=4, n_test=4, include_tier_b_pal2017=include_tier_b_pal2017, seed=seed
    )
    base_ds = base_ds_dict["train"]
    n_pas = int(scaffold["pas"].x.shape[0])
    n_reg = int(base_ds.regulator_dosage.shape[1])
    pas_is_plus = scaffold["pas"].is_plus_strand.numpy()
    gene_has_are = [g % 2 == 0 for g in range(n_genes)]

    n_total = N_EPOCHS * n_per_epoch
    state_vec = np.zeros((n_total, STATE_DIM), dtype=np.float32)
    r = np.zeros((n_total, n_reg), dtype=np.float32)
    pas_counts = np.zeros((n_total, n_pas), dtype=np.float32)
    gene_counts = np.zeros((n_total, n_genes), dtype=np.float32)
    pas_reliable = np.ones((n_total, n_pas), dtype=bool)
    sample_ids: list[str] = []
    epoch_indices = np.zeros(n_total, dtype=np.int64)

    for ep in range(N_EPOCHS):
        ep_center = (ep + 0.5) / float(N_EPOCHS)
        for j in range(n_per_epoch):
            idx = ep * n_per_epoch + j
            epoch_indices[idx] = ep
            sample_ids.append(f"syn_ep{ep}_mc{j:02d}")
            pt = float(np.clip(ep_center + rng.normal(0.0, 0.04), 0.01, 0.99))
            state_vec[idx, 0] = pt
            state_vec[idx, 1] = float(0.45 + 0.35 * np.sin(np.pi * pt))
            # Mellon log density dips in transitional valleys (E1, E5)
            valley = np.exp(-((pt - 0.18) ** 2) / 0.008) + np.exp(-((pt - 0.68) ** 2) / 0.008)
            state_vec[idx, 2] = float(-1.8 + 1.2 * pt - 0.9 * valley)

            # CellRank 2 fate probabilities evolving cleanly across epochs
            f_raw = np.array(
                [
                    max(0.05, 0.55 - 0.45 * pt),                                  # Myoepithelial
                    max(0.05, 0.35 * np.sin(np.pi * pt) + 0.1),                   # HormoneSensing
                    max(0.05, 1.4 * np.exp(-((pt - 0.78) ** 2) / 0.025)),         # Alveolar Lactation
                    max(0.05, 1.6 * np.clip((pt - 0.72) * 3.2, 0.0, 1.0)),        # PostInvolution PI-MEC
                ],
                dtype=np.float32,
            )
            f_raw = f_raw / f_raw.sum()
            state_vec[idx, CR2_FATE_SLICE] = f_raw
            state_vec[idx, 7] = 1.0
            state_vec[idx, 8 + ep] = 1.0

            # Biophysical regulator trajectories: Zfp36 spikes in E6 lactation; Snrnp70 drops in E1/E7 (IPA switch)
            r[idx, 0] = 0.4 + 2.2 * state_vec[idx, 5] + rng.normal(0.0, 0.08)   # Zfp36
            r[idx, 1] = 1.5 - 0.7 * pt + rng.normal(0.0, 0.08)                  # Elavl1
            r[idx, 2] = 0.7 + 0.8 * state_vec[idx, 6] + rng.normal(0.0, 0.08)   # Khsrp
            r[idx, 3] = 1.7 - 0.9 * valley - 0.8 * state_vec[idx, 6] + rng.normal(0.0, 0.08)  # Snrnp70
            r[idx, 4] = 1.1 + 0.3 * pt + rng.normal(0.0, 0.06)                  # U2af2
            r[idx, 5] = 1.4 - 0.7 * state_vec[idx, 5] + rng.normal(0.0, 0.08)   # Nudt21
            r[idx, 6] = 0.6 + 1.2 * state_vec[idx, 5] + rng.normal(0.0, 0.08)   # Cstf2
            r[idx] = np.clip(r[idx], 0.05, 4.0)

            for g in range(n_genes):
                l_prox = 0.3 + 0.9 * r[idx, 6] - 0.6 * r[idx, 5] + (0.6 * r[idx, 0] if gene_has_are[g] else 0.0)
                l_ipa = -0.2 - 1.0 * r[idx, 3] + 0.6 * state_vec[idx, 6] + 0.5 * valley
                l_dist = 0.5 + 0.9 * r[idx, 5] - 0.8 * r[idx, 6] + (0.8 * r[idx, 1] - 0.9 * r[idx, 0] if gene_has_are[g] else 0.2)
                lg = np.array([l_prox, l_ipa, l_dist], dtype=np.float64)
                lg -= lg.max()
                pg = np.exp(lg) / np.exp(lg).sum()
                pas_counts[idx, g * 3 : g * 3 + 3] = rng.multinomial(70, pg).astype(np.float32)

                tx_drive = 2.0 + 1.4 * pt + 0.6 * state_vec[idx, 5] + 0.25 * g
                are_decay = (-1.1 * r[idx, 0] + 0.5 * r[idx, 1]) * pg[2] if gene_has_are[g] else 0.15 * r[idx, 1] * pg[0]
                ipa_pen = -0.9 * pg[1]
                log_mu = np.clip(tx_drive + are_decay + ipa_pen + rng.normal(0.0, 0.05), 0.2, 7.0)
                gene_counts[idx, g] = float(np.expm1(log_mu))

            if include_tier_b_pal2017 and (j % 4 == 3):
                pas_reliable[idx, pas_is_plus] = False

    ds = FactorizedMammaryDataset(
        sample_ids=sample_ids,
        state_vectors=torch.from_numpy(state_vec),
        regulator_dosage=torch.from_numpy(r),
        pas_counts=torch.from_numpy(pas_counts),
        pas_reliable_mask=torch.from_numpy(pas_reliable),
        gene_counts=torch.from_numpy(gene_counts),
        gene_log1p_cp10k=torch.from_numpy(np.log1p(gene_counts).astype(np.float32)),
        gene_eval_mask=torch.ones((n_total, n_genes), dtype=torch.bool),
        gene_abundance_eval_mask=torch.ones((n_total, n_genes), dtype=torch.bool),
        pas_to_gene_idx=base_ds.pas_to_gene_idx.clone(),
        pas_relative_pos=base_ds.pas_relative_pos.clone(),
        pas_rank_pos=base_ds.pas_rank_pos.clone(),
        pas_site_class=base_ds.pas_site_class.clone(),
        total_umi_per_sample=torch.full((n_total,), 10000.0, dtype=torch.float32),
        scaffold_graph=scaffold,
        metadata={"synthetic_longitudinal": True, "epoch_indices": epoch_indices.tolist()},
    )

    # Build distributional OT couplings T(E_t -> E_{t+1}) via entropic Gibbs kernel in (s, r) space
    feat_all = np.concatenate([state_vec[:, :7], r], axis=1)
    couplings: list[EpochTransportCoupling] = []
    for t_idx in range(N_EPOCHS - 1):
        src_idx = np.where(epoch_indices == t_idx)[0]
        dst_idx = np.where(epoch_indices == t_idx + 1)[0]
        f_s = feat_all[src_idx]
        f_d = feat_all[dst_idx]
        cost = ((f_s[:, None, :] - f_d[None, :, :]) ** 2).mean(axis=-1)
        T = np.exp(-cost / 0.25)
        T = (T / T.sum(axis=1, keepdims=True)).astype(np.float32)
        couplings.append(
            EpochTransportCoupling(
                step_id=f"E{t_idx}_to_E{t_idx + 1}",
                source_epoch_idx=t_idx,
                target_epoch_idx=t_idx + 1,
                source_indices=torch.from_numpy(src_idx),
                target_indices=torch.from_numpy(dst_idx),
                transport_matrix=torch.from_numpy(T),
                allow_cell_level_pairing=False,
            )
        )

    long_ds = LongitudinalPushforwardDataset(
        ds,
        couplings,
        allow_cell_level_pairing=False,
        metadata={"synthetic": True, "allow_cell_level_pairing": False},
    )
    return scaffold, long_ds


__all__ = [
    "CR2_FATE_SLICE",
    "EPOCH_IDX_TO_LABEL",
    "EPOCH_ONEHOT_SLICE",
    "LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY",
    "CoupledStateRegulatorVelocity",
    "EpochTransportCoupling",
    "IntegratorType",
    "LongitudinalPushforwardDataset",
    "LongitudinalRolloutResult",
    "LongitudinalTransitionBatch",
    "LongitudinalVectorFieldOutput",
    "MammaryLongitudinalVectorField",
    "assert_no_cell_level_pairing",
    "build_synthetic_longitudinal_cohort",
    "coarsen_cellrank2_to_metacells",
    "compute_sinkhorn_w2_distance",
]
