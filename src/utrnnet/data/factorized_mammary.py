"""Factorized static-cis / dynamic-state dataset and DataLoader for UTRNNet v0.2."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Sequence
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    AMBIGUITY_STATUS_TO_CODE,
    CANONICAL_EDGE_TYPES,
    EDGE_FEATURE_SCHEMAS,
    EVIDENCE_TIER_FACTORS,
    EVIDENCE_TIER_TO_ID,
    NODE_FEATURE_SCHEMAS,
    SCHEMA_VERSION,
    SPAN_STATUS_TO_CODE,
    validate_cell_regulatory_state,
)
from utrnnet.priors.catalog import RBP_PRIOR_REGISTRY
from utrnnet.priors.orthologs import to_mouse_ensembl_id

ResolutionType = Literal["metacell", "cell"]
TierType = Literal["tier_a", "tier_b", "tier_b_only", "all"]
SplitType = Literal["train", "val", "test", "all"]
SplitStrategyType = Literal["replicate", "epoch", "gene"]

PAS_REGION_CLASS_TO_ID: dict[str, int] = {
    "exonic_3utr": 0,
    "intronic_ipa": 1,
    "extended_3p": 2,
    "exonic_internal": 3,
}
PAS_REGION_ID_TO_CLASS: dict[int, str] = {v: k for k, v in PAS_REGION_CLASS_TO_ID.items()}

TRAJECTORY_STATE_COLS: tuple[str, ...] = (
    "palantir_pseudotime",
    "palantir_entropy",
    "mellon_log_density",
    "cr_prob_Myoepithelial_Contractile",
    "cr_prob_Luminal_HormoneSensing",
    "cr_prob_Alveolar_Secretory_Lactation",
    "cr_prob_PostInvolution_PI_MEC",
)
N_EPOCHS = 8
STATE_DIM = len(TRAJECTORY_STATE_COLS) + 1 + N_EPOCHS  # 7 traj + 1 is_epithelial + 8 epoch one-hot = 16

_IUPAC_DNA_MAP: dict[str, str] = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "T",
    "N": ".",
    "R": "[AG]",
    "Y": "[CT]",
    "M": "[AC]",
    "K": "[GT]",
    "S": "[CG]",
    "W": "[AT]",
    "H": "[ACT]",
    "B": "[CGT]",
    "V": "[ACG]",
    "D": "[AGT]",
}


def _normalize_tier_arg(tier: str) -> str:
    low = tier.strip().lower().replace("-", "_")
    if low in ("tier_a", "tiera"):
        return "tier_a"
    if low in ("tier_b", "tierb", "all"):
        return "tier_b"
    if low in ("tier_b_only", "tierbonly"):
        return "tier_b_only"
    raise ValueError(f"Unsupported tier={tier!r}; expected 'tier_a', 'tier_b', 'tier_b_only', or 'all'.")


def _safe_torch_load_graph(path: Path | str) -> HeteroData:
    graph_path = Path(path)
    try:
        loaded = torch.load(graph_path, map_location="cpu", weights_only=False)
    except TypeError:
        loaded = torch.load(graph_path, map_location="cpu")
    if not isinstance(loaded, HeteroData):
        raise TypeError(f"Expected HeteroData in {graph_path}, got {type(loaded).__name__}")
    return loaded


def _default_intrinsic_vector_for_class(reg_class: str, symbol: str) -> list[float]:
    upper = symbol.upper()
    if upper in RBP_PRIOR_REGISTRY:
        return RBP_PRIOR_REGISTRY[upper].intrinsic_vector.to_list()
    cls_low = reg_class.lower()
    if "telescript" in cls_low or "u1" in cls_low:
        return [-0.15, 0.25, 0.35, -0.35, 0.80]
    if "cpa" in cls_low or "cfim" in cls_low:
        if any(k in upper for k in ("CSTF", "PCF11", "CLP1", "FIP1")):
            return [0.0, 0.0, -0.55, 0.55, -0.25]
        return [0.0, 0.05, 0.55, -0.55, 0.20]
    if "deadenyl" in cls_low or "are" in cls_low or "aubp" in cls_low:
        return [0.65, -0.60, -0.40, 0.40, -0.05]
    if "sr_" in cls_low or "sr_protein" in cls_low:
        return [-0.10, 0.15, 0.20, -0.20, 0.45]
    if "polypyrimidine" in cls_low:
        return [0.0, 0.0, 0.25, -0.25, 0.20]
    return [0.0, 0.0, 0.0, 0.0, 0.0]


def _load_curated_motifs() -> dict[str, list[str]]:
    candidates = [
        Path(__file__).resolve().parents[3] / "resources" / "rbp_motifs_curated.tsv",
        Path.cwd() / "resources" / "rbp_motifs_curated.tsv",
    ]
    for cand in candidates:
        if cand.exists():
            df = pd.read_csv(cand, sep="\t")
            out: dict[str, list[str]] = {}
            for _, row in df.iterrows():
                reg = str(row["regulator"]).strip().upper()
                pat = str(row["pattern"]).strip().upper().replace("U", "T")
                out.setdefault(reg, []).append(pat)
            return out
    return {}


def _seq_has_dna_motif(seq: str, motif_dna: str) -> bool:
    if not seq or not motif_dna:
        return False
    if all(ch in "ACGT" for ch in motif_dna):
        return motif_dna in seq
    import re

    regex = "".join(_IUPAC_DNA_MAP.get(ch, ch) for ch in motif_dna)
    return re.search(regex, seq) is not None


@dataclass
class FactorizedMammaryBatch:
    """Mini-batch of dynamic cell/metacell states aligned to a static cis scaffold."""

    sample_ids: list[str]
    state_vectors: torch.Tensor
    regulator_dosage: torch.Tensor
    pas_counts: torch.Tensor
    pas_reliable_mask: torch.Tensor
    gene_counts: torch.Tensor
    gene_log1p_cp10k: torch.Tensor
    gene_eval_mask: torch.Tensor
    pas_to_gene_idx: torch.Tensor
    pas_relative_pos: torch.Tensor
    pas_rank_pos: torch.Tensor
    pas_site_class: torch.Tensor
    total_umi_per_sample: torch.Tensor
    gene_abundance_eval_mask: torch.Tensor | None = None
    scaffold_graph: HeteroData | None = None

    @property
    def batch_size(self) -> int:
        return int(self.state_vectors.shape[0])

    def to(self, device: torch.device | str) -> "FactorizedMammaryBatch":
        dev = torch.device(device)
        return FactorizedMammaryBatch(
            sample_ids=list(self.sample_ids),
            state_vectors=self.state_vectors.to(dev),
            regulator_dosage=self.regulator_dosage.to(dev),
            pas_counts=self.pas_counts.to(dev),
            pas_reliable_mask=self.pas_reliable_mask.to(dev),
            gene_counts=self.gene_counts.to(dev),
            gene_log1p_cp10k=self.gene_log1p_cp10k.to(dev),
            gene_eval_mask=self.gene_eval_mask.to(dev),
            pas_to_gene_idx=self.pas_to_gene_idx.to(dev),
            pas_relative_pos=self.pas_relative_pos.to(dev),
            pas_rank_pos=self.pas_rank_pos.to(dev),
            pas_site_class=self.pas_site_class.to(dev),
            total_umi_per_sample=self.total_umi_per_sample.to(dev),
            gene_abundance_eval_mask=(
                self.gene_abundance_eval_mask.to(dev) if self.gene_abundance_eval_mask is not None else None
            ),
            scaffold_graph=self.scaffold_graph.to(dev) if self.scaffold_graph is not None else None,
        )


def _set_bidirectional_edges(
    data: HeteroData,
    src_t: str,
    rel: str,
    dst_t: str,
    src_idx: np.ndarray,
    dst_idx: np.ndarray,
    ea: np.ndarray,
    em: np.ndarray | None,
    tier_name: str,
) -> None:
    """Populate forward and reverse canonical edge stores with explicit missingness masks."""
    cat = CANONICAL_EDGE_TYPES[(src_t, rel, dst_t)]
    n_e = len(src_idx)
    if n_e == 0:
        ei = torch.zeros((2, 0), dtype=torch.long)
    else:
        ei = torch.tensor(np.stack([src_idx, dst_idx], axis=0), dtype=torch.long)
    ea_t = torch.tensor(ea, dtype=torch.float32)
    em_t = (
        torch.tensor(em, dtype=torch.bool)
        if em is not None
        else torch.zeros((n_e, len(EDGE_FEATURE_SCHEMAS[cat])), dtype=torch.bool)
    )
    tid = torch.full((n_e,), EVIDENCE_TIER_TO_ID[tier_name], dtype=torch.long)
    is_cand = torch.full((n_e,), cat == "inferred_candidate", dtype=torch.bool)
    labels = [tier_name] * n_e

    data[(src_t, rel, dst_t)].edge_index = ei
    data[(src_t, rel, dst_t)].edge_attr = ea_t
    data[(src_t, rel, dst_t)].edge_attr_missing_mask = em_t
    data[(src_t, rel, dst_t)].evidence_tier_id = tid
    data[(src_t, rel, dst_t)].evidence_tier_labels = labels
    data[(src_t, rel, dst_t)].is_candidate_only = is_cand
    data[(src_t, rel, dst_t)].edge_category = cat

    rev_rel = f"rev_{rel}"
    data[(dst_t, rev_rel, src_t)].edge_index = torch.stack([ei[1], ei[0]], dim=0) if n_e > 0 else torch.zeros((2, 0), dtype=torch.long)
    data[(dst_t, rev_rel, src_t)].edge_attr = ea_t.clone()
    data[(dst_t, rev_rel, src_t)].edge_attr_missing_mask = em_t.clone()
    data[(dst_t, rev_rel, src_t)].evidence_tier_id = tid.clone()
    data[(dst_t, rev_rel, src_t)].evidence_tier_labels = list(labels)
    data[(dst_t, rev_rel, src_t)].is_candidate_only = is_cand.clone()
    data[(dst_t, rev_rel, src_t)].edge_category = cat


def _compute_rank_pos(pas_to_gene_idx: np.ndarray, pas_relative_pos: np.ndarray) -> np.ndarray:
    """Compute within-gene normalized rank i / (K_g - 1) ordered from proximal to distal."""
    n_pas = len(pas_to_gene_idx)
    rank_pos = np.zeros(n_pas, dtype=np.float32)
    order_by_gene: dict[int, list[int]] = {}
    for p_idx, g_idx in enumerate(pas_to_gene_idx.tolist()):
        order_by_gene.setdefault(int(g_idx), []).append(p_idx)
    for g_idx, p_list in order_by_gene.items():
        if len(p_list) <= 1:
            rank_pos[p_list[0]] = 0.0
            continue
        sorted_p = sorted(p_list, key=lambda idx: (float(pas_relative_pos[idx]), idx))
        k = len(sorted_p)
        for rank, p_idx in enumerate(sorted_p):
            rank_pos[p_idx] = float(rank) / float(k - 1)
    return rank_pos


def build_mammary_scaffold_from_bundle(
    bundle_dir: Path | str,
    *,
    gene_ensembl_ids: Sequence[str] | None = None,
    max_genes: int = 200,
    min_pas_sites: int = 2,
    seed: int = 42,
) -> tuple[HeteroData, dict[str, Any]]:
    """Build a lightweight, sequence-grounded `HeteroData` cis scaffold from `utrnnet_v02_bundle/`."""
    bdir = Path(bundle_dir)
    genes_df = pd.read_parquet(bdir / "catalogs" / "genes_catalog_mm10.parquet")
    pas_df = pd.read_parquet(bdir / "catalogs" / "pas_catalog_22lib_consensus.parquet")
    reg_df = pd.read_csv(bdir / "matrices" / "cpa_rbp_expression_22lib_17states.tsv", sep="\t")

    active_genes = genes_df[genes_df["is_active"]].copy()
    if gene_ensembl_ids is not None:
        keep_set = set(gene_ensembl_ids)
        sel_genes = active_genes[active_genes["ensembl_id_mouse"].isin(keep_set)].copy()
    else:
        multi = active_genes[active_genes["pas_count"] >= min_pas_sites].copy()
        multi = multi.sort_values(
            by=["is_ifibyne_landmark", "total_starsolo_umi"],
            ascending=[False, False],
        )
        sel_genes = multi.head(max_genes).copy()

    sel_genes = sel_genes.sort_values("h5ad_var_idx").reset_index(drop=True)
    gene_ids = sel_genes["ensembl_id_mouse"].astype(str).tolist()
    gene_id_to_local = {gid: idx for idx, gid in enumerate(gene_ids)}

    sel_pas = pas_df[pas_df["ensembl_id_mouse"].isin(gene_id_to_local)].copy()
    sel_pas = sel_pas.sort_values(["ensembl_id_mouse", "pas_idx"]).reset_index(drop=True)
    # Keep only genes that actually have >= 1 PAS in sel_pas
    present_genes = set(sel_pas["ensembl_id_mouse"].astype(str).unique())
    sel_genes = sel_genes[sel_genes["ensembl_id_mouse"].isin(present_genes)].reset_index(drop=True)
    gene_ids = sel_genes["ensembl_id_mouse"].astype(str).tolist()
    gene_id_to_local = {gid: idx for idx, gid in enumerate(gene_ids)}

    # Unique regulators sorted deterministically
    reg_meta = (
        reg_df[
            [
                "regulator_gene",
                "human_symbol",
                "ensembl_id_mouse",
                "regulator_class",
                "mean_log1p_expr",
                "pct_expressing",
            ]
        ]
        .groupby(["regulator_gene", "human_symbol", "ensembl_id_mouse", "regulator_class"], as_index=False)
        .agg({"mean_log1p_expr": "mean", "pct_expressing": "mean"})
        .sort_values("regulator_gene")
        .reset_index(drop=True)
    )
    cpa_mask = reg_meta["regulator_class"].astype(str).str.contains("CPA|CFIm", case=False, regex=True)
    rbp_rows = reg_meta[~cpa_mask].reset_index(drop=True)
    cpa_rows = reg_meta[cpa_mask].reset_index(drop=True)
    if len(cpa_rows) == 0:
        cpa_rows = reg_meta.head(1).copy()

    motifs_by_reg = _load_curated_motifs()
    data = HeteroData()
    data.schema_version = SCHEMA_VERSION
    data.is_temporal_observation = False
    data.is_static_cis_scaffold = True
    data.seed = int(seed)

    # 1. Population placeholder (0 nodes, static scaffold)
    data["population"].x = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.float32)
    data["population"].x_missing_mask = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.bool)
    data["population"].node_ids = []

    # 2. Gene nodes (mask bundle-wide total_starsolo_umi to prevent held-out expression leakage)
    n_genes = len(sel_genes)
    gene_x = np.zeros((n_genes, len(NODE_FEATURE_SCHEMAS["gene"])), dtype=np.float32)
    gene_x[:, 0] = 0.0
    gene_x[:, 1] = sel_genes["pas_count"].to_numpy(dtype=np.float32)
    gene_x[:, 2] = sel_genes["pas_count"].to_numpy(dtype=np.float32)
    gene_x[:, 3] = 0.5
    gene_x[:, 4] = 0.0
    gene_x[:, 5] = 0.0
    gene_miss = np.zeros_like(gene_x, dtype=bool)
    gene_miss[:, 0] = True
    gene_miss[:, 3:6] = True  # APA targets are dynamic per sample, masked on static scaffold
    data["gene"].x = torch.from_numpy(gene_x)
    data["gene"].x_missing_mask = torch.from_numpy(gene_miss)
    data["gene"].node_ids = gene_ids
    data["gene"].gene_symbols = sel_genes["gene_symbol"].astype(str).tolist()
    data["gene"].gene_holdout_split = sel_genes["gene_holdout_split"].astype(str).tolist()
    data["gene"].is_plus_strand = torch.from_numpy((sel_genes["strand"].astype(str) == "+").to_numpy(dtype=bool).copy())

    # 3. PAS nodes + UTR isoform + regulatory_region nodes (1-to-1 per PAS in compact scaffold)
    n_pas = len(sel_pas)
    pas_to_gene = np.array([gene_id_to_local[g] for g in sel_pas["ensembl_id_mouse"].astype(str)], dtype=np.int64)
    rel_pos = np.clip(sel_pas["relative_coord_norm"].to_numpy(dtype=np.float32), 0.0, 1.0)
    rank_pos = _compute_rank_pos(pas_to_gene, rel_pos)
    site_classes = np.array(
        [PAS_REGION_CLASS_TO_ID.get(str(rc), 3) for rc in sel_pas["region_class"].astype(str)],
        dtype=np.int64,
    )
    strand_sign = sel_pas["strand_sign"].to_numpy(dtype=np.float32)

    pas_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["pas"])), dtype=np.float32)
    pas_x[:, 0] = rel_pos
    pas_x[:, 1] = strand_sign
    pas_x[:, 2] = 0.0
    pas_x[:, 3] = 0.0
    pas_x[:, 4] = 0.0
    pas_miss = np.zeros_like(pas_x, dtype=bool)
    pas_miss[:, 2:5] = True  # Dynamic PAS usage masked on static scaffold
    data["pas"].x = torch.from_numpy(pas_x)
    data["pas"].x_missing_mask = torch.from_numpy(pas_miss)
    data["pas"].node_ids = sel_pas["pas_id"].astype(str).tolist()
    data["pas"].pas_to_gene_idx = torch.from_numpy(pas_to_gene)
    data["pas"].pas_site_class = torch.from_numpy(site_classes)
    data["pas"].pas_rank_pos = torch.from_numpy(rank_pos)
    data["pas"].is_plus_strand = torch.from_numpy((sel_pas["strand"].astype(str) == "+").to_numpy(dtype=bool).copy())

    # UTR isoforms (compact unresolved 1:1 PAS placeholders until Phase-2 transcript spans are attached)
    iso_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["utr_isoform"])), dtype=np.float32)
    iso_x[:, 0] = 0.0
    iso_x[:, 1] = 0.0
    iso_x[:, 2] = 0.0
    iso_x[:, 3] = 0.0
    iso_x[:, 4] = 0.0
    iso_x[:, 5] = 1.0  # is_unresolved_model
    iso_x[:, 6] = 0.0
    iso_miss = np.zeros_like(iso_x, dtype=bool)
    iso_miss[:, 0:3] = True
    data["utr_isoform"].x = torch.from_numpy(iso_x)
    data["utr_isoform"].x_missing_mask = torch.from_numpy(iso_miss)
    data["utr_isoform"].node_ids = [f"iso::{pid}" for pid in data["pas"].node_ids]
    data["utr_isoform"].ambiguity_code = torch.full(
        (n_pas,), AMBIGUITY_STATUS_TO_CODE["no_compatible_3utr_model"], dtype=torch.long
    )
    data["utr_isoform"].is_unresolved_mask = torch.ones(n_pas, dtype=torch.bool)
    data["utr_isoform"].span_code = torch.full((n_pas,), SPAN_STATUS_TO_CODE["within_span_limit"], dtype=torch.long)

    # Regulatory regions (accessibility unobserved unless ATAC/accessibility is supplied)
    rr_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["regulatory_region"])), dtype=np.float32)
    is_autr = ((site_classes == 0) & (rel_pos >= 0.45)) | (site_classes == 2)
    rr_x[:, 0] = rel_pos
    rr_x[:, 1] = 400.0
    rr_x[:, 2] = 0.0
    rr_x[:, 3] = 0.5
    rr_x[:, 4] = is_autr.astype(np.float32)
    rr_x[:, 5] = EVIDENCE_TIER_FACTORS["motif_heuristic"]
    rr_miss = np.zeros_like(rr_x, dtype=bool)
    rr_miss[:, 2] = True
    rr_miss[:, 3] = True
    data["regulatory_region"].x = torch.from_numpy(rr_x)
    data["regulatory_region"].x_missing_mask = torch.from_numpy(rr_miss)
    data["regulatory_region"].node_ids = [f"rr::{pid}" for pid in data["pas"].node_ids]

    # 4. Regulators & CPA factors
    n_rbp = len(rbp_rows)
    rbp_x = np.zeros((n_rbp, len(NODE_FEATURE_SCHEMAS["regulator"])), dtype=np.float32)
    rbp_x[:, 0] = rbp_rows["mean_log1p_expr"].to_numpy(dtype=np.float32)
    rbp_x[:, 1] = np.clip(rbp_rows["pct_expressing"].to_numpy(dtype=np.float32) / 100.0, 0.0, 1.0)
    rbp_x[:, 2] = 1.0
    rbp_x[:, 4] = 0.75
    rbp_iv = np.array(
        [
            _default_intrinsic_vector_for_class(str(r["regulator_class"]), str(r["human_symbol"]))
            for _, r in rbp_rows.iterrows()
        ],
        dtype=np.float32,
    )
    data["regulator"].x = torch.from_numpy(rbp_x)
    data["regulator"].x_missing_mask = torch.zeros_like(data["regulator"].x, dtype=torch.bool)
    data["regulator"].node_ids = rbp_rows["ensembl_id_mouse"].astype(str).tolist()
    data["regulator"].gene_symbols = rbp_rows["regulator_gene"].astype(str).tolist()
    data["regulator"].human_symbols = rbp_rows["human_symbol"].astype(str).tolist()
    data["regulator"].intrinsic_vector = torch.from_numpy(rbp_iv)

    n_cpa = len(cpa_rows)
    cpa_x = np.zeros((n_cpa, len(NODE_FEATURE_SCHEMAS["cpa_factor"])), dtype=np.float32)
    cpa_x[:, 0] = cpa_rows["mean_log1p_expr"].to_numpy(dtype=np.float32)
    cpa_x[:, 1] = np.clip(cpa_rows["pct_expressing"].to_numpy(dtype=np.float32) / 100.0, 0.0, 1.0)
    cpa_iv = np.array(
        [
            _default_intrinsic_vector_for_class(str(r["regulator_class"]), str(r["human_symbol"]))
            for _, r in cpa_rows.iterrows()
        ],
        dtype=np.float32,
    )
    data["cpa_factor"].x = torch.from_numpy(cpa_x)
    data["cpa_factor"].x_missing_mask = torch.zeros_like(data["cpa_factor"].x, dtype=torch.bool)
    data["cpa_factor"].node_ids = cpa_rows["ensembl_id_mouse"].astype(str).tolist()
    data["cpa_factor"].gene_symbols = cpa_rows["regulator_gene"].astype(str).tolist()
    data["cpa_factor"].human_symbols = cpa_rows["human_symbol"].astype(str).tolist()
    data["cpa_factor"].intrinsic_vector = torch.from_numpy(cpa_iv)

    # 5. Structural & annotation edges
    pas_arange = np.arange(n_pas, dtype=np.int64)
    struct_ea = np.column_stack(
        [np.ones(n_pas, dtype=np.float32), np.full(n_pas, EVIDENCE_TIER_FACTORS["sequence_or_import"], dtype=np.float32)]
    )
    _set_bidirectional_edges(data, "gene", "has_pas", "pas", pas_to_gene, pas_arange, struct_ea, None, "sequence_or_import")
    _set_bidirectional_edges(data, "utr_isoform", "contains_site", "regulatory_region", pas_arange, pas_arange, struct_ea, None, "sequence_or_import")

    ann_ea = np.column_stack(
        [
            np.zeros(n_pas, dtype=np.float32),
            np.zeros(n_pas, dtype=np.float32),
            np.ones(n_pas, dtype=np.float32),
            np.full(n_pas, EVIDENCE_TIER_FACTORS["annotation_model"], dtype=np.float32),
        ]
    )
    ann_em = np.zeros((n_pas, len(EDGE_FEATURE_SCHEMAS["annotation_derived"])), dtype=bool)
    ann_em[:, 0] = True  # model_weight is unobserved for unresolved placeholder isoforms
    _set_bidirectional_edges(data, "pas", "defines_isoform", "utr_isoform", pas_arange, pas_arange, ann_ea, ann_em, "annotation_model")

    # 6. Sequence-grounded candidate_binding edges (regulatory_region <-> regulator)
    seqs = sel_pas["rep_seq_400bp"].astype(str).str.upper().tolist()
    rr_src: list[int] = []
    reg_dst: list[int] = []
    bind_priors: list[float] = []
    gene_reg_pairs: set[tuple[int, int]] = set()

    for r_idx, row in rbp_rows.iterrows():
        hs = str(row["human_symbol"]).upper()
        pats = motifs_by_reg.get(hs, [])
        if not pats and hs in RBP_PRIOR_REGISTRY:
            pats = [m.upper().replace("U", "T") for m in RBP_PRIOR_REGISTRY[hs].consensus_motifs]
        if not pats:
            continue
        for p_idx, seq in enumerate(seqs):
            if any(_seq_has_dna_motif(seq, pat) for pat in pats):
                rr_src.append(p_idx)
                reg_dst.append(int(r_idx))
                prior_val = 0.85 if is_autr[p_idx] else 0.55
                bind_priors.append(prior_val)
                gene_reg_pairs.add((int(r_idx), int(pas_to_gene[p_idx])))

    n_bind = len(rr_src)
    bind_ea = np.zeros((n_bind, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    bind_em = np.zeros((n_bind, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=bool)
    if n_bind > 0:
        bind_ea[:, 0] = np.asarray(bind_priors, dtype=np.float32)
        bind_ea[:, 2] = EVIDENCE_TIER_FACTORS["motif_heuristic"]
        bind_em[:, 1] = True  # accessibility unobserved
        bind_em[:, 3] = True  # interaction_score unobserved
    _set_bidirectional_edges(
        data,
        "regulatory_region",
        "candidate_binding",
        "regulator",
        np.asarray(rr_src, dtype=np.int64),
        np.asarray(reg_dst, dtype=np.int64),
        bind_ea,
        bind_em,
        "motif_heuristic",
    )

    # regulator <-> gene candidate_regulation edges (preserve empty store if no motifs match)
    if gene_reg_pairs:
        gr_list = sorted(gene_reg_pairs)
        rg_src = np.asarray([x[0] for x in gr_list], dtype=np.int64)
        rg_dst = np.asarray([x[1] for x in gr_list], dtype=np.int64)
    else:
        rg_src = np.zeros((0,), dtype=np.int64)
        rg_dst = np.zeros((0,), dtype=np.int64)
    n_rg = len(rg_src)
    rg_ea = np.zeros((n_rg, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    rg_em = np.zeros((n_rg, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=bool)
    if n_rg > 0:
        rg_ea[:, 0] = 0.70
        rg_ea[:, 2] = EVIDENCE_TIER_FACTORS["motif_heuristic"]
        rg_em[:, 1] = True
        rg_em[:, 3] = True
    _set_bidirectional_edges(data, "regulator", "candidate_regulation", "gene", rg_src, rg_dst, rg_ea, rg_em, "motif_heuristic")

    # cpa_factor <-> gene modulates_apa edges (core CPA factors act across multi-PAS genes)
    cpa_src = np.repeat(np.arange(n_cpa, dtype=np.int64), n_genes)
    cpa_dst = np.tile(np.arange(n_genes, dtype=np.int64), n_cpa)
    n_cg = len(cpa_src)
    cg_ea = np.zeros((n_cg, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    cg_em = np.zeros((n_cg, len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=bool)
    if n_cg > 0:
        cg_ea[:, 0] = 0.75
        cg_ea[:, 2] = EVIDENCE_TIER_FACTORS["curated_literature_and_correlation"]
        cg_em[:, 1] = True
        cg_em[:, 3] = True
    _set_bidirectional_edges(data, "cpa_factor", "modulates_apa", "gene", cpa_src, cpa_dst, cg_ea, cg_em, "curated_literature_and_correlation")

    validate_cell_regulatory_state(data, raise_on_error=True)

    meta_info = {
        "pas_ids": data["pas"].node_ids,
        "pas_idx_in_bundle": sel_pas["pas_idx"].to_numpy(dtype=np.int64),
        "gene_ensembl_ids": gene_ids,
        "gene_symbols": data["gene"].gene_symbols,
        "gene_holdout_split": data["gene"].gene_holdout_split,
        "pas_to_gene_idx": pas_to_gene,
        "pas_relative_pos": rel_pos,
        "pas_rank_pos": rank_pos,
        "pas_site_class": site_classes,
        "regulator_ensembl_ids": data["regulator"].node_ids + data["cpa_factor"].node_ids,
        "regulator_symbols": data["regulator"].gene_symbols + data["cpa_factor"].gene_symbols,
    }
    return data, meta_info


class FactorizedMammaryDataset(Dataset):
    """Dataset yielding dynamic sample states aligned with a static cis-regulatory scaffold."""

    def __init__(
        self,
        *,
        sample_ids: Sequence[str],
        state_vectors: torch.Tensor,
        regulator_dosage: torch.Tensor,
        pas_counts: torch.Tensor,
        pas_reliable_mask: torch.Tensor,
        gene_counts: torch.Tensor,
        gene_log1p_cp10k: torch.Tensor,
        gene_eval_mask: torch.Tensor,
        pas_to_gene_idx: torch.Tensor,
        pas_relative_pos: torch.Tensor,
        pas_rank_pos: torch.Tensor,
        pas_site_class: torch.Tensor,
        total_umi_per_sample: torch.Tensor,
        gene_abundance_eval_mask: torch.Tensor | None = None,
        scaffold_graph: HeteroData | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.sample_ids = list(sample_ids)
        self.state_vectors = state_vectors.to(torch.float32)
        self.regulator_dosage = regulator_dosage.to(torch.float32)
        self.pas_counts = pas_counts.to(torch.float32)
        self.pas_reliable_mask = pas_reliable_mask.to(torch.bool)
        self.gene_counts = gene_counts.to(torch.float32)
        self.gene_log1p_cp10k = gene_log1p_cp10k.to(torch.float32)
        self.gene_eval_mask = gene_eval_mask.to(torch.bool)
        self.gene_abundance_eval_mask = (
            gene_abundance_eval_mask.to(torch.bool)
            if gene_abundance_eval_mask is not None
            else self.gene_eval_mask.clone()
        )
        self.pas_to_gene_idx = pas_to_gene_idx.to(torch.long)
        self.pas_relative_pos = pas_relative_pos.to(torch.float32)
        self.pas_rank_pos = pas_rank_pos.to(torch.float32)
        self.pas_site_class = pas_site_class.to(torch.long)
        self.total_umi_per_sample = total_umi_per_sample.to(torch.float32)
        self.scaffold_graph = scaffold_graph
        self.metadata = metadata or {}

        n_samples = len(self.sample_ids)
        if self.state_vectors.shape[0] != n_samples:
            raise ValueError("Mismatched sample dimension between sample_ids and state_vectors.")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "sample_id": self.sample_ids[idx],
            "state_vector": self.state_vectors[idx],
            "regulator_dosage": self.regulator_dosage[idx],
            "pas_counts": self.pas_counts[idx],
            "pas_reliable_mask": self.pas_reliable_mask[idx],
            "gene_counts": self.gene_counts[idx],
            "gene_log1p_cp10k": self.gene_log1p_cp10k[idx],
            "gene_eval_mask": self.gene_eval_mask[idx],
            "gene_abundance_eval_mask": self.gene_abundance_eval_mask[idx],
            "total_umi": self.total_umi_per_sample[idx],
        }

    def as_batch(self, indices: Sequence[int] | None = None, *, attach_scaffold: bool = True) -> FactorizedMammaryBatch:
        if indices is None:
            idx_t = torch.arange(len(self), dtype=torch.long)
            sids = list(self.sample_ids)
        else:
            idx_list = [int(i) for i in indices]
            idx_t = torch.tensor(idx_list, dtype=torch.long)
            sids = [self.sample_ids[i] for i in idx_list]
        return FactorizedMammaryBatch(
            sample_ids=sids,
            state_vectors=self.state_vectors[idx_t],
            regulator_dosage=self.regulator_dosage[idx_t],
            pas_counts=self.pas_counts[idx_t],
            pas_reliable_mask=self.pas_reliable_mask[idx_t],
            gene_counts=self.gene_counts[idx_t],
            gene_log1p_cp10k=self.gene_log1p_cp10k[idx_t],
            gene_eval_mask=self.gene_eval_mask[idx_t],
            gene_abundance_eval_mask=self.gene_abundance_eval_mask[idx_t],
            pas_to_gene_idx=self.pas_to_gene_idx,
            pas_relative_pos=self.pas_relative_pos,
            pas_rank_pos=self.pas_rank_pos,
            pas_site_class=self.pas_site_class,
            total_umi_per_sample=self.total_umi_per_sample[idx_t],
            scaffold_graph=self.scaffold_graph if attach_scaffold else None,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        resolution: ResolutionType = "metacell",
        tier: TierType = "tier_a",
        split: SplitType = "train",
        split_strategy: SplitStrategyType = "replicate",
        scaffold_path: Path | str | None = None,
        scaffold_graph: HeteroData | None = None,
        gene_ensembl_ids: Sequence[str] | None = None,
        max_genes: int = 200,
        min_pas_sites: int = 2,
        max_samples: int | None = None,
        include_niche: bool = False,
        seed: int = 42,
    ) -> "FactorizedMammaryDataset":
        """Load metacell or cell observations from `utrnnet_v02_bundle/` aligned to a static cis scaffold."""
        bdir = Path(bundle_dir)
        tier_norm = _normalize_tier_arg(tier)

        if scaffold_graph is None and scaffold_path is not None:
            scaffold_graph = _safe_torch_load_graph(scaffold_path)

        genes_df = pd.read_parquet(bdir / "catalogs" / "genes_catalog_mm10.parquet")
        gene_id_to_split = dict(zip(genes_df["ensembl_id_mouse"].astype(str), genes_df["gene_holdout_split"].astype(str)))

        if scaffold_graph is None:
            scaffold_graph, scaffold_meta = build_mammary_scaffold_from_bundle(
                bdir,
                gene_ensembl_ids=gene_ensembl_ids,
                max_genes=max_genes,
                min_pas_sites=min_pas_sites,
                seed=seed,
            )
            pas_bundle_idx = scaffold_meta["pas_idx_in_bundle"]
            gene_ids = scaffold_meta["gene_ensembl_ids"]
            gene_holdout_split = scaffold_meta["gene_holdout_split"]
            pas_to_gene_idx = scaffold_meta["pas_to_gene_idx"]
            pas_relative_pos = scaffold_meta["pas_relative_pos"]
            pas_rank_pos = scaffold_meta["pas_rank_pos"]
            pas_site_class = scaffold_meta["pas_site_class"]
            reg_ensembl_ids = scaffold_meta["regulator_ensembl_ids"]
        else:
            # Sanitize static gene expression feature on externally loaded scaffolds to prevent target leakage
            scaffold_graph = scaffold_graph.clone()
            if "gene" in scaffold_graph.node_types and scaffold_graph["gene"].x.shape[0] > 0:
                scaffold_graph["gene"].x = scaffold_graph["gene"].x.clone()
                scaffold_graph["gene"].x[:, 0] = 0.0
                scaffold_graph["gene"].x_missing_mask = scaffold_graph["gene"].x_missing_mask.clone()
                scaffold_graph["gene"].x_missing_mask[:, 0] = True

            pas_df = pd.read_parquet(bdir / "catalogs" / "pas_catalog_22lib_consensus.parquet")
            pas_id_to_idx = dict(zip(pas_df["pas_id"].astype(str), pas_df["pas_idx"].astype(int)))
            pas_id_to_rel = dict(zip(pas_df["pas_id"].astype(str), pas_df["relative_coord_norm"].astype(float)))
            pas_id_to_rc = dict(zip(pas_df["pas_id"].astype(str), pas_df["region_class"].astype(str)))
            pas_id_to_gene = dict(zip(pas_df["pas_id"].astype(str), pas_df["ensembl_id_mouse"].astype(str)))

            def _extract_ensembl_ids(store: Any, prefix: str) -> list[str]:
                if hasattr(store, "ensembl_ids_mouse") and len(store.ensembl_ids_mouse) == store.num_nodes:
                    return [str(x) for x in store.ensembl_ids_mouse]
                return [str(x).removeprefix(prefix) for x in store.node_ids]

            gene_ids = _extract_ensembl_ids(scaffold_graph["gene"], "gene:")
            gene_to_local = {g: i for i, g in enumerate(gene_ids)}
            pas_store = scaffold_graph["pas"]
            pas_ids = [str(p) for p in pas_store.node_ids]
            pas_bundle_idx = np.array([pas_id_to_idx.get(p, -1) for p in pas_ids], dtype=np.int64)

            sc_p2g = (
                pas_store.pas_to_gene_idx.detach().cpu().numpy().astype(np.int64)
                if hasattr(pas_store, "pas_to_gene_idx") and len(pas_store.pas_to_gene_idx) == len(pas_ids)
                else None
            )
            sc_rel = (
                pas_store.relative_coord_norm.detach().cpu().numpy().astype(np.float32)
                if hasattr(pas_store, "relative_coord_norm") and len(pas_store.relative_coord_norm) == len(pas_ids)
                else None
            )
            sc_cls = (
                pas_store.pas_site_class.detach().cpu().numpy().astype(np.int64)
                if hasattr(pas_store, "pas_site_class") and len(pas_store.pas_site_class) == len(pas_ids)
                else None
            )

            p2g_list: list[int] = []
            rel_list: list[float] = []
            cls_list: list[int] = []
            for i, p in enumerate(pas_ids):
                g_raw = pas_id_to_gene.get(p)
                if g_raw is not None and g_raw in gene_to_local:
                    p2g_list.append(gene_to_local[g_raw])
                elif sc_p2g is not None and 0 <= int(sc_p2g[i]) < len(gene_ids):
                    p2g_list.append(int(sc_p2g[i]))
                else:
                    prefix_gene = p.split(":", 1)[0].removeprefix("gene:")
                    if prefix_gene not in gene_to_local:
                        raise KeyError(f"PAS {p!r} cannot be mapped to any gene node in scaffold.")
                    p2g_list.append(gene_to_local[prefix_gene])

                if p in pas_id_to_rel:
                    rel_list.append(float(pas_id_to_rel[p]))
                elif sc_rel is not None:
                    rel_list.append(float(sc_rel[i]))
                else:
                    rel_list.append(0.5)

                if p in pas_id_to_rc:
                    cls_list.append(int(PAS_REGION_CLASS_TO_ID.get(pas_id_to_rc[p], 3)))
                elif sc_cls is not None:
                    cls_list.append(int(sc_cls[i]))
                else:
                    cls_list.append(3)

            pas_to_gene_idx = np.array(p2g_list, dtype=np.int64)
            pas_relative_pos = np.array(rel_list, dtype=np.float32)
            pas_rank_pos = _compute_rank_pos(pas_to_gene_idx, pas_relative_pos)
            pas_site_class = np.array(cls_list, dtype=np.int64)
            gene_holdout_split = [gene_id_to_split.get(g, "train") for g in gene_ids]
            reg_ensembl_ids = _extract_ensembl_ids(scaffold_graph["regulator"], "regulator:")
            if "cpa_factor" in scaffold_graph.node_types and len(scaffold_graph["cpa_factor"].node_ids) > 0:
                reg_ensembl_ids += _extract_ensembl_ids(scaffold_graph["cpa_factor"], "cpa:")

        # Align active-gene CSR columns
        gene_index_payload = json.loads((bdir / "matrices" / "cell_by_gene_counts_index.json").read_text())
        active_ens_to_col = {str(g): i for i, g in enumerate(gene_index_payload["ensembl_id_mouse"])}
        gene_bundle_cols = np.array([active_ens_to_col[g] for g in gene_ids], dtype=np.int64)
        reg_bundle_cols = np.array([active_ens_to_col.get(r, -1) for r in reg_ensembl_ids], dtype=np.int64)

        cell_meta = pd.read_parquet(bdir / "metadata" / "cell_metadata.parquet")
        if resolution == "metacell":
            meta_df = pd.read_parquet(bdir / "metadata" / "metacell_metadata.parquet")
            # Aggregate trajectory state columns from cell_metadata per metacell_idx
            agg_cols = list(TRAJECTORY_STATE_COLS) + ["is_epithelial"]
            cell_agg = cell_meta.groupby("metacell_idx")[agg_cols].mean()
            meta_df = meta_df.set_index("metacell_idx").join(cell_agg, how="left").reset_index()
            sample_id_col = "metacell_id"
            row_idx_col = "metacell_idx"
            total_umi_col = "total_starsolo_umi"
            pas_csr = sp.load_npz(bdir / "matrices" / "metacell_by_pas_counts.npz")
            gene_csr = sp.load_npz(bdir / "matrices" / "metacell_by_gene_counts.npz")
            pas_mask_csr = sp.load_npz(bdir / "matrices" / "metacell_by_pas_reliable_mask.npz")
        elif resolution == "cell":
            meta_df = cell_meta.reset_index(drop=True).copy()
            meta_df["cell_row_idx"] = np.arange(len(meta_df), dtype=np.int64)
            sample_id_col = "obs_id"
            row_idx_col = "cell_row_idx"
            total_umi_col = "total_counts"
            pas_csr = sp.load_npz(bdir / "matrices" / "cell_by_pas_counts.npz")
            gene_csr = sp.load_npz(bdir / "matrices" / "cell_by_gene_counts.npz")
            pas_mask_factored = np.load(bdir / "matrices" / "cell_by_pas_reliable_mask_factored.npz", allow_pickle=False)
        else:
            raise ValueError(f"Unsupported resolution={resolution!r}; expected 'metacell' or 'cell'.")

        # Filter niche unless requested
        if not include_niche:
            meta_df = meta_df[meta_df["is_epithelial"].fillna(0.0) >= 0.5].copy()

        # Filter tier
        if tier_norm == "tier_a":
            meta_df = meta_df[meta_df["tier"] == "Tier-A"].copy()
        elif tier_norm == "tier_b_only":
            meta_df = meta_df[meta_df["tier"] == "Tier-B"].copy()
        # tier_b includes all 22 libraries (Tier-A + Tier-B)

        # Filter split
        if split != "all":
            if split_strategy == "replicate":
                meta_df = meta_df[meta_df["split_fold_by_replicate"] == split].copy()
            elif split_strategy == "epoch":
                meta_df = meta_df[meta_df["split_holdout_epoch"] == split].copy()
            elif split_strategy == "gene":
                pass  # All samples retained; gene_eval_mask selects split genes
            else:
                raise ValueError(f"Unsupported split_strategy={split_strategy!r}.")

        if max_samples is not None and len(meta_df) > max_samples:
            meta_df = meta_df.iloc[: int(max_samples)].copy()

        if len(meta_df) == 0:
            raise ValueError(
                f"No samples matched resolution={resolution!r}, tier={tier!r}, split={split!r}, "
                f"split_strategy={split_strategy!r} in {bdir}"
            )

        row_indices = meta_df[row_idx_col].to_numpy(dtype=np.int64)
        sample_ids = meta_df[sample_id_col].astype(str).tolist()
        n_samples = len(row_indices)

        # Build state_vectors [N, 16]
        state_mat = np.zeros((n_samples, STATE_DIM), dtype=np.float32)
        for col_i, col_name in enumerate(TRAJECTORY_STATE_COLS):
            vals = meta_df[col_name].to_numpy(dtype=np.float32)
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            state_mat[:, col_i] = vals
        state_mat[:, len(TRAJECTORY_STATE_COLS)] = np.nan_to_num(
            meta_df["is_epithelial"].to_numpy(dtype=np.float32), nan=0.0
        )
        epoch_idx = np.clip(meta_df["epoch_idx"].to_numpy(dtype=np.int64), 0, N_EPOCHS - 1)
        state_mat[np.arange(n_samples), len(TRAJECTORY_STATE_COLS) + 1 + epoch_idx] = 1.0

        # Slice CSR matrices efficiently by row and column; unmapped fallback PAS stay 0 & unreliable
        valid_pas_pos = pas_bundle_idx >= 0
        pas_sub = np.zeros((n_samples, len(pas_bundle_idx)), dtype=np.float32)
        if np.any(valid_pas_pos):
            pas_sub[:, valid_pas_pos] = (
                pas_csr[row_indices, :][:, pas_bundle_idx[valid_pas_pos]].toarray().astype(np.float32)
            )
        gene_sub = gene_csr[row_indices, :][:, gene_bundle_cols].toarray().astype(np.float32)
        total_umi = np.maximum(meta_df[total_umi_col].to_numpy(dtype=np.float32), 1.0)
        gene_log1p_cp10k = np.log1p(gene_sub / total_umi[:, None] * 1e4).astype(np.float32)

        reg_dosage = np.zeros((n_samples, len(reg_bundle_cols)), dtype=np.float32)
        valid_reg_pos = reg_bundle_cols >= 0
        if np.any(valid_reg_pos):
            reg_raw = gene_csr[row_indices, :][:, reg_bundle_cols[valid_reg_pos]].toarray().astype(np.float32)
            reg_dosage[:, valid_reg_pos] = np.log1p(reg_raw / total_umi[:, None] * 1e4).astype(np.float32)

        # Zero held-out regulator dosages under gene-holdout split, and guard overlapping regulator/target genes
        reg_observed_mask = valid_reg_pos.copy()
        if split_strategy == "gene":
            reg_in_train = np.array([gene_id_to_split.get(r, "train") == "train" for r in reg_ensembl_ids], dtype=bool)
            reg_dosage[:, ~reg_in_train] = 0.0
            reg_observed_mask = reg_observed_mask & reg_in_train

        active_reg_set = {r for r, obs in zip(reg_ensembl_ids, reg_observed_mask) if obs}
        overlapping_reg_gene_mask = np.array([g in active_reg_set for g in gene_ids], dtype=bool)

        pas_reliable = np.zeros((n_samples, len(pas_bundle_idx)), dtype=bool)
        if np.any(valid_pas_pos):
            valid_pas_cols = pas_bundle_idx[valid_pas_pos]
            if resolution == "metacell":
                pas_reliable[:, valid_pas_pos] = pas_mask_csr[row_indices, :][:, valid_pas_cols].toarray().astype(bool)
            else:
                r_plus = pas_mask_factored["row_plus_reliable"][row_indices][:, None]
                r_minus = pas_mask_factored["row_minus_reliable"][row_indices][:, None]
                c_plus = pas_mask_factored["col_strand_is_plus"][valid_pas_cols][None, :]
                pas_reliable[:, valid_pas_pos] = (r_plus & c_plus) | (r_minus & (~c_plus))

        if split_strategy == "gene" and split != "all":
            g_mask_1d = np.array([s == split for s in gene_holdout_split], dtype=bool)
        else:
            g_mask_1d = np.ones(len(gene_ids), dtype=bool)
        gene_eval_mask = np.broadcast_to(g_mask_1d[None, :], (n_samples, len(gene_ids))).copy()
        gene_abundance_eval_mask = gene_eval_mask & (~overlapping_reg_gene_mask[None, :])

        return cls(
            sample_ids=sample_ids,
            state_vectors=torch.from_numpy(state_mat),
            regulator_dosage=torch.from_numpy(reg_dosage),
            pas_counts=torch.from_numpy(pas_sub),
            pas_reliable_mask=torch.from_numpy(pas_reliable),
            gene_counts=torch.from_numpy(gene_sub),
            gene_log1p_cp10k=torch.from_numpy(gene_log1p_cp10k),
            gene_eval_mask=torch.from_numpy(gene_eval_mask),
            gene_abundance_eval_mask=torch.from_numpy(gene_abundance_eval_mask),
            pas_to_gene_idx=torch.from_numpy(pas_to_gene_idx),
            pas_relative_pos=torch.from_numpy(pas_relative_pos),
            pas_rank_pos=torch.from_numpy(pas_rank_pos),
            pas_site_class=torch.from_numpy(pas_site_class),
            total_umi_per_sample=torch.from_numpy(total_umi),
            scaffold_graph=scaffold_graph,
            metadata={
                "bundle_dir": str(bdir),
                "resolution": resolution,
                "tier": tier_norm,
                "split": split,
                "split_strategy": split_strategy,
                "gene_ensembl_ids": gene_ids,
                "pas_ids": [str(p) for p in scaffold_graph["pas"].node_ids],
                "regulator_ensembl_ids": reg_ensembl_ids,
                "overlapping_reg_gene_mask": overlapping_reg_gene_mask.tolist(),
                "reg_observed_mask": reg_observed_mask.tolist(),
                "n_fallback_pas_unmapped": int((~valid_pas_pos).sum()),
            },
        )


def create_factorized_mammary_loader(
    dataset: FactorizedMammaryDataset,
    *,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    attach_scaffold: bool = False,
) -> DataLoader:
    """Create a PyTorch DataLoader yielding `FactorizedMammaryBatch` objects."""

    def _collate(items: list[dict[str, Any]]) -> FactorizedMammaryBatch:
        return FactorizedMammaryBatch(
            sample_ids=[it["sample_id"] for it in items],
            state_vectors=torch.stack([it["state_vector"] for it in items], dim=0),
            regulator_dosage=torch.stack([it["regulator_dosage"] for it in items], dim=0),
            pas_counts=torch.stack([it["pas_counts"] for it in items], dim=0),
            pas_reliable_mask=torch.stack([it["pas_reliable_mask"] for it in items], dim=0),
            gene_counts=torch.stack([it["gene_counts"] for it in items], dim=0),
            gene_log1p_cp10k=torch.stack([it["gene_log1p_cp10k"] for it in items], dim=0),
            gene_eval_mask=torch.stack([it["gene_eval_mask"] for it in items], dim=0),
            gene_abundance_eval_mask=torch.stack([it["gene_abundance_eval_mask"] for it in items], dim=0),
            pas_to_gene_idx=dataset.pas_to_gene_idx,
            pas_relative_pos=dataset.pas_relative_pos,
            pas_rank_pos=dataset.pas_rank_pos,
            pas_site_class=dataset.pas_site_class,
            total_umi_per_sample=torch.stack([it["total_umi"] for it in items], dim=0),
            scaffold_graph=dataset.scaffold_graph if attach_scaffold else None,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate,
    )


def build_synthetic_mammary_cohort(
    *,
    n_genes: int = 8,
    n_train: int = 48,
    n_val: int = 16,
    n_test: int = 16,
    include_tier_b_pal2017: bool = True,
    seed: int = 42,
) -> tuple[HeteroData, dict[str, FactorizedMammaryDataset]]:
    """Build a deterministic biophysical synthetic cohort and validated `HeteroData` scaffold for unit tests."""
    rng = np.random.default_rng(seed)

    # Core regulator panel (5 RBPs + 2 CPA factors) with verified GRCm38 IDs via utrnnet.priors.orthologs
    rbp_specs = [
        ("Zfp36", "ZFP36", to_mouse_ensembl_id("Zfp36") or "ENSMUSG00000044786"),
        ("Elavl1", "ELAVL1", to_mouse_ensembl_id("Elavl1") or "ENSMUSG00000040028"),
        ("Khsrp", "KHSRP", to_mouse_ensembl_id("Khsrp") or "ENSMUSG00000007670"),
        ("Snrnp70", "SNRNP70", to_mouse_ensembl_id("Snrnp70") or "ENSMUSG00000063511"),
        ("U2af2", "U2AF2", to_mouse_ensembl_id("U2af2") or "ENSMUSG00000030435"),
    ]
    cpa_specs = [
        ("Nudt21", "NUDT21", to_mouse_ensembl_id("Nudt21") or "ENSMUSG00000031754"),
        ("Cstf2", "CSTF2", to_mouse_ensembl_id("Cstf2") or "ENSMUSG00000031256"),
    ]

    data = HeteroData()
    data.schema_version = SCHEMA_VERSION
    data.is_temporal_observation = False
    data.is_static_cis_scaffold = True

    data["population"].x = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.float32)
    data["population"].x_missing_mask = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.bool)
    data["population"].node_ids = []

    # Alternate + and - strands so Tier-B Pal_2017 (+) masking covers half the genes
    gene_strands = ["+" if g % 2 == 0 else "-" for g in range(n_genes)]
    gene_ids = [f"ENSMUSG_SYN_{g:04d}" for g in range(n_genes)]
    gene_symbols = [f"SynGene{g}" for g in range(n_genes)]
    gene_has_are = [g % 2 == 0 for g in range(n_genes)]  # Half have strong distal AREs
    gene_holdout = ["train" if g < max(1, int(0.6 * n_genes)) else ("val" if g < int(0.8 * n_genes) else "test") for g in range(n_genes)]

    # Each gene has 3 PAS: proximal exonic_3utr (0.15), intronic_ipa (0.45), distal exonic_3utr/extended_3p (0.95)
    n_pas_per_gene = 3
    n_pas = n_genes * n_pas_per_gene
    pas_to_gene = np.repeat(np.arange(n_genes, dtype=np.int64), n_pas_per_gene)
    rel_pos = np.tile(np.array([0.15, 0.45, 0.95], dtype=np.float32), n_genes)
    rank_pos = _compute_rank_pos(pas_to_gene, rel_pos)
    site_classes = np.tile(np.array([0, 1, 2], dtype=np.int64), n_genes)  # prox 3'UTR, intronic_ipa, extended_3p
    pas_ids = []
    pas_is_plus = []
    for g in range(n_genes):
        st = gene_strands[g]
        for s_idx, cls_name in enumerate(("exonic_3utr", "intronic_ipa", "extended_3p")):
            pas_ids.append(f"{gene_ids[g]}:chr1:{1000 + g * 500 + s_idx * 100}:{st}:{cls_name}")
            pas_is_plus.append(st == "+")

    gene_x = np.zeros((n_genes, len(NODE_FEATURE_SCHEMAS["gene"])), dtype=np.float32)
    gene_x[:, 0] = 0.0
    gene_x[:, 1] = float(n_pas_per_gene)
    gene_x[:, 2] = float(n_pas_per_gene)
    gene_miss = np.zeros_like(gene_x, dtype=bool)
    gene_miss[:, 0] = True
    gene_miss[:, 3:6] = True
    data["gene"].x = torch.from_numpy(gene_x)
    data["gene"].x_missing_mask = torch.from_numpy(gene_miss)
    data["gene"].node_ids = gene_ids
    data["gene"].gene_symbols = gene_symbols
    data["gene"].gene_holdout_split = gene_holdout
    data["gene"].is_plus_strand = torch.tensor([s == "+" for s in gene_strands], dtype=torch.bool)

    pas_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["pas"])), dtype=np.float32)
    pas_x[:, 0] = rel_pos
    pas_x[:, 1] = np.array([1.0 if p else -1.0 for p in pas_is_plus], dtype=np.float32)
    pas_miss = np.zeros_like(pas_x, dtype=bool)
    pas_miss[:, 2:5] = True
    data["pas"].x = torch.from_numpy(pas_x)
    data["pas"].x_missing_mask = torch.from_numpy(pas_miss)
    data["pas"].node_ids = pas_ids
    data["pas"].pas_to_gene_idx = torch.from_numpy(pas_to_gene)
    data["pas"].pas_site_class = torch.from_numpy(site_classes)
    data["pas"].pas_rank_pos = torch.from_numpy(rank_pos)
    data["pas"].is_plus_strand = torch.tensor(pas_is_plus, dtype=torch.bool)

    iso_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["utr_isoform"])), dtype=np.float32)
    iso_x[:, 0] = np.log1p(300.0 + 1700.0 * rel_pos)
    iso_x[:, 1] = 1.0
    iso_x[:, 3] = 1.0
    iso_miss = np.zeros_like(iso_x, dtype=bool)
    iso_miss[:, 2] = True
    data["utr_isoform"].x = torch.from_numpy(iso_x)
    data["utr_isoform"].x_missing_mask = torch.from_numpy(iso_miss)
    data["utr_isoform"].node_ids = [f"iso::{pid}" for pid in pas_ids]
    data["utr_isoform"].ambiguity_code = torch.zeros(n_pas, dtype=torch.long)
    data["utr_isoform"].is_unresolved_mask = torch.zeros(n_pas, dtype=torch.bool)
    data["utr_isoform"].span_code = torch.full((n_pas,), SPAN_STATUS_TO_CODE["within_span_limit"], dtype=torch.long)

    rr_x = np.zeros((n_pas, len(NODE_FEATURE_SCHEMAS["regulatory_region"])), dtype=np.float32)
    is_autr = site_classes == 2
    rr_x[:, 0] = rel_pos
    rr_x[:, 1] = 400.0
    rr_x[:, 2] = 0.9
    rr_x[:, 3] = 0.5
    rr_x[:, 4] = is_autr.astype(np.float32)
    rr_x[:, 5] = 0.85
    rr_miss = np.zeros_like(rr_x, dtype=bool)
    rr_miss[:, 3] = True
    data["regulatory_region"].x = torch.from_numpy(rr_x)
    data["regulatory_region"].x_missing_mask = torch.from_numpy(rr_miss)
    data["regulatory_region"].node_ids = [f"rr::{pid}" for pid in pas_ids]

    rbp_x = np.zeros((len(rbp_specs), len(NODE_FEATURE_SCHEMAS["regulator"])), dtype=np.float32)
    rbp_x[:, 0] = 1.2
    rbp_x[:, 1] = 0.8
    rbp_x[:, 2] = 1.0
    rbp_x[:, 4] = 1.0
    rbp_iv = np.array([RBP_PRIOR_REGISTRY[hs].intrinsic_vector.to_list() for _, hs, _ in rbp_specs], dtype=np.float32)
    data["regulator"].x = torch.from_numpy(rbp_x)
    data["regulator"].x_missing_mask = torch.zeros_like(data["regulator"].x, dtype=torch.bool)
    data["regulator"].node_ids = [eid for _, _, eid in rbp_specs]
    data["regulator"].gene_symbols = [ms for ms, _, _ in rbp_specs]
    data["regulator"].human_symbols = [hs for _, hs, _ in rbp_specs]
    data["regulator"].intrinsic_vector = torch.from_numpy(rbp_iv)

    cpa_x = np.zeros((len(cpa_specs), len(NODE_FEATURE_SCHEMAS["cpa_factor"])), dtype=np.float32)
    cpa_x[:, 0] = 1.4
    cpa_x[:, 1] = 0.85
    cpa_iv = np.array([RBP_PRIOR_REGISTRY[hs].intrinsic_vector.to_list() for _, hs, _ in cpa_specs], dtype=np.float32)
    data["cpa_factor"].x = torch.from_numpy(cpa_x)
    data["cpa_factor"].x_missing_mask = torch.zeros_like(data["cpa_factor"].x, dtype=torch.bool)
    data["cpa_factor"].node_ids = [eid for _, _, eid in cpa_specs]
    data["cpa_factor"].gene_symbols = [ms for ms, _, _ in cpa_specs]
    data["cpa_factor"].human_symbols = [hs for _, hs, _ in cpa_specs]
    data["cpa_factor"].intrinsic_vector = torch.from_numpy(cpa_iv)

    pas_ar = np.arange(n_pas, dtype=np.int64)
    st_ea = np.column_stack([np.ones(n_pas, dtype=np.float32), np.ones(n_pas, dtype=np.float32)])
    _set_bidirectional_edges(data, "gene", "has_pas", "pas", pas_to_gene, pas_ar, st_ea, None, "sequence_or_import")
    _set_bidirectional_edges(data, "utr_isoform", "contains_site", "regulatory_region", pas_ar, pas_ar, st_ea, None, "sequence_or_import")
    an_ea = np.column_stack([np.ones(n_pas), np.zeros(n_pas), np.zeros(n_pas), np.ones(n_pas)]).astype(np.float32)
    _set_bidirectional_edges(data, "pas", "defines_isoform", "utr_isoform", pas_ar, pas_ar, an_ea, None, "annotation_model")

    # Biophysical cis edges: AUBPs bind distal aUTR; U1/U2AF bind intronic IPA flanks
    rr_b, reg_b, prior_b = [], [], []
    rg_pairs = []
    for g in range(n_genes):
        p_prox, p_ipa, p_dist = g * 3, g * 3 + 1, g * 3 + 2
        if gene_has_are[g]:
            for r_i in (0, 1, 2):  # Zfp36, Elavl1, Khsrp on distal aUTR
                rr_b.append(p_dist)
                reg_b.append(r_i)
                prior_b.append(0.95)
                rg_pairs.append((r_i, g))
        else:
            # Non-ARE genes still get weak Elavl1 proximal/housekeeping connection
            rr_b.append(p_prox)
            reg_b.append(1)
            prior_b.append(0.35)
            rg_pairs.append((1, g))
        for r_i in (3, 4):  # Snrnp70, U2af2 on intronic IPA flank
            rr_b.append(p_ipa)
            reg_b.append(r_i)
            prior_b.append(0.90)
            rg_pairs.append((r_i, g))

    cb_ea = np.zeros((len(rr_b), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    cb_ea[:, 0] = np.asarray(prior_b, dtype=np.float32)
    cb_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_matching_context"]
    cb_em = np.zeros_like(cb_ea, dtype=bool)
    cb_em[:, 1] = True
    cb_em[:, 3] = True
    _set_bidirectional_edges(
        data, "regulatory_region", "candidate_binding", "regulator", np.asarray(rr_b), np.asarray(reg_b), cb_ea, cb_em, "experimental_matching_context"
    )

    rg_u = sorted(set(rg_pairs))
    rg_ea = np.zeros((len(rg_u), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    rg_ea[:, 0] = 0.8
    rg_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_matching_context"]
    rg_em = np.zeros_like(rg_ea, dtype=bool)
    rg_em[:, 1] = True
    rg_em[:, 3] = True
    _set_bidirectional_edges(
        data, "regulator", "candidate_regulation", "gene", np.asarray([x[0] for x in rg_u]), np.asarray([x[1] for x in rg_u]), rg_ea, rg_em, "experimental_matching_context"
    )

    cpa_s = np.repeat(np.arange(len(cpa_specs), dtype=np.int64), n_genes)
    cpa_d = np.tile(np.arange(n_genes, dtype=np.int64), len(cpa_specs))
    cg_ea = np.zeros((len(cpa_s), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    cg_ea[:, 0] = 0.85
    cg_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_other_context"]
    cg_em = np.zeros_like(cg_ea, dtype=bool)
    cg_em[:, 1] = True
    cg_em[:, 3] = True
    _set_bidirectional_edges(data, "cpa_factor", "modulates_apa", "gene", cpa_s, cpa_d, cg_ea, cg_em, "experimental_other_context")

    validate_cell_regulatory_state(data, raise_on_error=True)

    n_reg_total = len(rbp_specs) + len(cpa_specs)
    datasets: dict[str, FactorizedMammaryDataset] = {}
    for split_name, n_samp in (("train", n_train), ("val", n_val), ("test", n_test)):
        # Sample states along pseudotime [0, 1] and epochs 0..7
        pt = rng.uniform(0.0, 1.0, size=n_samp).astype(np.float32)
        ep = np.clip((pt * N_EPOCHS).astype(np.int64), 0, N_EPOCHS - 1)
        state_vec = np.zeros((n_samp, STATE_DIM), dtype=np.float32)
        state_vec[:, 0] = pt
        state_vec[:, 1] = 0.5 + 0.3 * np.sin(np.pi * pt)
        state_vec[:, 2] = -2.0 + 1.5 * pt
        state_vec[:, 3] = np.clip(1.0 - pt, 0.0, 1.0)
        state_vec[:, 4] = np.clip(0.5 * np.sin(np.pi * pt), 0.0, 1.0)
        state_vec[:, 5] = np.exp(-((pt - 0.78) ** 2) / 0.03)  # Lactation peak
        state_vec[:, 6] = np.clip((pt - 0.75) * 2.0, 0.0, 1.0)  # Involution
        state_vec[:, 7] = 1.0  # is_epithelial
        state_vec[np.arange(n_samp), 8 + ep] = 1.0

        # Regulator dosages driven by stage + independent biological variance
        r = np.zeros((n_samp, n_reg_total), dtype=np.float32)
        r[:, 0] = 0.4 + 2.0 * state_vec[:, 5] + rng.normal(0.0, 0.35, size=n_samp)  # Zfp36 peaks in lactation
        r[:, 1] = 1.5 - 0.6 * pt + rng.normal(0.0, 0.35, size=n_samp)  # Elavl1 high early
        r[:, 2] = 0.8 + 0.5 * state_vec[:, 6] + rng.normal(0.0, 0.25, size=n_samp)  # Khsrp
        r[:, 3] = 1.6 - 0.8 * state_vec[:, 6] + rng.normal(0.0, 0.35, size=n_samp)  # Snrnp70 drops in involution
        r[:, 4] = 1.2 + 0.3 * pt + rng.normal(0.0, 0.25, size=n_samp)
        r[:, 5] = 1.4 - 0.7 * state_vec[:, 5] + rng.normal(0.0, 0.30, size=n_samp)  # Nudt21
        r[:, 6] = 0.7 + 1.1 * state_vec[:, 5] + rng.normal(0.0, 0.30, size=n_samp)  # Cstf2
        r = np.clip(r, 0.05, 4.0).astype(np.float32)

        pas_counts = np.zeros((n_samp, n_pas), dtype=np.float32)
        gene_counts = np.zeros((n_samp, n_genes), dtype=np.float32)
        pas_reliable = np.ones((n_samp, n_pas), dtype=bool)
        total_umi = np.full(n_samp, 10000.0, dtype=np.float32)

        for c in range(n_samp):
            for g in range(n_genes):
                # Biophysical ground-truth PAS logits driven by regulators & state
                l_prox = 0.4 + 0.8 * r[c, 6] - 0.5 * r[c, 5] + (0.6 * r[c, 0] if gene_has_are[g] else 0.0)
                l_ipa = -0.3 - 0.9 * r[c, 3] + 0.4 * state_vec[c, 6]
                l_dist = 0.5 + 0.9 * r[c, 5] - 0.7 * r[c, 6] + (0.8 * r[c, 1] - 0.9 * r[c, 0] if gene_has_are[g] else 0.2)
                logits_g = np.array([l_prox, l_ipa, l_dist], dtype=np.float64)
                logits_g -= logits_g.max()
                probs_g = np.exp(logits_g) / np.exp(logits_g).sum()

                depth_g = int(rng.integers(35, 90))
                counts_g = rng.multinomial(depth_g, probs_g).astype(np.float32)
                pas_counts[c, g * 3 : g * 3 + 3] = counts_g

                # UTR-coupled abundance: differentiation drive + Zfp36-mediated distal ARE decay + IPA penalty
                tx_drive = 2.0 + 1.4 * pt[c] + 0.6 * state_vec[c, 5] + (0.45 if gene_has_are[g] else 0.0)
                are_decay = (-1.1 * r[c, 0] + 0.6 * r[c, 1]) * probs_g[2] if gene_has_are[g] else 0.15 * r[c, 1] * probs_g[0]
                ipa_pen = -0.85 * probs_g[1]
                log_mu = np.clip(tx_drive + are_decay + ipa_pen + rng.normal(0.0, 0.08), 0.2, 7.0)
                gene_counts[c, g] = float(np.expm1(log_mu))

            if include_tier_b_pal2017 and (c % 4 == 3):
                # Simulate Pal_2017 10x_v1 (+) strand caveat on every 4th sample
                pas_reliable[c, np.array(pas_is_plus, dtype=bool)] = False

        gene_log1p_cp10k = np.log1p(gene_counts).astype(np.float32)
        gene_eval_mask = np.ones((n_samp, n_genes), dtype=bool)

        datasets[split_name] = FactorizedMammaryDataset(
            sample_ids=[f"syn_{split_name}_{i:03d}" for i in range(n_samp)],
            state_vectors=torch.from_numpy(state_vec),
            regulator_dosage=torch.from_numpy(r),
            pas_counts=torch.from_numpy(pas_counts),
            pas_reliable_mask=torch.from_numpy(pas_reliable),
            gene_counts=torch.from_numpy(gene_counts),
            gene_log1p_cp10k=torch.from_numpy(gene_log1p_cp10k),
            gene_eval_mask=torch.from_numpy(gene_eval_mask),
            pas_to_gene_idx=torch.from_numpy(pas_to_gene),
            pas_relative_pos=torch.from_numpy(rel_pos),
            pas_rank_pos=torch.from_numpy(rank_pos),
            pas_site_class=torch.from_numpy(site_classes),
            total_umi_per_sample=torch.from_numpy(total_umi),
            scaffold_graph=data,
            metadata={"synthetic": True, "split": split_name, "gene_has_are": gene_has_are},
        )

    return data, datasets
