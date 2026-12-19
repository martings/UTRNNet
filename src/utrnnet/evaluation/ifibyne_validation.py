"""Mandatory Phase 5 IFIBYNE Kordon/Beckerman validation suite (Gates 1, 2, and 3)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    EVIDENCE_TIER_FACTORS,
    NODE_FEATURE_SCHEMAS,
    EDGE_FEATURE_SCHEMAS,
    SCHEMA_VERSION,
    SPAN_STATUS_TO_CODE,
    validate_cell_regulatory_state,
)
from utrnnet.data.factorized_mammary import (
    N_EPOCHS,
    STATE_DIM,
    FactorizedMammaryBatch,
    FactorizedMammaryDataset,
    _compute_rank_pos,
    _set_bidirectional_edges,
)
from utrnnet.evaluation.directional_prior_benchmark import _direction_agrees
from utrnnet.models.perturbation_v02 import (
    PerturbationV02Output,
    UTRNNetV02PerturbationModel,
    extract_cis_region_topology,
)
from utrnnet.priors.catalog import RBP_PRIOR_REGISTRY
from utrnnet.priors.orthologs import to_mouse_ensembl_id
from utrnnet.training.perturbation_calibration import load_perturbation_checkpoint

GATE1_REGULATORS: tuple[str, ...] = ("ELAVL1", "ZFP36", "NUDT21", "CSTF2", "PABPN1", "SNRNP70")
GATE2_ARE_RETAINING: tuple[str, ...] = ("Lif", "Tnf")
GATE2_PROXIMAL_SHORTENED: tuple[str, ...] = ("Csn2", "Wap", "Stat5a", "Itgb1")
GATE3_MULTI_IPA_LANDMARKS: tuple[str, ...] = ("Lifr", "Stat3", "Gfra1", "Trp63", "Itgb1")
GATE3_HOUSEKEEPING_CONTROLS: tuple[str, ...] = ("Actb", "Gapdh")


@dataclass(frozen=True)
class Gate1Result:
    """Gate 1: 100% biophysical directional sign consistency across 6 core regulators."""

    passed: bool
    consistency_pct: float
    n_passed: int
    n_total: int
    per_regulator: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class Gate2Result:
    """Gate 2: KD_Zfp36 Lactation Escape Bifurcation on held-out IFIBYNE benchmark genes."""

    passed: bool
    lactation_are_rescue: float
    lactation_shortened_rescue: float
    involution_are_rescue: float
    lactation_bifurcation_gap: float
    lactation_vs_involution_ratio: float
    are_decay_rate_delta: float
    shortened_decay_rate_delta: float
    per_gene_lactation_rescue: dict[str, float]
    per_gene_involution_rescue: dict[str, float]


@dataclass(frozen=True)
class Gate3Result:
    """Gate 3: Selective IPA surge (Snrnp70/Pabpn1), core CPA contrast, & Runx1 switching."""

    passed: bool
    snrnp70_multi_ipa_delta: float
    snrnp70_non_ipa_delta: float
    pabpn1_multi_ipa_delta: float
    pabpn1_non_ipa_delta: float
    nudt21_delta_si: float
    cstf2_delta_si: float
    cpa_contrast_delta_si: float
    runx1_nudt21_delta_si: float
    runx1_cstf2_delta_si: float
    runx1_snrnp70_delta_ipa: float
    per_gene_ipa_deltas: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class IFIBYNEValidationReport:
    """Full IFIBYNE Kordon/Beckerman validation suite report covering Gates 1–3."""

    gate1: Gate1Result
    gate2: Gate2Result
    gate3: Gate3Result
    all_gates_passed: bool
    checkpoint_path: str | None = None
    anti_leakage_heldout_genes: tuple[str, ...] = ()
    validation_stage: str = "mechanistic_prior_consistency"
    biological_acceptance_notice: str = (
        "Evaluates mechanistic propagation of v_intrinsic and cis-topology priors; "
        "independent empirical perturbation outcomes are required for biological acceptance."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_gates_passed": self.all_gates_passed,
            "checkpoint_path": self.checkpoint_path,
            "anti_leakage_heldout_genes": list(self.anti_leakage_heldout_genes),
            "validation_stage": self.validation_stage,
            "biological_acceptance_notice": self.biological_acceptance_notice,
            "gate1": asdict(self.gate1),
            "gate2": asdict(self.gate2),
            "gate3": asdict(self.gate3),
        }


def build_synthetic_ifibyne_cohort(
    *,
    n_train: int = 48,
    n_val: int = 16,
    n_test: int = 24,
    include_tier_b_pal2017: bool = True,
    seed: int = 42,
) -> tuple[HeteroData, dict[str, FactorizedMammaryDataset]]:
    """Build a synthetic IFIBYNE cohort with strictly held-out test landmarks and 10 train genes."""
    rng = np.random.default_rng(seed)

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
        ("Pabpn1", "PABPN1", to_mouse_ensembl_id("Pabpn1") or "ENSMUSG00000022194"),
    ]

    # Define 10 training genes + 13 held-out IFIBYNE benchmark test genes
    # tuple: (symbol, split, has_distal_are, has_ipa, is_shortened_in_lactation)
    gene_specs: list[tuple[str, str, bool, bool, bool]] = [
        # Training genes (only these receive loss during calibration)
        ("TrainAreIpa0", "train", True, True, False),
        ("TrainAreIpa1", "train", True, True, False),
        ("TrainAre0", "train", True, False, False),
        ("TrainAre1", "train", True, False, False),
        ("TrainShortAre0", "train", True, False, True),
        ("TrainShortAre1", "train", True, False, True),
        ("TrainIpa0", "train", False, True, False),
        ("TrainIpa1", "train", False, True, False),
        ("TrainIpa2", "train", False, True, False),
        ("TrainHk0", "train", False, False, False),
        ("TrainHk1", "train", False, False, False),
        # Held-out IFIBYNE test landmarks (ZERO training supervision)
        ("Lif", "test", True, False, False),
        ("Tnf", "test", True, False, False),
        ("Csn2", "test", False, False, True),
        ("Wap", "test", False, False, True),
        ("Stat5a", "test", False, False, True),
        ("Itgb1", "test", True, True, True),  # Proximal-shortened in lactation, distal+IPA in non-lactation
        ("Lifr", "test", True, True, False),
        ("Stat3", "test", False, True, False),
        ("Gfra1", "test", False, True, False),
        ("Trp63", "test", True, True, False),
        ("Runx1", "test", True, True, False),
        ("Actb", "test", False, False, False),
        ("Gapdh", "test", False, False, False),
    ]
    n_genes = len(gene_specs)
    gene_symbols = [g[0] for g in gene_specs]
    gene_holdout = [g[1] for g in gene_specs]
    gene_has_are = [g[2] for g in gene_specs]
    gene_has_ipa = [g[3] for g in gene_specs]
    gene_short_lac = [g[4] for g in gene_specs]
    gene_ids = [to_mouse_ensembl_id(s) or f"ENSMUSG_IFI_{i:04d}" for i, s in enumerate(gene_symbols)]
    gene_strands = ["+" if i % 2 == 0 else "-" for i in range(n_genes)]

    # Build PAS list: non-IPA genes get 2 PAS (proximal exonic_3utr, distal extended_3p),
    # IPA genes get 3 PAS (proximal exonic_3utr, intronic_ipa, distal extended_3p)
    pas_to_gene_list: list[int] = []
    rel_pos_list: list[float] = []
    site_class_list: list[int] = []
    pas_ids: list[str] = []
    pas_is_plus: list[bool] = []
    gene_pas_ranges: list[tuple[int, int]] = []

    for g_i, (sym, _, _are, has_ipa, _short) in enumerate(gene_specs):
        start_p = len(pas_to_gene_list)
        st = gene_strands[g_i]
        is_p = st == "+"
        sites = (
            [(0.15, 0, "exonic_3utr"), (0.45, 1, "intronic_ipa"), (0.95, 2, "extended_3p")]
            if has_ipa
            else [(0.15, 0, "exonic_3utr"), (0.95, 2, "extended_3p")]
        )
        for s_k, (rpos, scls, cname) in enumerate(sites):
            pas_to_gene_list.append(g_i)
            rel_pos_list.append(rpos)
            site_class_list.append(scls)
            pas_ids.append(f"{gene_ids[g_i]}:chr1:{1000 + g_i * 600 + s_k * 100}:{st}:{cname}")
            pas_is_plus.append(is_p)
        gene_pas_ranges.append((start_p, len(pas_to_gene_list)))

    n_pas = len(pas_to_gene_list)
    pas_to_gene = np.asarray(pas_to_gene_list, dtype=np.int64)
    rel_pos = np.asarray(rel_pos_list, dtype=np.float32)
    rank_pos = _compute_rank_pos(pas_to_gene, rel_pos)
    site_classes = np.asarray(site_class_list, dtype=np.int64)

    data = HeteroData()
    data.schema_version = SCHEMA_VERSION
    data.is_temporal_observation = False
    data.is_static_cis_scaffold = True

    data["population"].x = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.float32)
    data["population"].x_missing_mask = torch.zeros((0, len(NODE_FEATURE_SCHEMAS["population"])), dtype=torch.bool)
    data["population"].node_ids = []

    gene_x = np.zeros((n_genes, len(NODE_FEATURE_SCHEMAS["gene"])), dtype=np.float32)
    for g_i, (s_p, e_p) in enumerate(gene_pas_ranges):
        gene_x[g_i, 1] = float(e_p - s_p)
        gene_x[g_i, 2] = float(e_p - s_p)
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
    rr_x[:, 3] = np.where(is_autr, 0.85, 1.0).astype(np.float32)
    rr_x[:, 4] = is_autr.astype(np.float32)
    rr_x[:, 5] = 0.85
    rr_miss = np.zeros_like(rr_x, dtype=bool)
    rr_miss[:, 2] = True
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

    # Mechanistic cis binding: AUBPs on distal aUTR for ARE genes; U1/U2AF ONLY on IPA flanks
    rr_b, reg_b, prior_b = [], [], []
    rg_pairs: list[tuple[int, int]] = []
    for g_i, (s_p, e_p) in enumerate(gene_pas_ranges):
        p_prox = s_p
        p_dist = e_p - 1
        if gene_has_are[g_i]:
            for r_i in (0, 1, 2):  # Zfp36, Elavl1, Khsrp bind distal aUTR
                rr_b.append(p_dist)
                reg_b.append(r_i)
                prior_b.append(0.95)
                rg_pairs.append((r_i, g_i))
        else:
            # Non-ARE genes lack Zfp36 binding; mild Elavl1 proximal stability on non-shortened genes
            if not gene_short_lac[g_i]:
                rr_b.append(p_prox)
                reg_b.append(1)
                prior_b.append(0.30)
                rg_pairs.append((1, g_i))
        if gene_has_ipa[g_i]:
            p_ipa = s_p + 1
            for r_i in (3, 4):  # Snrnp70, U2af2 bind intronic IPA flank
                rr_b.append(p_ipa)
                reg_b.append(r_i)
                prior_b.append(0.95)
                rg_pairs.append((r_i, g_i))

    cb_ea = np.zeros((len(rr_b), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    cb_ea[:, 0] = np.asarray(prior_b, dtype=np.float32)
    cb_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_matching_context"]
    cb_em = np.zeros_like(cb_ea, dtype=bool)
    cb_em[:, 1] = True
    cb_em[:, 3] = True
    _set_bidirectional_edges(
        data,
        "regulatory_region",
        "candidate_binding",
        "regulator",
        np.asarray(rr_b, dtype=np.int64),
        np.asarray(reg_b, dtype=np.int64),
        cb_ea,
        cb_em,
        "experimental_matching_context",
    )

    rg_u = sorted(set(rg_pairs))
    rg_ea = np.zeros((len(rg_u), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    rg_ea[:, 0] = 0.8
    rg_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_matching_context"]
    rg_em = np.zeros_like(rg_ea, dtype=bool)
    rg_em[:, 1] = True
    rg_em[:, 3] = True
    _set_bidirectional_edges(
        data,
        "regulator",
        "candidate_regulation",
        "gene",
        np.asarray([x[0] for x in rg_u], dtype=np.int64),
        np.asarray([x[1] for x in rg_u], dtype=np.int64),
        rg_ea,
        rg_em,
        "experimental_matching_context",
    )

    # CPA factors modulate APA across multi-PAS genes (including Pabpn1!)
    # Lactation-shortened genes carry strong Cstf2 proximal-cleavage bias and weak Nudt21 CFIm bias
    cpa_s = np.repeat(np.arange(len(cpa_specs), dtype=np.int64), n_genes)
    cpa_d = np.tile(np.arange(n_genes, dtype=np.int64), len(cpa_specs))
    cg_priors = np.full(len(cpa_s), 0.85, dtype=np.float32)
    for k, (ci, gi) in enumerate(zip(cpa_s.tolist(), cpa_d.tolist())):
        if gene_short_lac[gi]:
            if ci == 0:  # Nudt21
                cg_priors[k] = 0.25
            elif ci == 1:  # Cstf2
                cg_priors[k] = 0.98
        elif gene_has_are[gi] and ci == 0:
            cg_priors[k] = 0.95
    cg_ea = np.zeros((len(cpa_s), len(EDGE_FEATURE_SCHEMAS["inferred_candidate"])), dtype=np.float32)
    cg_ea[:, 0] = cg_priors
    cg_ea[:, 2] = EVIDENCE_TIER_FACTORS["experimental_other_context"]
    cg_em = np.zeros_like(cg_ea, dtype=bool)
    cg_em[:, 1] = True
    cg_em[:, 3] = True
    _set_bidirectional_edges(data, "cpa_factor", "modulates_apa", "gene", cpa_s, cpa_d, cg_ea, cg_em, "experimental_other_context")

    validate_cell_regulatory_state(data, raise_on_error=True)

    n_reg_total = len(rbp_specs) + len(cpa_specs)
    train_gene_mask_1d = np.array([s == "train" for s in gene_holdout], dtype=bool)
    test_gene_mask_1d = np.array([s == "test" for s in gene_holdout], dtype=bool)

    datasets: dict[str, FactorizedMammaryDataset] = {}
    for split_name, n_samp in (("train", n_train), ("val", n_val), ("test", n_test)):
        state_vec = np.zeros((n_samp, STATE_DIM), dtype=np.float32)
        if split_name == "test":
            # Half Lactation (epoch 6), half Involution (epoch 7) for crisp Gate 2 contrast
            n_lac = n_samp // 2
            ep = np.array([6] * n_lac + [7] * (n_samp - n_lac), dtype=np.int64)
            pt = np.where(ep == 6, rng.uniform(0.75, 0.83, size=n_samp), rng.uniform(0.90, 0.98, size=n_samp)).astype(np.float32)
        else:
            pt = rng.uniform(0.05, 0.98, size=n_samp).astype(np.float32)
            ep = np.clip((pt * N_EPOCHS).astype(np.int64), 0, N_EPOCHS - 1)

        state_vec[:, 0] = pt
        state_vec[:, 1] = 0.5 + 0.3 * np.sin(np.pi * pt)
        state_vec[:, 2] = -2.0 + 1.5 * pt
        state_vec[:, 3] = np.clip(1.0 - pt, 0.0, 1.0)
        state_vec[:, 4] = np.clip(0.5 * np.sin(np.pi * pt), 0.0, 1.0)
        state_vec[:, 5] = np.exp(-((pt - 0.78) ** 2) / 0.015)  # Lactation peak
        state_vec[:, 6] = np.clip((pt - 0.82) * 5.0, 0.0, 1.0)  # Involution
        state_vec[:, 7] = 1.0
        state_vec[np.arange(n_samp), 8 + ep] = 1.0

        r = np.zeros((n_samp, n_reg_total), dtype=np.float32)
        r[:, 0] = np.where(ep == 6, 2.60, 0.55 + 0.65 * state_vec[:, 5]) + rng.normal(0.0, 0.06, size=n_samp)  # Zfp36 peaks sharply in Lactation
        r[:, 1] = 1.5 - 0.5 * pt + rng.normal(0.0, 0.12, size=n_samp)  # Elavl1
        r[:, 2] = 0.8 + 0.4 * state_vec[:, 6] + rng.normal(0.0, 0.10, size=n_samp)  # Khsrp
        r[:, 3] = 1.6 - 0.5 * state_vec[:, 6] + rng.normal(0.0, 0.12, size=n_samp)  # Snrnp70
        r[:, 4] = 1.2 + 0.2 * pt + rng.normal(0.0, 0.10, size=n_samp)  # U2af2
        r[:, 5] = 1.4 - 0.4 * state_vec[:, 5] + rng.normal(0.0, 0.10, size=n_samp)  # Nudt21
        r[:, 6] = 0.8 + 0.8 * state_vec[:, 5] + rng.normal(0.0, 0.10, size=n_samp)  # Cstf2
        r[:, 7] = 1.3 - 0.3 * state_vec[:, 6] + rng.normal(0.0, 0.10, size=n_samp)  # Pabpn1
        r = np.clip(r, 0.20, 4.0).astype(np.float32)

        pas_counts = np.zeros((n_samp, n_pas), dtype=np.float32)
        gene_counts = np.zeros((n_samp, n_genes), dtype=np.float32)
        pas_reliable = np.ones((n_samp, n_pas), dtype=bool)
        total_umi = np.full(n_samp, 10000.0, dtype=np.float32)

        for c in range(n_samp):
            is_lac = ep[c] == 6 or state_vec[c, 5] > 0.65
            for g_i, (s_p, e_p) in enumerate(gene_pas_ranges):
                if gene_short_lac[g_i] and is_lac:
                    # Proximal-shortened lactation escape (Itgb1, Csn2, Wap, Stat5a)
                    l_prox = 3.6
                    l_dist = -2.8
                else:
                    l_prox = 0.1 + 0.7 * r[c, 6] - 0.6 * r[c, 5] - 0.5 * r[c, 7]
                    l_dist = 1.4 + 0.9 * r[c, 5] + 0.7 * r[c, 7] - 0.5 * r[c, 6] + (
                        0.6 * r[c, 1] - 0.25 * r[c, 0] if gene_has_are[g_i] else 0.1
                    )
                if gene_has_ipa[g_i]:
                    l_ipa = -0.3 - 1.0 * r[c, 3] - 0.4 * r[c, 7] + 0.5 * state_vec[c, 6]
                    logits_g = np.array([l_prox, l_ipa, l_dist], dtype=np.float64)
                else:
                    logits_g = np.array([l_prox, l_dist], dtype=np.float64)
                logits_g -= logits_g.max()
                probs_g = np.exp(logits_g) / np.exp(logits_g).sum()
                counts_g = rng.multinomial(int(rng.integers(45, 95)), probs_g).astype(np.float32)
                pas_counts[c, s_p:e_p] = counts_g

                p_dist = probs_g[-1]
                p_ipa = probs_g[1] if gene_has_ipa[g_i] else 0.0
                tx_drive = 2.1 + 1.2 * pt[c] + (1.2 if gene_short_lac[g_i] and is_lac else 0.3)
                are_decay = (-1.1 * r[c, 0] + 0.5 * r[c, 1]) * p_dist if gene_has_are[g_i] else 0.0
                ipa_pen = -0.9 * p_ipa
                log_mu = np.clip(tx_drive + are_decay + ipa_pen + rng.normal(0.0, 0.06), 0.2, 7.0)
                gene_counts[c, g_i] = float(np.expm1(log_mu))

            if include_tier_b_pal2017 and split_name != "test" and (c % 4 == 3):
                pas_reliable[c, np.array(pas_is_plus, dtype=bool)] = False

        g_mask_1d = train_gene_mask_1d if split_name == "train" else (test_gene_mask_1d if split_name == "test" else np.ones(n_genes, dtype=bool))
        gene_eval_mask = np.broadcast_to(g_mask_1d[None, :], (n_samp, n_genes)).copy()

        datasets[split_name] = FactorizedMammaryDataset(
            sample_ids=[f"ifibyne_{split_name}_{i:03d}" for i in range(n_samp)],
            state_vectors=torch.from_numpy(state_vec),
            regulator_dosage=torch.from_numpy(r),
            pas_counts=torch.from_numpy(pas_counts),
            pas_reliable_mask=torch.from_numpy(pas_reliable),
            gene_counts=torch.from_numpy(gene_counts),
            gene_log1p_cp10k=torch.from_numpy(np.log1p(gene_counts).astype(np.float32)),
            gene_eval_mask=torch.from_numpy(gene_eval_mask),
            gene_abundance_eval_mask=torch.from_numpy(gene_eval_mask.copy()),
            pas_to_gene_idx=torch.from_numpy(pas_to_gene),
            pas_relative_pos=torch.from_numpy(rel_pos),
            pas_rank_pos=torch.from_numpy(rank_pos),
            pas_site_class=torch.from_numpy(site_classes),
            total_umi_per_sample=torch.from_numpy(total_umi),
            scaffold_graph=data,
            metadata={
                "synthetic": True,
                "ifibyne": True,
                "split": split_name,
                "gene_symbols": gene_symbols,
                "heldout_test_genes": [s for s, sp in zip(gene_symbols, gene_holdout) if sp == "test"],
            },
        )

    return data, datasets


def _gene_index_map(scaffold: HeteroData) -> dict[str, int]:
    syms = list(getattr(scaffold["gene"], "gene_symbols", []))
    return {str(s): i for i, s in enumerate(syms)}


def _has_ipa_sites(batch: FactorizedMammaryBatch, gene_idx: int) -> bool:
    mask = batch.pas_to_gene_idx == gene_idx
    return bool((batch.pas_site_class[mask] == 1).any().item())


def _has_are_binding(scaffold: HeteroData, gene_idx: int, pas_to_gene_idx: torch.Tensor) -> bool:
    topo = extract_cis_region_topology(scaffold, pas_to_gene_idx=pas_to_gene_idx)
    zfp_idxs = {i for i, s in enumerate(topo.reg_symbols_upper) if s == "ZFP36"}
    if not zfp_idxs or topo.rr_to_reg_ei.numel() == 0:
        return False
    for reg_i, rr_i in zip(topo.rr_to_reg_ei[0].tolist(), topo.rr_to_reg_ei[1].tolist()):
        if reg_i in zfp_idxs and int(topo.rr_to_gene_idx[rr_i].item()) == gene_idx:
            return True
    return False


def _compute_all_pas_reliable(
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
def evaluate_gate1_directional_consistency(
    model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData,
    eval_batch: FactorizedMammaryBatch,
    *,
    gene_mask: torch.Tensor | None = None,
    min_effect_size: float = 1e-3,
) -> Gate1Result:
    """Gate 1: 100% biophysical directional sign consistency across the 6 canonical regulators."""
    model.eval()
    dev = eval_batch.state_vectors.device
    g_mask = gene_mask.to(dev) if gene_mask is not None else eval_batch.gene_eval_mask.to(dev)
    idx_g = eval_batch.pas_to_gene_idx.to(dev)
    n_genes = eval_batch.gene_counts.shape[1]
    pas_per_gene = torch.zeros((n_genes,), device=dev, dtype=torch.float32)
    pas_per_gene.index_add_(0, idx_g, torch.ones((eval_batch.pas_counts.shape[1],), device=dev, dtype=torch.float32))
    all_pas_rel = _compute_all_pas_reliable(
        eval_batch.pas_reliable_mask, idx_g, eval_batch.batch_size, n_genes, dev
    )
    raw_multi = g_mask & (pas_per_gene >= 2.0).unsqueeze(0)
    rel_multi = raw_multi & all_pas_rel
    multi_pas_mask = rel_multi if bool(rel_multi.any()) else raw_multi

    # Identify genes bound by Zfp36 vs IPA genes for mechanism-specific directional checks
    are_mask_1d = torch.tensor(
        [_has_are_binding(scaffold, g, eval_batch.pas_to_gene_idx) for g in range(n_genes)],
        device=dev,
        dtype=torch.bool,
    )
    ipa_mask_1d = torch.tensor(
        [_has_ipa_sites(eval_batch, g) for g in range(n_genes)],
        device=dev,
        dtype=torch.bool,
    )

    specs = {
        "ELAVL1": {"expected_expr": -1, "expected_si": -1, "expected_decay": +1, "expected_ipa": 0},
        "ZFP36": {"expected_expr": +1, "expected_si": +1, "expected_decay": -1, "expected_ipa": 0},
        "NUDT21": {"expected_expr": 0, "expected_si": -1, "expected_decay": 0, "expected_ipa": 0},
        "CSTF2": {"expected_expr": 0, "expected_si": +1, "expected_decay": 0, "expected_ipa": 0},
        "PABPN1": {"expected_expr": 0, "expected_si": -1, "expected_decay": 0, "expected_ipa": +1},
        "SNRNP70": {"expected_expr": -1, "expected_si": 0, "expected_decay": 0, "expected_ipa": +1},
    }

    per_reg: dict[str, dict[str, Any]] = {}
    n_passed = 0
    for reg_sym in GATE1_REGULATORS:
        out: PerturbationV02Output = model.perturb_regulators(
            eval_batch, {reg_sym: 0.0}, scaffold=scaffold, mode="multiplier"
        )
        sp = specs[reg_sym]
        checks: list[bool] = []

        # Expression & decay evaluated on ARE-bound targets for AUBPs, IPA genes for Snrnp70, else all eval genes
        if reg_sym in ("ZFP36", "ELAVL1"):
            expr_sel = g_mask & are_mask_1d.unsqueeze(0)
        elif reg_sym == "SNRNP70":
            expr_sel = g_mask & ipa_mask_1d.unsqueeze(0)
        else:
            expr_sel = g_mask
        if not bool(expr_sel.any()):
            expr_sel = g_mask

        d_expr = float(out.delta_log1p_mu[expr_sel].mean().item())
        d_decay = float(out.delta_decay_rate[expr_sel].mean().item())
        d_si = float(out.delta_apa_metrics["shortening_index"][multi_pas_mask].mean().item()) if bool(multi_pas_mask.any()) else 0.0
        ipa_sel = multi_pas_mask & ipa_mask_1d.unsqueeze(0)
        d_ipa = float(out.delta_apa_metrics["ipa_fraction"][ipa_sel].mean().item()) if bool(ipa_sel.any()) else 0.0

        if sp["expected_expr"] != 0:
            checks.append(_direction_agrees(d_expr, sp["expected_expr"], min_effect_size))
        if sp["expected_decay"] != 0:
            checks.append(_direction_agrees(d_decay, sp["expected_decay"], min_effect_size))
        if sp["expected_si"] != 0:
            checks.append(_direction_agrees(d_si, sp["expected_si"], min_effect_size))
        if sp["expected_ipa"] != 0:
            checks.append(_direction_agrees(d_ipa, sp["expected_ipa"], min_effect_size))

        reg_ok = bool(checks) and all(checks)
        n_passed += int(reg_ok)
        per_reg[reg_sym] = {
            "passed": reg_ok,
            "delta_log1p_mu": d_expr,
            "delta_decay_rate": d_decay,
            "delta_shortening_index": d_si,
            "delta_ipa_fraction": d_ipa,
            "expected": sp,
        }

    pct = 100.0 * float(n_passed) / float(len(GATE1_REGULATORS))
    return Gate1Result(
        passed=(n_passed == len(GATE1_REGULATORS)),
        consistency_pct=pct,
        n_passed=n_passed,
        n_total=len(GATE1_REGULATORS),
        per_regulator=per_reg,
    )


@torch.no_grad()
def evaluate_gate2_lactation_escape_bifurcation(
    model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData,
    lactation_batch: FactorizedMammaryBatch,
    involution_batch: FactorizedMammaryBatch,
    *,
    are_retaining_genes: Sequence[str] = GATE2_ARE_RETAINING,
    proximal_shortened_genes: Sequence[str] = GATE2_PROXIMAL_SHORTENED,
    min_effect_size: float = 1e-3,
) -> Gate2Result:
    """Gate 2: Quantitative KD_Zfp36 Lactation Escape Bifurcation on held-out IFIBYNE genes."""
    model.eval()
    gmap = _gene_index_map(scaffold)

    out_lac = model.perturb_regulators(lactation_batch, {"ZFP36": 0.0}, scaffold=scaffold, mode="multiplier")
    out_inv = model.perturb_regulators(involution_batch, {"ZFP36": 0.0}, scaffold=scaffold, mode="multiplier")

    lac_are: dict[str, float] = {}
    lac_short: dict[str, float] = {}
    inv_are: dict[str, float] = {}
    inv_short: dict[str, float] = {}
    are_decays: list[float] = []
    short_decays: list[float] = []

    for sym in are_retaining_genes:
        if sym in gmap:
            gi = gmap[sym]
            lac_are[sym] = float(out_lac.delta_log1p_mu[:, gi].mean().item())
            inv_are[sym] = float(out_inv.delta_log1p_mu[:, gi].mean().item())
            are_decays.append(float(out_lac.delta_decay_rate[:, gi].mean().item()))

    for sym in proximal_shortened_genes:
        if sym in gmap:
            gi = gmap[sym]
            lac_short[sym] = float(out_lac.delta_log1p_mu[:, gi].mean().item())
            inv_short[sym] = float(out_inv.delta_log1p_mu[:, gi].mean().item())
            short_decays.append(float(out_lac.delta_decay_rate[:, gi].mean().item()))

    mean_lac_are = float(np.mean(list(lac_are.values()))) if lac_are else 0.0
    mean_lac_short = float(np.mean(list(lac_short.values()))) if lac_short else 0.0
    mean_inv_are = float(np.mean(list(inv_are.values()))) if inv_are else 0.0
    gap = mean_lac_are - mean_lac_short
    ratio = mean_lac_are / max(abs(mean_inv_are), 1e-6) if mean_inv_are >= 0 else 0.0
    mean_are_decay = float(np.mean(are_decays)) if are_decays else 0.0
    mean_short_decay = float(np.mean(short_decays)) if short_decays else 0.0

    passed = (
        bool(lac_are)
        and bool(lac_short)
        and mean_lac_are > min_effect_size
        and gap > min_effect_size
        and mean_lac_are > mean_inv_are + min_effect_size
        and mean_are_decay < -min_effect_size
    )
    return Gate2Result(
        passed=passed,
        lactation_are_rescue=mean_lac_are,
        lactation_shortened_rescue=mean_lac_short,
        involution_are_rescue=mean_inv_are,
        lactation_bifurcation_gap=gap,
        lactation_vs_involution_ratio=ratio,
        are_decay_rate_delta=mean_are_decay,
        shortened_decay_rate_delta=mean_short_decay,
        per_gene_lactation_rescue={**lac_are, **lac_short},
        per_gene_involution_rescue={**inv_are, **inv_short},
    )


@torch.no_grad()
def evaluate_gate3_ipa_cpa_and_runx1(
    model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData,
    eval_batch: FactorizedMammaryBatch,
    *,
    multi_ipa_genes: Sequence[str] = GATE3_MULTI_IPA_LANDMARKS,
    housekeeping_genes: Sequence[str] = GATE3_HOUSEKEEPING_CONTROLS,
    min_effect_size: float = 1e-3,
) -> Gate3Result:
    """Gate 3: Selective IPA surge (Snrnp70 & Pabpn1), core CPA contrast, and Runx1 switching."""
    model.eval()
    gmap = _gene_index_map(scaffold)

    out_snr = model.perturb_regulators(eval_batch, {"SNRNP70": 0.0}, scaffold=scaffold, mode="multiplier")
    out_pab = model.perturb_regulators(eval_batch, {"PABPN1": 0.0}, scaffold=scaffold, mode="multiplier")
    out_nud = model.perturb_regulators(eval_batch, {"NUDT21": 0.0}, scaffold=scaffold, mode="multiplier")
    out_cst = model.perturb_regulators(eval_batch, {"CSTF2": 0.0}, scaffold=scaffold, mode="multiplier")

    ipa_landmarks_present = [
        s for s in multi_ipa_genes if s in gmap and _has_ipa_sites(eval_batch, gmap[s])
    ]
    hk_present = [
        s for s in housekeeping_genes if s in gmap and not _has_ipa_sites(eval_batch, gmap[s])
    ]
    if not hk_present:
        # Fallback to any non-IPA gene in scaffold
        hk_present = [
            s for s, gi in gmap.items() if not _has_ipa_sites(eval_batch, gi)
        ][:4]

    per_gene_ipa: dict[str, dict[str, float]] = {}
    snr_ipa_vals: list[float] = []
    pab_ipa_vals: list[float] = []
    for s in ipa_landmarks_present:
        gi = gmap[s]
        vs = float(out_snr.delta_apa_metrics["ipa_fraction"][:, gi].mean().item())
        vp = float(out_pab.delta_apa_metrics["ipa_fraction"][:, gi].mean().item())
        snr_ipa_vals.append(vs)
        pab_ipa_vals.append(vp)
        per_gene_ipa[s] = {"KD_Snrnp70": vs, "KD_Pabpn1": vp}

    snr_hk_vals: list[float] = []
    pab_hk_vals: list[float] = []
    for s in hk_present:
        gi = gmap[s]
        vs = float(out_snr.delta_apa_metrics["ipa_fraction"][:, gi].mean().item())
        vp = float(out_pab.delta_apa_metrics["ipa_fraction"][:, gi].mean().item())
        snr_hk_vals.append(vs)
        pab_hk_vals.append(vp)
        per_gene_ipa[s] = {"KD_Snrnp70": vs, "KD_Pabpn1": vp}

    snr_multi = float(np.mean(snr_ipa_vals)) if snr_ipa_vals else 0.0
    snr_hk = float(np.mean(snr_hk_vals)) if snr_hk_vals else 0.0
    pab_multi = float(np.mean(pab_ipa_vals)) if pab_ipa_vals else 0.0
    pab_hk = float(np.mean(pab_hk_vals)) if pab_hk_vals else 0.0

    # Core CPA contrast across completely reliable multi-PAS genes
    dev = eval_batch.state_vectors.device
    idx_g = eval_batch.pas_to_gene_idx.to(dev)
    n_genes = eval_batch.gene_counts.shape[1]
    pas_per_gene = torch.zeros((n_genes,), device=dev, dtype=torch.float32)
    pas_per_gene.index_add_(0, idx_g, torch.ones((eval_batch.pas_counts.shape[1],), device=dev, dtype=torch.float32))
    all_pas_rel = _compute_all_pas_reliable(
        eval_batch.pas_reliable_mask, idx_g, eval_batch.batch_size, n_genes, dev
    )
    mp_eval = eval_batch.gene_eval_mask.to(dev) & all_pas_rel & (pas_per_gene >= 2.0).unsqueeze(0)
    if not bool(mp_eval.any()):
        mp_eval = (pas_per_gene >= 2.0).unsqueeze(0).expand(eval_batch.batch_size, -1)

    nud_si = float(out_nud.delta_apa_metrics["shortening_index"][mp_eval].mean().item())
    cst_si = float(out_cst.delta_apa_metrics["shortening_index"][mp_eval].mean().item())
    cpa_contrast = cst_si - nud_si

    # Runx1 bidirectional switching
    if "Runx1" in gmap:
        ri = gmap["Runx1"]
        r_nud = float(out_nud.delta_apa_metrics["shortening_index"][:, ri].mean().item())
        r_cst = float(out_cst.delta_apa_metrics["shortening_index"][:, ri].mean().item())
        r_snr = float(out_snr.delta_apa_metrics["ipa_fraction"][:, ri].mean().item())
    else:
        r_nud = r_cst = r_snr = 0.0

    passed = (
        bool(ipa_landmarks_present)
        and snr_multi > snr_hk + min_effect_size
        and pab_multi > pab_hk + min_effect_size
        and abs(snr_hk) < 1e-4
        and abs(pab_hk) < 1e-4
        and nud_si < -min_effect_size
        and cst_si > min_effect_size
        and cpa_contrast > 2.0 * min_effect_size
        and r_nud < -min_effect_size
        and r_cst > min_effect_size
        and r_snr > min_effect_size
    )
    return Gate3Result(
        passed=passed,
        snrnp70_multi_ipa_delta=snr_multi,
        snrnp70_non_ipa_delta=snr_hk,
        pabpn1_multi_ipa_delta=pab_multi,
        pabpn1_non_ipa_delta=pab_hk,
        nudt21_delta_si=nud_si,
        cstf2_delta_si=cst_si,
        cpa_contrast_delta_si=cpa_contrast,
        runx1_nudt21_delta_si=r_nud,
        runx1_cstf2_delta_si=r_cst,
        runx1_snrnp70_delta_ipa=r_snr,
        per_gene_ipa_deltas=per_gene_ipa,
    )


def run_ifibyne_validation_suite(
    scaffold: HeteroData,
    eval_dataset: FactorizedMammaryDataset,
    *,
    model: UTRNNetV02PerturbationModel | None = None,
    checkpoint_path: Path | str | None = None,
    lactation_epoch_idx: int = 6,
    involution_epoch_idx: int = 7,
    min_effect_size: float = 1e-3,
    output_dir: Path | str | None = None,
    device: str = "cpu",
) -> IFIBYNEValidationReport:
    """Run Gates 1, 2, and 3 on a trained `UTRNNetV02PerturbationModel` or saved checkpoint."""
    if model is None:
        if checkpoint_path is None:
            raise ValueError("Either a trained `model` or `checkpoint_path` must be supplied.")
        model = load_perturbation_checkpoint(checkpoint_path, scaffold_graph=scaffold, device=device)
    else:
        model = model.to(device)
        model.eval()

    dev = next(model.parameters()).device
    scaffold_dev = scaffold.to(dev)
    full_batch = eval_dataset.as_batch().to(dev)

    # Split lactation vs involution samples via epoch one-hot (slice 8..16)
    epoch_ids = torch.argmax(full_batch.state_vectors[:, 8:16], dim=-1)
    lac_idx = torch.where(epoch_ids == int(lactation_epoch_idx))[0].cpu().tolist()
    inv_idx = torch.where(epoch_ids == int(involution_epoch_idx))[0].cpu().tolist()
    if not lac_idx:
        # Fallback to top alveolar lactation score (col 5)
        lac_idx = torch.topk(full_batch.state_vectors[:, 5], k=max(1, full_batch.batch_size // 4)).indices.cpu().tolist()
    if not inv_idx:
        inv_idx = torch.topk(full_batch.state_vectors[:, 6], k=max(1, full_batch.batch_size // 4)).indices.cpu().tolist()

    lac_batch = eval_dataset.as_batch(lac_idx).to(dev)
    inv_batch = eval_dataset.as_batch(inv_idx).to(dev)

    gate1 = evaluate_gate1_directional_consistency(
        model, scaffold_dev, full_batch, min_effect_size=min_effect_size
    )
    gate2 = evaluate_gate2_lactation_escape_bifurcation(
        model, scaffold_dev, lac_batch, inv_batch, min_effect_size=min_effect_size
    )
    gate3 = evaluate_gate3_ipa_cpa_and_runx1(
        model, scaffold_dev, full_batch, min_effect_size=min_effect_size
    )

    heldout = tuple(eval_dataset.metadata.get("heldout_test_genes", ()))
    report = IFIBYNEValidationReport(
        gate1=gate1,
        gate2=gate2,
        gate3=gate3,
        all_gates_passed=(gate1.passed and gate2.passed and gate3.passed),
        checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
        anti_leakage_heldout_genes=heldout,
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "ifibyne_validation_summary.json").write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    return report


__all__ = [
    "GATE1_REGULATORS",
    "GATE2_ARE_RETAINING",
    "GATE2_PROXIMAL_SHORTENED",
    "GATE3_HOUSEKEEPING_CONTROLS",
    "GATE3_MULTI_IPA_LANDMARKS",
    "Gate1Result",
    "Gate2Result",
    "Gate3Result",
    "IFIBYNEValidationReport",
    "build_synthetic_ifibyne_cohort",
    "evaluate_gate1_directional_consistency",
    "evaluate_gate2_lactation_escape_bifurcation",
    "evaluate_gate3_ipa_cpa_and_runx1",
    "run_ifibyne_validation_suite",
]
