"""Pre-assembled HeteroData Graph Builder for RBP, CPA, and Splicing/IPA Priors.

Builds standardized PyG `HeteroData` graphs embodying:
1. Universal biochemical binding and intrinsic directional vectors for AUBPs, CPA factors, and Splicing regulators.
2. Canonical 3'UTR architectures (proximal vs distal PAS, ARE clusters, CFIm UGUA, CstF U-rich tracts).
3. Intronic Polyadenylation (IPA) architecture with U1 snRNP telescripting and U2AF65 splicing coupling.
4. Full conformance to the `cell-regulatory-state/v0.1` schema.
"""
from __future__ import annotations

from typing import Iterable, Sequence
import numpy as np
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    AMBIGUITY_STATUS_TO_CODE,
    CANONICAL_EDGE_TYPES,
    EDGE_FEATURE_SCHEMAS,
    EVIDENCE_TIER_FACTORS,
    EVIDENCE_TIER_TO_ID,
    NODE_FEATURE_SCHEMAS,
    NODE_TYPES,
    SCHEMA_VERSION,
    SPAN_STATUS_TO_CODE,
    validate_cell_regulatory_state,
)
from utrnnet.priors.catalog import (
    EvidenceCaptureTier,
    RBP_PRIOR_REGISTRY,
    RBPFunctionalClass,
    RBPPriorRecord,
    get_rbp_prior,
)

DEFAULT_PRIOR_GENES: tuple[dict[str, Any], ...] = (
    {
        "symbol": "SAT1",
        "ensembl_id": "ENSG00000130066",
        "has_ipa": True,
        "n_pas": 3,
        "are_enriched": True,
        "description": "Spermidine/spermine N1-acetyltransferase 1, model target of ELAVL1 stabilization and IPA regulation",
    },
    {
        "symbol": "CORO1B",
        "ensembl_id": "ENSG00000102794",
        "has_ipa": True,
        "n_pas": 2,
        "are_enriched": True,
        "description": "Coronin 1B, leukocyte migration actin regulator with pronounced alternative polyadenylation",
    },
    {
        "symbol": "TNF",
        "ensembl_id": "ENSG00000232810",
        "has_ipa": False,
        "n_pas": 2,
        "are_enriched": True,
        "description": "Tumor necrosis factor, archetypal target of ZFP36/TTP rapid decay and ELAVL1 stabilization",
    },
    {
        "symbol": "IL6",
        "ensembl_id": "ENSG00000136244",
        "has_ipa": False,
        "n_pas": 2,
        "are_enriched": True,
        "description": "Interleukin 6, inflammatory cytokine regulated by AREs and CPA factors",
    },
    {
        "symbol": "ACTB",
        "ensembl_id": "ENSG00000075624",
        "has_ipa": False,
        "n_pas": 2,
        "are_enriched": False,
        "description": "Beta-actin, constitutive housekeeping gene with stable distal polyadenylation",
    },
    {
        "symbol": "Itgb1",
        "ensembl_id": "ENSMUSG00000025809",
        "has_ipa": True,
        "n_pas": 3,
        "are_enriched": True,
        "description": "Integrin beta-1, key mechanotransduction gene with documented SCAPTURE DeepPASS intronic IPA",
    },
)


def build_preassembled_regulatory_prior_graph(
    target_genes: Sequence[dict[str, Any]] | None = None,
    rbp_symbols: Sequence[str] | None = None,
    *,
    include_ipa: bool = True,
    seed: int = 42,
) -> HeteroData:
    """Build a pre-assembled, schema-compliant `HeteroData` prior graph.

    Args:
        target_genes: List of gene spec dicts with keys ('symbol', 'ensembl_id', 'has_ipa', 'n_pas').
                      Defaults to canonical benchmark genes.
        rbp_symbols: Specific list of RBP symbols to include; defaults to all registered in `RBP_PRIOR_REGISTRY`.
        include_ipa: Whether to include intronic polyadenylation (IPA) sites and telescripting edges.
        seed: Random seed for deterministic reproducibility.

    Returns:
        A validated `HeteroData` graph embodying the biophysical priors and capture connections.
    """
    rng = np.random.default_rng(seed)
    genes = list(target_genes) if target_genes is not None else list(DEFAULT_PRIOR_GENES)
    rbp_list = list(rbp_symbols) if rbp_symbols is not None else list(RBP_PRIOR_REGISTRY.keys())

    data = HeteroData()
    data.schema_version = SCHEMA_VERSION
    data.is_preassembled_prior = True
    data.is_temporal_observation = False

    # -------------------------------------------------------------
    # 1. Regulators
    # -------------------------------------------------------------
    n_regs = len(rbp_list)
    reg_x = np.zeros((n_regs, len(NODE_FEATURE_SCHEMAS["regulator"])), dtype=np.float32)
    reg_missing = np.zeros((n_regs, len(NODE_FEATURE_SCHEMAS["regulator"])), dtype=bool)

    intrinsic_vectors: list[list[float]] = []
    reg_symbols: list[str] = []
    reg_classes: list[str] = []
    reg_node_ids: list[str] = []

    for i, sym in enumerate(rbp_list):
        rec = get_rbp_prior(sym)
        reg_symbols.append(sym)
        reg_classes.append(rec.functional_class.value)
        reg_node_ids.append(f"regulator:{sym}")
        intrinsic_vectors.append(rec.intrinsic_vector.to_list())

        # Features: (log1p_mean_umi_per_cell, abundance_factor, is_rbp, is_mirna, max_evidence_factor, cis_dosage_tot, cis_dosage_autr)
        reg_x[i, 0] = 0.0  # unobserved basal expression in prior graph
        reg_missing[i, 0] = True  # marked missing until consolidated with cohort data
        reg_x[i, 1] = 1.0  # canonical unit abundance prior
        reg_missing[i, 1] = False
        reg_x[i, 2] = 1.0  # is_rbp
        reg_missing[i, 2] = False
        reg_x[i, 3] = 0.0  # is_mirna
        reg_missing[i, 3] = False
        # Highest capture evidence factor
        top_tier = rec.capture_evidence[0].evidence_tier if rec.capture_evidence else EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT
        reg_x[i, 4] = 1.0 if top_tier == EvidenceCaptureTier.DIRECT_CAPTURE_GOLD else 0.75
        reg_missing[i, 4] = False
        reg_x[i, 5] = 1.0  # fractional cis dosage total
        reg_missing[i, 5] = False
        reg_x[i, 6] = 1.0  # fractional cis dosage aUTR
        reg_missing[i, 6] = False

    data["regulator"].x = torch.from_numpy(reg_x)
    data["regulator"].x_missing_mask = torch.from_numpy(reg_missing)
    data["regulator"].feature_names = list(NODE_FEATURE_SCHEMAS["regulator"])
    data["regulator"].node_ids = reg_node_ids
    data["regulator"].regulator_symbols = reg_symbols
    data["regulator"].functional_classes = reg_classes
    data["regulator"].intrinsic_vector = torch.tensor(intrinsic_vectors, dtype=torch.float32)

    # -------------------------------------------------------------
    # 2. CPA Factors (subset of regulators acting directly in CPA complex)
    # -------------------------------------------------------------
    cpa_symbols = [
        sym for sym in rbp_list
        if RBP_PRIOR_REGISTRY[sym].functional_class.value.startswith("CPA_")
    ]
    n_cpa = len(cpa_symbols)
    cpa_x = np.zeros((n_cpa, len(NODE_FEATURE_SCHEMAS["cpa_factor"])), dtype=np.float32)
    cpa_missing = np.zeros((n_cpa, len(NODE_FEATURE_SCHEMAS["cpa_factor"])), dtype=bool)
    cpa_node_ids = [f"cpa:{sym}" for sym in cpa_symbols]

    for j in range(n_cpa):
        cpa_x[j, 0] = 0.0
        cpa_missing[j, 0] = True  # unobserved until cohort consolidation
        cpa_x[j, 1] = 1.0  # canonical high prevalence in transcription factories
        cpa_missing[j, 1] = False

    data["cpa_factor"].x = torch.from_numpy(cpa_x)
    data["cpa_factor"].x_missing_mask = torch.from_numpy(cpa_missing)
    data["cpa_factor"].feature_names = list(NODE_FEATURE_SCHEMAS["cpa_factor"])
    data["cpa_factor"].node_ids = cpa_node_ids
    data["cpa_factor"].cpa_symbols = cpa_symbols

    # -------------------------------------------------------------
    # 3. Genes
    # -------------------------------------------------------------
    n_genes = len(genes)
    gene_x = np.zeros((n_genes, len(NODE_FEATURE_SCHEMAS["gene"])), dtype=np.float32)
    gene_missing = np.zeros((n_genes, len(NODE_FEATURE_SCHEMAS["gene"])), dtype=bool)
    gene_node_ids: list[str] = []
    gene_symbols: list[str] = []

    for g_idx, g_spec in enumerate(genes):
        sym = g_spec["symbol"]
        gene_symbols.append(sym)
        gene_node_ids.append(f"gene:{sym}")
        # Features: (log1p_mean_gene_umi, n_pas_sites, n_utr_isoforms, shortening_index, magnetization_genomic, apa_entropy)
        gene_x[g_idx, 0] = 0.0
        gene_missing[g_idx, 0] = True  # unobserved expression in prior graph
        n_pas = int(g_spec.get("n_pas", 2))
        gene_x[g_idx, 1] = float(n_pas)
        gene_missing[g_idx, 1] = False
        gene_x[g_idx, 2] = float(n_pas)
        gene_missing[g_idx, 2] = False
        gene_x[g_idx, 3] = 0.5  # balanced default Shortening Index
        gene_missing[g_idx, 3] = True
        gene_x[g_idx, 4] = 0.0  # neutral genomic magnetization
        gene_missing[g_idx, 4] = True
        gene_x[g_idx, 5] = float(np.log(n_pas)) if n_pas > 1 else 0.0
        gene_missing[g_idx, 5] = True

    data["gene"].x = torch.from_numpy(gene_x)
    data["gene"].x_missing_mask = torch.from_numpy(gene_missing)
    data["gene"].feature_names = list(NODE_FEATURE_SCHEMAS["gene"])
    data["gene"].node_ids = gene_node_ids
    data["gene"].gene_symbols = gene_symbols

    # -------------------------------------------------------------
    # 4. Populations (Reference prior baseline population)
    # -------------------------------------------------------------
    n_pops = 1
    pop_x = np.zeros((n_pops, len(NODE_FEATURE_SCHEMAS["population"])), dtype=np.float32)
    pop_missing = np.ones((n_pops, len(NODE_FEATURE_SCHEMAS["population"])), dtype=bool)
    # Features: (log1p_n_cells, meets_min_cells, mean_shortening_index, mean_magnetization_genomic, mean_apa_entropy)
    pop_x[0, 0] = float(np.log1p(1000.0))
    pop_x[0, 1] = 1.0
    pop_x[0, 2] = 0.5
    pop_x[0, 3] = 0.0
    pop_x[0, 4] = 0.69
    data["population"].x = torch.from_numpy(pop_x)
    data["population"].x_missing_mask = torch.from_numpy(pop_missing)
    data["population"].feature_names = list(NODE_FEATURE_SCHEMAS["population"])
    data["population"].node_ids = ["population:universal_reference"]

    # -------------------------------------------------------------
    # 5. PAS, UTR Isoforms, and Regulatory Regions
    # -------------------------------------------------------------
    pas_rows: list[list[float]] = []
    pas_missing_rows: list[list[bool]] = []
    pas_node_ids: list[str] = []
    pas_site_classes: list[int] = []
    pas_region_types: list[str] = []

    iso_rows: list[list[float]] = []
    iso_missing_rows: list[list[bool]] = []
    iso_node_ids: list[str] = []

    reg_region_rows: list[list[float]] = []
    reg_region_missing_rows: list[list[bool]] = []
    reg_region_node_ids: list[str] = []

    # Edge collectors
    edge_dict: dict[tuple[str, str, str], list[tuple[int, int]]] = {
        etype: [] for etype in CANONICAL_EDGE_TYPES
    }
    edge_attr_dict: dict[tuple[str, str, str], list[list[float]]] = {
        etype: [] for etype in CANONICAL_EDGE_TYPES
    }
    edge_missing_dict: dict[tuple[str, str, str], list[list[bool]]] = {
        etype: [] for etype in CANONICAL_EDGE_TYPES
    }
    edge_tier_dict: dict[tuple[str, str, str], list[int]] = {
        etype: [] for etype in CANONICAL_EDGE_TYPES
    }

    pas_global_idx = 0
    iso_global_idx = 0
    region_global_idx = 0

    for g_idx, g_spec in enumerate(genes):
        sym = g_spec["symbol"]
        n_pas = int(g_spec.get("n_pas", 2))
        has_ipa_site = bool(g_spec.get("has_ipa", False)) and include_ipa

        # Construct PAS sites: proximal (1), distal (n_pas), plus optional intronic IPA site
        site_types = ["exonic_proximal"]
        if n_pas > 2:
            site_types.extend([f"exonic_internal_{k}" for k in range(2, n_pas)])
        site_types.append("exonic_distal")
        if has_ipa_site:
            site_types.append("intronic_ipa")

        gene_pas_indices: list[int] = []
        gene_bound_reg_indices: set[int] = set()

        for p_local_idx, stype in enumerate(site_types):
            curr_pas_idx = pas_global_idx
            pas_global_idx += 1
            gene_pas_indices.append(curr_pas_idx)

            is_intronic = (stype == "intronic_ipa")
            rel_coord = 0.15 if is_intronic else (p_local_idx / max(1, len(site_types) - 1))
            pas_prop = 1.0 / len(site_types)
            pas_region_types.append("intronic" if is_intronic else "exonic")

            # PAS features: (relative_coord_norm, strand_sign, pas_proportion, log1p_pas_umi, usage_ci_width)
            pas_rows.append([rel_coord, 1.0, pas_prop, 0.0, 0.10])
            pas_missing_rows.append([False, False, True, True, False])
            p_node_id = f"pas:{sym}:{stype}"
            pas_node_ids.append(p_node_id)
            pas_site_classes.append(
                2 if is_intronic else 0 if "proximal" in stype else 1 if "distal" in stype else 3
            )

            # Edge: gene -> has_pas -> pas & rev
            edge_dict[("gene", "has_pas", "pas")].append((g_idx, curr_pas_idx))
            edge_attr_dict[("gene", "has_pas", "pas")].append([1.0, 1.0])
            edge_missing_dict[("gene", "has_pas", "pas")].append([False, False])
            edge_tier_dict[("gene", "has_pas", "pas")].append(EVIDENCE_TIER_TO_ID["annotation_model"])

            edge_dict[("pas", "rev_has_pas", "gene")].append((curr_pas_idx, g_idx))
            edge_attr_dict[("pas", "rev_has_pas", "gene")].append([1.0, 1.0])
            edge_missing_dict[("pas", "rev_has_pas", "gene")].append([False, False])
            edge_tier_dict[("pas", "rev_has_pas", "gene")].append(EVIDENCE_TIER_TO_ID["annotation_model"])

            # UTR isoform defined by this PAS
            curr_iso_idx = iso_global_idx
            iso_global_idx += 1
            iso_node_ids.append(f"isoform:{sym}:{stype}")
            seq_len = 450.0 if is_intronic else (600.0 + rel_coord * 1800.0)
            # Isoform features: (log1p_sequence_length, model_weight, pas_proportion, is_unique_model, is_model_dependent, is_unresolved, is_suspicious)
            iso_rows.append([float(np.log1p(seq_len)), 1.0, pas_prop, 1.0, 0.0, 0.0, 0.0])
            iso_missing_rows.append([False, False, True, False, False, False, False])

            # Edge: pas -> defines_isoform -> utr_isoform & rev
            edge_dict[("pas", "defines_isoform", "utr_isoform")].append((curr_pas_idx, curr_iso_idx))
            edge_attr_dict[("pas", "defines_isoform", "utr_isoform")].append([1.0, 0.0, 0.0, 1.0])
            edge_missing_dict[("pas", "defines_isoform", "utr_isoform")].append([False, False, False, False])
            edge_tier_dict[("pas", "defines_isoform", "utr_isoform")].append(EVIDENCE_TIER_TO_ID["annotation_model"])

            edge_dict[("utr_isoform", "rev_defines_isoform", "pas")].append((curr_iso_idx, curr_pas_idx))
            edge_attr_dict[("utr_isoform", "rev_defines_isoform", "pas")].append([1.0, 0.0, 0.0, 1.0])
            edge_missing_dict[("utr_isoform", "rev_defines_isoform", "pas")].append([False, False, False, False])
            edge_tier_dict[("utr_isoform", "rev_defines_isoform", "pas")].append(EVIDENCE_TIER_TO_ID["annotation_model"])

            # Population uses isoform
            edge_dict[("population", "uses_isoform", "utr_isoform")].append((0, curr_iso_idx))
            edge_attr_dict[("population", "uses_isoform", "utr_isoform")].append([pas_prop, 0.0, 0.10, 1.0])
            edge_missing_dict[("population", "uses_isoform", "utr_isoform")].append([True, True, False, False])
            edge_tier_dict[("population", "uses_isoform", "utr_isoform")].append(EVIDENCE_TIER_TO_ID["prior_only"])

            edge_dict[("utr_isoform", "rev_uses_isoform", "population")].append((curr_iso_idx, 0))
            edge_attr_dict[("utr_isoform", "rev_uses_isoform", "population")].append([pas_prop, 0.0, 0.10, 1.0])
            edge_missing_dict[("utr_isoform", "rev_uses_isoform", "population")].append([True, True, False, False])
            edge_tier_dict[("utr_isoform", "rev_uses_isoform", "population")].append(EVIDENCE_TIER_TO_ID["prior_only"])

            # Create specific regulatory regions
            # A) For distal 3'UTR: contains ARE region and CFIm UGUA region
            # B) For proximal 3'UTR: contains CstF U-rich region
            # C) For intronic IPA: contains U1 telescripting 5'SS and U2AF 3'SS polypyrimidine region
            if is_intronic:
                target_regulators = [
                    (sym_r, "Splicing_telescripting", 0.95)
                    for sym_r in ["SNRNP70", "SNRPA", "TARDBP"]
                    if sym_r in rbp_list
                ] + [
                    (sym_r, "Splicing_3SS", 0.88)
                    for sym_r in ["U2AF2", "PTBP1", "SRSF1", "SRSF2"]
                    if sym_r in rbp_list
                ]
            elif "distal" in stype:
                target_regulators = [
                    (sym_r, "AUBP_stabilizing", 0.95)
                    for sym_r in ["ELAVL1", "ELAVL2"]
                    if sym_r in rbp_list and g_spec.get("are_enriched", True)
                ] + [
                    (sym_r, "AUBP_destabilizing", 0.95)
                    for sym_r in ["ZFP36", "ZFP36L1", "KHSRP", "HNRNPD", "CNOT4"]
                    if sym_r in rbp_list and g_spec.get("are_enriched", True)
                ] + [
                    (sym_r, "CPA_CFIm", 0.90)
                    for sym_r in ["NUDT21", "CPSF6"]
                    if sym_r in rbp_list
                ] + [
                    (sym_r, "CPA_PABPN", 0.85)
                    for sym_r in ["PABPN1"]
                    if sym_r in rbp_list
                ]
            else:
                target_regulators = [
                    (sym_r, "CPA_CstF", 0.90)
                    for sym_r in ["CSTF2"]
                    if sym_r in rbp_list
                ]

            for reg_sym, rclass, ev_factor in target_regulators:
                curr_reg_region_idx = region_global_idx
                region_global_idx += 1
                reg_region_node_ids.append(f"region:{sym}:{stype}:{reg_sym}")

                # Regulatory region features: (relative_region_pos, region_length_bp, accessibility, survival_prob, is_autr, evidence_factor)
                is_autr = 1.0 if ("distal" in stype) else 0.0
                reg_region_rows.append([rel_coord, 120.0, 0.85, 1.0, is_autr, ev_factor])
                reg_region_missing_rows.append([False, False, False, False, False, False])

                # Edge: isoform -> contains_site -> regulatory_region & rev
                edge_dict[("utr_isoform", "contains_site", "regulatory_region")].append((curr_iso_idx, curr_reg_region_idx))
                edge_attr_dict[("utr_isoform", "contains_site", "regulatory_region")].append([1.0, ev_factor])
                edge_missing_dict[("utr_isoform", "contains_site", "regulatory_region")].append([False, False])
                edge_tier_dict[("utr_isoform", "contains_site", "regulatory_region")].append(EVIDENCE_TIER_TO_ID["experimental_other_context"])

                edge_dict[("regulatory_region", "rev_contains_site", "utr_isoform")].append((curr_reg_region_idx, curr_iso_idx))
                edge_attr_dict[("regulatory_region", "rev_contains_site", "utr_isoform")].append([1.0, ev_factor])
                edge_missing_dict[("regulatory_region", "rev_contains_site", "utr_isoform")].append([False, False])
                edge_tier_dict[("regulatory_region", "rev_contains_site", "utr_isoform")].append(EVIDENCE_TIER_TO_ID["experimental_other_context"])

                # Edge: regulatory_region -> candidate_binding -> regulator & rev
                reg_idx = rbp_list.index(reg_sym)
                gene_bound_reg_indices.add(reg_idx)
                # inferred_candidate edge schema: (sequence_or_cis_prior, accessibility, evidence_factor, interaction_score, is_complete_prediction)
                # Binding evidence and intrinsic mechanism are represented separately; interaction_score is missing -> is_complete_prediction=0.0.
                cand_attr = [1.0, 0.85, EVIDENCE_TIER_FACTORS["motif_heuristic"], 0.0, 0.0]

                edge_dict[("regulatory_region", "candidate_binding", "regulator")].append((curr_reg_region_idx, reg_idx))
                edge_attr_dict[("regulatory_region", "candidate_binding", "regulator")].append(cand_attr)
                edge_missing_dict[("regulatory_region", "candidate_binding", "regulator")].append([False, False, False, True, False])
                edge_tier_dict[("regulatory_region", "candidate_binding", "regulator")].append(EVIDENCE_TIER_TO_ID["motif_heuristic"])

                edge_dict[("regulator", "rev_candidate_binding", "regulatory_region")].append((reg_idx, curr_reg_region_idx))
                edge_attr_dict[("regulator", "rev_candidate_binding", "regulatory_region")].append(cand_attr)
                edge_missing_dict[("regulator", "rev_candidate_binding", "regulatory_region")].append([False, False, False, True, False])
                edge_tier_dict[("regulator", "rev_candidate_binding", "regulatory_region")].append(EVIDENCE_TIER_TO_ID["motif_heuristic"])

        # Gene-level edges
        # Population expresses gene & rev
        edge_dict[("population", "expresses_gene", "gene")].append((0, g_idx))
        edge_attr_dict[("population", "expresses_gene", "gene")].append([1.0, 0.0, 0.10, 1.0])
        edge_missing_dict[("population", "expresses_gene", "gene")].append([True, True, False, False])
        edge_tier_dict[("population", "expresses_gene", "gene")].append(EVIDENCE_TIER_TO_ID["prior_only"])

        edge_dict[("gene", "rev_expresses_gene", "population")].append((g_idx, 0))
        edge_attr_dict[("gene", "rev_expresses_gene", "population")].append([1.0, 0.0, 0.10, 1.0])
        edge_missing_dict[("gene", "rev_expresses_gene", "population")].append([True, True, False, False])
        edge_tier_dict[("gene", "rev_expresses_gene", "population")].append(EVIDENCE_TIER_TO_ID["prior_only"])

        # CPA factor modulates APA
        for c_idx, csym in enumerate(cpa_symbols):
            edge_dict[("cpa_factor", "modulates_apa", "gene")].append((c_idx, g_idx))
            edge_attr_dict[("cpa_factor", "modulates_apa", "gene")].append([1.0, 1.0, 0.85, 0.5, 1.0])
            edge_missing_dict[("cpa_factor", "modulates_apa", "gene")].append([False, False, False, False, False])
            edge_tier_dict[("cpa_factor", "modulates_apa", "gene")].append(EVIDENCE_TIER_TO_ID["curated_literature_and_correlation"])

            edge_dict[("gene", "rev_modulates_apa", "cpa_factor")].append((g_idx, c_idx))
            edge_attr_dict[("gene", "rev_modulates_apa", "cpa_factor")].append([1.0, 1.0, 0.85, 0.5, 1.0])
            edge_missing_dict[("gene", "rev_modulates_apa", "cpa_factor")].append([False, False, False, False, False])
            edge_tier_dict[("gene", "rev_modulates_apa", "cpa_factor")].append(EVIDENCE_TIER_TO_ID["curated_literature_and_correlation"])

        # Regulator candidate regulation of gene (preserves motif_heuristic provenance from candidate_binding)
        cand_reg_attr = [1.0, 0.85, EVIDENCE_TIER_FACTORS["motif_heuristic"], 0.0, 0.0]
        cand_reg_missing = [False, False, False, True, False]
        cand_reg_tier = EVIDENCE_TIER_TO_ID["motif_heuristic"]
        for r_idx in sorted(gene_bound_reg_indices):
            edge_dict[("regulator", "candidate_regulation", "gene")].append((r_idx, g_idx))
            edge_attr_dict[("regulator", "candidate_regulation", "gene")].append(cand_reg_attr)
            edge_missing_dict[("regulator", "candidate_regulation", "gene")].append(cand_reg_missing)
            edge_tier_dict[("regulator", "candidate_regulation", "gene")].append(cand_reg_tier)

            edge_dict[("gene", "rev_candidate_regulation", "regulator")].append((g_idx, r_idx))
            edge_attr_dict[("gene", "rev_candidate_regulation", "regulator")].append(cand_reg_attr)
            edge_missing_dict[("gene", "rev_candidate_regulation", "regulator")].append(cand_reg_missing)
            edge_tier_dict[("gene", "rev_candidate_regulation", "regulator")].append(cand_reg_tier)

    # Population expresses regulator
    for r_idx in range(n_regs):
        edge_dict[("population", "expresses_regulator", "regulator")].append((0, r_idx))
        edge_attr_dict[("population", "expresses_regulator", "regulator")].append([1.0, 0.0, 0.10, 1.0])
        edge_missing_dict[("population", "expresses_regulator", "regulator")].append([True, True, False, False])
        edge_tier_dict[("population", "expresses_regulator", "regulator")].append(EVIDENCE_TIER_TO_ID["prior_only"])

        edge_dict[("regulator", "rev_expresses_regulator", "population")].append((r_idx, 0))
        edge_attr_dict[("regulator", "rev_expresses_regulator", "population")].append([1.0, 0.0, 0.10, 1.0])
        edge_missing_dict[("regulator", "rev_expresses_regulator", "population")].append([True, True, False, False])
        edge_tier_dict[("regulator", "rev_expresses_regulator", "population")].append(EVIDENCE_TIER_TO_ID["prior_only"])

    # -------------------------------------------------------------
    # Populate stores in HeteroData
    # -------------------------------------------------------------
    data["pas"].x = torch.tensor(pas_rows, dtype=torch.float32)
    data["pas"].x_missing_mask = torch.tensor(pas_missing_rows, dtype=torch.bool)
    data["pas"].feature_names = list(NODE_FEATURE_SCHEMAS["pas"])
    data["pas"].node_ids = pas_node_ids
    data["pas"].region_types = pas_region_types
    data["pas"].pas_site_class = torch.tensor(pas_site_classes, dtype=torch.int64)

    data["utr_isoform"].x = torch.tensor(iso_rows, dtype=torch.float32)
    data["utr_isoform"].x_missing_mask = torch.tensor(iso_missing_rows, dtype=torch.bool)
    data["utr_isoform"].feature_names = list(NODE_FEATURE_SCHEMAS["utr_isoform"])
    data["utr_isoform"].node_ids = iso_node_ids
    data["utr_isoform"].ambiguity_code = torch.zeros(len(iso_rows), dtype=torch.int64)
    data["utr_isoform"].ambiguity_labels = ["unique"] * len(iso_rows)
    data["utr_isoform"].is_unresolved_mask = torch.zeros(len(iso_rows), dtype=torch.bool)
    data["utr_isoform"].span_status_code = torch.zeros(len(iso_rows), dtype=torch.int64)

    data["regulatory_region"].x = torch.tensor(reg_region_rows, dtype=torch.float32)
    data["regulatory_region"].x_missing_mask = torch.tensor(reg_region_missing_rows, dtype=torch.bool)
    data["regulatory_region"].feature_names = list(NODE_FEATURE_SCHEMAS["regulatory_region"])
    data["regulatory_region"].node_ids = reg_region_node_ids

    # Populate edges
    from utrnnet.contracts.schema import ID_TO_EVIDENCE_TIER

    for etype in CANONICAL_EDGE_TYPES:
        pairs = edge_dict[etype]
        cat = CANONICAL_EDGE_TYPES[etype]
        is_cand = cat == "inferred_candidate"
        if pairs:
            ei = torch.tensor(pairs, dtype=torch.int64).t().contiguous()
            ea = torch.tensor(edge_attr_dict[etype], dtype=torch.float32)
            em = torch.tensor(edge_missing_dict[etype], dtype=torch.bool)
            et = torch.tensor(edge_tier_dict[etype], dtype=torch.int64)
            labels = [ID_TO_EVIDENCE_TIER.get(int(tid), "unknown") for tid in edge_tier_dict[etype]]
            cand_mask = torch.full((len(pairs),), is_cand, dtype=torch.bool)
        else:
            ei = torch.empty((2, 0), dtype=torch.int64)
            ea = torch.empty((0, len(EDGE_FEATURE_SCHEMAS[cat])), dtype=torch.float32)
            em = torch.empty((0, len(EDGE_FEATURE_SCHEMAS[cat])), dtype=torch.bool)
            et = torch.empty(0, dtype=torch.int64)
            labels = []
            cand_mask = torch.zeros(0, dtype=torch.bool)

        data[etype].edge_index = ei
        data[etype].edge_attr = ea
        data[etype].edge_attr_missing_mask = em
        data[etype].evidence_tier_id = et
        data[etype].evidence_tier_labels = labels
        data[etype].is_candidate_only = cand_mask
        data[etype].edge_category = cat
        data[etype].feature_names = list(EDGE_FEATURE_SCHEMAS[cat])
        data[etype].uses_target_expression = False

    # Schema validation gate
    report = validate_cell_regulatory_state(data)
    if not report.valid:
        raise ValueError(
            f"Pre-assembled prior graph failed schema validation: {report.errors}"
        )

    return data
