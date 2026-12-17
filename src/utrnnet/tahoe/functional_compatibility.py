"""Domain compatibility assessment and functional program representation for Tahoe-100M transfer.

Implements Stage B1-B3 of UTRNNet:
- Evaluates whether an external perturbation dataset (e.g., Tahoe-100M cancer cell lines)
  is functionally comparable to a target biological state (e.g., PBMC, Dengue, or non-immune tissues).
- Enforces out-of-domain safeguards to prevent unvalidated extrapolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from utrnnet.priors.orthologs import to_human_symbol


# Canonical functional program definitions (Reactome / GO gene set signatures)
REFERENCE_FUNCTIONAL_PROGRAMS: dict[str, dict[str, Any]] = {
    "interferon_antiviral": {
        "program_id": "REACTOME:R-HSA-909733",
        "name": "Interferon alpha/beta signaling",
        "genes": [
            "IFITM1", "IFITM2", "IFITM3", "ISG15", "ISG20", "OAS1", "OAS2",
            "MX1", "MX2", "STAT1", "STAT2", "IRF9", "IFI6", "IFI35",
        ],
    },
    "inflammatory_innate": {
        "program_id": "GO:0006954",
        "name": "Inflammatory response and NF-kB signaling",
        "genes": [
            "TNF", "IL1B", "IL6", "CXCL8", "NFKB1", "RELA", "NFKBIA",
            "CCL2", "CCL3", "CCL4", "PTGS2", "JUN", "FOS",
        ],
    },
    "rna_processing_apa": {
        "program_id": "REACTOME:R-HSA-8953854",
        "name": "Metabolism of RNA and 3'-end processing",
        "genes": [
            "NUDT21", "CPSF1", "CPSF2", "CPSF3", "CPSF4", "CSTF1", "CSTF2",
            "CSTF3", "FIP1L1", "PABPN1", "WDR33", "SYMPK", "ELAVL1",
        ],
    },
    "translation_stress": {
        "program_id": "GO:0006950",
        "name": "Cellular response to stress and unfolded protein",
        "genes": [
            "HSPA1A", "HSPA5", "HSP90AA1", "ATF4", "DDIT3", "EIF2AK3",
            "XBP1", "ERN1", "CALR", "HSPB1",
        ],
    },
    "cell_cycle_proliferation": {
        "program_id": "REACTOME:R-HSA-1640170",
        "name": "Cell Cycle and mitotic checkpoint",
        "genes": [
            "CDK1", "CDK2", "CDK4", "CCNA2", "CCNB1", "CCND1", "MKI67",
            "TOP2A", "PCNA", "BUB1", "AURKA",
        ],
    },
}

MAMMARY_EPITHELIAL_PROGRAMS: dict[str, dict[str, Any]] = {
    "mammary_basal_myoepithelial": {
        "program_id": "MAMMARY:BASAL_MYOEPITHELIAL",
        "name": "Mammary basal and myoepithelial contractile program",
        "genes": [
            "KRT14", "KRT5", "ACTA2", "MYH11", "MYL9", "TAGLN", "CNN1", "ITGA6", "ITGB1",
        ],
    },
    "mammary_luminal_hormone_sensing": {
        "program_id": "MAMMARY:LUMINAL_HS",
        "name": "Mammary luminal hormone-sensing differentiation",
        "genes": [
            "ESR1", "PGR", "PRLR", "FOXA1", "GATA3", "AREG", "KRT8", "CDH1",
        ],
    },
    "mammary_alveolar_lactation": {
        "program_id": "MAMMARY:ALVEOLAR_LACTATION",
        "name": "Mammary alveolar secretory and lactogenesis",
        "genes": [
            "CSN2", "CSN3", "LALBA", "BTN1A1", "MFGE8", "MUC15", "ELF5", "STAT5A", "STAT5B",
        ],
    },
    "mammary_stem_plasticity_lif": {
        "program_id": "MAMMARY:STEM_LIF_STAT3",
        "name": "Mammary progenitor plasticity and LIF/STAT3 involution axis",
        "genes": [
            "RUNX1", "LIFR", "LIF", "STAT3", "IL6ST", "SOCS3", "GFRA1", "RET", "LGR5", "SOX9", "KIT", "PLET1",
        ],
    },
    "mammary_rna_apa_machinery": {
        "program_id": "MAMMARY:RNA_APA_REGULATORS",
        "name": "Mammary RBP, CPA, and telescripting APA regulators",
        "genes": [
            "ELAVL1", "ZFP36", "NUDT21", "CPSF6", "CSTF2", "PABPN1", "SNRNP70", "SRSF1", "SRSF2", "CNOT4",
        ],
    },
}


@dataclass(frozen=True)
class DomainCompatibilityAssessment:
    """Quantitative compatibility assessment between a reference dataset and target state."""

    reference_context: str
    target_context: str
    n_shared_genes: int
    shared_gene_jaccard: float
    program_correlations: dict[str, float]
    mean_functional_correlation: float
    cell_cycle_divergence_penalty: float
    functional_compatibility_score: float
    is_out_of_domain: bool
    safeguard_warnings: list[str] = field(default_factory=list)


def _normalize_expression_map_to_human(
    expr: dict[str, float],
    *,
    species: str,
    use_ortholog_bridge: bool,
) -> dict[str, float]:
    """Map expression keys to canonical human symbols when ortholog bridging is enabled."""
    _ = species  # kept in signature for backwards compatibility
    if not use_ortholog_bridge:
        return expr
    mapped: dict[str, float] = {}
    canonical_seen: set[str] = set()
    for raw_sym, val in expr.items():
        human_sym = to_human_symbol(raw_sym, strict=False)
        key = human_sym if human_sym is not None else raw_sym
        if raw_sym == key:
            mapped[key] = float(val)
            canonical_seen.add(key)
        elif key not in mapped and key not in canonical_seen:
            mapped[key] = float(val)
    return mapped


def evaluate_domain_compatibility(
    reference_expression: dict[str, float],
    target_expression: dict[str, float],
    *,
    reference_context: str = "Tahoe-100M:cancer_cell_lines",
    target_context: str = "scPolASeq:primary_immune_cells",
    min_shared_gene_jaccard: float = 0.60,
    min_compatibility_score: float = 0.50,
    reference_species: str = "human",
    target_species: str = "human",
    use_ortholog_bridge: bool = True,
    programs: dict[str, dict[str, Any]] | None = None,
) -> DomainCompatibilityAssessment:
    """Calculate an exploratory functional-compatibility heuristic.

    The score combines Jaccard gene-set overlap, functional-program Pearson
    correlations, and a cell-cycle penalty. It is not the latent Wasserstein/MMD
    DCI described in earlier project drafts and must not be interpreted as one.
    """
    ref_expr = _normalize_expression_map_to_human(
        reference_expression, species=reference_species, use_ortholog_bridge=use_ortholog_bridge
    )
    tgt_expr = _normalize_expression_map_to_human(
        target_expression, species=target_species, use_ortholog_bridge=use_ortholog_bridge
    )
    active_programs = programs if programs is not None else REFERENCE_FUNCTIONAL_PROGRAMS

    ref_genes = set(ref_expr.keys())
    tgt_genes = set(tgt_expr.keys())
    shared_genes = ref_genes & tgt_genes

    if not ref_genes or not tgt_genes:
        raise ValueError("Reference and target gene sets must be non-empty")

    shared_jaccard = float(len(shared_genes) / len(ref_genes | tgt_genes))

    warnings: list[str] = []
    if shared_jaccard < min_shared_gene_jaccard:
        warnings.append(
            f"Low shared gene Jaccard overlap ({shared_jaccard:.2%} < {min_shared_gene_jaccard:.2%})"
        )

    prog_corrs: dict[str, float] = {}
    valid_corrs: list[float] = []

    for prog_key, prog_def in active_programs.items():
        genes = [g for g in prog_def["genes"] if g in ref_expr and g in tgt_expr]
        if len(genes) < 3:
            prog_corrs[prog_key] = 0.0
            continue

        ref_vals = np.array([ref_expr[g] for g in genes], dtype=np.float64)
        tgt_vals = np.array([tgt_expr[g] for g in genes], dtype=np.float64)

        ref_std = float(np.std(ref_vals))
        tgt_std = float(np.std(tgt_vals))

        if ref_std > 1e-6 and tgt_std > 1e-6:
            r = float(np.corrcoef(ref_vals, tgt_vals)[0, 1])
            if np.isnan(r):
                r = 0.0
        else:
            r = 0.0

        prog_corrs[prog_key] = round(r, 4)
        if prog_key != "cell_cycle_proliferation":
            valid_corrs.append(r)

    mean_corr = float(np.mean(valid_corrs)) if valid_corrs else 0.0

    # Cell cycle divergence penalty: only apply when cell_cycle_proliferation is in active_programs
    if "cell_cycle_proliferation" in active_programs:
        cc_corr = prog_corrs.get("cell_cycle_proliferation", 0.0)
        cc_penalty = max(0.0, float(0.5 * (1.0 - cc_corr)))
    else:
        cc_penalty = 0.0

    # Exploratory compatibility heuristic in [0.0, 1.0].
    raw_index = 0.5 * shared_jaccard + 0.5 * max(0.0, mean_corr) - 0.2 * cc_penalty
    compatibility_score = float(np.clip(raw_index, 0.0, 1.0))

    low_score = compatibility_score < min_compatibility_score
    low_jaccard = shared_jaccard < min_shared_gene_jaccard
    no_evaluable_programs = len(valid_corrs) == 0
    is_ood = low_score or low_jaccard or no_evaluable_programs

    if no_evaluable_programs:
        warnings.append(
            "Insufficient functional evidence: zero non-cell-cycle functional programs had >= 3 shared genes "
            "(marking comparison OUT-OF-DOMAIN). Inferred responses must not be claimed as observed primary cell measurements."
        )
    if low_score and low_jaccard:
        warnings.append(
            f"Functional compatibility score ({compatibility_score:.3f} < {min_compatibility_score:.3f}) "
            f"and shared gene Jaccard overlap ({shared_jaccard:.2%} < {min_shared_gene_jaccard:.2%}) mark comparison "
            f"OUT-OF-DOMAIN. Inferred responses must not be claimed as observed primary cell measurements."
        )
    elif low_score:
        warnings.append(
            f"Functional compatibility score ({compatibility_score:.3f} < {min_compatibility_score:.3f}) marks comparison "
            f"OUT-OF-DOMAIN. Inferred responses must not be claimed as observed primary cell measurements."
        )
    elif low_jaccard:
        warnings.append(
            f"Shared gene Jaccard overlap ({shared_jaccard:.2%} < {min_shared_gene_jaccard:.2%}) marks comparison "
            f"OUT-OF-DOMAIN (functional compatibility score={compatibility_score:.3f}). "
            f"Inferred responses must not be claimed as observed primary cell measurements."
        )

    return DomainCompatibilityAssessment(
        reference_context=reference_context,
        target_context=target_context,
        n_shared_genes=len(shared_genes),
        shared_gene_jaccard=round(shared_jaccard, 4),
        program_correlations=prog_corrs,
        mean_functional_correlation=round(mean_corr, 4),
        cell_cycle_divergence_penalty=round(cc_penalty, 4),
        functional_compatibility_score=round(compatibility_score, 4),
        is_out_of_domain=is_ood,
        safeguard_warnings=warnings,
    )
