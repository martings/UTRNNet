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


@dataclass(frozen=True)
class DomainCompatibilityAssessment:
    """Quantitative compatibility assessment between a reference dataset and target state."""

    reference_context: str
    target_context: str
    n_shared_genes: int
    shared_gene_fraction: float
    program_correlations: dict[str, float]
    mean_functional_correlation: float
    cell_cycle_divergence_penalty: float
    domain_compatibility_index: float
    is_out_of_domain: bool
    safeguard_warnings: list[str] = field(default_factory=list)


def evaluate_domain_compatibility(
    reference_expression: dict[str, float],
    target_expression: dict[str, float],
    *,
    reference_context: str = "Tahoe-100M:cancer_cell_lines",
    target_context: str = "scPolASeq:primary_immune_cells",
    min_shared_gene_fraction: float = 0.60,
    min_compatibility_index: float = 0.50,
) -> DomainCompatibilityAssessment:
    """Assess whether Tahoe reference expression states are transferable to a target context.

    Evaluates:
    1. Shared gene coverage.
    2. Concordance across shared functional programs (antiviral, inflammation, RNA processing).
    3. Cell cycle divergence (cancer lines typically have elevated mitotic programs relative to resting cells).
    4. Out-of-domain flag if compatibility is below threshold.
    """
    ref_genes = set(reference_expression.keys())
    tgt_genes = set(target_expression.keys())
    shared_genes = ref_genes & tgt_genes

    if not ref_genes or not tgt_genes:
        raise ValueError("Reference and target gene sets must be non-empty")

    shared_fraction = float(len(shared_genes) / min(len(ref_genes), len(tgt_genes)))

    warnings: list[str] = []
    if shared_fraction < min_shared_gene_fraction:
        warnings.append(
            f"Low shared gene coverage ({shared_fraction:.2%} < {min_shared_gene_fraction:.2%})"
        )

    prog_corrs: dict[str, float] = {}
    valid_corrs: list[float] = []

    for prog_key, prog_def in REFERENCE_FUNCTIONAL_PROGRAMS.items():
        genes = [g for g in prog_def["genes"] if g in reference_expression and g in target_expression]
        if len(genes) < 3:
            prog_corrs[prog_key] = 0.0
            continue

        ref_vals = np.array([reference_expression[g] for g in genes], dtype=np.float64)
        tgt_vals = np.array([target_expression[g] for g in genes], dtype=np.float64)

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

    # Cell cycle divergence penalty: if reference cell line has high cell-cycle expression
    # while target has very low or discordant cell-cycle expression
    cc_corr = prog_corrs.get("cell_cycle_proliferation", 0.0)
    cc_penalty = max(0.0, float(0.5 * (1.0 - cc_corr)))

    # Composite Domain Compatibility Index in [0.0, 1.0]
    raw_index = 0.5 * shared_fraction + 0.5 * max(0.0, mean_corr) - 0.2 * cc_penalty
    dci = float(np.clip(raw_index, 0.0, 1.0))

    is_ood = dci < min_compatibility_index or shared_fraction < min_shared_gene_fraction

    if is_ood:
        warnings.append(
            f"Domain compatibility index ({dci:.3f} < {min_compatibility_index:.3f}) marks comparison "
            f"OUT-OF-DOMAIN. Inferred responses must not be claimed as observed primary cell measurements."
        )

    return DomainCompatibilityAssessment(
        reference_context=reference_context,
        target_context=target_context,
        n_shared_genes=len(shared_genes),
        shared_gene_fraction=round(shared_fraction, 4),
        program_correlations=prog_corrs,
        mean_functional_correlation=round(mean_corr, 4),
        cell_cycle_divergence_penalty=round(cc_penalty, 4),
        domain_compatibility_index=round(dci, 4),
        is_out_of_domain=is_ood,
        safeguard_warnings=warnings,
    )
