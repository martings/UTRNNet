"""UTRNNet Pre-assembled Regulatory Priors Package.

Provides curated, biophysically grounded prior catalogs and reference subgraphs for:
1. Stabilizing AUBPs (ELAVL1 / HuR).
2. Destabilizing AUBPs (ZFP36 / TTP, KHSRP, HNRNPD, CNOT4).
3. Core CPA machinery (NUDT21, CPSF6, CSTF2, PABPN1, PABPC1).
4. Splicing & Intronic Polyadenylation (IPA) regulators (U1 snRNP telescripting, U2AF65, SR proteins).
"""
from __future__ import annotations

from pathlib import Path
import torch
from torch_geometric.data import HeteroData

from .catalog import (
    CaptureEvidenceItem,
    EvidenceCaptureTier,
    IntrinsicRegulatoryVector,
    RBP_PRIOR_REGISTRY,
    RBPFunctionalClass,
    RBPPriorRecord,
    export_catalog_to_dataframe,
    get_rbp_prior,
    list_rbps_by_class,
)
from .consolidator import (
    consolidate_prior_multi_population,
    consolidate_prior_with_scpolaseq,
)
from .graph_builder import (
    DEFAULT_PRIOR_GENES,
    build_preassembled_regulatory_prior_graph,
)
from .hf_bundle import create_huggingface_prior_bundle
from .orthologs import (
    CURATED_ORTHOLOG_RECORDS,
    DEFAULT_ORTHOLOG_BRIDGE,
    HomologyType,
    OrthologBridge,
    OrthologRecord,
    get_default_ortholog_bridge,
    load_ortholog_bridge_tsv,
    normalize_gene_symbol,
    resolve_regulator_symbol,
    to_human_ensembl_id,
    to_human_symbol,
    to_mouse_ensembl_id,
    to_mouse_symbol,
)


def load_preassembled_prior_graph(species: str = "human", bundle_dir: Path | str | None = None) -> HeteroData:
    """Load a pre-assembled prior graph, either from a bundle directory or constructed on the fly."""
    if bundle_dir is not None:
        p = Path(bundle_dir)
        fname = f"preassembled_{species.lower()}_prior_graph.pt"
        target_path = p / fname
        if target_path.exists():
            return torch.load(target_path, weights_only=False)

    # Fallback to constructing on the fly
    spec_prefix = "ENSG" if species.lower() == "human" else "ENSMUSG"
    genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith(spec_prefix)]
    if not genes:
        genes = list(DEFAULT_PRIOR_GENES)
    return build_preassembled_regulatory_prior_graph(target_genes=genes)


__all__ = [
    "CURATED_ORTHOLOG_RECORDS",
    "CaptureEvidenceItem",
    "DEFAULT_ORTHOLOG_BRIDGE",
    "EvidenceCaptureTier",
    "HomologyType",
    "IntrinsicRegulatoryVector",
    "OrthologBridge",
    "OrthologRecord",
    "RBP_PRIOR_REGISTRY",
    "RBPFunctionalClass",
    "RBPPriorRecord",
    "DEFAULT_PRIOR_GENES",
    "build_preassembled_regulatory_prior_graph",
    "consolidate_prior_multi_population",
    "consolidate_prior_with_scpolaseq",
    "create_huggingface_prior_bundle",
    "export_catalog_to_dataframe",
    "get_default_ortholog_bridge",
    "get_rbp_prior",
    "list_rbps_by_class",
    "load_ortholog_bridge_tsv",
    "load_preassembled_prior_graph",
    "normalize_gene_symbol",
    "resolve_regulator_symbol",
    "to_human_ensembl_id",
    "to_human_symbol",
    "to_mouse_ensembl_id",
    "to_mouse_symbol",
]
