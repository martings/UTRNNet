"""UTRNNet Pre-assembled Regulatory Priors Package.

Provides curated, biophysically grounded prior catalogs and reference subgraphs for:
1. Stabilizing AUBPs (ELAVL1 / HuR).
2. Destabilizing AUBPs (ZFP36 / TTP, KHSRP, HNRNPD, CNOT4).
3. Core CPA machinery (NUDT21, CPSF6, CSTF2, PABPN1, PABPC1).
4. Splicing & Intronic Polyadenylation (IPA) regulators (U1 snRNP telescripting, U2AF65, SR proteins).
"""
from __future__ import annotations

from pathlib import Path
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
from .hf_bundle import (
    PRIOR_BUNDLE_FORMAT,
    _normalize_species,
    create_huggingface_prior_bundle,
    load_prior_from_hub,
    verify_prior_bundle_manifest,
)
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


def _build_in_memory_prior(species_norm: str) -> HeteroData:
    if species_norm == "full":
        genes = list(DEFAULT_PRIOR_GENES)
    else:
        spec_prefix = "ENSG" if species_norm == "human" else "ENSMUSG"
        genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith(spec_prefix)]
    return build_preassembled_regulatory_prior_graph(target_genes=genes)


def load_preassembled_prior_graph(
    species: str = "human",
    bundle_dir: Path | str | None = None,
    *,
    verify_checksums: bool = True,
    allow_fallback_build: bool = False,
) -> HeteroData:
    """Load an illustrative prior graph from a verified bundle directory or construct in memory.

    When `bundle_dir` is provided, verifies `manifest.json`, SHA-256 checksums (when
    `verify_checksums=True`), and `weights_only=True` data-only serialization, failing loudly
    on missing or corrupted payloads unless `allow_fallback_build=True`.
    """
    species_norm = _normalize_species(species)
    if bundle_dir is not None:
        try:
            return load_prior_from_hub(
                species=species_norm,
                local_bundle_dir=bundle_dir,
                verify_checksums=verify_checksums,
            )
        except (FileNotFoundError, ValueError):
            if not allow_fallback_build:
                raise
    return _build_in_memory_prior(species_norm)


__all__ = [
    "CURATED_ORTHOLOG_RECORDS",
    "CaptureEvidenceItem",
    "DEFAULT_ORTHOLOG_BRIDGE",
    "DEFAULT_PRIOR_GENES",
    "EvidenceCaptureTier",
    "HomologyType",
    "IntrinsicRegulatoryVector",
    "OrthologBridge",
    "OrthologRecord",
    "PRIOR_BUNDLE_FORMAT",
    "RBP_PRIOR_REGISTRY",
    "RBPFunctionalClass",
    "RBPPriorRecord",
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
    "load_prior_from_hub",
    "normalize_gene_symbol",
    "resolve_regulator_symbol",
    "to_human_ensembl_id",
    "to_human_symbol",
    "to_mouse_ensembl_id",
    "to_mouse_symbol",
    "verify_prior_bundle_manifest",
]
