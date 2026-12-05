"""Multimodal Regulatory State Framework (`multimodal-regulatory-state/v0.1`).

Provides the generalized architectural contracts for representing biological observations
across variable resolutions (single cells, pseudobulk, bulk, spatial), tissues, species,
and modality combinations without hardcoding PBMC or immune-specific assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import numpy as np
import torch
from torch_geometric.data import HeteroData

MULTIMODAL_SCHEMA_VERSION = "multimodal-regulatory-state/v0.1"

ResolutionType = Literal[
    "single_cell",
    "cell_population",
    "pseudobulk",
    "bulk",
    "spatial_spot",
    "in_vitro_state",
]

ModalityType = Literal[
    "gene_expression",
    "apa_usage",
    "isoform_usage",
    "chromatin_accessibility",
    "protein_abundance",
    "functional_pathways",
    "endogenous_mirna_abundance",
    "continuous_timecourse",
]
MODALITY_TYPES = frozenset({
    "gene_expression",
    "apa_usage",
    "isoform_usage",
    "chromatin_accessibility",
    "protein_abundance",
    "functional_pathways",
    "endogenous_mirna_abundance",
    "continuous_timecourse",
})

PerturbationTargetType = Literal[
    "small_molecule",
    "crispr_ko",
    "crispr_activation",
    "cytokine",
    "vehicle_control",
    "none",
]


@dataclass(frozen=True)
class BiologicalContext:
    """Describes biological origin, disease context, species, and genomic reference."""

    species: str = "Homo sapiens"
    tissue: str | None = None
    cell_line: str | None = None
    cell_ontology_id: str | None = None
    disease_context: str | None = None
    donor_id: str | None = None
    reference_genome: str = "GRCh38"
    annotation_release: str = "GENCODE_v46"


@dataclass(frozen=True)
class ObservationUnit:
    """The experimental unit and provenance of an observation."""

    observation_id: str
    resolution: ResolutionType
    technology: str
    sample_id: str
    batch_id: str | None = None
    qc_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModalityPayload:
    """Observed numerical tensor or matrix for a specific modality with explicit missingness."""

    modality_type: ModalityType
    entity_ids: list[str]
    feature_names: list[str]
    values: np.ndarray
    missing_mask: np.ndarray
    measurement_unit: str = "log1p_normalized"

    def __post_init__(self) -> None:
        if self.values.shape != self.missing_mask.shape:
            raise ValueError(
                f"Modality {self.modality_type!r} values shape {self.values.shape} != "
                f"missing_mask shape {self.missing_mask.shape}"
            )
        if len(self.entity_ids) != self.values.shape[0]:
            raise ValueError(
                f"Modality {self.modality_type!r} entity_ids length {len(self.entity_ids)} != "
                f"values rows {self.values.shape[0]}"
            )
        if len(self.feature_names) != self.values.shape[1]:
            raise ValueError(
                f"Modality {self.modality_type!r} feature_names length {len(self.feature_names)} != "
                f"values cols {self.values.shape[1]}"
            )


@dataclass(frozen=True)
class PerturbationSpec:
    """Experimental intervention applied to the observation."""

    perturbation_id: str
    target_type: PerturbationTargetType
    target_name: str
    concentration_um: float | None = None
    exposure_hours: float | None = None
    matched_control_id: str | None = None


@dataclass(frozen=True)
class FunctionalProgram:
    """Gene program or pathway activity score with explicit epistemic definition."""

    program_id: str
    program_name: str
    database: Literal["Reactome", "GO", "Hallmark", "Custom"]
    gene_set: list[str]
    observed_coverage: float
    activity_score: float
    score_type: Literal[
        "signed_expression_program",
        "apa_enrichment",
        "rbp_module_activity",
        "candidate_graph_prior",
    ]
    p_value: float | None = None
    confidence_interval: tuple[float, float] | None = None


@dataclass(frozen=True)
class MultimodalRegulatoryState:
    """Unified container integrating observations, graph prior, and functional programs."""

    schema_version: str = MULTIMODAL_SCHEMA_VERSION
    context: BiologicalContext = field(default_factory=BiologicalContext)
    observation: ObservationUnit = field(
        default_factory=lambda: ObservationUnit(
            observation_id="default_obs",
            resolution="pseudobulk",
            technology="unknown",
            sample_id="default_sample",
        )
    )
    modalities: dict[str, ModalityPayload] = field(default_factory=dict)
    perturbation: PerturbationSpec | None = None
    functional_programs: list[FunctionalProgram] = field(default_factory=list)
    graph_prior: HeteroData | None = None
    declared_missing_modalities: list[str] = field(default_factory=list)


def validate_multimodal_regulatory_state(
    state: MultimodalRegulatoryState,
    *,
    raise_on_error: bool = True,
) -> bool:
    """Validate semantic consistency of a MultimodalRegulatoryState."""
    errors: list[str] = []

    if state.schema_version != MULTIMODAL_SCHEMA_VERSION:
        errors.append(f"Invalid schema_version {state.schema_version!r}, expected {MULTIMODAL_SCHEMA_VERSION!r}")

    for m_name, payload in state.modalities.items():
        if m_name not in MODALITY_TYPES:
            errors.append(f"Unknown modality declaration {m_name!r}")
        if payload.modality_type != m_name:
            errors.append(
                f"Modality key {m_name!r} does not match payload modality_type {payload.modality_type!r}"
            )
        if m_name in state.declared_missing_modalities:
            # If declared missing, missing_mask should be all True or payload should have neutral fill
            if not bool(np.all(payload.missing_mask)):
                errors.append(
                    f"Modality {m_name!r} is declared in missing_modalities but contains non-missing values"
                )

    for m_name in state.declared_missing_modalities:
        if m_name not in MODALITY_TYPES:
            errors.append(f"Unknown declared missing modality {m_name!r}")

    # Validate perturbation matching
    if state.perturbation is not None:
        if state.perturbation.target_type == "vehicle_control" and state.perturbation.concentration_um not in (0.0, None):
            errors.append("Vehicle control perturbation must have concentration_um=0.0 or None")

    if errors and raise_on_error:
        raise ValueError("Invalid MultimodalRegulatoryState:\n- " + "\n- ".join(errors))

    return len(errors) == 0


def from_cell_regulatory_state_v0_1(
    data: HeteroData,
    context: BiologicalContext | None = None,
    observation: ObservationUnit | None = None,
) -> MultimodalRegulatoryState:
    """Backward-compatible adapter from `cell-regulatory-state/v0.1` HeteroData to MultimodalRegulatoryState."""
    ctx = context or BiologicalContext(
        species="Homo sapiens",
        tissue="peripheral_blood",
        disease_context="healthy_control",
    )
    obs = observation or ObservationUnit(
        observation_id=getattr(data, "name", "pbmc_population_observation"),
        resolution="cell_population",
        technology="10x_3prime_scPolASeq",
        sample_id=getattr(data, "sample_id", "pbmc1k"),
    )

    modalities: dict[str, ModalityPayload] = {}
    missing_mods: list[str] = []

    # 1. Gene expression modality
    if "gene" in data.node_types and "x" in data["gene"]:
        gene_store = data["gene"]
        x = gene_store["x"].detach().cpu().numpy()
        mask = gene_store["x_missing_mask"].detach().cpu().numpy()
        node_ids = getattr(gene_store, "node_ids", [f"gene_{i}" for i in range(x.shape[0])])
        feature_names = [
            "log1p_mean_gene_umi",
            "n_pas_sites",
            "n_utr_isoforms",
            "shortening_index",
            "magnetization_genomic",
            "apa_entropy",
        ]
        modalities["gene_expression"] = ModalityPayload(
            modality_type="gene_expression",
            entity_ids=list(node_ids),
            feature_names=feature_names[: x.shape[1]],
            values=x,
            missing_mask=mask,
            measurement_unit="log1p_UMI",
        )

    # 2. APA usage modality
    if "pas" in data.node_types and "x" in data["pas"]:
        pas_store = data["pas"]
        px = pas_store["x"].detach().cpu().numpy()
        pmask = pas_store["x_missing_mask"].detach().cpu().numpy()
        pas_ids = getattr(pas_store, "node_ids", [f"pas_{i}" for i in range(px.shape[0])])
        pas_feats = ["relative_coord_norm", "strand_sign", "pas_proportion", "log1p_pas_umi", "usage_ci_width"]
        modalities["apa_usage"] = ModalityPayload(
            modality_type="apa_usage",
            entity_ids=list(pas_ids),
            feature_names=pas_feats[: px.shape[1]],
            values=px,
            missing_mask=pmask,
            measurement_unit="proportion_and_log1p_umi",
        )

    # 3. Explicit unmeasured modalities
    # 10x 3' does not measure endogenous miRNA abundance or continuous timepoint
    missing_mods.extend(["endogenous_mirna_abundance", "continuous_timecourse"])

    return MultimodalRegulatoryState(
        schema_version=MULTIMODAL_SCHEMA_VERSION,
        context=ctx,
        observation=obs,
        modalities=modalities,
        perturbation=None,
        graph_prior=data,
        declared_missing_modalities=missing_mods,
    )
