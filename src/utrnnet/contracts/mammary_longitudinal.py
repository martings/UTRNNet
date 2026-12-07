"""Longitudinal and multi-modal (Sierra + SCAPTURE) data contract for murine mammary gland development (`mammary-longitudinal/v0.1`).

Enforces strict scientific guards for modeling post-transcriptional 3'UTR (APA) and RBP/CPA
regulatory dynamics across murine mammary gland ontogeny and the pregnancy-lactation-involution cycle:
1. Destructive cross-sectional scRNA-seq cohorts (e.g., E16, P4, 5wk Puberty, Nulliparous, 14.5dpc Gestation,
   6dpp Lactation, 11d Post-Involution) cannot pair individual cells 1-to-1 across stages.
2. Longitudinal transitions (`tau_1` ... `tau_7`) are defined over lineage-resolved cluster/population states
   with explicit replicate provenance (`study_id`, `sample_id`, `cluster_id`, `n_cells`).
3. Multi-modal 3' cleavage site harmonization upgrades Sierra UMI peak calls using SCAPTURE DeepPASS
   evaluated peaks (`exonic`, `intronic` IPA, and `3primeExtended`) and canonical PAS hexamers (`AATAAA`/`ATTAAA`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .schema import EVIDENCE_TIER_FACTORS, EVIDENCE_TIER_TO_ID

MAMMARY_CONTRACT_VERSION = "mammary-longitudinal/v0.1"

# Canonical developmental & physiological mammary states with partial temporal ordering
CANONICAL_MAMMARY_STATES: Dict[str, int] = {
    "Ontogeny_Basal_E16_P4": 0,
    "Ontogeny_Progenitor_E16_P4": 0,
    "Puberty_Ductal_5wk": 1,
    "Puberty_LumProg_5wk": 1,
    "Virgin_Basal_Adult": 2,
    "Virgin_LumProg_Adult": 2,
    "Virgin_HormoneSensing_Adult": 2,
    "Gestation_Alveolar_14.5dpc": 3,
    "Lactation_Alveolar_6dpp": 4,
    "Involution_PIMEC_11d": 5,
    "Stromal_Microenvironment": -1,
}

# Canonical lineage-resolved developmental transitions (tau_1 ... tau_7)
CANONICAL_MAMMARY_TRANSITIONS: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "tau_1_ontogeny_to_puberty_basal",
        "Ontogeny_Basal_E16_P4",
        "Puberty_Ductal_5wk",
        "Basal / Myoepithelial",
    ),
    (
        "tau_2_ontogeny_to_puberty_lp",
        "Ontogeny_Progenitor_E16_P4",
        "Puberty_LumProg_5wk",
        "Luminal Progenitor (LP)",
    ),
    (
        "tau_3_puberty_to_virgin_lp",
        "Puberty_LumProg_5wk",
        "Virgin_LumProg_Adult",
        "Luminal Progenitor (LP)",
    ),
    (
        "tau_4_virgin_lp_to_hs",
        "Virgin_LumProg_Adult",
        "Virgin_HormoneSensing_Adult",
        "Luminal Hormone-Sensing (HS)",
    ),
    (
        "tau_5_virgin_lp_to_gestation",
        "Virgin_LumProg_Adult",
        "Gestation_Alveolar_14.5dpc",
        "Alveolar Secretory (Lactating)",
    ),
    (
        "tau_6_gestation_to_lactation",
        "Gestation_Alveolar_14.5dpc",
        "Lactation_Alveolar_6dpp",
        "Alveolar Secretory (Lactating)",
    ),
    (
        "tau_7_lactation_to_involution",
        "Lactation_Alveolar_6dpp",
        "Involution_PIMEC_11d",
        "Post-Involution (PI-MEC)",
    ),
)

# Multi-modal Sierra + SCAPTURE PAS evidence mapping into cell-regulatory-state/v0.1 tiers
SCAPTURE_PAS_EVIDENCE_MAP: Dict[str, Tuple[str, float]] = {
    "SCAPTURE_DeepPASS_Concordant_Hexamer": ("experimental_matching_context", 1.00),
    "SCAPTURE_DeepPASS_Concordant": ("curated_UMI", 0.95),
    "SCAPTURE_DeepPASS_Exonic_Novel": ("curated_UMI", 0.90),
    "SCAPTURE_DeepPASS_Intronic_IPA": ("Sierra_UMI", 0.88),
    "SCAPTURE_DeepPASS_3PrimeExtended": ("Sierra_UMI", 0.85),
    "Sierra_UMI_Only": ("Sierra_UMI", 0.80),
}


@dataclass(frozen=True)
class MammaryClusterStateRecord:
    """Single population/cluster observation unit in the murine mammary longitudinal atlas."""

    sample_cluster: str
    sample_id: str
    cluster_id: str
    study_id: str
    stage_label: str
    longitudinal_state: str
    empirical_lineage: str
    n_cells: int
    mean_total_umi: float
    has_scapture_support: bool = False
    has_sierra_support: bool = True

    @property
    def stage_order(self) -> int:
        return CANONICAL_MAMMARY_STATES.get(self.longitudinal_state, -99)


@dataclass(frozen=True)
class MammaryTransitionSpec:
    """Specification for a lineage-resolved developmental or physiological state transition."""

    transition_id: str
    source_state: str
    target_state: str
    lineage_branch: str
    source_clusters: Tuple[str, ...]
    target_clusters: Tuple[str, ...]
    allow_cell_level_pairing: bool = False
    is_within_stage_branching: bool = False


@dataclass
class MammaryContractValidationReport:
    """Validation report for `mammary-longitudinal/v0.1` cohorts and transitions."""

    passed: bool
    contract_version: str = MAMMARY_CONTRACT_VERSION
    n_clusters_total: int = 0
    n_clusters_qc_passing: int = 0
    n_transitions_valid: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def resolve_multimodal_pas_tier(
    sierra_coord: Optional[int],
    scapture_coords: Sequence[int],
    scapture_region_types: Sequence[str],
    scapture_has_hexamer: Sequence[bool],
    max_distance_bp: int = 200,
) -> Tuple[str, int, float]:
    """Harmonize a Sierra PAS coordinate against SCAPTURE DeepPASS evaluated peaks.

    Returns
    -------
    modality_class : str
        Descriptive multi-modal PAS class from `SCAPTURE_PAS_EVIDENCE_MAP`.
    tier_id : int
        Canonical integer tier ID in `cell-regulatory-state/v0.1`.
    evidence_factor : float
        Confidence weighting factor in `(0, 1]`.
    """
    if sierra_coord is not None and len(scapture_coords) > 0:
        best_idx = -1
        best_dist = max_distance_bp + 1
        for idx, sc_pos in enumerate(scapture_coords):
            dist = abs(int(sierra_coord) - int(sc_pos))
            if dist <= max_distance_bp and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            has_hex = bool(scapture_has_hexamer[best_idx]) if best_idx < len(scapture_has_hexamer) else False
            mod_class = (
                "SCAPTURE_DeepPASS_Concordant_Hexamer"
                if has_hex
                else "SCAPTURE_DeepPASS_Concordant"
            )
            tier_name, factor = SCAPTURE_PAS_EVIDENCE_MAP[mod_class]
            return mod_class, EVIDENCE_TIER_TO_ID[tier_name], factor

    if sierra_coord is None and len(scapture_coords) > 0:
        reg = str(scapture_region_types[0]).lower() if len(scapture_region_types) > 0 else "exonic"
        if "intron" in reg:
            mod_class = "SCAPTURE_DeepPASS_Intronic_IPA"
        elif "3prime" in reg or "extend" in reg:
            mod_class = "SCAPTURE_DeepPASS_3PrimeExtended"
        else:
            mod_class = "SCAPTURE_DeepPASS_Exonic_Novel"
        tier_name, factor = SCAPTURE_PAS_EVIDENCE_MAP[mod_class]
        return mod_class, EVIDENCE_TIER_TO_ID[tier_name], factor

    tier_name, factor = SCAPTURE_PAS_EVIDENCE_MAP["Sierra_UMI_Only"]
    return "Sierra_UMI_Only", EVIDENCE_TIER_TO_ID[tier_name], factor


def validate_mammary_longitudinal_cohort(
    records: Sequence[MammaryClusterStateRecord],
    transitions: Sequence[MammaryTransitionSpec],
    min_cells_per_cluster: int = 15,
) -> MammaryContractValidationReport:
    """Validate a murine mammary longitudinal cluster cohort and transition specifications."""
    errors: List[str] = []
    warnings: List[str] = []

    if not records:
        errors.append("Cohort contains zero cluster state records.")
        return MammaryContractValidationReport(passed=False, errors=errors)

    seen_ids = set()
    duplicate_ids: set[str] = set()
    qc_clusters = set()
    record_by_cluster: dict[str, MammaryClusterStateRecord] = {}
    state_to_clusters: dict[str, list[str]] = {}

    for rec in records:
        record_by_cluster[rec.sample_cluster] = rec
        if rec.sample_cluster in seen_ids:
            errors.append(f"Duplicate sample_cluster identifier: {rec.sample_cluster}")
            duplicate_ids.add(rec.sample_cluster)
        seen_ids.add(rec.sample_cluster)

        if rec.longitudinal_state not in CANONICAL_MAMMARY_STATES:
            errors.append(
                f"Cluster {rec.sample_cluster} has unknown longitudinal_state '{rec.longitudinal_state}'."
            )
        has_pas_support = rec.has_sierra_support or rec.has_scapture_support
        if not has_pas_support:
            errors.append(
                f"Cluster {rec.sample_cluster} lacks both Sierra and SCAPTURE 3' cleavage support."
            )
        if (
            rec.n_cells >= min_cells_per_cluster
            and has_pas_support
            and rec.longitudinal_state in CANONICAL_MAMMARY_STATES
        ):
            qc_clusters.add(rec.sample_cluster)
            state_to_clusters.setdefault(rec.longitudinal_state, []).append(rec.sample_cluster)
        elif rec.n_cells < min_cells_per_cluster:
            warnings.append(
                f"Cluster {rec.sample_cluster} has n_cells={rec.n_cells} < {min_cells_per_cluster} (excluded from primary transitions)."
            )

    valid_transitions = 0
    for tr in transitions:
        transition_errors: list[str] = []
        if tr.allow_cell_level_pairing:
            transition_errors.append(
                f"Transition {tr.transition_id} sets allow_cell_level_pairing=True, violating destructive cross-sectional sampling guard."
            )
        if tr.source_state not in CANONICAL_MAMMARY_STATES:
            transition_errors.append(f"Transition {tr.transition_id} has invalid source_state '{tr.source_state}'.")
            errors.extend(transition_errors)
            continue
        if tr.target_state not in CANONICAL_MAMMARY_STATES:
            transition_errors.append(f"Transition {tr.transition_id} has invalid target_state '{tr.target_state}'.")
            errors.extend(transition_errors)
            continue

        src_order = CANONICAL_MAMMARY_STATES[tr.source_state]
        tgt_order = CANONICAL_MAMMARY_STATES[tr.target_state]
        if tgt_order < src_order:
            transition_errors.append(
                f"Transition {tr.transition_id} reverses developmental time ({tr.source_state} [{src_order}] -> {tr.target_state} [{tgt_order}])."
            )
        if len(tr.source_clusters) == 0 or len(tr.target_clusters) == 0:
            transition_errors.append(
                f"Transition {tr.transition_id} has empty source_clusters or target_clusters."
            )
            errors.extend(transition_errors)
            continue
        for role, cluster_ids, expected_state in (
            ("source", tr.source_clusters, tr.source_state),
            ("target", tr.target_clusters, tr.target_state),
        ):
            for cluster_id in cluster_ids:
                rec = record_by_cluster.get(cluster_id)
                if rec is None:
                    transition_errors.append(
                        f"Transition {tr.transition_id} references unknown {role} cluster {cluster_id!r}."
                    )
                    continue
                if cluster_id in duplicate_ids:
                    transition_errors.append(
                        f"Transition {tr.transition_id} references ambiguous duplicate {role} cluster {cluster_id!r}."
                    )
                if cluster_id not in qc_clusters:
                    transition_errors.append(
                        f"Transition {tr.transition_id} references non-QC-passing {role} cluster {cluster_id!r}."
                    )
                if rec.longitudinal_state != expected_state:
                    transition_errors.append(
                        f"Transition {tr.transition_id} {role} cluster {cluster_id!r} belongs to "
                        f"state {rec.longitudinal_state!r}, expected {expected_state!r}."
                    )
                if rec.empirical_lineage != tr.lineage_branch:
                    transition_errors.append(
                        f"Transition {tr.transition_id} {role} cluster {cluster_id!r} has lineage "
                        f"{rec.empirical_lineage!r}, expected {tr.lineage_branch!r}."
                    )
        errors.extend(transition_errors)
        if not transition_errors:
            valid_transitions += 1

    return MammaryContractValidationReport(
        passed=len(errors) == 0,
        n_clusters_total=len(records),
        n_clusters_qc_passing=len(qc_clusters),
        n_transitions_valid=valid_transitions,
        errors=errors,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# mammary-longitudinal/v0.2 (8 chronological epochs, 17 consensus states, OT)
# ---------------------------------------------------------------------------

MAMMARY_CONTRACT_V02_VERSION = "mammary-longitudinal/v0.2"

CANONICAL_MAMMARY_EPOCHS_V02: Dict[str, int] = {
    "E0_Placode_Bud_E13_E15": 0,
    "E1_Late_Rudiment_E16_E18": 1,
    "E2_Neonatal_P0_P4": 2,
    "E3_Puberty_5wk": 3,
    "E4_Adult_Virgin_Cycling": 4,
    "E5_Gestation_14.5dpc": 5,
    "E6_Lactation_6dpp": 6,
    "E7_Post_Involution_11d": 7,
}

# 17 granular consensus states mapped to broad cellular compartment
CANONICAL_MAMMARY_CONSENSUS_STATES_V02: Dict[str, str] = {
    "Stem_Bipotent_Progenitor": "Epithelial_Progenitor",
    "Early_Basal_Transitional": "Epithelial_Basal",
    "Basal_Committed_Progenitor": "Epithelial_Basal",
    "Mature_Basal_Ductal": "Epithelial_Basal",
    "Mature_Basal_Myoepithelial": "Epithelial_Basal",
    "HyperContractile_Myoepithelial": "Epithelial_Basal",
    "Terminal_Myoepithelial": "Epithelial_Basal",
    "Luminal_Progenitor_Kit_Elf5": "Epithelial_Luminal_Progenitor",
    "Alveolar_Luminal_Progenitor": "Epithelial_Alveolar",
    "Alveolar_Secretory_Csn2": "Epithelial_Alveolar",
    "Ductal_Mature_Luminal": "Epithelial_Luminal",
    "Hormone_Sensing_Esr1_Pgr": "Epithelial_HormoneSensing",
    "Mature_Luminal_HormoneSensing": "Epithelial_HormoneSensing",
    "Stromal_Niche_Progenitor": "Stromal_Microenvironment",
    "Stromal_Fibroblasts": "Stromal_Microenvironment",
    "Vascular_Endothelial": "Stromal_Microenvironment",
    "Immune_Leukocytes_Mac": "Immune_Microenvironment",
}


@dataclass(frozen=True)
class MammaryV02StateRecord:
    """Population/state observation unit in `mammary-longitudinal/v0.2` (8 epochs x 17 consensus states)."""

    sample_cluster: str
    sample_id: str
    cluster_id: str
    study_id: str
    epoch_label: str
    consensus_state: str
    empirical_lineage: str
    n_cells: int
    mean_total_umi: float
    has_scapture_support: bool = False
    has_sierra_support: bool = True
    mean_palantir_pseudotime: Optional[float] = None
    mean_mellon_density: Optional[float] = None

    @property
    def epoch_order(self) -> int:
        return CANONICAL_MAMMARY_EPOCHS_V02.get(self.epoch_label, -99)


@dataclass(frozen=True)
class MammaryOTTransitionSpec:
    """Distributional Waddington-OT / CellRank2 transition specification across mammary epochs."""

    transition_id: str
    source_epoch: str
    target_epoch: str
    lineage_branch: str
    source_states: Tuple[str, ...]
    target_states: Tuple[str, ...]
    transport_mass: float = 1.0
    allow_cell_level_pairing: bool = False
    is_within_epoch_branching: bool = False


def validate_mammary_v02_cohort(
    records: Sequence[MammaryV02StateRecord],
    ot_transitions: Sequence[MammaryOTTransitionSpec],
    min_cells_per_cluster: int = 15,
) -> MammaryContractValidationReport:
    """Validate a `mammary-longitudinal/v0.2` cohort (8 epochs, 17 consensus states, OT transitions)."""
    errors: List[str] = []
    warnings: List[str] = []

    if not records:
        errors.append("Cohort contains zero v0.2 state records.")
        return MammaryContractValidationReport(
            passed=False,
            contract_version=MAMMARY_CONTRACT_V02_VERSION,
            errors=errors,
        )

    seen_ids: set[str] = set()
    qc_clusters: set[str] = set()
    epoch_state_qc_records: dict[tuple[str, str], list[MammaryV02StateRecord]] = {}

    for rec in records:
        if rec.sample_cluster in seen_ids:
            errors.append(f"Duplicate sample_cluster identifier: {rec.sample_cluster}")
        seen_ids.add(rec.sample_cluster)

        if rec.epoch_label not in CANONICAL_MAMMARY_EPOCHS_V02:
            errors.append(
                f"Cluster {rec.sample_cluster} has unknown epoch_label '{rec.epoch_label}'."
            )
        if rec.consensus_state not in CANONICAL_MAMMARY_CONSENSUS_STATES_V02:
            errors.append(
                f"Cluster {rec.sample_cluster} has unknown consensus_state '{rec.consensus_state}'."
            )
        has_pas_support = rec.has_sierra_support or rec.has_scapture_support
        if not has_pas_support:
            errors.append(
                f"Cluster {rec.sample_cluster} lacks both Sierra and SCAPTURE 3' cleavage support."
            )

        if (
            rec.n_cells >= min_cells_per_cluster
            and has_pas_support
            and rec.epoch_label in CANONICAL_MAMMARY_EPOCHS_V02
            and rec.consensus_state in CANONICAL_MAMMARY_CONSENSUS_STATES_V02
        ):
            qc_clusters.add(rec.sample_cluster)
            epoch_state_qc_records.setdefault((rec.epoch_label, rec.consensus_state), []).append(
                rec
            )
        elif rec.n_cells < min_cells_per_cluster:
            warnings.append(
                f"Cluster {rec.sample_cluster} has n_cells={rec.n_cells} < {min_cells_per_cluster} (excluded from primary OT transitions)."
            )

    valid_transitions = 0
    for tr in ot_transitions:
        tr_errors: list[str] = []
        if tr.allow_cell_level_pairing:
            tr_errors.append(
                f"OT Transition {tr.transition_id} sets allow_cell_level_pairing=True, violating destructive cross-sectional sampling guard."
            )
        if tr.source_epoch not in CANONICAL_MAMMARY_EPOCHS_V02:
            tr_errors.append(f"OT Transition {tr.transition_id} has invalid source_epoch '{tr.source_epoch}'.")
        if tr.target_epoch not in CANONICAL_MAMMARY_EPOCHS_V02:
            tr_errors.append(f"OT Transition {tr.transition_id} has invalid target_epoch '{tr.target_epoch}'.")
        if tr.source_epoch in CANONICAL_MAMMARY_EPOCHS_V02 and tr.target_epoch in CANONICAL_MAMMARY_EPOCHS_V02:
            src_ord = CANONICAL_MAMMARY_EPOCHS_V02[tr.source_epoch]
            tgt_ord = CANONICAL_MAMMARY_EPOCHS_V02[tr.target_epoch]
            if tgt_ord < src_ord:
                tr_errors.append(
                    f"OT Transition {tr.transition_id} reverses chronological epoch order ({tr.source_epoch} [{src_ord}] -> {tr.target_epoch} [{tgt_ord}])."
                )
        if not (0.0 < float(tr.transport_mass) <= 1.0 + 1e-6):
            tr_errors.append(
                f"OT Transition {tr.transition_id} has invalid transport_mass={tr.transport_mass}; expected in (0, 1]."
            )
        if len(tr.source_states) == 0 or len(tr.target_states) == 0:
            tr_errors.append(
                f"OT Transition {tr.transition_id} has empty source_states or target_states."
            )
        for role, epoch, states in (
            ("source", tr.source_epoch, tr.source_states),
            ("target", tr.target_epoch, tr.target_states),
        ):
            for st in states:
                if st not in CANONICAL_MAMMARY_CONSENSUS_STATES_V02:
                    tr_errors.append(
                        f"OT Transition {tr.transition_id} references unknown {role}_state '{st}'."
                    )
                elif epoch in CANONICAL_MAMMARY_EPOCHS_V02:
                    matching_recs = epoch_state_qc_records.get((epoch, st), [])
                    if not matching_recs:
                        tr_errors.append(
                            f"OT Transition {tr.transition_id} {role} ({epoch}, {st}) has no QC-passing records."
                        )
                    elif not any(r.empirical_lineage == tr.lineage_branch for r in matching_recs):
                        observed_lineages = sorted({r.empirical_lineage for r in matching_recs})
                        tr_errors.append(
                            f"OT Transition {tr.transition_id} {role} ({epoch}, {st}) has no QC-passing records "
                            f"matching lineage '{tr.lineage_branch}' (found {observed_lineages})."
                        )

        errors.extend(tr_errors)
        if not tr_errors:
            valid_transitions += 1

    return MammaryContractValidationReport(
        passed=len(errors) == 0,
        contract_version=MAMMARY_CONTRACT_V02_VERSION,
        n_clusters_total=len(records),
        n_clusters_qc_passing=len(qc_clusters),
        n_transitions_valid=valid_transitions,
        errors=errors,
        warnings=warnings,
    )
