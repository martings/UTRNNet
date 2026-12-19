"""External empirical AUBP half-life stability and CLIP-vs-motif prior ablation benchmarks."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import ID_TO_EVIDENCE_TIER
from utrnnet.priors.catalog import RBP_PRIOR_REGISTRY
from utrnnet.priors.orthologs import CURATED_ORTHOLOG_RECORDS, OrthologBridge

MOTIF_HEURISTIC_TIER = "motif_heuristic"
EXPERIMENTAL_EDGE_TIERS: frozenset[str] = frozenset(
    {
        "experimental",
        "experimental_matching_context",
        "experimental_other_context",
        "direct_capture_gold",
        "motif_supported_capture",
    }
)
REQUIRED_EXPERIMENTAL_EDGE_FIELDS: tuple[str, ...] = (
    "assay",
    "species",
    "assembly",
    "accession",
    "context",
)
VALID_LIFTOVER_STATUSES: frozenset[str] = frozenset({"native", "mapped", "ambiguous", "dropped"})
VALID_RESAMPLING_UNITS: frozenset[str] = frozenset({"gene", "regulator", "pair", "cluster"})

# Built-in canonical series/sample/reused-source aliases for holdout and leakage audits.
DEFAULT_CANONICAL_SERIES_ALIASES: dict[str, tuple[str, ...]] = {
    "GSE157052": (
        "GSE157052",
        "GSM4751731",
    ),
    "DATASET_EV2": (
        "DATASET_EV2",
        "GSE63466",
        "GSE63468",
        "SEDLYAROV2016_DATASET_EV2",
        "BMDM_TTP_EV2",
    ),
}

_HUMAN_TAXON_TOKENS: frozenset[str] = frozenset(
    {"human", "homo sapiens", "homo_sapiens", "hsapiens", "hsa", "9606", "hg38", "grch38", "hg19", "grch37"}
)
_MOUSE_TAXON_TOKENS: frozenset[str] = frozenset(
    {"mouse", "mus musculus", "mus_musculus", "mmusculus", "mmu", "10090", "mm10", "grcm38", "mm9", "grcm37", "mm39", "grcm39"}
)
_ASSEMBLY_SYNONYMS: dict[str, str] = {
    "grch38": "hg38",
    "hg38": "hg38",
    "grch37": "hg19",
    "hg19": "hg19",
    "grcm38": "mm10",
    "mm10": "mm10",
    "grcm37": "mm9",
    "mm9": "mm9",
    "grcm39": "mm39",
    "mm39": "mm39",
}
_ACCESSION_DELIMITERS: tuple[str, ...] = ("_", "-", ".")

# Explicit unit compatibility table: (prediction_units, assay_units) -> expected linear unit_scale.
_COMPATIBLE_UNIT_CONVERSION_SCALES: dict[tuple[str, str], float] = {
    ("ln_half_life_fold_change", "log2_half_life_fold_change"): 1.0 / math.log(2.0),
    ("log10_half_life_fold_change", "log2_half_life_fold_change"): math.log2(10.0),
    ("delta_log2_half_life", "log2_half_life_fold_change"): 1.0,
    ("log2_half_life_ratio", "log2_half_life_fold_change"): 1.0,
    ("log2_decay_rate_fold_change", "log2_half_life_fold_change"): -1.0,
}


@dataclass(frozen=True)
class ExternalAUBPStudySpec:
    """Metadata and assay contract for an external empirical AUBP stability study."""

    study_accession: str
    regulator_symbol: str
    species: str
    assay_timepoint: str
    assay_units: str = "log2_half_life_fold_change"
    cell_context: str = ""
    perturbation_type: str = "KO_vs_WT"
    notes: str = ""

    def __post_init__(self) -> None:
        for fname in ("study_accession", "regulator_symbol", "species", "assay_timepoint", "assay_units"):
            if not str(getattr(self, fname)).strip():
                raise ValueError(f"ExternalAUBPStudySpec.{fname} must be a non-empty string.")


GSE157052_ELAVL1_STUDY = ExternalAUBPStudySpec(
    study_accession="GSE157052",
    regulator_symbol="ELAVL1",
    species="human",
    assay_timepoint="steady_state",
    assay_units="log2_half_life_fold_change",
    cell_context="THP-1",
    perturbation_type="KO_vs_WT",
    notes="Human THP-1 ELAVL1/HuR KO vs WT empirical mRNA half-life benchmark.",
)

DATASET_EV2_TTP_3H_STUDY = ExternalAUBPStudySpec(
    study_accession="Dataset_EV2",
    regulator_symbol="ZFP36",
    species="mouse",
    assay_timepoint="3h",
    assay_units="log2_half_life_fold_change",
    cell_context="BMDM_LPS",
    perturbation_type="KO_vs_WT",
    notes="Mouse BMDM TTP/Zfp36 KO vs WT 3h LPS-stimulated mRNA stability assay (kept separate from 6h).",
)

DATASET_EV2_TTP_6H_STUDY = ExternalAUBPStudySpec(
    study_accession="Dataset_EV2",
    regulator_symbol="ZFP36",
    species="mouse",
    assay_timepoint="6h",
    assay_units="log2_half_life_fold_change",
    cell_context="BMDM_LPS",
    perturbation_type="KO_vs_WT",
    notes="Mouse BMDM TTP/Zfp36 KO vs WT 6h LPS-stimulated mRNA stability assay (kept separate from 3h).",
)

CANONICAL_AUBP_STUDY_SPECS: dict[str, ExternalAUBPStudySpec] = {
    "GSE157052_ELAVL1": GSE157052_ELAVL1_STUDY,
    "Dataset_EV2_TTP_3h": DATASET_EV2_TTP_3H_STUDY,
    "Dataset_EV2_TTP_6h": DATASET_EV2_TTP_6H_STUDY,
}


def _normalize_accession_tuple(values: Iterable[str], *, field_name: str) -> tuple[str, ...]:
    cleaned: list[str] = []
    for raw in values:
        tok = str(raw).strip()
        if not tok:
            raise ValueError(f"{field_name} cannot contain empty accession entries.")
        if tok not in cleaned:
            cleaned.append(tok)
    return tuple(cleaned)


@dataclass(frozen=True)
class CalibrationProvenanceManifest:
    """Pinned training, calibration, feature-source, and reused-source provenance manifest."""

    manifest_id: str
    revision: str
    training_accessions: tuple[str, ...] = ()
    calibration_accessions: tuple[str, ...] = ()
    feature_source_accessions: tuple[str, ...] = ()
    reused_source_accessions: tuple[str, ...] = ()
    canonical_series_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mid = str(self.manifest_id).strip()
        rev = str(self.revision).strip()
        if not mid or not rev:
            raise ValueError("CalibrationProvenanceManifest manifest_id and revision must be non-empty.")
        object.__setattr__(self, "manifest_id", mid)
        object.__setattr__(self, "revision", rev)
        object.__setattr__(
            self,
            "training_accessions",
            _normalize_accession_tuple(self.training_accessions, field_name="training_accessions"),
        )
        object.__setattr__(
            self,
            "calibration_accessions",
            _normalize_accession_tuple(self.calibration_accessions, field_name="calibration_accessions"),
        )
        object.__setattr__(
            self,
            "feature_source_accessions",
            _normalize_accession_tuple(self.feature_source_accessions, field_name="feature_source_accessions"),
        )
        object.__setattr__(
            self,
            "reused_source_accessions",
            _normalize_accession_tuple(self.reused_source_accessions, field_name="reused_source_accessions"),
        )
        norm_aliases: dict[str, tuple[str, ...]] = {}
        for canon_raw, vals_raw in (self.canonical_series_aliases or {}).items():
            canon = str(canon_raw).strip().upper()
            if not canon:
                raise ValueError("canonical_series_aliases keys must be non-empty strings.")
            if isinstance(vals_raw, str):
                vals_iter: Iterable[str] = (vals_raw,)
            else:
                vals_iter = vals_raw
            norm_vals = tuple(
                dict.fromkeys(
                    str(v).strip().upper()
                    for v in vals_iter
                    if str(v).strip()
                )
            )
            if not norm_vals:
                raise ValueError(f"canonical_series_aliases[{canon_raw!r}] must contain at least one alias.")
            norm_aliases[canon] = norm_vals
        object.__setattr__(self, "canonical_series_aliases", norm_aliases)

    @property
    def has_complete_buckets(self) -> bool:
        return bool(
            self.training_accessions and self.calibration_accessions and self.feature_source_accessions
        )

    def all_accessions(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                self.training_accessions
                + self.calibration_accessions
                + self.feature_source_accessions
                + self.reused_source_accessions
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "revision": self.revision,
            "training_accessions": list(self.training_accessions),
            "calibration_accessions": list(self.calibration_accessions),
            "feature_source_accessions": list(self.feature_source_accessions),
            "reused_source_accessions": list(self.reused_source_accessions),
            "canonical_series_aliases": {k: list(v) for k, v in self.canonical_series_aliases.items()},
        }


def _normalize_taxon_id(species_or_taxon: str | int | None) -> str | None:
    if species_or_taxon is None:
        return None
    if isinstance(species_or_taxon, float) and np.isnan(species_or_taxon):
        return None
    txt = str(species_or_taxon).strip().lower()
    if not txt or txt in {"nan", "none", "null"}:
        return None
    for prefix in ("ncbi_taxon:", "ncbitaxon:", "taxon:", "ncbi:", "txid"):
        if txt.startswith(prefix):
            txt = txt[len(prefix) :].strip()
    if txt in _HUMAN_TAXON_TOKENS:
        return "9606"
    if txt in _MOUSE_TAXON_TOKENS:
        return "10090"
    return txt


def _normalize_assembly_token(assembly: str | None) -> str | None:
    if assembly is None:
        return None
    if isinstance(assembly, float) and np.isnan(assembly):
        return None
    txt = str(assembly).strip().lower()
    if not txt or txt in {"nan", "none", "null"}:
        return None
    return _ASSEMBLY_SYNONYMS.get(txt, txt)


def _split_and_normalize_assembly(
    assembly: str | None,
    *,
    explicit_source_assembly: str | None = None,
    explicit_target_assembly: str | None = None,
) -> tuple[str | None, str | None]:
    src = _normalize_assembly_token(explicit_source_assembly)
    tgt = _normalize_assembly_token(explicit_target_assembly)
    if assembly is not None:
        raw = str(assembly).strip()
        if "->" in raw:
            parts = raw.split("->", 1)
            if src is None:
                src = _normalize_assembly_token(parts[0])
            if tgt is None:
                tgt = _normalize_assembly_token(parts[1])
        elif tgt is None:
            tgt = _normalize_assembly_token(raw)
    return src, tgt


@dataclass(frozen=True)
class VersionedOrthologyMap:
    """Explicit versioned cross-species orthology map for projected CLIP evaluation arms."""

    map_id: str
    version: str
    source_taxon_id: str
    target_taxon_id: str
    source_assembly: str
    target_assembly: str
    regulator_pairs: dict[str, tuple[str, ...]]
    gene_pairs: dict[str, tuple[str, ...]]
    allow_many_to_many: bool = False

    def __post_init__(self) -> None:
        mid = str(self.map_id).strip()
        ver = str(self.version).strip()
        if not mid or not ver:
            raise ValueError("VersionedOrthologyMap map_id and version must be non-empty strings.")
        src_tax = _normalize_taxon_id(self.source_taxon_id)
        tgt_tax = _normalize_taxon_id(self.target_taxon_id)
        src_asm = _normalize_assembly_token(self.source_assembly)
        tgt_asm = _normalize_assembly_token(self.target_assembly)
        if not src_tax or not tgt_tax or not src_asm or not tgt_asm:
            raise ValueError("VersionedOrthologyMap taxon IDs and assemblies must be non-empty.")

        def _norm_pairs(mapping: Mapping[str, Any], name: str) -> dict[str, tuple[str, ...]]:
            out: dict[str, tuple[str, ...]] = {}
            for k_raw, v_raw in mapping.items():
                k = str(k_raw).strip()
                if not k:
                    raise ValueError(f"VersionedOrthologyMap.{name} contains an empty source ID.")
                if isinstance(v_raw, str):
                    vals = (v_raw.strip(),)
                else:
                    vals = tuple(dict.fromkeys(str(v).strip() for v in v_raw))
                if not vals or any(not v for v in vals):
                    raise ValueError(f"VersionedOrthologyMap.{name}[{k_raw!r}] must contain non-empty target IDs.")
                if not self.allow_many_to_many and len(vals) > 1:
                    raise ValueError(
                        f"VersionedOrthologyMap.{name}[{k_raw!r}] maps to multiple targets {vals} "
                        "while allow_many_to_many=False."
                    )
                out[k] = vals
            return out

        object.__setattr__(self, "map_id", mid)
        object.__setattr__(self, "version", ver)
        object.__setattr__(self, "source_taxon_id", src_tax)
        object.__setattr__(self, "target_taxon_id", tgt_tax)
        object.__setattr__(self, "source_assembly", src_asm)
        object.__setattr__(self, "target_assembly", tgt_asm)
        object.__setattr__(self, "regulator_pairs", _norm_pairs(self.regulator_pairs, "regulator_pairs"))
        object.__setattr__(self, "gene_pairs", _norm_pairs(self.gene_pairs, "gene_pairs"))

    @classmethod
    def from_curated_bridge(
        cls,
        bridge: OrthologBridge | None = None,
        *,
        source_species: str = "mouse",
        target_species: str = "human",
        source_assembly: str = "mm10",
        target_assembly: str = "hg38",
        map_id: str = "curated_ortholog_bridge",
        version: str = "grcm38_grch38_v1",
        use_ensembl_ids: bool = False,
    ) -> VersionedOrthologyMap:
        active = bridge if bridge is not None else OrthologBridge(CURATED_ORTHOLOG_RECORDS)
        src_tax = _normalize_taxon_id(source_species)
        tgt_tax = _normalize_taxon_id(target_species)
        if src_tax == "10090" and tgt_tax == "9606":
            src_sym_attr, tgt_sym_attr = "mouse_symbol", "human_symbol"
            src_ens_attr, tgt_ens_attr = "mouse_ensembl_id", "human_ensembl_id"
        elif src_tax == "9606" and tgt_tax == "10090":
            src_sym_attr, tgt_sym_attr = "human_symbol", "mouse_symbol"
            src_ens_attr, tgt_ens_attr = "human_ensembl_id", "mouse_ensembl_id"
        else:
            raise ValueError(
                f"from_curated_bridge supports only mouse<->human; got {source_species!r} -> {target_species!r}."
            )
        pairs: dict[str, tuple[str, ...]] = {}
        for rec in active.records:
            if rec.homology_type != "one2one":
                continue
            sk = getattr(rec, src_ens_attr if use_ensembl_ids else src_sym_attr)
            tk = getattr(rec, tgt_ens_attr if use_ensembl_ids else tgt_sym_attr)
            if sk and tk:
                pairs[str(sk)] = (str(tk),)
        return cls(
            map_id=map_id,
            version=version,
            source_taxon_id=source_species,
            target_taxon_id=target_species,
            source_assembly=source_assembly,
            target_assembly=target_assembly,
            regulator_pairs=pairs,
            gene_pairs=pairs,
            allow_many_to_many=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_id": self.map_id,
            "version": self.version,
            "source_taxon_id": self.source_taxon_id,
            "target_taxon_id": self.target_taxon_id,
            "source_assembly": self.source_assembly,
            "target_assembly": self.target_assembly,
            "n_regulator_pairs": len(self.regulator_pairs),
            "n_gene_pairs": len(self.gene_pairs),
            "allow_many_to_many": self.allow_many_to_many,
        }


@dataclass(frozen=True)
class ExternalAUBPStabilityResult:
    """Empirical AUBP half-life benchmark result paired against the zero-effect baseline."""

    study_accession: str
    regulator_symbol: str
    species: str
    assay_timepoint: str
    assay_units: str
    prediction_units_input: str
    applied_unit_scale: float
    n_observed_genes: int
    n_genes_evaluated: int
    coverage_fraction: float
    mae: float
    zero_effect_mae: float
    mae_improvement_vs_zero: float
    delta_mae: float
    delta_mae_ci_95: tuple[float, float]
    sign_accuracy: float
    zero_effect_sign_accuracy: float
    n_nonzero_sign_genes: int
    pearson_r: float
    spearman_r: float
    calibration_holdout_verified: bool
    calibration_holdout_status: str = "unverified_unknown_provenance"
    provenance_manifest_id: str | None = None
    provenance_manifest_revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["delta_mae_ci_95"] = list(self.delta_mae_ci_95)
        return out


@dataclass(frozen=True)
class LiftoverAuditSummary:
    """Interval-conserving audit summary for cross-assembly genomic coordinate liftover."""

    source_assembly: str
    target_assembly: str
    strand_aware: bool
    n_total_intervals: int
    n_mapped: int
    n_ambiguous: int
    n_dropped: int
    mapped_fraction: float = field(init=False)

    def __post_init__(self) -> None:
        if not str(self.source_assembly).strip() or not str(self.target_assembly).strip():
            raise ValueError("source_assembly and target_assembly must be non-empty strings.")
        counts = (self.n_total_intervals, self.n_mapped, self.n_ambiguous, self.n_dropped)
        if any(c < 0 for c in counts):
            raise ValueError(f"Liftover interval counts must be non-negative, got {counts}.")
        if self.n_mapped + self.n_ambiguous + self.n_dropped != self.n_total_intervals:
            raise ValueError(
                "Liftover interval conservation violated: "
                f"n_mapped ({self.n_mapped}) + n_ambiguous ({self.n_ambiguous}) + n_dropped ({self.n_dropped}) "
                f"!= n_total_intervals ({self.n_total_intervals})."
            )
        frac = float(self.n_mapped / self.n_total_intervals) if self.n_total_intervals > 0 else 0.0
        object.__setattr__(self, "mapped_fraction", frac)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AblationArmMetrics:
    """Held-out evaluation metrics for a single prior ablation arm."""

    arm_name: str
    n_edges: int
    auroc: float
    auprc: float
    spearman_r: float
    mean_target_coverage: float


@dataclass(frozen=True)
class CLIPPriorAblationResult:
    """Comparative evaluation of motif-only vs motif+CLIP vs degree-matched permutation."""

    held_out_study_accession: str
    target_mode: str
    n_targets: int
    n_positives: int
    n_motif_edges: int
    n_clip_edges: int
    n_permutations: int
    motif_only: AblationArmMetrics
    motif_plus_clip: AblationArmMetrics
    degree_matched_permutation: AblationArmMetrics
    delta_auroc_clip_vs_motif: float
    delta_auprc_clip_vs_motif: float
    delta_spearman_clip_vs_motif: float
    delta_auroc_clip_vs_perm: float
    delta_auprc_clip_vs_perm: float
    delta_spearman_clip_vs_perm: float
    paired_delta_ci_95: dict[str, tuple[float, float]]
    degree_matching_verified: bool
    edge_provenance_summary: dict[str, Any]
    liftover_audit: LiftoverAuditSummary | None = None
    cross_species_motif_plus_clip: AblationArmMetrics | None = None
    cross_species_orthology_summary: dict[str, Any] | None = None
    resampling_unit: str = "gene"
    n_resampling_units: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "held_out_study_accession": self.held_out_study_accession,
            "target_mode": self.target_mode,
            "n_targets": self.n_targets,
            "n_positives": self.n_positives,
            "n_motif_edges": self.n_motif_edges,
            "n_clip_edges": self.n_clip_edges,
            "n_permutations": self.n_permutations,
            "motif_only": asdict(self.motif_only),
            "motif_plus_clip": asdict(self.motif_plus_clip),
            "degree_matched_permutation": asdict(self.degree_matched_permutation),
            "cross_species_motif_plus_clip": asdict(self.cross_species_motif_plus_clip)
            if self.cross_species_motif_plus_clip is not None
            else None,
            "cross_species_orthology_summary": self.cross_species_orthology_summary,
            "resampling_unit": self.resampling_unit,
            "n_resampling_units": self.n_resampling_units,
            "delta_auroc_clip_vs_motif": self.delta_auroc_clip_vs_motif,
            "delta_auprc_clip_vs_motif": self.delta_auprc_clip_vs_motif,
            "delta_spearman_clip_vs_motif": self.delta_spearman_clip_vs_motif,
            "delta_auroc_clip_vs_perm": self.delta_auroc_clip_vs_perm,
            "delta_auprc_clip_vs_perm": self.delta_auprc_clip_vs_perm,
            "delta_spearman_clip_vs_perm": self.delta_spearman_clip_vs_perm,
            "paired_delta_ci_95": {k: list(v) for k, v in self.paired_delta_ci_95.items()},
            "degree_matching_verified": self.degree_matching_verified,
            "edge_provenance_summary": self.edge_provenance_summary,
            "liftover_audit": self.liftover_audit.to_dict() if self.liftover_audit is not None else None,
        }


def _pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt((xc * xc).sum() * (yc * yc).sum()))
    return float((xc * yc).sum() / denom) if denom > 1e-12 else 0.0


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rx = rankdata(x, method="average").astype(np.float64)
    ry = rankdata(y, method="average").astype(np.float64)
    return _pearson_1d(rx, ry)


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative target.")
    ranks = rankdata(scores, method="average").astype(np.float64)
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _binary_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUPRC requires at least one positive and one negative target.")
    # Group exact score ties together in descending order so AUPRC is tie-order invariant.
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y_true[order]
    distinct_idx = np.where(np.diff(sorted_scores))[0]
    threshold_ends = np.r_[distinct_idx, sorted_y.size - 1]
    tp_cum = np.cumsum(sorted_y, dtype=np.float64)[threshold_ends]
    fp_cum = (threshold_ends + 1).astype(np.float64) - tp_cum
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / float(n_pos)
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def _normalize_study_token(accession: str) -> str:
    return str(accession).strip().upper()


def _build_accession_alias_lookup(
    extra_aliases: Mapping[str, Iterable[str] | str] | None = None,
) -> dict[str, str]:
    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(canon: str, alias: str) -> None:
        rc = _find(canon)
        ra = _find(alias)
        if rc == ra:
            return
        # Prefer built-in canonical series keys as roots for deterministic reporting.
        if ra in DEFAULT_CANONICAL_SERIES_ALIASES and rc not in DEFAULT_CANONICAL_SERIES_ALIASES:
            parent[rc] = ra
        else:
            parent[ra] = rc

    for canon, aliases in DEFAULT_CANONICAL_SERIES_ALIASES.items():
        c_norm = _normalize_study_token(canon)
        _find(c_norm)
        for a in aliases:
            a_norm = _normalize_study_token(a)
            if a_norm:
                _union(c_norm, a_norm)

    if extra_aliases:
        for canon, aliases_raw in extra_aliases.items():
            c_norm = _normalize_study_token(canon)
            if not c_norm:
                continue
            _find(c_norm)
            vals = (aliases_raw,) if isinstance(aliases_raw, str) else aliases_raw
            for a in vals:
                a_norm = _normalize_study_token(a)
                if a_norm:
                    _union(c_norm, a_norm)

    return {tok: _find(tok) for tok in parent}


def _canonicalize_accession(
    accession: str,
    alias_lookup: Mapping[str, str] | None = None,
) -> str:
    lookup = alias_lookup if alias_lookup is not None else _build_accession_alias_lookup()
    norm = _normalize_study_token(accession)
    if not norm:
        return ""
    base = norm.split(":", 1)[0]
    if norm in lookup:
        return lookup[norm]
    if base in lookup:
        return lookup[base]
    # Check delimiter-bounded alias prefixes (e.g. GSM4751731_rep2 -> GSM4751731 -> GSE157052).
    for candidate in sorted(lookup.keys(), key=len, reverse=True):
        if any(base.startswith(f"{candidate}{sep}") for sep in _ACCESSION_DELIMITERS):
            return lookup[candidate]
    return base


def _studies_overlap(
    study_accession: str,
    calibration_studies: Sequence[str],
    *,
    alias_lookup: Mapping[str, str] | None = None,
) -> str | None:
    lookup = alias_lookup if alias_lookup is not None else _build_accession_alias_lookup()
    target_norm = _normalize_study_token(study_accession)
    target_base = target_norm.split(":", 1)[0]
    target_canon = _canonicalize_accession(study_accession, lookup)
    for cal in calibration_studies:
        cal_norm = _normalize_study_token(cal)
        if not cal_norm:
            continue
        cal_base = cal_norm.split(":", 1)[0]
        cal_canon = _canonicalize_accession(cal, lookup)
        if target_canon and cal_canon and target_canon == cal_canon:
            return str(cal)
        if target_norm == cal_norm or target_base == cal_base:
            return str(cal)
        if any(
            target_base.startswith(f"{cal_base}{sep}") or cal_base.startswith(f"{target_base}{sep}")
            for sep in _ACCESSION_DELIMITERS
        ):
            return str(cal)
    return None


def _resolve_unit_scale(
    prediction_units: str,
    assay_units: str,
    unit_scale: float | None,
) -> float:
    pred_norm = str(prediction_units).strip().lower()
    assay_norm = str(assay_units).strip().lower()
    if not pred_norm or not assay_norm:
        raise ValueError("prediction_units and assay_units must be non-empty strings.")

    if pred_norm == assay_norm:
        if unit_scale is None:
            return 1.0
        scale = float(unit_scale)
        if not np.isfinite(scale) or scale == 0.0:
            raise ValueError("unit_scale must be finite and non-zero.")
        return scale

    pair = (pred_norm, assay_norm)
    if pair not in _COMPATIBLE_UNIT_CONVERSION_SCALES:
        raise ValueError(
            f"Incompatible units: prediction_units={prediction_units!r} cannot be converted to "
            f"assay_units={assay_units!r}."
        )
    if unit_scale is None:
        raise ValueError(
            f"Silent unit conversion from {prediction_units!r} to {assay_units!r} is prohibited; "
            "declare an explicit validated `unit_scale`."
        )
    scale = float(unit_scale)
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError("unit_scale must be finite and non-zero.")
    expected = _COMPATIBLE_UNIT_CONVERSION_SCALES[pair]
    if abs(scale - expected) > 0.05 * abs(expected):
        raise ValueError(
            f"Declared unit_scale={scale} is inconsistent with conversion {prediction_units!r} -> "
            f"{assay_units!r} (expected ~{expected:.6f})."
        )
    return scale


def _extract_gene_value_map(
    values: Mapping[str, float] | pd.DataFrame,
    *,
    gene_col: str,
    value_col: str,
    label: str,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(values, pd.DataFrame):
        if gene_col not in values.columns or value_col not in values.columns:
            raise ValueError(
                f"{label} DataFrame must contain columns {gene_col!r} and {value_col!r}; "
                f"found {list(values.columns)}."
            )
        for g_raw, v_raw in zip(values[gene_col], values[value_col]):
            g = str(g_raw).strip()
            v = float(v_raw)
            if g and np.isfinite(v):
                out[g] = v
    elif isinstance(values, Mapping):
        for g_raw, v_raw in values.items():
            g = str(g_raw).strip()
            v = float(v_raw)
            if g and np.isfinite(v):
                out[g] = v
    else:
        raise TypeError(f"{label} must be a Mapping[str, float] or pandas DataFrame.")
    return out


def evaluate_external_aubp_stability_benchmark(
    study_spec: ExternalAUBPStudySpec,
    observed_targets: Mapping[str, float] | pd.DataFrame,
    predicted_effects: Mapping[str, float] | pd.DataFrame,
    *,
    prediction_units: str = "log2_half_life_fold_change",
    unit_scale: float | None = None,
    calibration_provenance_studies: Sequence[str] | None = None,
    provenance_manifest: CalibrationProvenanceManifest | None = None,
    require_verified_holdout: bool = True,
    min_abs_observed_effect: float = 1e-6,
    n_bootstrap: int = 500,
    seed: int = 42,
    observed_gene_col: str = "gene_symbol",
    observed_value_col: str = "log2_half_life_fold_change",
    predicted_gene_col: str = "gene_symbol",
    predicted_value_col: str = "predicted_effect",
) -> ExternalAUBPStabilityResult:
    """Evaluate predicted mRNA stability effects against empirical KO/WT half-life fold changes.

    `delta_mae_ci_95` reports the 95% paired bootstrap confidence interval for `mae - zero_effect_mae`
    over the exact overlapping gene set (negative values indicate lower error than `zero_effect`).
    """
    alias_lookup = _build_accession_alias_lookup(
        provenance_manifest.canonical_series_aliases if provenance_manifest is not None else None
    )
    declared_studies = tuple(
        str(s).strip() for s in (calibration_provenance_studies or ()) if str(s).strip()
    )
    manifest_accessions = provenance_manifest.all_accessions() if provenance_manifest is not None else ()
    all_provenance_entries = tuple(dict.fromkeys(declared_studies + manifest_accessions))

    leaked = _studies_overlap(
        study_spec.study_accession,
        all_provenance_entries,
        alias_lookup=alias_lookup,
    )
    if leaked is not None:
        raise ValueError(
            f"Calibration holdout violation: held-out study {study_spec.study_accession!r} "
            f"(canonical={_canonicalize_accession(study_spec.study_accession, alias_lookup)!r}) "
            f"overlaps provenance entry {leaked!r} "
            f"(canonical={_canonicalize_accession(leaked, alias_lookup)!r})."
        )

    if provenance_manifest is not None:
        if provenance_manifest.has_complete_buckets:
            holdout_verified = True
            holdout_status = "verified_manifest"
        elif all_provenance_entries:
            holdout_verified = False
            holdout_status = "unverified_incomplete_manifest"
        else:
            holdout_verified = False
            holdout_status = "unverified_unknown_provenance"
    elif all_provenance_entries:
        holdout_verified = False
        holdout_status = "unverified_missing_manifest"
    else:
        holdout_verified = False
        holdout_status = "unverified_unknown_provenance"

    if not holdout_verified and require_verified_holdout:
        raise ValueError(
            f"Empirical calibration holdout is unverified ({holdout_status}) for study "
            f"{study_spec.study_accession!r}. Supply a pinned CalibrationProvenanceManifest with "
            "non-empty training_accessions, calibration_accessions, and feature_source_accessions "
            "(or pass require_verified_holdout=False to return an explicitly unverified result)."
        )

    applied_scale = _resolve_unit_scale(prediction_units, study_spec.assay_units, unit_scale)

    obs_map = _extract_gene_value_map(
        observed_targets, gene_col=observed_gene_col, value_col=observed_value_col, label="observed_targets"
    )
    if not obs_map:
        raise ValueError("observed_targets contains zero finite gene measurements.")

    pred_map = _extract_gene_value_map(
        predicted_effects, gene_col=predicted_gene_col, value_col=predicted_value_col, label="predicted_effects"
    )
    eval_genes = sorted(set(obs_map.keys()) & set(pred_map.keys()))
    if not eval_genes:
        raise ValueError("Zero overlapping finite genes between observed_targets and predicted_effects.")

    y = np.array([obs_map[g] for g in eval_genes], dtype=np.float64)
    p = np.array([pred_map[g] * applied_scale for g in eval_genes], dtype=np.float64)
    z = np.zeros_like(y, dtype=np.float64)

    abs_err_model = np.abs(y - p)
    abs_err_zero = np.abs(y - z)
    mae = float(np.mean(abs_err_model))
    zero_mae = float(np.mean(abs_err_zero))
    delta_mae_arr = abs_err_model - abs_err_zero
    delta_mae = float(np.mean(delta_mae_arr))

    rng = np.random.default_rng(int(seed))
    if y.size >= 2 and int(n_bootstrap) > 0:
        idx = rng.integers(0, y.size, size=(int(n_bootstrap), y.size))
        boot_delta = delta_mae_arr[idx].mean(axis=1)
        delta_ci = (float(np.percentile(boot_delta, 2.5)), float(np.percentile(boot_delta, 97.5)))
    else:
        delta_ci = (delta_mae, delta_mae)

    nz_mask = np.abs(y) > float(min_abs_observed_effect)
    n_nz = int(nz_mask.sum())
    if n_nz > 0:
        sign_acc = float(np.mean(np.sign(p[nz_mask]) == np.sign(y[nz_mask])))
        zero_sign_acc = float(np.mean(np.sign(z[nz_mask]) == np.sign(y[nz_mask])))
    else:
        sign_acc = float(np.mean(np.sign(p) == np.sign(y)))
        zero_sign_acc = float(np.mean(np.sign(z) == np.sign(y)))

    return ExternalAUBPStabilityResult(
        study_accession=study_spec.study_accession,
        regulator_symbol=study_spec.regulator_symbol,
        species=study_spec.species,
        assay_timepoint=study_spec.assay_timepoint,
        assay_units=study_spec.assay_units,
        prediction_units_input=str(prediction_units),
        applied_unit_scale=applied_scale,
        n_observed_genes=len(obs_map),
        n_genes_evaluated=len(eval_genes),
        coverage_fraction=float(len(eval_genes) / len(obs_map)),
        mae=mae,
        zero_effect_mae=zero_mae,
        mae_improvement_vs_zero=float(zero_mae - mae),
        delta_mae=delta_mae,
        delta_mae_ci_95=delta_ci,
        sign_accuracy=sign_acc,
        zero_effect_sign_accuracy=zero_sign_acc,
        n_nonzero_sign_genes=n_nz,
        pearson_r=_pearson_1d(y, p),
        spearman_r=_spearman_1d(y, p),
        calibration_holdout_verified=holdout_verified,
        calibration_holdout_status=holdout_status,
        provenance_manifest_id=provenance_manifest.manifest_id if provenance_manifest is not None else None,
        provenance_manifest_revision=provenance_manifest.revision if provenance_manifest is not None else None,
    )


def evaluate_mouse_ttp_timepoints_separately(
    observed_3h: Mapping[str, float] | pd.DataFrame,
    observed_6h: Mapping[str, float] | pd.DataFrame,
    predicted_3h: Mapping[str, float] | pd.DataFrame,
    predicted_6h: Mapping[str, float] | pd.DataFrame | None = None,
    *,
    spec_3h: ExternalAUBPStudySpec = DATASET_EV2_TTP_3H_STUDY,
    spec_6h: ExternalAUBPStudySpec = DATASET_EV2_TTP_6H_STUDY,
    prediction_units: str = "log2_half_life_fold_change",
    unit_scale: float | None = None,
    calibration_provenance_studies: Sequence[str] | None = None,
    provenance_manifest: CalibrationProvenanceManifest | None = None,
    require_verified_holdout: bool = True,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, ExternalAUBPStabilityResult]:
    """Score Dataset_EV2 mouse BMDM TTP KO/WT 3h and 6h assays strictly separately."""
    tp3 = spec_3h.assay_timepoint.strip().lower()
    tp6 = spec_6h.assay_timepoint.strip().lower()
    if tp3 == tp6 or "pool" in tp3 or "pool" in tp6:
        raise ValueError(
            f"3h and 6h Dataset_EV2 assays must remain distinct timepoints; got {tp3!r} and {tp6!r}."
        )
    if tp3 != "3h" or tp6 != "6h":
        raise ValueError(
            f"Expected assay_timepoint '3h' and '6h' for Dataset_EV2 evaluation, got {tp3!r} and {tp6!r}."
        )

    pred_6h_resolved = predicted_6h if predicted_6h is not None else predicted_3h
    res_3h = evaluate_external_aubp_stability_benchmark(
        spec_3h,
        observed_3h,
        predicted_3h,
        prediction_units=prediction_units,
        unit_scale=unit_scale,
        calibration_provenance_studies=calibration_provenance_studies,
        provenance_manifest=provenance_manifest,
        require_verified_holdout=require_verified_holdout,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    res_6h = evaluate_external_aubp_stability_benchmark(
        spec_6h,
        observed_6h,
        pred_6h_resolved,
        prediction_units=prediction_units,
        unit_scale=unit_scale,
        calibration_provenance_studies=calibration_provenance_studies,
        provenance_manifest=provenance_manifest,
        require_verified_holdout=require_verified_holdout,
        n_bootstrap=n_bootstrap,
        seed=seed + 1,
    )
    return {"3h": res_3h, "6h": res_6h}


def audit_liftover_intervals(
    intervals: Sequence[Mapping[str, Any]],
    *,
    source_assembly: str = "mm9",
    target_assembly: str = "mm10",
    strand_aware: bool = True,
) -> LiftoverAuditSummary:
    """Audit genomic liftover records and enforce mapped + ambiguous + dropped == total."""
    n_mapped = 0
    n_ambiguous = 0
    n_dropped = 0
    for idx, rec in enumerate(intervals):
        status = rec.get("status")
        if status is not None:
            st = str(status).strip().lower()
            if st == "mapped":
                if strand_aware:
                    src_strand = rec.get("source_strand")
                    tgt_strand = rec.get("target_strand")
                    if src_strand is not None and str(src_strand).strip() not in {"+", "-"}:
                        n_ambiguous += 1
                        continue
                    if tgt_strand is not None and str(tgt_strand).strip() not in {"+", "-"}:
                        n_ambiguous += 1
                        continue
                    if src_strand is not None and tgt_strand is None:
                        n_ambiguous += 1
                        continue
                n_mapped += 1
            elif st == "ambiguous":
                n_ambiguous += 1
            elif st == "dropped":
                n_dropped += 1
            else:
                raise ValueError(f"Unrecognized liftover status {status!r} at interval {idx}.")
            continue

        n_hits = rec.get("n_target_hits")
        if n_hits is not None:
            hits = int(n_hits)
            if hits <= 0:
                n_dropped += 1
            elif hits > 1:
                n_ambiguous += 1
            else:
                if strand_aware and str(rec.get("target_strand", "")).strip() not in {"+", "-"}:
                    n_ambiguous += 1
                else:
                    n_mapped += 1
            continue

        has_coords = (
            rec.get("target_chrom") is not None
            and rec.get("target_start") is not None
            and rec.get("target_end") is not None
        )
        if not has_coords:
            n_dropped += 1
        elif strand_aware and str(rec.get("target_strand", "")).strip() not in {"+", "-"}:
            n_ambiguous += 1
        else:
            n_mapped += 1

    return LiftoverAuditSummary(
        source_assembly=source_assembly,
        target_assembly=target_assembly,
        strand_aware=strand_aware,
        n_total_intervals=len(intervals),
        n_mapped=n_mapped,
        n_ambiguous=n_ambiguous,
        n_dropped=n_dropped,
    )


TypedJoinKey = tuple[str, str, str, str]  # (taxon_id, effective_assembly, regulator_id, gene_id)


@dataclass(frozen=True)
class _NormalizedPriorEdge:
    regulator: str
    gene: str
    regulator_id: str
    gene_id: str
    weight: float
    evidence_tier: str
    is_experimental: bool
    assay: str | None = None
    species: str | None = None
    taxon_id: str | None = None
    assembly: str | None = None
    source_assembly: str | None = None
    effective_assembly: str | None = None
    accession: str | None = None
    context: str | None = None
    liftover_status: str = "native"
    liftover_status_explicit: bool = False


@dataclass(frozen=True)
class _NormalizedTargetRecord:
    taxon_id: str
    effective_assembly: str
    regulator_id: str
    gene_id: str
    regulator_symbol: str
    gene_symbol: str
    context: str | None
    value: float
    resampling_group: str | None = None

    @property
    def key(self) -> TypedJoinKey:
        return (self.taxon_id, self.effective_assembly, self.regulator_id, self.gene_id)


def _clean_optional_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, float) and np.isnan(val):
        return None
    txt = str(val).strip()
    if not txt or txt.lower() in {"nan", "none", "null"}:
        return None
    return txt


def _extract_weight(rec: Mapping[str, Any]) -> float:
    for key in ("weight", "score", "prior_score", "sequence_or_cis_prior"):
        if key in rec and rec[key] is not None:
            val = float(rec[key])
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Edge {key} must be finite and non-negative, got {val}.")
            return val
    return 1.0


def _validate_and_normalize_edge_record(rec: Mapping[str, Any], idx: int) -> _NormalizedPriorEdge:
    reg = _clean_optional_str(rec.get("regulator") or rec.get("regulator_symbol") or rec.get("src"))
    gene = _clean_optional_str(rec.get("gene") or rec.get("gene_symbol") or rec.get("dst"))
    reg_id = _clean_optional_str(
        rec.get("regulator_id") or rec.get("regulator_ensembl_id") or rec.get("src_id")
    ) or reg
    gene_id = _clean_optional_str(
        rec.get("gene_id") or rec.get("gene_ensembl_id") or rec.get("dst_id")
    ) or gene
    if not reg or not gene or not reg_id or not gene_id:
        raise ValueError(f"Edge at index {idx} must include non-empty 'regulator' and 'gene'.")

    tier = _clean_optional_str(rec.get("evidence_tier"))
    if tier is None:
        raise ValueError(f"Edge ({reg}, {gene}) at index {idx} is missing required 'evidence_tier'.")

    weight = _extract_weight(rec)
    tier_lower = tier.lower()

    raw_species = _clean_optional_str(rec.get("species"))
    raw_taxon = _clean_optional_str(rec.get("taxon_id"))
    taxon_id = _normalize_taxon_id(raw_taxon if raw_taxon is not None else raw_species)

    raw_assembly = _clean_optional_str(rec.get("assembly"))
    raw_src_asm = _clean_optional_str(rec.get("source_assembly"))
    raw_tgt_asm = _clean_optional_str(rec.get("target_assembly"))
    src_asm, eff_asm = _split_and_normalize_assembly(
        raw_assembly,
        explicit_source_assembly=raw_src_asm,
        explicit_target_assembly=raw_tgt_asm,
    )

    raw_lo = _clean_optional_str(rec.get("liftover_status") or rec.get("status"))
    if raw_lo is not None:
        lo_status = raw_lo.lower()
        if lo_status not in VALID_LIFTOVER_STATUSES:
            raise ValueError(
                f"Edge ({reg}, {gene}) at index {idx} has unrecognized liftover_status={raw_lo!r}; "
                f"expected one of {sorted(VALID_LIFTOVER_STATUSES)}."
            )
        lo_explicit = True
    elif src_asm is not None and eff_asm is not None and src_asm != eff_asm:
        lo_status = "mapped"
        lo_explicit = False
    else:
        lo_status = "native"
        lo_explicit = False

    if tier_lower == MOTIF_HEURISTIC_TIER:
        return _NormalizedPriorEdge(
            regulator=reg,
            gene=gene,
            regulator_id=reg_id,
            gene_id=gene_id,
            weight=weight,
            evidence_tier=MOTIF_HEURISTIC_TIER,
            is_experimental=False,
            assay=_clean_optional_str(rec.get("assay")),
            species=raw_species,
            taxon_id=taxon_id,
            assembly=raw_assembly,
            source_assembly=src_asm,
            effective_assembly=eff_asm,
            accession=_clean_optional_str(rec.get("accession")),
            context=_clean_optional_str(rec.get("context")),
            liftover_status=lo_status,
            liftover_status_explicit=lo_explicit,
        )

    if tier_lower not in EXPERIMENTAL_EDGE_TIERS:
        raise ValueError(
            f"Edge ({reg}, {gene}) has unrecognized evidence_tier={tier!r}; motif-only edges must carry "
            f"{MOTIF_HEURISTIC_TIER!r} and experimental edges must carry one of {sorted(EXPERIMENTAL_EDGE_TIERS)}."
        )

    provenance: dict[str, str] = {}
    missing_fields: list[str] = []
    for key in REQUIRED_EXPERIMENTAL_EDGE_FIELDS:
        val = _clean_optional_str(rec.get(key))
        if val is None:
            missing_fields.append(key)
        else:
            provenance[key] = val
    if missing_fields:
        raise ValueError(
            f"Experimental edge ({reg}, {gene}) missing required provenance metadata fields: {missing_fields}."
        )

    return _NormalizedPriorEdge(
        regulator=reg,
        gene=gene,
        regulator_id=reg_id,
        gene_id=gene_id,
        weight=weight,
        evidence_tier=tier_lower,
        is_experimental=True,
        assay=provenance["assay"],
        species=provenance["species"],
        taxon_id=taxon_id if taxon_id is not None else _normalize_taxon_id(provenance["species"]),
        assembly=provenance["assembly"],
        source_assembly=src_asm,
        effective_assembly=eff_asm,
        accession=provenance["accession"],
        context=provenance["context"],
        liftover_status=lo_status,
        liftover_status_explicit=lo_explicit,
    )


def _coerce_edges_to_records(
    edges: Sequence[Mapping[str, Any]] | pd.DataFrame | HeteroData,
) -> list[_NormalizedPriorEdge]:
    raw_records: list[Mapping[str, Any]] = []
    if isinstance(edges, HeteroData):
        etype = ("regulator", "candidate_regulation", "gene")
        if etype not in edges.edge_types:
            raise ValueError(f"HeteroData missing edge type {etype}.")
        store = edges[etype]
        ei = store.edge_index.detach().cpu().numpy()
        ea = store.edge_attr.detach().cpu().numpy() if hasattr(store, "edge_attr") else None
        reg_syms = list(
            getattr(edges["regulator"], "regulator_symbols", None)
            or getattr(edges["regulator"], "human_symbols", None)
            or getattr(edges["regulator"], "gene_symbols", None)
            or getattr(edges["regulator"], "node_ids", [])
        )
        gene_syms = list(
            getattr(edges["gene"], "gene_symbols", None) or getattr(edges["gene"], "node_ids", [])
        )
        reg_ids = list(getattr(edges["regulator"], "regulator_ids", None) or getattr(edges["regulator"], "node_ids", ()))
        gene_ids = list(getattr(edges["gene"], "gene_ids", None) or getattr(edges["gene"], "node_ids", ()))
        tier_labels = list(getattr(store, "evidence_tier_labels", ()))
        tier_ids = store.evidence_tier_id.detach().cpu().tolist() if hasattr(store, "evidence_tier_id") else []
        edge_meta = list(getattr(store, "edge_metadata", ()))

        for k in range(int(ei.shape[1])):
            meta = dict(edge_meta[k]) if k < len(edge_meta) else {}
            if "evidence_tier" not in meta:
                if k < len(tier_labels):
                    meta["evidence_tier"] = tier_labels[k]
                elif k < len(tier_ids):
                    meta["evidence_tier"] = ID_TO_EVIDENCE_TIER.get(int(tier_ids[k]), "unknown")
            for attr_name, key_name in (
                ("assays", "assay"),
                ("species", "species"),
                ("taxon_ids", "taxon_id"),
                ("assemblies", "assembly"),
                ("source_assemblies", "source_assembly"),
                ("target_assemblies", "target_assembly"),
                ("accessions", "accession"),
                ("contexts", "context"),
                ("liftover_statuses", "liftover_status"),
            ):
                attr_seq = getattr(store, attr_name, None)
                if key_name not in meta and attr_seq is not None and k < len(attr_seq):
                    meta[key_name] = attr_seq[k]
            si, di = int(ei[0, k]), int(ei[1, k])
            meta.setdefault("regulator", reg_syms[si])
            meta.setdefault("gene", gene_syms[di])
            if reg_ids and si < len(reg_ids):
                meta.setdefault("regulator_id", reg_ids[si])
            if gene_ids and di < len(gene_ids):
                meta.setdefault("gene_id", gene_ids[di])
            if ea is not None and "weight" not in meta:
                meta["weight"] = float(ea[k, 0])
            raw_records.append(meta)
    elif isinstance(edges, pd.DataFrame):
        raw_records = edges.to_dict(orient="records")
    else:
        raw_records = list(edges)

    return [_validate_and_normalize_edge_record(rec, idx) for idx, rec in enumerate(raw_records)]


def _collapse_bipartite_edges(edges: Sequence[_NormalizedPriorEdge]) -> dict[tuple[str, str], float]:
    weights: dict[tuple[str, str], float] = {}
    for edge in edges:
        key = (edge.regulator, edge.gene)
        weights[key] = weights.get(key, 0.0) + float(edge.weight)
    return weights


def degree_matched_permute_edges(
    edge_weights: Mapping[tuple[str, str], float],
    *,
    candidate_genes: Sequence[str] | None = None,
    seed: int = 42,
    n_swaps_multiplier: int = 25,
) -> tuple[dict[tuple[str, str], float], bool]:
    """Permute bipartite (regulator, gene) edges while matching per-regulator and per-gene node degrees."""
    if not edge_weights:
        return {}, True

    rng = np.random.default_rng(int(seed))
    pairs = list(edge_weights.keys())
    weights = [float(edge_weights[p]) for p in pairs]
    orig_reg_deg = Counter(r for r, _ in pairs)
    orig_gene_deg = Counter(g for _, g in pairs)

    unique_regs = sorted(orig_reg_deg.keys())
    unique_genes = sorted(orig_gene_deg.keys())

    # Multi-regulator bipartite double-edge swaps preserve exact per-regulator & per-gene degrees.
    if len(unique_regs) >= 2 and len(unique_genes) >= 2 and len(pairs) >= 2:
        edge_set = set(pairs)
        n_edges = len(pairs)
        n_swaps = max(int(n_swaps_multiplier) * n_edges, 200)
        for _ in range(n_swaps):
            i = int(rng.integers(0, n_edges))
            j = int(rng.integers(0, n_edges))
            if i == j:
                continue
            r1, g1 = pairs[i]
            r2, g2 = pairs[j]
            if r1 == r2 or g1 == g2:
                continue
            new_a = (r1, g2)
            new_b = (r2, g1)
            if new_a in edge_set or new_b in edge_set:
                continue
            edge_set.remove((r1, g1))
            edge_set.remove((r2, g2))
            edge_set.add(new_a)
            edge_set.add(new_b)
            pairs[i] = new_a
            pairs[j] = new_b

        perm_map = {pair: w for pair, w in zip(pairs, weights)}
        perm_reg_deg = Counter(r for r, _ in pairs)
        perm_gene_deg = Counter(g for _, g in pairs)
        verified = (perm_reg_deg == orig_reg_deg) and (perm_gene_deg == orig_gene_deg)
        return perm_map, bool(verified)

    # Single-regulator fallback: preserve regulator degree and gene degree distribution across gene universe.
    gene_pool = sorted(set(unique_genes) | (set(candidate_genes) if candidate_genes is not None else set()))
    reg = unique_regs[0]
    deg_r = orig_reg_deg[reg]
    if len(gene_pool) < deg_r:
        raise ValueError("Candidate gene pool is smaller than regulator degree.")
    chosen_genes = rng.choice(gene_pool, size=deg_r, replace=False).tolist()
    rng.shuffle(weights)
    perm_map = {(reg, str(g)): float(w) for g, w in zip(chosen_genes, weights)}
    perm_reg_deg = Counter(r for r, _ in perm_map.keys())
    perm_gene_deg_vals = sorted(Counter(g for _, g in perm_map.keys()).values())
    orig_gene_deg_vals = sorted(orig_gene_deg.values())
    verified = (perm_reg_deg == orig_reg_deg) and (perm_gene_deg_vals == orig_gene_deg_vals)
    return perm_map, bool(verified)


def _degree_matched_permute_typed_edges(
    edge_weights: Mapping[TypedJoinKey, float],
    *,
    candidate_genes_by_stratum: Mapping[tuple[str, str], Sequence[str]] | None = None,
    seed: int = 42,
    n_swaps_multiplier: int = 25,
) -> tuple[dict[TypedJoinKey, float], bool]:
    """Permute bipartite edges strictly within each (taxon_id, effective_assembly) stratum."""
    if not edge_weights:
        return {}, True

    by_stratum: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
    for (tax, asm, reg_id, gene_id), w in edge_weights.items():
        by_stratum.setdefault((tax, asm), {})[(reg_id, gene_id)] = float(w)

    out: dict[TypedJoinKey, float] = {}
    all_ok = True
    for s_idx, stratum in enumerate(sorted(by_stratum.keys())):
        sub_edges = by_stratum[stratum]
        cand = candidate_genes_by_stratum.get(stratum) if candidate_genes_by_stratum is not None else None
        perm_sub, ok = degree_matched_permute_edges(
            sub_edges,
            candidate_genes=cand,
            seed=int(seed) + s_idx * 1009,
            n_swaps_multiplier=n_swaps_multiplier,
        )
        all_ok = all_ok and ok
        tax, asm = stratum
        for (reg_id, gene_id), w in perm_sub.items():
            out[(tax, asm, reg_id, gene_id)] = float(w)
    return out, bool(all_ok)


def _extract_held_out_targets(
    held_out_targets: Sequence[Mapping[str, Any]] | pd.DataFrame | Mapping[tuple[str, ...], float],
    *,
    target_species: str | None = None,
    target_assembly: str | None = None,
    target_context: str | None = None,
    resampling_groups: Sequence[str] | None = None,
) -> tuple[list[_NormalizedTargetRecord], np.ndarray]:
    default_tax = _normalize_taxon_id(target_species)
    _, default_asm = _split_and_normalize_assembly(target_assembly)
    default_ctx = _clean_optional_str(target_context)

    targets: list[_NormalizedTargetRecord] = []
    vals: list[float] = []

    if isinstance(held_out_targets, Mapping):
        raw_items = list(held_out_targets.items())
        for idx, (k_tuple, raw_val) in enumerate(raw_items):
            if not isinstance(k_tuple, tuple) or len(k_tuple) not in {2, 4, 5}:
                raise ValueError(
                    f"Target mapping key at index {idx} must be a 2-, 4-, or 5-tuple; got {k_tuple!r}."
                )
            v = float(raw_val)
            if not np.isfinite(v):
                raise ValueError(f"Non-finite target value for {k_tuple!r}: {raw_val!r}.")
            if len(k_tuple) == 2:
                reg_raw, gene_raw = k_tuple
                tax = default_tax
                asm = default_asm
                ctx = default_ctx
            elif len(k_tuple) == 4:
                tax_raw, asm_raw, reg_raw, gene_raw = k_tuple
                tax = _normalize_taxon_id(tax_raw)
                _, asm = _split_and_normalize_assembly(str(asm_raw))
                ctx = default_ctx
            else:
                tax_raw, asm_raw, reg_raw, gene_raw, ctx_raw = k_tuple
                tax = _normalize_taxon_id(tax_raw)
                _, asm = _split_and_normalize_assembly(str(asm_raw))
                ctx = _clean_optional_str(ctx_raw) or default_ctx
            reg_id = _clean_optional_str(reg_raw)
            gene_id = _clean_optional_str(gene_raw)
            if not reg_id or not gene_id:
                raise ValueError(f"Invalid target regulator/gene entry at index {idx}: {k_tuple!r}.")
            if not tax or not asm:
                raise ValueError(
                    f"Typed join keys required for held_out_targets at index {idx} ({k_tuple!r}): "
                    "supply taxon_id/species and assembly on each target or via target_species/target_assembly."
                )
            grp = str(resampling_groups[idx]).strip() if resampling_groups is not None else None
            targets.append(
                _NormalizedTargetRecord(
                    taxon_id=tax,
                    effective_assembly=asm,
                    regulator_id=reg_id,
                    gene_id=gene_id,
                    regulator_symbol=reg_id,
                    gene_symbol=gene_id,
                    context=ctx,
                    value=v,
                    resampling_group=grp,
                )
            )
            vals.append(v)
    else:
        records = (
            held_out_targets.to_dict(orient="records")
            if isinstance(held_out_targets, pd.DataFrame)
            else list(held_out_targets)
        )
        if resampling_groups is not None and len(resampling_groups) != len(records):
            raise ValueError(
                f"resampling_groups length ({len(resampling_groups)}) must match held_out_targets ({len(records)})."
            )
        for idx, rec in enumerate(records):
            reg_sym = _clean_optional_str(rec.get("regulator") or rec.get("regulator_symbol"))
            gene_sym = _clean_optional_str(rec.get("gene") or rec.get("gene_symbol"))
            reg_id = _clean_optional_str(
                rec.get("regulator_id") or rec.get("regulator_ensembl_id")
            ) or reg_sym
            gene_id = _clean_optional_str(
                rec.get("gene_id") or rec.get("gene_ensembl_id")
            ) or gene_sym
            reg_sym = reg_sym or reg_id
            gene_sym = gene_sym or gene_id
            val_raw = None
            for k in ("label", "target", "value", "binding_label", "stability_effect"):
                if k in rec and rec[k] is not None:
                    val_raw = rec[k]
                    break
            if not reg_id or not gene_id or not reg_sym or not gene_sym or val_raw is None:
                raise ValueError(
                    f"Held-out target at index {idx} must provide regulator, gene, and label/value."
                )
            v = float(val_raw)
            if not np.isfinite(v):
                raise ValueError(f"Non-finite target value at index {idx}: {val_raw!r}.")
            raw_tax = _clean_optional_str(rec.get("taxon_id"))
            raw_sp = _clean_optional_str(rec.get("species"))
            tax = _normalize_taxon_id(raw_tax if raw_tax is not None else raw_sp) or default_tax
            raw_asm = _clean_optional_str(rec.get("target_assembly") or rec.get("assembly"))
            _, asm = _split_and_normalize_assembly(raw_asm)
            asm = asm or default_asm
            if not tax or not asm:
                raise ValueError(
                    f"Typed join keys required for held_out_targets at index {idx} ({reg_id}, {gene_id}): "
                    "supply taxon_id/species and assembly on each record or via target_species/target_assembly."
                )
            ctx = _clean_optional_str(rec.get("context") or rec.get("target_context")) or default_ctx
            grp = (
                str(resampling_groups[idx]).strip()
                if resampling_groups is not None
                else _clean_optional_str(rec.get("resampling_group") or rec.get("cluster"))
            )
            targets.append(
                _NormalizedTargetRecord(
                    taxon_id=tax,
                    effective_assembly=asm,
                    regulator_id=reg_id,
                    gene_id=gene_id,
                    regulator_symbol=reg_sym,
                    gene_symbol=gene_sym,
                    context=ctx,
                    value=v,
                    resampling_group=grp,
                )
            )
            vals.append(v)

    if len(targets) < 2:
        raise ValueError("held_out_targets must contain at least 2 entries.")
    if resampling_groups is not None and isinstance(held_out_targets, Mapping) and len(resampling_groups) != len(targets):
        raise ValueError(
            f"resampling_groups length ({len(resampling_groups)}) must match held_out_targets ({len(targets)})."
        )
    return targets, np.asarray(vals, dtype=np.float64)


def _score_targets_with_typed_map(
    targets: Sequence[_NormalizedTargetRecord],
    edge_map: Mapping[TypedJoinKey, float],
    *,
    apply_regulator_sign: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    raw_scores = np.array([float(edge_map.get(t.key, 0.0)) for t in targets], dtype=np.float64)
    coverage = float(np.mean([1.0 if t.key in edge_map else 0.0 for t in targets]))
    if not apply_regulator_sign:
        return raw_scores, raw_scores, coverage

    signs = np.ones(len(targets), dtype=np.float64)
    for i, t in enumerate(targets):
        rec = RBP_PRIOR_REGISTRY.get(t.regulator_symbol.upper()) or RBP_PRIOR_REGISTRY.get(t.regulator_id.upper())
        if rec is not None and rec.intrinsic_vector.decay_rate != 0.0:
            # KO of destabilizer (decay_rate > 0) increases stability (+1); KO of stabilizer decreases (-1).
            signs[i] = 1.0 if rec.intrinsic_vector.decay_rate > 0.0 else -1.0
    return raw_scores, raw_scores * signs, coverage


def _score_targets_from_edge_list(
    targets: Sequence[_NormalizedTargetRecord],
    edges: Sequence[_NormalizedPriorEdge],
    *,
    allowed_ctx_norm: set[str] | None,
    apply_regulator_sign: bool,
    require_context_for_motif: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Context-aware typed scoring ensuring per-target context isolation even for mixed-context tables."""
    by_key: dict[TypedJoinKey, list[_NormalizedPriorEdge]] = {}
    for e in edges:
        if e.taxon_id is None or e.effective_assembly is None:
            continue
        by_key.setdefault((e.taxon_id, e.effective_assembly, e.regulator_id, e.gene_id), []).append(e)

    raw_scores = np.zeros(len(targets), dtype=np.float64)
    covered = 0
    for i, t in enumerate(targets):
        cands = by_key.get(t.key)
        if not cands:
            continue
        matched_w = 0.0
        hit = False
        tgt_ctx_norm = t.context.strip().lower() if t.context is not None else None
        for e in cands:
            if not e.is_experimental and e.context is None and not require_context_for_motif:
                matched_w += float(e.weight)
                hit = True
                continue
            if _edge_context_matches(e.context, tgt_ctx_norm, allowed_ctx_norm):
                matched_w += float(e.weight)
                hit = True
        if hit:
            raw_scores[i] = matched_w
            covered += 1

    coverage = float(covered / len(targets))
    if not apply_regulator_sign:
        return raw_scores, raw_scores, coverage

    signs = np.ones(len(targets), dtype=np.float64)
    for i, t in enumerate(targets):
        rec = RBP_PRIOR_REGISTRY.get(t.regulator_symbol.upper()) or RBP_PRIOR_REGISTRY.get(t.regulator_id.upper())
        if rec is not None and rec.intrinsic_vector.decay_rate != 0.0:
            signs[i] = 1.0 if rec.intrinsic_vector.decay_rate > 0.0 else -1.0
    return raw_scores, raw_scores * signs, coverage


def _edge_context_matches(
    edge_context: str | None,
    target_context_norm: str | None,
    allowed_ctx_norm: set[str] | None,
) -> bool:
    edge_ctx_norm = edge_context.strip().lower() if edge_context is not None else None
    if allowed_ctx_norm is not None:
        return edge_ctx_norm is not None and edge_ctx_norm in allowed_ctx_norm
    if target_context_norm is not None:
        return edge_ctx_norm is not None and edge_ctx_norm == target_context_norm
    return True


def _build_resampling_unit_groups(
    targets: Sequence[_NormalizedTargetRecord],
    resampling_unit: str,
) -> list[np.ndarray]:
    unit_norm = str(resampling_unit).strip().lower()
    if unit_norm not in VALID_RESAMPLING_UNITS:
        raise ValueError(
            f"Unsupported resampling_unit={resampling_unit!r}; expected one of {sorted(VALID_RESAMPLING_UNITS)}."
        )
    if unit_norm == "pair":
        return [np.array([i], dtype=np.int64) for i in range(len(targets))]

    grouped: dict[Any, list[int]] = {}
    for i, t in enumerate(targets):
        if unit_norm == "gene":
            key: Any = (t.taxon_id, t.effective_assembly, t.gene_id)
        elif unit_norm == "regulator":
            key = (t.taxon_id, t.effective_assembly, t.regulator_id)
        else:
            if not t.resampling_group:
                raise ValueError(
                    f"resampling_unit='cluster' requires non-empty resampling_group on target index {i}."
                )
            key = t.resampling_group
        grouped.setdefault(key, []).append(i)
    return [np.asarray(idxs, dtype=np.int64) for idxs in grouped.values()]


def _collapse_typed_edges(edges: Sequence[_NormalizedPriorEdge]) -> dict[TypedJoinKey, float]:
    weights: dict[TypedJoinKey, float] = {}
    for edge in edges:
        if edge.taxon_id is None or edge.effective_assembly is None:
            continue
        key: TypedJoinKey = (edge.taxon_id, edge.effective_assembly, edge.regulator_id, edge.gene_id)
        weights[key] = weights.get(key, 0.0) + float(edge.weight)
    return weights


def _compute_arm_metrics(
    arm_name: str,
    n_edges: int,
    y_bin: np.ndarray,
    y_cont: np.ndarray,
    ranking_scores: np.ndarray,
    signed_scores: np.ndarray,
    coverage: float,
) -> AblationArmMetrics:
    return AblationArmMetrics(
        arm_name=arm_name,
        n_edges=int(n_edges),
        auroc=_binary_auroc(y_bin, ranking_scores),
        auprc=_binary_auprc(y_bin, ranking_scores),
        spearman_r=_spearman_1d(y_cont, signed_scores),
        mean_target_coverage=float(coverage),
    )


def evaluate_clip_prior_ablation(
    edges: Sequence[Mapping[str, Any]] | pd.DataFrame | HeteroData,
    held_out_targets: Sequence[Mapping[str, Any]] | pd.DataFrame | Mapping[tuple[str, ...], float],
    *,
    held_out_study_accession: str,
    clip_edges: Sequence[Mapping[str, Any]] | pd.DataFrame | HeteroData | None = None,
    target_mode: str = "binding",
    target_species: str | None = None,
    target_assembly: str | None = None,
    target_context: str | None = None,
    allowed_contexts: Sequence[str] | None = None,
    cross_species_orthology_map: VersionedOrthologyMap | None = None,
    series_aliases: Mapping[str, Iterable[str] | str] | None = None,
    resampling_unit: str = "gene",
    resampling_groups: Sequence[str] | None = None,
    stability_positive_threshold: float = 0.25,
    apply_regulator_sign: bool = False,
    liftover_audit: LiftoverAuditSummary | Sequence[Mapping[str, Any]] | None = None,
    n_permutations: int = 10,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> CLIPPriorAblationResult:
    """Compare motif_only vs motif_plus_clip vs degree_matched_permutation on typed held-out targets."""
    if not str(held_out_study_accession).strip():
        raise ValueError("held_out_study_accession must be a non-empty string.")
    if int(n_permutations) < 1:
        raise ValueError("n_permutations must be >= 1.")

    mode_norm = str(target_mode).strip().lower()
    if mode_norm not in {"binding", "stability"}:
        raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'binding' or 'stability'.")

    unit_norm = str(resampling_unit).strip().lower()
    if unit_norm not in VALID_RESAMPLING_UNITS:
        raise ValueError(
            f"Unsupported resampling_unit={resampling_unit!r}; expected one of {sorted(VALID_RESAMPLING_UNITS)}."
        )

    normalized_edges = _coerce_edges_to_records(edges)
    if clip_edges is not None:
        normalized_edges.extend(_coerce_edges_to_records(clip_edges))
    if not normalized_edges:
        raise ValueError("At least one prior edge is required.")

    motif_list = [e for e in normalized_edges if not e.is_experimental]
    clip_list = [e for e in normalized_edges if e.is_experimental]
    if not clip_list:
        raise ValueError("At least one experimental CLIP edge is required for CLIP prior ablation.")

    # Enforce canonicalized held-out study isolation against all experimental training edge accessions.
    alias_lookup = _build_accession_alias_lookup(series_aliases)
    train_accessions = sorted({e.accession for e in clip_list if e.accession is not None})
    leaked = _studies_overlap(held_out_study_accession, train_accessions, alias_lookup=alias_lookup)
    if leaked is not None:
        raise ValueError(
            f"Held-out study peak/target leakage detected: held_out_study_accession={held_out_study_accession!r} "
            f"(canonical={_canonicalize_accession(held_out_study_accession, alias_lookup)!r}) "
            f"matches graph training edge accession {leaked!r} "
            f"(canonical={_canonicalize_accession(leaked, alias_lookup)!r})."
        )

    audit_summary: LiftoverAuditSummary | None
    if liftover_audit is None:
        audit_summary = None
    elif isinstance(liftover_audit, LiftoverAuditSummary):
        audit_summary = liftover_audit
    else:
        audit_summary = audit_liftover_intervals(liftover_audit)

    targets, y_cont = _extract_held_out_targets(
        held_out_targets,
        target_species=target_species,
        target_assembly=target_assembly,
        target_context=target_context,
        resampling_groups=resampling_groups,
    )
    if mode_norm == "binding":
        uniq = set(np.unique(y_cont).tolist())
        if not uniq.issubset({0.0, 1.0}) or len(uniq) < 2:
            raise ValueError("binding target_mode requires binary {0, 1} labels with both classes present.")
        y_bin = y_cont.astype(np.int64)
    else:
        uniq = set(np.unique(y_cont).tolist())
        if uniq.issubset({0.0, 1.0}) and len(uniq) == 2:
            y_bin = y_cont.astype(np.int64)
        else:
            y_bin = (np.abs(y_cont) >= float(stability_positive_threshold)).astype(np.int64)
            if len(np.unique(y_bin)) < 2:
                med = float(np.median(np.abs(y_cont)))
                y_bin = (np.abs(y_cont) > med).astype(np.int64)
            if len(np.unique(y_bin)) < 2:
                raise ValueError("stability targets must span at least two distinct effect magnitudes for AUROC.")

    allowed_ctx_norm = (
        {str(c).strip().lower() for c in allowed_contexts if str(c).strip()}
        if allowed_contexts is not None
        else None
    )
    context_enforced = allowed_ctx_norm is not None or any(t.context is not None for t in targets)

    target_taxons = {t.taxon_id for t in targets}
    target_assemblies_by_taxon: dict[str, set[str]] = {}
    target_contexts_by_key: dict[TypedJoinKey, set[str | None]] = {}
    candidate_genes_by_stratum: dict[tuple[str, str], list[str]] = {}
    for t in targets:
        target_assemblies_by_taxon.setdefault(t.taxon_id, set()).add(t.effective_assembly)
        target_contexts_by_key.setdefault(t.key, set()).add(
            t.context.strip().lower() if t.context is not None else None
        )
        candidate_genes_by_stratum.setdefault((t.taxon_id, t.effective_assembly), []).append(t.gene_id)
    candidate_genes_by_stratum = {k: sorted(set(v)) for k, v in candidate_genes_by_stratum.items()}

    # Partition motif edges using liftover validity and typed (taxon, assembly, versioned ID) keys.
    motif_scored_edges: list[_NormalizedPriorEdge] = []
    n_motif_excluded_liftover = 0
    n_motif_excluded_missing_key = 0
    n_motif_excluded_mismatch = 0
    for e in motif_list:
        if e.liftover_status not in {"native", "mapped"}:
            n_motif_excluded_liftover += 1
            continue
        if e.taxon_id is None or e.effective_assembly is None:
            n_motif_excluded_missing_key += 1
            continue
        if e.taxon_id not in target_taxons or e.effective_assembly not in target_assemblies_by_taxon.get(e.taxon_id, set()):
            n_motif_excluded_mismatch += 1
            continue
        motif_scored_edges.append(e)

    # Partition experimental CLIP edges carrying per-edge liftover outcomes, taxon/assembly, and context checks.
    liftover_counts = Counter(e.liftover_status for e in clip_list)
    clip_same_species_edges: list[_NormalizedPriorEdge] = []
    n_clip_excluded_liftover = 0
    n_clip_excluded_species = 0
    n_clip_excluded_assembly = 0
    n_clip_excluded_context = 0
    for e in clip_list:
        if e.liftover_status not in {"native", "mapped"}:
            n_clip_excluded_liftover += 1
            continue
        if e.taxon_id not in target_taxons:
            n_clip_excluded_species += 1
            continue
        if e.effective_assembly not in target_assemblies_by_taxon.get(e.taxon_id, set()):
            n_clip_excluded_assembly += 1
            continue
        # If target key exists, verify at least one target context accepts this edge; otherwise check stratum contexts.
        ek: TypedJoinKey = (e.taxon_id, e.effective_assembly, e.regulator_id, e.gene_id)
        if allowed_ctx_norm is not None:
            if not _edge_context_matches(e.context, None, allowed_ctx_norm):
                n_clip_excluded_context += 1
                continue
        elif ek in target_contexts_by_key:
            if not any(_edge_context_matches(e.context, tc, None) for tc in target_contexts_by_key[ek]):
                n_clip_excluded_context += 1
                continue
        else:
            stratum_ctxs = {
                t.context.strip().lower() if t.context is not None else None
                for t in targets
                if (t.taxon_id, t.effective_assembly) == (e.taxon_id, e.effective_assembly)
            }
            if stratum_ctxs and not any(_edge_context_matches(e.context, tc, None) for tc in stratum_ctxs):
                n_clip_excluded_context += 1
                continue
        clip_same_species_edges.append(e)

    motif_map = _collapse_typed_edges(motif_scored_edges)
    combined_edges_same = motif_scored_edges + clip_same_species_edges
    combined_map = _collapse_typed_edges(combined_edges_same)

    motif_raw_scores, motif_signed_scores, motif_cov = _score_targets_from_edge_list(
        targets, motif_scored_edges, allowed_ctx_norm=allowed_ctx_norm, apply_regulator_sign=apply_regulator_sign
    )
    clip_raw_scores, clip_signed_scores, clip_cov = _score_targets_from_edge_list(
        targets, combined_edges_same, allowed_ctx_norm=allowed_ctx_norm, apply_regulator_sign=apply_regulator_sign
    )

    motif_metrics = _compute_arm_metrics(
        "motif_only", len(motif_map), y_bin, y_cont, motif_raw_scores, motif_signed_scores, motif_cov
    )
    clip_metrics = _compute_arm_metrics(
        "motif_plus_clip", len(combined_map), y_bin, y_cont, clip_raw_scores, clip_signed_scores, clip_cov
    )

    # Explicit cross-species projection evaluation arm (never contaminates direct same-species arm).
    cross_species_metrics: AblationArmMetrics | None = None
    cross_species_summary: dict[str, Any] | None = None
    n_clip_projected_cross = 0
    if cross_species_orthology_map is not None:
        ortho = cross_species_orthology_map
        projected_edges: list[_NormalizedPriorEdge] = []
        n_skipped_unmapped = 0
        for e in clip_list:
            if e.liftover_status not in {"native", "mapped"}:
                continue
            if e.taxon_id != ortho.source_taxon_id or e.effective_assembly != ortho.source_assembly:
                continue
            mapped_regs = ortho.regulator_pairs.get(e.regulator_id) or ortho.regulator_pairs.get(e.regulator)
            mapped_genes = ortho.gene_pairs.get(e.gene_id) or ortho.gene_pairs.get(e.gene)
            if not mapped_regs or not mapped_genes:
                n_skipped_unmapped += 1
                continue
            for mr in mapped_regs:
                for mg in mapped_genes:
                    projected_edges.append(
                        _NormalizedPriorEdge(
                            regulator=mr,
                            gene=mg,
                            regulator_id=mr,
                            gene_id=mg,
                            weight=e.weight,
                            evidence_tier=e.evidence_tier,
                            is_experimental=True,
                            assay=e.assay,
                            species=ortho.target_taxon_id,
                            taxon_id=ortho.target_taxon_id,
                            assembly=ortho.target_assembly,
                            source_assembly=e.effective_assembly,
                            effective_assembly=ortho.target_assembly,
                            accession=e.accession,
                            context=e.context,
                            liftover_status=e.liftover_status,
                            liftover_status_explicit=e.liftover_status_explicit,
                        )
                    )
        n_clip_projected_cross = len(projected_edges)
        xs_edges = combined_edges_same + projected_edges
        xs_map = _collapse_typed_edges(xs_edges)
        xs_raw, xs_signed, xs_cov = _score_targets_from_edge_list(
            targets, xs_edges, allowed_ctx_norm=allowed_ctx_norm, apply_regulator_sign=apply_regulator_sign
        )
        cross_species_metrics = _compute_arm_metrics(
            "cross_species_motif_plus_clip", len(xs_map), y_bin, y_cont, xs_raw, xs_signed, xs_cov
        )
        cross_species_summary = {
            **ortho.to_dict(),
            "n_projected_edges": n_clip_projected_cross,
            "n_skipped_unmapped_ortholog": n_skipped_unmapped,
        }

    perm_aurocs: list[float] = []
    perm_auprcs: list[float] = []
    perm_spearmans: list[float] = []
    perm_covs: list[float] = []
    perm_raw_stack: list[np.ndarray] = []
    perm_signed_stack: list[np.ndarray] = []
    all_deg_verified = True
    n_perm_edges = len(combined_map)

    for p_idx in range(int(n_permutations)):
        perm_map, deg_ok = _degree_matched_permute_typed_edges(
            combined_map,
            candidate_genes_by_stratum=candidate_genes_by_stratum,
            seed=int(seed) + p_idx,
        )
        all_deg_verified = all_deg_verified and deg_ok
        p_raw, p_signed, p_cov = _score_targets_with_typed_map(
            targets, perm_map, apply_regulator_sign=apply_regulator_sign
        )
        p_metrics = _compute_arm_metrics(
            "degree_matched_permutation", len(perm_map), y_bin, y_cont, p_raw, p_signed, p_cov
        )
        perm_aurocs.append(p_metrics.auroc)
        perm_auprcs.append(p_metrics.auprc)
        perm_spearmans.append(p_metrics.spearman_r)
        perm_covs.append(p_cov)
        perm_raw_stack.append(p_raw)
        perm_signed_stack.append(p_signed)

    perm_metrics = AblationArmMetrics(
        arm_name="degree_matched_permutation",
        n_edges=n_perm_edges,
        auroc=float(np.mean(perm_aurocs)),
        auprc=float(np.mean(perm_auprcs)),
        spearman_r=float(np.mean(perm_spearmans)),
        mean_target_coverage=float(np.mean(perm_covs)),
    )

    # Paired bootstrap CIs over the declared independent resampling unit, subtracting the mean across ALL permutations.
    unit_groups = _build_resampling_unit_groups(targets, unit_norm)
    n_units = len(unit_groups)
    rng = np.random.default_rng(int(seed))
    d_auroc_cm: list[float] = []
    d_auprc_cm: list[float] = []
    d_spear_cm: list[float] = []
    d_auroc_cp: list[float] = []
    d_auprc_cp: list[float] = []
    d_spear_cp: list[float] = []

    if n_units >= 2 and int(n_bootstrap) > 0:
        for _ in range(int(n_bootstrap)):
            u_idx = rng.integers(0, n_units, size=n_units)
            b_idx = np.concatenate([unit_groups[u] for u in u_idx])
            yb = y_bin[b_idx]
            yc = y_cont[b_idx]
            clip_spear = _spearman_1d(yc, clip_signed_scores[b_idx])
            motif_spear = _spearman_1d(yc, motif_signed_scores[b_idx])
            perm_spear_mean = float(
                np.mean([_spearman_1d(yc, ps[b_idx]) for ps in perm_signed_stack])
            )
            if len(np.unique(yb)) == 2:
                clip_auroc = _binary_auroc(yb, clip_raw_scores[b_idx])
                motif_auroc = _binary_auroc(yb, motif_raw_scores[b_idx])
                perm_auroc_mean = float(
                    np.mean([_binary_auroc(yb, pr[b_idx]) for pr in perm_raw_stack])
                )
                clip_auprc = _binary_auprc(yb, clip_raw_scores[b_idx])
                motif_auprc = _binary_auprc(yb, motif_raw_scores[b_idx])
                perm_auprc_mean = float(
                    np.mean([_binary_auprc(yb, pr[b_idx]) for pr in perm_raw_stack])
                )
                d_auroc_cm.append(clip_auroc - motif_auroc)
                d_auprc_cm.append(clip_auprc - motif_auprc)
                d_auroc_cp.append(clip_auroc - perm_auroc_mean)
                d_auprc_cp.append(clip_auprc - perm_auprc_mean)
            d_spear_cm.append(clip_spear - motif_spear)
            d_spear_cp.append(clip_spear - perm_spear_mean)

    def _ci_pair(vals: list[float], fallback: float) -> tuple[float, float]:
        if not vals:
            return (fallback, fallback)
        arr = np.asarray(vals, dtype=np.float64)
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    delta_auroc_cm = float(clip_metrics.auroc - motif_metrics.auroc)
    delta_auprc_cm = float(clip_metrics.auprc - motif_metrics.auprc)
    delta_spear_cm = float(clip_metrics.spearman_r - motif_metrics.spearman_r)
    delta_auroc_cp = float(clip_metrics.auroc - perm_metrics.auroc)
    delta_auprc_cp = float(clip_metrics.auprc - perm_metrics.auprc)
    delta_spear_cp = float(clip_metrics.spearman_r - perm_metrics.spearman_r)

    paired_ci = {
        "delta_auroc_clip_vs_motif": _ci_pair(d_auroc_cm, delta_auroc_cm),
        "delta_auprc_clip_vs_motif": _ci_pair(d_auprc_cm, delta_auprc_cm),
        "delta_spearman_clip_vs_motif": _ci_pair(d_spear_cm, delta_spear_cm),
        "delta_auroc_clip_vs_perm": _ci_pair(d_auroc_cp, delta_auroc_cp),
        "delta_auprc_clip_vs_perm": _ci_pair(d_auprc_cp, delta_auprc_cp),
        "delta_spearman_clip_vs_perm": _ci_pair(d_spear_cp, delta_spear_cp),
    }

    provenance_summary = {
        "motif_evidence_tier": MOTIF_HEURISTIC_TIER,
        "experimental_assays": sorted({e.assay for e in clip_list if e.assay}),
        "experimental_species": sorted({e.species for e in clip_list if e.species}),
        "experimental_taxon_ids": sorted({e.taxon_id for e in clip_list if e.taxon_id}),
        "experimental_assemblies": sorted({e.assembly for e in clip_list if e.assembly}),
        "experimental_effective_assemblies": sorted(
            {e.effective_assembly for e in clip_list if e.effective_assembly}
        ),
        "experimental_accessions": train_accessions,
        "experimental_contexts": sorted({e.context for e in clip_list if e.context}),
        "held_out_isolation_verified": True,
        "join_key_schema": "(taxon_id, effective_assembly, versioned_regulator_id, versioned_gene_id)",
        "context_compatibility_enforced": context_enforced,
        "liftover_status_counts": dict(sorted(liftover_counts.items())),
        "all_liftover_statuses_explicit": all(e.liftover_status_explicit for e in clip_list),
        "n_motif_edges_input": len(motif_list),
        "n_motif_edges_scored": len(motif_scored_edges),
        "n_motif_edges_excluded_liftover": n_motif_excluded_liftover,
        "n_motif_edges_excluded_missing_key": n_motif_excluded_missing_key,
        "n_motif_edges_excluded_species_or_assembly_mismatch": n_motif_excluded_mismatch,
        "n_clip_edges_input": len(clip_list),
        "n_clip_edges_scored_same_species": len(clip_same_species_edges),
        "n_clip_edges_excluded_liftover": n_clip_excluded_liftover,
        "n_clip_edges_excluded_species_mismatch": n_clip_excluded_species,
        "n_clip_edges_excluded_assembly_mismatch": n_clip_excluded_assembly,
        "n_clip_edges_excluded_context_mismatch": n_clip_excluded_context,
        "n_clip_edges_projected_cross_species": n_clip_projected_cross,
        "cross_species_projection_enabled": cross_species_orthology_map is not None,
        "resampling_unit": unit_norm,
        "n_resampling_units": n_units,
    }

    return CLIPPriorAblationResult(
        held_out_study_accession=str(held_out_study_accession),
        target_mode=mode_norm,
        n_targets=len(targets),
        n_positives=int(y_bin.sum()),
        n_motif_edges=len(motif_list),
        n_clip_edges=len(clip_list),
        n_permutations=int(n_permutations),
        motif_only=motif_metrics,
        motif_plus_clip=clip_metrics,
        degree_matched_permutation=perm_metrics,
        delta_auroc_clip_vs_motif=delta_auroc_cm,
        delta_auprc_clip_vs_motif=delta_auprc_cm,
        delta_spearman_clip_vs_motif=delta_spear_cm,
        delta_auroc_clip_vs_perm=delta_auroc_cp,
        delta_auprc_clip_vs_perm=delta_auprc_cp,
        delta_spearman_clip_vs_perm=delta_spear_cp,
        paired_delta_ci_95=paired_ci,
        degree_matching_verified=all_deg_verified,
        edge_provenance_summary=provenance_summary,
        liftover_audit=audit_summary,
        cross_species_motif_plus_clip=cross_species_metrics,
        cross_species_orthology_summary=cross_species_summary,
        resampling_unit=unit_norm,
        n_resampling_units=n_units,
    )


__all__ = [
    "CANONICAL_AUBP_STUDY_SPECS",
    "DATASET_EV2_TTP_3H_STUDY",
    "DATASET_EV2_TTP_6H_STUDY",
    "DEFAULT_CANONICAL_SERIES_ALIASES",
    "EXPERIMENTAL_EDGE_TIERS",
    "GSE157052_ELAVL1_STUDY",
    "MOTIF_HEURISTIC_TIER",
    "REQUIRED_EXPERIMENTAL_EDGE_FIELDS",
    "VALID_LIFTOVER_STATUSES",
    "VALID_RESAMPLING_UNITS",
    "AblationArmMetrics",
    "CLIPPriorAblationResult",
    "CalibrationProvenanceManifest",
    "ExternalAUBPStabilityResult",
    "ExternalAUBPStudySpec",
    "LiftoverAuditSummary",
    "VersionedOrthologyMap",
    "audit_liftover_intervals",
    "degree_matched_permute_edges",
    "evaluate_clip_prior_ablation",
    "evaluate_external_aubp_stability_benchmark",
    "evaluate_mouse_ttp_timepoints_separately",
]
