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


def _studies_overlap(study_accession: str, calibration_studies: Sequence[str]) -> str | None:
    target = _normalize_study_token(study_accession)
    target_base = target.split(":", 1)[0]
    for cal in calibration_studies:
        cal_norm = _normalize_study_token(cal)
        if not cal_norm:
            continue
        cal_base = cal_norm.split(":", 1)[0]
        if target == cal_norm or target_base == cal_base:
            return str(cal)
        if target.startswith(f"{cal_base}_") or cal_norm.startswith(f"{target_base}_"):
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
    calibration_provenance_studies: Sequence[str] = (),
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
    leaked = _studies_overlap(study_spec.study_accession, calibration_provenance_studies)
    if leaked is not None:
        raise ValueError(
            f"Calibration holdout violation: held-out study {study_spec.study_accession!r} "
            f"overlaps calibration provenance entry {leaked!r}."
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
        calibration_holdout_verified=True,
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
    calibration_provenance_studies: Sequence[str] = (),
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


@dataclass(frozen=True)
class _NormalizedPriorEdge:
    regulator: str
    gene: str
    weight: float
    evidence_tier: str
    is_experimental: bool
    assay: str | None = None
    species: str | None = None
    assembly: str | None = None
    accession: str | None = None
    context: str | None = None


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
    if not reg or not gene:
        raise ValueError(f"Edge at index {idx} must include non-empty 'regulator' and 'gene'.")

    tier = _clean_optional_str(rec.get("evidence_tier"))
    if tier is None:
        raise ValueError(f"Edge ({reg}, {gene}) at index {idx} is missing required 'evidence_tier'.")

    weight = _extract_weight(rec)
    tier_lower = tier.lower()

    if tier_lower == MOTIF_HEURISTIC_TIER:
        return _NormalizedPriorEdge(
            regulator=reg,
            gene=gene,
            weight=weight,
            evidence_tier=MOTIF_HEURISTIC_TIER,
            is_experimental=False,
            assay=_clean_optional_str(rec.get("assay")),
            species=_clean_optional_str(rec.get("species")),
            assembly=_clean_optional_str(rec.get("assembly")),
            accession=_clean_optional_str(rec.get("accession")),
            context=_clean_optional_str(rec.get("context")),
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
        weight=weight,
        evidence_tier=tier_lower,
        is_experimental=True,
        assay=provenance["assay"],
        species=provenance["species"],
        assembly=provenance["assembly"],
        accession=provenance["accession"],
        context=provenance["context"],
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
                ("assemblies", "assembly"),
                ("accessions", "accession"),
                ("contexts", "context"),
            ):
                attr_seq = getattr(store, attr_name, None)
                if key_name not in meta and attr_seq is not None and k < len(attr_seq):
                    meta[key_name] = attr_seq[k]
            meta.setdefault("regulator", reg_syms[int(ei[0, k])])
            meta.setdefault("gene", gene_syms[int(ei[1, k])])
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


def _extract_held_out_targets(
    held_out_targets: Sequence[Mapping[str, Any]] | pd.DataFrame | Mapping[tuple[str, str], float],
) -> tuple[list[tuple[str, str]], np.ndarray]:
    pairs: list[tuple[str, str]] = []
    vals: list[float] = []

    if isinstance(held_out_targets, Mapping):
        for (reg, gene), raw_val in held_out_targets.items():
            r_clean = str(reg).strip()
            g_clean = str(gene).strip()
            v = float(raw_val)
            if not r_clean or not g_clean or not np.isfinite(v):
                raise ValueError(f"Invalid target entry ({reg!r}, {gene!r}) -> {raw_val!r}.")
            pairs.append((r_clean, g_clean))
            vals.append(v)
    else:
        records = (
            held_out_targets.to_dict(orient="records")
            if isinstance(held_out_targets, pd.DataFrame)
            else list(held_out_targets)
        )
        for idx, rec in enumerate(records):
            r_clean = _clean_optional_str(rec.get("regulator") or rec.get("regulator_symbol"))
            g_clean = _clean_optional_str(rec.get("gene") or rec.get("gene_symbol"))
            val_raw = None
            for k in ("label", "target", "value", "binding_label", "stability_effect"):
                if k in rec and rec[k] is not None:
                    val_raw = rec[k]
                    break
            if not r_clean or not g_clean or val_raw is None:
                raise ValueError(f"Held-out target at index {idx} must provide regulator, gene, and label/value.")
            v = float(val_raw)
            if not np.isfinite(v):
                raise ValueError(f"Non-finite target value at index {idx}: {val_raw!r}.")
            pairs.append((r_clean, g_clean))
            vals.append(v)

    if len(pairs) < 2:
        raise ValueError("held_out_targets must contain at least 2 (regulator, gene) entries.")
    return pairs, np.asarray(vals, dtype=np.float64)


def _score_pairs_with_map(
    pairs: Sequence[tuple[str, str]],
    edge_map: Mapping[tuple[str, str], float],
    *,
    apply_regulator_sign: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    raw_scores = np.array([float(edge_map.get(p, 0.0)) for p in pairs], dtype=np.float64)
    coverage = float(np.mean([1.0 if p in edge_map else 0.0 for p in pairs]))
    if not apply_regulator_sign:
        return raw_scores, raw_scores, coverage

    signs = np.ones(len(pairs), dtype=np.float64)
    for i, (reg, _) in enumerate(pairs):
        rec = RBP_PRIOR_REGISTRY.get(reg.upper())
        if rec is not None and rec.intrinsic_vector.decay_rate != 0.0:
            # KO of destabilizer (decay_rate > 0) increases stability (+1); KO of stabilizer decreases (-1).
            signs[i] = 1.0 if rec.intrinsic_vector.decay_rate > 0.0 else -1.0
    return raw_scores, raw_scores * signs, coverage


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
    held_out_targets: Sequence[Mapping[str, Any]] | pd.DataFrame | Mapping[tuple[str, str], float],
    *,
    held_out_study_accession: str,
    clip_edges: Sequence[Mapping[str, Any]] | pd.DataFrame | HeteroData | None = None,
    target_mode: str = "binding",
    stability_positive_threshold: float = 0.25,
    apply_regulator_sign: bool = False,
    liftover_audit: LiftoverAuditSummary | Sequence[Mapping[str, Any]] | None = None,
    n_permutations: int = 10,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> CLIPPriorAblationResult:
    """Compare motif_only vs motif_plus_clip vs degree_matched_permutation on held-out targets."""
    if not str(held_out_study_accession).strip():
        raise ValueError("held_out_study_accession must be a non-empty string.")
    if int(n_permutations) < 1:
        raise ValueError("n_permutations must be >= 1.")

    mode_norm = str(target_mode).strip().lower()
    if mode_norm not in {"binding", "stability"}:
        raise ValueError(f"Unsupported target_mode={target_mode!r}; expected 'binding' or 'stability'.")

    normalized_edges = _coerce_edges_to_records(edges)
    if clip_edges is not None:
        normalized_edges.extend(_coerce_edges_to_records(clip_edges))
    if not normalized_edges:
        raise ValueError("At least one prior edge is required.")

    motif_list = [e for e in normalized_edges if not e.is_experimental]
    clip_list = [e for e in normalized_edges if e.is_experimental]
    if not clip_list:
        raise ValueError("At least one experimental CLIP edge is required for CLIP prior ablation.")

    # Enforce held-out study isolation against all experimental training edge accessions.
    train_accessions = sorted({e.accession for e in clip_list if e.accession is not None})
    leaked = _studies_overlap(held_out_study_accession, train_accessions)
    if leaked is not None:
        raise ValueError(
            f"Held-out study peak/target leakage detected: held_out_study_accession={held_out_study_accession!r} "
            f"matches graph training edge accession {leaked!r}."
        )

    audit_summary: LiftoverAuditSummary | None
    if liftover_audit is None:
        audit_summary = None
    elif isinstance(liftover_audit, LiftoverAuditSummary):
        audit_summary = liftover_audit
    else:
        audit_summary = audit_liftover_intervals(liftover_audit)

    pairs, y_cont = _extract_held_out_targets(held_out_targets)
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

    motif_map = _collapse_bipartite_edges(motif_list)
    combined_map = _collapse_bipartite_edges(motif_list + clip_list)

    motif_raw_scores, motif_signed_scores, motif_cov = _score_pairs_with_map(
        pairs, motif_map, apply_regulator_sign=apply_regulator_sign
    )
    clip_raw_scores, clip_signed_scores, clip_cov = _score_pairs_with_map(
        pairs, combined_map, apply_regulator_sign=apply_regulator_sign
    )

    motif_metrics = _compute_arm_metrics(
        "motif_only", len(motif_map), y_bin, y_cont, motif_raw_scores, motif_signed_scores, motif_cov
    )
    clip_metrics = _compute_arm_metrics(
        "motif_plus_clip", len(combined_map), y_bin, y_cont, clip_raw_scores, clip_signed_scores, clip_cov
    )

    target_genes = sorted({g for _, g in pairs})
    perm_aurocs: list[float] = []
    perm_auprcs: list[float] = []
    perm_spearmans: list[float] = []
    perm_covs: list[float] = []
    perm_raw_stack: list[np.ndarray] = []
    perm_signed_stack: list[np.ndarray] = []
    all_deg_verified = True
    n_perm_edges = len(combined_map)

    for p_idx in range(int(n_permutations)):
        perm_map, deg_ok = degree_matched_permute_edges(
            combined_map,
            candidate_genes=target_genes,
            seed=int(seed) + p_idx,
        )
        all_deg_verified = all_deg_verified and deg_ok
        p_raw, p_signed, p_cov = _score_pairs_with_map(
            pairs, perm_map, apply_regulator_sign=apply_regulator_sign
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

    # Paired bootstrap CIs for clip_vs_motif and clip_vs_perm (using first deterministic permutation for score pairing).
    rng = np.random.default_rng(int(seed))
    ref_perm_raw = perm_raw_stack[0]
    ref_perm_signed = perm_signed_stack[0]
    d_auroc_cm: list[float] = []
    d_auprc_cm: list[float] = []
    d_spear_cm: list[float] = []
    d_auroc_cp: list[float] = []
    d_auprc_cp: list[float] = []
    d_spear_cp: list[float] = []

    if len(pairs) >= 2 and int(n_bootstrap) > 0:
        for _ in range(int(n_bootstrap)):
            b_idx = rng.integers(0, len(pairs), size=len(pairs))
            yb = y_bin[b_idx]
            yc = y_cont[b_idx]
            if len(np.unique(yb)) == 2:
                d_auroc_cm.append(
                    _binary_auroc(yb, clip_raw_scores[b_idx]) - _binary_auroc(yb, motif_raw_scores[b_idx])
                )
                d_auprc_cm.append(
                    _binary_auprc(yb, clip_raw_scores[b_idx]) - _binary_auprc(yb, motif_raw_scores[b_idx])
                )
                d_auroc_cp.append(
                    _binary_auroc(yb, clip_raw_scores[b_idx]) - _binary_auroc(yb, ref_perm_raw[b_idx])
                )
                d_auprc_cp.append(
                    _binary_auprc(yb, clip_raw_scores[b_idx]) - _binary_auprc(yb, ref_perm_raw[b_idx])
                )
            d_spear_cm.append(
                _spearman_1d(yc, clip_signed_scores[b_idx]) - _spearman_1d(yc, motif_signed_scores[b_idx])
            )
            d_spear_cp.append(
                _spearman_1d(yc, clip_signed_scores[b_idx]) - _spearman_1d(yc, ref_perm_signed[b_idx])
            )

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
        "experimental_assemblies": sorted({e.assembly for e in clip_list if e.assembly}),
        "experimental_accessions": train_accessions,
        "experimental_contexts": sorted({e.context for e in clip_list if e.context}),
        "held_out_isolation_verified": True,
    }

    return CLIPPriorAblationResult(
        held_out_study_accession=str(held_out_study_accession),
        target_mode=mode_norm,
        n_targets=len(pairs),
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
    )


__all__ = [
    "CANONICAL_AUBP_STUDY_SPECS",
    "DATASET_EV2_TTP_3H_STUDY",
    "DATASET_EV2_TTP_6H_STUDY",
    "EXPERIMENTAL_EDGE_TIERS",
    "GSE157052_ELAVL1_STUDY",
    "MOTIF_HEURISTIC_TIER",
    "REQUIRED_EXPERIMENTAL_EDGE_FIELDS",
    "AblationArmMetrics",
    "CLIPPriorAblationResult",
    "ExternalAUBPStabilityResult",
    "ExternalAUBPStudySpec",
    "LiftoverAuditSummary",
    "audit_liftover_intervals",
    "degree_matched_permute_edges",
    "evaluate_clip_prior_ablation",
    "evaluate_external_aubp_stability_benchmark",
    "evaluate_mouse_ttp_timepoints_separately",
]
