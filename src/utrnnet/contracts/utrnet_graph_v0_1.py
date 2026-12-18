"""Stable upstream interface contract (`utrnet-graph/v0.1`) and compatibility verifier with `cell-regulatory-state/v0.1`."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any
import networkx as nx
import pandas as pd
import torch

from utrnnet.contracts.schema import (
    CANONICAL_EDGE_TYPES,
    EDGE_CATEGORIES,
    EVIDENCE_TIER_TO_ID,
    SCHEMA_VERSION,
    ValidationReport,
    validate_cell_regulatory_state,
)
from utrnnet.graphs.adapter import from_graphml, from_utrnet_directory

UPSTREAM_SCHEMA_VERSION = "utrnet-graph/v0.1"
MANIFEST_FILENAME = "graph_contract.json"
BUNDLE_SUBDIR_NAME = "utrnet-graph-v0.1"

REQUIRED_UPSTREAM_TABLES: dict[str, tuple[str, ...]] = {
    "apa_profiles.csv": (
        "gene_id",
        "celltype_corrected",
        "site_id",
        "umi_sum",
        "total_gene_umi",
        "pas_proportion",
        "n_cells",
    ),
    "utr_isoforms.csv": (
        "isoform_id",
        "gene_id",
        "site_id",
        "sequence_length",
        "ambiguity_status",
        "model_weight",
    ),
    "regulatory_sites.csv": (
        "regulatory_site_id",
        "isoform_id",
        "site_id",
        "regulator",
        "regulator_class",
        "genomic_start",
        "genomic_end",
        "accessibility",
        "evidence_tier",
    ),
    "regulator_abundance.csv": (
        "population",
        "regulator",
        "mean_umi_per_cell",
    ),
    "interaction_scores.csv": (
        "population",
        "isoform_id",
        "site_id",
        "regulatory_site_id",
        "regulator",
        "regulator_class",
        "model_weight",
        "accessibility",
        "evidence_factor",
        "evidence_tier",
        "abundance_factor",
        "interaction_score",
        "score_status",
    ),
}

OPTIONAL_UPSTREAM_TABLES: dict[str, tuple[str, ...]] = {
    "pas_sites.csv": ("site_id", "chr", "start", "end", "strand", "gene_id"),
    "cpa_regulatory_edges.csv": ("source", "factor", "correlation_r", "p_value", "evidence_tier"),
    "cpa_expression.csv": ("population", "factor", "mean_expr", "pct_expressing"),
}

CORE_BUNDLE_FILES: frozenset[str] = frozenset(
    (*REQUIRED_UPSTREAM_TABLES.keys(), "apa_metric_registry.json")
)

UPSTREAM_EVIDENCE_CATEGORIES: tuple[str, ...] = (
    "structural",
    "annotation_derived",
    "experimental_observation",
    "inferred_candidate",
)

UPSTREAM_TO_EXPERIMENTAL_EVIDENCE_CATEGORY: dict[str, str] = {
    "structural": "structural",
    "annotation_derived": "annotation_derived",
    "experimental_observation": "observed",
    "inferred_candidate": "inferred_candidate",
}

_VALID_CATEGORY_NAMES: frozenset[str] = frozenset(UPSTREAM_EVIDENCE_CATEGORIES) | frozenset(EDGE_CATEGORIES)
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")

UPSTREAM_TO_EXPERIMENTAL_NODE_MAP: dict[str, str] = {
    "population": "population",
    "gene": "gene",
    "PAS": "pas",
    "UTR_isoform": "utr_isoform",
    "regulatory_region": "regulatory_region",
    "RBP": "regulator",
    "ARE-BP": "regulator",
    "miRNA": "regulator",
    "cpa_factor": "cpa_factor",
}

UPSTREAM_TO_EXPERIMENTAL_EDGE_MAP: dict[str, tuple[str, str, str]] = {
    "gene_has_PAS": ("gene", "has_pas", "pas"),
    "PAS_defines_candidate_isoform": ("pas", "defines_isoform", "utr_isoform"),
    "contains_site": ("utr_isoform", "contains_site", "regulatory_region"),
    "uses_isoform": ("population", "uses_isoform", "utr_isoform"),
    "expresses_gene": ("population", "expresses_gene", "gene"),
    "expresses_regulator": ("population", "expresses_regulator", "regulator"),
    "candidate_binding": ("regulatory_region", "candidate_binding", "regulator"),
    "candidate_regulation": ("regulator", "candidate_regulation", "gene"),
    "modulates_apa": ("cpa_factor", "modulates_apa", "gene"),
}


@dataclass(frozen=True)
class UpstreamValidationReport:
    """Validation report for a `utrnet-graph/v0.1` gene output directory or GraphML artifact."""

    valid: bool
    upstream_schema_version: str
    source_path: str
    present_tables: list[str]
    row_counts: dict[str, int]
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    bundle_integrity: str = "not_checked"
    verified_files: int = 0
    manifest_path: str | None = None


@dataclass(frozen=True)
class SchemaCompatibilityReport:
    """Strict bidirectional compatibility check between `utrnet-graph/v0.1` and `cell-regulatory-state/v0.1`."""

    compatible: bool
    upstream_schema_version: str
    experimental_schema_version: str
    upstream_report: UpstreamValidationReport
    experimental_report: ValidationReport
    entity_conservation_checks: dict[str, bool]
    errors: list[str] = field(default_factory=list)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _resolve_safe_bundle_path(rel_path: Any, bundle_root: Path) -> tuple[Path | None, str | None]:
    """Validate that a manifest path is a safe relative POSIX path inside `bundle_root`."""
    if not isinstance(rel_path, str) or not rel_path or rel_path.strip() != rel_path:
        return None, f"Manifest file path must be a non-empty relative string, got {rel_path!r}"
    if "\\" in rel_path or "\x00" in rel_path:
        return None, f"Manifest file path must use relative POSIX separators without null bytes: {rel_path!r}"

    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or rel_path.startswith("/") or ".." in posix.parts:
        return None, f"Unsafe manifest path traversal or absolute path rejected: {rel_path!r}"
    if not posix.parts or rel_path in (".", "./") or ":" in posix.parts[0]:
        return None, f"Unsafe or non-relative manifest path rejected: {rel_path!r}"

    resolved = (bundle_root / posix).resolve()
    if not resolved.is_relative_to(bundle_root):
        return None, f"Manifest path escapes bundle root {bundle_root}: {rel_path!r}"
    return resolved, None


def _resolve_bundle_layout(gene_dir: Path) -> tuple[Path, Path | None, Path, bool]:
    """Detect whether `gene_dir` is a bundle directory, parent output dir, or legacy directory."""
    direct_manifest = gene_dir / MANIFEST_FILENAME
    if direct_manifest.exists():
        return gene_dir, None, direct_manifest, True

    child_bundle = gene_dir / BUNDLE_SUBDIR_NAME
    child_manifest = child_bundle / MANIFEST_FILENAME
    if child_manifest.exists():
        return child_bundle, gene_dir, child_manifest, True

    if child_bundle.is_dir():
        if (child_bundle / "apa_profiles.csv").exists() or not (gene_dir / "apa_profiles.csv").exists():
            return child_bundle, gene_dir, child_manifest, False

    return gene_dir, None, direct_manifest, False


def _validate_manifest_file_entries(
    files_obj: Any,
    bundle_dir: Path,
    *,
    verify_checksums: bool,
) -> tuple[list[str], int]:
    errors: list[str] = []
    verified_files = 0
    if not isinstance(files_obj, dict) or not files_obj:
        return ["Manifest 'files' must be a non-empty object mapping relative paths to metadata"], 0

    missing_core = sorted(CORE_BUNDLE_FILES - set(files_obj.keys()))
    if missing_core:
        errors.append(f"Manifest 'files' missing core bundle files: {missing_core}")

    bundle_root = bundle_dir.resolve()
    for rel_path, entry in files_obj.items():
        target, path_err = _resolve_safe_bundle_path(rel_path, bundle_root)
        if path_err is not None or target is None:
            errors.append(path_err or f"Invalid manifest file path: {rel_path!r}")
            continue
        if not isinstance(entry, dict):
            errors.append(f"Manifest entry for {rel_path!r} must be a dictionary")
            continue

        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            errors.append(f"Manifest entry for {rel_path!r} missing valid 64-char sha256 digest")
            continue

        has_bytes = "bytes" in entry
        has_size_bytes = "size_bytes" in entry
        expected_size: int | None = None
        if has_bytes:
            if not _is_nonneg_int(entry["bytes"]):
                errors.append(f"Manifest entry for {rel_path!r} has invalid 'bytes' field: {entry['bytes']!r}")
                continue
            expected_size = int(entry["bytes"])
        if has_size_bytes:
            if not _is_nonneg_int(entry["size_bytes"]):
                errors.append(
                    f"Manifest entry for {rel_path!r} has invalid 'size_bytes' field: {entry['size_bytes']!r}"
                )
                continue
            if expected_size is not None and int(entry["size_bytes"]) != expected_size:
                errors.append(
                    f"Manifest entry for {rel_path!r} has conflicting 'bytes' ({expected_size}) "
                    f"and 'size_bytes' ({entry['size_bytes']})"
                )
                continue
            expected_size = int(entry["size_bytes"])

        if verify_checksums:
            if not target.is_file():
                errors.append(f"Manifest-listed file missing on disk: {rel_path!r}")
                continue
            actual_size = target.stat().st_size
            if expected_size is not None and actual_size != expected_size:
                errors.append(
                    f"Byte size mismatch for {rel_path!r}: expected {expected_size} bytes, got {actual_size}"
                )
                continue
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha.lower():
                errors.append(
                    f"SHA-256 checksum mismatch for {rel_path!r}: expected {expected_sha.lower()}, got {actual_sha}"
                )
                continue
            verified_files += 1

    return errors, verified_files


def _validate_category_and_entity_fields(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    ev_cats = manifest.get("evidence_categories")
    if isinstance(ev_cats, list):
        if not ev_cats or not all(isinstance(c, str) and bool(c.strip()) for c in ev_cats):
            errors.append("Manifest 'evidence_categories' list must contain non-empty strings")
        elif any(c not in _VALID_CATEGORY_NAMES for c in ev_cats):
            unknown = [c for c in ev_cats if c not in _VALID_CATEGORY_NAMES]
            errors.append(f"Manifest 'evidence_categories' contains unrecognized categories: {unknown}")
    elif isinstance(ev_cats, dict):
        if not ev_cats or not all(isinstance(k, str) and bool(k.strip()) for k in ev_cats):
            errors.append("Manifest 'evidence_categories' mapping must contain non-empty string keys")
        elif any(k not in _VALID_CATEGORY_NAMES for k in ev_cats):
            unknown = [k for k in ev_cats if k not in _VALID_CATEGORY_NAMES]
            errors.append(f"Manifest 'evidence_categories' contains unrecognized categories: {unknown}")
    else:
        errors.append("Manifest 'evidence_categories' must be a non-empty list or dict")

    rel_cats = manifest.get("relationship_categories")
    if isinstance(rel_cats, dict):
        if not rel_cats or not all(isinstance(k, str) and bool(k.strip()) for k in rel_cats):
            errors.append("Manifest 'relationship_categories' mapping must have non-empty string keys")
        else:
            for rel_name, cat_val in rel_cats.items():
                if isinstance(cat_val, str):
                    if not cat_val.strip() or cat_val not in _VALID_CATEGORY_NAMES:
                        errors.append(
                            f"Manifest 'relationship_categories[{rel_name!r}]' has invalid category {cat_val!r}"
                        )
                elif not isinstance(cat_val, (list, dict)) or len(cat_val) == 0:
                    errors.append(
                        f"Manifest 'relationship_categories[{rel_name!r}]' must be a valid category or non-empty container"
                    )
    elif isinstance(rel_cats, list):
        if not rel_cats or not all(isinstance(c, str) and bool(c.strip()) for c in rel_cats):
            errors.append("Manifest 'relationship_categories' list must contain non-empty strings")
    else:
        errors.append("Manifest 'relationship_categories' must be a non-empty dict or list")

    entities = manifest.get("entities")
    if isinstance(entities, dict):
        if not entities or not all(isinstance(k, str) and bool(k.strip()) for k in entities):
            errors.append("Manifest 'entities' mapping must have non-empty string keys")
        else:
            for ent_name, ent_val in entities.items():
                if not (_is_nonneg_int(ent_val) or isinstance(ent_val, (list, dict))):
                    errors.append(
                        f"Manifest 'entities[{ent_name!r}]' must be a non-negative int, list, or dict"
                    )
    elif isinstance(entities, list):
        if not entities or not all(isinstance(e, str) and bool(e.strip()) for e in entities):
            errors.append("Manifest 'entities' list must contain non-empty strings")
    else:
        errors.append("Manifest 'entities' must be a non-empty dict or list")

    rel_counts = manifest.get("relationship_counts")
    if not isinstance(rel_counts, dict) or not rel_counts:
        errors.append("Manifest 'relationship_counts' must be a non-empty dict of relationship counts")
    else:
        for rel_name, count_val in rel_counts.items():
            if not isinstance(rel_name, str) or not rel_name.strip() or not _is_nonneg_int(count_val):
                errors.append(
                    f"Manifest 'relationship_counts' entry ({rel_name!r}: {count_val!r}) must map str -> non-negative int"
                )

    return errors


def _validate_source_snapshot(
    manifest: dict[str, Any],
    bundle_dir: Path,
    source_dir: Path | None,
    *,
    verify_checksums: bool,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    if "source_snapshot" not in manifest or manifest["source_snapshot"] is None:
        return errors, warnings

    snap = manifest["source_snapshot"]
    if not isinstance(snap, dict):
        errors.append("Manifest 'source_snapshot' must be a JSON object when provided")
        return errors, warnings
    if not snap:
        warnings.append("Manifest 'source_snapshot' is empty")
        return errors, warnings

    if source_dir is None or bundle_dir != source_dir / BUNDLE_SUBDIR_NAME:
        return errors, warnings

    if "files" in snap:
        snap_files = snap["files"]
        if not isinstance(snap_files, dict) or not snap_files:
            warnings.append("Manifest 'source_snapshot.files' is malformed or empty")
            return errors, warnings
    else:
        snap_files = {
            k: v
            for k, v in snap.items()
            if isinstance(v, dict) and any(field in v for field in ("sha256", "bytes", "size_bytes"))
        }

    source_root = source_dir.resolve()
    for rel_path, meta in snap_files.items():
        target, path_err = _resolve_safe_bundle_path(rel_path, source_root)
        if path_err is not None or target is None:
            errors.append(f"Unsafe path in 'source_snapshot': {path_err}")
            continue
        if not isinstance(meta, dict):
            warnings.append(f"Malformed 'source_snapshot' entry for {rel_path!r}")
            continue
        expected_sha = meta.get("sha256")
        if expected_sha is not None and not _is_valid_sha256(expected_sha):
            warnings.append(f"Malformed sha256 in 'source_snapshot' for {rel_path!r}")
            continue
        if verify_checksums and target.is_file() and isinstance(expected_sha, str):
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha.lower():
                warnings.append(
                    f"Parent directory file {rel_path!r} differs from 'source_snapshot' digest"
                )
    return errors, warnings


def _validate_manifest_file(
    manifest_file: Path,
    bundle_dir: Path,
    source_dir: Path | None,
    *,
    verify_checksums: bool,
) -> tuple[dict[str, Any] | None, list[str], list[str], int]:
    errors: list[str] = []
    warnings: list[str] = []
    if not manifest_file.is_file():
        return None, [f"Manifest path is not a regular file: {manifest_file}"], warnings, 0

    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"Failed to parse {manifest_file}: {exc}"], warnings, 0

    if not isinstance(manifest, dict):
        return None, [f"Manifest {manifest_file} must decode to a JSON object"], warnings, 0

    if manifest.get("contract_version") != UPSTREAM_SCHEMA_VERSION:
        errors.append(
            f"Expected manifest contract_version={UPSTREAM_SCHEMA_VERSION!r}, "
            f"got {manifest.get('contract_version')!r}"
        )

    errors.extend(_validate_category_and_entity_fields(manifest))
    file_errors, verified_files = _validate_manifest_file_entries(
        manifest.get("files"),
        bundle_dir,
        verify_checksums=verify_checksums,
    )
    errors.extend(file_errors)

    registry_path = bundle_dir / "apa_metric_registry.json"
    if registry_path.is_file():
        try:
            reg_obj = json.loads(registry_path.read_text(encoding="utf-8"))
            if not isinstance(reg_obj, dict):
                errors.append("apa_metric_registry.json must decode to a JSON object")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"Failed to parse apa_metric_registry.json: {exc}")

    snap_errors, snap_warnings = _validate_source_snapshot(
        manifest,
        bundle_dir,
        source_dir,
        verify_checksums=verify_checksums,
    )
    errors.extend(snap_errors)
    warnings.extend(snap_warnings)
    return manifest, errors, warnings, verified_files


def _validate_upstream_tables(
    table_dir: Path,
) -> tuple[list[str], dict[str, int], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    present_tables: list[str] = []
    row_counts: dict[str, int] = {}

    for table_name, req_cols in REQUIRED_UPSTREAM_TABLES.items():
        fpath = table_dir / table_name
        if not fpath.is_file():
            errors.append(f"Missing required upstream table {table_name!r} in {table_dir}")
            continue
        present_tables.append(table_name)
        df_head = pd.read_csv(fpath, nrows=5)
        missing_cols = [c for c in req_cols if c not in df_head.columns]
        if missing_cols:
            errors.append(f"Table {table_name!r} missing required columns: {missing_cols}")
        with fpath.open("r", encoding="utf-8") as fh:
            n_rows = max(sum(1 for _ in fh) - 1, 0)
        row_counts[table_name] = n_rows
        if n_rows == 0 and table_name in ("apa_profiles.csv", "utr_isoforms.csv"):
            errors.append(f"Required core upstream table {table_name!r} has 0 rows")

    for opt_name, opt_cols in OPTIONAL_UPSTREAM_TABLES.items():
        fpath = table_dir / opt_name
        if fpath.is_file():
            present_tables.append(opt_name)
            df_head = pd.read_csv(fpath, nrows=5)
            missing_cols = [c for c in opt_cols if c not in df_head.columns]
            if missing_cols:
                warnings.append(f"Optional table {opt_name!r} missing columns: {missing_cols}")
            with fpath.open("r", encoding="utf-8") as fh:
                row_counts[opt_name] = max(sum(1 for _ in fh) - 1, 0)

    return present_tables, row_counts, errors, warnings


def validate_utrnet_upstream_directory(
    gene_dir: Path | str,
    *,
    raise_on_error: bool = True,
    require_manifest: bool = False,
    verify_checksums: bool = True,
) -> UpstreamValidationReport:
    """Validate that a directory or `utrnet-graph-v0.1` bundle conforms to `utrnet-graph/v0.1`."""
    gene_dir = Path(gene_dir)
    if not gene_dir.exists() or not gene_dir.is_dir():
        err = f"Upstream directory does not exist: {gene_dir}"
        report = UpstreamValidationReport(
            valid=False,
            upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
            source_path=str(gene_dir),
            present_tables=[],
            row_counts={},
            errors=[err],
            warnings=[],
            bundle_integrity="invalid" if require_manifest else "not_checked",
            verified_files=0,
            manifest_path=None,
        )
        if raise_on_error:
            raise ValueError(err)
        return report

    bundle_dir, source_dir, manifest_file, manifest_detected = _resolve_bundle_layout(gene_dir)
    present_tables, row_counts, errors, warnings = _validate_upstream_tables(bundle_dir)

    manifest_path: str | None = str(manifest_file) if manifest_file.exists() else None
    verified_files = 0
    if manifest_detected or require_manifest:
        if not manifest_file.exists():
            manifest_errors = [f"Missing required upstream manifest {MANIFEST_FILENAME!r} in {bundle_dir}"]
            manifest_warnings: list[str] = []
        else:
            _, manifest_errors, manifest_warnings, verified_files = _validate_manifest_file(
                manifest_file,
                bundle_dir,
                source_dir,
                verify_checksums=verify_checksums,
            )
        errors.extend(manifest_errors)
        warnings.extend(manifest_warnings)
        if manifest_errors or errors:
            bundle_integrity = "invalid"
        elif verify_checksums:
            bundle_integrity = "valid"
        else:
            bundle_integrity = "not_checked"
    else:
        bundle_integrity = "not_checked"

    report = UpstreamValidationReport(
        valid=len(errors) == 0,
        upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
        source_path=str(gene_dir),
        present_tables=sorted(present_tables),
        row_counts=row_counts,
        errors=errors,
        warnings=warnings,
        bundle_integrity=bundle_integrity,
        verified_files=verified_files,
        manifest_path=manifest_path,
    )
    if errors and raise_on_error:
        raise ValueError("Invalid utrnet-graph/v0.1 upstream directory:\n- " + "\n- ".join(errors))
    return report


def validate_utrnet_graphml(
    graphml_path: Path | str,
    *,
    raise_on_error: bool = True,
) -> UpstreamValidationReport:
    """Validate that a GraphML artifact from `scpolaseq_utrnet` conforms to `utrnet-graph/v0.1`."""
    graphml_path = Path(graphml_path)
    errors: list[str] = []
    warnings: list[str] = []
    if not graphml_path.exists():
        errors.append(f"GraphML file does not exist: {graphml_path}")
        report = UpstreamValidationReport(
            valid=False,
            upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
            source_path=str(graphml_path),
            present_tables=[],
            row_counts={},
            errors=errors,
        )
        if raise_on_error:
            raise ValueError("\n".join(errors))
        return report

    g = nx.read_graphml(graphml_path)
    for nid, attrs in g.nodes(data=True):
        kind = str(attrs.get("kind", ""))
        nid_s = str(nid)
        is_regulator_node = nid_s.startswith("regulator:")
        if kind not in UPSTREAM_TO_EXPERIMENTAL_NODE_MAP and not is_regulator_node:
            errors.append(f"Node {nid!r} has unrecognized upstream kind={kind!r}")

    for u, v, eattrs in g.edges(data=True):
        ekind = str(eattrs.get("kind", ""))
        if ekind and ekind not in UPSTREAM_TO_EXPERIMENTAL_EDGE_MAP:
            warnings.append(f"Edge ({u}, {v}) has non-canonical kind={ekind!r}")
        ev = str(eattrs.get("evidence", "unknown"))
        if ev not in EVIDENCE_TIER_TO_ID:
            errors.append(f"Edge ({u}, {v}) has unrecognized evidence tier {ev!r}")

    report = UpstreamValidationReport(
        valid=len(errors) == 0,
        upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
        source_path=str(graphml_path),
        present_tables=[graphml_path.name],
        row_counts={"nodes": g.number_of_nodes(), "edges": g.number_of_edges()},
        errors=errors,
        warnings=warnings,
    )
    if errors and raise_on_error:
        raise ValueError("Invalid utrnet-graph/v0.1 GraphML:\n- " + "\n- ".join(errors))
    return report


def _check_evidence_category_preservation(
    manifest_path: str | None,
    exp_report: ValidationReport,
    has_candidate_scores: bool,
) -> bool:
    exp_cats = set(exp_report.edge_categories_present)
    if exp_cats != set(EDGE_CATEGORIES):
        return False
    if manifest_path is None:
        return True

    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        return False
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False

    ev_cats = manifest.get("evidence_categories")
    if isinstance(ev_cats, list):
        raw_cats = ev_cats
    elif isinstance(ev_cats, dict):
        raw_cats = list(ev_cats.keys())
    else:
        return False

    if not raw_cats:
        return False
    mapped = set()
    for cat in raw_cats:
        if not isinstance(cat, str) or cat not in _VALID_CATEGORY_NAMES:
            return False
        mapped.add(UPSTREAM_TO_EXPERIMENTAL_EVIDENCE_CATEGORY.get(cat, cat))

    required_mapped = {"structural", "annotation_derived", "observed"}
    if has_candidate_scores:
        required_mapped.add("inferred_candidate")
    return required_mapped.issubset(mapped) and mapped.issubset(exp_cats)


def verify_upstream_to_cell_state_compatibility(
    gene_dir: Path | str,
    *,
    raise_on_error: bool = True,
    require_manifest: bool = False,
    verify_checksums: bool = True,
) -> SchemaCompatibilityReport:
    """Verify strict bidirectional schema compatibility between `utrnet-graph/v0.1` and `cell-regulatory-state/v0.1`."""
    gene_dir = Path(gene_dir)
    up_report = validate_utrnet_upstream_directory(
        gene_dir,
        raise_on_error=False,
        require_manifest=require_manifest,
        verify_checksums=verify_checksums,
    )
    errors: list[str] = list(up_report.errors)

    target_dir = (
        _resolve_bundle_layout(gene_dir)[0]
        if gene_dir.exists() and gene_dir.is_dir()
        else gene_dir
    )
    required_present = target_dir.is_dir() and all(
        (target_dir / tbl).is_file() for tbl in REQUIRED_UPSTREAM_TABLES
    )
    if not required_present:
        exp_report = ValidationReport(
            valid=False,
            schema_version=SCHEMA_VERSION,
            node_counts={},
            edge_counts={},
            edge_categories_present=[],
            errors=["Cannot construct cell-regulatory-state/v0.1 graph without required upstream tables"],
        )
        checks = {
            "population_count_matches": False,
            "gene_count_is_one": False,
            "pas_count_matches": False,
            "utr_isoform_count_matches": False,
            "regulatory_region_count_matches": False,
            "regulator_count_matches": False,
            "all_mapped_edges_canonical": False,
            "x_missing_mask_preserved": False,
            "edge_attr_missing_mask_preserved": False,
            "evidence_categories_preserved": False,
        }
        compat = SchemaCompatibilityReport(
            compatible=False,
            upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
            experimental_schema_version=SCHEMA_VERSION,
            upstream_report=up_report,
            experimental_report=exp_report,
            entity_conservation_checks=checks,
            errors=errors,
        )
        if raise_on_error:
            raise ValueError("Schema compatibility check failed:\n- " + "\n- ".join(errors))
        return compat

    data = from_utrnet_directory(target_dir)
    exp_report = validate_cell_regulatory_state(data, raise_on_error=False)
    errors.extend(exp_report.errors)

    profiles = pd.read_csv(target_dir / "apa_profiles.csv")
    isoforms = pd.read_csv(target_dir / "utr_isoforms.csv")
    scores = pd.read_csv(
        target_dir / "interaction_scores.csv",
        usecols=["regulatory_site_id", "regulator", "evidence_tier"],
    )

    expected_pops = int(profiles["celltype_corrected"].nunique())
    expected_pas = int(profiles["site_id"].nunique())
    active_sites = set(profiles["site_id"].unique())
    expected_iso = int(isoforms[isoforms["site_id"].isin(active_sites)]["isoform_id"].nunique())
    expected_reg_regions = int(scores["regulatory_site_id"].nunique()) if not scores.empty else 0
    expected_regulators = int(scores["regulator"].nunique()) if not scores.empty else 0

    x_masks_preserved = bool(data.node_types) and all(
        hasattr(data[nt], "x_missing_mask")
        and data[nt].x_missing_mask.dtype == torch.bool
        and data[nt].x_missing_mask.shape == data[nt].x.shape
        for nt in data.node_types
    )
    edge_masks_preserved = bool(data.edge_types) and all(
        hasattr(data[et], "edge_attr_missing_mask")
        and data[et].edge_attr_missing_mask.dtype == torch.bool
        and data[et].edge_attr_missing_mask.shape == data[et].edge_attr.shape
        for et in data.edge_types
    )
    evidence_preserved = _check_evidence_category_preservation(
        up_report.manifest_path,
        exp_report,
        has_candidate_scores=not scores.empty,
    )

    checks = {
        "population_count_matches": exp_report.node_counts.get("population", -1) == expected_pops,
        "gene_count_is_one": exp_report.node_counts.get("gene", -1) == 1,
        "pas_count_matches": exp_report.node_counts.get("pas", -1) == expected_pas,
        "utr_isoform_count_matches": exp_report.node_counts.get("utr_isoform", -1) == expected_iso,
        "regulatory_region_count_matches": exp_report.node_counts.get("regulatory_region", -1) == expected_reg_regions,
        "regulator_count_matches": exp_report.node_counts.get("regulator", -1) == expected_regulators,
        "all_mapped_edges_canonical": all(et in CANONICAL_EDGE_TYPES for et in data.edge_types),
        "x_missing_mask_preserved": x_masks_preserved,
        "edge_attr_missing_mask_preserved": edge_masks_preserved,
        "evidence_categories_preserved": evidence_preserved,
    }
    for cname, ok in checks.items():
        if not ok:
            errors.append(f"Entity conservation check failed: {cname}")

    graphml_dir = target_dir / "graphs"
    if graphml_dir.exists():
        for gml in sorted(graphml_dir.glob("*.graphml"))[:2]:
            gml_up = validate_utrnet_graphml(gml, raise_on_error=False)
            errors.extend(gml_up.errors)
            gml_data = from_graphml(gml)
            gml_exp = validate_cell_regulatory_state(gml_data, raise_on_error=False)
            errors.extend(gml_exp.errors)

    compat = SchemaCompatibilityReport(
        compatible=len(errors) == 0,
        upstream_schema_version=UPSTREAM_SCHEMA_VERSION,
        experimental_schema_version=SCHEMA_VERSION,
        upstream_report=up_report,
        experimental_report=exp_report,
        entity_conservation_checks=checks,
        errors=errors,
    )
    if errors and raise_on_error:
        raise ValueError("Schema compatibility check failed:\n- " + "\n- ".join(errors))
    return compat
