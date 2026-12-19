#!/usr/bin/env python3
"""DeepThought end-to-end benchmark & validation runner for UTRNNet v0.2 (Stages 0-3)."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator, Sequence

# Resolve `src/` cleanly whether executed as `python scripts/run_utrnnet_v02_deepthought.py` or imported
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from utrnnet.data.factorized_mammary import (
    FactorizedMammaryDataset,
    _safe_torch_load_graph,
    build_synthetic_mammary_cohort,
)
from utrnnet.evaluation.ifibyne_validation import (
    build_synthetic_ifibyne_cohort,
    run_ifibyne_validation_suite,
)
from utrnnet.evaluation.longitudinal_benchmarks import (
    LongitudinalBenchmarkConfig,
    run_longitudinal_field_benchmark,
)
from utrnnet.evaluation.uncertainty import (
    build_and_verify_phase2_replay_manifest,
    build_longitudinal_provenance_audit,
    paired_block_bootstrap_ci,
)
import utrnnet.evaluation.v02_baselines as v02_baselines_mod
from utrnnet.evaluation.v02_baselines import (
    V02BenchmarkConfig,
    run_v02_simplex_benchmark,
)
from utrnnet.models.longitudinal_field import (
    EpochTransportCoupling,
    LongitudinalPushforwardDataset,
    assert_no_cell_level_pairing,
    build_synthetic_longitudinal_cohort,
)
from utrnnet.models.simplex_field import (
    compute_active_pas_mask,
    derive_apa_metrics_from_simplex_torch,
)
from utrnnet.tahoe.mammary_compatibility import (
    SYNTHETIC_CALIBRATION_TAG,
    run_gate4_mammary_tahoe_audit,
)
from utrnnet.training.perturbation_calibration import (
    PerturbationCalibrationConfig,
    calibrate_perturbation_model,
    load_perturbation_checkpoint,
)
from utrnnet.training.trainer import resolve_device, set_reproducible_seed

REPORT_VERSION = "utrnnet-deepthought-v0.2-report/v1.0"
DEFAULT_MAX_CHECKSUM_BYTES = 1_000_000_000  # Skip >1 GB matrices only for diagnostics unless --verify-all-checksums
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_INVALID_META_TOKENS = {"", "nan", "none", "null", "na", "unknown"}
_SAMPLE_BLOCK_COLUMNS: tuple[tuple[str, str], ...] = (
    ("replicate_id", "replicate_block"),
    ("library_id", "library_block"),
    ("donor_id", "donor_block"),
    ("sample_group", "sample_group_replicate_block"),
    ("sample_id", "library_block"),
)
_PRODUCER_REVISION_KEYS: tuple[str, ...] = (
    "producer_git_revision",
    "producer_revision",
    "generator_commit",
    "producer_commit",
    "git_commit",
    "created_by_commit",
    "commit_sha",
)


def _hash_id_list(ids: Sequence[str]) -> str:
    """Deterministic SHA-256 digest of a sorted unique-preserved ID membership list."""
    canonical = json.dumps(sorted(str(x) for x in ids), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _scaffold_gene_ids(scaffold: HeteroData) -> list[str]:
    g_store = scaffold["gene"]
    n_genes = int(g_store.x.shape[0])
    for attr in ("ensembl_ids_mouse", "node_ids"):
        vals = getattr(g_store, attr, None)
        if vals is not None and len(vals) == n_genes:
            return [str(x) for x in vals]
    return [f"gene_idx:{i}" for i in range(n_genes)]


def _extract_revision_from_mapping(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    for key in _PRODUCER_REVISION_KEYS:
        val = payload.get(key)
        if isinstance(val, str) and val.strip() and val.strip().lower() not in _INVALID_META_TOKENS:
            return val.strip()
    nested = payload.get("provenance")
    if isinstance(nested, dict):
        for key in _PRODUCER_REVISION_KEYS:
            val = nested.get(key)
            if isinstance(val, str) and val.strip() and val.strip().lower() not in _INVALID_META_TOKENS:
                return val.strip()
    return None


def _extract_phase2_producer_revision(
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    scaffold: HeteroData | None = None,
) -> str:
    """Read Phase 2 producer revision strictly from artifact provenance (never copies runner HEAD)."""
    if bundle_dir is not None:
        manifest_path = bundle_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                rev = _extract_revision_from_mapping(json.loads(manifest_path.read_text(encoding="utf-8")))
                if rev is not None:
                    return rev
            except Exception:
                pass
    if scaffold_path is not None:
        meta_cand = Path(str(scaffold_path) + ".meta.json")
        if meta_cand.is_file():
            try:
                rev = _extract_revision_from_mapping(json.loads(meta_cand.read_text(encoding="utf-8")))
                if rev is not None:
                    return rev
            except Exception:
                pass
    if scaffold is not None:
        for key in _PRODUCER_REVISION_KEYS:
            val = getattr(scaffold, key, None)
            if isinstance(val, str) and val.strip() and val.strip().lower() not in _INVALID_META_TOKENS:
                return val.strip()
    return "unknown"


def _sha256_file(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def _git_info(repo_dir: Path) -> dict[str, str | None]:
    def _run(args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), *args],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0:
                val = proc.stdout.strip()
                return val or None
        except Exception:
            return None
        return None

    return {
        "commit_sha": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
    }


def _collect_environment_info(dev: torch.device) -> dict[str, Any]:
    try:
        import torch_geometric

        pyg_ver = getattr(torch_geometric, "__version__", "unknown")
    except Exception:
        pyg_ver = "unavailable"

    cuda_avail = bool(torch.cuda.is_available())
    cuda_name: str | None = None
    if cuda_avail:
        try:
            idx = dev.index if dev.type == "cuda" and dev.index is not None else 0
            cuda_name = torch.cuda.get_device_name(idx)
        except Exception:
            cuda_name = "cuda"

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "pyg_version": pyg_ver,
        "resolved_device": str(dev),
        "cuda_available": cuda_avail,
        "cuda_device_name": cuda_name,
        "cpu_count": os.cpu_count(),
    }


def _reset_cuda_peak(dev: torch.device) -> bool:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)
        return True
    return False


def _get_cuda_peak(dev: torch.device, active: bool) -> int | None:
    if active and dev.type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated(dev))
    return None


def _load_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = path.read_text(encoding="utf-8")
    suf = path.suffix.lower()
    if suf in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to parse YAML config files.") from exc
        loaded = yaml.safe_load(text)
    elif suf == ".json":
        loaded = json.loads(text)
    else:
        try:
            loaded = json.loads(text)
        except json.JSONDecodeError:
            import yaml

            loaded = yaml.safe_load(text)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {path} must deserialize to a mapping/dict.")
    return dict(loaded)


def _parse_stages(raw: str | Sequence[int | str]) -> list[int]:
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    if not tokens:
        raise ValueError("--stages must select at least one stage from {0, 1, 2, 3}.")
    stages: list[int] = []
    for tok in tokens:
        if tok not in {"0", "1", "2", "3"}:
            raise ValueError(f"Invalid stage {tok!r}; expected comma-separated subset of 0,1,2,3.")
        val = int(tok)
        if val not in stages:
            stages.append(val)
    return stages


def _parse_csv(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        items = [t.strip() for t in raw.split(",") if t.strip()]
    else:
        items = [str(t).strip() for t in raw if str(t).strip()]
    if not items:
        raise ValueError("Expected non-empty comma-separated list.")
    return items


def _normalize_tier(tier: str) -> str:
    low = tier.strip().lower().replace("-", "_")
    if low in ("tier_a", "tiera"):
        return "tier_a"
    if low in ("tier_b", "tierb", "all"):
        return "tier_b"
    if low in ("tier_b_only", "tierbonly"):
        return "tier_b_only"
    raise ValueError(f"Unsupported tier {tier!r}; expected tier_a, tier_b, or tier_b_only.")


def _normalize_split(split_strategy: str) -> str:
    low = split_strategy.strip().lower()
    if low in ("replicate", "gene", "epoch"):
        return low
    raise ValueError(f"Unsupported split strategy {split_strategy!r}; expected replicate, gene, or epoch.")


# ---------------------------------------------------------------------------
# Stage 0: Bundle Checksums + Phase 2 Replay Manifest
# ---------------------------------------------------------------------------


def _parse_and_validate_checksums_file(checksum_path: Path) -> tuple[dict[str, str], list[str]]:
    if not checksum_path.is_file():
        raise RuntimeError(f"Bundle integrity check failed: missing checksum manifest {checksum_path}")

    entries: dict[str, str] = {}
    malformed: list[str] = []
    for lineno, raw_line in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            malformed.append(f"line {lineno}: expected '<sha256> <path>', got {raw_line!r}")
            continue
        expected_sha = parts[0].strip().lower()
        rel_raw = parts[1].strip()
        if rel_raw.startswith("*"):
            rel_raw = rel_raw[1:]
        while rel_raw.startswith("./"):
            rel_raw = rel_raw[2:]
        if not _HEX64_RE.match(expected_sha):
            malformed.append(f"line {lineno}: invalid SHA-256 digest {parts[0]!r}")
            continue
        if not rel_raw:
            malformed.append(f"line {lineno}: empty relative path")
            continue
        rel_path_obj = Path(rel_raw)
        if rel_path_obj.is_absolute() or ".." in rel_path_obj.parts:
            malformed.append(f"line {lineno}: unsafe path {rel_raw!r}")
            continue
        rel = rel_path_obj.as_posix()
        if rel in entries and entries[rel] != expected_sha:
            malformed.append(f"line {lineno}: conflicting duplicate digest for {rel!r}")
            continue
        entries[rel] = expected_sha

    if malformed:
        raise RuntimeError(
            f"Bundle checksum manifest {checksum_path} is malformed ({len(malformed)} error(s)): "
            f"{malformed[:5]}"
        )
    if not entries:
        raise RuntimeError(f"Bundle checksum manifest {checksum_path} contains zero checksum entries.")
    return entries, malformed


def _verify_bundle_checksums(
    bundle_dir: Path,
    *,
    verify_all: bool = False,
    required_rel_paths: Sequence[str] = (),
    allow_partial_for_diagnostics: bool = False,
) -> dict[str, Any]:
    checksum_path = bundle_dir / "checksums.sha256"
    entries, malformed = _parse_and_validate_checksums_file(checksum_path)
    req_norm = list(dict.fromkeys(Path(p).as_posix().lstrip("./") for p in required_rel_paths))
    req_set = set(req_norm)

    verified: list[str] = []
    skipped_large: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []

    for rel, expected_sha in entries.items():
        fpath = bundle_dir / rel
        if not fpath.is_file():
            missing.append(rel)
            continue
        size = fpath.stat().st_size
        if not verify_all and size > DEFAULT_MAX_CHECKSUM_BYTES:
            skipped_large.append({"path": rel, "size_bytes": int(size), "expected_sha256": expected_sha})
            continue
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected_sha:
            mismatched.append({"path": rel, "expected": expected_sha, "actual": actual_sha})
        else:
            verified.append(rel)

    verified_set = set(verified)
    unverified_required = [r for r in req_norm if r not in verified_set]
    skipped_required = [s["path"] for s in skipped_large if s["path"] in req_set]

    if missing or mismatched:
        raise RuntimeError(
            f"Bundle checksum verification failed in {bundle_dir}: "
            f"missing={missing}, mismatched={mismatched}"
        )
    if len(verified) == 0:
        raise RuntimeError(
            f"Bundle checksum verification failed in {bundle_dir}: verified 0 files "
            f"(skipped_large={[s['path'] for s in skipped_large]})."
        )
    if skipped_required:
        raise RuntimeError(
            f"Bundle checksum verification failed in {bundle_dir}: consumed asset(s) exceed "
            f"{DEFAULT_MAX_CHECKSUM_BYTES} bytes and were not verified: {skipped_required}. "
            "Pass --verify-all-checksums."
        )
    if unverified_required:
        raise RuntimeError(
            f"Bundle checksum verification failed in {bundle_dir}: consumed asset(s) are missing "
            f"or uncovered by checksums.sha256: {unverified_required}."
        )
    if skipped_large and not allow_partial_for_diagnostics:
        skipped_names = [s["path"] for s in skipped_large]
        raise RuntimeError(
            f"Bundle integrity gate failed in {bundle_dir}: tracked large file(s) were skipped "
            f"without --verify-all-checksums: {skipped_names}. "
            "Training stages require fully verified inputs."
        )

    fully_verified = len(skipped_large) == 0
    status = "fully_verified" if fully_verified else "partial_large_files_skipped"
    return {
        "checksums_file_present": True,
        "checksums_file_sha256": _sha256_file(checksum_path),
        "verify_all_checksums": bool(verify_all),
        "verification_status": status,
        "fully_verified": fully_verified,
        "verified_count": len(verified),
        "verified_files": verified,
        "skipped_large_files": skipped_large,
        "missing_files": missing,
        "mismatched_files": mismatched,
        "malformed_lines": malformed,
        "unverified_required_files": unverified_required,
        "passed": fully_verified,
        "checksum_entries": entries,
    }


def _required_bundle_paths_for_stages(
    bundle_dir: Path,
    stages: Sequence[int],
    *,
    scaffold_path: Path | None,
    uses_runtime_bundle_scaffold: bool,
) -> list[str]:
    req: list[str] = ["manifest.json"]
    stage_set = set(stages)
    if stage_set & {1, 2, 3}:
        req.extend([
            "catalogs/genes_catalog_mm10.parquet",
            "catalogs/pas_catalog_22lib_consensus.parquet",
            "matrices/cell_by_gene_counts_index.json",
            "matrices/metacell_by_pas_counts.npz",
            "matrices/metacell_by_gene_counts.npz",
            "matrices/metacell_by_pas_reliable_mask.npz",
            "metadata/cell_metadata.parquet",
            "metadata/metacell_metadata.parquet",
        ])
        if uses_runtime_bundle_scaffold:
            req.append("matrices/cpa_rbp_expression_22lib_17states.tsv")
    if 2 in stage_set:
        req.extend([
            "dynamics/mammary_longitudinal_manifest_v0_2.json",
            "dynamics/ot_epoch_couplings_8epochs.npz",
        ])
        if (bundle_dir / "dynamics" / "cellrank2_transition_matrix.npz").is_file():
            req.append("dynamics/cellrank2_transition_matrix.npz")
    if scaffold_path is not None:
        try:
            rel_sc = scaffold_path.resolve().relative_to(bundle_dir.resolve()).as_posix()
            req.append(rel_sc)
        except ValueError:
            pass
    return list(dict.fromkeys(req))


def _verify_scaffold_and_manifest(
    bundle_dir: Path,
    scaffold_path: Path | None,
    checksum_entries: dict[str, str],
    *,
    explicit_scaffold: bool,
) -> dict[str, Any]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Bundle integrity check failed: missing manifest.json in {bundle_dir}")
    try:
        bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Bundle integrity check failed: malformed manifest.json in {bundle_dir}: {exc}") from exc
    if not isinstance(bundle_manifest, dict):
        raise RuntimeError(f"Bundle integrity check failed: manifest.json in {bundle_dir} must be a JSON object.")

    if scaffold_path is None:
        return bundle_manifest
    if not scaffold_path.is_file():
        raise FileNotFoundError(f"Scaffold file not found at {scaffold_path}")

    try:
        rel_sc = scaffold_path.resolve().relative_to(bundle_dir.resolve()).as_posix()
        inside_bundle = True
    except ValueError:
        rel_sc = scaffold_path.name
        inside_bundle = False

    actual_sha = _sha256_file(scaffold_path)
    expected_from_checksums = checksum_entries.get(rel_sc)
    expected_from_manifest: str | None = None
    for art in bundle_manifest.get("artifacts", []):
        if isinstance(art, dict) and art.get("path") == rel_sc and isinstance(art.get("sha256"), str):
            expected_from_manifest = art["sha256"].strip().lower()
            break

    if expected_from_checksums is not None and expected_from_manifest is not None:
        if expected_from_checksums != expected_from_manifest:
            raise RuntimeError(
                f"Manifest/checksum disagreement for scaffold {rel_sc!r}: "
                f"checksums.sha256={expected_from_checksums}, manifest.json={expected_from_manifest}"
            )
    expected_sha = expected_from_checksums or expected_from_manifest
    if expected_sha is None:
        kind = "explicit --scaffold-path" if explicit_scaffold else "scaffold"
        raise RuntimeError(
            f"Bundle integrity check failed: {kind} {scaffold_path} ({rel_sc!r}, inside_bundle={inside_bundle}) "
            "is not covered by checksums.sha256 or manifest.json."
        )
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Scaffold checksum mismatch for {scaffold_path}: expected={expected_sha}, actual={actual_sha}"
        )
    return bundle_manifest


def _run_shared_integrity_preflight(
    *,
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    explicit_scaffold: bool,
    stages: Sequence[int],
    tier: str,
    verify_all_checksums: bool,
    uses_runtime_bundle_scaffold: bool,
) -> tuple[dict[str, Any], Any, str]:
    """Run mandatory shared integrity preflight before dispatching ANY real stage."""
    if bundle_dir is None or not bundle_dir.is_dir():
        raise FileNotFoundError(
            f"Valid --bundle-dir (or MAMMARY_UTRNNET_BUNDLE) is required when not using --synthetic-smoke; "
            f"got {bundle_dir!r}"
        )
    has_training_stage = bool(set(stages) & {1, 2, 3})
    if explicit_scaffold and (scaffold_path is None or not scaffold_path.is_file()):
        raise FileNotFoundError(f"Explicit --scaffold-path not found: {scaffold_path!r}")
    if 0 in stages and (scaffold_path is None or not scaffold_path.is_file()):
        cand_root = bundle_dir / "mammary_static_scaffold_graph.pt"
        if not cand_root.is_file():
            raise FileNotFoundError(
                f"Stage 0 requires a Phase 2 scaffold file under {bundle_dir} or via --scaffold-path."
            )
        scaffold_path = cand_root

    required_paths = _required_bundle_paths_for_stages(
        bundle_dir,
        stages,
        scaffold_path=scaffold_path,
        uses_runtime_bundle_scaffold=uses_runtime_bundle_scaffold,
    )
    checksum_report = _verify_bundle_checksums(
        bundle_dir,
        verify_all=verify_all_checksums,
        required_rel_paths=required_paths,
        allow_partial_for_diagnostics=(not has_training_stage),
    )
    checksum_entries = checksum_report.pop("checksum_entries")
    _verify_scaffold_and_manifest(
        bundle_dir,
        scaffold_path,
        checksum_entries,
        explicit_scaffold=explicit_scaffold,
    )

    producer_rev = _extract_phase2_producer_revision(bundle_dir, scaffold_path)
    replay = None
    if scaffold_path is not None and scaffold_path.is_file():
        replay = build_and_verify_phase2_replay_manifest(
            bundle_dir,
            scaffold_path=scaffold_path,
            generator_commit=producer_rev,
            tier=tier,
            verify_via_phase3_loader=True,
        )
        if replay.scaffold_checksum_verified is not True:
            raise RuntimeError(
                f"Phase 2 replay manifest failed scaffold checksum verification "
                f"(scaffold_checksum_verified={replay.scaffold_checksum_verified!r}) for {scaffold_path}."
            )
        if not replay.schema_valid:
            raise RuntimeError(
                f"Phase 2 replay manifest schema validation failed for {scaffold_path}: {replay.schema_errors}"
            )
        if replay.phase3_loader_status == "conservation_mismatch":
            raise RuntimeError(
                f"Phase 2 replay manifest Phase 3 loader conservation mismatch: {replay.phase3_conservation}"
            )
        if has_training_stage and replay.phase3_loader_status != "verified":
            raise RuntimeError(
                f"Training stages require verified Phase 3 loader conservation, got "
                f"phase3_loader_status={replay.phase3_loader_status!r}."
            )

    if not checksum_report["fully_verified"]:
        print(
            f"WARNING: Partial diagnostic verification only ({checksum_report['verification_status']}): "
            f"skipped_large={[x['path'] for x in checksum_report['skipped_large_files']]}",
            file=sys.stderr,
        )
    return checksum_report, replay, producer_rev


def _create_synthetic_bundle_for_smoke(target_dir: Path, seed: int) -> tuple[Path, Path]:
    priors_dir = target_dir / "priors"
    priors_dir.mkdir(parents=True, exist_ok=True)
    scaffold, _ = build_synthetic_mammary_cohort(
        n_genes=6, n_train=24, n_val=8, n_test=8, include_tier_b_pal2017=True, seed=seed
    )
    scaffold_pt = priors_dir / "mammary_static_scaffold_graph.pt"
    torch.save(scaffold, scaffold_pt)
    sc_sha = _sha256_file(scaffold_pt)

    manifest_payload = {
        "schema_version": "synthetic-smoke-bundle/v0.2",
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "species": "Mus musculus",
        "genome_assembly": "GRCm38",
        "gene_annotation": "GENCODE_vM25",
        "artifacts": [
            {
                "path": "priors/mammary_static_scaffold_graph.pt",
                "size_bytes": int(scaffold_pt.stat().st_size),
                "sha256": sc_sha,
            }
        ],
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    man_sha = _sha256_file(manifest_path)

    checksums_path = target_dir / "checksums.sha256"
    checksums_path.write_text(
        f"{man_sha}  manifest.json\n{sc_sha}  priors/mammary_static_scaffold_graph.pt\n",
        encoding="utf-8",
    )
    return target_dir, scaffold_pt


def _run_stage_0(
    *,
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    stage_dir: Path,
    tier: str,
    synthetic_smoke: bool,
    verify_all_checksums: bool,
    seed: int,
    preflight_checksums: dict[str, Any] | None = None,
    preflight_replay: Any = None,
    producer_revision: str | None = None,
) -> dict[str, Any]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    replay_path = stage_dir / "phase2_replay_manifest.json"
    if synthetic_smoke:
        syn_dir, syn_scaffold = _create_synthetic_bundle_for_smoke(stage_dir / "_synthetic_bundle", seed=seed)
        eff_bundle = syn_dir
        eff_scaffold = syn_scaffold
        checksum_report = _verify_bundle_checksums(
            eff_bundle,
            verify_all=verify_all_checksums,
            required_rel_paths=["manifest.json", "priors/mammary_static_scaffold_graph.pt"],
        )
        checksum_report.pop("checksum_entries", None)
        eff_producer_rev = _extract_phase2_producer_revision(eff_bundle, eff_scaffold)
        replay = build_and_verify_phase2_replay_manifest(
            eff_bundle,
            scaffold_path=eff_scaffold,
            generator_commit=eff_producer_rev,
            tier=tier,
            verify_via_phase3_loader=True,
            output_manifest_path=replay_path,
        )
        if replay.scaffold_checksum_verified is not True:
            raise RuntimeError(
                f"Synthetic Stage 0 scaffold checksum verification failed: {replay.scaffold_checksum_verified!r}"
            )
    else:
        if bundle_dir is None or not bundle_dir.is_dir():
            raise FileNotFoundError(
                f"Valid --bundle-dir (or MAMMARY_UTRNNET_BUNDLE) is required when not using --synthetic-smoke; got {bundle_dir!r}"
            )
        if preflight_checksums is None or preflight_replay is None:
            checksum_report, replay, eff_producer_rev = _run_shared_integrity_preflight(
                bundle_dir=bundle_dir,
                scaffold_path=scaffold_path,
                explicit_scaffold=scaffold_path is not None,
                stages=[0],
                tier=tier,
                verify_all_checksums=verify_all_checksums,
                uses_runtime_bundle_scaffold=False,
            )
        else:
            checksum_report = preflight_checksums
            replay = preflight_replay
            eff_producer_rev = producer_revision or _extract_phase2_producer_revision(bundle_dir, scaffold_path)
        replay_path.write_text(json.dumps(replay.to_dict(), indent=2) + "\n", encoding="utf-8")

    return {
        "mode": "synthetic_smoke" if synthetic_smoke else "empirical_real_bundle",
        "phase2_producer_revision": eff_producer_rev,
        "checksum_verification": checksum_report,
        "phase2_replay_manifest": replay.to_dict(),
    }


# ---------------------------------------------------------------------------
# Stage 1: Phase 3 Simplex Benchmark + Decoupled Block-Bootstrap CI
# ---------------------------------------------------------------------------


@contextmanager
def _capture_v02_predictions() -> Iterator[dict[str, dict[str, torch.Tensor]]]:
    """Non-invasively record CPU prediction tensors emitted via `evaluate_v02_predictions`."""
    captured: dict[str, dict[str, torch.Tensor]] = {}
    orig_fn = v02_baselines_mod.evaluate_v02_predictions

    def _wrapper(
        model_name: str,
        dataset: FactorizedMammaryDataset,
        *,
        pas_probs: torch.Tensor,
        pas_concentrations: torch.Tensor,
        log1p_mu_gene: torch.Tensor,
        min_gene_umi: float = 5.0,
    ) -> Any:
        captured[model_name] = {
            "pas_probs": pas_probs.detach().cpu().to(torch.float32),
            "pas_concentrations": pas_concentrations.detach().cpu().to(torch.float32),
            "log1p_mu_gene": log1p_mu_gene.detach().cpu().to(torch.float32),
        }
        return orig_fn(
            model_name,
            dataset,
            pas_probs=pas_probs,
            pas_concentrations=pas_concentrations,
            log1p_mu_gene=log1p_mu_gene,
            min_gene_umi=min_gene_umi,
        )

    v02_baselines_mod.evaluate_v02_predictions = _wrapper
    try:
        yield captured
    finally:
        v02_baselines_mod.evaluate_v02_predictions = orig_fn


def _per_sample_eval_arrays(
    dataset: FactorizedMammaryDataset,
    preds: dict[str, torch.Tensor],
    *,
    min_gene_umi: float = 5.0,
) -> dict[str, np.ndarray]:
    """Compute per-sample JSD, log1p_mu MSE, and SI MAE for sample-level replicate block bootstrapping."""
    p_pred = preds["pas_probs"].clamp(min=1e-7)
    log1p_mu_pred = preds["log1p_mu_gene"]
    y_pas = dataset.pas_counts.cpu().to(torch.float32)
    m_pas = dataset.pas_reliable_mask.cpu().to(torch.bool)
    g_mask = dataset.gene_eval_mask.cpu().to(torch.bool)
    g_abund = dataset.gene_abundance_eval_mask.cpu().to(torch.bool)
    idx_g = dataset.pas_to_gene_idx.cpu().to(torch.long)
    r_pos = dataset.pas_rank_pos.cpu().to(torch.float32)
    x_pos = dataset.pas_relative_pos.cpu().to(torch.float32)
    s_cls = dataset.pas_site_class.cpu().to(torch.long)
    tgt_log1p_mu = torch.log1p(dataset.gene_counts.cpu().to(torch.float32).clamp(min=0.0))

    bsz, n_genes = tgt_log1p_mu.shape
    y_rel = torch.where(m_pas, y_pas.clamp(min=0.0), torch.zeros_like(y_pas))
    Y_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    n_rel_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    n_tot_g = torch.zeros((bsz, n_genes), dtype=torch.float32)
    Y_g.index_add_(1, idx_g, y_rel)
    n_rel_g.index_add_(1, idx_g, m_pas.to(torch.float32))
    n_tot_g.index_add_(1, idx_g, torch.ones_like(y_pas))

    all_pas_rel = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)
    valid_apa = g_mask & all_pas_rel & (Y_g >= min_gene_umi) & (n_tot_g >= 2.0)

    p_emp = torch.where(
        m_pas & (Y_g[:, idx_g] > 0.0),
        y_rel / Y_g[:, idx_g].clamp(min=1.0),
        torch.zeros_like(y_rel),
    )
    active = compute_active_pas_mask(m_pas, idx_g, n_genes, bsz=bsz, n_pas=y_pas.shape[1], device=torch.device("cpu"))
    p_pred_norm = torch.where(active, p_pred, torch.zeros_like(p_pred))
    p_sum_g = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, p_pred_norm)
    p_pred_norm = torch.where(active, p_pred_norm / p_sum_g[:, idx_g].clamp(min=1e-12), torch.zeros_like(p_pred_norm))

    m_mix = 0.5 * (p_pred_norm + p_emp)
    kl_pm = torch.where(p_pred_norm > 1e-8, p_pred_norm * torch.log(p_pred_norm.clamp(min=1e-8) / m_mix.clamp(min=1e-8)), torch.zeros_like(p_pred_norm))
    kl_qm = torch.where(p_emp > 1e-8, p_emp * torch.log(p_emp.clamp(min=1e-8) / m_mix.clamp(min=1e-8)), torch.zeros_like(p_emp))
    jsd_site = 0.5 * (kl_pm + kl_qm)
    jsd_gene = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, jsd_site)

    pred_apa = derive_apa_metrics_from_simplex_torch(p_pred_norm, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes)
    emp_apa = derive_apa_metrics_from_simplex_torch(p_emp, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes)
    si_abs_err = (pred_apa["shortening_index"] - emp_apa["shortening_index"]).abs()

    sq_expr_err = (log1p_mu_pred - tgt_log1p_mu).pow(2)

    jsd_sample = np.full(bsz, np.nan, dtype=np.float64)
    si_mae_sample = np.full(bsz, np.nan, dtype=np.float64)
    mse_sample = np.full(bsz, np.nan, dtype=np.float64)
    for i in range(bsz):
        va = valid_apa[i]
        if bool(va.any()):
            jsd_sample[i] = float(jsd_gene[i, va].mean().item())
            si_mae_sample[i] = float(si_abs_err[i, va].mean().item())
        vg = g_abund[i]
        if bool(vg.any()):
            mse_sample[i] = float(sq_expr_err[i, vg].mean().item())
    return {
        "jsd": jsd_sample,
        "si_mae": si_mae_sample,
        "log1p_mu_mse": mse_sample,
    }


def _per_gene_eval_arrays(
    dataset: FactorizedMammaryDataset,
    preds: dict[str, torch.Tensor],
    *,
    min_gene_umi: float = 5.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute per-gene JSD, SI MAE, and log1p_mu MSE across samples for gene-split block bootstrapping."""
    p_pred = preds["pas_probs"].clamp(min=1e-7)
    log1p_mu_pred = preds["log1p_mu_gene"]
    y_pas = dataset.pas_counts.cpu().to(torch.float32)
    m_pas = dataset.pas_reliable_mask.cpu().to(torch.bool)
    g_mask = dataset.gene_eval_mask.cpu().to(torch.bool)
    g_abund = dataset.gene_abundance_eval_mask.cpu().to(torch.bool)
    idx_g = dataset.pas_to_gene_idx.cpu().to(torch.long)
    r_pos = dataset.pas_rank_pos.cpu().to(torch.float32)
    x_pos = dataset.pas_relative_pos.cpu().to(torch.float32)
    s_cls = dataset.pas_site_class.cpu().to(torch.long)
    tgt_log1p_mu = torch.log1p(dataset.gene_counts.cpu().to(torch.float32).clamp(min=0.0))

    bsz, n_genes = tgt_log1p_mu.shape
    y_rel = torch.where(m_pas, y_pas.clamp(min=0.0), torch.zeros_like(y_pas))
    Y_g = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, y_rel)
    n_rel_g = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, m_pas.to(torch.float32))
    n_tot_g = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, torch.ones_like(y_pas))
    all_pas_rel = (n_tot_g > 0.0) & (n_rel_g == n_tot_g)
    valid_apa = g_mask & all_pas_rel & (Y_g >= min_gene_umi) & (n_tot_g >= 2.0)

    p_emp = torch.where(
        m_pas & (Y_g[:, idx_g] > 0.0),
        y_rel / Y_g[:, idx_g].clamp(min=1.0),
        torch.zeros_like(y_rel),
    )
    active = compute_active_pas_mask(m_pas, idx_g, n_genes, bsz=bsz, n_pas=y_pas.shape[1], device=torch.device("cpu"))
    p_pred_norm = torch.where(active, p_pred, torch.zeros_like(p_pred))
    p_sum_g = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, p_pred_norm)
    p_pred_norm = torch.where(active, p_pred_norm / p_sum_g[:, idx_g].clamp(min=1e-12), torch.zeros_like(p_pred_norm))

    m_mix = 0.5 * (p_pred_norm + p_emp)
    kl_pm = torch.where(p_pred_norm > 1e-8, p_pred_norm * torch.log(p_pred_norm.clamp(min=1e-8) / m_mix.clamp(min=1e-8)), torch.zeros_like(p_pred_norm))
    kl_qm = torch.where(p_emp > 1e-8, p_emp * torch.log(p_emp.clamp(min=1e-8) / m_mix.clamp(min=1e-8)), torch.zeros_like(p_emp))
    jsd_gene = torch.zeros((bsz, n_genes), dtype=torch.float32).index_add_(1, idx_g, 0.5 * (kl_pm + kl_qm))

    pred_apa = derive_apa_metrics_from_simplex_torch(p_pred_norm, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes)
    emp_apa = derive_apa_metrics_from_simplex_torch(p_emp, idx_g, r_pos, x_pos, s_cls, n_genes=n_genes)
    si_abs_err = (pred_apa["shortening_index"] - emp_apa["shortening_index"]).abs()
    sq_expr_err = (log1p_mu_pred - tgt_log1p_mu).pow(2)

    eval_gene_cols = np.where((g_mask | g_abund).any(dim=0).numpy())[0]
    jsd_g = np.full(len(eval_gene_cols), np.nan, dtype=np.float64)
    si_mae_g = np.full(len(eval_gene_cols), np.nan, dtype=np.float64)
    mse_g = np.full(len(eval_gene_cols), np.nan, dtype=np.float64)
    for out_i, g_i in enumerate(eval_gene_cols):
        va = valid_apa[:, g_i]
        if bool(va.any()):
            jsd_g[out_i] = float(jsd_gene[va, g_i].mean().item())
            si_mae_g[out_i] = float(si_abs_err[va, g_i].mean().item())
        vg = g_abund[:, g_i]
        if bool(vg.any()):
            mse_g[out_i] = float(sq_expr_err[vg, g_i].mean().item())

    return eval_gene_cols, {
        "jsd": jsd_g,
        "si_mae": si_mae_g,
        "log1p_mu_mse": mse_g,
    }


def _is_valid_meta_token(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return str(val).strip().lower() not in _INVALID_META_TOKENS


def _read_parquet_columns(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(path).schema_arrow.names)
    except Exception:
        return list(pd.read_parquet(path).columns)


def _resolve_sample_block_ids(
    dataset: FactorizedMammaryDataset,
    bundle_dir: Path | None,
) -> tuple[list[str] | None, str, str | None, str | None]:
    """Resolve biological replicate/library blocks strictly from validated metadata (no ID splitting)."""
    sample_ids = [str(s) for s in dataset.sample_ids]
    if "block_ids" in dataset.metadata and len(dataset.metadata["block_ids"]) == len(sample_ids):
        raw_blocks = list(dataset.metadata["block_ids"])
        if sample_ids and all(_is_valid_meta_token(v) for v in raw_blocks):
            blocks = [str(v).strip() for v in raw_blocks]
            unit = str(dataset.metadata.get("block_unit") or "metadata_replicate_block")
            return blocks, unit, "dataset.metadata.block_ids", None

    if bundle_dir is not None:
        meta_candidates = (
            ("metadata/metacell_metadata.parquet", "metacell_id"),
            ("metadata/cell_metadata.parquet", "obs_id"),
        )
        for rel_meta, id_col in meta_candidates:
            mpath = bundle_dir / rel_meta
            if not mpath.is_file():
                continue
            avail_cols = _read_parquet_columns(mpath)
            if id_col not in avail_cols:
                continue
            for blk_col, unit_label in _SAMPLE_BLOCK_COLUMNS:
                if blk_col not in avail_cols:
                    continue
                df = pd.read_parquet(mpath, columns=[id_col, blk_col])
                mapping: dict[str, str] = {}
                conflict = False
                for raw_id, raw_blk in zip(df[id_col].tolist(), df[blk_col].tolist()):
                    if not _is_valid_meta_token(raw_id) or not _is_valid_meta_token(raw_blk):
                        continue
                    sid = str(raw_id).strip()
                    bval = str(raw_blk).strip()
                    if sid in mapping and mapping[sid] != bval:
                        conflict = True
                        break
                    mapping[sid] = bval
                if conflict:
                    continue
                if sample_ids and all(sid in mapping for sid in sample_ids):
                    return [mapping[sid] for sid in sample_ids], unit_label, f"{rel_meta}:{blk_col}", None

    return (
        None,
        "unavailable",
        None,
        "No validated replicate/library metadata column covered all test sample_ids without missing values; "
        "heuristic sample-ID string splitting is disabled.",
    )


def _resolve_gene_block_ids(
    scaffold: HeteroData,
    eval_gene_cols: np.ndarray,
    *,
    bundle_dir: Path | None = None,
) -> tuple[list[str] | None, str, str | None, str | None]:
    """Resolve chromosome blocks strictly from validated scaffold or gene catalog metadata."""
    gstore = scaffold["gene"]
    n_genes = int(gstore.x.shape[0])
    if len(eval_gene_cols) == 0:
        return None, "unavailable", None, "No evaluated genes available for chromosome block bootstrap."

    chroms = getattr(gstore, "chroms", None)
    if chroms is not None and len(chroms) == n_genes:
        sel = [chroms[int(g)] for g in eval_gene_cols]
        if all(_is_valid_meta_token(c) for c in sel):
            return [f"chr:{str(c).strip()}" for c in sel], "chromosome_block", "scaffold.gene.chroms", None

    if bundle_dir is not None:
        cat_path = bundle_dir / "catalogs" / "genes_catalog_mm10.parquet"
        if cat_path.is_file():
            cols = _read_parquet_columns(cat_path)
            if "ensembl_id_mouse" in cols and "chrom" in cols:
                gdf = pd.read_parquet(cat_path, columns=["ensembl_id_mouse", "chrom"])
                chrom_map: dict[str, str] = {}
                for raw_ens, raw_chr in zip(gdf["ensembl_id_mouse"].tolist(), gdf["chrom"].tolist()):
                    if _is_valid_meta_token(raw_ens) and _is_valid_meta_token(raw_chr):
                        chrom_map[str(raw_ens).strip()] = str(raw_chr).strip()
                gene_ids = _scaffold_gene_ids(scaffold)
                eval_gids = [gene_ids[int(g)].removeprefix("gene:") for g in eval_gene_cols]
                if all(gid in chrom_map for gid in eval_gids):
                    return (
                        [f"chr:{chrom_map[gid]}" for gid in eval_gids],
                        "chromosome_block",
                        "catalogs/genes_catalog_mm10.parquet:chrom",
                        None,
                    )

    return (
        None,
        "unavailable",
        None,
        "Chromosome metadata is absent or incomplete for evaluated genes; "
        "individual-gene fallback is not labeled as chromosome blocks.",
    )


def _summarize_pairwise_wins(report_dict: dict[str, Any]) -> dict[str, Any]:
    metrics = report_dict["metrics_by_model"]
    full = metrics["utrnnet_v02_full"]
    lower_is_better = ("jsd", "log1p_mu_isoform_mse", "dirichlet_calibration_error")
    higher_is_better = (
        "si_pearson",
        "si_spearman",
        "m_genomic_pearson",
        "m_genomic_spearman",
        "ipa_pearson",
        "ipa_spearman",
    )
    wins = 0
    total = 0
    losses_detail: list[str] = []
    for base_name, base_m in metrics.items():
        if base_name == "utrnnet_v02_full":
            continue
        for m_name in lower_is_better:
            total += 1
            if float(full[m_name]) < float(base_m[m_name]):
                wins += 1
            else:
                losses_detail.append(f"{base_name}/{m_name}")
        for m_name in higher_is_better:
            total += 1
            if float(full[m_name]) > float(base_m[m_name]):
                wins += 1
            else:
                losses_detail.append(f"{base_name}/{m_name}")
    return {
        "n_wins": wins,
        "n_comparisons": total,
        "win_rate": float(wins / max(total, 1)),
        "non_winning_pairs": losses_detail,
    }


def _run_stage_1(
    *,
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    stage_dir: Path,
    tiers: list[str],
    splits: list[str],
    dev: torch.device,
    seed: int,
    synthetic_smoke: bool,
    epochs: int,
    hidden_channels: int,
    batch_size: int,
    n_boot: int,
    max_genes: int | None,
    max_samples: int | None,
) -> tuple[dict[str, Any], int | None, dict[str, dict[str, Any]]]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    peak_active = _reset_cuda_peak(dev)
    results_by_cell: dict[str, Any] = {}
    split_hashes_out: dict[str, dict[str, Any]] = {}

    base_scaffold: HeteroData | None = None
    if not synthetic_smoke and scaffold_path is not None and scaffold_path.is_file():
        base_scaffold = _safe_torch_load_graph(scaffold_path)

    for tier in tiers:
        for split_strategy in splits:
            key = f"{tier}/{split_strategy}"
            cell_dir = stage_dir / tier / split_strategy
            cell_dir.mkdir(parents=True, exist_ok=True)

            if synthetic_smoke:
                sc_syn, ds_dict = build_synthetic_mammary_cohort(
                    n_genes=8,
                    n_train=24,
                    n_val=8,
                    n_test=16,
                    include_tier_b_pal2017=(tier != "tier_a"),
                    seed=seed,
                )
                scaffold_cell = sc_syn.clone()
                train_ds = ds_dict["train"]
                test_ds = ds_dict["test"]
                if split_strategy == "gene":
                    # Enforce disjoint train vs test gene masks while preserving full sample count
                    n_g = int(scaffold_cell["gene"].x.shape[0])
                    gh = list(scaffold_cell["gene"].gene_holdout_split)
                    tr_mask_1d = torch.tensor([s == "train" for s in gh], dtype=torch.bool)
                    te_mask_1d = torch.tensor([s == "test" for s in gh], dtype=torch.bool)
                    if not bool(te_mask_1d.any()):
                        te_mask_1d[n_g // 2 :] = True
                        tr_mask_1d = ~te_mask_1d
                    train_ds.gene_eval_mask = tr_mask_1d.unsqueeze(0).expand(len(train_ds), -1).clone()
                    train_ds.gene_abundance_eval_mask = train_ds.gene_eval_mask.clone()
                    test_ds.gene_eval_mask = te_mask_1d.unsqueeze(0).expand(len(test_ds), -1).clone()
                    test_ds.gene_abundance_eval_mask = test_ds.gene_eval_mask.clone()
                else:
                    test_ds.metadata["block_ids"] = [f"syn_rep_{i % 4}" for i in range(len(test_ds))]
                    test_ds.metadata["block_unit"] = "synthetic_replicate_block"
            else:
                if bundle_dir is None:
                    raise FileNotFoundError("--bundle-dir is required for non-smoke Stage 1.")
                if base_scaffold is not None:
                    train_ds = FactorizedMammaryDataset.from_bundle(
                        bundle_dir,
                        resolution="metacell",
                        tier=tier,
                        split="train",
                        split_strategy=split_strategy,
                        scaffold_graph=base_scaffold.clone(),
                        max_samples=max_samples,
                        seed=seed,
                    )
                else:
                    train_ds = FactorizedMammaryDataset.from_bundle(
                        bundle_dir,
                        resolution="metacell",
                        tier=tier,
                        split="train",
                        split_strategy=split_strategy,
                        max_genes=max_genes or 200,
                        max_samples=max_samples,
                        seed=seed,
                    )
                scaffold_cell = train_ds.scaffold_graph.clone()
                test_ds = FactorizedMammaryDataset.from_bundle(
                    bundle_dir,
                    resolution="metacell",
                    tier=tier,
                    split="test",
                    split_strategy=split_strategy,
                    scaffold_graph=scaffold_cell.clone(),
                    max_samples=max_samples,
                    seed=seed,
                )

            cfg = V02BenchmarkConfig(
                seed=seed,
                hidden_channels=hidden_channels,
                num_layers=2,
                heads=4,
                dropout=0.05 if not synthetic_smoke else 0.0,
                epochs=epochs,
                batch_size=batch_size,
                device=str(dev),
                # Disable mid-stage reset so stage-wide CUDA peak captures full model + all baselines
                measure_cuda_peak=False,
            )

            all_g_ids = _scaffold_gene_ids(scaffold_cell)
            tr_g_idx = np.where(train_ds.gene_eval_mask.any(dim=0).cpu().numpy())[0]
            te_g_idx = np.where(test_ds.gene_eval_mask.any(dim=0).cpu().numpy())[0]
            tr_gene_ids = [all_g_ids[int(i)] for i in tr_g_idx]
            te_gene_ids = [all_g_ids[int(i)] for i in te_g_idx]
            split_hashes = {
                "train_sample_ids_sha256": _hash_id_list(train_ds.sample_ids),
                "test_sample_ids_sha256": _hash_id_list(test_ds.sample_ids),
                "train_gene_ids_sha256": _hash_id_list(tr_gene_ids),
                "test_gene_ids_sha256": _hash_id_list(te_gene_ids),
                "n_train_samples": len(train_ds.sample_ids),
                "n_test_samples": len(test_ds.sample_ids),
                "n_train_genes": len(tr_gene_ids),
                "n_test_genes": len(te_gene_ids),
            }
            split_hashes_out[f"stage_1/{key}"] = split_hashes

            t0 = time.perf_counter()
            with _capture_v02_predictions() as captured:
                report = run_v02_simplex_benchmark(
                    scaffold_cell.clone(),
                    train_ds,
                    test_ds,
                    config=cfg,
                    output_dir=cell_dir,
                )
            elapsed = time.perf_counter() - t0

            report_dict = report.to_dict()
            win_summary = _summarize_pairwise_wins(report_dict)

            # Decoupled paired block-bootstrap statistical comparisons
            ci_comparisons: dict[str, dict[str, Any]] = {}
            if "utrnnet_v02_full" in captured:
                if split_strategy == "gene":
                    eval_g_cols, full_arrs = _per_gene_eval_arrays(
                        test_ds, captured["utrnnet_v02_full"], min_gene_umi=cfg.min_gene_umi_eval
                    )
                    block_ids, unit_label, block_source, block_reason = _resolve_gene_block_ids(
                        scaffold_cell, eval_g_cols, bundle_dir=None if synthetic_smoke else bundle_dir
                    )
                else:
                    full_arrs = _per_sample_eval_arrays(
                        test_ds, captured["utrnnet_v02_full"], min_gene_umi=cfg.min_gene_umi_eval
                    )
                    block_ids, unit_label, block_source, block_reason = _resolve_sample_block_ids(
                        test_ds, None if synthetic_smoke else bundle_dir
                    )

                for base_name in (
                    "zero_delta",
                    "ridge",
                    "non_graph_mlp",
                    "random_edge_control",
                    "no_utr_coupling",
                ):
                    if base_name not in captured:
                        continue
                    if block_ids is None:
                        per_metric_ci = {
                            m_name: {
                                "status": "unavailable",
                                "available": False,
                                "ci": None,
                                "block_unit": "unavailable",
                                "n_blocks": 0,
                                "reason": block_reason,
                            }
                            for m_name in ("jsd", "si_mae", "log1p_mu_mse")
                        }
                        ci_comparisons[base_name] = {
                            "status": "unavailable",
                            "uncertainty_unit": "unavailable",
                            "block_unit": "unavailable",
                            "block_source": None,
                            "n_blocks": 0,
                            "unavailable_reason": block_reason,
                            "metrics": per_metric_ci,
                        }
                        continue

                    if split_strategy == "gene":
                        _, base_arrs = _per_gene_eval_arrays(
                            test_ds, captured[base_name], min_gene_umi=cfg.min_gene_umi_eval
                        )
                    else:
                        base_arrs = _per_sample_eval_arrays(
                            test_ds, captured[base_name], min_gene_umi=cfg.min_gene_umi_eval
                        )

                    per_metric_ci = {}
                    for m_name in ("jsd", "si_mae", "log1p_mu_mse"):
                        try:
                            ci_res = paired_block_bootstrap_ci(
                                full_arrs[m_name],
                                base_arrs[m_name],
                                block_ids,
                                metric_name=f"{key}:{base_name}:{m_name}",
                                higher_is_better=False,
                                ci=0.95,
                                n_boot=n_boot,
                                seed=seed,
                            )
                            entry = ci_res.to_dict()
                            entry.update(
                                {
                                    "status": "available",
                                    "available": True,
                                    "block_unit": unit_label,
                                    "block_source": block_source,
                                    "ci": [ci_res.ci_low, ci_res.ci_high],
                                }
                            )
                            per_metric_ci[m_name] = entry
                        except ValueError as exc:
                            per_metric_ci[m_name] = {
                                "status": "unavailable",
                                "available": False,
                                "ci": None,
                                "block_unit": unit_label,
                                "n_blocks": 0,
                                "reason": str(exc),
                            }
                    ci_comparisons[base_name] = {
                        "status": "available",
                        "uncertainty_unit": unit_label,
                        "block_unit": unit_label,
                        "block_source": block_source,
                        "n_blocks": len(set(block_ids)),
                        "unavailable_reason": None,
                        "metrics": per_metric_ci,
                    }

            results_by_cell[key] = {
                "tier": tier,
                "split_strategy": split_strategy,
                "n_train_samples": len(train_ds),
                "n_test_samples": len(test_ds),
                "n_genes": int(scaffold_cell["gene"].x.shape[0]),
                "runtime_seconds": round(elapsed, 4),
                "split_membership_hashes": split_hashes,
                "benchmark_report": report_dict,
                "diagnostic_win_summary": win_summary,
                "paired_block_bootstrap_comparisons": ci_comparisons,
            }

    stage_peak_bytes = _get_cuda_peak(dev, peak_active)
    return (
        {
            "runs": results_by_cell,
            "stage_peak_cuda_bytes": stage_peak_bytes,
            "peak_cuda_bytes": stage_peak_bytes,
            "split_membership_hashes": split_hashes_out,
        },
        stage_peak_bytes,
        split_hashes_out,
    )


# ---------------------------------------------------------------------------
# Stage 2: Phase 4 Longitudinal Vector Field + Closed-Loop Rollouts + Provenance
# ---------------------------------------------------------------------------


def _attach_synthetic_cellrank_kernels(long_ds: LongitudinalPushforwardDataset) -> LongitudinalPushforwardDataset:
    updated: list[EpochTransportCoupling] = []
    for cp in long_ds.couplings:
        n_s = int(cp.source_indices.numel())
        n_t = int(cp.target_indices.numel())
        kernel = cp.transport_matrix.clone()
        # Slightly perturb off-OT mass cleanly so WOT-only vs WOT+CellRank have distinct signal
        unif = torch.full((n_s, n_t), 1.0 / float(max(n_t, 1)), dtype=torch.float32)
        kernel = 0.7 * kernel + 0.3 * unif
        updated.append(
            EpochTransportCoupling(
                step_id=cp.step_id,
                source_epoch_idx=cp.source_epoch_idx,
                target_epoch_idx=cp.target_epoch_idx,
                source_indices=cp.source_indices,
                target_indices=cp.target_indices,
                transport_matrix=cp.transport_matrix,
                allow_cell_level_pairing=False,
                cellrank2_matrix=kernel,
            )
        )
    return LongitudinalPushforwardDataset(
        long_ds.dataset, updated, allow_cell_level_pairing=False, metadata=long_ds.metadata
    )


def _longitudinal_split_hashes(
    scaffold: HeteroData,
    train_sub: LongitudinalPushforwardDataset,
    eval_sub: LongitudinalPushforwardDataset,
) -> dict[str, Any]:
    g_ids = _scaffold_gene_ids(scaffold)
    ds_sids = train_sub.dataset.sample_ids
    tr_steps = sorted(cp.step_id for cp in train_sub.couplings)
    ev_steps = sorted(cp.step_id for cp in eval_sub.couplings)
    tr_src = sorted({ds_sids[int(i)] for cp in train_sub.couplings for i in cp.source_indices.tolist()})
    tr_tgt = sorted({ds_sids[int(i)] for cp in train_sub.couplings for i in cp.target_indices.tolist()})
    ev_src = sorted({ds_sids[int(i)] for cp in eval_sub.couplings for i in cp.source_indices.tolist()})
    ev_tgt = sorted({ds_sids[int(i)] for cp in eval_sub.couplings for i in cp.target_indices.tolist()})
    return {
        "train_steps": tr_steps,
        "eval_steps": ev_steps,
        "train_steps_sha256": _hash_id_list(tr_steps),
        "eval_steps_sha256": _hash_id_list(ev_steps),
        "train_source_sample_ids_sha256": _hash_id_list(tr_src),
        "train_target_sample_ids_sha256": _hash_id_list(tr_tgt),
        "eval_source_sample_ids_sha256": _hash_id_list(ev_src),
        "eval_target_sample_ids_sha256": _hash_id_list(ev_tgt),
        "gene_ids_sha256": _hash_id_list(g_ids),
        "n_genes": len(g_ids),
    }


def _run_stage_2(
    *,
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    stage_dir: Path,
    dev: torch.device,
    seed: int,
    synthetic_smoke: bool,
    epochs: int,
    n_permutations: int,
    max_genes: int | None,
) -> tuple[dict[str, Any], int | None, dict[str, dict[str, Any]]]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    peak_active = _reset_cuda_peak(dev)

    if synthetic_smoke:
        sc_long, syn_long_ds = build_synthetic_longitudinal_cohort(n_genes=4, n_per_epoch=6, seed=seed)
        full_ds = _attach_synthetic_cellrank_kernels(syn_long_ds)
        scaffold_use = sc_long.clone()
    else:
        if bundle_dir is None:
            raise FileNotFoundError("--bundle-dir is required for non-smoke Stage 2.")
        base_scaffold = (
            _safe_torch_load_graph(scaffold_path)
            if scaffold_path is not None and scaffold_path.is_file()
            else None
        )
        full_ds = LongitudinalPushforwardDataset.from_bundle(
            bundle_dir,
            tier="tier_b",
            split="all",
            split_strategy="replicate",
            scaffold_graph=base_scaffold.clone() if base_scaffold is not None else None,
            max_genes=max_genes or 120,
            allow_cell_level_pairing=False,
            seed=seed,
        )
        scaffold_use = full_ds.scaffold_graph.clone()

    cfg = LongitudinalBenchmarkConfig(
        seed=seed,
        hidden_channels=16 if synthetic_smoke else 48,
        num_layers=1 if synthetic_smoke else 2,
        heads=2 if synthetic_smoke else 4,
        dropout=0.0 if synthetic_smoke else 0.05,
        integrator="rk2",
        n_substeps=1 if synthetic_smoke else 2,
        lr=3e-3,
        epochs=epochs,
        n_permutations=n_permutations,
        device=str(dev),
        allow_cell_level_pairing=False,
    )

    runs_out: dict[str, Any] = {}
    split_hashes_out: dict[str, dict[str, Any]] = {}
    all_fit_epochs = list(range(8))

    # 1. Held-out E1/E5 interpolation + closed-loop E0->E1->E2 and E4->E5->E6 rollouts
    interp_dir = stage_dir / "held_out_E1_E5_interpolation"
    interp_train = full_ds.subset_by_steps(["E3_to_E4"])
    interp_eval = full_ds.subset_by_steps(["E0_to_E1", "E1_to_E2", "E4_to_E5", "E5_to_E6"])
    interp_hashes = _longitudinal_split_hashes(scaffold_use, interp_train, interp_eval)
    split_hashes_out["stage_2/held_out_E1_E5_interpolation"] = interp_hashes
    t0 = time.perf_counter()
    report_interp = run_longitudinal_field_benchmark(
        scaffold_use.clone(),
        interp_train,
        interp_eval,
        config=cfg,
        split_name="held_out_E1_E5_interpolation",
        output_dir=interp_dir,
        held_out_epochs=(1, 5),
        rollout_paths=((0, 1, 2), (4, 5, 6)),
    )
    audit_interp = build_longitudinal_provenance_audit(
        report_interp,
        wot_fit_epochs=all_fit_epochs,
        embedding_fit_epochs=all_fit_epochs,
        cellrank_fit_epochs=all_fit_epochs,
        held_out_epochs=(1, 5),
        uncertainty_unit="biological_replicate_or_library_block",
    )
    runs_out["held_out_E1_E5_interpolation"] = {
        "runtime_seconds": round(time.perf_counter() - t0, 4),
        "split_membership_hashes": interp_hashes,
        "benchmark_report": report_interp.to_dict(),
        "provenance_audit": audit_interp.to_dict(),
    }

    # 2. Held-out E6->E7 involution forecast
    inv_dir = stage_dir / "held_out_involution_E6_to_E7"
    inv_train = full_ds.subset_by_steps([f"E{i}_to_E{i + 1}" for i in range(6)])
    inv_eval = full_ds.subset_by_steps(["E6_to_E7"])
    inv_hashes = _longitudinal_split_hashes(scaffold_use, inv_train, inv_eval)
    split_hashes_out["stage_2/held_out_involution_E6_to_E7"] = inv_hashes
    t1 = time.perf_counter()
    report_inv = run_longitudinal_field_benchmark(
        scaffold_use.clone(),
        inv_train,
        inv_eval,
        config=cfg,
        split_name="held_out_involution_E6_to_E7",
        output_dir=inv_dir,
        held_out_epochs=(7,),
    )
    audit_inv = build_longitudinal_provenance_audit(
        report_inv,
        wot_fit_epochs=all_fit_epochs,
        embedding_fit_epochs=all_fit_epochs,
        cellrank_fit_epochs=all_fit_epochs,
        held_out_epochs=(7,),
        uncertainty_unit="biological_replicate_or_library_block",
    )
    runs_out["held_out_involution_E6_to_E7"] = {
        "runtime_seconds": round(time.perf_counter() - t1, 4),
        "split_membership_hashes": inv_hashes,
        "benchmark_report": report_inv.to_dict(),
        "provenance_audit": audit_inv.to_dict(),
    }

    peak_bytes = _get_cuda_peak(dev, peak_active)
    return (
        {
            "runs": runs_out,
            "stage_peak_cuda_bytes": peak_bytes,
            "peak_cuda_bytes": peak_bytes,
            "split_membership_hashes": split_hashes_out,
        },
        peak_bytes,
        split_hashes_out,
    )


# ---------------------------------------------------------------------------
# Stage 3: Phase 5 Perturbation Calibration + IFIBYNE Gates 1-3 + Gate 4 Tahoe
# ---------------------------------------------------------------------------


def _run_stage_3(
    *,
    bundle_dir: Path | None,
    scaffold_path: Path | None,
    tahoe_metadata_dir: Path | None,
    stage_dir: Path,
    dev: torch.device,
    seed: int,
    synthetic_smoke: bool,
    epochs: int,
    max_samples: int | None,
) -> tuple[dict[str, Any], int | None, dict[str, dict[str, Any]]]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    peak_active = _reset_cuda_peak(dev)

    if synthetic_smoke:
        scaffold_p, ds_map = build_synthetic_ifibyne_cohort(n_train=20, n_val=8, n_test=12, seed=seed)
        train_ds = ds_map["train"]
        test_ds = ds_map["test"]
        cal_epochs = max(epochs, 12)  # >=12 ensures synthetic Gates 1-3 converge reliably while staying fast
        min_eff = 1e-3
    else:
        if bundle_dir is None:
            raise FileNotFoundError("--bundle-dir is required for non-smoke Stage 3.")
        base_scaffold = (
            _safe_torch_load_graph(scaffold_path)
            if scaffold_path is not None and scaffold_path.is_file()
            else None
        )
        train_ds = FactorizedMammaryDataset.from_bundle(
            bundle_dir,
            resolution="metacell",
            tier="tier_b",
            split="train",
            split_strategy="gene",
            scaffold_graph=base_scaffold.clone() if base_scaffold is not None else None,
            max_samples=max_samples,
            seed=seed,
        )
        scaffold_p = train_ds.scaffold_graph.clone()
        test_ds = FactorizedMammaryDataset.from_bundle(
            bundle_dir,
            resolution="metacell",
            tier="tier_b",
            split="test",
            split_strategy="gene",
            scaffold_graph=scaffold_p.clone(),
            max_samples=max_samples,
            seed=seed,
        )
        cal_epochs = epochs
        min_eff = 1e-4

    ckpt_dir = stage_dir / "checkpoints"
    cfg_p = PerturbationCalibrationConfig(
        seed=seed,
        hidden_channels=32 if synthetic_smoke else 48,
        num_layers=2,
        heads=4,
        dropout=0.0 if synthetic_smoke else 0.05,
        epochs=cal_epochs,
        batch_size=16,
        device=str(dev),
    )

    _, cal_res = calibrate_perturbation_model(
        scaffold_p.clone(),
        train_ds,
        config=cfg_p,
        checkpoint_dir=ckpt_dir,
    )
    if cal_res.checkpoint_path is None:
        raise RuntimeError("calibrate_perturbation_model failed to write checkpoint.")

    # Reload strictly from disk checkpoint to verify serialization fidelity
    reloaded = load_perturbation_checkpoint(
        cal_res.checkpoint_path,
        scaffold_graph=scaffold_p.clone(),
        device=str(dev),
    )
    ifibyne_report = run_ifibyne_validation_suite(
        scaffold_p.clone(),
        test_ds,
        model=reloaded,
        checkpoint_path=cal_res.checkpoint_path,
        min_effect_size=min_eff,
        output_dir=stage_dir / "ifibyne",
        device=str(dev),
    )

    gate4_report = run_gate4_mammary_tahoe_audit(
        bundle_dir=None if synthetic_smoke else bundle_dir,
        tahoe_metadata_dir=tahoe_metadata_dir,
        output_dir=stage_dir / "gate4",
    )

    all_g_ids = _scaffold_gene_ids(scaffold_p)
    tr_g_idx = np.where(train_ds.gene_eval_mask.any(dim=0).cpu().numpy())[0]
    te_g_idx = np.where(test_ds.gene_eval_mask.any(dim=0).cpu().numpy())[0]
    tr_gene_ids = [all_g_ids[int(i)] for i in tr_g_idx]
    te_gene_ids = [all_g_ids[int(i)] for i in te_g_idx]
    s3_hashes = {
        "stage_3/perturbation": {
            "train_sample_ids_sha256": _hash_id_list(train_ds.sample_ids),
            "test_sample_ids_sha256": _hash_id_list(test_ds.sample_ids),
            "train_gene_ids_sha256": _hash_id_list(tr_gene_ids),
            "test_gene_ids_sha256": _hash_id_list(te_gene_ids),
            "n_train_samples": len(train_ds.sample_ids),
            "n_test_samples": len(test_ds.sample_ids),
            "n_train_genes": len(tr_gene_ids),
            "n_test_genes": len(te_gene_ids),
        }
    }

    peak_bytes = _get_cuda_peak(dev, peak_active)
    return (
        {
            "validation_stage": "mechanistic_prior_consistency",
            "split_membership_hashes": s3_hashes["stage_3/perturbation"],
            "calibration_result": {
                "model_type": cal_res.model_type,
                "device": cal_res.device,
                "seed": cal_res.seed,
                "epochs": cal_res.epochs,
                "initial_loss": cal_res.initial_loss,
                "final_loss": cal_res.final_loss,
                "validation_directional_accuracy": cal_res.validation_directional_accuracy,
                "n_validation_examples": cal_res.n_validation_examples,
                "checkpoint_path": cal_res.checkpoint_path,
                "checkpoint_reload_verified": True,
            },
            "ifibyne_validation": {
                "validation_stage": "mechanistic_prior_consistency",
                **ifibyne_report.to_dict(),
            },
            "gate4_tahoe_compatibility": gate4_report.to_dict(),
            "stage_peak_cuda_bytes": peak_bytes,
            "peak_cuda_bytes": peak_bytes,
        },
        peak_bytes,
        s3_hashes,
    )


# ---------------------------------------------------------------------------
# Markdown Report Formatting & Main Entrypoint
# ---------------------------------------------------------------------------


def _build_limitations(report_payload: dict[str, Any]) -> list[str]:
    limitations: list[str] = []
    if report_payload.get("run_mode", report_payload.get("mode")) == "synthetic_smoke":
        limitations.append(
            "Ran with `--synthetic-smoke`: all metrics reflect compact synthetic cohorts for CI/reproducibility "
            "smoke validation rather than empirical mammary atlas performance."
        )
    s2 = report_payload.get("stage_2_longitudinal_field")
    if isinstance(s2, dict):
        regimes = {
            rname: rdata.get("provenance_audit", {}).get("overall_regime")
            for rname, rdata in s2.get("runs", {}).items()
        }
        if any(reg == "transductive" for reg in regimes.values()):
            limitations.append(
                f"Stage 2 longitudinal benchmarks ({regimes}) rely on precomputed WOT/Palantir-Mellon/CellRank2 "
                "artifacts fit across all 8 epochs (transductive forecast regime, not strict source-only forecast)."
            )
    s3 = report_payload.get("stage_3_perturbation_and_tahoe")
    if isinstance(s3, dict):
        limitations.append(
            "Stage 3 IFIBYNE Gates 1-3 assess `validation_stage='mechanistic_prior_consistency'` against "
            "biophysical cis priors rather than held-out experimental perturbation RNA-seq."
        )
        g4 = s3.get("gate4_tahoe_compatibility", {})
        if g4.get("synthetic_calibration_only"):
            limitations.append(
                f"{SYNTHETIC_CALIBRATION_TAG} Gate 4 Tahoe-100M compatibility uses synthetic breast cell-line "
                "calibration profiles because 0 local Tahoe-100M expression shards are present, and Tahoe-100M "
                "does not measure APA or IPA modalities."
            )
    return limitations


def _render_markdown_report(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    git = payload["git"]
    run_mode = payload.get("run_mode", payload["mode"])
    banner = (
        "> **RUN MODE: `synthetic_smoke`** — Compact synthetic cohorts for CI/reproducibility smoke validation only; NOT empirical mammary atlas results."
        if run_mode == "synthetic_smoke"
        else "> **RUN MODE: `empirical_real_bundle`** — Executed against integrity-verified real bundle artifacts."
    )
    lines = [
        "# UTRNNet v0.2 DeepThought Benchmark & Validation Report",
        "",
        banner,
        "",
        f"- **Report Version**: `{payload['report_version']}`",
        f"- **Created (UTC)**: `{payload['created_utc']}`",
        f"- **Run Mode**: `{run_mode}`",
        f"- **Runner Git Revision**: `{payload.get('runner_git_revision', git.get('commit_sha'))}` (branch `{git.get('branch')}`)",
        f"- **Phase 2 Producer Revision**: `{payload.get('phase2_producer_revision', 'unknown')}`",
        f"- **Device**: `{env['resolved_device']}` (CUDA available: `{env['cuda_available']}`, GPU: `{env.get('cuda_device_name')}`)",
        f"- **Python / PyTorch / PyG**: `{env['python_version']}` / `{env['torch_version']}` / `{env['pyg_version']}`",
        f"- **Stages Completed**: `{payload['stages_completed']}`",
        f"- **Total Runtime (s)**: `{payload['runtime_seconds_by_stage'].get('total')}`",
        f"- **Peak CUDA Bytes (Overall)**: `{payload.get('peak_cuda_bytes_overall')}`",
        "",
        "## Runtime & Stage-Wide Peak Memory",
        "",
        "| Stage | Runtime (s) | Stage Peak CUDA Bytes |",
        "| --- | ---: | ---: |",
    ]
    for st_key in ("stage_0", "stage_1", "stage_2", "stage_3"):
        rt = payload["runtime_seconds_by_stage"].get(st_key)
        pk = payload.get("stage_peak_cuda_bytes", payload["peak_cuda_bytes_by_stage"]).get(st_key)
        if rt is not None or pk is not None:
            lines.append(f"| `{st_key}` | {rt} | {pk} |")

    if "stage_0_phase2_replay" in payload:
        s0 = payload["stage_0_phase2_replay"]
        rep = s0["phase2_replay_manifest"]
        chk = s0["checksum_verification"]
        lines.extend([
            "",
            "## Stage 0 — Bundle Checksums & Phase 2 Replay Manifest",
            "",
            f"- **Checksum Verification Status**: `{chk.get('verification_status', 'unknown')}` "
            f"(passed=`{chk['passed']}`, verified={chk['verified_count']}, "
            f"skipped_large={len(chk['skipped_large_files'])})",
            f"- **Phase 2 Producer Revision**: `{s0.get('phase2_producer_revision', 'unknown')}`",
            f"- **Scaffold SHA-256**: `{rep['scaffold_sha256']}` (checksum verified: `{rep['scaffold_checksum_verified']}`)",
            f"- **Node Counts**: `{rep['node_counts']}`",
            f"- **Evidence Tier Counts**: `{rep['evidence_tier_counts']}`",
            f"- **Unexpected Disconnected Proteins**: `{len(rep['unexpected_disconnected_proteins'])}`",
            f"- **Phase 3 Loader Status**: `{rep['phase3_loader_status']}` (`verified={rep['phase3_loader_verified']}`)",
        ])

    if "stage_1_simplex_benchmark" in payload:
        s1 = payload["stage_1_simplex_benchmark"]
        lines.extend([
            "",
            "## Stage 1 — Phase 3 Simplex Benchmark & Block Bootstrap CI",
            "",
            "| Tier / Split | Samples (Train/Test) | Diagnostic Wins | Full JSD | Full SI Pearson | Full Expr MSE | Bootstrap Block Unit (n_blocks) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ])
        for cell_key, cdata in s1.get("runs", {}).items():
            full_m = cdata["benchmark_report"]["metrics_by_model"]["utrnnet_v02_full"]
            wins = cdata["diagnostic_win_summary"]
            ci_map = cdata.get("paired_block_bootstrap_comparisons", {})
            first_ci = next(iter(ci_map.values()), {})
            blk_desc = f"{first_ci.get('block_unit', 'unavailable')} ({first_ci.get('n_blocks', 0)})"
            lines.append(
                f"| `{cell_key}` | {cdata['n_train_samples']}/{cdata['n_test_samples']} | "
                f"{wins['n_wins']}/{wins['n_comparisons']} | "
                f"{full_m['jsd']:.4f} | {full_m['si_pearson']:.4f} | {full_m['log1p_mu_mse']:.4f} | `{blk_desc}` |"
            )

    if "stage_2_longitudinal_field" in payload:
        s2 = payload["stage_2_longitudinal_field"]
        lines.extend([
            "",
            "## Stage 2 — Phase 4 Longitudinal Vector Field & Provenance Audit",
            "",
        ])
        for rname, rdata in s2.get("runs", {}).items():
            audit = rdata["provenance_audit"]
            utr_m = rdata["benchmark_report"]["metrics_by_model"]["utrnnet_v02_vector_field"]
            lines.append(
                f"- **{rname}**: regime=`{audit['overall_regime']}`, "
                f"held_out=`{audit['held_out_epochs']}`, "
                f"W2=`{utr_m['sinkhorn_w2_distance']:.4f}`, "
                f"cosine=`{utr_m['barycentric_cosine_sim']:.4f}`, "
                f"uncertainty_unit_valid=`{audit['uncertainty_unit_valid']}`"
            )

    if "stage_3_perturbation_and_tahoe" in payload:
        s3 = payload["stage_3_perturbation_and_tahoe"]
        ifi = s3["ifibyne_validation"]
        g4 = s3["gate4_tahoe_compatibility"]
        lines.extend([
            "",
            "## Stage 3 — Phase 5 Perturbation Calibration, IFIBYNE & Gate 4 Tahoe Audit",
            "",
            f"- **Validation Stage**: `{s3['validation_stage']}`",
            f"- **Checkpoint Reload Verified**: `{s3['calibration_result']['checkpoint_reload_verified']}`",
            f"- **IFIBYNE Gates 1-3 Passed**: `{ifi['all_gates_passed']}` "
            f"(G1={ifi['gate1']['passed']}, G2={ifi['gate2']['passed']}, G3={ifi['gate3']['passed']})",
            f"- **Gate 4 Tahoe Compatibility Passed**: `{g4['passed']}` (`{g4['provenance_tag']}`)",
        ])

    if payload.get("split_membership_hashes"):
        lines.extend(["", "## Split Membership Hashes (SHA-256)", ""])
        for skey, hdict in payload["split_membership_hashes"].items():
            lines.append(f"- `{skey}`: `{json.dumps(hdict, sort_keys=True)}`")

    lines.extend(["", "## Explicit Epistemic & Empirical Limitations", ""])
    for lim in payload.get("limitations", []):
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run UTRNNet v0.2 DeepThought validation and benchmark pipeline (Stages 0-3)."
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON/YAML config overriding defaults.")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Path to utrnnet_v02_bundle (or MAMMARY_UTRNNET_BUNDLE).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (defaults to temporary directory outside git repo).")
    parser.add_argument("--stages", type=str, default=None, help="Comma-separated subset of 0,1,2,3 (default: 0,1,2,3).")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default=None, help="Compute device (auto|cpu|cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 42).")
    parser.add_argument("--tiers", type=str, default=None, help="Comma-separated tiers (default: tier_a,tier_b).")
    parser.add_argument("--splits", type=str, default=None, help="Comma-separated split strategies (default: replicate,gene).")
    parser.add_argument("--synthetic-smoke", action="store_true", default=None, help="Run fast synthetic end-to-end Stages 0-3 smoke test.")
    parser.add_argument("--scaffold-path", type=Path, default=None, help="Optional path to mammary_static_scaffold_graph.pt.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs per stage.")
    parser.add_argument("--hidden-channels", type=int, default=None, help="Override hidden channels in Stage 1.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override mini-batch size.")
    parser.add_argument("--n-boot", type=int, default=None, help="Block bootstrap replicates (default: 1000 full, 200 smoke).")
    parser.add_argument("--n-permutations", type=int, default=None, help="Permutation replicates in Stage 2.")
    parser.add_argument("--max-genes", type=int, default=None, help="Optional cap on genes when loading without static .pt scaffold.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on samples per split.")
    parser.add_argument("--tahoe-metadata-dir", type=Path, default=None, help="Optional local Tahoe metadata directory for Gate 4.")
    parser.add_argument("--verify-all-checksums", action="store_true", default=None, help="Verify even >1GB files in checksums.sha256.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg_file = _load_config_file(args.config) if args.config is not None else {}

    if bool(cfg_file.get("allow_cell_level_pairing", False)):
        assert_no_cell_level_pairing(True, context="deepthought_config")

    def _pick(name: str, default: Any) -> Any:
        cli_val = getattr(args, name)
        if cli_val is not None:
            return cli_val
        if name in cfg_file and cfg_file[name] is not None:
            return cfg_file[name]
        return default

    synthetic_smoke = bool(_pick("synthetic_smoke", False))
    stages = _parse_stages(_pick("stages", "0,1,2,3"))
    device_str = str(_pick("device", "auto"))
    seed = int(_pick("seed", 42))
    tiers = [_normalize_tier(t) for t in _parse_csv(_pick("tiers", "tier_a,tier_b"))]
    splits = [_normalize_split(s) for s in _parse_csv(_pick("splits", "replicate,gene"))]

    raw_bundle = _pick("bundle_dir", os.environ.get("MAMMARY_UTRNNET_BUNDLE"))
    bundle_dir = Path(raw_bundle).expanduser() if raw_bundle is not None else None

    raw_scaffold = _pick("scaffold_path", None)
    explicit_scaffold_path = Path(raw_scaffold).expanduser() if raw_scaffold is not None else None
    scaffold_path = explicit_scaffold_path
    if scaffold_path is None and bundle_dir is not None:
        cand = bundle_dir / "priors" / "mammary_static_scaffold_graph.pt"
        if cand.is_file():
            scaffold_path = cand

    raw_tahoe_meta = _pick("tahoe_metadata_dir", None)
    tahoe_metadata_dir = Path(raw_tahoe_meta).expanduser() if raw_tahoe_meta is not None else None

    raw_out = _pick("output_dir", None)
    if raw_out is None:
        output_dir = Path(tempfile.mkdtemp(prefix="utrnnet_v02_deepthought_"))
    else:
        output_dir = Path(raw_out)
        output_dir.mkdir(parents=True, exist_ok=True)

    epochs = int(_pick("epochs", 3 if synthetic_smoke else 25))
    hidden_channels = int(_pick("hidden_channels", 24 if synthetic_smoke else 64))
    batch_size = int(_pick("batch_size", 16 if synthetic_smoke else 32))
    n_boot = int(_pick("n_boot", 200 if synthetic_smoke else 1000))
    n_permutations = int(_pick("n_permutations", 20 if synthetic_smoke else 200))
    max_genes_raw = _pick("max_genes", None)
    max_genes = int(max_genes_raw) if max_genes_raw is not None else None
    max_samples_raw = _pick("max_samples", None)
    max_samples = int(max_samples_raw) if max_samples_raw is not None else None
    verify_all_checksums = bool(_pick("verify_all_checksums", False))

    set_reproducible_seed(seed)
    dev = resolve_device(device_str)
    git_meta = _git_info(_REPO_ROOT)
    runner_git_revision = git_meta.get("commit_sha") or "unknown"
    env_info = _collect_environment_info(dev)
    run_mode = "synthetic_smoke" if synthetic_smoke else "empirical_real_bundle"

    runtime_scaffold_path = (
        None if (max_genes is not None and explicit_scaffold_path is None) else scaffold_path
    )

    # Mandatory shared integrity preflight BEFORE dispatching ANY real stage (0, 1, 2, or 3)
    preflight_checksums: dict[str, Any] | None = None
    preflight_replay: Any = None
    phase2_producer_revision = "unknown"
    if not synthetic_smoke:
        preflight_checksums, preflight_replay, phase2_producer_revision = _run_shared_integrity_preflight(
            bundle_dir=bundle_dir,
            scaffold_path=scaffold_path,
            explicit_scaffold=explicit_scaffold_path is not None,
            stages=stages,
            tier=tiers[0],
            verify_all_checksums=verify_all_checksums,
            uses_runtime_bundle_scaffold=(runtime_scaffold_path is None),
        )

    t_total_start = time.perf_counter()
    runtime_by_stage: dict[str, float] = {}
    peak_by_stage: dict[str, int | None] = {}
    split_membership_hashes: dict[str, dict[str, Any]] = {}
    stages_completed: list[int] = []

    report_payload: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": run_mode,
        "run_mode": run_mode,
        "runner_git_revision": runner_git_revision,
        "phase2_producer_revision": phase2_producer_revision,
        "git": git_meta,
        "environment": env_info,
        "config": {
            "bundle_dir": str(bundle_dir) if bundle_dir is not None else None,
            "scaffold_path": str(scaffold_path) if scaffold_path is not None else None,
            "output_dir": str(output_dir),
            "stages": stages,
            "device": device_str,
            "seed": seed,
            "tiers": tiers,
            "splits": splits,
            "synthetic_smoke": synthetic_smoke,
            "epochs": epochs,
            "hidden_channels": hidden_channels,
            "batch_size": batch_size,
            "n_boot": n_boot,
            "n_permutations": n_permutations,
            "max_genes": max_genes,
            "max_samples": max_samples,
            "verify_all_checksums": verify_all_checksums,
        },
        "stages_requested": stages,
        "stages_completed": stages_completed,
        "runtime_seconds_by_stage": runtime_by_stage,
        "stage_peak_cuda_bytes": peak_by_stage,
        "peak_cuda_bytes_by_stage": peak_by_stage,
        "peak_cuda_bytes_overall": None,
        "split_membership_hashes": split_membership_hashes,
    }
    if preflight_checksums is not None:
        report_payload["preflight_integrity"] = {
            "checksum_verification": preflight_checksums,
            "phase2_producer_revision": phase2_producer_revision,
            "scaffold_checksum_verified": (
                preflight_replay.scaffold_checksum_verified if preflight_replay is not None else None
            ),
            "phase3_loader_status": (
                preflight_replay.phase3_loader_status if preflight_replay is not None else None
            ),
        }

    if 0 in stages:
        t0 = time.perf_counter()
        s0_peak_active = _reset_cuda_peak(dev)
        s0_res = _run_stage_0(
            bundle_dir=bundle_dir,
            scaffold_path=scaffold_path,
            stage_dir=output_dir / "stage_0",
            tier=tiers[0],
            synthetic_smoke=synthetic_smoke,
            verify_all_checksums=verify_all_checksums,
            seed=seed,
            preflight_checksums=preflight_checksums,
            preflight_replay=preflight_replay,
            producer_revision=phase2_producer_revision,
        )
        runtime_by_stage["stage_0"] = round(time.perf_counter() - t0, 4)
        peak_by_stage["stage_0"] = _get_cuda_peak(dev, s0_peak_active)
        if synthetic_smoke:
            report_payload["phase2_producer_revision"] = s0_res["phase2_producer_revision"]
        report_payload["stage_0_phase2_replay"] = s0_res
        stages_completed.append(0)

    if 1 in stages:
        t0 = time.perf_counter()
        s1_res, s1_peak, s1_hashes = _run_stage_1(
            bundle_dir=bundle_dir,
            scaffold_path=runtime_scaffold_path,
            stage_dir=output_dir / "stage_1",
            tiers=tiers,
            splits=splits,
            dev=dev,
            seed=seed,
            synthetic_smoke=synthetic_smoke,
            epochs=epochs,
            hidden_channels=hidden_channels,
            batch_size=batch_size,
            n_boot=n_boot,
            max_genes=max_genes,
            max_samples=max_samples,
        )
        runtime_by_stage["stage_1"] = round(time.perf_counter() - t0, 4)
        peak_by_stage["stage_1"] = s1_peak
        split_membership_hashes.update(s1_hashes)
        report_payload["stage_1_simplex_benchmark"] = s1_res
        stages_completed.append(1)

    if 2 in stages:
        t0 = time.perf_counter()
        s2_res, s2_peak, s2_hashes = _run_stage_2(
            bundle_dir=bundle_dir,
            scaffold_path=runtime_scaffold_path,
            stage_dir=output_dir / "stage_2",
            dev=dev,
            seed=seed,
            synthetic_smoke=synthetic_smoke,
            epochs=epochs,
            n_permutations=n_permutations,
            max_genes=max_genes,
        )
        runtime_by_stage["stage_2"] = round(time.perf_counter() - t0, 4)
        peak_by_stage["stage_2"] = s2_peak
        split_membership_hashes.update(s2_hashes)
        report_payload["stage_2_longitudinal_field"] = s2_res
        stages_completed.append(2)

    if 3 in stages:
        t0 = time.perf_counter()
        s3_res, s3_peak, s3_hashes = _run_stage_3(
            bundle_dir=bundle_dir,
            scaffold_path=scaffold_path,
            tahoe_metadata_dir=tahoe_metadata_dir,
            stage_dir=output_dir / "stage_3",
            dev=dev,
            seed=seed,
            synthetic_smoke=synthetic_smoke,
            epochs=epochs,
            max_samples=max_samples,
        )
        runtime_by_stage["stage_3"] = round(time.perf_counter() - t0, 4)
        peak_by_stage["stage_3"] = s3_peak
        split_membership_hashes.update(s3_hashes)
        report_payload["stage_3_perturbation_and_tahoe"] = s3_res
        stages_completed.append(3)

    runtime_by_stage["total"] = round(time.perf_counter() - t_total_start, 4)
    cuda_vals = [v for v in peak_by_stage.values() if v is not None]
    report_payload["peak_cuda_bytes_overall"] = max(cuda_vals) if cuda_vals else None
    report_payload["limitations"] = _build_limitations(report_payload)

    json_out = output_dir / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.json"
    md_out = output_dir / "DEEPTHOUGHT_V02_BENCHMARK_REPORT.md"
    json_out.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
    md_out.write_text(_render_markdown_report(report_payload), encoding="utf-8")
    print(f"Wrote {json_out} and {md_out} (total={runtime_by_stage['total']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
