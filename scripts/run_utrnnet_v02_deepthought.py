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
DEFAULT_MAX_CHECKSUM_BYTES = 1_000_000_000  # Skip >1 GB matrices by default unless --verify-all-checksums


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


def _verify_bundle_checksums(
    bundle_dir: Path,
    *,
    verify_all: bool = False,
) -> dict[str, Any]:
    checksum_path = bundle_dir / "checksums.sha256"
    if not checksum_path.is_file():
        return {
            "checksums_file_present": False,
            "verified_count": 0,
            "skipped_large_files": [],
            "missing_files": [],
            "mismatched_files": [],
            "passed": True,
        }

    verified: list[str] = []
    skipped_large: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []

    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) != 2:
            continue
        expected_sha, rel = parts[0].strip(), parts[1].strip().lstrip("*").lstrip("./")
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

    passed = (len(missing) == 0) and (len(mismatched) == 0)
    if not passed:
        raise RuntimeError(
            f"Bundle checksum verification failed in {bundle_dir}: "
            f"missing={missing}, mismatched={mismatched}"
        )

    return {
        "checksums_file_present": True,
        "checksums_file_sha256": _sha256_file(checksum_path),
        "verify_all_checksums": bool(verify_all),
        "verified_count": len(verified),
        "verified_files": verified,
        "skipped_large_files": skipped_large,
        "missing_files": missing,
        "mismatched_files": mismatched,
        "passed": passed,
    }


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
    git_commit: str | None,
) -> dict[str, Any]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    if synthetic_smoke:
        syn_dir, syn_scaffold = _create_synthetic_bundle_for_smoke(stage_dir / "_synthetic_bundle", seed=seed)
        eff_bundle = syn_dir
        eff_scaffold = syn_scaffold
    else:
        if bundle_dir is None or not bundle_dir.is_dir():
            raise FileNotFoundError(
                f"Valid --bundle-dir (or MAMMARY_UTRNNET_BUNDLE) is required when not using --synthetic-smoke; got {bundle_dir!r}"
            )
        eff_bundle = bundle_dir
        eff_scaffold = scaffold_path

    checksum_report = _verify_bundle_checksums(eff_bundle, verify_all=verify_all_checksums)
    replay_path = stage_dir / "phase2_replay_manifest.json"
    replay = build_and_verify_phase2_replay_manifest(
        eff_bundle,
        scaffold_path=eff_scaffold,
        generator_commit=git_commit,
        tier=tier,
        verify_via_phase3_loader=True,
        output_manifest_path=replay_path,
    )
    return {
        "mode": "synthetic_smoke" if synthetic_smoke else "bundle",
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


def _resolve_sample_block_ids(
    dataset: FactorizedMammaryDataset,
    bundle_dir: Path | None,
) -> list[str]:
    if "block_ids" in dataset.metadata and len(dataset.metadata["block_ids"]) == len(dataset):
        return [str(x) for x in dataset.metadata["block_ids"]]
    if bundle_dir is not None and (bundle_dir / "metadata" / "metacell_metadata.parquet").is_file():
        mc_df = pd.read_parquet(
            bundle_dir / "metadata" / "metacell_metadata.parquet",
            columns=["metacell_id", "library_id"],
        )
        mc_map = dict(zip(mc_df["metacell_id"].astype(str), mc_df["library_id"].astype(str)))
        if all(sid in mc_map for sid in dataset.sample_ids):
            return [mc_map[sid] for sid in dataset.sample_ids]
    return [sid.rsplit("_", 1)[0] if "_" in sid else sid for sid in dataset.sample_ids]


def _resolve_gene_block_ids(
    scaffold: HeteroData,
    eval_gene_cols: np.ndarray,
) -> list[str]:
    gstore = scaffold["gene"]
    chroms = getattr(gstore, "chroms", None)
    nids = getattr(gstore, "node_ids", None)
    if chroms is not None and len(chroms) == gstore.x.shape[0]:
        return [f"chr:{chroms[int(g)]}" for g in eval_gene_cols]
    if nids is not None and len(nids) == gstore.x.shape[0]:
        return [f"gene:{nids[int(g)]}" for g in eval_gene_cols]
    return [f"gene:{int(g)}" for g in eval_gene_cols]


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
) -> tuple[dict[str, Any], int | None]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    results_by_cell: dict[str, Any] = {}
    peak_cuda_max: int | None = None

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
                measure_cuda_peak=True,
            )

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
            if report.full_model_peak_cuda_bytes is not None:
                peak_cuda_max = max(peak_cuda_max or 0, int(report.full_model_peak_cuda_bytes))

            report_dict = report.to_dict()
            win_summary = _summarize_pairwise_wins(report_dict)

            # Decoupled paired block-bootstrap statistical comparisons
            ci_comparisons: dict[str, dict[str, Any]] = {}
            if "utrnnet_v02_full" in captured:
                if split_strategy == "gene":
                    eval_g_cols, full_arrs = _per_gene_eval_arrays(
                        test_ds, captured["utrnnet_v02_full"], min_gene_umi=cfg.min_gene_umi_eval
                    )
                    block_ids = _resolve_gene_block_ids(scaffold_cell, eval_g_cols)
                    unit_label = "gene_cluster_chromosome_block"
                else:
                    full_arrs = _per_sample_eval_arrays(
                        test_ds, captured["utrnnet_v02_full"], min_gene_umi=cfg.min_gene_umi_eval
                    )
                    block_ids = _resolve_sample_block_ids(test_ds, None if synthetic_smoke else bundle_dir)
                    unit_label = "biological_replicate_or_library_block"

                for base_name in (
                    "zero_delta",
                    "ridge",
                    "non_graph_mlp",
                    "random_edge_control",
                    "no_utr_coupling",
                ):
                    if base_name not in captured:
                        continue
                    if split_strategy == "gene":
                        _, base_arrs = _per_gene_eval_arrays(
                            test_ds, captured[base_name], min_gene_umi=cfg.min_gene_umi_eval
                        )
                    else:
                        base_arrs = _per_sample_eval_arrays(
                            test_ds, captured[base_name], min_gene_umi=cfg.min_gene_umi_eval
                        )

                    per_metric_ci: dict[str, Any] = {}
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
                            per_metric_ci[m_name] = ci_res.to_dict()
                        except ValueError as exc:
                            per_metric_ci[m_name] = {"available": False, "reason": str(exc)}
                    ci_comparisons[base_name] = {
                        "uncertainty_unit": unit_label,
                        "metrics": per_metric_ci,
                    }

            results_by_cell[key] = {
                "tier": tier,
                "split_strategy": split_strategy,
                "n_train_samples": len(train_ds),
                "n_test_samples": len(test_ds),
                "n_genes": int(scaffold_cell["gene"].x.shape[0]),
                "runtime_seconds": round(elapsed, 4),
                "benchmark_report": report_dict,
                "diagnostic_win_summary": win_summary,
                "paired_block_bootstrap_comparisons": ci_comparisons,
            }

    return {"runs": results_by_cell, "peak_cuda_bytes": peak_cuda_max}, peak_cuda_max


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
) -> tuple[dict[str, Any], int | None]:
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
    all_fit_epochs = list(range(8))

    # 1. Held-out E1/E5 interpolation + closed-loop E0->E1->E2 and E4->E5->E6 rollouts
    interp_dir = stage_dir / "held_out_E1_E5_interpolation"
    t0 = time.perf_counter()
    report_interp = run_longitudinal_field_benchmark(
        scaffold_use.clone(),
        full_ds.subset_by_steps(["E3_to_E4"]),
        full_ds.subset_by_steps(["E0_to_E1", "E1_to_E2", "E4_to_E5", "E5_to_E6"]),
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
        "benchmark_report": report_interp.to_dict(),
        "provenance_audit": audit_interp.to_dict(),
    }

    # 2. Held-out E6->E7 involution forecast
    inv_dir = stage_dir / "held_out_involution_E6_to_E7"
    t1 = time.perf_counter()
    report_inv = run_longitudinal_field_benchmark(
        scaffold_use.clone(),
        full_ds.subset_by_steps([f"E{i}_to_E{i + 1}" for i in range(6)]),
        full_ds.subset_by_steps(["E6_to_E7"]),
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
        "benchmark_report": report_inv.to_dict(),
        "provenance_audit": audit_inv.to_dict(),
    }

    peak_bytes = _get_cuda_peak(dev, peak_active)
    return {"runs": runs_out, "peak_cuda_bytes": peak_bytes}, peak_bytes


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
) -> tuple[dict[str, Any], int | None]:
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

    peak_bytes = _get_cuda_peak(dev, peak_active)
    return {
        "validation_stage": "mechanistic_prior_consistency",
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
        "peak_cuda_bytes": peak_bytes,
    }, peak_bytes


# ---------------------------------------------------------------------------
# Markdown Report Formatting & Main Entrypoint
# ---------------------------------------------------------------------------


def _build_limitations(report_payload: dict[str, Any]) -> list[str]:
    limitations: list[str] = []
    if report_payload.get("mode") == "synthetic_smoke":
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
    lines = [
        "# UTRNNet v0.2 DeepThought Benchmark & Validation Report",
        "",
        f"- **Report Version**: `{payload['report_version']}`",
        f"- **Created (UTC)**: `{payload['created_utc']}`",
        f"- **Mode**: `{payload['mode']}`",
        f"- **Git Commit**: `{git.get('commit_sha')}` (branch `{git.get('branch')}`)",
        f"- **Device**: `{env['resolved_device']}` (CUDA available: `{env['cuda_available']}`, GPU: `{env.get('cuda_device_name')}`)",
        f"- **Python / PyTorch / PyG**: `{env['python_version']}` / `{env['torch_version']}` / `{env['pyg_version']}`",
        f"- **Stages Completed**: `{payload['stages_completed']}`",
        f"- **Total Runtime (s)**: `{payload['runtime_seconds_by_stage'].get('total')}`",
        f"- **Peak CUDA Bytes (Overall)**: `{payload.get('peak_cuda_bytes_overall')}`",
        "",
        "## Runtime & Peak Memory by Stage",
        "",
        "| Stage | Runtime (s) | Peak CUDA Bytes |",
        "| --- | ---: | ---: |",
    ]
    for st_key in ("stage_0", "stage_1", "stage_2", "stage_3"):
        rt = payload["runtime_seconds_by_stage"].get(st_key)
        pk = payload["peak_cuda_bytes_by_stage"].get(st_key)
        if rt is not None or pk is not None:
            lines.append(f"| `{st_key}` | {rt} | {pk} |")

    if "stage_0_phase2_replay" in payload:
        s0 = payload["stage_0_phase2_replay"]
        rep = s0["phase2_replay_manifest"]
        lines.extend([
            "",
            "## Stage 0 — Bundle Checksums & Phase 2 Replay Manifest",
            "",
            f"- **Checksum Verification Passed**: `{s0['checksum_verification']['passed']}` "
            f"(verified={s0['checksum_verification']['verified_count']}, "
            f"skipped_large={len(s0['checksum_verification']['skipped_large_files'])})",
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
            "| Tier / Split | Samples (Train/Test) | Diagnostic Wins | Full JSD | Full SI Pearson | Full Expr MSE |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ])
        for cell_key, cdata in s1.get("runs", {}).items():
            full_m = cdata["benchmark_report"]["metrics_by_model"]["utrnnet_v02_full"]
            wins = cdata["diagnostic_win_summary"]
            lines.append(
                f"| `{cell_key}` | {cdata['n_train_samples']}/{cdata['n_test_samples']} | "
                f"{wins['n_wins']}/{wins['n_comparisons']} | "
                f"{full_m['jsd']:.4f} | {full_m['si_pearson']:.4f} | {full_m['log1p_mu_mse']:.4f} |"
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
    env_info = _collect_environment_info(dev)

    t_total_start = time.perf_counter()
    runtime_by_stage: dict[str, float] = {}
    peak_by_stage: dict[str, int | None] = {}
    stages_completed: list[int] = []

    report_payload: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "synthetic_smoke" if synthetic_smoke else "bundle",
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
        "peak_cuda_bytes_by_stage": peak_by_stage,
        "peak_cuda_bytes_overall": None,
    }

    if 0 in stages:
        t0 = time.perf_counter()
        s0_res = _run_stage_0(
            bundle_dir=bundle_dir,
            scaffold_path=scaffold_path,
            stage_dir=output_dir / "stage_0",
            tier=tiers[0],
            synthetic_smoke=synthetic_smoke,
            verify_all_checksums=verify_all_checksums,
            seed=seed,
            git_commit=git_meta.get("commit_sha"),
        )
        runtime_by_stage["stage_0"] = round(time.perf_counter() - t0, 4)
        peak_by_stage["stage_0"] = None
        report_payload["stage_0_phase2_replay"] = s0_res
        stages_completed.append(0)

    runtime_scaffold_path = (
        None if (max_genes is not None and explicit_scaffold_path is None) else scaffold_path
    )

    if 1 in stages:
        t0 = time.perf_counter()
        s1_res, s1_peak = _run_stage_1(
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
        report_payload["stage_1_simplex_benchmark"] = s1_res
        stages_completed.append(1)

    if 2 in stages:
        t0 = time.perf_counter()
        s2_res, s2_peak = _run_stage_2(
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
        report_payload["stage_2_longitudinal_field"] = s2_res
        stages_completed.append(2)

    if 3 in stages:
        t0 = time.perf_counter()
        s3_res, s3_peak = _run_stage_3(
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
