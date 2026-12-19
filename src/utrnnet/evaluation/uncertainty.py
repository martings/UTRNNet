"""Uncertainty quantification, Phase 2 scaffold replay verification, and longitudinal provenance audits."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence
import warnings

import numpy as np
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    ID_TO_EVIDENCE_TIER,
    validate_cell_regulatory_state,
)
from utrnnet.data.factorized_mammary import (
    FactorizedMammaryDataset,
    _safe_torch_load_graph,
)

if TYPE_CHECKING:
    from utrnnet.evaluation.longitudinal_benchmarks import LongitudinalBenchmarkReport

REQUIRED_SCAFFOLD_NODE_TYPES: tuple[str, ...] = (
    "gene",
    "pas",
    "utr_isoform",
    "regulatory_region",
    "regulator",
    "cpa_factor",
)


def _sha256_file(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_git_commit(search_dir: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(search_dir), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except Exception:
        return None
    return None


def _parse_checksums_file(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(maxsplit=1)
        if len(parts) == 2:
            digest, rel_path = parts[0].strip(), parts[1].strip().lstrip("*").lstrip("./")
            entries[rel_path] = digest
    return entries


# ---------------------------------------------------------------------------
# 1. Paired Block Bootstrap CI (Issues #18, Codex #10 / #12)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockBootstrapCI:
    """Paired block-bootstrap uncertainty summary comparing model vs baseline over discrete blocks."""

    metric_name: str
    higher_is_better: bool
    statistic: str
    alternative: str
    n_obs_raw: int
    n_obs_valid: int
    n_nan_filtered: int
    n_blocks: int
    n_boot: int
    ci_level: float
    model_point_estimate: float
    baseline_point_estimate: float
    paired_delta: float
    directional_improvement: float
    ci_low: float
    ci_high: float
    improvement_ci_low: float
    improvement_ci_high: float
    p_value: float
    bootstrap_p_value: float
    permutation_p_value: float
    block_ids: tuple[str, ...]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["block_ids"] = list(self.block_ids)
        return payload


def _paired_block_sign_flip_p_value(
    block_deltas: np.ndarray,
    block_weights: np.ndarray,
    *,
    higher_is_better: bool,
    alternative: Literal["greater", "two-sided"],
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    """Exact (B<=12) or Monte Carlo paired block sign-flip permutation p-value."""
    n_blocks = int(block_deltas.shape[0])
    if n_blocks <= 1:
        return 1.0

    w = block_weights / max(float(block_weights.sum()), 1e-12)
    obs_delta = float(np.sum(w * block_deltas))
    obs_imp = obs_delta if higher_is_better else -obs_delta

    if n_blocks <= 12:
        # Exact enumeration over all 2^B sign assignments
        n_total = 1 << n_blocks
        ints = np.arange(n_total, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n_blocks, dtype=np.uint32)) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_deltas = signs @ (w * block_deltas)
        if alternative == "greater":
            perm_imp = perm_deltas if higher_is_better else -perm_deltas
            return float(np.mean(perm_imp >= obs_imp - 1e-12))
        return float(np.mean(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))

    # Monte Carlo sign flips with Phipson-Smyth +1 pseudocount
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_perm, n_blocks))
    perm_deltas = signs @ (w * block_deltas)
    if alternative == "greater":
        perm_imp = perm_deltas if higher_is_better else -perm_deltas
        count = int(np.sum(perm_imp >= obs_imp - 1e-12))
    else:
        count = int(np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))
    return float((1 + count) / (1 + n_perm))


def _paired_block_median_permutation_p_value(
    m_groups: list[np.ndarray],
    b_groups: list[np.ndarray],
    *,
    higher_is_better: bool,
    alternative: Literal["greater", "two-sided"],
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    """Exact (B<=12) or Monte Carlo paired block-swap permutation p-value for the median difference."""
    n_blocks = len(m_groups)
    if n_blocks <= 1:
        return 1.0

    # Pre-pack groups into contiguous buffers with slices to avoid repeated allocations per permutation
    m_all = np.concatenate(m_groups)
    b_all = np.concatenate(b_groups)
    obs_delta = float(np.median(m_all) - np.median(b_all))
    obs_imp = obs_delta if higher_is_better else -obs_delta

    slices: list[slice] = []
    offset = 0
    for mg in m_groups:
        n_g = int(mg.shape[0])
        slices.append(slice(offset, offset + n_g))
        offset += n_g

    pm = np.empty_like(m_all)
    pb = np.empty_like(b_all)

    def _eval_swap(mask_flags: Sequence[int] | np.ndarray) -> bool:
        for j, sl in enumerate(slices):
            if mask_flags[j]:
                pm[sl] = b_groups[j]
                pb[sl] = m_groups[j]
            else:
                pm[sl] = m_groups[j]
                pb[sl] = b_groups[j]
        perm_delta = float(np.median(pm) - np.median(pb))
        if alternative == "greater":
            perm_imp = perm_delta if higher_is_better else -perm_delta
            return perm_imp >= obs_imp - 1e-12
        return abs(perm_delta) >= abs(obs_delta) - 1e-12

    if n_blocks <= 12:
        n_total = 1 << n_blocks
        exceed = 0
        for mask in range(n_total):
            flags = [(mask >> j) & 1 for j in range(n_blocks)]
            if _eval_swap(flags):
                exceed += 1
        return float(exceed / n_total)

    swaps = rng.integers(0, 2, size=(n_perm, n_blocks), dtype=np.int8)
    exceed = 0
    for pi in range(n_perm):
        if _eval_swap(swaps[pi]):
            exceed += 1
    return float((1 + exceed) / (1 + n_perm))


def paired_block_bootstrap_ci(
    model_values: Sequence[float] | np.ndarray,
    baseline_values: Sequence[float] | np.ndarray,
    block_ids: Sequence[Any] | np.ndarray,
    *,
    metric_name: str = "metric",
    higher_is_better: bool = True,
    ci: float = 0.95,
    n_boot: int = 2000,
    seed: int = 42,
    weights: Sequence[float] | np.ndarray | None = None,
    statistic: Literal["mean", "median"] = "mean",
    alternative: Literal["greater", "two-sided"] = "two-sided",
) -> BlockBootstrapCI:
    """Compute paired block-bootstrap CI and permutation p-value resampling complete `block_ids`."""
    if not (0.0 < float(ci) < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci!r}.")
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot!r}.")
    if statistic not in ("mean", "median"):
        raise ValueError(f"Unsupported statistic={statistic!r}; expected 'mean' or 'median'.")
    if alternative not in ("greater", "two-sided"):
        raise ValueError(f"Unsupported alternative={alternative!r}; expected 'greater' or 'two-sided'.")

    m_arr = np.asarray(model_values, dtype=np.float64).ravel()
    b_arr = np.asarray(baseline_values, dtype=np.float64).ravel()
    blk_raw = np.asarray(block_ids, dtype=object).ravel()
    if not (m_arr.shape[0] == b_arr.shape[0] == blk_raw.shape[0]):
        raise ValueError(
            f"Length mismatch among model_values ({m_arr.shape[0]}), "
            f"baseline_values ({b_arr.shape[0]}), and block_ids ({blk_raw.shape[0]})."
        )

    n_raw = int(m_arr.shape[0])
    if n_raw == 0:
        raise ValueError("Cannot compute paired_block_bootstrap_ci on empty inputs.")

    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if w_arr.shape[0] != n_raw:
            raise ValueError(f"weights length ({w_arr.shape[0]}) != model_values length ({n_raw}).")
    else:
        w_arr = np.ones(n_raw, dtype=np.float64)

    valid_block = np.array([x is not None and not (isinstance(x, float) and np.isnan(x)) for x in blk_raw], dtype=bool)
    valid_mask = np.isfinite(m_arr) & np.isfinite(b_arr) & np.isfinite(w_arr) & (w_arr > 0.0) & valid_block
    n_valid = int(valid_mask.sum())
    n_filtered = n_raw - n_valid

    warn_msgs: list[str] = []
    if n_filtered > 0:
        msg = (
            f"[{metric_name}] Filtered {n_filtered}/{n_raw} non-finite/invalid observations "
            "before paired block bootstrap."
        )
        warn_msgs.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    if n_valid == 0:
        raise ValueError(f"[{metric_name}] No finite paired observations remain after filtering {n_raw} rows.")

    m_v = m_arr[valid_mask]
    b_v = b_arr[valid_mask]
    w_v = w_arr[valid_mask]
    blk_str = np.array([str(x) for x in blk_raw[valid_mask]], dtype=object)

    # Preserve deterministic sorted block order
    unique_blocks = tuple(sorted(set(blk_str.tolist())))
    n_blocks = len(unique_blocks)
    blk_to_idx = {bid: i for i, bid in enumerate(unique_blocks)}
    blk_idx = np.array([blk_to_idx[bid] for bid in blk_str], dtype=np.int64)

    if statistic == "mean":
        w_sum_total = float(w_v.sum())
        model_pt = float(np.sum(w_v * m_v) / w_sum_total)
        base_pt = float(np.sum(w_v * b_v) / w_sum_total)
    else:
        model_pt = float(np.median(m_v))
        base_pt = float(np.median(b_v))

    paired_delta = model_pt - base_pt
    directional_imp = paired_delta if higher_is_better else -paired_delta

    # Pre-aggregate per-block sufficient statistics for O(n_boot * n_blocks) resampling
    block_w_sums = np.bincount(blk_idx, weights=w_v, minlength=n_blocks).astype(np.float64)
    block_m_wsums = np.bincount(blk_idx, weights=w_v * m_v, minlength=n_blocks).astype(np.float64)
    block_b_wsums = np.bincount(blk_idx, weights=w_v * b_v, minlength=n_blocks).astype(np.float64)
    block_deltas = (block_m_wsums - block_b_wsums) / np.maximum(block_w_sums, 1e-12)

    rng = np.random.default_rng(int(seed))

    if n_blocks == 1:
        msg = (
            f"[{metric_name}] Only 1 unique block ({unique_blocks[0]!r}); "
            "block-bootstrap CI is degenerate and cross-block inference has 0 df."
        )
        warn_msgs.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        boot_deltas = np.full(int(n_boot), paired_delta, dtype=np.float64)
        perm_p = 1.0
    else:
        if statistic == "mean":
            # Draw [n_boot, n_blocks] multinomial counts equivalent to resampling n_blocks block IDs
            sampled_idx = rng.integers(0, n_blocks, size=(int(n_boot), n_blocks))
            counts = np.zeros((int(n_boot), n_blocks), dtype=np.float64)
            np.add.at(counts, (np.arange(int(n_boot))[:, None], sampled_idx), 1.0)
            tot_w = counts @ block_w_sums
            boot_m = (counts @ block_m_wsums) / np.maximum(tot_w, 1e-12)
            boot_b = (counts @ block_b_wsums) / np.maximum(tot_w, 1e-12)
            boot_deltas = boot_m - boot_b
            perm_p = _paired_block_sign_flip_p_value(
                block_deltas,
                block_w_sums,
                higher_is_better=higher_is_better,
                alternative=alternative,
                n_perm=max(int(n_boot), 2000),
                rng=rng,
            )
        else:
            m_groups = [m_v[blk_idx == i] for i in range(n_blocks)]
            b_groups = [b_v[blk_idx == i] for i in range(n_blocks)]
            sampled_idx = rng.integers(0, n_blocks, size=(int(n_boot), n_blocks))
            boot_deltas = np.empty(int(n_boot), dtype=np.float64)
            for bi in range(int(n_boot)):
                sel = sampled_idx[bi]
                ms = np.concatenate([m_groups[j] for j in sel])
                bs = np.concatenate([b_groups[j] for j in sel])
                boot_deltas[bi] = float(np.median(ms) - np.median(bs))
            perm_p = _paired_block_median_permutation_p_value(
                m_groups,
                b_groups,
                higher_is_better=higher_is_better,
                alternative=alternative,
                n_perm=max(int(n_boot), 2000),
                rng=rng,
            )

    alpha = 1.0 - float(ci)
    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))

    if higher_is_better:
        imp_ci_low, imp_ci_high = ci_low, ci_high
        boot_imp = boot_deltas
    else:
        imp_ci_low, imp_ci_high = -ci_high, -ci_low
        boot_imp = -boot_deltas

    if np.all(np.abs(boot_deltas) <= 1e-12):
        boot_p = 1.0
    elif alternative == "greater":
        boot_p = float((1 + np.sum(boot_imp <= 0.0)) / (1 + int(n_boot)))
    else:
        p_le = float((1 + np.sum(boot_deltas <= 0.0)) / (1 + int(n_boot)))
        p_ge = float((1 + np.sum(boot_deltas >= 0.0)) / (1 + int(n_boot)))
        boot_p = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return BlockBootstrapCI(
        metric_name=metric_name,
        higher_is_better=bool(higher_is_better),
        statistic=statistic,
        alternative=alternative,
        n_obs_raw=n_raw,
        n_obs_valid=n_valid,
        n_nan_filtered=n_filtered,
        n_blocks=n_blocks,
        n_boot=int(n_boot),
        ci_level=float(ci),
        model_point_estimate=model_pt,
        baseline_point_estimate=base_pt,
        paired_delta=paired_delta,
        directional_improvement=directional_imp,
        ci_low=ci_low,
        ci_high=ci_high,
        improvement_ci_low=imp_ci_low,
        improvement_ci_high=imp_ci_high,
        p_value=perm_p,
        bootstrap_p_value=boot_p,
        permutation_p_value=perm_p,
        block_ids=unique_blocks,
        warnings=warn_msgs,
    )


# ---------------------------------------------------------------------------
# 2. Phase 2 Replay Manifest & Phase 3 Conservation Verification (Codex #10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase2ReplayManifest:
    """Replay provenance, schema/tier inventory, connectivity audit, and Phase 3 conservation report."""

    manifest_version: str
    created_utc: str
    bundle_dir: str
    scaffold_path: str
    generator_commit: str | None
    genome_assembly: str
    tier: str
    bundle_schema_version: str | None
    bundle_created_utc: str | None
    bundle_manifest_sha256: str | None
    checksums_file_sha256: str | None
    scaffold_sha256: str
    scaffold_checksum_verified: bool | None
    scaffold_version: str | None
    schema_valid: bool
    schema_errors: list[str]
    node_counts: dict[str, int]
    edge_counts: dict[str, int]
    evidence_tier_counts: dict[str, int]
    edge_evidence_tiers: dict[str, dict[str, int]]
    ppi_edge_counts: dict[str, int]
    connectivity_audit: dict[str, Any]
    intentional_exclusions: list[dict[str, str]]
    unexpected_disconnected_proteins: list[dict[str, str]]
    phase3_loader_verified: bool
    phase3_loader_status: str
    phase3_conservation: dict[str, Any]
    output_manifest_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _node_aliases(store: Any, idx: int, node_type: str) -> set[str]:
    aliases: set[str] = set()
    for attr in (
        "node_ids",
        "regulator_symbols",
        "cpa_symbols",
        "human_symbols",
        "gene_symbols",
        "mouse_symbols",
        "ensembl_ids_mouse",
        "ensembl_ids_human",
    ):
        vals = getattr(store, attr, None)
        if vals is not None and idx < len(vals):
            raw = str(vals[idx]).strip()
            if raw:
                aliases.add(raw)
                aliases.add(raw.upper())
                if ":" in raw:
                    tail = raw.split(":", 1)[1]
                    aliases.add(tail)
                    aliases.add(tail.upper())
    if not aliases:
        aliases.add(f"{node_type}:{idx}")
    return aliases


def _primary_protein_label(store: Any, idx: int, node_type: str) -> str:
    for attr in ("node_ids", "regulator_symbols", "cpa_symbols", "human_symbols", "gene_symbols"):
        vals = getattr(store, attr, None)
        if vals is not None and idx < len(vals):
            return str(vals[idx])
    return f"{node_type}:{idx}"


def _audit_protein_connectivity(
    scaffold: HeteroData,
    intentional_exclusions_input: Sequence[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]]]:
    excl_tokens: set[str] = set()
    if intentional_exclusions_input:
        for tok in intentional_exclusions_input:
            excl_tokens.add(str(tok).strip())
            excl_tokens.add(str(tok).strip().upper())

    sc_excl = getattr(scaffold, "intentional_exclusions", None)
    if isinstance(sc_excl, (list, tuple, set)):
        for tok in sc_excl:
            excl_tokens.add(str(tok).strip())
            excl_tokens.add(str(tok).strip().upper())

    zero_in_by_type: dict[str, list[str]] = {}
    zero_out_by_type: dict[str, list[str]] = {}
    degree_summary: dict[str, dict[str, int]] = {}
    intentional: list[dict[str, str]] = []
    unexpected: list[dict[str, str]] = []

    for nt in ("regulator", "cpa_factor"):
        if nt not in scaffold.node_types:
            zero_in_by_type[nt] = []
            zero_out_by_type[nt] = []
            degree_summary[nt] = {"n_nodes": 0, "min_in_degree": 0, "min_out_degree": 0}
            continue

        store = scaffold[nt]
        n_nodes = int(store.x.shape[0])
        in_deg = torch.zeros(n_nodes, dtype=torch.long)
        out_deg = torch.zeros(n_nodes, dtype=torch.long)
        cis_in_deg = torch.zeros(n_nodes, dtype=torch.long)
        cis_out_deg = torch.zeros(n_nodes, dtype=torch.long)

        for etype in scaffold.edge_types:
            ei = scaffold[etype].edge_index
            if ei.numel() == 0:
                continue
            src_t, _, dst_t = etype
            if src_t == nt:
                cnt = torch.bincount(ei[0].detach().cpu(), minlength=n_nodes)
                out_deg += cnt
                if dst_t != "population":
                    cis_out_deg += cnt
            if dst_t == nt:
                cnt = torch.bincount(ei[1].detach().cpu(), minlength=n_nodes)
                in_deg += cnt
                if src_t != "population":
                    cis_in_deg += cnt

        z_in_list: list[str] = []
        z_out_list: list[str] = []
        for i in range(n_nodes):
            label = _primary_protein_label(store, i, nt)
            in_d = int(in_deg[i].item())
            out_d = int(out_deg[i].item())
            if in_d == 0:
                z_in_list.append(label)
            if out_d == 0:
                z_out_list.append(label)
            if in_d == 0 or out_d == 0:
                aliases = _node_aliases(store, i, nt)
                rec = {
                    "node_type": nt,
                    "node_label": label,
                    "in_degree": str(in_d),
                    "out_degree": str(out_d),
                    "cis_in_degree": str(int(cis_in_deg[i].item())),
                    "cis_out_degree": str(int(cis_out_deg[i].item())),
                }
                if aliases & excl_tokens:
                    intentional.append(rec)
                else:
                    unexpected.append(rec)

        zero_in_by_type[nt] = z_in_list
        zero_out_by_type[nt] = z_out_list
        degree_summary[nt] = {
            "n_nodes": n_nodes,
            "min_in_degree": int(in_deg.min().item()) if n_nodes > 0 else 0,
            "min_out_degree": int(out_deg.min().item()) if n_nodes > 0 else 0,
            "min_cis_in_degree": int(cis_in_deg.min().item()) if n_nodes > 0 else 0,
            "min_cis_out_degree": int(cis_out_deg.min().item()) if n_nodes > 0 else 0,
            "zero_in_count": len(z_in_list),
            "zero_out_count": len(z_out_list),
        }

    audit = {
        "zero_in_degree": zero_in_by_type,
        "zero_out_degree": zero_out_by_type,
        "degree_summary": degree_summary,
        "total_disconnected_proteins": len(intentional) + len(unexpected),
    }
    return audit, intentional, unexpected


def _extract_evidence_tiers(
    scaffold: HeteroData,
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    overall: dict[str, int] = {}
    per_edge: dict[str, dict[str, int]] = {}
    for etype in scaffold.edge_types:
        key = f"{etype[0]}__{etype[1]}__{etype[2]}"
        store = scaffold[etype]
        tier_map: dict[str, int] = {}
        if hasattr(store, "evidence_tier_id") and store.evidence_tier_id.numel() > 0:
            uniq_ids, counts = torch.unique(store.evidence_tier_id.detach().cpu(), return_counts=True)
            for tid_t, cnt_t in zip(uniq_ids.tolist(), counts.tolist()):
                tname = ID_TO_EVIDENCE_TIER.get(int(tid_t), f"unknown_tier_{int(tid_t)}")
                tier_map[tname] = tier_map.get(tname, 0) + int(cnt_t)
                overall[tname] = overall.get(tname, 0) + int(cnt_t)
        per_edge[key] = tier_map
    return overall, per_edge


def _has_complete_phase3_bundle_files(bundle_dir: Path) -> tuple[bool, list[str]]:
    required_rel = (
        "catalogs/genes_catalog_mm10.parquet",
        "catalogs/pas_catalog_22lib_consensus.parquet",
        "matrices/cell_by_gene_counts_index.json",
        "matrices/metacell_by_pas_counts.npz",
        "matrices/metacell_by_gene_counts.npz",
        "matrices/metacell_by_pas_reliable_mask.npz",
        "metadata/cell_metadata.parquet",
        "metadata/metacell_metadata.parquet",
    )
    missing = [rel for rel in required_rel if not (bundle_dir / rel).is_file()]
    return (len(missing) == 0), missing


def _verify_phase3_scaffold_conservation(
    bundle_dir: Path,
    orig_scaffold: HeteroData,
    scaffold_path: Path,
    *,
    tier: str,
) -> dict[str, Any]:
    ds = FactorizedMammaryDataset.from_bundle(
        bundle_dir,
        resolution="metacell",
        tier=tier,
        split="train",
        split_strategy="replicate",
        scaffold_path=scaffold_path,
    )
    reopened = ds.scaffold_graph
    if reopened is None:
        raise RuntimeError("FactorizedMammaryDataset.from_bundle returned scaffold_graph=None.")

    # 1. ID conservation across all node types
    id_conservation: dict[str, bool] = {}
    for nt in orig_scaffold.node_types:
        if nt not in reopened.node_types:
            id_conservation[nt] = False
            continue
        orig_ids = [str(x) for x in getattr(orig_scaffold[nt], "node_ids", [])]
        re_ids = [str(x) for x in getattr(reopened[nt], "node_ids", [])]
        id_conservation[nt] = orig_ids == re_ids

    # Also verify metadata Ensembl ID alignment
    def _expected_ens(store: Any, prefix: str) -> list[str]:
        if hasattr(store, "ensembl_ids_mouse") and len(store.ensembl_ids_mouse) == store.num_nodes:
            return [str(x) for x in store.ensembl_ids_mouse]
        return [str(x).removeprefix(prefix) for x in store.node_ids]

    expected_gene_ens = _expected_ens(orig_scaffold["gene"], "gene:")
    expected_reg_ens = _expected_ens(orig_scaffold["regulator"], "regulator:")
    if "cpa_factor" in orig_scaffold.node_types and len(orig_scaffold["cpa_factor"].node_ids) > 0:
        expected_reg_ens += _expected_ens(orig_scaffold["cpa_factor"], "cpa:")

    metadata_id_match = (
        ds.metadata.get("gene_ensembl_ids") == expected_gene_ens
        and ds.metadata.get("pas_ids") == [str(x) for x in orig_scaffold["pas"].node_ids]
        and ds.metadata.get("regulator_ensembl_ids") == expected_reg_ens
    )

    # 2. Edge count conservation across all edge types
    edge_count_conservation: dict[str, bool] = {}
    orig_etypes = set(orig_scaffold.edge_types)
    re_etypes = set(reopened.edge_types)
    for et in sorted(orig_etypes | re_etypes):
        key = f"{et[0]}__{et[1]}__{et[2]}"
        if et not in orig_etypes or et not in re_etypes:
            edge_count_conservation[key] = False
            continue
        n_orig = int(orig_scaffold[et].edge_index.shape[1])
        n_re = int(reopened[et].edge_index.shape[1])
        edge_count_conservation[key] = n_orig == n_re

    # 3. x_missing_mask conservation (allowing gene[:, 0] anti-leakage sanitization)
    missing_mask_conservation: dict[str, bool] = {}
    gene_col0_sanitized_ok = True
    for nt in orig_scaffold.node_types:
        if nt not in reopened.node_types:
            missing_mask_conservation[nt] = False
            continue
        om = orig_scaffold[nt].x_missing_mask.detach().cpu()
        rm = reopened[nt].x_missing_mask.detach().cpu()
        if om.shape != rm.shape:
            missing_mask_conservation[nt] = False
            continue
        if nt == "gene" and om.shape[0] > 0 and om.shape[1] > 0:
            gene_col0_sanitized_ok = bool(rm[:, 0].all().item()) and bool(
                torch.equal(reopened["gene"].x.detach().cpu()[:, 0], torch.zeros(om.shape[0]))
            )
            missing_mask_conservation[nt] = gene_col0_sanitized_ok and bool(torch.equal(om[:, 1:], rm[:, 1:]))
        else:
            missing_mask_conservation[nt] = bool(torch.equal(om, rm))

    # 4. utr_isoform ambiguity conservation
    iso_orig = orig_scaffold["utr_isoform"]
    iso_re = reopened["utr_isoform"]
    ambiguity_code_equal = bool(
        torch.equal(iso_orig.ambiguity_code.detach().cpu(), iso_re.ambiguity_code.detach().cpu())
    )
    unresolved_mask_equal = bool(
        torch.equal(iso_orig.is_unresolved_mask.detach().cpu(), iso_re.is_unresolved_mask.detach().cpu())
    )
    utr_ambiguity_conserved = ambiguity_code_equal and unresolved_mask_equal

    all_conserved = (
        all(id_conservation.values())
        and metadata_id_match
        and all(edge_count_conservation.values())
        and all(missing_mask_conservation.values())
        and utr_ambiguity_conserved
    )

    return {
        "all_conserved": all_conserved,
        "id_conservation": id_conservation,
        "metadata_id_match": metadata_id_match,
        "edge_count_conservation": edge_count_conservation,
        "x_missing_mask_conservation": missing_mask_conservation,
        "gene_col0_sanitized_ok": gene_col0_sanitized_ok,
        "utr_isoform_ambiguity_conserved": utr_ambiguity_conserved,
        "utr_isoform_ambiguity_code_equal": ambiguity_code_equal,
        "utr_isoform_unresolved_mask_equal": unresolved_mask_equal,
        "n_loaded_samples": len(ds),
        "n_fallback_pas_unmapped": int(ds.metadata.get("n_fallback_pas_unmapped", 0)),
        "reg_observed_count": int(sum(ds.metadata.get("reg_observed_mask", []))),
        "reg_total_count": len(ds.metadata.get("reg_observed_mask", [])),
    }


def build_and_verify_phase2_replay_manifest(
    bundle_dir: Path | str,
    scaffold_path: Path | str | None = None,
    generator_commit: str | None = None,
    genome_assembly: str = "GRCm38/GENCODE_M25",
    tier: str = "tier_a",
    verify_via_phase3_loader: bool = True,
    output_manifest_path: Path | str | None = None,
    *,
    intentional_exclusions: Sequence[str] | None = None,
) -> Phase2ReplayManifest:
    """Build a replay provenance manifest for a Phase 2 static scaffold and verify Phase 3 loader conservation."""
    bdir = Path(bundle_dir)
    if scaffold_path is not None:
        spath = Path(scaffold_path)
    else:
        cand_priors = bdir / "priors" / "mammary_static_scaffold_graph.pt"
        cand_root = bdir / "mammary_static_scaffold_graph.pt"
        spath = cand_priors if cand_priors.is_file() else cand_root

    if not spath.is_file():
        raise FileNotFoundError(f"Phase 2 scaffold file not found at {spath}")

    manifest_path = bdir / "manifest.json"
    bundle_manifest: dict[str, Any] = {}
    bundle_manifest_sha: str | None = None
    if manifest_path.is_file():
        bundle_manifest_sha = _sha256_file(manifest_path)
        bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checksums_path = bdir / "checksums.sha256"
    checksums_sha: str | None = None
    checksum_entries: dict[str, str] = {}
    if checksums_path.is_file():
        checksums_sha = _sha256_file(checksums_path)
        checksum_entries = _parse_checksums_file(checksums_path)

    scaffold_sha = _sha256_file(spath)
    scaffold_checksum_verified: bool | None = None
    try:
        rel_scaffold = spath.resolve().relative_to(bdir.resolve()).as_posix()
    except ValueError:
        rel_scaffold = spath.name

    expected_sha = checksum_entries.get(rel_scaffold)
    if expected_sha is None:
        for art in bundle_manifest.get("artifacts", []):
            if isinstance(art, dict) and art.get("path") == rel_scaffold:
                expected_sha = art.get("sha256")
                break
    if expected_sha is not None:
        scaffold_checksum_verified = scaffold_sha == expected_sha

    commit_sha = generator_commit
    if commit_sha is None:
        commit_sha = _resolve_git_commit(Path(__file__).resolve().parents[3])

    eff_assembly = genome_assembly
    if "genome_assembly" in bundle_manifest and "gene_annotation" in bundle_manifest:
        if genome_assembly == "GRCm38/GENCODE_M25":
            eff_assembly = f"{bundle_manifest['genome_assembly']}/{bundle_manifest['gene_annotation']}"

    scaffold = _safe_torch_load_graph(spath)
    val_report = validate_cell_regulatory_state(scaffold, raise_on_error=False)

    node_counts = {nt: 0 for nt in REQUIRED_SCAFFOLD_NODE_TYPES}
    for nt in scaffold.node_types:
        node_counts[nt] = int(scaffold[nt].x.shape[0])

    edge_counts: dict[str, int] = {}
    for etype in scaffold.edge_types:
        key = f"{etype[0]}__{etype[1]}__{etype[2]}"
        edge_counts[key] = int(scaffold[etype].edge_index.shape[1])

    evidence_tier_counts, edge_evidence_tiers = _extract_evidence_tiers(scaffold)

    ppi_counts: dict[str, int] = {}
    for nt in ("regulator", "cpa_factor"):
        if nt in scaffold.node_types and hasattr(scaffold[nt], "ppi_edge_index"):
            ppi_counts[nt] = int(scaffold[nt].ppi_edge_index.shape[1])

    conn_audit, intentional, unexpected = _audit_protein_connectivity(
        scaffold, intentional_exclusions_input=intentional_exclusions
    )

    p3_verified = False
    p3_status = "skipped_by_flag"
    p3_conservation: dict[str, Any] = {}
    if verify_via_phase3_loader:
        has_files, missing_files = _has_complete_phase3_bundle_files(bdir)
        if not has_files:
            p3_status = "skipped_partial_bundle"
            p3_conservation = {"missing_bundle_files": missing_files}
        else:
            p3_conservation = _verify_phase3_scaffold_conservation(
                bdir, scaffold, spath, tier=tier
            )
            p3_verified = bool(p3_conservation["all_conserved"])
            p3_status = "verified" if p3_verified else "conservation_mismatch"

    out_path_str = str(output_manifest_path) if output_manifest_path is not None else None
    manifest = Phase2ReplayManifest(
        manifest_version="phase2-replay-manifest/v1.0",
        created_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        bundle_dir=str(bdir),
        scaffold_path=str(spath),
        generator_commit=commit_sha,
        genome_assembly=eff_assembly,
        tier=tier,
        bundle_schema_version=bundle_manifest.get("schema_version"),
        bundle_created_utc=bundle_manifest.get("created_utc"),
        bundle_manifest_sha256=bundle_manifest_sha,
        checksums_file_sha256=checksums_sha,
        scaffold_sha256=scaffold_sha,
        scaffold_checksum_verified=scaffold_checksum_verified,
        scaffold_version=getattr(scaffold, "scaffold_version", None),
        schema_valid=val_report.valid,
        schema_errors=list(val_report.errors),
        node_counts=node_counts,
        edge_counts=edge_counts,
        evidence_tier_counts=evidence_tier_counts,
        edge_evidence_tiers=edge_evidence_tiers,
        ppi_edge_counts=ppi_counts,
        connectivity_audit=conn_audit,
        intentional_exclusions=intentional,
        unexpected_disconnected_proteins=unexpected,
        phase3_loader_verified=p3_verified,
        phase3_loader_status=p3_status,
        phase3_conservation=p3_conservation,
        output_manifest_path=out_path_str,
    )

    if output_manifest_path is not None:
        out_p = Path(output_manifest_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")

    return manifest


# ---------------------------------------------------------------------------
# 3. Longitudinal Provenance Audit (Codex #12)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpstreamInputProvenance:
    """Epistemic forecast regime classification for one upstream longitudinal artifact."""

    input_name: str
    regime: Literal["transductive", "strict_source_forecast", "unverified_missing_provenance"]
    fit_epochs: list[int]
    held_out_epochs: list[int]
    overlapping_epochs: list[int]
    future_epochs_relative_to_origin: list[int] = field(default_factory=list)
    future_epochs_by_eval_step: dict[str, list[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class LongitudinalProvenanceAudit:
    """Provenance audit separating transductive vs strict-source forecast, one-step vs rollout, and WOT vs CR2."""

    audit_version: str
    split_name: str
    allow_cell_level_pairing: bool
    overall_regime: Literal["transductive", "strict_source_forecast", "unverified_missing_provenance"]
    is_transductive: bool
    is_strict_source_forecast: bool
    held_out_epochs: list[int]
    train_steps: list[str]
    eval_steps: list[str]
    upstream_inputs: dict[str, UpstreamInputProvenance]
    uncertainty_unit: str
    uncertainty_unit_valid: bool
    uncertainty_unit_warning: str | None
    one_step_interpolation_metrics: dict[str, Any]
    closed_loop_rollout_metrics: dict[str, Any]
    wot_vs_cellrank_comparison: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_uncertainty_unit(unit: str) -> tuple[bool, str | None]:
    norm = str(unit).strip().lower()
    if not norm:
        return False, "uncertainty_unit is empty; must specify complete biological replicate or library blocks."
    forbidden_tokens = ("flat_cell", "single_cell", "unblocked", "naive_cell")
    if any(tok in norm for tok in forbidden_tokens):
        return (
            False,
            f"uncertainty_unit={unit!r} indicates flat/unblocked cell resampling, violating block-level inference.",
        )
    if norm in ("cell", "cells", "metacell", "metacells", "sample", "samples"):
        return (
            False,
            f"uncertainty_unit={unit!r} resamples individual cells/metacells instead of complete replicate/library blocks.",
        )
    allowed_roots = ("replicate", "library", "donor", "gene_cluster")
    if not any(tok in norm for tok in allowed_roots):
        return (
            False,
            f"uncertainty_unit={unit!r} does not identify complete replicate/library blocks.",
        )
    return True, None


def _coerce_metric_dict(entry: Any) -> dict[str, Any]:
    if isinstance(entry, Mapping):
        return dict(entry)
    return asdict(entry)


def _extract_report_payload(report: LongitudinalBenchmarkReport | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(report, Mapping):
        return dict(report)
    if hasattr(report, "to_dict") and callable(report.to_dict):
        return dict(report.to_dict())
    return asdict(report)


_STEP_EPOCH_RE = re.compile(r"^[Ee]?(\d+)$")


def _parse_step_epochs(step_id: str) -> tuple[int, int] | None:
    if "_to_" not in step_id:
        return None
    src_raw, tgt_raw = step_id.split("_to_", 1)
    m_src = _STEP_EPOCH_RE.match(src_raw.strip())
    m_tgt = _STEP_EPOCH_RE.match(tgt_raw.strip())
    if m_src is None or m_tgt is None:
        return None
    return int(m_src.group(1)), int(m_tgt.group(1))


def _compare_wot_vs_cellrank(
    metrics_by_model: Mapping[str, Mapping[str, Any]],
    closed_loop_by_model: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    wot_cr_key = "utrnnet_v02_vector_field"
    wot_only_key = "utrnnet_v02_vector_field_wot_only"
    if wot_cr_key not in metrics_by_model or wot_only_key not in metrics_by_model:
        return {
            "available": False,
            "reason": "Both 'utrnnet_v02_vector_field' (WOT+CellRank) and "
            "'utrnnet_v02_vector_field_wot_only' (WOT-only) must be present for paired comparison.",
        }

    m_cr = metrics_by_model[wot_cr_key]
    m_wo = metrics_by_model[wot_only_key]

    support_keys = ("n_transitions", "n_source_samples", "n_valid_delta_apa", "n_cellrank2_kernel_targets")
    support_mismatches = {
        k: (m_wo.get(k), m_cr.get(k))
        for k in support_keys
        if m_wo.get(k) != m_cr.get(k)
    }

    metric_specs = (
        ("sinkhorn_w2_distance", False),
        ("barycentric_cosine_sim", True),
        ("cr2_fate_brier", False),
        ("cr2_fate_ece", False),
        ("cellrank2_kernel_brier", False),
        ("delta_si_pearson", True),
        ("delta_ipa_pearson", True),
        ("delta_log1p_mu_pearson", True),
    )
    paired_deltas: dict[str, dict[str, float | bool | None]] = {}
    for m_name, higher_better in metric_specs:
        v_wo = m_wo.get(m_name)
        v_cr = m_cr.get(m_name)
        if v_wo is None or v_cr is None:
            paired_deltas[m_name] = {
                "wot_only": None if v_wo is None else float(v_wo),
                "wot_plus_cellrank": None if v_cr is None else float(v_cr),
                "delta_wot_plus_cellrank_minus_wot_only": None,
                "improved": None,
            }
            continue
        f_wo = float(v_wo)
        f_cr = float(v_cr)
        delta = f_cr - f_wo
        improved = (delta > 0.0) if higher_better else (delta < 0.0)
        paired_deltas[m_name] = {
            "wot_only": f_wo,
            "wot_plus_cellrank": f_cr,
            "delta_wot_plus_cellrank_minus_wot_only": delta,
            "higher_is_better": higher_better,
            "improved": improved,
        }

    # Closed-loop path comparisons on common paths/epochs
    rollout_comparison: dict[str, list[dict[str, Any]]] = {}
    cl_cr = closed_loop_by_model.get(wot_cr_key, {})
    cl_wo = closed_loop_by_model.get(wot_only_key, {})
    for path_key in sorted(set(cl_cr.keys()) & set(cl_wo.keys())):
        steps_cr = cl_cr[path_key]
        steps_wo = cl_wo[path_key]
        path_rows: list[dict[str, Any]] = []
        for idx, (s_wo, s_cr) in enumerate(zip(steps_wo, steps_cr), start=1):
            w2_wo = s_wo.get("sinkhorn_w2_distance")
            w2_cr = s_cr.get("sinkhorn_w2_distance")
            w2_delta = (float(w2_cr) - float(w2_wo)) if (w2_wo is not None and w2_cr is not None) else None
            path_rows.append(
                {
                    "horizon": idx,
                    "epoch": s_cr.get("epoch", s_wo.get("epoch")),
                    "n_source_samples_match": s_wo.get("n_source_samples") == s_cr.get("n_source_samples"),
                    "wot_only_sinkhorn_w2": w2_wo,
                    "wot_plus_cellrank_sinkhorn_w2": w2_cr,
                    "delta_sinkhorn_w2": w2_delta,
                }
            )
        rollout_comparison[path_key] = path_rows

    return {
        "available": True,
        "common_support_verified": len(support_mismatches) == 0,
        "support_mismatches": support_mismatches,
        "support_counts": {k: m_cr.get(k) for k in support_keys},
        "one_step_metric_deltas": paired_deltas,
        "closed_loop_rollout_comparison": rollout_comparison,
    }


def build_longitudinal_provenance_audit(
    report: LongitudinalBenchmarkReport | Mapping[str, Any],
    wot_fit_epochs: Sequence[int] | None = None,
    embedding_fit_epochs: Sequence[int] | None = None,
    cellrank_fit_epochs: Sequence[int] | None = None,
    held_out_epochs: Sequence[int] | None = None,
    uncertainty_unit: str = "biological_replicate_or_library_block",
    *,
    strict_uncertainty_unit: bool = False,
    strict: bool = False,
) -> LongitudinalProvenanceAudit:
    """Audit longitudinal forecast regime (transductive vs strict source forecast) and separate one-step vs rollout.

    Enforces:
    - Non-empty declared split (`train_steps`, `eval_steps`, `held_out_epochs`) and explicit upstream fit epochs.
      Missing/unparseable provenance raises `ValueError` when `strict=True`, or is marked
      `"unverified_missing_provenance"` when `strict=False` (never `"strict_source_forecast"`).
    - Zero overlap between `held_out_epochs` and any epoch referenced in `train_steps` (always raises `ValueError`).
    - Every upstream artifact (`wot_couplings`, `manifold_embeddings`, `cellrank2_kernel`) is checked against each
      forecast origin `src` in `eval_steps`: any fit epoch `> src` (even if distinct from the scored target epoch)
      classifies the artifact as `"transductive"`.
    """
    payload = _extract_report_payload(report)
    if payload.get("allow_cell_level_pairing", False):
        raise ValueError("Longitudinal report violates allow_cell_level_pairing=False!")

    raw_held_out = held_out_epochs if held_out_epochs is not None else payload.get("held_out_epochs")
    resolved_held_out = sorted({int(e) for e in raw_held_out}) if raw_held_out is not None else []
    held_set = set(resolved_held_out)

    eval_steps = [str(s) for s in (payload.get("eval_steps") or [])]
    train_steps = [str(s) for s in (payload.get("train_steps") or [])]

    notes: list[str] = []
    missing_reasons: list[str] = []

    if not train_steps:
        missing_reasons.append("train_steps is missing or empty")
    if not eval_steps:
        missing_reasons.append("eval_steps is missing or empty")
    if not resolved_held_out:
        missing_reasons.append("held_out_epochs is missing or empty")

    train_epochs: set[int] = set()
    unparseable_train_steps: list[str] = []
    for st in train_steps:
        parsed = _parse_step_epochs(st)
        if parsed is None:
            unparseable_train_steps.append(st)
        else:
            train_epochs.update(parsed)
    if unparseable_train_steps:
        missing_reasons.append(f"unparseable train_steps: {unparseable_train_steps}")

    parsed_eval_steps: list[tuple[str, int, int]] = []
    unparseable_eval_steps: list[str] = []
    for st in eval_steps:
        parsed = _parse_step_epochs(st)
        if parsed is None:
            unparseable_eval_steps.append(st)
        else:
            parsed_eval_steps.append((st, parsed[0], parsed[1]))
    if unparseable_eval_steps:
        missing_reasons.append(f"unparseable eval_steps: {unparseable_eval_steps}")

    # Always reject any held-out epoch that appears in model training transitions
    train_held_overlap = sorted(train_epochs & held_set)
    if train_held_overlap:
        raise ValueError(
            f"Longitudinal split leakage violation: held-out epoch(s) {train_held_overlap} "
            f"appear in model train_steps {train_steps}."
        )

    input_specs = (
        ("wot_couplings", wot_fit_epochs),
        ("manifold_embeddings", embedding_fit_epochs),
        ("cellrank2_kernel", cellrank_fit_epochs),
    )
    upstream_inputs: dict[str, UpstreamInputProvenance] = {}
    for input_name, epochs_arg in input_specs:
        if epochs_arg is None:
            missing_reasons.append(f"{input_name}: fit_epochs unspecified")
            notes.append(
                f"{input_name}: fit_epochs unspecified; cannot verify strict source forecast."
            )
            upstream_inputs[input_name] = UpstreamInputProvenance(
                input_name=input_name,
                regime="unverified_missing_provenance",
                fit_epochs=[],
                held_out_epochs=resolved_held_out,
                overlapping_epochs=[],
                future_epochs_relative_to_origin=[],
                future_epochs_by_eval_step={},
            )
            continue
        fit_list = sorted({int(e) for e in epochs_arg})
        if not fit_list:
            missing_reasons.append(f"{input_name}: fit_epochs is empty")
            notes.append(
                f"{input_name}: fit_epochs is empty; cannot verify strict source forecast."
            )
            upstream_inputs[input_name] = UpstreamInputProvenance(
                input_name=input_name,
                regime="unverified_missing_provenance",
                fit_epochs=[],
                held_out_epochs=resolved_held_out,
                overlapping_epochs=[],
                future_epochs_relative_to_origin=[],
                future_epochs_by_eval_step={},
            )
            continue

        overlap = sorted(set(fit_list) & held_set)
        future_by_step: dict[str, list[int]] = {}
        future_union: set[int] = set()
        for st, src_ep, _tgt_ep in parsed_eval_steps:
            step_future = sorted(e for e in fit_list if e > src_ep)
            if step_future:
                future_by_step[st] = step_future
                future_union.update(step_future)
        future_epochs = sorted(future_union)

        if overlap or future_epochs:
            regime: Literal["transductive", "strict_source_forecast", "unverified_missing_provenance"] = (
                "transductive"
            )
            if future_epochs and not overlap:
                notes.append(
                    f"{input_name}: transductive due to future fit epoch(s) {future_epochs} "
                    f"relative to eval forecast origin(s) {future_by_step}."
                )
        elif not resolved_held_out or not parsed_eval_steps or unparseable_eval_steps:
            regime = "unverified_missing_provenance"
        else:
            regime = "strict_source_forecast"

        upstream_inputs[input_name] = UpstreamInputProvenance(
            input_name=input_name,
            regime=regime,
            fit_epochs=fit_list,
            held_out_epochs=resolved_held_out,
            overlapping_epochs=overlap,
            future_epochs_relative_to_origin=future_epochs,
            future_epochs_by_eval_step=future_by_step,
        )

    if missing_reasons:
        msg = "Missing or incomplete longitudinal provenance: " + "; ".join(missing_reasons)
        if strict:
            raise ValueError(msg)
        notes.append(msg)

    is_transductive = any(u.regime == "transductive" for u in upstream_inputs.values())
    if missing_reasons:
        overall_regime: Literal["transductive", "strict_source_forecast", "unverified_missing_provenance"] = (
            "unverified_missing_provenance"
        )
    elif is_transductive:
        overall_regime = "transductive"
    else:
        overall_regime = "strict_source_forecast"

    unit_ok, unit_warn = _validate_uncertainty_unit(uncertainty_unit)
    if not unit_ok and strict_uncertainty_unit:
        raise ValueError(unit_warn)

    max_train_epoch = max(train_epochs) if train_epochs else -1

    interpolation_steps: list[str] = []
    extrapolation_steps: list[str] = []
    for st in eval_steps:
        parsed = _parse_step_epochs(st)
        if parsed is not None and max_train_epoch >= 0 and parsed[1] <= max_train_epoch:
            interpolation_steps.append(st)
        else:
            extrapolation_steps.append(st)

    raw_metrics = payload.get("metrics_by_model", {})
    metrics_by_model: dict[str, dict[str, Any]] = {
        str(k): _coerce_metric_dict(v) for k, v in raw_metrics.items()
    }
    one_step_models: dict[str, dict[str, Any]] = {}
    for m_name, m_dict in metrics_by_model.items():
        scalar_keys = (
            "n_transitions",
            "n_source_samples",
            "n_valid_delta_apa",
            "sinkhorn_w2_distance",
            "barycentric_cosine_sim",
            "permuted_cosine_sim",
            "cosine_z_score",
            "cosine_p_value",
            "delta_si_pearson",
            "delta_si_spearman",
            "delta_si_mae",
            "delta_m_genomic_pearson",
            "delta_m_genomic_spearman",
            "delta_ipa_pearson",
            "delta_ipa_spearman",
            "delta_ipa_mae",
            "delta_log1p_mu_pearson",
            "delta_log1p_mu_spearman",
            "delta_log1p_mu_mse",
            "cr2_fate_brier",
            "cr2_fate_ece",
            "n_cellrank2_kernel_targets",
            "cellrank2_kernel_brier",
        )
        one_step_entry = {k: m_dict.get(k) for k in scalar_keys if k in m_dict}
        one_step_entry["epoch_ipa_trajectory"] = dict(m_dict.get("epoch_ipa_trajectory", {}))
        one_step_models[m_name] = one_step_entry

    one_step_section = {
        "eval_steps": eval_steps,
        "held_out_target_epochs": [f"E{e}" for e in resolved_held_out],
        "interpolation_steps": interpolation_steps,
        "extrapolation_steps": extrapolation_steps,
        "models": one_step_models,
    }

    raw_closed_loop = payload.get("closed_loop_by_model", {})
    closed_loop_models: dict[str, dict[str, list[dict[str, Any]]]] = {}
    all_paths: set[str] = set()
    for m_name, path_map in raw_closed_loop.items():
        m_paths: dict[str, list[dict[str, Any]]] = {}
        for path_str, steps in dict(path_map).items():
            all_paths.add(str(path_str))
            formatted_steps: list[dict[str, Any]] = []
            for horizon_idx, step_entry in enumerate(steps, start=1):
                se = dict(step_entry)
                pred_ipa = se.get("pred_mean_ipa")
                emp_ipa = se.get("emp_mean_ipa")
                ipa_abs_err = (
                    abs(float(pred_ipa) - float(emp_ipa))
                    if pred_ipa is not None and emp_ipa is not None
                    else None
                )
                formatted_steps.append(
                    {
                        "horizon": horizon_idx,
                        "epoch": se.get("epoch"),
                        "n_source_samples": se.get("n_source_samples"),
                        "n_valid_ipa": se.get("n_valid_ipa"),
                        "sinkhorn_w2_distance": se.get("sinkhorn_w2_distance"),
                        "pred_mean_ipa": pred_ipa,
                        "emp_mean_ipa": emp_ipa,
                        "ipa_abs_error": ipa_abs_err,
                    }
                )
            m_paths[str(path_str)] = formatted_steps
        closed_loop_models[str(m_name)] = m_paths

    closed_loop_section = {
        "paths": sorted(all_paths),
        "models": closed_loop_models,
    }

    wot_vs_cr = _compare_wot_vs_cellrank(metrics_by_model, closed_loop_models)

    return LongitudinalProvenanceAudit(
        audit_version="longitudinal-provenance-audit/v1.0",
        split_name=str(payload.get("split_name", "unspecified")),
        allow_cell_level_pairing=False,
        overall_regime=overall_regime,
        is_transductive=is_transductive,
        is_strict_source_forecast=(overall_regime == "strict_source_forecast"),
        held_out_epochs=resolved_held_out,
        train_steps=train_steps,
        eval_steps=eval_steps,
        upstream_inputs=upstream_inputs,
        uncertainty_unit=uncertainty_unit,
        uncertainty_unit_valid=unit_ok,
        uncertainty_unit_warning=unit_warn,
        one_step_interpolation_metrics=one_step_section,
        closed_loop_rollout_metrics=closed_loop_section,
        wot_vs_cellrank_comparison=wot_vs_cr,
        notes=notes,
    )


__all__ = [
    "BlockBootstrapCI",
    "LongitudinalProvenanceAudit",
    "Phase2ReplayManifest",
    "UpstreamInputProvenance",
    "build_and_verify_phase2_replay_manifest",
    "build_longitudinal_provenance_audit",
    "paired_block_bootstrap_ci",
]
