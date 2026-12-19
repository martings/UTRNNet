"""HuggingFace Release Bundle Generator, Integrity Verifier, and Hub Loader for Regulatory Priors.

Prepares and safely loads publication bundles for HuggingFace Hub containing:
1. `README.md` dataset/model card documenting exact payloads, illustrative prior status,
   evidence tiers, and per-asset redistribution terms.
2. `rbp_prior_catalog.parquet` & `rbp_prior_catalog.json`.
3. Data-only (`weights_only=True`-safe) `cell-regulatory-state/v0.1` illustrative prior state
   dictionaries (`preassembled_human_prior_graph.pt`, `preassembled_mouse_prior_graph.pt`,
   `preassembled_full_prior_graph.pt`).
4. `manifest.json` and `checksums.sha256` with cryptographic SHA-256 integrity checksums.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import SCHEMA_VERSION, validate_cell_regulatory_state
from utrnnet.graphs.serialization import hetero_data_from_dict, hetero_data_to_dict
from utrnnet.priors.catalog import export_catalog_to_dataframe
from utrnnet.priors.graph_builder import (
    DEFAULT_PRIOR_GENES,
    build_preassembled_regulatory_prior_graph,
)

PRIOR_BUNDLE_FORMAT = "cell-regulatory-state-dict-v0.1"
DEFAULT_HF_REPO_ID = "martings/utrnnet-regulatory-priors"
VALID_PRIOR_SPECIES: frozenset[str] = frozenset({"human", "mouse", "full"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")

_ASSET_METADATA: dict[str, dict[str, Any]] = {
    "README.md": {
        "role": "dataset_card",
        "is_illustrative_prior": False,
        "evidence_basis": (
            "Documentation of curated ENCODE eCLIP, POSTAR3 PAR-CLIP, SCAPTURE DeepPASS, "
            "and illustrative prior scaffolds"
        ),
        "redistribution_terms": "CC0-1.0 / MIT (UTRNNet release documentation)",
    },
    "rbp_prior_catalog.parquet": {
        "role": "curated_prior_catalog",
        "is_illustrative_prior": False,
        "evidence_basis": (
            "Curated public registry basis: ENCODE eCLIP, POSTAR3 PAR-CLIP, SCAPTURE DeepPASS, "
            "and peer-reviewed biochemical precedents across evidence tiers "
            "(direct_capture_gold, experimental_other_context, motif_supported_capture, motif_only_prior)"
        ),
        "redistribution_terms": "CC-BY-4.0 (curated public registry basis with upstream accession citations)",
    },
    "rbp_prior_catalog.json": {
        "role": "curated_prior_catalog",
        "is_illustrative_prior": False,
        "evidence_basis": (
            "Curated public registry basis: ENCODE eCLIP, POSTAR3 PAR-CLIP, SCAPTURE DeepPASS, "
            "and peer-reviewed biochemical precedents across evidence tiers "
            "(direct_capture_gold, experimental_other_context, motif_supported_capture, motif_only_prior)"
        ),
        "redistribution_terms": "CC-BY-4.0 (curated public registry basis with upstream accession citations)",
    },
    "preassembled_human_prior_graph.pt": {
        "role": "illustrative_prior_graph",
        "species": "human",
        "is_illustrative_prior": True,
        "evidence_basis": (
            "Illustrative prior graph: canonical human benchmark target scaffolds combined with "
            "curated RBP intrinsic vectors (motif_heuristic / prior_only; weights_only=True state dict)"
        ),
        "redistribution_terms": "CC0-1.0 (derived illustrative prior tensor payload, cell-regulatory-state/v0.1)",
    },
    "preassembled_mouse_prior_graph.pt": {
        "role": "illustrative_prior_graph",
        "species": "mouse",
        "is_illustrative_prior": True,
        "evidence_basis": (
            "Illustrative prior graph: canonical mouse benchmark target scaffolds combined with "
            "curated RBP intrinsic vectors (motif_heuristic / prior_only; weights_only=True state dict)"
        ),
        "redistribution_terms": "CC0-1.0 (derived illustrative prior tensor payload, cell-regulatory-state/v0.1)",
    },
    "preassembled_full_prior_graph.pt": {
        "role": "illustrative_prior_graph",
        "species": "full",
        "is_illustrative_prior": True,
        "evidence_basis": (
            "Illustrative prior graph: combined human+mouse canonical target scaffolds with "
            "curated RBP intrinsic vectors (motif_heuristic / prior_only; weights_only=True state dict)"
        ),
        "redistribution_terms": "CC0-1.0 (derived illustrative prior tensor payload, cell-regulatory-state/v0.1)",
    },
}

HF_CARD_TEMPLATE = """---
language:
- en
license: mit
tags:
- biology
- computational-biology
- genomics
- transcriptomics
- alternative-polyadenylation
- rna-binding-proteins
- eclip
- intronic-polyadenylation
- pytorch-geometric
- graph-neural-network
pretty_name: "UTRNNet: Pre-assembled RBP, Splicing & Polyadenylation Regulatory Priors"
task_categories:
- graph-ml
- feature-extraction
size_categories:
- 1K<n<10K
---

# UTRNNet Pre-assembled RBP & Splicing Regulatory Priors

Official foundational regulatory prior catalogs and **illustrative prior** graph scaffolds for **UTRNNet** (UTR Regulatory Neural Network).

> **Important Epistemic Notice — Illustrative Priors:**
> The preassembled `.pt` files (`preassembled_human_prior_graph.pt`, `preassembled_mouse_prior_graph.pt`, and `preassembled_full_prior_graph.pt`) are **illustrative priors** serialized as data-only (`weights_only=True`-safe) `cell-regulatory-state-dict-v0.1` payloads. They encode canonical synthetic target-gene UTR architectures (`motif_heuristic` / `prior_only` tiers) paired with curated RBP intrinsic vectors for schema verification, prototyping, and prior initialization — they are **not** empirical single-cell patient measurements.

## 1. Bundle Assets, Evidence Tiers & Redistribution Terms

| Payload File | Role | Illustrative Prior | Evidence Basis & Tiers | Redistribution / License Terms |
|---|---|---|---|---|
| `README.md` | Dataset / model card | `false` | Documentation of curated sources and illustrative scaffolds | `CC0-1.0` / `MIT` |
| `rbp_prior_catalog.parquet` | Curated RBP & splicing catalog (Parquet) | `false` | Curated public registry basis (ENCODE eCLIP, POSTAR3 PAR-CLIP, SCAPTURE DeepPASS; `direct_capture_gold`, `experimental_other_context`, `motif_supported_capture`, `motif_only_prior`) | `CC-BY-4.0` (curated public registry basis) |
| `rbp_prior_catalog.json` | Curated RBP & splicing catalog (JSON) | `false` | Curated public registry basis (ENCODE eCLIP, POSTAR3 PAR-CLIP, SCAPTURE DeepPASS; same evidence tiers) | `CC-BY-4.0` (curated public registry basis) |
| `preassembled_human_prior_graph.pt` | Illustrative human prior graph (`cell-regulatory-state-dict-v0.1`) | `true` | Illustrative human scaffold + curated RBP intrinsic vectors (`motif_heuristic`, `prior_only`) | `CC0-1.0` |
| `preassembled_mouse_prior_graph.pt` | Illustrative mouse prior graph (`cell-regulatory-state-dict-v0.1`) | `true` | Illustrative mouse scaffold + curated RBP intrinsic vectors (`motif_heuristic`, `prior_only`) | `CC0-1.0` |
| `preassembled_full_prior_graph.pt` | Illustrative combined human+mouse prior graph (`cell-regulatory-state-dict-v0.1`) | `true` | Illustrative human+mouse scaffold + curated RBP intrinsic vectors (`motif_heuristic`, `prior_only`) | `CC0-1.0` |
| `manifest.json` | Cryptographic asset manifest | `false` | `schema_version=cell-regulatory-state/v0.1`, `weights_only_safe=true`, SHA-256 + byte sizes | `CC0-1.0` |
| `checksums.sha256` | SHA-256 digest list | `false` | Integrity verification digests for all bundle payloads | `CC0-1.0` |

## 2. Scientific Overview & Motivation

Heterogeneous Graph Neural Networks trained purely on sparse, dataset-specific single-cell expression or co-occurrence matrices frequently overfit to narrow tissue contexts (e.g. mammary developmental stages or specific acute viral responses), failing to generalize to primary immune populations or cancer cell lines.

This repository provides **universal biophysically grounded regulatory priors** that decouple intrinsic biochemical mechanisms from tissue-specific transcriptional dosage:

1. **Stabilizing AUBPs (e.g., ELAVL1 / HuR)**:
   - Target motifs: `AUUUA`, `AUUUUA`, U-rich tracts.
   - Intrinsic direction: Decreases decay rate ($-0.95$), increases steady-state expression ($+0.90$), promotes distal 3'UTR retention / lengthening ($+0.85$).
   - Grounded in ENCODE eCLIP (ENCSR000EEO) and PAR-CLIP.

2. **Destabilizing AUBPs & ARE Decay Machinery (e.g., ZFP36 / TTP, ZFP36L1, KHSRP, HNRNPD, CNOT4)**:
   - Target motifs: `UAUUUAU`, `UUAUUUAUU`.
   - Intrinsic direction: Accelerates decay ($+0.95$), downregulates expression ($-0.90$), clears distal ARE-bearing isoforms ($-0.80$).
   - Grounded in POSTAR3 PAR-CLIP (POSTAR3_CLIP_0045) and ENCODE eCLIP (ENCSR000EGN).

3. **Cleavage and Polyadenylation (CPA) Machinery (e.g., NUDT21, CPSF6, CSTF2, PABPN1, PABPC1)**:
   - CFIm (NUDT21/CPSF6): Recognizes `UGUA` upstream of distal PAS; strictly promotes 3'UTR lengthening ($+0.95$).
   - CstF (CSTF2): Recognizes downstream `UGUUU`; promotes proximal cleavage / shortening ($-0.90$).
   - Grounded in ENCODE eCLIP (ENCSR000CFM, ENCSR000CST, ENCSR000PBN).

4. **Splicing & Intronic Polyadenylation (IPA) Regulators (e.g., U1 snRNP / SNRNP70, U2AF65, SR proteins)**:
   - U1 snRNP telescripting: Protects nascent pre-mRNAs against premature intronic cleavage and polyadenylation ($+0.98$ IPA suppression).
   - Grounded in SCAPTURE DeepPASS intronic capture and telescripting cross-linking assays.

---

## 3. Epistemic Separation

| Level | Component | Source | Epistemic Status |
|---|---|---|---|
| Level 1 | Physical Binding Evidence | ENCODE eCLIP, PAR-CLIP, POSTAR3 | Observed Physical Capture |
| Level 2 | Intrinsic Effect Vectors | Biochemical Literature Precedents | Biophysical Mechanistic Prior |
| Level 3 | Quantitative Cleavage & Dosage | scPolASeq (Sierra / SCAPTURE) | Observed Single-Cell Evidence |
| Level 4 | Consolidated Latent Representation | UTRNNet HeteroGNN | Inferred Regulatory State |

---

## 4. Quickstart: Verified Loading and Consolidation in Python

```python
from utrnnet.priors import (
    load_preassembled_prior_graph,
    load_prior_from_hub,
    consolidate_prior_with_scpolaseq,
)

# 1. Load verified illustrative prior graph from a pinned Hub revision or local bundle
prior_graph = load_prior_from_hub(
    "human",
    repo_id="martings/utrnnet-regulatory-priors",
    revision="v1.0.0",
)
# Or from a verified local bundle directory:
# prior_graph = load_preassembled_prior_graph("human", bundle_dir="/path/to/hf_bundle")
print("Regulator nodes:", prior_graph["regulator"].num_nodes)
print("Intrinsic vectors:", prior_graph["regulator"].intrinsic_vector.shape)

# 2. Consolidate with scPolASeq cell-type observations
consolidated = consolidate_prior_with_scpolaseq(
    prior_graph,
    regulator_abundance_by_population=my_regulator_df,
    pas_quantification_by_population=my_pas_df,
    population_name="Classical_Monocytes",
)
```

---

## 5. Citation

If you use these pre-assembled prior catalogs or illustrative prior graphs in your research, please cite:
- **UTRNNet Architecture**: https://github.com/martings/UTRNNet
- **scPolASeq Pipeline & SCAPTURE**: https://github.com/martings/scPolASeq
- **ENCODE eCLIP Consortium**: Van Nostrand et al., *Nature* 583, 711-719 (2020).
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_commit_sha(value: str) -> bool:
    return isinstance(value, str) and len(value) == 40 and all(ch in _HEX_CHARS for ch in value)


def _detect_hf_blobs_root(bundle_dir: Path, resolved_root: Path) -> Path | None:
    """Return the verified sibling `blobs/` directory when `bundle_dir` is an HF Hub snapshot."""
    abs_dir = Path(os.path.abspath(bundle_dir))
    if abs_dir.parent.name != "snapshots" or not _is_commit_sha(abs_dir.name):
        return None
    repo_dir = abs_dir.parent.parent
    if not repo_dir.name.startswith("models--"):
        return None
    if abs_dir.is_symlink() or abs_dir.parent.is_symlink() or repo_dir.is_symlink():
        return None
    blobs_candidate = repo_dir / "blobs"
    if blobs_candidate.is_symlink() or not blobs_candidate.is_dir():
        return None
    resolved_repo = repo_dir.resolve()
    resolved_blobs = blobs_candidate.resolve()
    if not resolved_root.is_relative_to(resolved_repo) or not resolved_blobs.is_relative_to(resolved_repo):
        return None
    return resolved_blobs


def _resolve_safe_asset_path(
    rel_path: Any,
    bundle_root: Path,
    *,
    allowed_blobs_root: Path | None = None,
) -> Path:
    if not isinstance(rel_path, str) or not rel_path or rel_path.strip() != rel_path:
        raise ValueError(f"Manifest file path must be a non-empty relative string, got {rel_path!r}")
    if "\\" in rel_path or "\x00" in rel_path:
        raise ValueError(f"Unsafe manifest file path rejected: {rel_path!r}")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or rel_path.startswith("/") or ".." in posix.parts:
        raise ValueError(f"Unsafe manifest path traversal or absolute path rejected: {rel_path!r}")
    if not posix.parts or rel_path in (".", "./") or ":" in posix.parts[0]:
        raise ValueError(f"Unsafe manifest relative path rejected: {rel_path!r}")
    resolved = (bundle_root / posix).resolve()
    if resolved.is_relative_to(bundle_root):
        return resolved
    if allowed_blobs_root is not None and resolved.is_relative_to(allowed_blobs_root):
        return resolved
    raise ValueError(f"Manifest path escapes bundle root {bundle_root}: {rel_path!r}")


def _normalize_species(species: str) -> str:
    if not isinstance(species, str):
        raise ValueError(f"Unsupported species {species!r}; expected one of {sorted(VALID_PRIOR_SPECIES)}")
    norm = species.strip().lower()
    if norm not in VALID_PRIOR_SPECIES:
        raise ValueError(f"Unsupported species {species!r}; expected one of {sorted(VALID_PRIOR_SPECIES)}")
    return norm


def _load_safe_prior_graph(pt_path: Path) -> HeteroData:
    if not pt_path.is_file():
        raise FileNotFoundError(f"Prior graph payload does not exist: {pt_path}")
    try:
        payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            f"Refusing to deserialize {pt_path}: payload could not be loaded with "
            f"torch.load(..., weights_only=True) ({exc})"
        ) from exc

    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Prior graph payload in {pt_path} must be a {SCHEMA_VERSION!r} data-only dictionary"
        )
    graph = hetero_data_from_dict(payload)
    validate_cell_regulatory_state(graph, raise_on_error=True)
    return graph


def create_huggingface_prior_bundle(
    output_dir: Path | str,
    *,
    bundle_name: str = "utrnnet-regulatory-priors-v1.0",
) -> dict[str, Any]:
    """Create a checksummed, `weights_only=True`-safe publication bundle ready for HuggingFace Hub.

    Args:
        output_dir: Directory where the bundle assets will be written.
        bundle_name: Release version identifier.

    Returns:
        Manifest dictionary with schema metadata, per-asset provenance/terms, sizes, and SHA-256 digests.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Write README.md (Model/Dataset Card)
    readme_path = out / "README.md"
    readme_path.write_text(HF_CARD_TEMPLATE.strip() + "\n", encoding="utf-8")

    # 2. Export Tabular Catalog (Parquet & JSON)
    df_cat = export_catalog_to_dataframe()
    parquet_path = out / "rbp_prior_catalog.parquet"
    df_cat.to_parquet(parquet_path, index=False)

    json_path = out / "rbp_prior_catalog.json"
    json_records = df_cat.to_dict(orient="records")
    json_path.write_text(json.dumps(json_records, indent=2), encoding="utf-8")

    # 3. Build & Save Data-Only (`weights_only=True`-safe) Illustrative Prior Graphs
    human_genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSG")]
    g_human = build_preassembled_regulatory_prior_graph(target_genes=human_genes, seed=42)
    human_pt_path = out / "preassembled_human_prior_graph.pt"
    torch.save(hetero_data_to_dict(g_human), human_pt_path)

    mouse_genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSMUSG")]
    g_mouse = build_preassembled_regulatory_prior_graph(target_genes=mouse_genes, seed=43)
    mouse_pt_path = out / "preassembled_mouse_prior_graph.pt"
    torch.save(hetero_data_to_dict(g_mouse), mouse_pt_path)

    g_full = build_preassembled_regulatory_prior_graph(target_genes=DEFAULT_PRIOR_GENES, seed=44)
    full_pt_path = out / "preassembled_full_prior_graph.pt"
    torch.save(hetero_data_to_dict(g_full), full_pt_path)

    # 4. Generate Checksums and Manifest
    files_to_hash = [
        readme_path,
        parquet_path,
        json_path,
        human_pt_path,
        mouse_pt_path,
        full_pt_path,
    ]
    checksums = {f.name: _sha256_file(f) for f in files_to_hash}
    checksums_path = out / "checksums.sha256"
    checksums_text = "\n".join(f"{h}  {name}" for name, h in checksums.items())
    checksums_path.write_text(checksums_text, encoding="utf-8")

    files_manifest: dict[str, Any] = {}
    for fpath in files_to_hash:
        meta = dict(_ASSET_METADATA[fpath.name])
        meta["size_bytes"] = fpath.stat().st_size
        meta["sha256"] = checksums[fpath.name]
        files_manifest[fpath.name] = meta

    manifest: dict[str, Any] = {
        "bundle_name": bundle_name,
        "schema_version": SCHEMA_VERSION,
        "format": PRIOR_BUNDLE_FORMAT,
        "weights_only_safe": True,
        "is_illustrative_prior": True,
        "n_rbps_curated": len(df_cat),
        "n_classes": int(df_cat["functional_class"].nunique()),
        "target_genes_included": [g["symbol"] for g in DEFAULT_PRIOR_GENES],
        "files": files_manifest,
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def verify_prior_bundle_manifest(
    bundle_dir: Path | str,
    *,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Verify `manifest.json`, schema/safety flags, per-asset metadata, and optional SHA-256 digests."""
    bundle_root = Path(bundle_dir)
    if not bundle_root.exists() or not bundle_root.is_dir():
        raise FileNotFoundError(f"Prior bundle directory does not exist: {bundle_root}")

    resolved_root = bundle_root.resolve()
    blobs_root = _detect_hf_blobs_root(bundle_root, resolved_root)
    manifest_path = _resolve_safe_asset_path(
        "manifest.json",
        resolved_root,
        allowed_blobs_root=blobs_root,
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing bundle manifest: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse bundle manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"Bundle manifest {manifest_path} must be a JSON object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported bundle schema_version={manifest.get('schema_version')!r}; expected {SCHEMA_VERSION!r}"
        )
    if manifest.get("format") != PRIOR_BUNDLE_FORMAT:
        raise ValueError(
            f"Unsupported bundle format={manifest.get('format')!r}; expected {PRIOR_BUNDLE_FORMAT!r}"
        )
    if manifest.get("weights_only_safe") is not True:
        raise ValueError("Bundle manifest must explicitly declare weights_only_safe=true")
    if not isinstance(manifest.get("is_illustrative_prior"), bool):
        raise ValueError("Bundle manifest must explicitly declare boolean is_illustrative_prior")

    files_obj = manifest.get("files")
    if not isinstance(files_obj, dict) or not files_obj:
        raise ValueError("Bundle manifest 'files' must be a non-empty mapping")

    required_str_fields = ("role", "evidence_basis", "redistribution_terms")
    validated_entries: list[tuple[str, Path, dict[str, Any]]] = []
    for rel_path, entry in files_obj.items():
        target = _resolve_safe_asset_path(
            rel_path,
            resolved_root,
            allowed_blobs_root=blobs_root,
        )
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest entry for {rel_path!r} must be a dictionary")
        for req_field in required_str_fields:
            val = entry.get(req_field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Manifest entry for {rel_path!r} missing non-empty {req_field!r}")
        if not isinstance(entry.get("is_illustrative_prior"), bool):
            raise ValueError(f"Manifest entry for {rel_path!r} missing boolean 'is_illustrative_prior'")
        if not _is_nonneg_int(entry.get("size_bytes")):
            raise ValueError(f"Manifest entry for {rel_path!r} has invalid 'size_bytes'")
        expected_sha = entry.get("sha256")
        if not _is_valid_sha256(expected_sha):
            raise ValueError(f"Manifest entry for {rel_path!r} has invalid 'sha256'")
        validated_entries.append((rel_path, target, entry))

    for rel_path, target, entry in validated_entries:
        if not target.is_file():
            raise FileNotFoundError(f"Manifest-listed bundle asset missing on disk: {target}")
        if verify_checksums:
            actual_size = target.stat().st_size
            if actual_size != entry["size_bytes"]:
                raise ValueError(
                    f"Byte size mismatch for {rel_path!r}: expected {entry['size_bytes']}, got {actual_size}"
                )
            actual_sha = _sha256_file(target)
            expected_sha = entry["sha256"]
            if actual_sha != expected_sha.lower():
                raise ValueError(
                    f"SHA-256 checksum mismatch for {rel_path!r}: "
                    f"expected {expected_sha.lower()}, got {actual_sha}"
                )

    return manifest


def _validate_hub_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"A non-empty pinned {label} is required.")
    if "\\" in value or "\x00" in value or value.startswith("/") or ".." in PurePosixPath(value).parts:
        raise ValueError(f"Unsafe {label} value rejected: {value!r}")
    return value.strip()


def _default_cache_root() -> Path:
    env_dir = os.environ.get("UTRNNET_PRIOR_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "utrnnet" / "priors"


def _hf_repo_cache_dir(cache_root: Path, repo_id: str) -> Path:
    return cache_root / f"models--{repo_id.replace('/', '--')}"


def _resolve_hf_cached_snapshot(cache_root: Path, repo_id: str, revision: str) -> Path | None:
    """Resolve an immutable HF Hub snapshot directory (`models--org--repo/snapshots/<sha>`)."""
    repo_dir = _hf_repo_cache_dir(cache_root, repo_id)
    if not repo_dir.is_dir() or repo_dir.is_symlink():
        return None
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir() or snapshots_dir.is_symlink():
        return None
    resolved_snapshots = snapshots_dir.resolve()

    commit_candidates: list[str] = []
    if _is_commit_sha(revision):
        commit_candidates.append(revision)
        if revision.lower() != revision:
            commit_candidates.append(revision.lower())
    else:
        refs_dir = repo_dir / "refs"
        if refs_dir.is_dir() and not refs_dir.is_symlink():
            ref_file = refs_dir / revision
            if ref_file.is_symlink():
                raise ValueError(f"Unsafe symlinked ref file rejected: {ref_file}")
            if ref_file.is_file():
                resolved_refs = refs_dir.resolve()
                if not ref_file.resolve().is_relative_to(resolved_refs):
                    raise ValueError(f"Ref file escapes HF refs directory: {ref_file}")
                commit_sha = ref_file.read_text(encoding="utf-8").strip()
                if not _is_commit_sha(commit_sha):
                    raise ValueError(
                        f"Cached ref {revision!r} in {ref_file} does not contain a valid 40-char commit SHA: "
                        f"{commit_sha!r}"
                    )
                commit_candidates.append(commit_sha)

    for commit_sha in commit_candidates:
        snap_dir = snapshots_dir / commit_sha
        if snap_dir.is_symlink() or not snap_dir.is_dir():
            continue
        if not snap_dir.resolve().is_relative_to(resolved_snapshots):
            raise ValueError(f"Snapshot directory escapes HF snapshots root: {snap_dir}")
        manifest_entry = snap_dir / "manifest.json"
        if manifest_entry.exists() or manifest_entry.is_symlink():
            return snap_dir
    return None


def _publish_verified_hf_ref(cache_root: Path, repo_id: str, revision: str, bundle_dir: Path) -> None:
    """Atomically record `refs/<revision> -> <sha>` after an HF snapshot passes verification."""
    if _is_commit_sha(revision):
        return
    repo_dir = _hf_repo_cache_dir(cache_root, repo_id)
    snapshots_dir = repo_dir / "snapshots"
    abs_bundle = Path(os.path.abspath(bundle_dir))
    if not snapshots_dir.is_dir() or snapshots_dir.is_symlink():
        return
    if os.path.abspath(abs_bundle.parent) != os.path.abspath(snapshots_dir):
        return
    if not _is_commit_sha(abs_bundle.name):
        return
    refs_dir = repo_dir / "refs"
    if refs_dir.is_symlink():
        return
    ref_file = refs_dir / revision
    if ref_file.exists() or ref_file.is_symlink():
        return
    ref_file.parent.mkdir(parents=True, exist_ok=True)
    if not ref_file.parent.resolve().is_relative_to(refs_dir.resolve()):
        return
    tmp_ref = ref_file.with_name(f".{ref_file.name}.{os.getpid()}.tmp")
    tmp_ref.write_text(f"{abs_bundle.name}\n", encoding="utf-8")
    os.replace(tmp_ref, ref_file)


def _pinned_cache_dir(cache_root: Path, repo_id: str, revision: str) -> Path:
    safe_repo = repo_id.replace("/", "--")
    safe_rev = revision.replace("/", "--")
    return cache_root / safe_repo / safe_rev


def _invoke_fetcher(
    fetcher: Any,
    *,
    repo_id: str,
    revision: str,
    cache_root: Path,
    target_dir: Path,
    species: str,
    filename: str,
) -> Path:
    if hasattr(fetcher, "snapshot_download"):
        result = fetcher.snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=str(cache_root),
            local_files_only=False,
        )
    elif callable(fetcher):
        sig = inspect.signature(fetcher)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        available = {
            "repo_id": repo_id,
            "revision": revision,
            "cache_dir": cache_root,
            "local_dir": target_dir,
            "target_dir": target_dir,
            "output_dir": target_dir,
            "bundle_dir": target_dir,
            "species": species,
            "filename": filename,
        }
        required_params = [
            name
            for name, p in params.items()
            if p.default is inspect.Parameter.empty
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        ]
        if has_var_kw:
            result = fetcher(**available)
        elif all(req in available for req in required_params):
            kwargs = {name: available[name] for name in params if name in available}
            result = fetcher(**kwargs)
        else:
            pos_params = [
                p
                for p in params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            pos_args = (repo_id, revision, target_dir)[: len(pos_params)]
            result = fetcher(*pos_args)
    else:
        raise TypeError("fetcher must be callable or provide a snapshot_download method")

    if result is None:
        if (target_dir / "manifest.json").is_file():
            return target_dir
        if (cache_root / "manifest.json").is_file():
            return cache_root
        return target_dir
    res_path = Path(result)
    if res_path.is_file():
        return res_path.parent
    return res_path


def load_prior_from_hub(
    species: str = "human",
    *,
    repo_id: str = DEFAULT_HF_REPO_ID,
    revision: str = "main",
    cache_dir: Path | str | None = None,
    offline: bool = False,
    local_bundle_dir: Path | str | None = None,
    verify_checksums: bool = True,
    fetcher: Any = None,
) -> HeteroData:
    """Load an illustrative prior graph from a pinned Hub revision, verified cache, or local bundle.

    Enforces manifest validation, SHA-256 verification, and `torch.load(..., weights_only=True)`
    schema-validated deserialization. Never falls back to synthetic graph generation.
    """
    species_norm = _normalize_species(species)
    repo_clean = _validate_hub_identifier(repo_id, "repo_id")
    rev_clean = _validate_hub_identifier(revision, "revision")
    target_filename = f"preassembled_{species_norm}_prior_graph.pt"

    used_fetcher = False
    if local_bundle_dir is not None:
        bundle_dir = Path(local_bundle_dir)
    else:
        cache_root = Path(cache_dir) if cache_dir is not None else _default_cache_root()
        pinned_dir = _pinned_cache_dir(cache_root, repo_clean, rev_clean)
        hf_cached = _resolve_hf_cached_snapshot(cache_root, repo_clean, rev_clean)
        direct_cached = cache_dir is not None and (
            (cache_root / "manifest.json").exists() or (cache_root / "manifest.json").is_symlink()
        )

        if offline:
            if hf_cached is not None:
                bundle_dir = hf_cached
            elif (pinned_dir / "manifest.json").exists() or (pinned_dir / "manifest.json").is_symlink():
                bundle_dir = pinned_dir
            elif direct_cached:
                bundle_dir = cache_root
            else:
                raise FileNotFoundError(
                    f"Offline prior cache not found for {repo_clean}@{rev_clean} under {cache_root}"
                )
        elif fetcher is not None:
            used_fetcher = True
            bundle_dir = _invoke_fetcher(
                fetcher,
                repo_id=repo_clean,
                revision=rev_clean,
                cache_root=cache_root,
                target_dir=pinned_dir,
                species=species_norm,
                filename=target_filename,
            )
        elif hf_cached is not None:
            bundle_dir = hf_cached
        elif (pinned_dir / "manifest.json").exists() or (pinned_dir / "manifest.json").is_symlink():
            bundle_dir = pinned_dir
        elif direct_cached:
            bundle_dir = cache_root
        else:
            try:
                import huggingface_hub
            except ImportError as exc:
                raise ImportError(
                    "huggingface_hub is required to fetch priors from HuggingFace Hub when "
                    "no local_bundle_dir, cached bundle, or custom fetcher is provided."
                ) from exc
            snapshot_path = huggingface_hub.snapshot_download(
                repo_id=repo_clean,
                revision=rev_clean,
                cache_dir=str(cache_root),
                local_files_only=False,
            )
            used_fetcher = True
            bundle_dir = Path(snapshot_path)

    manifest = verify_prior_bundle_manifest(bundle_dir, verify_checksums=verify_checksums)
    if target_filename not in manifest["files"]:
        raise FileNotFoundError(f"Asset {target_filename!r} is missing from manifest in {bundle_dir}")

    resolved_root = bundle_dir.resolve()
    blobs_root = _detect_hf_blobs_root(bundle_dir, resolved_root)
    target_path = _resolve_safe_asset_path(
        target_filename,
        resolved_root,
        allowed_blobs_root=blobs_root,
    )
    graph = _load_safe_prior_graph(target_path)

    if local_bundle_dir is None and used_fetcher and blobs_root is not None:
        _publish_verified_hf_ref(cache_root, repo_clean, rev_clean, bundle_dir)

    return graph
