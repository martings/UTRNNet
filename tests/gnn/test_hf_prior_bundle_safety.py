"""Security, manifest integrity, data-only serialization, and Hub loader tests for HuggingFace prior bundles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest
import torch

from utrnnet.contracts.schema import SCHEMA_VERSION, validate_cell_regulatory_state
from utrnnet.priors import (
    DEFAULT_PRIOR_GENES,
    PRIOR_BUNDLE_FORMAT,
    RBP_PRIOR_REGISTRY,
    build_preassembled_regulatory_prior_graph,
    create_huggingface_prior_bundle,
    load_preassembled_prior_graph,
    load_prior_from_hub,
    verify_prior_bundle_manifest,
)


def _flip_last_byte(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    assert len(raw) > 0
    raw[-1] = (raw[-1] + 1) % 256
    path.write_bytes(bytes(raw))


def test_hf_bundle_data_only_weights_only_true_roundtrip(tmp_path: Path):
    bundle_dir = tmp_path / "hf_bundle"
    manifest = create_huggingface_prior_bundle(bundle_dir)

    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["format"] == PRIOR_BUNDLE_FORMAT
    assert manifest["weights_only_safe"] is True
    assert manifest["is_illustrative_prior"] is True

    # Verify per-file metadata and redistribution terms
    for fname, meta in manifest["files"].items():
        assert meta["role"]
        assert isinstance(meta["is_illustrative_prior"], bool)
        assert meta["evidence_basis"]
        assert meta["redistribution_terms"]
        assert meta["size_bytes"] == (bundle_dir / fname).stat().st_size
        assert len(meta["sha256"]) == 64

    for sp in ("human", "mouse", "full"):
        pt_name = f"preassembled_{sp}_prior_graph.pt"
        assert manifest["files"][pt_name]["is_illustrative_prior"] is True
        assert "CC0-1.0" in manifest["files"][pt_name]["redistribution_terms"]

    assert manifest["files"]["rbp_prior_catalog.parquet"]["is_illustrative_prior"] is False
    assert "CC-BY-4.0" in manifest["files"]["rbp_prior_catalog.parquet"]["redistribution_terms"]

    # README card explicitly documents exact payloads, illustrative priors, evidence tiers, and terms
    readme_text = (bundle_dir / "README.md").read_text(encoding="utf-8")
    assert "illustrative prior" in readme_text.lower()
    assert "preassembled_human_prior_graph.pt" in readme_text
    assert "preassembled_mouse_prior_graph.pt" in readme_text
    assert "preassembled_full_prior_graph.pt" in readme_text
    assert "CC0-1.0" in readme_text
    assert "CC-BY-4.0" in readme_text
    assert "curated public registry basis" in readme_text.lower()

    verified = verify_prior_bundle_manifest(bundle_dir, verify_checksums=True)
    assert verified == manifest

    expected_gene_counts = {
        "human": sum(1 for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSG")),
        "mouse": sum(1 for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSMUSG")),
        "full": len(DEFAULT_PRIOR_GENES),
    }
    for sp, expected_genes in expected_gene_counts.items():
        pt_path = bundle_dir / f"preassembled_{sp}_prior_graph.pt"
        raw_payload = torch.load(pt_path, map_location="cpu", weights_only=True)
        assert isinstance(raw_payload, dict)
        assert raw_payload["schema_version"] == SCHEMA_VERSION

        g_loaded = load_preassembled_prior_graph(sp, bundle_dir=bundle_dir)
        rep = validate_cell_regulatory_state(g_loaded, raise_on_error=True)
        assert rep.valid is True
        assert g_loaded["gene"].num_nodes == expected_genes
        assert g_loaded["regulator"].num_nodes == len(RBP_PRIOR_REGISTRY)
        assert getattr(g_loaded, "is_preassembled_prior", False) is True


def test_hf_bundle_rejects_one_byte_corruption_and_unsafe_pickle(tmp_path: Path):
    bundle_dir = tmp_path / "hf_bundle"
    manifest = create_huggingface_prior_bundle(bundle_dir)

    # 1. Corrupt 1 byte of the human .pt graph
    human_pt = bundle_dir / "preassembled_human_prior_graph.pt"
    orig_human_bytes = human_pt.read_bytes()
    _flip_last_byte(human_pt)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_prior_bundle_manifest(bundle_dir, verify_checksums=True)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_preassembled_prior_graph("human", bundle_dir=bundle_dir)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub("human", local_bundle_dir=bundle_dir)

    # 2. Restore .pt, corrupt 1 byte of catalog JSON -> still fails bundle verification
    human_pt.write_bytes(orig_human_bytes)
    cat_json = bundle_dir / "rbp_prior_catalog.json"
    orig_cat_bytes = cat_json.read_bytes()
    _flip_last_byte(cat_json)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub("human", local_bundle_dir=bundle_dir)
    cat_json.write_bytes(orig_cat_bytes)

    # 3. Replace .pt with pickled HeteroData AND update manifest digest -> weights_only=True rejects it
    pickled_graph = build_preassembled_regulatory_prior_graph(seed=7)
    torch.save(pickled_graph, human_pt)
    tampered_manifest = json.loads(json.dumps(manifest))
    tampered_manifest["files"]["preassembled_human_prior_graph.pt"]["size_bytes"] = human_pt.stat().st_size
    tampered_manifest["files"]["preassembled_human_prior_graph.pt"]["sha256"] = hashlib.sha256(
        human_pt.read_bytes()
    ).hexdigest()
    (bundle_dir / "manifest.json").write_text(json.dumps(tampered_manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="weights_only=True"):
        load_preassembled_prior_graph("human", bundle_dir=bundle_dir)
    with pytest.raises(ValueError, match="weights_only=True"):
        load_prior_from_hub("human", local_bundle_dir=bundle_dir)

    # Restore valid human .pt before checking path traversal
    human_pt.write_bytes(orig_human_bytes)

    # 4. Path traversal inside manifest['files'] is rejected
    trav_manifest = json.loads(json.dumps(manifest))
    trav_manifest["files"]["../escape.pt"] = trav_manifest["files"]["preassembled_human_prior_graph.pt"]
    (bundle_dir / "manifest.json").write_text(json.dumps(trav_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="traversal"):
        verify_prior_bundle_manifest(bundle_dir)


def test_hf_bundle_missing_file_raises_without_silent_fallback(tmp_path: Path):
    bundle_dir = tmp_path / "hf_bundle"
    create_huggingface_prior_bundle(bundle_dir)

    # Missing .pt asset must raise loudly instead of falling back to build_preassembled_regulatory_prior_graph
    (bundle_dir / "preassembled_human_prior_graph.pt").unlink()
    with pytest.raises(FileNotFoundError):
        load_preassembled_prior_graph("human", bundle_dir=bundle_dir)

    # Explicit opt-in allows fallback
    g_fallback = load_preassembled_prior_graph("human", bundle_dir=bundle_dir, allow_fallback_build=True)
    assert g_fallback["regulator"].num_nodes == len(RBP_PRIOR_REGISTRY)

    # Missing manifest.json raises loudly
    (bundle_dir / "manifest.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_preassembled_prior_graph("mouse", bundle_dir=bundle_dir)

    # Missing bundle directory raises loudly
    with pytest.raises(FileNotFoundError):
        load_preassembled_prior_graph("human", bundle_dir=tmp_path / "does_not_exist")

    # Unsupported species raises ValueError
    with pytest.raises(ValueError, match="Unsupported species"):
        load_preassembled_prior_graph("zebrafish")


def test_load_prior_from_hub_pinned_revision_offline_and_mock_fetcher(tmp_path: Path):
    cache_root = tmp_path / "hub_cache"
    repo_id = "martings/utrnnet-regulatory-priors"
    revision = "v1.0.0-sha256"

    # 1. Empty / unsafe revisions rejected
    for bad_rev in ("", "   ", "../evil", "/abs/rev"):
        with pytest.raises(ValueError):
            load_prior_from_hub("human", repo_id=repo_id, revision=bad_rev, cache_dir=cache_root, offline=True)

    # 2. Offline cache miss fails loudly (never falls back to generating illustrative graph)
    with pytest.raises(FileNotFoundError):
        load_prior_from_hub("human", repo_id=repo_id, revision=revision, cache_dir=cache_root, offline=True)

    # 3. Mock fetcher populates pinned cache directory
    fetcher_calls: list[tuple[str, str, Path]] = []

    def mock_fetcher(*, repo_id: str, revision: str, local_dir: Path, **_kwargs) -> Path:
        fetcher_calls.append((repo_id, revision, local_dir))
        create_huggingface_prior_bundle(local_dir, bundle_name=f"{repo_id}@{revision}")
        return local_dir

    g_hub = load_prior_from_hub(
        "full",
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_root,
        offline=False,
        fetcher=mock_fetcher,
    )
    assert len(fetcher_calls) == 1
    assert fetcher_calls[0][0] == repo_id
    assert fetcher_calls[0][1] == revision
    assert g_hub["gene"].num_nodes == len(DEFAULT_PRIOR_GENES)
    assert validate_cell_regulatory_state(g_hub, raise_on_error=True).valid is True

    # 4. Subsequent offline=True call resolves strictly from verified cache (no fetcher needed)
    g_offline = load_prior_from_hub(
        "mouse",
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_root,
        offline=True,
    )
    assert g_offline["gene"].num_nodes == 1

    # 5. Uncached revision fails in offline=True mode
    with pytest.raises(FileNotFoundError):
        load_prior_from_hub(
            "mouse",
            repo_id=repo_id,
            revision="v9.9.9",
            cache_dir=cache_root,
            offline=True,
        )

    # 6. Corrupting 1 byte in cached asset fails offline=True mode strictly
    cached_bundle_dir = fetcher_calls[0][2]
    _flip_last_byte(cached_bundle_dir / "preassembled_mouse_prior_graph.pt")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub(
            "mouse",
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_root,
            offline=True,
        )

    # 7. Direct bundle directory passed as cache_dir in offline=True mode
    direct_cache = tmp_path / "direct_bundle_cache"
    create_huggingface_prior_bundle(direct_cache)
    g_direct = load_prior_from_hub(
        "human",
        repo_id=repo_id,
        revision="a1b2c3d4",
        cache_dir=direct_cache,
        offline=True,
    )
    assert g_direct["gene"].num_nodes > 0


def _populate_hf_hub_cache_layout(
    cache_root: Path,
    repo_id: str,
    commit_sha: str,
    *,
    staging_dir: Path,
    ref_name: str | None = "main",
) -> tuple[Path, Path, Path]:
    """Populate a realistic huggingface_hub cache layout with snapshots/<sha>/ symlinking to ../../blobs/."""
    create_huggingface_prior_bundle(staging_dir, bundle_name=f"{repo_id}@{commit_sha}")
    repo_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
    blobs_dir = repo_cache / "blobs"
    snap_dir = repo_cache / "snapshots" / commit_sha
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(staging_dir.iterdir()):
        if not src.is_file():
            continue
        blob_id = hashlib.sha256(src.read_bytes()).hexdigest()
        blob_path = blobs_dir / blob_id
        blob_path.write_bytes(src.read_bytes())
        link_path = snap_dir / src.name
        link_path.symlink_to(Path("..") / ".." / "blobs" / blob_id)

    if ref_name is not None:
        refs_dir = repo_cache / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / ref_name).write_text(f"{commit_sha}\n", encoding="utf-8")

    return repo_cache, blobs_dir, snap_dir


def test_load_prior_from_hub_real_hf_cache_symlinks_online_to_offline(tmp_path: Path):
    cache_root = tmp_path / "hf_hub_cache"
    staging_dir = tmp_path / "staging"
    repo_id = "martings/utrnnet-regulatory-priors"
    commit_sha = "0123456789abcdef0123456789abcdef01234567"

    class _MockHFHub:
        def __init__(self, *, write_ref: bool = True) -> None:
            self.calls = 0
            self.write_ref = write_ref

        def snapshot_download(
            self,
            *,
            repo_id: str,
            revision: str,
            cache_dir: str,
            local_files_only: bool = False,
        ) -> str:
            assert local_files_only is False
            self.calls += 1
            _, _, snap_dir = _populate_hf_hub_cache_layout(
                Path(cache_dir),
                repo_id,
                commit_sha,
                staging_dir=staging_dir,
                ref_name=revision if (self.write_ref and revision != commit_sha) else None,
            )
            return str(snap_dir)

    # 1. Cold online load using real HF cache symlink layout (snapshots/<sha>/ -> ../../blobs/<blob>)
    mock_hub = _MockHFHub(write_ref=False)
    g_online = load_prior_from_hub(
        "human",
        repo_id=repo_id,
        revision="main",
        cache_dir=cache_root,
        offline=False,
        fetcher=mock_hub,
    )
    assert mock_hub.calls == 1
    assert g_online["gene"].num_nodes > 0
    assert validate_cell_regulatory_state(g_online, raise_on_error=True).valid is True

    repo_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
    snap_dir = repo_cache / "snapshots" / commit_sha
    blobs_dir = repo_cache / "blobs"
    assert (snap_dir / "preassembled_human_prior_graph.pt").is_symlink()
    assert (repo_cache / "refs" / "main").read_text(encoding="utf-8").strip() == commit_sha

    # 2. Subsequent offline=True replay works both via branch ref and via immutable commit SHA
    g_offline_ref = load_prior_from_hub(
        "mouse",
        repo_id=repo_id,
        revision="main",
        cache_dir=cache_root,
        offline=True,
    )
    assert g_offline_ref["gene"].num_nodes == 1

    g_offline_sha = load_prior_from_hub(
        "full",
        repo_id=repo_id,
        revision=commit_sha,
        cache_dir=cache_root,
        offline=True,
    )
    assert g_offline_sha["gene"].num_nodes == len(DEFAULT_PRIOR_GENES)

    # 3. Direct online call with no fetcher reuses verified HF cache cleanly
    g_cached_online = load_prior_from_hub(
        "human",
        repo_id=repo_id,
        revision="main",
        cache_dir=cache_root,
        offline=False,
    )
    assert g_cached_online["gene"].num_nodes == g_online["gene"].num_nodes

    # 4. Symlink escaping outside <repo_cache>/blobs/ is STILL rejected (direct & via blobs hop & manifest)
    outside_file = tmp_path / "outside_secret.pt"
    human_link = snap_dir / "preassembled_human_prior_graph.pt"
    orig_human_target = human_link.resolve()
    outside_file.write_bytes(orig_human_target.read_bytes())

    human_link.unlink()
    human_link.symlink_to(outside_file)
    with pytest.raises(ValueError, match="escapes bundle root"):
        load_prior_from_hub("human", repo_id=repo_id, revision="main", cache_dir=cache_root, offline=True)

    # Double-hop symlink: snapshot -> ../../blobs/<evil_link> -> outside_file
    evil_blob = blobs_dir / "evil_blob_symlink"
    evil_blob.symlink_to(outside_file)
    human_link.unlink()
    human_link.symlink_to(Path("..") / ".." / "blobs" / "evil_blob_symlink")
    with pytest.raises(ValueError, match="escapes bundle root"):
        verify_prior_bundle_manifest(snap_dir, verify_checksums=True)
    evil_blob.unlink()

    # Restore valid human symlink
    human_link.unlink()
    human_link.symlink_to(Path("..") / ".." / "blobs" / orig_human_target.name)

    # Symlinked manifest.json escaping outside blobs/ is rejected
    manifest_link = snap_dir / "manifest.json"
    orig_manifest_target = manifest_link.resolve()
    outside_manifest = tmp_path / "outside_manifest.json"
    outside_manifest.write_bytes(orig_manifest_target.read_bytes())
    manifest_link.unlink()
    manifest_link.symlink_to(outside_manifest)
    with pytest.raises(ValueError, match="escapes bundle root"):
        verify_prior_bundle_manifest(snap_dir, verify_checksums=True)
    manifest_link.unlink()
    manifest_link.symlink_to(Path("..") / ".." / "blobs" / orig_manifest_target.name)

    # Non-HF flat directory symlinking to a sibling blobs/ directory is STILL rejected
    flat_dir = tmp_path / "flat_bundle"
    create_huggingface_prior_bundle(flat_dir)
    sibling_blobs = tmp_path / "blobs"
    sibling_blobs.mkdir()
    flat_human = flat_dir / "preassembled_human_prior_graph.pt"
    moved_blob = sibling_blobs / "human.pt"
    moved_blob.write_bytes(flat_human.read_bytes())
    flat_human.unlink()
    flat_human.symlink_to(moved_blob)
    with pytest.raises(ValueError, match="escapes bundle root"):
        verify_prior_bundle_manifest(flat_dir, verify_checksums=True)

    # 5. Corrupting 1 byte inside blobs/ fails BOTH offline and online paths
    _flip_last_byte(orig_human_target)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub("human", repo_id=repo_id, revision="main", cache_dir=cache_root, offline=True)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub("human", repo_id=repo_id, revision=commit_sha, cache_dir=cache_root, offline=True)

    class _CorruptHub:
        def snapshot_download(self, *, repo_id: str, revision: str, cache_dir: str, local_files_only: bool = False):
            return str(snap_dir)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub(
            "human",
            repo_id=repo_id,
            revision="main",
            cache_dir=cache_root,
            offline=False,
            fetcher=_CorruptHub(),
        )

    # 6. Corrupting 1 byte of rbp_prior_catalog.json blob also fails offline replay
    cat_blob = (snap_dir / "rbp_prior_catalog.json").resolve()
    _flip_last_byte(cat_blob)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_prior_from_hub("mouse", repo_id=repo_id, revision="main", cache_dir=cache_root, offline=True)
