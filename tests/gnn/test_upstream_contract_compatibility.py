"""Task B tests: Strict compatibility between upstream `utrnet-graph/v0.1` and experimental `cell-regulatory-state/v0.1`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import pandas as pd
import pytest

from examples.make_fixture import make_fixture
from scpolaseq_utrnet.config import load_config
from scpolaseq_utrnet.pipeline import build_gene_graphs

from utrnnet.contracts import (
    CORE_BUNDLE_FILES,
    SCHEMA_VERSION,
    UPSTREAM_SCHEMA_VERSION,
    validate_utrnet_graphml,
    validate_utrnet_upstream_directory,
    verify_upstream_to_cell_state_compatibility,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export_utrnet_graph_bundle(
    source_dir: Path,
    bundle_dir: Path,
    *,
    size_key: str = "bytes",
    include_snapshot: bool = True,
) -> dict:
    """Create a `utrnet-graph-v0.1/` bundle directory matching `scpolaseq_utrnet` export layout."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    copied_rel_paths: list[str] = []

    for csv_path in sorted(source_dir.glob("*.csv")):
        dst = bundle_dir / csv_path.name
        shutil.copy2(csv_path, dst)
        copied_rel_paths.append(csv_path.name)

    graphs_src = source_dir / "graphs"
    if graphs_src.is_dir():
        graphs_dst = bundle_dir / "graphs"
        graphs_dst.mkdir(parents=True, exist_ok=True)
        for gml in sorted(graphs_src.glob("*.graphml")):
            shutil.copy2(gml, graphs_dst / gml.name)
            copied_rel_paths.append(f"graphs/{gml.name}")

    registry_path = bundle_dir / "apa_metric_registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "contract_version": UPSTREAM_SCHEMA_VERSION,
                "metrics": {
                    "shortening_index": {"orientation": "distal_high_proximal_low"},
                    "magnetization_genomic": {"orientation": "symmetric_bipolar"},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    copied_rel_paths.append("apa_metric_registry.json")

    profiles = pd.read_csv(bundle_dir / "apa_profiles.csv")
    isoforms = pd.read_csv(bundle_dir / "utr_isoforms.csv")
    scores = pd.read_csv(bundle_dir / "interaction_scores.csv")

    files_manifest = {
        rel: {
            size_key: (bundle_dir / rel).stat().st_size,
            "sha256": _sha256_file(bundle_dir / rel),
        }
        for rel in sorted(copied_rel_paths)
    }

    manifest = {
        "contract_version": UPSTREAM_SCHEMA_VERSION,
        "evidence_categories": [
            "structural",
            "annotation_derived",
            "experimental_observation",
            "inferred_candidate",
        ],
        "relationship_categories": {
            "gene_has_PAS": "structural",
            "PAS_defines_candidate_isoform": "annotation_derived",
            "contains_site": "structural",
            "uses_isoform": "experimental_observation",
            "expresses_gene": "experimental_observation",
            "expresses_regulator": "experimental_observation",
            "candidate_binding": "inferred_candidate",
            "candidate_regulation": "inferred_candidate",
        },
        "entities": {
            "population": int(profiles["celltype_corrected"].nunique()),
            "gene": 1,
            "pas": int(profiles["site_id"].nunique()),
            "utr_isoform": int(isoforms["isoform_id"].nunique()),
            "regulatory_region": int(scores["regulatory_site_id"].nunique()),
            "regulator": int(scores["regulator"].nunique()),
        },
        "relationship_counts": {
            "gene_has_PAS": int(profiles["site_id"].nunique()),
            "uses_isoform": len(profiles),
            "candidate_binding": len(scores),
        },
        "files": files_manifest,
    }
    if include_snapshot:
        manifest["source_snapshot"] = {
            "source_directory": str(source_dir),
            "files": {
                "apa_profiles.csv": {
                    "bytes": (source_dir / "apa_profiles.csv").stat().st_size,
                    "sha256": _sha256_file(source_dir / "apa_profiles.csv"),
                }
            },
        }

    (bundle_dir / "graph_contract.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _flip_single_byte(path: Path) -> None:
    raw = bytearray(path.read_bytes())
    assert len(raw) > 0
    raw[-1] = (raw[-1] + 1) % 256
    path.write_bytes(bytes(raw))


def test_upstream_utrnet_graph_v0_1_and_cell_state_v0_1_compatibility_on_synthetic(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    built = build_gene_graphs(cfg)
    gene_dir = built["directory"]

    up_rep = validate_utrnet_upstream_directory(gene_dir, raise_on_error=True)
    assert up_rep.valid
    assert up_rep.upstream_schema_version == UPSTREAM_SCHEMA_VERSION
    assert up_rep.bundle_integrity == "not_checked"
    assert up_rep.verified_files == 0
    assert up_rep.manifest_path is None

    gml_files = sorted((gene_dir / "graphs").glob("*.graphml"))
    assert len(gml_files) == 2
    for gml in gml_files:
        gml_rep = validate_utrnet_graphml(gml, raise_on_error=True)
        assert gml_rep.valid

    compat = verify_upstream_to_cell_state_compatibility(gene_dir, raise_on_error=True)
    assert compat.compatible
    assert compat.upstream_schema_version == "utrnet-graph/v0.1"
    assert compat.experimental_schema_version == "cell-regulatory-state/v0.1"
    assert all(compat.entity_conservation_checks.values())


def test_upstream_validator_detects_missing_required_table(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    built = build_gene_graphs(cfg)
    gene_dir = built["directory"]

    (gene_dir / "interaction_scores.csv").unlink()
    with pytest.raises(ValueError, match="interaction_scores.csv"):
        validate_utrnet_upstream_directory(gene_dir, raise_on_error=True)


def test_legacy_directory_fails_when_manifest_required(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    built = build_gene_graphs(cfg)
    gene_dir = built["directory"]

    rep = validate_utrnet_upstream_directory(gene_dir, raise_on_error=False, require_manifest=True)
    assert rep.valid is False
    assert rep.bundle_integrity == "invalid"
    assert rep.manifest_path is None
    with pytest.raises(ValueError, match="graph_contract.json"):
        validate_utrnet_upstream_directory(gene_dir, raise_on_error=True, require_manifest=True)


def test_utrnet_graph_v0_1_bundle_verification_direct_and_parent(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    gene_dir = build_gene_graphs(cfg)["directory"]
    bundle_dir = gene_dir / "utrnet-graph-v0.1"
    manifest = _export_utrnet_graph_bundle(gene_dir, bundle_dir, size_key="size_bytes")

    # 1. Direct bundle_dir validation
    rep_direct = validate_utrnet_upstream_directory(
        bundle_dir,
        raise_on_error=True,
        require_manifest=True,
        verify_checksums=True,
    )
    assert rep_direct.valid is True
    assert rep_direct.bundle_integrity == "valid"
    assert rep_direct.verified_files == len(manifest["files"])
    assert rep_direct.manifest_path == str(bundle_dir / "graph_contract.json")

    # 2. Parent gene_dir auto-detection
    rep_parent = validate_utrnet_upstream_directory(
        gene_dir,
        raise_on_error=True,
        require_manifest=True,
        verify_checksums=True,
    )
    assert rep_parent.valid is True
    assert rep_parent.bundle_integrity == "valid"
    assert rep_parent.verified_files == len(manifest["files"])
    assert rep_parent.manifest_path == str(bundle_dir / "graph_contract.json")

    # 3. Bidirectional compatibility checks (canonical entities, missingness masks, evidence categories)
    for target in (bundle_dir, gene_dir):
        compat = verify_upstream_to_cell_state_compatibility(
            target,
            raise_on_error=True,
            require_manifest=True,
            verify_checksums=True,
        )
        assert compat.compatible is True
        assert compat.upstream_report.bundle_integrity == "valid"
        assert compat.entity_conservation_checks["population_count_matches"] is True
        assert compat.entity_conservation_checks["gene_count_is_one"] is True
        assert compat.entity_conservation_checks["pas_count_matches"] is True
        assert compat.entity_conservation_checks["utr_isoform_count_matches"] is True
        assert compat.entity_conservation_checks["x_missing_mask_preserved"] is True
        assert compat.entity_conservation_checks["edge_attr_missing_mask_preserved"] is True
        assert compat.entity_conservation_checks["evidence_categories_preserved"] is True

    # 4. verify_checksums=False skips hashing while keeping manifest checks active
    rep_no_hash = validate_utrnet_upstream_directory(
        bundle_dir,
        raise_on_error=True,
        require_manifest=True,
        verify_checksums=False,
    )
    assert rep_no_hash.valid is True
    assert rep_no_hash.verified_files == 0
    assert rep_no_hash.bundle_integrity == "not_checked"


def test_utrnet_graph_v0_1_rejects_one_byte_corruption_and_truncation(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    gene_dir = build_gene_graphs(cfg)["directory"]
    bundle_dir = gene_dir / "utrnet-graph-v0.1"
    _export_utrnet_graph_bundle(gene_dir, bundle_dir)

    # Flip 1 byte in a manifest-listed JSON file (same length, altered SHA-256)
    registry_path = bundle_dir / "apa_metric_registry.json"
    orig_bytes = registry_path.read_bytes()
    _flip_single_byte(registry_path)

    rep_corrupt = validate_utrnet_upstream_directory(bundle_dir, raise_on_error=False)
    assert rep_corrupt.valid is False
    assert rep_corrupt.bundle_integrity == "invalid"
    assert any("checksum mismatch" in err.lower() for err in rep_corrupt.errors)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        verify_upstream_to_cell_state_compatibility(bundle_dir, raise_on_error=True)

    # Restore and test 1-byte truncation of a CSV table
    registry_path.write_bytes(orig_bytes)
    csv_path = bundle_dir / "interaction_scores.csv"
    csv_raw = csv_path.read_bytes()
    csv_path.write_bytes(csv_raw[:-1])

    rep_trunc = validate_utrnet_upstream_directory(gene_dir, raise_on_error=False)
    assert rep_trunc.valid is False
    assert rep_trunc.bundle_integrity == "invalid"
    assert any("byte size mismatch" in err.lower() for err in rep_trunc.errors)


def test_utrnet_graph_v0_1_rejects_path_traversal_and_malformed_manifest(tmp_path: Path):
    cfg = load_config(make_fixture(tmp_path))
    gene_dir = build_gene_graphs(cfg)["directory"]
    bundle_dir = gene_dir / "utrnet-graph-v0.1"
    manifest = _export_utrnet_graph_bundle(gene_dir, bundle_dir)

    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("secret", encoding="utf-8")

    # 1. Parent traversal ("..")
    bad_manifest = json.loads(json.dumps(manifest))
    bad_manifest["files"]["../outside.txt"] = {
        "bytes": outside_file.stat().st_size,
        "sha256": _sha256_file(outside_file),
    }
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    rep_trav = validate_utrnet_upstream_directory(bundle_dir, raise_on_error=False)
    assert rep_trav.valid is False
    assert rep_trav.bundle_integrity == "invalid"
    assert any("traversal" in err.lower() for err in rep_trav.errors)

    # 2. Absolute path
    bad_abs = json.loads(json.dumps(manifest))
    bad_abs["files"][str(outside_file)] = {
        "bytes": outside_file.stat().st_size,
        "sha256": _sha256_file(outside_file),
    }
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_abs), encoding="utf-8")
    with pytest.raises(ValueError, match="absolute path|traversal"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True)

    # 3. Missing core file from manifest['files']
    bad_core = json.loads(json.dumps(manifest))
    assert "apa_metric_registry.json" in CORE_BUNDLE_FILES
    bad_core["files"].pop("apa_metric_registry.json")
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_core), encoding="utf-8")
    with pytest.raises(ValueError, match="apa_metric_registry.json"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True)

    # 4. Malformed category/entity metadata & invalid contract_version
    bad_meta = json.loads(json.dumps(manifest))
    bad_meta["contract_version"] = "utrnet-graph/v9.9"
    bad_meta["evidence_categories"] = ["not_a_real_category"]
    bad_meta["relationship_counts"] = {}
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    rep_meta = validate_utrnet_upstream_directory(bundle_dir, raise_on_error=False)
    assert rep_meta.valid is False
    assert rep_meta.bundle_integrity == "invalid"
    assert len(rep_meta.errors) >= 3

    # 5. Symlink escaping bundle_dir is rejected
    symlink_manifest = json.loads(json.dumps(manifest))
    escape_link = bundle_dir / "escape.txt"
    escape_link.symlink_to(outside_file)
    symlink_manifest["files"]["escape.txt"] = {
        "bytes": outside_file.stat().st_size,
        "sha256": _sha256_file(outside_file),
    }
    (bundle_dir / "graph_contract.json").write_text(json.dumps(symlink_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes bundle root"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True)
    escape_link.unlink()

    # 6. Valid bundle with drifted parent file emits warning without invalidating bundle
    (bundle_dir / "graph_contract.json").write_text(json.dumps(manifest), encoding="utf-8")
    _flip_single_byte(gene_dir / "apa_profiles.csv")
    rep_drift = validate_utrnet_upstream_directory(gene_dir, raise_on_error=True, require_manifest=True)
    assert rep_drift.valid is True
    assert rep_drift.bundle_integrity == "valid"
    assert any("source_snapshot" in w for w in rep_drift.warnings)

    # 7. Compatibility check handles missing directory cleanly when raise_on_error=False
    compat_missing = verify_upstream_to_cell_state_compatibility(tmp_path / "missing_dir", raise_on_error=False)
    assert compat_missing.compatible is False
    assert compat_missing.upstream_report.valid is False


def test_external_pbmc1k_provider_compatibility_if_available():
    external_sat1 = Path("/home/megas/agents/scpolaseq_utrnet/outputs/pbmc1k/ENSG00000130066")
    if not external_sat1.exists():
        pytest.skip("External scpolaseq_utrnet PBMC1k output directory not present")

    compat = verify_upstream_to_cell_state_compatibility(external_sat1, raise_on_error=True)
    assert compat.compatible
    assert compat.experimental_report.node_counts["population"] == 16
    assert compat.experimental_report.node_counts["gene"] == 1
    assert compat.experimental_report.node_counts["pas"] == 26
    assert compat.experimental_report.node_counts["utr_isoform"] == 34
