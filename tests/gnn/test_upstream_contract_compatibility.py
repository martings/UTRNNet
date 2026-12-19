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

from utrnnet.cli import main as utrnnet_cli_main
from utrnnet.contracts import (
    CORE_BUNDLE_FILES,
    SCHEMA_VERSION,
    UPSTREAM_SCHEMA_VERSION,
    validate_utrnet_graphml,
    validate_utrnet_upstream_directory,
    verify_upstream_to_cell_state_compatibility,
)
from utrnnet.data import load_gene_cohort_graphs
from utrnnet.graphs import from_utrnet_directory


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


def test_utrnet_graph_v0_1_rejects_unlisted_optional_files_and_false_metadata(tmp_path: Path):
    from urllib.parse import quote

    cfg = load_config(make_fixture(tmp_path))
    gene_dir = build_gene_graphs(cfg)["directory"]
    bundle_dir = gene_dir / "utrnet-graph-v0.1"
    manifest = _export_utrnet_graph_bundle(gene_dir, bundle_dir)

    # OS junk and __pycache__ must not break exact inventory checks
    (bundle_dir / ".DS_Store").write_bytes(b"\x00\x01")
    pycache_dir = bundle_dir / "__pycache__"
    pycache_dir.mkdir()
    (pycache_dir / "ignored.pyc").write_bytes(b"\x00")
    assert validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True).valid is True

    # 1. Removing optional pas_sites.csv from manifest['files'] while it remains on disk must FAIL
    assert (bundle_dir / "pas_sites.csv").is_file()
    missing_opt = json.loads(json.dumps(manifest))
    missing_opt["files"].pop("pas_sites.csv")
    (bundle_dir / "graph_contract.json").write_text(json.dumps(missing_opt), encoding="utf-8")

    rep_opt = validate_utrnet_upstream_directory(bundle_dir, raise_on_error=False, require_manifest=True)
    assert rep_opt.valid is False
    assert rep_opt.bundle_integrity == "invalid"
    assert any("pas_sites.csv" in err and "missing from manifest" in err for err in rep_opt.errors)
    # Still fails even when checksum hashing is disabled
    with pytest.raises(ValueError, match="pas_sites.csv"):
        validate_utrnet_upstream_directory(
            bundle_dir,
            raise_on_error=True,
            require_manifest=True,
            verify_checksums=False,
        )
    with pytest.raises(ValueError, match="pas_sites.csv"):
        from_utrnet_directory(bundle_dir)

    # Restore manifest, then add unlisted graphs/* and provenance.json on disk -> rejected
    (bundle_dir / "graph_contract.json").write_text(json.dumps(manifest), encoding="utf-8")
    extra_graph = bundle_dir / "graphs" / "unlisted.cyjs"
    extra_graph.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="graphs/unlisted.cyjs"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)
    extra_graph.unlink()

    extra_prov = bundle_dir / "provenance.json"
    extra_prov.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance.json"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)
    extra_prov.unlink()

    # 2. Canonical <type>:<percent-encoded-id> entity lists and full relationship_counts pass when exact
    profiles = pd.read_csv(bundle_dir / "apa_profiles.csv")
    isoforms = pd.read_csv(bundle_dir / "utr_isoforms.csv")
    reg_sites = pd.read_csv(bundle_dir / "regulatory_sites.csv")
    abundance = pd.read_csv(bundle_dir / "regulator_abundance.csv")
    scores = pd.read_csv(bundle_dir / "interaction_scores.csv")
    cpa_edges_path = bundle_dir / "cpa_regulatory_edges.csv"
    cpa_edges = pd.read_csv(cpa_edges_path) if cpa_edges_path.is_file() else pd.DataFrame()

    exact_manifest = json.loads(json.dumps(manifest))
    exact_manifest["entities"] = {
        "population": [f"population:{quote(str(x), safe='')}" for x in sorted(profiles["celltype_corrected"].unique())],
        "gene": [f"gene:{quote(str(x), safe='')}" for x in sorted(profiles["gene_id"].unique())],
        "pas": [f"pas:{quote(str(x), safe='')}" for x in sorted(profiles["site_id"].unique())],
        "utr_isoform": [f"utr_isoform:{quote(str(x), safe='')}" for x in sorted(isoforms["isoform_id"].unique())],
        "regulatory_region": [
            f"region:{quote(str(x), safe='')}" for x in sorted(scores["regulatory_site_id"].unique())
        ],
        "regulator": [f"regulator:{quote(str(x), safe='')}" for x in sorted(scores["regulator"].unique())],
    }
    exact_manifest["relationship_counts"] = {
        "gene_has_pas": int(profiles[["gene_id", "site_id"]].drop_duplicates().shape[0]),
        "pas_defines_isoform": int(isoforms[["site_id", "isoform_id"]].drop_duplicates().shape[0]),
        "isoform_contains_site": int(scores[["isoform_id", "regulatory_site_id"]].drop_duplicates().shape[0]),
        "region_candidate_binding": int(scores[["regulatory_site_id", "regulator"]].drop_duplicates().shape[0]),
        "population_expresses_gene": int(profiles[["celltype_corrected", "gene_id"]].drop_duplicates().shape[0]),
        "population_expresses_regulator": int(abundance[["population", "regulator"]].drop_duplicates().shape[0]),
        "population_uses_pas": int(profiles[["celltype_corrected", "site_id"]].drop_duplicates().shape[0]),
        "cpa_modulates_apa": int(len(cpa_edges)),
        "candidate_binding": int(len(scores)),
        "uses_isoform": int(len(profiles)),
    }
    (bundle_dir / "graph_contract.json").write_text(json.dumps(exact_manifest), encoding="utf-8")
    assert validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True).valid is True
    assert validate_utrnet_upstream_directory(
        bundle_dir, raise_on_error=True, require_manifest=True, verify_checksums=False
    ).valid is True

    # 3. Inflated relationship_counts fail
    bad_rel = json.loads(json.dumps(exact_manifest))
    bad_rel["relationship_counts"]["region_candidate_binding"] += 5
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_rel), encoding="utf-8")
    with pytest.raises(ValueError, match="region_candidate_binding"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)

    bad_rel_legacy = json.loads(json.dumps(manifest))
    bad_rel_legacy["relationship_counts"]["gene_has_PAS"] = 999
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_rel_legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="gene_has_PAS"):
        from_utrnet_directory(bundle_dir)

    # 4. Inflated integer entity count and mismatched canonical ID list fail
    bad_ent_int = json.loads(json.dumps(manifest))
    bad_ent_int["entities"]["pas"] += 1
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_ent_int), encoding="utf-8")
    with pytest.raises(ValueError, match="entities\\['pas'\\]"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)

    bad_ent_list = json.loads(json.dumps(exact_manifest))
    bad_ent_list["entities"]["population"].append("population:FAKE_POP")
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_ent_list), encoding="utf-8")
    with pytest.raises(ValueError, match="entities\\['population'\\]"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)

    bad_ent_dup = json.loads(json.dumps(exact_manifest))
    bad_ent_dup["entities"]["pas"] = [bad_ent_dup["entities"]["pas"][0], bad_ent_dup["entities"]["pas"][0]]
    (bundle_dir / "graph_contract.json").write_text(json.dumps(bad_ent_dup), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate canonical entity IDs"):
        validate_utrnet_upstream_directory(bundle_dir, raise_on_error=True, require_manifest=True)


def test_public_loaders_verify_manifest_before_reads_and_preserve_legacy_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cohort_dir = tmp_path / "cohort"
    cfg = load_config(make_fixture(tmp_path / "fixture"))
    gene_dir = build_gene_graphs(cfg)["directory"]
    target_gene = cohort_dir / gene_dir.name
    shutil.copytree(gene_dir, target_gene)
    bundle_dir = target_gene / "utrnet-graph-v0.1"
    _export_utrnet_graph_bundle(target_gene, bundle_dir)

    # 1. Valid parent dir loads strictly from verified bundle even when parent CSV is corrupt/drifted
    parent_profiles = target_gene / "apa_profiles.csv"
    parent_orig = parent_profiles.read_bytes()
    parent_profiles.write_bytes(b"corrupted,not,valid\n")
    g_verified = from_utrnet_directory(target_gene)
    assert Path(g_verified.source_directory) == bundle_dir
    assert g_verified["pas"].x.shape[0] == 2
    parent_profiles.write_bytes(parent_orig)

    # 2. Corrupting listed registry file rejects through from_utrnet_directory, cohort loader, and CLI convert
    #    BEFORE reading any CSV file.
    registry_path = bundle_dir / "apa_metric_registry.json"
    _flip_single_byte(registry_path)

    real_read_csv = pd.read_csv
    csv_reads: list[str] = []

    def _spy_read_csv(filepath_or_buffer, *args, **kwargs):
        csv_reads.append(str(filepath_or_buffer))
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", _spy_read_csv)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        from_utrnet_directory(bundle_dir)
    assert csv_reads == []

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        from_utrnet_directory(target_gene)
    assert csv_reads == []

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        load_gene_cohort_graphs(cohort_dir)
    assert csv_reads == []

    out_pt = tmp_path / "should_not_exist.pt"
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        utrnnet_cli_main(["convert", str(bundle_dir), "-o", str(out_pt)])
    assert not out_pt.exists()
    assert csv_reads == []

    monkeypatch.setattr(pd, "read_csv", real_read_csv)

    # 3. Pure bundle-only gene subdir (no parent CSVs) is still discovered by load_gene_cohort_graphs
    pure_cohort = tmp_path / "pure_cohort"
    pure_bundle_dir = pure_cohort / "ENSG_PURE" / "utrnet-graph-v0.1"
    _export_utrnet_graph_bundle(target_gene, pure_bundle_dir)
    pure_graphs = load_gene_cohort_graphs(pure_cohort, require_manifest=True)
    assert len(pure_graphs) == 1
    assert Path(pure_graphs[0].source_directory) == pure_bundle_dir

    # 4. Legacy CSV-only directory (no graph_contract.json) still loads when require_manifest=False,
    #    and fails loudly when require_manifest=True (adapter, cohort loader, and CLI).
    legacy_cohort = tmp_path / "legacy_cohort"
    legacy_gene = legacy_cohort / gene_dir.name
    shutil.copytree(gene_dir, legacy_gene)
    assert not (legacy_gene / "graph_contract.json").exists()
    assert not (legacy_gene / "utrnet-graph-v0.1").exists()

    g_legacy = from_utrnet_directory(legacy_gene)
    assert g_legacy["pas"].x.shape[0] == 2
    assert len(load_gene_cohort_graphs(legacy_cohort)) == 1
    legacy_out_pt = tmp_path / "legacy_out.pt"
    assert utrnnet_cli_main(["convert", str(legacy_gene), "-o", str(legacy_out_pt)]) == 0
    assert legacy_out_pt.is_file()

    with pytest.raises(ValueError, match="graph_contract.json"):
        from_utrnet_directory(legacy_gene, require_manifest=True)
    with pytest.raises(ValueError, match="graph_contract.json"):
        load_gene_cohort_graphs(legacy_cohort, require_manifest=True)
    strict_out_pt = tmp_path / "strict_should_not_exist.pt"
    with pytest.raises(ValueError, match="graph_contract.json"):
        utrnnet_cli_main(["convert", str(legacy_gene), "-o", str(strict_out_pt), "--require-manifest"])
    assert not strict_out_pt.exists()
