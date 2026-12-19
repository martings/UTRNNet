"""Dataset and cohort loading utilities for UTRNNet."""
from __future__ import annotations

from pathlib import Path
from torch_geometric.data import HeteroData

from utrnnet.graphs.adapter import from_utrnet_directory, merge_hetero_graphs


def _has_manifest(path: Path) -> bool:
    direct = path / "graph_contract.json"
    child = path / "utrnet-graph-v0.1" / "graph_contract.json"
    return direct.exists() or direct.is_symlink() or child.exists() or child.is_symlink()


def _is_gene_candidate_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if _has_manifest(path):
        return True
    return (path / "interaction_scores.csv").exists() and (path / "utr_isoforms.csv").exists()


def load_gene_cohort_graphs(
    cohort_dir: Path | str,
    gene_ids: list[str] | None = None,
    *,
    population: str | None = None,
    merge: bool = False,
    min_pas_sites: int = 2,
    strip_expression_from_candidate_edges: bool = False,
    require_manifest: bool = False,
    verify_checksums: bool = True,
) -> list[HeteroData] | HeteroData:
    """Load a quality-controlled cohort of gene regulatory graphs from a UTRNet output root directory.

    Parameters
    ----------
    cohort_dir : Path | str
        Root output directory containing per-gene subdirectories (e.g. `outputs/pbmc1k/ENSG...`).
    gene_ids : list[str] | None
        Optional explicit list of gene directory names. If `None`, discovers all subdirectories
        containing a `graph_contract.json` manifest (directly or under `utrnet-graph-v0.1/`) or
        legacy `interaction_scores.csv` and `utr_isoforms.csv` tables.
    population : str | None
        Optional population filter (`celltype_corrected`).
    merge : bool
        If True, merges all loaded gene graphs into a single multi-gene `HeteroData` object.
    min_pas_sites : int
        Quality-control filter requiring at least `min_pas_sites` PAS nodes per gene.
    strip_expression_from_candidate_edges : bool
        If True, strips `interaction_score` from candidate edges at load time.
    require_manifest : bool
        If True, requires and verifies `graph_contract.json` for every loaded gene directory.
    verify_checksums : bool
        If True, verifies byte sizes and SHA-256 digests whenever a manifest is validated.
    """
    cohort_dir = Path(cohort_dir)
    if gene_ids is None:
        candidates = sorted(p.name for p in cohort_dir.iterdir() if _is_gene_candidate_dir(p))
    else:
        candidates = list(gene_ids)

    graphs: list[HeteroData] = []
    for gid in candidates:
        gpath = cohort_dir / gid
        if not require_manifest and not _has_manifest(gpath) and not (gpath / "interaction_scores.csv").exists():
            continue
        g = from_utrnet_directory(
            gpath,
            population=population,
            strip_expression_from_candidate_edges=strip_expression_from_candidate_edges,
            require_manifest=require_manifest,
            verify_checksums=verify_checksums,
        )
        if int(g["pas"].x.shape[0]) >= min_pas_sites and int(g["utr_isoform"].x.shape[0]) >= 1:
            graphs.append(g)

    if not graphs:
        raise ValueError(f"No valid QC-passing gene graphs found in {cohort_dir}")

    if merge:
        return merge_hetero_graphs(graphs)
    return graphs
