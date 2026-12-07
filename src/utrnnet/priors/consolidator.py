"""Consolidation Engine: merges universal pre-assembled RBP/Splicing priors with quantitative scPolASeq data.

Bridges the general biochemical rules (intrinsic vectors, empirical capture sites, IPA telescripting)
with cohort- and cell-type-specific quantitative observations (PAS proportions, Shortening Index,
Genomic Magnetization, single-cell UMI counts).

Epistemic separation:
- Prior graph provides: biophysical intrinsic vectors, target availability, capture evidence tiers.
- scPolASeq provides: observed cell-type abundances, quantitative cleavage fractions, condition contrast shifts.
- UTRNNet GNN learns: the cell-type specific regulatory state consolidation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    EVIDENCE_TIER_TO_ID,
    NODE_FEATURE_SCHEMAS,
    SCHEMA_VERSION,
    validate_cell_regulatory_state,
)
from utrnnet.priors.orthologs import (
    resolve_regulator_symbol,
    to_human_symbol,
    to_mouse_symbol,
)


def consolidate_prior_with_scpolaseq(
    prior_graph: HeteroData,
    *,
    gene_expression_by_population: pd.DataFrame | None = None,
    regulator_abundance_by_population: pd.DataFrame | None = None,
    cpa_expression_by_population: pd.DataFrame | None = None,
    pas_quantification_by_population: pd.DataFrame | None = None,
    population_metadata: pd.DataFrame | None = None,
    population_name: str = "cohort_population",
    add_missing_genes: bool = False,
) -> HeteroData:
    """Consolidate a pre-assembled regulatory prior graph with quantitative scPolASeq cohort data.

    Args:
        prior_graph: Pre-assembled `HeteroData` from `build_preassembled_regulatory_prior_graph`.
        gene_expression_by_population: DataFrame with columns `['gene_symbol', 'mean_umi']` (and optional `['shortening_index', 'magnetization_genomic', 'apa_entropy']`).
        regulator_abundance_by_population: DataFrame with columns `['regulator', 'mean_umi_per_cell']` (optional `['abundance_factor']`).
        pas_quantification_by_population: DataFrame with columns `['pas_id', 'pas_proportion', 'pas_umi']` or `['gene_symbol', 'region_type', 'pas_proportion']`.
        population_metadata: Optional DataFrame with `['population', 'n_cells', 'mean_shortening_index', 'mean_magnetization_genomic']`.
        population_name: Label for the active biological population.

    Returns:
        A consolidated `HeteroData` graph where observed quantitative features are filled in
        and missing masks are cleared, preserving biophysical intrinsic vectors and capture edges.
    """
    g = prior_graph.clone()
    g.is_consolidated = True
    g.consolidated_population = population_name

    # 1. Update Population node
    if population_metadata is not None and len(population_metadata) > 0:
        row = population_metadata.iloc[0]
        population_fields = (
            ("n_cells", 0, lambda value: float(np.log1p(max(0.0, value)))),
            ("mean_shortening_index", 2, float),
            ("mean_magnetization_genomic", 3, float),
            ("mean_apa_entropy", 4, float),
        )
        for field, column, transform in population_fields:
            if field in row.index and pd.notna(row[field]):
                value = float(row[field])
                g["population"].x[0, column] = transform(value)
                g["population"].x_missing_mask[0, column] = False
        if "n_cells" in row.index and pd.notna(row["n_cells"]):
            n_cells = float(row["n_cells"])
            g["population"].x[0, 1] = 1.0 if n_cells >= 20.0 else 0.0
            g["population"].x_missing_mask[0, 1] = False
    g["population"].node_ids = [f"population:{population_name}"]

    # 2. Update Regulators with observed cell-type abundances (ortholog-aware)
    if regulator_abundance_by_population is not None and len(regulator_abundance_by_population) > 0:
        reg_df = regulator_abundance_by_population.copy()
        reg_col = next(
            (c for c in ("regulator", "gene_symbol", "symbol") if c in reg_df.columns),
            None,
        )
        if reg_col is not None:
            reg_symbols = list(getattr(g["regulator"], "regulator_symbols", []))
            reg_map: dict[str, tuple[float | None, float | None]] = {}
            for _, r in reg_df.iterrows():
                raw_sym = str(r[reg_col]).strip()
                resolved = resolve_regulator_symbol(raw_sym, target_set=reg_symbols)
                if resolved is None:
                    continue
                umi = r.get("mean_umi_per_cell", r.get("mean_umi"))
                ab_fact = r.get("abundance_factor")
                if pd.notna(umi) or pd.notna(ab_fact):
                    reg_map[resolved] = (
                        float(umi) if pd.notna(umi) else None,
                        float(ab_fact) if pd.notna(ab_fact) else None,
                    )

            for i, sym in enumerate(reg_symbols):
                if sym in reg_map:
                    umi, ab_fact = reg_map[sym]
                    if umi is not None:
                        g["regulator"].x[i, 0] = float(np.log1p(max(0.0, umi)))
                        g["regulator"].x_missing_mask[i, 0] = False
                    if ab_fact is not None:
                        g["regulator"].x[i, 1] = ab_fact
                        g["regulator"].x_missing_mask[i, 1] = False
                    if umi is not None:
                        _update_population_observation_edges(
                            g, "regulator", i, float(np.log1p(max(0.0, umi)))
                        )

    # 2b. Update CPA factors with observed cell-type expression (ortholog-aware)
    if (
        cpa_expression_by_population is not None
        and len(cpa_expression_by_population) > 0
        and "cpa_factor" in g.node_types
        and g["cpa_factor"].x.shape[0] > 0
    ):
        cpa_df = cpa_expression_by_population.copy()
        cpa_col = next(
            (c for c in ("cpa_factor", "factor", "regulator", "gene_symbol", "symbol") if c in cpa_df.columns),
            None,
        )
        if cpa_col is not None:
            cpa_symbols = list(getattr(g["cpa_factor"], "cpa_symbols", []))
            cpa_map: dict[str, tuple[float | None, float | None]] = {}
            for _, r in cpa_df.iterrows():
                raw_sym = str(r[cpa_col]).strip()
                resolved = resolve_regulator_symbol(raw_sym, target_set=cpa_symbols)
                if resolved is None:
                    continue
                expr_val = r.get("mean_expr", r.get("mean_umi_per_cell", r.get("mean_umi")))
                pct_val = r.get("pct_expressing")
                if pd.notna(expr_val) or pd.notna(pct_val):
                    cpa_map[resolved] = (
                        float(expr_val) if pd.notna(expr_val) else None,
                        float(pct_val) if pd.notna(pct_val) else None,
                    )

            for c_idx, sym in enumerate(cpa_symbols):
                if sym in cpa_map:
                    expr_val, pct_val = cpa_map[sym]
                    if expr_val is not None:
                        g["cpa_factor"].x[c_idx, 0] = float(np.log1p(max(0.0, expr_val)))
                        g["cpa_factor"].x_missing_mask[c_idx, 0] = False
                    if pct_val is not None:
                        g["cpa_factor"].x[c_idx, 1] = pct_val
                        g["cpa_factor"].x_missing_mask[c_idx, 1] = False

    # 3. Update Genes with observed cell-type expression and APA metrics (ortholog-aware)
    if gene_expression_by_population is not None and len(gene_expression_by_population) > 0:
        gene_df = gene_expression_by_population.copy()
        if "gene_symbol" in gene_df.columns:
            gene_symbols = list(getattr(g["gene"], "gene_symbols", []))
            gene_map: dict[str, pd.Series] = {}
            unmatched_rows: list[tuple[str, pd.Series]] = []
            for _, r in gene_df.iterrows():
                sym = str(r["gene_symbol"]).strip()
                resolved_gene = _resolve_gene_symbol(sym, gene_symbols)
                if resolved_gene is not None:
                    gene_map[resolved_gene] = r
                else:
                    unmatched_rows.append((sym, r))

            if add_missing_genes and unmatched_rows:
                for sym, r in unmatched_rows:
                    existing = _resolve_gene_symbol(sym, gene_symbols)
                    if existing is not None:
                        gene_map[existing] = r
                        continue
                    _append_gene_node(g, sym)
                    gene_symbols.append(sym)
                    gene_map[sym] = r

            for g_idx, sym in enumerate(gene_symbols):
                if sym in gene_map:
                    row = gene_map[sym]
                    for columns, column in (
                        (("mean_umi", "mean_gene_umi"), 0),
                        (("shortening_index",), 3),
                        (("magnetization_genomic",), 4),
                        (("apa_entropy",), 5),
                    ):
                        field = next((name for name in columns if name in row.index), None)
                        if field is None or pd.isna(row[field]):
                            continue
                        value = float(row[field])
                        if column == 0:
                            value = float(np.log1p(max(0.0, value)))
                        g["gene"].x[g_idx, column] = value
                        g["gene"].x_missing_mask[g_idx, column] = False
                        if column == 0:
                            _update_population_observation_edges(g, "gene", g_idx, value)

    # 4. Update PAS sites with empirical cleavage usage (PDUI / proportion)
    if pas_quantification_by_population is not None and len(pas_quantification_by_population) > 0:
        pas_df = pas_quantification_by_population.copy()
        # Match stable PAS IDs first, then use an available gene/site key.
        pas_node_ids = getattr(g["pas"], "node_ids", [])
        for p_idx, pid in enumerate(pas_node_ids):
            match = pas_df.iloc[0:0]
            if "pas_id" in pas_df.columns:
                match = pas_df[pas_df["pas_id"].astype(str) == str(pid)]
            if match.empty:
                parts = pid.split(":")
                if len(parts) < 3 or "gene_symbol" not in pas_df.columns:
                    continue
                site_column = next(
                    (name for name in ("site_type", "region_type") if name in pas_df.columns),
                    None,
                )
                if site_column is None:
                    continue
                gene_candidates = {parts[1]}
                for fn in (to_human_symbol, to_mouse_symbol):
                    alt = fn(parts[1])
                    if alt is not None:
                        gene_candidates.add(alt)
                match = pas_df[
                    (pas_df["gene_symbol"].astype(str).isin(gene_candidates))
                    & (pas_df[site_column].astype(str) == parts[2])
                ]
            if match.empty:
                continue
            row = match.iloc[0]
            prop_value = row.get("pas_proportion", row.get("usage"))
            umi_value = row.get("pas_umi")
            prop = float(prop_value) if pd.notna(prop_value) else None
            umi = float(umi_value) if pd.notna(umi_value) else None
            if prop is not None:
                g["pas"].x[p_idx, 2] = prop
                g["pas"].x_missing_mask[p_idx, 2] = False
            if umi is not None:
                g["pas"].x[p_idx, 3] = float(np.log1p(max(0.0, umi)))
                g["pas"].x_missing_mask[p_idx, 3] = False

            parts = pid.split(":")
            iso_id = f"isoform:{parts[1]}:{parts[2]}" if len(parts) >= 3 else None
            iso_ids = getattr(g["utr_isoform"], "node_ids", [])
            if iso_id in iso_ids:
                iso_idx = iso_ids.index(iso_id)
                if prop is not None:
                    g["utr_isoform"].x[iso_idx, 2] = prop
                    g["utr_isoform"].x_missing_mask[iso_idx, 2] = False
                if prop is not None or umi is not None:
                    _update_isoform_usage_edges(g, iso_idx, prop, umi)

    # Re-validate schema compliance
    rep = validate_cell_regulatory_state(g)
    if not rep.valid:
        raise ValueError(f"Consolidated graph failed validation: {rep.errors}")

    return g


def consolidate_prior_multi_population(
    prior_graph: HeteroData,
    *,
    populations: Sequence[str] | None = None,
    gene_expression_by_population: pd.DataFrame | None = None,
    regulator_abundance_by_population: pd.DataFrame | None = None,
    cpa_expression_by_population: pd.DataFrame | None = None,
    pas_quantification_by_population: pd.DataFrame | None = None,
    population_metadata: pd.DataFrame | None = None,
    population_column: str = "population",
    add_missing_genes: bool = False,
) -> list[HeteroData]:
    """Consolidate a pre-assembled prior graph across multiple populations/clusters.

    Returns one validated `HeteroData` per population, preserving per-population
    observation edges, APA metrics, and regulator/CPA expression.
    """
    pop_names: list[str] = []
    if populations is not None:
        pop_names = [str(p) for p in populations]
    else:
        for df in (
            population_metadata,
            gene_expression_by_population,
            regulator_abundance_by_population,
            cpa_expression_by_population,
            pas_quantification_by_population,
        ):
            if df is not None and len(df) > 0 and population_column in df.columns:
                for val in df[population_column].astype(str).tolist():
                    if val not in pop_names:
                        pop_names.append(val)
    if not pop_names:
        pop_names = ["cohort_population"]

    def _slice_pop(df: pd.DataFrame | None, pop: str) -> pd.DataFrame | None:
        if df is None or len(df) == 0:
            return None
        if population_column not in df.columns:
            return df
        sub = df[df[population_column].astype(str) == pop]
        return sub if len(sub) > 0 else None

    consolidated: list[HeteroData] = []
    for pop in pop_names:
        consolidated.append(
            consolidate_prior_with_scpolaseq(
                prior_graph,
                gene_expression_by_population=_slice_pop(gene_expression_by_population, pop),
                regulator_abundance_by_population=_slice_pop(regulator_abundance_by_population, pop),
                cpa_expression_by_population=_slice_pop(cpa_expression_by_population, pop),
                pas_quantification_by_population=_slice_pop(pas_quantification_by_population, pop),
                population_metadata=_slice_pop(population_metadata, pop),
                population_name=pop,
                add_missing_genes=add_missing_genes,
            )
        )
    return consolidated


def _resolve_gene_symbol(identifier: str, existing_symbols: Sequence[str]) -> str | None:
    """Resolve `identifier` to an existing gene symbol in `existing_symbols` using orthologs."""
    token = str(identifier).strip()
    if token in existing_symbols:
        return token
    for fn in (to_human_symbol, to_mouse_symbol):
        cand = fn(token)
        if cand is not None and cand in existing_symbols:
            return cand
    target_h = to_human_symbol(token)
    if target_h is not None:
        for existing in existing_symbols:
            if to_human_symbol(existing) == target_h:
                return existing
    return None


def _append_edge_row(
    store: Any,
    src: int,
    dst: int,
    attr: list[float],
    missing: list[bool],
    tier_name: str,
) -> None:
    new_edge = torch.tensor([[src], [dst]], dtype=torch.long)
    new_attr = torch.tensor([attr], dtype=torch.float32)
    new_miss = torch.tensor([missing], dtype=torch.bool)
    tier_id = EVIDENCE_TIER_TO_ID[tier_name]
    new_tier = torch.tensor([tier_id], dtype=torch.long)
    was_empty = store.edge_index.numel() == 0

    if was_empty:
        store.edge_index = new_edge
        store.edge_attr = new_attr
        store.edge_attr_missing_mask = new_miss
        store.evidence_tier_id = new_tier
    else:
        store.edge_index = torch.cat([store.edge_index, new_edge], dim=1)
        store.edge_attr = torch.cat([store.edge_attr, new_attr], dim=0)
        store.edge_attr_missing_mask = torch.cat([store.edge_attr_missing_mask, new_miss], dim=0)
        store.evidence_tier_id = torch.cat([store.evidence_tier_id, new_tier], dim=0)

    if hasattr(store, "is_candidate_only"):
        is_cand = getattr(store, "edge_category", None) == "inferred_candidate"
        new_cand = torch.tensor([is_cand], dtype=torch.bool, device=store.edge_index.device)
        if was_empty or store.is_candidate_only.numel() == 0:
            store.is_candidate_only = new_cand
        else:
            store.is_candidate_only = torch.cat([store.is_candidate_only, new_cand], dim=0)

    labels = getattr(store, "evidence_tier_labels", None)
    if labels is not None:
        labels.append(tier_name)


def _append_gene_node(graph: HeteroData, gene_symbol: str) -> int:
    """Append a new gene node and default population/CPA edges to `graph`."""
    gene_store = graph["gene"]
    new_idx = int(gene_store.x.shape[0])
    new_x = torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype=torch.float32)
    new_miss = torch.ones((1, 6), dtype=torch.bool)
    gene_store.x = torch.cat([gene_store.x, new_x], dim=0) if gene_store.x.numel() > 0 else new_x
    gene_store.x_missing_mask = (
        torch.cat([gene_store.x_missing_mask, new_miss], dim=0)
        if gene_store.x_missing_mask.numel() > 0
        else new_miss
    )
    gene_store.node_ids = list(getattr(gene_store, "node_ids", [])) + [f"gene:{gene_symbol}"]
    gene_store.gene_symbols = list(getattr(gene_store, "gene_symbols", [])) + [gene_symbol]

    if ("population", "expresses_gene", "gene") in graph.edge_types:
        _append_edge_row(
            graph[("population", "expresses_gene", "gene")],
            0,
            new_idx,
            [1.0, 0.0, 0.10, 1.0],
            [True, True, False, False],
            "prior_only",
        )
    if ("gene", "rev_expresses_gene", "population") in graph.edge_types:
        _append_edge_row(
            graph[("gene", "rev_expresses_gene", "population")],
            new_idx,
            0,
            [1.0, 0.0, 0.10, 1.0],
            [True, True, False, False],
            "prior_only",
        )

    if "cpa_factor" in graph.node_types and graph["cpa_factor"].x.shape[0] > 0:
        n_cpa = int(graph["cpa_factor"].x.shape[0])
        for c_idx in range(n_cpa):
            if ("cpa_factor", "modulates_apa", "gene") in graph.edge_types:
                _append_edge_row(
                    graph[("cpa_factor", "modulates_apa", "gene")],
                    c_idx,
                    new_idx,
                    [1.0, 1.0, 0.85, 0.5, 1.0],
                    [False, False, False, False, False],
                    "curated_literature_and_correlation",
                )
            if ("gene", "rev_modulates_apa", "cpa_factor") in graph.edge_types:
                _append_edge_row(
                    graph[("gene", "rev_modulates_apa", "cpa_factor")],
                    new_idx,
                    c_idx,
                    [1.0, 1.0, 0.85, 0.5, 1.0],
                    [False, False, False, False, False],
                    "curated_literature_and_correlation",
                )
    return new_idx


def _update_population_observation_edges(
    graph: HeteroData,
    node_type: str,
    node_index: int,
    log1p_umi: float,
) -> None:
    edge_types = {
        "gene": (
            ("population", "expresses_gene", "gene"),
            ("gene", "rev_expresses_gene", "population"),
        ),
        "regulator": (
            ("population", "expresses_regulator", "regulator"),
            ("regulator", "rev_expresses_regulator", "population"),
        ),
    }[node_type]
    for edge_type in edge_types:
        store = graph[edge_type]
        endpoint = 1 if edge_type[2] == node_type else 0
        rows = (store.edge_index[endpoint] == node_index).nonzero(as_tuple=True)[0]
        if not rows.numel():
            continue
        store.edge_attr[rows, 0] = 1.0
        store.edge_attr[rows, 1] = log1p_umi
        store.edge_attr_missing_mask[rows, 0:2] = False
        store.evidence_tier_id[rows] = EVIDENCE_TIER_TO_ID["Sierra_UMI"]
        labels = getattr(store, "evidence_tier_labels", None)
        if labels is not None:
            for row in rows.tolist():
                labels[row] = "Sierra_UMI"


def _update_isoform_usage_edges(
    graph: HeteroData,
    isoform_index: int,
    proportion: float | None,
    umi: float | None,
) -> None:
    for edge_type in (
        ("population", "uses_isoform", "utr_isoform"),
        ("utr_isoform", "rev_uses_isoform", "population"),
    ):
        store = graph[edge_type]
        endpoint = 1 if edge_type[2] == "utr_isoform" else 0
        rows = (store.edge_index[endpoint] == isoform_index).nonzero(as_tuple=True)[0]
        if not rows.numel():
            continue
        if proportion is not None:
            store.edge_attr[rows, 0] = proportion
            store.edge_attr_missing_mask[rows, 0] = False
        if umi is not None:
            store.edge_attr[rows, 1] = float(np.log1p(max(0.0, umi)))
            store.edge_attr_missing_mask[rows, 1] = False
        store.evidence_tier_id[rows] = EVIDENCE_TIER_TO_ID["Sierra_UMI"]
        labels = getattr(store, "evidence_tier_labels", None)
        if labels is not None:
            for row in rows.tolist():
                labels[row] = "Sierra_UMI"
