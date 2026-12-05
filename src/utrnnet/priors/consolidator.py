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
from typing import Any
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


def consolidate_prior_with_scpolaseq(
    prior_graph: HeteroData,
    *,
    gene_expression_by_population: pd.DataFrame | None = None,
    regulator_abundance_by_population: pd.DataFrame | None = None,
    pas_quantification_by_population: pd.DataFrame | None = None,
    population_metadata: pd.DataFrame | None = None,
    population_name: str = "cohort_population",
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

    # 2. Update Regulators with observed cell-type abundances
    if regulator_abundance_by_population is not None and len(regulator_abundance_by_population) > 0:
        reg_df = regulator_abundance_by_population.copy()
        if "regulator" in reg_df.columns:
            reg_map = {}
            for _, r in reg_df.iterrows():
                sym = str(r["regulator"]).strip().upper()
                umi = r.get("mean_umi_per_cell", r.get("mean_umi"))
                ab_fact = r.get("abundance_factor")
                if pd.notna(umi) or pd.notna(ab_fact):
                    reg_map[sym] = (
                        float(umi) if pd.notna(umi) else None,
                        float(ab_fact) if pd.notna(ab_fact) else None,
                    )

            reg_symbols = getattr(g["regulator"], "regulator_symbols", [])
            for i, sym in enumerate(reg_symbols):
                sym_u = sym.strip().upper()
                if sym_u in reg_map:
                    umi, ab_fact = reg_map[sym_u]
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

    # 3. Update Genes with observed cell-type expression and APA metrics
    if gene_expression_by_population is not None and len(gene_expression_by_population) > 0:
        gene_df = gene_expression_by_population.copy()
        if "gene_symbol" in gene_df.columns:
            gene_map = {}
            for _, r in gene_df.iterrows():
                sym = str(r["gene_symbol"]).strip()
                gene_map[sym] = r

            gene_symbols = getattr(g["gene"], "gene_symbols", [])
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
                match = pas_df[
                    (pas_df["gene_symbol"].astype(str) == parts[1])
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
