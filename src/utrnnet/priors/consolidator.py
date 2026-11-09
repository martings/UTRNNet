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
    n_cells = 1000.0
    mean_si = 0.50
    mean_mag = 0.00
    mean_ent = 0.69
    if population_metadata is not None and len(population_metadata) > 0:
        row = population_metadata.iloc[0]
        n_cells = float(row.get("n_cells", 1000.0))
        mean_si = float(row.get("mean_shortening_index", 0.50))
        mean_mag = float(row.get("mean_magnetization_genomic", 0.00))
        mean_ent = float(row.get("mean_apa_entropy", 0.69))

    g["population"].x[0, 0] = float(np.log1p(max(0.0, n_cells)))
    g["population"].x[0, 1] = 1.0 if n_cells >= 20.0 else 0.0
    g["population"].x[0, 2] = float(mean_si)
    g["population"].x[0, 3] = float(mean_mag)
    g["population"].x[0, 4] = float(mean_ent)
    g["population"].x_missing_mask[:] = False
    g["population"].node_ids = [f"population:{population_name}"]

    # 2. Update Regulators with observed cell-type abundances
    if regulator_abundance_by_population is not None and len(regulator_abundance_by_population) > 0:
        reg_df = regulator_abundance_by_population.copy()
        if "regulator" in reg_df.columns:
            reg_map = {}
            for _, r in reg_df.iterrows():
                sym = str(r["regulator"]).strip().upper()
                umi = float(r.get("mean_umi_per_cell", r.get("mean_umi", 0.0)))
                ab_fact = float(r.get("abundance_factor", min(2.0, max(0.05, umi / 0.5 if umi > 0 else 0.1))))
                reg_map[sym] = (umi, ab_fact)

            reg_symbols = getattr(g["regulator"], "regulator_symbols", [])
            for i, sym in enumerate(reg_symbols):
                sym_u = sym.strip().upper()
                if sym_u in reg_map:
                    umi, ab_fact = reg_map[sym_u]
                    g["regulator"].x[i, 0] = float(np.log1p(max(0.0, umi)))
                    g["regulator"].x_missing_mask[i, 0] = False  # marked observed
                    g["regulator"].x[i, 1] = float(ab_fact)
                    g["regulator"].x_missing_mask[i, 1] = False

    # 3. Update Genes with observed cell-type expression and APA metrics
    if gene_expression_by_population is not None and len(gene_expression_by_population) > 0:
        gene_df = gene_expression_by_population.copy()
        if "gene_symbol" in gene_df.columns:
            gene_map = {}
            for _, r in gene_df.iterrows():
                sym = str(r["gene_symbol"]).strip()
                umi = float(r.get("mean_umi", r.get("mean_gene_umi", 1.0)))
                si = float(r.get("shortening_index", 0.50))
                mag = float(r.get("magnetization_genomic", 0.00))
                ent = float(r.get("apa_entropy", 0.69))
                gene_map[sym] = (umi, si, mag, ent)

            gene_symbols = getattr(g["gene"], "gene_symbols", [])
            for g_idx, sym in enumerate(gene_symbols):
                if sym in gene_map:
                    umi, si, mag, ent = gene_map[sym]
                    g["gene"].x[g_idx, 0] = float(np.log1p(max(0.0, umi)))
                    g["gene"].x_missing_mask[g_idx, 0] = False
                    g["gene"].x[g_idx, 3] = float(si)
                    g["gene"].x_missing_mask[g_idx, 3] = False
                    g["gene"].x[g_idx, 4] = float(mag)
                    g["gene"].x_missing_mask[g_idx, 4] = False
                    g["gene"].x[g_idx, 5] = float(ent)
                    g["gene"].x_missing_mask[g_idx, 5] = False

    # 4. Update PAS sites with empirical cleavage usage (PDUI / proportion)
    if pas_quantification_by_population is not None and len(pas_quantification_by_population) > 0:
        pas_df = pas_quantification_by_population.copy()
        # Index by pas_id or gene_symbol + region_type
        pas_node_ids = getattr(g["pas"], "node_ids", [])
        for p_idx, pid in enumerate(pas_node_ids):
            # Parse pid: e.g. "pas:SAT1:exonic_proximal"
            parts = pid.split(":")
            if len(parts) >= 3:
                gsym, stype = parts[1], parts[2]
                match = pas_df[(pas_df.get("gene_symbol", "") == gsym) & (pas_df.get("site_type", "") == stype)]
                if len(match) > 0:
                    row = match.iloc[0]
                    prop = float(row.get("pas_proportion", row.get("usage", 0.5)))
                    umi = float(row.get("pas_umi", 10.0))
                    g["pas"].x[p_idx, 2] = float(prop)
                    g["pas"].x[p_idx, 3] = float(np.log1p(max(0.0, umi)))
                    g["pas"].x_missing_mask[p_idx, 3] = False

    # Re-validate schema compliance
    rep = validate_cell_regulatory_state(g)
    if not rep.valid:
        raise ValueError(f"Consolidated graph failed validation: {rep.errors}")

    return g
