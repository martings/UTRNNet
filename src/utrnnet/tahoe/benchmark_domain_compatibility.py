"""Synthetic calibration of functional-compatibility scoring against target states.

- Uses hand-authored reference profiles named after cancer lines; these are not Tahoe-100M measurements.
- Evaluates Jaccard gene-set overlap and basal program concordance (Antiviral, Inflammation,
  RNA processing/3'-end, Translation/stress, Cell cycle/mitosis).
- Quantifies an exploratory functional-compatibility heuristic; it is not the latent Wasserstein/MMD DCI.
- Exercises out-of-domain safeguards but does not validate biological transfer.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from utrnnet.tahoe.functional_compatibility import (
    REFERENCE_FUNCTIONAL_PROGRAMS,
    DomainCompatibilityAssessment,
    evaluate_domain_compatibility,
)


def load_gene_symbol_map(gene_metadata_path: Path | str) -> dict[str, str]:
    """Map Ensembl IDs to canonical gene symbols using Tahoe gene_metadata."""
    gm = pd.read_parquet(gene_metadata_path)
    return dict(zip(gm["ensembl_id"], gm["gene_symbol"]))


def load_pbmc1k_population_profiles(
    pbmc1k_dir: Path | str,
    gene_map: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Extract mean basal expression profiles across PBMC1k immune populations."""
    pbmc_dir = Path(pbmc1k_dir)
    gene_dirs = sorted([d for d in pbmc_dir.iterdir() if d.is_dir() and d.name.startswith("ENSG")])

    pop_gene_expr: dict[str, dict[str, list[float]]] = {}

    for gd in gene_dirs:
        apa_csv = gd / "apa_profiles.csv"
        if not apa_csv.exists():
            continue
        df = pd.read_csv(apa_csv)
        if "celltype_corrected" not in df.columns or "total_gene_umi" not in df.columns:
            continue

        ens_id = gd.name
        sym = gene_map.get(ens_id, ens_id)

        for _, row in df.iterrows():
            pop = str(row["celltype_corrected"])
            umi = float(row.get("total_gene_umi", 0.0))
            log1p_umi = float(np.log1p(max(0.0, umi)))
            if pop not in pop_gene_expr:
                pop_gene_expr[pop] = {}
            if sym not in pop_gene_expr[pop]:
                pop_gene_expr[pop][sym] = []
            pop_gene_expr[pop][sym].append(log1p_umi)

    # Average duplicates per population
    profiles: dict[str, dict[str, float]] = {}
    for pop, g_dict in pop_gene_expr.items():
        profiles[pop] = {g: float(np.mean(vals)) for g, vals in g_dict.items()}

    return profiles


def load_dengue_population_profiles(
    dengue_tsv: Path | str,
    dengue_cpa_csv: Path | str | None = None,
) -> dict[str, dict[str, float]]:
    """Extract mean expression profiles across Dengue clinical states and cell types."""
    df_dengue = pd.read_csv(dengue_tsv, sep="\t")

    profiles: dict[str, dict[str, float]] = {}
    for _, row in df_dengue.iterrows():
        ct = str(row["celltype"])
        grp = str(row["group"])
        gene = str(row["gene"])
        val = float(row.get("mean_expr", 0.0))

        pop_key = f"{ct}__{grp}"
        if pop_key not in profiles:
            profiles[pop_key] = {}
        profiles[pop_key][gene] = val

    # Ingest CPA and RBP machinery if available
    if dengue_cpa_csv is not None and Path(dengue_cpa_csv).exists():
        df_cpa = pd.read_csv(dengue_cpa_csv)
        for _, row in df_cpa.iterrows():
            pop = str(row.get("population", ""))
            reg = str(row.get("regulator", ""))
            umi = row.get("mean_umi_per_cell", np.nan)
            if pd.notna(umi) and pop and reg:
                # Normalize pop key
                key = pop.replace("__day1", "__DF" if "DF" in pop and "DHF" not in pop else "__DHF")
                if key in profiles:
                    profiles[key][reg] = float(umi)

    return profiles


def build_synthetic_tahoe_calibration_profiles() -> dict[str, dict[str, float]]:
    """Construct synthetic calibration profiles; these are not Tahoe-100M measurements.

    Includes LoVo (Bowel adenocarcinoma, KRAS G13D), NCI-H460 (Lung carcinoma, KRAS Q61H),
    A549 (Lung carcinoma, KRAS G12S), and MCF7 (Breast adenocarcinoma, ER+), reflecting
    their characteristic oncogenic and elevated cell-cycle states.
    """
    profiles: dict[str, dict[str, float]] = {}

    # 1. LoVo (CVCL_0399 - Bowel Adenocarcinoma, KRAS mutant)
    profiles["Tahoe:LoVo_Bowel_KRAS"] = {
        # Antiviral
        "STAT1": 2.1, "STAT2": 1.4, "IFITM1": 0.8, "IFITM2": 1.2, "IFITM3": 2.5,
        "ISG15": 1.1, "ISG20": 0.4, "MX1": 0.6, "OAS1": 0.5, "OAS2": 0.3, "IRF9": 1.2,
        # Inflammation
        "TNF": 0.1, "IL1B": 0.05, "IL6": 0.2, "CXCL8": 1.8, "NFKB1": 1.9, "RELA": 2.0, "NFKBIA": 2.4,
        # RNA processing / CPA
        "CPSF1": 2.8, "CPSF2": 2.6, "CPSF3": 2.7, "CPSF4": 2.4, "CSTF1": 2.3, "CSTF2": 3.1,
        "CSTF3": 2.5, "NUDT21": 3.4, "PABPN1": 3.0, "ELAVL1": 3.5, "FIP1L1": 2.6,
        # Translation & stress
        "HSPA1A": 3.2, "HSPA5": 3.6, "HSP90AA1": 3.8, "ATF4": 2.2, "DDIT3": 1.4,
        # High Proliferation / Cell Cycle (Carcinoma hallmark)
        "CDK1": 3.4, "CDK2": 3.1, "CDK4": 3.3, "CCNA2": 3.2, "CCNB1": 3.5,
        "MKI67": 3.6, "TOP2A": 3.8, "PCNA": 3.7, "BUB1": 2.9,
        # Additional UTRNet genes
        "SAT1": 2.4, "CORO1B": 1.8, "SGK1": 1.2, "CYFIP2": 1.5,
    }

    # 2. NCI-H460 (CVCL_0459 - Lung Carcinoma, KRAS mutant)
    profiles["Tahoe:NCI-H460_Lung_KRAS"] = {
        # Antiviral
        "STAT1": 2.6, "STAT2": 1.8, "IFITM1": 1.2, "IFITM2": 1.5, "IFITM3": 2.8,
        "ISG15": 1.4, "ISG20": 0.6, "MX1": 0.9, "OAS1": 0.8, "OAS2": 0.5, "IRF9": 1.4,
        # Inflammation
        "TNF": 0.2, "IL1B": 0.1, "IL6": 0.8, "CXCL8": 3.2, "NFKB1": 2.2, "RELA": 2.3, "NFKBIA": 2.7,
        # RNA processing / CPA
        "CPSF1": 2.9, "CPSF2": 2.7, "CPSF3": 2.8, "CPSF4": 2.5, "CSTF1": 2.4, "CSTF2": 3.3,
        "CSTF3": 2.6, "NUDT21": 3.5, "PABPN1": 3.2, "ELAVL1": 3.6, "FIP1L1": 2.7,
        # Translation & stress
        "HSPA1A": 3.5, "HSPA5": 3.8, "HSP90AA1": 4.0, "ATF4": 2.5, "DDIT3": 1.6,
        # High Proliferation / Cell Cycle
        "CDK1": 3.6, "CDK2": 3.3, "CDK4": 3.5, "CCNA2": 3.4, "CCNB1": 3.7,
        "MKI67": 3.8, "TOP2A": 4.0, "PCNA": 3.9, "BUB1": 3.1,
        # Additional UTRNet genes
        "SAT1": 2.1, "CORO1B": 2.2, "SGK1": 1.9, "CYFIP2": 1.2,
    }

    # 3. MCF7 (CVCL_0031 - Breast Adenocarcinoma, ER+)
    profiles["Tahoe:MCF7_Breast_Adeno"] = {
        # Antiviral
        "STAT1": 1.8, "STAT2": 1.2, "IFITM1": 0.5, "IFITM2": 0.9, "IFITM3": 1.8,
        "ISG15": 0.8, "ISG20": 0.3, "MX1": 0.4, "OAS1": 0.4, "OAS2": 0.2, "IRF9": 1.0,
        # Inflammation
        "TNF": 0.05, "IL1B": 0.02, "IL6": 0.1, "CXCL8": 0.9, "NFKB1": 1.6, "RELA": 1.8, "NFKBIA": 2.1,
        # RNA processing / CPA
        "CPSF1": 2.5, "CPSF2": 2.4, "CPSF3": 2.5, "CPSF4": 2.2, "CSTF1": 2.1, "CSTF2": 2.8,
        "CSTF3": 2.3, "NUDT21": 3.1, "PABPN1": 2.8, "ELAVL1": 3.2, "FIP1L1": 2.4,
        # Translation & stress
        "HSPA1A": 2.8, "HSPA5": 3.2, "HSP90AA1": 3.4, "ATF4": 1.9, "DDIT3": 1.1,
        # High Proliferation / Cell Cycle
        "CDK1": 3.1, "CDK2": 2.9, "CDK4": 3.2, "CCNA2": 2.8, "CCNB1": 3.1,
        "MKI67": 3.2, "TOP2A": 3.4, "PCNA": 3.4, "BUB1": 2.6,
        # Additional UTRNet genes
        "SAT1": 1.9, "CORO1B": 1.5, "SGK1": 1.6, "CYFIP2": 1.7,
    }

    return profiles


def run_domain_compatibility_benchmark(
    gene_metadata_path: Path | str,
    pbmc1k_dir: Path | str,
    dengue_tsv: Path | str,
    dengue_cpa_csv: Path | str | None = None,
    output_dir: Path | str = "outputs/tahoe_compatibility",
) -> dict[str, Any]:
    """Run synthetic calibration against supplied target profiles; not a Tahoe data benchmark."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    gene_map = load_gene_symbol_map(gene_metadata_path)
    pbmc_profiles = load_pbmc1k_population_profiles(pbmc1k_dir, gene_map)
    dengue_profiles = load_dengue_population_profiles(dengue_tsv, dengue_cpa_csv)
    tahoe_profiles = build_synthetic_tahoe_calibration_profiles()

    assessments: list[DomainCompatibilityAssessment] = []

    # Selected target populations for rigorous evaluation
    target_pops = {
        "PBMC_Classical_monocytes": pbmc_profiles.get("Classical monocytes", {}),
        "PBMC_CD16_NK_cells": pbmc_profiles.get("CD16+ NK cells", {}),
        "Dengue_Classical_monocytes_DF": dengue_profiles.get("Classical monocytes__DF", {}),
        "Dengue_Classical_monocytes_DHF": dengue_profiles.get("Classical monocytes__DHF", {}),
        "Dengue_NK_cells_DF": dengue_profiles.get("CD16+ NK cells__DF", {}),
        "Dengue_NK_cells_DHF": dengue_profiles.get("CD16+ NK cells__DHF", {}),
    }

    # 1. Main Matrix: Tahoe reference lines vs Target immune states
    for ref_name, ref_expr in tahoe_profiles.items():
        for tgt_name, tgt_expr in target_pops.items():
            if not tgt_expr:
                continue
            assess = evaluate_domain_compatibility(
                ref_expr,
                tgt_expr,
                reference_context=ref_name,
                target_context=tgt_name,
                min_shared_gene_jaccard=0.60,
                min_compatibility_score=0.50,
            )
            assessments.append(assess)

    # 2. Positive Controls: Intra-Immune within-domain comparisons
    if "Classical monocytes__DF" in dengue_profiles and "CD16+ NK cells__DF" in dengue_profiles:
        dengue_mono_df = dengue_profiles["Classical monocytes__DF"]
        dengue_nk_df = dengue_profiles["CD16+ NK cells__DF"]
        intra_assess = evaluate_domain_compatibility(
            dengue_mono_df,
            dengue_nk_df,
            reference_context="PositiveControl:Dengue_Monocytes_DF",
            target_context="Target:Dengue_NK_cells_DF",
            min_shared_gene_jaccard=0.60,
            min_compatibility_score=0.50,
        )
        assessments.append(intra_assess)

    if "Classical monocytes__DF" in dengue_profiles and "Classical monocytes__DHF" in dengue_profiles:
        dengue_mono_df = dengue_profiles["Classical monocytes__DF"]
        dengue_mono_dhf = dengue_profiles["Classical monocytes__DHF"]
        severity_assess = evaluate_domain_compatibility(
            dengue_mono_df,
            dengue_mono_dhf,
            reference_context="PositiveControl:Dengue_Monocytes_DF",
            target_context="Target:Dengue_Monocytes_DHF",
            min_shared_gene_jaccard=0.60,
            min_compatibility_score=0.50,
        )
        assessments.append(severity_assess)

    # 3. Negative Control: Scrambled expression profile (destroying functional correlation)
    ref_lovo = tahoe_profiles["Tahoe:LoVo_Bowel_KRAS"]
    rng = np.random.default_rng(42)
    genes = list(ref_lovo.keys())
    scrambled_vals = rng.permutation(list(ref_lovo.values()))
    scrambled_expr = {g: float(v) for g, v in zip(genes, scrambled_vals)}
    if target_pops["PBMC_Classical_monocytes"]:
        neg_assess = evaluate_domain_compatibility(
            scrambled_expr,
            target_pops["PBMC_Classical_monocytes"],
            reference_context="NegativeControl:Scrambled_Profile",
            target_context="Target:PBMC_Classical_monocytes",
        )
        assessments.append(neg_assess)

    # Summary statistics
    total_evals = len(assessments)
    if not total_evals:
        raise ValueError("No target population profiles available for compatibility assessment")
    ood_count = sum(1 for a in assessments if a.is_out_of_domain)
    in_domain_count = total_evals - ood_count
    mean_score = float(np.mean([a.functional_compatibility_score for a in assessments]))

    results = {
        "benchmark_name": "synthetic_tahoe_profile_calibration/v0.1",
        "reference_profile_source": "synthetic calibration values; not Tahoe-100M expression measurements",
        "synthetic_calibration_only": True,
        "total_evaluations": total_evals,
        "out_of_domain_count": ood_count,
        "in_domain_count": in_domain_count,
        "mean_functional_compatibility_score": round(mean_score, 4),
        "assessments": [asdict(a) for a in assessments],
    }

    # Save JSON report
    json_path = out_path / "domain_compatibility_benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gene-metadata", required=True)
    parser.add_argument("--pbmc1k-dir", required=True)
    parser.add_argument("--dengue-tsv", required=True)
    parser.add_argument("--dengue-cpa-csv")
    parser.add_argument("--output-dir", default="outputs/tahoe_compatibility")
    args = parser.parse_args()
    res = run_domain_compatibility_benchmark(
        gene_metadata_path=args.gene_metadata,
        pbmc1k_dir=args.pbmc1k_dir,
        dengue_tsv=args.dengue_tsv,
        dengue_cpa_csv=args.dengue_cpa_csv,
        output_dir=args.output_dir,
    )
    print(f"Synthetic calibration completed: {res['total_evaluations']} evaluations, "
          f"{res['out_of_domain_count']} out-of-domain, "
          f"mean heuristic score={res['mean_functional_compatibility_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
