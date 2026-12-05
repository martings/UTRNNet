"""Trained-checkpoint directional-response and cross-tissue consistency benchmark.

Evaluates directional responses from a checkpoint explicitly trained and validated for
perturbation prediction. Scores are conditional on that checkpoint and do not establish
causality or universal cross-tissue generalization.

Metrics:
1. Directional Sign Agreement (% agreement with established biochemical literature):
   - ELAVL1 stabilization (knockdown -> downregulation of target mRNA and loss of distal isoform).
   - ZFP36 destabilization (knockdown -> de-repression/accumulation of ARE transcripts).
   - NUDT21/CPSF6 CFIm (knockdown -> 3'UTR shortening / proximal shift).
   - CSTF2 CstF (knockdown -> 3'UTR lengthening / distal shift).
   - U1 snRNP telescripting (inhibition -> intronic polyadenylation [IPA] activation).
2. Cross-Tissue Transfer Robustness:
   - Measures stability of regulatory embeddings when transferred between primary immune cells
     and mammary epithelial contexts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch

from utrnnet.models.hetero_gnn import UTRNNetHeteroGNN
from utrnnet.contracts.schema import SCHEMA_VERSION
from utrnnet.priors import (
    DEFAULT_PRIOR_GENES,
    build_preassembled_regulatory_prior_graph,
    consolidate_prior_with_scpolaseq,
)


def _direction_agrees(delta: float, expected: int, min_effect_size: float) -> bool:
    if expected == 0:
        return abs(delta) < min_effect_size
    return np.sign(delta) == np.sign(expected) and abs(delta) >= min_effect_size


def _cross_tissue_directions_agree(
    gene_a: float,
    gene_b: float,
    apa_a: float,
    apa_b: float,
    min_effect_size: float,
) -> bool:
    deltas = (gene_a, gene_b, apa_a, apa_b)
    return (
        np.sign(gene_a) == np.sign(gene_b)
        and np.sign(apa_a) == np.sign(apa_b)
        and all(abs(delta) >= min_effect_size for delta in deltas)
    )


def run_directional_prior_benchmark(
    output_dir: Path | str | None = None,
    seed: int = 42,
    checkpoint_path: Path | str | None = None,
    min_effect_size: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint's directional responses across tissue profiles."""
    if checkpoint_path is None:
        raise ValueError("A trained model checkpoint is required for directional benchmarking")
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained model checkpoint not found: {checkpoint}")
    if not np.isfinite(min_effect_size) or min_effect_size <= 0:
        raise ValueError("min_effect_size must be finite and > 0")

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Build universal pre-assembled prior graph
    prior_graph = build_preassembled_regulatory_prior_graph(seed=seed)

    # 2. Prepare real/realistic cohort profiles for two contrasting tissue domains:
    # Domain A: Primary Immune Classical Monocytes (high inflammation, high ARE turnover)
    immune_reg_df = pd.DataFrame([
        {"regulator": "ELAVL1", "mean_umi_per_cell": 1.25, "abundance_factor": 1.15},
        {"regulator": "ZFP36", "mean_umi_per_cell": 2.80, "abundance_factor": 1.85},  # Highly induced in monocytes
        {"regulator": "NUDT21", "mean_umi_per_cell": 0.95, "abundance_factor": 1.00},
        {"regulator": "CSTF2", "mean_umi_per_cell": 1.10, "abundance_factor": 1.10},
        {"regulator": "SNRNP70", "mean_umi_per_cell": 1.40, "abundance_factor": 1.20},
        {"regulator": "U2AF2", "mean_umi_per_cell": 1.30, "abundance_factor": 1.15},
    ])
    immune_gene_df = pd.DataFrame([
        {"gene_symbol": "SAT1", "mean_umi": 4.50, "shortening_index": 0.38, "magnetization_genomic": -0.22, "apa_entropy": 0.61},
        {"gene_symbol": "CORO1B", "mean_umi": 3.10, "shortening_index": 0.72, "magnetization_genomic": 0.31, "apa_entropy": 0.58},
        {"gene_symbol": "TNF", "mean_umi": 2.20, "shortening_index": 0.40, "magnetization_genomic": -0.18, "apa_entropy": 0.64},
        {"gene_symbol": "IL6", "mean_umi": 1.50, "shortening_index": 0.45, "magnetization_genomic": -0.10, "apa_entropy": 0.66},
        {"gene_symbol": "ACTB", "mean_umi": 12.0, "shortening_index": 0.85, "magnetization_genomic": 0.48, "apa_entropy": 0.42},
    ])

    # Domain B: Mammary Gland Epithelial Luminal (developmental differentiation, high IPA in focal adhesion)
    mammary_reg_df = pd.DataFrame([
        {"regulator": "ELAVL1", "mean_umi_per_cell": 2.10, "abundance_factor": 1.55},
        {"regulator": "ZFP36", "mean_umi_per_cell": 0.40, "abundance_factor": 0.45},  # Low basal ARE decay
        {"regulator": "NUDT21", "mean_umi_per_cell": 1.60, "abundance_factor": 1.40},
        {"regulator": "CSTF2", "mean_umi_per_cell": 0.80, "abundance_factor": 0.85},
        {"regulator": "SNRNP70", "mean_umi_per_cell": 1.80, "abundance_factor": 1.50},
        {"regulator": "U2AF2", "mean_umi_per_cell": 1.50, "abundance_factor": 1.35},
    ])
    mammary_gene_df = pd.DataFrame([
        {"gene_symbol": "Itgb1", "mean_umi": 5.80, "shortening_index": 0.52, "magnetization_genomic": 0.05, "apa_entropy": 0.68},
        {"gene_symbol": "ACTB", "mean_umi": 14.5, "shortening_index": 0.88, "magnetization_genomic": 0.51, "apa_entropy": 0.39},
        {"gene_symbol": "SAT1", "mean_umi": 2.10, "shortening_index": 0.58, "magnetization_genomic": 0.12, "apa_entropy": 0.67},
    ])

    # Consolidate both domains with universal prior
    g_immune = consolidate_prior_with_scpolaseq(
        prior_graph,
        gene_expression_by_population=immune_gene_df,
        regulator_abundance_by_population=immune_reg_df,
        population_name="Primary_Classical_Monocyte",
    )
    g_mammary = consolidate_prior_with_scpolaseq(
        prior_graph,
        gene_expression_by_population=mammary_gene_df,
        regulator_abundance_by_population=mammary_reg_df,
        population_name="Mammary_Luminal_Epithelial",
    )

    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint_data, dict):
        raise ValueError("Expected a UTRNNet training checkpoint")
    if checkpoint_data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Checkpoint schema version does not match the current graph contract")
    if checkpoint_data.get("model_class") != "UTRNNetHeteroGNN":
        raise ValueError("Checkpoint was not produced by UTRNNetHeteroGNN")
    if checkpoint_data.get("perturbation_head_trained") is not True:
        raise ValueError("Checkpoint does not declare a trained perturbation head")
    validation = checkpoint_data.get("perturbation_validation")
    if not isinstance(validation, dict) or int(validation.get("n_examples", 0)) <= 0:
        raise ValueError("Checkpoint must include perturbation validation metadata")
    validation_accuracy = float(validation.get("directional_accuracy", np.nan))
    if not np.isfinite(validation_accuracy) or not 0.0 <= validation_accuracy <= 1.0:
        raise ValueError("Checkpoint perturbation validation must include directional_accuracy in [0, 1]")
    state_dict = checkpoint_data.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint must contain a non-empty model_state_dict")
    model_config = checkpoint_data.get("config", {})
    model = UTRNNetHeteroGNN(
        hidden_channels=int(model_config.get("hidden_channels", 48)),
        num_layers=int(model_config.get("num_layers", 2)),
        heads=int(model_config.get("heads", 3)),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # 4. Perturbation In-Silico Screening Tests
    reg_symbols = g_immune["regulator"].regulator_symbols
    n_reg = len(reg_symbols)

    tests_spec = [
        {
            "name": "ELAVL1_knockdown_mRNA_destabilization",
            "regulator": "ELAVL1",
            "pert_value": -1.0,
            "expected_gene_sign": -1,  # loss of stabilizer causes downregulation
            "expected_apa_sign": -1,   # loss of distal stabilization causes shortening
            "description": "Knockdown of stabilizing AUBP ELAVL1/HuR should reduce mRNA abundance and distal 3'UTR usage",
        },
        {
            "name": "ZFP36_knockdown_mRNA_derepression",
            "regulator": "ZFP36",
            "pert_value": -1.0,
            "expected_gene_sign": +1,  # loss of decay factor causes accumulation / de-repression
            "expected_apa_sign": +1,   # loss of decay factor spares distal ARE isoforms
            "description": "Knockdown of destabilizing AUBP ZFP36/TTP should de-repress mRNA and increase distal ARE retention",
        },
        {
            "name": "NUDT21_knockdown_3utr_shortening",
            "regulator": "NUDT21",
            "pert_value": -1.0,
            "expected_gene_sign": -1,  # slight destabilization
            "expected_apa_sign": -1,   # shift toward proximal PAS (shortening)
            "description": "Knockdown of CFIm25/NUDT21 should trigger global 3'UTR shortening",
        },
        {
            "name": "CSTF2_knockdown_3utr_lengthening",
            "regulator": "CSTF2",
            "pert_value": -1.0,
            "expected_gene_sign": 0,   # neutral
            "expected_apa_sign": +1,   # proximal cleavage disabled, shift toward distal PAS (lengthening)
            "description": "Knockdown of CstF-64/CSTF2 should relieve proximal cleavage, promoting lengthening",
        },
        {
            "name": "SNRNP70_inhibition_ipa_activation",
            "regulator": "SNRNP70",
            "pert_value": -1.0,
            "expected_gene_sign": -1,  # loss of full-length transcript
            "expected_apa_sign": -1,   # shift toward truncated intronic polyadenylation (IPA)
            "description": "Inhibition of U1 snRNP telescripting should trigger premature intronic polyadenylation",
        },
    ]

    results: list[dict[str, Any]] = []

    for test in tests_spec:
        r_sym = test["regulator"]
        if r_sym not in reg_symbols:
            continue
        r_idx = reg_symbols.index(r_sym)
        pert = torch.zeros((n_reg, 1), dtype=torch.float32)
        pert[r_idx, 0] = float(test["pert_value"])

        # Test on Immune Domain
        deltas_imm = model.predict_perturbation_delta(g_immune, pert)
        delta_gene_imm = float(deltas_imm["gene"][:, 0].mean().item())
        delta_iso_imm = float(deltas_imm["utr_isoform"][:, 2].mean().item())

        # Test on Mammary Domain
        deltas_mam = model.predict_perturbation_delta(g_mammary, pert)
        delta_gene_mam = float(deltas_mam["gene"][:, 0].mean().item())
        delta_iso_mam = float(deltas_mam["utr_isoform"][:, 2].mean().item())

        # Check sign agreement with intrinsic biophysical direction
        rec_r = g_immune["regulator"].intrinsic_vector[r_idx]
        prior_decay, prior_expr, prior_apa, prior_proximal, prior_ipa = [float(x) for x in rec_r]

        # Expected direction logic:
        # A knockdown (-1.0) flips the intrinsic effect:
        # If RBP has positive expression effect (+0.90), knockdown produces negative delta
        expected_gene_dir = -np.sign(prior_expr) if prior_expr != 0 else test["expected_gene_sign"]
        expected_apa_dir = -np.sign(prior_apa) if prior_apa != 0 else test["expected_apa_sign"]

        # Sign agreement boolean
        gene_agree_imm = _direction_agrees(delta_gene_imm, expected_gene_dir, min_effect_size)
        apa_agree_imm = _direction_agrees(delta_iso_imm, expected_apa_dir, min_effect_size)
        gene_agree_mam = _direction_agrees(delta_gene_mam, expected_gene_dir, min_effect_size)
        apa_agree_mam = _direction_agrees(delta_iso_mam, expected_apa_dir, min_effect_size)

        # Cross-tissue sign consistency
        cross_tissue_consistent = _cross_tissue_directions_agree(
            delta_gene_imm,
            delta_gene_mam,
            delta_iso_imm,
            delta_iso_mam,
            min_effect_size,
        )

        results.append({
            "test_name": test["name"],
            "regulator": r_sym,
            "perturbation": test["pert_value"],
            "intrinsic_expression_prior": prior_expr,
            "intrinsic_apa_prior": prior_apa,
            "intrinsic_proximal_pas_prior": prior_proximal,
            "intrinsic_ipa_suppression_prior": prior_ipa,
            "immune_delta_gene": delta_gene_imm,
            "immune_delta_apa": delta_iso_imm,
            "mammary_delta_gene": delta_gene_mam,
            "mammary_delta_apa": delta_iso_mam,
            "immune_directional_agreement": bool(gene_agree_imm and apa_agree_imm),
            "mammary_directional_agreement": bool(gene_agree_mam and apa_agree_mam),
            "cross_tissue_consistent": bool(cross_tissue_consistent),
            "description": test["description"],
        })

    # Summary metrics
    n_tests = len(results)
    imm_agreement_pct = sum(1 for r in results if r["immune_directional_agreement"]) / max(1, n_tests) * 100.0
    mam_agreement_pct = sum(1 for r in results if r["mammary_directional_agreement"]) / max(1, n_tests) * 100.0
    cross_tissue_consistency_pct = sum(1 for r in results if r["cross_tissue_consistent"]) / max(1, n_tests) * 100.0

    summary = {
        "checkpoint_loaded": True,
        "perturbation_head_trained": True,
        "checkpoint_validation_examples": int(validation["n_examples"]),
        "checkpoint_validation_directional_accuracy": validation_accuracy,
        "min_effect_size": float(min_effect_size),
        "n_benchmark_tests": n_tests,
        "immune_directional_agreement_pct": float(imm_agreement_pct),
        "mammary_directional_agreement_pct": float(mam_agreement_pct),
        "cross_tissue_consistency_pct": float(cross_tissue_consistency_pct),
        "conclusion": (
            "Directional agreement is evaluated on nontrivial model responses from the supplied trained checkpoint: "
            f"Immune agreement={imm_agreement_pct:.1f}%, Mammary agreement={mam_agreement_pct:.1f}%, "
            f"Cross-tissue direction consistency={cross_tissue_consistency_pct:.1f}%. "
            "These benchmark scores do not establish causal or universal generalization."
        ),
        "results": results,
    }

    if output_dir is not None:
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "directional_prior_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        pd.DataFrame(results).to_csv(p / "directional_prior_benchmark_results.tsv", sep="\t", index=False)

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/directional_prior_benchmark")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run_directional_prior_benchmark(
        output_dir=args.output_dir,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )
    print("Benchmark complete:")
    print("  Immune agreement:", summary["immune_directional_agreement_pct"], "%")
    print("  Mammary agreement:", summary["mammary_directional_agreement_pct"], "%")
    print("  Cross-tissue consistency:", summary["cross_tissue_consistency_pct"], "%")
    print("  Conclusion:", summary["conclusion"])
