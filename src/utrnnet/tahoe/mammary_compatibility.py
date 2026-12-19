"""Phase 5 Gate 4: Mammary epithelial Tahoe-100M compatibility guard & synthetic calibration audit."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
import torch

from utrnnet.priors.orthologs import CURATED_ORTHOLOG_RECORDS, OrthologBridge
from utrnnet.tahoe.adapter import DATASET_REVISION
from utrnnet.tahoe.functional_compatibility import (
    MAMMARY_EPITHELIAL_PROGRAMS,
    REFERENCE_FUNCTIONAL_PROGRAMS,
    DomainCompatibilityAssessment,
    evaluate_domain_compatibility,
)
from utrnnet.tahoe.models import zero_delta

SYNTHETIC_CALIBRATION_TAG = "[SYNTHETIC_CALIBRATION]"
OBSERVED_TAHOE_TAG = "[OBSERVED_TAHOE_SHARD]"
TAHOE_UNMEASURED_MODALITIES: tuple[str, ...] = ("APA", "IPA")
TAHOE_SUPPORTED_ENDPOINTS: tuple[str, ...] = ("expression", "APA", "IPA")
ABSTENTION_REASON_UNMEASURED_TAHOE = "unmeasured_modality_in_tahoe"

MAMMARY_TAHOE_CALIBRATION_PROGRAMS: dict[str, dict[str, Any]] = {
    **MAMMARY_EPITHELIAL_PROGRAMS,
    "cell_cycle_proliferation": REFERENCE_FUNCTIONAL_PROGRAMS["cell_cycle_proliferation"],
}


@dataclass(frozen=True)
class MammaryTahoeCompatibilityAssessment:
    """Mammary-specific cross-domain compatibility assessment with APA/IPA & synthetic guards."""

    reference_context: str
    target_context: str
    n_shared_genes: int
    shared_gene_jaccard: float
    program_correlations: dict[str, float]
    mean_functional_correlation: float
    cell_cycle_divergence_penalty: float
    functional_compatibility_score: float
    is_out_of_domain: bool
    unmeasured_modalities: tuple[str, ...] = TAHOE_UNMEASURED_MODALITIES
    provenance_tag: str = SYNTHETIC_CALIBRATION_TAG
    is_synthetic_calibration: bool = True
    ortholog_bridge_used: bool = True
    safeguard_warnings: list[str] = field(default_factory=list)

    @property
    def missing_modalities(self) -> tuple[str, ...]:
        """Alias for `unmeasured_modalities`."""
        return self.unmeasured_modalities


@dataclass(frozen=True)
class Gate4MammaryTahoeReport:
    """Gate 4 compatibility audit summary across MCF-7, BT-474, T47D & primary mammary controls."""

    passed: bool
    provenance_tag: str
    synthetic_calibration_only: bool
    unmeasured_modalities: tuple[str, ...]
    breast_cell_lines_evaluated: tuple[str, ...]
    assessments: list[MammaryTahoeCompatibilityAssessment]
    positive_control_assessment: MammaryTahoeCompatibilityAssessment | None = None
    unbridged_control_assessment: MammaryTahoeCompatibilityAssessment | None = None
    tahoe_metadata_summary: dict[str, Any] = field(default_factory=dict)
    epistemic_disclosure: str = (
        f"{SYNTHETIC_CALIBRATION_TAG} Zero real Tahoe-100M expression shards exist locally; "
        "MCF-7, BT-474, and T47D expression vectors are synthetic calibration profiles and "
        "APA/IPA modalities are unmeasured in Tahoe-100M."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "provenance_tag": self.provenance_tag,
            "synthetic_calibration_only": self.synthetic_calibration_only,
            "unmeasured_modalities": list(self.unmeasured_modalities),
            "breast_cell_lines_evaluated": list(self.breast_cell_lines_evaluated),
            "assessments": [asdict(a) for a in self.assessments],
            "positive_control_assessment": asdict(self.positive_control_assessment)
            if self.positive_control_assessment is not None
            else None,
            "unbridged_control_assessment": asdict(self.unbridged_control_assessment)
            if self.unbridged_control_assessment is not None
            else None,
            "tahoe_metadata_summary": self.tahoe_metadata_summary,
            "epistemic_disclosure": self.epistemic_disclosure,
        }


def build_synthetic_tahoe_breast_calibration_profiles() -> dict[str, dict[str, float]]:
    """Construct `[SYNTHETIC_CALIBRATION]` profiles for MCF-7, BT-474, and T47D; not real Tahoe data."""
    return {
        # Luminal A ER+/PR+ breast adenocarcinoma (CVCL_0031)
        "Tahoe:MCF-7": {
            # Basal/Myoepithelial (suppressed in luminal adenocarcinoma)
            "KRT14": 0.15, "KRT5": 0.10, "ACTA2": 0.20, "MYH11": 0.05, "MYL9": 0.30,
            "TAGLN": 0.25, "CNN1": 0.05, "ITGA6": 0.90, "ITGB1": 1.85,
            # Hormone-sensing (strongly active ER+/PR+)
            "ESR1": 3.40, "PGR": 2.65, "PRLR": 1.90, "FOXA1": 3.10, "GATA3": 3.25,
            "AREG": 2.80, "KRT8": 3.55, "CDH1": 2.95,
            # Alveolar lactation (absent in transformed cell line)
            "CSN2": 0.02, "CSN3": 0.01, "LALBA": 0.05, "BTN1A1": 0.02, "MFGE8": 0.70,
            "MUC15": 0.10, "ELF5": 0.20, "STAT5A": 0.85, "STAT5B": 0.95,
            # LIF/STAT3 & stem plasticity
            "RUNX1": 1.40, "LIFR": 0.45, "LIF": 0.20, "STAT3": 1.75, "IL6ST": 1.60,
            "SOCS3": 0.40, "GFRA1": 1.15, "RET": 1.80, "LGR5": 0.15, "SOX9": 0.80, "KIT": 0.15, "PLET1": 0.05,
            # RNA/APA/U1 machinery (elevated in proliferative tumor lines)
            "ELAVL1": 3.20, "ZFP36": 0.45, "NUDT21": 3.10, "CPSF6": 2.85, "CSTF2": 2.90,
            "PABPN1": 2.80, "SNRNP70": 3.05, "SRSF1": 3.15, "SRSF2": 2.95, "CNOT4": 1.65,
            # High oncogenic proliferation (diverges from differentiated mammary states)
            "CDK1": 3.35, "CDK2": 3.05, "CDK4": 3.30, "CCNA2": 2.95, "CCNB1": 3.25,
            "CCND1": 3.60, "MKI67": 3.35, "TOP2A": 3.50, "PCNA": 3.45, "BUB1": 2.75, "AURKA": 3.10,
        },
        # Luminal B ER+/HER2+ breast ductal carcinoma (CVCL_0179)
        "Tahoe:BT-474": {
            "KRT14": 0.10, "KRT5": 0.15, "ACTA2": 0.15, "MYH11": 0.05, "MYL9": 0.25,
            "TAGLN": 0.20, "CNN1": 0.05, "ITGA6": 1.10, "ITGB1": 2.05,
            "ESR1": 2.45, "PGR": 1.40, "PRLR": 1.65, "FOXA1": 2.85, "GATA3": 2.70,
            "AREG": 1.95, "KRT8": 3.40, "CDH1": 3.10,
            "CSN2": 0.01, "CSN3": 0.01, "LALBA": 0.02, "BTN1A1": 0.01, "MFGE8": 0.55,
            "MUC15": 0.15, "ELF5": 0.35, "STAT5A": 0.90, "STAT5B": 1.10,
            "RUNX1": 1.25, "LIFR": 0.35, "LIF": 0.15, "STAT3": 1.95, "IL6ST": 1.35,
            "SOCS3": 0.35, "GFRA1": 0.65, "RET": 1.20, "LGR5": 0.25, "SOX9": 1.10, "KIT": 0.20, "PLET1": 0.05,
            "ELAVL1": 3.35, "ZFP36": 0.35, "NUDT21": 3.25, "CPSF6": 2.95, "CSTF2": 3.10,
            "PABPN1": 2.95, "SNRNP70": 3.20, "SRSF1": 3.30, "SRSF2": 3.05, "CNOT4": 1.75,
            "CDK1": 3.60, "CDK2": 3.25, "CDK4": 3.45, "CCNA2": 3.30, "CCNB1": 3.55,
            "CCND1": 3.40, "MKI67": 3.65, "TOP2A": 3.75, "PCNA": 3.60, "BUB1": 3.05, "AURKA": 3.40,
        },
        # Luminal A ER+/PR+ breast ductal carcinoma (CVCL_0553)
        "Tahoe:T47D": {
            "KRT14": 0.20, "KRT5": 0.15, "ACTA2": 0.20, "MYH11": 0.05, "MYL9": 0.35,
            "TAGLN": 0.30, "CNN1": 0.05, "ITGA6": 0.95, "ITGB1": 1.90,
            "ESR1": 3.10, "PGR": 3.50, "PRLR": 2.40, "FOXA1": 3.05, "GATA3": 3.15,
            "AREG": 2.20, "KRT8": 3.45, "CDH1": 2.85,
            "CSN2": 0.05, "CSN3": 0.02, "LALBA": 0.08, "BTN1A1": 0.05, "MFGE8": 0.80,
            "MUC15": 0.20, "ELF5": 0.30, "STAT5A": 1.15, "STAT5B": 1.05,
            "RUNX1": 1.55, "LIFR": 0.55, "LIF": 0.25, "STAT3": 1.80, "IL6ST": 1.50,
            "SOCS3": 0.45, "GFRA1": 0.95, "RET": 1.40, "LGR5": 0.10, "SOX9": 0.75, "KIT": 0.15, "PLET1": 0.05,
            "ELAVL1": 3.10, "ZFP36": 0.50, "NUDT21": 3.00, "CPSF6": 2.75, "CSTF2": 2.85,
            "PABPN1": 2.75, "SNRNP70": 2.95, "SRSF1": 3.05, "SRSF2": 2.85, "CNOT4": 1.60,
            "CDK1": 3.20, "CDK2": 2.95, "CDK4": 3.15, "CCNA2": 2.85, "CCNB1": 3.10,
            "CCND1": 3.45, "MKI67": 3.15, "TOP2A": 3.30, "PCNA": 3.25, "BUB1": 2.65, "AURKA": 2.95,
        },
    }


def build_synthetic_mammary_epithelial_reference_profiles() -> dict[str, dict[str, float]]:
    """Construct primary mouse mammary epithelial profiles (mm10 symbols) for calibration tests."""
    return {
        "Primary_Mammary:E6_Lactation": {
            "Krt14": 0.40, "Krt5": 0.35, "Acta2": 0.65, "Myh11": 0.20, "Myl9": 0.80,
            "Tagln": 0.50, "Cnn1": 0.15, "Itga6": 0.70, "Itgb1": 2.10,
            "Esr1": 0.35, "Pgr": 0.10, "Prlr": 2.40, "Foxa1": 0.95, "Gata3": 1.60,
            "Areg": 0.40, "Krt8": 2.70, "Cdh1": 2.30,
            "Csn2": 4.95, "Csn3": 4.20, "Lalba": 4.10, "Btn1a1": 3.20, "Mfge8": 3.40,
            "Muc15": 2.60, "Elf5": 2.85, "Stat5a": 2.30, "Stat5b": 1.75,
            "Runx1": 1.65, "Lifr": 0.80, "Lif": 0.05, "Stat3": 1.05, "Il6st": 0.90,
            "Socs3": 0.25, "Gfra1": 0.05, "Ret": 0.05, "Lgr5": 0.05, "Sox9": 0.45, "Kit": 0.30, "Plet1": 0.10,
            "Elavl1": 0.65, "Zfp36": 2.10, "Nudt21": 0.40, "Cpsf6": 0.55, "Cstf2": 0.10,
            "Pabpn1": 0.25, "Snrnp70": 1.05, "Srsf1": 0.85, "Srsf2": 0.70, "Cnot4": 0.65,
            # Quiescent secretory alveolar epithelium (low mitotic cycling)
            "Cdk1": 0.10, "Cdk2": 0.25, "Cdk4": 0.45, "Ccna2": 0.08, "Ccnb1": 0.10,
            "Ccnd1": 0.85, "Mki67": 0.10, "Top2a": 0.10, "Pcna": 0.30, "Bub1": 0.05, "Aurka": 0.05,
        },
        "Primary_Mammary:E7_Post_Involution": {
            "Krt14": 1.65, "Krt5": 1.45, "Acta2": 1.80, "Myh11": 0.95, "Myl9": 2.05,
            "Tagln": 1.55, "Cnn1": 0.85, "Itga6": 1.40, "Itgb1": 1.50,
            "Esr1": 1.35, "Pgr": 0.65, "Prlr": 0.95, "Foxa1": 1.45, "Gata3": 1.85,
            "Areg": 1.15, "Krt8": 2.40, "Cdh1": 2.10,
            "Csn2": 1.05, "Csn3": 0.80, "Lalba": 0.35, "Btn1a1": 0.30, "Mfge8": 1.25,
            "Muc15": 0.40, "Elf5": 0.90, "Stat5a": 0.45, "Stat5b": 1.10,
            "Runx1": 1.40, "Lifr": 0.55, "Lif": 0.35, "Stat3": 1.00, "Il6st": 1.15,
            "Socs3": 0.70, "Gfra1": 0.05, "Ret": 0.10, "Lgr5": 0.20, "Sox9": 0.85, "Kit": 0.55, "Plet1": 0.25,
            "Elavl1": 0.70, "Zfp36": 0.85, "Nudt21": 0.65, "Cpsf6": 0.70, "Cstf2": 0.12,
            "Pabpn1": 0.38, "Snrnp70": 1.20, "Srsf1": 0.95, "Srsf2": 0.85, "Cnot4": 0.75,
            "Cdk1": 0.20, "Cdk2": 0.35, "Cdk4": 0.55, "Ccna2": 0.15, "Ccnb1": 0.18,
            "Ccnd1": 0.90, "Mki67": 0.20, "Top2a": 0.18, "Pcna": 0.45, "Bub1": 0.10, "Aurka": 0.10,
        },
        "Primary_Mammary:E5_Gestation": {
            "Krt14": 0.50, "Krt5": 0.45, "Acta2": 0.70, "Myh11": 0.25, "Myl9": 0.90,
            "Tagln": 0.55, "Cnn1": 0.20, "Itga6": 0.80, "Itgb1": 1.30,
            "Esr1": 0.45, "Pgr": 0.20, "Prlr": 2.00, "Foxa1": 1.05, "Gata3": 1.65,
            "Areg": 0.55, "Krt8": 2.55, "Cdh1": 2.20,
            "Csn2": 4.15, "Csn3": 3.40, "Lalba": 2.50, "Btn1a1": 1.90, "Mfge8": 2.80,
            "Muc15": 1.80, "Elf5": 2.50, "Stat5a": 1.90, "Stat5b": 1.50,
            "Runx1": 1.15, "Lifr": 0.45, "Lif": 0.12, "Stat3": 1.02, "Il6st": 0.85,
            "Socs3": 0.30, "Gfra1": 0.04, "Ret": 0.05, "Lgr5": 0.08, "Sox9": 0.50, "Kit": 0.35, "Plet1": 0.12,
            "Elavl1": 0.72, "Zfp36": 1.20, "Nudt21": 0.85, "Cpsf6": 0.70, "Cstf2": 0.15,
            "Pabpn1": 0.28, "Snrnp70": 1.05, "Srsf1": 0.90, "Srsf2": 0.75, "Cnot4": 0.60,
            "Cdk1": 0.35, "Cdk2": 0.50, "Cdk4": 0.65, "Ccna2": 0.30, "Ccnb1": 0.35,
            "Ccnd1": 1.15, "Mki67": 0.35, "Top2a": 0.35, "Pcna": 0.60, "Bub1": 0.20, "Aurka": 0.20,
        },
    }


def load_mammary_bundle_program_profiles(
    bundle_dir: Path | str,
    *,
    epochs: tuple[str, ...] = ("E5_Gestation_14.5dpc", "E6_Lactation_6dpp", "E7_Post_Involution_11d"),
    ortholog_bridge: OrthologBridge | None = None,
) -> dict[str, dict[str, float]]:
    """Extract real epithelial epoch expression profiles (mouse symbols) for calibration genes."""
    bdir = Path(bundle_dir)
    mc = pd.read_parquet(bdir / "metadata" / "metacell_metadata.parquet")
    cell = pd.read_parquet(bdir / "metadata" / "cell_metadata.parquet")
    mc["is_ep"] = mc["metacell_idx"].map(cell.groupby("metacell_idx")["is_epithelial"].mean()).fillna(0.0)
    g_idx = json.loads((bdir / "matrices" / "cell_by_gene_counts_index.json").read_text(encoding="utf-8"))
    ens_to_col = {str(g): i for i, g in enumerate(g_idx["ensembl_id_mouse"])}
    genes_df = pd.read_parquet(bdir / "catalogs" / "genes_catalog_mm10.parquet")
    sym_to_ens = dict(zip(genes_df["gene_symbol"].astype(str), genes_df["ensembl_id_mouse"].astype(str)))
    gene_csr = sp.load_npz(bdir / "matrices" / "metacell_by_gene_counts.npz")

    bridge = ortholog_bridge if ortholog_bridge is not None else OrthologBridge(CURATED_ORTHOLOG_RECORDS)
    human_genes = list(dict.fromkeys(g for prog in MAMMARY_TAHOE_CALIBRATION_PROGRAMS.values() for g in prog["genes"]))
    mouse_syms: list[str] = []
    cols: list[int] = []
    for hg in human_genes:
        ms = bridge.to_mouse_symbol(hg, strict=False)
        if ms and ms in sym_to_ens and sym_to_ens[ms] in ens_to_col:
            mouse_syms.append(ms)
            cols.append(ens_to_col[sym_to_ens[ms]])

    tot = np.maximum(mc["total_starsolo_umi"].to_numpy(dtype=np.float64), 1.0)
    sub_mat = np.log1p(gene_csr[:, cols].toarray() / tot[:, None] * 1e4)
    out: dict[str, dict[str, float]] = {}
    for ep in epochs:
        mask = (mc["epoch_label"] == ep) & (mc["is_ep"] >= 0.5)
        if not bool(mask.any()):
            continue
        vals = sub_mat[mask.to_numpy()].mean(axis=0)
        out[f"Primary_Mammary:{ep}"] = {ms: float(v) for ms, v in zip(mouse_syms, vals)}
    return out


def _bridge_expression_to_human(
    expr: dict[str, float],
    bridge: OrthologBridge,
    *,
    use_ortholog_bridge: bool,
) -> dict[str, float]:
    if not use_ortholog_bridge:
        return dict(expr)
    mapped: dict[str, float] = {}
    for raw_sym, val in expr.items():
        hs = bridge.to_human_symbol(raw_sym, strict=False)
        key = hs if hs is not None else raw_sym
        if raw_sym == key or key not in mapped:
            mapped[key] = float(val)
    return mapped


def evaluate_mammary_tahoe_compatibility(
    reference_expression: dict[str, float],
    target_expression: dict[str, float],
    *,
    reference_context: str = "Tahoe:MCF-7",
    target_context: str = "Primary_Mammary:E6_Lactation",
    ortholog_bridge: OrthologBridge | None = None,
    use_ortholog_bridge: bool = True,
    unmeasured_modalities: tuple[str, ...] = TAHOE_UNMEASURED_MODALITIES,
    is_synthetic_calibration: bool = True,
    provenance_tag: str | None = None,
    min_shared_gene_jaccard: float = 0.60,
    min_compatibility_score: float = 0.50,
    max_cell_cycle_penalty: float = 0.15,
    programs: dict[str, dict[str, Any]] | None = None,
) -> MammaryTahoeCompatibilityAssessment:
    """Evaluate mammary epithelial vs Tahoe compatibility with strict APA/IPA & synthetic guards."""
    bridge = ortholog_bridge if ortholog_bridge is not None else OrthologBridge(CURATED_ORTHOLOG_RECORDS)
    active_programs = programs if programs is not None else MAMMARY_TAHOE_CALIBRATION_PROGRAMS

    ref_norm = _bridge_expression_to_human(reference_expression, bridge, use_ortholog_bridge=use_ortholog_bridge)
    tgt_norm = _bridge_expression_to_human(target_expression, bridge, use_ortholog_bridge=use_ortholog_bridge)

    base = evaluate_domain_compatibility(
        ref_norm,
        tgt_norm,
        reference_context=reference_context,
        target_context=target_context,
        min_shared_gene_jaccard=min_shared_gene_jaccard,
        min_compatibility_score=min_compatibility_score,
        use_ortholog_bridge=False,
        programs=active_programs,
    )

    warnings = list(base.safeguard_warnings)
    unmeasured = tuple(unmeasured_modalities)
    tag = provenance_tag if provenance_tag is not None else (SYNTHETIC_CALIBRATION_TAG if is_synthetic_calibration else "[OBSERVED]")

    has_unmeasured_apa = any(m in ("APA", "IPA") for m in unmeasured)
    high_cc_div = base.cell_cycle_divergence_penalty > max_cell_cycle_penalty
    is_ood = bool(base.is_out_of_domain or has_unmeasured_apa or high_cc_div or is_synthetic_calibration)

    if is_synthetic_calibration:
        warnings.insert(
            0,
            f"{tag} Expression profile is synthetic calibration only (zero real Tahoe-100M expression shards on disk).",
        )
    if has_unmeasured_apa:
        warnings.append(
            f"Unmeasured modalities {unmeasured}: Tahoe-100M does not measure 3'UTR APA or intronic IPA usage; "
            "marking cross-domain isoform/APA transfer OUT-OF-DOMAIN."
        )
    if high_cc_div:
        warnings.append(
            f"Cell-cycle divergence penalty ({base.cell_cycle_divergence_penalty:.3f} > {max_cell_cycle_penalty:.3f}) "
            "reflects oncogenic proliferation mismatch vs primary mammary epithelium."
        )

    return MammaryTahoeCompatibilityAssessment(
        reference_context=base.reference_context,
        target_context=base.target_context,
        n_shared_genes=base.n_shared_genes,
        shared_gene_jaccard=base.shared_gene_jaccard,
        program_correlations=base.program_correlations,
        mean_functional_correlation=base.mean_functional_correlation,
        cell_cycle_divergence_penalty=base.cell_cycle_divergence_penalty,
        functional_compatibility_score=base.functional_compatibility_score,
        is_out_of_domain=is_ood,
        unmeasured_modalities=unmeasured,
        provenance_tag=tag,
        is_synthetic_calibration=bool(is_synthetic_calibration),
        ortholog_bridge_used=bool(use_ortholog_bridge),
        safeguard_warnings=warnings,
    )


def run_gate4_mammary_tahoe_audit(
    *,
    bundle_dir: Path | str | None = None,
    tahoe_metadata_dir: Path | str | None = None,
    ortholog_tsv: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> Gate4MammaryTahoeReport:
    """Run Gate 4 cross-domain compatibility guard over MCF-7, BT-474, and T47D vs mammary states."""
    if ortholog_tsv is not None and Path(ortholog_tsv).is_file():
        bridge = OrthologBridge.from_tsv(ortholog_tsv)
    elif bundle_dir is not None and (Path(bundle_dir) / "catalogs" / "ortholog_bridge_mm10_hg38.tsv").is_file():
        bridge = OrthologBridge.from_tsv(Path(bundle_dir) / "catalogs" / "ortholog_bridge_mm10_hg38.tsv")
    else:
        bridge = OrthologBridge(CURATED_ORTHOLOG_RECORDS)

    tahoe_profiles = build_synthetic_tahoe_breast_calibration_profiles()
    if bundle_dir is not None and Path(bundle_dir).is_dir():
        mammary_profiles = load_mammary_bundle_program_profiles(bundle_dir, ortholog_bridge=bridge)
    else:
        mammary_profiles = build_synthetic_mammary_epithelial_reference_profiles()

    assessments: list[MammaryTahoeCompatibilityAssessment] = []
    for ref_name, ref_expr in tahoe_profiles.items():
        for tgt_name, tgt_expr in mammary_profiles.items():
            assessments.append(
                evaluate_mammary_tahoe_compatibility(
                    ref_expr,
                    tgt_expr,
                    reference_context=ref_name,
                    target_context=tgt_name,
                    ortholog_bridge=bridge,
                    use_ortholog_bridge=True,
                    unmeasured_modalities=TAHOE_UNMEASURED_MODALITIES,
                    is_synthetic_calibration=True,
                    provenance_tag=SYNTHETIC_CALIBRATION_TAG,
                )
            )

    # Positive intra-mammary control (same species, APA+IPA measured, real/reference)
    mam_keys = list(mammary_profiles.keys())
    pos_ctrl: MammaryTahoeCompatibilityAssessment | None = None
    if len(mam_keys) >= 2:
        pos_ctrl = evaluate_mammary_tahoe_compatibility(
            mammary_profiles[mam_keys[0]],
            mammary_profiles[mam_keys[-1]],
            reference_context=f"PositiveControl:{mam_keys[0]}",
            target_context=f"Target:{mam_keys[-1]}",
            ortholog_bridge=bridge,
            use_ortholog_bridge=True,
            unmeasured_modalities=(),
            is_synthetic_calibration=False,
            provenance_tag="[INTRA_ATLAS_CONTROL]",
            max_cell_cycle_penalty=0.50,
        )

    # Unbridged negative control (human Tahoe vs mouse mammary without ortholog bridge)
    unbridged_ctrl = evaluate_mammary_tahoe_compatibility(
        tahoe_profiles["Tahoe:MCF-7"],
        mammary_profiles[mam_keys[0]],
        reference_context="UnbridgedControl:Tahoe:MCF-7",
        target_context=f"UnbridgedMouse:{mam_keys[0]}",
        ortholog_bridge=bridge,
        use_ortholog_bridge=False,
        unmeasured_modalities=TAHOE_UNMEASURED_MODALITIES,
        is_synthetic_calibration=True,
        provenance_tag=SYNTHETIC_CALIBRATION_TAG,
    )

    tahoe_meta_summary: dict[str, Any] = {"metadata_checked": False, "expression_shards_local": 0}
    if tahoe_metadata_dir is not None:
        tmeta = Path(tahoe_metadata_dir)
        cl_path = tmeta / "cell_line_metadata.parquet"
        if cl_path.is_file():
            cl_df = pd.read_parquet(cl_path)
            organ_col = next((c for c in cl_df.columns if c.lower() == "organ"), None)
            cell_col = next((c for c in cl_df.columns if c.lower() == "cell_name"), None)
            if organ_col is not None:
                breast = cl_df[cl_df[organ_col].astype(str).str.lower() == "breast"]
            else:
                breast = cl_df.iloc[0:0]
            data_dir = tmeta.parent / "data"
            n_shards = len(list(data_dir.glob("train-*.parquet"))) if data_dir.is_dir() else 0
            tahoe_meta_summary = {
                "metadata_checked": True,
                "expression_shards_local": int(n_shards),
                "breast_lines_in_tahoe_metadata": sorted(breast[cell_col].astype(str).unique().tolist())
                if cell_col is not None
                else [],
                "n_breast_rows": int(len(breast)),
            }

    all_ood = all(a.is_out_of_domain for a in assessments)
    all_unmeasured = all(a.unmeasured_modalities == TAHOE_UNMEASURED_MODALITIES for a in assessments)
    all_tagged = all(a.provenance_tag == SYNTHETIC_CALIBRATION_TAG and a.is_synthetic_calibration for a in assessments)
    all_cc_penalized = all(a.cell_cycle_divergence_penalty > 0.0 for a in assessments)
    pos_ok = pos_ctrl is None or (not pos_ctrl.is_out_of_domain)
    unbridged_ok = unbridged_ctrl.is_out_of_domain and unbridged_ctrl.n_shared_genes == 0

    passed = bool(assessments) and all_ood and all_unmeasured and all_tagged and all_cc_penalized and pos_ok and unbridged_ok

    report = Gate4MammaryTahoeReport(
        passed=passed,
        provenance_tag=SYNTHETIC_CALIBRATION_TAG,
        synthetic_calibration_only=True,
        unmeasured_modalities=TAHOE_UNMEASURED_MODALITIES,
        breast_cell_lines_evaluated=tuple(tahoe_profiles.keys()),
        assessments=assessments,
        positive_control_assessment=pos_ctrl,
        unbridged_control_assessment=unbridged_ctrl,
        tahoe_metadata_summary=tahoe_meta_summary,
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "gate4_mammary_tahoe_audit.json").write_text(
            json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    return report


@dataclass(frozen=True)
class TahoeGuardedInferenceResult:
    """Result of compatibility-guarded Tahoe inference with modality abstention and OOD fallback."""

    requested_endpoint: str
    abstained: bool
    abstention_reason: str | None
    fallback_triggered: bool
    fallback_strategy: str | None
    output_delta: np.ndarray | None
    is_out_of_domain: bool
    functional_compatibility_score: float
    reference_context: str
    target_context: str
    provenance_tag: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_endpoint": self.requested_endpoint,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "fallback_triggered": self.fallback_triggered,
            "fallback_strategy": self.fallback_strategy,
            "output_delta": self.output_delta.tolist() if self.output_delta is not None else None,
            "is_out_of_domain": self.is_out_of_domain,
            "functional_compatibility_score": float(self.functional_compatibility_score),
            "reference_context": self.reference_context,
            "target_context": self.target_context,
            "provenance_tag": self.provenance_tag,
            "warnings": list(self.warnings),
        }


def _normalize_tahoe_endpoint(endpoint: str) -> str:
    token = str(endpoint).strip()
    upper = token.upper()
    if upper == "APA":
        return "APA"
    if upper == "IPA":
        return "IPA"
    if upper == "EXPRESSION":
        return "expression"
    raise ValueError(
        f"Unsupported Tahoe endpoint {endpoint!r}; expected one of {TAHOE_SUPPORTED_ENDPOINTS}."
    )


def _coerce_prediction_array(pred: Any, *, name: str) -> np.ndarray:
    if isinstance(pred, torch.Tensor):
        arr = pred.detach().cpu().numpy().astype(np.float32, copy=True)
    else:
        arr = np.asarray(pred, dtype=np.float32).copy()
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite (NaN/Inf) values.")
    return arr


def _make_zero_delta_like(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return zero_delta(int(arr.shape[0]), int(arr.shape[1]))
    return np.zeros(arr.shape, dtype=np.float32)


def predict_tahoe_with_compatibility_guard(
    assessment: MammaryTahoeCompatibilityAssessment | DomainCompatibilityAssessment,
    endpoint: str,
    model_prediction: np.ndarray | torch.Tensor | Sequence[float] | float | None = None,
    *,
    baseline_prediction: np.ndarray | torch.Tensor | Sequence[float] | float | None = None,
    fallback_strategy: str | None = None,
    provenance_tag: str | None = None,
) -> TahoeGuardedInferenceResult:
    """Enforce Tahoe APA/IPA abstention and OOD expression fallback over model predictions."""
    canonical_ep = _normalize_tahoe_endpoint(endpoint)
    tag = (
        str(provenance_tag)
        if provenance_tag is not None
        else str(getattr(assessment, "provenance_tag", "[DOMAIN_COMPATIBILITY]"))
    )
    warnings = tuple(str(w) for w in getattr(assessment, "safeguard_warnings", ()))

    # Independent modality guard: Tahoe-100M never measures APA or IPA, regardless of expression DCI.
    if canonical_ep in ("APA", "IPA"):
        return TahoeGuardedInferenceResult(
            requested_endpoint=canonical_ep,
            abstained=True,
            abstention_reason=ABSTENTION_REASON_UNMEASURED_TAHOE,
            fallback_triggered=False,
            fallback_strategy=None,
            output_delta=None,
            is_out_of_domain=bool(assessment.is_out_of_domain),
            functional_compatibility_score=float(assessment.functional_compatibility_score),
            reference_context=str(assessment.reference_context),
            target_context=str(assessment.target_context),
            provenance_tag=tag,
            warnings=warnings + (f"Abstaining on unmeasured Tahoe modality {canonical_ep!r}.",),
        )

    pred_arr = (
        _coerce_prediction_array(model_prediction, name="model_prediction")
        if model_prediction is not None
        else None
    )
    base_arr = (
        _coerce_prediction_array(baseline_prediction, name="baseline_prediction")
        if baseline_prediction is not None
        else None
    )
    if pred_arr is None and base_arr is None:
        raise ValueError("model_prediction or baseline_prediction must be supplied for 'expression' requests.")
    if pred_arr is not None and base_arr is not None and pred_arr.shape != base_arr.shape:
        raise ValueError(
            f"model_prediction shape {pred_arr.shape} does not match baseline_prediction shape {base_arr.shape}."
        )

    if bool(assessment.is_out_of_domain):
        if base_arr is not None:
            out_arr = base_arr.copy()
            strategy = str(fallback_strategy) if fallback_strategy is not None else "matched_baseline"
        else:
            assert pred_arr is not None
            out_arr = _make_zero_delta_like(pred_arr)
            strategy = str(fallback_strategy) if fallback_strategy is not None else "zero_delta"
        return TahoeGuardedInferenceResult(
            requested_endpoint=canonical_ep,
            abstained=False,
            abstention_reason=None,
            fallback_triggered=True,
            fallback_strategy=strategy,
            output_delta=out_arr,
            is_out_of_domain=True,
            functional_compatibility_score=float(assessment.functional_compatibility_score),
            reference_context=str(assessment.reference_context),
            target_context=str(assessment.target_context),
            provenance_tag=tag,
            warnings=warnings + (f"OOD expression fallback triggered ({strategy}).",),
        )

    if pred_arr is None:
        raise ValueError("model_prediction must be supplied for in-domain 'expression' inference.")

    return TahoeGuardedInferenceResult(
        requested_endpoint=canonical_ep,
        abstained=False,
        abstention_reason=None,
        fallback_triggered=False,
        fallback_strategy=None,
        output_delta=pred_arr.copy(),
        is_out_of_domain=False,
        functional_compatibility_score=float(assessment.functional_compatibility_score),
        reference_context=str(assessment.reference_context),
        target_context=str(assessment.target_context),
        provenance_tag=tag,
        warnings=warnings,
    )


class TahoeGuardedInferenceWrapper:
    """Inference guard enforcing Tahoe modality abstention (APA/IPA) and OOD expression fallback."""

    def __init__(
        self,
        assessment: MammaryTahoeCompatibilityAssessment | DomainCompatibilityAssessment | None = None,
        *,
        model: Any | None = None,
        baseline_predictor: Any | None = None,
        fallback_strategy: str | None = None,
        provenance_tag: str | None = None,
    ) -> None:
        self.default_assessment = assessment
        self.model = model
        self.baseline_predictor = baseline_predictor
        self.fallback_strategy = fallback_strategy
        self.provenance_tag = provenance_tag

    def _invoke_predictor(self, predictor: Any, model_inputs: tuple[Any, ...] | dict[str, Any] | None) -> Any:
        if not callable(predictor):
            return predictor
        if isinstance(model_inputs, dict):
            return predictor(**model_inputs)
        if isinstance(model_inputs, tuple):
            return predictor(*model_inputs)
        return predictor()

    def predict(
        self,
        assessment_or_endpoint: (
            MammaryTahoeCompatibilityAssessment | DomainCompatibilityAssessment | str | None
        ) = None,
        endpoint_or_prediction: Any = None,
        model_prediction: Any = None,
        *,
        assessment: MammaryTahoeCompatibilityAssessment | DomainCompatibilityAssessment | None = None,
        endpoint: str | None = None,
        baseline_prediction: Any = None,
        fallback_strategy: str | None = None,
        provenance_tag: str | None = None,
        model_inputs: tuple[Any, ...] | dict[str, Any] | None = None,
    ) -> TahoeGuardedInferenceResult:
        if isinstance(assessment_or_endpoint, str):
            resolved_endpoint = endpoint if endpoint is not None else assessment_or_endpoint
            resolved_assessment = assessment if assessment is not None else self.default_assessment
            resolved_pred = (
                model_prediction if model_prediction is not None else endpoint_or_prediction
            )
        else:
            resolved_assessment = (
                assessment
                if assessment is not None
                else (
                    assessment_or_endpoint
                    if assessment_or_endpoint is not None
                    else self.default_assessment
                )
            )
            if endpoint is not None:
                resolved_endpoint = endpoint
                resolved_pred = (
                    model_prediction if model_prediction is not None else endpoint_or_prediction
                )
            elif isinstance(endpoint_or_prediction, str):
                resolved_endpoint = endpoint_or_prediction
                resolved_pred = model_prediction
            else:
                resolved_endpoint = "expression"
                resolved_pred = (
                    model_prediction if model_prediction is not None else endpoint_or_prediction
                )

        if resolved_assessment is None:
            raise ValueError("A compatibility assessment must be provided to TahoeGuardedInferenceWrapper.")

        canonical_ep = _normalize_tahoe_endpoint(resolved_endpoint)
        resolved_strategy = fallback_strategy if fallback_strategy is not None else self.fallback_strategy
        resolved_tag = provenance_tag if provenance_tag is not None else self.provenance_tag

        if canonical_ep in ("APA", "IPA"):
            return predict_tahoe_with_compatibility_guard(
                resolved_assessment,
                canonical_ep,
                None,
                fallback_strategy=resolved_strategy,
                provenance_tag=resolved_tag,
            )

        if resolved_pred is None and self.model is not None:
            resolved_pred = self._invoke_predictor(self.model, model_inputs)

        resolved_base = baseline_prediction
        if resolved_base is None and self.baseline_predictor is not None:
            resolved_base = self._invoke_predictor(self.baseline_predictor, model_inputs)

        return predict_tahoe_with_compatibility_guard(
            resolved_assessment,
            canonical_ep,
            resolved_pred,
            baseline_prediction=resolved_base,
            fallback_strategy=resolved_strategy,
            provenance_tag=resolved_tag,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> TahoeGuardedInferenceResult:
        return self.predict(*args, **kwargs)


_PLACEHOLDER_SHARD_TOKENS = frozenset({"synthetic", "mock", "dummy", "placeholder", "none", "na", "n/a"})


def _normalize_unique_nonempty_tuple(values: Sequence[str], *, field_name: str, allow_empty: bool = False) -> tuple[str, ...]:
    cleaned = tuple(str(v).strip() for v in values)
    if not cleaned:
        if allow_empty:
            return ()
        raise ValueError(f"{field_name} must be non-empty.")
    if any(not v for v in cleaned):
        raise ValueError(f"{field_name} must contain only non-empty strings.")
    dups = sorted({v for v in cleaned if cleaned.count(v) > 1})
    if dups:
        raise ValueError(f"{field_name} contains duplicate entries: {dups}.")
    return cleaned


@dataclass(frozen=True)
class TahoeSplitManifest:
    """Frozen split and sample-to-vehicle manifest for observed Tahoe-100M evaluation."""

    tahoe_revision: str
    shard_ids: tuple[str, ...]
    train_cell_lines: tuple[str, ...]
    held_out_cell_lines: tuple[str, ...]
    treated_to_vehicle: dict[str, str]
    manifest_id: str = ""
    normalization_method: str | None = None
    sample_to_cell_line: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rev = str(self.tahoe_revision).strip()
        if not rev:
            raise ValueError("TahoeSplitManifest.tahoe_revision must be a non-empty string.")
        object.__setattr__(self, "tahoe_revision", rev)

        shards = _normalize_unique_nonempty_tuple(self.shard_ids, field_name="TahoeSplitManifest.shard_ids")
        if any(s.lower() in _PLACEHOLDER_SHARD_TOKENS for s in shards):
            raise ValueError("TahoeSplitManifest.shard_ids cannot contain placeholder/synthetic tokens.")
        object.__setattr__(self, "shard_ids", shards)

        train_lines = _normalize_unique_nonempty_tuple(
            self.train_cell_lines, field_name="TahoeSplitManifest.train_cell_lines", allow_empty=True
        )
        held_out_lines = _normalize_unique_nonempty_tuple(
            self.held_out_cell_lines, field_name="TahoeSplitManifest.held_out_cell_lines"
        )
        overlap = sorted(set(train_lines) & set(held_out_lines))
        if overlap:
            raise ValueError(
                f"TahoeSplitManifest train_cell_lines and held_out_cell_lines overlap: {overlap}."
            )
        object.__setattr__(self, "train_cell_lines", train_lines)
        object.__setattr__(self, "held_out_cell_lines", held_out_lines)

        if not isinstance(self.treated_to_vehicle, Mapping) or not self.treated_to_vehicle:
            raise ValueError("TahoeSplitManifest.treated_to_vehicle must be a non-empty mapping.")
        t2v: dict[str, str] = {}
        for k_raw, v_raw in self.treated_to_vehicle.items():
            k = str(k_raw).strip()
            v = str(v_raw).strip()
            if not k or not v:
                raise ValueError("TahoeSplitManifest.treated_to_vehicle keys and values must be non-empty.")
            if k in t2v:
                raise ValueError(f"Duplicate treated sample ID {k!r} in TahoeSplitManifest.treated_to_vehicle.")
            t2v[k] = v
        aliased = sorted(set(t2v.keys()) & set(t2v.values()))
        if aliased:
            raise ValueError(
                f"TahoeSplitManifest.treated_to_vehicle has IDs used as both treated and vehicle: {aliased}."
            )
        object.__setattr__(self, "treated_to_vehicle", t2v)

        object.__setattr__(self, "manifest_id", str(self.manifest_id).strip())
        if self.normalization_method is not None:
            norm = str(self.normalization_method).strip()
            if not norm:
                raise ValueError("TahoeSplitManifest.normalization_method must be non-empty when provided.")
            object.__setattr__(self, "normalization_method", norm)

        if self.sample_to_cell_line:
            if not isinstance(self.sample_to_cell_line, Mapping):
                raise ValueError("TahoeSplitManifest.sample_to_cell_line must be a mapping.")
            s2c: dict[str, str] = {}
            for k_raw, v_raw in self.sample_to_cell_line.items():
                k = str(k_raw).strip()
                v = str(v_raw).strip()
                if not k or not v:
                    raise ValueError("TahoeSplitManifest.sample_to_cell_line keys and values must be non-empty.")
                s2c[k] = v
            object.__setattr__(self, "sample_to_cell_line", s2c)
        else:
            object.__setattr__(self, "sample_to_cell_line", {})

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> TahoeSplitManifest:
        if not isinstance(raw, Mapping):
            raise ValueError("split_manifest must be a TahoeSplitManifest or mapping.")
        required = ("tahoe_revision", "shard_ids", "train_cell_lines", "held_out_cell_lines", "treated_to_vehicle")
        missing = [k for k in required if k not in raw or raw[k] is None]
        if missing:
            raise ValueError(f"split_manifest mapping missing required keys: {missing}.")
        return cls(
            tahoe_revision=raw["tahoe_revision"],
            shard_ids=tuple(raw["shard_ids"]),
            train_cell_lines=tuple(raw["train_cell_lines"]),
            held_out_cell_lines=tuple(raw["held_out_cell_lines"]),
            treated_to_vehicle=dict(raw["treated_to_vehicle"]),
            manifest_id=str(raw.get("manifest_id", "")),
            normalization_method=raw.get("normalization_method"),
            sample_to_cell_line=dict(raw.get("sample_to_cell_line") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_id": self.manifest_id,
            "tahoe_revision": self.tahoe_revision,
            "shard_ids": list(self.shard_ids),
            "train_cell_lines": list(self.train_cell_lines),
            "held_out_cell_lines": list(self.held_out_cell_lines),
            "treated_to_vehicle": dict(self.treated_to_vehicle),
            "normalization_method": self.normalization_method,
            "sample_to_cell_line": dict(self.sample_to_cell_line),
        }


@dataclass(frozen=True)
class ObservedTahoeBenchmarkConfig:
    """Explicitly pinned configuration and provenance contract for Tahoe expression transfer."""

    tahoe_revision: str = DATASET_REVISION
    sample_ids: tuple[str, ...] = ()
    vehicle_control_sample_ids: tuple[str, ...] = ()
    held_out_cell_lines: tuple[str, ...] = ()
    normalization_method: str = "log1p_cp10k_delta_vs_dmso"
    is_synthetic_data: bool = True
    provenance_tag: str | None = None
    shard_ids: tuple[str, ...] = ()
    dci_thresholds: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    baseline_name: str = "zero_delta"
    n_bootstrap: int = 200
    seed: int = 42
    split_manifest: TahoeSplitManifest | dict[str, Any] | None = None
    subset_to_holdout: bool = False


@dataclass(frozen=True)
class CoverageErrorPoint:
    """Single threshold point in a DCI coverage-vs-transfer-error calibration table."""

    dci_threshold: float
    n_covered_samples: int
    coverage_fraction: float
    mean_transfer_error: float | None
    zero_delta_mae: float | None


@dataclass(frozen=True)
class ObservedTahoeTransferReport:
    """Pinned Tahoe-100M expression transfer benchmark report with DCI calibration curve."""

    tahoe_revision: str
    provenance_tag: str
    is_synthetic_data: bool
    shard_ids: tuple[str, ...]
    normalization_method: str
    sample_ids: tuple[str, ...]
    vehicle_control_sample_ids: tuple[str, ...]
    held_out_cell_lines: tuple[str, ...]
    n_samples: int
    n_genes: int
    model_mae: float
    model_mae_ci95: tuple[float, float]
    model_rmse: float
    model_rmse_ci95: tuple[float, float]
    zero_delta_mae: float
    zero_delta_rmse: float
    baseline_name: str
    baseline_mae: float
    baseline_rmse: float
    delta_mae_vs_zero_ci95: tuple[float, float]
    delta_mae_vs_baseline_ci95: tuple[float, float]
    mae_improvement_vs_zero: float
    mae_improvement_vs_baseline: float
    matched_vehicle_delta_pearson: float
    matched_vehicle_delta_cosine: float
    matched_vehicle_directional_agreement: float
    dci_error_spearman_r: float
    coverage_error_monotonic: bool
    coverage_error_curve: tuple[CoverageErrorPoint, ...]
    unmeasured_modalities: tuple[str, ...] = TAHOE_UNMEASURED_MODALITIES
    epistemic_disclosure: str = ""
    cell_line_ids: tuple[str, ...] = ()
    n_input_samples: int = 0
    n_excluded_out_of_holdout: int = 0
    split_manifest_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tahoe_revision": self.tahoe_revision,
            "provenance_tag": self.provenance_tag,
            "is_synthetic_data": self.is_synthetic_data,
            "shard_ids": list(self.shard_ids),
            "normalization_method": self.normalization_method,
            "sample_ids": list(self.sample_ids),
            "vehicle_control_sample_ids": list(self.vehicle_control_sample_ids),
            "held_out_cell_lines": list(self.held_out_cell_lines),
            "cell_line_ids": list(self.cell_line_ids),
            "n_input_samples": self.n_input_samples,
            "n_excluded_out_of_holdout": self.n_excluded_out_of_holdout,
            "split_manifest_id": self.split_manifest_id,
            "n_samples": self.n_samples,
            "n_genes": self.n_genes,
            "model_mae": self.model_mae,
            "model_mae_ci95": list(self.model_mae_ci95),
            "model_rmse": self.model_rmse,
            "model_rmse_ci95": list(self.model_rmse_ci95),
            "zero_delta_mae": self.zero_delta_mae,
            "zero_delta_rmse": self.zero_delta_rmse,
            "baseline_name": self.baseline_name,
            "baseline_mae": self.baseline_mae,
            "baseline_rmse": self.baseline_rmse,
            "delta_mae_vs_zero_ci95": list(self.delta_mae_vs_zero_ci95),
            "delta_mae_vs_baseline_ci95": list(self.delta_mae_vs_baseline_ci95),
            "mae_improvement_vs_zero": self.mae_improvement_vs_zero,
            "mae_improvement_vs_baseline": self.mae_improvement_vs_baseline,
            "matched_vehicle_delta_pearson": self.matched_vehicle_delta_pearson,
            "matched_vehicle_delta_cosine": self.matched_vehicle_delta_cosine,
            "matched_vehicle_directional_agreement": self.matched_vehicle_directional_agreement,
            "dci_error_spearman_r": self.dci_error_spearman_r,
            "coverage_error_monotonic": self.coverage_error_monotonic,
            "coverage_error_curve": [asdict(pt) for pt in self.coverage_error_curve],
            "unmeasured_modalities": list(self.unmeasured_modalities),
            "epistemic_disclosure": self.epistemic_disclosure,
        }


def _resolve_split_manifest(
    cfg_manifest: TahoeSplitManifest | Mapping[str, Any] | None,
    arg_manifest: TahoeSplitManifest | Mapping[str, Any] | None,
) -> TahoeSplitManifest | None:
    def _coerce(m: TahoeSplitManifest | Mapping[str, Any] | None) -> TahoeSplitManifest | None:
        if m is None:
            return None
        return m if isinstance(m, TahoeSplitManifest) else TahoeSplitManifest.from_mapping(m)

    cm = _coerce(cfg_manifest)
    am = _coerce(arg_manifest)
    if cm is not None and am is not None and cm != am:
        raise ValueError("Conflicting split_manifest passed in both config and function argument.")
    return am if am is not None else cm


def _validate_and_resolve_observed_tahoe_config(
    config: ObservedTahoeBenchmarkConfig,
    n_samples: int,
    cell_line_ids: Sequence[str] | None,
    *,
    split_manifest: TahoeSplitManifest | Mapping[str, Any] | None = None,
    subset_to_holdout: bool | None = None,
) -> tuple[
    str,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[float, ...],
    tuple[str, ...] | None,
    TahoeSplitManifest | None,
    list[int],
]:
    rev = str(config.tahoe_revision).strip()
    if not rev:
        raise ValueError("config.tahoe_revision must be a non-empty revision string.")
    norm_method = str(config.normalization_method).strip()
    if not norm_method:
        raise ValueError("config.normalization_method must be a non-empty string.")

    sample_ids = tuple(str(s).strip() for s in config.sample_ids)
    if len(sample_ids) != n_samples or any(not s for s in sample_ids):
        raise ValueError(
            f"config.sample_ids must contain {n_samples} non-empty sample IDs matching the evaluation rows."
        )
    dup_samples = sorted({s for s in sample_ids if sample_ids.count(s) > 1})
    if dup_samples:
        raise ValueError(f"config.sample_ids must contain unique per-row sample IDs; duplicates={dup_samples}.")

    vehicle_ids = tuple(str(s).strip() for s in config.vehicle_control_sample_ids)
    if not vehicle_ids or any(not s for s in vehicle_ids):
        raise ValueError("config.vehicle_control_sample_ids must be non-empty and contain valid sample IDs.")
    if not set(vehicle_ids).isdisjoint(set(sample_ids)):
        raise ValueError("vehicle_control_sample_ids must be distinct from perturbed sample_ids.")

    held_out = tuple(str(c).strip() for c in config.held_out_cell_lines if str(c).strip())
    if not held_out or len(held_out) != len(config.held_out_cell_lines):
        raise ValueError("config.held_out_cell_lines must be non-empty with valid cell-line IDs.")
    dup_held = sorted({c for c in held_out if held_out.count(c) > 1})
    if dup_held:
        raise ValueError(f"config.held_out_cell_lines contains duplicate entries: {dup_held}.")

    shard_ids = tuple(str(s).strip() for s in config.shard_ids if str(s).strip())
    if len(shard_ids) != len(config.shard_ids):
        raise ValueError("config.shard_ids cannot contain empty strings.")

    manifest = _resolve_split_manifest(config.split_manifest, split_manifest)
    do_subset = bool(config.subset_to_holdout if subset_to_holdout is None else subset_to_holdout)

    if not config.is_synthetic_data:
        if not shard_ids or any(s.lower() in _PLACEHOLDER_SHARD_TOKENS for s in shard_ids):
            raise ValueError(
                "is_synthetic_data=False requires non-empty real Tahoe shard IDs in config.shard_ids."
            )
        if cell_line_ids is None:
            raise ValueError(
                "is_synthetic_data=False requires per-row cell_line_ids matching the evaluation rows."
            )
        if manifest is None:
            raise ValueError(
                "is_synthetic_data=False requires a frozen split_manifest tying revision, shards, splits, and vehicle mappings."
            )
        if config.provenance_tag is None:
            resolved_tag = OBSERVED_TAHOE_TAG
        else:
            resolved_tag = str(config.provenance_tag).strip()
            if not resolved_tag:
                raise ValueError("config.provenance_tag must be non-empty.")
            if SYNTHETIC_CALIBRATION_TAG in resolved_tag:
                raise ValueError(
                    "config.is_synthetic_data=False cannot carry [SYNTHETIC_CALIBRATION] provenance_tag."
                )
    else:
        if config.provenance_tag is None:
            resolved_tag = SYNTHETIC_CALIBRATION_TAG
        else:
            raw_tag = str(config.provenance_tag).strip()
            if not raw_tag:
                raise ValueError("config.provenance_tag must be non-empty.")
            resolved_tag = (
                raw_tag if SYNTHETIC_CALIBRATION_TAG in raw_tag else f"{SYNTHETIC_CALIBRATION_TAG} {raw_tag}"
            )

    cl_norm: tuple[str, ...] | None = None
    if cell_line_ids is not None:
        cl_norm = tuple(str(c).strip() for c in cell_line_ids)
        if len(cl_norm) != n_samples or any(not c for c in cl_norm):
            raise ValueError(f"cell_line_ids must have length {n_samples} with non-empty entries.")

    if manifest is not None:
        if manifest.tahoe_revision != rev:
            raise ValueError(
                f"config.tahoe_revision ({rev!r}) does not match frozen split_manifest.tahoe_revision ({manifest.tahoe_revision!r})."
            )
        if set(manifest.shard_ids) != set(shard_ids):
            raise ValueError(
                f"config.shard_ids ({sorted(set(shard_ids))}) do not match frozen split_manifest.shard_ids ({sorted(set(manifest.shard_ids))})."
            )
        if manifest.normalization_method is not None and manifest.normalization_method != norm_method:
            raise ValueError(
                f"config.normalization_method ({norm_method!r}) does not match frozen "
                f"split_manifest.normalization_method ({manifest.normalization_method!r})."
            )
        if set(manifest.held_out_cell_lines) != set(held_out):
            raise ValueError(
                f"config.held_out_cell_lines ({sorted(held_out)}) do not match frozen "
                f"split_manifest.held_out_cell_lines ({sorted(manifest.held_out_cell_lines)})."
            )
        missing_treated = [sid for sid in sample_ids if sid not in manifest.treated_to_vehicle]
        if missing_treated:
            raise ValueError(
                f"Sample IDs missing from frozen split_manifest.treated_to_vehicle: {missing_treated[:5]} "
                f"(total {len(missing_treated)})."
            )
        expected_per_row = tuple(manifest.treated_to_vehicle[sid] for sid in sample_ids)
        if len(vehicle_ids) == n_samples:
            if vehicle_ids != expected_per_row:
                raise ValueError(
                    "config.vehicle_control_sample_ids does not match frozen split_manifest.treated_to_vehicle pairing."
                )
        elif set(vehicle_ids) != set(expected_per_row):
            raise ValueError(
                "config.vehicle_control_sample_ids does not match the vehicle controls mapped in frozen "
                "split_manifest.treated_to_vehicle."
            )
        if manifest.sample_to_cell_line:
            if cl_norm is None:
                raise ValueError("cell_line_ids is required when split_manifest.sample_to_cell_line is populated.")
            mismatched = [
                (sample_ids[i], cl_norm[i], manifest.sample_to_cell_line.get(sample_ids[i]))
                for i in range(n_samples)
                if manifest.sample_to_cell_line.get(sample_ids[i]) != cl_norm[i]
            ]
            if mismatched:
                raise ValueError(
                    f"cell_line_ids disagree with frozen split_manifest.sample_to_cell_line: {mismatched[:5]}."
                )

    keep_indices = list(range(n_samples))
    if cl_norm is not None:
        holdout_set = set(held_out)
        if not (holdout_set & set(cl_norm)):
            raise ValueError("cell_line_ids has zero overlap with config.held_out_cell_lines.")
        out_of_holdout = [
            (sample_ids[i], cl_norm[i]) for i in range(n_samples) if cl_norm[i] not in holdout_set
        ]
        if out_of_holdout:
            if not do_subset:
                raise ValueError(
                    f"Out-of-holdout rows detected (not in held_out_cell_lines={sorted(holdout_set)}): "
                    f"{out_of_holdout[:5]} (total {len(out_of_holdout)}). "
                    "Pass subset_to_holdout=True to consistently filter every aligned input."
                )
            keep_indices = [i for i in range(n_samples) if cl_norm[i] in holdout_set]
            if not keep_indices:
                raise ValueError("Zero held-out rows remain after subsetting to held_out_cell_lines.")

    if not config.dci_thresholds:
        raise ValueError("config.dci_thresholds must be non-empty.")
    thresholds = tuple(sorted(float(t) for t in config.dci_thresholds))
    if any((not np.isfinite(t)) or t < 0.0 or t > 1.0 for t in thresholds):
        raise ValueError("config.dci_thresholds values must be finite floats within [0.0, 1.0].")

    return resolved_tag, sample_ids, vehicle_ids, held_out, shard_ids, thresholds, cl_norm, manifest, keep_indices


def _spearman_1d(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0
    rx = rankdata(x, method="average").astype(np.float64)
    ry = rankdata(y, method="average").astype(np.float64)
    rxc = rx - rx.mean()
    ryc = ry - ry.mean()
    denom = float(np.sqrt((rxc * rxc).sum() * (ryc * ryc).sum()))
    return float((rxc * ryc).sum() / denom) if denom > 1e-12 else 0.0


def _bootstrap_ci95(values: np.ndarray, *, rng: np.random.Generator, n_bootstrap: int) -> tuple[float, float]:
    val_mean = float(np.mean(values))
    if values.size < 2 or n_bootstrap <= 0:
        return (val_mean, val_mean)
    idx = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    boot = values[idx].mean(axis=1)
    return (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))


def evaluate_observed_tahoe_expression_transfer(
    *,
    observed_delta: np.ndarray | None = None,
    predicted_delta: np.ndarray,
    dci_scores: Sequence[float] | np.ndarray,
    config: ObservedTahoeBenchmarkConfig,
    baseline_delta: np.ndarray | None = None,
    treated_expression: np.ndarray | None = None,
    vehicle_control_expression: np.ndarray | None = None,
    cell_line_ids: Sequence[str] | None = None,
    split_manifest: TahoeSplitManifest | Mapping[str, Any] | None = None,
    subset_to_holdout: bool | None = None,
) -> ObservedTahoeTransferReport:
    """Evaluate pinned Tahoe expression-delta transfer with baseline, vehicle alignment, CIs, and DCI curve."""
    if treated_expression is not None or vehicle_control_expression is not None:
        if treated_expression is None or vehicle_control_expression is None:
            raise ValueError(
                "Both treated_expression and vehicle_control_expression must be supplied together."
            )
        tr = np.asarray(treated_expression, dtype=np.float64)
        vh = np.asarray(vehicle_control_expression, dtype=np.float64)
        if tr.shape != vh.shape or tr.ndim != 2 or not np.isfinite(tr).all() or not np.isfinite(vh).all():
            raise ValueError("treated_expression and vehicle_control_expression must be aligned finite 2D arrays.")
        reconstructed_delta = tr - vh
        if observed_delta is None:
            y = reconstructed_delta
        else:
            y = np.asarray(observed_delta, dtype=np.float64)
            if y.shape != reconstructed_delta.shape or not np.allclose(y, reconstructed_delta, atol=1e-4):
                raise ValueError("observed_delta mismatches treated_expression - vehicle_control_expression.")
    elif observed_delta is not None:
        y = np.asarray(observed_delta, dtype=np.float64)
    else:
        raise ValueError(
            "Either observed_delta or (treated_expression, vehicle_control_expression) must be supplied."
        )

    p = np.asarray(predicted_delta, dtype=np.float64)
    if y.ndim != 2 or p.shape != y.shape or y.shape[0] < 1 or y.shape[1] < 1:
        raise ValueError("observed_delta and predicted_delta must be non-empty aligned 2D arrays.")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("observed_delta and predicted_delta must contain only finite values.")

    dci = np.asarray(dci_scores, dtype=np.float64)
    if dci.ndim != 1 or dci.shape[0] != y.shape[0] or not np.isfinite(dci).all():
        raise ValueError(f"dci_scores must be a finite 1D array of length {y.shape[0]}.")
    if bool((dci < 0.0).any() or (dci > 1.0).any()):
        raise ValueError("dci_scores must lie within [0.0, 1.0].")

    if baseline_delta is not None:
        b = np.asarray(baseline_delta, dtype=np.float64)
        if b.shape != y.shape or not np.isfinite(b).all():
            raise ValueError("baseline_delta must be a finite array matching predicted_delta shape.")
    else:
        b = np.zeros_like(y, dtype=np.float64)
    z = np.zeros_like(y, dtype=np.float64)

    n_input_samples = int(y.shape[0])
    (
        resolved_tag,
        sample_ids,
        vehicle_ids,
        held_out,
        shard_ids,
        thresholds,
        cl_norm,
        manifest,
        keep_indices,
    ) = _validate_and_resolve_observed_tahoe_config(
        config,
        n_input_samples,
        cell_line_ids,
        split_manifest=split_manifest,
        subset_to_holdout=subset_to_holdout,
    )

    n_excluded = n_input_samples - len(keep_indices)
    if n_excluded > 0:
        row_idx = np.asarray(keep_indices, dtype=np.int64)
        y = y[row_idx]
        p = p[row_idx]
        b = b[row_idx]
        z = z[row_idx]
        dci = dci[row_idx]
        sample_ids = tuple(sample_ids[i] for i in keep_indices)
        cl_norm = tuple(cl_norm[i] for i in keep_indices) if cl_norm is not None else None
        if len(vehicle_ids) == n_input_samples:
            vehicle_ids = tuple(vehicle_ids[i] for i in keep_indices)
        elif manifest is not None:
            vehicle_ids = tuple(dict.fromkeys(manifest.treated_to_vehicle[sid] for sid in sample_ids))

    n_samples, n_genes = int(y.shape[0]), int(y.shape[1])
    sample_mae_model = np.mean(np.abs(y - p), axis=1)
    sample_mae_zero = np.mean(np.abs(y - z), axis=1)
    sample_mae_base = np.mean(np.abs(y - b), axis=1)

    sample_mse_model = np.mean((y - p) ** 2, axis=1)
    sample_mse_zero = np.mean((y - z) ** 2, axis=1)
    sample_mse_base = np.mean((y - b) ** 2, axis=1)

    model_mae = float(np.mean(sample_mae_model))
    model_rmse = float(np.sqrt(np.mean(sample_mse_model)))
    zero_mae = float(np.mean(sample_mae_zero))
    zero_rmse = float(np.sqrt(np.mean(sample_mse_zero)))
    base_mae = float(np.mean(sample_mae_base))
    base_rmse = float(np.sqrt(np.mean(sample_mse_base)))

    rng = np.random.default_rng(int(config.seed))
    model_mae_ci95 = _bootstrap_ci95(sample_mae_model, rng=rng, n_bootstrap=int(config.n_bootstrap))
    if n_samples >= 2 and int(config.n_bootstrap) > 0:
        idx = rng.integers(0, n_samples, size=(int(config.n_bootstrap), n_samples))
        boot_rmse = np.sqrt(sample_mse_model[idx].mean(axis=1))
        model_rmse_ci95 = (float(np.percentile(boot_rmse, 2.5)), float(np.percentile(boot_rmse, 97.5)))
    else:
        model_rmse_ci95 = (model_rmse, model_rmse)

    delta_vs_zero_ci95 = _bootstrap_ci95(
        sample_mae_model - sample_mae_zero, rng=rng, n_bootstrap=int(config.n_bootstrap)
    )
    delta_vs_base_ci95 = _bootstrap_ci95(
        sample_mae_model - sample_mae_base, rng=rng, n_bootstrap=int(config.n_bootstrap)
    )

    # Matched-vehicle delta alignment across rows
    pearsons: list[float] = []
    cosines: list[float] = []
    for i in range(n_samples):
        yi, pi = y[i], p[i]
        if np.std(yi) > 1e-8 and np.std(pi) > 1e-8:
            r_val = float(np.corrcoef(yi, pi)[0, 1])
            pearsons.append(0.0 if np.isnan(r_val) else r_val)
        else:
            pearsons.append(0.0)
        denom = float(np.linalg.norm(yi) * np.linalg.norm(pi))
        cosines.append(float(np.dot(yi, pi) / denom) if denom > 1e-12 else 0.0)

    nz_mask = np.abs(y) > 1e-6
    dir_agree = (
        float(np.mean(np.sign(p[nz_mask]) == np.sign(y[nz_mask]))) if nz_mask.any() else 0.0
    )

    # Graded DCI coverage-vs-error calibration table
    curve: list[CoverageErrorPoint] = []
    covered_errors: list[float] = []
    for thr in thresholds:
        cov = dci >= thr
        n_cov = int(cov.sum())
        cov_frac = float(n_cov / n_samples)
        if n_cov > 0:
            err_cov = float(np.mean(sample_mae_model[cov]))
            z_cov = float(np.mean(sample_mae_zero[cov]))
            covered_errors.append(err_cov)
        else:
            err_cov = None
            z_cov = None
        curve.append(
            CoverageErrorPoint(
                dci_threshold=float(thr),
                n_covered_samples=n_cov,
                coverage_fraction=cov_frac,
                mean_transfer_error=err_cov,
                zero_delta_mae=z_cov,
            )
        )

    dci_err_spearman = _spearman_1d(dci, sample_mae_model)
    monotonic = (
        len(covered_errors) >= 1
        and all(b_err <= a_err + 1e-12 for a_err, b_err in zip(covered_errors, covered_errors[1:]))
    )

    disclosure = (
        f"{resolved_tag} Tahoe-100M expression transfer evaluation (revision={config.tahoe_revision}, "
        f"normalization={config.normalization_method}, is_synthetic_data={config.is_synthetic_data}); "
        f"APA and IPA remain unmeasured in Tahoe-100M."
    )

    return ObservedTahoeTransferReport(
        tahoe_revision=str(config.tahoe_revision),
        provenance_tag=resolved_tag,
        is_synthetic_data=bool(config.is_synthetic_data),
        shard_ids=shard_ids,
        normalization_method=str(config.normalization_method),
        sample_ids=sample_ids,
        vehicle_control_sample_ids=vehicle_ids,
        held_out_cell_lines=held_out,
        n_samples=n_samples,
        n_genes=n_genes,
        model_mae=model_mae,
        model_mae_ci95=model_mae_ci95,
        model_rmse=model_rmse,
        model_rmse_ci95=model_rmse_ci95,
        zero_delta_mae=zero_mae,
        zero_delta_rmse=zero_rmse,
        baseline_name=str(config.baseline_name),
        baseline_mae=base_mae,
        baseline_rmse=base_rmse,
        delta_mae_vs_zero_ci95=delta_vs_zero_ci95,
        delta_mae_vs_baseline_ci95=delta_vs_base_ci95,
        mae_improvement_vs_zero=float(zero_mae - model_mae),
        mae_improvement_vs_baseline=float(base_mae - model_mae),
        matched_vehicle_delta_pearson=float(np.mean(pearsons)),
        matched_vehicle_delta_cosine=float(np.mean(cosines)),
        matched_vehicle_directional_agreement=dir_agree,
        dci_error_spearman_r=dci_err_spearman,
        coverage_error_monotonic=monotonic,
        coverage_error_curve=tuple(curve),
        unmeasured_modalities=TAHOE_UNMEASURED_MODALITIES,
        epistemic_disclosure=disclosure,
        cell_line_ids=cl_norm if cl_norm is not None else (),
        n_input_samples=n_input_samples,
        n_excluded_out_of_holdout=n_excluded,
        split_manifest_id=manifest.manifest_id if manifest is not None else "",
    )


__all__ = [
    "ABSTENTION_REASON_UNMEASURED_TAHOE",
    "MAMMARY_TAHOE_CALIBRATION_PROGRAMS",
    "OBSERVED_TAHOE_TAG",
    "SYNTHETIC_CALIBRATION_TAG",
    "TAHOE_SUPPORTED_ENDPOINTS",
    "TAHOE_UNMEASURED_MODALITIES",
    "CoverageErrorPoint",
    "Gate4MammaryTahoeReport",
    "MammaryTahoeCompatibilityAssessment",
    "ObservedTahoeBenchmarkConfig",
    "ObservedTahoeTransferReport",
    "TahoeGuardedInferenceResult",
    "TahoeGuardedInferenceWrapper",
    "TahoeSplitManifest",
    "build_synthetic_mammary_epithelial_reference_profiles",
    "build_synthetic_tahoe_breast_calibration_profiles",
    "evaluate_mammary_tahoe_compatibility",
    "evaluate_observed_tahoe_expression_transfer",
    "load_mammary_bundle_program_profiles",
    "predict_tahoe_with_compatibility_guard",
    "run_gate4_mammary_tahoe_audit",
]
