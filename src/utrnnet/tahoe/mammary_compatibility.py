"""Phase 5 Gate 4: Mammary epithelial Tahoe-100M compatibility guard & synthetic calibration audit."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import scipy.sparse as sp

from utrnnet.priors.orthologs import CURATED_ORTHOLOG_RECORDS, OrthologBridge
from utrnnet.tahoe.functional_compatibility import (
    MAMMARY_EPITHELIAL_PROGRAMS,
    REFERENCE_FUNCTIONAL_PROGRAMS,
    evaluate_domain_compatibility,
)

SYNTHETIC_CALIBRATION_TAG = "[SYNTHETIC_CALIBRATION]"
TAHOE_UNMEASURED_MODALITIES: tuple[str, ...] = ("APA", "IPA")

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


__all__ = [
    "MAMMARY_TAHOE_CALIBRATION_PROGRAMS",
    "SYNTHETIC_CALIBRATION_TAG",
    "TAHOE_UNMEASURED_MODALITIES",
    "Gate4MammaryTahoeReport",
    "MammaryTahoeCompatibilityAssessment",
    "build_synthetic_mammary_epithelial_reference_profiles",
    "build_synthetic_tahoe_breast_calibration_profiles",
    "evaluate_mammary_tahoe_compatibility",
    "load_mammary_bundle_program_profiles",
    "run_gate4_mammary_tahoe_audit",
]
