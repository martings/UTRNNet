"""Tests for deterministic mm10 <-> hg38 ortholog bridge (`utrnnet.priors.orthologs`)."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from scpolaseq_utrnet.cpa import CPA_MACHINERY_CATALOG
from utrnnet.priors import (
    RBP_PRIOR_REGISTRY,
    load_ortholog_bridge_tsv,
    normalize_gene_symbol,
    resolve_regulator_symbol,
    to_human_symbol,
    to_mouse_symbol,
)


def test_ortholog_bridge_covers_all_registries_and_ifibyne():
    # 1. RBP_PRIOR_REGISTRY (19)
    for sym in RBP_PRIOR_REGISTRY:
        assert to_human_symbol(sym) == sym
        assert to_mouse_symbol(sym) is not None

    # 2. resources/rbp_motifs_curated.tsv (84)
    motifs_path = Path(__file__).resolve().parents[2] / "resources" / "rbp_motifs_curated.tsv"
    motifs_df = pd.read_csv(motifs_path, sep="\t")
    motif_rbps = sorted(set(motifs_df["regulator"].astype(str)))
    assert len(motif_rbps) == 84
    for sym in motif_rbps:
        assert to_human_symbol(sym) is not None
        assert to_mouse_symbol(sym) is not None

    # 3. CPA_MACHINERY_CATALOG (42+)
    for item in CPA_MACHINERY_CATALOG:
        sym = item["symbol"]
        assert to_human_symbol(sym) is not None
        assert to_mouse_symbol(sym) is not None

    # 4. Mammary IFIBYNE panel & key markers
    ifibyne_mouse = [
        "Itgb1", "Runx1", "Lifr", "Stat3", "Stat5a", "Gfra1", "Ret", "Lif",
        "Csn2", "Trp63", "Wwox", "Deptor", "Pard3", "Epm2a", "Tpst1", "Lalba",
        "Esr1", "Pgr", "Krt14", "Krt8", "Acta2", "Elf5", "Kit", "Lgr5", "Sox9",
    ]
    for m_sym in ifibyne_mouse:
        h_sym = to_human_symbol(m_sym)
        assert h_sym is not None
        assert to_mouse_symbol(h_sym) == m_sym


def test_no_naive_upper_and_non_1to1_guards():
    # Non-1:1 / species-specific genes never fall back to naive .upper()
    assert to_human_symbol("Wap") is None
    assert to_mouse_symbol("CXCL8") is None
    assert to_mouse_symbol("OAS1") is None
    assert to_human_symbol("CompletelyFakeGene123") is None

    with pytest.raises(KeyError):
        to_human_symbol("CompletelyFakeGene123", strict=True)

    # Known aliases & Ensembl IDs (with or without version suffix)
    assert to_human_symbol("HuR") == "ELAVL1"
    assert to_mouse_symbol("HuR") == "Elavl1"
    assert to_human_symbol("ENSMUSG00000040028.12") == "ELAVL1"
    assert normalize_gene_symbol("ELAVL1", species="mouse") == "Elavl1"
    assert normalize_gene_symbol("Elavl1", species="human") == "ELAVL1"

    # Special human->mouse symbol divergences (e.g., QKI -> Qk, TF -> Trf)
    assert to_mouse_symbol("QKI") == "Qk"
    assert to_human_symbol("Qk") == "QKI"
    assert to_mouse_symbol("TF") == "Trf"

    # Regulator resolution across human/mouse/alias/Ensembl
    target_regs = list(RBP_PRIOR_REGISTRY.keys())
    assert resolve_regulator_symbol("Elavl1", target_set=target_regs) == "ELAVL1"
    assert resolve_regulator_symbol("TTP", target_set=target_regs) == "ZFP36"
    assert resolve_regulator_symbol("ENSMUSG00000031754", target_set=target_regs) == "NUDT21"


def test_load_ortholog_bridge_tsv(tmp_path: Path):
    tsv_path = tmp_path / "ortholog_bridge_mm10_hg38.tsv"
    pd.DataFrame(
        [
            {
                "human_symbol": "GENE_A",
                "mouse_symbol": "GeneA",
                "human_ensembl_id": "ENSG00000000010.2",
                "mouse_ensembl_id": "ENSMUSG00000000010.3",
                "homology_type": "one2one",
                "aliases": "AliasA",
            },
            {
                "human_symbol": "GENE_M2M",
                "mouse_symbol": "GeneM2m",
                "human_ensembl_id": "ENSG00000000020",
                "mouse_ensembl_id": "ENSMUSG00000000020",
                "homology_type": "many2many",
                "aliases": "",
            },
        ]
    ).to_csv(tsv_path, sep="\t", index=False)

    bridge = load_ortholog_bridge_tsv(tsv_path)
    assert bridge.to_human_symbol("GeneA") == "GENE_A"
    assert bridge.to_mouse_symbol("AliasA") == "GeneA"
    assert bridge.to_human_symbol("ENSMUSG00000000010") == "GENE_A"
    # many2many must not map 1:1 across species
    assert bridge.to_human_symbol("GeneM2m") is None


def test_rbp_prior_registry_ensembl_ids_match_ortholog_bridge():
    from utrnnet.priors.orthologs import get_default_ortholog_bridge

    bridge = get_default_ortholog_bridge()
    for sym, rec in RBP_PRIOR_REGISTRY.items():
        assert bridge.to_human_ensembl_id(sym) == rec.ensembl_id_human, f"{sym} human Ensembl mismatch"
        assert bridge.to_mouse_ensembl_id(sym) == rec.ensembl_id_mouse, f"{sym} mouse Ensembl mismatch"


def test_ambiguous_ortholog_aliases_blocked_and_phase1_tsv_schema(tmp_path: Path):
    from utrnnet.priors.orthologs import OrthologBridge, OrthologRecord

    conflict_bridge = OrthologBridge(
        [
            OrthologRecord(
                human_symbol="GENE_A",
                mouse_symbol="MouseA",
                human_ensembl_id="ENSG00000000101",
                mouse_ensembl_id="ENSMUSG00000000101",
                homology_type="one2one",
                aliases=("AliasConf",),
            ),
            OrthologRecord(
                human_symbol="GENE_A",
                mouse_symbol="MouseB",
                human_ensembl_id="ENSG00000000101",
                mouse_ensembl_id="ENSMUSG00000000102",
                homology_type="one2one",
            ),
        ]
    )
    assert conflict_bridge.is_ambiguous("GENE_A") is True
    assert conflict_bridge.is_ambiguous("AliasConf") is True
    assert conflict_bridge.to_mouse_symbol("AliasConf") is None
    assert conflict_bridge.to_human_symbol("AliasConf") is None

    phase1_tsv = tmp_path / "phase1_orthologs.tsv"
    pd.DataFrame(
        [
            {
                "ensembl_id_mouse": "ENSMUSG00000025408",
                "mouse_symbol": "Ddit3",
                "h5ad_var_name": "Ddit3",
                "human_symbol": "DDIT3",
                "ensembl_id_human": "ENSG00000175197",
                "ortholog_status": "1to1_mgi",
            },
            {
                "ensembl_id_mouse": "ENSMUSG00000116429",
                "mouse_symbol": "Ddit3",
                "h5ad_var_name": "Ddit3-1",
                "human_symbol": "",
                "ensembl_id_human": "",
                "ortholog_status": "many_to_many_ambiguous",
            },
            {
                "ensembl_id_mouse": "ENSMUSG00000102693",
                "mouse_symbol": "4933401J01Rik",
                "h5ad_var_name": "4933401J01Rik",
                "human_symbol": "",
                "ensembl_id_human": "",
                "ortholog_status": "mouse_only_no_human_ortholog",
            },
        ]
    ).to_csv(phase1_tsv, sep="\t", index=False)

    tsv_bridge = load_ortholog_bridge_tsv(phase1_tsv)
    assert tsv_bridge.to_human_symbol("Ddit3") == "DDIT3"
    assert tsv_bridge.to_human_symbol("ENSMUSG00000025408") == "DDIT3"
    assert tsv_bridge.to_human_symbol("Ddit3-1") is None
    assert tsv_bridge.to_human_symbol("ENSMUSG00000116429") is None
    assert tsv_bridge.to_human_symbol("4933401J01Rik") is None

    # 1. Identical normalized records merge aliases instead of discarding later rows
    merged_bridge = OrthologBridge(
        [
            OrthologRecord(
                human_symbol="MERGE_G",
                mouse_symbol="MergeG",
                human_ensembl_id="ENSG00000000201",
                mouse_ensembl_id="ENSMUSG00000000201",
                homology_type="one2one",
            ),
            OrthologRecord(
                human_symbol="MERGE_G",
                mouse_symbol="MergeG",
                human_ensembl_id="ENSG00000000201.4",
                mouse_ensembl_id="ENSMUSG00000000201.2",
                homology_type="one2one",
                aliases=("AliasMerge",),
            ),
        ]
    )
    assert merged_bridge.to_human_symbol("AliasMerge") == "MERGE_G"

    # 2. Repeated case-variant aliases within the same record must not self-conflict
    self_alias_bridge = OrthologBridge(
        [
            OrthologRecord(
                human_symbol="SELF_G",
                mouse_symbol="SelfG",
                human_ensembl_id="ENSG00000000301",
                mouse_ensembl_id="ENSMUSG00000000301",
                homology_type="one2one",
                aliases=("AliasSame", "aliassame"),
            )
        ]
    )
    assert self_alias_bridge.is_ambiguous("SelfG") is False
    assert self_alias_bridge.to_human_symbol("AliasSame") == "SELF_G"
    assert self_alias_bridge.to_mouse_symbol("SELF_G") == "SelfG"

    # 3. Non-1:1 case-only symbols: exact match resolves intended species; wrong case or ambiguous fails closed
    case_m2m_bridge = OrthologBridge(
        [
            OrthologRecord(
                human_symbol="GENE",
                mouse_symbol="Gene",
                human_ensembl_id="ENSG00000000401",
                mouse_ensembl_id="ENSMUSG00000000401",
                homology_type="many2many",
            )
        ]
    )
    assert case_m2m_bridge.to_human_symbol("GENE") == "GENE"
    assert case_m2m_bridge.to_human_symbol("Gene") is None
    assert case_m2m_bridge.to_human_symbol("gene") is None
    assert case_m2m_bridge.to_mouse_symbol("Gene") == "Gene"
    assert case_m2m_bridge.to_mouse_symbol("GENE") is None
