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
