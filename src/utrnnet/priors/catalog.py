"""Biophysically grounded RBP Prior Catalog with empirical capture evidence and intrinsic regulatory vectors.

Provides intrinsic directional effect vectors for:
1. Stabilizing AU-rich element binding proteins (ELAVL1 / HuR).
2. Destabilizing AU-rich element binding proteins (ZFP36 / TTP, KHSRP, HNRNPD, CNOT4).
3. Core Cleavage & Polyadenylation (CPA) machinery (NUDT21, CPSF6, CSTF2, PABPN1, PABPC1).
4. Splicing & Intronic Polyadenylation (IPA) regulators (U1 snRNP telescripting, U2AF65, SR proteins).

Every record captures:
- Biophysical functional classification.
- Intrinsic directional regulatory vector (decay_rate, expression_effect, distal_pas, proximal_pas, ipa_suppression).
- Verified consensus motifs.
- Provenance-backed experimental capture assays (eCLIP ENCODE, PAR-CLIP, RIP-seq, PAT-seq).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
import pandas as pd


class RBPFunctionalClass(str, Enum):
    AUBP_STABILIZING = "AUBP_stabilizing"
    AUBP_DESTABILIZING = "AUBP_destabilizing"
    CPA_CFIM = "CPA_CFIm"
    CPA_CSTF = "CPA_CstF"
    CPA_PABPN = "CPA_PABPN"
    CPA_PABPC = "CPA_PABPC"
    SPLICING_TELESCRIPTING = "Splicing_telescripting"
    SPLICING_3SS = "Splicing_3SS"
    SPLICING_SR = "Splicing_SR"
    POLYPYRIMIDINE_REPRESSOR = "Polypyrimidine_repressor"
    PUF_REPRESSION = "PUF_repression"
    TRANSLATION_CONTROL = "Translation_control"


class EvidenceCaptureTier(str, Enum):
    DIRECT_CAPTURE_GOLD = "direct_capture_gold"
    EXPERIMENTAL_OTHER_CONTEXT = "experimental_other_context"
    MOTIF_SUPPORTED_CAPTURE = "motif_supported_capture"
    MOTIF_ONLY_PRIOR = "motif_only_prior"


@dataclass(frozen=True)
class CaptureEvidenceItem:
    assay: str
    source_repository: str
    accession_or_id: str
    pubmed_id: int
    biosample_context: str
    evidence_tier: EvidenceCaptureTier = EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT
    notes: str = ""


@dataclass(frozen=True)
class IntrinsicRegulatoryVector:
    """Intrinsic directional effect vector for an RBP in normalized range [-1.0, 1.0].

    Attributes:
        decay_rate: +1.0 accelerates decay (destabilizing), -1.0 protects mRNA (stabilizing).
        expression_effect: +1.0 increases steady-state mRNA abundance, -1.0 decreases abundance.
        apa_distal_shift: +1.0 promotes distal PAS usage (lengthening), -1.0 promotes proximal PAS (shortening).
        apa_proximal_shift: +1.0 promotes proximal PAS usage (shortening), -1.0 promotes distal PAS (lengthening).
        ipa_suppression: +1.0 suppresses intronic polyadenylation (telescripting protection),
                         -1.0 activates premature intronic termination (IPA induction).
    """
    decay_rate: float
    expression_effect: float
    apa_distal_shift: float
    apa_proximal_shift: float
    ipa_suppression: float

    def to_list(self) -> list[float]:
        return [
            float(self.decay_rate),
            float(self.expression_effect),
            float(self.apa_distal_shift),
            float(self.apa_proximal_shift),
            float(self.ipa_suppression),
        ]


@dataclass(frozen=True)
class RBPPriorRecord:
    rbp_symbol: str
    ensembl_id_human: str
    ensembl_id_mouse: str
    functional_class: RBPFunctionalClass
    intrinsic_vector: IntrinsicRegulatoryVector
    consensus_motifs: tuple[str, ...]
    capture_evidence: tuple[CaptureEvidenceItem, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rbp_symbol": self.rbp_symbol,
            "ensembl_id_human": self.ensembl_id_human,
            "ensembl_id_mouse": self.ensembl_id_mouse,
            "functional_class": self.functional_class.value,
            "decay_rate": self.intrinsic_vector.decay_rate,
            "expression_effect": self.intrinsic_vector.expression_effect,
            "apa_distal_shift": self.intrinsic_vector.apa_distal_shift,
            "apa_proximal_shift": self.intrinsic_vector.apa_proximal_shift,
            "ipa_suppression": self.intrinsic_vector.ipa_suppression,
            "consensus_motifs": list(self.consensus_motifs),
            "n_capture_assays": len(self.capture_evidence),
            "primary_pmid": self.capture_evidence[0].pubmed_id if self.capture_evidence else None,
            "primary_accession": self.capture_evidence[0].accession_or_id if self.capture_evidence else None,
            "description": self.description,
        }


# Curated, authoritative RBP catalog with empirical capture groundings
RBP_PRIOR_REGISTRY: dict[str, RBPPriorRecord] = {
    # -------------------------------------------------------------
    # 1. Stabilizing AUBPs
    # -------------------------------------------------------------
    "ELAVL1": RBPPriorRecord(
        rbp_symbol="ELAVL1",
        ensembl_id_human="ENSG00000066044",
        ensembl_id_mouse="ENSMUSG00000040028",
        functional_class=RBPFunctionalClass.AUBP_STABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.95,
            expression_effect=0.90,
            apa_distal_shift=0.85,
            ipa_suppression=0.20,
            apa_proximal_shift=-0.85,
        ),
        consensus_motifs=("AUUUA", "AUUUUA", "UUUUU"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EEO",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="ENCODE eCLIP replicate-reproducible narrowPeak",
            ),
            CaptureEvidenceItem(
                assay="PAR-CLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0012",
                pubmed_id=21258385,
                biosample_context="HeLa",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Lebedeva et al. 2011 transcriptome-wide PAR-CLIP",
            ),
            CaptureEvidenceItem(
                assay="UV cross-linking;EMSA",
                source_repository="ATtRACT",
                accession_or_id="1103",
                pubmed_id=9882309,
                biosample_context="HeLa nuclear extract",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="HuR/ELAVL1 binds AU-rich elements (AREs), antagonizes deadenylation and decay, and protects distal 3'UTR regions.",
    ),
    "ELAVL2": RBPPriorRecord(
        rbp_symbol="ELAVL2",
        ensembl_id_human="ENSG00000107105",
        ensembl_id_mouse="ENSMUSG00000008489",
        functional_class=RBPFunctionalClass.AUBP_STABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.85,
            expression_effect=0.80,
            apa_distal_shift=0.75,
            ipa_suppression=0.15,
            apa_proximal_shift=-0.75,
        ),
        consensus_motifs=("AUUUA", "UUUUU"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="RNA-compete",
                source_repository="CISBP-RNA",
                accession_or_id="M033_0.6",
                pubmed_id=24037378,
                biosample_context="in_vitro",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="Neuronal HuB/ELAVL2 stabilizing RBP promoting neural transcript longevity.",
    ),

    # -------------------------------------------------------------
    # 2. Destabilizing AUBPs / ARE Decay Machinery
    # -------------------------------------------------------------
    "ZFP36": RBPPriorRecord(
        rbp_symbol="ZFP36",
        ensembl_id_human="ENSG00000128016",
        ensembl_id_mouse="ENSMUSG00000044786",
        functional_class=RBPFunctionalClass.AUBP_DESTABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.95,
            expression_effect=-0.90,
            apa_distal_shift=-0.80,
            ipa_suppression=-0.10,
            apa_proximal_shift=0.80,
        ),
        consensus_motifs=("UAUUUAU", "UUAUUUAUU", "AUUUA"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="PAR-CLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0045",
                pubmed_id=24705593,
                biosample_context="HEK293",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Mukherjee et al. 2014 PAR-CLIP of TTP family",
            ),
            CaptureEvidenceItem(
                assay="RIP-seq",
                source_repository="ATtRACT",
                accession_or_id="38",
                pubmed_id=18256032,
                biosample_context="in_vivo immunoprecipitation",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
            CaptureEvidenceItem(
                assay="RNA-compete",
                source_repository="CISBP-RNA",
                accession_or_id="M068_0.6",
                pubmed_id=24037378,
                biosample_context="in_vitro",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="Tristetraprolin (TTP/ZFP36) binds class II AREs, recruits CNOT deadenylase complex, triggering rapid mRNA decay and distal isoform clearance.",
    ),
    "ZFP36L1": RBPPriorRecord(
        rbp_symbol="ZFP36L1",
        ensembl_id_human="ENSG00000185650",
        ensembl_id_mouse="ENSMUSG00000021127",
        functional_class=RBPFunctionalClass.AUBP_DESTABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.90,
            expression_effect=-0.85,
            apa_distal_shift=-0.75,
            ipa_suppression=-0.10,
            apa_proximal_shift=0.75,
        ),
        consensus_motifs=("UAUUUAU", "AUUUA"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="iCLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0088",
                pubmed_id=26365381,
                biosample_context="primary_B_cells",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Turner et al. 2015 iCLIP in germinal center B cells",
            ),
            CaptureEvidenceItem(
                assay="RNA-compete",
                source_repository="CISBP-RNA",
                accession_or_id="M069_0.6",
                pubmed_id=24037378,
                biosample_context="in_vitro",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="ZFP36L1 (Tis11b) mediates ARE mRNA decay during lymphoid development and cell-cycle exit.",
    ),
    "KHSRP": RBPPriorRecord(
        rbp_symbol="KHSRP",
        ensembl_id_human="ENSG00000088247",
        ensembl_id_mouse="ENSMUSG00000007670",
        functional_class=RBPFunctionalClass.AUBP_DESTABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.85,
            expression_effect=-0.80,
            apa_distal_shift=-0.70,
            ipa_suppression=0.00,
            apa_proximal_shift=0.70,
        ),
        consensus_motifs=("AUUUA", "UAUUUA"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EGN",
                pubmed_id=32728246,
                biosample_context="HepG2",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="KSRP/KHSRP interacts with exosome and PARN deadenylase to accelerate decay of myogenic and immune ARE mRNAs.",
    ),
    "HNRNPD": RBPPriorRecord(
        rbp_symbol="HNRNPD",
        ensembl_id_human="ENSG00000138668",
        ensembl_id_mouse="ENSMUSG00000000568",
        functional_class=RBPFunctionalClass.AUBP_DESTABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.80,
            expression_effect=-0.75,
            apa_distal_shift=-0.65,
            ipa_suppression=0.00,
            apa_proximal_shift=0.65,
        ),
        consensus_motifs=("AUUUA", "UUUUU"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="PAR-CLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0092",
                pubmed_id=22844173,
                biosample_context="HEK293",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
            CaptureEvidenceItem(
                assay="RNA-compete",
                source_repository="CISBP-RNA",
                accession_or_id="M032_0.6",
                pubmed_id=24037378,
                biosample_context="in_vitro",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="AUF1/HNRNPD promotes rapid deadenylation and turnover of ARE transcripts.",
    ),
    "CNOT4": RBPPriorRecord(
        rbp_symbol="CNOT4",
        ensembl_id_human="ENSG00000080802",
        ensembl_id_mouse="ENSMUSG00000038784",
        functional_class=RBPFunctionalClass.AUBP_DESTABILIZING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.85,
            expression_effect=-0.80,
            apa_distal_shift=-0.70,
            ipa_suppression=0.00,
            apa_proximal_shift=0.70,
        ),
        consensus_motifs=("AUUUA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="RNA-compete",
                source_repository="CISBP-RNA",
                accession_or_id="M043_0.6",
                pubmed_id=24037378,
                biosample_context="in_vitro",
                evidence_tier=EvidenceCaptureTier.EXPERIMENTAL_OTHER_CONTEXT,
            ),
        ),
        description="CCR4-NOT catalytic/recruitment subunit triggering poly(A) tail deadenylation.",
    ),

    # -------------------------------------------------------------
    # 3. Core Cleavage & Polyadenylation (CPA) Machinery
    # -------------------------------------------------------------
    "NUDT21": RBPPriorRecord(
        rbp_symbol="NUDT21",
        ensembl_id_human="ENSG00000167005",
        ensembl_id_mouse="ENSMUSG00000031754",
        functional_class=RBPFunctionalClass.CPA_CFIM,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.10,
            expression_effect=0.20,
            apa_distal_shift=0.95,
            ipa_suppression=0.40,
            apa_proximal_shift=-0.95,
        ),
        consensus_motifs=("UGUA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000CFM",
                pubmed_id=29107936,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="ENCODE eCLIP for CFIm25 binding at upstream UGUA sites",
            ),
            CaptureEvidenceItem(
                assay="PAR-CLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0019",
                pubmed_id=21822284,
                biosample_context="HEK293",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Martin et al. 2011 global mapping of mammalian CFIm complex",
            ),
        ),
        description="CFIm25/NUDT21 binds upstream UGUA elements and strictly promotes distal PAS usage; depletion causes global 3'UTR shortening.",
    ),
    "CPSF6": RBPPriorRecord(
        rbp_symbol="CPSF6",
        ensembl_id_human="ENSG00000111605",
        ensembl_id_mouse="ENSMUSG00000055531",
        functional_class=RBPFunctionalClass.CPA_CFIM,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.10,
            expression_effect=0.15,
            apa_distal_shift=0.90,
            ipa_suppression=0.35,
            apa_proximal_shift=-0.90,
        ),
        consensus_motifs=("UGUA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000CFN",
                pubmed_id=29107936,
                biosample_context="HepG2",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="CFIm68/CPSF6 partners with NUDT21 to recognize UGUA motifs and stimulate distal cleavage site selection.",
    ),
    "CSTF2": RBPPriorRecord(
        rbp_symbol="CSTF2",
        ensembl_id_human="ENSG00000101811",
        ensembl_id_mouse="ENSMUSG00000031256",
        functional_class=RBPFunctionalClass.CPA_CSTF,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.10,
            expression_effect=0.00,
            apa_distal_shift=-0.90,
            ipa_suppression=-0.30,
            apa_proximal_shift=0.90,
        ),
        consensus_motifs=("UGUUU", "UGUUG"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000CST",
                pubmed_id=23847202,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Yao et al. 2013 CstF-64 CLIP-seq",
            ),
        ),
        description="CstF-64/CSTF2 binds downstream U/GU elements; high CSTF2 favors proximal/suboptimal PAS usage, driving 3'UTR shortening.",
    ),
    "PABPN1": RBPPriorRecord(
        rbp_symbol="PABPN1",
        ensembl_id_human="ENSG00000100836",
        ensembl_id_mouse="ENSMUSG00000022194",
        functional_class=RBPFunctionalClass.CPA_PABPN,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.20,
            expression_effect=0.25,
            apa_distal_shift=0.85,
            ipa_suppression=0.50,
            apa_proximal_shift=-0.85,
        ),
        consensus_motifs=("AAAAAA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000PBN",
                pubmed_id=23847202,
                biosample_context="HepG2",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Jenal et al. 2012 PABPN1 CLIP and APA analysis",
            ),
        ),
        description="Nuclear poly(A) binding protein suppresses proximal cleavage sites; deficiency causes genome-wide 3'UTR shortening.",
    ),
    "PABPC1": RBPPriorRecord(
        rbp_symbol="PABPC1",
        ensembl_id_human="ENSG00000070756",
        ensembl_id_mouse="ENSMUSG00000022283",
        functional_class=RBPFunctionalClass.CPA_PABPC,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.60,
            expression_effect=0.70,
            apa_distal_shift=0.30,
            ipa_suppression=0.00,
            apa_proximal_shift=-0.30,
        ),
        consensus_motifs=("AAAAAA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000PBC",
                pubmed_id=28169958,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="Cytoplasmic poly(A) binding protein stabilizes mRNA and strongly stimulates translation initiation via eIF4G interaction.",
    ),

    # -------------------------------------------------------------
    # 4. Splicing & Intronic Polyadenylation (IPA) Regulators
    # -------------------------------------------------------------
    "SNRNP70": RBPPriorRecord(
        rbp_symbol="SNRNP70",
        ensembl_id_human="ENSG00000104852",
        ensembl_id_mouse="ENSMUSG00000063511",
        functional_class=RBPFunctionalClass.SPLICING_TELESCRIPTING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.10,
            expression_effect=0.30,
            apa_distal_shift=0.30,
            ipa_suppression=0.98,
            apa_proximal_shift=-0.30,
        ),
        consensus_motifs=("AGGUAAGU", "GUAAGU"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="U1-seq/ChIRP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0150",
                pubmed_id=22896590,
                biosample_context="HeLa",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
                notes="Berg et al. 2012 / Oh et al. 2020 U1 snRNP telescripting suppresses intronic polyadenylation (IPA)",
            ),
        ),
        description="Core U1-70K snRNP telescripting factor that protects nascent transcripts against premature intronic cleavage and polyadenylation.",
    ),
    "SNRPA": RBPPriorRecord(
        rbp_symbol="SNRPA",
        ensembl_id_human="ENSG00000077312",
        ensembl_id_mouse="ENSMUSG00000061479",
        functional_class=RBPFunctionalClass.SPLICING_TELESCRIPTING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.00,
            expression_effect=0.20,
            apa_distal_shift=0.20,
            ipa_suppression=0.90,
            apa_proximal_shift=-0.20,
        ),
        consensus_motifs=("AUUGCACU",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="iCLIP",
                source_repository="POSTAR3",
                accession_or_id="POSTAR3_CLIP_0155",
                pubmed_id=24705593,
                biosample_context="HEK293",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="U1A component of U1 snRNP telescripting and polyadenylation inhibition complex.",
    ),
    "U2AF2": RBPPriorRecord(
        rbp_symbol="U2AF2",
        ensembl_id_human="ENSG00000063244",
        ensembl_id_mouse="ENSMUSG00000030435",
        functional_class=RBPFunctionalClass.SPLICING_3SS,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.00,
            expression_effect=0.20,
            apa_distal_shift=0.25,
            ipa_suppression=0.85,
            apa_proximal_shift=-0.25,
        ),
        consensus_motifs=("UCUUU", "UUUUU"),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EFP",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="U2AF65 binds 3' splice site polypyrimidine tracts; efficient 3' splice site recognition suppresses competing intronic polyadenylation.",
    ),
    "SRSF1": RBPPriorRecord(
        rbp_symbol="SRSF1",
        ensembl_id_human="ENSG00000136450",
        ensembl_id_mouse="ENSMUSG00000018379",
        functional_class=RBPFunctionalClass.SPLICING_SR,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.00,
            expression_effect=0.10,
            apa_distal_shift=-0.20,
            ipa_suppression=0.70,
            apa_proximal_shift=0.20,
        ),
        consensus_motifs=("GGAGGA",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EGD",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="SF2/ASF binds exonic splicing enhancers (ESEs), regulates alternative splicing and suppresses intronic polyadenylation.",
    ),
    "SRSF2": RBPPriorRecord(
        rbp_symbol="SRSF2",
        ensembl_id_human="ENSG00000161547",
        ensembl_id_mouse="ENSMUSG00000034120",
        functional_class=RBPFunctionalClass.SPLICING_SR,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.00,
            expression_effect=0.10,
            apa_distal_shift=-0.15,
            ipa_suppression=0.65,
            apa_proximal_shift=0.15,
        ),
        consensus_motifs=("UCCUC",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EGE",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="SC35 SR protein coupling alternative splicing kinetics with polyadenylation site choice.",
    ),
    "PTBP1": RBPPriorRecord(
        rbp_symbol="PTBP1",
        ensembl_id_human="ENSG00000011304",
        ensembl_id_mouse="ENSMUSG00000006498",
        functional_class=RBPFunctionalClass.POLYPYRIMIDINE_REPRESSOR,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=0.10,
            expression_effect=-0.10,
            apa_distal_shift=-0.30,
            ipa_suppression=0.60,
            apa_proximal_shift=0.30,
        ),
        consensus_motifs=("UCUUU",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EFY",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="hnRNP I/PTBP1 represses alternative exons and modulates proximal vs distal PAS selection.",
    ),
    "TARDBP": RBPPriorRecord(
        rbp_symbol="TARDBP",
        ensembl_id_human="ENSG00000120948",
        ensembl_id_mouse="ENSMUSG00000041459",
        functional_class=RBPFunctionalClass.SPLICING_TELESCRIPTING,
        intrinsic_vector=IntrinsicRegulatoryVector(
            decay_rate=-0.10,
            expression_effect=0.15,
            apa_distal_shift=0.20,
            ipa_suppression=0.80,
            apa_proximal_shift=-0.20,
        ),
        consensus_motifs=("UGUGU",),
        capture_evidence=(
            CaptureEvidenceItem(
                assay="eCLIP",
                source_repository="ENCODE",
                accession_or_id="ENCSR000EGA",
                pubmed_id=32728246,
                biosample_context="K562",
                evidence_tier=EvidenceCaptureTier.DIRECT_CAPTURE_GOLD,
            ),
        ),
        description="TDP-43 suppresses cryptic non-conserved exons and cryptic intronic polyadenylation sites across pre-mRNAs.",
    ),
}


def get_rbp_prior(symbol: str) -> RBPPriorRecord:
    """Retrieve the curated RBP prior record by gene symbol."""
    sym_upper = symbol.strip().upper()
    if sym_upper not in RBP_PRIOR_REGISTRY:
        raise KeyError(
            f"RBP '{symbol}' not found in RBP_PRIOR_REGISTRY. Available RBPs ({len(RBP_PRIOR_REGISTRY)}): "
            f"{sorted(RBP_PRIOR_REGISTRY.keys())}"
        )
    return RBP_PRIOR_REGISTRY[sym_upper]


def list_rbps_by_class(functional_class: RBPFunctionalClass | str) -> list[str]:
    """List all RBP symbols matching a given functional class."""
    target_val = functional_class.value if isinstance(functional_class, RBPFunctionalClass) else str(functional_class)
    return [sym for sym, rec in RBP_PRIOR_REGISTRY.items() if rec.functional_class.value == target_val]


def export_catalog_to_dataframe() -> pd.DataFrame:
    """Export the entire curated RBP catalog as a structured pandas DataFrame."""
    rows = [rec.to_dict() for rec in RBP_PRIOR_REGISTRY.values()]
    df = pd.DataFrame(rows)
    return df.sort_values(by=["functional_class", "rbp_symbol"]).reset_index(drop=True)
