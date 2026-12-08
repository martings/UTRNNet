"""Deterministic `mm10 <-> hg38` ortholog bridge with bijective symbol and Ensembl normalization.

Covers 100% of:
1. `RBP_PRIOR_REGISTRY` (19 core regulatory RBPs in `utrnnet.priors.catalog`),
2. `resources/rbp_motifs_curated.tsv` (84 curated RBPs),
3. `CPA_MACHINERY_CATALOG` (43 canonical CPA & splicing-APA factors in `scpolaseq_utrnet.cpa`),
4. Murine mammary IFIBYNE panel & epithelial/niche marker genes (`Itgb1`, `Runx1`, `Lifr`,
   `Stat3`, `Stat5a`, `Gfra1`, `Ret`, `Lif`, `Csn2`, `Wap`, `Trp63`, `Wwox`, `Deptor`,
   `Pard3`, `Epm2a`, `Tpst1`, `Lalba`, `Esr1`, `Pgr`, `Krt14`, `Krt8`, `Acta2`, `Elf5`,
   `Kit`, `Lgr5`, `Sox9`),
5. `DEFAULT_PRIOR_GENES`, `REFERENCE_FUNCTIONAL_PROGRAMS`, and `MAMMARY_EPITHELIAL_PROGRAMS`.

All Ensembl IDs and symbols are cross-checked against `GRCh38` (`gencode.v44.gtf`) and
`GRCm38` (`genes.gtf`). Non-1:1, species-specific (e.g., mouse `Wap`, human `CXCL8`/`IFI6`,
many-to-many `OAS1`), unknown, or ambiguous symbols never fall back to naive `.upper()`
guesswork.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal
import pandas as pd


HomologyType = Literal["one2one", "mouse_only", "human_only", "many2many", "ambiguous"]

_HUMAN_SPECIES_KEYS = frozenset(
    {"human", "hg38", "grch38", "hsapiens", "homo_sapiens", "homo sapiens", "hsa", "9606"}
)
_MOUSE_SPECIES_KEYS = frozenset(
    {"mouse", "mm10", "grcm38", "mmusculus", "mus_musculus", "mus musculus", "mmu", "10090"}
)


@dataclass(frozen=True)
class OrthologRecord:
    """Verified cross-species symbol and Ensembl ID record between human (`GRCh38`) and mouse (`GRCm38`)."""

    human_symbol: str | None
    mouse_symbol: str | None
    human_ensembl_id: str | None
    mouse_ensembl_id: str | None
    homology_type: HomologyType = "one2one"
    aliases: tuple[str, ...] = ()


# Verified against /mnt/ref/genomes/GRCh38/genes.gtf (GENCODE v44) and
# /mnt/ref/genomes/GRCm38/genes.gtf (GENCODE vM25 / MGI).
# Format: (human_symbol, mouse_symbol, human_ensembl_id, mouse_ensembl_id, homology_type)
_CURATED_RAW_RECORDS: tuple[tuple[str | None, str | None, str | None, str | None, HomologyType], ...] = (
    ("ACTA2", "Acta2", "ENSG00000107796", "ENSMUSG00000035783", "one2one"),
    ("ACTB", "Actb", "ENSG00000075624", "ENSMUSG00000029580", "one2one"),
    ("AREG", "Areg", "ENSG00000109321", "ENSMUSG00000029378", "one2one"),
    ("ATF4", "Atf4", "ENSG00000128272", "ENSMUSG00000042406", "one2one"),
    ("AURKA", "Aurka", "ENSG00000087586", "ENSMUSG00000027496", "one2one"),
    ("BTN1A1", "Btn1a1", "ENSG00000124557", "ENSMUSG00000000706", "one2one"),
    ("BUB1", "Bub1", "ENSG00000169679", "ENSMUSG00000027379", "one2one"),
    ("CALR", "Calr", "ENSG00000179218", "ENSMUSG00000003814", "one2one"),
    ("CCL2", "Ccl2", "ENSG00000108691", "ENSMUSG00000035385", "one2one"),
    ("CCL3", "Ccl3", "ENSG00000277632", "ENSMUSG00000000982", "one2one"),
    ("CCL4", "Ccl4", "ENSG00000275302", "ENSMUSG00000018930", "one2one"),
    ("CCNA2", "Ccna2", "ENSG00000145386", "ENSMUSG00000027715", "one2one"),
    ("CCNB1", "Ccnb1", "ENSG00000134057", "ENSMUSG00000041431", "one2one"),
    ("CCND1", "Ccnd1", "ENSG00000110092", "ENSMUSG00000070348", "one2one"),
    ("CD14", "Cd14", "ENSG00000170458", "ENSMUSG00000051439", "one2one"),
    ("CDH1", "Cdh1", "ENSG00000039068", "ENSMUSG00000000303", "one2one"),
    ("CDK1", "Cdk1", "ENSG00000170312", "ENSMUSG00000019942", "one2one"),
    ("CDK2", "Cdk2", "ENSG00000123374", "ENSMUSG00000025358", "one2one"),
    ("CDK4", "Cdk4", "ENSG00000135446", "ENSMUSG00000006728", "one2one"),
    ("CELF1", "Celf1", "ENSG00000149187", "ENSMUSG00000005506", "one2one"),
    ("CELF2", "Celf2", "ENSG00000048740", "ENSMUSG00000002107", "one2one"),
    ("CIRBP", "Cirbp", "ENSG00000099622", "ENSMUSG00000045193", "one2one"),
    ("CLP1", "Clp1", "ENSG00000172409", "ENSMUSG00000027079", "one2one"),
    ("CNN1", "Cnn1", "ENSG00000130176", "ENSMUSG00000001349", "one2one"),
    ("CNOT4", "Cnot4", "ENSG00000080802", "ENSMUSG00000038784", "one2one"),
    ("COL1A1", "Col1a1", "ENSG00000108821", "ENSMUSG00000001506", "one2one"),
    ("CORO1B", "Coro1b", "ENSG00000172725", "ENSMUSG00000024835", "one2one"),
    ("CPEB1", "Cpeb1", "ENSG00000214575", "ENSMUSG00000025586", "one2one"),
    ("CPEB4", "Cpeb4", "ENSG00000113742", "ENSMUSG00000020300", "one2one"),
    ("CPSF1", "Cpsf1", "ENSG00000071894", "ENSMUSG00000034022", "one2one"),
    ("CPSF2", "Cpsf2", "ENSG00000165934", "ENSMUSG00000041781", "one2one"),
    ("CPSF3", "Cpsf3", "ENSG00000119203", "ENSMUSG00000054309", "one2one"),
    ("CPSF4", "Cpsf4", "ENSG00000160917", "ENSMUSG00000029625", "one2one"),
    ("CPSF6", "Cpsf6", "ENSG00000111605", "ENSMUSG00000055531", "one2one"),
    ("CPSF7", "Cpsf7", "ENSG00000149532", "ENSMUSG00000034820", "one2one"),
    ("CSN2", "Csn2", "ENSG00000135222", "ENSMUSG00000063157", "one2one"),
    ("CSN3", "Csn3", "ENSG00000171209", "ENSMUSG00000001622", "one2one"),
    ("CSTF1", "Cstf1", "ENSG00000101138", "ENSMUSG00000027498", "one2one"),
    ("CSTF2", "Cstf2", "ENSG00000101811", "ENSMUSG00000031256", "one2one"),
    ("CSTF2T", "Cstf2t", "ENSG00000177613", "ENSMUSG00000053536", "one2one"),
    ("CSTF3", "Cstf3", "ENSG00000176102", "ENSMUSG00000027176", "one2one"),
    ("CXCL8", None, "ENSG00000169429", None, "human_only"),
    ("DAZAP1", "Dazap1", "ENSG00000071626", "ENSMUSG00000069565", "one2one"),
    ("DDIT3", "Ddit3", "ENSG00000175197", "ENSMUSG00000025408", "one2one"),
    ("DDX3X", "Ddx3x", "ENSG00000215301", "ENSMUSG00000000787", "one2one"),
    ("DDX6", "Ddx6", "ENSG00000110367", "ENSMUSG00000032097", "one2one"),
    ("DEPTOR", "Deptor", "ENSG00000155792", "ENSMUSG00000022419", "one2one"),
    ("EIF2AK3", "Eif2ak3", "ENSG00000172071", "ENSMUSG00000031668", "one2one"),
    ("ELAVL1", "Elavl1", "ENSG00000066044", "ENSMUSG00000040028", "one2one"),
    ("ELAVL2", "Elavl2", "ENSG00000107105", "ENSMUSG00000008489", "one2one"),
    ("ELAVL3", "Elavl3", "ENSG00000196361", "ENSMUSG00000003410", "one2one"),
    ("ELAVL4", "Elavl4", "ENSG00000162374", "ENSMUSG00000028546", "one2one"),
    ("ELF5", "Elf5", "ENSG00000135374", "ENSMUSG00000027186", "one2one"),
    ("EPM2A", "Epm2a", "ENSG00000112425", "ENSMUSG00000055493", "one2one"),
    ("ERN1", "Ern1", "ENSG00000178607", "ENSMUSG00000020715", "one2one"),
    ("ESR1", "Esr1", "ENSG00000091831", "ENSMUSG00000019768", "one2one"),
    ("ESRP1", "Esrp1", "ENSG00000104413", "ENSMUSG00000040728", "one2one"),
    ("ESRP2", "Esrp2", "ENSG00000103067", "ENSMUSG00000084128", "one2one"),
    ("FIP1L1", "Fip1l1", "ENSG00000145216", "ENSMUSG00000029227", "one2one"),
    ("FMR1", "Fmr1", "ENSG00000102081", "ENSMUSG00000000838", "one2one"),
    ("FOS", "Fos", "ENSG00000170345", "ENSMUSG00000021250", "one2one"),
    ("FOXA1", "Foxa1", "ENSG00000129514", "ENSMUSG00000035451", "one2one"),
    ("FUS", "Fus", "ENSG00000089280", "ENSMUSG00000030795", "one2one"),
    ("FXR1", "Fxr1", "ENSG00000114416", "ENSMUSG00000027680", "one2one"),
    ("FXR2", "Fxr2", "ENSG00000129245", "ENSMUSG00000018765", "one2one"),
    ("GATA3", "Gata3", "ENSG00000107485", "ENSMUSG00000015619", "one2one"),
    ("GFRA1", "Gfra1", "ENSG00000151892", "ENSMUSG00000025089", "one2one"),
    ("HNRNPA1", "Hnrnpa1", "ENSG00000135486", "ENSMUSG00000046434", "one2one"),
    ("HNRNPA2B1", "Hnrnpa2b1", "ENSG00000122566", "ENSMUSG00000004980", "one2one"),
    ("HNRNPC", "Hnrnpc", "ENSG00000092199", "ENSMUSG00000060373", "one2one"),
    ("HNRNPD", "Hnrnpd", "ENSG00000138668", "ENSMUSG00000000568", "one2one"),
    ("HNRNPF", "Hnrnpf", "ENSG00000169813", "ENSMUSG00000042079", "one2one"),
    ("HNRNPH1", "Hnrnph1", "ENSG00000169045", "ENSMUSG00000007850", "one2one"),
    ("HNRNPH2", "Hnrnph2", "ENSG00000126945", "ENSMUSG00000045427", "one2one"),
    ("HNRNPK", "Hnrnpk", "ENSG00000165119", "ENSMUSG00000021546", "one2one"),
    ("HNRNPL", "Hnrnpl", "ENSG00000104824", "ENSMUSG00000015165", "one2one"),
    ("HNRNPM", "Hnrnpm", "ENSG00000099783", "ENSMUSG00000059208", "one2one"),
    ("HNRNPU", "Hnrnpu", "ENSG00000153187", "ENSMUSG00000039630", "one2one"),
    ("HSP90AA1", "Hsp90aa1", "ENSG00000080824", "ENSMUSG00000021270", "one2one"),
    ("HSPA1A", "Hspa1a", "ENSG00000204389", "ENSMUSG00000091971", "one2one"),
    ("HSPA5", "Hspa5", "ENSG00000044574", "ENSMUSG00000026864", "one2one"),
    ("HSPB1", "Hspb1", "ENSG00000106211", "ENSMUSG00000004951", "one2one"),
    ("IFI35", "Ifi35", "ENSG00000068079", "ENSMUSG00000010358", "one2one"),
    ("IFI6", None, "ENSG00000126709", None, "human_only"),
    ("IFITM1", "Ifitm1", "ENSG00000185885", "ENSMUSG00000025491", "one2one"),
    ("IFITM2", "Ifitm2", "ENSG00000185201", "ENSMUSG00000060591", "one2one"),
    ("IFITM3", "Ifitm3", "ENSG00000142089", "ENSMUSG00000025492", "one2one"),
    ("IGF2BP1", "Igf2bp1", "ENSG00000159217", "ENSMUSG00000013415", "one2one"),
    ("IGF2BP2", "Igf2bp2", "ENSG00000073792", "ENSMUSG00000033581", "one2one"),
    ("IGF2BP3", "Igf2bp3", "ENSG00000136231", "ENSMUSG00000029814", "one2one"),
    ("IL1B", "Il1b", "ENSG00000125538", "ENSMUSG00000027398", "one2one"),
    ("IL6", "Il6", "ENSG00000136244", "ENSMUSG00000025746", "one2one"),
    ("IL6ST", "Il6st", "ENSG00000134352", "ENSMUSG00000021756", "one2one"),
    ("IRF9", "Irf9", "ENSG00000213928", "ENSMUSG00000002325", "one2one"),
    ("ISG15", "Isg15", "ENSG00000187608", "ENSMUSG00000035692", "one2one"),
    ("ISG20", "Isg20", "ENSG00000172183", "ENSMUSG00000039236", "one2one"),
    ("ITGA6", "Itga6", "ENSG00000091409", "ENSMUSG00000027111", "one2one"),
    ("ITGB1", "Itgb1", "ENSG00000150093", "ENSMUSG00000025809", "one2one"),
    ("JUN", "Jun", "ENSG00000177606", "ENSMUSG00000052684", "one2one"),
    ("KHDRBS1", "Khdrbs1", "ENSG00000121774", "ENSMUSG00000028790", "one2one"),
    ("KHSRP", "Khsrp", "ENSG00000088247", "ENSMUSG00000007670", "one2one"),
    ("KIT", "Kit", "ENSG00000157404", "ENSMUSG00000005672", "one2one"),
    ("KRT14", "Krt14", "ENSG00000186847", "ENSMUSG00000045545", "one2one"),
    ("KRT5", "Krt5", "ENSG00000186081", "ENSMUSG00000061527", "one2one"),
    ("KRT8", "Krt8", "ENSG00000170421", "ENSMUSG00000049382", "one2one"),
    ("LALBA", "Lalba", "ENSG00000167531", "ENSMUSG00000022991", "one2one"),
    ("LARP1", "Larp1", "ENSG00000155506", "ENSMUSG00000037331", "one2one"),
    ("LARP4", "Larp4", "ENSG00000161813", "ENSMUSG00000023025", "one2one"),
    ("LGR5", "Lgr5", "ENSG00000139292", "ENSMUSG00000020140", "one2one"),
    ("LIF", "Lif", "ENSG00000128342", "ENSMUSG00000034394", "one2one"),
    ("LIFR", "Lifr", "ENSG00000113594", "ENSMUSG00000054263", "one2one"),
    ("LIN28A", "Lin28a", "ENSG00000131914", "ENSMUSG00000050966", "one2one"),
    ("LIN28B", "Lin28b", "ENSG00000187772", "ENSMUSG00000063804", "one2one"),
    ("MATR3", "Matr3", "ENSG00000015479", "ENSMUSG00000037236", "one2one"),
    ("MBNL1", "Mbnl1", "ENSG00000152601", "ENSMUSG00000027763", "one2one"),
    ("MBNL2", "Mbnl2", "ENSG00000139793", "ENSMUSG00000022139", "one2one"),
    ("MEX3A", "Mex3a", "ENSG00000254726", "ENSMUSG00000074480", "one2one"),
    ("MEX3B", "Mex3b", "ENSG00000183496", "ENSMUSG00000057706", "one2one"),
    ("MFGE8", "Mfge8", "ENSG00000140545", "ENSMUSG00000030605", "one2one"),
    ("MKI67", "Mki67", "ENSG00000148773", "ENSMUSG00000031004", "one2one"),
    ("MSI1", "Msi1", "ENSG00000135097", "ENSMUSG00000054256", "one2one"),
    ("MSI2", "Msi2", "ENSG00000153944", "ENSMUSG00000069769", "one2one"),
    ("MUC15", "Muc15", "ENSG00000169550", "ENSMUSG00000050808", "one2one"),
    ("MX1", "Mx1", "ENSG00000157601", "ENSMUSG00000000386", "one2one"),
    ("MX2", "Mx2", "ENSG00000183486", "ENSMUSG00000023341", "one2one"),
    ("MYH11", "Myh11", "ENSG00000133392", "ENSMUSG00000018830", "one2one"),
    ("MYL9", "Myl9", "ENSG00000101335", "ENSMUSG00000067818", "one2one"),
    ("NFKB1", "Nfkb1", "ENSG00000109320", "ENSMUSG00000028163", "one2one"),
    ("NFKBIA", "Nfkbia", "ENSG00000100906", "ENSMUSG00000021025", "one2one"),
    ("NONO", "Nono", "ENSG00000147140", "ENSMUSG00000031311", "one2one"),
    ("NUDT21", "Nudt21", "ENSG00000167005", "ENSMUSG00000031754", "one2one"),
    ("OAS1", None, "ENSG00000089127", None, "many2many"),
    ("OAS2", "Oas2", "ENSG00000111335", "ENSMUSG00000032690", "one2one"),
    ("OXTR", "Oxtr", "ENSG00000180914", "ENSMUSG00000049112", "one2one"),
    ("PABPC1", "Pabpc1", "ENSG00000070756", "ENSMUSG00000022283", "one2one"),
    ("PABPC4", "Pabpc4", "ENSG00000090621", "ENSMUSG00000011257", "one2one"),
    ("PABPN1", "Pabpn1", "ENSG00000100836", "ENSMUSG00000022194", "one2one"),
    ("PAPOLA", "Papola", "ENSG00000090060", "ENSMUSG00000021111", "one2one"),
    ("PAPOLG", "Papolg", "ENSG00000115421", "ENSMUSG00000020273", "one2one"),
    ("PARD3", "Pard3", "ENSG00000148498", "ENSMUSG00000025812", "one2one"),
    ("PCBP1", "Pcbp1", "ENSG00000169564", "ENSMUSG00000051695", "one2one"),
    ("PCBP2", "Pcbp2", "ENSG00000197111", "ENSMUSG00000056851", "one2one"),
    ("PCF11", "Pcf11", "ENSG00000165494", "ENSMUSG00000041328", "one2one"),
    ("PCNA", "Pcna", "ENSG00000132646", "ENSMUSG00000027342", "one2one"),
    ("PECAM1", "Pecam1", "ENSG00000261371", "ENSMUSG00000020717", "one2one"),
    ("PGR", "Pgr", "ENSG00000082175", "ENSMUSG00000031870", "one2one"),
    ("PLET1", "Plet1", "ENSG00000188771", "ENSMUSG00000032068", "one2one"),
    ("POLR2A", "Polr2a", "ENSG00000181222", "ENSMUSG00000005198", "one2one"),
    ("PPP1CA", "Ppp1ca", "ENSG00000172531", "ENSMUSG00000040385", "one2one"),
    ("PPP1CB", "Ppp1cb", "ENSG00000213639", "ENSMUSG00000014956", "one2one"),
    ("PPP1CC", "Ppp1cc", "ENSG00000186298", "ENSMUSG00000004455", "one2one"),
    ("PRLR", "Prlr", "ENSG00000113494", "ENSMUSG00000005268", "one2one"),
    ("PTBP1", "Ptbp1", "ENSG00000011304", "ENSMUSG00000006498", "one2one"),
    ("PTBP2", "Ptbp2", "ENSG00000117569", "ENSMUSG00000028134", "one2one"),
    ("PTGS2", "Ptgs2", "ENSG00000073756", "ENSMUSG00000032487", "one2one"),
    ("PTPRC", "Ptprc", "ENSG00000081237", "ENSMUSG00000026395", "one2one"),
    ("PUM1", "Pum1", "ENSG00000134644", "ENSMUSG00000028580", "one2one"),
    ("PUM2", "Pum2", "ENSG00000055917", "ENSMUSG00000020594", "one2one"),
    ("QKI", "Qk", "ENSG00000112531", "ENSMUSG00000062078", "one2one"),
    ("RBBP6", "Rbbp6", "ENSG00000122257", "ENSMUSG00000030779", "one2one"),
    ("RBFOX1", "Rbfox1", "ENSG00000078328", "ENSMUSG00000008658", "one2one"),
    ("RBFOX2", "Rbfox2", "ENSG00000100320", "ENSMUSG00000033565", "one2one"),
    ("RBM15", "Rbm15", "ENSG00000162775", "ENSMUSG00000048109", "one2one"),
    ("RBM24", "Rbm24", "ENSG00000112183", "ENSMUSG00000038132", "one2one"),
    ("RBM3", "Rbm3", "ENSG00000102317", "ENSMUSG00000031167", "one2one"),
    ("RBM38", "Rbm38", "ENSG00000132819", "ENSMUSG00000027510", "one2one"),
    ("RBM47", "Rbm47", "ENSG00000163694", "ENSMUSG00000070780", "one2one"),
    ("RBM8A", "Rbm8a", "ENSG00000265241", "ENSMUSG00000038374", "one2one"),
    ("RC3H1", "Rc3h1", "ENSG00000135870", "ENSMUSG00000040423", "one2one"),
    ("RC3H2", "Rc3h2", "ENSG00000056586", "ENSMUSG00000075376", "one2one"),
    ("RELA", "Rela", "ENSG00000173039", "ENSMUSG00000024927", "one2one"),
    ("RET", "Ret", "ENSG00000165731", "ENSMUSG00000030110", "one2one"),
    ("RUNX1", "Runx1", "ENSG00000159216", "ENSMUSG00000022952", "one2one"),
    ("SAT1", "Sat1", "ENSG00000130066", "ENSMUSG00000025283", "one2one"),
    ("SCAF4", "Scaf4", "ENSG00000156304", "ENSMUSG00000022983", "one2one"),
    ("SCAF8", "Scaf8", "ENSG00000213079", "ENSMUSG00000046201", "one2one"),
    ("SFPQ", "Sfpq", "ENSG00000116560", "ENSMUSG00000028820", "one2one"),
    ("SNRNP70", "Snrnp70", "ENSG00000104852", "ENSMUSG00000063511", "one2one"),
    ("SNRPA", "Snrpa", "ENSG00000077312", "ENSMUSG00000061479", "one2one"),
    ("SOCS3", "Socs3", "ENSG00000184557", "ENSMUSG00000053113", "one2one"),
    ("SOX9", "Sox9", "ENSG00000125398", "ENSMUSG00000000567", "one2one"),
    ("SRSF1", "Srsf1", "ENSG00000136450", "ENSMUSG00000018379", "one2one"),
    ("SRSF2", "Srsf2", "ENSG00000161547", "ENSMUSG00000034120", "one2one"),
    ("SRSF3", "Srsf3", "ENSG00000112081", "ENSMUSG00000071172", "one2one"),
    ("SRSF7", "Srsf7", "ENSG00000115875", "ENSMUSG00000024097", "one2one"),
    ("STAT1", "Stat1", "ENSG00000115415", "ENSMUSG00000026104", "one2one"),
    ("STAT2", "Stat2", "ENSG00000170581", "ENSMUSG00000040033", "one2one"),
    ("STAT3", "Stat3", "ENSG00000168610", "ENSMUSG00000004040", "one2one"),
    ("STAT5A", "Stat5a", "ENSG00000126561", "ENSMUSG00000004043", "one2one"),
    ("STAT5B", "Stat5b", "ENSG00000173757", "ENSMUSG00000020919", "one2one"),
    ("STAU1", "Stau1", "ENSG00000124214", "ENSMUSG00000039536", "one2one"),
    ("STAU2", "Stau2", "ENSG00000040341", "ENSMUSG00000025920", "one2one"),
    ("SYMPK", "Sympk", "ENSG00000125755", "ENSMUSG00000023118", "one2one"),
    ("SYNCRIP", "Syncrip", "ENSG00000135316", "ENSMUSG00000032423", "one2one"),
    ("TAGLN", "Tagln", "ENSG00000149591", "ENSMUSG00000032085", "one2one"),
    ("TARDBP", "Tardbp", "ENSG00000120948", "ENSMUSG00000041459", "one2one"),
    ("TF", "Trf", "ENSG00000091513", "ENSMUSG00000032554", "one2one"),
    ("TIA1", "Tia1", "ENSG00000116001", "ENSMUSG00000071337", "one2one"),
    ("TIAL1", "Tial1", "ENSG00000151923", "ENSMUSG00000030846", "one2one"),
    ("TNF", "Tnf", "ENSG00000232810", "ENSMUSG00000024401", "one2one"),
    ("TOP2A", "Top2a", "ENSG00000131747", "ENSMUSG00000020914", "one2one"),
    ("TP63", "Trp63", "ENSG00000073282", "ENSMUSG00000022510", "one2one"),
    ("TPST1", "Tpst1", "ENSG00000169902", "ENSMUSG00000034118", "one2one"),
    ("TRA2A", "Tra2a", "ENSG00000164548", "ENSMUSG00000029817", "one2one"),
    ("TRA2B", "Tra2b", "ENSG00000136527", "ENSMUSG00000022858", "one2one"),
    ("U2AF2", "U2af2", "ENSG00000063244", "ENSMUSG00000030435", "one2one"),
    (None, "Wap", None, "ENSMUSG00000000381", "mouse_only"),
    ("WDR33", "Wdr33", "ENSG00000136709", "ENSMUSG00000024400", "one2one"),
    (None, "Wfdc18", None, "ENSMUSG00000000983", "mouse_only"),
    ("WWOX", "Wwox", "ENSG00000186153", "ENSMUSG00000004637", "one2one"),
    ("XBP1", "Xbp1", "ENSG00000100219", "ENSMUSG00000020484", "one2one"),
    ("XDH", "Xdh", "ENSG00000158125", "ENSMUSG00000024066", "one2one"),
    ("YBX1", "Ybx1", "ENSG00000065978", "ENSMUSG00000028639", "one2one"),
    ("ZC3H12A", "Zc3h12a", "ENSG00000163874", "ENSMUSG00000042677", "one2one"),
    ("ZFP36", "Zfp36", "ENSG00000128016", "ENSMUSG00000044786", "one2one"),
    ("ZFP36L1", "Zfp36l1", "ENSG00000185650", "ENSMUSG00000021127", "one2one"),
    ("ZFP36L2", "Zfp36l2", "ENSG00000152518", "ENSMUSG00000045817", "one2one"),
)

_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "ELAVL1": ("HuR",),
    "ELAVL2": ("HuB",),
    "ELAVL3": ("HuC",),
    "ELAVL4": ("HuD",),
    "ZFP36": ("TTP",),
    "ZFP36L1": ("TIS11B", "BRF1"),
    "ZFP36L2": ("TIS11D", "BRF2"),
    "KHSRP": ("KSRP",),
    "HNRNPD": ("AUF1",),
    "NUDT21": ("CFIm25", "CPSF5"),
    "CPSF6": ("CFIm68",),
    "CPSF7": ("CFIm59",),
    "CSTF2": ("CstF64", "CstF-64"),
    "SNRNP70": ("U1-70K", "U170K"),
    "SNRPA": ("U1A",),
    "U2AF2": ("U2AF65",),
    "SRSF1": ("SF2", "ASF"),
    "SRSF2": ("SC35",),
    "PTBP1": ("hnRNPI",),
    "TARDBP": ("TDP43", "TDP-43"),
    "KHDRBS1": ("SAM68",),
}

CURATED_ORTHOLOG_RECORDS: tuple[OrthologRecord, ...] = tuple(
    OrthologRecord(
        human_symbol=h_sym,
        mouse_symbol=m_sym,
        human_ensembl_id=h_id,
        mouse_ensembl_id=m_id,
        homology_type=h_type,
        aliases=_CANONICAL_ALIASES.get(h_sym, ()) if h_sym is not None else (),
    )
    for h_sym, m_sym, h_id, m_id, h_type in _CURATED_RAW_RECORDS
)


def _strip_ensembl_version(identifier: str) -> str:
    text = identifier.strip()
    if text.upper().startswith(("ENSG", "ENSMUSG")) and "." in text:
        return text.split(".", 1)[0].upper()
    if text.upper().startswith(("ENSG", "ENSMUSG")):
        return text.upper()
    return text


def _normalize_species(species: str) -> Literal["human", "mouse"]:
    key = species.strip().lower()
    if key in _HUMAN_SPECIES_KEYS:
        return "human"
    if key in _MOUSE_SPECIES_KEYS:
        return "mouse"
    raise ValueError(
        f"Unrecognized species {species!r}; expected human ('human'/'hg38'/'GRCh38') "
        f"or mouse ('mouse'/'mm10'/'GRCm38')."
    )


class OrthologBridge:
    """Deterministic `mm10 <-> hg38` bridge rejecting ambiguous or non-1:1 guesswork."""

    def __init__(self, records: Iterable[OrthologRecord]) -> None:
        deduped_by_sig: dict[tuple[str | None, str | None, str | None, str | None, str], OrthologRecord] = {}
        alias_pool_by_sig: dict[tuple[str | None, str | None, str | None, str | None, str], list[str]] = {}
        seen_alias_ci_by_sig: dict[tuple[str | None, str | None, str | None, str | None, str], set[str]] = {}
        for rec in records:
            sig = (
                rec.human_symbol,
                rec.mouse_symbol,
                _strip_ensembl_version(rec.human_ensembl_id) if rec.human_ensembl_id else None,
                _strip_ensembl_version(rec.mouse_ensembl_id) if rec.mouse_ensembl_id else None,
                rec.homology_type,
            )
            if sig not in deduped_by_sig:
                deduped_by_sig[sig] = rec
                alias_pool_by_sig[sig] = []
                seen_alias_ci_by_sig[sig] = set()
            pool = alias_pool_by_sig[sig]
            seen_ci = seen_alias_ci_by_sig[sig]
            for alias in rec.aliases:
                cleaned = alias.strip()
                aci = cleaned.upper()
                if cleaned and aci not in seen_ci:
                    seen_ci.add(aci)
                    pool.append(cleaned)
        deduped: list[OrthologRecord] = [
            OrthologRecord(
                human_symbol=rec.human_symbol,
                mouse_symbol=rec.mouse_symbol,
                human_ensembl_id=rec.human_ensembl_id,
                mouse_ensembl_id=rec.mouse_ensembl_id,
                homology_type=rec.homology_type,
                aliases=tuple(alias_pool_by_sig[sig]),
            )
            for sig, rec in deduped_by_sig.items()
        ]
        self.records: tuple[OrthologRecord, ...] = tuple(deduped)

        self._by_human_sym: dict[str, OrthologRecord] = {}
        self._by_mouse_sym: dict[str, OrthologRecord] = {}
        self._by_human_sym_ci: dict[str, OrthologRecord] = {}
        self._by_mouse_sym_ci: dict[str, OrthologRecord] = {}
        self._by_human_ens: dict[str, OrthologRecord] = {}
        self._by_mouse_ens: dict[str, OrthologRecord] = {}
        self._by_alias_ci: dict[str, OrthologRecord] = {}

        self._ambiguous_ci: set[str] = set()
        self._ambiguous_ens: set[str] = set()
        self._ambiguous_alias_ci: set[str] = set()

        for rec in self.records:
            if rec.human_symbol:
                ci = rec.human_symbol.upper()
                if rec.human_symbol in self._by_human_sym or ci in self._by_human_sym_ci:
                    self._ambiguous_ci.add(ci)
                else:
                    self._by_human_sym[rec.human_symbol] = rec
                    self._by_human_sym_ci[ci] = rec
            if rec.mouse_symbol:
                ci = rec.mouse_symbol.upper()
                if rec.mouse_symbol in self._by_mouse_sym or ci in self._by_mouse_sym_ci:
                    self._ambiguous_ci.add(ci)
                else:
                    self._by_mouse_sym[rec.mouse_symbol] = rec
                    self._by_mouse_sym_ci[ci] = rec
            if rec.human_ensembl_id:
                eid = _strip_ensembl_version(rec.human_ensembl_id)
                if eid in self._by_human_ens:
                    self._ambiguous_ens.add(eid)
                else:
                    self._by_human_ens[eid] = rec
            if rec.mouse_ensembl_id:
                eid = _strip_ensembl_version(rec.mouse_ensembl_id)
                if eid in self._by_mouse_ens:
                    self._ambiguous_ens.add(eid)
                else:
                    self._by_mouse_ens[eid] = rec
            seen_rec_aliases_ci: set[str] = set()
            for alias in rec.aliases:
                aci = alias.strip().upper()
                if not aci or aci in seen_rec_aliases_ci:
                    continue
                seen_rec_aliases_ci.add(aci)
                if aci in self._by_alias_ci:
                    if self._by_alias_ci[aci] != rec:
                        self._ambiguous_alias_ci.add(aci)
                else:
                    self._by_alias_ci[aci] = rec

        # Check cross-species case-insensitive collisions between distinct records
        for ci, h_rec in list(self._by_human_sym_ci.items()):
            m_rec = self._by_mouse_sym_ci.get(ci)
            if m_rec is not None and m_rec != h_rec:
                self._ambiguous_ci.add(ci)

        # Propagate ambiguity across any record linked to an ambiguous symbol, ID, or alias
        changed = True
        while changed:
            changed = False
            for rec in self.records:
                h_ci = rec.human_symbol.upper() if rec.human_symbol else None
                m_ci = rec.mouse_symbol.upper() if rec.mouse_symbol else None
                h_eid = _strip_ensembl_version(rec.human_ensembl_id) if rec.human_ensembl_id else None
                m_eid = _strip_ensembl_version(rec.mouse_ensembl_id) if rec.mouse_ensembl_id else None
                alias_cis = [a.strip().upper() for a in rec.aliases if a.strip()]
                if (
                    (h_ci and h_ci in self._ambiguous_ci)
                    or (m_ci and m_ci in self._ambiguous_ci)
                    or (h_eid and h_eid in self._ambiguous_ens)
                    or (m_eid and m_eid in self._ambiguous_ens)
                    or any(aci in self._ambiguous_alias_ci for aci in alias_cis)
                ):
                    if h_ci and h_ci not in self._ambiguous_ci:
                        self._ambiguous_ci.add(h_ci)
                        changed = True
                    if m_ci and m_ci not in self._ambiguous_ci:
                        self._ambiguous_ci.add(m_ci)
                        changed = True
                    if h_eid and h_eid not in self._ambiguous_ens:
                        self._ambiguous_ens.add(h_eid)
                        changed = True
                    if m_eid and m_eid not in self._ambiguous_ens:
                        self._ambiguous_ens.add(m_eid)
                        changed = True
                    for aci in alias_cis:
                        if aci not in self._ambiguous_alias_ci:
                            self._ambiguous_alias_ci.add(aci)
                            changed = True

        # Remove collided keys from positive maps so lookups fail closed
        for ci in self._ambiguous_ci:
            h_rec = self._by_human_sym_ci.pop(ci, None)
            m_rec = self._by_mouse_sym_ci.pop(ci, None)
            if h_rec and h_rec.human_symbol:
                self._by_human_sym.pop(h_rec.human_symbol, None)
            if m_rec and m_rec.mouse_symbol:
                self._by_mouse_sym.pop(m_rec.mouse_symbol, None)
        for eid in self._ambiguous_ens:
            self._by_human_ens.pop(eid, None)
            self._by_mouse_ens.pop(eid, None)
        for aci in self._ambiguous_alias_ci:
            self._by_alias_ci.pop(aci, None)

    def is_ambiguous(self, identifier: str) -> bool:
        """Return True when `identifier` has non-unique/conflicting records in this bridge."""
        token = str(identifier).strip()
        if not token:
            return False
        eid = _strip_ensembl_version(token)
        if eid in self._ambiguous_ens:
            return True
        ci = token.upper()
        if ci in self._ambiguous_ci or ci in self._ambiguous_alias_ci:
            return True
        rec = self._lookup_raw(token)
        if rec is not None and rec.homology_type in ("many2many", "ambiguous"):
            return True
        return False

    def _lookup_raw(self, identifier: str) -> OrthologRecord | None:
        token = str(identifier).strip()
        if not token:
            return None
        eid = _strip_ensembl_version(token)
        if eid in self._ambiguous_ens:
            return None
        if eid in self._by_human_ens:
            return self._by_human_ens[eid]
        if eid in self._by_mouse_ens:
            return self._by_mouse_ens[eid]

        ci = token.upper()
        if ci in self._ambiguous_ci:
            return None
        if token in self._by_human_sym:
            return self._by_human_sym[token]
        if token in self._by_mouse_sym:
            return self._by_mouse_sym[token]
        if ci in self._by_human_sym_ci:
            return self._by_human_sym_ci[ci]
        if ci in self._by_mouse_sym_ci:
            return self._by_mouse_sym_ci[ci]
        if ci not in self._ambiguous_alias_ci and ci in self._by_alias_ci:
            return self._by_alias_ci[ci]
        return None

    def lookup(self, identifier: str) -> OrthologRecord | None:
        """Look up the unique `OrthologRecord` for a symbol, Ensembl ID, or unambiguous alias."""
        return self._lookup_raw(identifier)

    def _matched_side(self, identifier: str, rec: OrthologRecord) -> Literal["human", "mouse", "alias", "ambiguous"]:
        token = str(identifier).strip()
        eid = _strip_ensembl_version(token)
        if rec.human_ensembl_id and eid == _strip_ensembl_version(rec.human_ensembl_id):
            return "human"
        if rec.mouse_ensembl_id and eid == _strip_ensembl_version(rec.mouse_ensembl_id):
            return "mouse"
        eq_h = bool(rec.human_symbol and token == rec.human_symbol)
        eq_m = bool(rec.mouse_symbol and token == rec.mouse_symbol)
        if eq_h and eq_m:
            return "ambiguous"
        if eq_h:
            return "human"
        if eq_m:
            return "mouse"
        ci = token.upper()
        ci_h = bool(rec.human_symbol and ci == rec.human_symbol.upper())
        ci_m = bool(rec.mouse_symbol and ci == rec.mouse_symbol.upper())
        if ci_h and ci_m:
            return "ambiguous"
        if ci_h:
            return "human"
        if ci_m:
            return "mouse"
        return "alias"

    def to_human_symbol(self, identifier: str, *, strict: bool = False) -> str | None:
        """Map a human or mouse gene symbol / Ensembl ID to its verified `GRCh38` human symbol."""
        token = str(identifier).strip()
        if self.is_ambiguous(token):
            rec = self._lookup_raw(token)
            # Human-side lookup of a known human symbol with many-to-many mouse homologs is still valid
            # as a human symbol itself, unless it has multiple conflicting records.
            if (
                rec is not None
                and rec.homology_type == "many2many"
                and self._matched_side(token, rec) == "human"
                and rec.human_symbol is not None
            ):
                return rec.human_symbol
            if strict:
                raise ValueError(f"Gene identifier {identifier!r} is ambiguous or non-1:1 in ortholog bridge")
            return None

        rec = self._lookup_raw(token)
        if rec is None:
            if strict:
                raise KeyError(f"Gene identifier {identifier!r} not found in mm10<->hg38 ortholog bridge")
            return None

        side = self._matched_side(token, rec)
        if side in ("mouse", "ambiguous") and rec.homology_type != "one2one":
            if strict:
                raise ValueError(
                    f"Mouse gene {identifier!r} has homology_type={rec.homology_type!r} (no 1:1 human ortholog)"
                )
            return None
        if rec.human_symbol is None:
            if strict:
                raise ValueError(
                    f"Gene {identifier!r} has homology_type={rec.homology_type!r} and no human ortholog"
                )
            return None
        return rec.human_symbol

    def to_mouse_symbol(self, identifier: str, *, strict: bool = False) -> str | None:
        """Map a human or mouse gene symbol / Ensembl ID to its verified `GRCm38` mouse symbol."""
        token = str(identifier).strip()
        if self.is_ambiguous(token):
            rec = self._lookup_raw(token)
            if (
                rec is not None
                and rec.homology_type == "many2many"
                and self._matched_side(token, rec) == "mouse"
                and rec.mouse_symbol is not None
            ):
                return rec.mouse_symbol
            if strict:
                raise ValueError(f"Gene identifier {identifier!r} is ambiguous or non-1:1 in ortholog bridge")
            return None

        rec = self._lookup_raw(token)
        if rec is None:
            if strict:
                raise KeyError(f"Gene identifier {identifier!r} not found in mm10<->hg38 ortholog bridge")
            return None

        side = self._matched_side(token, rec)
        if side in ("human", "ambiguous") and rec.homology_type != "one2one":
            if strict:
                raise ValueError(
                    f"Human gene {identifier!r} has homology_type={rec.homology_type!r} (no 1:1 mouse ortholog)"
                )
            return None
        if rec.mouse_symbol is None:
            if strict:
                raise ValueError(
                    f"Gene {identifier!r} has homology_type={rec.homology_type!r} and no mouse ortholog"
                )
            return None
        return rec.mouse_symbol

    def to_human_ensembl_id(self, identifier: str, *, strict: bool = False) -> str | None:
        """Resolve `identifier` to its verified `ENSG...` ID."""
        human_sym = self.to_human_symbol(identifier, strict=strict)
        if human_sym is None:
            return None
        rec = self._by_human_sym.get(human_sym)
        return rec.human_ensembl_id if rec is not None else None

    def to_mouse_ensembl_id(self, identifier: str, *, strict: bool = False) -> str | None:
        """Resolve `identifier` to its verified `ENSMUSG...` ID."""
        mouse_sym = self.to_mouse_symbol(identifier, strict=strict)
        if mouse_sym is None:
            return None
        rec = self._by_mouse_sym.get(mouse_sym)
        return rec.mouse_ensembl_id if rec is not None else None

    def normalize_gene_symbol(
        self,
        identifier: str,
        *,
        species: str = "human",
        strict: bool = False,
    ) -> str | None:
        """Normalize a gene symbol or Ensembl ID into canonical target-species nomenclature."""
        sp = _normalize_species(species)
        if sp == "human":
            return self.to_human_symbol(identifier, strict=strict)
        return self.to_mouse_symbol(identifier, strict=strict)

    def resolve_regulator_symbol(
        self,
        identifier: str,
        *,
        target_set: Iterable[str] | None = None,
        strict: bool = False,
    ) -> str | None:
        """Resolve a human/mouse RBP or CPA symbol/ID/alias to canonical UTRNNet regulator symbol."""
        token = str(identifier).strip()
        target_lookup = list(target_set) if target_set is not None else None
        if target_lookup is not None and token in target_lookup:
            return token

        human_sym = self.to_human_symbol(token, strict=False)
        if human_sym is not None:
            if target_lookup is None or human_sym in target_lookup:
                return human_sym
            mouse_sym = self.to_mouse_symbol(human_sym, strict=False)
            if mouse_sym is not None and mouse_sym in target_lookup:
                return mouse_sym

        if strict:
            raise KeyError(
                f"Regulator identifier {identifier!r} could not be resolved to canonical regulator symbols"
            )
        return None

    def to_dataframe(self) -> pd.DataFrame:
        """Export the ortholog bridge as a deterministic pandas DataFrame."""
        rows = [
            {
                "human_symbol": r.human_symbol,
                "mouse_symbol": r.mouse_symbol,
                "human_ensembl_id": r.human_ensembl_id,
                "mouse_ensembl_id": r.mouse_ensembl_id,
                "homology_type": r.homology_type,
                "aliases": ",".join(r.aliases),
            }
            for r in self.records
        ]
        return pd.DataFrame(rows)

    @classmethod
    def from_tsv(cls, path: Path | str) -> "OrthologBridge":
        """Load an ortholog bridge from `ortholog_bridge_mm10_hg38.tsv`, preserving non-1:1 guards."""
        df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        cols = {c.strip(): c for c in df.columns}

        def _pick(*candidates: str) -> str | None:
            for cand in candidates:
                if cand in cols:
                    return cols[cand]
            return None

        h_sym_col = _pick("human_symbol", "hgnc_symbol", "symbol_human", "gene_symbol_human", "human_gene_symbol")
        m_sym_col = _pick("mouse_symbol", "mgi_symbol", "symbol_mouse", "gene_symbol_mouse", "mouse_gene_symbol")
        m_var_col = _pick("h5ad_var_name")
        h_ens_col = _pick("human_ensembl_id", "ensembl_id_human", "human_ensembl", "ensembl_human")
        m_ens_col = _pick("mouse_ensembl_id", "ensembl_id_mouse", "mouse_ensembl", "ensembl_mouse")
        hom_col = _pick("homology_type", "orthology_type", "mapping_type", "ortholog_status")
        alias_col = _pick("aliases", "alias")

        if h_sym_col is None and m_sym_col is None:
            raise ValueError(
                f"TSV {path} must define at least one symbol column ('human_symbol' / 'mouse_symbol'); "
                f"found {list(df.columns)}"
            )

        def _clean(val: object) -> str | None:
            s = str(val).strip()
            return s if s and s.lower() not in {"na", "nan", "none", "null"} else None

        records: list[OrthologRecord] = []
        for _, row in df.iterrows():
            h_sym = _clean(row[h_sym_col]) if h_sym_col else None
            m_sym = _clean(row[m_sym_col]) if m_sym_col else None
            m_var = _clean(row[m_var_col]) if m_var_col else None
            h_ens = _strip_ensembl_version(_clean(row[h_ens_col])) if (h_ens_col and _clean(row[h_ens_col])) else None
            m_ens = _strip_ensembl_version(_clean(row[m_ens_col])) if (m_ens_col and _clean(row[m_ens_col])) else None
            raw_hom = _clean(row[hom_col]) if hom_col else None

            if raw_hom is not None:
                hom_norm = raw_hom.lower()
                if hom_norm in {"1:1", "one2one", "ortholog_one2one"} or hom_norm.startswith("1to1_"):
                    hom: HomologyType = "one2one"
                elif hom_norm in {"mouse_only", "mouse-specific"} or hom_norm.startswith("mouse_only"):
                    hom = "mouse_only"
                elif hom_norm in {"human_only", "human-specific"} or hom_norm.startswith("human_only"):
                    hom = "human_only"
                elif (
                    hom_norm in {"one2many", "many2one", "many2many", "ortholog_one2many", "ortholog_many2many", "many_to_many_ambiguous", "1tomany_unique_primary"}
                    or "many" in hom_norm
                ):
                    hom = "many2many"
                else:
                    hom = "ambiguous"
            elif h_sym and m_sym:
                hom = "one2one"
            elif m_sym and not h_sym:
                hom = "mouse_only"
            elif h_sym and not m_sym:
                hom = "human_only"
            else:
                hom = "ambiguous"

            # Disambiguate secondary GENCODE duplicate-symbol loci (e.g. Ddit3-1 alongside 1to1 Ddit3)
            if hom != "one2one" and h_sym is None and m_var is not None and m_sym is not None and m_var != m_sym:
                m_sym = m_var

            aliases: tuple[str, ...] = ()
            if alias_col:
                raw_alias = _clean(row[alias_col])
                if raw_alias:
                    aliases = tuple(
                        a.strip() for a in raw_alias.replace(";", ",").split(",") if a.strip()
                    )

            records.append(
                OrthologRecord(
                    human_symbol=h_sym,
                    mouse_symbol=m_sym,
                    human_ensembl_id=h_ens,
                    mouse_ensembl_id=m_ens,
                    homology_type=hom,
                    aliases=aliases,
                )
            )
        return cls(records)


DEFAULT_ORTHOLOG_BRIDGE = OrthologBridge(CURATED_ORTHOLOG_RECORDS)


def get_default_ortholog_bridge() -> OrthologBridge:
    """Return the built-in verified `mm10 <-> hg38` ortholog bridge singleton."""
    return DEFAULT_ORTHOLOG_BRIDGE


def load_ortholog_bridge_tsv(path: Path | str) -> OrthologBridge:
    """Load an external `ortholog_bridge_mm10_hg38.tsv` file into an `OrthologBridge`."""
    return OrthologBridge.from_tsv(path)


def to_human_symbol(
    symbol_or_id: str,
    *,
    bridge: OrthologBridge | None = None,
    strict: bool = False,
) -> str | None:
    """Convert a mouse or human gene symbol/Ensembl ID to canonical `GRCh38` human symbol."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).to_human_symbol(symbol_or_id, strict=strict)


def to_mouse_symbol(
    symbol_or_id: str,
    *,
    bridge: OrthologBridge | None = None,
    strict: bool = False,
) -> str | None:
    """Convert a human or mouse gene symbol/Ensembl ID to canonical `GRCm38` mouse symbol."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).to_mouse_symbol(symbol_or_id, strict=strict)


def to_human_ensembl_id(
    symbol_or_id: str,
    *,
    bridge: OrthologBridge | None = None,
    strict: bool = False,
) -> str | None:
    """Convert a mouse or human gene symbol/Ensembl ID to verified `ENSG...` ID."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).to_human_ensembl_id(symbol_or_id, strict=strict)


def to_mouse_ensembl_id(
    symbol_or_id: str,
    *,
    bridge: OrthologBridge | None = None,
    strict: bool = False,
) -> str | None:
    """Convert a human or mouse gene symbol/Ensembl ID to verified `ENSMUSG...` ID."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).to_mouse_ensembl_id(symbol_or_id, strict=strict)


def normalize_gene_symbol(
    symbol_or_id: str,
    *,
    species: str = "human",
    bridge: OrthologBridge | None = None,
    strict: bool = False,
) -> str | None:
    """Normalize a symbol or Ensembl ID to canonical nomenclature for `species` (`human` or `mouse`)."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).normalize_gene_symbol(
        symbol_or_id, species=species, strict=strict
    )


def resolve_regulator_symbol(
    symbol_or_id: str,
    *,
    bridge: OrthologBridge | None = None,
    target_set: Iterable[str] | None = None,
    strict: bool = False,
) -> str | None:
    """Resolve an RBP or CPA regulator symbol/ID/alias to canonical UTRNNet regulator symbol."""
    return (bridge or DEFAULT_ORTHOLOG_BRIDGE).resolve_regulator_symbol(
        symbol_or_id, target_set=target_set, strict=strict
    )


__all__ = [
    "CURATED_ORTHOLOG_RECORDS",
    "DEFAULT_ORTHOLOG_BRIDGE",
    "HomologyType",
    "OrthologBridge",
    "OrthologRecord",
    "get_default_ortholog_bridge",
    "load_ortholog_bridge_tsv",
    "normalize_gene_symbol",
    "resolve_regulator_symbol",
    "to_human_ensembl_id",
    "to_human_symbol",
    "to_mouse_ensembl_id",
    "to_mouse_symbol",
]
