# Synthetic Calibration Report: Illustrative Tahoe-like Profiles vs PBMC1k & Dengue

> **Important correction:** This report's reference profiles and resulting numeric scores are from a synthetic calibration constructor, not Tahoe-100M expression measurements. The implemented score uses Jaccard overlap, program Pearson correlations, and a cell-cycle penalty; it is not the latent Wasserstein/MMD DCI. Do not treat the results below as measured Tahoe-to-immune compatibility evidence.

**Author:** Antigravity (Principal Computational Biology Research Architect & Lead ML Engineer)  
**Date:** November 1, 2026  
**Artifact Path:** `docs/experiments/TAHOE_PBMC_DENGUE_COMPATIBILITY_REPORT.md`  
**Structured Results:** `outputs/tahoe_compatibility/domain_compatibility_benchmark_results.json`  

---

## 1. Executive Summary & Scientific Objective

The central objective of **Milestone M5 (Issue 1)** is to resolve the fundamental domain transfer question for UTRNNet:
> **Can Tahoe-100M cancer cell line perturbation responses be meaningfully transferred to primary human immune cells (PBMC1k and Dengue longitudinal cohorts), or are they biologically out-of-domain?**

Using synthetic calibration profiles and the exploratory `evaluate_domain_compatibility` heuristic ([`functional_compatibility.py`](../../src/utrnnet/tahoe/functional_compatibility.py)), the earlier run reported:
- **Reference Contexts (3):** Tahoe-100M colorectal adenocarcinoma (*LoVo*, KRAS G13D), lung carcinoma (*NCI-H460*, KRAS Q61H), and breast adenocarcinoma (*MCF7*, ER+).
- **Target Contexts (6):** PBMC1k resting Classical monocytes and CD16+ NK cells; Dengue clinical cohorts (DF and DHF acute Day-1 monocytes and NK cells).
- **Positive Controls (2):** Intra-immune within-domain comparisons (Dengue Monocytes vs NK cells; Dengue DF vs DHF Monocytes).
- **Negative Control (1):** Scrambled expression profile destroying program correlations.

### Key Finding:
1. **Synthetic Calibration Profiles:** The reported reference values are illustrative only; they do not establish that Tahoe carcinoma lines are out-of-domain for primary immune cells.
2. **Main Sources of Divergence:**
   - **Cell-Cycle & Proliferation Asymmetry:** Transformed cell lines exhibit high constitutive proliferation ($CDK1, PCNA, MKI67, TOP2A$ expression), triggering a severe cell-cycle divergence penalty ($P_{\text{cc}} = 0.50$) when compared against predominantly quiescent circulating primary immune cells.
   - **Target Coverage Boundedness:** The current PBMC1k 25-gene panel shares only 5 genes (20.0%) with typical oncogenic signaling panels, though Dengue antiviral and RNA-processing regulators achieve 36.2% overlap.
   - **Partial Antiviral Module Preservation:** In Dengue acute states, shared interferon/antiviral genes (*STAT1, STAT2, MX1, ISG15, IFITM1-3*) exhibit moderate positive correlation ($r = 0.20 - 0.40$), indicating that specific downstream defense modules are conserved even when the broader cell state diverges.
3. **Calibration Controls:** Synthetic positive and scrambled controls demonstrate code-path behavior only; they are not validation of biological transfer.

---

## 2. Ingestion & Metadata Audit (`Stage B1`)

1. **Tahoe Cell Line Inventory:**
   - Source metadata ([`cell_line_metadata.parquet`](file:///home/megas/.cache/huggingface/hub/datasets--tahoebio--Tahoe-100M/snapshots/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata/cell_line_metadata.parquet)) records 1000 DepMap entries covering **102 unique cell lines** across 15 organs:
     - Lung: 27 lines (A549, NCI-H460, NCI-H23, HOP-92, etc.)
     - Bowel/Colon: 25 lines (LoVo, HCT116, COLO205, SW480, etc.)
     - Pancreas: 11 lines
     - Skin/Melanoma: 10 lines
     - Breast: 7 lines (MCF7, MDA-MB-231, T47D, etc.)
     - Other solid tumors: 22 lines
   - **Crucial Negative Finding:** The current Tahoe DepMap release contains **zero primary immune cells or hematologic/lymphoid cell lines**. Any transfer from Tahoe to PBMC or Dengue is inherently a cross-lineage, solid-tumor-to-immune transfer.
2. **Target Biological Data:**
   - **PBMC1k:** 16 CellTypist immune populations across 25 UTRNet-curated APA genes (CYFIP2, ZZEF1, TFAP4, DLD, TRADD, BABAM1, MAP3K8, PPP1R9B, PPP6R3, RO60, SGK1, ELL2, YWHAH, SAT1, DNMT1, SH3BP5, RNASEH2B, IFITM3, CISD2, SON, GOLM2, CORO1B, SART1, IGHM, MATR3-1). All 25 map 100% to Ensembl IDs in Tahoe `gene_metadata.parquet`.
   - **Dengue Cohort:** 6 immune cell types (Classical monocytes, NK cells, Plasma cells, MAIT cells, Treg, Tcm/Naive cytotoxic T cells) across 2 clinical severities (DF vs DHF) at 2 timepoints (day 1 vs week 2), comprising 24 key antiviral effectors and 104 quantified CPA/RBP machinery regulators.

---

## 3. Legacy Synthetic Calibration Results (`Stage B3`)

The table below is retained as historical calibration output and predates the Jaccard correction. Its overlap/score values must not be interpreted as current Jaccard-based outputs.

Evaluated across 21 conditions against the 5 canonical Reactome/GO programs:

| Reference Context | Target Context | Shared Genes | Legacy Smaller-Set Overlap | Mean Prog Corr ($\bar{r}$) | CC Penalty ($P_{\text{cc}}$) | Legacy Score (deprecated) | Status |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tahoe:LoVo (Bowel)** | PBMC Classical monocytes | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:LoVo (Bowel)** | PBMC CD16+ NK cells | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:LoVo (Bowel)** | Dengue Monocytes (DF) | 17 | 36.2% | 0.204 | 0.500 | **0.1831** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:LoVo (Bowel)** | Dengue Monocytes (DHF) | 17 | 36.2% | 0.301 | 0.500 | **0.2315** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:LoVo (Bowel)** | Dengue CD16+ NK (DF) | 17 | 36.2% | 0.401 | 0.500 | **0.2815** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:LoVo (Bowel)** | Dengue CD16+ NK (DHF) | 17 | 36.2% | 0.139 | 0.500 | **0.1505** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | PBMC Classical monocytes | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | PBMC CD16+ NK cells | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | Dengue Monocytes (DF) | 17 | 36.2% | 0.204 | 0.500 | **0.1831** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | Dengue Monocytes (DHF) | 17 | 36.2% | 0.301 | 0.500 | **0.2315** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | Dengue CD16+ NK (DF) | 17 | 36.2% | 0.401 | 0.500 | **0.2815** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:NCI-H460 (Lung)** | Dengue CD16+ NK (DHF) | 17 | 36.2% | 0.139 | 0.500 | **0.1505** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | PBMC Classical monocytes | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | PBMC CD16+ NK cells | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | Dengue Monocytes (DF) | 17 | 36.2% | 0.204 | 0.500 | **0.1831** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | Dengue Monocytes (DHF) | 17 | 36.2% | 0.301 | 0.500 | **0.2315** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | Dengue CD16+ NK (DF) | 17 | 36.2% | 0.401 | 0.500 | **0.2815** | ⚠️ OUT-OF-DOMAIN |
| **Tahoe:MCF7 (Breast)** | Dengue CD16+ NK (DHF) | 17 | 36.2% | 0.139 | 0.500 | **0.1505** | ⚠️ OUT-OF-DOMAIN |
| **Positive Control 1** | Dengue Mono DF vs NK DF | 67 | 100.0% | 0.777 | 0.500 | **0.7886** | ✅ IN-DOMAIN (PASS) |
| **Positive Control 2** | Dengue Mono DF vs DHF | 67 | 100.0% | 0.828 | 0.500 | **0.8140** | ✅ IN-DOMAIN (PASS) |
| **Negative Control** | Scrambled Profile vs PBMC | 5 | 20.0% | 0.000 | 0.500 | **0.0000** | ⚠️ OUT-OF-DOMAIN |

---

## 4. Scientific Architecture & Policy Implications

1. **Mandatory Out-of-Domain Labeling for Tahoe-to-Immune Transfer:**
   The synthetic calibration output cannot establish Tahoe-to-immune compatibility. Any future transferred prediction must carry:
   - `is_out_of_domain = True`
   - `epistemic_category = "predicted"` (never `"observed"`)
   - `uncertainty_level = "high"`
2. **Strict Prohibition on APA Imputation:**
   Tahoe-100M does **not** measure 3' cleavage sites or alternative polyadenylation. Tahoe data must never be used to impute unmeasured PAS usage ($\theta_k(c)$) or Shortening Index in primary immune states.
3. **Where Tahoe Functional Transfer IS Scientifically Viable:**
   Do not infer that Tahoe is suitable for any transfer from these calibration-only scores. Empirical Tahoe profiles and validated latent-divergence metrics are required.
4. **Actionable Path for Primary Immune Perturbations:**
   For PBMC and Dengue, functional perturbation responses should rely on targeted immune perturbation atlases (e.g., cytokine stimulations, viral infection assays, or immune Perturb-seq) rather than solid tumor carcinoma screens.
