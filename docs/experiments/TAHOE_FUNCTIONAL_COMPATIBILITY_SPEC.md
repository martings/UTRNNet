# Specification: Exploratory Functional Compatibility and Future Tahoe Transfer Evaluation

> **Scope correction:** The current runner uses hand-authored synthetic reference profiles for calibration. It does not evaluate Tahoe-100M expression data, latent embeddings, Wasserstein distance, or MMD. Its output is an exploratory functional-compatibility heuristic only, not the Domain Compatibility Index (DCI) or a Tahoe transfer benchmark.

## 1. Executive Summary & Objective

The initial Tahoe-100M pilot demonstrated technical integration on a 339-cell slice of KRAS-mutant cancer lines (*LoVo* and *NCI-H460*). However, those cancer cell lines are **not** representative of resting primary immune cells or other tissue systems without functional validation.

The planned evidence-gated protocol for **Tahoe-100M functional transfer** is:
1. **Audit basal transcriptomic states and expression programs** across Tahoe cell lines (Stage B1).
2. **Map shared functional programs** (Interferon, Inflammation, RNA processing/3'-end, Stress/Translation, Proliferation) using versioned Reactome/GO gene sets (Stage B2).
3. **Assess domain compatibility quantitatively** with strict out-of-domain safeguards (Stage B3).
4. **Benchmark scaled perturbation predictions** on aggregated pseudobulk data using effect-sensitive metrics (Stage B4).
5. **Explore bounded cross-domain response transfer** without fabricating unobserved modalities (Stage B5).

---

## 2. Experimental Data Selection & Ingestion Contract

### 2.1 Tahoe-100M Cohort Selection
- **Source:** HuggingFace `tahoebio/Tahoe-100M` (pinned revision `349e2a55f5538a3e73b32a06c6bdd8e9e87011e8`).
- **Data Ingestion Level:** Instead of raw single-cell shards requiring massive downloading, ingest pre-aggregated pseudobulk differential expression matrices (`metadata/pseudobulk_differential_expression` or per-sample aggregated rows).
- **Candidate Cell Lines:** Audit all available lines beyond LoVo/NCI-H460 to identify immune-related (e.g., lymphoblastoid, monocytic, leukemia) or tissue-relevant lines (e.g., mammary, adipose, colon).
- **Vehicle Control Matching:** Every perturbation group MUST be paired with matched `DMSO_TF` vehicle controls from the **identical plate and cell line**:
  $$\text{Group key: } (\text{plate}, \text{cell\_line\_id})$$
- **Independent Partitions:** Evaluation partitions MUST be strictly group-isolated by `sample` or `plate` via `validate_group_partition(group_column="sample")` to prevent batch leakage.

---

## 3. Shared Functional Program Representations

Five versioned functional modules are constructed from Reactome and GO:

| Program Key | Database ID | Name | Core Gene Regulators |
| --- | --- | --- | --- |
| `interferon_antiviral` | `REACTOME:R-HSA-909733` | Interferon $\alpha/\beta$ signaling | *STAT1, STAT2, IRF9, IFITM1/2/3, ISG15, ISG20, MX1, OAS1* |
| `inflammatory_innate` | `GO:0006954` | Inflammatory & NF-$\kappa$B response | *TNF, IL1B, IL6, NFKB1, RELA, NFKBIA, CXCL8, CCL2, PTGS2* |
| `rna_processing_apa` | `REACTOME:R-HSA-8953854` | RNA & 3'-end CPA processing | *NUDT21, CPSF1-4, CSTF1-3, FIP1L1, PABPN1, WDR33, ELAVL1* |
| `translation_stress` | `GO:0006950` | Unfolded protein & cellular stress | *HSPA1A, HSPA5, HSP90AA1, ATF4, DDIT3, EIF2AK3, XBP1* |
| `cell_cycle_proliferation`| `REACTOME:R-HSA-1640170` | Cell cycle & mitotic checkpoint | *CDK1/2/4, CCNA2, CCNB1, MKI67, TOP2A, PCNA, BUB1* |

### Strict Epistemic Separation of Metrics:
- **`signed_expression_program`**: Continuous mean delta or activity of measured genes in the program.
- **`apa_enrichment`**: Fisher exact or GSEA enrichment of genes exhibiting significant APA shifts ($\Delta SI$).
- **`rbp_module_activity`**: Target-gene expression shifts for genes sharing high-confidence RBP candidate motifs.
- **`candidate_graph_prior`**: Static sequence/network connectivity without expression weighting.
> [!IMPORTANT]
> Never interpret an APA pathway enrichment score as directly observed transcriptional activation of the expression program.

---

## 4. Exploratory Functional-Compatibility Heuristic (current implementation)

`evaluate_domain_compatibility` currently reports a heuristic and does not authorize transfer:
1. **Gene-set Jaccard overlap ($J$):**
   $$J = \frac{|G_{\text{ref}} \cap G_{\text{target}}|}{|G_{\text{ref}} \cup G_{\text{target}}|} \ge 0.60$$
2. **Mean Program Concordance ($\bar{r}_{\text{prog}}$):**
   Mean Pearson correlation across non-mitotic functional programs.
3. **Cell Cycle Divergence Penalty ($P_{\text{cc}}$):**
   Quantifies proliferation divergence between transformed cell lines and resting primary cells.
4. **Functional-compatibility score (heuristic, not DCI):**
   $$S = \operatorname{clip}_{[0,1]}(0.5 \cdot J + 0.5 \cdot \max(0, \bar{r}_{\text{prog}}) - 0.2 \cdot P_{\text{cc}})$$

The implemented calculation contains no latent divergence term; Wasserstein/MMD-based DCI remains unimplemented.
The current benchmark labels its synthetic reference profiles explicitly and is calibration-only.

### Heuristic Safeguard Rule:
If $S < 0.50$ or $J < 0.60$:
- Flag `is_out_of_domain = True`.
- Mark any transferred prediction as exploratory with elevated uncertainty (`uncertainty_level = "high"`).
- Prohibit reporting transferred values as primary tissue measurements.

---

## 5. Five-Model Scaled Perturbation Benchmark (`Stage B4`)

Models to compare on identical sample-isolated partitions:
1. **`zero_delta`**: $\hat{\Delta} = 0$ (theoretical shrinkage baseline).
2. **`ridge`**: L2-regularized linear baseline over basal expression + perturbation conditions.
3. **`regularized_mlp`**: 2-layer MLP with dropout and layer normalization.
4. **`gene_graph_gnn`**: Homogeneous 2-layer TransformerConv over gene-gene co-expression edges.
5. **`regulatory_prior_hetero_gnn`**: Heterogeneous GNN integrating UTRNet static structural priors and expression-free `candidate_regulation` prior edges.

### Effect-Sensitive Evaluation Criteria:
Because raw MSE is minimized by predicting near-zero effects, evaluation MUST report:
- **Effect-gated Sign Agreement:** Sign concordance on genes with observed $|\Delta| > 0.20$ log1p-CPM:
  $$\text{SignAcc}_{>0.2} = \frac{1}{|G_{>0.2}|} \sum_{g \in G_{>0.2}} \mathbb{I}(\operatorname{sgn}(\hat{\Delta}_g) = \operatorname{sgn}(\Delta_g))$$
- **Top-$k$ DE Gene Recovery ($k=10, 20$):** Jaccard overlap of top differentially expressed genes.
- **Mean Pearson $r$ and Spearman $\rho$ across responding genes.**
- **Functional Program Concordance:** Directional agreement on the 5 reference programs.
- **Bootstrap 95% Confidence Intervals:** 200 resamples to verify statistical non-overlap.

---

## 6. Resource Profiling & Local Deepthought Budget

- **Hardware Target:** Deepthought (RTX 3080, 10 GB VRAM, 128 GB RAM).
- **Peak VRAM Cap:** $\le 6.0\text{ GB}$ (leaving $\ge 4.0\text{ GB}$ safety margin).
- **Local Scratch Cache:** $\le 2.0\text{ GB}$ bounded Parquet/CSR cache under `/scratch/users/megas/`.
- **Concurrency:** No simultaneous multi-GPU tasks; single-process GPU training.
