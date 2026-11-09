"""HuggingFace Release Bundle Generator for Pre-assembled RBP & Splicing Regulatory Priors.

Prepares a publication-ready repository bundle for HuggingFace Hub containing:
1. `README.md` dataset/model card with YAML metadata and biological documentation.
2. `rbp_prior_catalog.parquet` & `rbp_prior_catalog.json`.
3. Serialized PyG `HeteroData` reference graphs (`preassembled_human_prior_graph.pt`, `preassembled_mouse_prior_graph.pt`).
4. `evidence_manifest.json` with cryptographic SHA-256 integrity checksums.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import pandas as pd
import torch

from utrnnet.priors.catalog import export_catalog_to_dataframe
from utrnnet.priors.graph_builder import (
    DEFAULT_PRIOR_GENES,
    build_preassembled_regulatory_prior_graph,
)

HF_CARD_TEMPLATE = """---
language:
- en
license: mit
tags:
- biology
- computational-biology
- genomics
- transcriptomics
- alternative-polyadenylation
- rna-binding-proteins
- eclip
- intronic-polyadenylation
- pytorch-geometric
- graph-neural-network
pretty_name: "UTRNNet: Pre-assembled RBP, Splicing & Polyadenylation Regulatory Priors"
task_categories:
- graph-ml
- feature-extraction
size_categories:
- 1K<n<10K
---

# UTRNNet Pre-assembled RBP & Splicing Regulatory Priors

Official foundational regulatory graphs and biophysical prior catalogs for **UTRNNet** (UTR Regulatory Neural Network).

## 1. Scientific Overview & Motivation

Heterogeneous Graph Neural Networks trained purely on sparse, dataset-specific single-cell expression or co-occurrence matrices frequently overfit to narrow tissue contexts (e.g. mammary developmental stages or specific acute viral responses), failing to generalize to primary immune populations or cancer cell lines.

This repository provides **universal biophysically grounded regulatory priors** that decouple intrinsic biochemical mechanisms from tissue-specific transcriptional dosage:

1. **Stabilizing AUBPs (e.g., ELAVL1 / HuR)**:
   - Target motifs: `AUUUA`, `AUUUUA`, U-rich tracts.
   - Intrinsic direction: Decreases decay rate ($-0.95$), increases steady-state expression ($+0.90$), promotes distal 3'UTR retention / lengthening ($+0.85$).
   - Grounded in ENCODE eCLIP (ENCSR000EEO) and PAR-CLIP.

2. **Destabilizing AUBPs & ARE Decay Machinery (e.g., ZFP36 / TTP, ZFP36L1, KHSRP, HNRNPD, CNOT4)**:
   - Target motifs: `UAUUUAU`, `UUAUUUAUU`.
   - Intrinsic direction: Accelerates decay ($+0.95$), downregulates expression ($-0.90$), clears distal ARE-bearing isoforms ($-0.80$).
   - Grounded in POSTAR3 PAR-CLIP (POSTAR3_CLIP_0045) and ENCODE eCLIP (ENCSR000EGN).

3. **Cleavage and Polyadenylation (CPA) Machinery (e.g., NUDT21, CPSF6, CSTF2, PABPN1, PABPC1)**:
   - CFIm (NUDT21/CPSF6): Recognizes `UGUA` upstream of distal PAS; strictly promotes 3'UTR lengthening ($+0.95$).
   - CstF (CSTF2): Recognizes downstream `UGUUU`; promotes proximal cleavage / shortening ($-0.90$).
   - Grounded in ENCODE eCLIP (ENCSR000CFM, ENCSR000CST, ENCSR000PBN).

4. **Splicing & Intronic Polyadenylation (IPA) Regulators (e.g., U1 snRNP / SNRNP70, U2AF65, SR proteins)**:
   - U1 snRNP telescripting: Protects nascent pre-mRNAs against premature intronic cleavage and polyadenylation ($+0.98$ IPA suppression).
   - Grounded in SCAPTURE DeepPASS intronic capture and telescripting cross-linking assays.

---

## 2. Epistemic Separation

| Level | Component | Source | Epistemic Status |
|---|---|---|---|
| Level 1 | Physical Binding Evidence | ENCODE eCLIP, PAR-CLIP, POSTAR3 | Observed Physical Capture |
| Level 2 | Intrinsic Effect Vectors | Biochemical Literature Precedents | Biophysical Mechanistic Prior |
| Level 3 | Quantitative Cleavage & Dosage | scPolASeq (Sierra / SCAPTURE) | Observed Single-Cell Evidence |
| Level 4 | Consolidated Latent Representation | UTRNNet HeteroGNN | Inferred Regulatory State |

---

## 3. Quickstart: Loading and Consolidating in Python

```python
import torch
from utrnnet.priors import (
    load_preassembled_prior_graph,
    consolidate_prior_with_scpolaseq,
)

# 1. Load pre-assembled prior graph
prior_graph = load_preassembled_prior_graph("human")
print("Regulator nodes:", prior_graph["regulator"].num_nodes)
print("Intrinsic vectors:", prior_graph["regulator"].intrinsic_vector.shape)

# 2. Consolidate with scPolASeq cell-type observations
consolidated = consolidate_prior_with_scpolaseq(
    prior_graph,
    regulator_abundance_by_population=my_regulator_df,
    pas_quantification_by_population=my_pas_df,
    population_name="Classical_Monocytes",
)
```

---

## 4. Citation

If you use these pre-assembled prior graphs or UTRNNet in your research, please cite:
- **UTRNNet Architecture**: https://github.com/martings/UTRNNet
- **scPolASeq Pipeline & SCAPTURE**: https://github.com/martings/scPolASeq
- **ENCODE eCLIP Consortium**: Van Nostrand et al., *Nature* 583, 711–719 (2020).
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def create_huggingface_prior_bundle(
    output_dir: Path | str,
    *,
    bundle_name: str = "utrnnet-regulatory-priors-v1.0",
) -> dict[str, Any]:
    """Create a complete publication bundle ready for HuggingFace Hub.

    Args:
        output_dir: Directory where the bundle assets will be written.
        bundle_name: Release version identifier.

    Returns:
        Manifest dictionary with generated file paths, sizes, and SHA-256 checksums.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Write README.md (Model Card)
    readme_path = out / "README.md"
    readme_path.write_text(HF_CARD_TEMPLATE.strip(), encoding="utf-8")

    # 2. Export Tabular Catalog (Parquet & JSON)
    df_cat = export_catalog_to_dataframe()
    parquet_path = out / "rbp_prior_catalog.parquet"
    df_cat.to_parquet(parquet_path, index=False)

    json_path = out / "rbp_prior_catalog.json"
    json_records = df_cat.to_dict(orient="records")
    json_path.write_text(json.dumps(json_records, indent=2), encoding="utf-8")

    # 3. Build & Save Human Preassembled Prior Graph
    human_genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSG")]
    g_human = build_preassembled_regulatory_prior_graph(target_genes=human_genes, seed=42)
    human_pt_path = out / "preassembled_human_prior_graph.pt"
    torch.save(g_human, human_pt_path)

    # 4. Build & Save Mouse Preassembled Prior Graph
    mouse_genes = [g for g in DEFAULT_PRIOR_GENES if str(g["ensembl_id"]).startswith("ENSMUSG")]
    g_mouse = build_preassembled_regulatory_prior_graph(target_genes=mouse_genes, seed=43)
    mouse_pt_path = out / "preassembled_mouse_prior_graph.pt"
    torch.save(g_mouse, mouse_pt_path)

    # 5. Build Combined Full Prior Graph
    g_full = build_preassembled_regulatory_prior_graph(target_genes=DEFAULT_PRIOR_GENES, seed=44)
    full_pt_path = out / "preassembled_full_prior_graph.pt"
    torch.save(g_full, full_pt_path)

    # 6. Generate Checksums and Manifest
    files_to_hash = [
        readme_path,
        parquet_path,
        json_path,
        human_pt_path,
        mouse_pt_path,
        full_pt_path,
    ]
    checksums = {f.name: _sha256_file(f) for f in files_to_hash}
    checksums_path = out / "checksums.sha256"
    checksums_text = "\n".join(f"{h}  {name}" for name, h in checksums.items())
    checksums_path.write_text(checksums_text, encoding="utf-8")

    manifest = {
        "bundle_name": bundle_name,
        "n_rbps_curated": len(df_cat),
        "n_classes": int(df_cat["functional_class"].nunique()),
        "target_genes_included": [g["symbol"] for g in DEFAULT_PRIOR_GENES],
        "files": {
            f.name: {
                "size_bytes": f.stat().st_size,
                "sha256": checksums[f.name],
            }
            for f in files_to_hash
        },
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
