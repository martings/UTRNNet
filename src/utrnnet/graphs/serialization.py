"""Lossless serialization and round-trip verification for `cell-regulatory-state/v0.1` `HeteroData`."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import torch
from torch_geometric.data import HeteroData

from utrnnet.contracts.schema import (
    CODE_TO_AMBIGUITY_STATUS,
    EDGE_FEATURE_SCHEMAS,
    NODE_FEATURE_SCHEMAS,
    validate_cell_regulatory_state,
)

_OPTIONAL_LIST_ATTRS: tuple[str, ...] = (
    "gene_symbols",
    "regulator_symbols",
    "functional_classes",
    "regulator_classes",
    "cpa_symbols",
    "region_types",
)


def hetero_data_to_dict(data: HeteroData) -> dict[str, Any]:
    """Convert a `cell-regulatory-state/v0.1` `HeteroData` object into a pure-Python/tensor dictionary."""
    validate_cell_regulatory_state(data, raise_on_error=True)
    payload: dict[str, Any] = {
        "schema_version": data.schema_version,
        "model_name": getattr(data, "model_name", "utrnnet-v0.1"),
        "is_temporal_observation": bool(getattr(data, "is_temporal_observation", False)),
        "source_directory": getattr(data, "source_directory", ""),
        "population_filter": getattr(data, "population_filter", "all"),
        "gene_id": getattr(data, "gene_id", ""),
        "nodes": {},
        "edges": {},
    }
    if hasattr(data, "is_preassembled_prior"):
        payload["is_preassembled_prior"] = bool(data.is_preassembled_prior)
    if hasattr(data, "consolidated_population"):
        payload["consolidated_population"] = str(data.consolidated_population)

    for ntype in data.node_types:
        store = data[ntype]
        n_entry: dict[str, Any] = {
            "x": store.x.detach().cpu(),
            "x_missing_mask": store.x_missing_mask.detach().cpu(),
            "feature_names": list(getattr(store, "feature_names", NODE_FEATURE_SCHEMAS[ntype])),
            "node_ids": list(store.node_ids),
        }
        if ntype == "utr_isoform":
            amb_code = store.ambiguity_code.detach().cpu()
            n_entry["ambiguity_code"] = amb_code
            if hasattr(store, "ambiguity_labels"):
                n_entry["ambiguity_labels"] = list(store.ambiguity_labels)
            else:
                n_entry["ambiguity_labels"] = [
                    CODE_TO_AMBIGUITY_STATUS.get(int(c), "no_compatible_3utr_model")
                    for c in amb_code.tolist()
                ]
            span_tensor = getattr(store, "span_status_code", getattr(store, "span_code", None))
            if span_tensor is None:
                span_tensor = torch.zeros((store.x.size(0),), dtype=torch.long)
            else:
                span_tensor = span_tensor.detach().cpu()
            n_entry["span_status_code"] = span_tensor
            n_entry["is_unresolved_mask"] = store.is_unresolved_mask.detach().cpu()
        if hasattr(store, "intrinsic_vector") and store.intrinsic_vector is not None:
            n_entry["intrinsic_vector"] = store.intrinsic_vector.detach().cpu()
        if hasattr(store, "pas_site_class") and store.pas_site_class is not None:
            n_entry["pas_site_class"] = store.pas_site_class.detach().cpu()
        for attr_name in _OPTIONAL_LIST_ATTRS:
            if hasattr(store, attr_name) and getattr(store, attr_name) is not None:
                n_entry[attr_name] = list(getattr(store, attr_name))
        payload["nodes"][ntype] = n_entry

    for etype in data.edge_types:
        src_t, rel, dst_t = etype
        key = f"{src_t}__{rel}__{dst_t}"
        estore = data[etype]
        payload["edges"][key] = {
            "edge_type": list(etype),
            "edge_category": estore.edge_category,
            "feature_names": list(getattr(estore, "feature_names", EDGE_FEATURE_SCHEMAS[estore.edge_category])),
            "uses_target_expression": bool(getattr(estore, "uses_target_expression", False)),
            "edge_index": estore.edge_index.detach().cpu(),
            "edge_attr": estore.edge_attr.detach().cpu(),
            "edge_attr_missing_mask": estore.edge_attr_missing_mask.detach().cpu(),
            "evidence_tier_id": estore.evidence_tier_id.detach().cpu(),
            "evidence_tier_labels": list(estore.evidence_tier_labels),
            "is_candidate_only": estore.is_candidate_only.detach().cpu(),
        }

    return payload


def hetero_data_from_dict(payload: dict[str, Any]) -> HeteroData:
    """Reconstruct a `cell-regulatory-state/v0.1` `HeteroData` object from a serialized dictionary."""
    data = HeteroData()
    data.schema_version = payload["schema_version"]
    data.model_name = payload.get("model_name", "utrnnet-v0.1")
    data.is_temporal_observation = bool(payload.get("is_temporal_observation", False))
    data.source_directory = payload.get("source_directory", "")
    data.population_filter = payload.get("population_filter", "all")
    if payload.get("gene_id"):
        data.gene_id = payload["gene_id"]
    if "is_preassembled_prior" in payload:
        data.is_preassembled_prior = bool(payload["is_preassembled_prior"])
    if "consolidated_population" in payload:
        data.consolidated_population = str(payload["consolidated_population"])

    for ntype, n_entry in payload["nodes"].items():
        store = data[ntype]
        store.x = n_entry["x"].clone().to(torch.float32)
        store.x_missing_mask = n_entry["x_missing_mask"].clone().to(torch.bool)
        store.feature_names = list(n_entry["feature_names"])
        store.node_ids = list(n_entry["node_ids"])
        store.node_id_to_index = {nid: i for i, nid in enumerate(store.node_ids)}
        if ntype == "utr_isoform":
            store.ambiguity_code = n_entry["ambiguity_code"].clone().to(torch.long)
            store.ambiguity_labels = list(n_entry["ambiguity_labels"])
            store.span_status_code = n_entry["span_status_code"].clone().to(torch.long)
            store.is_unresolved_mask = n_entry["is_unresolved_mask"].clone().to(torch.bool)
        if "intrinsic_vector" in n_entry:
            store.intrinsic_vector = n_entry["intrinsic_vector"].clone().to(torch.float32)
        if "pas_site_class" in n_entry:
            store.pas_site_class = n_entry["pas_site_class"].clone().to(torch.long)
        for attr_name in _OPTIONAL_LIST_ATTRS:
            if attr_name in n_entry:
                setattr(store, attr_name, list(n_entry[attr_name]))

    for _, e_entry in payload["edges"].items():
        etype = tuple(e_entry["edge_type"])
        estore = data[etype]
        estore.edge_category = e_entry["edge_category"]
        estore.feature_names = list(e_entry["feature_names"])
        estore.uses_target_expression = bool(e_entry.get("uses_target_expression", False))
        estore.edge_index = e_entry["edge_index"].clone().to(torch.long)
        estore.edge_attr = e_entry["edge_attr"].clone().to(torch.float32)
        estore.edge_attr_missing_mask = e_entry["edge_attr_missing_mask"].clone().to(torch.bool)
        estore.evidence_tier_id = e_entry["evidence_tier_id"].clone().to(torch.long)
        estore.evidence_tier_labels = list(e_entry["evidence_tier_labels"])
        estore.is_candidate_only = e_entry["is_candidate_only"].clone().to(torch.bool)

    validate_cell_regulatory_state(data, raise_on_error=True)
    return data


def save_hetero_data(data: HeteroData, path: Path | str) -> Path:
    """Save a `HeteroData` graph to disk along with a human-readable `.meta.json` sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = hetero_data_to_dict(data)
    torch.save(payload, path)

    meta = {
        "schema_version": data.schema_version,
        "model_name": getattr(data, "model_name", "utrnnet-v0.1"),
        "is_temporal_observation": bool(getattr(data, "is_temporal_observation", False)),
        "node_types": {nt: len(data[nt].node_ids) for nt in data.node_types},
        "edge_types": {
            f"{s}__{r}__{d}": int(data[(s, r, d)].edge_index.shape[1])
            for (s, r, d) in data.edge_types
        },
    }
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def load_hetero_data(path: Path | str) -> HeteroData:
    """Load and validate a serialized `HeteroData` graph from disk."""
    path = Path(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return hetero_data_from_dict(payload)
