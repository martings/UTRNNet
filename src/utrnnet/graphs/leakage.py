"""Target-feature masking and strict anti-leakage sanitization for UTRNNet."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch_geometric.data import HeteroData


@dataclass(frozen=True)
class MaskedGraphBatch:
    """Container holding a masked/sanitized `HeteroData` input and ground-truth reconstruction targets."""

    masked_data: HeteroData
    target_values: dict[str, torch.Tensor]
    reconstruction_mask: dict[str, torch.Tensor]
    sanitized_edge_types: list[tuple[str, str, str]]


def strip_target_expression_leakage(
    data: HeteroData,
    *,
    mask_gene_expression: bool = True,
    mask_isoform_usage_in_scores: bool = True,
) -> tuple[HeteroData, list[tuple[str, str, str]]]:
    """Remove any edge features that incorporate target gene expression or target isoform usage."""
    clean = data.clone()
    sanitized: list[tuple[str, str, str]] = []

    if mask_gene_expression:
        for etype in [
            ("population", "expresses_gene", "gene"),
            ("gene", "rev_expresses_gene", "population"),
        ]:
            if etype in clean.edge_types and clean[etype].edge_attr.numel() > 0:
                clean[etype].edge_attr = clean[etype].edge_attr.clone()
                clean[etype].edge_attr_missing_mask = clean[etype].edge_attr_missing_mask.clone()
                clean[etype].edge_attr[:, :2] = 0.0
                clean[etype].edge_attr_missing_mask[:, :2] = True
                sanitized.append(etype)

    if mask_isoform_usage_in_scores:
        for etype in [
            ("regulatory_region", "candidate_binding", "regulator"),
            ("regulator", "rev_candidate_binding", "regulatory_region"),
            ("regulator", "candidate_regulation", "gene"),
            ("gene", "rev_candidate_regulation", "regulator"),
        ]:
            if etype in clean.edge_types and clean[etype].edge_attr.numel() > 0:
                clean[etype].edge_attr = clean[etype].edge_attr.clone()
                clean[etype].edge_attr_missing_mask = clean[etype].edge_attr_missing_mask.clone()
                # Column 3 is interaction_score (which incorporates relative_isoform_usage and abundance_factor)
                clean[etype].edge_attr[:, 3] = 0.0
                clean[etype].edge_attr_missing_mask[:, 3] = True
                sanitized.append(etype)

    return clean, sanitized


def _extract_symbol_keys(store: Any, attr_name: str) -> list[str]:
    """Extract normalized canonical gene/regulator symbol keys for each node in `store`."""
    from utrnnet.priors.orthologs import to_human_symbol

    n_nodes = int(store.x.shape[0]) if hasattr(store, "x") and store.x.numel() > 0 else 0
    raw_vals = getattr(store, attr_name, None)
    if raw_vals is not None and len(raw_vals) == n_nodes:
        tokens = [str(v).strip() for v in raw_vals]
    else:
        node_ids = getattr(store, "node_ids", None) or []
        tokens = [str(nid).split(":")[-1].strip() for nid in node_ids]
        if len(tokens) != n_nodes:
            tokens = tokens[:n_nodes] + [""] * max(0, n_nodes - len(tokens))

    keys: list[str] = []
    for tok in tokens:
        if not tok:
            keys.append("")
            continue
        resolved = to_human_symbol(tok, strict=False)
        keys.append((resolved if resolved is not None else tok).strip().upper())
    return keys


def _propagate_edge_mask(
    data: HeteroData,
    etype: tuple[str, str, str],
    src_mask: torch.Tensor,
    dst_mask: torch.Tensor,
    *,
    bidirectional: bool = True,
) -> bool:
    """Propagate boolean node masks along `etype` on CPU, returning whether any mask changed."""
    if etype not in data.edge_types or data[etype].edge_index.numel() == 0:
        return False
    if src_mask.numel() == 0 or dst_mask.numel() == 0:
        return False
    ei = data[etype].edge_index.detach().cpu()
    src_idx, dst_idx = ei[0], ei[1]
    changed = False

    hit_dst = src_mask[src_idx]
    if bool(hit_dst.any()):
        new_dst = dst_mask.clone()
        new_dst[dst_idx[hit_dst]] = True
        if not torch.equal(new_dst, dst_mask):
            dst_mask.copy_(new_dst)
            changed = True

    if bidirectional:
        hit_src = dst_mask[dst_idx]
        if bool(hit_src.any()):
            new_src = src_mask.clone()
            new_src[src_idx[hit_src]] = True
            if not torch.equal(new_src, src_mask):
                src_mask.copy_(new_src)
                changed = True

    return changed


def apply_feature_mask_with_leakage_guard(
    data: HeteroData,
    *,
    mask_ratio: float = 0.25,
    seed: int = 42,
    target_node_types: tuple[str, ...] = ("gene", "pas", "utr_isoform", "regulatory_region", "regulator"),
    explicit_node_mask: dict[str, torch.Tensor] | None = None,
) -> MaskedGraphBatch:
    """Mask observed node features for reconstruction and sanitize any coupled node/edge attributes.

    Guarantees zero leakage of masked target values through:
    1. Incident `expresses_gene` edges when `gene` expression (col 0) is masked.
    2. Incident `uses_isoform` edges and coupled `pas` <-> `utr_isoform` usage features when PAS/isoform
       usage (col 2/3) is masked.
    3. Incident `expresses_regulator` edges and coupled `regulator` `log1p_mean_umi_per_cell` (col 0) <->
       `abundance_factor` (col 1) when regulator abundance is masked.
    4. Candidate `interaction_score` (col 3 on `candidate_binding` and `candidate_regulation` edges), which
       is always stripped during masked reconstruction so derived scores never leak usage or abundance.
    """
    if not (0.0 <= mask_ratio <= 1.0):
        raise ValueError(f"mask_ratio must be in [0, 1], got {mask_ratio}")

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    masked_data = data.clone()
    target_values: dict[str, torch.Tensor] = {}
    reconstruction_mask: dict[str, torch.Tensor] = {}

    for ntype in data.node_types:
        store = data[ntype]
        x_orig = store.x.detach().cpu().clone()
        miss_orig = store.x_missing_mask.detach().cpu().clone()
        target_values[ntype] = x_orig

        if x_orig.numel() == 0 or (
            ntype not in target_node_types
            and not (explicit_node_mask is not None and ntype in explicit_node_mask)
        ):
            reconstruction_mask[ntype] = torch.zeros_like(miss_orig, dtype=torch.bool)
            continue

        observable = ~miss_orig
        if explicit_node_mask is not None and ntype in explicit_node_mask:
            rmask = explicit_node_mask[ntype].detach().cpu().to(torch.bool) & observable
        else:
            rand_u = torch.rand(x_orig.shape, generator=gen)
            rmask = (rand_u < mask_ratio) & observable
            if mask_ratio > 0.0 and observable.any() and not rmask.any():
                obs_coords = torch.nonzero(observable, as_tuple=False)
                pick = int(torch.randint(0, obs_coords.shape[0], (1,), generator=gen).item())
                r_i, r_j = int(obs_coords[pick, 0]), int(obs_coords[pick, 1])
                rmask[r_i, r_j] = True

        reconstruction_mask[ntype] = rmask
        if rmask.any():
            new_x = masked_data[ntype].x.clone()
            new_m = masked_data[ntype].x_missing_mask.clone()
            rmask_dev = rmask.to(new_x.device)
            new_x[rmask_dev] = 0.0
            new_m[rmask_dev] = True
            masked_data[ntype].x = new_x
            masked_data[ntype].x_missing_mask = new_m

    # Always strip composite interaction_score from candidate edges during masked feature reconstruction
    masked_data, sanitized_edges = strip_target_expression_leakage(
        masked_data,
        mask_gene_expression=False,
        mask_isoform_usage_in_scores=True,
    )

    # 1 & 2. Synchronized Gene <-> Regulator <-> CPA factor expression/abundance leakage guard
    #        Prevents leaked UMI / abundance observations when the same biological factor
    #        appears concurrently as `gene`, `regulator`, and/or `cpa_factor`.
    has_gene = "gene" in masked_data.node_types and masked_data["gene"].x.numel() > 0
    has_reg = "regulator" in masked_data.node_types and masked_data["regulator"].x.numel() > 0
    has_cpa = "cpa_factor" in masked_data.node_types and masked_data["cpa_factor"].x.numel() > 0

    masked_genes = (
        reconstruction_mask["gene"][:, 0].clone()
        if (has_gene and "gene" in reconstruction_mask and reconstruction_mask["gene"].numel() > 0)
        else torch.zeros((int(masked_data["gene"].x.shape[0]) if has_gene else 0,), dtype=torch.bool)
    )
    masked_regs = (
        (reconstruction_mask["regulator"][:, 0] | reconstruction_mask["regulator"][:, 1]).clone()
        if (has_reg and "regulator" in reconstruction_mask and reconstruction_mask["regulator"].numel() > 0)
        else torch.zeros((int(masked_data["regulator"].x.shape[0]) if has_reg else 0,), dtype=torch.bool)
    )
    masked_cpas = (
        (reconstruction_mask["cpa_factor"][:, 0] | reconstruction_mask["cpa_factor"][:, 1]).clone()
        if (has_cpa and "cpa_factor" in reconstruction_mask and reconstruction_mask["cpa_factor"].numel() > 0)
        else torch.zeros((int(masked_data["cpa_factor"].x.shape[0]) if has_cpa else 0,), dtype=torch.bool)
    )

    if bool(masked_genes.any()) or bool(masked_regs.any()) or bool(masked_cpas.any()):
        gene_keys = _extract_symbol_keys(masked_data["gene"], "gene_symbols") if has_gene else []
        reg_keys = _extract_symbol_keys(masked_data["regulator"], "regulator_symbols") if has_reg else []
        cpa_keys = _extract_symbol_keys(masked_data["cpa_factor"], "cpa_symbols") if has_cpa else []

        shared_masked_syms: set[str] = set()
        if has_gene and bool(masked_genes.any()):
            shared_masked_syms.update(
                gene_keys[i] for i in torch.nonzero(masked_genes, as_tuple=False).flatten().tolist() if gene_keys[i]
            )
        if has_reg and bool(masked_regs.any()):
            shared_masked_syms.update(
                reg_keys[i] for i in torch.nonzero(masked_regs, as_tuple=False).flatten().tolist() if reg_keys[i]
            )
        if has_cpa and bool(masked_cpas.any()):
            shared_masked_syms.update(
                cpa_keys[i] for i in torch.nonzero(masked_cpas, as_tuple=False).flatten().tolist() if cpa_keys[i]
            )

        if shared_masked_syms:
            for g_idx, g_key in enumerate(gene_keys):
                if g_key in shared_masked_syms:
                    masked_genes[g_idx] = True
            for r_idx, r_key in enumerate(reg_keys):
                if r_key in shared_masked_syms:
                    masked_regs[r_idx] = True
            for c_idx, c_key in enumerate(cpa_keys):
                if c_key in shared_masked_syms:
                    masked_cpas[c_idx] = True

    if has_gene and bool(masked_genes.any()):
        dev = masked_data["gene"].x.device
        g_dev = masked_genes.to(dev)
        masked_data["gene"].x = masked_data["gene"].x.clone()
        masked_data["gene"].x_missing_mask = masked_data["gene"].x_missing_mask.clone()
        masked_data["gene"].x[g_dev, 0] = 0.0
        masked_data["gene"].x_missing_mask[g_dev, 0] = True
        for etype, gene_end in [
            (("population", "expresses_gene", "gene"), 1),
            (("gene", "rev_expresses_gene", "population"), 0),
        ]:
            if etype in masked_data.edge_types and masked_data[etype].edge_index.numel() > 0:
                ei = masked_data[etype].edge_index
                hit = masked_genes.to(ei.device)[ei[gene_end]]
                if bool(hit.any()):
                    masked_data[etype].edge_attr = masked_data[etype].edge_attr.clone()
                    masked_data[etype].edge_attr_missing_mask = masked_data[etype].edge_attr_missing_mask.clone()
                    masked_data[etype].edge_attr[hit, :2] = 0.0
                    masked_data[etype].edge_attr_missing_mask[hit, :2] = True
                    if etype not in sanitized_edges:
                        sanitized_edges.append(etype)

    if has_reg and bool(masked_regs.any()):
        dev = masked_data["regulator"].x.device
        m_dev = masked_regs.to(dev)
        masked_data["regulator"].x = masked_data["regulator"].x.clone()
        masked_data["regulator"].x_missing_mask = masked_data["regulator"].x_missing_mask.clone()
        masked_data["regulator"].x[m_dev, :2] = 0.0
        masked_data["regulator"].x_missing_mask[m_dev, :2] = True
        for etype, reg_end in [
            (("population", "expresses_regulator", "regulator"), 1),
            (("regulator", "rev_expresses_regulator", "population"), 0),
        ]:
            if etype in masked_data.edge_types and masked_data[etype].edge_index.numel() > 0:
                ei = masked_data[etype].edge_index
                hit = m_dev[ei[reg_end]]
                if bool(hit.any()):
                    masked_data[etype].edge_attr = masked_data[etype].edge_attr.clone()
                    masked_data[etype].edge_attr_missing_mask = masked_data[etype].edge_attr_missing_mask.clone()
                    masked_data[etype].edge_attr[hit, :2] = 0.0
                    masked_data[etype].edge_attr_missing_mask[hit, :2] = True
                    if etype not in sanitized_edges:
                        sanitized_edges.append(etype)

    if has_cpa and bool(masked_cpas.any()):
        dev = masked_data["cpa_factor"].x.device
        cpa_dev = masked_cpas.to(dev)
        masked_data["cpa_factor"].x = masked_data["cpa_factor"].x.clone()
        masked_data["cpa_factor"].x_missing_mask = masked_data["cpa_factor"].x_missing_mask.clone()
        masked_data["cpa_factor"].x[cpa_dev, :2] = 0.0
        masked_data["cpa_factor"].x_missing_mask[cpa_dev, :2] = True

    # 3. PAS & UTR isoform usage + coupled cis-survival / APA summary leakage guard
    #    Scoped per affected gene subgraph:
    #    gene (cols 3:6) <-> has_pas <-> pas (cols 2:5) <-> defines_isoform <-> utr_isoform (col 2)
    #    <-> contains_site <-> regulatory_region (col 3), plus incident uses_isoform,
    #    population (cols 2:5), regulator (cols 5:7), and candidate_regulation (col 0).
    pas_masked = (
        (reconstruction_mask["pas"][:, 2] | reconstruction_mask["pas"][:, 3] | reconstruction_mask["pas"][:, 4])
        if ("pas" in reconstruction_mask and reconstruction_mask["pas"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )
    iso_masked = (
        reconstruction_mask["utr_isoform"][:, 2]
        if ("utr_isoform" in reconstruction_mask and reconstruction_mask["utr_isoform"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )
    surv_masked = (
        reconstruction_mask["regulatory_region"][:, 3]
        if ("regulatory_region" in reconstruction_mask and reconstruction_mask["regulatory_region"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )
    cis_reg_masked = (
        (reconstruction_mask["regulator"][:, 5] | reconstruction_mask["regulator"][:, 6])
        if ("regulator" in reconstruction_mask and reconstruction_mask["regulator"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )
    gene_apa_masked = (
        (reconstruction_mask["gene"][:, 3] | reconstruction_mask["gene"][:, 4] | reconstruction_mask["gene"][:, 5])
        if ("gene" in reconstruction_mask and reconstruction_mask["gene"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )
    pop_apa_masked = (
        (
            reconstruction_mask["population"][:, 2]
            | reconstruction_mask["population"][:, 3]
            | reconstruction_mask["population"][:, 4]
        )
        if ("population" in reconstruction_mask and reconstruction_mask["population"].numel() > 0)
        else torch.zeros((0,), dtype=torch.bool)
    )

    any_apa_or_usage_masked = (
        bool(pas_masked.any())
        or bool(iso_masked.any())
        or bool(surv_masked.any())
        or bool(cis_reg_masked.any())
        or bool(gene_apa_masked.any())
        or bool(pop_apa_masked.any())
    )
    if any_apa_or_usage_masked:
        affected_genes = gene_apa_masked.clone()
        affected_pas = pas_masked.clone()
        affected_isos = iso_masked.clone()
        affected_regions = surv_masked.clone()
        affected_regs = cis_reg_masked.clone()
        n_pop = (
            int(masked_data["population"].x.shape[0])
            if ("population" in masked_data.node_types and masked_data["population"].x.numel() > 0)
            else 0
        )
        affected_pops = (
            pop_apa_masked.clone()
            if (n_pop > 0 and pop_apa_masked.numel() == n_pop)
            else torch.zeros((n_pop,), dtype=torch.bool)
        )

        # If population APA summaries (cols 2:5) are explicitly masked, seed incident genes and isoforms
        if n_pop > 0 and pop_apa_masked.numel() > 0 and bool(pop_apa_masked.any()):
            _propagate_edge_mask(
                masked_data, ("population", "expresses_gene", "gene"), pop_apa_masked, affected_genes, bidirectional=False
            )
            rev_eg = ("gene", "rev_expresses_gene", "population")
            if rev_eg in masked_data.edge_types and masked_data[rev_eg].edge_index.numel() > 0 and affected_genes.numel() > 0:
                ei = masked_data[rev_eg].edge_index.detach().cpu()
                hit = pop_apa_masked[ei[1]]
                if bool(hit.any()):
                    affected_genes[ei[0, hit]] = True
            _propagate_edge_mask(
                masked_data, ("population", "uses_isoform", "utr_isoform"), pop_apa_masked, affected_isos, bidirectional=False
            )
            rev_ui = ("utr_isoform", "rev_uses_isoform", "population")
            if rev_ui in masked_data.edge_types and masked_data[rev_ui].edge_index.numel() > 0 and affected_isos.numel() > 0:
                ei = masked_data[rev_ui].edge_index.detach().cpu()
                hit = pop_apa_masked[ei[1]]
                if bool(hit.any()):
                    affected_isos[ei[0, hit]] = True

        # If a regulator's cis-dosage (cols 5:7) is explicitly masked, seed only its incident
        # regulatory regions and target genes (never unrelated genes, and keep `cis_reg_masked` immutable).
        if cis_reg_masked.numel() > 0 and bool(cis_reg_masked.any()):
            _propagate_edge_mask(
                masked_data, ("regulator", "candidate_regulation", "gene"), cis_reg_masked, affected_genes, bidirectional=False
            )
            # Note: rev_candidate_regulation has gene at idx 0, regulator at idx 1; propagate from regulator -> gene:
            rev_cr = ("gene", "rev_candidate_regulation", "regulator")
            if rev_cr in masked_data.edge_types and masked_data[rev_cr].edge_index.numel() > 0 and affected_genes.numel() > 0:
                ei = masked_data[rev_cr].edge_index.detach().cpu()
                hit = cis_reg_masked[ei[1]]
                if bool(hit.any()):
                    affected_genes[ei[0, hit]] = True
            cb = ("regulatory_region", "candidate_binding", "regulator")
            if cb in masked_data.edge_types and masked_data[cb].edge_index.numel() > 0 and affected_regions.numel() > 0:
                ei = masked_data[cb].edge_index.detach().cpu()
                hit = cis_reg_masked[ei[1]]
                if bool(hit.any()):
                    affected_regions[ei[0, hit]] = True
            rev_cb = ("regulator", "rev_candidate_binding", "regulatory_region")
            if rev_cb in masked_data.edge_types and masked_data[rev_cb].edge_index.numel() > 0 and affected_regions.numel() > 0:
                ei = masked_data[rev_cb].edge_index.detach().cpu()
                hit = cis_reg_masked[ei[0]]
                if bool(hit.any()):
                    affected_regions[ei[1, hit]] = True

        # Propagate connected component closure strictly within per-gene structural/annotation hierarchy:
        # gene <-> pas <-> utr_isoform <-> regulatory_region
        for _ in range(6):
            changed = False
            changed |= _propagate_edge_mask(masked_data, ("gene", "has_pas", "pas"), affected_genes, affected_pas)
            changed |= _propagate_edge_mask(masked_data, ("pas", "rev_has_pas", "gene"), affected_pas, affected_genes)
            changed |= _propagate_edge_mask(masked_data, ("pas", "defines_isoform", "utr_isoform"), affected_pas, affected_isos)
            changed |= _propagate_edge_mask(masked_data, ("utr_isoform", "rev_defines_isoform", "pas"), affected_isos, affected_pas)
            changed |= _propagate_edge_mask(masked_data, ("utr_isoform", "contains_site", "regulatory_region"), affected_isos, affected_regions)
            changed |= _propagate_edge_mask(masked_data, ("regulatory_region", "rev_contains_site", "utr_isoform"), affected_regions, affected_isos)
            if not changed:
                break

        # Propagate one-way outward to incident regulators and populations (without spreading to unrelated genes)
        if affected_regions.numel() > 0 and bool(affected_regions.any()) and affected_regs.numel() > 0:
            _propagate_edge_mask(
                masked_data, ("regulatory_region", "candidate_binding", "regulator"), affected_regions, affected_regs, bidirectional=False
            )
            rev_cb = ("regulator", "rev_candidate_binding", "regulatory_region")
            if rev_cb in masked_data.edge_types and masked_data[rev_cb].edge_index.numel() > 0:
                ei = masked_data[rev_cb].edge_index.detach().cpu()
                hit = affected_regions[ei[1]]
                if bool(hit.any()):
                    affected_regs[ei[0, hit]] = True

        if affected_genes.numel() > 0 and bool(affected_genes.any()) and affected_regs.numel() > 0:
            cr = ("regulator", "candidate_regulation", "gene")
            if cr in masked_data.edge_types and masked_data[cr].edge_index.numel() > 0:
                ei = masked_data[cr].edge_index.detach().cpu()
                hit = affected_genes[ei[1]]
                if bool(hit.any()):
                    affected_regs[ei[0, hit]] = True
            _propagate_edge_mask(
                masked_data, ("gene", "rev_candidate_regulation", "regulator"), affected_genes, affected_regs, bidirectional=False
            )

        if n_pop > 0:
            if affected_genes.numel() > 0 and bool(affected_genes.any()):
                eg = ("population", "expresses_gene", "gene")
                if eg in masked_data.edge_types and masked_data[eg].edge_index.numel() > 0:
                    ei = masked_data[eg].edge_index.detach().cpu()
                    hit = affected_genes[ei[1]]
                    if bool(hit.any()):
                        affected_pops[ei[0, hit]] = True
                rev_eg = ("gene", "rev_expresses_gene", "population")
                if rev_eg in masked_data.edge_types and masked_data[rev_eg].edge_index.numel() > 0:
                    ei = masked_data[rev_eg].edge_index.detach().cpu()
                    hit = affected_genes[ei[0]]
                    if bool(hit.any()):
                        affected_pops[ei[1, hit]] = True
            if affected_isos.numel() > 0 and bool(affected_isos.any()):
                ui = ("population", "uses_isoform", "utr_isoform")
                if ui in masked_data.edge_types and masked_data[ui].edge_index.numel() > 0:
                    ei = masked_data[ui].edge_index.detach().cpu()
                    hit = affected_isos[ei[1]]
                    if bool(hit.any()):
                        affected_pops[ei[0, hit]] = True
                rev_ui = ("utr_isoform", "rev_uses_isoform", "population")
                if rev_ui in masked_data.edge_types and masked_data[rev_ui].edge_index.numel() > 0:
                    ei = masked_data[rev_ui].edge_index.detach().cpu()
                    hit = affected_isos[ei[0]]
                    if bool(hit.any()):
                        affected_pops[ei[1, hit]] = True

        # Sanitize scoped PAS features
        if affected_pas.numel() > 0 and bool(affected_pas.any()):
            dev = masked_data["pas"].x.device
            pm_dev = affected_pas.to(dev)
            masked_data["pas"].x = masked_data["pas"].x.clone()
            masked_data["pas"].x_missing_mask = masked_data["pas"].x_missing_mask.clone()
            masked_data["pas"].x[pm_dev, 2:5] = 0.0
            masked_data["pas"].x_missing_mask[pm_dev, 2:5] = True

        # Sanitize scoped UTR isoform usage and incident uses_isoform edges
        if affected_isos.numel() > 0 and bool(affected_isos.any()):
            dev = masked_data["utr_isoform"].x.device
            im_dev = affected_isos.to(dev)
            masked_data["utr_isoform"].x = masked_data["utr_isoform"].x.clone()
            masked_data["utr_isoform"].x_missing_mask = masked_data["utr_isoform"].x_missing_mask.clone()
            masked_data["utr_isoform"].x[im_dev, 2] = 0.0
            masked_data["utr_isoform"].x_missing_mask[im_dev, 2] = True

            for etype, iso_end in [
                (("population", "uses_isoform", "utr_isoform"), 1),
                (("utr_isoform", "rev_uses_isoform", "population"), 0),
            ]:
                if etype in masked_data.edge_types and masked_data[etype].edge_index.numel() > 0:
                    ei = masked_data[etype].edge_index
                    hit = im_dev[ei[iso_end]]
                    if bool(hit.any()):
                        masked_data[etype].edge_attr = masked_data[etype].edge_attr.clone()
                        masked_data[etype].edge_attr_missing_mask = masked_data[etype].edge_attr_missing_mask.clone()
                        masked_data[etype].edge_attr[hit, :3] = 0.0
                        masked_data[etype].edge_attr_missing_mask[hit, :3] = True
                        if etype not in sanitized_edges:
                            sanitized_edges.append(etype)

        # Sanitize scoped regulatory_region survival_probability (col 3)
        if affected_regions.numel() > 0 and bool(affected_regions.any()):
            dev = masked_data["regulatory_region"].x.device
            rm_dev = affected_regions.to(dev)
            masked_data["regulatory_region"].x = masked_data["regulatory_region"].x.clone()
            masked_data["regulatory_region"].x_missing_mask = masked_data["regulatory_region"].x_missing_mask.clone()
            masked_data["regulatory_region"].x[rm_dev, 3] = 0.0
            masked_data["regulatory_region"].x_missing_mask[rm_dev, 3] = True

        # Sanitize scoped regulator fractional cis-dosage (cols 5:7)
        if affected_regs.numel() > 0 and bool(affected_regs.any()):
            dev = masked_data["regulator"].x.device
            rg_dev = affected_regs.to(dev)
            masked_data["regulator"].x = masked_data["regulator"].x.clone()
            masked_data["regulator"].x_missing_mask = masked_data["regulator"].x_missing_mask.clone()
            masked_data["regulator"].x[rg_dev, 5:7] = 0.0
            masked_data["regulator"].x_missing_mask[rg_dev, 5:7] = True

        # Sanitize scoped gene APA summaries (cols 3:6)
        if affected_genes.numel() > 0 and bool(affected_genes.any()):
            dev = masked_data["gene"].x.device
            gm_dev = affected_genes.to(dev)
            masked_data["gene"].x = masked_data["gene"].x.clone()
            masked_data["gene"].x_missing_mask = masked_data["gene"].x_missing_mask.clone()
            masked_data["gene"].x[gm_dev, 3:6] = 0.0
            masked_data["gene"].x_missing_mask[gm_dev, 3:6] = True

        # Sanitize scoped population APA summaries (cols 2:5)
        if affected_pops.numel() > 0 and bool(affected_pops.any()):
            dev = masked_data["population"].x.device
            pop_dev = affected_pops.to(dev)
            masked_data["population"].x = masked_data["population"].x.clone()
            masked_data["population"].x_missing_mask = masked_data["population"].x_missing_mask.clone()
            masked_data["population"].x[pop_dev, 2:5] = 0.0
            masked_data["population"].x_missing_mask[pop_dev, 2:5] = True

        # Sanitize scoped candidate_regulation cis_prior (col 0) on edges incident to affected genes/regulators
        for etype, reg_end, gene_end in [
            (("regulator", "candidate_regulation", "gene"), 0, 1),
            (("gene", "rev_candidate_regulation", "regulator"), 1, 0),
        ]:
            if etype in masked_data.edge_types and masked_data[etype].edge_attr.numel() > 0:
                ei = masked_data[etype].edge_index
                dev = ei.device
                hit = torch.zeros((ei.shape[1],), dtype=torch.bool, device=dev)
                if affected_genes.numel() > 0 and bool(affected_genes.any()):
                    hit = hit | affected_genes.to(dev)[ei[gene_end]]
                if cis_reg_masked.numel() > 0 and bool(cis_reg_masked.any()):
                    hit = hit | cis_reg_masked.to(dev)[ei[reg_end]]
                if bool(hit.any()):
                    masked_data[etype].edge_attr = masked_data[etype].edge_attr.clone()
                    masked_data[etype].edge_attr_missing_mask = masked_data[etype].edge_attr_missing_mask.clone()
                    masked_data[etype].edge_attr[hit, 0] = 0.0
                    masked_data[etype].edge_attr_missing_mask[hit, 0] = True
                    if etype not in sanitized_edges:
                        sanitized_edges.append(etype)

    return MaskedGraphBatch(
        masked_data=masked_data,
        target_values=target_values,
        reconstruction_mask=reconstruction_mask,
        sanitized_edge_types=sanitized_edges,
    )
