"""Phase 5 tests: 5-channel perturbation head, aUTR ARE retention gating, IFIBYNE Gates 1-3, and Gate 4 Tahoe guard."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from utrnnet.data import FactorizedMammaryDataset
from utrnnet.evaluation import (
    GATE1_REGULATORS,
    build_synthetic_ifibyne_cohort,
    run_ifibyne_validation_suite,
)
from utrnnet.models import (
    BIOPHYSICAL_CHANNEL_NAMES,
    UTRNNetV02PerturbationModel,
    extract_cis_region_topology,
)
from utrnnet.tahoe import (
    SYNTHETIC_CALIBRATION_TAG,
    TAHOE_UNMEASURED_MODALITIES,
    run_gate4_mammary_tahoe_audit,
)
from utrnnet.training import (
    PerturbationCalibrationConfig,
    compute_perturbation_calibration_loss,
    calibrate_perturbation_model,
    load_perturbation_checkpoint,
    save_perturbation_checkpoint,
    set_reproducible_seed,
)

BUNDLE_DIR = Path("/scratch/users/megas/scPolASeq_downstream/mammary_gland/utrnnet_v02_bundle")
SCAFFOLD_PT = BUNDLE_DIR / "priors" / "mammary_static_scaffold_graph.pt"
TAHOE_META_DIR = Path(
    "/home/megas/.cache/huggingface/hub/datasets--tahoebio--Tahoe-100M/snapshots/349e2a55f5538a3e73b32a06c6bdd8e9e87011e8/metadata"
)


def test_biophysical_perturbation_gradient_flow_all_five_channels():
    """Verify non-zero gradient flow across all 5 biophysical channels and exact zero-perturbation identity."""
    set_reproducible_seed(11)
    assert len(BIOPHYSICAL_CHANNEL_NAMES) == 5
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=12, n_val=4, n_test=4, seed=11)
    batch = datasets["train"].as_batch(list(range(6)))

    model = UTRNNetV02PerturbationModel(
        hidden_channels=32,
        state_dim=int(batch.state_vectors.shape[1]),
        num_layers=2,
        heads=4,
        dropout=0.0,
        scaffold_graph=scaffold,
    )
    model.eval()

    # 1. Exact zero-perturbation invariance
    with torch.no_grad():
        out_zero = model(
            scaffold,
            batch.state_vectors,
            batch.regulator_dosage,
            batch.regulator_dosage,
            batch.pas_to_gene_idx,
            batch.pas_relative_pos,
            batch.pas_rank_pos,
            batch.pas_site_class,
            pas_reliable_mask=batch.pas_reliable_mask,
            total_umi_per_sample=batch.total_umi_per_sample,
        )
    assert float(out_zero.delta_pas_probs.abs().max().item()) < 1e-6
    assert float(out_zero.delta_log1p_mu.abs().max().item()) < 1e-6
    assert float(out_zero.delta_decay_rate.abs().max().item()) < 1e-6

    # 2. Gradient flow through all 5 biophysical channels simultaneously
    model.train()
    v_iv = model.simplex_model._get_v_intrinsic(scaffold, torch.device("cpu")).clone().detach().requires_grad_(True)
    # Perturb Zfp36 (AUBP: ch 0,1,2,3), Nudt21 (CPA: ch 2,3), and Snrnp70 (IPA: ch 4) together
    pert_dosage = batch.regulator_dosage.clone()
    pert_dosage[:, 0] = 0.0  # Zfp36 KD
    pert_dosage[:, 3] = 0.0  # Snrnp70 KD
    pert_dosage[:, 5] = 0.0  # Nudt21 KD

    out = model(
        scaffold,
        batch.state_vectors,
        batch.regulator_dosage,
        pert_dosage,
        batch.pas_to_gene_idx,
        batch.pas_relative_pos,
        batch.pas_rank_pos,
        batch.pas_site_class,
        pas_reliable_mask=batch.pas_reliable_mask,
        total_umi_per_sample=batch.total_umi_per_sample,
        v_intrinsic=v_iv,
    )
    loss = (
        out.delta_decay_rate.pow(2).sum()
        + out.delta_log1p_mu.pow(2).sum()
        + out.delta_apa_metrics["shortening_index"].pow(2).sum()
        + out.delta_apa_metrics["ipa_fraction"].pow(2).sum()
        + out.channel_responses.pow(2).sum()
    )
    loss.backward()

    assert v_iv.grad is not None
    for ch_idx, ch_name in enumerate(BIOPHYSICAL_CHANNEL_NAMES):
        ch_grad_norm = float(v_iv.grad[:, ch_idx].abs().sum().item())
        assert ch_grad_norm > 0.0, f"Zero gradient on v_intrinsic channel {ch_idx} ({ch_name})"

    scales_grad = model.perturbation_head.raw_channel_scales.grad
    assert scales_grad is not None
    for ch_idx, ch_name in enumerate(BIOPHYSICAL_CHANNEL_NAMES):
        assert float(scales_grad[ch_idx].abs().item()) > 0.0, f"Zero gradient on raw_channel_scales[{ch_idx}] ({ch_name})"

    for mod_name in ("apa_sens_mlp", "aubp_sens_mlp", "ipa_loss_mlp"):
        mod = getattr(model.perturbation_head, mod_name)
        assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in mod.parameters()), mod_name
    assert model.perturbation_head.raw_ipa_decay_scale.grad is not None
    assert float(model.perturbation_head.raw_ipa_decay_scale.grad.abs().item()) > 0.0


def test_mechanistic_autr_are_retention_gating_counterfactual():
    """Mutating distal ARE retention (survival_probability=0 or proximal-only PAS) collapses Zfp36/Elavl1 rescue."""
    set_reproducible_seed(42)
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=32, n_val=12, n_test=16, seed=42)
    cfg = PerturbationCalibrationConfig(epochs=16, batch_size=16, hidden_channels=32, seed=42)
    model, _ = calibrate_perturbation_model(scaffold, datasets["train"], config=cfg)
    model.eval()

    test_batch = datasets["test"].as_batch()
    g_syms = list(scaffold["gene"].gene_symbols)
    lif_idx = g_syms.index("Lif")
    tnf_idx = g_syms.index("Tnf")

    with torch.no_grad():
        base_zfp = model.perturb_regulators(test_batch, {"ZFP36": 0.0}, scaffold=scaffold)
        base_ela = model.perturb_regulators(test_batch, {"ELAVL1": 0.0}, scaffold=scaffold)
    assert float(base_zfp.delta_log1p_mu[:, lif_idx].mean().item()) > 0.05
    assert float(base_zfp.delta_log1p_mu[:, tnf_idx].mean().item()) > 0.05
    assert float(base_ela.delta_log1p_mu[:, lif_idx].mean().item()) < -0.05
    assert float(base_zfp.autr_retention_weight[:, lif_idx].mean().item()) > 0.2

    # Counterfactual 1: zero survival_probability on all distal aUTR regulatory_regions
    mut_scaffold = scaffold.clone()
    mut_scaffold["regulatory_region"].x = scaffold["regulatory_region"].x.clone()
    mut_scaffold["regulatory_region"].x_missing_mask = scaffold["regulatory_region"].x_missing_mask.clone()
    is_autr = mut_scaffold["regulatory_region"].x[:, 4] > 0.5
    mut_scaffold["regulatory_region"].x[is_autr, 3] = 0.0
    mut_scaffold["regulatory_region"].x_missing_mask[is_autr, 3] = False

    with torch.no_grad():
        mut_zfp = model.perturb_regulators(test_batch, {"ZFP36": 0.0}, scaffold=mut_scaffold)
        mut_ela = model.perturb_regulators(test_batch, {"ELAVL1": 0.0}, scaffold=mut_scaffold)
        mut_nud = model.perturb_regulators(test_batch, {"NUDT21": 0.0}, scaffold=mut_scaffold)

    assert float(mut_zfp.autr_retention_weight[:, lif_idx].abs().max().item()) == 0.0
    assert float(mut_zfp.delta_log1p_mu[:, lif_idx].abs().max().item()) < 1e-6
    assert float(mut_zfp.delta_log1p_mu[:, tnf_idx].abs().max().item()) < 1e-6
    assert float(mut_zfp.delta_decay_rate[:, lif_idx].abs().max().item()) < 1e-6
    assert float(mut_ela.delta_log1p_mu[:, lif_idx].abs().max().item()) < 1e-6
    # Core CPA factor Nudt21 still induces shortening on multi-PAS genes
    assert float(mut_nud.delta_apa_metrics["shortening_index"].mean().item()) < -1e-3

    # Counterfactual 2: mask distal PAS via pas_reliable_mask -> 100% proximal retention collapses Zfp36 rescue
    prox_only_mask = test_batch.pas_reliable_mask.clone()
    distal_pas = test_batch.pas_site_class == 2
    prox_only_mask[:, distal_pas] = False
    prox_batch = datasets["test"].as_batch()
    prox_batch.pas_reliable_mask = prox_only_mask
    with torch.no_grad():
        prox_zfp = model.perturb_regulators(prox_batch, {"ZFP36": 0.0}, scaffold=scaffold)
    assert float(prox_zfp.delta_log1p_mu[:, lif_idx].abs().max().item()) < 1e-6
    assert float(prox_zfp.delta_decay_rate[:, lif_idx].abs().max().item()) < 1e-6

    # Counterfactual 3: adding ZFP36 to cpa_factor -> modulates_apa must NOT create a global shortcut
    cpa_aubp_sc = mut_scaffold.clone()
    n_cpa_orig = int(cpa_aubp_sc["cpa_factor"].x.shape[0])
    cpa_aubp_sc["cpa_factor"].x = torch.cat(
        [cpa_aubp_sc["cpa_factor"].x, torch.ones((1, cpa_aubp_sc["cpa_factor"].x.shape[1]))], dim=0
    )
    cpa_aubp_sc["cpa_factor"].x_missing_mask = torch.cat(
        [cpa_aubp_sc["cpa_factor"].x_missing_mask, torch.zeros((1, cpa_aubp_sc["cpa_factor"].x.shape[1]), dtype=torch.bool)],
        dim=0,
    )
    cpa_aubp_sc["cpa_factor"].node_ids = list(cpa_aubp_sc["cpa_factor"].node_ids) + ["ENSMUSG00000044786"]
    cpa_aubp_sc["cpa_factor"].human_symbols = list(cpa_aubp_sc["cpa_factor"].human_symbols) + ["ZFP36"]
    cpa_aubp_sc["cpa_factor"].intrinsic_vector = torch.cat(
        [cpa_aubp_sc["cpa_factor"].intrinsic_vector, cpa_aubp_sc["regulator"].intrinsic_vector[0:1]], dim=0
    )
    topo_check = extract_cis_region_topology(cpa_aubp_sc)
    n_rbp = int(cpa_aubp_sc["regulator"].x.shape[0])
    assert (n_rbp + n_cpa_orig) not in set(topo_check.cpa_to_gene_ei[0].tolist())


def test_anti_leakage_heldout_gene_isolation_and_checkpoint_roundtrip(tmp_path: Path):
    """Verify zero target leakage from held-out genes, Phase 3 reliability masking, and checkpoint roundtrip."""
    set_reproducible_seed(17)
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=16, n_val=8, n_test=8, seed=17)
    train_ds = datasets["train"]
    batch_clean = train_ds.as_batch(list(range(8)))

    # Corrupt all held-out val/test gene targets in batch_corrupt
    batch_corrupt = train_ds.as_batch(list(range(8)))
    heldout_mask = ~batch_corrupt.gene_eval_mask
    assert bool(heldout_mask.any())
    batch_corrupt.gene_counts[heldout_mask] = 1e6
    batch_corrupt.gene_log1p_cp10k[heldout_mask] = 13.8
    heldout_pas = heldout_mask[:, batch_corrupt.pas_to_gene_idx]
    batch_corrupt.pas_counts[heldout_pas] = 1e5

    model_a = UTRNNetV02PerturbationModel(
        hidden_channels=24, state_dim=int(batch_clean.state_vectors.shape[1]), num_layers=1, heads=2, dropout=0.0, scaffold_graph=scaffold
    )
    model_b = UTRNNetV02PerturbationModel(
        hidden_channels=24, state_dim=int(batch_clean.state_vectors.shape[1]), num_layers=1, heads=2, dropout=0.0, scaffold_graph=scaffold
    )
    model_b.load_state_dict(model_a.state_dict())

    topo = extract_cis_region_topology(scaffold, pas_to_gene_idx=batch_clean.pas_to_gene_idx)
    cfg = PerturbationCalibrationConfig(hidden_channels=24, num_layers=1, heads=2, dropout=0.0)
    pert_dosage = batch_clean.regulator_dosage.clone()
    pert_dosage[:, 0] = 0.0

    loss_a, _ = compute_perturbation_calibration_loss(model_a, scaffold, batch_clean, pert_dosage, topo, cfg)
    loss_a.backward()
    loss_b, _ = compute_perturbation_calibration_loss(model_b, scaffold, batch_corrupt, pert_dosage, topo, cfg)
    loss_b.backward()

    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    for (n, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if pa.grad is not None and pb.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6), f"Leakage gradient mismatch in {n}"

    # Verify predict_perturbation_delta API and checkpoint save/load with non-default state_dim
    small_state = batch_clean.state_vectors[:, :10]
    model_small = UTRNNetV02PerturbationModel(
        hidden_channels=24, state_dim=10, num_layers=1, heads=2, dropout=0.0, scaffold_graph=scaffold
    )
    ckpt_path = save_perturbation_checkpoint(
        model_small,
        tmp_path / "small_ckpt.pt",
        config=cfg,
        directional_accuracy=1.0,
        n_validation_examples=6,
    )
    reloaded = load_perturbation_checkpoint(ckpt_path, scaffold_graph=scaffold, device="cpu")
    reg_pert = torch.zeros(batch_clean.regulator_dosage.shape[1], dtype=torch.float32)
    reg_pert[0] = -1.0
    delta_dict = reloaded.predict_perturbation_delta(
        scaffold,
        small_state,
        batch_clean.regulator_dosage,
        reg_pert,
        batch_clean.pas_to_gene_idx,
        batch_clean.pas_relative_pos,
        batch_clean.pas_rank_pos,
        batch_clean.pas_site_class,
        pas_reliable_mask=batch_clean.pas_reliable_mask,
        total_umi_per_sample=batch_clean.total_umi_per_sample,
    )
    assert set(delta_dict.keys()) >= {"gene", "utr_isoform", "channel_responses", "decay_rate", "ipa_fraction", "shortening_index"}
    assert delta_dict["channel_responses"].shape == (8, int(scaffold["gene"].x.shape[0]), 5)


def test_end_to_end_synthetic_ifibyne_gates_1_to_3_and_checkpoint_reload(tmp_path: Path):
    """Train model from scratch, save checkpoint, reload, and pass all IFIBYNE Gates 1, 2, and 3."""
    set_reproducible_seed(42)
    scaffold, datasets = build_synthetic_ifibyne_cohort(n_train=32, n_val=12, n_test=16, seed=42)
    cfg = PerturbationCalibrationConfig(epochs=20, batch_size=16, hidden_channels=32, num_layers=2, heads=4, seed=42)
    _, cal_res = calibrate_perturbation_model(
        scaffold, datasets["train"], config=cfg, checkpoint_dir=tmp_path / "ckpt"
    )
    assert cal_res.final_loss < cal_res.initial_loss
    assert cal_res.validation_directional_accuracy == 1.0
    assert cal_res.checkpoint_path is not None

    # Evaluate strictly from the saved checkpoint (no hardcoded shortcuts)
    report = run_ifibyne_validation_suite(
        scaffold,
        datasets["test"],
        checkpoint_path=cal_res.checkpoint_path,
        output_dir=tmp_path / "eval",
    )
    assert report.all_gates_passed is True
    assert report.gate1.passed is True
    assert report.gate1.consistency_pct == 100.0
    assert tuple(report.gate1.per_regulator.keys()) == GATE1_REGULATORS

    assert report.gate2.passed is True
    assert report.gate2.lactation_bifurcation_gap > 0.05
    assert report.gate2.lactation_vs_involution_ratio > 1.2
    assert report.gate2.are_decay_rate_delta < -0.05

    assert report.gate3.passed is True
    assert report.gate3.snrnp70_multi_ipa_delta > report.gate3.snrnp70_non_ipa_delta + 1e-3
    assert report.gate3.pabpn1_multi_ipa_delta > report.gate3.pabpn1_non_ipa_delta + 1e-3
    assert abs(report.gate3.snrnp70_non_ipa_delta) < 1e-4
    assert abs(report.gate3.pabpn1_non_ipa_delta) < 1e-4
    assert report.gate3.nudt21_delta_si < -1e-3 and report.gate3.cstf2_delta_si > 1e-3
    assert report.gate3.runx1_nudt21_delta_si < -1e-3 and report.gate3.runx1_cstf2_delta_si > 1e-3
    assert report.gate3.runx1_snrnp70_delta_ipa > 1e-3
    assert (tmp_path / "eval" / "ifibyne_validation_summary.json").is_file()


def test_gate4_mammary_tahoe_compatibility_synthetic_calibration(tmp_path: Path):
    """Verify Gate 4 enforces OOD, unmeasured APA/IPA, cell-cycle penalty, and [SYNTHETIC_CALIBRATION] tag."""
    report = run_gate4_mammary_tahoe_audit(output_dir=tmp_path / "gate4")
    assert report.passed is True
    assert report.provenance_tag == SYNTHETIC_CALIBRATION_TAG
    assert report.synthetic_calibration_only is True
    assert report.unmeasured_modalities == TAHOE_UNMEASURED_MODALITIES
    assert SYNTHETIC_CALIBRATION_TAG in report.epistemic_disclosure
    assert report.breast_cell_lines_evaluated == ("Tahoe:MCF-7", "Tahoe:BT-474", "Tahoe:T47D")

    assert len(report.assessments) == 9
    for a in report.assessments:
        assert a.is_out_of_domain is True
        assert a.unmeasured_modalities == ("APA", "IPA")
        assert a.missing_modalities == ("APA", "IPA")
        assert a.cell_cycle_divergence_penalty > 0.0
        assert a.provenance_tag == SYNTHETIC_CALIBRATION_TAG
        assert a.is_synthetic_calibration is True

    assert report.positive_control_assessment is not None
    assert report.positive_control_assessment.is_out_of_domain is False
    assert report.unbridged_control_assessment is not None
    assert report.unbridged_control_assessment.is_out_of_domain is True
    assert report.unbridged_control_assessment.n_shared_genes == 0

    saved = json.loads((tmp_path / "gate4" / "gate4_mammary_tahoe_audit.json").read_text(encoding="utf-8"))
    assert saved["provenance_tag"] == SYNTHETIC_CALIBRATION_TAG


def _induce_real_scaffold_subgraph(
    full_scaffold: HeteroData,
    bundle_dir: Path,
    gene_symbols_keep: set[str],
) -> HeteroData:
    """Extract a fast induced subgraph from `mammary_static_scaffold_graph.pt` aligned with `pas_catalog`."""
    pas_df = pd.read_parquet(bundle_dir / "catalogs" / "pas_catalog_22lib_consensus.parquet")
    pas_id_to_gene = dict(zip(pas_df["pas_id"].astype(str), pas_df["ensembl_id_mouse"].astype(str)))

    g_syms = full_scaffold["gene"].gene_symbols
    g_ens = full_scaffold["gene"].ensembl_ids_mouse
    keep_g = [i for i, s in enumerate(g_syms) if s in gene_symbols_keep]
    keep_ens = {str(g_ens[i]) for i in keep_g}
    keep_p = [i for i, pid in enumerate(full_scaffold["pas"].node_ids) if pas_id_to_gene.get(str(pid)) in keep_ens]

    g_map = {old: new for new, old in enumerate(keep_g)}
    p_map = {old: new for new, old in enumerate(keep_p)}

    sub = HeteroData()
    sub.schema_version = full_scaffold.schema_version
    sub.is_temporal_observation = False
    sub.is_static_cis_scaffold = True
    sub["population"].x = torch.zeros((0, 5), dtype=torch.float32)
    sub["population"].x_missing_mask = torch.zeros((0, 5), dtype=torch.bool)
    sub["population"].node_ids = []

    sub["gene"].x = full_scaffold["gene"].x[keep_g].clone()
    sub["gene"].x[:, 0] = 0.0
    sub["gene"].x_missing_mask = full_scaffold["gene"].x_missing_mask[keep_g].clone()
    sub["gene"].x_missing_mask[:, 0] = True
    sub["gene"].node_ids = [str(g_ens[i]) for i in keep_g]
    sub["gene"].gene_symbols = [full_scaffold["gene"].gene_symbols[i] for i in keep_g]
    sub["gene"].gene_holdout_split = [full_scaffold["gene"].gene_holdout_split[i] for i in keep_g]

    for nt in ("pas", "utr_isoform", "regulatory_region"):
        sub[nt].x = full_scaffold[nt].x[keep_p].clone()
        sub[nt].x_missing_mask = full_scaffold[nt].x_missing_mask[keep_p].clone()
        sub[nt].node_ids = [str(full_scaffold[nt].node_ids[i]) for i in keep_p]

    for nt in ("regulator", "cpa_factor"):
        sub[nt].x = full_scaffold[nt].x.clone()
        sub[nt].x_missing_mask = full_scaffold[nt].x_missing_mask.clone()
        sub[nt].node_ids = [str(x) for x in full_scaffold[nt].ensembl_ids_mouse]
        sub[nt].intrinsic_vector = full_scaffold[nt].intrinsic_vector.clone()
        for attr in ("regulator_symbols", "cpa_symbols", "functional_classes"):
            if hasattr(full_scaffold[nt], attr):
                setattr(sub[nt], attr, list(getattr(full_scaffold[nt], attr)))

    node_maps = {
        "gene": g_map,
        "pas": p_map,
        "utr_isoform": p_map,
        "regulatory_region": p_map,
        "regulator": {i: i for i in range(full_scaffold["regulator"].x.shape[0])},
        "cpa_factor": {i: i for i in range(full_scaffold["cpa_factor"].x.shape[0])},
    }
    for etype in full_scaffold.edge_types:
        s, _, d = etype
        if s not in node_maps or d not in node_maps:
            continue
        st = full_scaffold[etype]
        ei = st.edge_index
        sm, dm = node_maps[s], node_maps[d]
        ei0, ei1 = ei[0].tolist(), ei[1].tolist()
        keep_e = [k for k in range(len(ei0)) if ei0[k] in sm and ei1[k] in dm]
        if keep_e:
            ke_t = torch.tensor(keep_e, dtype=torch.long)
            sub[etype].edge_index = torch.stack(
                [torch.tensor([sm[ei0[k]] for k in keep_e]), torch.tensor([dm[ei1[k]] for k in keep_e])], dim=0
            )
            sub[etype].edge_attr = st.edge_attr[ke_t].clone()
            sub[etype].edge_attr_missing_mask = st.edge_attr_missing_mask[ke_t].clone()
            sub[etype].evidence_tier_id = st.evidence_tier_id[ke_t].clone()
            sub[etype].evidence_tier_labels = [st.evidence_tier_labels[k] for k in keep_e]
            sub[etype].is_candidate_only = st.is_candidate_only[ke_t].clone()
        else:
            sub[etype].edge_index = torch.zeros((2, 0), dtype=torch.long)
            sub[etype].edge_attr = torch.zeros((0, st.edge_attr.shape[1]), dtype=torch.float32)
            sub[etype].edge_attr_missing_mask = torch.zeros((0, st.edge_attr.shape[1]), dtype=torch.bool)
            sub[etype].evidence_tier_id = torch.zeros((0,), dtype=torch.long)
            sub[etype].evidence_tier_labels = []
            sub[etype].is_candidate_only = torch.zeros((0,), dtype=torch.bool)
        sub[etype].edge_category = st.edge_category
    return sub


@pytest.mark.skipif(
    not (BUNDLE_DIR.exists() and SCAFFOLD_PT.exists()),
    reason="utrnnet_v02_bundle or mammary_static_scaffold_graph.pt not present on disk",
)
def test_real_bundle_perturbation_ifibyne_and_tahoe_audit(tmp_path: Path):
    """Real-bundle validation against utrnnet_v02_bundle/ + mammary_static_scaffold_graph.pt (Gates 1-4)."""
    set_reproducible_seed(42)
    full_scaffold = torch.load(SCAFFOLD_PT, map_location="cpu", weights_only=False)
    full_scaffold["gene"].x[:, 0] = 0.0
    full_scaffold["gene"].x_missing_mask[:, 0] = True

    # 1. Verify full 3,831-gene / 25,358-PAS cis topology & AUBP exclusion from cpa_to_gene_ei
    full_topo = extract_cis_region_topology(full_scaffold)
    assert full_topo.n_genes == 3831
    assert full_topo.n_pas == 25358
    assert int(full_topo.rr_is_autr.sum().item()) == 3904
    n_rbp = int(full_scaffold["regulator"].x.shape[0])
    cpa_fcls = list(full_scaffold["cpa_factor"].functional_classes)
    aubp_globals = {n_rbp + i for i, fc in enumerate(cpa_fcls) if str(fc).upper().startswith("AUBP")}
    assert len(aubp_globals) > 0
    assert not (set(full_topo.cpa_to_gene_ei[0].tolist()) & aubp_globals)

    # 2. Induced subgraph covering IFIBYNE landmarks + top training genes
    gdf = pd.read_parquet(BUNDLE_DIR / "catalogs" / "genes_catalog_mm10.parquet")
    ifibyne_syms = {"Lif", "Tnf", "Wap", "Stat5a", "Itgb1", "Lifr", "Stat3", "Gfra1", "Trp63", "Runx1", "Actb"}
    top_train_syms = set(
        gdf[(gdf["is_active"]) & (gdf["pas_count"] >= 3) & (gdf["gene_holdout_split"] == "train")]
        .sort_values("total_starsolo_umi", ascending=False)
        .head(15)["gene_symbol"]
        .tolist()
    )
    sub_scaffold = _induce_real_scaffold_subgraph(full_scaffold, BUNDLE_DIR, ifibyne_syms | top_train_syms)

    ds_train = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_b",
        split="train",
        split_strategy="gene",
        scaffold_graph=sub_scaffold,
        max_samples=64,
        seed=42,
    )
    ds_test = FactorizedMammaryDataset.from_bundle(
        BUNDLE_DIR,
        resolution="metacell",
        tier="tier_b",
        split="test",
        split_strategy="gene",
        scaffold_graph=sub_scaffold,
        max_samples=64,
        seed=42,
    )

    cfg = PerturbationCalibrationConfig(
        epochs=15,
        batch_size=16,
        hidden_channels=32,
        num_layers=2,
        heads=4,
        seed=42,
    )
    model, cal_res = calibrate_perturbation_model(
        ds_train.scaffold_graph, ds_train, config=cfg, checkpoint_dir=tmp_path / "real_ckpt"
    )
    assert cal_res.final_loss < cal_res.initial_loss
    assert cal_res.validation_directional_accuracy >= 0.90

    report = run_ifibyne_validation_suite(
        ds_train.scaffold_graph,
        ds_test,
        checkpoint_path=cal_res.checkpoint_path,
        min_effect_size=1e-4,
    )
    assert report.all_gates_passed is True
    assert report.gate1.passed is True
    assert report.gate1.consistency_pct == 100.0
    assert report.gate2.passed is True
    assert report.gate3.passed is True

    # 3. Counterfactual zeroing of regulatory_region survival_probability on real scaffold collapses Zfp36 rescue on aUTR genes
    mut_sub = ds_train.scaffold_graph.clone()
    mut_sub["regulatory_region"].x = mut_sub["regulatory_region"].x.clone()
    mut_sub["regulatory_region"].x[:, 3] = 0.0
    test_batch = ds_test.as_batch()
    runx1_idx = list(mut_sub["gene"].gene_symbols).index("Runx1")
    with torch.no_grad():
        base_zfp = model.perturb_regulators(test_batch, {"ZFP36": 0.0}, scaffold=ds_train.scaffold_graph)
        mut_zfp = model.perturb_regulators(test_batch, {"ZFP36": 0.0}, scaffold=mut_sub)
    assert float(base_zfp.autr_retention_weight[:, runx1_idx].mean().item()) > 0.0
    assert float(mut_zfp.autr_retention_weight[:, runx1_idx].abs().max().item()) == 0.0
    base_decay_mag = float(base_zfp.delta_decay_rate[:, runx1_idx].abs().mean().item())
    mut_decay_mag = float(mut_zfp.delta_decay_rate[:, runx1_idx].abs().mean().item())
    assert base_decay_mag > 1e-3
    assert mut_decay_mag < 0.05 * base_decay_mag

    # 4. Gate 4 real mammary bundle + Tahoe metadata audit
    tmeta = TAHOE_META_DIR if TAHOE_META_DIR.is_dir() else None
    gate4 = run_gate4_mammary_tahoe_audit(
        bundle_dir=BUNDLE_DIR,
        tahoe_metadata_dir=tmeta,
        output_dir=tmp_path / "real_gate4",
    )
    assert gate4.passed is True
    assert gate4.provenance_tag == SYNTHETIC_CALIBRATION_TAG
    assert gate4.synthetic_calibration_only is True
    assert all(a.is_out_of_domain for a in gate4.assessments)
    assert all(a.unmeasured_modalities == ("APA", "IPA") for a in gate4.assessments)
    assert gate4.positive_control_assessment is not None
    assert gate4.positive_control_assessment.is_out_of_domain is False
    if tmeta is not None:
        assert gate4.tahoe_metadata_summary["metadata_checked"] is True
        assert gate4.tahoe_metadata_summary["expression_shards_local"] == 0
        assert "MCF-7" in gate4.tahoe_metadata_summary["breast_lines_in_tahoe_metadata"]
        assert "BT-474" in gate4.tahoe_metadata_summary["breast_lines_in_tahoe_metadata"]
