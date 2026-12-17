"""Unit tests for the `mammary-longitudinal/v0.1` contract and multi-modal PAS tier harmonization."""
from __future__ import annotations

from dataclasses import replace

from utrnnet.contracts import (
    CANONICAL_MAMMARY_STATES,
    CANONICAL_MAMMARY_TRANSITIONS,
    MAMMARY_CONTRACT_VERSION,
    MammaryClusterStateRecord,
    MammaryTransitionSpec,
    resolve_multimodal_pas_tier,
    validate_mammary_longitudinal_cohort,
)


def test_mammary_contract_valid_cohort() -> None:
    records = [
        MammaryClusterStateRecord(
            sample_cluster="E16_Mammary.cluster_1",
            sample_id="E16_Mammary",
            cluster_id="cluster_1",
            study_id="Giraddi_2018",
            stage_label="Embryonic E16",
            longitudinal_state="Ontogeny_Basal_E16_P4",
            empirical_lineage="Basal / Myoepithelial",
            n_cells=120,
            mean_total_umi=4200.0,
            has_sierra_support=True,
        ),
        MammaryClusterStateRecord(
            sample_cluster="Puberty_Rep1.cluster_2",
            sample_id="Puberty_Rep1",
            cluster_id="cluster_2",
            study_id="Pal_2017",
            stage_label="Puberty 5wk",
            longitudinal_state="Puberty_Ductal_5wk",
            empirical_lineage="Basal / Myoepithelial",
            n_cells=450,
            mean_total_umi=3800.0,
            has_scapture_support=True,
            has_sierra_support=True,
        ),
    ]
    transitions = [
        MammaryTransitionSpec(
            transition_id="tau_1_ontogeny_to_puberty_basal",
            source_state="Ontogeny_Basal_E16_P4",
            target_state="Puberty_Ductal_5wk",
            lineage_branch="Basal / Myoepithelial",
            source_clusters=("E16_Mammary.cluster_1",),
            target_clusters=("Puberty_Rep1.cluster_2",),
            allow_cell_level_pairing=False,
        )
    ]
    report = validate_mammary_longitudinal_cohort(records, transitions)
    assert report.passed is True
    assert report.contract_version == MAMMARY_CONTRACT_VERSION
    assert report.n_clusters_qc_passing == 2
    assert report.n_transitions_valid == 1
    assert len(CANONICAL_MAMMARY_STATES) == 11
    assert len(CANONICAL_MAMMARY_TRANSITIONS) == 7


def test_mammary_contract_rejects_cell_pairing_and_time_reversal() -> None:
    records = [
        MammaryClusterStateRecord(
            sample_cluster="L_1.cluster_7",
            sample_id="L_1",
            cluster_id="cluster_7",
            study_id="Bach_2017",
            stage_label="Lactation 6dpp",
            longitudinal_state="Lactation_Alveolar_6dpp",
            empirical_lineage="Alveolar Secretory (Lactating)",
            n_cells=199,
            mean_total_umi=15200.0,
        ),
        MammaryClusterStateRecord(
            sample_cluster="G_1.cluster_3",
            sample_id="G_1",
            cluster_id="cluster_3",
            study_id="Bach_2017",
            stage_label="Gestation 14.5dpc",
            longitudinal_state="Gestation_Alveolar_14.5dpc",
            empirical_lineage="Alveolar Secretory (Lactating)",
            n_cells=310,
            mean_total_umi=8900.0,
        ),
    ]
    bad_transitions = [
        MammaryTransitionSpec(
            transition_id="bad_reverse",
            source_state="Lactation_Alveolar_6dpp",
            target_state="Gestation_Alveolar_14.5dpc",
            lineage_branch="Alveolar Secretory (Lactating)",
            source_clusters=("L_1.cluster_7",),
            target_clusters=("G_1.cluster_3",),
            allow_cell_level_pairing=True,
        )
    ]
    report = validate_mammary_longitudinal_cohort(records, bad_transitions)
    assert report.passed is False
    assert any("allow_cell_level_pairing=True" in e for e in report.errors)
    assert any("reverses developmental time" in e for e in report.errors)


def test_mammary_contract_requires_valid_transition_cluster_joins() -> None:
    records = [
        MammaryClusterStateRecord(
            sample_cluster="source",
            sample_id="source",
            cluster_id="cluster_1",
            study_id="study",
            stage_label="E16",
            longitudinal_state="Ontogeny_Basal_E16_P4",
            empirical_lineage="Basal / Myoepithelial",
            n_cells=100,
            mean_total_umi=1000,
        ),
        MammaryClusterStateRecord(
            sample_cluster="target",
            sample_id="target",
            cluster_id="cluster_2",
            study_id="study",
            stage_label="5wk",
            longitudinal_state="Puberty_Ductal_5wk",
            empirical_lineage="Basal / Myoepithelial",
            n_cells=100,
            mean_total_umi=1000,
        ),
    ]
    transition = MammaryTransitionSpec(
        transition_id="valid",
        source_state="Ontogeny_Basal_E16_P4",
        target_state="Puberty_Ductal_5wk",
        lineage_branch="Basal / Myoepithelial",
        source_clusters=("source",),
        target_clusters=("target",),
    )
    assert validate_mammary_longitudinal_cohort(records, [transition]).n_transitions_valid == 1

    unknown = replace(transition, source_clusters=("missing",))
    report = validate_mammary_longitudinal_cohort(records, [unknown])
    assert report.n_transitions_valid == 0
    assert any("unknown source cluster" in error for error in report.errors)

    wrong_state = replace(transition, source_clusters=("target",))
    report = validate_mammary_longitudinal_cohort(records, [wrong_state])
    assert report.n_transitions_valid == 0
    assert any("expected 'Ontogeny_Basal_E16_P4'" in error for error in report.errors)

    low_qc = replace(records[0], n_cells=1)
    report = validate_mammary_longitudinal_cohort([low_qc, records[1]], [transition])
    assert report.n_transitions_valid == 0
    assert any("non-QC-passing source cluster" in error for error in report.errors)

    unsupported = replace(records[0], has_sierra_support=False, has_scapture_support=False)
    report = validate_mammary_longitudinal_cohort([unsupported, records[1]], [transition])
    assert report.n_transitions_valid == 0
    assert any("non-QC-passing source cluster" in error for error in report.errors)


def test_resolve_multimodal_pas_tier() -> None:
    mod_class, tier_id, factor = resolve_multimodal_pas_tier(
        sierra_coord=10050,
        scapture_coords=[10085, 14200],
        scapture_region_types=["exonic", "intronic"],
        scapture_has_hexamer=[True, False],
        max_distance_bp=200,
    )
    assert mod_class == "SCAPTURE_DeepPASS_Concordant_Hexamer"
    assert factor == 1.00
    assert tier_id >= 0

    mod_ipa, _, factor_ipa = resolve_multimodal_pas_tier(
        sierra_coord=None,
        scapture_coords=[14200],
        scapture_region_types=["intronic"],
        scapture_has_hexamer=[True],
    )
    assert mod_ipa == "SCAPTURE_DeepPASS_Intronic_IPA"
    assert factor_ipa == 0.88


def test_mammary_v02_epochs_consensus_states_and_ot_validation():
    from utrnnet.contracts import (
        CANONICAL_MAMMARY_CONSENSUS_STATES_V02,
        CANONICAL_MAMMARY_EPOCHS_V02,
        MAMMARY_CONTRACT_V02_VERSION,
        MammaryOTTransitionSpec,
        MammaryV02StateRecord,
        validate_mammary_v02_cohort,
    )

    assert MAMMARY_CONTRACT_V02_VERSION == "mammary-longitudinal/v0.2"
    assert len(CANONICAL_MAMMARY_EPOCHS_V02) == 8
    assert len(CANONICAL_MAMMARY_CONSENSUS_STATES_V02) == 17

    records = [
        MammaryV02StateRecord(
            sample_cluster="E5_AlvLP",
            sample_id="G_1",
            cluster_id="c1",
            study_id="Bach_2017",
            epoch_label="E5_Gestation_14.5dpc",
            consensus_state="Alveolar_Luminal_Progenitor",
            empirical_lineage="Alveolar Secretory (Lactating)",
            n_cells=120,
            mean_total_umi=2500.0,
        ),
        MammaryV02StateRecord(
            sample_cluster="E6_AlvSec",
            sample_id="L_1",
            cluster_id="c2",
            study_id="Bach_2017",
            epoch_label="E6_Lactation_6dpp",
            consensus_state="Alveolar_Secretory_Csn2",
            empirical_lineage="Alveolar Secretory (Lactating)",
            n_cells=200,
            mean_total_umi=4100.0,
        ),
    ]
    ot_tr = MammaryOTTransitionSpec(
        transition_id="ot_e5_e6",
        source_epoch="E5_Gestation_14.5dpc",
        target_epoch="E6_Lactation_6dpp",
        lineage_branch="Alveolar Secretory (Lactating)",
        source_states=("Alveolar_Luminal_Progenitor",),
        target_states=("Alveolar_Secretory_Csn2",),
        transport_mass=0.89,
    )
    rep = validate_mammary_v02_cohort(records, [ot_tr])
    assert rep.passed is True
    assert rep.contract_version == "mammary-longitudinal/v0.2"
    assert rep.n_transitions_valid == 1

    bad_pairing = replace(ot_tr, allow_cell_level_pairing=True)
    assert validate_mammary_v02_cohort(records, [bad_pairing]).passed is False

    bad_reversal = replace(
        ot_tr,
        source_epoch="E6_Lactation_6dpp",
        target_epoch="E5_Gestation_14.5dpc",
    )
    assert validate_mammary_v02_cohort(records, [bad_reversal]).passed is False

    bad_lineage = replace(ot_tr, lineage_branch="Basal / Myoepithelial")
    bad_lineage_rep = validate_mammary_v02_cohort(records, [bad_lineage])
    assert bad_lineage_rep.passed is False
    assert any("matching lineage" in err for err in bad_lineage_rep.errors)
