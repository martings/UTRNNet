"""Coupled longitudinal differentiation and 5-channel aUTR-gated counterfactual perturbation rollout."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, Iterator, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from utrnnet.data.factorized_mammary import N_EPOCHS, FactorizedMammaryBatch
from utrnnet.models.longitudinal_field import (
    CR2_FATE_SLICE,
    EPOCH_IDX_TO_LABEL,
    LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY,
    LongitudinalRolloutResult,
    MammaryLongitudinalVectorField,
    assert_no_cell_level_pairing,
)
from utrnnet.models.perturbation_v02 import (
    UTRNNetV02PerturbationModel,
    build_perturbation_dosage,
    extract_cis_region_topology,
    find_regulator_indices,
)
from utrnnet.models.simplex_field import UTRNNetV02Output

if TYPE_CHECKING:
    from utrnnet.evaluation.longitudinal_benchmarks import UTRNNetV02VectorField

COUPLED_VALIDATION_STAGE: str = "mechanistic_counterfactual_rollout"


@dataclass
class CoupledCounterfactualStep:
    """Single epoch-horizon snapshot comparing baseline and counterfactual perturbed rollout."""

    horizon_idx: int
    epoch_idx: int
    epoch_label: str
    baseline_state: torch.Tensor
    perturbed_state: torch.Tensor
    baseline_regulators: torch.Tensor
    perturbed_regulators: torch.Tensor
    baseline_pas_probs: torch.Tensor
    perturbed_pas_probs: torch.Tensor
    delta_pas_probs: torch.Tensor
    baseline_log1p_mu_gene: torch.Tensor
    perturbed_log1p_mu_gene: torch.Tensor
    delta_log1p_mu: torch.Tensor
    baseline_shortening_index: torch.Tensor
    perturbed_shortening_index: torch.Tensor
    delta_si: torch.Tensor
    baseline_m_genomic: torch.Tensor
    perturbed_m_genomic: torch.Tensor
    delta_m_genomic: torch.Tensor
    baseline_ipa_fraction: torch.Tensor
    perturbed_ipa_fraction: torch.Tensor
    delta_ipa: torch.Tensor
    autr_retention_weight: torch.Tensor
    delta_decay_rate: torch.Tensor
    delta_utr_survival: torch.Tensor
    channel_responses: torch.Tensor
    baseline_apa_metrics: dict[str, torch.Tensor] = field(default_factory=dict)
    perturbed_apa_metrics: dict[str, torch.Tensor] = field(default_factory=dict)
    allow_cell_level_pairing: bool = False
    validation_stage: str = COUPLED_VALIDATION_STAGE

    def __post_init__(self) -> None:
        assert_no_cell_level_pairing(
            self.allow_cell_level_pairing,
            context=f"CoupledCounterfactualStep:h{self.horizon_idx}",
        )
        if not self.epoch_label:
            self.epoch_label = EPOCH_IDX_TO_LABEL.get(int(self.epoch_idx), f"E{self.epoch_idx}")
        if not str(self.validation_stage).strip():
            raise ValueError("validation_stage must be a non-empty string.")


@dataclass
class CoupledCounterfactualTrajectory:
    """Multi-horizon coupled longitudinal counterfactual rollout with strict provenance."""

    epoch_sequence: tuple[int, ...]
    steps: tuple[CoupledCounterfactualStep, ...]
    perturbation_spec: dict[str, float] = field(default_factory=dict)
    mode: str = "multiplier"
    dt: float = 1.0
    allow_cell_level_pairing: bool = False
    validation_stage: str = COUPLED_VALIDATION_STAGE
    epistemic_boundary: str = LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert_no_cell_level_pairing(
            self.allow_cell_level_pairing,
            context="CoupledCounterfactualTrajectory",
        )
        self.epoch_sequence = tuple(int(e) for e in self.epoch_sequence)
        self.steps = tuple(self.steps)
        if not self.epoch_sequence:
            raise ValueError("epoch_sequence must not be empty.")
        if len(self.steps) != len(self.epoch_sequence):
            raise ValueError(
                f"steps length ({len(self.steps)}) must match epoch_sequence length ({len(self.epoch_sequence)})."
            )
        for step in self.steps:
            assert_no_cell_level_pairing(
                step.allow_cell_level_pairing,
                context=f"CoupledCounterfactualStep:h{step.horizon_idx}",
            )
        self.perturbation_spec, self.dt = _validate_finite_interventions(
            self.perturbation_spec,
            self.mode,
            self.dt,
        )
        if not str(self.validation_stage).strip():
            raise ValueError("validation_stage must be a non-empty string.")

    @property
    def n_horizons(self) -> int:
        return len(self.steps)

    @property
    def baseline_states(self) -> torch.Tensor:
        return torch.stack([s.baseline_state for s in self.steps], dim=0)

    @property
    def perturbed_states(self) -> torch.Tensor:
        return torch.stack([s.perturbed_state for s in self.steps], dim=0)

    @property
    def baseline_regulators(self) -> torch.Tensor:
        return torch.stack([s.baseline_regulators for s in self.steps], dim=0)

    @property
    def perturbed_regulators(self) -> torch.Tensor:
        return torch.stack([s.perturbed_regulators for s in self.steps], dim=0)

    @property
    def baseline_pas_probs(self) -> torch.Tensor:
        return torch.stack([s.baseline_pas_probs for s in self.steps], dim=0)

    @property
    def perturbed_pas_probs(self) -> torch.Tensor:
        return torch.stack([s.perturbed_pas_probs for s in self.steps], dim=0)

    @property
    def delta_pas_probs(self) -> torch.Tensor:
        return torch.stack([s.delta_pas_probs for s in self.steps], dim=0)

    @property
    def baseline_log1p_mu_gene(self) -> torch.Tensor:
        return torch.stack([s.baseline_log1p_mu_gene for s in self.steps], dim=0)

    @property
    def perturbed_log1p_mu_gene(self) -> torch.Tensor:
        return torch.stack([s.perturbed_log1p_mu_gene for s in self.steps], dim=0)

    @property
    def delta_log1p_mu(self) -> torch.Tensor:
        return torch.stack([s.delta_log1p_mu for s in self.steps], dim=0)

    @property
    def baseline_shortening_index(self) -> torch.Tensor:
        return torch.stack([s.baseline_shortening_index for s in self.steps], dim=0)

    @property
    def perturbed_shortening_index(self) -> torch.Tensor:
        return torch.stack([s.perturbed_shortening_index for s in self.steps], dim=0)

    @property
    def delta_si(self) -> torch.Tensor:
        return torch.stack([s.delta_si for s in self.steps], dim=0)

    @property
    def baseline_m_genomic(self) -> torch.Tensor:
        return torch.stack([s.baseline_m_genomic for s in self.steps], dim=0)

    @property
    def perturbed_m_genomic(self) -> torch.Tensor:
        return torch.stack([s.perturbed_m_genomic for s in self.steps], dim=0)

    @property
    def delta_m_genomic(self) -> torch.Tensor:
        return torch.stack([s.delta_m_genomic for s in self.steps], dim=0)

    @property
    def baseline_ipa_fraction(self) -> torch.Tensor:
        return torch.stack([s.baseline_ipa_fraction for s in self.steps], dim=0)

    @property
    def perturbed_ipa_fraction(self) -> torch.Tensor:
        return torch.stack([s.perturbed_ipa_fraction for s in self.steps], dim=0)

    @property
    def delta_ipa(self) -> torch.Tensor:
        return torch.stack([s.delta_ipa for s in self.steps], dim=0)

    @property
    def autr_retention_weight(self) -> torch.Tensor:
        return torch.stack([s.autr_retention_weight for s in self.steps], dim=0)

    @property
    def delta_decay_rate(self) -> torch.Tensor:
        return torch.stack([s.delta_decay_rate for s in self.steps], dim=0)

    @property
    def delta_utr_survival(self) -> torch.Tensor:
        return torch.stack([s.delta_utr_survival for s in self.steps], dim=0)


def _resolve_vector_field(
    vector_field_model: UTRNNetV02VectorField | MammaryLongitudinalVectorField,
) -> MammaryLongitudinalVectorField:
    if isinstance(vector_field_model, MammaryLongitudinalVectorField):
        return vector_field_model
    inner = getattr(vector_field_model, "field", None)
    if isinstance(inner, MammaryLongitudinalVectorField):
        return inner
    raise TypeError(
        "vector_field_model must be a `UTRNNetV02VectorField` or `MammaryLongitudinalVectorField`, "
        f"got {type(vector_field_model).__name__}."
    )


def _module_device(module: nn.Module) -> torch.device:
    for p in module.parameters():
        return p.device
    for b in module.buffers():
        return b.device
    return torch.device("cpu")


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    return tensor if tensor.device == device else tensor.to(device)


def _move_v02_output_to_device(out: UTRNNetV02Output, device: torch.device) -> UTRNNetV02Output:
    if out.pas_probs.device == device:
        return out
    return UTRNNetV02Output(
        pas_logits=out.pas_logits.to(device),
        pas_concentrations=out.pas_concentrations.to(device),
        pas_probs=out.pas_probs.to(device),
        log1p_mu_gene=out.log1p_mu_gene.to(device),
        log1p_mu_cp10k=out.log1p_mu_cp10k.to(device),
        mu_gene=out.mu_gene.to(device),
        mu_isoform=out.mu_isoform.to(device),
        log1p_mu_isoform=out.log1p_mu_isoform.to(device),
        tx_drive=out.tx_drive.to(device),
        utr_survival_gene=out.utr_survival_gene.to(device),
        psi_aubp_pas=out.psi_aubp_pas.to(device),
        psi_ipa_pas=out.psi_ipa_pas.to(device),
        apa_metrics={k: v.to(device) for k, v in out.apa_metrics.items()},
    )


@contextmanager
def _temporary_eval_mode(*modules: nn.Module) -> Iterator[None]:
    """Run deterministic inference in eval mode and restore callers' `.training` flags."""
    prev_modes = [(m, m.training) for m in modules]
    try:
        for m, _ in prev_modes:
            m.eval()
        yield
    finally:
        for m, was_training in prev_modes:
            m.train(was_training)


_SUPPORTED_PERTURBATION_MODES: tuple[str, ...] = ("multiplier", "delta")


def _coerce_finite_real(value: Any, *, name: str) -> float:
    """Validate and convert a scalar value to a finite float, rejecting booleans and non-reals."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


def _validate_finite_interventions(
    perturbations: dict[str, float] | None,
    mode: str,
    dt: float,
) -> tuple[dict[str, float], float]:
    """Validate intervention mode, finite positive dt, and finite real perturbation dosages."""
    if not isinstance(mode, str) or mode not in _SUPPORTED_PERTURBATION_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'multiplier' or 'delta'.")
    dt_val = _coerce_finite_real(dt, name="dt")
    if dt_val <= 0.0:
        raise ValueError(f"dt must be finite and > 0, got {dt!r}.")
    pert_spec: dict[str, float] = {}
    if perturbations is not None:
        if not hasattr(perturbations, "items"):
            raise ValueError(f"perturbations must be a mapping or None, got {type(perturbations).__name__}.")
        for k, v in perturbations.items():
            key = str(k)
            pert_spec[key] = _coerce_finite_real(v, name=f"perturbations[{key!r}]")
    return pert_spec, dt_val


def _integrate_step_with_dt(
    field: MammaryLongitudinalVectorField,
    src_state: torch.Tensor,
    src_reg: torch.Tensor,
    v_intrinsic: torch.Tensor,
    src_epoch_idx: int,
    tgt_epoch_idx: int,
    *,
    dt: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if math.isclose(dt, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return field._integrate_step(
            src_state,
            src_reg,
            v_intrinsic,
            src_epoch_idx=src_epoch_idx,
            tgt_epoch_idx=tgt_epoch_idx,
        )

    bsz = src_state.shape[0]
    dev = src_state.device
    dtype = src_state.dtype

    cont = (src_state[:, 0:3] - field.cont_shift) / field.cont_scale
    f_probs_0 = src_state[:, CR2_FATE_SLICE].clamp(min=1e-4)
    f_probs_0 = f_probs_0 / f_probs_0.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    f_logits = torch.log(f_probs_0)
    reg = src_reg

    denom = float(max(N_EPOCHS - 1, 1))
    src_ep_norm = float(np.clip(src_epoch_idx, 0, N_EPOCHS - 1)) / denom
    tgt_ep_norm = float(np.clip(tgt_epoch_idx, 0, N_EPOCHS - 1)) / denom
    dt_ep_norm = tgt_ep_norm - src_ep_norm
    ep_cond = torch.tensor([src_ep_norm, tgt_ep_norm, dt_ep_norm], device=dev, dtype=dtype).unsqueeze(0).expand(bsz, -1)

    tgt_oh = torch.zeros((bsz, N_EPOCHS), device=dev, dtype=dtype)
    tgt_oh[:, int(np.clip(tgt_epoch_idx, 0, N_EPOCHS - 1))] = 1.0

    h_step = float(dt) / float(field.n_substeps)
    for step_k in range(field.n_substeps):
        t0 = torch.tensor(step_k * h_step, device=dev, dtype=dtype)
        k1_c, k1_f, k1_r = field.velocity_net(t0, cont, f_logits, reg, v_intrinsic, ep_cond)
        if field.integrator == "euler":
            cont = cont + h_step * k1_c
            f_logits = f_logits + h_step * k1_f
            reg = reg + h_step * k1_r
        else:
            t1 = torch.tensor((step_k + 1) * h_step, device=dev, dtype=dtype)
            k2_c, k2_f, k2_r = field.velocity_net(
                t1,
                cont + h_step * k1_c,
                f_logits + h_step * k1_f,
                (reg + h_step * k1_r).clamp(min=0.0),
                v_intrinsic,
                ep_cond,
            )
            cont = cont + 0.5 * h_step * (k1_c + k2_c)
            f_logits = f_logits + 0.5 * h_step * (k1_f + k2_f)
            reg = reg + 0.5 * h_step * (k1_r + k2_r)

    cont_phys = cont * field.cont_scale + field.cont_shift
    pred_cr_fates = F.softmax(f_logits, dim=-1)
    pred_next_state = torch.cat(
        [
            cont_phys[:, 0:1].clamp(0.0, 1.0),
            cont_phys[:, 1:3],
            pred_cr_fates,
            src_state[:, 7:8],
            tgt_oh,
        ],
        dim=-1,
    )
    pred_next_reg = reg.clamp(min=0.0)
    return pred_next_state, pred_next_reg, pred_cr_fates


def _rollout_baseline_with_dt(
    field: MammaryLongitudinalVectorField,
    scaffold: HeteroData,
    init_state_vectors: torch.Tensor,
    init_regulator_dosage: torch.Tensor,
    pas_to_gene_idx: torch.Tensor,
    pas_relative_pos: torch.Tensor,
    pas_rank_pos: torch.Tensor,
    pas_site_class: torch.Tensor,
    *,
    epoch_sequence: tuple[int, ...],
    pas_reliable_mask: torch.Tensor | None,
    total_umi_per_sample: torch.Tensor | None,
    v_intrinsic: torch.Tensor,
    dt: float,
) -> LongitudinalRolloutResult:
    if math.isclose(dt, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return field.rollout(
            scaffold,
            init_state_vectors,
            init_regulator_dosage,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            epoch_sequence=epoch_sequence,
            pas_reliable_mask=pas_reliable_mask,
            total_umi_per_sample=total_umi_per_sample,
        )

    cur_s = init_state_vectors
    cur_r = init_regulator_dosage
    out0 = field.simplex_model(
        scaffold,
        cur_s,
        cur_r,
        pas_to_gene_idx,
        pas_relative_pos,
        pas_rank_pos,
        pas_site_class,
        pas_reliable_mask=pas_reliable_mask,
        total_umi_per_sample=total_umi_per_sample,
        v_intrinsic=v_intrinsic,
    )
    states = [cur_s]
    regs = [cur_r]
    probs = [out0.pas_probs]
    mus = [out0.log1p_mu_cp10k]
    apas = [out0.apa_metrics]

    for k in range(len(epoch_sequence) - 1):
        cur_s, cur_r, _ = _integrate_step_with_dt(
            field,
            cur_s,
            cur_r,
            v_intrinsic,
            src_epoch_idx=epoch_sequence[k],
            tgt_epoch_idx=epoch_sequence[k + 1],
            dt=dt,
        )
        out_k = field.simplex_model(
            scaffold,
            cur_s,
            cur_r,
            pas_to_gene_idx,
            pas_relative_pos,
            pas_rank_pos,
            pas_site_class,
            pas_reliable_mask=None,
            total_umi_per_sample=total_umi_per_sample,
            v_intrinsic=v_intrinsic,
        )
        states.append(cur_s)
        regs.append(cur_r)
        probs.append(out_k.pas_probs)
        mus.append(out_k.log1p_mu_cp10k)
        apas.append(out_k.apa_metrics)

    return LongitudinalRolloutResult(
        epoch_sequence=list(epoch_sequence),
        states=states,
        regulators=regs,
        pas_probs=probs,
        log1p_mu_gene=mus,
        apa_metrics=apas,
    )


class CoupledLongitudinalPerturbationRollout(nn.Module):
    """Couples closed-loop longitudinal ODE integration with 5-channel aUTR-gated perturbation response."""

    epistemic_boundary: str = LONGITUDINAL_FIELD_EPISTEMIC_BOUNDARY

    def __init__(
        self,
        vector_field_model: UTRNNetV02VectorField | MammaryLongitudinalVectorField,
        perturbation_model: UTRNNetV02PerturbationModel,
        *,
        allow_cell_level_pairing: bool = False,
    ) -> None:
        super().__init__()
        assert_no_cell_level_pairing(
            allow_cell_level_pairing,
            context="CoupledLongitudinalPerturbationRollout",
        )
        field = _resolve_vector_field(vector_field_model)
        assert_no_cell_level_pairing(
            getattr(vector_field_model, "allow_cell_level_pairing", False),
            context="CoupledLongitudinalPerturbationRollout.vector_field_model",
        )
        assert_no_cell_level_pairing(
            getattr(field, "allow_cell_level_pairing", False),
            context="CoupledLongitudinalPerturbationRollout.field",
        )
        if not isinstance(perturbation_model, UTRNNetV02PerturbationModel):
            raise TypeError(
                "perturbation_model must be a `UTRNNetV02PerturbationModel`, "
                f"got {type(perturbation_model).__name__}."
            )

        self.vector_field_model = vector_field_model
        self.perturbation_model = perturbation_model
        self.allow_cell_level_pairing = False

    @property
    def field(self) -> MammaryLongitudinalVectorField:
        return _resolve_vector_field(self.vector_field_model)

    @torch.no_grad()
    def rollout(
        self,
        scaffold: HeteroData | None,
        anchor_batch: FactorizedMammaryBatch | Any,
        *,
        epoch_sequence: Sequence[int] = (4, 5, 6),
        perturbations: dict[str, float] | None = None,
        mode: str = "multiplier",
        dt: float = 1.0,
        allow_cell_level_pairing: bool = False,
    ) -> CoupledCounterfactualTrajectory:
        """Roll out baseline and perturbed trajectories and evaluate 5-channel cis-gated responses."""
        assert_no_cell_level_pairing(
            allow_cell_level_pairing,
            context="CoupledLongitudinalPerturbationRollout.rollout",
        )
        pert_spec, dt_val = _validate_finite_interventions(perturbations, mode, dt)
        assert_no_cell_level_pairing(
            getattr(anchor_batch, "allow_cell_level_pairing", False),
            context="CoupledLongitudinalPerturbationRollout.anchor_batch",
        )
        if hasattr(anchor_batch, "src_batch") and not hasattr(anchor_batch, "state_vectors"):
            anchor_batch = anchor_batch.src_batch
            assert_no_cell_level_pairing(
                getattr(anchor_batch, "allow_cell_level_pairing", False),
                context="CoupledLongitudinalPerturbationRollout.anchor_batch.src_batch",
            )

        sc = scaffold if scaffold is not None else getattr(anchor_batch, "scaffold_graph", None)
        if sc is None:
            raise ValueError("A `scaffold` HeteroData graph must be provided or attached to `anchor_batch`.")

        ep_seq = tuple(int(e) for e in epoch_sequence)
        if len(ep_seq) < 2:
            raise ValueError("epoch_sequence must contain at least 2 epochs.")
        for ep in ep_seq:
            if not 0 <= ep < N_EPOCHS:
                raise ValueError(f"Epoch index {ep} out of valid range [0, {N_EPOCHS - 1}].")

        vf_field = self.field
        vf_dev = _module_device(self.vector_field_model)
        pert_dev = _module_device(self.perturbation_model)
        out_dev = pert_dev if pert_dev.type == "cuda" else vf_dev

        # Always clone scaffolds and extract individual batch tensors cleanly so caller CPU inputs are untouched.
        sc_vf = sc.clone().to(vf_dev)
        sc_pert = sc_vf if pert_dev == vf_dev else sc.clone().to(pert_dev)

        anchor_state_vf = anchor_batch.state_vectors.detach().to(vf_dev)
        anchor_reg_vf = anchor_batch.regulator_dosage.detach().to(vf_dev)
        p2g_vf = anchor_batch.pas_to_gene_idx.detach().to(vf_dev, dtype=torch.long)
        rel_pos_vf = anchor_batch.pas_relative_pos.detach().to(vf_dev)
        rank_pos_vf = anchor_batch.pas_rank_pos.detach().to(vf_dev)
        s_cls_vf = anchor_batch.pas_site_class.detach().to(vf_dev, dtype=torch.long)
        pas_rel_raw = getattr(anchor_batch, "pas_reliable_mask", None)
        pas_rel_vf = pas_rel_raw.detach().to(vf_dev) if pas_rel_raw is not None else None
        total_umi_raw = getattr(anchor_batch, "total_umi_per_sample", None)
        total_umi_vf = total_umi_raw.detach().to(vf_dev) if total_umi_raw is not None else None

        p2g_pert = _to_device(p2g_vf, pert_dev)
        rel_pos_pert = _to_device(rel_pos_vf, pert_dev)
        rank_pos_pert = _to_device(rank_pos_vf, pert_dev)
        s_cls_pert = _to_device(s_cls_vf, pert_dev)
        pas_rel_pert = _to_device(pas_rel_vf, pert_dev) if pas_rel_vf is not None else None
        total_umi_pert = _to_device(total_umi_vf, pert_dev) if total_umi_vf is not None else None

        # Prevent stale id()-keyed incidence caches when callers pass mutated scaffolds.
        vf_field.simplex_model._cached_scaffold_id = None
        self.perturbation_model.simplex_model._cached_scaffold_id = None

        intervened_indices: list[int] = []
        seen_idx: set[int] = set()
        for sym in pert_spec:
            idxs = find_regulator_indices(sc_vf, sym)
            if not idxs:
                raise KeyError(f"Regulator {sym!r} not found in scaffold regulator/cpa_factor nodes.")
            for idx in idxs:
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    intervened_indices.append(idx)

        with _temporary_eval_mode(self.vector_field_model, self.perturbation_model):
            v_iv_vf = vf_field.simplex_model._get_v_intrinsic(sc_vf, vf_dev)
            v_iv_pert = (
                v_iv_vf
                if pert_dev == vf_dev
                else self.perturbation_model.simplex_model._get_v_intrinsic(sc_pert, pert_dev)
            )
            topo = extract_cis_region_topology(sc_pert, pas_to_gene_idx=p2g_pert)

            base_rollout = _rollout_baseline_with_dt(
                vf_field,
                sc_vf,
                anchor_state_vf,
                anchor_reg_vf,
                p2g_vf,
                rel_pos_vf,
                rank_pos_vf,
                s_cls_vf,
                epoch_sequence=ep_seq,
                pas_reliable_mask=pas_rel_vf,
                total_umi_per_sample=total_umi_vf,
                v_intrinsic=v_iv_vf,
                dt=dt_val,
            )

            steps: list[CoupledCounterfactualStep] = []
            pert_state_vf = anchor_state_vf.clone()
            pert_reg_vf = build_perturbation_dosage(anchor_reg_vf, sc_vf, pert_spec, mode=mode)
            if not torch.isfinite(pert_reg_vf).all():
                raise ValueError(
                    "Non-finite perturbed regulator dosage produced; intervention values may overflow tensor dtype."
                )

            for h, ep_idx in enumerate(ep_seq):
                base_state_h_vf = base_rollout.states[h]
                base_reg_h_vf = base_rollout.regulators[h]

                if h > 0:
                    pert_state_vf, pert_reg_ode_vf, _ = _integrate_step_with_dt(
                        vf_field,
                        pert_state_vf,
                        pert_reg_vf,
                        v_iv_vf,
                        src_epoch_idx=ep_seq[h - 1],
                        tgt_epoch_idx=ep_idx,
                        dt=dt_val,
                    )
                    pert_reg_vf = pert_reg_ode_vf.clone()
                    if intervened_indices:
                        pert_reg_target_vf = build_perturbation_dosage(
                            base_reg_h_vf, sc_vf, pert_spec, mode=mode
                        )
                        pert_reg_vf[:, intervened_indices] = pert_reg_target_vf[:, intervened_indices]
                        if not torch.isfinite(pert_reg_vf[:, intervened_indices]).all():
                            raise ValueError(
                                "Non-finite perturbed regulator dosage produced; "
                                "intervention values may overflow tensor dtype."
                            )

                # Isolate counterfactual dosage delta strictly to intervened regulators so non-intervened
                # ODE coupling cannot bypass physical aUTR survival gating on unperturbed targets.
                reg_base_ref_vf = pert_reg_vf.clone()
                if intervened_indices:
                    reg_base_ref_vf[:, intervened_indices] = base_reg_h_vf[:, intervened_indices]

                h_pas_rel_vf = pas_rel_vf if h == 0 else None
                h_pas_rel_pert = pas_rel_pert if h == 0 else None

                base_out_vf = vf_field.simplex_model(
                    sc_vf,
                    base_state_h_vf,
                    base_reg_h_vf,
                    p2g_vf,
                    rel_pos_vf,
                    rank_pos_vf,
                    s_cls_vf,
                    pas_reliable_mask=h_pas_rel_vf,
                    total_umi_per_sample=total_umi_vf,
                    v_intrinsic=v_iv_vf,
                )

                pert_state_pert = _to_device(pert_state_vf, pert_dev)
                reg_base_ref_pert = _to_device(reg_base_ref_vf, pert_dev)
                pert_reg_pert = _to_device(pert_reg_vf, pert_dev)
                base_out_pert = _move_v02_output_to_device(base_out_vf, pert_dev)

                z_dict = self.perturbation_model.simplex_model.encoder(
                    sc_pert, pert_state_pert, reg_base_ref_pert, v_iv_pert
                )
                z_gene = z_dict["gene"]
                z_pas = z_dict["pas"]
                z_rr = z_dict.get(
                    "regulatory_region",
                    torch.zeros(
                        (pert_state_pert.shape[0], 0, self.perturbation_model.hidden_channels),
                        device=pert_dev,
                        dtype=z_gene.dtype,
                    ),
                )

                pert_out = self.perturbation_model.perturbation_head(
                    z_gene=z_gene,
                    z_pas=z_pas,
                    z_rr=z_rr,
                    state_vectors=pert_state_pert,
                    base_out=base_out_pert,
                    base_regulator_dosage=reg_base_ref_pert,
                    pert_regulator_dosage=pert_reg_pert,
                    v_intrinsic=v_iv_pert,
                    topo=topo,
                    pas_to_gene_idx=p2g_pert,
                    pas_relative_pos=rel_pos_pert,
                    pas_rank_pos=rank_pos_pert,
                    pas_site_class=s_cls_pert,
                    pas_reliable_mask=h_pas_rel_pert,
                    total_umi_per_sample=total_umi_pert,
                )

                steps.append(
                    CoupledCounterfactualStep(
                        horizon_idx=h,
                        epoch_idx=ep_idx,
                        epoch_label=EPOCH_IDX_TO_LABEL.get(ep_idx, f"E{ep_idx}"),
                        baseline_state=_to_device(base_state_h_vf, out_dev),
                        perturbed_state=_to_device(pert_state_vf, out_dev),
                        baseline_regulators=_to_device(base_reg_h_vf, out_dev),
                        perturbed_regulators=_to_device(pert_reg_vf, out_dev),
                        baseline_pas_probs=_to_device(pert_out.baseline_output.pas_probs, out_dev),
                        perturbed_pas_probs=_to_device(pert_out.perturbed_output.pas_probs, out_dev),
                        delta_pas_probs=_to_device(pert_out.delta_pas_probs, out_dev),
                        baseline_log1p_mu_gene=_to_device(pert_out.baseline_output.log1p_mu_cp10k, out_dev),
                        perturbed_log1p_mu_gene=_to_device(pert_out.perturbed_output.log1p_mu_cp10k, out_dev),
                        delta_log1p_mu=_to_device(pert_out.delta_log1p_mu, out_dev),
                        baseline_shortening_index=_to_device(
                            pert_out.baseline_output.apa_metrics["shortening_index"], out_dev
                        ),
                        perturbed_shortening_index=_to_device(
                            pert_out.perturbed_output.apa_metrics["shortening_index"], out_dev
                        ),
                        delta_si=_to_device(pert_out.delta_apa_metrics["shortening_index"], out_dev),
                        baseline_m_genomic=_to_device(
                            pert_out.baseline_output.apa_metrics["magnetization_genomic"], out_dev
                        ),
                        perturbed_m_genomic=_to_device(
                            pert_out.perturbed_output.apa_metrics["magnetization_genomic"], out_dev
                        ),
                        delta_m_genomic=_to_device(pert_out.delta_apa_metrics["magnetization_genomic"], out_dev),
                        baseline_ipa_fraction=_to_device(
                            pert_out.baseline_output.apa_metrics["ipa_fraction"], out_dev
                        ),
                        perturbed_ipa_fraction=_to_device(
                            pert_out.perturbed_output.apa_metrics["ipa_fraction"], out_dev
                        ),
                        delta_ipa=_to_device(pert_out.delta_apa_metrics["ipa_fraction"], out_dev),
                        autr_retention_weight=_to_device(pert_out.autr_retention_weight, out_dev),
                        delta_decay_rate=_to_device(pert_out.delta_decay_rate, out_dev),
                        delta_utr_survival=_to_device(pert_out.delta_utr_survival, out_dev),
                        channel_responses=_to_device(pert_out.channel_responses, out_dev),
                        baseline_apa_metrics={
                            k: _to_device(v, out_dev) for k, v in pert_out.baseline_output.apa_metrics.items()
                        },
                        perturbed_apa_metrics={
                            k: _to_device(v, out_dev) for k, v in pert_out.perturbed_output.apa_metrics.items()
                        },
                        allow_cell_level_pairing=False,
                        validation_stage=COUPLED_VALIDATION_STAGE,
                    )
                )

        return CoupledCounterfactualTrajectory(
            epoch_sequence=ep_seq,
            steps=tuple(steps),
            perturbation_spec=pert_spec,
            mode=mode,
            dt=dt_val,
            allow_cell_level_pairing=False,
            validation_stage=COUPLED_VALIDATION_STAGE,
            epistemic_boundary=self.epistemic_boundary,
            metadata={
                "n_samples": int(anchor_state_vf.shape[0]),
                "intervened_indices": intervened_indices,
                "vf_device": str(vf_dev),
                "pert_device": str(pert_dev),
                "output_device": str(out_dev),
            },
        )

    def forward(
        self,
        scaffold: HeteroData | None,
        anchor_batch: FactorizedMammaryBatch | Any,
        *,
        epoch_sequence: Sequence[int] = (4, 5, 6),
        perturbations: dict[str, float] | None = None,
        mode: str = "multiplier",
        dt: float = 1.0,
        allow_cell_level_pairing: bool = False,
    ) -> CoupledCounterfactualTrajectory:
        """Forward alias enforcing `allow_cell_level_pairing=False` and delegating to `rollout`."""
        assert_no_cell_level_pairing(
            allow_cell_level_pairing,
            context="CoupledLongitudinalPerturbationRollout.forward",
        )
        return self.rollout(
            scaffold,
            anchor_batch,
            epoch_sequence=epoch_sequence,
            perturbations=perturbations,
            mode=mode,
            dt=dt,
            allow_cell_level_pairing=allow_cell_level_pairing,
        )


def simulate_coupled_longitudinal_perturbation(
    vector_field_model: UTRNNetV02VectorField | MammaryLongitudinalVectorField,
    perturbation_model: UTRNNetV02PerturbationModel,
    scaffold: HeteroData | None,
    anchor_batch: FactorizedMammaryBatch | Any,
    *,
    epoch_sequence: Sequence[int] = (4, 5, 6),
    perturbations: dict[str, float] | None = None,
    mode: str = "multiplier",
    dt: float = 1.0,
    allow_cell_level_pairing: bool = False,
) -> CoupledCounterfactualTrajectory:
    """Functional wrapper executing coupled longitudinal counterfactual rollout."""
    assert_no_cell_level_pairing(
        allow_cell_level_pairing,
        context="simulate_coupled_longitudinal_perturbation",
    )
    pert_spec, dt_val = _validate_finite_interventions(perturbations, mode, dt)
    runner = CoupledLongitudinalPerturbationRollout(
        vector_field_model,
        perturbation_model,
        allow_cell_level_pairing=allow_cell_level_pairing,
    )
    return runner.rollout(
        scaffold,
        anchor_batch,
        epoch_sequence=epoch_sequence,
        perturbations=pert_spec,
        mode=mode,
        dt=dt_val,
        allow_cell_level_pairing=allow_cell_level_pairing,
    )


__all__ = [
    "COUPLED_VALIDATION_STAGE",
    "CoupledCounterfactualStep",
    "CoupledCounterfactualTrajectory",
    "CoupledLongitudinalPerturbationRollout",
    "simulate_coupled_longitudinal_perturbation",
]
