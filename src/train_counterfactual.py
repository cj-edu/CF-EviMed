# -*- coding: utf-8 -*-
"""Final training/evaluation entry for counterfactual-guided interpretable medication prediction.

Three-file project:
  dataset.py : strict MIMIC-III evidence dataset and collator
  model.py   : frozen factual predictor and shared directed evidence Gate
  train_counterfactual.py  : final objective, training, checkpoint selection and evaluation

Default final setting:
  TP/TN representation weights = 0.6/0.4 (sum to one)
  FP/FN correction weights     = 1.0/0.0
  lambda_cf=1.0, lambda_sparse=0.5, Hard-Concrete temperature=0.33
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, asdict, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import EvidenceDataset, collate_evidence_graph, load_drugbank_prototypes, load_pickle
from model import Stage1MedicationPredictor, SharedEvidenceEdgeGate, forward_reference, forward_shared_graph, valid_edges
import config as project_config

@dataclass
class Config:
    # Data and checkpoint paths are resolved using the shared configuration.
    dataset: str = project_config.DATASET
    root: str = str(project_config.dataset_root(project_config.DATASET))
    factual_checkpoint: str = str(project_config.factual_output(project_config.DATASET, project_config.SEED) / "best_stage1.pt")
    out_dir: str = str(project_config.counterfactual_output(project_config.DATASET, project_config.SEED))

    # Runtime.
    experiment: str = "B"  # B is the final model; A remains available as the preservation-only ablation.
    seed: int = project_config.SEED
    device: int = 0  # CUDA_VISIBLE_DEVICES selects the physical GPU; this is its visible index.
    batch_size: int = 64
    num_workers: int = 0
    epochs: int = 200

    # Shared directed Gate architecture and optimization.
    gate_rank: int = 32
    gate_bias: float = 2.5
    hard_concrete_temperature: float = 0.33
    gate_lr: float = 5e-5
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    checkpoint_blocks: bool = True

    # Final objective: TP/TN weights sum to one; FP correction only.
    lambda_cf: float = 1.0
    lambda_sparse: float = 0.5
    relative_mse_weight: float = 0.5
    positive_cf_weight: float = 0.6
    negative_cf_weight: float = 0.4
    lambda_fp: float = 1.0
    lambda_fn: float = 0.0
    decision_margin: float = 0.10
    improvement_margin: float = 0.10

    # Evaluation and checkpoint feasibility.
    medication_threshold: float = 0.35
    ja_tolerance: float = 0.005
    min_correct_retention: float = 0.99
    min_embedding_cosine: float = 0.98

    # Monitoring.
    log_every: int = 25
    grad_monitor_every: int = 25
    grad_spike_multiplier: float = 5.0


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _move(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}

def _sha256(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(piece)
    return sha.hexdigest()

def _torchload(path, device='cpu'):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

def _restore_cuda_rng_states(saved_states):
    """Restore CUDA RNG states after checkpoints loaded with map_location=cuda.

    torch.load(..., map_location=device) also moves saved CUDA RNG ByteTensors
    onto the model device. torch.cuda.set_rng_state_all requires CPU uint8
    tensors, so normalize each state before restoring. If the visible GPU count
    changed between runs, restore the states that have a matching visible device.
    """
    if saved_states is None or not torch.cuda.is_available():
        return
    if isinstance(saved_states, torch.Tensor):
        saved_states = [saved_states]
    if not isinstance(saved_states, (list, tuple)):
        raise TypeError(f'Unsupported CUDA RNG checkpoint type: {type(saved_states).__name__}')

    cpu_states = []
    for index, state in enumerate(saved_states):
        if isinstance(state, torch.Tensor):
            state = state.detach().to(device='cpu', dtype=torch.uint8).contiguous()
        else:
            state = torch.as_tensor(state, dtype=torch.uint8, device='cpu').contiguous()
        if state.ndim != 1:
            raise ValueError(f'CUDA RNG state {index} must be 1-D, got shape={tuple(state.shape)}')
        cpu_states.append(state)

    visible_count = torch.cuda.device_count()
    restore_count = min(len(cpu_states), visible_count)
    if restore_count == 0:
        return
    if len(cpu_states) != visible_count:
        print(f'[CF-EviMed RNG RESTORE WARNING] checkpoint_cuda_states={len(cpu_states)} '
              f'visible_cuda_devices={visible_count}; restoring first {restore_count} state(s)',
              flush=True)
    torch.cuda.set_rng_state_all(cpu_states[:restore_count])

def _json_safe(value):
    """Convert non-finite numeric values to JSON null recursively.

    Internal optimization/selection sentinels such as +/-inf remain unchanged
    in Python variables; only their serialized representation becomes null.
    This keeps strict JSON output (allow_nan=False) without changing training.
    """
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    return value

def _write_json(path, obj):
    safe_obj = _json_safe(obj)
    Path(path).write_text(json.dumps(safe_obj, indent=2, ensure_ascii=False,
                                      allow_nan=False, default=str) + '\n', encoding='utf-8')

def _atomic_checkpoint(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + f'.partial.{os.getpid()}')
    try:
        torch.save(data, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def _load_data(cfg):
    root = Path(cfg.root)
    paths = project_config.data_paths(root)
    for label, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'{label} missing: {path}')

    ds = EvidenceDataset(
        str(paths['jsonl']), str(paths['cache']),
        require_view_mask=True, strict_cache=True,
    )

    # Dataset-size checks must be data-driven: MIMIC-III and MIMIC-IV have
    # different visit, patient, and medication counts. Keep structural checks.
    if len(ds) == 0 or int(ds.num_patients) <= 0 or int(ds.num_med) <= 0:
        raise ValueError(
            f'Empty/invalid cohort: visits={len(ds)}, '
            f'patients={ds.num_patients}, medications={ds.num_med}'
        )

    dataset_patient_ids = {int(sample.pid) for sample in ds.samples}
    if len(dataset_patient_ids) != int(ds.num_patients):
        raise ValueError(
            'Dataset patient-count inconsistency: '
            f'unique sample PIDs={len(dataset_patient_ids)}, '
            f'ds.num_patients={ds.num_patients}'
        )
    if len(ds.med_id_to_drugbank) != int(ds.num_med):
        raise ValueError(
            'Medication vocabulary inconsistency: '
            f'med_id_to_drugbank={len(ds.med_id_to_drugbank)}, '
            f'ds.num_med={ds.num_med}'
        )

    proto, _ = load_drugbank_prototypes(
        str(paths['prototype']), ds.med_id_to_drugbank, l2_normalize=True
    )
    if not hasattr(proto, 'shape') or len(proto.shape) != 2:
        raise ValueError(
            f'Invalid DrugBank prototype shape: {getattr(proto, "shape", None)}'
        )
    if int(proto.shape[0]) != int(ds.num_med):
        raise ValueError(
            'DrugBank prototype/vocabulary mismatch: '
            f'prototype rows={proto.shape[0]}, medications={ds.num_med}'
        )

    splits = load_pickle(str(paths['split']))
    named = ('train_patient_indices', 'val_patient_indices', 'test_patient_indices')
    missing_keys = [key for key in named if key not in splits]
    if missing_keys:
        raise KeyError(f'Patient split file missing keys: {missing_keys}')

    split_lists = [list(map(int, splits[key])) for key in named]
    split_names = ('train', 'val', 'test')
    for part, values in zip(split_names, split_lists):
        if len(values) != len(set(values)):
            raise ValueError(f'Duplicate patient IDs inside {part} split')
        if not values:
            raise ValueError(f'{part} patient split is empty')
    ids = [set(values) for values in split_lists]

    # Patient-level disjointness prevents leakage across train/validation/test.
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise ValueError('Patient split overlap')

    # Every patient in this dataset must belong to exactly one split.
    split_patient_ids = ids[0] | ids[1] | ids[2]
    missing_patients = dataset_patient_ids - split_patient_ids
    unknown_patients = split_patient_ids - dataset_patient_ids
    if missing_patients or unknown_patients:
        raise ValueError(
            'Patient split does not match dataset cohort: '
            f'missing_patients={len(missing_patients)}, '
            f'unknown_patients={len(unknown_patients)}, '
            f'dataset_patients={len(dataset_patient_ids)}, '
            f'split_patients={len(split_patient_ids)}'
        )

    indices = {
        part: [i for i, sample in enumerate(ds.samples)
               if int(sample.pid) in owned]
        for part, owned in zip(split_names, ids)
    }
    split_visit_counts = {part: len(indices[part]) for part in split_names}
    if any(count == 0 for count in split_visit_counts.values()):
        raise ValueError(f'At least one patient split has no visits: {split_visit_counts}')
    if sum(split_visit_counts.values()) != len(ds):
        raise ValueError(
            f'Split visit counts do not cover dataset exactly once: '
            f'{split_visit_counts}, total={sum(split_visit_counts.values())}, '
            f'dataset_visits={len(ds)}'
        )

    print(
        f'[DATASET CHECK PASS] root={root} visits={len(ds)} '
        f'patients={ds.num_patients} medications={ds.num_med} '
        f'prototype_shape={tuple(proto.shape)}',
        flush=True,
    )
    print(
        '[PATIENT SPLIT CHECK PASS] '
        + ' '.join(
            f'{part}:patients={len(owned)},visits={split_visit_counts[part]}'
            for part, owned in zip(split_names, ids)
        ),
        flush=True,
    )

    kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        collate_fn=collate_evidence_graph,
        pin_memory=torch.cuda.is_available(),
    )
    loaders = {
        part: DataLoader(
            Subset(ds, indices[part]), shuffle=(part == 'train'), **kwargs
        )
        for part in split_names
    }
    return ds, proto, loaders

def _load_factual(ds, proto, cfg, device):
    checkpoint = _torchload(cfg.factual_checkpoint)
    if 'model' not in checkpoint:
        raise ValueError('Stage1 checkpoint lacks model state_dict')
    if abs(float(checkpoint.get('threshold', .35)) - .35) > 1e-9:
        raise ValueError('Stage1 decision threshold mismatch')
    expected_dataset = "MIMIC-III" if cfg.dataset == "mimic3" else "MIMIC-IV"
    if checkpoint.get("dataset") and checkpoint["dataset"] != expected_dataset:
        raise ValueError("Factual checkpoint belongs to a different dataset")
    if "med_id_to_drugbank" in checkpoint:
        saved_vocab = {int(k): str(v) for k, v in checkpoint["med_id_to_drugbank"].items()}
        if saved_vocab != ds.med_id_to_drugbank:
            raise ValueError("Factual checkpoint and dataset medication vocabularies differ")
    args = checkpoint.get('config', {})
    model = Stage1MedicationPredictor(
        bg_dim=ds.bg_dim, chronic_dim=ds.chronic_dim,
        acute_dim=ds.acute_dim, exam_dim=ds.exam_dim,
        med0_dim=ds.med0_dim, safety_dim=ds.safety_dim,
        d_dim=ds.d_dim, p_dim=ds.p_dim, num_med=ds.num_med,
        med_prototypes=torch.as_tensor(proto),
        view_dim=int(args.get('view_dim', 512)), dropout=float(args.get('dropout', .2)),
        nhead=int(args.get('nhead', 4)), set_layers=int(args.get('set_layers', 2)),
        use_view_mask=True, freeze_med_proto=True,
    )
    if len(model.set_encoder) != 2:
        raise ValueError('Exactly 2 Set Transformer layers are required')
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model

def representation_distances(sparse_ctx, reference_ctx, relative_mse_weight=.5):
    """Per-drug [B,C] distortion after TWO evidence interaction layers.

    Cosine alone ignores magnitude. Relative MSE discourages large-norm changes
    while remaining scale-aware. Reference is ALWAYS detached. No labels used.
    """
    ref = reference_ctx.detach()
    if sparse_ctx.shape != ref.shape or sparse_ctx.ndim != 3:
        raise ValueError('sparse and factual evidence_ctx must have same [B,C,D] shape')
    cosine = 1. - F.cosine_similarity(sparse_ctx, ref, dim=-1, eps=1e-8)
    diff2 = (sparse_ctx - ref).square().mean(dim=-1)
    ref_energy = ref.square().mean(dim=-1).clamp_min(1e-3)
    relative_mse = diff2 / ref_energy
    distance = cosine + relative_mse_weight * relative_mse
    return distance, cosine, relative_mse

def _patient_metrics(y, probabilities, pid, threshold):
    selected = probabilities >= threshold
    labels = y > .5
    intersection = (selected & labels).sum(axis=1)
    union = (selected | labels).sum(axis=1)
    visit_ja = np.divide(intersection, union, out=np.ones_like(union,dtype=float), where=union!=0)
    unique, rev = np.unique(pid, return_inverse=True)
    patient_ja = np.bincount(rev,weights=visit_ja) / np.bincount(rev)
    tp = (selected & labels).sum(axis=1)
    fp = (selected & ~labels).sum(axis=1)
    fn = (~selected & labels).sum(axis=1)
    f1 = np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp,dtype=float), where=(2*tp+fp+fn)!=0)
    return dict(patient_ja=float(patient_ja.mean()), visit_ja=float(visit_ja.mean()),
                visit_f1=float(f1.mean()))

def _archive_run(out,cfg):
    out=Path(out)
    if out.is_symlink():
        raise ValueError('Refusing to archive symlink output directory')
    target=out.resolve()
    for protected in (Path(cfg.root).resolve(), Path(cfg.factual_checkpoint).parent.resolve()):
        if target==protected or target in protected.parents:
            raise ValueError(f'Unsafe output folder contains protected input: {out}')
    if not out.exists():return None
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dst=out.with_name(out.name+f'__backup_{stamp}_pid{os.getpid()}')
    out.rename(dst)
    print('[CF-EviMed PREVIOUS RUN ARCHIVED]',str(dst),flush=True)
    return dst

def _optimizer(gate,cfg):
    # Match the recorded original CF-EviMed run: one AdamW parameter group,
    # including Gate bias, with the same LR and weight decay.
    return torch.optim.AdamW(gate.parameters(), lr=cfg.gate_lr,
                             weight_decay=cfg.weight_decay)

def validate(cfg):
    if cfg.experiment not in ("A", "B"):
        raise ValueError("experiment must be A or B")
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.num_workers < 0:
        raise ValueError("epochs/batch_size must be positive and num_workers nonnegative")
    if cfg.gate_rank < 1 or cfg.gate_lr <= 0 or cfg.weight_decay < 0 or cfg.grad_clip <= 0:
        raise ValueError("invalid Gate optimizer/architecture configuration")
    if not (0.0 < cfg.hard_concrete_temperature):
        raise ValueError("hard_concrete_temperature must be positive")
    if min(cfg.lambda_cf, cfg.lambda_sparse, cfg.relative_mse_weight,
           cfg.positive_cf_weight, cfg.negative_cf_weight,
           cfg.lambda_fp, cfg.lambda_fn, cfg.decision_margin,
           cfg.improvement_margin) < 0:
        raise ValueError("loss weights and margins must be nonnegative")
    if not math.isclose(cfg.positive_cf_weight + cfg.negative_cf_weight, 1.0,
                        rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(
            "positive_cf_weight + negative_cf_weight must equal 1.0; "
            "the final TP/TN representation mixture is explicitly normalized"
        )
    if cfg.lambda_cf <= 0:
        raise ValueError("lambda_cf must be positive")
    if cfg.experiment == "B" and cfg.lambda_fp + cfg.lambda_fn <= 0:
        raise ValueError("Experiment B requires at least one active error-correction weight")
    if cfg.experiment == "A" and (cfg.lambda_fp != 0 or cfg.lambda_fn != 0):
        raise ValueError("Experiment A is preservation-only; set lambda_fp=lambda_fn=0")
    if not (0.0 < cfg.medication_threshold < 1.0):
        raise ValueError("medication_threshold must be in (0,1)")
    if not (0.0 <= cfg.min_correct_retention <= 1.0):
        raise ValueError("min_correct_retention must be in [0,1]")
    if not (-1.0 <= cfg.min_embedding_cosine <= 1.0):
        raise ValueError("min_embedding_cosine must be in [-1,1]")
    if cfg.ja_tolerance < 0 or cfg.grad_monitor_every < 0 or cfg.grad_spike_multiplier <= 1:
        raise ValueError("invalid feasibility/gradient monitoring parameters")
    if cfg.log_every < 1:
        raise ValueError("log_every must be positive")
    if not str(cfg.out_dir).strip():
        raise ValueError("out_dir must not be empty")



def make_gate(factual, cfg, device):
    return SharedEvidenceEdgeGate(
        d_model=factual.view_dim, rank=cfg.gate_rank, n_layers=2,
        init_bias=cfg.gate_bias, temp=cfg.hard_concrete_temperature,
    ).to(device)

def shared_mask(factual, gate, ref, training, return_logits=False):
    """Generate one directed shared edge graph [B,2,N,N] per admission.

    Only detached factual evidence-node states and the evidence mask enter the
    Gate; medication prototypes, medication IDs, labels, and drug readouts do not.
    """
    result = gate([ref['z'].detach(), ref['full_layer1'].detach()],
                  ref['mask'], training=training, hard_forward=training,
                  return_logits=return_logits)
    if return_logits:
        masks, expected_l0, edge_logits = result
        return masks[:, 0], expected_l0[:, 0], edge_logits[:, 0]
    masks, expected_l0 = result
    return masks[:, 0], expected_l0[:, 0]

def shared_forward(factual, ref, masks, *, checkpoint_blocks=False):
    """Reference-directed shared encoder; all drugs use ONE evidence memory."""
    return forward_shared_graph(
        factual, ref['z'], ref['mask'], masks,
        checkpoint_blocks=checkpoint_blocks)

def strata_means(values, masks):
    """Normalized weighted means of non-empty strata (used for FP/FN tests only).

    Representation TP/TN fidelity deliberately uses independent_repr_sum instead.
    Value tensor is [B,M].

    The denominator intentionally preserves the original implementation:
    max(sum(active coefficients), 1.0). This matters when only one stratum is
    present and its coefficient is below one.
    """
    numerator = values.new_zeros(())
    divisor = 0.0
    details = {}
    active = []
    for name, eligible, coefficient in masks:
        count = int(eligible.sum().item())
        details[name + '_count'] = count
        if count and coefficient > 0:
            v = values.masked_select(eligible).mean()
            numerator = numerator + coefficient * v
            divisor += coefficient
            active.append((name, float(coefficient), v))
            details[name] = float(v.detach())
        else:
            details[name] = None
    denominator = max(divisor, 1.0)
    for name, coefficient, value in active:
        share = coefficient / denominator
        details[name + '_weight_share'] = float(share)
        details[name + '_weighted_contribution'] = float((share * value).detach())
    for name, _, _ in masks:
        details.setdefault(name + '_weight_share', 0.0)
        details.setdefault(name + '_weighted_contribution', 0.0)
    return numerator / denominator, details

def independent_repr_sum(values, strata):
    """Sum independently weighted per-stratum means; never renormalize weights.

    Each stratum is averaged over its own eligible factual-correct pairs, then
    multiplied by its own coefficient. Changing the TN coefficient cannot
    rescale the TP contribution (and vice versa). Empty strata contribute zero.
    """
    total = values.new_zeros(())
    details = {}
    components = {}
    for name, eligible, coefficient in strata:
        count = int(eligible.sum().item())
        details[name + '_count'] = count
        details[name + '_weight'] = float(coefficient)
        if count:
            mean_value = values.masked_select(eligible).mean()
            weighted_value = float(coefficient) * mean_value
            total = total + weighted_value
            components[name] = mean_value
            components['weighted_' + name] = weighted_value
            details[name] = float(mean_value.detach())
            details[name + '_weighted_contribution'] = float(weighted_value.detach())
        else:
            zero = values.new_zeros(())
            components[name] = zero
            components['weighted_' + name] = zero
            details[name] = None
            details[name + '_weighted_contribution'] = 0.0
    return total, details, components

def _masked_mean_float(values, mask):
    if int(mask.sum().item()) == 0:
        return None
    return float(values.detach().masked_select(mask).mean())

def _masked_mean_tensor(values, mask):
    """Return a differentiable masked mean, or None for an empty stratum."""
    if int(mask.sum().item()) == 0:
        return None
    return values.masked_select(mask).mean()

def _balanced_fp_fn_objective(fp_loss, fn_loss, fp_count, fn_count,
                              lambda_fp, lambda_fn, *, enabled, reference):
    """Class-balanced FP/FN objective with weights normalized over active strata.

    This preserves v5's scale: if both strata are present, 0.5/0.5 gives their
    arithmetic mean; if only one is present, that stratum receives full weight.
    The returned FP/FN tensors are the exact additive contributions used by the
    total objective and by component-wise gradient diagnostics.
    """
    # Use logits as the reference so even an all-correct batch produces a valid
    # scalar zero on the right device/dtype without requiring a non-empty stratum.
    zero = reference.new_zeros(())
    if not enabled:
        return zero, zero, zero, 0.0, 0.0

    active_weight = 0.0
    if fp_count > 0 and lambda_fp > 0:
        active_weight += float(lambda_fp)
    if fn_count > 0 and lambda_fn > 0:
        active_weight += float(lambda_fn)
    if active_weight <= 0:
        return zero, zero, zero, 0.0, 0.0

    fp_share = (float(lambda_fp) / active_weight
                if fp_count > 0 and lambda_fp > 0 else 0.0)
    fn_share = (float(lambda_fn) / active_weight
                if fn_count > 0 and lambda_fn > 0 else 0.0)
    weighted_fp = fp_loss * fp_share if fp_share > 0 and fp_loss is not None else zero
    weighted_fn = fn_loss * fn_share if fn_share > 0 and fn_loss is not None else zero
    return weighted_fp + weighted_fn, weighted_fp, weighted_fn, fp_share, fn_share

def compute_losses(cfg, batch_y, ref, logits, context, l0):
    """Final counterfactual objective for one batch.

    TP/TN representation fidelity is a fixed 0.6/0.4 mixture of separately
    averaged factual-correct strata. Experiment B applies the conditional
    correction loss to FP only (lambda_fp=1, lambda_fn=0); FN remains measured
    during evaluation but receives no direct correction gradient. Labels only
    select loss strata and are never passed to the Gate.
    """
    y = batch_y > .5
    fact_ok = (ref['prob'].detach() >= cfg.medication_threshold) == y
    tp = fact_ok & y
    tn = fact_ok & ~y
    distance, cosine, rel_mse = representation_distances(
        context, ref['context'], cfg.relative_mse_weight)
    # Independent TP/TN fidelity: coefficients are direct multipliers, not
    # normalized shares. Increasing TN fidelity therefore does NOT weaken TP.
    repr_loss, repr_details, repr_components = independent_repr_sum(
        distance,
        [('tp', tp, cfg.positive_cf_weight), ('tn', tn, cfg.negative_cf_weight)])
    repr_tp = repr_components['tp']
    repr_tn = repr_components['tn']
    weighted_repr_tp = repr_components['weighted_tp']
    weighted_repr_tn = repr_components['weighted_tn']

    threshold_logit = math.log(cfg.medication_threshold / (1. - cfg.medication_threshold))
    error = ~fact_ok
    fp = error & ~y
    fn = error & y
    fp_count = int(fp.sum().item())
    fn_count = int(fn.sum().item())

    # The branch selector is a detached hard decision: no gradient through class assignment.
    cf_pos = logits.detach() >= threshold_logit
    cf_correct = cf_pos == y
    fp_fixed = fp & cf_correct
    fn_fixed = fn & cf_correct
    fp_still_wrong = fp & ~cf_correct
    fn_still_wrong = fn & ~cf_correct
    s = (2 * batch_y - 1)  # +1 for FN, -1 for FP
    zf = torch.logit(ref['prob'].detach().clamp(min=1e-7, max=1-1e-7))

    # v5 conditional objectives: preserve corrected decisions; improve uncorrected ones.
    preserve_corrected = F.relu(
        cfg.decision_margin - s * (logits - threshold_logit)).square()
    improve_wrong = F.relu(
        cfg.improvement_margin - s * (logits - zf)).square()
    per_pair_error = torch.where(cf_correct, preserve_corrected, improve_wrong)

    fp_loss = _masked_mean_tensor(per_pair_error, fp)
    fn_loss = _masked_mean_tensor(per_pair_error, fn)
    # Keep raw class losses visible even in A; A's objective contribution is zero.
    # The active error strata are normalized by configured FP/FN coefficients.
    # In the final B configuration lambda_fp=1 and lambda_fn=0, so FP receives
    # the full correction objective and FN remains evaluation-only.
    error_loss, weighted_fp, weighted_fn, fp_share, fn_share = _balanced_fp_fn_objective(
        fp_loss, fn_loss, fp_count, fn_count,
        cfg.lambda_fp, cfg.lambda_fn,
        enabled=(cfg.experiment == 'B'), reference=logits)

    directional_delta = s * (logits.detach() - zf)
    boundary_margin = s * (logits.detach() - threshold_logit)
    error_details = {
        'fp_count': fp_count,
        'fn_count': fn_count,
        'fp': None if fp_loss is None else float(fp_loss.detach()),
        'fn': None if fn_loss is None else float(fn_loss.detach()),
        'fp_weight_share': float(fp_share),
        'fn_weight_share': float(fn_share),
        'fp_weighted_contribution': float(weighted_fp.detach()),
        'fn_weighted_contribution': float(weighted_fn.detach()),
        'fp_fixed_count': int(fp_fixed.sum().item()),
        'fn_fixed_count': int(fn_fixed.sum().item()),
        'fp_still_wrong_count': int(fp_still_wrong.sum().item()),
        'fn_still_wrong_count': int(fn_still_wrong.sum().item()),
        'fp_fixed_rate': float(fp_fixed.sum().item() / max(1, fp_count)),
        'fn_fixed_rate': float(fn_fixed.sum().item() / max(1, fn_count)),
        'fp_directional_delta': _masked_mean_float(directional_delta, fp),
        'fn_directional_delta': _masked_mean_float(directional_delta, fn),
        'fp_boundary_margin': _masked_mean_float(boundary_margin, fp),
        'fn_boundary_margin': _masked_mean_float(boundary_margin, fn),
        'corrected_branch_count': int((error & cf_correct).sum().item()),
        'still_wrong_branch_count': int((error & ~cf_correct).sum().item()),
    }

    with torch.no_grad():
        counts = dict(
            fact_correct=int(fact_ok.sum()), fact_incorrect=int(error.sum()),
            tp=int(tp.sum()), tn=int(tn.sum()), fp=fp_count, fn=fn_count,
            fixed=int((fp_fixed | fn_fixed).sum()),
            wrong_stays=int((fp_still_wrong | fn_still_wrong).sum()),
            fp_fixed=int(fp_fixed.sum()), fn_fixed=int(fn_fixed.sum()),
            fp_still_wrong=int(fp_still_wrong.sum()), fn_still_wrong=int(fn_still_wrong.sum()),
            correct_broken=int((fact_ok & ~cf_correct).sum()),
            correct_retained=int((fact_ok & cf_correct).sum()))

    return cfg.lambda_cf * repr_loss + error_loss + cfg.lambda_sparse * l0.mean(), dict(
        repr=repr_loss, repr_tp=repr_tp, repr_tn=repr_tn,
        weighted_repr_tp=weighted_repr_tp, weighted_repr_tn=weighted_repr_tn,
        error=error_loss, fp_loss=fp_loss, fn_loss=fn_loss,
        weighted_fp=weighted_fp, weighted_fn=weighted_fn, l0=l0.mean(),
        cos=cosine.masked_select(fact_ok).mean() if fact_ok.any() else cosine.new_zeros(()),
        rel_mse=rel_mse.masked_select(fact_ok).mean() if fact_ok.any() else rel_mse.new_zeros(()),
        counts=counts, repr_details=repr_details, error_details=error_details)

def _keep_rate(mask, valid):
    # Only valid non-self directed interactions are counted; both directions symmetric.
    numerator = ((mask.detach() > .5) & valid[:, None]).sum(dim=(-1, -2)).float()
    denom = valid.sum(dim=(-1, -2)).clamp_min(1).float()
    by_layer = numerator / denom[:, None]
    return by_layer.mean(dim=1), by_layer

def _drug_transition_summary(fact_correct, fact_wrong, correct_to_wrong,
                             correct_to_correct, wrong_to_correct, wrong_to_wrong):
    # C2W denominator is factual-correct pairs; W2C denominator is factual-wrong pairs.
    # The four counts must partition their corresponding factual strata.
    fact_correct = int(fact_correct); fact_wrong = int(fact_wrong)
    c2w = int(correct_to_wrong); c2c = int(correct_to_correct)
    w2c = int(wrong_to_correct); w2w = int(wrong_to_wrong)
    if c2w + c2c != fact_correct:
        raise RuntimeError(f'C2W/C2C counts do not partition factual-correct pairs: {c2w}+{c2c}!={fact_correct}')
    if w2c + w2w != fact_wrong:
        raise RuntimeError(f'W2C/W2W counts do not partition factual-wrong pairs: {w2c}+{w2w}!={fact_wrong}')
    return {
        'fact_correct_count': fact_correct,
        'fact_wrong_count': fact_wrong,
        'correct_to_wrong_count': c2w,
        'correct_to_wrong_rate': c2w / max(1, fact_correct),
        'correct_to_correct_count': c2c,
        'correct_to_correct_rate': c2c / max(1, fact_correct),
        'wrong_to_correct_count': w2c,
        'wrong_to_correct_rate': w2c / max(1, fact_wrong),
        'wrong_to_wrong_count': w2w,
        'wrong_to_wrong_rate': w2w / max(1, fact_wrong),
    }

def _autograd_gradients(loss, params):
    if not torch.is_tensor(loss) or not loss.requires_grad:
        return tuple(None for _ in params)
    return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)

def _grad_norm(grads):
    total = 0.0
    for grad in grads:
        if grad is not None:
            total += float(grad.detach().float().square().sum().item())
    return math.sqrt(total)

def _grad_dot(left, right):
    total = 0.0
    for a, b in zip(left, right):
        if a is not None and b is not None:
            total += float((a.detach().float() * b.detach().float()).sum().item())
    return total

def _grad_cosine(left, right):
    nl = _grad_norm(left)
    nr = _grad_norm(right)
    if nl <= 1e-20 or nr <= 1e-20:
        return None
    return max(-1.0, min(1.0, _grad_dot(left, right) / (nl * nr)))

def _add_gradients(left, right):
    out = []
    for a, b in zip(left, right):
        if a is None and b is None:
            out.append(None)
        elif a is None:
            out.append(b)
        elif b is None:
            out.append(a)
        else:
            out.append(a + b)
    return tuple(out)

def gradient_diagnostics(cfg, gate, pieces):
    """Measure FP/FN separately, plus their combined task gradient on Gate."""
    params = tuple(p for p in gate.parameters() if p.requires_grad)
    weighted = {
        'repr': cfg.lambda_cf * pieces['repr'],
        'repr_tp': cfg.lambda_cf * pieces['weighted_repr_tp'],
        'repr_tn': cfg.lambda_cf * pieces['weighted_repr_tn'],
        'fp': pieces['weighted_fp'],
        'fn': pieces['weighted_fn'],
        'error': pieces['error'],
        'sparse': cfg.lambda_sparse * pieces['l0'],
    }
    grads = {name: _autograd_gradients(value, params) for name, value in weighted.items()}
    task_grads = _add_gradients(grads['repr'], grads['error'])
    return {
        'grad_norm_repr': _grad_norm(grads['repr']),
        'grad_norm_repr_tp': _grad_norm(grads['repr_tp']),
        'grad_norm_repr_tn': _grad_norm(grads['repr_tn']),
        'grad_norm_fp': _grad_norm(grads['fp']),
        'grad_norm_fn': _grad_norm(grads['fn']),
        'grad_norm_error': _grad_norm(grads['error']),
        'grad_norm_sparse': _grad_norm(grads['sparse']),
        'grad_norm_task': _grad_norm(task_grads),
        'grad_cos_repr_fp': _grad_cosine(grads['repr'], grads['fp']),
        'grad_cos_repr_fn': _grad_cosine(grads['repr'], grads['fn']),
        'grad_cos_repr_tp_tn': _grad_cosine(grads['repr_tp'], grads['repr_tn']),
        'grad_cos_repr_tp_fp': _grad_cosine(grads['repr_tp'], grads['fp']),
        'grad_cos_repr_tn_fp': _grad_cosine(grads['repr_tn'], grads['fp']),
        'grad_cos_repr_tp_sparse': _grad_cosine(grads['repr_tp'], grads['sparse']),
        'grad_cos_repr_tn_sparse': _grad_cosine(grads['repr_tn'], grads['sparse']),
        'grad_cos_fp_fn': _grad_cosine(grads['fp'], grads['fn']),
        'grad_cos_repr_error': _grad_cosine(grads['repr'], grads['error']),
        'grad_cos_repr_sparse': _grad_cosine(grads['repr'], grads['sparse']),
        'grad_cos_fp_sparse': _grad_cosine(grads['fp'], grads['sparse']),
        'grad_cos_fn_sparse': _grad_cosine(grads['fn'], grads['sparse']),
        'grad_cos_error_sparse': _grad_cosine(grads['error'], grads['sparse']),
        'grad_cos_task_sparse': _grad_cosine(task_grads, grads['sparse']),
    }

def _fmt_optional(value, digits=4):
    return 'NA' if value is None else f'{float(value):.{digits}f}'

def train_epoch(factual, gate, optimizer, loader, cfg, device, epoch):
    factual.eval();gate.train()
    l0_weight = cfg.lambda_sparse
    metrics = dict(repr=0.,error=0.,l0=0.,keep=0.,count=0,steps=0,
                   fact_correct=0,fact_incorrect=0,tp=0,tn=0,fp=0,fn=0,
                   fixed=0,wrong_stays=0,fp_fixed=0,fn_fixed=0,
                   fp_still_wrong=0,fn_still_wrong=0,
                   correct_broken=0,correct_retained=0)
    strata_acc = {name: {'sum': 0.0, 'count': 0} for name in
                  ('tp_repr','tn_repr','tp_repr_weighted_contribution',
                   'tn_repr_weighted_contribution','fp_error','fn_error',
                   'fp_directional_delta','fn_directional_delta',
                   'fp_boundary_margin','fn_boundary_margin')}
    grad_keys = (
        'grad_norm_repr','grad_norm_repr_tp','grad_norm_repr_tn',
        'grad_norm_fp','grad_norm_fn','grad_norm_error',
        'grad_norm_sparse','grad_norm_task',
        'grad_cos_repr_fp','grad_cos_repr_fn','grad_cos_fp_fn',
        'grad_cos_repr_tp_tn','grad_cos_repr_tp_fp','grad_cos_repr_tn_fp',
        'grad_cos_repr_tp_sparse','grad_cos_repr_tn_sparse',
        'grad_cos_repr_error','grad_cos_repr_sparse','grad_cos_fp_sparse',
        'grad_cos_fn_sparse','grad_cos_error_sparse','grad_cos_task_sparse')
    grad_acc = {k: 0.0 for k in grad_keys}
    grad_valid = {k: 0 for k in grad_keys}
    conflict_pairs = ('repr_fp','repr_fn','fp_fn','repr_tp_repr_tn',
                      'repr_tp_fp','repr_tn_fp','repr_tp_sparse','repr_tn_sparse',
                      'repr_error','task_sparse')
    grad_conflicts = {k: 0 for k in conflict_pairs}
    grad_conflict_valid = {k: 0 for k in conflict_pairs}
    grad_monitor_count = 0
    # Actual total gradient norm is measured on every optimizer step, immediately
    # before clipping. Component-wise gradients above remain sampled diagnostics.
    grad_preclip_norms = []
    grad_clip_coefs = []
    grad_clip_count = 0
    grad_spike_events = []

    for bi, raw in enumerate(loader,1):
        batch = _move(raw,device)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            ref=forward_reference(factual,batch)
        shared,l0=shared_mask(factual,gate,ref,training=True)
        if bi == 1:
            with torch.no_grad():
                eval_g,_=shared_mask(factual,gate,ref,training=False)
            if not torch.equal(shared.detach(),eval_g):
                raise RuntimeError('STE train hard forward differs from inference mask')
        logits,ctx=shared_forward(factual,ref,shared,checkpoint_blocks=cfg.checkpoint_blocks)
        loss, pieces=compute_losses(cfg,batch['y'],ref,logits,ctx,l0)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at epoch={epoch} batch={bi}')

        do_grad_monitor = (cfg.grad_monitor_every > 0 and
                           (bi % cfg.grad_monitor_every == 0 or bi == len(loader)))
        if do_grad_monitor:
            gd = gradient_diagnostics(cfg, gate, pieces)
            grad_monitor_count += 1
            for key in grad_keys:
                value = gd[key]
                if value is not None:
                    grad_acc[key] += float(value)
                    grad_valid[key] += 1
            for pair, key in (('repr_fp','grad_cos_repr_fp'),
                              ('repr_fn','grad_cos_repr_fn'),
                              ('fp_fn','grad_cos_fp_fn'),
                              ('repr_tp_repr_tn','grad_cos_repr_tp_tn'),
                              ('repr_tp_fp','grad_cos_repr_tp_fp'),
                              ('repr_tn_fp','grad_cos_repr_tn_fp'),
                              ('repr_tp_sparse','grad_cos_repr_tp_sparse'),
                              ('repr_tn_sparse','grad_cos_repr_tn_sparse'),
                              ('repr_error','grad_cos_repr_error'),
                              ('task_sparse','grad_cos_task_sparse')):
                value = gd[key]
                if value is not None:
                    grad_conflict_valid[pair] += 1
                    if value < 0:
                        grad_conflicts[pair] += 1
            print(f'[SHARED-{cfg.experiment} GRAD] epoch={epoch}/{cfg.epochs} batch={bi}/{len(loader)} '
                  f'g_repr={gd["grad_norm_repr"]:.6g} '
                  f'g_repr_tp={gd["grad_norm_repr_tp"]:.6g} '
                  f'g_repr_tn={gd["grad_norm_repr_tn"]:.6g} '
                  f'g_fp={gd["grad_norm_fp"]:.6g} '
                  f'g_fn={gd["grad_norm_fn"]:.6g} g_error={gd["grad_norm_error"]:.6g} '
                  f'g_l0={gd["grad_norm_sparse"]:.6g} g_task={gd["grad_norm_task"]:.6g} '
                  f'cos_repr_fp={_fmt_optional(gd["grad_cos_repr_fp"])} '
                  f'cos_repr_fn={_fmt_optional(gd["grad_cos_repr_fn"])} '
                  f'cos_repr_tp_tn={_fmt_optional(gd["grad_cos_repr_tp_tn"])} '
                  f'cos_repr_tp_fp={_fmt_optional(gd["grad_cos_repr_tp_fp"])} '
                  f'cos_repr_tn_fp={_fmt_optional(gd["grad_cos_repr_tn_fp"])} '
                  f'cos_repr_tp_l0={_fmt_optional(gd["grad_cos_repr_tp_sparse"])} '
                  f'cos_repr_tn_l0={_fmt_optional(gd["grad_cos_repr_tn_sparse"])} '
                  f'cos_fp_fn={_fmt_optional(gd["grad_cos_fp_fn"])} '
                  f'cos_repr_error={_fmt_optional(gd["grad_cos_repr_error"])} '
                  f'cos_task_l0={_fmt_optional(gd["grad_cos_task_sparse"])}',flush=True)

        loss.backward()
        # clip_grad_norm_ returns the global norm BEFORE clipping. Record it on
        # every batch (not only sampled gradient-monitor batches).
        preclip_norm_t = torch.nn.utils.clip_grad_norm_(
            gate.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        preclip_norm = float(preclip_norm_t.detach().cpu())
        clip_coef = min(1.0, float(cfg.grad_clip) / (preclip_norm + 1e-6))
        grad_preclip_norms.append(preclip_norm)
        grad_clip_coefs.append(clip_coef)
        if preclip_norm > cfg.grad_clip:
            grad_clip_count += 1
        if preclip_norm > cfg.grad_clip * cfg.grad_spike_multiplier:
            event = {
                'epoch': int(epoch), 'batch': int(bi), 'preclip_norm': preclip_norm,
                'clip_coef': clip_coef, 'grad_clip': float(cfg.grad_clip),
                'tp': int(pieces['counts']['tp']), 'tn': int(pieces['counts']['tn']),
                'fp': int(pieces['counts']['fp']), 'fn': int(pieces['counts']['fn']),
                'repr_loss': float(pieces['repr'].detach()),
                'error_loss': float(pieces['error'].detach()),
                'fp_loss': None if pieces['fp_loss'] is None else float(pieces['fp_loss'].detach()),
                'fn_loss': None if pieces['fn_loss'] is None else float(pieces['fn_loss'].detach()),
                'weighted_fp': float(pieces['weighted_fp'].detach()),
                'weighted_fn': float(pieces['weighted_fn'].detach()),
                'l0_raw': float(pieces['l0'].detach()),
            }
            grad_spike_events.append(event)
            print('[SHARED-GRAD-SPIKE] ' + json.dumps(event, sort_keys=True), flush=True)
        optimizer.step()
        b=batch['y'].shape[0]
        keep,_=_keep_rate(shared,valid_edges(ref['mask']))
        for k, val in [('repr',pieces['repr']),('error',pieces['error']),('l0',pieces['l0'])]:
            metrics[k]+=float(val.detach())*b
        metrics['keep']+=float(keep.mean())*b
        metrics['count']+=b
        metrics['steps']+=1
        for k,v in pieces['counts'].items():
            if k in metrics:
                metrics[k]+=v

        rd=pieces['repr_details'];ed=pieces['error_details']
        detail_map = {
            'tp_repr': (rd.get('tp'), rd.get('tp_count',0)),
            'tn_repr': (rd.get('tn'), rd.get('tn_count',0)),
            'tp_repr_weighted_contribution': (rd.get('tp_weighted_contribution'), rd.get('tp_count',0)),
            'tn_repr_weighted_contribution': (rd.get('tn_weighted_contribution'), rd.get('tn_count',0)),
            'fp_error': (ed.get('fp'), ed.get('fp_count',0)),
            'fn_error': (ed.get('fn'), ed.get('fn_count',0)),
            'fp_directional_delta': (ed.get('fp_directional_delta'), ed.get('fp_count',0)),
            'fn_directional_delta': (ed.get('fn_directional_delta'), ed.get('fn_count',0)),
            'fp_boundary_margin': (ed.get('fp_boundary_margin'), ed.get('fp_count',0)),
            'fn_boundary_margin': (ed.get('fn_boundary_margin'), ed.get('fn_count',0)),
        }
        for name,(value,count) in detail_map.items():
            if value is not None and count:
                strata_acc[name]['sum'] += float(value)*int(count)
                strata_acc[name]['count'] += int(count)

        if bi % cfg.log_every==0 or bi==len(loader):
            print(f'[SHARED-{cfg.experiment} TRAIN] epoch={epoch}/{cfg.epochs} '
                  f'batch={bi}/{len(loader)} repr={float(pieces["repr"].detach()):.6f} '
                  f'err={float(pieces["error"].detach()):.6f} '
                  f'weighted_repr={cfg.lambda_cf*float(pieces["repr"].detach()):.6f} '
                  f'weighted_error={float(pieces["error"].detach()):.6f} '
                  f'L0_raw={float(pieces["l0"].detach()):.6f} '
                  f'lambda_L0={cfg.lambda_sparse:.6f} '
                  f'weighted_L0={l0_weight*float(pieces["l0"].detach()):.6f} '
                  f'keep={float(keep.mean()):.4f} '
                  f'TP={pieces["counts"]["tp"]} TP_repr={_fmt_optional(rd.get("tp"),6)} '
                  f'TP_w={cfg.positive_cf_weight:.4f} '
                  f'TP_wcontrib={_fmt_optional(rd.get("tp_weighted_contribution"),6)} '
                  f'TN={pieces["counts"]["tn"]} TN_repr={_fmt_optional(rd.get("tn"),6)} '
                  f'TN_w={cfg.negative_cf_weight:.4f} '
                  f'TN_wcontrib={_fmt_optional(rd.get("tn_weighted_contribution"),6)} '
                  f'FP={pieces["counts"]["fp"]} FP_err={_fmt_optional(ed.get("fp"),6)} '
                  f'FP_w={ed.get("fp_weight_share",0.0):.3f} '
                  f'FP_wcontrib={_fmt_optional(ed.get("fp_weighted_contribution"),6)} '
                  f'FN={pieces["counts"]["fn"]} FN_err={_fmt_optional(ed.get("fn"),6)} '
                  f'FN_w={ed.get("fn_weight_share",0.0):.3f} '
                  f'FN_wcontrib={_fmt_optional(ed.get("fn_weighted_contribution"),6)} '
                  f'FP_fixed={pieces["counts"]["fp_fixed"]} FN_fixed={pieces["counts"]["fn_fixed"]} '
                  f'FP_still_wrong={pieces["counts"]["fp_still_wrong"]} '
                  f'FN_still_wrong={pieces["counts"]["fn_still_wrong"]} '
                  f'FP_delta={_fmt_optional(ed.get("fp_directional_delta"),4)} '
                  f'FN_delta={_fmt_optional(ed.get("fn_directional_delta"),4)} '
                  f'FP_margin={_fmt_optional(ed.get("fp_boundary_margin"),4)} '
                  f'FN_margin={_fmt_optional(ed.get("fn_boundary_margin"),4)} '
                  f'correct_broken={pieces["counts"]["correct_broken"]}',flush=True)

    n=max(1,metrics['count'])
    result={k:(v/n if k in ('repr','error','l0','keep') else v)
            for k,v in metrics.items()}
    result['l0_weight']=cfg.lambda_sparse
    result['mask_strength']=1.0
    result['repr_weights'] = {
        'mode': 'independent_direct_coefficients',
        'positive_tp': float(cfg.positive_cf_weight),
        'negative_tn': float(cfg.negative_cf_weight),
        'outer_lambda_cf': float(cfg.lambda_cf),
    }
    result['strata']={k:(v['sum']/v['count'] if v['count'] else None)
                      for k,v in strata_acc.items()}
    result['strata_counts']={k:v['count'] for k,v in strata_acc.items()}
    # Online train transitions. Denominators are factual-prediction strata:
    # C2W / factual-correct pairs; W2C / factual-wrong pairs.
    result['drug_transitions'] = _drug_transition_summary(
        metrics['fact_correct'], metrics['fact_incorrect'],
        metrics['correct_broken'], metrics['correct_retained'],
        metrics['fixed'], metrics['wrong_stays'])
    result['correction_rates']={
        'fp_fixed_rate': metrics['fp_fixed']/max(1,metrics['fp']),
        'fn_fixed_rate': metrics['fn_fixed']/max(1,metrics['fn']),
        'fp_still_wrong_rate': metrics['fp_still_wrong']/max(1,metrics['fp']),
        'fn_still_wrong_rate': metrics['fn_still_wrong']/max(1,metrics['fn']),
    }
    if grad_preclip_norms:
        result['gradient_clip'] = {
            'batches': len(grad_preclip_norms),
            'clipped_batches': int(grad_clip_count),
            'clip_rate': grad_clip_count/max(1,len(grad_preclip_norms)),
            'preclip_norm_mean': float(np.mean(grad_preclip_norms)),
            'preclip_norm_p95': float(np.percentile(grad_preclip_norms,95)),
            'preclip_norm_max': float(np.max(grad_preclip_norms)),
            'clip_coef_mean': float(np.mean(grad_clip_coefs)),
            'clip_coef_min': float(np.min(grad_clip_coefs)),
            'spike_count': len(grad_spike_events),
            'spike_multiplier': float(cfg.grad_spike_multiplier),
            'spike_events': grad_spike_events,
        }
    else:
        result['gradient_clip'] = {
            'batches': 0, 'clipped_batches': 0, 'clip_rate': None,
            'preclip_norm_mean': None, 'preclip_norm_p95': None,
            'preclip_norm_max': None, 'clip_coef_mean': None, 'clip_coef_min': None,
            'spike_count': 0, 'spike_multiplier': float(cfg.grad_spike_multiplier),
            'spike_events': [],
        }
    result['gradient_monitor']={
        'every_n_batches': cfg.grad_monitor_every,
        'sample_count': grad_monitor_count,
        'mean': {k:(grad_acc[k]/grad_valid[k] if grad_valid[k] else None) for k in grad_keys},
        'negative_cosine_rate': {
            pair: (grad_conflicts[pair] / grad_conflict_valid[pair]
                   if grad_conflict_valid[pair] else None)
            for pair in conflict_pairs
        },
        'negative_cosine_valid_samples': grad_conflict_valid,
    }
    return result

@torch.no_grad()
def evaluate(factual,gate,loader,cfg,device,*,prediction_path=None,per_drug_csv=None,
             include_visit_stats=False,per_visit_csv=None):
    factual.eval();gate.eval()
    all_y=[];all_cf=[];all_f=[];all_pids=[];all_hadm=[];keeps=[];bylayers=[]
    near_counts={0.1:[0.,0.],0.2:[0.,0.],0.5:[0.,0.]}
    logit_n=[0,0]
    cos_corr_num=0.;cos_corr_den=0.;drift_corr_sum=0.
    tp_before=tn_before=fp_before=fn_before=0
    tp_keep=tn_keep=fp_fixed=fn_fixed=0
    # Post-hoc decision-boundary diagnostics on factual-error medication pairs.
    # Positive directional_delta means movement toward the correct class;
    # positive cf_margin means the counterfactual logit is on the correct side.
    boundary_stats = {
        'fp': {'count': 0, 'directional_delta_sum': 0.0,
               'factual_violation_sum': 0.0, 'cf_violation_sum': 0.0,
               'violation_reduction_sum': 0.0, 'cf_margin_sum': 0.0,
               'crossed': 0},
        'fn': {'count': 0, 'directional_delta_sum': 0.0,
               'factual_violation_sum': 0.0, 'cf_violation_sum': 0.0,
               'violation_reduction_sum': 0.0, 'cf_margin_sum': 0.0,
               'crossed': 0},
    }
    boundary_threshold_logit = math.log(
        cfg.medication_threshold / (1.0 - cfg.medication_threshold))
    # Four-way factual-to-counterfactual medication transition matrix.
    fact_correct_pairs=fact_wrong_pairs=0
    correct_to_wrong=correct_to_correct=0
    wrong_to_correct=wrong_to_wrong=0
    tp_broken=tn_broken=fp_still_wrong=fn_still_wrong=0
    for raw in loader:
        batch=_move(raw,device)
        ref=forward_reference(factual,batch)
        gates,_,edge_logits=shared_mask(factual,gate,ref,training=False,return_logits=True)
        logits,ctx=shared_forward(factual,ref,gates)
        cf=logits.sigmoid();fact=ref['prob']
        valid=valid_edges(ref['mask'])
        # Monitor score concentration around hard threshold zero. A high ratio
        # predicts sudden large mask changes even when Expected-L0 is smooth.
        for li in range(2):
            values=edge_logits[:,li].masked_select(valid)
            count=values.numel()
            logit_n[li]+=count
            for threshold in near_counts:
                near_counts[threshold][li]+=int((values.abs()<threshold).sum().item())
        keep,keep_by_layer=_keep_rate(gates,valid)
        keeps.extend(keep.cpu().tolist())
        bylayers.extend(keep_by_layer.cpu().tolist())
        y=batch['y']>.5
        fpred=fact>=cfg.medication_threshold
        cpred=cf>=cfg.medication_threshold
        correct=(fpred==y)
        cf_correct=(cpred==y)
        fact_correct_pairs += int(correct.sum().item())
        fact_wrong_pairs += int((~correct).sum().item())
        correct_to_wrong += int((correct & ~cf_correct).sum().item())
        correct_to_correct += int((correct & cf_correct).sum().item())
        wrong_to_correct += int((~correct & cf_correct).sum().item())
        wrong_to_wrong += int((~correct & ~cf_correct).sum().item())
        cos=F.cosine_similarity(ctx,ref['context'],dim=-1,eps=1e-8)
        cos_corr_num+=(cos*correct).sum().item()
        cos_corr_den+=correct.sum().item()
        drift_corr_sum+=((cf-fact).abs()*correct).sum().item()
        tp=(y & fpred);tn=(~y & ~fpred);fp=(~y & fpred);fn=(y & ~fpred)
        # Reuse the exact logit-space definitions already used by v5's training
        # diagnostics, but aggregate them over the complete evaluation split.
        z_fact = torch.logit(fact.detach().clamp(min=1e-7, max=1.0-1e-7))
        signed_label = 2.0 * batch['y'].float() - 1.0  # +1 for FN, -1 for FP
        cf_margin = signed_label * (logits - boundary_threshold_logit)
        directional_delta = signed_label * (logits - z_fact)
        factual_violation = -signed_label * (z_fact - boundary_threshold_logit)
        cf_violation = F.relu(-cf_margin)
        violation_reduction = factual_violation - cf_violation
        for stratum_name, stratum_mask in (('fp', fp), ('fn', fn)):
            st = boundary_stats[stratum_name]
            n_stratum = int(stratum_mask.sum().item())
            if n_stratum:
                st['count'] += n_stratum
                st['directional_delta_sum'] += float(directional_delta.masked_select(stratum_mask).sum().item())
                st['factual_violation_sum'] += float(factual_violation.masked_select(stratum_mask).sum().item())
                st['cf_violation_sum'] += float(cf_violation.masked_select(stratum_mask).sum().item())
                st['violation_reduction_sum'] += float(violation_reduction.masked_select(stratum_mask).sum().item())
                st['cf_margin_sum'] += float(cf_margin.masked_select(stratum_mask).sum().item())
                # The medication decision rule is p >= threshold: for FP, a
                # tie at the boundary is still positive/wrong; for FN, it is
                # positive/correct. This exactly matches the existing C/Fix logic.
                crossed_mask = (cf_margin > 0) if stratum_name == 'fp' else (cf_margin >= 0)
                st['crossed'] += int(crossed_mask.masked_select(stratum_mask).sum().item())
        tp_before+=tp.sum().item();tn_before+=tn.sum().item()
        fp_before+=fp.sum().item();fn_before+=fn.sum().item()
        tp_keep+=(tp & cpred).sum().item();tn_keep+=(tn & ~cpred).sum().item()
        fp_fixed+=(fp & ~cpred).sum().item();fn_fixed+=(fn & cpred).sum().item()
        tp_broken+=(tp & ~cpred).sum().item();tn_broken+=(tn & cpred).sum().item()
        fp_still_wrong+=(fp & cpred).sum().item();fn_still_wrong+=(fn & ~cpred).sum().item()
        all_y.append(batch['y'].cpu().numpy());all_cf.append(cf.cpu().numpy());all_f.append(fact.cpu().numpy())
        all_pids.append(batch['pid'].cpu().numpy());all_hadm.append(batch['hadm_id'].cpu().numpy())
    y=np.concatenate(all_y);p=np.concatenate(all_cf);fp=np.concatenate(all_f)
    pids=np.concatenate(all_pids);hadm=np.concatenate(all_hadm)
    result=_patient_metrics(y,p,pids,cfg.medication_threshold)
    fact_result=_patient_metrics(y,fp,pids,cfg.medication_threshold)
    retention=(tp_keep+tn_keep)/max(1,tp_before+tn_before)
    def _boundary_summary(stratum):
        st = boundary_stats[stratum]
        if st['count'] == 0:
            return {
                'count': 0,
                'mean_directional_logit_delta': None,
                'mean_factual_boundary_violation': None,
                'mean_counterfactual_boundary_violation': None,
                'mean_boundary_violation_reduction': None,
                'mean_counterfactual_signed_margin': None,
                'boundary_crossed_count': 0,
                'boundary_crossed_rate': None,
            }
        n = st['count']
        return {
            'count': int(st['count']),
            'mean_directional_logit_delta': st['directional_delta_sum'] / n,
            'mean_factual_boundary_violation': st['factual_violation_sum'] / n,
            'mean_counterfactual_boundary_violation': st['cf_violation_sum'] / n,
            'mean_boundary_violation_reduction': st['violation_reduction_sum'] / n,
            'mean_counterfactual_signed_margin': st['cf_margin_sum'] / n,
            'boundary_crossed_count': int(st['crossed']),
            'boundary_crossed_rate': st['crossed'] / n,
        }
    boundary_summary = {
        'threshold_probability': float(cfg.medication_threshold),
        'threshold_logit': float(boundary_threshold_logit),
        'fp': _boundary_summary('fp'),
        'fn': _boundary_summary('fn'),
        'definitions': {
            'directional_delta': 's * (z_cf - z_fact); positive means movement toward the correct class',
            'counterfactual_signed_margin': 's * (z_cf - z_threshold); positive means the CF prediction crosses to the correct side',
            'boundary_violation': 'relu(-s * (z - z_threshold)); zero on the correct side',
            'boundary_violation_reduction': 'factual_violation - counterfactual_violation; positive means the remaining boundary distance is reduced',
            's': '+1 for FN and -1 for FP',
        },
    }
    result.update(fact_patient_ja=fact_result['patient_ja'],
                  error_boundary_improvement=boundary_summary,
                  mean_keep_rate=float(np.mean(keeps)),
                  mean_keep_by_layer=np.mean(np.asarray(bylayers),axis=0).round(6).tolist(),
                  near_zero_logit_by_layer={str(t): [near_counts[t][li] / max(1, logit_n[li])
                                                       for li in range(2)] for t in near_counts},
                  mean_correct_embedding_cosine=cos_corr_num/max(1,cos_corr_den),
                  mean_correct_probability_drift=drift_corr_sum/max(1,cos_corr_den),
                  correct_retention=retention,
                  tp_retention=tp_keep/max(1,tp_before),tn_retention=tn_keep/max(1,tn_before),
                  fp_correction=fp_fixed/max(1,fp_before),fn_correction=fn_fixed/max(1,fn_before),
                  # Primary reversal rates: each uses its own factual-status denominator.
                  fact_correct_pairs=int(fact_correct_pairs),fact_wrong_pairs=int(fact_wrong_pairs),
                  correct_to_wrong_count=int(correct_to_wrong),
                  correct_to_wrong_rate=correct_to_wrong/max(1,fact_correct_pairs),
                  correct_to_correct_count=int(correct_to_correct),
                  correct_to_correct_rate=correct_to_correct/max(1,fact_correct_pairs),
                  wrong_to_correct_count=int(wrong_to_correct),
                  wrong_to_correct_rate=wrong_to_correct/max(1,fact_wrong_pairs),
                  wrong_to_wrong_count=int(wrong_to_wrong),
                  wrong_to_wrong_rate=wrong_to_wrong/max(1,fact_wrong_pairs),
                  tp_broken_count=int(tp_broken),tp_broken_rate=tp_broken/max(1,tp_before),
                  tn_broken_count=int(tn_broken),tn_broken_rate=tn_broken/max(1,tn_before),
                  fp_still_wrong_count=int(fp_still_wrong),fn_still_wrong_count=int(fn_still_wrong),
                  fact_tp=int(tp_before),fact_tn=int(tn_before),fact_fp=int(fp_before),fact_fn=int(fn_before),
                  kept_tp=int(tp_keep),kept_tn=int(tn_keep),fixed_fp=int(fp_fixed),fixed_fn=int(fn_fixed),
                  total_medication_pairs=int(y.size),num_visits=int(len(y)))
    result['drug_transitions'] = _drug_transition_summary(
        fact_correct_pairs, fact_wrong_pairs, correct_to_wrong, correct_to_correct,
        wrong_to_correct, wrong_to_wrong)
    if prediction_path is not None:
        np.savez_compressed(prediction_path,y=y.astype(np.uint8),prob=p,fact_prob=fp,
                            pid=pids,hadm_id=hadm,threshold=cfg.medication_threshold)
    if per_drug_csv is not None:
        labels=y>.5;orig=fp>=cfg.medication_threshold;cfpred=p>=cfg.medication_threshold
        with open(per_drug_csv,'w',newline='',encoding='utf-8') as f:
            w=csv.writer(f)
            w.writerow(['med_id','n_fact_correct','n_fact_error',
                        'correct_to_correct_count','correct_retention',
                        'correct_to_wrong_count','correct_to_wrong_rate',
                        'wrong_to_correct_count','wrong_to_correct_rate',
                        'wrong_to_wrong_count','wrong_persistence_rate',
                        'fact_positive','cf_positive'])
            for m in range(y.shape[1]):
                ok=orig[:,m]==labels[:,m];cfok=cfpred[:,m]==labels[:,m]
                c2w=ok & ~cfok;w2c=(~ok) & cfok
                w2w=(~ok) & (~cfok);c2c=ok & cfok
                w.writerow([m,int(ok.sum()),int((~ok).sum()),
                            int(c2c.sum()),float(c2c.sum()/max(1,int(ok.sum()))),
                            int(c2w.sum()),float(c2w.sum()/max(1,int(ok.sum()))),
                            int(w2c.sum()),float(w2c.sum()/max(1,int((~ok).sum()))),
                            int(w2w.sum()),float(w2w.sum()/max(1,int((~ok).sum()))),
                            int(orig[:,m].sum()),int(cfpred[:,m].sum())])
    # Post-hoc visit-level transition statistics are deliberately optional. The
    # normal training-time validation path does not compute or write them.
    if include_visit_stats:
        labels = y > .5
        fact_pred = fp >= cfg.medication_threshold
        cf_pred = p >= cfg.medication_threshold
        fact_correct = fact_pred == labels
        cf_correct = cf_pred == labels
        c2w = fact_correct & ~cf_correct
        c2c = fact_correct & cf_correct
        w2c = ~fact_correct & cf_correct
        w2w = ~fact_correct & ~cf_correct

        # EvidenceDataset guarantees one row per (patient, admission/visit).
        # Enforce that invariant so the denominator is truly the number of visits.
        visit_keys = np.stack([pids.astype(np.int64), hadm.astype(np.int64)], axis=1)
        unique_keys = np.unique(visit_keys, axis=0)
        if len(unique_keys) != len(visit_keys):
            raise ValueError('Duplicate (pid, hadm_id) rows found; cannot compute visit-level averages safely')

        fact_correct_n = fact_correct.sum(axis=1).astype(np.int64)
        fact_wrong_n = (~fact_correct).sum(axis=1).astype(np.int64)
        c2w_n = c2w.sum(axis=1).astype(np.int64)
        c2c_n = c2c.sum(axis=1).astype(np.int64)
        w2c_n = w2c.sum(axis=1).astype(np.int64)
        w2w_n = w2w.sum(axis=1).astype(np.int64)
        net_n = w2c_n - c2w_n
        n_visits = int(len(visit_keys))

        visit_summary = {
            'num_visits': n_visits,
            'total_correct_to_wrong_count': int(c2w_n.sum()),
            'mean_correct_to_wrong_per_visit': float(c2w_n.mean()) if n_visits else 0.0,
            'median_correct_to_wrong_per_visit': float(np.median(c2w_n)) if n_visits else 0.0,
            'p90_correct_to_wrong_per_visit': float(np.percentile(c2w_n, 90)) if n_visits else 0.0,
            'visits_with_correct_to_wrong': int((c2w_n > 0).sum()),
            'fraction_visits_with_correct_to_wrong': float((c2w_n > 0).mean()) if n_visits else 0.0,
            'total_wrong_to_correct_count': int(w2c_n.sum()),
            'mean_wrong_to_correct_per_visit': float(w2c_n.mean()) if n_visits else 0.0,
            'median_wrong_to_correct_per_visit': float(np.median(w2c_n)) if n_visits else 0.0,
            'p90_wrong_to_correct_per_visit': float(np.percentile(w2c_n, 90)) if n_visits else 0.0,
            'visits_with_wrong_to_correct': int((w2c_n > 0).sum()),
            'fraction_visits_with_wrong_to_correct': float((w2c_n > 0).mean()) if n_visits else 0.0,
            'mean_net_correction_per_visit': float(net_n.mean()) if n_visits else 0.0,
            'total_net_correction_count': int(net_n.sum()),
            'mean_fact_correct_medications_per_visit': float(fact_correct_n.mean()) if n_visits else 0.0,
            'mean_fact_wrong_medications_per_visit': float(fact_wrong_n.mean()) if n_visits else 0.0,
        }
        # Cross-check visit-level totals against the already accumulated pair-level counts.
        assert visit_summary['total_correct_to_wrong_count'] == int(correct_to_wrong)
        assert visit_summary['total_wrong_to_correct_count'] == int(wrong_to_correct)
        result['visit_transition'] = visit_summary

        if per_visit_csv is not None:
            with open(per_visit_csv, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow([
                    'pid', 'hadm_id', 'fact_correct_medications', 'fact_wrong_medications',
                    'correct_to_wrong_count', 'correct_to_correct_count',
                    'wrong_to_correct_count', 'wrong_to_wrong_count',
                    'correct_to_wrong_rate_within_fact_correct',
                    'wrong_to_correct_rate_within_fact_wrong',
                    'net_correction_count_w2c_minus_c2w',
                ])
                for i in range(n_visits):
                    w.writerow([
                        int(pids[i]), int(hadm[i]), int(fact_correct_n[i]), int(fact_wrong_n[i]),
                        int(c2w_n[i]), int(c2c_n[i]), int(w2c_n[i]), int(w2w_n[i]),
                        float(c2w_n[i] / max(1, int(fact_correct_n[i]))),
                        float(w2c_n[i] / max(1, int(fact_wrong_n[i]))),
                        int(net_n[i]),
                    ])
    return result

def feasible(val,cfg):
    return (val['patient_ja'] >= val['fact_patient_ja'] - cfg.ja_tolerance
            and val['correct_retention'] >= cfg.min_correct_retention
            and val['mean_correct_embedding_cosine'] >= cfg.min_embedding_cosine)

def method_id(cfg):
    return f'MCEG_SHARED_DIRECTED_{cfg.experiment}_FACT_ANCHOR_V6_1_INDEPENDENT_REPR_TP_TN'

def sha256(path):
    return _sha256(path)

def _save_checkpoint(out,name,epoch,cfg,factual,gate,optimizer,val):
    ck=dict(method=method_id(cfg),epoch=epoch,config=asdict(cfg),
            factual_sha256=sha256(cfg.factual_checkpoint),gate=gate.state_dict(),
            optimizer=optimizer.state_dict(),val=val,
            rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            rng_numpy=np.random.get_state(),rng_python=random.getstate())
    _atomic_checkpoint(out/name,ck)

def _locked_config(cfg,ck):
    ignored={'epochs','device','num_workers','log_every','grad_monitor_every','grad_spike_multiplier','out_dir','eval_test_every_epoch'}
    bad={k:(v,getattr(cfg,k)) for k,v in ck['config'].items()
         if k not in ignored and k in asdict(cfg) and v!=getattr(cfg,k)}
    if bad:
        raise ValueError(f'Resume config mismatch (start a new output directory for a new experiment): {bad}')

def load_gate(cfg,factual,device,checkpoint):
    ck=_torchload(checkpoint,device='cpu')
    if ck.get('method')!=method_id(cfg):
        raise ValueError(f'Checkpoint experiment mismatch: expected {method_id(cfg)}, got {ck.get("method")}')
    if ck.get('factual_sha256')!=sha256(cfg.factual_checkpoint):
        raise ValueError('Factual checkpoint SHA256 mismatch')
    gate=make_gate(factual,cfg,device)
    gate.load_state_dict(ck['gate'],strict=True)
    return gate,ck

def train(cfg,restart=False,resume=False):
    validate(cfg)
    if restart and resume:raise ValueError('Cannot restart and resume together')
    _seed_everything(cfg.seed)
    device=torch.device(f'cuda:{cfg.device}' if torch.cuda.is_available() else 'cpu')
    out=Path(cfg.out_dir)
    if out.exists() and not (restart or resume):
        raise FileExistsError(f'{out} already exists; use --restart_train (archives old run) or --resume_train')
    ds,proto,loaders=_load_data(cfg)
    factual=_load_factual(ds,proto,cfg,device)
    if resume:
        gate,ck=load_gate(cfg,factual,device,out/'last.pt')
        _locked_config(cfg,ck)
        start=int(ck['epoch'])+1
    else:
        gate=make_gate(factual,cfg,device)
        start=1
    optimizer=_optimizer(gate,cfg)
    if resume:
        optimizer.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng_torch'].cpu())
        _restore_cuda_rng_states(ck.get('rng_cuda'))
        np.random.set_state(ck['rng_numpy'])
        random.setstate(ck['rng_python'])
        history=[json.loads(z) for z in (out/'history.jsonl').read_text().splitlines() if z]
        if not history or int(history[-1]['epoch'])!=start-1:
            raise ValueError('History/checkpoint mismatch')
    else:
        if restart:_archive_run(out,cfg)
        out.mkdir(parents=True,exist_ok=False)
        _write_json(out/'config.json',asdict(cfg)|{'method':method_id(cfg),'factual_sha256':sha256(cfg.factual_checkpoint)})
        (out/'history.jsonl').write_text('')
        history=[]

    best_ja=-float('inf');best_sparse=float('inf');min_keep=float('inf')
    best_ja_epoch=best_sparse_epoch=min_keep_epoch=-1
    min_keep_feasible=None
    for row in history:
        val=row['val'];e=int(row['epoch'])
        if val['patient_ja']>best_ja:
            best_ja=float(val['patient_ja']);best_ja_epoch=e
        if val['mean_keep_rate']<min_keep:
            min_keep=float(val['mean_keep_rate']);min_keep_epoch=e
            min_keep_feasible=feasible(val,cfg)
        if feasible(val,cfg) and val['mean_keep_rate']<best_sparse:
            best_sparse=float(val['mean_keep_rate']);best_sparse_epoch=e

    print('[SHARED EXPERIMENT PLAN]',json.dumps(dict(
          experiment=cfg.experiment,root=cfg.root,seed=cfg.seed,epochs=cfg.epochs,
          lambda_cf=cfg.lambda_cf,
          lambda_fp=(cfg.lambda_fp if cfg.experiment=='B' else 0.0),
          lambda_fn=(cfg.lambda_fn if cfg.experiment=='B' else 0.0),
          error_objective=(
              'disabled; preservation-only experiment A' if cfg.experiment == 'A' else
              f'conditional preserve-corrected / improve-still-wrong; FP weight={cfg.lambda_fp}, FN weight={cfg.lambda_fn}'
          ),
          representation_objective=(
              f'lambda_cf * ({cfg.positive_cf_weight} * mean_TP_distortion + '
              f'{cfg.negative_cf_weight} * mean_TN_distortion); configured TP/TN weights sum to one; '
              'no batch-dependent renormalization'
          ),
          lambda_sparse=cfg.lambda_sparse,positive_cf_weight=cfg.positive_cf_weight,
          negative_cf_weight=cfg.negative_cf_weight,decision_margin=cfg.decision_margin,
          improvement_margin=cfg.improvement_margin,min_correct_retention=cfg.min_correct_retention,
          factual_frozen=True,shared_gate=True,relations_per_visit=1,
          grad_monitor_every=cfg.grad_monitor_every,
          grad_monitor_components=['weighted_repr_TP','weighted_repr_TN','weighted_repr_total',
                                    'weighted_FP','weighted_FN','weighted_error','weighted_L0'],
          grad_clip=cfg.grad_clip,grad_spike_multiplier=cfg.grad_spike_multiplier,
          gradient_clip_stats='all train batches: preclip global norm, clip coefficient, rate, mean, p95, max',
          drug_transition_metrics={
              'correct_to_wrong':'factual-correct pairs that become incorrect / all factual-correct pairs',
              'wrong_to_correct':'factual-incorrect pairs that become correct / all factual-incorrect pairs',
              'evaluation':'validation every epoch; train online aggregates also recorded'},
          min_keep_rule='minimum validation mean_keep_rate over all epochs, feasibility ignored',
          best_sparse_rule='minimum validation mean_keep_rate among feasible epochs',
          output=str(out),start_epoch=start)),flush=True)

    for epoch in range(start,cfg.epochs+1):
        train_stats=train_epoch(factual,gate,optimizer,loaders['train'],cfg,device,epoch)
        val=evaluate(factual,gate,loaders['val'],cfg,device)
        is_feasible=feasible(val,cfg)
        if val['patient_ja']>best_ja+1e-9:
            best_ja=float(val['patient_ja']);best_ja_epoch=epoch
            _save_checkpoint(out,'best_ja.pt',epoch,cfg,factual,gate,optimizer,val)
        if val['mean_keep_rate']<min_keep-1e-9:
            min_keep=float(val['mean_keep_rate']);min_keep_epoch=epoch
            min_keep_feasible=is_feasible
            _save_checkpoint(out,'min_keep.pt',epoch,cfg,factual,gate,optimizer,val)
        if is_feasible and val['mean_keep_rate']<best_sparse-1e-9:
            best_sparse=float(val['mean_keep_rate']);best_sparse_epoch=epoch
            _save_checkpoint(out,'best_sparse.pt',epoch,cfg,factual,gate,optimizer,val)

        row=dict(epoch=epoch,train=train_stats,val=val,feasible=is_feasible,
                 best_ja_epoch=best_ja_epoch,best_sparse_epoch=best_sparse_epoch,
                 min_keep_epoch=min_keep_epoch,min_keep_feasible=min_keep_feasible,
                 best_sparse_keep=(best_sparse if math.isfinite(best_sparse) else None),
                 min_keep=(min_keep if math.isfinite(min_keep) else None))
        history.append(row)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        _save_checkpoint(out,'last.pt',epoch,cfg,factual,gate,optimizer,val)

        gm=train_stats['gradient_monitor'];gmean=gm['mean']
        gc=train_stats['gradient_clip'];tr=train_stats['drug_transitions']
        print(f'[SHARED-{cfg.experiment} EPOCH] {epoch}/{cfg.epochs} '
              f'JA={val["patient_ja"]:.6f} factJA={val["fact_patient_ja"]:.6f} '
              f'keep={val["mean_keep_rate"]:.4f} L1={val["mean_keep_by_layer"][0]:.4f} '
              f'L2={val["mean_keep_by_layer"][1]:.4f} '
              f'C2W={val["correct_to_wrong_count"]}/{val["fact_correct_pairs"]}({val["correct_to_wrong_rate"]:.4f}) '
              f'W2C={val["wrong_to_correct_count"]}/{val["fact_wrong_pairs"]}({val["wrong_to_correct_rate"]:.4f}) '
              f'correct_retention={val["correct_retention"]:.5f} '
              f'FP_fixed={val["fp_correction"]:.4f} FN_fixed={val["fn_correction"]:.4f} '
              f'train_C2W={tr["correct_to_wrong_rate"]:.4f} train_W2C={tr["wrong_to_correct_rate"]:.4f} '
              f'reprcos={val["mean_correct_embedding_cosine"]:.5f} feasible={int(is_feasible)} '
              f'best_sparse={best_sparse:.4f}@{best_sparse_epoch} '
              f'min_keep={min_keep:.4f}@{min_keep_epoch}(feasible={int(bool(min_keep_feasible))}) '
              f'clip_rate={gc["clip_rate"]:.4f} clip_pre_p95={gc["preclip_norm_p95"]:.4f} '
              f'clip_pre_max={gc["preclip_norm_max"]:.4f} clip_spikes={gc["spike_count"]} '
              f'grad_cos_RFP={_fmt_optional(gmean.get("grad_cos_repr_fp"))} '
              f'grad_cos_RFN={_fmt_optional(gmean.get("grad_cos_repr_fn"))} '
              f'grad_cos_TPTN={_fmt_optional(gmean.get("grad_cos_repr_tp_tn"))} '
              f'grad_cos_TPFP={_fmt_optional(gmean.get("grad_cos_repr_tp_fp"))} '
              f'grad_cos_TNFP={_fmt_optional(gmean.get("grad_cos_repr_tn_fp"))} '
              f'grad_cos_FPFN={_fmt_optional(gmean.get("grad_cos_fp_fn"))} '
              f'grad_cos_RE={_fmt_optional(gmean.get("grad_cos_repr_error"))} '
              f'grad_cos_task_L0={_fmt_optional(gmean.get("grad_cos_task_sparse"))} '
              f'grad_conflict_RFP={_fmt_optional(gm["negative_cosine_rate"]["repr_fp"])} '
              f'grad_conflict_RFN={_fmt_optional(gm["negative_cosine_rate"]["repr_fn"])} '
              f'grad_conflict_FPFN={_fmt_optional(gm["negative_cosine_rate"]["fp_fn"])}',flush=True)

    # Test is used only after validation-based model selection.
    final={}
    for name in ('best_ja','best_sparse','min_keep','last'):
        path=out/f'{name}.pt'
        if not path.exists():continue
        gate_test,ck=load_gate(cfg,factual,device,path)
        final[name]={'epoch':ck['epoch'],'selection_rule':(
            'max validation JA' if name=='best_ja' else
            'minimum validation Keep among feasible epochs' if name=='best_sparse' else
            'minimum validation Keep irrespective of feasibility' if name=='min_keep' else
            'last training epoch'),
            'val_feasible':feasible(ck['val'],cfg)}
        for split in ('val','test'):
            final[name][split]=evaluate(factual,gate_test,loaders[split],cfg,device,
                prediction_path=out/f'{split}_{name}_pred.npz',
                per_drug_csv=out/f'{split}_{name}_per_drug.csv')
            fm=final[name][split]
            print(f'[SHARED-{cfg.experiment} FINAL] model={name} epoch={ck["epoch"]} '
                  f'split={split} JA={fm["patient_ja"]:.6f} '
                  f'keep={fm["mean_keep_rate"]:.4f} '
                  f'C2W={fm["correct_to_wrong_count"]}/{fm["fact_correct_pairs"]}({fm["correct_to_wrong_rate"]:.4f}) '
                  f'W2C={fm["wrong_to_correct_count"]}/{fm["fact_wrong_pairs"]}({fm["wrong_to_correct_rate"]:.4f}) '
                  f'val_feasible={int(final[name]["val_feasible"])}',flush=True)
    _write_json(out/'final_metrics.json',final)
    summary={
        'best_ja': {'epoch':best_ja_epoch,'val_ja':best_ja if math.isfinite(best_ja) else None},
        'best_sparse': {'epoch':best_sparse_epoch,'val_keep':best_sparse if math.isfinite(best_sparse) else None},
        'min_keep': {'epoch':min_keep_epoch,'val_keep':min_keep if math.isfinite(min_keep) else None,
                     'feasible': min_keep_feasible},
        'selection_note':'min_keep is diagnostic only; best_sparse is the feasible sparse checkpoint.'
    }
    _write_json(out/'selection_summary.json',summary)
    return final

def evaluate_existing(cfg):
    out=Path(cfg.out_dir)
    ck=_torchload(out/'last.pt')
    stored=Config(**{k:v for k,v in ck['config'].items() if k in Config.__dataclass_fields__})
    if stored.experiment!=cfg.experiment:
        raise ValueError(f'Experiment mismatch saved={stored.experiment} requested={cfg.experiment}')
    stored.out_dir=cfg.out_dir
    stored.device=cfg.device
    _seed_everything(stored.seed)
    device=torch.device(f'cuda:{stored.device}' if torch.cuda.is_available() else 'cpu')
    ds,proto,loaders=_load_data(stored)
    factual=_load_factual(ds,proto,stored,device)
    final={}
    summary_rows=[]
    for name in ('best_ja','best_sparse','min_keep','last'):
        path=out/f'{name}.pt'
        if not path.exists():continue
        g,record=load_gate(stored,factual,device,path)
        final[name]={'epoch':record['epoch']}
        for split in ('val','test'):
            metrics=evaluate(factual,g,loaders[split],stored,device,
                prediction_path=out/f'{split}_{name}_pred.npz',
                per_drug_csv=out/f'{split}_{name}_per_drug.csv',
                include_visit_stats=True,
                per_visit_csv=out/f'{split}_{name}_per_visit.csv')
            final[name][split]=metrics
            vt=metrics['visit_transition']
            summary_rows.append({
                'checkpoint':name,'epoch':int(record['epoch']),'split':split,
                'num_visits':vt['num_visits'],
                'total_c2w':vt['total_correct_to_wrong_count'],
                'mean_c2w_per_visit':vt['mean_correct_to_wrong_per_visit'],
                'total_w2c':vt['total_wrong_to_correct_count'],
                'mean_w2c_per_visit':vt['mean_wrong_to_correct_per_visit'],
                'total_net_correction':vt['total_net_correction_count'],
                'mean_net_correction_per_visit':vt['mean_net_correction_per_visit'],
                'c2w_rate':metrics['correct_to_wrong_rate'],
                'w2c_rate':metrics['wrong_to_correct_rate'],
                'fp_error_count':metrics['error_boundary_improvement']['fp']['count'],
                'fp_mean_directional_delta':metrics['error_boundary_improvement']['fp']['mean_directional_logit_delta'],
                'fp_mean_boundary_reduction':metrics['error_boundary_improvement']['fp']['mean_boundary_violation_reduction'],
                'fp_boundary_crossed_rate':metrics['error_boundary_improvement']['fp']['boundary_crossed_rate'],
                'fn_error_count':metrics['error_boundary_improvement']['fn']['count'],
                'fn_mean_directional_delta':metrics['error_boundary_improvement']['fn']['mean_directional_logit_delta'],
                'fn_mean_boundary_reduction':metrics['error_boundary_improvement']['fn']['mean_boundary_violation_reduction'],
                'fn_boundary_crossed_rate':metrics['error_boundary_improvement']['fn']['boundary_crossed_rate'],
            })
            print(
                f"[POSTHOC-VISIT] checkpoint={name} epoch={record['epoch']} split={split} "
                f"visits={vt['num_visits']} "
                f"C2W={vt['total_correct_to_wrong_count']} "
                f"C2W_per_visit={vt['mean_correct_to_wrong_per_visit']:.6f} "
                f"W2C={vt['total_wrong_to_correct_count']} "
                f"W2C_per_visit={vt['mean_wrong_to_correct_per_visit']:.6f} "
                f"NET_per_visit={vt['mean_net_correction_per_visit']:.6f} "
                f"FP_delta={_fmt_optional(metrics['error_boundary_improvement']['fp']['mean_directional_logit_delta'],6)} "
                f"FP_boundary_reduction={_fmt_optional(metrics['error_boundary_improvement']['fp']['mean_boundary_violation_reduction'],6)} "
                f"FP_cross={_fmt_optional(metrics['error_boundary_improvement']['fp']['boundary_crossed_rate'],6)} "
                f"FN_delta={_fmt_optional(metrics['error_boundary_improvement']['fn']['mean_directional_logit_delta'],6)} "
                f"FN_boundary_reduction={_fmt_optional(metrics['error_boundary_improvement']['fn']['mean_boundary_violation_reduction'],6)} "
                f"FN_cross={_fmt_optional(metrics['error_boundary_improvement']['fn']['boundary_crossed_rate'],6)}",
                flush=True)
    _write_json(out/'final_metrics.json',final)
    summary_path=out/'visit_transition_summary.csv'
    with open(summary_path,'w',newline='',encoding='utf-8') as f:
        # Keep the summary schema synchronized with all metrics added above.
        # In particular, boundary-improvement fields are also included here.
        fields_out=list(dict.fromkeys(k for row in summary_rows for k in row.keys()))
        w=csv.DictWriter(f,fieldnames=fields_out,extrasaction='raise')
        w.writeheader()
        w.writerows(summary_rows)
    print(f'[POSTHOC-VISIT] summary_csv={summary_path}',flush=True)
    boundary_path=out/'error_boundary_improvement_summary.csv'
    boundary_fields=[
        'checkpoint','epoch','split','num_visits',
        'fp_error_count','fp_mean_directional_delta','fp_mean_boundary_reduction','fp_boundary_crossed_rate',
        'fn_error_count','fn_mean_directional_delta','fn_mean_boundary_reduction','fn_boundary_crossed_rate',
    ]
    with open(boundary_path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=boundary_fields)
        w.writeheader()
        for row in summary_rows:
            w.writerow({k:row.get(k) for k in boundary_fields})
    print(f'[POSTHOC-BOUNDARY] summary_csv={boundary_path}',flush=True)
    print(f'[POSTHOC-VISIT] metrics_json={out / "final_metrics.json"}',flush=True)
    return final

def synthetic_test(exp):
    """CPU test of Stage1 full-graph identity, shared gate, gradients, A/B strata."""
    _seed_everything(123)
    b,d,med=2,16,5
    model=Stage1MedicationPredictor(
        bg_dim=12,chronic_dim=12,acute_dim=12,exam_dim=12,med0_dim=12,
        safety_dim=12,d_dim=12,p_dim=12,num_med=med,med_prototypes=torch.randn(med,12),
        view_dim=d,nhead=4,dropout=0.,set_layers=2).eval()
    for p in model.parameters():p.requires_grad_(False)
    batch={f'{v}_embed':torch.randn(b,12) for v in ('bg','chronic','acute','exam','med0','safety')}
    batch.update(d_embed=torch.randn(b,2,12),p_embed=torch.randn(b,2,12),
                 d_mask=torch.ones(b,2,dtype=torch.bool),p_mask=torch.ones(b,2,dtype=torch.bool),
                 view_mask=torch.ones(b,8,dtype=torch.bool),
                 pid=torch.tensor([1,2]),hadm_id=torch.tensor([10,20]))
    with torch.no_grad():
        ref=forward_reference(model,batch)
    # force one incorrect fact for either label side while preserving correct cases
    y=(ref['prob']>=.35).float()
    y[0,0]=1-y[0,0]; y[1,1]=1-y[1,1]
    batch['y']=y
    cfg=Config(experiment=exp,
               lambda_fp=(1.0 if exp == 'B' else 0.0),
               lambda_fn=0.0,
               positive_cf_weight=0.6, negative_cf_weight=0.4,
               checkpoint_blocks=False)
    n=ref['z'].shape[1]
    full=torch.ones(b,2,n,n)
    logits,ctx=shared_forward(model,ref,full)
    assert torch.allclose(logits.sigmoid(),ref['prob'],atol=2e-5,rtol=1e-4), 'All-open shared graph must match Stage1 probabilities'
    assert torch.allclose(ctx,ref['context'],atol=2e-5,rtol=1e-4), 'All-open shared graph must match Stage1 representations'
    gate=make_gate(model,cfg,torch.device('cpu'))
    # Make some edges deterministically closed; ensure the learned selection can REOPEN via task gradients.
    with torch.no_grad():
        gate.bias.fill_(-.10)
    learned,l0=shared_mask(model,gate,ref,training=True)
    eval_g,_=shared_mask(model,gate,ref,training=False)
    assert torch.equal(learned.detach(),eval_g), 'Train STE hard mask != eval hard mask'
    assert learned.shape==(b,2,n,n)
    # Verify source/receiver score is genuinely directed, not symmetric.
    directed_logits=gate.layer_logits(0,ref['z'].detach(),valid_edges(ref['mask']))
    asym=(directed_logits-directed_logits.transpose(-1,-2)).abs()
    assert (asym.masked_select(valid_edges(ref['mask']))>1e-7).any(),         'Original directed gate score lost its source/receiver asymmetry' 
    assert ((learned.detach()<.5)&valid_edges(ref['mask'])[:,None]).any(), 'Need closed edges for gradient test'
    masked_logits,masked_ctx=shared_forward(model,ref,learned,checkpoint_blocks=False)
    loss,pieces=compute_losses(cfg,batch['y'],ref,masked_logits,masked_ctx,l0)
    expected_loss = (cfg.lambda_cf * pieces['repr']
                     + pieces['error']
                     + cfg.lambda_sparse * pieces['l0'])
    assert torch.allclose(loss, expected_loss), 'Loss coefficients must be assembled exactly once'
    assert cfg.lambda_cf == 1.0 and cfg.lambda_sparse == 0.5, 'Unexpected default objective weights'
    assert cfg.positive_cf_weight == 0.6 and cfg.negative_cf_weight == 0.4, 'Unexpected final TP/TN weights'
    assert abs(cfg.positive_cf_weight + cfg.negative_cf_weight - 1.0) < 1e-12
    assert torch.allclose(pieces['repr'],
        pieces['weighted_repr_tp'] + pieces['weighted_repr_tn']), 'TP/TN repr contributions must add directly'
    # TP/TN weights are a normalized mixture (sum=1), but each stratum is
    # independently averaged; an absent stratum is not renormalized to weight 1.
    repr_probe = torch.tensor([[1.0, 3.0, 5.0, 7.0]], requires_grad=True)
    tp_probe = torch.tensor([[True, True, False, False]])
    tn_probe = ~tp_probe
    repr_value, repr_details, _ = independent_repr_sum(
        repr_probe, [('tp', tp_probe, 0.6), ('tn', tn_probe, 0.4)])
    assert abs(float(repr_value.detach()) - 3.6) < 1e-6
    assert abs(repr_details['tp_weighted_contribution'] - 1.2) < 1e-6
    assert abs(repr_details['tn_weighted_contribution'] - 2.4) < 1e-6
    tp_only, _, _ = independent_repr_sum(repr_probe, [('tp', tp_probe, 0.6)])
    tn_only, _, _ = independent_repr_sum(repr_probe, [('tn', tn_probe, 0.4)])
    assert abs(float(tp_only.detach()) - 1.2) < 1e-6
    assert abs(float(tn_only.detach()) - 2.4) < 1e-6
    if exp == 'B':
        assert cfg.lambda_fp == 1.0 and cfg.lambda_fn == 0.0, 'Unexpected final FP/FN weights'
    assert pieces['counts']['fact_incorrect']>=2
    if exp=='A':
        assert pieces['counts']['fact_correct']>=1
    assert torch.isfinite(loss).item()
    # Avoid all gradients cancelling in the stratum objective: directly probe readout.
    probe=masked_ctx.square().sum()
    probe.backward(retain_graph=True)
    assert gate.bias.grad is not None and torch.isfinite(gate.bias.grad).all(), 'Gate missing gradient'
    assert float(gate.bias.grad.abs().sum())>1e-10, 'Closed-edge gradient must not be zero'
    gate.zero_grad(set_to_none=True)
    loss.backward()
    assert gate.bias.grad is not None and torch.isfinite(gate.bias.grad).all()
    assert all(p.grad is None for p in model.parameters()), 'Frozen factual model received grads'
    # Explicitly test corrected and uncorrected wrong-drug branches with synthetic logits.
    zfact=torch.tensor([[-1.0, 0.0]])
    zcf=torch.tensor([[0.0, -1.0]],requires_grad=True)
    ys=torch.tensor([[1.,0.]])
    relabel=(2*ys-1)
    bthr=math.log(.35/.65)
    correct=(zcf.detach()>=bthr)==(ys>.5)
    assert bool(correct.all())
    vals=F.relu(cfg.decision_margin-relabel*(zcf-bthr)).square()
    assert torch.isfinite(vals).all()
    vals.mean().backward()
    assert zcf.grad is not None
    # Deterministic transition-rate unit test: 3 factual-correct pairs (1 broken),
    # and 2 factual-wrong pairs (1 corrected). Denominators must remain separate.
    transition_probe = _drug_transition_summary(3, 2, 1, 2, 1, 1)
    assert abs(transition_probe['correct_to_wrong_rate'] - (1.0/3.0)) < 1e-12
    assert abs(transition_probe['wrong_to_correct_rate'] - 0.5) < 1e-12
    # Exercise one complete optimizer step and full 151-style shared evaluation.
    optimizer=_optimizer(gate,cfg)
    train_stats=train_epoch(model,gate,optimizer,[batch],cfg,torch.device('cpu'),1)
    assert train_stats['steps']==1 and math.isfinite(train_stats['repr'])
    assert train_stats['l0_weight'] == cfg.lambda_sparse and train_stats['mask_strength'] == 1.0, \
        'Loss/mask weights must be fixed from epoch 1 (no ramp)'
    visit_csv = Path('/tmp') / f'cfevimed_{exp.lower()}_synthetic_visit_stats.csv'
    val_stats=evaluate(model,gate,[batch],cfg,torch.device('cpu'),
                       include_visit_stats=True,per_visit_csv=visit_csv)
    assert math.isfinite(val_stats['patient_ja']) and 0 <= val_stats['mean_keep_rate'] <= 1
    assert val_stats['visit_transition']['num_visits'] == 2
    assert abs(val_stats['visit_transition']['mean_correct_to_wrong_per_visit'] -
               val_stats['correct_to_wrong_count'] / 2.0) < 1e-12
    assert abs(val_stats['visit_transition']['mean_wrong_to_correct_per_visit'] -
               val_stats['wrong_to_correct_count'] / 2.0) < 1e-12
    assert visit_csv.exists() and len(visit_csv.read_text(encoding='utf-8').splitlines()) == 3
    visit_csv.unlink()
    assert val_stats['fact_fp']+val_stats['fact_fn']>=2
    boundary = val_stats['error_boundary_improvement']
    assert boundary['fp']['count'] == val_stats['fact_fp']
    assert boundary['fn']['count'] == val_stats['fact_fn']
    for side, fixed_count in (('fp', val_stats['fixed_fp']), ('fn', val_stats['fixed_fn'])):
        if boundary[side]['count']:
            assert 0.0 <= boundary[side]['boundary_crossed_rate'] <= 1.0
            assert boundary[side]['boundary_crossed_count'] == fixed_count
        else:
            assert boundary[side]['boundary_crossed_rate'] is None
            assert fixed_count == 0
    assert val_stats['correct_to_wrong_count'] + val_stats['correct_to_correct_count'] == val_stats['fact_correct_pairs']
    assert val_stats['wrong_to_correct_count'] + val_stats['wrong_to_wrong_count'] == val_stats['fact_wrong_pairs']
    assert 0.0 <= val_stats['correct_to_wrong_rate'] <= 1.0
    assert 0.0 <= val_stats['wrong_to_correct_rate'] <= 1.0
    train_tr = train_stats['drug_transitions']
    assert train_tr['correct_to_wrong_count'] + train_tr['correct_to_correct_count'] == train_tr['fact_correct_count']
    assert train_tr['wrong_to_correct_count'] + train_tr['wrong_to_wrong_count'] == train_tr['fact_wrong_count']
    assert train_stats['gradient_clip']['batches'] == 1
    assert 0.0 <= train_stats['gradient_clip']['clip_rate'] <= 1.0
    # Explicitly test the B per-pair loss branch with 2 CF-correct and 2 CF-wrong cases.
    ycase=torch.tensor([[1.,0.,1.,0.]])
    logits_case=torch.tensor([[-0.60,-0.63,-0.69,-0.51]],requires_grad=True)
    fact_probs_case=torch.tensor([[0.33,0.37,0.33,0.37]])
    ref_case={'prob':fact_probs_case,'context':torch.randn(1,4,3)}
    cases_loss,cases_piece=compute_losses(cfg,ycase,ref_case,logits_case,
            torch.randn(1,4,3),torch.ones(1))
    assert cases_piece['counts']['fact_incorrect']==4
    assert cases_piece['counts']['fixed']==2 and cases_piece['counts']['wrong_stays']==2
    if exp=='B':
        assert float(cases_piece['error'].detach()) > 0
        # Final model supervises FP only: FN is evaluated but receives no direct loss.
        yb = ycase > .5
        fact_ok_b = (fact_probs_case >= cfg.medication_threshold) == yb
        fp_b = (~fact_ok_b) & (~yb)
        fn_b = (~fact_ok_b) & yb
        thr_b = math.log(cfg.medication_threshold / (1.0-cfg.medication_threshold))
        cf_ok_b = (logits_case.detach() >= thr_b) == yb
        s_b = 2*ycase - 1
        zf_b = torch.logit(fact_probs_case.clamp(1e-7, 1-1e-7))
        per_b = torch.where(
            cf_ok_b,
            F.relu(cfg.decision_margin - s_b*(logits_case-thr_b)).square(),
            F.relu(cfg.improvement_margin - s_b*(logits_case-zf_b)).square())
        expected_fp_loss = per_b.masked_select(fp_b).mean()
        assert torch.allclose(cases_piece['error'], expected_fp_loss, atol=1e-7, rtol=1e-6)
        assert abs(cases_piece['error_details']['fp_weight_share'] - 1.0) < 1e-7
        assert abs(cases_piece['error_details']['fn_weight_share']) < 1e-7
        g_fp = torch.autograd.grad(cases_piece['weighted_fp'], logits_case, retain_graph=True)[0]
        assert (g_fp[0, [1, 3]].abs() > 0).all() and (g_fp[0, [0, 2]] == 0).all()
        assert float(cases_piece['weighted_fn'].detach()) == 0.0
        cases_loss.backward()
        assert logits_case.grad is not None
        assert (logits_case.grad[0, [1, 3]].abs() > 0).all()
        assert (logits_case.grad[0, [0, 2]] == 0).all()
    else:
        # A must not learn any correction for fact-incorrect medication pairs.
        assert logits_case.grad is None
    print('[SHARED SELFTEST PASS]',dict(experiment=exp,all_open_matches_fact=True,
          gate_shared_across_medications=True,directed_relation=True,hard_forward_matches_eval=True,
          closed_gate_has_gradient=True,factual_frozen=True,
          fact_correct_count=pieces['counts']['fact_correct'],
          fact_error_count=pieces['counts']['fact_incorrect'],
          val_correct_to_wrong_rate=val_stats['correct_to_wrong_rate'],
          val_wrong_to_correct_rate=val_stats['wrong_to_correct_rate'],
          train_grad_clip_rate=train_stats['gradient_clip']['clip_rate'],
          transition_probe={'C2W':transition_probe['correct_to_wrong_rate'],
                             'W2C':transition_probe['wrong_to_correct_rate']}),flush=True)


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in ("1", "true", "yes", "y", "on"):
        return True
    if lowered in ("0", "false", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Final CF-EviMed: counterfactual-guided interpretable medication prediction"
    )
    parser.add_argument("--dataset", choices=project_config.DATASETS, default=project_config.DATASET)
    parser.add_argument("--mode", choices=("train", "evaluate", "selftest"), default="train")
    parser.add_argument("--experiment", choices=("A", "B"), default="B",
                        help="A=preservation-only ablation; B=final FP-correction model")
    parser.add_argument("--restart_train", action="store_true")
    parser.add_argument("--resume_train", action="store_true")

    defaults = Config()
    for field in fields(Config):
        if field.name in ("experiment", "dataset"):
            continue
        default_value = getattr(defaults, field.name)
        arg_name = "--" + field.name
        if isinstance(default_value, bool):
            parser.add_argument(arg_name, type=_parse_bool, default=None)
        else:
            parser.add_argument(arg_name, type=type(default_value), default=None)

    args = parser.parse_args(argv)
    if args.restart_train and args.resume_train:
        parser.error("--restart_train and --resume_train cannot be used together")

    cfg = Config()
    cfg.experiment = args.experiment
    cfg.dataset = args.dataset
    for field in fields(Config):
        if field.name in ("experiment", "dataset"):
            continue
        value = getattr(args, field.name)
        if value is not None:
            setattr(cfg, field.name, value)

    cfg.root = str(Path(args.root or project_config.dataset_root(cfg.dataset)).expanduser().resolve())
    cfg.factual_checkpoint = str(Path(args.factual_checkpoint or (project_config.factual_output(cfg.dataset, cfg.seed) / "best_stage1.pt")).expanduser().resolve())
    cfg.out_dir = str(Path(args.out_dir or project_config.counterfactual_output(cfg.dataset, cfg.seed)).expanduser().resolve())

    # A is a preservation-only ablation; B is the final FP-only correction model.
    if cfg.experiment == "A":
        if args.lambda_fp is None:
            cfg.lambda_fp = 0.0
        if args.lambda_fn is None:
            cfg.lambda_fn = 0.0

    validate(cfg)
    return args, cfg


def main(argv=None):
    args, cfg = parse_args(argv)
    if args.mode == "selftest":
        synthetic_test(cfg.experiment)
    elif args.mode == "evaluate":
        evaluate_existing(cfg)
    else:
        train(cfg, restart=args.restart_train, resume=args.resume_train)


if __name__ == "__main__":
    main()
