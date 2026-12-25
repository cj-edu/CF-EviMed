#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate all layer-keep ratio controls with ONE factual forward per batch.

No MCEG or Stage-1 model is trained here. The native MCEG best_sparse gate
supplies *total* per-admission off-diagonal directed edge budgets. Fixed ratio
controls redistribute that total budget across the two Set Transformer layers.
Both Random and Attention use exactly identical per-admission, per-layer counts.
All diagonal self-loops stay open, but are not counted toward budgets.

Fixed ratios, default: 1:1, 1:1.5, 1.5:1, 1:2, 2:1.
Optional relative ratios: multiply native [K1,K2] by [a,b] before normalizing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import config as project_config
import train_counterfactual as core
import selector_comparison as baseline

DEFAULT_RATIOS = '1:1,1:1.5,1.5:1,1:2,2:1'


def parse_ratio_spec(spec: str) -> list[tuple[str, float, float]]:
    result = []
    seen = set()
    for token in spec.split(','):
        token = token.strip()
        if not token:
            continue
        parts = token.split(':')
        if len(parts) != 2:
            raise ValueError(f'Ratio must be a:b: {token!r}')
        a, b = map(float, parts)
        if not np.isfinite([a, b]).all() or a <= 0 or b <= 0:
            raise ValueError(f'Ratios must have positive finite weights: {token}')
        canonical = f'{a:g}:{b:g}'
        if canonical in seen:
            raise ValueError(f'Duplicate ratio: {canonical}')
        seen.add(canonical)
        result.append((canonical, a, b))
    if not result:
        raise ValueError('No layer ratios specified')
    return result


def budget_for_ratio(native: torch.Tensor, candidate: torch.Tensor,
                     a: float, b: float, *, mode: str = 'fixed'):
    """Compute target budgets, with exact total preservation and capacity clamps.

    native [B,2] integer MCEG off-diagonal edge counts.
    candidate [B] number of valid directed non-self edges per layer.
    For fixed mode the requested ratio is target K1:K2 = a:b.
    For relative mode the ratio weights are nativeK1*a : nativeK2*b.
    If one layer would exceed its capacity, clamp and transfer to other layer.
    """
    if native.ndim != 2 or native.shape[1] != 2 or candidate.shape != (native.shape[0],):
        raise ValueError('Expected native [B,2] and candidate [B]')
    if mode not in ('fixed', 'relative') or not (a > 0 and b > 0):
        raise ValueError('Invalid budget allocation mode/weight')
    if not torch.is_floating_point(native) and native.dtype not in (torch.int32, torch.int64):
        raise ValueError('Budget native must be numeric')
    native = native.long()
    candidate = candidate.long()
    if (native < 0).any() or (native > candidate[:, None]).any():
        raise ValueError('Reference budget exceeds candidate capacity')
    total = native.sum(dim=-1)
    if mode == 'fixed':
        fraction = torch.full_like(total, float(a / (a+b)), dtype=torch.float64)
    else:
        weight1 = native[:, 0].double() * a
        weight2 = native[:, 1].double() * b
        denom = weight1 + weight2
        fraction = torch.where(denom > 0, weight1 / denom.clamp_min(1e-20), torch.full_like(weight1, a/(a+b)))
    # Half-up deterministic integer rounding; avoid torch.round banker's rounding.
    ideal_k1 = torch.floor(total.double() * fraction + 0.5).long()
    min_k1 = (total - candidate).clamp_min(0)
    max_k1 = torch.minimum(candidate, total)
    k1 = torch.maximum(torch.minimum(ideal_k1, max_k1), min_k1)
    k2 = total - k1
    result = torch.stack([k1, k2], dim=-1)
    assert torch.equal(result.sum(-1), total)
    assert (result >= 0).all() and (result <= candidate[:, None]).all()
    was_clamped = (k1 != ideal_k1)
    return result, was_clamped


def _case_id(mode: str, label: str) -> str:
    return f'{mode}_{label.replace(".","p").replace(":","to")}'


def _write_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class MetricAccumulator:
    """Maintain sufficient prediction arrays and evidence-fidelity sums."""
    def __init__(self):
        self.probs = []
        self.keep_by_layer = []
        self.correct_cos_sum = 0.
        self.correct_drift_sum = 0.
        self.correct_count = 0
        self.selected_edge_counts = np.zeros(2, dtype=np.int64)
        self.candidate_edge_counts = np.zeros(2, dtype=np.int64)
        self.total_ref_edges = np.zeros(2, dtype=np.int64)

    def add(self, *, prob, context, factual_prob, factual_context, y,
            valid, mask, allocated, reference_budgets, threshold):
        edge_counts = ((mask > .5) & valid[:, None]).sum(dim=(-1, -2)).long()
        if not torch.equal(edge_counts, allocated):
            raise AssertionError('Exact per-admission/per-layer allocated budget mismatch')
        if not torch.equal(edge_counts.sum(-1), reference_budgets.sum(-1)):
            raise AssertionError('Per-admission TOTAL edge budget mismatch')
        self.probs.append(prob.cpu().numpy())
        total_valid = valid.sum(dim=(-1, -2))
        self.keep_by_layer.append((edge_counts.float() / total_valid.clamp_min(1)[:,None]).cpu().numpy())
        self.selected_edge_counts += edge_counts.cpu().numpy().sum(axis=0)
        self.candidate_edge_counts += int(total_valid.sum().item())
        self.total_ref_edges += reference_budgets.cpu().numpy().sum(axis=0)
        factual_correct = ((factual_prob >= threshold) == (y > .5))
        cosine = F.cosine_similarity(context, factual_context, dim=-1, eps=1e-8)
        self.correct_cos_sum += float((cosine * factual_correct).sum().item())
        self.correct_drift_sum += float(((prob-factual_prob).abs() * factual_correct).sum().item())
        self.correct_count += int(factual_correct.sum().item())

    def finish(self, *, y, factual_prob, pid, threshold, n_visits):
        probs = np.concatenate(self.probs, axis=0).astype(np.float64)
        keep = np.concatenate(self.keep_by_layer, axis=0).astype(np.float64)
        if probs.shape != factual_prob.shape or probs.shape != y.shape or len(probs) != n_visits:
            raise AssertionError('Visit order or prediction shape mismatch')
        result = baseline._metrics(y, probs, factual_prob, pid, None, keep, threshold)
        result['mean_correct_embedding_cosine'] = self.correct_cos_sum / max(1,self.correct_count)
        result['mean_correct_probability_drift'] = self.correct_drift_sum / max(1,self.correct_count)
        result['mean_reference_edges_per_visit_by_layer'] = (self.total_ref_edges/max(1,n_visits)).astype(float).tolist()
        result['reference_edges_total_by_layer'] = self.total_ref_edges.astype(int).tolist()
        result['selected_edges_total_by_layer'] = self.selected_edge_counts.astype(int).tolist()
        result['candidate_edges_total_by_layer'] = self.candidate_edge_counts.astype(int).tolist()
        result['budget_keep_by_layer_from_counts'] = (
            self.selected_edge_counts / np.maximum(self.candidate_edge_counts, 1)
        ).astype(float).tolist()
        # Budget exactness is asserted FOR EACH visit and layer before accumulation.
        result['budget_match_exact'] = True
        result['total_budget_match_exact'] = (
            int(self.selected_edge_counts.sum()) == int(self.total_ref_edges.sum())
        )
        if not result['total_budget_match_exact']:
            raise AssertionError('Aggregate total edge budget mismatch')
        return result


def _load_factual_and_reference(args, device):
    cfg = core.Config()
    cfg.dataset = args.dataset
    cfg.root = args.root
    cfg.factual_checkpoint = args.factual_checkpoint
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.seed = args.seed
    cfg.device = args.device
    cfg.gate_rank = args.gate_rank
    cfg.gate_bias = args.gate_bias
    cfg.hard_concrete_temperature = args.hard_concrete_temperature
    cfg.checkpoint_blocks = False
    cfg.medication_threshold = args.medication_threshold
    core._seed_everything(args.seed)
    ds, proto, loaders = core._load_data(cfg)
    factual = core._load_factual(ds, proto, cfg, device)
    ref_path = Path(args.reference_checkpoint)
    if not ref_path.is_file():
        raise FileNotFoundError(f'MCEG best_sparse not found: {ref_path}')
    gate, ref_ck = core.load_gate(cfg, factual, device, ref_path)
    return cfg, factual, gate, ref_ck, loaders


def evaluate(args):
    if args.random_repeats < 1:
        raise ValueError('random_repeats must be >=1')
    modes = ('fixed','relative') if args.allocation_mode == 'both' else (args.allocation_mode,)
    ratios = parse_ratio_spec(args.ratios)
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    cfg, factual, gate, ref_ck, loaders = _load_factual_and_reference(args, device)
    factual.eval()
    gate.eval()

    cases = [(mode,label,a,b,_case_id(mode,label)) for mode in modes for label,a,b in ratios]
    output = {
        'metadata': {
            'method': 'MCEG_LAYER_RATIO_BUDGET_SWEEP_V1',
            'seed': int(args.seed),
            'reference_checkpoint': str(Path(args.reference_checkpoint).resolve()),
            'reference_sha256': _sha256(Path(args.reference_checkpoint)),
            'reference_epoch': int(ref_ck['epoch']),
            'factual_checkpoint': str(Path(args.factual_checkpoint).resolve()),
            'factual_sha256': _sha256(Path(args.factual_checkpoint)),
            'random_repeats': int(args.random_repeats),
            'ratios': [r[1] for r in cases],
            'case_ids': [r[-1] for r in cases],
            'allocation_mode': args.allocation_mode,
            'budget_definition': 'per-admission total off-diagonal directed edge count from native best_sparse; self-loops excluded',
            'capacity_policy': 'half-up rounding; clamp layer1 into [max(0,total-E),min(E,total)]; remainder goes to layer2; track capacity_clamped_visits',
            'attention_protocol': 'full factual attention; mean over heads; global top-k per Set layer; frozen full first layer for second-layer attention',
            'random_protocol': 'uniform without replacement; 10 draws by default; common random ordering across ratios for the same seed/split/replicate',
            'reporting_note': 'Fixed ratio targets are edge COUNTS K1:K2, not pruning rates; displayed mean keep by layer is per-visit mean and may differ after capacity clamps.',
        },
        'splits': {}
    }

    for split_name in ('val','test'):
        print(f'[RATIO SWEEP START] seed={args.seed} split={split_name} cases={len(cases)} random_repeats={args.random_repeats}',flush=True)
        case_acc = {}
        generators = {}
        cap_diagnostics = {}
        for idx,(mode,label,a,b,cid) in enumerate(cases):
            case_acc[cid] = {'attention':MetricAccumulator(),
                             'random':[MetricAccumulator() for _ in range(args.random_repeats)]}
            cap_diagnostics[cid] = {'clamped_visits':0,'total_visits':0,'edge_l1':0,'edge_l2':0,
                                     'requested_ratio':label,'allocation_mode':mode}
            generators[cid] = []
            for rep in range(args.random_repeats):
                gen = torch.Generator(device='cpu')
                # Identical draws across cases for each replicate; paired comparisons
                # vary only the layer allocation, not their random ordering.
                gen.manual_seed(args.seed+1009*(rep+1)+(0 if split_name=='val' else 500000))
                generators[cid].append(gen)

        all_y, all_fact, all_pid = [],[],[]
        with torch.no_grad():
            for batch_idx, raw in enumerate(loaders[split_name], 1):
                batch = core._move(raw, device)
                ref = core.forward_reference(factual,batch)
                valid = core.valid_edges(ref['mask'])
                reference_masks,_,_ = core.shared_mask(factual,gate,ref,training=False,return_logits=True)
                native = baseline._budget_from_reference(reference_masks,valid)
                candidate = valid.sum(dim=(-1,-2)).long()
                attn = baseline._factual_attention_scores(factual,ref)

                # The source data loader order is reused for every selector.
                all_y.append(batch['y'].cpu().numpy())
                all_fact.append(ref['prob'].cpu().numpy())
                all_pid.append(batch['pid'].cpu().numpy())
                for mode,label,a,b,cid in cases:
                    budgets,clamped = budget_for_ratio(native,candidate,a,b,mode=mode)
                    cap_diagnostics[cid]['clamped_visits'] += int(clamped.sum().item())
                    cap_diagnostics[cid]['total_visits'] += int(budgets.shape[0])
                    cap_diagnostics[cid]['edge_l1'] += int(budgets[:,0].sum().item())
                    cap_diagnostics[cid]['edge_l2'] += int(budgets[:,1].sum().item())

                    amask = baseline._topk_masks(attn,valid,budgets)
                    alogits,acontext = core.shared_forward(factual,ref,amask,checkpoint_blocks=False)
                    case_acc[cid]['attention'].add(prob=alogits.sigmoid(),context=acontext,
                        factual_prob=ref['prob'],factual_context=ref['context'],y=batch['y'],
                        valid=valid,mask=amask,allocated=budgets,reference_budgets=native,
                        threshold=cfg.medication_threshold)
                    del amask, alogits, acontext

                    for rep in range(args.random_repeats):
                        rmask = baseline._random_masks(valid,budgets,generators[cid][rep])
                        rlogits,rcontext = core.shared_forward(factual,ref,rmask,checkpoint_blocks=False)
                        case_acc[cid]['random'][rep].add(prob=rlogits.sigmoid(),context=rcontext,
                            factual_prob=ref['prob'],factual_context=ref['context'],y=batch['y'],
                            valid=valid,mask=rmask,allocated=budgets,reference_budgets=native,
                            threshold=cfg.medication_threshold)
                        del rmask,rlogits,rcontext

                if batch_idx == 1 or batch_idx % args.log_every == 0:
                    print(f'[RATIO SWEEP PROGRESS] seed={args.seed} split={split_name} batch={batch_idx}/{len(loaders[split_name])} cases={len(cases)} random_repeats={args.random_repeats}',flush=True)

        y = np.concatenate(all_y,axis=0).astype(np.float32)
        fact = np.concatenate(all_fact,axis=0).astype(np.float64)
        pid = np.concatenate(all_pid,axis=0).astype(np.int64)
        n_visits = int(len(y))
        split_results = {}
        for mode,label,a,b,cid in cases:
            diag = cap_diagnostics[cid]
            if diag['total_visits'] != n_visits:
                raise AssertionError('Budget diagnostic visit count mismatch')
            diag['actual_aggregate_K1_to_K2'] = (
                float(diag['edge_l1'])/max(1,int(diag['edge_l2']))
            )
            attention_result = case_acc[cid]['attention'].finish(y=y,factual_prob=fact,pid=pid,
                            threshold=cfg.medication_threshold,n_visits=n_visits)
            random_rows = [acc.finish(y=y,factual_prob=fact,pid=pid,
                                threshold=cfg.medication_threshold,n_visits=n_visits)
                           for acc in case_acc[cid]['random']]
            for rep,row in enumerate(random_rows):
                row['random_seed'] = args.seed+1009*(rep+1)+(0 if split_name=='val' else 500000)
            split_results[cid] = {
                'ratio_label':label,
                'ratio_weights':[a,b],
                'allocation_mode':mode,
                'attention': attention_result,
                'random_repeats':random_rows,
                'random_summary':baseline._aggregate_random(random_rows),
                'budget_diagnostics':diag,
            }
            print(f'[RATIO RESULT] seed={args.seed} split={split_name} {cid} '
                  f'Attention_JA={attention_result["patient_ja"]:.6f} '
                  f'Random_JA={split_results[cid]["random_summary"]["patient_ja"]["mean"]:.6f} '
                  f'Keep_L1={attention_result["mean_keep_by_layer"][0]:.6f} '
                  f'Keep_L2={attention_result["mean_keep_by_layer"][1]:.6f} '
                  f'clamped_visits={diag["clamped_visits"]} '
                  f'exact={int(attention_result["budget_match_exact"])}',flush=True)
        output['splits'][split_name] = split_results

    out = Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    _write_json(out/'ratio_comparison_metrics.json',output)
    write_ratio_csv(out/'ratio_comparison_metrics.csv', output)
    print(f'[RATIO SWEEP COMPLETE] seed={args.seed} json={out/"ratio_comparison_metrics.json"} csv={out/"ratio_comparison_metrics.csv"}',flush=True)
    return output


def write_ratio_csv(path, output):
    rows=[]
    for split,cases in output['splits'].items():
        for cid,data in cases.items():
            diag=data['budget_diagnostics']
            indexed = [('Attention', None, data['attention'])] + [
                ('Random', idx, r) for idx, r in enumerate(data['random_repeats'], 1)
            ]
            for method,rep,values in indexed:
                row={'split':split,'seed':output['metadata']['seed'],'case_id':cid,
                     'ratio_label':data['ratio_label'],'allocation_mode':data['allocation_mode'],
                     'method':method,'replicate':rep,
                     'capacity_clamped_visits':diag['clamped_visits'],
                     'actual_edge_count_ratio':diag['actual_aggregate_K1_to_K2'],
                     'keep_l1':values['mean_keep_by_layer'][0],
                     'keep_l2':values['mean_keep_by_layer'][1],
                     'edge_l1':values['selected_edges_total_by_layer'][0],
                     'edge_l2':values['selected_edges_total_by_layer'][1]}
                for key in ('patient_ja','visit_ja','visit_f1','micro_f1','micro_auprc',
                            'macro_drug_auprc','mean_keep_rate','correct_retention',
                            'wrong_to_correct_rate','FP_to_TN_rate','TP_to_FN_rate',
                            'mean_correct_embedding_cosine','mean_correct_probability_drift',
                            'budget_match_exact','total_budget_match_exact'):
                    row[key] = values.get(key)
                rows.append(row)
    if rows:
        with Path(path).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def selftest():
    # Real selector implementations, not stubbed probability or edge operations.
    native = torch.tensor([[4,4],[1,3],[0,0],[9,10],[1,1],[12,0],[0,12]],dtype=torch.long)
    edge_capacity = torch.tensor([10,10,0,10,10,12,12],dtype=torch.long)
    for mode in ('fixed','relative'):
        for label,a,b in parse_ratio_spec(DEFAULT_RATIOS):
            budgets,clamped = budget_for_ratio(native,edge_capacity,a,b,mode=mode)
            assert torch.equal(budgets.sum(-1),native.sum(-1))
            assert (budgets>=0).all() and (budgets<=edge_capacity[:,None]).all()
            assert budgets.shape == native.shape and clamped.shape == (len(native),)
            if mode=='relative' and label=='1:1':
                assert torch.equal(budgets,native)
    # 1:1 means precisely balanced integer counts when feasible.
    b,_=budget_for_ratio(torch.tensor([[4,2]]),torch.tensor([10]),1.,1.)
    assert b.tolist()==[[3,3]]
    # Constrained allocation has the exact total, but the requested ratio may be clipped.
    b,clamped=budget_for_ratio(torch.tensor([[9,10]]),torch.tensor([10]),1.,2.)
    assert b.tolist()==[[9,10]] and bool(clamped[0])
    # Verify exact directed edge masks with self-loops preserved.
    n=5
    valid = ~torch.eye(n,dtype=torch.bool)[None,:,:]
    native=torch.tensor([[9,8]])
    counts = valid.sum((-1,-2)).long()
    b,_=budget_for_ratio(native,counts,1,1.5)
    random_mask=baseline._random_masks(valid,b,torch.Generator(device='cpu').manual_seed(5))
    attention_mask=baseline._topk_masks(torch.randn(1,2,n,n),valid,b)
    for mask in (random_mask,attention_mask):
        observed = ((mask>.5)&valid[:,None]).sum((-1,-2))
        assert torch.equal(observed,b)
        assert (torch.diagonal(mask,dim1=-2,dim2=-1)==1).all()
    print('[MCEG RATIO SELFTEST PASS] fixed_relative_budget_conservation=True capacity_clamp=True topk_random_exact=True diagonal_open=True',flush=True)


def cli():
    parser=argparse.ArgumentParser(description='Layer-wise budget ratio controls for MCEG')
    parser.add_argument('--mode',choices=('selftest','evaluate'),default='selftest')
    parser.add_argument('--dataset',choices=project_config.DATASETS,default='mimic3')
    parser.add_argument('--root',type=str,default='')
    parser.add_argument('--factual_checkpoint',type=str,default='')
    parser.add_argument('--reference_checkpoint',type=str,default='')
    parser.add_argument('--out_dir',type=str,default='')
    parser.add_argument('--seed',type=int,default=1203)
    parser.add_argument('--device',type=int,default=0)
    parser.add_argument('--batch_size',type=int,default=64)
    parser.add_argument('--num_workers',type=int,default=0)
    parser.add_argument('--gate_rank',type=int,default=32)
    parser.add_argument('--gate_bias',type=float,default=2.5)
    parser.add_argument('--hard_concrete_temperature',type=float,default=.33)
    parser.add_argument('--medication_threshold',type=float,default=.35)
    parser.add_argument('--random_repeats',type=int,default=10)
    parser.add_argument('--ratios',type=str,default=DEFAULT_RATIOS)
    parser.add_argument('--allocation_mode',choices=('fixed','relative','both'),default='fixed')
    parser.add_argument('--log_every',type=int,default=10)
    args=parser.parse_args()
    if args.mode=='selftest':
        selftest()
    else:
        args.root = str(Path(args.root or project_config.dataset_root(args.dataset)).expanduser().resolve())
        args.factual_checkpoint = str(Path(args.factual_checkpoint or
            project_config.factual_output(args.dataset, args.seed) / "best_stage1.pt").expanduser().resolve())
        args.reference_checkpoint = str(Path(args.reference_checkpoint or
            project_config.counterfactual_output(args.dataset, args.seed) / "best_sparse.pt").expanduser().resolve())
        args.out_dir = str(Path(args.out_dir or (PROJECT_ROOT / "outputs" / args.dataset /
            f"layer_ratios_s{args.seed}")).expanduser().resolve())
        evaluate(args)


if __name__=='__main__':
    cli()
