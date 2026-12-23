"""Four-head training with fixed domain sampling, cluster replay and mixed-input range-free training."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
try:
    import resource
except ImportError:
    resource = None
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from microsegapt.model import RawPointVoxelConfig, RawPointVoxelModel
from microsegapt.runtime import HEADS, load_record, training_crop, make_batch, global_summary
from microsegapt.selection import balanced_score

def report(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')

def loss_function(output, batch, targets, core):
    (losses, terms) = ([], {})
    for head in HEADS:
        valid = targets['valid_' + head].bool() & core
        if not valid.any():
            continue
        (logits, truth) = (output[head][valid].float(), targets[head][valid].float())
        positive = truth.sum()
        pos_weight = ((len(truth) - positive) / positive.clamp_min(1)).clamp(1, 8)
        element = F.binary_cross_entropy_with_logits(logits, truth, reduction='none', pos_weight=pos_weight)
        if head == 'phase':
            ids = targets['element_ids'][valid]
            (_, mapping, count) = torch.unique(ids, return_inverse=True, return_counts=True)
            weights = (len(ids) / (len(count) * count[mapping].float())).clamp(max=10)
            element = element * weights / weights.mean()
            if 'phase_type' in targets:
                types = targets['phase_type'][valid]
                positive_types = (truth > 0) & (types > 0)
                if positive_types.any():
                    (_, type_map, counts) = torch.unique(types[positive_types], return_inverse=True, return_counts=True)
                    balance = torch.ones_like(truth)
                    balance[positive_types] = (positive_types.sum() / (len(counts) * counts[type_map].float())).clamp(max=10)
                    balance[positive_types] /= balance[positive_types].mean()
                    element = element * balance
        loss = element.mean()
        if positive > 0:
            probability = logits.sigmoid()
            loss = loss + 0.25 * (1 - (2 * (probability * truth).sum() + 1) / (probability.sum() + truth.sum() + 1))
        losses.append(loss * (0.25 if head == 'boundary' else 1))
        terms[head] = float(loss.detach())
    neighbor = batch['neighbors'][:, :4]
    phase_valid = targets['valid_phase'].bool()
    same_phase = phase_valid[:, None] & phase_valid[neighbor] & core[:, None]
    same_phase &= targets['phase'][:, None] == targets['phase'][neighbor]
    if same_phase.any():
        p = output['phase'].float().sigmoid()
        losses.append(0.05 * (p[:, None] - p[neighbor]).square()[same_phase].mean())
    valid = targets['valid_cluster'].bool()
    instance = targets['cluster_instance']
    edges = valid[:, None] & valid[neighbor] & core[:, None]
    edges &= (instance[:, None] > 0) | (instance[neighbor] > 0)
    if edges.any():
        embedding = F.normalize(output['cluster_embedding'].float(), dim=-1)
        affinity = 4 * (embedding[:, None] * embedding[neighbor]).sum(-1)
        truth = ((instance[:, None] == instance[neighbor]) & (instance[:, None] > 0)).float()
        losses.append(0.05 * F.binary_cross_entropy_with_logits(affinity[edges], truth[edges]))
    if not losses:
        raise ValueError('Crop contains no valid supervised targets')
    return (torch.stack(losses).sum(), terms)

def metrics(y, p, threshold):
    predicted = p >= threshold
    return {'ions': len(y), 'positive_fraction': float(y.mean()), 'f1': float(f1_score(y, predicted, zero_division=0)), 'average_precision': float(average_precision_score(y, p)) if y.any() else None, 'roc_auc': float(roc_auc_score(y, p)) if y.any() and (not y.all()) else None, 'recall': float((predicted & y).sum() / max(y.sum(), 1)), 'matrix_fpr': float((predicted & ~y).sum() / max((~y).sum(), 1)), 'threshold': float(threshold)}

def selected_evaluation_records(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row['family']].append(row)
    selected = []
    for (family, rows) in sorted(grouped.items()):
        selected.extend(rows if family in ('atomnet', 'hiperclust') else rows[:2])
    return selected

def selection_score(evaluation, mode):
    if mode == 'balanced':
        from microsegapt.selection import balanced_score
        return balanced_score(evaluation)
    if mode == 'macro':
        return evaluation['selection_score']
    values = [v['average_precision'] for v in evaluation['domains'].values() if v['average_precision'] is not None]
    return len(values) / sum((1 / max(v, 1e-08) for v in values))

def retention_failures(evaluation, baseline, tolerance=0.01):
    return [f'{domain}/{metric}' for (domain, original) in baseline['domains'].items() for metric in ('average_precision', 'f1') if original.get(metric) is not None and evaluation['domains'][domain][metric] < original[metric] - tolerance]

@torch.inference_mode()
def evaluate(model, records, device, maximum, workers, seed, thresholds=None, loader=None):
    model.eval()
    loader = loader or load_record
    grouped = defaultdict(lambda : [[], []])
    head_values = defaultdict(lambda : [[], []])
    interiors = defaultdict(lambda : [[], []])
    timing = {'load_and_crop': 0.0, 'topology_transfer': 0.0, 'network': 0.0}
    specimens = []
    for (index, row) in enumerate(records):
        t = time.perf_counter()
        data = loader(row)
        (rows, core) = training_crop(data, np.random.default_rng(seed + index), maximum)
        summary = global_summary(data)
        timing['load_and_crop'] += time.perf_counter() - t
        t = time.perf_counter()
        (batch, _) = make_batch(data, rows, model.config, device, workers, summary=summary)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timing['topology_transfer'] += time.perf_counter() - t
        t = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=False):
            output = model(batch)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timing['network'] += time.perf_counter() - t
        specimens.append({'key': row['key'], 'source_ions': len(data['coords']), 'context_ions': len(rows), 'scored_core_ions': int(core.sum()), 'cropped': len(rows) < len(data['coords'])})
        for head in HEADS:
            mask = data['valid_' + head][rows].astype(bool) & core
            if not mask.any():
                continue
            y = data[head][rows][mask].astype(bool)
            p = output[head].float().sigmoid().cpu().numpy()[mask]
            name = row['family'] + '/' + head
            grouped[name][0].append(y)
            grouped[name][1].append(p)
            head_values[head][0].append(y)
            head_values[head][1].append(p)
            if head == 'phase':
                interior = mask & data['valid_boundary'][rows].astype(bool) & ~data['boundary'][rows].astype(bool)
                for (species, symbol) in enumerate(data['names']):
                    selected = interior & (data['element_ids'][rows] == species)
                    if selected.any():
                        interiors[symbol][0].append(data['phase'][rows][selected].astype(bool))
                        interiors[symbol][1].append(output['phase'].float().sigmoid().cpu().numpy()[selected])
    if thresholds is None:
        thresholds = {}
        for (head, (ys, ps)) in head_values.items():
            (y, p) = (np.concatenate(ys), np.concatenate(ps))
            if not y.any():
                thresholds[head] = 0.5
                continue
            (precision, recall, values) = precision_recall_curve(y, p)
            f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-09)
            thresholds[head] = float(values[int(np.argmax(f1))])
    families = {name: metrics(np.concatenate(y), np.concatenate(p), thresholds[name.rsplit('/', 1)[1]]) for (name, (y, p)) in grouped.items()}
    domains = {}
    for domain in ('synthetic_phase', 'synthetic_ordering', 'synthetic_cluster', 'atomnet', 'hiperclust'):
        if domain in ('atomnet', 'hiperclust'):
            keys = [k for k in grouped if k.startswith(domain + '/')]
        else:
            head = domain.split('_', 1)[1]
            keys = [k for k in grouped if not k.startswith(('atomnet/', 'hiperclust/')) and k.endswith('/' + head)]
        if not keys:
            continue
        y = np.concatenate([np.concatenate(grouped[k][0]) for k in keys])
        p = np.concatenate([np.concatenate(grouped[k][1]) for k in keys])
        domains[domain] = metrics(y, p, thresholds[keys[0].rsplit('/', 1)[1]])
    available = [v['average_precision'] for v in domains.values() if v['average_precision'] is not None]
    return {'domains': domains, 'families': families, 'thresholds': thresholds, 'head_metrics': {h: metrics(np.concatenate(y), np.concatenate(p), thresholds[h]) for (h, (y, p)) in head_values.items()}, 'phase_interior_species': {s: metrics(np.concatenate(y), np.concatenate(p), thresholds['phase']) for (s, (y, p)) in interiors.items()}, 'selection_score': float(np.mean(available)), 'timing_seconds': timing, 'specimens': specimens, 'evaluation_scope': 'fixed spatial pilot crops; full AtomNet when smaller than crop', 'full_native_benchmark_comparison_valid': False}

def checked_backward_step(model, optimizer, loss, context):
    """Fail before updating parameters, with actionable numerical diagnostics."""
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Nonfinite loss: {context}')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=False)
    if not torch.isfinite(norm):
        bad = [name for (name, p) in model.named_parameters() if p.grad is not None and (not torch.isfinite(p.grad).all())]
        raise FloatingPointError(f'Nonfinite gradient norm: {context}; parameters={bad}')
    optimizer.step()
    return float(norm)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--steps', type=int, default=160)
    p.add_argument('--maximum-atoms', type=int, default=16384)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--learning-rate', type=float, default=0.0001)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--initialize', type=Path)
    p.add_argument('--neighbors', type=int, default=16)
    p.add_argument('--selection', choices=('balanced', 'harmonic'), default='balanced')
    p.add_argument('--no-cluster-replay', action='store_true', help='Stage 1 of the published recipe')
    p.add_argument('--select-from-initialization', action='store_true',
                   help='The initialization competes in checkpoint selection (stage 3 of the published recipe)')
    p.add_argument('--input-frontend', choices=('range_file', 'peellocal'), default='range_file',
                   help='peellocal: input channels from the mass spectrum alone (no range file)')
    p.add_argument('--true-input-fraction', type=float, default=0.,
                   help='range-free mixed-input training: fraction of training crops fed with the given identities')
    p.add_argument('--resample-synthetic-spectra', action='store_true',
                   help='range-free training: synthetic-bank records get an instrument-resolution spectrum')
    args = p.parse_args()
    if args.neighbors != 16:
        p.error('The published model uses 16 spatial neighbours')
    if args.resample_synthetic_spectra and args.input_frontend == 'range_file':
        p.error('--resample-synthetic-spectra requires a range-free --input-frontend')
    if args.true_input_fraction and args.input_frontend == 'range_file':
        p.error('--true-input-fraction requires a range-free --input-frontend')
    if not 0 <= args.true_input_fraction <= 1:
        p.error('--true-input-fraction must lie in [0, 1]')
    if args.select_from_initialization and not args.initialize:
        p.error('--select-from-initialization requires --initialize')
    if (args.output / 'configuration.json').exists():
        raise FileExistsError('Use a fresh output directory; refusing mixed-run artifacts')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.workers)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    (frontend, load) = (None, load_record)
    if args.input_frontend != 'range_file':
        # Validation and test always use the automatic identification.
        from microsegapt.spectrum import TrainingInput
        frontend = TrainingInput(load_record, args.seed, args.true_input_fraction, args.resample_synthetic_spectra)
        load = frontend.load_record
    manifest_path = args.raw_root / 'manifest.json'
    from microsegapt.data import digest
    if (args.raw_root / '.complete').read_text().strip() != digest(manifest_path):
        raise ValueError('Raw bank completion hash mismatch')
    manifest = json.loads(manifest_path.read_text())
    records = [{**r, 'directory': str((args.raw_root / r['directory']).resolve())} for r in manifest['records']]
    train = [r for r in records if r['split'] == 'train']
    val = selected_evaluation_records([r for r in records if r['split'] == 'validation'])
    test = selected_evaluation_records([r for r in records if r['split'] == 'test'])
    pools = [[r for r in train if r['native_domain'] == d] for d in ('synthetic', 'atomnet', 'hiperclust')]
    if any((not group for group in pools)):
        raise ValueError('A required native training domain is absent')
    replay = []
    if not args.no_cluster_replay:
        for row in pools[0]:
            data = load(row)
            if np.any(data['cluster'].astype(bool) & data['valid_cluster'].astype(bool)):
                replay.append(row)
        if not replay:
            raise ValueError('Replay needs positive clusters')
    model = RawPointVoxelModel(RawPointVoxelConfig(regional_geometry=True, coarse_attention=False, neighbors=args.neighbors, backbone='serialized_transformer', phase_refinement=False, sparse_regional=False, attention_patch_size=64, attention_geometry='none', input_frontend=args.input_frontend)).to(device)
    if args.initialize:
        saved = torch.load(args.initialize, map_location=device, weights_only=True)
        if saved.get('kind') != 'phaseapt_v114_raw_point_voxel':
            raise ValueError('Incompatible initialization checkpoint')
        (missing, unexpected) = model.load_state_dict(saved['state_dict'], strict=False)
        allowed_geometry = set()
        if unexpected or any((not key.startswith(('geometry_to_region.', 'coarse_attn.', 'phase_refiner.')) and key not in allowed_geometry for key in missing)):
            raise ValueError(f'Unexpected initialization mismatch: {missing}, {unexpected}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate * 0.1)
    (best, best_epoch) = (-1.0, -1)
    started = time.perf_counter()
    config = {'args': {k: str(v) if isinstance(v, Path) else v for (k, v) in vars(args).items()}, 'model': model.config.to_dict(), 'parameters': sum((p.numel() for p in model.parameters())), 'raw_bank_sha256': digest(manifest_path), 'train_sources': len(train), 'validation_sources': len(val), 'test_sources': len(test), 'teacher': None, 'initialization': str(args.initialize) if args.initialize else 'new jointly supervised raw-input baseline', 'initialization_sha256': digest(args.initialize) if args.initialize else None, 'feature_bank_required': False, 'single_shared_forward': True, 'training_precision': 'float32', 'validation_precision': 'float32'}
    report(args.output / 'configuration.json', config)
    print(json.dumps(config), flush=True)
    initial = None
    if args.initialize and (not args.smoke):
        initial = evaluate(model, val, device, args.maximum_atoms, args.workers, 11400, loader=load)
        best = selection_score(initial, args.selection) if args.select_from_initialization else -float('inf')
        report(args.output / 'initial_validation.json', initial)
        torch.save({'kind': 'phaseapt_v114_raw_point_voxel', 'model_config': model.config.to_dict(), 'state_dict': model.state_dict(), 'thresholds': initial['thresholds'], 'epoch': -1, 'validation': initial, 'configuration': config}, args.output / ('model_best.pt' if args.select_from_initialization else 'model_initial.pt'))
        print(f'Initial validation selection score={best:.6f}', flush=True)
    for epoch in range(1 if args.smoke else args.epochs):
        model.train()
        (losses, phase_time) = ([], defaultdict(float))
        crop_audit = defaultdict(int)
        for step in range(4 if args.smoke else args.steps):
            domain = step % 4
            pool = pools[0 if domain < 2 else domain - 1]
            if domain == 1 and replay:
                pool = replay
            row = pool[int(rng.integers(len(pool)))]
            t = time.perf_counter()
            data = load(row)
            if frontend:
                data = frontend.training_record(data)
            (rows, core) = training_crop(data, rng, args.maximum_atoms)
            (rotation, _) = np.linalg.qr(rng.normal(size=(3, 3)))
            summary = global_summary(data)
            (batch, _) = make_batch(data, rows, model.config, device, args.workers, rotation=rotation.astype(np.float32), summary=summary)
            targets = {k: torch.as_tensor(np.array(data[k][rows]), device=device) for k in (*HEADS, *('valid_' + h for h in HEADS), 'element_ids', 'cluster_instance')}
            core_tensor = torch.as_tensor(core, device=device)
            phase_time['raw_load_index_transfer'] += time.perf_counter() - t
            t = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=False):
                output = model(batch)
                (loss, terms) = loss_function(output, batch, targets, core_tensor)
            norm = checked_backward_step(model, optimizer, loss, f"epoch={epoch} step={step} specimen={row['key']} terms={terms}")
            if device.type == 'cuda':
                torch.cuda.synchronize()
            phase_time['forward_backward_update'] += time.perf_counter() - t
            losses.append(float(loss.detach()))
            if step % 40 == 0 or args.smoke:
                print(f"epoch={epoch} step={step} loss={losses[-1]:.4f} domain={row['native_domain']}", flush=True)
        smoke_val = [next((r for r in val if r['native_domain'] == d)) for d in ('synthetic', 'atomnet', 'hiperclust')]
        evaluation = evaluate(model, smoke_val if args.smoke else val, device, args.maximum_atoms, args.workers, 11400, loader=load)
        score = selection_score(evaluation, args.selection)
        penalty = 0.0
        failures = []
        if score > best and (not failures):
            (best, best_epoch) = (score, epoch)
            torch.save({'kind': 'phaseapt_v114_raw_point_voxel', 'model_config': model.config.to_dict(), 'state_dict': model.state_dict(), 'thresholds': evaluation['thresholds'], 'epoch': epoch, 'validation': evaluation, 'configuration': config}, args.output / 'model_best.pt')
        row = {'epoch': epoch, 'mean_training_loss': float(np.mean(losses)), 'retention_failures': failures, 'soft_retention_penalty': penalty, 'checkpoint_selection_score': score, 'learning_rate': optimizer.param_groups[0]['lr'], 'validation': evaluation, 'training_timing_seconds': dict(phase_time), 'training_crop_audit': dict(crop_audit), 'best_epoch': best_epoch}
        with (args.output / 'history.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        report(args.output / 'progress.json', {'epoch': epoch, 'best_epoch': best_epoch, 'validation_domains': evaluation['domains']})
        print(f"epoch={epoch} mean_loss={np.mean(losses):.4f} val_macro_AP={evaluation['selection_score']:.4f} best={best_epoch}", flush=True)
        if scheduler:
            scheduler.step()
    if frontend:
        report(args.output / 'input_frontend.json', frontend.description())
    if args.smoke:
        report(args.output / 'smoke_passed.json', {'passed': True, 'finite_gradients': True, 'feature_bank_required': False})
        return
    from microsegapt.model import load_raw_model
    (model, saved) = load_raw_model(args.output / 'model_best.pt', device)
    report(args.output / 'validation_selected.json', saved['validation'])
    evaluation = evaluate(model, test, device, args.maximum_atoms, args.workers, 11499, thresholds=saved['thresholds'], loader=load)
    report(args.output / 'test_metrics.json', evaluation)
    report(args.output / 'manifest.json', {**config, 'best_epoch': best_epoch, 'elapsed_seconds': time.perf_counter() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0, 'peak_host_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None, 'checkpoint_sha256': digest(args.output / 'model_best.pt'), 'test': evaluation, 'production_promotion': False, 'initial_validation_regressions': retention_failures(saved['validation'], initial) if initial else [], 'remaining_acceptance': 'full native benchmark comparisons and real-tip speed/accuracy evaluation'})
    print('MicroSegAPT training and held-out crop evaluation completed', flush=True)


if __name__ == "__main__":
    main()
