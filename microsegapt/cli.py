"""Predict all paper outputs and evaluate supported simulator labels."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from .bundle import ROOT, load_bundle
from .data import digest, load_input
from .runtime import HEADS, stream_predict
from .semantic import CATEGORY_RULE, UNCLASSIFIED, compose, finalize_categories
from . import spectrum
from .training import metrics

def predict(input_path, output, device='cuda', semantic=True, config=ROOT/'configs/model.json',
            workers=8, core_nm=24.0, halo_nm=16.0, maximum_context=3000000,
            checkpoint=None, semantic_checkpoint=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Use a fresh output directory')
    data = load_input(input_path)
    model, specification = load_bundle(config, device, semantic, checkpoint, semantic_checkpoint)
    frontend = getattr(model.config, 'input_frontend', 'range_file')
    if frontend == 'range_file':
        if 'names' not in data: raise ValueError('This checkpoint needs element_ids and element_names')
        seen, keep = data, None
    else:
        # The network record holds coordinates and mass-to-charge only; identities never reach it.
        started = time.perf_counter()
        seen = spectrum.prepare(dict(coords=data['coords'], mc=data['mc']))
        keep = ~spectrum.background(seen)
        identification = time.perf_counter() - started
    output.mkdir(parents=True)
    n = len(data['coords'])
    arrays = {h: np.lib.format.open_memmap(output/(h+'.npy'), mode='w+', dtype=np.float32, shape=(n,)) for h in HEADS}
    for value in arrays.values(): value[:] = np.nan
    extra = {}
    if semantic:
        extra['semantic_probabilities'] = np.lib.format.open_memmap(output/'semantic_probabilities.npy', mode='w+', dtype=np.float32, shape=(n, len(specification['classes'])))
        extra['semantic_ids'] = np.lib.format.open_memmap(output/'semantic_ids.npy', mode='w+', dtype=np.int16, shape=(n,))
        extra['semantic_probabilities'][:] = np.nan
        extra['semantic_ids'][:] = -1
    threshold = float(specification['thresholds']['phase'])
    def callback(rows, core, positions, prediction):
        if semantic:
            # The companion names the ions of the binary phase output (phase probability at its threshold).
            p = prediction['phase'][positions].reshape(-1).sigmoid()
            logit = prediction['subtype_logit'][positions]
            probabilities = torch.cat(((1-p)[:, None], p[:, None]*logit.softmax(-1)), -1).cpu().numpy()
            extra['semantic_probabilities'][core] = probabilities
            extra['semantic_ids'][core] = compose(p, logit, threshold).cpu().numpy()
    torch.set_num_threads(workers)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    timing = stream_predict(model, seen, arrays, torch.device(device), core_nm=core_nm,
                            halo_nm=halo_nm, maximum_context=maximum_context, workers=workers,
                            reuse_spatial=True, prediction_callback=callback)
    if semantic and keep is not None and not keep.all():
        # A background event takes the companion values of its nearest identified ion.
        nearest = np.flatnonzero(keep)[cKDTree(data['coords'][keep]).query(data['coords'][~keep], workers=workers)[1]]
        for value in extra.values(): value[~keep] = value[nearest]
    if keep is not None:
        timing.update(identification_seconds=identification, total_seconds=timing['total_seconds'] + identification)
        timing['atoms_per_second'] = n / timing['total_seconds']
    if semantic:
        started = time.perf_counter()
        ids = extra['semantic_ids']
        finalize_categories(data['coords'], ids, extra['semantic_probabilities'], workers=workers)
        if not np.array_equal(ids > 0, arrays['phase'] >= threshold):
            raise ValueError('Semantic foreground differs from phase membership')
        timing['category_filter_seconds'] = time.perf_counter() - started
        timing['total_seconds'] += timing['category_filter_seconds']
        timing['atoms_per_second'] = n / timing['total_seconds']
    for value in (*arrays.values(), *extra.values()):
        if not np.isfinite(value).all():
            raise ValueError('Missing/nonfinite predictions')
        value.flush()
    report = dict(completed=True, model='MicroSegAPT', input_sha256=digest(input_path),
                  binary_sha256=specification['binary_sha256'],
                  semantic_sha256=specification['semantic_sha256'] if semantic else None,
                  thresholds=specification['thresholds'], classes=specification['classes'],
                  semantic_ids_rule=specification['semantic_companion']['composition'] if semantic else None,
                  semantic_id_names=specification['classes'] + ['unclassified_precipitate'] if semantic else None,
                  semantic_counts=np.bincount(ids, minlength=UNCLASSIFIED+1).tolist() if semantic else None,
                  category_rule=CATEGORY_RULE if semantic else None,
                  input_frontend=frontend, element_identities_supplied_to_model=frontend == 'range_file',
                  timing=timing, threshold_fitting=False, ions=n, instance_ids_enabled=False,
                  gaussian_enabled=False, metrics={}, label_support={})
    for head in HEADS:
        available = head in data
        valid = np.asarray(data.get('valid_'+head, np.ones(n) if available else np.zeros(n)), bool)
        report['label_support'][head] = int(valid.sum())
        if not available or not valid.any(): continue
        report['metrics'][head] = dict(full=metrics(data[head][valid].astype(bool), arrays[head][valid], specification['thresholds'][head]), species={})
        for i, name in enumerate(data.get('names', ())):
            take = valid & (data['element_ids'] == i)
            if take.any(): report['metrics'][head]['species'][name] = metrics(data[head][take].astype(bool), arrays[head][take], specification['thresholds'][head])
        if 'benchmark_indices' in data:
            take = np.asarray(data['benchmark_indices'], np.int64)
            if take.min() < 0 or take.max() >= n: raise ValueError('Invalid benchmark row indices')
            take = take[valid[take]]
            report['metrics'][head]['frozen_subset'] = metrics(data[head][take].astype(bool), arrays[head][take], specification['thresholds'][head])
    (output/'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('predict', 'evaluate'))
    parser.add_argument('--input', type=Path, default=ROOT/'data/nimonic_two_phase_simulation_3.npz')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/model.json')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--binary-only', action='store_true')
    parser.add_argument('--checkpoint', type=Path, help='Evaluate a separately trained binary checkpoint using its saved validation thresholds')
    parser.add_argument('--semantic-checkpoint', type=Path, help='Evaluate a companion trained for the selected binary checkpoint')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--maximum-context', type=int, default=3000000,
                        help='Most ions in one network context (core plus halo); lower it if GPU memory is short')
    parser.add_argument('--core-nm', type=float, default=24.0, help='Edge of the cubic tiles whose ions are written')
    parser.add_argument('--halo-nm', type=float, default=16.0,
                        help='Context added around each tile; 16 nm is the published setting and the minimum the companion needs')
    args = parser.parse_args()
    if args.command == 'evaluate':
        provenance = ROOT/'data/provenance.json'
        if args.input.resolve() == (ROOT/'data/nimonic_two_phase_simulation_3.npz').resolve():
            expected = json.loads(provenance.read_text())
            if digest(args.input) != expected['sha256']: raise ValueError('Bundled example checksum mismatch')
    report = predict(args.input, args.output, args.device, not args.binary_only, args.config,
                     args.workers, core_nm=args.core_nm, halo_nm=args.halo_nm,
                     maximum_context=args.maximum_context,
                     checkpoint=args.checkpoint, semantic_checkpoint=args.semantic_checkpoint)
    print(json.dumps(dict(completed=report['completed'], metrics=report['metrics'], timing=report['timing']), indent=2))


if __name__ == '__main__':
    main()
