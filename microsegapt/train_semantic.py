"""Train the semantic companion (fixA recipe) on complete frozen features and spatial tiles.

Class-balanced sampling (a named category, or 'none', is drawn uniformly, then a family holding it, a record and
a tile), AdamW 3e-4 with cosine decay to 1e-5, and selection by the pooled validation macro F1 of the category
map composed with the frozen binary phase head at its checkpoint threshold (semantic.compose)."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from .bundle import load_bundle, neighbours
from .cache import build_serialized_frozen_feature_cache
from . import spectrum
from .data import digest
from .model import raw_tokens
from .runtime import load_record
from .semantic import CONTEXT, compose, panoptic_loss

TARGETS = ('phase_instance', 'valid_phase', 'phase_subtype', 'valid_subtype')
TARGET_FILES = {key: key for key in TARGETS}

class Specimen:
    def __init__(self, row, model, cache_root, device):
        self.row, self.device = row, device
        self.data = load_record(row)
        self.target = {key: np.load(Path(row['directory'])/(TARGET_FILES[key]+'.npy'), mmap_mode='r', allow_pickle=False) for key in TARGETS}
        n = len(self.data['coords'])
        if any(len(value) != n for value in self.target.values()):
            raise ValueError('Semantic targets must preserve original ion alignment')
        if not np.array_equal(self.target['phase_instance'] > 0, np.asarray(self.data['phase'], bool)):
            raise ValueError('Region labels and phase membership disagree')
        self.range_free = getattr(model.config, 'input_frontend', 'range_file') != 'range_file'
        if self.range_free:
            # The record the network sees at inference: an instrument-resolution spectrum, no
            # identities, background events removed. Labels follow the identified ions.
            seen = dict(coords=np.asarray(self.data['coords']), mc=spectrum.resample(self.data, row['key'])['mc'])
            self.data, keep = spectrum.inference_record(seen)
            if keep is not None:
                self.target = {key: np.asarray(value)[keep] for key, value in self.target.items()}
                n = int(keep.sum())
        folder = cache_root / row['key']
        if folder.exists():
            raise FileExistsError('Use a fresh semantic cache directory')
        self.features, self.cache_manifest = build_serialized_frozen_feature_cache(model.backbone, self.data, folder, device=device)
        self.xyz = np.asarray(self.data['coords'], np.float32)
        self.tree = cKDTree(self.xyz)
        grid = np.floor((self.xyz - self.xyz.min(0)) / 24.0).astype(np.int64)
        _, inverse = np.unique(grid, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind='stable')
        cuts = np.r_[0, np.flatnonzero(np.diff(inverse[order]))+1, n]
        self.tiles = [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        self.tiles = [rows for rows in self.tiles if np.asarray(self.target['valid_phase'][rows], bool).any()]
        if not self.tiles:
            raise ValueError('No supported semantic training tiles')

    def batch(self, index, model):
        core_rows = np.sort(self.tiles[index])
        lo, hi = self.xyz[core_rows].min(0)-16.0, self.xyz[core_rows].max(0)+16.0
        center = (lo+hi)/2
        candidate = np.asarray(self.tree.query_ball_point(center, np.linalg.norm(hi-lo)/2), np.int64)
        rows = np.sort(candidate[np.all((self.xyz[candidate]>=lo)&(self.xyz[candidate]<=hi), axis=1)])
        coords = torch.as_tensor(self.xyz[rows].copy(), device=self.device)
        adjacent = torch.as_tensor(neighbours(self.xyz[rows]), device=self.device)
        core = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        core[torch.as_tensor(np.searchsorted(rows, core_rows), device=self.device)] = True
        tokens = spectrum.tokens(self.data, rows) if self.range_free else raw_tokens(self.data['element_ids'][rows], self.data['names'], self.data['mc'][rows])
        tokens = torch.as_tensor(tokens, device=self.device)
        features = torch.as_tensor(np.asarray(self.features[rows]).copy(), device=self.device)
        output = model.branch(features, tokens, coords, adjacent)
        with torch.no_grad():
            output['phase'] = model.backbone.phase(features[:, model.config.width:]).squeeze(-1)
        target = {key: torch.as_tensor(np.asarray(value[rows]).copy(), device=self.device) for key, value in self.target.items()}
        return output, dict(coords=coords, tokens=tokens, panoptic_neighbors=adjacent), target, core

    def classes(self):
        t = self.target
        named = (np.asarray(t['phase_instance']) > 0) & np.asarray(t['valid_subtype'], bool) & np.asarray(t['valid_phase'], bool)
        return sorted(set(np.asarray(t['phase_subtype'])[named].astype(int).tolist())) or ['none']


def category_truth(target, core):
    """-1 unsupported, 0 matrix, 1 + k named category k."""
    valid = target['valid_phase'].bool() & core
    inside = target['phase_instance'].long() > 0
    label = torch.full_like(target['phase_instance'].long(), -1)
    label[valid & ~inside] = 0
    named = valid & inside & target['valid_subtype'].bool()
    label[named] = target['phase_subtype'].long()[named] + 1
    return label

@torch.inference_mode()
def validation(model, specimens, threshold, classes):
    """Equal-family mean loss and pooled macro F1 of the composed category map over all supported tiles."""
    model.eval()
    families = defaultdict(list)
    confusion = np.zeros((classes, classes), np.int64)
    for source in specimens:
        for index in range(len(source.tiles)):
            output, batch, target, core = source.batch(index, model)
            loss, _ = panoptic_loss(model, output, batch, target, core)
            families[source.row['family']].append(float(loss))
            label = category_truth(target, core)
            take = label >= 0
            if take.any():
                pred = compose(output['phase'].sigmoid(), output['subtype_logit'], threshold)[take]
                confusion += np.bincount((label[take] * classes + pred).cpu().numpy(),
                                         minlength=classes ** 2).reshape(classes, classes)
    support = confusion.sum(1) > 0
    f1 = 2 * np.diag(confusion) / np.maximum(confusion.sum(1) + confusion.sum(0), 1)
    return float(np.mean([np.mean(values) for values in families.values()])), float(f1[support].mean())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--minimum-learning-rate', type=float, default=1e-5)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--initialize-pinned', action='store_true', help='Fine-tune the pinned companion; otherwise fit a fresh companion')
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError('Use a fresh output directory')
    if (args.raw_root/'.complete').read_text().strip() != digest(args.raw_root/'manifest.json'):
        raise ValueError('Bank manifest checksum mismatch')
    rows = json.loads((args.raw_root/'manifest.json').read_text())['records']
    rows = [{**row, 'directory': str((args.raw_root/row['directory']).resolve())} for row in rows]
    if not any(r['split']=='train' for r in rows) or not any(r['split']=='validation' for r in rows):
        raise ValueError('Separate fitting and validation specimens are required')
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    model, config = load_bundle(device=args.device)
    if not args.initialize_pinned:
        from .semantic import PanopticBranch
        torch.manual_seed(args.seed)
        model.branch = PanopticBranch(model.config.width, classes=len(config['classes'])-1, context=CONTEXT).to(args.device)
    args.output.mkdir(parents=True)
    cache = args.output/'cache'
    train = [Specimen(row, model, cache, args.device) for row in rows if row['split']=='train']
    validation_records = [Specimen(row, model, cache, args.device) for row in rows if row['split']=='validation']
    optimizer = torch.optim.AdamW(model.branch.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    buckets = defaultdict(lambda: defaultdict(list))
    for source in train:
        for c in source.classes(): buckets[c][source.row['family']].append(source)
    bucket_names = sorted(buckets, key=str)
    threshold = float(config['thresholds']['phase'])
    total = args.epochs * args.steps
    best = -float('inf')
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for step in range(args.steps):
            t = (epoch * args.steps + step) / max(total - 1, 1)
            for group in optimizer.param_groups:
                group['lr'] = args.minimum_learning_rate + 0.5 * (args.learning_rate - args.minimum_learning_rate) * (1 + math.cos(math.pi * t))
            families = buckets[bucket_names[int(rng.integers(len(bucket_names)))]]
            pool = families[sorted(families)[int(rng.integers(len(families)))]]
            source = pool[int(rng.integers(len(pool)))]
            output, batch, target, core = source.batch(int(rng.integers(len(source.tiles))), model)
            loss, _ = panoptic_loss(model, output, batch, target, core)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite semantic loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.branch.parameters(), 1.0)
            if not torch.isfinite(norm): raise FloatingPointError('Nonfinite semantic gradients')
            optimizer.step()
            losses.append(float(loss.detach()))
        loss, score = validation(model, validation_records, threshold, len(config['classes']))
        history.append(dict(epoch=epoch, fitting_loss=float(np.mean(losses)), validation_loss=loss, validation_macro_f1=score))
        if score > best:
            best = score
            torch.save(dict(branch_state=model.branch.state_dict(), branch_config=dict(variant='semantic', context=CONTEXT),
                            base_sha=config['binary_sha256'], ontology=config['classes'][1:], seed=args.seed, stage='semantic',
                            epoch=epoch, validation_loss=loss, validation_macro_f1=score, automatic_promotion=False,
                            protocol=dict(feature_context='complete specimen cached frozen features',
                                          input_frontend=getattr(model.config, 'input_frontend', 'range_file'),
                                          sampling='class-balanced', phase_threshold=threshold,
                                          selection='maximum pooled validation macro F1 of the composed category map',
                                          training_bank_sha256=digest(args.raw_root/'manifest.json'))), args.output/'semantic_best.pt')
        (args.output/'history.json').write_text(json.dumps(history, indent=2)+'\n')
        print(history[-1], flush=True)


if __name__ == "__main__":
    main()
