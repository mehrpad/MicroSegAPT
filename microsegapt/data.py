"""Aligned raw-ion input and bank assembly from existing labelled specimens.

This module does not simulate evaporation, reconstruction or microstructure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HEADS = ('phase', 'ordering', 'cluster', 'boundary')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def load_input(path, identities=False):
    """Aligned arrays of one specimen. The model reads coords and mc only; element_ids and
    element_names are optional species labels (required for bank assembly: identities=True)."""
    with np.load(path, allow_pickle=False) as source:
        if any(not key or '/' in key or chr(92) in key or ':' in key or key in ('.', '..')
               for key in source.files):
            raise ValueError('Expected simple array names')
        data = {key: source[key].copy() for key in source.files}
    labelled = 'element_ids' in data or 'element_names' in data or identities
    required = ('coords', 'mc') + (('element_ids', 'element_names') if labelled else ())
    if any(key not in data for key in required):
        raise ValueError(f'Expected aligned arrays: {required}')
    n = len(data['coords'])
    if data['coords'].shape != (n, 3) or n < 2:
        raise ValueError('Coordinates must be N by 3 in nm, with at least two ions')
    for key in required[:3]:
        if len(data[key]) != n or not np.isfinite(data[key]).all():
            raise ValueError(f'Nonfinite or unaligned input: {key}')
    if labelled and data['element_ids'].dtype.kind not in 'iu':
        raise ValueError('Element IDs must be integers')
    if labelled and (data['element_ids'].min() < 0 or data['element_ids'].max() >= len(data['element_names'])):
        raise ValueError('Element ID outside element_names')
    for key, value in data.items():
        if key not in ('element_names', 'benchmark_indices') and value.ndim > 0 and len(value) != n:
            raise ValueError(f'Unaligned array: {key}')
    data['coords'] = data['coords'].astype(np.float32, copy=False)
    data['mc'] = data['mc'].astype(np.float32, copy=False)
    if labelled:
        data['names'] = [str(x) for x in data['element_names']]
    return data

def prepare_bank(manifest_path, output):
    manifest_path, output = Path(manifest_path).resolve(), Path(output)
    if output.exists():
        raise FileExistsError('Use a new bank directory')
    manifest = json.loads(manifest_path.read_text())
    records, source_splits = [], {}
    for row in manifest['records']:
        if row['split'] not in ('train', 'validation', 'test'):
            raise ValueError('Declare train, validation or test for every source')
        source = (manifest_path.parent / row['path']).resolve()
        sha = digest(source)
        if sha in source_splits and source_splits[sha] != row['split']:
            raise ValueError('The same source occurs in different splits')
        source_splits[sha] = row['split']
        data = load_input(source, identities=True)
        if not row.get('annotation_provenance'):
            raise ValueError('Every source needs annotation_provenance')
        if row['native_domain'] not in ('synthetic', 'atomnet', 'hiperclust'):
            raise ValueError('native_domain must declare the training domain')
        for head in HEADS:
            if head in data and 'valid_' + head not in data:
                raise ValueError(f'Explicit validity required for {head} training labels')
            if 'valid_' + head in data and head not in data:
                raise ValueError(f'Validity supplied without {head} labels')
            data.setdefault(head, np.zeros(len(data['coords']), np.uint8))
            data.setdefault('valid_' + head, np.zeros(len(data['coords']), np.uint8))
            if not np.isin(data[head], (0, 1)).all() or not np.isin(data['valid_' + head], (0, 1)).all():
                raise ValueError('Binary targets and validity arrays must contain 0 or 1')
        data.setdefault('cluster_instance', np.zeros(len(data['coords']), np.int32))
        key = row['key']
        if Path(key).name != key or key in ('.', '..') or any(r['key'] == key for r in records):
            raise ValueError('Record keys must be unique simple directory names')
        folder = output / key
        folder.mkdir(parents=True)
        for name, value in data.items():
            if name not in ('names', 'benchmark_indices'):
                np.save(folder / (name + '.npy'), value, allow_pickle=False)
        records.append(dict(key=key, split=row['split'], family=row['family'],
                            native_domain=row['native_domain'], directory=key,
                            source_sha256=sha, annotation_provenance=row['annotation_provenance'],
                            ions=len(data['coords'])))
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'manifest.json'
    target.write_text(json.dumps(dict(records=records, input='raw ions; no feature bank'), indent=2) + '\n')
    (output / '.complete').write_text(digest(target) + '\n')
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(f'Prepared {len(prepare_bank(args.manifest, args.output))} existing labelled specimens')


if __name__ == "__main__":
    main()
