"""Checkpoint/output compatibility of the range-free path and finite supervised updates."""
import json
from pathlib import Path
import numpy as np
import torch
from microsegapt import spectrum
from microsegapt.bundle import ROOT, load_bundle
from microsegapt.data import digest, load_input
from microsegapt.runtime import HEADS, make_batch, stream_predict
from microsegapt.semantic import compose, finalize_categories, panoptic_loss
from microsegapt.training import loss_function, checked_backward_step

def saved_reference():
    with np.load(Path(__file__).parent/'fixtures/reference_crop.npz', allow_pickle=False) as saved:
        return {k: saved[k].copy() for k in saved.files}

def fixture():
    data = load_input(ROOT/'data/nimonic_two_phase_simulation_3.npz')
    reference = saved_reference()
    rows = reference.pop('rows')
    model, config = load_bundle(device='cpu')
    # Coordinates and mass-to-charge only: the 12 input channels come from the spectrum.
    record = spectrum.prepare(dict(coords=data['coords'], mc=data['mc']))
    batch, _ = make_batch(record, rows, model.config, 'cpu')
    return model, config, batch, {k: v for k, v in reference.items() if not k.startswith(('stream_', 'semantic_'))}

def test_shipped_files_match_configuration():
    model = json.loads((ROOT/'configs/model.json').read_text())
    assert digest(ROOT/model['binary_checkpoint']) == model['binary_sha256']
    assert digest(ROOT/model['semantic_checkpoint']) == model['semantic_sha256']
    training = json.loads((ROOT/'configs/training.json').read_text())
    assert digest(ROOT/training['initialization_checkpoint']) == training['initialization_sha256']
    assert digest(ROOT/'data/nimonic_two_phase_simulation_3.npz') == json.loads((ROOT/'data/provenance.json').read_text())['sha256']
    backbone, saved = load_bundle(device='cpu', semantic=False)
    assert backbone.config.input_frontend == 'peellocal'
    assert {k: backbone.config.to_dict()[k] for k in model['architecture']} == model['architecture']
    assert saved['thresholds'] == model['thresholds']

def test_streamed_range_free_prediction_matches_original():
    """Identification, background removal and nearest-ion fill; supplied identities are ignored."""
    data = load_input(ROOT/'data/nimonic_two_phase_simulation_3.npz')
    reference = saved_reference()
    rows = reference['stream_rows']
    model, _ = load_bundle(device='cpu', semantic=False)
    crop = dict(coords=data['coords'][rows], mc=data['mc'][rows],
                element_ids=np.zeros(len(rows), np.int16), names=['Pb'])
    outputs = {h: np.full(len(rows), np.nan, np.float32) for h in HEADS}
    stats = stream_predict(model, crop, outputs, torch.device('cpu'), core_nm=24, halo_nm=32, reuse_spatial=True)
    assert 0 < stats['background_fraction'] < 0.2 and stats['network_ions'] < stats['ions'] == len(rows)
    for head in HEADS:
        np.testing.assert_allclose(outputs[head], reference['stream_'+head], atol=2e-5, rtol=0)

def test_mixed_input_training_record():
    """Mixed-input training: supplied identities for a chosen crop, the spectrum otherwise."""
    from microsegapt.model import raw_tokens
    rng = np.random.default_rng(5)
    n = 600
    record = dict(coords=rng.uniform(0, 6, (n, 3)).astype(np.float32), mc=np.full(n, 29., np.float32),
                  element_ids=rng.integers(0, 3, n), names=['Ni', 'Al', 'Cr'])
    row = dict(directory='bank/specimen', native_domain='synthetic')
    given = spectrum.TrainingInput(lambda _: record, 17, true_fraction=1., resample_synthetic=True)
    loaded = given.load_record(row)
    measured = spectrum.resample(record, 'specimen')['mc']
    assert not np.allclose(measured, record['mc'])
    np.testing.assert_allclose(spectrum.tokens(given.training_record(loaded)),
                               raw_tokens(record['element_ids'], record['names'], measured), atol=2e-3)
    automatic = spectrum.TrainingInput(lambda _: record, 17, resample_synthetic=True)
    tokens = spectrum.tokens(automatic.training_record(automatic.load_record(row)))
    assert tokens.shape == (n, 12) and (tokens[:, 10] > 0.5).mean() > 0.8
    assert given.description()['audit']['true_crops'] == 1 and automatic.description()['audit']['auto_crops'] == 1

def test_original_checkpoint_outputs():
    model, _, batch, reference = fixture()
    assert sum(p.numel() for p in model.backbone.parameters()) == 53452
    with torch.no_grad(): result = model(batch)
    for name, expected in reference.items():
        # Different CPU BLAS builds may accumulate float32 sums differently.
        np.testing.assert_allclose(result[name].numpy(), expected, atol=2e-5, rtol=0)

def test_semantic_companion_matches_original():
    """fixA companion logits of the 4096-ion crop against the original implementation (companion_fix.ContextBranch)."""
    data = load_input(ROOT/'data/nimonic_two_phase_simulation_3.npz')
    reference = saved_reference()
    model, config = load_bundle(device='cpu')
    record = spectrum.prepare(dict(coords=data['coords'], mc=data['mc']))
    batch, _ = make_batch(record, reference['stream_rows'], model.config, 'cpu')
    with torch.no_grad(): result = model(batch)
    for name in ('subtype_logit', 'membership_logit', 'instance_boundary_logit'):
        np.testing.assert_allclose(result[name].numpy(), reference['semantic_'+name], atol=2e-5, rtol=0)
    ids = compose(result['phase'].sigmoid(), result['subtype_logit'], config['thresholds']['phase'])
    assert torch.equal(ids == 0, result['phase'].sigmoid() < config['thresholds']['phase'])

def test_training_updates_binary_heads():
    model, _, batch, _ = fixture()
    backbone = model.backbone
    for p in backbone.parameters(): p.requires_grad_(True)
    backbone.train()
    n = len(batch['coords'])
    target = {h: torch.arange(n)%2 for h in ('phase','ordering','cluster','boundary')}
    target.update({'valid_'+h: torch.ones(n,dtype=torch.bool) for h in target})
    target.update(element_ids=torch.arange(n)%3, cluster_instance=torch.arange(n)%2)
    original = backbone.phase.weight.detach().clone()
    loss, _ = loss_function(backbone(batch), batch, target, torch.ones(n,dtype=torch.bool))
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=1e-3)
    checked_backward_step(backbone, optimizer, loss, 'synthetic unit fixture')
    assert not torch.equal(original, backbone.phase.weight)

def test_semantic_update_keeps_backbone_frozen():
    model, config, batch, _ = fixture()
    n = len(batch['coords'])
    from microsegapt.bundle import neighbours
    batch['panoptic_neighbors'] = torch.as_tensor(neighbours(batch['coords'].numpy()))
    target = dict(phase_instance=torch.arange(n)%2, valid_phase=torch.ones(n,dtype=torch.bool),
                  phase_subtype=torch.zeros(n,dtype=torch.long), valid_subtype=torch.ones(n,dtype=torch.bool))
    frozen = {k:v.clone() for k,v in model.backbone.state_dict().items()}
    original = model.branch.membership.weight.detach().clone()
    loss, _ = panoptic_loss(model, model(batch), batch, target, torch.ones(n,dtype=torch.bool))
    optimizer = torch.optim.AdamW(model.branch.parameters(), lr=1e-3)
    checked_backward_step(model.branch, optimizer, loss, 'synthetic semantic unit fixture')
    assert not torch.equal(original, model.branch.membership.weight)
    assert all(torch.equal(v,model.backbone.state_dict()[k]) for k,v in frozen.items())


def test_full_specimen_vote_preserves_phase_and_uses_provisional_names():
    # Five close foreground ions, an isolated foreground ion and a matrix ion.
    xyz = np.zeros((7, 3))
    xyz[:, 0] = [0, .1, .2, .3, .4, 2, .15]
    scores = np.zeros((7, 7))
    scores[:, :3] = [.4, .3, .3]  # 0.50 conditional probability
    scores[0, :4] = [.4, .27, .23, .10]
    scores[5, :3] = [.1, .9, 0]
    scores[6, :3] = [1, 0, 0]
    for size in (1, 100):
        ids = np.array([1, 1, 1, 1, 1, 1, 0], np.int16)
        finalize_categories(xyz, ids, scores, workers=1, block_size=size)
        np.testing.assert_array_equal(ids, [7, 1, 1, 1, 1, 7, 0])
    ids = np.zeros(7, np.int16)
    finalize_categories(xyz, ids, scores)
    assert not ids.any()


def test_neighbour_vote_limits_distance_and_count():
    xyz = np.zeros((12, 3))
    xyz[:, 0] = np.arange(12) * .05
    ids = np.array([1]*4 + [2]*5 + [1]*3, np.int16)
    scores = np.eye(7)[ids]
    finalize_categories(xyz, ids, scores)
    assert ids[0] == 7  # only three matches among the nearest eight other ions
    xyz[4:, 0] += 2
    ids[:] = 1
    finalize_categories(xyz, ids, np.eye(7)[ids])
    assert (ids[:4] == 7).all() and (ids[4:] == 1).all()


def test_reproduction_counts_unclassified_as_foreground():
    from microsegapt.semantic import CATEGORY_RULE, UNCLASSIFIED
    evidence = json.loads((ROOT/'configs/reproduction.json').read_text())
    assert evidence['category_rule'] == CATEGORY_RULE
    assert evidence['prediction_ids'][UNCLASSIFIED] == 'unclassified_precipitate'
    for seed in evidence['seeds'].values():
        assert len(seed['specimens']) == 13
        for record in seed['specimens'].values():
            c = np.array(record['confusion'])
            assert c.shape == (7, 8) and c.sum() == record['ions']
            assert c[:, UNCLASSIFIED].sum() == record['unclassified']
            phase_f1 = 2*c[1:, 1:].sum() / (c[1:].sum() + c[:, 1:].sum())
            np.testing.assert_allclose(phase_f1, record['phase_f1'])
            n = c.sum(1)
            f1 = 2*c.diagonal() / np.maximum(n + c.sum(0)[:7], 1)
            np.testing.assert_allclose(f1[n > 0].mean(), record['macro_f1'])

def test_distribution_checkpoint_metadata():
    import torch
    for p in (ROOT / 'weights').glob('*.pt'):
        checkpoint = torch.load(p, map_location='cpu', weights_only=True)
        if 'branch_state' in checkpoint:
            paths = [checkpoint['protocol']['base_checkpoint']]
            assert checkpoint['base_sha'] == digest(ROOT / 'weights/final_weights.pt')
        else:
            config = checkpoint['configuration']
            paths = [config['initialization']] + [config['args'][k] for k in ('initialize', 'raw_root', 'output')]
            if p.name == 'final_weights.pt':
                assert config['initialization_sha256'] == digest(ROOT / 'weights/initial_training_weights.pt')
        assert all(path and not path.startswith('/') and ':' not in path and chr(92) not in path for path in paths)
