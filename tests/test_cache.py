"""Semantic training caches retain the frozen model's full-context features."""
import numpy as np
import torch
from microsegapt import spectrum
from microsegapt.bundle import load_bundle
from microsegapt.cache import build_serialized_frozen_feature_cache
from microsegapt.model import topology, to_device

def test_frozen_feature_cache_matches_direct_forward(tmp_path):
    rng = np.random.default_rng(83)
    n = 257
    labelled = dict(element_ids=rng.integers(0,3,n), names=['Ni','Al','Cr'], mc=np.zeros(n,np.float32))
    data = spectrum.prepare(dict(coords=rng.uniform((-1,-2,0),(5,4,7),(n,3)).astype(np.float32),
                                 mc=spectrum.resample(labelled,'cache')['mc']))
    model, _ = load_bundle(device='cpu', semantic=False)
    tokens = spectrum.tokens(data)
    assert (tokens[:,10] > 0.5).mean() > 0.5
    batch = to_device(data['coords'], tokens, topology(data['coords'],model.config), 'cpu')
    with torch.inference_mode(): _, expected = model.forward_with_features(batch)
    cached, manifest = build_serialized_frozen_feature_cache(model, data, tmp_path/'cache',
                                                            device='cpu', ion_chunk=37, patch_batch=3)
    torch.testing.assert_close(torch.as_tensor(np.asarray(cached).copy()),expected,atol=2e-5,rtol=2e-6)
    assert manifest['alignment']=='original_input_row'
    assert manifest['feature_width']==64
