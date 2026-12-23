"""Load the pinned paper model and its separately trained semantic companion."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from .data import digest
from .model import load_raw_model
from .semantic import CONTEXT, PanopticBranch

ROOT = Path(__file__).resolve().parents[1]

def neighbours(coords, k=16):
    n = len(coords)
    if n < 2:
        return np.zeros((n, 1), np.int64)
    k = min(k, n - 1)
    _, indices = cKDTree(coords).query(coords, k=k + 1, workers=4)
    valid = indices != np.arange(n)[:, None]
    keep = valid & (np.cumsum(valid, axis=1) <= k)
    return indices[keep].reshape(n, k)

class SemanticBundle(nn.Module):
    """Immutable binary model and the published local graph companion."""
    required_halo_nm = 16.0

    def __init__(self, backbone, config, context=CONTEXT):
        super().__init__()
        self.backbone = backbone.eval()
        self.config = backbone.config
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        self.branch = PanopticBranch(self.config.width, classes=len(config['classes']) - 1, context=context)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            base, features = self.backbone.forward_with_features(batch)
        adjacent = batch.get('panoptic_neighbors')
        if adjacent is None:
            adjacent = torch.as_tensor(
                neighbours(batch['coords'].detach().cpu().numpy()),
                dtype=torch.long, device=batch['coords'].device)
        extra = self.branch(features, batch['tokens'], batch['coords'], adjacent)
        return dict(base, **extra)

def load_bundle(config_path=ROOT / 'configs/model.json', device='cuda', semantic=True,
                checkpoint_path=None, semantic_checkpoint_path=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    project = config_path.parent.parent
    checkpoint = Path(checkpoint_path) if checkpoint_path else project / config['binary_checkpoint']
    binary_sha = digest(checkpoint)
    if checkpoint_path is None and binary_sha != config['binary_sha256']:
        raise ValueError('Binary checkpoint differs from the pinned final weights')
    backbone, saved = load_raw_model(checkpoint, device)
    if checkpoint_path is None and saved['thresholds'] != config['thresholds']:
        raise ValueError('Operating thresholds differ from the pinned checkpoint')
    config['binary_sha256'] = binary_sha
    config['thresholds'] = saved['thresholds']
    if not semantic:
        return backbone, config
    branch_path = Path(semantic_checkpoint_path) if semantic_checkpoint_path else project / config['semantic_checkpoint']
    semantic_sha = digest(branch_path)
    if semantic_checkpoint_path is None and semantic_sha != config['semantic_sha256']:
        raise ValueError('Semantic checkpoint differs from the pinned companion')
    branch = torch.load(branch_path, map_location='cpu', weights_only=True)
    if branch['base_sha'] != config['binary_sha256'] or branch['ontology'] != config['classes'][1:]:
        raise ValueError('Semantic checkpoint backbone or class order mismatch; use a matching companion or --binary-only')
    branch_config = branch.get('branch_config') or {}
    if branch_config.get('variant') != 'semantic':
        raise ValueError('Only companions of the semantic variant (fixA recipe) are supported')
    config['semantic_sha256'] = semantic_sha
    model = SemanticBundle(backbone, config, branch_config.get('context')).to(device)
    model.branch.load_state_dict(branch['branch_state'], strict=True)
    return model.eval(), config
