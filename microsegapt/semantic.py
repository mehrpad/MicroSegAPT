"""Published frozen-backbone semantic companion (fixA recipe); no instance decoder.

compose() gives provisional labels during training and tiled inference.
finalize_categories() applies the fixed rule once, across the entire reconstruction.
"""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

CONTEXT = dict(voxels=[0.7, 1.4], pool=3)


class GraphBlock(nn.Module):

    def __init__(self, width: int) -> None:
        super().__init__()
        self.message = nn.Sequential(nn.Linear(width + 4, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, value, coords, neighbors, maximum_distance=2.0):
        parts = []
        for start in range(0, len(value), 2048):
            stop = min(len(value), start + 2048)
            adjacent = neighbors[start:stop]
            delta = coords[adjacent] - coords[start:stop, None]
            distance = delta.norm(dim=-1, keepdim=True)
            scale = distance.mean(1, keepdim=True).clamp_min(1e-05)
            geometry = torch.cat((delta / scale, torch.log1p(distance)), -1)
            message = self.message(torch.cat((value[adjacent] - value[start:stop, None], geometry), -1))
            valid = (distance <= maximum_distance).float()
            pooled = (message * valid).sum(1) / valid.sum(1).clamp_min(1)
            parts.append(self.norm(value[start:stop] + pooled))
        return F.gelu(torch.cat(parts))


def local_context(coords, tokens, voxel, pool):
    """Box mean of the input channels around every ion (pool x pool x pool voxels), minus the context mean."""
    origin = coords.min(0).values
    idx = torch.floor((coords - origin) / voxel).long()
    # A grid thinner than the box is padded with empty voxels (identical values otherwise).
    dims = [max(int(d), pool) for d in (idx.max(0).values + 1).tolist()]
    volume = dims[0] * dims[1] * dims[2]
    if volume > 32_000_000:
        raise ValueError(f'context grid too large: {dims}')
    flat = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    width = tokens.shape[1]
    grid = torch.zeros(volume, width + 1, device=tokens.device, dtype=torch.float32)
    grid.index_add_(0, flat, torch.cat((tokens.float(), torch.ones_like(tokens[:, :1], dtype=torch.float32)), 1))
    grid = grid.reshape(*dims, width + 1).permute(3, 0, 1, 2)[None]
    pooled = F.avg_pool3d(grid, pool, stride=1, padding=pool // 2, divisor_override=1)[0]
    values = pooled.permute(1, 2, 3, 0).reshape(volume, width + 1)[flat]
    mean = values[:, :width] / values[:, width:].clamp_min(1.0)
    return (mean - tokens.float().mean(0)).to(tokens.dtype)


class PanopticBranch(nn.Module):
    """Three local graph blocks on frozen features, input channels and their local means; semantic heads."""

    def __init__(self, frozen_width=32, classes=6, width=64, context=CONTEXT):
        super().__init__()
        if classes < 2:
            raise ValueError('At least two named phase classes are required')
        self.classes, self.width = classes, width
        self.context = dict(context) if context else None
        extra = 12 * len(self.context['voxels']) if self.context else 0
        self.input = nn.Sequential(nn.Linear(2 * frozen_width + 12 + extra, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([GraphBlock(width) for _ in range(3)])
        self.subtype = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, classes))
        self.boundary = nn.Linear(width, 1)
        self.membership = nn.Linear(width, 1)

    def forward(self, combined, tokens, coords, neighbors):
        if self.context:
            tokens = torch.cat((tokens, *(local_context(coords, tokens, v, self.context['pool'])
                                          for v in self.context['voxels'])), -1)
        value = self.input(torch.cat((combined.detach(), tokens), -1))
        for block in self.blocks:
            value = block(value, coords, neighbors)
        return dict(subtype_logit=self.subtype(value), membership_logit=self.membership(value).squeeze(-1),
                    instance_boundary_logit=self.boundary(value).squeeze(-1), panoptic_feature=value)


def compose(phase_probability, subtype_logit, threshold):
    """Provisional labels before the full-specimen check. Zero denotes matrix."""
    named = subtype_logit.argmax(-1) + 1
    return torch.where(phase_probability >= threshold, named, torch.zeros_like(named))


UNCLASSIFIED = 7
CATEGORY_RULE = dict(min_probability=0.5, neighbors=8, radius_nm=1.0, min_agree=4)


def finalize_categories(coords, ids, probabilities, *, workers=1, block_size=100_000):
    """Update provisional IDs in place. The seven joint probabilities are unchanged.

    Vote once using all original foreground labels, including low-confidence ones.
    Radius is strict, as in the validation cKDTree search. Missing neighbours
    contribute no votes. Exclude the central ion by index even at tied distances.
    """
    if probabilities.shape != (len(ids), UNCLASSIFIED) or coords.shape != (len(ids), 3):
        raise ValueError('Expected aligned coordinates, labels and seven probabilities')
    if np.any((ids < 0) | (ids >= UNCLASSIFIED)):
        raise ValueError('Expected complete provisional IDs 0 through 6')
    if block_size < 1:
        raise ValueError('block_size must be positive')
    rows = np.flatnonzero(ids)
    if not len(rows):
        return
    rule = CATEGORY_RULE
    points = coords[rows]
    tree = cKDTree(points)
    labels = np.r_[ids[rows], 0]  # cKDTree uses len(rows) for absent neighbours
    k = rule['neighbors']
    for start in range(0, len(rows), block_size):
        stop = min(start + block_size, len(rows))
        block = rows[start:stop]
        _, nearest = tree.query(points[start:stop], k=k + 1, workers=workers,
                                distance_upper_bound=rule['radius_nm'])
        valid = (nearest < len(rows)) & (nearest != np.arange(start, stop)[:, None])
        votes = valid & (np.cumsum(valid, axis=1) <= k)
        agree = (votes & (labels[nearest] == labels[start:stop, None])).sum(axis=1)
        joint = probabilities[block, 1:]
        confident = joint.max(axis=1) >= rule['min_probability'] * joint.sum(axis=1)
        ids[block[~confident | (agree < rule['min_agree'])]] = UNCLASSIFIED


def boundary_targets(instance, valid, neighbors, core):
    """Label all supported transitions before any edge-loss subsampling."""
    left = torch.arange(len(instance), device=neighbors.device)[:, None]
    usable = valid[:, None] & valid[neighbors] & core[:, None] & (left != neighbors)
    transition = instance[:, None] != instance[neighbors]
    transition &= (instance[:, None] > 0) | (instance[neighbors] > 0)
    return (usable & transition).any(1)


def panoptic_loss(model, output, batch, target, core):
    """0.25 balanced membership BCE + class-weighted category cross-entropy + 0.5 balanced transition BCE."""
    valid = target['valid_phase'].bool()
    instance = target['phase_instance'].long()
    phase = instance > 0
    mask = valid & core
    losses = {}

    def balanced_bce(logit, truth, take):
        pieces = []
        for label in (False, True):
            selected = take & (truth == label)
            if selected.any():
                pieces.append(F.binary_cross_entropy_with_logits(logit[selected], truth[selected].float()))
        return torch.stack(pieces).mean() if pieces else logit.sum() * 0
    losses['membership'] = balanced_bce(output['membership_logit'], phase, mask)
    named = mask & phase & target['valid_subtype'].bool()
    if named.any():
        label = target['phase_subtype'][named].long()
        (_, inverse, count) = torch.unique(label, return_inverse=True, return_counts=True)
        weight = (len(label) / (len(count) * count[inverse].float())).clamp(max=10)
        losses['semantic'] = (F.cross_entropy(output['subtype_logit'][named], label, reduction='none') * weight).sum() / weight.sum()
    else:
        losses['semantic'] = output['subtype_logit'].sum() * 0
    transition = boundary_targets(instance, valid, batch['panoptic_neighbors'], core)
    losses['boundary'] = balanced_bce(output['instance_boundary_logit'], transition, mask)
    weights = dict(membership=0.25, semantic=1.0, boundary=0.5)
    detail = {name: float(value.detach()) for (name, value) in losses.items()}
    return (sum((weights[name] * value for (name, value) in losses.items())), detail)
