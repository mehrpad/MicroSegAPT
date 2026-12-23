"""Published multiscale point-attention and regional voxel model."""
from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from microsegapt.chemistry import descriptor_row, normalize_symbol

@dataclass
class RawPointVoxelConfig:
    width: int = 32
    neighbors: int = 16
    voxel_nm: float = 0.5
    levels: int = 3
    edge_chunk: int = 4096
    input_channels: int = 12
    regional_geometry: bool = True
    coarse_attention: bool = False
    backbone: str = 'serialized_transformer'
    phase_refinement: bool = False
    sparse_regional: bool = False
    physical_integration: str = 'none'
    attention_patch_size: int = 64
    attention_geometry: str = 'none'
    # 'peellocal': input channels from the mass spectrum alone (microsegapt.spectrum).
    # 'range_file': supplied element identities (default, not stored in checkpoints).
    input_frontend: str = 'range_file'

    def __post_init__(self):
        if self.input_frontend not in ('range_file', 'peellocal'):
            raise ValueError('Unknown input front end')
        if self.input_frontend != 'range_file' and self.input_channels != 12:
            raise ValueError('The range-free front end feeds 12 input channels')
        if (self.backbone != 'serialized_transformer' or not self.regional_geometry
                or self.coarse_attention or self.phase_refinement or self.sparse_regional
                or self.physical_integration != 'none' or self.attention_geometry != 'none'
                or self.attention_patch_size != 64):
            raise ValueError('This package implements only the published MicroSegAPT architecture')
        if self.attention_geometry not in ('none', 'relative_bias'):
            raise ValueError('Unknown attention geometry mode')
        if self.attention_geometry != 'none' and self.backbone != 'serialized_transformer':
            raise ValueError('Attention geometry requires serialized_transformer')
        if isinstance(self.attention_patch_size, bool) or not isinstance(self.attention_patch_size, int) or self.attention_patch_size < 1:
            raise ValueError('attention_patch_size must be a positive integer')

    def to_dict(self):
        out = asdict(self)
        if out['input_frontend'] == 'range_file':
            del out['input_frontend']       # range-file checkpoints keep their established layout
        return out

def element_table(names):
    """10 fixed physical attributes, availability, and a placeholder for m/c."""
    table = np.zeros((len(names), 12), dtype=np.float32)
    for (i, name) in enumerate(names):
        if normalize_symbol(name) is not None:
            table[i, :10] = descriptor_row(name)
            table[i, 10] = 1
    return table

def raw_tokens(ids, names, mc):
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) and (ids.min() < 0 or ids.max() >= len(names)):
        raise ValueError('Element IDs outside the supplied symbol table')
    tokens = element_table(names)[ids]
    tokens[:, 11] = np.log1p(np.maximum(np.asarray(mc, dtype=np.float32), 0)) / 6
    if not np.isfinite(tokens).all():
        raise ValueError('Nonfinite raw chemistry input')
    return tokens

def grid_neighbors_reference(cells):
    """Sparse six-connected voxel stencil, with -1 for empty cells.

    Sorted structured coordinates avoid collision-prone integer spatial hashes.
    There is no dense volume allocation, radius search or feature calculation.
    """
    cells = np.ascontiguousarray(cells, dtype=np.int64)
    dtype = np.dtype([(s, np.int64) for s in ('x', 'y', 'z')])
    keys = cells.view(dtype).reshape(-1)
    result = np.full((len(cells), 6), -1, np.int64)
    offsets = np.r_[np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]
    for (i, offset) in enumerate(offsets):
        wanted = np.ascontiguousarray(cells + offset).view(dtype).reshape(-1)
        where = np.searchsorted(keys, wanted)
        safe = np.minimum(where, len(keys) - 1)
        hit = (where < len(keys)) & (keys[safe] == wanted)
        result[hit, i] = where[hit]
    return result

def grid_neighbors(cells):
    """Collision-free scalar lookup, with a structured-key overflow fallback."""
    cells = np.ascontiguousarray(cells, dtype=np.int64)
    low = cells.min(0) - 1
    span = cells.max(0) - low + 2
    if int(span[0]) * int(span[1]) * int(span[2]) > np.iinfo(np.int64).max:
        return grid_neighbors_reference(cells)
    keys = np.ravel_multi_index((cells - low).T, tuple(span))
    offsets = np.r_[np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)]
    result = np.full((len(cells), 6), -1, np.int64)
    for (axis, offset) in enumerate(offsets):
        wanted = np.ravel_multi_index((cells + offset - low).T, tuple(span))
        where = np.searchsorted(keys, wanted)
        safe = np.minimum(where, len(keys) - 1)
        hit = (where < len(keys)) & (keys[safe] == wanted)
        result[hit, axis] = where[hit]
    return result

def unique_cells(grid):
    """Lexicographic unique cells using scalar keys when int64 can hold them."""
    grid = np.asarray(grid, dtype=np.int64)
    low = grid.min(0)
    span = grid.max(0) - low + 1
    if int(span[0]) * int(span[1]) * int(span[2]) > np.iinfo(np.int64).max:
        return np.unique(grid, axis=0, return_inverse=True)
    keys = np.ravel_multi_index((grid - low).T, tuple(span))
    (keys, inverse) = np.unique(keys, return_inverse=True)
    cells = np.stack(np.unravel_index(keys, tuple(span)), axis=1) + low
    return (cells, inverse)

def topology(coords, config, workers=1, origin=None, neighbors_override=None):
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < 2:
        raise ValueError('At least two XYZ rows are required')
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite coordinates')
    if neighbors_override is None:
        k = min(config.neighbors, len(coords) - 1)
        (_, queried) = cKDTree(coords).query(coords, k=k + 1, workers=workers)
        keep = queried != np.arange(len(coords))[:, None]
        rank = np.cumsum(keep, axis=1)
        chosen = keep & (rank <= k)
        neighbors = queried[chosen].reshape(len(coords), k)
        if k < config.neighbors:
            neighbors = np.pad(neighbors, ((0, 0), (0, config.neighbors - k)), mode='edge')
    else:
        neighbors = neighbors_override
    origin = np.asarray(coords.min(0) if origin is None else origin, np.float64)
    grid = np.floor((coords.astype(np.float64) - origin) / config.voxel_nm).astype(np.int64)
    (cells, point_map) = unique_cells(grid)
    (maps, stencils, sizes) = ([], [], [])
    for level in range(config.levels):
        stencils.append(grid_neighbors(cells))
        sizes.append(len(cells))
        if level + 1 < config.levels:
            (cells, mapping) = unique_cells(np.floor_divide(cells, 2))
            maps.append(mapping)
    result = {'neighbors': neighbors, 'point_map': point_map, 'maps': maps, 'stencils': stencils, 'sizes': sizes}
    if config.backbone == 'serialized_transformer':
        from microsegapt.attention import serialized_groups
        result['patches'] = serialized_groups(coords, origin, patch_size=config.attention_patch_size)
    return result

def atomic_neighbors(coords, count, workers=1):
    k = min(count, len(coords) - 1)
    (_, queried) = cKDTree(coords).query(coords, k=k + 1, workers=workers)
    keep = queried != np.arange(len(coords))[:, None]
    chosen = keep & (np.cumsum(keep, axis=1) <= k)
    neighbors = queried[chosen].reshape(len(coords), k)
    return np.pad(neighbors, ((0, 0), (0, count - k)), mode='edge') if k < count else neighbors

def to_device(coords, tokens, structure, device, global_tokens=None):
    value = {'coords': torch.as_tensor(np.asarray(coords), dtype=torch.float32, device=device), 'tokens': torch.as_tensor(np.asarray(tokens), dtype=torch.float32, device=device)}
    value['global_tokens'] = torch.as_tensor(tokens.mean(0) if global_tokens is None else global_tokens, dtype=torch.float32, device=device)
    for key in ('neighbors', 'point_map'):
        value[key] = torch.as_tensor(structure[key], dtype=torch.long, device=device)
    for key in ('maps', 'stencils'):
        value[key] = [torch.as_tensor(x, dtype=torch.long, device=device) for x in structure[key]]
    value['sizes'] = structure['sizes']
    if 'patches' in structure:
        value['patches'] = [torch.as_tensor(x, dtype=torch.long, device=device) for x in structure['patches']]
    return value

def mlp(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.LayerNorm(output_dim), nn.SiLU(), nn.Linear(output_dim, output_dim), nn.SiLU())

def pool_mean(value, mapping, size, weights=None):
    value = value.float()
    weights = torch.ones((len(value), 1), device=value.device) if weights is None else weights.float()
    count = torch.zeros((size, 1), device=value.device).index_add_(0, mapping, weights)
    result = torch.zeros((size, value.shape[1]), device=value.device).index_add_(0, mapping, value * weights)
    return (result / count.clamp_min(1), count)

class SparseStencilBlock(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.direction = nn.Parameter(torch.randn(6, width) * 0.02)
        self.update = mlp(width * 2 + 1, width)

    def forward(self, value, stencil):
        valid = stencil >= 0
        adjacent = value[stencil.clamp_min(0)] + self.direction[None]
        pooled = (adjacent * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        occupancy = valid.float().mean(1, keepdim=True)
        return value + self.update(torch.cat((value, pooled, occupancy), -1))

class RawPointVoxelModel(nn.Module):

    def __init__(self, config=None):
        super().__init__()
        self.config = config or RawPointVoxelConfig()
        (c, w) = (self.config, self.config.width)
        if c.levels < 1 or c.voxel_nm <= 0 or c.neighbors < 1:
            raise ValueError('Invalid spatial model configuration')
        self.atom = mlp(c.input_channels, w)
        self.edge = mlp(2 * w + 5, w)
        self.atomic = mlp(2 * w, w)
        self.voxel_input = mlp(2 * w + 1, w)
        self.encoder = nn.ModuleList([SparseStencilBlock(w) for _ in range(c.levels)])
        from microsegapt.attention import SerializedPointBlock
        self.point_transformer = nn.ModuleList([SerializedPointBlock(w, geometry=c.attention_geometry) for _ in range(2)])
        del self.edge, self.atomic
        self.down = nn.ModuleList([mlp(w + 1, w) for _ in range(c.levels - 1)])
        self.up = nn.ModuleList([mlp(w * 2, w) for _ in range(c.levels - 1)])
        self.phase = nn.Linear(w, 1)
        self.boundary = nn.Linear(w * 2, 1)
        self.ordering = nn.Sequential(mlp(w * 2, w), nn.Linear(w, 1))
        self.cluster = nn.Sequential(mlp(w * 2, w), nn.Linear(w, 1))
        self.cluster_embedding = nn.Linear(w * 2, 8)
        self.geometry_to_region = nn.Linear(w, w)
        nn.init.zeros_(self.geometry_to_region.weight)
        nn.init.zeros_(self.geometry_to_region.bias)

    def encode(self, batch):
        """Return the exact per-ion representation consumed by the frozen heads."""
        (coords, neighbors) = (batch['coords'], batch['neighbors'])
        atom = self.atom(batch['tokens'])
        local = []
        atomic = atom
        for (block, patches) in zip(self.point_transformer, batch['patches']):
            atomic = block(atomic, coords, patches)
        (value, count) = pool_mean(atom, batch['point_map'], batch['sizes'][0])
        global_embedding = self.atom(batch['global_tokens'][None]).expand(len(value), -1)
        value = self.voxel_input(torch.cat((value, value - global_embedding, torch.log1p(count)), -1))
        (geometry, _) = pool_mean(atomic, batch['point_map'], batch['sizes'][0])
        value = value + self.geometry_to_region(geometry)
        skips = []
        for (level, block) in enumerate(self.encoder):
            value = block(value, batch['stencils'][level])
            skips.append(value)
            if level < len(self.down):
                (value, count) = pool_mean(value, batch['maps'][level], batch['sizes'][level + 1], count)
                value = self.down[level](torch.cat((value, torch.log1p(count)), -1))
        for level in reversed(range(len(self.up))):
            value = self.up[level](torch.cat((skips[level], value[batch['maps'][level]]), -1))
        region = value[batch['point_map']]
        combined = torch.cat((atomic, region), -1)
        return (combined, region)

    def predict_from_features(self, batch, combined, region):
        """Apply the original heads to an aligned cached representation."""
        phase = self.phase(region).squeeze(-1)
        return {'phase': phase, 'ordering': self.ordering(combined).squeeze(-1), 'cluster': self.cluster(combined).squeeze(-1), 'boundary': self.boundary(combined).squeeze(-1), 'cluster_embedding': self.cluster_embedding(combined)}

    def forward_with_features(self, batch):
        """Return ordinary predictions plus the exact cacheable frozen feature map."""
        (combined, region) = self.encode(batch)
        return (self.predict_from_features(batch, combined, region), combined)

    def forward(self, batch):
        return self.forward_with_features(batch)[0]

def load_raw_model(path, device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get('kind') != 'phaseapt_v114_raw_point_voxel':
        raise ValueError('Not a compatible raw-input MicroSegAPT checkpoint')
    model = RawPointVoxelModel(RawPointVoxelConfig(**payload['model_config'])).to(device)
    model.load_state_dict(payload['state_dict'], strict=True)
    return (model.eval(), payload)
