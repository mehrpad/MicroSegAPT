"""Two shifted local atom-attention blocks; 64 ions, four heads."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def serialization_order(coords, origin, shift, window_nm=2.0):
    from microsegapt.model import unique_cells
    scaled = (coords.astype(np.float64) - origin + shift) / window_nm
    cells = np.floor(scaled).astype(np.int64)
    (_, inverse) = unique_cells(cells)
    fine = np.minimum(((scaled - cells) * 1024).astype(np.uint64), 1023)
    morton = np.zeros(len(coords), np.uint64)
    for bit in range(10):
        for axis in range(3):
            morton |= (fine[:, axis] >> bit & 1) << 3 * bit + axis
    return (np.lexsort((morton, inverse)), inverse)

def pack_serialized_patches(order, cell_ids, patch_size=64):
    """Vectorized equivalent of the cell/patch loops, including tie order."""
    if not len(order):
        return np.empty((0, patch_size), np.int32)
    edges = np.r_[0, np.flatnonzero(np.diff(cell_ids[order])) + 1, len(order)]
    counts = np.diff(edges)
    offsets = np.arange(len(order)) - np.repeat(edges[:-1], counts)
    patch_starts = np.r_[0, np.cumsum((counts + patch_size - 1) // patch_size)]
    patch_ids = np.repeat(patch_starts[:-1], counts) + offsets // patch_size
    patches = np.full((int(patch_starts[-1]), patch_size), -1, np.int32)
    patches[patch_ids, offsets % patch_size] = order
    return patches

def serialized_groups(coords, origin, window_nm=2.0, patch_size=64):
    return [pack_serialized_patches(*serialization_order(coords, origin, shift, window_nm), patch_size) for shift in (0.0, window_nm / 2)]

class SerializedPointBlock(nn.Module):

    def __init__(self, width, heads=4, geometry='none'):
        super().__init__()
        if geometry not in ('none', 'relative_bias'):
            raise ValueError('Unknown attention geometry mode')
        self.heads = heads
        self.position = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.projection = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))

    def attention_mask(self, xyz, valid):
        return valid[:, None, None, :]

    def forward(self, value, coords, patches):
        out = torch.empty_like(value)
        width = value.shape[1]
        for start in range(0, len(patches), 128):
            ids = patches[start:start + 128]
            valid = ids >= 0
            xyz = coords[ids.clamp_min(0)]
            center = (xyz * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]
            x = value[ids.clamp_min(0)] + self.position((xyz - center) / 2)
            qkv = self.qkv(self.norm(x)).reshape(len(ids), ids.shape[1], 3, self.heads, width // self.heads)
            (q, k, v) = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=self.attention_mask(xyz, valid))
            x = x + self.projection(attended.transpose(1, 2).reshape_as(x))
            x = x + self.ffn(x)
            out[ids[valid]] = x[valid]
        return out
