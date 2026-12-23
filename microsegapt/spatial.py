"""Reusable integer spatial mappings, never learned or chemical features."""
import numpy as np
from microsegapt.model import unique_cells, grid_neighbors
from microsegapt.attention import serialization_order, pack_serialized_patches


def restrict_stencil(active, stencil):
    wanted = stencil[active]
    where = np.searchsorted(active, wanted)
    safe = np.minimum(where, len(active) - 1)
    hit = (wanted >= 0) & (where < len(active)) & (active[safe] == wanted)
    return np.where(hit, where, -1).astype(np.int32)


class RawSpatialIndex:
    """Build global voxel identities and serialization ranks once per specimen.

    Tile-local hierarchy maps preserve the original occupied-cell semantics.
    Patches are rebuilt from the selected ranks so partial outer cells retain
    exactly the original tile's patch boundaries, including coincident ions.
    """
    def __init__(self, coords, config, origin):
        self.attention_patch_size = config.attention_patch_size
        if len(coords) >= np.iinfo(np.int32).max:
            raise ValueError('Spatial cache requires fewer than 2^31 ions')
        grid = np.floor((coords.astype(np.float64) - origin) / config.voxel_nm).astype(np.int64)
        cells, mapping = unique_cells(grid)
        self.point_map = mapping.astype(np.int32)
        self.maps, self.stencils, self.serial = [], [], []
        del grid, mapping
        for level in range(config.levels):
            self.stencils.append(grid_neighbors(cells).astype(np.int32))
            if level + 1 < config.levels:
                cells, mapping = unique_cells(np.floor_divide(cells, 2))
                self.maps.append(mapping.astype(np.int32))
        if config.backbone == 'serialized_transformer':
            for shift in (0., 1.):
                order, ids = serialization_order(coords, origin, shift)
                rank = np.empty(len(coords), np.int32)
                rank[order] = np.arange(len(coords), dtype=np.int32)
                self.serial.append((rank, ids.astype(np.int32)))
        self.nbytes = sum(x.nbytes for x in [self.point_map, *self.maps, *self.stencils,
                                            *(x for pair in self.serial for x in pair)])

    def select(self, rows, neighbors):
        # Stream rows must be sorted to preserve stable Morton ties.
        if np.any(np.diff(rows) <= 0):
            raise ValueError('Cached topology requires sorted unique source rows')
        active, point_map = np.unique(self.point_map[rows], return_inverse=True)
        stencils, maps, sizes = [], [], []
        for level in range(len(self.stencils)):
            sizes.append(len(active))
            stencils.append(restrict_stencil(active, self.stencils[level]))
            if level < len(self.maps):
                active, mapping = np.unique(self.maps[level][active], return_inverse=True)
                maps.append(mapping.astype(np.int32))
        result = dict(neighbors=neighbors, point_map=point_map.astype(np.int32),
                      maps=maps, stencils=stencils, sizes=sizes)
        if self.serial:
            result['patches'] = [pack_serialized_patches(np.argsort(rank[rows], kind='stable'), ids[rows], self.attention_patch_size)
                                  for rank, ids in self.serial]
        return result
