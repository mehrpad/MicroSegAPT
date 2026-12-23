"""Out-of-core layerwise feature extraction for the deployed serialized backbone."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from microsegapt.attention import (
    pack_serialized_patches,
    serialization_order,
)
from microsegapt.model import (
    grid_neighbors,
    raw_tokens,
    unique_cells,
)


def _memmap(path: Path, shape: tuple[int, ...]) -> np.memmap:
    return np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=shape)


def _serialized_block(block, values, coords, patches, output_path, device, patch_batch):
    result = _memmap(output_path, values.shape)
    written = np.zeros(len(values), dtype=bool)
    width = values.shape[1]
    for start in range(0, len(patches), patch_batch):
        ids_np = np.asarray(patches[start:start + patch_batch], dtype=np.int64)
        valid_np = ids_np >= 0
        safe_np = np.maximum(ids_np, 0)
        ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
        valid = torch.as_tensor(valid_np, dtype=torch.bool, device=device)
        xyz = torch.as_tensor(
            np.asarray(coords[safe_np]), dtype=torch.float32, device=device)
        value = torch.as_tensor(
            np.asarray(values[safe_np]), dtype=torch.float32, device=device)
        center = (
            (xyz * valid[..., None]).sum(1, keepdim=True)
            / valid.sum(1)[:, None, None]
        )
        x = value + block.position((xyz - center) / 2)
        qkv = block.qkv(block.norm(x)).reshape(
            len(ids), ids.shape[1], 3, block.heads, width // block.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=block.attention_mask(xyz, valid))
        x = x + block.projection(attended.transpose(1, 2).reshape_as(x))
        x = x + block.ffn(x)
        flat_rows = ids_np[valid_np]
        if written[flat_rows].any():
            raise ValueError("serialized patches write an ion more than once")
        result[flat_rows] = x[valid].float().cpu().numpy()
        written[flat_rows] = True
    if not written.all():
        raise ValueError(
            f"serialized layer omitted {int((~written).sum())} ions")
    result.flush()
    return result


def _pool(values, mapping, size, chunk, weights=None):
    width = values.shape[1]
    total = torch.zeros((size, width), dtype=torch.float32)
    count = torch.zeros((size, 1), dtype=torch.float32)
    for start in range(0, len(mapping), chunk):
        stop = min(start + chunk, len(mapping))
        index = torch.as_tensor(
            np.asarray(mapping[start:stop], dtype=np.int64), dtype=torch.long)
        value = torch.as_tensor(
            np.asarray(values[start:stop]), dtype=torch.float32)
        if weights is None:
            weight = torch.ones((stop - start, 1), dtype=torch.float32)
        else:
            weight = torch.as_tensor(
                np.asarray(weights[start:stop]), dtype=torch.float32).reshape(-1, 1)
        total.index_add_(0, index, value * weight)
        count.index_add_(0, index, weight)
    return total / count.clamp_min(1), count


def _sparse_stencil_block(block, values, stencil, output_path, device, chunk):
    result = _memmap(output_path, values.shape)
    for start in range(0, len(values), chunk):
        stop = min(start + chunk, len(values))
        indices_np = np.asarray(stencil[start:stop], dtype=np.int64)
        valid = torch.as_tensor(indices_np >= 0, dtype=torch.bool, device=device)
        indices = torch.as_tensor(
            np.maximum(indices_np, 0), dtype=torch.long, device=device)
        center = torch.as_tensor(
            np.asarray(values[start:stop]), dtype=torch.float32, device=device)
        adjacent = torch.as_tensor(
            np.asarray(values[np.maximum(indices_np, 0)]),
            dtype=torch.float32,
            device=device,
        )
        adjacent = adjacent + block.direction[None]
        pooled = (
            (adjacent * valid[..., None]).sum(1)
            / valid.sum(1, keepdim=True).clamp_min(1)
        )
        occupancy = valid.float().mean(1, keepdim=True)
        output = center + block.update(
            torch.cat((center, pooled, occupancy), dim=-1))
        result[start:stop] = output.float().cpu().numpy()
    result.flush()
    return result


@torch.inference_mode()
def build_serialized_frozen_feature_cache(
    backbone,
    data,
    output_dir: str | Path,
    *,
    device: torch.device | str = "cuda",
    ion_chunk: int = 262_144,
    patch_batch: int = 128,
):
    """Compute the selected serialized backbone representation once per layer.

    The implementation is intentionally limited to the published serialized
    topology. It has no material, element, specimen, or tip-position branch.
    """
    config = backbone.config
    if getattr(config, "physical_integration", "none") != "none":
        raise ValueError("Physical feature integrations require direct inference; this cache excludes their residuals")
    if config.backbone != "serialized_transformer":
        raise ValueError("layerwise cache currently supports serialized_transformer")
    if config.coarse_attention or config.sparse_regional:
        raise ValueError(
            "selected layerwise contract excludes coarse_attention and sparse_regional")
    if len(backbone.point_transformer) != 2:
        raise ValueError("selected layerwise contract requires two serialized blocks")
    if config.levels < 1 or ion_chunk <= 0 or patch_batch <= 0:
        raise ValueError("invalid layerwise cache configuration")

    target = torch.device(device)
    backbone = backbone.to(target).eval()
    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    timings = {}
    coords = np.asarray(data["coords"], dtype=np.float32)
    count = len(coords)
    if count < 2:
        raise ValueError("at least two ions are required")
    origin = coords.min(axis=0).astype(np.float64)

    t = time.perf_counter()
    token_sum = np.zeros(config.input_channels, dtype=np.float64)
    atom_input = _memmap(output_dir / "atom_input.npy", (count, config.width))
    for start in range(0, count, ion_chunk):
        stop = min(start + ion_chunk, count)
        if getattr(config, "input_frontend", "range_file") == "range_file":
            token_np = raw_tokens(
                data["element_ids"][start:stop],
                data["names"],
                data["mc"][start:stop],
            )
        else:
            from microsegapt import spectrum
            token_np = spectrum.tokens(data, slice(start, stop))
        token_sum += token_np.sum(axis=0, dtype=np.float64)
        token = torch.as_tensor(token_np, dtype=torch.float32, device=target)
        atom_input[start:stop] = backbone.atom(token).float().cpu().numpy()
    atom_input.flush()
    global_token = torch.as_tensor(
        (token_sum / count).astype(np.float32)[None],
        dtype=torch.float32,
        device=target,
    )
    global_embedding = backbone.atom(global_token).float().cpu().numpy()[0]
    timings["atom_embedding_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    atomic = atom_input
    serialized_paths = []
    for layer, (block, shift) in enumerate(
            zip(backbone.point_transformer, (0.0, 1.0))):
        order, cell_ids = serialization_order(coords, origin, shift)
        patches = pack_serialized_patches(order, cell_ids, config.attention_patch_size)
        path = output_dir / f"serialized_{layer}.npy"
        atomic = _serialized_block(
            block, atomic, coords, patches, path, target, patch_batch)
        serialized_paths.append(str(path))
    timings["serialized_attention_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    grid = np.floor(
        (coords.astype(np.float64) - origin) / config.voxel_nm).astype(np.int64)
    cells, point_map = unique_cells(grid)
    point_map = point_map.astype(np.int32)
    del grid
    stencils = []
    mappings = []
    sizes = []
    for level in range(config.levels):
        stencils.append(grid_neighbors(cells).astype(np.int32))
        sizes.append(len(cells))
        if level + 1 < config.levels:
            cells, mapping = unique_cells(np.floor_divide(cells, 2))
            mappings.append(mapping.astype(np.int32))
    timings["global_topology_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    pooled_atom, level_count = _pool(
        atom_input, point_map, sizes[0], ion_chunk)
    log_count = torch.log1p(level_count)
    value_input = torch.cat(
        (pooled_atom, pooled_atom - torch.as_tensor(global_embedding)[None], log_count),
        dim=-1,
    )
    geometry = None
    if config.regional_geometry:
        geometry, _ = _pool(atomic, point_map, sizes[0], ion_chunk)
    value = _memmap(output_dir / "voxel_input.npy", (sizes[0], config.width))
    for start in range(0, sizes[0], ion_chunk):
        stop = min(start + ion_chunk, sizes[0])
        block_value = value_input[start:stop].to(target)
        encoded = backbone.voxel_input(block_value)
        if geometry is not None:
            encoded = encoded + backbone.geometry_to_region(
                geometry[start:stop].to(target))
        value[start:stop] = encoded.float().cpu().numpy()
    value.flush()
    timings["initial_voxel_pool_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    skips = []
    counts = [level_count.numpy()]
    current = value
    for level, block in enumerate(backbone.encoder):
        path = output_dir / f"encoder_{level}.npy"
        current = _sparse_stencil_block(
            block, current, stencils[level], path, target, ion_chunk)
        skips.append(current)
        if level < len(backbone.down):
            pooled, next_count = _pool(
                current, mappings[level], sizes[level + 1], ion_chunk,
                weights=counts[-1],
            )
            down_input = torch.cat((pooled, torch.log1p(next_count)), dim=-1)
            path = output_dir / f"down_{level}.npy"
            next_value = _memmap(path, (sizes[level + 1], config.width))
            for start in range(0, len(next_value), ion_chunk):
                stop = min(start + ion_chunk, len(next_value))
                next_value[start:stop] = backbone.down[level](
                    down_input[start:stop].to(target)).float().cpu().numpy()
            next_value.flush()
            counts.append(next_count.numpy())
            current = next_value
    timings["voxel_encoder_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    current = skips[-1]
    for level in reversed(range(len(backbone.up))):
        path = output_dir / f"up_{level}.npy"
        result = _memmap(path, (sizes[level], config.width))
        mapping = mappings[level]
        for start in range(0, sizes[level], ion_chunk):
            stop = min(start + ion_chunk, sizes[level])
            fine = torch.as_tensor(
                np.asarray(skips[level][start:stop]),
                dtype=torch.float32,
                device=target,
            )
            coarse = torch.as_tensor(
                np.asarray(current[mapping[start:stop]]),
                dtype=torch.float32,
                device=target,
            )
            result[start:stop] = backbone.up[level](
                torch.cat((fine, coarse), dim=-1)).float().cpu().numpy()
        result.flush()
        current = result
    timings["voxel_decoder_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    feature_path = output_dir / "frozen_features.npy"
    features = _memmap(feature_path, (count, 2 * config.width))
    for start in range(0, count, ion_chunk):
        stop = min(start + ion_chunk, count)
        features[start:stop, :config.width] = atomic[start:stop]
        features[start:stop, config.width:] = current[point_map[start:stop]]
    features.flush()
    timings["final_gather_seconds"] = time.perf_counter() - t
    timings["total_seconds"] = time.perf_counter() - started

    manifest = {
        "kind": "phaseapt_serialized_layerwise_frozen_feature_cache_v1",
        "completed": True,
        "alignment": "original_input_row",
        "ions": count,
        "feature_width": 2 * config.width,
        "dtype": "float32",
        "feature_path": str(feature_path),
        "backbone": config.backbone,
        "voxel_nm": float(config.voxel_nm),
        "levels": int(config.levels),
        "serialized_patch_size": config.attention_patch_size,
        "serialized_shifts_nm": [0.0, 1.0],
        "ion_chunk": int(ion_chunk),
        "patch_batch": int(patch_batch),
        "computed_once_per_layer": True,
        "material_specific_gate": False,
        "intermediate_paths": [
            str(output_dir / "atom_input.npy"),
            *serialized_paths,
            str(output_dir / "voxel_input.npy"),
            *[str(output_dir / f"encoder_{i}.npy") for i in range(config.levels)],
            *[str(output_dir / f"down_{i}.npy") for i in range(config.levels - 1)],
            *[str(output_dir / f"up_{i}.npy") for i in range(config.levels - 1)],
        ],
        "timing": timings,
        "gpu_name": (
            torch.cuda.get_device_name(target)
            if target.type == "cuda" else None
        ),
        "peak_gpu_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(target))
            if target.type == "cuda" else 0
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + chr(10))
    return features, manifest
