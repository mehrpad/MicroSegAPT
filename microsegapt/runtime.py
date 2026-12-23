"""Raw mmap input, label-blind spatial crops, and bounded full-tip inference."""
import time
import numpy as np
from scipy.spatial import cKDTree
import torch

from microsegapt.model import raw_tokens, topology, to_device, unique_cells


HEADS = ("phase", "ordering", "cluster", "boundary")


def load_record(row):
    from pathlib import Path
    root = Path(row["directory"])
    names = [str(x) for x in np.load(root / "element_names.npy", allow_pickle=False)]
    data = {k: np.load(root / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("coords", "element_ids", "mc", "cluster_instance",
                      *HEADS, *("valid_" + h for h in HEADS))}
    data["names"] = names
    return data


def global_summary(data):
    if getattr(data["names"], "table", None) is not None:
        # Record prepared by the range-file-free front end (codes in m/c, codebook in names).
        from microsegapt import spectrum
        return spectrum.summary(data)
    total = np.zeros(12, np.float64)
    for start in range(0, len(data["coords"]), 262144):
        end = start + 262144
        total += raw_tokens(data["element_ids"][start:end], data["names"],
                            data["mc"][start:end]).sum(0, dtype=np.float64)
    return (total / len(data["coords"])).astype(np.float32)


def training_crop(data, rng, maximum=32768, center_index=None):
    """Contiguous physical crop; never randomly thin the neighbor population.

    Large native solute specimens are cropped for the pilot. Their outer half
    is context only. Full specimen validation is available through tiled export;
    pilot validation uses reproducible crops with the same observation policy.
    """
    coords = np.asarray(data["coords"])
    if len(coords) <= maximum:
        rows = np.arange(len(coords))
        return rows, np.ones(len(rows), bool)
    center = coords[int(rng.integers(len(coords))) if center_index is None else center_index]
    squared = ((coords - center) ** 2).sum(1)
    rows = np.argpartition(squared, maximum - 1)[:maximum]
    rows = np.sort(rows)
    distances = squared[rows]
    core = distances <= np.quantile(distances, .5)
    return rows, core


def make_batch(data, rows, config, device, workers=1, rotation=None, summary=None, origin=None,
               neighbors_override=None, spatial_index=None):
    coords = np.asarray(data["coords"][rows], dtype=np.float32).copy()
    coords -= coords.mean(0) if origin is None else 0
    if rotation is not None:
        coords = coords @ rotation
    if getattr(config, "input_frontend", "range_file") == "range_file":
        tokens = raw_tokens(data["element_ids"][rows], data["names"], data["mc"][rows])
    else:
        from microsegapt import spectrum
        tokens = spectrum.tokens(data, rows)
    if spatial_index is None:
        structure = topology(coords, config, workers=workers, origin=origin,
                             neighbors_override=neighbors_override)
    else:
        if rotation is not None or origin is None:
            raise ValueError('Spatial cache requires unchanged coordinates and fixed origin')
        if neighbors_override is None:
            from microsegapt.model import atomic_neighbors
            neighbors_override = atomic_neighbors(coords, config.neighbors, workers)
        structure = spatial_index.select(rows, neighbors_override)
    batch=to_device(coords, tokens, structure, device, summary)
    if getattr(config, "physical_integration", "none") != "none":
        from clustering.universal.physical_integration import physical_structure
        # Anchor to the full input coordinate system, not this crop's mean/minimum.
        physical_coords = np.asarray(data["coords"][rows], dtype=np.float64)
        if rotation is not None:
            physical_coords = physical_coords @ np.asarray(rotation, dtype=np.float64)
        batch["physical_structure"] = physical_structure(physical_coords, config.physical_integration, device)
    batch["source_rows"]=torch.as_tensor(
        np.asarray(rows,dtype=np.int64),dtype=torch.long,device=device)
    if "adapter_local_map" in data:
        local_ids=np.asarray(data["element_ids"][rows],dtype=np.int64)
        adapter_ids=np.asarray(data["adapter_local_map"],dtype=np.int64)[local_ids]
        batch["adapter_species_ids"]=torch.as_tensor(
            adapter_ids,dtype=torch.long,device=device)
        batch["raw_mc"]=torch.as_tensor(
            np.asarray(data["mc"][rows]),dtype=torch.float32,device=device)
    return batch, structure


@torch.inference_mode()
def stream_predict(model, data, outputs, device, core_nm=16, halo_nm=None,
                   maximum_context=1000000, workers=8, reuse_neighbors=False, reuse_spatial=False, prediction_callback=None):
    """One prediction per original ion, with common grid origin and real halos.

    Output targets are preallocated numpy arrays/memmaps. No intermediate
    chemistry, ordering or neighbor feature file is created.

    A range-free checkpoint (config.input_frontend) identifies the ions from the mass
    spectrum alone, streams the identified ions and gives every background event the
    prediction of its nearest kept ion. Its prediction_callback receives original ion
    indices; background events never appear in a callback.
    """
    options = dict(core_nm=core_nm, halo_nm=halo_nm, maximum_context=maximum_context, workers=workers,
                   reuse_neighbors=reuse_neighbors, reuse_spatial=reuse_spatial)
    if getattr(model.config, "input_frontend", "range_file") == "range_file":
        return _stream_predict(model, data, outputs, device, prediction_callback=prediction_callback, **options)
    from microsegapt import spectrum
    started = time.perf_counter()
    record, keep = spectrum.inference_record(data)
    identification_seconds = time.perf_counter() - started
    if keep is None:
        stats = _stream_predict(model, record, outputs, device, prediction_callback=prediction_callback, **options)
    else:
        index = np.flatnonzero(keep)
        callback = None if prediction_callback is None else (
            lambda rows, core_rows, core_positions, prediction:
            prediction_callback(index[rows], index[core_rows], core_positions, prediction))
        kept = {name: np.empty(len(index), np.float32) for name in outputs}
        stats = _stream_predict(model, record, kept, device, prediction_callback=callback, **options)
        for name in outputs:
            outputs[name][:] = spectrum.fill_background(kept[name], data["coords"], keep, workers)
    stats.update(input_frontend=model.config.input_frontend, identification_seconds=identification_seconds,
                 network_ions=stats["ions"], ions=len(data["coords"]),
                 background_fraction=0. if keep is None else float(1 - keep.mean()))
    stats["total_seconds"] = time.perf_counter() - started
    stats["atoms_per_second"] = stats["ions"] / stats["total_seconds"]
    return stats


def _stream_predict(model, data, outputs, device, core_nm=16, halo_nm=None,
                    maximum_context=1000000, workers=8, reuse_neighbors=False, reuse_spatial=False, prediction_callback=None):
    started = time.perf_counter()
    coords = np.asarray(data["coords"], dtype=np.float32)
    config = model.config
    uses_knn = config.backbone == 'point_voxel'
    regional_support = 2 * config.voxel_nm * (2 ** config.levels)
    if config.coarse_attention:
        regional_support += config.voxel_nm * 2 ** config.levels
    minimum_halo = regional_support + (4.0 if config.regional_geometry else 0.)
    physical_support = {"none": 0., "fine": 2., "coordination": 4., "both": 4.}[
        getattr(config, "physical_integration", "none")]
    minimum_halo = max(minimum_halo, physical_support, float(getattr(model, "required_halo_nm", 0.)))
    halo = minimum_halo if halo_nm is None else halo_nm
    if halo < minimum_halo:
        raise ValueError(f"Halo must be at least {minimum_halo} nm for this spatial hierarchy")
    origin = coords.min(0).astype(np.float64)
    grid = np.floor((coords - origin) / core_nm).astype(np.int64)
    _, inverse = unique_cells(grid)
    order = np.argsort(inverse, kind="stable")
    cuts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1, len(coords)]
    tree = cKDTree(coords)
    graph = None
    graph_started = time.perf_counter()
    if reuse_neighbors and uses_knn:
        if len(coords) >= np.iinfo(np.int32).max:
            raise ValueError('Reusable int32 graph requires fewer than 2^31 ions')
        k = min(config.neighbors, len(coords) - 1)
        graph = np.empty((len(coords), config.neighbors), np.int32)
        for begin in range(0, len(coords), 131072):
            end = min(begin + 131072, len(coords))
            _, queried = tree.query(coords[begin:end], k=k + 1, workers=workers)
            valid = queried != np.arange(begin, end)[:, None]
            chosen = valid & (np.cumsum(valid, axis=1) <= k)
            neighbors = queried[chosen].reshape(end - begin, k)
            if k < config.neighbors:
                neighbors = np.pad(neighbors, ((0, 0), (0, config.neighbors - k)), mode='edge')
            graph[begin:end] = neighbors
        lookup = np.full(len(coords), -1, np.int32)
    graph_seconds = time.perf_counter() - graph_started
    spatial_started = time.perf_counter()
    spatial_index = None
    if reuse_spatial:
        from microsegapt.spatial import RawSpatialIndex
        spatial_index = RawSpatialIndex(coords, config, origin)
    spatial_seconds = time.perf_counter() - spatial_started
    summary = global_summary(data)
    prepare_seconds = time.perf_counter() - started
    stats = {"ions": len(coords), "tiles": 0, "maximum_context_ions": 0,
             "index_and_summary_seconds": prepare_seconds,
             "topology_seconds": 0., "network_seconds": 0., "write_seconds": 0.,
             "context_selection_seconds": 0., "feature_bank_created": False,
             "halo_nm": halo, "core_nm": core_nm}
    stats.update(reuse_neighbors=graph is not None, backbone=config.backbone,
                 atomic_knn_required=uses_knn, global_neighbor_seconds=graph_seconds,
                 evaluated_context_ions=0, maximum_context_budget=maximum_context,
                 graph_bytes=0 if graph is None else graph.nbytes)
    stats.update(reuse_spatial=spatial_index is not None, spatial_index_seconds=spatial_seconds,
                 spatial_index_bytes=0 if spatial_index is None else spatial_index.nbytes)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        stats["gpu_name"] = torch.cuda.get_device_name(device)
    else:
        stats["gpu_name"] = None

    def process(core_rows):
        t = time.perf_counter()
        lo, hi = coords[core_rows].min(0) - halo, coords[core_rows].max(0) + halo
        center = (lo + hi) / 2
        candidate = np.asarray(tree.query_ball_point(center, np.linalg.norm(hi - lo) / 2,
                                                     workers=workers), dtype=np.int64)
        selected = np.all((coords[candidate] >= lo) & (coords[candidate] <= hi), axis=1)
        rows = np.sort(candidate[selected])
        stats["context_selection_seconds"] += time.perf_counter() - t
        if len(rows) > maximum_context:
            if len(core_rows) < 2:
                raise MemoryError("Required physical halo exceeds context budget; increase budget")
            axis = np.argmax(np.ptp(coords[core_rows], axis=0))
            split = core_rows[np.argsort(coords[core_rows, axis])]
            process(split[:len(split) // 2])
            process(split[len(split) // 2:])
            return
        t = time.perf_counter()
        override, missing = None, None
        if not uses_knn:
            # Alternative networks do not consume atomic KNN during inference.
            override = np.arange(len(rows), dtype=np.int64)[:, None]
        if graph is not None:
            lookup[rows] = np.arange(len(rows), dtype=np.int32)
            override = lookup[graph[rows]]
            missing = (override < 0).any(1)
            # Only unused outer-context neighbors can be absent; validate below.
            override = np.where(override >= 0, override, np.arange(len(rows))[:, None])
            lookup[rows] = -1
        batch, structure = make_batch(data, rows, config, device, workers, summary=summary,
                                      origin=origin, neighbors_override=override, spatial_index=spatial_index)
        core_positions = np.searchsorted(rows, core_rows)
        if missing is not None and missing[core_positions].any():
            raise ValueError('Reusable graph core support missing; increase halo')
        # If a core atom's Kth neighbor lies inside its guaranteed halo, no
        # missing point outside the crop can be a nearer atomic neighbor.
        adjacent = structure["neighbors"][core_positions]
        d = np.linalg.norm(coords[rows[adjacent]] - coords[core_rows, None], axis=-1)
        if d.max(initial=0) >= halo:
            raise ValueError("Atomic neighbor support exceeds halo; rerun with larger halo")
        if config.regional_geometry and uses_knn:
            # Regional cells now consume atomic messages. Check KNN support
            # for every context atom that can affect the core's regional path.
            inner_lo = coords[core_rows].min(0) - regional_support
            inner_hi = coords[core_rows].max(0) + regional_support
            affected = np.flatnonzero(np.all((coords[rows] >= inner_lo) &
                                            (coords[rows] <= inner_hi), axis=1))
            if missing is not None and missing[affected].any():
                raise ValueError('Reusable regional graph support missing; increase halo')
            for offset in range(0, len(affected), 65536):
                indices = affected[offset:offset + 65536]
                distances = np.linalg.norm(coords[rows[structure['neighbors'][indices]]] -
                                           coords[rows[indices], None], axis=-1)
                if distances.max(initial=0) >= halo - regional_support:
                    raise ValueError('Regional atomic support exceeds halo; increase halo_nm')
        if device.type == "cuda":
            torch.cuda.synchronize()
        stats["topology_seconds"] += time.perf_counter() - t
        t = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=False):
            prediction = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        stats["network_seconds"] += time.perf_counter() - t
        t = time.perf_counter()
        for name in outputs:
            outputs[name][core_rows] = prediction[name][core_positions].float().sigmoid().cpu().numpy()
        if prediction_callback is not None:
            prediction_callback(rows, core_rows, core_positions, prediction)
        stats["write_seconds"] += time.perf_counter() - t
        stats["tiles"] += 1
        stats['evaluated_context_ions'] += len(rows)
        stats["maximum_context_ions"] = max(stats["maximum_context_ions"], len(rows))

    model.eval()
    for start, end in zip(cuts[:-1], cuts[1:]):
        process(order[start:end])
    stats["total_seconds"] = time.perf_counter() - started
    stats["atoms_per_second"] = len(coords) / stats["total_seconds"]
    stats["peak_gpu_allocated_bytes"] = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0)
    stats["peak_gpu_reserved_bytes"] = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0)
    return stats
