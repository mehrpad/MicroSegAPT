"""Label definition of the published model and the two Al-Mg-Si families.

Precipitate region: every ion of a population labelled as a phase is positive, whatever its
species. Solute-cluster membership: only the solute ions of a cluster population are positive.
Solute ions inside a precipitate are cluster negatives, and every ion of a precipitate or cluster
population carries a valid cluster label. A cluster has no phase interface, so interface labels
near cluster-only populations are removed. A cluster with fewer than five observed member ions
cannot be told apart from isolated solute and is left unsupervised.

``almgsi_mixed`` holds beta'' needles (precipitate) and Mg-Si co-clusters (cluster) with
overlapping apparent sizes; ``almgsi_preaged`` holds co-clusters only. Both use per-population
particle plans and cap mis-ranged and background ions moved into an element at 15% of its own
count.
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

DEFINITION = "precipitate_region_vs_solute_cluster_v3"
MIN_CLUSTER_SOLUTE = 5
ALMGSI_SEEDS = 60
ALMGSI_SYSTEMS = ("almgsi_mixed", "almgsi_preaged")


def relabel(arrays, legacy_phase):
    """Apply the label definition to the arrays of one record, given its population labels."""
    lp = np.asarray(legacy_phase)
    ph = arrays["phase"].astype(bool)
    cl = arrays["cluster"].astype(bool)
    vc = arrays["valid_cluster"].astype(bool)
    inst = arrays["cluster_instance"].copy()
    cluster_pops, phase_pops = [], []
    for p in np.unique(lp[lp > 0]):
        m = lp == p
        if (ph & m).any():
            cl[m] = False
            inst[m] = 0
            vc[m] = True
            phase_pops.append(m)
        elif (cl & m).any():
            vc[m] = True
            cluster_pops.append(m)
    boundary = arrays["boundary"].astype(bool)
    if cluster_pops and boundary.any():
        xyz = arrays["coords"]
        near_c = np.isfinite(cKDTree(xyz[np.any(cluster_pops, axis=0)]).query(
            xyz[boundary], distance_upper_bound=0.8)[0])
        near_p = (np.isfinite(cKDTree(xyz[np.any(phase_pops, axis=0)]).query(
            xyz[boundary], distance_upper_bound=0.8)[0]) if phase_pops else np.zeros_like(near_c))
        arrays["boundary"] = arrays["boundary"].copy()
        arrays["boundary"][np.flatnonzero(boundary)[near_c & ~near_p]] = 0
    for i in np.unique(inst[cl]):
        members = cl & (inst == i)
        if members.sum() < MIN_CLUSTER_SOLUTE:
            vc[members] = False
            cl[members] = False
    arrays["cluster"] = cl.astype(np.uint8)
    arrays["valid_cluster"] = vc.astype(np.uint8)
    arrays["cluster_instance"] = np.where(cl, inst, 0).astype(np.int32)
    return arrays


def _beta_plan(rng, cfg):
    """Peak-aged beta'' needles: 1-3 per tip, 2-3.5 nm across, up to the tip size long; a quarter short."""
    out = []
    for _ in range(int(rng.integers(1, 4))):
        rc = float(rng.uniform(2.3, 4.2))
        if rng.random() < 0.25:  # short, thin needle: overlaps co-cluster sizes
            rc, half = float(rng.uniform(1.8, 2.6)), float(rng.uniform(3.5, 7.0))
        else:
            half = float(rng.uniform(10.0, cfg.k0 - 4.0))
        out.append((half, (rc / half, rc / half * float(rng.uniform(0.8, 1.25)), 1.0)))
    return out


def _cocluster_plan(count):
    def plan(rng, cfg):
        lo, hi = count
        return [(float(np.exp(rng.uniform(np.log(1.3), np.log(3.3)))),
                 tuple(float(x) for x in rng.uniform(0.8, 1.25, 3))) for _ in range(int(rng.integers(lo, hi + 1)))]
    return plan


def register(bank):
    PhaseSpec = bank.PhaseSpec
    beta = PhaseSpec("comp_cluster", 1, other={"Mg": .40, "Si": .32, "Al": .26, "Cu": .02},
                     solute="Si", solute_frac=0.0, interface_scale=0.8, particle_plan=_beta_plan)
    co = PhaseSpec("comp_cluster", 2, other={"Al": .62, "Mg": .19, "Si": .19},
                   solute="Si", solute_frac=0.0, interface_scale=1.6, particle_plan=_cocluster_plan((8, 20)))
    base = dict(lattice="fcc", a_nm=0.405, elements=["Al", "Mg", "Si", "Cu", "Fe"],
                matrix={"Al": .9845, "Mg": .0065, "Si": .0075, "Cu": .0005, "Fe": .001},
                material_class="aluminum_alloy")
    # Co-clusters first, so a needle overwrites any co-cluster it intersects (identity wins).
    bank.SYSTEMS["almgsi_mixed"] = bank.AlloySystem(name="almgsi_mixed", phases=[co, beta], **base)
    bank.SYSTEMS["almgsi_preaged"] = bank.AlloySystem(
        name="almgsi_preaged", phases=[replace(co, label=1, particle_plan=_cocluster_plan((10, 24)))], **base)


def _pair(bank, system, index):
    seed = 900_000 + index
    rng = np.random.default_rng([seed, 31])
    cfg = bank.SynthConfig.sample(seed, negative_prob=0.12, force_all_phases=True)
    cfg = replace(cfg, k0=int(rng.integers(18, 25)), interface_lu=(0.30, 0.55, 0.90, 1.60, 2.80)[index % 5])
    cfg = bank.real_anchored_reconstruction_config(cfg, seed=seed, recoverable_bias=False)
    cfg = replace(cfg, pair_seed=seed, target_prevalence=-1.0, degradation_view="degraded", swap_inflow_cap=0.15)
    cfg = bank._mass_config(cfg, None)
    degraded = bank.make_dataset(system, cfg=cfg, force_all_phases=True)
    clean = bank.make_dataset(system, cfg=bank.clean_reconstruction_config(cfg), force_all_phases=True)
    for view, item in (("clean", clean), ("degraded", degraded)):
        item[-1].update(bank_schema_version=4, pair_index=int(seed), pair_seed=int(seed), rare_event_role="",
                        rare_size_regime="", selected_phase_labels=[],
                        retained_positive_atoms=int(np.count_nonzero(item[2] > 0)), degradation_view=view,
                        requested_prevalence=None, achieved_prevalence=float((item[2] > 0).mean()))
    return clean, degraded


def almgsi(output, write, record_arrays, modules, seeds=None):
    """Records of the two Al-Mg-Si families (60 latent specimens each, clean and degraded views)."""
    bank, umb = modules
    register(bank)
    roles_of = {"almgsi_mixed": ({1: (umb.ROLE_PHASE,), 2: (umb.ROLE_CLUSTER,)}, {2: ("Mg", "Si")}),
                "almgsi_preaged": ({1: (umb.ROLE_CLUSTER,)}, {1: ("Mg", "Si")})}
    for system in ALMGSI_SYSTEMS:
        roles, solutes = roles_of[system]
        recipe = umb.UnifiedMicrostructureRecipe(profile_id=system, system=system, phase_roles=roles,
                                                 cluster_solutes=solutes)
        for seed in (range(ALMGSI_SEEDS) if seeds is None else seeds):
            split = "validation" if seed % 10 == 7 else "test" if seed % 10 == 9 else "train"
            started = time.perf_counter()
            clean, degraded = _pair(bank, system, seed)
            for view, legacy in (("clean", clean), ("degraded", degraded)):
                sample = umb._sample_from_legacy(legacy, recipe, attempt=0, effective_seed=seed)
                arrays = record_arrays(sample, list(bank.SYSTEMS[system].elements))
                yield write(output, f"{system}_{seed:03d}_{view}", arrays, dict(
                    split=split, family=f"pilot/{system}", native_domain="synthetic",
                    group=f"pilot/{system}/{seed}", generator_seed=900_000 + seed, paired_view=view,
                    generator_system=system, target_prevalence=None,
                    achieved_prevalence=float(legacy[-1]["achieved_prevalence"]),
                    phase_roles={str(k): list(v) for k, v in roles.items()},
                    generator="microsegapt.synthetic.current",
                    annotation_provenance="simulator ground truth of microsegapt.synthetic"))
            print(f"{system} {seed:03d} [{time.perf_counter() - started:.1f}s]", flush=True)
