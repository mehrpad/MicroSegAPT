"""Generate the synthetic families of the MicroSegAPT training bank.

Each latent specimen is drawn once and observed twice: a ``clean`` view without
reconstruction artefacts and a ``degraded`` view with field-evaporation and detector
artefacts. Some families add matched controls of the same specimen. Every view and
control of one latent specimen shares a seed, a group and a data split (60/20/20 by
pair index), so no specimen crosses splits.

The published bank holds 1,578 synthetic records in 41 families:

========  ===========  =========  =====  =======  =========
prefix    generator    base seed  pairs  records  families
========  ===========  =========  =====  =======  =========
legacy    frozen       5,400,000  12     648      16
v109      frozen       10,900,000 15     180      6
v110      frozen       11,000,000 15     330      11
v120      current      12,000,000 15     180      6
almgsi    current      900,000    60     240      2
========  ===========  =========  =====  =======  =========

Every record carries the labels of ``region_labels`` (precipitate region versus solute-cluster
membership).

Usage::

    microsegapt-generate-bank --output synthetic_bank                 # all 1,578 records
    microsegapt-generate-bank --output test --prefix v120 --pairs 0 1 # a subset
    microsegapt-generate-bank --output new --system a718 --target 0.1 --seeds 1 2 3
    microsegapt-generate-bank --output new --system fecr --roles cluster --target 0.05 --seeds 1

The output folder holds one NPZ per record and ``sources.json``; then run
``microsegapt-prepare-bank --manifest <output>/sources.json --output training_bank``.
Generation runs on the CPU. The published records were regenerated with this module and
compared array by array (see ``configs/synthetic_bank.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import region_labels

FROZEN, CURRENT = "frozen_20261020", "current"
PREFIXES = {
    # prefix: (generator, base seed, pairs)
    "legacy": (FROZEN, 5_400_000, 12),
    "v109": (FROZEN, 10_900_000, 15),
    "v110": (FROZEN, 11_000_000, 15),
    "v120": (CURRENT, 12_000_000, 15),
}
HEADS = (("phase", "phase", "valid_phase"),
         ("ordering", "ordering", "valid_ordering"),
         ("cluster", "solute_cluster", "valid_cluster"),
         ("boundary", "phase_interface", "valid_phase_interface"))


def _modules(version):
    if version == FROZEN:
        from .frozen_20261020 import bank, unified_microstructure_bank as umb
    elif version == CURRENT:
        from .current import bank, unified_microstructure_bank as umb
    else:
        raise ValueError(f"Unknown generator version {version!r}")
    return bank, umb


def split_for_pair(pair_index, pairs):
    """Group-level 60/20/20 split by pair index, shared by every view and control of a pair."""
    if not 0 <= int(pair_index) < int(pairs):
        raise ValueError("pair index outside the family")
    if pairs < 5:
        return "test" if pair_index == pairs - 1 else "train"
    train_end = max(1, int(round(0.60 * pairs)))
    validation_end = max(train_end + 1, int(round(0.80 * pairs)))
    if pair_index < train_end:
        return "train"
    return "validation" if pair_index < min(validation_end, pairs) else "test"


def _register(version):
    """Add the derived alloy systems of the V109, V110 and V120 families to SYSTEMS."""
    bank, _ = _modules(version)
    PhaseSpec, SYSTEMS = bank.PhaseSpec, bank.SYSTEMS
    if version == FROZEN:
        source = SYSTEMS["superalloy_gamma"]
        common = {"Ni": .52, "Cr": .17, "Co": .17, "Al": .04, "Ti": .03, "W": .03, "Mo": .04}
        SYSTEMS["v109_co_ni_weak"] = replace(
            source, name="v109_co_ni_weak", matrix=common,
            phases=[PhaseSpec("L12", 1,
                              corner={"Al": .16, "Ti": .12, "Ni": .55, "Co": .10, "Cr": .07},
                              other={"Ni": .53, "Cr": .16, "Co": .18, "Al": .05,
                                     "Ti": .03, "W": .02, "Mo": .03})])
        SYSTEMS["v109_co_ni_reversed"] = replace(
            source, name="v109_co_ni_reversed", matrix=common,
            phases=[PhaseSpec("L12", 1,
                              corner={"Co": .50, "Ni": .28, "Cr": .14, "Al": .05, "Ti": .03},
                              other={"Co": .58, "Ni": .20, "Cr": .15, "Al": .025,
                                     "Ti": .015, "W": .015, "Mo": .02})])
        bcc = SYSTEMS["r56_06773_twophase"]
        SYSTEMS["v110_bcc_dual_strong"] = replace(
            bcc, name="v110_bcc_dual_strong",
            matrix={"Cr": .54, "Ni": .43, "Al": .025, "Mo": .005},
            phases=[PhaseSpec("dual_phase", 1, other={"Cr": .93, "Ni": .035, "Al": .008, "Mo": .027})])
        SYSTEMS["v110_bcc_dual_weak"] = replace(
            bcc, name="v110_bcc_dual_weak",
            matrix={"Cr": .62, "Ni": .34, "Al": .025, "Mo": .015},
            phases=[PhaseSpec("dual_phase", 1, other={"Cr": .76, "Ni": .20, "Al": .020, "Mo": .020})])
        # The reversed partition prevents a rule such as "high Cr means phase".
        SYSTEMS["v110_bcc_dual_reversed"] = replace(
            bcc, name="v110_bcc_dual_reversed",
            matrix={"Cr": .86, "Ni": .10, "Al": .015, "Mo": .025},
            phases=[PhaseSpec("dual_phase", 1, other={"Cr": .56, "Ni": .40, "Al": .025, "Mo": .015})])
    else:
        co = SYSTEMS["co_superalloy_l12"]
        elements = ["Co", "Ni", "Cr", "Al", "Ti", "W", "Ta"]
        SYSTEMS["v120_co_base_strong"] = replace(
            co, name="v120_co_base_strong", elements=elements,
            matrix={"Co": .50, "Ni": .24, "Cr": .19, "Al": .03, "Ti": .01, "W": .02, "Ta": .01},
            phases=[PhaseSpec("L12", 1, corner={"Al": .40, "Ti": .25, "W": .22, "Ta": .05, "Co": .08},
                              other={"Co": .52, "Ni": .40, "Cr": .06, "W": .02})])
        SYSTEMS["v120_co_base_weak"] = replace(
            co, name="v120_co_base_weak", elements=elements,
            matrix={"Co": .48, "Ni": .27, "Cr": .16, "Al": .04, "Ti": .02, "W": .02, "Ta": .01},
            phases=[PhaseSpec("L12", 1, corner={"Al": .22, "Ti": .12, "W": .10, "Co": .34, "Ni": .22},
                              other={"Co": .50, "Ni": .32, "Cr": .14, "W": .02, "Al": .02})])
        bcc = SYSTEMS["r56_06773_twophase"]
        SYSTEMS["v120_nial_cr_strong"] = replace(
            bcc, name="v120_nial_cr_strong", elements=["Ni", "Al", "Cr", "Mo"],
            matrix={"Ni": .47, "Al": .46, "Cr": .06, "Mo": .01},
            phases=[PhaseSpec("dual_phase", 1, other={"Cr": .86, "Mo": .09, "Ni": .03, "Al": .02})])
        SYSTEMS["v120_nial_cr_weak"] = replace(
            bcc, name="v120_nial_cr_weak", elements=["Ni", "Al", "Cr", "Mo"],
            matrix={"Ni": .44, "Al": .42, "Cr": .12, "Mo": .02},
            phases=[PhaseSpec("dual_phase", 1, other={"Cr": .70, "Mo": .08, "Ni": .12, "Al": .10})])


def _focused_profiles(prefix):
    """(profile, system, phase roles, target precipitate fraction, ordering label valid)."""
    from .frozen_20261020.unified_microstructure_bank import ROLE_ORDERING, ROLE_PHASE
    ordered, phase_only = {1: (ROLE_PHASE, ROLE_ORDERING)}, {1: (ROLE_PHASE,)}
    v109 = (
        # Same pair seed across the three Co/Ni chemistries: geometry fixed, partitioning varied.
        ("co_ni_strong", "superalloy_gamma", ordered, 0.08, True),
        ("co_ni_weak", "v109_co_ni_weak", ordered, 0.08, True),
        ("co_ni_reversed_control", "v109_co_ni_reversed", ordered, 0.08, True),
        ("co_ni_high_fraction", "superalloy_gamma", ordered, 0.30, True),
        ("co_ni_connected_morphology", "superalloy_gamma", ordered, 0.22, True),
        ("a718_gamma_prime_double_prime", "a718",
         {1: (ROLE_PHASE, ROLE_ORDERING), 2: (ROLE_PHASE, ROLE_ORDERING)}, 0.06, True),
    )
    if prefix == "v109":
        return v109
    if prefix == "v110":
        return v109 + (
            ("bcc_dual_partition_strong", "v110_bcc_dual_strong", phase_only, 0.37, True),
            ("bcc_dual_partition_weak", "v110_bcc_dual_weak", phase_only, 0.37, True),
            ("bcc_dual_partition_reversed", "v110_bcc_dual_reversed", phase_only, 0.37, True),
            ("bcc_dual_partition_high_fraction", "v110_bcc_dual_strong", phase_only, 0.55, True),
            ("hcp_dual_partition", "tialv_dual", phase_only, 0.38, True),
        )
    if prefix == "v120":
        return (
            ("co_base_strong", "v120_co_base_strong", ordered, 0.15, True),
            ("co_base_high_fraction", "v120_co_base_strong", ordered, 0.45, True),
            ("co_base_connected", "v120_co_base_strong", ordered, 0.30, True),
            ("co_base_weak", "v120_co_base_weak", ordered, 0.30, True),
            # dual_phase samples its own second-phase fraction (target -1). The generator cannot
            # order a matrix, so the B2 ordering of NiAl is unlabelled: ordering is marked invalid.
            ("nial_cr_strong", "v120_nial_cr_strong", phase_only, -1.0, False),
            ("nial_cr_weak", "v120_nial_cr_weak", phase_only, -1.0, False),
        )
    raise ValueError(prefix)


def profiles(prefix):
    if prefix == "legacy":
        _, umb = _modules(FROZEN)
        return tuple(umb.PROFILE_ORDER)
    return tuple(p[0] for p in _focused_profiles(prefix))


def samples(prefix, profile, pair):
    """Yield (record key, sample, split, metadata) of one latent pair of a published family."""
    version, base_seed, pairs = PREFIXES[prefix]
    bank, umb = _modules(version)
    split = split_for_pair(pair, pairs)
    group = f"{profile}_pair_{pair:03d}"
    if prefix == "legacy":
        recipe = umb.UNIFIED_MICROSTRUCTURE_RECIPES[profile]
        seed = base_seed + umb.PROFILE_ORDER.index(profile) * 100_000 + pair
        for view, primary in umb.make_microstructure_pair(profile, seed=seed, k0=9, difficulty=1.0).items():
            variants = [("primary", primary)]
            if recipe.matched_segregation_control:
                variants.append(("segregation_shuffled", umb.make_segregation_shuffled_control(
                    primary, seed=seed + 61_000_013 + int(view == "degraded"))))
            if recipe.strong_defect:
                variants.append(("defect_elastic", umb.make_defect_elastic_control(primary)))
            if recipe.matched_defect_control:
                variants.append(("defect_off", umb.make_defect_off_control(primary)))
            for variant, sample in variants:
                suffix = view if variant == "primary" else f"{view}_{variant}"
                yield (f"{prefix}__microstructure_{profile}_{pair:03d}_{suffix}", sample, split,
                       dict(group=f"{prefix}/{group}", geometry_group=f"{prefix}/seed/{seed}",
                            generator_seed=seed, paired_view=view, control=variant,
                            generator_system=recipe.system, ordering_label_valid=True))
        return
    _register(version)
    table = {p[0]: p for p in _focused_profiles(prefix)}
    _, system, roles, target, ordering_valid = table[profile]
    recipe = umb.UnifiedMicrostructureRecipe(profile_id=profile, system=system, phase_roles=roles,
                                             cluster_solutes={})
    seed = base_seed + pair
    clean, degraded = bank.make_prevalence_pair(system, seed, target_prevalence=target,
                                                force_all_phases=True,
                                                degradation_profile="real_anchored",
                                                interface_strata=True)
    for view, legacy in (("clean", clean), ("degraded", degraded)):
        sample = umb._sample_from_legacy(legacy, recipe, attempt=0, effective_seed=seed)
        yield (f"{prefix}__microstructure_{profile}_{pair:03d}_{view}", sample, split,
               dict(group=f"{prefix}/{group}", geometry_group=f"{prefix}/seed/{seed}",
                    generator_seed=seed, paired_view=view, control="primary",
                    generator_system=system, target_prevalence=target,
                    ordering_label_valid=ordering_valid))


def record_arrays(sample, elements, ordering_valid=True):
    """The aligned training arrays of one sample, with the dtypes of the published bank."""
    coords, element_ids, _, mc = sample.legacy[:4]
    targets = sample.targets.as_dict()
    arrays = {"coords": np.asarray(coords, np.float32),
              "element_ids": np.asarray(element_ids, np.int16),
              "element_names": np.asarray(elements, dtype="U32"),
              "mc": np.asarray(mc, np.float32)}
    for head, label, valid in HEADS:
        arrays[head] = np.asarray(targets["label_" + label], np.uint8)
        arrays["valid_" + head] = np.asarray(targets[valid], np.uint8)
    if not ordering_valid:
        arrays["valid_ordering"] = np.zeros_like(arrays["valid_ordering"])
    arrays["cluster_instance"] = np.asarray(targets["cluster_instance_id"], np.int32)
    n = len(arrays["coords"])
    if any(len(v) != n for k, v in arrays.items() if k != "element_names"):
        raise ValueError("Generator returned unaligned arrays")
    return region_labels.relabel(arrays, sample.legacy[2])


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(arrays, folder):
    """Names of arrays that differ in value or dtype from a published record folder."""
    folder = Path(folder)
    if not (folder / "coords.npy").exists():
        return ["record missing"]
    stored = {p.stem for p in folder.glob("*.npy")}
    differing = sorted(stored ^ set(arrays))
    for name in sorted(stored & set(arrays)):
        reference = np.load(folder / f"{name}.npy", allow_pickle=False)
        if reference.dtype != arrays[name].dtype or not np.array_equal(reference, arrays[name]):
            differing.append(name)
    return differing


REFERENCE = None


def _write(output, key, arrays, row):
    if REFERENCE is not None:
        row = dict(row, reference_differences=compare(arrays, REFERENCE / key))
    path = output / "records" / f"{key}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return dict(row, key=key, path=str(path.relative_to(output)).replace(os.sep, "/"),
                sha256=_sha256(path), ions=int(len(arrays["coords"])),
                phase_fraction=float(arrays["phase"].mean()))


def _published(prefix, profile_filter, pair_filter, output):
    bank, _ = _modules(PREFIXES[prefix][0])
    for profile in profiles(prefix):
        if profile_filter and profile not in profile_filter:
            continue
        for pair in range(PREFIXES[prefix][2]):
            if pair_filter is not None and pair not in pair_filter:
                continue
            started = time.perf_counter()
            for key, sample, split, meta in samples(prefix, profile, pair):
                elements = list(bank.SYSTEMS[meta["generator_system"]].elements)
                arrays = record_arrays(sample, elements, meta["ordering_label_valid"])
                yield _write(output, key, arrays, dict(
                    meta, split=split, family=f"{prefix}/{profile}", native_domain="synthetic",
                    generator=f"microsegapt.synthetic.{PREFIXES[prefix][0]}",
                    annotation_provenance="simulator ground truth of microsegapt.synthetic"))
            print(f"{prefix}/{profile} pair {pair:03d} [{time.perf_counter() - started:.1f}s]", flush=True)


ORDERED_KINDS = ("L12", "D022", "L10", "B2", "D03")


def _custom(system, seeds, target, output, roles=None, cluster_solutes=None):
    """New specimens of any system of the current generator, all assigned to the train split.

    Every second-phase population receives the given roles (phase, ordering, cluster). Without
    roles, ordered kinds are labelled phase and ordering, struct_domain ordering only, and all
    other kinds phase only. Roles are a scientific choice: check them for each system."""
    bank, umb = _modules(CURRENT)
    _register(CURRENT)
    phases = bank.SYSTEMS[system].phases
    names = {"phase": umb.ROLE_PHASE, "ordering": umb.ROLE_ORDERING, "cluster": umb.ROLE_CLUSTER}
    if roles:
        roles = {phase.label: tuple(names[r] for r in roles) for phase in phases}
    else:
        roles = {phase.label: ((umb.ROLE_PHASE, umb.ROLE_ORDERING) if phase.kind in ORDERED_KINDS
                               else (umb.ROLE_ORDERING,) if phase.kind == "struct_domain"
                               else (umb.ROLE_PHASE,)) for phase in phases}
    solutes = {}
    for phase in phases:
        if umb.ROLE_CLUSTER in roles[phase.label]:
            solutes[phase.label] = tuple(cluster_solutes or ((phase.solute,) if phase.solute else ()))
            if not solutes[phase.label]:
                raise ValueError(f"{system}: give --cluster-solutes for the cluster role of phase {phase.label}")
    recipe = umb.UnifiedMicrostructureRecipe(profile_id=system, system=system, phase_roles=roles,
                                             cluster_solutes=solutes)
    for seed in seeds:
        clean, degraded = bank.make_prevalence_pair(system, seed, target_prevalence=target,
                                                    force_all_phases=True,
                                                    degradation_profile="real_anchored",
                                                    interface_strata=True)
        for view, legacy in (("clean", clean), ("degraded", degraded)):
            sample = umb._sample_from_legacy(legacy, recipe, attempt=0, effective_seed=seed)
            arrays = record_arrays(sample, list(bank.SYSTEMS[system].elements))
            yield _write(output, f"{system}_{seed}_{view}", arrays, dict(
                split="train", family=f"custom/{system}", native_domain="synthetic",
                group=f"custom/{system}/{seed}", generator_seed=seed, paired_view=view,
                generator_system=system, target_prevalence=target,
                phase_roles={str(k): list(v) for k, v in roles.items()},
                generator=f"microsegapt.synthetic.{CURRENT}",
                annotation_provenance="simulator ground truth of microsegapt.synthetic"))
        print(f"{system} seed {seed}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", nargs="*", choices=(*PREFIXES, "almgsi"),
                        help="published family groups (default: all)")
    parser.add_argument("--profile", nargs="*", help="only these families, e.g. co_base_strong")
    parser.add_argument("--pairs", nargs="*", type=int, help="only these pair indices")
    parser.add_argument("--system", help="generate new specimens of this alloy system instead")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0], help="seeds of new specimens (with --system)")
    parser.add_argument("--roles", nargs="*", choices=("phase", "ordering", "cluster"),
                        help="labels of the second-phase regions of new specimens (default: by phase kind)")
    parser.add_argument("--cluster-solutes", nargs="*",
                        help="solute species of clusters (with --roles cluster; default: the phase's solute)")
    parser.add_argument("--target", type=float, default=0.1,
                        help="precipitate fraction of new specimens; -1 lets dual-phase systems sample it")
    parser.add_argument("--reference", type=Path,
                        help="published training bank: compare every generated record with it")
    parser.add_argument("--list-systems", action="store_true")
    args = parser.parse_args(argv)
    global REFERENCE
    REFERENCE = args.reference
    if args.list_systems:
        bank, _ = _modules(CURRENT)
        _register(CURRENT)
        for name, system in sorted(bank.SYSTEMS.items()):
            print(f"{name:32s} {system.lattice:4s} {' '.join(system.elements)}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    if args.system:
        rows = list(_custom(args.system, args.seeds, args.target, args.output, args.roles,
                            args.cluster_solutes))
    else:
        rows = []
        for prefix in (args.prefix or (*PREFIXES, "almgsi")):
            if prefix == "almgsi":
                _register(CURRENT)
                rows += region_labels.almgsi(args.output, _write, record_arrays, _modules(CURRENT), args.pairs)
            else:
                rows += _published(prefix, args.profile, args.pairs, args.output)
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate record keys")
    splits = {}
    for row in rows:
        if splits.setdefault(row["group"], row["split"]) != row["split"]:
            raise RuntimeError(f"Group {row['group']} crosses data splits")
    (args.output / "sources.json").write_text(json.dumps(dict(records=rows), indent=1) + "\n")
    print(f"Wrote {len(rows)} records and {args.output / 'sources.json'}")
    if args.reference is not None:
        failed = [row["key"] for row in rows if row["reference_differences"]]
        print(f"Reference comparison: {len(rows) - len(failed)} of {len(rows)} records identical")
        for key in failed:
            print("DIFFERS", key, next(r["reference_differences"] for r in rows if r["key"] == key))
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
