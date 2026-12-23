"""Independent multi-label targets for the experimental unified PhaseAPT model.

The publication generator deliberately keeps a single ``phase_id`` field because
it predates the unified experiment.  This module is a backward-compatible overlay:
it derives three *independent* per-ion targets from an explicit phase-role recipe
after the legacy generator has applied detector loss, cropping and permutation.
Consequently, the new arrays are aligned without changing the stable 12-item
``make_dataset`` return contract.

The three labels are not mutually exclusive.  An observed ion may be inside a
precipitate, chemically ordered and a member of a solute-rich cluster at the same
time.  Missing/irrelevant labels are represented by validity masks rather than by
silently treating them as negatives.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from .bank import SynthConfig, clean_reconstruction_config, make_dataset


ROLE_PRECIPITATE = "precipitate"
ROLE_ORDERING = "ordering"
ROLE_CLUSTER = "solute_cluster"
VALID_ROLES = frozenset((ROLE_PRECIPITATE, ROLE_ORDERING, ROLE_CLUSTER))
FACTORIAL_PILOT_LIMITATION = (
    "The eight primary P/O/C profiles use different legacy alloy systems because "
    "the legacy phase_id field is single-valued. Matched ordering-preserved versus "
    "composition-preserving shuffled siblings and pure-cluster versus globally "
    "composition-shuffled siblings break the strongest ordering and clustering "
    "shortcuts, but do not realize all eight physical states within one chemistry."
)


@dataclass(frozen=True)
class UnifiedRecipe:
    """Explicit physical meaning assigned to the legacy phase populations."""

    profile_id: str
    system: str
    phase_roles: Mapping[int, tuple[str, ...]]
    cluster_solutes: Mapping[int, tuple[str, ...]]

    @property
    def state(self) -> tuple[int, int, int]:
        roles = {role for values in self.phase_roles.values() for role in values}
        return (
            int(ROLE_PRECIPITATE in roles),
            int(ROLE_ORDERING in roles),
            int(ROLE_CLUSTER in roles),
        )


# One explicit profile for every specimen-level P/O/C combination.  The mapping
# is intentionally not inferred from ``PhaseSpec.kind``: a compositional object
# can represent either a precipitate or a diffuse solute cluster depending on the
# declared scientific task.
UNIFIED_FACTORIAL_RECIPES: dict[str, UnifiedRecipe] = {
    "000": UnifiedRecipe("000", "negative", {}, {0: ("Cr",)}),
    "100": UnifiedRecipe(
        "100", "comp_only", {1: (ROLE_PRECIPITATE,)}, {0: ("Cr",)}),
    "010": UnifiedRecipe(
        "010", "struct_only", {1: (ROLE_ORDERING,)}, {0: ("Cr",)}),
    "001": UnifiedRecipe(
        "001", "fecr", {1: (ROLE_CLUSTER,)}, {1: ("Cr",)}),
    "110": UnifiedRecipe(
        "110", "nimonic90", {1: (ROLE_PRECIPITATE, ROLE_ORDERING)},
        {0: ("Al", "Ti")}),
    "101": UnifiedRecipe(
        "101", "al6060", {1: (ROLE_PRECIPITATE, ROLE_CLUSTER)},
        {1: ("Mg", "Si")}),
    "011": UnifiedRecipe(
        "011", "softmag_fesinbbcu",
        {1: (ROLE_CLUSTER,), 2: (ROLE_ORDERING, ROLE_CLUSTER)},
        {1: ("Cu",), 2: ("Si",)}),
    "111": UnifiedRecipe(
        "111", "a718",
        {
            1: (ROLE_PRECIPITATE, ROLE_ORDERING, ROLE_CLUSTER),
            2: (ROLE_PRECIPITATE, ROLE_ORDERING, ROLE_CLUSTER),
        },
        {1: ("Al", "Ti"), 2: ("Nb", "Ti")}),
}


@dataclass(frozen=True)
class UnifiedTargets:
    precipitate: np.ndarray
    ordering: np.ndarray
    solute_cluster: np.ndarray
    cluster_instance_id: np.ndarray
    valid_precipitate: np.ndarray
    valid_ordering: np.ndarray
    valid_cluster: np.ndarray
    cluster_candidate: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "label_precipitate": self.precipitate,
            "label_ordering": self.ordering,
            "label_solute_cluster": self.solute_cluster,
            "cluster_instance_id": self.cluster_instance_id,
            "valid_precipitate": self.valid_precipitate,
            "valid_ordering": self.valid_ordering,
            "valid_cluster": self.valid_cluster,
            "cluster_candidate": self.cluster_candidate,
        }


@dataclass(frozen=True)
class UnifiedSample:
    legacy: tuple
    targets: UnifiedTargets
    metadata: dict


def _normalise_recipe(recipe: UnifiedRecipe) -> None:
    for phase_id, roles in recipe.phase_roles.items():
        if int(phase_id) <= 0:
            raise ValueError("unified phase-role ids must be positive")
        unknown = set(roles).difference(VALID_ROLES)
        if unknown:
            raise ValueError(f"unknown unified roles for phase {phase_id}: {sorted(unknown)}")
        if ROLE_CLUSTER in roles and int(phase_id) not in recipe.cluster_solutes:
            raise ValueError(f"cluster phase {phase_id} has no declared ranged solute")


def derive_unified_targets(
    legacy: tuple,
    recipe: UnifiedRecipe,
    *,
    phase_override: np.ndarray | None = None,
    instance_override: np.ndarray | None = None,
) -> UnifiedTargets:
    """Derive aligned P/O/C labels from an already-degraded legacy sample.

    ``valid_cluster`` is restricted to the explicitly ranged solute candidates.
    Solvent ions are undefined for the solute-density route, rather than millions
    of easy negatives.  Synthetic precipitate and ordering masks are fully known,
    therefore their validity masks cover every observed ion, including null tips.
    """

    _normalise_recipe(recipe)
    coords, element_ids, legacy_phase, _, legacy_instance = legacy[:5]
    phase_id = np.asarray(legacy_phase if phase_override is None else phase_override)
    instance = np.asarray(
        legacy_instance if instance_override is None else instance_override)
    element_ids = np.asarray(element_ids, dtype=np.int64)
    n = int(len(coords))
    if phase_id.shape != (n,) or instance.shape != (n,) or element_ids.shape != (n,):
        raise ValueError("legacy phase, instance and element arrays must align with coordinates")

    element_names = tuple(str(value) for value in legacy[-1].get("elements", ()))
    if not element_names:
        # ``make_dataset`` metadata historically omitted the explicit list.  The
        # registry is authoritative and is used only to translate declared element
        # symbols to the generated local integer ids.
        from .bank import SYSTEMS

        element_names = tuple(SYSTEMS[recipe.system].elements)
    element_lookup = {name: index for index, name in enumerate(element_names)}

    precipitate = np.zeros(n, dtype=bool)
    ordering = np.zeros(n, dtype=bool)
    solute_cluster = np.zeros(n, dtype=bool)
    cluster_candidate = np.zeros(n, dtype=bool)
    cluster_instance = np.zeros(n, dtype=np.int32)

    for population, roles in recipe.phase_roles.items():
        population_mask = phase_id == int(population)
        if ROLE_PRECIPITATE in roles:
            precipitate |= population_mask
        if ROLE_ORDERING in roles:
            ordering |= population_mask
        if ROLE_CLUSTER in roles:
            symbols = recipe.cluster_solutes[int(population)]
            missing = [symbol for symbol in symbols if symbol not in element_lookup]
            if missing:
                raise ValueError(
                    f"{recipe.system} unified cluster solutes are absent: {missing}")
            ids = np.asarray([element_lookup[symbol] for symbol in symbols], dtype=np.int64)
            candidate = np.isin(element_ids, ids)
            cluster_candidate |= candidate
            member = population_mask & candidate
            solute_cluster |= member
            # Legacy instances are -1 outside and zero-based inside.  The unified
            # public contract uses 0 for non-member and positive ids for instances.
            cluster_instance[member] = np.asarray(instance[member], dtype=np.int32) + 1

    # Explicit negative cluster controls still need a physically defined candidate
    # population.  Reuse every solute declared anywhere in the recipe, if present.
    declared = sorted({symbol for values in recipe.cluster_solutes.values() for symbol in values})
    if declared and not cluster_candidate.any():
        ids = [element_lookup[symbol] for symbol in declared if symbol in element_lookup]
        cluster_candidate = np.isin(element_ids, np.asarray(ids, dtype=np.int64))

    targets = UnifiedTargets(
        precipitate=precipitate.astype(np.uint8),
        ordering=ordering.astype(np.uint8),
        solute_cluster=solute_cluster.astype(np.uint8),
        cluster_instance_id=cluster_instance,
        valid_precipitate=np.ones(n, dtype=np.uint8),
        valid_ordering=np.ones(n, dtype=np.uint8),
        valid_cluster=cluster_candidate.astype(np.uint8),
        cluster_candidate=cluster_candidate.astype(np.uint8),
    )
    validate_unified_targets(targets, n=n)
    return targets


def validate_unified_targets(targets: UnifiedTargets, *, n: int | None = None) -> None:
    arrays = targets.as_dict()
    shapes = {name: np.asarray(value).shape for name, value in arrays.items()}
    expected = (
        int(n) if n is not None else
        int(next(iter(shapes.values()))[0]) if shapes else 0
    )
    bad = {name: shape for name, shape in shapes.items() if shape != (expected,)}
    if bad:
        raise ValueError(f"unaligned unified target arrays: expected {(expected,)}, got {bad}")
    for name in (
        "label_precipitate", "label_ordering", "label_solute_cluster",
        "valid_precipitate", "valid_ordering", "valid_cluster", "cluster_candidate",
    ):
        values = np.asarray(arrays[name])
        if not np.all(np.isin(values, (0, 1))):
            raise ValueError(f"{name} must be a binary 1-D array")
    instance = np.asarray(targets.cluster_instance_id)
    if not np.issubdtype(instance.dtype, np.integer):
        raise ValueError("cluster instance ids must have integer dtype")
    if np.any(instance < 0):
        raise ValueError("cluster instance ids must be non-negative")

    precipitate = np.asarray(targets.precipitate, dtype=bool)
    ordering = np.asarray(targets.ordering, dtype=bool)
    member = np.asarray(targets.solute_cluster, dtype=bool)
    valid_precipitate = np.asarray(targets.valid_precipitate, dtype=bool)
    valid_ordering = np.asarray(targets.valid_ordering, dtype=bool)
    valid_cluster = np.asarray(targets.valid_cluster, dtype=bool)
    candidate = np.asarray(targets.cluster_candidate, dtype=bool)
    if not np.array_equal(valid_cluster, candidate):
        raise ValueError("cluster validity and candidate masks must be identical")
    if np.any(precipitate & ~valid_precipitate):
        raise ValueError("precipitate positives must be inside their validity mask")
    if np.any(ordering & ~valid_ordering):
        raise ValueError("ordering positives must be inside their validity mask")
    if np.any(member & ~valid_cluster):
        raise ValueError("solute-cluster members must be inside the valid candidate mask")
    if np.any(member & (instance <= 0)):
        raise ValueError("solute-cluster members must have a positive instance id")
    if np.any((~member) & (instance != 0)):
        raise ValueError("non-members must have cluster instance id zero")


def observed_joint_states(targets: UnifiedTargets) -> set[tuple[int, int, int]]:
    """Return per-ion P/O/C states only where all three labels are defined."""

    joint_valid = (
        np.asarray(targets.valid_precipitate, dtype=bool)
        & np.asarray(targets.valid_ordering, dtype=bool)
        & np.asarray(targets.valid_cluster, dtype=bool)
    )
    if not np.any(joint_valid):
        return set()
    values = np.stack((
        np.asarray(targets.precipitate, dtype=np.uint8)[joint_valid],
        np.asarray(targets.ordering, dtype=np.uint8)[joint_valid],
        np.asarray(targets.solute_cluster, dtype=np.uint8)[joint_valid],
    ), axis=1)
    return {tuple(int(bit) for bit in row) for row in np.unique(values, axis=0)}


def target_positive_state(targets: UnifiedTargets) -> tuple[int, int, int]:
    return tuple(int(np.any(np.asarray(values, dtype=bool))) for values in (
        targets.precipitate, targets.ordering, targets.solute_cluster))


def validate_recipe_support(targets: UnifiedTargets, recipe: UnifiedRecipe) -> None:
    """Reject stochastic tips that do not realize their declared physical state."""

    if target_positive_state(targets) != recipe.state:
        raise RuntimeError(
            f"profile {recipe.profile_id} did not realize positive state {recipe.state}")
    heads = (
        ("precipitate", targets.precipitate, targets.valid_precipitate),
        ("ordering", targets.ordering, targets.valid_ordering),
        ("cluster", targets.solute_cluster, targets.valid_cluster),
    )
    for name, label, valid in heads:
        label = np.asarray(label, dtype=bool)
        valid = np.asarray(valid, dtype=bool)
        positive = int(np.count_nonzero(label & valid))
        negative = int(np.count_nonzero((~label) & valid))
        if not np.any(valid):
            raise RuntimeError(f"profile {recipe.profile_id} has no valid {name} ions")
        if positive and not negative:
            raise RuntimeError(f"profile {recipe.profile_id} has no negative {name} support")
    if recipe.state not in observed_joint_states(targets):
        raise RuntimeError(
            f"profile {recipe.profile_id} has no jointly valid ion in state {recipe.state}")


def _recipe(profile_id: str) -> UnifiedRecipe:
    try:
        return UNIFIED_FACTORIAL_RECIPES[str(profile_id)]
    except KeyError as exc:
        raise ValueError(
            f"profile_id must be one of {tuple(UNIFIED_FACTORIAL_RECIPES)}, "
            f"got {profile_id!r}") from exc


def _sample_from_legacy(
    legacy: tuple,
    recipe: UnifiedRecipe,
    *,
    attempt: int,
    effective_seed: int,
    control_kind: str = "primary",
    require_recipe_support: bool = True,
) -> UnifiedSample:
    targets = derive_unified_targets(legacy, recipe)
    if require_recipe_support:
        validate_recipe_support(targets, recipe)
    metadata = dict(legacy[-1])
    metadata.update(
        target_schema_version=5,
        unified_target_schema_version=1,
        unified_profile_id=recipe.profile_id,
        unified_state=list(target_positive_state(targets)),
        factorial_primary_state=list(recipe.state),
        unified_generation_attempt=int(attempt),
        unified_effective_seed=int(effective_seed),
        unified_control_kind=str(control_kind),
        label_provenance="explicit-phase-role-map-v2",
        cluster_validity="declared-ranged-solute-only",
    )
    return UnifiedSample(legacy=legacy, targets=targets, metadata=metadata)


def make_unified_dataset(
    profile_id: str,
    *,
    seed: int,
    difficulty: float = 1.0,
    k0: int = 9,
) -> UnifiedSample:
    """Generate one deterministic factorial specimen with schema-v5 overlay labels."""

    recipe = _recipe(profile_id)
    last_error = None
    for attempt in range(8):
        attempt_seed = int(seed) + attempt * 1_000_003
        config = SynthConfig.sample(
            attempt_seed,
            negative_prob=(1.0 if recipe.system == "negative" else 0.0),
            difficulty=float(difficulty),
            force_all_phases=True,
        )
        config.k0 = int(k0)
        try:
            legacy = make_dataset(
                recipe.system, cfg=config, difficulty=float(difficulty), force_all_phases=True)
            return _sample_from_legacy(
                legacy, recipe, attempt=attempt, effective_seed=attempt_seed)
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError(f"failed to generate unified profile {profile_id}") from last_error


def make_unified_pair(
    profile_id: str,
    *,
    seed: int,
    k0: int = 9,
) -> dict[str, UnifiedSample]:
    """Generate true clean/degraded descendants from one successfully retained latent tip."""

    recipe = _recipe(profile_id)
    last_error = None
    for attempt in range(8):
        attempt_seed = int(seed) + attempt * 1_000_003
        config = SynthConfig.sample(
            attempt_seed,
            negative_prob=(1.0 if recipe.system == "negative" else 0.0),
            difficulty=1.0,
            force_all_phases=True,
        )
        config.k0 = int(k0)
        try:
            degraded_legacy = make_dataset(
                recipe.system, cfg=config, difficulty=1.0, force_all_phases=True)
            clean_legacy = make_dataset(
                recipe.system, cfg=clean_reconstruction_config(config),
                difficulty=1.0, force_all_phases=True)
            pair = {
                "clean": _sample_from_legacy(
                    clean_legacy, recipe, attempt=attempt, effective_seed=attempt_seed),
                "degraded": _sample_from_legacy(
                    degraded_legacy, recipe, attempt=attempt, effective_seed=attempt_seed),
            }
            for view, sample in pair.items():
                sample.metadata.update(
                    paired_view=view,
                    paired_base_seed=int(seed),
                    paired_effective_seed=int(attempt_seed),
                )
            return pair
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError(f"failed to generate paired unified profile {profile_id}") from last_error


def _control_sample(
    sample: UnifiedSample,
    legacy: tuple,
    targets: UnifiedTargets,
    *,
    control_kind: str,
) -> UnifiedSample:
    validate_unified_targets(targets, n=len(legacy[0]))
    metadata = dict(sample.metadata)
    metadata.update(
        unified_state=list(target_positive_state(targets)),
        unified_control_kind=control_kind,
        label_provenance="matched-physics-control-v1",
    )
    legacy_values = list(legacy)
    legacy_values[-1] = dict(metadata)
    return UnifiedSample(legacy=tuple(legacy_values), targets=targets, metadata=metadata)


def make_ordering_shuffled_control(
    sample: UnifiedSample,
    *,
    seed: int,
) -> UnifiedSample:
    """Destroy sublattice order while retaining coordinates, phase geometry and composition."""

    recipe = _recipe(sample.metadata["unified_profile_id"])
    if not recipe.state[1]:
        raise ValueError(f"profile {recipe.profile_id} has no ordering-positive population")
    legacy = list(sample.legacy)
    phase = np.asarray(legacy[2])
    shuffled_eids = np.asarray(legacy[1]).copy()
    shuffled_mc = np.asarray(legacy[3]).copy()
    rng = np.random.default_rng(int(seed))
    for population, roles in recipe.phase_roles.items():
        if ROLE_ORDERING not in roles:
            continue
        atoms = np.flatnonzero(phase == int(population))
        if len(atoms) > 1:
            permutation = rng.permutation(len(atoms))
            shuffled_eids[atoms] = shuffled_eids[atoms][permutation]
            shuffled_mc[atoms] = shuffled_mc[atoms][permutation]
    legacy[1] = shuffled_eids
    legacy[3] = shuffled_mc
    legacy[-1] = dict(sample.metadata)
    targets = derive_unified_targets(tuple(legacy), recipe)
    targets = replace(targets, ordering=np.zeros_like(targets.ordering))
    expected = (recipe.state[0], 0, recipe.state[2])
    if target_positive_state(targets) != expected:
        raise RuntimeError(
            f"ordering control for {recipe.profile_id} realized "
            f"{target_positive_state(targets)}, expected {expected}")
    return _control_sample(
        sample, tuple(legacy), targets, control_kind="ordering_composition_preserving_shuffle")


def make_cluster_shuffled_control(
    sample: UnifiedSample,
    *,
    seed: int,
) -> UnifiedSample:
    """Disperse a pure cluster profile while preserving coordinates and global composition."""

    recipe = _recipe(sample.metadata["unified_profile_id"])
    if recipe.state != (0, 0, 1):
        raise ValueError("the cluster shuffle is restricted to the pure 001 control")
    legacy = list(sample.legacy)
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(len(legacy[0]))
    legacy[1] = np.asarray(legacy[1])[permutation].copy()
    legacy[3] = np.asarray(legacy[3])[permutation].copy()
    legacy[-1] = dict(sample.metadata)
    targets = derive_unified_targets(tuple(legacy), recipe)
    targets = replace(
        targets,
        solute_cluster=np.zeros_like(targets.solute_cluster),
        cluster_instance_id=np.zeros_like(targets.cluster_instance_id),
    )
    if target_positive_state(targets) != (0, 0, 0):
        raise RuntimeError("cluster-shuffled control did not become a null membership field")
    return _control_sample(
        sample, tuple(legacy), targets, control_kind="cluster_global_composition_shuffle")
