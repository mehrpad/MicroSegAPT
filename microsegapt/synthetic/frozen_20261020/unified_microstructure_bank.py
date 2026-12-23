"""Schema-v2 synthetic targets for the five-route PhaseAPT microstructure model.

This module is deliberately an *overlay* on the stable synthetic generator and
the V52 P/O/C target contract.  It does not alter
``clustering.synthetic.bank.make_dataset`` or the schema-v1 V52 artifacts.

The five conceptual routes are phase, ordering, solute clustering,
segregation/interfaces, and defects.  They are not mutually exclusive and the
last two routes have independent subtargets:

* phase interface and segregation are different physical fields;
* grain boundaries and dislocations are independent defect channels.

Known synthetic nulls carry validity=1 and label=0.  A validity value of zero is
reserved for genuinely unavailable supervision (for example an external data
set without that annotation), never for an easy negative.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .bank import (
    SYSTEMS,
    SynthConfig,
    clean_reconstruction_config,
    make_dataset,
)
from .unified_bank import (
    ROLE_CLUSTER as V52_ROLE_CLUSTER,
    ROLE_ORDERING as V52_ROLE_ORDERING,
    ROLE_PRECIPITATE as V52_ROLE_PRECIPITATE,
    UnifiedRecipe as V52Recipe,
    derive_unified_targets,
)


TARGET_SCHEMA_VERSION = 7
UNIFIED_TARGET_SCHEMA_VERSION = 3
TASK_TAXONOMY_VERSION = "phaseapt-five-route-v2"
PHASE_INTERFACE_BAND_NM = 0.4
SEGREGATION_LABEL_THRESHOLD = 0.1

ROLE_PHASE = "phase"
ROLE_ORDERING = "ordering"
ROLE_CLUSTER = "solute_cluster"
VALID_PHASE_ROLES = frozenset((ROLE_PHASE, ROLE_ORDERING, ROLE_CLUSTER))

DEFECT_GRAIN_BOUNDARY = "grain_boundary"
DEFECT_DISLOCATION = "dislocation"
VALID_DEFECT_KINDS = frozenset((DEFECT_GRAIN_BOUNDARY, DEFECT_DISLOCATION))


@dataclass(frozen=True)
class UnifiedMicrostructureRecipe:
    """Explicit meanings assigned to legacy phase populations and defect fields."""

    profile_id: str
    system: str
    phase_roles: Mapping[int, tuple[str, ...]]
    cluster_solutes: Mapping[int, tuple[str, ...]]
    segregation_expected: bool = False
    interface_expected: bool = False
    defect_kinds: tuple[str, ...] = ()
    strong_defect: bool = False
    matched_segregation_control: bool = False
    matched_defect_control: bool = False

    @property
    def phase_state(self) -> tuple[int, int, int]:
        roles = {role for values in self.phase_roles.values() for role in values}
        return (
            int(ROLE_PHASE in roles),
            int(ROLE_ORDERING in roles),
            int(ROLE_CLUSTER in roles),
        )

    @property
    def subtask_state(self) -> dict[str, int]:
        phase, _, _ = self.phase_state
        return {
            "phase_interface": int(phase or self.interface_expected),
            "segregation": int(self.segregation_expected),
            "grain_boundary": int(DEFECT_GRAIN_BOUNDARY in self.defect_kinds),
            "dislocation": int(DEFECT_DISLOCATION in self.defect_kinds),
        }

    @property
    def route_state(self) -> tuple[int, int, int, int, int]:
        phase, ordering, cluster = self.phase_state
        subtasks = self.subtask_state
        return (
            phase,
            ordering,
            cluster,
            int(subtasks["phase_interface"] or subtasks["segregation"]),
            int(subtasks["grain_boundary"] or subtasks["dislocation"]),
        )


def _recipe(
    profile_id: str,
    system: str,
    phase_roles: Mapping[int, tuple[str, ...]],
    cluster_solutes: Mapping[int, tuple[str, ...]],
    **kwargs,
) -> UnifiedMicrostructureRecipe:
    return UnifiedMicrostructureRecipe(
        profile_id=profile_id,
        system=system,
        phase_roles=phase_roles,
        cluster_solutes=cluster_solutes,
        **kwargs,
    )


# The original eight P/O/C profiles are retained verbatim.  Focused auxiliary
# profiles cover interfaces, segregation and defects without a wasteful 2**5
# factorial.  A role is assigned explicitly: a legacy ``comp_cluster`` can be a
# true phase in one scientific profile and a diffuse cluster in another.
UNIFIED_MICROSTRUCTURE_RECIPES: dict[str, UnifiedMicrostructureRecipe] = {
    "000": _recipe("000", "negative", {}, {0: ("Cr",)}),
    "100": _recipe("100", "comp_only", {1: (ROLE_PHASE,)}, {0: ("Cr",)}),
    "010": _recipe("010", "struct_only", {1: (ROLE_ORDERING,)}, {0: ("Cr",)}),
    "001": _recipe("001", "fecr", {1: (ROLE_CLUSTER,)}, {1: ("Cr",)}),
    "110": _recipe(
        "110", "nimonic90", {1: (ROLE_PHASE, ROLE_ORDERING)},
        {0: ("Al", "Ti")}),
    "101": _recipe(
        "101", "al6060", {1: (ROLE_PHASE, ROLE_CLUSTER)},
        {1: ("Mg", "Si")}, segregation_expected=True),
    "011": _recipe(
        "011", "softmag_fesinbbcu",
        {1: (ROLE_CLUSTER,), 2: (ROLE_ORDERING, ROLE_CLUSTER)},
        {1: ("Cu",), 2: ("Si",)}),
    "111": _recipe(
        "111", "a718",
        {
            1: (ROLE_PHASE, ROLE_ORDERING, ROLE_CLUSTER),
            2: (ROLE_PHASE, ROLE_ORDERING, ROLE_CLUSTER),
        },
        {1: ("Al", "Ti"), 2: ("Nb", "Ti")}),
    "gb_neutral": _recipe(
        "gb_neutral", "bicrystal", {}, {0: ("Cr",)},
        defect_kinds=(DEFECT_GRAIN_BOUNDARY,), strong_defect=True,
        matched_defect_control=True),
    "gb_segregated": _recipe(
        "gb_segregated", "steel_p_gb", {}, {0: ("P",)},
        segregation_expected=True,
        defect_kinds=(DEFECT_GRAIN_BOUNDARY,), strong_defect=True,
        matched_segregation_control=True),
    "dislocation_neutral": _recipe(
        "dislocation_neutral", "disloc_neutral", {}, {0: ("Cr",)},
        defect_kinds=(DEFECT_DISLOCATION,), strong_defect=True,
        matched_defect_control=True),
    "dislocation_segregated": _recipe(
        "dislocation_segregated", "edge_disloc", {}, {0: ("Cr",)},
        segregation_expected=True,
        defect_kinds=(DEFECT_DISLOCATION,), strong_defect=True,
        matched_segregation_control=True),
    "phase_on_gb": _recipe(
        "phase_on_gb", "precip_on_gb", {1: (ROLE_PHASE, ROLE_ORDERING)},
        {0: ("Al", "Ti")}, defect_kinds=(DEFECT_GRAIN_BOUNDARY,),
        strong_defect=True),
    "phase_on_dislocation": _recipe(
        "phase_on_dislocation", "precip_on_disloc",
        {1: (ROLE_PHASE, ROLE_ORDERING)}, {0: ("Al", "Ti")},
        segregation_expected=True, defect_kinds=(DEFECT_DISLOCATION,),
        strong_defect=True),
    "cluster_on_dislocation": _recipe(
        "cluster_on_dislocation", "stainless_cunsi_disloc",
        {1: (ROLE_CLUSTER,)}, {1: ("Cu",)}, segregation_expected=True,
        defect_kinds=(DEFECT_DISLOCATION,), strong_defect=True),
    "weak_interface_segregation": _recipe(
        "weak_interface_segregation", "ni_re_weak",
        {1: (ROLE_CLUSTER,)}, {1: ("Re",)}, segregation_expected=True,
        interface_expected=True),
}

PROFILE_ORDER = tuple(UNIFIED_MICROSTRUCTURE_RECIPES)


@dataclass(frozen=True)
class UnifiedMicrostructureTargets:
    """Aligned, non-exclusive supervision for every observed ion."""

    phase: np.ndarray
    phase_type_id: np.ndarray
    phase_instance_id: np.ndarray
    ordering: np.ndarray
    solute_cluster: np.ndarray
    cluster_instance_id: np.ndarray
    cluster_candidate: np.ndarray
    phase_interface: np.ndarray
    phase_interface_phase_side: np.ndarray
    phase_interface_soft: np.ndarray
    segregation_probability: np.ndarray
    segregation: np.ndarray
    grain_boundary: np.ndarray
    dislocation: np.ndarray
    valid_phase: np.ndarray
    valid_ordering: np.ndarray
    valid_cluster: np.ndarray
    valid_phase_interface: np.ndarray
    valid_segregation: np.ndarray
    valid_grain_boundary: np.ndarray
    valid_dislocation: np.ndarray
    valid_defect_geometry: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return schema-v2 fields plus exact V52 aliases."""

        return {
            "label_phase": self.phase,
            "phase_type_id": self.phase_type_id,
            "phase_instance_id": self.phase_instance_id,
            "label_ordering": self.ordering,
            "label_solute_cluster": self.solute_cluster,
            "cluster_instance_id": self.cluster_instance_id,
            "cluster_candidate": self.cluster_candidate,
            "label_phase_interface": self.phase_interface,
            "label_phase_interface_phase_side": self.phase_interface_phase_side,
            "phase_interface_soft": self.phase_interface_soft,
            "segregation_probability": self.segregation_probability,
            "label_segregation": self.segregation,
            "label_grain_boundary": self.grain_boundary,
            "label_dislocation": self.dislocation,
            "valid_phase": self.valid_phase,
            "valid_ordering": self.valid_ordering,
            "valid_cluster": self.valid_cluster,
            "valid_phase_interface": self.valid_phase_interface,
            "valid_segregation": self.valid_segregation,
            "valid_grain_boundary": self.valid_grain_boundary,
            "valid_dislocation": self.valid_dislocation,
            "valid_defect_geometry": self.valid_defect_geometry,
            # V52 compatibility aliases.  They are intentionally duplicated in
            # serialized artifacts so old readers can consume the phase route.
            "label_precipitate": self.phase,
            "valid_precipitate": self.valid_phase,
        }


@dataclass(frozen=True)
class UnifiedMicrostructureSample:
    legacy: tuple
    targets: UnifiedMicrostructureTargets
    metadata: dict


def _normalise_recipe(recipe: UnifiedMicrostructureRecipe) -> None:
    if recipe.system not in SYSTEMS:
        raise ValueError(f"unknown synthetic system {recipe.system!r}")
    for phase_id, roles in recipe.phase_roles.items():
        if int(phase_id) <= 0:
            raise ValueError("phase-role ids must be positive")
        unknown = set(roles).difference(VALID_PHASE_ROLES)
        if unknown:
            raise ValueError(
                f"unknown roles for phase {phase_id}: {sorted(unknown)}")
        if ROLE_CLUSTER in roles and int(phase_id) not in recipe.cluster_solutes:
            raise ValueError(
                f"cluster phase {phase_id} has no declared ranged solute")
    unknown_defects = set(recipe.defect_kinds).difference(VALID_DEFECT_KINDS)
    if unknown_defects:
        raise ValueError(f"unknown defect kinds: {sorted(unknown_defects)}")
    elements = set(SYSTEMS[recipe.system].elements)
    declared = {
        symbol for values in recipe.cluster_solutes.values() for symbol in values}
    if not declared.issubset(elements):
        raise ValueError(
            f"{recipe.profile_id} declares absent cluster solutes "
            f"{sorted(declared.difference(elements))}")


def _v52_recipe(recipe: UnifiedMicrostructureRecipe) -> V52Recipe:
    role_translation = {
        ROLE_PHASE: V52_ROLE_PRECIPITATE,
        ROLE_ORDERING: V52_ROLE_ORDERING,
        ROLE_CLUSTER: V52_ROLE_CLUSTER,
    }
    return V52Recipe(
        profile_id=recipe.profile_id,
        system=recipe.system,
        phase_roles={
            int(phase_id): tuple(role_translation[role] for role in roles)
            for phase_id, roles in recipe.phase_roles.items()
        },
        cluster_solutes=recipe.cluster_solutes,
    )


def derive_microstructure_targets(
    legacy: tuple,
    recipe: UnifiedMicrostructureRecipe,
) -> UnifiedMicrostructureTargets:
    """Derive schema-v2 targets after all APT degradation and permutation.

    The explicit recipe, rather than ``PhaseSpec.kind``, decides whether a
    geometrical population is a phase, an ordered domain or a solute cluster.
    This is essential because a legacy ``comp_cluster`` may represent either a
    second phase or an early-stage cluster depending on the declared task.
    """

    _normalise_recipe(recipe)
    if len(legacy) != 12:
        raise ValueError(f"legacy generator contract must have 12 items, got {len(legacy)}")
    (coords, _, legacy_phase, _, legacy_instance, phase_sdf, _, defect_type,
     _, _, segregation_probability, _) = legacy
    n = int(len(coords))
    for name, values in (
        ("legacy phase", legacy_phase),
        ("legacy instance", legacy_instance),
        ("phase SDF", phase_sdf),
        ("defect type", defect_type),
        ("segregation", segregation_probability),
    ):
        if np.asarray(values).shape != (n,):
            raise ValueError(f"{name} must align with coordinates")

    base = derive_unified_targets(legacy, _v52_recipe(recipe))
    phase = np.asarray(base.precipitate, dtype=np.uint8)
    phase_mask = phase.astype(bool)
    legacy_phase = np.asarray(legacy_phase, dtype=np.int16)
    legacy_instance = np.asarray(legacy_instance, dtype=np.int64)
    phase_type_id = np.where(phase_mask, legacy_phase, 0).astype(np.int16)
    phase_instance_id = np.where(
        phase_mask, legacy_instance + 1, 0).astype(np.int32)

    phase_sdf = np.asarray(phase_sdf, dtype=np.float32)
    finite_phase_sdf = np.isfinite(phase_sdf) & (np.abs(phase_sdf) < 100.0)
    if recipe.subtask_state["phase_interface"]:
        phase_interface = (
            finite_phase_sdf
            & (np.abs(phase_sdf) < PHASE_INTERFACE_BAND_NM)
        ).astype(np.uint8)
        phase_interface_phase_side = (
            np.asarray(phase_interface, dtype=bool) & phase_mask).astype(np.uint8)
        phase_interface_soft = np.where(
            finite_phase_sdf,
            np.exp(-0.5 * (np.abs(phase_sdf) / PHASE_INTERFACE_BAND_NM) ** 2),
            0.0,
        ).astype(np.float32)
    else:
        phase_interface = np.zeros(n, dtype=np.uint8)
        phase_interface_phase_side = np.zeros(n, dtype=np.uint8)
        phase_interface_soft = np.zeros(n, dtype=np.float32)

    segregation_probability = np.clip(
        np.asarray(segregation_probability, dtype=np.float32), 0.0, 1.0)
    segregation = (
        segregation_probability >= SEGREGATION_LABEL_THRESHOLD).astype(np.uint8)

    defect_type = np.asarray(defect_type, dtype=np.int64)
    grain_boundary = (defect_type == 1).astype(np.uint8)
    dislocation = (defect_type == 2).astype(np.uint8)
    ones = np.ones(n, dtype=np.uint8)
    defect_geometry_valid = np.full(
        n, int(bool(recipe.defect_kinds)), dtype=np.uint8)

    targets = UnifiedMicrostructureTargets(
        phase=phase,
        phase_type_id=phase_type_id,
        phase_instance_id=phase_instance_id,
        ordering=np.asarray(base.ordering, dtype=np.uint8),
        solute_cluster=np.asarray(base.solute_cluster, dtype=np.uint8),
        cluster_instance_id=np.asarray(base.cluster_instance_id, dtype=np.int32),
        cluster_candidate=np.asarray(base.cluster_candidate, dtype=np.uint8),
        phase_interface=phase_interface,
        phase_interface_phase_side=phase_interface_phase_side,
        phase_interface_soft=phase_interface_soft,
        segregation_probability=segregation_probability,
        segregation=segregation,
        grain_boundary=grain_boundary,
        dislocation=dislocation,
        valid_phase=ones.copy(),
        valid_ordering=np.asarray(base.valid_ordering, dtype=np.uint8),
        valid_cluster=np.asarray(base.valid_cluster, dtype=np.uint8),
        valid_phase_interface=ones.copy(),
        valid_segregation=ones.copy(),
        valid_grain_boundary=ones.copy(),
        valid_dislocation=ones.copy(),
        valid_defect_geometry=defect_geometry_valid,
    )
    validate_microstructure_targets(targets, n=n)
    return targets


def validate_microstructure_targets(
    targets: UnifiedMicrostructureTargets,
    *,
    n: int | None = None,
) -> None:
    arrays = targets.as_dict()
    expected = int(n) if n is not None else int(len(targets.phase))
    bad = {
        name: np.asarray(values).shape
        for name, values in arrays.items()
        if np.asarray(values).shape != (expected,)
    }
    if bad:
        raise ValueError(
            f"unaligned microstructure targets: expected {(expected,)}, got {bad}")

    binary_names = (
        "label_phase", "label_ordering", "label_solute_cluster",
        "cluster_candidate", "label_phase_interface",
        "label_phase_interface_phase_side", "label_segregation",
        "label_grain_boundary", "label_dislocation", "valid_phase",
        "valid_ordering", "valid_cluster", "valid_phase_interface",
        "valid_segregation", "valid_grain_boundary", "valid_dislocation",
        "valid_defect_geometry", "label_precipitate", "valid_precipitate",
    )
    for name in binary_names:
        if not np.all(np.isin(np.asarray(arrays[name]), (0, 1))):
            raise ValueError(f"{name} must be binary")

    if not np.array_equal(targets.phase, arrays["label_precipitate"]):
        raise ValueError("phase and V52 precipitate alias disagree")
    if not np.array_equal(targets.valid_phase, arrays["valid_precipitate"]):
        raise ValueError("phase and V52 validity alias disagree")

    probability = np.asarray(targets.segregation_probability)
    soft_interface = np.asarray(targets.phase_interface_soft)
    if (not np.isfinite(probability).all()
            or np.any((probability < 0.0) | (probability > 1.0))):
        raise ValueError("segregation probability must be finite in [0,1]")
    if (not np.isfinite(soft_interface).all()
            or np.any((soft_interface < 0.0) | (soft_interface > 1.0))):
        raise ValueError("soft interface target must be finite in [0,1]")
    expected_segregation = (
        probability >= SEGREGATION_LABEL_THRESHOLD).astype(np.uint8)
    if not np.array_equal(targets.segregation, expected_segregation):
        raise ValueError("binary segregation label disagrees with its frozen threshold")

    phase = np.asarray(targets.phase, dtype=bool)
    if np.any(np.asarray(targets.phase_type_id)[~phase] != 0):
        raise ValueError("non-phase ions must have phase_type_id zero")
    if np.any(np.asarray(targets.phase_instance_id)[~phase] != 0):
        raise ValueError("non-phase ions must have phase_instance_id zero")
    if np.any(phase & (np.asarray(targets.phase_type_id) <= 0)):
        raise ValueError("phase ions must have positive phase_type_id")
    if np.any(phase & (np.asarray(targets.phase_instance_id) <= 0)):
        raise ValueError("phase ions must have positive phase_instance_id")

    validity_pairs = (
        (targets.phase, targets.valid_phase, "phase"),
        (targets.ordering, targets.valid_ordering, "ordering"),
        (targets.solute_cluster, targets.valid_cluster, "cluster"),
        (targets.phase_interface, targets.valid_phase_interface, "interface"),
        (targets.segregation, targets.valid_segregation, "segregation"),
        (targets.grain_boundary, targets.valid_grain_boundary, "grain boundary"),
        (targets.dislocation, targets.valid_dislocation, "dislocation"),
    )
    for label, valid, name in validity_pairs:
        if np.any(np.asarray(label, dtype=bool) & ~np.asarray(valid, dtype=bool)):
            raise ValueError(f"{name} positives fall outside their validity mask")
    if not np.array_equal(targets.valid_cluster, targets.cluster_candidate):
        raise ValueError("cluster validity must equal the ranged-solute candidate mask")
    cluster = np.asarray(targets.solute_cluster, dtype=bool)
    cluster_instance = np.asarray(targets.cluster_instance_id)
    if np.any(cluster & (cluster_instance <= 0)):
        raise ValueError("cluster members must have positive instance ids")
    if np.any((~cluster) & (cluster_instance != 0)):
        raise ValueError("cluster non-members must have instance id zero")
    phase_side = np.asarray(targets.phase_interface_phase_side, dtype=bool)
    interface = np.asarray(targets.phase_interface, dtype=bool)
    if np.any(phase_side & ~phase):
        raise ValueError("phase-side interface target must lie inside the phase")
    if np.any(phase_side & ~interface):
        raise ValueError("phase-side interface target must be a subset of the two-sided interface")


def route_state(targets: UnifiedMicrostructureTargets) -> tuple[int, int, int, int, int]:
    boundary = np.any(targets.phase_interface) or np.any(targets.segregation)
    defect = np.any(targets.grain_boundary) or np.any(targets.dislocation)
    return (
        int(np.any(targets.phase)),
        int(np.any(targets.ordering)),
        int(np.any(targets.solute_cluster)),
        int(boundary),
        int(defect),
    )


def subtask_state(targets: UnifiedMicrostructureTargets) -> dict[str, int]:
    return {
        "phase_interface": int(np.any(targets.phase_interface)),
        "segregation": int(np.any(targets.segregation)),
        "grain_boundary": int(np.any(targets.grain_boundary)),
        "dislocation": int(np.any(targets.dislocation)),
    }


def validate_recipe_support(
    targets: UnifiedMicrostructureTargets,
    recipe: UnifiedMicrostructureRecipe,
) -> None:
    actual_route = route_state(targets)
    if actual_route != recipe.route_state:
        raise RuntimeError(
            f"profile {recipe.profile_id} realized route state {actual_route}, "
            f"expected {recipe.route_state}")
    actual_subtasks = subtask_state(targets)
    if actual_subtasks != recipe.subtask_state:
        raise RuntimeError(
            f"profile {recipe.profile_id} realized subtasks {actual_subtasks}, "
            f"expected {recipe.subtask_state}")

    fields = (
        ("phase", targets.phase, targets.valid_phase),
        ("ordering", targets.ordering, targets.valid_ordering),
        ("cluster", targets.solute_cluster, targets.valid_cluster),
        ("phase interface", targets.phase_interface, targets.valid_phase_interface),
        ("segregation", targets.segregation, targets.valid_segregation),
        ("grain boundary", targets.grain_boundary, targets.valid_grain_boundary),
        ("dislocation", targets.dislocation, targets.valid_dislocation),
    )
    for name, label, valid in fields:
        label = np.asarray(label, dtype=bool)
        valid = np.asarray(valid, dtype=bool)
        if np.any(label) and not np.any((~label) & valid):
            raise RuntimeError(
                f"profile {recipe.profile_id} has no valid negative {name} support")


def get_microstructure_recipe(profile_id: str) -> UnifiedMicrostructureRecipe:
    try:
        recipe = UNIFIED_MICROSTRUCTURE_RECIPES[str(profile_id)]
    except KeyError as exc:
        raise ValueError(
            f"profile_id must be one of {PROFILE_ORDER}, got {profile_id!r}") from exc
    _normalise_recipe(recipe)
    return recipe


def _sample_from_legacy(
    legacy: tuple,
    recipe: UnifiedMicrostructureRecipe,
    *,
    attempt: int,
    effective_seed: int,
    control_kind: str = "primary",
    require_recipe_support: bool = True,
) -> UnifiedMicrostructureSample:
    targets = derive_microstructure_targets(legacy, recipe)
    if require_recipe_support:
        validate_recipe_support(targets, recipe)
    metadata = dict(legacy[-1])
    metadata.update(
        target_schema_version=TARGET_SCHEMA_VERSION,
        unified_target_schema_version=UNIFIED_TARGET_SCHEMA_VERSION,
        unified_task_taxonomy_version=TASK_TAXONOMY_VERSION,
        unified_profile_id=recipe.profile_id,
        unified_route_state=list(route_state(targets)),
        unified_subtask_state=subtask_state(targets),
        expected_route_state=list(recipe.route_state),
        expected_subtask_state=recipe.subtask_state,
        unified_generation_attempt=int(attempt),
        unified_effective_seed=int(effective_seed),
        unified_control_kind=str(control_kind),
        label_provenance="explicit-microstructure-role-map-v1",
        phase_interface_band_nm=float(PHASE_INTERFACE_BAND_NM),
        phase_interface_semantics="two-sided-absolute-sdf-band",
        segregation_label_threshold=float(SEGREGATION_LABEL_THRESHOLD),
        cluster_validity="declared-ranged-solute-only",
        defect_classes={"1": DEFECT_GRAIN_BOUNDARY, "2": DEFECT_DISLOCATION},
    )
    legacy_values = list(legacy)
    legacy_values[-1] = dict(metadata)
    return UnifiedMicrostructureSample(
        legacy=tuple(legacy_values), targets=targets, metadata=metadata)


def make_microstructure_pair(
    profile_id: str,
    *,
    seed: int,
    k0: int = 9,
    difficulty: float = 1.0,
) -> dict[str, UnifiedMicrostructureSample]:
    """Generate deterministic clean/degraded views of one latent specimen."""

    recipe = get_microstructure_recipe(profile_id)
    last_error: Exception | None = None
    for attempt in range(8):
        effective_seed = int(seed) + attempt * 1_000_003
        config = SynthConfig.sample(
            effective_seed,
            negative_prob=(1.0 if recipe.system == "negative" else 0.0),
            difficulty=float(difficulty),
            strong_defect=bool(recipe.strong_defect),
            force_all_phases=True,
        )
        config.k0 = int(k0)
        if profile_id == "weak_interface_segregation":
            # Audit-driven local morphology: a small number of compact weak
            # inclusions and a narrow atmosphere, without promoting them to the
            # precipitate route.  The three deterministic strata cover 1--3.
            local_rng = np.random.default_rng(effective_seed + 53_901)
            config.n_precip = 1 + effective_seed % 3
            radius_bounds = ((3.5, 4.5), (2.0, 3.2), (1.4, 2.6))[
                config.n_precip - 1]
            config.radii_lu = local_rng.uniform(
                *radius_bounds, config.n_precip).tolist()
            config.aspects = [tuple(float(value) for value in row) for row in
                              local_rng.uniform(
                                  0.75, 1.25, (config.n_precip, 3))]
            config.interface_lu = (0.40, 0.30, 0.40)[effective_seed % 3]
        if recipe.system in {"bicrystal", "steel_p_gb", "precip_on_gb"}:
            config.gb_topology = ("planar", "curved", "triple")[effective_seed % 3]
        try:
            degraded = make_dataset(
                recipe.system,
                cfg=config,
                strong_defect=recipe.strong_defect,
                difficulty=float(difficulty),
                force_all_phases=True,
            )
            clean = make_dataset(
                recipe.system,
                cfg=clean_reconstruction_config(config),
                strong_defect=recipe.strong_defect,
                difficulty=float(difficulty),
                force_all_phases=True,
            )
            pair = {
                "clean": _sample_from_legacy(
                    clean, recipe, attempt=attempt, effective_seed=effective_seed),
                "degraded": _sample_from_legacy(
                    degraded, recipe, attempt=attempt, effective_seed=effective_seed),
            }
            for view, sample in pair.items():
                sample.metadata.update(
                    paired_view=view,
                    paired_base_seed=int(seed),
                    paired_effective_seed=int(effective_seed),
                )
                sample.legacy[-1].update(sample.metadata)
            return pair
        except RuntimeError as exc:
            last_error = exc
    raise RuntimeError(
        f"failed to generate microstructure profile {profile_id}") from last_error


def make_segregation_shuffled_control(
    sample: UnifiedMicrostructureSample,
    *,
    seed: int,
) -> UnifiedMicrostructureSample:
    """Destroy defect-associated segregation while preserving nonchemical GT.

    This control is intentionally limited to the pure GB/dislocation profiles.
    The global permutation moves ``(element_id, mc)`` pairs together, preserving
    their exact joint multiset while removing their association with the defect
    geometry.  It would be unsafe on a phase/order/cluster profile because a
    global shuffle would also destroy those chemical or structural signals.
    """

    profile_id = str(sample.metadata["unified_profile_id"])
    recipe = get_microstructure_recipe(profile_id)
    if not recipe.matched_segregation_control:
        raise ValueError(
            f"profile {profile_id} is not a pure matched segregation-control profile")
    if route_state(sample.targets)[:3] != (0, 0, 0):
        raise ValueError("segregation shuffle is restricted to pure defect profiles")
    if not np.any(sample.targets.segregation):
        raise ValueError("segregation shuffle requires a segregation-positive primary")

    legacy = list(sample.legacy)
    rng = np.random.default_rng(int(seed))
    permutation = rng.permutation(len(legacy[0]))
    legacy[1] = np.asarray(legacy[1])[permutation].copy()
    legacy[3] = np.asarray(legacy[3])[permutation].copy()
    legacy[10] = np.zeros_like(np.asarray(legacy[10], dtype=np.float32))
    legacy[-1] = dict(sample.metadata)
    control = _sample_from_legacy(
        tuple(legacy),
        recipe,
        attempt=int(sample.metadata.get("unified_generation_attempt", 0)),
        effective_seed=int(sample.metadata.get("unified_effective_seed", 0)),
        control_kind="segregation_global_element_mc_shuffle",
        require_recipe_support=False,
    )
    control.metadata.update(
        label_provenance="matched-global-element-mc-shuffle-v1",
        matched_primary_route_state=list(route_state(sample.targets)),
        matched_control_seed=int(seed),
    )
    control.legacy[-1].update(control.metadata)

    if route_state(control.targets) != (0, 0, 0, 0, 1):
        raise RuntimeError(
            f"segregation control realized unexpected state {route_state(control.targets)}")
    for name in (
        "phase", "ordering", "solute_cluster", "phase_interface",
        "phase_interface_phase_side",
        "grain_boundary", "dislocation",
    ):
        if not np.array_equal(
            np.asarray(getattr(sample.targets, name)),
            np.asarray(getattr(control.targets, name)),
        ):
            raise RuntimeError(f"segregation control changed {name} truth")
    return control


def make_defect_elastic_control(
    sample: UnifiedMicrostructureSample,
) -> UnifiedMicrostructureSample:
    """Regenerate the same latent defect with mild-to-moderate elastic contrast.

    The descendant remains defect-positive.  It disables only the strong
    free-volume/core-disorder augmentation: GBs retain a 6--40 degree
    misorientation and dislocations retain an elastic edge field with b=0.7.
    It is therefore a positive breadth control, never a defect-off negative.
    """

    profile_id = str(sample.metadata["unified_profile_id"])
    recipe = get_microstructure_recipe(profile_id)
    if not recipe.strong_defect or not recipe.defect_kinds:
        raise ValueError(
            f"profile {profile_id} has no strong-defect elastic contrast")
    config = SynthConfig(**{
        name: sample.metadata[name]
        for name in SynthConfig.__dataclass_fields__
        if name in sample.metadata
    })
    config.strong_defect = False
    config.defect_enabled = True
    legacy = make_dataset(
        recipe.system,
        cfg=config,
        strong_defect=False,
        difficulty=1.0,
        force_all_phases=True,
    )
    control = _sample_from_legacy(
        legacy,
        recipe,
        attempt=int(sample.metadata.get("unified_generation_attempt", 0)),
        effective_seed=int(sample.metadata.get("unified_effective_seed", 0)),
        control_kind="matched_defect_elastic",
        require_recipe_support=False,
    )
    control.metadata.update(
        label_provenance="matched-latent-elastic-defect-v1",
        matched_primary_route_state=list(route_state(sample.targets)),
        matched_primary_subtask_state=subtask_state(sample.targets),
        matched_control_level="latent-config-and-rng-not-ion-index",
        defect_contrast_semantics=(
            "mild-to-moderate-elastic-positive-not-negative"),
    )
    control.legacy[-1].update(control.metadata)
    if route_state(control.targets) != route_state(sample.targets):
        raise RuntimeError(
            "elastic defect contrast changed route state from "
            f"{route_state(sample.targets)} to {route_state(control.targets)}")
    if subtask_state(control.targets) != subtask_state(sample.targets):
        raise RuntimeError(
            "elastic defect contrast changed subtask state from "
            f"{subtask_state(sample.targets)} to {subtask_state(control.targets)}")
    return control


def make_defect_off_control(
    sample: UnifiedMicrostructureSample,
) -> UnifiedMicrostructureSample:
    """Regenerate a defect-free twin from the identical latent configuration.

    This is restricted to chemistry-neutral, phase-free profiles. It shares
    the lattice seed, specimen envelope and APT degradation parameters with the
    primary. It is configuration-matched rather than ion-index-matched because
    the on-twin's physical excess-volume loss can remove core ions.
    """

    profile_id = str(sample.metadata["unified_profile_id"])
    recipe = get_microstructure_recipe(profile_id)
    if not recipe.matched_defect_control:
        raise ValueError(f"profile {profile_id} has no matched defect-off contract")
    if recipe.phase_state != (0, 0, 0) or recipe.segregation_expected:
        raise ValueError("defect-off controls require a neutral phase-free profile")
    config = SynthConfig(**{
        name: sample.metadata[name]
        for name in SynthConfig.__dataclass_fields__
        if name in sample.metadata
    })
    config.defect_enabled = False
    legacy = make_dataset(
        recipe.system,
        cfg=config,
        strong_defect=recipe.strong_defect,
        difficulty=1.0,
        force_all_phases=True,
    )
    control = _sample_from_legacy(
        legacy,
        recipe,
        attempt=int(sample.metadata.get("unified_generation_attempt", 0)),
        effective_seed=int(sample.metadata.get("unified_effective_seed", 0)),
        control_kind="matched_defect_off",
        require_recipe_support=False,
    )
    control.metadata.update(
        label_provenance="matched-latent-defect-off-v1",
        matched_primary_route_state=list(route_state(sample.targets)),
        matched_primary_subtask_state=subtask_state(sample.targets),
        matched_control_level="latent-config-and-rng-not-ion-index",
    )
    control.legacy[-1].update(control.metadata)
    if route_state(control.targets) != (0, 0, 0, 0, 0):
        raise RuntimeError(
            f"defect-off control realized unexpected state {route_state(control.targets)}")
    if np.any(control.targets.segregation_probability):
        raise RuntimeError("neutral defect-off control contains segregation propensity")
    return control

__all__ = [
    "DEFECT_DISLOCATION",
    "DEFECT_GRAIN_BOUNDARY",
    "PHASE_INTERFACE_BAND_NM",
    "PROFILE_ORDER",
    "SEGREGATION_LABEL_THRESHOLD",
    "TARGET_SCHEMA_VERSION",
    "TASK_TAXONOMY_VERSION",
    "UNIFIED_MICROSTRUCTURE_RECIPES",
    "UNIFIED_TARGET_SCHEMA_VERSION",
    "UnifiedMicrostructureRecipe",
    "UnifiedMicrostructureSample",
    "UnifiedMicrostructureTargets",
    "derive_microstructure_targets",
    "get_microstructure_recipe",
    "make_microstructure_pair",
    "make_defect_elastic_control",
    "make_defect_off_control",
    "make_segregation_shuffled_control",
    "route_state",
    "subtask_state",
    "validate_microstructure_targets",
    "validate_recipe_support",
]
