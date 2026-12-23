"""Synthetic mass-to-charge sampling from explicit isotope and charge models.

Natural isotope compositions and neutral atomic masses use the versioned NIST
reference in isotopeTable.h5. Atomic charge ratios default to Tegg et al. (2024),
doi:10.1093/mam/ozae047, at a supplied scalar or ion-aligned local field. The
standalone synthetic fallback remains 35 V/nm when no solved field is supplied.
Unsupported elements require the declared fallback policy; the default warns
and uses 1+. Molecular branching/charges and Gaussian/exponential response are
empirical augmentation parameters, not an experimentally calibrated spectrum.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .charge_states import (
    CSR_MIN, CSR_MAX, atomic_charge_probabilities, fitted_field_interval,
    load_fcsr_parameters,
)

_TABLE_PATH = str(Path(__file__).with_name("isotopeTable.h5"))
_ISO_CACHE = None
_ISOTOPE_NUMBERS = {}
_ATOMIC_NUMBERS = {}
_REFERENCE_PROVENANCE = {}

# Explicit legacy augmentation only; physical charge bounds are still enforced.
_CHARGE_DEFAULT = {1: 0.35, 2: 0.50, 3: 0.15}
_CHARGE_BY_ELEM = {
    "Al": {1: .45, 2: .45, 3: .10}, "Mg": {1: .55, 2: .45}, "Li": {1: .7, 2: .3},
    "Si": {1: .5, 2: .5}, "Cu": {1: .5, 2: .5}, "Au": {1: .6, 2: .4}, "Zn": {1: .5, 2: .5},
    "W": {2: .35, 3: .5, 4: .15}, "Nb": {2: .35, 3: .55, 4: .10},
    "Mo": {2: .4, 3: .5, 4: .1}, "Ta": {2: .35, 3: .55, 4: .10},
    "Hf": {2: .4, 3: .5, 4: .1}, "Re": {2: .35, 3: .5, 4: .15},
    "Zr": {1: .10, 2: .45, 3: .40, 4: .05},
}
_MOLECULAR_BY_ELEM = {
    "Al": {"dimer": .2, "oxide": .5, "hydride": .3}, "Mg": {"oxide": .5, "hydride": .5},
    "Si": {"dimer": .6, "hydride": .4}, "Ti": {"oxide": .8, "hydride": .2},
    "Cr": {"dimer": .3, "oxide": .7}, "Fe": {"dimer": .3, "oxide": .7},
    "Nb": {"oxide": 1.}, "Mo": {"oxide": 1.}, "W": {"oxide": 1.},
    "Ni": {"dimer": .5, "hydride": .5}, "Cu": {"dimer": 1.}, "Zn": {"dimer": 1.},
    "Hf": {"oxide": .9, "hydride": .1}, "Zr": {"oxide": .8, "hydride": .2},
    "Y": {"oxide": 1.}, "Ta": {"oxide": 1.}, "Re": {"oxide": 1.},
}
_ELEMENT_COLORS = {
    "Ag": "#c7c7c7", "Al": "#4e79a7", "Au": "#edc948", "B": "#8c564b",
    "C": "#303030", "Co": "#e15759", "Cr": "#59a14f", "Cu": "#f28e2b",
    "Fe": "#9c755f", "Hf": "#6b6ecf", "Li": "#e377c2", "Mg": "#76b7b2",
    "Mn": "#bcbd22", "Mo": "#b07aa1", "Nb": "#ff9da7", "Ni": "#bab0ab",
    "O": "#e15759", "P": "#ff7f0e", "Pt": "#aec7e8", "Re": "#7f7f7f",
    "Sc": "#17becf", "Si": "#8cd17d", "Sn": "#c49c94", "Ta": "#9467bd",
    "Ti": "#499894", "V": "#bcbd22", "W": "#79706e", "Y": "#98df8a",
    "Zn": "#d4a6c8", "Zr": "#1f9e89",
}


def _finite(value, name, *, minimum=0., maximum=None, positive=False):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(value) or value < minimum or (positive and value <= minimum):
        raise ValueError(f"{name} must be finite and {'greater than' if positive else 'at least'} {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def _load_isotopes():
    """Natural isotope masses/probabilities; never invent a uniform composition."""
    global _ISO_CACHE, _REFERENCE_PROVENANCE
    if _ISO_CACHE is not None:
        return _ISO_CACHE
    with pd.HDFStore(_TABLE_PATH, "r") as store:
        frame = store["isotope"]
        raw = getattr(store.get_storer("isotope").attrs, "reference_provenance", "{}")
        provenance = json.loads(raw)
    parsed, isotope_numbers, atomic_numbers = {}, {}, {}
    for element, group in frame.groupby("element", sort=False):
        masses = group.weight.to_numpy(dtype=float)
        abundance = group.abundance.to_numpy(dtype=float)
        numbers = group.isotope.to_numpy(dtype=int)
        if (not np.isfinite(masses).all() or (masses <= 0).any()
                or not np.isfinite(abundance).all() or (abundance < 0).any()
                or len(set(numbers)) != len(numbers)):
            raise ValueError(f"Invalid isotope reference for {element}")
        atomic_numbers[str(element)] = int(group.atomic_number.iloc[0])
        take = abundance > 0
        if take.any():
            parsed[str(element)] = (masses[take], abundance[take] / abundance[take].sum())
            isotope_numbers[str(element)] = numbers[take]
    _ISOTOPE_NUMBERS.update(isotope_numbers)
    _ATOMIC_NUMBERS.update(atomic_numbers)
    _REFERENCE_PROVENANCE = provenance
    _ISO_CACHE = parsed
    return parsed


@lru_cache(maxsize=1)
def _charge_parameters():
    return load_fcsr_parameters()


def _field_values(field_v_nm, *, count=None):
    """Validate either one field or an explicitly aligned 1D ion population."""
    try:
        values = np.asarray(field_v_nm, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("field_v_nm must be a positive finite scalar or one-dimensional array") from exc
    if values.ndim > 1:
        raise ValueError("field_v_nm must be a scalar or one-dimensional array")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("field_v_nm must contain only finite positive values")
    if values.ndim == 0:
        return float(values)
    if count is not None and len(values) != count:
        raise ValueError("field_v_nm array must align one-to-one with the supplied elements")
    return values


def _element_fields(elements, field_v_nm):
    elements = np.asarray(elements, dtype=str)
    if elements.ndim != 1:
        raise ValueError("elements must be one-dimensional")
    return elements, _field_values(field_v_nm, count=len(elements))


def _validate_charge_policy(charge_model, charge_fallback):
    if charge_fallback not in {"single", "error"}:
        raise ValueError("charge_fallback must be 'single' or 'error'")
    if charge_model not in {"tegg", "legacy_fixed"}:
        raise ValueError("charge_model must be 'tegg' or 'legacy_fixed'")


def _charge_probs(elem, *, field_v_nm=35., charge_model="tegg", charge_fallback="single"):
    """Atomic p(q|F): 1D for a scalar field, otherwise an ion-by-charge matrix.

    Vector fields evaluate the same Tegg Eq. 14 chain and endpoint clipping as
    the scalar reference, without field binning or replacing F by a mean.
    Unsupported Tegg fallback is warned explicitly and all fields are validated
    even for H+, legacy fixed fractions and unsupported elements.
    """
    _load_isotopes()
    field = _field_values(field_v_nm)
    _validate_charge_policy(charge_model, charge_fallback)
    z = _ATOMIC_NUMBERS.get(elem)
    if z is None:
        raise ValueError(f"Unknown atomic number for {elem}")
    if elem == "H":
        fractions = {1: 1.}
    elif charge_model == "legacy_fixed":
        fractions = {q: p for q, p in _CHARGE_BY_ELEM.get(elem, _CHARGE_DEFAULT).items() if q <= z}
    elif elem in _charge_parameters() and isinstance(field, np.ndarray):
        transitions = _charge_parameters()[elem]
        supported = sorted(q for q in transitions if q < z)
        if not supported or supported != list(range(supported[0], supported[-1] + 1)):
            raise ValueError(f"Missing adjacent charge transition in Tegg coefficients for {elem}")
        weights = [np.ones(len(field), dtype=np.float64)]
        for lower in supported:
            a, b = transitions[lower]
            low, high = fitted_field_interval(elem, lower, parameters=_charge_parameters())
            bounded_field = np.clip(field, low, high)
            power = b / (1. - bounded_field / a) - b - .256
            ratio = np.clip(np.maximum(power, 0.) ** (1. / .3), CSR_MIN, CSR_MAX)
            # Preserve the scalar reference's exact endpoint policy.
            ratio[field <= low] = CSR_MIN
            ratio[field >= high] = CSR_MAX
            weights.append(weights[-1] * ratio)
        probabilities = np.column_stack(weights)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return np.arange(supported[0], supported[-1] + 2, dtype=int), probabilities
    elif elem in _charge_parameters():
        fractions = atomic_charge_probabilities(elem, field, z, parameters=_charge_parameters())
    elif charge_fallback == "single":
        warnings.warn(f"No published Tegg coefficients for {elem}; explicit charge_fallback='single' uses 1+",
                      RuntimeWarning, stacklevel=2)
        fractions = {1: 1.}
    else:
        raise ValueError(f"No published Tegg coefficients for {elem}; configure an explicit charge fallback")
    charges = np.asarray(list(fractions), dtype=int)
    probabilities = np.asarray(list(fractions.values()), dtype=float)
    probabilities /= probabilities.sum()
    if isinstance(field, np.ndarray):
        probabilities = np.broadcast_to(probabilities, (len(field), len(charges)))
    return charges, probabilities


def _isotope_records(element):
    data = _load_isotopes()
    if element not in data:
        raise ValueError(f"No representative natural isotope composition for {element}; supply a supported specimen composition")
    masses, abundance = data[element]
    return list(zip(_ISOTOPE_NUMBERS[element].tolist(), masses.tolist(), abundance.tolist()))


def charge_probability_matrix(elements_per_atom, field_v_nm, *, charge_model="tegg", charge_fallback="single"):
    """Return a shared charge axis and aligned atomic p(q|F,e) matrix.

    Charges absent from an element's published model have probability zero.
    This exposes conditional CSR predictions without resampling an ion or
    changing its trajectory, TOF, measured m/q or simulated physical charge.
    Computation groups by element only; continuous fields are never binned.
    """
    elements, fields = _element_fields(elements_per_atom, field_v_nm)
    _validate_charge_policy(charge_model, charge_fallback)
    blocks, charge_set = [], set()
    for element in np.unique(elements):
        indices = np.flatnonzero(elements == element)
        local_fields = fields[indices] if isinstance(fields, np.ndarray) else fields
        charges, probabilities = _charge_probs(str(element), field_v_nm=local_fields,
            charge_model=charge_model, charge_fallback=charge_fallback)
        blocks.append((indices, charges, probabilities))
        charge_set.update(charges.tolist())
    axis = np.array(sorted(charge_set), dtype=np.int32)
    matrix = np.zeros((len(elements), len(axis)), dtype=np.float64)
    for indices, charges, probabilities in blocks:
        matrix[np.ix_(indices, np.searchsorted(axis, charges))] = probabilities
    return axis, matrix


def _molecular_charges(value, z):
    value = {1: .6, 2: .4} if value is None else value
    if not isinstance(value, dict) or not value:
        raise ValueError("molecular_charge_probs must be a nonempty charge-to-probability dictionary")
    result = {}
    for charge, probability in value.items():
        if isinstance(charge, bool) or not isinstance(charge, (int, np.integer)) or not 1 <= charge <= z:
            raise ValueError("Molecular charges must be positive integers no greater than the total atomic number")
        result[int(charge)] = _finite(probability, "molecular charge probability")
    scale = max(result.values())
    if scale <= 0:
        raise ValueError("Molecular charge probabilities must have positive total")
    total = sum(p / scale for p in result.values())
    return {q: (p / scale) / total for q, p in result.items() if p > 0}


def _formula(parts):
    counts = {}
    for element, isotope in parts:
        counts[(element, isotope)] = counts.get((element, isotope), 0) + 1
    return ([key[0] for key in counts], list(counts.values()), [key[1] for key in counts])


def spectrum_peaks(elements, *, molecular_prob=0., field_v_nm=35., charge_model="tegg",
                   charge_fallback="single", molecular_charge_probs=None):
    """Enumerate the exact shared support of the sampler and range writer.

    Probabilities are conditional on each host element, not alloy composition.
    Molecules are augmentation of a host observation; no partner atom inventory
    or dissociation kinetics are implied. All positive natural isotopes and
    unordered dimer combinations (including mixed isotopes) are represented.
    For a field array, ``elements`` must contain the matching host for every
    ion. Candidate probabilities average p(q|F) within each host's population;
    the field itself is never averaged before evaluating the charge model.
    """
    molecular_prob = _finite(molecular_prob, "molecular_prob", maximum=1.)
    elements, fields = _element_fields(elements, field_v_nm)
    _validate_charge_policy(charge_model, charge_fallback)
    peaks = []
    for element in dict.fromkeys(str(e) for e in elements):
        records = _isotope_records(element)
        element_fields = fields[elements == element] if isinstance(fields, np.ndarray) else fields
        charges, probabilities = _charge_probs(element, field_v_nm=element_fields,
            charge_model=charge_model, charge_fallback=charge_fallback)
        if probabilities.ndim == 2:
            probabilities = probabilities.mean(axis=0)
        kinds = _MOLECULAR_BY_ELEM.get(element, {})
        molecular_fraction = molecular_prob if kinds else 0.

        def append(parts, mass, isotope_probability, branch_probability, q_probs, kind):
            elems, complexes, isotope_ids = _formula(parts)
            for charge, probability in q_probs.items():
                weight = isotope_probability * branch_probability * probability
                if weight > 0:
                    peaks.append(dict(host_element=element, kind=kind, element=elems,
                        complex=complexes, isotope=isotope_ids, charge=int(charge),
                        mass=float(mass), mc=float(mass / charge), probability=float(weight),
                        isotope_probability=float(isotope_probability)))

        atomic_q = dict(zip(charges.tolist(), probabilities.tolist()))
        for isotope, mass, abundance in records:
            append([(element, isotope)], mass, abundance, 1 - molecular_fraction, atomic_q, "atomic")
        if not molecular_fraction:
            continue
        total_branch = sum(kinds.values())
        for kind, relative_probability in kinds.items():
            partner = element if kind == "dimer" else ("O" if kind == "oxide" else "H")
            partner_records = records if kind == "dimer" else _isotope_records(partner)
            q_probs = _molecular_charges(molecular_charge_probs, _ATOMIC_NUMBERS[element] + _ATOMIC_NUMBERS[partner])
            for i, (isotope, mass, abundance) in enumerate(records):
                for j, (other_isotope, other_mass, other_abundance) in enumerate(partner_records):
                    if kind == "dimer" and j < i:
                        continue
                    multiplicity = 2 if kind == "dimer" and i != j else 1
                    append([(element, isotope), (partner, other_isotope)], mass + other_mass,
                           abundance * other_abundance * multiplicity,
                           molecular_fraction * relative_probability / total_branch, q_probs, kind)
    return peaks


def _ion_label(candidate):
    formula = "".join(f"^{{{isotope}}}{element}" + (f"_{{{count}}}" if count != 1 else "")
        for element, count, isotope in zip(candidate["element"], candidate["complex"], candidate["isotope"]))
    charge = candidate["charge"]
    return formula + ("^{+}" if charge == 1 else f"^{{{charge}+}}")


def synthetic_range_rows(elements, *, sigma=.13, tail_margin=.25, molecular_prob=0.,
                         min_abundance=0., field_v_nm=35., charge_model="tegg",
                         charge_fallback="single", molecular_charge_probs=None):
    """Non-overlapping ranges for every positive-probability isotope family.

    ``min_abundance=0`` retains all sampled isotopologues. A positive cutoff
    deliberately removes rare families. Unresolved alternatives are preserved
    in ``candidates``; legacy identity columns are explicitly unranged rather
    than falsely encoding alternatives as one multi-element molecule.
    """
    sigma = _finite(sigma, "sigma")
    tail_margin = _finite(tail_margin, "tail_margin")
    min_abundance = _finite(min_abundance, "min_abundance", maximum=1.)
    peaks = spectrum_peaks(elements, molecular_prob=molecular_prob, field_v_nm=field_v_nm,
        charge_model=charge_model, charge_fallback=charge_fallback, molecular_charge_probs=molecular_charge_probs)
    peaks = sorted((p for p in peaks if p["isotope_probability"] >= min_abundance), key=lambda p: p["mc"])
    groups = []
    merge_tolerance = max(.08, 1.25 * sigma)
    for peak in peaks:
        if groups and peak["mc"] - groups[-1][0]["mc"] <= merge_tolerance:
            groups[-1].append(peak)
        else:
            groups.append([peak])
    rows = []
    for index, group in enumerate(groups):
        center = float(np.average([p["mc"] for p in group], weights=[p["probability"] for p in group]))
        low = max(0., group[0]["mc"] - max(.12, 2.5 * sigma))
        high = group[-1]["mc"] + max(.20, 2.5 * sigma + tail_margin)
        if index:
            low = max(low, .5 * (groups[index - 1][-1]["mc"] + group[0]["mc"]))
        if index + 1 < len(groups):
            high = min(high, .5 * (group[-1]["mc"] + groups[index + 1][0]["mc"]))
        ambiguous = len(group) > 1
        candidate = group[0]
        hosts = {p["host_element"] for p in group}
        rows.append(dict(ion="$" + "/".join(_ion_label(p) for p in group) + "$",
            mass=np.nan if ambiguous else candidate["mass"], mc=center, mc_low=low, mc_up=high,
            color="#7f7f7f" if ambiguous else _ELEMENT_COLORS.get(candidate["host_element"], "#7f7f7f"),
            element=["unranged"] if ambiguous else candidate["element"],
            complex=[1] if ambiguous else candidate["complex"],
            isotope=[0] if ambiguous else candidate["isotope"],
            charge=[0] if ambiguous else [candidate["charge"]],
            candidates=group, ambiguous=ambiguous,
            host_element=next(iter(hosts)) if len(hosts) == 1 else None,
            identity_scope="resolved_ion" if not ambiguous else "shared_host_only" if len(hosts) == 1 else "multiple_hosts"))
    return pd.DataFrame(rows, columns=["ion", "mass", "mc", "mc_low", "mc_up", "color",
        "element", "complex", "isotope", "charge", "candidates", "ambiguous", "host_element", "identity_scope"])


def sample_mc(elements_per_atom, rng, *, sigma=.08, tail_frac=.15, tail_len=.5,
              fallback_mc=None, molecular_prob=0., field_v_nm=35., charge_model="tegg",
              charge_fallback="single", molecular_charge_probs=None, return_identity=False):
    """Sample shared exact isotope/charge/molecular peaks, then response noise.

    Masses follow the neutral-atomic-mass/q convention, in Da/e. ``field_v_nm``
    may be one scalar or a positive finite 1D array in the exact ion order.
    Arrays evaluate p(q|F,e) for every ion; no mean field or field bins are used.
    Isotope composition and empirical molecular branches do not depend on F.
    ``fallback_mc`` is retained for call compatibility but cannot override a
    missing natural isotope composition with a silently invented nominal mass.
    With ``return_identity=True``, return aligned arrays ``mc`` (including
    response noise), ``mass`` (exact neutral mass), ``charge`` and ``kind``.
    """
    sigma = _finite(sigma, "sigma")
    tail_frac = _finite(tail_frac, "tail_frac", maximum=1.)
    tail_len = _finite(tail_len, "tail_len")
    molecular_prob = _finite(molecular_prob, "molecular_prob", maximum=1.)
    elements_per_atom, fields = _element_fields(elements_per_atom, field_v_nm)
    _validate_charge_policy(charge_model, charge_fallback)
    values = np.empty(len(elements_per_atom), dtype=np.float64)
    identity_mass = np.empty(len(elements_per_atom), dtype=np.float64) if return_identity else None
    identity_charge = np.empty(len(elements_per_atom), dtype=np.int32) if return_identity else None
    identity_kind = np.full(len(elements_per_atom), "atomic", dtype="U7") if return_identity else None
    for element in np.unique(elements_per_atom):
        indices = np.flatnonzero(elements_per_atom == element)
        records = _isotope_records(str(element))
        isotope_masses = np.array([row[1] for row in records])
        abundance = np.array([row[2] for row in records])
        masses = isotope_masses[rng.choice(len(records), size=len(indices), p=abundance)]
        element_fields = fields[indices] if isinstance(fields, np.ndarray) else fields
        charges, probabilities = _charge_probs(str(element), field_v_nm=element_fields,
            charge_model=charge_model, charge_fallback=charge_fallback)
        cdf = probabilities.cumsum(axis=-1)
        draws = rng.random(len(indices))
        # Broadcasting handles the scalar-field and ion-by-charge CDFs alike.
        chosen_q = charges[np.minimum((draws[:, None] > cdf).sum(axis=1), len(charges) - 1)]
        branches = _MOLECULAR_BY_ELEM.get(str(element), {})
        if branches and molecular_prob > 0:
            molecular_indices = np.flatnonzero(rng.random(len(indices)) < molecular_prob)
            names = list(branches)
            branch_weights = np.array(list(branches.values()), dtype=float)
            selected = rng.choice(len(names), size=len(molecular_indices), p=branch_weights / branch_weights.sum())
            for branch_index, kind in enumerate(names):
                partner = str(element) if kind == "dimer" else "O" if kind == "oxide" else "H"
                partner_records = _isotope_records(partner)
                q_weights = _molecular_charges(molecular_charge_probs,
                    _ATOMIC_NUMBERS[str(element)] + _ATOMIC_NUMBERS[partner])
                take = molecular_indices[selected == branch_index]
                partner_masses = np.array([row[1] for row in partner_records])
                partner_abundance = np.array([row[2] for row in partner_records])
                masses[take] += partner_masses[rng.choice(len(partner_records), size=len(take), p=partner_abundance)]
                chosen_q[take] = rng.choice(list(q_weights), size=len(take), p=list(q_weights.values()))
                if return_identity:
                    identity_kind[indices[take]] = kind
        if return_identity:
            identity_mass[indices] = masses
            identity_charge[indices] = chosen_q
        base = masses / chosen_q + rng.normal(0., sigma, len(indices))
        take = rng.random(len(indices)) < tail_frac
        base[take] += rng.exponential(tail_len, int(take.sum()))
        values[indices] = base
    # Preserve mass-table precision; writers may choose their declared storage dtype.
    return (dict(mc=values, mass=identity_mass, charge=identity_charge, kind=identity_kind)
            if return_identity else values)


def _field_summary(fields):
    values = np.asarray(fields, dtype=np.float64).reshape(-1)
    if not len(values):
        return dict(count=0, min=None, max=None, mean=None, std=None)
    # Scale before summing to keep summaries finite for valid large inputs.
    scale = float(values.max())
    normalized = values / scale
    return dict(count=len(values), min=float(values.min()), max=scale,
        mean=float(normalized.mean() * scale), std=float(normalized.std() * scale))


def spectrum_model_metadata(elements, *, field_v_nm=35., charge_model="tegg",
                            charge_fallback="single", molecular_prob=0., molecular_charge_probs=None,
                            field_source=None):
    """JSON-compatible provenance, local-field summaries and clipping fractions.

    Per-ion fields require one aligned host in ``elements`` for every field.
    Their charge probabilities report mean p(q|F,e), never p(q|mean(F),e).
    ``field_source`` records the caller's solver/export provenance when known.
    The full field array is not duplicated in this compact model metadata.
    """
    _load_isotopes()
    elements, fields = _element_fields(elements, field_v_nm)
    per_ion = isinstance(fields, np.ndarray)
    _validate_charge_policy(charge_model, charge_fallback)
    _finite(molecular_prob, "molecular_prob", maximum=1.)
    models, molecules = {}, {}
    for element in dict.fromkeys(str(e) for e in elements):
        _isotope_records(element)
        element_fields = fields[elements == element] if per_ion else fields
        charges, probabilities = _charge_probs(element, field_v_nm=element_fields,
            charge_model=charge_model, charge_fallback=charge_fallback)
        if per_ion:
            probabilities = probabilities.mean(axis=0)
        effective_model = ("physical_H1+" if element == "H" else charge_model
            if charge_model == "legacy_fixed" or element in _charge_parameters() else "single_fallback")
        domains = {}
        if effective_model == "tegg":
            for lower in _charge_parameters()[element]:
                low, high = fitted_field_interval(element, lower, parameters=_charge_parameters())
                values = np.atleast_1d(element_fields)
                in_csr_window = (low <= values) & (values <= high)
                in_calculation_scope = (.01 <= values) & (values <= 100.)
                in_accuracy_scope = values <= 70.
                domains[str(lower)] = dict(field_interval_v_nm=[low, high],
                    in_csr_parameter_interval=bool(in_csr_window.all()),
                    in_paper_calculation_field_scope=bool(in_calculation_scope.all()),
                    in_reported_accuracy_field_scope=bool(in_accuracy_scope.all()),
                    in_fitted_domain=bool((in_csr_window & (values >= .01) & in_accuracy_scope).all()),
                    clipped_low_fraction=float((values < low).mean()),
                    clipped_high_fraction=float((values > high).mean()),
                    in_csr_parameter_interval_fraction=float(in_csr_window.mean()),
                    in_paper_calculation_field_scope_fraction=float(in_calculation_scope.mean()),
                    in_reported_accuracy_field_scope_fraction=float(in_accuracy_scope.mean()),
                    in_fitted_domain_fraction=float((in_csr_window & (values >= .01) & in_accuracy_scope).mean()))
        models[element] = dict(model=effective_model,
            charge_probabilities={str(q): float(p) for q, p in zip(charges, probabilities)},
            transition_domains=domains)
        if per_ion:
            models[element]["field_summary_v_nm"] = _field_summary(element_fields)
            models[element]["charge_probability_scope"] = "mean conditional p(q|F,e) over this element's ions"
        if molecular_prob > 0 and element in _MOLECULAR_BY_ELEM:
            branches = _MOLECULAR_BY_ELEM[element]
            molecular_models = {}
            for kind, relative in branches.items():
                partner = element if kind == "dimer" else ("O" if kind == "oxide" else "H")
                probabilities = _molecular_charges(molecular_charge_probs,
                    _ATOMIC_NUMBERS[element] + _ATOMIC_NUMBERS[partner])
                molecular_models[kind] = dict(branch_probability=relative / sum(branches.values()),
                    charge_probabilities={str(q): p for q, p in probabilities.items()})
            molecules[element] = molecular_models
    coefficients = Path(__file__).with_name("FCSR_parameters.csv")
    metadata = dict(schema_version=3 if per_ion else 2, isotope_reference=_REFERENCE_PROVENANCE,
        isotope_table_sha256=hashlib.sha256(Path(_TABLE_PATH).read_bytes()).hexdigest(),
        atomic_charge_model=charge_model, charge_fallback=charge_fallback,
        field_v_nm=None if per_ion else fields,
        field_source=field_source if field_source is not None else
            "supplied ion-aligned local field magnitudes; solver provenance is the caller's responsibility" if per_ion else
            "declared synthetic input; not a measured or solved specimen field",
        charge_reference="Tegg, Stephenson & Cairney 2024, doi:10.1093/mam/ozae047, Table 1 / Eq. 14",
        charge_coefficients_sha256=hashlib.sha256(coefficients.read_bytes()).hexdigest(),
        csr_boundary_policy="clip each adjacent ratio to fitted [1e-4,1e4]; boundary extension is unvalidated",
        paper_calculation_field_interval_v_nm=[.01, 100.],
        paper_reported_accuracy_field_interval_v_nm=[0., 70.],
        molecular_probability=float(molecular_prob),
        molecular_charge_model="empirical declared probabilities; atomic CSR curves are not applied to molecules",
        molecular_models=molecules,
        mass_convention="neutral atomic masses summed then divided by charge; no electron-mass correction",
        per_element=models)
    if per_ion:
        metadata.update(field_mode="per_ion", field_unit="V/nm",
            field_summary_v_nm=_field_summary(fields),
            field_alignment="one field per supplied host element, in the same ion order",
            field_values_sha256=hashlib.sha256(fields.astype("<f8", copy=False).tobytes()).hexdigest())
    return metadata
