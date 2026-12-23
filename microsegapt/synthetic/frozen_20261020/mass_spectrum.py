"""Realistic per-atom m/c sampling for the synthetic bank.

Real APT mass spectra are not single nominal peaks: each element has several ISOTOPES (natural
abundance), evaporates in several CHARGE STATES (m/c = isotope_mass / charge), and each peak has
finite resolution plus an asymmetric THERMAL TAIL toward higher m/c (late/low-energy evaporation),
on top of a small background. A no-ranging model (input-mode coords_mc) that trains on clean
nominal peaks cannot transfer to this, so we sample a physically realistic m/c per atom instead.

Isotope masses + natural abundances come from the bundled ``isotopeTable.h5`` (columns element,
isotope, weight, abundance). Peak shape follows the user's mass-spectrum model (Gaussian core +
one-sided exponential tail). Charge-state fractions are element-dependent (refractory metals skew
to higher charge, noble metals to lower), with a transition-metal default.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_TABLE_PATH = os.path.join(os.path.dirname(__file__), "isotopeTable.h5")
_ISO_CACHE: dict | None = None

# dominant APT charge-state fractions {charge: prob}; default = transition metals (2+ dominant)
_CHARGE_DEFAULT = {1: 0.35, 2: 0.50, 3: 0.15}
_CHARGE_BY_ELEM = {
    "Al": {1: 0.45, 2: 0.45, 3: 0.10}, "Mg": {1: 0.55, 2: 0.45}, "Li": {1: 0.7, 2: 0.3},
    "Si": {1: 0.5, 2: 0.5}, "Cu": {1: 0.5, 2: 0.5}, "Au": {1: 0.6, 2: 0.4}, "Zn": {1: 0.5, 2: 0.5},
    "W": {2: 0.35, 3: 0.5, 4: 0.15}, "Nb": {2: 0.35, 3: 0.55, 4: 0.10},
    "Mo": {2: 0.4, 3: 0.5, 4: 0.1}, "Ta": {2: 0.35, 3: 0.55, 4: 0.10},
    "Hf": {2: 0.40, 3: 0.50, 4: 0.10}, "Re": {2: 0.35, 3: 0.50, 4: 0.15},
    "Zr": {1: 0.10, 2: 0.45, 3: 0.40, 4: 0.05},
}

# Molecular/complex-ion propensity per element: relative weights for (dimer M2, oxide MO,
# hydride MH). Real laser-mode Al/Si/oxide spectra are dominated by such complex ions; a
# ranging model trained only on atomic peaks cannot transfer to them. Elements not listed
# emit essentially no molecular ions in metallic systems.
_MOLECULAR_BY_ELEM = {
    "Al": {"dimer": 0.2, "oxide": 0.5, "hydride": 0.3}, "Mg": {"oxide": 0.5, "hydride": 0.5},
    "Si": {"dimer": 0.6, "hydride": 0.4}, "Ti": {"oxide": 0.8, "hydride": 0.2},
    "Cr": {"dimer": 0.3, "oxide": 0.7}, "Fe": {"dimer": 0.3, "oxide": 0.7},
    "Nb": {"oxide": 1.0}, "Mo": {"oxide": 1.0}, "W": {"oxide": 1.0},
    "Ni": {"dimer": 0.5, "hydride": 0.5}, "Cu": {"dimer": 1.0}, "Zn": {"dimer": 1.0},
    "Hf": {"oxide": 0.9, "hydride": 0.1}, "Zr": {"oxide": 0.8, "hydride": 0.2},
    "Y": {"oxide": 1.0}, "Ta": {"oxide": 1.0}, "Re": {"oxide": 1.0},
}
_MOL_MASS_DELTA = {"oxide": 15.999, "hydride": 1.008}   # dimer handled as 2x isotope mass

_ELEMENT_COLORS = {
    "Ag": "#c7c7c7", "Al": "#4e79a7", "Au": "#edc948", "B": "#8c564b",
    "C": "#303030", "Co": "#e15759", "Cr": "#59a14f", "Cu": "#f28e2b",
    "Fe": "#9c755f", "Hf": "#6b6ecf", "Li": "#af7aa1", "Mg": "#76b7b2",
    "Mn": "#bcbd22", "Mo": "#b07aa1", "Nb": "#ff9da7", "Ni": "#bab0ab",
    "O": "#e15759", "P": "#ff7f0e", "Pt": "#aec7e8", "Re": "#7f7f7f",
    "Sc": "#17becf", "Si": "#8cd17d", "Sn": "#c49c94", "Ta": "#9467bd",
    "Ti": "#499894", "V": "#2ca02c", "W": "#79706e", "Y": "#98df8a",
    "Zn": "#d4a6c8", "Zr": "#1f9e89",
}


def _load_isotopes() -> dict:
    """element symbol -> (isotope masses [Da], abundance probabilities)."""
    global _ISO_CACHE
    if _ISO_CACHE is not None:
        return _ISO_CACHE
    df = pd.read_hdf(_TABLE_PATH)
    out = {}
    for el, g in df.groupby("element"):
        w = g["weight"].to_numpy(dtype=float)
        a = g["abundance"].to_numpy(dtype=float)
        a = a / a.sum() if a.sum() > 0 else np.ones_like(a) / len(a)
        out[str(el)] = (w, a)
    _ISO_CACHE = out
    return out


def _charge_probs(elem: str):
    d = _CHARGE_BY_ELEM.get(elem, _CHARGE_DEFAULT)
    ch = np.array(list(d.keys()), dtype=int)
    p = np.array(list(d.values()), dtype=float)
    return ch, p / p.sum()


def synthetic_range_rows(elements, *, sigma=0.13, tail_margin=0.25,
                         molecular_prob=0.0, min_abundance=0.01):
    """Return a PyCCAPT-style range table matched to :func:`sample_mc`.

    The old synthetic-bank range writer emitted one singly charged nominal peak per element,
    even though ``sample_mc`` emits natural isotopes and element-specific charge states.  These
    rows cover the actual atomic peak families and, when molecular ions are enabled, the dominant
    complex-ion peaks too.  Nearly coincident peaks are collapsed into an explicitly ambiguous
    multi-element range rather than silently assigning the overlap to one element.

    Ranges are clipped at neighbouring peak midpoints, so the table never contains overlapping
    intervals.  Thermal-tail ions outside a defensible range remain un-ranged, as they would in a
    manually curated experimental range file.
    """
    iso = _load_isotopes()
    peaks = []
    for elem in [str(e) for e in elements]:
        if elem in iso:
            masses, abundance = iso[elem]
        else:
            masses = np.asarray([50.0], dtype=float)
            abundance = np.asarray([1.0], dtype=float)
        charges, charge_prob = _charge_probs(elem)
        for mass, natural_p in zip(masses, abundance):
            if float(natural_p) < float(min_abundance):
                continue
            for charge, charge_p in zip(charges, charge_prob):
                peaks.append({
                    "mc": float(mass) / int(charge),
                    "weight": float(natural_p) * float(charge_p),
                    "element": elem,
                    "isotope": int(round(float(mass))),
                    "charge": int(charge),
                    "complex": 1,
                    "alias": elem,
                })
        if molecular_prob > 0 and elem in _MOLECULAR_BY_ELEM:
            major_mass = float(masses[int(np.argmax(abundance))])
            for kind, relative_p in _MOLECULAR_BY_ELEM[elem].items():
                mol_mass = 2.0 * major_mass if kind == "dimer" else major_mass + _MOL_MASS_DELTA[kind]
                alias = f"{elem}2" if kind == "dimer" else f"{elem}{'O' if kind == 'oxide' else 'H'}"
                for charge, charge_p in ((1, 0.6), (2, 0.4)):
                    peaks.append({
                        "mc": mol_mass / charge,
                        "weight": float(molecular_prob) * float(relative_p) * charge_p,
                        "element": elem,
                        "isotope": int(round(major_mass)),
                        "charge": charge,
                        "complex": 2 if kind == "dimer" else 1,
                        "alias": alias,
                    })

    peaks.sort(key=lambda x: x["mc"])
    merge_tol = max(0.08, 1.25 * float(sigma))
    groups = []
    for peak in peaks:
        if groups and peak["mc"] - groups[-1][-1]["mc"] <= merge_tol:
            groups[-1].append(peak)
        else:
            groups.append([peak])

    grouped = []
    for group in groups:
        weights = np.asarray([max(float(p["weight"]), 1e-12) for p in group])
        center = float(np.average([p["mc"] for p in group], weights=weights))
        grouped.append((center, group))

    low_width = max(0.12, 2.5 * float(sigma))
    high_width = max(0.20, 2.5 * float(sigma) + float(tail_margin))
    rows = []
    for i, (center, group) in enumerate(grouped):
        prev_mid = -np.inf if i == 0 else 0.5 * (grouped[i - 1][0] + center)
        next_mid = np.inf if i + 1 == len(grouped) else 0.5 * (center + grouped[i + 1][0])
        mc_low = max(center - low_width, prev_mid)
        mc_up = min(center + high_width, next_mid)
        elems = list(dict.fromkeys(p["element"] for p in group))
        aliases = list(dict.fromkeys(p["alias"] for p in group))
        charges = list(dict.fromkeys(int(p["charge"]) for p in group))
        isotopes = list(dict.fromkeys(int(p["isotope"]) for p in group))
        complexes = [1 for _ in elems]
        if len(group) == 1:
            ion = f"${aliases[0]}^+$" if charges[0] == 1 else f"${aliases[0]}^{{{charges[0]}+}}$"
            complexes = [int(group[0]["complex"])]
        else:
            ion = "$" + "/".join(aliases) + "$"
        rows.append({
            "ion": ion,
            "mass": float(center * charges[0]) if len(charges) == 1 else float(center),
            "mc": center,
            "mc_low": float(mc_low),
            "mc_up": float(mc_up),
            "color": _ELEMENT_COLORS.get(elems[0], "#7f7f7f") if len(elems) == 1 else "#7f7f7f",
            "element": elems,
            "complex": complexes,
            "isotope": isotopes,
            "charge": charges,
        })
    return pd.DataFrame(rows, columns=[
        "ion", "mass", "mc", "mc_low", "mc_up", "color",
        "element", "complex", "isotope", "charge",
    ])


def sample_mc(elements_per_atom, rng, *, sigma=0.08, tail_frac=0.15, tail_len=0.5,
              fallback_mc=None, molecular_prob=0.0):
    """Per-atom m/c (Da) with isotope splitting, charge states, resolution + thermal tail.

    elements_per_atom : (N,) array of element SYMBOLS (e.g. from system.elements[eids]).
    Vectorised per unique element. Unknown elements fall back to ``fallback_mc`` (dict symbol->Da)
    or a nominal 50 Da.

    molecular_prob : probability that a prone element (see _MOLECULAR_BY_ELEM) evaporates as a
    molecular/complex ion (dimer M2+, oxide MO+, hydride MH+) instead of an atomic ion. The atom's
    species LABEL stays the element -- only the recorded m/c moves to the complex-ion peak, exactly
    as a mis-decomposed molecular ion appears in a real ranged dataset.
    """
    elements_per_atom = np.asarray(elements_per_atom)
    n = elements_per_atom.shape[0]
    iso = _load_isotopes()
    mc = np.empty(n, dtype=np.float64)
    for elem in np.unique(elements_per_atom):
        idx = np.flatnonzero(elements_per_atom == elem)
        m = idx.size
        if str(elem) in iso:
            w, a = iso[str(elem)]
            masses = w[rng.choice(len(w), size=m, p=a)]                 # isotope by abundance
            ch, cp = _charge_probs(str(elem))
            charges = ch[rng.choice(len(ch), size=m, p=cp)]             # charge state
            mol = _MOLECULAR_BY_ELEM.get(str(elem))
            if mol and molecular_prob > 0:
                take = rng.random(m) < molecular_prob
                if take.any():
                    kinds = list(mol.keys())
                    kp = np.array([mol[k] for k in kinds], float); kp /= kp.sum()
                    kchoice = rng.choice(len(kinds), size=int(take.sum()), p=kp)
                    extra = np.where(np.array(kinds)[kchoice] == "dimer",
                                     w[rng.choice(len(w), size=int(take.sum()), p=a)],
                                     np.array([_MOL_MASS_DELTA.get(kinds[k], 0.0) for k in kchoice]))
                    masses = masses.copy()
                    masses[take] = masses[take] + extra
                    # complex ions are mostly 1+/2+ regardless of the element's atomic skew
                    charges = charges.copy()
                    charges[take] = rng.choice([1, 2], size=int(take.sum()), p=[0.6, 0.4])
            base = masses / charges
        else:
            fb = 50.0 if fallback_mc is None else float(fallback_mc.get(str(elem), 50.0))
            base = np.full(m, fb)
        base = base + rng.normal(0.0, sigma, m)                          # finite resolution
        tail = rng.random(m) < tail_frac                                # asymmetric thermal tail (high m/c)
        base[tail] += rng.exponential(tail_len, int(tail.sum()))
        mc[idx] = base
    return mc.astype(np.float32)
