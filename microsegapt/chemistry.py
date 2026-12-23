"""Fixed chemical descriptors used by the published 12-feature input.

Ten element attributes use the original whole-table normalization. The model
adds an availability flag and log-transformed mass-to-charge. The numerical
table and normalization are preserved for checkpoint compatibility.
"""
from __future__ import annotations

import re

import numpy as np

# Attribute order of every row in _TABLE (and of the descriptor vector).
PHYSCHEM_ATTRIBUTES = [
    "electronegativity_pauling",   # bond polarity / chemistry contrast
    "atomic_radius_pm",            # Slater empirical radius
    "valence_electrons",           # group-based count (s+d for transition metals)
    "ionization_energy_ev",        # 1st ionization energy
    "electron_affinity_ev",        # unbound anions -> 0.0
    "molar_volume_cm3",            # solid-state molar volume
    "group",                       # periodic-table group (f-block -> 3)
    "period",
    "block",                       # s=0, p=1, d=2, f=3
    "mass_amu",
]
PHYSCHEM_DIM = len(PHYSCHEM_ATTRIBUTES)

_S, _P, _D, _F = 0.0, 1.0, 2.0, 3.0

#            symbol:  (chi,   r_pm, val,  IE_eV,  EA_eV,  Vm,    grp, per, blk, mass)
_TABLE = {
    "H":  (2.20,  25.0,  1.0, 13.598, 0.754, 11.42,  1.0, 1.0, _S,   1.008),
    "Li": (0.98, 145.0,  1.0,  5.392, 0.618, 13.02,  1.0, 2.0, _S,   6.94),
    "Be": (1.57, 105.0,  2.0,  9.323, 0.0,    4.85,  2.0, 2.0, _S,   9.012),
    "B":  (2.04,  85.0,  3.0,  8.298, 0.280,  4.39, 13.0, 2.0, _P,  10.81),
    "C":  (2.55,  70.0,  4.0, 11.260, 1.262,  5.29, 14.0, 2.0, _P,  12.011),
    "N":  (3.04,  65.0,  5.0, 14.534, 0.0,   13.54, 15.0, 2.0, _P,  14.007),
    "O":  (3.44,  60.0,  6.0, 13.618, 1.461, 17.36, 16.0, 2.0, _P,  15.999),
    "F":  (3.98,  50.0,  7.0, 17.423, 3.401, 11.20, 17.0, 2.0, _P,  18.998),
    "Na": (0.93, 180.0,  1.0,  5.139, 0.548, 23.78,  1.0, 3.0, _S,  22.990),
    "Mg": (1.31, 150.0,  2.0,  7.646, 0.0,   14.00,  2.0, 3.0, _S,  24.305),
    "Al": (1.61, 125.0,  3.0,  5.986, 0.433, 10.00, 13.0, 3.0, _P,  26.982),
    "Si": (1.90, 110.0,  4.0,  8.152, 1.390, 12.06, 14.0, 3.0, _P,  28.085),
    "P":  (2.19, 100.0,  5.0, 10.487, 0.746, 17.02, 15.0, 3.0, _P,  30.974),
    "S":  (2.58, 100.0,  6.0, 10.360, 2.077, 15.49, 16.0, 3.0, _P,  32.06),
    "Cl": (3.16, 100.0,  7.0, 12.968, 3.613, 17.39, 17.0, 3.0, _P,  35.45),
    "K":  (0.82, 220.0,  1.0,  4.341, 0.501, 45.94,  1.0, 4.0, _S,  39.098),
    "Ca": (1.00, 180.0,  2.0,  6.113, 0.025, 26.20,  2.0, 4.0, _S,  40.078),
    "Sc": (1.36, 160.0,  3.0,  6.561, 0.188, 15.00,  3.0, 4.0, _D,  44.956),
    "Ti": (1.54, 140.0,  4.0,  6.828, 0.079, 10.64,  4.0, 4.0, _D,  47.867),
    "V":  (1.63, 135.0,  5.0,  6.746, 0.525,  8.32,  5.0, 4.0, _D,  50.942),
    "Cr": (1.66, 140.0,  6.0,  6.767, 0.666,  7.23,  6.0, 4.0, _D,  51.996),
    "Mn": (1.55, 140.0,  7.0,  7.434, 0.0,    7.35,  7.0, 4.0, _D,  54.938),
    "Fe": (1.83, 140.0,  8.0,  7.902, 0.151,  7.09,  8.0, 4.0, _D,  55.845),
    "Co": (1.88, 135.0,  9.0,  7.881, 0.662,  6.67,  9.0, 4.0, _D,  58.933),
    "Ni": (1.91, 135.0, 10.0,  7.640, 1.156,  6.59, 10.0, 4.0, _D,  58.693),
    "Cu": (1.90, 135.0, 11.0,  7.726, 1.235,  7.11, 11.0, 4.0, _D,  63.546),
    "Zn": (1.65, 135.0, 12.0,  9.394, 0.0,    9.16, 12.0, 4.0, _D,  65.38),
    "Ga": (1.81, 130.0,  3.0,  5.999, 0.430, 11.80, 13.0, 4.0, _P,  69.723),
    "Ge": (2.01, 125.0,  4.0,  7.899, 1.233, 13.63, 14.0, 4.0, _P,  72.630),
    "As": (2.18, 115.0,  5.0,  9.789, 0.804, 12.95, 15.0, 4.0, _P,  74.922),
    "Y":  (1.22, 180.0,  3.0,  6.217, 0.307, 19.88,  3.0, 5.0, _D,  88.906),
    "Zr": (1.33, 155.0,  4.0,  6.634, 0.426, 14.02,  4.0, 5.0, _D,  91.224),
    "Nb": (1.60, 145.0,  5.0,  6.759, 0.893, 10.83,  5.0, 5.0, _D,  92.906),
    "Mo": (2.16, 145.0,  6.0,  7.092, 0.748,  9.38,  6.0, 5.0, _D,  95.95),
    "Ru": (2.20, 130.0,  8.0,  7.360, 1.050,  8.17,  8.0, 5.0, _D, 101.07),
    "Rh": (2.28, 135.0,  9.0,  7.459, 1.137,  8.28,  9.0, 5.0, _D, 102.906),
    "Pd": (2.20, 140.0, 10.0,  8.337, 0.562,  8.56, 10.0, 5.0, _D, 106.42),
    "Ag": (1.93, 160.0, 11.0,  7.576, 1.302, 10.27, 11.0, 5.0, _D, 107.868),
    "Cd": (1.69, 155.0, 12.0,  8.994, 0.0,   13.00, 12.0, 5.0, _D, 112.414),
    "In": (1.78, 155.0,  3.0,  5.786, 0.404, 15.76, 13.0, 5.0, _P, 114.818),
    "Sn": (1.96, 145.0,  4.0,  7.344, 1.112, 16.29, 14.0, 5.0, _P, 118.710),
    "Sb": (2.05, 145.0,  5.0,  8.608, 1.046, 18.19, 15.0, 5.0, _P, 121.760),
    "La": (1.10, 195.0,  3.0,  5.577, 0.470, 22.39,  3.0, 6.0, _F, 138.905),
    "Ce": (1.12, 185.0,  4.0,  5.539, 0.500, 20.69,  3.0, 6.0, _F, 140.116),
    "Hf": (1.30, 155.0,  4.0,  6.825, 0.017, 13.44,  4.0, 6.0, _D, 178.49),
    "Ta": (1.50, 145.0,  5.0,  7.550, 0.322, 10.85,  5.0, 6.0, _D, 180.948),
    "W":  (2.36, 135.0,  6.0,  7.864, 0.815,  9.47,  6.0, 6.0, _D, 183.84),
    "Re": (1.90, 135.0,  7.0,  7.834, 0.150,  8.86,  7.0, 6.0, _D, 186.207),
    "Os": (2.20, 130.0,  8.0,  8.438, 1.100,  8.42,  8.0, 6.0, _D, 190.23),
    "Ir": (2.20, 135.0,  9.0,  8.967, 1.565,  8.52,  9.0, 6.0, _D, 192.217),
    "Pt": (2.28, 135.0, 10.0,  8.959, 2.128,  9.09, 10.0, 6.0, _D, 195.084),
    "Au": (2.54, 135.0, 11.0,  9.226, 2.309, 10.21, 11.0, 6.0, _D, 196.967),
    "Pb": (2.33, 180.0,  4.0,  7.417, 0.364, 18.26, 14.0, 6.0, _P, 207.2),
}

# Fixed whole-table normalisation constants (computed once at import). Using table-wide, not
# per-run, statistics is what keeps the encoding of e.g. "Ni" bit-identical on every tip.
_RAW = np.array(list(_TABLE.values()), dtype=np.float64)
_MEAN = _RAW.mean(axis=0)
_STD = _RAW.std(axis=0) + 1e-8

_SYMBOL_RE = re.compile(r"([A-Z][a-z]?)")
_warned_unknown: set[str] = set()
# APT pseudo-elements that must NOT be parsed as chemistry ('Noise' would otherwise hit N).
_NON_ELEMENTS = {"noise", "unknown", "unranged", "none", "background", "bg", "other", "rest"}


def normalize_symbol(name: str) -> str | None:
    """Extract the leading element symbol from a bundle element name ('AL', 'al3+', 'TiO' -> 'Ti')."""
    s = str(name).strip()
    if not s or s.lower() in _NON_ELEMENTS:
        return None
    s = s[0].upper() + s[1:].lower() if len(s) > 1 else s.upper()
    m = _SYMBOL_RE.match(s)
    if not m:
        return None
    sym = m.group(1)
    if sym in _TABLE:
        return sym
    # Two-letter match failed the table (e.g. 'Cx' from 'CX') -> retry the single letter.
    if len(sym) == 2 and sym[0] in _TABLE:
        return sym[0]
    return sym if sym in _TABLE else None


def descriptor_row(name: str) -> np.ndarray:
    """Z-scored (PHYSCHEM_DIM,) descriptor for one element name; unknown -> zeros (= table mean)."""
    sym = normalize_symbol(name)
    if sym is None:
        key = str(name)
        if key not in _warned_unknown:
            _warned_unknown.add(key)
            print(f"[MicroSegAPT] element_descriptors: unknown element '{name}' -> mean descriptor (zeros).",
                  flush=True)
        return np.zeros(PHYSCHEM_DIM, dtype=np.float32)
    raw = np.asarray(_TABLE[sym], dtype=np.float64)
    return ((raw - _MEAN) / _STD).astype(np.float32)
