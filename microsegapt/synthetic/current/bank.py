"""Unified physically-randomised synthetic APT bank across material families (v22).

A single generator parameterised by (lattice x ordering-model x chemistry) so one framework
covers every family in the universal-model spec, with a SHARED, independently-randomised APT
degradation pipeline. Fast (lattice-based, no full TAPSim); intended for GT-supervised training.

Lattices          : FCC, BCC, HCP (each returns per-site sublattice labels).
Ordering models   : L1_2, D0_22 (gamma''-like), L1_0, B2, D0_3, CSRO, comp_cluster
                    (composition-only, no order), struct_domain (order-only, no composition
                    contrast), none (negative control).
Alloy presets     : literature-backed aluminium, steel/nuclear, Ni/Co superalloy, Ti/Zr/Mg,
                    refractory, HEA, magnetic and shape-memory families, plus composition-only,
                    structure-only, defect-cooccurrence and negative controls. Each new material
                    carries DOI provenance in its generated metadata.

Randomised INDEPENDENTLY per tip (see SynthConfig): phase fraction & number of phases;
precipitate radius / aspect ratio / morphology; overlap & connectedness; interface thickness;
lattice orientation; lattice mismatch & elastic distortion; detection efficiency; anisotropic
x/y/z resolution; trajectory aberration & local magnification; coordinate scaling &
reconstruction distortion; missing atoms & correlated multi-hit loss; mass-ranging uncertainty;
background ions & composition noise.

The physics of D0_22 / D0_3 / CSRO are cheap APPROXIMATIONS (documented at each model) chosen to
produce a distinct, learnable structural/chemical signature, not to reproduce exact structure
factors. GT membership is geometric; chemical enrichment softens across a randomised interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace

import numpy as np
from scipy.spatial import cKDTree

from .mass_spectrum import sample_mc, spectrum_model_metadata

# ---- element mass-to-charge table (Da, singly-charged nominal peak) ------------------------
_MC = {
    "Ag": 107.9, "Al": 27.0, "Au": 197.0, "B": 10.8, "C": 12.0, "Co": 59.0,
    "Cr": 52.0, "Cu": 63.0, "Fe": 56.0, "Ge": 72.6, "Hf": 178.5, "Li": 7.0, "Mg": 24.0,
    "Mn": 54.9, "Mo": 96.0, "Nb": 93.0, "Ni": 58.0, "O": 16.0, "P": 31.0,
    "Pt": 195.1, "Re": 186.2, "Ru": 101.1, "Sc": 45.0, "Si": 28.0,
    "Sn": 118.7, "Ta": 180.9, "Ti": 48.0, "V": 50.9, "W": 184.0,
    "Y": 88.9, "Zn": 64.0, "Zr": 91.2,
}


# ================================ lattices ================================================
def fcc_lattice(k0):
    """FCC: 4-atom basis. sublattice 0=corner, 1/2/3 = the three face-centres."""
    rng = range(-k0, k0 + 1)
    cells = np.array([[i, j, k] for i in rng for j in rng for k in rng], dtype=np.float64)
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    coords = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    sub = np.tile(np.arange(4), len(cells))
    return coords, sub


def bcc_lattice(k0):
    """BCC: 2-atom basis. sublattice 0=corner, 1=body-centre."""
    rng = range(-k0, k0 + 1)
    cells = np.array([[i, j, k] for i in rng for j in rng for k in rng], dtype=np.float64)
    basis = np.array([[0, 0, 0], [.5, .5, .5]])
    coords = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    sub = np.tile(np.arange(2), len(cells))
    return coords, sub


def hcp_lattice(k0):
    """HCP: hexagonal cell, 2-atom basis A/B. sublattice 0=A, 1=B. c/a = 1.633."""
    a1 = np.array([1.0, 0.0, 0.0]); a2 = np.array([0.5, np.sqrt(3) / 2, 0.0]); c = np.array([0.0, 0.0, 1.633])
    basis = np.array([[0, 0, 0], [1 / 3, 2 / 3, 0.5]]) @ np.array([a1, a2, c])
    rng = range(-k0, k0 + 1)
    cz = range(-int(k0 / 1.633) - 1, int(k0 / 1.633) + 2)
    cells = np.array([i * a1 + j * a2 + k * c for i in rng for j in rng for k in cz], dtype=np.float64)
    coords = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    sub = np.tile(np.arange(2), len(cells))
    # clip to a roughly cubic block
    m = (np.abs(coords[:, 0]) <= k0) & (np.abs(coords[:, 1]) <= k0) & (np.abs(coords[:, 2]) <= k0)
    return coords[m], sub[m]


LATTICES = {"fcc": fcc_lattice, "bcc": bcc_lattice, "hcp": hcp_lattice}


# ================================ system / phase specs ====================================
@dataclass
class PhaseSpec:
    kind: str                       # ordering model (see assign_phase)
    label: int                      # per-atom GT id for this phase population (1,2,...)
    corner: dict = field(default_factory=dict)   # sublattice-0 composition (ordered phases)
    other: dict = field(default_factory=dict)    # remaining sublattices' composition
    solute: str = ""                # enriched species for comp_cluster
    solute_frac: float = 0.5        # target solute fraction inside a comp_cluster
    order_p: float = 0.9            # ordering completeness (1=perfect, <1 = partial/CSRO)
    radius_scale: float = 1.0       # phase-specific size relative to the sampled population
    aspect_scale: tuple = (1.0, 1.0, 1.0)  # sphere=(1,1,1), plate=(2,2,.25), needle=(.4,.4,3)
    interface_scale: float = 1.0     # phase-specific diffuse-interface width
    segregation_solute: str = ""     # optional solute decorating this phase interface
    segregation_frac: float = 0.0    # peak probability at the interface
    segregation_width_scale: float = 1.5  # atmosphere width relative to interface thickness
    particle_plan: object = None     # optional callable(rng, cfg) -> [(radius_lu, aspect)]


@dataclass
class AlloySystem:
    name: str
    lattice: str
    a_nm: float
    elements: list
    matrix: dict                    # matrix composition (symbol -> fraction)
    phases: list                    # list[PhaseSpec]
    material_class: str = ""
    literature_dois: tuple = ()


@dataclass
class SynthConfig:
    k0: int = 13
    n_precip: int = 3               # per phase population
    radii_lu: list = field(default_factory=list)
    aspects: list = field(default_factory=list)
    interface_lu: float = 1.2
    misfit: float = 0.003
    det_eff: float = 0.6
    noise_xy_lu: float = 0.12
    noise_z_lu: float = 0.06
    local_mag: float = 0.01
    scale_xyz: tuple = (1.0, 1.0, 1.0)
    z_shear: float = 0.0
    multihit_frac: float = 0.02
    mass_sigma: float = 0.10
    mass_field_v_nm: float = 35.0  # declared synthetic field, not a measured material property
    mass_charge_model: str = "tegg"
    mass_charge_fallback: str = "single"  # warned and recorded when coefficients are absent
    swap_frac: float = 0.01
    swap_inflow_cap: float = 0.0    # >0: mis-ranged ions moved INTO an element <= cap x its true count (0 = off)
    bg_frac: float = 0.01
    comp_jitter: float = 0.15
    comp_fluct: float = 0.0         # smooth random composition-fluctuation amplitude (neg. controls)
    has_phase: bool = True
    force_all_phases: bool = False   # targeted multiclass banks: bypass random single-phase dropout
    seed: int = 0
    strong_defect: bool = False     # free-volume + structural-disorder GB/dislocation CORE (not just elastic strain)
    # V54 matched-control switch. The default preserves every legacy bank.
    # False consumes the same morphology/degradation draws but omits structural
    # displacement, core disorder, defect labels and local excess-volume loss.
    defect_enabled: bool = True
    noise_scale: float = 1.0        # curriculum multiplier on coordinate-resolution noise (1.0 = current)
    # ---- structured-artifact realism (all default 0/off = legacy behaviour) ----
    phase_mag: float = 0.0          # per-precipitate local magnification: <0 focus (low-field precip,
    #                                 density excess), >0 defocus (high-field, depletion) -- lateral
    chromatic_lu: float = 0.0       # chromatic aberration: systematic depth shift of the most
    #                                 precipitate-specific species (Marquis 2008)
    pole_axes: int = 0              # crystallographic pole tubes (low-density z-cylinders)
    pole_depth: float = 0.0         # max detection loss at a pole centre (0..1)
    pole_r_lu: float = 2.5          # pole tube radius (lu)
    zone_depth: float = 0.0         # zone-line strip (between the first two poles) detection loss
    fov_falloff: float = 0.0        # radial detector-efficiency falloff toward the FOV edge
    n_dead_zones: int = 0           # dead detector patches (xy discs of reduced efficiency)
    multihit_bias: float = 0.0      # 0=uniform pileup seeds; >0 biases loss to one prone species
    mol_frac: float = 0.0           # molecular/complex-ion fraction for prone elements
    swap_tau: float = 0.0           # 0=legacy uniform mis-ranging; >0 = m/c-proximity-weighted (Da)
    # A718 gamma'' is plate-like D0_22, not a second copy of the gamma' spheres.  Its in-plane
    # radius is allowed to be larger so the *volume fraction* remains comparable despite the
    # thin axis (the clean GT contains ~0.485% gamma' and ~0.339% gamma'').
    a718_phase2_radius_scale: float = 1.0
    a718_phase2_plate_scale: float = 1.0
    # Physical specimen envelope.  The old bank emitted a rectangular crystal block, whereas
    # the TAPSim node-file generators carve a tapered shank capped by a hemisphere.  Apply the
    # same envelope before detector loss so phase, defect and observability targets stay aligned.
    specimen_shape: str = "apt_tip"  # apt_tip (default) or block (explicit legacy control)
    tip_radius_scale: float = 0.72    # fraction of the source block's half-width at the base
    tip_cone_length_scale: float = 2.0
    tip_hemi_base_fraction: float = 0.40
    # Bank-v4 provenance.  These fields do not alter the physical generator directly; they make
    # paired clean/degraded specimens and requested prevalence auditable in every saved manifest.
    degradation_view: str = "degraded"
    degradation_profile: str = "default"
    target_prevalence: float = -1.0
    pair_seed: int = -1
    gb_topology: str = "planar"     # planar | curved | triple (polycrystal systems only)
    selected_phase_labels: tuple = ()  # optional deterministic single-/multi-phase profile
    hard_negative_mode: str = ""   # labelled-null chemistry/ordering stressor
    ordering_pair_index: int = -1
    ordering_pair_role: str = ""
    precipitate_edge_bias: float = 0.0  # fraction of particles biased toward a cropped tip edge

    @staticmethod
    def sample(seed, negative_prob=0.12, max_precip=10, difficulty=1.0, strong_defect=False,
               force_all_phases=False):
        rng = np.random.default_rng(seed)
        # Always consume the null-draw RNG value to keep the remaining morphology
        # randomisation reproducible, but override its outcome for a deliberately
        # forced multiclass control.  Previously ``force_all_phases`` bypassed only
        # per-phase dropout in ``generate``: a 12% null draw still set n_precip=0,
        # yielding an all-matrix tip in a bank advertised as all-phase.
        has_phase = bool(rng.random() > negative_prob or force_all_phases)
        # A real APT needle normally intersects a population of precipitates, not one oversized
        # particle centred in a box.  Use several log-uniform sizes so each tip contains both fine
        # and coarse particles without driving the precipitate fraction toward one.
        min_precip = min(4, max(int(max_precip), 1))
        n_precip = int(rng.integers(min_precip, max(int(max_precip), 1) + 1)) if has_phase else 0
        radii = [float(np.exp(rng.uniform(np.log(2.0), np.log(6.0)))) for _ in range(n_precip)]
        aspects = [tuple(float(x) for x in rng.uniform(0.6, 1.6, size=3)) for _ in range(n_precip)]
        noise_scale = float(0.3 + 0.7 * difficulty)          # curriculum: dense+quiet early, full noise at difficulty=1
        det_lo = 0.45 + 0.40 * (1.0 - difficulty)            # detection-efficiency floor ramps down as difficulty rises
        _has_poles = rng.random() < 0.6                      # poles/zone lines present in most real tips
        return SynthConfig(
            k0=int(rng.integers(11, 18)), n_precip=n_precip, radii_lu=radii, aspects=aspects,
            interface_lu=float(rng.uniform(0.5, 2.5)), misfit=float(rng.uniform(0.0, 0.006)),
            det_eff=float(rng.uniform(det_lo, 0.9)), noise_xy_lu=float(rng.uniform(0.05, 0.25)),
            noise_z_lu=float(rng.uniform(0.03, 0.15)), local_mag=float(rng.uniform(0.0, 0.03)),
            scale_xyz=tuple(float(x) for x in rng.uniform(0.95, 1.05, size=3)),
            z_shear=float(rng.uniform(-0.03, 0.03)), multihit_frac=float(rng.uniform(0.0, 0.05)),
            mass_sigma=float(rng.uniform(0.05, 0.15)), swap_frac=float(rng.uniform(0.0, 0.03)),
            bg_frac=float(rng.uniform(0.0, 0.03)), comp_jitter=float(rng.uniform(0.0, 0.25)),
            comp_fluct=(0.0 if has_phase else float(rng.uniform(0.0, 0.4))),
            has_phase=has_phase, force_all_phases=bool(force_all_phases), seed=int(seed),
            strong_defect=bool(strong_defect), noise_scale=noise_scale,
            phase_mag=float(rng.uniform(-0.12, 0.12)),
            chromatic_lu=float(rng.uniform(0.0, 0.25)),
            pole_axes=int(rng.integers(1, 4)) if _has_poles else 0,
            pole_depth=float(rng.uniform(0.2, 0.7)) if _has_poles else 0.0,
            pole_r_lu=float(rng.uniform(1.5, 4.0)),
            zone_depth=float(rng.uniform(0.0, 0.35)) if _has_poles else 0.0,
            fov_falloff=float(rng.uniform(0.0, 0.25)),
            n_dead_zones=int(rng.integers(0, 3)),
            multihit_bias=float(rng.uniform(0.0, 0.8)),
            mol_frac=float(rng.uniform(0.0, 0.15)),
            swap_tau=float(rng.uniform(0.8, 2.5)),
            a718_phase2_radius_scale=float(rng.uniform(1.00, 1.40)),
            a718_phase2_plate_scale=float(rng.uniform(0.50, 0.80)),
            specimen_shape="apt_tip",
            tip_radius_scale=float(rng.uniform(0.64, 0.82)),
            tip_cone_length_scale=float(rng.uniform(1.8, 2.4)),
            tip_hemi_base_fraction=float(rng.uniform(0.34, 0.48)),
            gb_topology=str(rng.choice(["planar", "curved", "triple"],
                                       p=[0.45, 0.30, 0.25])))


# ================================ helpers =================================================
def _draw(comp, n, idx, rng):
    els = list(comp.keys())
    p = np.array([comp[e] for e in els], float); p = p / p.sum()
    pick = rng.choice(len(els), size=n, p=p)
    return np.array([idx[els[i]] for i in pick], dtype=np.int64)


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _phase_radius_aspect(system, phase, radius, aspect, cfg):
    """Apply literature-derived phase morphology without removing per-tip randomisation."""
    radius = float(radius) * max(float(getattr(phase, "radius_scale", 1.0)), 0.05)
    aspect = np.asarray(aspect, dtype=np.float64).copy()
    scale = np.asarray(getattr(phase, "aspect_scale", (1.0, 1.0, 1.0)), dtype=np.float64)
    if scale.shape != (3,) or np.any(scale <= 0):
        raise ValueError(
            f"{system.name}/{phase.label} aspect_scale must contain three positive values")
    aspect *= scale
    if system.name == "a718" and int(phase.label) == 2:
        # Preserve the established A718 random plate curriculum on top of the declarative
        # phase morphology fields used by the expanded literature bank.
        radius *= float(cfg.a718_phase2_radius_scale)
        aspect[2] *= float(cfg.a718_phase2_plate_scale)
    return radius, aspect


def _rand_rot(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q *= np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _axis_angle(axis, ang_deg):
    """Rodrigues rotation matrix for a misorientation of ``ang_deg`` about ``axis``."""
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    th = np.radians(ang_deg); c, s = np.cos(th), np.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def _apt_tip_mask(coords, cfg):
    """Return a node-generator-style tapered-shank + hemispherical-cap mask.

    ``make_nimonic_tilts.carve_tip`` uses ``cone_L=2*Lz`` and a hemisphere whose
    radius equals the cone radius at ``hemi_z_base``.  This version works on an
    arbitrarily rotated synthetic crystal: it first expresses the finite block in
    an analysis-frame coordinate system (centred x/y, z beginning at zero), then
    applies that same analytic envelope.  The returned local coordinates make all
    generated tips upright and directly comparable to reconstructed APT specimens.
    """
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("APT specimen coordinates must have shape (N, 3)")
    if xyz.shape[0] == 0:
        return np.zeros(0, dtype=bool), xyz.copy()
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    centre_xy = 0.5 * (lo[:2] + hi[:2])
    local = xyz.copy()
    local[:, :2] -= centre_xy
    local[:, 2] -= lo[2]
    span = np.maximum(hi - lo, 1e-9)
    source_half_width = 0.5 * float(min(span[0], span[1]))
    r_base = source_half_width * float(np.clip(getattr(cfg, "tip_radius_scale", 0.72), 0.25, 1.0))
    cone_l = float(span[2]) * float(max(getattr(cfg, "tip_cone_length_scale", 2.0), 1.05))
    hemi_base = float(span[2]) * float(np.clip(getattr(cfg, "tip_hemi_base_fraction", 0.40), 0.05, 0.90))
    z = local[:, 2]
    r_xy = np.linalg.norm(local[:, :2], axis=1)
    radius_at_z = np.maximum((cone_l - z) / cone_l * r_base, 0.0)
    inside_shank = (z >= 0.0) & (z <= cone_l) & (r_xy <= radius_at_z + 1e-9)
    hemi_r = max((cone_l - hemi_base) / cone_l * r_base, 0.0)
    hemi_centre_z = hemi_base + hemi_r
    sphere_distance = np.sqrt(r_xy * r_xy + (z - hemi_centre_z) ** 2)
    inside_cap = (z <= hemi_centre_z + 1e-9) | (sphere_distance <= hemi_r + 1e-9)
    mask = inside_shank & inside_cap
    # A very small hand-built test block should remain usable even with an extreme custom config.
    if int(mask.sum()) < min(64, xyz.shape[0]):
        return np.ones(xyz.shape[0], dtype=bool), xyz.copy()
    return mask, local


# ================================ ordering models =========================================
def _comp_preserving_order(e, pos, els, idx, order_p, freq, rng):
    """Impose order along a spatial key WITHOUT changing per-element counts (chemistry-preserving):
    rank sites by a spatial field; place each element (minority first) onto contiguous ranked
    blocks sized to its existing count. ``freq`` low -> long-range domains, high -> short-range."""
    if len(els) < 2:
        return e
    key = np.sin(pos @ (freq * rng.standard_normal(3)) + rng.uniform(0, 6.28))
    ranked = np.argsort(key)
    counts = [int((e == idx[el]).sum()) for el in els]
    ordered = np.empty(e.shape[0], dtype=np.int64)
    p = 0
    for el, c in sorted(zip(els, counts), key=lambda t: t[1]):   # minority -> most-ordered sites
        ordered[ranked[p:p + c]] = idx[el]; p += c
    take = rng.random(e.shape[0]) < order_p
    out = e.copy(); out[take] = ordered[take]
    return out




def _composition_preserving_sro(e, positions, order_p, rng):
    """Create local Warren-Cowley-like unlike-neighbour preference at exact composition.

    Random site swaps minimise like-like first-shell contacts without changing any element count.
    This removes the old sinusoidal rank-field fingerprint while keeping the generator lightweight.
    order_p controls both the Monte-Carlo budget and its acceptance temperature.
    """
    values = np.asarray(e, dtype=np.int64).copy()
    positions = np.asarray(positions, dtype=np.float64)
    n = int(values.size)
    if n < 4 or np.unique(values).size < 2 or float(order_p) <= 0.0:
        return values
    neighbours = min(13, n)
    nn = cKDTree(positions).query(positions, k=neighbours, workers=-1)[1]
    nn = np.asarray(nn, dtype=np.int64)[:, 1:]
    attempts = min(60_000, max(200, int(n * (2.0 + 8.0 * float(order_p)))))
    temperature = max(0.04, 0.8 * (1.0 - float(order_p)))
    for _ in range(attempts):
        left, right = rng.integers(0, n, size=2)
        if left == right or values[left] == values[right]:
            continue
        left_value, right_value = int(values[left]), int(values[right])
        delta = 0
        for neighbour in nn[left]:
            if int(neighbour) == right:
                continue
            neighbour_value = int(values[neighbour])
            delta += int(right_value == neighbour_value) - int(left_value == neighbour_value)
        for neighbour in nn[right]:
            if int(neighbour) == left:
                continue
            neighbour_value = int(values[neighbour])
            delta += int(left_value == neighbour_value) - int(right_value == neighbour_value)
        if delta <= 0 or rng.random() < np.exp(-float(delta) / temperature):
            values[left], values[right] = values[right], values[left]
    return values
def assign_phase(kind, latt, sub, mask, phase, idx, rng):
    """Assign element ids (into idx) for the atoms in ``mask`` per the ordering model.
    Returns an int array of element ids for those atoms. ``latt`` is the pristine lattice
    (integer/half-integer), ``sub`` the per-site sublattice label."""
    m = np.flatnonzero(mask)
    nm = len(m)
    if nm == 0:
        return np.array([], dtype=np.int64)
    s = sub[m]
    lz = latt[m, 2]

    if kind in ("L12", "D022"):
        # L1_2: corner (sub 0) -> B-element(s); faces -> A-element(s). Composition + order.
        out = np.empty(nm, np.int64)
        corner = s == 0
        out[corner] = _draw(phase.corner, int(corner.sum()), idx, rng)
        out[~corner] = _draw(phase.other, int((~corner).sum()), idx, rng)
        if kind == "D022":
            # gamma''-like c-axis doubling: keep the B-element only on corners of EVEN z-layers,
            # revert odd-layer corners to the matrix/face element -> distinct layered order + Nb.
            odd = corner & (np.round(lz).astype(int) % 2 == 1)
            out[odd] = _draw(phase.other, int(odd.sum()), idx, rng)
        return out

    if kind == "L10":
        # alternating (001) monolayers of the two main elements -> order, ~no composition contrast.
        els = list(phase.other.keys()) or list(phase.corner.keys())
        a, b = idx[els[0]], idx[els[1]]
        layer = np.round(lz * 2).astype(int) % 2
        flip = rng.random(nm) > phase.order_p               # partial order
        e = np.where(layer == 0, a, b)
        e[flip] = np.where(rng.random(int(flip.sum())) < 0.5, a, b)
        return e.astype(np.int64)

    if kind == "B2":
        # CsCl: corner sublattice -> A, body-centre -> B (BCC). Composition + order.
        els = list(phase.corner.keys()), list(phase.other.keys())
        a, b = idx[els[0][0]], idx[els[1][0]]
        e = np.where(s == 0, a, b)
        flip = rng.random(nm) > phase.order_p
        e[flip] = np.where(rng.random(int(flip.sum())) < 0.5, a, b)
        return e.astype(np.int64)

    if kind == "D03":
        # Fe3Si-like: BCC with a 4-sublattice pattern -> 1/4 sites B, 3/4 A (approx via z-parity
        # of the body-centre sublattice). Composition + order distinct from B2.
        a = idx[list(phase.other.keys())[0]]; b = idx[list(phase.corner.keys())[0]]
        e = np.full(nm, a, np.int64)
        bsite = (s == 1) & (np.round(lz).astype(int) % 2 == 0)
        e[bsite] = b
        flip = rng.random(nm) > phase.order_p
        e[flip] = a
        return e

    if kind == "CSRO":
        # chemical short-range order: keep the FULL composition (all elements, e.g. equiatomic
        # CoCrNi) and impose SHORT-range order via a high-frequency spatial key. Composition-
        # preserving -> no spurious chemistry contrast (the previous version suppressed the 3rd
        # element and created contrast).
        comp = phase.other or phase.corner
        e = _draw(comp, nm, idx, rng)
        return _composition_preserving_sro(e, latt[m], phase.order_p, rng)

    if kind == "comp_cluster":
        # composition-only: enrich a solute with RANDOM placement (no sublattice) -> chemistry
        # visible, order invisible.
        base = _draw(phase.other, nm, idx, rng)
        take = rng.random(nm) < phase.solute_frac
        base[take] = idx[phase.solute]
        return base

    if kind == "struct_domain":
        # order-only: keep the region's exact composition (e.g. Ni75Al25) but impose LONG-range
        # order by placing each element (minority first) onto ranked sublattice sites. Composition-
        # preserving -> chemistry contrast ~zero, only the arrangement differs (the previous version
        # forced a 50:50 alternation, destroying the Ni75Al25 composition).
        comp = phase.other or phase.corner
        e = _draw(comp, nm, idx, rng)
        return _comp_preserving_order(e, latt[m], list(comp.keys()), idx, phase.order_p, freq=0.6, rng=rng)

    raise ValueError(f"unknown ordering kind {kind!r}")


# ================================ generate ================================================
def _mass_config(cfg, options):
    if options is None:
        return cfg
    allowed = {"mass_field_v_nm", "mass_charge_model", "mass_charge_fallback"}
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown mass spectrum options: {sorted(unknown)}")
    return replace(cfg, **options)


def _mass_options(cfg):
    return dict(field_v_nm=cfg.mass_field_v_nm, charge_model=cfg.mass_charge_model,
                charge_fallback=cfg.mass_charge_fallback)


def generate(system: AlloySystem, cfg: SynthConfig):
    rng = np.random.default_rng(cfg.seed)
    idx = {e: i for i, e in enumerate(system.elements)}
    latt, sub = LATTICES[system.lattice](cfg.k0)
    n = latt.shape[0]

    comp = {e: max(1e-3, v * (1.0 + cfg.comp_jitter * rng.standard_normal())) for e, v in system.matrix.items()}
    eids = _draw(comp, n, idx, rng)
    labels = np.zeros(n, np.int64)
    instance = np.full(n, -1, np.int64)                 # true precipitate instance id (-1 = matrix)
    sdf = np.full(n, 1e3, np.float64)                   # phase-interface distance (lu; <0 inside)
    defect_sdf = np.full(n, 1e3, np.float64)            # structural-defect distance (lu; <0 in band/core)
    defect = np.zeros(n, np.int64)                      # structural defect class (0 none, 1 GB, 2 dislocation)
    defect_vec = np.zeros((n, 3))                       # GB normal / dislocation tangent (unit)
    segregation = np.zeros(n, np.float64)               # soft chemistry-segregation propensity
    disp = np.zeros((n, 3))
    margin = 3.0
    inst_ctr = 0

    phases = system.phases if cfg.has_phase else []
    selected_phase_labels = {
        int(value) for value in getattr(cfg, "selected_phase_labels", ())}
    if selected_phase_labels:
        phases = [phase for phase in phases if int(phase.label) in selected_phase_labels]
    # randomise WHICH phase types appear this tip (multi-phase systems) so the count head learns to
    # COUNT phases rather than memorise "this chemistry always has N phases" (e.g. A718 tips can be
    # gamma'-only, gamma''-only, both, or none). Keep >=1 unless it's a no-phase tip.
    if (len(phases) > 1 and not cfg.force_all_phases
            and phases[0].kind not in ("dual_phase", "polycrystal", "dislocation")):
        keep = [p for p in phases if rng.random() < 0.7]
        if not keep:
            keep = [phases[int(rng.integers(len(phases)))]]
        phases = keep

    # ---- DUAL-PHASE morphology: partition the whole volume into two interpenetrating phases
    # (e.g. Fe-Cr spinodal alpha/alpha') instead of discrete precipitates in a matrix. ----
    if phases and phases[0].kind == "dual_phase":
        ph = phases[0]
        kk = rng.uniform(0.12, 0.5, (3, 3))                    # bicontinuous multi-wave field
        offs = rng.uniform(0, 2 * np.pi, 3)
        field = sum(np.sin(latt @ kk[j] + offs[j]) for j in range(3))
        frac = float(rng.uniform(0.3, 0.6))                    # phase-B (second-phase) fraction
        thr = np.quantile(field, 1.0 - frac)
        labels[field > thr] = ph.label                         # GT membership (geometric)
        iw = max(cfg.interface_lu, 0.5)
        p = _smoothstep((field - thr) / (2.0 * iw) + 0.5)      # soft chemical interface across the boundary
        draw = rng.random(n) < p
        if draw.any():
            eids[draw] = _draw(ph.other, int(draw.sum()), idx, rng)   # phase-B composition
        instance[field > thr] = 0                                     # phase-B = one instance
        sdf = (thr - field)                                           # <0 inside phase B
        coords, eids, mc, labels, instance, sdf, defect_sdf, defect, defect_vec, observ, segregation = _apt_degrade(
            latt, eids, labels, system, cfg, idx, rng, instance=instance, sdf=sdf,
            defect_sdf=defect_sdf, defect=defect, defect_vec=defect_vec,
            segregation=segregation)
        meta = asdict(cfg); meta["mass_spectrum"] = spectrum_model_metadata(
            system.elements, molecular_prob=cfg.mol_frac, **_mass_options(cfg)); meta.update(system=system.name, lattice=system.lattice, morphology="dual_phase",
                                        n_atoms=int(coords.shape[0]), precip_fraction=float((labels > 0).mean()),
                                        n_phase_types=int(len(np.unique(labels[labels > 0]))),
                                        **_system_provenance(system))
        return (coords.astype(np.float32), eids.astype(np.int64), labels.astype(np.int64),
                mc.astype(np.float64), instance.astype(np.int64), sdf.astype(np.float32),
                defect_sdf.astype(np.float32), defect.astype(np.int64),
                defect_vec.astype(np.float32), observ.astype(np.float32),
                segregation.astype(np.float32), meta)

    # ---- POLYCRYSTAL morphology: two mis-oriented grains meeting at a boundary; the GRAIN-
    # BOUNDARY atoms are the target class (structural anomaly, chemistry-blind). Reuses the
    # normal detection heads -> GB / dislocation detection = "phase" detection of the defect. ----
    if phases and phases[0].kind == "polycrystal":
        ph = phases[0]
        normal = rng.standard_normal(3); normal /= np.linalg.norm(normal)
        off = float(rng.uniform(-cfg.k0 * 0.3, cfg.k0 * 0.3))
        topology = str(getattr(cfg, "gb_topology", "planar"))
        tangent1 = np.cross(normal, rng.standard_normal(3))
        tangent1 /= np.linalg.norm(tangent1) + 1e-9
        tangent2 = np.cross(normal, tangent1)
        normal2 = np.cos(np.deg2rad(60.0)) * normal + np.sin(np.deg2rad(60.0)) * tangent1
        off2 = float(rng.uniform(-cfg.k0 * 0.15, cfg.k0 * 0.15))
        curvature = float(rng.uniform(-0.20, 0.20))

        def boundary_geometry(points):
            field1 = points @ normal - off
            grad1 = np.broadcast_to(normal, points.shape).copy()
            if topology == "curved":
                u = points @ tangent1
                v = points @ tangent2
                field1 = field1 + curvature * (u * u - 0.5 * v * v) / max(cfg.k0, 1)
                grad1 = (
                    normal[None, :]
                    + (2.0 * curvature * u / max(cfg.k0, 1))[:, None] * tangent1
                    - (curvature * v / max(cfg.k0, 1))[:, None] * tangent2)
                grad1 /= np.linalg.norm(grad1, axis=1, keepdims=True) + 1e-9
            if topology == "triple":
                field2 = points @ normal2 - off2
                fields = np.stack([field1, field2], axis=1)
                nearest = np.argmin(np.abs(fields), axis=1)
                signed = fields[np.arange(len(points)), nearest]
                gradients = np.where(nearest[:, None] == 0, grad1, normal2[None, :])
                return signed, gradients, fields
            return field1, grad1, field1[:, None]

        _, _, initial_fields = boundary_geometry(latt)
        side = initial_fields[:, 0] > 0                         # grain B
        mis_lo, mis_hi = (25.0, 48.0) if cfg.strong_defect else (6.0, 40.0)   # strong = high-angle (incoherent)
        Rg = _axis_angle(rng.standard_normal(3), rng.uniform(mis_lo, mis_hi))  # misorientation
        ppoint = normal * off
        defect_enabled = bool(getattr(cfg, "defect_enabled", True))
        latt = latt.copy()
        if defect_enabled:
            latt[side] = (latt[side] - ppoint) @ Rg + ppoint   # rotate grain B about the boundary
        if topology == "triple":
            sector_c = initial_fields[:, 1] > 0
            Rg2 = _axis_angle(rng.standard_normal(3), rng.uniform(mis_lo, mis_hi))
            ppoint2 = normal2 * off2
            if defect_enabled:
                latt[sector_c] = (latt[sector_c] - ppoint2) @ Rg2 + ppoint2
        band = max(cfg.interface_lu, 1.5 if cfg.strong_defect else 1.0)
        # GB geometry GT must be measured in the LAB frame AFTER grain B is rotated: a rotation
        # about a pivot on the plane does NOT preserve distance-to-plane (only the pivot is fixed),
        # so pre-rotation |proj-off| misplaces grain-B labels by up to |x-pivot|*2sin(theta/2) --
        # tens of lattice units vs a 1-lu band. (This stale-frame GT is what capped GB AUC ~0.63.)
        signed_boundary, boundary_normal, boundary_fields = boundary_geometry(latt)
        distance_to_boundary = np.min(np.abs(boundary_fields), axis=1)
        gb = (distance_to_boundary < band) & defect_enabled
        # GB is a structural DEFECT, not a material phase (labels stay 0) -> the phase-count head is
        # not fooled into treating the boundary as a phase.
        defect[gb] = 1                                          # 1 = grain boundary
        defect_vec[gb] = boundary_normal[gb]                    # local boundary normal
        defect_sdf = np.where(
            defect_enabled, distance_to_boundary - band, 1e3)  # <0 inside GB; sentinel for off-twin
        if ph.solute and defect_enabled:
            # Literature-derived segregation families: enrich a solute continuously toward the
            # GB plane while retaining a chemistry-neutral fraction. This prevents the GB head
            # from equating every boundary with either "solute-rich" or "structure-only".
            segregation_prob = (
                float(ph.solute_frac)
                * np.exp(-distance_to_boundary / max(0.8 * band, 0.75)))
            segregation = np.maximum(segregation, segregation_prob)
            segregated = rng.random(n) < np.clip(segregation_prob, 0.0, 1.0)
            eids[segregated] = idx[ph.solute]
        gb_extra_loss = None
        if cfg.strong_defect:                                   # HAGB structural disorder + excess free volume
            d_pl = distance_to_boundary
            core = d_pl < 0.6 * band
            disorder = rng.normal(0.0, 0.30, latt.shape)
            if defect_enabled:
                latt = latt + core[:, None] * disorder                         # core structural disorder (lu)
                gb_extra_loss = np.where(core, 0.30, 0.0)                      # density dip (APT-resolvable)
            else:
                # Preserve RNG alignment with the on-twin without deleting ions.
                gb_extra_loss = np.zeros(n, dtype=np.float64)

        # Co-occurring phases are represented independently: constrain their centres to the GB
        # plane so overlap atoms can carry phase_id>0 and defect=GB simultaneously.
        for phase in phases[1:]:
            for i in range(max(1, cfg.n_precip)):
                r = cfg.radii_lu[i] if i < len(cfg.radii_lu) else float(rng.uniform(3, 7))
                asp = np.array(cfg.aspects[i]) if i < len(cfg.aspects) else rng.uniform(0.7, 1.3, 3)
                r, asp = _phase_radius_aspect(system, phase, r, asp, cfg)
                ax = asp * r
                max_ax = float(cfg.k0 - margin - 1.0)
                if max_ax <= 1.0:
                    continue
                if ax.max() > max_ax:
                    ax *= max_ax / ax.max()
                center = rng.uniform(-0.55 * cfg.k0, 0.55 * cfg.k0, 3)
                center += (off - center @ normal) * normal      # project centre onto GB plane
                Rp = _rand_rot(rng)
                d = (latt - center) @ Rp
                t = np.sqrt(((d / ax) ** 2).sum(axis=1) + 1e-12)
                inside = t <= 1.0
                labels[inside] = phase.label
                instance[inside] = inst_ctr; inst_ctr += 1
                sd = (t - 1.0) * float(ax.mean())
                sdf = np.where(np.abs(sd) < np.abs(sdf), sd, sdf)
                iw = (cfg.interface_lu * float(phase.interface_scale)
                      / max(ax.mean(), 1e-6))
                sel = (rng.random(n) < _smoothstep((1.0 + iw - t) / (2.0 * iw))) & (t <= 1.0 + iw)
                if sel.any():
                    eids[sel] = assign_phase(phase.kind, latt, sub, sel, phase, idx, rng)

        coords, eids, mc, labels, instance, sdf, defect_sdf, defect, defect_vec, observ, segregation = _apt_degrade(
            latt, eids, labels, system, cfg, idx, rng, instance=instance, sdf=sdf,
            defect_sdf=defect_sdf, defect=defect, defect_vec=defect_vec,
            segregation=segregation, extra_loss=gb_extra_loss)
        meta = asdict(cfg); meta["mass_spectrum"] = spectrum_model_metadata(
            system.elements, molecular_prob=cfg.mol_frac, **_mass_options(cfg)); meta.update(system=system.name, lattice=system.lattice,
                                        morphology=f"polycrystal_{topology}",
                                        n_atoms=int(coords.shape[0]),
                                        precip_fraction=float((labels > 0).mean()),
                                        defect_fraction=float((defect > 0).mean()),
                                        n_phase_types=int(len(np.unique(labels[labels > 0]))),
                                        cooccurrence=bool(len(phases) > 1),
                                        **_system_provenance(system))
        return (coords.astype(np.float32), eids.astype(np.int64), labels.astype(np.int64),
                mc.astype(np.float64), instance.astype(np.int64), sdf.astype(np.float32),
                defect_sdf.astype(np.float32), defect.astype(np.int64),
                defect_vec.astype(np.float32), observ.astype(np.float32),
                segregation.astype(np.float32), meta)

    # ---- DISLOCATION morphology: an edge dislocation line with its elastic displacement field.
    # defect=2 near the line (core + Cottrell atmosphere); line-distance in sdf, tangent in
    # defect_vec. Optionally solute-decorated (chemistry-visible) or chemistry-neutral. ----
    if phases and phases[0].kind == "dislocation":
        ph = phases[0]
        tvec = rng.standard_normal(3); tvec /= np.linalg.norm(tvec)     # line direction (tangent)
        e1 = np.cross(tvec, rng.standard_normal(3)); e1 /= np.linalg.norm(e1) + 1e-9
        e2 = np.cross(tvec, e1)
        p0 = rng.uniform(-cfg.k0 * 0.3, cfg.k0 * 0.3, 3)
        rel = latt - p0
        x = rel @ e1; y = rel @ e2                                      # in-plane coords about the line
        line_dist = np.sqrt(x * x + y * y)                             # distance to line (lu)
        b = 1.2 if cfg.strong_defect else 0.7                          # Burgers magnitude (lu)
        screw_frac = 0.4 if cfg.strong_defect else 0.0                 # mixed edge+screw
        nu = 0.3; r2 = x * x + y * y + 1e-6                            # edge-dislocation elastic field
        be = b * np.sqrt(1.0 - screw_frac); bs = b * np.sqrt(screw_frac)
        ux = (be / (2 * np.pi)) * (np.arctan2(y, x) + x * y / (2 * (1 - nu) * r2))
        uy = -(be / (2 * np.pi)) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2)
                                    + (x * x - y * y) / (4 * (1 - nu) * r2))
        uz = (bs / (2 * np.pi)) * np.arctan2(y, x)                     # screw: displacement along the tangent
        defect_enabled = bool(getattr(cfg, "defect_enabled", True))
        if defect_enabled:
            latt = latt + ux[:, None] * e1 + uy[:, None] * e2 + uz[:, None] * tvec
        core_r = max(cfg.interface_lu, 2.0 if cfg.strong_defect else 1.5)
        core = (line_dist < core_r) & defect_enabled                  # core + atmosphere
        defect[core] = 2                                               # 2 = dislocation
        defect_vec[core] = tvec
        defect_sdf = np.where(
            defect_enabled, line_dist - core_r, 1e3)                  # signed distance / off sentinel
        dis_extra_loss = None
        if cfg.strong_defect:                                         # core structural disorder + free volume
            disorder = rng.normal(0.0, 0.30, latt.shape)
            if defect_enabled:
                latt = latt + core[:, None] * disorder
                dis_extra_loss = np.where(core, 0.35, 0.0)           # core density dip (APT-resolvable)
            else:
                dis_extra_loss = np.zeros(n, dtype=np.float64)
        if ph.solute and defect_enabled:                               # Cottrell segregation (decorated)
            segregation_prob = (
                ph.solute_frac * np.exp(-line_dist / max(0.8 * core_r, 0.8)))
            segregation = np.maximum(segregation, segregation_prob)
            seg = rng.random(n) < segregation_prob
            eids[seg] = idx[ph.solute]
        # Optional phase precipitates are centred on the dislocation line.  ``instance`` remains
        # exclusively a phase-instance label; the defect has its own class/distance geometry.
        for phase in phases[1:]:
            for i in range(max(1, cfg.n_precip)):
                r = cfg.radii_lu[i] if i < len(cfg.radii_lu) else float(rng.uniform(3, 7))
                asp = np.array(cfg.aspects[i]) if i < len(cfg.aspects) else rng.uniform(0.7, 1.3, 3)
                r, asp = _phase_radius_aspect(system, phase, r, asp, cfg)
                ax = asp * r
                max_ax = float(cfg.k0 - margin - 1.0)
                if max_ax <= 1.0:
                    continue
                if ax.max() > max_ax:
                    ax *= max_ax / ax.max()
                center = p0 + tvec * float(rng.uniform(-0.45 * cfg.k0, 0.45 * cfg.k0))
                Rp = _rand_rot(rng)
                d = (latt - center) @ Rp
                q = np.sqrt(((d / ax) ** 2).sum(axis=1) + 1e-12)
                inside = q <= 1.0
                labels[inside] = phase.label
                instance[inside] = inst_ctr; inst_ctr += 1
                sd = (q - 1.0) * float(ax.mean())
                sdf = np.where(np.abs(sd) < np.abs(sdf), sd, sdf)
                iw = (cfg.interface_lu * float(phase.interface_scale)
                      / max(ax.mean(), 1e-6))
                sel = (rng.random(n) < _smoothstep((1.0 + iw - q) / (2.0 * iw))) & (q <= 1.0 + iw)
                if sel.any():
                    eids[sel] = assign_phase(phase.kind, latt, sub, sel, phase, idx, rng)

        coords, eids, mc, labels, instance, sdf, defect_sdf, defect, defect_vec, observ, segregation = _apt_degrade(
            latt, eids, labels, system, cfg, idx, rng, instance=instance, sdf=sdf,
            defect_sdf=defect_sdf, defect=defect, defect_vec=defect_vec,
            segregation=segregation, extra_loss=dis_extra_loss)
        meta = asdict(cfg); meta["mass_spectrum"] = spectrum_model_metadata(
            system.elements, molecular_prob=cfg.mol_frac, **_mass_options(cfg)); meta.update(system=system.name, lattice=system.lattice, morphology="dislocation",
                                        n_atoms=int(coords.shape[0]),
                                        precip_fraction=float((labels > 0).mean()),
                                        defect_fraction=float((defect > 0).mean()),
                                        n_phase_types=int(len(np.unique(labels[labels > 0]))),
                                        cooccurrence=bool(len(phases) > 1),
                                        **_system_provenance(system))
        return (coords.astype(np.float32), eids.astype(np.int64), labels.astype(np.int64),
                mc.astype(np.float64), instance.astype(np.int64), sdf.astype(np.float32),
                defect_sdf.astype(np.float32), defect.astype(np.int64),
                defect_vec.astype(np.float32), observ.astype(np.float32),
                segregation.astype(np.float32), meta)

    for phase in phases:
        # Optional per-population particle plan (count and size drawn per phase from its own
        # generator, so the shared draw sequence of every other system is unchanged).
        plan = None
        if getattr(phase, "particle_plan", None) is not None:
            plan = phase.particle_plan(np.random.default_rng([int(cfg.seed), int(phase.label), 7919]), cfg)
        for i in range(len(plan) if plan is not None else cfg.n_precip):
            if plan is not None:
                r, asp = float(plan[i][0]), np.asarray(plan[i][1], dtype=np.float64)
            else:
                r = cfg.radii_lu[i] if i < len(cfg.radii_lu) else float(rng.uniform(3, 9))
                asp = np.array(cfg.aspects[i]) if i < len(cfg.aspects) else rng.uniform(0.6, 1.6, 3)
                r, asp = _phase_radius_aspect(system, phase, r, asp, cfg)
            ax = asp * r
            max_ax = float(cfg.k0 - margin - 1.0)
            if max_ax <= 1.0:
                continue
            if ax.max() > max_ax:
                ax *= max_ax / ax.max()
            centre_extent = float(cfg.k0 - ax.max() - margin)
            center = rng.uniform(-centre_extent, centre_extent, size=3)
            if (centre_extent > 0.0
                    and rng.random() < float(getattr(cfg, "precipitate_edge_bias", 0.0))):
                edge_axis = int(rng.integers(0, 3))
                edge_sign = -1.0 if rng.random() < 0.5 else 1.0
                center[edge_axis] = edge_sign * float(
                    rng.uniform(0.72 * centre_extent, centre_extent))
            Rp = _rand_rot(rng)
            d = (latt - center) @ Rp
            t = np.sqrt(((d / ax) ** 2).sum(axis=1) + 1e-12)
            inside = t <= 1.0
            labels[inside] = phase.label
            instance[inside] = inst_ctr; inst_ctr += 1        # true per-precipitate instance id
            sd = (t - 1.0) * float(ax.mean())                 # signed distance to THIS boundary (lu)
            sdf = np.where(np.abs(sd) < np.abs(sdf), sd, sdf) # keep nearest boundary
            iw = (cfg.interface_lu * float(phase.interface_scale)
                  / max(ax.mean(), 1e-6))
            p = _smoothstep((1.0 + iw - t) / (2.0 * iw))
            draw = rng.random(n) < p
            sel = draw & (t <= 1.0 + iw)
            if sel.any():
                eids[sel] = assign_phase(phase.kind, latt, sub, sel, phase, idx, rng)
            if phase.segregation_solute and phase.segregation_frac > 0.0:
                # A chemistry atmosphere centred on the phase boundary. The target is continuous
                # and independent of phase membership, so both matrix-side and precipitate-side
                # segregated ions are represented without relabelling them as a new phase.
                width = max(
                    iw * max(float(phase.segregation_width_scale), 0.1), 1e-6)
                segregation_prob = (
                    float(phase.segregation_frac)
                    * np.exp(-0.5 * ((t - 1.0) / width) ** 2))
                segregation = np.maximum(segregation, segregation_prob)
                segregated = rng.random(n) < np.clip(segregation_prob, 0.0, 1.0)
                eids[segregated] = idx[phase.segregation_solute]
            rad = latt - center
            rn = np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
            disp += cfg.misfit * r * (rad / rn) * np.exp(-((t - 1.0) ** 2) / 0.5)[:, None]

    # smooth composition-fluctuation field (negative-control false-positive stressor): a single
    # solute is enriched WHERE the field is high, so the local composition genuinely follows the
    # field (the previous version redrew from the same distribution -> no spatial correlation).
    hard_negative_mode = str(getattr(cfg, "hard_negative_mode", ""))
    if hard_negative_mode and not np.any(labels > 0):
        # A718-specific chemistry false-positive controls: realistic solute-rich waves/hotspots
        # without any compact precipitate ground truth.
        wave_vector = rng.uniform(0.08, 0.30, 3)
        wave = 0.5 * (1.0 + np.sin(
            latt @ wave_vector + rng.uniform(0.0, 2.0 * np.pi)))
        if hard_negative_mode == "a718_nb_wave" and "Nb" in idx:
            probability = np.clip(0.03 + 0.20 * wave, 0.0, 0.35)
            selected = rng.random(n) < probability
            eids[selected] = idx["Nb"]
        elif hard_negative_mode == "a718_alti_wave" and {"Al", "Ti"} <= set(idx):
            probability = np.clip(0.02 + 0.16 * wave, 0.0, 0.30)
            selected = rng.random(n) < probability
            choices = rng.random(int(selected.sum())) < 0.5
            eids[selected] = np.where(choices, idx["Al"], idx["Ti"])
        else:
            raise ValueError(f"unknown hard_negative_mode {hard_negative_mode!r}")
    if cfg.comp_fluct > 0 and len(system.elements) >= 2:
        k = rng.uniform(0.1, 0.4, 3)
        field = np.sin(latt @ k + rng.uniform(0, 2 * np.pi))          # (N,) in [-1,1]
        solute = idx[min(comp, key=comp.get)]                        # a minority element
        make = rng.random(n) < np.clip(cfg.comp_fluct * 0.5 * (1.0 + field), 0.0, 1.0)
        eids[make] = solute                                          # solute fraction tracks the field

    # ---- to nm + APT degradation pipeline ----
    coords, eids, mc, labels, instance, sdf, defect_sdf, defect, defect_vec, observ, segregation = _apt_degrade(
        latt + disp, eids, labels, system, cfg, idx, rng, instance=instance, sdf=sdf,
        defect_sdf=defect_sdf, defect=defect, defect_vec=defect_vec,
        segregation=segregation)
    meta = asdict(cfg); meta["mass_spectrum"] = spectrum_model_metadata(
            system.elements, molecular_prob=cfg.mol_frac, **_mass_options(cfg)); meta.update(system=system.name, lattice=system.lattice,
                                    n_atoms=int(coords.shape[0]), precip_fraction=float((labels > 0).mean()),
                                    n_phase_types=int(len(np.unique(labels[labels > 0]))),
                                    **_system_provenance(system))
    return (coords.astype(np.float32), eids.astype(np.int64), labels.astype(np.int64),
            mc.astype(np.float64), instance.astype(np.int64), sdf.astype(np.float32),
            defect_sdf.astype(np.float32), defect.astype(np.int64),
            defect_vec.astype(np.float32), observ.astype(np.float32),
            segregation.astype(np.float32), meta)


def _apt_degrade(latt, eids, labels, system, cfg, idx, rng, instance=None, sdf=None,
                 defect_sdf=None, defect=None, defect_vec=None, segregation=None,
                 extra_loss=None):
    """Shared APT degradation with aligned phase, defect and observability ground truth.
    ``extra_loss`` (len n0, per-atom prob) adds LOCALIZED detection loss = excess free volume,
    the physically-honest, APT-resolvable signature of a GB / dislocation core (strong_defect)."""
    a = system.a_nm
    n0 = latt.shape[0]
    if instance is None:
        instance = np.full(n0, -1, np.int64)
    if sdf is None:
        sdf = np.full(n0, 1e3, np.float64)
    if defect_sdf is None:
        defect_sdf = np.full(n0, 1e3, np.float64)
    if defect is None:
        defect = np.zeros(n0, np.int64)                # 0 none, 1 GB, 2 dislocation, ...
    if defect_vec is None:
        defect_vec = np.zeros((n0, 3), np.float64)     # GB normal / dislocation tangent (unit)
    if segregation is None:
        segregation = np.zeros(n0, np.float64)
    rot = _rand_rot(rng)
    coords = (latt * a) @ rot.T                                    # orientation
    defect_vec = defect_vec @ rot.T                                # vector GT after rigid rotation
    if getattr(cfg, "specimen_shape", "apt_tip") == "apt_tip":
        # Carve the physical specimen before reconstruction distortion and detector loss.  Every
        # atom-aligned target is cropped by the identical mask; doing this after degradation would
        # create unphysical background ions outside the tip and invalidate observability support.
        specimen_keep, specimen_coords = _apt_tip_mask(coords, cfg)
        coords = specimen_coords[specimen_keep]
        eids, labels = eids[specimen_keep], labels[specimen_keep]
        instance, sdf = instance[specimen_keep], sdf[specimen_keep]
        defect_sdf, defect = defect_sdf[specimen_keep], defect[specimen_keep]
        defect_vec = defect_vec[specimen_keep]
        segregation = segregation[specimen_keep]
        if extra_loss is not None:
            extra_loss = np.asarray(extra_loss)[specimen_keep]
        n0 = coords.shape[0]
    elif getattr(cfg, "specimen_shape", "apt_tip") != "block":
        raise ValueError(f"unknown specimen_shape={cfg.specimen_shape!r}; expected 'apt_tip' or 'block'")
    # The subsequent affine reconstruction distortion transforms line tangents covariantly and
    # plane normals contravariantly. Applying only the rigid rotation biases the angular-error
    # benchmark whenever anisotropic scale/shear is sampled.
    sx, sy, sz = cfg.scale_xyz
    affine = np.array([[sx, 0.0, cfg.z_shear * sz],
                       [0.0, sy, cfg.z_shear * sz],
                       [0.0, 0.0, sz]], dtype=np.float64)
    gb = defect == 1
    disloc = defect == 2
    if np.any(gb):
        defect_vec[gb] = defect_vec[gb] @ np.linalg.inv(affine)
    if np.any(disloc):
        defect_vec[disloc] = defect_vec[disloc] @ affine.T
    vn = np.linalg.norm(defect_vec, axis=1, keepdims=True)
    defect_vec = np.divide(defect_vec, vn, out=np.zeros_like(defect_vec), where=vn > 1e-12)
    coords[:, 0] *= cfg.scale_xyz[0]; coords[:, 1] *= cfg.scale_xyz[1]; coords[:, 2] *= cfg.scale_xyz[2]
    coords[:, 0] += cfg.z_shear * coords[:, 2]; coords[:, 1] += cfg.z_shear * coords[:, 2]
    r_xy = np.linalg.norm(coords[:, :2], axis=1, keepdims=True)
    coords[:, :2] *= 1.0 + cfg.local_mag * (r_xy / (r_xy.max() + 1e-9)) ** 2   # local magnification
    # ---- PER-PRECIPITATE local magnification (evaporation-field mismatch): trajectories about a
    # low-field precipitate focus (phase_mag<0 -> lateral compression, apparent density excess);
    # a high-field precipitate defocuses (>0 -> depletion + apparent broadening). This is the
    # dominant real size/density artifact for nano-precipitates (Marquis 2008; Lawitzki 2021)
    # and is applied about each precipitate's own axis, unlike the smooth global r^2 warp above. ----
    phase_mag = getattr(cfg, "phase_mag", 0.0)
    if phase_mag != 0.0 and instance is not None and (instance >= 0).any():
        n_tot = coords.shape[0]
        for ii in np.unique(instance[instance >= 0]):
            im = instance == ii
            if int(im.sum()) < 5 or float(im.mean()) > 0.2:   # skip percolating dual-phase "instances"
                continue
            cxy = coords[im, :2].mean(axis=0)
            R = max(float(np.sqrt(((coords[im, :2] - cxy) ** 2).sum(axis=1).mean())), 0.5 * a)
            rel_xy = coords[:, :2] - cxy
            rho = np.linalg.norm(rel_xy, axis=1) + 1e-9
            w_loc = np.exp(-(rho / (2.5 * R)) ** 2)           # smooth, localized to this precipitate
            coords[:, :2] += (phase_mag * w_loc * rho)[:, None] * (rel_xy / rho[:, None])
    # ---- chromatic aberration: the most precipitate-specific species is systematically shifted in
    # depth relative to its neighbours (species-dependent evaporation/surface diffusion). ----
    chrom = getattr(cfg, "chromatic_lu", 0.0)
    if chrom > 0 and (labels > 0).any() and (labels == 0).any():
        prec, matx = labels > 0, labels == 0
        n_el = int(eids.max()) + 1
        f_in = np.bincount(eids[prec], minlength=n_el) / max(int(prec.sum()), 1)
        f_out = np.bincount(eids[matx], minlength=n_el) / max(int(matx.sum()), 1)
        aberrant = int(np.argmax(f_in - f_out))               # the precipitate-defining species
        sel_ab = prec & (eids == aberrant)
        coords[sel_ab, 2] += chrom * a * (1.0 if rng.random() < 0.5 else -1.0)
    n = coords.shape[0]
    coords_ref = coords.copy()                                     # before spatial-resolution blur
    # Local same-structure support before atom loss.  Surviving support after detection and
    # multi-hit loss defines the physics-derived observability target used by the abstention head.
    from scipy.spatial import cKDTree
    k_obs = min(17, n0)
    if k_obs > 1:
        _, obs_nn = cKDTree(coords_ref).query(coords_ref, k=k_obs, workers=-1)
        obs_nn = obs_nn[:, 1:]
        obs_same = ((labels[obs_nn] == labels[:, None]) & (defect[obs_nn] == defect[:, None]))
        obs_expected = obs_same.sum(axis=1).clip(min=1)
    else:
        obs_nn = np.empty((n0, 0), dtype=np.int64)
        obs_same = np.empty((n0, 0), dtype=bool)
        obs_expected = np.ones(n0, dtype=np.int64)
    _ns = getattr(cfg, "noise_scale", 1.0)                        # curriculum noise multiplier (1.0 = default)
    coords[:, 0] += rng.normal(0, cfg.noise_xy_lu * _ns * a, n)   # anisotropic resolution
    coords[:, 1] += rng.normal(0, cfg.noise_xy_lu * _ns * a, n)
    coords[:, 2] += rng.normal(0, cfg.noise_z_lu * _ns * a, n)
    names = np.asarray(system.elements)
    # realistic per-atom m/c from the TRUE species FIRST (isotope x charge + resolution + tail
    # + molecular/complex ions for prone elements)
    mc = sample_mc(names[eids], rng, sigma=0.03 + cfg.mass_sigma, fallback_mc=_MC,
                   molecular_prob=getattr(cfg, "mol_frac", 0.0), **_mass_options(cfg))
    _true_n = np.bincount(eids, minlength=len(names))              # true counts for the inflow cap
    _inflow = np.zeros(len(names), np.int64)
    if cfg.swap_frac > 0:                                          # REAL mis-ranging: corrupt the
        sw = rng.random(n) < cfg.swap_frac                        # ranged-element LABEL but keep the
        swap_tau = getattr(cfg, "swap_tau", 0.0)                  # true m/c -> label is now
        if swap_tau > 0 and sw.any():                             # inconsistent with m/c (peak overlap)
            # m/c-PROXIMITY-weighted mis-ranging: the wrong label is an element whose own peak
            # (any charge state 1..3) lies close to the atom's recorded m/c -- real isobaric
            # overlaps (e.g. 58Fe2+/58Ni2+), not a uniformly random relabeling.
            peaks = np.array([[_MC.get(str(e), 50.0) / q for q in (1, 2, 3)] for e in names])  # (E,3)
            d_pk = np.abs(mc[sw, None, None] - peaks[None, :, :]).min(axis=2)   # (n_sw, E)
            w_sw = np.exp(-d_pk / swap_tau)
            rows_ = np.arange(int(sw.sum()))
            w_sw[rows_, eids[sw]] = 0.0                            # must move to a DIFFERENT label
            tot = w_sw.sum(axis=1)
            ok = tot > 1e-6                                       # no nearby foreign peak -> no swap
            if ok.any():
                w_ok = w_sw[ok] / tot[ok, None]
                cdf = np.cumsum(w_ok, axis=1)
                u = rng.random(int(ok.sum()))[:, None]
                new_e = (u > cdf).sum(axis=1)
                sw_idx = np.flatnonzero(sw)[ok]
                cap = float(getattr(cfg, "swap_inflow_cap", 0.0))
                if cap > 0:                                       # realistic mis-ranging adds at most a
                    keep = np.ones(len(new_e), bool)           # fraction of the target's own count
                    for el in np.unique(new_e):
                        hit = np.flatnonzero(new_e == el)
                        allowed = int(cap * _true_n[el])
                        if len(hit) > allowed:
                            keep[rng.permutation(hit)[allowed:]] = False
                    sw_idx, new_e = sw_idx[keep], new_e[keep]
                    _inflow += np.bincount(new_e, minlength=len(names))
                eids[sw_idx] = new_e
        elif sw.any():                                            # legacy: uniformly random label
            eids[sw] = rng.integers(0, len(names), size=int(sw.sum()))
    if cfg.bg_frac > 0:                                            # background / un-ranged ions
        nb = int(cfg.bg_frac * n)
        # Background ions still reconstruct inside the analysed specimen envelope.  Sampling the
        # old rectangular bounding box visibly filled the empty corners around a tapered tip.
        base = coords[rng.integers(0, n, size=nb)]
        bg = base + rng.normal(0.0, 0.35 * a, size=(nb, 3))
        bge = rng.integers(0, len(names), nb)
        cap = float(getattr(cfg, "swap_inflow_cap", 0.0))
        if cap > 0:                                               # background inside a ranged window
            keep = np.ones(nb, bool)                              # (budget shared with mis-ranging)
            for el in np.unique(bge):
                hit = np.flatnonzero(bge == el)
                allowed = max(0, int(cap * _true_n[el]) - int(_inflow[el]))
                if len(hit) > allowed:
                    keep[rng.permutation(hit)[allowed:]] = False
            bg, bge = bg[keep], bge[keep]
            nb = int(keep.sum())
        coords = np.vstack([coords, bg]); eids = np.concatenate([eids, bge])
        labels = np.concatenate([labels, np.zeros(nb, np.int64)])
        instance = np.concatenate([instance, np.full(nb, -1, np.int64)])
        sdf = np.concatenate([sdf, np.full(nb, 1e3)])
        defect_sdf = np.concatenate([defect_sdf, np.full(nb, 1e3)])
        defect = np.concatenate([defect, np.zeros(nb, np.int64)])
        defect_vec = np.vstack([defect_vec, np.zeros((nb, 3))])
        segregation = np.concatenate([segregation, np.zeros(nb, np.float64)])
        mc = np.concatenate([mc, sample_mc(names[bge], rng, sigma=0.03 + cfg.mass_sigma,
            fallback_mc=_MC, molecular_prob=cfg.mol_frac, **_mass_options(cfg))])
        n = coords.shape[0]
    # ---- spatially-structured detection probability (detector + crystallographic artifacts) ----
    det_p = np.full(n, cfg.det_eff)
    rho_xy = np.linalg.norm(coords[:, :2], axis=1)
    rho_max = float(rho_xy.max()) + 1e-9
    fov = getattr(cfg, "fov_falloff", 0.0)
    if fov > 0:                                                    # detector-edge efficiency falloff
        det_p *= 1.0 - fov * (rho_xy / rho_max) ** 2
    for _ in range(int(getattr(cfg, "n_dead_zones", 0))):          # dead / degraded MCP patches
        czone = rng.uniform(-0.7, 0.7, 2) * rho_max
        rzone = rng.uniform(1.0, 3.0) * a
        inside = np.linalg.norm(coords[:, :2] - czone, axis=1) < rzone
        det_p[inside] *= rng.uniform(0.2, 0.6)
    n_poles = int(getattr(cfg, "pole_axes", 0))
    pole_depth = getattr(cfg, "pole_depth", 0.0)
    if n_poles > 0 and pole_depth > 0:
        # Crystallographic poles: low-index directions of the ROTATED crystal that point up the
        # analysis (z) axis produce low-density tubes along z in the reconstruction, plus a small
        # outward trajectory deflection (Breen 2023; Gault 2012). Zone line = depleted strip
        # between the first two poles.
        low_index = np.array([[0, 0, 1], [0, 1, 1], [1, 1, 1], [0, 1, 2], [1, 1, 2]], float)
        dirs = (low_index / np.linalg.norm(low_index, axis=1, keepdims=True)) @ rot.T
        dirs[dirs[:, 2] < 0] *= -1.0                              # point up the analysis axis
        order = np.argsort(-dirs[:, 2])                           # most z-aligned poles image first
        pole_r = getattr(cfg, "pole_r_lu", 2.5) * a
        pole_xy = []
        for d in dirs[order[:n_poles]]:
            pxy = d[:2] / (abs(d[2]) + 0.3) * 0.45 * rho_max      # pierce point in the FOV
            pole_xy.append(pxy)
            prho = np.linalg.norm(coords[:, :2] - pxy, axis=1)
            g = np.exp(-(prho / pole_r) ** 2)
            det_p *= 1.0 - pole_depth * g                          # density depletion at the pole
            out_dir = (coords[:, :2] - pxy) / (prho[:, None] + 1e-9)
            coords[:, :2] += 0.3 * pole_r * pole_depth * g[:, None] * out_dir  # outward deflection
        zone_depth = getattr(cfg, "zone_depth", 0.0)
        if zone_depth > 0 and len(pole_xy) >= 2:
            p0z, p1z = pole_xy[0], pole_xy[1]
            seg = p1z - p0z; L = np.linalg.norm(seg) + 1e-9; seg = seg / L
            t_par = np.clip((coords[:, :2] - p0z) @ seg, 0.0, L)
            d_perp = np.linalg.norm(coords[:, :2] - (p0z + t_par[:, None] * seg[None, :]), axis=1)
            det_p *= 1.0 - zone_depth * np.exp(-(d_perp / (0.6 * pole_r)) ** 2)
    keep = rng.random(n) < det_p                                   # detection efficiency (structured)
    if extra_loss is not None:                                    # localized excess free volume (GB/disloc core)
        el = np.zeros(n); el[:len(extra_loss)] = extra_loss       # pads bg ions with 0 -> never over-dropped
        keep &= rng.random(n) >= el
    if cfg.multihit_frac > 0 and n > 100:                          # correlated multi-hit loss
        mh_bias = getattr(cfg, "multihit_bias", 0.0)
        n_seed = int(cfg.multihit_frac * n)
        if mh_bias > 0:
            # Correlated field evaporation preferentially loses ONE prone species (De Geuser 2007:
            # same-species pileup on the detector, e.g. C in carbides): bias both the seed draw and
            # the removed neighbour toward that species.
            prone = int(rng.integers(0, int(eids.max()) + 1))
            w_seed = 1.0 + 9.0 * mh_bias * (eids == prone)
            w_seed = w_seed / w_seed.sum()
            seeds = rng.choice(n, n_seed, replace=False, p=w_seed)
            _, nn = cKDTree(coords).query(coords[seeds], k=4)
            same = eids[nn[:, 1:]] == eids[seeds, None]            # same-species among 3 nearest
            pick = np.where(same.any(axis=1), same.argmax(axis=1), 0)  # first same-species, else nearest
            keep[nn[np.arange(len(seeds)), 1 + pick]] = False
        else:
            seeds = rng.choice(n, n_seed, replace=False)
            _, nn = cKDTree(coords).query(coords[seeds], k=2)
            keep[nn[:, 1]] = False
    observ = np.zeros(n, dtype=np.float64)
    survived_orig = keep[:n0]
    if obs_nn.shape[1] > 0:
        retained_same = (obs_same & survived_orig[obs_nn]).sum(axis=1)
        retention = retained_same / obs_expected
    else:
        retention = survived_orig.astype(np.float64)
    displacement = np.linalg.norm(coords[:n0] - coords_ref, axis=1)
    resolution = np.exp(-displacement / max(0.75 * a, 1e-6))
    observ[:n0] = np.clip((retention - 0.05) / 0.40, 0.0, 1.0) * resolution

    coords, eids, mc, labels = coords[keep], eids[keep], mc[keep], labels[keep]
    instance, sdf = instance[keep], (sdf[keep] * a)               # distances -> nm
    defect_sdf = defect_sdf[keep] * a
    defect, defect_vec, observ = defect[keep], defect_vec[keep], observ[keep]
    segregation = segregation[keep]
    perm = rng.permutation(coords.shape[0])
    return (coords[perm], eids[perm], mc[perm], labels[perm], instance[perm], sdf[perm],
            defect_sdf[perm], defect[perm], defect_vec[perm], observ[perm],
            segregation[perm])


# ================================ alloy presets ===========================================
def _sys(**kw):
    return AlloySystem(**kw)


def _system_provenance(system):
    return {
        "material_class": str(system.material_class),
        "literature_dois": list(system.literature_dois),
    }


SYSTEMS = {
    # --- FCC + L1_2 gamma' ---
    "nimonic90": _sys(name="nimonic90", lattice="fcc", a_nm=0.356,
                      elements=["Ni", "Cr", "Co", "Ti", "Al"],
                      matrix={"Ni": .56, "Cr": .20, "Co": .18, "Ti": .03, "Al": .03},
                      phases=[PhaseSpec("L12", 1, corner={"Al": .60, "Ti": .34, "Ni": .06},
                                        other={"Ni": .90, "Co": .05, "Cr": .03, "Al": .02})]),
    "allmg": _sys(name="allmg", lattice="fcc", a_nm=0.404, elements=["Al", "Li", "Mg"],
                  matrix={"Al": .93, "Li": .05, "Mg": .02},
                  phases=[PhaseSpec("L12", 1, corner={"Li": .90, "Mg": .05, "Al": .05},
                                    other={"Al": .95, "Li": .03, "Mg": .02})]),
    "conialw": _sys(name="conialw", lattice="fcc", a_nm=0.356, elements=["Ni", "Co", "Al", "W", "Cr"],
                    matrix={"Ni": .45, "Co": .30, "Al": .10, "W": .05, "Cr": .10},
                    phases=[PhaseSpec("L12", 1, corner={"Al": .55, "W": .40, "Ni": .05},
                                      other={"Ni": .55, "Co": .40, "Cr": .05})]),
    # --- FCC + gamma' + gamma'' (two-phase A718) ---
    "a718": _sys(name="a718", lattice="fcc", a_nm=0.360,
                 elements=["Ni", "Cr", "Fe", "Nb", "Ti", "Al", "Mo"],
                 matrix={"Ni": .53, "Cr": .19, "Fe": .18, "Nb": .03, "Ti": .01, "Al": .01, "Mo": .05},
                 phases=[PhaseSpec("L12", 1, corner={"Al": .45, "Ti": .45, "Ni": .10},
                                   other={"Ni": .90, "Cr": .05, "Fe": .05}),
                         PhaseSpec("D022", 2, corner={"Nb": .85, "Ti": .10, "Ni": .05},
                                   other={"Ni": .92, "Cr": .04, "Fe": .04})]),
    # --- FCC ordering, weak/no composition contrast ---
    "aucu": _sys(name="aucu", lattice="fcc", a_nm=0.396, elements=["Au", "Cu"],
                 matrix={"Au": .5, "Cu": .5},
                 phases=[PhaseSpec("L10", 1, other={"Au": .5, "Cu": .5}, order_p=0.9)]),
    "l12_local": _sys(name="l12_local", lattice="fcc", a_nm=0.356, elements=["Ni", "Al"],
                      matrix={"Ni": .75, "Al": .25},
                      phases=[PhaseSpec("struct_domain", 1, other={"Ni": .75, "Al": .25}, order_p=0.85)]),
    "cocrni_csro": _sys(name="cocrni_csro", lattice="fcc", a_nm=0.356, elements=["Co", "Cr", "Ni"],
                        matrix={"Co": .34, "Cr": .33, "Ni": .33},
                        phases=[PhaseSpec("CSRO", 1, other={"Co": .34, "Cr": .33, "Ni": .33}, order_p=0.5)]),
    # --- BCC ---
    "fecr": _sys(name="fecr", lattice="bcc", a_nm=0.287, elements=["Fe", "Cr"],
                 matrix={"Fe": .80, "Cr": .20},
                 phases=[PhaseSpec("comp_cluster", 1, other={"Fe": .80, "Cr": .20}, solute="Cr", solute_frac=0.85)]),
    "feal_b2": _sys(name="feal_b2", lattice="bcc", a_nm=0.290, elements=["Fe", "Al"],
                    matrix={"Fe": .70, "Al": .30},
                    phases=[PhaseSpec("B2", 1, corner={"Fe": 1.0}, other={"Al": 1.0}, order_p=0.9)]),
    "fesi_d03": _sys(name="fesi_d03", lattice="bcc", a_nm=0.285, elements=["Fe", "Si"],
                     matrix={"Fe": .85, "Si": .15},
                     phases=[PhaseSpec("D03", 1, corner={"Si": 1.0}, other={"Fe": 1.0}, order_p=0.9)]),
    # --- HCP / Mg ---
    "mgzn": _sys(name="mgzn", lattice="hcp", a_nm=0.321, elements=["Mg", "Zn"],
                 matrix={"Mg": .95, "Zn": .05},
                 phases=[PhaseSpec("comp_cluster", 1, other={"Mg": .95, "Zn": .05}, solute="Zn", solute_frac=0.5)]),
    # Al-6060 (Al-Mg-Si): Al matrix, beta''/GP Mg-Si co-enriched precipitates (needle-like via random
    # aspect). Matches the real Patrik-Al-6060 tips (Al matrix ~0.5% Mg/Si, precip = Mg-Si clusters).
    "al6060": _sys(name="al6060", lattice="fcc", a_nm=0.405, elements=["Al", "Mg", "Si", "Fe"],
                   matrix={"Al": .983, "Mg": .008, "Si": .006, "Fe": .003},
                   phases=[PhaseSpec("comp_cluster", 1, other={"Mg": .45, "Si": .42, "Al": .13},
                                     solute="Si", solute_frac=0.2,
                                     aspect_scale=(0.45, 0.45, 2.8),
                                     segregation_solute="Si", segregation_frac=.18,
                                     segregation_width_scale=1.8)],
                   material_class="aluminum_alloy",
                   literature_dois=("10.1016/j.ultramic.2010.11.022",
                                    "10.1093/jmicro/dfv350")),
    # --- literature-derived aluminium precipitation families ---
    "alznmgcu_gp": _sys(
        name="alznmgcu_gp", lattice="fcc", a_nm=0.405,
        elements=["Al", "Zn", "Mg", "Cu"],
        matrix={"Al": .945, "Zn": .025, "Mg": .020, "Cu": .010},
        phases=[PhaseSpec(
            "comp_cluster", 1,
            other={"Al": .40, "Zn": .30, "Mg": .22, "Cu": .08},
            solute="Zn", solute_frac=.25, radius_scale=.55, interface_scale=1.4)],
        material_class="aluminum_alloy",
        literature_dois=("10.1093/micmic/ozad133",
                         "10.1017/S1431927607070900")),
    "alcu_multiscale": _sys(
        name="alcu_multiscale", lattice="fcc", a_nm=0.405,
        elements=["Al", "Cu", "Sn"],
        matrix={"Al": .967, "Cu": .030, "Sn": .003},
        phases=[
            PhaseSpec("comp_cluster", 1, other={"Al": .55, "Cu": .44, "Sn": .01},
                      solute="Cu", solute_frac=.18, radius_scale=.45,
                      aspect_scale=(1.0, 1.0, .45), interface_scale=1.5),
            PhaseSpec("comp_cluster", 2, other={"Al": .50, "Cu": .49, "Sn": .01},
                      solute="Cu", solute_frac=.35, radius_scale=1.35,
                      aspect_scale=(2.2, 2.2, .20), interface_scale=.7),
        ],
        material_class="aluminum_alloy",
        literature_dois=("10.1016/j.ultramic.2010.12.029",)),
    "alculi_multiphase": _sys(
        name="alculi_multiphase", lattice="fcc", a_nm=0.404,
        elements=["Al", "Cu", "Li", "Mg", "Ag"],
        matrix={"Al": .935, "Cu": .030, "Li": .020, "Mg": .010, "Ag": .005},
        phases=[
            PhaseSpec("comp_cluster", 1,
                      other={"Al": .48, "Cu": .26, "Li": .22, "Mg": .02, "Ag": .02},
                      solute="Li", solute_frac=.25, radius_scale=1.2,
                      aspect_scale=(2.4, 2.4, .18)),
            PhaseSpec("comp_cluster", 2,
                      other={"Al": .58, "Cu": .38, "Li": .02, "Mg": .01, "Ag": .01},
                      solute="Cu", solute_frac=.25, radius_scale=.85,
                      aspect_scale=(2.0, 2.0, .25)),
        ],
        material_class="aluminum_alloy",
        literature_dois=("10.1016/j.ultramic.2010.12.004",)),
    "alsczr_l12": _sys(
        name="alsczr_l12", lattice="fcc", a_nm=0.405,
        elements=["Al", "Sc", "Zr", "Mg"],
        matrix={"Al": .978, "Sc": .008, "Zr": .004, "Mg": .010},
        phases=[PhaseSpec(
            "L12", 1, corner={"Sc": .72, "Zr": .22, "Al": .06},
            other={"Al": .96, "Mg": .02, "Sc": .01, "Zr": .01},
            radius_scale=.75)],
        material_class="aluminum_alloy",
        literature_dois=("10.1002/sia.1699",
                         "10.1017/S1431927608080793")),
    # --- steels and nuclear alloys: high/low contrast, co-precipitates and decorated defects ---
    "rpv_cuminsi": _sys(
        name="rpv_cuminsi", lattice="bcc", a_nm=0.287,
        elements=["Fe", "Cu", "Mn", "Ni", "Si", "P"],
        matrix={"Fe": .954, "Cu": .004, "Mn": .015, "Ni": .015, "Si": .010, "P": .002},
        phases=[
            PhaseSpec("comp_cluster", 1,
                      other={"Fe": .18, "Cu": .64, "Mn": .06, "Ni": .06, "Si": .05, "P": .01},
                      solute="Cu", solute_frac=.22, radius_scale=.50),
            PhaseSpec("comp_cluster", 2,
                      other={"Fe": .28, "Cu": .02, "Mn": .24, "Ni": .25, "Si": .19, "P": .02},
                      solute="Ni", solute_frac=.18, radius_scale=.65,
                      interface_scale=1.5),
        ],
        material_class="ferritic_steel",
        literature_dois=("10.1017/s1431927618015581",
                         "10.1016/j.ultramic.2008.10.018",
                         "10.1016/j.jnucmat.2007.05.003")),
    "ods_yti_o": _sys(
        name="ods_yti_o", lattice="bcc", a_nm=0.287,
        elements=["Fe", "Cr", "Y", "Ti", "O"],
        matrix={"Fe": .865, "Cr": .125, "Y": .002, "Ti": .005, "O": .003},
        phases=[PhaseSpec(
            "comp_cluster", 1,
            other={"Fe": .12, "Cr": .06, "Y": .20, "Ti": .22, "O": .40},
            solute="O", solute_frac=.25, radius_scale=.42, interface_scale=1.5)],
        material_class="ods_ferritic_steel",
        literature_dois=("10.1016/j.ultramic.2012.12.011",
                         "10.1016/j.ultramic.2015.02.013")),
    "t91_mnni_si": _sys(
        name="t91_mnni_si", lattice="bcc", a_nm=0.287,
        elements=["Fe", "Cr", "Mn", "Ni", "Si", "Mo"],
        matrix={"Fe": .865, "Cr": .090, "Mn": .012, "Ni": .008, "Si": .010, "Mo": .015},
        phases=[PhaseSpec(
            "comp_cluster", 1,
            other={"Fe": .25, "Cr": .05, "Mn": .22, "Ni": .23, "Si": .22, "Mo": .03},
            solute="Ni", solute_frac=.15, radius_scale=.55, interface_scale=1.6)],
        material_class="martensitic_steel",
        literature_dois=("10.1016/j.mtla.2020.100946",
                         "10.1016/j.jnucmat.2020.152466")),
    "steel_nial_cu": _sys(
        name="steel_nial_cu", lattice="bcc", a_nm=0.289,
        elements=["Fe", "Ni", "Al", "Mn", "Cu"],
        matrix={"Fe": .84, "Ni": .06, "Al": .04, "Mn": .04, "Cu": .02},
        phases=[
            PhaseSpec("B2", 1, corner={"Ni": 1.0}, other={"Al": 1.0},
                      radius_scale=.80),
            PhaseSpec("comp_cluster", 2,
                      other={"Fe": .15, "Cu": .65, "Ni": .10, "Al": .05, "Mn": .05},
                      solute="Cu", solute_frac=.20, radius_scale=.45),
        ],
        material_class="maraging_steel",
        literature_dois=("10.1017/S1431927621000180",
                         "10.4028/www.scientific.net/AMR.634-638.2135")),
    "softmag_fesinbbcu": _sys(
        name="softmag_fesinbbcu", lattice="bcc", a_nm=0.286,
        elements=["Fe", "Si", "Nb", "B", "Cu"],
        matrix={"Fe": .735, "Si": .165, "Nb": .030, "B": .060, "Cu": .010},
        phases=[
            PhaseSpec("comp_cluster", 1,
                      other={"Fe": .12, "Si": .04, "Nb": .02, "B": .02, "Cu": .80},
                      solute="Cu", solute_frac=.18, radius_scale=.45),
            PhaseSpec("D03", 2, corner={"Si": 1.0}, other={"Fe": 1.0},
                      radius_scale=1.5),
        ],
        material_class="soft_magnetic_alloy",
        literature_dois=("10.1016/j.ultramic.2015.04.006",)),
    "stainless_cunsi_disloc": _sys(
        name="stainless_cunsi_disloc", lattice="fcc", a_nm=0.359,
        elements=["Fe", "Cr", "Ni", "Si", "Cu"],
        matrix={"Fe": .675, "Cr": .185, "Ni": .105, "Si": .015, "Cu": .020},
        phases=[
            PhaseSpec("dislocation", 0, solute="Si", solute_frac=.55),
            PhaseSpec("comp_cluster", 1,
                      other={"Fe": .15, "Cr": .04, "Ni": .14, "Si": .07, "Cu": .60},
                      solute="Cu", solute_frac=.20, radius_scale=.50),
        ],
        material_class="austenitic_steel",
        literature_dois=("10.1017/s1431927618015581",)),
    "steel_p_gb": _sys(
        name="steel_p_gb", lattice="bcc", a_nm=0.287,
        elements=["Fe", "Cr", "P", "Ni"],
        matrix={"Fe": .885, "Cr": .100, "P": .002, "Ni": .013},
        phases=[PhaseSpec(
            "polycrystal", 0, other={"Fe": .885, "Cr": .100, "P": .002, "Ni": .013},
            solute="P", solute_frac=.65)],
        material_class="ferritic_steel",
        literature_dois=("10.1016/j.ultramic.2012.12.013",)),
    # --- Ti/Zr/Mg systems ---
    "ti_moc": _sys(
        name="ti_moc", lattice="hcp", a_nm=0.295,
        elements=["Ti", "Mo", "C", "V"],
        matrix={"Ti": .925, "Mo": .040, "C": .005, "V": .030},
        phases=[PhaseSpec(
            "comp_cluster", 1, other={"Ti": .18, "Mo": .48, "C": .30, "V": .04},
            solute="C", solute_frac=.22, radius_scale=.45)],
        material_class="titanium_alloy",
        literature_dois=("10.1016/j.dib.2018.03.094",)),
    "tialv_dual": _sys(
        name="tialv_dual", lattice="hcp", a_nm=0.295,
        elements=["Ti", "Al", "V", "Mo"],
        matrix={"Ti": .875, "Al": .095, "V": .025, "Mo": .005},
        phases=[PhaseSpec("dual_phase", 1, other={"Ti": .77, "Al": .04, "V": .16, "Mo": .03})],
        material_class="titanium_alloy",
        literature_dois=("10.1179/1743284715y.0000000132",)),
    "zr_fecr": _sys(
        name="zr_fecr", lattice="hcp", a_nm=0.323,
        elements=["Zr", "Fe", "Cr", "Sn"],
        matrix={"Zr": .982, "Fe": .006, "Cr": .004, "Sn": .008},
        phases=[PhaseSpec(
            "comp_cluster", 1, other={"Zr": .18, "Fe": .50, "Cr": .25, "Sn": .07},
            solute="Fe", solute_frac=.20, radius_scale=.50)],
        material_class="zirconium_alloy",
        literature_dois=("10.1016/j.matlet.2012.09.059",)),
    "zr_nb": _sys(
        name="zr_nb", lattice="hcp", a_nm=0.323,
        elements=["Zr", "Nb", "Sn", "Fe"],
        matrix={"Zr": .970, "Nb": .018, "Sn": .008, "Fe": .004},
        phases=[PhaseSpec(
            "comp_cluster", 1, other={"Zr": .30, "Nb": .62, "Sn": .04, "Fe": .04},
            solute="Nb", solute_frac=.20, radius_scale=.65)],
        material_class="zirconium_alloy",
        literature_dois=("10.1016/j.jnucmat.2019.01.015",
                         "10.1016/j.actamat.2018.12.021")),
    "mgalzn": _sys(
        name="mgalzn", lattice="hcp", a_nm=0.321,
        elements=["Mg", "Al", "Zn", "Mn"],
        matrix={"Mg": .925, "Al": .045, "Zn": .025, "Mn": .005},
        phases=[PhaseSpec(
            "comp_cluster", 1, other={"Mg": .30, "Al": .30, "Zn": .37, "Mn": .03},
            solute="Zn", solute_frac=.20, aspect_scale=(.65, .65, 1.8))],
        material_class="magnesium_alloy"),
    # --- superalloys, HEAs, refractory and ordered functional alloys ---
    "co_superalloy_l12": _sys(
        name="co_superalloy_l12", lattice="fcc", a_nm=0.356,
        elements=["Co", "Ni", "Al", "W", "Cr"],
        matrix={"Co": .48, "Ni": .20, "Al": .10, "W": .08, "Cr": .14},
        phases=[PhaseSpec(
            "L12", 1, corner={"Al": .55, "W": .34, "Co": .06, "Ni": .05},
            other={"Co": .62, "Ni": .28, "Cr": .08, "W": .02})],
        material_class="co_base_superalloy",
        literature_dois=("10.1016/j.actamat.2019.01.046",)),
    "ni_alti_hierarchical": _sys(
        name="ni_alti_hierarchical", lattice="fcc", a_nm=0.357,
        elements=["Ni", "Al", "Ti", "Cr", "Co"],
        matrix={"Ni": .67, "Al": .12, "Ti": .08, "Cr": .08, "Co": .05},
        phases=[
            PhaseSpec("L12", 1, corner={"Al": .55, "Ti": .38, "Ni": .07},
                      other={"Ni": .90, "Co": .06, "Cr": .04}, radius_scale=1.4),
            PhaseSpec("comp_cluster", 2,
                      other={"Ni": .80, "Cr": .10, "Co": .07, "Al": .02, "Ti": .01},
                      solute="Cr", solute_frac=.12, radius_scale=.38),
        ],
        material_class="ni_base_superalloy",
        literature_dois=("10.1016/j.ultramic.2015.04.021",)),
    "ni_re_weak": _sys(
        name="ni_re_weak", lattice="fcc", a_nm=0.357,
        elements=["Ni", "Re", "Co", "Cr", "Al"],
        matrix={"Ni": .650, "Re": .030, "Co": .150, "Cr": .120, "Al": .050},
        phases=[PhaseSpec(
            "comp_cluster", 1,
            other={"Ni": .54, "Re": .12, "Co": .15, "Cr": .14, "Al": .05},
            solute="Re", solute_frac=.06, radius_scale=.45, interface_scale=1.8,
            segregation_solute="Re", segregation_frac=.12,
            segregation_width_scale=2.0)],
        material_class="ni_base_superalloy",
        literature_dois=("10.7449/2008/superalloys_2008_891_900",)),
    "wre": _sys(
        name="wre", lattice="bcc", a_nm=0.316,
        elements=["W", "Re", "Ta"],
        matrix={"W": .925, "Re": .065, "Ta": .010},
        phases=[PhaseSpec(
            "comp_cluster", 1, other={"W": .35, "Re": .62, "Ta": .03},
            solute="Re", solute_frac=.15, radius_scale=.50)],
        material_class="refractory_alloy",
        literature_dois=("10.1016/j.jnucmat.2018.04.031",
                         "10.1140/epjb/e2019-100244-y")),
    "hea_alcofeni_l12": _sys(
        name="hea_alcofeni_l12", lattice="fcc", a_nm=0.358,
        elements=["Al", "Co", "Fe", "Ni"],
        matrix={"Al": .10, "Co": .30, "Fe": .30, "Ni": .30},
        phases=[PhaseSpec(
            "L12", 1, corner={"Al": .72, "Ni": .15, "Co": .08, "Fe": .05},
            other={"Ni": .42, "Co": .31, "Fe": .25, "Al": .02})],
        material_class="hea_mea",
        literature_dois=("10.1063/5.0138924",)),
    "fept_l10": _sys(
        name="fept_l10", lattice="fcc", a_nm=0.386,
        elements=["Fe", "Pt"],
        matrix={"Fe": .50, "Pt": .50},
        phases=[PhaseSpec("L10", 1, other={"Fe": .50, "Pt": .50}, order_p=.92)],
        material_class="magnetic_intermetallic",
        literature_dois=("10.1016/j.jallcom.2011.11.134",)),
    "niti_b2": _sys(
        name="niti_b2", lattice="bcc", a_nm=0.301,
        elements=["Ni", "Ti", "Hf"],
        matrix={"Ni": .50, "Ti": .47, "Hf": .03},
        phases=[PhaseSpec("B2", 1, corner={"Ni": 1.0}, other={"Ti": 1.0}, order_p=.88)],
        material_class="shape_memory_alloy",
        literature_dois=("10.1016/j.ultramic.2015.03.003",)),
    # --- abstract controls ---
    "comp_only": _sys(name="comp_only", lattice="fcc", a_nm=0.36, elements=["Ni", "Cr"],
                      matrix={"Ni": .90, "Cr": .10},
                      phases=[PhaseSpec("comp_cluster", 1, other={"Ni": .90, "Cr": .10}, solute="Cr", solute_frac=0.6)]),
    "struct_only": _sys(name="struct_only", lattice="fcc", a_nm=0.36, elements=["Ni", "Cr"],
                        matrix={"Ni": .5, "Cr": .5},
                        phases=[PhaseSpec("struct_domain", 1, other={"Ni": .5, "Cr": .5}, order_p=0.85)]),
    "negative": _sys(name="negative", lattice="fcc", a_nm=0.36, elements=["Ni", "Cr", "Co"],
                     matrix={"Ni": .6, "Cr": .2, "Co": .2}, phases=[]),
    # --- DUAL-PHASE (two co-existing matrix phases, interpenetrating) ---
    "fecr_spinodal": _sys(name="fecr_spinodal", lattice="bcc", a_nm=0.287, elements=["Fe", "Cr"],
                          matrix={"Fe": .82, "Cr": .18},      # phase A = Fe-rich alpha
                          phases=[PhaseSpec("dual_phase", 1, other={"Cr": .80, "Fe": .20})]),  # phase B = Cr-rich alpha'
    # --- TWO PRECIPITATE TYPES in one matrix (beyond A718): gamma' L1_2 + Cr-rich TCP-like cluster ---
    "superalloy_2p": _sys(name="superalloy_2p", lattice="fcc", a_nm=0.358,
                          elements=["Ni", "Cr", "Co", "Al", "Ti", "W"],
                          matrix={"Ni": .55, "Cr": .16, "Co": .16, "Al": .05, "Ti": .04, "W": .04},
                          phases=[PhaseSpec("L12", 1, corner={"Al": .55, "Ti": .35, "Ni": .10},
                                            other={"Ni": .88, "Co": .08, "Cr": .04}),
                                  PhaseSpec("comp_cluster", 2, other={"Ni": .55, "Cr": .16, "Co": .16,
                                            "Al": .05, "Ti": .04, "W": .04}, solute="Cr", solute_frac=0.7)]),
    # Cr/Mo dual-phase superalloy (matches the real R56_06112/06773 tips: Cr/Mo-enriched second
    # phase, LOW chemical contrast, not the Al/Ti gamma'). Precipitate is Cr+Mo rich vs Ni matrix.
    "crmo_superalloy": _sys(name="crmo_superalloy", lattice="fcc", a_nm=0.360,
                            elements=["Ni", "Cr", "Mo", "Co", "Al", "Ti"],
                            # Tuned to the REAL R56_06773 profile: overall Cr/Mo-rich, LOW contrast.
                            # matrix Cr+Mo ~60% (real ~68%), precipitate Cr+Mo ~92% (real ~98%).
                            matrix={"Cr": .42, "Mo": .18, "Ni": .27, "Co": .08, "Al": .03, "Ti": .02},
                            phases=[PhaseSpec("comp_cluster", 1,
                                              other={"Cr": .55, "Mo": .37, "Ni": .06, "Co": .02},
                                              solute="Mo", solute_frac=0.15)]),
    # Four-class low-contrast bank for R56_06773. The roles follow the
    # registered chemistry audit: two Cr/Mo-rich populations and one rarer
    # Al/Ni-rich population. Inference still uses only ranged ions and coords.
    # Measured on the real tip (16.0M ions, k=50 local Cr fraction): the local-Cr
    # histogram is bimodal with modes at 0.50-0.60 and 0.90-1.00 and a trough at
    # ~0.775, so this is a bulk two-phase decomposition, not precipitates in a
    # matrix.  Splitting there gives 36.7% Cr-rich (Cr 91.9 / Ni 3.3 / Mo 2.9 /
    # Al 0.7) against 63.3% Ni-bearing (Cr 53.2 / Ni 42.9 / Al 2.4 / Mo 0.25),
    # i.e. Mo partitions ~12x into the Cr-rich phase and Al ~3x the other way.
    # ``dual_phase`` samples a 0.3-0.6 second-phase fraction, which brackets the
    # measured 0.367.  Compositions below are those measurements renormalised over
    # the four modelled elements.
    "r56_06773_twophase": _sys(
        name="r56_06773_twophase", lattice="bcc", a_nm=0.2885,
        elements=["Cr", "Ni", "Al", "Mo"],
        matrix={"Cr": .539, "Ni": .434, "Al": .025, "Mo": .002},
        phases=[PhaseSpec("dual_phase", 1,
                          other={"Cr": .930, "Ni": .033, "Al": .008, "Mo": .029})],
        material_class="cr_mo_superalloy"),
    # Superseded by ``r56_06773_twophase``: classes 1 and 2 differ only in degree
    # along one Cr axis (.80 vs .87) and class 3 is barely distinguishable from the
    # matrix (Cr .56/Ni .35 vs .54/.43), which caps held-out macro-F1 at 0.4969.
    "r56_06773_multiphase": _sys(
        name="r56_06773_multiphase", lattice="bcc", a_nm=0.2885,
        elements=["Cr", "Ni", "Al", "Mo"],
        matrix={"Cr": .54, "Ni": .43, "Al": .018, "Mo": .012},
        phases=[
            PhaseSpec("comp_cluster", 1,
                      other={"Cr": .80, "Ni": .15, "Al": .024, "Mo": .026},
                      solute="Mo", solute_frac=.026, radius_scale=1.15),
            PhaseSpec("comp_cluster", 2,
                      other={"Cr": .87, "Ni": .09, "Al": .012, "Mo": .028},
                      solute="Mo", solute_frac=.028, radius_scale=.85),
            PhaseSpec("comp_cluster", 3,
                      other={"Cr": .56, "Ni": .35, "Al": .078, "Mo": .012},
                      solute="Al", solute_frac=.078, radius_scale=.55),
        ],
        material_class="cr_mo_superalloy"),
    # --- gamma/gamma' superalloy (matches the real R56 Superalloy tips; eval those qualitatively) ---
    "superalloy_gamma": _sys(name="superalloy_gamma", lattice="fcc", a_nm=0.358,
                             elements=["Ni", "Cr", "Co", "Al", "Ti", "W", "Mo"],
                             matrix={"Ni": .52, "Cr": .17, "Co": .17, "Al": .04, "Ti": .03, "W": .03, "Mo": .04},
                             phases=[PhaseSpec("L12", 1, corner={"Al": .50, "Ti": .40, "Ni": .10},
                                               other={"Ni": .88, "Co": .07, "Cr": .05})]),
    # --- bicrystal: grain-boundary detection (structural defect, chemistry-blind) ---
    "bicrystal": _sys(name="bicrystal", lattice="fcc", a_nm=0.356, elements=["Ni", "Cr"],
                      matrix={"Ni": .80, "Cr": .20},
                      phases=[PhaseSpec("polycrystal", 1, other={"Ni": .80, "Cr": .20})]),
    # --- dislocations (edge, elastic field + line-distance/tangent GT) ---
    "edge_disloc": _sys(name="edge_disloc", lattice="fcc", a_nm=0.356, elements=["Ni", "Cr"],
                        matrix={"Ni": .90, "Cr": .10},
                        phases=[PhaseSpec("dislocation", 1, other={"Ni": .90, "Cr": .10},
                                          solute="Cr", solute_frac=0.6)]),          # Cottrell-decorated
    "disloc_neutral": _sys(name="disloc_neutral", lattice="fcc", a_nm=0.356, elements=["Ni", "Cr"],
                            matrix={"Ni": .5, "Cr": .5},
                            phases=[PhaseSpec("dislocation", 1, other={"Ni": .5, "Cr": .5})]),  # chemistry-neutral
    # --- explicit multi-label co-occurrence controls ---
    "precip_on_gb": _sys(name="precip_on_gb", lattice="fcc", a_nm=0.356,
                          elements=["Ni", "Cr", "Co", "Al", "Ti"],
                          matrix={"Ni": .62, "Cr": .18, "Co": .15, "Al": .03, "Ti": .02},
                          phases=[PhaseSpec("polycrystal", 0),
                                  PhaseSpec("L12", 1, corner={"Al": .55, "Ti": .38, "Ni": .07},
                                            other={"Ni": .88, "Co": .08, "Cr": .04})]),
    "precip_on_disloc": _sys(name="precip_on_disloc", lattice="fcc", a_nm=0.356,
                              elements=["Ni", "Cr", "Co", "Al", "Ti"],
                              matrix={"Ni": .62, "Cr": .18, "Co": .15, "Al": .03, "Ti": .02},
                              phases=[PhaseSpec("dislocation", 0, solute="Cr", solute_frac=0.5),
                                      PhaseSpec("L12", 1, corner={"Al": .55, "Ti": .38, "Ni": .07},
                                                other={"Ni": .88, "Co": .08, "Cr": .04})]),
}

# Exact material registry used to create the V30 six-cycle bank. Keep this immutable: V32 trains
# the improved model once on this bank and once on every current system, isolating data coverage
# from architecture/loss changes.
LEGACY_BANK_SYSTEMS = (
    "nimonic90", "allmg", "conialw", "a718", "aucu", "l12_local",
    "comp_only", "struct_only", "fecr", "feal_b2", "fesi_d03", "mgzn",
    "cocrni_csro", "superalloy_gamma", "superalloy_2p", "crmo_superalloy",
    "fecr_spinodal", "bicrystal", "edge_disloc", "disloc_neutral", "al6060",
    "precip_on_gb", "precip_on_disloc",
)

# Stable manifest for reviews/tests and balanced material-family sampling. ``al6060`` predates
# this pass but is included because its morphology/provenance were upgraded from the same screen.
LITERATURE_DERIVED_SYSTEMS = (
    "al6060", "alznmgcu_gp", "alcu_multiscale", "alculi_multiphase", "alsczr_l12",
    "rpv_cuminsi", "ods_yti_o", "t91_mnni_si", "steel_nial_cu", "softmag_fesinbbcu",
    "stainless_cunsi_disloc", "steel_p_gb", "ti_moc", "tialv_dual", "zr_fecr",
    "zr_nb", "mgalzn", "co_superalloy_l12", "ni_alti_hierarchical", "ni_re_weak",
    "wre", "hea_alcofeni_l12", "fept_l10", "niti_b2",
)

# Small focused overlay used to supervise the segregation head without regenerating or
# duplicating the full base bank. It spans the three physically distinct contexts that the head
# must not confuse with precipitate membership: grain boundary, dislocation and phase interface.
SEGREGATION_SYSTEMS = (
    "steel_p_gb", "stainless_cunsi_disloc", "al6060", "ni_re_weak",
)

_PHASE_NAME_OVERRIDES = {
    "nimonic90": {1: "gamma_prime"},
    "allmg": {1: "delta_prime"},
    "conialw": {1: "gamma_prime"},
    "a718": {1: "gamma_prime", 2: "gamma_double_prime"},
    "alznmgcu_gp": {1: "gp_zone"},
    "alcu_multiscale": {1: "gp_zone", 2: "theta_plate"},
    "alculi_multiphase": {1: "t1_plate", 2: "theta_prime_plate"},
    "alsczr_l12": {1: "al3_sczr"},
    "rpv_cuminsi": {1: "cu_rich_cluster", 2: "mn_ni_si_cluster"},
    "ods_yti_o": {1: "yti_oxide_cluster"},
    "t91_mnni_si": {1: "mn_ni_si_cluster"},
    "steel_nial_cu": {1: "nial_b2", 2: "cu_rich_cluster"},
    "softmag_fesinbbcu": {1: "cu_cluster", 2: "fe3si_ordered_region"},
    "stainless_cunsi_disloc": {1: "cu_rich_cluster"},
    "ti_moc": {1: "mo_c_cluster"},
    "tialv_dual": {1: "beta_phase"},
    "zr_fecr": {1: "fe_cr_cluster"},
    "zr_nb": {1: "nb_rich_cluster"},
    "mgalzn": {1: "al_zn_cluster"},
    "co_superalloy_l12": {1: "gamma_prime"},
    "ni_alti_hierarchical": {1: "gamma_prime", 2: "cr_rich_secondary_cluster"},
    "ni_re_weak": {1: "re_rich_cluster"},
    "wre": {1: "re_rich_cluster"},
    "hea_alcofeni_l12": {1: "l12_ordered_region"},
    "fept_l10": {1: "l10_ordered_region"},
    "niti_b2": {1: "b2_ordered_region"},
    "superalloy_gamma": {1: "gamma_prime"},
    "superalloy_2p": {1: "gamma_prime", 2: "cr_rich_cluster"},
    "r56_06773_multiphase": {
        1: "precipitate_I", 2: "precipitate_II", 3: "precipitate_III"},
    "r56_06773_twophase": {1: "cr_rich_phase"},
}


def make_dataset(system_name, seed=None, cfg=None, strong_defect=False, difficulty=1.0,
                 force_all_phases=False, mass_spectrum_options=None):
    """Generate one tip with aligned phase, defect, geometry and observability ground truth.
    strong_defect adds free-volume/disorder GB & dislocation cores (APT-resolvable structural
    signal); difficulty<1 runs the noise/detection curriculum. Both default to today's behaviour."""
    system = SYSTEMS[system_name]
    generated_cfg = cfg is None
    base_seed = 0 if seed is None else int(seed)
    attempts = 8 if generated_cfg and force_all_phases else 1
    out = None
    for attempt in range(attempts):
        if generated_cfg:
            # If a very small phase falls entirely outside the physical needle, regenerate the
            # deterministic morphology rather than falsely advertising an all-phase control.
            cfg = SynthConfig.sample(base_seed + attempt * 1_000_003,
                                     negative_prob=(1.0 if system_name == "negative" else 0.12),
                                     difficulty=difficulty, strong_defect=strong_defect,
                                     force_all_phases=force_all_phases)
        cfg = _mass_config(cfg, mass_spectrum_options)
        if force_all_phases:
            cfg.force_all_phases = True
        out = generate(system, cfg)
        # ``polycrystal`` and ``dislocation`` are morphology controllers: their labels belong to
        # the independent defect target, not the material-phase target.  Co-occurring precipitate
        # specs that follow them still have to survive the crop.
        expected = {int(p.label) for p in system.phases
                    if int(p.label) > 0 and p.kind not in ("polycrystal", "dislocation")}
        present = set(np.unique(out[2]).tolist())
        if not force_all_phases or expected.issubset(present):
            break
    else:
        raise RuntimeError(
            f"could not retain every requested {system_name} phase inside the APT specimen "
            f"after {attempts} deterministic attempts")
    out[-1]["generation_attempt"] = int(attempt)
    # Bump this whenever the aligned target contract changes. Confirmatory training can require
    # this version so an old bank cannot silently replace missing heads with fallback targets.
    out[-1]["target_schema_version"] = 4
    names = _PHASE_NAME_OVERRIDES.get(system_name, {})
    out[-1]["phase_names"] = {
        str(int(p.label)): names.get(int(p.label), str(p.kind).lower())
        for p in system.phases if int(p.label) > 0
    }
    return out


PREVALENCE_GRID = (0.005, 0.008, 0.0125, 0.02, 0.035, 0.05, 0.08, 0.12, 0.20, 0.30)
# Dedicated low-prevalence A718 curriculum.  Six 20-tip cycles cover the same ten levels in
# train/validation/test while keeping every clean/degraded specimen pair in exactly one split.
A718_LOW_PREVALENCE_GRID = (
    0.0010, 0.0015, 0.0025, 0.0040, 0.0060,
    0.0080, 0.0100, 0.0125, 0.0160, 0.0200,
)



# Ten matched latent regimes per cycle. Every train/validation/test cycle contains A718 matrix-only
# and chemistry-hard nulls, gamma-prime-only, gamma-double-prime-only and mixed specimens.
A718_RARE_EVENT_SPECS = (
    {"role": "matrix_null", "target": None, "phase_labels": (), "size": "null"},
    {"role": "gamma_prime", "target": 0.0010, "phase_labels": (1,), "size": "many_tiny"},
    {"role": "gamma_double_prime", "target": 0.0015, "phase_labels": (2,), "size": "many_tiny"},
    {"role": "both", "target": 0.0025, "phase_labels": (1, 2), "size": "few_larger"},
    {"role": "gamma_prime", "target": 0.0040, "phase_labels": (1,), "size": "few_larger"},
    {"role": "gamma_double_prime", "target": 0.0060, "phase_labels": (2,), "size": "few_larger"},
    {"role": "both", "target": 0.0080, "phase_labels": (1, 2), "size": "many_tiny"},
    {"role": "nb_hard_null", "target": None, "phase_labels": (), "size": "null"},
    {"role": "alti_hard_null", "target": None, "phase_labels": (), "size": "null"},
    {"role": "both", "target": 0.0200, "phase_labels": (1, 2), "size": "edge_mixed"},
)

def real_anchored_reconstruction_config(cfg: SynthConfig, seed=None, recoverable_bias=False) -> SynthConfig:
    """Apply one coherent mild/nominal/severe APT reconstruction profile.

    The ranges anchor the synthetic perturbations to experimental APT/AtomNet regimes rather
    than independently drawing every artifact at its maximum.  For an A718 lattice parameter of
    about 0.36 nm, the lateral resolution ranges below span roughly 0.10--0.50 nm, the depth
    resolution spans roughly 0.08--0.20 nm, and detector efficiency spans 36--80%.
    """
    rng = np.random.default_rng(
        int(cfg.seed if seed is None else seed) + 7_190_417)
    severity_probability = (
        [0.45, 0.45, 0.10] if recoverable_bias else [0.25, 0.50, 0.25])
    severity = str(rng.choice(
        ["mild", "nominal", "severe"], p=severity_probability))
    ranges = {
        "mild": {
            "det_eff": (0.70, 0.80), "noise_xy_lu": (0.28, 0.55),
            "noise_z_lu": (0.22, 0.34), "local_mag": (0.005, 0.025),
            "mass_sigma": (0.06, 0.12), "swap_frac": (0.005, 0.025),
            "phase_mag": (-0.08, 0.08), "pole_depth": (0.10, 0.35),
            "zone_depth": (0.02, 0.15), "fov_falloff": (0.02, 0.12),
        },
        "nominal": {
            "det_eff": (0.50, 0.70), "noise_xy_lu": (0.55, 0.95),
            "noise_z_lu": (0.30, 0.48), "local_mag": (0.015, 0.050),
            "mass_sigma": (0.10, 0.20), "swap_frac": (0.015, 0.050),
            "phase_mag": (-0.16, 0.16), "pole_depth": (0.25, 0.60),
            "zone_depth": (0.08, 0.28), "fov_falloff": (0.08, 0.25),
        },
        "severe": {
            "det_eff": (0.36, 0.52), "noise_xy_lu": (0.95, 1.40),
            "noise_z_lu": (0.45, 0.56), "local_mag": (0.035, 0.080),
            "mass_sigma": (0.18, 0.30), "swap_frac": (0.035, 0.080),
            "phase_mag": (-0.25, 0.25), "pole_depth": (0.45, 0.78),
            "zone_depth": (0.18, 0.42), "fov_falloff": (0.18, 0.38),
        },
    }[severity]

    def draw(name):
        low, high = ranges[name]
        return float(rng.uniform(low, high))

    has_poles = bool(rng.random() < {"mild": 0.45, "nominal": 0.75, "severe": 0.90}[severity])
    dead_zone_max = {"mild": 1, "nominal": 2, "severe": 4}[severity]
    return replace(
        cfg,
        det_eff=draw("det_eff"),
        noise_xy_lu=draw("noise_xy_lu"),
        noise_z_lu=draw("noise_z_lu"),
        local_mag=draw("local_mag"),
        mass_sigma=draw("mass_sigma"),
        swap_frac=draw("swap_frac"),
        swap_tau=float(rng.uniform(0.30, 1.50)),
        phase_mag=draw("phase_mag"),
        pole_axes=int(rng.integers(1, 5)) if has_poles else 0,
        pole_depth=draw("pole_depth") if has_poles else 0.0,
        pole_r_lu=float(rng.uniform(1.5, 5.0)),
        zone_depth=draw("zone_depth") if has_poles else 0.0,
        fov_falloff=draw("fov_falloff"),
        n_dead_zones=int(rng.integers(0, dead_zone_max + 1)),
        multihit_frac=float(rng.uniform(0.01, 0.10)),
        multihit_bias=float(rng.uniform(0.20, 0.90)),
        mol_frac=float(rng.uniform(0.02, 0.20)),
        chromatic_lu=float(rng.uniform(0.05, 0.50)),
        degradation_profile=f"real_anchored_{severity}",
    )


def clean_reconstruction_config(cfg: SynthConfig) -> SynthConfig:
    """Return the clean member of a paired specimen without changing its latent microstructure.

    The random seed, precipitate centres/shapes, lattice orientation and chemistry are identical
    to the degraded member.  Only reconstruction/detection artifacts are disabled.  The APT-tip
    envelope is deliberately retained, so both views remain needle-shaped specimens.
    """
    return replace(
        cfg,
        det_eff=1.0,
        noise_xy_lu=0.0,
        noise_z_lu=0.0,
        local_mag=0.0,
        scale_xyz=(1.0, 1.0, 1.0),
        z_shear=0.0,
        multihit_frac=0.0,
        mass_sigma=0.03,
        swap_frac=0.0,
        bg_frac=0.0,
        phase_mag=0.0,
        chromatic_lu=0.0,
        pole_axes=0,
        pole_depth=0.0,
        zone_depth=0.0,
        fov_falloff=0.0,
        n_dead_zones=0,
        multihit_bias=0.0,
        mol_frac=0.0,
        swap_tau=0.0,
        degradation_view="clean",
        degradation_profile="clean",
    )


def make_prevalence_pair(system_name, pair_index, target_prevalence=None, *,
                         strong_defect=False, difficulty=1.0, force_all_phases=False,
                         max_attempts=8, tune_steps=7, prevalence_grid=None,
                         degradation_profile="default", rare_event_profile=False,
                         interface_strata=False, mass_spectrum_options=None):
    """Generate clean/degraded views of one latent APT specimen.

    Discrete-precipitate systems are radius-tuned *after the APT-tip crop and detector model* so
    low-prevalence examples cover the clean-A718 regime.  Defect-only, null and interpenetrating
    dual-phase systems keep their natural fraction because a precipitate-radius target is not
    meaningful for those morphologies.
    """
    system = SYSTEMS[system_name]
    material_phases = [
        p for p in system.phases
        if int(p.label) > 0 and p.kind not in ("polycrystal", "dislocation", "dual_phase")
    ]
    rare_spec = None
    rare_resolvable = str(rare_event_profile).lower() in {"resolvable", "a718_rare_resolvable"}
    if rare_event_profile:
        if system_name != "a718":
            raise ValueError("rare_event_profile is only defined for A718")
        rare_spec = A718_RARE_EVENT_SPECS[
            int(pair_index) % len(A718_RARE_EVENT_SPECS)]
        targetable = rare_spec["target"] is not None
        target = (
            -1.0 if not targetable else
            float(rare_spec["target"])
            if target_prevalence is None else float(target_prevalence))
    else:
        targetable = bool(material_phases)
        selected_grid = PREVALENCE_GRID if prevalence_grid is None else tuple(prevalence_grid)
        if not selected_grid:
            raise ValueError("prevalence_grid must contain at least one target")
        target = (float(selected_grid[int(pair_index) % len(selected_grid)])
                  if target_prevalence is None else float(target_prevalence))
    # A long, thin Al-6060 beta'' needle cannot occupy 20-30% of a tapered APT tip.
    if system_name == "al6060":
        target = min(target, 0.05)
    if not targetable:
        target = -1.0

    last_error = None
    for attempt in range(int(max_attempts)):
        seed = int(pair_index) + attempt * 1_000_003
        cfg = SynthConfig.sample(
            seed,
            negative_prob=(1.0 if system_name == "negative" else 0.12),
            difficulty=difficulty,
            strong_defect=strong_defect,
            force_all_phases=force_all_phases,
        )
        if rare_spec is not None:
            profile_rng = np.random.default_rng(seed + 81_227)
            role = str(rare_spec["role"])
            if targetable:
                size_regime = str(rare_spec["size"])
                if size_regime == "many_tiny":
                    if rare_resolvable:
                        n_precip = 2
                        radii = profile_rng.uniform(2.4, 4.2, n_precip).tolist()
                    else:
                        n_precip = 10
                        radii = profile_rng.uniform(1.0, 2.2, n_precip).tolist()
                    edge_bias = 0.20
                elif size_regime == "edge_mixed":
                    n_precip = 6
                    radii = profile_rng.uniform(1.4, 4.0, n_precip).tolist()
                    edge_bias = 0.75
                else:
                    n_precip = 3
                    radii = profile_rng.uniform(2.5, 4.8, n_precip).tolist()
                    edge_bias = 0.25
                aspects = [
                    tuple(float(value) for value in profile_rng.uniform(0.7, 1.4, 3))
                    for _ in range(n_precip)]
                cfg = replace(
                    cfg, has_phase=True, force_all_phases=True,
                    selected_phase_labels=tuple(rare_spec["phase_labels"]),
                    n_precip=n_precip, radii_lu=radii, aspects=aspects,
                    precipitate_edge_bias=edge_bias, comp_fluct=0.0,
                    hard_negative_mode="")
            else:
                hard_mode = {
                    "nb_hard_null": "a718_nb_wave",
                    "alti_hard_null": "a718_alti_wave",
                }.get(role, "")
                cfg = replace(
                    cfg, has_phase=False, force_all_phases=False,
                    selected_phase_labels=(), n_precip=0, radii_lu=[], aspects=[],
                    comp_fluct=0.0, hard_negative_mode=hard_mode)
        if interface_strata:
            cfg = replace(
                cfg, interface_lu=(0.30, 0.55, 0.90, 1.60, 2.80)[
                    int(pair_index) % 5])
        if degradation_profile == "real_anchored":
            cfg = real_anchored_reconstruction_config(
                cfg, seed=seed, recoverable_bias=bool(rare_event_profile))
        elif degradation_profile != "default":
            raise ValueError(
                f"unknown degradation_profile {degradation_profile!r}; "
                "expected 'default' or 'real_anchored'")
        cfg = replace(cfg, pair_seed=int(pair_index), target_prevalence=target,
                      degradation_view="degraded")
        cfg = _mass_config(cfg, mass_spectrum_options)
        degraded = None
        for _ in range(int(tune_steps) if targetable else 1):
            try:
                degraded = make_dataset(
                    system_name, cfg=cfg, strong_defect=strong_defect,
                    difficulty=difficulty,
                    force_all_phases=(force_all_phases and not rare_event_profile))
            except RuntimeError as exc:
                last_error = exc
                degraded = None
                break
            actual = float((degraded[2] > 0).mean())
            tolerance = max(0.0010, 0.20 * target) if targetable else 0.0
            if not targetable or abs(actual - target) <= tolerance:
                break
            if actual <= 0.0:
                degraded = None
                break
            radius_scale = float(np.clip((target / actual) ** (1.0 / 3.0), 0.35, 2.5))
            cfg = replace(cfg, radii_lu=[max(0.35, r * radius_scale) for r in cfg.radii_lu])
        if degraded is None:
            continue
        actual = float((degraded[2] > 0).mean())
        if targetable and abs(actual - target) > max(0.0015, 0.25 * target):
            last_error = RuntimeError(
                f"{system_name} prevalence tuning ended at {actual:.5f}, target={target:.5f}")
            continue
        try:
            clean = make_dataset(
                system_name, cfg=clean_reconstruction_config(cfg),
                strong_defect=strong_defect, difficulty=difficulty,
                force_all_phases=(force_all_phases and not rare_event_profile))
        except RuntimeError as exc:
            last_error = exc
            continue
        for view_name, item in (("clean", clean), ("degraded", degraded)):
            item[-1].update(
                bank_schema_version=4,
                pair_index=int(pair_index),
                pair_seed=int(seed),
                rare_event_role=(
                    str(rare_spec["role"]) if rare_spec is not None else ""),
                rare_size_regime=(
                    str(rare_spec["size"]) if rare_spec is not None else ""),
                selected_phase_labels=list(getattr(cfg, "selected_phase_labels", ())),
                retained_positive_atoms=int(np.count_nonzero(item[2] > 0)),
                degradation_view=view_name,
                requested_prevalence=(None if target < 0 else target),
                achieved_prevalence=float((item[2] > 0).mean()),
            )
        return clean, degraded
    raise RuntimeError(
        f"could not generate a valid paired specimen for {system_name} pair={pair_index}"
        + (f": {last_error}" if last_error is not None else ""))



ORDERING_TWIN_SYSTEMS = ("aucu", "l12_local", "cocrni_csro", "feal_b2")


def _ordering_noise_config(cfg: SynthConfig, regime: str, rng) -> SynthConfig:
    """Controlled AtomNet-style clean/mild/moderate/harsh reconstruction ladder."""
    if regime == "clean":
        return clean_reconstruction_config(cfg)
    ranges = {
        "mild": (0.78, 0.28, 0.18, 0.01, 0.01),
        "moderate": (0.62, 0.65, 0.34, 0.03, 0.03),
        "harsh": (0.43, 1.15, 0.52, 0.06, 0.06),
    }
    det_eff, noise_xy, noise_z, local_mag, swap_frac = ranges[regime]
    return replace(
        cfg, det_eff=float(np.clip(det_eff + rng.normal(0.0, 0.025), 0.35, 0.9)),
        noise_xy_lu=float(max(0.0, noise_xy + rng.normal(0.0, 0.05))),
        noise_z_lu=float(max(0.0, noise_z + rng.normal(0.0, 0.03))),
        local_mag=float(local_mag), swap_frac=float(swap_frac),
        degradation_view="degraded", degradation_profile=f"ordering_{regime}")


def make_ordering_twin_pair(system_name, pair_index, *, difficulty=1.0, mass_spectrum_options=None):
    """Exact-coordinate ordered/disordered twins with identical composition and nuisances.

    The shuffled twin retains the ordered specimen's coordinates, phase-region composition,
    detector mask and mass spectrum, but permutes ranged ion identities within each latent
    ordered domain and carries an all-matrix binary target. This prevents chemistry, morphology,
    or detector artefacts from solving the ordering task.
    """
    if system_name not in ORDERING_TWIN_SYSTEMS:
        raise ValueError(
            f"ordering twins support {ORDERING_TWIN_SYSTEMS}, got {system_name!r}")
    seed = int(pair_index) + 2_700_001
    rng = np.random.default_rng(seed + 771)
    cfg = SynthConfig.sample(
        seed, negative_prob=0.0, difficulty=difficulty, force_all_phases=True)
    regime = ("clean", "mild", "moderate", "harsh")[
        int(pair_index) % 4]
    n_precip = int(rng.integers(3, 9))
    cfg = replace(
        cfg, has_phase=True, force_all_phases=True, misfit=0.0,
        n_precip=n_precip,
        radii_lu=rng.uniform(1.2, 4.2, n_precip).tolist(),
        aspects=[tuple(float(value) for value in rng.uniform(0.7, 1.4, 3))
                 for _ in range(n_precip)],
        interface_lu=(0.4, 0.8, 1.5, 2.5)[int(pair_index) % 4],
        precipitate_edge_bias=(0.15, 0.25, 0.40, 0.55)[int(pair_index) % 4],
        ordering_pair_index=int(pair_index), ordering_pair_role="ordered")
    cfg = _ordering_noise_config(cfg, regime, rng)
    cfg = replace(cfg, ordering_pair_index=int(pair_index), ordering_pair_role="ordered")
    cfg = _mass_config(cfg, mass_spectrum_options)
    ordered = make_dataset(system_name, cfg=cfg, difficulty=difficulty)

    (coords, eids, labels, mc, instance, sdf, defect_sdf, defect,
     defect_vec, observability, segregation, metadata) = ordered
    shuffled_eids = np.asarray(eids).copy()
    shuffled_mc = np.asarray(mc).copy()
    shuffle_rng = np.random.default_rng(seed + 91_003)
    for phase_label in np.unique(labels[labels > 0]):
        atoms = np.flatnonzero(labels == phase_label)
        permutation = shuffle_rng.permutation(atoms.size)
        shuffled_eids[atoms] = shuffled_eids[atoms][permutation]
        shuffled_mc[atoms] = shuffled_mc[atoms][permutation]
    shuffled_meta = dict(metadata)
    shuffled_meta.update(
        ordering_pair_index=int(pair_index), ordering_pair_role="shuffled",
        ordering_noise_regime=regime, latent_ordered_atoms=int(np.count_nonzero(labels > 0)),
        precip_fraction=0.0, n_phase_types=0)
    ordered[-1].update(
        ordering_pair_index=int(pair_index), ordering_pair_role="ordered",
        ordering_noise_regime=regime, latent_ordered_atoms=int(np.count_nonzero(labels > 0)))
    shuffled = (
        np.asarray(coords).copy(), shuffled_eids,
        np.zeros_like(labels), shuffled_mc,
        np.full_like(instance, -1), np.full_like(sdf, 1e3),
        np.asarray(defect_sdf).copy(), np.asarray(defect).copy(),
        np.asarray(defect_vec).copy(), np.asarray(observability).copy(),
        np.asarray(segregation).copy(), shuffled_meta)
    return ordered, shuffled

if __name__ == "__main__":
    for name in SYSTEMS:
        c, e, lab, mc, inst, sdf, dsdf, defect, dvec, observ, segregation, meta = make_dataset(
            name, seed=1)
        pos = lab > 0
        contrast = ""
        if pos.any() and len(SYSTEMS[name].elements) >= 2:
            e0 = 0
            fin = (e[pos] == e0).mean(); fout = (e[~pos] == e0).mean() if (~pos).any() else 0
            contrast = f" elem0 in/out={100*fin:.0f}/{100*fout:.0f}%"
        print(f"{name:14} {SYSTEMS[name].lattice} N={len(lab):>7,} precip={100*pos.mean():4.1f}% "
              f"phases={meta['n_phase_types']}{contrast}")
