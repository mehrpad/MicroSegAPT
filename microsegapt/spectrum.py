"""Range-file-free input front end ('peellocal') of the published model.

No range file and no element identities are read. For every specimen the mass-to-charge
histogram is segmented into label-free peak regions and compared with the natural isotope
fingerprints of all tabulated elements at charge 1+ to 3+:

  global step  hierarchical cosine similarity (matching pursuit): the isotope pattern that
               best matches the remaining spectrum is taken, its share is removed (limited by
               its weakest major isotope) and the comparison is repeated on the remainder.
  pattern check  every chosen pattern that holds a large share of the ions is compared with
               each rival pattern on its strongest peak in a joint fit of the whole spectrum
               (weighted non-negative least squares). The pursuit alone does not penalize a
               pattern whose minor isotopes fall on peaks that another element already
               explains; the joint fit does. A rival replaces the chosen pattern only when
               its element already holds another charge state in the spectrum.
  local step   overlapped peaks are unmixed per neighbourhood (27 adaptive voxels, about
               TARGET ions) with the same isotope patterns (Poisson EM), so an ion of a
               shared peak gets the local probability of each candidate.

Each ion then receives the expected descriptor of the elements that explain its peak, so the
12 input channels keep their meaning:
  channels 0-9   posterior-weighted element descriptors x explained fraction
  channel 10     explained fraction of the spectrum at this m/c (soft "ranged" flag)
  channel 11     log(1 + m/c) / 6

All rules are generic isotope physics; nothing depends on alloy, element or specimen.

A prepared record keeps its per-ion result in data['mc'] as  code + m/c / 4096  (float64),
code = ((peak + 1) * Q + posterior level) * M, and its codebook in data['names'].table.
Events without an identified mass peak (detector background, unexplained peaks) carry no
chemistry: inference removes them and copies the prediction of the nearest kept ion.

A checkpoint selects this front end with model_config['input_frontend'] = 'peellocal'.
"""
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import nnls
from scipy.signal import find_peaks, peak_prominences
from scipy.spatial import cKDTree

from microsegapt.chemistry import descriptor_row, normalize_symbol
from microsegapt.isotopes import CHARGE_STATES, ISOTOPES

FRONTEND = 'peellocal'
STEP, MAXIMUM = 0.01, 220.0     # histogram bin and upper limit, Da
CHARGES = (1, 2, 3)
Q, M, SCALE = 32, 16, 4096.0    # posterior levels, reserved code factor, m/c scale of the encoding
TARGET = 300                    # ions per 27-voxel neighbourhood
MIXED = 0.02                    # a peak is shared when its second candidate holds at least this share
CHECKED = 0.02                  # the pattern check tests patterns that hold at least this share of the ions
GAIN = 0.01                     # ... and needs this drop of the joint-fit error per ion of the tested pattern
FLOOR = 1e-3                    # peaks below this share weigh less than their Poisson weight in the joint fit
_cache = {}


class SpectrumNames(list):
    """Element-name list that also carries the specimen codebook (code -> 11 channels)."""
    table = None
    fit = None
    info = None


def components():
    """Isotope sticks (m/q, abundance) of every tabulated element at charge 1+ to 3+."""
    if 'components' not in _cache:
        sticks, rows, labels = [], [], []
        for element, (masses, abundance) in ISOTOPES.items():
            for q in CHARGES:
                position = np.asarray(masses) / q
                if position.max() < MAXIMUM - 1:
                    sticks.append((position, np.asarray(abundance)))
                    rows.append(descriptor_row(element))
                    labels.append((element, q))
        _cache['components'] = (sticks, np.array(rows, np.float32), labels)
    return _cache['components']


def tolerance(position):
    return 0.05 + 0.003 * position


def find_regions(hist):
    """Label-free peak regions of the specimen spectrum: (first bin, last bin, position, area)."""
    smooth = gaussian_filter1d(hist, 2.0, mode='constant')
    peaks, _ = find_peaks(smooth, height=1.5, prominence=1.0)
    peaks = peaks[smooth[peaks] * 0.3 <= peak_prominences(smooth, peaks)[0]]
    regions = []
    for i, p in enumerate(peaks):
        position = (p + 0.5) * STEP
        low = max(0, p - int((0.15 + 0.02 * position) / STEP))
        high = min(len(hist) - 1, p + int((0.3 + 0.05 * position) / STEP))
        if i > 0:
            low = max(low, peaks[i - 1] + int(np.argmin(smooth[peaks[i - 1]:p + 1])))
        if i + 1 < len(peaks):
            high = min(high, p + int(np.argmin(smooth[p:peaks[i + 1] + 1])) - 1)
        floor = max(0.01 * smooth[p], 0.3)
        left = p
        while left > low and smooth[left - 1] >= floor:
            left -= 1
        right = p
        while right < high and smooth[right + 1] >= floor:
            right += 1
        regions.append((left, right, position, float(hist[left:right + 1].sum())))
    return regions


def peel(match, area, sticks, kernels, bonus):
    """Hierarchical cosine similarity (matching pursuit on isotope patterns)."""
    residual = area.astype(np.float64).copy()
    amp = np.zeros(len(sticks))
    for _ in range(80):
        scores = np.zeros(len(sticks))
        amounts = np.zeros(len(sticks))
        for c, (_, abundance) in enumerate(sticks):
            observed = kernels[c] @ residual
            top = float(observed @ abundance)
            if top <= 0:
                continue
            cosine = top / (np.linalg.norm(observed) * np.linalg.norm(abundance))
            major = abundance >= 0.1 * abundance.max()
            amounts[c] = min(top / float(abundance @ abundance), 1.15 * float((observed[major] / abundance[major]).min()))
            scores[c] = cosine ** 4 * amounts[c] * match[:, c].sum() * bonus[c]
        best = int(scores.argmax())
        if scores[best] <= 0 or amounts[best] * match[:, best].sum() < 2e-5:
            break
        amp[best] += amounts[best]
        residual = np.maximum(residual - amounts[best] * match[:, best], 0)
    return amp


def pursuit(match, area, sticks, kernels, labels, mismatch):
    """Two passes. The second pass prefers, among candidates that explain a peak equally well,
    the one with the closer peak positions and with another charge state of the same element
    present in the spectrum (generic tie-breakers; no element list)."""
    amp = peel(match, area, sticks, kernels, 1 - 0.1 * mismatch)
    explained = amp * match.sum(0)
    element = {}
    for c, (e, _) in enumerate(labels):
        element[e] = element.get(e, 0.0) + explained[c]
    unsupported = np.array([element[e] - explained[c] < 1e-4 for c, (e, _) in enumerate(labels)], float)
    return peel(match, area, sticks, kernels, (1 - 0.1 * mismatch) * (1 - 0.005 * unsupported))


def joint_error(match, area, columns):
    """Weighted least-squares error of the spectrum fitted jointly with the given patterns."""
    weight = 1.0 / np.sqrt(area + FLOOR)
    amplitude, _ = nnls(match[:, columns] * weight[:, None], area * weight, maxiter=20 * len(columns) + 200)
    residual = (area - match[:, columns] @ amplitude) * weight
    return float(residual @ residual)


def fit_amplitudes(match, area, sticks, kernels, labels, mismatch, position):
    """Matching pursuit followed by the pattern check. A chosen pattern is excluded, and the pursuit
    repeated without it, when a rival on its strongest peak fits the complete spectrum better by more
    than GAIN per ion. The rival must lie about as close to the peak (a difference of offsets, so a
    calibration shift cancels) and its element must hold another charge state in the spectrum.
    Returns the amplitudes and the list of replaced patterns."""
    amp = pursuit(match, area, sticks, kernels, labels, mismatch)
    excluded = np.zeros(len(sticks), bool)
    replaced = []
    for _ in range(3):
        active = np.flatnonzero(amp > 0)
        if not len(active):
            break
        parts = match[:, active] * amp[active][None, :]
        base = joint_error(match, area, active)
        changed = False
        for slot in np.argsort(-parts.sum(0)):
            c = active[slot]
            held = float(parts[:, slot].sum())
            if held < CHECKED:
                break
            peak = int(parts[:, slot].argmax())
            offset = np.abs(sticks[c][0] - position[peak]).min()
            present = {labels[a][0] for a in active if a != c}
            best, best_error = None, base
            for rival in np.flatnonzero((match[peak] >= 0.1 * match[peak, c]) & ~excluded):
                if rival == c or rival in active or labels[rival][0] not in present:
                    continue
                if np.abs(sticks[rival][0] - position[peak]).min() > offset + 0.25 * tolerance(position[peak]):
                    continue
                columns = active.copy()
                columns[slot] = rival
                error = joint_error(match, area, columns)
                if error < best_error:
                    best, best_error = rival, error
            if best is not None and base - best_error > GAIN * held:
                replaced.append({'excluded': f'{labels[c][0]}{labels[c][1]}+', 'rival': f'{labels[best][0]}{labels[best][1]}+',
                                 'ions': round(held, 5), 'gain': round(base - best_error, 6)})
                excluded[c] = True
                changed = True
        if not changed:
            break
        masked = match.copy()
        masked[:, excluded] = 0.0
        amp = pursuit(masked, area, sticks, kernels, labels, mismatch)
    return amp, replaced


def global_fit(mc):
    sticks, rows, labels = components()
    bins = int(MAXIMUM / STEP)
    idx = (np.clip(np.asarray(mc, np.float64), 0, None) / STEP).astype(np.int64)
    hist = np.bincount(idx[idx < bins], minlength=bins).astype(np.float64)
    regions = find_regions(hist)
    region_of_bin = np.full(bins + 1, -1, np.int64)
    out = {'regions': regions, 'region_of_bin': region_of_bin, 'bin': np.minimum(idx, bins), 'rows': rows, 'labels': labels}
    if not regions:
        return out
    position = np.array([r[2] for r in regions])
    area = np.array([r[3] for r in regions]) / max(len(idx), 1)
    match = np.zeros((len(regions), len(sticks)))
    mismatch = np.ones(len(sticks))
    kernels = []
    for c, (centre, abundance) in enumerate(sticks):
        distance = (position[None, :] - centre[:, None]) / tolerance(centre)[:, None]
        kernel = np.exp(-0.5 * (np.maximum(np.abs(distance) - 1, 0) / 0.3) ** 2) * (np.abs(distance) < 1.75)
        match[:, c] = abundance @ kernel
        found = kernel.max(1) > 0
        if found.any():        # abundance-weighted distance between the pattern and the peaks it matches
            mismatch[c] = min(float(abundance[found] @ np.abs(distance).min(1)[found]) / float(abundance[found].sum()), 1.0)
        kernels.append(kernel)
    amp, replaced = fit_amplitudes(match, area, sticks, kernels, labels, mismatch, position)
    parts = match * amp[None, :]
    fit = parts.sum(1)
    order = np.argsort(-parts, axis=1)[:, :2]
    first, second = order[:, 0], order[:, 1]
    pa, pb = parts[np.arange(len(regions)), first], parts[np.arange(len(regions)), second]
    for r, (left, right, _, _) in enumerate(regions):
        region_of_bin[left:right + 1] = r
    out.update(match=match, amp=amp, replaced=replaced, area=area, parts=parts, fit=fit, first=first, second=second,
               share=np.where(pa + pb > 0, pa / np.maximum(pa + pb, 1e-30), 1.0),
               explained=np.clip(fit / np.maximum(area, 1e-30), 0, 1),
               mixed=np.flatnonzero((pb >= MIXED * np.maximum(fit, 1e-30)) & (fit > 0)))
    return out


def voxels(coords, target=TARGET):
    """Adaptive voxel grid (about target ions per 3x3x3 block) and its 27-neighbour lookup."""
    c = np.asarray(coords, np.float64)
    c = c - c.min(0)
    edge = 2.0
    for _ in range(4):
        cell = np.floor(c / edge).astype(np.int64) + 1
        key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
        unique, inverse = np.unique(key, return_inverse=True)
        wanted = float(np.clip(edge * (target / 27 / (len(c) / len(unique))) ** (1 / 3), 0.3, 12.0))
        if abs(wanted - edge) < 0.08 * edge:
            break
        edge = wanted
    neighbours = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                shifted = unique + (dx << 42) + (dy << 21) + dz
                where = np.minimum(np.searchsorted(unique, shifted), len(unique) - 1)
                hit = unique[where] == shifted
                neighbours.append((np.flatnonzero(hit), where[hit]))
    return inverse.reshape(-1), len(unique), neighbours, edge


def smooth(values, neighbours):
    out = np.zeros_like(values)
    for target, source in neighbours:
        out[target] += values[source]
    return out


def local_share(fit, region, voxel, count, neighbours):
    """Local probability of the first candidate for every shared peak: V x len(mixed)."""
    mixed, match, amp, parts = fit['mixed'], fit['match'], fit['amp'], fit['parts']
    relevant = np.unique(np.r_[fit['first'][mixed], fit['second'][mixed]])
    regions = np.flatnonzero((parts[:, relevant] >= 0.01 * np.maximum(fit['fit'], 1e-30)[:, None]).any(1) & (fit['fit'] > 0))
    regions = np.union1d(regions, mixed)
    slot = np.full(len(fit['regions']) + 1, -1, np.int64)
    slot[regions] = np.arange(len(regions))
    column = slot[region]
    inside = column >= 0
    histogram = np.bincount(voxel[inside] * len(regions) + column[inside],
                            minlength=count * len(regions)).astype(np.float32).reshape(count, len(regions))
    histogram = smooth(histogram, neighbours)
    total = smooth(np.bincount(voxel, minlength=count).astype(np.float32), neighbours)
    design = match[np.ix_(regions, relevant)].astype(np.float32)
    background_area = np.maximum(fit['area'][regions] - parts[np.ix_(regions, relevant)].sum(1), 0).astype(np.float32)
    weight = np.maximum(design.sum(0), 1e-12)
    a_slot = np.searchsorted(relevant, fit['first'][mixed])
    b_slot = np.searchsorted(relevant, fit['second'][mixed])
    rows = slot[mixed]
    out = np.empty((count, len(mixed)), np.float32)
    start = amp[relevant].astype(np.float32)
    for begin in range(0, count, 65536):
        h = histogram[begin:begin + 65536]
        n = total[begin:begin + 65536, None]
        a = n * start[None, :]
        fixed = n * background_area[None, :] + 1e-6
        for _ in range(40):
            a *= ((h / (a @ design.T + fixed)) @ design) / weight
        pa = a[:, a_slot] * design[rows, a_slot][None, :]
        pb = a[:, b_slot] * design[rows, b_slot][None, :]
        out[begin:begin + 65536] = np.where(pa + pb > 0, pa / np.maximum(pa + pb, 1e-30), fit['share'][mixed][None, :])
    return out


def analyse(mc, coords):
    """Per-ion code array (float64, see module docstring) and the codebook of 11-channel tokens."""
    mc = np.asarray(mc, np.float64)
    fit = global_fit(mc)
    count_regions = len(fit['regions'])
    book = np.zeros(((count_regions + 1) * Q, 11), np.float32)
    region = fit['region_of_bin'][fit['bin']]
    level = np.zeros(len(mc), np.int64)
    info = {'regions': count_regions, 'mixed': 0, 'edge_nm': None}
    if count_regions:
        rows = fit['rows']
        q = np.arange(Q, dtype=np.float32)[None, :, None] / (Q - 1)
        blend = q * rows[fit['first']][:, None, :] + (1 - q) * rows[fit['second']][:, None, :]
        book.reshape(count_regions + 1, Q, 11)[1:, :, :10] = blend * fit['explained'][:, None, None]
        book.reshape(count_regions + 1, Q, 11)[1:, :, 10] = fit['explained'][:, None]
        share = np.r_[fit['share'], 0.0][region]
        info['mixed'] = int(len(fit['mixed']))
        info['replaced'] = fit['replaced']
        voxel, count, neighbours, edge = voxels(coords)
        info['edge_nm'] = edge
        if len(fit['mixed']):
            local = local_share(fit, region, voxel, count, neighbours)
            column = np.full(count_regions + 1, -1, np.int64)
            column[fit['mixed']] = np.arange(len(fit['mixed']))
            chosen = column[region]
            shared = chosen >= 0
            share[shared] = local[voxel[shared], chosen[shared]]
        level = np.rint(np.clip(share, 0, 1) * (Q - 1)).astype(np.int64)
    fit['ion_region'], fit['ion_level'] = region, level
    code = ((region + 1) * Q + level) * M
    return code + np.clip(mc, 0, SCALE - 0.01) / SCALE, book, fit, info


def attach(data, encoded, book, fit=None, info=None):
    """Record whose m/c carries the per-ion codes and whose name list carries the codebook."""
    names = SpectrumNames(data.get('names', ()))
    names.table, names.fit, names.info = book, fit, info
    return dict(data, names=names, mc=encoded)


def prepare(data):
    """Identify the ions of one specimen from data['mc'] and data['coords'] alone."""
    return attach(data, *analyse(data['mc'], data['coords']))


def is_prepared(data):
    return getattr(data.get('names'), 'table', None) is not None


def background(data):
    """Events without an identified mass peak (detector background, unexplained peaks)."""
    code = np.floor(np.asarray(data['mc'])).astype(np.int64) // M
    return data['names'].table[code, 10] < 0.5


def with_given_identities(data):
    """Mixed-input training: this prepared record is fed with its supplied element identities."""
    return dict(data, range_free_given_identities=True)


def tokens(data, rows=slice(None)):
    """12 input channels of the selected ions of a prepared record."""
    names = data['names']
    if getattr(names, 'table', None) is None:
        raise ValueError('Range-free checkpoint needs a prepared record: call range_free.prepare(data)')
    encoded = np.asarray(data['mc'][rows], np.float64)
    code = np.floor(encoded).astype(np.int64)
    if data.get('range_free_given_identities'):
        from microsegapt.model import raw_tokens
        return raw_tokens(data['element_ids'][rows], list(names), (encoded - code) * SCALE)
    out = np.zeros((len(code), 12), np.float32)
    out[:, :11] = names.table[code // M]
    out[:, 11] = np.log1p((encoded - code) * SCALE) / 6
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite input')
    return out


def summary(data):
    """Specimen mean of the input channels (global token)."""
    total = 0
    for start in range(0, len(data['coords']), 262144):
        total = total + tokens(data, slice(start, start + 262144)).sum(0, dtype=np.float64)
    return (total / len(data['coords'])).astype(np.float32)


def subset(data, keep):
    n = len(data['coords'])
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in data.items()}


def inference_record(data):
    """(record the network sees, mask of kept ions or None when nothing is removed).

    Supplied element identities are not used: an unprepared record is identified from its
    mass spectrum, and background events are removed for every specimen alike."""
    if not is_prepared(data):
        data = prepare({k: v for k, v in data.items() if k not in ('element_ids', 'names')})
    keep = ~background(data)
    return (data, None) if keep.all() else (subset(data, keep), keep)


def fill_background(values, coords, keep, workers=8):
    """Per-ion values of the complete specimen: a removed event takes its nearest kept ion's value."""
    coords = np.asarray(coords)
    out = np.empty(len(keep), np.float32)
    out[keep] = values
    out[~keep] = values[cKDTree(coords[keep]).query(coords[~keep], workers=workers)[1]]
    return out


def sample_mc(elements, rng, sigma, tail_frac, tail_len):
    """Isotope and charge state of every ion drawn from its element, then the peak shape."""
    values = np.empty(len(elements), dtype=np.float64)
    for element in np.unique(elements):
        indices = np.flatnonzero(elements == element)
        isotope_masses, abundance = (np.array(x) for x in ISOTOPES[str(element)])
        masses = isotope_masses[rng.choice(len(abundance), size=len(indices), p=abundance)]
        charges, probabilities = (np.array(x) for x in CHARGE_STATES[str(element)])
        draws = rng.random(len(indices))
        chosen_q = charges[np.minimum((draws[:, None] > probabilities.cumsum(axis=-1)).sum(axis=1), len(charges) - 1)]
        base = masses / chosen_q + rng.normal(0., sigma, len(indices))
        take = rng.random(len(indices)) < tail_frac
        base[take] += rng.exponential(tail_len, int(take.sum()))
        values[indices] = base
    return values


def resample(data, key):
    """Realistic m/c for specimens whose stored m/c is a nominal placeholder (AtomNet,
    HiPerClust, simulations): isotope and charge state are drawn from the true species with
    the spectrum model of the synthetic bank (natural abundances, Tegg charge states at
    35 V/nm, 0.03 Da resolution, 10% thermal tails). Ions without a tabulated element keep
    their m/c. Used to build training/benchmark input only; inference never needs it."""
    symbols = np.array([normalize_symbol(n) if normalize_symbol(n) in CHARGE_STATES else '' for n in data['names']], dtype=object)
    ids = np.asarray(data['element_ids'])
    valid = symbols[ids] != ''
    mc = np.array(data['mc'], dtype=np.float64)
    if valid.any():
        rng = np.random.default_rng(zlib.crc32(str(key).encode()))
        mc[valid] = sample_mc(symbols[ids[valid]].astype(str), rng, sigma=0.03, tail_frac=0.1, tail_len=0.15)
    return dict(data, mc=mc.astype(np.float32))


class TrainingInput:
    """Trainer-side record loading and the per-crop choice of mixed-input training.

    Every record is identified once (nominal AtomNet/HiPerClust m/c is resampled first).
    A training crop is fed with the supplied identities with probability true_fraction;
    validation and test always use the automatic identification."""

    def __init__(self, load_record, seed, true_fraction=0.0, resample_synthetic=False):
        if not 0 <= true_fraction <= 1:
            raise ValueError('true_fraction must lie in [0, 1]')
        self.load, self.true_fraction = load_record, float(true_fraction)
        # The degraded views of the synthetic bank store spectra with peaks about 0.4-0.5 Da wide, far
        # broader than a measured spectrum, on which the identification fails (20-50% agreement with the
        # true species against 96-99% on measured spectra). With resample_synthetic every synthetic
        # record gets the instrument-resolution spectrum that simulations and native benchmarks get.
        self.resampled = ('atomnet', 'hiperclust') + (('synthetic',) if resample_synthetic else ())
        self.chooser = np.random.default_rng(991 + int(seed))
        self.cache = {}
        self.audit = {'records': 0, 'mixed_peaks': 0}

    def load_record(self, row):
        data = self.load(row)
        key = Path(row['directory']).name
        if key not in self.cache:
            mc = resample(data, key)['mc'] if row.get('native_domain') in self.resampled else data['mc']
            encoded, book, _, info = analyse(mc, data['coords'])
            self.cache[key] = (encoded, book)
            self.audit['records'] += 1
            self.audit['mixed_peaks'] += info['mixed']
        return attach(data, *self.cache[key])

    def training_record(self, data):
        """Called once per training crop."""
        given = bool(self.true_fraction > 0 and self.chooser.random() < self.true_fraction)
        name = 'true_crops' if given else 'auto_crops'
        self.audit[name] = self.audit.get(name, 0) + 1
        return with_given_identities(data) if given else data

    def description(self):
        return {'input_frontend': FRONTEND, 'step_da': STEP, 'levels': Q, 'target_ions': TARGET, 'mixed_share': MIXED,
                'pattern_check': {'share': CHECKED, 'gain': GAIN},
                'true_input_fraction': self.true_fraction, 'resampled_domains': list(self.resampled), 'audit': self.audit}
