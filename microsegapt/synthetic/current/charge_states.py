"""Atomic charge ratios from Tegg, Stephenson & Cairney (2024), Eq. 14.

Source: Microscopy and Microanalysis 30(3), 466--475,
https://doi.org/10.1093/mam/ozae047. Coefficients are the published Table 1
values in the sibling ``FCSR_parameters.csv`` (including C as graphite).
No experimental calibration is silently applied: ``field_scale=1`` uses the
paper's field axis. This atomic post-ionization model does not predict
molecular charge states or isotope abundances.
"""

from __future__ import annotations

import csv
from functools import lru_cache
import math
from pathlib import Path
from typing import Mapping

CSR_MIN = 1e-4
CSR_MAX = 1e4
_OFFSET = 0.256
_EXPONENT = 0.3
FCSRParameters = Mapping[str, Mapping[int, tuple[float, float]]]


def load_fcsr_parameters(path: str | Path | None = None) -> dict[str, dict[int, tuple[float, float]]]:
    """Read published per-element adjacent-charge coefficients from a CSV.

    The default is a sibling ``FCSR_parameters.csv`` so this module has no
    dependency on a simulator package or on a machine-specific source path.
    ``C (graphite)`` in the source table is keyed as ``C``.
    """
    source = Path(path) if path is not None else Path(__file__).with_name("FCSR_parameters.csv")
    result: dict[str, dict[int, tuple[float, float]]] = {}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            element = row["Element name"].split()[0]
            lower_charge = int(row["CSR (lower n)"])
            a, b = float(row["a"]), float(row["b"])
            if lower_charge < 1 or not all(math.isfinite(x) and x > 0 for x in (a, b)):
                raise ValueError(f"Invalid charge-ratio coefficients for {element}")
            entries = result.setdefault(element, {})
            if lower_charge in entries:
                raise ValueError(f"Duplicate charge-ratio coefficients for {element} {lower_charge}")
            entries[lower_charge] = (a, b)
    return result


@lru_cache(maxsize=1)
def _default_parameters() -> FCSRParameters:
    return load_fcsr_parameters()


def _positive_float(value: float, name: str) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _coefficients(element: str, lower_charge: int, parameters: FCSRParameters | None) -> tuple[float, float]:
    if isinstance(lower_charge, bool) or not isinstance(lower_charge, int) or lower_charge < 1:
        raise ValueError("lower_charge must be a positive integer")
    table = _default_parameters() if parameters is None else parameters
    try:
        a, b = table[element][lower_charge]
    except KeyError as exc:
        raise ValueError(
            f"No published Tegg coefficients for {element} {lower_charge + 1}+/{lower_charge}+; "
            "use an explicitly configured fixed charge distribution instead"
        ) from exc
    return _positive_float(a, "coefficient a"), _positive_float(b, "coefficient b")


def _bounds_mode(bounds: str) -> None:
    if bounds not in {"clip", "raise"}:
        raise ValueError("bounds must be 'clip' or 'raise'")


def _field_for_ratio(csr: float, a: float, b: float) -> float:
    return a * (1.0 - b / (csr ** _EXPONENT + b + _OFFSET))


def fitted_field_interval(
    element: str,
    lower_charge: int = 1,
    *,
    parameters: FCSRParameters | None = None,
) -> tuple[float, float]:
    """Return [F(CSR=1e-4), F(CSR=1e4)] [V/nm] for a transition.

    This lets output metadata identify whether each ratio required clipping.
    This algebraic interval can exceed the paper's 0.01--100 V/nm calculation
    grid and its reported approximation scope up to 70 V/nm. It is not an
    independent experimental-validity interval.
    A multi-charge distribution can mix fitted and clipped ratios at the same
    field, so validity must be reported per transition, not once per element.
    """
    a, b = _coefficients(element, lower_charge, parameters)
    return _field_for_ratio(CSR_MIN, a, b), _field_for_ratio(CSR_MAX, a, b)


def field_from_csr(
    element: str,
    csr: float,
    lower_charge: int = 1,
    *,
    parameters: FCSRParameters | None = None,
    bounds: str = "clip",
) -> float:
    """Return field [V/nm] for CSR = P(q+1)/P(q), using Eq. 14.

    The published fitted CSR interval is [1e-4, 1e4]. ``bounds='clip'``
    clamps nonnegative finite ratios to these endpoints; ``bounds='raise'``
    rejects values outside the interval. A zero ratio is allowed only with
    clipping. Neither option extrapolates Eq. 14 past its fitted CSR domain.
    """
    _bounds_mode(bounds)
    a, b = _coefficients(element, lower_charge, parameters)
    try:
        ratio = float(csr)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("csr must be finite and nonnegative") from exc
    if not math.isfinite(ratio) or ratio < 0:
        raise ValueError("csr must be finite and nonnegative")
    if bounds == "raise" and not CSR_MIN <= ratio <= CSR_MAX:
        raise ValueError("csr is outside the published fitted range [1e-4, 1e4]")
    return _field_for_ratio(min(max(ratio, CSR_MIN), CSR_MAX), a, b)


def csr_from_field(
    element: str,
    field_v_nm: float,
    lower_charge: int = 1,
    *,
    parameters: FCSRParameters | None = None,
    bounds: str = "clip",
) -> float:
    """Invert Eq. 14 to return P(q+1)/P(q) at field [V/nm].

    Each adjacent transition has its own fitted field interval,
    [F(1e-4), F(1e4)]. ``bounds='clip'`` returns 1e-4 or 1e4 outside it;
    ``bounds='raise'`` rejects such fields. Clipping is an explicit bounded
    extension for synthetic sampling; the paper does not validate this
    extension at arbitrary low/high fields. Strict mode checks the CSR-mapped
    interval only; it does not certify the paper's separately reported field
    scope or experimental accuracy. Invalid fields always raise.
    """
    _bounds_mode(bounds)
    field = _positive_float(field_v_nm, "field_v_nm")
    a, b = _coefficients(element, lower_charge, parameters)
    low, high = _field_for_ratio(CSR_MIN, a, b), _field_for_ratio(CSR_MAX, a, b)
    if bounds == "raise" and not low <= field <= high:
        raise ValueError(
            f"field_v_nm is outside the fitted {element} {lower_charge + 1}+/{lower_charge}+ "
            f"interval [{low:.8g}, {high:.8g}] V/nm"
        )
    if field <= low:
        return CSR_MIN
    if field >= high:
        return CSR_MAX
    ratio_power = b / (1.0 - field / a) - b - _OFFSET
    return min(max(ratio_power ** (1.0 / _EXPONENT), CSR_MIN), CSR_MAX)


def atomic_charge_probabilities(
    element: str,
    field_v_nm: float,
    atomic_number: int,
    *,
    parameters: FCSRParameters | None = None,
    field_scale: float = 1.0,
) -> dict[int, float]:
    """Normalized atomic-charge probabilities at a supplied local field.

    Ratios are chained as P(q+1)=CSR(q)*P(q), then normalized. The lowest
    tabulated charge anchors this distribution: an injected table beginning
    at q=2 models only 2+ and higher, without inventing an unparametrized 1+.
    Interior missing transitions raise rather than bridging a charge gap.
    Transitions above atomic number Z are excluded; an atomic H ion is always
    H+ (H2+ requires a molecular species). Unsupported elements raise rather
    than falling back to guessed charge fractions.

    Ratios are clipped to the fitted [1e-4, 1e4] interval as documented in
    :func:`csr_from_field`. ``field_scale`` is an explicit positive calibration
    factor applied only to the supplied field; its default is 1.0.
    """
    field = _positive_float(field_v_nm, "field_v_nm")
    scale = _positive_float(field_scale, "field_scale")
    effective_field = _positive_float(field * scale, "field_v_nm * field_scale")
    if isinstance(atomic_number, bool) or not isinstance(atomic_number, int) or atomic_number < 1:
        raise ValueError("atomic_number must be a positive integer")
    if element == "H":
        if atomic_number != 1:
            raise ValueError("Atomic H must have atomic_number=1")
        return {1: 1.0}
    table = _default_parameters() if parameters is None else parameters
    transitions = table.get(element)
    if not transitions:
        raise ValueError(
            f"No published Tegg coefficients for {element}; "
            "use an explicitly configured fixed charge distribution instead"
        )
    # Validate keys before sorting so malformed user parameters fail clearly.
    for charge in transitions:
        _coefficients(element, charge, table)
    supported = sorted(charge for charge in transitions if charge < atomic_number)
    if not supported:
        raise ValueError(f"No Tegg transition below atomic_number={atomic_number} for {element}")
    first, last = supported[0], supported[-1]
    if supported != list(range(first, last + 1)):
        raise ValueError(f"Missing adjacent charge transition in Tegg coefficients for {element}")
    weights = {first: 1.0}
    for charge in supported:
        weights[charge + 1] = weights[charge] * csr_from_field(
            element, effective_field, charge, parameters=table
        )
    total = math.fsum(weights.values())
    return {charge: value / total for charge, value in weights.items()}
