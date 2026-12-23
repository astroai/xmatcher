"""Astronomy helpers: coordinate-column detection, validation and sky extent.

These functions operate on column-name lists and numpy arrays so they are
independent of the surrounding dataframe container.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from . import _torchsky
from .exceptions import CrossMatchError, OptionError

logger = logging.getLogger(__name__)

# The RA and Dec columns of common catalogues, most usual first, in lower-case
# letters and digits only.
_COORDINATE_COLUMNS = (
    ("ra", "dec"),
    ("ra", "de"),
    ("raj2000", "dej2000"),  # VizieR
    ("raj2000", "decj2000"),
    ("raicrs", "deicrs"),
    ("raicrs", "decicrs"),
    ("radeg", "decdeg"),
    ("radeg", "dedeg"),  # CDS machine-readable tables
    ("rad", "decd"),  # SIMBAD (RA_d, DEC_d)
    ("alphaj2000", "deltaj2000"),  # SExtractor
    ("alphawinj2000", "deltawinj2000"),
    ("ramean", "decmean"),  # Pan-STARRS
    ("coordra", "coorddec"),  # Rubin
    ("rightascension", "declination"),
    ("alpha", "delta"),
)


def find_coord_columns(columns: Sequence[str]) -> tuple[str | None, str | None]:
    """The RA and Dec columns among ``columns`` by their usual names, or ``(None, None)``.

    Case and separators do not count (``RA (deg)`` is ``radeg``).  The
    ``c.ra``/``c.dec`` of an astropy sky-coordinate column are found when the
    table has one such column.
    """
    names: dict[str, str] = {}
    for name in columns:
        names.setdefault("".join(ch for ch in name.lower() if ch.isalnum()), name)
    found = [(names[ra], names[dec]) for ra, dec in _COORDINATE_COLUMNS if {ra, dec} <= set(names)]
    if not found:
        present = set(columns)
        found = [
            (name, f"{name[:-2]}dec")
            for name in columns
            if name.endswith(".ra") and f"{name[:-2]}dec" in present
        ]
        found = found if len(found) == 1 else []
    if not found:
        logger.debug("No RA/Dec columns recognised in %s", list(columns))
        return None, None
    logger.info("Coordinate columns: RA '%s', Dec '%s'", *found[0])
    return found[0]


def validate_coordinates(ra: np.ndarray, dec: np.ndarray) -> None:
    """Raise ``ValueError`` if RA/Dec arrays are non-finite or out of range."""
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    if not np.isfinite(ra).all() or not np.isfinite(dec).all():
        raise ValueError("RA/Dec contain non-finite values.")
    eps = 1e-9
    if ((ra < -eps) | (ra > 360 + eps)).any():
        raise ValueError("RA values outside [0, 360].")
    if ((dec < -90 - eps) | (dec > 90 + eps)).any():
        raise ValueError("Dec values outside [-90, 90].")


def require_finite_coordinates(ra, dec, *, label: str, rows: np.ndarray | None = None) -> None:
    """Raise :class:`CrossMatchError` when RA/Dec are non-finite or Dec is invalid.

    A single non-finite latitude makes ``cdshealpix`` (the ``zone``/``ray``
    engines, and the HATS mirror writer) panic inside its Rust core.  That
    ``pyo3_runtime.PanicException`` is a ``BaseException``, so it escapes every
    ``except Exception`` handler on the way up — including the ray-union retry
    loop.  Engines validate once here and report an actionable error instead.

    RA is only required to be finite (longitude is accepted any modulo-360
    value and wraps inside cdshealpix); Dec must lie in ``[-90, 90]``.
    ``rows`` are the row numbers to report, when not every row is given.
    """
    ra_arr = np.asarray(ra, dtype=float)
    dec_arr = np.asarray(dec, dtype=float)
    bad = ~(np.isfinite(ra_arr) & np.isfinite(dec_arr) & (dec_arr >= -90.0) & (dec_arr <= 90.0))
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        raise CrossMatchError(
            f"{label} has {int(bad.sum())} row(s) with non-finite or out-of-range "
            f"coordinates (first at row {first if rows is None else int(rows[first])}: "
            f"RA {ra_arr[first]}, Dec {dec_arr[first]}); clean the input coordinates "
            "before matching"
        )


def sky_extent(ra: np.ndarray, dec: np.ndarray) -> dict[str, float] | None:
    """Return the center and radius (degrees) of a cone covering all points.

    Uses a unit-vector mean so it is correct across the RA=0/360 boundary and
    near the poles.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    if ra.size == 0:
        return None
    validate_coordinates(ra, dec)

    ra_rad = np.radians(ra)
    dec_rad = np.radians(dec)
    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    z = np.sin(dec_rad)
    mean = np.array([x.mean(), y.mean(), z.mean()])
    norm = np.linalg.norm(mean)
    if norm < 1e-12:  # antipodal spread; fall back to whole sky
        return {
            "ra_center_deg": float(ra.mean()),
            "dec_center_deg": float(dec.mean()),
            "radius_deg": 180.0,
        }
    mean /= norm
    center_dec = np.degrees(np.arcsin(np.clip(mean[2], -1.0, 1.0)))
    center_ra = np.degrees(np.arctan2(mean[1], mean[0])) % 360.0

    # Max angular separation from the center (great-circle).
    cos_sep = np.sin(np.radians(center_dec)) * np.sin(dec_rad) + np.cos(
        np.radians(center_dec)
    ) * np.cos(dec_rad) * np.cos(ra_rad - np.radians(center_ra))
    radius_deg = float(np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))).max())
    return {
        "ra_center_deg": float(center_ra),
        "dec_center_deg": float(center_dec),
        "radius_deg": max(radius_deg, 1e-6),
    }


def propagate_proper_motion(
    ra: np.ndarray,
    dec: np.ndarray,
    pm_ra_cosdec: np.ndarray,
    pm_dec: np.ndarray,
    source_epoch: np.ndarray,
    target_epoch: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate ICRS coordinates to ``target_epoch`` (Julian year).

    Proper motions are in mas/yr (``pm_ra_cosdec`` already includes cos(Dec)).
    ``target_epoch`` is one epoch or one per row.  Returns ``(ra_deg, dec_deg)``.
    NaN proper motions are treated as zero: callers report such rows.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    pm_ra_cosdec = np.nan_to_num(np.asarray(pm_ra_cosdec, dtype=float))
    pm_dec = np.nan_to_num(np.asarray(pm_dec, dtype=float))
    source_epoch = np.asarray(source_epoch, dtype=float)
    source_epoch = np.where(np.isnan(source_epoch), target_epoch, source_epoch)

    moved_ra, moved_dec = _load_torchsky_propagate_proper_motion()(
        ra,
        dec,
        pm_ra_cosdec,
        pm_dec,
        source_epoch_jyear=source_epoch,
        target_epoch_jyear=target_epoch,
    )
    return _as_numpy(moved_ra), _as_numpy(moved_dec)


def _load_torchsky_propagate_proper_motion():
    """Return Torchsky's tensor-native PM primitive when the extra is installed."""
    return _torchsky.require("wcs", "epoch propagation").propagate_proper_motion


def propagate_proper_motion_with_jacobian(
    ra: np.ndarray,
    dec: np.ndarray,
    pm_ra_cosdec: np.ndarray,
    pm_dec: np.ndarray,
    source_epoch: np.ndarray,
    target_epoch: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return torchsky angular positions and local 2x4 Jacobians."""
    torchsky_propagate = _load_torchsky_propagate_proper_motion_with_jacobian()
    values = [
        np.asarray(value, dtype=float) for value in (ra, dec, pm_ra_cosdec, pm_dec, source_epoch)
    ]
    propagated, jacobian = torchsky_propagate(
        *values[:4],
        source_epoch_jyear=values[4],
        target_epoch_jyear=target_epoch,
    )
    return _as_numpy(propagated[0]), _as_numpy(propagated[1]), _as_numpy(jacobian)


def _load_torchsky_propagate_proper_motion_with_jacobian():
    """Return Torchsky's angular-motion Jacobian primitive when installed."""
    return _torchsky.require("wcs", "epoch propagation").propagate_proper_motion_with_jacobian


def propagate_space_motion(
    ra: np.ndarray,
    dec: np.ndarray,
    pm_ra_cosdec: np.ndarray,
    pm_dec: np.ndarray,
    parallax: np.ndarray,
    radial_velocity: np.ndarray,
    source_epoch: np.ndarray,
    target_epoch: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate complete finite ICRS states to a Julian-year epoch (or one per row).

    Parallax is in mas and radial velocity in km/s. Callers must route missing
    or non-positive-distance rows through :func:`propagate_proper_motion`.
    """
    values = [
        np.asarray(value, dtype=float)
        for value in (
            ra,
            dec,
            pm_ra_cosdec,
            pm_dec,
            parallax,
            radial_velocity,
            source_epoch,
        )
    ]
    result = _load_torchsky_propagate_space_motion()(
        *values[:6],
        source_epoch_jyear=values[6],
        target_epoch_jyear=target_epoch,
    )
    return _as_numpy(result[0]), _as_numpy(result[1])


def _load_torchsky_propagate_space_motion():
    """Return Torchsky's complete space-motion primitive when installed."""
    return _torchsky.require("wcs", "epoch propagation").propagate_space_motion


def propagate_space_motion_with_jacobian(
    ra: np.ndarray,
    dec: np.ndarray,
    pm_ra_cosdec: np.ndarray,
    pm_dec: np.ndarray,
    parallax: np.ndarray,
    radial_velocity: np.ndarray,
    source_epoch: np.ndarray,
    target_epoch: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return Torchsky-propagated positions and local 6D Jacobians.

    ``None`` means Torchsky is not installed. There is deliberately no Astropy
    finite-difference fallback on this survey-scale path.
    """
    torchsky_propagate = _load_torchsky_propagate_space_motion_with_jacobian()
    values = [
        np.asarray(value, dtype=float)
        for value in (
            ra,
            dec,
            pm_ra_cosdec,
            pm_dec,
            parallax,
            radial_velocity,
            source_epoch,
        )
    ]
    propagated, jacobian = torchsky_propagate(
        *values[:6],
        source_epoch_jyear=values[6],
        target_epoch_jyear=target_epoch,
    )
    return _as_numpy(propagated[0]), _as_numpy(propagated[1]), _as_numpy(jacobian)


def _load_torchsky_propagate_space_motion_with_jacobian():
    """Return Torchsky's local phase-space Jacobian primitive when installed."""
    return _torchsky.require("wcs", "epoch propagation").propagate_space_motion_with_jacobian


# --------------------------------------------------------------------------- #
# Epoch units and observer location
# --------------------------------------------------------------------------- #
EPOCH_UNITS: tuple[str, ...] = ("jyear", "jd", "mjd")
"""What an ``epoch_column`` may hold: Julian years (the default), Julian Dates
or Modified Julian Dates.  A catalogue-level ``epoch`` is always a Julian year."""

OBSERVERS: tuple[str, ...] = ("barycentric", "earth")
"""Where a catalogue's positions are referred to.  ``"barycentric"`` (the
default) is the astrometric-catalogue convention: parallax is solved for, not
in the positions.  ``"earth"`` means each row is the position seen from the
Earth at the row's epoch, as in a single-epoch ground-based survey such as
2MASS, so a nearby star is displaced by its annual parallax."""

_JD_J2000 = 2451545.0
_MJD_J2000 = 51544.5
_DAYS_PER_JULIAN_YEAR = 365.25


def validate_epoch_unit(unit: object) -> str:
    """Return the canonical spelling of an epoch unit, or raise :class:`OptionError`."""
    value = "jyear" if unit is None else str(unit).strip().lower()
    if value not in EPOCH_UNITS:
        raise OptionError(f"epoch_unit must be one of {', '.join(EPOCH_UNITS)}; got {unit!r}.")
    return value


def validate_observer(observer: object) -> str:
    """Return the canonical observer name, or raise :class:`OptionError`."""
    value = "barycentric" if observer is None else str(observer).strip().lower()
    if value not in OBSERVERS:
        raise OptionError(f"observer must be one of {', '.join(OBSERVERS)}; got {observer!r}.")
    return value


def epoch_to_jyear(values, unit: str) -> np.ndarray:
    """Convert epoch values held in *unit* (see :data:`EPOCH_UNITS`) to Julian years.

    Julian year ``J = 2000 + (JD - 2451545) / 365.25``; ``MJD = JD - 2400000.5``.
    """
    arr = np.asarray(values, dtype=float)
    unit = validate_epoch_unit(unit)
    if unit == "jd":
        return 2000.0 + (arr - _JD_J2000) / _DAYS_PER_JULIAN_YEAR
    if unit == "mjd":
        return 2000.0 + (arr - _MJD_J2000) / _DAYS_PER_JULIAN_YEAR
    return arr


# Julian-year epochs of astronomical catalogues lie far inside this range;
# a Julian Date (~2.45e6) or MJD (~5e4) read as Julian years lies far outside.
JYEAR_PLAUSIBLE_RANGE: tuple[float, float] = (1000.0, 3000.0)


def check_jyear_epochs(epochs, *, name: str, unit: str) -> None:
    """Raise :class:`CrossMatchError` when finite epochs are no plausible Julian years.

    *epochs* are already converted from *unit*.  Values such as 2451000 or
    51000 are a Julian Date or MJD column read as Julian years: the error
    names the ``epoch_unit`` to set instead of propagating by millennia.
    """
    values = np.asarray(epochs, dtype=float)
    finite = values[np.isfinite(values)]
    low, high = JYEAR_PLAUSIBLE_RANGE
    outside = finite[(finite < low) | (finite > high)]
    if outside.size:
        raise implausible_epochs_error(name, unit, outside.size, float(np.median(outside)))


def implausible_epochs_error(name: str, unit: str, count: int, median: float) -> CrossMatchError:
    """The error for *count* epochs outside :data:`JYEAR_PLAUSIBLE_RANGE` (median *median*)."""
    low, high = JYEAR_PLAUSIBLE_RANGE
    if 2_400_000.0 <= median <= 2_500_000.0:
        hint = ' They look like Julian Dates: set epoch_unit="jd".'
    elif 30_000.0 <= median <= 80_000.0:
        hint = ' They look like Modified Julian Dates: set epoch_unit="mjd".'
    else:
        hint = " If they are placeholders for unknown epochs (0, -999), make them null."
    return CrossMatchError(
        f"'{name}' has {count} epochs outside {low:g}-{high:g} as Julian years "
        f"(epoch_unit={unit!r}; median {median:.6g}).{hint}"
    )


def epoch_jyear_expr(expr, unit: str):
    """The polars counterpart of :func:`epoch_to_jyear` for a Float64 expression."""
    unit = validate_epoch_unit(unit)
    if unit == "jd":
        return 2000.0 + (expr - _JD_J2000) / _DAYS_PER_JULIAN_YEAR
    if unit == "mjd":
        return 2000.0 + (expr - _MJD_J2000) / _DAYS_PER_JULIAN_YEAR
    return expr


def earth_barycentric_position_au(epoch_jyear) -> np.ndarray:
    """The Earth's barycentric ICRS position in au at each Julian-year epoch.

    Uses the SOFA/ERFA ``epv00`` ephemeris (about 5 km accuracy); the TT/TDB
    and UTC difference of about a minute moves the Earth by ~2000 km, which is
    1e-5 of the parallax and below every catalogue's precision.
    """
    import erfa  # noqa: PLC0415 - astropy's ERFA binding

    epochs = np.asarray(epoch_jyear, dtype=float)
    days = (epochs - 2000.0) * _DAYS_PER_JULIAN_YEAR
    _, barycentric = erfa.epv00(_JD_J2000, days)
    return np.asarray(barycentric["p"], dtype=float)


def apply_annual_parallax(
    ra: np.ndarray,
    dec: np.ndarray,
    parallax_mas: np.ndarray,
    epoch_jyear: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Move barycentric directions to where they are seen from the Earth.

    A star at barycentric unit direction ``u`` and parallax ``p`` (radians) is
    seen from the Earth at barycentric position ``E`` (au) along
    ``u - p E``.  Rows with a missing or non-positive parallax are returned
    unchanged.  Aberration and light deflection are left out: a survey's
    astrometric calibration against a reference catalogue removes them.
    """
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    parallax = np.asarray(parallax_mas, dtype=float)
    shift = np.isfinite(parallax) & (parallax > 0.0)
    out_ra = ra.copy()
    out_dec = dec.copy()
    if not np.any(shift):
        return out_ra, out_dec
    ra_rad = np.radians(ra[shift])
    dec_rad = np.radians(dec[shift])
    direction = np.stack(
        (
            np.cos(dec_rad) * np.cos(ra_rad),
            np.cos(dec_rad) * np.sin(ra_rad),
            np.sin(dec_rad),
        ),
        axis=-1,
    )
    epochs = np.broadcast_to(np.asarray(epoch_jyear, dtype=float), ra.shape)[shift]
    earth = earth_barycentric_position_au(epochs)
    parallax_rad = np.radians(parallax[shift] / 3_600_000.0)
    seen = direction - parallax_rad[:, None] * earth
    out_ra[shift] = np.degrees(np.arctan2(seen[:, 1], seen[:, 0])) % 360.0
    out_dec[shift] = np.degrees(np.arctan2(seen[:, 2], np.hypot(seen[:, 0], seen[:, 1])))
    return out_ra, out_dec


def _as_numpy(value) -> np.ndarray:
    """Materialise a Torch tensor (or compatible array) as a NumPy float array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=float)


def coord_arrays(frame, ra_col: str, dec_col: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract RA/Dec numpy arrays from a polars frame (lazy or eager)."""
    import polars as pl

    sel = frame.select([ra_col, dec_col])
    df = sel.collect() if isinstance(sel, pl.LazyFrame) else sel
    return df[ra_col].to_numpy(), df[dec_col].to_numpy()
