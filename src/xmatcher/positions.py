"""Sky positions and their uncertainties, shared by the pairwise engines
(:mod:`xmatcher.matchers`), their scorers (:mod:`xmatcher.scoring`) and the
N-way association (:mod:`xmatcher.nway`).

* Unit vectors, chords and great-circle arcs, and the exact cone search over
  a catalogue (torchsky's declination-zone index, ``_SkySearch``).
* Each row's positional uncertainty: a circular sigma or a full local
  covariance, from declared errors, a transported astrometric covariance or
  the proper-motion drift prior.
* The first pair of each primary in a sorted candidate list.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import polars as pl

from . import _torchsky
from .alignment import (
    _EPOCH_SIGMA,
    _PM_DRIFT_COLUMN,
    _PROPAGATED_COV_EE,
    _PROPAGATED_COV_EN,
    _PROPAGATED_COV_NN,
    _astrometric_covariance_mas,
)
from .exceptions import CrossMatchError, InputError
from .sources import CatalogueSource, position_error_to_arcsec_factor

logger = logging.getLogger(__name__)

# The largest angular radius on the sphere (180 degrees).
_MAX_RADIUS_ARCSEC = 648_000.0
# The least radius to search with: a pair without positional errors has a limit of
# 0, and torchsky puts coincident sources up to about 1e-11 arcsec apart.
_MIN_RADIUS_ARCSEC = 1e-9


def _first_occurrence_indices(sorted_array: np.ndarray) -> np.ndarray:
    """Find the indices of the first occurrence of each unique value in a sorted array.

    This is significantly faster (~6x) than `np.unique(sorted_array, return_index=True)[1]`
    for arrays that are already guaranteed to be sorted, avoiding overhead.
    """
    if len(sorted_array) == 0:
        return np.array([], dtype=int)
    split_points: np.ndarray = np.nonzero(sorted_array[1:] != sorted_array[:-1])[0] + 1
    return np.concatenate(([0], split_points))


def _positional_error_arrays(
    df: pl.DataFrame, src: CatalogueSource
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The declared RA/Dec errors in arcsec, and the rows that have none.

    A missing (null, NaN) or negative error is the catalogue's default error,
    and an error without one.
    """
    factor = position_error_to_arcsec_factor(src.pos_err_units)
    ra_err, dec_err = (
        df[column].cast(pl.Float64).to_numpy(writable=True) * factor
        for column in (src.ra_err_column, src.dec_err_column)
    )
    bad = ~np.isfinite(ra_err) | (ra_err < 0.0) | ~np.isfinite(dec_err) | (dec_err < 0.0)
    if bad.any():
        default = _default_pos_error(src)
        if default is None:
            raise InputError(
                f"'{src.name}': {int(bad.sum())} of {bad.size} rows have no usable positional "
                f"error in {src.ra_err_column}/{src.dec_err_column} (first {_at(df, src, bad)}). "
                "Set default_pos_error_arcsec for them, or remove them.",
                source=src.name,
            )
        logger.info(
            "'%s': %d of %d rows have no usable positional error and take the default %s arcsec.",
            src.name,
            int(bad.sum()),
            bad.size,
            default,
        )
        ra_err[bad] = dec_err[bad] = default
    return ra_err, dec_err, bad


def _at(df: pl.DataFrame, src: CatalogueSource, bad: np.ndarray) -> str:
    """The position of the first ``bad`` row: ``df`` may be a part of the catalogue."""
    first = df[int(np.flatnonzero(bad)[0])]
    return (
        f"at {src.ra_column}={first[src.ra_column][0]}, {src.dec_column}={first[src.dec_column][0]}"
    )


def _default_pos_error(src: CatalogueSource) -> float | None:
    if src.default_pos_error_arcsec is None:
        return None
    try:
        error = float(src.default_pos_error_arcsec)
    except (TypeError, ValueError) as exc:
        raise CrossMatchError(
            f"Catalogue '{src.name}' has a non-numeric default positional error."
        ) from exc
    if not math.isfinite(error) or error < 0.0:
        raise CrossMatchError(
            f"Catalogue '{src.name}' default positional error must be finite and nonnegative."
        )
    return error


def _pm_drift_uncertainty(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    if _PM_DRIFT_COLUMN not in df.columns:
        return None
    drift = df[_PM_DRIFT_COLUMN].to_numpy().astype(float)
    bad = ~np.isfinite(drift) | (drift < 0.0)
    if bad.any():
        row = int(np.flatnonzero(bad)[0])
        raise CrossMatchError(
            f"Catalogue '{src.name}' has invalid PM drift uncertainty at row {row}."
        )
    return drift


def _pos_sigma_arcsec(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    """Per-row radial RMS: evaluated epoch covariance or reference errors.

    Raises when any row's sigma is non-finite or negative, so callers never
    derive a NaN search radius from it.
    """
    sigma = _pos_sigma_values(df, src)
    if sigma is not None:
        bad = ~np.isfinite(sigma) | (sigma < 0.0)
        if bad.any():
            raise CrossMatchError(
                f"Catalogue '{src.name}' has {int(bad.sum())} of {sigma.size} rows with a "
                f"non-finite or negative positional uncertainty (first {_at(df, src, bad)})."
            )
    return sigma


def _pos_sigma_values(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    default_error = _default_pos_error(src)
    floor = default_error * np.sqrt(2) if default_error is not None else None
    # Per-row PM drift: used in quadrature regardless of error-column path.
    drift = _pm_drift_uncertainty(df, src)

    if _EPOCH_SIGMA in df.columns:
        sigma = df[_EPOCH_SIGMA].to_numpy().astype(float)
        return np.hypot(sigma, drift) if drift is not None else sigma
    if src.ra_err_column in df.columns and src.dec_err_column in df.columns:
        ra_e, de_e, _missing = _positional_error_arrays(df, src)
        sigma = np.sqrt(ra_e**2 + de_e**2)
        if floor is not None:
            sigma = np.maximum(sigma, floor)
        if drift is not None:
            sigma = np.sqrt(sigma**2 + drift**2)
        return sigma
    if src.astrometric_covariance_columns:
        covariance = _pos_covariance(df, src)
        if covariance is not None:
            sigma_sq_ra, sigma_sq_dec, _rho = covariance
            return np.sqrt(sigma_sq_ra + sigma_sq_dec)
    if floor is not None:
        sigma = np.full(df.height, floor)
        if drift is not None:
            sigma = np.sqrt(sigma**2 + drift**2)
        return sigma
    # When only per-row drift is available (no error columns, no floor),
    # use drift as the sole positional uncertainty.
    if drift is not None:
        return drift
    return None


def _pos_covariance(
    df: pl.DataFrame,
    src: CatalogueSource,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Per-row positional covariance parameters for error-ellipse.

    Returns ``(sigma_sq_ra, sigma_sq_dec, rho)`` arrays:

    * ``sigma_sq_ra`` — variance in RA direction (arcsec², cosDec-corrected).
    * ``sigma_sq_dec`` — variance in Dec direction (arcsec²).
    * ``rho`` — correlation coefficient in [-1, 1]; 0 when no ``corr_column``.

    All arrays have length ``df.height``.  Returns ``None`` when no error
    information is available on this side.
    """
    default_error = _default_pos_error(src)
    floor = default_error if default_error is not None else None
    # Per-row PM drift: added in quadrature regardless of error-column path.
    drift = _pm_drift_uncertainty(df, src)
    drift_sq = None
    if drift is not None:
        # The drift prior is a radial RMS budget; distribute its variance over
        # the two isotropic tangent-plane axes so the radial sigma is unchanged.
        drift_sq = 0.5 * drift**2

    result = None
    if src.ra_err_column in df.columns and src.dec_err_column in df.columns:
        ra_e, de_e, missing = _positional_error_arrays(df, src)
        sigma_sq_ra = ra_e**2
        sigma_sq_dec = de_e**2
        if floor is not None:
            floor_sq = floor * floor
            sigma_sq_ra = np.maximum(sigma_sq_ra, floor_sq)
            sigma_sq_dec = np.maximum(sigma_sq_dec, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        if src.corr_column and src.corr_column in df.columns:
            # A new array: ``to_numpy(writable=True)`` can still be the caller's memory.
            rho = np.where(missing, 0.0, df[src.corr_column].cast(pl.Float64).to_numpy())
            bad = ~np.isfinite(rho) | (np.abs(rho) > 1.0)
            if bad.any():
                row = int(np.flatnonzero(bad)[0])
                raise CrossMatchError(
                    f"Catalogue '{src.name}' has a non-finite or out-of-range "
                    f"position-error correlation at row {row}; expected [-1, 1]."
                )
        else:
            rho = np.zeros(df.height, dtype=float)
        # Independent variance additions preserve the measured cross covariance.
        denominator = np.sqrt(sigma_sq_ra * sigma_sq_dec)
        rho = np.divide(
            rho * ra_e * de_e,
            denominator,
            out=np.zeros_like(rho),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    elif src.astrometric_covariance_columns:
        astrometric = _astrometric_covariance_mas(df, src)
        if astrometric is None:
            raise CrossMatchError(
                f"Catalogue '{src.name}' is missing declared astrometric covariance columns."
            )
        covariance_mas, _valid_6d, valid_angular = astrometric
        if not valid_angular.all():
            row = int(np.flatnonzero(~valid_angular)[0])
            raise CrossMatchError(
                f"Catalogue '{src.name}' has invalid declared astrometric covariance at row {row}."
            )
        positional = covariance_mas[:, :2, :2] / 1_000_000.0
        sigma_sq_ra = positional[:, 0, 0]
        sigma_sq_dec = positional[:, 1, 1]
        if floor is not None:
            floor_sq = floor * floor
            sigma_sq_ra = np.maximum(sigma_sq_ra, floor_sq)
            sigma_sq_dec = np.maximum(sigma_sq_dec, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        denominator = np.sqrt(sigma_sq_ra * sigma_sq_dec)
        rho = np.divide(
            positional[:, 0, 1],
            denominator,
            out=np.zeros(df.height, dtype=float),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    elif floor is not None:
        floor_sq = floor * floor
        sigma_sq_ra = np.full(df.height, floor_sq)
        sigma_sq_dec = np.full(df.height, floor_sq)
        if drift_sq is not None:
            sigma_sq_ra = sigma_sq_ra + drift_sq
            sigma_sq_dec = sigma_sq_dec + drift_sq
        result = sigma_sq_ra, sigma_sq_dec, np.zeros(df.height, dtype=float)
    # When only per-row drift is available (no error columns, no floor),
    # use drift as the sole positional uncertainty.
    elif drift_sq is not None:
        result = drift_sq, drift_sq, np.zeros(df.height, dtype=float)

    propagated_columns = (_PROPAGATED_COV_EE, _PROPAGATED_COV_NN, _PROPAGATED_COV_EN)
    if all(column in df.columns for column in propagated_columns):
        ee = df[_PROPAGATED_COV_EE].to_numpy().astype(float)
        nn = df[_PROPAGATED_COV_NN].to_numpy().astype(float)
        en = df[_PROPAGATED_COV_EN].to_numpy().astype(float)
        if floor is not None:
            ee = np.maximum(ee, floor * floor)
            nn = np.maximum(nn, floor * floor)
        if drift_sq is not None:
            ee += drift_sq
            nn += drift_sq
        valid = (
            np.isfinite(ee)
            & np.isfinite(nn)
            & np.isfinite(en)
            & (ee >= 0.0)
            & (nn >= 0.0)
            & (ee * nn >= en * en)
        )
        if result is None:
            sigma_sq_ra = np.full(df.height, np.nan)
            sigma_sq_dec = np.full(df.height, np.nan)
            rho = np.full(df.height, np.nan)
        else:
            sigma_sq_ra, sigma_sq_dec, rho = result
        sigma_sq_ra[valid] = ee[valid]
        sigma_sq_dec[valid] = nn[valid]
        denominator = np.sqrt(ee[valid] * nn[valid])
        rho[valid] = np.divide(
            en[valid],
            denominator,
            out=np.zeros_like(en[valid]),
            where=denominator > 0.0,
        )
        result = sigma_sq_ra, sigma_sq_dec, rho
    return result


# --------------------------------------------------------------------------- #
# 3D Cartesian unit-sphere helpers (Tier 1 and Tier 2 share these)
# --------------------------------------------------------------------------- #
def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert (RA, Dec) in degrees to 3-D Cartesian unit vectors."""
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    cos_dec = np.cos(dec)
    xyz = np.empty((ra.shape[0], 3), dtype=float)
    xyz[:, 0] = cos_dec * np.cos(ra)
    xyz[:, 1] = cos_dec * np.sin(ra)
    xyz[:, 2] = np.sin(dec)
    return xyz


def _chord_to_arcsec(chord: np.ndarray) -> np.ndarray:
    """Chord length on unit-sphere → great-circle arc in arcsec."""
    chord = np.clip(np.asarray(chord, dtype=float), 0.0, 2.0)
    return np.degrees(2.0 * np.arcsin(chord * 0.5)) * 3600.0


def _search_radius(arcsec: float) -> float:
    """``arcsec`` as a search radius: at most 180 degrees, the farthest two points can be."""
    radius = float(arcsec)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("Angular search radius must be finite and nonnegative.")
    return min(radius, _MAX_RADIUS_ARCSEC)


def _ts_tensor(values: np.ndarray):
    import torch  # noqa: PLC0415 - torch loads with torchsky

    a = np.ascontiguousarray(values, dtype=np.float64)
    return torch.from_numpy(a if a.flags.writeable else a.copy())


def _exact_zeros(
    seps: np.ndarray, l_ra: np.ndarray, l_dec: np.ndarray, r_ra: np.ndarray, r_dec: np.ndarray
) -> np.ndarray:
    """``seps`` of the aligned pairs, 0 where both positions are the same numbers.

    torchsky's arcs carry about 1e-11 arcsec of rounding. Over a pair's error
    limit that would rank coincident duplicates by their errors, and reject a
    coincident pair without errors.
    """
    return np.where((l_ra == r_ra) & (l_dec == r_dec), 0.0, seps)


class _SkySearch:
    """Exact sky candidate search on the right rows (torchsky zone index).

    One :class:`torchsky.catalogs.SkyIndex` serves every radius. Pairs come
    back ordered by (left row, right row), like ``cKDTree.query_ball_point``
    with ``return_sorted=True``; separations are torchsky's exact
    great-circle arcs.
    """

    def __init__(self, r_ra: np.ndarray, r_dec: np.ndarray) -> None:
        catalogs = _torchsky.require("catalogs", "local sky matching")
        self._catalogs = catalogs
        self._r_ra = _ts_tensor(r_ra)
        self._r_dec = _ts_tensor(r_dec)
        self._index = catalogs.SkyIndex.build(self._r_ra, self._r_dec)

    def within(
        self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        radius = float(radius_arcsec) if np.isscalar(radius_arcsec) else _ts_tensor(radius_arcsec)
        res = self._catalogs.match_within(
            _ts_tensor(l_ra), _ts_tensor(l_dec), self._r_ra, self._r_dec, radius, index=self._index
        )
        li = res.left_index.numpy().astype(np.int64)
        rj = res.right_index.numpy().astype(np.int64)
        sep = res.separation_arcsec.numpy().astype(float)
        order = np.lexsort((rj, li))
        li, rj, sep = li[order], rj[order], sep[order]
        r_ra, r_dec = self._r_ra.numpy(), self._r_dec.numpy()
        return li, rj, _exact_zeros(sep, l_ra[li], l_dec[li], r_ra[rj], r_dec[rj])

    def within_from_right(
        self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`within`, with each separation measured from the right row.

        The last digits of an arc depend on the point it is measured from, so
        a pair at the radius can be within it from one of its rows only.
        """
        li, rj, sep = self.within(l_ra, l_dec, radius_arcsec * (1.0 + 1e-9) + 1e-9)
        if not li.size:
            return li, rj, sep
        rows, left = np.unique(rj), np.unique(li)
        a, b, sep = _SkySearch(l_ra[left], l_dec[left]).within(
            self._r_ra.numpy()[rows], self._r_dec.numpy()[rows], radius_arcsec
        )
        order = np.lexsort((a, b))
        return left[b[order]], rows[a[order]], sep[order]

    def count(self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float) -> np.ndarray:
        """Number of right rows within ``radius_arcsec`` of each left row."""
        counts = self._catalogs.count_within(
            _ts_tensor(l_ra),
            _ts_tensor(l_dec),
            self._r_ra,
            self._r_dec,
            float(radius_arcsec),
            index=self._index,
        )
        return counts.numpy().astype(np.int64)

    def nearest(
        self, l_ra: np.ndarray, l_dec: np.ndarray, radius_arcsec: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nearest right row within the radius; ties go to the lowest right row."""
        res = self._catalogs.match_nearest(
            _ts_tensor(l_ra),
            _ts_tensor(l_dec),
            self._r_ra,
            self._r_dec,
            k=1,
            max_radius_arcsec=float(radius_arcsec),
            index=self._index,
        )
        idx = res.index[:, 0].numpy().astype(np.int64)
        found = np.flatnonzero(idx >= 0)
        rj, sep = idx[found], res.separation_arcsec[:, 0].numpy()[found].astype(float)
        r_ra, r_dec = self._r_ra.numpy(), self._r_dec.numpy()
        return found, rj, _exact_zeros(sep, l_ra[found], l_dec[found], r_ra[rj], r_dec[rj])
