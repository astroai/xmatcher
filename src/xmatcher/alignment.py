"""Epoch alignment: one catalogue's positions moved to a common epoch.

:func:`align_to_epoch` is the one alignment of every match path (in-memory,
bounded-memory, HATS-native, FoF, N-way, ``ray-union`` and ``ray-anchor``):
proper motions (6D where parallax and radial velocity are complete), the
catalogue or row epochs, the transported positional uncertainties and
covariances, and the proper-motion drift prior. The columns it adds are
named here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import overload

import numpy as np
import polars as pl

from .astro_utils import check_jyear_epochs, epoch_to_jyear
from .exceptions import CrossMatchError
from .sources import ASTROMETRIC_COVARIANCE_KEYS, CatalogueSource, position_error_to_arcsec_factor

logger = logging.getLogger(__name__)

# The columns the alignment adds. The catalogue's own columns keep their values.
_EPOCH_PREFIX = "_xmatcher_epoch_"
_EPOCH_RA = f"{_EPOCH_PREFIX}ra"
_EPOCH_DEC = f"{_EPOCH_PREFIX}dec"
_EPOCH_SIGMA = f"{_EPOCH_PREFIX}sigma"
_PM_DRIFT_COLUMN = f"{_EPOCH_PREFIX}drift_arcsec"
_PROPAGATED_COV_EE = f"{_EPOCH_PREFIX}cov_ee_arcsec2"
_PROPAGATED_COV_NN = f"{_EPOCH_PREFIX}cov_nn_arcsec2"
_PROPAGATED_COV_EN = f"{_EPOCH_PREFIX}cov_en_arcsec2"
_PROPAGATED_COLUMNS = (_PROPAGATED_COV_EE, _PROPAGATED_COV_NN, _PROPAGATED_COV_EN)
# Each row's own epoch, while its position is moved.
_ALIGN_EPOCH = f"{_EPOCH_PREFIX}own"


def drop_epoch_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` without the columns :func:`align_to_epoch` adds."""
    return frame.drop([name for name in frame.columns if name.startswith(_EPOCH_PREFIX)])


def epoch_source(src: CatalogueSource) -> CatalogueSource:
    """``src`` with its position in the columns :func:`align_to_epoch` adds."""
    return replace(src, ra_column=_EPOCH_RA, dec_column=_EPOCH_DEC)


# --------------------------------------------------------------------------- #
# proper motion correction
# --------------------------------------------------------------------------- #
def _astrometric_covariance_mas(
    df: pl.DataFrame,
    src: CatalogueSource,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build Gaia-style five-parameter covariances in Torchsky order.

    The returned covariance order is ``(alpha*, delta, pmra, pmdec,
    parallax)``. Errors use Gaia's native mas / mas-per-year units.
    """
    columns = src.astrometric_covariance_columns
    if not columns or set(columns) != set(ASTROMETRIC_COVARIANCE_KEYS):
        return None
    if any(column not in df.columns for column in columns.values()):
        return None

    gaia_parameters = ("ra", "dec", "parallax", "pmra", "pmdec")
    errors = np.stack(
        [
            df[columns[f"{parameter}_error"]].to_numpy().astype(float)
            for parameter in gaia_parameters
        ],
        axis=-1,
    )
    covariance = np.zeros((df.height, 5, 5), dtype=float)
    diagonal = np.arange(5)
    covariance[:, diagonal, diagonal] = errors * errors
    correlation_keys = {
        (0, 1): "ra_dec_corr",
        (0, 2): "ra_parallax_corr",
        (0, 3): "ra_pmra_corr",
        (0, 4): "ra_pmdec_corr",
        (1, 2): "dec_parallax_corr",
        (1, 3): "dec_pmra_corr",
        (1, 4): "dec_pmdec_corr",
        (2, 3): "parallax_pmra_corr",
        (2, 4): "parallax_pmdec_corr",
        (3, 4): "pmra_pmdec_corr",
    }
    correlations = []
    for (left, right), key in correlation_keys.items():
        correlation = df[columns[key]].to_numpy().astype(float)
        correlations.append(correlation)
        cross = correlation * errors[:, left] * errors[:, right]
        covariance[:, left, right] = cross
        covariance[:, right, left] = cross

    valid = np.isfinite(errors).all(axis=1) & (errors > 0.0).all(axis=1)
    correlation_values = np.stack(correlations, axis=-1)
    valid &= np.isfinite(correlation_values).all(axis=1)
    valid &= (np.abs(correlation_values) <= 1.0).all(axis=1)

    if valid.any():
        cov_valid = covariance[valid]
        eigenvalues = np.linalg.eigvalsh(cov_valid)
        scale = np.maximum(np.max(np.diagonal(cov_valid, axis1=1, axis2=2), axis=1), 1.0)
        valid[valid] &= eigenvalues[:, 0] >= -1e-10 * scale

    # Gaia publishes (alpha*, delta, parallax, pmra, pmdec); Torchsky's local
    # state orders proper motion before parallax.
    order = np.array([0, 1, 3, 4, 2])
    ordered_covariance = covariance[:, order][:, :, order]
    angular_covariance = ordered_covariance[:, :4, :4]
    angular_errors = errors[:, [0, 1, 3, 4]]
    angular_valid = np.isfinite(angular_errors).all(axis=1) & (angular_errors > 0.0).all(axis=1)
    angular_valid &= np.isfinite(angular_covariance).all(axis=(1, 2))

    if angular_valid.any():
        ang_cov_valid = angular_covariance[angular_valid]
        angular_eigenvalues = np.linalg.eigvalsh(ang_cov_valid)
        angular_scale = np.maximum(
            np.max(np.diagonal(ang_cov_valid, axis1=1, axis2=2), axis=1),
            1.0,
        )
        angular_valid[angular_valid] &= angular_eigenvalues[:, 0] >= -1e-10 * angular_scale

    return ordered_covariance, valid, angular_valid


def _row_epochs_jyear(df: pl.DataFrame, src: CatalogueSource) -> np.ndarray | None:
    """Each row's epoch in Julian years, or ``None`` when *src* declares none.

    The ``epoch_column`` (converted from its ``epoch_unit``) wins when the
    frame holds it; otherwise every row gets the catalogue-level ``epoch``.
    Epochs that are no plausible Julian years (a JD column declared as
    ``jyear``) raise :class:`CrossMatchError`.
    """
    if src.epoch_column and src.epoch_column in df.columns:
        values = df[src.epoch_column].cast(pl.Float64).to_numpy()
        epochs = epoch_to_jyear(values, src.epoch_unit)
        check_jyear_epochs(epochs, name=src.name, unit=src.epoch_unit)
        return epochs
    if src.epoch is not None:
        check_jyear_epochs([float(src.epoch)], name=src.name, unit="jyear")
        return np.full(df.height, float(src.epoch), dtype=float)
    return None


def _report_missing_motion(
    src: CatalogueSource, label: str, count: int, total: int, *, pm_prior: bool | None
) -> None:
    """Log the rows of a catalogue with motion columns that cannot be moved.

    ``pm_prior`` is ``None`` where the drift prior does not apply.
    """
    if pm_prior:
        logger.info(
            "%s ('%s'): %d of %d rows have no proper motion; they keep their catalogue "
            "position and pm_prior adds the drift prior to their errors.",
            label,
            src.name,
            count,
            total,
        )
        return
    hint = (
        "pm_prior widens their errors for match_method scaled-positional-errors or error-ellipse; "
        if pm_prior is False
        else ""
    )
    logger.warning(
        "%s ('%s'): %d of %d rows have no proper motion and stay at their catalogue "
        "position; %sfill_missing_motion() copies motion from a companion table "
        "(e.g. the Gaia DR4 NSS solutions).",
        label,
        src.name,
        count,
        total,
        hint,
    )


def _space_motion_rows(
    df: pl.DataFrame,
    src: CatalogueSource,
    ra: np.ndarray,
    dec: np.ndarray,
    pmra: np.ndarray,
    pmdec: np.ndarray,
    epoch: np.ndarray,
    *,
    label: str,
    require_motion: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Rows complete and admissible for 6D propagation, with parallax and RV.

    Other rows take the angular path.  A complete row faster than half the
    speed of light is physically inconsistent: an error with
    ``require_motion``, else a warning and the angular path.
    """
    complete = np.zeros(df.height, dtype=bool)
    if not (
        src.parallax_column
        and src.radial_velocity_column
        and src.parallax_column in df.columns
        and src.radial_velocity_column in df.columns
    ):
        return complete, None, None
    parallax = df[src.parallax_column].to_numpy().astype(float, copy=False)
    radial_velocity = df[src.radial_velocity_column].to_numpy().astype(float, copy=False)
    complete = (
        np.isfinite(ra)
        & np.isfinite(dec)
        & np.isfinite(pmra)
        & np.isfinite(pmdec)
        & np.isfinite(epoch)
        & np.isfinite(parallax)
        & (parallax > 0.0)
        & np.isfinite(radial_velocity)
    )
    transverse_speed = (
        4.740470463 * np.hypot(pmra, pmdec) / np.where(parallax > 0.0, parallax, np.nan)
    )
    admissible = np.hypot(transverse_speed, radial_velocity) < 0.5 * 299_792.458
    rejected = complete & ~admissible
    if np.any(rejected):
        if require_motion:
            raise CrossMatchError(
                "6D space-motion propagation has physically inconsistent velocity rows."
            )
        logger.warning(
            "6D space-motion propagation %s: %d physically inconsistent rows "
            "kept on the angular path",
            label,
            int(rejected.sum()),
        )
    return complete & admissible, parallax, radial_velocity


def _propagate_rows(
    df: pl.DataFrame,
    src: CatalogueSource,
    target_epoch: float,
    epochs: np.ndarray,
    *,
    covariance: bool,
    require_motion: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Positions of ``df``'s rows at ``target_epoch``, and their 2x2 covariance.

    Every row has finite proper motion and a finite epoch (``epochs``, Julian
    years): :func:`align_to_epoch` picks them.  Complete rows (finite positive
    parallax and radial velocity) move in 6D, the others with their angular
    motion.  With ``covariance`` and a declared five-parameter covariance the
    positional covariance (arcsec², east/north) is transported; it is NaN for
    rows whose covariance is invalid, and ``None`` without the columns.
    """
    from .astro_utils import (
        propagate_proper_motion,
        propagate_proper_motion_with_jacobian,
        propagate_space_motion,
        propagate_space_motion_with_jacobian,
    )

    assert src.ra_column and src.dec_column and src.pm_ra_column and src.pm_dec_column
    ra_arr = df[src.ra_column].cast(pl.Float64).to_numpy()
    dec_arr = df[src.dec_column].cast(pl.Float64).to_numpy()
    pmra = df[src.pm_ra_column].cast(pl.Float64).to_numpy()
    pmde = df[src.pm_dec_column].cast(pl.Float64).to_numpy()
    complete, parallax, radial_velocity = _space_motion_rows(
        df,
        src,
        ra_arr,
        dec_arr,
        pmra,
        pmde,
        epochs,
        label=f"'{src.name}'",
        require_motion=require_motion,
    )
    new_ra = ra_arr.copy()
    new_dec = dec_arr.copy()
    done = np.zeros(df.height, dtype=bool)
    transported = None
    covariance_data = _astrometric_covariance_mas(df, src) if covariance else None
    if covariance_data is not None:
        matrix, valid_6d, valid_angular = covariance_data
        transported = np.full((df.height, 2, 2), np.nan)
        rows = complete & valid_6d
        if np.any(rows):
            assert parallax is not None and radial_velocity is not None
            new_ra[rows], new_dec[rows], jacobian = propagate_space_motion_with_jacobian(
                ra_arr[rows],
                dec_arr[rows],
                pmra[rows],
                pmde[rows],
                parallax[rows],
                radial_velocity[rows],
                epochs[rows],
                target_epoch,
            )
            position = jacobian[:, :2, :5]
            transported[rows] = position @ matrix[rows] @ np.swapaxes(position, -1, -2)
            done |= rows
        rows = ~complete & valid_angular
        if np.any(rows):
            new_ra[rows], new_dec[rows], position = propagate_proper_motion_with_jacobian(
                ra_arr[rows], dec_arr[rows], pmra[rows], pmde[rows], epochs[rows], target_epoch
            )
            transported[rows] = position @ matrix[rows, :4, :4] @ np.swapaxes(position, -1, -2)
            done |= rows
        # Symmetrise, and mas² to arcsec².
        transported = 0.5 * (transported + np.swapaxes(transported, -1, -2)) / 1_000_000.0
    rows = ~complete & ~done
    if np.any(rows):
        new_ra[rows], new_dec[rows] = propagate_proper_motion(
            ra_arr[rows], dec_arr[rows], pmra[rows], pmde[rows], epochs[rows], target_epoch
        )
    rows = complete & ~done
    if np.any(rows):
        assert parallax is not None and radial_velocity is not None
        try:
            new_ra[rows], new_dec[rows] = propagate_space_motion(
                ra_arr[rows],
                dec_arr[rows],
                pmra[rows],
                pmde[rows],
                parallax[rows],
                radial_velocity[rows],
                epochs[rows],
                target_epoch,
            )
        except ValueError as exc:
            raise CrossMatchError(
                f"6D space-motion propagation failed for {int(rows.sum())} complete rows "
                f"of '{src.name}': {exc}"
            ) from exc
    logger.debug(
        "'%s': %d rows moved to epoch %s (%d in 6D).",
        src.name,
        df.height,
        target_epoch,
        int(complete.sum()),
    )
    return new_ra, new_dec, transported


def _pm_drift_arcsec(
    df: pl.DataFrame,
    src: CatalogueSource,
    delta_t: np.ndarray,
    magnitude_column: str | None = None,
) -> np.ndarray:
    """Radial RMS drift (arcsec) of rows with no measured motion over ``delta_t`` years.

    The probabilistic model of Wilson (2023, RASTI 2, 1): the proper-motion
    dispersion from Galactic latitude, σ_μ = 3 + 7 exp(-|b| / 20°) mas/yr, and,
    with ``magnitude_column`` (when ``df`` holds it), scaled by the distance
    proxy ``10^{-0.2 (mag - 15)}`` clipped to [0.3, 3.0]: brighter stars are
    statistically closer.  The drift is a scalar radial RMS budget, added once
    in quadrature to ``hypot(ra_err, dec_err)`` (:func:`~xmatcher.positions._pos_sigma_arcsec`) or
    spread over both axes (:func:`~xmatcher.positions._pos_covariance`), not a per-axis model.
    """
    ra = df[src.ra_column].cast(pl.Float64).to_numpy()
    dec = df[src.dec_column].cast(pl.Float64).to_numpy()
    sigma_mu = 3.0 + 7.0 * np.exp(-np.abs(_galactic_latitude(ra, dec)) / 20.0)
    if magnitude_column and magnitude_column in df.columns:
        mag = df[magnitude_column].cast(pl.Float64).to_numpy()
        # Null, NaN and the codes for a missing magnitude (99, -999) scale nothing.
        mag = np.where((mag > -30.0) & (mag < 50.0), mag, 15.0)
        sigma_mu = sigma_mu * np.clip(10.0 ** (-0.2 * (mag - 15.0)), 0.3, 3.0)
    drift = sigma_mu * np.abs(delta_t) / 1000.0
    if drift.size:
        logger.info(
            "pm_prior '%s': %d rows without proper motion, median σ_μ=%.1f mas/yr, "
            "median Δt=%.0f yr, median drift=%.3f arcsec.",
            src.name,
            drift.size,
            float(np.median(sigma_mu)),
            float(np.median(np.abs(delta_t))),
            float(np.median(drift)),
        )
    return drift


def _sigma_expr(src: CatalogueSource, alias: str) -> pl.Expr:
    """Each row's declared radial positional error (arcsec), floored, as an expression.

    The polars form of :func:`~xmatcher.positions._pos_sigma_arcsec` without a motion term, from
    the error columns or else the errors of the astrometric covariance: null when the catalogue
    declares neither, nor a default error.
    """
    factor = position_error_to_arcsec_factor(src.pos_err_units)
    floor = (
        float(src.default_pos_error_arcsec) * math.sqrt(2.0)
        if src.default_pos_error_arcsec is not None
        else None
    )
    errors = [name for name in (src.ra_err_column, src.dec_err_column) if name]
    if len(errors) < 2 and src.astrometric_covariance_columns:
        errors = [src.astrometric_covariance_columns[k] for k in ("ra_error", "dec_error")]
        factor = position_error_to_arcsec_factor("mas")
    if len(errors) == 2:
        # A negative error is a code for a missing one (-999), which its square would hide.
        values = [pl.col(name).cast(pl.Float64) for name in errors]
        ra_error, dec_error = (
            pl.when(value.is_finite() & (value >= 0.0)).then(value * factor) for value in values
        )
        sigma = (ra_error**2 + dec_error**2).sqrt()
        if floor is not None:
            sigma = sigma.fill_null(floor).clip(lower_bound=floor)
        return sigma.alias(alias)
    if floor is not None:
        return pl.lit(floor, dtype=pl.Float64).alias(alias)
    return pl.lit(None, dtype=pl.Float64).alias(alias)


def _validate_sigma(lf: pl.LazyFrame, column: str, src: CatalogueSource) -> None:
    """Raise when a row's positional uncertainty in ``column`` is null, NaN or negative."""
    sigma = pl.col(column)
    invalid = (
        lf.select((sigma.is_null() | ~sigma.is_finite() | (sigma < 0.0)).sum())
        .collect(engine="streaming")
        .item()
    )
    if invalid:
        raise CrossMatchError(
            f"'{src.name}' contains {invalid} invalid positional-uncertainty row(s)."
        )


def _stranded_error(src: CatalogueSource, count: int, match_method: str) -> CrossMatchError:
    # The prior widens positional errors, which an angular match does not read.
    prior = (
        ""
        if match_method == "angular-separation"
        else "set pm_prior to give them the drift prior, "
    )
    return CrossMatchError(
        f"'{src.name}' needs finite proper motion for rows away from target_epoch "
        f"({count} rows have none); {prior}fill their motion with fill_missing_motion(), "
        "or supply an explicitly stationary model."
    )


def _undated_error(src: CatalogueSource, count: int) -> CrossMatchError:
    return CrossMatchError(
        f"'{src.name}' has {count} rows without an epoch and no catalogue epoch to date "
        "them, so they cannot be moved to target_epoch: declare epoch or epoch_column."
    )


@overload
def align_to_epoch(
    frame: pl.DataFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    match_method: str = ...,
    pm_prior: bool = ...,
    magnitude_column: str | None = ...,
    require_motion: bool = ...,
) -> pl.DataFrame: ...


@overload
def align_to_epoch(
    frame: pl.LazyFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    match_method: str = ...,
    pm_prior: bool = ...,
    magnitude_column: str | None = ...,
    require_motion: bool = ...,
) -> pl.LazyFrame: ...


def align_to_epoch(
    frame: pl.DataFrame | pl.LazyFrame,
    src: CatalogueSource,
    target_epoch: float,
    *,
    match_method: str = "angular-separation",
    pm_prior: bool = False,
    magnitude_column: str | None = None,
    require_motion: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """Move one catalogue's positions to ``target_epoch``.

    The one epoch alignment of every path: in-memory matches, the
    bounded-memory path, HATS-native pixel tasks, FoF, N-way association,
    ``ray-union`` and ``ray-anchor`` all move positions here, so they agree
    row for row.  Its epochs and motions are checked in one pass first.  A
    ``DataFrame`` is moved at once; a ``LazyFrame`` stays lazy and streams,
    each batch moved in turn.  Row order and the catalogue's columns are kept:
    the moved position is added in ``_EPOCH_RA``/``_EPOCH_DEC``, which
    :func:`epoch_source` names as the position to match on.

    A row with finite proper motion and an epoch moves (in 6D where parallax
    and radial velocity are complete).  A row of a dated catalogue without an
    epoch takes the catalogue ``epoch`` (logged).  Epochs that are no
    plausible Julian years are an error.

    ``match_method`` is the matcher the frame is aligned for:

    * ``"scaled-positional-errors"`` adds ``_EPOCH_SIGMA``, each row's radial positional
      uncertainty at the target epoch (sqrt of the trace of its transported
      five-parameter covariance, floored at the declared default error; the
      declared errors for rows that do not move).  A moving row needs a valid
      covariance, and a deterministic radial velocity for 6D rows.  Every row
      away from the target epoch must move: a catalogue or row without motion
      is an error unless ``pm_prior``.
    * ``"error-ellipse"`` (and the N-way association) adds the transported 2x2
      positional covariance (``_PROPAGATED_COV_*``, NaN for rows without one)
      when the catalogue declares the five-parameter covariance.
    * other matchers move positions only.

    Except for ``scaled-positional-errors``, a catalogue that declares neither an epoch nor
    proper motions is taken to be at the target epoch.  Any other row away
    from the target epoch that cannot move (no finite motion, no motion
    columns, or no epoch at all) keeps its catalogue position: a warning, or
    an error with ``require_motion``.  ``pm_prior`` instead gives
    every dated row that cannot move the drift prior of
    :func:`_pm_drift_arcsec`, in ``_PM_DRIFT_COLUMN`` or, for ``scaled-positional-errors``, in
    ``_EPOCH_SIGMA``.
    """
    from .astro_utils import JYEAR_PLAUSIBLE_RANGE, epoch_jyear_expr, implausible_epochs_error

    if src.frame.lower() != "icrs":
        raise CrossMatchError("Epoch alignment requires ICRS coordinates.")
    target = float(target_epoch)
    if not math.isfinite(target) or target <= 0:
        raise CrossMatchError("target_epoch must be a finite positive Julian year.")
    assert src.ra_column and src.dec_column
    strict = match_method == "scaled-positional-errors"
    eager = isinstance(frame, pl.DataFrame)
    lf = frame.lazy().with_columns(
        pl.col(src.ra_column).cast(pl.Float64).alias(_EPOCH_RA),
        pl.col(src.dec_column).cast(pl.Float64).alias(_EPOCH_DEC),
    )
    if strict:
        lf = lf.with_columns(_sigma_expr(src, _EPOCH_SIGMA))
    has_motion = bool(src.pm_ra_column and src.pm_dec_column)
    if not (has_motion or pm_prior or strict or src.epoch is not None or src.epoch_column):
        if require_motion:
            raise CrossMatchError(
                f"'{src.name}' declares no epoch and no proper motions, so its positions cannot "
                "be moved to target_epoch: declare epoch, or epoch_column, and the motion columns."
            )
        logger.warning(
            "'%s' declares no epoch and no proper motions: its positions are taken to be at %s.",
            src.name,
            target,
        )
        return lf.collect() if eager else lf

    # Each row's epoch: its own when the catalogue can move (the catalogue
    # epoch for rows without one); a dated catalogue without motion columns
    # or the prior stands at its nominal epoch (2MASS at J2000.0).
    if src.epoch_column and (has_motion or pm_prior or src.epoch is None):
        own = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
        own = pl.when(own.is_finite()).then(own)
        epoch = own if src.epoch is None else own.fill_null(float(src.epoch))
        undated_own = own.is_null()
    else:
        epoch = pl.lit(None if src.epoch is None else float(src.epoch), dtype=pl.Float64)
        undated_own = pl.lit(src.epoch is None)
    lf = lf.with_columns(epoch.alias(_ALIGN_EPOCH))
    epoch = pl.col(_ALIGN_EPOCH)
    dated = epoch.is_not_null()
    low, high = JYEAR_PLAUSIBLE_RANGE
    outside = dated & ((epoch < low) | (epoch > high))
    away = ~dated | (epoch != target)
    if has_motion:
        assert src.pm_ra_column and src.pm_dec_column
        motion = (
            pl.col(src.pm_ra_column).cast(pl.Float64).is_finite()
            & pl.col(src.pm_dec_column).cast(pl.Float64).is_finite()
        ).fill_null(False)
    else:
        motion = pl.lit(False)
    stats = (
        lf.select(
            pl.len().alias("rows"),
            outside.sum().alias("outside"),
            epoch.filter(outside).median().alias("median"),
            (undated_own & dated).sum().alias("filled"),
            (~dated).sum().alias("undated"),
            (dated & away & ~motion).sum().alias("still"),
            (dated & away & motion).sum().alias("moving"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if stats["outside"]:
        unit = src.epoch_unit if src.epoch_column else "jyear"
        raise implausible_epochs_error(
            src.name, unit, int(stats["outside"]), float(stats["median"])
        )
    if stats["filled"]:
        logger.info(
            "'%s': %d of %d rows have no epoch and are moved from its catalogue epoch %s.",
            src.name,
            stats["filled"],
            stats["rows"],
            src.epoch,
        )
    # Rows that should move but cannot: without an epoch, or (unless the
    # drift prior stands in for their motion) without finite motion.
    undated, still = int(stats["undated"]), 0 if pm_prior else int(stats["still"])
    if undated or still:
        if strict or require_motion:
            if undated:
                raise _undated_error(src, undated)
            raise _stranded_error(src, still, match_method)
        if still:
            _report_missing_motion(src, "target epoch", still, int(stats["rows"]), pm_prior=False)
        if undated:
            logger.warning(
                "'%s': %d of %d rows have no epoch and stay at their catalogue position.",
                src.name,
                undated,
                stats["rows"],
            )
    elif pm_prior and has_motion and stats["still"]:
        _report_missing_motion(
            src, "target epoch", int(stats["still"]), int(stats["rows"]), pm_prior=True
        )
    drifting = pm_prior and bool(stats["still"])
    if not (stats["moving"] or drifting or strict):
        lf = lf.drop(_ALIGN_EPOCH)
        return lf.collect() if eager else lf

    schema = lf.collect_schema()
    declared = src.astrometric_covariance_columns or {}
    transported = (
        match_method == "error-ellipse"
        and set(declared) == set(ASTROMETRIC_COVARIANCE_KEYS)
        and all(name in schema for name in declared.values())
    )
    added = [*(_PROPAGATED_COLUMNS if transported else ())]
    if drifting and not strict:
        added.append(_PM_DRIFT_COLUMN)
    out_schema = pl.Schema(
        {
            **{name: dtype for name, dtype in schema.items() if name != _ALIGN_EPOCH},
            **dict.fromkeys(added, pl.Float64),
        }
    )

    def align(batch: pl.DataFrame) -> pl.DataFrame:
        epochs = batch[_ALIGN_EPOCH].to_numpy().astype(float)
        dated_rows = np.isfinite(epochs)
        ra = batch[_EPOCH_RA].to_numpy().copy()
        dec = batch[_EPOCH_DEC].to_numpy().copy()
        away_rows = dated_rows & (epochs != target) & np.isfinite(ra) & np.isfinite(dec)
        if has_motion:
            assert src.pm_ra_column and src.pm_dec_column
            moving_rows = away_rows & (
                np.isfinite(batch[src.pm_ra_column].cast(pl.Float64).to_numpy())
                & np.isfinite(batch[src.pm_dec_column].cast(pl.Float64).to_numpy())
            )
        else:
            moving_rows = np.zeros(batch.height, dtype=bool)
        drift_rows = away_rows & ~moving_rows if pm_prior else np.zeros(batch.height, bool)
        sigma = batch[_EPOCH_SIGMA].to_numpy().astype(float).copy() if strict else None
        cov = np.full((batch.height, 2, 2), np.nan) if transported else None
        if moving_rows.any():
            subset = batch.filter(pl.Series(moving_rows))
            if strict:
                _require_epoch_covariance(subset, src)
            moved_ra, moved_dec, moved_cov = _propagate_rows(
                subset,
                src,
                target,
                epochs[moving_rows],
                covariance=strict or bool(transported),
                # A scaled-positional-errors uncertainty cannot keep a physically inconsistent row.
                require_motion=strict or require_motion,
            )
            ra[moving_rows], dec[moving_rows] = moved_ra, moved_dec
            if strict:
                assert sigma is not None
                sigma[moving_rows] = _epoch_sigma(moved_cov, src)
            elif cov is not None and moved_cov is not None:
                cov[moving_rows] = moved_cov
        columns = [pl.Series(_EPOCH_RA, ra), pl.Series(_EPOCH_DEC, dec)]
        if drift_rows.any() or (drifting and not strict):
            drift = np.zeros(batch.height)
            drift[drift_rows] = _pm_drift_arcsec(
                batch.filter(pl.Series(drift_rows)),
                src,
                epochs[drift_rows] - target,
                magnitude_column,
            )
            if strict:
                assert sigma is not None
                sigma[drift_rows] = np.hypot(sigma[drift_rows], drift[drift_rows])
            else:
                columns.append(pl.Series(_PM_DRIFT_COLUMN, drift))
        if sigma is not None:
            bad = ~np.isfinite(sigma) | (sigma < 0.0)
            if bad.any():
                raise CrossMatchError(
                    f"'{src.name}' contains {int(bad.sum())} invalid positional-uncertainty row(s)."
                )
            columns.append(pl.Series(_EPOCH_SIGMA, sigma))
        if cov is not None:
            columns += [
                pl.Series(_PROPAGATED_COV_EE, cov[:, 0, 0]),
                pl.Series(_PROPAGATED_COV_NN, cov[:, 1, 1]),
                pl.Series(_PROPAGATED_COV_EN, cov[:, 0, 1]),
            ]
        return batch.with_columns(columns).drop(_ALIGN_EPOCH).select(out_schema.names())

    if eager:
        return align(lf.collect())
    # No predicate pushdown: every row is checked and moved before a spatial
    # filter sees it.
    return lf.map_batches(
        align,
        schema=out_schema,
        streamable=True,
        predicate_pushdown=False,
        projection_pushdown=False,
        slice_pushdown=False,
    )


def _require_epoch_covariance(rows: pl.DataFrame, src: CatalogueSource) -> None:
    """A target-epoch ``scaled-positional-errors`` uncertainty needs every moving row's covariance."""
    covariance = _astrometric_covariance_mas(rows, src)
    if covariance is None:
        raise CrossMatchError(
            f"'{src.name}' declares no astrometric covariance (astrometric_covariance_columns), "
            "which match_method='scaled-positional-errors' needs at target_epoch. "
            "match_method='error-ellipse' moves the positional errors without it; for Gaia, the "
            "catalogues gaia_esa and gaia_noirlab have the covariance."
        )
    _, valid_physical, valid_angular = covariance
    complete = np.zeros(rows.height, dtype=bool)
    if src.parallax_column and src.radial_velocity_column:
        parallax = rows[src.parallax_column].cast(pl.Float64).to_numpy()
        rv = rows[src.radial_velocity_column].cast(pl.Float64).to_numpy()
        complete = np.isfinite(parallax) & (parallax > 0) & np.isfinite(rv)
    if not np.where(complete, valid_physical, valid_angular).all():
        raise CrossMatchError(
            f"'{src.name}' contains missing or invalid target-epoch astrometric covariance."
        )


def _epoch_sigma(covariance: np.ndarray | None, src: CatalogueSource) -> np.ndarray:
    """Radial RMS (arcsec) of transported positional covariances, floored."""
    if covariance is None:
        raise CrossMatchError("Torchsky target-epoch covariance propagation is unavailable.")
    east, north = covariance[:, 0, 0], covariance[:, 1, 1]
    if not (np.isfinite(east) & np.isfinite(north) & (east >= 0) & (north >= 0)).all():
        raise CrossMatchError("target-epoch positional covariance is invalid.")
    sigma = np.sqrt(east + north)
    if src.default_pos_error_arcsec is not None:
        sigma = np.maximum(sigma, src.default_pos_error_arcsec * math.sqrt(2))
    return sigma


def _galactic_latitude(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert equatorial (RA, Dec) to Galactic latitude (degrees)."""
    # Galactic North Pole (J2000): RA=192.85948°, Dec=27.12825°.
    # Galactic centre longitude: 32.93192°.
    ra_rad = np.radians(ra_deg)
    dec_rad = np.radians(dec_deg)
    ngp_ra = np.radians(192.85948)
    ngp_dec = np.radians(27.12825)
    sin_b = np.sin(dec_rad) * np.sin(ngp_dec) + np.cos(dec_rad) * np.cos(ngp_dec) * np.cos(
        ra_rad - ngp_ra
    )
    return np.degrees(np.arcsin(np.clip(sin_b, -1.0, 1.0)))
