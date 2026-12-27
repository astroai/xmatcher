"""Candidates for measurements taken at their own epochs, from a moving HATS reference.

A measurement (a survey spectrum, a literature star) was taken at one epoch,
or at an unknown time within an interval. The reference (Gaia DR4, say) is a
HATS catalogue of positions at one epoch ``T`` with proper motions. Every
reference source ``j`` whose track comes within the radius ``r_i`` of the
position ``q_i`` of measurement ``i`` during its epoch window
``[t0_i, t1_i]`` is a candidate of ``i``. Each candidate row has:

``row``
    The measurement's row number in the input frame (from 0).
``sep_arcsec``
    The closest approach over the window (for a known epoch, ``t0 == t1``,
    the separation at that epoch).
``sep_max_arcsec``
    The largest separation over the window. A source with
    ``sep_max_arcsec <= r`` is within the radius at every epoch of the
    window.
``epoch_closest``
    The Julian year of the closest approach.
``rank``
    1 for the row's nearest candidate, then 2, ...

plus the requested reference columns. A measurement without candidates has
no row. The adoption rule (nearest, unique, a likelihood) is the caller's.

**Motion model.** Unit-distance linear motion, as astropy's
``SkyCoord.apply_space_motion`` without distance and torchsky's
``propagate_proper_motion``: ``u(t) = (p + t v) / |p + t v|`` with ``p`` the
unit vector at ``T`` and ``v`` the proper motion as a tangent vector. With
``a = p.q``, ``b = v.q`` and ``e = v.v``, ``u(t).q`` has one extremum, at
``t* = b / (a e)``: the closest approach when ``a > 0`` (the source is within
90 degrees of the measurement), the largest separation when ``a < 0``. The
other extreme over the window is at one of its ends. A source without a
proper motion (either component null or NaN) stays at its position at ``T``;
how many such rows the partitions read hold is logged once, as a warning.

**Search.** The reference is read one HATS partition at a time, each once,
and only the partitions within ``r_i + mu_max * dt_i`` of some measurement
(``mu_max`` the bound on the reference's proper motions, ``dt_i`` the largest
epoch gap of row ``i``) are read. In a partition, the sources are searched
in groups by their reach ``|mu_j| * dt`` (``dt`` the partition's largest
gap), in powers of two from 1 arcsec, each group within ``r_i`` plus its
largest reach: fast stars are found wherever they moved, and slow ones keep a
tight search. Every reference row lives in one partition, so no margin cache
is needed and no pair is found twice. A partition holding a source faster than ``mu_max`` is
an error; ``mu_max`` must hold for the partitions that are not read too.
"""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import _torchsky
from .astro_utils import check_jyear_epochs, epoch_to_jyear
from .exceptions import InputError
from .hats_properties import properties_epoch
from .healpix import ring_to_nested
from .io_utils import read_tables

logger = logging.getLogger(__name__)

_OUT = ("row", "sep_arcsec", "sep_max_arcsec", "epoch_closest", "rank")


def _static_if_missing(pmra: np.ndarray, pmdec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both components zeroed where either is not finite (no proper motion).

    A row with one finite component is not half a motion: zeroing only the
    missing one would move it along one axis.
    """
    known = np.isfinite(pmra) & np.isfinite(pmdec)
    return np.where(known, pmra, 0.0), np.where(known, pmdec, 0.0)


def _column(frame: pl.DataFrame, value: str | float, name: str) -> np.ndarray:
    if isinstance(value, str):
        if value not in frame.columns:
            raise InputError(f"measurements have no column {value!r} ({name})")
        return frame[value].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    return np.full(frame.height, float(value))


def _reference_epoch(props: dict[str, str], given: float | None) -> float:
    if given is not None:
        epoch = float(given)
    else:
        try:
            declared = properties_epoch(props)
        except ValueError as exc:
            raise InputError(f"the reference's {exc}; pass reference_epoch") from exc
        if declared is None:
            raise InputError(
                "the reference names no hats_coordinate_epoch or hats_epoch; pass "
                "reference_epoch (Julian year)"
            )
        epoch = declared
    check_jyear_epochs([epoch], name="reference", unit="jyear")
    return epoch


def _require_sky(ra: np.ndarray, dec: np.ndarray, what: str) -> None:
    """Raise when finite-or-not positions are not valid sky coordinates."""
    bad = ~(np.isfinite(ra) & np.isfinite(dec)) | (np.abs(dec) > 90.0)
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise InputError(
            f"{what}: {int(bad.sum())} rows have a non-finite position or |dec| > 90 "
            f"(first: row {k}, ra {ra[k]}, dec {dec[k]})"
        )


def _partition_candidates(task: tuple[Any, ...]) -> tuple[pl.DataFrame | None, int, int]:
    """Worker: the candidates of one reference partition.

    Returns them (``None`` when there are none), the partition's positioned
    rows and, of those, the rows without a proper motion.
    """
    files, schema, ra_col, dec_col, pm, columns, epoch, max_pm, rows, q_ra, q_dec, t0, t1, r = task
    catalogs = _torchsky.require("catalogs", "epoch candidates")
    ref = read_tables(files, schema)
    placed = ref.filter(pl.col(ra_col).is_not_null() & pl.col(dec_col).is_not_null())
    if placed.height < ref.height:
        logger.info(
            "epoch candidates: %s: %d of %d reference rows have no position and are skipped",
            files[0].parent,
            ref.height - placed.height,
            ref.height,
        )
    ref = placed
    ra = ref[ra_col].cast(pl.Float64).to_numpy()
    dec = ref[dec_col].cast(pl.Float64).to_numpy()
    _require_sky(ra, dec, f"reference partition {files[0].parent}")
    n_static = 0
    if pm:
        pmra = ref[pm[0]].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        pmdec = ref[pm[1]].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        # Counted before zeroing, so a missing motion is never taken for a real 0.
        n_static = int(np.count_nonzero(~(np.isfinite(pmra) & np.isfinite(pmdec))))
        pmra, pmdec = _static_if_missing(pmra, pmdec)
    else:
        pmra = pmdec = np.zeros(ref.height)
    mu = np.hypot(pmra, pmdec)
    if mu.size and mu.max() > max_pm:
        raise InputError(
            f"{files[0].parent}: a proper motion of {mu.max():.0f} mas/yr exceeds "
            f"max_pm_mas_yr={max_pm:g}"
        )
    if not ref.height:
        return None, 0, 0
    # A source moves at most mu * gap over any window here. Searching the
    # sources in groups of that reach, in powers of two, keeps one fast star
    # from widening the search of all the others.
    gap = float(np.max(np.maximum(np.abs(t0 - epoch), np.abs(t1 - epoch))))
    level = np.ceil(np.log2(np.maximum(mu * gap / 1000.0, 1.0))).astype(np.int64)
    i_parts, j_parts = [], []
    for lv in np.unique(level):
        sub = np.flatnonzero(level == lv)
        found = catalogs.match_within(q_ra, q_dec, ra[sub], dec[sub], r + 2.0 ** int(lv))
        i_parts.append(found.left_index.cpu().numpy())
        j_parts.append(sub[found.right_index.cpu().numpy()])
    i, j = np.concatenate(i_parts), np.concatenate(j_parts)
    passage = _torchsky.require("wcs", "epoch candidates").closest_approach(
        ra[j],
        dec[j],
        pmra[j],
        pmdec[j],
        q_ra[i],
        q_dec[i],
        source_epoch_jyear=epoch,
        start_epoch_jyear=t0[i],
        end_epoch_jyear=t1[i],
    )
    s_min, s_max, t = (value.cpu().numpy() for value in passage)
    keep = s_min <= r[i]
    i, j = i[keep], j[keep]
    if not i.size:
        return None, ref.height, n_static
    found_rows = pl.concat(
        [
            pl.DataFrame(
                {
                    "row": rows[i],
                    "sep_arcsec": s_min[keep],
                    "sep_max_arcsec": s_max[keep],
                    "epoch_closest": t[keep],
                }
            ),
            ref.select(columns)[j],
        ],
        how="horizontal",
    )
    return found_rows, ref.height, n_static


def _report_static(root: Path, pm: tuple[str, str], n_static: int, n_read: int) -> None:
    """Log, once, the reference rows read that have no proper motion.

    They stay at their position at the reference epoch (the model), as rows
    without motion do in a pairwise match (``alignment._report_missing_motion``).
    """
    if n_static:
        logger.warning(
            "epoch candidates ('%s'): %d of %d reference rows read have no proper motion "
            "(%s/%s null or NaN) and stay at their reference-epoch position; "
            "fill_missing_motion() copies motion from a companion table (e.g. the Gaia "
            "DR4 NSS solutions).",
            root,
            n_static,
            n_read,
            pm[0],
            pm[1],
        )


def _init_worker() -> None:
    import torch  # noqa: PLC0415 - a dependency of torchsky

    torch.set_num_threads(1)


def epoch_candidates(
    measurements: pl.DataFrame,
    reference: str | Path,
    *,
    radius: str | float,
    epoch: str | tuple[str, str],
    max_pm_mas_yr: float | None = None,
    ra: str = "ra",
    dec: str = "dec",
    columns: Sequence[str] | None = None,
    pm: tuple[str, str] | None = ("pmra", "pmdec"),
    reference_epoch: float | None = None,
    epoch_unit: str = "jyear",
    workers: int = 1,
) -> pl.DataFrame:
    """Every reference source within ``radius`` of each measurement during its epoch window.

    ``measurements``: one row per measurement, ICRS ``ra``/``dec`` in degrees.
    ``epoch``: the column of a known epoch, or ``(start, end)`` columns of the
    window when it is only bounded, in ``epoch_unit`` (``"jyear"``, ``"jd"`` or
    ``"mjd"``; implausible Julian years are an error). ``radius``: arcsec, a
    column or one value. Rows without a finite position have no candidates;
    a positioned row needs a finite window and a positive radius.

    ``reference``: a local HATS tree whose positions are at
    ``reference_epoch`` (default: its ``hats_coordinate_epoch``, or
    ``hats_epoch``), with proper
    motions in the ``pm`` columns (mas/yr, the first including cos dec; ``None``
    for a static catalogue). ``max_pm_mas_yr`` bounds them over the whole
    reference (Barnard's star moves 10393 mas/yr); a faster source in a
    partition that is read is an error.
    ``columns``: reference columns to return (default: its
    ``hats_cols_survey_id``). ``workers``: processes reading partitions.

    Returns the candidates sorted by ``row`` and ``rank`` (module docstring).
    """
    from .hats_native import (  # noqa: PLC0415
        _is_ring,
        _pixel_parquet_files,
        _pixel_schema,
        _read_properties,
        list_hats_pixels,
    )

    catalogs = _torchsky.require("catalogs", "epoch candidates")
    root = Path(reference).expanduser()
    props = _read_properties(root)
    if not props:
        raise InputError(
            f"{root} is not a HATS catalogue (no hats.properties or properties file)",
            source=str(root),
        )
    t_ref = _reference_epoch(props, reference_epoch)
    if pm is None:
        max_pm = 0.0
    elif max_pm_mas_yr is None:
        raise InputError("max_pm_mas_yr is required with proper motions (Barnard's star: 10393)")
    else:
        max_pm = float(max_pm_mas_yr)
    if columns is None:
        survey_id = props.get("hats_cols_survey_id")
        if not survey_id:
            raise InputError("the reference names no hats_cols_survey_id; pass columns")
        columns = survey_id.split()
    columns = list(columns)
    clash = sorted(set(columns) & set(_OUT))
    if clash:
        raise InputError(f"reference columns {clash} would shadow output columns")

    q_ra, q_dec = _column(measurements, ra, "ra"), _column(measurements, dec, "dec")
    start, end = (epoch, epoch) if isinstance(epoch, str) else epoch
    t0 = epoch_to_jyear(_column(measurements, start, "epoch"), epoch_unit)
    t1 = epoch_to_jyear(_column(measurements, end, "epoch"), epoch_unit)
    check_jyear_epochs(np.concatenate([t0, t1]), name="measurements", unit=epoch_unit)
    r = _column(measurements, radius, "radius")
    placed = np.isfinite(q_ra) & np.isfinite(q_dec)
    _require_sky(q_ra[placed], q_dec[placed], "measurements")
    bad = placed & ~(np.isfinite(t0) & np.isfinite(t1) & (t0 <= t1) & np.isfinite(r) & (r > 0))
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise InputError(
            f"{int(bad.sum())} positioned rows lack a finite epoch window or a positive radius "
            f"(first: row {k}, epoch [{t0[k]}, {t1[k]}], radius {r[k]}); give an unknown "
            "epoch as a window"
        )
    rows = np.flatnonzero(placed)

    pixels = list_hats_pixels(root)
    if not pixels:
        raise InputError(f"{root} has no HATS partitions", source=str(root))
    orders, numbers = [o for o, _, _ in pixels], [p for _, p, _ in pixels]
    if _is_ring(root):
        numbers = ring_to_nested(orders, numbers)
    plan = catalogs.PartitionPlan.from_pixels(orders, numbers)
    where = {(o, p): path for o, p, (_, _, path) in zip(orders, numbers, pixels, strict=True)}
    paths = [
        where[(int(o), int(p))]
        for o, p in zip(plan.orders.tolist(), plan.pixels.tolist(), strict=True)
    ]
    schema = _pixel_schema(root, pixels)
    ra_col = props.get("hats_col_ra", "ra")
    dec_col = props.get("hats_col_dec", "dec")
    read = list(dict.fromkeys([ra_col, dec_col, *(pm or ()), *columns]))
    missing = [c for c in read if c not in schema]
    if missing:
        raise InputError(f"the reference has no columns {missing}", source=str(root))
    empty = pl.DataFrame(
        schema={
            "row": pl.Int64,
            "sep_arcsec": pl.Float64,
            "sep_max_arcsec": pl.Float64,
            "epoch_closest": pl.Float64,
            "rank": pl.UInt32,
            **{c: schema[c] for c in columns},
        }
    )
    if not rows.size:
        return empty
    gap = np.maximum(np.abs(t0[rows] - t_ref), np.abs(t1[rows] - t_ref))
    centre_ra, centre_dec = plan.centers()
    reach = catalogs.match_within(
        centre_ra,
        centre_dec,
        q_ra[rows],
        q_dec[rows],
        plan.radii_arcsec(),
        right_radius_arcsec=r[rows] + max_pm * gap / 1000.0,
        combine="sum",
    )
    cell = reach.left_index.cpu().numpy()
    query = reach.right_index.cpu().numpy()
    by_cell = np.argsort(cell, kind="stable")
    cell, query = cell[by_cell], query[by_cell]
    cuts = np.flatnonzero(np.diff(cell)) + 1
    read_schema = {c: schema[c] for c in read}
    tasks = []
    for c, qs in zip(np.split(cell, cuts), np.split(query, cuts), strict=True):
        if not c.size:
            continue
        sel = rows[qs]
        tasks.append(
            (
                _pixel_parquet_files(paths[int(c[0])]),
                read_schema,
                ra_col,
                dec_col,
                tuple(pm or ()),
                columns,
                t_ref,
                max_pm,
                sel,
                q_ra[sel],
                q_dec[sel],
                t0[sel],
                t1[sel],
                r[sel],
            )
        )
    logger.info(
        "epoch candidates: %d measurements, %d of %d reference partitions within reach",
        rows.size,
        len(tasks),
        len(paths),
    )
    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init_worker) as ex:
            results = list(ex.map(_partition_candidates, tasks))
    else:
        results = [_partition_candidates(task) for task in tasks]
    if pm:
        _report_static(root, pm, sum(r[2] for r in results), sum(r[1] for r in results))
    found_parts = [part for part, _, _ in results if part is not None]
    if not found_parts:
        return empty
    found = pl.concat(found_parts, how="vertical_relaxed").sort(
        ["row", "sep_arcsec"], maintain_order=True
    )
    found = found.with_columns(
        pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("row").alias("rank")
    )
    return found.select([*_OUT, *columns])
