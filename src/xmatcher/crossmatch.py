"""Catalogue crossmatch orchestrator.

Resolves inputs into :class:`~xmatcher.sources.CatalogueSource` objects
(through :class:`~xmatcher.resolver.CatalogueResolver`), selects a strategy
from the input types, executes it on the appropriate backend, and returns the
result as a polars frame, or write it to a file.

Top-level operations:

* :meth:`CrossMatch.crossmatch` — classic two-catalogue match.
* :meth:`CrossMatch.crossmatch_multi` — N-catalogue pairwise intersection.
* :meth:`CrossMatch.union_match` — build a master union catalogue via sequential
  full outer joins across all catalogues.
* :meth:`CrossMatch.nway_match` — Bayesian N-way simultaneous crossmatching.
* :meth:`CrossMatch.fof_match` — Friends-of-Friends transitive closure across
  all catalogues, merging multi-survey detections into object bundles.
* :meth:`CrossMatch.crossmatch_request` — typed entry point for new code.
"""

import functools
import importlib.util
import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, overload

import numpy as np
import polars as pl

from . import capabilities, io_utils
from .astro_utils import (
    coord_arrays,
    epoch_jyear_expr,
    require_finite_coordinates,
    sky_extent,
)
from .exceptions import CrossMatchError, InputError, OptionError
from .inputs import column_names, number
from .matchers import (
    _local_match,
    _positioned,
    _validate_coordinate_frames,
    id_join,
    match_columns,
    require_columns,
    sky_match,
)
from .options import SIDE_SOURCE_OPTIONS
from .request import (
    MATCH_OPTIONS,
    MatchRequest,
    MatchSpec,
    check_match_params,
    check_split_rows,
    takes_match_options,
)
from .resolver import CatalogueResolver, FrameInput
from .results import (
    PMATCH_COLUMN,
    RIGHT_SUFFIX,
    filter_pairs,
    pair_columns,
    result_names,
)
from .scoring import background_reach_arcsec, in_whole_cells
from .sources import CatalogueSource, is_remote_hats_uri
from .tap import run_queries

logger = logging.getLogger(__name__)

# Defaults shared with the CLI for the engine='ray-union' route (mirror + plan).
DEFAULT_SYNC_WORKERS = 8
DEFAULT_HATS_THRESHOLD = 100_000
DEFAULT_RADIUS_ARCSEC = 1.0


# Per-catalogue resolver overrides: the source options of the one side-option
# table, plus the TAP endpoint for ad-hoc table ids.
_SIDE_OVERRIDE_KEYS = (*SIDE_SOURCE_OPTIONS, "endpoint")


def _side_overrides(params: dict[str, Any], side: int) -> dict[str, Any]:
    """Extract ``--<key>-<side>`` params as ``{key: value}`` for one catalogue."""
    suffix = f"_{side}"
    out: dict[str, Any] = {"endpoint": params["endpoint"]} if params.get("endpoint") else {}
    for key, value in params.items():
        if (
            key.endswith(suffix)
            and key[: -len(suffix)] in _SIDE_OVERRIDE_KEYS
            and value is not None
        ):
            out[key[: -len(suffix)]] = value
    return out


def _multi_features(
    catalogues: list[Any], params: dict[str, Any], *, matches: str, keep_rows: str
) -> dict[str, Any]:
    """The capability features of a multi-catalogue request.

    ``matches`` and ``keep_rows`` are the path's defaults when they are unset.
    Building the request also validates every match option.
    """
    req = MatchRequest._from_checked_params(
        catalogues[0],
        catalogues[1],
        **{
            **params,
            "matches": params.get("matches") or matches,
            "keep_rows": params.get("keep_rows") or keep_rows,
        },
    )
    columns = any(params.get(f"columns_{side}") for side in range(1, len(catalogues) + 1))
    return capabilities.request_features(req, columns=columns)


def _on_disk(catalogue: Any) -> bool:
    return isinstance(catalogue, CatalogueSource) and catalogue._frame is None


def _ray_union_takes(
    catalogues: list[Any],
    output_file: str | Path | None,
    params: dict[str, Any],
    *,
    union_match: bool,
) -> bool:
    """Whether ``engine='ray'`` runs a multi-catalogue request as ``ray-union``.

    A full-outer join of files written to a HATS (or ``vos:``) output runs
    the distributed union when it honours the whole request, ``matches="all"``
    included; otherwise the sequential path runs, with the in-memory Ray
    engine for each step.
    """
    return (
        (union_match or params.get("keep_rows") == "all-sources")
        and output_file is not None
        and (str(output_file).endswith(".hats") or str(output_file).startswith("vos:"))
        and all(isinstance(c, (str, Path)) or _on_disk(c) for c in catalogues)
        and capabilities.first_gap(
            "ray-union",
            _multi_features(catalogues, params, matches="best", keep_rows="all-sources"),
        )
        is None
    )


def _check_ray_output(output_file: str | Path, engine: str) -> None:
    """Refuse an output that cannot be the HATS directory ``engine`` writes."""
    suffix = io_utils.file_suffix(output_file)
    if suffix != ".hats" and suffix in io_utils.SUPPORTED_SUFFIXES:
        raise OptionError(
            f"engine='{engine}' writes a HATS directory, not a {suffix} file: name the output "
            "'<name>.hats', then turn it into one file with `xmatcher convert`."
        )
    if not str(output_file).startswith("vos:") and io_utils.output_path(output_file).is_file():
        raise InputError(
            f"Output '{output_file}' is a file, and engine='{engine}' writes a HATS directory: "
            "choose another output."
        )


def _check_sources(
    sources: list[CatalogueSource],
    *,
    output_file: str | Path | None,
    region: bool,
    endpoint: str | None,
    target_epoch: float | None = None,
    id_join: bool = False,
    pairwise_epochs: bool = False,
) -> None:
    """Refuse resolved catalogues that cannot be matched together with these options.

    Their frames, units and epochs must agree; an option for remote tables
    needs one; and the output must not be one of the inputs.
    """
    _validate_coordinate_frames(
        sources, target_epoch=target_epoch, id_join=id_join, pairwise_epochs=pairwise_epochs
    )
    if not any(src.access_method in ("tap", "cds_xmatch") for src in sources):
        if region:
            raise OptionError(
                "cone_ra_deg, cone_dec_deg and cone_radius_deg select the rows downloaded of a "
                "remote table, and no catalogue here is one: every row of these would be "
                "matched. Cut the inputs to the region first."
            )
        if endpoint:
            raise OptionError(
                f"endpoint={endpoint!r} has no effect here: it is where a table that is no file "
                "and no configured catalogue is looked up, and no catalogue here is one."
            )
    if output_file is None or str(output_file).startswith("vos:"):
        return
    out = io_utils.output_path(output_file)
    for number_, src in enumerate(sources, start=1):
        if src.path is not None and out.exists() and src.path.exists() and out.samefile(src.path):
            raise OptionError(
                f"The output '{output_file}' is catalogue {number_}: the match would replace it. "
                "Name another output."
            )


def _check_ray_inputs(
    sources: list[CatalogueSource],
    engine: str,
    needed: Callable[[CatalogueSource, int], Iterable[str]],
) -> None:
    """Check the inputs of a distributed match before any is mirrored.

    ``needed`` gives the columns the engine reads of a catalogue. A remote
    catalogue's own columns are known once it is mirrored: the planner checks
    those.
    """
    from .ray_union import check_columns  # noqa: PLC0415

    for side, src in enumerate(sources, start=1):
        if src.is_local and src.path is None:
            raise InputError(
                f"engine='{engine}' reads files, and catalogue {side} ('{src.name}') is an "
                "in-memory table: write it to Parquet and give its path."
            )
        ra, dec = src.ra_column, src.dec_column
        local = src.is_local or (
            src.access_method == "hats" and not is_remote_hats_uri(src.access_identifier)
        )
        if local:
            ra, dec = _position_columns(src)
        src = replace(src, ra_column=ra, dec_column=dec)
        columns = needed(src, side)
        if local:
            check_columns(src, side, _source_columns(src), columns)


# Keywords N-way association reads besides the per-catalogue ones; values
# that leave an option at its default are not a request.
_NWAY_PARAMS = frozenset(
    {
        "radius_arcsec",
        "prior_columns",
        "matches",
        "lr_magnitude_column",
        "lr_primary_magnitude_column",
        "lr_counterpart_fraction",
        "engine",
        "require_motion",
        "target_epoch",
        "pm_prior",
        "pm_prior_magnitude_column",
        "cone_ra_deg",
        "cone_dec_deg",
        "cone_radius_deg",
        "endpoint",
        "hats_split_rows",
    }
)
# Keywords friends-of-friends matching reads besides the per-catalogue ones.
_FOF_PARAMS = frozenset(
    {
        "radius_arcsec",
        "match_method",
        "max_normalized_offset",
        "engine",
        "matches",
        "require_motion",
        "target_epoch",
        "pm_prior",
        "pm_prior_magnitude_column",
        "cone_ra_deg",
        "cone_dec_deg",
        "cone_radius_deg",
        "endpoint",
        "hats_split_rows",
        # Refused with their reason by the capability table.
        "pairwise_epochs",
        "diagnostics",
    }
)

# Keywords the anchored match reads besides the per-catalogue ones.
_ANCHOR_PARAMS = frozenset(
    {
        "radius_arcsec",
        "target_epoch",
        "require_motion",
        "no_sync",
        "force_sync",
        "sync_workers",
        "rate_limit_rps",
        "fresh_after",
        "cache_root",
        "min_free_gib",
        "task_rows",
        "chunk_memory_gib",
        "anchor_id_name",
        "anchor_partitions",
        "read_threads",
        "task_memory_scale",
    }
)


def _unhonoured_params(params: dict[str, Any], honoured: frozenset[str]) -> list[str]:
    """Keywords set to a value although the method does not read them."""
    out = []
    for key, value in params.items():
        side = key.rpartition("_")
        per_catalogue = side[0] in _SIDE_OVERRIDE_KEYS or side[0] in honoured
        if key in honoured or (side[2].isdigit() and per_catalogue):
            continue
        if (
            value is None
            or value is False
            or (isinstance(value, (str, list, tuple, dict)) and not value)
        ):
            continue
        if key in MATCH_OPTIONS and value == MATCH_OPTIONS[key][1]:
            continue
        out.append(key)
    return out


# Remote downloads around a local catalogue: a footprint wider than
# _SHARD_ABOVE_DEG is split into at most _MAX_REMOTE_CONES cones around groups
# of nearby local sources, when they cover less than half the single cone.
_SHARD_ABOVE_DEG = 1.0
_MAX_REMOTE_CONES = 32
_REMOTE_CONES_AT_ONCE = 4  # queries of one download the archive runs side by side
# Each shard keeps the rows within its radius minus _CONE_PAD_DEG, and its
# radius exceeds what its sources need by twice that, so a row on the server's
# cone boundary is never the only copy of a row a match needs.
_CONE_PAD_DEG = 1e-5


# Bounds on how far a row can move between its catalogue epoch and the epoch
# it is compared at: the largest proper motion of any known star (Barnard's
# star, 10.39"/yr) and the largest parallax (Proxima Centauri, 0.77").
_MAX_PROPER_MOTION_ARCSEC_YR = 10.4
_MAX_PARALLAX_ARCSEC = 0.8


def _epochs_move_pairs(src: CatalogueSource, spec: MatchSpec) -> bool:
    """Whether the epochs of ``src`` change how far apart a match finds its pairs."""
    return spec.pairwise_epochs or (
        spec.target_epoch is not None and bool(src.pm_ra_column and src.pm_dec_column)
    )


def _motion_halo_arcsec(
    remote: CatalogueSource, local: CatalogueSource, local_frame, spec: MatchSpec
) -> float:
    """How far a local-remote pair can drift apart over the epochs a match compares.

    The epochs are ``target_epoch`` and each side's catalogue ``epoch`` or,
    for the local side, the range of its ``epoch_column``; at a target epoch,
    those of a side without proper motions do not count, as it stands still.
    A remote catalogue that dates each row stands for its declared ``epoch``,
    which :func:`_check_remote_epochs` verifies on the rows downloaded. A
    remote that dates each row with no declared epoch, or a moving side with
    no epoch, needs an explicit region.
    """
    epochs = [] if spec.target_epoch is None else [float(spec.target_epoch)]
    moving = 0
    for src, frame in ((remote, None), (local, local_frame)):
        if not _epochs_move_pairs(src, spec):
            continue
        if src.pm_ra_column and src.pm_dec_column:
            moving += 1
        if src.epoch_column and frame is not None and src is local:
            expr = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
            span = frame.select(expr.min().alias("lo"), expr.max().alias("hi"))
            span = span.collect() if isinstance(span, pl.LazyFrame) else span
            epochs += [v for v in span.row(0) if v is not None and math.isfinite(v)]
        elif src.epoch_column and src.epoch is None:
            raise CrossMatchError(
                f"Remote catalogue '{src.name}' dates each row ({src.epoch_column}), so the "
                "span of epochs to match over is unknown before the download: give an "
                f"explicit region (cone_ra_deg, cone_dec_deg, cone_radius_deg), or store a local copy first "
                f"(xmatcher sync {src.name})."
            )
        elif src.epoch is not None:
            epochs.append(float(src.epoch))
        elif src.pm_ra_column and src.pm_dec_column:
            raise CrossMatchError(
                f"Catalogue '{src.name}' has proper motions but no epoch: set its epoch, "
                "or give an explicit region (cone_ra_deg, cone_dec_deg, cone_radius_deg)."
            )
    span_yr = max(epochs) - min(epochs) if epochs else 0.0
    parallax = _MAX_PARALLAX_ARCSEC if spec.pairwise_epochs else 0.0
    return moving * (_MAX_PROPER_MOTION_ARCSEC_YR * span_yr + parallax)


def _check_remote_epochs(df: pl.DataFrame, src: CatalogueSource) -> None:
    """Rows of a remote that dates each row must be at its declared epoch.

    The automatic region around the local sources assumed them to be
    (:func:`_motion_halo_arcsec`); rows at other epochs mean it may be too
    small.
    """
    if not src.epoch_column or src.epoch is None or src.epoch_column not in df.columns:
        return
    expr = epoch_jyear_expr(pl.col(src.epoch_column).cast(pl.Float64), src.epoch_unit)
    lo, hi = df.select(expr.min().alias("lo"), expr.max().alias("hi")).row(0)
    if lo is None:
        return
    if max(abs(lo - src.epoch), abs(hi - src.epoch)) > 1e-3:
        raise CrossMatchError(
            f"Remote catalogue '{src.name}' dates its rows {lo:.3f} to {hi:.3f} "
            f"({src.epoch_column}), not at its declared epoch {src.epoch}: the region "
            "derived around the local sources may miss rows that move into the match. "
            "Give an explicit region (cone_ra_deg, cone_dec_deg, cone_radius_deg) wide enough for the motion, "
            f"or store a local copy first (xmatcher sync {src.name})."
        )


def _cap_area(radius_deg: float) -> float:
    return 2.0 * math.pi * (1.0 - math.cos(math.radians(min(radius_deg, 180.0))))


def _remote_regions(
    ra: np.ndarray, dec: np.ndarray, radius_arcsec: float
) -> list[tuple[float, float, float]]:
    """Cones ``(cone_ra_deg, cone_dec_deg, cone_radius_deg)`` covering every local source plus the match radius.

    One bounding cone, or up to :data:`_MAX_REMOTE_CONES` cones around
    groups of sources: the cells of a 3-D grid on the unit sphere, refined
    (cell size halved) as long as each refinement halves the area to
    download. A sparse all-sky target list no longer downloads the whole sky,
    and a few compact groups take one query each.
    """
    halo = radius_arcsec / 3600.0 + 2.0 * _CONE_PAD_DEG

    def cone(rows: np.ndarray) -> tuple[float, float, float]:
        extent = sky_extent(ra[rows], dec[rows])
        assert extent is not None
        return (
            extent["ra_center_deg"],
            extent["dec_center_deg"],
            min(180.0, extent["radius_deg"] + halo),
        )

    best = [cone(np.arange(ra.size))]
    if best[0][2] <= _SHARD_ABOVE_DEG:
        return best
    best_area = _cap_area(best[0][2])
    phi, theta = np.radians(ra), np.radians(dec)
    xyz = np.stack(
        [np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)], axis=1
    )
    for step in 2.0 ** -np.arange(-1, 12):
        _, groups = np.unique(np.floor(xyz / step).astype(np.int64), axis=0, return_inverse=True)
        n_groups = int(groups.max()) + 1
        if n_groups > _MAX_REMOTE_CONES:
            break
        cones = [cone(np.flatnonzero(groups == g)) for g in range(n_groups)]
        area = sum(_cap_area(r) for _, _, r in cones)
        if area < 0.5 * best_area:
            best, best_area = cones, area
        elif len(best) > 1:
            break
    return best


def _in_cone(
    df: pl.DataFrame, src: CatalogueSource, region: tuple[float, float, float], pad: float
):
    """Rows of ``df`` within ``region``'s radius minus ``pad`` (boolean array)."""
    ra0, dec0, radius = (math.radians(v) for v in region)
    ra = np.radians(df[src.ra_column].cast(pl.Float64).to_numpy())
    dec = np.radians(df[src.dec_column].cast(pl.Float64).to_numpy())
    # Haversine: accurate at the small separations near a cone's edge.
    h = (
        np.sin((dec - dec0) / 2.0) ** 2
        + np.cos(dec) * math.cos(dec0) * np.sin((ra - ra0) / 2.0) ** 2
    )
    sep = 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))
    return sep <= radius - math.radians(pad)


def _merge_cones(
    parts: list[pl.DataFrame], src: CatalogueSource, regions: list[tuple[float, float, float]]
) -> pl.DataFrame:
    """One copy of every row: each row belongs to the first cone whose core holds it."""
    kept = []
    for k, (part, region) in enumerate(zip(parts, regions, strict=True)):
        keep = _in_cone(part, src, region, _CONE_PAD_DEG)
        for earlier in regions[:k]:
            keep &= ~_in_cone(part, src, earlier, _CONE_PAD_DEG)
        kept.append(part.filter(pl.Series(keep, dtype=pl.Boolean)))
    # A cone without rows may not know the columns (VizieR sends no table).
    return pl.concat([part for part in kept if part.height] or kept[:1], how="vertical_relaxed")


# Joins that keep rows without a catalogue-1 match, whose catalogue-1
# position is therefore null.
_JOINS_WITH_LEFT_ONLY_ROWS = frozenset({"all-sources", "all-from-1", "unmatched-1"})
_JOINS_WITH_RIGHT_ONLY_ROWS = frozenset({"all-sources", "all-from-2", "unmatched-2"})


def _project(
    lf: pl.LazyFrame,
    src: CatalogueSource,
    columns: list[str] | None,
    spec: MatchSpec,
    *,
    number: int,
    keep: Iterable[str] = (),
) -> pl.LazyFrame:
    """Select the requested ``columns`` of catalogue ``number`` and every column the match reads.

    The selection is lazy, so a Parquet or CSV scan reads only those columns.
    Requested names absent from the data are an error.
    """
    if not columns:
        return lf
    names = lf.collect_schema().names()
    missing = [name for name in columns if name not in names]
    if missing:
        raise InputError(
            f"columns_{number} names columns not in '{src.name}': {', '.join(missing)}",
            source=src.name,
        )
    wanted = {*columns, *match_columns(src, spec, side=min(number, 2) - 1), *keep}
    if spec.pm_prior_magnitude_column:
        wanted.add(spec.pm_prior_magnitude_column)
    return lf.select([name for name in names if name in wanted])


def _position_columns(src: CatalogueSource) -> tuple[str, str]:
    """The RA/Dec column names of ``src``'s rows.

    A local HATS tree resolves without explicit column names; its properties
    (``hats_col_ra``/``hats_col_dec``) name them.
    """
    if src.ra_column and src.dec_column:
        return src.ra_column, src.dec_column
    if src.access_method == "hats":
        try:
            from .hats_native import _hats_root, _ra_dec_columns  # noqa: PLC0415

            return _ra_dec_columns(src, _hats_root(src))
        except (CrossMatchError, OSError):
            pass
    return src.ra_column or "ra", src.dec_column or "dec"


def _with_position_columns(src: CatalogueSource) -> CatalogueSource:
    """``src`` with the RA/Dec columns of a HATS tree named."""
    if src.is_local:
        return src
    ra, dec = _position_columns(src)
    return replace(src, ra_column=ra, dec_column=dec)


def _is_hats_output(output_file: str | Path) -> bool:
    return Path(str(output_file).rstrip("/")).suffix.lower() == ".hats"


def _require_positions_everywhere(sources: Iterable[CatalogueSource]) -> None:
    """Refuse, before the match, a row without a position that a HATS output would keep."""
    for src in sources:
        if not src.is_local or src.access_method == "hats":
            continue  # every row of a HATS tree has a position
        names = _position_columns(src)
        if not {*names} <= {*_source_columns(src)}:
            continue  # the match names the columns it cannot find
        coordinates = [pl.col(name) for name in names]
        missing = pl.any_horizontal(
            coordinate.is_null() | coordinate.cast(pl.Float64, strict=False).is_nan()
            for coordinate in coordinates
        )
        count = src.lazy().select(missing.sum()).collect(engine="streaming").item()
        if count:
            raise InputError(
                f"{count} row(s) of '{src.name}' have no position, and a HATS catalogue needs one for "
                "every row: filter them first, keep only the matched rows, or write a .parquet "
                "file.",
                source=src.name,
            )


def _source_columns(src: CatalogueSource) -> list[str]:
    """The columns of a local catalogue or HATS tree."""
    if src.is_local:
        return src.columns()
    from .hats_export import scan_hats  # noqa: PLC0415

    return scan_hats(src).collect_schema().names()


def _region_needed(src: CatalogueSource, names: Iterable[str] = ()) -> CrossMatchError:
    """The error of a remote ``src`` that no region or local row says where to read."""
    empty = ", ".join(names)
    return CrossMatchError(
        f"Downloading remote catalogue '{src.name}' needs a region: "
        + (
            f"'{empty}' has no rows with a position."
            if empty
            else "give cone_ra_deg, cone_dec_deg and cone_radius_deg."
        )
    )


def _around(sources: Sequence[CatalogueSource], *, every: bool) -> list[CatalogueSource]:
    """The local catalogues whose rows say where to download the remote ones.

    Catalogue 1 when it is local, else the local ones; ``every`` local one for a union.
    """
    local = [src for src in sources if src.is_local or src.access_method == "hats"]
    return local if every or sources[0] not in local else local[:1]


def _regions_around(
    src: CatalogueSource, spec: MatchSpec, around: Iterable[CatalogueSource], *, footprint: bool
) -> list[tuple[float, float, float]]:
    """The cones of ``src`` a match with the sources ``around`` can reach."""
    regions: list[tuple[float, float, float]] = []
    names = []
    for local in around:
        names.append(local.name)
        ra_column, dec_column = _position_columns(local)
        if local.is_local:
            rows = local.lazy()
        else:
            from .hats_export import scan_hats  # noqa: PLC0415

            rows = scan_hats(local)
        ra, dec = (
            np.asarray(values, dtype=float) for values in coord_arrays(rows, ra_column, dec_column)
        )
        placed = np.isfinite(ra) & np.isfinite(dec)
        if not placed.any():
            continue
        require_finite_coordinates(
            ra[placed], dec[placed], label=f"catalogue '{local.name}'", rows=np.flatnonzero(placed)
        )
        # radius_arcsec caps every matcher's pair separation (scaled-positional-errors and
        # error-ellipse included); scores that measure the background read farther, and
        # epoch matching adds how far rows can move.
        halo = background_reach_arcsec(spec, footprint=footprint)
        if spec.target_epoch is not None or spec.pairwise_epochs:
            halo += _motion_halo_arcsec(src, local, rows, spec)
        regions += _remote_regions(ra[placed], dec[placed], halo)
    if not regions:
        raise _region_needed(src, names)
    return regions


def _angsep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """Great-circle separation in degrees."""
    d1, d2 = np.radians((dec1, dec2))
    h = (
        np.sin(np.radians(dec1 - dec2) / 2.0) ** 2
        + np.cos(d1) * np.cos(d2) * np.sin(np.radians(ra1 - ra2) / 2.0) ** 2
    )
    return float(np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))))


def _cone_filter_frame[Frame: (pl.DataFrame, pl.LazyFrame)](
    frame: Frame,
    ra_col: str,
    dec_col: str,
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
) -> Frame:
    """Keep rows within ``radius_deg`` of the cone centre (vectorised polars).

    The pixel-level cone test in :func:`_try_mirrored_cone` is deliberately
    over-inclusive; this exact radial filter runs over the concatenated
    partitions (with a tiny float epsilon).
    """
    dec_r = np.radians(dec_deg)
    dec_expr = pl.col(dec_col).cast(pl.Float64)
    ra_expr = pl.col(ra_col).cast(pl.Float64)
    haversine = ((dec_expr - dec_deg).radians() / 2.0).sin().pow(
        2
    ) + dec_expr.radians().cos() * np.cos(dec_r) * ((ra_expr - ra_deg).radians() / 2.0).sin().pow(2)
    dist = 2.0 * haversine.clip(0.0, 1.0).sqrt().arcsin()
    return frame.filter(dist <= np.nextafter(np.radians(radius_deg), np.inf))


def _try_mirrored_cone(
    src: CatalogueSource,
    columns: list[str] | None,
    ra: float,
    dec: float,
    radius_deg: float,
) -> pl.DataFrame | None:
    """Serve a cone download from the mirrored HATS cache copy, when present.

    Returns a DataFrame when a mirror exists, is on local storage, and holds
    every requested column; ``None`` falls back to the live remote (no
    mirror, missing columns — e.g. target-epoch motion columns — or an
    unreadable local copy).  When ``columns`` is ``None`` (plain sky match,
    TAP ``SELECT *``) the mirror's own column set is served.
    """
    if src.access_method not in ("tap", "hats"):
        return None
    try:
        from .mirror import locate_mirrored
        from .storage import all_cache_roots

        # A vos: replica would be probed over the network for each cone.
        local = [r for r in all_cache_roots(src.cache_config) if not r.startswith("vos:")]
        root, rel = locate_mirrored(src, cache_roots=local)
    except CrossMatchError:
        return None  # not mirrored: download
    if str(root).startswith("vos:") or not Path(root).is_dir():
        return None  # vos: roots need staging; the ray-union engine owns those
    try:
        from .hats_native import _is_ring, _ra_dec_columns, list_hats_pixels
        from .hats_properties import _pixel_parquet_files
        from .healpix import ring_to_nested
        from .ray_union import _pixel_center_deg, _pixel_diagonal_deg

        hats_dir = Path(root) / rel
        partitions = [
            (order, pix, _pixel_parquet_files(path))
            for order, pix, path in list_hats_pixels(hats_dir)
        ]
        first_files = next((files for _, _, files in partitions if files), None)
        if first_files is None:
            return None
        schema = set(io_utils.parquet_schema(first_files[0]).names())
        want = set(columns) if columns else schema
        if not want.issubset(schema):
            return None
        ra_col, dec_col = _ra_dec_columns(src, hats_dir)
        if ra_col not in schema or dec_col not in schema:
            return None
        lazy_parts: list[pl.LazyFrame] = []
        numbers = [pix for _, pix, _ in partitions]
        if _is_ring(hats_dir):
            numbers = ring_to_nested([order for order, _, _ in partitions], numbers)
        for (order, _, files), pix in zip(partitions, numbers, strict=True):
            cen_ra, cen_dec = _pixel_center_deg(order, pix)
            if _angsep_deg(cen_ra, cen_dec, ra, dec) > radius_deg + _pixel_diagonal_deg(order, pix):
                continue
            if files:
                lazy_parts.append(pl.scan_parquet(files, glob=False))
        if not lazy_parts:
            return pl.scan_parquet(first_files, glob=False).head(0).collect()
        rows = pl.concat(lazy_parts, how="vertical")
        rows = _cone_filter_frame(rows, ra_col, dec_col, ra, dec, radius_deg)
        if columns:
            rows = rows.select([name for name in rows.collect_schema().names() if name in want])
        out = rows.collect()
        logger.info(
            "served cone for '%s' from the mirrored HATS cache (%d rows)", src.name, out.height
        )
        return out
    except Exception as exc:  # corrupted/incomplete cache -> live remote
        logger.warning(
            "mirrored HATS copy of '%s' unreadable (%s); falling back to the remote",
            src.name,
            exc,
        )
        return None


def _service_side_match(req: MatchRequest, path: str, *, report: bool = False) -> bool:
    """Whether the remote service can run ``req`` itself.

    ``path`` is ``"cds-server"`` (CDS XMatch) or ``"tap-server"`` (a TAP
    self-join): the capability matrix decides.  An explicit local engine
    always downloads the rows.  With ``report`` a request the service cannot
    honour is logged before the rows are downloaded instead.
    """
    if req.engine not in (None, "auto"):
        return False
    features = capabilities.request_features(req)
    if report:
        return not capabilities.reroutes(path, features)
    return capabilities.first_gap(path, features) is None


def _tap_self_join(
    src1: CatalogueSource, src2: CatalogueSource, req: MatchRequest, *, report: bool = False
) -> bool:
    """Whether ``req`` on two remote sources runs as one join on their shared TAP service."""
    return (
        src1.access_method == "tap"
        and src2.access_method == "tap"
        and src1.tap_url == src2.tap_url
        and _service_side_match(req, "tap-server", report=report)
    )


class CrossMatch:
    """Crossmatch entry point.

    Its catalogue configuration and input resolution are :attr:`catalogues`,
    a :class:`~xmatcher.resolver.CatalogueResolver`.
    """

    def __init__(
        self,
        config_file: str | Path | None = None,
        *,
        stilts_cmd_base: str | None = None,
        java_opts: str | None = None,
        tmpdir: str | None = None,
        endpoint: str | None = None,
    ):
        """Load ``config_file`` (default: bundled ``xmatcher.yaml`` plus the overlays).

        ``stilts_cmd_base``, ``java_opts`` and ``tmpdir`` override the
        ``stilts_config`` block; ``endpoint`` is the default TAP endpoint for
        ad-hoc table ids that name none.
        """
        self.catalogues = CatalogueResolver(config_file, endpoint=endpoint)
        stilts_config = self.catalogues.config.get("stilts_config", {})
        self.stilts_cmd_base = stilts_cmd_base or stilts_config.get("stilts_cmd_base")
        self.stilts_java_opts = java_opts or stilts_config.get("java_opts")
        self.stilts_tmpdir = tmpdir or stilts_config.get("tmpdir")
        self.last_spill_stats: dict[str, int] | None = None
        logger.info("CrossMatch initialised from %s", self.catalogues.config_file)

    def _auth_session(self, src: CatalogueSource) -> Any | None:
        """The credentials of the archive that serves ``src``, if any are set."""
        return self.catalogues.auth_config.get_auth_session(src.archive) if src.archive else None

    def close(self) -> None:
        """Close the archive sessions' pooled connections."""
        self.catalogues.close()

    def __enter__(self) -> "CrossMatch":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------------------- execution
    @overload
    def crossmatch(
        self,
        catalogue_1: FrameInput,
        catalogue_2: FrameInput,
        output_file: None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame: ...

    @overload
    def crossmatch(
        self,
        catalogue_1: FrameInput,
        catalogue_2: FrameInput,
        output_file: str | Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None: ...

    @takes_match_options()
    def crossmatch(
        self,
        catalogue_1: FrameInput,
        catalogue_2: FrameInput,
        output_file: str | Path | None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Match two catalogues on the sky, or by identifier.

        Each catalogue is a file (Parquet, CSV, FITS or a HATS directory), a
        Polars, pandas or astropy table, the name of a configured catalogue
        (``"gaia"``) or an identifier (``"vizier:II/349/ps1"``). A remote
        catalogue is downloaded around the sources of the other one, or over
        the cone ``cone_ra_deg``, ``cone_dec_deg``, ``cone_radius_deg``.

        Returns the matched rows, or ``None`` once they are written to
        ``output_file``. The rows hold the columns of both catalogues (those of
        catalogue 2 that repeat a name get ``_2``) and ``sep_arcsec``.

        The options are those of ``xmatcher match``, with underscores. The
        main ones:

        ``radius_arcsec``
            Largest separation of a pair, in arcseconds.
        ``match_method``
            ``"angular-separation"``, ``"scaled-positional-errors"``,
            ``"error-ellipse"``, ``"likelihood-ratio"``, ``"ml"``, ``"xgb"``,
            ``"auf"`` or ``"macauff"``.
        ``matches``
            ``"best"`` counterpart of each source of catalogue 1, ``"all"``
            within the radius, ``"unique"`` (one to one) or ``"mutual"``.
        ``keep_rows``
            ``"matched"``, ``"all-sources"``, ``"all-from-1"``,
            ``"all-from-2"``, ``"unmatched-1"`` or ``"unmatched-2"``.
        ``target_epoch``
            Julian year to move sources with proper motions to.
        ``id_join``
            Match equal identifiers, not positions.

        Settings of one catalogue end in its number: ``ra_column_1``,
        ``id_column_2``, ``epoch_2``, ``columns_1``.

        ``progress_cb`` is called with a line of text as the match goes on.

        >>> pairs = CrossMatch().crossmatch("targets.csv", "gaia", radius_arcsec=1.0)
        """
        check_match_params(params, method="crossmatch", n_catalogues=2, output_file=output_file)
        engine_choice = (params.get("engine") or "auto").lower()
        capabilities.require_read(engine_choice, params)
        if engine_choice == "ray-union":
            # the distributed N-way join *is* the union engine: two inputs go
            # through the same full-outer-join pipeline as any N
            return self.union_match(
                [catalogue_1, catalogue_2],
                output_file=output_file,
                progress_cb=progress_cb,
                **params,
            )
        if engine_choice == "ray-anchor":
            self.anchor_match(
                [catalogue_1, catalogue_2],
                output_file=output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None
        req = MatchRequest._from_checked_params(
            catalogue_1,
            catalogue_2,
            output_file=output_file,
            **params,
        )
        hats_split_rows = params.pop("hats_split_rows", 100_000)
        return self.crossmatch_request(
            req, hats_split_rows=hats_split_rows, progress_cb=progress_cb
        )

    @overload
    def crossmatch_multi(
        self,
        catalogues: list[FrameInput],
        output_file: None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame: ...

    @overload
    def crossmatch_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None: ...

    @takes_match_options()
    def crossmatch_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Run an N-catalogue crossmatch using sequential pairwise matching.

        Catalogue 1 and 2 are matched first; the result is then matched against
        catalogue 3, then catalogue 4, and so on.  All pairwise steps share the
        same ``MatchSpec`` derived from ``**params``.

        The first catalogue's RA/Dec columns are used as the spatial reference
        throughout the chain.  Column-name collisions on each successive right
        side are disambiguated with ``_2``, ``_3``, … suffixes, and
        ``sep_arcsec_<k>`` is the separation of catalogue ``k``'s member.

        A remote first catalogue is downloaded over ``cone_ra_deg``, ``cone_dec_deg``
        and ``cone_radius_deg`` from ``params``; later remote catalogues are downloaded
        around the first catalogue's sources, or over that region when given.
        """
        check_match_params(
            params, method="crossmatch_multi", n_catalogues=len(catalogues), output_file=output_file
        )
        return self._multi_match_impl(catalogues, output_file, progress_cb=progress_cb, **params)

    @overload
    def union_match(
        self,
        catalogues: list[FrameInput],
        output_file: None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame: ...

    @overload
    def union_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None: ...

    @takes_match_options(keep_rows="all-sources")
    def union_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Build a master union catalogue via sequential full outer joins.

        Every catalogue's measurements are preserved — unmatched sources from
        any catalogue appear in the output with nulls for the other catalogues'
        columns. This is the core primitive for building a "gigantic union
        catalogue of all measurements of all sources on the sky."

        Unlike :meth:`crossmatch_multi` (which defaults to inner joins and
        progressively filters), this method uses ``keep_rows="all-sources"`` (full
        outer) at every step, so rows from *every* catalogue survive even if
        they have no positional counterpart in any other catalogue.

        A ``_src_cats`` column is added identifying which catalogue(s)
        contributed to each row (a bitmask string like ``"1+2"``, ``"1+2+3"``,
        ``"3"`` for unmatched).  ``sep_arcsec_<k>`` is the separation of
        catalogue ``k``'s member from the row's position (``sep_arcsec`` in a
        union of two), null where there is no match.

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).
        output_file : str or Path, optional
            Stream final result to file.
        **params
            Same as :meth:`crossmatch` (``radius_arcsec``, ``match_method``,
            ``engine``, ``cone_ra_deg``/``cone_dec_deg``/``cone_radius_deg``, …).

        Returns
        -------
        pl.DataFrame, or None with ``output_file``
            Master union catalogue with columns from all inputs plus
            ``_src_cats`` and the separations.

        Examples
        --------
        >>> cm = CrossMatch()
        >>> master = cm.union_match(
        ...     ["gaia", "allwise_dl", "twomass.csv"],
        ...     cone_ra_deg=180, cone_dec_deg=-30, cone_radius_deg=0.01, radius_arcsec=1.5,
        ... )
        >>> # Every row has: cat-1 cols (Gaia), cat-2 cols (_2 suffix),
        >>> # cat-3 cols (_3 suffix), _src_cats, sep_arcsec_2, sep_arcsec_3
        >>> print(master["_src_cats"].value_counts())

        Notes
        -----
        When every catalogue is a remote survey and no ``cone_ra_deg``/``cone_dec_deg``/
        ``cone_radius_deg`` is given, :meth:`union_match` auto-routes to
        ``engine='ray-union'``: the full tables are mirrored and joined
        sky-wide (an ``output_file`` is required), with every counterpart
        within the radius (``matches="all"``). A region or an explicit
        ``engine`` keeps the sequential in-process path.
        """
        check_match_params(
            params, method="union_match", n_catalogues=len(catalogues), output_file=output_file
        )
        if output_file is not None and params.get("engine") != "ray-union":
            from .convert import detect_format  # noqa: PLC0415

            # What stands there is checked once the engine is known: ray-union resumes its own.
            detect_format(output_file, output=True)
        union_params = dict(params)
        keep_rows = params.get("keep_rows")
        if keep_rows is not None and keep_rows != "all-sources":
            raise OptionError(
                "union_match keeps every source: keep_rows can only be 'all-sources'."
            )
        union_params["keep_rows"] = keep_rows or "all-sources"

        # Full-sky unions of N remote surveys: with no region the sequential
        # path has no local footprint to download around, so route all-remote
        # union requests to the distributed engine — it mirrors full tables
        # and needs no position. An explicit engine or any region keeps the
        # sequential in-process path.
        if len(catalogues) >= 2:
            try:
                all_remote = capabilities.remote_union(
                    (
                        self.catalogues.resolve_source(cat, _side_overrides(params, i), side=i)
                        for i, cat in enumerate(catalogues, start=1)
                    ),
                    params,
                )
            except CrossMatchError:
                all_remote = False
            if all_remote:
                if output_file is None:
                    raise CrossMatchError(
                        "Full-sky unions of remote surveys write the joined HATS catalogue "
                        "to disk; pass -o/--output <out>.hats and xmatcher will auto-route "
                        "to engine='ray-union'."
                    )
                logger.info(
                    "auto-routed %d remote surveys to engine='ray-union' "
                    "(no region given; full-sky union)",
                    len(catalogues),
                )
                if params.get("matches") is None:
                    logger.warning(
                        "A full-sky union of remote surveys keeps every counterpart within the "
                        "radius (matches='all'), so an ambiguous source has several rows. Give a "
                        "region to keep the best counterpart only."
                    )
                union_params["engine"] = "ray-union"
        return self._multi_match_impl(
            catalogues,
            output_file,
            progress_cb=progress_cb,
            union_match=True,
            **union_params,
        )

    @takes_match_options(_ANCHOR_PARAMS)
    def anchor_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Gaia-anchored master catalogue: one row per anchor source.

        The first catalogue is the anchor (typically Gaia DR3); every later
        catalogue contributes its best counterpart and an ambiguity block
        (``sep_arcsec``, ``sep_second``, ``n_within``, ``crowded``,
        ``pm_warn``, ``quality``).  Anchor rows are never dropped.

        This is a distributed HATS pipeline: inputs are mirrored on demand and
        the output is a HATS directory.  It requires an output path.
        """
        engine = str(params.get("engine") or "auto").lower()
        if engine not in ("auto", "ray-anchor"):
            raise OptionError(f"anchor_match runs with engine='ray-anchor', not {engine!r}.")
        check_match_params(
            params, method="anchor_match", n_catalogues=len(catalogues), output_file=output_file
        )
        self._multi_match_impl(
            catalogues,
            output_file,
            progress_cb=progress_cb,
            anchor_match=True,
            **params,
        )

    @overload
    def fof_match(
        self,
        catalogues: list[FrameInput],
        output_file: None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame: ...

    @overload
    def fof_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None: ...

    @takes_match_options(_FOF_PARAMS, matches="all")
    def fof_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        radius_arcsec: float = 1.0,
        hats_split_rows: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Friends-of-Friends transitive closure across all catalogues.

        Matches every pair of catalogues,
        then applies transitive closure: if source A matches B and B matches
        C (in different catalogues), {A, B, C} becomes a single **bundle** —
        one row in the output representing one physical object.

        Unlike :meth:`crossmatch_multi` (which chains pairwise inner joins
        and progressively filters) and :meth:`union_match` (which builds a
        giant table via outer joins), FoF builds a graph from all pairwise
        matches and collapses each connected component into one merged row.

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).  Catalogue 1
            selects the components retained in the output; each retained
            component contains at least one catalogue-1 source.
        output_file : str or Path, optional
            Write result to file.
        radius_arcsec : float
            Search radius for pairwise spatial matching.
        hats_split_rows : int
            Max rows per HEALPix pixel for .hats output.
        **params
            Passed through to :meth:`CatalogueResolver.resolve_source` and
            per-pair matching (``engine``, ``cone_ra_deg``, …).

        Returns
        -------
        pl.DataFrame or None
            One row per connected component (bundle).  Columns:

            * ``bundle_id`` — unique integer per bundle.
            * ``n_cats`` — how many catalogues contributed to this bundle.
            * ``_src_cats`` — e.g. ``"1+2+3"``.
            * Data columns of the first primary row in the bundle, unchanged.
            * Columns from other catalogues (collisions suffixed ``_<k>``):
              float columns are NaN-ignoring means, the catalogue's RA/Dec
              pair is a unit-vector mean, and every other column (integer
              IDs, strings, booleans) is the first member's value with its
              original dtype.
        """
        check_match_params(params, method="fof_match", n_catalogues=len(catalogues))
        check_split_rows(hats_split_rows, output_file)
        engine_choice = (params.get("engine") or "auto").lower()
        capabilities.require(
            "fof",
            {
                "matches": params.get("matches") or "all",
                "match_method": params.get("match_method") or "angular-separation",
            },
        )
        unused = _unhonoured_params(params, _FOF_PARAMS)
        if unused or engine_choice not in ("auto", "fast", "ray"):
            unused = unused or [f"engine={engine_choice!r}"]
            raise OptionError(
                f"fof_match does not use {', '.join(sorted(unused))}: it links every pair of "
                "sources within the radius (or error ellipses) of engine 'fast' or 'ray', and "
                "returns one row for each group that holds a source of catalogue 1"
            )
        if len(catalogues) < 2:
            raise CrossMatchError(
                "fof_match requires at least 2 catalogues, got %d" % len(catalogues),
            )
        if output_file:
            io_utils.check_output(output_file)

        # Resolve all sources (reuse shared multi-match plumbing).
        req = MatchRequest._from_checked_params(
            catalogues[0],
            catalogues[1],
            output_file=None,
            radius_arcsec=radius_arcsec,
            matches="all",  # FoF needs ALL candidates
            **{k: v for k, v in params.items() if k != "matches"},
        )

        sources: list[CatalogueSource] = []
        sources.append(self.catalogues.resolve_source(req.cat1, req.side1.as_dict(), side=1))
        sources.append(self.catalogues.resolve_source(req.cat2, req.side2.as_dict(), side=2))
        for i, cat_input in enumerate(catalogues[2:], start=3):
            sources.append(
                self.catalogues.resolve_source(cat_input, _side_overrides(params, i), side=i)
            )

        _check_sources(
            sources,
            output_file=output_file,
            region=req.cone_ra_deg is not None,
            endpoint=req.side1.endpoint,
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
        )

        n_total = len(sources)
        # A bundle can chain through any catalogue: remote rows near any of them count.
        sources = self._local_sources(
            sources, req, around_all=True, load_hats=True, progress_cb=progress_cb
        )

        frames = [s.lazy().collect() for s in sources]
        require_columns(
            (source, frame.columns, match_columns(source, req.spec, side=min(n, 1)))
            for n, (source, frame) in enumerate(zip(sources, frames, strict=True))
        )
        placed = [
            _positioned(frame, source, req.spec)
            for frame, source in zip(frames, sources, strict=True)
        ]
        # --- All cross-catalogue edges -----------------------------------
        # Node IDs: [0..N0) for cat0, [N0..N0+N1) for cat1, etc.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        offsets = [0]
        for f in frames:
            offsets.append(offsets[-1] + f.height)
        total_nodes = offsets[-1]

        # All cross-catalogue edges are needed for genuine transitive closure;
        # a row without a position has none and stays on its own.
        from .ray_engine import ray_zone_match

        p_ra_col = sources[0].ra_column or "ra"
        p_dec_col = sources[0].dec_column or "dec"

        edge_from: list[np.ndarray] = []
        edge_to: list[np.ndarray] = []
        for i in range(n_total - 1):
            for j in range(i + 1, n_total):
                (left, left_rows, left_src), (right, right_rows, right_src) = placed[i], placed[j]
                if left.height == 0 or right.height == 0:
                    continue
                find_pairs = ray_zone_match if engine_choice == "ray" else _local_match
                l_idx, r_idx, _ = find_pairs(left, right, left_src, right_src, req.spec)
                edge_from.append(offsets[i] + left_rows[l_idx])
                edge_to.append(offsets[j] + right_rows[r_idx])

        rows_from = np.concatenate(edge_from) if edge_from else np.zeros(0, dtype=np.int64)
        rows_to = np.concatenate(edge_to) if edge_to else np.zeros(0, dtype=np.int64)
        logger.info(
            "FoF: %d edges across %d catalogues (%d total nodes).",
            rows_from.size,
            n_total,
            total_nodes,
        )

        # --- Connected components ------------------------------------------
        # Labels are assigned in order of each component's lowest node, so the
        # bundle_id of a component is fixed by its first primary row.
        graph = coo_matrix(
            (np.ones(rows_from.size, dtype=np.int8), (rows_from, rows_to)),
            shape=(total_nodes, total_nodes),
        )
        n_components, component = connected_components(graph, directed=False)
        logger.info("FoF: %d connected components (bundles).", n_components)

        # --- Build output: one row per bundle ------------------------------
        # Columns keep their catalogue dtypes: integer, string and other
        # non-float columns take the first contributing row (an averaged or
        # float64-cast int64 ID such as a Gaia source_id would be corrupted);
        # float columns are NaN-ignoring means, and each catalogue's RA/Dec
        # pair is a unit-vector mean so bundles across RA=0/360 stay put, or
        # the position of its only member as it is.
        bundle = "_xmatcher_fof_bundle"
        added = ("bundle_id", "n_cats", "_src_cats")
        names, _ = result_names(frames[0].columns, [], added)
        p_ra_col, p_dec_col = names.get(p_ra_col, p_ra_col), names.get(p_dec_col, p_dec_col)
        primary = (
            frames[0]
            .rename(names)
            .with_columns(pl.Series(bundle, component[offsets[0] : offsets[1]], dtype=pl.Int64))
        )
        result = (
            primary.group_by(bundle, maintain_order=True)
            .agg(pl.all().first())
            .with_columns(pl.lit("1").alias("_src_cats"), pl.lit(1, dtype=pl.Int64).alias("n_cats"))
        )

        taken = {*result.columns, *added}
        for j in range(1, n_total):
            source = sources[j]
            _, renamed = result_names(taken, frames[j].columns, (), f"_{j + 1}")
            renames = {column: renamed.get(column, column) for column in frames[j].columns}
            taken.update(renames.values())
            members = frames[j].with_columns(
                pl.Series(bundle, component[offsets[j] : offsets[j + 1]], dtype=pl.Int64)
            )
            coords = {source.ra_column or "ra", source.dec_column or "dec"}
            if not coords <= set(members.columns):
                coords = set()
            aggregations = []
            for column, dtype in frames[j].schema.items():
                if column in coords:
                    continue
                expr = pl.col(column)
                if dtype.is_float():
                    expr = expr.fill_nan(None).mean().cast(dtype)
                else:
                    expr = expr.first()
                aggregations.append(expr.alias(renames[column]))
            if coords:
                ra_name, dec_name = source.ra_column or "ra", source.dec_column or "dec"
                ra_rad = pl.col(ra_name).cast(pl.Float64).radians()
                dec_rad = pl.col(dec_name).cast(pl.Float64).radians()
                aggregations.extend(
                    (
                        (dec_rad.cos() * ra_rad.cos()).mean().alias("_xmatcher_fof_x"),
                        (dec_rad.cos() * ra_rad.sin()).mean().alias("_xmatcher_fof_y"),
                        dec_rad.sin().mean().alias("_xmatcher_fof_z"),
                        (pl.len() == 1).alias("_xmatcher_fof_single"),
                        pl.col(ra_name).first().alias("_xmatcher_fof_ra"),
                        pl.col(dec_name).first().alias("_xmatcher_fof_dec"),
                    )
                )
            grouped = members.group_by(bundle, maintain_order=True).agg(aggregations)
            if coords:
                ra_out = (
                    pl.arctan2(pl.col("_xmatcher_fof_y"), pl.col("_xmatcher_fof_x")).degrees()
                    % 360.0
                )
                dec_out = pl.arctan2(
                    pl.col("_xmatcher_fof_z"),
                    (pl.col("_xmatcher_fof_x") ** 2 + pl.col("_xmatcher_fof_y") ** 2).sqrt(),
                ).degrees()
                single = pl.col("_xmatcher_fof_single")
                for mean, name, first in (
                    (ra_out, ra_name, "_xmatcher_fof_ra"),
                    (dec_out, dec_name, "_xmatcher_fof_dec"),
                ):
                    stored = frames[j].schema[name]
                    dtype = stored if stored.is_float() else pl.Float64()
                    position = pl.when(single).then(pl.col(first).cast(dtype))
                    grouped = grouped.with_columns(
                        position.otherwise(mean.cast(dtype)).alias(renames[name])
                    )
            grouped = grouped.select(bundle, *(renames[c] for c in frames[j].columns))
            joined = result.join(
                grouped.with_columns(pl.lit(True).alias("_xmatcher_fof_present")),
                on=bundle,
                how="left",
            )
            present = pl.col("_xmatcher_fof_present").fill_null(False)
            result = joined.with_columns(
                pl.when(present)
                .then(pl.col("_src_cats") + f"+{j + 1}")
                .otherwise(pl.col("_src_cats"))
                .alias("_src_cats"),
                (pl.col("n_cats") + present.cast(pl.Int64)).alias("n_cats"),
            ).drop("_xmatcher_fof_present")

        result = (
            result.sort(bundle)
            .rename({bundle: "bundle_id"})
            .select(
                "bundle_id", "n_cats", "_src_cats", pl.exclude("bundle_id", "n_cats", "_src_cats")
            )
        )

        if output_file:
            io_utils.write_frame(
                result,
                output_file,
                ra_column=p_ra_col,
                dec_column=p_dec_col,
                hats_split_rows=hats_split_rows,
                epoch=sources[0].epoch,
            )
            return None
        return result

    # ------------------------------------------------------------------ #
    # Shared multi-catalogue implementation (crossmatch_multi + union_match).
    # ------------------------------------------------------------------ #
    def _hats_inputs(
        self,
        sources: list[CatalogueSource],
        params: dict[str, Any],
        *,
        roots: list[str],
        read_roots: list[str],
        rate_limit: float,
        workers: int,
        min_free: float,
        progress: Callable[[str], None],
    ) -> list[CatalogueSource]:
        """Each of ``sources`` as a HATS tree the Ray workers read.

        A remote catalogue is mirrored; with ``no_sync`` its copy must be
        there already, under any of ``roots``.  A local file is converted
        either way, since that asks nothing of an archive.
        """
        from .mirror import _mirrored_source, ensure_mirrored, locate_mirrored
        from .storage import open_storage

        fresh_after = params.get("fresh_after")

        def tree(src: CatalogueSource) -> CatalogueSource:
            local = src.is_local or (
                src.access_method == "hats" and not is_remote_hats_uri(src.access_identifier)
            )
            if params.get("no_sync") and not local:
                root, rel = locate_mirrored(src, cache_roots=roots, read_roots=read_roots)
                return _mirrored_source(src, open_storage(root), rel, root)
            return ensure_mirrored(
                src,
                cache_root=roots[0],
                replica_roots=roots[1:],
                rate_limit_rps=rate_limit,
                workers=workers,
                force=bool(params.get("force_sync")),
                progress_cb=progress,
                hats_split_rows=int(params.get("hats_split_rows", DEFAULT_HATS_THRESHOLD)),
                fresh_after=None if fresh_after is None else float(fresh_after),
                min_free_gib=min_free,
                read_roots=read_roots,
                auth_session=self._auth_session(src),
            )

        return [tree(src) for src in sources]

    def _ray_union_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Distributed N-survey full-outer join via :mod:`xmatcher.ray_union`.

        Every input is mirrored into the cache first (:func:`.mirror.ensure_mirrored`),
        then the HATS-sharded Ray pipeline runs.  Writes the joined HATS catalogue
        at ``output_file`` and returns ``None`` (like every other output-file path
        in this module).  A ``vos:`` output is staged in a local directory (an
        existing remote tree is pulled back first, so resume/reruns continue) and
        uploaded on success.
        """
        if output_file is None:
            raise OptionError("engine='ray-union' requires an output file (-o/--output .hats).")
        _check_ray_output(output_file, "ray-union")
        features = _multi_features(catalogues, params, matches="all", keep_rows="all-sources")
        capabilities.require("ray-union", features)
        match_method = features["match_method"]

        from . import ray_cluster, ray_union

        # What is wrong with the inputs or the cluster is reported before
        # mirroring, and before the output directory is made.
        radius = number(
            params.get("radius_arcsec", DEFAULT_RADIUS_ARCSEC), "radius_arcsec", "arcsec"
        )
        sources = [
            self.catalogues.resolve_source(cat, _side_overrides(params, i), side=i)
            for i, cat in enumerate(catalogues, start=1)
        ]
        _check_sources(
            sources,
            output_file=output_file,
            region=params.get("cone_ra_deg") is not None,
            endpoint=params.get("endpoint"),
            target_epoch=params.get("target_epoch"),
        )
        if params.get("target_epoch") is not None and not any(
            (s.epoch is not None or s.epoch_column is not None)
            and ((s.pm_ra_column and s.pm_dec_column) or bool(params.get("pm_prior")))
            for s in sources
        ):
            raise CrossMatchError(
                "engine='ray-union' motion alignment requires source epoch and "
                "proper-motion metadata (or pm_prior with epoch)."
            )
        spec = MatchSpec(
            match_method=match_method,
            target_epoch=params.get("target_epoch"),
            pm_prior=bool(params.get("pm_prior")),
        )
        _check_ray_inputs(
            sources, "ray-union", lambda src, side: ray_union.union_columns(src, side, spec)
        )
        ray_cluster.check_target("ray-union")
        from .storage import (
            all_cache_roots,
            assert_headroom,
            assert_writable,
            community_roots,
            min_free_gib,
            rate_limit_rps,
        )

        cache_cfg = self.catalogues.cache_config()
        roots = all_cache_roots(cache_cfg, params.get("cache_root"))
        read_roots = community_roots(cache_cfg)
        cache_root = roots[0]
        rate_limit = rate_limit_rps(params.get("rate_limit_rps"), cache_cfg)
        sync_workers = params.get("sync_workers")
        workers = int(sync_workers if sync_workers is not None else DEFAULT_SYNC_WORKERS)
        min_free = min_free_gib(params.get("min_free_gib"), cache_cfg)
        # Fail-fast headroom: a multi-day run must not die at 95% into a full disk.
        assert_headroom(cache_root, min_free, f"cache root '{cache_root}'")
        out_text = os.path.expanduser(str(output_file))
        staged = None
        if out_text.startswith("vos:"):
            from .vos_output import StagedTree  # noqa: PLC0415

            staged = StagedTree(out_text, cache_root)
            staged.fetch()
            out_dir = staged.path
            engine_output = str(out_dir)
        else:
            out_dir = Path(out_text)
            assert_writable(out_dir, "output directory", cache_cfg)
            out_dir.mkdir(parents=True, exist_ok=True)
            engine_output = out_text
        assert_headroom(str(out_dir.parent), min_free, f"output directory '{out_dir.parent}'")

        # Append-only audit trail for day-scale runs: <out>/run.jsonl gains one
        # JSON object per event (attempt, mirror progress, chunk progress, done).
        run_log = out_dir / "run.jsonl"
        import json as _json

        def _append_run(event: str, **fields: Any) -> None:
            try:
                with open(run_log, "a") as fh:
                    fh.write(
                        _json.dumps(
                            {
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "event": event,
                                **fields,
                            },
                            default=str,
                        )
                        + "\n"
                    )
            except OSError:  # never let logging kill the run
                pass

        def progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)
            _append_run("progress", msg=msg)

        retries = int(params.get("retries") or 0)

        # Driver-level retry: mirror gaps refill incrementally and finished
        # chunks are skipped on re-entry, so a failed attempt (driver OOM,
        # SSH drop, a day-long WAN outage) resumes from where it died.
        attempt = 0
        while True:
            attempt += 1
            try:
                _append_run("attempt_start", attempt=attempt)
                trees = self._hats_inputs(
                    sources,
                    params,
                    roots=roots,
                    read_roots=read_roots,
                    rate_limit=rate_limit,
                    workers=workers,
                    min_free=min_free,
                    progress=progress,
                )
                _append_run("mirror_done", attempt=attempt, sources=[s.name for s in trees])
                ray_union.ray_union_match(
                    trees,
                    sep_arcsec=radius,
                    output_file=engine_output,
                    task_rows=params.get("task_rows"),
                    chunk_memory_gib=params.get("chunk_memory_gib"),
                    max_combinations_per_source=params.get("max_combinations_per_source"),
                    cache_root=cache_root,
                    progress_cb=progress,
                    match_method=match_method,
                    max_normalized_offset=float(
                        params.get("max_normalized_offset", MatchSpec.max_normalized_offset)
                    ),
                    target_epoch=params.get("target_epoch"),
                    pm_prior=bool(params.get("pm_prior", False)),
                    pm_prior_magnitude_column=params.get("pm_prior_magnitude_column"),
                    require_motion=bool(params.get("require_motion")),
                    task_memory_scale=params.get("task_memory_scale"),
                )
                _append_run("done", attempt=attempt)
                if staged is not None:
                    staged.upload()
                return None
            except Exception as exc:  # noqa: BLE001
                # A wrong option or input fails again however often it is tried.
                if attempt > retries or isinstance(exc, (OptionError, InputError)):
                    _append_run("failed", attempt=attempt, error=str(exc))
                    raise
                delay = min(10.0 * 2 ** (attempt - 1), 300.0)
                logger.warning(
                    "ray-union attempt %d/%d failed (%s: %s); backing off %.0fs and resuming "
                    "(mirror gaps refill incrementally, finished chunks are skipped)",
                    attempt,
                    retries + 1,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                _append_run("attempt_failed", attempt=attempt, error=str(exc), backoff_s=delay)
                time.sleep(delay)

    def _ray_anchor_multi(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None:
        """Distributed one-row-per-anchor join via :mod:`xmatcher.ray_anchor`."""
        if output_file is None:
            raise OptionError(
                "engine='ray-anchor' requires an output HATS path (-o/--output <out>.hats)."
            )
        if len(catalogues) < 2:
            raise OptionError("engine='ray-anchor' needs an anchor and at least one survey.")
        _check_ray_output(output_file, "ray-anchor")
        features = _multi_features(catalogues, params, matches="best", keep_rows="all-from-1")
        capabilities.require("ray-anchor", features)
        match_method = features["match_method"]
        if str(output_file).startswith("vos:"):
            raise OptionError(
                "engine='ray-anchor' writes a local HATS directory: name one, then copy it to "
                "VOSpace, e.g. with vcp."
            )

        from . import ray_anchor, ray_cluster

        # What is wrong with the inputs or the cluster is reported before
        # mirroring, and before the output directory is made. Without Ray the
        # partitions run serially here.
        radius = number(
            params.get("radius_arcsec", DEFAULT_RADIUS_ARCSEC), "radius_arcsec", "arcsec"
        )
        sources = [
            self.catalogues.resolve_source(cat, _side_overrides(params, i), side=i)
            for i, cat in enumerate(catalogues, start=1)
        ]
        _check_sources(
            sources,
            output_file=output_file,
            region=params.get("cone_ra_deg") is not None,
            endpoint=params.get("endpoint"),
            target_epoch=params.get("target_epoch"),
        )
        _check_ray_inputs(
            sources, "ray-anchor", lambda src, _side: ray_anchor.required_columns(src)
        )
        if importlib.util.find_spec("ray") is not None:
            ray_cluster.check_target("ray-anchor")
        from .storage import (
            all_cache_roots,
            assert_headroom,
            assert_writable,
            community_roots,
            min_free_gib,
            rate_limit_rps,
        )

        cache_cfg = self.catalogues.cache_config()
        roots = all_cache_roots(cache_cfg, params.get("cache_root"))
        read_roots = community_roots(cache_cfg)
        cache_root = roots[0]
        rate_limit = rate_limit_rps(params.get("rate_limit_rps"), cache_cfg)
        sync_workers = params.get("sync_workers")
        workers = int(sync_workers if sync_workers is not None else DEFAULT_SYNC_WORKERS)
        min_free = min_free_gib(params.get("min_free_gib"), cache_cfg)
        assert_headroom(cache_root, min_free, f"cache root '{cache_root}'")
        out_dir = io_utils.output_path(output_file)
        assert_writable(out_dir, "output directory", cache_cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        assert_headroom(str(out_dir.parent), min_free, f"output directory '{out_dir.parent}'")

        def progress(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)

        sources = self._hats_inputs(
            sources,
            params,
            roots=roots,
            read_roots=read_roots,
            rate_limit=rate_limit,
            workers=workers,
            min_free=min_free,
            progress=progress,
        )
        ray_anchor.ray_anchor_match(
            sources[0],
            sources[1:],
            sep_arcsec=radius,
            output_file=str(out_dir),
            task_rows=params.get("task_rows"),
            chunk_memory_gib=params.get("chunk_memory_gib"),
            cache_root=cache_root,
            progress_cb=progress,
            target_epoch=params.get("target_epoch"),
            anchor_id_name=str(params.get("anchor_id_name") or "source_id"),
            match_method=match_method,
            require_motion=bool(params.get("require_motion")),
            anchor_partitions=params.get("anchor_partitions"),
            read_threads=params.get("read_threads"),
            task_memory_scale=params.get("task_memory_scale"),
        )

    def _multi_match_impl(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        *,
        union_match: bool = False,
        anchor_match: bool = False,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        if len(catalogues) < 2:
            raise CrossMatchError("At least two catalogues are required for crossmatching.")

        engine_choice = (params.get("engine") or "auto").lower()
        if engine_choice == "ray-anchor" or anchor_match:
            capabilities.require_read("ray-anchor", params)
            self._ray_anchor_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None
        if engine_choice == "ray-union":
            capabilities.require_read("ray-union", params)
            # the distributed N-way join *is* the union engine: route
            # unconditionally (README's `--engine ray-union` examples never
            # pass --union), regardless of the default keep_rows.
            self._ray_union_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None
        if engine_choice == "ray" and _ray_union_takes(
            catalogues, output_file, params, union_match=union_match
        ):
            capabilities.require_read("ray-union", params)
            self._ray_union_multi(
                catalogues,
                output_file,
                progress_cb=progress_cb,
                **params,
            )
            return None

        capabilities.require_read(engine_choice, params)
        if output_file:
            io_utils.check_output(output_file)
        req = MatchRequest._from_checked_params(
            catalogues[0],
            catalogues[1],
            output_file=None,
            **params,
        )
        if len(catalogues) == 2 and not union_match:
            return self.crossmatch_request(
                replace(req, output_file=output_file),
                hats_split_rows=params.get("hats_split_rows", 100_000),
                progress_cb=progress_cb,
            )
        if req.memory_budget_bytes is not None:
            if union_match and len(catalogues) == 2:
                from .out_of_core import match_to_output, preflight_request, spill_required

                self.last_spill_stats = None
                preflight_request(req)
                left = self.catalogues.resolve_source(req.cat1, req.side1.as_dict(), side=1)
                right = self.catalogues.resolve_source(req.cat2, req.side2.as_dict(), side=2)
                _check_sources(
                    [left, right],
                    output_file=output_file,
                    region=req.cone_ra_deg is not None,
                    endpoint=req.side1.endpoint,
                    target_epoch=req.spec.target_epoch,
                    id_join=req.id_join,
                )
                if left.is_local and right.is_local and spill_required(req, left, right):
                    spill_req = replace(req, output_file=output_file)
                    self.last_spill_stats = match_to_output(
                        spill_req,
                        left,
                        right,
                        source_tags=True,
                        hats_split_rows=int(params.get("hats_split_rows", DEFAULT_HATS_THRESHOLD)),
                        progress_cb=progress_cb,
                        stilts=self._stilts_settings(),
                    )
                    return None
                if not (left.is_local and right.is_local):
                    capabilities.require("non-local", {"memory_budget": True})
            else:
                capabilities.require("sequential", {"memory_budget": True})

        if req.spec.match_method == "likelihood-ratio" and len(catalogues) > 2 and not union_match:
            # Likelihood ratios of three or more catalogues are one N-way
            # association (torchsky associate_many), not a chain of pairwise
            # matches against an accumulated position.
            capabilities.require(
                "lr-association",
                capabilities.request_features(
                    req,
                    columns=any(params.get(f"columns_{i}") for i in range(1, len(catalogues) + 1)),
                ),
            )
            result = self._nway_impl(
                catalogues,
                output_file,
                radius_arcsec=req.spec.radius_arcsec,
                same_band_columns=[],
                matches=req.spec.matches,
                keep_unmatched=req.spec.keep_rows == "all-from-1",
                score_column="reliability",
                completeness=req.spec.lr_counterpart_fraction,
                require_magnitudes=True,
                hats_split_rows=params.get("hats_split_rows", 100_000),
                progress_cb=progress_cb,
                params=params,
            )
            return result

        if len(catalogues) > 2:
            capabilities.require("sequential", capabilities.spec_features(req.spec))

        # Resolve ALL sources up front.
        sources: list[CatalogueSource] = []
        sources.append(self.catalogues.resolve_source(req.cat1, req.side1.as_dict(), side=1))
        sources.append(self.catalogues.resolve_source(req.cat2, req.side2.as_dict(), side=2))
        for i, cat_input in enumerate(catalogues[2:], start=3):
            sources.append(
                self.catalogues.resolve_source(cat_input, _side_overrides(params, i), side=i)
            )

        _check_sources(
            sources,
            output_file=output_file,
            region=req.cone_ra_deg is not None,
            endpoint=req.side1.endpoint,
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
        )

        columns = [
            column_names(params.get(f"columns_{i}"), f"columns_{i}")
            for i in range(1, len(sources) + 1)
        ]
        keep_all = union_match or req.spec.keep_rows == "all-sources"
        sources = self._local_sources(
            sources, req, columns=columns, around_all=keep_all, progress_cb=progress_cb
        )
        result, positions = self._chain(sources, req, params, members=union_match)
        if output_file:
            io_utils.write_frame(
                result,
                output_file,
                ra_column=_position_columns(sources[0])[0],
                dec_column=_position_columns(sources[0])[1],
                hats_split_rows=params.get("hats_split_rows", 100_000),
                epoch=None if keep_all else sources[0].epoch,
                fallback_positions=positions if keep_all else (),
            )
            return None
        return result

    def _chain(
        self,
        sources: list[CatalogueSource],
        req: MatchRequest,
        params: dict[str, Any],
        *,
        members: bool,
    ) -> tuple[pl.DataFrame, list[tuple[str, str]]]:
        """Match catalogue 1 against each later one in turn (:mod:`xmatcher.chain`).

        Returns the rows, and the coordinate columns of the later catalogues.
        With three or more catalogues ``post_match_filter`` selects rows of the
        final result, whose columns it can all name.
        """
        from .chain import AccumulatedRows  # noqa: PLC0415

        post_match_filter = req.spec.post_match_filter if len(sources) > 2 else None
        spec = replace(req.spec, post_match_filter=None) if post_match_filter else req.spec
        first = _with_position_columns(sources[0])
        start = 2
        id_column = (req.id_column_1 or first.id_column) if req.id_join else None
        if first.is_local:
            rows = AccumulatedRows(first.lazy().collect(), first, spec, id_column=id_column)
        elif spec.keep_rows == "matched" and not req.id_join:
            # Only the matched rows of a HATS catalogue 1 go on, so match it
            # pixel by pixel instead of reading it whole.
            second = _with_position_columns(sources[1])
            columns = _source_columns(first)
            pairs = self._match(first, second, replace(req, spec=spec)).collect()
            names, _ = result_names(columns, _source_columns(second), pair_columns(spec))
            left = pairs.select(pl.col(names.get(name, name)).alias(name) for name in columns)
            rows = AccumulatedRows(left, first, spec, id_column=None)
            rows.join(
                pairs.hstack(rows.frame.drop(columns)),
                second,
                _source_columns(second),
                last=len(sources) == 2,
            )
            start = 3
        else:
            from .hats_native import load_hats_all  # noqa: PLC0415

            frame = load_hats_all(first)
            rows = AccumulatedRows(frame, first, spec, id_column=id_column)
        for k, src in enumerate(sources[start - 1 :], start=start):
            src = _with_position_columns(src)
            step = replace(
                req,
                spec=spec,
                side1=replace(req.side1, columns=None),
                side2=replace(req.side2, columns=None),
                id_column_1=id_column,
                id_column_2=params.get(f"id_column_{k}") or src.id_column,
            )
            right = rows.next(src)
            result = self._match(rows.source, right, step, right_suffix=f"_{k}").collect()
            rows.join(result, src, _source_columns(src), last=k == len(sources))
        result = rows.finished(members_column="_src_cats" if members else None)
        if post_match_filter:
            result = result[filter_pairs(result, post_match_filter)]
        return result, rows.coordinates

    @overload
    def nway_match(
        self,
        catalogues: list[FrameInput],
        output_file: None = None,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame: ...

    @overload
    def nway_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path,
        *,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> None: ...

    @takes_match_options(_NWAY_PARAMS, matches="all")
    def nway_match(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None = None,
        *,
        radius_arcsec: float = 1.0,
        prior_columns: list[str] | None = None,
        hats_split_rows: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
        **params: Any,
    ) -> pl.DataFrame | None:
        """Bayesian N-way multi-catalogue association (nway-style).

        Runs :func:`torchsky.catalogs.associate_many` with catalogue 1 as the
        primary. For each primary row, every combination of one gated
        counterpart (or none) per other catalogue is a hypothesis, weighted by
        the exact Gaussian likelihood that all present positions share one
        true position (Budavári & Szalay 2008, full covariances), each
        catalogue's completeness and background density, and the photometric
        terms. A secondary row is the counterpart of at most one primary.

        Unlike :meth:`crossmatch_multi` (which chains pairwise inner joins),
        hypotheses may leave any catalogue out, and the posteriors are
        normalised over all of a primary's hypotheses, "no counterpart"
        included.

        Parameters
        ----------
        catalogues : list of FrameInput
            2+ catalogues (paths, names, or in-memory frames).
        output_file : str or Path, optional
            Write result to file (.parquet/.csv/.fits/.hats).  When ``None``
            (default), returns the DataFrame.
        radius_arcsec : float
            Hard ceiling on each pairwise candidate separation (arcsec); the
            chi-square gate (p = 1e-4) of each pair's covariance is the other bound.
        prior_columns : list of str, optional
            Bands measured in every catalogue. Each adds, per secondary, a
            pair-colour likelihood ratio ``secondary[col] - primary[col]`` learnt
            by EM (:class:`torchsky.catalogs.HistogramRatio`).
        hats_split_rows : int
            Max rows per HEALPix pixel for .hats output (default 100 000).
        **params
            ``lr_magnitude_column`` (every secondary) or
            ``lr_magnitude_column_<n>`` (catalogue ``n``): magnitude
            likelihood-ratio terms, as for ``match_method="likelihood-ratio"``;
            ``lr_primary_magnitude_column`` turns them into colours against that primary
            column. ``lr_counterpart_fraction`` fixes every secondary's completeness (default:
            fitted by EM). ``matches="best"`` keeps only each primary's MAP
            hypothesis (default ``"all"``). The rest go to
            :meth:`CatalogueResolver.resolve_source` (``cone_ra_deg``, ``cone_dec_deg``,
            ``cone_radius_deg``, per-catalogue columns and errors).

        Returns
        -------
        pl.DataFrame or None
            One row per hypothesis with at least one counterpart: columns from
            all catalogues (collisions get ``_2``, ``_3``, … suffixes; absent
            members are null), ``sep_arcsec_<k>``, ``p_match`` (the hypothesis
            posterior), ``log_lr``, ``p_any`` and ``nway_best``. Returns ``None``
            when ``output_file`` is set.
        """
        check_match_params(params, method="nway_match", n_catalogues=len(catalogues))
        check_split_rows(hats_split_rows, output_file)
        unhonoured = _unhonoured_params(params, _NWAY_PARAMS)
        if unhonoured:
            raise OptionError(
                f"nway_match does not use {', '.join(sorted(unhonoured))}: N-way association "
                "keeps every counterpart hypothesis and scores it with positions, "
                "prior_columns and magnitude likelihood ratios"
            )
        if len(catalogues) < 2:
            raise CrossMatchError(
                "nway_match requires at least 2 catalogues, got %d" % len(catalogues)
            )
        lr_counterpart_fraction = params.get("lr_counterpart_fraction")
        if lr_counterpart_fraction is not None and not 0.0 <= float(lr_counterpart_fraction) <= 1.0:
            raise OptionError("lr_counterpart_fraction must be finite and in [0, 1]")
        return self._nway_impl(
            catalogues,
            output_file,
            radius_arcsec=radius_arcsec,
            same_band_columns=column_names(prior_columns, "prior_columns") or [],
            matches=params.get("matches") or "all",
            keep_unmatched=False,
            score_column=PMATCH_COLUMN,
            completeness=None
            if lr_counterpart_fraction is None
            else float(lr_counterpart_fraction),
            require_magnitudes=False,
            hats_split_rows=hats_split_rows,
            progress_cb=progress_cb,
            params=params,
        )

    def _nway_impl(
        self,
        catalogues: list[FrameInput],
        output_file: str | Path | None,
        *,
        radius_arcsec: float,
        same_band_columns: list[str],
        matches: str,
        keep_unmatched: bool,
        score_column: str,
        completeness: float | None,
        require_magnitudes: bool,
        hats_split_rows: int,
        progress_cb: Callable[[str], None] | None,
        params: dict[str, Any],
    ) -> pl.DataFrame | None:
        """Resolve, localise and epoch-align the inputs, then associate them N-way."""
        from . import nway as _nway

        radius_arcsec = number(radius_arcsec, "radius_arcsec", "arcsec")
        if radius_arcsec <= 0:
            raise OptionError("radius_arcsec must be positive")
        if matches not in _nway._NWAY_MATCHES:
            # Checked before the association, which build_nway_frame also checks.
            raise OptionError(
                f"matches must be one of {sorted(_nway._NWAY_MATCHES)} for N-way "
                f"association, got {matches!r}"
            )
        n_cats = len(catalogues)
        magnitude_columns = [
            params.get(f"lr_magnitude_column_{n}") or params.get("lr_magnitude_column")
            for n in range(2, n_cats + 1)
        ]
        if require_magnitudes and not all(magnitude_columns):
            raise OptionError(
                "match_method='likelihood-ratio' requires lr_magnitude_column (or lr_magnitude_column_<n>) "
                "for every secondary catalogue"
            )
        color_column = params.get("lr_primary_magnitude_column")
        if color_column and not any(magnitude_columns):
            raise OptionError("lr_primary_magnitude_column needs lr_magnitude_column")
        if output_file:
            io_utils.check_output(output_file)
        engine_choice = (params.get("engine") or "auto").lower()
        if engine_choice not in ("auto", "fast"):
            raise OptionError(
                f"engine={engine_choice!r} cannot run an N-way association: it runs in "
                "process (engine='auto')."
            )

        # Resolve all sources and ensure they are local (download if remote).
        sources = [
            self.catalogues.resolve_source(cat_input, _side_overrides(params, i), side=i)
            for i, cat_input in enumerate(catalogues, start=1)
        ]
        # Hypotheses are scored with full covariances, which the alignment for
        # "error-ellipse" transports to the target epoch.
        spec = MatchSpec(
            radius_arcsec=radius_arcsec,
            match_method="error-ellipse",
            prior_columns=same_band_columns,
            target_epoch=params.get("target_epoch"),
            pm_prior=bool(params.get("pm_prior")),
            pm_prior_magnitude_column=params.get("pm_prior_magnitude_column"),
            require_motion=bool(params.get("require_motion")),
        )
        _check_sources(
            sources,
            output_file=output_file,
            region=params.get("cone_ra_deg") is not None,
            endpoint=params.get("endpoint"),
            target_epoch=spec.target_epoch,
        )
        req = MatchRequest(
            catalogues[0],
            catalogues[1],
            spec,
            cone_ra_deg=params.get("cone_ra_deg"),
            cone_dec_deg=params.get("cone_dec_deg"),
            cone_radius_deg=params.get("cone_radius_deg"),
        )
        sources = self._local_sources(
            sources,
            req,
            load_hats=True,
            footprint=True,
            progress_cb=progress_cb,
            purpose="N-way association",
        )
        catalogue_epoch, positions = sources[0].epoch, _position_columns(sources[0])

        frames = [s.lazy().collect() for s in sources]
        require_columns(
            (source, frame.columns, match_columns(source, spec, side=min(n, 1)))
            for n, (source, frame) in enumerate(zip(sources, frames, strict=True))
        )
        require_columns(
            (source, frame.columns, {name: "lr_magnitude_column"} if name else {})
            for source, frame, name in zip(sources[1:], frames[1:], magnitude_columns, strict=True)
        )
        if color_column:
            require_columns(
                [(sources[0], frames[0].columns, {color_column: "lr_primary_magnitude_column"})]
            )
        placed = [
            _positioned(frame, source, spec) for frame, source in zip(frames, sources, strict=True)
        ]

        if progress_cb is not None:
            progress_cb("associating catalogues")
        assoc = _nway.nway_associate(
            [frame for frame, _, _ in placed],
            [source for _, _, source in placed],
            radius_arcsec=float(radius_arcsec),
            magnitude_columns=magnitude_columns,
            color_column=color_column,
            same_band_columns=same_band_columns,
            completeness=completeness,
        )
        result = _nway.build_nway_frame(
            frames,
            _nway.with_row_numbers(assoc, [rows for _, rows, _ in placed], frames[0].height),
            matches=matches,
            keep_unmatched=keep_unmatched,
            score_column=score_column,
        )
        logger.info(
            "N-way association: %d rows from %d catalogues across %d primary sources "
            "(completeness %s).",
            result.height,
            n_cats,
            frames[0].height,
            ", ".join(f"{c:.3f}" for c in assoc.completeness[1:]),
        )

        if output_file:
            io_utils.write_frame(
                result,
                output_file,
                ra_column=positions[0],
                dec_column=positions[1],
                hats_split_rows=hats_split_rows,
                epoch=catalogue_epoch,
            )
            return None
        return result

    def crossmatch_request(
        self,
        req: MatchRequest,
        *,
        hats_split_rows: int = 100_000,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.DataFrame | None:
        """Run a crossmatch from a typed :class:`~xmatcher.request.MatchRequest`.

        This is the preferred entry point for new code. It gives mypy and IDEs
        full visibility into every parameter.

        ``progress_cb``, when supplied, is called with one line of progress
        text during downloads and long matches.
        """
        if req.memory_budget_bytes is not None:
            from .out_of_core import preflight_request

            preflight_request(req)
        check_split_rows(hats_split_rows, req.output_file)
        if req.output_file:
            io_utils.check_output(req.output_file)
        self.last_spill_stats = None
        src1 = self.catalogues.resolve_source(req.cat1, req.side1.as_dict(), side=1)
        src2 = self.catalogues.resolve_source(req.cat2, req.side2.as_dict(), side=2)
        _check_sources(
            [src1, src2],
            output_file=req.output_file,
            region=req.cone_ra_deg is not None,
            endpoint=req.side1.endpoint,
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )

        if req.output_file and _is_hats_output(req.output_file):
            kept = []
            if req.spec.keep_rows in _JOINS_WITH_LEFT_ONLY_ROWS:
                kept.append(src1)
            if req.spec.keep_rows in _JOINS_WITH_RIGHT_ONLY_ROWS:
                kept.append(src2)
            _require_positions_everywhere(kept)

        if req.memory_budget_bytes is not None and src1.is_local and src2.is_local:
            from .out_of_core import match_to_output, spill_required

            if spill_required(req, src1, src2):
                self.last_spill_stats = match_to_output(
                    req,
                    src1,
                    src2,
                    hats_split_rows=hats_split_rows,
                    progress_cb=progress_cb,
                    stilts=self._stilts_settings(),
                )
                return None
        elif req.memory_budget_bytes is not None:
            capabilities.require("non-local", capabilities.request_features(req))

        result_lf = self._service_side(src1, src2, req)
        fallback: list[tuple[str, str]] = []
        if result_lf is None:
            src1, src2 = self._local_sources(
                [src1, src2],
                req,
                columns=[req.side1.columns, req.side2.columns],
                progress_cb=progress_cb,
            )
            result_lf = self._match(src1, src2, req)
            if (
                req.output_file
                and _is_hats_output(req.output_file)
                and req.spec.keep_rows in _JOINS_WITH_RIGHT_ONLY_ROWS
            ):
                # Rows found only in catalogue 2 are placed by its position.
                _, names = result_names(
                    _source_columns(src1), _source_columns(src2), pair_columns(req.spec)
                )
                ra2, dec2 = (names.get(name, name) for name in _position_columns(src2))
                fallback.append((ra2, dec2))
        if req.output_file:
            ra1, dec1 = _position_columns(src2 if req.spec.keep_rows == "unmatched-2" else src1)
            io_utils.write_frame(
                result_lf,
                req.output_file,
                ra_column=ra1,
                dec_column=dec1,
                hats_split_rows=hats_split_rows,
                fallback_positions=() if req.spec.keep_rows == "unmatched-2" else fallback,
                epoch=None if fallback else src1.epoch,
            )
            return None
        return result_lf.collect()

    def _stilts_settings(self) -> dict[str, str | None]:
        """The command, Java options and temporary directory of the ``stilts`` engine."""
        return {
            "stilts_cmd_base": self.stilts_cmd_base,
            "java_opts": self.stilts_java_opts,
            "tmpdir": self.stilts_tmpdir,
        }

    def _match_route(self, req: MatchRequest, src1: CatalogueSource, src2: CatalogueSource) -> str:
        """The path :meth:`crossmatch_request` takes for ``req`` on the resolved sources.

        ``"spill"`` (bounded-memory local match), ``"hats-native"``,
        ``"local"``, ``"cds-xmatch"`` (local against CDS XMatch),
        ``"tap-self-join"`` (one join on a shared TAP service) or
        ``"download"`` (the remote rows are fetched, then matched locally).
        Nothing is matched or downloaded; deciding ``"spill"`` reads the
        local inputs' schemas.
        """
        if src1.is_local and src2.is_local:
            from .out_of_core import spill_required

            if spill_required(req, src1, src2):
                return "spill"
        hats = (src1.access_method == "hats", src2.access_method == "hats")
        tables = any(src.access_method in ("tap", "cds_xmatch") for src in (src1, src2))
        if any(hats) and not (req.id_join or tables):
            return "hats-native"
        # An id join scans HATS inputs as local frames.
        local1, local2 = src1.is_local or hats[0], src2.is_local or hats[1]
        if local1 and local2:
            return "local"
        if local1 != local2:
            remote = src2 if local1 else src1
            if remote.access_method == "cds_xmatch" and _service_side_match(req, "cds-server"):
                return "cds-xmatch"
            return "download"
        return "tap-self-join" if _tap_self_join(src1, src2, req) else "download"

    # ----------------------------------------------------------------- dispatch
    def _local_sources(
        self,
        sources: list[CatalogueSource],
        req: MatchRequest,
        *,
        columns: list[list[str] | None] | None = None,
        around_all: bool = False,
        load_hats: bool = False,
        footprint: bool = False,
        purpose: str = "matching",
        progress_cb: Callable[[str], None] | None = None,
    ) -> list[CatalogueSource]:
        """``sources`` as local frames (with only ``columns``) or local HATS trees.

        A remote table is downloaded over ``req.cone_ra_deg``/``cone_dec_deg``/``cone_radius_deg``,
        or around the local catalogues: catalogue 1 when it is local, and
        every local one with ``around_all`` (a union keeps the sources near
        any of them). HATS trees stay trees, matched pixel by pixel, unless
        ``load_hats`` or an ID join needs their rows. ``footprint`` is for an
        association, which measures the density of whole footprint cells, as
        ``match_method="likelihood-ratio"`` does.
        """
        columns = columns or [None] * len(sources)
        around = _around(sources, every=around_all)
        footprint = footprint or req.spec.match_method == "likelihood-ratio"
        # The rows of these joins are catalogue 1's, which the explicit region selects.
        widen = (
            not (around_all or sources[0].is_local or sources[0].access_method == "hats")
            and req.spec.keep_rows not in _JOINS_WITH_RIGHT_ONLY_ROWS
        )
        out = []
        for side, (src, names) in enumerate(zip(sources, columns, strict=True), start=1):
            keep: tuple[str, ...] = ()
            if req.id_join:
                key = {1: req.id_column_1, 2: req.id_column_2}.get(side) or src.id_column
                keep = (key,) if key else ()
            if src.is_local:
                rows = _project(src.lazy(), src, names, req.spec, number=side, keep=keep)
                src = src.with_frame(rows)
            elif src.access_method == "hats":
                capabilities.require("hats-input", {"columns": bool(names)})
                if req.id_join:
                    from .hats_export import scan_hats  # noqa: PLC0415

                    src = replace(src.with_frame(scan_hats(src)), access_method=None)
                elif load_hats:
                    from .hats_native import load_hats_all  # noqa: PLC0415

                    ra, dec = _position_columns(src)
                    src = replace(
                        src.with_frame(load_hats_all(src).lazy()),
                        access_method=None,
                        ra_column=ra,
                        dec_column=dec,
                    )
            elif src.access_method in ("tap", "cds_xmatch"):
                downloaded = self._download_remote(
                    src,
                    req,
                    side=side,
                    columns=names,
                    around=around,
                    widen=widen and side > 1,
                    footprint=footprint,
                    progress_cb=progress_cb,
                )
                src = src.with_frame(downloaded.lazy())
            else:
                raise CrossMatchError(
                    f"Catalogue {side} ('{src.name}') is not local; {purpose} needs local or "
                    "downloadable catalogues."
                )
            out.append(src)
        return out

    def _service_side(
        self, src1: CatalogueSource, src2: CatalogueSource, req: MatchRequest
    ) -> pl.LazyFrame | None:
        """The match run by the remote service, or ``None`` when the rows must be downloaded.

        CDS XMatch matches a local catalogue with a VizieR table, and one TAP
        service joins two of its tables. An explicit engine, or a request the
        service cannot honour, downloads the rows instead.
        """
        _validate_coordinate_frames(
            [src1, src2],
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )
        if src1.is_local != src2.is_local:
            local, remote = (src1, src2) if src1.is_local else (src2, src1)
            if remote.access_method == "cds_xmatch" and _service_side_match(
                req, "cds-server", report=True
            ):
                from .remote_cds import cds_xmatch_local_remote

                return cds_xmatch_local_remote(
                    local, remote, local.lazy(), req.spec, local_first=src1.is_local
                ).lazy()
        elif _tap_self_join(src1, src2, req, report=True):
            from .remote_tap import tap_self_join

            auth_session = self._auth_session(src1)
            return tap_self_join(src1, src2, req.spec, auth_session=auth_session).lazy()
        return None

    def _match(
        self,
        src1: CatalogueSource,
        src2: CatalogueSource,
        req: MatchRequest,
        *,
        right_suffix: str = RIGHT_SUFFIX,
    ) -> pl.LazyFrame:
        """Match two catalogues of :meth:`_local_sources`."""
        _validate_coordinate_frames(
            [src1, src2],
            target_epoch=req.spec.target_epoch,
            id_join=req.id_join,
            pairwise_epochs=req.spec.pairwise_epochs,
        )
        if req.id_join:
            id1, id2 = req.id_column_1 or src1.id_column, req.id_column_2 or src2.id_column
            if not id1 or not id2:
                side, src = (1, src1) if not id1 else (2, src2)
                raise InputError(
                    f"The ID column of '{src.name}' is unknown: set id_column_{side}.",
                    source=src.name,
                )
            return id_join(
                src1.lazy(),
                src2.lazy(),
                id1,
                id2,
                req.spec.keep_rows,
                right_suffix,
                post_match_filter=req.spec.post_match_filter,
                names=(src1.name, src2.name),
            )
        if "hats" in (src1.access_method, src2.access_method):
            from . import hats_native

            return hats_native.hats_native_crossmatch(
                src1,
                src2,
                req.spec,
                engine=req.engine,
                local_lf1=src1.lazy() if src1.is_local else None,
                local_lf2=src2.lazy() if src2.is_local else None,
                right_suffix=right_suffix,
                stilts=self._stilts_settings(),
            ).lazy()
        return sky_match(
            src1,
            src2,
            src1.lazy(),
            src2.lazy(),
            req.spec,
            engine=req.engine,
            **self._stilts_settings(),
            right_suffix=right_suffix,
        )

    def _download_remote(
        self,
        src: CatalogueSource,
        req: MatchRequest,
        *,
        side: int,
        columns: list[str] | None = None,
        around: Iterable[CatalogueSource] = (),
        widen: bool = False,
        footprint: bool = False,
        progress_cb: Callable[[str], None] | None = None,
    ) -> pl.DataFrame:
        """Download what a match against ``src``, catalogue ``side``, needs.

        The region is ``req.cone_ra_deg``/``cone_dec_deg``/``cone_radius_deg``, or cones around the
        local catalogues ``around`` plus the match radius
        (:func:`_remote_regions`), each row kept once. ``widen`` reads that far
        beyond an explicit region too: catalogue 1 fills it, and its rows near
        the edge have counterparts outside.
        """
        explicit = (req.cone_ra_deg, req.cone_dec_deg, req.cone_radius_deg)
        regions: list[tuple[float, float, float]]
        if None not in explicit:
            ra, dec, radius = (float(value) for value in explicit if value is not None)
            if widen:
                reach = background_reach_arcsec(req.spec, footprint=footprint)
                radius = min(180.0, radius + reach / 3600.0)
            regions = [(ra, dec, radius)]
        else:
            regions = _regions_around(src, req.spec, around, footprint=footprint)
        if src.access_method not in ("tap", "cds_xmatch", "hats"):
            raise CrossMatchError(f"Cannot download from access method '{src.access_method}'.")

        # A projection keeps every column the match reads; with no requested
        # or default projection, SELECT * already includes them.
        projection = columns if columns is not None else src.default_columns
        if projection is not None:
            required = list(match_columns(src, req.spec, side=min(side, 2) - 1))
            if req.id_join and src.id_column:
                required.append(src.id_column)
            if src.astrometric_covariance_columns and (
                req.spec.match_method in {"scaled-positional-errors", "error-ellipse"}
                or req.probabilistic
            ):
                required.extend(src.astrometric_covariance_columns.values())
            columns = list(dict.fromkeys([*projection, *required]))
        if len(regions) > 1:
            logger.info(
                "Downloading '%s' in %d cones around the local sources.", src.name, len(regions)
            )
        auth_session = self._auth_session(src)
        several = len(regions) > 1

        def query(ra: float, dec: float, radius_deg: float) -> pl.DataFrame:
            status = None if several else progress_cb  # with several, their count is shown
            if src.access_method == "tap":
                from .remote_tap import download_from_tap

                return download_from_tap(
                    src,
                    ra=ra,
                    dec=dec,
                    radius_deg=radius_deg,
                    columns=columns,
                    auth_session=auth_session,
                    progress_cb=status,
                )
            from .remote_cds import download_from_cds

            return download_from_cds(
                src,
                ra=ra,
                dec=dec,
                radius_arcsec=radius_deg * 3600.0,
                columns=columns,
                progress_cb=status,
            )

        found = [_try_mirrored_cone(src, columns, *region) for region in regions]
        wanted = [i for i, part in enumerate(found) if part is None]
        if wanted and src.access_method == "hats":
            raise CrossMatchError(
                f"The remote HATS catalogue '{src.name}' has no usable local copy: "
                f"store one with `xmatcher sync {src.name}`, or match it in place "
                "with --engine ray-union."
            )

        def done(count: int) -> None:
            if several and progress_cb is not None:
                progress_cb(f"{count} of {len(wanted)} regions downloaded")

        downloads = run_queries(
            [functools.partial(query, *regions[i]) for i in wanted],
            at_once=_REMOTE_CONES_AT_ONCE,
            done=done,
        )
        by_region = dict(zip(wanted, downloads, strict=True))
        parts = [by_region[i] if part is None else part for i, part in enumerate(found)]
        downloaded = parts[0] if len(parts) == 1 else _merge_cones(parts, src, regions)
        if None in explicit and _epochs_move_pairs(src, req.spec):
            _check_remote_epochs(downloaded, src)
        if footprint and (widen or None in explicit):
            lon, lat = (
                downloaded[name].cast(pl.Float64).to_numpy() for name in _position_columns(src)
            )
            downloaded = downloaded.filter(pl.Series(in_whole_cells(lon, lat, regions)))
        return downloaded
