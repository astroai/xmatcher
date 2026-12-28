"""Bounded-memory pairwise matching for local CSV/Parquet catalogues."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
import polars as pl

from . import capabilities, io_utils
from .alignment import _EPOCH_PREFIX, _EPOCH_SIGMA, _validate_sigma, align_to_epoch, epoch_source
from .exceptions import CrossMatchError, InputError, OptionError
from .matchers import (
    MatchSpec,
    _require_declared_columns,
    _validate_coordinate_frames,
    match_columns,
    require_error_columns,
    require_positions,
    sky_match,
)
from .positions import _MIN_RADIUS_ARCSEC, _pos_sigma_values, _SkySearch
from .request import MatchRequest, SideOverrides
from .results import result_names
from .sources import CatalogueSource

logger = logging.getLogger(__name__)

_INTERNAL_PREFIX = "_xmatcher_spill_"
_LEFT_ROW = f"{_INTERNAL_PREFIX}left_row"
_RIGHT_ROW = f"{_INTERNAL_PREFIX}right_row"
_ZONE = f"{_INTERNAL_PREFIX}zone"
_LEFT_SIGMA = f"{_INTERNAL_PREFIX}left_sigma"
_RIGHT_SIGMA = f"{_INTERNAL_PREFIX}right_sigma"
_RANK = f"{_INTERNAL_PREFIX}rank"
_RESULT_GROUP = f"{_INTERNAL_PREFIX}result_group"
# The zone of the rows without a position: never matched, kept by outer joins.
_NO_POSITION = -1
_SUPPORTED_INPUT_SUFFIXES = {".csv", ".parquet"}
_SUPPORTED_OUTPUT_SUFFIXES = {".csv", ".parquet", ".hats"}
_MIN_BUDGET = 1024


def preflight_request(req: MatchRequest) -> None:
    """Validate spill controls and reject large unsupported files before scanning."""
    if req.memory_budget_bytes is None:
        return
    budget = int(req.memory_budget_bytes)
    if budget < _MIN_BUDGET:
        raise OptionError(
            f"memory_budget_bytes must be at least {_MIN_BUDGET} bytes; got {budget}."
        )
    _resolve_order(req.partition_order, 1, budget)
    paths: list[Path] = []
    for value in (req.cat1, req.cat2):
        if isinstance(value, (str, Path)):
            path = Path(value)
            if path.is_file():
                paths.append(path)
    if len(paths) == 2 and sum(path.stat().st_size for path in paths) > budget:
        suffixes = {path.suffix.lower() for path in paths}
        if not suffixes <= _SUPPORTED_INPUT_SUFFIXES:
            raise CrossMatchError(
                "Bounded-memory local matching currently supports pairwise CSV/Parquet inputs "
                f"only; got {sorted(suffixes)}. Convert large FITS inputs to Parquet first."
            )


def projected_input_bytes(
    src: CatalogueSource,
    overrides: SideOverrides,
    spec: MatchSpec,
    *,
    side: int,
) -> int:
    """Conservative on-disk proxy for the lazily projected input size."""
    if src.path is None:
        return 0
    total = src.path.stat().st_size
    schema_names = src.lazy().collect_schema().names()
    selected = _required_columns(schema_names, src, overrides, spec, side=side)
    return max(1, math.ceil(total * len(selected) / max(1, len(schema_names))))


def spill_required(req: MatchRequest, src1: CatalogueSource, src2: CatalogueSource) -> bool:
    """Return whether this request should take the bounded-memory route."""
    if req.memory_budget_bytes is None:
        return False
    budget = int(req.memory_budget_bytes)
    if budget < _MIN_BUDGET:
        raise OptionError(
            f"memory_budget_bytes must be at least {_MIN_BUDGET} bytes; got {budget}."
        )
    paths = (src1.path, src2.path)
    if any(path is None for path in paths):
        return False
    estimate = projected_input_bytes(src1, req.side1, req.spec, side=0) + projected_input_bytes(
        src2, req.side2, req.spec, side=1
    )
    if estimate <= budget:
        return False
    # The inputs exceed the budget: the request must be one the spill honours.
    capabilities.require("spill", capabilities.request_features(req))
    suffixes = {path.suffix.lower() for path in paths if path is not None}
    if not suffixes <= _SUPPORTED_INPUT_SUFFIXES:
        raise CrossMatchError(
            "Bounded-memory local matching currently supports pairwise CSV/Parquet inputs only; "
            f"got {sorted(suffixes)}. Convert large FITS inputs to Parquet first."
        )
    return True


def _spill_key(req: MatchRequest, src1: CatalogueSource, src2: CatalogueSource, *extra) -> str:
    """Identity of a spill: the inputs' paths, sizes and mtimes, and every match setting."""

    def described(src: CatalogueSource) -> dict[str, str]:
        assert src.path is not None
        stat = src.path.stat()
        fields = {
            f.name: repr(getattr(src, f.name))
            for f in dataclasses.fields(src)
            if not isinstance(getattr(src, f.name), (pl.DataFrame, pl.LazyFrame))
        }
        return {**fields, "file": f"{src.path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"}

    payload = [described(src1), described(src2), repr(req.spec), repr(req.side1)]
    payload += [repr(req.side2), *map(repr, extra)]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()[:16]


def _checkpointed(done: Path, work: Callable[[], None]) -> bool:
    """Run ``work`` unless ``done`` exists, then create it; return whether it ran."""
    if done.exists():
        return False
    work()
    done.touch()
    return True


def match_to_output(
    req: MatchRequest,
    src1: CatalogueSource,
    src2: CatalogueSource,
    *,
    right_suffix: str = "_2",
    source_tags: bool = False,
    hats_split_rows: int = 100_000,
    progress_cb: Callable[[str], None] | None = None,
    resumable: bool = True,
    stilts: Mapping[str, str | None] | None = None,
) -> dict[str, int]:
    """Partition, batch-match, canonicalize, and atomically stream one result.

    With ``req.scratch_dir`` the work is kept in a directory named after the
    request and its inputs (:func:`_spill_key`): the staged inputs and each
    matched zone are checkpointed, so rerunning an interrupted match resumes
    it. The directory is removed once the output is written. Without
    ``scratch_dir``, or with ``resumable=False`` (a scratch directory that
    does not outlive the call), the work goes to a temporary directory.
    ``stilts`` are the settings of ``engine="stilts"`` (:func:`~xmatcher.matchers.sky_match`).

    A ``.hats`` output is the Parquet result converted by the streaming HATS
    writer of :func:`xmatcher.convert.convert`, with batches sized from the
    budget and partitions of at most ``hats_split_rows`` rows.  Rows of an
    outer join without a catalogue-1 position are placed by catalogue 2's
    (``_union_ra``/``_union_dec``, as the in-memory writer does).
    """
    if req.output_file is None:
        raise CrossMatchError(
            "A bounded-memory match requires output_file so results can be streamed without "
            "materialising the final table."
        )
    out = io_utils.output_path(req.output_file)
    if out.suffix.lower() not in _SUPPORTED_OUTPUT_SUFFIXES:
        raise CrossMatchError(
            f"Bounded-memory output supports .parquet, .csv and .hats only; got '{out.suffix}'."
        )
    io_utils.check_output(out)
    _validate_semantics(req, src1, src2)

    budget = int(req.memory_budget_bytes or 0)
    estimated = projected_input_bytes(src1, req.side1, req.spec, side=0) + projected_input_bytes(
        src2, req.side2, req.spec, side=1
    )
    order = _resolve_order(req.partition_order, estimated, budget)
    n_dec = 1 << order
    n_ra = 1 << (order + 1)

    scratch_parent = Path(req.scratch_dir).expanduser() if req.scratch_dir else None
    resume_root = None
    if scratch_parent is not None:
        scratch_parent.mkdir(parents=True, exist_ok=True)
        if resumable:
            key = _spill_key(req, src1, src2, order, right_suffix, source_tags)
            resume_root = scratch_parent / f"xmatcher-spill-{key}"
    out.parent.mkdir(parents=True, exist_ok=True)
    hats_out = out.suffix.lower() == ".hats"
    # A HATS output is converted from a Parquet result staged beside it.
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out.stem}.xmatcher-",
        suffix=".parquet" if hats_out else out.suffix,
        dir=out.parent,
    )
    os.close(fd)
    temp_out = Path(temp_name)
    temp_out.unlink()

    stats = {
        "memory_budget_bytes": budget,
        "estimated_input_bytes": estimated,
        "partition_order": order,
        "partitions_matched": 0,
        "batch_pairs": 0,
        "peak_proxy_bytes": 0,
        "observed_batch_bytes": 0,
        "minimum_batch_proxy_bytes": 0,
        "partitions_resumed": 0,
        "estimated_candidate_rows": 0,
        "estimated_candidate_bytes": 0,
    }

    def report(message: str) -> None:
        if progress_cb is not None:
            progress_cb(message)

    temporary = None
    if resume_root is None:
        temporary = tempfile.TemporaryDirectory(prefix="xmatcher-spill-", dir=scratch_parent)
        root = Path(temporary.name)
    else:
        root = resume_root
        if root.exists():
            logger.info("Resuming the bounded-memory match kept in %s.", root)
        root.mkdir(exist_ok=True)
    finished = False
    try:
        left_dir = root / "left"
        right_dir = root / "right"
        candidates_dir = root / "candidates"
        candidates_dir.mkdir(exist_ok=True)

        effective_spec, left_lf, right_lf, max_halo_arcsec = _prepare_inputs(req, src1, src2)
        catalogue1, catalogue2 = src1, src2
        if effective_spec.target_epoch is not None:
            src1, src2 = epoch_source(src1), epoch_source(src2)
        left_count = left_lf.select(pl.len()).collect(engine="streaming").item()
        right_count = right_lf.select(pl.len()).collect(engine="streaming").item()
        report("Bounded-memory match: partitioning the inputs")
        outer = req.spec.keep_rows == "all-sources"
        for count, other, lf, target, src, row in (
            (left_count, right_count, left_lf, left_dir, src1, _LEFT_ROW),
            (right_count, left_count, right_lf, right_dir, src2, _RIGHT_ROW),
        ):
            if count and (other or outer):

                def stage(lf=lf, target=target, src=src, row=row) -> None:
                    shutil.rmtree(target, ignore_errors=True)
                    _stage(lf, target, src, row, n_dec, n_ra)

                _checkpointed(target.with_name(f"{target.name}.done"), stage)

        if left_count and right_count:
            left_zones, right_zones = (
                {zone: path for zone, path in _zone_paths(side).items() if zone != _NO_POSITION}
                for side in (left_dir, right_dir)
            )
            rows = _estimate_candidates(
                left_zones, right_zones, src1, src2, effective_spec, n_ra, max_halo_arcsec, budget
            )
            pair_bytes = _row_bytes(left_lf) + _row_bytes(right_lf) + 24
            size = rows * pair_bytes
            stats["estimated_candidate_rows"], stats["estimated_candidate_bytes"] = rows, size
            # One pair is the least any batch holds, whatever the budget.
            _check_candidate_room(
                rows, size, max(budget, pair_bytes), root, out, effective_spec, hats=hats_out
            )
            for k, (left_zone, left_path) in enumerate(left_zones.items(), start=1):
                report(f"Bounded-memory match: zone {k}/{len(left_zones)}")
                relevant = [
                    path
                    for zone, path in right_zones.items()
                    if _zones_within(left_zone, zone, n_ra, max_halo_arcsec / 3600.0)
                ]
                if not relevant:
                    continue
                # A zone's candidates appear under their final name only
                # once complete, so a resumed run redoes a partial zone.
                zone_dir = candidates_dir / f"z{left_zone:09d}"
                if zone_dir.is_dir():
                    stats["partitions_resumed"] += 1
                    continue
                partial = candidates_dir / f"partial-z{left_zone:09d}"
                shutil.rmtree(partial, ignore_errors=True)
                partial.mkdir()
                stats["partitions_matched"] += 1
                fragment = 0
                for right_path in relevant:
                    fragment = _match_partition_pair(
                        left_path,
                        right_path,
                        partial,
                        fragment,
                        req,
                        effective_spec,
                        src1,
                        src2,
                        max_halo_arcsec,
                        budget,
                        right_suffix,
                        stats,
                        stilts or {},
                    )
                partial.rename(zone_dir)

        fragments = sorted(candidates_dir.glob("z*/*.parquet"))
        if not fragments:
            fragments = [candidates_dir / "empty.parquet"]
            _write_empty_candidate(
                left_lf,
                right_lf,
                fragments[0],
                src1,
                src2,
                effective_spec,
                max_halo_arcsec,
                right_suffix,
            )

        report("Bounded-memory match: writing the output")
        canonical = _canonical_pairs(pl.scan_parquet(fragments, glob=False), effective_spec)
        if effective_spec.keep_rows == "all-sources":
            canonical_path = root / "canonical.parquet"
            canonical.sink_parquet(canonical_path, engine="streaming")
            result_lf = _outer_result(
                pl.scan_parquet(canonical_path, glob=False),
                left_lf,
                right_lf,
                left_dir,
                right_dir,
                root,
                right_suffix,
                source_tags=source_tags,
            )
        else:
            result_lf = _public_result(canonical)
        if hats_out:
            _write_hats(
                result_lf,
                temp_out,
                out,
                left_lf,
                right_lf,
                catalogue1,
                catalogue2,
                req,
                right_suffix,
                hats_split_rows,
            )
        else:
            io_utils.write_frame(result_lf, temp_out)
            os.replace(temp_out, out)
        finished = True
    finally:
        temp_out.unlink(missing_ok=True)
        if temporary is not None:
            temporary.cleanup()
        elif finished:
            shutil.rmtree(root, ignore_errors=True)
        else:
            logger.warning(
                "Bounded-memory match interrupted; its work is kept in %s and the same "
                "request resumes from it.",
                root,
            )
    logger.info(
        "Bounded-memory match wrote %s (order=%d, peak proxy=%d/%d bytes).",
        out,
        order,
        stats["peak_proxy_bytes"],
        budget,
    )
    return stats


def _validate_semantics(req: MatchRequest, src1: CatalogueSource, src2: CatalogueSource) -> None:
    _validate_coordinate_frames([src1, src2], target_epoch=req.spec.target_epoch)
    capabilities.require("spill", capabilities.request_features(req))
    if req.spec.target_epoch is not None and req.spec.target_epoch <= 0:
        raise OptionError("target_epoch must be a finite positive Julian year.")
    for src in (src1, src2):
        require_positions(src, src.columns())


def _resolve_order(value: str | int, estimated: int, budget: int) -> int:
    if value == "auto":
        target_cells = max(1, math.ceil(estimated / max(1, budget // 2)))
        return min(10, max(0, math.ceil(math.log(max(1, target_cells / 2), 4))))
    try:
        order = int(value)
    except (TypeError, ValueError) as exc:
        raise OptionError("partition_order must be 'auto' or a non-negative integer.") from exc
    if order < 0 or order > 12:
        raise OptionError("partition_order must be between 0 and 12.")
    return order


def _required_columns(
    schema_names: list[str],
    src: CatalogueSource,
    overrides: SideOverrides,
    spec: MatchSpec,
    *,
    side: int,
) -> list[str]:
    requested = list(overrides.columns) if overrides.columns else list(schema_names)
    required = match_columns(src, spec, side=side)
    if spec.target_epoch is not None and spec.match_method == "scaled-positional-errors":
        # The epoch-propagated covariance reads the five-parameter terms.
        required.update(dict.fromkeys((src.astrometric_covariance_columns or {}).values(), ""))
    if spec.pm_prior and spec.pm_prior_magnitude_column in schema_names:
        # The drift prior scales with magnitude where a catalogue holds it.
        required[spec.pm_prior_magnitude_column] = ""
    selected_set = set(requested) | set(required)
    missing = selected_set - set(schema_names)
    if missing:
        raise InputError(
            f"columns_<n> names columns not in '{src.name}': {', '.join(sorted(missing))}",
            source=src.name,
        )
    selected = [name for name in schema_names if name in selected_set]
    reserved = [name for name in selected if name.startswith(_INTERNAL_PREFIX)]
    if reserved:
        raise CrossMatchError(f"Input uses reserved bounded-memory columns: {reserved}")
    return selected


def _prepare_inputs(
    req: MatchRequest,
    src1: CatalogueSource,
    src2: CatalogueSource,
) -> tuple[MatchSpec, pl.LazyFrame, pl.LazyFrame, float]:
    spec = req.spec
    require_error_columns(spec, src1, src2)

    names1 = src1.lazy().collect_schema().names()
    names2 = src2.lazy().collect_schema().names()
    _require_declared_columns(names1, names2, src1, src2, spec)
    lf1 = src1.lazy().select(_required_columns(names1, src1, req.side1, spec, side=0))
    lf2 = src2.lazy().select(_required_columns(names2, src2, req.side2, spec, side=1))
    _validate_coordinates(lf1, src1)
    _validate_coordinates(lf2, src2)
    if spec.target_epoch is not None:
        # Repartition the moved positions, rather than guessing a motion halo.
        lf1, lf2 = (
            align_to_epoch(
                lf,
                src,
                spec.target_epoch,
                match_method=spec.match_method,
                pm_prior=spec.pm_prior,
                magnitude_column=spec.pm_prior_magnitude_column,
                require_motion=spec.require_motion,
            )
            for lf, src in ((lf1, src1), (lf2, src2))
        )
    if spec.match_method == "angular-separation":
        return spec, lf1, lf2, float(spec.radius_arcsec)

    lf1 = _with_sigma(lf1, src1, _LEFT_SIGMA, aligned=spec.target_epoch is not None)
    lf2 = _with_sigma(lf2, src2, _RIGHT_SIGMA, aligned=spec.target_epoch is not None)
    _validate_sigma(lf1, _LEFT_SIGMA, src1)
    _validate_sigma(lf2, _RIGHT_SIGMA, src2)
    max_left = lf1.select(pl.col(_LEFT_SIGMA).max()).collect(engine="streaming").item()
    max_right = lf2.select(pl.col(_RIGHT_SIGMA).max()).collect(engine="streaming").item()
    max_halo = spec.max_normalized_offset * (float(max_left or 0.0) + float(max_right or 0.0))
    # Hard ceiling: scaled-positional-errors may only narrow the requested radius (matches fast/torchsky/zone).
    if spec.radius_arcsec is not None:
        max_halo = min(max_halo, float(spec.radius_arcsec))
    # The halo is 0 without rows or with every error 0, and a radius is positive.
    return spec, lf1, lf2, max(max_halo, _MIN_RADIUS_ARCSEC)


def _with_sigma(
    lf: pl.LazyFrame, src: CatalogueSource, alias: str, *, aligned: bool
) -> pl.LazyFrame:
    """Each row's radial positional uncertainty (arcsec) in ``alias``.

    The in-memory rule (:func:`~xmatcher.positions._pos_sigma_values`):
    the epoch-propagated uncertainty of aligned rows, otherwise the declared
    errors, astrometric covariance or default error, batch by batch.
    """
    if aligned:
        return lf.with_columns(pl.col(_EPOCH_SIGMA).alias(alias))
    schema = lf.collect_schema()

    def sigma(batch: pl.DataFrame) -> pl.DataFrame:
        values = _pos_sigma_values(batch, src)
        if values is None:
            values = np.full(batch.height, np.nan)
        return batch.with_columns(pl.Series(alias, values, dtype=pl.Float64))

    return lf.map_batches(
        sigma,
        schema=pl.Schema({**schema, alias: pl.Float64}),
        streamable=True,
        predicate_pushdown=False,
        projection_pushdown=False,
        slice_pushdown=False,
    )


def _validate_coordinates(lf: pl.LazyFrame, src: CatalogueSource) -> None:
    """Reject invalid coordinates, and report the rows that have none (as ``sky_match``)."""
    ra, dec = _coordinates(src)
    placed = ra.is_not_null() & dec.is_not_null()
    invalid = placed & (~ra.is_finite() | ~dec.is_finite() | (dec.abs() > 90.0))
    rows, missing, bad = (
        lf.select(pl.len(), (~placed).sum().alias("missing"), invalid.sum().alias("bad"))
        .collect(engine="streaming")
        .row(0)
    )
    if bad:
        raise CrossMatchError(
            f"'{src.name}' contains {bad} invalid RA/Dec row(s); coordinates must be "
            "finite and declination must lie in [-90, 90] degrees."
        )
    if missing:
        logger.warning(
            "'%s': %d of %d rows have no position and are left unmatched.",
            src.name,
            missing,
            rows,
        )


def _coordinates(src: CatalogueSource) -> tuple[pl.Expr, pl.Expr]:
    """RA and Dec in degrees; null where the row has none."""
    assert src.ra_column and src.dec_column
    return (
        pl.col(src.ra_column).cast(pl.Float64).fill_nan(None),
        pl.col(src.dec_column).cast(pl.Float64).fill_nan(None),
    )


def _stage(
    lf: pl.LazyFrame,
    target: Path,
    src: CatalogueSource,
    row_column: str,
    n_dec: int,
    n_ra: int,
) -> None:
    ra, dec = _coordinates(src)
    dec_width = 180.0 / n_dec
    ra_width = 360.0 / n_ra
    dec_bin = ((dec + 90.0) / dec_width).floor().clip(0, n_dec - 1).cast(pl.Int64)
    ra_bin = ((ra % 360.0) / ra_width).floor().clip(0, n_ra - 1).cast(pl.Int64)
    zone = (dec_bin * n_ra + ra_bin).fill_null(_NO_POSITION)
    staged = lf.with_row_index(row_column).with_columns(zone.alias(_ZONE))
    staged.sink_parquet(
        pl.PartitionBy(target, key=_ZONE, include_key=True),
        mkdir=True,
        maintain_order=True,
        engine="streaming",
    )


def _zones_within(zone1: int, zone2: int, n_ra: int, radius_deg: float) -> bool:
    """Whether a position in ``zone1`` can have one in ``zone2`` within ``radius_deg``.

    True for every two zones that hold such a pair, and for some that do not.
    """
    width = 360.0 / n_ra  # degrees, of a declination band and of an RA cell
    radius = radius_deg * (1.0 + 1e-9) + 1e-9
    band1, band2 = zone1 // n_ra, zone2 // n_ra
    if abs(band1 - band2) > math.floor(radius / width) + 1:
        return False
    # The radius spans the most RA at the edge of zone 1 nearest a pole.
    edge = max(abs(band1 * width - 90.0), abs((band1 + 1) * width - 90.0))
    if edge + radius >= 90.0:
        return True
    reach = math.degrees(math.asin(math.sin(math.radians(radius)) / math.cos(math.radians(edge))))
    apart = abs(zone1 % n_ra - zone2 % n_ra)
    return min(apart, n_ra - apart) <= math.floor(reach / width) + 1


def _zone_paths(root: Path, zone_column: str = _ZONE) -> dict[int, Path]:
    return {
        int(path.name.split("=", 1)[1]): path
        for path in sorted(root.glob(f"{zone_column}=*"))
        if path.is_dir()
    }


def _scan_partition(path: Path) -> pl.LazyFrame:
    return pl.scan_parquet(sorted(path.glob("*.parquet")), glob=False)


def _row_count(path: Path) -> int:
    return int(_scan_partition(path).select(pl.len()).collect(engine="streaming").item())


def _bytes_per_row(path: Path, rows: int) -> int:
    """Bytes per row of a staged zone, the larger of its size on disk and in memory."""
    size = sum(file.stat().st_size for file in path.glob("*.parquet"))
    return max(32, math.ceil(size / max(1, rows)), _row_bytes(_scan_partition(path)))


def _row_bytes(lf: pl.LazyFrame) -> int:
    """In-memory bytes per row of ``lf``, from its first rows."""
    sample = lf.head(1024).collect(engine="streaming")
    return max(8, math.ceil(sample.estimated_size() / max(1, sample.height)))


def _slices(rows: int, batch_rows: int) -> Iterable[tuple[int, int]]:
    for offset in range(0, rows, batch_rows):
        yield offset, min(batch_rows, rows - offset)


def _pair_slices(counts: np.ndarray, max_pairs: int) -> Iterable[tuple[int, int, int]]:
    """Consecutive runs of rows holding at most ``max_pairs`` pairs, or one row.

    ``counts`` is the number of pairs of each row. Yields the first row, the
    number of rows and their pairs; runs without a pair are left out.
    """
    total = np.concatenate(([0], np.cumsum(counts)))
    start = 0
    while start < counts.size:
        stop = int(np.searchsorted(total, total[start] + max_pairs, side="right")) - 1
        stop = max(start + 1, stop)
        pairs = int(total[stop] - total[start])
        if pairs:
            yield start, stop - start, pairs
        start = stop


def _candidate_find(spec: MatchSpec) -> str:
    """The candidates a zone pair keeps: every pair, or each batch's best."""
    return (
        "all"
        if spec.matches == "all" or spec.match_method == "scaled-positional-errors"
        else "best"
    )


def _estimate_candidates(
    left_zones: dict[int, Path],
    right_zones: dict[int, Path],
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    n_ra: int,
    search_arcsec: float,
    budget: int,
) -> int:
    """Estimated candidate rows of the zone matches.

    Each zone's rows are counted on a grid of cells twice the search radius
    ``h`` on a side (coarser where the counts would not fit the budget); a
    cell holding ``n1`` and ``n2`` rows of the two
    catalogues gives ``n1 * n2 * pi h**2 / area`` pairs, as for locally
    uniform densities, so a dense field shows as many pairs.  A zone's best
    candidates are at most its left rows.
    """
    h_deg = search_arcsec / 3600.0
    cap = math.pi * h_deg * h_deg
    n_dec = n_ra // 2
    band = 180.0 / n_dec
    ra_width = 360.0 / n_ra
    best = _candidate_find(spec) == "best"
    rows = 0.0
    for zone, left_path in left_zones.items():
        right_path = right_zones.get(zone)
        if right_path is None:
            continue
        low = math.radians(-90.0 + (zone // n_ra) * band)
        high = math.radians(-90.0 + (zone // n_ra + 1) * band)
        area = ra_width * (math.sin(high) - math.sin(low)) * (180.0 / math.pi)
        # A zone's counts (two keys and a count, 24 bytes a cell) fit the
        # budget: its rows bound the cells it occupies, and a coarser grid
        # bounds them where they do not.
        side = 2.0 * h_deg
        if (_row_count(left_path) + _row_count(right_path)) * 24 > budget:
            side = max(side, math.sqrt(area * 24.0 / max(1, budget)))
        cell_area = min(side * side, area)

        joined = (
            _cell_counts(left_path, src1, side, "n1")
            .join(_cell_counts(right_path, src2, side, "n2"), on=["y", "x"])
            .select((pl.col("n1") * pl.col("n2")).sum().alias("pairs"), pl.col("n1").sum())
            .collect(engine="streaming")
        )
        pairs = float(joined["pairs"][0] or 0.0) * min(1.0, cap / cell_area)
        rows += min(pairs, float(joined["n1"][0] or 0.0)) if best else pairs
    return math.ceil(rows)


def _cell_counts(path: Path, src: CatalogueSource, side: float, name: str) -> pl.LazyFrame:
    """A staged zone's rows per grid cell of ``side`` degrees, in column ``name``."""
    assert src.ra_column and src.dec_column
    dec = pl.col(src.dec_column).cast(pl.Float64)
    ra = pl.col(src.ra_column).cast(pl.Float64)
    return (
        _scan_partition(path)
        .select(
            ((dec + 90.0) / side).floor().cast(pl.Int64).alias("y"),
            (ra * (dec * (math.pi / 180.0)).cos() / side).floor().cast(pl.Int64).alias("x"),
        )
        .group_by("y", "x")
        .agg(pl.len().cast(pl.Float64).alias(name))
    )


def _check_candidate_room(
    rows: int,
    size: int,
    limit: int,
    root: Path,
    out: Path,
    spec: MatchSpec,
    *,
    hats: bool = False,
) -> None:
    """Refuse a match whose estimated candidates do not fit the free disk,
    and report those beyond the memory budget before any zone is matched.

    The candidates are written to the scratch directory, then ordered into
    the output (through a canonical copy for the outer joins): a dense field
    or a wide radius can need more disk than is free, which is an error (a
    ``hats`` output is staged as Parquet beside it, then converted).
    Ordering them holds them in memory: beyond ``limit`` (the memory budget,
    or one pair's bytes when a pair alone exceeds it) that is a warning.
    """
    copies = 2 if spec.keep_rows == "all-sources" else 1
    needs = {root: size * copies, out.parent: size * (2 if hats else 1)}
    devices: dict[int, tuple[Path, int]] = {}
    for path, need in needs.items():
        device = path.stat().st_dev
        first, total = devices.get(device, (path, 0))
        devices[device] = (first, total + need)
    for path, need in devices.values():
        free = shutil.disk_usage(path).free
        if need > free:
            raise CrossMatchError(
                f"The bounded-memory match would write about {rows:,} candidate pairs "
                f"(~{_human_bytes(need)}) to {path}, which has {_human_bytes(free)} free. "
                "Narrow radius_arcsec, or put the output and scratch_dir on a larger disk."
            )
    if size > limit:
        logger.warning(
            "The bounded-memory match estimates about %s candidate pairs (~%s), more than "
            "memory_budget_bytes (%s): ordering them into the output may hold them in memory. "
            "Raise memory_budget_bytes or narrow radius_arcsec.",
            f"{rows:,}",
            _human_bytes(size),
            f"{limit:,}",
        )


def _human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"  # pragma: no cover - the loop returns


def _match_partition_pair(
    left_path: Path,
    right_path: Path,
    candidates_dir: Path,
    fragment: int,
    req: MatchRequest,
    spec: MatchSpec,
    src1: CatalogueSource,
    src2: CatalogueSource,
    max_halo_arcsec: float,
    budget: int,
    right_suffix: str,
    stats: dict[str, int],
    stilts: Mapping[str, str | None],
) -> int:
    left_rows = _row_count(left_path)
    right_rows = _row_count(right_path)
    if not left_rows or not right_rows:
        return fragment
    left_bpr = _bytes_per_row(left_path, left_rows)
    right_bpr = _bytes_per_row(right_path, right_rows)
    pair_bpr = left_bpr + right_bpr + 24

    # Up to a quarter of the budget holds each side's rows, the rest their pairs.
    matches = _candidate_find(spec)
    share = budget // 4
    left_batch_rows = max(1, min(share, budget - right_bpr - pair_bpr) // left_bpr)
    left_bytes = left_batch_rows * left_bpr
    right_batch_rows = max(1, min(share, budget - left_bytes - pair_bpr) // right_bpr)
    max_pairs = max(1, (budget - left_bytes - right_batch_rows * right_bpr) // pair_bpr)
    # A single left row can pair with every right row of a batch.
    if matches == "all":
        right_batch_rows = min(right_batch_rows, max_pairs)
    else:
        left_batch_rows = min(left_batch_rows, max_pairs)
    stats["minimum_batch_proxy_bytes"] = max(
        stats["minimum_batch_proxy_bytes"], left_bpr + right_bpr + pair_bpr
    )

    candidate_spec = dataclasses.replace(
        spec,
        match_method="angular-separation",
        radius_arcsec=max_halo_arcsec,
        matches=matches,
        keep_rows="matched",
        prior_columns=[],
        # Positions (and the drift prior) were aligned before spatial staging.
        target_epoch=None,
        pm_prior=False,
        pm_prior_magnitude_column=None,
    )
    engine = "fast" if req.engine == "auto" else req.engine
    for left_offset, left_len in _slices(left_rows, left_batch_rows):
        left = _scan_partition(left_path).slice(left_offset, left_len).collect(engine="streaming")
        for right_offset, right_len in _slices(right_rows, right_batch_rows):
            right = (
                _scan_partition(right_path)
                .slice(right_offset, right_len)
                .collect(engine="streaming")
            )
            parts: Iterable[tuple[int, int, int]] = [(0, left_len, left_len)]
            if matches == "all":
                counts = _pair_counts(left, right, src1, src2, max_halo_arcsec)
                parts = _pair_slices(counts, max_pairs)
            for start, length, pairs in parts:
                stats["batch_pairs"] += 1
                rows = left.slice(start, length)
                observed = int(left.estimated_size() + right.estimated_size())
                stats["peak_proxy_bytes"] = max(
                    stats["peak_proxy_bytes"],
                    left_len * left_bpr + right_len * right_bpr + pairs * pair_bpr,
                )
                result = sky_match(
                    src1,
                    src2,
                    rows.lazy(),
                    right.lazy(),
                    candidate_spec,
                    engine=engine,
                    right_suffix=right_suffix,
                    **stilts,
                ).collect()
                if spec.match_method == "scaled-positional-errors":
                    limit = spec.max_normalized_offset * (
                        pl.col(_LEFT_SIGMA) + pl.col(_RIGHT_SIGMA)
                    )
                    if spec.radius_arcsec is not None:
                        # Rank like the in-memory engines: θ / min(N·σ_pair, R).
                        limit = pl.min_horizontal(limit, pl.lit(float(spec.radius_arcsec)))
                    result = result.filter(pl.col("sep_arcsec") <= limit).with_columns(
                        (pl.col("sep_arcsec") / limit).alias(_RANK)
                    )
                else:
                    result = result.with_columns(pl.col("sep_arcsec").alias(_RANK))
                observed += int(result.estimated_size())
                stats["observed_batch_bytes"] = max(stats["observed_batch_bytes"], observed)
                if result.height:
                    result.write_parquet(candidates_dir / f"{fragment:08d}.parquet")
                    fragment += 1
    return fragment


def _pair_counts(
    left: pl.DataFrame,
    right: pl.DataFrame,
    src1: CatalogueSource,
    src2: CatalogueSource,
    radius_arcsec: float,
) -> np.ndarray:
    """The number of right rows within the radius of each left row."""

    def positions(frame: pl.DataFrame, src: CatalogueSource) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = frame.select(*(expr.alias(str(i)) for i, expr in enumerate(_coordinates(src))))
        return ra.to_numpy(), dec.to_numpy()

    return _SkySearch(*positions(right, src2)).count(*positions(left, src1), radius_arcsec)


def _write_empty_candidate(
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    output: Path,
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    max_halo_arcsec: float,
    right_suffix: str,
) -> None:
    empty_left = (
        left_lf.with_row_index(_LEFT_ROW)
        .with_columns(pl.lit(0, dtype=pl.Int64).alias(_ZONE))
        .head(0)
    )
    empty_right = (
        right_lf.with_row_index(_RIGHT_ROW)
        .with_columns(pl.lit(0, dtype=pl.Int64).alias(_ZONE))
        .head(0)
    )
    empty_spec = dataclasses.replace(
        spec,
        match_method="angular-separation",
        radius_arcsec=max_halo_arcsec,
        matches="all",
        keep_rows="matched",
    )
    empty = sky_match(
        src1,
        src2,
        empty_left,
        empty_right,
        empty_spec,
        engine="fast",
        right_suffix=right_suffix,
    ).collect()
    empty.with_columns(pl.lit(None, dtype=pl.Float64).alias(_RANK)).write_parquet(output)


def _result_names(
    left_lf: pl.LazyFrame, right_lf: pl.LazyFrame, right_suffix: str
) -> tuple[dict[str, str], dict[str, str]]:
    """The left and right columns renamed in the result."""
    return result_names(
        [*left_lf.collect_schema().names(), _LEFT_ROW, _ZONE],
        [*right_lf.collect_schema().names(), _RIGHT_ROW, _ZONE],
        right_suffix=right_suffix,
    )


def _write_hats(
    result_lf: pl.LazyFrame,
    staged: Path,
    out: Path,
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    src1: CatalogueSource,
    src2: CatalogueSource,
    req: MatchRequest,
    right_suffix: str,
    hats_split_rows: int,
) -> None:
    """Write the result as a HATS tree: staged as Parquet, then converted in batches."""
    from .convert import convert  # noqa: PLC0415 - convert imports the matchers

    assert src1.ra_column and src1.dec_column and src2.ra_column and src2.dec_column
    ra, dec = src1.ra_column, src1.dec_column
    if req.spec.keep_rows == "all-sources":
        _, rename = _result_names(left_lf, right_lf, right_suffix)
        fallback = [
            (
                rename.get(src2.ra_column, src2.ra_column),
                rename.get(src2.dec_column, src2.dec_column),
            )
        ]
        placed, ra, dec = io_utils._with_union_position(result_lf, ra, dec, fallback)
        result_lf = io_utils.to_lazy(placed)
    io_utils.write_frame(result_lf, staged)
    budget = int(req.memory_budget_bytes or 0)
    row = max(1, _row_bytes(pl.scan_parquet(staged, glob=False)))
    batch_rows = max(1, budget // (4 * row))
    convert(
        staged,
        out,
        ra_column=ra,
        dec_column=dec,
        hats_split_rows=hats_split_rows,
        batch_rows=batch_rows,
        spill_rows=max(batch_rows, budget // (2 * row)),
        overwrite=True,
        # The positions are the catalogue's, also after a match at a target epoch;
        # those of an outer join are at the epochs of both catalogues.
        epoch=None if req.spec.keep_rows == "all-sources" else src1.epoch,
    )


def _canonical_pairs(lf: pl.LazyFrame, spec: MatchSpec) -> pl.LazyFrame:
    pair_order = [_LEFT_ROW, _RIGHT_ROW, _RANK, "sep_arcsec"]
    lf = lf.sort(pair_order).unique(subset=[_LEFT_ROW, _RIGHT_ROW], keep="first")
    if spec.matches == "best":
        lf = lf.sort([_LEFT_ROW, _RANK, "sep_arcsec", _RIGHT_ROW]).unique(
            subset=[_LEFT_ROW], keep="first"
        )
    return lf.sort([_LEFT_ROW, _RIGHT_ROW])


def _public_result(lf: pl.LazyFrame) -> pl.LazyFrame:
    internal = (_INTERNAL_PREFIX, _EPOCH_PREFIX)
    return lf.drop([name for name in lf.collect_schema().names() if name.startswith(internal)])


def _outer_result(
    matched: pl.LazyFrame,
    left_lf: pl.LazyFrame,
    right_lf: pl.LazyFrame,
    left_dir: Path,
    right_dir: Path,
    root: Path,
    right_suffix: str,
    *,
    source_tags: bool,
) -> pl.LazyFrame:
    """Append deterministic source-order islands without global row-ID state."""
    right_zone = f"{_ZONE}{right_suffix}"
    left_ids_dir = root / "matched-left"
    right_ids_dir = root / "matched-right"
    _stage_matched_ids(matched, left_ids_dir, _LEFT_ROW, _ZONE)
    _stage_matched_ids(matched, right_ids_dir, _RIGHT_ROW, right_zone)

    left_only_dir = _fresh(root / "left-only")
    right_only_dir = _fresh(root / "right-only")
    left_rename, right_rename = _result_names(left_lf, right_lf, right_suffix)
    _write_unmatched(left_dir, left_ids_dir, left_only_dir, _LEFT_ROW, rename=left_rename)
    _write_unmatched(
        right_dir,
        right_ids_dir,
        right_only_dir,
        _RIGHT_ROW,
        matched_zone_column=right_zone,
        rename=right_rename,
    )

    empty_left = (
        left_lf.with_row_index(_LEFT_ROW)
        .with_columns(pl.lit(None, dtype=pl.Int64).alias(_ZONE))
        .head(0)
        .rename(left_rename)
    )
    empty_right = (
        right_lf.with_row_index(_RIGHT_ROW)
        .with_columns(pl.lit(None, dtype=pl.Int64).alias(_ZONE))
        .head(0)
    )
    empty_right = empty_right.rename(right_rename)
    parts = [
        matched.with_columns(pl.lit(0, dtype=pl.Int8).alias(_RESULT_GROUP)),
        _scan_or_empty(left_only_dir, empty_left).with_columns(
            pl.lit(1, dtype=pl.Int8).alias(_RESULT_GROUP)
        ),
        _scan_or_empty(right_only_dir, empty_right).with_columns(
            pl.lit(2, dtype=pl.Int8).alias(_RESULT_GROUP)
        ),
    ]
    result = pl.concat(parts, how="diagonal_relaxed")
    if source_tags:
        # An input's own column of that name (an earlier union) is kept, renamed.
        renamed, _ = result_names(result.collect_schema().names(), [], ("_src_cats",))
        result = result.rename(renamed).with_columns(
            pl.when(pl.col(_RESULT_GROUP) == 0)
            .then(pl.lit("1+2"))
            .when(pl.col(_RESULT_GROUP) == 1)
            .then(pl.lit("1"))
            .otherwise(pl.lit("2"))
            .alias("_src_cats")
        )
    return _public_result(result.sort([_RESULT_GROUP, _LEFT_ROW, _RIGHT_ROW]))


def _fresh(directory: Path) -> Path:
    """An empty directory: an interrupted run may have left a partial one."""
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir()
    return directory


def _stage_matched_ids(
    matched: pl.LazyFrame,
    target: Path,
    row_column: str,
    zone_column: str,
) -> None:
    _fresh(target)
    matched.select(row_column, zone_column).sink_parquet(
        pl.PartitionBy(target, key=zone_column, include_key=True),
        mkdir=True,
        maintain_order=True,
        engine="streaming",
    )


def _write_unmatched(
    source_dir: Path,
    matched_ids_dir: Path,
    target: Path,
    row_column: str,
    *,
    matched_zone_column: str = _ZONE,
    rename: dict[str, str] | None = None,
) -> None:
    matched_zones = _zone_paths(matched_ids_dir, matched_zone_column)
    for zone, source_path in _zone_paths(source_dir).items():
        source = _scan_partition(source_path)
        matched_path = matched_zones.get(zone)
        if matched_path is not None:
            # the anti-join holds IDs for one sky zone; if a single zone
            # exceeds RAM, subpartition these markers by original row-ID range.
            matched_ids = _scan_partition(matched_path).select(row_column).unique()
            source = source.join(matched_ids, on=row_column, how="anti")
        if rename:
            overlaps = set(source.collect_schema().names()) & set(rename)
            source = source.rename({name: rename[name] for name in overlaps})
        source.sink_parquet(target / f"{zone:08d}.parquet", engine="streaming")


def _scan_or_empty(root: Path, empty: pl.LazyFrame) -> pl.LazyFrame:
    paths = sorted(root.glob("*.parquet"))
    return pl.scan_parquet(paths, glob=False) if paths else empty
