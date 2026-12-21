"""Gaia-anchored crossmatch on a Ray cluster.

``engine="ray-anchor"`` treats the first catalogue as the *anchor* (normally
Gaia DR3) and every later catalogue as a survey.  The output has exactly one
row per anchor source: the anchor's selected columns are kept and each survey
contributes its best counterpart plus a small ambiguity block.  Anchor and
survey coordinates are propagated to ``target_epoch`` when one is requested,
so the anchor's coordinate columns hold the epoch-adjusted position:

``<survey>_sep_arcsec``
    Separation of the best counterpart, arcsec (null when unmatched).
``<survey>_sep_second``
    Separation of the second nearest counterpart inside the radius, arcsec
    (null when fewer than two candidates).
``<survey>_n_within``
    Number of survey sources inside the match radius.
``<survey>_crowded``
    ``n_within > 1``.
``<survey>_pm_warn``
    The anchor's proper motion moves it by more than half the match radius
    over the anchor-survey epoch baseline (or the epoch baseline is large and
    the anchor has no usable proper motion).
``<survey>_quality``
    ``good``, ``poor``, ``ambiguous``, ``pm_warn``, ``ambiguous+pm_warn``, or
    ``no_match``.

The pipeline mirrors every input into a local HATS tree (the same cache and
resume machinery as ``ray-union``), builds a partition plan once, and runs one
Ray task per anchor partition.  Each task writes its output partition directly
to ``<out>/dataset/Norder=…/Dir=…/Npix=….parquet``; a completed partition is
skipped on a rerun, so an interrupted run resumes without re-reading the sky.

``anchor_partitions`` (CLI ``--anchor-partitions ORDER/PIX,…``) restricts a run
to a subset of anchor partitions, e.g. for a pilot; the output then advertises
the subset in ``properties`` (``xmatcher_anchor_partitions``).  Each task
records its wall time, peak resident memory and, per survey, the candidate
partitions and rows it read (``task_stats`` in ``resume.state``).
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import re
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import _torchsky, matchers, ray_cluster
from .exceptions import CrossMatchError
from .hats_properties import hats_properties
from .ray_union import (
    _GIB,
    _TASK_BASE_BYTES,
    _TREE_METADATA,
    CataloguePlan,
    PartitionPlan,
    _atomic_write_parquet,
    _atomic_write_text,
    _catalogue_root,
    _catalogue_schema,
    _check_coords,
    _cone_ranges,
    _est_rows,
    _footer_row_count,
    _gather_rows,
    _hats_dir,
    _input_fingerprint,
    _list_partitions,
    _local_input_roots,
    _moves,
    _output_lock,
    _partition_index,
    _plan_source,
    _pool_row_bytes,
    _prefetch_est_rows,
    _read_hats_properties,
    _ring_to_nested,
    _row_bytes,
    _sweep_temporaries,
    _validate_partition_inventory,
    _write_hats_tree,
)
from .sources import CatalogueSource
from .storage import LocalStorage, open_storage

logger = logging.getLogger(__name__)

DEFAULT_TASK_ROWS = 2_000_000
DEFAULT_CHUNK_MEMORY_GB = 8.0
#: Candidate halo added to each anchor cone when coordinates are propagated
#: to a target epoch: the anchor and survey motions may each use half of it.
DEFAULT_MOTION_HALO_ARCSEC = 600.0
#: Partition files read concurrently within one task (I/O latency bound).
DEFAULT_READ_THREADS = 8
#: Per-row bytes of one survey's output metadata columns (see
#: :func:`_task_memory_bytes`).
_META_BYTES_PER_ROW = 40
_STATE_NAME = "resume.state"

_LAST_PLAN: AnchorPlan | None = None


def last_plan() -> AnchorPlan | None:
    """Return the most recently built anchor plan (tests / ``doctor``)."""
    return _LAST_PLAN


# --------------------------------------------------------------------------- #
# plan data
# --------------------------------------------------------------------------- #
@dataclass
class AnchorPlan:
    """Picklable plan for one anchor catalogue and N surveys."""

    anchor: CataloguePlan
    surveys: list[CataloguePlan]
    survey_tags: list[str]
    sep_arcsec: float
    #: Motion halo (degrees) beyond ``radius`` in every anchor cone; 0 when no
    #: target epoch is requested.
    delta_deg: float
    out_dir: str
    anchor_id: str
    out_columns: list[str]
    candidates: list[dict[str, list[int]]] = field(default_factory=list)
    target_epoch: float | None = None
    anchor_epoch: float | None = None
    matcher: str = "sky"
    fallback_policy: str = "warn"
    chunk_memory_gb: float = DEFAULT_CHUNK_MEMORY_GB
    task_rows: int = DEFAULT_TASK_ROWS
    #: ``(order, pix)`` of the anchor partitions this plan is restricted to
    #: (``None``: every anchor partition).
    anchor_subset: list[tuple[int, int]] | None = None
    #: Estimated peak resident bytes per anchor partition (same order as
    #: ``anchor.partitions``); used to reserve Ray memory per task.
    task_memory: list[int] = field(default_factory=list)
    read_threads: int = DEFAULT_READ_THREADS


def _task_memory_bytes(
    anchor: CataloguePlan,
    anchor_rows: int,
    surveys: Sequence[CataloguePlan],
    survey_rows: Sequence[int],
    target_epoch: float | None,
) -> int:
    """Estimated peak resident bytes of one anchor task.

    Surveys are read and matched one at a time, so the peak is the output
    frame (anchor rows x the full output width) plus the largest single
    survey: its projected rows counted twice (the per-file frames and their
    concatenation can coexist), its sky index and, when it moves, the
    propagation arrays.  On the Gaia-master pilots this was ~1.1x the
    measured peak RSS of the largest task (59.5 GiB, 289M Euclid DR1
    candidate rows) and ~1.4x that of a many-survey HSC partition (19.6 GiB):
    conservative, so reservations do not overcommit a node.
    """
    out_width = _row_bytes(anchor.dtypes) + sum(
        _row_bytes(s.dtypes) + _META_BYTES_PER_ROW for s in surveys
    )
    largest = max(
        (
            int(rows) * _pool_row_bytes(survey, target_epoch)
            for survey, rows in zip(surveys, survey_rows, strict=True)
        ),
        default=0,
    )
    return int(_TASK_BASE_BYTES + anchor_rows * out_width + largest)


def parse_anchor_partitions(
    value: str | Sequence[str] | Sequence[tuple[int, int]] | None,
) -> list[tuple[int, int]] | None:
    """Parse ``ORDER/PIX`` tokens (comma or space separated) into pairs.

    ``"2/69,6/42837"`` gives ``[(2, 69), (6, 42837)]``; pairs pass through.
    ``None`` or an empty value means "every anchor partition".
    """
    if value is None:
        return None
    items: list[Any]
    if isinstance(value, str):
        items = [t for t in re.split(r"[,\s]+", value.strip()) if t]
    else:
        items = list(value)
    out: list[tuple[int, int]] = []
    for item in items:
        if isinstance(item, str):
            match = re.fullmatch(r"(?:Norder=)?(\d+)/(?:Npix=)?(\d+)", item.strip())
            if match is None:
                raise CrossMatchError(
                    f"anchor partition {item!r}: expected ORDER/PIX (e.g. 2/69 or 6/42837)"
                )
            pair = (int(match.group(1)), int(match.group(2)))
        else:
            order, pix = item
            pair = (int(order), int(pix))
        if pair[0] < 0 or pair[0] > 29 or pair[1] < 0 or pair[1] >= 12 * 4 ** pair[0]:
            raise CrossMatchError(f"anchor partition {pair[0]}/{pair[1]} is not a HEALPix cell")
        if pair not in out:
            out.append(pair)
    return out or None


def _safe_tag(name: str, used: set[str]) -> str:
    base = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower() or "survey"
    tag = base
    n = 2
    while tag in used:
        tag = f"{base}_{n}"
        n += 1
    used.add(tag)
    return tag


def _required_columns(src: CatalogueSource) -> list[str]:
    out: list[str] = []
    for value in (
        src.id_column,
        src.ra_column,
        src.dec_column,
        src.epoch_column,
        src.pm_ra_column,
        src.pm_dec_column,
        src.parallax_column,
        src.radial_velocity_column,
        src.ra_err_column,
        src.dec_err_column,
        src.corr_column,
    ):
        if value:
            out.append(value)
    if src.astrometric_covariance_columns:
        out.extend(src.astrometric_covariance_columns.values())
    return out


def _selected_columns(
    src: CatalogueSource, schema: dict[str, pl.DataType], *, label: str
) -> list[str]:
    columns = list(src.default_columns or schema)
    missing = sorted({c for c in columns if c not in schema})
    if missing:
        raise CrossMatchError(
            f"catalogue '{label}': default_columns name columns missing from the HATS "
            f"schema: {', '.join(missing)}"
        )
    for column in _required_columns(src):
        if column not in columns:
            if column not in schema:
                raise CrossMatchError(
                    f"catalogue '{label}': required column '{column}' is missing from the "
                    "HATS schema"
                )
            columns.append(column)
    # Keep the source order after the requested/default projection.
    selected = set(columns)
    return [c for c in schema if c in selected]


def _build_catalogue_plan(
    src: CatalogueSource,
    *,
    tag: str,
    is_anchor: bool,
    anchor_id_name: str,
    cache_root: str | None,
    hats_threshold: int,
    used: set[str],
) -> CataloguePlan:
    """Plan one input; its output column names are allocated from ``used``
    (the names already taken in the master row) and added to it."""
    root, rel = _catalogue_root(src, cache_root)
    storage = open_storage(root)
    parts = _list_partitions(rel, storage)
    props = _read_hats_properties(storage, rel)
    if not parts:
        raise CrossMatchError(
            f"catalogue '{src.name}' has no HATS partitions under {root!r}/{rel!r}"
        )
    # The anchor defines the master's rows: its footers are all read by the
    # planner anyway, so check them against hats_nrows too.  Survey footers
    # are read lazily, for the partitions a plan selects.
    _validate_partition_inventory(rel, storage, parts, props, source=src.name, count_rows=is_anchor)
    ordering = next((v for k, v in props.items() if k.lower() == "hats_ordering"), "")
    if ordering.upper() == "RING":
        _ring_to_nested(parts)
    parts.sort(key=lambda p: (p.order, p.pix))
    # Row estimates (one footer read each) are made lazily for the partitions a
    # plan actually selects, not for every partition of every input.

    schema_rel = parts[0].rel
    schema = _catalogue_schema(storage, schema_rel)
    if not schema:
        raise CrossMatchError(
            f"cannot read the HATS schema of catalogue '{src.name}' ({root!r}/{schema_rel!r})"
        )

    # Explicit `hats:<url>` sources carry no column metadata.  Infer the
    # geometry and a sensible ID from the HATS properties / schema so the
    # engine works without requiring a YAML entry for every URL.
    inferred_ra = src.ra_column or props.get("hats_col_ra")
    inferred_dec = src.dec_column or props.get("hats_col_dec")
    if not inferred_ra or not inferred_dec:
        from .astro_utils import find_coord_columns

        try:
            inferred_ra, inferred_dec = find_coord_columns(list(schema))
        except Exception as exc:  # noqa: BLE001 - name the catalogue below
            raise CrossMatchError(
                f"catalogue '{src.name}': cannot infer RA/Dec columns; pass ra_column_<n>/dec_column_<n> "
                "(CLI: --ra-column-<n>/--dec-column-<n>) or a configured catalogue entry"
            ) from exc
    inferred_id = src.id_column
    if inferred_id is None:
        for candidate in (
            "source_id",
            "Source",
            "object_id",
            "objID",
            "id",
            "designation",
            "ID",
        ):
            if candidate in schema:
                inferred_id = candidate
                break
    if is_anchor and inferred_id is None:
        raise CrossMatchError(
            f"catalogue '{src.name}': engine='ray-anchor' needs an identifier for the "
            "anchor, so every master row can be keyed. Set `id_column` for this "
            "catalogue (CLI: `--id-column-<n> <column>`) or project one in."
        )
    src = replace(
        src,
        ra_column=inferred_ra,
        dec_column=inferred_dec,
        id_column=inferred_id,
    )
    cols = _selected_columns(src, schema, label=src.name)
    schema = {c: schema[c] for c in cols}

    final_cols: list[str] = []
    for column in cols:
        if is_anchor and column == src.id_column:
            final_cols.append(anchor_id_name)  # reserved by the caller
            continue
        final = column if is_anchor else f"{column}_{tag}"
        while final in used:
            final = f"{final}_x"
        used.add(final)
        final_cols.append(final)

    mapping = dict(zip(cols, final_cols, strict=True))

    def mapped(value: str | None) -> str | None:
        return mapping.get(value, value) if value else None

    ra = mapped(src.ra_column or "ra")
    dec = mapped(src.dec_column or "dec")
    if ra not in final_cols or dec not in final_cols:
        raise CrossMatchError(
            f"catalogue '{src.name}': RA/Dec columns '{src.ra_column}'/'{src.dec_column}' "
            "are not in the selected projection"
        )
    id_col = mapped(src.id_column)
    if is_anchor and src.id_column is not None and id_col != anchor_id_name:
        raise CrossMatchError(
            f"catalogue '{src.name}': anchor id column '{src.id_column}' did not map to "
            f"'{anchor_id_name}'"
        )

    cov = (
        {k: mapping.get(v, v) for k, v in src.astrometric_covariance_columns.items()}
        if src.astrometric_covariance_columns
        else None
    )
    return CataloguePlan(
        name=src.name,
        root=str(storage.root) if isinstance(storage, LocalStorage) else root,
        rel=rel,
        ra=ra,
        dec=dec,
        partitions=parts,
        cols=cols,
        final_cols=final_cols,
        dtypes={final: schema[orig] for orig, final in zip(cols, final_cols, strict=True)},
        ra_err_column=mapped(src.ra_err_column),
        dec_err_column=mapped(src.dec_err_column),
        corr_column=mapped(src.corr_column),
        astrometric_covariance_columns=cov,
        pos_err_units=src.pos_err_units or "arcsec",
        default_pos_error_arcsec=src.default_pos_error_arcsec,
        epoch=src.epoch,
        epoch_column=mapped(src.epoch_column),
        pm_ra_column=mapped(src.pm_ra_column),
        pm_dec_column=mapped(src.pm_dec_column),
        parallax_column=mapped(src.parallax_column),
        radial_velocity_column=mapped(src.radial_velocity_column),
        frame=src.frame or "icrs",
        epoch_unit=src.epoch_unit,
    )


def _survey_meta_columns(tag: str) -> list[str]:
    return [
        f"{tag}_sep_arcsec",
        f"{tag}_sep_second",
        f"{tag}_n_within",
        f"{tag}_crowded",
        f"{tag}_pm_warn",
        f"{tag}_quality",
    ]


def _cell_radius_deg(order: int, pix: int) -> float:
    """Largest angular distance from a HEALPix cell's centre to its boundary.

    The boundary is sampled at the vertices of the cell's descendants three
    orders deeper (eight points per edge), which bounds the curved HEALPix
    edges far more tightly than the corner-to-corner diagonal.
    """
    from .ray_union import _cdshealpix, _pixel_center_deg

    cds = _cdshealpix()
    sub = min(int(order) + 3, 29)
    shift = 2 * (sub - int(order))
    children = np.arange(int(pix) << shift, (int(pix) + 1) << shift, dtype=np.uint64)
    lon, lat = cds.vertices(children, sub)
    lon_v = np.asarray(lon.value, dtype=float).ravel()
    lat_v = np.asarray(lat.value, dtype=float).ravel()
    c_lon, c_lat = (math.radians(v) for v in _pixel_center_deg(int(order), int(pix)))
    cos_d = np.sin(lat_v) * math.sin(c_lat) + np.cos(lat_v) * math.cos(c_lat) * np.cos(
        lon_v - c_lon
    )
    radius = float(np.degrees(np.max(np.arccos(np.clip(cos_d, -1.0, 1.0)))))
    # Sampling error between boundary points is far below 1e-3 of the radius.
    return radius * (1.0 + 1e-3)


def anchor_cone_radius_deg(part: PartitionPlan, sep_arcsec: float, halo_deg: float) -> float:
    """Search-cone radius for one anchor partition: its own centre-to-boundary
    radius plus the match radius and the motion halo (never a global maximum)."""
    return min(180.0, _cell_radius_deg(part.order, part.pix) + sep_arcsec / 3600.0 + halo_deg)


def _candidate_partitions(
    anchor_part: PartitionPlan,
    survey: CataloguePlan,
    *,
    cone_radius_deg: float,
) -> list[int]:
    """Survey partitions whose own cells overlap the anchor partition's cone."""
    if not survey.partitions:
        return []
    depth = max(p.order for p in survey.partitions)
    starts, ends, indices = _partition_index(survey, depth)
    seen: set[int] = set()
    for lo, hi in _cone_ranges(anchor_part.order, anchor_part.pix, cone_radius_deg, depth):
        first = int(np.searchsorted(ends, lo, side="right"))
        last = int(np.searchsorted(starts, hi, side="left"))
        seen.update(indices[first:last].tolist())
    return sorted(seen)


def build_anchor_plan(
    anchor: CatalogueSource,
    surveys: Sequence[CatalogueSource],
    *,
    sep_arcsec: float,
    out_dir: str,
    cache_root: str | None = None,
    hats_threshold: int = 100_000,
    task_rows: int = DEFAULT_TASK_ROWS,
    chunk_memory_gb: float = DEFAULT_CHUNK_MEMORY_GB,
    target_epoch: float | None = None,
    anchor_id_name: str = "source_id",
    matcher: str = "sky",
    fallback_policy: str = "warn",
    motion_halo_arcsec: float | None = None,
    anchor_partitions: str | Sequence[str] | Sequence[tuple[int, int]] | None = None,
    read_threads: int = DEFAULT_READ_THREADS,
) -> AnchorPlan:
    """Build a picklable anchor plan; every source must point at a local HATS tree.

    Each anchor partition reads only the survey partitions whose cells overlap
    its own cone: the partition's centre-to-boundary radius plus
    ``sep_arcsec`` plus a motion halo (``motion_halo_arcsec``; default
    :data:`DEFAULT_MOTION_HALO_ARCSEC` with ``target_epoch``, else 0).  The
    plan therefore scales with the anchor partition, not with the coarsest
    partition of any input.

    ``anchor_partitions`` (``ORDER/PIX`` tokens or pairs) keeps only those
    anchor partitions; naming one the anchor tree does not have is an error.
    """
    if not surveys:
        raise CrossMatchError("ray-anchor needs at least one survey after the anchor")
    if not math.isfinite(sep_arcsec) or sep_arcsec <= 0:
        raise CrossMatchError(f"radius_arcsec must be positive, got {sep_arcsec}")
    if matcher != "sky":
        raise CrossMatchError(
            "engine='ray-anchor' currently supports matcher='sky'; "
            f"got matcher='{matcher}'. Use ray-union for skyerr/skyellipse."
        )
    if task_rows <= 0 or chunk_memory_gb <= 0:
        raise CrossMatchError("task_rows and chunk_memory_gb must be positive")
    if read_threads < 1:
        raise CrossMatchError(f"read_threads must be >= 1, got {read_threads}")
    if anchor_id_name.strip() == "":
        raise CrossMatchError("anchor_id_name must not be empty")

    used_tags: set[str] = set()
    tags = [_safe_tag(source.name, used_tags) for source in surveys]
    # One namespace for the master row: the anchor id and every survey's
    # metadata columns keep their documented names; an anchor or survey
    # column that would duplicate a name already taken gets an ``_x`` suffix.
    names = {anchor_id_name, *(c for tag in tags for c in _survey_meta_columns(tag))}
    if len(names) != 1 + 6 * len(tags):
        raise CrossMatchError(
            f"anchor_id_name '{anchor_id_name}' is also a survey metadata column name"
        )
    anchor_plan = _build_catalogue_plan(
        anchor,
        tag="anchor",
        is_anchor=True,
        anchor_id_name=anchor_id_name,
        cache_root=cache_root,
        hats_threshold=hats_threshold,
        used=names,
    )
    subset = parse_anchor_partitions(anchor_partitions)
    if subset is not None:
        by_cell = {(p.order, p.pix): p for p in anchor_plan.partitions}
        missing = [f"{o}/{p}" for o, p in subset if (o, p) not in by_cell]
        if missing:
            orders = sorted({p.order for p in anchor_plan.partitions})
            raise CrossMatchError(
                f"anchor partition(s) {', '.join(missing)} are not in the anchor tree "
                f"'{anchor.name}' (its partitions have orders {orders})"
            )
        keep = set(subset)
        anchor_plan.partitions = [p for p in anchor_plan.partitions if (p.order, p.pix) in keep]
    survey_plans = [
        _build_catalogue_plan(
            source,
            tag=tag,
            is_anchor=False,
            anchor_id_name=anchor_id_name,
            cache_root=cache_root,
            hats_threshold=hats_threshold,
            used=names,
        )
        for source, tag in zip(surveys, tags, strict=True)
    ]

    if motion_halo_arcsec is None:
        motion_halo_arcsec = DEFAULT_MOTION_HALO_ARCSEC if target_epoch is not None else 0.0
    if not math.isfinite(motion_halo_arcsec) or motion_halo_arcsec < 0:
        raise CrossMatchError(f"motion_halo_arcsec must be >= 0, got {motion_halo_arcsec}")
    delta = float(motion_halo_arcsec) / 3600.0

    out_columns = list(anchor_plan.final_cols)
    for survey, tag in zip(survey_plans, tags, strict=True):
        out_columns.extend(survey.final_cols)
        out_columns.extend(_survey_meta_columns(tag))

    storages = [open_storage(cat.root) for cat in (anchor_plan, *survey_plans)]
    selected: list[dict[str, list[int]]] = []
    for part in anchor_plan.partitions:
        cone = anchor_cone_radius_deg(part, float(sep_arcsec), delta)
        selected.append(
            {
                tag: _candidate_partitions(part, survey, cone_radius_deg=cone)
                for survey, tag in zip(survey_plans, tags, strict=True)
            }
        )
    # One footer read per selected partition, concurrently (a full-sky plan
    # selects ~36k partitions; serial reads on a network filesystem take most
    # of an hour).
    needed = [(part, storages[0]) for part in anchor_plan.partitions]
    for survey, tag, storage in zip(survey_plans, tags, storages[1:], strict=True):
        wanted = sorted({i for cand in selected for i in cand[tag]})
        needed.extend((survey.partitions[i], storage) for i in wanted)
    _prefetch_est_rows(needed, hats_threshold, threads=max(1, int(read_threads)) * 2)

    candidates: list[dict[str, list[int]]] = []
    task_memory: list[int] = []
    for part, cand in zip(anchor_plan.partitions, selected, strict=True):
        survey_rows = [
            sum(_est_rows(survey.partitions[i], storage, hats_threshold) for i in cand[tag])
            for survey, tag, storage in zip(survey_plans, tags, storages[1:], strict=True)
        ]
        anchor_rows = _est_rows(part, storages[0], hats_threshold)
        memory = _task_memory_bytes(
            anchor_plan, anchor_rows, survey_plans, survey_rows, target_epoch
        )
        task_memory.append(memory)
        # Surveys are read and matched one at a time: a task holds the anchor
        # rows and one survey's candidates, never every survey at once.
        held = anchor_rows + max(survey_rows, default=0)
        if held > task_rows:
            raise CrossMatchError(
                f"anchor partition {part.rel} holds ~{held} rows at once ({anchor_rows} anchor "
                f"rows and the largest survey's candidates), above --task-rows={task_rows}; "
                "raise --task-rows or lower --hats-split-rows"
            )
        data = memory - _TASK_BASE_BYTES
        if data > chunk_memory_gb * _GIB:
            raise CrossMatchError(
                f"anchor partition {part.rel} needs ~{data / _GIB:,.2f} GiB for its rows "
                f"(anchor output plus the largest survey, from the column types), above "
                f"--chunk-memory-gb={chunk_memory_gb:g}; raise it or lower --hats-split-rows"
            )
        candidates.append(cand)

    return AnchorPlan(
        anchor=anchor_plan,
        surveys=survey_plans,
        survey_tags=tags,
        sep_arcsec=float(sep_arcsec),
        delta_deg=delta,
        out_dir=str(out_dir),
        anchor_id=anchor_id_name,
        out_columns=out_columns,
        candidates=candidates,
        target_epoch=float(target_epoch) if target_epoch is not None else None,
        anchor_epoch=anchor.epoch,
        matcher=matcher,
        fallback_policy=fallback_policy,
        chunk_memory_gb=float(chunk_memory_gb),
        task_rows=int(task_rows),
        anchor_subset=subset,
        task_memory=task_memory,
        read_threads=int(read_threads),
    )


# --------------------------------------------------------------------------- #
# task internals
# --------------------------------------------------------------------------- #
def _valid_coords(frame: pl.DataFrame, ra: str, dec: str) -> np.ndarray:
    ra_v = frame[ra].cast(pl.Float64).fill_null(np.nan).to_numpy()
    dec_v = frame[dec].cast(pl.Float64).fill_null(np.nan).to_numpy()
    return np.isfinite(ra_v) & np.isfinite(dec_v) & (dec_v >= -90.0) & (dec_v <= 90.0)


def _read_frame(
    cat: CataloguePlan,
    idxs: Sequence[int],
    plan: AnchorPlan,
    *,
    invalid: dict[int, int] | None = None,
    stats: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """Read selected columns from the given partitions, rename, and align epochs.

    With ``invalid`` (a survey read), rows with a non-finite coordinate or
    ``|dec| > 90``, as read or after propagation to the target epoch, are
    dropped and counted per partition index into it; without it (the anchor)
    such rows abort the task.  ``stats`` receives the partitions and rows
    kept and the read seconds.
    """
    started = time.perf_counter()
    if stats is not None:
        stats.update(partitions=len(idxs), rows=0, read_s=0.0)
    if not idxs:
        return pl.DataFrame(
            {name: pl.Series(name, [], dtype=dtype) for name, dtype in cat.dtypes.items()}
        )
    storage = open_storage(cat.root)

    def read_one(index: int) -> tuple[int, pl.DataFrame, int]:
        part = cat.partitions[index]
        if isinstance(storage, LocalStorage):
            frame = pl.read_parquet(Path(storage.root) / part.rel, columns=cat.cols)
        else:
            frame = storage.read_parquet(part.rel, columns=cat.cols)
        frame = frame.rename(dict(zip(cat.cols, cat.final_cols, strict=True)))
        bad = 0
        if invalid is not None and frame.height:
            ok = _valid_coords(frame, cat.ra, cat.dec)
            bad = int(frame.height - int(ok.sum()))
            if bad:
                frame = frame.filter(pl.Series(ok))
        return int(index), frame, bad

    # Files are read concurrently (I/O latency bound) and concatenated in
    # partition order, so the result and tie-breaking do not depend on timing.
    threads = max(1, min(int(plan.read_threads), len(idxs)))
    if threads == 1:
        results = [read_one(i) for i in idxs]
    else:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(read_one, idxs))
    frames: list[pl.DataFrame] = []
    for index, frame, bad in results:
        if bad and invalid is not None:
            invalid[index] = bad
        frames.append(frame)
    # partition index of each concatenated row, run-length encoded
    owners = ([index for index, _, _ in results], [frame.height for frame in frames])
    del results
    frame = pl.concat(frames, how="diagonal_relaxed")
    del frames
    if stats is not None:
        stats.update(rows=int(frame.height), read_s=round(time.perf_counter() - started, 3))
    if invalid is None:
        _check_coords(frame, cat.ra, cat.dec, f"catalogue '{cat.name}'")
    # A catalogue without motion metadata cannot move: skip the propagation and
    # its full-size coordinate copies.
    if _moves(cat, plan.target_epoch) and frame.height:
        src_meta = _plan_source(cat)
        empty_src = CatalogueSource(
            name="_empty", is_local=True, ra_column="_ra", dec_column="_dec"
        )
        empty = pl.DataFrame(
            {"_ra": pl.Series([], dtype=pl.Float64), "_dec": pl.Series([], dtype=pl.Float64)}
        )
        before = matchers._radec_to_xyz(
            frame[cat.ra].cast(pl.Float64).to_numpy(), frame[cat.dec].cast(pl.Float64).to_numpy()
        )
        frame, _ = matchers._apply_proper_motion(
            frame,
            empty,
            src_meta,
            empty_src,
            float(plan.target_epoch),
            propagate_covariance=False,
            fallback_policy=plan.fallback_policy,
        )
        # Propagation of a row with broken astrometry can leave a non-finite
        # position: it aborts an anchor read and is dropped (and counted) from
        # a survey, exactly like an invalid input coordinate.
        ok = _valid_coords(frame, cat.ra, cat.dec)
        if not ok.all():
            if invalid is None:
                raise CrossMatchError(
                    f"{int((~ok).sum())} rows of catalogue '{cat.name}' have non-finite or "
                    f"out-of-range coordinates after propagation to epoch {plan.target_epoch} "
                    f"(first at row {int(np.flatnonzero(~ok)[0])}); check its proper-motion, "
                    "parallax and radial-velocity columns"
                )
            rows_of = np.repeat(np.asarray(owners[0], dtype=np.int64), owners[1])
            for index, count in zip(*np.unique(rows_of[~ok], return_counts=True), strict=True):
                invalid[int(index)] = invalid.get(int(index), 0) + int(count)
            frame = frame.filter(pl.Series(ok))
            before = before[ok]
            if stats is not None:
                stats["rows"] = int(frame.height)
        after = matchers._radec_to_xyz(
            frame[cat.ra].cast(pl.Float64).to_numpy(), frame[cat.dec].cast(pl.Float64).to_numpy()
        )
        moved = np.linalg.norm(after - before, axis=1)
        moved_deg = matchers._chord_to_arcsec(float(moved.max(initial=0.0))) / 3600.0
        # Survey candidates are chosen from the catalogue-epoch tiling with a
        # cone of (cell radius + radius + halo) around each anchor cell centre;
        # the halo is split between anchor and survey motion.  A larger move
        # could pair rows the cone never read, so it is an error rather than
        # a silent miss.
        limit_deg = 0.5 * plan.delta_deg
        if moved_deg > limit_deg:
            raise CrossMatchError(
                f"catalogue '{cat.name}': propagation to epoch {plan.target_epoch} moves a "
                f"source by {moved_deg * 3600.0:.1f} arcsec, beyond the "
                f"{limit_deg * 3600.0:.1f} arcsec candidate halo; check its proper-motion "
                "columns and units, raise motion_halo_arcsec, or match at the catalogue epoch"
            )
    return frame


def _null_frame(cat: CataloguePlan, height: int) -> pl.DataFrame:
    return pl.DataFrame(
        {name: pl.Series(name, [None] * height, dtype=dtype) for name, dtype in cat.dtypes.items()}
    )


def _pm_warn(anchor_frame: pl.DataFrame, plan: AnchorPlan, survey: CataloguePlan) -> np.ndarray:
    height = anchor_frame.height
    warn = np.zeros(height, dtype=bool)
    if not height:
        return warn
    # The baseline is between the epochs the positions are actually at: a
    # catalogue that was propagated sits at the target epoch, one that could
    # not move keeps its own.
    target = plan.target_epoch
    anchor_epoch = target if _moves(plan.anchor, target) else plan.anchor_epoch
    survey_epoch = target if _moves(survey, target) else survey.epoch
    if anchor_epoch is None or survey_epoch is None:
        return warn
    dt = abs(float(anchor_epoch) - float(survey_epoch))
    if dt <= 0.0:
        return warn
    pmra_col = plan.anchor.pm_ra_column
    pmde_col = plan.anchor.pm_dec_column
    if (
        pmra_col
        and pmde_col
        and pmra_col in anchor_frame.columns
        and pmde_col in anchor_frame.columns
    ):
        pmra = anchor_frame[pmra_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        pmde = anchor_frame[pmde_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
        drift_arcsec = np.hypot(pmra, pmde) * dt / 1000.0
        usable = np.isfinite(drift_arcsec)
        # Rows without usable motion (Gaia two-parameter solutions) get the
        # same long-baseline flag as an anchor with no motion columns.
        return np.where(usable, drift_arcsec > 0.5 * plan.sep_arcsec, dt > 5.0)
    # No usable anchor PM: flag long baselines rather than pretending the
    # source is stationary.
    warn[:] = dt > 5.0
    return warn


def _quality(
    counts: np.ndarray,
    best_sep: np.ndarray,
    pm_warn: np.ndarray,
    radius_arcsec: float,
) -> pl.Series:
    matched = counts > 0
    conditions = [
        ~matched,
        matched & (counts > 1) & pm_warn,
        matched & (counts > 1),
        matched & pm_warn,
        matched & (best_sep > 0.8 * radius_arcsec),
    ]
    choices = ["no_match", "ambiguous+pm_warn", "ambiguous", "pm_warn", "poor"]
    return pl.Series(np.select(conditions, choices, default="good").tolist(), dtype=pl.Utf8)


def _match_survey(
    anchor_frame: pl.DataFrame,
    survey_frame: pl.DataFrame,
    plan: AnchorPlan,
    survey: CataloguePlan,
    tag: str,
) -> pl.DataFrame:
    """Best counterpart + ambiguity block for one survey, one row per anchor row."""
    height = anchor_frame.height
    if height == 0:
        return pl.DataFrame(
            {name: pl.Series(name, [], dtype=dtype) for name, dtype in survey.dtypes.items()}
        ).hstack(
            pl.DataFrame(
                {
                    _survey_meta_columns(tag)[0]: pl.Series([], dtype=pl.Float64),
                    _survey_meta_columns(tag)[1]: pl.Series([], dtype=pl.Float64),
                    _survey_meta_columns(tag)[2]: pl.Series([], dtype=pl.Int64),
                    _survey_meta_columns(tag)[3]: pl.Series([], dtype=pl.Boolean),
                    _survey_meta_columns(tag)[4]: pl.Series([], dtype=pl.Boolean),
                    _survey_meta_columns(tag)[5]: pl.Series([], dtype=pl.Utf8),
                }
            )
        )

    pm_warn = _pm_warn(anchor_frame, plan, survey)
    radius = float(plan.sep_arcsec)
    matchers._arcsec_to_chord(radius)  # rejects a non-finite or negative radius

    if survey_frame.height == 0:
        best_rows = _null_frame(survey, height)
        counts = np.zeros(height, dtype=np.int64)
        best_sep = np.full(height, np.nan)
        second_sep = np.full(height, np.nan)
    else:
        # torchsky gives the two nearest and the count under one inclusive
        # radius rule (sep <= radius), with ties to the lowest survey row.
        catalogs = _torchsky.require("catalogs", "ray-anchor")
        a_ra = matchers._ts_tensor(anchor_frame[plan.anchor.ra].cast(pl.Float64).to_numpy())
        a_dec = matchers._ts_tensor(anchor_frame[plan.anchor.dec].cast(pl.Float64).to_numpy())
        s_ra = matchers._ts_tensor(survey_frame[survey.ra].cast(pl.Float64).to_numpy())
        s_dec = matchers._ts_tensor(survey_frame[survey.dec].cast(pl.Float64).to_numpy())
        index = catalogs.SkyIndex.build(s_ra, s_dec)
        near = catalogs.match_nearest(
            a_ra, a_dec, s_ra, s_dec, k=2, max_radius_arcsec=radius, index=index
        )
        counts = catalogs.count_within(a_ra, a_dec, s_ra, s_dec, radius, index=index)
        counts = counts.numpy().astype(np.int64)
        idx = near.index.numpy().astype(np.int64)
        sep = near.separation_arcsec.numpy().astype(float)
        best_idx = idx[:, 0]
        best_sep = np.where(idx[:, 0] >= 0, sep[:, 0], np.nan)
        second_sep = np.where(idx[:, 1] >= 0, sep[:, 1], np.nan)
        best_rows = _gather_rows(survey_frame, best_idx)

    meta = pl.DataFrame(
        {
            f"{tag}_sep_arcsec": pl.Series(best_sep, dtype=pl.Float64).fill_nan(None),
            f"{tag}_sep_second": pl.Series(second_sep, dtype=pl.Float64).fill_nan(None),
            f"{tag}_n_within": pl.Series(counts, dtype=pl.Int64),
            f"{tag}_crowded": pl.Series(counts > 1, dtype=pl.Boolean),
            f"{tag}_pm_warn": pl.Series(pm_warn, dtype=pl.Boolean),
            f"{tag}_quality": _quality(counts, best_sep, pm_warn, radius),
        }
    )
    return best_rows.hstack(meta)


def _output_rel(part: PartitionPlan) -> str:
    return f"Norder={part.order}/Dir={_hats_dir(part.pix)}/Npix={part.pix}.parquet"


def _check_anchor_ids(frame: pl.DataFrame, plan: AnchorPlan, part: PartitionPlan) -> None:
    """Every master row is keyed by its anchor id: refuse null or repeated ids."""
    ids = frame[plan.anchor_id]
    nulls = ids.null_count()
    repeated = int(ids.is_duplicated().sum())
    if nulls or repeated:
        raise CrossMatchError(
            f"anchor partition {part.rel}: the id column '{plan.anchor_id}' has {nulls} null "
            f"and {repeated} repeated value(s); every master row needs a unique id"
        )


def run_anchor_partition(plan: AnchorPlan, index: int) -> dict[str, Any]:
    """Process one anchor partition and write its output partition.

    The result carries ``stats``: wall seconds, the process's peak resident
    memory (per task under Ray, where each task gets a fresh worker; a running
    maximum on the serial path) and, per survey, the candidate partitions,
    rows read, invalid rows dropped, matched anchor rows and read/match
    seconds.
    """
    started = time.perf_counter()
    part = plan.anchor.partitions[index]
    anchor_stats: dict[str, Any] = {}
    anchor_frame = _read_frame(plan.anchor, [index], plan, stats=anchor_stats)
    stats: dict[str, Any] = {"anchor_rows": int(anchor_frame.height), "surveys": {}}

    def finish(result: dict[str, Any]) -> dict[str, Any]:
        stats["seconds"] = round(time.perf_counter() - started, 3)
        stats["peak_rss_gib"] = ray_cluster.peak_rss_gib()
        if plan.task_memory:
            stats["memory_estimate_gib"] = round(plan.task_memory[index] / 1024**3, 3)
        stats["anchor_read_s"] = anchor_stats.get("read_s", 0.0)
        result["stats"] = stats
        return result

    if anchor_frame.height == 0:
        return finish({"index": index, "rows": 0, "rel": _output_rel(part), "invalid": {}})
    _check_anchor_ids(anchor_frame, plan, part)
    output = anchor_frame.select(plan.anchor.final_cols)
    invalid: dict[str, dict[int, int]] = {}
    for survey, tag in zip(plan.surveys, plan.survey_tags, strict=True):
        dropped: dict[int, int] = {}
        survey_stats: dict[str, Any] = {}
        survey_frame = _read_frame(
            survey,
            plan.candidates[index].get(tag, []),
            plan,
            invalid=dropped,
            stats=survey_stats,
        )
        if dropped:
            invalid[tag] = dropped
        match_started = time.perf_counter()
        block = _match_survey(output, survey_frame, plan, survey, tag)
        del survey_frame
        survey_stats.update(
            invalid=int(sum(dropped.values())),
            matched=int((block[f"{tag}_n_within"] > 0).sum()),
            match_s=round(time.perf_counter() - match_started, 3),
        )
        stats["surveys"][tag] = survey_stats
        output = output.hstack(block)
    output = output.select(plan.out_columns)
    dest = Path(plan.out_dir) / "dataset" / _output_rel(part)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The dropped-row counts travel with the partition, so a resumed run
    # recovers them for every partition it skips (see _finished_partition).
    _atomic_write_parquet(
        output,
        dest,
        metadata={
            _INVALID_META_KEY: json.dumps(invalid),
            _WRITER_META_KEY: json.dumps(ray_cluster.writer_record()),
        },
    )
    return finish(
        {"index": index, "rows": output.height, "rel": _output_rel(part), "invalid": invalid}
    )


def _task_reservation(plan: AnchorPlan, index: int, scale: float) -> int:
    """Ray ``memory`` to reserve for one task (0 with ``scale`` 0: no reservation).

    Never clamped to what a worker offers: :func:`ray_cluster.require_memory_fit`
    stops the run instead, so a task never runs with less memory than its
    estimate.
    """
    if scale <= 0 or not plan.task_memory:
        return 0
    return int(plan.task_memory[index] * scale)


def _anchor_task_factory() -> Any:
    import ray  # noqa: PLC0415

    # One task per worker process: tasks are large and memory-heavy, a fresh
    # process returns its memory, and ``ru_maxrss`` is then a per-task peak.
    @ray.remote(max_calls=1)
    def anchor_task(
        plan: AnchorPlan, index: int, expected: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        ray_cluster.start_task(expected)
        return run_anchor_partition(plan, index)

    return anchor_task


# --------------------------------------------------------------------------- #
# output metadata
# --------------------------------------------------------------------------- #
#: Footer key holding a partition's dropped survey rows, ``{tag: {part: n}}``.
_INVALID_META_KEY = "xmatcher_invalid_survey_rows"
#: Footer key naming the xmatcher that wrote a partition (version, source digest).
_WRITER_META_KEY = "xmatcher_writer"


def _finished_partition(dest: Path) -> dict[str, dict[str, int]] | None:
    """The dropped-row counts of a finished output partition, else ``None``.

    A partition is finished when its footer reads and carries the counts
    :func:`run_anchor_partition` stores there.  A truncated file (a node
    crash before the write reached disk) is unreadable; a file without the
    key predates this format.  Either is recomputed.
    """
    if not dest.is_file():
        return None
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        meta = pq.read_metadata(dest).metadata or {}
        raw = meta.get(_INVALID_META_KEY.encode())
        if raw is None:
            return None
        counts = json.loads(raw)
        return {str(t): {str(i): int(n) for i, n in c.items()} for t, c in counts.items()}
    except Exception as exc:  # noqa: BLE001 - any unreadable footer means redo
        logger.warning("recomputing incomplete anchor partition %s: %s", dest, exc)
        return None


def _merge_invalid(
    acc: dict[str, dict[str, int]], result: dict[str, Any] | None
) -> dict[str, dict[str, int]]:
    """Fold one task's dropped-row counts into ``acc`` (keyed by survey
    partition, so a partition read by several anchor tasks counts once)."""
    for tag, counts in ((result or {}).get("invalid") or {}).items():
        slot = acc.setdefault(str(tag), {})
        for idx, n in counts.items():
            slot[str(idx)] = int(n)
    return acc


def _invalid_totals(acc: dict[str, dict[str, int]]) -> dict[str, int]:
    return {tag: sum(counts.values()) for tag, counts in sorted(acc.items()) if counts}


def _write_metadata(
    plan: AnchorPlan,
    invalid: dict[str, dict[str, int]] | None = None,
    empty: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Write the master's HATS metadata over its finished partitions.

    Every anchor partition must be accounted for: an output file, or listed
    in ``empty`` (no anchor rows).  A missing file is an error, never a
    smaller catalogue: workers that wrote to a path the driver cannot see
    (a per-pod ``/scratch``) would otherwise publish a valid 0-row tree.
    Each output must also hold one row per anchor row; a local anchor's
    footer gives that count.
    """
    out = Path(plan.out_dir)
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    missing = [
        _output_rel(part)
        for part in plan.anchor.partitions
        if _output_rel(part) not in empty and not (dataset / _output_rel(part)).is_file()
    ]
    if missing:
        raise CrossMatchError(
            f"ray-anchor: {len(missing)} anchor partition(s) have no output under {dataset} "
            f"(first: {missing[0]}). Workers must write to a directory the driver can read; "
            "use a shared path (such as /arc) for the output."
        )
    anchor_storage = open_storage(plan.anchor.root)
    local = LocalStorage(str(out))
    info_rows: list[dict[str, Any]] = []
    for part in plan.anchor.partitions:
        dest = dataset / _output_rel(part)
        if not dest.is_file():
            continue
        count = _footer_row_count(local, str(dest.relative_to(out)))
        if count is None:
            raise CrossMatchError(f"ray-anchor: cannot read the output footer of {dest}")
        expected = _footer_row_count(anchor_storage, part.rel)
        if expected is not None and expected != count:
            raise CrossMatchError(
                f"ray-anchor: {dest.name} holds {count} rows but anchor partition "
                f"{part.rel} has {expected}"
            )
        info_rows.append(
            {
                "Norder": int(part.order),
                "Dir": int(_hats_dir(part.pix)),
                "Npix": int(part.pix),
                "Nfiles": 1,
                "file_loc": _output_rel(part).removesuffix(".parquet"),
                "file_size": int(dest.stat().st_size),
                "count": int(count),
            }
        )
    # The positions written are the anchor's, moved to the target epoch when
    # one is given; an anchor with no declared epoch records none.
    epoch = plan.target_epoch if plan.target_epoch is not None else plan.anchor_epoch
    props = hats_properties(
        name=out.name,
        ra_column=plan.anchor.ra,
        dec_column=plan.anchor.dec,
        epoch=epoch,
        survey_id=[plan.anchor_id],
        default_columns=plan.out_columns,
    )
    totals = _invalid_totals(invalid or {})
    # Survey rows with non-finite coordinates or |dec| > 90 were dropped
    # before matching; record how many per survey (0 when none).
    props["xmatcher_invalid_survey_rows"] = (
        " ".join(f"{tag}:{totals.get(tag, 0)}" for tag in plan.survey_tags) or "none"
    )
    if plan.anchor_subset is not None:
        # A partial master (pilot): name the anchor partitions it covers.
        props["xmatcher_anchor_partitions"] = " ".join(f"{o}/{p}" for o, p in plan.anchor_subset)
    return _write_hats_tree(out, info_rows, props)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _fingerprint(plan: AnchorPlan) -> dict[str, Any]:
    def cat_fp(cat: CataloguePlan) -> dict[str, Any]:
        fp = {
            "name": cat.name,
            "root": cat.root,
            "rel": cat.rel,
            "ra": cat.ra,
            "dec": cat.dec,
            "cols": cat.cols,
            "final_cols": cat.final_cols,
            "dtypes": {k: str(v) for k, v in cat.dtypes.items()},
            "partitions": [[p.order, p.pix, p.rel] for p in cat.partitions],
            # Epoch and motion metadata drive propagation and pm_warn.
            "epoch": cat.epoch,
            "epoch_column": cat.epoch_column,
            "pm_ra_column": cat.pm_ra_column,
            "pm_dec_column": cat.pm_dec_column,
            "parallax_column": cat.parallax_column,
            "radial_velocity_column": cat.radial_velocity_column,
            "frame": cat.frame,
        }
        # A non-default epoch unit is recorded; the default leaves existing
        # fingerprints (and so resumable runs) unchanged.
        if cat.epoch_unit != "jyear":
            fp["epoch_unit"] = cat.epoch_unit
        return fp

    return {
        # 3: n_within/sep_arcsec/sep_second share one inclusive radius rule.
        # 4: partitions carry their dropped-row counts in the footer.
        "version": 4,
        "anchor": cat_fp(plan.anchor),
        "surveys": [cat_fp(c) for c in plan.surveys],
        "tags": plan.survey_tags,
        "sep_arcsec": plan.sep_arcsec,
        # The motion halo widens every candidate cone and sets the guard.
        "delta_deg": plan.delta_deg,
        "target_epoch": plan.target_epoch,
        "anchor_epoch": plan.anchor_epoch,
        "fallback_policy": plan.fallback_policy,
        "anchor_id": plan.anchor_id,
        "out_columns": plan.out_columns,
        "input_files": _input_fingerprint([plan.anchor, *plan.surveys]),
    }


def _clean_output(out: Path) -> None:
    for name in ("dataset", "chunks"):
        path = out / name
        if path.exists():
            shutil.rmtree(path)
    for name in _TREE_METADATA:
        (out / name).unlink(missing_ok=True)


def ray_anchor_match(
    anchor: CatalogueSource,
    surveys: Sequence[CatalogueSource],
    *,
    sep_arcsec: float,
    output_file: str,
    hats_threshold: int = 100_000,
    task_rows: int | None = None,
    chunk_memory_gb: float | None = None,
    cache_root: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
    target_epoch: float | None = None,
    anchor_id_name: str = "source_id",
    matcher: str = "sky",
    fallback_policy: str = "warn",
    motion_halo_arcsec: float | None = None,
    anchor_partitions: str | Sequence[str] | Sequence[tuple[int, int]] | None = None,
    read_threads: int | None = None,
    task_memory_scale: float | None = None,
) -> None:
    """Build a Gaia-anchored master HATS catalogue at ``output_file``.

    Survey rows with a non-finite coordinate or ``|dec| > 90`` are dropped
    (counted per survey in the output ``properties`` as
    ``xmatcher_invalid_survey_rows`` and in ``resume.state``); invalid anchor
    rows still abort, since every anchor row must appear in the master.
    ``anchor_partitions`` restricts the run to those anchor partitions.

    Under Ray each task reserves ``task_memory_scale`` x its estimated peak
    memory (:func:`_task_memory_bytes`), so memory-heavy partitions are not
    packed onto one node; ``task_memory_scale=0`` schedules by CPU only.
    ``read_threads`` partition files are read concurrently within a task.
    The driver joins the cluster and checks its workers before it plans, so
    a cluster it cannot use is reported before the planning reads any footer.
    Without Ray installed the partitions run serially in this process.
    """
    scale = 1.0 if task_memory_scale is None else float(task_memory_scale)
    if not math.isfinite(scale) or scale < 0:
        raise CrossMatchError(f"task_memory_scale must be >= 0, got {task_memory_scale}")
    out = Path(str(output_file))
    out.mkdir(parents=True, exist_ok=True)
    with _output_lock(out, "ray-anchor"):
        for source in (anchor, *surveys):
            root, rel = _catalogue_root(source, cache_root)
            if not root.startswith("vos:"):
                input_path = (Path(root) / rel).resolve()
                output_path = out.resolve()
                if output_path.is_relative_to(input_path) or input_path.is_relative_to(output_path):
                    raise CrossMatchError("ray-anchor output must not overlap an input catalogue")
        ray: Any = None
        try:
            ray = importlib.import_module("ray")
        except ImportError:
            ray = None
        session = ray_cluster.connect(ray, engine="ray-anchor") if ray is not None else None
        try:
            if session is not None:
                ray_cluster.preflight(
                    ray,
                    session,
                    engine="ray-anchor",
                    out_dir=out,
                    paths=_local_input_roots([anchor, *surveys], cache_root),
                )
            _run_anchor(
                ray,
                session,
                anchor,
                surveys,
                out,
                scale=scale,
                progress_cb=progress_cb,
                sep_arcsec=float(sep_arcsec),
                cache_root=cache_root,
                hats_threshold=int(hats_threshold),
                task_rows=int(task_rows or DEFAULT_TASK_ROWS),
                chunk_memory_gb=float(chunk_memory_gb or DEFAULT_CHUNK_MEMORY_GB),
                target_epoch=target_epoch,
                anchor_id_name=anchor_id_name,
                matcher=matcher,
                fallback_policy=fallback_policy,
                motion_halo_arcsec=motion_halo_arcsec,
                anchor_partitions=anchor_partitions,
                read_threads=int(read_threads or DEFAULT_READ_THREADS),
            )
        finally:
            if session is not None and session.owns:
                ray.shutdown()


def _run_anchor(
    ray: Any,
    session: ray_cluster.RaySession | None,
    anchor: CatalogueSource,
    surveys: Sequence[CatalogueSource],
    out: Path,
    *,
    scale: float,
    progress_cb: Callable[[str], None] | None,
    **plan_options: Any,
) -> None:
    """Plan and run an anchor master on a joined cluster (``session``) or serially."""
    global _LAST_PLAN
    plan = build_anchor_plan(anchor, surveys, out_dir=str(out), **plan_options)
    _LAST_PLAN = plan

    fingerprint = _fingerprint(plan)
    state_path = out / _STATE_NAME
    prior = None
    invalid: dict[str, dict[str, int]] = {}
    task_stats: dict[str, Any] = {}
    # Anchor partitions with no rows write no output file; the state records
    # them so a resumed run does not schedule them again.
    empty: set[str] = set()
    if state_path.exists():
        try:
            prior_state = json.loads(state_path.read_text())
            prior = prior_state.get("fingerprint")
            if prior == fingerprint:
                task_stats = dict(prior_state.get("task_stats") or {})
                empty = {str(rel) for rel in prior_state.get("empty_partitions") or []}
                ray_cluster.warn_on_writer_change(prior_state.get("writer"), "ray-anchor", out)
        except (OSError, ValueError, AttributeError, TypeError):
            prior = None
    if prior is None and any((out / sub).exists() for sub in ("dataset", "chunks")):
        raise CrossMatchError(
            "cannot resume an existing anchor output without a valid fingerprint; "
            "use a new output directory"
        )
    if prior is not None and prior != fingerprint:
        _clean_output(out)

    writer = ray_cluster.writer_record()

    def write_state(status: str, **extra: Any) -> None:
        _atomic_write_text(
            json.dumps(
                {
                    "status": status,
                    **extra,
                    "fingerprint": fingerprint,
                    "writer": writer,
                    "invalid_rows": invalid,
                    "empty_partitions": sorted(empty),
                    "task_stats": task_stats,
                },
                indent=2,
            ),
            state_path,
        )

    def record(result: dict[str, Any] | None) -> None:
        _merge_invalid(invalid, result)
        if result is not None and int(result.get("rows", 0)) == 0:
            empty.add(str(result["rel"]))
        stats = (result or {}).get("stats")
        if not stats:
            return
        task_stats[str(result["rel"])] = stats  # type: ignore[index]
        logger.info(
            "anchor task %s: %d rows, %.1f s, peak RSS %.2f GiB, %d survey rows read",
            result["rel"],  # type: ignore[index]
            int(stats.get("anchor_rows", 0)),
            float(stats.get("seconds", 0.0)),
            float(stats.get("peak_rss_gib", 0.0)),
            sum(int(s.get("rows", 0)) for s in (stats.get("surveys") or {}).values()),
        )

    write_state("running")
    if progress_cb:
        progress_cb(
            f"anchor plan: {len(plan.anchor.partitions)} anchor partitions, "
            f"{len(plan.surveys)} survey(s), radius={plan.sep_arcsec} arcsec"
        )

    _sweep_temporaries(out)
    todo = []
    for index, part in enumerate(plan.anchor.partitions):
        rel = _output_rel(part)
        if rel in empty:
            continue
        done_invalid = _finished_partition(out / "dataset" / rel)
        if done_invalid is None:
            todo.append(index)
        else:
            _merge_invalid(invalid, {"invalid": done_invalid})
    started = time.time()
    if not todo:
        assembled = _write_metadata(plan, invalid, empty)
        if progress_cb:
            progress_cb(f"anchor: {assembled['rows']} rows, reused existing partitions")
        write_state("done", rows=assembled["rows"])
        return

    if session is None:
        for done, index in enumerate(todo, start=1):
            record(run_anchor_partition(plan, index))
            if done % 50 == 0:
                write_state("running")
            if progress_cb and (done == len(todo) or done % 10 == 0):
                progress_cb(f"anchor: {done}/{len(todo)} partitions")
    else:
        plan_ref = ray_cluster.put(
            ray, plan, session=session, engine="ray-anchor", what="anchor plan"
        )
        task = _anchor_task_factory()
        reservations = {i: _task_reservation(plan, i, scale) for i in todo}
        ray_cluster.require_memory_fit(
            ray,
            session.target,
            {plan.anchor.partitions[i].rel: reservations[i] for i in todo},
            engine="ray-anchor",
        )
        if progress_cb and any(reservations.values()):
            progress_cb(
                "anchor: reserving task memory "
                f"(largest {max(reservations.values()) / _GIB:.1f} GiB)"
            )

        def submit(index: int) -> Any:
            memory = reservations[index]
            fn = task.options(memory=memory) if memory else task
            return fn.remote(plan_ref, index, session.expected)

        done = 0

        def finished(_index: int, result: dict[str, Any]) -> None:
            nonlocal done
            record(result)
            write_state("running")
            done += 1
            if progress_cb:
                elapsed = max(time.time() - started, 1e-6)
                progress_cb(
                    f"anchor: {done}/{len(todo)} partitions "
                    f"({100.0 * done / len(todo):.0f}%, {done / elapsed:.1f}/s)"
                )

        ray_cluster.run_bounded(
            ray,
            todo,
            submit,
            finished,
            settings=session.settings,
            label="ray-anchor",
            request_of=lambda index: {"CPU": 1.0, "memory": float(reservations[index])},
            target=session.target,
        )

    assembled = _write_metadata(plan, invalid, empty)
    write_state("done", rows=assembled["rows"])
    totals = _invalid_totals(invalid)
    if totals:
        logger.warning(
            "ray-anchor dropped survey rows with invalid coordinates: %s",
            ", ".join(f"{tag}={n}" for tag, n in totals.items()),
        )
    if progress_cb:
        progress_cb(
            f"anchor: {assembled['rows']} rows, {assembled['partitions']} output partitions"
        )


__all__ = [
    "DEFAULT_MOTION_HALO_ARCSEC",
    "AnchorPlan",
    "anchor_cone_radius_deg",
    "build_anchor_plan",
    "last_plan",
    "parse_anchor_partitions",
    "ray_anchor_match",
    "run_anchor_partition",
]
