"""Distributed N-survey full-outer-join (union) crossmatch on a Ray cluster.

Pipeline for the ``engine=ray-union`` route: every input catalogue is
mirrored (see :mod:`xmatcher.mirror`) into the xmatcher cache as a local HATS
catalogue; :func:`build_union_plan` builds a serialisable :class:`UnionPlan`;
Ray worker tasks then produce the rows of ``union_match(..., matches="all")``:

    centre row + its mate in every later catalogue (null where it has none)

A row set's position is the one of its *lowest-indexed* member, the centre:
the row of catalogue 1 when it has one, else of the first catalogue that sees
the source.  A source found in several catalogues is one row; it is several,
one per combination of mates, only when a catalogue offers it several.  Each
output row carries the separation of every mate from the centre
(``sep_arcsec_2``, ``sep_arcsec_3``, ...; one ``sep_arcsec`` in a union of two;
null where the catalogue has no mate in the row) and a ``_src_cats``
membership string (``"1+2+3"``, or ``"k"`` for an unmatched row).  Catalogue 1 columns are unsuffixed; catalogue *k*
columns colliding with an earlier catalogue's names carry ``_k`` (mirroring
the matcher's right-side rename convention).

Chunking: each chunk owns exactly one centre partition (the template of a
HATS output partition).  A partition ``Q`` of another catalogue is a
candidate of centre partition ``P`` when ``Q``'s cell intersects a cone of
radius ``r_P + m_P + m_Q + max(2, N-1)*sep`` degrees around ``P``'s
pixel centre: ``r_P`` is the largest distance from that centre to ``P``'s
boundary, ``sep`` the match radius (the hard ceiling of every
matcher, so positional errors never widen it), ``N`` the number of
catalogues and ``m_P``/``m_Q`` the largest move of any row of ``P``/``Q`` to
the target epoch (0 without one), measured per partition at planning time.  The margin
keeps the covering conservative: every mate row lies inside its chunk's
pool, and so does every row on the chain of lower-catalogue mates that
decides whether a centre row leads its own row set.
Every centre row belongs to exactly one chunk and its partners all live in
that chunk's pool, so every row set is enumerated exactly once.  Partitions
of catalogue *k* that no earlier catalogue's cone ever covers are emitted
as single-``k`` rows by a "rest" task instead of a centre chunk.

Neighbourhoods are resolved with torchsky's exact sky index
(:class:`positions._SkySearch`, one per pool and task, queried a block of
centre rows at a time); combos per centre row are capped by ``max_combinations_per_source``.

Output: ``<out>/dataset/Norder=…/Dir=…/Npix=….parquet`` — one disjoint NESTED tiling
based on the hub footprint, plus
root ``hats.properties`` and ``partition_info.csv``, and
``dataset/_metadata``/``_common_metadata``, readable via standard HATS
readers.  Chunk outputs go to ``<out>/chunks/<key>.parquet`` and are skipped
on resume when present.

Ray is imported lazily inside the task factories (repo convention: the
module must import without ray installed).
"""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import itertools
import json
import logging
import math
import os
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import alignment, matchers, positions, ray_cluster
from .exceptions import CrossMatchError, InputError, OptionError
from .hats_native import (
    PARTITION_INDEXES,
    _pixel_parquet_files,
    cone_cells,
    npix_suffixes,
    read_partition_index,
    split_npix,
)
from .hats_properties import (
    TREE_METADATA,
    hats_properties,
    partition_rel,
    properties_epoch,
    write_hats_metadata,
)
from .healpix import HEALPIX29, ORDER29, healpix29, ring_to_nested
from .io_utils import common_schema, parquet_schema, schema_with_units
from .matchers import MatchSpec
from .options import SIDE_SOURCE_OPTIONS
from .results import SEP_COLUMN
from .sources import CatalogueSource
from .storage import LocalStorage, Storage, durable_replace, open_storage

logger = logging.getLogger(__name__)

DEFAULT_TASK_ROWS = 2_000_000
DEFAULT_CHUNK_MEMORY_GB = 8.0
DEFAULT_MAX_TUPLES = 10_000
_HUB_BLOCK = 50_000  # centre rows per distance batch
#: Most rows of an output tile outside the first catalogue's tiles, and the
#: HEALPix order their rows are counted at (deeper if those tiles are).
_OUTSIDE_TILE_ROWS = 1_000_000
_OUTSIDE_COUNT_ORDER = 8
#: Output rows one centre row is expected to emit, for the output-block
#: allowance of a task's memory estimate (see :func:`_block_rows`).  A denser
#: block is split, never refused, so this sizes memory, not correctness.
_BLOCK_ROWS_PER_CENTRE = 4
#: Task memory model shared by the Ray engines, on top of
#: ``ray_cluster.TASK_BASE_BYTES``: the per-row cost of a sky index and match
#: arrays, and the per-row cost of propagating a catalogue that moves.
#: Calibrated on the Gaia-master pilots of ray-anchor.
_INDEX_BYTES_PER_ROW = 40
_MOTION_BYTES_PER_ROW = 56
#: Bytes per row of the union's own columns, besides the separations:
#: _src_cats, _union_ra/_union_dec, _healpix_29.
_FIXED_OUTPUT_BYTES = 16 + 16 + 8
_GIB = 1024**3
_STATE_NAME = "resume.state"
_FIXED_COLS = ("_src_cats", "_union_ra", "_union_dec", HEALPIX29)

_LAST_PLAN: UnionPlan | None = None
"""Most recently built :class:`UnionPlan` (inspected by tests / ``doctor``)."""


def last_plan() -> UnionPlan | None:
    """Return the most recently built union plan (``None`` before any run)."""
    return _LAST_PLAN


# --------------------------------------------------------------------------- #
# plan data structures (picklable; ray.put(plan) once, tasks read it on the
# worker via the storage-root strings — no file objects travel)
# --------------------------------------------------------------------------- #
@dataclass
class PartitionPlan:
    """One HATS partition of one catalogue."""

    order: int  # HEALPix order (depth)
    pix: int  # nested pixel index at that order
    rel: str  # storage-relative path of the partition parquet file
    est_rows: int | None = None  # footer row count, read once
    #: Largest move of any row to the plan's target epoch, degrees (0 without one).
    motion_deg: float = 0.0


@dataclass
class CataloguePlan:
    """One mirrored catalogue in the union."""

    name: str
    root: str  # storage root ('vos:'…; local dir otherwise)
    rel: str  # HATS root rel inside that storage
    ra: str  # final (output) RA column name
    dec: str  # final (output) Dec column name
    partitions: list[PartitionPlan] = field(default_factory=list)
    cols: list[str] = field(default_factory=list)  # original column names
    final_cols: list[str] = field(default_factory=list)  # after _k suffixing
    dtypes: dict[str, pl.DataType] = field(default_factory=dict)  # final col -> complete dtype
    ra_err_column: str | None = None
    dec_err_column: str | None = None
    corr_column: str | None = None
    astrometric_covariance_columns: dict[str, str] | None = None
    pos_err_units: str = "arcsec"
    default_pos_error_arcsec: float | None = None
    epoch: float | None = None
    epoch_column: str | None = None
    pm_ra_column: str | None = None
    pm_dec_column: str | None = None
    parallax_column: str | None = None
    radial_velocity_column: str | None = None
    frame: str = "icrs"
    epoch_unit: str = "jyear"  # what epoch_column holds (jyear, jd or mjd)
    #: The plan's ``pm_prior_magnitude_column``, when this catalogue has it.
    pm_prior_magnitude_column: str | None = None


@dataclass
class ChunkPlan:
    key: str  # e.g. 'c0-00000' (centre catalogue + partition index)
    center: int  # catalogue index of the centre
    center_idx: int  # partition index inside the centre catalogue
    cand_idx: dict[int, list[int]] = field(default_factory=dict)
    est_rows: int = 0  # rows read: the centre partition and every candidate pool
    #: Estimated bytes of the task's data (see :func:`_chunk_memory_bytes`).
    memory_bytes: int = 0


@dataclass
class RestPlan:
    cat: int  # catalogue index
    part_idx: int  # partition index (never covered by an earlier cone)
    cand_idx: dict[int, list[int]] = field(default_factory=dict)
    # partner catalogues k > cat whose partitions intersect the cone around
    # this partition's pixel: the only places a rest row can have a mate.
    #: Estimated bytes of the task's data (see :func:`_rest_memory_bytes`).
    memory_bytes: int = 0

    @property
    def key(self) -> str:
        return f"rest-{self.cat}-{self.part_idx:05d}"


@dataclass
class UnionPlan:
    catalogues: list[CataloguePlan]
    sep_arcsec: float
    max_combinations_per_source: int
    out_dir: str
    chunk_memory_gib: float = 8.0
    chunks: list[ChunkPlan] = field(default_factory=list)
    rest: list[RestPlan] = field(default_factory=list)
    rest_keys: set = field(default_factory=set)  # {(cat, part_idx)} of rest runs
    match_method: str = "angular-separation"
    max_normalized_offset: float = 1.0
    target_epoch: float | None = None
    pm_prior: bool = False
    require_motion: bool = False


def _sep_columns(n: int) -> list[str]:
    """The separation column of each catalogue after the first, in a union of ``n``."""
    return [SEP_COLUMN] if n == 2 else [f"{SEP_COLUMN}_{k}" for k in range(2, n + 1)]


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _cdshealpix():
    import cdshealpix  # noqa: PLC0415

    return cdshealpix


def _pixel_diagonal_deg(order: int, pix: int = 0) -> float:
    """Great-circle diameter of the cell's corners, degrees."""
    lon, lat = _cdshealpix().vertices(np.asarray([pix], dtype=np.uint64), int(order))
    corners = positions._radec_to_xyz(np.degrees(lon.value[0]), np.degrees(lat.value[0]))
    return float(np.degrees(np.arccos(np.clip((corners @ corners.T).min(), -1.0, 1.0))))


#: Boundary points sampled per cell edge by :func:`_cell_radii_deg`.
_EDGE_POINTS = 8


def _cell_radii_deg(parts: Sequence[PartitionPlan]) -> list[float]:
    """Largest angular distance from each cell's centre to its boundary.

    The boundary is sampled at :data:`_EDGE_POINTS` points per edge, which
    follows the curved HEALPix edges.  One cdshealpix call per order.
    """
    cds = _cdshealpix()
    by_order: dict[int, list[int]] = {}
    for i, part in enumerate(parts):
        by_order.setdefault(part.order, []).append(i)
    radii = [0.0] * len(parts)
    for order, members in by_order.items():
        pixels = np.asarray([parts[i].pix for i in members], dtype=np.uint64)
        lon, lat = (np.asarray(v.value) for v in cds.vertices(pixels, order, step=_EDGE_POINTS))
        c_lon, c_lat = (np.asarray(v.value)[:, None] for v in cds.healpix_to_lonlat(pixels, order))
        # Haversine: exact for the small cells of deep orders.
        half = np.sin((lat - c_lat) / 2) ** 2
        half += np.cos(lat) * np.cos(c_lat) * np.sin((lon - c_lon) / 2) ** 2
        distance = np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0))))
        # Between two sampled points the boundary bulges by far less than 1e-3.
        for i, radius in zip(members, distance.max(axis=1) * (1.0 + 1e-3), strict=True):
            radii[i] = float(radius)
    return radii


def _ring_to_nested(parts: Sequence[PartitionPlan]) -> None:
    """Renumber RING partition pixels as NESTED."""
    nested = ring_to_nested([part.order for part in parts], [part.pix for part in parts])
    for part, pix in zip(parts, nested, strict=True):
        part.pix = pix


def _pixel_center_deg(order: int, pix: int) -> tuple[float, float]:
    cds = _cdshealpix()
    lon, lat = cds.healpix_to_lonlat(np.asarray([pix], dtype=np.int64), int(order))
    return float(np.degrees(np.asarray(lon.value)[0])), float(np.degrees(np.asarray(lat.value)[0]))


def _cone_ranges(order: int, pix: int, radius_deg: float, depth: int) -> list[tuple[int, int]]:
    """Half-open NESTED intervals at ``depth`` holding every cell a cone meets.

    The cone is centred on a cell.  It is covered with cells of about an eighth
    of its radius, whatever ``depth`` is: a wide cone over a deep catalogue
    stays a few hundred intervals, and few cells beyond the cone are added.
    """
    lon, lat = _pixel_center_deg(order, pix)
    # The largest cell of order k reaches 62 deg / 2**k from its centre.
    level = min(ORDER29, max(0, math.ceil(math.log2(8.0 * 62.0 / radius_deg))))
    cells = np.sort(cone_cells(level, lon, lat, radius_deg))
    if level > depth:
        cells = np.unique(cells >> (2 * (level - depth)))
    breaks = np.flatnonzero(np.diff(cells) > 1) + 1
    starts = cells[np.r_[0, breaks]]
    ends = cells[np.r_[breaks - 1, cells.size - 1]] + 1
    shift = 2 * max(0, depth - level)
    return list(zip((starts << shift).tolist(), (ends << shift).tolist(), strict=True))


# --------------------------------------------------------------------------- #
# plan builder
# --------------------------------------------------------------------------- #
_DTYPE_BYTES = {
    pl.Boolean: 1,
    pl.Int8: 1,
    pl.UInt8: 1,
    pl.Int16: 2,
    pl.UInt16: 2,
    pl.Int32: 4,
    pl.UInt32: 4,
    pl.Float32: 4,
    pl.Int64: 8,
    pl.UInt64: 8,
    pl.Float64: 8,
}


def _row_bytes(dtypes: dict[str, Any]) -> int:
    """In-memory bytes per row of a projection (strings as 16-byte views)."""
    total = 0
    for dtype in dtypes.values():
        base = dtype.base_type() if hasattr(dtype, "base_type") else dtype
        total += _DTYPE_BYTES.get(base, 16)
    return total


def _pool_row_bytes(
    cat: CataloguePlan, target_epoch: float | None, columns: Sequence[str] | None = None
) -> int:
    """Bytes per row a task holds for a catalogue it reads and matches.

    The projected rows counted twice (the per-file frames and their
    concatenation coexist), the sky index and, when the catalogue moves to
    ``target_epoch``, the propagation arrays.  ``columns`` limits the
    projection (a pool read only for its positions).
    """
    dtypes = cat.dtypes if columns is None else {c: cat.dtypes[c] for c in columns}
    per_row = 2 * _row_bytes(dtypes) + _INDEX_BYTES_PER_ROW
    if _moves(cat, target_epoch):
        per_row += _MOTION_BYTES_PER_ROW
    return per_row


def _row_count(storage: Storage, rel: str) -> int:
    """Rows of the Parquet file or ``Npix=N/`` partition directory at ``rel``.

    Read from the footers only, on any storage
    (:meth:`~xmatcher.storage.Storage.parquet_row_count`); a footer that
    cannot be read is an error naming the file.
    """
    try:
        return storage.parquet_row_count(rel)
    except (OSError, ValueError) as exc:
        raise _unreadable_footer(storage, rel, exc) from exc


def _unreadable_footer(storage: Storage, rel: str, exc: Exception) -> CrossMatchError:
    return CrossMatchError(
        f"cannot read the Parquet footer of {str(storage.root).rstrip('/')}/{rel}: {exc}"
    )


def _absolute_root(root: str) -> str:
    if root.startswith("vos:"):
        return root
    return str(Path(os.path.expandvars(root)).expanduser().absolute())


def _catalogue_root(src: CatalogueSource, cache_root: str | None) -> tuple[str, str]:
    """(storage root URI, HATS rel) for a local HATS catalogue.

    A local root is absolute, with ``~`` and variables expanded here: Ray
    workers run in another directory, and may have another home.

    Mirrored sources (``hats_cache_rel`` set) live under a cache root —
    their own ``hats_cache_root`` when it is known (a replica copy found
    by the no-sync walk), else the cache root argument; plain local HATS
    dirs are opened with the catalogue dir as root.
    """
    if src.hats_cache_rel:
        from .storage import default_cache_root

        root = str(src.hats_cache_root or cache_root or default_cache_root())
        return _absolute_root(root), src.hats_cache_rel
    root = str(src.path or src.access_identifier or "")
    if root and not root.startswith("vos:"):
        from .community import assert_sync_complete  # noqa: PLC0415

        root = _absolute_root(root)
        assert_sync_complete(Path(root))
    return root, ""


def check_columns(
    src: CatalogueSource,
    number: int,
    columns: Collection[str],
    needed: Iterable[str],
) -> None:
    """Raise when catalogue ``number`` lacks a ``needed`` column.

    ``columns`` are the ones its data holds.  The message names the options
    that give the missing ones.
    """
    missing = [name for name in dict.fromkeys(needed) if name not in columns]
    if not missing:
        return
    declared = {
        getattr(src, key): f"{key}_{number}"
        for key in SIDE_SOURCE_OPTIONS
        if key.endswith("_column")
    }
    options = dict.fromkeys(
        declared.get(name, f"astrometric_covariance_columns_{number}") for name in missing
    )
    shown = ", ".join(list(columns)[:_LISTED_COLUMNS])
    if len(columns) > _LISTED_COLUMNS:
        shown += f" and {len(columns) - _LISTED_COLUMNS} more"
    raise InputError(
        f"Catalogue {number} ('{src.name}') has no column "
        f"{', '.join(repr(name) for name in missing)}: set {', '.join(options)} to what the "
        f"catalogue calls it. Its columns are: {shown}."
    )


#: Column names an error message lists before it counts the rest.
_LISTED_COLUMNS = 30


def union_columns(src: CatalogueSource, number: int, spec: MatchSpec) -> list[str]:
    """The columns of catalogue ``number`` a union with ``spec`` reads.

    ``scaled-positional-errors`` and ``error-ellipse`` need positional errors of every catalogue.
    """
    if spec.match_method in (
        "scaled-positional-errors",
        "error-ellipse",
    ) and not matchers._has_error_info(src):
        raise OptionError(
            f"match_method={spec.match_method!r} needs the positional errors of every catalogue; catalogue "
            f"{number} ('{src.name}') has none. Set ra_err_column_{number} and dec_err_column_{number} "
            f"(or default_pos_error_arcsec_{number})."
        )
    return list(matchers.match_columns(src, spec, side=min(number, 2) - 1))


def _list_partitions(
    rel: str, storage: Storage, props: Mapping[str, str]
) -> tuple[list[PartitionPlan], list[str]]:
    """The partitions of a HATS tree, and its ``Npix=`` entries that are none.

    :func:`~xmatcher.hats_native.scan_hats_pixels` for any storage: a
    partition is ``Norder=*/Dir=*/Npix=N`` followed by ``.parquet``, by the
    ``hats_npix_suffix`` of ``props``, or by nothing (a directory).

    Supports both ``<root>/Norder=…`` (flat) and ``<root>/dataset/Norder=…``
    (the layout `hats` tools write) top-level arrangements.
    """
    out: list[PartitionPlan] = []
    strays: list[str] = []
    suffixes = {"", *npix_suffixes(props)}

    def walk_order(order_name: str, order_rel: str) -> None:
        if not order_name.startswith("Norder="):
            return
        try:
            order = int(order_name.split("=")[1].rstrip("/"))
        except ValueError:
            return
        for dir_name in sorted(storage.list(order_rel)):
            if not dir_name.startswith("Dir="):
                continue
            dir_rel = f"{order_rel}/{dir_name}"
            for pix_name in sorted(storage.list(dir_rel)):
                if not pix_name.startswith("Npix="):
                    continue
                pix, rest = split_npix(pix_name.rstrip("/"))
                if pix is None or rest not in suffixes:
                    strays.append(f"{dir_rel}/{pix_name}")
                    continue
                out.append(PartitionPlan(order=order, pix=pix, rel=f"{dir_rel}/{pix_name}"))

    root_entries = sorted(storage.list(rel) if rel else storage.list(""))
    bases: list[str] = []
    if any(e.startswith("Norder=") for e in root_entries):
        bases = [rel] if rel else [""]
    elif "dataset" in root_entries:
        bases = [f"{rel}/dataset" if rel else "dataset"]
    else:
        bases = [rel] if rel else [""]
    for base in bases:
        for order_name in sorted(storage.list(base)):
            walk_order(order_name, f"{base}/{order_name}" if base else order_name)
    return out, strays


def _declared_pixels(rel: str, storage: Storage) -> set[tuple[int, int]] | None:
    """The pixels that a tree's partition index says have rows (``None`` without an index)."""
    for name in PARTITION_INDEXES:
        path = f"{rel}/{name}" if rel else name
        if not storage.exists(path):
            continue
        if isinstance(storage, LocalStorage):
            info = read_partition_index(Path(storage.root) / path)
        else:
            with tempfile.TemporaryDirectory(prefix="xmatcher-partitions-") as scratch:
                local = Path(scratch) / Path(name).name
                storage.stage_in(path, local)
                info = read_partition_index(local)
        pixels = info.select("Norder", "Npix").rows()
        if len(set(pixels)) != len(pixels) or any(None in pixel for pixel in pixels):
            raise CrossMatchError(f"Duplicate or null pixel in HATS partition inventory: {path}")
        if "count" in info.columns:  # an empty pixel needs no file
            info = info.filter(pl.col("count").ne_missing(0))
        return set(info.select("Norder", "Npix").rows())
    return None


def _validate_partition_inventory(
    rel: str,
    storage: Storage,
    parts: Sequence[PartitionPlan],
    props: dict[str, str],
    *,
    source: str,
    strays: Sequence[str] = (),
    count_rows: bool = True,
) -> None:
    """Check the partition files against the tree's declared inventory.

    ``strays`` are the ``Npix=`` entries that are no partitions: without an
    inventory, nothing tells whether rows are missing.

    With ``count_rows`` every footer is read: each partition's ``est_rows``
    is set and the total must match ``hats_nrows``. Without it only the
    inventory is compared (and the footers of unlisted partitions read), so
    a planner that reads footers lazily keeps doing so.
    """
    declared = _declared_pixels(rel, storage)
    if declared is None and strays:
        raise CrossMatchError(
            f"Catalogue '{source}' has {len(strays)} Npix= entries that are not partitions named "
            f"Npix=N.parquet or Npix=N/ (first: {strays[0]}); rename them, or set "
            "hats_npix_suffix in its properties."
        )
    on_disk = {(part.order, part.pix) for part in parts}
    if not parts and (props.get("hats_nrows") != "0" or declared != set()):
        raise CrossMatchError(f"Catalogue '{source}' has no HATS partitions under {rel!r}.")
    if len(on_disk) != len(parts):
        raise CrossMatchError(f"Catalogue '{source}' has duplicate HATS partitions.")
    total = 0
    if count_rows:
        _prefetch_rows([(part, storage) for part in parts])
        total = sum(_partition_rows(part, storage) for part in parts)
    if declared is not None:
        missing = declared - on_disk
        # A source can have placeholder files for empty sky pixels. Accept
        # extra partitions only when they hold no rows: their footers are
        # read (or reused), and they are empty unless the inventory is wrong.
        unlisted = {
            (part.order, part.pix)
            for part in parts
            if (part.order, part.pix) not in declared and _partition_rows(part, storage) != 0
        }
        if missing or unlisted:
            raise CrossMatchError(
                f"Catalogue '{source}' HATS partition inventory disagrees with its files "
                f"({len(missing)} missing, {len(unlisted)} unlisted)."
            )
    advertised = props.get("hats_nrows")
    if (
        count_rows
        and advertised is not None
        and advertised.isdecimal()
        and total != int(advertised)
    ):
        raise CrossMatchError(
            f"Catalogue '{source}' advertises {advertised} HATS rows, but its files contain {total}."
        )


def _catalogue_schema(storage: Storage, rel: str) -> dict[str, pl.DataType]:
    """Column name -> complete polars dtype ('{}' when unknown)."""
    try:
        return dict(storage.parquet_schema(rel))
    except Exception:  # noqa: BLE001 - schema is best-effort; empty means unknown
        return {}


def _tree_schema(
    storage: Storage, rel: str, parts: Sequence[PartitionPlan], *, declared: bool = False
) -> dict[str, pl.DataType]:
    """Every column of a tree, with a type that holds its values ('{}' when unknown).

    From the footers of all ``parts``, whose rows are counted on the way: files
    can differ, as some trees leave out the columns that a partition has no
    value of. With ``declared``, and in a tree without partitions,
    ``_common_metadata`` gives the schema when the tree has that file.
    """
    if declared or not parts:
        prefix = f"{rel}/" if rel else ""
        for file in (f"{prefix}dataset/_common_metadata", f"{prefix}_common_metadata"):
            if schema := _catalogue_schema(storage, file):
                return schema
    if not parts:
        return {}

    def read(part: PartitionPlan) -> pl.Schema:
        try:
            schema, part.est_rows = storage.partition_summary(part.rel)
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            raise _unreadable_footer(storage, part.rel, exc) from exc
        return schema

    with ThreadPoolExecutor(max_workers=min(_FOOTER_THREADS, len(parts))) as pool:
        return dict(common_schema(pool.map(read, parts)))


def _partition_rows(part: PartitionPlan, storage: Storage) -> int:
    """A partition's rows, from its footers: read once, then kept in ``est_rows``."""
    if part.est_rows is None:
        part.est_rows = _row_count(storage, part.rel)
    return part.est_rows


#: Parquet footers read at once while planning (I/O bound: threads, not CPUs).
_FOOTER_THREADS = 16


def _prefetch_rows(
    parts: Sequence[tuple[PartitionPlan, Storage]], *, threads: int = _FOOTER_THREADS
) -> None:
    """Fill the ``est_rows`` of ``parts`` from their footers, on a thread pool."""
    todo = [(part, storage) for part, storage in parts if part.est_rows is None]
    threads = min(threads, len(todo))
    if threads <= 1:
        for part, storage in todo:
            _partition_rows(part, storage)
        return
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(lambda item: _partition_rows(*item), todo))


TileIndex = tuple[np.ndarray, np.ndarray, np.ndarray]
#: A catalogue's tile intervals grouped by motion level: ``(level_deg, tiles)``.
MotionIndex = list[tuple[float, TileIndex]]


def _partition_index(
    cat: CataloguePlan, depth: int, members: Sequence[int] | None = None
) -> TileIndex:
    """Sorted disjoint tile intervals at the catalogue's deepest order.

    ``members`` restricts the index to those partition indices.
    """
    chosen = range(len(cat.partitions)) if members is None else members
    intervals = sorted(
        (
            cat.partitions[i].pix << (2 * (depth - cat.partitions[i].order)),
            (cat.partitions[i].pix + 1) << (2 * (depth - cat.partitions[i].order)),
            i,
        )
        for i in chosen
    )
    starts, ends, indices = np.asarray(intervals, dtype=np.int64).reshape(-1, 3).T
    if np.any(starts[1:] < ends[:-1]):
        raise CrossMatchError(f"Catalogue '{cat.name}' has overlapping HATS partitions")
    return starts, ends, indices


def _motion_level_deg(motion_deg: float) -> float:
    """``motion_deg`` rounded up to a power-of-two number of arcsec (0 stays 0).

    Partitions are grouped by this level, so a candidate search needs one
    cone per level present rather than one per partition.
    """
    if motion_deg <= 0.0:
        return 0.0
    arcsec = motion_deg * 3600.0
    return min(180.0, 2.0 ** max(0, math.ceil(math.log2(arcsec))) / 3600.0)


def _motion_index(cat: CataloguePlan, depth: int) -> MotionIndex:
    """Tile intervals of ``cat`` grouped by the motion level of each partition."""
    _partition_index(cat, depth)  # every partition at once: overlaps are an error
    levels: dict[float, list[int]] = {}
    for i, part in enumerate(cat.partitions):
        levels.setdefault(_motion_level_deg(part.motion_deg), []).append(i)
    return [
        (level, _partition_index(cat, depth, members)) for level, members in sorted(levels.items())
    ]


def _cone_candidate_idx(
    part: PartitionPlan,
    catalogues: Sequence[CataloguePlan],
    depths: Sequence[int],
    base_radius: float,
    centre: int | None = None,
    pix_index: Sequence[MotionIndex] | None = None,
) -> dict[int, list[int]]:
    """Partitions of the other catalogues within reach of ``part``.

    A partition ``Q`` is a candidate when its cell intersects the cone of
    radius ``base_radius + m_Q`` around ``part``'s pixel centre, ``m_Q``
    being ``Q``'s motion level (see :func:`_motion_index`): one fast-moving
    partition widens only its own reach, never every chunk's cone.

    Compressed cone intervals are intersected with actual input tiles:
    expanding a fully covered parent into every deepest-order child can
    exhaust memory on sparse, high-order catalogues, while binary searches on
    disjoint tile intervals keep every intersecting tile without expansion.
    """
    cand: dict[int, list[int]] = {}
    for j, other in enumerate(catalogues):
        if j == centre or not other.partitions:
            continue
        levels = pix_index[j] if pix_index is not None else _motion_index(other, depths[j])
        seen: set[int] = set()
        for level, (starts, ends, indices) in levels:
            radius = min(180.0, base_radius + level)
            for lo, hi in _cone_ranges(part.order, part.pix, radius, depths[j]):
                first = np.searchsorted(ends, lo, side="right")
                last = np.searchsorted(starts, hi, side="left")
                seen.update(indices[first:last].tolist())
        if seen:
            cand[j] = sorted(seen)
    return cand


def build_union_plan(
    sources: Sequence[CatalogueSource],
    *,
    sep_arcsec: float,
    task_rows: int,
    chunk_memory_gib: float,
    max_combinations_per_source: int,
    out_dir: str,
    cache_root: str | None = None,
    match_method: str = "angular-separation",
    max_normalized_offset: float = 1.0,
    target_epoch: float | None = None,
    pm_prior: bool = False,
    pm_prior_magnitude_column: str | None = None,
    require_motion: bool = False,
    motion_bounds: MotionBounds | None = None,
) -> UnionPlan:
    """Return a :class:`UnionPlan`; every source must be a local HATS dir.

    With ``target_epoch``, every partition of a catalogue that can move is
    read (only the columns its propagation uses) and its largest move is
    stored in :attr:`PartitionPlan.motion_deg`.  ``motion_bounds`` measures
    a list of ``(catalogue, partition)`` items; the default uses a local
    thread pool, and the Ray driver passes one that runs them as Ray tasks.
    """
    if not sources:
        raise CrossMatchError("union needs at least one catalogue")
    if not math.isfinite(sep_arcsec) or sep_arcsec <= 0:
        raise CrossMatchError(f"radius_arcsec must be positive, got {sep_arcsec}")
    if match_method not in ("angular-separation", "scaled-positional-errors", "error-ellipse"):
        raise CrossMatchError(
            f"engine='ray-union' supports matcher in ('angular-separation', 'scaled-positional-errors', 'error-ellipse'), got match_method='{match_method}'."
        )
    for name, value in (
        ("max_combinations_per_source", max_combinations_per_source),
        ("task_rows", task_rows),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0 or int(value) != value:
            raise CrossMatchError(f"{name} must be a positive integer, got {value}")
    for name, limit in (
        ("chunk_memory_gib", chunk_memory_gib),
        ("max_normalized_offset", max_normalized_offset),
    ):
        if not math.isfinite(limit) or limit <= 0:
            raise CrossMatchError(f"{name} must be positive and finite, got {limit}")
    if target_epoch is not None and not math.isfinite(target_epoch):
        raise CrossMatchError("target_epoch must be finite")
    max_combinations_per_source = int(max_combinations_per_source)
    task_rows = int(task_rows)
    chunk_memory_gib = float(chunk_memory_gib)

    spec = MatchSpec(
        radius_arcsec=float(sep_arcsec),
        match_method=match_method,
        max_normalized_offset=float(max_normalized_offset),
        target_epoch=target_epoch,
        pm_prior=pm_prior,
    )
    catalogues: list[CataloguePlan] = []
    used = {SEP_COLUMN, *_FIXED_COLS, *_sep_columns(len(sources))}

    for ci, src in enumerate(sources):
        root, rel = _catalogue_root(src, cache_root)
        storage = open_storage(root)
        props = _read_hats_properties(storage, rel)
        parts, strays = _list_partitions(rel, storage, props)
        schema = _tree_schema(storage, rel, parts)
        _validate_partition_inventory(rel, storage, parts, props, source=src.name, strays=strays)
        # RING-ordered copies (remote mirrors preserve the source's own
        # hats_ordering property) are converted to NESTED in the plan
        # geometry: every downstream pixel computation (_pixel_center_deg,
        # _cone_ranges, the tile interval shifts, the rest
        # tiling) is NESTED, and the output is always NESTED hub tiling.
        ordering = next((v for k, v in props.items() if k.lower() == "hats_ordering"), "")
        if ordering.upper() == "RING":
            _ring_to_nested(parts)
            logger.info(
                "catalogue '%s': hats_ordering=RING — converted %d partition pixel(s) to NESTED",
                src.name,
                len(parts),
            )
        parts.sort(key=lambda p: (p.order, p.pix))
        if "file_loc" in schema:  # partition_info-style file is not data
            schema = {}
        cols = list(schema)
        if not cols:
            # Without the partition schema the plan cannot name this
            # catalogue's output columns (or type its all-null blocks), and
            # every chunk would fail hours later.  Fail here instead, with the
            # root named — non-local roots (e.g. `vos:`) need the schema read
            # through Storage.parquet_schema.
            raise CrossMatchError(
                f"Cannot read the HATS schema of catalogue '{src.name}' "
                f"({root!r}/{rel!r}); the union plan needs each catalogue's "
                "column list before it starts. Check the cache copy is readable."
            )
        # HATS trees name their coordinates (PS1 raMean, ZTF objra).
        src = replace(
            src,
            ra_column=src.ra_column or props.get("hats_col_ra") or "ra",
            dec_column=src.dec_column or props.get("hats_col_dec") or "dec",
        )
        check_columns(src, ci + 1, cols, union_columns(src, ci + 1, spec))
        # Named in alphabetical order, as the in-memory union names its columns
        # (results.result_names): an input's own `id_2` then keeps that name in
        # both or in neither.
        names: dict[str, str] = {}
        for col in sorted(cols):
            names[col] = col
            while names[col] in used:
                names[col] = f"{names[col]}_{ci + 1}"
            used.add(names[col])
        final_cols = [names[col] for col in cols]

        dtypes: dict[str, pl.DataType] = {
            final: schema[orig] for orig, final in zip(cols, final_cols, strict=True)
        }
        col_map = dict(zip(cols, final_cols, strict=True))

        def _map_col(c: str | None, cmap: dict[str, str] = col_map) -> str | None:
            if c is None:
                return None
            return cmap.get(c, c)

        cov_cols = (
            {k: col_map.get(v, v) for k, v in src.astrometric_covariance_columns.items()}
            if src.astrometric_covariance_columns
            else None
        )

        catalogues.append(
            CataloguePlan(
                name=src.name,
                root=str(storage.root) if isinstance(storage, LocalStorage) else root,
                rel=rel,
                ra=col_map[str(src.ra_column)],
                dec=col_map[str(src.dec_column)],
                partitions=parts,
                cols=cols,
                final_cols=final_cols,
                dtypes=dtypes,
                ra_err_column=_map_col(src.ra_err_column),
                dec_err_column=_map_col(src.dec_err_column),
                corr_column=_map_col(src.corr_column),
                astrometric_covariance_columns=cov_cols,
                pos_err_units=src.pos_err_units or "arcsec",
                default_pos_error_arcsec=src.default_pos_error_arcsec,
                epoch=src.epoch,
                epoch_column=_map_col(src.epoch_column),
                pm_ra_column=_map_col(src.pm_ra_column),
                pm_dec_column=_map_col(src.pm_dec_column),
                parallax_column=_map_col(src.parallax_column),
                radial_velocity_column=_map_col(src.radial_velocity_column),
                frame=src.frame or "icrs",
                epoch_unit=src.epoch_unit,
                pm_prior_magnitude_column=col_map.get(pm_prior_magnitude_column or ""),
            )
        )

    if pm_prior_magnitude_column and not any(c.pm_prior_magnitude_column for c in catalogues):
        raise InputError(
            f"pm_prior_magnitude_column '{pm_prior_magnitude_column}' is in none of the "
            f"catalogues {', '.join(repr(cat.name) for cat in catalogues)}."
        )

    if target_epoch is not None:
        # Measure how far each partition's rows move to the target epoch: a
        # fixed motion margin silently misses high-proper-motion sources, and
        # one global maximum would let a single fast (or corrupt) row widen
        # every chunk's cone.  Positional errors need no scan: the radius is
        # the hard ceiling of every matcher's pair test.
        bounds_plan = UnionPlan(
            catalogues,
            sep_arcsec,
            max_combinations_per_source,
            out_dir,
            match_method=match_method,
            max_normalized_offset=float(max_normalized_offset),
            target_epoch=float(target_epoch),
            pm_prior=pm_prior,
            require_motion=require_motion,
        )
        items = [
            (ci, pi)
            for ci, cat in enumerate(catalogues)
            if _moves(cat, target_epoch)
            for pi in range(len(cat.partitions))
        ]
        measured = (motion_bounds or _local_motion_bounds)(bounds_plan, items)
        for (ci, pi), motion in zip(items, measured, strict=True):
            catalogues[ci].partitions[pi].motion_deg = float(motion)
    sep_deg = float(sep_arcsec) / 3600.0
    # A centre row of catalogue k decides ownership through a chain of at most
    # k mates in lower catalogues (see _lower_position_rows), so the pool must
    # reach k radii beyond the row, not one.
    hops = max(2, len(catalogues) - 1)

    # Each centre partition's cone, but for the candidate partition's own motion,
    # which is added per motion level.
    reach = [
        [
            radius + part.motion_deg + hops * sep_deg
            for part, radius in zip(cat.partitions, _cell_radii_deg(cat.partitions), strict=True)
        ]
        for cat in catalogues
    ]
    depths = [max((p.order for p in c.partitions), default=0) for c in catalogues]

    chunks: list[ChunkPlan] = []
    covered: list[list[int]] = [[] for _ in catalogues]
    # Open each catalogue's storage once and build each pixel->partition index
    # once: both used to be rebuilt inside the per-partition (O(P)) loops.
    storages = [open_storage(cat.root) for cat in catalogues]
    pix_index = [_motion_index(cat, depths[j]) for j, cat in enumerate(catalogues)]

    out_row_bytes = _output_row_bytes(catalogues)

    def rows_of(j: int, idxs: Iterable[int]) -> int:
        return sum(_partition_rows(catalogues[j].partitions[i], storages[j]) for i in idxs)

    def check_memory(what: str, data: int) -> None:
        if data > chunk_memory_gib * _GIB:
            raise CrossMatchError(
                f"{what} needs ~{data / _GIB:,.2f} GiB for its rows (input pools and one "
                f"output block, from the column types), above --chunk-memory-gib="
                f"{chunk_memory_gib:g}; raise it or re-tile the input with smaller partitions (xmatcher convert --hats-split-rows)."
            )

    for ci, cat in enumerate(catalogues):
        for pi, part in enumerate(cat.partitions):
            cand = _cone_candidate_idx(
                part, catalogues, depths, reach[ci][pi], centre=ci, pix_index=pix_index
            )
            rows = {ci: rows_of(ci, [pi])} | {j: rows_of(j, seen) for j, seen in cand.items()}
            for j, seen in cand.items():
                if j > ci:
                    # only higher catalogues can be *covered* (rest-tracked)
                    covered[j].extend(seen)
            extra = sum(rows.values())
            if extra > task_rows:
                raise CrossMatchError(
                    f"Catalogue '{cat.name}' partition {part.rel} drives a pool of ~{extra} rows "
                    f"— exceeds --task-rows={task_rows}; raise --task-rows or re-tile the input with smaller partitions (xmatcher convert --hats-split-rows)."
                )
            memory = _chunk_memory_bytes(
                catalogues, ci, rows, out_row_bytes, max_combinations_per_source, target_epoch
            )
            check_memory(f"Catalogue '{cat.name}' partition {part.rel}", memory)
            chunks.append(
                ChunkPlan(
                    key=f"c{ci}-{pi:05d}",
                    center=ci,
                    center_idx=pi,
                    cand_idx=cand,
                    est_rows=extra,
                    memory_bytes=memory,
                )
            )

    rest: list[RestPlan] = []
    for ci in range(1, len(catalogues)):
        covered_set = set(covered[ci])
        for pi in range(len(catalogues[ci].partitions)):
            if pi not in covered_set:
                part = catalogues[ci].partitions[pi]
                cand = _cone_candidate_idx(
                    part, catalogues, depths, reach[ci][pi], centre=ci, pix_index=pix_index
                )
                # lower-indexed mates are provably absent (the coverage proof);
                # only higher catalogues can hold a mate of a rest row.
                higher = {k: v for k, v in cand.items() if k > ci}
                memory = _rest_memory_bytes(
                    catalogues,
                    ci,
                    {ci: rows_of(ci, [pi])} | {k: rows_of(k, v) for k, v in higher.items()},
                    out_row_bytes,
                    target_epoch,
                )
                check_memory(f"Catalogue '{catalogues[ci].name}' partition {part.rel}", memory)
                rest.append(RestPlan(cat=ci, part_idx=pi, cand_idx=higher, memory_bytes=memory))

    return UnionPlan(
        catalogues=catalogues,
        sep_arcsec=sep_arcsec,
        max_combinations_per_source=max_combinations_per_source,
        chunk_memory_gib=chunk_memory_gib,
        out_dir=out_dir,
        chunks=chunks,
        rest=rest,
        rest_keys={(r.cat, r.part_idx) for r in rest},
        match_method=match_method,
        max_normalized_offset=float(max_normalized_offset),
        target_epoch=float(target_epoch) if target_epoch is not None else None,
        pm_prior=bool(pm_prior),
        require_motion=require_motion,
    )


# --------------------------------------------------------------------------- #
# task internals (run inside Ray workers; the plan arrives via ray.put)
# --------------------------------------------------------------------------- #
def _check_coords(frame: pl.DataFrame, ra: str, dec: str, what: str) -> None:
    """Reject non-finite or out-of-range coordinates before they reach the
    sky index or the cdshealpix Rust core (which panics with
    pyo3_runtime.PanicException)."""
    if not frame.height:
        return
    ra_v = frame[ra].cast(pl.Float64).to_numpy()
    dec_v = frame[dec].cast(pl.Float64).to_numpy()
    bad = ~(np.isfinite(ra_v) & np.isfinite(dec_v) & (dec_v >= -90.0) & (dec_v <= 90.0))
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        raise CrossMatchError(
            f"{int(bad.sum())} rows of {what} have non-finite or out-of-range "
            f"coordinates (first at row {first}); clean the inputs before matching"
        )


def _plan_source(cat: CataloguePlan) -> CatalogueSource:
    """Reconstruct a ``CatalogueSource`` matching the renamed partition columns."""
    return CatalogueSource(
        name=cat.name,
        is_local=True,
        ra_column=cat.ra,
        dec_column=cat.dec,
        ra_err_column=cat.ra_err_column,
        dec_err_column=cat.dec_err_column,
        corr_column=cat.corr_column,
        astrometric_covariance_columns=cat.astrometric_covariance_columns,
        pos_err_units=cat.pos_err_units,
        default_pos_error_arcsec=cat.default_pos_error_arcsec,
        epoch=cat.epoch,
        epoch_column=cat.epoch_column,
        pm_ra_column=cat.pm_ra_column,
        pm_dec_column=cat.pm_dec_column,
        parallax_column=cat.parallax_column,
        radial_velocity_column=cat.radial_velocity_column,
        frame=cat.frame,
        epoch_unit=cat.epoch_unit,
    )


def _read_cat(
    cat: CataloguePlan, idxs: Sequence[int], columns: Sequence[str] | None = None
) -> pl.DataFrame:
    """Rows of the given partitions, with the catalogue's final columns.

    ``columns`` (final names) limits the read to those columns.  A column a
    partition's files lack is null.
    """
    storage = open_storage(cat.root)
    names = {
        orig: final
        for orig, final in zip(cat.cols, cat.final_cols, strict=True)
        if columns is None or final in columns
    }
    schema = {orig: cat.dtypes[final] for orig, final in names.items()}
    frames = [storage.read_partition(cat.partitions[i].rel, schema) for i in idxs]
    return pl.concat(frames).rename(names)


def _matched_position(frame: pl.DataFrame, cat: CataloguePlan) -> tuple[np.ndarray, np.ndarray]:
    """The RA and Dec the rows of ``cat`` are matched at, in degrees.

    Those at the target epoch where the alignment added them; the catalogue's
    own columns never change.
    """
    moved = alignment._EPOCH_RA in frame.columns
    ra, dec = (alignment._EPOCH_RA, alignment._EPOCH_DEC) if moved else (cat.ra, cat.dec)
    return frame[ra].cast(pl.Float64).to_numpy(), frame[dec].cast(pl.Float64).to_numpy()


def _align(frame: pl.DataFrame, cat: CataloguePlan, plan: UnionPlan) -> pl.DataFrame:
    """Add ``frame``'s positions at the plan's target epoch, as every task does.

    Coordinates are checked before and after: propagation of a row with
    broken astrometry can produce a non-finite position, which must stop the
    task rather than reach the matcher or the HEALPix index.
    """
    what = f"catalogue '{cat.name}'"
    _check_coords(frame, cat.ra, cat.dec, what)
    if plan.target_epoch is None or not frame.height:
        return frame
    target_epoch = float(plan.target_epoch)
    frame = alignment.align_to_epoch(
        frame,
        _plan_source(cat),
        target_epoch,
        match_method=plan.match_method,
        pm_prior=plan.pm_prior,
        magnitude_column=cat.pm_prior_magnitude_column,
        require_motion=plan.require_motion,
    )
    _check_coords(
        frame, alignment._EPOCH_RA, alignment._EPOCH_DEC, f"{what} at epoch {target_epoch}"
    )
    return frame


def _moves(cat: CataloguePlan, target_epoch: float | None) -> bool:
    """Whether propagation to ``target_epoch`` can move this catalogue's rows."""
    return bool(
        target_epoch is not None
        and cat.pm_ra_column
        and cat.pm_dec_column
        and (cat.epoch_column or cat.epoch is not None)
    )


def _alignment_columns(cat: CataloguePlan) -> list[str]:
    """The final columns :func:`_align` and the matchers read for ``cat``."""
    used = {
        cat.ra,
        cat.dec,
        cat.epoch_column,
        cat.pm_ra_column,
        cat.pm_dec_column,
        cat.parallax_column,
        cat.radial_velocity_column,
        cat.ra_err_column,
        cat.dec_err_column,
        cat.corr_column,
        cat.pm_prior_magnitude_column,
        *(cat.astrometric_covariance_columns or {}).values(),
    }
    return [col for col in cat.final_cols if col in used]


def _partition_motion_deg(plan: UnionPlan, ci: int, pi: int) -> float:
    """Largest move, degrees, of any row of one partition to the target epoch.

    Reads only the columns the propagation uses and moves them with
    :func:`_align`, exactly as a chunk task will.
    """
    cat = plan.catalogues[ci]
    frame = _read_cat(cat, [pi], _alignment_columns(cat))
    if not frame.height:
        return 0.0
    moved = _align(frame, cat, plan)
    before = positions._radec_to_xyz(*_matched_position(frame, cat))
    after = positions._radec_to_xyz(*_matched_position(moved, cat))
    chord = float(np.max(np.linalg.norm(after - before, axis=1)))
    return float(positions._chord_to_arcsec(chord)) / 3600.0


#: Measures ``(catalogue, partition)`` items of a plan: one motion per item.
MotionBounds = Callable[["UnionPlan", Sequence[tuple[int, int]]], list[float]]
#: Partitions measured at once by the local (thread pool) motion bounds.
_BOUNDS_THREADS = 8


def _local_motion_bounds(plan: UnionPlan, items: Sequence[tuple[int, int]]) -> list[float]:
    """:func:`_partition_motion_deg` of every item, on a local thread pool."""
    threads = min(_BOUNDS_THREADS, len(items))
    if threads <= 1:
        return [_partition_motion_deg(plan, ci, pi) for ci, pi in items]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(lambda item: _partition_motion_deg(plan, *item), items))


def _extract_matcher_err(frame: pl.DataFrame, cat: CataloguePlan, match_method: str) -> Any:
    """Extract per-row positional sigma (``scaled-positional-errors``) or covariance tuple (``error-ellipse``)."""
    if frame.height == 0 or match_method == "angular-separation":
        return None
    src_meta = _plan_source(cat)
    if match_method == "scaled-positional-errors":
        sig = positions._pos_sigma_arcsec(frame, src_meta)
        if sig is None:
            raise CrossMatchError(
                f"match_method='scaled-positional-errors' requires positional errors on catalogue '{cat.name}'"
            )
        return sig
    if match_method == "error-ellipse":
        cov = positions._pos_covariance(frame, src_meta)
        if cov is None:
            raise CrossMatchError(
                f"match_method='error-ellipse' requires positional errors on catalogue '{cat.name}'"
            )
        return cov
    return None


def _pair_radius_arcsec(
    plan: UnionPlan,
    centre_err: Any,
    pool_errs: Sequence[Any],
) -> float:
    """Search radius, arcsec, for the candidate pairs of chunk and rest tasks.

    ``sep_arcsec`` is the hard ceiling for every matcher, as in the serial
    engines; positional errors can only narrow the search.  The chunk cone
    (``max(2, N-1) * sep``) relies on that bound to hold every chain of mates.
    """
    base = float(plan.sep_arcsec)
    if plan.match_method == "scaled-positional-errors" and centre_err is not None:
        c_max = float(np.nanmax(centre_err)) if len(centre_err) else 0.0
        p_max = max(
            (float(np.nanmax(pe)) for pe in pool_errs if pe is not None and len(pe)),
            default=0.0,
        )
        bound = float(plan.max_normalized_offset) * (c_max + p_max)
        if np.isfinite(bound) and bound > 0.0:
            return min(base, bound)
    elif plan.match_method == "error-ellipse" and centre_err is not None:
        radii = [
            matchers._skyellipse_search_radius(
                centre_err, pe, float(plan.max_normalized_offset), float(plan.sep_arcsec)
            )
            for pe in pool_errs
            if pe is not None and len(pe[0])
        ]
        if radii:
            return min(base, max(radii))
    return base


def _sky_search(ra: np.ndarray, dec: np.ndarray) -> positions._SkySearch | None:
    """A torchsky sky index over ``(ra, dec)`` (``None`` for no rows)."""
    return positions._SkySearch(ra, dec) if len(ra) else None


def _pairs_within(
    search: positions._SkySearch | None,
    ra: np.ndarray,
    dec: np.ndarray,
    radius_arcsec: float,
    *,
    lower_pool: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(row, pool row, sep)`` of every pair within the radius, by (row, pool row).

    A pair is judged by the tasks of both its rows, which must agree: it is
    always measured from the lower catalogue, as in the sequential union.
    ``lower_pool`` says that this is the pool's.
    """
    if search is None or not len(ra):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0, dtype=float)
    if lower_pool:
        return search.within_from_right(ra, dec, radius_arcsec)
    return search.within(ra, dec, radius_arcsec)


def _err_take(err: Any, match_method: str, rows: np.ndarray) -> Any:
    """Rows of a ``scaled-positional-errors`` sigma array or ``error-ellipse`` covariance tuple."""
    if err is None:
        return None
    if match_method == "scaled-positional-errors":
        return np.asarray(err, dtype=float)[rows]
    if match_method == "error-ellipse":
        return tuple(np.asarray(part)[rows] for part in err)
    return None


def _pair_keep(
    match_method: str,
    max_normalized_offset: float,
    c_ra: np.ndarray,
    c_dec: np.ndarray,
    c_err: Any,
    ra: np.ndarray,
    dec: np.ndarray,
    p_err: Any,
    idx: np.ndarray,
    seps: np.ndarray,
    *,
    lower_pool: bool,
) -> np.ndarray:
    """Which candidate pairs pass the matcher's pair criterion.

    Pair ``i`` joins a centre at ``(c_ra[i], c_dec[i])`` with errors
    ``c_err`` (already taken per pair, see :func:`_err_take`) to pool row
    ``idx[i]`` at separation ``seps[i]``. ``lower_pool``: see :func:`_pairs_within`.
    """
    if match_method == "scaled-positional-errors" and c_err is not None and p_err is not None:
        limit = float(max_normalized_offset) * (c_err + np.asarray(p_err, dtype=float)[idx])
        return np.isfinite(limit) & np.isfinite(seps) & (seps <= limit)
    if match_method == "error-ellipse" and c_err is not None and p_err is not None:
        # Exact tangent-plane offset and rotated covariances: ΔRA·cos(mean Dec)
        # is wrong near the poles, where a close pair can differ by 180° in RA.
        centre = (c_ra, c_dec, c_err)
        pool = (ra[idx], dec[idx], tuple(part[idx] for part in p_err))
        (a_ra, a_dec, a_err), (b_ra, b_dec, b_err) = (
            (pool, centre) if lower_pool else (centre, pool)
        )
        d2 = matchers._skyellipse_d2(a_ra, a_dec, b_ra, b_dec, a_err, b_err)
        return np.isfinite(d2) & (d2 <= float(max_normalized_offset) ** 2)
    return np.ones(idx.size, dtype=bool)


def _kept_pairs(
    match_method: str,
    max_normalized_offset: float,
    c_ra: np.ndarray,
    c_dec: np.ndarray,
    c_err: Any,
    pool: tuple[np.ndarray, np.ndarray],
    p_err: Any,
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    lower_pool: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ``pairs`` (centre row, pool row, sep) that pass :func:`_pair_keep`."""
    li, rj, sep = pairs
    if not li.size or match_method == "angular-separation":
        return pairs
    keep = _pair_keep(
        match_method,
        max_normalized_offset,
        c_ra[li],
        c_dec[li],
        _err_take(c_err, match_method, li),
        pool[0],
        pool[1],
        p_err,
        rj,
        sep,
        lower_pool=lower_pool,
    )
    return li[keep], rj[keep], sep[keep]


def _lower_position_rows(
    plan: UnionPlan,
    centre_cat: int,
    partner_globals: Sequence[int],
    pools: Sequence[tuple[np.ndarray, np.ndarray]],
    pool_errs: Sequence[Any],
) -> list[np.ndarray | None]:
    """Mark the pool rows of catalogues below the centre that lead a row set.

    The sequential union positions a merged row at its lowest-indexed member,
    so a row of catalogue ``j`` that matched a leading row of a lower catalogue
    is folded into that row and no longer offers its own position.  A later
    catalogue's row that only matches such a folded row is unmatched in the
    sequential union and must lead its own row set; gating it on the folded
    mate would drop it from the output entirely.

    Catalogue 0 rows always lead.  A row of catalogue ``j`` leads iff it has
    no mate among the leading rows of catalogues below ``j``.  The chunk cone
    covers ``centre_cat`` such hops, so every status reached from a centre row
    is decided from complete neighbourhoods.  Higher catalogues get ``None``.
    """
    masks: list[np.ndarray | None] = [None] * len(partner_globals)
    lower = [kk for kk, k in enumerate(partner_globals) if k < centre_cat]
    leader_search: dict[int, tuple[np.ndarray, positions._SkySearch | None]] = {}
    for kk in lower:
        ra, dec = pools[kk]
        lead = np.ones(len(ra), dtype=bool)
        for jj in lower:
            if not len(ra) or partner_globals[jj] >= partner_globals[kk]:
                break
            if jj not in leader_search:
                leaders = np.flatnonzero(masks[jj])
                j_ra, j_dec = pools[jj]
                leader_search[jj] = (leaders, _sky_search(j_ra[leaders], j_dec[leaders]))
            leaders, search = leader_search[jj]
            radius = _pair_radius_arcsec(plan, pool_errs[kk], [pool_errs[jj]])
            li, rj, sep = _pairs_within(search, ra, dec, radius, lower_pool=True)
            li, _, _ = _kept_pairs(
                plan.match_method,
                plan.max_normalized_offset,
                ra,
                dec,
                pool_errs[kk],
                pools[jj],
                pool_errs[jj],
                (li, leaders[rj], sep),
                lower_pool=True,
            )
            lead[li] = False
        masks[kk] = lead
    return masks


def _gather_rows(frame: pl.DataFrame, idx: np.ndarray) -> pl.DataFrame:
    """Frame rows selected by ``idx`` (-1 → all-null row)."""
    if not len(idx):
        return pl.DataFrame()
    if not frame.height:
        return frame
    safe = np.clip(idx, 0, frame.height - 1).astype(np.int64)
    out = frame.gather(pl.Series(safe))
    mask = idx < 0
    if mask.any():
        mask_s = pl.Series(mask, dtype=pl.Boolean)
        out = out.with_columns(
            [pl.when(mask_s).then(None).otherwise(pl.col(c)).alias(c) for c in out.columns]
        )
    return out


def _output_row_bytes(catalogues: Sequence[CataloguePlan]) -> int:
    """Estimated in-memory bytes per output row: every catalogue's columns
    (strings as 16-byte views) and the fixed union columns."""
    dtypes: dict[str, Any] = {}
    for cat in catalogues:
        dtypes.update(cat.dtypes)
    return _row_bytes(dtypes) + 8 * (len(catalogues) - 1) + _FIXED_OUTPUT_BYTES


def _block_rows(centre_rows: int, max_combinations_per_source: int) -> int:
    """Output rows one block of a task may hold before it is split.

    Sized for ``_BLOCK_ROWS_PER_CENTRE`` row sets per centre row, plus room
    for one centre row's ``max_combinations_per_source`` sets so a single row always fits.
    """
    return min(int(centre_rows), _HUB_BLOCK) * _BLOCK_ROWS_PER_CENTRE + int(
        max_combinations_per_source
    )


def _chunk_memory_bytes(
    catalogues: Sequence[CataloguePlan],
    centre: int,
    rows: dict[int, int],
    out_row_bytes: int,
    max_combinations_per_source: int,
    target_epoch: float | None,
) -> int:
    """Estimated bytes of one chunk task's data (the process baseline excluded).

    The centre partition and every candidate pool are held with all their
    columns (:func:`_pool_row_bytes`); one output block is held while it is
    gathered and converted to Arrow (twice the output width).
    """
    pools = sum(n * _pool_row_bytes(catalogues[k], target_epoch) for k, n in rows.items())
    return int(pools + 2 * out_row_bytes * _block_rows(rows[centre], max_combinations_per_source))


def _rest_memory_bytes(
    catalogues: Sequence[CataloguePlan],
    centre: int,
    rows: dict[int, int],
    out_row_bytes: int,
    target_epoch: float | None,
) -> int:
    """Estimated bytes of one rest task's data (the process baseline excluded).

    The rest partition is held with all its columns; partner pools only with
    the columns their positions need (:func:`_alignment_columns`); the output
    is at most one row per rest row.
    """
    total = rows[centre] * (_pool_row_bytes(catalogues[centre], target_epoch) + 2 * out_row_bytes)
    for k, n in rows.items():
        if k != centre:
            cat = catalogues[k]
            used = _alignment_columns(cat)
            total += n * _pool_row_bytes(cat, target_epoch, used)
    return int(total)


def _task_reservation(memory_bytes: int, scale: float) -> int:
    """Ray ``memory`` for a task: ``scale`` x the worker baseline plus its data."""
    return int((ray_cluster.TASK_BASE_BYTES + memory_bytes) * scale)


def _memory_scale(value: float | None) -> float:
    """The ``task_memory_scale`` option of the Ray engines, checked."""
    scale = 1.0 if value is None else float(value)
    if not math.isfinite(scale) or scale < 0:
        raise OptionError(f"task_memory_scale must be >= 0, got {value}")
    return scale


class BlockOverflow(CrossMatchError):
    """A block of centre rows would emit more rows than its budget allows."""


def _block_combos(
    centre_ra: np.ndarray,
    centre_dec: np.ndarray,
    centre_row: np.ndarray,  # global centre row ids (same length)
    pools: Sequence[tuple[np.ndarray, np.ndarray]],
    radius_arcsec: float,
    max_combinations_per_source: int,
    centre_label: int,
    cat_labels: Sequence[int],
    centre_cat: int = 0,
    drop_singles: bool = False,
    match_method: str = "angular-separation",
    max_normalized_offset: float = 1.0,
    centre_err: Any = None,
    pool_errs: Sequence[Any] | None = None,
    max_block_rows: int | None = None,
    block_label: str = "",
    pool_leads: Sequence[np.ndarray | None] | None = None,
    require_source_coverage: bool = False,
    searches: Sequence[positions._SkySearch | None] | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[str], np.ndarray]:
    """Enumerate the row sets of one block of centre rows.

    ``pools[k]`` holds (ra, dec) of candidate rows of catalogue ``k``.
    Returns (cat_sel, cat_sep, srcs, centre_ids):
      * cat_sel[k] — per-output-row id in pool k (-1 = absent);
      * cat_sep[k] — its separation from the centre row, arcsec (NaN = absent);
      * srcs[i] — membership string like ``"1+3"``;
      * centre_ids — per-output-row centre row id (from ``centre_row``).

    A row set takes one mate in every catalogue that has any: the sets of a
    centre row are the product of its mates, never a subset of another set.
    Its position comes from the lowest-indexed catalogue in the set.
    A centre row with a mate that *leads* in a lower catalogue
    (``pool_leads[k]``, see :func:`_lower_position_rows`; ``None`` = every
    row leads) is emitted by that lower centre's chunk and skipped here.
    Mates in lower catalogues that are already folded into a lower row never
    join this row's sets.  ``drop_singles`` (rest partitions) drops the rows
    without a mate: the rest task emits those instead.

    ``max_block_rows`` bounds the rows this block may emit (each row emits
    at most ``min(product, max_combinations_per_source)`` sets, the closest first).  :class:`BlockOverflow` is
    raised *before* the combinations are materialised, so the caller can
    split the block instead of exhausting the worker's memory.

    ``searches[k]`` is a sky index over ``pools[k]``, built once per task
    and reused for every block (built here when not given).  The pairs of
    the whole block are found in one query per pool.
    """
    n_partner = len(pools)
    radius_arcsec = float(radius_arcsec)
    if searches is None:
        searches = [_sky_search(ra, dec) for ra, dec in pools]

    # (centre row, pool row, sep) of every kept pair, sorted by centre row,
    # and each centre row's slice of them.
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    rows = np.arange(len(centre_ra) + 1)
    for k in range(n_partner):
        lower_pool = cat_labels[k] - 1 < centre_cat
        li, rj, pair_sep = _kept_pairs(
            match_method,
            max_normalized_offset,
            centre_ra,
            centre_dec,
            centre_err,
            pools[k],
            pool_errs[k] if pool_errs is not None else None,
            _pairs_within(searches[k], centre_ra, centre_dec, radius_arcsec, lower_pool=lower_pool),
            lower_pool=lower_pool,
        )
        found.append((li, rj, pair_sep, np.searchsorted(li, rows)))

    cat_sel: dict[int, list[int]] = {k: [] for k in range(n_partner)}
    cat_sep: dict[int, list[float]] = {k: [] for k in range(n_partner)}
    centre_out: list[int] = []
    src_out: list[str] = []
    planned = 0
    capped = 0

    for bi in range(len(centre_ra)):
        nbrs: list[tuple[np.ndarray, np.ndarray]] = []  # (sorted idx, sep)
        for _, pool_rows, pool_seps, bounds in found:
            lo, hi = bounds[bi], bounds[bi + 1]
            nbrs.append((pool_rows[lo:hi], pool_seps[lo:hi]))

        # ---- row-level ownership gate ----------------------------------------
        # A centre row of a non-hub catalogue with a mate that LEADS a lower
        # row set is owned by that lower centre (which feeds its higher
        # pools): skip the row here entirely — otherwise its {j, k} row sets
        # would also star from this chunk and the row would participate
        # twice.  A lower mate that is itself folded into an even lower row
        # does not own it: the sequential union compares this row with the
        # folded row's lowest-member position, so the row leads its own sets.
        # Rest rows provably have no lower-indexed mates (the cone-coverage
        # proof); hub chunks (centre_cat == 0) never gate.
        lower = [k for k in range(n_partner) if cat_labels[k] - 1 < centre_cat]
        if any(
            nbrs[k][0].size
            and (
                pool_leads is None
                or pool_leads[k] is None
                or bool(np.asarray(pool_leads[k])[nbrs[k][0]].any())
            )
            for k in lower
        ):
            continue
        for k in lower:
            nbrs[k] = (np.array([], dtype=np.int64), np.array([], dtype=float))

        # ---- combos: one mate per partner that has any (-1 = none) ----------
        if drop_singles and not any(idx_k.size for idx_k, _ in nbrs):
            continue  # the rest task emits this row
        total = math.prod(max(1, idx_k.size) for idx_k, _ in nbrs)
        # Each row emits at most max_combinations_per_source sets (the cap is a best-first
        # traversal below), so this is an upper bound on what the block will
        # hold in memory before it is assembled and written.
        planned += min(total, max_combinations_per_source)
        if max_block_rows is not None and planned > max_block_rows:
            raise BlockOverflow(
                f"{block_label or 'block'}: {len(centre_ra)} centre row(s) expand to "
                f"~{planned:,} output rows, above the block budget of {max_block_rows:,} rows"
            )

        ordered: list[tuple[int, ...]]
        if total <= max_combinations_per_source:
            ordered = list(itertools.product(*[idx_k.tolist() or [-1] for idx_k, _ in nbrs]))
        else:
            # The score is the closest mate's separation. Sorted axes (score
            # infinity where a catalogue has no mate) make it monotone on the
            # product grid. Best-first traversal returns the exact cap without
            # sampling or materialising the complete product; at most
            # O(cap * N) states.
            sorted_lists = []
            sorted_seps = []
            for idx_k, seps_k in nbrs:
                perm = np.lexsort((idx_k, seps_k))
                sorted_lists.append(idx_k[perm] if idx_k.size else np.array([-1]))
                sorted_seps.append(seps_k[perm] if idx_k.size else np.array([np.inf]))

            def state(pos, sorted_lists=sorted_lists, sorted_seps=sorted_seps):
                combo = tuple(int(sorted_lists[k][p]) for k, p in enumerate(pos))
                score = min(float(sorted_seps[k][p]) for k, p in enumerate(pos))
                return score, combo, pos

            origin = (0,) * n_partner
            frontier = [state(origin)]
            visited = {origin}
            ordered = []
            while frontier and len(ordered) < max_combinations_per_source:
                _, combo, pos = heapq.heappop(frontier)
                ordered.append(combo)
                for k in range(n_partner):
                    if pos[k] + 1 >= len(sorted_lists[k]):
                        continue
                    neighbor = pos[:k] + (pos[k] + 1,) + pos[k + 1 :]
                    if neighbor not in visited:
                        visited.add(neighbor)
                        heapq.heappush(frontier, state(neighbor))
            capped += 1
            if require_source_coverage:
                for k, (candidates, _) in enumerate(nbrs):
                    retained = {combo[k] for combo in ordered if combo[k] >= 0}
                    if len(retained) != candidates.size:
                        raise CrossMatchError(
                            f"{block_label}: --max-combinations-per-source={max_combinations_per_source} "
                            f"would omit {candidates.size - len(retained)} eligible source(s) "
                            f"from catalogue {cat_labels[k]}; increase the cap or "
                            "reduce the angular radius."
                        )

        centre_out.extend([int(centre_row[bi])] * len(ordered))
        labels = [centre_label]
        for k, (idx_k, seps_k) in enumerate(nbrs):
            mates = [combo[k] for combo in ordered]
            cat_sel[k].extend(mates)
            if idx_k.size:  # then every set has one of them
                labels.append(int(cat_labels[k]))
                cat_sep[k].extend(seps_k[np.searchsorted(idx_k, mates)].tolist())
            else:
                cat_sep[k].extend([math.nan] * len(mates))
        src_out.extend(["+".join(map(str, labels))] * len(ordered))

    if capped:
        logger.warning(
            "%s: %d sources have more counterpart combinations than "
            "--max-combinations-per-source=%d; only their closest ones are kept.",
            block_label,
            capped,
            max_combinations_per_source,
        )
    return (
        {k: np.asarray(ids, dtype=np.int64) for k, ids in cat_sel.items()},
        {k: np.asarray(seps, dtype=float) for k, seps in cat_sep.items()},
        src_out,
        np.asarray(centre_out, dtype=np.int64),
    )


def _null_cat_frame(cat: CataloguePlan, m: int) -> pl.DataFrame:
    """Frame of ``m`` all-null rows with this catalogue's final columns."""
    return pl.DataFrame(
        [
            pl.Series(col, [None] * m, dtype=cat.dtypes.get(col), strict=False)
            for col in cat.final_cols
        ]
    )


def _assemble_block(
    plan: UnionPlan,
    centre: int,
    centre_frame: pl.DataFrame,
    centre_position: tuple[np.ndarray, np.ndarray],
    cat_frames: dict[int, pl.DataFrame],
    cat_sel: dict[int, np.ndarray],
    cat_sep: dict[int, np.ndarray],
    srcs: list[str],
    centre_ids: np.ndarray,
) -> pl.DataFrame:
    """Horizontal slice of the output rows for one combination batch.

    Every catalogue contributes one column block: its rows selected by the
    per-row ids (``-1`` → all-null), or all-null when the catalogue is not
    part of the row set, and its separations likewise.  ``_union_ra``/``_union_dec`` hold the position the
    centre row, the lowest-indexed member, was matched at.
    """
    m = len(centre_ids)
    tables: list[pl.DataFrame] = []
    for k in range(len(plan.catalogues)):
        if k == centre:
            tables.append(_gather_rows(centre_frame, centre_ids))
        else:
            idx = cat_sel.get(k, np.full(m, -1, dtype=np.int64))
            frame = cat_frames.get(k)
            if frame is None or frame.height == 0:
                frame = _null_cat_frame(plan.catalogues[k], m)
            tables.append(_gather_rows(frame, idx))
    for k, name in enumerate(_sep_columns(len(plan.catalogues)), start=1):
        seps = cat_sep.get(k, np.full(m, np.nan))
        tables.append(pl.Series(name, seps, dtype=pl.Float64).fill_nan(None).to_frame())
    tables.append(pl.Series("_src_cats", srcs, dtype=pl.String).to_frame())
    for name, values in zip(("_union_ra", "_union_dec"), centre_position, strict=True):
        tables.append(pl.Series(name, values[centre_ids], dtype=pl.Float64).to_frame())
    return tables[0].hstack([column for frame in tables[1:] for column in frame.get_columns()])


def _empty_union(plan: UnionPlan) -> pl.DataFrame:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        col: dtype for cat in plan.catalogues for col, dtype in cat.dtypes.items()
    }
    schema.update(dict.fromkeys(_sep_columns(len(plan.catalogues)), pl.Float64))
    schema.update(_src_cats=pl.String, _union_ra=pl.Float64, _union_dec=pl.Float64)
    schema[HEALPIX29] = pl.Int64
    return pl.DataFrame(schema=schema)


def _read_pool(
    plan: UnionPlan, cat: CataloguePlan, idxs: Sequence[int], columns: Sequence[str] | None = None
) -> tuple[pl.DataFrame, tuple[np.ndarray, np.ndarray], Any]:
    """Rows of the given partitions as catalogued, where they are matched, and their errors.

    ``columns`` limits the read to those of :func:`_alignment_columns`.
    """
    frame = _align(_read_cat(cat, idxs, columns), cat, plan)
    errors = _extract_matcher_err(frame, cat, plan.match_method)
    position = _matched_position(frame, cat)
    return alignment.drop_epoch_columns(frame), position, errors


def _run_chunk(plan: UnionPlan, chunk: ChunkPlan) -> dict[str, Any]:
    """Execute one chunk: rows radiating from its centre partition."""
    centre = plan.catalogues[chunk.center]
    centre_frame, (centre_ra, centre_dec), centre_err = _read_pool(plan, centre, [chunk.center_idx])
    n = centre_frame.height

    partner_globals = sorted(chunk.cand_idx)
    cat_frames: dict[int, pl.DataFrame] = {}
    pools: list[tuple[np.ndarray, np.ndarray]] = []
    pool_errs: list[Any] = []
    labels: list[int] = []
    for k in partner_globals:
        cat = plan.catalogues[k]
        frame, position, errors = _read_pool(plan, cat, chunk.cand_idx[k])
        cat_frames[k] = frame
        pools.append(position)
        pool_errs.append(errors)
        labels.append(k + 1)

    radius = _pair_radius_arcsec(plan, centre_err, pool_errs)
    pool_leads = _lower_position_rows(plan, chunk.center, partner_globals, pools, pool_errs)
    searches = [_sky_search(ra, dec) for ra, dec in pools]
    drop_singles = (chunk.center, chunk.center_idx) in plan.rest_keys
    # A dense field can expand a block's OUTPUT far past its inputs (every
    # centre row times thousands of mates).  The rows a block will emit are
    # counted before they are built; a block over the budget the task's
    # memory estimate allows is split in two, down to one centre row (whose
    # max_combinations_per_source sets always fit), so the task stays within its reservation.
    block_budget = _block_rows(n, plan.max_combinations_per_source)
    ambiguous = 0

    def match_block(b0: int, b1: int) -> pl.DataFrame | None:
        nonlocal ambiguous
        block_centre_err: Any = None
        if centre_err is not None:
            if plan.match_method == "scaled-positional-errors":
                block_centre_err = centre_err[b0:b1]
            elif plan.match_method == "error-ellipse":
                block_centre_err = (
                    centre_err[0][b0:b1],
                    centre_err[1][b0:b1],
                    centre_err[2][b0:b1],
                )
        cat_sel, cat_sep, srcs, centre_ids = _block_combos(
            centre_ra[b0:b1],
            centre_dec[b0:b1],
            np.arange(b0, b1, dtype=np.int64),
            pools,
            radius,
            plan.max_combinations_per_source,
            centre_label=chunk.center + 1,
            cat_labels=labels,
            centre_cat=chunk.center,
            drop_singles=drop_singles,
            match_method=plan.match_method,
            max_normalized_offset=plan.max_normalized_offset,
            centre_err=block_centre_err,
            pool_errs=pool_errs,
            max_block_rows=block_budget,
            block_label=f"chunk {chunk.key} rows {b0}-{b1}",
            pool_leads=pool_leads,
            require_source_coverage=True,
            searches=searches,
        )
        if not len(centre_ids):
            return None
        # A centre row in more than one row set has several candidate mates.
        ambiguous += int((np.unique(centre_ids, return_counts=True)[1] > 1).sum())
        return _assemble_block(
            plan,
            chunk.center,
            centre_frame,
            (centre_ra, centre_dec),
            cat_frames,
            {k: cat_sel[kk] for kk, k in enumerate(partner_globals)},
            {k: cat_sep[kk] for kk, k in enumerate(partner_globals)},
            srcs,
            centre_ids,
        )

    def match_blocks() -> Iterable[pl.DataFrame]:
        # Ranges are taken in order, so the output keeps the centre row order.
        ranges = [(b0, min(b0 + _HUB_BLOCK, n)) for b0 in range(0, n, _HUB_BLOCK)][::-1]
        while ranges:
            b0, b1 = ranges.pop()
            try:
                out = match_block(b0, b1)
            except BlockOverflow:
                if b1 - b0 == 1:
                    raise
                mid = (b0 + b1) // 2
                ranges += [(mid, b1), (b0, mid)]
                continue
            if out is not None:
                yield out

    import pyarrow.parquet as pq  # noqa: PLC0415

    dest = Path(plan.out_dir) / "chunks" / f"{chunk.key}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".chunk-") as scratch:
        staged = Path(scratch) / dest.name
        blocks = iter(match_blocks())
        first = next(blocks, None)
        if first is None:
            _empty_union(plan).write_parquet(staged)
        else:
            first_table = first.to_arrow()
            with pq.ParquetWriter(staged, first_table.schema, compression="zstd") as writer:
                writer.write_table(first_table)
                rows = first_table.num_rows
                del first_table, first
                for block in blocks:
                    writer.write_table(block.to_arrow())
                    rows += block.height
        durable_replace(staged, dest)
    stats = {
        "centre_rows": n,
        "pool_rows": {str(k + 1): int(len(pools[kk][0])) for kk, k in enumerate(partner_globals)},
        "ambiguous_centre_rows": ambiguous,
    }
    return {"key": chunk.key, "rows": rows, "stats": stats}


def _atomic_write_parquet(
    table: pl.DataFrame | pl.LazyFrame,
    dest: Path,
    *,
    metadata: dict[str, str] | None = None,
    units: Mapping[str, str] | None = None,
) -> None:
    """Write ``table`` to ``dest`` via a temp file, fsync and rename.

    ``metadata`` lands in the Parquet footer's key-value metadata, and
    ``units`` are kept with the columns (:func:`~xmatcher.io_utils.kept_units`).
    """
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    schema = schema_with_units(table.collect_schema(), units or {})
    try:
        if isinstance(table, pl.LazyFrame):
            table.sink_parquet(tmp, metadata=metadata, arrow_schema=schema)
        else:
            table.write_parquet(tmp, metadata=metadata, arrow_schema=schema)
        durable_replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _run_rest(plan: UnionPlan, rest: RestPlan) -> dict[str, Any]:
    """Rows of a catalogue partition no earlier cone covers: single-``k`` rows.

    :func:`_assemble` places the rows in output tiles.  Lower-indexed mates are impossible (the coverage proof), but a
    rest row CAN pair with a *higher*-indexed catalogue — those ``{j, k}``
    sets are emitted by the centre chunk of this partition, so rows with a
    mate are dropped here.
    """
    cat = plan.catalogues[rest.cat]
    frame, (ra_full, dec_full), centre_err = _read_pool(plan, cat, [rest.part_idx])
    m = frame.height
    dest_root = Path(plan.out_dir) / "chunks"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"{rest.key}.parquet"
    stats: dict[str, Any] = {"centre_rows": m, "pool_rows": {}}
    if not m:
        _atomic_write_parquet(_empty_union(plan), dest)
        return {"key": rest.key, "rows": 0, "stats": stats}

    partner_globals = sorted(rest.cand_idx)
    pools: list[tuple[np.ndarray, np.ndarray]] = []
    pool_errs: list[Any] = []
    for k in partner_globals:
        other = plan.catalogues[k]
        # Only positions (and their errors) of a partner are needed here.
        _, position, errors = _read_pool(plan, other, rest.cand_idx[k], _alignment_columns(other))
        pools.append(position)
        pool_errs.append(errors)

    stats["pool_rows"] = {
        str(k + 1): int(len(pools[kk][0])) for kk, k in enumerate(partner_globals)
    }
    radius = _pair_radius_arcsec(plan, centre_err, pool_errs)
    keep = np.ones(m, dtype=bool)
    for k, pool, p_err in zip(partner_globals, pools, pool_errs, strict=True):
        search = _sky_search(*pool)
        lower_pool = k < rest.cat
        for b0 in range(0, m, _HUB_BLOCK):
            active = np.flatnonzero(keep[b0 : b0 + _HUB_BLOCK]) + b0
            li, _, _ = _kept_pairs(
                plan.match_method,
                plan.max_normalized_offset,
                ra_full[active],
                dec_full[active],
                _err_take(centre_err, plan.match_method, active),
                pool,
                p_err,
                _pairs_within(
                    search, ra_full[active], dec_full[active], radius, lower_pool=lower_pool
                ),
                lower_pool=lower_pool,
            )
            keep[active[li]] = False
        if not keep.any():
            break

    kept_ids = np.flatnonzero(keep)
    if not len(kept_ids):
        _atomic_write_parquet(_empty_union(plan), dest)
        return {"key": rest.key, "rows": 0, "stats": stats}
    sub = _gather_rows(frame, kept_ids)
    table = _assemble_block(
        plan,
        rest.cat,
        sub,
        (ra_full[kept_ids], dec_full[kept_ids]),
        {},
        {},
        {},
        [str(rest.cat + 1)] * sub.height,
        np.arange(sub.height, dtype=np.int64),
    )
    _atomic_write_parquet(table, dest)
    return {"key": rest.key, "rows": table.height, "stats": stats}


def _tile_router(tiles: Sequence[tuple[int, int]]) -> Callable[[np.ndarray], np.ndarray]:
    """Map order-29 NESTED indices to positions in ``tiles`` (``(order, pixel)``).

    The tiles do not overlap; ``-1`` marks an index none of them contains.
    One sorted pixel table per order is built once, so routing does not test
    every tile against every row.
    """
    tables = []
    for order in sorted({order for order, _ in tiles}, reverse=True):
        members = [(pix, i) for i, (o, pix) in enumerate(tiles) if o == order]
        pix, idx = np.asarray(sorted(members), dtype=np.int64).T
        tables.append((2 * (29 - order), pix, idx))

    def route(index: np.ndarray) -> np.ndarray:
        found = np.full(len(index), -1, dtype=np.int64)
        for shift, pix, idx in tables:
            cell = index >> shift
            pos = np.minimum(np.searchsorted(pix, cell), len(pix) - 1)
            hit = pix[pos] == cell
            found[hit] = idx[pos[hit]]
        return found

    return route


def _outside_tiles(
    hub: Sequence[tuple[int, int]],
    order: int,
    pixels: np.ndarray,
    counts: np.ndarray,
) -> list[tuple[int, int]]:
    """Tiles for the rows outside every ``hub`` tile: ``(order, pixel)`` pairs.

    ``pixels`` are the occupied pixels of ``order`` (at least the deepest hub
    order) and ``counts`` their rows.  Each tile is the largest cell that
    overlaps no hub tile and holds at most ``_OUTSIDE_TILE_ROWS``; a pixel of
    ``order`` is never split.
    """
    tiles: list[tuple[int, int]] = []
    for level in range(order + 1):
        cells, inverse = np.unique(pixels >> (2 * (order - level)), return_inverse=True)
        rows = np.bincount(inverse, weights=counts, minlength=len(cells))
        occupied = [pix >> (2 * (o - level)) for o, pix in hub if o >= level]
        whole = (rows <= _OUTSIDE_TILE_ROWS) | (level == order)
        whole &= ~np.isin(cells, np.asarray(occupied, dtype=np.int64))
        tiles.extend((level, int(cell)) for cell in cells[whole])
        rest = ~whole[inverse]
        pixels, counts = pixels[rest], counts[rest]
    return tiles


# --------------------------------------------------------------------------- #
# Ray factories (lazy import; repo pattern)
# --------------------------------------------------------------------------- #
def _timed(run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one task body and add its wall time and peak memory to ``stats``."""
    started = time.perf_counter()
    result = run()
    stats = result.setdefault("stats", {})
    stats["seconds"] = round(time.perf_counter() - started, 3)
    stats["peak_rss_gib"] = ray_cluster.peak_rss_gib()
    return result


def _chunk_task_factory() -> Any:
    import ray  # noqa: PLC0415

    # One task per worker process: a chunk holds its pools and output blocks,
    # a fresh process returns that memory, and ``ru_maxrss`` is the task's own.
    @ray.remote(num_cpus=1.0, max_calls=1)
    def chunk_task(
        plan: UnionPlan, chunk: ChunkPlan, expected: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        ray_cluster.start_task(expected)
        return _timed(lambda: _run_chunk(plan, chunk))

    return chunk_task


def _rest_task_factory() -> Any:
    import ray  # noqa: PLC0415

    @ray.remote(num_cpus=1.0, max_calls=1)
    def rest_task(
        plan: UnionPlan, rest: RestPlan, expected: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        ray_cluster.start_task(expected)
        return _timed(lambda: _run_rest(plan, rest))

    return rest_task


def _motion_task_factory() -> Any:
    import ray  # noqa: PLC0415

    # Small tasks (a few columns of one partition): workers are reused.
    @ray.remote(num_cpus=1.0)
    def motion_task(
        plan: UnionPlan, ci: int, pi: int, expected: dict[str, Any] | None = None
    ) -> float:
        ray_cluster.start_task(expected)
        return _partition_motion_deg(plan, ci, pi)

    return motion_task


def _ray_motion_bounds(ray: Any, session: ray_cluster.RaySession) -> MotionBounds:
    """Motion bounds measured as Ray tasks, one per partition, across the cluster."""

    def bounds(plan: UnionPlan, items: Sequence[tuple[int, int]]) -> list[float]:
        if not items:
            return []
        task = _motion_task_factory()
        plan_ref = ray_cluster.put(
            ray, plan, session=session, engine="ray-union", what="motion-bound plan"
        )
        found: dict[int, float] = {}
        ray_cluster.run_bounded(
            ray,
            list(enumerate(items)),
            lambda item: task.remote(plan_ref, item[1][0], item[1][1], session.expected),
            lambda item, motion: found.__setitem__(item[0], float(motion)),
            settings=session.settings,
            label="ray-union motion bounds",
            request_of=lambda _item: {"CPU": 1.0},
        )
        return [found[i] for i in range(len(items))]

    return bounds


# --------------------------------------------------------------------------- #
# output assembly
# --------------------------------------------------------------------------- #
def _read_hats_properties(storage: Storage, rel: str) -> dict[str, str]:
    """Parse the ``key=value`` lines of ``<rel>/hats.properties`` (or legacy ``properties``).

    Storage-agnostic (mirror inputs are local dirs or ``vos:`` roots — HTTP
    sources are materialised into the cache before the plan builds).  Any
    read failure returns ``{}``: the HATS spec defaults apply.
    """
    props: dict[str, str] = {}
    for name in ("hats.properties", "properties"):  # HATS v1.0 before legacy v0
        full = f"{rel}/{name}" if rel else name
        try:
            if isinstance(storage, LocalStorage):
                p = Path(storage.root) / full
                if not p.is_file():
                    continue
                text = p.read_text()
            else:
                tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-hatsprops-"))
                try:
                    local = tmpdir / "properties"
                    storage.stage_in(full, local)
                    if not local.exists():
                        continue
                    text = local.read_text()
                finally:
                    shutil.rmtree(tmpdir, ignore_errors=True)
            for line in text.splitlines():
                if "=" in line:
                    k, _, v = line.partition("=")
                    props[k.strip()] = v.strip()
            if props:
                break
        except OSError:
            continue
    return props


def _catalogue_epoch(cat: CataloguePlan) -> float | None:
    """The epoch of a catalogue's positions: declared, else in its properties."""
    if cat.epoch is not None:
        return cat.epoch
    try:
        return properties_epoch(_read_hats_properties(open_storage(cat.root), cat.rel))
    except (OSError, ValueError):  # ValueError: not a Julian year
        return None


def _union_props(plan: UnionPlan, out: Path) -> dict[str, str]:
    """The union tree's properties: its own name and columns, the hub's description.

    The hub's properties are read from any storage (``vos:`` included). The
    coordinate epoch is the one of ``_union_ra``/``_union_dec``: the target
    epoch, else the catalogues' when they all share one.
    """
    hub = plan.catalogues[0]
    try:
        hub_props = _read_hats_properties(open_storage(hub.root), hub.rel)
    except OSError:
        hub_props = {}
    epoch = plan.target_epoch
    if epoch is None:
        epochs = {_catalogue_epoch(cat) for cat in plan.catalogues}
        epoch = epochs.pop() if len(epochs) == 1 else None
    return hats_properties(
        name=out.name,
        ra_column="_union_ra",
        dec_column="_union_dec",
        epoch=epoch,
        healpix_column=HEALPIX29,
        inherited=hub_props,
    )


def _parquet_row_count(path: Path) -> int:
    """Row count from the parquet footer (no data pages read).

    ``pl.read_parquet(dest).height`` re-read and decoded every output
    partition just to size the catalog; for a full-sky union that is a second
    pass over the whole dataset.
    """
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001 - fall back to a real read
        return pl.read_parquet(path, glob=False).height


def _atomic_write_text(text: str, dest: Path) -> None:
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        durable_replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _union_index(frame: pl.DataFrame) -> np.ndarray:
    """Order-29 NESTED index of each row's ``_union_ra``/``_union_dec``."""
    return healpix29(
        frame["_union_ra"].cast(pl.Float64).to_numpy(),
        frame["_union_dec"].cast(pl.Float64).to_numpy(),
        label="union output",
    )


def _assemble(plan: UnionPlan) -> dict[str, Any]:
    """Turn the per-chunk parquets into a HATS catalogue at ``plan.out_dir``.

    The output keeps the tiles of the first catalogue that has any; rows
    outside them get tiles of their own, sized by row count
    (:func:`_outside_tiles`), which takes one read of the positions.  Every
    chunk file is then split by tile into staged pieces, and each tile is
    written once from its pieces, cast to the shared partition schema.

    The chunk parquets are kept: they are the resume points.
    """
    out = Path(plan.out_dir)
    keys = [chunk.key for chunk in plan.chunks] + [rest.key for rest in plan.rest]
    files = [out / "chunks" / f"{key}.parquet" for key in keys]
    if missing := next((path for path in files if not path.is_file()), None):
        raise CrossMatchError(f"Missing completed union chunk: {missing}")
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    staging = out / "chunks" / ".assemble"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    pieces: dict[tuple[int, int], list[Path]] = {}

    def stage(order: int, pix: int, frame: pl.DataFrame) -> None:
        paths = pieces.setdefault((order, pix), [])
        path = staging / f"{order}-{pix}-{len(paths):06d}.parquet"
        frame.write_parquet(path)
        paths.append(path)

    # Keep catalogue labels stable when the first input has no footprint.
    hub_parts = next(
        (cat.partitions for cat in plan.catalogues if cat.partitions), [PartitionPlan(0, 0, "")]
    )
    tiles = [(part.order, part.pix) for part in hub_parts]
    in_hub = _tile_router(tiles)
    by_sources: Counter[str] = Counter()
    # Every row is placed by the position it was matched at, not by the tile
    # its chunk read: moved and secondary-only rows can lie in any cell.
    count_order = max(_OUTSIDE_COUNT_ORDER, *(order for order, _ in tiles))
    outside, outside_rows = np.zeros((2, 0), dtype=np.int64)
    for src in files:
        placed = pl.read_parquet(src, columns=["_src_cats", "_union_ra", "_union_dec"], glob=False)
        for label, count in placed["_src_cats"].value_counts().iter_rows():
            by_sources[str(label)] += int(count)
        index = _union_index(placed)
        pixels, rows = np.unique(
            index[in_hub(index) < 0] >> (2 * (29 - count_order)), return_counts=True
        )
        outside, inverse = np.unique(np.concatenate([outside, pixels]), return_inverse=True)
        outside_rows = np.bincount(
            inverse, weights=np.concatenate([outside_rows, rows]), minlength=len(outside)
        ).astype(np.int64)
    tiles += _outside_tiles(tiles, count_order, outside, outside_rows)
    route = _tile_router(tiles)
    for src in files:
        for frame in pl.scan_parquet(src, glob=False).collect_batches(
            chunk_size=_HUB_BLOCK, engine="streaming"
        ):
            index = _union_index(frame)
            tile = route(index)
            by_tile = np.argsort(tile, kind="stable")
            frame = frame.with_columns(pl.Series(HEALPIX29, index))[by_tile]
            found, starts, sizes = np.unique(tile[by_tile], return_index=True, return_counts=True)
            for i, start, size in zip(found, starts, sizes, strict=True):
                stage(*tiles[int(i)], frame.slice(int(start), int(size)))

    if not pieces:
        # A zero-row catalogue still carries a readable schema and HATS metadata.
        stage(hub_parts[0].order, hub_parts[0].pix, _empty_union(plan))

    schemas = {path: parquet_schema(path) for paths in pieces.values() for path in paths}
    target = _partition_schema(schemas.values(), plan)
    info: list[tuple[int, int, int]] = []
    for (order, pix), paths in sorted(pieces.items()):
        dest = dataset / partition_rel(order, pix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if len(paths) == 1 and list(schemas[paths[0]].items()) == list(target.items()):
            durable_replace(paths[0], dest)
            rows = _parquet_row_count(dest)
        else:
            frames = [
                pl.scan_parquet(path, glob=False).select(
                    pl.col(c).cast(dtype) if c in schemas[path] else pl.lit(None, dtype).alias(c)
                    for c, dtype in target.items()
                )
                for path in paths
            ]
            _atomic_write_parquet(pl.concat(frames), dest)
            rows = _parquet_row_count(dest)
        info.append((order, pix, rows))
    shutil.rmtree(staging)
    # the union's row count (set by the writer), never the hub's inherited one
    stats = write_hats_metadata(out, info, _union_props(plan, out))
    # Repartitioning moves rows between files; it must neither drop nor
    # duplicate one.
    chunk_rows = sum(_parquet_row_count(path) for path in files)
    if stats["rows"] != chunk_rows:
        raise CrossMatchError(
            f"ray-union assembly wrote {stats['rows']} rows from chunks holding {chunk_rows}"
        )
    return {
        "chunks": len(info),
        "rows": stats["rows"],
        "rows_by_sources": dict(sorted(by_sources.items())),
    }


def _union_qa(
    plan: UnionPlan, assembled: dict[str, Any], task_stats: dict[str, Any]
) -> dict[str, Any]:
    """End-of-run summary of a union, kept under ``qa`` in ``resume.state``.

    ``rows_by_sources`` counts output rows by catalogue membership
    (``_src_cats``, e.g. ``"1+2"``) and ``matched_rows`` those with more than
    one catalogue; ``ambiguous_centre_rows`` counts centre rows that lead
    more than one row set (several candidate mates in one catalogue).
    Every coordinate was checked finite when it was read and moved, and the
    assembly checked that it wrote every chunk row exactly once.
    """
    by_sources = assembled.get("rows_by_sources", {})
    keys = {c.key for c in plan.chunks}
    return {
        "rows_by_sources": by_sources,
        "matched_rows": sum(n for label, n in by_sources.items() if "+" in label),
        "ambiguous_centre_rows": sum(
            int((task_stats.get(key) or {}).get("ambiguous_centre_rows", 0)) for key in keys
        ),
    }


def _partition_schema(schemas: Iterable[pl.Schema], plan: UnionPlan) -> pl.Schema:
    """The one schema every output partition gets, as a HATS catalogue requires.

    Pieces written by a chunk that saw no row of a catalogue can hold
    Null-typed columns.  Each column takes its planned dtype, or the first
    concrete dtype found on disk when the plan could not read the input
    schema; planned columns come first, in plan order.
    """
    planned = _empty_union(plan).schema
    target: dict[str, pl.DataType] = {}
    for schema in schemas:
        for column, dtype in schema.items():
            planned_dtype = planned.get(column)
            if planned_dtype is not None and planned_dtype != pl.Null:
                target[column] = planned_dtype
            elif target.get(column, pl.Null) == pl.Null:
                target[column] = dtype
    order = [c for c in planned if c in target] + [c for c in target if c not in planned]
    return pl.Schema({c: target[c] for c in order})


# --------------------------------------------------------------------------- #
# public driver
# --------------------------------------------------------------------------- #
def _append_event(out: Path, event: str, **fields: Any) -> None:
    """Append one JSON object to ``<out>/run.jsonl`` (best-effort, never fatal).

    The audit trail for day-scale runs: every driver attempt, mirror progress
    message, chunk completion, and the final ``done`` record land here so a
    watched run leaves a verifiable log even when the console is lost.
    """
    try:
        with open(out / "run.jsonl", "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "event": event,
                        **fields,
                    },
                    default=str,
                )
                + "\n"
            )
    except OSError:
        pass


def _local_partition_fingerprint(
    root: Path, partitions: Sequence[PartitionPlan]
) -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = []
    for part in partitions:
        paths = _pixel_parquet_files(root / part.rel)
        if not paths:
            raise CrossMatchError(f"Missing HATS partition files: {root / part.rel}")
        for path in paths:
            stat = path.stat()
            files.append(
                {
                    "root": str(root),
                    "rel": path.relative_to(root).as_posix(),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
    return files


def _input_fingerprint(catalogues: Sequence[CataloguePlan]) -> list[dict[str, Any]]:
    """Local stat freshness; content digests for roots without reliable mtimes."""
    files = []
    for cat in catalogues:
        storage = open_storage(cat.root)
        if isinstance(storage, LocalStorage):
            files.extend(_local_partition_fingerprint(storage.root, cat.partitions))
            continue
        for part in cat.partitions:
            # Remote stores lack a revision/mtime contract. Read each file
            # once for freshness instead of silently reusing stale chunks.
            with tempfile.TemporaryDirectory(prefix="xmatcher-fingerprint-") as directory:
                local = Path(directory) / "partition.parquet"
                storage.stage_in(part.rel, local)
                with local.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"root": cat.root, "rel": part.rel, "sha256": digest})
    return files


def _local_input_roots(sources: Sequence[CatalogueSource], cache_root: str | None) -> list[Path]:
    """The input catalogue directories every worker must see (local roots only).

    Known from the sources alone, so the preflight runs before the plan.
    """
    roots = []
    for src in sources:
        root, rel = _catalogue_root(src, cache_root)
        storage = open_storage(root)
        if isinstance(storage, LocalStorage):
            roots.append(Path(storage.root) / rel)
    return roots


def _finished_parquet(path: Path) -> bool:
    """True when ``path`` is a complete Parquet file (resume point).

    Existence alone is not enough: a file published before writes were
    flushed can be truncated after a node crash.  An unreadable footer means
    the task runs again and atomically replaces the file; nothing is deleted
    here, so a transient read error costs a recomputation, not data.
    """
    if not path.is_file():
        return False
    try:
        import pyarrow.parquet as pq  # noqa: PLC0415

        pq.read_metadata(path)
    except Exception as exc:  # noqa: BLE001 - any unreadable footer means redo
        logger.warning("recomputing unreadable resume file %s: %s", path, exc)
        return False
    return True


@contextlib.contextmanager
def _output_lock(out: Path, engine: str) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``out`` for a whole run.

    Two runs into one output directory would sweep each other's staged files
    and interleave resume state.  The kernel releases the lock if the
    process dies, so a crashed run never blocks the next one.
    """
    import fcntl  # noqa: PLC0415 - POSIX only, like the supported platforms

    path = out / ".xmatcher-run.lock"
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CrossMatchError(
                f"Another {engine} run is writing {out} (lock {path}); wait for it "
                "to finish or choose another output directory."
            ) from None
        yield


def _sweep_temporaries(out: Path) -> None:
    """Remove temporaries a killed run left inside ``out``.

    Writers stage ``.<name>.<pid>.tmp`` files and ``.chunk-*`` directories
    beside their targets; SIGKILL skips their cleanup.  Callers hold
    :func:`_output_lock` and call this before any task starts, so whatever
    is left belongs to a dead run.
    """
    if not out.is_dir():
        return
    for path in list(out.rglob(".*")):
        if path.is_dir() and path.name.startswith(".chunk-"):
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file() and path.name.endswith(".tmp"):
            path.unlink(missing_ok=True)


def ray_union_match(
    sources: Sequence[CatalogueSource],
    *,
    sep_arcsec: float,
    output_file: str,
    task_rows: int | None = None,
    chunk_memory_gib: float | None = None,
    max_combinations_per_source: int | None = None,
    cache_root: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
    match_method: str = "angular-separation",
    max_normalized_offset: float = 1.0,
    target_epoch: float | None = None,
    pm_prior: bool = False,
    pm_prior_magnitude_column: str | None = None,
    require_motion: bool = False,
    task_memory_scale: float | None = None,
) -> None:
    """Distributed N-way full-outer join over mirrored HATS catalogues.

    Each task reserves ``task_memory_scale`` x its estimated peak memory (0
    reserves none).  Writes the joined HATS catalogue at ``output_file`` (a directory).  The
    per-chunk parquets under ``<out>/chunks/`` are the resume points: reruns
    skip chunks whose file already exists.  The plan's parameters and inputs
    are recorded in ``resume.state``; rerunning with different parameters
    into the same directory wipes the stale chunks first.

    The driver joins the Ray cluster and checks its workers before it plans,
    so a cluster it cannot use is reported before the planning reads any
    partition.  Each task's wall time, peak memory and pool sizes are kept
    under ``task_stats`` in ``resume.state``.
    """
    matchers._validate_coordinate_frames(list(sources), target_epoch=target_epoch)
    memory_scale = _memory_scale(task_memory_scale)
    out = Path(str(output_file)).absolute()  # workers run in another directory
    for source in sources:
        root, rel = _catalogue_root(source, cache_root)
        if not root.startswith("vos:"):
            input_path = (Path(root) / rel).resolve()
            output_path = out.resolve()
            if output_path.is_relative_to(input_path) or input_path.is_relative_to(output_path):
                raise CrossMatchError("ray-union output must not overlap an input catalogue")
    out.mkdir(parents=True, exist_ok=True)
    with _output_lock(out, "ray-union"):
        ray = ray_cluster.import_ray("ray-union")
        session = ray_cluster.connect(ray, engine="ray-union")
        try:
            ray_cluster.preflight(
                ray,
                session,
                engine="ray-union",
                out_dir=out,
                paths=_local_input_roots(sources, cache_root),
            )
            _run_union(
                ray,
                session,
                sources,
                out,
                sep_arcsec=float(sep_arcsec),
                task_rows=DEFAULT_TASK_ROWS if task_rows is None else task_rows,
                chunk_memory_gib=(
                    DEFAULT_CHUNK_MEMORY_GB if chunk_memory_gib is None else chunk_memory_gib
                ),
                max_combinations_per_source=DEFAULT_MAX_TUPLES
                if max_combinations_per_source is None
                else max_combinations_per_source,
                cache_root=cache_root,
                progress_cb=progress_cb,
                match_method=match_method,
                max_normalized_offset=float(max_normalized_offset),
                target_epoch=target_epoch,
                pm_prior=pm_prior,
                pm_prior_magnitude_column=pm_prior_magnitude_column,
                require_motion=require_motion,
                memory_scale=memory_scale,
            )
        finally:
            if session.owns:
                ray.shutdown()


def _run_union(
    ray: Any,
    session: ray_cluster.RaySession,
    sources: Sequence[CatalogueSource],
    out: Path,
    *,
    sep_arcsec: float,
    task_rows: int,
    chunk_memory_gib: float,
    max_combinations_per_source: int,
    cache_root: str | None,
    progress_cb: Callable[[str], None] | None,
    match_method: str,
    max_normalized_offset: float,
    target_epoch: float | None,
    pm_prior: bool,
    pm_prior_magnitude_column: str | None,
    require_motion: bool,
    memory_scale: float,
) -> None:
    """Plan, run and assemble a union on a joined, checked Ray cluster."""
    global _LAST_PLAN  # noqa: PLW0603 - inspectable by tests / doctor
    plan = build_union_plan(
        list(sources),
        sep_arcsec=sep_arcsec,
        task_rows=task_rows,
        chunk_memory_gib=chunk_memory_gib,
        max_combinations_per_source=max_combinations_per_source,
        out_dir=str(out),
        cache_root=cache_root,
        match_method=match_method,
        max_normalized_offset=max_normalized_offset,
        target_epoch=target_epoch,
        pm_prior=pm_prior,
        pm_prior_magnitude_column=pm_prior_magnitude_column,
        require_motion=require_motion,
        motion_bounds=_ray_motion_bounds(ray, session),
    )
    _LAST_PLAN = plan
    fingerprint: dict[str, Any] = {
        # Only what changes the output: --task-rows and --chunk-memory-gib are
        # sizing guards, and the planner asks the user to raise them, which
        # must not discard finished chunks.
        "sep_arcsec": sep_arcsec,
        "max_combinations_per_source": max_combinations_per_source,
        "plan_version": 8,
        "require_motion": require_motion,
        "inputs": [
            {
                **asdict(cat),
                "partitions": [[p.order, p.pix, p.rel] for p in cat.partitions],
                "dtypes": {col: str(dtype) for col, dtype in cat.dtypes.items()},
            }
            for cat in plan.catalogues
        ],
        # Local freshness uses stat, not a full O(bytes) digest;
        # nonlocal files require content hashes because their mtimes are unknown.
        "input_files": _input_fingerprint(plan.catalogues),
    }
    if match_method != "angular-separation":
        fingerprint["match_method"] = match_method
        fingerprint["max_normalized_offset"] = max_normalized_offset
    if target_epoch is not None:
        fingerprint["target_epoch"] = float(target_epoch)
    if pm_prior:
        fingerprint["pm_prior"] = True
        if pm_prior_magnitude_column is not None:
            fingerprint["pm_prior_magnitude_column"] = pm_prior_magnitude_column

    state_path = out / _STATE_NAME
    prior_fp = None
    task_stats: dict[str, Any] = {}
    if state_path.exists():
        try:
            prior_state = json.loads(state_path.read_text())
            prior_fp = prior_state.get("fingerprint")
            if prior_fp == fingerprint:
                task_stats = dict(prior_state.get("task_stats") or {})
                ray_cluster.warn_on_writer_change(prior_state.get("writer"), "ray-union", out)
        except (OSError, ValueError, AttributeError, TypeError):
            prior_fp = None
    if prior_fp is None and any((out / sub).exists() for sub in ("chunks", "dataset")):
        raise CrossMatchError(
            "Cannot resume existing output without a valid fingerprint; use a new output directory."
        )
    if prior_fp is not None and prior_fp != fingerprint:
        # different parameters/inputs into the same out dir: stale chunks and
        # an assembled dataset from the old run must not leak into this one.
        for sub in ("chunks", "dataset"):
            if (out / sub).exists():
                shutil.rmtree(out / sub)
        for name in TREE_METADATA:
            (out / name).unlink(missing_ok=True)

    if progress_cb:
        progress_cb(
            f"plan: {len(plan.chunks)} chunks, {len(plan.rest)} rest runs, "
            f"radius={sep_arcsec} arcsec"
        )
    writer = ray_cluster.writer_record()
    started_stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def write_state(status: str, **extra: Any) -> None:
        _atomic_write_text(
            json.dumps(
                {
                    "status": status,
                    **extra,
                    "fingerprint": fingerprint,
                    "writer": writer,
                    "task_stats": task_stats,
                },
                indent=2,
            ),
            state_path,
        )

    write_state("running")
    _sweep_temporaries(out)
    plan_ref = ray_cluster.put(ray, plan, session=session, engine="ray-union", what="union plan")
    chunk_fn = _chunk_task_factory()
    rest_fn = _rest_task_factory()

    # Each task reserves its own estimate (the worker baseline plus its data),
    # so Ray packs small tasks densely and never more large ones onto a node
    # than its memory holds; a task no worker can hold is reported here.
    def reserved(task: ChunkPlan | RestPlan) -> int:
        return _task_reservation(task.memory_bytes, memory_scale)

    todo: list[tuple[Any, ChunkPlan | RestPlan]] = [
        (chunk_fn, chunk)
        for chunk in plan.chunks
        if not _finished_parquet(out / "chunks" / f"{chunk.key}.parquet")
    ]
    todo += [
        (rest_fn, rest)
        for rest in plan.rest
        if not _finished_parquet(out / "chunks" / f"{rest.key}.parquet")
    ]
    ray_cluster.require_memory_fit(
        ray,
        session.target,
        {task.key: reserved(task) for _, task in todo},
        engine="ray-union",
    )
    total = len(todo)
    if progress_cb:
        progress_cb(f"ray-union: {total} task(s) to run")
    _append_event(out, "start", tasks=total)
    started_at = time.time()
    done = 0
    last_report = 0.0

    def finished(item: tuple[Any, ChunkPlan | RestPlan], result: dict[str, Any]) -> None:
        nonlocal done, last_report
        done += 1
        key = item[1].key
        stats = result.get("stats") or {}
        task_stats[key] = stats
        _append_event(out, "chunk_done", key=key, rows=result.get("rows"), **stats)
        logger.info(
            "ray-union task %s: %d rows, %.1f s, peak RSS %.2f GiB",
            key,
            int(result.get("rows", 0)),
            float(stats.get("seconds", 0.0)),
            float(stats.get("peak_rss_gib", 0.0)),
        )
        now = time.time()
        if now - last_report >= 1.0:
            last_report = now
            rate = done / max(now - started_at, 1e-6)
            eta = int((total - done) / rate) if rate > 0 else None
            eta_s = f", ETA {eta}s" if eta is not None else ""
            if progress_cb:
                progress_cb(
                    f"ray-union: {done}/{total} tasks "
                    f"({100.0 * done / max(total, 1):.0f}%, {rate:.1f}/s{eta_s})"
                )
            write_state("running", done=done, total=total, started_at=started_stamp)

    ray_cluster.run_bounded(
        ray,
        todo,
        # Ray retries a task whose worker dies; a task's error propagates.
        lambda item: (
            item[0]
            .options(memory=reserved(item[1]) or None)
            .remote(plan_ref, item[1], session.expected)
        ),
        finished,
        settings=session.settings,
        label="ray-union",
        request_of=lambda item: {
            "CPU": 1.0,
            "memory": float(reserved(item[1])),
        },
    )
    assembled = _assemble(plan)
    rows = int(assembled.get("rows", 0))  # assembled total, not the task delta
    qa = _union_qa(plan, assembled, task_stats)
    logger.info(
        "ray-union QA: %d rows by catalogue membership %s; %d centre rows in more than one row set",
        rows,
        qa["rows_by_sources"],
        qa["ambiguous_centre_rows"],
    )
    write_state("done", chunks=assembled["chunks"], rows=rows, qa=qa)
    _append_event(out, "done", rows=rows, chunks=assembled["chunks"], qa=qa)
    if progress_cb:
        progress_cb(f"ray-union: {total} tasks, {rows} rows, {assembled['chunks']} partitions")
