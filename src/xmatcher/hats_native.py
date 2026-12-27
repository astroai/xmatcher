"""HATS-native crossmatch via xmatcher matchers.

One task per left HATS pixel.  A task reads its left pixel and the right
rows that can match it: the right HATS pixels, at any order, or the shards
of a local right catalogue, that a cap around the pixel covers.  The cap's
radius is the match radius plus, at a ``target_epoch``, the largest move of
the pixel's rows and of any right row (motion halos, measured in one
streaming pass before the tasks).  Each task moves its rows to the target
epoch and matches them with :func:`~xmatcher.matchers.sky_match`, so a pixel
task and one in-memory match agree row for row.

Every join type and ``matches`` mode is partitioned: ``unique``/``mutual``
reduce the pairs of every pixel on the driver, and the right rows in no
pair (``all-from-2``, ``all-sources``, ``unmatched-2``) are those whose identity no
task returned.  Requests that need whole-catalogue statistics (scoring
matchers, priors, probabilistic scoring, ``extra_distance_columns``,
diagnostics) or per-pair epochs run one global match of the materialised
catalogues, as declared by the ``hats-native`` entry of
:mod:`xmatcher.capabilities`; so do a non-HATS left side and RING-ordered
trees.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import _torchsky, alignment, capabilities, positions
from .alignment import align_to_epoch, drop_epoch_columns, epoch_source
from .exceptions import CrossMatchError, InputError
from .hats_properties import _pixel_parquet_files, reading_partitions
from .io_utils import common_schema, parquet_schema, read_tables
from .matchers import (
    _ONE_TO_ONE_MATCHES,
    MatchSpec,
    _positioned,
    _require_declared_columns,
    match_columns,
    require_error_columns,
    sky_match,
)
from .results import filter_pairs, pair_columns, result_names
from .sources import CatalogueSource, is_remote_hats_uri

logger = logging.getLogger(__name__)

#: Parquet footers read at once (I/O bound: threads, not CPUs).
_FOOTER_THREADS = 16

# Row identities on the pixel path: a pixel's position in its catalogue's
# pixel inventory (-1 for a local right catalogue) and the row's number in
# it.  ``matches="unique"`` and ``"mutual"`` reduce every pixel's admitted
# pairs (with their rank) on the driver, as a counterpart near a pixel
# boundary is a candidate of left rows in several pixels; the outer joins
# find the right rows that no pixel matched.  Inventory positions keep the
# global match's row order, and with it its tie-breaks.
_LPIX, _LROW = "__xm_left_pix", "__xm_left_row"
_RPIX, _RROW = "__xm_right_pix", "__xm_right_row"
_RANK = "__xm_unique_rank"
_UNIQUE_COLUMNS = (_LPIX, _LROW, _RPIX, _RROW, _RANK)
_RIGHT_ROW_JOINS = frozenset({"all-from-2", "all-sources", "unmatched-2"})
# The join each pixel task runs: matched pairs, with the left rows the
# request keeps; the right rows in no pair are added on the driver.
_TASK_JOIN = {
    "matched": "matched",
    "all-from-2": "matched",
    "unmatched-2": "matched",
    "unmatched-1": "unmatched-1",
}
# A local (non-HATS) right catalogue is sharded by HEALPix pixel; each shard
# row keeps its original row number here, so a task restores the original
# row order (and with it every tie-break) of the shards it reads.
_RORDER = "__xm_right_order"
# The shard of a local right catalogue's rows without a position.
_NO_POSITION = -1


def _hats_root(src: CatalogueSource, *, task: str = "match") -> Path:
    """Local root of a HATS source: its directory, or the mirror of a remote tree.

    A local path must be a HATS catalogue (a ``properties`` file). ``task``
    names what needs the tree in error messages; only ``"match"`` can point
    at ``engine='ray-union'``, which mirrors remote trees on demand.
    """
    path = src.access_identifier or (str(src.path) if src.path else None)
    if not path:
        raise CrossMatchError(f"No HATS path for '{src.name}'.")
    on_demand = task == "match"
    if is_remote_hats_uri(path):
        # A completed `xmatcher sync` mirror stands in for the remote tree.
        from .mirror import locate_mirrored  # noqa: PLC0415 - mirror imports this module

        try:
            cache_root, rel = locate_mirrored(src)
        except CrossMatchError as exc:
            alternative = (
                ", or use engine='ray-union', which mirrors on demand" if on_demand else ""
            )
            raise CrossMatchError(
                f"Remote HATS catalogue '{src.name}' ({path}) must be mirrored before a "
                f"local {task}: run `xmatcher sync hats:{path}`{alternative}. ({exc})"
            ) from exc
        if str(cache_root).startswith("vos:"):
            alternative = (
                " (or engine='ray-union', which stages vos: trees)"
                if on_demand
                else "; run `xmatcher sync` with a local XMATCHER_CACHE_ROOT"
            )
            raise CrossMatchError(
                f"The mirror of '{src.name}' is on {cache_root}; a local {task} needs a "
                f"local cache root{alternative}."
            )
        return Path(cache_root) / rel
    root = Path(path).expanduser().absolute()  # Ray workers have another directory
    if not root.exists():
        raise CrossMatchError(f"HATS path does not exist: {root}")
    from .io_utils import is_hats_dir  # noqa: PLC0415

    if not is_hats_dir(root):
        raise CrossMatchError(
            f"'{root}' is not a HATS catalogue: a HATS tree is a directory with a "
            "properties file and dataset/Norder=*/Dir=*/Npix=* partitions."
        )
    from .community import assert_sync_complete  # noqa: PLC0415

    assert_sync_complete(root)
    return root


def _read_properties(root: Path) -> dict[str, str]:
    props: dict[str, str] = {}
    for name in ("hats.properties", "properties"):  # HATS v1.0 before legacy v0
        p = root / name
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
        break
    return props


def _ra_dec_columns(src: CatalogueSource, root: Path) -> tuple[str, str]:
    ra = src.ra_column
    dec = src.dec_column
    if ra and dec:
        return ra, dec
    props = _read_properties(root)
    ra = ra or props.get("hats_col_ra") or "ra"
    dec = dec or props.get("hats_col_dec") or "dec"
    return ra, dec


#: Partition indexes of a HATS tree, in the order readers prefer them.
PARTITION_INDEXES = (
    "dataset/partition_info.parquet",
    "partition_info.parquet",
    "dataset/partition_info.csv",
    "partition_info.csv",
)
_INDEX_COLUMNS = ("Norder", "Npix", "Dir", "Nfiles", "count", "file_size", "file_loc")
_PIXEL_IN_PATH = re.compile(r".*Norder=(\d+).*?Npix=(\d+)")
_LISTED = 5


def read_partition_index(path: Path) -> pl.DataFrame:
    """The rows of one partition index: its known columns (any case) under their HATS names."""
    try:
        raw = pl.read_parquet(path, glob=False) if path.suffix == ".parquet" else pl.read_csv(path)
    except Exception as exc:
        raise InputError(f"Unreadable partition index {path}: {exc}") from exc
    names = {column.lower(): column for column in raw.columns}
    if "norder" not in names or "npix" not in names:
        raise InputError(f"The partition index {path} has no Norder/Npix columns.")
    try:
        return raw.select(
            pl.col(names[column.lower()])
            .cast(pl.String if column == "file_loc" else pl.Int64, strict=True)
            .alias(column)
            for column in _INDEX_COLUMNS
            if column.lower() in names
        )
    except Exception as exc:
        raise InputError(
            f"The partition index {path} holds non-integer partition fields: {exc}"
        ) from exc


def _listed_partitions(root: Path) -> tuple[str, dict[tuple[int, int], int | None]] | None:
    """The partitions a tree says it has, with their file counts where it gives them.

    From its preferred partition index, else the file paths in
    ``dataset/_metadata``, as HATS readers do; ``None`` without either.
    A partition listed with ``count`` 0 needs no file: its file count is 0.
    """
    for rel in PARTITION_INDEXES:
        if (root / rel).is_file():
            index = read_partition_index(root / rel)
            unknown: list[int | None] = [None] * index.height
            files = index["Nfiles"].to_list() if "Nfiles" in index.columns else unknown
            counts = index["count"].to_list() if "count" in index.columns else unknown
            files = [0 if count == 0 else n for count, n in zip(counts, files, strict=True)]
            rows = zip(index["Norder"], index["Npix"], files, strict=True)
            return rel, {(order, pix): n for order, pix, n in rows}
    metadata = root / "dataset" / "_metadata"
    if not metadata.is_file():
        return None
    import pyarrow.parquet as pq  # noqa: PLC0415

    try:
        footer = pq.read_metadata(metadata)
    except Exception as exc:
        raise InputError(f"Unreadable {metadata}: {exc}") from exc
    paths = {
        footer.row_group(i).column(0).file_path
        for i in range(footer.num_row_groups if footer.num_columns else 0)
    }
    cells = Counter(
        (int(found[1]), int(found[2])) for path in paths if (found := _PIXEL_IN_PATH.match(path))
    )
    return ("dataset/_metadata", dict(cells)) if cells else None


def npix_suffixes(props: Mapping[str, str]) -> set[str]:
    """What may follow ``Npix=N`` in the name of a partition's file."""
    return {".parquet", props.get("hats_npix_suffix", "").strip().strip("/\\")} - {""}


def split_npix(name: str) -> tuple[int | None, str]:
    """The pixel number of a ``Npix=`` entry (``None`` without one), and the rest of its name."""
    text = name.removeprefix("Npix=")
    digits = re.match(r"\d*", text)[0]  # type: ignore[index]
    return (int(digits) if digits else None), text[len(digits) :]


def scan_hats_pixels(root: Path) -> tuple[list[tuple[int, int, Path]], list[Path]]:
    """The ``(order, pixel, path)`` partitions on disk, and the ``Npix=`` entries that are none.

    A partition is ``Npix=N`` followed by the tree's ``hats_npix_suffix``, a
    ``Npix=N.parquet`` file or a ``Npix=N/`` directory.
    """
    suffixes = npix_suffixes(_read_properties(root))
    dataset = root / "dataset"
    base = dataset if dataset.exists() else root
    found: list[tuple[int, int, Path]] = []
    strays: list[Path] = []
    for path in sorted(base.glob("Norder=*/Dir=*/Npix=*")):
        order = path.parent.parent.name.removeprefix("Norder=")
        pix, rest = split_npix(path.name)
        named = rest in suffixes or (rest == "" and path.is_dir())
        if order.isdecimal() and pix is not None and named:
            found.append((int(order), pix, path))
        else:
            strays.append(path)
    return found, strays


def list_hats_pixels(root: Path) -> list[tuple[int, int, Path]]:
    """Return ``(order, pixel, path)`` for each Npix partition under root.

    Raises :class:`InputError` for an incomplete tree: one without all the
    partitions (or files of a partition) that its index lists, or, with no
    index to tell, one holding an empty partition or ``Npix=`` entries that
    are not partitions.
    """
    found, strays = scan_hats_pixels(root)
    files = {
        (order, pix): 1 if path.is_file() else len(_pixel_parquet_files(path))
        for order, pix, path in found
    }
    listed = _listed_partitions(root)
    source = "its directory"
    wanted: dict[tuple[int, int], int | None] = dict.fromkeys(files, 1)
    if listed is not None:
        source, wanted = listed
    elif strays:
        raise InputError(
            f"HATS catalogue '{root}' has {len(strays)} Npix= entries that are not "
            f"partitions named Npix=N.parquet or Npix=N/ (first: {strays[0].name}); rename "
            "them, or set hats_npix_suffix in its properties.",
            source=str(root),
        )
    missing = [cell for cell, n in wanted.items() if files.get(cell, 0) < (1 if n is None else n)]
    if missing:
        names = ", ".join(f"Norder={order}/Npix={pix}" for order, pix in sorted(missing)[:_LISTED])
        more = ", ..." if len(missing) > _LISTED else ""
        unread = (
            f"; {len(strays)} entries such as {strays[0].name} are not read as partitions "
            "(hats_npix_suffix in its properties names their suffix)"
            if strays
            else ""
        )
        raise InputError(
            f"HATS catalogue '{root}' is incomplete: it is missing files of {len(missing)} of "
            f"the {len(wanted) - list(wanted.values()).count(0)} partitions listed in {source} ({names}{more}){unread}. "
            "Finish copying it, or copy it again.",
            source=str(root),
        )
    if unlisted := sorted(set(files) - set(wanted)):
        order, pix = unlisted[0]
        logger.warning(
            "%s holds %d partition(s) that %s does not list (first: Norder=%d/Npix=%d); "
            "xmatcher reads them, other HATS readers do not",
            root,
            len(unlisted),
            source,
            order,
            pix,
        )
    return found


def _load_pixel_path(path: Path, schema: pl.Schema) -> pl.DataFrame:
    """The rows of one partition, with the columns and types of its tree (:func:`_pixel_schema`)."""
    files = _pixel_parquet_files(path)
    with reading_partitions(files):
        return read_tables(files, schema)


def _empty_hats_metadata(root: Path) -> Path:
    """The ``_common_metadata`` holding a zero-partition catalogue's schema.

    A tree without data partitions is an empty catalogue only when its
    properties say so (``hats_nrows=0``); otherwise its data is missing.
    """
    advertised_rows = _read_properties(root).get("hats_nrows", "").strip()
    if advertised_rows != "0":
        stated = f"hats_nrows={advertised_rows}" if advertised_rows else "no hats_nrows"
        raise CrossMatchError(
            f"Catalogue '{root}' is missing its HATS data partitions: it has none and "
            f"declares {stated} (an empty catalogue declares hats_nrows=0)."
        )
    for base in (root / "dataset", root):
        metadata = base / "_common_metadata"
        if metadata.is_file():
            return metadata
    raise CrossMatchError(
        f"Catalogue '{root}' has no data partitions and no _common_metadata giving its schema."
    )


def _empty_hats_frame(root: Path) -> pl.DataFrame:
    """A zero-partition catalogue's schema as an empty frame (see above)."""
    return pl.DataFrame(schema=parquet_schema(_empty_hats_metadata(root)))


def _pixel_schema(root: Path, pixels: Sequence[tuple[int, int, Path]]) -> pl.Schema:
    """The columns of all the files of ``pixels``, each with a type that holds its values.

    Files can differ: some trees leave out the columns that a partition has
    no value of. A match that took one file's columns for the tree's would
    drop the others, or take the other catalogue's column for them.
    """

    def read(file: Path) -> pl.Schema:
        with reading_partitions([file]):
            return parquet_schema(file)

    files = [file for _, _, path in pixels for file in _pixel_parquet_files(path)]
    if not files:
        return _empty_hats_frame(root).schema
    with ThreadPoolExecutor(max_workers=min(_FOOTER_THREADS, len(files))) as pool:
        return common_schema(pool.map(read, files))


def load_hats_all(src: CatalogueSource) -> pl.DataFrame:
    """Materialize an entire HATS catalogue (outer-join / small-catalog path)."""
    root = _hats_root(src)
    return _load_hats_pixels(root, list_hats_pixels(root))


def _load_hats_pixels(
    root: Path, pixels: Sequence[tuple[int, int, Path]], schema: pl.Schema | None = None
) -> pl.DataFrame:
    """The rows of ``pixels``, with their common schema or the given one (the whole tree's)."""
    if schema is None:
        schema = _pixel_schema(root, pixels)
    return pl.concat(
        [pl.DataFrame(schema=schema), *(_load_pixel_path(path, schema) for _, _, path in pixels)]
    )


def cone_cells(order: int, ra_deg: float, dec_deg: float, radius_deg: float) -> np.ndarray:
    """The NESTED cells at ``order`` that can hold a point of a cone, a few more included.

    No point of a cell lies further from its centre than ``max_pixel_radius``,
    so these are the cells whose centre is within the cone's radius and that
    distance.  The ready-made covers do not serve: ``cdshealpix.cone_search``
    (0.9.0) leaves out some cells of which only a corner lies in the cone, and
    the time and memory of torchsky's ``cap_covering_pixels`` grow eightfold
    with every cell of radius.
    """
    import torch  # noqa: PLC0415 - a dependency of torchsky

    healpix = _torchsky.require("sphere.healpix", "HATS margins")
    centre = positions._radec_to_xyz(np.array([ra_deg]), np.array([dec_deg]))[0]

    def reach(level: int) -> float:
        return min(math.pi, math.radians(radius_deg) + healpix.max_pixel_radius(2**level))

    # query_disc visits every ring of the sphere: beyond order 8 it costs more
    # than looking at the children of the cells found so far.
    level = min(int(order), 8)
    disc = healpix.query_disc(2**level, torch.from_numpy(centre), reach(level), nest=True)
    cells = disc.numpy()
    while level < order:
        level += 1
        cells = (4 * cells[:, None] + np.arange(4)).ravel()
        lon, lat = healpix.pix2ang(2**level, torch.from_numpy(cells), nest=True, lonlat=True)
        chord = np.linalg.norm(positions._radec_to_xyz(lon.numpy(), lat.numpy()) - centre, axis=1)
        # The slack is for rounding: a chord of 2 (the antipode) may exceed it.
        cells = cells[chord <= 2.0 * math.sin(reach(level) / 2.0) + 1e-12]
    return cells


def _healpix_neighbors(order: int, center_pix: int, *, radius_arcsec: float = 0.0) -> list[int]:
    """The NESTED pixels at ``order`` within ``radius_arcsec`` of any point of a pixel."""
    import torch  # noqa: PLC0415 - a dependency of torchsky

    healpix = _torchsky.require("sphere.healpix", "HATS margins")
    nside = 2 ** int(order)
    center = torch.tensor([int(center_pix)], dtype=torch.int64)
    lon, lat = healpix.pix2ang(nside, center, nest=True, lonlat=True)
    radius_deg = max(float(radius_arcsec), 0.0) / 3600.0 + healpix.max_pixel_radius(
        nside, degrees=True
    )
    return sorted(cone_cells(order, float(lon), float(lat), radius_deg).tolist())


def margin_pixels(
    order: int,
    center_pix: int,
    radius_arcsec: float,
    right_pixels: Sequence[int],
) -> list[int]:
    """Right pixels for a left pixel match: covering of the match cap.

    Intersection with ``right_pixels`` is O(cover size), not O(N_right).
    """
    right_set = {int(p) for p in right_pixels}
    if not right_set:
        return []
    return [
        p
        for p in _healpix_neighbors(order, int(center_pix), radius_arcsec=float(radius_arcsec))
        if p in right_set
    ]


def _with_row_ids(df: pl.DataFrame, pix: int, pix_column: str, row_column: str) -> pl.DataFrame:
    """Tag each row with its pixel and its row number in that pixel."""
    return df.with_columns(
        pl.lit(int(pix), dtype=pl.Int64).alias(pix_column),
        pl.int_range(pl.len(), dtype=pl.Int64).alias(row_column),
    )


def _unique_over_pixels(
    frame: pl.DataFrame, spec: MatchSpec, keep_rows: str, left_columns: Sequence[str]
) -> pl.DataFrame:
    """One-to-one reduction over the pairs of every pixel (``unique``, ``mutual``).

    *frame* holds every pixel's admitted pairs (and, unless ``keep_rows`` is
    ``"matched"``, its left rows without any) with the row identities and rank
    columns.  The pairs are reduced as :func:`xmatcher.matchers._one_to_one`
    does in memory, then ``post_match_filter`` and ``keep_rows`` (the pixel tasks'
    join, see :data:`_TASK_JOIN`) apply, as in :func:`sky_match`.  The row
    identities are kept for the caller.
    """
    from . import matchers  # noqa: PLC0415

    if _RROW not in frame.columns:
        return frame
    pairs = frame.filter(pl.col(_RROW).is_not_null())

    def dense(pix: str, row: str) -> np.ndarray:
        # (pixel, row) -> its dense rank in (pixel, row) order: the pixel's
        # offset plus the row, then ranked (as np.unique, without its sort of
        # row tuples, which is ~20x slower at 10^7 pairs).
        sizes = pairs.group_by(pix).agg((pl.col(row).max() + 1).alias("n")).sort(pix)
        starts = sizes["n"].cum_sum() - sizes["n"]
        flat = pl.col(pix).replace_strict(sizes[pix], starts, return_dtype=pl.Int64) + pl.col(row)
        return pairs.select(flat.rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()

    keep = matchers._one_to_one(
        dense(_LPIX, _LROW),
        dense(_RPIX, _RROW),
        pairs[matchers.SEP_COLUMN].to_numpy(),
        pairs[_RANK].to_numpy(),
        mutual=spec.matches == "mutual",
    )
    kept = pairs[keep]
    if spec.post_match_filter:
        kept = kept[filter_pairs(kept, spec.post_match_filter)]
    order = [_LPIX, _LROW]
    if keep_rows == "matched":
        return kept.sort(order)
    left_ids = frame.select(order).unique()
    unmatched = (
        frame.join(left_ids.join(kept.select(order), on=order, how="anti"), on=order, how="semi")
        .unique(subset=order, keep="first")
        .select([c for c in left_columns if c in frame.columns])
        .sort(order)
    )
    if keep_rows == "unmatched-1":
        return unmatched
    return pl.concat([kept.sort(order), unmatched], how="diagonal_relaxed")


def _frame_source(base: CatalogueSource, df: pl.DataFrame) -> CatalogueSource:
    return replace(
        base,
        is_local=True,
        ra_column=base.ra_column or "ra",
        dec_column=base.dec_column or "dec",
        access_method=None,
        path=None,
        _frame=df.lazy(),
    )


def _match_frames(
    left_src: CatalogueSource,
    right_src: CatalogueSource,
    left_df: pl.DataFrame,
    right_df: pl.DataFrame,
    spec: MatchSpec,
    engine: str,
    right_suffix: str,
    *,
    stilts: Mapping[str, str | None] | None = None,
    worker_task: bool = False,
    rank_column: str | None = None,
) -> pl.DataFrame:
    lsrc = _frame_source(left_src, left_df)
    rsrc = _frame_source(right_src, right_df)
    if worker_task:
        eng = "fast" if engine in {"auto", "ray"} else engine
    else:
        eng = "fast" if engine == "auto" else engine
    result = sky_match(
        lsrc,
        rsrc,
        lsrc.lazy(),
        rsrc.lazy(),
        spec,
        engine=eng,
        **(stilts or {}),
        right_suffix=right_suffix,
        # Ray allocates one CPU per pixel task; no nested tree pool.
        _tree_workers=1 if worker_task and engine == "ray" else -1,
        _rank_column=rank_column,
    )
    return result.collect()


# --------------------------------------------------------------------------- #
# epoch alignment and motion halos
# --------------------------------------------------------------------------- #
@contextmanager
def _alignment_reported() -> Iterator[None]:
    """Silence the alignment's warnings: the driver reported them once.

    A pixel task moves its rows with :func:`align_to_epoch`, which reports
    the rows that cannot move; the driver's pass over the whole catalogue
    (:func:`_pixel_halos`, or the alignment of a local right catalogue) has
    already reported them, or raised.
    """
    level = alignment.logger.level
    alignment.logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        alignment.logger.setLevel(level)


def _aligned(frame: pl.DataFrame, src: CatalogueSource, spec: MatchSpec) -> pl.DataFrame:
    """``frame`` moved to ``spec.target_epoch`` (unchanged without one)."""
    if spec.target_epoch is None:
        return frame
    with _alignment_reported():
        return align_to_epoch(
            frame,
            src,
            float(spec.target_epoch),
            match_method=spec.match_method,
            pm_prior=spec.pm_prior,
            magnitude_column=spec.pm_prior_magnitude_column,
            require_motion=spec.require_motion,
        )


def _moved_source(src: CatalogueSource, spec: MatchSpec) -> CatalogueSource:
    """The source of rows :func:`_aligned` moved."""
    return src if spec.target_epoch is None else epoch_source(src)


def _alignment_columns(
    names: Sequence[str], src: CatalogueSource, spec: MatchSpec, *, side: int
) -> list[str]:
    """The columns of ``names`` the epoch alignment of ``src`` reads."""
    needed = set(match_columns(src, spec, side=side))
    if spec.pm_prior and spec.pm_prior_magnitude_column:
        needed.add(spec.pm_prior_magnitude_column)
    return [name for name in names if name in needed]


def _moved_arcsec(ra0: pl.Expr, dec0: pl.Expr, ra: pl.Expr, dec: pl.Expr) -> pl.Expr:
    """Great-circle distance between two positions in degrees, in arcsec (haversine)."""
    rad = math.pi / 180.0
    hav = ((dec - dec0) * (rad / 2)).sin() ** 2 + (dec0 * rad).cos() * (dec * rad).cos() * (
        (ra - ra0) * (rad / 2)
    ).sin() ** 2
    return hav.sqrt().clip(upper_bound=1.0).arcsin() * (2.0 * 3600.0 / rad)


def _pixel_halos(
    root: Path,
    pixels: Sequence[tuple[int, int, Path]],
    src: CatalogueSource,
    spec: MatchSpec,
    *,
    side: int,
) -> list[float]:
    """Each pixel's largest move to ``spec.target_epoch``, in arcsec.

    One streaming pass over the columns the alignment reads.  It runs the
    alignment of the whole catalogue once, so its checks raise and its
    warnings are reported here, once (the pixel tasks align quietly).  A
    pixel's rows move at most its halo away from it, so a match cap widened
    by the halos finds every pair of moved rows.
    """
    halos = [0.0] * len(pixels)
    if spec.target_epoch is None:
        return halos
    files = [
        (i, str(file))
        for i, (_, _, path) in enumerate(pixels)
        for file in _pixel_parquet_files(path)
    ]
    ra, dec = src.ra_column or "ra", src.dec_column or "dec"
    pix, file_column = "__xm_halo_pix", "__xm_halo_file"
    schema = _pixel_schema(root, pixels)
    columns = _alignment_columns(schema.names(), src, spec, side=side)
    if files:
        # Partitions may differ in their columns and number types, as in the
        # tasks that read them; the alignment computes in Float64 anyway.
        numbers = {c: pl.Float64() for c in columns if schema[c].is_numeric()}
        lf = (
            pl.scan_parquet(
                [file for _, file in files],
                schema={c: numbers.get(c, schema[c]) for c in columns},
                cast_options=pl.ScanCastOptions(
                    integer_cast=["upcast", "allow-float"], float_cast="upcast"
                ),
                missing_columns="insert",
                extra_columns="ignore",
                include_file_paths=file_column,
                glob=False,
            )
            .select(*columns, file_column)
            .with_columns(
                pl.col(file_column)
                .replace_strict(dict((file, i) for i, file in files), return_dtype=pl.Int64)
                .alias(pix),
            )
            .drop(file_column)
        )
    else:
        lf = pl.DataFrame(schema=schema).lazy().select(columns)
    aligned = align_to_epoch(
        lf,
        src,
        float(spec.target_epoch),
        match_method=spec.match_method,
        pm_prior=spec.pm_prior,
        magnitude_column=spec.pm_prior_magnitude_column,
        require_motion=spec.require_motion,
    )
    if not files or not (src.pm_ra_column and src.pm_dec_column):
        return halos  # nothing moves
    moved_src = epoch_source(src)
    moved = (
        aligned.select(
            pix,
            _moved_arcsec(
                pl.col(ra).cast(pl.Float64),
                pl.col(dec).cast(pl.Float64),
                pl.col(moved_src.ra_column),
                pl.col(moved_src.dec_column),
            ).alias("moved"),
        )
        .group_by(pix)
        .agg(pl.col("moved").max())
        .collect(engine="streaming")
    )
    for i, value in moved.iter_rows():
        if value is not None and math.isfinite(value):
            halos[int(i)] = float(value)
    return halos


# --------------------------------------------------------------------------- #
# the right rows a left pixel can match
# --------------------------------------------------------------------------- #
class _Cells:
    """Right-side cells by NESTED order: HATS pixels or the shards of a local
    catalogue, each keyed by ``(order, pixel)`` to a payload."""

    def __init__(self, cells: Sequence[tuple[int, int, Any]]) -> None:
        self.by_order: dict[int, dict[int, Any]] = {}
        for order, pix, payload in cells:
            self.by_order.setdefault(int(order), {})[int(pix)] = payload
        self._under: dict[tuple[int, int], dict[int, list[int]]] = {}

    def around(self, order: int, pix: int, radius_arcsec: float) -> list[Any]:
        """The payloads of the cells within ``radius_arcsec`` of a pixel.

        A coarser or equal-order cell is found by the cover of the pixel's
        ancestor at its order; a finer one by its ancestor at the pixel's
        order, in the cover of the pixel.  Both covers include every cell
        within the radius (they may include a few more).
        """
        found: list[Any] = []
        cover: list[int] | None = None
        for cell_order, cells in sorted(self.by_order.items()):
            if cell_order <= order:
                ancestor = int(pix) >> (2 * (int(order) - cell_order))
                ids = _healpix_neighbors(cell_order, ancestor, radius_arcsec=radius_arcsec)
                found.extend(cells[p] for p in ids if p in cells)
                continue
            if cover is None:
                cover = _healpix_neighbors(order, pix, radius_arcsec=radius_arcsec)
            under = self._descendants(cell_order, order)
            for p in cover:
                found.extend(cells[q] for q in under.get(p, ()))
        return found

    def _descendants(self, cell_order: int, order: int) -> dict[int, list[int]]:
        key = (cell_order, order)
        if key not in self._under:
            shift = 2 * (cell_order - order)
            under: dict[int, list[int]] = {}
            for p in sorted(self.by_order[cell_order]):
                under.setdefault(p >> shift, []).append(p)
            self._under[key] = under
        return self._under[key]


def _shard_right(right: pl.DataFrame, src: CatalogueSource, order: int) -> dict[int, pl.DataFrame]:
    """The placed rows of a local right catalogue, by their NESTED pixel at ``order``."""
    pix = _row_pixels(right, src, order)
    tagged = right.with_columns(pl.Series("__xm_shard", pix))
    return {
        int(key[0]): shard.drop("__xm_shard")
        for key, shard in tagged.partition_by("__xm_shard", as_dict=True).items()
    }


def _merge_shards(shards: Sequence[pl.DataFrame], schema: pl.Schema | None) -> pl.DataFrame:
    """Rows of ``shards`` in their original order, without ``_RORDER``."""
    if not shards:
        return pl.DataFrame(schema=schema)
    # Rows without a position (_NO_POSITION) have no epoch columns.
    return pl.concat(shards, how="diagonal").sort(_RORDER).drop(_RORDER)


# --------------------------------------------------------------------------- #
# pixel tasks
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _PixelPlan:
    """What every pixel task shares (sent to a Ray cluster once)."""

    src1: CatalogueSource
    src2: CatalogueSource
    moved1: CatalogueSource
    moved2: CatalogueSource
    """The sources of the rows once moved: they name the moved positions."""
    spec: MatchSpec
    """The request: the tasks move their rows to its ``target_epoch``."""
    task_spec: MatchSpec
    """What a task matches: the pixel join, on rows already moved."""
    right_suffix: str
    engine: str
    right_hats: bool
    left_schema: pl.Schema
    right_schema: pl.Schema
    """A HATS right pixel's schema, or a local right catalogue's (moved, tagged)."""
    pair_ids: bool
    """Tag rows with their identities (``unique``/``mutual``, or right rows kept)."""
    rank: bool
    """Return each pair's ``unique``/``mutual`` rank."""
    stilts: Mapping[str, str | None] | None = None
    """The settings of the ``stilts`` engine (:func:`~xmatcher.matchers.sky_match`)."""


def _right_pixels_frame(plan: _PixelPlan, right_pixels: Sequence[tuple[int, str]]) -> pl.DataFrame:
    """The right HATS pixels ``(inventory position, path)``, moved to the target epoch."""
    frames = []
    for j, path in right_pixels:
        frame = _load_pixel_path(Path(path), plan.right_schema)
        if frame.height > 0:
            frames.append(_with_row_ids(frame, j, _RPIX, _RROW) if plan.pair_ids else frame)
    if frames:
        right = pl.concat(frames)
    else:
        right = pl.DataFrame(schema=plan.right_schema)
        if plan.pair_ids:
            right = _with_row_ids(right, -1, _RPIX, _RROW)
    return _aligned(right, plan.src2, plan.spec)


def _match_pixel(
    plan: _PixelPlan, left: pl.DataFrame, pix_id: int, right: pl.DataFrame
) -> pl.DataFrame:
    """Match one left pixel against its right rows (moved and tagged)."""
    if plan.pair_ids:
        left = _with_row_ids(left, pix_id, _LPIX, _LROW)
    return _match_frames(
        plan.moved1,
        plan.moved2,
        _aligned(left, plan.src1, plan.spec),
        right,
        plan.task_spec,
        plan.engine,
        plan.right_suffix,
        stilts=plan.stilts,
        worker_task=True,
        rank_column=_RANK if plan.rank else None,
    )


def _pixel_task_payload(
    plan: _PixelPlan,
    pix_id: int,
    left_path: str,
    right_pixels: Sequence[tuple[int, str]],
    right_shards: Sequence[pl.DataFrame],
) -> pl.DataFrame:
    """One left pixel's task: its right HATS pixels or local shards, matched."""
    right = (
        _right_pixels_frame(plan, right_pixels)
        if plan.right_hats
        else _merge_shards(right_shards, plan.right_schema)
    )
    left = _load_pixel_path(Path(left_path), plan.left_schema)
    return _match_pixel(plan, left, pix_id, right)


def _checked_pixel_task(
    expected: dict[str, Any] | None,
    plan: _PixelPlan,
    pix_id: int,
    left_path: str,
    right_pixels: Sequence[tuple[int, str]],
    *right_shards: pl.DataFrame,
) -> pl.DataFrame:
    """:func:`_pixel_task_payload` on a worker checked against the driver,
    with PyTorch limited to the one CPU the task reserves.

    The plan and the right shards arrive as top-level object refs, which
    Ray resolves before the call.
    """
    from . import ray_cluster  # noqa: PLC0415

    ray_cluster.start_task(expected)
    return _pixel_task_payload(plan, pix_id, left_path, right_pixels, right_shards)


@dataclass(frozen=True)
class _Task:
    """One left pixel and the right rows it can match."""

    pix_id: int
    left_path: str
    right_pixels: list[tuple[int, str]]
    shard_keys: list[int]


def _pixel_tasks_on_ray(
    tasks: Sequence[_Task],
    plan: _PixelPlan,
    shards: dict[int, pl.DataFrame],
    *,
    paths: Sequence[Path] = (),
) -> list[pl.DataFrame]:
    """Run the pixel tasks on Ray.

    ``paths`` are the HATS roots the tasks read, checked by the preflight.  A
    local right catalogue's shards are put in the object store once and a
    task receives only those of its own margin, not the whole catalogue.
    """
    from . import ray_cluster  # noqa: PLC0415

    ray_mod = ray_cluster.import_ray("ray")
    session = ray_cluster.connect(ray_mod, engine="ray")
    try:
        ray_cluster.preflight(ray_mod, session, engine="ray", paths=paths)
        remote_fn: Any = ray_mod.remote(_checked_pixel_task)
        plan_ref = ray_mod.put(plan)
        shard_refs = {key: ray_mod.put(shard) for key, shard in shards.items()}
        frames: dict[int, pl.DataFrame] = {}

        def submit(item: tuple[int, _Task]) -> Any:
            task = item[1]
            return remote_fn.remote(
                session.expected,
                plan_ref,
                task.pix_id,
                task.left_path,
                task.right_pixels,
                *(shard_refs[key] for key in task.shard_keys),
            )

        ray_cluster.run_bounded(
            ray_mod,
            list(enumerate(tasks)),
            submit,
            lambda item, frame: frames.__setitem__(item[0], frame),
            settings=session.settings,
            label="HATS native ray",
            request_of=lambda _item: {"CPU": 1.0},
        )
        return [frames[i] for i in range(len(tasks))]
    except CrossMatchError:
        raise
    except Exception as exc:
        raise CrossMatchError(f"HATS native Ray execution failed: {exc}") from exc
    finally:
        if session.owns:
            # Stop only the cluster this call started.
            ray_mod.shutdown()


def _unmatched_right(
    plan: _PixelPlan,
    matched: pl.DataFrame,
    right_pixels: Sequence[tuple[int, int, Path]],
    shards: dict[int, pl.DataFrame],
    left_columns: Sequence[str],
) -> pl.DataFrame:
    """The right rows in no pair, named as the in-memory match names them."""
    ids = (
        matched.filter(pl.col(_RROW).is_not_null()).select(_RPIX, _RROW).unique()
        if _RROW in matched.columns
        else pl.DataFrame(schema={_RPIX: pl.Int64, _RROW: pl.Int64})
    )
    if plan.right_hats:
        frames = [pl.DataFrame(schema=plan.right_schema)]
        for j, (_, _, path) in enumerate(right_pixels):
            frame = _load_pixel_path(path, plan.right_schema)
            if frame.height == 0:
                continue
            frame = _with_row_ids(frame, j, _RPIX, _RROW).join(
                ids.filter(pl.col(_RPIX) == j),
                on=[_RPIX, _RROW],
                how="anti",
                maintain_order="left",
            )
            frames.append(frame.drop(_RPIX, _RROW))
        rows = pl.concat(frames, how="diagonal_relaxed")
    else:
        rows = _merge_shards(list(shards.values()), plan.right_schema).join(
            ids, on=[_RPIX, _RROW], how="anti", maintain_order="left"
        )
        rows = drop_epoch_columns(rows.drop(_RPIX, _RROW))
    if plan.spec.keep_rows == "unmatched-2":
        return rows
    _, names = result_names(left_columns, rows.columns, pair_columns(plan.spec), plan.right_suffix)
    return rows.rename(names)


def _global_reason(spec: MatchSpec, left_root: Path | None, right_root: Path | None) -> str | None:
    """Why the request cannot run as pixel tasks, or ``None``.

    The capability matrix decides for the request; the data decide the rest.
    The global match honours every request (a ``reroute``), so this is
    logged, never an error.
    """
    gap = capabilities.first_gap("hats-native", capabilities.spec_features(spec))
    if gap is not None:
        return gap.message()
    if left_root is None:
        return "the left catalogue is not a HATS tree (pixel tasks partition the left side)"
    for root in (left_root, right_root):
        if root is not None and _is_ring(root):
            return f"'{root}' is RING-ordered; pixel tasks need NESTED pixels"
    return None


def _is_ring(root: Path) -> bool:
    return _read_properties(root).get("hats_ordering", "NESTED").upper() == "RING"


def _reads_near_only(spec: MatchSpec, right_root: Path | None) -> bool:
    """Whether the match needs only the right rows in reach of a left row.

    False when the join keeps unmatched right rows, or when the matcher
    measures the background over the whole right catalogue.
    """
    return (
        spec.keep_rows not in _RIGHT_ROW_JOINS
        and capabilities.first_gap("hats-native", capabilities.spec_features(spec)) is None
        and right_root is not None
        and not _is_ring(right_root)
    )


def _pixels_near(
    left: pl.DataFrame,
    src1: CatalogueSource,
    right_root: Path,
    right_pixels: list[tuple[int, int, Path]],
    src2: CatalogueSource,
    spec: MatchSpec,
) -> list[tuple[int, int, Path]]:
    """The right pixels that can hold a counterpart of a row of ``left``."""
    ra, dec = src1.ra_column or "ra", src1.dec_column or "dec"
    try:
        placed = left.filter(pl.all_horizontal(pl.col(ra, dec).cast(pl.Float64).is_finite()))
    except pl.exceptions.PolarsError:
        return right_pixels  # the match names the coordinates it cannot read
    placed = _aligned(placed, src1, spec)
    cells = _occupied_pixels(
        placed, _moved_source(src1, spec), {order for order, _, _ in right_pixels}
    )
    with _alignment_reported():
        halos = _pixel_halos(right_root, right_pixels, src2, spec, side=1)
    return [
        (order, pix, path)
        for (order, pix, path), halo in zip(right_pixels, halos, strict=True)
        if _in_reach(cells[order], order, pix, spec.radius_arcsec + halo)
    ]


def hats_native_crossmatch(
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    *,
    engine: str = "fast",
    local_lf1: pl.LazyFrame | None = None,
    local_lf2: pl.LazyFrame | None = None,
    right_suffix: str = "_2",
    stilts: Mapping[str, str | None] | None = None,
) -> pl.DataFrame:
    """Crossmatch with real matchers; HATS sides read as parquet pixels.

    ``stilts`` holds the settings that :func:`~xmatcher.matchers.sky_match`
    takes for its ``stilts`` engine.
    """
    left_hats = src1.access_method == "hats"
    right_hats = src2.access_method == "hats"
    if not left_hats and not right_hats:
        raise CrossMatchError("hats_native_crossmatch requires at least one HATS source")

    eng = (engine or "fast").strip().lower()
    left_root = _hats_root(src1) if left_hats else None
    right_root = _hats_root(src2) if right_hats else None
    left_pixels = list_hats_pixels(left_root) if left_root is not None else []
    right_pixels = list_hats_pixels(right_root) if right_root is not None else []
    if left_root is not None:
        ra, dec = _ra_dec_columns(src1, left_root)
        src1 = replace(src1, ra_column=ra, dec_column=dec)
    if right_root is not None:
        ra, dec = _ra_dec_columns(src2, right_root)
        src2 = replace(src2, ra_column=ra, dec_column=dec)

    reason = _global_reason(spec, left_root, right_root)
    if left_root is None and _reads_near_only(spec, right_root):
        assert right_root is not None
        left = (local_lf1 if local_lf1 is not None else src1.lazy()).collect()
        near = _pixels_near(left, src1, right_root, right_pixels, src2, spec)
        logger.info(
            "HATS native match: reading the %d of %d pixels of '%s' in reach of '%s'",
            len(near),
            len(right_pixels),
            src2.name,
            src1.name,
        )
        right = _load_hats_pixels(right_root, near, _pixel_schema(right_root, right_pixels))
        return _match_frames(src1, src2, left, right, spec, eng, right_suffix, stilts=stilts)
    if reason is not None:
        logger.info(
            "HATS native global match (join=%s, match_method=%s, engine=%s): %s; "
            "materializing catalogues",
            spec.keep_rows,
            spec.match_method,
            eng,
            reason,
        )
        left_df = (
            _load_hats_pixels(left_root, left_pixels)
            if left_root is not None
            else (local_lf1 if local_lf1 is not None else src1.lazy()).collect()
        )
        right_df = (
            _load_hats_pixels(right_root, right_pixels)
            if right_root is not None
            else (local_lf2 if local_lf2 is not None else src2.lazy()).collect()
        )
        return _match_frames(
            src1,
            src2,
            left_df,
            right_df,
            spec,
            eng,
            right_suffix,
            stilts=stilts,
        )

    assert left_root is not None
    require_error_columns(spec, src1, src2)
    return _partitioned(
        src1,
        src2,
        spec,
        eng,
        right_suffix,
        stilts,
        left_root,
        left_pixels,
        right_root,
        right_pixels,
        local_lf2,
    )


def _partitioned(
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    eng: str,
    right_suffix: str,
    stilts: Mapping[str, str | None] | None,
    left_root: Path,
    left_pixels: list[tuple[int, int, Path]],
    right_root: Path | None,
    right_pixels: list[tuple[int, int, Path]],
    local_lf2: pl.LazyFrame | None,
) -> pl.DataFrame:
    """The match as one task per left pixel (see the module docstring)."""
    unique = spec.matches in _ONE_TO_ONE_MATCHES
    right_rows = spec.keep_rows in _RIGHT_ROW_JOINS
    pair_ids = unique or right_rows
    task_join = _TASK_JOIN.get(spec.keep_rows, "all-from-1")
    # matches="unique"/"mutual": pixels return all their admitted pairs (with
    # their unmatched left rows for the outer joins); the reduction, the
    # filter and the join apply over all pixels (_unique_over_pixels).
    task_spec = replace(
        spec,
        matches="all" if unique else spec.matches,
        post_match_filter=None if unique else spec.post_match_filter,
        keep_rows=("matched" if task_join == "matched" else "all-from-1") if unique else task_join,
        # Each task moves its rows itself (_aligned), then matches them.
        target_epoch=None,
        pm_prior=False,
        pm_prior_magnitude_column=None,
    )
    left_schema = _pixel_schema(left_root, left_pixels)
    right_lf = None
    if right_root is not None:
        right_schema = _pixel_schema(right_root, right_pixels)
    else:
        right_lf = local_lf2 if local_lf2 is not None else src2.lazy()
        right_schema = right_lf.collect_schema()
    _require_declared_columns(left_schema.names(), right_schema.names(), src1, src2, spec)

    # Motion halos: a pixel's rows move at most its halo at the target epoch.
    left_halos = _pixel_halos(left_root, left_pixels, src1, spec, side=0)
    shards: dict[int, pl.DataFrame] = {}
    base: dict[int, set[int]] = {}
    if right_root is not None:
        right_halo = max(_pixel_halos(right_root, right_pixels, src2, spec, side=1), default=0.0)
        cells = _Cells(
            [(order, pix, (j, str(path))) for j, (order, pix, path) in enumerate(right_pixels)]
        )
    else:
        assert right_lf is not None
        # A local right catalogue is moved here, once, and sharded by its
        # moved positions: it needs no halo.
        # Without a left pixel only a join that keeps right rows reads them.
        right_all = (right_lf if left_pixels or right_rows else right_lf.limit(0)).collect()
        if pair_ids:
            right_all = _with_row_ids(right_all, -1, _RPIX, _RROW)
        right_all = right_all.with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias(_RORDER))
        placed, rows, src2_moved = _positioned(right_all, src2, spec)
        right_schema = placed.drop(_RORDER).schema
        right_halo = 0.0
        shard_order = min(order for order, _, _ in left_pixels) if left_pixels else 0
        shards = _shard_right(placed, src2_moved, shard_order)
        cells = _Cells([(shard_order, pix, pix) for pix in shards])
        base = _occupied_pixels(placed, src2_moved, {order for order, _, _ in left_pixels})
        if right_rows and len(rows) < right_all.height:
            shards[_NO_POSITION] = right_all.filter(~pl.col(_RORDER).is_in(rows))
        del right_all, placed  # the shards hold the rows now

    plan = _PixelPlan(
        src1,
        src2,
        _moved_source(src1, spec),
        _moved_source(src2, spec),
        spec,
        task_spec,
        right_suffix,
        eng,
        right_hats=right_root is not None,
        left_schema=left_schema,
        right_schema=right_schema,
        pair_ids=pair_ids,
        rank=unique,
        stilts=stilts,
    )
    # Joins that keep no unmatched left row skip pixels with nothing in reach.
    prune = task_join == "matched"
    tasks = []
    for i, (order, pix, path) in enumerate(left_pixels):
        reach = spec.radius_arcsec + left_halos[i] + right_halo
        if right_root is None and prune and not _in_reach(base[order], order, pix, reach):
            continue
        found = cells.around(order, pix, reach)
        if prune and not found:
            continue
        if right_root is not None:
            tasks.append(_Task(i, str(path), sorted(found), []))
        else:
            tasks.append(_Task(i, str(path), [], sorted(found)))

    results: list[pl.DataFrame]
    if tasks and eng == "ray":
        results = _pixel_tasks_on_ray(
            tasks,
            plan,
            shards,
            paths=[root for root in (left_root, right_root) if root is not None],
        )
    else:
        results = [
            _pixel_task_payload(
                plan,
                task.pix_id,
                task.left_path,
                task.right_pixels,
                [shards[k] for k in task.shard_keys],
            )
            for task in tasks
        ]
    if not results:
        # Nothing to match: the join's columns, from empty frames.
        empty_right = (
            _right_pixels_frame(plan, []) if plan.right_hats else pl.DataFrame(schema=right_schema)
        )
        results = [_match_pixel(plan, pl.DataFrame(schema=left_schema), -1, empty_right)]
    frame = pl.concat(results, how="diagonal_relaxed")
    left_columns = [*left_schema.names(), _LPIX, _LROW]
    if unique:
        names, _ = result_names(left_columns, [], pair_columns(spec))
        frame = _unique_over_pixels(
            frame, spec, task_join, [names.get(name, name) for name in left_columns]
        )
        if spec.keep_rows == "unmatched-1":
            frame = frame.rename({name: column for column, name in names.items()}, strict=False)
    if right_rows:
        rest = _unmatched_right(plan, frame, right_pixels, shards, left_columns)
        frame = (
            rest
            if spec.keep_rows == "unmatched-2"
            else pl.concat([frame, rest], how="diagonal_relaxed")
        )
    return frame.drop([c for c in _UNIQUE_COLUMNS if c in frame.columns])


def _row_pixels(frame: pl.DataFrame, src: CatalogueSource, order: int) -> np.ndarray:
    """The NESTED pixel at ``order`` of every row of ``frame``."""
    from .healpix import healpix  # noqa: PLC0415

    assert src.ra_column and src.dec_column
    ra, dec = (frame[c].cast(pl.Float64).to_numpy() for c in (src.ra_column, src.dec_column))
    return healpix(ra, dec, order, label=f"catalogue '{src.name}'")


def _occupied_pixels(
    frame: pl.DataFrame, src: CatalogueSource, orders: set[int]
) -> dict[int, set[int]]:
    """The NESTED pixels holding a row of ``frame``, at each of ``orders``."""
    if not frame.height:
        return {order: set() for order in orders}
    cells29 = np.unique(_row_pixels(frame, src, 29))
    return {order: set(np.unique(cells29 >> (2 * (29 - order))).tolist()) for order in orders}


def _in_reach(cells: set[int], order: int, pix: int, radius_arcsec: float) -> bool:
    """Whether one of ``cells`` lies within ``radius_arcsec`` of pixel ``pix``."""
    return any(p in cells for p in _healpix_neighbors(order, pix, radius_arcsec=radius_arcsec))
