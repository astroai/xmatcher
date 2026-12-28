"""The metadata of every HATS tree xmatcher writes: properties, partition index, footers.

Every writer of a new tree (``convert``, the mirror, ``ray-union``,
``ray-anchor``, ``project-hats``) builds its properties with
:func:`hats_properties` and writes the tree's metadata with
:func:`write_hats_metadata`: root ``hats.properties`` (adding the row
count, depth, ``hats_npix_suffix`` and ``hats_version=v1.0``) and
``partition_info.csv``, and ``dataset/_common_metadata`` and
``dataset/_metadata`` (every footer). ``scripts/canfar/repair_hats.py``, which
updates an existing tree in its own layout, uses the same :func:`partition_info` and
:func:`write_dataset_metadata`.

The coordinate epoch is written as ``hats_coordinate_epoch`` (a Julian
year, ``J2016.0``). :func:`properties_epoch` also reads the older
``hats_epoch`` key.
"""

from __future__ import annotations

import io
import math
import os
import re
import secrets
import shutil
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .exceptions import CrossMatchError, InputError
from .healpix import ORDER29

if TYPE_CHECKING:
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

__all__ = [
    "COLUMN_KEYS",
    "EPOCH_KEYS",
    "TREE_METADATA",
    "dataset_dir",
    "declared_epoch",
    "format_epoch",
    "hats_dir",
    "hats_properties",
    "named_columns",
    "partition_info",
    "partition_rel",
    "properties_epoch",
    "properties_text",
    "write_dataset_metadata",
    "write_hats_metadata",
    "write_text_atomic",
]

#: Keys of a coordinate epoch: xmatcher writes the first; older trees use the second.
EPOCH_KEYS = ("hats_coordinate_epoch", "hats_epoch")

#: Keys that name one column, and keys that name a space-separated list of columns.
COLUMN_KEYS = ("hats_col_ra", "hats_col_dec", "hats_col_healpix")
_LIST_COLUMN_KEYS = ("hats_cols_survey_id", "hats_cols_default")

#: Keys the builder or the tree writer set, and statistics or provenance of a
#: source tree that are false for a new one: an inherited mapping never
#: supplies them.
_NOT_INHERITED = frozenset(
    {
        "obs_collection",
        "dataproduct_type",
        "hats_ordering",
        "hats_col_healpix_order",
        "hats_nrows",
        "hats_npix_suffix",
        "hats_max_depth",
        "hats_version",
        "hats_order",
        "hats_nested",
        "hats_max_rows",
        "hats_estsize",
        "moc_sky_fraction",
        "hats_skymap_order",
        "hats_skymap_alt_orders",
        "hats_creation_date",
        "hats_release_date",
        "hats_builder",
        "hats_cols_sort",
        *EPOCH_KEYS,
        *COLUMN_KEYS,
        *_LIST_COLUMN_KEYS,
    }
)

_EPOCH_RE = re.compile(r"J?\s*([+-]?\d+(?:\.\d*)?)", re.IGNORECASE)


def format_epoch(epoch: float) -> str:
    """A Julian-year epoch as HATS properties record it: ``J2016.0``, ``J2015.5``."""
    value = float(epoch)
    if not math.isfinite(value):
        raise ValueError(f"coordinate epoch must be finite, got {epoch!r}")
    return f"J{value!r}"


def properties_epoch(props: Mapping[str, str]) -> float | None:
    """The Julian-year coordinate epoch a HATS properties mapping declares.

    Reads ``hats_coordinate_epoch``, else the older ``hats_epoch``, written
    as ``J2016.0`` or ``2016.0``. Returns ``None`` when neither is set; a
    value that is not a Julian year (``B1950``, ``unknown``) raises
    ``ValueError``.
    """
    for key in EPOCH_KEYS:
        raw = (props.get(key) or "").strip()
        if not raw:
            continue
        found = _EPOCH_RE.fullmatch(raw)
        if found is None:
            raise ValueError(f"{key}={raw!r} is not a Julian-year epoch")
        return float(found.group(1))
    return None


def declared_epoch(props: Mapping[str, str]) -> tuple[float | None, dict[str, str]]:
    """The coordinate epoch a source tree declares, for a tree written from it.

    Returns ``(epoch, foreign)``: the Julian-year epoch for
    :func:`hats_properties`, or, for one that is not a Julian year
    (``B1950``), ``None`` and its keys as the source wrote them, to be copied.
    """
    try:
        return properties_epoch(props), {}
    except ValueError:
        return None, {k: props[k] for k in EPOCH_KEYS if props.get(k)}


def hats_properties(
    *,
    name: str,
    ra_column: str | None,
    dec_column: str | None,
    epoch: float | None,
    healpix_column: str | None = None,
    healpix_order: int = ORDER29,
    survey_id: Sequence[str] = (),
    default_columns: Sequence[str] = (),
    inherited: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The properties of a new HATS object catalogue.

    ``name`` is the catalogue name (``obs_collection``). ``epoch`` is the
    Julian year of the positions written (``None`` when they have no single
    epoch: no epoch key is written). ``healpix_column`` names a HEALPix
    index column of order ``healpix_order``. ``inherited`` (a source tree's properties) contributes
    only descriptive keys: its columns, epoch, counts and other statistics
    belong to the source tree and are dropped.
    """
    out = {k: v for k, v in (inherited or {}).items() if k not in _NOT_INHERITED}
    out["obs_collection"] = name
    out["dataproduct_type"] = "object"
    out["hats_ordering"] = "NESTED"
    if ra_column:
        out["hats_col_ra"] = ra_column
    if dec_column:
        out["hats_col_dec"] = dec_column
    if healpix_column:
        out["hats_col_healpix"] = healpix_column
        out["hats_col_healpix_order"] = str(healpix_order)
    if epoch is not None:
        out["hats_coordinate_epoch"] = format_epoch(epoch)
    # Column lists are separated by spaces, so one naming "e_B-V 2" cannot be
    # written; without ``hats_cols_default`` readers load every column.
    for key, columns in (
        ("hats_cols_survey_id", survey_id),
        ("hats_cols_default", default_columns),
    ):
        if columns and not any(re.search(r"\s", column) for column in columns):
            out[key] = " ".join(columns)
    return out


def named_columns(props: Mapping[str, str]) -> list[str]:
    """Every column a properties mapping names (coordinates, index, ids, defaults)."""
    names = [props[k] for k in COLUMN_KEYS if props.get(k)]
    for key in _LIST_COLUMN_KEYS:
        names.extend((props.get(key) or "").split())
    return list(dict.fromkeys(names))


# --------------------------------------------------------------------------- #
# The tree: partition index, footers and the properties file
# --------------------------------------------------------------------------- #
#: Root metadata files of a tree: a rewrite or a fresh run replaces all of them.
TREE_METADATA = (
    "hats.properties",
    "properties",
    "partition_info.csv",
    "partition_info.parquet",
    "dataset/partition_info.csv",
    "dataset/partition_info.parquet",
)

#: Columns of a HATS partition index, in the order HATS writes them.
_INFO_SCHEMA = {
    "Norder": "Int64",
    "Dir": "Int64",
    "Npix": "Int64",
    "Nfiles": "Int64",
    "file_loc": "String",
    "file_size": "Int64",
    "count": "Int64",
}


def hats_dir(pix: int) -> int:
    """The ``Dir=`` number of a nested pixel, ``(pix // 10000) * 10000``.

    The ``hats`` library derives the directory from the pixel number
    (``HealpixPixel.dir``) and rebuilds the file path from it, so another
    grouping writes partitions a conforming reader cannot find.
    """
    return (int(pix) // 10_000) * 10_000


def partition_rel(order: int, pix: int) -> str:
    """The data file of one partition, relative to ``dataset/``."""
    return f"Norder={int(order)}/Dir={hats_dir(pix)}/Npix={int(pix)}.parquet"


def dataset_dir(root: Path) -> Path:
    """The directory holding a tree's partitions: ``dataset/``, or the root of an old tree."""
    dataset = root / "dataset"
    return dataset if dataset.is_dir() else root


def _replace(dest: Path, write: Callable[[Path], object]) -> None:
    """Write ``dest`` through a unique temporary file beside it, then rename it into place.

    A file that is replaced keeps its permissions, whatever the umask: the
    metadata of a tree that others read stays readable to them.
    """
    from .storage import durable_replace  # noqa: PLC0415 - storage imports nothing of ours

    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        write(tmp)
        if dest.exists():
            shutil.copymode(dest, tmp)
        durable_replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomic(text: str, dest: Path) -> None:
    """Replace ``dest`` with ``text``: a reader sees the old file or the new one."""
    _replace(dest, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def properties_text(props: Mapping[str, str]) -> str:
    """A properties mapping as ``key=value`` lines, sorted by key."""
    return "".join(f"{k}={props[k]}\n" for k in sorted(props))


@contextmanager
def reading_partitions(files: Sequence[Path]) -> Iterator[None]:
    """Name the damaged one of ``files`` when reading them fails in this context."""
    import polars as pl  # noqa: PLC0415
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    errors = (pl.exceptions.PolarsError, pa.ArrowException, OSError)
    try:
        yield
    except errors as exc:
        for file in files:
            try:
                pq.read_metadata(file)
            except errors:
                break
        else:
            if len(files) != 1:
                raise
            file = files[0]
        raise InputError(
            f"Could not read the HATS partition {file}: the file is damaged or incomplete "
            f"({str(exc).strip().splitlines()[0]})."
        ) from exc


def _pixel_parquet_files(path: Path) -> list[Path]:
    """The Parquet files of a partition: ``path`` itself, or those in its directory.

    Hidden files (macOS writes a ``._name`` beside each file it copies to a
    foreign disk) are not data.
    """
    if path.is_file():
        return [path]
    return sorted(f for f in path.glob("*.parquet") if not f.name.startswith("."))


@dataclass(frozen=True)
class _Partition:
    """One partition (a file or an ``Npix=N/`` directory): its files, their footers and schemas."""

    order: int
    pix: int
    path: Path
    files: tuple[Path, ...]
    footers: tuple[pq.FileMetaData, ...]
    schemas: tuple[pa.Schema, ...]

    @property
    def rows(self) -> int:
        return sum(int(f.num_rows) for f in self.footers)


def _read_partitions(pixels: Sequence[tuple[int, int, Path]]) -> list[_Partition]:
    """The footer and Arrow schema of every file of ``pixels``, each file opened once."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    out = []
    for order, pix, path in pixels:
        files = tuple(_pixel_parquet_files(path))
        footers, schemas = [], []
        for f in files:
            with pq.ParquetFile(f) as pf:
                footers.append(pf.metadata)
                schemas.append(pf.schema_arrow)
        out.append(_Partition(int(order), int(pix), path, files, tuple(footers), tuple(schemas)))
    return out


def _info_frame(base: Path, parts: Sequence[_Partition]) -> pl.DataFrame:
    import polars as pl  # noqa: PLC0415

    rows = [
        {
            "Norder": p.order,
            "Dir": hats_dir(p.pix),
            "Npix": p.pix,
            "Nfiles": len(p.files),
            "file_loc": p.path.relative_to(base).as_posix().removesuffix(".parquet"),
            "file_size": sum(f.stat().st_size for f in p.files),
            "count": p.rows,
        }
        for p in parts
        if p.files
    ]
    schema = {k: getattr(pl, v) for k, v in _INFO_SCHEMA.items()}
    return pl.DataFrame(rows, schema=schema).sort("Norder", "Npix")


def partition_info(root: Path, pixels: Sequence[tuple[int, int, Path]]) -> pl.DataFrame:
    """The ``partition_info`` rows of ``pixels``, from their footers and file sizes.

    ``file_loc`` is relative to :func:`dataset_dir` and has no ``.parquet``
    suffix; a partition without files has no row.
    """
    return _info_frame(dataset_dir(root), _read_partitions(pixels))


def _footer_without(file: Path, keys: Collection[bytes]) -> pq.FileMetaData:
    """The footer of ``file`` without its row groups and the key-value metadata ``keys``.

    pyarrow cannot edit a footer: polars, which wrote the file, writes an
    empty one with the same schema.
    """
    import polars as pl  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    from .io_utils import kept_units, schema_with_units  # noqa: PLC0415

    footer = pq.read_metadata(file)
    kept = {k: v for k, v in (footer.metadata or {}).items() if k not in {*keys, b"ARROW:schema"}}
    table = pl.scan_parquet(file, glob=False).head(0).collect()
    empty = io.BytesIO()
    table.write_parquet(
        empty,
        metadata={k.decode(): v.decode() for k, v in kept.items()},
        arrow_schema=schema_with_units(table.schema, kept_units(footer.schema.to_arrow_schema())),
    )
    return pq.read_metadata(empty)


def _write_footer_files(
    base: Path,
    parts: Sequence[_Partition],
    schema: pa.Schema | None = None,
    file_keys: Collection[str] = (),
) -> pa.Schema | None:
    """``_common_metadata`` and ``_metadata`` under ``base`` from the footers of ``parts``.

    Every file must have the first one's schema (Arrow and Parquet), or
    ``_metadata`` could not list its row groups: a file that differs raises,
    naming both. ``schema`` is used when there are no files. ``file_keys``
    are footer keys that describe one file (a Ray partition's bookkeeping):
    the tree files leave them out. Returns the schema written (``None`` with
    neither).
    """
    import pyarrow.parquet as pq  # noqa: PLC0415

    first: tuple[Path, Any, pa.Schema] | None = None
    footers = []
    for part in parts:
        for path, footer, arrow in zip(part.files, part.footers, part.schemas, strict=True):
            if first is None:
                first = (path, footer, arrow)
            elif not (footer.schema.equals(first[1].schema) and arrow.equals(first[2])):
                raise CrossMatchError(
                    f"HATS partition file {path} has a different schema from {first[0]}; "
                    "a HATS catalogue needs one schema in every file"
                )
            footer.set_file_path(path.relative_to(base).as_posix())
            footers.append(footer)
    if first is not None:
        schema = first[2]
    if schema is None:
        return None
    keys = {k.encode() for k in file_keys}
    if keys & set(schema.metadata or {}):  # pyarrow copies footer keys into the Arrow schema
        schema = schema.with_metadata(
            {k: v for k, v in (schema.metadata or {}).items() if k not in keys}
        )
    tree_schema = schema
    # An older format version would turn nanoseconds into microseconds.
    _replace(base / "_common_metadata", lambda t: pq.write_metadata(tree_schema, t, version="2.6"))
    if first is None:
        (base / "_metadata").unlink(missing_ok=True)
        return schema
    # The files' own footers, combined: their Parquet schema is kept as
    # written (a schema converted back from Arrow may not match theirs).
    if keys & set(first[1].metadata or {}):
        combined = _footer_without(first[0], keys)
    else:
        # Read again, so the footer counted in ``parts`` is untouched.
        combined = pq.read_metadata(first[0])
        combined.set_file_path(first[0].relative_to(base).as_posix())
        footers = footers[1:]
    for footer in footers:
        combined.append_row_groups(footer)
    _replace(base / "_metadata", combined.write_metadata_file)
    return schema


def write_dataset_metadata(root: Path, pixels: Sequence[tuple[int, int, Path]]) -> tuple[int, int]:
    """Write ``_common_metadata`` and ``_metadata`` of a tree's :func:`dataset_dir`.

    Reads only footers. Every file must have the first file's schema; a file
    that differs raises, naming both. Returns ``(rows, files)``.
    """
    parts = _read_partitions(pixels)
    if _write_footer_files(dataset_dir(root), parts) is None:
        raise CrossMatchError(f"No readable Parquet partitions under {root}")
    return sum(p.rows for p in parts), sum(len(p.files) for p in parts)


def _rewrite_with_a_row_group(path: Path) -> None:
    import pyarrow.parquet as pq  # noqa: PLC0415

    table = pq.read_table(path)

    def write(tmp: Path) -> None:
        pq.write_table(table, tmp)

    _replace(path, write)


def write_hats_metadata(
    out: Path,
    partitions: Sequence[tuple[int, int, int]],
    props: Mapping[str, str],
    *,
    schema: pa.Schema | None = None,
    file_keys: Collection[str] = (),
) -> dict[str, int]:
    """Write the metadata of a new tree whose partition files are on disk.

    ``partitions`` are ``(order, pixel, rows)``; each partition is one file,
    ``dataset/`` + :func:`partition_rel`, whose footer must hold ``rows``.
    ``props`` come from :func:`hats_properties`; the written properties add
    ``hats_nrows``, ``hats_max_depth``, ``hats_npix_suffix=.parquet`` and
    ``hats_version=v1.0``, and every column they name must be in the tree.
    ``schema`` is the tree's schema when it has no partition. ``file_keys``
    are partition-footer keys that describe one file; ``_common_metadata``
    and ``_metadata`` leave them out.

    Layout follows the HATS spec (and ``hats.io.validation`` strict mode):
    root ``hats.properties`` and ``partition_info.csv``; ``dataset/`` holds
    the pixel files, ``_common_metadata`` and ``_metadata`` (every
    partition's row-group footers). Older metadata a previous run left (a
    legacy ``properties``, a ``partition_info.parquet``) is removed, so no
    reader finds stale counts.

    Returns ``{"rows": total, "partitions": n}``.
    """

    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)
    cells = sorted((int(o), int(p)) for o, p, _ in partitions)
    if len(set(cells)) != len(cells):
        raise CrossMatchError(f"HATS tree {out} lists a partition twice")
    expected = {(int(o), int(p)): int(n) for o, p, n in partitions}
    parts = _read_partitions([(o, p, dataset / partition_rel(o, p)) for o, p in cells])
    for i, part in enumerate(parts):
        rel = partition_rel(part.order, part.pix)
        if not part.path.is_file():
            raise CrossMatchError(f"HATS partition {rel} is not a file under {dataset}")
        if part.rows != expected[(part.order, part.pix)]:
            raise CrossMatchError(
                f"HATS partition {rel} contains {part.rows} rows but expected "
                f"{expected[(part.order, part.pix)]}"
            )
        if part.footers[0].num_row_groups == 0:
            # Polars writes a zero-row frame with no row group, so `_metadata`
            # could not name the partition; pyarrow writes one empty row group.
            _rewrite_with_a_row_group(part.path)
            parts[i] = _read_partitions([(part.order, part.pix, part.path)])[0]
    written = _write_footer_files(dataset, parts, schema, file_keys)
    if written is not None:
        missing = [c for c in named_columns(props) if c not in written.names]
        if missing:
            raise CrossMatchError(
                f"HATS properties name column(s) {missing} that the tree at {out} does not have"
            )
    info = _info_frame(dataset, parts)
    for name in TREE_METADATA:
        if name not in ("hats.properties", "partition_info.csv"):
            (out / name).unlink(missing_ok=True)
    _replace(out / "partition_info.csv", info.write_csv)
    total = int(info["count"].sum()) if info.height else 0
    tree_props = dict(props)
    tree_props["hats_nrows"] = str(total)
    tree_props["hats_npix_suffix"] = ".parquet"
    tree_props["hats_version"] = "v1.0"
    tree_props["hats_max_depth"] = str(max((o for o, _ in cells), default=0))
    # HATS v1.0 names the file hats.properties; hats 0.12 reads no other name.
    write_text_atomic(properties_text(tree_props), out / "hats.properties")
    return {"rows": total, "partitions": info.height}
