"""Streaming conversion between FITS, Parquet, HATS and CSV catalogues.

``convert(src, dst)`` reads ``src`` in Arrow record batches and writes ``dst``
in the format its suffix names. Every pair of formats works in both
directions, and memory stays bounded by the batch size:

- **FITS** (``.fits``, ``.fit``, ``.fts``) is read by
  :func:`xmatcher.io_utils.read_fits_batches`: Torchfits streams the table
  (``TNULL`` integers become nulls), and Astropy reads it whole when Astropy
  serialized its masks or Torchfits rejects it. It is written by a streaming
  binary-table writer: one pass over the rows, with ``NAXIS2`` patched at the
  end. String widths and integer null values (``TNULL``) are needed up front,
  which costs one extra pass over the string and integer columns.
- **Parquet** is a file or a directory of Parquet files (a plain dataset),
  read and written with pyarrow.
- **HATS** (an output ending in ``.hats``, or any directory with a HATS
  ``properties`` file) is read partition by partition, in (order, pixel)
  order, from ``Npix=N.parquet`` files or ``Npix=N/`` directories. It is
  written in three passes:
  1. count rows per HEALPix cell at ``max_order``;
  2. choose an adaptive tiling (split cells holding more than ``max_rows``
     rows) and spill each batch's rows to their partition;
  3. write each partition sorted by ``_healpix_29``, then the metadata every
     xmatcher tree has (:func:`xmatcher.hats_properties.write_hats_metadata`:
     ``hats.properties``, ``partition_info.csv``, ``_metadata`` with every
     footer, ``_common_metadata``).
- **CSV** (``.csv``, ``.tsv``) is a convenience in both directions.

Reading a HATS tree drops its ``_healpix_29`` index column unless
``keep_healpix29=True``; writing one adds it, and records the coordinate
epoch of its positions (``hats_coordinate_epoch``): ``epoch``, or the one a
HATS source declares. Row order follows the source,
except that a HATS output is ordered spatially. An existing output is replaced
only once the new one is complete.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .astro_utils import JYEAR_PLAUSIBLE_RANGE, find_coord_columns
from .csv_input import CSV_SEPARATORS
from .exceptions import InputError, OptionError
from .hats_properties import (
    declared_epoch,
    hats_properties,
    partition_rel,
    reading_partitions,
    write_hats_metadata,
)
from .healpix import HEALPIX29, healpix29, wrapped_ra
from .inputs import check_units
from .io_utils import FITS_SUFFIXES, file_suffix, fits_units, output_path
from .sources import CatalogueSource

logger = logging.getLogger(__name__)
#: Partition size at which a HEALPix cell of a HATS output is split, and the deepest order.
HATS_SPLIT_ROWS = 1_000_000
HATS_MAX_ORDER = 10
#: Files of HATS trees and Parquet datasets besides the Parquet ones.
_TREE_FILES = {
    *("hats.properties", "properties", "collection.properties", "partition_info.csv"),
    *("_metadata", "_common_metadata", "_SUCCESS", "point_map.fits", "skymap.fits"),
    *("sync.json", "project.state", "resume.state", "run.jsonl", ".DS_Store"),
}


@dataclass
class ConvertReport:
    """What :func:`convert` wrote."""

    src_format: str
    dst_format: str
    rows: int
    columns: list[str]
    partitions: int = 0


# ---------------------------------------------------------------- formats


def detect_format(path: str | Path, *, output: bool = False) -> str:
    """``"fits"``, ``"parquet"``, ``"hats"`` or ``"csv"`` for a path.

    Outputs are named by suffix (``.hats`` for a HATS tree). Inputs may also
    be gzip-compressed FITS or CSV files, or directories: a HATS tree (with
    ``properties``) or a Parquet dataset.
    """
    p = Path(path)
    if output and p.suffix.lower() == ".gz":
        raise InputError(f"'{path}': outputs are not compressed; drop the .gz suffix.")
    suffix = file_suffix(p)
    if suffix in FITS_SUFFIXES:
        return "fits"
    if suffix == ".parquet":
        return "parquet"
    if suffix in CSV_SEPARATORS:
        return "csv"
    if suffix == ".hats":
        return "hats"
    if output:
        raise InputError(
            f"Cannot tell the format of the output '{path}': end its name in .parquet, .csv, "
            ".tsv, .fits or .hats."
        )
    if p.is_dir():
        from .io_utils import is_hats_dir

        if is_hats_dir(p):
            return "hats"
        if any(p.rglob("*.parquet")):
            return "parquet"
    raise InputError(
        f"Cannot tell the format of '{path}': use .fits, .parquet, .csv or .hats "
        "(or a HATS / Parquet directory as input)."
    )


# ---------------------------------------------------------------- readers

_Batches = Callable[..., Iterator[pa.RecordBatch]]


@dataclass
class _Source:
    """A re-iterable batch source.

    ``batches()`` restarts from the first row; ``batches(names)`` reads only
    the columns ``names``.
    """

    fmt: str
    schema: pa.Schema
    batches: _Batches
    #: The properties of a HATS source (empty for the other formats).
    props: Mapping[str, str] = dataclasses.field(default_factory=dict)


def _hats_partition_files(root: Path) -> list[Path]:
    """Every data file of a HATS tree, in (order, pixel) order."""
    from .hats_native import _pixel_parquet_files, list_hats_pixels

    return [f for _, _, path in sorted(list_hats_pixels(root)) for f in _pixel_parquet_files(path)]


def _parquet_dataset(src: Path, files: str | list[str], **options: Any) -> ds.Dataset:
    try:
        return ds.dataset(files, format="parquet", **options)
    except (pa.ArrowException, OSError) as exc:
        raise InputError(f"Could not read the Parquet input {src}: {exc}") from exc


def _parquet_directory(src: Path, batch_rows: int) -> tuple[pa.Schema, _Batches]:
    """The schema and rows of a directory of Parquet files, with every column any file has.

    A column a file lacks is null for its rows, and one the files store in
    different numeric types takes the wider.  The keys of a hive layout
    (``survey=ps1/part0.parquet``) are columns too, except a HATS tree's.
    """
    files = [
        str(file)
        for file in sorted(src.rglob("*.parquet"))
        if not any(part.startswith((".", "_")) for part in file.relative_to(src).parts)
    ]
    dataset = _parquet_dataset(src, files, partitioning="hive", partition_base_dir=str(src))
    fragments = list(dataset.get_fragments())
    schemas = [fragment.physical_schema for fragment in fragments]
    own = {name for schema in schemas for name in schema.names}
    keys = [f for f in dataset.schema if f.name not in own | {"Norder", "Dir", "Npix"}]
    try:
        unified = pa.unify_schemas([*schemas, pa.schema(keys)], promote_options="permissive")
    except pa.ArrowException as exc:
        raise InputError(
            f"The Parquet files of {src} do not agree on their column types: {exc}"
        ) from exc

    def batches(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
        wanted = pa.schema([unified.field(name) for name in names or unified.names])
        for fragment, schema in zip(fragments, schemas, strict=True):
            values = ds.get_partition_keys(fragment.partition_expression)
            present = [name for name in wanted.names if name in schema.names]
            for batch in fragment.to_batches(schema=schema, columns=present, batch_size=batch_rows):
                arrays = [
                    batch.column(f.name).cast(f.type)
                    if f.name in present
                    else pa.repeat(pa.scalar(values.get(f.name), f.type), batch.num_rows)
                    for f in wanted
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=wanted)

    return unified, batches


def _open_source(
    src: Path,
    fmt: str,
    *,
    columns: Sequence[str] | None,
    batch_rows: int,
    hdu: int | str | None,
    keep_healpix29: bool,
) -> _Source:
    cols = list(columns) if columns else None
    if fmt == "fits":
        from .io_utils import read_fits_batches

        schema, fits_batches = read_fits_batches(src, hdu=hdu, columns=cols, batch_rows=batch_rows)
        return _Source("fits", schema, fits_batches)
    if fmt == "parquet":
        if src.is_dir():
            full, read = _parquet_directory(src, batch_rows)
        else:
            dataset = _parquet_dataset(src, str(src))
            full = dataset.schema

            def read(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
                yield from dataset.to_batches(columns=names, batch_size=batch_rows)

        missing = [c for c in cols or [] if c not in full.names]
        if missing:
            raise InputError(f"Columns {missing} are not in the Parquet input {src}.")
        schema = full if cols is None else pa.schema([full.field(c) for c in cols])

        def parquet_batches(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            yield from read(list(names or schema.names))

        return _Source("parquet", schema, parquet_batches)
    if fmt == "hats":
        from .hats_native import _empty_hats_metadata, _read_properties
        from .io_utils import resolve_local_hats_root

        root = resolve_local_hats_root(src)
        from .community import assert_sync_complete

        assert_sync_complete(root)
        props = _read_properties(root)
        files = _hats_partition_files(root)
        with reading_partitions(files[:1]):
            schema = pq.read_schema(files[0] if files else _empty_hats_metadata(root))
        # Hive columns are not data; the spatial index is dropped unless asked.
        drop = {"Norder", "Dir", "Npix"} | (set() if keep_healpix29 else {HEALPIX29})
        names = cols if cols is not None else [n for n in schema.names if n not in drop]
        missing = [c for c in names if c not in schema.names]
        if missing:
            raise InputError(f"Columns {missing} are not in the HATS catalogue {root}.")
        known = set(schema.names) | drop | {HEALPIX29}
        schema = pa.schema([schema.field(n) for n in names])

        def hats_batches(subset: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            wanted = pa.schema([schema.field(name) for name in subset or names])
            for f in files:
                with reading_partitions([f]):
                    part = pq.ParquetFile(f)
                    found = part.schema_arrow
                    if problem := _partition_problem(
                        found, wanted, set(found.names) - known if cols is None else set()
                    ):
                        raise InputError(
                            f"{f.relative_to(root)} differs from the first partition of the HATS "
                            f"catalogue {root}: {problem}. 'xmatcher qa-hats' lists every such file."
                        )
                    for batch in part.iter_batches(batch_size=batch_rows, columns=wanted.names):
                        yield _conform(batch, wanted)

        return _Source("hats", schema, hats_batches, props)
    if fmt == "csv":
        from .csv_input import csv_batches, scan_csv

        header = scan_csv(src).collect_schema()
        missing = [c for c in cols or [] if c not in header]
        if missing:
            raise InputError(f"Columns {missing} are not in the CSV input {src}.")
        kept = cols if cols is not None else header.names()
        schema = pl.DataFrame(schema={name: header[name] for name in kept}).to_arrow().schema

        def arrow_batches(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            for frame in csv_batches(src, list(names or kept), batch_rows):
                yield from frame.to_arrow().to_batches()

        return _Source("csv", schema, arrow_batches)
    raise InputError(f"Unsupported input format {fmt!r}.")


def _partition_problem(found: pa.Schema, wanted: pa.Schema, extra: set[str]) -> str | None:
    """Why a partition file cannot be read with the columns ``wanted``, if it cannot."""
    if missing := [name for name in wanted.names if name not in found.names]:
        return f"it lacks the columns {missing}"
    if extra:
        return f"only it has the columns {sorted(extra)}"
    for field in wanted:
        t = found.field(field.name).type
        # The one cast that Arrow does without an error when it loses digits.
        if (
            pa.types.is_floating(t)
            and pa.types.is_floating(field.type)
            and t.bit_width > field.type.bit_width
        ):
            return f"its column {field.name!r} is {t}, not {field.type}"
    return None


def _conform(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
    """Cast a batch to the source's first schema (null-typed batches, int widths)."""
    if batch.schema.equals(schema, check_metadata=False):
        return batch
    arrays = [batch.column(n).cast(schema.field(n).type) for n in schema.names]
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _as_text(t: pa.DataType) -> bool:
    """True for the types FITS and CSV outputs hold as strings."""
    return (
        pa.types.is_dictionary(t)
        or pa.types.is_null(t)
        or pa.types.is_date(t)
        or pa.types.is_time(t)
        or pa.types.is_timestamp(t)
        or pa.types.is_string_view(t)
    )


def _text(col: pa.Array) -> pa.Array:
    """A column of :func:`_as_text` types as strings (ISO 8601, times in UTC)."""
    if pa.types.is_timestamp(col.type):
        col = pc.strftime(col.cast(pa.timestamp(col.type.unit)), format="%Y-%m-%dT%H:%M:%S")
    return col.cast(pa.string())


def _with_text(source: _Source) -> _Source:
    """``source`` with its dates, times and categoricals as strings."""
    names = {f.name for f in source.schema if _as_text(f.type)}
    if not names:
        return source

    def batches(subset: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
        for batch in source.batches(subset):
            yield pa.RecordBatch.from_arrays(
                [
                    _text(col) if name in names else col
                    for name, col in zip(batch.schema.names, batch.columns, strict=True)
                ],
                schema=pa.schema([_text_field(f) if f.name in names else f for f in batch.schema]),
            )

    fields = [_text_field(f) if f.name in names else f for f in source.schema]
    return _Source(source.fmt, pa.schema(fields), batches, source.props)


def _text_field(field: pa.Field) -> pa.Field:
    return pa.field(field.name, pa.string(), metadata=field.metadata)


def format_problem(fmt: str, schema: pa.Schema) -> str | None:
    """Why a file of format ``fmt`` cannot hold ``schema``, if it cannot."""
    if fmt == "fits":
        return _fits_problem(schema)
    for field in schema if fmt == "csv" else ():
        t = field.type
        if (
            pa.types.is_nested(t)
            or pa.types.is_binary(t)
            or pa.types.is_large_binary(t)
            or pa.types.is_binary_view(t)
            or pa.types.is_duration(t)
        ):
            return (
                f"CSV cannot hold column {field.name!r} of type {field.type}; drop the column "
                "or write Parquet."
            )
    return None


# ------------------------------------------------------------ FITS writer

_FITS_BLOCK = 2880


def _card(key: str, value: Any = None, comment: str = "") -> bytes:
    if value is None:
        text = key.ljust(80)
    else:
        if isinstance(value, bool):
            v = ("T" if value else "F").rjust(20)
        elif isinstance(value, int):
            v = str(value).rjust(20)
        elif isinstance(value, float):
            v = repr(value).upper().rjust(20)
        else:
            s = str(value).replace("'", "''")
            v = f"'{s.ljust(8)}'".ljust(20)
        text = f"{key.ljust(8)}= {v}" + (f" / {comment}" if comment else "")
    if len(text) > 80:
        raise InputError(f"FITS card too long for {key}: {text!r}")
    return text.ljust(80).encode("ascii")


def _pad(data: bytes, fill: bytes) -> bytes:
    return data + fill * ((-len(data)) % _FITS_BLOCK)


# (TFORM code, numpy big-endian dtype, TZERO or None)
_FITS_TYPES: dict[pa.DataType, tuple[str, str, int | None]] = {
    pa.bool_(): ("L", "S1", None),
    pa.uint8(): ("B", ">u1", None),
    pa.int8(): ("B", ">u1", -128),
    pa.int16(): ("I", ">i2", None),
    pa.uint16(): ("I", ">i2", 2**15),
    pa.int32(): ("J", ">i4", None),
    pa.uint32(): ("J", ">i4", 2**31),
    pa.int64(): ("K", ">i8", None),
    pa.uint64(): ("K", ">i8", 2**63),
    pa.float32(): ("E", ">f4", None),
    pa.float64(): ("D", ">f8", None),
}


#: The type an integer column with nulls is stored in: FITS readers do not
#: combine a null value (TNULL) with the offset (TZERO) of these types.
_FITS_NULLABLE: dict[pa.DataType, pa.DataType] = {
    pa.int8(): pa.int16(),
    pa.uint16(): pa.int32(),
    pa.uint32(): pa.int64(),
    pa.uint64(): pa.int64(),
}
#: Most columns of a FITS table (TFIELDS), and characters of a header string.
_FITS_MAX_COLUMNS = 999
_FITS_MAX_TEXT = 68


def _is_string(t: pa.DataType) -> bool:
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def _element_type(t: pa.DataType) -> tuple[pa.DataType, int]:
    """The element type and count of a column type (a scalar is one element)."""
    return (t.value_type, t.list_size) if pa.types.is_fixed_size_list(t) else (t, 1)


def _elements(col: pa.Array) -> pa.Array:
    """A column's elements in row order; a null array is an array of nulls."""
    if not pa.types.is_fixed_size_list(col.type):
        return col
    size = col.type.list_size
    flat = col.values.slice(col.offset * size, len(col) * size)
    if col.null_count:
        present = np.repeat(col.is_valid().to_numpy(zero_copy_only=False), size)
        flat = pc.if_else(pa.array(present), flat, pa.scalar(None, flat.type))
    return flat


def _header_text(text: str) -> bool:
    """True when a FITS header string can hold ``text``."""
    return len(text.replace("'", "''")) <= _FITS_MAX_TEXT and text.isascii() and text.isprintable()


def _fits_problem(schema: pa.Schema) -> str | None:
    """Why a FITS table cannot hold ``schema``, if it cannot."""
    if len(schema) > _FITS_MAX_COLUMNS:
        return (
            f"A FITS table holds at most {_FITS_MAX_COLUMNS} columns and this one has "
            f"{len(schema)}; select fewer columns or write Parquet."
        )
    for field in schema:
        if not field.name.strip() or not _header_text(field.name):
            return (
                f"FITS cannot hold the column name {field.name!r} (1 to {_FITS_MAX_TEXT} "
                "printable ASCII characters); rename the column or write Parquet."
            )
        element, _ = _element_type(field.type)
        if not (_is_string(element) or element in _FITS_TYPES or _as_text(field.type)):
            return (
                f"FITS cannot hold column {field.name!r} of type {field.type}; drop the column "
                "or write Parquet."
            )
    return None


@dataclass(frozen=True)
class _FitsColumn:
    """One column of a FITS binary table, as :class:`_FitsTableWriter` stores it."""

    name: str
    #: Arrow type of the elements, after widening (:data:`_FITS_NULLABLE`).
    element: pa.DataType
    repeat: int
    code: str
    #: Big-endian NumPy type of one stored element.
    dtype: str
    #: TZERO, and TNULL in physical units (``None`` without).
    zero: int | None = None
    null: int | None = None
    unit: str | None = None
    #: TDIM: the shape of a multi-dimensional array.
    dim: str | None = None

    @property
    def width(self) -> int:
        return np.dtype(self.dtype).itemsize

    @property
    def form(self) -> str:
        return f"{self.repeat * (self.width if self.code == 'A' else 1)}{self.code}"

    def stored(self, col: pa.Array) -> np.ndarray:
        """The elements of ``col`` in their stored type."""
        col = _elements(col)
        if self.code == "A":
            enc = [x.encode("utf-8") for x in col.fill_null("").to_pylist()]
            if any(len(e) > self.width for e in enc):
                raise InputError(
                    f"Column {self.name!r} has strings longer than its FITS width {self.width}."
                )
            return np.array(enc, dtype=self.dtype)
        if self.code == "L":
            flags = [b"\0" if x is None else (b"T" if x else b"F") for x in col.to_pylist()]
            return np.array(flags, dtype=self.dtype)
        if self.code in "ED":
            return col.fill_null(math.nan).to_numpy(zero_copy_only=False)
        if col.null_count:
            col = col.cast(self.element).fill_null(pa.scalar(self.null, self.element))
        values = col.to_numpy(zero_copy_only=False)
        # Stored = physical - TZERO, in the signed (or unsigned byte) storage type.
        if self.zero == 2**63:
            return (values.astype(np.uint64) ^ np.uint64(1 << 63)).view(np.int64)
        if self.zero is not None:
            return values.astype(np.int64) - self.zero
        return values


class _FitsTableWriter:
    """Streaming FITS binary-table writer (primary HDU + one BINTABLE)."""

    def __init__(self, path: Path, columns: Sequence[_FitsColumn], extname: str):
        self.path = path
        self.columns = list(columns)
        self.rows = 0
        cards = [
            _card("XTENSION", "BINTABLE", "binary table extension"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
        ]
        body: list[bytes] = []
        for i, column in enumerate(self.columns, start=1):
            body.append(_card(f"TTYPE{i}", column.name))
            body.append(_card(f"TFORM{i}", column.form))
            if column.zero is not None:
                body.append(_card(f"TSCAL{i}", 1))
                body.append(_card(f"TZERO{i}", column.zero))
            if column.null is not None:
                body.append(_card(f"TNULL{i}", column.null))
            if column.unit is not None:
                body.append(_card(f"TUNIT{i}", column.unit))
            if column.dim is not None:
                body.append(_card(f"TDIM{i}", column.dim))
        self.row_bytes = sum(column.repeat * column.width for column in self.columns)
        cards.append(_card("NAXIS1", self.row_bytes, "bytes per row"))
        self._naxis2_card = len(cards)
        cards.append(_card("NAXIS2", 0, "rows"))
        cards += [_card("PCOUNT", 0), _card("GCOUNT", 1), _card("TFIELDS", len(self.columns))]
        cards += body
        cards += [_card("EXTNAME", extname), _card("END")]
        primary = _pad(
            b"".join(
                [
                    _card("SIMPLE", True),
                    _card("BITPIX", 8),
                    _card("NAXIS", 0),
                    _card("EXTEND", True),
                    _card("END"),
                ]
            ),
            b" ",
        )
        # Held open across write() calls; close() patches NAXIS2 and closes it.
        self.fh = open(path, "wb")  # noqa: SIM115
        self.fh.write(primary)
        self._header_at = self.fh.tell()
        self.fh.write(_pad(b"".join(cards), b" "))

    def write(self, batch: pa.RecordBatch) -> None:
        n = batch.num_rows
        if n == 0:
            return
        layout = [
            (f"f{i}", c.dtype if c.repeat == 1 else (c.dtype, (c.repeat,)))
            for i, c in enumerate(self.columns)
        ]
        rec = np.zeros(n, dtype=layout)
        for i, column in enumerate(self.columns):
            values = column.stored(batch.column(column.name))
            rec[f"f{i}"] = values if column.repeat == 1 else values.reshape(n, column.repeat)
        self.fh.write(rec.tobytes())
        self.rows += n

    def close(self) -> None:
        nbytes = self.rows * self.row_bytes
        self.fh.write(b"\0" * ((-nbytes) % _FITS_BLOCK))
        self.fh.seek(self._header_at + 80 * self._naxis2_card)
        self.fh.write(_card("NAXIS2", self.rows, "rows"))
        self.fh.close()


# ------------------------------------------------------------ HATS writer


def _radec(batch: pa.RecordBatch, ra: str, dec: str) -> tuple[np.ndarray, np.ndarray]:
    columns = batch.column(ra), batch.column(dec)
    # A HATS tree stores its positions as numbers: text is refused even when it spells some.
    if not all(pa.types.is_integer(c.type) or pa.types.is_floating(c.type) for c in columns):
        raise InputError(
            f"The coordinates ({ra}, {dec}) are not numbers in decimal degrees but "
            f"{columns[0].type} and {columns[1].type}; convert sexagesimal text first, e.g. "
            "with astropy.coordinates.SkyCoord."
        )
    r, d = (c.cast(pa.float64()).to_numpy(zero_copy_only=False) for c in columns)
    bad = ~(np.isfinite(r) & np.isfinite(d) & (np.abs(d) <= 90.0))
    if bad.any():
        raise InputError(
            f"{int(bad.sum())} rows have missing or invalid coordinates ({ra}, {dec}); "
            "a HATS catalogue needs a position for every row. Filter them first."
        )
    return r, d


def _tiling(counts: dict[int, int], max_order: int, max_rows: int) -> list[tuple[int, int]]:
    """Adaptive (order, pixel) leaves covering every non-empty cell at ``max_order``."""
    cells = np.array(sorted(counts), dtype=np.int64)
    cum = np.concatenate(([0], np.cumsum([counts[c] for c in cells])))
    leaves: list[tuple[int, int]] = []
    stack = [(0, p) for p in range(11, -1, -1)]
    while stack:
        order, pix = stack.pop()
        shift = 2 * (max_order - order)
        lo, hi = np.searchsorted(cells, [pix << shift, (pix + 1) << shift])
        n = int(cum[hi] - cum[lo])
        if n == 0:
            continue
        if n <= max_rows or order >= max_order:
            leaves.append((order, pix))
            continue
        stack.extend((order + 1, 4 * pix + k) for k in range(3, -1, -1))
    return leaves


def _write_hats(
    source: _Source,
    out: Path,
    *,
    ra: str,
    dec: str,
    max_rows: int,
    max_order: int,
    spill_rows: int,
    name: str,
    epoch: float | None,
) -> tuple[int, int]:
    """Write ``source`` as a HATS tree at ``out``; ``epoch`` is its positions' Julian year.

    Without ``epoch``, a HATS source's declared epoch is kept (one that is
    not a Julian year is copied as written); other sources record none.
    """
    import pyarrow.ipc as ipc

    if not 0 <= max_order <= 29:
        raise InputError("max_order must lie in [0, 29]")
    if HEALPIX29 in source.schema.names:
        inner = source.batches

        def without_index() -> Iterator[pa.RecordBatch]:
            for x in inner():
                yield x.drop_columns([HEALPIX29])

        source = _Source(
            source.fmt,
            pa.schema([f for f in source.schema if f.name != HEALPIX29]),
            without_index,
            source.props,
        )

    def indexed() -> Iterator[tuple[pa.RecordBatch, np.ndarray]]:
        """Each batch as it is stored, its RA in [0, 360), and the order-29 cells of its rows.

        The cells are those of the stored positions: wrapping a 32-bit RA rounds it, which
        can move a row to the next cell.
        """
        index = source.schema.get_field_index(ra)
        field = source.schema.field(index)
        for batch in source.batches():
            if batch.num_rows == 0:
                continue
            batch = _conform(batch, source.schema)
            r, d = _radec(batch, ra, dec)
            values = batch.column(index).to_numpy(zero_copy_only=False)
            if (wrapped := wrapped_ra(values)) is not values:
                batch = batch.set_column(index, field, pa.array(wrapped, type=field.type))
                r = wrapped.astype(np.float64)
            yield batch, healpix29(r, d)

    shift29 = 2 * (29 - max_order)
    # Pass 1: rows per cell at max_order.
    counts: dict[int, int] = {}
    for _, h29 in indexed():
        cells, n = np.unique(h29 >> shift29, return_counts=True)
        for c, k in zip(cells.tolist(), n.tolist(), strict=True):
            counts[c] = counts.get(c, 0) + k
    leaves = _tiling(counts, max_order, max_rows)
    starts = np.array([p << (2 * (max_order - o)) for o, p in leaves], dtype=np.int64)
    order_idx = np.argsort(starts)
    starts = starts[order_idx]
    leaves = [leaves[i] for i in order_idx]
    out_schema = source.schema.append(pa.field(HEALPIX29, pa.int64()))
    dataset = out / "dataset"
    dataset.mkdir(parents=True)
    spill = Path(tempfile.mkdtemp(prefix=".spill-", dir=out))
    try:
        # Pass 2: route rows to their leaf, spilling to Arrow IPC streams (the file format
        # refuses a categorical column whose batches have different categories).
        buffers: dict[int, list[pa.RecordBatch]] = {}
        buffered = 0
        nflush = 0

        def flush() -> None:
            nonlocal buffered, nflush
            for leaf, parts in buffers.items():
                with ipc.new_stream(spill / f"{leaf}.{nflush}.arrow", out_schema) as w:
                    for part in parts:
                        w.write_batch(part)
            buffers.clear()
            buffered = 0
            nflush += 1

        for batch, h29 in indexed():
            leaf = np.searchsorted(starts, h29 >> shift29, side="right") - 1
            full = pa.RecordBatch.from_arrays(
                [*batch.columns, pa.array(h29, pa.int64())], schema=out_schema
            )
            perm = np.argsort(leaf, kind="stable")
            bounds = np.flatnonzero(np.diff(leaf[perm])) + 1
            for chunk in np.split(perm, bounds):
                lf = int(leaf[chunk[0]])
                buffers.setdefault(lf, []).append(full.take(pa.array(chunk)))
            buffered += batch.num_rows
            if buffered >= spill_rows:
                flush()
        # Pass 3: one sorted Parquet file per leaf, then the metadata.
        info: list[tuple[int, int, int]] = []
        total = 0
        for i, (order, pix) in enumerate(leaves):
            parts = list(buffers.get(i, []))
            for f in sorted(spill.glob(f"{i}.*.arrow"), key=lambda q: int(q.suffixes[0][1:])):
                with pa.OSFile(str(f)) as stream, ipc.open_stream(stream) as r:
                    parts.extend(r)
            table = pa.Table.from_batches(parts, schema=out_schema)
            table = table.take(pc.sort_indices(table, [(HEALPIX29, "ascending")]))
            dest = dataset / partition_rel(order, pix)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, dest)
            info.append((order, pix, table.num_rows))
            total += table.num_rows
    finally:
        shutil.rmtree(spill, ignore_errors=True)
    inherited, foreign = declared_epoch(source.props)
    props = hats_properties(
        name=name,
        ra_column=ra,
        dec_column=dec,
        epoch=epoch if epoch is not None else inherited,
        healpix_column=HEALPIX29,
    )
    if epoch is None:
        props.update(foreign)
    props["hats_max_rows"] = str(max_rows)
    write_hats_metadata(out, info, props, schema=out_schema)
    return total, len(info)


# ---------------------------------------------------------------- driver


def _kept_units(schema: pa.Schema) -> dict[str, str]:
    """The FITS units (``TUNIT``) kept with the columns of a table converted from FITS."""
    units = {f.name: (f.metadata or {}).get(b"fits_tunit", b"").decode() for f in schema}
    return {name: unit for name, unit in units.items() if unit}


def _position_columns(source: _Source, ra: str | None, dec: str | None) -> tuple[str, str]:
    """The RA and Dec columns of a HATS output: the given ones, else the source's own."""
    names = source.schema.names
    for given in (ra, dec):
        if given and given not in names:
            raise InputError(f"There is no column {given!r} in the source.")
    if not (ra and dec):
        declared = source.props.get("hats_col_ra"), source.props.get("hats_col_dec")
        found = declared if set(declared) <= set(names) else find_coord_columns(names)
        ra, dec = ra or found[0], dec or found[1]
    if not (ra and dec):
        raise InputError(
            "No RA/Dec columns recognised for the HATS output; name them with ra_column and "
            f"dec_column. The source has: {', '.join(names)}."
        )
    return ra, dec


def _fits_columns(source: _Source) -> list[_FitsColumn]:
    """The stored form of every column of a FITS output, in one pass over the source.

    A string column takes its width from the ``TFORM`` of a FITS source, else from its
    longest value (a Parquet file made from FITS keeps the ``TFORM``, but its rows may
    have changed since).  An integer column gets a null value (``TNULL``) only when
    it holds nulls: its type's minimum, or its maximum, whichever no value
    uses, so a real value is never read back as null; the types stored with an
    offset are widened first (:data:`_FITS_NULLABLE`).
    """
    widths: dict[str, int] = {}
    ranges: dict[str, tuple[bool, int | None, int | None]] = {}  # has nulls, min, max
    pending: list[str] = []
    for field in source.schema:
        element, _ = _element_type(field.type)
        form = (field.metadata or {}).get(b"fits_tform", b"").decode()
        if _is_string(element):
            if source.fmt == "fits" and element == field.type and form.endswith("A"):
                widths[field.name] = int(form[:-1] or 1)
            else:
                pending.append(field.name)
        elif pa.types.is_integer(element):
            pending.append(field.name)
    for batch in source.batches(pending) if pending else ():
        for name in pending:
            col = _elements(batch.column(name))
            if _is_string(col.type):
                longest = pc.max(pc.binary_length(col)).as_py()
                widths[name] = max(widths.get(name, 1), longest or 1)
            elif pa.types.is_integer(col.type):
                nulls, low, high = ranges.get(name, (False, None, None))
                found = [v for v in pc.min_max(col).as_py().values() if v is not None]
                ranges[name] = (
                    nulls or col.null_count > 0,
                    min([*found, *([] if low is None else [low])], default=None),
                    max([*found, *([] if high is None else [high])], default=None),
                )
            else:  # a batch without a value has no type of its own
                ranges[name] = (True, *ranges.get(name, (True, None, None))[1:])
    return [
        _fits_column(field, widths.get(field.name, 1), *ranges.get(field.name, (False, None, None)))
        for field in source.schema
    ]


def _fits_column(
    field: pa.Field, width: int, nulls: bool, low: int | None, high: int | None
) -> _FitsColumn:
    """The stored form of one column, given its string width or integer values."""
    element, repeat = _element_type(field.type)
    metadata = field.metadata or {}
    unit = (metadata.get(b"unit") or metadata.get(b"fits_tunit") or b"").decode() or None
    if unit is not None and not _header_text(unit):
        logger.warning("The unit %r of column %r cannot be written to FITS.", unit, field.name)
        unit = None
    if _is_string(element):
        dim = f"({width},{repeat})" if repeat != 1 else None
        return _FitsColumn(field.name, element, repeat, "A", f"S{width}", unit=unit, dim=dim)
    dim = metadata.get(b"fits_tdim", b"").decode()
    shape = [int(n) for n in dim.strip("()").split(",") if n.strip().isdigit()]
    null = None
    if nulls:
        element = _FITS_NULLABLE.get(element, element)
        info = np.iinfo(element.to_pandas_dtype())
        if high is not None and high > info.max:
            raise InputError(
                f"Column {field.name!r} holds nulls and values above {info.max}, for which FITS "
                "has no integer type. Fill its nulls, cast it to a float or a string, or write "
                "Parquet instead."
            )
        if low is None or low > info.min:
            null = int(info.min)
        elif high is not None and high < info.max:
            null = int(info.max)
        else:
            raise InputError(
                f"Column {field.name!r} holds nulls and uses both the smallest and the largest "
                f"{element} value, so FITS has no free null value (TNULL) for it. Fill its "
                "nulls, cast it to a wider integer or a float, or write Parquet instead."
            )
    code, dtype, zero = _FITS_TYPES[element]
    return _FitsColumn(
        field.name,
        element,
        repeat,
        code,
        dtype,
        zero,
        null,
        unit,
        dim if len(shape) > 1 and math.prod(shape) == repeat else None,
    )


def _other_file(path: Path) -> Path | None:
    """A file under the directory ``path`` that no HATS tree or Parquet dataset has."""
    if not path.is_dir() or path.is_symlink():
        return None
    for file in path.rglob("*"):
        if not (file.is_dir() or file.suffix in (".parquet", ".crc") or file.name in _TREE_FILES):
            return file.relative_to(path)
    return None


def _publish(tmp: Path, dst: Path) -> None:
    """Move a finished output into place, replacing ``dst`` only now.

    A file replaces a file by one durable rename. Otherwise (a HATS tree, or
    a directory replaced by a file) the old output is moved aside first, and
    moved back if the new one cannot take its place.
    """
    from .storage import durable_replace

    if tmp.is_file() and not (dst.is_dir() and not dst.is_symlink()):
        durable_replace(tmp, dst)
        return
    if not dst.exists() and not dst.is_symlink():
        os.replace(tmp, dst)
        return
    aside = dst.with_name(f".{dst.name}.{os.getpid()}.old")
    os.replace(dst, aside)
    try:
        os.replace(tmp, dst)
    except BaseException:
        os.replace(aside, dst)
        raise
    if aside.is_dir() and not aside.is_symlink():
        shutil.rmtree(aside)
    else:
        aside.unlink()


def convert(
    src: str | Path,
    dst: str | Path,
    *,
    columns: Sequence[str] | None = None,
    hdu: int | str | None = None,
    ra_column: str | None = None,
    dec_column: str | None = None,
    hats_split_rows: int = HATS_SPLIT_ROWS,
    hats_max_order: int = HATS_MAX_ORDER,
    keep_healpix29: bool = False,
    batch_rows: int = 262_144,
    spill_rows: int = 4_000_000,
    overwrite: bool = False,
    epoch: float | None = None,
) -> ConvertReport:
    """Convert a catalogue between FITS, Parquet, HATS and CSV (see module docs).

    ``columns`` selects (and orders) the columns; ``hdu`` names the FITS
    table HDU (default: the file's only table). For a HATS output, ``ra_column``/``dec_column``
    default to the source's HATS columns or the one obvious name, and
    ``epoch`` (a Julian year) is the coordinate epoch of the positions,
    recorded as ``hats_coordinate_epoch``; without it a HATS source's
    declared epoch is kept and other sources record none. A HATS source that
    declares another epoch, or an ``epoch`` with another output format, is
    an error.
    ``hats_split_rows`` is the partition size at which a HEALPix cell is split,
    down to ``hats_max_order``. ``batch_rows`` bounds the rows in memory per
    batch; ``spill_rows`` bounds the rows buffered before a HATS spill.
    ``overwrite`` replaces an existing output, once the new one is complete:
    a failed conversion leaves the old output in place. A directory that holds
    files other than a catalogue's is never replaced.
    """
    for name, value, low in (
        ("hats_split_rows", hats_split_rows, 1),
        ("hats_max_order", hats_max_order, 0),
        ("batch_rows", batch_rows, 1),
        ("spill_rows", spill_rows, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise OptionError(f"{name} must be an integer >= {low}; got {value!r}.")
    if hats_max_order > 29:
        raise OptionError(f"hats_max_order must be at most 29; got {hats_max_order}.")
    if epoch is not None:
        if isinstance(epoch, bool) or not isinstance(epoch, int | float):
            raise OptionError(f"epoch must be a Julian year; got {epoch!r}.")
        if not math.isfinite(epoch):
            raise OptionError(f"epoch must be finite; got {epoch!r}.")
        first, last = JYEAR_PLAUSIBLE_RANGE
        if not first <= epoch <= last:
            raise OptionError(
                f"epoch must be a Julian year in {first:g}-{last:g}, such as 2016.0; got {epoch!r}."
            )
    src_p, dst_p = Path(src).expanduser(), output_path(dst)
    if not src_p.exists():
        raise InputError(f"Input '{src}' does not exist.")
    src_fmt = detect_format(src_p)
    dst_fmt = detect_format(dst_p, output=True)
    if epoch is not None and dst_fmt != "hats":
        raise OptionError(
            f"epoch is recorded only in a HATS output; '{dst}' is {dst_fmt}. Keep the epoch "
            "in a column, or write a .hats output."
        )
    for given, wanted, side, path, fmt in (
        ({f"hdu={hdu!r}": hdu is not None}, "fits", "input", src, src_fmt),
        ({"keep_healpix29": keep_healpix29}, "hats", "input", src, src_fmt),
        (
            {
                "ra_column": ra_column is not None,
                "dec_column": dec_column is not None,
                "hats_split_rows": hats_split_rows != HATS_SPLIT_ROWS,
                "hats_max_order": hats_max_order != HATS_MAX_ORDER,
            },
            "hats",
            "output",
            dst,
            dst_fmt,
        ),
    ):
        names = [name for name, is_given in given.items() if is_given]
        if names and fmt != wanted:
            raise OptionError(
                f"{names[0]} is an option of a {wanted.upper()} {side}, and '{path}' is {fmt}."
            )
    if (
        src_fmt == "parquet"
        and dst_fmt in ("parquet", "hats")
        and src_p.is_dir()
        and src_p.resolve() in dst_p.resolve().parents
    ):
        raise InputError(
            f"Output '{dst}' is inside the input directory '{src}', whose Parquet files are all "
            "read as one catalogue; write it elsewhere."
        )
    if dst_p.exists() or dst_p.is_symlink():
        if not overwrite:
            raise InputError(f"Output '{dst}' exists; pass overwrite=True to replace it.")
        if dst_p.resolve() == src_p.resolve():
            raise InputError("Input and output are the same path.")
        if not dst_p.is_symlink() and dst_p.resolve() in src_p.resolve().parents:
            raise InputError(
                f"Input '{src}' is inside the output directory '{dst}', which would be replaced; "
                "choose another output."
            )
        if other := _other_file(dst_p):
            raise InputError(
                f"Output directory '{dst}' also holds '{other}', which is not part of a "
                "catalogue; move it, or choose another output."
            )
    # The old output stays until the new one is complete (_publish).
    source = _open_source(
        src_p,
        src_fmt,
        columns=columns,
        batch_rows=batch_rows,
        hdu=hdu,
        keep_healpix29=keep_healpix29,
    )
    names = list(source.schema.names)
    if problem := format_problem(dst_fmt, source.schema):
        raise InputError(problem)
    if dst_fmt in ("fits", "csv"):
        source = _with_text(source)
    if epoch is not None:
        declared, foreign = declared_epoch(source.props)
        if foreign or (declared is not None and declared != float(epoch)):
            stated = declared if declared is not None else ", ".join(foreign.values())
            raise InputError(
                f"epoch={epoch!r} differs from the epoch the HATS source declares ({stated}); "
                "convert does not move positions. Omit epoch to keep the source's."
            )
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_p.with_name(f".{dst_p.name}.{os.getpid()}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp) if tmp.is_dir() else tmp.unlink()
    rows = 0
    partitions = 0
    try:
        if dst_fmt == "hats":
            ra, dec = _position_columns(source, ra_column, dec_column)
            check_units(
                CatalogueSource(
                    name=src_p.stem,
                    is_local=True,
                    ra_column=ra,
                    dec_column=dec,
                    column_units=fits_units(src_p, hdu)
                    if src_fmt == "fits"
                    else _kept_units(source.schema),
                )
            )
            tmp.mkdir(parents=True)
            rows, partitions = _write_hats(
                source,
                tmp,
                ra=ra,
                dec=dec,
                max_rows=hats_split_rows,
                max_order=hats_max_order,
                spill_rows=spill_rows,
                name=dst_p.stem,
                epoch=None if epoch is None else float(epoch),
            )
        elif dst_fmt == "parquet":
            with pq.ParquetWriter(tmp, source.schema, compression="zstd") as w:
                for batch in source.batches():
                    w.write_batch(_conform(batch, source.schema))
                    rows += batch.num_rows
        elif dst_fmt == "csv":
            import pyarrow.csv as pacsv

            opts = pacsv.WriteOptions(
                delimiter="\t" if dst_p.suffix.lower() in (".tsv", ".tab") else ","
            )
            with pacsv.CSVWriter(tmp, source.schema, write_options=opts) as w:
                for batch in source.batches():
                    w.write_batch(_conform(batch, source.schema))
                    rows += batch.num_rows
        elif dst_fmt == "fits":
            writer = _FitsTableWriter(tmp, _fits_columns(source), "CATALOG")
            try:
                for batch in source.batches():
                    writer.write(_conform(batch, source.schema))
            finally:
                writer.close()
            rows = writer.rows
        else:  # pragma: no cover - detect_format covers every value
            raise InputError(f"Unsupported output format {dst_fmt!r}.")
        _publish(tmp, dst_p)
    except BaseException:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True) if tmp.is_dir() else tmp.unlink()
        raise
    logger.info("Converted %s (%s) to %s (%s): %d rows", src, src_fmt, dst, dst_fmt, rows)
    return ConvertReport(src_fmt, dst_fmt, rows, names, partitions)


__all__ = ["ConvertReport", "convert", "detect_format"]
