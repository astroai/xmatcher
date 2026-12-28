"""Polars-first I/O helpers for reading and writing astronomical catalogues.

All catalogue data flows through :class:`polars.LazyFrame` internally. This
module centralises the conversions to/from the formats xmatcher understands
(Parquet, CSV, FITS) and the interop with astropy ``Table`` objects returned by
TAP/CDS services.

Polars' storage layer is Apache Arrow, and a polars ``DataFrame`` can be
materialised as a ``pyarrow.Table`` via ``df.to_arrow()`` with zero copy.
Wherever possible (e.g. when streaming to a parquet sink) this module takes
that fast path. Conversions involving astropy ``Table`` go directly through
``pyarrow`` and ``numpy`` column buffers.

Bytes-string columns from VOTable responses (e.g. raw ``bytes`` for ``char``
TVP fields) are decoded to UTF-8 so polars sees ``pl.String`` instead of
``pl.Binary``. Array columns become fixed-size arrays.
Masked values become nulls automatically.
"""

import difflib
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .csv_input import CSV_SEPARATORS, scan_csv
from .exceptions import InputError

logger = logging.getLogger(__name__)

FITS_SUFFIXES = (".fits", ".fit", ".fts")
SUPPORTED_SUFFIXES = {".parquet", *CSV_SEPARATORS, *FITS_SUFFIXES, ".hats"}
#: Rows per Arrow batch read from a FITS table.
FITS_BATCH_ROWS = 262_144

# A HATS catalogue root carries a ``properties`` file (``hats.properties`` is
# accepted too, as by the mirror and the HATS readers).
_HATS_MARKERS = ("properties", "hats.properties")

FrameLike = pl.DataFrame | pl.LazyFrame


def close_columns(name: str, columns: Collection[str]) -> list[str]:
    """Up to three of ``columns`` that ``name`` may have meant, whatever their case."""
    by_lower: dict[str, list[str]] = {}
    for column in sorted(columns):
        by_lower.setdefault(column.lower(), []).append(column)
    key = name.lower()
    close = [key] if key in by_lower else difflib.get_close_matches(key, by_lower, n=3)
    return [column for key in close for column in by_lower[key]][:3]


def select_columns(columns: Collection[str], wanted: Sequence[str], *, source: str) -> list[str]:
    """``wanted`` without repeats; every one of them must be in ``columns``."""
    names = (name if name in columns else name.strip() for name in wanted)
    selected = list(dict.fromkeys(name for name in names if name))
    if not selected:
        raise InputError("Name at least one column to keep.")
    if missing := [name for name in selected if name not in columns]:
        close = list(dict.fromkeys(c for name in missing for c in close_columns(name, columns)))
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise InputError(f"'{source}' has no column {', '.join(map(repr, missing))}.{hint}")
    return selected


def file_suffix(path: str | Path) -> str:
    """The lower-case suffix that names a file's format.

    ``.fits`` for ``cat.fits.gz`` and ``.csv`` for ``cat.csv.gz``: the readers
    of those formats decompress.
    """
    name = Path(path).name.lower()
    suffix = Path(name.removesuffix(".gz")).suffix
    return suffix if suffix in (*CSV_SEPARATORS, *FITS_SUFFIXES) else Path(name).suffix


def is_fits(path: str | Path) -> bool:
    """True when the name of ``path`` is that of a FITS file."""
    return file_suffix(path) in FITS_SUFFIXES


def fits_units(path: str | Path, hdu: int | str | None = None) -> dict[str, str]:
    """The units (``TUNIT``) that the columns of a FITS table declare."""
    return _header_units(fits_table_header(path, hdu)[1])


def _header_units(header: Any) -> dict[str, str]:
    units = {
        str(header.get(f"TTYPE{i}", "")).strip(): str(header.get(f"TUNIT{i}", "")).strip()
        for i in range(1, header["TFIELDS"] + 1)
    }
    return {name: unit for name, unit in units.items() if unit}


def kept_units(schema: pa.Schema) -> dict[str, str]:
    """The FITS units that :func:`~xmatcher.convert.convert` kept with the columns of a table."""
    units = {f.name: (f.metadata or {}).get(b"fits_tunit", b"").decode() for f in schema}
    return {name: unit for name, unit in units.items() if unit}


def with_units(schema: pa.Schema, units: Mapping[str, str]) -> pa.Schema:
    """``schema`` with the FITS units of its columns, as :func:`kept_units` reads them."""
    return pa.schema(
        [
            f.with_metadata({**(f.metadata or {}), b"fits_tunit": units[f.name].encode()})
            if f.name in units
            else f
            for f in schema
        ],
        metadata=schema.metadata,
    )


def schema_with_units(schema: pl.Schema, units: Mapping[str, str]) -> pa.Schema | None:
    """The ``arrow_schema`` with which polars keeps ``units`` in a Parquet file (``None``: none)."""
    return with_units(pl.DataFrame(schema=schema).to_arrow().schema, units) if units else None


def parquet_units(path: str | Path) -> dict[str, str]:
    """:func:`kept_units` of a Parquet file."""
    return kept_units(pq.read_schema(path))


def hats_units(root: Path) -> dict[str, str]:
    """:func:`kept_units` of a local HATS tree, whose ``_common_metadata`` holds its schema."""
    for base in (root / "dataset", root):
        path = base / "_common_metadata"
        if path.is_file():
            try:
                return parquet_units(path)
            except (OSError, pa.ArrowException) as exc:
                logger.warning("Cannot read the units of the columns from %s: %s", path, exc)
    return {}


def parquet_schema(path: str | Path) -> pl.Schema:
    """The schema of one Parquet file, by its exact name (polars expands ``[`` in a path)."""
    return pl.scan_parquet(path, glob=False).collect_schema()


def common_schema(schemas: Iterable[Mapping[str, Any]]) -> pl.Schema:
    """Every column of ``schemas``, with a type that holds the values of each of them."""
    distinct = {tuple(schema.items()): dict(schema) for schema in schemas}
    frames = [pl.DataFrame(schema=schema) for schema in distinct.values()]
    return pl.concat(frames, how="diagonal_relaxed").schema if frames else pl.Schema()


def read_tables(files: Sequence[Path], schema: Mapping[str, Any]) -> pl.DataFrame:
    """The rows of Parquet ``files``, with the columns and types of ``schema``.

    A column that a file lacks is null in its rows.
    """
    tables = []
    for file in files:
        held = parquet_schema(file).names()
        lf = pl.scan_parquet(file, glob=False).with_columns(
            pl.lit(None, dtype).alias(name) for name, dtype in schema.items() if name not in held
        )
        tables.append(lf.select(pl.col(name).cast(dtype) for name, dtype in schema.items()))
    return pl.concat(tables).collect() if tables else pl.DataFrame(schema=dict(schema))


def output_path(path: str | Path) -> Path:
    """The local path an output named ``path`` is written to, ``~`` expanded.

    Its directories are resolved: ``new/../cat.csv`` names an existing
    ``cat.csv`` as soon as the directory ``new`` is made for it. A remote
    address is an error, not a local directory of that name.
    """
    if re.match(r"vos:|[A-Za-z][A-Za-z0-9+.-]*://", str(path)):
        raise InputError(
            f"Output '{path}' is not a local path: write a local file or directory, then copy "
            "it there."
        )
    out = Path(path).expanduser()
    return out.parent.resolve() / out.name


def check_output(path: str | Path, schema: pl.Schema | None = None) -> None:
    """Raise :class:`InputError` when a result cannot be written to ``path``.

    Checks the format the suffix names and the destination: its directory can
    be created or written, and what stands at ``path`` can be replaced.  With
    ``schema``, also checks that the format holds its column names and types.
    Nothing is written.
    """
    from .convert import detect_format, format_problem
    from .storage import assert_writable, require_vos

    fmt = detect_format(path, output=True)
    for name, dtype in (schema or {}).items():
        if dtype in (pl.Object, pl.Int128, pl.UInt128):
            raise InputError(f"Column {name!r} has type {dtype}, which no output format holds.")
    if schema is not None:
        problem = format_problem(fmt, pl.DataFrame(schema=schema).to_arrow().schema)
        if problem is not None:
            raise InputError(problem)
    if str(path).startswith("vos:"):
        require_vos()
        return
    out = output_path(path)
    assert_writable(out, "output")
    if fmt == "hats":
        _replaceable_hats(out)
    elif out.is_dir():
        raise InputError(f"Output '{path}' is a directory; name a file.")
    parent = next(p for p in out.absolute().parents if p.exists())
    if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
        raise InputError(f"Output '{path}' cannot be written: '{parent}' is not writable.")


def is_hats_dir(path: str | Path) -> bool:
    """Return True if *path* is a directory holding a HATS ``properties`` file.

    A bare ``_metadata`` is not enough: every partitioned Parquet dataset has one.
    """
    p = Path(path)
    if not p.is_dir():
        return False
    return any((p / marker).is_file() for marker in _HATS_MARKERS)


def resolve_local_hats_root(path: str | Path) -> Path:
    """Descend a local HATS *collection* to the catalogue tree it names.

    An LSDB or Hugging Face download is a collection: ``collection.properties``
    beside the catalogue, its margin caches (``*_10arcs``) and id indexes.
    ``hats_primary_table_url`` names the catalogue, as for remote collections.
    Any other path is returned unchanged.
    """
    root = Path(path)
    marker = root / "collection.properties"
    if not marker.is_file():
        return root
    from .mirror import _collection_primary  # noqa: PLC0415 - mirror imports io_utils

    primary = _collection_primary(marker.read_bytes(), str(root))
    if primary is None or not is_hats_dir(root / primary):
        raise InputError(
            f"HATS collection {root} does not name a readable primary catalogue "
            "(hats_primary_table_url in collection.properties); pass the catalogue "
            "directory itself."
        )
    return root / primary


def astropy_table_to_polars(table) -> pl.DataFrame:
    """Convert an astropy ``Table`` to a polars ``DataFrame`` via Arrow/NumPy.

    Array columns become fixed-size arrays (flattened from two dimensions per
    row up) and ``bytes`` string columns are decoded to UTF-8. Masked values
    become nulls. Complex columns are dropped with a warning.
    """
    arrow = _astropy_table_to_arrow(table)
    if arrow.num_columns == 0:
        return pl.DataFrame()
    df = pl.DataFrame(arrow)
    logger.debug(
        "Loaded astropy table via Arrow: %d rows, %d columns.",
        df.height,
        df.width,
    )
    return df


def _astropy_table_to_arrow(table) -> pa.Table:
    """Arrow table of an astropy ``Table`` (see :func:`astropy_table_to_polars`)."""
    dropped = [name for name in table.colnames if table[name].dtype.kind == "c"]
    if dropped:
        logger.warning("Complex columns %s have no Arrow type and are dropped.", dropped)
    keep = [name for name in table.colnames if name not in dropped]
    if not keep:
        return pa.table({})

    pa_cols = {}
    for name in keep:
        col = table[name]
        raw_mask = getattr(col, "mask", None)
        mask = (
            np.asarray(raw_mask, dtype=bool)
            if raw_mask is not None and raw_mask is not np.ma.nomask and np.any(raw_mask)
            else None
        )
        arr = np.asarray(col)
        size = None
        if arr.ndim > 1:
            size = int(np.prod(arr.shape[1:]))
            arr = arr.reshape(-1)
            mask = mask if mask is None else mask.reshape(-1)
        if arr.dtype.byteorder not in ("=", "|"):
            arr = arr.astype(arr.dtype.newbyteorder("="))
        if arr.dtype.kind == "S":
            arr = np.strings.decode(arr, "utf-8", errors="replace")
        elif arr.dtype.kind == "O" and len(arr):
            first = next((x for x in arr if x is not None and x is not np.ma.masked), None)
            if isinstance(first, (bytes, bytearray, np.bytes_)):
                arr = np.array(
                    [
                        x.decode("utf-8", errors="replace")
                        if isinstance(x, (bytes, bytearray, np.bytes_))
                        else x
                        for x in arr
                    ],
                    dtype=object,
                )
        values = pa.array(arr, mask=mask)
        pa_cols[name] = values if size is None else pa.FixedSizeListArray.from_arrays(values, size)
    return pa.table(pa_cols)


def polars_to_astropy(frame: FrameLike):
    """Convert a polars frame (eager or lazy) to an astropy ``Table``.

    Lazy frames are collected first. Nullable columns are converted to
    ``MaskedColumn`` instances.
    """
    from astropy.table import MaskedColumn, Table

    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    if frame.width == 0:
        return Table()

    cols = {}
    for s in frame:
        if s.null_count() > 0:
            mask = s.is_null().to_numpy()
            if s.dtype == pl.String:
                vals = np.asarray(s.fill_null("").to_list(), dtype=str)
            elif s.dtype == pl.Boolean:
                vals = s.fill_null(False).to_numpy()
            elif s.dtype.is_integer():
                vals = s.fill_null(0).to_numpy()
            elif s.dtype.is_float():
                vals = s.fill_null(np.nan).to_numpy()
            else:
                vals = np.asarray(s.to_list())
            cols[s.name] = MaskedColumn(vals, name=s.name, mask=mask)
        else:
            if s.dtype == pl.String:
                vals = np.asarray(s.to_list(), dtype=str)
            else:
                vals = s.to_numpy()
            cols[s.name] = vals
    return Table(cols)


_ASTROPY_SERIALIZED = "--BEGIN-ASTROPY-SERIALIZED-COLUMNS--"

FitsBatches = Callable[..., Iterator[pa.RecordBatch]]


def _is_table(header: Any) -> bool:
    """True for a FITS table (a tile-compressed image is stored as one)."""
    return header.get("XTENSION") in ("BINTABLE", "TABLE") and not header.get("ZIMAGE", False)


def fits_table_header(path: str | Path, hdu: int | str | None = None) -> tuple[int | str, Any]:
    """The table HDU of a FITS file and its header.

    Without ``hdu`` (a number or ``EXTNAME``), the file's only table, whatever
    images come before it; a file with several tables, or none, is an
    :class:`InputError`, as is an ``hdu`` that is missing or not a table.
    """
    from astropy.io import fits

    try:
        with fits.open(path, memmap=True) as hdus:
            if hdu is not None:
                header = hdus[hdu].header
            tables = {i: item.header for i, item in enumerate(hdus) if _is_table(item.header)}
    except (OSError, IndexError, KeyError, ValueError) as exc:
        where = "" if hdu is None else f" (HDU {hdu})"
        raise InputError(f"Could not read a table from FITS file {path}{where}: {exc}") from exc
    names = ", ".join(
        f"{i} ({header['EXTNAME']})" if header.get("EXTNAME") else str(i)
        for i, header in tables.items()
    )
    if hdu is not None:
        if _is_table(header):
            return hdu, header
        raise InputError(
            f"HDU {hdu} of FITS file {path} is not a table; its tables: {names or 'none'}."
        )
    if not tables:
        raise InputError(f"FITS file {path} holds no table.")
    if len(tables) > 1:
        raise InputError(
            f"FITS file {path} holds {len(tables)} tables, in HDUs {names}; extract one with "
            "'xmatcher convert --hdu HDU' first."
        )
    return next(iter(tables.items()))


def _astropy_serialized(header: Any) -> bool:
    """True when Astropy wrote a FITS table with serialized columns.

    ``serialize_method="data_mask"`` stores each mask as a ``<name>.mask``
    column described in ``COMMENT`` YAML; only Astropy rebuilds the masks.
    """
    return any(
        card.keyword == "COMMENT" and str(card.value).strip() == _ASTROPY_SERIALIZED
        for card in header.cards
    )


def _mask_invalid(batch: pa.RecordBatch) -> pa.RecordBatch:
    """NaN floats and empty strings become nulls, as Astropy's ``mask_invalid``."""
    import pyarrow.compute as pc

    arrays = []
    for field, column in zip(batch.schema, batch.columns, strict=True):
        if pa.types.is_floating(field.type):
            column = pc.if_else(pc.is_nan(column), pa.scalar(None, field.type), column)
        elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            column = pc.if_else(pc.equal(column, ""), pa.scalar(None, field.type), column)
        arrays.append(column)
    return pa.RecordBatch.from_arrays(arrays, schema=batch.schema)


def read_fits_batches(
    path: str | Path,
    *,
    hdu: int | str | None = None,
    columns: Sequence[str] | None = None,
    batch_rows: int = FITS_BATCH_ROWS,
    mask_invalid: bool = False,
) -> tuple[pa.Schema, FitsBatches]:
    """Arrow schema and a re-iterable batch reader for one FITS table HDU.

    ``hdu`` is a number or ``EXTNAME``; without it the file's only table is
    read (:func:`fits_table_header`).
    The returned ``batches(names=None)`` restarts from the first row on every
    call, reading only ``names`` when given. Torchfits streams the table
    (``TNULL`` integers become nulls). Astropy reads it instead, whole, when
    Astropy serialized its columns (``<name>.mask`` mask columns, which only
    Astropy turns back into nulls), when it has arrays of strings (which
    Torchfits joins) or no width (TFORM ``0A``), or when Torchfits rejects the
    file.
    ``mask_invalid`` also turns NaN floats and empty strings into nulls, as
    Astropy's reader does by default; otherwise they are returned as stored.
    An undefined logical (a zero byte) is null, which neither reader reports.
    """
    path = Path(path)
    cols = list(columns) if columns else None
    hdu, header = fits_table_header(path, hdu)
    names = [str(header.get(f"TTYPE{i + 1}", "")).strip() for i in range(header["TFIELDS"])]
    if repeated := sorted({name for name in names if name and names.count(name) > 1}):
        raise InputError(
            f"FITS file {path} has several columns named {repeated[0]!r}; rename them first."
        )
    empty = [
        name
        for i, name in enumerate(names, 1)
        if re.match(r"0+[A-Z]", str(header[f"TFORM{i}"]).strip())
    ]
    if _astropy_serialized(header):
        reason = "it has Astropy-serialized columns"
    elif empty:
        reason = f"its columns {empty} have no width"
    else:
        from torchfits import table as fits_table

        try:
            full = fits_table.read_arrow(
                str(path), hdu=hdu, row_slice=(0, 0), include_fits_metadata=True
            ).schema
        except Exception as exc:  # noqa: BLE001 - Torchfits rejects the file or HDU
            reason = f"Torchfits cannot read it: {exc}"
            full = None
        arrays = [field.name for field in full or () if _is_string_array(field)]
        if arrays:
            reason = f"its columns {arrays} hold arrays of strings"
        elif full is not None:
            schema = _select_fields(full, cols, path)

            def scan(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
                batches = fits_table.scan(
                    str(path),
                    hdu=hdu,
                    columns=list(names or schema.names),
                    batch_size=batch_rows,
                    include_fits_metadata=True,
                    encoding="utf-8",
                    decode_errors="replace",
                )
                for batch in _null_logicals(batches, path, hdu, header):
                    yield _mask_invalid(batch) if mask_invalid else batch

            return schema, scan

    from astropy.table import Table

    try:
        loaded = Table.read(path, hdu=hdu, mask_invalid=mask_invalid)
    except Exception as exc:  # noqa: BLE001 - Astropy raises a wide variety
        raise InputError(
            f"Could not read a table from FITS file {path} (HDU {hdu}): {exc}"
        ) from exc
    logger.warning(
        "Reading %s with Astropy because %s; the table is loaded into memory.", path, reason
    )
    from .inputs import read_table  # noqa: PLC0415 - it imports this module

    frame = cast(tuple[pl.LazyFrame, dict[str, str]], read_table(loaded))[0]
    table = frame.collect().to_arrow()
    table = table.cast(with_units(table.schema, _header_units(header)))
    table = table.select(_select_fields(table.schema, cols, path).names)

    def from_memory(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
        batches = (table.select(list(names)) if names else table).to_batches(batch_rows)
        yield from _null_logicals(batches, path, hdu, header)

    return table.schema, from_memory


def _null_logicals(
    batches: Iterable[pa.RecordBatch], path: Path, hdu: int | str, header: Any
) -> Iterator[pa.RecordBatch]:
    """``batches``, in file order from the first row, with undefined logicals as nulls.

    FITS stores a logical as ``T``, ``F`` or, undefined, a zero byte.
    """
    logical = {
        str(header[f"TTYPE{i}"]).strip(): i - 1
        for i in range(1, header["TFIELDS"] + 1)
        if str(header[f"TFORM{i}"]).strip() in ("L", "1L") and header.get(f"TTYPE{i}")
    }
    stored = None
    start = 0
    for batch in batches:
        for name in logical.keys() & set(batch.schema.names):
            if stored is None:
                from astropy.io import fits

                with fits.open(path, memmap=True) as hdus:
                    stored = hdus[hdu].data.view(np.ndarray)
            field = stored.dtype.names[logical[name]]
            undefined = stored[field][start : start + batch.num_rows] == 0
            if undefined.any():
                index = batch.schema.get_field_index(name)
                values = pc.if_else(pa.array(undefined), None, batch.column(index))
                batch = batch.set_column(index, batch.schema.field(index), values)
        start += batch.num_rows
        yield batch


def _is_string_array(field: pa.Field) -> bool:
    """True for a FITS string column whose cells are arrays (``TDIM`` of two axes or more)."""
    metadata = field.metadata or {}
    form, dim = metadata.get(b"fits_tform", b""), metadata.get(b"fits_tdim", b"")
    return form.endswith(b"A") and b"," in dim


def _select_fields(schema: pa.Schema, columns: list[str] | None, path: Path) -> pa.Schema:
    if columns is None:
        return schema
    missing = [name for name in columns if name not in schema.names]
    if missing:
        raise InputError(f"Columns {missing} are not in the FITS table {path}.")
    return pa.schema([schema.field(name) for name in columns])


def _read_fits(path: Path) -> pl.DataFrame:
    """Read a local FITS table with :func:`read_fits_batches`, nulls as Astropy reads them."""
    schema, batches = read_fits_batches(path, mask_invalid=True)
    table = pa.Table.from_batches(list(batches()), schema=schema)
    return pl.DataFrame(table) if table.num_columns else pl.DataFrame()


def scan_frame(path: str | Path) -> pl.LazyFrame:
    """Return a ``LazyFrame`` for a local catalogue file.

    Parquet and CSV are scanned lazily (projection/predicate push-down; CSV
    types and nulls follow :mod:`xmatcher.csv_input`). FITS
    reads are eager and then exposed as a lazy frame (:func:`read_fits_batches`,
    with NaN floats and empty strings read as nulls). CSV and FITS files may
    be gzip-compressed (``.csv.gz``, ``.fits.gz``).
    """
    p = Path(path).expanduser()
    suffix = file_suffix(p)
    if suffix in SUPPORTED_SUFFIXES and not p.exists():
        raise InputError(f"Input '{p}' does not exist.")
    if suffix == ".parquet":
        frame = pl.scan_parquet(p, glob=False)
        try:
            frame.collect_schema()
        except pl.exceptions.PolarsError as exc:
            raise InputError(f"Could not read Parquet file {p}: {exc}") from exc
        return frame
    if suffix in CSV_SEPARATORS:
        return scan_csv(p)
    if suffix in FITS_SUFFIXES:
        return _read_fits(p).lazy()
    raise InputError(f"Unsupported file format '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")


def count_rows(path: str | Path) -> int:
    """The rows of a table file or HATS directory, from its metadata where the format has it."""
    p = Path(path).expanduser()
    if p.is_dir() and is_hats_dir(root := resolve_local_hats_root(p)):
        from .community import read_properties

        nrows = (read_properties(root) or {}).get("hats_nrows")
        if nrows is not None:
            return int(nrows)
        from .hats_export import scan_hats

        return scan_hats(root).select(pl.len()).collect().item()
    if file_suffix(p) in FITS_SUFFIXES:
        return int(fits_table_header(p)[1]["NAXIS2"])
    return scan_frame(p).select(pl.len()).collect().item()


def frame_columns(frame: FrameLike) -> list[str]:
    """Return column names without materialising data."""
    if isinstance(frame, pl.LazyFrame):
        return frame.collect_schema().names()
    return frame.columns


def to_lazy(frame: FrameLike) -> pl.LazyFrame:
    return frame.lazy() if isinstance(frame, pl.DataFrame) else frame


def write_hats(
    frame: FrameLike,
    output_dir: str | Path,
    ra_column: str = "ra",
    dec_column: str = "dec",
    threshold: int = 100_000,
    epoch: float | None = None,
) -> None:
    """Write a frame as a HATS catalogue directory.

    Partitions the catalogue into an adaptive hierarchical HEALPix tiling
    scheme and writes one Parquet file per pixel, making the catalogue
    efficient for spatial queries on massive datasets.

    Parameters
    ----------
    frame:
        Polars DataFrame or LazyFrame to write.
    output_dir:
        Destination directory for the HATS catalogue.
    ra_column:
        Right-ascension column name in ``frame``.
    dec_column:
        Declination column name in ``frame``.
    threshold:
        Maximum rows per HEALPix pixel (default 100 000).
    epoch:
        Julian year of the positions, recorded as ``hats_coordinate_epoch``
        (``None``: none is recorded).
    """
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()

    from .mirror import _write_hats_native
    from .storage import assert_writable

    out = Path(output_dir)
    assert_writable(out, "HATS output")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{out.name}.staged-", dir=out.parent) as directory:
        staged = Path(directory) / out.name
        _write_hats_native(
            frame,
            staged,
            ra_column=ra_column,
            dec_column=dec_column,
            threshold=threshold,
            epoch=epoch,
        )
        _replace_hats_output(staged, out)
    logger.info(
        "Wrote HATS catalogue to %s (%d rows, threshold=%d)",
        output_dir,
        frame.height,
        threshold,
    )


def _replaceable_hats(out: Path) -> bool:
    """Whether a HATS tree stands at ``out``; anything else there is an error."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise InputError(f"HATS output must be a directory: '{out}'")
    return _is_written_tree(out, [path.name for path in out.iterdir()] if out.exists() else [])


def _is_written_tree(out: str | Path, names: Iterable[str]) -> bool:
    """Whether ``names``, the entries of ``out``, are those of a tree xmatcher wrote."""
    existing = set(names) - {".DS_Store"}  # left by the macOS Finder
    if not existing:
        return False
    if existing not in (
        {"dataset", "properties", "partition_info.csv"},
        {"dataset", "hats.properties", "partition_info.csv"},
    ):
        raise InputError(
            f"HATS output '{out}' contains other files. Choose a fresh output directory."
        )
    return True


def _replace_hats_output(staged: Path, out: Path) -> None:
    if not _replaceable_hats(out):
        (out / ".DS_Store").unlink(missing_ok=True)
        os.replace(staged, out)
        return

    # Promote a fresh tree so the old tiling cannot leak into the new result.
    backup = Path(tempfile.mkdtemp(prefix=f".{out.name}.previous-", dir=out.parent))
    previous = backup / out.name
    try:
        os.replace(out, previous)
        try:
            os.replace(staged, out)
        except BaseException:
            try:
                os.replace(previous, out)
            except OSError as exc:
                raise InputError(
                    f"Could not restore '{out}'; previous tree is at '{previous}'."
                ) from exc
            raise
        shutil.rmtree(previous)
    finally:
        if not previous.exists():
            backup.rmdir()


def _with_union_position(
    frame: FrameLike,
    ra_column: str,
    dec_column: str,
    fallback_positions: Sequence[tuple[str, str]],
) -> tuple[pl.LazyFrame | FrameLike, str, str]:
    """Add ``_union_ra``/``_union_dec``: per row, the first non-null position
    among ``(ra_column, dec_column)`` and ``fallback_positions``.

    Pairs absent from the frame are skipped (a ``unmatched-2`` result has no
    catalogue-1 columns). Existing ``_union_ra``/``_union_dec`` values, from an
    earlier union, are kept and only their nulls are filled. With no usable
    pair the frame and column names are returned unchanged.
    """
    lf = to_lazy(frame)
    names = set(lf.collect_schema().names())
    pairs: list[tuple[str, str]] = []
    if "_union_ra" in names and "_union_dec" in names:
        pairs.append(("_union_ra", "_union_dec"))
    for ra, dec in [(ra_column, dec_column), *fallback_positions]:
        if ra in names and dec in names and (ra, dec) not in pairs:
            pairs.append((ra, dec))
    if not pairs or pairs == [(ra_column, dec_column)]:
        return frame, ra_column, dec_column
    # Take RA and Dec from the same catalogue: choose on both being present
    # rather than coalescing column by column.
    ra_expr = pl.lit(None, dtype=pl.Float64)
    dec_expr = pl.lit(None, dtype=pl.Float64)
    for ra, dec in reversed(pairs):
        present = pl.col(ra).is_not_null() & pl.col(dec).is_not_null()
        ra_expr = pl.when(present).then(pl.col(ra).cast(pl.Float64)).otherwise(ra_expr)
        dec_expr = pl.when(present).then(pl.col(dec).cast(pl.Float64)).otherwise(dec_expr)
    lf = lf.with_columns(ra_expr.alias("_union_ra"), dec_expr.alias("_union_dec"))
    return lf, "_union_ra", "_union_dec"


def _write_frame_vospace(
    frame: FrameLike,
    output_file: str,
    *,
    ra_column: str,
    dec_column: str,
    hats_split_rows: int,
    epoch: float | None,
) -> None:
    """Write a frame to a ``vos:`` node: VOSpace has no POSIX path, so the
    frame is written to a local staging area and uploaded through the storage
    layer. A HATS tree is uploaded beside the one it replaces, then renamed.
    """
    import shutil
    import tempfile

    from .storage import open_storage

    root, _, rel = str(output_file).rpartition("/")
    if not root or not rel:
        raise InputError(f"Invalid vos: output '{output_file}' (need a container and a name).")
    storage = open_storage(root)
    suffix = Path(rel).suffix.lower()
    if suffix == ".hats":
        _is_written_tree(output_file, storage.list(rel))
        staging = Path(tempfile.mkdtemp(prefix="xmatcher-hats-vos-"))
        try:
            write_hats(
                frame,
                staging / rel,
                ra_column=ra_column,
                dec_column=dec_column,
                threshold=hats_split_rows,
                epoch=epoch,
            )
            from .mirror import _copy_tree_up

            _copy_tree_up(storage, staging / rel, rel)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        logger.info("Wrote HATS catalogue to %s", output_file)
        return

    staging = Path(tempfile.mkdtemp(prefix="xmatcher-out-vos-"))
    try:
        local = staging / rel
        _write_file(to_lazy(frame), local)
        storage.stage_out(local, rel)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info("Wrote results to %s", output_file)


def _write_file(lf: pl.LazyFrame, out: Path) -> None:
    """Write one ``.parquet``/``.csv``/``.tsv``/FITS file, atomically.

    The data goes to a temporary file beside ``out`` that is flushed and then
    renamed over it, so a crash or a full disk leaves the previous file (or
    none), never a truncated one. FITS is streamed through
    :func:`xmatcher.convert.convert`'s binary-table writer from a staged
    Parquet copy, so memory stays bounded.
    """
    from .storage import _tmp_path, durable_replace

    suffix = out.suffix.lower()
    if suffix in FITS_SUFFIXES:
        from .convert import convert

        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            staged, written = Path(stage) / "frame.parquet", Path(stage) / f"frame{suffix}"
            lf.sink_parquet(staged, engine="streaming")
            convert(staged, written)
            durable_replace(written, out)
        return
    tmp = _tmp_path(out)
    try:
        if suffix == ".parquet":
            lf.sink_parquet(tmp, engine="streaming")
        elif suffix == ".csv":
            lf.sink_csv(tmp, engine="streaming")
        else:
            lf.sink_csv(tmp, separator="\t")
        durable_replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_frame(
    frame: FrameLike,
    output_file: str | Path,
    *,
    ra_column: str = "ra",
    dec_column: str = "dec",
    hats_split_rows: int = 100_000,
    fallback_positions: Sequence[tuple[str, str]] = (),
    epoch: float | None = None,
) -> None:
    """Write a frame to ``.parquet`` / ``.csv`` / ``.fits`` / ``.hats`` based on the suffix.

    Parquet and CSV are streamed via ``sink_*`` with the polars streaming engine
    so large results never need to be fully materialised in memory. FITS is a
    standard binary table from the streaming writer of
    :func:`xmatcher.convert.convert` (``TNULL`` integer nulls, NaN float nulls;
    a null string is written blank). A single-file output replaces an existing
    file atomically: an interrupted write leaves the previous file in place.
    Dates, times and categoricals are written to FITS and CSV as strings. An
    output that cannot be written is refused first (:func:`check_output`).

    When the suffix is ``.hats`` the result is written as a HATS catalogue
    directory.  ``ra_column`` and ``dec_column`` identify
    the spatial columns for partitioning; ``hats_split_rows`` controls the
    maximum rows per HEALPix pixel. ``fallback_positions`` lists the other
    catalogues' ``(ra, dec)`` columns of an outer-join result: a HATS output
    then gains ``_union_ra``/``_union_dec``, the first non-null position per
    row (as ``ray-union`` writes), and is partitioned on them, so rows present
    only in a later catalogue keep a position. ``epoch`` is the Julian year
    of the positions, recorded in a HATS output (a match at a
    ``target_epoch`` writes positions moved to it).

    A ``vos:`` output (e.g. ``vos:hats/xmatcher/full.hats``) is staged locally
    and uploaded through the storage layer.
    """
    check_output(output_file, to_lazy(frame).collect_schema())
    if fallback_positions and Path(str(output_file).rstrip("/")).suffix.lower() == ".hats":
        frame, ra_column, dec_column = _with_union_position(
            frame, ra_column, dec_column, fallback_positions
        )
    if isinstance(output_file, str) and output_file.startswith("vos:"):
        _write_frame_vospace(
            frame,
            output_file,
            ra_column=ra_column,
            dec_column=dec_column,
            hats_split_rows=hats_split_rows,
            epoch=epoch,
        )
        return
    out = output_path(output_file)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".hats":
            write_hats(
                frame,
                out,
                ra_column=ra_column,
                dec_column=dec_column,
                threshold=hats_split_rows,
                epoch=epoch,
            )
            return
        _write_file(to_lazy(frame), out)
    except OSError as exc:
        raise InputError(f"Could not write '{out}': {exc}") from exc
    logger.info("Wrote results to %s", out)
