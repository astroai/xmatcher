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
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .astro_utils import JYEAR_PLAUSIBLE_RANGE
from .exceptions import InputError, OptionError
from .hats_properties import declared_epoch, hats_properties, partition_rel, write_hats_metadata
from .healpix import HEALPIX29, healpix29
from .io_utils import FITS_SUFFIXES

logger = logging.getLogger(__name__)
_CSV_SUFFIXES = (".csv", ".tsv", ".tab")
_RA_NAMES = ("ra", "RA", "ra_deg", "RAJ2000", "RA_ICRS", "raMean", "ALPHA_J2000", "ra_pm")
_DEC_NAMES = (
    "dec",
    "DEC",
    "Dec",
    "dec_deg",
    "DEJ2000",
    "DE_ICRS",
    "decMean",
    "DELTA_J2000",
    "dec_pm",
)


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
    be directories: a HATS tree (with ``properties``) or a Parquet dataset.
    """
    p = Path(path)
    name = p.name.lower()
    if name.endswith(".fits.gz") or p.suffix.lower() in FITS_SUFFIXES:
        return "fits"
    if p.suffix.lower() == ".parquet":
        return "parquet"
    if p.suffix.lower() in _CSV_SUFFIXES:
        return "csv"
    if p.suffix.lower() == ".hats":
        return "hats"
    if not output and p.is_dir():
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


@dataclass
class _Source:
    """A re-iterable batch source.

    ``batches()`` restarts from the first row; ``batches(names)`` reads only
    the columns ``names``.
    """

    fmt: str
    schema: pa.Schema
    batches: Callable[..., Iterator[pa.RecordBatch]]
    #: The properties of a HATS source (empty for the other formats).
    props: Mapping[str, str] = dataclasses.field(default_factory=dict)


def _hats_partition_files(root: Path) -> list[Path]:
    """Every data file of a HATS tree, in (order, pixel) order."""
    from .hats_native import _pixel_parquet_files, list_hats_pixels

    return [f for _, _, path in sorted(list_hats_pixels(root)) for f in _pixel_parquet_files(path)]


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

        schema, fits_batches = read_fits_batches(
            src, hdu=1 if hdu is None else hdu, columns=cols, batch_rows=batch_rows
        )
        return _Source("fits", schema, fits_batches)
    if fmt == "parquet":
        import pyarrow.dataset as ds

        dataset = ds.dataset(str(src), format="parquet")
        missing = [c for c in cols or [] if c not in dataset.schema.names]
        if missing:
            raise InputError(f"Columns {missing} are not in the Parquet input {src}.")
        schema = (
            dataset.schema if cols is None else pa.schema([dataset.schema.field(c) for c in cols])
        )

        def parquet_batches(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            yield from dataset.to_batches(
                columns=list(names or schema.names), batch_size=batch_rows
            )

        return _Source("parquet", schema, parquet_batches)
    if fmt == "hats":
        from .hats_native import _empty_hats_metadata, _read_properties
        from .io_utils import resolve_local_hats_root

        root = resolve_local_hats_root(src)
        from .community import assert_sync_complete

        assert_sync_complete(root)
        props = _read_properties(root)
        files = _hats_partition_files(root)
        schema = pq.read_schema(files[0] if files else _empty_hats_metadata(root))
        # Hive columns are not data; the spatial index is dropped unless asked.
        drop = {"Norder", "Dir", "Npix"} | (set() if keep_healpix29 else {HEALPIX29})
        names = cols if cols is not None else [n for n in schema.names if n not in drop]
        missing = [c for c in names if c not in schema.names]
        if missing:
            raise InputError(f"Columns {missing} are not in the HATS catalogue {root}.")
        schema = pa.schema([schema.field(n) for n in names])

        def hats_batches(subset: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            for f in files:
                yield from pq.ParquetFile(f).iter_batches(
                    batch_size=batch_rows, columns=list(subset or names)
                )

        return _Source("hats", schema, hats_batches, props)
    if fmt == "csv":
        import pyarrow.csv as pacsv

        delim = "\t" if src.suffix.lower() in (".tsv", ".tab") else ","

        def open_csv(names: Sequence[str] | None) -> pacsv.CSVStreamingReader:
            return pacsv.open_csv(
                str(src),
                read_options=pacsv.ReadOptions(block_size=1 << 24),
                parse_options=pacsv.ParseOptions(delimiter=delim),
                convert_options=pacsv.ConvertOptions(
                    include_columns=list(names) if names else None
                ),
            )

        # The reader's schema comes from the header (and the first block's
        # types), so a header-only file keeps its columns.
        header = open_csv(None).schema
        missing = [c for c in cols or [] if c not in header.names]
        if missing:
            raise InputError(f"Columns {missing} are not in the CSV input {src}.")
        schema = header if cols is None else pa.schema([header.field(c) for c in cols])

        def csv_batches(names: Sequence[str] | None = None) -> Iterator[pa.RecordBatch]:
            yield from open_csv(names or schema.names)

        return _Source("csv", schema, csv_batches)
    raise InputError(f"Unsupported input format {fmt!r}.")


def _conform(batch: pa.RecordBatch, schema: pa.Schema) -> pa.RecordBatch:
    """Cast a batch to the source's first schema (null-typed batches, int widths)."""
    if batch.schema.equals(schema, check_metadata=False):
        return batch
    arrays = [batch.column(n).cast(schema.field(n).type) for n in schema.names]
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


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
        text = f"{key[:8].ljust(8)}= {v}" + (f" / {comment}" if comment else "")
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


def _string_width(field: pa.Field) -> int | None:
    meta = field.metadata or {}
    tform = meta.get(b"fits_tform", b"").decode()
    if tform.endswith("A"):
        return int(tform[:-1] or 1)
    return None


class _FitsTableWriter:
    """Streaming FITS binary-table writer (primary HDU + one BINTABLE).

    ``widths`` gives each string column's width and ``nulls`` the null value
    of each integer column that holds nulls (see :func:`_fits_layout`); it is
    written as ``TNULL`` in the column's stored form (after ``TZERO``).
    """

    def __init__(
        self,
        path: Path,
        schema: pa.Schema,
        widths: dict[str, int],
        nulls: dict[str, int],
        extname: str,
    ):
        self.path = path
        self.schema = schema
        self.rows = 0
        self.cols: list[tuple[str, str, str, int, int | None, int | None]] = []
        cards = [
            _card("XTENSION", "BINTABLE", "binary table extension"),
            _card("BITPIX", 8),
            _card("NAXIS", 2),
        ]
        row_bytes = 0
        body: list[bytes] = []
        for i, field in enumerate(schema, start=1):
            t = field.type
            repeat = 1
            if pa.types.is_fixed_size_list(t):
                repeat, t = t.list_size, t.value_type
            if pa.types.is_string(t) or pa.types.is_large_string(t):
                if repeat != 1:
                    raise InputError(
                        f"Column {field.name!r}: string arrays cannot be written to FITS."
                    )
                w = max(1, widths.get(field.name, 1))
                code, dtype, zero, null = "A", f"S{w}", None, None
                tform, nbytes = f"{w}A", w
            elif t in _FITS_TYPES:
                code, dtype, zero = _FITS_TYPES[t]
                null = nulls.get(field.name) if repeat == 1 else None
                tform = f"{repeat}{code}"
                nbytes = repeat * np.dtype(dtype).itemsize
            else:
                raise InputError(
                    f"Column {field.name!r} has type {field.type}, which has no FITS binary-table "
                    "form here; drop it with columns=."
                )
            self.cols.append((field.name, code, dtype, repeat, zero, null))
            row_bytes += nbytes
            body.append(_card(f"TTYPE{i}", field.name))
            body.append(_card(f"TFORM{i}", tform))
            if zero is not None:
                body.append(_card(f"TSCAL{i}", 1))
                body.append(_card(f"TZERO{i}", zero))
            if null is not None:
                body.append(_card(f"TNULL{i}", null - (zero or 0)))
            unit = (field.metadata or {}).get(b"unit") or (field.metadata or {}).get(b"fits_tunit")
            if unit:
                body.append(_card(f"TUNIT{i}", unit.decode()))
        cards.append(_card("NAXIS1", row_bytes, "bytes per row"))
        self._naxis2_card = len(cards)
        cards.append(_card("NAXIS2", 0, "rows"))
        cards += [_card("PCOUNT", 0), _card("GCOUNT", 1), _card("TFIELDS", len(schema))]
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
        self._header = b"".join(cards)
        self.row_bytes = row_bytes
        # Held open across write() calls; close() patches NAXIS2 and closes it.
        self.fh = open(path, "wb")  # noqa: SIM115
        self.fh.write(primary)
        self._header_at = self.fh.tell()
        self.fh.write(_pad(self._header, b" "))

    def write(self, batch: pa.RecordBatch) -> None:
        n = batch.num_rows
        if n == 0:
            return
        layout = [
            (f"f{i}", (d, r) if r > 1 and c != "A" else d)
            for i, (_, c, d, r, _, _) in enumerate(self.cols)
        ]
        rec = np.zeros(n, dtype=layout)
        for i, (name, code, dtype, repeat, zero, null) in enumerate(self.cols):
            col = batch.column(name)
            key = f"f{i}"
            if repeat > 1:
                if col.null_count:
                    raise InputError(f"Column {name!r} has null arrays; FITS has no null for them.")
                v = pc.list_flatten(col).to_numpy(zero_copy_only=False).reshape(n, repeat)
            elif code == "A":
                enc = [x.encode("utf-8") for x in col.fill_null("").to_pylist()]
                w = np.dtype(dtype).itemsize
                if any(len(e) > w for e in enc):
                    raise InputError(f"Column {name!r} has strings longer than its FITS width {w}.")
                rec[key] = np.array(enc, dtype=dtype)
                continue
            elif code == "L":
                rec[key] = np.array(
                    [b"\0" if x is None else (b"T" if x else b"F") for x in col.to_pylist()],
                    dtype="S1",
                )
                continue
            elif code in "ED":
                v = col.fill_null(math.nan).to_numpy(zero_copy_only=False)
            else:
                if col.null_count and null is None:
                    raise InputError(f"Column {name!r} has nulls but no FITS null value.")
                v = col.fill_null(pa.scalar(0 if null is None else null, col.type)).to_numpy(
                    zero_copy_only=False
                )
            if code == "L":  # bool arrays
                v = np.where(v, b"T", b"F")
            elif zero is not None:
                # Stored = physical - TZERO, in the signed (or unsigned byte) storage type.
                if zero == 2**63:
                    v = (v.astype(np.uint64) ^ np.uint64(1 << 63)).view(np.int64)
                else:
                    v = (v.astype(np.int64) - zero).astype(np.dtype(dtype).newbyteorder("="))
            rec[key] = v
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
    r = batch.column(ra).cast(pa.float64()).to_numpy(zero_copy_only=False)
    d = batch.column(dec).cast(pa.float64()).to_numpy(zero_copy_only=False)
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
    shift29 = 2 * (29 - max_order)
    # Pass 1: rows per cell at max_order.
    counts: dict[int, int] = {}
    for batch in source.batches():
        if batch.num_rows == 0:
            continue
        h = healpix29(*_radec(batch, ra, dec)) >> shift29
        cells, n = np.unique(h, return_counts=True)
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
        # Pass 2: route rows to their leaf, spilling to Arrow IPC files.
        buffers: dict[int, list[pa.RecordBatch]] = {}
        buffered = 0
        nflush = 0

        def flush() -> None:
            nonlocal buffered, nflush
            for leaf, parts in buffers.items():
                with ipc.new_file(spill / f"{leaf}.{nflush}.arrow", out_schema) as w:
                    for part in parts:
                        w.write_batch(part)
            buffers.clear()
            buffered = 0
            nflush += 1

        for batch in source.batches():
            if batch.num_rows == 0:
                continue
            batch = _conform(batch, source.schema)
            h29 = healpix29(*_radec(batch, ra, dec))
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
                with ipc.open_file(f) as r:
                    parts.extend(r.get_batch(k) for k in range(r.num_record_batches))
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


def _pick(
    schema: pa.Schema, given: str | None, hint: str | None, names: Sequence[str], what: str
) -> str:
    if given:
        if given not in schema.names:
            raise InputError(f"{what} column {given!r} is not in the source.")
        return given
    if hint and hint in schema.names:
        return hint
    found = [n for n in names if n in schema.names]
    if len(found) == 1 or (found and found[0].lower() == what.lower()):
        return found[0]
    raise InputError(
        f"Cannot tell the {what} column for a HATS output (candidates: {found or 'none'}); "
        f"pass {'ra_column' if what == 'RA' else 'dec_column'}=."
    )


def _fits_layout(source: _Source) -> tuple[dict[str, int], dict[str, int]]:
    """String widths and integer null values of a FITS output, in one pass.

    A string column takes its width from the source FITS ``TFORM`` or from its
    longest value. An integer column gets a null value only when it holds
    nulls: the type's minimum, or its maximum, whichever no value uses, so a
    real value is never read back as null. One pass over the string and
    integer columns finds both, when any are needed.
    """
    widths: dict[str, int] = {}
    pending: list[str] = []
    ints: dict[str, list[Any]] = {}  # name -> [has nulls, min, max]
    for f in source.schema:
        if pa.types.is_string(f.type) or pa.types.is_large_string(f.type):
            w = _string_width(f)
            if w is None:
                pending.append(f.name)
            else:
                widths[f.name] = w
        elif pa.types.is_integer(f.type) and f.nullable:
            ints[f.name] = [False, None, None]
    if pending or ints:
        for batch in source.batches([*pending, *ints]):
            for name in pending:
                lens = pc.binary_length(batch.column(name).cast(pa.binary()))
                m = pc.max(lens).as_py()
                if m is not None:
                    widths[name] = max(widths.get(name, 1), int(m))
            for name, stats in ints.items():
                col = batch.column(name)
                stats[0] = stats[0] or col.null_count > 0
                if pa.types.is_null(col.type):
                    continue
                extremes = pc.min_max(col)
                lo, hi = extremes["min"], extremes["max"]
                if lo.is_valid:
                    stats[1] = lo.as_py() if stats[1] is None else min(stats[1], lo.as_py())
                    stats[2] = hi.as_py() if stats[2] is None else max(stats[2], hi.as_py())
    nulls: dict[str, int] = {}
    for name, (has_nulls, lo, hi) in ints.items():
        if not has_nulls:
            continue
        info = np.iinfo(source.schema.field(name).type.to_pandas_dtype())
        if lo is None or lo > info.min:
            nulls[name] = int(info.min)
        elif hi < info.max:
            nulls[name] = int(info.max)
        else:
            raise InputError(
                f"Column {name!r} holds nulls and uses both the smallest and the largest "
                f"{source.schema.field(name).type} value, so FITS has no free null value "
                "(TNULL) for it. Fill its nulls, cast it to a wider integer or a float, or "
                "write Parquet instead."
            )
    return widths, nulls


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
    hats_max_rows: int = 1_000_000,
    hats_max_order: int = 10,
    keep_healpix29: bool = False,
    batch_rows: int = 262_144,
    spill_rows: int = 4_000_000,
    overwrite: bool = False,
    epoch: float | None = None,
) -> ConvertReport:
    """Convert a catalogue between FITS, Parquet, HATS and CSV (see module docs).

    ``columns`` selects (and orders) the columns; ``hdu`` names the FITS
    table HDU (default 1). For a HATS output, ``ra_column``/``dec_column``
    default to the source's HATS columns or the one obvious name, and
    ``epoch`` (a Julian year) is the coordinate epoch of the positions,
    recorded as ``hats_coordinate_epoch``; without it a HATS source's
    declared epoch is kept and other sources record none. A HATS source that
    declares another epoch, or an ``epoch`` with another output format, is
    an error.
    ``hats_max_rows`` is the partition size at which a HEALPix cell is split,
    down to ``hats_max_order``. ``batch_rows`` bounds the rows in memory per
    batch; ``spill_rows`` bounds the rows buffered before a HATS spill.
    ``overwrite`` replaces an existing output, once the new one is complete:
    a failed conversion leaves the old output in place.
    """
    for name, value, low in (
        ("hats_max_rows", hats_max_rows, 1),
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
    src_p, dst_p = Path(src), Path(dst)
    if not src_p.exists():
        raise InputError(f"Input '{src}' does not exist.")
    src_fmt = detect_format(src_p)
    dst_fmt = detect_format(dst_p, output=True)
    if epoch is not None and dst_fmt != "hats":
        raise OptionError(
            f"epoch is recorded only in a HATS output; '{dst}' is {dst_fmt}. Keep the epoch "
            "in a column, or write a .hats output."
        )
    if dst_p.exists() or dst_p.is_symlink():
        if not overwrite:
            raise InputError(
                f"Output '{dst}' exists; pass overwrite=True (--overwrite) to replace it."
            )
        if dst_p.resolve() == src_p.resolve():
            raise InputError("Input and output are the same path.")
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
            ra = _pick(source.schema, ra_column, source.props.get("hats_col_ra"), _RA_NAMES, "RA")
            dec = _pick(
                source.schema, dec_column, source.props.get("hats_col_dec"), _DEC_NAMES, "Dec"
            )
            tmp.mkdir(parents=True)
            rows, partitions = _write_hats(
                source,
                tmp,
                ra=ra,
                dec=dec,
                max_rows=hats_max_rows,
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
            writer = _FitsTableWriter(tmp, source.schema, *_fits_layout(source), "CATALOG")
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
