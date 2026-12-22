"""CSV and TSV catalogues: one reader, and one schema, for every command.

A column's type is the narrowest that holds every value in the file: integer,
float, boolean, else string.  Types are inferred from the first
:data:`SAMPLE_ROWS` rows and checked against the whole file, which is read
again to infer them when a later value does not fit or a column is blank
throughout the sample.  Gzip-compressed files (``.csv.gz``) are read too.  :data:`NULL_VALUES` and empty fields are null in every
column, and blank lines are skipped.  Dates stay strings.
"""

from __future__ import annotations

import csv
import functools
import gzip
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl

from .exceptions import InputError

#: File suffixes read as delimited text, and their separator.
CSV_SEPARATORS = {".csv": ",", ".tsv": "\t", ".tab": "\t"}
#: Field values read as null (with the empty field).
NULL_VALUES = ["null", "NULL", "None", "N/A", "n/a", "NA", "nan", "NaN", "NAN", "--"]
#: Rows whose values decide the column types, before the rest is checked.
SAMPLE_ROWS = 10_000


def scan_csv(path: str | Path) -> pl.LazyFrame:
    """A lazy frame of a CSV or TSV catalogue (see the module's rules)."""
    path = Path(path)
    status = path.stat()
    names = _header(path)
    try:
        if any(name != name.strip() for name in names):
            return _padded(path)
        schema, blank = _schema(str(path), status.st_size, status.st_mtime_ns)
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise InputError(f"Could not read {path}: {str(exc).strip().splitlines()[0]}") from exc
    frame = pl.scan_csv(path, schema=schema, **_options(path))
    return frame.filter(~pl.all_horizontal(pl.all().is_null())) if blank else frame


def csv_batches(
    path: str | Path, columns: list[str] | None, batch_rows: int
) -> Iterator[pl.DataFrame]:
    """The rows of a CSV catalogue in file order, ``batch_rows`` at a time."""
    frame = scan_csv(path)
    if columns is not None:
        frame = frame.select(columns)
    yield from frame.collect_batches(chunk_size=batch_rows, maintain_order=True)


def _separator(path: Path) -> str:
    return CSV_SEPARATORS[Path(path.name.lower().removesuffix(".gz")).suffix]


def _options(path: Path) -> dict[str, Any]:
    # ``glob=False``: brackets in a file name are part of the name.
    return {
        "separator": _separator(path),
        "null_values": NULL_VALUES,
        "glob": False,
    }


def _header(path: Path) -> list[str]:
    """The column names; a header that leaves them ambiguous is refused."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rt", newline="", encoding="utf-8-sig", errors="replace") as handle:
            names = next(csv.reader(handle, delimiter=_separator(path)), [])
    except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise InputError(f"Could not read {path}: {exc}") from exc
    if names and names[0].lstrip().startswith("#"):
        raise InputError(
            f"{path} starts with a '#' line: remove the comment lines above the header, and "
            "any '#' before the first column name."
        )
    stripped = [name.strip() for name in names]
    repeated = sorted({name for name in stripped if stripped.count(name) > 1})
    if repeated:
        raise InputError(f"{path} has several columns named {', '.join(map(repr, repeated))}.")
    return names


def _padded(path: Path) -> pl.LazyFrame:
    """A file written with spaces around its fields (``id, ra, dec``), read in memory."""
    options = {k: v for k, v in _options(path).items() if k != "null_values"}
    text = pl.scan_csv(path, infer_schema=False, **options).collect()
    text.columns = [name.strip() for name in text.columns]
    clean = text.select(pl.all().str.strip_chars()).write_csv().encode()
    frame = pl.read_csv(clean, infer_schema_length=None, null_values=NULL_VALUES)
    return frame.filter(~pl.all_horizontal(pl.all().is_null())).lazy()


@functools.lru_cache(maxsize=64)
def _schema(name: str, size: int, mtime_ns: int) -> tuple[pl.Schema, bool]:
    """The column types, and whether there are blank lines (cached until the file changes)."""
    path = Path(name)
    options = _options(path)
    sample = pl.scan_csv(path, infer_schema_length=SAMPLE_ROWS, **options)
    schema = sample.collect_schema()
    try:
        head = sample.head(SAMPLE_ROWS).collect()
        # A column without a value in the sample has no type yet.
        untyped = head.height == SAMPLE_ROWS and any(c.null_count() == c.len() for c in head)
        blank = _parse(path, schema) if not untyped else None
    except pl.exceptions.ComputeError:
        blank = None
    if blank is None:
        schema = pl.scan_csv(path, infer_schema_length=None, **options).collect_schema()
        blank = _parse(path, schema)
    wide = [column for column, dtype in schema.items() if dtype == pl.Int128]
    for column in wide:
        # Above the Int64 range: UInt64, or a string (exact) beyond that.
        try:
            _parse(path, trial := pl.Schema({**schema, column: pl.UInt64()}))
        except pl.exceptions.ComputeError:
            trial = pl.Schema({**schema, column: pl.String()})
        schema = trial
    return schema, blank


def _parse(path: Path, schema: pl.Schema) -> bool:
    """Parse the whole file as ``schema``: whether it has blank lines, or an error."""
    if not schema:
        return False
    frame = pl.scan_csv(path, schema=schema, **_options(path))
    blank = frame.select(pl.all_horizontal(pl.all().is_null()).any())
    return bool(blank.collect(engine="streaming").item())
