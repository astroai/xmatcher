"""CSV and TSV catalogues: one reader, and one schema, for every command.

A column's type is the narrowest that holds every value in the file: integer,
float, boolean, else string; numbers may have a plus sign, or be ``Inf``.  Types are inferred from the first
:data:`SAMPLE_ROWS` rows and checked against the whole file, which is read
again to infer them when a later value does not fit or a column is blank
throughout the sample.  A column of integers written with leading zeros
(``00123``) is one of identifiers, and stays a string.  Gzip-compressed files
(``.csv.gz``) are read too.  :data:`NULL_VALUES` and empty fields are null in
every column, and blank lines are skipped.  Dates stay strings.
"""

from __future__ import annotations

import csv
import functools
import gzip
import io
import re
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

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
        schema, blank, comment = _schema(str(path), status.st_size, status.st_mtime_ns)
    except (pl.exceptions.PolarsError, OSError) as exc:
        reason = _quote_problem(path) or str(exc).strip().splitlines()[0]
        raise InputError(f"Could not read {path}: {reason}") from exc
    if comment:
        raise _comment_error(path)
    frame = pl.scan_csv(path, schema=schema, **_options(path))
    return frame.filter(~pl.all_horizontal(pl.all().is_null())) if blank else frame


def _quote_problem(path: Path) -> str | None:
    """What is wrong with the quotation marks of a file that cannot be read, if they are."""
    mark = re.escape(_separator(path))
    field = rf'(?:"(?:[^"]|"")*"|[^"{mark}]*)'
    line_of_fields = re.compile(rf"{field}(?:{mark}{field})*")
    try:
        with _open_text(path) as lines:
            for number, line in enumerate(lines, start=1):
                text = line.rstrip("\r\n")
                if '"' in text and not line_of_fields.fullmatch(text):
                    return (
                        f"line {number} has a quotation mark inside a field ({text[:60]}). A field "
                        'that holds one is written in quotes, with the mark doubled: "5"" lens".'
                    )
    except (OSError, EOFError, zlib.error):
        pass  # the file itself is damaged, as the first error says
    return None


def _comment_error(path: Path) -> InputError:
    return InputError(f"{path} has '#' comment lines below its header: remove them.")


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


def _open_text(path: Path) -> IO[str]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    return opener(path, "rt", newline="", encoding="utf-8-sig", errors="replace")


def _header(path: Path) -> list[str]:
    """The column names; a header that leaves them ambiguous is refused."""
    try:
        with _open_text(path) as handle:
            names = next(csv.reader(handle, delimiter=_separator(path)), [])
    except (EOFError, zlib.error, gzip.BadGzipFile) as exc:
        raise InputError(f"Could not read {path}: {exc}") from exc
    if names and names[0].lstrip().startswith("#"):
        raise InputError(
            f"{path} starts with a '#' line: remove the comment lines above the header, and "
            "any '#' before the first column name."
        )
    other = next((c for c in ";|,\t" if len(names) == 1 and c in names[0]), None)
    if other:
        raise InputError(
            f"{path} has a single column, {names[0]!r}, which looks like several separated by "
            f"{other!r}: xmatcher reads commas in a .csv file and tabs in a .tsv file."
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
    options = {"null_values": NULL_VALUES}
    schema, _, comment = _infer(clean, options)
    if comment:
        raise _comment_error(path)
    frame = pl.read_csv(clean, schema=schema, **options)
    return frame.filter(~pl.all_horizontal(pl.all().is_null())).lazy()


@functools.lru_cache(maxsize=64)
def _schema(name: str, size: int, mtime_ns: int) -> tuple[pl.Schema, bool, bool]:
    """:func:`_infer` of a file (cached until the file changes)."""
    path = Path(name)
    return _infer(path, _options(path))


def _infer(source: Path | bytes, options: dict[str, Any]) -> tuple[pl.Schema, bool, bool]:
    """The column types, and whether there are blank lines and comment lines."""
    sample = _scan(source, options, infer_schema_length=SAMPLE_ROWS)
    schema = sample.collect_schema()
    try:
        head = sample.head(SAMPLE_ROWS).collect()
        # A column without a value in the sample has no type yet.
        untyped = head.height == SAMPLE_ROWS and any(c.null_count() == c.len() for c in head)
        found = _parse(source, schema, options) if not untyped else None
    except pl.exceptions.ComputeError:
        found = None
    if found is None:
        schema = _scan(source, options, infer_schema_length=None).collect_schema()
        found = _parse(source, schema, options)
    wide = [column for column, dtype in schema.items() if dtype == pl.Int128]
    for column in wide:
        # Above the Int64 range: UInt64, or a string (exact) beyond that.
        try:
            _parse(source, trial := pl.Schema({**schema, column: pl.UInt64()}), options)
        except pl.exceptions.ComputeError:
            trial = pl.Schema({**schema, column: pl.String()})
        schema = trial
    schema = pl.Schema({**schema, **_signed(source, schema, options)})
    return pl.Schema({**schema, **_zero_padded(source, schema, options)}), *found


def _scan(source: Path | bytes, options: dict[str, Any], **inference: Any) -> pl.LazyFrame:
    given = io.BytesIO(source) if isinstance(source, bytes) else source
    return pl.scan_csv(given, **inference, **options)


def _parse(source: Path | bytes, schema: pl.Schema, options: dict[str, Any]) -> tuple[bool, bool]:
    """Parse the whole file as ``schema``: whether it has blank and comment lines, or an error."""
    if not schema:
        return False, False
    blank = pl.all_horizontal(pl.all().is_null())
    comment = pl.lit(False)
    first, *others = schema
    if schema[first] == pl.String and others:
        alone = pl.all_horizontal(pl.col(others).is_null())
        comment = pl.col(first).str.starts_with("#") & alone
    found = _scan(source, options, schema=schema).select(
        blank.any().alias("blank"), comment.any().alias("comment")
    )
    blanks, comments = found.collect(engine="streaming").row(0)
    return bool(blanks), bool(comments)


def _signed(
    source: Path | bytes, schema: pl.Schema, options: dict[str, Any]
) -> dict[str, pl.DataType]:
    """The types of the number columns that polars takes for text: ``+2``, ``Inf``."""
    text = [name for name, dtype in schema.items() if dtype == pl.String]
    rows = _scan(source, options, schema=schema)
    types: dict[str, pl.DataType] = {}
    # The first rows rule out most columns of words, before the whole file is read.
    for part in (rows.head(SAMPLE_ROWS), rows):
        if not text:
            return {}
        number, marked = r"(?i)^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$", r"(?i)^(\+|[+-]?inf)"
        columns = pl.col(text).str
        found = pl.concat(
            [
                part.select(query)
                for query in (
                    (columns.contains(number) | columns.contains(r"(?i)^[+-]?inf(inity)?$")).all(),
                    columns.contains(marked).any(),
                    columns.contains(r"^[+-]?\d+$").all(),
                )
            ]
        ).collect(engine="streaming")
        types = {
            name: pl.Int64() if whole else pl.Float64()
            for name, (numeric, signed, whole) in found.to_dict(as_series=False).items()
            if numeric and signed
        }
        text = list(types)
    for name, dtype in list(types.items()):
        try:
            _parse(source, pl.Schema({**schema, name: dtype}), options)
        except pl.exceptions.ComputeError:  # integers above the Int64 range stay exact
            del types[name]
    return types


def _zero_padded(
    source: Path | bytes, schema: pl.Schema, options: dict[str, Any]
) -> dict[str, pl.String]:
    """The integer columns with values such as ``00123``, as strings."""
    text = {name: pl.String() for name, dtype in schema.items() if dtype.is_integer()}
    if not text:
        return {}
    rows = _scan(source, options, schema=pl.Schema({**schema, **text}))
    padded = rows.select(pl.col(list(text)).str.contains(r"^[+-]?0[0-9]").any())
    found = padded.collect(engine="streaming").row(0, named=True)
    return {name: text[name] for name, value in found.items() if value}
