"""Memory-bounded repairs of the shared HATS trees (``repair_upstream_hats.py`` runs them).

A repair never deletes or replaces a file or directory that it was not told
to: staging directories, backup paths and backed-up files must be new, and an
existing staged tree is replaced only with ``overwrite=True``.

* **String photometry/morphology numeric rebuild**
  (:func:`repair_string_photometry_tree`): converts scalar or space/comma-
  separated vector string columns (such as J-PLUS DR3 12-band and J-PAS e2DR
  57-band ``MAG_*`` / ``FLAGS`` / ``CLASS_STAR``) into native numeric Parquet
  types (``Int64``, ``Float32``/``Float64``, ``List(Int32)``,
  ``List(Float32)``) batch by batch, turning placeholder values of
  magnitudes and other non-linear quantities into Parquet ``null`` (fluxes
  and inverse variances keep every finite value).
* **Deterministic native-ID deduplication** (:func:`deduplicate_hats_tree`):
  deduplicates within and across partitions on single or composite native keys
  with an external hash partition of the keys, retaining the row with the most
  finite science values (deterministic first-row tie-break) and updating
  ``hats_nrows``, the partition indexes, and ``_common_metadata``/``_metadata``.
* **Purely additive public ACL repair** (:func:`fix_acl_public`): adds
  ``o+rX`` without altering owner, group, or setgid bits.
* **Zero-rewrite additive HATS v1.0 metadata upgrade**
  (:func:`upgrade_hats_metadata_additive`): writes
  ``hats.properties`` (preserving legacy ``properties`` untouched), adds
  ``hats_coordinate_epoch`` / ``hats_cols_survey_id``, and optionally generates
  ``dataset/_common_metadata`` + ``dataset/_metadata`` from Parquet footers.
* **Surgical partition-only repair** (:func:`repair_partitions_surgical`):
  streams partitions in bounded batches to find and atomically rewrite *only*
  the handful of files with a wrong or null ``_healpix_29`` or IDs duplicated
  within one partition (across its files), leaving untouched TB partitions
  unmodified. Duplicates across partitions need :func:`deduplicate_hats_tree`.
* **Stage-verify-swap** (:func:`verify_and_swap_staged_tree`): runs
  :func:`xmatcher.hats_qa.qa_hats` on the staged directory and renames it into
  place, keeping the old tree as a backup, only if QA passes.
"""

from __future__ import annotations

import errno
import filecmp
import logging
import os
import secrets
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from xmatcher.community import read_properties
from xmatcher.exceptions import CrossMatchError
from xmatcher.hats_native import _pixel_parquet_files, list_hats_pixels
from xmatcher.hats_properties import (
    format_epoch,
    partition_info,
    write_dataset_metadata,
    write_text_atomic,
)
from xmatcher.hats_qa import (
    _TEXT_TOKENS,
    _is_arrow_string_or_binary,
    _is_string_photometry,
    _name_tokens,
    qa_hats,
)
from xmatcher.healpix import HEALPIX29, ORDER29, healpix
from xmatcher.storage import assert_writable

logger = logging.getLogger(__name__)

_BATCH_SIZE = 262_144
_DEFAULT_FLOAT_SENTINELS = (-9999.0, -999.0, -99.0, 99.0, 99.9, 99.99)
_AUX_COPY_FILES = (
    "point_map.fits",
    "skymap.fits",
    "skymap.2.fits",
    "skymap.4.fits",
    "skymap.6.fits",
    "skymap.8.fits",
)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_parquet(df: pl.DataFrame, target: Path) -> None:
    """Replace the Parquet file ``target`` with ``df``, keeping its schema, version and mode.

    Every file of a tree has one Parquet schema: a rewrite that would change
    it raises and leaves ``target`` as it was.
    """
    old = pq.ParquetFile(target)
    schema, version = old.schema_arrow, old.metadata.format_version
    paths = [old.schema.column(i).path for i in range(len(old.schema))]
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        table = df.select(schema.names).to_arrow().cast(schema)
        pq.write_table(
            table.replace_schema_metadata(schema.metadata),
            tmp,
            version=version if version in {"1.0", "2.4", "2.6"} else "2.6",
            # Older writers name the elements of a list ``item``, newer ones ``element``.
            use_compliant_nested_type=not any(path.endswith(".list.item") for path in paths),
        )
        if not pq.ParquetFile(tmp).schema.equals(old.schema):
            raise CrossMatchError(f"rewriting {target} would change its Parquet schema")
        os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
        _fsync_file(tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _parse_properties_lines(path: Path) -> list[tuple[str | None, str]]:
    """Preserve comments and key order from an existing properties file."""
    out: list[tuple[str | None, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            out.append((None, line))
        else:
            key, _, val = line.partition("=")
            out.append((key.strip(), val.strip()))
    return out


def _render_properties(
    base_lines: list[tuple[str | None, str]],
    updates: dict[str, str],
) -> str:
    seen: set[str] = set()
    rendered: list[str] = []
    if not base_lines or (base_lines[0][0] is not None):
        rendered.append("#HATS catalog")
    for key, val in base_lines:
        if key is None:
            rendered.append(val)
        elif key in updates:
            rendered.append(f"{key}={updates[key]}")
            seen.add(key)
        else:
            rendered.append(f"{key}={val}")
            seen.add(key)
    for key, val in updates.items():
        if key not in seen:
            rendered.append(f"{key}={val}")
    return "\n".join(rendered) + "\n"


#: Partition indexes a tree may carry; repairs update each one that exists.
_PARTITION_INDEXES = (
    "partition_info.csv",
    "partition_info.parquet",
    "dataset/partition_info.csv",
    "dataset/partition_info.parquet",
)


def _atomic_write_index(frame: pl.DataFrame, target: Path) -> None:
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        if target.suffix == ".parquet":
            frame.write_parquet(tmp)
        else:
            frame.write_csv(tmp)
        if target.exists():
            os.chmod(tmp, stat.S_IMODE(os.stat(target).st_mode))
        _fsync_file(tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_index(path: Path, cells: Sequence[tuple[int, int]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """A partition index and its ``Norder``/``Npix`` keys.

    It must list exactly ``cells``, besides partitions without rows (``count`` 0).
    """
    index = pl.read_parquet(path, glob=False) if path.suffix == ".parquet" else pl.read_csv(path)
    names = {c.lower(): c for c in index.columns}
    if "norder" not in names or "npix" not in names:
        raise CrossMatchError(f"{path} has no Norder/Npix columns; cannot update it")
    keys = index.select(
        pl.col(names["norder"]).cast(pl.Int64).alias("Norder"),
        pl.col(names["npix"]).cast(pl.Int64).alias("Npix"),
    )
    counts = index[names["count"]].to_list() if "count" in names else [None] * index.height
    on_disk = set(cells)
    listed = [
        cell
        for cell, count in zip(keys.rows(), counts, strict=True)
        if count != 0 or cell in on_disk
    ]
    if sorted(listed) != sorted(cells):
        raise CrossMatchError(f"{path} does not list the partitions on disk; cannot update it")
    return index, keys


def _update_partition_indexes(root: Path, parts: list[tuple[int, int, Path]]) -> list[str]:
    """Rewrite every partition index ``root`` has, each in its own format and columns.

    A reader that prefers ``partition_info.parquet`` must see the same counts
    as one reading ``partition_info.csv``. The per-partition statistics a
    repair changes (``Nfiles``, ``file_size``, ``count``, any case) are
    recomputed from the footers; every other column keeps its values. A tree
    with no index gets a root ``partition_info.csv``. An index that does not
    list exactly the partitions on disk raises. Returns the indexes written,
    relative to ``root``.
    """
    stats = partition_info(root, parts)
    present = [rel for rel in _PARTITION_INDEXES if (root / rel).is_file()]
    if not present:
        _atomic_write_index(stats, root / "partition_info.csv")
        return ["partition_info.csv"]
    cells = stats.select("Norder", "Npix").rows()
    for rel in present:
        path = root / rel
        old, keys = _read_index(path, cells)
        joined = (
            keys.with_row_index("_row").join(stats, on=["Norder", "Npix"], how="left").sort("_row")
        )
        refreshed = {"nfiles": "Nfiles", "file_size": "file_size", "count": "count"}
        _atomic_write_index(
            old.with_columns(
                pl.coalesce(joined[refreshed[c.lower()]].cast(old.schema[c]), old[c]).alias(c)
                for c in old.columns
                if c.lower() in refreshed
            ),
            path,
        )
    return present


def _stage_partition_indexes(src: Path, dst: Path, dst_parts: list[tuple[int, int, Path]]) -> None:
    """Give a staged rebuild the partition indexes ``src`` has, with fresh statistics."""
    for rel in _PARTITION_INDEXES:
        if (src / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
    _update_partition_indexes(dst, dst_parts)


def _stage_properties(
    src: Path, dst: Path, rows: int, *, epoch: float | None, survey_id: Sequence[str] | None
) -> None:
    """The properties of a staged rebuild: those of ``src``, with what the rebuild changes.

    The staged tree is new: HATS v1.0 names its properties ``hats.properties``
    (hats >= 0.12 reads no other name), so no legacy copy is written.
    """
    source = src / "hats.properties"
    if not source.is_file():
        source = src / "properties"
    base_lines = _parse_properties_lines(source) if source.is_file() else []
    updates = {
        "hats_nrows": str(rows),
        "hats_ordering": "NESTED",
        **_v1_update(base_lines),
    }
    if epoch is not None:
        updates["hats_coordinate_epoch"] = format_epoch(epoch)
    if survey_id:
        updates["hats_cols_survey_id"] = " ".join(survey_id)
    write_text_atomic(_render_properties(base_lines, updates), dst / "hats.properties")


def _v1_update(base_lines: list[tuple[str | None, str]]) -> dict[str, str]:
    """``hats_version=v1.0`` for a tree with no version or a v0 one; later versions stay."""
    version = dict(base_lines).get("hats_version", "")
    return {"hats_version": "v1.0"} if version.lstrip("v").split(".")[0] in ("", "0") else {}


def _copy_aux_files(src: Path, dst: Path) -> None:
    for name in _AUX_COPY_FILES:
        p = src / name
        if p.is_file():
            shutil.copy2(p, dst / name)


def _overlap(a: Path, b: Path) -> bool:
    """True when resolved paths ``a`` and ``b`` are equal or one contains the other."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _check_staging(src: Path, dst: Path, label: str, *, overwrite: bool) -> None:
    """Refuse a staging directory ``dst`` whose use could lose data.

    It may not be the source ``src``, lie inside it or contain it, and it may
    not exist already, unless it is empty or, with ``overwrite``, a HATS tree.
    """
    if _overlap(src, dst):
        raise CrossMatchError(
            f"{label}: the staging directory {dst} must not be, lie inside or contain "
            f"the source tree {src}"
        )
    assert_writable(dst, f"{label} staging directory")
    if not dst.exists():
        return
    if not dst.is_dir():
        raise CrossMatchError(f"{label}: the staging path {dst} is not a directory")
    if not any(dst.iterdir()):
        return
    if read_properties(dst) is None:
        raise CrossMatchError(
            f"{label}: the staging directory {dst} is not empty and holds no HATS tree; "
            "choose a new directory"
        )
    if not overwrite:
        raise CrossMatchError(
            f"{label}: the staging directory {dst} already holds a HATS tree; choose a new "
            "directory, or pass overwrite=True to replace that tree"
        )


@contextmanager
def _staged(src: Path, dst: Path, label: str, *, overwrite: bool) -> Iterator[Path]:
    """A new directory beside ``dst`` to build in; it becomes ``dst`` when the block ends.

    A block that fails leaves ``dst`` as it was and removes only what it built.
    """
    _check_staging(src, dst, label, overwrite=overwrite)
    dst.parent.mkdir(parents=True, exist_ok=True)
    work = dst.parent / f".{dst.name}.building-{os.getpid()}-{secrets.token_hex(4)}"
    work.mkdir()
    try:
        yield work
        _check_staging(src, dst, label, overwrite=overwrite)
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(work, dst)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


# --------------------------------------------------------------------------- #
# 1. String photometry / morphology numeric rebuild (J-PLUS, J-PAS, generic)
# --------------------------------------------------------------------------- #
_LIST_KINDS = ("list_int", "list_float")
#: Text that means "no value" rather than a number that failed to parse.
_NULL_TEXT = frozenset({"", "nan", "-nan", "null", "none", "na", "n/a", "-", "--", "---"})
_SAMPLE_FILES = 16
_SAMPLE_ROWS = 4096


def _value_class(col: str) -> tuple[bool, bool, bool]:
    """``(linear, is_mag, is_err)`` from the words of a column name.

    Fluxes and inverse variances are linear: any value, ``-99`` and ``99``
    included, can be a measurement, so placeholder values are never
    cleaned from them. Magnitudes (and their errors) take the magnitude
    placeholders; other quantities (``CLASS_STAR``) the plain ones.
    """
    tokens = _name_tokens(col)
    linear = any("flux" in t or t == "ivar" for t in tokens)
    is_mag = not linear and any(t.endswith("mag") or t == "magerr" for t in tokens)
    is_err = any(t in ("err", "error", "magerr", "sig", "sigma") for t in tokens) or (
        is_mag and tokens[:1] == ["e"]  # VizieR's e_Gmag
    )
    return linear, is_mag, is_err


def _clean_float_expr(
    expr: pl.Expr,
    *,
    linear: bool = False,
    sentinels: Sequence[float] = _DEFAULT_FLOAT_SENTINELS,
    is_mag: bool = False,
    is_err: bool = False,
) -> pl.Expr:
    """Turn NaN/Inf into ``null``; for non-linear quantities also placeholders.

    A linear quantity (flux, inverse variance) keeps every finite value.
    Otherwise numeric ``sentinels`` and values ``<= -1e8`` become null, a
    magnitude ``>= 98.9`` too, and an error must also be positive.
    """
    bad = ~expr.is_finite()
    if not linear:
        bad = bad | (expr <= -1.0e8)
        for s in sentinels:
            bad = bad | ((expr - float(s)).abs() <= 1e-4)
        if is_mag:
            bad = bad | (expr >= 98.9)
        if is_err:
            bad = bad | (expr <= 0.0) | (expr >= 98.9)
    return pl.when(bad).then(None).otherwise(expr)


def _cleaned_text(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .cast(pl.String)
        .str.strip_chars(" \t\r\n[]()")
        .str.replace_all(",", " ")
        .str.replace_all(r"\s+", " ")
    )


def _int_expr(text: pl.Expr, dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
    """Integer text exactly (no float round trip for 64-bit ids); ``"9.0"`` via float.

    Text that is no whole number of the type (``"9.7"``, an overflow) becomes null.
    """
    num = text.cast(pl.Float64, strict=False)
    via_float = pl.when(num.is_finite() & (num == num.round(0))).then(num).otherwise(None)
    return pl.coalesce(text.cast(dtype, strict=False), via_float.cast(dtype, strict=False))


def _number_expr(text: pl.Expr, kind: str, float_dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
    """The number that ``text`` spells, before any cleaning; null when it spells none."""
    if kind.endswith("_int"):
        return _int_expr(text, pl.Int64 if kind == "scalar_int" else pl.Int32)
    return text.cast(float_dtype, strict=False)


def _lost_text(frame: pl.DataFrame, col: str, kind: str, null_text: frozenset[str]) -> str | None:
    """The first value of ``col`` that the cast would drop although it is not a "no value" text."""
    text = frame.select(_cleaned_text(col).alias("text").drop_nulls()).lazy()
    if kind in _LIST_KINDS:
        text = text.select(pl.col("text").str.split(" ").explode())
    lost = (
        text.filter(
            _number_expr(pl.col("text"), kind, pl.Float64).is_null()
            & ~pl.col("text").str.to_lowercase().is_in(list(null_text))
        )
        .head(1)
        .collect()
    )
    return lost.item() if lost.height else None


def _build_cast_expr(
    col: str,
    *,
    kind: str,
    float_dtype: pl.DataType | type[pl.DataType] = pl.Float32,
    sentinels: Sequence[float] = _DEFAULT_FLOAT_SENTINELS,
) -> pl.Expr:
    """Build a vectorized Polars expression converting a string column to numeric/list."""
    linear, is_mag, is_err = _value_class(col)

    def clean(e: pl.Expr) -> pl.Expr:
        return _clean_float_expr(
            e, linear=linear, sentinels=sentinels, is_mag=is_mag and not is_err, is_err=is_err
        )

    text = _cleaned_text(col)
    if kind == "scalar_int":
        return _number_expr(text, kind, float_dtype).alias(col)
    if kind == "scalar_float":
        return clean(_number_expr(text, kind, float_dtype)).alias(col)
    if kind in _LIST_KINDS:
        element = _number_expr(pl.element(), kind, float_dtype)
        if kind == "list_float":
            element = clean(element)
        return (
            pl.when(text.str.len_bytes() > 0)
            .then(text.str.split(" ").list.eval(element))
            .otherwise(None)
            .alias(col)
        )
    raise ValueError(f"Unsupported cast kind: {kind!r}")


def _sample_text(files: Sequence[Path], columns: Sequence[str]) -> dict[str, list[str]]:
    """Up to ``_SAMPLE_ROWS`` values of each column from files spread over the tree."""
    out: dict[str, list[str]] = {c: [] for c in columns}
    if not columns or not files:
        return out
    picks = sorted({int(i) for i in np.linspace(0, len(files) - 1, num=_SAMPLE_FILES)})
    for i in picks:
        pf = pq.ParquetFile(files[i])
        present = [c for c in columns if c in pf.schema_arrow.names]
        if not present or pf.metadata.num_rows == 0:
            continue
        batch = next(pf.iter_batches(batch_size=_SAMPLE_ROWS, columns=present))
        frame = cast(pl.DataFrame, pl.from_arrow(batch))
        for c in present:
            out[c].extend(str(v) for v in frame[c].drop_nulls().to_list())
    return out


def _numeric_arity(values: Sequence[str]) -> int | None:
    """Largest token count of number-like text, or ``None`` when the text is not numeric.

    Text holds numbers when at least one token parses and every other token
    is a "no value" spelling (``""``, ``"nan"``, ``"--"``, ...); a word such as
    ``"AB"`` or ``"mag"`` makes it text, never a column to cast.
    """
    tokens: list[str] = []
    arity = 0
    for raw in values:
        parts = [t for t in str(raw).strip().strip("[]()").replace(",", " ").split() if t]
        arity = max(arity, len(parts))
        tokens.extend(parts)
    if not tokens:
        return None
    parsed = pl.Series(tokens, dtype=pl.String).cast(pl.Float64, strict=False)
    failed = [t for t, v in zip(tokens, parsed.to_list(), strict=True) if v is None]
    if len(failed) == len(tokens) or any(t.lower() not in _NULL_TEXT for t in failed):
        return None
    return arity


def _scalar_violations(frame: pl.DataFrame, scalar_cols: Sequence[str]) -> str | None:
    """The first scalar column holding several numbers in one value, if any."""
    for col in scalar_cols:
        if (
            frame[col].dtype == pl.String
            and frame.select(_cleaned_text(col).str.contains(" ").any()).item()
        ):
            return col
    return None


def _cast_strings(
    src: Path, exprs: Sequence[pl.Expr], col_kinds: dict[str, str], null_text: frozenset[str]
) -> Callable[[pa.RecordBatch, int], pa.Table]:
    """A ``_stream_file`` converter applying the cast ``exprs`` to each batch of ``src``.

    A value that the cast of its column would lose raises.
    """
    scalar_cols = [col for col, kind in col_kinds.items() if kind not in _LIST_KINDS]

    def convert(batch: pa.RecordBatch, offset: int) -> pa.Table:
        frame = cast(pl.DataFrame, pl.from_arrow(batch))
        if bad := _scalar_violations(frame, scalar_cols):
            raise CrossMatchError(
                f"column {bad!r} of {src} holds several numbers in one value; "
                "pass it in list_float_cols or list_int_cols"
            )
        for col, kind in col_kinds.items():
            lost = _lost_text(frame, col, kind, null_text)
            if lost is not None:
                number = "a number" if kind.endswith("_float") else "an integer of its type"
                raise CrossMatchError(
                    f"column {col!r} of {src} holds {lost!r}, which is not {number}; add it to "
                    "null_text if it means 'no value', or pass auto_detect_string_cols=False "
                    "and name only the columns to cast"
                )
        cast_table = frame.with_columns(exprs).to_arrow()
        # Only the cast columns change: the others keep their Arrow type, and all their metadata.
        fields = [
            cast_table.schema.field(f.name).with_metadata(f.metadata) if f.name in col_kinds else f
            for f in batch.schema
        ]
        return pa.table(
            [cast_table[f.name] if f.name in col_kinds else batch[f.name] for f in fields],
            schema=pa.schema(fields, metadata=batch.schema.metadata),
        )

    return convert


def _stream_file(src: Path, dst: Path, convert: Callable[[pa.RecordBatch, int], pa.Table]) -> int:
    """Rewrite one Parquet file batch by batch through ``convert``; return the rows written.

    ``convert`` gets each batch and the index of its first row in the file.
    The output is written to a temporary file and renamed into place.
    """
    pf = pq.ParquetFile(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    writer: pq.ParquetWriter | None = None
    rows = 0
    offset = 0
    try:
        for batch in pf.iter_batches(batch_size=_BATCH_SIZE):
            table = convert(batch, offset)
            offset += batch.num_rows
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema)
            writer.write_table(table.cast(writer.schema))
            rows += table.num_rows
        if writer is None:  # a file with no rows keeps its (converted) schema
            schema = pf.schema_arrow
            empty = pa.RecordBatch.from_arrays(
                [pa.array([], type=fld.type) for fld in schema], schema=schema
            )
            pq.write_table(convert(empty, 0), tmp)
        else:
            writer.close()
            writer = None
        _fsync_file(tmp)
        os.replace(tmp, dst)
    except BaseException:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
        raise
    return rows


def repair_string_photometry_tree(
    src_path: str | Path,
    staging_dir: str | Path,
    *,
    epoch: float | None = None,
    survey_id: Sequence[str] | None = None,
    scalar_int_cols: Sequence[str] = (),
    scalar_float_cols: Sequence[str] = (),
    list_int_cols: Sequence[str] = (),
    list_float_cols: Sequence[str] = (),
    auto_detect_string_cols: bool = True,
    float_precision: str = "float32",
    sentinels: Sequence[float] = _DEFAULT_FLOAT_SENTINELS,
    null_text: Sequence[str] = (),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Rebuild a HATS tree into ``staging_dir`` with string phot/morph cols cast to numeric.

    Handles both scalar numeric strings (e.g. ``CLASS_STAR``, ``TILE_ID``,
    ``NUMBER``, scalar ``MAG_*``) and space/comma-separated per-filter array
    strings (e.g. J-PLUS 12-band and J-PAS 57-band ``MAG_*`` -> ``List(Float32)``,
    ``FLAGS`` / ``MASK_FLAGS`` -> ``List(Int32)``). Empty and ``NaN`` text
    becomes Parquet ``null``; so do the placeholder ``sentinels`` (``-99``,
    ``99``, ``-999``, ...) of magnitudes, their errors and other non-linear
    quantities, but never of fluxes or inverse variances.

    Auto-detection reads every file's footer schema and casts a string column
    only when ``qa-hats`` would flag it as text photometry (``MAG_*``,
    ``FLUX_*``, ``CLASS_STAR``; never ``*_NAME``, ``*_ID``, ``*_UNIT``, ...),
    or it is a ``FLAGS``-like, ``TILE_ID`` or ``NUMBER`` column, and only when
    values sampled across the tree are numbers; a column whose sample holds
    several numbers per value becomes a list. A scalar column that turns out
    to hold several numbers in one value raises instead of losing them, and
    so does text that is neither a number nor a "no value" spelling (``""``,
    ``nan``, ``null``, ``--``, ... and those in ``null_text``, any case).
    Files are rewritten batch by batch.

    ``staging_dir`` must be new or empty; ``overwrite`` lets it replace an
    earlier staged HATS tree. It appears only once the rebuild is complete.
    """
    src = Path(src_path).expanduser().resolve()
    dst = Path(staging_dir).expanduser().resolve()
    if not src.is_dir():
        raise CrossMatchError(f"Source HATS directory does not exist: {src}")
    parts = list_hats_pixels(src)
    if not parts:
        raise CrossMatchError(f"No HATS partitions found under {src}")
    _check_staging(src, dst, "repair_string_photometry_tree", overwrite=overwrite)

    f_dtype = pl.Float64 if float_precision == "float64" else pl.Float32
    files = [f for _, _, ppath in parts for f in _pixel_parquet_files(ppath)]
    names: set[str] = set()
    string_cols: list[str] = []
    for f in files:
        for fld in pq.read_schema(f):
            names.add(fld.name)
            if _is_arrow_string_or_binary(fld.type) and fld.name not in string_cols:
                string_cols.append(fld.name)

    col_kinds: dict[str, str] = {}
    for kind, cols in (
        ("scalar_int", scalar_int_cols),
        ("scalar_float", scalar_float_cols),
        ("list_int", list_int_cols),
        ("list_float", list_float_cols),
    ):
        for c in cols:
            if c not in names:
                raise CrossMatchError(f"{kind} column {c!r} is not in the tree {src}")
            col_kinds[c] = kind

    not_numeric: list[str] = []
    if auto_detect_string_cols:
        candidates: dict[str, str] = {}
        for col in string_cols:
            if col in col_kinds:
                continue
            tokens = _name_tokens(col)
            if col.upper() in ("TILE_ID", "NUMBER") or (
                any(t.startswith("flag") for t in tokens)
                and not any(t.startswith(_TEXT_TOKENS) for t in tokens)
            ):
                candidates[col] = "int"
            elif _is_string_photometry(col):
                candidates[col] = "float"
        samples = _sample_text(files, list(candidates))
        for col, base in candidates.items():
            arity = _numeric_arity(samples[col])
            if arity is None:
                not_numeric.append(col)
                continue
            col_kinds[col] = f"{'list' if arity > 1 else 'scalar'}_{base}"

    exprs = [
        _build_cast_expr(col, kind=kind, float_dtype=f_dtype, sentinels=sentinels)
        for col, kind in col_kinds.items()
    ]
    no_value = _NULL_TEXT | {t.strip().lower() for t in null_text}

    total_rows = 0
    t0 = time.perf_counter()
    with _staged(src, dst, "repair_string_photometry_tree", overwrite=overwrite) as work:
        dst_parts: list[tuple[int, int, Path]] = []
        for order, pix, ppath in parts:
            out_path = work / ppath.relative_to(src)
            for f in _pixel_parquet_files(ppath):
                target = out_path if ppath.is_file() else out_path / f.name
                total_rows += _stream_file(f, target, _cast_strings(f, exprs, col_kinds, no_value))
            if not ppath.is_file():
                out_path.mkdir(parents=True, exist_ok=True)
            dst_parts.append((order, pix, out_path))

        if (src / "dataset").is_dir():
            (work / "dataset").mkdir(exist_ok=True)
        footer_rows, n_files = write_dataset_metadata(work, dst_parts)
        if footer_rows != total_rows:
            raise CrossMatchError(
                f"Staged row mismatch during string repair: {footer_rows} != {total_rows}"
            )
        _stage_partition_indexes(src, work, dst_parts)
        _copy_aux_files(src, work)
        _stage_properties(src, work, total_rows, epoch=epoch, survey_id=survey_id)

    return {
        "action": "repair_string_photometry_tree",
        "src": str(src),
        "staging": str(dst),
        "rows": total_rows,
        "partitions": len(dst_parts),
        "parquet_files": n_files,
        "cast_columns": col_kinds,
        "not_numeric_columns": not_numeric,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# 2. Deterministic native-ID deduplication (pristine/dr2, generic)
# --------------------------------------------------------------------------- #
def _row_completeness_expr(df: pl.DataFrame, exclude: set[str]) -> pl.Expr:
    """Count finite (non-null, non-NaN) numeric science columns per row."""
    terms: list[pl.Expr] = []
    for col, dt in df.schema.items():
        if col in exclude:
            continue
        if dt.is_float():
            terms.append(pl.col(col).is_finite().fill_null(False).cast(pl.Int32))
        elif dt.is_integer() or dt == pl.Boolean:
            terms.append(pl.col(col).is_not_null().cast(pl.Int32))
    if not terms:
        return pl.repeat(0, pl.len(), dtype=pl.Int32)
    return pl.sum_horizontal(terms).cast(pl.Int32)


#: Rows per hash bucket of the dedup key scan: a bucket is sorted in memory.
_DEDUP_BUCKET_ROWS = 4_000_000
#: At most this many bucket files are open at once (macOS defaults to 256 descriptors).
_DEDUP_MAX_BUCKETS = 128


@dataclass(frozen=True)
class _Duplicates:
    """The rows a deduplication drops: ``{(partition, file): sorted row indices}``."""

    losers: dict[tuple[int, int], np.ndarray]
    within: int
    """Drops whose kept row is in the same partition."""
    cross: int
    """Drops whose kept row is in another partition."""
    without_id: int
    """Rows without a complete key, all kept."""


def _incomplete_key(schema: pl.Schema) -> pl.Expr:
    """True for a row whose key has a null, NaN or blank part: it identifies no source."""
    parts = []
    for name, dtype in schema.items():
        part = pl.col(name).is_null()
        if dtype.is_float():
            part = part | pl.col(name).is_nan()
        elif dtype == pl.String:
            part = part | (pl.col(name).str.strip_chars().str.len_bytes() == 0)
        elif dtype == pl.Binary:
            part = part | (pl.col(name).bin.size() == 0)
        parts.append(part)
    return pl.any_horizontal(parts).fill_null(True)


def _dedup_losers(
    files: Sequence[Sequence[Path]],
    id_list: list[str],
    exclude_score: set[str],
    work_dir: Path,
) -> _Duplicates:
    """Rows to drop so that one row per ``id_list`` key remains across ``files``.

    ``files[p]`` lists the Parquet files of partition ``p``. The row with the
    most finite science values wins; ties go to the first partition, file
    and row. An external hash partition keeps memory bounded: pass one
    streams every file and writes each row's key, score and position to one
    of several bucket files in ``work_dir`` by key hash; pass two sorts one
    bucket at a time. Only the losing positions stay in memory. Rows without
    a complete key are never dropped.
    """
    total = sum(pq.ParquetFile(f).metadata.num_rows for fs in files for f in fs)
    n_buckets = min(_DEDUP_MAX_BUCKETS, max(1, -(-total // _DEDUP_BUCKET_ROWS)))
    first = next(f for fs in files for f in fs)
    id_types = {c: pq.read_schema(first).field(c).type for c in id_list}
    work_dir.mkdir(parents=True)
    without_id = 0
    writers: dict[int, pq.ParquetWriter] = {}
    try:
        for p_idx, part_files in enumerate(files):
            for f_idx, f in enumerate(part_files):
                offset = 0
                for batch in pq.ParquetFile(f).iter_batches(batch_size=_BATCH_SIZE):
                    frame = cast(pl.DataFrame, pl.from_arrow(batch))
                    ids = frame.select(id_list).to_arrow()
                    ids = ids.cast(pa.schema([pa.field(c, id_types[c]) for c in id_list]))
                    score = frame.select(_row_completeness_expr(frame, exclude_score))
                    keys = cast(pl.DataFrame, pl.from_arrow(ids)).with_columns(
                        score.to_series().alias("__score__"),
                        pl.lit(p_idx, dtype=pl.Int32).alias("__part__"),
                        pl.lit(f_idx, dtype=pl.Int32).alias("__file__"),
                        (pl.int_range(pl.len(), dtype=pl.Int64) + offset).alias("__row__"),
                    )
                    offset += frame.height
                    keys = keys.filter(~_incomplete_key(keys.select(id_list).schema))
                    without_id += frame.height - keys.height
                    bucket = keys.select(id_list).hash_rows(seed=0) % n_buckets
                    keyed = keys.with_columns(bucket.alias("__bucket__"))
                    for (b,), chunk in keyed.partition_by(
                        "__bucket__", as_dict=True, include_key=False
                    ).items():
                        table = chunk.to_arrow()
                        writer = writers.get(int(b))
                        if writer is None:
                            writer = pq.ParquetWriter(work_dir / f"{int(b)}.parquet", table.schema)
                            writers[int(b)] = writer
                        writer.write_table(table.cast(writer.schema))
        for writer in writers.values():
            writer.close()
        writers.clear()

        losers: dict[tuple[int, int], list[np.ndarray]] = {}
        within = cross = 0
        for path in sorted(work_dir.glob("*.parquet")):
            ranked = (
                pl.read_parquet(path, glob=False)
                .sort(
                    [*id_list, "__score__", "__part__", "__file__", "__row__"],
                    descending=[False] * len(id_list) + [True, False, False, False],
                )
                .with_columns(
                    pl.int_range(pl.len()).over(id_list).alias("__rank__"),
                    pl.col("__part__").first().over(id_list).alias("__winner__"),
                )
                .filter(pl.col("__rank__") > 0)
            )
            same = int((ranked["__part__"] == ranked["__winner__"]).sum())
            within += same
            cross += ranked.height - same
            for (p_idx, f_idx), rows in ranked.partition_by(
                ["__part__", "__file__"], as_dict=True
            ).items():
                losers.setdefault((int(p_idx), int(f_idx)), []).append(rows["__row__"].to_numpy())
            path.unlink()
    finally:
        for writer in writers.values():
            writer.close()
        shutil.rmtree(work_dir, ignore_errors=True)
    merged = {key: np.sort(np.concatenate(arrays)) for key, arrays in losers.items()}
    return _Duplicates(merged, within, cross, without_id)


def _drop_rows(drop: np.ndarray) -> Callable[[pa.RecordBatch, int], pa.Table]:
    """A ``_stream_file`` converter that removes the file rows listed in sorted ``drop``."""

    def convert(batch: pa.RecordBatch, offset: int) -> pa.Table:
        table = pa.Table.from_batches([batch])
        lo, hi = np.searchsorted(drop, [offset, offset + batch.num_rows])
        if lo == hi:
            return table
        keep = np.ones(batch.num_rows, dtype=bool)
        keep[drop[lo:hi] - offset] = False
        return table.filter(pa.array(keep))

    return convert


def deduplicate_hats_tree(
    src_path: str | Path,
    staging_dir: str | Path,
    *,
    id_cols: Sequence[str],
    epoch: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Deterministically deduplicate a HATS tree on ``id_columns`` into ``staging_dir``.

    Handles both within-partition and cross-partition duplicates in bounded
    memory, keeping the row with the most finite science values (tie-breaking
    deterministically by first occurrence). Keys are compared exactly, after
    an external hash partition of the whole tree (see ``_dedup_losers``); a
    row without a complete key (a null, NaN or blank part) is no duplicate of
    any other and is kept, counted in ``rows_without_id``. Data files are
    copied batch by batch, keeping their names and schema.
    Updates ``hats_nrows``, ``partition_info.csv``,
    ``_common_metadata``/``_metadata``, and ``hats.properties``.

    ``staging_dir`` must be new or empty; ``overwrite`` lets it replace an
    earlier staged HATS tree. It appears only once the rebuild is complete.
    """
    src = Path(src_path).expanduser().resolve()
    dst = Path(staging_dir).expanduser().resolve()
    id_list = [c.strip() for c in id_cols if c.strip()]
    if not id_list:
        raise CrossMatchError("deduplicate_hats_tree requires at least one ID column")
    if not src.is_dir():
        raise CrossMatchError(f"Source HATS directory does not exist: {src}")
    parts = [p for p in list_hats_pixels(src) if _pixel_parquet_files(p[2])]
    if not parts:
        raise CrossMatchError(f"No HATS partitions found under {src}")
    files = [_pixel_parquet_files(ppath) for _, _, ppath in parts]
    for f in (f for fs in files for f in fs):
        missing = [c for c in id_list if c not in pq.read_schema(f).names]
        if missing:
            raise CrossMatchError(f"{f} has no ID column(s) {missing}")
    _check_staging(src, dst, "deduplicate_hats_tree", overwrite=overwrite)

    props = read_properties(src) or {}
    ra_col = props.get("hats_col_ra") or "ra"
    dec_col = props.get("hats_col_dec") or "dec"
    hp_col = props.get("hats_col_healpix") or HEALPIX29
    exclude_score = {*id_list, ra_col, dec_col, hp_col}

    t0 = time.perf_counter()
    rows_before = sum(pq.ParquetFile(f).metadata.num_rows for fs in files for f in fs)
    no_drop = np.empty(0, dtype=np.int64)
    with _staged(src, dst, "deduplicate_hats_tree", overwrite=overwrite) as work:
        found = _dedup_losers(files, id_list, exclude_score, work / ".dedup-keys")
        dst_parts: list[tuple[int, int, Path]] = []
        for p_idx, (order, pix, ppath) in enumerate(parts):
            out_path = work / ppath.relative_to(src)
            for f_idx, f in enumerate(files[p_idx]):
                target = out_path if ppath.is_file() else out_path / f.name
                _stream_file(f, target, _drop_rows(found.losers.get((p_idx, f_idx), no_drop)))
            dst_parts.append((order, pix, out_path))

        rows_after, n_files = write_dataset_metadata(work, dst_parts)
        if rows_after != rows_before - found.within - found.cross:
            raise CrossMatchError(
                f"Dedup conservation violated: {rows_after} != "
                f"{rows_before} - {found.within} - {found.cross}"
            )
        _stage_partition_indexes(src, work, dst_parts)
        _copy_aux_files(src, work)
        _stage_properties(src, work, rows_after, epoch=epoch, survey_id=id_list)

    return {
        "action": "deduplicate_hats_tree",
        "src": str(src),
        "staging": str(dst),
        "id_cols": id_list,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "dropped_within_partition": found.within,
        "dropped_cross_partition": found.cross,
        "rows_without_id": found.without_id,
        "partitions": len(dst_parts),
        "parquet_files": n_files,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# 3. Purely additive public ACL repair (o+rX)
# --------------------------------------------------------------------------- #
def fix_acl_public(root_path: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Ensure ``root_path`` and all descendants have world-read/traverse bits (``o+rX``).

    Purely additive: preserves owner, group, and special (e.g. setgid) bits.
    Skips externally owned paths that raise ``PermissionError`` instead of aborting.
    """
    root = Path(root_path).expanduser().resolve()
    if not root.is_dir():
        raise CrossMatchError(f"Directory does not exist: {root}")
    if not dry_run:
        assert_writable(root, "fix_acl_public target")
    checked = 0
    changed = 0
    skipped_permission_denied = 0

    def _on_walk_error(err: OSError) -> None:
        nonlocal skipped_permission_denied
        if isinstance(err, PermissionError):
            skipped_permission_denied += 1
        else:
            raise err

    for dirpath, dirnames, filenames in os.walk(root, onerror=_on_walk_error):
        dp = Path(dirpath)
        try:
            st = os.stat(dp)
        except PermissionError:
            skipped_permission_denied += 1
            dirnames.sort()
            continue
        mode = stat.S_IMODE(st.st_mode)
        checked += 1
        if (mode & 0o005) != 0o005:
            if dry_run:
                changed += 1
            else:
                try:
                    os.chmod(dp, mode | 0o005)
                    changed += 1
                except PermissionError:
                    skipped_permission_denied += 1
        for fn in filenames:
            fp = dp / fn
            if fp.is_symlink():
                continue
            try:
                st_f = os.stat(fp)
            except PermissionError:
                skipped_permission_denied += 1
                continue
            mode_f = stat.S_IMODE(st_f.st_mode)
            checked += 1
            if (mode_f & 0o004) != 0o004:
                if dry_run:
                    changed += 1
                else:
                    try:
                        os.chmod(fp, mode_f | 0o004)
                        changed += 1
                    except PermissionError:
                        skipped_permission_denied += 1
        # Keep traversal deterministic.
        dirnames.sort()
    return {
        "action": "fix_acl_public",
        "path": str(root),
        "dry_run": dry_run,
        "status": "skipped_permission_denied" if skipped_permission_denied else "ok",
        "paths_checked": checked,
        "paths_changed": changed,
        "skipped_permission_denied": skipped_permission_denied,
    }


# --------------------------------------------------------------------------- #
# 4. Zero-rewrite additive HATS v1.0 metadata upgrade
# --------------------------------------------------------------------------- #
def upgrade_hats_metadata_additive(
    root_path: str | Path,
    *,
    epoch: float | None = None,
    survey_id: Sequence[str] | None = None,
    generate_parquet_metadata: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Atomically write/update ``hats.properties`` (and optional Parquet metadata) without touching data files.

    Preserves legacy ``properties`` untouched so older readers keep working.
    A property the tree already declares keeps its value; one that differs
    from the value asked for is listed in ``kept``.
    Returns ``status="skipped_permission_denied"`` if the target directory is not writable.
    """
    root = Path(root_path).expanduser().resolve()
    if not root.is_dir():
        raise CrossMatchError(f"HATS directory does not exist: {root}")
    if not dry_run:
        assert_writable(root, "upgrade_hats_metadata_additive target")
    hats_props = root / "hats.properties"
    legacy_props = root / "properties"
    source_props = hats_props if hats_props.is_file() else legacy_props
    if not source_props.is_file():
        raise CrossMatchError(f"No properties or hats.properties file under {root}")

    updates: dict[str, str] = {}
    kept: dict[str, str] = {}
    wrote_hats_props = False
    need_write = False
    generated_meta = False
    meta_rows: int | None = None
    try:
        base_lines = _parse_properties_lines(source_props)
        existing_map = {k: v for k, v in base_lines if k is not None}

        updates.update(_v1_update(base_lines))
        if "hats_ordering" not in existing_map:
            updates["hats_ordering"] = "NESTED"
        wanted = {}
        if epoch is not None:
            wanted["hats_coordinate_epoch"] = format_epoch(epoch)
        if survey_id:
            wanted["hats_cols_survey_id"] = " ".join(c.strip() for c in survey_id if c.strip())
        for key, value in wanted.items():
            named = key
            if key == "hats_coordinate_epoch" and not existing_map.get(key):
                named = "hats_epoch"  # its name before HATS v1.0
            declared = existing_map.get(named)
            if declared and (
                declared.removesuffix(".0").lstrip("J") != value.removesuffix(".0").lstrip("J")
            ):
                kept[named] = declared
                logger.warning(
                    "%s declares %s=%s; %s was not written", root, named, declared, value
                )
            elif not existing_map.get(key):
                updates[key] = value

        need_write = (not hats_props.is_file()) or bool(updates)
        if need_write and not dry_run:
            write_text_atomic(_render_properties(base_lines, updates), hats_props)
            # Ensure public read bit matches parent policy if parent is world-readable.
            if stat.S_IMODE(os.stat(root).st_mode) & 0o004:
                os.chmod(hats_props, stat.S_IMODE(os.stat(hats_props).st_mode) | 0o004)
            wrote_hats_props = True

        if generate_parquet_metadata:
            dataset_dir = root / "dataset"
            base_dir = dataset_dir if dataset_dir.is_dir() else root
            if not dry_run and not (
                (base_dir / "_common_metadata").is_file() and (base_dir / "_metadata").is_file()
            ):
                parts = list_hats_pixels(root)
                meta_rows, _ = write_dataset_metadata(root, parts)
                if stat.S_IMODE(os.stat(root).st_mode) & 0o004:
                    for mf in ("_common_metadata", "_metadata"):
                        mp = base_dir / mf
                        if mp.is_file():
                            os.chmod(mp, stat.S_IMODE(os.stat(mp).st_mode) | 0o004)
                generated_meta = True
    except PermissionError as exc:
        return {
            "action": "upgrade_hats_metadata_additive",
            "path": str(root),
            "dry_run": dry_run,
            "status": "skipped_permission_denied",
            "error": str(exc),
            "legacy_properties_preserved": legacy_props.is_file(),
            "updates": updates,
            "kept": kept,
            "wrote_hats_properties": wrote_hats_props,
            "would_write_hats_properties": need_write,
            "generated_parquet_metadata": generated_meta,
            "meta_rows": meta_rows,
        }

    return {
        "action": "upgrade_hats_metadata_additive",
        "path": str(root),
        "dry_run": dry_run,
        "status": "ok",
        "legacy_properties_preserved": legacy_props.is_file(),
        "updates": updates,
        "kept": kept,
        "wrote_hats_properties": wrote_hats_props,
        "would_write_hats_properties": need_write,
        "generated_parquet_metadata": generated_meta,
        "meta_rows": meta_rows,
    }


# --------------------------------------------------------------------------- #
# 5. Surgical partition-only repair (Euclid _healpix_29 / deep dup / SDSS dup)
# --------------------------------------------------------------------------- #
def _valid_coordinates(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    return (
        np.isfinite(ra)
        & np.isfinite(dec)
        & (ra >= 0.0)
        & (ra < 360.0)
        & (dec >= -90.0)
        & (dec <= 90.0)
    )


def _healpix_fix(
    frame: pl.DataFrame, ra_col: str, dec_col: str, hp_col: str, hp_order: int
) -> tuple[np.ndarray, pl.Series]:
    """Rows whose index is wrong or null (with valid coordinates), and the fixed index.

    Rows with invalid coordinates keep their index: there is nothing to
    compute it from.
    """
    ra = frame[ra_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    dec = frame[dec_col].cast(pl.Float64).fill_null(np.nan).to_numpy()
    valid = _valid_coordinates(ra, dec)
    expected = np.zeros(frame.height, dtype=np.int64)
    if np.any(valid):
        expected[valid] = healpix(ra[valid], dec[valid], hp_order)
    actual = frame[hp_col].cast(pl.Int64)
    null = actual.is_null().to_numpy()
    bad = valid & (null | (actual.fill_null(-1).to_numpy() != expected))
    fixed = pl.select(
        pl.when(pl.Series(valid)).then(pl.Series(expected)).otherwise(actual).alias(hp_col)
    ).to_series()
    return bad, fixed.cast(frame.schema[hp_col])


#: Present in a tree while a surgical repair rewrites it; a run that finds one
#: finishes the metadata that the interrupted run left behind.
_REPAIR_MARKER = ".repair-in-progress"
_METADATA_FILES = (
    "hats.properties",
    "properties",
    *_PARTITION_INDEXES,
    "_metadata",
    "_common_metadata",
    "dataset/_metadata",
    "dataset/_common_metadata",
)


@dataclass(frozen=True)
class _FileRepair:
    """What a surgical repair changes in one file."""

    path: Path
    order: int
    pixel: int
    hp_bad: int
    drop: np.ndarray


def _scan_partition(
    files: Sequence[Path],
    columns: tuple[str, str, str],
    hp_order: int,
    id_list: list[str],
    *,
    recompute_hp29: bool,
) -> tuple[list[int], bool]:
    """Wrong or null index values per file, and whether the partition may hold duplicate keys."""
    ra_col, dec_col, hp_col = columns
    wrong: list[int] = []
    hashes: set[int] = set()
    n_keys = 0
    for f in files:
        pf = pq.ParquetFile(f)
        names = set(pf.schema_arrow.names)
        check_hp = recompute_hp29 and {ra_col, dec_col, hp_col} <= names
        scan_cols = list(dict.fromkeys([*(columns if check_hp else ()), *id_list]))
        bad = 0
        if scan_cols:
            for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=scan_cols):
                frame = cast(pl.DataFrame, pl.from_arrow(batch))
                if check_hp:
                    bad += int(_healpix_fix(frame, ra_col, dec_col, hp_col, hp_order)[0].sum())
                if id_list:
                    # Hash candidates only: the dedup itself compares the real keys.
                    keys = frame.select(id_list)
                    keys = keys.filter(~_incomplete_key(keys.schema))
                    n_keys += keys.height
                    hashes.update(keys.hash_rows(seed=0).to_list())
        wrong.append(bad)
    return wrong, len(hashes) < n_keys


def _check_one_schema(files: Sequence[Path]) -> None:
    """Raise unless all ``files`` have one schema: a tree's ``_metadata`` needs it."""
    first: tuple[Path, pq.ParquetFile] | None = None
    for f in files:
        pf = pq.ParquetFile(f)
        if first is None:
            first = (f, pf)
        elif not (
            pf.schema.equals(first[1].schema) and pf.schema_arrow.equals(first[1].schema_arrow)
        ):
            raise CrossMatchError(
                f"{f} has a different schema from {first[0]}; give the tree one schema first"
            )


def _check_backup(src: Path, dst: Path) -> None:
    """Raise if ``dst`` exists and is not a copy of ``src``: a backup is never replaced."""
    if dst.exists() and not filecmp.cmp(src, dst, shallow=False):
        raise CrossMatchError(
            f"the backup {dst} holds another version of {src}; choose a new backup_dir"
        )


def _copy_new(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` unless it exists; ``dst`` appears only once complete."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        shutil.copy2(src, tmp)
        _fsync_file(tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def repair_partitions_surgical(
    root_path: str | Path,
    *,
    recompute_hp29: bool = False,
    dedup_id_cols: Sequence[str] | None = None,
    epoch: float | None = None,
    backup_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan all partitions in bounded batches and atomically rewrite ONLY affected files.

    Designed for multi-TB HATS trees (e.g. Euclid DR1 wide/deep, SDSS) where
    only 1–5 partitions have a 1-LSB ``_healpix_29`` rounding mismatch or a
    handful of duplicate IDs. Never copies or rewrites unaffected files. A
    null ``_healpix_29`` counts as wrong. Duplicates are found across all
    files of an ``Npix=N/`` partition directory, not only within one file,
    but not across partitions: use :func:`deduplicate_hats_tree` for those.
    Rows without a complete key are kept. Every partition index the tree has
    (``partition_info.csv``, ``partition_info.parquet``) is updated in its
    own format.

    Nothing is written before the whole tree has been scanned and found
    repairable: one schema in every file, indexes that list the partitions on
    disk, and a ``backup_dir`` whose files, if any, are copies of the current
    ones. A run that is interrupted after that leaves a marker file, and the
    next run finishes its work.

    ``epoch`` replaces the coordinate epoch the tree declares, whether or not
    a partition needs a repair.
    """
    root = Path(root_path).expanduser().resolve()
    if not root.is_dir():
        raise CrossMatchError(f"HATS directory does not exist: {root}")
    parts = list_hats_pixels(root)
    if not parts:
        raise CrossMatchError(f"No HATS partitions found under {root}")

    props = read_properties(root) or {}
    ra_col = props.get("hats_col_ra") or "ra"
    dec_col = props.get("hats_col_dec") or "dec"
    hp_col = props.get("hats_col_healpix") or HEALPIX29
    hp_order = int(props.get("hats_col_healpix_order") or ORDER29)
    id_list = [c.strip() for c in (dedup_id_cols or []) if c.strip()]
    exclude_score = {*id_list, ra_col, dec_col, hp_col}

    bdir: Path | None = Path(backup_dir).expanduser().resolve() if backup_dir else None
    if not dry_run:
        assert_writable(root, "repair_partitions_surgical target")
        if bdir is not None:
            if _overlap(root, bdir):
                raise CrossMatchError(
                    f"repair_partitions_surgical: the backup directory {bdir} must not be, "
                    f"lie inside or contain the tree {root}"
                )
            assert_writable(bdir, "repair_partitions_surgical backup directory")
    t0 = time.perf_counter()

    files = [_pixel_parquet_files(ppath) for _, _, ppath in parts]
    every_file = [f for fs in files for f in fs]
    if not every_file:
        raise CrossMatchError(f"No Parquet file in the partitions of {root}")
    _check_one_schema(every_file)
    missing = [c for c in id_list if c not in pq.read_schema(every_file[0]).names]
    if missing:
        raise CrossMatchError(f"{root} has no ID column(s) {missing}")
    cells = [(order, pix) for (order, pix, _), fs in zip(parts, files, strict=True) if fs]
    for rel in _PARTITION_INDEXES:
        if (root / rel).is_file():
            _read_index(root / rel, cells)

    repairs: list[_FileRepair] = []
    for (order, pix, _), part_files in zip(parts, files, strict=True):
        wrong, may_repeat = _scan_partition(
            part_files, (ra_col, dec_col, hp_col), hp_order, id_list, recompute_hp29=recompute_hp29
        )
        drops: dict[tuple[int, int], np.ndarray] = {}
        if may_repeat:
            with tempfile.TemporaryDirectory(prefix="xmatcher-dedup-") as tmp:
                drops = _dedup_losers(
                    [part_files], id_list, exclude_score, Path(tmp) / "keys"
                ).losers
        for i, f in enumerate(part_files):
            drop = drops.get((0, i), np.empty(0, dtype=np.int64))
            if wrong[i] or drop.size:
                repairs.append(_FileRepair(f, order, pix, wrong[i], drop))

    marker = root / _REPAIR_MARKER
    unfinished = marker.is_file()
    declared_epoch = props.get("hats_coordinate_epoch")
    new_epoch = epoch is not None and declared_epoch != format_epoch(epoch)
    new_nrows: int | None = None
    if (repairs or unfinished or new_epoch) and not dry_run:
        if bdir is not None:
            data = [(r.path, bdir / r.path.relative_to(root)) for r in repairs]
            meta = [(root / m, bdir / m) for m in _METADATA_FILES if (root / m).is_file()]
            for src, dst in data if unfinished else [*data, *meta]:
                _check_backup(src, dst)
            for src, dst in [*data, *meta]:
                _copy_new(src, dst)
        marker.touch()
        replaced = 0
        try:
            for r in repairs:
                df = pl.read_parquet(r.path, glob=False)
                if r.hp_bad:
                    df = df.with_columns(_healpix_fix(df, ra_col, dec_col, hp_col, hp_order)[1])
                if r.drop.size:
                    keep = np.ones(df.height, dtype=bool)
                    keep[r.drop] = False
                    df = df.filter(pl.Series(keep))
                _replace_parquet(df, r.path)
                replaced += 1
        except BaseException:
            if not (replaced or unfinished):
                marker.unlink()
            raise

        # Rewritten files change size (and counts, after a dedup): all metadata follows.
        new_nrows, _ = write_dataset_metadata(root, parts)
        _update_partition_indexes(root, parts)
        legacy = root / "properties"
        source = root / "hats.properties"
        if not source.is_file():
            source = legacy
        base_lines = _parse_properties_lines(source) if source.is_file() else []
        updates = {"hats_nrows": str(new_nrows), **_v1_update(base_lines)}
        if epoch is not None:
            updates["hats_coordinate_epoch"] = format_epoch(epoch)
        props_text = _render_properties(base_lines, updates)
        if legacy.is_file():
            write_text_atomic(props_text, legacy)
        write_text_atomic(props_text, root / "hats.properties")
        marker.unlink()

    return {
        "action": "repair_partitions_surgical",
        "path": str(root),
        "dry_run": dry_run,
        "partitions_scanned": len(parts),
        "partitions_modified": len({(r.order, r.pixel) for r in repairs}),
        "hp29_rows_fixed": sum(r.hp_bad for r in repairs),
        "duplicate_rows_dropped": sum(int(r.drop.size) for r in repairs),
        "resumed": unfinished,
        "new_nrows": new_nrows,
        "touched_files": [
            {
                "file": r.path.relative_to(root).as_posix(),
                "order": r.order,
                "pixel": r.pixel,
                "hp29_fixed": r.hp_bad,
                "dups_dropped": int(r.drop.size),
            }
            for r in repairs
        ],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# 6. Stage-verify-swap
# --------------------------------------------------------------------------- #
def _can_atomic_rename(src_parent: Path, dst_parent: Path) -> bool:
    """Return True iff ``os.replace`` works directly between ``src_parent`` and ``dst_parent``.

    On CephFS, two directories under different quota roots (e.g.
    ``/arc/projects/unions`` vs ``/arc/projects/hats``) share the same
    ``st_dev`` yet reject ``os.replace`` with ``EXDEV``. Probing with a tiny
    hidden file catches quota-boundary ``EXDEV`` before ``target`` is touched.
    """
    if src_parent.resolve() == dst_parent.resolve():
        return True
    if os.stat(src_parent).st_dev != os.stat(dst_parent).st_dev:
        return False
    tok = f"{os.getpid()}-{secrets.token_hex(4)}"
    probe_src = src_parent / f".xmatcher-rename-probe-{tok}"
    probe_dst = dst_parent / f".xmatcher-rename-probe-{tok}"
    try:
        probe_src.write_bytes(b"")
        os.replace(probe_src, probe_dst)
        return True
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            return False
        return False
    finally:
        probe_src.unlink(missing_ok=True)
        probe_dst.unlink(missing_ok=True)


def verify_and_swap_staged_tree(
    staged_path: str | Path,
    target_path: str | Path,
    *,
    qa_output_dir: str | Path,
    backup_path: str | Path | None = None,
    gaia_ref: str | Path | None = None,
    id_cols: Sequence[str] | None = None,
    epoch: float | None = None,
    sample_parts: int | None = None,
    chmod_public: bool = False,
    allow_warn: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run 6-layer ``qa_hats`` on ``staged_path`` and swap it into ``target_path``.

    Refuses to swap if any QA layer reports ``FAIL`` (and unless
    ``allow_warn=True``, requires strict ``PASS`` on all 6 layers L1–L6).
    Handles cross-filesystem staging cleanly by copying onto a hidden sibling
    under ``target_path.parent`` before the swap, which is two renames on one
    filesystem: the target to the backup, then the new tree into its place
    (the backup is renamed back if that fails).

    An existing target is kept at ``backup_path`` (by default a dated sibling
    of the target), which must not exist yet. ``chmod_public`` makes the
    staged tree world-readable first. A dry run only runs the QA: it changes
    no file and no permission.
    """
    staged = Path(staged_path).expanduser().resolve()
    target = Path(target_path).expanduser().resolve()
    if not staged.is_dir():
        raise CrossMatchError(f"Staged directory does not exist: {staged}")
    if _overlap(staged, target):
        raise CrossMatchError(
            f"verify_and_swap_staged_tree: the staged tree {staged} must not be, lie inside "
            f"or contain the target {target}"
        )
    backup = (
        Path(backup_path).expanduser().resolve()
        if backup_path is not None
        else target.parent / f".{target.name}.bak-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    )
    if _overlap(backup, target) or _overlap(backup, staged):
        raise CrossMatchError(
            f"verify_and_swap_staged_tree: the backup {backup} must not be, lie inside or "
            f"contain the target {target} or the staged tree {staged}"
        )
    if not dry_run:
        assert_writable(staged, "verify_and_swap_staged_tree staged tree")
        assert_writable(target, "verify_and_swap_staged_tree target")
        assert_writable(backup, "verify_and_swap_staged_tree backup")
    if backup.exists() or backup.is_symlink():
        raise CrossMatchError(
            f"verify_and_swap_staged_tree: the backup path {backup} already exists; "
            "choose a new one"
        )

    if chmod_public and not dry_run:
        fix_acl_public(staged)

    report = qa_hats(
        staged,
        qa_output_dir,
        id_columns=id_cols,
        epoch=epoch,
        gaia_ref=gaia_ref,
        sample_parts=sample_parts,
        expect_acl="public" if chmod_public and not dry_run else None,
    )
    verdict = report["overall_verdict"]
    qa_ok = verdict == "PASS" or (allow_warn and verdict == "WARN")
    if not qa_ok:
        raise CrossMatchError(
            f"Refusing to swap {staged} -> {target}: staged QA verdict is {verdict} "
            f"(layers={report['layer_verdicts']})"
        )

    if dry_run:
        return {
            "action": "verify_and_swap_staged_tree",
            "staged": str(staged),
            "target": str(target),
            "qa_verdict": verdict,
            "layer_verdicts": report["layer_verdicts"],
            "swapped": False,
            "dry_run": True,
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    had_target = target.exists()
    if had_target and not (
        backup.parent.is_dir() and _can_atomic_rename(target.parent, backup.parent)
    ):
        raise CrossMatchError(
            f"verify_and_swap_staged_tree: {target} cannot be renamed to the backup {backup}; "
            "choose a backup path in an existing directory of the same filesystem"
        )

    # Ensure the directory we rename into `target` can be atomically os.replace()'d
    # into `target.parent` (guards against CephFS cross-quota EXDEV even when st_dev matches).
    if _can_atomic_rename(staged.parent, target.parent):
        ready_src = staged
        temp_sibling: Path | None = None
    else:
        temp_sibling = target.parent / f".{target.name}.new-{os.getpid()}-{secrets.token_hex(4)}"
        ready_src = temp_sibling

    try:
        if temp_sibling is not None:
            shutil.copytree(staged, temp_sibling)
            if chmod_public:
                fix_acl_public(temp_sibling)
        if had_target:
            os.replace(target, backup)
        try:
            os.replace(ready_src, target)
        except BaseException:
            if had_target and backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
    except BaseException:
        if temp_sibling is not None and temp_sibling.exists():
            shutil.rmtree(temp_sibling, ignore_errors=True)
        raise

    return {
        "action": "verify_and_swap_staged_tree",
        "staged": str(staged),
        "target": str(target),
        "backup": str(backup) if had_target else None,
        "qa_verdict": verdict,
        "layer_verdicts": report["layer_verdicts"],
        "swapped": True,
        "dry_run": False,
    }


__all__ = [
    "deduplicate_hats_tree",
    "fix_acl_public",
    "repair_partitions_surgical",
    "repair_string_photometry_tree",
    "upgrade_hats_metadata_additive",
    "verify_and_swap_staged_tree",
]
