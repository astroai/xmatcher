"""Atomic, memory-bounded HATS v1.0 repair utilities.

Supports safe, stage-and-verify repairs for upstream HATS catalogues:

* **String photometry/morphology numeric rebuild**
  (:func:`repair_string_photometry_tree`): converts scalar or space/comma-
  separated vector string columns (such as J-PLUS DR3 12-band and J-PAS e2DR
  57-band ``MAG_*`` / ``FLAGS`` / ``CLASS_STAR``) into native numeric Parquet
  types (``Int64``, ``Float32``/``Float64``, ``List(Int32)``,
  ``List(Float32)``) while cleaning numeric/string sentinels to Parquet
  ``null``.
* **Deterministic native-ID deduplication** (:func:`deduplicate_hats_tree`):
  deduplicates within and across partitions on single or composite native keys,
  retaining the row with the most finite science values (deterministic first-
  row tie-break) and updating ``hats_nrows``, ``partition_info.csv``, and
  ``_common_metadata``/``_metadata``.
* **Purely additive public ACL repair** (:func:`fix_acl_public`): adds
  ``o+rX`` without altering owner, group, or setgid bits.
* **Zero-rewrite additive HATS v1.0 metadata upgrade**
  (:func:`upgrade_hats_metadata_additive`): atomically writes
  ``hats.properties`` (preserving legacy ``properties`` untouched), adds
  ``hats_coordinate_epoch`` / ``hats_cols_survey_id``, and optionally generates
  ``dataset/_common_metadata`` + ``dataset/_metadata`` from Parquet footers.
* **Surgical partition-only repair** (:func:`repair_partitions_surgical`):
  streams partitions in bounded batches to find and atomically rewrite *only*
  the handful of partitions with bit-mismatched ``_healpix_29`` or duplicate
  IDs, leaving untouched TB partitions unmodified.
* **Atomic stage-verify-swap** (:func:`verify_and_swap_staged_tree`): runs
  :func:`xmatcher.qa_hats.qa_hats` on the staged directory and only performs a
  same-filesystem atomic swap (with rollback backup) if QA passes.
"""

from __future__ import annotations

import errno
import logging
import os
import secrets
import shutil
import stat
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .community import read_properties
from .exceptions import CrossMatchError
from .hats_native import list_hats_pixels
from .healpix import healpix
from .qa_hats import qa_hats
from .storage import assert_writable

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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        _fsync_file(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _normalize_parquet_version(version: str | None) -> str:
    if version in {"1.0", "2.4", "2.6"}:
        return version
    return "2.6"


def _atomic_write_parquet(
    df: pl.DataFrame,
    target: Path,
    *,
    arrow_schema: pa.Schema | None = None,
    parquet_version: str | None = None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        if arrow_schema is not None:
            table = df.select(arrow_schema.names).to_arrow().cast(arrow_schema)
            table = table.replace_schema_metadata(arrow_schema.metadata)
            pq.write_table(table, tmp, version=_normalize_parquet_version(parquet_version))
        else:
            df.write_parquet(tmp)
        _fsync_file(tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _pixel_parquet_files(path: Path) -> list[Path]:
    return [path] if path.is_file() else sorted(path.glob("*.parquet"))


def _format_epoch_jyear(epoch: float | str) -> str:
    if isinstance(epoch, str):
        cleaned = epoch.strip()
        if cleaned.upper().startswith("J"):
            return (
                f"J{float(cleaned[1:]):.1f}"
                if cleaned[1:].replace(".", "", 1).isdigit()
                else cleaned
            )
        return f"J{float(cleaned):.1f}"
    return f"J{float(epoch):.1f}"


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


def _write_parquet_dataset_metadata(
    root: Path, parts: list[tuple[int, int, Path]]
) -> tuple[int, int]:
    """Generate ``dataset/_common_metadata`` and ``dataset/_metadata`` atomically.

    Reads only Parquet footers (metadata-only, O(1) data RAM). Returns
    ``(total_rows, n_files)``.
    """
    dataset_dir = root / "dataset"
    base_dir = dataset_dir if dataset_dir.is_dir() else root
    schema: pa.Schema | None = None
    format_version: str | None = None
    combined_meta: pq.FileMetaData | None = None
    total_rows = 0
    n_files = 0

    for _, _, ppath in parts:
        for f in _pixel_parquet_files(ppath):
            pf = pq.ParquetFile(f)
            meta = pf.metadata
            if schema is None:
                schema = pf.schema_arrow
                format_version = meta.format_version
            rel_path = f.relative_to(base_dir).as_posix()
            meta.set_file_path(rel_path)
            if combined_meta is None:
                combined_meta = meta
            else:
                combined_meta.append_row_groups(meta)
            total_rows += int(meta.num_rows)
            n_files += 1

    if schema is None or combined_meta is None:
        raise CrossMatchError(f"No readable Parquet partitions under {root}")

    cm_target = base_dir / "_common_metadata"
    cm_tmp = base_dir / f"._common_metadata.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    md_target = base_dir / "_metadata"
    md_tmp = base_dir / f"._metadata.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        pq.write_metadata(schema, cm_tmp, version=_normalize_parquet_version(format_version))
        _fsync_file(cm_tmp)
        os.replace(cm_tmp, cm_target)

        combined_meta.write_metadata_file(md_tmp)
        _fsync_file(md_tmp)
        os.replace(md_tmp, md_target)
    except BaseException:
        cm_tmp.unlink(missing_ok=True)
        md_tmp.unlink(missing_ok=True)
        raise

    return total_rows, n_files


def _write_partition_info_csv(
    root: Path,
    parts: list[tuple[int, int, Path]],
    *,
    include_stats: bool = True,
) -> None:
    dataset_dir = root / "dataset"
    base_dir = dataset_dir if dataset_dir.is_dir() else root
    rows: list[dict[str, Any]] = []
    for order, pix, ppath in parts:
        files = _pixel_parquet_files(ppath)
        if not files:
            continue
        dirtree = (pix // 10000) * 10000
        if include_stats:
            nrows = sum(int(pq.ParquetFile(f).metadata.num_rows) for f in files)
            fsize = sum(f.stat().st_size for f in files)
            rel = ppath.relative_to(base_dir).as_posix()
            if rel.endswith(".parquet"):
                rel = rel.removesuffix(".parquet")
            rows.append(
                {
                    "Norder": int(order),
                    "Dir": int(dirtree),
                    "Npix": int(pix),
                    "Nfiles": len(files),
                    "file_loc": rel,
                    "file_size": int(fsize),
                    "count": int(nrows),
                }
            )
        else:
            rows.append({"Norder": int(order), "Npix": int(pix)})
    df = pl.DataFrame(rows)
    target = root / "partition_info.csv"
    tmp = root / f".partition_info.csv.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        df.write_csv(tmp)
        _fsync_file(tmp)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _copy_aux_files(src: Path, dst: Path) -> None:
    for name in _AUX_COPY_FILES:
        p = src / name
        if p.is_file():
            shutil.copy2(p, dst / name)


def _overlap(a: Path, b: Path) -> bool:
    """True when resolved paths ``a`` and ``b`` are equal or one contains the other."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _prepare_staging(src: Path, dst: Path, label: str) -> None:
    """Create an empty staging directory ``dst`` for a rebuild of ``src``.

    Both paths are resolved. The staging directory may not be the source,
    lie inside it or contain it: clearing it would delete the source tree.
    An existing staging directory is replaced only when it is empty or a
    HATS tree (an earlier staged rebuild), never an arbitrary directory.
    """
    if _overlap(src, dst):
        raise CrossMatchError(
            f"{label}: the staging directory {dst} must not be, lie inside or contain "
            f"the source tree {src}"
        )
    assert_writable(dst, f"{label} staging directory")
    if dst.exists():
        if not dst.is_dir():
            raise CrossMatchError(f"{label}: the staging path {dst} is not a directory")
        if any(dst.iterdir()) and read_properties(dst) is None:
            raise CrossMatchError(
                f"{label}: the staging directory {dst} is not empty and holds no HATS tree; "
                "choose a new directory"
            )
        shutil.rmtree(dst)
    dst.mkdir(parents=True)


# --------------------------------------------------------------------------- #
# 1. String photometry / morphology numeric rebuild (J-PLUS, J-PAS, generic)
# --------------------------------------------------------------------------- #
def _clean_float_expr(
    expr: pl.Expr,
    *,
    sentinels: Sequence[float] = _DEFAULT_FLOAT_SENTINELS,
    is_mag: bool = False,
    is_err: bool = False,
) -> pl.Expr:
    """Turn NaN/Inf, numeric sentinels, and invalid errors into Parquet ``null``."""
    bad = ~expr.is_finite() | (expr <= -1.0e8)
    for s in sentinels:
        bad = bad | ((expr - float(s)).abs() <= 1e-4)
    if is_mag:
        bad = bad | (expr >= 98.9)
    if is_err:
        bad = bad | (expr <= 0.0) | (expr >= 98.9)
    return pl.when(bad).then(None).otherwise(expr)


def _detect_column_arity(df: pl.DataFrame, col: str) -> int:
    """Return token count (>1 => vector array string, 1 => scalar string) for a sample value."""
    s = df[col].drop_nulls()
    for raw in s.head(64).to_list():
        txt = str(raw).strip().strip("[]()")
        if not txt:
            continue
        tokens = [t for t in txt.replace(",", " ").split() if t]
        if tokens:
            return len(tokens)
    return 1


def _build_cast_expr(
    col: str,
    *,
    kind: str,
    float_dtype: pl.DataType | type[pl.DataType] = pl.Float32,
    sentinels: Sequence[float] = _DEFAULT_FLOAT_SENTINELS,
    is_mag: bool = False,
    is_err: bool = False,
) -> pl.Expr:
    """Build a vectorized Polars expression converting a string column to numeric/list."""
    cleaned_str = (
        pl.col(col)
        .cast(pl.String)
        .str.strip_chars(" \t\r\n[]()")
        .str.replace_all(",", " ")
        .str.replace_all(r"\s+", " ")
    )
    if kind == "scalar_int":
        num = cleaned_str.cast(pl.Float64, strict=False)
        return (
            pl.when(num.is_finite())
            .then(num.round(0).cast(pl.Int64, strict=False))
            .otherwise(None)
            .alias(col)
        )
    if kind == "scalar_float":
        num = cleaned_str.cast(float_dtype, strict=False)
        return _clean_float_expr(num, sentinels=sentinels, is_mag=is_mag, is_err=is_err).alias(col)
    if kind == "list_int":
        return (
            pl.when(cleaned_str.str.len_bytes() > 0)
            .then(
                cleaned_str.str.split(" ").list.eval(
                    pl.element()
                    .cast(pl.Float64, strict=False)
                    .pipe(
                        lambda e: (
                            pl.when(e.is_finite())
                            .then(e.round(0).cast(pl.Int32, strict=False))
                            .otherwise(None)
                        )
                    )
                )
            )
            .otherwise(None)
            .alias(col)
        )
    if kind == "list_float":
        return (
            pl.when(cleaned_str.str.len_bytes() > 0)
            .then(
                cleaned_str.str.split(" ").list.eval(
                    pl.element()
                    .cast(float_dtype, strict=False)
                    .pipe(
                        lambda e: _clean_float_expr(
                            e, sentinels=sentinels, is_mag=is_mag, is_err=is_err
                        )
                    )
                )
            )
            .otherwise(None)
            .alias(col)
        )
    raise ValueError(f"Unsupported cast kind: {kind!r}")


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
) -> dict[str, Any]:
    """Rebuild a HATS tree into ``staging_dir`` with string phot/morph cols cast to numeric.

    Handles both scalar numeric strings (e.g. ``CLASS_STAR``, ``TILE_ID``,
    ``NUMBER``, scalar ``MAG_*``) and space/comma-separated per-filter array
    strings (e.g. J-PLUS 12-band and J-PAS 57-band ``MAG_*`` -> ``List(Float32)``,
    ``FLAGS`` / ``MASK_FLAGS`` -> ``List(Int32)``). Converts string/numeric
    sentinels (``"99"``, ``"99.0"``, ``"-99"``, ``"-999"``, ``""``, ``"nan"``)
    to Parquet ``null``.
    """
    src = Path(src_path).expanduser().resolve()
    dst = Path(staging_dir).expanduser().resolve()
    if not src.is_dir():
        raise CrossMatchError(f"Source HATS directory does not exist: {src}")
    parts = list_hats_pixels(src)
    if not parts:
        raise CrossMatchError(f"No HATS partitions found under {src}")
    _prepare_staging(src, dst, "repair_string_photometry_tree")

    f_dtype = pl.Float64 if float_precision == "float64" else pl.Float32
    first_file = _pixel_parquet_files(parts[0][2])[0]
    sample_df = pl.read_parquet(first_file, n_rows=256)

    col_kinds: dict[str, str] = {}
    for c in scalar_int_cols:
        if c in sample_df.columns:
            col_kinds[c] = "scalar_int"
    for c in scalar_float_cols:
        if c in sample_df.columns:
            col_kinds[c] = "scalar_float"
    for c in list_int_cols:
        if c in sample_df.columns:
            col_kinds[c] = "list_int"
    for c in list_float_cols:
        if c in sample_df.columns:
            col_kinds[c] = "list_float"

    if auto_detect_string_cols:
        for col, dt in sample_df.schema.items():
            if col in col_kinds or dt != pl.String:
                continue
            cu = col.upper()
            arity = _detect_column_arity(sample_df, col)
            if cu in ("TILE_ID", "NUMBER"):
                col_kinds[col] = "scalar_int"
            elif "FLAG" in cu:
                col_kinds[col] = "list_int" if arity > 1 else "scalar_int"
            elif any(tok in cu for tok in ("MAG", "FLUX", "CLASS_STAR", "PHOT")):
                col_kinds[col] = "list_float" if arity > 1 else "scalar_float"

    exprs: list[pl.Expr] = []
    for col, kind in col_kinds.items():
        cu = col.upper()
        is_err = "ERR" in cu or "SIG" in cu
        is_mag = ("MAG" in cu) and not is_err
        exprs.append(
            _build_cast_expr(
                col,
                kind=kind,
                float_dtype=f_dtype,
                sentinels=sentinels,
                is_mag=is_mag,
                is_err=is_err,
            )
        )

    src_dataset = src / "dataset"
    use_dataset_dir = src_dataset.is_dir()
    dst_parts: list[tuple[int, int, Path]] = []
    total_rows = 0
    t0 = time.perf_counter()

    for order, pix, ppath in parts:
        rel_dir = ppath.relative_to(src)
        if ppath.is_file():
            out_file = dst / rel_dir
            df = pl.read_parquet(ppath)
            if exprs:
                df = df.with_columns(exprs)
            _atomic_write_parquet(df, out_file)
            total_rows += df.height
            dst_parts.append((order, pix, out_file))
        else:
            out_sub = dst / rel_dir
            out_sub.mkdir(parents=True, exist_ok=True)
            for f in _pixel_parquet_files(ppath):
                df = pl.read_parquet(f)
                if exprs:
                    df = df.with_columns(exprs)
                _atomic_write_parquet(df, out_sub / f.name)
                total_rows += df.height
            dst_parts.append((order, pix, out_sub))

    if use_dataset_dir:
        (dst / "dataset").mkdir(exist_ok=True)
    footer_rows, n_files = _write_parquet_dataset_metadata(dst, dst_parts)
    if footer_rows != total_rows:
        raise CrossMatchError(
            f"Staged row mismatch during string repair: {footer_rows} != {total_rows}"
        )
    _write_partition_info_csv(dst, dst_parts, include_stats=True)
    _copy_aux_files(src, dst)

    # Write HATS v1.0 hats.properties (+ keep properties mirror for hats<0.12 compat).
    src_props_path = (
        src / "hats.properties" if (src / "hats.properties").is_file() else src / "properties"
    )
    base_lines = _parse_properties_lines(src_props_path) if src_props_path.is_file() else []
    updates: dict[str, str] = {
        "hats_nrows": str(total_rows),
        "hats_ordering": "NESTED",
        "hats_version": "v1.0",
    }
    if epoch is not None:
        updates["hats_coordinate_epoch"] = _format_epoch_jyear(epoch)
    if survey_id:
        updates["hats_cols_survey_id"] = " ".join(survey_id)
    props_text = _render_properties(base_lines, updates)
    _atomic_write_text(dst / "hats.properties", props_text)
    if (src / "properties").is_file():
        _atomic_write_text(dst / "properties", props_text)

    return {
        "action": "repair_string_photometry_tree",
        "src": str(src),
        "staging": str(dst),
        "rows": total_rows,
        "partitions": len(dst_parts),
        "parquet_files": n_files,
        "cast_columns": col_kinds,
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
            terms.append(pl.col(col).is_finite().cast(pl.Int32))
        elif dt.is_integer() or dt == pl.Boolean:
            terms.append(pl.col(col).is_not_null().cast(pl.Int32))
    if not terms:
        return pl.lit(0, dtype=pl.Int32)
    return pl.sum_horizontal(terms).cast(pl.Int32)


def _dedup_frame_deterministic(
    df: pl.DataFrame, id_cols: list[str], exclude_score: set[str]
) -> tuple[pl.DataFrame, int]:
    """Deduplicate ``df`` on ``id_cols``, keeping highest-completeness row (first tie-break)."""
    n_before = df.height
    if n_before <= 1:
        return df, 0
    if df.select(id_cols).n_unique() == n_before:
        return df, 0
    score_col = "__repair_score__"
    idx_col = "__repair_idx__"
    scored = df.with_columns(
        _row_completeness_expr(df, exclude_score).alias(score_col),
        pl.arange(0, n_before, dtype=pl.Int64).alias(idx_col),
    )
    # Sort by (id_cols asc, score desc, original idx asc), keep first per id_cols,
    # then restore original row order.
    deduped = (
        scored.sort(
            by=[*id_cols, score_col, idx_col],
            descending=[False] * len(id_cols) + [True, False],
        )
        .unique(subset=id_cols, keep="first", maintain_order=False)
        .sort(idx_col)
        .drop([score_col, idx_col])
    )
    return deduped, n_before - deduped.height


def deduplicate_hats_tree(
    src_path: str | Path,
    staging_dir: str | Path,
    *,
    id_cols: Sequence[str],
    epoch: float | None = None,
) -> dict[str, Any]:
    """Deterministically deduplicate a HATS tree on ``id_cols`` into ``staging_dir``.

    Handles both within-partition and cross-partition duplicates in bounded
    memory, keeping the row with the most finite science values (tie-breaking
    deterministically by first occurrence). Updates ``hats_nrows``,
    ``partition_info.csv``, ``_common_metadata``/``_metadata``, and
    ``hats.properties``.
    """
    src = Path(src_path).expanduser().resolve()
    dst = Path(staging_dir).expanduser().resolve()
    id_list = [c.strip() for c in id_cols if c.strip()]
    if not id_list:
        raise CrossMatchError("deduplicate_hats_tree requires at least one ID column")
    if not src.is_dir():
        raise CrossMatchError(f"Source HATS directory does not exist: {src}")
    parts = list_hats_pixels(src)
    if not parts:
        raise CrossMatchError(f"No HATS partitions found under {src}")
    _prepare_staging(src, dst, "deduplicate_hats_tree")

    props = read_properties(src) or {}
    ra_col = props.get("hats_col_ra") or "ra"
    dec_col = props.get("hats_col_dec") or "dec"
    hp_col = props.get("hats_col_healpix") or "_healpix_29"
    exclude_score = {*id_list, ra_col, dec_col, hp_col}

    t0 = time.perf_counter()
    rows_before = 0
    dropped_within = 0
    dst_parts: list[tuple[int, int, Path]] = []
    # Track compact uint64 row hashes per partition to detect any cross-partition duplicates.
    part_hash_arrays: list[np.ndarray] = []

    for order, pix, ppath in parts:
        files = _pixel_parquet_files(ppath)
        if not files:
            continue
        df = (
            pl.concat([pl.read_parquet(f) for f in files], how="vertical")
            if len(files) > 1
            else pl.read_parquet(files[0])
        )
        rows_before += df.height
        deduped, n_drop = _dedup_frame_deterministic(df, id_list, exclude_score)
        dropped_within += n_drop
        part_hash_arrays.append(deduped.select(id_list).hash_rows(seed=0).to_numpy())

        rel = ppath.relative_to(src)
        out_path = dst / rel
        if ppath.is_file():
            _atomic_write_parquet(deduped, out_path)
            dst_parts.append((order, pix, out_path))
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            _atomic_write_parquet(deduped, out_path / files[0].name)
            dst_parts.append((order, pix, out_path))

    # Cross-partition duplicate pass (exact via compact uint64 hashes; only rewrites if needed).
    dropped_cross = 0
    if len(part_hash_arrays) > 1:
        all_h = np.concatenate(part_hash_arrays)
        all_h.sort()
        dup_mask = all_h[1:] == all_h[:-1]
        if np.any(dup_mask):
            dup_hashes = set(np.unique(all_h[1:][dup_mask]).tolist())
            # Resolve winners across partitions: highest completeness score, lowest part_idx tie-break.
            best_by_key: dict[tuple[Any, ...], tuple[int, int]] = {}
            for p_idx, (_, _, ppath) in enumerate(dst_parts):
                pfile = _pixel_parquet_files(ppath)[0]
                df = pl.read_parquet(pfile)
                h_arr = df.select(id_list).hash_rows(seed=0).to_numpy()
                cand_mask = np.isin(h_arr, list(dup_hashes))
                if not np.any(cand_mask):
                    continue
                sub = df.filter(pl.Series(cand_mask))
                scores = sub.select(_row_completeness_expr(sub, exclude_score).alias("_s"))[
                    "_s"
                ].to_list()
                keys = sub.select(id_list).rows()
                for k, sc in zip(keys, scores, strict=True):
                    prev = best_by_key.get(k)
                    if prev is None or sc > prev[0]:
                        best_by_key[k] = (sc, p_idx)

            # Rewrite only partitions that lose a cross-partition duplicate.
            for p_idx, (_, _, ppath) in enumerate(dst_parts):
                pfile = _pixel_parquet_files(ppath)[0]
                df = pl.read_parquet(pfile)
                h_arr = df.select(id_list).hash_rows(seed=0).to_numpy()
                cand_mask = np.isin(h_arr, list(dup_hashes))
                if not np.any(cand_mask):
                    continue
                keep = np.ones(df.height, dtype=bool)
                cand_indices = np.where(cand_mask)[0]
                cand_keys = df.filter(pl.Series(cand_mask)).select(id_list).rows()
                for row_i, k in zip(cand_indices.tolist(), cand_keys, strict=True):
                    winner = best_by_key.get(k)
                    if winner is not None and winner[1] != p_idx:
                        keep[row_i] = False
                n_lose = int(np.sum(~keep))
                if n_lose > 0:
                    dropped_cross += n_lose
                    _atomic_write_parquet(df.filter(pl.Series(keep)), pfile)

    rows_after, n_files = _write_parquet_dataset_metadata(dst, dst_parts)
    if rows_after != rows_before - dropped_within - dropped_cross:
        raise CrossMatchError(
            f"Dedup conservation violated: {rows_after} != {rows_before} - {dropped_within} - {dropped_cross}"
        )
    _write_partition_info_csv(dst, dst_parts, include_stats=True)
    _copy_aux_files(src, dst)

    src_props_path = (
        src / "hats.properties" if (src / "hats.properties").is_file() else src / "properties"
    )
    base_lines = _parse_properties_lines(src_props_path) if src_props_path.is_file() else []
    updates: dict[str, str] = {
        "hats_nrows": str(rows_after),
        "hats_ordering": "NESTED",
        "hats_version": "v1.0",
        "hats_cols_survey_id": " ".join(id_list),
    }
    if epoch is not None:
        updates["hats_coordinate_epoch"] = _format_epoch_jyear(epoch)
    props_text = _render_properties(base_lines, updates)
    _atomic_write_text(dst / "hats.properties", props_text)
    if (src / "properties").is_file():
        _atomic_write_text(dst / "properties", props_text)

    return {
        "action": "deduplicate_hats_tree",
        "src": str(src),
        "staging": str(dst),
        "id_cols": id_list,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "dropped_within_partition": dropped_within,
        "dropped_cross_partition": dropped_cross,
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
    wrote_hats_props = False
    need_write = False
    generated_meta = False
    meta_rows: int | None = None
    try:
        base_lines = _parse_properties_lines(source_props)
        existing_map = {k: v for k, v in base_lines if k is not None}

        if existing_map.get("hats_version") != "v1.0":
            updates["hats_version"] = "v1.0"
        if "hats_ordering" not in existing_map:
            updates["hats_ordering"] = "NESTED"
        if epoch is not None and not existing_map.get("hats_coordinate_epoch"):
            updates["hats_coordinate_epoch"] = _format_epoch_jyear(epoch)
        if survey_id and not existing_map.get("hats_cols_survey_id"):
            updates["hats_cols_survey_id"] = " ".join(c.strip() for c in survey_id if c.strip())

        need_write = (not hats_props.is_file()) or bool(updates)
        if need_write and not dry_run:
            _atomic_write_text(hats_props, _render_properties(base_lines, updates))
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
                meta_rows, _ = _write_parquet_dataset_metadata(root, parts)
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
        "wrote_hats_properties": wrote_hats_props,
        "would_write_hats_properties": need_write,
        "generated_parquet_metadata": generated_meta,
        "meta_rows": meta_rows,
    }


# --------------------------------------------------------------------------- #
# 5. Surgical partition-only repair (Euclid _healpix_29 / deep dup / SDSS dup)
# --------------------------------------------------------------------------- #
def repair_partitions_surgical(
    root_path: str | Path,
    *,
    recompute_hp29: bool = False,
    dedup_id_cols: Sequence[str] | None = None,
    epoch: float | None = None,
    backup_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan all partitions in bounded batches and atomically rewrite ONLY affected partitions.

    Designed for multi-TB HATS trees (e.g. Euclid DR1 wide/deep, SDSS) where
    only 1–5 partitions have a 1-LSB ``_healpix_29`` rounding mismatch or a
    handful of duplicate IDs. Never copies or rewrites unaffected partitions.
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
    hp_col = props.get("hats_col_healpix") or "_healpix_29"
    hp_order = int(props.get("hats_col_healpix_order") or 29)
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

    touched_files: list[dict[str, Any]] = []
    total_hp29_fixed = 0
    total_dups_dropped = 0
    total_schema_fixed = 0

    # Resolve canonical reference Parquet/Arrow schema (from _common_metadata if it matches
    # untouched leaf partitions) so any previously-aborted Polars rewrite with nullable mismatch
    # is also healed automatically without touching clean partitions.
    ref_arrow_schema: pa.Schema | None = None
    ref_pq_schema: pq.ParquetSchema | None = None
    ref_format_version: str | None = None
    cm_candidates = (root / "dataset" / "_common_metadata", root / "_common_metadata")
    for cm_path in cm_candidates:
        if cm_path.is_file():
            cm_pf = pq.ParquetFile(cm_path)
            sample_files: list[Path] = []
            for idx in (0, len(parts) - 1):
                for sf in _pixel_parquet_files(parts[idx][2])[:1]:
                    if sf not in sample_files:
                        sample_files.append(sf)
            if any(pq.ParquetFile(sf).schema.equals(cm_pf.schema) for sf in sample_files):
                ref_arrow_schema = cm_pf.schema_arrow
                ref_pq_schema = cm_pf.schema
                ref_format_version = cm_pf.metadata.format_version
            break

    for order, pix, ppath in parts:
        files = _pixel_parquet_files(ppath)
        for f in files:
            pf = pq.ParquetFile(f)
            rel_str = f.relative_to(root).as_posix()
            b_file = (bdir / rel_str) if bdir is not None else None

            if b_file is not None and b_file.is_file():
                bpf = pq.ParquetFile(b_file)
                target_schema = bpf.schema_arrow
                target_version = bpf.metadata.format_version
                schema_mismatch = not pf.schema.equals(bpf.schema)
            elif (
                ref_arrow_schema is not None
                and ref_pq_schema is not None
                and set(ref_arrow_schema.names) == set(pf.schema_arrow.names)
            ):
                target_schema = ref_arrow_schema
                target_version = ref_format_version
                schema_mismatch = not pf.schema.equals(ref_pq_schema)
            else:
                target_schema = pf.schema_arrow
                target_version = pf.metadata.format_version
                schema_mismatch = False

            col_names = set(pf.schema_arrow.names)
            need_scan_cols: list[str] = []
            check_hp = (
                recompute_hp29
                and hp_col in col_names
                and ra_col in col_names
                and dec_col in col_names
            )
            check_dup = bool(id_list) and all(c in col_names for c in id_list)
            if check_hp:
                for c in (ra_col, dec_col, hp_col):
                    if c not in need_scan_cols:
                        need_scan_cols.append(c)
            if check_dup:
                for c in id_list:
                    if c not in need_scan_cols:
                        need_scan_cols.append(c)
            if not need_scan_cols and not schema_mismatch:
                continue

            hp_bad_count = 0
            dup_found = False
            seen_hashes: set[int] = set()
            if need_scan_cols:
                for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=need_scan_cols):
                    bdf = pl.from_arrow(batch)
                    assert isinstance(bdf, pl.DataFrame)
                    if bdf.height == 0:
                        continue
                    if check_hp:
                        ra = bdf[ra_col].cast(pl.Float64).to_numpy()
                        dec = bdf[dec_col].cast(pl.Float64).to_numpy()
                        valid = (
                            np.isfinite(ra)
                            & np.isfinite(dec)
                            & (ra >= 0.0)
                            & (ra < 360.0)
                            & (dec >= -90.0)
                            & (dec <= 90.0)
                        )
                        if np.any(valid):
                            expected = healpix(ra[valid], dec[valid], hp_order)
                            actual = bdf[hp_col].to_numpy()[valid].astype(np.int64)
                            hp_bad_count += int(np.sum(actual != expected))
                    if check_dup and not dup_found:
                        h_arr = bdf.select(id_list).hash_rows(seed=0).to_numpy()
                        uniq = np.unique(h_arr)
                        if uniq.size < h_arr.size:
                            dup_found = True
                        else:
                            for hv in uniq.tolist():
                                if hv in seen_hashes:
                                    dup_found = True
                                    break
                                seen_hashes.add(hv)

            if hp_bad_count == 0 and not dup_found and not schema_mismatch:
                continue

            # Partition needs surgical rewrite.
            entry_info: dict[str, Any] = {
                "file": rel_str,
                "order": order,
                "pixel": pix,
                "hp29_fixed": hp_bad_count,
                "dups_dropped": 0,
                "schema_fixed": schema_mismatch,
            }
            if dry_run:
                touched_files.append(entry_info)
                total_hp29_fixed += hp_bad_count
                if schema_mismatch:
                    total_schema_fixed += 1
                continue

            if b_file is not None:
                b_file.parent.mkdir(parents=True, exist_ok=True)
                if not b_file.exists():
                    shutil.copy2(f, b_file)

            df = pl.read_parquet(f)
            orig_mode = stat.S_IMODE(os.stat(f).st_mode)
            if check_hp and hp_bad_count > 0:
                ra = df[ra_col].cast(pl.Float64).to_numpy()
                dec = df[dec_col].cast(pl.Float64).to_numpy()
                valid = (
                    np.isfinite(ra)
                    & np.isfinite(dec)
                    & (ra >= 0.0)
                    & (ra < 360.0)
                    & (dec >= -90.0)
                    & (dec <= 90.0)
                )
                new_hp = df[hp_col].to_numpy().copy()
                if np.any(valid):
                    new_hp[valid] = healpix(ra[valid], dec[valid], hp_order).astype(new_hp.dtype)
                df = df.with_columns(pl.Series(hp_col, new_hp).cast(df.schema[hp_col]))
                total_hp29_fixed += hp_bad_count

            if check_dup and dup_found:
                df, n_drop = _dedup_frame_deterministic(df, id_list, exclude_score)
                entry_info["dups_dropped"] = n_drop
                total_dups_dropped += n_drop

            if schema_mismatch:
                total_schema_fixed += 1

            _atomic_write_parquet(
                df,
                f,
                arrow_schema=target_schema,
                parquet_version=target_version,
            )
            os.chmod(f, orig_mode)
            touched_files.append(entry_info)

    # Refresh metadata if any partition was modified and not dry_run.
    new_nrows: int | None = None
    if touched_files and not dry_run:
        if bdir is not None:
            for mf in ("hats.properties", "properties", "partition_info.csv"):
                mp = root / mf
                if mp.is_file() and not (bdir / mf).exists():
                    (bdir / mf).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(mp, bdir / mf)
        new_nrows, _ = _write_parquet_dataset_metadata(root, parts)
        if (
            total_dups_dropped > 0
            or total_schema_fixed > 0
            or str(new_nrows) != props.get("hats_nrows")
        ):
            # Preserve minimal vs full partition_info.csv format.
            pinfo_path = root / "partition_info.csv"
            include_stats = True
            if pinfo_path.is_file():
                cols = pl.read_csv(pinfo_path, n_rows=1).columns
                include_stats = "count" in cols or "file_loc" in cols
            _write_partition_info_csv(root, parts, include_stats=include_stats)

        src_props_path = (
            root / "hats.properties"
            if (root / "hats.properties").is_file()
            else root / "properties"
        )
        base_lines = _parse_properties_lines(src_props_path) if src_props_path.is_file() else []
        updates: dict[str, str] = {"hats_nrows": str(new_nrows), "hats_version": "v1.0"}
        if epoch is not None:
            updates["hats_coordinate_epoch"] = _format_epoch_jyear(epoch)
        props_text = _render_properties(base_lines, updates)
        _atomic_write_text(root / "hats.properties", props_text)
        if (root / "properties").is_file():
            _atomic_write_text(root / "properties", props_text)

    return {
        "action": "repair_partitions_surgical",
        "path": str(root),
        "dry_run": dry_run,
        "partitions_scanned": len(parts),
        "partitions_modified": len(touched_files),
        "hp29_rows_fixed": total_hp29_fixed,
        "duplicate_rows_dropped": total_dups_dropped,
        "schema_files_fixed": total_schema_fixed,
        "new_nrows": new_nrows,
        "touched_files": touched_files,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- #
# 6. Atomic stage-verify-swap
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
    chmod_public: bool = True,
    allow_warn: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run 6-layer ``qa_hats`` on ``staged_path`` and atomically swap into ``target_path``.

    Refuses to swap if any QA layer reports ``FAIL`` (and unless
    ``allow_warn=True``, requires strict ``PASS`` on all 6 layers L1–L6).
    Handles cross-filesystem staging cleanly by copying onto a hidden sibling
    under ``target_path.parent`` before executing the same-filesystem atomic
    ``os.replace`` swap with automatic rollback on error.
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
    assert_writable(staged, "verify_and_swap_staged_tree staged tree")
    if not dry_run:
        assert_writable(target, "verify_and_swap_staged_tree target")
        assert_writable(backup, "verify_and_swap_staged_tree backup")

    if chmod_public:
        fix_acl_public(staged, dry_run=False)

    report = qa_hats(
        staged,
        qa_output_dir,
        id_cols=id_cols,
        epoch=epoch,
        gaia_ref=gaia_ref,
        sample_parts=sample_parts,
        expect_acl="public" if chmod_public else None,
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

    # Ensure the directory we rename into `target` can be atomically os.replace()'d
    # into `target.parent` (guards against CephFS cross-quota EXDEV even when st_dev matches).
    if _can_atomic_rename(staged.parent, target.parent):
        ready_src = staged
        temp_sibling: Path | None = None
    else:
        temp_sibling = target.parent / f".{target.name}.new-{os.getpid()}-{secrets.token_hex(4)}"
        if temp_sibling.exists():
            shutil.rmtree(temp_sibling)
        shutil.copytree(staged, temp_sibling)
        if chmod_public:
            fix_acl_public(temp_sibling, dry_run=False)
        ready_src = temp_sibling

    had_target = target.exists()
    try:
        if had_target:
            if backup.exists():
                shutil.rmtree(backup)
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
