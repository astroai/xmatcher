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
``pl.Binary``. Multi-D table columns (no polars equivalent) are dropped.
Masked values become nulls automatically.
"""

import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from .exceptions import InputError

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".parquet", ".csv", ".tsv", ".tab", ".fits", ".fit", ".hats"}

# A HATS catalogue root carries a ``properties`` file (``hats.properties`` is
# accepted too, as by the mirror and the HATS readers).
_HATS_MARKERS = ("properties", "hats.properties")

FrameLike = pl.DataFrame | pl.LazyFrame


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

    Multi-D columns are dropped (no polars equivalent) and ``bytes`` string
    columns are decoded to UTF-8. Masked values become nulls.
    """
    import pyarrow as pa

    keep = [name for name in table.colnames if getattr(table[name], "ndim", 1) == 1]
    dropped = set(table.colnames) - set(keep)
    if dropped:
        logger.debug(
            "astropy_table_to_polars: dropping %d multi-dimensional column(s): %s",
            len(dropped),
            sorted(dropped),
        )
    if not keep:
        return pl.DataFrame()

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
        pa_cols[name] = pa.array(arr, mask=mask)

    df = pl.DataFrame(pa.table(pa_cols))
    logger.debug(
        "Loaded astropy table via Arrow: %d rows, %d columns.",
        df.height,
        df.width,
    )
    return df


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


def _read_fits(path: Path) -> pl.DataFrame:
    """Read a local FITS table with Torchfits, falling back to Astropy.

    Torchfits keeps the local catalogue path Arrow/Polars-native. Astropy
    serves as the fallback for FITS variants Torchfits does not support.
    """
    last_err = None
    try:
        from torchfits import table as torchfits_table
    except ImportError:
        # Local installs with typed torchfits stubs infer Module; CI without the
        # package treats the import as Any. Keep None assignment explicit either way.
        torchfits_table = None  # type: ignore[assignment]

    if torchfits_table is not None:
        for hdu in (1, 0):
            try:
                frame = torchfits_table.read_polars(str(path), hdu=hdu).frame
                last_err = None
                # FITS uses sentinels for some masked cells. Torchfits can
                # expose masked strings as "" and masked floats as NaN, so
                # consult Astropy when either value could be a lost mask.
                from astropy.io import fits

                with fits.open(path, memmap=True) as hdus:
                    header = hdus[hdu].header
                    integer_nulls = any(key.startswith("TNULL") or key == "BLANK" for key in header)
                    # ponytail: fall back for any Astropy-serialized table instead
                    # of parsing its COMMENT YAML; narrow this if that fallback is
                    # costly, by detecting only serialized mask mappings.
                    serialized_columns = any(
                        card.keyword == "COMMENT"
                        and card.value.strip() == "--BEGIN-ASTROPY-SERIALIZED-COLUMNS--"
                        for card in header.cards
                    )
                possible_nulls = (
                    any(
                        (dtype == pl.String and (frame[name] == "").any())
                        or (dtype.is_float() and frame[name].is_nan().any())
                        for name, dtype in frame.schema.items()
                    )
                    or integer_nulls
                    or serialized_columns
                )
                if not possible_nulls:
                    return frame
                logger.debug(
                    "Torchfits may have lost FITS masks for %s; falling back to Astropy.", path
                )
                break
            except Exception as exc:  # try next HDU, then Astropy fallback
                last_err = exc
        if last_err is not None:
            logger.debug(
                "Torchfits could not read %s (%s); falling back to Astropy.", path, last_err
            )

    from astropy.table import Table

    for hdu in (1, 0):
        try:
            table = Table.read(path, hdu=hdu)
            return astropy_table_to_polars(table)
        except Exception as exc:  # try next HDU
            last_err = exc
    raise InputError(f"Could not read a table from FITS file {path}: {last_err}")


def scan_frame(path: str | Path) -> pl.LazyFrame:
    """Return a ``LazyFrame`` for a local catalogue file.

    Parquet and CSV are scanned lazily (projection/predicate push-down). FITS
    reads are eager and then exposed as a lazy frame; they use optional
    Torchfits first and Astropy as a fallback.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pl.scan_parquet(p)
    if suffix == ".csv":
        return pl.scan_csv(p)
    if suffix in (".tsv", ".tab"):
        return pl.scan_csv(p, separator="\t")
    if suffix in (".fits", ".fit"):
        return _read_fits(p).lazy()
    raise InputError(f"Unsupported file format '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}")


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

    Raises
    ------
    CrossMatchError
        If ``cdshealpix`` is not installed.
    """
    try:
        import cdshealpix  # noqa: F401
    except ImportError as exc:
        from .exceptions import CrossMatchError

        raise CrossMatchError(
            "HATS output requires the optional 'cdshealpix' package. "
            "Install it with `pip install xmatcher[hats]`."
        ) from exc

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
            frame, staged, ra_column=ra_column, dec_column=dec_column, threshold=threshold
        )
        _replace_hats_output(staged, out)
    logger.info(
        "Wrote HATS catalogue to %s (%d rows, threshold=%d)",
        output_dir,
        frame.height,
        threshold,
    )


def _replace_hats_output(staged: Path, out: Path) -> None:
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise InputError(f"HATS output must be a directory: '{out}'")
    existing = {path.name for path in out.iterdir()} if out.exists() else set()
    if not existing:
        os.replace(staged, out)
        return
    if existing not in (
        {"dataset", "properties", "partition_info.csv"},
        {"dataset", "hats.properties", "partition_info.csv"},
    ) or not is_hats_dir(out):
        raise InputError(
            f"HATS output '{out}' contains other files. Choose a fresh output directory."
        )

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

    Pairs absent from the frame are skipped (a ``2not1`` result has no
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
    hats_threshold: int,
) -> None:
    """Write a frame to a ``vos:`` node: VOSpace has no POSIX path, so the
    frame is written to a local staging area and uploaded through the storage
    layer (single files via ``stage_out``; HATS trees file-by-file via
    :func:`xmatcher.mirror._replicate_tree`).
    """
    import shutil
    import tempfile

    from .storage import LocalStorage, open_storage

    root, _, rel = str(output_file).rpartition("/")
    if not root or not rel:
        raise InputError(f"Invalid vos: output '{output_file}' (need a container and a name).")
    storage = open_storage(root)
    suffix = Path(rel).suffix.lower()
    if suffix == ".hats":
        staging = Path(tempfile.mkdtemp(prefix="xmatcher-hats-vos-"))
        try:
            write_hats(
                frame,
                staging / Path(rel).name,
                ra_column=ra_column,
                dec_column=dec_column,
                threshold=hats_threshold,
            )
            from .mirror import _replicate_tree

            _replicate_tree(LocalStorage(str(staging)), storage, "")
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        logger.info("Wrote HATS catalogue to %s", output_file)
        return

    staging = Path(tempfile.mkdtemp(prefix="xmatcher-out-vos-"))
    try:
        local = staging / Path(rel).name
        lf = to_lazy(frame)
        if suffix == ".parquet":
            lf.sink_parquet(local, engine="streaming")
        elif suffix == ".csv":
            lf.sink_csv(local, engine="streaming")
        elif suffix in (".tsv", ".tab"):
            lf.sink_csv(local, separator="\t")
        elif suffix in (".fits", ".fit"):
            polars_to_astropy(lf).write(local, overwrite=True)
        else:
            raise InputError(f"Unsupported output format '{suffix}'.")
        storage.stage_out(local, rel)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    logger.info("Wrote results to %s", output_file)


def write_frame(
    frame: FrameLike,
    output_file: str | Path,
    *,
    ra_column: str = "ra",
    dec_column: str = "dec",
    hats_threshold: int = 100_000,
    fallback_positions: Sequence[tuple[str, str]] = (),
) -> None:
    """Write a frame to ``.parquet`` / ``.csv`` / ``.fits`` / ``.hats`` based on the suffix.

    Parquet and CSV are streamed via ``sink_*`` with the polars streaming engine
    so large results never need to be fully materialised in memory.

    When the suffix is ``.hats`` the result is written as a HATS catalogue
    directory (requires ``cdshealpix``).  ``ra_column`` and ``dec_column`` identify
    the spatial columns for partitioning; ``hats_threshold`` controls the
    maximum rows per HEALPix pixel. ``fallback_positions`` lists the other
    catalogues' ``(ra, dec)`` columns of an outer-join result: a HATS output
    then gains ``_union_ra``/``_union_dec``, the first non-null position per
    row (as ``ray-union`` writes), and is partitioned on them, so rows present
    only in a later catalogue keep a position.

    A ``vos:`` output (e.g. ``vos:hats/xmatcher/full.hats``) is staged locally
    and uploaded through the storage layer.
    """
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
            hats_threshold=hats_threshold,
        )
        return
    out = Path(output_file)
    suffix = out.suffix.lower()
    lf = to_lazy(frame)

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".parquet":
            lf.sink_parquet(out, engine="streaming")
        elif suffix == ".csv":
            lf.sink_csv(out, engine="streaming")
        elif suffix in (".tsv", ".tab"):
            lf.sink_csv(out, separator="\t")
        elif suffix in (".fits", ".fit"):
            polars_to_astropy(lf).write(out, overwrite=True, serialize_method="data_mask")
        elif suffix == ".hats":
            write_hats(
                frame, out, ra_column=ra_column, dec_column=dec_column, threshold=hats_threshold
            )
            return
        else:
            raise InputError(f"Unsupported output format '{suffix}'.")
    except OSError as exc:
        raise InputError(f"Could not write '{out}': {exc}") from exc
    logger.info("Wrote results to %s", out)
