"""Column projection for HATS trees.

A full HATS catalogue is often far wider than a crossmatch needs (Gaia DR3
has 225 columns, SDSS DR16 130).  Mirroring the whole tree and then selecting
columns at read time still pays for the bytes and the cache space.  This
module writes a narrow HATS tree with the same partition layout, so
``ray-anchor`` and ``ray-union`` can mirror only the columns they use.

The projection is deliberately structural: partition order/pixel, row counts,
and the ``hats.properties``/``partition_info`` metadata are preserved.  It does
not re-tile or re-order the catalogue.  The selection and the source's
properties are validated before a resume state is written.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import tempfile
import urllib.error
import urllib.parse
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import polars as pl

from .exceptions import CrossMatchError, InputError, OptionError
from .hats_properties import (
    declared_epoch,
    hats_properties,
    partition_rel,
    write_hats_metadata,
    write_text_atomic,
)
from .healpix import HEALPIX29, ORDER29
from .io_utils import is_hats_dir
from .ray_union import (
    _atomic_write_parquet,
    _catalogue_root,
    _catalogue_schema,
    _list_partitions,
    _local_partition_fingerprint,
    _parquet_row_count,
    _read_hats_properties,
    _validate_partition_inventory,
)
from .resolver import CatalogueResolver
from .sources import CatalogueSource
from .storage import LocalStorage, open_storage

logger = logging.getLogger(__name__)


def _read_projected(storage: Any, part_rel: str, columns: Sequence[str]) -> pl.DataFrame:
    if isinstance(storage, LocalStorage):
        return pl.read_parquet(Path(storage.root) / part_rel, columns=list(columns))
    tmpdir = Path(tempfile.mkdtemp(prefix="xmatcher-project-"))
    try:
        local = tmpdir / "part.parquet"
        storage.stage_in(part_rel, local)
        return pl.read_parquet(local, columns=list(columns))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _validate_columns(schema: Collection[str], columns: Sequence[str], *, source: str) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for column in columns:
        if column in seen:
            continue
        if column not in schema:
            raise CrossMatchError(
                f"catalogue '{source}': column '{column}' is not in the HATS schema"
            )
        seen.add(column)
        ordered.append(column)
    if not ordered:
        raise CrossMatchError("project-hats needs at least one column")
    return ordered


_STATE_NAME = "project.state"


def _check_resumed(dest: Path, expected: Mapping[str, Any]) -> None:
    """Refuse a finished partition whose columns or types are not the projection's.

    The row count alone would accept a file another projection, or a
    changed source, left behind.
    """
    found = dict(pl.read_parquet_schema(dest))
    if found != dict(expected):
        raise CrossMatchError(
            f"project-hats resume: {dest} holds {found} but the projection is "
            f"{dict(expected)}; use a new output directory"
        )


def _prepare_output(
    out: Path, fingerprint: dict[str, Any], *, resume: bool, overwrite: bool
) -> None:
    """Validate/initialize a projection directory for a new or resumed run."""
    if overwrite and out.is_dir():
        entries = {path.name for path in out.iterdir()}
        if entries and not (is_hats_dir(out) or _STATE_NAME in entries):
            raise InputError(
                f"project-hats output {out} is not a HATS tree, so it is not replaced; "
                "write to a new directory"
            )
        shutil.rmtree(out)
    if not out.exists():
        out.mkdir(parents=True, exist_ok=True)
    elif not out.is_dir():
        raise CrossMatchError(f"project-hats output {out} is not a directory")
    elif any(out.iterdir()):
        if not resume:
            raise CrossMatchError(
                f"project-hats output {out} already exists and is not empty; write to a "
                "new directory, or pass overwrite=True (--overwrite) to replace it or "
                "resume=True (--resume) to finish it"
            )
        state_path = out / _STATE_NAME
        try:
            prior = json.loads(state_path.read_text())
        except (OSError, ValueError) as exc:
            raise CrossMatchError(
                f"project-hats output {out} is non-empty but has no resume state; "
                "write to a new directory or remove the old tree"
            ) from exc
        if prior != fingerprint:
            raise CrossMatchError(
                f"project-hats resume state in {out} does not match this source/column "
                "projection; use a new output directory"
            )
    write_text_atomic(json.dumps(fingerprint, indent=2, sort_keys=True), out / _STATE_NAME)


def _remote_properties(
    root: str, files: Sequence[Mapping[str, Any]], bucket: Any
) -> dict[str, str]:
    """The properties of a remote tree (``hats.properties`` before a legacy ``properties``)."""
    from .community import _parse_properties_text  # noqa: PLC0415
    from .mirror import _http_request  # noqa: PLC0415

    listed = {entry["rel"] for entry in files}
    for name in ("hats.properties", "properties"):
        if name in listed:
            body, _ = _http_request(f"{root}/{name}", bucket)
            return _parse_properties_text(body.decode("utf-8", "replace"))
    return {}


def _projected_props(
    props: dict[str, str], selected: Sequence[str], *, source: CatalogueSource
) -> dict[str, str]:
    """Source properties made true for a projection of ``selected`` columns.

    The projection keeps the source's name, epoch and description. A column
    key survives only when its column does: a copied ``hats_col_ra`` or
    ``hats_cols_survey_id`` naming a dropped column would advertise a column
    the narrow tree does not have (a composite survey id needs every part).
    Counts and other statistics are recomputed by
    :func:`xmatcher.hats_properties.write_hats_metadata`.
    """

    def kept(column: str | None) -> str | None:
        return column if column and column in selected else None

    ra = kept(source.ra_column) or kept(props.get("hats_col_ra"))
    dec = kept(source.dec_column) or kept(props.get("hats_col_dec"))
    if not (ra and dec):
        needed = [
            source.ra_column or props.get("hats_col_ra") or "RA",
            source.dec_column or props.get("hats_col_dec") or "Dec",
        ]
        raise InputError(
            f"columns must include the positions ({', '.join(needed)}): a HATS catalogue "
            "without them cannot be opened or matched."
        )
    survey_id = (props.get("hats_cols_survey_id") or "").split()
    # An epoch that is not a Julian year (B1950) is copied as the source wrote it.
    epoch, foreign_epoch = declared_epoch(props)
    out = hats_properties(
        name=props.get("obs_collection") or source.name,
        ra_column=ra,
        dec_column=dec,
        epoch=epoch if epoch is not None or foreign_epoch else source.epoch,
        healpix_column=kept(props.get("hats_col_healpix") or HEALPIX29),
        healpix_order=int(props.get("hats_col_healpix_order") or ORDER29),
        survey_id=survey_id if survey_id and all(c in selected for c in survey_id) else (),
        default_columns=selected,
        inherited=props,
    )
    return {**out, **foreign_epoch}


def _project_remote_http(
    source: CatalogueSource,
    output: Path,
    columns: Sequence[str],
    *,
    rate_limit_rps: float,
    resume: bool,
    overwrite: bool,
    progress_cb: Callable[[str], None] | None,
) -> dict[str, Any]:
    """Project an HTTPS HATS tree without mirroring every column first."""
    from .mirror import TokenBucket, _http_request, _is_partition, _remote_hats_listing

    root = str(source.access_identifier or "").rstrip("/")
    bucket = TokenBucket(rate_limit_rps or 0.0)
    files = _remote_hats_listing(source, bucket)
    pixel_files = [entry for entry in files if _is_partition(entry["rel"])]
    if not pixel_files:
        raise CrossMatchError(f"catalogue '{source.name}' has no remote HATS partitions")

    import pyarrow.parquet as pq  # noqa: PLC0415

    try:
        schema_body, _ = _http_request(f"{root}/dataset/_common_metadata", bucket)
    except urllib.error.HTTPError as exc:
        if exc.code not in (403, 404):
            raise
        schema_body = None
    if not schema_body or not schema_body.startswith(b"PAR1"):
        # The file is optional: a partition has the same schema.
        schema_body, _ = _http_request(f"{root}/{pixel_files[0]['rel']}", bucket)
    schema = pq.read_schema(io.BytesIO(schema_body or b""))
    selected = _validate_columns(schema.names, columns, source=source.name)
    props = _remote_properties(root, files, bucket)
    narrow_props = _projected_props(props, selected, source=source)
    expected = cast(pl.DataFrame, pl.from_arrow(schema.empty_table())).select(selected).schema
    # The resume state is written once everything is validated. It names the
    # validated selection and the remote files, so a tree that changed since
    # (a new release) is never resumed into a mix of both.
    fingerprint = {
        "source": root,
        "columns": selected,
        "input_files": sorted([e["rel"], e.get("size")] for e in pixel_files),
    }
    _prepare_output(output, fingerprint, resume=resume, overwrite=overwrite)
    # CDS accepts up to eight comma-separated column names on a partition URL;
    # other servers ignore the parameter, in which case the first response is
    # the full row group and we select locally.
    chunks = [selected[i : i + 8] for i in range(0, len(selected), 8)]

    def read_file(rel: str) -> pl.DataFrame:
        """The selected columns of one remote partition file."""
        frames: list[pl.DataFrame] = []
        for chunk in chunks:
            # CDS expects literal commas between column names;
            # percent-encoding them (`%2C`) is rejected with HTTP 400.
            # Encode individual names only (brackets and spaces are legal
            # column characters).
            query = "columns=" + ",".join(urllib.parse.quote(column, safe="") for column in chunk)
            body, _ = _http_request(f"{root}/{rel}?{query}", bucket)
            if set(pq.read_schema(io.BytesIO(body)).names) != set(chunk):
                # The server ignored `columns`; read the whole file once and
                # project locally rather than repeating it.
                table = pq.read_table(io.BytesIO(body), columns=selected)
                return cast(pl.DataFrame, pl.from_arrow(table))
            table = pq.read_table(io.BytesIO(body), columns=chunk)
            frames.append(cast(pl.DataFrame, pl.from_arrow(table)))
        return pl.concat(frames, how="horizontal")

    out = output
    info_rows: list[tuple[int, int, int]] = []
    # A pixel is one file, or the files of an ``Npix=N/`` directory.
    pixels: dict[tuple[int, int], list[str]] = {}
    for entry in pixel_files:
        order, pix = (
            int(entry["rel"].split(f"{key}=", 1)[1].split("/", 1)[0].split(".", 1)[0])
            for key in ("Norder", "Npix")
        )
        pixels.setdefault((order, pix), []).append(entry["rel"])
    for i, ((order, pix), rels) in enumerate(pixels.items()):
        dest = out / "dataset" / partition_rel(order, pix)
        if resume and dest.exists():
            _check_resumed(dest, expected)
            count = _parquet_row_count(dest)
        else:
            frame = pl.concat([read_file(rel) for rel in rels])
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_parquet(frame, dest)
            count = frame.height
        info_rows.append((order, pix, count))
        if progress_cb and (i + 1 == len(pixels) or (i + 1) % 100 == 0):
            progress_cb(f"project-hats: {i + 1}/{len(pixels)} remote partitions")

    declared = next((entry["nrows"] for entry in files if "nrows" in entry), None)
    written = sum(count for _, _, count in info_rows)
    if declared is not None and written != declared:
        raise InputError(
            f"The HATS catalogue '{source.name}' at {root} declares {declared:,} rows but its "
            f"partitions hold {written:,}, so {out} is incomplete: remove it, and try again "
            "later or report the difference to the archive."
        )
    stats = write_hats_metadata(out, info_rows, narrow_props)
    return {"rows": stats["rows"], "columns": selected, "partitions": stats["partitions"]}


def project_hats(
    source: CatalogueSource | str | Path,
    output: str | Path,
    columns: Sequence[str],
    *,
    cache_root: str | None = None,
    hats_split_rows: int = 100_000,
    no_sync: bool = False,
    rate_limit_rps: float = 1.0,
    resume: bool = False,
    overwrite: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Write a narrow HATS tree at ``output`` with only ``columns``.

    ``source`` is a local HATS tree, or the name, identifier or URL of a
    remote HATS or TAP catalogue.  An HTTPS HATS tree is projected
    partition-by-partition without mirroring the full tree first.  Other
    remote sources are mirrored unless ``no_sync``, when a cached copy must
    already exist.  ``resume`` finishes an interrupted projection, and
    ``overwrite`` replaces a HATS tree at ``output``: it is removed once the
    source and the columns are checked.
    """
    if resume and overwrite:
        raise OptionError("resume finishes an output and overwrite replaces it: use one of them.")
    from .community import resolve_in_place
    from .mirror import _mirrored_source, ensure_mirrored, locate_mirrored
    from .storage import assert_writable

    if not isinstance(source, CatalogueSource):
        source = CatalogueResolver().resolve_source(source)
    if source.is_local and source.access_method != "hats":
        raise InputError(
            f"project-hats reads a HATS catalogue; '{source.name}' is a plain file. Convert "
            f"it first: xmatcher convert {source.path or source.name} OUT.hats "
            f"[--columns {','.join(columns)}]"
        )
    out = Path(output).expanduser()
    assert_writable(out, "project-hats output")
    # A verified read-only community/local copy is projected in place.
    source = resolve_in_place(source, cache_root=cache_root) or source
    if (
        not no_sync
        and source.access_method == "hats"
        and isinstance(source.access_identifier, str)
        and source.access_identifier.startswith(("http://", "https://"))
    ):
        return _project_remote_http(
            source,
            out,
            columns,
            rate_limit_rps=rate_limit_rps,
            resume=resume,
            overwrite=overwrite,
            progress_cb=progress_cb,
        )

    if not no_sync:
        mirrored = ensure_mirrored(
            source,
            cache_root=cache_root,
            hats_split_rows=hats_split_rows,
            progress_cb=progress_cb,
        )
    else:
        root, rel = locate_mirrored(source, cache_root=cache_root)
        mirrored = _mirrored_source(source, open_storage(root), rel, root)

    root, rel = _catalogue_root(mirrored, cache_root)
    storage = open_storage(root)
    parts = _list_partitions(rel, storage)
    if not parts:
        raise CrossMatchError(f"catalogue '{source.name}' has no HATS partitions")
    props = _read_hats_properties(storage, rel)
    _validate_partition_inventory(rel, storage, parts, props, source=source.name)
    schema = _catalogue_schema(storage, parts[0].rel)
    if not schema:
        raise CrossMatchError(f"catalogue '{source.name}': cannot read its HATS schema")
    selected = _validate_columns(schema, columns, source=source.name)
    narrow_props = _projected_props(props, selected, source=source)
    expected = {c: schema[c] for c in selected}

    input_path = Path(storage.root) / rel if isinstance(storage, LocalStorage) else None
    if input_path is not None:
        in_res = input_path.resolve()
        out_res = out.resolve()
        if out_res.is_relative_to(in_res) or in_res.is_relative_to(out_res):
            raise CrossMatchError("project-hats output must not overlap its input")
    fingerprint: dict[str, Any] = {"source": str(input_path or root), "columns": selected}
    if isinstance(storage, LocalStorage):
        fingerprint["input_files"] = _local_partition_fingerprint(storage.root, parts)
    _prepare_output(out, fingerprint, resume=resume, overwrite=overwrite)
    dataset = out / "dataset"
    dataset.mkdir(parents=True, exist_ok=True)

    info_rows: list[tuple[int, int, int]] = []
    for i, part in enumerate(parts):
        dest = dataset / partition_rel(part.order, part.pix)
        if resume and dest.exists():
            _check_resumed(dest, expected)
            count = _parquet_row_count(dest)
            if part.est_rows is not None and count != part.est_rows:
                raise CrossMatchError(f"project-hats resume row count differs from input: {dest}")
        else:
            frame = _read_projected(storage, part.rel, selected)
            dest.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_parquet(frame, dest)
            count = frame.height
        info_rows.append((part.order, part.pix, count))
        if progress_cb and (i + 1 == len(parts) or (i + 1) % 100 == 0):
            progress_cb(f"project-hats: {i + 1}/{len(parts)} partitions")

    stats = write_hats_metadata(out, info_rows, narrow_props)
    logger.info("project-hats: wrote %d rows x %d columns to %s", stats["rows"], len(selected), out)
    return {"rows": stats["rows"], "columns": selected, "partitions": stats["partitions"]}


__all__ = ["project_hats"]
