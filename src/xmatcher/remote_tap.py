"""TAP backends: cone-search download and same-service ADQL self-join."""

import logging
import math
import re
from collections.abc import Callable
from typing import Any

import polars as pl

from . import capabilities
from .exceptions import ArchiveUnreachableError, CrossMatchError, TapError
from .inputs import read_archive_table
from .io_utils import astropy_table_to_polars
from .matchers import MatchSpec
from .results import SEP_COLUMN, result_names
from .sources import CatalogueSource
from .tap import execute_tap_query, get_tap_service, shown_url

logger = logging.getLogger(__name__)

_REGULAR_TABLE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*")


def _quote_id(name: str) -> str:
    """Quote a column name or alias (double-quoted per the VO's ADQL): a dot is part of it."""
    return '"' + name.replace('"', '""') + '"'


def _quote_table(name: str) -> str:
    """Quote a table name, each part of ``schema.table`` on its own.

    A dot in a VizieR id (``J/other/Nat/567.200/table1``) separates no parts.
    """
    return ".".join(_quote_id(part) for part in ([name] if "/" in name else name.split(".")))


def _select_columns(src: CatalogueSource, requested: list[str] | None) -> str:
    if requested is None and src.default_columns is None:
        return "*"
    cols = set(requested or src.default_columns or [])
    for essential in (src.ra_column, src.dec_column, src.id_column):
        if essential:
            cols.add(essential)
    return ", ".join(sorted(_quote_id(c) for c in cols)) if cols else "*"


def _uses_box_cone(tap_url: str) -> bool:
    """Data Lab rejects ADQL CONTAINS/CIRCLE on many tables; use a RA/Dec box."""
    return "datalab.noirlab.edu" in (tap_url or "").lower()


def _table_ref(access_identifier: str) -> str:
    """A table name as a query's FROM target.

    Regular identifiers (``schema.table``) are written bare: Data Lab and CADC
    do not find a quoted ``"schema"."table"``.  Others, like VizieR's
    ``II/349/ps1``, need the quotes.
    """
    bare = access_identifier.strip().strip('"')
    return bare if _REGULAR_TABLE.fullmatch(bare) else _quote_table(bare)


def _cone_predicate(
    ra_q: str, dec_q: str, ra: float, dec: float, radius_deg: float, *, box: bool
) -> str:
    ra = ra % 360.0
    if not box:
        return (
            f" WHERE 1=CONTAINS(POINT('ICRS', t.{ra_q}, t.{dec_q}),"
            f" CIRCLE('ICRS', {ra}, {dec}, {radius_deg}))"
        )

    dec_lo = max(-90.0, dec - radius_deg)
    dec_hi = min(90.0, dec + radius_deg)
    dec_predicate = f"t.{dec_q} BETWEEN {dec_lo} AND {dec_hi}"
    # A cap reaching either pole spans every RA. Otherwise the spherical
    # tangent-meridian bound is asin(sin(radius) / cos(dec_center)); the
    # tangent-plane radius/cos(dec) approximation can under-fetch.
    if abs(dec) + radius_deg >= 90.0:
        return f" WHERE {dec_predicate}"
    ratio = math.sin(math.radians(radius_deg)) / math.cos(math.radians(dec))
    dra = math.degrees(math.asin(min(1.0, max(-1.0, ratio))))
    ra_lo, ra_hi = ra - dra, ra + dra
    if ra_lo < 0.0:
        ra_predicate = f"(t.{ra_q} >= {ra_lo % 360.0} OR t.{ra_q} <= {ra_hi})"
    elif ra_hi > 360.0:
        ra_predicate = f"(t.{ra_q} >= {ra_lo} OR t.{ra_q} <= {ra_hi % 360.0})"
    else:
        ra_predicate = f"t.{ra_q} BETWEEN {ra_lo} AND {ra_hi}"
    return f" WHERE {ra_predicate} AND {dec_predicate}"


def download_from_tap(
    src: CatalogueSource,
    *,
    ra: float | None = None,
    dec: float | None = None,
    radius_deg: float | None = None,
    columns: list[str] | None = None,
    auth_session: Any | None = None,
    maxrec: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> pl.DataFrame:
    """Download a (optionally cone-limited) catalogue from a TAP service.

    ``progress_cb`` (when supplied) is forwarded to
    :func:`xmatcher.tap.execute_tap_query` so the CLI can surface
    ``"submitting"`` / ``"phase: queued"`` / ``"fetching N rows"`` updates
    as the async TAP job progresses.
    """
    if not src.tap_url or not src.access_identifier:
        raise CrossMatchError(f"Missing tap_url/table for '{src.name}'.")

    region = (ra, dec, radius_deg)
    if any(value is not None for value in region) and not all(
        value is not None for value in region
    ):
        raise CrossMatchError("TAP cone search requires ra, dec, and radius_deg together.")
    if all(value is not None for value in region):
        try:
            ra, dec, radius_deg = (float(value) for value in region)
        except (TypeError, ValueError) as exc:
            raise CrossMatchError(
                "TAP cone search coordinates and radius must be numeric."
            ) from exc
        if (
            not math.isfinite(ra)
            or not math.isfinite(dec)
            or not math.isfinite(radius_deg)
            or not -90.0 <= dec <= 90.0
            or not 0.0 <= radius_deg <= 180.0
        ):
            raise CrossMatchError(
                "TAP cone search requires finite RA, Dec in [-90, 90], and radius_deg in [0, 180]."
            )

    # All catalog-derived identifiers are double-quoted so columns whose names
    # collide with ADQL/SQL reserved words (or contain spaces) don't break the
    # query. Numeric values are floats; safe to interpolate.
    ra_q = _quote_id(src.ra_column)
    dec_q = _quote_id(src.dec_column)
    table_q = _table_ref(src.access_identifier)
    select = _select_columns(src, columns)
    query = f"SELECT {select} FROM {table_q} AS t"
    if ra is not None:
        query += _cone_predicate(
            ra_q,
            dec_q,
            ra,
            dec,
            radius_deg,
            box=_uses_box_cone(src.tap_url),
        )
    service = get_tap_service(src.tap_url, auth_session=auth_session)
    if progress_cb is not None:
        progress_cb(f"connecting to {shown_url(src.tap_url)}")
    try:
        table = execute_tap_query(service, query, maxrec=maxrec, progress_cb=progress_cb)
    except ArchiveUnreachableError as exc:
        raise ArchiveUnreachableError(exc.host, other_archives(src)) from exc
    except TapError as exc:
        hint = ""
        if ra is not None and not _uses_box_cone(src.tap_url):
            hint = (
                " Tip: pass an explicit --cone-ra-deg/--cone-dec-deg/--cone-radius-deg region, or try a "
                "local file cone download first."
            )
        raise TapError(f"{exc}{hint}") from exc
    logger.info("Downloaded %d rows from %s.", len(table), src.name)
    frame = read_archive_table(src, table)
    if ra is not None and _uses_box_cone(src.tap_url):
        # The box holds more than the cone that was asked for.
        from .crossmatch import _cone_filter_frame  # noqa: PLC0415 - avoid an import cycle

        frame = _cone_filter_frame(frame, src.ra_column, src.dec_column, ra, dec, radius_deg)
    return frame


def other_archives(src: CatalogueSource) -> str:
    """A sentence for an error, naming where else ``src`` can be read."""
    if not src.also_at:
        return ""
    return (
        f" Another archive has the same catalogue: use {' or '.join(src.also_at)} "
        "(column names differ)."
    )


def _join_columns(src: CatalogueSource, auth_session: Any | None) -> list[str]:
    """``default_columns``, else every column ``TAP_SCHEMA`` lists, as local engines keep."""
    if src.default_columns:
        return list(src.default_columns)
    from .discovery import get_table_schema

    columns = get_table_schema(src.tap_url, src.access_identifier, auth_session=auth_session)[
        "columns_list"
    ]
    if not columns:
        raise CrossMatchError(
            f"TAP_SCHEMA lists no columns for '{src.access_identifier}'; set default_columns "
            f"for '{src.name}' to choose the columns of the self-join."
        )
    return list(columns)


def tap_self_join(
    src1: CatalogueSource,
    src2: CatalogueSource,
    spec: MatchSpec,
    *,
    auth_session: Any | None = None,
    maxrec: int | None = None,
) -> pl.DataFrame:
    """Spatial crossmatch of two tables on the *same* TAP service via ADQL.

    Each side returns its ``default_columns``, or every column its
    ``TAP_SCHEMA`` lists when it has none, like the local engines.
    """
    if not src1.tap_url or not src2.tap_url:
        raise CrossMatchError("tap_self_join requires both catalogues to declare a TAP URL.")
    if src1.tap_url != src2.tap_url:
        raise CrossMatchError("tap_self_join requires both catalogues on the same TAP service.")
    if not src1.access_identifier or not src2.access_identifier:
        raise CrossMatchError(
            "tap_self_join requires both catalogues to declare a table identifier."
        )
    if not all((src1.ra_column, src1.dec_column, src2.ra_column, src2.dec_column)):
        raise CrossMatchError("tap_self_join requires RA and Dec columns on both catalogues.")
    capabilities.require("tap-server", capabilities.spec_features(spec))

    radius_deg = spec.radius_arcsec / 3600.0
    list1 = _join_columns(src1, auth_session)
    list2 = _join_columns(src2, auth_session)
    a_ra_q = _quote_id(src1.ra_column)
    a_dec_q = _quote_id(src1.dec_column)
    b_ra_q = _quote_id(src2.ra_column)
    b_dec_q = _quote_id(src2.dec_column)
    a_table_q = _table_ref(src1.access_identifier)
    b_table_q = _table_ref(src2.access_identifier)
    # Same schema as the local engines: left names unchanged, right-hand
    # collisions suffixed, separation in ``sep_arcsec``.
    names1, names2 = result_names(list1, list2)
    cols1, cols2 = (
        ", ".join(f"{table}.{_quote_id(c)} AS {_quote_id(names.get(c, c))}" for c in columns)
        for table, columns, names in (("a", list1, names1), ("b", list2, names2))
    )
    sep_col_q = _quote_id(SEP_COLUMN)
    query = (
        f"SELECT {cols1}, {cols2}, "
        f"DISTANCE(POINT('ICRS', a.{a_ra_q}, a.{a_dec_q}),"
        f" POINT('ICRS', b.{b_ra_q}, b.{b_dec_q}))*3600 AS {sep_col_q} "
        f"FROM {a_table_q} AS a JOIN {b_table_q} AS b "
        f"ON 1=CONTAINS(POINT('ICRS', a.{a_ra_q}, a.{a_dec_q}),"
        f" CIRCLE('ICRS', b.{b_ra_q}, b.{b_dec_q}, {radius_deg}))"
    )
    service = get_tap_service(src1.tap_url, auth_session=auth_session)
    table = execute_tap_query(service, query, maxrec=maxrec)
    logger.info("TAP self-join returned %d rows.", len(table))
    return astropy_table_to_polars(table)
