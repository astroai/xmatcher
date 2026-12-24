"""CDS backends: VizieR download and the CDS XMatch service (local vs remote)."""

import logging
import math
from collections.abc import Callable
from typing import Any

import polars as pl

from . import capabilities
from .exceptions import ArchiveUnreachableError, CrossMatchError
from .inputs import read_archive_table
from .io_utils import astropy_table_to_polars
from .matchers import MatchSpec
from .remote_tap import other_archives
from .results import SEP_COLUMN, result_names
from .sources import CatalogueSource
from .tap import (
    CONNECT_TIMEOUT_S,
    DEFAULT_QUERY_TIMEOUT_S,
    READ_TIMEOUT_S,
    call_with_retry,
    deadline,
    unreachable_host,
)

logger = logging.getLogger(__name__)

# The uploaded columns and the separation the service adds, under names that no
# column of either catalogue has.
_XMATCH_KEY = "__xmatch_row_id__"
_XMATCH_RA, _XMATCH_DEC = "__xmatch_ra__", "__xmatch_dec__"
_XMATCH_SEP = "__xmatch_sep__"
#: astroquery hands its timeout to requests: seconds to connect, seconds to read.
_TIMEOUT = (CONNECT_TIMEOUT_S, READ_TIMEOUT_S)


def _ask_cds(request: Callable[[], Any], src: CatalogueSource, *, service: str) -> Any:
    """Send ``request`` to a CDS service, with retries; its failure is a CrossMatchError."""
    import requests

    try:
        with deadline(DEFAULT_QUERY_TIMEOUT_S):
            return call_with_retry(request, host=service)
    except requests.RequestException as exc:
        if host := unreachable_host(exc):
            raise ArchiveUnreachableError(host, other_archives(src)) from exc
        raise CrossMatchError(
            f"The {service} request for '{src.name}' failed: {exc}.{other_archives(src)}"
        ) from exc


def download_from_cds(
    src: CatalogueSource,
    *,
    ra: float | None = None,
    dec: float | None = None,
    radius_arcsec: float | None = None,
    columns: list[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    **_: Any,
) -> pl.DataFrame:
    """Download a VizieR catalogue (cone-limited if a region is given).

    Requests time out after :data:`xmatcher.tap.CONNECT_TIMEOUT_S` to connect
    and :data:`xmatcher.tap.READ_TIMEOUT_S` to read, and are retried under the
    :mod:`xmatcher.http_retry` policy.  VizieR answers a region without rows
    with no table at all: the result then has no rows, and the positions and
    the requested columns.

    ``progress_cb`` (when supplied) is invoked with short status strings
    before (``"querying VizieR"``) and after (``"received N tables"`` /
    ``"converting to polars"``) the synchronous astroquery call so the
    CLI spinner can confirm the connection is alive.
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    if not src.access_identifier:
        raise CrossMatchError(f"Missing access_identifier for CDS catalogue '{src.name}'.")
    if ra is None or dec is None or radius_arcsec is None:
        raise CrossMatchError(
            f"A spatial region (ra/dec/radius) is required to download '{src.name}' from CDS."
        )
    try:
        ra, dec, radius_arcsec = float(ra), float(dec), float(radius_arcsec)
    except (TypeError, ValueError) as exc:
        raise CrossMatchError("CDS cone search coordinates and radius must be numeric.") from exc
    if (
        not math.isfinite(ra)
        or not math.isfinite(dec)
        or not math.isfinite(radius_arcsec)
        or not -90.0 <= dec <= 90.0
        or not 0.0 <= radius_arcsec <= 648_000.0
    ):
        raise CrossMatchError(
            "CDS cone search requires finite RA, Dec in [-90, 90], "
            "and radius_arcsec in [0, 648000]."
        )

    try:
        from astroquery.vizier import Vizier
    except ImportError as exc:
        raise CrossMatchError(
            "CDS/VizieR access requires the optional 'astroquery' package. "
            "Install it with `pip install 'xmatcher[cds]'` or `pip install astroquery`."
        ) from exc

    names = list(columns or src.default_columns or [])
    vizier = Vizier(
        columns=names or ["*"],
        row_limit=-1,
        timeout=_TIMEOUT,
    )
    center = SkyCoord(ra=ra % 360.0 * u.deg, dec=dec * u.deg, frame="icrs")
    if progress_cb is not None:
        progress_cb("querying VizieR")
    tables = _ask_cds(
        lambda: vizier.query_region(
            center, radius=radius_arcsec * u.arcsec, catalog=src.access_identifier
        ),
        src,
        service="VizieR",
    )
    if not tables:
        logger.warning(
            "VizieR has no rows of '%s' within %.4g arcsec of %.6f %+.6f (or no such table).",
            src.access_identifier,
            radius_arcsec,
            ra % 360.0,
            dec,
        )
        schema: dict[str, pl.DataType] = dict.fromkeys(names, pl.Null())
        schema |= {name: pl.Float64() for name in (src.ra_column, src.dec_column) if name}
        return pl.DataFrame(schema=schema)
    if progress_cb is not None:
        progress_cb(f"received {len(tables)} table(s); converting to polars")
    return read_archive_table(src, tables[0])


def cds_xmatch_local_remote(
    local_src: CatalogueSource,
    remote_src: CatalogueSource,
    local_lf: pl.LazyFrame,
    spec: MatchSpec,
    *,
    local_first: bool = True,
) -> pl.DataFrame:
    """Crossmatch a local catalogue against a VizieR table via the CDS XMatch service.

    A surrogate row id is attached before the upload so the service results can be
    reliably joined back to the original local rows (no fragile float-equality
    merge on RA/Dec).

    The result has the local engines' schema: the first catalogue's columns,
    then the second's (``_2`` on name collisions), then ``sep_arcsec``.
    ``local_first=False`` means the remote catalogue was the first operand.
    An empty match keeps that schema (remote columns are known only when the
    service returns a table).
    """
    if not remote_src.access_identifier:
        raise CrossMatchError(f"Missing access_identifier for CDS catalogue '{remote_src.name}'.")
    capabilities.require("cds-server", capabilities.spec_features(spec))

    import astropy.units as u

    try:
        from astroquery.xmatch import XMatch
    except ImportError as exc:
        raise CrossMatchError(
            "CDS XMatch access requires the optional 'astroquery' package. "
            "Install it with `pip install 'xmatcher[cds]'` or `pip install astroquery`."
        ) from exc

    from .io_utils import polars_to_astropy

    local = local_lf.collect()
    key_col = _XMATCH_KEY
    while key_col in local.columns:
        key_col += "_"
    local = local.with_row_index(key_col)
    ra_col, dec_col = local_src.ra_column, local_src.dec_column
    if ra_col not in local.columns or dec_col not in local.columns:
        raise CrossMatchError(f"RA/Dec columns '{ra_col}'/'{dec_col}' not in local catalogue.")

    upload = polars_to_astropy(
        local.select(key_col, pl.col(ra_col).alias(_XMATCH_RA), pl.col(dec_col).alias(_XMATCH_DEC))
    )

    service = XMatch()
    service.TIMEOUT = _TIMEOUT
    result_table = _ask_cds(
        lambda: service.query(
            cat1=upload,
            cat2=f"vizier:{remote_src.access_identifier}",
            max_distance=spec.radius_arcsec * u.arcsec,
            colRA1=_XMATCH_RA,
            colDec1=_XMATCH_DEC,
        ),
        remote_src,
        service="CDS X-Match",
    )
    if result_table is None:
        matched = pl.DataFrame(schema={key_col: local[key_col].dtype, "angDist": pl.Float64})
    else:
        matched = astropy_table_to_polars(result_table)
    if missing := [name for name in (key_col, "angDist") if name not in matched.columns]:
        raise CrossMatchError(f"The CDS XMatch result lacks its {missing} column(s).")

    # Join remote match columns back onto the full local rows via the surrogate id.
    # CDS reports the separation as angDist.
    matched = matched.with_columns(pl.col(key_col).cast(local[key_col].dtype))
    remote_only = matched.rename({"angDist": _XMATCH_SEP}).drop(
        _XMATCH_RA, _XMATCH_DEC, strict=False
    )
    left, right = (local, remote_only) if local_first else (remote_only, local)
    # Same schema as the local engines.
    own = {key_col, _XMATCH_SEP}
    left_names, right_names = result_names(
        [c for c in left.columns if c not in own],
        [c for c in right.columns if c not in own],
    )
    joined = left.rename(left_names).join(
        right.rename(right_names), on=key_col, how="inner", maintain_order="left"
    )
    return joined.select(pl.exclude(key_col, _XMATCH_SEP), pl.col(_XMATCH_SEP).alias(SEP_COLUMN))
