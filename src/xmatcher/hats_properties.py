"""The ``hats.properties`` of every HATS tree xmatcher writes, and their coordinate epoch.

Every writer (``convert``, the mirror, ``ray-union``, ``ray-anchor``,
``project-hats``) builds its properties with :func:`hats_properties` and
writes them with :func:`xmatcher.ray_union._write_hats_tree`, which adds the
row count, depth, ``hats_npix_suffix`` and ``hats_version=v1.0`` and checks
that every column the properties name is in the tree.

The coordinate epoch is written as ``hats_coordinate_epoch`` (a Julian
year, ``J2016.0``). :func:`properties_epoch` also reads the older
``hats_epoch`` key.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

from .healpix import ORDER29

__all__ = [
    "COLUMN_KEYS",
    "EPOCH_KEYS",
    "format_epoch",
    "hats_properties",
    "named_columns",
    "properties_epoch",
]

#: Keys of a coordinate epoch: xmatcher writes the first; older trees use the second.
EPOCH_KEYS = ("hats_coordinate_epoch", "hats_epoch")

#: Keys that name one column, and keys that name a space-separated list of columns.
COLUMN_KEYS = ("hats_col_ra", "hats_col_dec", "hats_col_healpix")
_LIST_COLUMN_KEYS = ("hats_cols_survey_id", "hats_cols_default")

#: Keys the builder or the tree writer set, and statistics or provenance of a
#: source tree that are false for a new one: an inherited mapping never
#: supplies them.
_NOT_INHERITED = frozenset(
    {
        "obs_collection",
        "dataproduct_type",
        "hats_ordering",
        "hats_col_healpix_order",
        "hats_nrows",
        "hats_npix_suffix",
        "hats_max_depth",
        "hats_version",
        "hats_order",
        "hats_nested",
        "hats_max_rows",
        "hats_estsize",
        "moc_sky_fraction",
        "hats_skymap_order",
        "hats_skymap_alt_orders",
        "hats_creation_date",
        "hats_release_date",
        "hats_builder",
        "hats_cols_sort",
        *EPOCH_KEYS,
        *COLUMN_KEYS,
        *_LIST_COLUMN_KEYS,
    }
)

_EPOCH_RE = re.compile(r"J?\s*([+-]?\d+(?:\.\d*)?)", re.IGNORECASE)


def format_epoch(epoch: float) -> str:
    """A Julian-year epoch as HATS properties record it: ``J2016.0``, ``J2015.5``."""
    value = float(epoch)
    if not math.isfinite(value):
        raise ValueError(f"coordinate epoch must be finite, got {epoch!r}")
    return f"J{value!r}"


def properties_epoch(props: Mapping[str, str]) -> float | None:
    """The Julian-year coordinate epoch a HATS properties mapping declares.

    Reads ``hats_coordinate_epoch``, else the older ``hats_epoch``, written
    as ``J2016.0`` or ``2016.0``. Returns ``None`` when neither is set; a
    value that is not a Julian year (``B1950``, ``unknown``) raises
    ``ValueError``.
    """
    for key in EPOCH_KEYS:
        raw = (props.get(key) or "").strip()
        if not raw:
            continue
        found = _EPOCH_RE.fullmatch(raw)
        if found is None:
            raise ValueError(f"{key}={raw!r} is not a Julian-year epoch")
        return float(found.group(1))
    return None


def hats_properties(
    *,
    name: str,
    ra_column: str | None,
    dec_column: str | None,
    epoch: float | None,
    healpix_column: str | None = None,
    healpix_order: int = ORDER29,
    survey_id: Sequence[str] = (),
    default_columns: Sequence[str] = (),
    inherited: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The properties of a new HATS object catalogue.

    ``name`` is the catalogue name (``obs_collection``). ``epoch`` is the
    Julian year of the positions written (``None`` when they have no single
    epoch: no epoch key is written). ``healpix_column`` names a HEALPix
    index column of order ``healpix_order``. ``inherited`` (a source tree's properties) contributes
    only descriptive keys: its columns, epoch, counts and other statistics
    belong to the source tree and are dropped.
    """
    out = {k: v for k, v in (inherited or {}).items() if k not in _NOT_INHERITED}
    out["obs_collection"] = name
    out["dataproduct_type"] = "object"
    out["hats_ordering"] = "NESTED"
    if ra_column:
        out["hats_col_ra"] = ra_column
    if dec_column:
        out["hats_col_dec"] = dec_column
    if healpix_column:
        out["hats_col_healpix"] = healpix_column
        out["hats_col_healpix_order"] = str(healpix_order)
    if epoch is not None:
        out["hats_coordinate_epoch"] = format_epoch(epoch)
    if survey_id:
        out["hats_cols_survey_id"] = " ".join(survey_id)
    if default_columns:
        out["hats_cols_default"] = " ".join(default_columns)
    return out


def named_columns(props: Mapping[str, str]) -> list[str]:
    """Every column a properties mapping names (coordinates, index, ids, defaults)."""
    names = [props[k] for k in COLUMN_KEYS if props.get(k)]
    for key in _LIST_COLUMN_KEYS:
        names.extend((props.get(key) or "").split())
    return list(dict.fromkeys(names))
