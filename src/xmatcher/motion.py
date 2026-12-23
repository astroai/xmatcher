"""Supply proper motions a catalogue is missing from a companion table.

Some rows of an astrometric catalogue carry no proper motion even though the
release measured one elsewhere.  In Gaia DR4, for example, every source with
an ``nss_acceleration_astro`` solution, and some with a two-body orbit, has
no ``pmra``/``pmdec`` in ``gaia_source``: the motion lives in the
non-single-star tables (and in ``all_source``).  Matched at another epoch,
such rows stay where the catalogue put them, which for a nearby binary can be
far from where it was observed.  :func:`fill_missing_motion` copies the
companion's motion into those rows, before matching.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import polars as pl

from .exceptions import CrossMatchError

logger = logging.getLogger(__name__)

_SUFFIX = "__xmatcher_companion"


def fill_missing_motion(
    frame: pl.DataFrame | pl.LazyFrame,
    companion: pl.DataFrame | pl.LazyFrame,
    *,
    key: str = "source_id",
    columns: Sequence[str] = ("pmra", "pmdec", "parallax"),
    flag: str | None = "motion_filled",
) -> pl.DataFrame | pl.LazyFrame:
    """Copy proper motions from *companion* into the rows of *frame* that lack them.

    A row is filled when its first two ``columns`` (the proper motions, in
    the catalogue's convention) are null or not finite and the *companion*
    row with the same ``key`` has finite values for both.  All of ``columns``
    are then taken from the companion, so one astrometric solution supplies
    the motion and the parallax; every other row and column is unchanged, and
    the column types of *frame* are kept.  The companion must use the same
    column names, key type (any integers) and reference epoch as *frame*, and
    at most one row per key.

    ``flag`` names a boolean column added to mark the filled rows (``None``
    adds none).  Returns the same kind of frame it was given.

    Example (Gaia DR4, where acceleration solutions have no motion in
    ``gaia_source``)::

        from xmatcher import fill_missing_motion

        gaia = fill_missing_motion(gaia_source, nss_acceleration_astro)
        gaia = fill_missing_motion(gaia, nss_two_body_orbit, flag="motion_filled_orbit")
    """
    columns = list(columns)
    if len(columns) < 2 or len(set(columns)) != len(columns):
        raise ValueError("columns must name the two proper-motion columns first, without repeats")
    if key in columns:
        raise ValueError(f"key {key!r} cannot also be a filled column")
    lazy = isinstance(frame, pl.LazyFrame)
    lf = frame if lazy else frame.lazy()
    other = companion.lazy() if isinstance(companion, pl.DataFrame) else companion
    schema = lf.collect_schema()
    other_schema = other.collect_schema()
    for label, names in (("frame", schema.names()), ("companion", other_schema.names())):
        absent = [name for name in (key, *columns) if name not in names]
        if absent:
            raise CrossMatchError(f"fill_missing_motion: the {label} has no column(s) {absent}")
    if flag is not None and flag in schema.names():
        raise CrossMatchError(f"fill_missing_motion: the frame already has a '{flag}' column")
    # Read as the other's type, unlike keys can collide: a float holds no integer ID above 2**53.
    if schema[key] != other_schema[key] and not (
        schema[key].is_integer() and other_schema[key].is_integer()
    ):
        raise CrossMatchError(
            f"fill_missing_motion: the keys cannot be compared: '{key}' is {schema[key]} in the "
            f"frame and {other_schema[key]} in the companion. Convert one of them."
        )
    # A column of nulls alone has no type of its own to keep.
    types = {
        name: other_schema[name] if schema[name] == pl.Null else schema[name] for name in columns
    }
    duplicated = (
        other.filter(pl.col(key).is_not_null())
        .group_by(key)
        .len()
        .filter(pl.col("len") > 1)
        .select(pl.len())
        .collect()
        .item()
    )
    if duplicated:
        raise CrossMatchError(
            f"fill_missing_motion: the companion has {duplicated} {key} values on several rows"
        )

    def finite(name: str) -> pl.Expr:
        value = pl.col(name).cast(pl.Float64)
        return value.is_not_null() & value.is_finite()

    pm_ra, pm_dec = columns[:2]
    lacking = ~(finite(pm_ra) & finite(pm_dec))
    offered = finite(pm_ra + _SUFFIX) & finite(pm_dec + _SUFFIX)
    take = (lacking & offered).fill_null(False)
    other = other.select(
        # An integer beyond the frame's type becomes null: it is none of the frame's.
        pl.col(key).cast(schema[key], strict=False),
        *(pl.col(name).cast(types[name]).alias(name + _SUFFIX) for name in columns),
    )
    out = lf.join(other, on=key, how="left", maintain_order="left").with_columns(
        *(
            pl.when(take).then(pl.col(name + _SUFFIX)).otherwise(pl.col(name)).alias(name)
            for name in columns
        ),
        *((take.alias(flag),) if flag is not None else ()),
    )
    out = out.drop([name + _SUFFIX for name in columns])
    if lazy:
        return out
    result = out.collect()
    if flag is not None:
        logger.info(
            "fill_missing_motion: filled %d of %d rows from the companion.",
            int(result[flag].sum()),
            result.height,
        )
    return result
