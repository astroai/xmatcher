"""In-memory tables as catalogues: what a match accepts besides files and names.

:func:`read_table` turns a pandas, astropy, PyArrow or NumPy table, a mapping
of columns or a ``SkyCoord`` into a polars frame, with the units its columns
declare; :func:`read_archive_table` does so for a downloaded table.  :func:`use_units` and :func:`check_units` hold those units against
what a match reads: degrees, mas/yr, mas, and the units of the positional
errors, which an astropy table states and the option ``pos_err_units`` need not
repeat.
"""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from .exceptions import InputError, OptionError
from .io_utils import astropy_table_to_polars

if TYPE_CHECKING:
    from .sources import CatalogueSource

logger = logging.getLogger(__name__)

#: What a match takes as a catalogue, for error messages.
ACCEPTED = (
    "a catalogue name, a file or HATS path, or a table: a polars or pandas DataFrame, an "
    "astropy Table or SkyCoord, a PyArrow table, a NumPy structured array, a dict of columns, "
    "or a CatalogueSource"
)


def column_names(value: Any, name: str = "columns") -> list[str] | None:
    """The columns an option names: a comma-separated string or names; ``None`` for none."""
    if value is None:
        return None
    if isinstance(value, str):
        items = [c.strip() for c in value.split(",") if c.strip()]
    elif isinstance(value, Iterable):
        items = list(value)
    else:
        raise OptionError(f"{name} must be a comma-separated string or a list of column names")
    if not all(isinstance(item, str) and item for item in items):
        raise OptionError(f"{name} must name columns with nonempty strings")
    return items or None


def number(value: Any, name: str, unit: str | None = None) -> float:
    """``value`` as a finite float; an astropy ``Quantity`` or angle is converted to ``unit``."""
    try:
        converted = float(value.to_value(unit) if unit and hasattr(value, "to_value") else value)
    except (TypeError, ValueError) as exc:  # astropy's UnitsError is a ValueError
        in_unit = f" (in {unit})" if unit else ""
        raise OptionError(f"{name} must be a number{in_unit}, not {value!r}") from exc
    if not math.isfinite(converted):
        raise OptionError(f"{name} must be finite, not {value!r}")
    return converted


def _astropy(module: str, *names: str) -> tuple[type, ...]:
    """Classes of an astropy module, or none if nothing has imported it.

    A value can be an instance of them only once the module is loaded.
    """
    loaded = sys.modules.get(f"astropy.{module}")
    return tuple(getattr(loaded, name) for name in names) if loaded else ()


def _is_pandas(value: object) -> bool:
    return any(
        cls.__name__ == "DataFrame" and cls.__module__.partition(".")[0] == "pandas"
        for cls in type(value).__mro__
    )


def read_table(value: object) -> tuple[pl.LazyFrame, dict[str, str]] | None:
    """``value`` as a lazy polars frame and its columns' units; ``None`` if it is no table.

    A pandas index is kept as a column when it has a name.  A ``SkyCoord``
    gives ICRS ``ra`` and ``dec`` in degrees, and a ``SkyCoord`` column ``c``
    of an astropy table gives ``c.ra`` and ``c.dec``.
    """
    if isinstance(value, pl.LazyFrame):
        return value, {}
    if isinstance(value, pl.DataFrame):
        return value.lazy(), {}
    if _is_pandas(value):
        frame: Any = value
        named = any(name is not None for name in frame.index.names)
        return pl.from_pandas(frame, include_index=named).lazy(), {}
    if isinstance(value, _astropy("coordinates", "SkyCoord")):
        return _sky_columns(value, "").lazy(), {}
    if isinstance(value, _astropy("table", "Table")):
        return _read_astropy(value)
    if isinstance(value, np.ndarray) and value.dtype.names:
        return _read_astropy(_table(value))
    if isinstance(value, Mapping):
        special = (np.ma.MaskedArray, *_astropy("units", "Quantity"))
        special += _astropy("coordinates", "SkyCoord")
        if any(isinstance(column, special) for column in value.values()):
            return _read_astropy(_table(dict(value)))
        return pl.DataFrame(dict(value)).lazy(), {}
    if hasattr(value, "__arrow_c_stream__"):
        return pl.DataFrame(value).lazy(), {}
    return None


def _table(value: Any) -> Any:
    from astropy.table import QTable  # noqa: PLC0415 - slow to import

    return QTable(value)


def _sky_columns(coordinates: Any, prefix: str) -> pl.DataFrame:
    """ICRS positions in degrees, one row per coordinate."""
    icrs = coordinates.icrs
    return pl.DataFrame(
        {
            f"{prefix}ra": np.atleast_1d(icrs.ra.deg).ravel(),
            f"{prefix}dec": np.atleast_1d(icrs.dec.deg).ravel(),
        }
    )


def _read_astropy(table: Any) -> tuple[pl.LazyFrame, dict[str, str]]:
    from astropy.coordinates import SkyCoord  # noqa: PLC0415
    from astropy.time import Time  # noqa: PLC0415

    columns: list[pl.DataFrame] = []
    units: dict[str, str] = {}
    for name in table.colnames:
        column = table[name]
        if isinstance(column, SkyCoord):
            columns.append(_sky_columns(column, f"{name}."))
        elif isinstance(column, Time):
            columns.append(pl.DataFrame({name: column.utc.datetime64}))
        elif not hasattr(column, "dtype"):
            logger.warning(
                "Column %r of the table is a %s and is left out.", name, type(column).__name__
            )
        else:
            columns.append(astropy_table_to_polars(table[[name]]))
            if getattr(column, "unit", None) is not None:
                units[name] = str(column.unit)
    frame = pl.concat(columns, how="horizontal") if columns else pl.DataFrame()
    return frame.lazy(), units


def _unit(text: str | None) -> Any:
    """The astropy unit ``text`` names; ``None`` when it names none."""
    if not text:
        return None
    from astropy import units  # noqa: PLC0415 - slow to import

    try:
        return units.Unit(text)
    except ValueError:
        return None


def _declared_unit(src: CatalogueSource, name: str, read_in: str) -> Any:
    """The unit column ``name`` declares; one that astropy cannot read is reported."""
    text = src.column_units.get(name)
    unit = _unit(text)
    if text and unit is None:
        logger.warning(
            "Column %r of '%s' declares the unit %r, which is not a known one: it is read in %s.",
            name,
            src.name,
            text,
            read_in,
        )
    return unit


def use_units(src: CatalogueSource, given: Collection[str]) -> None:
    """Read the positional errors of ``src`` in the unit its columns declare.

    ``given`` names the options the caller set: their ``pos_err_units`` wins,
    with a warning when the columns say otherwise.
    """
    from .sources import _POSITION_ERROR_UNIT_TO_ARCSEC  # noqa: PLC0415 - it imports this module

    names = [name for name in (src.ra_err_column, src.dec_err_column) if name]
    declared = {
        name: unit for name in names if (unit := _declared_unit(src, name, src.pos_err_units))
    }
    if not declared:
        return
    known = {_unit(name): name for name in _POSITION_ERROR_UNIT_TO_ARCSEC}
    found = {known.get(unit, str(unit)) for unit in declared.values()}
    if "pos_err_units" in given:
        if found != {src.pos_err_units}:
            logger.warning(
                "The positional errors of '%s' (%s) are declared in %s; they are read in %s, "
                "as pos_err_units says.",
                src.name,
                ", ".join(declared),
                " and ".join(sorted(found)),
                src.pos_err_units,
            )
        return
    unit = found.pop()
    if found or unit not in _POSITION_ERROR_UNIT_TO_ARCSEC:
        raise InputError(
            f"The positional errors of '{src.name}' are declared in "
            f"{' and '.join(sorted({*found, unit}))}; convert them to one of "
            f"{', '.join(_POSITION_ERROR_UNIT_TO_ARCSEC)}, or set pos_err_units.",
            source=src.name,
        )
    src.pos_err_units = unit


def check_units(src: CatalogueSource) -> None:
    """Raise when a coordinate, motion or parallax column declares a unit a match does not read."""
    for unit_read, columns in (
        ("deg", (src.ra_column, src.dec_column)),
        ("mas / yr", (src.pm_ra_column, src.pm_dec_column)),
        ("mas", (src.parallax_column,)),
        ("km / s", (src.radial_velocity_column,)),
    ):
        for name in columns:
            declared = _declared_unit(src, name, unit_read) if name else None
            if declared is not None and declared != _unit(unit_read):
                raise InputError(
                    f"Column {name!r} of '{src.name}' is in {declared}; xmatcher reads it in "
                    f"{unit_read}. Convert it first.",
                    source=src.name,
                )


def read_archive_table(src: CatalogueSource, table: Any) -> pl.DataFrame:
    """The rows an archive sent for ``src``, once their declared units are those ``src`` states."""
    units = {
        name: str(unit)
        for name in table.colnames
        if (unit := getattr(table[name], "unit", None)) is not None
    }
    received = replace(src, column_units=units)
    check_units(received)
    use_units(received, {"pos_err_units"})
    return astropy_table_to_polars(table)
