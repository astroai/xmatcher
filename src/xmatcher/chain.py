"""Sequential matching of several catalogues: the rows accumulated so far.

The rows start as catalogue 1; each later catalogue is matched against them in
turn. A row is matched on the position, and with the positional errors, of the
first catalogue that holds it: catalogue 1's wherever there is one and, in a
union, a later catalogue's for a source seen only from there on.
:class:`AccumulatedRows` keeps that position (at the target epoch), its errors
and the row's catalogues in internal columns.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from .matchers import MatchSpec, _positioned
from .positions import _pos_covariance, _pos_sigma_arcsec
from .results import SEP_COLUMN, pair_columns, result_names
from .sources import CatalogueSource

_PREFIX = "_xmatcher_row_"
_RA, _DEC = f"{_PREFIX}ra", f"{_PREFIX}dec"
_RA_ERR, _DEC_ERR, _CORR = f"{_PREFIX}ra_err", f"{_PREFIX}dec_err", f"{_PREFIX}corr"
_POSITION = (_RA, _DEC, _RA_ERR, _DEC_ERR, _CORR)
# The row's catalogues, e.g. "1+3".
_MEMBERS = f"{_PREFIX}members"
# Set on the right rows of an ID join, whose result has no separation.
_PRESENT = f"{_PREFIX}present"


def _positions(rows: pl.DataFrame, src: CatalogueSource, spec: MatchSpec) -> pl.DataFrame:
    """Where ``rows`` of ``src`` stand at the target epoch, and their errors in arcsec.

    One row per input row; null where it has no position or no error.
    """
    moved, index, moved_src = _positioned(rows, src, spec)
    errors: tuple[np.ndarray | None, ...] = (None, None, None)
    if not spec.uses_errors:
        pass
    elif spec.match_method == "error-ellipse":
        covariance = _pos_covariance(moved, moved_src)
        if covariance is not None:
            errors = (np.sqrt(covariance[0]), np.sqrt(covariance[1]), covariance[2])
    else:
        sigma = _pos_sigma_arcsec(moved, moved_src)
        if sigma is not None:
            errors = (sigma / math.sqrt(2.0), sigma / math.sqrt(2.0), np.zeros(sigma.size))
    assert moved_src.ra_column and moved_src.dec_column
    position = (
        moved[column].cast(pl.Float64).to_numpy()
        for column in (moved_src.ra_column, moved_src.dec_column)
    )
    columns = []
    for name, values in zip(_POSITION, (*position, *errors), strict=True):
        column = np.full(rows.height, np.nan)
        if values is not None:
            column[index] = values
        columns.append(pl.Series(name, column).fill_nan(None))
    return pl.DataFrame(columns)


class AccumulatedRows:
    """The rows of the catalogues matched so far."""

    def __init__(
        self, frame: pl.DataFrame, src: CatalogueSource, spec: MatchSpec, *, id_column: str | None
    ) -> None:
        """Start from catalogue 1. ``id_column`` is its key in an ID join, which reads no position."""
        self.spec = spec
        self.names = [src.name]
        self.id_column = id_column
        self.epoch = src.epoch if spec.target_epoch is None else float(spec.target_epoch)
        self.coordinates: list[tuple[str, str]] = []
        """Each later catalogue's coordinate columns in :attr:`frame`."""
        self.frame = frame.with_columns(pl.lit("1").alias(_MEMBERS))
        if id_column is None:
            self.frame = self.frame.hstack(_positions(frame, src, spec))

    @property
    def source(self) -> CatalogueSource:
        """The rows as the left side of the next match."""
        src = CatalogueSource(
            name="+".join(self.names),
            is_local=True,
            id_column=self.id_column,
            epoch=self.epoch,
            _frame=self.frame.lazy(),
        )
        if self.id_column is None:
            src.ra_column, src.dec_column = _RA, _DEC
            if self.frame.filter(pl.col(_RA).is_not_null())[_RA_ERR].null_count() == 0:
                src.ra_err_column, src.dec_err_column, src.corr_column = _RA_ERR, _DEC_ERR, _CORR
        return src

    def next(self, src: CatalogueSource) -> CatalogueSource:
        """Catalogue ``src`` as the right side of the next match."""
        if self.id_column is None:
            return src
        return src.with_frame(src.lazy().with_columns(pl.lit(True).alias(_PRESENT)))

    def join(
        self, result: pl.DataFrame, src: CatalogueSource, right_columns: list[str], *, last: bool
    ) -> None:
        """Take the ``result`` of matching the rows against ``src``, whose columns were ``right_columns``.

        The pair columns take the catalogue's number (``sep_arcsec_3``) unless
        it is the only match (``last`` of two catalogues).
        """
        k = len(self.names) + 1
        pair = () if self.id_column else pair_columns(self.spec)
        _, names = result_names(self.frame.columns, right_columns, pair, f"_{k}")
        self.names.append(src.name)
        found = pl.col(_PRESENT if self.id_column else SEP_COLUMN).is_not_null()
        if (_PRESENT if self.id_column else SEP_COLUMN) not in result.columns:
            found = pl.lit(False)  # an anti join keeps the rows without a counterpart
        members = pl.col(_MEMBERS)
        result = result.with_columns(
            pl.when(members.is_null())
            .then(pl.lit(str(k)))
            .when(found)
            .then(members + f"+{k}")
            .otherwise(members)
            .alias(_MEMBERS)
        )
        if self.id_column is None:
            assert src.ra_column and src.dec_column
            new = (result[_MEMBERS] == str(k)).to_numpy()
            if new.any():
                rows = result.filter(pl.Series(new)).select(
                    pl.col(names.get(column, column)).alias(column) for column in right_columns
                )
                places = _positions(rows, src, self.spec)
                index = np.flatnonzero(new)
                result = result.with_columns(
                    result[name].scatter(index, places[name]) for name in _POSITION
                )
            ra, dec = (names.get(column, column) for column in (src.ra_column, src.dec_column))
            if ra in result.columns and dec in result.columns:
                self.coordinates.append((ra, dec))
        result = result.drop(_PRESENT, strict=False)
        if not (k == 2 and last):
            numbered = {name: f"{name}_{k}" for name in pair if name in result.columns}
            taken = set(numbered.values()) & set(result.columns)
            moved, _ = result_names(result.columns, [], taken)
            result = result.rename({**moved, **numbered})
        self.frame = result

    def finished(self, *, members_column: str | None = None) -> pl.DataFrame:
        """The rows without the internal columns, with each row's catalogues on request."""
        result = self.frame.drop([c for c in self.frame.columns if c.startswith(_PREFIX)])
        if members_column is None:
            return result
        moved, _ = result_names(result.columns, [], (members_column,))
        return result.rename(moved).with_columns(self.frame[_MEMBERS].alias(members_column))
