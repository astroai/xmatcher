"""The rows and columns of a match result, the same for every engine.

A result holds catalogue 1's columns, then catalogue 2's, then the pair columns
of the match: ``sep_arcsec``, the matcher's score, ``p_match`` and the
diagnostics (:func:`pair_columns`). Input values are never changed, and names
stay unique (:func:`result_names`):

* a pair column always has its own name, so a catalogue-1 column of that name
  (an earlier result matched again) takes the suffix ``_1``;
* a catalogue-2 column whose name is taken takes the right suffix (``_2``).

A row without a counterpart has null pair columns.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .alignment import drop_epoch_columns
from .exceptions import OptionError

if TYPE_CHECKING:
    from .matchers import MatchSpec

logger = logging.getLogger(__name__)

SEP_COLUMN = "sep_arcsec"
PMATCH_COLUMN = "p_match"
# Natural log of the likelihood ratio (match_method="likelihood-ratio" and N-way association).
LOG_LR_COLUMN = "log_lr"
LEFT_SUFFIX = "_1"
RIGHT_SUFFIX = "_2"

# Columns the package adds for its own use, and drops from the result, begin with one of these.
INTERNAL_PREFIXES = ("_xmatcher_", "__xm")

# The score columns of each scoring matcher; the first one ranks its pairs.
SCORE_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "likelihood-ratio": ("reliability", LOG_LR_COLUMN),
    "ml": ("ml_score",),
    "xgb": ("xgb_score",),
    "auf": ("auf_prob",),
    "macauff": ("macauff_prob",),
}
DIAGNOSTIC_COLUMNS = ("n_within", "second_sep_arcsec", "shared_right_count", "chance_match_prob")


def pair_columns(spec: MatchSpec) -> tuple[str, ...]:
    """The pair columns a match with ``spec`` adds, in their output order."""
    return (
        SEP_COLUMN,
        *((PMATCH_COLUMN,) if spec.probabilistic or spec.prior_columns else ()),
        *SCORE_COLUMNS.get(spec.match_method, ()),
        *(DIAGNOSTIC_COLUMNS if spec.diagnostics else ()),
    )


def _free_name(name: str, suffix: str, taken: set[str]) -> str:
    while name in taken:
        name += suffix
    return name


def result_names(
    left_columns: Iterable[str],
    right_columns: Iterable[str],
    pair: Iterable[str] = (SEP_COLUMN,),
    right_suffix: str = RIGHT_SUFFIX,
) -> tuple[dict[str, str], dict[str, str]]:
    """The left and right columns to rename in a result, as ``{column: name}``.

    Names are unique whatever the inputs hold: matching an earlier result,
    which already carries ``ra_2``, gives ``ra_2_2``.
    """
    left, right = list(left_columns), set(right_columns)
    reserved = set(pair)
    taken = set(left) | reserved
    left_names = {}
    for column in left:
        if column in reserved:
            left_names[column] = _free_name(column, LEFT_SUFFIX, taken | right)
            taken.add(left_names[column])
    right_names = {}
    if not taken.isdisjoint(right):
        for column in sorted(right):
            name = _free_name(column, right_suffix, taken)
            if name != column:
                right_names[column] = name
            taken.add(name)
    return left_names, right_names


def filter_error(post_match_filter: str, columns: Iterable[str], exc: Exception) -> OptionError:
    """The error for a ``post_match_filter`` that Polars refuses on a result with ``columns``."""
    # Polars lists every column too, those that hold row numbers included.
    reason = str(exc).splitlines()[0].split("; valid columns:")[0]
    names = ", ".join(name for name in columns if not name.startswith(INTERNAL_PREFIXES))
    return OptionError(
        f"post_match_filter {post_match_filter!r} cannot be applied: {reason}. "
        f"The columns are: {names}"
    )


def filter_pairs(pairs: pl.DataFrame, post_match_filter: str) -> np.ndarray:
    """Row numbers of ``pairs`` that satisfy ``post_match_filter``, a SQL ``WHERE`` condition.

    ``pairs`` has the result's columns, the pair columns included.
    """
    row = _free_name("_row", "_", set(pairs.columns))
    try:
        kept = (
            pl.SQLContext(pairs=pairs.with_row_index(row))
            .execute(f"SELECT {row} FROM pairs WHERE {post_match_filter}")
            .collect()[row]
            .to_numpy()
        )
    except (pl.exceptions.PolarsError, TypeError, ValueError) as exc:
        raise filter_error(post_match_filter, pairs.columns, exc) from exc
    logger.info("post_match_filter kept %d of %d matched pairs.", kept.size, pairs.height)
    return np.sort(kept)


def _rows(frame: pl.DataFrame, index: np.ndarray) -> pl.DataFrame:
    if len(index) == 0:
        return frame.clear()
    return frame.gather(np.asarray(index, dtype=np.int64))


def _others(frame: pl.DataFrame, index: np.ndarray) -> pl.DataFrame:
    """The rows of ``frame`` not in ``index``, in their order."""
    mask = np.ones(frame.height, dtype=bool)
    mask[np.asarray(index, dtype=np.int64)] = False
    return frame.filter(pl.Series(mask))


def build_result(
    left: pl.DataFrame,
    right: pl.DataFrame,
    left_index: np.ndarray,
    right_index: np.ndarray,
    pair: Mapping[str, np.ndarray],
    spec: MatchSpec,
    right_suffix: str = RIGHT_SUFFIX,
) -> pl.DataFrame:
    """The result of the pairs ``(left_index, right_index)``: filtered, then joined.

    ``pair`` holds the pair columns. ``spec.post_match_filter`` keeps the pairs that
    satisfy it, and ``spec.keep_rows`` decides which rows without a pair are
    added. ``unmatched-1`` and ``unmatched-2`` return one catalogue's rows, unrenamed.
    """
    left, right = drop_epoch_columns(left), drop_epoch_columns(right)
    join = spec.keep_rows
    left_names, right_names = result_names(left.columns, right.columns, pair, right_suffix)

    def matched() -> pl.DataFrame:
        columns = []
        for name, values in pair.items():
            column = pl.Series(name, np.asarray(values))
            columns.append(column.fill_nan(None) if column.dtype.is_float() else column)
        return (
            _rows(left, left_index)
            .rename(left_names)
            .hstack(_rows(right, right_index).rename(right_names))
            .hstack(columns)
        )

    one_sided = join in ("unmatched-1", "unmatched-2")
    pairs = None if one_sided and not spec.post_match_filter else matched()
    if spec.post_match_filter and pairs is not None:
        kept = filter_pairs(pairs, spec.post_match_filter)
        pairs = pairs[kept]
        left_index, right_index = left_index[kept], right_index[kept]
    if join == "unmatched-1":
        return _others(left, left_index)
    if join == "unmatched-2":
        return _others(right, right_index)
    assert pairs is not None
    parts = [pairs]
    if join in ("all-from-1", "all-sources"):
        parts.append(_others(left, left_index).rename(left_names))
    if join in ("all-from-2", "all-sources"):
        parts.append(_others(right, right_index).rename(right_names))
    return parts[0] if len(parts) == 1 else pl.concat(parts, how="diagonal_relaxed")
