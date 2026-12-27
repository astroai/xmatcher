"""Summary and checks of a pairwise match result (``xmatcher qa-match``).

:func:`summarize_match` reads any result with a ``sep_arcsec`` column (a
file or a frame) and reports its separations and, when the match ran with
``diagnostics=True``, how ambiguous its pairs are. Each check has a status
(``PASS``, ``WARN`` or ``FAIL``); the summary's ``status`` is the worst.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from .exceptions import InputError
from .healpix import HEALPIX29

#: Per-pair columns that ``diagnostics=True`` adds.
DIAGNOSTIC_COLUMNS = ("n_within", "second_sep_arcsec", "shared_right_count", "chance_match_prob")

#: Above this fraction of pairs with several candidates, position alone is
#: a weak identifier (warning).
CROWDED_WARN_FRACTION = 0.1
#: Pairs whose chance-match probability exceeds this count as likely chance.
CHANCE_THRESHOLD = 0.05

#: The columns a union or a HATS output adds to every row, whichever catalogue it comes from.
_ROW_COLUMNS = ("_src_cats", "_union_ra", "_union_dec", HEALPIX29)

_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


def _frame(result: str | Path | pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    if isinstance(result, pl.DataFrame):
        return result.lazy()
    if isinstance(result, pl.LazyFrame):
        return result
    from .io_utils import is_hats_dir, resolve_local_hats_root, scan_frame

    path = Path(result).expanduser()
    if path.is_file():
        return scan_frame(path)
    if path.is_dir() and is_hats_dir(root := resolve_local_hats_root(path)):
        from .hats_export import scan_hats

        return scan_hats(root)
    raise InputError(f"Match result '{result}' is not a file or a HATS directory.")


def _matched_fraction(lf: pl.LazyFrame, paired: pl.Expr) -> float | None:
    """The fraction of sources that have a counterpart; ``None`` when every row is a pair.

    The sources are those of the catalogue whose unmatched rows the join kept
    (the first one, for a full outer join, whose columns come first). A row
    without a counterpart has values of one catalogue only, which tells its
    columns; a source with several counterparts counts once.
    """
    added = {"sep_arcsec", *DIAGNOSTIC_COLUMNS, *_ROW_COLUMNS}
    names = [c for c in lf.collect_schema().names() if c not in added]
    alone = lf.filter(~paired)
    columns: list[str] = []
    kept = alone
    while names:
        counts = kept.select(pl.col(names).count()).collect().row(0, named=True)
        filled = [c for c in names if counts[c]]
        if not filled or filled == columns:
            break
        columns = filled if columns else filled[:1]
        kept = alone.filter(pl.any_horizontal(pl.col(columns).is_not_null()))
    if not columns:
        return None
    unmatched = kept.select(pl.len()).collect().item()
    matched = lf.filter(paired).select(columns).unique().select(pl.len()).collect().item()
    return matched / (matched + unmatched)


def summarize_match(
    result: str | Path | pl.DataFrame | pl.LazyFrame, *, radius_arcsec: float | None = None
) -> dict[str, Any]:
    """Statistics and checks of a pairwise match result.

    ``result`` is a frame, a file or a HATS directory. ``rows`` counts every
    row and ``pairs`` those with a separation. When the join kept unmatched
    sources, ``matched_fraction`` is the fraction of that catalogue's sources
    that have a counterpart, each counted once; a result of pairs only cannot
    tell and has no such entry. ``radius_arcsec``, when given, is checked
    against every separation.
    With diagnostics columns, ``crowded_fraction`` is the fraction of pairs
    whose primary had several candidates, ``shared_counterpart_fraction``
    those whose secondary had several primaries, and
    ``likely_chance_fraction`` those with ``chance_match_prob`` above
    :data:`CHANCE_THRESHOLD`. A result that cannot be read is an :class:`InputError`.
    """
    try:
        return _summary(_frame(result), radius_arcsec)
    except pl.exceptions.PolarsError as exc:
        reason = str(exc).splitlines()[0]
        raise InputError(f"The match result cannot be read: {reason}") from exc


def _summary(lf: pl.LazyFrame, radius_arcsec: float | None) -> dict[str, Any]:
    schema = lf.collect_schema()
    columns = set(schema.names())
    if "sep_arcsec" not in columns:
        raise InputError(
            "The result has no sep_arcsec column: qa-match checks the matches of two catalogues."
        )
    if not (schema["sep_arcsec"].is_numeric() or schema["sep_arcsec"] == pl.Null):
        raise InputError(f"The column sep_arcsec holds no numbers: it is {schema['sep_arcsec']}.")
    sep = pl.col("sep_arcsec").cast(pl.Float64)
    paired = sep.is_not_null()
    aggregates = [
        pl.len().alias("rows"),
        paired.sum().alias("pairs"),
        sep.median().alias("median_sep_arcsec"),
        sep.quantile(0.95, "linear").alias("p95_sep_arcsec"),
        sep.max().alias("max_sep_arcsec"),
        (paired & (~sep.is_finite() | (sep < 0))).sum().alias("invalid_separations"),
    ]
    diagnostics = set(DIAGNOSTIC_COLUMNS) <= columns
    if diagnostics:
        n_within = pl.col("n_within").filter(paired)
        shared = pl.col("shared_right_count").filter(paired)
        chance = pl.col("chance_match_prob").cast(pl.Float64).filter(paired)
        aggregates += [
            (n_within > 1).mean().alias("crowded_fraction"),
            (shared > 1).mean().alias("shared_counterpart_fraction"),
            (chance > CHANCE_THRESHOLD).mean().alias("likely_chance_fraction"),
            chance.median().alias("median_chance_match_prob"),
            ((n_within < 1) | (shared < 1) | n_within.is_null() | shared.is_null())
            .sum()
            .alias("invalid_counts"),
            ((chance < 0) | (chance > 1) | chance.is_null()).sum().alias("invalid_chance"),
        ]
    summary: dict[str, Any] = lf.select(aggregates).collect().row(0, named=True)
    if summary["pairs"] < summary["rows"]:
        fraction = _matched_fraction(lf, paired)
        if fraction is not None:
            summary["matched_fraction"] = fraction
    summary["diagnostics"] = diagnostics

    checks: list[dict[str, str]] = []

    def check(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    if not summary["pairs"]:
        check("pairs", "WARN", "the result holds no matched pair")
    invalid = summary.pop("invalid_separations")
    check(
        "separations",
        "FAIL" if invalid else "PASS",
        f"{invalid} separations are negative or not finite" if invalid else "finite, >= 0",
    )
    if radius_arcsec is not None and summary["pairs"]:
        worst = summary["max_sep_arcsec"]
        over = worst is not None and worst > radius_arcsec * (1 + 1e-9)
        check(
            "radius",
            "FAIL" if over else "PASS",
            f"largest separation {worst if worst is None else format(worst, '.4g')} arcsec, "
            f"radius {radius_arcsec:g} arcsec",
        )
    if diagnostics:
        bad = summary.pop("invalid_counts") + summary.pop("invalid_chance")
        check(
            "diagnostics",
            "FAIL" if bad else "PASS",
            f"{bad} pairs with missing or out-of-range diagnostics" if bad else "consistent",
        )
        crowded = summary["crowded_fraction"] or 0.0
        check(
            "crowding",
            "WARN" if crowded > CROWDED_WARN_FRACTION else "PASS",
            f"{crowded:.1%} of pairs had several candidates"
            + (
                "; position alone is a weak identifier here (consider match_method='likelihood-ratio' or "
                "extra_distance_columns)"
                if crowded > CROWDED_WARN_FRACTION
                else ""
            ),
        )
    summary["checks"] = checks
    summary["status"] = max((c["status"] for c in checks), key=_ORDER.__getitem__)
    return summary


__all__ = ["CHANCE_THRESHOLD", "CROWDED_WARN_FRACTION", "DIAGNOSTIC_COLUMNS", "summarize_match"]
