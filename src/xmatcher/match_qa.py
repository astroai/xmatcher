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

#: Per-pair columns that ``diagnostics=True`` adds.
DIAGNOSTIC_COLUMNS = ("n_within", "second_sep_arcsec", "shared_right_count", "chance_match_prob")

#: Above this fraction of pairs with several candidates, position alone is
#: a weak identifier (warning).
CROWDED_WARN_FRACTION = 0.1
#: Pairs whose chance-match probability exceeds this count as likely chance.
CHANCE_THRESHOLD = 0.05

_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


def _frame(result: str | Path | pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    if isinstance(result, pl.DataFrame):
        return result.lazy()
    if isinstance(result, pl.LazyFrame):
        return result
    from .io_utils import scan_frame

    path = Path(result).expanduser()
    if not path.is_file():
        raise InputError(f"Match result '{result}' is not a file.")
    return scan_frame(path)


def summarize_match(
    result: str | Path | pl.DataFrame | pl.LazyFrame, *, radius_arcsec: float | None = None
) -> dict[str, Any]:
    """Statistics and checks of a pairwise match result.

    ``rows`` counts every row and ``pairs`` those with a separation
    (``matched_fraction`` is their ratio: 1 for an inner join, the fraction
    of kept sources with a counterpart for a left or outer join).
    ``radius_arcsec``, when given, is checked against every separation.
    With diagnostics columns, ``crowded_fraction`` is the fraction of pairs
    whose primary had several candidates, ``shared_counterpart_fraction``
    those whose secondary had several primaries, and
    ``likely_chance_fraction`` those with ``chance_match_prob`` above
    :data:`CHANCE_THRESHOLD`.
    """
    lf = _frame(result)
    columns = set(lf.collect_schema().names())
    if "sep_arcsec" not in columns:
        raise InputError("The result has no sep_arcsec column: it is not a pairwise match.")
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
    summary["matched_fraction"] = summary["pairs"] / summary["rows"] if summary["rows"] else None
    summary["diagnostics"] = diagnostics

    checks: list[dict[str, str]] = []

    def check(name: str, status: str, detail: str) -> None:
        checks.append({"check": name, "status": status, "detail": detail})

    invalid = summary.pop("invalid_separations")
    check(
        "separations",
        "FAIL" if invalid else "PASS",
        f"{invalid} separations are negative or not finite" if invalid else "finite, >= 0",
    )
    if radius_arcsec is not None:
        worst = summary["max_sep_arcsec"]
        over = worst is not None and worst > radius_arcsec * (1 + 1e-9)
        check(
            "radius",
            "FAIL" if over else "PASS",
            f"largest separation {worst} arcsec, radius {radius_arcsec} arcsec",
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
                "; position alone is a weak identifier here (consider matcher='lr' or "
                "extra_distance_cols)"
                if crowded > CROWDED_WARN_FRACTION
                else ""
            ),
        )
    summary["checks"] = checks
    summary["status"] = max((c["status"] for c in checks), key=_ORDER.__getitem__)
    return summary


__all__ = ["CHANCE_THRESHOLD", "CROWDED_WARN_FRACTION", "DIAGNOSTIC_COLUMNS", "summarize_match"]
