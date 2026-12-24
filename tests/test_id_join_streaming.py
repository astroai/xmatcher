"""Streaming tests for the pure polars ``id_join`` machinery in xmatcher.

The STILTS-backed spatial tests in :mod:`tests.test_large_crossmatch` cover
streaming end-to-end on a 10k-row scale, but they exercise the spatial
matcher (which shells out to STILTS via a FITS round-trip). This file
exercises the parallel polars-only path — a relational id-join executed
entirely inside polars — so it doesn't need Java or STILTS to run.

These tests are deliberately **not** marked ``slow`` and not gated on STILTS
availability: they exist specifically to catch streaming regressions on
every CI invocation, even on small runners.
"""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch

_N_BASE = 10_000  # rows per parquet catalogue
_INJECT = 50  # deliberate id overlap (left's tail == right's head)


@pytest.fixture
def parquet_catalogues(tmp_path: Path) -> tuple[Path, Path]:
    """Two 10k-row parquet files written to ``tmp_path`` with 50 deliberately
    overlapping ``oid`` values.

    The overlap range is ``[_N_BASE - _INJECT, _N_BASE)``: left carries
    ``oid`` values 0..10_000-1 and right carries 9_950..19_949, so an inner
    id-join produces exactly ``_INJECT = 50`` matched rows.

    Both catalogues use identical column names (``oid``, ``ra``, ``dec``,
    ``mag``) on purpose: the names need to be ``ra``/``dec`` so xmatcher's
    local-source resolver can satisfy its (rather eager) RA/Dec-detection
    step on both sides, and naming collisions on the right catalogue are
    exactly what we want — they exercise polars's suffix-on-collision
    rename to ``_2`` (this project's ``matchers._RIGHT_SUFFIX``).
    """
    rng = np.random.default_rng(101)
    left = pl.DataFrame(
        {
            "oid": np.arange(_N_BASE, dtype=np.int64),
            "ra": rng.uniform(0.0, 360.0, _N_BASE).astype(np.float64),
            "dec": rng.uniform(-30.0, 30.0, _N_BASE).astype(np.float64),
            "mag": rng.uniform(15.0, 22.0, _N_BASE).astype(np.float64),
        }
    )
    right = pl.DataFrame(
        {
            "oid": np.arange(_N_BASE - _INJECT, 2 * _N_BASE - _INJECT, dtype=np.int64),
            "ra": rng.uniform(0.0, 360.0, _N_BASE).astype(np.float64),
            "dec": rng.uniform(-30.0, 30.0, _N_BASE).astype(np.float64),
            "mag": rng.uniform(15.0, 22.0, _N_BASE).astype(np.float64),
        }
    )
    a_path = tmp_path / "left.parquet"
    b_path = tmp_path / "right.parquet"
    left.write_parquet(a_path)
    right.write_parquet(b_path)
    return a_path, b_path


def test_id_join_writes_parquet_from_scans(parquet_catalogues, tmp_path):
    """An ID join of two Parquet files is written without collecting the result.

    The result holds exactly the 50 pre-planned matched ids.
    """
    a_path, b_path = parquet_catalogues
    out = tmp_path / "result.parquet"
    CrossMatch().crossmatch(
        a_path,
        b_path,
        output_file=out,
        id_join=True,
        id_column_1="oid",
        id_column_2="oid",
        keep_rows="matched",
    )

    result = pl.read_parquet(out)
    assert result.height == _INJECT
    # polars merges the join-key column (``oid`` is on both sides) into a
    # single column; non-key collisions get the ``_2`` suffix on the right.
    # Asserting on a non-key column (``ra_2``) verifies the suffix-on-collision
    # rename contract end-to-end.
    assert "oid" in result.columns
    assert "ra_2" in result.columns
    # Every matched id must come from the deliberate overlap range.
    expected = sorted(range(_N_BASE - _INJECT, _N_BASE))
    assert sorted(result["oid"].to_list()) == expected


def test_id_join_writes_an_outer_join_from_scans(parquet_catalogues, tmp_path):
    """``all-from-1`` keeps every left row, with right data where an ``oid`` matches."""
    a_path, b_path = parquet_catalogues
    out = tmp_path / "all1.parquet"
    CrossMatch().crossmatch(
        a_path,
        b_path,
        output_file=out,
        id_join=True,
        id_column_1="oid",
        id_column_2="oid",
        keep_rows="all-from-1",
    )

    result = pl.read_parquet(out)
    # ``all-from-1`` must surface every left id (matched or unmatched). Use the
    # non-key right column ``ra_2`` as the match indicator (null iff unmapped
    # left row).
    assert result["oid"].n_unique() == _N_BASE
    assert result["ra_2"].is_null().sum() == _N_BASE - _INJECT
    assert result["ra_2"].is_not_null().sum() == _INJECT
    # And the 50 matched ids must come from the deliberate overlap range.
    matched = result.filter(result["ra_2"].is_not_null())
    assert sorted(matched["oid"].to_list()) == sorted(range(_N_BASE - _INJECT, _N_BASE))
