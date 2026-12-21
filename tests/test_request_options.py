"""Request options: one side-option table, keyword validation, column projection."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch, MatchRequest, SideOverrides
from xmatcher.exceptions import InputError
from xmatcher.side_options import SIDE_SOURCE_OPTIONS


def test_side_overrides_follow_the_side_option_table():
    names = {f.name for f in dataclasses.fields(SideOverrides)}
    assert names == {*SIDE_SOURCE_OPTIONS, "columns", "endpoint"}
    side = SideOverrides.from_params(
        {"ra_column_2": "RA", "epoch_2": 2016.0, "ra_column_1": "x"}, 2
    )
    assert side.as_dict() == {"ra_column": "RA", "epoch": 2016.0}


def test_from_params_rejects_unknown_keywords():
    with pytest.raises(TypeError, match="radius"):
        MatchRequest.from_params("a.parquet", "b.parquet", radius=99)
    with pytest.raises(TypeError, match="ra_column_3"):
        MatchRequest.from_params("a.parquet", "b.parquet", ra_column_3="ra")


def test_columns_accept_names_and_reject_other_values():
    req = MatchRequest.from_params("a", "b", columns_1=("id", "ra"), columns_2="x, y")
    assert req.side1.columns == ["id", "ra"] and req.side2.columns == ["x", "y"]
    with pytest.raises(ValueError, match="columns_1"):
        MatchRequest.from_params("a", "b", columns_1=3)


@pytest.fixture
def wide_pair(tmp_path: Path) -> tuple[Path, Path]:
    n = 50
    rng = np.random.default_rng(1)
    ra = rng.uniform(10.0, 10.1, n)
    dec = rng.uniform(5.0, 5.1, n)
    extra = {f"x{i}": rng.normal(size=n) for i in range(5)}
    left = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "e_ra": np.full(n, 0.1),
                         "e_dec": np.full(n, 0.1), **extra})  # fmt: skip
    right = left.with_columns(pl.col("ra") + 1e-5)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    left.write_parquet(a)
    right.write_parquet(b)
    return a, b


def test_columns_project_local_inputs(wide_pair):
    a, b = wide_pair
    out = CrossMatch().crossmatch(
        str(a), str(b), radius_arcsec=1.0, columns_1=["id"], columns_2=["id", "x0"]
    )
    # the coordinates are read for the match, and kept; the rest is dropped
    assert out.columns == ["id", "ra", "dec", "id_2", "ra_2", "dec_2", "x0", "sep_arcsec"]
    assert out.height == 50


def test_columns_keep_what_the_matcher_reads(wide_pair):
    a, b = wide_pair
    out = CrossMatch().crossmatch(
        str(a),
        str(b),
        radius_arcsec=1.0,
        matcher="skyerr",
        ra_err_column_1="e_ra",
        dec_err_column_1="e_dec",
        ra_err_column_2="e_ra",
        dec_err_column_2="e_dec",
        columns_1=["id"],
        columns_2=["id"],
    )
    assert {"e_ra", "e_dec", "e_ra_2", "e_dec_2"} <= set(out.columns)
    assert not any(c.startswith("x") for c in out.columns)


def test_columns_naming_absent_columns_are_an_error(wide_pair):
    a, b = wide_pair
    with pytest.raises(InputError, match="columns_2 names columns not in .*: nope"):
        CrossMatch().crossmatch(str(a), str(b), radius_arcsec=1.0, columns_2=["id", "nope"])


def test_declared_error_columns_absent_from_the_data_are_an_error(wide_pair):
    a, b = wide_pair
    for policy in ("warn", "error"):
        with pytest.raises(InputError, match="missing from the data: .*e_ra_typo"):
            CrossMatch().crossmatch(
                str(a),
                str(b),
                radius_arcsec=1.0,
                matcher="skyerr",
                engine="fast",
                fallback_policy=policy,
                ra_err_column_1="e_ra_typo",
                dec_err_column_1="e_dec",
                ra_err_column_2="e_ra",
                dec_err_column_2="e_dec",
            )
