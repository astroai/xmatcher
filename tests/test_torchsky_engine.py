"""Acceptance checks of torchsky's functions as xmatcher calls them."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.astro_utils import (
    propagate_proper_motion_with_jacobian,
    propagate_space_motion_with_jacobian,
)
from xmatcher.exceptions import CrossMatchError, OptionError
from xmatcher.matchers import MatchSpec, sky_match
from xmatcher.sources import CatalogueSource


def _source(name: str, id_column: str) -> CatalogueSource:
    return CatalogueSource(
        name=name,
        is_local=True,
        id_column=id_column,
        ra_column="ra",
        dec_column="dec",
    )


def test_torchsky_space_motion_jacobian_adapter() -> None:
    result = propagate_space_motion_with_jacobian(
        np.array([269.452075]),
        np.array([4.693391]),
        np.array([-801.551]),
        np.array([10_362.394]),
        np.array([548.31]),
        np.array([-110.6]),
        np.array([2000.0]),
        2025.0,
    )

    assert result is not None
    ra, dec, jacobian = result
    np.testing.assert_allclose(ra, [269.44648069352934], atol=1e-10)
    np.testing.assert_allclose(dec, [4.765463779109472], atol=1e-10)
    assert jacobian.shape == (1, 6, 6)
    assert np.isfinite(jacobian).all()

    angular = propagate_proper_motion_with_jacobian(
        np.array([269.452075]),
        np.array([4.693391]),
        np.array([-801.551]),
        np.array([10_362.394]),
        np.array([2000.0]),
        2025.0,
    )
    assert angular is not None
    assert angular[2].shape == (1, 2, 4)
    assert np.isfinite(angular[2]).all()


def test_torchsky_engine_matches_fast_nearest_neighbours() -> None:
    rng = np.random.default_rng(271828)
    left_ra = rng.uniform(0.0, 360.0, 64)
    left_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 64)))
    right_ra = rng.uniform(0.0, 360.0, 96)
    right_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 96)))
    right_ra[:24] = np.mod(left_ra[:24] + rng.uniform(-0.15, 0.15, 24) / 3600.0, 360.0)
    right_dec[:24] = left_dec[:24] + rng.uniform(-0.15, 0.15, 24) / 3600.0

    left = pl.DataFrame({"left_id": np.arange(64), "ra": left_ra, "dec": left_dec})
    right = pl.DataFrame({"right_id": np.arange(96), "ra": right_ra, "dec": right_dec})
    spec = MatchSpec(radius_arcsec=1.0)

    outputs = {
        engine: sky_match(
            _source("left", "left_id"),
            _source("right", "right_id"),
            left.lazy(),
            right.lazy(),
            spec,
            engine=engine,
        )
        .collect()
        .sort("left_id")
        for engine in ("fast", "torchsky")
    }

    assert outputs["torchsky"]["left_id"].to_list() == outputs["fast"]["left_id"].to_list()
    assert outputs["torchsky"]["right_id"].to_list() == outputs["fast"]["right_id"].to_list()
    np.testing.assert_allclose(
        outputs["torchsky"]["sep_arcsec"].to_numpy(),
        outputs["fast"]["sep_arcsec"].to_numpy(),
        rtol=0.0,
        atol=1e-6,
    )


def test_torchsky_engine_matches_fast_all_candidates() -> None:
    left = pl.DataFrame({"left_id": [0, 1], "ra": [10.0, 20.0], "dec": [0.0, 0.0]})
    right = pl.DataFrame(
        {
            "right_id": [0, 1, 2, 3],
            "ra": [10.0002, 10.0001, 20.0001, 80.0],
            "dec": [0.0, 0.0, 0.0, 0.0],
        }
    )
    spec = MatchSpec(radius_arcsec=2.0, matches="all")

    outputs = {
        engine: sky_match(
            _source("left", "left_id"),
            _source("right", "right_id"),
            left.lazy(),
            right.lazy(),
            spec,
            engine=engine,
        ).collect()
        for engine in ("fast", "torchsky")
    }

    outputs = {
        engine: output.sort(["left_id", "sep_arcsec", "right_id"], maintain_order=True)
        for engine, output in outputs.items()
    }
    assert outputs["torchsky"]["left_id"].to_list() == outputs["fast"]["left_id"].to_list()
    assert outputs["torchsky"]["right_id"].to_list() == outputs["fast"]["right_id"].to_list()
    np.testing.assert_allclose(
        outputs["torchsky"]["sep_arcsec"].to_numpy(),
        outputs["fast"]["sep_arcsec"].to_numpy(),
        rtol=0.0,
        atol=1e-6,
    )


def test_torchsky_engine_skyerr_matches_fast() -> None:
    left = pl.DataFrame(
        {
            "left_id": [0, 1],
            "ra": [10.0, 20.0],
            "dec": [0.0, 0.0],
            "ra_err": [0.2, 0.2],
            "dec_err": [0.2, 0.2],
        }
    )
    right = pl.DataFrame(
        {
            "right_id": [0, 1],
            "ra": [10.0001, 80.0],
            "dec": [0.0, 0.0],
            "ra_err": [0.2, 0.2],
            "dec_err": [0.2, 0.2],
        }
    )
    spec = MatchSpec(match_method="scaled-positional-errors", max_normalized_offset=3.0)
    left_src = CatalogueSource(
        name="left",
        is_local=True,
        id_column="left_id",
        ra_column="ra",
        dec_column="dec",
        ra_err_column="ra_err",
        dec_err_column="dec_err",
    )
    right_src = CatalogueSource(
        name="right",
        is_local=True,
        id_column="right_id",
        ra_column="ra",
        dec_column="dec",
        ra_err_column="ra_err",
        dec_err_column="dec_err",
    )
    outputs = {
        engine: sky_match(
            left_src,
            right_src,
            left.lazy(),
            right.lazy(),
            spec,
            engine=engine,
        )
        .collect()
        .sort("left_id")
        for engine in ("fast", "torchsky")
    }
    assert outputs["torchsky"]["left_id"].to_list() == outputs["fast"]["left_id"].to_list()
    assert outputs["torchsky"]["right_id"].to_list() == outputs["fast"]["right_id"].to_list()
    np.testing.assert_allclose(
        outputs["torchsky"]["sep_arcsec"].to_numpy(),
        outputs["fast"]["sep_arcsec"].to_numpy(),
        rtol=0.0,
        atol=1e-6,
    )


def test_torchsky_skyerr_rejects_nan_sigma() -> None:
    """An unknown declared positional error is rejected explicitly."""
    left = pl.DataFrame(
        {
            "left_id": [0],
            "ra": [10.0],
            "dec": [0.0],
            "ra_err": [float("nan")],
            "dec_err": [float("nan")],
        }
    )
    right = pl.DataFrame(
        {
            "right_id": [0],
            "ra": [10.0],
            "dec": [0.0],
            "ra_err": [0.2],
            "dec_err": [0.2],
        }
    )
    spec = MatchSpec(match_method="scaled-positional-errors", max_normalized_offset=3.0)
    left_src = CatalogueSource(
        name="left",
        is_local=True,
        id_column="left_id",
        ra_column="ra",
        dec_column="dec",
        ra_err_column="ra_err",
        dec_err_column="dec_err",
    )
    right_src = CatalogueSource(
        name="right",
        is_local=True,
        id_column="right_id",
        ra_column="ra",
        dec_column="dec",
        ra_err_column="ra_err",
        dec_err_column="dec_err",
    )
    with pytest.raises(CrossMatchError, match="1 of 1 rows have no usable positional error"):
        sky_match(left_src, right_src, left.lazy(), right.lazy(), spec, engine="torchsky").collect()


@pytest.mark.parametrize("engine", ["torchsky", "fast", "astropy"])
def test_every_engine_orders_the_pairs_of_a_row_by_right_row(engine: str) -> None:
    left = pl.DataFrame({"ra": [10.0], "dec": [0.0]})
    right = pl.DataFrame({"right_id": [0, 1], "ra": [10.0002, 10.0001], "dec": [0.0, 0.0]})
    got = CrossMatch().crossmatch(left, right, radius_arcsec=2.0, matches="all", engine=engine)
    assert got["right_id"].to_list() == [0, 1]


@pytest.mark.parametrize("matches", ["best", "all"])
@pytest.mark.parametrize("engine", ["torchsky", "fast", "astropy"])
def test_the_same_position_is_no_distance_away(engine: str, matches: Any) -> None:
    rng = np.random.default_rng(4)
    frame = pl.DataFrame({"ra": rng.uniform(0, 360, 200), "dec": rng.uniform(-90, 90, 200)})
    got = CrossMatch().crossmatch(frame, frame, radius_arcsec=1.0, matches=matches, engine=engine)
    assert got["sep_arcsec"].to_list() == [0.0] * 200


@pytest.mark.parametrize("engine", ["torchsky", "fast", "astropy"])
def test_coincident_duplicates_tie_whatever_their_errors(engine: str) -> None:
    """A rounded 1e-12 arcsec over the error limit preferred the largest error."""
    left = pl.DataFrame({"ra": [359.9999], "dec": [45.0], "e": [0.1]})
    right = pl.DataFrame(
        {"right_id": [0, 1], "ra": [359.9999] * 2, "dec": [45.0] * 2, "e": [0.1, 0.4]}
    )
    errors: dict[str, Any] = {
        f"{axis}_err_column_{side}": "e" for axis in ("ra", "dec") for side in (1, 2)
    }
    got = CrossMatch().crossmatch(
        left, right, match_method="scaled-positional-errors", engine=engine, **errors
    )
    assert got.select("right_id", "sep_arcsec").rows() == [(0, 0.0)]


@pytest.mark.parametrize("rows", [3, 4], ids=["no-errors", "one-error"])
@pytest.mark.parametrize(
    "engine, match_method",
    [
        ("torchsky", "scaled-positional-errors"),
        ("fast", "scaled-positional-errors"),
        ("astropy", "scaled-positional-errors"),
        ("fast", "error-ellipse"),
        ("astropy", "error-ellipse"),
    ],
)
def test_coincident_sources_without_errors_match(engine: str, match_method: Any, rows: int) -> None:
    """Their limit is 0 arcsec, and torchsky's arcs are rounded at about 1e-11."""
    left = pl.DataFrame(
        {
            "ra": [10.0, 20.0, 359.9999, 100.0],
            "dec": [1.0, 2.0, 45.0, 0.0],
            "e": [0.0, 0.0, 0.0, 0.3],
        }
    )
    errors: dict[str, Any] = {
        f"{axis}_err_column_{side}": "e" for axis in ("ra", "dec") for side in (1, 2)
    }
    got = CrossMatch().crossmatch(
        left.head(rows), left.head(3), match_method=match_method, engine=engine, **errors
    )
    assert got.select("ra", "ra_2", "sep_arcsec").rows() == [
        (ra, ra, 0.0) for ra in (10.0, 20.0, 359.9999)
    ]


def test_an_unsupported_method_of_the_torchsky_engine_is_a_usage_error() -> None:
    frame = pl.DataFrame({"ra": [1.0], "dec": [2.0], "e": [0.1]})
    errors: dict[str, Any] = {
        f"{axis}_err_column_{side}": "e" for axis in ("ra", "dec") for side in (1, 2)
    }
    with pytest.raises(OptionError, match="engine='torchsky' supports only"):
        CrossMatch().crossmatch(
            frame, frame, match_method="error-ellipse", engine="torchsky", **errors
        )
