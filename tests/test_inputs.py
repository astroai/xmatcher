"""The tables, column names and units a match accepts besides files and names."""

from __future__ import annotations

import logging

import astropy.units as u
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import MaskedColumn, QTable, Table
from astropy.time import Time

from xmatcher import CrossMatch
from xmatcher.astro_utils import find_coord_columns
from xmatcher.exceptions import InputError, OptionError

RA, DEC, IDS = [10.0, 20.0, 30.0], [0.0, 1.0, 2.0], ["a", "b", "c"]
RIGHT = pl.DataFrame({"ra": RA, "dec": DEC, "rid": [1, 2, 3]})


@pytest.fixture(scope="module")
def cm():
    return CrossMatch()


TABLES = {
    "polars": lambda: pl.DataFrame({"id": IDS, "ra": RA, "dec": DEC}),
    "polars lazy": lambda: pl.LazyFrame({"id": IDS, "ra": RA, "dec": DEC}),
    "astropy Table": lambda: Table({"id": IDS, "ra": RA, "dec": DEC}),
    "astropy QTable": lambda: QTable({"id": IDS, "ra": RA * u.deg, "dec": DEC * u.deg}),
    "structured array": lambda: Table({"id": IDS, "ra": RA, "dec": DEC}).as_array(),
    "pyarrow": lambda: pa.table({"id": IDS, "ra": RA, "dec": DEC}),
    "dict": lambda: {"id": IDS, "ra": np.array(RA), "dec": np.array(DEC)},
    "dict of quantities": lambda: {"id": IDS, "ra": RA * u.deg, "dec": DEC * u.deg},
}


@pytest.mark.parametrize("kind", TABLES)
def test_a_table_of_any_kind_is_a_catalogue(cm, kind):
    out = cm.crossmatch(TABLES[kind](), RIGHT, radius_arcsec=1.0)
    assert out.select("id", "ra", "dec", "rid").rows() == list(
        zip(IDS, RA, DEC, [1, 2, 3], strict=True)
    )


def test_a_pandas_table_keeps_a_named_index(cm):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"id": IDS, "ra": RA, "dec": DEC})
    assert cm.crossmatch(frame, RIGHT)["id"].to_list() == IDS
    out = cm.crossmatch(frame.set_index("id"), RIGHT)
    assert out.columns == ["id", "ra", "dec", "ra_2", "dec_2", "rid", "sep_arcsec"]


def test_sky_coordinates_are_matched_in_icrs(cm):
    galactic = SkyCoord(RA, DEC, unit="deg").galactic
    out = cm.crossmatch(galactic, RIGHT)
    np.testing.assert_allclose(out["ra"], RA)
    assert out["rid"].to_list() == [1, 2, 3]
    observed = Time([2016.5, 2017.5, 2018.5], format="jyear")
    table = Table({"id": IDS, "place": galactic, "seen": observed})
    out = cm.crossmatch(table, RIGHT)
    assert out.columns[:4] == ["id", "place.ra", "place.dec", "seen"]
    assert out["seen"].dt.year().to_list() == [2016, 2017, 2018]


def test_masked_values_are_nulls(cm):
    table = Table({"ra": MaskedColumn(RA, mask=[True, False, False]), "dec": DEC, "id": IDS})
    out = cm.crossmatch(table, RIGHT, join_type="all1")
    assert out.sort("id")["rid"].to_list() == [None, 2, 3]


@pytest.mark.parametrize("value", [None, 5, ["a.csv"], np.arange(3.0)])
def test_what_is_no_table_is_refused_by_its_type(cm, value):
    with pytest.raises(InputError, match=f"Cannot read a {type(value).__name__} as a catalogue"):
        cm.crossmatch(value, RIGHT)


# ---------------------------------------------------------------- column names
@pytest.mark.parametrize(
    "names",
    [
        ("RA (deg)", "Dec (deg)"),
        ("_RAJ2000", "_DEJ2000"),
        ("RAdeg", "DEdeg"),
        ("RA_d", "DEC_d"),
        ("ALPHA_J2000", "DELTA_J2000"),
        ("ALPHAWIN_J2000", "DELTAWIN_J2000"),
        ("raMean", "decMean"),
        ("coord_ra", "coord_dec"),
        ("right_ascension", "declination"),
        ("star.ra", "star.dec"),
    ],
)
def test_usual_coordinate_names_are_recognised(names):
    assert find_coord_columns(["id", *names, "ra_error", "mag"]) == names


def test_coordinate_columns_come_in_pairs():
    assert find_coord_columns(["alpha", "RAJ2000", "dec", "DEJ2000"]) == ("RAJ2000", "DEJ2000")
    assert find_coord_columns(["ra", "delta"]) == (None, None)
    assert find_coord_columns(["a.ra", "a.dec", "b.ra", "b.dec"]) == (None, None)


def test_degrees_are_preferred_to_sexagesimal_text(cm):
    vizier = pl.DataFrame(
        {"RAJ2000": ["00 40 00", "01 20 00"], "DEJ2000": ["+00 00 00", "+01 00 00"]}
    ).with_columns(_RAJ2000=pl.Series(RA[:2]), _DEJ2000=pl.Series(DEC[:2]))
    assert cm.crossmatch(vizier, RIGHT)["rid"].to_list() == [1, 2]
    with pytest.raises(InputError, match="not numbers in decimal degrees; convert sexagesimal"):
        cm.crossmatch(vizier.drop("_RAJ2000", "_DEJ2000"), RIGHT)


def test_unknown_coordinate_columns_are_listed(cm):
    with pytest.raises(InputError, match="columns of 'catalogue 2' .columns: x, y.*ra_column"):
        cm.crossmatch(RIGHT, {"x": RA, "y": DEC})


# ----------------------------------------------------------------------- units
@pytest.mark.parametrize(
    ("table", "options", "message"),
    [
        (
            {"ra": np.array(RA) / 15 * u.hourangle, "dec": DEC * u.deg},
            {},
            "'ra' of 'catalogue 1' is in hourangle; xmatcher reads it in deg",
        ),
        (
            {"ra": RA * u.deg, "dec": DEC * u.deg, "p": [1, 1, 1] * u.arcsec / u.yr},
            {"pm_ra_column_1": "p", "pm_dec_column_1": "p", "epoch_1": 2016.0},
            "'p' of 'catalogue 1' is in arcsec / yr; xmatcher reads it in mas / yr",
        ),
    ],
)
def test_a_unit_a_match_does_not_read_is_an_error(cm, table, options, message):
    with pytest.raises(InputError, match=message):
        cm.crossmatch(table, RIGHT, **options)


def test_error_columns_are_read_in_their_declared_unit(cm, caplog):
    near = RIGHT.with_columns(pl.col("dec") + 0.7 / 3600)
    errors = {"ra": RA * u.deg, "dec": DEC * u.deg, "e": [100.0, 200.0, 300.0] * u.mas}
    options = {
        "matcher": "skyerr",
        "ra_err_column_1": "e",
        "dec_err_column_1": "e",
        "default_pos_error_arcsec_2": 0.05,
    }
    # Radial errors add up: 3 x sqrt(2) x (0.1 + 0.05) = 0.64 arcsec for the first row.
    assert cm.crossmatch(errors, near, **options)["rid"].to_list() == [2, 3]
    with caplog.at_level(logging.WARNING, logger="xmatcher"):
        out = cm.crossmatch(errors, near, **options, pos_err_units_1="arcsec")
    assert out.height == 3 and "declared in mas; they are read in arcsec" in caplog.text
    errors["e"] = [100.0, 200.0, 300.0] * u.uas
    with pytest.raises(InputError, match="declared in uas; convert them to one of arcsec, mas"):
        cm.crossmatch(errors, near, **options)


def test_a_radius_with_a_unit_is_converted(cm):
    near = RIGHT.with_columns(pl.col("dec") + 30 / 3600)
    assert cm.crossmatch(RIGHT, near, radius_arcsec=1 * u.arcmin).height == 3
    assert cm.crossmatch(RIGHT, near, radius_arcsec=1 * u.arcsec).height == 0


@pytest.mark.parametrize("radius", [None, "wide", 1 * u.m, float("nan")])
def test_a_radius_that_is_no_angle_is_refused(cm, radius):
    with pytest.raises(OptionError, match="radius_arcsec must be"):
        cm.crossmatch(RIGHT, RIGHT, radius_arcsec=radius)
