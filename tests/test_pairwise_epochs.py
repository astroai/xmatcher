"""Per-row epochs: epoch units, pairwise-epoch matching, annual parallax, missing motion."""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
import pytest

from xmatcher import CatalogueResolver, CrossMatch, MatchSpec, fill_missing_motion
from xmatcher.alignment import _PM_DRIFT_COLUMN, align_to_epoch
from xmatcher.astro_utils import (
    apply_annual_parallax,
    epoch_to_jyear,
    propagate_proper_motion,
    propagate_space_motion,
)
from xmatcher.exceptions import ConfigError, CrossMatchError
from xmatcher.matchers import SEP_COLUMN, sky_match
from xmatcher.sources import CatalogueSource

J2000 = 2451545.0


def _jd(jyear):
    return J2000 + (np.asarray(jyear, dtype=float) - 2000.0) * 365.25


def _mover(data=None, **kw) -> CatalogueSource:
    base = dict(
        name="gaia",
        is_local=True,
        ra_column="ra",
        dec_column="dec",
        id_column="source_id",
        epoch=2016.0,
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
        parallax_column="parallax",
    )
    base.update(kw)
    if data is not None:
        base["_frame"] = data.lazy()
    return CatalogueSource(**base)


def _fixed(data=None, **kw) -> CatalogueSource:
    base = dict(
        name="twomass",
        is_local=True,
        ra_column="RAJ2000",
        dec_column="DEJ2000",
        id_column="designation",
        epoch=2000.0,
        epoch_column="jdate",
        epoch_unit="jd",
        observer="earth",
    )
    base.update(kw)
    if data is not None:
        base["_frame"] = data.lazy()
    return CatalogueSource(**base)


def _survey(n=400, n_fast=20, seed=3, parallax=True):
    """A Gaia-like catalogue and its 2MASS-like observation, one row each.

    Each observed row is the Gaia star moved to the row's own date and, with
    ``parallax``, shifted by its annual parallax as seen from the Earth.
    """
    rng = np.random.default_rng(seed)
    ra = rng.uniform(150.0, 150.5, n)
    dec = rng.uniform(20.0, 20.5, n)
    pmra = rng.normal(0.0, 15.0, n)
    pmdec = rng.normal(0.0, 15.0, n)
    plx = np.abs(rng.normal(1.0, 0.5, n))
    fast = rng.choice(n, n_fast, replace=False)
    pmra[fast] = rng.uniform(-6000.0, 6000.0, n_fast)
    pmdec[fast] = rng.uniform(-6000.0, 6000.0, n_fast)
    plx[fast] = rng.uniform(200.0, 700.0, n_fast)
    when = rng.uniform(1997.5, 2001.2, n)
    obs_ra, obs_dec = propagate_proper_motion(ra, dec, pmra, pmdec, np.full(n, 2016.0), when)
    if parallax:
        obs_ra, obs_dec = apply_annual_parallax(obs_ra, obs_dec, plx, when)
    gaia = pl.DataFrame(
        {
            "source_id": np.arange(n),
            "ra": ra,
            "dec": dec,
            "pmra": pmra,
            "pmdec": pmdec,
            "parallax": plx,
        }
    )
    twomass = pl.DataFrame(
        {"designation": np.arange(n), "RAJ2000": obs_ra, "DEJ2000": obs_dec, "jdate": _jd(when)}
    )
    return gaia, twomass, np.sort(fast)


def _match(gaia, twomass, spec, *, engine="fast", **fixed_kw):
    fixed = _fixed(**fixed_kw)
    return sky_match(_mover(), fixed, gaia.lazy(), twomass.lazy(), spec, engine=engine).collect()


# --------------------------------------------------------------------------- #
# Units and parallax
# --------------------------------------------------------------------------- #
def test_epoch_units_convert_to_julian_years():
    assert epoch_to_jyear([J2000, J2000 + 365.25], "jd") == pytest.approx([2000.0, 2001.0])
    assert epoch_to_jyear([51544.5], "MJD") == pytest.approx([2000.0])
    assert epoch_to_jyear([2016.0], "jyear") == pytest.approx([2016.0])
    # 2MASS dates its first and last nights 1997-06-07 and 2001-02-15.
    assert epoch_to_jyear([2450606.5, 2451955.5], "jd") == pytest.approx(
        [1997.43, 2001.12], abs=0.005
    )
    with pytest.raises(CrossMatchError, match="epoch_unit"):
        epoch_to_jyear([1.0], "days")


def test_annual_parallax_matches_an_independent_geometric_model():
    """The shift is the star's barycentric vector minus the Earth's, from astropy."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord, get_body_barycentric
    from astropy.time import Time

    ra = np.array([217.42894, 217.42894, 10.0, 300.0])
    dec = np.array([-62.67949, -62.67949, 60.0, -10.0])
    plx = np.array([768.07, 768.07, 300.0, 50.0])
    when = np.array([1998.2, 1998.7, 1999.9, 2000.5])
    got_ra, got_dec = apply_annual_parallax(ra, dec, plx, when)

    stars = SkyCoord(ra * u.deg, dec * u.deg, distance=(1000.0 / plx) * u.pc).cartesian
    earth = get_body_barycentric("earth", Time(when, format="jyear", scale="tdb"))
    seen = SkyCoord((stars - earth), representation_type="cartesian", frame="icrs")
    seen = seen.represent_as("unitspherical")
    expected = SkyCoord(seen.lon, seen.lat, frame="icrs")
    offsets = SkyCoord(got_ra * u.deg, got_dec * u.deg).separation(expected).to(u.uarcsec)
    assert np.all(offsets.value < 5.0)
    # Proxima moves by up to its parallax over the year.
    shift = SkyCoord(ra * u.deg, dec * u.deg).separation(SkyCoord(got_ra * u.deg, got_dec * u.deg))
    assert 0.2 < shift.arcsec[0] < 0.78 and 0.2 < shift.arcsec[1] < 0.78


def test_annual_parallax_leaves_rows_without_parallax_alone():
    ra, dec = apply_annual_parallax(
        np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.0, 0.0]), np.array([np.nan, -1.0, 0.0]), 1998.0
    )
    assert ra.tolist() == [1.0, 2.0, 3.0] and dec.tolist() == [0.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# Pairwise-epoch matching
# --------------------------------------------------------------------------- #
def test_pairwise_epochs_recover_pairs_one_target_epoch_misses():
    gaia, twomass, fast = _survey()
    pairwise = _match(gaia, twomass, MatchSpec(radius_arcsec=0.3, pairwise_epochs=True))
    assert pairwise.height == gaia.height
    assert (pairwise["source_id"] == pairwise["designation"]).all()
    assert pairwise["sep_arcsec"].max() < 1e-6

    scalar = sky_match(
        _mover(),
        _fixed(epoch_column=None),
        gaia.lazy(),
        twomass.lazy(),
        MatchSpec(radius_arcsec=0.3, target_epoch=2000.0),
        engine="fast",
    ).collect()
    found_fast = scalar.filter(pl.col("source_id").is_in(fast.tolist()))
    assert found_fast.height < len(fast) // 2


def test_pairwise_epochs_add_parallax_only_for_earth_observers():
    gaia, twomass, fast = _survey()
    spec = MatchSpec(radius_arcsec=5.0, matches="all", pairwise_epochs=True)
    earth = _match(gaia, twomass, spec)
    barycentric = _match(gaia, twomass, spec, observer="barycentric")
    near = pl.col("source_id").is_in(fast.tolist())
    assert earth.filter(near)["sep_arcsec"].max() < 1e-6
    assert barycentric.filter(near)["sep_arcsec"].max() > 0.1


def test_pairwise_epochs_without_parallax_column_warn(caplog):
    gaia, twomass, _ = _survey(parallax=False)
    with caplog.at_level(logging.WARNING, logger="xmatcher.matchers"):
        out = sky_match(
            _mover(parallax_column=None),
            _fixed(),
            gaia.lazy(),
            twomass.lazy(),
            MatchSpec(radius_arcsec=0.3, pairwise_epochs=True),
            engine="fast",
        ).collect()
    assert out.height == gaia.height
    assert "annual parallax is not applied" in caplog.text


def test_pairwise_epochs_move_whichever_side_has_motion():
    gaia, twomass, _ = _survey()
    spec = MatchSpec(radius_arcsec=0.3, pairwise_epochs=True)
    forward = _match(gaia, twomass, spec)
    backward = sky_match(
        _fixed(), _mover(), twomass.lazy(), gaia.lazy(), spec, engine="fast"
    ).collect()
    assert sorted(zip(forward["source_id"], forward["designation"], strict=True)) == sorted(
        zip(backward["source_id"], backward["designation"], strict=True)
    )
    np.testing.assert_allclose(
        np.sort(forward["sep_arcsec"].to_numpy()), np.sort(backward["sep_arcsec"].to_numpy())
    )


def test_pairwise_epochs_use_six_dimensional_motion_when_complete():
    """A complete 6D row is moved with its radial velocity, as Barnard's star needs."""
    ra, dec = np.array([269.44850252543836]), np.array([4.739420051112412])
    pmra, pmdec = np.array([-801.551]), np.array([10362.394])
    plx, rv = np.array([546.976]), np.array([-110.6])
    when = np.array([1999.3])
    true_ra, true_dec = propagate_space_motion(
        ra, dec, pmra, pmdec, plx, rv, np.array([2016.0]), when
    )
    gaia = pl.DataFrame(
        {"source_id": [0], "ra": ra, "dec": dec, "pmra": pmra, "pmdec": pmdec, "parallax": plx}
    ).with_columns(pl.Series("rv", rv))
    twomass = pl.DataFrame(
        {"designation": [0], "RAJ2000": true_ra, "DEJ2000": true_dec, "jdate": _jd(when)}
    )
    out = sky_match(
        _mover(radial_velocity_column="rv"),
        _fixed(observer="barycentric"),
        gaia.lazy(),
        twomass.lazy(),
        MatchSpec(radius_arcsec=0.01, pairwise_epochs=True),
        engine="fast",
    ).collect()
    assert out.height == 1 and out["sep_arcsec"].item() < 1e-6


@pytest.mark.parametrize("matches", ["best", "all", "unique", "mutual"])
def test_pairwise_epochs_honour_find_modes(matches):
    # One fast star seen twice, a year apart: each row is closest at its own date.
    when = np.array([1998.0, 1999.0])
    ra, dec = np.array([30.0]), np.array([10.0])
    pmra, pmdec = np.array([1000.0]), np.array([0.0])
    obs_ra, obs_dec = propagate_proper_motion(
        np.repeat(ra, 2),
        np.repeat(dec, 2),
        np.repeat(pmra, 2),
        np.repeat(pmdec, 2),
        np.full(2, 2016.0),
        when,
    )
    gaia = pl.DataFrame(
        {"source_id": [7], "ra": ra, "dec": dec, "pmra": pmra, "pmdec": pmdec, "parallax": [1.0]}
    )
    twomass = pl.DataFrame(
        {
            "designation": [0, 1],
            "RAJ2000": obs_ra,
            "DEJ2000": obs_dec + [0.0, 0.2 / 3600.0],
            "jdate": _jd(when),
        }
    )
    out = _match(
        gaia,
        twomass,
        MatchSpec(radius_arcsec=0.5, matches=matches, pairwise_epochs=True),
        observer="barycentric",
    )
    if matches == "all":
        assert out["designation"].to_list() == [0, 1]
        assert out["sep_arcsec"].to_list() == pytest.approx([0.0, 0.2], abs=1e-6)
    else:
        assert out["designation"].to_list() == [0]


@pytest.mark.parametrize("engine", ["astropy", "torchsky", "fast"])
def test_pairwise_epochs_agree_across_engines(engine):
    gaia, twomass, _ = _survey(n=200, n_fast=10)
    spec = MatchSpec(radius_arcsec=0.3, matches="all", pairwise_epochs=True)
    reference = _match(gaia, twomass, spec).select("source_id", "designation")
    other = _match(gaia, twomass, spec, engine=engine).select("source_id", "designation")
    assert reference.sort("source_id").equals(other.sort("source_id"))


def test_pairwise_epochs_keep_catalogue_positions_and_join_types():
    gaia, twomass, _ = _survey(n=50, n_fast=5)
    extra = pl.DataFrame(
        {"designation": [999], "RAJ2000": [10.0], "DEJ2000": [-30.0], "jdate": [_jd(1999.0)]}
    )
    out = _match(
        gaia,
        pl.concat([twomass, extra]),
        MatchSpec(radius_arcsec=0.3, pairwise_epochs=True, keep_rows="all-sources"),
    )
    assert out.height == gaia.height + 1
    matched = out.drop_nulls("source_id").sort("source_id")
    assert matched["ra"].to_list() == gaia.sort("source_id")["ra"].to_list()


def test_pairwise_epochs_report_rows_without_motion(caplog):
    gaia, twomass, _ = _survey(n=60, n_fast=0)
    gaia = gaia.with_columns(
        pl.when(pl.col("source_id") < 3).then(None).otherwise(pl.col("pmra")).alias("pmra")
    )
    with caplog.at_level(logging.WARNING, logger="xmatcher.alignment"):
        _match(gaia, twomass, MatchSpec(radius_arcsec=0.3, pairwise_epochs=True))
    assert "3 of 60 rows have no proper motion" in caplog.text
    assert "fill_missing_motion" in caplog.text


def test_pairwise_epochs_date_undated_rows_at_the_catalogue_epoch(caplog):
    gaia, twomass, _ = _survey(n=40, n_fast=0, parallax=False)
    spec = MatchSpec(radius_arcsec=0.5, pairwise_epochs=True)
    # Rows without a date are matched at the nominal epoch, as at target_epoch.
    undated = twomass.with_columns(
        pl.when(pl.col("designation") < 4).then(None).otherwise(pl.col("jdate")).alias("jdate")
    )
    with caplog.at_level(logging.INFO, logger="xmatcher.matchers"):
        out = _match(gaia, undated, spec, observer="barycentric")
    assert "4 of 40 rows of 'twomass' have no epoch" in caplog.text
    dated = _match(gaia, twomass, spec, observer="barycentric")
    later = dated.filter(pl.col("designation") >= 4)
    assert out.filter(pl.col("designation") >= 4).equals(later)
    first = twomass.filter(pl.col("designation") < 4)
    nominal = _match(gaia, first, spec, epoch_column=None, observer="barycentric")
    nominal = nominal.sort("designation")
    early = out.filter(pl.col("designation") < 4).sort("designation")
    np.testing.assert_allclose(early[SEP_COLUMN].to_numpy(), nominal[SEP_COLUMN].to_numpy())


def test_pairwise_epochs_validation():
    with pytest.raises(ValueError, match="exclusive"):
        MatchSpec(pairwise_epochs=True, target_epoch=2000.0)
    with pytest.raises(ValueError, match="match_method='angular-separation'"):
        MatchSpec(pairwise_epochs=True, match_method="scaled-positional-errors")
    with pytest.raises(ValueError, match="extra_distance_columns"):
        MatchSpec(pairwise_epochs=True, extra_distance_columns={"g": 1.0})
    with pytest.raises(ValueError, match="pm_prior"):
        MatchSpec(pairwise_epochs=True, pm_prior=True)
    with pytest.raises(ValueError, match="boolean"):
        MatchSpec(pairwise_epochs=1)

    gaia, twomass, _ = _survey(n=20, n_fast=0)
    spec = MatchSpec(pairwise_epochs=True)
    with pytest.raises(CrossMatchError, match="neither"):
        sky_match(
            _mover(pm_ra_column=None, pm_dec_column=None),
            _fixed(),
            gaia.lazy(),
            twomass.lazy(),
            spec,
            engine="fast",
        ).collect()
    with pytest.raises(CrossMatchError, match="'twomass' has no column 'jdate'"):
        _match(gaia, twomass.drop("jdate"), spec)
    with pytest.raises(CrossMatchError, match="declare epoch or epoch_column"):
        _match(gaia, twomass, spec, epoch=None, epoch_column=None)
    undated = twomass.with_columns(pl.lit(None, dtype=pl.Float64).alias("jdate"))
    with pytest.raises(CrossMatchError, match="20 rows with a missing epoch and no catalogue"):
        _match(gaia, undated, spec, epoch=None)
    with pytest.raises(CrossMatchError, match='look like Julian Dates: set epoch_unit="jd"'):
        _match(gaia, twomass, spec, epoch_unit="jyear")
    with pytest.raises(CrossMatchError, match="Pairwise-epoch propagation requires ICRS"):
        sky_match(
            _mover(frame="fk5"), _fixed(frame="fk5"), gaia.lazy(), twomass.lazy(), spec
        ).collect()
    with pytest.raises(CrossMatchError, match="observer"):
        _match(gaia, twomass, spec, observer="moon")
    with pytest.raises(CrossMatchError, match="cannot honor pairwise_epochs"):
        _match(
            gaia,
            twomass,
            MatchSpec(pairwise_epochs=True),
            engine="stilts",
        )


def test_crossmatch_pairwise_epochs_end_to_end(tmp_path):
    gaia, twomass, _ = _survey(n=120, n_fast=6)
    left, right = tmp_path / "gaia.parquet", tmp_path / "twomass.parquet"
    gaia.write_parquet(left)
    twomass.with_columns((pl.col("jdate") - 2400000.5).alias("mjd")).write_parquet(right)
    out = CrossMatch().crossmatch(
        str(left),
        str(right),
        radius_arcsec=0.3,
        pairwise_epochs=True,
        engine="fast",
        epoch_1=2016.0,
        pm_ra_column_1="pmra",
        pm_dec_column_1="pmdec",
        parallax_column_1="parallax",
        ra_column_2="RAJ2000",
        dec_column_2="DEJ2000",
        epoch_column_2="mjd",
        epoch_unit_2="mjd",
        observer_2="earth",
    )
    assert out.height == gaia.height
    assert (out["source_id"] == out["designation"]).all()


def test_pairwise_epochs_are_two_catalogue_only():
    cm = CrossMatch()
    frames = [pl.DataFrame({"ra": [1.0], "dec": [1.0]})] * 3
    with pytest.raises(CrossMatchError, match="pairwise_epochs"):
        cm.crossmatch_multi(frames, pairwise_epochs=True)
    with pytest.raises(CrossMatchError, match="pairwise_epochs"):
        cm.crossmatch(frames[0], frames[1], pairwise_epochs=True, engine="ray-union")


# --------------------------------------------------------------------------- #
# Epoch units on the single-target-epoch path
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("unit", ["jd", "mjd"])
def test_target_epoch_converts_the_epoch_column(unit):
    gaia, _, _ = _survey(n=30, n_fast=3)
    jyear = gaia.with_columns(pl.lit(2016.0).alias("epoch"))
    value = _jd(2016.0) - (2400000.5 if unit == "mjd" else 0.0)
    dated = gaia.with_columns(pl.lit(value).alias("epoch"))
    expected = align_to_epoch(
        jyear.lazy(), _mover(epoch=None, epoch_column="epoch"), 2000.0
    ).collect()
    got = align_to_epoch(
        dated.lazy(), _mover(epoch=None, epoch_column="epoch", epoch_unit=unit), 2000.0
    ).collect()
    np.testing.assert_allclose(got["ra"].to_numpy(), expected["ra"].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(got["dec"].to_numpy(), expected["dec"].to_numpy(), atol=1e-12)


def test_observation_inventory_converts_epochs():
    from xmatcher.releases.observations import source_inventory

    frame = pl.DataFrame(
        {"designation": ["a"], "RAJ2000": [1.0], "DEJ2000": [2.0], "jdate": [J2000]}
    )
    source = _fixed(frame, release_namespace="twomass")
    inventory = source_inventory(source).collect()
    assert inventory["epoch_jyear"].item() == pytest.approx(2000.0)


# --------------------------------------------------------------------------- #
# Rows without proper motion
# --------------------------------------------------------------------------- #
def _with_gaps(n=6):
    gaia, _, _ = _survey(n=n, n_fast=0)
    return gaia.with_columns(
        pl.when(pl.col("source_id") < 2).then(None).otherwise(pl.col("pmra")).alias("pmra"),
        pl.when(pl.col("source_id") < 2).then(None).otherwise(pl.col("pmdec")).alias("pmdec"),
        pl.lit(0.2).alias("ra_error"),
        pl.lit(0.2).alias("dec_error"),
    )


def test_target_epoch_notes_that_the_earth_observer_needs_pairwise_epochs(caplog):
    gaia, twomass, _ = _survey(n=10, n_fast=0)
    with caplog.at_level(logging.INFO, logger="xmatcher.matchers"):
        sky_match(
            _mover(),
            _fixed(),
            gaia.lazy(),
            twomass.lazy(),
            MatchSpec(radius_arcsec=1.0, target_epoch=2000.0),
            engine="fast",
        ).collect()
    assert "annual parallax is applied only with pairwise_epochs" in caplog.text


def test_target_epoch_reports_rows_without_motion(caplog):
    gaia = _with_gaps()
    with caplog.at_level(logging.INFO, logger="xmatcher.alignment"):
        align_to_epoch(gaia.lazy(), _mover(), 2000.0).collect()
    assert "2 of 6 rows have no proper motion" in caplog.text
    assert "WARNING" in [r.levelname for r in caplog.records if "no proper motion" in r.message]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="xmatcher.alignment"):
        align_to_epoch(gaia.lazy(), _mover(), 2000.0, pm_prior=True).collect()
    levels = {r.levelname for r in caplog.records if "no proper motion" in r.message}
    assert levels == {"INFO"}


def test_drift_prior_inflates_only_rows_without_motion():
    gaia = _with_gaps()
    out = align_to_epoch(gaia.lazy(), _mover(), 2000.0, pm_prior=True).collect()
    drift = out[_PM_DRIFT_COLUMN].to_numpy()
    assert np.all(drift[:2] > 0.0) and np.all(drift[2:] == 0.0)
    assert out["ra"][:2].to_list() == gaia["ra"][:2].to_list()  # kept, not moved
    complete = gaia.filter(pl.col("source_id") >= 2)
    unchanged = align_to_epoch(complete.lazy(), _mover(), 2000.0, pm_prior=True).collect()
    assert _PM_DRIFT_COLUMN not in unchanged.columns


def test_skyerr_alignment_gives_rows_without_motion_the_drift_prior(monkeypatch):
    from xmatcher import alignment

    monkeypatch.setattr(alignment, "_galactic_latitude", lambda ra, dec: np.zeros(len(ra)))
    gaia = _with_gaps(4).with_columns(pl.lit(0.0).alias("pmra"), pl.lit(0.0).alias("pmdec"))
    gaia = gaia.with_columns(
        pl.when(pl.col("source_id") == 0).then(None).otherwise(pl.col("pmra")).alias("pmra")
    )
    source = _mover(ra_err_column="ra_error", dec_err_column="dec_error", parallax_column=None)
    with pytest.raises(CrossMatchError, match=r"\(1 rows have none\); set pm_prior"):
        align_to_epoch(
            gaia.lazy(), source, 1916.0, match_method="scaled-positional-errors"
        ).collect()
    aligned = align_to_epoch(
        gaia.lazy().drop("parallax"),
        source,
        1916.0,
        pm_prior=True,
    ).collect()
    assert aligned["ra"].to_list() == gaia["ra"].to_list()  # zero motion, NaN row kept


def test_skyerr_drift_prior_matches_the_documented_radial_rms(monkeypatch):
    from xmatcher import alignment

    monkeypatch.setattr(alignment, "_galactic_latitude", lambda ra, dec: np.zeros(len(ra)))
    frame = pl.DataFrame(
        {
            "source_id": [0],
            "ra": [10.0],
            "dec": [0.0],
            "pmra": [None],
            "pmdec": [None],
            "ra_error": [3.0],
            "dec_error": [4.0],
        },
        schema_overrides={"pmra": pl.Float64, "pmdec": pl.Float64},
    )
    source = _mover(
        epoch=1900.0, parallax_column=None, ra_err_column="ra_error", dec_err_column="dec_error"
    )
    evaluated = align_to_epoch(
        frame.lazy(), source, 2000.0, match_method="scaled-positional-errors", pm_prior=True
    ).collect()
    # 5 arcsec radial RMS plus 10 mas/yr over 100 years, in quadrature.
    assert evaluated["_xmatcher_epoch_sigma"].item() == pytest.approx(np.sqrt(26))


@pytest.mark.parametrize("missing", [-999.0, None, float("nan")])
def test_a_missing_error_is_no_error_at_the_target_epoch(missing):
    # A -999 error was squared: the row matched a source 60 arcsec away.
    left = pl.DataFrame(
        {"id": [0, 1], "ra": [10.0, 20.0], "dec": [0.0, 0.0], "e": [0.1, missing]},
        schema_overrides={"e": pl.Float64},
    )
    right = pl.DataFrame(
        {"rid": [0, 1], "ra": [10.0, 20.0], "dec": [0.2 / 3600, 60.0 / 3600], "e": [0.1, 0.1]}
    )

    def match(default, target_epoch):
        first, second = (
            CatalogueSource(
                name=name,
                is_local=True,
                ra_column="ra",
                dec_column="dec",
                ra_err_column="e",
                dec_err_column="e",
                epoch=2000.0,
                default_pos_error_arcsec=error,
            )
            for name, error in (("first", default), ("second", None))
        )
        spec = MatchSpec(
            match_method="scaled-positional-errors", radius_arcsec=100.0, target_epoch=target_epoch
        )
        out = sky_match(first, second, left.lazy(), right.lazy(), spec).collect()
        return out.select("id", "rid").rows()

    assert match(0.1, 2000.0) == match(0.1, None) == [(0, 0)]
    for target_epoch in (2000.0, None):
        with pytest.raises(CrossMatchError, match="positional.(uncertainty|error)"):
            match(None, target_epoch)


def test_dated_catalogue_without_motion_aligns_at_its_nominal_epoch(monkeypatch):
    # 2MASS dates every row but is nominally J2000.0: a scaled-positional-errors match at J2000.0
    # keeps it as before; the drift prior uses each row's own date.
    from xmatcher import alignment
    from xmatcher.out_of_core import _required_columns
    from xmatcher.request import SideOverrides

    monkeypatch.setattr(alignment, "_galactic_latitude", lambda ra, dec: np.zeros(len(ra)))
    frame = pl.DataFrame(
        {
            "designation": ["a", "b"],
            "RAJ2000": [10.0, 11.0],
            "DEJ2000": [0.0, 1.0],
            "e_pos": [0.1, 0.1],
            "jdate": _jd([1998.0, 2000.0]),
        }
    )
    source = _fixed(ra_err_column="e_pos", dec_err_column="e_pos")
    sigma = "_xmatcher_epoch_sigma"
    kept = align_to_epoch(
        frame.lazy(), source, 2000.0, match_method="scaled-positional-errors"
    ).collect()
    assert kept["RAJ2000"].to_list() == [10.0, 11.0]
    with pytest.raises(CrossMatchError, match="needs finite proper motion"):
        align_to_epoch(
            frame.lazy(), source, 2016.0, match_method="scaled-positional-errors"
        ).collect()
    prior = align_to_epoch(
        frame.lazy(), source, 2000.0, match_method="scaled-positional-errors", pm_prior=True
    ).collect()
    assert prior[sigma][0] > kept[sigma][0]  # 1998: two years of drift
    assert prior[sigma][1] == pytest.approx(kept[sigma][1])  # observed at J2000.0
    spec = MatchSpec(
        match_method="scaled-positional-errors", radius_arcsec=1.0, target_epoch=2000.0
    )
    names = ["designation", "RAJ2000", "DEJ2000", "e_pos"]
    assert _required_columns(names, source, SideOverrides(), spec, side=1) == names


# --------------------------------------------------------------------------- #
# fill_missing_motion
# --------------------------------------------------------------------------- #
def test_fill_missing_motion_copies_the_companion_solution():
    frame = pl.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "pmra": [1.0, None, float("nan"), None],
            "pmdec": [2.0, None, 5.0, None],
            "parallax": [0.5, None, 0.7, 9.0],
            "g": [10.0, 11.0, 12.0, 13.0],
        },
        schema_overrides={"pmra": pl.Float32},
    )
    companion = pl.DataFrame(
        {
            "source_id": [2, 3, 4, 1],
            "pmra": [10.0, 20.0, None, 99.0],
            "pmdec": [11.0, 21.0, 31.0, 99.0],
            "parallax": [12.0, 22.0, 32.0, 99.0],
        }
    )
    out = fill_missing_motion(frame, companion)
    assert out.columns == [*frame.columns, "motion_filled"]
    assert out.schema["pmra"] == pl.Float32
    assert out["motion_filled"].to_list() == [False, True, True, False]
    assert out["pmra"].to_list()[:3] == [1.0, 10.0, 20.0]
    assert out["pmdec"].to_list() == [2.0, 11.0, 21.0, None]
    assert out["parallax"].to_list() == [0.5, 12.0, 22.0, 9.0]
    lazy = fill_missing_motion(frame.lazy(), companion.lazy(), flag=None)
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect().drop("pmra").equals(out.drop("pmra", "motion_filled"))


def test_fill_missing_motion_ignores_companion_rows_without_a_key():
    frame = pl.DataFrame(
        {"source_id": [1], "pmra": [None], "pmdec": [None], "parallax": [1.0]},
        schema_overrides={"pmra": pl.Float64, "pmdec": pl.Float64},
    )
    companion = pl.DataFrame(
        {
            "source_id": [None, None, 1],
            "pmra": [5.0, 6.0, 7.0],
            "pmdec": [5.0, 6.0, 8.0],
            "parallax": [5.0, 6.0, 9.0],
        }
    )
    out = fill_missing_motion(frame, companion)
    assert out.select("pmra", "pmdec", "parallax", "motion_filled").row(0) == (7.0, 8.0, 9.0, True)


def test_fill_missing_motion_rejects_ambiguous_or_incomplete_inputs():
    frame = pl.DataFrame({"source_id": [1], "pmra": [None], "pmdec": [None], "parallax": [1.0]})
    twice = pl.DataFrame(
        {"source_id": [1, 1], "pmra": [1.0, 2.0], "pmdec": [1.0, 2.0], "parallax": [1.0, 2.0]}
    )
    with pytest.raises(CrossMatchError, match="several rows"):
        fill_missing_motion(frame, twice)
    with pytest.raises(CrossMatchError, match="companion has no column"):
        fill_missing_motion(frame, twice.drop("parallax"))
    with pytest.raises(CrossMatchError, match="already has"):
        fill_missing_motion(frame.with_columns(pl.lit(True).alias("motion_filled")), twice)
    with pytest.raises(ValueError, match="proper-motion columns first"):
        fill_missing_motion(frame, twice, columns=("pmra",))


def test_fill_missing_motion_never_confuses_ids_of_unlike_types():
    big = 2**60
    motion = {"pmra": [1.0, 2.0], "pmdec": [1.0, 2.0], "parallax": [1.0, 2.0]}
    lacking = {
        name: pl.Series([None, None], dtype=pl.Float64) for name in ("pmra", "pmdec", "parallax")
    }
    ids = pl.DataFrame({"source_id": [big, big + 1], **lacking})
    companion = pl.DataFrame({"source_id": [big + 1, big + 2], **motion})
    # As floats the companion's IDs are both the ID of the first row: it was doubled, or took
    # the motion of another star.
    as_float = pl.col("source_id").cast(pl.Float64)
    for frame, other in ((ids.with_columns(as_float), companion), (ids, companion[:1])):
        if frame is ids:
            other = other.with_columns(as_float)
        with pytest.raises(CrossMatchError, match="keys cannot be compared"):
            fill_missing_motion(frame, other)
    # Integers of any width compare, and one beyond the frame's type matches nothing.
    small = ids.with_columns(pl.Series("source_id", [1, 2], dtype=pl.Int32))
    other = companion.with_columns(pl.Series("source_id", [2, big]))
    filled = fill_missing_motion(small, other)
    assert filled["pmra"].to_list() == [None, 1.0]
    assert filled.schema["source_id"] == pl.Int32


def test_fill_missing_motion_fills_columns_of_nulls_alone():
    frame = pl.DataFrame({"source_id": [1], "pmra": [None], "pmdec": [None], "parallax": [None]})
    other = pl.DataFrame({"source_id": [1], "pmra": [1.5], "pmdec": [2.5], "parallax": [3.5]})
    assert fill_missing_motion(frame, other).rows() == [(1, 1.5, 2.5, 3.5, True)]


def test_filled_motion_moves_rows_at_target_epoch():
    gaia = _with_gaps()
    companion = _survey(n=6, n_fast=0)[0].select("source_id", "pmra", "pmdec", "parallax")
    filled = fill_missing_motion(gaia, companion)
    moved = align_to_epoch(filled.lazy(), _mover(), 2000.0).collect()
    full = align_to_epoch(_survey(n=6, n_fast=0)[0].lazy(), _mover(), 2000.0).collect()
    np.testing.assert_allclose(moved["ra"].to_numpy(), full["ra"].to_numpy())


# --------------------------------------------------------------------------- #
# Registry, configuration and CLI
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "name, epoch, column, unit, observer",
    [
        ("twomass_psc", 2000.0, "JD", "jd", "earth"),
        ("ps1_dr1", 2012.0, "Epoch", "mjd", "barycentric"),
        ("sdss", 2004.5, "MJD", "mjd", "barycentric"),
        ("sdss_dr16_hats", 2004.5, "rMJD", "mjd", "barycentric"),
        ("catwise_2020", 2015.4, None, "jyear", "barycentric"),
        ("catwise2020_hats", 2015.4, None, "jyear", "barycentric"),
    ],
)
def test_registry_dates_of_the_imaging_surveys(name, epoch, column, unit, observer):
    source = CatalogueResolver().resolve_source(name)
    assert (source.epoch, source.epoch_column) == (epoch, column)
    assert (source.epoch_unit, source.observer) == (unit, observer)
    assert column is None or column in (source.default_columns or [])
    # CatWISE has its motions in arcsec/yr, which a match does not read.
    assert ("catwise" in name) <= (source.pm_ra_column is None)


def test_registry_dates_each_twomass_row():
    source = CatalogueResolver().resolve_source("twomass_psc_hats")
    assert (source.epoch_column, source.epoch_unit, source.observer) == ("jdate", "jd", "earth")
    assert "jdate" in (source.default_columns or [])
    # A user's own epoch column is in Julian years unless they say otherwise;
    # naming the registry's own column keeps the registry's unit.
    own = CatalogueResolver().resolve_source("twomass_psc_hats", {"epoch_column": "my_epoch"})
    assert (own.epoch_column, own.epoch_unit) == ("my_epoch", "jyear")
    same = CatalogueResolver().resolve_source("twomass_psc_hats", {"epoch_column": "jdate"})
    assert (same.epoch_column, same.epoch_unit) == ("jdate", "jd")
    mjd = CatalogueResolver().resolve_source(
        "twomass_psc_hats", {"epoch_column": "mjd", "epoch_unit": "mjd"}
    )
    assert (mjd.epoch_column, mjd.epoch_unit) == ("mjd", "mjd")


def test_julian_dates_read_as_julian_years_are_rejected():
    from xmatcher.astro_utils import check_jyear_epochs

    check_jyear_epochs([1997.5, 2016.0, float("nan")], name="ok", unit="jyear")
    with pytest.raises(CrossMatchError, match="Modified Julian Dates"):
        check_jyear_epochs([51000.0, 51500.0], name="m", unit="jyear")
    with pytest.raises(CrossMatchError, match="1 epochs outside"):
        check_jyear_epochs([2000.0, 12.0], name="x", unit="jyear")
    gaia, twomass, _ = _survey(n=8, n_fast=0)
    as_years = _mover(epoch=None, epoch_column="jdate")
    with pytest.raises(CrossMatchError, match='set epoch_unit="jd"'):
        align_to_epoch(gaia.with_columns(twomass["jdate"]).lazy(), as_years, 2000.0)
    with pytest.raises(CrossMatchError, match='set epoch_unit="jd"'):
        align_to_epoch(
            gaia.with_columns(twomass["jdate"]).lazy(),
            as_years,
            2000.0,
            match_method="scaled-positional-errors",
        )


def test_config_rejects_unknown_epoch_unit_or_observer(tmp_path):
    import yaml

    from xmatcher.user_config import bundled_config_path

    config = yaml.safe_load(bundled_config_path().read_text())
    config["catalogues"]["twomass_psc"]["epoch_unit"] = "days"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="epoch_unit"):
        CrossMatch(str(path))
    config["catalogues"]["twomass_psc"]["epoch_unit"] = "jd"
    config["catalogues"]["twomass_psc"]["observer"] = "moon"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match="observer"):
        CrossMatch(str(path))


def test_cli_builds_pairwise_epoch_parameters():
    from xmatcher.cli.match import build_params, parse_args

    params = build_params(
        *parse_args(
            [
                "gaia.parquet",
                "twomass.parquet",
                "--pairwise-epochs",
                "--epoch-column-2",
                "jdate",
                "--epoch-unit-2",
                "jd",
                "--observer-2",
                "earth",
            ]
        )
    )
    assert params["pairwise_epochs"] is True
    assert (params["epoch_column_2"], params["epoch_unit_2"], params["observer_2"]) == (
        "jdate",
        "jd",
        "earth",
    )


def test_pairwise_epochs_date_undated_mover_rows_at_the_catalogue_epoch(caplog):
    # A mover row without an epoch is dated by the catalogue epoch, as on the
    # fixed side; a NaN epoch used to leave it at its reference position.
    when = 2000.0
    ra, dec, pmra = 150.0, 20.0, 1000.0
    obs_ra, obs_dec = propagate_proper_motion(
        np.array([ra]),
        np.array([dec]),
        np.array([pmra]),
        np.array([0.0]),
        np.array([2016.0]),
        [when],
    )
    gaia = pl.DataFrame(
        {
            "source_id": [0],
            "ra": [ra],
            "dec": [dec],
            "pmra": [pmra],
            "pmdec": [0.0],
            "parallax": [0.0],
            "ep": pl.Series([None], dtype=pl.Float64),
        }
    )
    twomass = pl.DataFrame(
        {"designation": [0], "RAJ2000": obs_ra, "DEJ2000": obs_dec, "jdate": _jd([when])}
    )
    spec = MatchSpec(radius_arcsec=0.5, pairwise_epochs=True)
    with caplog.at_level(logging.INFO, logger="xmatcher.matchers"):
        out = sky_match(
            _mover(epoch_column="ep"),
            _fixed(observer="barycentric"),
            gaia.lazy(),
            twomass.lazy(),
            spec,
        ).collect()
    assert "1 of 1 rows of 'gaia' have no epoch" in caplog.text
    assert out.height == 1
    assert out[SEP_COLUMN][0] < 1e-3


def test_pairwise_epochs_reject_undated_mover_rows_without_a_catalogue_epoch():
    gaia = pl.DataFrame(
        {
            "source_id": [0],
            "ra": [150.0],
            "dec": [20.0],
            "pmra": [1000.0],
            "pmdec": [0.0],
            "parallax": [0.0],
            "ep": pl.Series([None], dtype=pl.Float64),
        }
    )
    twomass = pl.DataFrame(
        {"designation": [0], "RAJ2000": [150.0], "DEJ2000": [20.0], "jdate": _jd([2000.0])}
    )
    with pytest.raises(CrossMatchError, match="missing epoch"):
        sky_match(
            _mover(epoch_column="ep", epoch=None),
            _fixed(observer="barycentric"),
            gaia.lazy(),
            twomass.lazy(),
            MatchSpec(radius_arcsec=0.5, pairwise_epochs=True),
        ).collect()
