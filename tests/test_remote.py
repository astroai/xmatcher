"""Remote backends exercised with mocks (no network access)."""

import re
import sys
import types
from pathlib import Path

import astropy.units as u
import numpy as np
import polars as pl
import pytest
from astropy.coordinates import SkyCoord

from xmatcher import CatalogueResolver, CrossMatch
from xmatcher.discovery import guess_endpoint, looks_like_table_id
from xmatcher.exceptions import ArchiveUnreachableError, CrossMatchError, InputError
from xmatcher.matchers import MatchSpec, sky_match
from xmatcher.request import MatchRequest
from xmatcher.sources import CatalogueSource


@pytest.fixture
def cm():
    return CrossMatch()


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    """Pin the durable cache root to an empty temp dir.

    The pairwise cone-download path now serves from a mirrored HATS copy
    when one exists; without this fixture a mirror on the developer's
    machine (~/.cache/xmatcher) would silently divert the mocked-download
    tests.
    """
    monkeypatch.setenv("XMATCHER_CACHE_ROOT", str(tmp_path / "cache"))


def test_local_vs_remote_tap_downloads_then_matches(cm, monkeypatch):
    """A local frame vs a TAP catalogue: download is mocked, match runs locally."""
    import xmatcher.remote_tap as rt

    def fake_download(src, **kwargs):
        # Returns rows near the local source so a match is found.
        return pl.DataFrame({"ra": [10.00005], "dec": [5.00005], "source_id": [999]})

    monkeypatch.setattr(rt, "download_from_tap", fake_download)

    local = pl.DataFrame({"ra": [10.0], "dec": [5.0], "my_id": [1]})
    out = cm.crossmatch(local, "gaia_esa", radius_arcsec=1.0)
    assert out.height == 1
    assert "source_id" in out.columns


def test_local_vs_remote_forwards_correct_side_columns(cm, monkeypatch):
    """columns_2 (remote is side 2) must reach the download, not columns_1."""
    import xmatcher.remote_tap as rt

    captured = {}

    def fake_download(src, **kwargs):
        captured["columns"] = kwargs.get("columns")
        return pl.DataFrame({"ra": [10.00005], "dec": [5.00005], "source_id": [1]})

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    local = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    cm.crossmatch(local, "gaia_esa", radius_arcsec=1.0, columns_2=["ra", "dec", "source_id"])
    assert captured["columns"] == ["ra", "dec", "source_id"]


def test_target_epoch_forces_remote_space_motion_columns(cm, monkeypatch):
    import xmatcher.remote_tap as rt

    captured = {}

    def fake_download(src, **kwargs):
        captured["columns"] = kwargs.get("columns")
        return pl.DataFrame()

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    src = cm.catalogues.resolve_source("gaia_esa")
    req = MatchRequest(
        "gaia_esa",
        "gaia_esa",
        spec=MatchSpec(target_epoch=2025.0),
        cone_ra_deg=10.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.01,
    )

    cm._download_remote(src, req, side=1, columns=["source_id"])

    assert set(captured["columns"]) == {
        "source_id",
        "ra",
        "dec",
        "pmra",
        "pmdec",
        "ref_epoch",
        "parallax",
        "radial_velocity",
    }


def test_target_epoch_skyellipse_forces_remote_astrometric_covariance(cm, monkeypatch):
    import xmatcher.remote_tap as rt

    captured = {}

    def fake_download(src, **kwargs):
        captured["columns"] = kwargs.get("columns")
        return pl.DataFrame()

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    src = cm.catalogues.resolve_source("gaia_esa")
    req = MatchRequest(
        "gaia_esa",
        "gaia_esa",
        spec=MatchSpec(target_epoch=2025.0, match_method="error-ellipse"),
        cone_ra_deg=10.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.01,
    )

    cm._download_remote(src, req, side=1, columns=["source_id"])

    assert src.astrometric_covariance_columns is not None
    assert set(src.astrometric_covariance_columns.values()).issubset(captured["columns"])
    assert {"ra", "dec", "pmra", "pmdec", "parallax", "radial_velocity"}.issubset(
        captured["columns"]
    )


_GAIA_MOTION = pl.DataFrame(
    {
        "ra": [10.0],
        "dec": [5.0],
        "pmra": [100.0],
        "pmdec": [0.0],
        "ref_epoch": [2016.0],
        "parallax": [1.0],
        "radial_velocity": [0.0],
    }
)


def test_target_epoch_bypasses_unpropagated_tap_self_join(cm, monkeypatch):
    import xmatcher.remote_tap as rt

    req = MatchRequest(
        "gaia_esa",
        "gaia_esa",
        spec=MatchSpec(target_epoch=2025.0),
        cone_ra_deg=10.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.01,
    )
    downloads = []

    def fail_self_join(*args, **kwargs):
        raise AssertionError("target-epoch matching must not use server-side coordinates")

    def fake_download(src, req, **kwargs):
        downloads.append(src.name)
        return _GAIA_MOTION

    monkeypatch.setattr(rt, "tap_self_join", fail_self_join)
    monkeypatch.setattr(cm, "_download_remote", fake_download)

    result = cm.crossmatch_request(req)

    assert result["sep_arcsec"].to_list() == [0.0]
    assert downloads == ["gaia_esa", "gaia_esa"]


def test_target_epoch_bypasses_unpropagated_cds_xmatch(cm, monkeypatch):
    import xmatcher.remote_cds as rc

    remote = cm.catalogues.resolve_source("gaia_cds")
    row = (10.0, 5.0, 0.0, 0.0, 1.0, 0.0)
    request = MatchRequest(
        pl.DataFrame({"ra": [10.0], "dec": [5.0]}),
        "gaia_cds",
        spec=MatchSpec(target_epoch=2025.0),
        cone_ra_deg=10.0,
        cone_dec_deg=5.0,
        cone_radius_deg=0.01,
    )
    downloads = []

    def fail_cds_xmatch(*args, **kwargs):
        raise AssertionError("target-epoch matching must not use server-side coordinates")

    def fake_download(src, req, **kwargs):
        downloads.append(src.name)
        columns = [
            remote.ra_column,
            remote.dec_column,
            remote.pm_ra_column,
            remote.pm_dec_column,
            remote.parallax_column,
            remote.radial_velocity_column,
        ]
        return pl.DataFrame({name: [value] for name, value in zip(columns, row, strict=True)})

    monkeypatch.setattr(rc, "cds_xmatch_local_remote", fail_cds_xmatch)
    monkeypatch.setattr(cm, "_download_remote", fake_download)

    result = cm.crossmatch_request(request)

    assert result["sep_arcsec"].to_list() == [0.0]
    assert downloads == ["gaia_dr3_cds"]


def test_one_release_has_one_epoch_in_every_entry():
    """Some entries gave the equinox, J2000, as the epoch of surveys observed years later:
    ``pairwise_epochs`` moved Gaia stars to where they were in 2000."""
    config = CatalogueResolver().catalogues_config
    for names in (
        ("des_dr2", "des_y6_gold"),
        ("vhs_dr5", "vhs_dr5_hats"),
        ("vhs_dr7",),
        ("galex_ais", "galex_gr67_hats", "galex_guvcat_ais"),
        ("delve",),
        ("delve3", "delve_dr3_gold"),
        ("hsc_pdr3_hats", *(f"hsc_pdr3_forced_{band}" for band in "grizy")),
        ("legacy_dr11", "ls_dr11_sweep"),
        ("splus", "splus_dr4_hats", "splus_dr4_dual"),
        ("uhs_dr3", "uhs_dr3_hats"),
        ("ukidss_las", "ukidss_dr11_las"),
        ("ukidss_dr11_gcs",),
        ("ukidss_gps",),
        ("skymapper", "skymapper_dr4_hats"),
        ("allwise", "allwise_hats"),
        ("ps1_otmo", "ps1_dr2_hats"),
        ("sdss", "sdss_dr16_hats", "sdss_dr16_photoprimary"),
    ):
        assert len({config[name]["epoch"] for name in names}) == 1, names
        assert config[names[0]]["epoch"] != 2000.0


def test_download_remote_requires_region_when_no_local(cm):
    from xmatcher.exceptions import CrossMatchError

    src = cm.catalogues.resolve_source("gaia_esa")
    req = MatchRequest("gaia", "gaia")  # no ra/dec/radius set
    with pytest.raises(CrossMatchError):
        cm._download_remote(src, req, side=1)  # no ra/dec/radius and no local extent


def test_datalab_cone_box_is_a_conservative_spherical_bound():
    from xmatcher.remote_tap import _cone_predicate

    # Independent spherical geometry check: this source is inside the 1 deg
    # cone despite being 180 deg away in RA because the cone reaches the pole.
    centre = SkyCoord(0.0 * u.deg, 89.9 * u.deg, frame="icrs")
    near_pole = SkyCoord(180.0 * u.deg, 89.5 * u.deg, frame="icrs")
    assert centre.separation(near_pole).deg < 1.0
    pole_query = _cone_predicate('"ra"', '"dec"', 0.0, 89.9, 1.0, box=True)
    assert 't."ra"' not in pole_query
    assert 't."dec" BETWEEN 88.9 AND 90.0' in pole_query

    # Sample the boundary with Astropy, independently checking the exact
    # tangent-meridian longitude bound for a cap that does not reach a pole.
    centre = SkyCoord(10.0 * u.deg, 60.0 * u.deg, frame="icrs")
    bearings = np.linspace(0.0, 360.0, 3601) * u.deg
    boundary = centre.directional_offset_by(bearings, 20.0 * u.deg)
    offsets = (boundary.ra.deg - centre.ra.deg + 180.0) % 360.0 - 180.0
    max_offset = float(np.max(np.abs(offsets)))
    tangent_bound = np.degrees(np.arcsin(np.sin(np.radians(20.0)) / np.cos(np.radians(60.0))))
    assert max_offset <= tangent_bound + 1e-6
    box_query = _cone_predicate('"ra"', '"dec"', 10.0, 60.0, 20.0, box=True)
    limits = re.search(r'>= ([\d.]+) OR t\."ra" <= ([\d.]+)', box_query)
    assert limits is not None
    ra_lo, ra_hi = map(float, limits.groups())
    assert np.all((boundary.ra.deg >= ra_lo) | (boundary.ra.deg <= ra_hi))

    wrap_query = _cone_predicate('"ra"', '"dec"', 0.1, 0.0, 1.0, box=True)
    assert 't."ra" >= 359.1 OR t."ra" <= 1.1' in wrap_query


def test_datalab_rows_outside_the_cone_are_not_returned(cm, monkeypatch):
    """The box of the query holds more than the cone, and its corners were matched too."""
    from astropy.table import Table

    import xmatcher.remote_tap as rt

    sky = pl.DataFrame({"id": [1, 2, 3], "ra": [10.0, 10.09, 359.95], "dec": [0.0, 0.09, 0.0]})

    def answer(service, query, **kwargs):
        rows = pl.SQLContext(t=sky).execute(query.replace("s.t", "t"), eager=True)
        return Table(rows.to_dict(as_series=False))

    monkeypatch.setattr(rt, "get_tap_service", lambda *args, **kwargs: object())
    monkeypatch.setattr(rt, "execute_tap_query", answer)
    src = CatalogueSource(
        name="survey",
        is_local=False,
        access_method="tap",
        tap_url="https://datalab.noirlab.edu/tap",
        access_identifier="s.t",
        ra_column="ra",
        dec_column="dec",
        id_column="id",
    )
    found = rt.download_from_tap(src, ra=10.0, dec=0.0, radius_deg=0.1)
    assert found["id"].to_list() == [1]
    assert rt.download_from_tap(src, ra=0.0, dec=0.0, radius_deg=0.1)["id"].to_list() == [3]
    assert rt.download_from_tap(src).height == 3


@pytest.mark.parametrize(
    "region",
    [
        {"ra": 10.0},
        {"ra": "invalid", "dec": 0.0, "radius_deg": 1.0},
        {"ra": float("nan"), "dec": 0.0, "radius_deg": 1.0},
        {"ra": 10.0, "dec": 91.0, "radius_deg": 1.0},
        {"ra": 10.0, "dec": 0.0, "radius_deg": -1.0},
    ],
)
def test_tap_download_rejects_partial_or_invalid_cone_before_network(monkeypatch, region):
    import xmatcher.remote_tap as rt

    def no_network(*args, **kwargs):
        raise AssertionError("invalid cone input reached the TAP service")

    monkeypatch.setattr(rt, "get_tap_service", no_network)
    src = CatalogueSource(
        name="test",
        is_local=False,
        tap_url="https://example.invalid/tap",
        access_identifier="schema.table",
        ra_column="ra",
        dec_column="dec",
    )
    with pytest.raises(CrossMatchError, match="TAP cone search"):
        rt.download_from_tap(src, **region)


@pytest.mark.parametrize(
    "region",
    [
        {"ra": None, "dec": 0.0, "radius_arcsec": 1.0},
        {"ra": "invalid", "dec": 0.0, "radius_arcsec": 1.0},
        {"ra": 10.0, "dec": 91.0, "radius_arcsec": 1.0},
        {"ra": 10.0, "dec": 0.0, "radius_arcsec": np.inf},
        {"ra": 10.0, "dec": 0.0, "radius_arcsec": 648_001.0},
    ],
)
def test_cds_download_rejects_invalid_region_before_network(region):
    import xmatcher.remote_cds as rc

    src = CatalogueSource(
        name="viz",
        is_local=False,
        access_identifier="I/355/gaiadr3",
        access_method="cds",
    )
    with pytest.raises(CrossMatchError, match="CDS|spatial region"):
        rc.download_from_cds(src, **region)


def test_cds_download_normalizes_ra_before_query(monkeypatch):
    from astropy.table import Table

    import xmatcher.remote_cds as rc

    captured = {}

    class FakeVizier:
        def __init__(self, **kwargs):
            pass

        def query_region(self, center, *, radius, catalog):
            captured["ra"] = center.ra.deg
            captured["radius"] = radius.to_value(u.arcsec)
            captured["catalog"] = catalog
            return [Table({"source_id": [1]})]

    fake_module = types.ModuleType("astroquery.vizier")
    fake_module.Vizier = FakeVizier
    monkeypatch.setitem(sys.modules, "astroquery.vizier", fake_module)
    src = CatalogueSource(
        name="viz",
        is_local=False,
        access_identifier="I/355/gaiadr3",
        access_method="cds",
    )

    out = rc.download_from_cds(src, ra=370.0, dec=0.0, radius_arcsec=1.0)

    assert captured == {"ra": 10.0, "radius": 1.0, "catalog": "I/355/gaiadr3"}
    assert out["source_id"].to_list() == [1]


def test_tap_self_join_builds_query_and_parses(monkeypatch):
    from astropy.table import Table

    import xmatcher.remote_tap as rt

    captured = {}

    def fake_get_service(url, auth_session=None):
        return object()

    def fake_execute(service, query, maxrec=None):
        captured["query"] = query
        return Table({"ra": [10.0], "ra_2": [10.0], "sep_arcsec": [0.1]})

    monkeypatch.setattr(rt, "get_tap_service", fake_get_service)
    monkeypatch.setattr(rt, "execute_tap_query", fake_execute)

    s1 = CatalogueSource(
        name="c1",
        is_local=False,
        access_method="tap",
        ra_column="ra",
        dec_column="dec",
        tap_url="http://x/tap",
        access_identifier="t1",
        default_columns=["ra", "dec"],
    )
    s2 = CatalogueSource(
        name="c2",
        is_local=False,
        access_method="tap",
        ra_column="ra",
        dec_column="dec",
        tap_url="http://x/tap",
        access_identifier="t2",
        default_columns=["ra", "dec"],
    )
    out = rt.tap_self_join(s1, s2, MatchSpec(radius_arcsec=1.0, matches="all"))
    assert "CONTAINS" in captured["query"]
    assert 'AS "sep_arcsec"' in captured["query"]
    assert out.height == 1


def test_cds_xmatch_local_remote_rejoins_on_surrogate_id(monkeypatch):
    """CDS XMatch result is joined back to the full local rows via a surrogate id."""
    from astropy.table import Table

    import xmatcher.remote_cds as rc

    class FakeXMatch:
        def query(self, cat1, cat2, max_distance, colRA1, colDec1):
            # Echo the surrogate id for the first local row plus a remote column.
            key_col = rc._XMATCH_KEY
            return Table(
                {
                    "angDist": [0.4],
                    key_col: [0],
                    colRA1: [10.0],
                    colDec1: [5.0],
                    "remote_mag": [21.0],
                }
            )

    fake_module = types.ModuleType("astroquery.xmatch")
    fake_module.XMatch = FakeXMatch
    monkeypatch.setitem(sys.modules, "astroquery.xmatch", fake_module)

    local_src = CatalogueSource(name="loc", is_local=True, ra_column="ra", dec_column="dec")
    remote_src = CatalogueSource(
        name="viz", is_local=False, access_method="cds_xmatch", access_identifier="I/355/gaiadr3"
    )
    local = pl.DataFrame({"ra": [10.0, 80.0], "dec": [5.0, 5.0], "my_id": [101, 102]})

    out = rc.cds_xmatch_local_remote(
        local_src, remote_src, local.lazy(), MatchSpec(radius_arcsec=2.0, matches="all")
    )
    assert out.height == 1
    assert out["my_id"][0] == 101  # original local column preserved
    assert "remote_mag" in out.columns


def test_cds_xmatch_local_remote_avoids_local_surrogate_column_collision(monkeypatch):
    from astropy.table import Table

    import xmatcher.remote_cds as rc

    class FakeXMatch:
        def query(self, cat1, cat2, max_distance, colRA1, colDec1):
            key_col = next(c for c in cat1.colnames if c not in {colRA1, colDec1})
            return Table(
                {
                    "angDist": [0.4],
                    key_col: [0],
                    colRA1: [10.0],
                    colDec1: [5.0],
                    "remote_mag": [21.0],
                }
            )

    fake_module = types.ModuleType("astroquery.xmatch")
    fake_module.XMatch = FakeXMatch
    monkeypatch.setitem(sys.modules, "astroquery.xmatch", fake_module)

    local_src = CatalogueSource(name="loc", is_local=True, ra_column="ra", dec_column="dec")
    remote_src = CatalogueSource(
        name="viz", is_local=False, access_method="cds_xmatch", access_identifier="I/355/gaiadr3"
    )
    local = pl.DataFrame(
        {
            "ra": [10.0, 80.0],
            "dec": [5.0, 5.0],
            rc._XMATCH_KEY: [777, 888],
            "my_id": [101, 102],
        }
    )

    out = rc.cds_xmatch_local_remote(
        local_src, remote_src, local.lazy(), MatchSpec(radius_arcsec=2.0, matches="all")
    )

    assert out.height == 1
    assert out[rc._XMATCH_KEY][0] == 777
    assert out["my_id"][0] == 101


@pytest.mark.parametrize(
    "spec",
    [
        MatchSpec(radius_arcsec=1.0),
        MatchSpec(radius_arcsec=1.0, matches="all", match_method="scaled-positional-errors"),
        MatchSpec(radius_arcsec=1.0, matches="all", keep_rows="all-sources"),
        MatchSpec(radius_arcsec=1.0, matches="all", prior_columns=["mag"]),
        MatchSpec(radius_arcsec=1.0, matches="all", probabilistic=True),
    ],
)
def test_tap_self_join_rejects_unsupported_semantics_before_network(monkeypatch, spec):
    import xmatcher.remote_tap as rt

    def no_network(*args, **kwargs):
        raise AssertionError("unsupported TAP self-join reached the service")

    monkeypatch.setattr(rt, "get_tap_service", no_network)
    src = CatalogueSource(
        name="tap",
        is_local=False,
        tap_url="https://example.invalid/tap",
        access_identifier="schema.table",
        ra_column="ra",
        dec_column="dec",
    )
    with pytest.raises(CrossMatchError, match="tap_self_join cannot honor"):
        rt.tap_self_join(src, src, spec)


def test_cds_xmatch_rejects_unsupported_semantics_before_importing_optional_client():
    import xmatcher.remote_cds as rc

    local_src = CatalogueSource(name="local", is_local=True, ra_column="ra", dec_column="dec")
    remote_src = CatalogueSource(name="viz", is_local=False, access_identifier="I/355/gaiadr3")
    with pytest.raises(CrossMatchError, match="CDS XMatch cannot honor"):
        rc.cds_xmatch_local_remote(
            local_src,
            remote_src,
            pl.DataFrame({"ra": [1.0], "dec": [0.0]}).lazy(),
            MatchSpec(radius_arcsec=1.0),
        )


def test_tap_without_projection_selects_all_columns():
    from xmatcher.remote_tap import _select_columns, _table_ref

    assert _table_ref("gaiadr3.gaia_source") == "gaiadr3.gaia_source"
    assert _table_ref("II/349/ps1") == '"II/349/ps1"'
    assert _table_ref("J/other/Nat/567.200/table1") == '"J/other/Nat/567.200/table1"'

    src = CatalogueSource(
        name="tap",
        is_local=False,
        tap_url="https://example.invalid/tap",
        access_identifier="schema.table",
        ra_column="ra",
        dec_column="dec",
    )
    assert _select_columns(src, None) == "*"


def _write_fake_mirror(cm, tmp_path, rows):
    """Build a minimal mirrored HATS copy for ``gaia_dr3_cds`` under tmp_path cache."""
    from xmatcher.mirror import _safe_name, _version_dir

    src = cm.catalogues.resolve_source("gaia_cds")
    hats = Path(tmp_path / "cache") / f"{_safe_name(src.name)}/{_version_dir(src)}"
    part = hats / "dataset" / "Norder=0" / "Dir=2" / "Npix=0"
    part.mkdir(parents=True)
    rows.write_parquet(part / "Npix=0.parquet")
    (hats / "properties").write_text("hats_col_ra=RA_ICRS\nhats_col_dec=DE_ICRS\n")


def test_mirrored_hats_cone_serves_download_without_tap(cm, monkeypatch, tmp_path):
    """A mirrored HATS copy in the cache serves the pairwise cone download:
    no TAP call happens and rows come from the local partitions."""
    import xmatcher.remote_tap as rt

    def _no_tap(*args, **kwargs):
        raise AssertionError("mirrored cone must not hit TAP")

    monkeypatch.setattr(rt, "download_from_tap", _no_tap)
    _write_fake_mirror(
        cm,
        tmp_path,
        pl.DataFrame(
            {
                "RA_ICRS": [10.0, 10.00015, 80.0],
                "DE_ICRS": [5.0, 5.00015, -30.0],
                "Source": [1, 999, 2],
                "pmRA": [0.0, 0.0, 0.0],
                "pmDE": [0.0, 0.0, 0.0],
                "Plx": [0.0, 0.0, 0.0],
                "RV": [0.0, 0.0, 0.0],
                "Gmag": [18.0, 19.0, 20.0],
            }
        ),
    )

    local = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    out = cm.crossmatch(local, "gaia_cds", radius_arcsec=1.5)

    assert out.height == 1
    assert "Source" in out.columns  # mirror columns served, not the TAP schema
    assert out["Source"][0] == 1  # nearest mirror row, far row filtered by the cone


def test_mirrored_cone_falls_back_to_tap_when_column_missing(cm, monkeypatch, tmp_path):
    """Requested columns the mirror does not hold fall back to the live TAP."""
    import xmatcher.remote_tap as rt

    captured = {}

    def fake_download(src, **kwargs):
        captured["columns"] = kwargs.get("columns")
        row = {"RA_ICRS": 10.00005, "DE_ICRS": 5.00005, "Source": 1, "ra": 1.0, "dec": 1.0}
        return pl.DataFrame({name: [row.get(name, 0)] for name in captured["columns"]})

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    _write_fake_mirror(
        cm,
        tmp_path,
        pl.DataFrame({"RA_ICRS": [10.0], "DE_ICRS": [5.0], "Source": [1]}),
    )

    local = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    cm.crossmatch(local, "gaia_cds", radius_arcsec=1.0, columns_2=["ra", "dec", "source_id"])

    assert {"ra", "dec", "source_id", "RA_ICRS", "DE_ICRS"}.issubset(captured["columns"])


def test_tap_self_join_without_default_columns_keeps_every_column(monkeypatch):
    """Like the local engines, a side without default_columns keeps all its columns."""
    from astropy.table import Table

    import xmatcher.discovery as discovery
    import xmatcher.remote_tap as rt

    captured = {}
    schemas = {"t1": ["id", "ra", "dec", "g"], "t2": ["id", "ra", "dec", "w1"]}
    monkeypatch.setattr(
        discovery,
        "get_table_schema",
        lambda url, table, auth_session=None: {"columns_list": schemas[table]},
    )
    monkeypatch.setattr(rt, "get_tap_service", lambda url, auth_session=None: object())

    def fake_execute(service, query, maxrec=None):
        captured["query"] = query
        return Table({"id": [1], "sep_arcsec": [0.1]})

    monkeypatch.setattr(rt, "execute_tap_query", fake_execute)
    sources = [
        CatalogueSource(
            name=name,
            is_local=False,
            access_method="tap",
            ra_column="ra",
            dec_column="dec",
            tap_url="http://x/tap",
            access_identifier=name,
        )
        for name in ("t1", "t2")
    ]
    rt.tap_self_join(*sources, MatchSpec(radius_arcsec=1.0, matches="all"))
    query = captured["query"]
    for fragment in ('a."g" AS "g"', 'b."w1" AS "w1"', 'b."id" AS "id_2"', 'b."ra" AS "ra_2"'):
        assert fragment in query


def test_cds_download_retries_transient_http_errors(monkeypatch):
    import requests
    from astropy.table import Table

    import xmatcher.remote_cds as rc
    import xmatcher.tap as tap

    monkeypatch.setattr(tap, "backoff_sleep", lambda delay, attempt: None)
    created = {}
    calls = []

    class FlakyVizier:
        def __init__(self, **kwargs):
            created.update(kwargs)

        def query_region(self, center, *, radius, catalog):
            calls.append(catalog)
            if len(calls) == 1:
                raise requests.ConnectionError("reset by peer")
            return [Table({"source_id": [1]})]

    fake_module = types.ModuleType("astroquery.vizier")
    fake_module.Vizier = FlakyVizier
    monkeypatch.setitem(sys.modules, "astroquery.vizier", fake_module)
    src = CatalogueSource(
        name="viz", is_local=False, access_identifier="I/355/gaiadr3", access_method="cds"
    )
    out = rc.download_from_cds(src, ra=10.0, dec=0.0, radius_arcsec=1.0)
    assert out["source_id"].to_list() == [1]
    assert len(calls) == 2
    assert created["timeout"] == (tap.CONNECT_TIMEOUT_S, tap.READ_TIMEOUT_S)


def test_an_archive_that_is_down_names_the_other_copies(cm, monkeypatch):
    """``gaia`` is at CDS: its error says where else the registry has it."""
    import requests

    import xmatcher.tap as tap

    def no_connection(self, request, **kwargs):
        raise requests.ConnectTimeout(request=request)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", no_connection)
    monkeypatch.setattr(tap, "backoff_sleep", lambda delay, attempt: None)
    stars = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    with pytest.raises(ArchiveUnreachableError, match="use gaia_esa or gaia_noirlab") as caught:
        cm.crossmatch(stars, "gaia", radius_arcsec=1.0)
    assert caught.value.host == "tapvizier.cds.unistra.fr"


def test_a_failed_vizier_request_is_an_xmatcher_error(cm, monkeypatch):
    """It was the client library's HTTPError, which no caller expects."""
    import requests

    def gone(center):
        response = requests.Response()
        response.status_code = 404
        raise requests.HTTPError("404 Client Error: Not Found", response=response)

    src = _vizier(monkeypatch, gone)
    stars = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    with pytest.raises(CrossMatchError, match="VizieR request for 'viz' failed: 404 Client Error"):
        cm.crossmatch(stars, src, radius_arcsec=1.0)


def test_also_at_names_the_same_release_at_another_archive():
    config = CatalogueResolver().catalogues_config
    pairs = [(name, other) for name in config for other in config[name].get("also_at", [])]
    assert {("gaia_dr3_cds", "gaia_esa"), ("twomass_psc", "twomass.psc")} <= set(pairs)
    for name, other in pairs:
        if other in config:
            assert config[other]["release"] == config[name]["release"]
            assert config[other]["archive"] != config[name]["archive"]
        else:
            assert looks_like_table_id(other) and guess_endpoint(other) == "noirlab"
            assert config[name]["archive"] != "noao_datalab"


def _vizier(monkeypatch, answer):
    """A VizieR whose ``query_region`` answers ``answer(center)``, a list of tables."""

    class FakeVizier:
        def __init__(self, **kwargs):
            pass

        def query_region(self, center, *, radius, catalog):
            return answer(center)

    fake_module = types.ModuleType("astroquery.vizier")
    fake_module.Vizier = FakeVizier
    monkeypatch.setitem(sys.modules, "astroquery.vizier", fake_module)
    return CatalogueSource(
        name="viz",
        is_local=False,
        access_identifier="I/355/gaiadr3",
        access_method="cds_xmatch",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
    )


@pytest.mark.parametrize("columns", [None, ["Source"]])
@pytest.mark.parametrize("keep_rows, rows", [("matched", 0), ("all-from-1", 2)])
def test_a_vizier_region_without_rows_is_an_empty_catalogue(
    cm, monkeypatch, columns, keep_rows, rows
):
    src = _vizier(monkeypatch, lambda center: [])
    local = pl.DataFrame({"id": [1, 2], "ra": [10.0, 200.0], "dec": [5.0, 5.0]})
    out = cm.crossmatch(local, src, keep_rows=keep_rows, engine="fast", columns_2=columns)
    assert out.height == rows
    assert {"RA_ICRS", "DE_ICRS", "sep_arcsec", *(columns or [])} <= set(out.columns)


def test_vizier_cones_without_rows_do_not_hide_the_others(cm, monkeypatch):
    from astropy.table import Table

    star = Table({"RA_ICRS": [200.0], "DE_ICRS": [5.0], "Gmag": [12.5]})
    src = _vizier(monkeypatch, lambda center: [star] if center.ra.deg > 100 else [])
    local = pl.DataFrame({"id": [1, 2], "ra": [10.0, 200.0], "dec": [5.0, 5.0]})
    out = cm.crossmatch(local, src, engine="fast")
    assert out.select("id", "Gmag").rows() == [(2, 12.5)]


# ------------------------------------------------------- sharded remote cones
def _cap_deg2(radius_deg):
    return 2 * np.pi * (1 - np.cos(np.radians(radius_deg))) * (180 / np.pi) ** 2


def test_remote_regions_keep_one_cone_for_a_compact_footprint():
    from xmatcher.crossmatch import _remote_regions

    rng = np.random.default_rng(0)
    regions = _remote_regions(10 + rng.uniform(0, 0.2, 50), rng.uniform(0, 0.2, 50), 2.0)
    assert len(regions) == 1
    assert regions[0][2] < 0.2


def test_remote_regions_shard_a_sparse_all_sky_list():
    from xmatcher.crossmatch import _MAX_REMOTE_CONES, _remote_regions

    rng = np.random.default_rng(1)
    ra = rng.uniform(0, 360, 20)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, 20)))
    regions = _remote_regions(ra, dec, 5.0)
    assert 1 < len(regions) <= _MAX_REMOTE_CONES
    # The single cone was the whole sky; the shards are a small fraction of it.
    assert sum(_cap_deg2(r) for _, _, r in regions) < 0.1 * 41_253
    # Every source is inside a cone, with the match radius to spare.
    coords = SkyCoord(ra * u.deg, dec * u.deg)
    for c in coords:
        assert any(
            c.separation(SkyCoord(r0 * u.deg, d0 * u.deg)).deg + 5.0 / 3600 <= rad
            for r0, d0, rad in regions
        )


def test_sparse_local_targets_download_cones_and_match_once_each(cm, monkeypatch):
    """Two far-apart target groups: two small cones, each remote row kept once."""
    import xmatcher.remote_tap as rt

    rng = np.random.default_rng(2)
    remote = pl.DataFrame(
        {
            "ra": np.r_[10 + rng.uniform(-0.5, 0.5, 400), 200 + rng.uniform(-0.5, 0.5, 400)],
            "dec": np.r_[rng.uniform(-0.5, 0.5, 400), 40 + rng.uniform(-0.5, 0.5, 400)],
        }
    ).with_row_index("source_id")
    cones = []

    def fake_download(src, *, ra, dec, radius_deg, columns=None, **kwargs):
        cones.append(radius_deg)
        c = SkyCoord(remote["ra"].to_numpy() * u.deg, remote["dec"].to_numpy() * u.deg)
        inside = c.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg <= radius_deg
        return remote.filter(pl.Series(inside)).rename({"source_id": "SOURCE_ID"})

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    targets = remote.filter(pl.col("source_id") % 40 == 0).select(
        pl.col("source_id").alias("my_id"), "ra", "dec"
    )
    out = cm.crossmatch(targets, "gaia_esa", radius_arcsec=1.0)
    assert 2 <= len(cones) <= 4 and max(cones) < 1.0
    assert out.height == targets.height
    assert (out["my_id"] == out["SOURCE_ID"]).all()


def _serve(monkeypatch, tables):
    """Archives ``{name: rows}`` that answer cone queries, and the cones asked for."""
    import xmatcher.remote_tap as rt

    cones = []

    def fake_download(src, *, ra, dec, radius_deg, **kwargs):
        cones.append((src.name, ra, dec, radius_deg))
        rows = tables[src.name]
        sky = SkyCoord(rows["ra"].to_numpy() * u.deg, rows["dec"].to_numpy() * u.deg)
        inside = sky.separation(SkyCoord(ra * u.deg, dec * u.deg)).deg <= radius_deg
        return rows.filter(pl.Series(inside))

    monkeypatch.setattr(rt, "download_from_tap", fake_download)
    archives = [
        CatalogueSource(
            name=name,
            is_local=False,
            access_method="tap",
            tap_url=f"https://{name}.invalid/tap",
            ra_column="ra",
            dec_column="dec",
        )
        for name in tables
    ]
    return archives, cones


def _scattered_fields(rng, n=25, per=400):
    """``n`` targets over the sky, and a catalogue with their counterparts and 24' fields."""
    ra, dec, mag = np.linspace(5, 350, n), rng.uniform(-40, 40, n), rng.normal(18, 1, n)
    k = np.repeat(np.arange(n), per)
    targets = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "mag": mag})
    offset = rng.uniform(-0.2, 0.2, (2, n * per))
    field = pl.DataFrame(
        {
            "ra": np.r_[
                ra + rng.normal(0, 0.3, n) / 3600, ra[k] + offset[0] / np.cos(np.radians(dec[k]))
            ],
            "dec": np.r_[dec + rng.normal(0, 0.3, n) / 3600, dec[k] + offset[1]],
            "mag": np.r_[mag + rng.normal(0, 0.05, n), rng.normal(20, 1, n * per)],
        }
    ).with_row_index("source")
    return targets, field


@pytest.mark.parametrize(
    ("score", "options"),
    [
        ("chance_match_prob", {"diagnostics": True}),
        ("p_match", {"prior_columns": ["mag"]}),
        ("auf_prob", {"match_method": "auf"}),
        ("macauff_prob", {"match_method": "macauff", "macauff_magnitude_columns": ["mag"]}),
        ("reliability", {"match_method": "likelihood-ratio", "lr_magnitude_column": "mag"}),
    ],
)
def test_scattered_targets_score_against_the_remote_background(cm, monkeypatch, score, options):
    """The cones around scattered targets held little but their candidates, so the
    background seemed empty and chance pairs scored as certain counterparts."""
    local, remote = _scattered_fields(np.random.default_rng(3))
    (archive,), _ = _serve(monkeypatch, {"archive": remote})
    downloaded, whole = (
        cm.crossmatch(
            local,
            right,
            radius_arcsec=20.0,
            matches="all",
            default_pos_error_arcsec_1=2.0,
            default_pos_error_arcsec_2=2.0,
            **options,
        ).sort("id", "source")
        for right in (archive, remote)
    )
    assert downloaded["source"].equals(whole["source"])
    np.testing.assert_allclose(downloaded[score], whole[score], atol=0.1)


def test_an_nway_association_scores_against_the_remote_background(cm, monkeypatch):
    rng = np.random.default_rng(5)
    local, remote = _scattered_fields(rng)
    other = remote.with_columns(pl.col("dec") + rng.normal(0, 0.3, remote.height) / 3600)
    archives, _ = _serve(monkeypatch, {"first": remote, "second": other})
    errors = {f"default_pos_error_arcsec_{n}": 2.0 for n in (1, 2, 3)}
    downloaded, whole = (
        cm.nway_match([local, *others], radius_arcsec=20.0, matches="all", **errors).sort(
            "id", "source", "source_3", nulls_last=True
        )
        for others in (archives, [remote, other])
    )
    assert downloaded.height == whole.height > 2 * local.height
    # The density was 30 times too low: 3.4 in the log of the likelihood ratio.
    np.testing.assert_allclose(downloaded["log_lr"], whole["log_lr"], atol=0.5)


def test_a_source_at_the_edge_of_a_cone_keeps_its_counterpart(cm, monkeypatch):
    """Both catalogues were cut at the same circle."""
    edge = 5.0 + 0.1 - 0.2 / 3600
    left = pl.DataFrame({"source": [1, 2, 3], "ra": 10.0, "dec": [5.0, edge, 5.2]})
    right = left.with_columns(pl.col("dec") + 0.5 / 3600)
    archives, cones = _serve(monkeypatch, {"first": left, "second": right})
    region = {"cone_ra_deg": 10.0, "cone_dec_deg": 5.0, "cone_radius_deg": 0.1}
    out = cm.crossmatch(*archives, radius_arcsec=1.0, **region)
    assert out.select("source", "source_2").rows() == [(1, 1), (2, 2)]
    # A union has no catalogue whose rows the cone selects: the same cone for both.
    cones.clear()
    cm.crossmatch(*archives, radius_arcsec=1.0, keep_rows="all-sources", **region)
    assert [radius for *_, radius in cones] == [0.1, 0.1]


def test_local_ra_below_zero_matches_a_remote_catalogue(cm, monkeypatch):
    stars = pl.DataFrame({"source": [1, 2], "ra": [350.0, 350.1], "dec": [5.0, 5.0]})
    (archive,), cones = _serve(monkeypatch, {"archive": stars})
    local = stars.select("source", pl.col("ra") - 360.0, "dec")
    out = cm.crossmatch(local, archive)
    assert (out["source"] == out["source_2"]).all() and out.height == 2
    assert out["ra"].to_list() == local["ra"].to_list()
    assert cones[0][1:3] == pytest.approx((350.05, 5.0), abs=1e-3)
    with pytest.raises(CrossMatchError, match="catalogue 'catalogue 1' has 1 row.*first at row 1"):
        cm.crossmatch(local.with_columns(dec=pl.Series([5.0, -999.0])), archive)


def test_unsynced_remote_hats_input_says_how_to_get_a_copy(cm):
    remote = CatalogueSource(
        name="far_hats",
        is_local=False,
        access_method="hats",
        access_identifier="https://example.invalid/far_hats",
        ra_column="ra",
        dec_column="dec",
    )
    req = MatchRequest(cat1="a", cat2="b", spec=MatchSpec(radius_arcsec=1.0))
    local = cm.catalogues.resolve_source(pl.DataFrame({"ra": [10.0], "dec": [5.0]}))
    with pytest.raises(CrossMatchError, match="xmatcher sync far_hats.*ray-union"):
        cm._download_remote(remote, req, side=2, around=[local])


# ------------------------------------------- derived halos for remote epochs
def _cone_radii(cm, monkeypatch, spec, rows, **remote_overrides):
    """Radii of the cones downloaded around one local source at (42, 5)."""
    from xmatcher import crossmatch

    radii = []

    def fake_cone(src, columns, ra, dec, radius_deg):
        radii.append(radius_deg * 3600.0)
        return rows

    monkeypatch.setattr(crossmatch, "_try_mirrored_cone", fake_cone)
    frame = pl.DataFrame({"ra": [42.0], "dec": [5.0]})
    remote = cm.catalogues.resolve_source("gaia_esa", remote_overrides)
    local = cm.catalogues.resolve_source(frame)
    req = MatchRequest("a", "b", spec=spec)
    cm._download_remote(remote, req, side=2, around=[local])
    return radii


_GAIA_ROWS = pl.DataFrame({"ra": [42.0], "dec": [5.0], "ref_epoch": [2016.0]})


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
def test_remote_uncertainty_match_downloads_within_the_radius_ceiling(
    cm, monkeypatch, match_method
):
    spec = MatchSpec(match_method=match_method, radius_arcsec=2.0)
    assert _cone_radii(cm, monkeypatch, spec, _GAIA_ROWS) == [pytest.approx(2.0, abs=0.1)]


def test_remote_target_epoch_widens_the_region_by_the_largest_proper_motion(cm, monkeypatch):
    # Gaia (J2016, proper motions) at J2020: a row moves at most 10.4"/yr x 4 yr.
    spec = MatchSpec(radius_arcsec=1.0, target_epoch=2020.0)
    radii = _cone_radii(cm, monkeypatch, spec, _GAIA_ROWS)
    assert radii == [pytest.approx(1.0 + 10.4 * 4, abs=0.1)]


def test_remote_rows_away_from_the_declared_epoch_are_an_error(cm, monkeypatch):
    rows = _GAIA_ROWS.with_columns(pl.lit(2015.5).alias("ref_epoch"))
    spec = MatchSpec(radius_arcsec=1.0, target_epoch=2020.0)
    with pytest.raises(CrossMatchError, match="dates its rows 2015.500.*declared epoch 2016"):
        _cone_radii(cm, monkeypatch, spec, rows)


def test_remote_dating_each_row_without_an_epoch_needs_a_region(cm, monkeypatch):
    spec = MatchSpec(radius_arcsec=1.0, target_epoch=2020.0)
    with pytest.raises(CrossMatchError, match="dates each row.*explicit region"):
        _cone_radii(cm, monkeypatch, spec, _GAIA_ROWS, epoch=None)


@pytest.mark.parametrize("pairwise", [False, True])
def test_a_dated_remote_without_motions_only_matters_to_pairwise_epochs(cm, monkeypatch, pairwise):
    """SDSS dates each row and stands still: at a target epoch only the local star moves."""
    rows = pl.DataFrame({"RA_ICRS": [42.0] * 2, "DE_ICRS": [5.0] * 2, "MJD": [51075.0, 55150.0]})
    motions = {"pm_ra_column": "pmra", "pm_dec_column": "pmdec", "epoch": 2016.0}
    local = cm.catalogues.resolve_source(
        pl.DataFrame({"ra": [42.0], "dec": [5.0], "pmra": [100.0], "pmdec": [0.0]}), motions
    )
    epochs = {"pairwise_epochs": True} if pairwise else {"target_epoch": 2005.0}
    req = MatchRequest("a", "b", spec=MatchSpec(radius_arcsec=1.0, **epochs))
    radii = []

    def fake_cone(src, columns, ra, dec, radius_deg):
        radii.append(radius_deg * 3600.0)
        return rows

    monkeypatch.setattr("xmatcher.crossmatch._try_mirrored_cone", fake_cone)
    remote = cm.catalogues.resolve_source("sdss")
    if pairwise:
        with pytest.raises(CrossMatchError, match="dates its rows 1998.7.* to 2009.8"):
            cm._download_remote(remote, req, side=2, around=[local])
        return
    assert cm._download_remote(remote, req, side=2, around=[local]).height == 2
    assert radii == [pytest.approx(1.0 + 10.4 * 11, abs=0.1)]


_CATWISE_COLUMNS = pl.DataFrame(
    {
        "column_name": ["source_name", "ra", "dec", "e_ra", "e_dec", "pmra", "pmdec"],
        "unit": [None, "deg", "deg", "mas", "mas", "arcsec/yr", "arcsec/yr"],
    }
)


def test_a_table_by_its_identifier_is_read_in_the_units_of_its_archive(cm, monkeypatch):
    """CatWISE has its motions in arcsec/yr: read as mas/yr they are 1000 times too small."""
    schema = {
        "access_identifier": "II/365/catwise",
        "ra_column": "ra",
        "dec_column": "dec",
        "columns_count": _CATWISE_COLUMNS.height,
        "columns_list": _CATWISE_COLUMNS["column_name"].to_list(),
        "columns": _CATWISE_COLUMNS,
    }
    monkeypatch.setattr("xmatcher.resolver.get_table_schema", lambda *a, **k: schema)
    errors = {"ra_err_column": "e_ra", "dec_err_column": "e_dec"}
    table = cm.catalogues.source_from_table_id("II/365/catwise", endpoint="cds", overrides=errors)
    assert table.pos_err_units == "mas"
    motions = {"pm_ra_column": "pmra", "pm_dec_column": "pmdec", "epoch": 2015.4}
    remote = cm.catalogues.source_from_table_id("II/365/catwise", endpoint="cds", overrides=motions)
    frame = pl.DataFrame({"ra": [1.0], "dec": [2.0], "pmra": [0.1], "pmdec": [0.1]})
    local = cm.catalogues.resolve_source(frame)
    with pytest.raises(InputError, match="'pmra' of 'ii_365_catwise' is in arcsec / yr"):
        sky_match(remote, local, frame.lazy(), frame.lazy(), MatchSpec(radius_arcsec=1.0))


def test_a_download_whose_units_are_not_the_declared_ones_is_an_error(cm, monkeypatch):
    from astropy import units as u
    from astropy.table import Table

    import xmatcher.remote_tap as rt

    table = Table({"RA_ICRS": [1.0], "DE_ICRS": [2.0], "pmRA": [0.1], "pmDE": [0.2]})
    table["pmRA"].unit = table["pmDE"].unit = u.arcsec / u.yr
    monkeypatch.setattr(rt, "get_tap_service", lambda url, auth_session=None: object())
    monkeypatch.setattr(rt, "execute_tap_query", lambda *a, **k: table)
    plain = cm.catalogues.resolve_source("catwise_2020")
    assert rt.download_from_tap(plain).height == 1
    motions = {"pm_ra_column": "pmRA", "pm_dec_column": "pmDE"}
    with pytest.raises(InputError, match="'pmRA' of 'catwise_2020' is in arcsec / yr"):
        rt.download_from_tap(cm.catalogues.resolve_source("catwise_2020", motions))


def test_pairwise_epochs_halo_spans_the_local_row_dates():
    from xmatcher.crossmatch import _motion_halo_arcsec

    remote = CatalogueSource(
        name="gaia",
        is_local=False,
        ra_column="ra",
        dec_column="dec",
        epoch=2016.0,
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
    )
    local = CatalogueSource(
        name="mine", is_local=True, ra_column="ra", dec_column="dec", epoch_column="t"
    )
    frame = pl.DataFrame({"ra": [1.0, 2.0], "dec": [0.0, 0.0], "t": [1998.0, 2000.0]})
    spec = MatchSpec(radius_arcsec=1.0, pairwise_epochs=True)
    assert _motion_halo_arcsec(remote, local, frame.lazy(), spec) == pytest.approx(10.4 * 18 + 0.8)


def _route_cases(tmp_path):
    from xmatcher import io_utils

    frame = pl.DataFrame({"id": [1, 2], "ra": [10.0, 10.1], "dec": [5.0, 5.1]})
    tree = tmp_path / "tree.hats"
    io_utils.write_hats(frame, tree)
    left = tmp_path / "left.parquet"
    pl.DataFrame({"ra": np.linspace(10, 11, 400), "dec": np.full(400, 5.0)}).write_parquet(left)
    return [
        ("local", frame, frame, {}),
        ("spill", left, left, {"memory_budget_bytes": 1024}),
        ("hats-native", frame, str(tree), {}),
        ("local", frame, str(tree), {"id_join": True, "id_column_1": "id", "id_column_2": "id"}),
        ("cds-xmatch", frame, "xmatch", {"matches": "all"}),
        ("download", frame, "xmatch", {"matches": "all", "diagnostics": True}),
        ("download", frame, "xmatch", {"matches": "all", "columns_1": "ra,dec"}),
        ("download", frame, "xmatch", {}),  # matches="best" is not a service-side match
        ("download", frame, "gaia_cds", {"matches": "all"}),
        ("tap-self-join", "gaia_esa", "gaia_esa", {"matches": "all"}),
        ("download", "gaia_esa", "gaia_esa", {"matches": "unique"}),
        ("download", "gaia_esa", "gaia_cds", {"matches": "all"}),
    ]


def test_match_route_names_the_path_the_match_takes(cm, monkeypatch, tmp_path):
    import xmatcher.crossmatch as crossmatch
    import xmatcher.hats_native as hn
    import xmatcher.out_of_core as ooc
    import xmatcher.remote_cds as rc
    import xmatcher.remote_tap as rt

    taken: list[str] = []
    empty = pl.DataFrame({"ra": [], "dec": []}, schema={"ra": pl.Float64, "dec": pl.Float64})

    def record(route, value=None):
        def fake(*args, **kwargs):
            taken.append(route)
            return empty if value is None else value

        return fake

    monkeypatch.setattr(ooc, "match_to_output", record("spill", object()))
    monkeypatch.setattr(hn, "hats_native_crossmatch", record("hats-native"))
    monkeypatch.setattr(rc, "cds_xmatch_local_remote", record("cds-xmatch"))
    monkeypatch.setattr(rt, "tap_self_join", record("tap-self-join"))
    monkeypatch.setattr(cm, "_download_remote", record("download"))
    monkeypatch.setattr(crossmatch, "sky_match", record("local", empty.lazy()))
    monkeypatch.setattr(crossmatch, "id_join", record("local", empty.lazy()))
    # No bundled catalogue is served by CDS XMatch itself.
    xmatch = CatalogueSource(
        name="xmatch",
        is_local=False,
        access_method="cds_xmatch",
        access_identifier="I/355/gaiadr3",
        ra_column="RA_ICRS",
        dec_column="DE_ICRS",
    )
    resolve = cm.catalogues.resolve_source

    def resolve_xmatch(value, overrides, **_):
        return xmatch if isinstance(value, str) and value == "xmatch" else resolve(value, overrides)

    monkeypatch.setattr(cm.catalogues, "resolve_source", resolve_xmatch)

    for expected, cat1, cat2, params in _route_cases(tmp_path):
        req = MatchRequest.from_params(cat1, cat2, **params)
        src1 = cm.catalogues.resolve_source(req.cat1, req.side1.as_dict())
        src2 = cm.catalogues.resolve_source(req.cat2, req.side2.as_dict())
        assert cm._match_route(req, src1, src2) == expected, (cat1, cat2, params)
        taken.clear()
        cm.crossmatch_request(req)
        assert taken[0] == expected, (cat1, cat2, params, taken)
