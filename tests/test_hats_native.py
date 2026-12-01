"""HATS-native pixel matcher tests."""

from pathlib import Path

import polars as pl
import pytest

from xmatcher import CatalogueSource, CrossMatch, MatchSpec, hats_native, mirror
from xmatcher.exceptions import CrossMatchError


def _write_hats(root: Path, rows: list[dict], order: int = 0, pix: int = 0) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "properties").write_text("hats_col_ra=ra\nhats_col_dec=dec\nhats_npix_suffix=/\n")
    pix_dir = root / "dataset" / f"Norder={order}" / "Dir=0" / f"Npix={pix}"
    pix_dir.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(pix_dir / "catalog.parquet")
    return root


def test_native_hats_rejects_missing_advertised_data(tmp_path: Path) -> None:
    root = tmp_path / "broken"
    mirror._write_hats_native(
        pl.DataFrame({"id": [1], "ra": [10.0], "dec": [5.0]}),
        root,
        ra_column="ra",
        dec_column="dec",
    )
    for _, _, pixel in hats_native.list_hats_pixels(root):
        pixel.unlink()
    source = CatalogueSource(name="broken", is_local=True, path=root)
    with pytest.raises(CrossMatchError, match="missing.*partition"):
        hats_native.load_hats_all(source)


def test_list_and_load_hats_pixels(tmp_path: Path):
    root = _write_hats(
        tmp_path / "cat",
        [{"ra": 10.0, "dec": 5.0, "id": 1}, {"ra": 10.0001, "dec": 5.0001, "id": 2}],
    )
    pixels = hats_native.list_hats_pixels(root)
    assert len(pixels) == 1
    assert pixels[0][1] == 0
    src = CatalogueSource(
        name="c",
        is_local=False,
        access_method="hats",
        access_identifier=str(root),
        ra_column="ra",
        dec_column="dec",
    )
    df = hats_native.load_hats_all(src)
    assert df.height == 2


def test_hats_native_inner_match(tmp_path: Path):
    left = _write_hats(
        tmp_path / "left",
        [{"ra": 10.0, "dec": 5.0, "name": "a"}],
        pix=0,
    )
    right = _write_hats(
        tmp_path / "right",
        [{"ra": 10.0001, "dec": 5.00005, "name": "b"}],
        pix=0,
    )
    src1 = CatalogueSource(
        name="L",
        is_local=False,
        access_method="hats",
        access_identifier=str(left),
        ra_column="ra",
        dec_column="dec",
    )
    src2 = CatalogueSource(
        name="R",
        is_local=False,
        access_method="hats",
        access_identifier=str(right),
        ra_column="ra",
        dec_column="dec",
    )
    out = hats_native.hats_native_crossmatch(
        src1,
        src2,
        MatchSpec(radius_arcsec=2.0, join_type="1and2"),
        engine="fast",
    )
    assert out.height >= 1
    assert "sep_arcsec" in out.columns


def test_hats_native_torchsky_engine(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("torchsky")
    left = _write_hats(
        tmp_path / "left",
        [{"ra": 10.0, "dec": 5.0, "name": "a"}],
        pix=0,
    )
    right = _write_hats(
        tmp_path / "right",
        [{"ra": 10.0001, "dec": 5.00005, "name": "b"}],
        pix=0,
    )
    src1 = CatalogueSource(
        name="L",
        is_local=False,
        access_method="hats",
        access_identifier=str(left),
        ra_column="ra",
        dec_column="dec",
    )
    src2 = CatalogueSource(
        name="R",
        is_local=False,
        access_method="hats",
        access_identifier=str(right),
        ra_column="ra",
        dec_column="dec",
    )
    out = hats_native.hats_native_crossmatch(
        src1,
        src2,
        MatchSpec(radius_arcsec=2.0, join_type="1and2", fallback_policy="error"),
        engine="torchsky",
    )
    assert out.height >= 1
    assert "sep_arcsec" in out.columns


def test_hats_native_outer_join(tmp_path: Path):
    left = _write_hats(
        tmp_path / "left",
        [{"ra": 10.0, "dec": 5.0}, {"ra": 20.0, "dec": 5.0}],
    )
    right = _write_hats(
        tmp_path / "right",
        [{"ra": 10.0001, "dec": 5.00005}],
    )
    src1 = CatalogueSource(
        name="L",
        is_local=False,
        access_method="hats",
        access_identifier=str(left),
        ra_column="ra",
        dec_column="dec",
    )
    src2 = CatalogueSource(
        name="R",
        is_local=False,
        access_method="hats",
        access_identifier=str(right),
        ra_column="ra",
        dec_column="dec",
    )
    out = hats_native.hats_native_crossmatch(
        src1,
        src2,
        MatchSpec(radius_arcsec=2.0, join_type="1or2"),
        engine="fast",
    )
    assert out.height >= 2


def test_hats_native_requires_hats_side():
    src = CatalogueSource(name="a", is_local=True, ra_column="ra", dec_column="dec")
    with pytest.raises(CrossMatchError, match="at least one HATS"):
        hats_native.hats_native_crossmatch(
            src,
            src,
            MatchSpec(),
            engine="fast",
            local_lf1=pl.DataFrame({"ra": [0.0], "dec": [0.0]}).lazy(),
            local_lf2=pl.DataFrame({"ra": [0.0], "dec": [0.0]}).lazy(),
        )


def test_hats_native_with_local_lazyframe(tmp_path: Path):
    """HATS side crossmatched against local LazyFrame side works without boolean error."""
    hats_dir = _write_hats(
        tmp_path / "hats_left",
        [{"ra": 132.8978, "dec": 11.5756, "source_id": 101}],
        pix=0,
    )
    src_hats = CatalogueSource(
        name="hats_left",
        is_local=False,
        access_method="hats",
        access_identifier=str(hats_dir),
        ra_column="ra",
        dec_column="dec",
    )
    local_df = pl.DataFrame(
        {"RAJ2000": [132.8978, 134.0], "DEJ2000": [11.5756, 12.0], "Vmag": [16.0, 18.5]}
    )
    src_local = CatalogueSource(
        name="local_right",
        is_local=True,
        ra_column="RAJ2000",
        dec_column="DEJ2000",
        _frame=local_df.lazy(),
    )
    out = hats_native.hats_native_crossmatch(
        src_hats,
        src_local,
        MatchSpec(radius_arcsec=1.0, join_type="1and2"),
        local_lf2=local_df.lazy(),
        engine="fast",
    )
    assert out.height == 1
    assert "Vmag" in out.columns
    assert "source_id" in out.columns


def test_empty_native_hats_retains_schema_through_full_outer_match(tmp_path: Path) -> None:
    """Zero-pixel HATS keeps its metadata schema for null-extended output."""
    empty_path = tmp_path / "empty"
    empty_frame = pl.DataFrame(schema={"id": pl.Int64, "ra": pl.Float64, "dec": pl.Float64})
    mirror._write_hats_native(empty_frame, empty_path, ra_column="ra", dec_column="dec")
    empty_src = CatalogueSource(
        name="empty",
        is_local=True,
        access_method="hats",
        path=empty_path,
        ra_column="ra",
        dec_column="dec",
    )
    empty_read = hats_native.load_hats_all(empty_src)
    assert empty_read.height == 0
    assert empty_read.schema == empty_frame.schema

    nonempty_path = _write_hats(tmp_path / "nonempty", [{"id": 7, "ra": 10.0, "dec": 5.0}])
    nonempty_src = CatalogueSource(
        name="nonempty",
        is_local=True,
        access_method="hats",
        path=nonempty_path,
        ra_column="ra",
        dec_column="dec",
    )
    result = hats_native.hats_native_crossmatch(
        nonempty_src,
        empty_src,
        MatchSpec(radius_arcsec=2.0, join_type="1or2"),
        engine="fast",
    )

    assert result.height == 1
    assert {"id", "ra", "dec", "id_2", "ra_2", "dec_2"} <= set(result.columns)
    assert result["id_2"].null_count() == 1


@pytest.mark.parametrize("left_rows", [0, 1], ids=["empty-left", "all-pixels-pruned"])
def test_hats_inner_no_matches_has_the_same_schema(tmp_path: Path, left_rows: int) -> None:
    left = pl.DataFrame({"ra": [20.0], "dec": [0.0], "id": [7]})
    right = pl.DataFrame({"ra": [200.0], "dec": [0.0], "id": [9]})
    root = tmp_path / "left.hats"
    mirror._write_hats_native(left.head(left_rows), root, ra_column="ra", dec_column="dec")
    matcher = CrossMatch()

    result = matcher.crossmatch(root, right, engine="fast")
    expected = matcher.crossmatch(left.head(left_rows), right, engine="fast")

    assert result.is_empty()
    assert result.schema == expected.schema


def test_ring_hats_inner_match_with_local_frame(tmp_path: Path) -> None:
    import cdshealpix
    import numpy as np
    from astropy.coordinates import Latitude, Longitude

    order = 4
    ra, dec = 20.0, 5.0
    nested = cdshealpix.lonlat_to_healpix(
        Longitude([ra], unit="deg"), Latitude([dec], unit="deg"), order
    )
    ring = int(cdshealpix.to_ring(nested, np.uint64(order))[0])
    assert ring not in hats_native.margin_pixels(order, int(nested[0]), 1.0, [ring])
    root = _write_hats(tmp_path / "ring.hats", [{"ra": ra, "dec": dec, "id": 7}], order, ring)
    with (root / "properties").open("a") as properties:
        properties.write("hats_ordering=RING\n")

    result = CrossMatch().crossmatch(root, pl.DataFrame({"ra": [ra], "dec": [dec]}), engine="fast")

    assert result["id"].to_list() == [7]


def test_margin_pixels_includes_healpix_neighbors():
    pytest.importorskip("healpy")
    import healpy as hp

    order = 5
    nside = 2**order
    pix = 1000
    neigh = [int(n) for n in hp.get_all_neighbours(nside, pix, nest=True) if n >= 0]
    right = [pix] + neigh + [0, 1, 2, 9999]
    marg = hats_native.margin_pixels(order, pix, 1.5, right)
    assert pix in marg
    assert any(n in marg for n in neigh)
    assert 9999 not in marg


@pytest.mark.parametrize("join_type", ["1and2", "all1", "1not2", "1or2"])
def test_hats_native_ray_engine_joins(tmp_path: Path, join_type: str):
    ray = pytest.importorskip("ray")
    left = _write_hats(
        tmp_path / "left",
        [
            {"id": 1, "ra": 10.0, "dec": 5.0, "rae": 0.2, "dee": 0.2},
            {"id": 2, "ra": 25.0, "dec": 5.0, "rae": 0.2, "dee": 0.2},
        ],
        pix=0,
    )
    right = _write_hats(
        tmp_path / "right",
        [
            {"id": 10, "ra": 10.00005, "dec": 5.0, "rae": 0.2, "dee": 0.2},
            {"id": 20, "ra": 35.0, "dec": 5.0, "rae": 0.2, "dee": 0.2},
        ],
        pix=0,
    )
    src1 = CatalogueSource(
        name="L",
        is_local=False,
        access_method="hats",
        access_identifier=str(left),
        ra_column="ra",
        dec_column="dec",
        ra_err_column="rae",
        dec_err_column="dee",
    )
    src2 = CatalogueSource(
        name="R",
        is_local=False,
        access_method="hats",
        access_identifier=str(right),
        ra_column="ra",
        dec_column="dec",
        ra_err_column="rae",
        dec_err_column="dee",
    )
    spec = MatchSpec(radius_arcsec=2.0, join_type=join_type, matcher="skyerr", max_error=3.0)
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, logging_level=40)
    fast_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast")
    ray_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="ray")
    assert ray_out.height == fast_out.height
    assert set(ray_out.columns) == set(fast_out.columns)


@pytest.mark.parametrize("matcher", ["skyellipse", "lr", "ml", "auf", "macauff"])
def test_hats_native_ray_engine_matchers(tmp_path: Path, matcher: str):
    ray = pytest.importorskip("ray")
    left_rows = [
        {
            "id": i,
            "ra": 10.0 + i * 0.01,
            "dec": 5.0,
            "rae": 0.2,
            "dee": 0.2,
            "corr": 0.1,
            "mag": 18.0 + 0.1 * i,
            "color": 0.5 + 0.05 * i,
        }
        for i in range(12)
    ]
    right_rows = [
        {
            "id": 100 + i,
            "ra": 10.0 + i * 0.01 + 0.2 / 3600.0,
            "dec": 5.0,
            "rae": 0.2,
            "dee": 0.2,
            "corr": 0.1,
            "mag": 18.02 + 0.1 * i,
            "color": 0.51 + 0.05 * i,
        }
        for i in range(12)
    ]
    left = _write_hats(tmp_path / f"left_{matcher}", left_rows, pix=0)
    right = _write_hats(tmp_path / f"right_{matcher}", right_rows, pix=0)
    src1 = CatalogueSource(
        name="L",
        is_local=False,
        access_method="hats",
        access_identifier=str(left),
        ra_column="ra",
        dec_column="dec",
        ra_err_column="rae",
        dec_err_column="dee",
        corr_column="corr",
    )
    src2 = CatalogueSource(
        name="R",
        is_local=False,
        access_method="hats",
        access_identifier=str(right),
        ra_column="ra",
        dec_column="dec",
        ra_err_column="rae",
        dec_err_column="dee",
        corr_column="corr",
    )
    spec = MatchSpec(
        radius_arcsec=2.0,
        matcher=matcher,
        max_error=3.0,
        lr_magnitude_column="mag" if matcher == "lr" else None,
        ml_color_columns=["mag", "color"] if matcher == "ml" else None,
        macauff_flux_columns=["mag"] if matcher == "macauff" else None,
    )
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, logging_level=40)
    fast_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast").sort("id")
    ray_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="ray").sort("id")
    assert ray_out.height == fast_out.height == 12
    assert ray_out["id_2"].to_list() == fast_out["id_2"].to_list()
