"""HATS-native pixel matcher tests."""

from pathlib import Path

import polars as pl
import pytest

from xmatcher import CatalogueSource, CrossMatch, MatchSpec, hats_native, mirror
from xmatcher.convert import convert
from xmatcher.exceptions import CrossMatchError, InputError
from xmatcher.hats_export import scan_hats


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


def _split_tree(root: Path, index: str) -> Path:
    """One row in each order-0 pixel, with the partition list ``index`` holds."""
    mirror._write_hats_native(
        pl.DataFrame({"id": range(4), "ra": [45.0, 135.0, 225.0, 315.0], "dec": [40.0] * 4}),
        root,
        ra_column="ra",
        dec_column="dec",
        threshold=1,
    )
    assert len(hats_native.list_hats_pixels(root)) == 4
    if index != "partition_info.csv":
        info = root / "partition_info.csv"
        if index.endswith(".parquet"):
            pl.read_csv(info).write_parquet(root / index)
        info.unlink()
    return root


@pytest.mark.parametrize(
    "index", ["partition_info.csv", "dataset/partition_info.parquet", "dataset/_metadata"]
)
def test_an_incomplete_tree_is_an_error_naming_what_is_missing(tmp_path: Path, index: str) -> None:
    root = _split_tree(tmp_path / "cat", index)
    order, pix, path = hats_native.list_hats_pixels(root)[2]
    path.unlink()
    targets = pl.DataFrame({"ra": [45.0], "dec": [40.0]})
    message = f"missing files of 1 of the 4 partitions listed in {index} .Norder={order}/Npix={pix}"
    for read in (
        lambda: CrossMatch().crossmatch(root, targets, radius_arcsec=1.0),
        lambda: CrossMatch().crossmatch(targets, root, radius_arcsec=1.0),
        lambda: scan_hats(root),
        lambda: convert(root, tmp_path / "out.parquet"),
    ):
        with pytest.raises(InputError, match=message):
            read()


def test_a_partition_directory_without_one_of_its_files_is_incomplete(tmp_path: Path) -> None:
    root = _write_hats(tmp_path / "cat", [{"ra": 10.0, "dec": 5.0}])
    folder = root / "dataset" / "Norder=0" / "Dir=0" / "Npix=0"
    index = root / "partition_info.csv"
    index.write_text("Norder,Dir,Npix,Nfiles,count\n0,0,0,2,2\n0,0,7,0,0\n")
    with pytest.raises(InputError, match="missing files of 1 of the 1 partitions"):
        hats_native.list_hats_pixels(root)
    pl.DataFrame([{"ra": 11.0, "dec": 5.0}]).write_parquet(folder / "part1.parquet")
    assert [cell[:2] for cell in hats_native.list_hats_pixels(root)] == [(0, 0)]
    index.unlink()
    for file in folder.iterdir():
        file.unlink()
    with pytest.raises(InputError, match="incomplete.*Norder=0/Npix=0"):
        hats_native.list_hats_pixels(root)


def test_partitions_are_found_by_the_suffix_the_tree_declares(tmp_path: Path) -> None:
    root = _split_tree(tmp_path / "cat", "dataset/partition_info.parquet")
    for _, _, path in hats_native.list_hats_pixels(root):
        path.rename(path.with_suffix(".snappy.parquet"))
    with pytest.raises(InputError, match=r"incomplete.*such as Npix=\d+.snappy.parquet .*suffix"):
        hats_native.list_hats_pixels(root)
    (root / "dataset" / "partition_info.parquet").unlink()
    (root / "dataset" / "_metadata").unlink()
    with pytest.raises(InputError, match="4 Npix= entries that are not partitions"):
        hats_native.list_hats_pixels(root)
    props = root / "hats.properties"
    text = props.read_text()
    assert "hats_npix_suffix=.parquet" in text
    props.write_text(text.replace("suffix=.parquet", "suffix=.snappy.parquet"))
    assert len(hats_native.list_hats_pixels(root)) == 4
    assert scan_hats(root).collect().height == 4


def test_hidden_files_beside_the_data_are_not_read(tmp_path: Path) -> None:
    root = _write_hats(tmp_path / "cat", [{"ra": 10.0, "dec": 5.0}])
    folder = root / "dataset" / "Norder=0" / "Dir=0" / "Npix=0"
    (folder / "._catalog.parquet").write_bytes(b"\x00\x05\x16\x07 AppleDouble")
    (folder.parent / "._Npix=0").write_bytes(b"\x00\x05\x16\x07 AppleDouble")
    out = CrossMatch().crossmatch(root, pl.DataFrame({"ra": [10.0], "dec": [5.0]}), radius_arcsec=1)
    assert out.height == 1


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
        MatchSpec(radius_arcsec=2.0, keep_rows="matched"),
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
        MatchSpec(radius_arcsec=2.0, keep_rows="matched"),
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
        MatchSpec(radius_arcsec=2.0, keep_rows="all-sources"),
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
        MatchSpec(radius_arcsec=1.0, keep_rows="matched"),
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
        MatchSpec(radius_arcsec=2.0, keep_rows="all-sources"),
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
    match_method = CrossMatch()

    result = match_method.crossmatch(root, right, engine="fast")
    expected = match_method.crossmatch(left.head(left_rows), right, engine="fast")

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


@pytest.mark.parametrize("order", [5, 9])
def test_a_radius_of_many_pixels_is_covered_exactly(order: int) -> None:
    """The time and memory of the cover grew eightfold with each pixel of
    radius: with the ten here it did not end."""
    import numpy as np
    from cdshealpix.nested import healpix_to_lonlat
    from torchsky.sphere.healpix import max_pixel_radius

    lon, lat = healpix_to_lonlat(np.arange(12 * 4**order, dtype=np.uint64), order)
    pix, size = 7 << (2 * (order - 2)), max_pixel_radius(2**order)
    half = np.sin((lat.rad - lat.rad[pix]) / 2) ** 2
    half += np.cos(lat.rad) * np.cos(lat.rad[pix]) * np.sin((lon.rad - lon.rad[pix]) / 2) ** 2
    inside = 2.0 * np.arcsin(np.sqrt(half)) <= 12 * size
    got = hats_native._healpix_neighbors(order, pix, radius_arcsec=np.degrees(10 * size) * 3600)
    assert got == np.flatnonzero(inside).tolist()


@pytest.mark.parametrize("keep_rows", ["matched", "all-from-1", "unmatched-1", "all-sources"])
def test_hats_native_ray_engine_joins(tmp_path: Path, keep_rows: str):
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
    spec = MatchSpec(
        radius_arcsec=2.0,
        keep_rows=keep_rows,
        match_method="scaled-positional-errors",
        max_normalized_offset=3.0,
    )
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, logging_level=40)
    fast_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast")
    ray_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="ray")
    assert ray_out.height == fast_out.height
    assert set(ray_out.columns) == set(fast_out.columns)


@pytest.mark.parametrize("match_method", ["error-ellipse", "ml", "auf", "macauff"])
def test_hats_native_ray_engine_matchers(tmp_path: Path, match_method: str):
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
    left = _write_hats(tmp_path / f"left_{match_method}", left_rows, pix=0)
    right = _write_hats(tmp_path / f"right_{match_method}", right_rows, pix=0)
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
        match_method=match_method,
        max_normalized_offset=3.0,
        lr_magnitude_column="mag" if match_method == "likelihood-ratio" else None,
        ml_color_columns=["mag", "color"] if match_method == "ml" else None,
        macauff_magnitude_columns=["mag"] if match_method == "macauff" else None,
    )
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, logging_level=40)
    fast_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="fast").sort("id")
    ray_out = hats_native.hats_native_crossmatch(src1, src2, spec, engine="ray").sort("id")
    assert ray_out.height == fast_out.height == 12
    assert ray_out["id_2"].to_list() == fast_out["id_2"].to_list()


# --------------------------------------------------------------------------- #
# partitioned pixel tasks against one global match
# --------------------------------------------------------------------------- #
_ALL_JOINS = ["matched", "all-from-1", "all-from-2", "all-sources", "unmatched-1", "unmatched-2"]


def _clustered_pair(tmp_path: Path, *, moving: bool = False, seed: int = 5):
    """A left and a right HATS tree of mixed orders over a dense field.

    ``moving``: true positions at 2016.0; the left catalogue is at 2016.0,
    the right one at 1990.0, both with proper motions of up to 20"/yr (rows
    move by several pixels of the finest order)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = 1500
    core = rng.normal(0.0, 0.15, (n // 2, 2))
    halo = rng.uniform(-1.5, 1.5, (n - n // 2, 2))
    xy = np.vstack([core, halo])
    ra, dec = 150.0 + xy[:, 0], 2.0 + xy[:, 1]
    pmra = rng.uniform(-20_000, 20_000, n) if moving else np.zeros(n)
    pmdec = rng.uniform(-20_000, 20_000, n) if moving else np.zeros(n)
    left = pl.DataFrame(
        {
            "id": np.arange(n),
            "ra": ra + rng.normal(0, 0.3, n) / 3600,
            "dec": dec + rng.normal(0, 0.3, n) / 3600,
            "err": rng.uniform(0.1, 0.4, n),
            "pmra": pmra,
            "pmdec": pmdec,
        }
    )
    # A counterpart for 80% of the rows, 0-1.5" away, plus unrelated sources.
    has = rng.random(n) < 0.8
    m = int(has.sum())
    shift = 26.0 / 3.6e6  # 26 years of motion in mas/yr -> degrees
    cos_dec = np.cos(np.radians(dec[has]))
    extra = 400
    right = pl.DataFrame(
        {
            "rid": np.arange(m + extra),
            "ra": np.concatenate(
                [
                    ra[has] - pmra[has] * shift / cos_dec + rng.normal(0, 0.5, m) / 3600,
                    150.0 + rng.uniform(-1.5, 1.5, extra),
                ]
            ),
            "dec": np.concatenate(
                [
                    dec[has] - pmdec[has] * shift + rng.normal(0, 0.5, m) / 3600,
                    2.0 + rng.uniform(-1.5, 1.5, extra),
                ]
            ),
            "err": rng.uniform(0.1, 0.4, m + extra),
            "pmra": np.concatenate([pmra[has], np.zeros(extra)]),
            "pmdec": np.concatenate([pmdec[has], np.zeros(extra)]),
        }
    )
    for name, frame in (("left", left), ("right", right)):
        mirror._write_hats_native(
            frame, tmp_path / name, ra_column="ra", dec_column="dec", threshold=60, max_order=11
        )
    motion = {"pm_ra_column": "pmra", "pm_dec_column": "pmdec"} if moving else {}
    common = {
        "ra_column": "ra",
        "dec_column": "dec",
        "ra_err_column": "err",
        "dec_err_column": "err",
    }
    src1 = CatalogueSource(
        name="L",
        is_local=True,
        path=tmp_path / "left",
        access_method="hats",
        epoch=2016.0 if moving else None,
        **common,
        **motion,
    )
    src2 = CatalogueSource(
        name="R",
        is_local=True,
        path=tmp_path / "right",
        access_method="hats",
        epoch=1990.0 if moving else None,
        **common,
        **motion,
    )
    return src1, src2, right


def _global(src1, src2, spec, right_frame=None):
    """The in-memory match of the materialised catalogues (the global path)."""
    right = right_frame if right_frame is not None else hats_native.load_hats_all(src2)
    rsrc = src2 if right_frame is None else _local(src2)
    return hats_native._match_frames(
        src1, rsrc, hats_native.load_hats_all(src1), right, spec, "fast", "_2"
    )


def _local(src: CatalogueSource) -> CatalogueSource:
    from dataclasses import replace

    return replace(src, access_method=None, path=None)


def _assert_same_rows(got: pl.DataFrame, expected: pl.DataFrame) -> None:
    from polars.testing import assert_frame_equal

    assert sorted(got.columns) == sorted(expected.columns)
    assert_frame_equal(
        got.select(sorted(got.columns)),
        expected.select(sorted(expected.columns)),
        check_row_order=False,
    )


def _tasks(monkeypatch) -> list[int]:
    """Record the pixel tasks (proves the partitioned path ran)."""
    seen: list[int] = []
    real = hats_native._pixel_task_payload

    def recorded(plan, pix_id, *rest):
        seen.append(pix_id)
        return real(plan, pix_id, *rest)

    monkeypatch.setattr(hats_native, "_pixel_task_payload", recorded)
    return seen


@pytest.fixture(scope="module")
def clustered(tmp_path_factory):
    return _clustered_pair(tmp_path_factory.mktemp("clustered"))


@pytest.fixture(scope="module")
def clustered_moving(tmp_path_factory):
    return _clustered_pair(tmp_path_factory.mktemp("moving"), moving=True)


def test_clustered_trees_have_mixed_orders(clustered):
    src1, src2, _ = clustered
    for src in (src1, src2):
        assert len({order for order, _, _ in hats_native.list_hats_pixels(src.path)}) > 2


@pytest.mark.parametrize("keep_rows", _ALL_JOINS)
@pytest.mark.parametrize("matches", ["best", "all", "unique", "mutual"])
def test_mixed_order_pixel_tasks_match_the_global_match(clustered, monkeypatch, keep_rows, matches):
    """Two HATS trees of mixed orders match as pixel tasks, every join and
    find mode giving the rows of one global match."""
    src1, src2, _ = clustered
    spec = MatchSpec(radius_arcsec=2.0, matches=matches, keep_rows=keep_rows)
    expected = _global(src1, src2, spec)
    tasks = _tasks(monkeypatch)
    got = hats_native.hats_native_crossmatch(src1, src2, spec)
    assert tasks
    _assert_same_rows(got, expected)


@pytest.mark.parametrize("match_method", ["scaled-positional-errors", "error-ellipse"])
@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
def test_error_matchers_run_as_pixel_tasks(clustered, monkeypatch, match_method, keep_rows):
    """scaled-positional-errors and error-ellipse never admit a pair beyond radius_arcsec: the
    radius is their pixel margin."""
    src1, src2, _ = clustered
    spec = MatchSpec(
        radius_arcsec=2.0, match_method=match_method, max_normalized_offset=3.0, keep_rows=keep_rows
    )
    expected = _global(src1, src2, spec)
    tasks = _tasks(monkeypatch)
    got = hats_native.hats_native_crossmatch(src1, src2, spec)
    assert tasks
    _assert_same_rows(got, expected)


@pytest.mark.parametrize("keep_rows", ["matched", "all-from-1", "all-sources", "unmatched-2"])
def test_local_right_outer_joins_run_as_pixel_tasks(clustered, monkeypatch, keep_rows):
    src1, src2, right = clustered
    local = _local(src2)
    spec = MatchSpec(radius_arcsec=2.0, matches="unique", keep_rows=keep_rows)
    expected = _global(src1, src2, spec, right_frame=right)
    tasks = _tasks(monkeypatch)
    got = hats_native.hats_native_crossmatch(src1, local, spec, local_lf2=right.lazy())
    assert tasks
    _assert_same_rows(got, expected)


@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
@pytest.mark.parametrize("right_hats", [True, False], ids=["hats-right", "local-right"])
def test_target_epoch_pixel_tasks_widen_their_margin_by_the_motion(
    clustered_moving, monkeypatch, keep_rows, right_hats
):
    """At a target epoch the rows move by several pixels: each pixel's margin
    grows by its rows' largest move and the right side's (a local right
    catalogue is moved, then sharded), and the result is the global match's.
    Without the halos, pairs between HATS trees are lost."""
    src1, src2, right = clustered_moving
    if right_hats:
        args, kwargs, expected_right = (src1, src2), {}, None
    else:
        args, kwargs, expected_right = (src1, _local(src2)), {"local_lf2": right.lazy()}, right
    spec = MatchSpec(radius_arcsec=2.0, target_epoch=2000.0, keep_rows=keep_rows)
    expected = _global(src1, src2, spec, right_frame=expected_right)
    assert expected.filter(pl.col("rid").is_not_null() & pl.col("id").is_not_null()).height > 900
    tasks = _tasks(monkeypatch)
    got = hats_native.hats_native_crossmatch(*args, spec, **kwargs)
    assert tasks
    _assert_same_rows(got, expected)
    if not right_hats:
        return  # the coarse shards of this local catalogue reach far enough anyway

    monkeypatch.setattr(
        hats_native, "_pixel_halos", lambda root, pixels, *a, **k: [0.0] * len(pixels)
    )
    without = hats_native.hats_native_crossmatch(*args, spec, **kwargs)
    pairs = pl.col("rid").is_not_null() & pl.col("id").is_not_null()
    assert without.filter(pairs).height < expected.filter(pairs).height


def test_target_epoch_reads_partitions_of_differing_schemas(tmp_path):
    """Matched as published, a tree may have partitions of other number types or
    columns; the pass that measures the motions refused them."""
    n = 40
    frame = pl.DataFrame(
        {"id": range(n), "ra": [9.0 * i for i in range(n)], "dec": [0.0] * n, "pmra": [100.0] * n}
    ).with_columns(pmdec=pl.lit(0.0))
    mirror._write_hats_native(frame, tmp_path / "t", ra_column="ra", dec_column="dec", threshold=5)
    src = CatalogueSource(
        name="T",
        is_local=True,
        path=tmp_path / "t",
        access_method="hats",
        ra_column="ra",
        dec_column="dec",
        epoch=2016.0,
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
    )
    spec = MatchSpec(radius_arcsec=1.0, target_epoch=2000.0)
    expected = hats_native.hats_native_crossmatch(src, src, spec).select("id", "id_2", "sep_arcsec")
    assert expected.height == n
    changes = [
        [pl.col("pmra").cast(pl.Float32)],
        [pl.col("pmra").cast(pl.Int64)],
        [pl.lit(1).alias("extra")],
    ]
    files = [path for _, _, path in hats_native.list_hats_pixels(src.path)]
    for path, change in zip(files[1:], changes, strict=False):
        pl.read_parquet(path).with_columns(change).write_parquet(path)
    got = hats_native.hats_native_crossmatch(src, src, spec)
    assert got.select("id", "id_2", "sep_arcsec").equals(expected)


def test_target_epoch_pixel_tasks_report_rows_without_motion_once(tmp_path, caplog):
    """The halo pass aligns the whole catalogue once: rows that cannot move
    are reported once, not by every pixel task."""
    import logging

    import numpy as np

    rng = np.random.default_rng(3)
    n = 400
    frame = pl.DataFrame(
        {
            "id": np.arange(n),
            "ra": 150.0 + rng.uniform(-1, 1, n),
            "dec": 2.0 + rng.uniform(-1, 1, n),
            "pmra": np.where(np.arange(n) % 10 == 0, np.nan, 5.0),
            "pmdec": np.zeros(n),
        }
    )
    mirror._write_hats_native(frame, tmp_path / "t", ra_column="ra", dec_column="dec", threshold=40)
    src = CatalogueSource(
        name="T",
        is_local=True,
        path=tmp_path / "t",
        access_method="hats",
        ra_column="ra",
        dec_column="dec",
        epoch=2016.0,
        pm_ra_column="pmra",
        pm_dec_column="pmdec",
    )
    assert len(hats_native.list_hats_pixels(src.path)) > 3
    spec = MatchSpec(radius_arcsec=1.0, target_epoch=2000.0)
    with caplog.at_level(logging.WARNING, logger="xmatcher"):
        hats_native.hats_native_crossmatch(src, _local(src), spec, local_lf2=frame.lazy())
    left_reports = [
        r for r in caplog.records if "'T'" in r.getMessage() and "40 of 400" in r.getMessage()
    ]
    # Once for the left tree (its halo pass) and once for the local right copy.
    assert len(left_reports) == 2
    with pytest.raises(CrossMatchError, match="40 rows have none"):
        hats_native.hats_native_crossmatch(
            src,
            _local(src),
            MatchSpec(radius_arcsec=1.0, target_epoch=2000.0, require_motion=True),
            local_lf2=frame.lazy(),
        )


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (
            {"match_method": "likelihood-ratio", "lr_magnitude_column": "err"},
            "match_method='likelihood-ratio'",
        ),
        ({"prior_columns": ["err"]}, "prior_columns"),
        ({"probabilistic": True}, "probabilistic scoring"),
        ({"diagnostics": True}, "diagnostics"),
        ({"extra_distance_columns": {"err": 1.0}}, "extra_distance_columns"),
    ],
)
def test_whole_catalogue_requests_run_one_global_match(
    clustered, monkeypatch, caplog, options, reason
):
    """The capability matrix sends requests that need whole-catalogue
    statistics to one global match, logged with the reason."""
    import logging

    src1, src2, _ = clustered
    tasks = _tasks(monkeypatch)
    with caplog.at_level(logging.INFO, logger="xmatcher.hats_native"):
        hats_native.hats_native_crossmatch(src1, src2, MatchSpec(radius_arcsec=2.0, **options))
    assert tasks == []
    assert any(
        "global match" in r.getMessage() and reason in r.getMessage() for r in caplog.records
    )


def _read_pixels(monkeypatch) -> list[int]:
    """Record how many pixels each whole-tree load reads."""
    seen: list[int] = []
    real = hats_native._load_hats_pixels

    def recorded(root, pixels):
        seen.append(len(pixels))
        return real(root, pixels)

    monkeypatch.setattr(hats_native, "_load_hats_pixels", recorded)
    return seen


@pytest.mark.parametrize("fixture", ["clustered", "clustered_moving"])
@pytest.mark.parametrize("matches", ["best", "all", "unique", "mutual"])
@pytest.mark.parametrize("keep_rows", ["matched", "all-from-1", "unmatched-1"])
def test_local_targets_read_only_the_right_pixels_in_reach(
    request, monkeypatch, fixture, matches, keep_rows
):
    src1, src2, _ = request.getfixturevalue(fixture)
    epoch = 2000.0 if fixture == "clustered_moving" else None
    spec = MatchSpec(radius_arcsec=2.0, matches=matches, keep_rows=keep_rows, target_epoch=epoch)
    targets = hats_native.load_hats_all(src1).filter(pl.col("ra") > 151.2)
    expected = hats_native._match_frames(
        _local(src1), src2, targets, hats_native.load_hats_all(src2), spec, "fast", "_2"
    )
    read = _read_pixels(monkeypatch)
    got = hats_native.hats_native_crossmatch(
        _local(src1), src2, spec, local_lf1=targets.lazy(), engine="fast"
    )
    _assert_same_rows(got, expected)
    assert got.height
    assert 0 < sum(read) < len(hats_native.list_hats_pixels(src2.path)) / 2


def test_a_join_keeping_right_rows_reads_the_whole_right_tree(clustered, monkeypatch):
    src1, src2, right = clustered
    targets = hats_native.load_hats_all(src1).head(3)
    read = _read_pixels(monkeypatch)
    got = hats_native.hats_native_crossmatch(
        _local(src1),
        src2,
        MatchSpec(radius_arcsec=2.0, keep_rows="all-from-2"),
        local_lf1=targets.lazy(),
    )
    assert got["rid"].n_unique() == right.height
    assert read == [len(hats_native.list_hats_pixels(src2.path))]


def test_targets_away_from_the_tree_match_nothing(clustered):
    src1, src2, _ = clustered
    targets = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [-60.0]})
    got = hats_native.hats_native_crossmatch(
        _local(src1), src2, MatchSpec(keep_rows="all-from-1"), local_lf1=targets.lazy()
    )
    assert got["id"].to_list() == [1]
    assert got["rid"].to_list() == [None]


@pytest.mark.parametrize("keep_rows", ["matched", "all-from-1", "all-sources", "unmatched-2"])
def test_local_right_rows_without_a_position_are_unmatched(clustered, keep_rows, caplog):
    src1, src2, right = clustered
    blank = right.with_columns(
        pl.when(pl.col("rid") % 7 == 0).then(None).otherwise(pl.col("ra")).alias("ra")
    )
    spec = MatchSpec(radius_arcsec=2.0, keep_rows=keep_rows)
    got = hats_native.hats_native_crossmatch(src1, _local(src2), spec, local_lf2=blank.lazy())
    _assert_same_rows(got, _global(src1, src2, spec, blank))
    assert "rows have no position" in caplog.text
