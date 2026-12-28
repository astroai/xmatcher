"""FITS / Parquet / HATS / CSV conversion in both directions (xmatcher.convert)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import astropy.table
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from xmatcher.convert import HEALPIX29, convert, detect_format
from xmatcher.exceptions import InputError
from xmatcher.hats_qa import qa_hats


def _catalogue(n: int = 6000, seed: int = 3) -> pa.Table:
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0.0, 360.0, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n)))
    # Poles, the RA wrap and a duplicate position.
    ra[:6] = [0.0, 180.0, 0.0, 359.9999999, 0.0, 0.0]
    dec[:6] = [90.0, -90.0, 89.99999, 0.0, 0.0, 0.0]
    return pa.table(
        {
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "ra": ra,
            "dec": dec,
            "mag": pa.array(rng.normal(18.0, 1.0, n).astype(np.float32)),
            "flag": pa.array(rng.random(n) < 0.5),
            "name": pa.array([f"src{i}" for i in range(n)]),
            "u16": pa.array(rng.integers(0, 65535, n).astype(np.uint16)),
            "i8": pa.array(rng.integers(-128, 127, n).astype(np.int8)),
            "u64": pa.array(rng.integers(0, 2**62, n).astype(np.uint64) + np.uint64(2**63)),
            "vec": pa.FixedSizeListArray.from_arrays(pa.array(rng.normal(size=3 * n)), 3),
            "nint": pa.array([None if i % 7 == 0 else i for i in range(n)], pa.int32()),
        }
    )


def _same_rows(expected: pa.Table, got: pa.Table) -> None:
    """Equal as sets of rows (HATS reorders spatially), keyed by ``id``."""
    exp = expected.sort_by("id")
    got = got.select(exp.column_names).sort_by("id")
    assert got.num_rows == exp.num_rows
    for name in exp.column_names:
        assert got.column(name).cast(exp.schema.field(name).type).equals(exp.column(name)), name


def _read_fits(path: Path) -> pa.Table:
    from torchfits import table as fits_table

    return fits_table.read_arrow(str(path))


def test_detect_format(tmp_path: Path) -> None:
    assert detect_format("a.fits") == "fits"
    assert detect_format("a.fits.gz") == "fits"
    assert detect_format("a.parquet") == "parquet"
    assert detect_format("a.csv") == "csv"
    assert detect_format("out.hats", output=True) == "hats"
    pq.write_table(_catalogue(10), tmp_path / "part.parquet")
    assert detect_format(tmp_path) == "parquet"
    assert detect_format("a.csv.gz") == "csv"
    with pytest.raises(InputError, match=r"end its name in \.parquet"):
        detect_format("a.txt", output=True)
    for name in ("a.fits.gz", "a.csv.gz", "a.parquet.gz"):
        with pytest.raises(InputError, match="outputs are not compressed"):
            detect_format(name, output=True)


def test_parquet_fits_round_trip_keeps_types_and_nulls(tmp_path: Path) -> None:
    t = _catalogue()
    pq.write_table(t, tmp_path / "a.parquet")
    report = convert(tmp_path / "a.parquet", tmp_path / "a.fits", batch_rows=700)
    assert (report.rows, report.dst_format) == (t.num_rows, "fits")
    _same_rows(t, _read_fits(tmp_path / "a.fits"))
    # FITS -> Parquet gives the original table back.
    convert(tmp_path / "a.fits", tmp_path / "b.parquet")
    _same_rows(t, pq.read_table(tmp_path / "b.parquet"))
    # The binary table is standard: astropy reads it too (an independent reader).
    from astropy.table import Table

    at = Table.read(tmp_path / "a.fits")
    assert len(at) == t.num_rows
    assert at["u64"].dtype == np.uint64
    assert np.array_equal(np.asarray(at["u16"]), t.column("u16").to_numpy())
    assert np.array_equal(
        np.asarray(at["vec"]), t.column("vec").to_numpy(zero_copy_only=False).tolist()
    )


def test_fits_float_nulls_become_nan(tmp_path: Path) -> None:
    t = pa.table({"id": [0, 1, 2], "x": pa.array([1.5, None, 3.0], pa.float64())})
    pq.write_table(t, tmp_path / "n.parquet")
    convert(tmp_path / "n.parquet", tmp_path / "n.fits")
    x = _read_fits(tmp_path / "n.fits").column("x").to_numpy(zero_copy_only=False)
    assert x[0] == 1.5 and np.isnan(x[1]) and x[2] == 3.0


@pytest.mark.parametrize("src_fmt", ["parquet", "fits"])
def test_hats_round_trip_is_valid_and_lossless(tmp_path: Path, src_fmt: str) -> None:
    t = _catalogue()
    pq.write_table(t, tmp_path / "a.parquet")
    src = tmp_path / "a.parquet"
    if src_fmt == "fits":
        convert(src, tmp_path / "a.fits")
        src = tmp_path / "a.fits"
    report = convert(src, tmp_path / "a.hats", hats_split_rows=400, batch_rows=900, spill_rows=2000)
    assert report.rows == t.num_rows and report.partitions > 12
    hats = pytest.importorskip("hats")
    from hats.io.validation import is_valid_catalog

    assert is_valid_catalog(tmp_path / "a.hats", strict=True)
    cat = hats.read_hats(tmp_path / "a.hats")
    assert cat.catalog_info.total_rows == t.num_rows
    assert (cat.catalog_info.ra_column, cat.catalog_info.dec_column) == ("ra", "dec")
    # Back to Parquet and to FITS: the same rows, without the spatial index.
    convert(tmp_path / "a.hats", tmp_path / "back.parquet")
    back = pq.read_table(tmp_path / "back.parquet")
    assert HEALPIX29 not in back.column_names
    _same_rows(t, back)
    convert(tmp_path / "a.hats", tmp_path / "back.fits")
    _same_rows(t, _read_fits(tmp_path / "back.fits"))


def test_hats_partitions_are_sorted_and_indexed(tmp_path: Path) -> None:
    from xmatcher.healpix import healpix29

    t = _catalogue(3000)
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.hats", hats_split_rows=300)
    for f in sorted((tmp_path / "a.hats" / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet")):
        part = pq.read_table(f)
        h = part.column(HEALPIX29).to_numpy()
        assert np.all(np.diff(h) >= 0)
        ref = healpix29(part.column("ra").to_numpy(), part.column("dec").to_numpy())
        assert np.array_equal(h, ref)
        order = int(f.parent.parent.name.split("=")[1])
        pix = int(f.stem.split("=")[1])
        assert np.all(h >> (2 * (29 - order)) == pix)
        assert part.num_rows <= 300 or order == 10


def test_hats_layout_does_not_depend_on_batching(tmp_path: Path) -> None:
    t = _catalogue(4000)
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "big.hats", hats_split_rows=500)
    convert(
        tmp_path / "a.parquet",
        tmp_path / "small.hats",
        hats_split_rows=500,
        batch_rows=97,
        spill_rows=300,
    )
    big = sorted(
        p.relative_to(tmp_path / "big.hats")
        for p in (tmp_path / "big.hats").rglob("Npix=*.parquet")
    )
    small = sorted(
        p.relative_to(tmp_path / "small.hats")
        for p in (tmp_path / "small.hats").rglob("Npix=*.parquet")
    )
    assert big == small
    for rel in big:
        assert pq.read_table(tmp_path / "big.hats" / rel).equals(
            pq.read_table(tmp_path / "small.hats" / rel)
        )


def test_hats_input_options(tmp_path: Path) -> None:
    t = _catalogue(1000)
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.hats")
    convert(tmp_path / "a.hats", tmp_path / "idx.parquet", keep_healpix29=True)
    assert HEALPIX29 in pq.read_schema(tmp_path / "idx.parquet").names
    convert(tmp_path / "a.hats", tmp_path / "few.csv", columns=["id", "ra", "dec"])
    import pyarrow.csv as pacsv

    few = pacsv.read_csv(tmp_path / "few.csv")
    assert few.column_names == ["id", "ra", "dec"] and few.num_rows == 1000
    # A HATS tree re-partitioned from a HATS tree keeps one index column.
    convert(tmp_path / "a.hats", tmp_path / "b.hats", keep_healpix29=True, hats_split_rows=200)
    assert (
        pq.read_schema(next((tmp_path / "b.hats").rglob("Npix=*.parquet"))).names.count(HEALPIX29)
        == 1
    )


def test_hats_needs_valid_positions_and_columns(tmp_path: Path) -> None:
    t = pa.table({"id": [0, 1], "ra": [10.0, float("nan")], "dec": [0.0, 1.0]})
    pq.write_table(t, tmp_path / "bad.parquet")
    with pytest.raises(InputError, match="invalid coordinates"):
        convert(tmp_path / "bad.parquet", tmp_path / "bad.hats")
    assert not (tmp_path / "bad.hats").exists()
    pq.write_table(pa.table({"x": [1.0], "y": [2.0]}), tmp_path / "nopos.parquet")
    with pytest.raises(InputError, match="No RA/Dec columns recognised"):
        convert(tmp_path / "nopos.parquet", tmp_path / "nopos.hats")
    convert(tmp_path / "nopos.parquet", tmp_path / "pos.hats", ra_column="x", dec_column="y")
    assert (tmp_path / "pos.hats" / "hats.properties").read_text().count("hats_col_ra=x") == 1


def test_overwrite_rules(tmp_path: Path) -> None:
    pq.write_table(_catalogue(10), tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    with pytest.raises(InputError, match="exists"):
        convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits", overwrite=True)
    with pytest.raises(InputError, match="does not exist"):
        convert(tmp_path / "missing.parquet", tmp_path / "x.fits")


def test_cli_convert(tmp_path: Path) -> None:
    from xmatcher.cli import main

    pq.write_table(_catalogue(500), tmp_path / "a.parquet")
    assert (
        main(
            [
                "convert",
                str(tmp_path / "a.parquet"),
                str(tmp_path / "a.hats"),
                "--hats-split-rows",
                "100",
            ]
        )
        == 0
    )
    assert main(["convert", str(tmp_path / "a.hats"), str(tmp_path / "a.fits")]) == 0
    assert main(["convert", str(tmp_path / "a.hats"), str(tmp_path / "a.fits")]) == 1  # exists
    _same_rows(pq.read_table(tmp_path / "a.parquet"), _read_fits(tmp_path / "a.fits"))


# ------------------------------------------------- audit 2026-12-21 (I1-I4, I7)


def test_failed_overwrite_keeps_the_old_output(tmp_path: Path) -> None:
    """A bad source or a failed conversion must not destroy the existing output."""
    pq.write_table(_catalogue(10), tmp_path / "a.parquet")
    (tmp_path / "a.csv").write_text("id,ra,dec\n1,10.0,0.0\n")
    convert(tmp_path / "a.parquet", tmp_path / "out.parquet")
    before = (tmp_path / "out.parquet").read_bytes()
    with pytest.raises(InputError, match="nope"):
        convert(tmp_path / "a.csv", tmp_path / "out.parquet", columns=["nope"], overwrite=True)
    assert (tmp_path / "out.parquet").read_bytes() == before
    # A HATS output that fails half-way leaves the old tree in place.
    convert(tmp_path / "a.parquet", tmp_path / "out.hats")
    tree = sorted(p.relative_to(tmp_path) for p in (tmp_path / "out.hats").rglob("*"))
    pq.write_table(
        pa.table({"id": [0, 1], "ra": [10.0, float("nan")], "dec": [0.0, 1.0]}),
        tmp_path / "bad.parquet",
    )
    with pytest.raises(InputError, match="invalid coordinates"):
        convert(tmp_path / "bad.parquet", tmp_path / "out.hats", overwrite=True)
    assert sorted(p.relative_to(tmp_path) for p in (tmp_path / "out.hats").rglob("*")) == tree
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


def test_overwrite_replaces_trees_and_directories(tmp_path: Path) -> None:
    pq.write_table(_catalogue(300), tmp_path / "a.parquet")
    pq.write_table(_catalogue(200, seed=9), tmp_path / "b.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "out.hats")
    report = convert(tmp_path / "b.parquet", tmp_path / "out.hats", overwrite=True)
    assert report.rows == 200
    convert(tmp_path / "out.hats", tmp_path / "back.parquet")
    assert pq.read_table(tmp_path / "back.parquet").num_rows == 200
    # A Parquet dataset directory is replaced by a single file.
    (tmp_path / "ds.parquet").mkdir()
    pq.write_table(_catalogue(10), tmp_path / "ds.parquet" / "part.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "ds.parquet", overwrite=True)
    assert (tmp_path / "ds.parquet").is_file()
    assert pq.read_table(tmp_path / "ds.parquet").num_rows == 300
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pa.int16(), [-(2**15), None, 5]),
        (pa.int64(), [-(2**63), None, 7]),
        (pa.int32(), [2**31 - 1, None, -3]),
        (pa.uint16(), [0, None, 65534]),
        (pa.uint8(), [0, None, 254]),
        (pa.int8(), [-128, None, 3]),
        (pa.uint16(), [0, None, 65535]),
        (pa.uint32(), [0, None, 2**32 - 1]),
        (pa.uint64(), [0, None, 2**63 - 1]),
    ],
)
def test_fits_integer_nulls_never_mask_real_values(
    tmp_path: Path, dtype: pa.DataType, values: list
) -> None:
    """TNULL is a value the column does not use, so the extremes survive."""
    t = pa.table({"x": pa.array(values, dtype), "full": pa.array([1, 2, 3], dtype)})
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    from astropy.io import fits

    header = fits.getheader(tmp_path / "a.fits", 1)
    assert "TNULL1" in header and "TNULL2" not in header  # only the column with nulls
    from astropy.table import Table

    column = Table.read(tmp_path / "a.fits")["x"]
    assert [None if m else int(v) for v, m in zip(column.data, column.mask, strict=True)] == values
    convert(tmp_path / "a.fits", tmp_path / "b.parquet")
    back = pq.read_table(tmp_path / "b.parquet")
    assert back.column("x").to_pylist() == values
    assert back.column("full").to_pylist() == [1, 2, 3]


def test_fits_refuses_nulls_beside_the_largest_unsigned_values(tmp_path: Path) -> None:
    pq.write_table(pa.table({"x": pa.array([None, 2**63], pa.uint64())}), tmp_path / "a.parquet")
    with pytest.raises(InputError, match="holds nulls and values above"):
        convert(tmp_path / "a.parquet", tmp_path / "a.fits")


def test_fits_arrays_keep_their_nulls_and_values(tmp_path: Path) -> None:
    """Null elements and null arrays, integers above 2**53, strings and one-element arrays."""
    big = 2**53 + 1
    columns = {
        "ints": pa.array([[big, None], None, [3, 4]], pa.list_(pa.int64(), 2)),
        "u16": pa.array([[65535, 0], [None, 1], [2, 3]], pa.list_(pa.uint16(), 2)),
        "text": pa.array([["ab", "c"], ["def", ""], ["g", "h"]], pa.list_(pa.string(), 2)),
        "one": pa.array([[big], [2], None], pa.list_(pa.int64(), 1)),
        "flags": pa.array([[True, False], [False, True], [True, True]], pa.list_(pa.bool_(), 2)),
    }
    pq.write_table(pa.table(columns), tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    from astropy.table import Table

    at = Table.read(tmp_path / "a.fits")
    assert at["ints"].tolist() == [[big, None], [None, None], [3, 4]]
    assert at["u16"].tolist() == [[65535, 0], [None, 1], [2, 3]]
    assert at["one"].tolist() == [big, 2, None]
    assert at["flags"].tolist() == columns["flags"].to_pylist()
    convert(tmp_path / "a.fits", tmp_path / "b.parquet")
    back = pq.read_table(tmp_path / "b.parquet")
    assert back["text"].to_pylist() == columns["text"].to_pylist()
    assert back["ints"].to_pylist() == [[big, None], [None, None], [3, 4]]


def test_fits_array_shape_is_kept(tmp_path: Path) -> None:
    from astropy.io import fits

    image = np.arange(12, dtype=">i4").reshape(2, 2, 3)
    column = fits.Column("m", "6J", dim="(3,2)", array=image)
    fits.BinTableHDU.from_columns([column]).writeto(tmp_path / "a.fits")
    convert(tmp_path / "a.fits", tmp_path / "b.fits")
    assert np.array_equal(fits.getdata(tmp_path / "b.fits")["m"], image)


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({f"c{i}": [1] for i in range(1000)}, "at most 999 columns and this one has 1000"),
        ({"δ": [1]}, "cannot hold the column name 'δ'"),
        ({"": [1]}, "cannot hold the column name ''"),
        ({"parts": [[1, 2], [3]]}, "cannot hold column 'parts' of type list"),
    ],
)
def test_fits_refuses_what_it_cannot_hold(tmp_path: Path, table: dict, message: str) -> None:
    pq.write_table(pa.table(table), tmp_path / "a.parquet")
    with pytest.raises(InputError, match=message):
        convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    assert [p.name for p in tmp_path.iterdir()] == ["a.parquet"]


def test_fits_leaves_out_a_unit_it_cannot_hold(tmp_path: Path, caplog) -> None:
    schema = pa.schema([pa.field("x", pa.int64(), metadata={"unit": "µJy"})])
    pq.write_table(pa.table({"x": [1]}, schema=schema), tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    assert "'µJy' of column 'x'" in caplog.text


def test_fits_integer_without_nulls_round_trips_the_minimum(tmp_path: Path) -> None:
    t = pa.table(
        {
            "i16": pa.array([-(2**15), 1], pa.int16()),
            "i64": pa.array([-(2**63), 1], pa.int64()),
        }
    )
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    from astropy.io import fits

    assert not [k for k in fits.getheader(tmp_path / "a.fits", 1) if k.startswith("TNULL")]
    convert(tmp_path / "a.fits", tmp_path / "b.parquet")
    assert pq.read_table(tmp_path / "b.parquet").equals(t)


def test_fits_integer_nulls_need_a_free_value(tmp_path: Path) -> None:
    t = pa.table({"x": pa.array([-(2**15), 2**15 - 1, None], pa.int16())})
    pq.write_table(t, tmp_path / "a.parquet")
    with pytest.raises(InputError, match="no free null value"):
        convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    assert not (tmp_path / "a.fits").exists()


def _directory_partitions(tree: Path) -> None:
    """Rewrite each ``Npix=N.parquet`` as ``Npix=N/part0.parquet`` (hats-import layout)."""
    for f in list((tree / "dataset").glob("Norder=*/Dir=*/Npix=*.parquet")):
        target = f.with_suffix("")
        target.mkdir()
        f.rename(target / "part0.parquet")
    (tree / "partition_info.csv").unlink()


def test_hats_input_with_directory_partitions(tmp_path: Path) -> None:
    t = _catalogue(2000)
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.hats", hats_split_rows=150)
    _directory_partitions(tmp_path / "a.hats")
    report = convert(tmp_path / "a.hats", tmp_path / "back.parquet")
    assert report.rows == t.num_rows
    back = pq.read_table(tmp_path / "back.parquet")
    _same_rows(t, back)
    # Partitions are read in (order, pixel) order, not path order.
    from xmatcher.hats_native import list_hats_pixels

    pixels = sorted((o, p) for o, p, _ in list_hats_pixels(tmp_path / "a.hats"))
    first = pq.read_table(
        next((tmp_path / "a.hats" / "dataset").glob(f"Norder={pixels[0][0]}/*/Npix={pixels[0][1]}"))
    )
    assert back.column("id").to_pylist()[: first.num_rows] == first.column("id").to_pylist()


def test_header_only_csv_keeps_its_columns(tmp_path: Path) -> None:
    (tmp_path / "empty.csv").write_text("id,ra,dec\n")
    report = convert(tmp_path / "empty.csv", tmp_path / "empty.parquet")
    assert (report.rows, report.columns) == (0, ["id", "ra", "dec"])
    assert pq.read_schema(tmp_path / "empty.parquet").names == ["id", "ra", "dec"]
    report = convert(tmp_path / "empty.csv", tmp_path / "two.parquet", columns=["dec", "id"])
    assert pq.read_schema(tmp_path / "two.parquet").names == ["dec", "id"]


def test_fits_input_with_astropy_masks_reads_nulls(tmp_path: Path) -> None:
    """A FITS table Astropy wrote with ``data_mask`` masks converts with its nulls."""
    from astropy.table import MaskedColumn, Table

    Table(
        {
            "id": [1, 2, 3],
            "count": MaskedColumn([7, 8, 9], mask=[False, True, False]),
            "mag": MaskedColumn([1.5, 2.5, 3.5], mask=[False, False, True]),
        }
    ).write(tmp_path / "masked.fits", serialize_method="data_mask")
    convert(tmp_path / "masked.fits", tmp_path / "masked.parquet")
    back = pq.read_table(tmp_path / "masked.parquet")
    assert back.column_names == ["id", "count", "mag"]
    assert back.column("count").to_pylist() == [7, None, 9]
    assert back.column("mag").to_pylist() == [1.5, 2.5, None]


def test_fits_input_falls_back_to_astropy(tmp_path: Path, monkeypatch) -> None:
    from torchfits import table as fits_table

    t = _catalogue(50).drop_columns(["vec"])
    pq.write_table(t, tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")

    def reject(*args, **kwargs):
        raise RuntimeError("unsupported FITS variant")

    monkeypatch.setattr(fits_table, "read_arrow", reject)
    convert(tmp_path / "a.fits", tmp_path / "b.parquet", columns=["id", "ra", "nint"])
    back = pq.read_table(tmp_path / "b.parquet")
    assert back.column_names == ["id", "ra", "nint"]
    assert back.column("nint").to_pylist() == t.column("nint").to_pylist()


@pytest.mark.parametrize(
    "option",
    [
        {"hats_split_rows": 0},
        {"hats_max_order": -1},
        {"hats_max_order": 30},
        {"batch_rows": 0},
        {"spill_rows": 2.5},
        {"batch_rows": True},
    ],
)
def test_convert_rejects_invalid_numeric_options_before_reading(tmp_path, option):
    from xmatcher.convert import convert
    from xmatcher.exceptions import OptionError

    with pytest.raises(OptionError, match=next(iter(option))):
        convert(tmp_path / "missing.parquet", tmp_path / "out.hats", **option)


@pytest.mark.parametrize("suffix", [".fits", ".csv"])
def test_dates_and_categories_are_written_as_strings(tmp_path: Path, suffix: str) -> None:
    import datetime as dt

    import polars as pl

    from xmatcher.io_utils import scan_frame, write_frame

    when = dt.datetime(2024, 5, 6, 7, 8, 9, 250000)
    frame = pl.DataFrame(
        {
            "id": [1, 2],
            "day": [dt.date(2024, 5, 6), None],
            "when": [when, None],
            "band": pl.Series(["g", None], dtype=pl.Categorical),
            "none": [None, None],
        }
    )
    write_frame(frame, tmp_path / f"match{suffix}")
    frame.write_parquet(tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / f"converted{suffix}")
    for name in ("match", "converted"):
        back = scan_frame(tmp_path / f"{name}{suffix}").collect()
        assert back["day"].to_list() == ["2024-05-06", None]
        assert back["when"].to_list() == ["2024-05-06T07:08:09.250000", None]
        assert back["band"].to_list() == ["g", None]
        assert back["none"].to_list() == [None, None]


def test_convert_never_replaces_a_directory_with_other_files(tmp_path: Path) -> None:
    pq.write_table(_catalogue(10), tmp_path / "a.parquet")
    out = tmp_path / "out.hats"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    with pytest.raises(InputError, match=r"also holds 'notes\.txt'"):
        convert(tmp_path / "a.parquet", out, overwrite=True)
    assert (out / "notes.txt").read_text() == "keep me"


def test_convert_expands_the_home_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    pq.write_table(_catalogue(10), tmp_path / "a.parquet")
    convert("~/a.parquet", "~/b.csv", columns=["id", "ra"])
    assert (tmp_path / "b.csv").is_file()


@pytest.mark.parametrize("name", ["a.fits", "a.csv"])
def test_compressed_inputs_are_read(tmp_path: Path, name: str) -> None:
    import gzip

    from xmatcher import CrossMatch
    from xmatcher.io_utils import scan_frame

    pq.write_table(_catalogue(20).select(["id", "ra", "dec"]), tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / name)
    (tmp_path / f"{name}.gz").write_bytes(gzip.compress((tmp_path / name).read_bytes()))
    convert(tmp_path / f"{name}.gz", tmp_path / "b.parquet")
    assert pq.read_table(tmp_path / "b.parquet")["id"].to_pylist() == list(range(20))
    assert scan_frame(tmp_path / f"{name}.gz").collect().height == 20
    matched = CrossMatch().crossmatch(
        str(tmp_path / f"{name}.gz"), str(tmp_path / "a.parquet"), radius_arcsec=0.1
    )
    assert matched.height >= 20
    (tmp_path / f"cut.{name}.gz").write_bytes((tmp_path / f"{name}.gz").read_bytes()[:60])
    with pytest.raises(InputError, match="Could not read"):
        scan_frame(tmp_path / f"cut.{name}.gz").collect()


def test_parquet_directory_keeps_the_columns_of_every_file_and_level(tmp_path: Path) -> None:
    root = tmp_path / "ds"
    for survey, table in {
        "des": {"id": pa.array([1], pa.int32()), "mag": pa.array([20], pa.int64())},
        "ps1": {"id": pa.array([2**40], pa.int64()), "mag": [21.5], "flag": ["ok"]},
    }.items():
        (root / f"survey={survey}").mkdir(parents=True)
        pq.write_table(pa.table(table), root / f"survey={survey}" / "part0.parquet")
    (root / "README.txt").write_text("two surveys")
    (root / "_temporary").mkdir()
    pq.write_table(pa.table({"id": [9]}), root / "_temporary" / "part0.parquet")
    convert(root, tmp_path / "a.parquet")
    assert pq.read_table(tmp_path / "a.parquet").to_pylist() == [
        {"id": 1, "mag": 20.0, "flag": None, "survey": "des"},
        {"id": 2**40, "mag": 21.5, "flag": "ok", "survey": "ps1"},
    ]
    convert(root, tmp_path / "b.parquet", columns=["survey", "id"])
    assert pq.read_table(tmp_path / "b.parquet")["survey"].to_pylist() == ["des", "ps1"]
    pq.write_table(pa.table({"id": ["text"]}), root / "part1.parquet")
    with pytest.raises(InputError, match="do not agree on their column types"):
        convert(root, tmp_path / "c.parquet")


def test_convert_picks_one_of_several_fits_tables(tmp_path: Path) -> None:
    from astropy.io import fits

    tables = [
        fits.BinTableHDU.from_columns([fits.Column("id", "K", array=[i])], name=name)
        for i, name in enumerate(["STARS", "GALAXIES"])
    ]
    fits.HDUList([fits.PrimaryHDU(), *tables]).writeto(tmp_path / "a.fits")
    with pytest.raises(InputError, match=r"2 tables, in HDUs 1 \(STARS\), 2 \(GALAXIES\)"):
        convert(tmp_path / "a.fits", tmp_path / "a.parquet")
    for hdu, expected in ((2, 1), ("STARS", 0)):
        convert(tmp_path / "a.fits", tmp_path / "a.parquet", hdu=hdu, overwrite=True)
        assert pq.read_table(tmp_path / "a.parquet")["id"].to_pylist() == [expected]


# --------------------------------------------------------------------------- #
# Review before 0.8.0
# --------------------------------------------------------------------------- #
def test_the_spatial_index_is_that_of_the_stored_position(tmp_path: Path) -> None:
    """Wrapping a 32-bit RA rounds it: the index and partition follow the stored value."""
    rng = np.random.default_rng(0)
    n = 2000
    table = pa.table(
        {
            "source_id": np.arange(n),
            "ra": rng.uniform(-180, 180, n).astype("f4"),
            "dec": rng.uniform(-80, 80, n).astype("f4"),
        }
    )
    pq.write_table(table, tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "out.hats", hats_split_rows=100)
    report = qa_hats(tmp_path / "out.hats")
    assert report["overall_verdict"] == "PASS", report["layers"]["layer2_coordinates"]


@pytest.mark.parametrize(
    "values",
    [pa.array(["10.5", "20.5"]), pa.array([Decimal("10.5"), Decimal("-20.5")])],
    ids=["text", "decimal"],
)
def test_hats_positions_are_integers_or_floats(tmp_path: Path, values: pa.Array) -> None:
    pq.write_table(pa.table({"ra": values, "dec": [1.0, 2.0]}), tmp_path / "in.parquet")
    with pytest.raises(InputError, match="are not numbers in decimal degrees"):
        convert(tmp_path / "in.parquet", tmp_path / "out.hats")


def test_categories_that_change_between_batches_are_spilled(tmp_path: Path) -> None:
    """Each batch of a dictionary column may have its own categories."""
    ids = np.arange(60)
    names = pa.chunked_array(
        [
            pa.array([f"{chunk}-{i % 3}" for i in range(20)]).dictionary_encode()
            for chunk in range(3)
        ]
    )
    table = pa.table({"id": ids, "ra": ids * 1.0, "dec": ids * 1.0 - 30, "name": names})
    with pq.ParquetWriter(tmp_path / "in.parquet", table.schema) as writer:
        writer.write_table(table, row_group_size=20)
    convert(tmp_path / "in.parquet", tmp_path / "out.hats", batch_rows=20, spill_rows=40)
    convert(tmp_path / "out.hats", tmp_path / "back.parquet")
    back = pq.read_table(tmp_path / "back.parquet").sort_by("id")
    assert back["name"].cast(pa.string()).to_pylist() == names.cast(pa.string()).to_pylist()


def test_string_widths_follow_the_rows_not_an_earlier_fits_file(tmp_path: Path) -> None:
    """Parquet files made from FITS keep its TFORM; put together, the first is too narrow."""
    (tmp_path / "parts").mkdir()
    for name in ("ab", "abcdef"):
        pq.write_table(pa.table({"name": [name]}), tmp_path / "in.parquet")
        convert(tmp_path / "in.parquet", tmp_path / f"{name}.fits")
        convert(tmp_path / f"{name}.fits", tmp_path / "parts" / f"{name}.parquet")
    convert(tmp_path / "parts", tmp_path / "all.fits")
    assert _read_fits(tmp_path / "all.fits")["name"].to_pylist() == ["ab", "abcdef"]


def test_input_and_output_directories_do_not_overlap(tmp_path: Path) -> None:
    """The output would be read as input the next time, or replace the input."""
    survey = tmp_path / "survey"
    survey.mkdir()
    pq.write_table(pa.table({"ra": [1.0, 2.0], "dec": [1.0, 2.0]}), survey / "part0.parquet")
    for output in ("all.parquet", "sub/all.hats"):
        with pytest.raises(InputError, match="is inside the input directory"):
            convert(survey, survey / output)
    convert(survey, survey / "all.csv")  # not read with the Parquet files
    (survey / "all.csv").unlink()
    tree = survey.rename(tmp_path / "survey.parquet")
    with pytest.raises(InputError, match="is inside the output directory"):
        convert(tree / "part0.parquet", tree, overwrite=True)
    assert [f.name for f in tree.iterdir()] == ["part0.parquet"]


@pytest.mark.parametrize("through", ["file", "directory"])
def test_units_kept_from_fits_are_checked(tmp_path: Path, through: str) -> None:
    table = astropy.table.Table({"ra": [1.0, 2.0], "dec": [0.1, 0.2]}, units=["rad", "rad"])
    table.write(tmp_path / "in.fits")
    source = tmp_path / "in.parquet"
    if through == "directory":
        source = tmp_path / "parts" / "in.parquet"
        source.parent.mkdir()
    convert(tmp_path / "in.fits", source)
    given = source if through == "file" else source.parent
    for path in (tmp_path / "in.fits", given):
        with pytest.raises(InputError, match="is in rad; xmatcher reads it in deg"):
            convert(path, tmp_path / "out.hats")


def test_view_types_are_written_as_text_or_refused(tmp_path: Path) -> None:
    text = pa.array(["a", None, "c"]).cast(pa.string_view())
    pq.write_table(pa.table({"id": [1, 2, 3], "name": text}), tmp_path / "in.parquet")
    for suffix in ("csv", "fits"):
        convert(tmp_path / "in.parquet", tmp_path / f"out.{suffix}")
        back = pl.from_arrow(_read_any(tmp_path / f"out.{suffix}"))
        assert back["name"].fill_null("").to_list() == ["a", "", "c"]
    raw = pa.array([b"a"]).cast(pa.binary_view())
    pq.write_table(pa.table({"raw": raw}), tmp_path / "raw.parquet")
    for suffix in ("csv", "fits"):
        with pytest.raises(InputError, match="cannot hold column 'raw'"):
            convert(tmp_path / "raw.parquet", tmp_path / f"raw.{suffix}")


def _read_any(path: Path) -> pa.Table:
    convert(path, path.with_suffix(".back.parquet"), overwrite=True)
    return pq.read_table(path.with_suffix(".back.parquet"))


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.drop_columns(["mag"]), r"it lacks the columns \['mag'\]"),
        (lambda t: t.append_column("new", t["mag"]), r"only it has the columns \['new'\]"),
        (
            lambda t: t.set_column(2, "mag", t["mag"].cast(pa.float64())),
            "its column 'mag' is double, not float",
        ),
    ],
)
def test_partitions_that_differ_from_the_first_are_refused(
    tmp_path: Path, change, message: str
) -> None:
    """Rather than losing the digits or the columns that the first partition does not have."""
    table = pa.table(
        {"ra": [10.0, 200.0], "dec": [45.0, -45.0], "mag": pa.array([1.5, 2.5], pa.float32())}
    )
    pq.write_table(table, tmp_path / "in.parquet")
    tree = tmp_path / "tree.hats"
    convert(tmp_path / "in.parquet", tree)
    last = sorted(tree.rglob("Npix=*.parquet"))[-1]
    pq.write_table(change(pq.read_table(last, partitioning=None)), last)
    with pytest.raises(InputError, match=message):
        convert(tree, tmp_path / "out.parquet")
    assert not (tmp_path / "out.parquet").exists()
    if "new" in message:  # not asked for, not lost
        convert(tree, tmp_path / "out.parquet", columns=["ra", "mag"])


def _fits(path: Path, *columns: tuple) -> Path:
    from astropy.io import fits

    table = [fits.Column(name=n, format=f, array=a, unit=u, dim=d) for n, f, a, u, d in columns]
    fits.BinTableHDU.from_columns(table).writeto(path)
    return path


def test_units_are_kept_when_astropy_reads_the_table(tmp_path: Path) -> None:
    """Without them a match reads errors in mas as arcsec."""
    from xmatcher.io_utils import fits_units, parquet_units

    bands = np.array([["g", "r"], ["i", "z"]])
    path = _fits(
        tmp_path / "t.fits",
        ("ra", "D", [10.0, 20.0], "deg", None),
        ("e_ra", "D", [100.0, 100.0], "mas", None),
        ("bands", "6A", bands, None, "(3,2)"),
    )
    convert(path, tmp_path / "t.parquet")
    assert fits_units(path) == parquet_units(tmp_path / "t.parquet") == {"ra": "deg", "e_ra": "mas"}


def test_text_that_is_not_ascii_is_read_from_fits(tmp_path: Path) -> None:
    names = ["S\u00e9rsic", "M31"]
    frame = pl.DataFrame({"id": [1, 2], "name": names})
    frame.write_parquet(tmp_path / "a.parquet")
    convert(tmp_path / "a.parquet", tmp_path / "a.fits")
    convert(tmp_path / "a.fits", tmp_path / "b.parquet")
    assert pl.read_parquet(tmp_path / "b.parquet")["name"].to_list() == names
    # Latin-1, which no FITS file should hold: the other rows are read.
    latin = _fits(tmp_path / "l.fits", ("name", "3A", np.array([b"\xe9t\xe9", b"abc"]), None, None))
    convert(latin, tmp_path / "l.parquet")
    assert pl.read_parquet(tmp_path / "l.parquet")["name"].to_list() == ["\ufffdt\ufffd", "abc"]


def test_a_skycoord_column_of_a_fits_table_is_read_as_its_positions(tmp_path: Path) -> None:
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    table = astropy.table.QTable({"id": [1, 2], "pm": [3.0, 4.0] * u.mas / u.yr})
    table["pos"] = SkyCoord([10.0, 20.0] * u.deg, [1.0, 2.0] * u.deg)
    table["obs"] = Time([2016.0, 2017.0], format="jyear")
    table.write(tmp_path / "t.fits")
    convert(tmp_path / "t.fits", tmp_path / "t.parquet")
    got = pl.read_parquet(tmp_path / "t.parquet")
    assert got["pos.ra"].to_list() == [10.0, 20.0] and got["pos.dec"].to_list() == [1.0, 2.0]
    assert got["pm"].to_list() == [3.0, 4.0] and got["id"].to_list() == [1, 2]
