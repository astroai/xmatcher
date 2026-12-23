import sys
import types
from unittest import mock

import numpy as np
import polars as pl
import pytest
from astropy.io import fits

from xmatcher import CrossMatch, io_utils
from xmatcher.exceptions import ConfigError, InputError


@pytest.fixture
def sample() -> pl.DataFrame:
    return pl.DataFrame({"id": [1, 2], "ra": [10.0, 20.0], "dec": [5.0, 6.0]})


def test_roundtrip_parquet(tmp_path, sample):
    path = tmp_path / "x.parquet"
    io_utils.write_frame(sample, path)
    back = io_utils.scan_frame(path).collect()
    assert back.sort("id").equals(sample.sort("id"))


def test_roundtrip_csv(tmp_path, sample):
    path = tmp_path / "x.csv"
    io_utils.write_frame(sample, path)
    assert io_utils.frame_columns(io_utils.scan_frame(path)) == ["id", "ra", "dec"]


def test_roundtrip_tsv(tmp_path, sample):
    path = tmp_path / "x.tsv"
    io_utils.write_frame(sample, path)
    assert io_utils.frame_columns(io_utils.scan_frame(path)) == ["id", "ra", "dec"]
    back = io_utils.scan_frame(path).collect()
    assert back.sort("id").equals(sample.sort("id"))


def test_roundtrip_fits(tmp_path, sample):
    path = tmp_path / "x.fits"
    io_utils.write_frame(sample, path)
    back = io_utils.scan_frame(path).collect()
    assert set(back.columns) == {"id", "ra", "dec"}
    assert back.height == 2


def test_fits_read_streams_with_torchfits(tmp_path, sample, monkeypatch):
    """A standard table is read by Torchfits' streaming scan, without Astropy."""
    import astropy.table
    from torchfits import table as fits_table

    path = tmp_path / "x.fits"
    io_utils.write_frame(sample, path)

    def no_astropy(*args, **kwargs):
        raise AssertionError("Astropy must not read a standard table")

    monkeypatch.setattr(astropy.table.Table, "read", no_astropy)
    with mock.patch.object(fits_table, "scan", wraps=fits_table.scan) as scan:
        back = io_utils.scan_frame(path).collect()

    scan.assert_called_once()
    assert back.sort("id").equals(sample.sort("id"))


def test_roundtrip_nullable_fits(tmp_path):
    """FITS keeps integer and float nulls; a null and a blank string read back as null."""
    source = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["ok", "", None],
            "mag": [12.3, 12.4, None],
            "count": [7, 8, None],
        }
    )
    path = tmp_path / "nullable.fits"
    io_utils.write_frame(source, path)

    back = io_utils.scan_frame(path).collect()

    # A standard binary table has no string null: both are written blank.
    assert back["name"].to_list() == ["ok", None, None]
    assert back["mag"].to_list() == [12.3, 12.4, None]
    assert back["count"].to_list() == [7, 8, None]
    # One FITS column per data column: no Astropy ``<name>.mask`` companions.
    from astropy.io import fits

    assert fits.getheader(path, 1)["TFIELDS"] == 4


def test_roundtrip_integer_only_nullable_fits(tmp_path):
    """A TNULL value outside the data preserves integer nulls."""
    source = pl.DataFrame({"count": [7, None]})
    path = tmp_path / "integer-nullable.fits"
    io_utils.write_frame(source, path)

    back = io_utils.scan_frame(path).collect()

    assert back["count"].to_list() == [7, None]


def test_fits_read_applies_external_tnull(tmp_path):
    """A FITS TNULL written by another tool becomes a null."""
    from astropy.table import MaskedColumn, Table

    source = Table({"count": MaskedColumn([7, 8, 9], mask=[False, True, False])})
    path = tmp_path / "external-tnull.fits"
    source.write(path, format="fits", overwrite=True)

    back = io_utils.scan_frame(path).collect()

    assert back["count"].to_list() == [7, None, 9]


def test_fits_read_rebuilds_astropy_serialized_masks(tmp_path, caplog):
    """Astropy's ``data_mask`` mask columns are read back as nulls, by Astropy."""
    from astropy.table import MaskedColumn, Table

    source = Table(
        {
            "name": MaskedColumn(["ok", "", "x"], mask=[False, False, True]),
            "count": MaskedColumn([7, 8, 9], mask=[False, True, False]),
        }
    )
    path = tmp_path / "data-mask.fits"
    source.write(path, format="fits", overwrite=True, serialize_method="data_mask")

    with caplog.at_level("WARNING", logger="xmatcher.io_utils"):
        back = io_utils.scan_frame(path).collect()

    assert back.columns == ["name", "count"]
    assert back["name"].to_list() == ["ok", "", None]
    assert back["count"].to_list() == [7, None, 9]
    assert "Astropy-serialized columns" in caplog.text


def test_fits_read_falls_back_to_astropy_when_torchfits_rejects(tmp_path, sample, monkeypatch):
    """A table Torchfits cannot read is read by Astropy."""
    from torchfits import table as fits_table

    path = tmp_path / "x.fits"
    io_utils.write_frame(sample, path)

    def reject(*args, **kwargs):
        raise RuntimeError("unsupported FITS variant")

    monkeypatch.setattr(fits_table, "read_arrow", reject)

    back = io_utils.scan_frame(path).collect()

    assert back.sort("id").equals(sample.sort("id"))


def test_fits_read_rejects_a_non_table_hdu(tmp_path):
    path = tmp_path / "image.fits"
    from astropy.io import fits

    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU([[1, 2]])]).writeto(path)
    with pytest.raises(InputError, match="holds no table"):
        io_utils.scan_frame(path)


def test_read_fits_batches_projects_and_validates_columns(tmp_path, sample):
    path = tmp_path / "x.fits"
    io_utils.write_frame(sample, path)

    schema, batches = io_utils.read_fits_batches(path, columns=["dec", "id"], batch_rows=1)
    assert schema.names == ["dec", "id"]
    assert [b.num_rows for b in batches()] == [1, 1]
    assert [b.schema.names for b in batches(["id"])] == [["id"], ["id"]]
    with pytest.raises(InputError, match=r"\['nope'\]"):
        io_utils.read_fits_batches(path, columns=["id", "nope"])


@pytest.mark.parametrize("suffix", [".fts", ".fit"])
def test_fits_suffixes_are_read_and_written(tmp_path, sample, suffix):
    path = tmp_path / f"x{suffix}"
    io_utils.write_frame(sample, path)
    assert suffix in io_utils.SUPPORTED_SUFFIXES
    assert io_utils.scan_frame(path).collect().sort("id").equals(sample.sort("id"))


@pytest.mark.parametrize("suffix", [".parquet", ".csv", ".tsv", ".fits"])
def test_write_frame_replaces_atomically(tmp_path, sample, suffix):
    """A failed write leaves the previous file and no temporary beside it."""
    path = tmp_path / f"x{suffix}"
    io_utils.write_frame(sample, path)
    before = path.read_bytes()

    def interrupted(series: pl.Series) -> pl.Series:
        raise RuntimeError("interrupted write")

    failing = sample.lazy().with_columns(
        pl.col("id").map_batches(interrupted, return_dtype=pl.Int64)
    )

    with pytest.raises(Exception, match="interrupted write"):  # noqa: B017, PT011 - polars wraps it
        io_utils.write_frame(failing, path)

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    # A successful write replaces the file.
    io_utils.write_frame(sample.head(1), path)
    assert io_utils.scan_frame(path).collect().height == 1
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_frame_columns_lazy_no_collect(tmp_path, sample):
    path = tmp_path / "x.parquet"
    io_utils.write_frame(sample, path)
    assert io_utils.frame_columns(io_utils.scan_frame(path)) == ["id", "ra", "dec"]


def test_unsupported_format(tmp_path):
    with pytest.raises(InputError):
        io_utils.scan_frame(tmp_path / "x.weird")


def test_is_hats_dir(tmp_path):
    assert not io_utils.is_hats_dir(tmp_path)
    (tmp_path / "properties").write_text("hats")
    assert io_utils.is_hats_dir(tmp_path)


def test_astropy_table_roundtrip(sample):
    table = io_utils.polars_to_astropy(sample)
    back = io_utils.astropy_table_to_polars(table)
    assert set(back.columns) == {"id", "ra", "dec"}


def test_arrow_roundtrip_preserves_schema(sample):
    """Polars <-> astropy round-trip preserves schema via io_utils helpers."""
    table = io_utils.polars_to_astropy(sample)
    back = io_utils.astropy_table_to_polars(table)
    assert back.columns == sample.columns
    assert back.height == sample.height
    assert back.dtypes == sample.dtypes


def test_bytes_columns_decode_to_utf8():
    """VOTable-style bytes columns become Utf8 in polars, not pl.Binary."""
    from astropy.table import Table

    table = Table({"src": [b"GDR3", b"Gaia"], "mag": [10.5, 12.3]})
    df = io_utils.astropy_table_to_polars(table)
    assert df.schema["src"] == pl.Utf8
    assert df["src"].to_list() == ["GDR3", "Gaia"]


def test_astropy_table_to_polars_handles_masked_and_object_bytes():
    """Masked numeric/string/bytes columns and object-bytes columns convert cleanly."""
    import numpy as np
    from astropy.table import MaskedColumn, Table

    table = Table(
        {
            "id": MaskedColumn([1, 2, 3], mask=[False, True, False]),
            "mag": MaskedColumn([10.5, 12.0, 14.2], mask=[False, False, True]),
            "src": MaskedColumn([b"GDR3", b"Gaia", b"DESI"], mask=[False, True, False]),
            "obj_bytes": np.array([b"alpha\xff", b"beta", b"gamma"], dtype=object),
            "big_endian": np.array([1.5, 2.5, 3.5], dtype=">f8"),
        }
    )
    out = io_utils.astropy_table_to_polars(table)
    assert out["id"].to_list() == [1, None, 3]
    assert out["mag"].to_list() == [10.5, 12.0, None]
    assert out["src"].to_list() == ["GDR3", None, "DESI"]
    assert out["obj_bytes"].to_list() == ["alpha\ufffd", "beta", "gamma"]
    assert out["big_endian"].to_list() == [1.5, 2.5, 3.5]


def test_polars_to_astropy_nullable_columns():
    """Nullable Polars columns become MaskedColumn in Astropy Table."""
    from astropy.table import MaskedColumn

    df = pl.DataFrame(
        {
            "id": [1, None],
            "mag": [10.5, None],
            "name": ["GDR3", None],
            "flag": [True, None],
        }
    )
    table = io_utils.polars_to_astropy(df)
    for col in ("id", "mag", "name", "flag"):
        assert isinstance(table[col], MaskedColumn)
        assert list(table[col].mask) == [False, True]
    back = io_utils.astropy_table_to_polars(table)
    assert back["id"].to_list() == [1, None]
    assert back["mag"].to_list() == [10.5, None]
    assert back["name"].to_list() == ["GDR3", None]
    assert back["flag"].to_list() == [True, None]


def test_array_columns_become_fixed_size_arrays_and_complex_ones_are_named(caplog):
    import numpy as np
    from astropy.table import MaskedColumn, Table

    t = Table(
        {
            "vec": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "image": np.arange(8).reshape(2, 2, 2),
            "ids": MaskedColumn([[1, 2], [3, 4]], mask=[[False, True], [False, False]]),
            "vis": np.array([1 + 2j, 3j]),
        }
    )
    df = io_utils.astropy_table_to_polars(t)
    assert df["vec"].to_list() == [[1.0, 2.0], [3.0, 4.0]]
    assert df["image"].to_list() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert df["ids"].to_list() == [[1, None], [3, 4]]
    assert df.columns == ["vec", "image", "ids"]
    assert "['vis']" in caplog.text


def test_fits_string_arrays_are_read_element_by_element(tmp_path):
    import numpy as np
    from astropy.io import fits

    names = np.array([["abc", "de"], ["x", "yz"]])
    column = fits.Column("names", "6A", dim="(3,2)", array=names)
    fits.BinTableHDU.from_columns([column]).writeto(tmp_path / "a.fits")
    frame = io_utils.scan_frame(tmp_path / "a.fits").collect()
    assert frame["names"].to_list() == names.tolist()


def test_polars_to_astropy_accepts_lazyframe():
    """polars_to_astropy must collect a LazyFrame internally."""
    lf = pl.LazyFrame({"id": [1, 2], "ra": [10.0, 20.0], "dec": [5.0, 6.0]})
    table = io_utils.polars_to_astropy(lf)
    assert len(table) == 2
    assert set(table.colnames) == {"id", "ra", "dec"}


# --------------------------------------------------------------------------- #
# HATS write tests
# --------------------------------------------------------------------------- #


def test_write_frame_hats_suffix_routes_to_write_hats(tmp_path):
    """write_frame with .hats suffix dispatches to write_hats (mocked)."""
    sample = pl.DataFrame({"ra": [10.0, 20.0], "dec": [5.0, 10.0], "mag": [10.0, 12.0]})
    hats_dir = tmp_path / "result.hats"

    with mock.patch("xmatcher.io_utils.write_hats") as mock_write_hats:
        io_utils.write_frame(sample, hats_dir)
        mock_write_hats.assert_called_once()
        _, kwargs = mock_write_hats.call_args
        assert kwargs["ra_column"] == "ra"
        assert kwargs["dec_column"] == "dec"
        assert kwargs["threshold"] == 100_000


def test_write_frame_hats_respects_threshold(tmp_path):
    """write_frame passes hats_split_rows through to write_hats."""
    sample = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    hats_dir = tmp_path / "big.hats"

    with mock.patch("xmatcher.io_utils.write_hats") as mock_write_hats:
        io_utils.write_frame(sample, hats_dir, hats_split_rows=42_000)
        _, kwargs = mock_write_hats.call_args
        assert kwargs["threshold"] == 42_000


def test_write_frame_hats_custom_ra_dec(tmp_path):
    """write_frame threads ra_column/dec_column through to HATS output."""
    sample = pl.DataFrame({"alpha": [10.0], "delta": [5.0]})
    hats_dir = tmp_path / "custom.hats"

    with mock.patch("xmatcher.io_utils.write_hats") as mock_write_hats:
        io_utils.write_frame(
            sample,
            hats_dir,
            ra_column="alpha",
            dec_column="delta",
        )
        _, kwargs = mock_write_hats.call_args
        assert kwargs["ra_column"] == "alpha"
        assert kwargs["dec_column"] == "delta"


def test_supported_suffixes_includes_hats():
    """.hats is a recognized output format."""
    assert ".hats" in io_utils.SUPPORTED_SUFFIXES


def test_write_hats_collects_lazy_frame(tmp_path):
    """write_hats collects a LazyFrame and writes a native HATS directory."""
    from xmatcher.hats_export import scan_hats

    lf = pl.LazyFrame({"ra": [10.0, 20.0], "dec": [5.0, 10.0]})
    hats_dir = tmp_path / "lazy.hats"

    io_utils.write_hats(lf, hats_dir)

    assert scan_hats(hats_dir).collect().sort("ra").equals(lf.collect())


@pytest.mark.parametrize(
    ("name", "schema", "message"),
    [
        ("out.txt", None, "Cannot tell the format of the output"),
        ("out.csv.gz", None, "outputs are not compressed"),
        ("folder.csv", None, "is a directory; name a file"),
        ("busy.hats", None, "contains other files"),
        ("file.csv/out.csv", None, "is not writable"),
        ("out.csv", {"shape": pl.List(pl.Float64)}, "CSV cannot hold column 'shape'"),
        ("out.csv", {"exposure": pl.Duration("us")}, "CSV cannot hold column 'exposure'"),
        ("out.fits", {"shape": pl.List(pl.Float64)}, "FITS cannot hold column 'shape'"),
        ("out.fits", {"α": pl.Float64}, "FITS cannot hold the column name 'α'"),
        ("out.parquet", {"id": pl.Int128}, "Column 'id' has type Int128"),
        ("vos:cat/out.xyz", None, "Cannot tell the format of the output"),
    ],
)
def test_check_output_refuses(tmp_path, name, schema, message):
    (tmp_path / "folder.csv").mkdir()
    (tmp_path / "file.csv").write_text("a\n1\n")
    (tmp_path / "busy.hats").mkdir()
    (tmp_path / "busy.hats" / "notes.txt").write_text("")
    path = name if name.startswith("vos:") else tmp_path / name
    with pytest.raises(InputError, match=message):
        io_utils.check_output(path, None if schema is None else pl.Schema(schema))


def test_check_output_accepts_and_writes_nothing(tmp_path, monkeypatch):
    schema = pl.Schema(
        {
            "id": pl.Int64,
            "day": pl.Date,
            "band": pl.Categorical(),
            "vector": pl.Array(pl.Float32, 3),
        }
    )
    (tmp_path / "finder.hats").mkdir()
    (tmp_path / "finder.hats" / ".DS_Store").write_text("")
    for name in ("new/deep/out.fits", "out.parquet", "out.hats", "finder.hats"):
        io_utils.check_output(tmp_path / name, schema)
    monkeypatch.setitem(sys.modules, "vos", types.SimpleNamespace())
    io_utils.check_output("vos:cat/out.csv", pl.Schema({"id": pl.Int64}))
    assert [p.name for p in tmp_path.iterdir()] == ["finder.hats"]


def test_a_vospace_output_without_the_package_stops_before_the_match(monkeypatch):
    """It was reported after the match, whose result was lost."""
    monkeypatch.setitem(sys.modules, "vos", None)  # as if not installed
    monkeypatch.setattr(CrossMatch, "_match_route", lambda *_a, **_k: pytest.fail("matched"))
    frame = pl.DataFrame({"ra": [1.0], "dec": [2.0]})
    with pytest.raises(ConfigError, match="needs the python 'vos' package"):
        CrossMatch().crossmatch(frame, frame, output_file="vos:cat/out.csv")


def test_hats_output_replaces_a_directory_the_finder_visited(tmp_path):
    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [1.0]})
    for _ in range(2):
        io_utils.write_frame(frame, tmp_path / "out.hats")
        (tmp_path / "out.hats" / ".DS_Store").write_text("")
    io_utils.write_frame(frame, tmp_path / "out.hats")
    assert not (tmp_path / "out.hats" / ".DS_Store").exists()


def test_the_only_fits_table_is_read_wherever_it_is(tmp_path):
    import numpy as np
    from astropy.io import fits

    from xmatcher.cli.plan import _rows
    from xmatcher.sources import CatalogueSource

    path = tmp_path / "a.fits"
    table = fits.BinTableHDU.from_columns([fits.Column("id", "K", array=[4, 5])])
    image = fits.CompImageHDU(np.zeros((8, 8), dtype=np.int16))
    fits.HDUList([fits.PrimaryHDU(), image, fits.ImageHDU([[1]]), table]).writeto(path)
    assert io_utils.scan_frame(path).collect()["id"].to_list() == [4, 5]
    assert _rows(CatalogueSource(name="a", is_local=True, path=path)) == 2
    with pytest.raises(InputError, match="HDU 2 of FITS file .* is not a table; its tables: 3"):
        io_utils.read_fits_batches(path, hdu=2)


def test_unreadable_inputs_are_input_errors(tmp_path):
    from astropy.io import fits

    from xmatcher.convert import convert

    junk = tmp_path / "junk.parquet"
    junk.write_bytes(b"not parquet")
    with pytest.raises(InputError, match="Could not read Parquet file"):
        io_utils.scan_frame(junk)
    with pytest.raises(InputError, match="Could not read the Parquet input"):
        convert(junk, tmp_path / "out.csv")
    for name in ("nope.parquet", "nope.csv", "nope.fits"):
        with pytest.raises(InputError, match="does not exist"):
            io_utils.scan_frame(tmp_path / name)

    twice = tmp_path / "twice.fits"
    columns = [fits.Column("id", "K", array=[1]), fits.Column("zz", "K", array=[2])]
    fits.BinTableHDU.from_columns(columns).writeto(twice)
    twice.write_bytes(twice.read_bytes().replace(b"'zz      '", b"'id      '"))
    with pytest.raises(InputError, match="several columns named 'id'"):
        io_utils.scan_frame(twice)


def test_a_string_column_without_width_is_read_as_nulls(tmp_path):
    """TFORM ``0A`` is valid FITS, which neither Torchfits reads nor Astropy writes."""
    rows = np.array([(1.0, 2.0), (3.0, 4.0)], dtype=[("ra", ">f8"), ("dec", ">f8")])
    header = fits.BinTableHDU(rows).header.copy()
    header["TFIELDS"] = 3
    header["TTYPE3"], header["TFORM3"] = "note", "0A"
    parts = (fits.PrimaryHDU().header.tostring().encode(), header.tostring().encode())
    path = tmp_path / "t.fits"
    path.write_bytes(b"".join(parts) + rows.tobytes().ljust(2880, b"\0"))
    frame = io_utils.scan_frame(path).collect()
    assert frame.to_dict(as_series=False) == {
        "ra": [1.0, 3.0],
        "dec": [2.0, 4.0],
        "note": [None, None],
    }
