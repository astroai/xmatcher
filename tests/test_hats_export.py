from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.cli import main
from xmatcher.exceptions import CrossMatchError, InputError
from xmatcher.hats_export import export_hats, scan_hats
from xmatcher.healpix import healpix29
from xmatcher.io_utils import scan_frame
from xmatcher.mirror import _write_hats_native
from xmatcher.sources import CatalogueSource


def _source(path: Path) -> CatalogueSource:
    return CatalogueSource(
        name="tiny",
        is_local=True,
        path=path,
        access_method="hats",
        access_identifier=str(path),
        ra_column="ra",
        dec_column="dec",
        id_column="id",
    )


@pytest.fixture()
def tiny_hats(tmp_path: Path) -> Path:
    frame = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "ra": [10.0, 20.0, 30.0],
            "dec": [0.0, 1.0, -1.0],
            "mag": [12.0, 13.0, 14.0],
        }
    )
    out = tmp_path / "tiny"
    _write_hats_native(frame, out, ra_column="ra", dec_column="dec")
    return out


def test_export_hats_to_parquet_round_trip(tiny_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "flat.parquet"
    stats = export_hats(_source(tiny_hats), out)
    assert stats["rows"] == 3
    assert stats["partitions"] >= 1
    assert set(stats["columns"]) >= {"id", "ra", "dec", "mag"}
    back = pl.read_parquet(out).sort("id")
    assert back.height == 3
    assert back["id"].to_list() == [1, 2, 3]
    assert back["mag"].to_list() == [12.0, 13.0, 14.0]


def test_export_hats_to_fits_round_trip(tiny_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "flat.fits"
    stats = export_hats(_source(tiny_hats), out)
    assert stats["rows"] == 3
    back = scan_frame(out).collect().sort("id")
    assert back.height == 3
    assert back["id"].to_list() == [1, 2, 3]
    assert set(back.columns) >= {"id", "ra", "dec", "mag"}


def test_export_hats_column_projection(tiny_hats: Path, tmp_path: Path) -> None:
    out = tmp_path / "narrow.parquet"
    stats = export_hats(_source(tiny_hats), out, columns=["id", "ra", "dec"])
    assert stats["columns"] == ["id", "ra", "dec"]
    back = pl.read_parquet(out)
    assert back.columns == ["id", "ra", "dec"]
    assert back.height == 3


def test_export_hats_rejects_missing_column(tiny_hats: Path, tmp_path: Path) -> None:
    with pytest.raises(CrossMatchError, match="has no column"):
        export_hats(_source(tiny_hats), tmp_path / "x.parquet", columns=["id", "nope"])


def test_export_hats_rejects_bad_suffix(tiny_hats: Path, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=r"\.parquet or \.fits"):
        export_hats(_source(tiny_hats), tmp_path / "x.csv")


def test_scan_hats_lazy_row_count(tiny_hats: Path) -> None:
    lf = scan_hats(tiny_hats)
    assert int(lf.select(pl.len()).collect().item()) == 3


def test_brackets_in_a_path_are_part_of_its_name(tiny_hats: Path, tmp_path: Path) -> None:
    tree = tiny_hats.rename(tmp_path / "tiny [v1]")
    (tree / "partition_info.csv").unlink()  # the partitions are then those of dataset/_metadata
    assert scan_hats(tree).collect().height == 3
    assert export_hats(tree, tmp_path / "flat [v1].parquet")["rows"] == 3


def test_cli_export_hats(tiny_hats: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "cli.parquet"
    assert main(["export-hats", str(tiny_hats), str(out), "--columns", "id,ra,dec"]) == 0
    captured = capsys.readouterr().out
    assert "3 rows" in captured
    back = pl.read_parquet(out).sort("id")
    assert back.columns == ["id", "ra", "dec"]
    assert back.height == 3


def test_export_hats_drops_healpix29_unless_kept(tmp_path: Path) -> None:
    from xmatcher.convert import convert

    src = tmp_path / "src.parquet"
    pl.DataFrame(
        {"id": [1, 2, 3], "ra": [10.0, 20.0, 30.0], "dec": [0.0, 1.0, -1.0]}
    ).write_parquet(src)
    tree = tmp_path / "indexed.hats"
    convert(src, tree)
    assert "_healpix_29" in scan_hats(tree).collect_schema().names()
    for suffix in (".parquet", ".fits"):
        dropped = export_hats(tree, tmp_path / f"drop{suffix}")
        assert dropped["columns"] == ["id", "ra", "dec"]
        assert scan_frame(tmp_path / f"drop{suffix}").collect_schema().names() == [
            "id",
            "ra",
            "dec",
        ]
        kept = export_hats(tree, tmp_path / f"keep{suffix}", keep_healpix29=True)
        assert "_healpix_29" in kept["columns"]
        assert "_healpix_29" in scan_frame(tmp_path / f"keep{suffix}").collect_schema().names()


def test_export_hats_fits_is_standard_table_with_nulls(tmp_path: Path) -> None:
    import torchfits.table as torchfits_table

    frame = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "ra": [10.0, 20.0, 30.0],
            "dec": [0.0, 1.0, -1.0],
            "flux": [1.5, None, 3.5],
            "nobs": pl.Series([4, None, 6], dtype=pl.Int32),
        }
    )
    tree = tmp_path / "nulls"
    _write_hats_native(frame, tree, ra_column="ra", dec_column="dec")
    out = tmp_path / "nulls.fits"
    stats = export_hats(_source(tree), out)
    assert stats["rows"] == 3
    back = torchfits_table.read_polars(str(out), hdu=1).sort("id")
    # One FITS column per data column: no Astropy ``<name>.mask`` companions.
    assert back.columns == stats["columns"]
    assert not any(c.endswith(".mask") for c in back.columns)
    assert back["nobs"].to_list() == [4, None, 6]
    assert back["flux"][1] is None or back["flux"][1] != back["flux"][1]  # null or NaN
    assert back["flux"][0] == 1.5 and back["flux"][2] == 3.5


@pytest.mark.parametrize("suffix", [".fits", ".parquet"])
def test_export_hats_refuses_an_existing_output_unless_overwrite(
    tiny_hats: Path, tmp_path: Path, suffix: str
) -> None:
    out = tmp_path / f"again{suffix}"
    export_hats(_source(tiny_hats), out)
    before = out.read_bytes()
    with pytest.raises(InputError, match="exists"):
        export_hats(_source(tiny_hats), out, columns=["id", "ra"])
    assert out.read_bytes() == before
    stats = export_hats(_source(tiny_hats), out, columns=["id", "ra"], overwrite=True)
    assert stats["columns"] == ["id", "ra"]
    assert scan_frame(out).collect_schema().names() == ["id", "ra"]


def test_cli_export_hats_overwrite(tiny_hats: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "cli.fits"
    assert main(["export-hats", str(tiny_hats), str(out)]) == 0
    assert main(["export-hats", str(tiny_hats), str(out)]) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert main(["export-hats", str(tiny_hats), str(out), "--overwrite", "--columns", "id"]) == 0
    assert scan_frame(out).collect_schema().names() == ["id"]


def test_export_hats_rejects_a_non_hats_input(tmp_path: Path, capsys) -> None:
    flat = tmp_path / "a.parquet"
    pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]}).write_parquet(flat)
    plain = tmp_path / "plain"
    plain.mkdir()
    for path in (flat, plain):
        with pytest.raises(CrossMatchError, match="not a HATS catalogue"):
            export_hats(path, tmp_path / "x.parquet")
        with pytest.raises(CrossMatchError, match="not a HATS catalogue"):
            scan_hats(path)
    assert main(["export-hats", str(flat), str(tmp_path / "x.parquet")]) == 1
    assert "not a HATS catalogue" in capsys.readouterr().err
    assert not (tmp_path / "x.parquet").exists()


def _empty_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "empty"
    _write_hats_native(
        pl.DataFrame(schema={"id": pl.Int64, "ra": pl.Float64, "dec": pl.Float64}),
        tree,
        ra_column="ra",
        dec_column="dec",
    )
    return tree


@pytest.mark.parametrize("suffix", [".parquet", ".fits"])
def test_export_hats_of_an_empty_catalogue_keeps_its_schema(tmp_path: Path, suffix: str) -> None:
    tree = _empty_tree(tmp_path)
    stats = export_hats(tree, tmp_path / f"empty{suffix}")
    assert (stats["rows"], stats["columns"]) == (0, ["id", "ra", "dec"])
    assert scan_frame(tmp_path / f"empty{suffix}").collect_schema().names() == ["id", "ra", "dec"]


@pytest.mark.parametrize("nrows", ["5", None])
def test_export_hats_refuses_a_tree_without_its_partitions(
    tmp_path: Path, nrows: str | None
) -> None:
    tree = _empty_tree(tmp_path)
    props = (tree / "hats.properties").read_text().replace("hats_nrows=0\n", "")
    (tree / "hats.properties").write_text(props + (f"hats_nrows={nrows}\n" if nrows else ""))
    with pytest.raises(CrossMatchError, match="missing its HATS data partitions"):
        export_hats(tree, tmp_path / "x.parquet")
    with pytest.raises(CrossMatchError, match="missing its HATS data partitions"):
        scan_hats(tree)


def test_unmirrored_remote_hint_fits_the_command(tmp_path: Path, monkeypatch) -> None:
    from xmatcher.hats_native import _hats_root

    monkeypatch.setenv("XMATCHER_CACHE_ROOT", str(tmp_path / "cache"))
    remote = CatalogueSource(
        name="far",
        is_local=False,
        access_method="hats",
        access_identifier="https://example.invalid/far",
    )
    with pytest.raises(CrossMatchError, match="ray-union"):
        _hats_root(remote)
    with pytest.raises(CrossMatchError) as exc:
        export_hats(remote, tmp_path / "x.parquet")
    assert "xmatcher sync hats:https://example.invalid/far" in str(exc.value)
    assert "ray-union" not in str(exc.value)


def test_the_index_of_a_row_is_that_of_its_stored_position(tmp_path: Path) -> None:
    """A 32-bit RA of -10 is stored as 350, some milliarcseconds from it: another small cell."""
    rng = np.random.default_rng(0)
    frame = pl.DataFrame(
        {
            "id": np.arange(20_000),
            "ra": rng.uniform(-10.001, -9.999, 20_000).astype("f4"),
            "dec": rng.uniform(-0.001, 0.001, 20_000).astype("f4"),
            "_healpix_29": np.zeros(20_000, dtype="i8"),
        }
    )
    _write_hats_native(frame, tmp_path / "t.hats", ra_column="ra", dec_column="dec", threshold=20)
    stored = scan_hats(_source(tmp_path / "t.hats")).collect()
    assert stored["ra"].is_between(349.9, 350.1).all()
    index = healpix29(stored["ra"].cast(pl.Float64), stored["dec"].cast(pl.Float64))
    assert (stored["_healpix_29"].to_numpy() == index).all()


def test_trees_in_a_directory_named_with_brackets_match_their_own_rows(tmp_path: Path) -> None:
    """``run [1]`` read the files of ``run 1``."""
    for name, shift in (("run 1", 1.0), ("run [1]", 0.0)):
        for tree in ("a", "b"):
            frame = pl.DataFrame({"ra": [10.0, 200.0], "dec": [5.0, -5.0]})
            frame = frame.with_columns(pl.col("dec") + shift, side=pl.lit(tree + name))
            _write_hats_native(
                frame, tmp_path / name / f"{tree}.hats", ra_column="ra", dec_column="dec"
            )
    root = tmp_path / "run [1]"
    matched = CrossMatch().crossmatch(root / "a.hats", root / "b.hats", radius_arcsec=1.0)
    assert set(matched["side"]) == {"arun [1]"} and set(matched["side_2"]) == {"brun [1]"}
    target = pl.DataFrame({"ra": [10.0], "dec": [5.0]})
    assert CrossMatch().crossmatch(root / "a.hats", target, radius_arcsec=1.0).height == 1


def test_a_partition_listed_without_rows_is_not_reported_as_unlisted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tree = tmp_path / "t.hats"
    frame = pl.DataFrame({"ra": [10.0, 100.0, 200.0], "dec": [5.0, -5.0, 45.0]})
    _write_hats_native(frame, tree, ra_column="ra", dec_column="dec")
    emptied = min(tree.rglob("Npix=*.parquet"))
    pl.read_parquet(emptied).head(0).write_parquet(emptied)
    order, pix = (int(part.partition("=")[2]) for part in (emptied.parts[-3], emptied.stem))
    index = pl.read_csv(tree / "partition_info.csv")
    here = (pl.col("Norder") == order) & (pl.col("Npix") == pix)
    index = index.with_columns(pl.when(here).then(0).otherwise("count").alias("count"))
    index.write_csv(tree / "partition_info.csv")
    assert scan_hats(_source(tree)).collect().height == 2
    assert not caplog.records
