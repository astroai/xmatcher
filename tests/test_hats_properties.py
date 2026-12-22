"""One properties builder for every HATS tree xmatcher writes (audit 2026-12-21 Q5)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from xmatcher import CatalogueResolver, mirror, ray_union
from xmatcher.community import read_properties
from xmatcher.convert import convert
from xmatcher.exceptions import CrossMatchError, InputError, OptionError
from xmatcher.hats_export import scan_hats
from xmatcher.hats_project import _projected_props
from xmatcher.hats_properties import (
    TREE_METADATA,
    format_epoch,
    hats_properties,
    partition_rel,
    properties_epoch,
    write_hats_metadata,
)
from xmatcher.sources import CatalogueSource


def _frame(n: int = 40) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "id": np.arange(n, dtype=np.int64),
            "ra": rng.uniform(0, 360, n),
            "dec": rng.uniform(-80, 80, n),
            "g": rng.uniform(15, 20, n),
        }
    )


@pytest.mark.parametrize(
    ("props", "epoch"),
    [
        ({"hats_coordinate_epoch": "J2016.0"}, 2016.0),
        ({"hats_coordinate_epoch": "2015.5"}, 2015.5),
        ({"hats_epoch": "J2000"}, 2000.0),
        ({"hats_coordinate_epoch": "J2016.0", "hats_epoch": "J2000"}, 2016.0),
        ({}, None),
    ],
)
def test_properties_epoch_reads_both_keys(props: dict[str, str], epoch: float | None) -> None:
    assert properties_epoch(props) == epoch


def test_properties_epoch_rejects_a_besselian_epoch() -> None:
    with pytest.raises(ValueError, match="not a Julian-year epoch"):
        properties_epoch({"hats_epoch": "B1950"})
    assert format_epoch(2016.25) == "J2016.25"
    assert format_epoch(2016.0) == "J2016.0"


def test_builder_keeps_only_descriptive_inherited_keys() -> None:
    props = hats_properties(
        name="union",
        ra_column="_union_ra",
        dec_column="_union_dec",
        epoch=None,
        inherited={
            "obs_collection": "gaia",
            "obs_title": "Gaia DR3",
            "hats_epoch": "J2016.0",
            "hats_nrows": "1812",
            "hats_cols_survey_id": "source_id",
            "hats_max_rows": "1000000",
            "moc_sky_fraction": "1.0",
            "hats_nested": "True",
        },
    )
    assert props == {
        "obs_collection": "union",
        "obs_title": "Gaia DR3",
        "dataproduct_type": "object",
        "hats_ordering": "NESTED",
        "hats_col_ra": "_union_ra",
        "hats_col_dec": "_union_dec",
    }


def test_native_writer_records_name_epoch_ids_and_replaces_stale_metadata(
    tmp_path: Path,
) -> None:
    out = tmp_path / "tree"
    (out / "dataset").mkdir(parents=True)
    (out / "properties").write_text("obs_collection=old\nhats_nrows=999\n")
    pl.DataFrame({"Norder": [0], "Npix": [1], "count": [999]}).write_parquet(
        out / "partition_info.parquet"
    )
    mirror._write_hats_native(
        _frame(),
        out,
        ra_column="ra",
        dec_column="dec",
        threshold=10,
        name="mycat",
        epoch=2016.0,
        survey_id=["id"],
    )
    assert not (out / "properties").exists()
    assert not (out / "partition_info.parquet").exists()
    props = read_properties(out)
    assert props is not None
    assert props["obs_collection"] == "mycat"
    assert props["hats_coordinate_epoch"] == "J2016.0"
    assert "hats_epoch" not in props
    assert props["hats_cols_survey_id"] == "id"
    assert props["hats_version"] == "v1.0"
    assert props["hats_nrows"] == "40"

    import hats

    assert hats.read_hats(out).catalog_name == "mycat"

    with pytest.raises(CrossMatchError, match=r"\['nope'\]"):
        mirror._write_hats_native(
            _frame(), tmp_path / "bad", ra_column="ra", dec_column="dec", survey_id=["nope"]
        )


def test_native_writer_without_an_epoch_records_none(tmp_path: Path) -> None:
    mirror._write_hats_native(_frame(), tmp_path / "t", ra_column="ra", dec_column="dec")
    props = read_properties(tmp_path / "t")
    assert props is not None
    assert props["obs_collection"] == "t"
    assert "hats_coordinate_epoch" not in props and "hats_epoch" not in props


def test_mirrored_local_catalogue_records_its_name_and_epoch(tmp_path: Path) -> None:
    path = tmp_path / "input.parquet"
    _frame().write_parquet(path)
    src = CatalogueSource(
        name="mycat",
        is_local=True,
        path=path,
        ra_column="ra",
        dec_column="dec",
        id_column="id",
        epoch=2015.5,
    )
    mirrored = mirror.ensure_mirrored(src, cache_root=str(tmp_path / "cache"))
    assert mirrored.path is not None
    props = read_properties(Path(mirrored.path))
    assert props is not None
    assert props["obs_collection"] == "mycat"
    assert props["hats_coordinate_epoch"] == "J2015.5"
    assert props["hats_cols_survey_id"] == "id"


def test_converted_tree_records_the_epoch_given_or_its_sources(tmp_path: Path) -> None:
    """convert records hats_coordinate_epoch, and the readers and qa-hats use it."""
    from xmatcher.epoch_window import _reference_epoch
    from xmatcher.hats_qa import qa_hats

    _frame().write_parquet(tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "cat.hats", hats_split_rows=10, epoch=2016.0)
    props = read_properties(tmp_path / "cat.hats")
    assert props is not None and props["hats_coordinate_epoch"] == "J2016.0"
    assert properties_epoch(props) == 2016.0
    assert _reference_epoch(props, None) == 2016.0  # epoch_candidates' reference epoch
    report = qa_hats(tmp_path / "cat.hats", tmp_path / "qa")
    assert report["layers"]["layer4_astrometry"]["epoch"]["static_epoch_jyear"] == 2016.0
    # A HATS source's epoch is kept, and the same epoch may be given again.
    convert(tmp_path / "cat.hats", tmp_path / "again.hats")
    convert(tmp_path / "cat.hats", tmp_path / "same.hats", epoch=2016.0)
    for name in ("again.hats", "same.hats"):
        assert read_properties(tmp_path / name)["hats_coordinate_epoch"] == "J2016.0"  # type: ignore[index]


def test_convert_refuses_an_epoch_it_cannot_record_truthfully(tmp_path: Path) -> None:
    _frame().write_parquet(tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "cat.hats", epoch=2016.0)
    with pytest.raises(InputError, match="differs from the epoch the HATS source declares"):
        convert(tmp_path / "cat.hats", tmp_path / "other.hats", epoch=2000.0)
    with pytest.raises(OptionError, match="only in a HATS output"):
        convert(tmp_path / "in.parquet", tmp_path / "out.parquet", epoch=2016.0)
    with pytest.raises(OptionError, match="Julian year in 1000-3000"):
        convert(tmp_path / "in.parquet", tmp_path / "jd.hats", epoch=2457389.0)
    with pytest.raises(OptionError, match="finite"):
        convert(tmp_path / "in.parquet", tmp_path / "nan.hats", epoch=float("nan"))
    assert not (tmp_path / "other.hats").exists() and not (tmp_path / "out.parquet").exists()
    # A source epoch that is not a Julian year is copied as written, never replaced.
    props = tmp_path / "cat.hats" / "hats.properties"
    props.write_text(props.read_text().replace("hats_coordinate_epoch=J2016.0", "hats_epoch=B1950"))
    convert(tmp_path / "cat.hats", tmp_path / "b1950.hats")
    assert read_properties(tmp_path / "b1950.hats")["hats_epoch"] == "B1950"  # type: ignore[index]
    with pytest.raises(InputError, match="B1950"):
        convert(tmp_path / "cat.hats", tmp_path / "j.hats", epoch=1950.0)


def test_writer_keeps_the_schema_of_a_tree_without_partitions(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema([("ra", pa.float64()), ("dec", pa.float64()), ("id", pa.int64())])
    props = hats_properties(name="empty", ra_column="ra", dec_column="dec", epoch=None)
    assert write_hats_metadata(tmp_path / "t", [], props, schema=schema) == {
        "rows": 0,
        "partitions": 0,
    }
    assert pq.read_schema(tmp_path / "t" / "dataset" / "_common_metadata").equals(schema)
    assert not (tmp_path / "t" / "dataset" / "_metadata").exists()
    assert read_properties(tmp_path / "t")["hats_nrows"] == "0"  # type: ignore[index]


def test_writer_refuses_a_twice_listed_or_missing_partition(tmp_path: Path) -> None:
    out = tmp_path / "t"
    path = out / "dataset" / partition_rel(0, 4)
    path.parent.mkdir(parents=True)
    pl.DataFrame({"ra": [1.0], "dec": [2.0]}).write_parquet(path)
    with pytest.raises(CrossMatchError, match="twice"):
        write_hats_metadata(out, [(0, 4, 1), (0, 4, 1)], {"obs_collection": "t"})
    with pytest.raises(CrossMatchError, match="not a file"):
        write_hats_metadata(out, [(0, 4, 1), (0, 5, 1)], {"obs_collection": "t"})
    with pytest.raises(CrossMatchError, match="expected 2"):
        write_hats_metadata(out, [(0, 4, 2)], {"obs_collection": "t"})


def test_converted_tree_names_its_index_and_no_epoch(tmp_path: Path) -> None:
    _frame().write_parquet(tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "cat.hats", hats_split_rows=10)
    props = read_properties(tmp_path / "cat.hats")
    assert props is not None
    assert props["obs_collection"] == "cat"
    assert props["hats_version"] == "v1.0"
    assert props["hats_col_healpix"] == "_healpix_29"
    assert props["hats_col_healpix_order"] == "29"
    assert props["hats_max_rows"] == "10"
    assert "hats_order" not in props
    assert "hats_coordinate_epoch" not in props


class _RemoteStorage:
    """A non-local storage (``vos:``-like) that stages files in from a dict."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files

    def stage_in(self, rel: str, local: Path) -> None:
        if rel in self.files:
            local.write_text(self.files[rel])


def test_union_reads_a_remote_hub_properties(tmp_path: Path, monkeypatch) -> None:
    files = {"cats/gaia/hats.properties": "hats_coordinate_epoch=J2016.0\nobs_title=Gaia\n"}
    monkeypatch.setattr(ray_union, "open_storage", lambda root: _RemoteStorage(files))
    hub = SimpleNamespace(root="vos:project/hats", rel="cats/gaia", name="gaia", epoch=None)
    plan = SimpleNamespace(catalogues=[hub], target_epoch=None)
    props = ray_union._union_props(plan, tmp_path / "u")  # type: ignore[arg-type]
    assert props["hats_coordinate_epoch"] == "J2016.0"
    assert props["obs_title"] == "Gaia"


def test_union_mismatch_cleanup_and_writer_drop_every_old_index() -> None:
    assert {"partition_info.parquet", "properties", "hats.properties"} <= set(TREE_METADATA)


def test_projection_keeps_ids_only_when_every_part_is_selected() -> None:
    src = CatalogueSource(name="ls", is_local=True, ra_column="ra", dec_column="dec")
    props = {
        "obs_collection": "legacysurvey",
        "hats_col_ra": "ra",
        "hats_col_dec": "dec",
        "hats_cols_survey_id": "RELEASE BRICKID OBJID",
        "hats_coordinate_epoch": "J2019.0",
        "hats_nrows": "10",
    }
    narrow = _projected_props(props, ["ra", "dec", "OBJID", "flux_g"], source=src)
    assert "hats_cols_survey_id" not in narrow
    assert narrow["hats_cols_default"] == "ra dec OBJID flux_g"
    assert narrow["hats_coordinate_epoch"] == "J2019.0"
    assert narrow["obs_collection"] == "legacysurvey"
    assert "hats_nrows" not in narrow
    wide = _projected_props(props, ["ra", "dec", "RELEASE", "BRICKID", "OBJID"], source=src)
    assert wide["hats_cols_survey_id"] == "RELEASE BRICKID OBJID"
    b1950 = _projected_props({**props, "hats_coordinate_epoch": "B1950"}, ["ra", "dec"], source=src)
    assert b1950["hats_coordinate_epoch"] == "B1950"


@pytest.mark.parametrize(
    "method, target",
    [
        ("crossmatch", 2016.0),
        ("crossmatch", None),
        ("crossmatch_multi", 2016.0),
        ("fof_match", 2016.0),
        ("nway_match", 2016.0),
    ],
)
def test_a_hats_match_output_records_the_epoch_of_its_positions(
    tmp_path: Path, method: str, target: float | None
) -> None:
    """The output keeps catalogue positions, so its epoch is the catalogue's, not the target."""
    from xmatcher import CrossMatch

    shift = 16 * 1000 / 3.6e6  # 16 yr at 1"/yr
    frames = {
        "a": pl.DataFrame(
            {
                "id": [1],
                "ra": [10.0],
                "dec": [0.0],
                "pmra": [1000.0],
                "pmdec": [0.0],
            }
        ),
        "b": pl.DataFrame({"sid": [1], "ra": [10.0 + shift], "dec": [0.0]}),
        "c": pl.DataFrame({"tid": [1], "ra": [10.0 + shift], "dec": [1e-5]}),
    }
    for name, frame in frames.items():
        frame.write_parquet(tmp_path / f"{name}.parquet")
    paths = [str(tmp_path / f"{name}.parquet") for name in frames]
    kw: dict = {"radius_arcsec": 2.0, "pm_ra_column_1": "pmra", "pm_dec_column_1": "pmdec"}
    kw["epoch_1"] = 2000.0
    if target is not None:
        kw["target_epoch"] = target
    if method == "nway_match":
        kw |= {f"default_pos_error_arcsec_{i}": 0.1 for i in (1, 2, 3)}
    args = (paths[0], paths[1]) if method == "crossmatch" else (paths,)
    out = tmp_path / "out.hats"
    getattr(CrossMatch(), method)(*args, output_file=str(out), **kw)
    props = read_properties(out)
    assert props is not None
    assert properties_epoch(props) == 2000.0
    if target is not None:  # it matched where the star was at the target epoch
        assert set(scan_hats(out).select("ra").collect()["ra"]) == {10.0}


def test_a_local_hats_tree_resolves_with_its_declared_columns_and_epoch(tmp_path: Path) -> None:

    frame = _frame().rename({"ra": "RAdeg", "dec": "DEdeg"})
    frame.write_parquet(tmp_path / "in.parquet")
    convert(
        tmp_path / "in.parquet",
        tmp_path / "cat.hats",
        ra_column="RAdeg",
        dec_column="DEdeg",
        epoch=2016.0,
    )
    resolver = CatalogueResolver()
    src = resolver.resolve_source(str(tmp_path / "cat.hats"), {})
    assert (src.ra_column, src.dec_column, src.epoch) == ("RAdeg", "DEdeg", 2016.0)
    assert resolver.resolve_source(str(tmp_path / "cat.hats"), {"epoch": 2000.0}).epoch == 2000.0
    # A declared epoch that is not a Julian year needs an explicit one.
    props = tmp_path / "cat.hats" / "hats.properties"
    props.write_text(props.read_text().replace("hats_coordinate_epoch=J2016.0", "hats_epoch=B1950"))
    with pytest.raises(InputError, match="B1950"):
        resolver.resolve_source(str(tmp_path / "cat.hats"), {})
    assert resolver.resolve_source(str(tmp_path / "cat.hats"), {"epoch": 1950.0}).epoch == 1950.0
