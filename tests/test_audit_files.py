"""Audit regressions: what files, trees and remote tables hold is what a match reads."""

import json
import logging
import sys
import types

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest

from xmatcher import CrossMatch, InputError, StiltsError, UnknownCatalogueError
from xmatcher.convert import convert
from xmatcher.csv_input import scan_csv
from xmatcher.hats_export import export_hats
from xmatcher.healpix import healpix29
from xmatcher.io_utils import write_frame
from xmatcher.matchers import MatchSpec
from xmatcher.sources import CatalogueSource


def _field(n=40, seed=1, **columns):
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {"id": np.arange(n), "ra": rng.uniform(0, 360, n), "dec": rng.uniform(-80, 80, n)} | columns
    )


def _tree(frame, path):
    source = path.with_suffix(".parquet")
    frame.write_parquet(source)
    convert(source, path)
    return path


def _partitions(root):
    return sorted((root / "dataset").rglob("Npix=*.parquet"))


# ----------------------------------------------------------------- HATS output
def test_a_match_written_to_hats_is_indexed_by_its_own_positions(tmp_path):
    """The input's _healpix_29 is another catalogue's, and null in unmatched rows."""
    left, right = _field(), _field(seed=2)
    tree = _tree(right, tmp_path / "right.hats")
    out = tmp_path / "out.hats"
    CrossMatch().crossmatch(left, tree, out, radius_arcsec=60_000, matches="all")
    CrossMatch().crossmatch(
        tree, left, tmp_path / "union.hats", radius_arcsec=5.0, keep_rows="all-sources"
    )
    for root, ra, dec in (
        (out, "ra", "dec"),
        (tmp_path / "union.hats", "_union_ra", "_union_dec"),
    ):
        for file in _partitions(root):
            part = pl.read_parquet(file)
            expected = healpix29(part[ra].to_numpy(), part[dec].to_numpy())
            assert part["_healpix_29"].to_list() == expected.tolist() == sorted(expected)


def test_hats_output_wraps_right_ascensions(tmp_path):
    frame = pl.DataFrame({"ra": [-10.0, 360.0, 350.0, -1e-20], "dec": [1.0, 2.0, 3.0, 4.0]})
    write_frame(frame, tmp_path / "written.hats")
    for root in (tmp_path / "written.hats", _tree(frame, tmp_path / "converted.hats")):
        rows = pl.concat([pl.read_parquet(f, columns=["ra", "dec"]) for f in _partitions(root)])
        assert rows.sort("dec")["ra"].to_list() == [350.0, 0.0, 350.0, 0.0]


def test_convert_checks_the_coordinates_of_a_hats_output(tmp_path):
    from astropy.table import Table

    table = Table({"ra": [1.0, 2.0], "dec": [0.5, 0.5]}, units={"ra": "rad", "dec": "rad"})
    table.write(tmp_path / "rad.fits")
    with pytest.raises(InputError, match="is in rad; xmatcher reads it in deg"):
        convert(tmp_path / "rad.fits", tmp_path / "rad.hats")
    # The unit stays with the column of a Parquet copy.
    convert(tmp_path / "rad.fits", tmp_path / "rad.parquet")
    with pytest.raises(InputError, match="is in rad; xmatcher reads it in deg"):
        CrossMatch().crossmatch(tmp_path / "rad.parquet", _field(), radius_arcsec=1.0)
    (tmp_path / "text.csv").write_text("ra,dec\n10:00:00.0,+02:00:00\n")
    with pytest.raises(InputError, match="convert sexagesimal text first"):
        convert(tmp_path / "text.csv", tmp_path / "text.hats")


def test_a_damaged_partition_is_named(tmp_path):
    root = _tree(_field(), tmp_path / "tree.hats")
    file = _partitions(root)[-1]
    file.write_bytes(file.read_bytes()[:200])
    with pytest.raises(InputError, match=f"partition .*{file.name}: the file is damaged"):
        CrossMatch().crossmatch(root, _field(), radius_arcsec=1.0)
    with pytest.raises(InputError, match=file.name):
        convert(root, tmp_path / "copy.parquet")
    with pytest.raises(InputError, match=file.name):
        export_hats(root, tmp_path / "export.parquet")


def test_a_directory_that_is_no_hats_catalogue_is_not_called_missing(tmp_path):
    (tmp_path / "tree.hats").mkdir()
    with pytest.raises(InputError, match="directory without the properties file"):
        CrossMatch().crossmatch(tmp_path / "tree.hats", _field(), radius_arcsec=1.0)
    with pytest.raises(UnknownCatalogueError, match="not a file"):
        CrossMatch().crossmatch("no_such_catalogue", _field(), radius_arcsec=1.0)


# ------------------------------------------------------------------- FITS, CSV
@pytest.mark.parametrize("batch_rows", [3, 1000])
def test_null_booleans_survive_fits(tmp_path, batch_rows):
    flags = [True, None, False, None, True, None, False]
    frame = pl.DataFrame({"flag": flags, "full": [True] * 7, "n": range(7)})
    frame.write_parquet(tmp_path / "in.parquet")
    convert(tmp_path / "in.parquet", tmp_path / "t.fits")
    convert(tmp_path / "t.fits", tmp_path / "out.parquet", batch_rows=batch_rows)
    assert pl.read_parquet(tmp_path / "out.parquet").equals(frame, null_equal=True)


@pytest.mark.parametrize("comma", [",", ", "])
def test_csv_identifiers_keep_their_leading_zeros(tmp_path, comma):
    path = tmp_path / "ids.csv"
    rows = [["id", "n", "big"], ["00123", "0", "18446744073709551615"], ["007", "-3", "5"]]
    path.write_text("\n".join(comma.join(row) for row in rows) + "\n")
    frame = scan_csv(path).collect()
    assert frame["id"].to_list() == ["00123", "007"]
    assert frame["n"].to_list() == [0, -3]
    assert frame["big"].dtype == pl.UInt64 and frame["big"][0] == 2**64 - 1


@pytest.mark.parametrize("comma", [",", ", "])
def test_csv_comment_lines_below_the_header_are_refused(tmp_path, comma):
    path = tmp_path / "comments.csv"
    path.write_text(f"id{comma}ra\n1{comma}10\n# trailing comment\n2{comma}11\n")
    with pytest.raises(InputError, match="comment lines below its header"):
        scan_csv(path)
    path.write_text(f"id{comma}ra\n#1{comma}10\n#2{comma}11\n")  # names, not comments
    assert scan_csv(path).collect()["id"].to_list() == ["#1", "#2"]


# ------------------------------------------------------------------ CDS X-Match
@pytest.mark.parametrize("local_first", [True, False])
def test_cds_xmatch_keeps_columns_that_share_the_service_names(monkeypatch, local_first):
    """Re-matching a CDS result, against a table with ``ra`` and ``dec`` columns."""
    from astropy.table import Table

    import xmatcher.remote_cds as rc

    class FakeXMatch:
        def query(self, cat1, cat2, max_distance, colRA1, colDec1):
            assert not {"ra", "dec", "angDist"} & set(cat1.colnames)
            return Table(
                {
                    "angDist": [0.1, 0.2],
                    **{name: cat1[name] for name in cat1.colnames},
                    "ra": [1.5, 2.5],
                    "dec": [1.5, 2.5],
                }
            )

    module = types.ModuleType("astroquery.xmatch")
    module.XMatch = FakeXMatch
    monkeypatch.setitem(sys.modules, "astroquery.xmatch", module)
    local = pl.DataFrame({"ra": [1.0, 2.0], "dec": [1.0, 2.0], "angDist": [99.0, 98.0]})
    out = rc.cds_xmatch_local_remote(
        CatalogueSource(name="mine", is_local=True, ra_column="ra", dec_column="dec"),
        CatalogueSource(
            name="viz", is_local=False, access_method="cds_xmatch", access_identifier="I/355"
        ),
        local.lazy(),
        MatchSpec(radius_arcsec=2.0, matches="all"),
        local_first=local_first,
    )
    mine, theirs = ("", "_2") if local_first else ("_2", "")
    assert out["sep_arcsec"].to_list() == [0.1, 0.2]
    assert out["angDist"].to_list() == [99.0, 98.0]
    assert out[f"ra{mine}"].to_list() == [1.0, 2.0]
    assert out[f"ra{theirs}"].to_list() == [1.5, 2.5]


# ---------------------------------------------------------------- large matches
def test_a_ray_union_output_can_be_resumed_through_every_method(tmp_path, monkeypatch):
    """Its directory holds the run's chunks and state, not only a HATS tree."""
    inputs = [str(_tree(_field(seed=k), tmp_path / f"c{k}.hats")) for k in (1, 2)]
    out = _tree(_field(), tmp_path / "out.hats")
    (out / "chunks").mkdir()
    (out / "resume.state").write_text("{}")
    calls = []
    cm = CrossMatch()
    monkeypatch.setattr(cm, "_ray_union_multi", lambda *args, **kwargs: calls.append(args[1]))
    options = {"radius_arcsec": 1.0, "engine": "ray-union"}
    cm.union_match(inputs, out, **options)
    cm.crossmatch(*inputs, out, **options)
    cm.crossmatch_multi(inputs, out, **options)
    assert calls == [out, out, out]
    # Another engine would replace the whole directory.
    with pytest.raises(InputError, match="contains other files"):
        cm.union_match(inputs, out, radius_arcsec=1.0)


def test_the_spill_runs_the_configured_stilts(tmp_path):
    for k in (1, 2):
        _field(200, seed=k).write_parquet(tmp_path / f"{k}.parquet")
    cm = CrossMatch(stilts_cmd_base=str(tmp_path / "no-stilts"))
    with pytest.raises(StiltsError, match="no-stilts"):
        cm.crossmatch(
            tmp_path / "1.parquet",
            tmp_path / "2.parquet",
            tmp_path / "out.parquet",
            radius_arcsec=60_000,
            matches="all",
            engine="stilts",
            memory_budget_bytes=200_000,
        )


def test_the_drift_prior_is_suggested_only_where_it_applies():
    frame = _field(3, pmra=[1.0, None, 1.0], pmdec=[1.0, None, 1.0])
    motion = {"pm_ra_column_1": "pmra", "pm_dec_column_1": "pmdec", "epoch_1": 2000.0}
    with pytest.raises(Exception, match="fill_missing_motion") as error:
        CrossMatch().crossmatch(
            frame, frame, radius_arcsec=1.0, target_epoch=2016.0, require_motion=True, **motion
        )
    assert "pm_prior" not in str(error.value)


def test_ray_anchor_plans_a_survey_without_rows(tmp_path):
    from xmatcher.ray_anchor import build_anchor_plan

    sources = [
        CatalogueSource(name=name, is_local=False, access_method="hats", path=root)
        for name, root in (
            ("anchor", _tree(_field(), tmp_path / "anchor.hats")),
            ("empty", _tree(_field().clear(), tmp_path / "empty.hats")),
        )
    ]
    plan = build_anchor_plan(
        sources[0], sources[1:], sep_arcsec=1.0, out_dir=str(tmp_path / "out.hats")
    )
    assert plan.surveys[0].partitions == [] and "ra_empty" in plan.surveys[0].final_cols


def test_ray_union_says_when_the_combination_cap_applies(caplog):
    from xmatcher.ray_union import _block_combos

    near = (np.full(5, 10.0), np.arange(5) * 1e-5)
    with caplog.at_level(logging.WARNING):
        _block_combos(
            np.array([10.0]),
            np.array([0.0]),
            np.array([0]),
            [near, near],
            radius_arcsec=5.0,
            max_combinations_per_source=9,
            centre_label=1,
            cat_labels=[2, 3],
        )
    assert "1 sources have more counterpart combinations" in caplog.text


def test_parquet_files_without_units_declare_none(tmp_path):
    from xmatcher.io_utils import parquet_units

    _field().write_parquet(tmp_path / "plain.parquet")
    assert parquet_units(tmp_path / "plain.parquet") == {}
    assert pq.read_schema(tmp_path / "plain.parquet").names[0] == "id"


@pytest.fixture
def fits_pair(tmp_path):
    """Two FITS tables with errors of 100 mas: one pair 0.9 arcsec apart, one 0.05 arcsec."""
    from astropy.table import Table

    paths = []
    for name, offsets in (("a", [0.0, 0.0]), ("b", [0.9 / 3600, 0.05 / 3600])):
        table = Table({"id": [1, 2], "ra": [10.0, 20.0], "dec": offsets, "e": [100.0, 100.0]})
        table["ra"].unit = table["dec"].unit = "deg"
        table["e"].unit = "mas"
        paths.append(tmp_path / f"{name}.fits")
        table.write(paths[-1])
    return paths


def test_a_hats_tree_keeps_the_units_of_its_columns(tmp_path, fits_pair):
    """Errors in mas were read as arcsec from a tree, and an unrelated pair matched."""
    from xmatcher.hats_project import project_hats

    for path in fits_pair:
        tree = path.with_suffix(".hats")
        convert(path, tree)
        project_hats(tree, path.with_suffix(".narrow.hats"), ["id", "ra", "dec", "e"])
        export_hats(tree, path.with_suffix(".parquet"))
    options = {f"{axis}_err_column_{i}": "e" for axis in ("ra", "dec") for i in (1, 2)}
    for suffix in (".fits", ".hats", ".narrow.hats", ".parquet"):
        pair = [path.with_suffix(suffix) for path in fits_pair]
        found = CrossMatch().crossmatch(
            *pair, radius_arcsec=1.0, match_method="scaled-positional-errors", **options
        )
        assert found["id"].to_list() == [2], suffix


def test_a_hats_tree_in_other_units_is_refused_or_read_in_them(tmp_path, fits_pair):
    from xmatcher import CatalogueResolver
    from xmatcher.user_config import bundled_config_path, load_config_file

    path = fits_pair[0]
    tree = path.with_suffix(".hats")
    convert(path, tree)
    with pytest.raises(
        InputError, match="Column 'e' of .* is in mas; xmatcher reads it in mas / yr"
    ):
        CrossMatch().crossmatch(
            tree, tree, radius_arcsec=1.0, pm_ra_column_1="e", pm_dec_column_1="e"
        )
    entry = {"archive": "hats", "service_id": "hats_service", "access_identifier": str(tree)}
    entry |= {"ra_column": "ra", "dec_column": "dec", "ra_err_column": "e", "dec_err_column": "e"}
    archives = load_config_file(bundled_config_path())["archives"]
    config = tmp_path / "c.yaml"
    config.write_text(json.dumps({"archives": archives, "catalogues": {"mine": entry}}))
    assert CatalogueResolver(config).resolve_source("mine").pos_err_units == "mas"
