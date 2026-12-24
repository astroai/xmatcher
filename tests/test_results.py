"""What a match returns: each row once, input values unchanged, one meaning per column.

Every test is a use that once gave a wrong table without a word.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.convert import convert
from xmatcher.exceptions import OptionError
from xmatcher.sources import CatalogueSource

ARCSEC = 1.0 / 3600.0


def catalogue(name: str, offsets: dict[int, float], **columns: float) -> pl.DataFrame:
    """Sources ``k`` at RA 10° + k/100, moved north by their offset in arcsec."""
    return pl.DataFrame(
        {
            f"{name}_id": list(offsets),
            "ra": [10.0 + 0.01 * k for k in offsets],
            "dec": [offset * ARCSEC for offset in offsets.values()],
            **{key: [value] * len(offsets) for key, value in columns.items()},
        }
    )


@pytest.fixture(scope="module")
def cm() -> CrossMatch:
    return CrossMatch()


@pytest.fixture(scope="module")
def abc() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    return (
        catalogue("a", {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}),
        catalogue("b", {0: 0.3, 1: 0.4, 7: 0.0}),
        catalogue("c", {0: 0.5, 2: 0.6, 7: 0.2, 9: 0.0}),
    )


def test_a_result_matched_again_keeps_its_first_separations(cm, abc):
    a, b, c = abc
    first = cm.crossmatch(a, b, keep_rows="all-from-1")
    again = cm.crossmatch(first, c, keep_rows="all-from-1").sort("a_id")
    assert again["sep_arcsec_1"].round(3).to_list() == [0.3, 0.4, None, None]
    # Sources 1 and 3 have no counterpart in c: no separation either.
    assert again["sep_arcsec"].round(3).to_list() == [0.5, None, 0.6, None]


def test_a_chain_has_one_separation_per_catalogue(cm, abc):
    chain = cm.crossmatch_multi(list(abc), keep_rows="all-from-1").sort("a_id")
    assert chain["sep_arcsec_2"].round(3).to_list() == [0.3, 0.4, None, None]
    assert chain["sep_arcsec_3"].round(3).to_list() == [0.5, None, 0.6, None]
    assert "sep_arcsec" not in chain.columns


def test_a_union_has_each_source_once_and_no_internal_columns(cm, abc):
    union = cm.union_match(list(abc))
    members = {
        (row["a_id"], row["b_id"], row["c_id"]): row["_src_cats"]
        for row in union.iter_rows(named=True)
    }
    assert members == {
        (0, 0, 0): "1+2+3",
        (1, 1, None): "1+2",
        (2, None, 2): "1+3",
        (3, None, None): "1",
        (None, 7, 7): "2+3",
        (None, None, 9): "3",
    }
    assert not [name for name in union.columns if "accum" in name]


@pytest.mark.parametrize("engine", ["fast", "astropy"])
@pytest.mark.parametrize("matches", ["best", "all"])
@pytest.mark.parametrize(
    ("keep_rows", "expected"),
    [
        ("matched", {(0, 0), (1, 1)}),
        ("all-from-1", {(0, 0), (1, 1), (2, None), (3, None)}),
        ("all-from-2", {(0, 0), (1, 1), (None, 7)}),
        ("all-sources", {(0, 0), (1, 1), (2, None), (3, None), (None, 7)}),
    ],
)
def test_kept_rows_with_positional_errors(cm, abc, engine, matches, keep_rows, expected):
    errors = {f"default_pos_error_arcsec_{k}": 0.2 for k in (1, 2)}
    got = cm.crossmatch(
        *abc[:2],
        match_method="scaled-positional-errors",
        engine=engine,
        matches=matches,
        keep_rows=keep_rows,
        **errors,
    )
    assert set(got.select("a_id", "b_id").iter_rows()) == expected
    assert got.height == len(expected)


@pytest.mark.skipif(shutil.which("stilts") is None, reason="needs STILTS")
def test_stilts_keeps_the_unmatched_rows(cm, abc):
    errors = {f"default_pos_error_arcsec_{k}": 0.2 for k in (1, 2)}
    options = {"match_method": "scaled-positional-errors", "matches": "all", **errors}
    for keep_rows in ("all-from-1", "all-sources", "unmatched-2"):
        fast, stilts = (
            cm.crossmatch(*abc[:2], engine=engine, keep_rows=keep_rows, **options)
            for engine in ("fast", "stilts")
        )
        order = [name for name in ("a_id", "b_id") if name in fast.columns]
        assert stilts.columns == fast.columns
        assert stilts.select(order).sort(order).equals(fast.select(order).sort(order))


def test_a_filter_reads_the_separation_and_decides_what_is_unmatched(cm, abc):
    a, b, _ = abc
    kept = cm.crossmatch(a, b, keep_rows="all-from-1", post_match_filter="sep_arcsec < 0.35")
    got = {row["a_id"]: row["b_id"] for row in kept.iter_rows(named=True)}
    assert got == {0: 0, 1: None, 2: None, 3: None}


def test_a_filter_of_a_chain_reads_every_catalogue(cm, abc):
    kept = cm.crossmatch_multi(
        list(abc), post_match_filter="sep_arcsec_3 - sep_arcsec_2 < 0.25 AND b_id = c_id"
    )
    assert kept["a_id"].to_list() == [0]


def test_a_target_epoch_leaves_the_catalogue_positions(cm):
    moving = catalogue("m", {0: 0.0, 1: 0.0}, pmra=0.0, pmdec=1000.0)
    later = catalogue("l", {0: 10.0, 1: 10.0})
    result = cm.crossmatch(
        moving,
        later,
        target_epoch=2010.0,
        epoch_1=2000.0,
        epoch_2=2010.0,
        pm_ra_column_1="pmra",
        pm_dec_column_1="pmdec",
    )
    assert result["sep_arcsec"].to_numpy() == pytest.approx([0.0, 0.0], abs=1e-4)
    assert result["dec"].to_list() == [0.0, 0.0]
    assert result["dec_2"].to_list() == later["dec"].to_list()


def test_rows_joined_by_identifier_come_in_the_order_of_the_first_catalogue(cm):
    left = pl.DataFrame({"id": [5, 3, 9, 1], "x": [0, 1, 2, 3]})
    right = pl.DataFrame({"id": [1, 9, 5], "y": [10, 20, 30]})
    options = {"id_join": True, "id_column_1": "id", "id_column_2": "id"}
    inner = cm.crossmatch(left, right, **options)
    assert inner["id"].to_list() == [5, 9, 1]
    assert inner["y"].to_list() == [30, 20, 10]
    outer = cm.crossmatch(left, right, keep_rows="all-from-1", **options)
    assert outer["id"].to_list() == [5, 9, 1, 3]  # the pairs, then the unmatched rows
    assert set(outer.columns) == set(inner.columns)


def test_a_source_without_a_position_is_unmatched(cm, abc, caplog):
    a, b, _ = abc
    a = a.with_columns(ra=pl.when(pl.col("a_id") == 1).then(None).otherwise("ra"))
    result = cm.crossmatch(a, b, keep_rows="all-from-1")
    assert {row["a_id"]: row["b_id"] for row in result.iter_rows(named=True)} == {
        0: 0,
        1: None,
        2: None,
        3: None,
    }
    assert "1 " in caplog.text and "position" in caplog.text


def test_each_step_of_a_union_uses_the_errors_of_the_sources_it_compares(cm):
    # b is precise and c is not: b-c pairs 1.5 arcsec apart match only with c's error.
    a = catalogue("a", {0: 0.0}, err=0.05)
    b = catalogue("b", {0: 0.0, 5: 0.0}, err=0.05)
    c = catalogue("c", {5: 1.5}, err=0.8)
    options = {f"{axis}_err_column_{k}": "err" for axis in ("ra", "dec") for k in (1, 2, 3)}
    options |= {f"pos_err_units_{k}": "arcsec" for k in (1, 2, 3)}
    union = cm.union_match(
        [a, b, c], radius_arcsec=5.0, match_method="scaled-positional-errors", **options
    )
    assert set(union.select("a_id", "b_id", "c_id").iter_rows()) == {(0, 0, None), (None, 5, 5)}


def hats(frame: pl.DataFrame, path: Path) -> Path:
    source = path.with_suffix(".parquet")
    frame.write_parquet(source)
    convert(source, path)
    return path


def test_an_empty_hats_catalogue_still_returns_the_rows_of_the_other(cm, abc, tmp_path):
    empty = hats(abc[0].clear(), tmp_path / "empty.hats")
    result = cm.crossmatch(empty, abc[1], keep_rows="all-sources")
    assert sorted(result["b_id"].to_list()) == [0, 1, 7]
    assert result["a_id"].null_count() == 3


def remote(name: str) -> CatalogueSource:
    return CatalogueSource(
        name=name,
        is_local=False,
        access_method="tap",
        access_identifier=f"{name}.main",
        tap_url="https://tap.example.org",
        ra_column="ra",
        dec_column="dec",
        id_column=f"{name}_id",
    )


@pytest.fixture
def downloads(cm, monkeypatch):
    """Serve ``sky`` in place of the archive; the list holds the regions asked for."""
    import xmatcher.remote_tap as remote_tap

    sky = catalogue("r", {0: 0.1, 1: 0.1, 7: 0.1, 9: 0.1})
    regions: list[tuple[float, float, float]] = []

    def download(src, *, ra, dec, radius_deg, **_):
        regions.append((ra, dec, radius_deg))
        return sky.filter((pl.col("ra") - ra).abs() <= radius_deg)

    monkeypatch.setattr(remote_tap, "download_from_tap", download)
    return regions


def test_a_hats_catalogue_is_matched_with_a_remote_one(cm, abc, tmp_path, downloads):
    tree = hats(abc[0], tmp_path / "a.hats")
    result = cm.crossmatch(tree, remote("r"))
    assert sorted(result["a_id"].to_list()) == [0, 1]
    assert downloads


def test_a_remote_catalogue_of_a_union_covers_every_local_one(cm, downloads):
    # Source 9 is only in the second catalogue, far from the first one's sources.
    a, b = catalogue("a", {0: 0.0, 1: 0.0}), catalogue("b", {9: 0.0})
    union = cm.union_match([a, b, remote("r")])
    rows = set(union.select("a_id", "b_id", "r_id").iter_rows())
    assert {(0, None, 0), (1, None, 1), (None, 9, 9)} <= rows


def test_an_interrupted_outer_match_on_disk_resumes(tmp_path, monkeypatch):
    from xmatcher import out_of_core

    left, right = tmp_path / "a.parquet", tmp_path / "b.parquet"
    # Two groups of sources, 150 degrees apart: at least two zones.
    text = pl.lit("x" * 100).alias("text")  # more than the budget holds
    a = catalogue("a", {k: 0.0 for k in range(30)}).with_columns(text)
    b = catalogue("b", {k: 0.2 for k in range(10, 40)}).with_columns(text)
    pl.concat([a, a.with_columns(pl.col("dec") + 60, pl.col("ra") + 150)]).write_parquet(left)
    pl.concat([b, b.with_columns(pl.col("dec") + 60, pl.col("ra") + 150)]).write_parquet(right)
    out, scratch = tmp_path / "out.parquet", tmp_path / "scratch"

    def run() -> CrossMatch:
        cm = CrossMatch()
        cm.crossmatch(
            left,
            right,
            output_file=out,
            keep_rows="all-sources",
            memory_budget_bytes=4096,
            partition_order=2,
            scratch_dir=str(scratch),
        )
        return cm

    real, zones = out_of_core._match_partition_pair, []

    def fail_in_second_zone(left_path, *args, **kwargs):
        zones.append(str(left_path))
        if len(set(zones)) == 2:
            raise KeyboardInterrupt
        return real(left_path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(out_of_core, "_match_partition_pair", fail_in_second_zone)
        with pytest.raises(KeyboardInterrupt):
            run()
    stats = run().last_spill_stats
    assert stats is not None and stats["partitions_resumed"] >= 1
    result = pl.read_parquet(out)
    assert (result.height, result["sep_arcsec"].count()) == (80, 40)


def test_a_union_with_one_error_per_catalogue_missing_is_refused(cm, abc):
    with pytest.raises(OptionError, match="error"):
        cm.union_match(list(abc), match_method="scaled-positional-errors", ra_err_column_1="ra")
