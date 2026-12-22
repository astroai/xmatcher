"""Tests for HATS source resolution and CrossMatch dispatch."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from xmatcher import CatalogueResolver, CrossMatch, hats_native, io_utils
from xmatcher.exceptions import CrossMatchError


@pytest.fixture
def cm():
    return CrossMatch()


@pytest.fixture
def resolver():
    return CatalogueResolver()


def test_resolve_source_hats_dir(resolver, tmp_path):
    """resolve_source detects a HATS directory via is_hats_dir."""
    hats_dir = tmp_path / "my_hats_cat"
    hats_dir.mkdir()
    (hats_dir / "properties").write_text("hats")

    src = resolver.resolve_source(str(hats_dir), {})
    assert src.access_method == "hats"
    assert src.access_identifier == str(hats_dir)
    assert not src.is_local


def test_resolve_source_hats_dir_with_overrides(resolver, tmp_path):
    """HATS dir resolution accepts ra/dec/id overrides."""
    hats_dir = tmp_path / "my_hats_cat"
    hats_dir.mkdir()
    (hats_dir / "properties").write_text("hats")

    src = resolver.resolve_source(
        str(hats_dir),
        {
            "ra_column": "raj2000",
            "dec_column": "dej2000",
            "id_column": "source_id",
        },
    )
    assert src.ra_column == "raj2000"
    assert src.dec_column == "dej2000"
    assert src.id_column == "source_id"


def test_hats_id_join_uses_keys_instead_of_positions(cm, tmp_path):
    left = pl.DataFrame({"ra": [20.0], "dec": [0.0], "left_id": [7]})
    right = pl.DataFrame({"ra": [20.0, 200.0], "dec": [0.0, 0.0], "right_id": [9, 7]})
    root = tmp_path / "left.hats"
    io_utils.write_hats(left, root)

    result = cm.crossmatch(root, right, id_join=True, id_column_1="left_id", id_column_2="right_id")

    assert result.select("left_id", "ra_2").rows() == [(7, 200.0)]
    assert "sep_arcsec" not in result.columns


def test_multi_id_join_uses_third_catalogue_key(cm, tmp_path):
    left = pl.DataFrame({"left_id": [7]})
    second = pl.DataFrame({"second_id": [7], "flux": [2.0]})
    third = pl.DataFrame({"ra": [200.0], "dec": [0.0], "third_id": [7], "flux": [3.0]})
    root = tmp_path / "third.hats"
    io_utils.write_hats(third, root)

    result = cm.crossmatch_multi(
        [left, second, root],
        id_join=True,
        id_column_1="left_id",
        id_column_2="second_id",
        id_column_3="third_id",
    )

    assert result.select("left_id", "flux", "flux_3").rows() == [(7, 2.0, 3.0)]


def test_local_hats_union_uses_sequential_default(cm, tmp_path):
    left, right = tmp_path / "left.hats", tmp_path / "right.hats"
    io_utils.write_hats(pl.DataFrame({"ra": [20.0], "dec": [0.0]}), left)
    io_utils.write_hats(pl.DataFrame({"ra": [200.0], "dec": [0.0]}), right)

    result = cm.union_match([left, right])

    assert set(result["_src_cats"]) == {"1", "2"}
    with pytest.raises(CrossMatchError, match="full-outer join types"):
        cm.union_match([left, right], keep_rows="matched")


def test_hats_match_uses_declared_errors_and_units(cm, tmp_path):
    left = pl.DataFrame({"ra": [20.0], "dec": [0.0], "sigma": [1.0]})
    right = left.with_columns(pl.col("ra") + 0.0001)
    root = tmp_path / "left.hats"
    io_utils.write_hats(left, root)

    result = cm.crossmatch(
        root,
        right,
        match_method="scaled-positional-errors",
        ra_err_column_1="sigma",
        dec_err_column_1="sigma",
        pos_err_units_1="mas",
        ra_err_column_2="sigma",
        dec_err_column_2="sigma",
        pos_err_units_2="mas",
    )

    assert result.is_empty()
    assert {"sigma", "sigma_2", "sep_arcsec"} <= set(result.columns)


def _stars(n, offset_arcsec, *, name):
    rng = np.random.default_rng(6)
    ra, dec = rng.uniform(40, 60, 1000)[:n], rng.uniform(-10, 10, 1000)[:n]
    return pl.DataFrame({name: np.arange(n), "ra": ra, "dec": dec + offset_arcsec / 3600.0})


@pytest.mark.parametrize("keep_rows", ["matched", "all-from-1", "unmatched-1", "all-sources"])
@pytest.mark.parametrize("trees", [(0,), (1,), (2,), (0, 1, 2)])
def test_multi_of_hats_trees_equals_the_match_of_frames(cm, tmp_path, keep_rows, trees):
    frames = [
        _stars(300, 0.0, name="a"),
        _stars(400, 0.2, name="b").tail(350),
        _stars(350, 0.4, name="c").tail(250),
    ]
    inputs = list(frames)
    for k in trees:
        inputs[k] = tmp_path / f"cat{k}.hats"
        io_utils.write_hats(frames[k], inputs[k], threshold=100)
    options = {"radius_arcsec": 1.0, "keep_rows": keep_rows, "matches": "all"}
    expected = cm.crossmatch_multi(frames, **options)
    got = cm.crossmatch_multi(inputs, **options)
    order = [c for c in ("a", "b", "c") if c in expected.columns]
    assert expected.height > 0
    assert_frame_equal(got.select(expected.columns).sort(order), expected.sort(order), abs_tol=1e-9)


def test_an_inner_multi_match_does_not_read_a_hats_catalogue_whole(cm, tmp_path, monkeypatch):
    root = tmp_path / "a.hats"
    io_utils.write_hats(_stars(300, 0.0, name="a"), root, threshold=100)

    def refuse(src):
        raise AssertionError(f"{src.name} was read whole")

    monkeypatch.setattr(hats_native, "load_hats_all", refuse)
    others = [_stars(300, 0.2, name="b"), _stars(300, 0.4, name="c")]
    assert cm.crossmatch_multi([root, others[0]], radius_arcsec=1.0).height == 300
    assert cm.crossmatch_multi([root, *others], radius_arcsec=1.0).height == 300


def test_is_hats_dir_multiple_markers(tmp_path):
    """is_hats_dir detects any of the known HATS markers."""
    for marker in io_utils._HATS_MARKERS:
        d = tmp_path / f"test_{marker}"
        d.mkdir()
        (d / marker).write_text("x")
        assert io_utils.is_hats_dir(d), f"marker {marker!r} not detected"

    d = tmp_path / "empty"
    d.mkdir()
    assert not io_utils.is_hats_dir(d)
