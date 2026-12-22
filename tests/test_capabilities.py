"""The engine capability matrix: one table drives every engine gate."""

from __future__ import annotations

import logging

import polars as pl
import pytest

from xmatcher import CrossMatch, MatchSpec, capabilities
from xmatcher.exceptions import CrossMatchError, OptionError

_REQUEST_FEATURES = {"id_join", "columns", "region", "memory_budget"}


def test_every_limit_names_a_known_feature_with_a_reason():
    known = set(capabilities.spec_features(MatchSpec())) | _REQUEST_FEATURES
    for path in capabilities.PATHS.values():
        assert set(path.limits) <= known, path.name
        assert all(limit.reason for limit in path.limits.values()), path.name
        if path.on_gap != "raise":
            assert path.instead, path.name


def test_first_gap_names_the_feature_value_and_reason():
    gap = capabilities.first_gap("spill", capabilities.spec_features(MatchSpec(matches="unique")))
    assert gap is not None and (gap.feature, gap.value) == ("matches", "unique")
    assert gap.message() == (
        "bounded-memory matching cannot honor matches='unique': unique and mutual are "
        "one-to-one over the whole candidate set"
    )
    assert capabilities.first_gap("spill", capabilities.spec_features(MatchSpec())) is None
    # Only the features given are checked.
    assert capabilities.first_gap("spill", {"pairwise_epochs": False}) is None


@pytest.mark.parametrize("path", ["stilts", "astropy", "ray"])
def test_an_engine_is_never_substituted_for_the_one_asked_for(path):
    with pytest.raises(
        OptionError, match=f"engine='{path}' cannot honor match_method='likelihood-ratio'"
    ):
        capabilities.require(path, {"match_method": "likelihood-ratio"})


def test_hard_gaps_raise_and_reroutes_are_logged(caplog):
    with pytest.raises(OptionError, match="cannot honor matches='unique'"):
        capabilities.reroutes("spill", {"matches": "unique"})
    with caplog.at_level(logging.INFO, logger="xmatcher.capabilities"):
        assert capabilities.reroutes("cds-server", capabilities.spec_features(MatchSpec()))
    assert "CDS XMatch cannot honor matches='best'" in caplog.text
    assert not capabilities.reroutes("cds-server", {"matches": "all"})


def test_server_side_refusal_names_the_requested_find_mode():
    """The CDS and TAP guards said matches='best' whatever the mode asked for."""
    import polars as pl

    import xmatcher.remote_cds as rc
    from xmatcher.sources import CatalogueSource

    local = CatalogueSource(name="local", is_local=True, ra_column="ra", dec_column="dec")
    remote = CatalogueSource(name="viz", is_local=False, access_identifier="I/355/gaiadr3")
    with pytest.raises(CrossMatchError, match="CDS XMatch cannot honor matches='unique'"):
        rc.cds_xmatch_local_remote(
            local,
            remote,
            pl.DataFrame({"ra": [1.0], "dec": [0.0]}).lazy(),
            MatchSpec(radius_arcsec=1.0, matches="unique"),
        )


@pytest.mark.parametrize(
    ("method", "engine", "path"),
    [
        ("crossmatch", None, "fast"),
        ("crossmatch", "ray-union", "ray-union"),
        ("crossmatch_multi", "ray", "sequential"),
        ("union_match", None, "sequential"),
        ("anchor_match", None, "ray-anchor"),
        ("fof_match", None, "fof"),
        ("nway_match", None, "nway"),
    ],
)
def test_method_path(method, engine, path):
    assert capabilities.method_path(method, engine) == path


def test_ray_anchor_writes_a_left_join(tmp_path, monkeypatch):
    """ray-anchor takes keep_rows='all-from-1' (refused before, although it writes
    a left join) and refuses inner and full-outer joins (accepted before and
    written as a left join)."""
    pytest.importorskip("ray")
    import xmatcher.ray_cluster as rc

    def validated(name):
        raise CrossMatchError("validated")

    monkeypatch.setattr(rc, "check_target", validated)
    cats = [str(tmp_path / name) for name in ("anchor.parquet", "survey.parquet")]
    for path in cats:
        pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]}).write_parquet(path)
    out = tmp_path / "out.hats"
    for params in ({}, {"keep_rows": "all-from-1"}):
        with pytest.raises(CrossMatchError, match="validated"):
            CrossMatch().anchor_match(cats, output_file=out, **params)
    for join in ("matched", "all-sources"):
        with pytest.raises(CrossMatchError, match=f"cannot honor keep_rows='{join}'"):
            CrossMatch().anchor_match(cats, output_file=out, keep_rows=join)
    with pytest.raises(CrossMatchError, match="keeps the best counterpart per survey"):
        CrossMatch().anchor_match(cats, output_file=out, matches="all")


@pytest.mark.parametrize(
    "params",
    [
        {"columns_1": ["ra", "dec"]},
        {"cone_ra_deg": 10.0, "cone_dec_deg": 0.0, "cone_radius_deg": 0.1},
        {"memory_budget_bytes": 4096},
        {"matches": None},  # the best counterpart, as with the other engines
    ],
)
def test_engine_ray_routes_to_ray_union_only_when_it_honours_the_request(params):
    """These used to route to ray-union, which then refused them."""
    from xmatcher.crossmatch import _ray_union_takes

    cats = ["a.parquet", "b.parquet", "c.parquet"]
    every = {"matches": "all"}
    assert _ray_union_takes(cats, "out.hats", every, union_match=True)
    assert not _ray_union_takes(cats, "out.hats", every | params, union_match=True)


def test_multi_catalogue_memory_budget_is_refused_by_the_matrix():
    with pytest.raises(
        CrossMatchError, match="sequential multi-catalogue matching cannot honor memory_budget"
    ):
        CrossMatch().crossmatch_multi(["a.csv", "b.csv", "c.csv"], memory_budget_bytes=4096)


def _option_error_cases(tmp_path):
    cm = CrossMatch()
    hats = str(tmp_path / "out.hats")
    return {
        "capability gate": lambda: capabilities.require("spill", {"matches": "unique"}),
        "engine without the matcher": lambda: capabilities.require(
            "stilts", {"match_method": "error-ellipse"}
        ),
        "check_match_params": lambda: cm.crossmatch_multi(
            ["a.csv", "b.csv", "c.csv"], pairwise_epochs=True
        ),
        "union keep_rows": lambda: cm.union_match(["a.csv", "b.csv"], keep_rows="matched"),
        "nway post_match_filter": lambda: cm.nway_match(
            ["a.csv", "b.csv"], post_match_filter="sep_arcsec < 1"
        ),
        "ray-anchor output": lambda: cm.anchor_match(["a.csv", "b.csv"]),
        "ray-anchor vos output": lambda: cm.anchor_match(["a.csv", "b.csv"], "vos:x/out.hats"),
        "anchor_partitions": lambda: cm.union_match(["a.csv", "b.csv"], anchor_partitions=[1]),
        "ray-union output": lambda: cm.union_match(["a.csv", "b.csv"], engine="ray-union"),
        "ray-union find": lambda: cm.union_match(
            ["a.csv", "b.csv"], hats, engine="ray-union", matches="best"
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "capability gate",
        "engine without the matcher",
        "check_match_params",
        "union keep_rows",
        "nway post_match_filter",
        "ray-anchor output",
        "ray-anchor vos output",
        "anchor_partitions",
        "ray-union output",
        "ray-union find",
    ],
)
def test_option_combinations_are_option_errors(tmp_path, case):
    """An option combination no path runs is a usage error (CLI exit status 2)."""
    from xmatcher.exceptions import OptionError

    with pytest.raises(OptionError):
        _option_error_cases(tmp_path)[case]()


def test_union_auto_route_is_one_decision(monkeypatch):
    """union_match and the CLI plan ask the same function whether a union of
    remote surveys runs as ray-union."""
    from xmatcher.cli import plan
    from xmatcher.sources import CatalogueSource

    remote = CatalogueSource(
        name="r", is_local=False, access_method="tap", tap_url="https://x", access_identifier="t"
    )
    local = CatalogueSource(name="l", is_local=True, ra_column="ra", dec_column="dec")
    assert capabilities.remote_union([remote, remote], {})
    assert not capabilities.remote_union([remote, local], {})
    assert not capabilities.remote_union([remote, remote], {"engine": "fast"})
    assert not capabilities.remote_union(
        [remote, remote], {"cone_ra_deg": 1.0, "cone_dec_deg": 0.0, "cone_radius_deg": 0.1}
    )

    monkeypatch.setattr(capabilities, "remote_union", lambda sources, params: True)
    route = plan._route(CrossMatch(), "union_match", {}, None, ["a", "b"], [local, local], None)
    assert route == "ray-union"
    with pytest.raises(CrossMatchError, match="Full-sky unions of remote surveys"):
        CrossMatch().union_match(["a.csv", "b.csv"])


def test_columns_on_hats_inputs_are_an_option_error(tmp_path):
    from xmatcher import mirror
    from xmatcher.exceptions import OptionError

    frame = pl.DataFrame({"id": [1], "ra": [10.0], "dec": [0.0]})
    mirror._write_hats_native(frame, tmp_path / "t.hats", ra_column="ra", dec_column="dec")
    frame.write_parquet(tmp_path / "f.parquet")
    with pytest.raises(OptionError, match="matching HATS inputs cannot honor columns_N"):
        CrossMatch().crossmatch(
            str(tmp_path / "t.hats"), str(tmp_path / "f.parquet"), columns_1=["id"]
        )
