"""The engine capability matrix: one table drives every engine gate."""

from __future__ import annotations

import logging

import polars as pl
import pytest

from xmatcher import CrossMatch, MatchSpec, capabilities
from xmatcher.exceptions import CrossMatchError

_REQUEST_FEATURES = {"id_join", "columns", "region", "memory_budget"}


def test_every_limit_names_a_known_feature_with_a_reason():
    known = set(capabilities.spec_features(MatchSpec())) | _REQUEST_FEATURES
    for path in capabilities.PATHS.values():
        assert set(path.limits) <= known, path.name
        assert all(limit.reason for limit in path.limits.values()), path.name
        if path.on_gap != "raise":
            assert path.instead, path.name


def test_first_gap_names_the_feature_value_and_reason():
    gap = capabilities.first_gap("spill", capabilities.spec_features(MatchSpec(find="unique")))
    assert gap is not None and (gap.feature, gap.value) == ("find", "unique")
    assert gap.message() == (
        "bounded-memory matching cannot honor find='unique': unique and mutual are "
        "one-to-one over the whole candidate set"
    )
    assert capabilities.first_gap("spill", capabilities.spec_features(MatchSpec())) is None
    # Only the features given are checked.
    assert capabilities.first_gap("spill", {"pairwise_epochs": False}) is None


def test_fallback_gaps_obey_the_fallback_policy(caplog):
    features = capabilities.spec_features(MatchSpec(matcher="skyellipse"))
    with pytest.raises(CrossMatchError, match="engine='stilts' cannot honor matcher='skyellipse'"):
        capabilities.fall_back("stilts", features, "error")
    with caplog.at_level(logging.WARNING, logger="xmatcher.capabilities"):
        assert capabilities.fall_back("stilts", features, "warn")
    assert "running the fast engine instead" in caplog.text
    assert not capabilities.fall_back("stilts", capabilities.spec_features(MatchSpec()), "error")


def test_hard_gaps_raise_under_warn_and_reroutes_never_raise(caplog):
    with pytest.raises(CrossMatchError, match="cannot honor find='unique'"):
        capabilities.fall_back("spill", {"find": "unique"}, "warn")
    with caplog.at_level(logging.INFO, logger="xmatcher.capabilities"):
        assert capabilities.fall_back(
            "cds-server", capabilities.spec_features(MatchSpec()), "error"
        )
    assert "CDS XMatch cannot honor find='best'" in caplog.text


def test_server_side_refusal_names_the_requested_find_mode():
    """The CDS and TAP guards said find='best' whatever the mode asked for."""
    import polars as pl

    import xmatcher.remote_cds as rc
    from xmatcher.sources import CatalogueSource

    local = CatalogueSource(name="local", is_local=True, ra_column="ra", dec_column="dec")
    remote = CatalogueSource(name="viz", is_local=False, access_identifier="I/355/gaiadr3")
    with pytest.raises(CrossMatchError, match="CDS XMatch cannot honor find='unique'"):
        rc.cds_xmatch_local_remote(
            local,
            remote,
            pl.DataFrame({"ra": [1.0], "dec": [0.0]}).lazy(),
            MatchSpec(radius_arcsec=1.0, find="unique"),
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
    """ray-anchor takes join_type='all1' (refused before, although it writes
    a left join) and refuses inner and full-outer joins (accepted before and
    written as a left join)."""
    pytest.importorskip("ray")
    import xmatcher.ray_cluster as rc

    def validated(name):
        raise CrossMatchError("validated")

    monkeypatch.setattr(rc, "check_target", validated)
    cats = ["anchor.parquet", "survey.parquet"]
    out = tmp_path / "out.hats"
    for params in ({}, {"join_type": "all1"}):
        with pytest.raises(CrossMatchError, match="validated"):
            CrossMatch().anchor_match(cats, output_file=out, **params)
    for join in ("1and2", "1or2", "all"):
        with pytest.raises(CrossMatchError, match=f"cannot honor join_type='{join}'"):
            CrossMatch().anchor_match(cats, output_file=out, join_type=join)
    with pytest.raises(CrossMatchError, match="keeps the best counterpart per survey"):
        CrossMatch().anchor_match(cats, output_file=out, find="all")


@pytest.mark.parametrize(
    "params",
    [
        {"columns_1": ["ra", "dec"]},
        {"ra": 10.0, "dec": 0.0, "radius_deg": 0.1},
        {"memory_budget_bytes": 4096},
    ],
)
def test_engine_ray_routes_to_ray_union_only_when_it_honours_the_request(params):
    """These used to route to ray-union, which then refused them."""
    from xmatcher.crossmatch import _ray_union_takes

    cats = ["a.parquet", "b.parquet", "c.parquet"]
    assert _ray_union_takes(cats, "out.hats", {}, union_match=True)
    assert not _ray_union_takes(cats, "out.hats", params, union_match=True)


def test_multi_catalogue_memory_budget_is_refused_by_the_matrix():
    with pytest.raises(
        CrossMatchError, match="sequential multi-catalogue matching cannot honor memory_budget"
    ):
        CrossMatch().crossmatch_multi(["a.csv", "b.csv"], memory_budget_bytes=4096)


def _option_error_cases(tmp_path):
    cm = CrossMatch()
    hats = str(tmp_path / "out.hats")
    return {
        "capability gate": lambda: capabilities.require("spill", {"find": "unique"}),
        "fallback under error": lambda: capabilities.fall_back(
            "stilts", {"matcher": "skyellipse"}, "error"
        ),
        "check_match_params": lambda: cm.crossmatch_multi(["a.csv", "b.csv"], pairwise_epochs=True),
        "union join_type": lambda: cm.union_match(["a.csv", "b.csv"], join_type="1and2"),
        "nway filter_expr": lambda: cm.nway_match(["a.csv", "b.csv"], filter_expr="sep_arcsec < 1"),
        "ray-anchor output": lambda: cm.anchor_match(["a.csv", "b.csv"]),
        "ray-anchor lazy": lambda: cm.anchor_match(["a.csv", "b.csv"], hats, lazy=True),
        "ray-anchor vos output": lambda: cm.anchor_match(["a.csv", "b.csv"], "vos:x/out.hats"),
        "anchor_partitions": lambda: cm.union_match(["a.csv", "b.csv"], anchor_partitions=[1]),
        "ray-union output": lambda: cm.union_match(["a.csv", "b.csv"], engine="ray-union"),
        "ray-union find": lambda: cm.union_match(
            ["a.csv", "b.csv"], hats, engine="ray-union", find="best"
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "capability gate",
        "fallback under error",
        "check_match_params",
        "union join_type",
        "nway filter_expr",
        "ray-anchor output",
        "ray-anchor lazy",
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
        [remote, remote], {"ra": 1.0, "dec": 0.0, "radius_deg": 0.1}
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
