"""Request options: one side-option table, keyword validation, column projection."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from xmatcher import CatalogueResolver, CrossMatch, MatchRequest, SideOverrides, write_frame
from xmatcher.exceptions import InputError, OptionError
from xmatcher.matchers import MatchSpec
from xmatcher.options import SIDE_SOURCE_OPTIONS


def test_side_overrides_follow_the_side_option_table():
    names = {f.name for f in dataclasses.fields(SideOverrides)}
    assert names == {*SIDE_SOURCE_OPTIONS, "columns", "endpoint"}
    side = SideOverrides.from_params(
        {"ra_column_2": "RA", "epoch_2": 2016.0, "ra_column_1": "x"}, 2
    )
    assert side.as_dict() == {"ra_column": "RA", "epoch": 2016.0}


def test_from_params_rejects_unknown_keywords():
    with pytest.raises(TypeError, match="radius"):
        MatchRequest.from_params("a.parquet", "b.parquet", radius=99)
    with pytest.raises(TypeError, match="ra_column_3"):
        MatchRequest.from_params("a.parquet", "b.parquet", ra_column_3="ra")


def test_columns_accept_names_and_reject_other_values():
    req = MatchRequest.from_params("a", "b", columns_1=("id", "ra"), columns_2="x, y")
    assert req.side1.columns == ["id", "ra"] and req.side2.columns == ["x", "y"]
    with pytest.raises(ValueError, match="columns_1"):
        MatchRequest.from_params("a", "b", columns_1=3)


@pytest.fixture
def wide_pair(tmp_path: Path) -> tuple[Path, Path]:
    n = 50
    rng = np.random.default_rng(1)
    ra = rng.uniform(10.0, 10.1, n)
    dec = rng.uniform(5.0, 5.1, n)
    extra = {f"x{i}": rng.normal(size=n) for i in range(5)}
    left = pl.DataFrame({"id": np.arange(n), "ra": ra, "dec": dec, "e_ra": np.full(n, 0.1),
                         "e_dec": np.full(n, 0.1), **extra})  # fmt: skip
    right = left.with_columns(pl.col("ra") + 1e-5)
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    left.write_parquet(a)
    right.write_parquet(b)
    return a, b


def test_columns_project_local_inputs(wide_pair):
    a, b = wide_pair
    out = CrossMatch().crossmatch(
        str(a), str(b), radius_arcsec=1.0, columns_1=["id"], columns_2=["id", "x0"]
    )
    # the coordinates are read for the match, and kept; the rest is dropped
    assert out.columns == ["id", "ra", "dec", "id_2", "ra_2", "dec_2", "x0", "sep_arcsec"]
    assert out.height == 50


def test_columns_keep_what_the_matcher_reads(wide_pair):
    a, b = wide_pair
    out = CrossMatch().crossmatch(
        str(a),
        str(b),
        radius_arcsec=1.0,
        match_method="scaled-positional-errors",
        ra_err_column_1="e_ra",
        dec_err_column_1="e_dec",
        ra_err_column_2="e_ra",
        dec_err_column_2="e_dec",
        columns_1=["id"],
        columns_2=["id"],
    )
    assert {"e_ra", "e_dec", "e_ra_2", "e_dec_2"} <= set(out.columns)
    assert not any(c.startswith("x") for c in out.columns)


def test_columns_naming_absent_columns_are_an_error(wide_pair):
    a, b = wide_pair
    with pytest.raises(InputError, match="columns_2 names columns not in .*: nope"):
        CrossMatch().crossmatch(str(a), str(b), radius_arcsec=1.0, columns_2=["id", "nope"])


def test_declared_error_columns_absent_from_the_data_are_an_error(wide_pair):
    a, b = wide_pair
    with pytest.raises(
        InputError, match="no column 'e_ra_typo' .positional error; did you mean e_ra"
    ):
        CrossMatch().crossmatch(
            str(a),
            str(b),
            radius_arcsec=1.0,
            match_method="scaled-positional-errors",
            engine="fast",
            ra_err_column_1="e_ra_typo",
            dec_err_column_1="e_dec",
            ra_err_column_2="e_ra",
            dec_err_column_2="e_dec",
        )


def test_an_explicit_endpoint_wins_over_the_table_id_heuristic(monkeypatch):
    resolver = CatalogueResolver()
    seen = []

    def record(table_id, *, endpoint, overrides=None):
        seen.append(endpoint)
        raise InputError("stop")

    monkeypatch.setattr(resolver, "source_from_table_id", record)
    for overrides in ({"endpoint": "noirlab"}, {}):
        with pytest.raises(InputError, match="stop"):
            resolver.resolve_source("J/A+A/600/A1", overrides)
    assert seen == ["noirlab", "vizier"]


def test_a_home_relative_path_resolves(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    pl.DataFrame({"ra": [1.0], "dec": [2.0]}).write_parquet(tmp_path / "x.parquet")
    src = CatalogueResolver().resolve_source("~/x.parquet")
    assert src.is_local and src.path == tmp_path / "x.parquet"


def test_fof_rejects_a_find_mode(wide_pair):
    from xmatcher.exceptions import CrossMatchError

    a, b = wide_pair
    with pytest.raises(CrossMatchError, match="fof_match cannot honor matches='best'"):
        CrossMatch().fof_match([str(a), str(b)], radius_arcsec=1.0, matches="best")


def test_cli_rejects_fof_with_union(wide_pair, capsys):
    from xmatcher.cli import main

    a, b = wide_pair
    with pytest.raises(SystemExit) as exc:
        main([str(a), str(b), "--fof", "--union"])
    assert exc.value.code == 2
    assert "choose one" in capsys.readouterr().err


def test_option_errors_are_one_family():
    from xmatcher import CrossMatchError, MatchSpec, OptionError, UnknownOptionError

    with pytest.raises(OptionError) as bad_value:
        MatchSpec(radius_arcsec=-1.0)
    assert isinstance(bad_value.value, (CrossMatchError, ValueError))
    with pytest.raises(UnknownOptionError) as unknown:
        MatchRequest.from_params("a", "b", radius=1.0)
    assert isinstance(unknown.value, (CrossMatchError, TypeError))


def test_tap_identifiers_resolve_configured_archives_and_their_credentials(monkeypatch):
    import xmatcher.resolver as resolver_module

    resolver = CatalogueResolver()
    sessions = []
    monkeypatch.setattr(
        resolver.auth_config, "get_auth_session", lambda archive: sessions.append(archive)
    )
    monkeypatch.setattr(
        resolver_module,
        "get_table_schema",
        lambda url, table, auth_session=None: {
            "columns_count": 3,
            "columns": pl.DataFrame({"column_name": ["objid", "ra", "dec"], "unit": [None] * 3}),
            "ra_column": "ra",
            "dec_column": "dec",
            "id_column": "objid",
            "tap_url": url,
        },
    )
    # A configured archive name, which the public-endpoint table did not know.
    src = resolver.resolve_source("tap:noao_datalab/my_schema.my_table")
    assert src.tap_url == "https://datalab.noirlab.edu/tap"
    assert sessions == ["noao_datalab"]
    with pytest.raises(InputError, match="Unknown TAP endpoint"):
        resolver.resolve_source("tap:nowhere/my_schema.my_table")


def test_crossmatch_closes_its_archive_sessions(monkeypatch):
    closed = []
    with CrossMatch() as cm:
        monkeypatch.setattr(cm.catalogues.auth_config, "close", lambda: closed.append(True))
    assert closed == [True]


def test_an_unknown_engine_is_refused_before_the_inputs_are_read():
    with pytest.raises(OptionError, match="engine must be one of auto, fast.*got 'bogus'"):
        CrossMatch().crossmatch("missing-1.csv", "missing-2.csv", radius_arcsec=1, engine="bogus")
    assert MatchRequest.from_params("a", "b", radius_arcsec=1, engine="FAST").engine == "fast"
    assert MatchRequest.from_params("a", "b", radius_arcsec=1, engine=None).engine == "auto"


def test_a_multi_catalogue_match_refuses_an_engine_it_does_not_run(tmp_path):
    with pytest.raises(OptionError, match="engine must be one of auto, fast.*got 'bogus'"):
        CrossMatch().union_match(["missing-1.csv", "missing-2.csv"], engine="bogus")
    with pytest.raises(
        OptionError, match="anchor_match runs with engine='ray-anchor', not 'stilts'"
    ):
        CrossMatch().anchor_match(["a.hats", "b.hats"], tmp_path / "out.hats", engine="stilts")


def test_column_lists_are_names_and_switches_are_booleans():
    """``prior_columns="mag"`` was read as three columns, and ``"false"`` as true."""
    spec = MatchRequest.from_params("a", "b", radius_arcsec=1, prior_columns="mag, g").spec
    assert spec.prior_columns == ["mag", "g"]
    assert MatchSpec(match_method="ml", ml_color_columns="g").ml_color_columns == ["g"]  # type: ignore[arg-type]
    for switch in ("id_join", "no_sync", "pm_prior", "require_motion"):
        with pytest.raises(OptionError, match=f"{switch} must be a boolean, got 'false'"):
            MatchRequest.from_params("a", "b", radius_arcsec=1, **{switch: "false"})


@pytest.mark.parametrize("engine", ["fast", "stilts", "ray"])
def test_an_id_join_refuses_a_positional_engine(engine):
    with pytest.raises(OptionError, match=f"engine='{engine}' has no effect with id_join"):
        MatchRequest.from_params("a", "b", id_join=True, engine=engine)
    assert MatchRequest.from_params("a", "b", id_join=True, engine="auto").id_join


@pytest.mark.parametrize("rows", [0, -5])
def test_hats_split_rows_is_a_row_count(tmp_path, rows):
    frame = pl.DataFrame({"ra": [1.0], "dec": [2.0]})
    out = tmp_path / "out.hats"
    with pytest.raises(OptionError, match="hats_split_rows must be at least 1"):
        CrossMatch().crossmatch(frame, frame, out, radius_arcsec=1, hats_split_rows=rows)
    assert not out.exists()


def test_a_union_refuses_a_memory_budget_it_cannot_apply(tmp_path):
    frame = pl.DataFrame({"ra": [1.0, 2.0], "dec": [2.0, 3.0]})
    write_frame(frame, tmp_path / "a.hats")
    write_frame(frame, tmp_path / "b.hats")
    inputs, out = [tmp_path / "a.hats", tmp_path / "b.hats"], tmp_path / "out.parquet"
    with pytest.raises(OptionError, match="HATS or remote inputs cannot honor memory_budget_bytes"):
        CrossMatch().union_match(inputs, out, radius_arcsec=1, memory_budget_bytes=4096)
    assert not out.exists()


@pytest.mark.parametrize("dec", [0.0, 30.0], ids=["pairs", "no-pair"])
@pytest.mark.parametrize("route", ["memory", "union", "id_join", "hats", "budget"])
def test_a_wrong_filter_is_an_error_whether_or_not_a_pair_is_found(tmp_path, route, dec):
    """It was checked on the pairs only, so a typing error gave an empty result."""
    left = pl.DataFrame({"key": [1, 2], "ra": [10.0, 20.0], "dec": [0.0, 1.0]})
    right = left.with_columns(pl.col("dec") + dec, pl.col("key") + int(dec))
    condition, matcher = {"post_match_filter": "nope > 1"}, CrossMatch()
    with pytest.raises(
        OptionError, match=r"unable to find column \"nope\". The columns are: "
    ) as e:
        if route == "memory":
            matcher.crossmatch(left, right, radius_arcsec=1, keep_rows="unmatched-1", **condition)
        elif route == "union":
            matcher.union_match([left, right], radius_arcsec=1, **condition)
        elif route == "id_join":
            keys = {"id_column_1": "key", "id_column_2": "key"}
            matcher.crossmatch(left, right, id_join=True, **keys, **condition)
        elif route == "hats":
            write_frame(left, tmp_path / "a.hats")
            write_frame(right, tmp_path / "b.hats")
            matcher.crossmatch(
                tmp_path / "a.hats", tmp_path / "b.hats", radius_arcsec=1, **condition
            )
        else:
            left.write_parquet(tmp_path / "a.parquet")
            right.write_parquet(tmp_path / "b.parquet")
            matcher.crossmatch(
                tmp_path / "a.parquet",
                tmp_path / "b.parquet",
                tmp_path / "out.parquet",
                radius_arcsec=1,
                memory_budget_bytes=10**7,
                **condition,
            )
    assert "_row" not in str(e.value) and "valid columns" not in str(e.value)


@pytest.mark.parametrize("dec", [0.0, 30.0], ids=["pairs", "no-pair"])
@pytest.mark.parametrize(
    "options, needs",
    [
        ({"probabilistic": True}, "probabilistic=True needs"),
        ({"prior_columns": ["mag"]}, "prior_columns need"),
        (
            {"match_method": "likelihood-ratio", "lr_magnitude_column": "mag"},
            "match_method='likelihood-ratio' needs",
        ),
    ],
)
def test_a_probability_needs_positional_errors_whether_or_not_a_pair_is_found(options, needs, dec):
    left = pl.DataFrame({"ra": [10.0, 20.0], "dec": [0.0, 1.0], "mag": [15.0, 16.0]})
    right = left.with_columns(pl.col("dec") + dec)
    with pytest.raises(OptionError, match=f"^{needs} the positional errors of both catalogues"):
        CrossMatch().crossmatch(left, right, radius_arcsec=1, **options)
