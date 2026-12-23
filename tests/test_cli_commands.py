"""Subcommand table, usage validation and the discovery/config commands.

No network: TAP calls go through monkeypatched ``discover_tables`` /
``get_table_schema`` fakes.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import polars as pl
import pytest
import yaml

import xmatcher.cli.catalogues as cli
import xmatcher.discovery as discovery
from xmatcher import CatalogueResolver, io_utils
from xmatcher.cli import COMMANDS, completion, main, split_subcommand
from xmatcher.cli.common import Console
from xmatcher.sources import CatalogueSource

# ── C8 / C14: one subcommand table ──────────────────────────────────────────


def test_command_table_drives_dispatch_parsers_help_and_completions(capsys):
    catalogues, endpoints = ["gaia"], ["vizier"]
    scripts = {
        "bash": completion.emit_bash(COMMANDS, catalogues, endpoints),
        "zsh": completion.emit_zsh(COMMANDS, catalogues, endpoints),
        "fish": completion.emit_fish(COMMANDS, catalogues, endpoints),
    }
    with pytest.raises(SystemExit):
        main(["--help"])
    top_help = capsys.readouterr().out
    for name, command in COMMANDS.items():
        assert split_subcommand([name, "x"]) == (name, ["x"])
        assert command.parser().prog == f"xmatcher {name}"
        assert f"  {name} " in top_help
        for shell, script in scripts.items():
            assert name in script, f"{shell} completion is missing {name}"
    # zsh described every command, including the late additions.
    for name in ("export-hats", "qa-hats", "help"):
        assert f"'{name}:" in scripts["zsh"]


def test_help_command_prints_top_level_help(capsys):
    assert main(["help"]) == 0
    out = capsys.readouterr().out
    assert "usage: xmatcher" in out
    assert "export-hats" in out


def test_help_command_prints_one_command_help(capsys):
    assert main(["help", "sync"]) == 0
    assert "usage: xmatcher sync" in capsys.readouterr().out


def test_help_command_rejects_unknown_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["help", "bogus"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "command", [["convert", "in.fits", "out.hats"], ["qa-hats", "out.hats", "-o", "qa"]]
)
def test_config_is_not_accepted_where_it_is_not_used(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([*command, "--config", "x.yaml"])
    assert exc.value.code == 2
    assert "--config" in capsys.readouterr().err


def test_list_hats_refresh_forces_a_registry_query(monkeypatch, capsys):
    import xmatcher.hats_registry as registry

    seen = []

    def fake_catalogues(*, refresh=False):
        seen.append(refresh)
        return {"two_mass": [{"short_name": "two_mass", "url": "https://example.org/2mass"}]}

    monkeypatch.setattr(registry, "hats_catalogues", fake_catalogues)
    assert main(["list", "--hats"]) == 0
    assert main(["list", "--hats", "--refresh"]) == 0
    assert seen == [False, True]
    assert "two_mass" in capsys.readouterr().out


def test_list_refresh_without_hats_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["list", "--refresh"])
    assert exc.value.code == 2


def test_project_hats_rejects_a_plain_file(tmp_path, capsys):
    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"ra": [1.0], "dec": [2.0]}).write_parquet(plain)
    rc = main(["project-hats", str(plain), str(tmp_path / "out"), "--columns", "ra,dec"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "plain file" in err
    assert "xmatcher convert" in err
    assert not (tmp_path / "out").exists()


# ── C4: numeric options are usage errors ────────────────────────────────────


@pytest.mark.parametrize(
    "argv",
    [
        ["sync", "gaia", "--rate-limit-rps", "-1"],
        ["sync", "gaia", "--rate-limit-rps", "nan"],
        ["sync", "gaia", "--workers", "0"],
        ["sync", "gaia", "--hats-split-rows", "0"],
        ["sync", "gaia", "--fresh-after", "-1"],
        ["sync", "gaia", "--min-free-gib", "-1"],
        ["project-hats", "src", "out", "--columns", "ra", "--hats-split-rows", "0"],
        ["project-hats", "src", "out", "--columns", "ra", "--rate-limit-rps", "-0.5"],
        ["convert", "in.fits", "out.hats", "--batch-rows", "0"],
        ["convert", "in.fits", "out.hats", "--hats-split-rows", "-3"],
        ["convert", "in.fits", "out.hats", "--hats-max-order", "30"],
        ["qa-hats", "out.hats", "--sample-parts", "0"],
        ["qa-hats", "out.hats", "--epoch", "inf"],
        ["search", "gaia", "--timeout", "0"],
    ],
)
def test_out_of_range_numeric_options_exit_two(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def _remote_hats_source() -> CatalogueSource:
    return CatalogueSource(
        name="remote",
        is_local=False,
        access_method="hats",
        access_identifier="https://example.org/hats/remote",
        ra_column="ra",
        dec_column="dec",
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"workers": 0}, "workers"),
        ({"workers": 1.5}, "workers"),
        ({"page_size": 0}, "page_size"),
        ({"hats_split_rows": -1}, "hats_split_rows"),
        ({"rate_limit_rps": -1.0}, "rate_limit_rps"),
        ({"rate_limit_rps": math.nan}, "rate_limit_rps"),
        ({"fresh_after": -0.1}, "fresh_after"),
        ({"min_free_gib": math.inf}, "min_free_gib"),
    ],
)
def test_sync_catalogue_validates_options_before_io(tmp_path, kwargs, message):
    from xmatcher.mirror import sync_catalogue

    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match=message):
        sync_catalogue(_remote_hats_source(), cache_root=str(cache), **kwargs)
    assert not cache.exists()


# ── C6: sync --output-dir ignores the cache, replica and community roots ────


def test_sync_output_dir_skips_replicas_and_labels_the_target(tmp_path, monkeypatch, capsys):
    import xmatcher.mirror as mirror
    import xmatcher.storage as storage
    from xmatcher.mirror import SyncStats

    def no_cache_roots(*args, **kwargs):
        raise AssertionError("cache roots must not be resolved with --output-dir")

    monkeypatch.setattr(storage, "all_cache_roots", no_cache_roots)
    seen = {}

    def fake_sync(src, **kwargs):
        seen.update(kwargs)
        return SyncStats()

    monkeypatch.setattr(mirror, "sync_catalogue", fake_sync)
    monkeypatch.setattr(mirror, "resolve_hats_tree_root", lambda url: url)
    out = tmp_path / "direct"
    rc = main(["sync", "hats:https://example.org/hats/remote", "--output-dir", str(out)])
    assert rc == 0
    assert seen["output_dir"] == str(out)
    assert seen["replica_roots"] == []
    assert seen["cache_root"] is None


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["a", "b"], "a single catalogue at a time"),
        (["a", "--cache-root", "cache"], "--cache-root has no effect with --output-dir"),
    ],
)
def test_sync_output_dir_usage_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["sync", *argv, "--output-dir", "out"])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_sync_catalogue_output_dir_headroom_names_the_output_directory(tmp_path, monkeypatch):
    import xmatcher.storage as storage
    from xmatcher.mirror import sync_catalogue

    labels = []

    def fake_headroom(path, min_free_gib, label):
        labels.append(label)
        raise RuntimeError("stop")

    monkeypatch.setattr(storage, "assert_headroom", fake_headroom)
    out = tmp_path / "direct"
    with pytest.raises(RuntimeError, match="stop"):
        sync_catalogue(_remote_hats_source(), output_dir=str(out))
    assert labels == [f"output directory '{out}'"]
    with pytest.raises(ValueError, match="replica_roots"):
        sync_catalogue(
            _remote_hats_source(), output_dir=str(out), replica_roots=[str(tmp_path / "r")]
        )


# ── C3: doctor compares the merged configuration ────────────────────────────


@pytest.fixture
def no_overlays(tmp_path, monkeypatch):
    """No user overlay (conftest points it at tmp_path) and an empty cwd."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return tmp_path / "xmatcher.yaml"


def test_doctor_without_user_config_says_so(no_overlays, capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "no user config" in out
    assert "MISSING IN USER" not in out


def test_doctor_json_without_user_config(no_overlays, capsys):
    assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["user_config"] is False
    assert payload["config_overlays"] == []
    assert payload["missing_in_user"] == []
    assert payload["user_only"] == []


def test_doctor_compares_a_partial_overlay_merged_over_the_baseline(no_overlays, capsys):
    overlay = {
        "catalogues": {
            "my_table": {
                "archive": "cds",
                "service_id": "tap_service",
                "access_identifier": "J/X/my",
                "ra_column": "RAJ2000",
                "dec_column": "DEJ2000",
            }
        }
    }
    no_overlays.write_text(yaml.safe_dump(overlay))
    assert main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config_overlays"] == [str(no_overlays)]
    assert payload["missing_in_user"] == []
    assert [entry["name"] for entry in payload["user_only"]] == ["my_table"]

    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "OVERLAY ADDITIONS" in out
    assert "my_table" in out


def test_doctor_reports_an_overlay_override_as_drift(no_overlays, capsys):
    project = Path.cwd() / "xmatcher.yaml"
    project.write_text(yaml.safe_dump({"catalogues": {"gaia_dr3_cds": {"ra_column": "RAJ2000"}}}))
    assert main(["doctor", "--quiet"]) == 1
    assert "1 outdated" in capsys.readouterr().out
    assert main(["doctor", "--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["config_overlays"] == [str(project)]
    assert [(e["name"], e["field"]) for e in payload["outdated_fields"]] == [
        ("gaia_dr3_cds", "ra_column")
    ]


# ── C5 / C13 / C9: TAP endpoint commands ────────────────────────────────────


def _schema(table_name: str) -> dict:
    return {
        "columns": pl.DataFrame(
            {
                "column_name": ["objid", "ra", "dec"],
                "datatype": ["long", "double", "double"],
                "ucd": ["meta.id", "pos.eq.ra", "pos.eq.dec"],
                "unit": ["", "deg", "deg"],
            }
        ),
        "columns_count": 3,
        "columns_list": ["objid", "ra", "dec"],
        "ra_column": "ra",
        "dec_column": "dec",
        "access_identifier": table_name,
    }


@pytest.fixture
def resolver(no_overlays):
    return CatalogueResolver()


def test_adopt_accepts_a_tap_url_and_uses_its_archive_credentials(
    resolver, monkeypatch, no_overlays
):
    url = discovery._PUBLIC_TAP_ENDPOINTS["cadc"]["url"]
    session = object()
    monkeypatch.setattr(
        resolver.auth_config, "get_auth_session", lambda name: session if name == "cadc" else None
    )
    probes = []

    def fake_schema(tap_url, table, auth_session=None):
        probes.append((tap_url, auth_session))
        return _schema(table)

    monkeypatch.setattr(cli, "get_table_schema", fake_schema)
    console = Console(enabled=False)
    assert cli.handle_adopt(resolver, url, "cfht.megapipe", console, catalogue_name="megapipe") == 0
    assert probes == [(url, session)]
    written = yaml.safe_load(no_overlays.read_text())
    assert written["archives"]["cadc"]["tap_service"]["access_url"] == url
    assert written["catalogues"]["megapipe"]["archive"] == "cadc"
    # The adopted entry validates as part of the active configuration.
    assert "megapipe" in CatalogueResolver().catalogues_config


def test_adopt_accepts_a_configured_archive_name(resolver, monkeypatch, no_overlays):
    session = object()
    monkeypatch.setattr(
        resolver.auth_config,
        "get_auth_session",
        lambda name: session if name == "noao_datalab" else None,
    )
    probes = []

    def fake_schema(tap_url, table, auth_session=None):
        probes.append((tap_url, auth_session))
        return _schema(table)

    monkeypatch.setattr(cli, "get_table_schema", fake_schema)
    console = Console(enabled=False)
    assert cli.handle_adopt(resolver, "noao_datalab", "ls_dr10.tractor", console) == 0
    assert probes == [("https://datalab.noirlab.edu/tap", session)]
    written = yaml.safe_load(no_overlays.read_text())
    (entry,) = written["catalogues"].values()
    assert entry["archive"] == "noao_datalab"
    assert set(written["archives"]) == {"noao_datalab"}


def test_discover_and_adopt_query_an_endpoint_with_the_same_credentials(resolver, monkeypatch):
    """`discover` probes with the credentials `adopt` would use for the same endpoint.

    A public endpoint no configured archive serves (CADC) gets the archive
    name `adopt` writes, so a session configured under that name serves both.
    """
    url = discovery._PUBLIC_TAP_ENDPOINTS["cadc"]["url"]
    session = object()
    monkeypatch.setattr(
        resolver.auth_config, "get_auth_session", lambda name: session if name == "cadc" else None
    )
    probes = []

    def fake_schema(tap_url, table, auth_session=None):
        probes.append((tap_url, auth_session))
        return _schema(table)

    def fake_discover(tap_url, auth_session=None, **kwargs):
        probes.append((tap_url, auth_session))
        return pl.DataFrame({"schema_name": ["cfht"], "table_name": ["megapipe"]})

    monkeypatch.setattr(cli, "get_table_schema", fake_schema)
    monkeypatch.setattr(cli, "discover_tables", fake_discover)
    console = Console(enabled=False)
    assert cli.handle_discover(resolver, "cadc", None, console, as_json=True) == 0
    assert cli.handle_discover(resolver, "cadc", "cfht.megapipe", console, as_json=True) == 0
    assert cli.handle_adopt(resolver, "cadc", "cfht.megapipe", console, dry_run=True) == 0
    assert probes == [(url, session)] * 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"catalogue_name": "gaia"}, "'gaia' is already an alias of 'gaia_dr3_cds'"),
        (
            {"catalogue_name": "GAIA_DR3_CDS"},
            "'GAIA_DR3_CDS' is already a catalogue ('gaia_dr3_cds')",
        ),
        ({"catalogue_name": "t2", "alias": "t2"}, "'t2' is already the name of the new catalogue"),
        (
            {"catalogue_name": "t2", "alias": "gaia_dr3_cds"},
            "'gaia_dr3_cds' is already a catalogue",
        ),
        ({"catalogue_name": "t2", "alias": "Gaia"}, "'Gaia' is already an alias of 'gaia_dr3_cds'"),
    ],
)
@pytest.mark.parametrize("endpoint", ["noirlab", "hats"])
def test_adopt_refuses_a_name_in_use(
    resolver, monkeypatch, no_overlays, tmp_path, capsys, endpoint, options, message
):
    """A name that is both a catalogue and an alias left a configuration no command could load."""
    monkeypatch.setattr(cli, "get_table_schema", lambda url, table, **_: _schema(table))
    table = "nsc_dr2.object"
    if endpoint == "hats":
        table = str(tmp_path / "t.hats")
        io_utils.write_hats(pl.DataFrame({"id": [1], "ra": [1.0], "dec": [2.0]}), table)
    console = Console(enabled=False)
    assert cli.handle_adopt(resolver, endpoint, table, console, **options) == 1
    assert message in capsys.readouterr().err
    assert not no_overlays.exists()


def test_adopt_hats_uses_the_bundled_archive_when_the_configuration_has_none(
    monkeypatch, no_overlays, tmp_path, capsys
):
    config = tmp_path / "own.yaml"
    config.write_text("archives: {}\ncatalogues: {}\n")
    tree = tmp_path / "t.hats"
    io_utils.write_hats(pl.DataFrame({"id": [1], "ra": [1.0], "dec": [2.0]}), tree)
    argv = ["adopt", "hats", str(tree), "--name", "mine", "--alias", "Me", "--config", str(config)]
    assert main(argv) == 0
    assert "Alias me → mine" in capsys.readouterr().out
    assert CatalogueResolver().resolve_name("me") == "mine"


def test_qa_match_prints_valid_json_and_reports_an_interrupt(tmp_path, monkeypatch, capsys):
    import xmatcher.match_qa as match_qa

    path = tmp_path / "matches.parquet"
    pl.DataFrame({"sep_arcsec": [math.nan, 1.0]}).write_parquet(path)
    assert main(["qa-match", str(path), "--json"]) == 1

    def refuse(name):
        raise AssertionError(f"{name} is not JSON")

    summary = json.loads(capsys.readouterr().out, parse_constant=refuse)
    assert summary["median_sep_arcsec"] is None and summary["max_sep_arcsec"] == 1.0

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(match_qa, "summarize_match", interrupted)
    assert main(["qa-match", str(path)]) == 130
    assert capsys.readouterr().err.strip() == "Interrupted."


def test_adopt_rejects_an_unknown_endpoint(resolver, capsys):
    assert cli.handle_adopt(resolver, "nowhere", "t", Console(enabled=False)) == 1
    assert "Unknown TAP endpoint 'nowhere'" in capsys.readouterr().err


def test_discover_json_lists_tables(resolver, monkeypatch, capsys):
    def fake_discover(url, **kwargs):
        return pl.DataFrame(
            {"schema_name": ["nsc_dr2"], "table_name": ["object"], "description": ["NSC"]}
        )

    monkeypatch.setattr(cli, "discover_tables", fake_discover)
    assert main(["discover", "noirlab", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["url"] == "https://datalab.noirlab.edu/tap"
    assert payload["archive"] == "noao_datalab"
    assert payload["tables"] == [
        {"schema_name": "nsc_dr2", "table_name": "object", "description": "NSC"}
    ]


def test_discover_and_search_print_table_names_that_adopt_accepts(resolver, monkeypatch, capsys):
    """Most services store whole names; the schema was put before those too."""
    tables = pl.DataFrame(
        {
            "schema_name": ["nsc_dr2", "vizls", "gaiadr3", None],
            "table_name": ["nsc_dr2.object", '"II/246/out"', "gaia_source", "bare"],
        }
    )
    monkeypatch.setattr(cli, "discover_tables", lambda url, **_: tables)
    names = ["nsc_dr2.object", "II/246/out", "gaiadr3.gaia_source", "bare"]
    for argv in (["discover", "noirlab"], ["search", "a"]):
        assert main(argv) == 0
        lines = capsys.readouterr().out.splitlines()
        assert [line.strip() for line in lines if line.startswith("  ")][:4] == names


def test_discover_json_schema_includes_a_suggested_entry(resolver, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "get_table_schema", lambda url, table, auth_session=None: _schema(table)
    )
    assert main(["discover", "noirlab", "--schema", "nsc_dr2.object", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert [c["column_name"] for c in payload["columns"]] == ["objid", "ra", "dec"]
    ((name, entry),) = payload["suggested_entry"].items()
    assert entry["archive"] == "noao_datalab"
    assert entry["ra_column"] == "ra"
    assert payload["suggested_archive"] is None


def test_describe_accepts_explicit_identifiers(resolver, monkeypatch, capsys):
    import xmatcher.resolver as resolver_module

    monkeypatch.setattr(
        resolver_module, "get_table_schema", lambda url, table, auth_session=None: _schema(table)
    )
    assert main(["describe", "vizier:J/A+A/600/A1/table1"]) == 0
    captured = capsys.readouterr()
    assert "Identifier:" in captured.out
    assert "vizier:J/A+A/600/A1/table1" in captured.out
    assert "tapvizier" in captured.out
    assert "Not in your configuration" in captured.err

    # A curated table is described as its configured entry.
    assert main(["describe", "vizier:I/355/gaiadr3"]) == 0
    out = capsys.readouterr().out
    assert "Catalogue: gaia_dr3_cds" in out


def test_a_password_in_an_endpoint_is_not_shown(resolver, monkeypatch, capsys):
    import xmatcher.resolver as resolver_module

    tables = pl.DataFrame({"schema_name": ["s"], "table_name": ["t"], "description": [""]})
    monkeypatch.setattr(cli, "discover_tables", lambda url, **_: tables)
    for module in (cli, resolver_module):
        monkeypatch.setattr(module, "get_table_schema", lambda url, table, **_: _schema(table))
    url = "https://me:secret@example.org/tap"
    cone = ["--cone-ra-deg", "1", "--cone-dec-deg", "1", "--cone-radius-deg", "0.1"]
    for argv in (
        ["discover", url],
        ["discover", url, "--json"],
        ["adopt", url, "s.t", "--dry-run"],
        ["match", "s.t", "s.t", "--endpoint", url, *cone, "--plan", "--summary-json", "-"],
    ):
        main(argv)
        captured = capsys.readouterr()
        shown = captured.out + captured.err
        assert "example.org/tap" in shown and "secret" not in shown, argv


def _only_endpoints(monkeypatch, resolver, public: dict, archives: dict) -> None:
    monkeypatch.setattr(discovery, "_PUBLIC_TAP_ENDPOINTS", public)
    monkeypatch.setattr(resolver, "archives_config", archives)


def test_search_reports_failed_endpoints_and_bounds_the_wait(resolver, monkeypatch, capsys):
    _only_endpoints(
        monkeypatch,
        resolver,
        {
            "good": {"url": "https://good/tap", "description": "", "archive": None},
            "slow": {"url": "https://slow/tap", "description": "", "archive": None},
        },
        {"broken": {"tap_service": {"access_url": "https://broken/tap"}}},
    )
    release = threading.Event()
    timeouts, late = [], []

    def fake_discover(url, name_filter=None, auth_session=None, timeout_seconds=None):
        timeouts.append(timeout_seconds)
        if url == "https://slow/tap":
            release.wait(30)
            late.append(url)
        if url == "https://broken/tap":
            raise RuntimeError("HTTP 500 from broken")
        return pl.DataFrame({"schema_name": ["s"], "table_name": ["gaia"], "description": [""]})

    monkeypatch.setattr(cli, "discover_tables", fake_discover)
    try:
        rc = cli.handle_search(
            resolver, "gaia", Console(enabled=False), as_json=True, timeout_s=0.3
        )
        assert late == []  # the command did not wait for the slow endpoint
    finally:
        release.set()
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    by_name = {entry["name"]: entry for entry in payload["endpoints"]}
    assert by_name["good"]["tables"][0]["table_name"] == "gaia"
    assert by_name["good"]["error"] is None
    assert "HTTP 500" in by_name["broken"]["error"]
    assert "0.3" in by_name["slow"]["error"]
    assert sorted(payload["failed"]) == ["broken", "slow"]
    assert set(timeouts) == {0.3}


def test_search_human_output_names_failed_endpoints(resolver, monkeypatch, capsys):
    _only_endpoints(
        monkeypatch,
        resolver,
        {"good": {"url": "https://good/tap", "description": "", "archive": None}},
        {"broken": {"tap_service": {"access_url": "https://broken/tap"}}},
    )

    def fake_discover(url, **kwargs):
        if url == "https://broken/tap":
            raise RuntimeError("refused")
        return pl.DataFrame(schema={"schema_name": pl.Utf8, "table_name": pl.Utf8})

    monkeypatch.setattr(cli, "discover_tables", fake_discover)
    assert cli.handle_search(resolver, "gaia", Console(enabled=False)) == 1
    err = capsys.readouterr().err
    assert "1 of 2 endpoint(s) failed: broken" in err
    assert "No matching tables found" in err


def test_project_hats_library_rejects_a_plain_file(tmp_path):
    from xmatcher.exceptions import InputError
    from xmatcher.hats_project import project_hats

    plain = tmp_path / "plain.parquet"
    pl.DataFrame({"ra": [1.0], "dec": [2.0]}).write_parquet(plain)
    source = CatalogueResolver().resolve_source(str(plain))
    with pytest.raises(InputError, match="plain file.*xmatcher convert"):
        project_hats(source, tmp_path / "out", ["ra", "dec"])
    assert not (tmp_path / "out").exists()


# ------------------------------------------------- convert --epoch, qa-hats kinds and Gaia


def test_convert_records_the_epoch_in_a_hats_output(tmp_path: Path) -> None:
    from xmatcher.community import read_properties
    from xmatcher.hats_properties import properties_epoch

    src = tmp_path / "a.parquet"
    pl.DataFrame(
        {"id": [1, 2, 3], "ra": [10.0, 10.1, 200.0], "dec": [0.0, 0.1, -30.0]}
    ).write_parquet(src)
    assert main(["convert", str(src), str(tmp_path / "a.hats"), "--epoch", "2016.0"]) == 0
    props = read_properties(tmp_path / "a.hats")
    assert props is not None
    assert properties_epoch(props) == 2016.0
    # The epoch is a HATS property: another output format refuses it.
    assert main(["convert", str(src), str(tmp_path / "a.fits"), "--epoch", "2016.0"]) != 0
    assert not (tmp_path / "a.fits").exists()
    with pytest.raises(SystemExit) as exc:
        main(["convert", str(src), str(tmp_path / "b.hats"), "--epoch", "nan"])
    assert exc.value.code == 2


def _capture_qa_hats(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    import xmatcher.hats_qa as hats_qa

    seen: dict[str, object] = {}

    def fake(hats_path, output_dir, **kwargs):
        seen.update(kwargs)
        return {"overall_verdict": "PASS"}

    monkeypatch.setattr(hats_qa, "qa_hats", fake)
    monkeypatch.setattr(hats_qa, "format_report", str)
    return seen


def test_qa_hats_passes_column_kinds_and_gaia_thresholds(tmp_path: Path, monkeypatch) -> None:
    from xmatcher.hats_qa import GaiaChecks

    seen = _capture_qa_hats(monkeypatch)
    argv = ["qa-hats", str(tmp_path), "-o", str(tmp_path / "qa")]
    assert main(argv) == 0
    assert seen.get("column_kinds", "missing") is None
    assert seen.get("gaia_checks", "missing") is None

    assert (
        main(
            [
                *argv,
                "--column-kind",
                "e_pos=pos_error_mas",
                "--column-kind",
                "flux_g = flux",
                "--gaia-ref",
                str(tmp_path),
                "--gaia-pm-min-mas-yr",
                "20",
                "--gaia-locus-g-min",
                "14",
                "--gaia-locus-g-max",
                "17.5",
                "--gaia-max-matches",
                "1000",
            ]
        )
        == 0
    )
    assert seen["column_kinds"] == {"e_pos": "pos_error_mas", "flux_g": "flux"}
    assert seen["gaia_checks"] == GaiaChecks(
        pm_min_mas_yr=20.0, locus_g_min=14.0, locus_g_max=17.5, max_matches=1000
    )


def test_qa_hats_options_mirror_the_library() -> None:
    """--column-kind takes the library's kinds; --gaia-FIELD sets GaiaChecks.FIELD."""
    import dataclasses

    from xmatcher.cli.hats import COLUMN_KINDS, GAIA_CHECKS, build_qa_hats_parser
    from xmatcher.hats_qa import COLUMN_KINDS as LIBRARY_KINDS
    from xmatcher.hats_qa import GaiaChecks

    assert set(COLUMN_KINDS) == set(LIBRARY_KINDS)
    defaults = GaiaChecks()
    assert [name for name, *_ in GAIA_CHECKS] == [f.name for f in dataclasses.fields(GaiaChecks)]
    helps = {a.dest: a.help for a in build_qa_hats_parser()._actions}
    for name, *_ in GAIA_CHECKS:
        assert f"(default {getattr(defaults, name):g})" in helps["gaia_" + name], name


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--column-kind", "e_pos"], "expected COL=KIND"),
        (["--column-kind", "e_pos=parsec"], "unknown kind 'parsec'"),
        (["--column-kind", "a=mag", "--column-kind", "a=flux"], "names 'a' twice"),
        (["--gaia-pm-min-mas-yr", "20"], "need --gaia-ref"),
        (["--gaia-max-matches", "0"], "--gaia-max-matches"),
    ],
)
def test_qa_hats_option_usage_errors(tmp_path: Path, monkeypatch, capsys, extra, message) -> None:
    _capture_qa_hats(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        main(["qa-hats", str(tmp_path), "-o", str(tmp_path / "qa"), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_qa_hats_rejects_inconsistent_gaia_thresholds(tmp_path: Path, monkeypatch, capsys) -> None:
    _capture_qa_hats(monkeypatch)
    argv = ["qa-hats", str(tmp_path), "-o", str(tmp_path / "qa"), "--gaia-ref", str(tmp_path)]
    assert main([*argv, "--gaia-locus-g-min", "18", "--gaia-locus-g-max", "15"]) == 2
    assert "locus_g_min < locus_g_max" in capsys.readouterr().err
