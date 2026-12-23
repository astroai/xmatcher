import gzip
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import polars as pl
import pytest

import xmatcher
from xmatcher import CatalogueResolver
from xmatcher.cli import main
from xmatcher.cli.catalogues import build_sync_parser
from xmatcher.cli.common import Console, Progress
from xmatcher.cli.hats import build_convert_parser, build_project_hats_parser
from xmatcher.cli.match import build_params, parse_args


@pytest.fixture
def local_files(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.parquet"
    pl.DataFrame({"id": [1, 2], "ra": [10.0, 20.0], "dec": [5.0, 6.0]}).write_csv(a)
    pl.DataFrame({"id": [1, 2], "ra": [10.00005, 20.00005], "dec": [5.0, 6.0]}).write_parquet(b)
    return a, b


@pytest.fixture(autouse=True)
def mock_bundled_config(monkeypatch):
    from pathlib import Path

    import yaml

    import xmatcher.cli.doctor

    def fake_load():
        return Path("bundled_xmatcher.yaml"), yaml.safe_load(_BUNDLED_TEXT)

    monkeypatch.setattr(xmatcher.cli.doctor, "_load_bundled_config", fake_load)


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out.strip()
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())[
        "project"
    ]
    assert project["name"] == "xmatcher"
    assert project["scripts"]["xmatcher"] == "xmatcher.cli:main"
    assert xmatcher.__version__ == project["version"]
    assert out == f"xmatcher {project['version']}"


def test_bare_xmatcher_lists_the_commands(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Commands:" in out and "xmatcher CAT1 CAT2" in out


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "gaia" in out
    assert "catalogues" in out.lower()


def test_cli_match_to_stdout(local_files, capsys):
    a, b = local_files
    assert main([str(a), str(b), "-r", "1.0"]) == 0
    out = capsys.readouterr().out
    assert "sep_arcsec" in out
    assert out.count("\n") >= 3  # header + 2 rows


def test_cli_match_to_file(local_files, tmp_path):
    a, b = local_files
    out = tmp_path / "out.parquet"
    assert main([str(a), str(b), "-r", "1.0", "-o", str(out)]) == 0
    assert pl.read_parquet(out).height == 2


def test_cli_unknown_catalogue_returns_error(capsys):
    assert main(["nope_not_real", "also_not_real"]) == 1
    assert "Error" in capsys.readouterr().err


def test_cli_list_reports_missing_config_without_traceback(tmp_path, capsys):
    missing = tmp_path / "missing.yaml"

    # A configuration that cannot be loaded is a usage error.
    assert main(["list", "--config", str(missing)]) == 2

    err = capsys.readouterr().err
    assert "Config file not found" in err
    assert "Traceback" not in err


def test_cli_describe(capsys):
    assert main(["describe", "not_real"]) == 1
    err = capsys.readouterr().err
    assert "Catalogue 'not_real' not found." in err

    assert main(["describe", "gaia_dr3_cds"]) == 0
    out = capsys.readouterr().out
    assert "Catalogue: gaia_dr3_cds" in out
    assert "Release:" in out and "dr3" in out


def test_cli_describe_no_dangling_whitespace_without_suggestion(capsys):
    """Unknown name with no close matches must not leave a blank hint line."""
    name = "qxzvplugh9999"  # no underscore words shared with any bundled catalogue name
    assert main(["describe", name]) == 1
    err = capsys.readouterr().err
    assert f"Catalogue '{name}' not found." in err
    assert "Did you mean" not in err
    assert " \n" not in err


# ---------------------------------------------------------------- did you mean?
def test_cli_describe_suggests_close_match_for_typo(capsys):
    """`xmatcher describe typo` must append a "Did you mean?" hint."""
    assert main(["describe", "gaiaesa"]) == 1
    err = capsys.readouterr().err
    assert "Catalogue 'gaiaesa' not found." in err
    assert "Did you mean" in err
    assert "gaia_esa" in err


def test_cli_suggests_for_unknown_catalogue_argument(capsys):
    """Top-level `xmatcher typo1 typo2` must surface the suggestion on stderr."""
    assert main(["gaia_esa_typo", "totally_xyz_qq"]) == 1
    err = capsys.readouterr().err
    assert "Error" in err
    # First arg is close enough to "gaia_esa" that the CLI must suggest it.
    assert "Did you mean" in err
    assert "gaia_esa" in err


def test_cli_multi_three_way(local_files, capsys):
    """`xmatcher a.csv b.parquet a.csv` — 3-way crossmatch via CLI."""
    a, b = local_files
    assert main([str(a), str(b), str(a), "-r", "1.0"]) == 0
    out = capsys.readouterr().out
    assert "sep_arcsec" in out
    assert out.count("\n") >= 3


def test_cli_requires_at_least_two_catalogues(capsys):
    """One catalogue alone is not enough."""
    with pytest.raises(SystemExit) as exc:
        main(["some_file.csv"])
    assert exc.value.code == 2
    assert "at least two" in capsys.readouterr().err.lower()


# ----------------------------------------------------------------- modern UX
def test_cli_subcommand_match_equivalent_to_shorthand(local_files, capsys):
    """`xmatcher match cat1 cat2` must produce the same result as `xmatcher cat1 cat2`."""
    a, b = local_files
    rc = main(["match", str(a), str(b), "-r", "1.0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sep_arcsec" in out
    assert out.count("\n") >= 3  # header + 2 rows


def test_cli_subcommand_describe_unknown_returns_error(capsys):
    """`xmatcher describe typo` surfaces a "Did you mean" hint on stderr, rc=1."""
    rc = main(["describe", "gaiaesa"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "not found" in err.lower()
    assert "Did you mean" in err
    assert "gaia_esa" in err


def test_cli_version_via_subcommand(capsys):
    """`xmatcher match --version` should print "xmatcher" and exit 0."""
    with pytest.raises(SystemExit) as exc:
        main(["match", "--version"])
    assert exc.value.code == 0
    assert "xmatcher" in capsys.readouterr().out


def test_cli_top_level_help_lists_subcommands(capsys):
    """The top-level `xmatcher --help` advertises every subcommand."""
    # argparse exits on -h/--help; capture stdout and verify.
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for keyword in ("match", "list", "describe", "discover", "search"):
        assert keyword in out, f"--help missing subcommand {keyword!r}"


def test_cli_top_level_help_includes_examples(capsys):
    """The top-level `xmatcher --help` shows the example block."""
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "Examples:" in out
    assert "xmatcher a.parquet b.csv" in out


def _match_help(capsys, flag: str) -> str:
    with pytest.raises(SystemExit) as exc:
        main(["match", flag])
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_cli_match_help_uses_grouped_sections(capsys):
    """`xmatcher match --help` shows the common options in grouped sections."""
    out = _match_help(capsys, "--help")
    synopsis, description = out.split("\n\n", 1)
    assert synopsis == "usage: xmatcher match CATALOGUE1 CATALOGUE2 [CATALOGUE ...] [options]"
    assert description.startswith("Cross-match two or more catalogues.")
    sections = (
        "Matching",
        "Output",
        "Catalogue options",
        "Remote cone search",
        "Proper motion and coordinate epoch",
        "Execution engine",
        "Run control",
    )
    offsets = [out.index(f"\n{section}:") for section in sections]
    assert offsets == sorted(offsets)
    assert "Distributed HATS matching" not in out
    assert "--help-all" in out


def test_cli_match_help_is_concise_and_help_all_shows_every_option(capsys, monkeypatch):
    """`--help` fits on a screen; `--help-all` lists every option the parser accepts."""
    from xmatcher.cli import match

    monkeypatch.setenv("COLUMNS", "80")
    concise = _match_help(capsys, "--help")
    full = _match_help(capsys, "--help-all")
    assert len(concise.splitlines()) <= 80  # was 295 lines before the split
    assert len(full.splitlines()) > 2 * len(concise.splitlines())
    for action in match.build_parser()._actions:
        for flag in action.option_strings:
            assert flag in full, f"--help-all is missing {flag}"
    assert "--chunk-memory-gib" not in concise
    assert "Distributed HATS matching" in full
    # Every catalogue option key is listed, dashed.
    for key in match.CATALOGUE_OPTIONS:
        assert key.replace("_", "-") in full


def test_cli_match_help_preserves_example_lines(capsys):
    """The epilog must keep one example per line instead of collapsing it."""
    out = _match_help(capsys, "--help-all")
    assert "Examples:\n  # Two local files" in out
    assert "\n  # Keep every target" in out
    assert "--matches best --keep-rows all-from-1" in out
    assert "--ra-err-column-1 ra_err --dec-err-column-1 dec_err" in out


def test_top_level_help_all_prints_every_command(capsys):
    assert main(["--help-all"]) == 0
    out = capsys.readouterr().out
    assert "usage: xmatcher [-h]" in out
    for name in xmatcher.cli.COMMANDS:
        assert f"usage: xmatcher {name}" in out
    assert "--chunk-memory-gib" in out


@pytest.mark.parametrize(
    "removed",
    [
        ["--radius", "2.5"],
        ["--match-radius-arcsec", "2.5"],
        ["--matcher", "sky"],
        ["--method", "sky"],
        ["--match-method", "sky"],
        ["--join", "1or2"],
        ["--keep-rows", "1or2"],
        ["--find", "all"],
        ["--priors", "g,r"],
        ["--ml-color-cols", "g,r"],
        ["--extra-distance-cols", "g:0.5"],
        ["--pm-prior-mag-col", "g"],
        ["--synclimit", "2"],
        ["--chunk-memory-gb", "4"],
        ["--ra1", "RA"],
        ["--dec2", "DEC"],
        ["--id1", "uid"],
        ["--side", "3", "epoch=2016"],
        ["--side1", "ra_err_column=e_RA"],
        ["--side2", "ra_err_column=e_RA"],
        ["--catalogue-option", "2", "ra_err_column=e_RA"],
        ["--ra", "15", "--dec", "-20", "--radius-deg", "0.1"],
        ["--max-error", "2.5"],
        ["--filter-expr", "g > 12"],
        ["--lr-color-column", "G"],
        ["--lr-q", "0.7"],
        ["--lr-magnitude-column", "m2", "--lr-magnitude-column-4", "m4"],
        ["--macauff-flux-cols", "r,i"],
        ["--hats-threshold", "40000"],
        ["--max-tuples", "300"],
        ["--min-free-gb", "5"],
        # abbreviations would be hidden second spellings
        ["--match-radius", "2.5"],
        ["--post-match", "g > 12"],
    ],
)
def test_cli_match_rejects_removed_spellings(removed, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["targets.fits", "comparison.parquet", "third.parquet", *removed])
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_catalogue_options_are_python_keywords_for_any_catalogue():
    args, options = parse_args(
        [
            "a.csv",
            "b.csv",
            "c.csv",
            "--ra-column-1",
            "RA",
            "--dec-column-3=DEdeg",
            "--epoch-3",
            "2016",
            "--pos-err-units-2",
            "mas",
            "--columns-2",
            "x,y",
            "--lr-magnitude-column-3",
            "W1",
        ]
    )
    params = build_params(args, options)
    assert params["ra_column_1"] == "RA"
    assert params["dec_column_3"] == "DEdeg"
    assert params["epoch_3"] == 2016.0
    assert params["pos_err_units_2"] == "mas"
    assert params["columns_2"] == "x,y"
    assert params["lr_magnitude_column_3"] == "W1"
    assert args.catalogues == ["a.csv", "b.csv", "c.csv"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--ra-column-3", "RA"], "there is no catalogue 3"),
        (["--columns-3", "x"], "there is no catalogue 3"),
        (["--epoch-1", "soon"], "argument --epoch-1: invalid float value: 'soon'"),
        (["--epoch-1", "nan"], "'nan' must be a finite number"),
        (["--default-pos-error-arcsec-2", "-1"], "'-1' must be a finite number of at least 0"),
        (["--ra-column-1"], "expected one argument"),
        (["--ra-column-1", "--dec-column-1", "DE"], "--ra-column-1: expected one argument"),
        (["--ra-column", "RA"], "--ra-column needs the number of its catalogue: --ra-column-1"),
    ],
)
def test_catalogue_option_usage_errors(argv, message, capsys):
    with pytest.raises(SystemExit) as exc:
        parse_args(["a.csv", "b.csv", *argv])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("option", "values"),
    [
        ("--hats-split-rows", ["0", "-1", "1.5"]),
        ("--memory-budget-bytes", ["0"]),
        ("--task-rows", ["0"]),
        ("--max-combinations-per-source", ["0"]),
        ("--read-threads", ["0"]),
        ("--retries", ["-1", "nan"]),
        ("--rate-limit-rps", ["-1", "nan"]),
        ("--chunk-memory-gib", ["0", "nan"]),
        ("--task-memory-scale", ["-1", "nan"]),
        ("--fresh-after", ["-1", "nan"]),
        ("--min-free-gib", ["-1", "nan"]),
    ],
)
def test_a_number_outside_its_range_is_a_usage_error(option, values, capsys):
    for value in values:
        with pytest.raises(SystemExit) as exc:
            parse_args(["a.csv", "b.csv", option, value])
        assert exc.value.code == 2
        assert f"argument {option}: " in capsys.readouterr().err


def test_a_keyword_that_opens_a_message_is_written_as_its_option():
    from xmatcher.cli.match import as_options

    assert as_options("retries has no effect here") == "--retries has no effect here"
    assert as_options("observer must be one of earth") == "--observer-N must be one of earth"
    assert as_options("Too many matches here") == "Too many matches here"


def test_cli_nway_fits_completeness_unless_a_counterpart_fraction_is_given():
    # --lr-counterpart-fraction defaulted to 0.8, so --nway always fixed every
    # catalogue's completeness and never ran the EM fit of nway_match.
    argv = ["a.parquet", "b.parquet", "c.parquet", "--nway"]
    assert "lr_counterpart_fraction" not in build_params(*parse_args(argv))
    given = build_params(*parse_args([*argv, "--lr-counterpart-fraction", "0.6"]))
    assert given["lr_counterpart_fraction"] == 0.6


def test_cli_likelihood_ratio_fits_the_counterpart_fraction_unless_it_is_given():
    from xmatcher.request import MatchRequest

    args, options = parse_args(
        [
            "a.parquet",
            "b.parquet",
            "--match-method",
            "likelihood-ratio",
            "--lr-magnitude-column",
            "mag",
        ]
    )
    params = build_params(args, options)
    request = MatchRequest.from_params("a.parquet", "b.parquet", **params)
    assert request.spec.lr_counterpart_fraction is None


def test_cli_match_union_keeps_its_own_join_default():
    args, options = parse_args(["targets.fits", "comparison.parquet", "--union"])
    params = build_params(args, options)
    assert params["match_method"] == "angular-separation"
    assert "keep_rows" not in params


@pytest.mark.parametrize(
    ("builder", "arguments", "removed"),
    [
        (build_sync_parser, ["gaia"], "--hats-threshold"),
        (build_sync_parser, ["gaia"], "--min-free-gb"),
        (build_sync_parser, ["gaia"], "--rate-limit"),
        (build_sync_parser, ["gaia"], "--threads"),
        (
            build_project_hats_parser,
            ["gaia", "core.hats", "--columns", "source_id,ra,dec"],
            "--hats-threshold",
        ),
        (build_convert_parser, ["in.fits", "out.hats"], "--hats-max-rows"),
    ],
)
def test_cli_storage_options_have_one_spelling(builder, arguments, removed):
    with pytest.raises(SystemExit) as exc:
        builder().parse_args([*arguments, removed, "10"])
    assert exc.value.code == 2


def test_cli_match_keeps_unmatched_targets(local_files, tmp_path):
    targets, comparison = local_files
    pl.read_parquet(comparison).head(1).write_parquet(comparison)
    output = tmp_path / "out.parquet"
    assert (
        main(
            [
                "match",
                str(targets),
                str(comparison),
                "--engine",
                "fast",
                "--match-method",
                "angular-separation",
                "--radius-arcsec",
                "1",
                "--matches",
                "best",
                "--keep-rows",
                "all-from-1",
                "-o",
                str(output),
            ]
        )
        == 0
    )
    rows = pl.read_parquet(output).sort("id")
    assert rows["id"].to_list() == [1, 2]
    assert rows["sep_arcsec"].is_null().to_list() == [False, True]


def test_cli_match_catalogue_options_enable_scaled_errors(tmp_path, capsys):
    """`--ra-err-column-N` and friends expose the error columns scaled errors need."""
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    pl.DataFrame(
        {
            "id": [1, 2],
            "ra": [10.0, 20.0],
            "dec": [5.0, 6.0],
            "ra_err": [0.1, 0.1],
            "dec_err": [0.1, 0.1],
        }
    ).write_parquet(a)
    pl.DataFrame(
        {
            "id": [1, 2],
            "ra": [10.00001, 20.00001],
            "dec": [5.0, 6.0],
            "ra_err": [0.1, 0.1],
            "dec_err": [0.1, 0.1],
        }
    ).write_parquet(b)

    errors = []
    for n in (1, 2):
        errors += [f"--ra-err-column-{n}", "ra_err", f"--dec-err-column-{n}", "dec_err"]
        errors += [f"--pos-err-units-{n}", "arcsec"]
    rc = main(
        [
            "match",
            str(a),
            str(b),
            "--match-method",
            "scaled-positional-errors",
            *errors,
            "-o",
            str(tmp_path / "out.parquet"),
        ]
    )
    assert rc == 0
    assert pl.read_parquet(tmp_path / "out.parquet").height == 2


def test_cli_catalogue_options_reach_the_third_catalogue(tmp_path):
    """`--ra-column-3`/`--dec-column-3` name catalogue 3's coordinates."""
    paths = []
    for i, (ra, dec) in enumerate((("ra", "dec"), ("ra", "dec"), ("RAdeg", "DEdeg")), start=1):
        path = tmp_path / f"c{i}.parquet"
        pl.DataFrame({ra: [10.0, 20.0], dec: [5.0, 6.0], f"id{i}": [1, 2]}).write_parquet(path)
        paths.append(str(path))
    out = tmp_path / "out.parquet"
    argv = [*paths, "--ra-column-3", "RAdeg", "--dec-column-3", "DEdeg", "-o", str(out)]
    assert main(["match", *argv]) == 0
    assert pl.read_parquet(out).height == 2


def test_cli_rematching_a_hats_output_keeps_right_columns_unique(tmp_path):
    """Re-matching an earlier output already has ``ra_2``; do not duplicate it."""
    n = 20
    left = tmp_path / "left.parquet"
    right = tmp_path / "right.parquet"
    pl.DataFrame(
        {"ra": [10.0 + i * 1e-4 for i in range(n)], "dec": [5.0] * n, "id": list(range(n))}
    ).write_parquet(left)
    pl.DataFrame(
        {"ra": [10.0 + i * 1e-4 for i in range(n)], "dec": [5.0] * n, "id2": list(range(n))}
    ).write_parquet(right)

    first = tmp_path / "first.hats"
    assert main(["match", str(left), str(right), "-r", "2.0", "-o", str(first)]) == 0
    second = tmp_path / "second.parquet"
    assert main(["match", f"hats:{first}", str(right), "-r", "2.0", "-o", str(second)]) == 0
    out = pl.read_parquet(second)
    assert out.height == n
    assert "ra_2_2" in out.columns
    assert out.columns.count("ra_2") == 1


def test_discover_case_fallback_lowercases_a_miss(monkeypatch):
    """TAP name filters are case-sensitive; a miss retries lowercased."""
    from xmatcher.cli import catalogues as cli_module

    seen: list[str | None] = []
    empty = pl.DataFrame(schema={"table_name": pl.Utf8})
    hit = pl.DataFrame({"table_name": ["unwise_dr1.object"]})

    def fake_discover(url, name_filter=None, auth_session=None, **kwargs):
        seen.append(name_filter)
        if name_filter and any(ch.isupper() for ch in name_filter):
            return empty
        return hit

    monkeypatch.setattr(cli_module, "discover_tables", fake_discover)
    result = cli_module._discover_with_case_fallback("http://tap", "%unWISE%", None)
    assert result.height == 1
    assert seen == ["%unWISE%", "%unwise%"]

    seen.clear()
    cli_module._discover_with_case_fallback("http://tap", None, None)
    assert seen == [None]


def test_cli_error_method_without_errors_fails_instead_of_substituting(tmp_path, capsys):
    """It used to run a plain angular-separation match with a warning."""
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    pl.DataFrame({"ra": [10.0], "dec": [5.0]}).write_csv(a)
    pl.DataFrame({"ra": [10.00001], "dec": [5.0]}).write_csv(b)

    rc = main(
        [
            "match",
            str(a),
            str(b),
            "--match-method",
            "scaled-positional-errors",
            "-o",
            str(tmp_path / "out.parquet"),
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "needs the positional errors of both catalogues" in err and "catalogue 2 ('b')" in err
    assert not (tmp_path / "out.parquet").exists()


def test_cli_list_aliases_and_describe_alias(capsys):
    assert main(["list", "--aliases"]) == 0
    out = capsys.readouterr().out
    assert "ALIAS" in out
    assert "gaia_dr3_cds" in out
    # the pre-rename keys are still listed, pointing at the canonical entry
    assert "gaia_cds" in out

    assert main(["describe", "gaia"]) == 0
    out = capsys.readouterr().out
    assert "Catalogue: gaia_dr3_cds" in out
    assert "Alias:" in out and "gaia -> gaia_dr3_cds" in out


def test_cli_no_color_flag_disables(capsys, monkeypatch):
    """`xmatcher --no-color list` writes plain text without ANSI escape codes."""
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("XMATCHER_NO_COLOR", raising=False)
    # Even if running under a TTY, --no-color wins.
    rc = main(["--no-color", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\033[" not in out, "ANSI escapes must be disabled with --no-color"


def test_cli_no_color_env_var_disables(monkeypatch, capsys):
    """Setting NO_COLOR=1 disables colour even on a TTY-mocked stream."""
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("XMATCHER_NO_COLOR", raising=False)
    rc = main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\033[" not in out, "NO_COLOR must disable ANSI"


def test_cli_color_auto_disabled_under_capsys(capsys):
    """Even with no flags, pytest's capsys (non-TTY) must yield plain output."""
    rc = main(["list"])
    assert rc == 0
    out = capsys.readouterr().out
    # No ANSI escape codes in non-TTY output.
    assert "\033[" not in out


def test_cli_global_flag_before_subcommand(capsys):
    """`xmatcher -v list` should still work: '-v' is consumed by `_add_global_options`."""
    rc = main(["-v", "list"])
    assert rc == 0
    assert "gaia" in capsys.readouterr().out


def test_discover_forwards_configured_archive_auth_session(monkeypatch):
    import xmatcher.cli.catalogues as cli

    resolver = CatalogueResolver()
    session = object()
    calls = []

    def get_session(name):
        assert name == "noao_datalab"
        return session

    monkeypatch.setattr(resolver.auth_config, "get_auth_session", get_session)

    def fake_discover_tables(url, **kwargs):
        calls.append((url, kwargs.get("auth_session")))
        assert kwargs.get("auth_session") is session
        return pl.DataFrame(
            {"schema_name": ["nsc_dr2"], "table_name": ["object"], "description": [""]}
        )

    def fake_get_table_schema(url, table_name, auth_session=None):
        calls.append((url, auth_session))
        assert auth_session is session
        return {
            "columns": pl.DataFrame(
                {"column_name": ["ra", "dec"], "datatype": ["double", "double"]}
            ),
            "ra_column": "ra",
            "dec_column": "dec",
            "columns_list": ["ra", "dec"],
            "access_identifier": table_name,
        }

    monkeypatch.setattr(cli, "discover_tables", fake_discover_tables)
    monkeypatch.setattr(cli, "get_table_schema", fake_get_table_schema)
    console = Console(enabled=False)

    assert cli.handle_discover(resolver, "noirlab", None, console) == 0
    assert cli.handle_discover(resolver, "noirlab", "nsc_dr2.object", console) == 0
    assert len(calls) == 2


def test_search_forwards_configured_archive_auth_session(monkeypatch):
    import xmatcher.cli.catalogues as cli
    import xmatcher.discovery as discovery

    resolver = CatalogueResolver()
    session = object()
    monkeypatch.setattr(
        resolver.auth_config,
        "get_auth_session",
        lambda name: session if name == "noao_datalab" else None,
    )
    monkeypatch.setattr(
        discovery,
        "_PUBLIC_TAP_ENDPOINTS",
        {"noirlab": discovery._PUBLIC_TAP_ENDPOINTS["noirlab"]},
    )
    monkeypatch.setattr(
        resolver,
        "archives_config",
        {"noao_datalab": resolver.archives_config["noao_datalab"]},
    )

    calls = []

    def fake_discover_tables(url, **kwargs):
        calls.append((url, kwargs.get("auth_session")))
        assert kwargs.get("auth_session") is session
        return pl.DataFrame(
            {"schema_name": ["nsc_dr2"], "table_name": ["object"], "description": [""]}
        )

    monkeypatch.setattr(cli, "discover_tables", fake_discover_tables)

    assert cli.handle_search(resolver, "nsc", Console(enabled=False)) == 0
    # The public endpoint and the configured archive share one URL: one query.
    assert calls == [("https://datalab.noirlab.edu/tap", session)]


def test_cli_global_flag_after_subcommand(capsys):
    """`xmatcher list --no-color` should also work (subparser inherits globals)."""
    rc = main(["list", "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "gaia" in out
    assert "\033[" not in out


# ----------------------------------------------------------- progress spinner
def test_progress_disabled_is_silent(capsys):
    """Progress(enabled=False) writes zero bytes to stderr and spawns zero threads.

    Even with `update()` calls inside the context, output is empty.
    """
    import threading as _threading

    baseline = _threading.active_count()

    with Progress("download", enabled=False):
        # These must not even touch stderr.
        for _ in range(5):
            pass

    after = _threading.active_count()
    out, err = capsys.readouterr()
    assert err == "", f"disabled Progress leaked {err!r}"
    assert out == ""
    # No leftover daemon thread.
    assert after == baseline


def test_progress_enabled_emits_animated_frames(capfd):
    """Progress(enabled=True) emits CR + clear-to-EOL updates on stderr."""
    import time as _time

    with Progress("downloading gaia", enabled=True) as p:
        p.update("phase: querying")
        # Spin at least one frame (10 Hz => 0.1s).
        _time.sleep(0.12)
        p.update("phase: running 42 rows")

    err = capfd.readouterr().err
    # CR + clear-to-EOL must be present (this is what makes it in-place).
    assert "\r\033[K" in err
    # Both the label and the latest status should appear at least once.
    assert "downloading gaia" in err
    assert "phase: running 42 rows" in err
    # The trailing clean-up write is also expected.
    assert err.endswith("\r\033[K")


def test_progress_update_replaces_status(capfd):
    """Calling update() multiple times leaves the last status visible."""
    import time as _time

    with Progress("op", enabled=True) as p:
        _time.sleep(0.12)  # first tick captures the initial empty status
        p.update("first")
        _time.sleep(0.12)
        p.update("second")
        _time.sleep(0.12)

    err = capfd.readouterr().err
    # The final status must win; the animation loop only re-renders the
    # most-recent status (we don't accumulate text in the spinner line).
    assert "second" in err


# Minimal xmatcher.yaml fixture used by every doctor test.  By design this
# is *not* the entire bundled config; we only need enough to exercise the
# diff logic.  ``--config`` lets each test point at its own copy with a
# single ``.replace()`` mutation to introduce drift.
_BUNDLED_TEXT = (
    "archives:\n"
    "  cds:\n"
    "    description: CDS\n"
    "    tap_service:\n"
    '      access_url: "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"\n'
    "  noao_datalab:\n"
    "    description: NOAO\n"
    "    tap_service:\n"
    '      access_url: "https://datalab.noao.edu/tap"\n'
    "\n"
    "catalogue_aliases:\n"
    '  gaia: "gaia_esa" # Default to ESA\'s version\n'
    '  nsc: "nsc_noao"\n'
    "\n"
    "catalogues:\n"
    "  gaia_esa:\n"
    '    description: "Gaia (Source Catalogue) via CDS VizieR"\n'
    "    archive: cds\n"
    "    service_id: tap_service\n"
    '    access_identifier: "I/355/gaiadr3"\n'
    '    table_name: "I/355/gaiadr3"\n'
    "    epoch: 2016.0\n"
    "    estimated_size: huge\n"
    '    ra_column: "RA_ICRS"\n'
    '    dec_column: "DE_ICRS"\n'
    '    id_column: "Source"\n'
    '    default_columns: ["Source", "RA_ICRS", "DE_ICRS", "Plx", "Gmag"]\n'
    "  nsc_noao:\n"
    '    description: "NSC DR2 via NOAO"\n'
    "    archive: noao_datalab\n"
    "    service_id: tap_service\n"
    '    access_identifier: "nsc_dr2.object"\n'
    '    table_name: "nsc_dr2.object"\n'
    "    epoch: 2015.5\n"
    "    estimated_size: huge\n"
    '    ra_column: "ra"\n'
    '    dec_column: "dec"\n'
    '    id_column: "objid"\n'
    '    default_columns: ["objid", "ra", "dec", "umag", "gmag", "rmag", "imag", "zmag", "ymag", "nepochs", "flags"]\n'
    "  ukidsslas_noao:\n"
    '    description: "UKIDSS via NOAO"\n'
    "    archive: noao_datalab\n"
    "    service_id: tap_service\n"
    '    access_identifier: "ukidss_las.object"\n'
    '    ra_column: "ra"\n'
    '    dec_column: "dec"\n'
)


def _write_doctor_fixture(tmp_path, body: str) -> str:
    """Write a test xmatcher.yaml under tmp_path and return its path."""
    fixture = tmp_path / "xmatcher_fixture_doctor.yaml"
    fixture.write_text(body)
    return str(fixture)


def test_cli_completion_bash_emits_script(capsys):
    """`xmatcher completion bash` writes a usable bash completion script."""
    rc = main(["completion", "bash"])
    assert rc == 0
    out = capsys.readouterr().out
    # Header / registration:
    assert "complete -o filenames -F _xmatcher xmatcher" in out
    assert "_xmatcher()" in out
    # Embedded catalogue list (must include at least one real name):
    assert "_xmatcher_catalogues=" in out
    assert "gaia" in out, "bundled gaia_esa catalogue should be embedded"
    # All subcommands advertised:
    assert f"_xmatcher_subcommands=( {' '.join(xmatcher.cli.COMMANDS)} )" in out
    # compgen against the catalogue var:
    assert 'compgen -W "${_xmatcher_catalogues[*]}"' in out


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_bash_completes_the_options_names_and_files_a_command_takes(tmp_path, capsys):
    assert main(["completion", "bash"]) == 0
    script = tmp_path / "xmatcher.bash"
    script.write_text(capsys.readouterr().out)
    for name in ("gaia targets.csv", "other.csv"):
        (tmp_path / name).touch()

    def complete(*words: str) -> list[str]:
        run = 'source "$0"; COMP_WORDS=("$@"); COMP_CWORD=$(($# - 1)); _xmatcher; '
        run += 'printf "%s\\n" "${COMPREPLY[@]}"'
        argv = ["bash", "--norc", "-c", run, str(script), "xmatcher", *words]
        done = subprocess.run(argv, capture_output=True, text=True, check=True, cwd=tmp_path)
        assert done.stderr == ""
        return done.stdout.split("\n")[:-1]

    # Files were never offered, nor any option of a command.
    assert {"gaia", "gaia_esa", "gaia targets.csv"} <= set(complete("match", "gai"))
    assert complete("match", "gaia", "oth") == ["other.csv"]
    assert complete("oth") == ["other.csv"]
    assert "gaia_esa" in complete("other.csv", "gaia_")  # a match without the word
    assert complete("match", "a", "b", "--summ") == ["--summary-json"]
    assert complete("other.csv", "gaia", "--summ") == ["--summary-json"]
    assert complete("convert", "--hd") == ["--hdu"]
    assert complete("convert", "--conf") == [""]  # it rejects --config
    assert complete("list", "--config", "oth") == ["other.csv"]
    assert complete("discover", "viz") == ["vizier"]
    assert complete("match", "viz") == [""]  # an endpoint is no catalogue
    assert complete("completion", "z") == ["zsh"]
    assert "match" in complete("")


def test_completion_offers_only_names_that_resolve():
    from xmatcher import CatalogueResolver
    from xmatcher.cli.completion import FALLBACK_CATALOGUES, collect_completion_names

    resolver = CatalogueResolver()
    catalogues, _ = collect_completion_names(resolver)
    for name in (*catalogues, *FALLBACK_CATALOGUES):
        assert resolver.resolve_name(name) in resolver.catalogues_config


def test_cli_completion_zsh_emits_script(capsys):
    """`xmatcher completion zsh` writes a `#compdef`-driven zsh script."""
    rc = main(["completion", "zsh"])
    assert rc == 0
    out = capsys.readouterr().out
    # Standard zsh markers + real catalogue name:
    assert "#compdef xmatcher" in out
    assert "_xmatcher_catalogues=" in out
    assert "gaia" in out
    # All subcommands advertised with descriptions:
    for sub in ("match", "list", "describe", "discover", "search", "completion"):
        assert sub in out, f"zsh completion missing subcommand {sub!r}"
    # Uses _describe (the modern zsh helper):
    assert "_describe" in out
    assert "_xmatcher_subcommands" in out


def test_cli_completion_fish_emits_script(capsys):
    """`xmatcher completion fish` writes a fish script with `complete -c xmatcher`."""
    rc = main(["completion", "fish"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "complete -c xmatcher" in out
    assert "gaia" in out, "fish script should embed real catalogue names"
    # All subcommands advertised:
    for name in xmatcher.cli.COMMANDS:
        assert f"-a '{name}'" in out
    # The options of a subcommand are its parser's:
    assert "'_xmatcher_is match (commandline -opc)' -s r -l radius-arcsec -r" in out
    assert "'_xmatcher_is convert (commandline -opc)' -l config" not in out
    # Fish predicates for each subcommand family:
    assert "_xmatcher_needs_catalogue" in out
    assert "_xmatcher_needs_endpoint" in out
    assert "_xmatcher_needs_shell" in out


def test_cli_completion_unsupported_shell_exits_2():
    """`xmatcher completion powershell` is rejected by argparse (SystemExit 2)."""
    with pytest.raises(SystemExit) as exc:
        main(["completion", "powershell"])
    assert exc.value.code == 2


def test_cli_completion_help_supported_via_subcommand(capsys):
    """`xmatcher completion --help` prints the completion sub-command help."""
    with pytest.raises(SystemExit) as exc:
        main(["completion", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "xmatcher completion" in out
    # All three shells must appear in choices:
    for shell in ("bash", "zsh", "fish"):
        assert shell in out, f"completion --help missing shell {shell!r}"
    assert "Examples:" in out


def test_cli_completion_falls_back_to_default_catalogues_when_config_missing(monkeypatch, capsys):
    """Missing config => catalog loop falls back to a hardcoded list, not crash."""
    monkeypatch.setenv("XMATCHER_NO_COLOR", "1")  # ensure plain output
    # --config comes AFTER the subcommand keyword so _split_subcommand
    # sees `completion` as the first non-flag token and routes to the
    # completion subparser.
    rc = main(
        [
            "completion",
            "--config",
            "/tmp/this_yaml_does_not_exist_for_xmatcher_7e1a3d.yaml",
            "bash",
        ]
    )
    assert rc == 0
    out, err = capsys.readouterr()
    # Fallback list still advertises the common names + a hint to stderr:
    assert "_xmatcher_catalogues=" in out
    assert "gaia" in out
    assert "complete -o filenames -F _xmatcher xmatcher" in out
    assert "Couldn't load config" in err


# ----------------------------------------------------------- doctor


def test_cli_doctor_help_lists_options(capsys):
    """`xmatcher doctor --help` shows the options and a description."""
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "xmatcher doctor" in out
    for opt in ("--strict", "--quiet", "--json"):
        assert opt in out, f"doctor --help missing flag {opt}"
    assert "drift" in out.lower()


def test_cli_doctor_identical_returns_zero(tmp_path, capsys):
    """A user config that mirrors the bundled baseline yields exit 0 + verdict."""
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, _BUNDLED_TEXT)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[ OUTDATED FIELDS ] — none." in out


def test_cli_doctor_default_columns_drift_returns_one(tmp_path, capsys):
    """Removing a column from default_columns flips exit to 1."""
    body = _BUNDLED_TEXT.replace(
        '"objid", "ra", "dec", "umag", "gmag", "rmag", "imag", "zmag", "ymag", "nepochs", "flags"',
        '"objid", "ra", "dec"',
        1,
    )
    assert body != _BUNDLED_TEXT, "fixture should differ from baseline"
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "default_columns" in out
    assert "bundled added" in out


def test_cli_doctor_raid_dec_rename_returns_one(tmp_path, capsys):
    """Renaming a structural field flips exit to 1."""
    body = _BUNDLED_TEXT.replace('ra_column: "ra"', 'ra_column: "RAJ2000"', 1)
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "ra_column" in out
    assert "nsc_noao" in out  # the renamed catalogue


def test_cli_doctor_reports_another_epoch_as_outdated(tmp_path, capsys):
    """A position is moved from its epoch, so an old value changes the matches."""
    body = _BUNDLED_TEXT.replace("    epoch: 2015.5\n", "    epoch: 2000.0\n", 1)
    assert main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)]) == 1
    assert "nsc_noao.epoch" in capsys.readouterr().out


def test_cli_doctor_alias_redirect_returns_one(tmp_path, capsys):
    """Changing `gaia: gaia_esa` to `gaia: nsc_noao` flips exit to 1."""
    body = _BUNDLED_TEXT.replace(
        '  gaia: "gaia_esa" # Default to ESA\'s version', '  gaia: "nsc_noao"'
    )
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "alias" in out.lower()
    assert "gaia" in out


def test_cli_doctor_missing_catalogue_is_exit_zero(tmp_path, capsys):
    """Removing a bundled catalogue is informational; exit 0 by default."""
    body = _BUNDLED_TEXT.split("  ukidsslas_noao:")[0]
    assert body != _BUNDLED_TEXT
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ukidsslas_noao" in out  # still reported
    assert "MISSING IN USER" in out


def test_cli_doctor_missing_catalogue_strict_returns_one(tmp_path, capsys):
    """Same as above but with --strict: exit 1."""
    body = _BUNDLED_TEXT.split("  ukidsslas_noao:")[0]
    rc = main(["doctor", "--strict", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1


def test_cli_doctor_user_only_catalogue_is_exit_zero(tmp_path, capsys):
    """Adding a catalogue only to user config is informational; exit 0."""
    body = (
        _BUNDLED_TEXT + "\n  my_local_catalog:\n"
        "    archive: cds\n"
        "    service_id: tap_service\n"
        '    access_identifier: "my.local"\n'
        '    ra_column: "ra"\n'
        '    dec_column: "dec"\n'
    )
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "my_local_catalog" in out


def test_cli_doctor_json_output_is_valid(tmp_path, capsys):
    """`--json` emits structured JSON with the expected top-level shape."""
    body = _BUNDLED_TEXT.replace('ra_column: "RA_ICRS"', 'ra_column: "RAJ2000"', 1)
    rc = main(["doctor", "--json", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["drift"] is True
    assert "config_active" in payload
    assert "config_bundled" in payload
    assert "outdated_fields" in payload
    assert isinstance(payload["summary"]["n_outdated"], int)
    assert payload["summary"]["n_outdated"] >= 1


def test_cli_doctor_quiet_emits_one_line(tmp_path, capsys):
    """`--quiet` collapses the report to a single summary line."""
    body = _BUNDLED_TEXT.replace('ra_column: "RA_ICRS"', 'ra_column: "RAJ2000"', 1)
    rc = main(["doctor", "--quiet", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    # Exactly one line of output.
    assert out.count("\n") == 1, f"expected one-line output, got {out!r}"
    assert "drift" in out.lower()


def test_cli_doctor_informational_does_not_flip_exit(tmp_path, capsys):
    """Changing `description` (informational field) keeps exit 0."""
    body = _BUNDLED_TEXT.replace(
        "Gaia (Source Catalogue) via CDS VizieR",
        "Gaia via CDS (custom description)",
        1,
    )
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "user:    'Gaia via CDS (custom description)'" in out


def test_cli_doctor_no_color_strips_ansi(tmp_path, monkeypatch, capsys):
    """NO_COLOR=1 ensures no ANSI escapes in human-readable output."""
    monkeypatch.setenv("NO_COLOR", "1")
    body = _BUNDLED_TEXT.replace('ra_column: "RA_ICRS"', 'ra_column: "RAJ2000"', 1)
    rc = main(["doctor", "--config", _write_doctor_fixture(tmp_path, body)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "\033[" not in out


def test_cli_doctor_unknown_flag_exits_two():
    """Argparse rejects `--bogus` with the standard SystemExit(2)."""
    with pytest.raises(SystemExit) as exc:
        main(["doctor", "--bogus"])
    assert exc.value.code == 2


def test_cli_completion_dispatches_through_main(capsys):
    """The `completion` subcommand must be routed by `_split_subcommand`."""
    rc = main(["-v", "completion", "zsh"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "#compdef xmatcher" in out
    assert "gaia" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["only-one"], "at least two catalogues: xmatcher CATALOGUE1 CATALOGUE2 [options]"),
        (["lst"], "did you mean `xmatcher list`?"),
        (
            ["a", "b", "--radius", "2"],
            "unknown option --radius; did you mean --radius-arcsec",
        ),
        (["a", "b", "--ra-colum-1", "x"], "unknown option --ra-colum-1"),
        (["sync", "gaia", "--worker", "2"], "unknown option --worker; did you mean --workers"),
        (["describe", "gaia", "allwise"], "unexpected argument 'allwise'"),
    ],
)
def test_a_usage_error_says_what_was_probably_meant(capsys, argv, message):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert message in err
    assert len(err.splitlines()) == 2 and "--help" in err.splitlines()[1]


def test_describe_a_local_file(local_files, capsys):
    a, _ = local_files
    assert main(["describe", str(a)]) == 0
    out = capsys.readouterr().out
    schema = pl.read_csv(a).schema
    assert f"Columns ({len(schema)}):" in out
    assert all(name in out for name in schema)
    assert re.search(r"RA column:\s+ra\n", out) and re.search(r"Format:\s+CSV\n", out)
    packed = a.with_name("packed.csv.gz")
    packed.write_bytes(gzip.compress(a.read_bytes()))
    assert main(["describe", str(packed)]) == 0
    assert re.search(r"Format:\s+CSV\n", capsys.readouterr().out)


def test_a_closed_output_pipe_ends_quietly(tmp_path):
    """`xmatcher ... | head` must not report the pipe that head closed."""
    rows = 200_000
    table = pl.DataFrame({"id": range(rows), "note": ["x" * 20] * rows})
    table.write_csv(tmp_path / "a.csv")
    command = [sys.executable, "-m", "xmatcher", "a.csv", "a.csv", "--id-join"]
    command += ["--id-column-1", "id", "--id-column-2", "id", "-q"]
    process = subprocess.Popen(
        command, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert process.stdout is not None and process.stderr is not None
    assert process.stdout.readline().startswith("id,")
    process.stdout.close()
    assert process.stderr.read() == ""
    assert process.wait(timeout=60) == 141


def test_guarded_reports_io_errors_without_a_traceback(capsys):
    """An unreadable input is a user-path error, not an unexpected crash."""
    from xmatcher.cli.common import Console, guarded

    resolver = xmatcher.CatalogueResolver()

    def body() -> int:
        raise OSError("cannot read part.parquet: Permission denied")

    assert guarded(resolver, Console(enabled=False), body) == 1
    captured = capsys.readouterr()
    assert "Error: cannot read part.parquet: Permission denied" in captured.err
    assert "Unexpected error" not in captured.err
