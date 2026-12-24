"""One vocabulary: the Python keywords, the command-line options and the messages."""

from __future__ import annotations

import inspect
from collections.abc import Sequence

import pytest

import xmatcher.cli.match as match_cli
from xmatcher import CrossMatch
from xmatcher.cli import main
from xmatcher.options import ENGINES, KEEP_ROWS, MATCH_METHODS, MATCHES
from xmatcher.request import MATCH_OPTIONS, check_match_params

METHODS = {
    "crossmatch": 2,
    "crossmatch_multi": 3,
    "union_match": 3,
    "anchor_match": 3,
    "fof_match": 3,
    "nway_match": 3,
}


def _signature(method: str) -> dict[str, inspect.Parameter]:
    return dict(inspect.signature(getattr(CrossMatch, method)).parameters)


def _command_options() -> dict[str, Sequence[str]]:
    actions = {a.dest: a.option_strings for a in match_cli.build_parser()._actions}
    for name in (*match_cli._COMMAND_OPTIONS, "help", "help_all", "version"):
        actions.pop(name, None)
    return actions


def test_the_command_takes_the_python_options_by_the_same_names():
    options = _command_options()
    assert set(options) == set(MATCH_OPTIONS)
    for name, spellings in options.items():
        assert [s for s in spellings if s.startswith("--")] == ["--" + name.replace("_", "-")]


def test_the_command_has_the_python_defaults_and_values():
    parser = match_cli.build_parser()
    empty = (None, False, [], {})
    for action in parser._actions:
        if action.dest in MATCH_OPTIONS:
            default = MATCH_OPTIONS[action.dest][1]
            # The operation's own default applies to options the command leaves out.
            assert action.default == default or action.default in empty, action.dest
    choices = {a.dest: a.choices for a in parser._actions if a.choices}
    assert set(choices["engine"]) == set(ENGINES)
    assert choices["match_method"] == MATCH_METHODS
    assert choices["matches"] == MATCHES
    assert choices["keep_rows"] == KEEP_ROWS


@pytest.mark.parametrize("method", METHODS)
def test_the_signature_lists_options_the_method_takes(method):
    parameters = _signature(method)
    shown = {name: p for name, p in parameters.items() if name in MATCH_OPTIONS}
    assert parameters["catalogue_options"].kind is inspect.Parameter.VAR_KEYWORD
    check_match_params(
        {name: p.default for name, p in shown.items()}, method=method, n_catalogues=2
    )
    if method in ("crossmatch", "crossmatch_multi", "union_match"):
        assert set(shown) == set(MATCH_OPTIONS)


@pytest.mark.parametrize(
    ("message", "words"),
    [
        ("set ra_column_2='RA'", "set --ra-column-2 RA"),
        ("set ra_err_column_<n> or epoch_N", "set --ra-err-column-N or --epoch-N"),
        (
            "matches='all' keeps every pair that matches",
            "--matches all keeps every pair that matches",
        ),
        ("pm_prior=True requires target_epoch.", "--pm-prior requires --target-epoch."),
        ("engine='ray-union' cannot run it", "--engine ray-union cannot run it"),
        (
            "/data/ra_column_1.csv has no column 'ra_err'",
            "/data/ra_column_1.csv has no column 'ra_err'",
        ),
        ("sep_arcsec and p_match are result columns", "sep_arcsec and p_match are result columns"),
    ],
)
def test_messages_name_the_options_of_the_command(message, words):
    assert match_cli.as_options(message) == words


def test_an_option_error_reads_as_the_command_was_typed(tmp_path, capsys):
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("ra,dec\n10,0\n")
    inputs = [str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]
    assert main(["match", *inputs, "--max-normalized-offset", "2"]) == 2
    error = capsys.readouterr().err
    assert "--max-normalized-offset has no effect with --match-method angular-separation" in error
    assert "match_method" not in error
