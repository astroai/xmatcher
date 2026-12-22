"""Release-audit regressions for the collaborator-facing CLI and engine wrappers."""

import re
import shlex
from pathlib import Path

import polars as pl
import pytest

from xmatcher.cli import main
from xmatcher.request import MatchRequest


@pytest.fixture
def pair(tmp_path, monkeypatch):
    """Two small catalogues whose coordinate columns differ only in case."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    pl.DataFrame(
        {"id": [1, 2, 3], "ra": [10.0, 10.001, 11.0], "dec": [20.0, 20.001, 21.0]}
    ).write_csv(a)
    pl.DataFrame(
        {"sid": [7, 8, 9], "RA": [10.0001, 11.0002, 50.0], "DEC": [20.0001, 21.0, 50.0]}
    ).write_csv(b)
    return a, b


def test_cli_union_keeps_unmatched_rows(pair, tmp_path):
    a, b = pair
    out = tmp_path / "union.parquet"
    rc = main([str(a), str(b), "--union", "-r", "2", "--engine", "fast", "-o", str(out)])
    assert rc == 0
    result = pl.read_parquet(out)
    assert result.height == 4
    assert sorted(result["_src_cats"].to_list()) == ["1", "1+2", "1+2", "2"]


def test_cli_explicit_join_still_wins_for_pairwise_match(pair, tmp_path):
    a, b = pair
    out = tmp_path / "outer.parquet"
    argv = [str(a), str(b), "--keep-rows", "all-sources", "-r", "2", "--engine", "fast"]
    rc = main([*argv, "-o", str(out)])
    assert rc == 0
    assert pl.read_parquet(out).height == 4


@pytest.mark.parametrize(
    "flags",
    [
        ["-r", "0"],
        ["-r", "-1"],
        ["-r", "nan"],
        ["-r", "inf"],
        ["--max-normalized-offset", "0"],
        ["--lr-counterpart-fraction", "2"],
        ["--cone-ra-deg", "10", "--cone-dec-deg", "95", "--cone-radius-deg", "1"],
        ["--cone-ra-deg", "10", "--cone-dec-deg", "5", "--cone-radius-deg", "0"],
        ["--cone-ra-deg", "10"],
        ["--cone-radius-deg", "0.5"],
    ],
)
def test_cli_rejects_invalid_numeric_flags_without_traceback(pair, capsys, flags):
    a, b = pair
    with pytest.raises(SystemExit) as exc:
        main([str(a), str(b), *flags])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "error:" in err


def test_match_request_rejects_partial_region():
    with pytest.raises(ValueError, match="together"):
        MatchRequest.from_params("a.csv", "b.csv", cone_ra_deg=10.0, cone_dec_deg=5.0)


def test_readme_quickstart_runs_as_written(tmp_path, monkeypatch, capsys):
    """The README's local commands and Python blocks run, in order, on its own data."""
    readme = Path(__file__).resolve().parents[1] / "README.md"
    local = readme.read_text().split("## Quickstart", 1)[1].split("### Against Gaia", 1)[0]
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```(python|bash)\n(.*?)```", local, re.S)
    assert [language for language, _ in blocks] == ["python", "bash", "bash", "python"]
    for language, code in blocks:
        if language == "python":
            exec(compile(code, "README.md", "exec"), {})
            continue
        for command in code.replace("\\\n", " ").splitlines():
            program, *arguments = shlex.split(command)
            assert program == "xmatcher"
            assert main(arguments) == 0, capsys.readouterr().err
    assert pl.read_parquet("matched.parquet").height == 100
    assert Path("matched.fits").stat().st_size > 0
