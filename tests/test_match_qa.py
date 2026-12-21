"""Summary and checks of a match result (``xmatcher qa-match``, audit S13)."""

from __future__ import annotations

import json
import math

import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.cli import main
from xmatcher.exceptions import InputError
from xmatcher.match_qa import summarize_match

_ARCSEC = 1.0 / 3600.0


def _matched(diagnostics=True):
    """Two primaries sharing two candidates, one isolated pair, one unmatched source."""
    left = pl.DataFrame(
        {"lid": [0, 1, 2, 3], "ra": [10.0, 10.0, 20.0, 30.0], "dec": [0.0, 1.2 * _ARCSEC, 0, 0]}
    )
    right = pl.DataFrame(
        {
            "rid": [0, 1, 2],
            "ra": [10.0, 10.0, 20.0],
            "dec": [0.3 * _ARCSEC, 0.9 * _ARCSEC, 0.5 * _ARCSEC],
        }
    )
    return CrossMatch().crossmatch(
        left, right, radius_arcsec=1.0, find="all", join_type="all1", diagnostics=diagnostics
    )


def test_summary_of_a_match_with_diagnostics():
    summary = summarize_match(_matched(), radius_arcsec=1.0)
    assert summary["rows"] == 6 and summary["pairs"] == 5
    assert summary["matched_fraction"] == pytest.approx(5 / 6)
    assert summary["max_sep_arcsec"] == pytest.approx(0.9)
    assert summary["crowded_fraction"] == pytest.approx(4 / 5)
    assert summary["shared_counterpart_fraction"] == pytest.approx(4 / 5)
    assert summary["diagnostics"] is True
    assert {c["check"]: c["status"] for c in summary["checks"]} == {
        "separations": "PASS",
        "radius": "PASS",
        "diagnostics": "PASS",
        "crowding": "WARN",
    }
    assert summary["status"] == "WARN"


def test_summary_without_diagnostics_checks_separations_only():
    summary = summarize_match(_matched(diagnostics=False))
    assert summary["diagnostics"] is False
    assert "crowded_fraction" not in summary
    assert [c["check"] for c in summary["checks"]] == ["separations"]
    assert summary["status"] == "PASS"


def test_separations_beyond_the_radius_or_invalid_fail():
    frame = pl.DataFrame({"sep_arcsec": [0.5, 2.0, None]})
    assert summarize_match(frame, radius_arcsec=1.0)["status"] == "FAIL"
    bad = pl.DataFrame({"sep_arcsec": [0.5, -1.0, math.nan]})
    (check,) = summarize_match(bad)["checks"]
    assert check["status"] == "FAIL" and check["detail"].startswith("2 ")


def test_a_result_without_separations_is_not_a_match():
    with pytest.raises(InputError, match="sep_arcsec"):
        summarize_match(pl.DataFrame({"ra": [1.0]}))


def test_qa_match_command(tmp_path, capsys):
    path = tmp_path / "matches.parquet"
    _matched().write_parquet(path)
    assert main(["qa-match", str(path), "--radius-arcsec", "1", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "WARN" and summary["pairs"] == 5
    assert main(["qa-match", str(path), "--radius-arcsec", "0.5"]) == 1
    assert "[FAIL] radius" in capsys.readouterr().out
    plain = tmp_path / "plain.csv"
    pl.DataFrame({"ra": [1.0]}).write_csv(plain)
    # The check cannot run on a result that is not a match: exit 2, as for an unreadable file.
    assert main(["qa-match", str(plain)]) == 2
    assert "not a pairwise match" in capsys.readouterr().err
    assert main(["qa-match", str(tmp_path / "missing.parquet")]) == 2
