"""Summary and checks of a match result (``xmatcher qa-match``)."""

from __future__ import annotations

import json
import math

import polars as pl
import pytest

from xmatcher import CrossMatch
from xmatcher.cli import main
from xmatcher.convert import convert
from xmatcher.exceptions import InputError
from xmatcher.io_utils import write_frame
from xmatcher.match_qa import DIAGNOSTIC_COLUMNS, summarize_match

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
        left,
        right,
        radius_arcsec=1.0,
        matches="all",
        keep_rows="all-from-1",
        diagnostics=diagnostics,
    )


def test_summary_of_a_match_with_diagnostics():
    summary = summarize_match(_matched(), radius_arcsec=1.0)
    assert summary["rows"] == 6 and summary["pairs"] == 5
    # Three of the four sources, whatever the number of candidates of each.
    assert summary["matched_fraction"] == pytest.approx(3 / 4)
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
    assert main(["qa-match", str(path), "-r", "1", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "WARN" and summary["pairs"] == 5
    assert main(["qa-match", str(path), "--radius-arcsec", "0.5"]) == 1
    assert "[FAIL] radius" in capsys.readouterr().out
    plain = tmp_path / "plain.csv"
    pl.DataFrame({"ra": [1.0]}).write_csv(plain)
    # The check cannot run on a result that is not a match: exit 2, as for an unreadable file.
    assert main(["qa-match", str(plain)]) == 2
    assert "has no sep_arcsec column" in capsys.readouterr().err
    assert main(["qa-match", str(tmp_path / "missing.parquet")]) == 2


@pytest.mark.parametrize("name", ["union.hats", "union.parquet"])
@pytest.mark.parametrize("union", [False, True])
def test_the_matched_fraction_of_rows_of_every_catalogue(tmp_path, name, union):
    """A position or a list of members on every row is no column of catalogue 1."""
    left = pl.DataFrame({"lid": [0, 1, 2], "ra": [10.0, 20.0, 30.0], "dec": [0.0] * 3})
    right = pl.DataFrame({"rid": [0, 1, 2, 3], "ra": [10.0, 20.0, 50.0, 60.0], "dec": [0.0] * 4})
    path = tmp_path / name
    cm = CrossMatch()
    if union:
        cm.union_match([left, right], path, radius_arcsec=1.0)
    else:
        cm.crossmatch(left, right, path, radius_arcsec=1.0, keep_rows="all-sources")
    summary = summarize_match(path)
    assert summary["rows"] == 5 and summary["pairs"] == 2
    assert summary["matched_fraction"] == pytest.approx(2 / 3)


def test_a_result_with_unreadable_rows_exits_with_2(tmp_path, capsys):
    path = tmp_path / "damaged.parquet"
    pl.DataFrame({"sep_arcsec": pl.Series(range(5000), dtype=pl.Float64)}).write_parquet(path)
    content = bytearray(path.read_bytes())
    content[4:2000] = b"\xff" * 1996
    path.write_bytes(content)
    assert main(["qa-match", str(path)]) == 2
    assert capsys.readouterr().err.startswith("Error: The match result cannot be read: ")
    words = pl.DataFrame({"sep_arcsec": [0.1], **dict.fromkeys(DIAGNOSTIC_COLUMNS, ["x"])})
    with pytest.raises(InputError, match="cannot be read"):
        summarize_match(words)


def test_separations_that_are_text_are_an_input_error():
    with pytest.raises(InputError, match="sep_arcsec holds no numbers: it is String"):
        summarize_match(pl.DataFrame({"sep_arcsec": ["0.1", "x"]}))


@pytest.mark.parametrize("suffix", ["parquet", "csv", "fits", "hats"])
@pytest.mark.parametrize(
    "keep_rows, fraction",
    [("matched", None), ("all-from-1", 3 / 4), ("all-from-2", 3 / 5), ("all-sources", 3 / 4)],
)
def test_matched_fraction_counts_the_sources_the_join_keeps(tmp_path, suffix, keep_rows, fraction):
    left = pl.DataFrame({"lid": [0, 1, 2, 3], "ra": [10.0, 40.0, 20.0, 30.0], "dec": [0.0] * 4})
    right = pl.DataFrame(
        {
            "rid": range(5),
            "ra": [10.0, 40.0, 20.0, 50.0, 60.0],
            "dec": [0.1 * _ARCSEC, 0.1 * _ARCSEC, 0.1 * _ARCSEC, 0.0, 0.0],
        }
    )
    frame = CrossMatch().crossmatch(left, right, radius_arcsec=1.0, keep_rows=keep_rows)
    path = tmp_path / f"m.{suffix}"
    if suffix == "hats":
        if keep_rows in ("all-from-2", "all-sources"):
            pytest.skip("rows without a first position have no HATS pixel")
        convert_to_hats(frame, path)
    else:
        write_frame(frame, path)
    summary = summarize_match(path, radius_arcsec=1.0)
    assert (summary["pairs"], summary["status"]) == (3, "PASS")
    if fraction is None:
        assert "matched_fraction" not in summary
    else:
        assert summary["matched_fraction"] == pytest.approx(fraction)


def test_a_result_without_pairs_warns():
    far = CrossMatch().crossmatch(
        pl.DataFrame({"ra": [1.0], "dec": [2.0]}),
        pl.DataFrame({"ra": [50.0], "dec": [2.0]}),
        radius_arcsec=1.0,
    )
    summary = summarize_match(far, radius_arcsec=1.0)
    assert summary["status"] == "WARN"
    assert {c["check"]: c["status"] for c in summary["checks"]} == {
        "pairs": "WARN",
        "separations": "PASS",
    }


def convert_to_hats(frame, path):
    frame.write_parquet(path.with_suffix(".parquet"))
    convert(path.with_suffix(".parquet"), path, ra_column="ra", dec_column="dec")
