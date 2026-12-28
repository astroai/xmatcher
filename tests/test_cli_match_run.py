"""``xmatcher match`` run control: --plan, --summary-json, --quiet, --no-clobber, exit codes."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import polars as pl
import pytest

from xmatcher.cli import main
from xmatcher.hats_export import scan_hats


@pytest.fixture
def inputs(tmp_path: Path) -> list[str]:
    """Three catalogues; the third names its coordinates RAdeg/DEdeg."""
    a = tmp_path / "a.csv"
    b = tmp_path / "b.parquet"
    c = tmp_path / "c.fits"
    pl.DataFrame(
        {"id": [1, 2, 3], "ra": [10.0, 20.0, 30.0], "dec": [5.0, 6.0, 7.0], "g": [15.0, 16.0, 17.0]}
    ).write_csv(a)
    pl.DataFrame(
        {"oid": [7, 8], "ra": [10.00005, 20.00005], "dec": [5.0, 6.0], "g": [15.1, 16.2]}
    ).write_parquet(b)
    from astropy.table import Table

    Table({"cid": [9], "RAdeg": [10.0001], "DEdeg": [5.0]}).write(c)
    return [str(a), str(b), str(c)]


_THIRD = ["--ra-column-3", "RAdeg", "--dec-column-3", "DEdeg"]


def test_plan_resolves_the_inputs_and_matches_nothing(inputs, tmp_path, capsys):
    out = tmp_path / "out.parquet"
    assert main(["match", *inputs[:2], "-r", "1", "-o", str(out), "--plan"]) == 0
    assert not out.exists()
    captured = capsys.readouterr()
    assert "Plan: crossmatch with engine auto, route local" in captured.out
    assert "catalogue 2:" in captured.out and "2 rows" in captured.out
    assert "match columns: ra (coordinate), dec (coordinate)" in captured.out
    assert "sep_arcsec: Float64" in captured.out
    assert "Nothing was matched" in captured.err


@pytest.mark.parametrize(
    ("n", "extra", "suffix"),
    [
        (3, [], "parquet"),
        (3, ["--union"], "parquet"),
        (3, ["--union"], "hats"),
        (3, ["--fof"], "parquet"),
        (2, ["--keep-rows", "all-from-1", "--matches", "all"], "parquet"),
        (2, ["--keep-rows", "all-from-1"], "hats"),
        (2, ["--keep-rows", "all-sources"], "hats"),
        (2, ["--match-method", "auf"], "parquet"),
        (2, ["--diagnostics"], "parquet"),
    ],
)
def test_plan_schema_is_the_written_schema(inputs, tmp_path, n, extra, suffix):
    argv = ["match", *inputs[:n], *(_THIRD if n == 3 else []), "-r", "2", *extra]
    plan_file = tmp_path / "plan.json"
    out = tmp_path / f"out.{suffix}"
    assert main([*argv, "-o", str(out), "--plan", "--summary-json", str(plan_file)]) == 0
    assert not out.exists()
    plan = json.loads(plan_file.read_text())
    assert main([*argv, "-o", str(out), "-q"]) == 0
    scan = scan_hats if suffix == "hats" else pl.scan_parquet
    schema = scan(out).collect_schema()
    assert ("_union_ra" in schema) == (suffix == "hats" and extra[-1] != "all-from-1")
    written = [{"name": k, "dtype": str(v)} for k, v in schema.items()]
    assert plan["output"]["columns"] == written
    assert [item["rows"] for item in plan["inputs"]] == [3, 2, 1][:n]
    assert plan["inputs"][-1]["ra_column"] == ("RAdeg" if n == 3 else "ra")
    assert plan["output"]["exists"] is False


@pytest.mark.parametrize("option", ["--columns-1", "--extra-distance-columns"])
def test_plan_refuses_a_missing_column_as_the_run_does(inputs, capsys, option):
    argv = ["match", *inputs[:2], option, "nope" if option == "--columns-1" else "nope:0.5"]
    assert main(argv) == 1
    refusal = capsys.readouterr().err
    assert "nope" in refusal and option in refusal
    assert main([*argv, "--plan"]) == 1
    assert capsys.readouterr().err == refusal


def test_plan_reports_remote_inputs_without_downloading(inputs, monkeypatch, capsys):
    import xmatcher.crossmatch as crossmatch

    def no_download(*args, **kwargs):
        raise AssertionError("--plan must not download")

    monkeypatch.setattr(crossmatch.CrossMatch, "_download_remote", no_download)
    assert main(["match", inputs[0], "gaia", "--plan", "--summary-json", "-"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["route"] == "download"
    remote = plan["inputs"][1]
    assert remote["kind"] == "tap" and remote["rows"] is None
    assert remote["match_columns"]  # the configured coordinate columns
    assert plan["output"]["columns"] is None
    assert "remote" in plan["output"]["columns_note"]
    assert plan["output"]["format"] == "csv (standard output)"


def test_plan_reports_projected_read_size(tmp_path, capsys):
    wide = tmp_path / "wide.parquet"
    frame = pl.DataFrame({"ra": [10.0] * 200, "dec": [5.0] * 200})
    frame.with_columns(*(pl.lit(float(i)).alias(f"c{i}") for i in range(8))).write_parquet(wide)
    argv = ["match", str(wide), str(wide), "--columns-1", "c0", "--plan", "--summary-json", "-"]
    assert main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    first, second = plan["inputs"]
    assert first["columns"] == ["c0"]
    assert first["read_bytes"] < first["file_bytes"] == second["read_bytes"]
    assert plan["read_bytes"] == sum(item["read_bytes"] for item in plan["inputs"])


def test_summary_json_describes_the_run(inputs, tmp_path, capsys):
    out = tmp_path / "out.parquet"
    summary = tmp_path / "run.json"
    argv = ["match", *inputs[:2], "-r", "1", "-o", str(out), "--summary-json", str(summary)]
    assert main(argv) == 0
    record = json.loads(summary.read_text())
    assert record["status"] == "ok"
    assert record["operation"] == "crossmatch"
    assert record["inputs"] == inputs[:2]
    assert record["output"] == str(out)
    assert (record["rows"], record["pairs"], record["matched_fraction"]) == (2, 2, None)
    assert 0 < record["median_sep_arcsec"] <= record["max_sep_arcsec"] < 1
    assert record["qa_status"] == "PASS"
    assert record["wall_seconds"] > 0
    assert record["warnings"] == []
    assert f"2 rows written to {out} in " in capsys.readouterr().err


def test_summary_json_on_stdout_needs_an_output_file(inputs, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["match", *inputs[:2], "--summary-json", "-"])
    assert exc.value.code == 2
    assert "needs -o or --plan" in capsys.readouterr().err


def test_summary_json_counts_rows_without_separations_and_collects_warnings(
    inputs, tmp_path, capsys
):
    out = tmp_path / "ids.parquet"
    argv = ["match", inputs[0], inputs[0], "--id-join", "--id-column-1", "id"]
    argv += ["--id-column-2", "id", "-o", str(out), "--summary-json", "-"]
    assert main(argv) == 0
    record = json.loads(capsys.readouterr().out)
    assert (record["rows"], record["pairs"]) == (3, None)

    blank = tmp_path / "blank.csv"
    blank.write_text("id,ra,dec\n1,10.0,5.0\n2,,\n")
    argv = ["match", str(blank), inputs[1], "-o", str(out), "--summary-json", "-"]
    assert main(argv) == 0
    record = json.loads(capsys.readouterr().out)
    assert any("1 of 2 rows have no position" in text for text in record["warnings"])


def test_summary_json_needs_an_existing_directory(inputs, tmp_path, capsys):
    """Refused before the match, not after it."""
    out = tmp_path / "out.parquet"
    for target in (tmp_path, tmp_path / "missing" / "run.json"):
        with pytest.raises(SystemExit) as exc:
            main(["match", *inputs[:2], "-o", str(out), "--summary-json", str(target)])
        assert exc.value.code == 2
        assert "in a directory that exists" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("dtype", [pl.List(pl.Int64), pl.Array(pl.Float32, 2), pl.Binary])
def test_standard_output_refuses_a_column_that_csv_cannot_hold(tmp_path, capsys, dtype):
    table = tmp_path / "vectors.parquet"
    value = b"x" if dtype == pl.Binary else [1, 2]
    frame = pl.DataFrame({"ra": [10.0], "dec": [5.0], "v": pl.Series([value], dtype=dtype)})
    frame.write_parquet(table)
    assert main(["match", str(table), str(table), "--columns-2", "ra", "-q"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Error: CSV cannot hold column 'v'" in captured.err
    assert "Traceback" not in captured.err


def test_quiet_prints_no_summary_line(inputs, tmp_path, capsys):
    out = tmp_path / "out.parquet"
    assert main(["match", *inputs[:2], "-o", str(out), "-q"]) == 0
    assert capsys.readouterr().err == ""
    assert main(["match", *inputs[:2], "-q"]) == 0
    captured = capsys.readouterr()
    assert "sep_arcsec" in captured.out
    assert captured.err == ""


def test_no_clobber_refuses_an_existing_output(inputs, tmp_path, capsys):
    out = tmp_path / "out.csv"
    out.write_text("keep me\n")
    assert main(["match", *inputs[:2], "-o", str(out), "--no-clobber"]) == 1
    assert out.read_text() == "keep me\n"
    assert "--no-clobber" in capsys.readouterr().err
    assert main(["match", *inputs[:2], "-o", str(out), "--no-clobber", "--plan"]) == 0
    assert "--no-clobber refuses it" in capsys.readouterr().err
    assert main(["match", *inputs[:2], "-o", str(out)]) == 0
    assert out.read_text() != "keep me\n"


def test_no_clobber_refuses_an_existing_vospace_node(inputs, monkeypatch, capsys):
    from xmatcher import io_utils, storage

    class Container:
        def exists(self, name):
            return name == "out.parquet"

    monkeypatch.setitem(sys.modules, "vos", types.SimpleNamespace())
    monkeypatch.setattr(storage, "open_storage", lambda root: {"vos:me/cat": Container()}[root])
    written = []
    monkeypatch.setattr(io_utils, "_write_frame_vospace", lambda _, out, **kw: written.append(out))
    argv = ["match", *inputs[:2], "--no-clobber", "-q"]
    assert main([*argv, "-o", "vos:me/cat/out.parquet"]) == 1
    assert "exists; --no-clobber" in capsys.readouterr().err
    assert main([*argv, "-o", "vos:me/cat/new.parquet"]) == 0
    assert written == ["vos:me/cat/new.parquet"]


def test_library_option_errors_are_usage_errors(inputs, capsys):
    argv = ["match", *inputs[:2], "--pairwise-epochs", "--match-method", "likelihood-ratio"]
    assert main(argv) == 2
    assert "--pairwise-epochs supports" in capsys.readouterr().err


def test_the_summary_of_an_id_join_leaves_out_an_earlier_match(inputs, tmp_path, capsys):
    """The separations of the match that made its input were reported, and judged, as its own."""
    first, joined = tmp_path / "first.parquet", tmp_path / "joined.parquet"
    assert main(["match", *inputs[:2], "-r", "1", "-o", str(first), "-q"]) == 0
    argv = ["match", str(first), inputs[1], "--id-join", "--id-column-1", "oid"]
    argv += ["--id-column-2", "oid", "-o", str(joined), "-q", "--summary-json", "-"]
    assert main(argv) == 0
    record = json.loads(capsys.readouterr().out)
    assert "sep_arcsec" in pl.read_parquet_schema(joined)
    assert record["rows"] == 2 and record["pairs"] is None and "qa_status" not in record
