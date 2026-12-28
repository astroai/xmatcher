"""Audit regressions: an option does what it says, or the command says why not."""

import json
from pathlib import Path

import polars as pl
import pyarrow as pa
import pytest

from xmatcher import CrossMatch, InputError, OptionError, UnknownCatalogueError, write_frame
from xmatcher.cli import main
from xmatcher.convert import convert
from xmatcher.request import MatchRequest


@pytest.fixture
def files(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.csv").write_text("id,ra,dec,g\n1,150.0,2.0,18\n2,150.1,2.1,19\n")
    (tmp_path / "b.csv").write_text("id,ra,dec,g\n1,150.0,2.0,18\n3,150.2,2.1,19\n")
    return tmp_path


def _status(argv):
    try:
        return main(argv)
    except SystemExit as stop:  # argparse's usage errors
        return stop.code


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--epoch-unit-1 mdj", "--epoch-unit-N must be one of jyear, jd, mjd"),
        ("--observer-1 mars", "--observer-N must be one of"),
        ("--pos-err-units-1 arcsecs", "Unsupported positional-error unit"),
        ("--default-pos-error-arcsec-1 -5", "must be a finite number of at least 0"),
        ("-o o.parquet --memory-budget-bytes 1000", "--memory-budget-bytes must be at least"),
        ("--match-method likelihood-ratio", "requires --lr-magnitude-column"),
        ("--match-method ml", "requires --ml-color-columns"),
        # Options of another setting, output or input
        ("--scratch-dir .", "--scratch-dir has no effect without --memory-budget-bytes"),
        ("--partition-order 3", "--partition-order has no effect without --memory-budget-bytes"),
        ("-o o.parquet --hats-split-rows 10", "sizes the partitions of a HATS output"),
        ("--endpoint vizier", "--endpoint vizier has no effect here"),
        ("--cone-ra-deg 1 --cone-dec-deg 1 --cone-radius-deg 1", "no catalogue here is one"),
        ("-o a.csv", "is catalogue 1: the match would replace it"),
        ("-o new/../a.csv", "is catalogue 1: the match would replace it"),
        ("--require-motion", "nothing is moved without --target-epoch or --pairwise-epochs"),
        ("-o o.csv --summary-json o.csv", "--summary-json would replace -o o.csv"),
        ("-o o.csv --summary-json b.csv", "--summary-json would replace the input b.csv"),
        ("--lr-magnitude-column-1 g", "--lr-magnitude-column-1 has no effect"),
    ],
)
def test_an_invalid_or_unused_option_is_a_usage_error(files, capsys, options, message):
    before = {path.name: path.read_bytes() for path in files.iterdir()}
    for plan in ([], ["--plan"]):
        assert _status(["match", "a.csv", "b.csv", *options.split(), *plan]) == 2
        error = capsys.readouterr().err
        assert message in error and "Did you mean" not in error
    assert {path.name: path.read_bytes() for path in files.iterdir()} == before


@pytest.mark.parametrize(
    ("argv", "status", "message"),
    [
        ("a.csv b.csv -o o.xlsx", 1, "Cannot tell the format of the output"),
        ("a.csv b.csv -o o.csv --engine ray-union", 2, "writes a HATS directory"),
        ("a.csv b.csv --engine ray-anchor", 2, "writes a HATS directory"),
        ("a.csv b.csv --id-join --id-column-1 zz --id-column-2 id", 1, "has no ID column 'zz'"),
        ("a.csv b.csv --columns-2 zz", 1, "names columns not in 'b': zz"),
        ("gaia_dr3_cds twomass_cds", 1, "needs a region: give --cone-ra-deg"),
    ],
)
def test_a_plan_fails_where_the_run_would(files, capsys, argv, status, message):
    assert main(["match", *argv.split(), "--plan"]) == status
    assert message in capsys.readouterr().err


def test_a_plan_names_what_an_id_join_and_a_remote_table_read(files, capsys):
    join = "a.csv b.csv --id-join --id-column-1 id --id-column-2 id --columns-2 id,g"
    assert main(["match", *join.split(), "--plan", "--summary-json", "-"]) == 0
    first, second = json.loads(capsys.readouterr().out)["inputs"]
    assert first["match_columns"] == {"id": "identifier"} and first["columns"] is None
    assert second["columns"] == ["id", "g"]
    assert main(["match", "a.csv", "gaia_dr3_cds", "--plan", "--summary-json", "-"]) == 0
    remote = json.loads(capsys.readouterr().out)["inputs"][1]
    source = CrossMatch().catalogues.resolve_source("gaia_dr3_cds")
    assert source.default_columns and remote["columns"] == source.default_columns


def test_only_an_unknown_name_gets_a_suggestion(files, capsys):
    (files / "gaia.csv").write_text("name,x,y\na,1,2\n")
    assert main(["match", "gaia.csv", "b.csv"]) == 1
    error = capsys.readouterr().err
    assert "name them with --ra-column-N and --dec-column-N" in error
    assert "Did you mean" not in error
    assert main(["match", "gaia_drr3", "b.csv"]) == 1
    assert "Did you mean" in capsys.readouterr().err


def test_numbers_may_have_spaces_around_them(files):
    (files / "s.csv").write_text("id, ra ,dec\n1,150.0 ,2.0\n2 , 150.1, 2.1\n")
    out = CrossMatch().crossmatch(files / "s.csv", files / "a.csv", radius_arcsec=1.0)
    assert out["id"].to_list() == [1, 2] and out["ra"].dtype == pl.Float64


@pytest.mark.parametrize(
    ("output", "options", "message"),
    [
        ("o.parquet", {"hdu": 1}, "hdu=1 is an option of a FITS input"),
        ("o.parquet", {"ra_column": "ra"}, "ra_column is an option of a HATS output"),
        ("o.parquet", {"hats_split_rows": 5}, "hats_split_rows is an option of a HATS output"),
        ("o.hats", {"keep_healpix29": True}, "keep_healpix29 is an option of a HATS input"),
    ],
)
def test_convert_refuses_an_option_of_another_format(files, output, options, message):
    with pytest.raises(OptionError, match=message):
        convert(files / "a.csv", files / output, **options)
    assert not (files / output).exists()


def test_convert_does_not_replace_a_file_reached_through_a_new_directory(files):
    """The directory was made after the check, and ``b.csv`` replaced."""
    before = (files / "b.csv").read_bytes()
    with pytest.raises(InputError, match="exists; pass overwrite=True"):
        convert(files / "a.csv", files / "new" / ".." / "b.csv")
    assert (files / "b.csv").read_bytes() == before and not (files / "new").exists()


@pytest.mark.parametrize("output", ["vos:me/o.parquet", "s3://bucket/o.parquet"])
def test_a_command_that_writes_local_files_refuses_a_remote_output(files, capsys, output):
    """They were written to a local directory named ``vos:me``, and reported as written."""
    before = sorted(files.iterdir())
    write_frame(pl.read_csv(files / "a.csv"), files / "t.hats")
    for argv in (
        ["convert", "a.csv", output],
        ["export-hats", "t.hats", output],
        ["project-hats", "t.hats", output, "--columns", "id,ra,dec"],
    ):
        assert main(argv) == 1, argv
        assert f"Output '{output}' is not a local path" in capsys.readouterr().err
    with pytest.raises(InputError, match="Output 's3://bucket/o.csv' is not a local path"):
        CrossMatch().crossmatch(files / "a.csv", files / "b.csv", "s3://bucket/o.csv")
    assert sorted(files.iterdir()) == sorted([*before, files / "t.hats"])


def test_a_request_checks_its_options_too(files):
    with pytest.raises(OptionError, match="scratch_dir has no effect"):
        MatchRequest(files / "a.csv", files / "b.csv", scratch_dir=files)
    request = MatchRequest(files / "a.csv", files / "b.csv", output_file=files / "o.csv")
    with pytest.raises(OptionError, match="partitions of a HATS output"):
        CrossMatch().crossmatch_request(request, hats_split_rows=5)
    for method in ("fof_match", "nway_match", "crossmatch_multi", "union_match"):
        tables = [files / "a.csv", files / "b.csv", files / "b.csv"]
        with pytest.raises(OptionError, match="is catalogue 2: the match would replace it"):
            getattr(CrossMatch(), method)(tables, files / "b.csv", radius_arcsec=1.0)


@pytest.mark.parametrize(
    "table",
    [
        {"ra": [1.0, 2.0], "dec": [1.0]},
        pa.table(
            {"ra": [1.0], "dec": [1.0], "m": pa.array([{1: 2}], pa.map_(pa.int8(), pa.int8()))}
        ),
    ],
)
def test_a_table_that_cannot_be_read_is_named(files, table):
    try:
        CrossMatch().crossmatch(files / "a.csv", table, radius_arcsec=1.0)
    except InputError as error:
        assert "catalogue 2" in str(error)
        assert not isinstance(error, UnknownCatalogueError)
    else:
        assert not isinstance(table, dict)  # polars reads Arrow maps as lists


def test_tap_queries_quote_a_dotted_column_as_one_name():
    from xmatcher.remote_tap import _quote_id, _table_ref

    assert _quote_id("flux.err") == '"flux.err"'
    assert _table_ref("II/349/ps1") == '"II/349/ps1"'


def test_a_mistyped_command_is_named(files, capsys):
    """``xmatcher mach a.csv b.csv`` suggested catalogues that sound like it."""
    for argv in (["mach", "a.csv", "b.csv"], ["conver", "a.csv", "o.fits"]):
        assert _status(argv) == 2
        error = capsys.readouterr().err
        assert "neither a command nor a catalogue" in error and "Did you mean:" not in error
        assert f"did you mean `xmatcher {'match' if argv[0] == 'mach' else 'convert'}`?" in error
    assert _status(["match", "mach", "a.csv"]) == 1  # a catalogue is asked for
    assert "Did you mean:" in capsys.readouterr().err


def test_the_summary_does_not_replace_an_output_under_the_output_root(files, capsys, monkeypatch):
    monkeypatch.setenv("XMATCHER_OUTPUT_ROOT", str(files))
    (files / "sub").mkdir()
    monkeypatch.chdir(files / "sub")
    argv = ["match", "../a.csv", "../b.csv", "-o", "m.csv", "--summary-json", "../m.csv"]
    assert _status(argv) == 2
    assert "--summary-json would replace -o" in capsys.readouterr().err
    assert not (files / "m.csv").exists()


def test_the_partitions_of_a_hats_output_are_planned(files, capsys):
    """``--plan`` refused the option as if the output were no HATS tree."""
    argv = ["match", "a.csv", "b.csv", "-o", "o.hats", "--hats-split-rows", "1"]
    assert main([*argv, "--plan"]) == 0
    assert "o.hats" in capsys.readouterr().out
    assert main(argv) == 0


def test_a_plan_names_the_index_of_a_bounded_memory_hats_output(files, capsys):
    from xmatcher.hats_export import scan_hats

    pl.DataFrame({"ra": [10.0] * 9000, "dec": [1.0] * 9000}).write_csv("big.csv")
    argv = ["match", "a.csv", "big.csv", "-o", "o.hats", "--memory-budget-bytes", "4096"]
    assert main([*argv, "--plan", "--summary-json", "-"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["route"] == "spill" and main(argv) == 0
    written = scan_hats("o.hats").collect_schema().names()
    assert [column["name"] for column in plan["output"]["columns"]] == written


@pytest.mark.parametrize("option", [{"cache_root": "x"}, {"retries": 3}, {"min_free_gib": 4.0}])
def test_a_request_refuses_the_options_it_does_not_hold(option):
    """They were accepted and dropped."""
    with pytest.raises(OptionError, match=f"does not hold {next(iter(option))}"):
        MatchRequest.from_params("a.csv", "b.csv", **option)
    assert MatchRequest.from_params("a.csv", "b.csv", retries=0, cache_root=None).engine == "auto"


def test_a_csv_output_that_no_reader_accepts_is_refused(files, capsys):
    """A first column named ``#id`` makes a comment of the header."""
    pl.read_csv("a.csv").rename({"id": "#id"}).write_parquet("h.parquet")
    assert main(["match", "h.parquet", "b.csv", "-o", "o.csv"]) == 1
    assert "cannot start with column '#id'" in capsys.readouterr().err
    assert main(["convert", "h.parquet", "o.csv"]) == 1
    assert not (files / "o.csv").exists()


def test_a_distributed_union_takes_files_only(files):
    from xmatcher.crossmatch import _ray_union_takes

    table = pl.read_csv("a.csv")
    source = CrossMatch().catalogues.resolve_source(files / "a.csv")
    for inputs, expected in (
        (["a.csv", files / "b.csv"], True),
        ([source, "b.csv"], True),
        ([table, "b.csv"], False),
        ([table.to_dict(as_series=False), "b.csv"], False),
        ([table.to_arrow(), "b.csv"], False),
        ([CrossMatch().catalogues.resolve_source(table), "b.csv"], False),
    ):
        found = _ray_union_takes(inputs, "o.hats", {"matches": "all"}, union_match=True)
        assert found is expected


@pytest.mark.parametrize("keep_rows", ["matched", "all-sources"])
def test_an_id_join_with_a_table_without_rows(tmp_path: Path, keep_rows: str) -> None:
    (tmp_path / "empty.csv").write_text("id,ra,dec\n")
    (tmp_path / "two.csv").write_text("id,ra,dec\n1,10,20\n2,11,21\n")
    files = [str(tmp_path / "two.csv"), str(tmp_path / "empty.csv")]
    for inputs in (files, files[::-1]):
        out = CrossMatch().crossmatch(
            *inputs, id_join=True, id_column_1="id", id_column_2="id", keep_rows=keep_rows
        )
        assert out["id"].to_list() == ([1, 2] if keep_rows == "all-sources" else [])


def test_a_hats_output_needs_the_positions_of_the_unmatched_rows_it_keeps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.csv").write_text("id,ra,dec\n1,10,20\n2,,\n")
    (tmp_path / "b.csv").write_text("id,ra,dec\n1,10,20\n")
    a, b, out = (str(tmp_path / name) for name in ("a.csv", "b.csv", "out.hats"))
    matcher = CrossMatch()
    with monkeypatch.context() as patch:
        patch.setattr(CrossMatch, "_match", lambda *_, **__: pytest.fail("matched first"))
        for inputs, keep_rows in (((a, b), "all-from-1"), ((b, a), "all-sources")):
            with pytest.raises(InputError, match=r"1 row\(s\) of 'a' have no position"):
                matcher.crossmatch(*inputs, output_file=out, radius_arcsec=1.0, keep_rows=keep_rows)
    with pytest.raises(InputError, match="'a' has no column 'alpha'"):
        matcher.crossmatch(
            a, b, output_file=out, radius_arcsec=1.0, keep_rows="all-from-1", ra_column_1="alpha"
        )
    matcher.crossmatch(a, b, output_file=out, radius_arcsec=1.0)
    assert Path(out).is_dir()
